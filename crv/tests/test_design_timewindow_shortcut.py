"""veto.time_window_factor: the per-sample shortcut (a sample whose candidates all lie within the window passes as
without it) and the pattern table for up to 6 layers give the same factors as the full combination search it replaces (frozen below), on random groups of
single counters and prism chains, with and without Offline MC's FEB phase, narrow and wide windows."""
import numpy as np
import pytest
from scipy.special import pdtr

from crvfastsim.design import veto as V


def _reference_factor(gi, layer, pe_sides, t_sides, var_sides, ng, nmax, thr_g, k_g, window_g, cfg, feb=None,
                       chain=None):
    """veto.time_window_factor before the per-sample shortcut (origin/main 28f9b7e1), frozen as the reference."""
    f = np.ones(ng)
    if not len(gi) or ng == 0:
        return f
    if nmax > V._MAX_PATTERN_LAYERS:
        raise ValueError(f"time window: at most {V._MAX_PATTERN_LAYERS} layers per group, got {nmax}")
    gi = np.asarray(gi, np.int64)
    lx = np.asarray(layer, np.int64)
    pe = np.asarray(pe_sides, np.float64)
    tt = np.asarray(t_sides, np.float64)
    vv = np.asarray(var_sides, np.float64)
    chain = np.ones(len(gi), bool) if chain is None else np.asarray(chain, bool)
    mu = np.zeros((ng, nmax, 2))
    np.add.at(mu, (gi, lx), pe)
    thr = np.asarray(thr_g, np.float64)
    thr_l = np.broadcast_to((thr[:, None] if thr.ndim == 1 else thr)[:, :, None], (ng, nmax, 2))
    thr_x = thr_l[gi, lx, 0]
    lit = mu > 0
    p = np.where(lit, 1.0 - pdtr(np.ceil(thr_l) - 1.0, np.where(lit, mu, 1.0)), 0.0)   # [g, N, 2]
    W = np.asarray(window_g, np.float64)
    phase = float(cfg.feb_phase_ns) if feb is not None else 0.0
    febx = np.zeros(len(gi), np.int64) if feb is None else np.asarray(feb, np.int64)
    cand = V._candidates(gi, lx, pe, tt, vv, thr_x, chain, febx, cfg, ng, nmax)
    # flatten the candidates per side: g, l, T, sd, and FEB weights (member crossing, weight)
    C = []
    for sd in (0, 1):
        o = cand[sd]
        g_, l_, T_, V_, mem = [], [], [], [], []
        base = 0
        for gg, ll, TT, VV, xx in zip(o["g"], o["l"], o["T"], o["V"], o["x"]):
            g_.append(gg); l_.append(ll); T_.append(TT); V_.append(VV)
            xs, inv, w = xx
            if inv is None:                                       # one crossing per candidate
                mem.append((np.arange(len(xs)) + base, xs, np.ones(len(xs))))
            else:
                mem.append((inv + base, xs, w))
            base += len(gg)
        if base:
            C.append(dict(g=np.concatenate(g_), l=np.concatenate(l_), T=np.concatenate(T_),
                          S=np.sqrt(np.concatenate(V_)), mc=np.concatenate([a for a, _, _ in mem]),
                          mx=np.concatenate([b for _, b, _ in mem]), mw=np.concatenate([c for _, _, c in mem])))
        else:
            C.append(None)
    # screening: every candidate of the side within the window (with the phase spread when > 1 FEB)
    multi = np.zeros(ng, bool)
    if phase > 0:
        u = np.unique(np.stack([gi, febx], 1), axis=0)
        multi = np.bincount(u[:, 0], minlength=ng) > 1
    safe = np.ones((ng, 2), bool)
    for sd in (0, 1):
        c = C[sd]
        if c is None:
            continue
        big = np.full(ng, -np.inf)
        small = np.full(ng, np.inf)
        np.maximum.at(big, c["g"], c["T"] + cfg.screen_sigma * c["S"])
        np.minimum.at(small, c["g"], c["T"] - cfg.screen_sigma * c["S"])
        safe[:, sd] = ~((big - small + np.where(multi, phase, 0.0)) > W)
    todo = np.flatnonzero(~safe.all(1))
    if not len(todo):
        return f
    P = 1 << nmax
    B = np.arange(P, dtype=np.int64)
    bits = ((B[:, None] >> np.arange(nmax)) & 1).astype(bool)                # [P, N]
    pop = bits.sum(1)
    k = np.asarray(k_g, np.int64)
    rng = np.random.default_rng(cfg.seed)
    S_ = int(cfg.n_samples)
    # per side: candidate slots per group in todo
    slots = []
    for sd in (0, 1):
        c = C[sd]
        if c is None:
            slots.append(None)
            continue
        sel = np.flatnonzero(np.isin(c["g"], todo))
        pos = np.searchsorted(todo, c["g"][sel])
        o = np.lexsort((sel, pos))
        sel, pos = sel[o], pos[o]
        first = np.searchsorted(pos, np.arange(len(todo)))
        slot = np.arange(len(sel)) - first[pos]
        slots.append(dict(sel=sel, pos=pos, slot=slot, K=int(slot.max()) + 1 if len(sel) else 1))
    Kmax = max(s_["K"] for s_ in slots if s_ is not None)
    chunk = max(1, int(2_000_000 // (S_ * P * max(Kmax, nmax))))
    # FEB slot per (todo position, FEB)
    fx = np.flatnonzero(np.isin(gi, todo))
    fpos = np.searchsorted(todo, gi[fx])
    fkey = fpos * (1 << 32) + febx[fx]
    ufk, finv = np.unique(fkey, return_inverse=True)
    ffirst = np.searchsorted(ufk // (1 << 32), np.arange(len(todo)))
    fslot_of_x = np.full(len(gi), -1, np.int64)
    fslot_of_x[fx] = finv.ravel() - ffirst[fpos]
    KF = int(fslot_of_x[fx].max()) + 1 if len(fx) else 1
    for a in range(0, len(todo), chunk):
        g = todo[a:a + chunk]
        nc = len(g)
        U = rng.random((nc, S_, KF)) * phase if phase > 0 else np.zeros((nc, S_, KF))
        q_win = np.zeros((nc, S_, 2))
        p_now = np.zeros((nc, 2))
        zall = rng.standard_normal((nc, S_, 2, Kmax))
        for side in (0, 1):
            ps = p[g, :, side]                                                   # [c, N]
            pb = np.where(bits[None], ps[:, None, :], 1.0 - ps[:, None, :]).prod(2)   # [c, P]
            enough = pop[None, :] >= k[g][:, None]
            p_now[:, side] = (pb * enough).sum(1)
            c, sl = C[side], slots[side]
            if c is None or safe[g, side].all() or sl is None:
                q_win[:, :, side] = p_now[:, side, None]
                continue
            lo_, hi_ = np.searchsorted(sl["pos"], a), np.searchsorted(sl["pos"], a + nc)
            ci, cp, cs = sl["sel"][lo_:hi_], sl["pos"][lo_:hi_] - a, sl["slot"][lo_:hi_]
            K = int(cs.max()) + 1 if len(cs) else 1
            valid = np.zeros((nc, K), bool)
            valid[cp, cs] = True
            lay = np.zeros((nc, K), np.int64)
            lay[cp, cs] = c["l"][ci]
            T = np.zeros((nc, K)); S = np.zeros((nc, K))
            T[cp, cs] = c["T"][ci]; S[cp, cs] = c["S"][ci]
            # FEB weights per candidate: A [c, K, KF]
            A = np.zeros((nc, K, KF))
            if phase > 0:
                inv_slot = np.full(len(c["g"]), -1, np.int64)
                inv_slot[ci] = cs
                mm = inv_slot[c["mc"]] >= 0
                mc, mx, mw = c["mc"][mm], c["mx"][mm], c["mw"][mm]
                mpos = np.searchsorted(todo, gi[mx]) - a
                ok_ = (mpos >= 0) & (mpos < nc)
                np.add.at(A, (mpos[ok_], inv_slot[mc[ok_]], fslot_of_x[mx[ok_]]), mw[ok_])
            ts = T[:, None, :] + S[:, None, :] * zall[:, :, side, :K] + np.einsum("csf,ckf->csk", U, A)   # [c, S, K]
            ts = np.where(valid[:, None, :], ts, np.nan)
            Wg = W[g][:, None, None, None]
            inw = (ts[:, :, None, :] >= ts[:, :, :, None]) & (ts[:, :, None, :] <= ts[:, :, :, None] + Wg)  # [c,S,a,j]
            lbit = (np.int64(1) << lay)                                          # [c, K]
            mem = np.where(inw, lbit[:, None, None, :], 0)
            mem = np.bitwise_or.reduce(mem, axis=3)                              # [c, S, a] layers in window
            ok = np.zeros((nc, S_, P), bool)
            for w in range(K):
                cnt = pop[B[None, None, :] & mem[:, :, w, None]]
                ok |= (valid[:, w, None, None] & bits.T[lay[:, w]][:, None, :]      # pattern holds the anchor
                       & (cnt >= k[g][:, None, None]))
            qs = np.einsum("cp,csp->cs", pb, ok.astype(np.float64))
            q_win[:, :, side] = np.where(safe[g, side, None], p_now[:, side, None], qs)
        num = (1.0 - (1.0 - q_win[..., 0]) * (1.0 - q_win[..., 1])).mean(1)
        den = 1.0 - (1.0 - p_now[:, 0]) * (1.0 - p_now[:, 1])
        f[g] = np.where(den > 0, np.minimum(num / np.where(den > 0, den, 1.0), 1.0), 1.0)
    return f


def _groups(rng, ng, nmax, chain_frac, spread_ns):
    rows = []
    for g in range(ng):
        for layer in range(nmax):
            for _ in range(rng.integers(0, 3)):              # 0-2 crossings per layer
                rows.append((g, layer))
    gi = np.array([r[0] for r in rows], np.int64)
    layer = np.array([r[1] for r in rows], np.int64)
    m = len(gi)
    pe = rng.gamma(2.0, 20.0, (m, 2)) * (rng.random((m, 2)) > 0.05)
    t = rng.normal(0.0, spread_ns, (m, 1)) + rng.normal(0.0, 1.0, (m, 2)) + 3.0 * gi[:, None] % 7
    var = rng.uniform(1.0, 40.0, (m, 2))
    chain = rng.random(m) < chain_frac
    feb = (gi * 8 + rng.integers(0, 3, m)).astype(np.int64)
    return gi, layer, pe, t, var, chain, feb


@pytest.mark.parametrize("phase", [0.0, 12.5])
@pytest.mark.parametrize("chain_frac", [0.0, 1.0, 0.5])
@pytest.mark.parametrize("window", [4.0, 10.0, 25.0])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nmax", [4, 6, 7])          # 7 layers: the general combination search
def test_shortcut_matches_full_search(phase, chain_frac, window, dtype, nmax):
    rng = np.random.default_rng(int(window * 10 + 100 * chain_frac + phase + 1000 * nmax))
    ng = 60
    gi, layer, pe, t, var, chain, feb = _groups(rng, ng, nmax, chain_frac, spread_ns=2.5)
    pe, t, var = pe.astype(dtype), t.astype(dtype), var.astype(dtype)
    thr = np.full(ng, 8.0)
    k = rng.integers(min(3, nmax), nmax + 1, ng)
    win = np.full(ng, window)
    cfg = V.TimeWindowConfig(feb_phase_ns=phase, n_samples=32, screen_sigma=1.0)
    fb = feb if phase > 0 else None
    new = V.time_window_factor(gi, layer, pe, t, var, ng, nmax, thr, k, win, cfg, fb, chain)
    ref = _reference_factor(gi, layer, pe, t, var, ng, nmax, thr, k, win, cfg, fb, chain)
    assert np.all(new <= 1.0) and np.all(new >= 0.0)
    np.testing.assert_allclose(new, ref, rtol=0, atol=1e-12)
    if window == 4.0:
        assert (ref < 1.0).sum() > 5                                   # the full search is exercised
