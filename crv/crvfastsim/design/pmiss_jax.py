"""veto.p_miss on the JAX device (p_miss backend "jax"): groups, the k-of-N rule, the finder's slope and cluster-PE
cuts and the time window, in one device call per block; per-design constants (cuts per sector, finder positions per
bar) are the only host work, and the host gets back P_miss per track and P_coinc per group.

The model and every step are veto.p_miss's (its host code is the validation twin), with these device forms:
  - groups (track, sector or coincidence group): a stable sort of the keys, dense ids in key order, as np.unique;
  - per-cell sums (expected PE per group, layer and end; the chain hits' PE-weighted times; the cluster PE) and the
    per-track product of 1 - P_coinc in NumPy's own order (hepsimkernels.device.sums.add_at_ordered), so they equal
    the host's bit for bit;
  - the finder's combination search: hepsimkernels.combos_jax, the same decisions as veto._combination_ok;
  - the time window: the candidates, their slots, the FEB slots and the screening on the device, the keyed samples
    (hepsimkernels.device.rng, veto's splitmix64 streams: the same draws) and the window search
    (hepsimkernels.coincidence_jax) in tiers of the candidate count, a chunk of groups at a time.
P_miss is float64 in both chain dtypes, as on the host. It differs from the host by float rounding only: the Poisson
tails (jax.scipy gammaincc vs SciPy's pdtr), the Poisson-binomial recurrence and the pattern sums (XLA may fuse a
multiply and an add), and the Box-Muller draws (device log / cos); a discrete decision (a candidate, a slope, a window
edge) moves only when its operands sit within a few ulp of the cut. Bound: |P_miss - host| <= 1e-12 per track.

Supported: the finder's stock slope test with the "any" rectangle search (prisms "weighted" or "most_lit", x_corr),
no finder, coincidence groups, the time window with track keys (with or without the FEB phase). The diagnostic
finder options slope_test "line" and rect_finder "most_lit", and the time window without keys, stay on the host
(supported() says which; backend "auto" then uses the host).
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from hepsimkernels import combos, combos_jax
from hepsimkernels import coincidence_jax as CJ
from hepsimkernels.device import rng as KR
from hepsimkernels.device import compact, keysort, sums
from hepsimlib.likelihood.coincidence import p_at_least_k

jax.config.update("jax_enable_x64", True)

_PDTR_NEG = float("nan")    # scipy.special.pdtr(k < 0, m): NaN (veto.p_coincidence with a threshold <= 0)
MAX_TIERS = 1 << 10         # candidates per (group, side) the window search takes before it reports an overflow


def supported(finder, timing):
    """None if p_miss runs on the device with this finder and timing, else the reason it does not."""
    if finder is not None:
        if finder.get("slope_test", "stock") != "stock":
            return f"finder slope_test {finder.get('slope_test')!r}"
        if finder.get("rect_finder", "any") != "any":
            return f"finder rect_finder {finder.get('rect_finder')!r}"
        if finder.get("prism_positions", "weighted") not in ("weighted", "most_lit"):
            return f"finder prism_positions {finder.get('prism_positions')!r}"
    if timing is not None and timing.get("key") is None:
        return "time window without track keys"
    return None


def _pad_size(n, lo=1024):
    """Padded row count for n rows: the smallest of 2^k x (1, 1.25, 1.5, 1.75) that holds n (at least lo, a power of
    two). Quarter-octave steps pad by at most 25 % (a power of two by up to 100 %) for four compiled shapes per
    octave; the results do not depend on the padding."""
    n = max(int(n), lo)
    b = 1 << (n - 1).bit_length()
    if b <= lo:
        return b
    h = b >> 1
    for q in (5, 6, 7):
        if (h >> 2) * q >= n:
            return (h >> 2) * q
    return b


def _pdtr(kk, mu):
    """scipy.special.pdtr(kk, mu) for integer-valued kk: P(N <= kk), N ~ Poisson(mu); NaN for kk < 0."""
    return jnp.where(kk < 0, _PDTR_NEG, jax.scipy.special.gammaincc(jnp.maximum(kk, 0.0) + 1.0, mu))


def finder_inputs(dg, bar, x_corr=None):
    """Per-crossing finder constants (no per-design cache, no per-bar shapes in the jitted call): x, y
    (veto.finder_positions of the crossed bars), triangle, x correction; and whether the design has prisms."""
    from . import veto as V
    bar = np.asarray(bar, np.int64)
    fx, fy = V.finder_positions(dg, bar)
    tri = np.zeros(len(bar), bool) if dg.orient is None else np.asarray(dg.triangle, bool)[bar]
    xc = None if x_corr is None else np.asarray(x_corr, np.float64)[bar]
    prisms = dg.orient is not None and bool(np.any(dg.triangle))
    return np.asarray(fx, np.float64), np.asarray(fy, np.float64), tri, xc, prisms


def _mix(x):
    return KR.splitmix64(x, jnp)


@partial(jax.jit, static_argnames=("M", "NT", "nsec", "nmax", "grouped", "fmode", "tmode"))
def _pmiss(a, M, NT, nsec, nmax, grouped, fmode, tmode):
    """The device body (module docstring). a: dict of device arrays; fmode: None or (prisms, weighted, rect, xcorr);
    tmode: None or (n_samples, sipms_per_end, phase, KF, BMAX)."""
    valid = a["valid"]
    track, sector, layer = a["track"], a["sector"], a["layer"]
    pe = a["pe"]
    gsec = a["gmap"][sector]
    SENT = NT * nsec
    grp = jnp.where(valid, track * nsec + gsec, SENT)
    o = keysort.stable_order(grp, SENT)
    gk = grp[o]
    start = jnp.concatenate([jnp.ones(1, bool), gk[1:] != gk[:-1]])
    gid_s = jnp.cumsum(start) - 1
    gi = jnp.zeros(M, jnp.int64).at[o].set(gid_s)
    ng = jnp.sum(start & valid[o])
    ug = jnp.full(M, SENT, jnp.int64).at[jnp.where(start, gid_s, M)].set(gk, mode="drop")
    gvalid = jnp.arange(M) < ng
    gs = jnp.where(gvalid, ug % nsec, 0)
    gt = jnp.where(gvalid, ug // nsec, NT)
    cell = gi * nmax + layer
    mu = sums.add_at_ordered(jnp.zeros((M * nmax, 2)), cell, pe, valid).reshape(M, nmax, 2)
    thr_sec, k_sec = a["thr_sec"], a["k_sec"]
    if not grouped:
        thr_g = jnp.broadcast_to(thr_sec[gs][:, None], (M, nmax))
        k_g = k_sec[gs]
    else:
        lay_min = jnp.full(M * nmax, jnp.inf).at[jnp.where(valid, cell, M * nmax)].min(thr_sec[sector], mode="drop")
        lay_min = lay_min.reshape(M, nmax)
        thr_g = jnp.where(jnp.isfinite(lay_min), lay_min, thr_sec[gs][:, None])
        k_g = jnp.full(M, np.iinfo(np.int64).max, jnp.int64).at[jnp.where(valid, gi, M)].min(
            k_sec[sector], mode="drop")
    kk = jnp.ceil(thr_g) - 1.0
    below = jnp.where(mu > 0, _pdtr(kk[:, :, None], mu), 1.0)
    pl = 1.0 - below[:, :, 0] * below[:, :, 1]
    pc = p_at_least_k(pl, jnp.where(gvalid, jnp.minimum(k_g, nmax), 0))
    flags = jnp.zeros(2, bool)
    if fmode is not None:
        pc = pc * _finder(a, gi, cell, gvalid, thr_g, k_g, gs, sector, M, nmax, grouped, fmode)
    if tmode is not None:
        twf, flags = _time_window(a, gi, cell, gvalid, mu, thr_g, k_g, gs, sector, M, nmax, grouped, tmode)
        pc = pc * twf
    out = sums.multiply_at_ordered(jnp.ones(NT), jnp.where(gvalid, gt, 0), 1.0 - pc, gvalid)
    return out, pc, ug, ng, flags


def _group_cut(a, name, gi, valid, sector, gs, M, grouped, red):
    v = a[name]
    if not grouped:
        return v[gs]
    init = -jnp.inf if red == "max" else jnp.inf
    o = jnp.full(M, init)
    tgt = jnp.where(valid, gi, M)
    return o.at[tgt].max(v[sector], mode="drop") if red == "max" else o.at[tgt].min(v[sector], mode="drop")


def _finder(a, gi, cell, gvalid, thr_g, k_g, gs, sector, M, nmax, grouped, fmode):
    """veto.finder_factor (slope_test stock, rect_finder any) per group [M]."""
    prisms, weighted, rect, xcorr = fmode
    valid = a["valid"]
    pes = a["pe"]
    pet = pes[:, 0] + pes[:, 1]
    lo = _group_cut(a, "min_slope", gi, valid, sector, gs, M, grouped, "min")
    hi = _group_cut(a, "max_slope", gi, valid, sector, gs, M, grouped, "max")
    msd = _group_cut(a, "max_slope_diff", gi, valid, sector, gs, M, grouped, "max")
    min_pe = _group_cut(a, "min_pe", gi, valid, sector, gs, M, grouped, "min")
    NC = M * nmax
    fx, fy, tri = a["fx"], a["fy"], a["tri"]                                   # per crossing [M]
    xc = a["xcorr"] if xcorr else None
    lit_l = jnp.zeros(NC, bool).at[jnp.where(valid, cell, NC)].max(pet > 0, mode="drop")
    m_g = jnp.minimum(k_g, lit_l.reshape(M, nmax).sum(1))
    ok = jnp.zeros(M, bool)
    if prisms:
        tri_g = jnp.zeros(M, bool).at[jnp.where(valid, gi, M)].max(tri, mode="drop")
        # the most-lit crossing of each (group, layer): lexsort((-pet, layer, gi))'s first row per cell
        o1 = jnp.argsort(-pet, stable=True)
        key = jnp.where(valid, cell, NC)[o1]
        o2 = keysort.stable_order(key, NC)
        perm, ks = o1[o2], key[o2]
        first = jnp.concatenate([jnp.ones(1, bool), ks[1:] != ks[:-1]]) & (ks < NC)
        rowc = jnp.full(NC, -1, jnp.int64).at[jnp.where(first, ks, NC)].set(perm, mode="drop")
        has = rowc >= 0
        r_ = jnp.where(has, rowc, 0)
        x = fx[r_]
        y = fy[r_]
        if weighted:
            w = jnp.maximum(pet, 1e-12)
            sw, sx = sums.add_at_ordered(jnp.zeros((NC, 2)), cell, jnp.stack([w, w * fx], 1), valid).T
            x = jnp.where(tri[r_], sx / jnp.where(has, sw, 1.0), x)
        if xcorr:
            x = x - xc[r_]
        gc = jnp.arange(NC) // nmax
        lc = jnp.arange(NC) % nmax
        for sd in (0, 1):
            side_pe = jnp.zeros(NC).at[jnp.where(valid, cell, NC)].add(pes[:, sd], mode="drop")
            lit = has & (side_pe > 0) & tri_g[gc]
            ok = ok | combos_jax.combination_ok(gc, lc, x, y, lit, lo, hi, msd, m_g, M, nmax)
    else:
        tri_g = jnp.zeros(M, bool)
    if rect:
        xa = fx - xc if xcorr else fx
        thr_x = thr_g[gi, a["layer"]]
        frac = a["finder_frac"]
        for sd in (0, 1):
            p_s = pes[:, sd]
            top = jnp.zeros(NC).at[jnp.where(valid, cell, NC)].max(p_s, mode="drop")
            cand = valid & (p_s > 0) & ((p_s >= frac * thr_x) | (p_s >= top[cell])) & ~tri_g[gi]
            o = jnp.argsort(-p_s, stable=True)                     # most-lit first per (group, layer)
            ok = ok | combos_jax.combination_ok(gi[o], a["layer"][o], xa[o], fy[o], cand[o], lo, hi, msd, m_g, M,
                                                nmax)
    tot = sums.add_at_ordered(jnp.zeros(M), gi, pet, valid)
    m = jnp.ceil(min_pe)
    p_pe = jnp.where(m > 0, 1.0 - _pdtr(jnp.maximum(m - 1.0, 0.0), tot), 1.0)
    return ok * p_pe


def _time_window(a, gi, cell, gvalid, mu, thr_g, k_g, gs, sector, M, nmax, grouped, tmode):
    """veto.time_window_factor with track keys, per group [M], and the overflow flags (K above BMAX, FEBs above
    KF)."""
    S, ns, phase_on, KF, BMAX = tmode
    valid = a["valid"]
    layer = a["layer"]
    pe, tt, vv = a["pe"], a["t"], a["var"]
    chain = a["chain"]
    febx = a["feb"]
    NC = M * nmax
    P = 1 << nmax
    W = _group_cut(a, "window", gi, valid, sector, gs, M, grouped, "max")
    key_g = jnp.zeros(M, jnp.uint64).at[jnp.where(valid, gi, M)].set(a["key"], mode="drop")
    key_g = _mix(key_g ^ a["salt"][gs])
    kk = _mix(key_g ^ _mix(a["seed"]))
    thr_x = thr_g[gi, layer]
    lit = mu > 0
    p = jnp.where(lit, 1.0 - _pdtr(jnp.ceil(thr_g)[:, :, None] - 1.0, jnp.where(lit, mu, 1.0)), 0.0)   # [G, N, 2]
    k32 = jnp.minimum(k_g, 1 << 30).astype(jnp.int32)
    s0c, s0, cc, osd = a["sigma0_chain"], a["sigma0"], a["c"], a["offset_sd"]
    frac, ssig, phase = a["tw_frac"], a["screen_sigma"], a["phase"]
    if phase_on:                       # FEB slots of every group (distinct FEBs of its crossings, ascending)
        FB = a["feb_bound"]
        fkey = jnp.where(valid, gi * FB + febx, M * FB)
        of = jnp.argsort(fkey, stable=True)
        fk = fkey[of]
        fnew = jnp.concatenate([jnp.ones(1, bool), fk[1:] != fk[:-1]]) & (fk < M * FB)
        gnew = jnp.concatenate([jnp.ones(1, bool), (fk[1:] // FB) != (fk[:-1] // FB)])
        rank_all = jnp.cumsum(fnew) - 1
        rank_g0 = jax.lax.cummax(jnp.where(gnew, rank_all, 0))
        fslot = jnp.zeros(M, jnp.int64).at[of].set(rank_all - rank_g0)          # rank among the group's FEBs
        nfeb = jnp.zeros(M, jnp.int32).at[jnp.where(fnew, fk // FB, M)].add(1, mode="drop")
        multi = nfeb > 1
        over_kf = jnp.any(gvalid & (nfeb > KF))
    else:
        fslot, multi, over_kf = None, jnp.zeros(M, bool), jnp.zeros((), bool)
    CAPC = (1 + ns) * M
    q_win, p_now, safe = [], [], []
    over_b = jnp.zeros((), bool)
    pbs = []
    sides = []
    for sd in (0, 1):
        p_s, t_s, v_s = pe[:, sd], tt[:, sd], vv[:, sd]
        # chain candidates: one per (group, layer) cell with lit chain crossings, PE-weighted
        ch = valid & chain & (p_s > 0)
        n_eff = jnp.maximum(p_s, jnp.maximum(thr_x, 1.0))
        jv = s0c ** 2 + cc ** 2 * v_s / n_eff + osd ** 2 / max(int(ns), 1)
        # one ordered sum for the three per-cell sums (same cells and rows: one sort and one set of passes)
        mu_c, Tn, Vn = sums.add_at_ordered(jnp.zeros((NC, 3)), cell, jnp.stack([p_s, p_s * t_s, p_s ** 2 * jv], 1),
                                           ch).T
        chc = jnp.zeros(NC, bool).at[jnp.where(ch, cell, NC)].set(True, mode="drop")
        mu_cs = jnp.where(chc, mu_c, 1.0)
        Tc = Tn / mu_cs
        Vc = Vn / mu_cs ** 2
        chc2 = chc.reshape(M, nmax)
        nch = chc2.sum(1)
        cslot = (jnp.cumsum(chc2, 1) - chc2).reshape(NC)                  # rank among the group's chain cells
        # single counters: one candidate per SiPM of every kept end
        single = valid & ~chain & (p_s > 0)
        top = jnp.zeros(NC).at[jnp.where(single, cell, NC)].max(p_s, mode="drop")
        sx = single & ((p_s >= frac * thr_x) | (p_s >= top[cell]))
        n1 = jnp.maximum(p_s / ns, 1.0)
        jv1 = s0 ** 2 + cc ** 2 * v_s / n1 + osd ** 2
        nsx = jnp.zeros(M, jnp.int64).at[jnp.where(sx, gi, M)].add(1, mode="drop")
        rsx = sums.ranks(gi, sx, M)
        K = nch + ns * nsx                                                 # candidates per group on this side
        cstart = jnp.concatenate([jnp.zeros(1, jnp.int64), jnp.cumsum(K)[:-1]])
        # flat candidate arrays in slot order: per group, its chain cells by layer, then SiPM 0 of its kept ends in
        # crossing order, SiPM 1, ...
        cpos_ch = jnp.where(chc, cstart[jnp.arange(NC) // nmax] + cslot, CAPC)
        cT = jnp.zeros(CAPC).at[cpos_ch].set(Tc, mode="drop")
        cV = jnp.zeros(CAPC).at[cpos_ch].set(Vc, mode="drop")
        cL = jnp.zeros(CAPC, jnp.int32).at[cpos_ch].set((jnp.arange(NC) % nmax).astype(jnp.int32), mode="drop")
        cG = jnp.full(CAPC, M, jnp.int64).at[cpos_ch].set(jnp.arange(NC) // nmax, mode="drop")
        sxpos = []
        for q in range(ns):
            ps_ = jnp.where(sx, cstart[gi] + nch[gi] + q * nsx[gi] + rsx, CAPC)
            sxpos.append(ps_)
            cT = cT.at[ps_].set(t_s, mode="drop")
            cV = cV.at[ps_].set(jv1, mode="drop")
            cL = cL.at[ps_].set(layer.astype(jnp.int32), mode="drop")
            cG = cG.at[ps_].set(gi, mode="drop")
        cS = jnp.sqrt(cV)
        live_c = cG < M
        big = jnp.full(M, -jnp.inf).at[jnp.where(live_c, cG, M)].max(cT + ssig * cS, mode="drop")
        small = jnp.full(M, jnp.inf).at[jnp.where(live_c, cG, M)].min(cT - ssig * cS, mode="drop")
        safe.append(~((big - small + jnp.where(multi, phase, 0.0)) > W))
        pb = CJ.pattern_probs(p[:, :, sd], nmax)                           # [G, P]
        pbs.append(pb)
        p_now.append(CJ.p_at_least(pb, k_g, nmax))
        if phase_on:                                                       # FEB weights per candidate [CAPC, KF]
            fs = jnp.minimum(fslot, KF - 1)
            Af = sums.add_at_ordered(jnp.zeros(CAPC * KF), jnp.where(ch, cpos_ch[cell] * KF + fs, 0),
                                     p_s / jnp.where(ch, mu_c[cell], 1.0), ch & (cpos_ch[cell] < CAPC))
            for ps_ in sxpos:
                Af = Af.at[jnp.where(ps_ < CAPC, ps_ * KF + fs, CAPC * KF)].set(1.0, mode="drop")
            Af = Af.reshape(CAPC, KF)
        else:
            Af = None
        sides.append((cT, cS, cL, K, cstart, Af))
    todo = gvalid & ~(safe[0] & safe[1])
    for sd in (0, 1):
        cT, cS, cL, K, cstart, Af = sides[sd]
        need = todo & ~safe[sd] & (K > 0)
        over_b = over_b | jnp.any(need & (K > BMAX))
        qs = jnp.zeros((M, S))
        b = 2
        km1 = jnp.maximum(K, 2).astype(jnp.int64) - 1                 # tier: the smallest power of two >= K (integer)
        tb = jnp.left_shift(jnp.int64(1), 64 - jax.lax.clz(km1))
        over_b = over_b | jnp.any(need & (tb > BMAX))
        while b <= BMAX:
            ch_ = min(CJ.window_chunk(S, P, b), M)                # never more slots per chunk than groups

            def body(acc, idx, live, b=b, sd=sd, cT=cT, cS=cS, cL=cL, K=K, cstart=cstart, Af=Af):
                j = jnp.arange(b)
                lv = live[:, None] & (j[None, :] < K[idx][:, None])
                pos = jnp.where(lv, cstart[idx][:, None] + j[None, :], 0)
                T, Sd, L = cT[pos], cS[pos], jnp.where(lv, cL[pos], 0)
                s_ = jnp.arange(S, dtype=jnp.uint64)
                ctr = (s_[:, None] << jnp.uint64(40)) | (jnp.uint64(sd) << jnp.uint64(20)) | \
                    jnp.arange(b, dtype=jnp.uint64)[None, :]
                z = KR.keyed_normal(kk[idx], 1, ctr, jnp.float64, xp=jnp)            # [c, S, b]
                ts = T[:, None, :] + Sd[:, None, :] * z
                if phase_on:
                    f_ = jnp.arange(KF, dtype=jnp.uint64)
                    U = KR.keyed_uniform(kk[idx], 0, (s_[:, None] << jnp.uint64(20)) | f_[None, :], jnp.float64,
                                         xp=jnp) * phase
                    A = jnp.where(lv[:, :, None], Af[pos], 0.0)
                    ts = ts + jnp.einsum("gsf,gkf->gsk", U, A, precision=jax.lax.Precision.HIGHEST)
                ts = jnp.where(lv[:, None, :], ts, jnp.nan)
                q = CJ.window_q(ts, L, lv, W[idx], k32[idx], pbs[sd][idx], nmax)
                return acc.at[jnp.where(live, idx, M)].set(q, mode="drop")
            qs = compact.foreach_chunk(need & (tb == b), ch_, body, qs)
            b *= 2
        q_win.append(jnp.where(need[:, None], qs, p_now[sd][:, None]))
    num = (1.0 - (1.0 - q_win[0]) * (1.0 - q_win[1])).mean(1)
    den = 1.0 - (1.0 - p_now[0]) * (1.0 - p_now[1])
    f = jnp.where(den > 0, jnp.minimum(num / jnp.where(den > 0, den, 1.0), 1.0), 1.0)
    f = jnp.where(todo, f, 1.0)
    return f, jnp.stack([over_b, over_kf])


_CAPS = {"KF": 8, "BMAX": 64}     # grown process-wide on overflow (a later block starts at the larger shapes)


class CapacityError(ValueError):
    """A group has more time-window candidates on one side than MAX_TIERS (veto.p_miss "auto" runs it on the host)."""


def p_miss(n_tracks, track, sector, layer, pe_sides, n_layers_sec, thr_sec, k_sec, finder=None, group=None,
           timing=None, tw_cache=None):
    """veto.p_miss on the device (module docstring): the same arguments and returns. tw_cache is accepted and not
    used (the time window is part of the one device call)."""
    from . import veto as V
    why = supported(finder, timing)
    if why is not None:
        raise ValueError(f"p_miss backend 'jax' does not support {why}: use backend 'numpy' or 'auto'")
    nsec = len(n_layers_sec)
    nmax = int(np.max(n_layers_sec)) if nsec else 1
    out = np.ones(n_tracks)
    m = len(track)
    if not m:
        return out, (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
    sector = np.asarray(sector, np.int64)
    if group is not None:
        group = np.asarray(group, np.int64)
        if group.shape != (nsec,) or np.any(group[group] != group):
            raise ValueError("group must map every sector to a representative sector of its group")
    layer = np.asarray(layer, np.int64)
    M = _pad_size(m)
    NT = _pad_size(n_tracks + 1)

    def pad(x, fill=0, dtype=None):
        x = np.asarray(x) if dtype is None else np.asarray(x, dtype)
        o = np.full((M,) + x.shape[1:], fill, x.dtype)
        o[:m] = x
        return jnp.asarray(o)
    a = dict(valid=pad(np.ones(m, bool), False), track=pad(track, 0, np.int64), sector=pad(sector, 0, np.int64),
             layer=pad(layer, 0, np.int64), pe=pad(pe_sides, 0.0, np.float64),
             gmap=jnp.asarray(np.arange(nsec) if group is None else group),
             thr_sec=jnp.asarray(np.asarray(thr_sec, np.float64)), k_sec=jnp.asarray(np.asarray(k_sec, np.int64)))
    fmode = None
    if finder is not None:
        bar = np.asarray(finder["bar"], np.int64)
        fx, fy, tri, xc, prisms = finder_inputs(finder["dg"], bar, finder.get("x_corr"))
        weighted = finder.get("prism_positions", "weighted") == "weighted"
        xcorr = finder.get("x_corr") is not None
        frac = finder.get("candidate_min_frac", None if timing is None else timing["cfg"].candidate_min_frac)
        if frac is None:
            frac = V.TimeWindowConfig.candidate_min_frac
        rect = bool(not prisms or not tri.all())
        a.update(fx=pad(fx, 0.0), fy=pad(fy, 0.0), tri=pad(tri, False), xcorr=pad(xc, 0.0) if xcorr else jnp.zeros(1),
                 finder_frac=jnp.float64(frac))
        for kk_ in ("min_slope", "max_slope", "max_slope_diff", "min_pe"):
            a[kk_] = jnp.asarray(np.asarray(finder[kk_], np.float64))
        fmode = (prisms, weighted, rect, xcorr)
    tmode = None
    if timing is not None:
        cfg = timing["cfg"]
        if nmax > V._MAX_PATTERN_LAYERS:
            raise ValueError(f"time window: at most {V._MAX_PATTERN_LAYERS} layers per group, got {nmax}")
        phase_on = timing.get("feb") is not None and float(cfg.feb_phase_ns) > 0
        feb = np.zeros(m, np.int64) if timing.get("feb") is None else np.asarray(timing["feb"], np.int64)
        salt = timing.get("salt")
        salt = V._mix(np.arange(nsec, dtype=np.uint64)) if salt is None else np.asarray(salt, np.uint64)
        a.update(t=pad(timing["t"], 0.0, np.float64), var=pad(timing["var"], 0.0, np.float64),
                 chain=pad(np.ones(m, bool) if timing.get("chain") is None else timing["chain"], False, bool),
                 feb=pad(feb, 0, np.int64), key=pad(timing["key"], 0, np.uint64), salt=jnp.asarray(salt),
                 window=jnp.asarray(np.asarray(timing["window"], np.float64)), seed=jnp.uint64(int(cfg.seed)),
                 sigma0=jnp.float64(cfg.sigma0), sigma0_chain=jnp.float64(cfg.sigma0_chain), c=jnp.float64(cfg.c),
                 offset_sd=jnp.float64(cfg.offset_sd), tw_frac=jnp.float64(cfg.candidate_min_frac),
                 screen_sigma=jnp.float64(cfg.screen_sigma),
                 phase=jnp.float64(float(cfg.feb_phase_ns) if timing.get("feb") is not None else 0.0),
                 feb_bound=jnp.int64(int(feb.max(initial=0)) + 1))
        tmode = [int(cfg.n_samples), max(int(cfg.sipms_per_end), 1), phase_on, _CAPS["KF"], _CAPS["BMAX"]]
    while True:
        res = _pmiss(a, M, NT, nsec, nmax, group is not None, fmode, None if tmode is None else tuple(tmode))
        flags = np.asarray(res[4])
        if not flags.any():
            break
        if flags[0]:
            if tmode[4] >= MAX_TIERS:
                raise CapacityError(f"time window: a group has more than {MAX_TIERS} candidates on one side")
            _CAPS["BMAX"] = tmode[4] = tmode[4] * 2
        if flags[1]:
            _CAPS["KF"] = tmode[3] = tmode[3] * 2
    out_d, pc_d, ug_d, ng_d, _ = res
    ng = int(ng_d)
    out = np.asarray(out_d)[:n_tracks]
    pc = np.asarray(pc_d)[:ng]
    ug = np.asarray(ug_d)[:ng]
    gt, gs = ug // nsec, ug % nsec
    if group is None:
        return out, (gt, gs, pc)
    mem = np.unique(np.asarray(track, np.int64) * nsec + sector)
    mt, ms = mem // nsec, mem % nsec
    return out, (mt, ms, pc[np.searchsorted(ug, mt * nsec + group[ms])])
