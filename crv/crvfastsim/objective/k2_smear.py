"""Track-position smearing of the K2 cosmic rows: the expected response averaged over the tracker line's position
uncertainty at the CRV (user decision 2026-12-20), for ``k2_forecast.cosmic_partial``.

**Why.** The exact chord model treats the tracker line as known to the micron. Its derivative in a transverse move has
integrable but unbounded spikes where a chord grazes a fibre, hole or rounded corner (the boundary term of the substep
mask, scint-fibre-fastsim#32), and the per-crossing Fisher information (the square of that derivative) is then dominated
by a few near-tangent crossings. The tracker does not know the line that well: averaging the response over the line's
position resolution sigma is the physical model, and it is smooth.

**Model.** The whole line is moved by a Gaussian offset delta = (delta_x, delta_z) in the plane of the top sectors (an
isotropic sigma per coordinate; the line direction and its time at y = 0 are kept) and re-intersected with every bar
of every top-sector layer within ``n_sigma`` sigma: neighbouring bars, modules and sectors included. Each (line, bar,
SiPM) row then sees the mixture over delta of the expected response, which is zero where the moved line misses the bar.
The row model keeps the censored log-normal crossing likelihood of ``k2_forecast`` with the mixture's first two moments:

    PE    = E_delta[PE(delta)]                                      expected PE (the jensen mean of the row model)
    v_pos = Var_delta[PE] / PE^2                                    added to the log-PE variance v of the row model
    t     = E_delta[PE t] / PE,  var_t = E_delta[PE (t - t_mean)^2] / PE   var_t added to sigma_t^2

For a bar the line crosses with probability P at a fixed response this gives v_pos = (1 - P) / P, and the row's
information on the line position is then that of the hit/no-hit outcome (P'^2 / (P (1 - P))) rather than that of a
log-normal of width sigma_0 around P times the response, which would overstate it by (1 - P) / (P sigma_0^2).

**Quadrature.** The integral over delta is done on a grid fixed in the bar frame: the line's mid-plane position u runs
over cells whose edges sit at the bar's side faces (and, near a bar end, its end faces), shifted by the chord's
half-extent so that each cell sees a smooth piece of the response (fully inside, partly inside, outside). The geometry
enters only through the Gaussian weights h_k phi_sigma(u_k - X(theta)), X the moved line's mid-plane position in the
bar frame, and through the chord direction and times. The derivative in a transverse move is therefore the
derivative of smooth weights (the integrable spikes integrate out exactly), and only the direction tangents (rotations,
slope scales, about 1/100 of the lever arm) still see the pointwise response derivative.

Across the bar the cells cover the bar's width; along the bar the response is smooth away from the ends (attenuation and
propagation on metre scales, curvature sigma^2 / lambda^2 < 1e-3), so there the line's along-bar position is kept (no
along smear) unless the window X_l +- n_sigma sigma reaches an end. There the response is taken separable,
R(w, l) = B(w) A(l) / R(w*, l*) (transverse structure times attenuation and end profile; (w*, l*) a point inside the
bar), with B on the across cells at l* and A on along cells at w*.

**Cost.** Every bar of a layer class (same along-bar centre, size and table) has the same response in its own frame,
so the cells are evaluated once per (line, layer class) on a representative bar and reused for every bar of the class
in reach, with a first-order correction for its own times and along-bar position. A (line, layer) costs about
``across_cells`` + 2 forward chords (plus about 2 n_sigma / along_step near an end) for any sigma.

**Limitation.** Rows are treated as independent, as in the exact model; the offset delta is common to all bars of a line,
so the hit patterns of a line are correlated. A per-line offset profiled with a Gaussian prior would be the exact
treatment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

B_NODE, A_NODE, STAR_NODE = 0, 1, 2


@dataclass(frozen=True)
class Smear:
    """Track-position smearing: Gaussian sigma per coordinate of the line at the CRV [mm] and the quadrature."""
    sigma_mm: float
    n_sigma: float = 4.0          # reach of the window
    across_cells: int = 8         # cells across a bar's width (inside part)
    along_step: float = 0.5       # along-bar cell width near an end, in sigma
    max_ramp_cells: int = 4       # cells on a partly-inside segment
    min_weight: float = 1e-4      # rows whose Gaussian coverage of the bar is below this are dropped

    def __post_init__(self):
        if not self.sigma_mm > 0:
            raise ValueError("sigma_mm must be positive")


def _cells(breaks, h, ramp=(), max_ramp=4, h_max=np.inf):
    """Midpoint cells of width <= h between consecutive ``breaks``; segments listed in ``ramp`` (indices) get at most
    ``max_ramp`` cells, but never cells wider than ``h_max``. Returns (centres, widths)."""
    c, w = [], []
    for i, (a, b) in enumerate(zip(breaks[:-1], breaks[1:])):
        L = b - a
        if L <= 1e-9:
            continue
        n = max(1, int(np.ceil(L / h - 1e-9)))
        if i in ramp:
            n = max(min(n, max_ramp), int(np.ceil(L / h_max - 1e-9)))
        e = a + L * np.arange(n + 1) / n
        c.append(0.5 * (e[1:] + e[:-1]))
        w.append(np.diff(e))
    if not c:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(c), np.concatenate(w)


def across_cells(HW, r, sm):
    """Cells over the line's mid-plane width position for a bar of half width HW and a chord of width half-extent r:
    breaks at the faces shifted by +-r (fully inside / partly inside / outside). No cell is wider than sigma / 2: the
    midpoint rule on h phi_sigma(u - X) then errs by about 2 exp(-2 pi^2 sigma^2 / h^2) < 1e-15 for any sigma (a fixed
    width of 2 HW / across_cells alone would err by ~30 % at sigma = 2 mm)."""
    br = np.unique(np.array([-HW - r, -abs(HW - r), abs(HW - r), HW + r]))
    ramp = (0, len(br) - 2) if r > 1e-9 else ()
    h_max = 0.5 * sm.sigma_mm
    return _cells(br, min(2 * HW / sm.across_cells, h_max), ramp, sm.max_ramp_cells, h_max)


def along_cells(HL, r, X, sm):
    """Cells along the bar within the window X +- n_sigma sigma, breaks at the ends shifted by +-r."""
    s = sm.sigma_mm
    lo, hi = X - sm.n_sigma * s, X + sm.n_sigma * s
    br = np.array([-HL - r, -HL + r, HL - r, HL + r])
    br = np.unique(np.clip(br, lo, hi))
    ramp = tuple(i for i in range(len(br) - 1) if (br[i] < -HL + r - 1e-9) or (br[i] >= HL - r - 1e-9))
    return _cells(br, sm.along_step * s, ramp, sm.max_ramp_cells, 0.5 * s)


def plan(p, d, geom, sm, sectors):
    """Groups, nodes and (line, bar) pairs of the smeared rows, at the nominal (theta = 0) line. Per sector a dict:

    groups: ``line``, ``rep`` (representative bar), ``near`` (window reaches an end), ``wstar``, ``lstar``;
    nodes: ``grp``, ``kind`` (B_NODE across, A_NODE along, STAR_NODE), ``u`` (cell centre: width for B, length for A),
    ``h`` (cell width);
    pairs: ``grp``, ``bar``."""
    names = list(geom.sector_names)
    l2w, hl, C = geom.local_to_world, geom.halflen, geom.center
    s_ = sm.sigma_mm
    out = {}
    for s in sectors:
        if s not in names:
            continue
        isec = names.index(s)
        G = dict(line=[], rep=[], near=[], wstar=[], lstar=[])
        N = dict(grp=[], kind=[], u=[], h=[])
        Q = dict(grp=[], bar=[])
        for layer in np.unique(geom.layer[geom.sector == isec]):
            idx = np.flatnonzero((geom.sector == isec) & (geom.layer == layer))
            ta, wa, la = l2w[idx[0]]
            if np.any(l2w[idx] != l2w[idx[0]]) or ta != 1:
                raise ValueError(f"{s} layer {layer}: smearing needs bars with the thickness along y, one orientation")
            HW, HL, HT = hl[idx, wa], hl[idx, la], hl[idx, ta]
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = (C[None, idx, ta] - p[:, None, 1]) / d[:, None, 1]
            Xw = p[:, None, wa] + lam * d[:, None, wa] - C[None, idx, wa]
            Xl = p[:, None, la] + lam * d[:, None, la] - C[None, idx, la]
            rw = HT[None, :] * np.abs(d[:, wa] / d[:, 1])[:, None]
            rl = HT[None, :] * np.abs(d[:, la] / d[:, 1])[:, None]
            reach = (np.isfinite(lam) & (np.abs(Xw) < sm.n_sigma * s_ + HW[None] + rw)
                     & (np.abs(Xl) < sm.n_sigma * s_ + HL[None] + rl))
            key = np.round(np.c_[C[idx, la], HW, HL, HT], 6)
            _, cls = np.unique(key, axis=0, return_inverse=True)
            cls = cls.ravel()
            lines_hit = np.flatnonzero(reach.any(1))
            for i in lines_hit:
                for c in np.unique(cls[reach[i]]):
                    js = np.flatnonzero(reach[i] & (cls == c))
                    jr = js[np.argmin(np.abs(Xw[i, js]))]
                    g = len(G["line"])
                    hw, hlen, xw, xl, r_w, r_l = HW[jr], HL[jr], Xw[i, jr], Xl[i, jr], rw[i, jr], rl[i, jr]
                    inner_l = max(hlen - r_l, 0.0)
                    near = bool(abs(xl) + sm.n_sigma * s_ > inner_l)
                    wstar = float(np.clip(xw, -max(hw - r_w - 1.0, 0.0), max(hw - r_w - 1.0, 0.0)))
                    lstar = float(np.clip(xl, -max(inner_l - 1.0, 0.0), max(inner_l - 1.0, 0.0)))
                    G["line"].append(i)
                    G["rep"].append(idx[jr])
                    G["near"].append(near)
                    G["wstar"].append(wstar)
                    G["lstar"].append(lstar)
                    uc, hc = across_cells(hw, r_w, sm)
                    N["grp"] += [g] * len(uc)
                    N["kind"] += [B_NODE] * len(uc)
                    N["u"] += list(uc)
                    N["h"] += list(hc)
                    if near:
                        ua, ha = along_cells(hlen, r_l, xl, sm)
                        N["grp"] += [g] * (len(ua) + 1)
                        N["kind"] += [A_NODE] * len(ua) + [STAR_NODE]
                        N["u"] += list(ua) + [0.0]
                        N["h"] += list(ha) + [0.0]
                    Q["grp"] += [g] * len(js)
                    Q["bar"] += list(idx[js])
        out[s] = dict(line=np.asarray(G["line"], np.int64), rep=np.asarray(G["rep"], np.int64),
                      near=np.asarray(G["near"], bool), wstar=np.asarray(G["wstar"], float),
                      lstar=np.asarray(G["lstar"], float),
                      node_grp=np.asarray(N["grp"], np.int64), node_kind=np.asarray(N["kind"], np.int64),
                      node_u=np.asarray(N["u"], float), node_h=np.asarray(N["h"], float),
                      pair_grp=np.asarray(Q["grp"], np.int64), pair_bar=np.asarray(Q["bar"], np.int64))
    return out


def chunks(pl, max_nodes):
    """Consecutive group ranges whose node count is at most ``max_nodes`` (a group larger than that is a chunk alone)."""
    n_per = np.bincount(pl["node_grp"], minlength=len(pl["line"]))
    out, g0, acc = [], 0, 0
    for g, n in enumerate(n_per):
        if acc and acc + n > max_nodes:
            out.append((g0, g))
            g0, acc = g, 0
        acc += n
    if len(n_per):
        out.append((g0, len(n_per)))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Moments of the mixture and their derivatives

def _phi(x, s):
    return np.exp(-0.5 * (x / s) ** 2) / (s * np.sqrt(2 * np.pi))


def moments(omega, domega, q, dq, t, dt, have):
    """First two moments over cells of the expected PE and time, with derivatives.

    ``omega`` [R, K] cell weights, ``domega`` [R, K, G]; ``q`` log PE [R, K] and ``dq`` [R, K, G]; ``t`` [R, K] mean
    time and ``dt`` [R, K, G]; ``have`` [R, K] (False: the cell gives no light). Returns (log S, d log S, T, dT, v, dv,
    Vt, dVt) with S = sum omega PE, T the PE-weighted mean time, v = Var(PE) / S^2 over the mixture (zero light outside
    the cells), Vt the PE-weighted time variance."""
    P = np.where(have, np.exp(np.where(have, q, 0.0)), 0.0)
    a = omega * P                                                      # [R, K]
    da = domega * P[..., None] + a[..., None] * dq                     # [R, K, G]
    S = a.sum(1)
    Sp = np.where(S > 0, S, 1.0)
    dS = da.sum(1)
    T = (a * t).sum(1) / Sp
    dtc = t - T[:, None]
    dT = ((da * dtc[..., None]).sum(1) + (a[..., None] * dt).sum(1)) / Sp[:, None]
    M2 = (a * P).sum(1)
    dM2 = (da * P[..., None]).sum(1) + (a[..., None] * P[..., None] * dq).sum(1)
    v = M2 / Sp ** 2 - 1.0
    dv = dM2 / Sp[:, None] ** 2 - 2 * M2[:, None] * dS / Sp[:, None] ** 3
    Nt = (a * dtc ** 2).sum(1)
    dNt = (da * dtc[..., None] ** 2).sum(1) + 2 * (a[..., None] * dtc[..., None] * (dt - dT[:, None, :])).sum(1)
    Vt = Nt / Sp
    dVt = dNt / Sp[:, None] - Nt[:, None] * dS / Sp[:, None] ** 2
    neg = v < 0                    # only from quadrature (cell weights summing above 1 on a wide bar)
    v, dv = np.where(neg, 0.0, v), np.where(neg[:, None], 0.0, dv)
    return np.log(Sp), dS / Sp[:, None], T, dT, v, dv, Vt, dVt, S


def weights(u, h, X, dX, s):
    """Cell weights h phi_s(u - X) [R, K] and their derivative through X [R, K, G] (dX [R, G])."""
    om = h * _phi(u - X[:, None], s)
    dom = (om * (u - X[:, None]) / s ** 2)[..., None] * dX[:, None, :]
    return om, dom


# ---------------------------------------------------------------------------------------------------------------------
# Smeared rows of a range of groups

def _padded(idx_of_group, groups):
    """[n_groups, K] node indices per group (-1 pad) from a list of index arrays."""
    K = max([len(x) for x in idx_of_group] + [1])
    out = np.full((len(groups), K), -1, np.int64)
    for i, x in enumerate(idx_of_group):
        out[i, :len(x)] = x
    return out


def evaluate(pl, g0, g1, theta, chord, forward, sm, n_local=9):
    """Smeared rows of groups [g0, g1) of a sector plan ``pl`` at geometry ``theta``.

    ``chord(theta, line, bar)`` -> (loc [n, 9], J [n, 9, n_geo]): the chord inputs of k2_forecast.chord_inputs and their
    geometry Jacobian; ``forward(bar, loc)`` -> (q [n, 4], t [n, 4], J [n, 4, 2, n_local + 2], have [n, 4]): the
    expected log PE and mean time per SiPM of each chord through ``bar`` and their derivatives in the chord inputs (and
    the log attenuation and log speed tangents). Returns a dict of rows (one per (line, bar, SiPM) in reach): ``line``,
    ``bar``, ``sipm``, ``q``, ``t``, ``v`` (relative PE variance of the mixture), ``vt`` (time variance), their
    derivatives ``Dq``, ``Dt``, ``Dv``, ``Dvt`` [n, n_geo + 2] (geometry, then log attenuation and log speed), the
    Gaussian ``coverage`` of the bar and ``xl`` (the line's along-bar position in the bar frame), plus ``n_nodes``."""
    s = sm.sigma_mm
    groups = np.arange(g0, g1)
    qsel = np.flatnonzero((pl["pair_grp"] >= g0) & (pl["pair_grp"] < g1))
    nsel = np.flatnonzero((pl["node_grp"] >= g0) & (pl["node_grp"] < g1))
    pg, pb = pl["pair_grp"][qsel], pl["pair_bar"][qsel]
    loc, J = chord(theta, pl["line"][pg], pb)
    loc, J = np.asarray(loc, np.float64), np.asarray(J, np.float64)
    ng = J.shape[2]
    X = 0.5 * (loc[:, 1:3] + loc[:, 4:6])                       # mid-plane (w, l) in the bar frame
    E = 0.5 * (loc[:, 1:3] - loc[:, 4:6])                       # half-extent (direction)
    dX = 0.5 * (J[:, 1:3] + J[:, 4:6])                          # [Q, 2, ng]
    dE = 0.5 * (J[:, 1:3] - J[:, 4:6])
    # representative pair of each group
    rep_pair = np.full(len(groups), -1, np.int64)
    is_rep = pb == pl["rep"][pg]
    rep_pair[pg[is_rep] - g0] = np.flatnonzero(is_rep)
    if np.any(rep_pair < 0):
        raise RuntimeError("a group without its representative pair")
    # node chords through the representative bar
    ngrp = pl["node_grp"][nsel]
    kind = pl["node_kind"][nsel]
    u = pl["node_u"][nsel]
    near = pl["near"][ngrp]
    r = rep_pair[ngrp - g0]
    wn = np.where(kind == B_NODE, u, pl["wstar"][ngrp])
    ln = np.where(kind == A_NODE, u, np.where(near | (kind == STAR_NODE), pl["lstar"][ngrp], X[r, 1]))
    nloc = loc[r].copy()
    nloc[:, 1], nloc[:, 4] = wn + E[r, 0], wn - E[r, 0]
    nloc[:, 2], nloc[:, 5] = ln + E[r, 1], ln - E[r, 1]
    fq, ft, fJ, fh = forward(pl["rep"][ngrp], nloc)
    fq, ft, fJ, fh = (np.asarray(fq, np.float64), np.asarray(ft, np.float64), np.asarray(fJ, np.float64),
                      np.asarray(fh, bool))
    # per pair: offsets of its own node chords from the representative's, and their geometry tangents
    rq = rep_pair[pg - g0]
    D_fix = np.zeros((len(qsel), n_local))
    D_fix[:, 0], D_fix[:, 3] = loc[:, 0] - loc[rq, 0], loc[:, 3] - loc[rq, 3]
    D_fix[:, 1:3] = E - E[rq]
    D_fix[:, 4:6] = -(E - E[rq])
    D_fix[:, 6:9] = loc[:, 6:9] - loc[rq, 6:9]
    D_mov = D_fix.copy()
    D_mov[:, 2] += X[:, 1] - X[rq, 1]
    D_mov[:, 5] += X[:, 1] - X[rq, 1]
    T_fix = np.zeros((len(qsel), n_local, ng))
    T_fix[:, 0], T_fix[:, 3] = J[:, 0], J[:, 3]
    T_fix[:, 1:3], T_fix[:, 4:6] = dE, -dE
    T_fix[:, 6:9] = J[:, 6:9]
    T_mov = T_fix.copy()
    T_mov[:, 2] += dX[:, 1]
    T_mov[:, 5] += dX[:, 1]
    pnear = pl["near"][pg]

    loc_of = {g: np.flatnonzero(ngrp == g) for g in groups}
    KB = _padded([loc_of[g][kind[loc_of[g]] == B_NODE] for g in groups], groups)
    KA = _padded([loc_of[g][kind[loc_of[g]] == A_NODE] for g in groups], groups)
    KS = _padded([loc_of[g][kind[loc_of[g]] == STAR_NODE] for g in groups], groups)[:, 0]

    def node_values(nidx, D, T):
        """(q, dq, t, dt, have) [Q, K, 4(, G)] of a pair's node chords: the representative's values shifted to first
        order by the pair's own chord offsets D [Q, 9]; tangents through T [Q, 9, ng]."""
        ok = nidx >= 0
        ni = np.where(ok, nidx, 0)
        Jq, Jt = fJ[ni, :, 0], fJ[ni, :, 1]                            # [Q, K, 4, n_local + 2]
        q = fq[ni] + np.einsum("qksi,qi->qks", Jq[..., :n_local], D)
        t = ft[ni] + np.einsum("qksi,qi->qks", Jt[..., :n_local], D)
        dq = np.concatenate([np.einsum("qksi,qig->qksg", Jq[..., :n_local], T), Jq[..., n_local:]], -1)
        dt = np.concatenate([np.einsum("qksi,qig->qksg", Jt[..., :n_local], T), Jt[..., n_local:]], -1)
        have = fh[ni] & ok[..., None]
        return q, dq, t, dt, have

    def mix(nidx, D, T, axis):
        q, dq, t, dt, have = node_values(nidx, D, T)
        ok = nidx >= 0
        h = np.where(ok, pl["node_h"][nsel][np.where(ok, nidx, 0)], 0.0)
        uu = u[np.where(ok, nidx, 0)]
        dXg = np.concatenate([dX[:, axis], np.zeros((len(qsel), 2))], 1)
        om, dom = weights(uu, h, X[:, axis], dXg, s)
        Q_, K_ = nidx.shape
        # rows = (pair, sipm): move the sipm axis next to the pair axis
        rs = lambda a: np.moveaxis(a, 2, 1).reshape((Q_ * 4, K_) + a.shape[3:])  # noqa: E731
        om4 = np.repeat(om[:, None], 4, 1).reshape(Q_ * 4, K_)
        dom4 = np.repeat(dom[:, None], 4, 1).reshape(Q_ * 4, K_, -1)
        return moments(om4, dom4, rs(q), rs(dq), rs(t), rs(dt), rs(have)), om.sum(1)

    DB = np.where(pnear[:, None], D_fix, D_mov)
    TB = np.where(pnear[:, None, None], T_fix, T_mov)
    (lS, dlS, Tm, dTm, v, dv, Vt, dVt, S), cov = mix(KB[pg - g0], DB, TB, 0)
    good = S > 0
    cov4 = np.repeat(cov, 4)
    if np.any(pnear):
        (lSa, dlSa, Ta, dTa, va, dva, Vta, dVta, Sa), cova = mix(KA[pg - g0], D_fix, T_fix, 1)
        qs, dqs, ts, dts, hs = node_values(KS[pg - g0][:, None], D_fix, T_fix)
        qs, dqs, ts, dts, hs = qs[:, 0].ravel(), dqs[:, 0].reshape(-1, ng + 2), ts[:, 0].ravel(), \
            dts[:, 0].reshape(-1, ng + 2), hs[:, 0].ravel()
        n4 = np.repeat(pnear, 4)
        lS = np.where(n4, lS + lSa - qs, lS)
        dlS = np.where(n4[:, None], dlS + dlSa - dqs, dlS)
        Tm = np.where(n4, Tm + Ta - ts, Tm)
        dTm = np.where(n4[:, None], dTm + dTa - dts, dTm)
        dv = np.where(n4[:, None], dv * (1 + va)[:, None] + (1 + v)[:, None] * dva, dv)
        v = np.where(n4, (1 + v) * (1 + va) - 1, v)
        Vt = np.where(n4, Vt + Vta, Vt)
        dVt = np.where(n4[:, None], dVt + dVta, dVt)
        good &= ~n4 | ((Sa > 0) & hs)
        cov4 = np.where(n4, cov4 * np.repeat(cova, 4), cov4)
    keep = good & (cov4 >= sm.min_weight) & np.isfinite(lS)
    pr = np.repeat(np.arange(len(qsel)), 4)[keep]
    return dict(line=pl["line"][pg][pr], bar=pb[pr], sipm=np.tile(np.arange(4), len(qsel))[keep], q=lS[keep],
                t=Tm[keep], v=v[keep], vt=Vt[keep], Dq=dlS[keep], Dt=dTm[keep], Dv=dv[keep], Dvt=dVt[keep],
                coverage=cov4[keep], xl=X[pr, 1], n_nodes=len(nsel), n_pairs=len(qsel))
