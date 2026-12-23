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
The rows are a pair-level hurdle (user decisions 2026-12-22): the moved line crosses the bar or not, one Bernoulli
outcome per (line, bar) pair shared by the pair's SiPM rows, and given a crossing each SiPM row follows the censored
log-normal of ``k2_forecast``, independently of the others, with the moments of the response over the crossing offsets:

    P     = P_delta(the moved line's chord meets the bar)           Gaussian mass of |X_w| < HW + r_w and
                                                                    |X_l| < HL + r_l; X the mid-plane position, r the
                                                                    chord's half extent
    PE    = E_delta[PE(delta) | crossing]                           expected PE given a crossing (the jensen mean; an
                                                                    offset that crosses without light counts as 0)
    v_pos = log(1 + Var_delta[PE | crossing] / PE^2)                the log-normal with these moments: added to the
                                                                    log-PE variance of the row model
    t     = E_delta[PE t] / E_delta[PE],  var_t = E_delta[PE (t - t_mean)^2] / E_delta[PE]   var_t added to sigma_t^2

A pair is silent if the line does not cross (1 - P) or crosses and every SiPM misses (P prod_k m_k); the information of
the pair in its SiPMs' predictors and log P is ``k2_forecast._pair_hurdle_information``. For a signal always seen the
information on the line position is that of the crossing outcome, P'^2 / (P (1 - P)), once per bar however many SiPMs
read it; a single censored log-normal around P times the response with the relative variance (1 - P) / P added would
not carry it (at 40 PE and a 5 PE threshold, P = 0.01: 1e-7 of it with the variance added as is, 0.012 with
log(1 + v)).

**Quadrature.** The integral over delta is done on a grid fixed in the bar frame: the line's mid-plane position u runs
over cells whose edges sit at the bar's side faces (and, near a bar end, its end faces), shifted by the chord's
half-extent so that each cell sees a smooth piece of the response (fully inside, partly inside, outside). The geometry
enters only through the Gaussian weights, the exact Gaussian mass of each cell about X(theta) (X the moved line's
mid-plane position in the bar frame; the masses of the cells sum to that of the crossing interval), and through the
chord direction and times. The derivative in a transverse move is therefore the
derivative of smooth weights (the integrable spikes integrate out exactly), and only the direction tangents (rotations,
slope scales, about 1/100 of the lever arm) still see the pointwise response derivative. Each cell takes the response
at its centre; on the partly-inside segments, where the PE is linear in u and vanishes at the shifted face, the
cell's own spread is added to the second moment exactly (``ramp_spread``: E_cell[PE^2] = PE_c^2 (1 + h^2 / 12 d^2)).

Across the bar the cells cover the bar's width; along the bar the response is smooth away from the ends (attenuation and
propagation on metre scales, curvature sigma^2 / lambda^2 < 1e-3), so there the cells keep the line's along-bar position
and the along offset enters through the response's slopes, log-linear in PE and linear in time: the spreads s^2 (d log
PE / dl)^2 and s^2 (dt / dl)^2 (the latter a few % of sigma_t^2 at tens of mm, since light propagation makes the time
linear in the along position) and the matching mean shifts, in closed form. Where the window X_l +- n_sigma sigma reaches
an end the response is taken separable, R(w, l) = B(w) A(l) / R(w*, l*) (transverse structure times attenuation and end
profile; (w*, l*) a point inside the bar), with B on the across cells at l* and A on along cells at w*.

**Cost.** Every bar of a layer class (same along-bar centre, size and table) has the same response in its own frame,
so the cells are evaluated once per (line, layer class) on a representative bar and reused for every bar of the class
in reach, with a first-order correction for its own times and along-bar position. A (line, layer) costs about
``across_cells`` + 2 forward chords (plus about 2 n_sigma / along_step near an end) for any sigma.

**Limitation.** The SiPMs of a bar share its crossing; different bars of a line are treated as independent pairs. The
offset delta is common to all bars of a line (neighbouring bars of a layer are nearly exclusive, bars of stacked layers
nearly coincident), so their crossing outcomes are correlated too. A per-line offset profiled with a Gaussian prior would
be the exact treatment.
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
    min_weight: float = 1e-4      # (line, bar) pairs whose crossing probability is below this are dropped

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
    """Cells along the bar within the window X +- n_sigma sigma, breaks at the ends shifted by +-r; where the crossing
    interval [-HL - r, HL + r] extends past the window, one tail cell covers the rest of it, so the cells' masses sum
    to the crossing probability (the tail's mass is below Phi(-n_sigma), its response that of its centre)."""
    s = sm.sigma_mm
    lo, hi = X - sm.n_sigma * s, X + sm.n_sigma * s
    br = np.array([-HL - r, -HL + r, HL - r, HL + r])
    br = np.unique(np.clip(br, lo, hi))
    ramp = tuple(i for i in range(len(br) - 1) if (br[i] < -HL + r - 1e-9) or (br[i] >= HL - r - 1e-9))
    c, w = _cells(br, sm.along_step * s, ramp, sm.max_ramp_cells, 0.5 * s)
    for a, b in ((-HL - r, min(lo, HL + r)), (max(hi, -HL - r), HL + r)):
        if b - a > 1e-9:
            c, w = np.r_[c, 0.5 * (a + b)], np.r_[w, b - a]
    return c, w


def plan(p, d, geom, sm, sectors):
    """Groups, nodes and (line, bar) pairs of the smeared rows, at the nominal (theta = 0) line. Per sector a dict:

    groups: ``line``, ``rep`` (representative bar), ``near`` (window reaches an end), ``wstar``, ``lstar``, ``hw``,
    ``hl`` (the class's half width and half length);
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
        G = dict(line=[], rep=[], near=[], wstar=[], lstar=[], hw=[], hl=[])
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
                    G["hw"].append(float(hw))
                    G["hl"].append(float(hlen))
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
                      lstar=np.asarray(G["lstar"], float), hw=np.asarray(G["hw"], float),
                      hl=np.asarray(G["hl"], float),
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


def moments(omega, domega, q, dq, t, dt, have, Pn, dPn, kap=None, dkap=None):
    """Moments over cells of the expected PE and time given a crossing, with derivatives.

    ``omega`` [R, K] cell weights (Gaussian masses), ``domega`` [R, K, G]; ``q`` log PE [R, K] and ``dq`` [R, K, G];
    ``t`` [R, K] mean time and ``dt`` [R, K, G]; ``have`` [R, K] (False: the cell gives no light); ``Pn`` [R] the
    crossing probability (``crossing_probability``) and ``dPn`` [R, G]. Returns (log S_c, d log S_c, T, dT, w, dw, Vt,
    dVt, S) with S = sum omega PE, S_c = S / Pn the mean PE given a crossing (a cell without light counts as PE = 0),
    w = log(1 + Var(PE | crossing) / S_c^2) = log(Pn M2 / S^2) (M2 = sum omega PE^2; >= 0 by Cauchy-Schwarz as the
    cells sum to Pn), T the PE-weighted mean time and Vt the PE-weighted time variance. Normalising by the analytic
    Pn rather than the cells' sum keeps the crossing interval's own derivative (its ends move with the chord's half
    extent, the cells' edges are those of the plan). ``kap`` [R, K] (``dkap`` [R, K, G]) is each cell's own relative
    second moment, E_cell[PE^2] = PE_c^2 (1 + kap): h^2 / 12 d^2 on a ramp where the PE is linear in the position and
    vanishes a distance d from the cell centre (``ramp_spread``); the midpoint value alone undercounts M2 there."""
    P = np.where(have, np.exp(np.where(have, q, 0.0)), 0.0)
    a = omega * P                                                      # [R, K]
    da = domega * P[..., None] + a[..., None] * dq                     # [R, K, G]
    S = a.sum(1)
    Sp = np.where(S > 0, S, 1.0)
    dS = da.sum(1)
    Pcp = np.where(Pn > 0, Pn, 1.0)
    dPc = np.where((Pn > 0)[:, None], dPn, 0.0)
    T = (a * t).sum(1) / Sp
    dtc = t - T[:, None]
    dT = ((da * dtc[..., None]).sum(1) + (a[..., None] * dt).sum(1)) / Sp[:, None]
    k1 = 1.0 if kap is None else 1.0 + kap
    M2 = (a * P * k1).sum(1)
    M2p = np.where(M2 > 0, M2, 1.0)
    dM2 = ((da * P[..., None] + a[..., None] * P[..., None] * dq) * np.asarray(k1)[..., None]).sum(1)
    if dkap is not None:
        dM2 = dM2 + (a[..., None] * P[..., None] * dkap).sum(1)
    w = np.log(Pcp) + np.log(M2p) - 2 * np.log(Sp)
    dw = dPc / Pcp[:, None] + dM2 / M2p[:, None] - 2 * dS / Sp[:, None]
    neg = w < 0                    # Pn M2 >= S^2 up to rounding and the cells' sum vs Pn (theta away from the plan)
    w, dw = np.where(neg, 0.0, w), np.where(neg[:, None], 0.0, dw)
    Nt = (a * dtc ** 2).sum(1)
    dNt = (da * dtc[..., None] ** 2).sum(1) + 2 * (a[..., None] * dtc[..., None] * (dt - dT[:, None, :])).sum(1)
    Vt = Nt / Sp
    dVt = dNt / Sp[:, None] - Nt[:, None] * dS / Sp[:, None] ** 2
    return np.log(Sp) - np.log(Pcp), dS / Sp[:, None] - dPc / Pcp[:, None], T, dT, w, dw, Vt, dVt, S


def ramp_spread(u, h, ok, H, E, dE):
    """Relative second moment of the response within each cell [Q, K] and its derivative [Q, K, G].

    On the outer segments of the crossing interval, between a face shifted by the chord's half extent r = |E| and the
    other side of the kink (|u| > |H - r|), the chord is partly inside the bar: its inside length, and so its PE, is
    linear in the position and vanishes at a = -(H + r) (left) or H + r (right). Over a cell of width h centred a
    distance d = u - a from that point the mean PE is the centre's and E_cell[PE^2] = PE_c^2 (1 + h^2 / 12 d^2); the
    midpoint value alone misses up to a quarter of M2 on a one-cell ramp (1/4 instead of 1/3). ``u``, ``h``, ``ok``
    [Q, K] the cells (``ok``: present), ``H`` [Q] the half size along the axis, ``E`` [Q] the signed half extent and
    ``dE`` [Q, G] its derivative; d moves with r only (the cells are the plan's)."""
    r = np.abs(E)
    dr = np.sign(E)[:, None] * dE
    kink, end = np.abs(H - r)[:, None], (H + r)[:, None]
    left, right = u < -kink, u > kink
    sgn = np.where(left, -1.0, 1.0)
    d = u - sgn * end                                                  # > 0 on the left ramp, < 0 on the right
    ramp = ok & (left | right) & (np.abs(u) < end) & (np.abs(d) > 1e-9)
    dp = np.where(ramp, d, 1.0)
    kap = np.where(ramp, h ** 2 / (12.0 * dp ** 2), 0.0)
    # dd = -sgn dr; dkap = -2 kap / d dd
    dkap = (np.where(ramp, 2.0 * kap / dp * sgn, 0.0))[..., None] * dr[:, None, :]
    return kap, dkap


def weights(u, h, X, dX, s):
    """Cell weights [R, K]: the Gaussian mass Phi((u + h/2 - X) / s) - Phi((u - h/2 - X) / s) of each cell (zero for
    h = 0), and their derivative through X [R, K, G] (dX [R, G]). Exact masses: the cells of a contiguous interval sum
    to its Gaussian mass, so the crossing probability given by the cells is exact for any cell width."""
    from scipy.special import ndtr
    zl = (u - 0.5 * h - X[:, None]) / s
    zh = (u + 0.5 * h - X[:, None]) / s
    om = np.where(h > 0, ndtr(zh) - ndtr(zl), 0.0)
    dom = (np.where(h > 0, _phi(zl, 1.0) - _phi(zh, 1.0), 0.0) / s)[..., None] * dX[:, None, :]
    return om, dom


def crossing_probability(X, dX, E, dE, H, s):
    """Gaussian probability that a chord of mid-plane position X and half extent E (signed) [Q] along one bar axis
    meets the bar's [-H, H] when the line moves by N(0, s): P = Phi((H + r - X) / s) - Phi((-H - r - X) / s), r = |E|.
    Returns (P, 1 - P, dP [Q, G]) from dX, dE [Q, G]; 1 - P is summed from the two tails (accurate near P = 1)."""
    from scipy.special import ndtr
    r = np.abs(E)
    dr = np.sign(E)[:, None] * dE
    zb = (H + r - X) / s
    za = (-H - r - X) / s
    miss = ndtr(za) + ndtr(-zb)
    P = ndtr(zb) - ndtr(za)
    dP = (_phi(zb, 1.0)[:, None] * (dr - dX) + _phi(za, 1.0)[:, None] * (dr + dX)) / s
    return P, miss, dP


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
    ``bar``, ``sipm``, ``pair`` (index of the row's (line, bar) pair in this call: the rows of a pair share the
    crossing), ``q`` (log expected PE given a crossing), ``t``, ``v`` (log(1 + relative PE variance) given a crossing),
    ``vt`` (time variance), their derivatives ``Dq``, ``Dt``, ``Dv``, ``Dvt`` [n, n_geo + 2] (geometry, then log
    attenuation and log speed), the pair's crossing probability as ``logP``, ``DlogP`` [n, n_geo + 2] and ``miss``
    (1 - P, from the tails), ``coverage`` (P), ``cell_mass`` (the Gaussian mass of the row's cells, = P at the plan's
    geometry) and ``xl`` (the line's along-bar position in the bar frame), plus ``n_nodes`` and ``n_pairs``. A row of
    a pair whose cells give no light is left out (given a crossing it is never seen)."""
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
        """(q, dq, t, dt, have, ql, tl) [Q, K, 4(, G)] of a pair's node chords: the representative's values shifted to
        first order by the pair's own chord offsets D [Q, 9]; tangents through T [Q, 9, ng]; ql, tl the derivatives of
        q and t in a move of the chord along the bar (both ends' along coordinates, local inputs 2 and 5)."""
        ok = nidx >= 0
        ni = np.where(ok, nidx, 0)
        Jq, Jt = fJ[ni, :, 0], fJ[ni, :, 1]                            # [Q, K, 4, n_local + 2]
        q = fq[ni] + np.einsum("qksi,qi->qks", Jq[..., :n_local], D)
        t = ft[ni] + np.einsum("qksi,qi->qks", Jt[..., :n_local], D)
        dq = np.concatenate([np.einsum("qksi,qig->qksg", Jq[..., :n_local], T), Jq[..., n_local:]], -1)
        dt = np.concatenate([np.einsum("qksi,qig->qksg", Jt[..., :n_local], T), Jt[..., n_local:]], -1)
        have = fh[ni] & ok[..., None]
        return q, dq, t, dt, have, Jq[..., 2] + Jq[..., 5], Jt[..., 2] + Jt[..., 5]

    def mix(nidx, D, T, axis, Pn, dPn):
        """Moments of the rows over the cells ``nidx`` along ``axis``, the cells' masses, and the along-bar slopes
        (d log S / dl, dT / dl) of the mixture at the line's own along position."""
        q, dq, t, dt, have, ql, tl = node_values(nidx, D, T)
        ok = nidx >= 0
        h = np.where(ok, pl["node_h"][nsel][np.where(ok, nidx, 0)], 0.0)
        uu = u[np.where(ok, nidx, 0)]
        dXg = np.concatenate([dX[:, axis], np.zeros((len(qsel), 2))], 1)
        om, dom = weights(uu, h, X[:, axis], dXg, s)
        Hax = (pl["hw"] if axis == 0 else pl["hl"])[pg]
        kap, dkap = ramp_spread(uu, h, ok, Hax, E[:, axis], np.concatenate([dE[:, axis], np.zeros((len(qsel), 2))], 1))
        Q_, K_ = nidx.shape
        # rows = (pair, sipm): move the sipm axis next to the pair axis
        rs = lambda a: np.moveaxis(a, 2, 1).reshape((Q_ * 4, K_) + a.shape[3:])  # noqa: E731
        om4 = np.repeat(om[:, None], 4, 1).reshape(Q_ * 4, K_)
        dom4 = np.repeat(dom[:, None], 4, 1).reshape(Q_ * 4, K_, -1)
        kap4 = np.repeat(kap[:, None], 4, 1).reshape(Q_ * 4, K_)
        dkap4 = np.repeat(dkap[:, None], 4, 1).reshape(Q_ * 4, K_, -1)
        mo = moments(om4, dom4, rs(q), rs(dq), rs(t), rs(dt), rs(have), np.repeat(Pn, 4), np.repeat(dPn, 4, 0),
                     kap4, dkap4)
        hv = rs(have)
        a = om4 * np.where(hv, np.exp(np.where(hv, rs(q), 0.0)), 0.0)
        Sp = np.where(mo[8] > 0, mo[8], 1.0)
        gl = (a * rs(ql)).sum(1) / Sp
        hl = (a * (rs(tl) + (rs(t) - mo[2][:, None]) * rs(ql))).sum(1) / Sp
        return mo, om4, (gl, hl)

    # crossing probability of each pair: across always, along too (below n_sigma sigma of an end only near pairs
    # differ from 1 by more than Phi(-n_sigma))
    zg = np.zeros((len(qsel), 2))
    PB, mB, dPB = crossing_probability(X[:, 0], np.c_[dX[:, 0], zg], E[:, 0], np.c_[dE[:, 0], zg], pl["hw"][pg], s)
    PA, mA, dPA = crossing_probability(X[:, 1], np.c_[dX[:, 1], zg], E[:, 1], np.c_[dE[:, 1], zg], pl["hl"][pg], s)
    DB = np.where(pnear[:, None], D_fix, D_mov)
    TB = np.where(pnear[:, None, None], T_fix, T_mov)
    (lS, dlS, Tm, dTm, v, dv, Vt, dVt, S), wB, (gl, hl) = mix(KB[pg - g0], DB, TB, 0, PB, dPB)
    good = S > 0
    n4 = np.repeat(pnear, 4)
    # away from the ends the line's along-bar position is kept for the cells; the along offset (N(0, s^2)) still
    # moves the response linearly in log PE (slope gl) and in time (slope hl): the mean log PE gains s^2 gl^2 / 2,
    # the PE-weighted time s^2 gl hl, log(1 + relative variance) s^2 gl^2 and the time variance s^2 hl^2 (exact for
    # a log-linear response; their geometry derivatives, through second derivatives along the bar, are neglected)
    far4 = ~n4
    s2 = s * s
    lS = np.where(far4, lS + 0.5 * s2 * gl ** 2, lS)
    Tm = np.where(far4, Tm + s2 * gl * hl, Tm)
    v = np.where(far4, v + s2 * gl ** 2, v)
    Vt = np.where(far4, Vt + s2 * hl ** 2, Vt)
    if np.any(pnear):
        (lSa, dlSa, Ta, dTa, va, dva, Vta, dVta, Sa), wA, _ = mix(KA[pg - g0], D_fix, T_fix, 1, PA, dPA)
        qs, dqs, ts, dts, hs, _, _ = node_values(KS[pg - g0][:, None], D_fix, T_fix)
        qs, dqs, ts, dts, hs = qs[:, 0].ravel(), dqs[:, 0].reshape(-1, ng + 2), ts[:, 0].ravel(), \
            dts[:, 0].reshape(-1, ng + 2), hs[:, 0].ravel()
        # separable response R = B A / R*: given a crossing (across and along independent) the conditional moments
        # multiply, so log means and log(1 + relative variance) add
        lS = np.where(n4, lS + lSa - qs, lS)
        dlS = np.where(n4[:, None], dlS + dlSa - dqs, dlS)
        Tm = np.where(n4, Tm + Ta - ts, Tm)
        dTm = np.where(n4[:, None], dTm + dTa - dts, dTm)
        v = np.where(n4, v + va, v)
        dv = np.where(n4[:, None], dv + dva, dv)
        Vt = np.where(n4, Vt + Vta, Vt)
        dVt = np.where(n4[:, None], dVt + dVta, dVt)
        good &= ~n4 | ((Sa > 0) & hs)
    Pp = PB * PA
    miss = mB + mA - mB * mA
    with np.errstate(divide="ignore", invalid="ignore"):
        dlP = np.where((Pp > 0)[:, None], dPB / np.where(PB > 0, PB, 1.0)[:, None]
                       + dPA / np.where(PA > 0, PA, 1.0)[:, None], 0.0)
        lP = np.log(np.where(Pp > 0, Pp, 1.0))
    P4 = np.repeat(Pp, 4)
    keep = good & (P4 >= sm.min_weight) & np.isfinite(lS)
    pr = np.repeat(np.arange(len(qsel)), 4)[keep]
    rows = np.flatnonzero(keep)
    cell_mass = wB[rows].sum(1)
    if np.any(pnear):
        cell_mass = np.where(n4[rows], cell_mass * wA[rows].sum(1), cell_mass)
    return dict(line=pl["line"][pg][pr], bar=pb[pr], sipm=np.tile(np.arange(4), len(qsel))[keep], pair=pr,
                q=lS[keep], t=Tm[keep], v=v[keep], vt=Vt[keep], Dq=dlS[keep], Dt=dTm[keep], Dv=dv[keep],
                Dvt=dVt[keep], logP=lP[pr], DlogP=dlP[pr], miss=miss[pr], cell_mass=cell_mass, coverage=P4[keep],
                xl=X[pr, 1], n_nodes=len(nsel), n_pairs=len(qsel))
