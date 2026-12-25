"""Track-position uncertainty of the K2 cosmic rows: the information of each row averaged over the tracker line's
position offset at the CRV, for the per-line offset profile of ``k2_forecast.cosmic_partial`` (user decisions
2026-12-20 and 2026-12-23).

**Why.** The exact chord model treats the tracker line as known to the micron. Its derivative in a transverse move has
integrable but unbounded spikes where a chord grazes a fibre, hole or rounded corner (the boundary term of the substep
mask, scint-fibre-fastsim#32), and the per-crossing Fisher information is then dominated by a few near-tangent
crossings. The tracker does not know the line that well: the line's offset delta = (delta_x, delta_z) at the CRV, in the
plane of the top sectors, is a Gaussian N(0, sigma^2) per coordinate (the line direction and its time at y = 0 kept).

**Model.** The offset is one nuisance per line, common to every bar, layer and sector the line crosses. At a given
offset the rows are the exact chord rows of ``k2_forecast`` (the moved line re-intersected with every bar of every
top-sector layer in reach; a bar it misses gives no row). The information of a line in (theta, delta) is averaged over
the offset, E_delta[I(theta, delta)], the prior's 1 / sigma^2 is added on delta, and delta is profiled per line
(``k2_forecast.LineProfile``). A module translation a enters only through delta - a, so no line carries more than
1 / sigma^2 on it, however many bars and layers read it.

**Strips (``edge_model``, user decision 2026-12-25).** The average and its linear profile are right where the
response is smooth in the offset over the line's own resolution of it. On a partly-inside strip (a chord clipping a
bar's side or end, the inside length running from 0 to 2 r over a few mm) the response is a ramp in the offset: at a
known offset the clipped chord pins the face to about its own inside length, so the averaged information of the face
(and of everything that moves it: module width and length, rotations) grows like 1 / x^2 down to the threshold, and
the response parameters read at a known PE from 0 up (threshold, widths, walk). The line does not know its offset on
that scale, and the information of a mixture is below the mixture of the informations, by a factor that grows with
how much the components differ: the averaged path overstates the strips, more so at a coarser resolution (the
sigma > 0 scan of 2026-12-24 came out tighter than the exact sigma = 0 path). With ``"mixture"`` (the default) each
strip of a (line, bar) pair is one row group: the offset is integrated over the strip (the points' Gaussian weights)
and the group's information is that of the mixture, jointly over the bar's SiPMs, which share the offset. Inside the
strip a move of the line and a move of the face it clips are the same; the group's points are held at their place
relative to the outer face, so their Jacobians lose the part that moves the chord's outer end with the face and keep
the rest (its extent, its along-bar place, the response): the group carries no information on the offset across the
strip, and on the face only through the chord's extent. Which strip the line is on is taken as known (the line's other
rows tell); the strips of two neighbouring bars that one chord clips are independent groups (their shared offset is
not used), and the points' weights are held fixed (their move with the face, of order 1 / sigma over the strip, is
left out; first order at a resolution of a few mm). The cells fully inside keep the averaged rows. ``"average"``
keeps the strips averaged too (the scan of 2026-12-24).

This module gives the offset grid: the points (positions of the line's mid-plane crossing in the bar frame) with their
Gaussian weights, the expected log PE and mean time of each (line, bar, SiPM) row at every point and their derivatives
in the chord inputs (``evaluate``); ``k2_forecast`` turns them into censored-row information.

**Quadrature.** The grid is fixed in the bar frame: cells whose edges sit at the bar's side faces (and, near a bar end,
its end faces), shifted by the chord's half-extent r, so that each cell sees a smooth piece of the response (fully
inside, partly inside, outside; a cell outside has no row). A cell fully inside takes its centre with the exact
Gaussian mass of the cell. On a partly-inside strip (width 2 r at each face) the chord's inside length, and so its PE,
is linear in the position and vanishes at the shifted face: there the response at the cell centre is carried to
Gauss-Legendre points in log(distance to the shifted face) (panels of ``ramp_points`` per cell around the threshold
crossings and, with smoothed edges, the saturation; no extra forward evaluation; the points keep the centre's time
and time derivatives, a shift of about r / c), since a chord clipping the edge measures its position to about its own
inside length and the information grows like 1 / x^2 down to the detection threshold. Averaged over the offset,
the edge information of a line is then about 1 / r and grows like log(1 / smallest slope) over a sample, so the
edges get a floor on their sharpness (user decision 2026-12-23): ``edge_sigma_mm`` (default 0.5 mm) smooths each
bar's edges with an independent Gaussian of that width (multiple scattering, the coat, the bar's own edge quality), the
overlap becoming E_eps[max(x + eps, 0)] - E_eps[max(x - 2 r + eps, 0)] (2 H for a chord wider than the bar) and the
strips widening by 4 edge sigmas
inwards; 0 keeps the exact geometric edges.

**Approximation.** The chord's geometry Jacobian (``J``) is taken at zero offset: at offset delta the rotations' lever
arms change by delta, a relative change of about sigma / (distance to the pivot), below a few per cent for the top
sectors. A chord of nearly zero extent (exactly vertical in the bar's width or length) has strip derivatives of
log PE in each end separately of order 1 / (2 r), which cancel in an offset but leave rounding noise in the
rotations' columns; cosmic lines are never exactly vertical.

Across the bar the cells cover the bar's width within the window of the bars in reach (X_w +- n_sigma sigma, tail
cells beyond); along the bar the response is smooth away from the ends (attenuation and
propagation on metre scales), so there the rows keep the line's along-bar position and the along offset enters through
the response's derivatives only. Where the window X_l +- n_sigma sigma reaches an end the response is taken separable,
R(w, l) = B(w) A(l) / R(w*, l*) (transverse structure times attenuation and end profile; (w*, l*) a point inside the
bar), with B on the across cells at l* and A on the along cells at w*, and the grid is their product.

**Cost.** Every bar of a layer class (same along-bar centre, size and table) has the same response in its own frame,
so the cells are evaluated once per (line, layer class) on a representative bar and reused for every bar of the class
in reach, with a first-order correction for its own times and along-bar position. A (line, layer) costs about
``across_cells`` + 2 forward chords (plus about 2 n_sigma / along_step near an end) for any sigma.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

B_NODE, A_NODE, STAR_NODE = 0, 1, 2
EDGE_MODELS = ("mixture", "average")
# rows whose expected PE is below this have no light: the forward floors log PE at log(tiny) of its dtype (about
# -708 in float64), where the censored row's exp(-log PE) overflows; one floor for both dtypes
Q_FLOOR = float(np.log(np.finfo(np.float32).tiny)) + 1.0


@dataclass(frozen=True)
class Smear:
    """Track-position uncertainty: Gaussian sigma per coordinate of the line at the CRV [mm] and the quadrature."""
    sigma_mm: float
    n_sigma: float = 4.0          # reach of the window
    across_cells: int = 8         # cells across a bar's width (inside part)
    along_step: float = 0.5       # along-bar cell width near an end, in sigma
    max_ramp_cells: int = 4       # cells on a partly-inside strip
    min_weight: float = 1e-4      # (line, bar) pairs whose Gaussian mass of crossing offsets is below this are dropped
    edge_sigma_mm: float = 0.5    # Gaussian width of each bar's edges, independent per bar (floor on their
    #                               sharpness; user decision 2026-12-23); 0 = exact geometry
    ramp_points: int = 16         # Gauss-Legendre points per panel of a partly-inside strip (a chord wider than
    #                               the bar, reached in the Gaussian tail: 12 -> 2e-2 of an entry, 16 -> 5e-3)
    edge_model: str = "mixture"   # partly-inside strips: "mixture" (information of the offset mixture over each
    #                               strip, k2_forecast.smeared_mixture_information) or "average" (its average)
    mix_draws: int = 32           # Monte Carlo outcomes per strip group (mixture)
    mix_max_components: int = 512  # a group with more points is resampled to this many (a corner of a bar end)
    mix_seed: int = 0

    def __post_init__(self):
        if not self.sigma_mm > 0:
            raise ValueError("sigma_mm must be positive")
        if not self.edge_sigma_mm >= 0:
            raise ValueError("edge_sigma_mm must be >= 0")
        if self.ramp_points < 1:
            raise ValueError("ramp_points must be >= 1")
        if self.edge_model not in EDGE_MODELS:
            raise ValueError(f"edge_model must be one of {EDGE_MODELS}")
        if self.mix_draws < 1 or self.mix_max_components < 1:
            raise ValueError("mix_draws and mix_max_components must be >= 1")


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


def _segments(H, r, ext):
    """Breaks of the crossing interval [-H - r, H + r] of a chord of half extent r through a face pair at +-H: the
    partly-inside strips at both ends (segments 0 and 2), extended inwards by ``ext`` (the edge smoothing), and the
    fully inside middle (segment 1; empty when the strips meet)."""
    k = abs(H - r)
    e = min(ext, k)
    return np.array([-H - r, -(k - e), k - e, H + r])


def _window_cells(H, r, lo, hi, step, sm):
    """Cells of width <= ``step`` over the crossing interval [-H - r, H + r] within the window [lo, hi], breaks at
    ``_segments``; where the interval extends past the window, tail cells cover the rest of it on each side, one per
    piece of a segment there (mass below Phi(-n_sigma) for every bar the window was made for). A partly-inside strip
    past the window is thus one cell of its own, whose ramp points weigh the edge information there exactly, rather
    than part of a cell whose centre may sit in the fully inside middle (no edge information)."""
    seg = _segments(H, r, 4.0 * sm.edge_sigma_mm)
    c, w = _cells(np.clip(seg, lo, hi), step, (0, 2), sm.max_ramp_cells, 0.5 * sm.sigma_mm)
    for a0, b0 in zip(seg[:-1], seg[1:]):
        for a, b in ((a0, min(b0, lo)), (max(a0, hi), b0)):
            if b - a > 1e-9:
                c, w = np.r_[c, 0.5 * (a + b)], np.r_[w, b - a]
    return c, w


def across_cells(HW, r, sm, lo=-np.inf, hi=np.inf):
    """Cells over the line's mid-plane width position for a bar of half width HW and a chord of width half-extent r:
    the partly-inside strips (``_segments``) and the fully inside middle, within the window [lo, hi] (the bars' X
    +- n_sigma sigma). No cell is wider than sigma / 2, so the Gaussian weight varies little over a cell."""
    return _window_cells(HW, r, lo, hi, min(2 * HW / sm.across_cells, 0.5 * sm.sigma_mm), sm)


def along_cells(HL, r, X, sm):
    """Cells along the bar within the window X +- n_sigma sigma (``_window_cells``)."""
    s = sm.sigma_mm
    return _window_cells(HL, r, X - sm.n_sigma * s, X + sm.n_sigma * s, sm.along_step * s, sm)


def _edge_flags(c, h, H, r):
    """Which cells start at the crossing interval's ends: 1 at -H - r, 2 at H + r (3 both)."""
    tol = 1e-9 * (H + r)
    return (np.where(np.abs(c - 0.5 * h + H + r) <= tol, 1, 0)
            + np.where(np.abs(c + 0.5 * h - H - r) <= tol, 2, 0)).astype(np.int64)


def plan(p, d, geom, sm, sectors):
    """Groups, nodes and (line, bar) pairs of the offset grid, at the nominal (theta = 0) line. Per sector a dict:

    groups: ``line``, ``rep`` (representative bar), ``near`` (window reaches an end), ``wstar``, ``lstar``, ``hw``,
    ``hl`` (the class's half width and half length), ``wa``, ``la`` (the world axes of the bar's width and length);
    nodes: ``grp``, ``kind`` (B_NODE across, A_NODE along, STAR_NODE), ``u`` (cell centre: width for B, length for A),
    ``h`` (cell width), ``edge`` (``_edge_flags``: the cell starts at an end of the crossing interval, decided here in
    float64 so that a float32 chord cannot misplace it);
    pairs: ``grp``, ``bar``."""
    names = list(geom.sector_names)
    l2w, hl, C = geom.local_to_world, geom.halflen, geom.center
    s_ = sm.sigma_mm
    out = {}
    for s in sectors:
        if s not in names:
            continue
        isec = names.index(s)
        G = dict(line=[], rep=[], near=[], wstar=[], lstar=[], hw=[], hl=[], wa=[], la=[])
        N = dict(grp=[], kind=[], u=[], h=[], edge=[])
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
                    G["wa"].append(int(wa))
                    G["la"].append(int(la))
                    xw_js = Xw[i, js]
                    uc, hc = across_cells(hw, r_w, sm, xw_js.min() - sm.n_sigma * s_, xw_js.max() + sm.n_sigma * s_)
                    N["grp"] += [g] * len(uc)
                    N["kind"] += [B_NODE] * len(uc)
                    N["u"] += list(uc)
                    N["h"] += list(hc)
                    N["edge"] += list(_edge_flags(uc, hc, hw, r_w))
                    if near:
                        ua, ha = along_cells(hlen, r_l, xl, sm)
                        N["grp"] += [g] * (len(ua) + 1)
                        N["kind"] += [A_NODE] * len(ua) + [STAR_NODE]
                        N["u"] += list(ua) + [0.0]
                        N["h"] += list(ha) + [0.0]
                        N["edge"] += list(_edge_flags(ua, ha, hlen, r_l)) + [0]
                    Q["grp"] += [g] * len(js)
                    Q["bar"] += list(idx[js])
        out[s] = dict(line=np.asarray(G["line"], np.int64), rep=np.asarray(G["rep"], np.int64),
                      near=np.asarray(G["near"], bool), wstar=np.asarray(G["wstar"], float),
                      lstar=np.asarray(G["lstar"], float), hw=np.asarray(G["hw"], float),
                      hl=np.asarray(G["hl"], float), wa=np.asarray(G["wa"], np.int64),
                      la=np.asarray(G["la"], np.int64),
                      node_grp=np.asarray(N["grp"], np.int64), node_kind=np.asarray(N["kind"], np.int64),
                      node_u=np.asarray(N["u"], float), node_h=np.asarray(N["h"], float),
                      node_edge=np.asarray(N["edge"], np.int64),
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
# Points of the offset grid

def _phi(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def soft_overlap(x, two_r, se):
    """Inside extent of a chord across a face, as a function of x, the distance of the chord's outer end past the
    face (shifted face: x = 0; fully inside from x = 2 r): max(x, 0) - max(x - 2 r, 0), each term smoothed as
    E_eps[max(x + eps, 0)] with eps ~ N(0, se^2) (``edge_sigma_mm``; se = 0: the exact geometric overlap). Returns
    (overlap, d/dx of the first term, d/dx of the second) (the second enters with a minus sign)."""
    from scipy.special import ndtr

    def S(z):
        if se <= 0:
            return np.maximum(z, 0.0), (z > 0).astype(float)
        a = z / se
        return z * ndtr(a) + se * _phi(a), ndtr(a)
    Sx, dx = S(x)
    Sy, dy = S(x - two_r)
    return Sx - Sy, dx, dy


def ramp_points(xc, h, two_r, touch, q_max, q_min, sm, log_threshold=None):
    """Gauss-Legendre points over cells of a partly-inside strip, in z = log(x + s0) (x the distance past the shifted
    face, ``soft_overlap``; s0 = 4.05 edge sigmas, 0 for exact edges). ``xc``, ``h`` [n] the cells' centres (in x) and
    widths; ``touch`` the cells that start at the shifted face; ``q_max``, ``q_min`` [n] the largest and smallest log PE
    of the cell centre's SiPMs. The information of a chord clipping the edge peaks where its PE crosses the threshold
    (``log_threshold``; it falls like 1 / x^2 above and with the detection probability below), so the points come in
    panels of ``ramp_points`` each: below the brightest SiPM's threshold crossing less 4 e-folds of PE, up to the
    dimmest one's plus 2, and above (converged to 1e-4 of the information against 32 points on 8 threshold panels).
    With smoothed edges the overlap saturates over 2 r +- 4 edge sigmas (the inner end's smoothed face, a bump of the
    inner-end information one edge sigma wide, inside the strip's last cell): two more breaks there
    (``ramp_panels``). A touching cell starts 10 e-folds
    below the brightest SiPM's threshold crossing (exact edges; 1e-12 of the cell without a threshold) or at x = -4 edge
    sigmas (smoothed edges). Returns the points x [n, ramp_panels(sm) m] and their measure dx (Gauss-Legendre
    weights times the Jacobian; the Gaussian density is the caller's)."""
    from numpy.polynomial.legendre import leggauss
    gx, gw = leggauss(sm.ramp_points)
    se = sm.edge_sigma_mm
    x_hi = xc + 0.5 * h
    x_lo = xc - 0.5 * h
    o0 = np.clip(xc, 0.0, two_r)
    if log_threshold is None:
        x_bright = x_dim = np.full_like(xc, np.nan)
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            x_bright = o0 * np.exp(np.minimum(log_threshold - q_max, 50.0))
            x_dim = o0 * np.exp(np.minimum(log_threshold - q_min, 50.0))
    if se > 0:
        s0 = 4.05 * se
        lo = np.where(touch, -4.0 * se, np.maximum(x_lo, -4.0 * se))
    else:
        s0 = 0.0
        floor = np.where(np.isfinite(x_bright), x_bright * np.exp(-10.0), 0.0)
        floor = np.maximum(floor, 1e-12 * x_hi)
        lo = np.where(touch, np.minimum(floor, 0.5 * x_hi), np.minimum(np.maximum(x_lo, floor), x_hi))  # (dark: empty)
    zl, zh = np.log(lo + s0), np.log(x_hi + s0)
    with np.errstate(invalid="ignore"):
        b1 = np.where(np.isfinite(x_bright), np.log(x_bright * np.exp(-4.0) + s0), zl)
        b2 = np.where(np.isfinite(x_dim), np.log(x_dim * np.exp(2.0) + s0), zl)
    b1 = np.clip(np.nan_to_num(b1, nan=-np.inf), zl, zh)
    b2 = np.clip(np.nan_to_num(b2, nan=-np.inf), b1, zh)
    breaks = [b1, b2]
    if se > 0:                                                   # the smoothed saturation at 2 r
        breaks += [np.clip(np.log(two_r + d + s0), zl, zh) for d in (-4.0 * se, 4.0 * se)]
    edges = np.concatenate([zl[:, None], np.sort(np.stack(breaks, 1), 1), zh[:, None]], 1)
    z, wz = [], []
    for j in range(edges.shape[1] - 1):
        a_, b_ = edges[:, j], edges[:, j + 1]
        z.append(0.5 * (a_ + b_)[:, None] + 0.5 * (b_ - a_)[:, None] * gx[None])
        wz.append(0.5 * (b_ - a_)[:, None] * gw[None])
    z, wz = np.concatenate(z, 1), np.concatenate(wz, 1)
    x = np.exp(z) - s0
    return x, wz * (x + s0)


def ramp_panels(sm):
    """Panels per ramp cell (``ramp_points``): below, across and above the threshold crossings; with smoothed edges also
    across and above the saturation."""
    return 5 if sm.edge_sigma_mm > 0 else 3


def evaluate(pl, g0, g1, theta, chord, forward, sm, n_local=9, log_threshold=None):
    """Rows of groups [g0, g1) of a sector plan ``pl`` over the offset grid, at geometry ``theta``.

    ``chord(theta, line, bar)`` -> (loc [n, 9], J [n, 9, n_geo]): the chord inputs of k2_forecast.chord_inputs and their
    geometry Jacobian; ``forward(bar, loc)`` -> (q [n, 4], t [n, 4], J [n, 4, 2, n_local + 2], have [n, 4]): the
    expected log PE and mean time per SiPM of each chord through ``bar`` and their derivatives in the chord inputs (and
    the log attenuation and log speed tangents); a row whose log PE is at most ``Q_FLOOR`` (no light) is dropped,
    whatever ``have`` says. ``log_threshold``: the rows' detection threshold in log PE, where the points on a
    partly-inside strip concentrate (``ramp_points``).

    Returns a dict. Per (line, bar) pair of this call: ``line``, ``bar``, ``J`` [Q, 9, n_geo] (the pair's chord
    Jacobian: at a fixed offset the chord moves with theta as the line's own chord does), ``dcol`` [Q, 2] (the offset
    coordinate, 0 = x and 1 = z, of the bar's width and length axes), ``mass`` (the Gaussian mass of the pair's cells:
    its crossing probability), ``X`` and ``E`` [Q, 2] (the chord's mid-plane position and half extent across and along
    the bar). Per row (point of the grid x SiPM, sorted by (pair, SiPM)): ``pair``, ``sipm``, ``w`` (the point's
    Gaussian weight), ``q``, ``t`` (log PE and mean time at the point), ``Jq``, ``Jt`` [n, n_local + 2] (their
    derivatives in the chord inputs, then log attenuation and log speed: the derivative in an offset across is
    Jq[1] + Jq[4], along Jq[2] + Jq[5]), ``xl`` (the point's along-bar position), ``pt`` (the point), ``mix`` (its
    strip group, ``k2_forecast.smeared_mixture_information``; -1 off the strips) and ``iout0``, ``iout1`` (the chord
    input of the outer end of the point's strip across and along the bar; -1 off a strip). Plus ``n_nodes``,
    ``n_pairs`` and ``n_points``. Rows without light are left out, and so are pairs below ``min_weight``."""
    from scipy.special import ndtr
    s, se = sm.sigma_mm, sm.edge_sigma_mm
    groups = np.arange(g0, g1)
    qsel = np.flatnonzero((pl["pair_grp"] >= g0) & (pl["pair_grp"] < g1))
    nsel = np.flatnonzero((pl["node_grp"] >= g0) & (pl["node_grp"] < g1))
    pg, pb = pl["pair_grp"][qsel], pl["pair_bar"][qsel]
    nQ = len(qsel)
    loc, J = chord(theta, pl["line"][pg], pb)
    loc, J = np.asarray(loc, np.float64), np.asarray(J, np.float64)
    X = 0.5 * (loc[:, 1:3] + loc[:, 4:6])                       # mid-plane (w, l) in the bar frame
    E = 0.5 * (loc[:, 1:3] - loc[:, 4:6])                       # half-extent (direction)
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
    nh = pl["node_h"][nsel]
    nedge = pl["node_edge"][nsel]
    near = pl["near"][ngrp]
    rn = rep_pair[ngrp - g0]
    wn = np.where(kind == B_NODE, u, pl["wstar"][ngrp])
    ln = np.where(kind == A_NODE, u, np.where(near | (kind == STAR_NODE), pl["lstar"][ngrp], X[rn, 1]))
    nloc = loc[rn].copy()
    nloc[:, 1], nloc[:, 4] = wn + E[rn, 0], wn - E[rn, 0]
    nloc[:, 2], nloc[:, 5] = ln + E[rn, 1], ln - E[rn, 1]
    fq, ft, fJ, fh = forward(pl["rep"][ngrp], nloc)
    fq, ft, fJ, fh = (np.asarray(fq, np.float64), np.asarray(ft, np.float64), np.asarray(fJ, np.float64),
                      np.asarray(fh, bool))
    # per pair: offsets of its own node chords from the representative's (first-order shift of the values)
    rq = rep_pair[pg - g0]
    D_fix = np.zeros((nQ, n_local))
    D_fix[:, 0], D_fix[:, 3] = loc[:, 0] - loc[rq, 0], loc[:, 3] - loc[rq, 3]
    D_fix[:, 1:3] = E - E[rq]
    D_fix[:, 4:6] = -(E - E[rq])
    D_fix[:, 6:9] = loc[:, 6:9] - loc[rq, 6:9]
    D_mov = D_fix.copy()
    D_mov[:, 2] += X[:, 1] - X[rq, 1]
    D_mov[:, 5] += X[:, 1] - X[rq, 1]
    pnear = pl["near"][pg]
    loc_of = {g: np.flatnonzero(ngrp == g) for g in groups}

    def nodes_of(pairs, k):
        lists = [loc_of[g][kind[loc_of[g]] == k] for g in pg[pairs]]
        K_ = max([len(x) for x in lists] + [1])
        out = np.full((len(pairs), K_), -1, np.int64)
        for i, x in enumerate(lists):
            out[i, :len(x)] = x
        return out

    def node_values(node, pair, D):
        q = fq[node] + np.einsum("nsi,ni->ns", fJ[node, :, 0, :n_local], D[pair])
        t = ft[node] + np.einsum("nsi,ni->ns", fJ[node, :, 1, :n_local], D[pair])
        return q, t, fJ[node, :, 0], fJ[node, :, 1], fh[node]

    def points(pairs, axis, D):
        """Points of the grid along ``axis`` for ``pairs`` (indices into the call's pairs), flat and sorted by pair:
        (pair, w, u, q [n, 4], t, Jq [n, 4, 11], Jt, have [n, 4], tag (partly-inside strip: 1 at -H, 2 at +H, 0
        none), iout (the chord input of the outer end on a strip, else -1), cell (the point's node)) and the pairs'
        cell masses [nQ]."""
        nidx = nodes_of(pairs, B_NODE if axis == 0 else A_NODE)
        qi_, ki = np.nonzero(nidx >= 0)
        qi = pairs[qi_]
        node = nidx[qi_, ki]
        uc, h = u[node], nh[node]
        Xa, r = X[qi, axis], np.abs(E[qi, axis])
        H = (pl["hw"] if axis == 0 else pl["hl"])[pg[qi]]
        q, t, jq, jt, hv = node_values(node, qi, D)
        hv = hv & (q > Q_FLOOR)                                    # a centre without light has no row
        mass = ndtr((uc + 0.5 * h - Xa) / s) - ndtr((uc - 0.5 * h - Xa) / s)
        # partly-inside strips: beyond the kink |H - r| (moved inwards by the edge smoothing)
        k = np.abs(H - r)
        kk = k - np.minimum(4.0 * se, k)
        left, right = uc < -kk, uc > kk
        ramp = (left | right) & hv.any(1)
        R = np.flatnonzero(ramp)
        side = np.where(left, 1.0, -1.0)[R]                         # x = side u + H + r
        xc = side * uc[R] + H[R] + r[R]
        # the overlap saturates once the inner end has entered (2 r) or, for a chord wider than the bar, once the
        # outer end has reached the far face (2 H); a vertical chord is a step (edge smoothing only)
        wide = r[R] > H[R]
        two_r = np.maximum(np.minimum(2.0 * r[R], 2.0 * H[R]), 1e-9)
        touch = (nedge[node[R]] & np.where(side > 0, 1, 2)) > 0       # from the plan, in float64
        q_max = np.where(hv[R], q[R], -np.inf).max(1)
        q_min = np.where(hv[R], q[R], np.inf).min(1)
        xk, dxk = ramp_points(xc, h[R], two_r, touch, q_max, q_min, sm, log_threshold)
        m = xk.shape[1]
        uk = side[:, None] * (xk - H[R, None] - r[R, None])
        wk = dxk * _phi((uk - Xa[R, None]) / s) / s
        o, dSx, dSy = soft_overlap(xk, two_r[:, None], se)
        o0 = np.clip(xc, 0.0, two_r)
        # the chord-input derivative of the overlap: the outer end sets x, the inner one x - 2 r (left strip:
        # x = max end + H, x - 2 r = min end + H; right strip: x = H - min end, x - 2 r = H - max end); for a chord
        # wider than the bar the outer end sets both (x - 2 H: the outer end past the far face)
        i_hi = np.where(E[qi[R], axis] > 0, 1 + axis, 4 + axis)
        i_lo = np.where(E[qi[R], axis] > 0, 4 + axis, 1 + axis)
        i_out = np.where(side > 0, i_hi, i_lo)
        i_in = np.where(side > 0, i_lo, i_hi)
        e_out = np.zeros((len(R), jq.shape[2]))
        e_in = np.zeros_like(e_out)
        e_out[np.arange(len(R)), i_out] = side
        e_in[np.arange(len(R)), np.where(wide, i_out, i_in)] = side
        c0 = ((xc > 0) / o0)[:, None] * e_out - ((xc > two_r) / o0)[:, None] * e_in      # what the centre carries
        corr = (dSx / o)[..., None] * e_out[:, None] - (dSy / o)[..., None] * e_in[:, None] - c0[:, None]  # [nR, m, 11]
        flat = np.flatnonzero(~ramp)
        cat = lambda a, b: np.concatenate([a, b])  # noqa: E731
        out = dict(pair=cat(qi[flat], np.repeat(qi[R], m)),
                   w=cat(mass[flat], wk.ravel()),
                   u=cat(uc[flat], uk.ravel()),
                   q=cat(q[flat], (q[R][:, None] + (np.log(o) - np.log(o0)[:, None])[..., None]).reshape(-1, 4)),
                   t=cat(t[flat], np.repeat(t[R], m, 0)),
                   Jq=cat(jq[flat], (jq[R][:, None] + corr[:, :, None, :]).reshape(-1, 4, jq.shape[2])),
                   Jt=cat(jt[flat], np.repeat(jt[R], m, 0)),
                   have=cat(hv[flat], np.repeat(hv[R], m, 0)),
                   tag=cat(np.zeros(len(flat), np.int64), np.repeat(np.where(side > 0, 1, 2), m)),
                   iout=cat(np.full(len(flat), -1, np.int64), np.repeat(i_out, m)),
                   cell=cat(node[flat], np.repeat(node[R], m)))
        out["have"] &= out["q"] > Q_FLOOR                          # a ramp point scaled below the floor
        keep = (out["w"] > 0) & out["have"].any(1)                   # (before the near-end product)
        order = np.flatnonzero(keep)[np.argsort(out["pair"][keep], kind="stable")]
        return {k_: v[order] for k_, v in out.items()}, np.bincount(qi, mass, minlength=nQ)

    far = np.flatnonzero(~pnear)
    nr = np.flatnonzero(pnear)
    pts, mass = points(far, 0, D_mov)
    pts["xl"] = X[pts["pair"], 1]
    pts["tag0"], pts["iout0"], pts["cell0"] = pts.pop("tag"), pts.pop("iout"), pts.pop("cell")
    pts["tag1"] = np.zeros_like(pts["tag0"])
    pts["iout1"] = np.full_like(pts["iout0"], -1)
    pts["cell1"] = np.full_like(pts["cell0"], -1)
    if len(nr):
        pB, mB = points(nr, 0, D_fix)
        pA, mA = points(nr, 1, D_fix)
        ks = nodes_of(nr, STAR_NODE)[:, 0]
        star = np.full(nQ, -1, np.int64)
        star[nr] = ks
        qs, ts, jqs, jts, hs = node_values(star[nr], nr, D_fix)
        hs = hs & (qs > Q_FLOOR)                                   # a dark star would lift the product's q
        sq, st, sjq, sjt, sh = (np.zeros((nQ,) + a.shape[1:], a.dtype) for a in (qs, ts, jqs, jts, hs))
        sq[nr], st[nr], sjq[nr], sjt[nr], sh[nr] = qs, ts, jqs, jts, hs
        # the product grid of each near pair (B points x A points)
        cB, cA = np.bincount(pB["pair"], minlength=nQ), np.bincount(pA["pair"], minlength=nQ)
        oB, oA = np.cumsum(cB) - cB, np.cumsum(cA) - cA
        tot = cB * cA
        pp = np.repeat(np.arange(nQ), tot)
        kk_ = np.arange(tot.sum()) - np.repeat(np.cumsum(tot) - tot, tot)
        iB = oB[pp] + kk_ // np.maximum(cA[pp], 1)
        iA = oA[pp] + kk_ % np.maximum(cA[pp], 1)
        near_pts = dict(pair=pp, w=pB["w"][iB] * pA["w"][iA], u=pB["u"][iB],
                        q=pB["q"][iB] + pA["q"][iA] - sq[pp], t=pB["t"][iB] + pA["t"][iA] - st[pp],
                        Jq=pB["Jq"][iB] + pA["Jq"][iA] - sjq[pp], Jt=pB["Jt"][iB] + pA["Jt"][iA] - sjt[pp],
                        have=pB["have"][iB] & pA["have"][iA] & sh[pp], xl=pA["u"][iA],
                        tag0=pB["tag"][iB], iout0=pB["iout"][iB], cell0=pB["cell"][iB],
                        tag1=pA["tag"][iA], iout1=pA["iout"][iA], cell1=pA["cell"][iA])
        pts = {k_: np.concatenate([pts[k_], near_pts[k_]]) for k_ in pts}
        mass = np.where(pnear, mB * mA, mass)
    # rows: (point, SiPM) with light, sorted by (pair, SiPM), pairs below min_weight dropped
    ok_pair = mass >= sm.min_weight
    have = pts["have"] & (pts["q"] > Q_FLOOR)
    ip, isp = np.nonzero(have & (pts["w"] > 0)[:, None] & ok_pair[pts["pair"]][:, None])
    key = 4 * pts["pair"][ip] + isp
    order = np.argsort(key, kind="stable")
    ip, isp = ip[order], isp[order]
    dcol = np.stack([np.where(pl["wa"][pg] == 0, 0, 1), np.where(pl["la"][pg] == 0, 0, 1)], 1)
    # strip groups: the points of one partly-inside strip of a pair (across, and along near an end), at one cell of
    # the other axis where that one is not on a strip (a corner: both strips)
    on = (pts["tag0"] > 0) | (pts["tag1"] > 0)
    gkey = np.stack([pts["pair"], pts["tag0"], np.where(pts["tag0"] > 0, -1, pts["cell0"]), pts["tag1"],
                     np.where(pts["tag1"] > 0, -1, pts["cell1"])], 1)
    mix = np.full(len(on), -1, np.int64)
    if on.any():
        mix[on] = np.unique(gkey[on], axis=0, return_inverse=True)[1].ravel()
    return dict(line=pl["line"][pg], bar=pb, J=J, dcol=dcol, mass=mass, X=X, E=E,
                pair=pts["pair"][ip], sipm=isp, w=pts["w"][ip], q=pts["q"][ip, isp], t=pts["t"][ip, isp],
                Jq=pts["Jq"][ip, isp], Jt=pts["Jt"][ip, isp], xl=pts["xl"][ip],
                pt=ip, mix=mix[ip], iout0=pts["iout0"][ip], iout1=pts["iout1"][ip],
                n_nodes=len(nsel), n_pairs=nQ, n_points=len(pts["w"]))
