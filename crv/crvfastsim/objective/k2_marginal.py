"""Track-position marginal of the K2 fit: the likelihood of each tracker line integrated over its position offset at the
CRV (user decision 2026-12-25, D2 option i).

**Model.** The tracker line's offset delta = (delta_x, delta_z) in the plane of the top sectors is one nuisance per
line, common to every bar, layer and sector the line crosses, with a Gaussian prior N(0, sigma^2) per coordinate (the
line direction and its time at y = 0 kept; as ``k2_smear``). At a given offset the rows are the exact chord rows of
``k2_fit``: the moved line re-intersected with every bar of every top layer in reach, each chord clipped to the bar's
faces (``k2_fit.clip_chords``). A bar the line misses gives no light. The line's likelihood is::

    L_line = int d^2 delta  N(delta; 0, sigma^2)  prod_rows p(row | delta)

over its observed rows (``crv_observations.sipm_rows`` with ``neighbours``: the crossed bars and their neighbours in
each layer, seen or silent). A row whose bar the moved line misses is silent with probability 1; a pulse there has the
accidental probability ``p_accidental``. A seen row of a lit bar is lit or accidental: -log(L_lit + p_accidental).
The fit minimises sum_lines -log L_line plus the priors. Its gradient is the posterior-weighted gradient of the rows,
so nothing is linearised in the offset.

**Grid.** One grid per line, shared by all its crossings, in each offset coordinate. A layer whose bars are narrow
along world x (T1) is read by delta_x, one narrow along z (EX, T2) by delta_z. Along each coordinate the cells have
their edges at every kink of the layers it reads: the bar faces, shifted by the chord's half-extent across the bar.
A coordinate on which the line reads no layer moves it only along its bars (first order): ``smooth_points``
Gauss-Hermite nodes.
- A cell fully inside one bar per layer takes its centre, with the cell's exact Gaussian mass.
- A partly-inside strip takes ``strip_points`` Gauss-Legendre points, with weight density times width.

Cells are at most ``h_max_mm`` wide, within ``n_sigma`` sigma (the mass beyond is dropped and the weights
renormalised). The 2D grid is the product of the two, pruned to the nodes whose 1D posterior (the other offset at 0)
lies within ``log_cut`` of the line's best.

**Exact and first order.** Along its own across coordinate every row is the exact clipped chord of the forward at
each node. The other coordinate moves the line along the bar, where the response is smooth (attenuation and
propagation on metre scales): it enters at first order, through the derivatives of q and t in an along-bar offset.
Layers where that move could reach a bar end (within ``n_sigma`` sigma plus the edge margin) do not read the line.
The geometry moves the chord across its bar; near a face its length changes faster than any linear term can follow
(log length is singular where the chord leaves the bar). So the clipped length is carried exactly: q adds
kq log(clip fraction at the moved chord centre / at the reference) (``k2_fit.clip_fraction``, half-extent floored at
``k2_fit.R_MIN_MM``: a chord nearly along the bar's thickness keeps a finite slope at the face; for such a chord,
half-extent r < R_MIN, the geometry slope of q at a face is too small by about r / R_MIN: less information, no bias at
the reference), and the rest of the geometry dependence is linear. The geometry and the response are
re-linearised between outer passes, as in ``k2_fit``, and the grid is re-planned at each reference's faces
(:func:`plan` with ``theta``), so the strips follow the faces as the fit moves them.

**Geometry held (user decision 2026-12-28, option C).** The marginal fit holds every geometry parameter at its
start (``fit(hold_geometry=True)``, the default; the data fit at ``theta0``, the alignment's, the closure at the truth)
and fits the response only. Floated, the geometry did not converge: a chord nearly along the bar's thickness (half-extent
r of 0.01 - 0.2 mm) at a side face has a clip fraction that is nearly a step in the chord centre; floored at R_MIN it is
a 1 mm ramp, sampled by the ~2 mm offset nodes, so the linearised geometry gradient differed from the exact NLL's by
factors of 2 - 10 (the response gradients agree to ~1%), and the outer passes stalled at shifts of 0.3 - 1 sigma
whatever the fixture size. The geometry comes from the exact-chord fit (``k2_fit``) and the alignment stages; its
uncertainty is not in the marginal's response errors. Floating it needs the exact derivative at a face (the boundary
term of the offset integral: option D, a possible follow-up, not started); ``hold_geometry=False`` keeps the old
behaviour for that work. The report records the held parameters (``held_fixed``).

**Information.** Fisher scoring uses the posterior-averaged row information (positive). The covariance at the end is
the Louis information: the averaged information minus, per line, the posterior covariance of the node scores. It is
positive near the maximum for a sample that constrains the parameters; parameters where it is not are reported
(``negative_variance``) and left out of the pulls. The scores carry the accidental mixture (scaled by the lit share);
the averaged information is the lit rows' (an upper bound: the difference is of order p_accidental over the lit
density, negligible except in a bar the moved chord barely enters, where the clip fraction already removes the
light).

**Closure.** The K7 closure draws continuous offsets and takes the exact clipped chords of the moved lines at the
true geometry (:func:`sample_continuous`), so it tests the quadrature as well as the fit; ``sampling="nodes"`` draws
from the discretised model instead (:func:`sample`, used for the Louis test).

**Memory and blocks.** The node rows (about 10^3 - 10^4 per line) keep their derivatives in float32 in the row geometry
columns (``k2_fit.GEO_COLS``). The 2D grid and its (row, entry) pairs are built per block of whole lines
(``PAIR_BLOCK`` pairs) and evaluated in chunks of ``PAIR_CHUNK`` pairs; the Louis scores accumulate sparsely per block.

Outputs contain detector data: keep them private (no raw KPP numbers in public repos).
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from . import k2_fit as F
from . import k2_forecast as K

AXES = (0, 2)                      # world x, z: the two offset coordinates


@dataclass(frozen=True)
class Marginal:
    """Offset prior and quadrature."""
    sigma_mm: float = 24.0
    n_sigma: float = 4.0
    h_max_mm: float = 2.0
    strip_points: int = 6
    log_cut: float = 25.0
    p_accidental: float = 1e-4       # a density in the rows' (log q, t) units [1 / (ns unit log PE)], see _mix
    reach_mm: float = 20.0           # bars this far beyond the moved chord get jobs too (geometry moves, see plan)
    smooth_points: int = 5           # Gauss-Hermite nodes of an offset the line reads no layer on (along its bars)

    def __post_init__(self):
        if not (self.sigma_mm > 0 and self.n_sigma > 0 and self.h_max_mm > 0 and self.strip_points >= 1
                and self.log_cut > 0 and 0 < self.p_accidental < 1 and self.reach_mm >= 0
                and self.smooth_points >= 1):
            raise ValueError("invalid offset marginal settings")


class Nodes(NamedTuple):
    """Flat 1D offset nodes: per node its line, axis (0: delta_x, 1: delta_z), offset [mm] and log weight (normalised
    per line and axis)."""
    line: np.ndarray
    axis: np.ndarray
    delta: np.ndarray
    logw: np.ndarray


def _norm_cdf(x):
    from scipy.special import ndtr
    return ndtr(x)


def layer_geometry(geom, sectors=K.TOP_SECTORS):
    """Per top layer: dict sector, bars (sorted along the layer's width axis), axes (thickness, width, length world
    indices), the width centres and half widths, the plane position, and the length centre and half length."""
    names = list(geom.sector_names)
    out = []
    for s in sectors:
        if s not in names:
            continue
        isec = names.index(s)
        for layer in np.unique(geom.layer[geom.sector == isec]):
            idx = np.flatnonzero((geom.sector == isec) & (geom.layer == layer))
            ta, wa, la = geom.local_to_world[idx[0]]
            if wa not in AXES:
                continue
            order = idx[np.argsort(geom.center[idx, wa])]
            out.append(dict(sector=s, bars=order, ta=int(ta), wa=int(wa), la=int(la), cw=geom.center[order, wa],
                            hw=geom.halflen[order, wa], plane=float(geom.center[order[0], ta]),
                            cl=geom.center[order, la], hl=geom.halflen[order, la],
                            half_t=geom.halflen[order, ta]))
    return out


PLAN_SLACK_MM = 50.0                 # bars this far beyond the reach are tested for the reference's face shift


def centre_shift(geom, theta, p, d, bars):
    """Per (line, bar): the shift [mm] of the unclipped chord's centre across the bar (bar frame, width axis) from
    geometry 0 to ``theta`` (``k2_forecast.chord_inputs``). In the line's frame the bar's faces move by minus it."""
    import jax.numpy as jnp
    n = len(bars)
    if n == 0:
        return np.zeros(0)
    names = list(geom.sector_names)
    sec = np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[bars]], np.int64)
    cs = K.sector_centres(geom)
    centre_s = np.stack([cs.get(s, np.zeros(3)) for s in K.TOP_SECTORS])
    l2w = geom.local_to_world
    args = tuple(jnp.asarray(a) for a in (d, np.zeros(n), sec, K.body_of_bar(geom)[bars], geom.center[bars],
                                          l2w[bars], geom.halflen[bars, l2w[bars, 0]], centre_s))

    def w(th):
        loc = K.chord_inputs(jnp.asarray(np.asarray(th, np.float64)), jnp.asarray(p), *args, 1.0)
        return np.asarray(0.5 * (loc[:, 1] + loc[:, 4]), np.float64)
    return w(theta) - w(np.zeros(len(theta)))


def plan(p, d, geom, mg, margin_mm, sectors=K.TOP_SECTORS, theta=None):
    """Offset nodes and forward jobs of lines ``p``, ``d`` (Mu2e frame, d_y = 1) at the bar faces of geometry
    ``theta`` (default 0).

    Returns (Nodes, jobs) with jobs a dict of ``line``, ``node`` (index into the nodes), ``bar``, ``axis`` (the
    node's offset axis), ``along`` (world index of the bar's length axis): one per (line, node, bar the moved line's
    chord enters). A layer reads a line only if the line at its plane, moved by up to the other offset's reach
    (n_sigma sigma) along the bars, stays inside the bars' length within ``margin_mm`` (as ``k2_forecast.crossings``:
    the along-bar offset is first order and assumes no bar end), and some bar of the layer is within reach.

    The cell edges and strips sit at the faces of geometry ``theta`` (:func:`centre_shift` per line and bar: the
    fit re-plans at each reference). A job also goes to every bar within ``mg.reach_mm`` of the moved chord: a bar
    that the chord misses at one reference (no row: the forward drops empty chords) may be lit at a later
    linearised step. An offset on which the line reads no layer moves it only along its bars (first order, smooth):
    it takes ``mg.smooth_points`` Gauss-Hermite nodes and no jobs. Nodes are ordered by line, then axis."""
    layers = layer_geometry(geom, sectors)
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    S, W, RM = mg.sigma_mm, mg.n_sigma * mg.sigma_mm, mg.reach_mm
    moved = theta is not None and np.any(np.asarray(theta) != 0)
    n = len(p)
    per_line = [[[], []] for _ in range(n)]            # per line and axis: breakpoints
    reads = [[[], []] for _ in range(n)]               # per line and axis: (bars, lo face, hi face, r, along axis)
    for L in layers:
        ta, wa, la = L["ta"], L["wa"], L["la"]
        ax = AXES.index(wa)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = (L["plane"] - p[:, ta]) / d[:, ta]
        X = p + lam[:, None] * d
        w0, l0 = X[:, wa], X[:, la]
        half_t = float(np.median(L["half_t"]))
        r = half_t * np.abs(u[:, wa] / u[:, ta])
        dh = half_t / np.abs(u[:, ta])
        ok = np.isfinite(lam) & (np.abs(u[:, ta]) > 1e-9)
        reach_c = np.where(ok, W + r + RM + PLAN_SLACK_MM, -np.inf)
        ci_, ck = np.nonzero(np.abs(L["cw"][None, :] - w0[:, None]) < L["hw"][None, :] + reach_c[:, None])
        # inside the length of a reached bar, with the margin and the along-bar reach
        along = np.abs(l0[ci_] - L["cl"][ck]) + dh[ci_] * np.abs(u[ci_, la]) < L["hl"][ck] - margin_mm - W
        cw = L["cw"][ck].astype(float)
        if moved and len(ci_):
            dlt = centre_shift(geom, theta, p[ci_], d[ci_], L["bars"][ck])
            if np.max(np.abs(dlt)) > 0.5 * PLAN_SLACK_MM:
                raise ValueError(f"geometry moves a {L['sector']} face by {np.max(np.abs(dlt)):.1f} mm (plan slack "
                                 f"{PLAN_SLACK_MM} mm)")
            cw = cw - dlt
        hw = L["hw"][ck]
        bounds = np.searchsorted(ci_, np.arange(n + 1))
        for i in np.flatnonzero(np.diff(bounds)):
            sl = slice(bounds[i], bounds[i + 1])
            cwi, hwi, ki = cw[sl], hw[sl], ck[sl]
            reach = (cwi - hwi < w0[i] + W + r[i] + RM) & (cwi + hwi > w0[i] - W - r[i] - RM)
            keep = reach & along[sl]                # each reached bar must hold the along-bar move
            if not keep.any():
                continue
            cwi, hwi, ki = cwi[keep], hwi[keep], ki[keep]
            faces = np.r_[cwi - hwi, cwi + hwi] - w0[i]
            per_line[i][ax].append(np.r_[faces - r[i], faces + r[i]])
            reads[i][ax].append((L["bars"][ki], cwi - hwi - w0[i], cwi + hwi - w0[i], r[i], la))
    nl, na, nd, nw = [], [], [], []
    jl, jn, jb, jx, jal = [], [], [], [], []
    from numpy.polynomial.hermite_e import hermegauss
    from numpy.polynomial.legendre import leggauss
    gx, gw = leggauss(mg.strip_points)
    hx, hwt = hermegauss(mg.smooth_points)
    hx, hwt = hx * S, hwt / hwt.sum()
    hx, hwt = hx[np.abs(hx) <= W], hwt[np.abs(hx) <= W]
    for i in range(n):
        for ax in (0, 1):
            if not reads[i][ax]:
                if reads[i][1 - ax] and len(hx):      # the offset moves the line along its bars only: smooth
                    nl += [i] * len(hx)
                    na += [ax] * len(hx)
                    nd += list(hx)
                    nw += list(np.log(hwt / hwt.sum()))
                continue
            br = np.concatenate(per_line[i][ax])
            br = np.unique(np.clip(np.r_[br, -W, W], -W, W))
            m = np.maximum(np.ceil((br[1:] - br[:-1]) / mg.h_max_mm - 1e-9).astype(int), 1)
            a = np.repeat(br[:-1], m) + (np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)) * \
                np.repeat((br[1:] - br[:-1]) / m, m)
            b = a + np.repeat((br[1:] - br[:-1]) / m, m)
            good = b - a > 1e-9
            a, b = a[good], b[good]
            mid = 0.5 * (a + b)
            faces = np.concatenate([np.r_[lo, hi] for _, lo, hi, _, _ in reads[i][ax]])
            rr = np.concatenate([np.full(2 * len(lo), r) for _, lo, _, r, _ in reads[i][ax]])
            strip = np.any(np.abs(faces[None, :] - mid[:, None]) < rr[None, :], axis=1)
            sx = (mid[strip, None] + 0.5 * (b - a)[strip, None] * gx[None, :]).ravel()
            sw = (0.5 * (b - a)[strip, None] * gw[None, :]).ravel() * np.exp(-0.5 * (sx / S) ** 2) / \
                (S * np.sqrt(2 * np.pi))
            cx = mid[~strip]
            cwt = _norm_cdf(b[~strip] / S) - _norm_cdf(a[~strip] / S)
            pos, wts = np.r_[sx, cx], np.r_[sw, cwt]
            o = np.argsort(pos, kind="stable")
            pos, wts = pos[o], wts[o]
            good = wts > 0
            pos, wts = pos[good], wts[good] / wts[good].sum()
            base = len(nl)
            nl += [i] * len(pos)
            na += [ax] * len(pos)
            nd += list(pos)
            nw += list(np.log(wts))
            # jobs: every bar of every layer read on this axis whose faces the moved chord overlaps (with the reach)
            for bars, lo, hi, r, la in reads[i][ax]:
                hit = (pos[:, None] + r + RM > lo[None, :]) & (pos[:, None] - r - RM < hi[None, :])
                kk, bb = np.nonzero(hit)
                jl += [i] * len(kk)
                jn += list(base + kk)
                jb += list(bars[bb])
                jx += [ax] * len(kk)
                jal += [la] * len(kk)
    nodes = Nodes(np.array(nl, np.int64), np.array(na, np.int64), np.array(nd, float), np.array(nw, float))
    jobs = dict(line=np.array(jl, np.int64), node=np.array(jn, np.int64), bar=np.array(jb, np.int64),
                axis=np.array(jx, np.int64), along=np.array(jal, np.int64))
    return nodes, jobs


# ---------------------------------------------------------------------------------------------------------------------
# The marginal problem

class MarginalProblem(NamedTuple):
    """Job rows matched to observations, the offset nodes and the per-line observed rows."""
    rows: F.Problem          # one per (job, SiPM) with an observation: the exact clipped-chord row at its node
    line: np.ndarray         # per row
    node: np.ndarray         # per row: its node (on the row's own axis)
    obs: np.ndarray          # per row: index into the line observations
    dqb: np.ndarray          # per row: d q / d (offset along the bar) [1 / mm]
    dtb: np.ndarray
    nodes: Nodes
    n_lines: int
    n_seen: np.ndarray       # per line: seen observed rows (each costs -log p_accidental where no chord lights it)
    mg: Marginal
    ref: object

    def central_rows(self):
        """Indices of the rows at each line's most central node per axis."""
        nd = self.nodes
        key = nd.line * 2 + nd.axis
        o = np.lexsort((np.abs(nd.delta), key))
        first = o[np.r_[True, key[o][1:] != key[o][:-1]]] if len(o) else o
        return np.flatnonzero(np.isin(self.node, first))

    def seed_view(self):
        """The rows at each line's most central node per axis (for starting values)."""
        return F.take(self.rows, self.central_rows())

    @property
    def ci(self):
        return self.rows.ci

    @property
    def sector(self):
        return self.rows.sector


def _job_points(p, d, t0, nodes, jobs):
    """Per job: the line point moved to its node, the direction and the time."""
    shift = np.zeros((len(jobs["line"]), 3))
    shift[np.arange(len(jobs["line"])), np.array(AXES)[jobs["axis"]]] = nodes.delta[jobs["node"]]
    return p[jobs["line"]] + shift, d[jobs["line"]], t0[jobs["line"]]


def _forward_jobs(geom, cfg, scfg, tables, pmap, nom, ref, dtype, chunk_steps, log):
    fw = F.Forward(geom, cfg, scfg, tables, pmap, nom, ref, dtype=dtype)

    def run(pj, dj, tj, bar, along):
        return fw.jobs(pj, dj, tj, bar, along=along, chunk_steps=chunk_steps, log=log, exact_length=True,
                       deriv_dtype=np.float32)
    return run


def build(lines, obs, layout, geom, cfg, scfg, tables, pmap, nom, ref, mg, *, detector_z0_mm, dtype="float64",
          chunk_steps=1024, sectors=K.TOP_SECTORS, log=print, forward=None):
    """:class:`MarginalProblem` at reference ``ref`` (planned at its faces). ``obs`` (:func:`observations`) holds
    every observed row of the lines (crossed and neighbour bars). ``forward`` (tests): a callable
    (p, d, t0, bar, along) -> the dict of ``k2_fit.Forward.jobs(exact_length=True)``; default the expected forward
    at ``ref``."""
    p, d, t0 = K.lines_to_mu2e(lines, detector_z0_mm)
    nodes, jobs = plan(p, d, geom, mg, nom.margin_mm, sectors, theta=ref.theta)
    pj, dj, tj = _job_points(p, d, t0, nodes, jobs)
    run = forward or _forward_jobs(geom, cfg, scfg, tables, pmap, nom, ref, dtype, chunk_steps, log)
    r = run(pj, dj, tj, jobs["bar"], jobs["along"])
    return assemble(r, jobs, nodes, obs, layout, geom, ref, mg, len(p), log=log)


def assemble(r, jobs, nodes, obs, layout, geom, ref, mg, n_lines, log=print):
    """Match the forward's job rows ``r`` (with the exact-length outputs) to the observations and build the
    :class:`MarginalProblem`. Rows of channels outside the layout are dropped (counted). The derivatives are kept in
    float32 (the memory of the node rows)."""
    missing = [k for k in ("w", "r", "hw", "aw", "kq", "sd", "bq", "bt") if k not in r]
    if missing:
        raise ValueError(f"the marginal needs the forward's exact-length outputs (missing {missing})")
    nch = 4 * geom.nbars
    line = jobs["line"][r["job"]]
    key = line * nch + r["channel"]
    o = np.argsort(obs.key)
    pos = np.clip(np.searchsorted(obs.key[o], key), 0, max(len(o) - 1, 0))
    hit = (obs.key[o][pos] == key) if len(o) else np.zeros(len(key), bool)
    sel = np.flatnonzero(hit)
    oi = o[pos][hit]
    ch = r["channel"][sel]
    ci = np.searchsorted(layout.channels, ch)
    inl = (ci < layout.nc) & (layout.channels[np.minimum(ci, max(layout.nc - 1, 0))] == ch)
    if not inl.all():
        log(f"# marginal: {int((~inl).sum())} node rows of channels outside the layout dropped")
        sel, oi, ch, ci = sel[inl], oi[inl], ch[inl], ci[inl]
    log(f"# marginal: {len(sel)} node rows observed of {len(key)}; {len(nodes.delta)} nodes")
    names = list(geom.sector_names)
    sector = np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[ch // 4]], np.int64)
    module = K.body_of_bar(geom)[ch // 4]

    def loc(k, extra=2):
        return F.as_local(np.asarray(r[k])[sel], module, extra).astype(np.float32)

    rows = F.Problem(ci, sector, module, r["q"][sel], r["t"][sel], loc("Dq"), loc("Dt"), r["refl"][sel],
                     obs.seen[oi], obs.logq[oi], obs.t[oi], obs.lo[oi], obs.hi[oi], obs.lthr0[oi], ref,
                     w=np.asarray(r["w"])[sel], r=np.asarray(r["r"])[sel], hw=np.asarray(r["hw"])[sel],
                     aw=loc("aw", 0), kq=np.asarray(r["kq"])[sel], sd=np.asarray(r["sd"])[sel],
                     bq=np.asarray(r["bq"])[sel], bt=np.asarray(r["bt"])[sel])
    obs_line = obs.key // nch
    n_seen = np.bincount(obs_line[obs.seen], minlength=n_lines).astype(float)
    return MarginalProblem(rows, line[sel], jobs["node"][r["job"]][sel], oi, np.asarray(r["dqb"])[sel],
                           np.asarray(r["dtb"])[sel], nodes, n_lines, n_seen, mg, ref)


def observations(rows, n_channels, use=None):
    """Every eligible observed row of the lines (crossed bars and neighbours), as ``k2_fit.Observations``."""
    rows = dict(rows)
    rows["dbar"] = np.zeros(len(np.asarray(rows["line"])), np.int64)        # all bars, not only the crossed one
    return F.observations(rows, n_channels, use)


# ---------------------------------------------------------------------------------------------------------------------
# Likelihood

PAIR_BLOCK = 1 << 20                 # (row, grid entry) pairs of whole lines indexed at once (24 bytes each)
PAIR_CHUNK = 1 << 15                 # pairs evaluated at once (their predictor jacobians)


def _check_order(nd):
    """The node layout the blocks rely on: ordered by line, then axis."""
    key = nd.line * 2 + nd.axis
    if len(key) and np.any(np.diff(key) < 0):
        raise ValueError("offset nodes must be ordered by line, then axis (plan)")


def _grid(nd, keep, n0=0, n1=None):
    """The pruned 2D grid of the lines of nodes [n0, n1) (whole lines): per entry its line, x node, z node (-1: no node
    of the line on that axis: it reads no layer there and no smooth node survives the cut) and log weight, ordered
    by line; ``keep`` [n_nodes] the 1D nodes that survive pruning (at least one per line and axis)."""
    n1 = len(nd.line) if n1 is None else n1
    line, axis = nd.line[n0:n1], nd.axis[n0:n1]
    lines = np.unique(line)
    nl = len(lines)
    li = np.searchsorted(lines, line)
    has = np.zeros((nl, 2), bool)
    has[li, axis] = True
    lists = []
    for ax in (0, 1):
        k = np.flatnonzero(keep[n0:n1] & (axis == ax))
        cnt = np.bincount(li[k], minlength=nl)
        full = np.where(has[:, ax], cnt, 1)                  # a line without the axis: one placeholder -1
        start = np.cumsum(full) - full
        vals = np.full(int(full.sum()), -1, np.int64)
        vals[start[li[k]] + np.arange(len(k)) - (np.cumsum(cnt) - cnt)[li[k]]] = k + n0
        lists.append((vals, start, full))
    (xv, xs, xc), (zv, zs, zc) = lists
    ne = xc * zc
    lr = np.repeat(np.arange(nl), ne)
    j = np.arange(int(ne.sum())) - np.repeat(np.cumsum(ne) - ne, ne)
    X = xv[xs[lr] + j // np.maximum(zc[lr], 1)]
    Z = zv[zs[lr] + j % np.maximum(zc[lr], 1)]
    lw = np.where(X >= 0, nd.logw[np.maximum(X, 0)], 0.0) + np.where(Z >= 0, nd.logw[np.maximum(Z, 0)], 0.0)
    return lines[lr], X, Z, lw


def _pairs(nd, X, Z, order, starts):
    """(row, grid entry) pairs: every row at a node that a grid entry uses, with the other axis' offset. ``order``
    the rows sorted by node, ``starts`` [n_nodes + 1] each node's first position in it."""
    R, E, DB = [], [], []
    for which, other in ((X, Z), (Z, X)):
        e = np.flatnonzero(which >= 0)
        cnt = starts[which[e] + 1] - starts[which[e]]
        ee = np.repeat(e, cnt)
        first = np.repeat(starts[which[e]], cnt)
        offs = np.arange(len(ee)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        R.append(order[first + offs])
        E.append(ee)
        DB.append(np.where(other[ee] >= 0, nd.delta[np.maximum(other[ee], 0)], 0.0))
    return np.concatenate(R), np.concatenate(E), np.concatenate(DB)


def _pair_problem(mp, R, DB):
    sub = F.take(mp.rows, R)
    return sub._replace(q=sub.q + mp.dqb[R] * DB, t=sub.t + mp.dtb[R] * DB)


def _mix(v, gp, seen, log_acc):
    """A seen row may also be an accidental pulse: -log(exp(-v) + p_accidental), its gradient scaled by the lit
    share. A bar the moved chord leaves (clip fraction F_MIN: 9.2 below in log PE) so tends to the unlit bar's
    -log p_accidental."""
    vm = np.where(seen, -np.logaddexp(-v, -log_acc), v)
    return vm, (None if gp is None else gp * np.exp(vm - v)[:, None])


def _line_blocks(cnt, budget=None):
    """Consecutive runs of lines with at most ``budget`` pairs each (a line above it alone): [(first, end)]."""
    budget = PAIR_BLOCK if budget is None else budget
    out, b0, acc = [], 0, 0
    for i, c in enumerate(cnt):
        if i > b0 and acc + c > budget:
            out.append((b0, i))
            b0, acc = i, 0
        acc += int(c)
    out.append((b0, len(cnt)))
    return out


def _score_matrix(pp, layout, gl, E, n_entries):
    """Sparse [n_entries, layout.n]: per grid entry the sum of its pairs' score contributions ``gl`` [pairs, NL]
    (local columns) in the full parameter vector."""
    from scipy import sparse
    cols = F.MODULE_MAP[pp.module]                                    # [pairs, NG_LOC]
    pr_i, lc = np.nonzero(cols >= 0)
    e = np.r_[E[pr_i], E, E]
    c = np.r_[cols[pr_i, lc], F.P + pp.ci, F.P + layout.nc + pp.ci]
    v = np.r_[gl[pr_i, lc], gl[:, F.NL - 2], gl[:, F.NL - 1]]
    return sparse.csr_matrix((v, (e, c)), shape=(n_entries, layout.n))   # duplicates summed


def _add_score_covariance(C, S, li, pi, n_lines):
    """C += sum over lines of the posterior covariance of the entries' scores: S^T diag(pi) S - sum_l m_l m_l^T with
    m_l = sum_{e in l} pi_e s_e. ``S`` the block's sparse entry scores, ``li`` the entries' block-local lines."""
    from scipy import sparse
    S = S.tocsc()
    uc = np.flatnonzero(np.diff(S.indptr))
    if not len(uc):
        return
    S = S[:, uc]
    A = (S.T @ sparse.diags(pi) @ S).toarray()
    Mt = sparse.csr_matrix((pi, (li, np.arange(len(pi)))), shape=(n_lines, len(pi))) @ S
    A -= (Mt.T @ Mt).toarray()
    C[np.ix_(uc, uc)] += A


def evaluate(mp, layout, x, nom, *, dtype="float64", prior=None, info=False, louis=False, step_skip=None):
    """(NLL, gradient, information or None) of the marginal at ``x``. The information is the posterior-averaged row
    information; with ``louis`` the per-line posterior covariance of the node scores is subtracted (the covariance of
    the fit); ``louis="step"``: the scoring metric of :func:`_step_information` (``step_skip``: its held parameters).

    Memory: the 1D pass runs in ``k2_fit.INFO_CHUNK`` rows. The 2D grid and its (row, entry) pairs are built per
    block of whole lines (``PAIR_BLOCK`` pairs; a line above it alone: its pair indices are held, 24 bytes a pair)
    and evaluated in ``PAIR_CHUNK`` pairs: a first pass for the line posteriors (keeping the row gradients), a second
    for the predictor jacobians, the gradient, the information and the Louis scores (one pass when the block fits one
    chunk)."""
    mg = mp.mg
    log_acc = -np.log(mg.p_accidental)
    rows = mp.rows
    base_r = np.where(rows.seen, log_acc, 0.0)
    nd = mp.nodes
    _check_order(nd)
    n = len(rows.q)
    # 1D pass (other offset 0): prune
    v0 = np.empty(n)
    for r0 in range(0, n, F.INFO_CHUNK):
        sl = slice(r0, min(n, r0 + F.INFO_CHUNK))
        v, _ = F.row_nll(rows, F.predictors(rows, layout, x, rows=sl), nom, dtype, sl)
        v0[sl] = _mix(v, None, rows.seen[sl], log_acc)[0]
    if not np.all(np.isfinite(v0)):
        return np.inf, None, None
    nn = len(nd.line)
    S1 = nd.logw - np.bincount(mp.node, v0 - base_r, nn)
    key = nd.line * 2 + nd.axis
    best = np.full(2 * mp.n_lines, -np.inf)
    np.maximum.at(best, key, S1)
    keep = S1 >= best[key] - mg.log_cut
    order = np.argsort(mp.node, kind="stable")
    starts = np.searchsorted(mp.node[order], np.arange(nn + 1))
    nrow = np.diff(starts).astype(float)
    lines_u, n_start = np.unique(nd.line, return_index=True)
    n_end = np.r_[n_start[1:], nn]
    lin = np.searchsorted(lines_u, nd.line)
    kc = np.zeros((len(lines_u), 2))
    rk = np.zeros((len(lines_u), 2))
    np.add.at(kc, (lin[keep], nd.axis[keep]), 1.0)
    np.add.at(rk, (lin[keep], nd.axis[keep]), nrow[keep])
    kc = np.maximum(kc, 1.0)                                            # an axis the line does not read: one entry
    pairs_line = rk[:, 0] * kc[:, 1] + rk[:, 1] * kc[:, 0]
    nll = float(np.sum(mp.n_seen * log_acc))
    grad = np.zeros(layout.n)
    acc = F.InfoAccumulator(layout, dtype) if info else None     # the row information on the device in dtype
    C = np.zeros((layout.n, layout.n)) if (info and louis) else None

    def rows_at(R, DB, jac):
        pp = _pair_problem(mp, R, DB)
        pr = F.predictors(pp, layout, x, jacobian=jac)
        v, gp = F.row_nll(pp, pr, nom, dtype)
        v, gp = _mix(v, gp, pp.seen, log_acc)
        return pp, pr, v, gp

    for b0, b1 in (_line_blocks(pairs_line) if len(lines_u) else []):
        L, X, Z, lw = _grid(nd, keep, n_start[b0], n_end[b1 - 1])
        R, E, DB = _pairs(nd, X, Z, order, starts)
        ne, npair = len(L), len(R)
        chunks = [slice(c0, min(npair, c0 + PAIR_CHUNK)) for c0 in range(0, npair, PAIR_CHUNK)]
        one = len(chunks) == 1
        T = lw.copy()
        kept, gps = None, []
        for c in chunks:
            pp, pr, v, gp = rows_at(R[c], DB[c], jac=one)
            if not np.all(np.isfinite(v)):
                return np.inf, None, None
            T -= np.bincount(E[c], v - base_r[R[c]], ne)
            if one:
                kept = (pp, pr, gp)
            else:
                gps.append(gp)                                         # the row gradients (48 bytes a pair in float64)
        li = np.searchsorted(lines_u[b0:b1], L)                        # block-local line of each entry
        nb = b1 - b0
        mx = np.full(nb, -np.inf)
        np.maximum.at(mx, li, T)
        lse = mx + np.log(np.bincount(li, np.exp(T - mx[li]), nb))
        nll -= float(np.sum(lse))
        pi = np.exp(T - lse[li])
        Sb = None
        for ic, c in enumerate(chunks):
            if one:
                pp, pr, gp = kept
            else:                                                       # the predictor jacobians only
                pp = _pair_problem(mp, R[c], DB[c])
                pr, gp = F.predictors(pp, layout, x, jacobian=True), gps[ic]
            w = pi[E[c]]
            gl0 = np.einsum("nk,nkl->nl", gp, pr["J"])
            grad += F._scatter(gl0 * w[:, None], pp, layout, slice(None))
            if info:
                acc.add(pr, pp.lo, pp.hi, pp.module, pp.ci, nom, pp.lthr0, w)
                if louis:
                    Sc = _score_matrix(pp, layout, gl0, E[c], ne)
                    Sb = Sc if Sb is None else Sb + Sc
        if info and louis and Sb is not None:
            _add_score_covariance(C, Sb, li, pi, nb)
    H = None
    if info:
        H = acc.dense()
        if louis == "step":
            H = _step_information(H, C, prior, step_skip)
        elif louis:
            H -= C
    nll = F.add_prior(prior, x, nll, grad, H)
    return nll, grad, H


STEP_NEG_TOL = 1e-6         # Louis information with an eigenvalue below -tol x largest: not positive, not a step metric


def _step_information(H, C, prior, skip=None):
    """The scoring metric of the marginal fit: the Louis information H - C where it is positive semidefinite (with the
    prior) on the parameters not in ``skip`` (the held ones: their rows do not enter the steps, and the held geometry's
    Louis block need not be positive), else the averaged information H. The averaged information exceeds the marginal's curvature by the
    posterior covariance of the node scores, so scoring with it converges linearly (decrements of 0.02-0.3 per
    iteration over 30 iterations in the closures); the Louis matrix gives Newton-like steps. The line search keeps
    every step a descent either way."""
    Hl = H - C
    T = Hl.copy()
    if prior is not None:
        ix = prior.index()
        T[np.ix_(ix, ix)] += prior.info
    if skip is not None:
        free = np.setdiff1d(np.arange(len(T)), skip)
        T = T[np.ix_(free, free)]
    w = np.linalg.eigvalsh(0.5 * (T + T.T))
    return Hl if w[0] >= -STEP_NEG_TOL * max(w[-1], 1.0) else H


def step_evaluate(mp, layout, x, nom, *, dtype="float64", prior=None, info=False, skip=None):
    """:func:`evaluate` with the Louis step metric (:func:`_step_information`; ``skip``: the held parameters) as its
    information: the evaluator of :func:`fit`'s scoring."""
    return evaluate(mp, layout, x, nom, dtype=dtype, prior=prior, info=info, louis="step" if info else False,
                    step_skip=skip)


def final_information(mp, layout, x, nom, *, dtype="float64", prior=None):
    return evaluate(mp, layout, x, nom, dtype=dtype, prior=prior, info=True, louis=True)[2]


# ---------------------------------------------------------------------------------------------------------------------
# Pseudo-data and fit

def sample(mp, layout, x, nom, rng, max_rounds=200):
    """Pseudo-observations of every observed row of the lines from the discretised marginal model itself: per line
    and axis a node drawn with the quadrature weights (no node on an axis: offset 0); the rows of the bars the moved
    line lights at the drawn node from the fit's row model (``k2_fit.sample``), the other axis' offset at first
    order; every other row silent (accidentals left out). Returns (seen, logq, t) per line observation (the order of
    the observation arrays the problem was built from) and the drawn offsets [n_lines, 2]."""
    nd = mp.nodes
    n_obs = int(mp.obs.max()) + 1 if len(mp.obs) else 0
    dl = np.zeros((mp.n_lines, 2))
    pick = np.zeros(len(nd.line), bool)
    if len(nd.line):
        key = nd.line * 2 + nd.axis                         # nodes are ordered by (line, axis)
        _, start = np.unique(key, return_index=True)
        end = np.r_[start[1:], len(key)]
        w = np.exp(nd.logw)
        c = np.cumsum(w)
        before = np.r_[0.0, c][start]
        tot = np.add.reduceat(w, start)
        idx = np.searchsorted(c, before + rng.random(len(start)) * tot, side="right")
        idx = np.clip(idx, start, end - 1)
        pick[idx] = True
        dl[nd.line[idx], nd.axis[idx]] = nd.delta[idx]
    R = np.flatnonzero(pick[mp.node])
    ax = nd.axis[mp.node[R]]
    DB = dl[mp.line[R], 1 - ax]
    pp = _pair_problem(mp, R, DB)
    s = F.sample(pp, layout, x, nom, rng, max_rounds)
    seen, logq, t = np.zeros(n_obs, bool), np.full(n_obs, np.nan), np.full(n_obs, np.nan)
    o = mp.obs[R]
    if len(np.unique(o)) != len(o):
        raise RuntimeError("one observation lit twice by the drawn offset")
    seen[o], logq[o], t[o] = s.seen, s.logq, s.tobs
    return seen, logq, t, dl


GEOMETRY = np.arange(F.G)            # the global indices held by ``hold_geometry`` (module docstring)


SCORING_TOL = 1e-4          # the marginal's scoring stops at a decrement below this: ~0.01 sigma from the optimum


def fit(make_problem, layout, x0, nom, *, hold_geometry=True, scoring_tol=SCORING_TOL, **kw):
    """``k2_fit.fit_problem_rows`` with the marginal likelihood, Louis scoring steps (:func:`step_evaluate`) and the
    Louis covariance. ``hold_geometry``: every geometry parameter held at its value in ``x0`` (module docstring).
    ``scoring_tol``: each iteration costs a Louis evaluate, and below a decrement of 1e-4 the steps move the
    parameters by ~0.01 sigma; in float32 the NLL's rounding (~3e-6 on 10^4 rows) stops the line search near 1e-6, so
    the exact fit's 1e-6 made float32 fits run to the iteration limit on steps of 1e-8."""
    hold = GEOMETRY if hold_geometry else None
    return F.fit_problem_rows(make_problem, layout, x0, nom, evaluator=functools.partial(step_evaluate, skip=hold),
                              final_info=final_information, hold=hold, scoring_tol=scoring_tol, **kw)


def pseudo_observations(mp_rows, jobs, nodes, geom, nom, window_ns=None):
    """``k2_fit.Observations`` template of every (line, channel) the forward lights at some node (to be filled by
    :func:`sample`): the window centred on the row's time at its most central node, the nominal threshold."""
    w = nom.window_ns if window_ns is None else window_ns
    nch = 4 * geom.nbars
    line = jobs["line"][mp_rows["job"]]
    key = line * nch + mp_rows["channel"]
    cen = np.abs(nodes.delta[jobs["node"][mp_rows["job"]]])
    o = np.lexsort((cen, key))
    first = np.r_[True, key[o][1:] != key[o][:-1]]
    k, t = key[o][first], mp_rows["t"][o][first]
    n = len(k)
    return F.Observations(k, np.zeros(n, bool), np.full(n, np.nan), np.full(n, np.nan), t - w, t + w,
                          np.full(n, np.log(nom.threshold_pe)))


def draw_offsets(mg, n, rng):
    """Per line the offset (delta_x, delta_z) [n, 2] from the prior N(0, sigma^2) truncated at n_sigma sigma (the
    quadrature's support)."""
    W = mg.n_sigma * mg.sigma_mm
    out = mg.sigma_mm * rng.standard_normal((n, 2))
    bad = np.abs(out) > W
    while bad.any():
        out[bad] = mg.sigma_mm * rng.standard_normal(int(bad.sum()))
        bad = np.abs(out) > W
    return out


TRUTH_PLAN = Marginal(sigma_mm=1e-3, n_sigma=1.0, h_max_mm=1.0, strip_points=1, reach_mm=1.0, smooth_points=1)


def sample_continuous(p, d, t0, offsets, obs, layout, x, nom, geom, ref, run, rng, margin_mm, max_rounds=200):
    """Pseudo-observations of ``obs`` from the exact model: each line moved by its continuous offset
    [n_lines, 2], its chords re-intersected and clipped by the forward at the truth ``ref`` (``run(p, d, t0, bar,
    along)``) for every bar it enters, the rows of the observed channels drawn from the fit's row model
    (``k2_fit.sample``), every other row silent (accidentals left out). Returns (seen, logq, t) per observation."""
    pm = p.copy()
    pm[:, list(AXES)] += offsets
    nodes, jobs = plan(pm, d, geom, TRUTH_PLAN, margin_mm, theta=ref.theta)
    pj, dj, tj = _job_points(pm, d, t0, nodes, jobs)
    mp = assemble(run(pj, dj, tj, jobs["bar"], jobs["along"]), jobs, nodes, obs, layout, geom, ref, TRUTH_PLAN,
                  len(p), log=lambda *_: None)
    R = mp.central_rows()
    o = mp.obs[R]
    if len(np.unique(o)) != len(o):
        raise RuntimeError("one observation lit twice by the moved line")
    s = F.sample(F.take(mp.rows, R), layout, x, nom, rng, max_rounds)
    n = len(obs.key)
    seen, logq, t = np.zeros(n, bool), np.full(n, np.nan), np.full(n, np.nan)
    seen[o], logq[o], t[o] = s.seen, s.logq, s.tobs
    return seen, logq, t


def _ref_key(ref):
    return tuple(np.round(np.r_[ref.theta, ref.log_atten, ref.log_speed], 12))


def _replanned(p, d, t0, geom, mg, margin_mm, obs, layout, run_at, log, first=None):
    """make(ref) for ``k2_fit.fit_problem_rows``: the nodes and jobs re-planned at the reference's faces, the forward
    at the reference (``run_at(ref)`` -> job forward), assembled against ``obs``; the last one cached. ``first``
    (ref, nodes, jobs, forward rows): a pass already run, reused for that reference."""
    cache = {}

    def make(ref):
        key = _ref_key(ref)
        if key not in cache:
            cache.clear()
            if first is not None and key == _ref_key(first[0]):
                _, nodes, jobs, r = first
            else:
                nodes, jobs = plan(p, d, geom, mg, margin_mm, theta=ref.theta)
                pj, dj, tj = _job_points(p, d, t0, nodes, jobs)
                r = run_at(ref)(pj, dj, tj, jobs["bar"], jobs["along"])
            cache[key] = assemble(r, jobs, nodes, obs, layout, geom, ref, mg, len(p), log=log)
        return cache[key]
    return make


def closure(lines, geom, cfg, scfg, tables, pmap, nom, mg, *, detector_z0_mm, truth_overrides=None, e_sigma=0.1,
            o_sigma=0.5, seed=0, dtype="float64", chunk_steps=1024, prior=None, forward=None, sampling="continuous",
            hold_geometry=True, log=print, **kw):
    """K7 with the offset marginal: offsets drawn per line from the prior, pseudo-data at the truth, the marginal
    fit from the nominal start (``hold_geometry``: the geometry held at the truth's, as the data fit holds it at the
    alignment's; else from the nominal). ``sampling``: "continuous" (default; :func:`sample_continuous`: continuous offsets,
    exact clipped chords of the moved lines at the true geometry, so the quadrature is tested too) or "nodes"
    (:func:`sample`: the discretised model itself, as the Louis test samples). ``forward(ref)`` (tests): a factory of
    the job forward; default the expected forward. Returns dict truth, fit, layout, pulls, offsets."""
    if sampling not in ("continuous", "nodes"):
        raise ValueError(f"unknown sampling {sampling!r}")
    rng = np.random.default_rng(seed)
    p, d, t0 = K.lines_to_mu2e(lines, detector_z0_mm)

    def run_at(ref):
        return forward(ref) if forward is not None else _forward_jobs(geom, cfg, scfg, tables, pmap, nom, ref, dtype,
                                                                      chunk_steps, log)

    ref0 = F.Reference()
    nodes, jobs = plan(p, d, geom, mg, nom.margin_mm)
    pj, dj, tj = _job_points(p, d, t0, nodes, jobs)
    r0 = run_at(ref0)(pj, dj, tj, jobs["bar"], jobs["along"])
    obs = pseudo_observations(r0, jobs, nodes, geom, nom)
    ch = obs.key % (4 * geom.nbars)
    ch_u = np.unique(ch)
    names = list(geom.sector_names)
    layout = F.Layout(ch_u, np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[ch_u // 4]], np.int64))
    xt = F.truth_vector(layout, nom, truth_overrides, e_sigma, o_sigma, rng)
    ref_t = F.Reference.of(xt)
    if sampling == "continuous":
        dl = draw_offsets(mg, len(p), rng)
        seen, logq, t = sample_continuous(p, d, t0, dl, obs, layout, xt, nom, geom, ref_t, run_at(ref_t), rng,
                                          nom.margin_mm)
    else:
        mp_t = _replanned(p, d, t0, geom, mg, nom.margin_mm, obs, layout, run_at, log)(ref_t)
        seen, logq, t, dl = sample(mp_t, layout, xt, nom, rng)
        n = len(obs.key)
        seen = np.r_[seen, np.zeros(n - len(seen), bool)]
        logq, t = np.r_[logq, np.full(n - len(logq), np.nan)], np.r_[t, np.full(n - len(t), np.nan)]
    obs = obs._replace(seen=seen, logq=logq, t=t)
    make = _replanned(p, d, t0, geom, mg, nom.margin_mm, obs, layout, run_at, log, first=(ref0, nodes, jobs, r0))
    x0 = F.start_vector(layout, nom, xt[:F.G] if hold_geometry else None)
    res = fit(make, layout, x0, nom, dtype=dtype, prior=prior, log=log, hold_geometry=hold_geometry, **kw)
    return dict(truth=xt, fit=res, layout=layout, offsets=dl, **F.pulls(res, xt, layout))


def fit_data(lines, obs, geom, cfg, scfg, tables, pmap, nom, mg, *, detector_z0_mm, theta0=None, prior=None,
             dtype="float64", chunk_steps=1024, hold_geometry=True, log=print, **kw):
    """The marginal fit of observations ``obs`` (:func:`observations`: crossed and neighbour bars) of ``lines``
    from the nominal start (geometry ``theta0``, held there with ``hold_geometry``: module docstring), re-planned at
    each reference's faces."""
    p, d, t0 = K.lines_to_mu2e(lines, detector_z0_mm)
    ref0 = F.Reference(np.zeros(F.G) if theta0 is None else np.asarray(theta0, float))
    nodes, jobs = plan(p, d, geom, mg, nom.margin_mm, theta=ref0.theta)
    pj, dj, tj = _job_points(p, d, t0, nodes, jobs)
    log(f"# marginal plan: {len(nodes.delta)} nodes, {len(jobs['line'])} chord jobs for {len(p)} lines")

    def run_at(ref):
        return _forward_jobs(geom, cfg, scfg, tables, pmap, nom, ref, dtype, chunk_steps, log)

    r0 = run_at(ref0)(pj, dj, tj, jobs["bar"], jobs["along"])
    nch = 4 * geom.nbars
    key = jobs["line"][r0["job"]] * nch + r0["channel"]
    ch = np.unique(r0["channel"][np.isin(key, obs.key)])
    names = list(geom.sector_names)
    layout = F.Layout(ch, np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[ch // 4]], np.int64))
    make = _replanned(p, d, t0, geom, mg, nom.margin_mm, obs, layout, run_at, log, first=(ref0, nodes, jobs, r0))
    res = fit(make, layout, F.start_vector(layout, nom, theta0), nom, dtype=dtype, prior=prior, log=log,
              hold_geometry=hold_geometry, **kw)
    res["layout"] = layout
    return res
