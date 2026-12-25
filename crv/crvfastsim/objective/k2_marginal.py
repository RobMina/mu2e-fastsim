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
``k2_fit.R_MIN_MM``), and the rest of the geometry dependence is linear. The geometry and the response are
re-linearised between outer passes, as in ``k2_fit``; the grid is planned on the nominal faces.

**Information.** Fisher scoring uses the posterior-averaged row information (positive). The covariance at the end is
the Louis information: the averaged information minus, per line, the posterior covariance of the node scores. It is
positive near the maximum for a sample that constrains the parameters; parameters where it is not are reported
(``negative_variance``) and left out of the pulls.

**Memory and blocks.** The node rows (about 10^3 - 10^4 per line) keep their derivatives in float32 in the row geometry
columns (``k2_fit.GEO_COLS``); the likelihood runs in blocks of whole lines (``PAIR_BLOCK`` pairs).

Outputs contain detector data: keep them private (no raw KPP numbers in public repos).
"""
from __future__ import annotations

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

    def __post_init__(self):
        if not (self.sigma_mm > 0 and self.n_sigma > 0 and self.h_max_mm > 0 and self.strip_points >= 1
                and self.log_cut > 0 and 0 < self.p_accidental < 1 and self.reach_mm >= 0):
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


def plan(p, d, geom, mg, margin_mm, sectors=K.TOP_SECTORS):
    """Offset nodes and forward jobs of lines ``p``, ``d`` (Mu2e frame, d_y = 1).

    Returns (Nodes, jobs) with jobs a dict of ``line``, ``node`` (index into the nodes), ``bar``, ``axis`` (the
    node's offset axis), ``along`` (world index of the bar's length axis): one per (line, node, bar the moved line's
    chord enters). A layer reads a line only if the line at its plane, moved by up to the other offset's reach
    (n_sigma sigma) along the bars, stays inside the bars' length within ``margin_mm`` (as ``k2_forecast.crossings``:
    the along-bar offset is first order and assumes no bar end), and some bar of the layer is within reach.

    The nodes and jobs are planned on the nominal faces. A job also goes to every bar within ``mg.reach_mm`` of the
    moved chord: the fit's geometry moves the bars, and a bar that the chord misses at one reference (no row: the
    forward drops empty chords) may be lit at a later one."""
    layers = layer_geometry(geom, sectors)
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    S, W, RM = mg.sigma_mm, mg.n_sigma * mg.sigma_mm, mg.reach_mm
    n = len(p)
    per_line = [[[], []] for _ in range(n)]            # per line and axis: (breakpoints, strips, layer entries)
    reads = [[[], []] for _ in range(n)]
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
        along_ok = np.zeros(n, bool)
        for k in range(len(L["bars"])):        # inside the length of the bar(s) under the line, with the margin
            along_ok |= (np.abs(l0 - L["cl"][k]) + dh * np.abs(u[:, la]) < L["hl"][k] - margin_mm - W) & \
                        (np.abs(w0 - L["cw"][k]) < L["hw"][k] + W + r + RM)
        ok = np.isfinite(lam) & (np.abs(u[:, ta]) > 1e-9) & along_ok
        for i in np.flatnonzero(ok):
            reach = (L["cw"] - L["hw"] < w0[i] + W + r[i] + RM) & (L["cw"] + L["hw"] > w0[i] - W - r[i] - RM)
            if not reach.any():
                continue
            faces = np.r_[L["cw"][reach] - L["hw"][reach], L["cw"][reach] + L["hw"][reach]] - w0[i]
            per_line[i][ax].append(np.r_[faces - r[i], faces + r[i]])
            reads[i][ax].append((L, w0[i], r[i], np.flatnonzero(reach)))
    nl, na, nd, nw = [], [], [], []
    jl, jn, jb, jx, jal = [], [], [], [], []
    from numpy.polynomial.legendre import leggauss
    gx, gw = leggauss(mg.strip_points)
    for i in range(n):
        for ax in (0, 1):
            if not reads[i][ax]:
                continue
            br = np.concatenate(per_line[i][ax])
            br = np.unique(np.clip(np.r_[br, -W, W], -W, W))
            cells = []
            for a, b in zip(br[:-1], br[1:]):
                m = int(np.ceil((b - a) / mg.h_max_mm - 1e-9))
                e = np.linspace(a, b, max(m, 1) + 1)
                cells += list(zip(e[:-1], e[1:]))
            pos, wts = [], []
            for a, b in cells:
                if b - a <= 1e-9:
                    continue
                mid = 0.5 * (a + b)
                strip = any(np.any(np.abs((L["cw"][rc] - L["hw"][rc] - w0) - mid) < r) |
                            np.any(np.abs((L["cw"][rc] + L["hw"][rc] - w0) - mid) < r)
                            for L, w0, r, rc in reads[i][ax])
                if strip:
                    x = 0.5 * (a + b) + 0.5 * (b - a) * gx
                    pos += list(x)
                    wts += list(0.5 * (b - a) * gw * np.exp(-0.5 * (x / S) ** 2) / (S * np.sqrt(2 * np.pi)))
                else:
                    pos.append(mid)
                    wts.append(_norm_cdf(b / S) - _norm_cdf(a / S))
            pos, wts = np.array(pos), np.array(wts)
            good = wts > 0
            pos, wts = pos[good], wts[good] / wts[good].sum()
            base = len(nl)
            nl += [i] * len(pos)
            na += [ax] * len(pos)
            nd += list(pos)
            nw += list(np.log(wts))
            # jobs: every bar of every layer read on this axis whose faces the moved chord overlaps
            for L, w0, r, rc in reads[i][ax]:
                lo = L["cw"][rc] - L["hw"][rc] - w0
                hi = L["cw"][rc] + L["hw"][rc] - w0
                hit = (pos[:, None] + r + RM > lo[None, :]) & (pos[:, None] - r - RM < hi[None, :])
                kk, bb = np.nonzero(hit)
                jl += [i] * len(kk)
                jn += list(base + kk)
                jb += list(L["bars"][rc][bb])
                jx += [ax] * len(kk)
                jal += [L["la"]] * len(kk)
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

    def seed_view(self):
        """The rows at each line's most central node per axis (for starting values)."""
        nd = self.nodes
        key = nd.line * 2 + nd.axis
        o = np.lexsort((np.abs(nd.delta), key))
        first = o[np.r_[True, key[o][1:] != key[o][:-1]]] if len(o) else o
        return F.take(self.rows, np.isin(self.node, first))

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
    """:class:`MarginalProblem` at reference ``ref``. ``obs`` (:func:`observations`) holds every observed row of the
    lines (crossed and neighbour bars). ``forward`` (tests): a callable (p, d, t0, bar, along) -> the dict of
    ``k2_fit.Forward.jobs(exact_length=True)``; default the expected forward at ``ref``."""
    p, d, t0 = K.lines_to_mu2e(lines, detector_z0_mm)
    nodes, jobs = plan(p, d, geom, mg, nom.margin_mm, sectors)
    pj, dj, tj = _job_points(p, d, t0, nodes, jobs)
    run = forward or _forward_jobs(geom, cfg, scfg, tables, pmap, nom, ref, dtype, chunk_steps, log)
    r = run(pj, dj, tj, jobs["bar"], jobs["along"])
    return assemble(r, jobs, nodes, obs, layout, geom, ref, mg, len(p), log=log)


def assemble(r, jobs, nodes, obs, layout, geom, ref, mg, n_lines, log=print):
    """Match the forward's job rows ``r`` (with the exact-length outputs) to the observations and build the
    :class:`MarginalProblem`. Rows of channels outside the layout are dropped (counted). The derivatives are kept in
    float32 (the memory of the node rows)."""
    missing = [k for k in ("w", "r", "hw", "aw", "kq") if k not in r]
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
                     aw=loc("aw", 0), kq=np.asarray(r["kq"])[sel])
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

PAIR_BLOCK = 1 << 16                 # (row, grid entry) pairs per block of whole lines in evaluate


def _grid(mp, keep):
    """The pruned 2D grid: per entry its line, x node, z node (-1: the line reads no layer on that axis) and log
    weight, sorted by line; ``keep`` [n_nodes] the 1D nodes that survive pruning."""
    nd = mp.nodes
    lines = np.unique(nd.line)
    nl = len(lines)
    li = np.searchsorted(lines, nd.line)
    has = np.zeros((nl, 2), bool)
    has[li, nd.axis] = True
    lists = []
    for ax in (0, 1):
        k = np.flatnonzero(keep & (nd.axis == ax))          # nodes are ordered by line (plan)
        cnt = np.bincount(li[k], minlength=nl)
        full = np.where(has[:, ax], cnt, 1)                  # a line without the axis: one placeholder -1
        start = np.cumsum(full) - full
        vals = np.full(int(full.sum()), -1, np.int64)
        vals[start[li[k]] + np.arange(len(k)) - (np.cumsum(cnt) - cnt)[li[k]]] = k
        lists.append((vals, start, full))
    (xv, xs, xc), (zv, zs, zc) = lists
    ne = xc * zc
    lr = np.repeat(np.arange(nl), ne)
    j = np.arange(int(ne.sum())) - np.repeat(np.cumsum(ne) - ne, ne)
    X = xv[xs[lr] + j // np.maximum(zc[lr], 1)]
    Z = zv[zs[lr] + j % np.maximum(zc[lr], 1)]
    L = lines[lr]
    lw = np.where(X >= 0, nd.logw[np.maximum(X, 0)], 0.0) + np.where(Z >= 0, nd.logw[np.maximum(Z, 0)], 0.0)
    return L, X, Z, lw


def _pairs(mp, L, X, Z):
    """(row, grid entry) pairs: every row at a node that a grid entry uses, with the other axis' offset; sorted by
    entry (so by line)."""
    nd = mp.nodes
    order = np.argsort(mp.node, kind="stable")
    starts = np.searchsorted(mp.node[order], np.arange(len(nd.line) + 1))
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
    R, E, DB = np.concatenate(R), np.concatenate(E), np.concatenate(DB)
    o = np.argsort(E, kind="stable")
    return R[o], E[o], DB[o]


def _pair_problem(mp, R, DB):
    sub = F.take(mp.rows, R)
    return sub._replace(q=sub.q + mp.dqb[R] * DB, t=sub.t + mp.dtb[R] * DB)


def _mix(v, gp, seen, log_acc):
    """A seen row may also be an accidental pulse: -log(exp(-v) + p_accidental), its gradient scaled by the lit
    share. A bar the moved chord leaves (clip fraction F_MIN) so tends to the unlit bar's -log p_accidental."""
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


def evaluate(mp, layout, x, nom, *, dtype="float64", prior=None, info=False, louis=False):
    """(NLL, gradient, information or None) of the marginal at ``x``. The information is the posterior-averaged row
    information; with ``louis`` the per-line posterior covariance of the node scores is subtracted (the covariance of
    the fit). The rows and the (row, grid entry) pairs are processed in blocks (``k2_fit.INFO_CHUNK`` rows,
    ``PAIR_BLOCK`` pairs of whole lines)."""
    mg = mp.mg
    log_acc = -np.log(mg.p_accidental)
    rows = mp.rows
    base_r = np.where(rows.seen, log_acc, 0.0)
    nd = mp.nodes
    n = len(rows.q)
    # 1D pass (other offset 0): prune
    v0 = np.empty(n)
    for r0 in range(0, n, F.INFO_CHUNK):
        sl = slice(r0, min(n, r0 + F.INFO_CHUNK))
        v, _ = F.row_nll(rows, F.predictors(rows, layout, x, rows=sl), nom, dtype, sl)
        v0[sl] = _mix(v, None, rows.seen[sl], log_acc)[0]
    if not np.all(np.isfinite(v0)):
        return np.inf, None, None
    S1 = nd.logw - np.bincount(mp.node, v0 - base_r, len(nd.line))
    key = nd.line * 2 + nd.axis
    best = np.full(2 * mp.n_lines, -np.inf)
    np.maximum.at(best, key, S1)
    keep = S1 >= best[key] - mg.log_cut
    L, X, Z, lw = _grid(mp, keep)
    R, E, DB = _pairs(mp, L, X, Z)
    lines_u, e_start = np.unique(L, return_index=True)
    e_end = np.r_[e_start[1:], len(L)]
    p_start = np.searchsorted(E, e_start)
    p_end = np.r_[p_start[1:], len(E)]
    nll = float(np.sum(mp.n_seen * log_acc))
    grad = np.zeros(layout.n)
    acc = F.InfoAccumulator(layout) if info else None
    C = np.zeros((layout.n, layout.n)) if (info and louis) else None
    for b0, b1 in (_line_blocks(p_end - p_start) if len(lines_u) else []):
        e0, e1, q0, q1 = e_start[b0], e_end[b1 - 1], p_start[b0], p_end[b1 - 1]
        Rb, Eb, DBb = R[q0:q1], E[q0:q1] - e0, DB[q0:q1]
        pp = _pair_problem(mp, Rb, DBb)
        pr = F.predictors(pp, layout, x, jacobian=True)
        v, gp = F.row_nll(pp, pr, nom, dtype)
        v, gp = _mix(v, gp, pp.seen, log_acc)
        if not np.all(np.isfinite(v)):
            return np.inf, None, None
        T = lw[e0:e1] - np.bincount(Eb, v - base_r[Rb], e1 - e0)
        li = np.searchsorted(lines_u[b0:b1], L[e0:e1])            # block-local line of each entry
        nb = b1 - b0
        mx = np.full(nb, -np.inf)
        np.maximum.at(mx, li, T)
        lse = mx + np.log(np.bincount(li, np.exp(T - mx[li]), nb))
        nll -= float(np.sum(lse))
        pi = np.exp(T - lse[li])
        w = pi[Eb]
        gl0 = np.einsum("nk,nkl->nl", gp, pr["J"])
        grad += F._scatter(gl0 * w[:, None], pp, layout, slice(None))
        if info:
            acc.add(pr, pp.lo, pp.hi, pp.module, pp.ci, nom, pp.lthr0, w)
            if louis:
                C += _score_covariance(pp, layout, gl0, Eb, li, pi)
    H = None
    if info:
        H = acc.dense()
        if louis:
            H -= C
    nll = F.add_prior(prior, x, nll, grad, H)
    return nll, grad, H


def _score_covariance(pp, layout, gl, E, L, pi):
    """Sum over lines of the posterior covariance of the grid entries' scores; ``gl`` [pairs, NL] the pairs' score
    contributions in the local columns, ``E`` their grid entries, ``L`` the entries' lines, ``pi`` their posterior."""
    cols = F.MODULE_MAP[pp.module]                                    # [pairs, NG_LOC]
    ok = cols >= 0
    pr_i, lc = np.nonzero(ok)
    trip_e = np.r_[E[pr_i], E, E]
    trip_c = np.r_[cols[pr_i, lc], F.P + pp.ci, F.P + layout.nc + pp.ci]
    trip_v = np.r_[gl[pr_i, lc], gl[:, F.NL - 2], gl[:, F.NL - 1]]
    trip_l = L[trip_e]
    o = np.argsort(trip_l, kind="stable")
    trip_e, trip_c, trip_v, trip_l = trip_e[o], trip_c[o], trip_v[o], trip_l[o]
    C = np.zeros((layout.n, layout.n))
    _, starts = np.unique(trip_l, return_index=True)
    for b0, b1 in zip(starts, np.r_[starts[1:], len(trip_l)]):
        ue, ie = np.unique(trip_e[b0:b1], return_inverse=True)
        uc, ic = np.unique(trip_c[b0:b1], return_inverse=True)
        S = np.zeros((len(ue), len(uc)))
        np.add.at(S, (ie, ic), trip_v[b0:b1])
        p_ = pi[ue]          # normalised per line; entries without pairs have zero score
        m = p_ @ S
        C[np.ix_(uc, uc)] += (S * p_[:, None]).T @ S - np.outer(m, m)
    return C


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


def fit(make_problem, layout, x0, nom, **kw):
    """``k2_fit.fit_problem_rows`` with the marginal likelihood and the Louis covariance."""
    return F.fit_problem_rows(make_problem, layout, x0, nom, evaluator=evaluate, final_info=final_information, **kw)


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


def closure(lines, geom, cfg, scfg, tables, pmap, nom, mg, *, detector_z0_mm, truth_overrides=None, e_sigma=0.1,
            o_sigma=0.5, seed=0, dtype="float64", chunk_steps=1024, prior=None, forward=None, log=print, **kw):
    """K7 with the offset marginal: offsets drawn per line from the prior, pseudo-data from the forward at the truth,
    the marginal fit from the nominal start. ``forward(ref)`` (tests): a factory of the job forward; default the
    expected forward. Returns dict truth, fit, layout, pulls, offsets."""
    rng = np.random.default_rng(seed)
    p, d, t0 = K.lines_to_mu2e(lines, detector_z0_mm)
    nodes, jobs = plan(p, d, geom, mg, nom.margin_mm)
    pj, dj, tj = _job_points(p, d, t0, nodes, jobs)

    def run(ref):
        fac = forward(ref) if forward is not None else _forward_jobs(geom, cfg, scfg, tables, pmap, nom, ref, dtype,
                                                                     chunk_steps, log)
        return fac(pj, dj, tj, jobs["bar"], jobs["along"])

    r0 = run(F.Reference())
    obs = pseudo_observations(r0, jobs, nodes, geom, nom)
    ch = obs.key % (4 * geom.nbars)
    ch_u, i_u = np.unique(ch, return_index=True)
    names = list(geom.sector_names)
    layout = F.Layout(ch_u, np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[ch_u // 4]], np.int64))
    xt = F.truth_vector(layout, nom, truth_overrides, e_sigma, o_sigma, rng)
    ref_t = F.Reference.of(xt)
    mp_t = assemble(run(ref_t), jobs, nodes, obs, layout, geom, ref_t, mg, len(p), log=log)
    seen, logq, t, dl = sample(mp_t, layout, xt, nom, rng)
    n = len(obs.key)
    obs = obs._replace(seen=np.r_[seen, np.zeros(n - len(seen), bool)],
                       logq=np.r_[logq, np.full(n - len(seen), np.nan)], t=np.r_[t, np.full(n - len(seen), np.nan)])
    cache = {}

    def make(ref):
        key = tuple(np.round(np.r_[ref.theta, ref.log_atten, ref.log_speed], 12))
        if key not in cache:
            cache.clear()
            cache[key] = assemble(r0 if not any(key) else run(ref), jobs, nodes, obs, layout, geom, ref, mg, len(p),
                                  log=log)
        return cache[key]

    res = fit(make, layout, F.start_vector(layout, nom), nom, dtype=dtype, prior=prior, log=log, **kw)
    return dict(truth=xt, fit=res, layout=layout, offsets=dl, **F.pulls(res, xt, layout))


def fit_data(lines, obs, geom, cfg, scfg, tables, pmap, nom, mg, *, detector_z0_mm, theta0=None, prior=None,
             dtype="float64", chunk_steps=1024, log=print, **kw):
    """The marginal fit of observations ``obs`` (:func:`observations`: crossed and neighbour bars) of ``lines``
    from the nominal start (geometry ``theta0``)."""
    p, d, t0 = K.lines_to_mu2e(lines, detector_z0_mm)
    nodes, jobs = plan(p, d, geom, mg, nom.margin_mm)
    pj, dj, tj = _job_points(p, d, t0, nodes, jobs)
    log(f"# marginal plan: {len(nodes.delta)} nodes, {len(jobs['line'])} chord jobs for {len(p)} lines")

    def run(ref):
        return _forward_jobs(geom, cfg, scfg, tables, pmap, nom, ref, dtype, chunk_steps, log)(
            pj, dj, tj, jobs["bar"], jobs["along"])

    ref0 = F.Reference(np.zeros(F.G) if theta0 is None else np.asarray(theta0, float))
    r0 = run(ref0)
    nch = 4 * geom.nbars
    key = jobs["line"][r0["job"]] * nch + r0["channel"]
    ch = np.unique(r0["channel"][np.isin(key, obs.key)])
    names = list(geom.sector_names)
    layout = F.Layout(ch, np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[ch // 4]], np.int64))
    cache = {}

    def make(ref):
        k = tuple(np.round(np.r_[ref.theta, ref.log_atten, ref.log_speed], 12))
        if k not in cache:
            first = not cache
            cache.clear()
            cache[k] = assemble(r0 if first else run(ref), jobs, nodes, obs, layout, geom, ref, mg, len(p), log=log)
        return cache[k]

    res = fit(make, layout, F.start_vector(layout, nom, theta0), nom, dtype=dtype, prior=prior, log=log, **kw)
    res["layout"] = layout
    return res
