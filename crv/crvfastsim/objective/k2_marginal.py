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
accidental probability ``p_accidental``. The fit minimises sum_lines -log L_line plus the priors. Its gradient is the
posterior-weighted gradient of the rows, so nothing is linearised in the offset.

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
The geometry and the response are re-linearised between outer passes, as in ``k2_fit``.

**Information.** Fisher scoring uses the posterior-averaged row information (positive). The covariance at the end is
the Louis information: the averaged information minus, per line, the posterior covariance of the node scores.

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
    p_accidental: float = 1e-4

    def __post_init__(self):
        if not (self.sigma_mm > 0 and self.n_sigma > 0 and self.h_max_mm > 0 and self.strip_points >= 1
                and self.log_cut > 0 and 0 < self.p_accidental < 1):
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
    chord enters). A layer reads a line only if the line at its plane is inside the bars' length within
    ``margin_mm`` (as ``k2_forecast.crossings``) and some bar of the layer is within reach."""
    layers = layer_geometry(geom, sectors)
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    S, W = mg.sigma_mm, mg.n_sigma * mg.sigma_mm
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
            along_ok |= (np.abs(l0 - L["cl"][k]) + dh * np.abs(u[:, la]) < L["hl"][k] - margin_mm) & \
                        (np.abs(w0 - L["cw"][k]) < L["hw"][k] + W + r)
        ok = np.isfinite(lam) & (np.abs(u[:, ta]) > 1e-9) & along_ok
        for i in np.flatnonzero(ok):
            reach = (L["cw"] - L["hw"] < w0[i] + W + r[i]) & (L["cw"] + L["hw"] > w0[i] - W - r[i])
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
                hit = (pos[:, None] + r > lo[None, :]) & (pos[:, None] - r < hi[None, :])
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
        best = {}
        for k in np.argsort(np.abs(nd.delta)):
            best.setdefault((nd.line[k], nd.axis[k]), k)
        keep = np.isin(self.node, np.fromiter(best.values(), np.int64))
        return self.rows._replace(**{f: getattr(self.rows, f)[keep] for f in F.Problem._fields if f != "ref"})

    @property
    def ci(self):
        return self.rows.ci

    @property
    def sector(self):
        return self.rows.sector


def build(lines, obs, layout, geom, cfg, scfg, tables, pmap, nom, ref, mg, *, detector_z0_mm, dtype="float64",
          chunk_steps=1024, sectors=K.TOP_SECTORS, log=print, forward=None):
    """:class:`MarginalProblem` at reference ``ref``. ``obs`` (:func:`observations`) holds every observed row of the
    lines (crossed and neighbour bars). ``forward`` (tests): a callable (p, d, t0, bar, along) -> the dict of
    ``k2_fit.Forward.jobs``; default the expected forward at ``ref``."""
    p, d, t0 = K.lines_to_mu2e(lines, detector_z0_mm)
    nodes, jobs = plan(p, d, geom, mg, nom.margin_mm, sectors)
    shift = np.zeros((len(jobs["line"]), 3))
    shift[np.arange(len(jobs["line"])), np.array(AXES)[jobs["axis"]]] = nodes.delta[jobs["node"]]
    pj, dj, tj = p[jobs["line"]] + shift, d[jobs["line"]], t0[jobs["line"]]
    if forward is None:
        fw = F.Forward(geom, cfg, scfg, tables, pmap, nom, ref, dtype=dtype)
        r = fw.jobs(pj, dj, tj, jobs["bar"], along=jobs["along"], chunk_steps=chunk_steps, log=log)
    else:
        r = forward(pj, dj, tj, jobs["bar"], jobs["along"])
    return assemble(r, jobs, nodes, obs, layout, geom, ref, mg, len(p), log=log)


def assemble(r, jobs, nodes, obs, layout, geom, ref, mg, n_lines, log=print):
    """Match the forward's job rows ``r`` to the observations and build the :class:`MarginalProblem`."""
    nch = 4 * geom.nbars
    line = jobs["line"][r["job"]]
    key = line * nch + r["channel"]
    o = np.argsort(obs.key)
    pos = np.clip(np.searchsorted(obs.key[o], key), 0, max(len(o) - 1, 0))
    hit = (obs.key[o][pos] == key) if len(o) else np.zeros(len(key), bool)
    oi = o[pos][hit]
    log(f"# marginal: {int(hit.sum())} node rows observed of {len(key)}; {len(nodes.delta)} nodes")
    ch = r["channel"][hit]
    ci = np.searchsorted(layout.channels, ch)
    if np.any(ci >= layout.nc) or np.any(layout.channels[np.minimum(ci, layout.nc - 1)] != ch):
        raise ValueError("a node row of a channel outside the layout")
    names = list(geom.sector_names)
    sector = np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[ch // 4]], np.int64)
    module = K.body_of_bar(geom)[ch // 4]
    rows = F.Problem(ci, sector, module, r["q"][hit], r["t"][hit], r["Dq"][hit], r["Dt"][hit], r["refl"][hit],
                     obs.seen[oi], obs.logq[oi], obs.t[oi], obs.lo[oi], obs.hi[oi], obs.lthr0[oi], ref)
    obs_line = obs.key // nch
    n_seen = np.bincount(obs_line[obs.seen], minlength=n_lines).astype(float)
    return MarginalProblem(rows, line[hit], jobs["node"][r["job"]][hit], oi, r["dqb"][hit], r["dtb"][hit], nodes,
                           n_lines, n_seen, mg, ref)


def observations(rows, n_channels, use=None):
    """Every eligible observed row of the lines (crossed bars and neighbours), as ``k2_fit.Observations``."""
    rows = dict(rows)
    rows["dbar"] = np.zeros(len(np.asarray(rows["line"])), np.int64)        # all bars, not only the crossed one
    return F.observations(rows, n_channels, use)


# ---------------------------------------------------------------------------------------------------------------------
# Likelihood

def _grid(mp, keep):
    """The pruned 2D grid: per entry its line, x node, z node (-1: the line reads no layer on that axis) and log
    weight; ``keep`` [n_nodes] the 1D nodes that survive pruning."""
    nd = mp.nodes
    kept = np.flatnonzero(keep)
    by = {}
    for k in kept:
        by.setdefault((int(nd.line[k]), int(nd.axis[k])), []).append(k)
    has_axis = {}
    for k in range(len(nd.line)):
        has_axis[(int(nd.line[k]), int(nd.axis[k]))] = True
    L, X, Z = [], [], []
    for line in np.unique(nd.line):
        xs = by.get((line, 0), [-1] if (line, 0) not in has_axis else [])
        zs = by.get((line, 1), [-1] if (line, 1) not in has_axis else [])
        for a in xs:
            for b in zs:
                L.append(line)
                X.append(a)
                Z.append(b)
    L, X, Z = np.array(L, np.int64), np.array(X, np.int64), np.array(Z, np.int64)
    lw = np.where(X >= 0, nd.logw[np.maximum(X, 0)], 0.0) + np.where(Z >= 0, nd.logw[np.maximum(Z, 0)], 0.0)
    return L, X, Z, lw


def _pairs(mp, L, X, Z):
    """(row, grid entry) pairs: every row at a node that a grid entry uses, with the other axis' offset."""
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
    return np.concatenate(R), np.concatenate(E), np.concatenate(DB)


def _pair_problem(mp, R, DB):
    r = mp.rows
    sub = r._replace(**{f: getattr(r, f)[R] for f in F.Problem._fields if f != "ref"})
    return sub._replace(q=sub.q + mp.dqb[R] * DB, t=sub.t + mp.dtb[R] * DB)


def evaluate(mp, layout, x, nom, *, dtype="float64", prior=None, info=False, louis=False):
    """(NLL, gradient, information or None) of the marginal at ``x``. The information is the posterior-averaged row
    information; with ``louis`` the per-line posterior covariance of the node scores is subtracted (the covariance of
    the fit)."""
    mg = mp.mg
    log_acc = -np.log(mg.p_accidental)
    base_r = np.where(mp.rows.seen, log_acc, 0.0)
    nd = mp.nodes
    # 1D pass (other offset 0): prune
    pr0 = F.predictors(mp.rows, layout, x)
    v0, _ = F.row_nll(mp.rows, pr0, nom, dtype)
    if not np.all(np.isfinite(v0)):
        return np.inf, None, None
    S1 = nd.logw - np.bincount(mp.node, v0 - base_r, len(nd.line))
    key = nd.line * 2 + nd.axis
    best = np.full(2 * mp.n_lines, -np.inf)
    np.maximum.at(best, key, S1)
    keep = S1 >= best[key] - mg.log_cut
    L, X, Z, lw = _grid(mp, keep)
    R, E, DB = _pairs(mp, L, X, Z)
    pp = _pair_problem(mp, R, DB)
    pr = F.predictors(pp, layout, x, jacobian=True)
    v, gp = F.row_nll(pp, pr, nom, dtype)
    if not np.all(np.isfinite(v)):
        return np.inf, None, None
    T = lw - np.bincount(E, v - base_r[R], len(L))
    mx = np.full(mp.n_lines, -np.inf)
    np.maximum.at(mx, L, T)
    lines_with = np.unique(L)
    se = np.bincount(L, np.exp(T - mx[L]), mp.n_lines)
    lse = np.where(se > 0, mx + np.log(np.where(se > 0, se, 1.0)), 0.0)
    nll = float(np.sum(mp.n_seen * log_acc) - np.sum(lse[lines_with]))
    pi = np.exp(T - lse[L])
    w = pi[E]
    gl0 = np.einsum("nk,nkl->nl", gp, pr["J"])
    grad = F._scatter(gl0 * w[:, None], pp, layout, slice(None))
    H = None
    if info:
        acc = F.InfoAccumulator(layout)
        acc.add(pr, pp.lo, pp.hi, pp.module, pp.ci, nom, w)
        H = acc.dense()
        if louis:
            H -= _score_covariance(pp, layout, gl0, E, L, pi)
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
    """Pseudo-observations of every observed row of the lines: per line an offset drawn from the prior; the rows of
    the bars the moved line lights from the fit's row model (``k2_fit.sample``) at the nearest node of each axis,
    with the other offset at first order; every other row silent (accidentals left out). Returns (seen, logq, t) per
    line observation (the order of the observation arrays the problem was built from) and the drawn offsets."""
    nd = mp.nodes
    n_obs = int(mp.obs.max()) + 1 if len(mp.obs) else 0
    dl = rng.normal(0, mp.mg.sigma_mm, (mp.n_lines, 2))
    pick = np.zeros(len(nd.line), bool)
    for ax in (0, 1):
        sel = np.flatnonzero(nd.axis == ax)
        if not len(sel):
            continue
        dist = np.abs(nd.delta[sel] - dl[nd.line[sel], ax])
        best = {}
        for k, dd in sorted(zip(sel, dist), key=lambda a: a[1]):
            best.setdefault(int(nd.line[k]), k)
        pick[list(best.values())] = True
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
    shift = np.zeros((len(jobs["line"]), 3))
    shift[np.arange(len(jobs["line"])), np.array(AXES)[jobs["axis"]]] = nodes.delta[jobs["node"]]
    pj, dj, tj = p[jobs["line"]] + shift, d[jobs["line"]], t0[jobs["line"]]

    def run(ref):
        if forward is not None:
            return forward(ref)(pj, dj, tj, jobs["bar"], jobs["along"])
        fw = F.Forward(geom, cfg, scfg, tables, pmap, nom, ref, dtype=dtype)
        return fw.jobs(pj, dj, tj, jobs["bar"], along=jobs["along"], chunk_steps=chunk_steps, log=log)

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
    shift = np.zeros((len(jobs["line"]), 3))
    shift[np.arange(len(jobs["line"])), np.array(AXES)[jobs["axis"]]] = nodes.delta[jobs["node"]]
    pj, dj, tj = p[jobs["line"]] + shift, d[jobs["line"]], t0[jobs["line"]]
    log(f"# marginal plan: {len(nodes.delta)} nodes, {len(jobs['line'])} chord jobs for {len(p)} lines")

    def run(ref):
        fw = F.Forward(geom, cfg, scfg, tables, pmap, nom, ref, dtype=dtype)
        return fw.jobs(pj, dj, tj, jobs["bar"], along=jobs["along"], chunk_steps=chunk_steps, log=log)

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
