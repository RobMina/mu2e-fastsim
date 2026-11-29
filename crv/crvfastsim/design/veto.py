"""Muon crossings of a designed CRV and the per-muon probability that no sector makes a coincidence.

Crossings: per sector, the muon lines are rotated into the sector-local frame, where every bar is an axis-aligned box,
and crossed with the core slab method (tracks first culled by the sector's bounding box). Triangular prisms
(module.py, profile "triangle") are crossed through their bounding box, then the chord is clipped by the two slanted
faces (clip_prisms); chords that miss the prism are dropped.

Veto probability, response fluctuations averaged analytically: per (muon, sector, layer, read-out end) the expected
PE of the crossed counters are summed (the finder's same-plus-adjacent-counter PE sum); the layer is hit if either
end has at least the sector's PE threshold (Poisson); the sector has a coincidence if at least k of its N layers are
hit (Poisson-binomial), k = Design.coincidence_layers, or N - Design.spare_layers, or by default N - (4 - stock
required layers), at least 1.
P_miss = prod over sectors (1 - P_coinc); a muon that crosses no counter has P_miss = 1. Optional coincidence groups
(p_miss `group`): sectors of one group are searched together, as CrvCoincidenceFinder searches all sectors of one
sector type (crs.sectorType) with counters numbered across them (crs.precedingSectorFor): a layer of the group is hit
if its summed crossed PE reaches the threshold, whichever member sector the counters belong to. Each hit keeps its own
sector's cuts, combined as the finder combines the hits of one coincidence: the layer threshold is the lowest
threshold of the member sectors crossed in that layer (filterHits: a hit passes with its own PEthreshold), k the
lowest of the crossed members (checkHitCombinations: an n-layer combination counts unless every hit needs more than n),
the slope window and slope difference the loosest (checkCombination) and the minimum cluster PE the lowest
(clusterProperties). Groups whose members share all cuts reduce to one sector's cuts. Triangular counters use the
same layer sum: the about two prisms a track crosses in one layer are neighbouring counters, which the finder's
same-plus-adjacent-counter sum adds; no per-counter threshold. With the finder cuts
(default in fom.evaluate) P_coinc also carries the finder's slope test and minimum cluster PE (finder_factor); its
time and distance cuts are not applied (one muon: hits in time, neighbouring counters).
"""
from __future__ import annotations

import numpy as np
from scipy.special import pdtr

from mu2efastsim import crossings as XC
from mu2efastsim import eloss, materials


def sector_crossings(dg, origin, direction, dtype=np.float64, chunk=4096):
    """Rows of crossings: track, bar, local entry [3], local exit [3] (counter-local, mm): (int [m, 2], float [m, 6])."""
    origin = np.asarray(origin, dtype)
    direction = np.asarray(direction, dtype)
    idx, pos = [], []
    for s in range(len(dg.sector_names)):
        bars = np.flatnonzero(dg.sector == s)
        if not len(bars):
            continue
        A = dg.axes[s].astype(dtype)
        o, d = origin @ A.T, direction @ A.T
        c = (dg.center[bars] @ dg.axes[s].T).astype(dtype)
        h = dg.halflen[bars].astype(dtype)
        lo, hi = c - h, c + h
        _, keep = _box_hits(o, d, lo.min(0), hi.max(0))
        tk = np.flatnonzero(keep)
        if not len(tk):
            continue
        x = XC.crossings(o[tk], d[tk], lo, hi, chunk=chunk)
        if not len(x):
            continue
        it = tk[x[:, 0].astype(np.int64)]
        ib = x[:, 1].astype(np.int64)
        p_in = o[it] + d[it] * x[:, 2:3].astype(dtype) - c[ib]
        p_out = o[it] + d[it] * x[:, 3:4].astype(dtype) - c[ib]
        if dg.orient is not None:
            p_in, p_out, ok = clip_prisms(p_in, p_out, h[ib], dg.orient[bars[ib]])
            it, ib, p_in, p_out = it[ok], ib[ok], p_in[ok], p_out[ok]
        idx.append(np.stack([it, bars[ib]], 1))
        pos.append(np.concatenate([p_in, p_out], 1))
    if not idx:
        return np.zeros((0, 2), np.int64), np.zeros((0, 6), dtype)
    return np.concatenate(idx), np.concatenate(pos).astype(dtype)


def clip_prisms(a, b, half, orient):
    """Chords a -> b [m, 3] (bar-local, bounding-box centre) clipped to triangular prisms: apex at +n (orient +1) or
    -n (-1), base 2 half[1] at -n / +n, height 2 half[0]; orient 0 rows (rectangles) are kept as they are.
    Returns (a', b', keep): inside the prism |v| <= (w / 2) (t / 2 - orient u) / t."""
    a, b = np.asarray(a), np.asarray(b)
    t, w = 2 * half[:, 0], 2 * half[:, 1]
    o = np.asarray(orient).astype(a.dtype)
    tri = o != 0
    lo, hi = np.zeros(len(a), a.dtype), np.ones(len(a), a.dtype)
    for s in (1.0, -1.0):
        nu, nv, h = o * w / 2, s * t, w * t / 4
        f0 = nu * a[:, 0] + nv * a[:, 1] - h
        f1 = nu * b[:, 0] + nv * b[:, 1] - h
        den = f0 - f1
        tau = f0 / np.where(den != 0, den, 1)
        lo = np.where(tri & (f0 > 0), np.where(f1 > 0, 2.0, np.maximum(lo, tau)), lo)
        hi = np.where(tri & (f0 <= 0) & (f1 > 0), np.minimum(hi, tau), hi)
    keep = hi > lo
    ab = b - a
    return a + lo[:, None] * ab, a + hi[:, None] * ab, keep


def _paths(axes, box_sector, center, halflen, origin, direction, chunk=4096):
    """Rows (track, box, t_in, t_out) of straight lines through boxes given in their sector-local frames."""
    out = []
    for s in np.unique(box_sector):
        boxes = np.flatnonzero(box_sector == s)
        A = axes[s]
        o, d = origin @ A.T, direction @ A.T
        c, h = center[boxes] @ A.T, halflen[boxes]
        lo, hi = c - h, c + h
        _, keep = _box_hits(o, d, lo.min(0), hi.max(0))
        tk = np.flatnonzero(keep)
        if not len(tk):
            continue
        x = XC.crossings(o[tk], d[tk], lo, hi, chunk=chunk)
        if len(x):
            out.append(np.stack([tk[x[:, 0].astype(np.int64)], boxes[x[:, 1].astype(np.int64)], x[:, 2], x[:, 3]], 1))
    return np.concatenate(out) if out else np.zeros((0, 4))


def stack_range(dg, origin, direction, p, idx, pos, t_stop=None):
    """Which bar crossings a muon still reaches through the designed stack, and which muons stop in it.

    Bar and absorber crossings are taken in path order; each costs the mean (Bethe) loss at the muon's entry
    momentum times its path (polystyrene, the design's absorber material); a bar crossing is kept while the loss
    before it is below the kinetic energy. stopped: the loss before t_stop (per muon, e.g. the entry into the CE-like
    region; default the whole line) reaches the kinetic energy. Returns (keep [m], stopped [n]).
    Approximation: no straggling, no loss outside the counters and absorbers (sheets, strongbacks, supports)."""
    origin, direction, p = (np.asarray(a, np.float64) for a in (origin, direction, p))
    n = len(p)
    cw = dg.center[idx[:, 1]] + np.einsum("mi,mij->mj", np.asarray(pos[:, :3], np.float64), dg.axes[dg.sector[idx[:, 1]]])
    t_bar = np.einsum("mi,mi->m", cw - origin[idx[:, 0]], direction[idx[:, 0]])
    path_bar = np.linalg.norm(np.asarray(pos[:, 3:] - pos[:, :3], np.float64), axis=1)
    ab = _paths(dg.axes, dg.abs_sector, dg.abs_center, dg.abs_halflen, origin, direction) if len(dg.abs_sector) \
        else np.zeros((0, 4))
    ta, tb = ab[:, 0].astype(np.int64), ab[:, 3] - ab[:, 2]
    trk = np.r_[idx[:, 0], ta]
    t = np.r_[t_bar, ab[:, 2]]
    is_bar = np.r_[np.ones(len(idx), bool), np.zeros(len(ab), bool)]
    dedx_s = eloss.dedx_restricted(materials.POLYSTYRENE, np.maximum(p, 1.0), np.inf)
    dedx_a = eloss.dedx_restricted(materials.get(dg.absorber_material), np.maximum(p, 1.0), np.inf)
    loss = np.r_[dedx_s[idx[:, 0]] * path_bar, dedx_a[ta] * tb]
    order = np.lexsort((t, trk))
    tr_o, l_o = trk[order], loss[order]
    cum = np.cumsum(l_o)
    start = np.r_[True, tr_o[1:] != tr_o[:-1]] if len(tr_o) else np.zeros(0, bool)
    seg = np.cumsum(start) - 1
    before = (cum - l_o) - (cum - l_o)[np.flatnonzero(start)][seg]     # loss before each element, per track
    ke = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    reached = np.empty(len(order), bool)
    reached[order] = before < ke[tr_o]
    keep = reached[:len(idx)]
    lim = np.full(n, np.inf) if t_stop is None else np.asarray(t_stop, np.float64)
    upto = np.zeros(n)
    w = t < lim[trk]
    np.add.at(upto, trk[w], loss[w])
    return keep, upto >= ke
def _box_hits(o, d, lo, hi):
    inv = 1.0 / np.where(d == 0, 1e-30, d)
    t1, t2 = (lo - o) * inv, (hi - o) * inv
    t_in = np.maximum(np.minimum(t1, t2).max(1), 0)
    t_out = np.maximum(t1, t2).min(1)
    return t_in, t_out > t_in


def required_layers(n_layers, stock_required, k=None, spare=None):
    """k of the k-of-N rule: ``k`` if given (Design.coincidence_layers), else N - ``spare`` (Design.spare_layers),
    else N minus the stock spare layers (stock: 3 of 4 or 4 of 4); at least 1. Raises if k exceeds N."""
    n = np.asarray(n_layers)
    if k is None:
        spare_n = 4 - np.asarray(stock_required) if spare is None else spare
        return np.maximum(1, n - spare_n)
    if np.any(k > n):
        raise ValueError(f"coincidence_layers {k} exceeds the layer count {n_layers}")
    return np.full(n.shape, int(k), np.int64)


def p_coincidence(mu_layer_side, thr, k):
    """mu_layer_side [g, N, 2] expected PE per group (muon, sector), layer and end; thr [g] or [g, N] (per layer) PE;
    k [g] required layers.
    Returns P(at least k layers with an end >= thr) [g] (float64)."""
    mu = np.asarray(mu_layer_side, np.float64)
    thr = np.asarray(thr, np.float64)
    kk = (np.ceil(thr) - 1.0)[:, None, None] if thr.ndim == 1 else (np.ceil(thr) - 1.0)[:, :, None]
    below = np.where(mu > 0, pdtr(kk, mu), 1.0)            # P(N <= thr - 1) per end
    p = 1.0 - below.prod(2)                                 # [g, N]
    g, n = p.shape
    dist = np.zeros((g, n + 1))
    dist[:, 0] = 1.0
    for j in range(n):
        q = p[:, j:j + 1]
        dist[:, 1:] = dist[:, 1:] * (1 - q) + dist[:, :-1] * q
        dist[:, 0] *= (1 - q[:, 0])
    cum = np.cumsum(dist[:, ::-1], axis=1)[:, ::-1]         # cum[:, m] = P(>= m)
    return cum[np.arange(g), np.asarray(k, np.int64)]


def finder_positions(dg, bars):
    """Hit positions of the stock finder for designed bars: (x, y) = the counter centre along the width and the
    thickness direction, in Mu2e coordinates of the sector's stock axes (CrvCoincidenceFinder uses the world
    components); a tilted module uses its own (rotated) width and thickness axes with the same signs."""
    bars = np.asarray(bars, np.int64)
    th = np.radians(dg.design.tilt_deg)
    A = dg.axes[dg.sector[bars]]                              # rows n_t, g_t, l (tilted)
    n0 = np.cos(th) * A[:, 0] - np.sin(th) * A[:, 1]          # untilted stock axes
    g0 = np.sin(th) * A[:, 0] + np.cos(th) * A[:, 1]
    sn = np.sign(n0[np.arange(len(bars)), np.abs(n0).argmax(1)])
    sg = np.sign(g0[np.arange(len(bars)), np.abs(g0).argmax(1)])
    c = dg.center[bars]
    return np.einsum("mi,mi->m", c, sg[:, None] * A[:, 1]), np.einsum("mi,mi->m", c, sn[:, None] * A[:, 0])


def _slope_ok(gid, x, y, lo, hi, msd, ng):
    """Per group (rows sorted by group, then layer; one row per hit layer): consecutive slopes dx/dy all in [lo, hi]
    with spread <= msd (the stock pairwise slope-difference test). Groups with one layer pass. lo/hi/msd per group."""
    ok = np.ones(ng, bool)
    same = gid[1:] == gid[:-1]
    if not same.any():
        return ok
    pg = gid[1:][same]
    sl = (x[1:] - x[:-1])[same] / (y[1:] - y[:-1])[same]
    bad = (sl < lo[pg]) | (sl > hi[pg])
    np.logical_and.at(ok, pg, ~bad)
    smin, smax = np.full(ng, np.inf), np.full(ng, -np.inf)
    np.minimum.at(smin, pg, sl)
    np.maximum.at(smax, pg, sl)
    return ok & ~((smax - smin) > msd)


def finder_factor(grp, layer, bar, pe_sides, dg, groups, k_grp, lo, hi, msd, min_pe, prism_positions="weighted"):
    """Finder cuts the k-of-N rule leaves out, per (track, sector) group of `groups` (sorted keys of grp): the slope
    test on the most-lit crossed counter of each layer (if it fails and more than k layers are crossed, the first or
    the last layer may be dropped, as the finder may choose k of N) times P(cluster PE >= min_pe), Poisson about
    the summed expected PE. lo, hi, msd, min_pe, k_grp per group. Returns the factor per group.
    Triangular prisms (no stock finder exists for them): a track crosses several prisms per layer, so the layer's hit
    position is the PE-weighted mean of their centres (prism_positions "weighted", as prism detectors reconstruct
    it); "most_lit" keeps the stock rule (diagnostic: its position jumps between prisms and fails the slope cut)."""
    gi = np.searchsorted(groups, np.asarray(grp, np.int64))
    pet = np.asarray(pe_sides, np.float64).sum(1)
    order = np.lexsort((-pet, np.asarray(layer), gi))
    g_o, l_o = gi[order], np.asarray(layer)[order]
    first = np.r_[True, (g_o[1:] != g_o[:-1]) | (l_o[1:] != l_o[:-1])]
    rows = order[first]                                         # one crossing per (group, layer), by group, layer
    x, y = finder_positions(dg, np.asarray(bar)[rows])
    if dg.orient is not None and prism_positions == "weighted":
        xa, ya = finder_positions(dg, np.asarray(bar))
        gl = np.unique(np.stack([gi, np.asarray(layer)], 1), axis=0, return_inverse=True)[1].ravel()
        w = np.maximum(pet, 1e-12)
        sw, sx = np.zeros(gl.max() + 1), np.zeros(gl.max() + 1)
        np.add.at(sw, gl, w)
        np.add.at(sx, gl, w * xa)
        x = (sx / sw)[gl[rows]]
        y = ya[rows]
    elif prism_positions not in ("weighted", "most_lit"):
        raise ValueError("prism_positions must be 'weighted' or 'most_lit'")
    g = gi[rows]
    ng = len(groups)
    nl = np.bincount(g, minlength=ng)
    ok = _slope_ok(g, x, y, lo, hi, msd, ng)
    start = np.r_[0, np.cumsum(nl)[:-1]]
    is_first, is_last = np.zeros(len(g), bool), np.zeros(len(g), bool)
    is_first[start[nl > 0]] = True
    is_last[(start + nl - 1)[nl > 0]] = True
    for drop in (is_first, is_last):
        keep = ~drop
        ok |= _slope_ok(g[keep], x[keep], y[keep], lo, hi, msd, ng) & (nl - 1 >= k_grp)
    tot = np.zeros(ng)
    np.add.at(tot, gi, pet)
    m = np.ceil(np.asarray(min_pe, np.float64))
    p_pe = np.where(m > 0, 1.0 - pdtr(np.maximum(m - 1.0, 0.0), tot), 1.0)
    return ok * p_pe


def group_index(names, groups=None):
    """Coincidence group of every sector [nsec] (int, the index of the group's first sector in `names`) from `groups`:
    a mapping (or pairs) sector name -> group label; sectors not listed are their own group. None or empty -> None
    (one group per sector). Raises on a name not in `names`."""
    if not groups:
        return None
    pairs = groups.items() if hasattr(groups, "items") else groups
    names = list(names)
    label = {n: n for n in names}
    for n, g in pairs:
        if n not in label:
            raise ValueError(f"coincidence group for unknown sector {n!r}")
        label[n] = g
    first = {}
    for i, n in enumerate(names):
        first.setdefault(label[n], i)
    return np.array([first[label[n]] for n in names], np.int64)


def p_miss(n_tracks, track, sector, layer, pe_sides, n_layers_sec, thr_sec, k_sec, finder=None, group=None):
    """Per track P(no sector coincidence) [n_tracks] and per (track, sector) P_coinc rows (track, sector, p).
    track, sector, layer [m] per crossing; pe_sides [m, 2]. finder: None (k-of-N and threshold only) or dict(dg,
    bar [m], min_slope, max_slope, max_slope_diff, min_pe [nsec]) to apply the finder's slope and cluster-PE cuts
    (finder_factor). group: None (every sector alone) or [nsec] the coincidence group of each sector
    (group_index); the members' cuts combine per hit as in the module docstring. With groups, P_coinc is per
    (track, group) and the returned rows are per (track, crossed member sector), each with its group's P_coinc."""
    nsec = len(n_layers_sec)
    nmax = int(np.max(n_layers_sec)) if nsec else 1
    out = np.ones(n_tracks)
    if not len(track):
        return out, (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
    sector = np.asarray(sector, np.int64)
    if group is not None:
        group = np.asarray(group, np.int64)
        if group.shape != (nsec,) or np.any(group[group] != group):
            raise ValueError("group must map every sector to a representative sector of its group")
    layer = np.asarray(layer, np.int64)
    gsec = sector if group is None else group[sector]
    grp = np.asarray(track, np.int64) * nsec + gsec
    ug, gi = np.unique(grp, return_inverse=True)
    mu = np.zeros((len(ug), nmax, 2))
    np.add.at(mu, (gi, layer), np.asarray(pe_sides, np.float64))
    gs = ug % nsec
    thr_sec, k_sec = np.asarray(thr_sec, np.float64), np.asarray(k_sec)
    cut = {} if finder is None else {kk: np.asarray(finder[kk], np.float64)
                                     for kk in ("min_slope", "max_slope", "max_slope_diff", "min_pe")}
    if group is None:
        thr_g, k_g = thr_sec[gs], k_sec[gs]
        cut_g = {kk: v[gs] for kk, v in cut.items()}
    else:                                   # per-hit cuts of the crossed members (module docstring)
        thr_g = np.tile(thr_sec[gs][:, None], (1, nmax))          # uncrossed layers: no PE, any threshold
        lay_min = np.full((len(ug), nmax), np.inf)
        np.minimum.at(lay_min, (gi, layer), thr_sec[sector])
        thr_g = np.where(np.isfinite(lay_min), lay_min, thr_g)
        k_g = np.full(len(ug), np.iinfo(np.int64).max)
        np.minimum.at(k_g, gi, k_sec[sector].astype(np.int64))
        cut_g = {}
        for kk, v in cut.items():
            red = np.maximum if kk in ("max_slope", "max_slope_diff") else np.minimum
            o = np.full(len(ug), -np.inf if red is np.maximum else np.inf)
            red.at(o, gi, v[sector])
            cut_g[kk] = o
    pc = p_coincidence(mu, thr_g, k_g)
    if finder is not None:
        pc = pc * finder_factor(grp, layer, finder["bar"], pe_sides, finder["dg"], ug, k_g, cut_g["min_slope"],
                                cut_g["max_slope"], cut_g["max_slope_diff"], cut_g["min_pe"],
                                finder.get("prism_positions", "weighted"))
    gt = ug // nsec
    np.multiply.at(out, gt, 1.0 - pc)
    if group is None:
        return out, (gt, gs, pc)
    mem = np.unique(np.asarray(track, np.int64) * nsec + sector)
    mt, ms = mem // nsec, mem % nsec
    return out, (mt, ms, pc[np.searchsorted(ug, mt * nsec + group[ms])])
