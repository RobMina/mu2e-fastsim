"""CRV coincidence finder: a port of Offline CRVReco CrvCoincidenceFinder (Offline v13_52_00, SimJob MDC2025bj).

Per event and sector type (EX, T1, T2, taggers):
  1. hits = reco pulses (secondary pulses dropped if ignoreSecondaryPulses, reflected-pulse candidates if
     ignoreReflectedPulses: the pulses dict's optional "reflected" flags); time += fiber-length correction to the
     sector type's outermost readout end; PE doubled if the other SiPM on the same counter end has a compensate status
  2. filterHits per readout side: keep a hit if (same counter + one adjacent counter, same layer, |dt| <=
     maxTimeDifferenceAdjacentPulses) sum >= PEthreshold
  3. findClusters per side: greedy single-linkage in (|dx| <= maxDistance, |dt| < sector-type maxTimeDifference),
     in list order (order-dependent, as stock)
  4. checkCoincidence per cluster: combinations of 2/3/4 hits in distinct layers within the time window, slopes
     dx/dy within [minSlope, maxSlope] and pairwise within maxSlopeDifference; hits of passing combinations are kept,
     with maxDistance widened to the largest gap to a neighbour in a passing combination. Beyond the stock: a design
     sector with more than N_LAYERS = 4 layers (granular modules, layers split in depth) gets the same rule over its
     own layers, k of N with every slope pair checked (for 2-4 layers exactly the stock checks); the JAX twin is
     4-layer only
  5. findClusters on the coincidence hits of both sides (opposite sides get + 2*halfLength/fiberSpeed)
  6. addOppositeSidePulses: attach filtered first pulses on missing opposite counter ends
  7. clusterProperties: PE sum, PE-weighted position, layers, slope, side PEs/times, hit time and position, and the
     side time ranges shifted to the hit time (startTimeAdjusted / endTimeAdjusted, widened by the half length when
     the hit position is not calculated)
FINDER_V13_41 is the earlier model (Offline v13_41_00, the reference of the Run 1A W5/W6 and MDC2020 deadtime
validations): timeOffset 34.5 ns and no reflected-pulse cut (the adjusted times are computed in both). FINDER_V13_52
keeps secondary pulses (stock ignoreSecondaryPulses false); FINDER_V13_41 and the dataclass default drop them.
This module is the reference implementation in numpy (loops over events and the few hits per sector; the event loop
is the parallel axis of the JAX twin). Output: one row per cluster with the pulse indices it contains.
"""
from dataclasses import dataclass, field
from itertools import chain, combinations, product
import os

import numpy as np
import pandas as pd

N_LAYERS = 4      # the stock module; design sectors may have more (_n_layers)


def _n_layers(cluster):
    """Layer slots of a cluster: the stock 4, or more for a design sector with more layers."""
    return max(N_LAYERS, 1 + max(h["layer"] for h in cluster))


def _need(n, nmin, nmax):
    """Combination size n is checked for a cluster whose hits ask for nmin..nmax layers (stock for n <= 4)."""
    if n == 2:
        return nmin == 2
    if n == 3:
        return nmin <= 3 <= nmax
    if n == 4:
        return nmax == 4
    return nmin <= n <= nmax


@dataclass(frozen=True)
class SectorCuts:
    pe_threshold: float
    max_dt_adjacent: float
    max_dt: float
    min_slope: float
    max_slope: float
    max_slope_diff: float
    coincidence_layers: int
    min_cluster_pes: float
    initial_max_distance: float
    final_max_distance: float


# epilog_extracted_v04 (the data operating point): EX 3 layers / 8 PE / 20 ns, T1/T2 and taggers 4 layers / 8 PE / 10 ns
EXTRACTED_V04 = {
    "EX": SectorCuts(8, 10, 20, -6, 6, 3, 3, 0, 250, 0),
    "T1": SectorCuts(8, 10, 10, -6, 6, 3, 4, 0, 250, 0),
    "T2": SectorCuts(8, 10, 10, -6, 6, 3, 4, 0, 250, 0),
    **{f"M{i}": SectorCuts(8, 10, 10, -6, 6, 3, 4, 0, 250, 0) for i in range(1, 9)},
}


@dataclass(frozen=True)
class FinderConfig:
    fiber_signal_speed: float = 140.0
    max_time_interval: float = 20.0
    time_offset: float = 30.8
    compensate_status_bits: tuple = (0, 1, 2)
    ignore_secondary_pulses: bool = True
    big_cluster_threshold: int = 50000
    cuts: dict = field(default_factory=lambda: dict(EXTRACTED_V04))
    add_opposite_side_pulses: bool = True
    ignore_reflected_pulses: bool = True


# Offline v13_41_00: the reference release of the Run 1A W5/W6 and MDC2020 deadtime validations. Its
# ignore_secondary_pulses stays the dataclass default (true) as before; stock v13_41_00 prolog_v12 sets false, and the
# v13_41_00 run configs (RunConfig.finder) set false.
FINDER_V13_41 = FinderConfig(time_offset=34.5, ignore_reflected_pulses=False)
# Offline v13_52_00 (CRVReco prolog_v12): ignoreSecondaryPulses false, so secondary pulses (sequence index > 0) enter
# the clusters. The dataclass default keeps true: the extracted_v04 chain (a ChainConfig without a finder) and the
# response_v1 preset are unchanged (decision of 2026-12-14).
FINDER_V13_52 = FinderConfig(ignore_secondary_pulses=False)
FINDER_MODELS = {"v13_52_00": FINDER_V13_52, "v13_41_00": FINDER_V13_41}


def reflected_dropped(pulses, cfg):
    """Per pulse: dropped by ignoreReflectedPulses (the pulses dict's optional "reflected" flags)."""
    r = pulses.get("reflected") if hasattr(pulses, "get") else None
    n = len(pulses["idx"])
    if r is None or not getattr(cfg, "ignore_reflected_pulses", False):
        return np.zeros(n, bool)
    return np.asarray(r, bool)


@dataclass
class SectorGeom:
    """Per-bar lookups the finder needs, from crvfastsim.geometry plus the counters-file sector settings."""
    sector: np.ndarray        # [nbars]
    layer: np.ndarray
    counter_in_type: np.ndarray   # precedingCounters + nCountersPerModule*module + counter
    x: np.ndarray             # position along the width direction
    y: np.ndarray             # position along the thickness direction
    pos: np.ndarray           # [nbars, 3] counter centre
    length_dir: np.ndarray    # [nsectors]
    sector_type: np.ndarray   # [nsectors]
    sector_names: list
    pos_side0: np.ndarray     # [nsectors] readout-end positions along the length direction
    pos_side1: np.ndarray
    sipms_side0: np.ndarray   # [nsectors] bool
    sipms_side1: np.ndarray


def sector_geom(geom, config_text_values):
    """Build SectorGeom from a CRVGeometry and the parsed counters file (geometry.parse_simpleconfig output)."""
    c = config_text_values
    names = geom.sector_names
    ns = len(names)
    st = np.array([int(c[f"crs.sectorType{n}"]) for n in names])
    prec = np.array([int(c[f"crs.precedingSectorFor{n}"]) for n in names])
    ncpm = np.array([int(c[f"crs.nCountersPerModule{n}"]) for n in names])
    nmod = np.array([int(c[f"crs.nModules{n}"]) for n in names])
    preceding = np.zeros(ns, np.int64)
    for i in range(ns):
        p = prec[i]
        while p != -1:
            preceding[i] += nmod[p] * ncpm[p]
            p = prec[p]
    dt, dw, dl = geom.local_to_world[:, 0], geom.local_to_world[:, 1], geom.local_to_world[:, 2]
    b = np.arange(geom.nbars)
    x = geom.center[b, dw]
    y = geom.center[b, dt]
    length_dir = np.array([dl[np.flatnonzero(geom.sector == s)[0]] for s in range(ns)])
    first = np.array([np.flatnonzero(geom.sector == s)[0] for s in range(ns)])
    half = geom.halflen[first, length_dir]
    centre_l = geom.center[first, length_dir]
    side0 = np.array([bool(c.get(f"crs.sipmsAtSide0{n}", True)) for n in names])
    side1 = np.array([bool(c.get(f"crs.sipmsAtSide1{n}", True)) for n in names])
    cit = preceding[geom.sector] + ncpm[geom.sector] * geom.module + geom.counter
    return SectorGeom(geom.sector, geom.layer, cit, x, y, geom.center, length_dir, st, list(names),
                      centre_l - half, centre_l + half, side0, side1)


def _type_limits(G, cfg):
    out = {}
    for t in np.unique(G.sector_type):
        secs = np.flatnonzero(G.sector_type == t)
        cuts = [cfg.cuts[G.sector_names[s]] for s in secs if G.sector_names[s] in cfg.cuts]
        if not cuts:
            continue
        p0, p1 = G.pos_side0[secs].min(), G.pos_side1[secs].max()
        out[int(t)] = dict(p0=p0, p1=p1, half=(p1 - p0) / 2, max_dt=max(c.max_dt for c in cuts),
                           side0=bool(G.sipms_side0[secs].any()), side1=bool(G.sipms_side1[secs].any()))
    return out


DENSE_CLUSTER_MAX = 6000   # _find_clusters: hits up to which the adjacency is one dense (boolean) matrix
ADJ_BLOCK = 512            # _find_clusters: rows of the adjacency built at a time


def _find_clusters(hits, max_dt, opposite=False, dt_opp=0.0):
    """Stock findClusters on a list of hit dicts (order matters): the same clusters, members in the same order, as
    the loop reference _find_clusters_ref. The link test (|dx| <= max(maxd) and |dt| < max_dt, + dt_opp across
    sides) is one adjacency matrix; clusters are its connected components, ordered by their first hit, and the member
    order of the reference's repeated passes is replayed per component (_scan_order)."""
    hits = list(hits)
    n = len(hits)
    if n < 3 or n > DENSE_CLUSTER_MAX:
        return _find_clusters_ref(hits, max_dt, opposite, dt_opp)
    x = np.array([h["x"] for h in hits], float)
    t = np.array([h["t"] for h in hits], float)
    md = np.array([h["maxd"] for h in hits], float)
    side = np.array([h["side"] for h in hits]) if opposite else None
    adj = np.empty((n, n), bool)
    for a in range(0, n, ADJ_BLOCK):                # row blocks: float temporaries stay [ADJ_BLOCK, n]
        r = slice(a, min(a + ADJ_BLOCK, n))
        blk = np.abs(x[r, None] - x[None, :]) <= np.maximum(md[r, None], md[None, :])
        dtb = np.abs(t[r, None] - t[None, :])
        if opposite:
            blk &= np.where(side[r, None] != side[None, :], dtb < max_dt + dt_opp, dtb < max_dt)
        else:
            blk &= dtb < max_dt
        adj[r] = blk
    from scipy.sparse.csgraph import connected_components
    _, lab = connected_components(adj, directed=False)
    by = np.argsort(lab, kind="stable")             # hits of each component, in collection order
    cuts = np.flatnonzero(np.diff(lab[by])) + 1
    comps = sorted(np.split(by, cuts), key=lambda g: g[0])   # clusters in the order of their first hit
    clusters = []
    for idx in comps:
        if len(idx) <= 2:                           # one hit, or two linked hits: collection order
            clusters.append([hits[i] for i in idx])
            continue
        clusters.append([hits[i] for i in idx[_scan_order(adj[np.ix_(idx, idx)])]])
    return clusters


def _scan_order(A):
    """Member order of the reference scan on one connected component (adjacency A, hits in collection order): the
    first hit, then per pass the remaining hits that link to an earlier member or, scanning forward, to a hit that
    joined earlier in the same pass, each pass in collection order."""
    m = len(A)
    member = np.zeros(m, bool)
    member[0] = True
    rem = ~member
    order = [np.array([0])]
    pos = np.arange(m)
    while rem.any():
        r = np.flatnonzero(rem)
        joined = np.zeros(m, bool)
        joined[r[A[np.ix_(r, np.flatnonzero(member))].any(1)]] = True
        while True:                                 # forward closure within the pass
            cand = np.flatnonzero(rem & ~joined)
            jj = np.flatnonzero(joined)
            if not len(cand) or not len(jj):
                break
            new = cand[(A[np.ix_(cand, jj)] & (jj[None, :] < pos[cand][:, None])).any(1)]
            if not len(new):
                break
            joined[new] = True
        if not joined.any():                        # cannot happen inside a component
            raise RuntimeError("findClusters replay: a component did not grow")
        order.append(np.flatnonzero(joined))
        member |= joined
        rem &= ~joined
    return np.concatenate(order)


def _find_clusters_ref(hits, max_dt, opposite=False, dt_opp=0.0):
    """Stock findClusters on a list of hit dicts (order matters): the loop reference."""
    hits = list(hits)
    clusters = []
    while hits:
        cluster = []
        last = -1
        while last != len(cluster):
            last = len(cluster)
            i = 0
            while i < len(hits):
                h = hits[i]
                if not cluster:
                    cluster.append(h)
                    hits.pop(i)
                    continue
                joined = False
                for c in cluster:
                    md = max(h["maxd"], c["maxd"])
                    mt = max_dt + (dt_opp if opposite and h["side"] != c["side"] else 0.0)
                    if abs(h["x"] - c["x"]) <= md and abs(h["t"] - c["t"]) < mt:
                        cluster.append(h)
                        hits.pop(i)
                        joined = True
                        break
                if not joined:
                    i += 1
        clusters.append(cluster)
    return clusters


def _check_combination(combo):
    max_dt = max(h["cuts"].max_dt for h in combo)
    ts = [h["t"] for h in combo]
    if max(ts) - min(ts) > max_dt:
        return False
    lo = min(h["cuts"].min_slope for h in combo)
    hi = max(h["cuts"].max_slope for h in combo)
    msd = max(h["cuts"].max_slope_diff for h in combo)
    slopes = []
    for a, b in zip(combo[:-1], combo[1:]):
        s = (b["x"] - a["x"]) / (b["y"] - a["y"])
        if s < lo or s > hi:
            return False
        slopes.append(s)
    n = len(combo)
    if any(abs(a - b) > msd for a, b in combinations(slopes, 2)):   # stock: (0,1), and (0,2), (1,2) for 4 hits
        return False
    srt = sorted(combo, key=lambda h: h["x"])
    for i, h in enumerate(srt):
        if i > 0:
            h["maxd"] = max(h["maxd"], h["x"] - srt[i - 1]["x"])
        if i + 1 < n:
            h["maxd"] = max(h["maxd"], srt[i + 1]["x"] - h["x"])
    return True


def _check_coincidence(cluster, cfg):
    if not cluster:
        return []
    nl = _n_layers(cluster)
    by_layer = [[] for _ in range(nl)]
    for h in cluster:
        hh = dict(h)
        hh["maxd"] = h["cuts"].final_max_distance
        by_layer[h["layer"]].append(hh)
    nmin = min(h["cuts"].coincidence_layers for h in cluster)
    nmax = max(h["cuts"].coincidence_layers for h in cluster)
    if len(cluster) > cfg.big_cluster_threshold and sum(1 for l in by_layer if l) >= nmin:
        return list(cluster)
    keep = {}
    for n in range(2, nl + 1):
        if not _need(n, nmin, nmax):
            continue
        for layers in combinations(range(nl), n):
            for combo in product(*(by_layer[l] for l in layers)):
                if all(h["cuts"].coincidence_layers > n for h in combo):
                    continue
                if _check_combination(list(combo)):
                    for h in combo:
                        keep[h["idx"]] = h
    return [keep[k] for k in sorted(keep)]   # stock: a set ordered by the pulse Ptr (collection index)


def _combos(by_layer, n, T, max_dt, chunk):
    """[m, n] hit-index combinations (one hit per layer, n distinct layers) that can pass the time cut, in blocks of at
    most `chunk` rows. A passing combination spans at most max_dt, so it lies inside one of the windows
    [k max_dt, (k + 2) max_dt); dense layer sets are split into those windows (a combination may come out of two
    windows: callers take maxima, so repeats change nothing). Memory stays bounded whatever the occupancy (the full
    grid of a busy 4-layer group is 1e9 rows)."""
    for layers in combinations(range(len(by_layer)), n):
        sets = [np.array(by_layer[l], np.int64) for l in layers]
        if any(len(q) == 0 for q in sets):
            continue
        if np.prod([len(q) for q in sets], dtype=float) <= chunk or not np.isfinite(max_dt) or max_dt <= 0:
            blocks = [sets]
        else:
            tt = np.concatenate([T[q] for q in sets])
            tt = tt[np.isfinite(tt)]
            if not len(tt):
                continue
            k0, k1 = int(np.floor(tt.min() / max_dt)), int(np.floor(tt.max() / max_dt))
            blocks = []
            for k in range(k0, k1 + 1):
                lo, hi = k * max_dt, (k + 2) * max_dt
                b = [q[(T[q] >= lo) & (T[q] < hi)] for q in sets]
                if all(len(q) for q in b):
                    blocks.append(b)
        for b in blocks:
            shape = tuple(len(q) for q in b)
            total = int(np.prod(shape, dtype=np.int64))
            for a in range(0, total, chunk):
                idx = np.unravel_index(np.arange(a, min(a + chunk, total)), shape)
                yield np.stack([q[i] for q, i in zip(b, idx)], -1)


def _passing(by_layer, n, X, Y, T, c, chunk):
    """[m, n] hit-index combinations (one hit per layer, n distinct layers in layer order) that pass the stock
    checks: time span <= max_dt, each consecutive slope within [min_slope, max_slope], every slope pair within
    max_slope_diff. Built one layer at a time, dropping a partial combination as soon as it fails: every check on a
    prefix is a check on the full combination, so the passing set is the full enumeration's (same arithmetic, same
    NaN handling), at a cost set by the partial combinations that survive and not by the product of the hit counts
    (k of 8 split layers in a busy module). Joins in blocks of at most `chunk` rows."""
    for layers in combinations(range(len(by_layer)), n):
        sets = [np.asarray(by_layer[l], np.int64) for l in layers]
        if any(len(q) == 0 for q in sets):
            continue
        cb = sets[0][:, None]
        S = np.empty((len(cb), 0))
        tmin = T[cb[:, 0]]
        tmax = tmin.copy()
        for p in range(1, n):
            nxt = sets[p]
            step = max(1, chunk // len(nxt))
            parts = []
            for a in range(0, len(cb), step):
                cbb, Sb, tmn, tmx = cb[a:a + step], S[a:a + step], tmin[a:a + step], tmax[a:a + step]
                r = np.repeat(np.arange(len(cbb)), len(nxt))
                h = np.tile(nxt, len(cbb))
                tn = T[h]
                mn, mx = np.minimum(tmn[r], tn), np.maximum(tmx[r], tn)
                ok = ~(mx - mn > c.max_dt)
                prev = cbb[r, -1]
                with np.errstate(divide="ignore", invalid="ignore"):
                    sl = (X[h] - X[prev]) / (Y[h] - Y[prev])
                ok &= ~((sl < c.min_slope) | (sl > c.max_slope))
                for q in range(Sb.shape[1]):
                    ok &= ~(np.abs(sl - Sb[r, q]) > c.max_slope_diff)
                r = r[ok]
                parts.append((np.concatenate([cbb[r], h[ok][:, None]], 1), np.concatenate([Sb[r], sl[ok][:, None]], 1),
                              mn[ok], mx[ok]))
            cb, S, tmin, tmax = (np.concatenate([q[i] for q in parts]) for i in range(4))
            if not len(cb):
                break
        for a in range(0, len(cb), chunk):
            yield cb[a:a + chunk]


def _check_coincidence_vec(cluster, cfg, chunk=2_000_000):
    """_check_coincidence with numpy broadcasting over the layer combinations (uniform cuts in the cluster only)."""
    c = cluster[0]["cuts"]
    if not cluster or any(h["cuts"] != c for h in cluster):
        return _check_coincidence(cluster, cfg)
    if len(cluster) > cfg.big_cluster_threshold and len({h["layer"] for h in cluster}) >= c.coincidence_layers:
        return list(cluster)
    n = c.coincidence_layers
    by_layer = [[i for i, h in enumerate(cluster) if h["layer"] == l] for l in range(_n_layers(cluster))]
    X = np.array([h["x"] for h in cluster]); Y = np.array([h["y"] for h in cluster]); T = np.array([h["t"] for h in cluster])
    wid = np.full(len(cluster), -np.inf)
    for cb in _passing(by_layer, n, X, Y, T, c, chunk):
        x = X[cb]
        o = np.argsort(x, axis=1, kind="stable")
        xs, hs = np.take_along_axis(x, o, 1), np.take_along_axis(cb, o, 1)
        gap = np.diff(xs, axis=1)
        w = np.zeros_like(xs)
        w[:, 1:] = gap
        w[:, :-1] = np.maximum(w[:, :-1], gap)
        np.maximum.at(wid, hs.ravel(), w.ravel())
    out = []
    for i in np.flatnonzero(wid > -np.inf):
        hh = dict(cluster[i])
        hh["maxd"] = max(c.final_max_distance, wid[i])
        out.append(hh)
    return sorted(out, key=lambda h: h["idx"])


def _attach_opposite_side_pulses(clusters, hits, max_dt):
    """Attach filtered hits using only original members, with stock cluster/candidate tie ordering."""
    mode = os.environ.get("CRVFS_CPU_ATTACHMENT", "numpy")
    if mode == "numpy":
        from .coinc_cpu import attach_opposite_side_pulses
        return attach_opposite_side_pulses(clusters, hits, max_dt)
    if mode != "reference":
        raise ValueError("CRVFS_CPU_ATTACHMENT must be reference or numpy")
    if not clusters or not hits:
        return
    columns = ["idx", "bar", "sipm", "side", "t", "seq"]
    members = pd.DataFrame(chain.from_iterable(clusters), columns=columns)
    members["cluster"] = np.repeat(np.arange(len(clusters)), [len(cl) for cl in clusters])
    candidates = pd.DataFrame(hits, columns=columns)
    candidates["candidate"] = np.arange(len(hits))
    candidates = candidates.loc[(candidates.seq == 0) & ~candidates.idx.isin(members.idx)]
    if candidates.empty:
        return
    occupied = members[["cluster", "bar", "side"]].drop_duplicates().assign(occupied=True)
    anchors = members.loc[members.seq == 0, ["cluster", "bar", "side", "t"]].copy()
    anchors["side"] = 1 - anchors.side
    pairs = candidates.merge(anchors, on=["bar", "side"], suffixes=("", "_anchor"), sort=False)
    pairs = pairs.merge(occupied, on=["cluster", "bar", "side"], how="left", sort=False)
    pairs["dt"] = np.abs(pairs.t - pairs.t_anchor)
    pairs = pairs.loc[pairs.occupied.isna() & (pairs.dt < max_dt)]
    # First choose each candidate's nearest cluster; losing candidates are not reassigned.
    nearest = pairs.sort_values(["candidate", "dt", "cluster"], kind="stable").drop_duplicates("candidate")
    # Choose one pulse per SiPM, then append in the stock ordered-map key order.
    chosen = nearest.sort_values(["cluster", "bar", "sipm", "dt", "candidate"], kind="stable")
    chosen = chosen.drop_duplicates(["cluster", "bar", "sipm"])
    for cluster, candidate in chosen[["cluster", "candidate"]].itertuples(index=False, name=None):
        clusters[cluster].append(hits[candidate])


def _pe_filter_vec(H, side, chunk=4_000_000):
    """The hits of one side of H that pass the adjacent-counter PE threshold (vectorised twin of the loop in
    find_event, same result: each sum adds the same PE values in the same collection order)."""
    sel = [h for h in H if h["side"] == side]
    if not sel:
        return []
    lay = np.array([h["layer"] for h in sel])
    cnt = np.array([h["counter"] for h in sel])
    t = np.array([h["t"] for h in sel])
    pe = np.array([h["pe"] for h in sel])
    mdt = np.array([h["cuts"].max_dt_adjacent for h in sel])
    thr = np.array([h["cuts"].pe_threshold for h in sel])
    n = len(sel)
    keep = np.zeros(n, bool)
    step = max(1, chunk // n)
    for a in range(0, n, step):
        b = min(a + step, n)
        near = (lay[None, :] == lay[a:b, None]) & (np.abs(t[None, :] - t[a:b, None]) <= mdt[a:b, None])
        d = cnt[None, :] - cnt[a:b, None]
        # sequential (cumulative) sums in collection order: x + 0.0 is exact, so the last element is the loop's sum
        sums = [np.cumsum(np.where(near & (d == k), pe[None, :], 0.0), axis=1)[:, -1] for k in (0, -1, 1)]
        same, adj1, adj2 = sums
        keep[a:b] = (same + adj1 >= thr[a:b]) | (same + adj2 >= thr[a:b])
    return [h for h, k in zip(sel, keep) if k]


def find_event(pulses, G, status, cfg=FinderConfig(), vectorized=False, types=None):
    """pulses: dict of arrays for ONE event in collection order (idx, bar, sipm, time, pe, seq; optional reflected).
    Returns cluster rows.
    vectorized: numpy-broadcast PE filter and combination check (same result; for the large events the JAX twin hands
    back). types: only these sector types (the finder is independent per sector type); None for all."""
    check = _check_coincidence_vec if vectorized else _check_coincidence
    lim = _type_limits(G, cfg)
    hits = {}
    refl = reflected_dropped(pulses, cfg)
    for i in range(len(pulses["idx"])):
        if cfg.ignore_secondary_pulses and pulses["seq"][i] > 0:
            continue
        if refl[i]:
            continue
        bar = int(pulses["bar"][i])
        s = int(G.sector[bar])
        name = G.sector_names[s]
        if name not in cfg.cuts:
            continue
        t_type = int(G.sector_type[s])
        if types is not None and t_type not in types:
            continue
        sipm = int(pulses["sipm"][i])
        side = sipm % 2
        t = float(pulses["time"][i])
        if side == 0:
            t += (G.pos_side0[s] - lim[t_type]["p0"]) / cfg.fiber_signal_speed
        else:
            t += (lim[t_type]["p1"] - G.pos_side1[s]) / cfg.fiber_signal_speed
        pe = float(pulses["pe"][i])
        other = bar * 4 + sipm + (2 if sipm < 2 else -2)
        if any((int(status[other]) >> b) & 1 for b in cfg.compensate_status_bits):
            pe *= 2.0
        cuts = cfg.cuts[name]
        hits.setdefault(t_type, []).append(dict(idx=int(pulses["idx"][i]), bar=bar, sector=s, layer=int(G.layer[bar]),
                                               counter=int(G.counter_in_type[bar]), side=side, sipm=sipm,
                                               seq=int(pulses["seq"][i]), x=float(G.x[bar]),
                                               y=float(G.y[bar]), t=t, pe=pe, cuts=cuts,
                                               maxd=cuts.initial_max_distance))
    out = []
    for t_type in sorted(hits):
        H = hits[t_type]
        L = lim[t_type]
        coinc = []
        filtered = []
        for side in (0, 1):
            if vectorized:
                filt = _pe_filter_vec(H, side)
                filtered.extend(filt)
                for cl in _find_clusters(filt, L["max_dt"]):
                    coinc += check(cl, cfg)
                continue
            filt = []
            for h in H:
                if h["side"] != side:
                    continue
                same = adj1 = adj2 = 0.0
                for a in H:
                    if a["side"] != side or a["layer"] != h["layer"] or abs(a["t"] - h["t"]) > h["cuts"].max_dt_adjacent:
                        continue
                    d = a["counter"] - h["counter"]
                    same += a["pe"] if d == 0 else 0.0
                    adj1 += a["pe"] if d == -1 else 0.0
                    adj2 += a["pe"] if d == 1 else 0.0
                if same + adj1 >= h["cuts"].pe_threshold or same + adj2 >= h["cuts"].pe_threshold:
                    filt.append(h)
            filtered.extend(filt)
            for cl in _find_clusters(filt, L["max_dt"]):
                coinc += check(cl, cfg)
        both = L["side0"] and L["side1"]
        dt_opp = 2.0 * L["half"] / cfg.fiber_signal_speed
        clusters = _find_clusters(coinc, L["max_dt"], both, dt_opp)
        if both and cfg.add_opposite_side_pulses:
            _attach_opposite_side_pulses(clusters, filtered, L["max_dt"] + dt_opp)
        for cl in clusters:
            row = _properties(t_type, cl, G, L, cfg)
            if row is not None:
                out.append(row)
    return out


def _properties(t_type, cl, G, L, cfg):
    pe = np.array([h["pe"] for h in cl])
    tot = pe.sum()
    if tot < min(h["cuts"].min_cluster_pes for h in cl):
        return None
    x = np.array([h["x"] for h in cl])
    y = np.array([h["y"] for h in cl])
    pos = (np.array([G.pos[h["bar"]] for h in cl]) * pe[:, None]).sum(0) / tot
    slope = (tot * (pe * x * y).sum() - (pe * x).sum() * (pe * y).sum()) / (tot * (pe * y * y).sum() - (pe * y).sum() ** 2)
    t = np.array([h["t"] for h in cl])
    side = np.array([h["side"] for h in cl])
    ok = pe > 0
    nh = [int(((side == s) & ok).sum()) for s in (0, 1)]
    spe = [float(pe[(side == s) & ok].sum()) for s in (0, 1)]
    st = [float((t * pe)[(side == s) & ok].sum() / spe[s]) if spe[s] > 0 else 0.0 for s in (0, 1)]
    tmin = [t[(side == s) & ok].min() if nh[s] else 0.0 for s in (0, 1)]
    tmax = [t[(side == s) & ok].max() if nh[s] else 0.0 for s in (0, 1)]
    ld = int(G.length_dir[cl[0]["sector"]])
    calc = False
    if nh[0] and nh[1]:
        org = 0.5 * (cfg.fiber_signal_speed * (st[0] - st[1]) + (L["p0"] + L["p1"]))
        if L["p0"] < org < L["p1"] and tmax[0] - tmin[0] < cfg.max_time_interval and tmax[1] - tmin[1] < cfg.max_time_interval:
            calc = True
            pos[ld] = org
            avg_t = st[0] - (org - L["p0"]) / cfg.fiber_signal_speed
        else:
            org = pos[ld]
            avg_t = 0.5 * ((st[0] - (org - L["p0"]) / cfg.fiber_signal_speed) +
                           (st[1] - (L["p1"] - org) / cfg.fiber_signal_speed))
    else:
        org = pos[ld]
        avg_t = (st[0] - (org - L["p0"]) / cfg.fiber_signal_speed) if nh[0] else \
            (st[1] - (L["p1"] - org) / cfg.fiber_signal_speed)
    avg_t = avg_t - cfg.time_offset
    start_adj, end_adj = _adjusted_times(avg_t, nh, st, tmin, tmax, calc, L["half"], cfg)
    return dict(sectortype=t_type, start=float(t.min()), end=float(t.max()), pe=float(tot), slope=float(slope),
                layers=sorted({h["layer"] for h in cl}), pulses=[h["idx"] for h in cl], poscalc=calc,
                avgtime=float(avg_t), pos=pos, sidepe=spe, sidetime=st, sidehits=nh, start_adj=float(start_adj),
                end_adj=float(end_adj))


def _adjusted_times(avg_t, nh, st, tmin, tmax, calc, half, cfg):
    """clusterProperties' startTimeAdjusted / endTimeAdjusted (Offline v13_52_00): each side's pulse time range
    shifted by (side time - hit time) to the hit time; without a calculated hit position widened by half / speed (one
    side) or to [min of both sides - 2 half / speed, max of both sides] - timeOffset (both sides). avg_t includes
    the - timeOffset; half is the sector type's maxHalfLength."""
    s_adj, e_adj = [avg_t, avg_t], [avg_t, avg_t]
    for s in (0, 1):
        if nh[s]:
            dt = st[s] - avg_t
            s_adj[s], e_adj[s] = tmin[s] - dt, tmax[s] - dt
    start, end = min(s_adj), max(e_adj)
    if not calc:
        if nh[0] and nh[1]:
            start = min(tmin[0], tmin[1]) - 2.0 * half / cfg.fiber_signal_speed - cfg.time_offset
            end = max(tmax[0], tmax[1]) - cfg.time_offset
        else:
            start -= half / cfg.fiber_signal_speed
            end += half / cfg.fiber_signal_speed
    return start, end
