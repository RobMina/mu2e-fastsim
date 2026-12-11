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

import hashlib
from dataclasses import dataclass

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


@dataclass(frozen=True)
class TimeWindowConfig:
    """The coincidence time window of CrvCoincidenceFinder (checkCombination: the hits of one combination, all on one
    read-out side, lie within the sector's maxTimeDifference), applied as a factor on P_coinc (time_window_factor).

    Hits the finder may combine, per layer and side (time_window_factor): a prism chain (weightedLayerPositions) is one
    hit at the PE-weighted mean over its crossed counters; a single counter gives one hit per SiPM pulse, so the
    combination search picks among them. A hit's time is the photon arrival time of its counter end
    (optics.arrival_moments ``stat``), plus
      - a Gaussian jitter (below), and two terms that only Offline's MC has (off by default, OFFLINE_MC sets them to
        compare with Offline references; the data have neither):
      - the FEB sampling phase: CrvWaveformsGenerator draws per event and FEB a digitisation-point shift
        U(0, feb_phase_ns) that the reco (CrvRecoPulsesFinder) does not add back, so every pulse of one FEB is shifted
        by it; FEBs are blocks of channels_per_feb consecutive channels, 4 per counter in Offline's bar order
        (sector, segment, module, layer, counter), as the channel maps of the cross-check references;
      - the DB time offsets, which the reco adds but the generator does not (useTimeOffsetDB false / true): a fixed
        offset per channel, here Gaussian with offset_sd per channel (a chain hit averages sipms_per_end channels);
      - a Gaussian jitter of variance sigma0^2 (sigma0_chain^2 for a chain) + c^2 var / n (var: the photon
        arrival-time variance, n: the hit's expected PE, for a chain at least the PE threshold, for a SiPM pulse its
        share of the end's PE), the pulse fit.
    sigma0 and c are calibrated to Offline's reco pulses of the pilot references, sigma0_chain to the FEB-phase losses
    of the pilot's finder replica on them (the PR describes it)."""
    stat: str = "q10"           # optics.DELAY_STATS location statistic of the pulse time (fits Offline best)
    sigma0: float = 1.0         # ns: jitter of one SiPM pulse at infinite PE (pulse fit); fitted 0.6 (rect)
    sigma0_chain: float = 2.0   # ns: the same for a prism chain's PE-weighted hit time (fitted to the finder
                                # replica's FEB-phase losses on the triangle reference; pair-residual fit 1.2)
    c: float = 0.75             # pulse-time jitter per photon-statistics sigma (sqrt(var / n)); fitted 0.80 / 0.71
    feb_phase_ns: float = 0.0   # Offline MC only: range of the per-FEB, per-event shift (12.5 = CRVDigitizationPeriod)
    channels_per_feb: int = 64
    offset_sd: float = 0.0      # Offline MC only: ns per channel, the DB time offsets (0.95 = CRVCalib timeOffset sd)
    n_samples: int = 64         # time samples per (track, sector or group) that the window may cut
    seed: int = 12345           # common random numbers: the same samples for every design of a run
    screen_sigma: float = 5.0   # a side whose candidate times +- screen_sigma sigma fit in the window always passes
    sipms_per_end: int = 2      # single counters: one finder hit per SiPM pulse (stock: 2 SiPMs per counter end)
    candidate_min_frac: float = 0.5   # single counters: an end gives hits if its PE >= this x the PE threshold
    windows: tuple = ()         # (sector, window ns) overrides of the sector cuts' max_dt; () = the cuts' values
    type_windows: tuple = ()    # (name prefix, window ns): every sector whose stock parent (placed fillers: the
                                # sector they fill) starts with the prefix, e.g. (("R", 15), ("L", 15)); windows wins


OFFLINE_MC = dict(feb_phase_ns=12.5, offset_sd=0.95)   # TimeWindowConfig terms of Offline's MC (pilot references)

_MAX_PATTERN_LAYERS = 10


def _candidates(gi, layer, pe, tt, vv, thr_x, chain, feb, cfg, ng, nmax):
    """The finder's hits per (group, layer, side): candidate times the combination search may pick one of.
    Prism chains (chain True, weightedLayerPositions): one hit per layer, the PE-weighted mean over the chain's counter
    ends. Single counters (stock finder): one hit per SiPM (cfg.sipms_per_end per end) of every crossed counter whose
    end has at least cfg.candidate_min_frac of the PE threshold (the most-lit end always counts), each with its own
    jitter. Returns per side lists of (g, l, T, var, crossing [r] or -1 for a chain, weight rows for the FEB phase)."""
    m = len(gi)
    lx = np.asarray(layer, np.int64)
    rows = []
    jbase = cfg.sigma0 ** 2
    for sd in (0, 1):
        p_s, t_s, v_s = pe[:, sd], tt[:, sd], vv[:, sd]
        out = dict(g=[], l=[], T=[], V=[], x=[], w=[], cid=[])
        ch = np.flatnonzero(chain & (p_s > 0))
        if len(ch):
            key = gi[ch] * nmax + lx[ch]
            uk, inv = np.unique(key, return_inverse=True)
            inv = inv.ravel()
            mu = np.bincount(inv, p_s[ch], len(uk))
            T = np.bincount(inv, p_s[ch] * t_s[ch], len(uk)) / mu
            n_eff = np.maximum(p_s[ch], np.maximum(thr_x[ch], 1.0))
            jv = (cfg.sigma0_chain ** 2 + cfg.c ** 2 * v_s[ch] / n_eff
                  + cfg.offset_sd ** 2 / max(int(cfg.sipms_per_end), 1))
            V = np.bincount(inv, p_s[ch] ** 2 * jv, len(uk)) / mu ** 2
            out["g"].append(uk // nmax); out["l"].append(uk % nmax); out["T"].append(T); out["V"].append(V)
            out["cid"].append(np.arange(len(uk)))
            out["x"].append((ch, inv, p_s[ch] / mu[inv]))                 # chain members and their PE weights
        single = np.flatnonzero(~chain & (p_s > 0))
        if len(single):
            key = gi[single] * nmax + lx[single]
            top = np.zeros(ng * nmax)
            np.maximum.at(top, key, p_s[single])
            keep = (p_s[single] >= cfg.candidate_min_frac * thr_x[single]) | (p_s[single] >= top[key])
            sx = single[keep]
            ns = max(int(cfg.sipms_per_end), 1)
            n1 = np.maximum(p_s[sx] / ns, 1.0)
            jv = jbase + cfg.c ** 2 * v_s[sx] / n1 + cfg.offset_sd ** 2
            for _ in range(ns):
                out["g"].append(gi[sx]); out["l"].append(lx[sx]); out["T"].append(t_s[sx]); out["V"].append(jv)
                out["cid"].append(None)
                out["x"].append((sx, None, None))
        rows.append(out)
    return rows


_GOLD = np.uint64(0x9E3779B97F4A7C15)
_MIX1, _MIX2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def _mix(x):
    """splitmix64 finaliser of uint64 values (wrapping arithmetic)."""
    x = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        x = x + _GOLD
        x = (x ^ (x >> np.uint64(30))) * _MIX1
        x = (x ^ (x >> np.uint64(27))) * _MIX2
    return x ^ (x >> np.uint64(31))


def track_keys(origin, direction, p):
    """uint64 key per track from its own state (origin, direction, p as float64 bits): the same track gets the same key
    in any sample or subset of it (time_window_factor key_g). Exact duplicate rows share a key (and so their samples),
    and a state rounded to float32 elsewhere is another key."""
    cols = [np.asarray(origin, np.float64)[:, j] for j in range(3)] + \
        [np.asarray(direction, np.float64)[:, j] for j in range(3)] + [np.asarray(p, np.float64)]
    h = np.full(len(cols[-1]), np.uint64(0x243F6A8885A308D3))
    for c in cols:
        h = _mix(h ^ np.ascontiguousarray(c).view(np.uint64))
    return h


def name_salts(names):
    """uint64 salt per sector name (p_miss timing "salt"): a coincidence group's samples are keyed by its track and
    the name of its first sector, which does not move when a design adds or renumbers sectors."""
    return np.array([int.from_bytes(hashlib.sha256(str(n).encode()).digest()[:8], "little") for n in names],
                    np.uint64)


def _keyed_uniform(key, stream, shape):
    """Uniforms in (0, 1] [len(key), *shape] (1 only when rounding: about 2^-53): element (i, j0, j1, ..) from key i, the stream and the indices at fixed
    bit strides (20 bits per trailing index, so a group's draws do not depend on how wide the array is)."""
    ctr = np.zeros(shape, np.uint64)
    for ax, n_ in enumerate(shape):
        if n_ >= 1 << 20:
            raise ValueError("keyed random numbers: at most 2^20 per index")
        sh = [1] * len(shape)
        sh[ax] = n_
        ctr = ctr | (np.arange(n_, dtype=np.uint64).reshape(sh) << np.uint64(20 * (len(shape) - 1 - ax)))
    base = _mix(np.asarray(key, np.uint64) ^ _mix(np.uint64(stream)))
    h = _mix(base.reshape((-1,) + (1,) * len(shape)) ^ _mix(ctr))
    return ((h >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53


def _keyed_normal(key, stream, shape):
    """Standard normals [len(key), *shape] (Box-Muller on two keyed uniform streams)."""
    u1 = _keyed_uniform(key, 2 * stream, shape)
    u2 = _keyed_uniform(key, 2 * stream + 1, shape)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


TIME_WINDOW_BACKENDS = ("numpy", "jax", "auto")
_JAX = []


def jax_available():
    """JAX imports (the "auto" backends fall back to numpy when it does not)."""
    if not _JAX:
        try:
            import jax  # noqa: F401
            _JAX.append(True)
        except Exception:
            _JAX.append(False)
    return _JAX[0]


def time_window_factor(gi, layer, pe_sides, t_sides, var_sides, ng, nmax, thr_g, k_g, window_g, cfg, feb=None,
                       chain=None, key_g=None, backend="numpy"):
    """P(k-of-N coincidence with the time window) / P(the same without it), per group [ng] (float64).

    gi, layer [m]: group index and layer of every crossing; pe_sides, t_sides, var_sides [m, 2]: expected PE, arrival
    time (absolute, with the finder's shift to the sector type's outermost end) and its photon-statistics variance per
    counter end; thr_g [ng] or [ng, N], k_g [ng], window_g [ng] ns; feb [m]: each crossing's FEB (None: no FEB
    phase); chain [m] bool: the crossing is a prism of a weightedLayerPositions chain (None: every crossing is).
    Per side, layer j is hit with p_j = P(PE >= thr) (Poisson); a hit layer offers the finder's candidate hits
    (_candidates: one per prism chain, one per SiPM pulse of single counters), each at a time ~ N(T, s^2)
    (TimeWindowConfig) plus its FEB's phase. The side has a coincidence if some candidate's time to that time + window
    holds a candidate of at least k hit layers (checkCombination over the finder's one-hit-per-layer combinations); a
    coincidence on either side counts (the finder searches each side). Hit patterns and jitter are independent per
    side given the track; the FEB phase is common to both ends (one FEB reads both sides), so the union over sides is
    taken per time sample. Hit patterns are summed exactly (2^N), the times sampled (cfg.n_samples, common random
    numbers). A side whose candidate times fit in the window by cfg.screen_sigma sigma always passes, and a group
    whose sides all pass gets exactly 1. The ratio keeps the k-of-N model's own layer rule (either end) in P_coinc.
    key_g [ng] uint64 (track_keys of each group's track): each group's time samples come from its key and cfg.seed
    alone, so a group gets the same samples in any batch and in every design (a subset rescore reproduces the full
    one: common random numbers). p_miss salts key_g per group (name_salts of the group's first sector), so the groups
    of one track draw independent samples; sub-tracks of one line share them. None: one cfg.seed stream over the
    groups in batch order.
    backend "jax": the samples (with keys), the window search and the pattern sum on the device (timewindow_jax; the
    factor equal up to float rounding, and batch-independent with keys); "auto": jax when JAX is installed, else numpy.
    """
    if backend not in TIME_WINDOW_BACKENDS:
        raise ValueError(f"time window backend {backend!r}: expected one of {TIME_WINDOW_BACKENDS}")
    if backend == "auto":
        backend = "jax" if jax_available() else "numpy"
    f = np.ones(ng)
    if not len(gi) or ng == 0:
        return f
    if nmax > _MAX_PATTERN_LAYERS:
        raise ValueError(f"time window: at most {_MAX_PATTERN_LAYERS} layers per group, got {nmax}")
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
    cand = _candidates(gi, lx, pe, tt, vv, thr_x, chain, febx, cfg, ng, nmax)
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
    # up to 6 layers: the patterns that pass for a window holding layer set M, as a 64-bit set, TB[k, M]
    TB = PB = None
    if P <= 64 and len(k) and k.min() >= 1:
        PB = np.arange(P, dtype=np.uint64)
        n_in = pop[B[:, None] & B[None, :]]                                    # [M, pattern]
        TB = np.stack([np.bitwise_or.reduce(np.where(n_in >= kk, np.uint64(1) << PB[None, :], np.uint64(0)), axis=1)
                       for kk in range(int(k.max()) + 1)])                     # [k, M]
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
    if backend == "jax":                      # the device buckets the groups by their own candidate count
        from . import timewindow_jax as TJ
        if key_g is not None:                 # keyed: host chunks only bound the host arrays [c, K, KF]; unkeyed keeps
            chunk = max(1, int(TJ.ELEMENTS // (4 * S_ * Kmax)))   # numpy's chunks (its rng stream is drawn per chunk)
    # FEB slot per (todo position, FEB)
    fx = np.flatnonzero(np.isin(gi, todo))
    fpos = np.searchsorted(todo, gi[fx])
    fkey = fpos * (1 << 32) + febx[fx]
    ufk, finv = np.unique(fkey, return_inverse=True)
    ffirst = np.searchsorted(ufk // (1 << 32), np.arange(len(todo)))
    fslot_of_x = np.full(len(gi), -1, np.int64)
    fslot_of_x[fx] = finv.ravel() - ffirst[fpos]
    KF = int(fslot_of_x[fx].max()) + 1 if len(fx) else 1
    # FEB members of the todo candidates per side, by todo position (stable: the candidates' member order)
    if phase > 0:
        for sd in (0, 1):
            c, sl = C[sd], slots[sd]
            if c is None or sl is None:
                continue
            cpos = np.full(len(c["g"]), -1, np.int64)
            cslot = np.full(len(c["g"]), -1, np.int64)
            cpos[sl["sel"]], cslot[sl["sel"]] = sl["pos"], sl["slot"]
            mm = cpos[c["mc"]] >= 0
            o_ = np.argsort(cpos[c["mc"][mm]], kind="stable")
            sl.update(m_pos=cpos[c["mc"][mm]][o_], m_slot=cslot[c["mc"][mm]][o_],
                      m_f=fslot_of_x[c["mx"][mm]][o_], m_w=c["mw"][mm][o_])
    for a in range(0, len(todo), chunk):
        g = todo[a:a + chunk]
        nc = len(g)
        if key_g is None:
            U = rng.random((nc, S_, KF)) * phase if phase > 0 else np.zeros((nc, S_, KF))
            zall = rng.standard_normal((nc, S_, 2, Kmax))
        else:
            kk = _mix(np.asarray(key_g, np.uint64)[g] ^ _mix(np.uint64(cfg.seed)))
            if backend != "jax":                      # jax: drawn on the device per group (window_q_keyed)
                U = _keyed_uniform(kk, 0, (S_, KF)) * phase if phase > 0 else np.zeros((nc, S_, KF))
                zall = _keyed_normal(kk, 1, (S_, 2, Kmax))
        q_win = np.zeros((nc, S_, 2))
        p_now = np.zeros((nc, 2))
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
            if phase > 0:
                m0, m1 = np.searchsorted(sl["m_pos"], a), np.searchsorted(sl["m_pos"], a + nc)
                mp, ms, mf, mw = sl["m_pos"][m0:m1] - a, sl["m_slot"][m0:m1], sl["m_f"][m0:m1], sl["m_w"][m0:m1]
            if backend == "jax" and key_g is not None:
                A = np.zeros((nc, K, KF))                                                      # [c, K, KF]
                if phase > 0:
                    np.add.at(A, (mp, ms, mf), mw)
                qs = TJ.window_q_keyed(kk, side, T, S, A, phase, lay, valid, W[g], k[g], pb, nmax, S_)
                q_win[:, :, side] = np.where(safe[g, side, None], p_now[:, side, None], qs)
                continue
            ts = T[:, None, :] + S[:, None, :] * zall[:, :, side, :K]                               # [c, S, K]
            if phase > 0:
                # FEB phase of each candidate: the weighted phases of its member crossings' FEBs
                key = mp * K + ms
                if np.all(mw == 1.0) and np.bincount(key, minlength=nc * K).max(initial=0) <= 1:
                    # one member of weight 1 per candidate: its FEB's phase (= the weighted sum below, exactly)
                    fk = np.zeros(nc * K, np.int64)
                    fk[key] = mf
                    hk = np.zeros(nc * K, bool)
                    hk[key] = True
                    sh = np.take_along_axis(U, fk.reshape(nc, 1, K), axis=2)                         # [c, S, K]
                    ts = ts + np.where(hk.reshape(nc, 1, K), sh, 0.0)
                else:                                                                          # prism chains
                    A = np.zeros((nc, K, KF))                                                  # [c, K, KF]
                    np.add.at(A, (mp, ms, mf), mw)
                    ts = ts + np.einsum("csf,ckf->csk", U, A)
            if backend == "jax":
                qs = TJ.window_q(np.where(valid[:, None, :], ts, np.nan), lay, valid, W[g], k[g], pb, nmax)
                q_win[:, :, side] = np.where(safe[g, side, None], p_now[:, side, None], qs)
                continue
            # a sample whose candidates all lie within the window passes as without it (qs = p_now): the earliest
            # candidate of a pattern's layers anchors a combination that holds a candidate of every one of them (a
            # layer with p > 0 always has one). Only the other samples need the combination search.
            # the same holds when the earliest candidate of every layer lies within the window (a window starting
            # at the earliest of them then holds a candidate of every layer), which ignores later duplicates
            Wc = W[g]
            # candidates by (group, layer, rank in the layer): one scatter, one min
            lc = c["l"][ci]
            o_ = np.lexsort((cs, lc, cp))
            key = cp[o_] * nmax + lc[o_]
            rank = np.arange(len(o_)) - np.searchsorted(key, key)
            tl = np.full((nc, nmax, int(rank.max()) + 1 if len(rank) else 1, S_), np.inf)
            tl[cp[o_], lc[o_], rank] = ts.transpose(0, 2, 1)[cp[o_], cs[o_]]
            first = tl.min(2).transpose(0, 2, 1)                                     # [c, S, N]
            has = np.isfinite(first)
            spread = (np.where(has, first, -np.inf).max(2) - first.min(2))           # [c, S]; -inf: no candidate
            qs = np.repeat(p_now[:, side, None], S_, axis=1)
            bc, bs = np.nonzero((spread > Wc[:, None]) | (k[g] < 1)[:, None])
            if len(bc):
                tb = np.where(valid[bc], ts[bc, bs], np.nan)                         # [b, K]
                inw = (tb[:, None, :] >= tb[:, :, None]) & (tb[:, None, :] <= tb[:, :, None] + Wc[bc][:, None, None])
                lbit = (np.int64(1) << lay)[bc]                                      # [b, K]
                mem = np.bitwise_or.reduce(np.where(inw, lbit[:, None, :], 0), axis=2)   # [b, a] layers in window
                if TB is not None:
                    # a pattern passes iff some window holds candidates of >= k of its layers (the earliest such
                    # candidate of a pattern layer then anchors one): OR of the passing-pattern sets of the windows
                    okb = np.bitwise_or.reduce(TB[k[g][bc][:, None], mem], axis=1)            # [b] uint64
                    ok = ((okb[:, None] >> PB[None, :]) & np.uint64(1)).astype(np.float64)  # [b, P]
                else:
                    ok = np.zeros((len(bc), P), bool)
                    kb = k[g][bc][:, None]
                    for w in range(K):
                        cnt = pop[B[None, :] & mem[:, w, None]]
                        ok |= valid[bc, w, None] & bits.T[lay[bc, w]] & (cnt >= kb)  # pattern holds the anchor
                qs[bc, bs] = np.einsum("bp,bp->b", pb[bc], ok.astype(np.float64))
            q_win[:, :, side] = np.where(safe[g, side, None], p_now[:, side, None], qs)
        num = (1.0 - (1.0 - q_win[..., 0]) * (1.0 - q_win[..., 1])).mean(1)
        den = 1.0 - (1.0 - p_now[:, 0]) * (1.0 - p_now[:, 1])
        f[g] = np.where(den > 0, np.minimum(num / np.where(den > 0, den, 1.0), 1.0), 1.0)
    return f


def finder_axes(dg, bars):
    """The finder's (x, y) axes per bar [m, 3] each: the sector's width and thickness unit vectors with the signs of
    its stock axes (finder_positions)."""
    bars = np.asarray(bars, np.int64)
    th = np.radians(dg.design.tilt_deg)
    A = dg.axes[dg.sector[bars]]                              # rows n_t, g_t, l (tilted)
    n0 = np.cos(th) * A[:, 0] - np.sin(th) * A[:, 1]          # untilted stock axes
    g0 = np.sin(th) * A[:, 0] + np.cos(th) * A[:, 1]
    sn = np.sign(n0[np.arange(len(bars)), np.abs(n0).argmax(1)])
    sg = np.sign(g0[np.arange(len(bars)), np.abs(g0).argmax(1)])
    return sg[:, None] * A[:, 1], sn[:, None] * A[:, 0]


def finder_positions(dg, bars):
    """Hit positions of the stock finder for designed bars: (x, y) = the counter centre along the width and the
    thickness direction, in Mu2e coordinates of the sector's stock axes (CrvCoincidenceFinder uses the world
    components); a tilted module uses its own (rotated) width and thickness axes with the same signs."""
    bars = np.asarray(bars, np.int64)
    ax, ay = finder_axes(dg, bars)
    c = dg.center[bars]
    return np.einsum("mi,mi->m", c, ax), np.einsum("mi,mi->m", c, ay)


SLOPE_TESTS = ("stock", "line")   # finder_factor slope_test
LINE_TOL_MM = 1e-6                 # _line_ok: rounding allowance on the counters' half widths (a grazing crossing)


def finder_half_extents(dg, bars):
    """Half extents (hx, hy) [m] of designed bars along the finder's x (width) and y (thickness) axes: the bar box's
    half lengths, which are local (thickness, width, length) along the sector's rows of dg.axes, projected on each
    axis (sum_j h_j |A_j . a|): the half width and half thickness for rectangular counters, tilted or not (the finder
    axes are the tilted width and thickness axes); the bounding box's extent for prisms."""
    bars = np.asarray(bars, np.int64)
    ax, ay = finder_axes(dg, bars)
    h = np.abs(np.asarray(dg.halflen, np.float64)[bars])
    A = np.asarray(dg.axes, np.float64)[dg.sector[bars]]     # [m, 3 local rows, 3 Mu2e]
    return (np.einsum("mj,mj->m", h, np.abs(np.einsum("mji,mi->mj", A, ax))),
            np.einsum("mj,mj->m", h, np.abs(np.einsum("mji,mi->mj", A, ay))))


def _line_ok(gid, x, y, hx, hy, lo, hi, ng):
    """Per group (rows sorted by group, then layer; one row per hit layer): True if one straight line x = a + b y
    crosses every hit counter (the box x +- hx, y +- hy around each hit position) with its slope b in [lo, hi].
    The slope test of a finder that reads the counters' positions and sizes, so a straight muon passes whatever the
    layers' relative positions; it replaces the stock consecutive-slope window and spread tests (_combination_ok), whose
    quantisation (a hit counter's centre is up to half a width from the track) depends on the layer pattern.
    A line crosses counter i iff |x_i - a - b y_i| <= hx_i + |b| hy_i; one a serves every counter iff every pair
    (i, j) satisfies |dx - b dy| <= (hx_i + hx_j) + |b| (hy_i + hy_j) (dx, dy = j minus i), linear in b on each
    side of zero, so the slopes allowed are at most two intervals (b >= 0, b <= 0), intersected with [lo, hi].
    Counters of different layers must not overlap in y (|dy| > hy_i + hy_j); thicker overlaps are clipped to 0.9 |dy|.
    Groups with one layer pass. lo/hi per group."""
    gid = np.asarray(gid, np.int64)
    ok = np.ones(ng, bool)
    if len(gid) < 2:
        return ok
    n_g = np.bincount(gid, minlength=ng)
    start = np.r_[0, np.cumsum(n_g)[:-1]]
    pos = np.arange(len(gid)) - start[gid]
    ii, jj = [], []
    for d in range(1, int(n_g.max())):                         # every pair (i, i + d) inside a group
        i = np.flatnonzero(pos + d < n_g[gid])
        ii.append(i)
        jj.append(i + d)
    if not ii:
        return ok
    i, j = np.concatenate(ii), np.concatenate(jj)
    pg = gid[i]
    dx, dy = x[j] - x[i], y[j] - y[i]
    sgn = np.where(dy < 0, -1.0, 1.0)                           # orient each pair so that dy > 0
    dx, dy = dx * sgn, dy * sgn
    H = hx[i] + hx[j] + LINE_TOL_MM
    T = np.minimum(hy[i] + hy[j], 0.9 * dy)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo_p, hi_p = (dx - H) / (dy + T), (dx + H) / (dy - T)  # b >= 0
        lo_n, hi_n = (dx - H) / (dy - T), (dx + H) / (dy + T)  # b <= 0
    bad = ~(dy > 0)                                             # two hits in one plane: no slope constraint
    lo_p, lo_n = np.where(bad, -np.inf, lo_p), np.where(bad, -np.inf, lo_n)
    hi_p, hi_n = np.where(bad, np.inf, hi_p), np.where(bad, np.inf, hi_n)
    Lp, Up = np.maximum(np.full(ng, 0.0), lo), np.full(ng, np.inf)
    Ln, Un = np.full(ng, -np.inf), np.minimum(np.full(ng, 0.0), hi)
    np.maximum.at(Lp, pg, lo_p)
    np.minimum.at(Up, pg, hi_p)
    np.maximum.at(Ln, pg, lo_n)
    np.minimum.at(Un, pg, hi_n)
    Up, Ln = np.minimum(Up, hi), np.maximum(Ln, lo)
    has = n_g > 1
    ok[has] = ((Lp <= Up) | (Ln <= Un))[has]
    return ok


def _slope_ok(gid, x, y, lo, hi, msd, ng):
    """Per group (rows sorted by group, then layer; one row per hit layer): consecutive slopes dx/dy all in [lo, hi]
    with spread <= msd (the stock pairwise slope-difference test). Groups with one layer pass. lo/hi/msd per group.
    rect_finder "most_lit" (finder_factor)."""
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


FINDER_MAX_HITS = 8        # _combination_ok: candidate hits kept per (group, layer, side), the most-lit first
_COMBO_CHUNK = 1 << 22     # _combination_ok: combinations per chunk of groups; a k-layer search keeps at most
                           # _COMBO_CHUNK ** (1 / k) hits per layer (8 hits up to k = 7)


def _combination_ok(gid, layer, x, y, lo, hi, msd, m, ng, nmax):
    """Offline's CrvCoincidenceFinder::checkCombination over every combination, per group [ng] bool.

    gid, layer, x, y [r]: the candidate hits of one read-out side (any number per (group, layer); the first
    FINDER_MAX_HITS of each in row order are used, so pass them most-lit first). m [ng]: the combination size (k layers;
    checkCoincidence tries every k-of-4 layer subset and one hit per layer in it; a larger passing set implies a
    passing k-subset, since a slope across skipped layers is a weighted mean of the consecutive slopes it spans).
    A combination passes if its consecutive slopes dx/dy (layers in increasing order) are in [lo, hi] and their
    spread is <= msd (lo, hi, msd per group). Groups with hits in fewer than m layers fail; with m <= 1 a group
    passes if it has a hit."""
    gid = np.asarray(gid, np.int64)
    layer = np.asarray(layer, np.int64)
    ok = np.zeros(ng, bool)
    if not len(gid):
        return ok
    key = gid * nmax + layer
    order = np.argsort(key, kind="stable")
    k_o = key[order]
    start = np.r_[True, k_o[1:] != k_o[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(k_o)), 0))
    slot = np.arange(len(k_o)) - first
    keep = slot < FINDER_MAX_HITS
    order, slot = order[keep], slot[keep]
    has = np.zeros((ng, nmax), bool)
    has[gid[order], layer[order]] = True
    ncl = has.sum(1)
    m = np.broadcast_to(np.asarray(m, np.int64), (ng,))
    ok[(ncl >= 1) & (m <= 1)] = True
    todo = np.flatnonzero((m >= 2) & (ncl >= m))
    if not len(todo):
        return ok
    pos = np.full(ng, -1)                  # the groups to search, compacted
    pos[todo] = np.arange(len(todo))
    r = pos[gid[order]] >= 0
    order, slot = order[r], slot[r]
    C = int(slot.max()) + 1
    t = pos[gid[order]]
    X = np.full((len(todo), nmax, C), np.nan)
    Y = np.full((len(todo), nmax, C), np.nan)
    X[t, layer[order], slot] = np.asarray(x, np.float64)[order]
    Y[t, layer[order], slot] = np.asarray(y, np.float64)[order]
    lo, hi, msd = (np.broadcast_to(np.asarray(v, np.float64), (ng,))[todo] for v in (lo, hi, msd))
    has, m_t, ok_t = has[todo], m[todo], np.zeros(len(todo), bool)
    more = np.isfinite(X[:, :, 1:]).any((1, 2))
    for cu in sorted({1, C}):              # the most-lit hits first (cheap), every hit only where they fail
        for mm in np.unique(m_t):
            gm = np.flatnonzero((m_t == mm) & ~ok_t & (more if cu > 1 else True))
            _combination_search(ok_t, gm, has, X[:, :, :cu], Y[:, :, :cu], lo, hi, msd, int(mm), nmax)
    ok[todo] = ok_t
    return ok


def _combination_search(ok, gm, has, X, Y, lo, hi, msd, mm, nmax):
    """_combination_ok's search for groups gm (all with combination size mm): sets ok[g] where some mm-layer subset
    and one hit per layer pass (ok, has [n, nmax], X, Y [n, nmax, C] (NaN = no hit), lo, hi, msd [n])."""
    from itertools import combinations
    C = min(X.shape[2], max(1, int(_COMBO_CHUNK ** (1.0 / mm))))   # combinations per group <= _COMBO_CHUNK: beyond
    X, Y = X[:, :, :C], Y[:, :, :C]                                 # it only the most-lit hits of each layer
    step = max(1, _COMBO_CHUNK // C ** mm)
    for subset in combinations(range(nmax), mm):
        sub = gm[has[gm][:, list(subset)].all(1) & ~ok[gm]]
        for c0 in range(0, len(sub), step):
            g = sub[c0:c0 + step]
            lo_, hi_ = lo[g], hi[g]
            good = smin = smax = None
            for d in range(mm - 1):
                la, lb = subset[d], subset[d + 1]
                with np.errstate(invalid="ignore", divide="ignore"):
                    s = (X[g, lb][:, None, :] - X[g, la][:, :, None]) / (Y[g, lb][:, None, :] - Y[g, la][:, :, None])
                w = (s >= lo_[:, None, None]) & (s <= hi_[:, None, None])            # NaN (no hit) fails
                shape = (len(g),) + (1,) * d + (C, C)
                s, w = s.reshape(shape), w.reshape(shape)
                if good is None:
                    good, smin, smax = w, s, s
                else:
                    good = good[..., None] & w
                    smin = np.minimum(smin[..., None], s)
                    smax = np.maximum(smax[..., None], s)
            good = good & ((smax - smin) <= msd[g].reshape((-1,) + (1,) * (good.ndim - 1)))
            ok[g] |= good.reshape(len(g), -1).any(1)


RECT_FINDER = ("any", "most_lit")    # finder_factor rect_finder: Offline's search (_combination_ok), or the most-lit
                                     # counter of each layer (_slope_ok)
ANY_MAX_COMBINATIONS = 20000     # _any_combination: combinations tried before it gives up (returns None)


def _any_combination(xs, ys, k, lo, hi, msd):
    """Offline's CrvCoincidenceFinder search for one group, one hit at a time (a scalar reference for tests;
    finder_factor uses the vectorised _combination_ok): some subset of >= k layers and one candidate hit per layer
    whose consecutive slopes are in [lo, hi] with spread <= msd. xs, ys: per layer (in layer order) the candidates.
    None if more than ANY_MAX_COMBINATIONS combinations would be needed."""
    import itertools
    n = len(xs)
    tried = 0
    for size in range(n, max(int(k), 1) - 1, -1):
        for sub in itertools.combinations(range(n), size):
            for pick in itertools.product(*(range(len(xs[i])) for i in sub)):
                tried += 1
                if tried > ANY_MAX_COMBINATIONS:
                    return None
                px = [xs[i][j] for i, j in zip(sub, pick)]
                py = [ys[i][j] for i, j in zip(sub, pick)]
                sl = [(px[a + 1] - px[a]) / (py[a + 1] - py[a]) for a in range(size - 1)]
                if all(lo <= v <= hi for v in sl) and (not sl or max(sl) - min(sl) <= msd):
                    return True
    return False


def finder_factor(grp, layer, bar, pe_sides, dg, groups, k_grp, lo, hi, msd, min_pe, prism_positions="weighted",
                  x_corr=None, slope_test="stock", thr=None, candidate_min_frac=None, rect_finder="any"):
    """Finder cuts the k-of-N rule leaves out, per (track, sector) group of `groups` (sorted keys of grp): the slope
    test times P(cluster PE >= min_pe), Poisson about the summed expected PE. lo, hi, msd, min_pe, k_grp per group.
    Returns the factor per group.
    slope_test "stock": Offline's CrvCoincidenceFinder (filterHits per read-out side, checkCoincidence,
    checkCombination): per side, the finder's hits are the crossed counters whose end has at least candidate_min_frac
    x the layer's PE threshold thr (the most-lit end of the layer always counts; the time-window model's
    candidates, TimeWindowConfig.candidate_min_frac, default when None), at their counter centres; the group passes if
    on either side some k-layer subset (any layers, not only dropping the first or the last; all its layers with light
    if fewer than k) with one hit per layer has consecutive slopes dx/dy in [lo, hi] and spread <= msd
    (_combination_ok); a side with hits in fewer layers fails. thr: None (every crossed counter
    with light at that end is a hit), [ng] or [ng, N] per group (and layer).
    slope_test "line": one straight line through the most-lit crossed counter of each layer (if it fails and more
    than k layers are crossed, the first or the last layer may be dropped), its slope in [lo, hi] (_line_ok: the slope
    cut of a finder that uses the counters' positions and sizes, for designs whose layers do not step uniformly; msd,
    thr and x_corr are not used).
    Triangular prisms (no stock finder exists for them): a track crosses several prisms per layer, so the layer's hit
    position is the PE-weighted mean of their centres, one hit per layer (prism_positions "weighted", as prism
    detectors reconstruct it); "most_lit" uses the most-lit prism of each layer as its one hit (diagnostic: its
    position jumps between prisms and fails the slope cut). In a mixed geometry (swap.py) the rectangles keep their
    own rule, and a group with a prism crossing takes the prisms' one hit per layer.
    rect_finder (slope_test "stock"): "any" (default) is Offline's search above; "most_lit" is the earlier model, the
    most-lit crossed counter of each layer (if it fails and more than k layers are crossed, the first or the last
    layer may be dropped; _slope_ok), for every group, prisms included, and thr / candidate_min_frac are not used.
    x_corr: None, or [nbars] mm subtracted from each counter's finder x before the slope tests (fom.finder_x_correction:
    a finder that knows the design's per-layer shifts)."""
    if slope_test not in SLOPE_TESTS:
        raise ValueError(f"slope_test must be one of {SLOPE_TESTS}")
    if rect_finder not in RECT_FINDER:
        raise ValueError(f"rect_finder must be one of {RECT_FINDER}")
    if slope_test == "line" and x_corr is not None:
        raise ValueError("slope_test 'line' uses the counters' own positions: x_corr does not apply")
    gi = np.searchsorted(groups, np.asarray(grp, np.int64))
    bar = np.asarray(bar)
    layer = np.asarray(layer)
    pes = np.asarray(pe_sides, np.float64)
    pet = pes.sum(1)
    order = np.lexsort((-pet, layer, gi))
    g_o, l_o = gi[order], layer[order]
    first = np.r_[True, (g_o[1:] != g_o[:-1]) | (l_o[1:] != l_o[:-1])]
    rows = order[first]                                         # one crossing per (group, layer), by group, layer
    x, y = finder_positions(dg, bar[rows])
    prisms = dg.orient is not None and prism_positions == "weighted"
    if prisms:
        xa, ya = finder_positions(dg, bar)
        gl = np.unique(np.stack([gi, layer], 1), axis=0, return_inverse=True)[1].ravel()
        w = np.maximum(pet, 1e-12)
        sw, sx = np.zeros(gl.max() + 1), np.zeros(gl.max() + 1)
        np.add.at(sw, gl, w)
        np.add.at(sx, gl, w * xa)
        tri = dg.triangle[np.asarray(bar)[rows]]      # mixed geometries (swap.py): rectangles keep the stock rule
        x = np.where(tri, (sx / sw)[gl[rows]], x)
        y = np.where(tri, ya[rows], y)
    elif prism_positions not in ("weighted", "most_lit"):
        raise ValueError("prism_positions must be 'weighted' or 'most_lit'")
    if x_corr is not None:                                      # the same layer shift for every counter of a layer
        x = x - np.asarray(x_corr, np.float64)[bar[rows]]
    g = gi[rows]
    ng = len(groups)
    nl = np.bincount(g, minlength=ng)
    if slope_test == "line":
        hx, hy = finder_half_extents(dg, bar[rows])

        def test(keep):
            return _line_ok(g[keep], x[keep], y[keep], hx[keep], hy[keep], lo, hi, ng)
        ok = test(np.ones(len(g), bool))
        start = np.r_[0, np.cumsum(nl)[:-1]]
        is_first, is_last = np.zeros(len(g), bool), np.zeros(len(g), bool)
        is_first[start[nl > 0]] = True
        is_last[(start + nl - 1)[nl > 0]] = True
        for drop in (is_first, is_last):
            keep = ~drop
            ok |= test(keep) & (nl - 1 >= k_grp)
    elif rect_finder == "most_lit":
        ok = _slope_ok(g, x, y, lo, hi, msd, ng)
        start = np.r_[0, np.cumsum(nl)[:-1]]
        is_first, is_last = np.zeros(len(g), bool), np.zeros(len(g), bool)
        is_first[start[nl > 0]] = True
        is_last[(start + nl - 1)[nl > 0]] = True
        for drop in (is_first, is_last):
            keep = ~drop
            ok |= _slope_ok(g[keep], x[keep], y[keep], lo, hi, msd, ng) & (nl - 1 >= k_grp)
    else:
        nmax = int(layer.max()) + 1 if len(layer) else 1
        ok = np.zeros(ng, bool)
        lit_l = np.zeros(ng * nmax, bool)                       # combination size: k, or every layer with light
        lit_l[(gi * nmax + layer)[pet > 0]] = True
        m_g = np.minimum(np.asarray(k_grp, np.int64), lit_l.reshape(ng, nmax).sum(1))
        tri_g = np.zeros(ng, bool)                              # groups with a prism crossing
        if dg.orient is not None:
            tri_g[gi[dg.triangle[bar]]] = True
        if tri_g.any():                                         # prisms: one hit per layer (no stock finder)
            lr = layer[rows]
            for sd in (0, 1):
                side_pe = np.zeros(ng * nmax)
                np.add.at(side_pe, gi * nmax + layer, pes[:, sd])
                lit = (side_pe[g * nmax + lr] > 0) & tri_g[g]
                ok |= _combination_ok(g[lit], lr[lit], x[lit], y[lit], lo, hi, msd, m_g, ng, nmax)
        if not tri_g.all():                                     # rectangles: every candidate counter per side
            xa, ya = finder_positions(dg, bar)
            if x_corr is not None:
                xa = xa - np.asarray(x_corr, np.float64)[bar]
            if candidate_min_frac is None:
                candidate_min_frac = TimeWindowConfig.candidate_min_frac
            if thr is None:
                thr_x = np.zeros(len(gi))
            else:
                thr = np.asarray(thr, np.float64)
                thr_x = thr[gi] if thr.ndim == 1 else thr[gi, layer]
            key = gi * nmax + layer
            for sd in (0, 1):
                p_s = pes[:, sd]
                top = np.zeros(ng * nmax)
                np.maximum.at(top, key, p_s)
                cand = (p_s > 0) & ((p_s >= candidate_min_frac * thr_x) | (p_s >= top[key])) & ~tri_g[gi]
                c = np.flatnonzero(cand)
                c = c[np.lexsort((-p_s[c], layer[c], gi[c]))]   # most-lit first per (group, layer)
                ok |= _combination_ok(gi[c], layer[c], xa[c], ya[c], lo, hi, msd, m_g, ng, nmax)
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


def p_miss(n_tracks, track, sector, layer, pe_sides, n_layers_sec, thr_sec, k_sec, finder=None, group=None,
           timing=None, tw_cache=None):
    """Per track P(no sector coincidence) [n_tracks] and per (track, sector) P_coinc rows (track, sector, p).
    track, sector, layer [m] per crossing; pe_sides [m, 2]. finder: None (k-of-N and threshold only) or dict(dg,
    bar [m], min_slope, max_slope, max_slope_diff, min_pe [nsec]; optional prism_positions, x_corr, slope_test,
    rect_finder, candidate_min_frac (default: timing's, else TimeWindowConfig's)) to apply the finder's slope and cluster-PE cuts
    (finder_factor, with the layer thresholds thr_sec as the finder's hit thresholds). group: None (every sector
    alone) or [nsec] the coincidence group of each sector (group_index); the members' cuts combine per hit as in the
    module docstring.
    With groups, P_coinc is per (track, group) and the returned rows are per (track, crossed member sector), each
    with its group's P_coinc.
    timing: None (no time window) or dict(t [m, 2], var [m, 2], window [nsec] ns, cfg TimeWindowConfig, optional
    feb [m] FEB per crossing, optional chain [m] the crossing is a prism of a weightedLayerPositions chain, optional
    key [m] uint64 the crossing's track key, track_keys: batch-independent time samples, optional backend "numpy" or
    "jax", time_window_factor): the
    finder's coincidence time window as a factor on P_coinc (time_window_factor); a group's window is the widest of
    its crossed members' (checkCombination takes the largest maxTimeDifference of the combination's hits).
    tw_cache: None, or a dict shared by calls on the same crossings, timing and group that differ only in thresholds
    or finder cuts: the time-window factor (which does not depend on the finder cuts) is computed once per
    (thresholds, k) and reused (the same numbers: its time samples use common random numbers)."""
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
        frac = finder.get("candidate_min_frac", None if timing is None else timing["cfg"].candidate_min_frac)
        pc = pc * finder_factor(grp, layer, finder["bar"], pe_sides, finder["dg"], ug, k_g, cut_g["min_slope"],
                                cut_g["max_slope"], cut_g["max_slope_diff"], cut_g["min_pe"],
                                finder.get("prism_positions", "weighted"), finder.get("x_corr"),
                                finder.get("slope_test", "stock"), thr_g, frac, finder.get("rect_finder", "any"))
    if timing is not None:
        win = np.asarray(timing["window"], np.float64)
        if group is None:
            win_g = win[gs]
        else:
            win_g = np.full(len(ug), -np.inf)
            np.maximum.at(win_g, gi, win[sector])
        key_g = None
        if timing.get("key") is not None:            # per crossing: its track's key (track_keys)
            key_g = np.zeros(len(ug), np.uint64)
            key_g[np.asarray(gi).ravel()] = np.asarray(timing["key"], np.uint64)
            # salted by the group (its first sector's name, timing "salt"; else its index), so the groups of one
            # track draw independent samples
            salt = timing.get("salt")
            salt = _mix(np.arange(nsec, dtype=np.uint64)) if salt is None else np.asarray(salt, np.uint64)
            key_g = _mix(key_g ^ salt[ug % nsec])
        key = (np.ascontiguousarray(thr_sec).tobytes(), np.ascontiguousarray(k_sec).tobytes())
        twf = None if tw_cache is None else tw_cache.get(key)
        if twf is None:
            twf = time_window_factor(gi, layer, pe_sides, timing["t"], timing["var"], len(ug), nmax, thr_g, k_g,
                                     win_g, timing["cfg"], timing.get("feb"), timing.get("chain"), key_g,
                                     timing.get("backend", "numpy"))
            if tw_cache is not None:
                tw_cache[key] = twf
        pc = pc * twf
    gt = ug // nsec
    np.multiply.at(out, gt, 1.0 - pc)
    if group is None:
        return out, (gt, gs, pc)
    mem = np.unique(np.asarray(track, np.int64) * nsec + sector)
    mt, ms = mem // nsec, mem % nsec
    return out, (mt, ms, pc[np.searchsorted(ug, mt * nsec + group[ms])])
