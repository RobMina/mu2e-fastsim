"""Tabulated coincidence surrogate of the deadtime chain (an approximation, opt-in).

The exact route turns the mixed CRV steps of a microbunch into reco pulses and coincidences (device_crv + finder).
This surrogate replaces that response by a library of the exact route's own coincidences, keyed on the deposits
that made them:

- Cells: per microbunch, counter unit (sector, module) and time bin (``bin_ns`` of the bunch, in the digitisation
  frame: the step time plus the microbunch's MC phase, folded into the bunch period, as onspill and designmc fold
  the pulses).
- Features of a cell: the deposit per layer of the unit's steps in the bin and the ``lookback_ns`` before it; the
  key is (unit, zone of the bin against the readout window, layers above ``layer_mev`` in that window, layers above
  it in the bin alone (the onset), bin of the window's k-th highest layer deposit in ``edep_edges``), k the sector's
  coincidence layers (SectorMap.k). The zone (with ``window``, the chain's readout window in the same folded frame):
  before the window, each bin within ``edge_ns`` of its start or of its end, inside it, after it. Deposits outside
  the window make no coincidence and those at its edges make truncated ones, so a cell there draws only cells of
  its own place in the window. With ``slice_ns`` (opt-in) the inside of the window (without a window: the whole
  period) is cut into slices of that length from its first bin, each its own zone: the response of a cell depends on
  where in the microbunch it sits (the busy early part against the quiet late part), which the deposits of its own
  window do not hold.
- Context classes (opt-in, both off by default): with ``context_ns``, the onset bins of the cell's unit within
  ``context_ns`` on either side of the cell, outside the cell's own window (``context_side`` "before": only the
  ``context_ns`` before that window), binned in ``context_edges``; with
  ``activity_quantiles``, the onset cells of the cell's microbunch (all units), binned at those quantiles of the
  training microbunches (the edges are fixed at training and kept in the library's config); with
  ``activity_scope`` "sector_type" (opt-in) the onset cells of the microbunch in the units of the cell's sector type,
  binned at those quantiles per sector type (a burst in one part of the detector, which the whole-microbunch count
  dilutes); with ``local_activity_quantiles`` (opt-in, on top of the whole-microbunch class) a second activity
  class, the onset cells of the microbunch in the units of the cell's sector type binned at those quantiles per
  sector type: the whole-microbunch class carries the activity that correlates the sectors of a microbunch, the
  local one a burst in the cell's part of the detector. A cell's coincidences
  depend on the activity around it (pile-up, combinations across tracks), which the deposits of its own window do
  not hold; without these classes the response draws an average over quiet and busy cells and the per-microbunch
  counts vary too little.
- Training (``Collector``, fed by the exact route batch by batch): each exact coincidence goes to its first member's
  unit, at the bin of its start time minus ``delay_ns`` (learned when None: the median distance from a
  coincidence's start to the most energetic deposit bin of its unit before it), moved to the bin with an onset
  (layers above threshold in the bin itself) and the most layers in its window, then the most onset layers, among
  that bin, the next one (a start just before its deposits' bin edge) and those within the lookback before it; ties:
  the bin, the next one, then the nearest earlier one.
  Every cell with at least one layer above threshold in its window is a library entry with the coincidences
  attributed to it (often none).
- Response (``apply``): every cell with a layer above threshold draws one library entry of its key uniformly and
  copies its coincidences (times moved to the cell's bin and the microbunch's reconstructed bunch time); a key not
  in the library, or held by fewer than ``min_group`` entries, falls back to the key without the local activity
  class (when on), then without the activity classes, then without the context class, then to (unit, zone, layers,
  onset layers) at any group size, then to none. Coincidences whose cell has no layer above threshold are not
  reproduced: training reports their share (``unexplained``).
- Device response: ``surrogate_jax.DeviceSurrogate`` runs ``apply`` in fixed-shape JAX programs over groups of
  microbunches, the library resident on the device (``deadtime_resident --surrogate``); with the same explicit draws
  (``apply(..., draws=)``) it gives the same table up to the order of the deposit sums (a sum within rounding of a
  threshold or edep edge can key its cell otherwise). This module stays the reference.

Records are whole coincidences (time, start, end, PE, hits, layers, PE per layer and side, position, sector type,
first bar), so the ladder's rungs and quality cuts read them as the exact table. Fidelity is checked against the
exact route on held-out microbunches (fidelity criteria declared before the run); the library is valid only for the run
configuration, pools and intensity law it was trained on.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RECORD_FLOATS = ("time", "tstart", "tend", "pe")
RECORD_ARRAYS = ("pe_layer", "pe_side", "pos")
RECORD_INTS = ("stype", "nhits", "nlayers", "bar")


ACTIVITY_SCOPES = ("bunch", "sector_type")


@dataclass(frozen=True)
class SurrogateConfig:
    bin_ns: float = 25.0
    lookback_ns: float = 50.0
    layer_mev: float = 0.5
    edep_edges: tuple = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    period: float = 1695.0
    delay_ns: float | None = None
    delay_search_ns: float = 300.0
    window: tuple | None = None          # the chain's readout window (lo, hi) in the folded frame of the bins
    edge_ns: float = 150.0               # bins this close to an edge of the window are keyed one by one
    slice_ns: float | None = None        # the window's inside (or the period) cut into zones of this length
    context_ns: float | None = None      # context class: onset bins of the unit this close, outside the own window
    context_edges: tuple = (1, 2, 4)     # ... binned at these counts
    context_side: str = "both"           # "both": within context_ns on either side; "before": the context_ns before it
    activity_quantiles: tuple | None = None   # activity class: the microbunch's onset cells, at these quantiles
    activity_edges: tuple | None = None  # ... of the training microbunches (set at training; per group a tuple)
    activity_scope: str = "bunch"        # activity counted over the microbunch ("bunch") or its sector type
    local_activity_quantiles: tuple | None = None   # a second activity class (with activity_scope "bunch"): the
    local_activity_edges: tuple | None = None       # ... sector type's onset cells, at these quantiles per type
    min_group: int = 1                   # fewer entries under a key: fall back to the next coarser key

    def __post_init__(self):
        if self.activity_scope not in ACTIVITY_SCOPES:
            raise ValueError(f"activity_scope {self.activity_scope!r}: one of {ACTIVITY_SCOPES}")
        if self.activity_scope != "bunch" and self.activity_quantiles is None and self.activity_edges is None:
            raise ValueError(f"activity_scope {self.activity_scope!r} needs activity_quantiles or activity_edges")
        e = self.activity_edges
        if e is not None:
            nested = [isinstance(x, (tuple, list)) for x in e]
            if self.activity_scope == "bunch" and any(nested):
                raise ValueError("activity_edges: one flat tuple of edges with activity_scope 'bunch'")
            if self.activity_scope != "bunch" and (not e or not all(nested) or len({len(x) for x in e}) != 1
                                                   or not len(e[0])):
                raise ValueError("activity_edges: one tuple of edges per group, all of the same nonzero length")
        if self.local_activity_quantiles is not None or self.local_activity_edges is not None:
            if self.activity_scope != "bunch" or (self.activity_quantiles is None and self.activity_edges is None):
                raise ValueError("local activity class: on top of the whole-microbunch class (activity_scope "
                                 "'bunch' with activity_quantiles or activity_edges)")
            if self.local_activity_quantiles is not None and not len(self.local_activity_quantiles):
                raise ValueError("local_activity_quantiles: at least one quantile")
            le = self.local_activity_edges
            if le is not None and (not le or not all(isinstance(x, (tuple, list)) for x in le)
                                   or len({len(x) for x in le}) != 1 or not len(le[0])):
                raise ValueError("local_activity_edges: one tuple of edges per sector type, all of the same "
                                 "nonzero length")


def _config(text):
    """A SurrogateConfig from its JSON (a library's ``config``): lists back to tuples."""
    d = json.loads(str(text))
    for k in ("edep_edges", "context_edges", "activity_quantiles", "activity_edges", "local_activity_quantiles",
              "local_activity_edges"):
        if d.get(k) is not None:
            d[k] = tuple(tuple(x) if isinstance(x, list) else x for x in d[k])
    if d.get("window") is not None:
        d["window"] = tuple(float(x) for x in d["window"])
    return SurrogateConfig(**d)


class Units:
    """Counter units (sector, module) of a CRV geometry: per bar its unit and layer, per unit its sector's k."""

    def __init__(self, sector, module, layer, k_of_sector, type_of_sector=None):
        sector, module = np.asarray(sector, np.int64), np.asarray(module, np.int64)
        pair = sector * (int(module.max(initial=0)) + 1) + module
        keys, self.unit = np.unique(pair, return_inverse=True)
        self.unit = self.unit.astype(np.int64)
        self.layer = np.asarray(layer, np.int64)
        self.n = len(keys)
        self.n_layers = max(4, int(self.layer.max(initial=0)) + 1)
        if self.n_layers >= 8:
            raise ValueError(f"{self.n_layers} layers: the surrogate keys and scores hold layer counts below 8")
        first = np.zeros(self.n, np.int64)
        first[self.unit[::-1]] = np.arange(len(self.unit))[::-1]
        self.k = np.asarray(k_of_sector, np.int64)[sector[first]]
        # per unit its sector type, numbered from 0 (the activity groups of activity_scope "sector_type")
        if type_of_sector is None:
            self.atype, self.n_atypes = np.zeros(self.n, np.int64), 1
            self.atype_values = np.zeros(1, np.int64)
        else:
            kinds, inv = np.unique(np.asarray(type_of_sector, np.int64)[sector[first]], return_inverse=True)
            self.atype, self.n_atypes = inv.astype(np.int64).reshape(-1), len(kinds)
            self.atype_values = kinds.astype(np.int64)          # the geometry's sector types behind 0..n_atypes-1

    @classmethod
    def from_env(cls, geom, counters):
        from .sectors import SectorMap
        sm = SectorMap(counters)
        return cls(geom.sector, geom.module, geom.layer, sm.k, sm.types)


def _bins(cfg):
    return int(np.ceil(cfg.period / cfg.bin_ns))


def _features(steps, timing, units, cfg):
    """(pair event, pair unit, layers above threshold [P, NB], edep bin [P, NB] (-1 below), deposit [P, NB]) of the
    (microbunch, unit) pairs that have steps."""
    nb, nl = _bins(cfg), units.n_layers
    ev = np.asarray(steps["event"], np.int64)
    bar = np.asarray(steps["bar"], np.int64)
    ed = np.asarray(steps["edep"], float)
    t0 = np.asarray(steps["t0"], float)
    ok = np.isfinite(t0) & (ed > 0) & (bar >= 0)
    ev, bar, ed, t0 = ev[ok], bar[ok], ed[ok], t0[ok]
    tb = np.mod(t0 + np.asarray(timing.mc_pbtime, float)[ev], cfg.period)
    b = np.minimum((tb / cfg.bin_ns).astype(np.int64), nb - 1)
    pkey = ev * units.n + units.unit[bar]
    pairs, pid = np.unique(pkey, return_inverse=True)
    dep = np.zeros((len(pairs), nb, nl))
    np.add.at(dep, (pid, b, units.layer[bar]), ed)
    look = int(round(cfg.lookback_ns / cfg.bin_ns))
    cs = np.cumsum(dep, axis=1)
    win = cs.copy()
    if look:
        win[:, look + 1:] -= cs[:, :-(look + 1)]
    nlay = (win >= cfg.layer_mev).sum(-1)
    cur = (dep >= cfg.layer_mev).sum(-1)
    pe_, pu = pairs // units.n, pairs % units.n
    k = np.clip(units.k[pu], 1, nl)
    kth = np.take_along_axis(-np.sort(-win, axis=-1), (k - 1)[:, None, None].repeat(nb, 1), axis=-1)[..., 0]
    eb = np.where(nlay > 0, np.searchsorted(np.asarray(cfg.edep_edges), kth, side="right"), -1)
    return pe_, pu, nlay, cur, eb, dep.sum(-1)


def _slices(cfg):
    """(bins per slice, slices of the window's inside or of the period); (0, 1) without slice_ns."""
    if cfg.slice_ns is None:
        return 0, 1
    sb = int(round(cfg.slice_ns / cfg.bin_ns))
    if sb < 1:
        raise ValueError(f"slice_ns {cfg.slice_ns} is below one bin ({cfg.bin_ns} ns)")
    if cfg.window is None:
        inside = _bins(cfg)
    else:
        e = int(np.ceil(cfg.edge_ns / cfg.bin_ns))
        lo, hi = (int(np.floor(w / cfg.bin_ns)) for w in cfg.window)
        inside = max(hi - lo - 2 * e - 1, 1)
    return sb, int(np.ceil(inside / sb))


def _nzones(cfg):
    _, ns = _slices(cfg)
    e = int(np.ceil(cfg.edge_ns / cfg.bin_ns))
    return ns if cfg.window is None else 4 * e + 4 + ns


def _zone(bins, cfg):
    """Zone of each time bin against the readout window (0 without one): before it, one zone per bin within
    edge_ns of its start (either side), inside it (with slice_ns: one zone per slice of its inside), one per bin
    within edge_ns of its end (either side), after it. Without a window and with slice_ns: the slice of the bin."""
    bins = np.asarray(bins, np.int64)
    sb, ns = _slices(cfg)
    if cfg.window is None:
        return np.minimum(bins // sb, ns - 1).astype(np.int64) if sb else np.zeros(len(bins), np.int64)
    e = int(np.ceil(cfg.edge_ns / cfg.bin_ns))
    lo, hi = (int(np.floor(w / cfg.bin_ns)) for w in cfg.window)
    s, t = bins - lo, hi - bins                       # bins after the start bin, bins before the end bin
    inside = 2 * e + 2 + (np.clip((s - e - 1) // sb, 0, ns - 1) if sb else 0)
    return np.select([s < -e, s <= e, t < -e, t <= e],
                     [0, 1 + (s + e), 4 * e + 3 + ns, 2 * e + 2 + ns + (e - t)], inside).astype(np.int64)


def _nctx(cfg):
    return 1 if cfg.context_ns is None else len(cfg.context_edges) + 1


def _agroup(cfg, units):
    """Per unit its activity group and the number of groups: one group ("bunch") or the unit's sector type."""
    if cfg.activity_scope == "bunch":
        return np.zeros(units.n, np.int64), 1
    if cfg.activity_scope == "sector_type":
        return units.atype, units.n_atypes
    raise ValueError(f"activity_scope {cfg.activity_scope!r}: one of {ACTIVITY_SCOPES}")


def _nlact(cfg):
    """Classes of the local activity (1: off)."""
    return 1 if cfg.local_activity_edges is None else len(cfg.local_activity_edges[0]) + 1


def _nact(cfg):
    """Activity classes of the key: the whole-microbunch (or per-group) classes times the local ones."""
    if cfg.activity_edges is None:
        return 1
    n = (len(cfg.activity_edges) if cfg.activity_scope == "bunch" else len(cfg.activity_edges[0])) + 1
    return n * _nlact(cfg)


def _local_on(cfg):
    return cfg.local_activity_quantiles is not None or cfg.local_activity_edges is not None


def _local_act(cur, pe_, pu, units):
    """Per pair: the onset cells of its microbunch in the units of its unit's sector type (the local activity)."""
    key = np.asarray(pe_, np.int64) * units.n_atypes + units.atype[np.asarray(pu, np.int64)]
    w = (np.asarray(cur) > 0).sum(1)
    return np.bincount(key, weights=w, minlength=int(key.max(initial=-1)) + 1)[key].astype(np.int64)


def _context(cur, pe_, cfg, pu=None, units=None):
    """Per (pair, bin): the onset bins of the pair's unit within context_ns of the bin, outside the bin's own window
    (the lookback before it and the bin); per pair: the onset cells of its microbunch (all units; with activity_scope
    "sector_type" those of the units of its unit's sector type, which needs the pairs' units pu and the Units)."""
    onset = (np.asarray(cur) > 0).astype(np.int64)
    nb = onset.shape[1]
    if cfg.activity_scope == "bunch":
        key = np.asarray(pe_, np.int64)
    else:
        if pu is None or units is None:
            raise ValueError(f"activity_scope {cfg.activity_scope!r} needs the pairs' units")
        g, ng = _agroup(cfg, units)
        key = np.asarray(pe_, np.int64) * ng + g[np.asarray(pu, np.int64)]
    act = np.bincount(key, weights=onset.sum(1), minlength=int(key.max(initial=-1)) + 1)[key].astype(np.int64)
    if cfg.context_ns is None:
        return np.zeros(onset.shape, np.int64), act
    c = int(round(cfg.context_ns / cfg.bin_ns))
    look = int(round(cfg.lookback_ns / cfg.bin_ns))
    cs = np.concatenate([np.zeros((len(onset), 1), np.int64), np.cumsum(onset, axis=1)], axis=1)

    def span(lo, hi):                                  # onset bins in [lo, hi] per bin, clipped to the bunch
        lo, hi = np.clip(lo, 0, nb), np.clip(hi + 1, 0, nb)
        return cs[:, np.maximum(hi, lo)] - cs[:, lo]
    b = np.arange(nb)
    return _context_count(span, b, c, look, cfg.context_side), act


def _context_count(span, b, c, look, side):
    """The context count of bins b from span(lo, hi) (onset bins in [lo, hi]): either side within c bins, the own
    window (the lookback and the bin) left out; or, side "before", the c bins before the own window (the activity a
    deadtime or a pile-up of the cell's response follows)."""
    if side == "both":
        return span(b - c, b - look - 1) + span(b + 1, b + c)
    if side == "before":
        return span(b - look - c, b - look - 1)
    raise ValueError(f"context_side {side!r}: 'both' or 'before'")


def _classes(ctx, act, cfg, grp=None, lact=None, ltype=None):
    """Context and activity classes; with an activity_scope other than "bunch" the edges are per group and grp is
    each cell's group; with the local activity class its class (lact: each cell's local activity, ltype: its sector
    type) is the minor digit of the activity class."""
    cc = np.searchsorted(np.asarray(cfg.context_edges), ctx, side="right") if cfg.context_ns is not None else 0 * ctx
    act = np.asarray(act)
    if cfg.activity_edges is None:
        ac = 0 * act
    elif cfg.activity_scope == "bunch":
        ac = np.searchsorted(np.asarray(cfg.activity_edges), act, side="right")
    else:
        if grp is None:
            raise ValueError(f"activity_scope {cfg.activity_scope!r} needs each cell's group")
        ac = (np.asarray(cfg.activity_edges, float)[np.asarray(grp, np.int64)] <= act[:, None]).sum(1)
    if cfg.local_activity_edges is not None:
        if lact is None or ltype is None:
            raise ValueError("the local activity class needs each cell's local activity and sector type")
        lc = (np.asarray(cfg.local_activity_edges, float)[np.asarray(ltype, np.int64)]
              <= np.asarray(lact)[:, None]).sum(1)
        ac = ac * _nlact(cfg) + lc
    return cc.astype(np.int64), ac.astype(np.int64)


def _key(unit, zone, nlay, cur, eb, cfg, ctx=0, act=0):
    """The cell key; with the context classes off (or zero) it is the plain key."""
    ne = len(cfg.edep_edges) + 2
    k = ((((unit * _nzones(cfg) + zone) * 8 + nlay) * 8 + cur) * ne + (eb + 1)).astype(np.int64)
    return (k * _nctx(cfg) + ctx) * _nact(cfg) + act


def _levels(unit, zone, nlay, cur, eb, cc, ac, cfg):
    """The keys of a cell, finest first: (context, activity), (context, activity without the local class), context
    only, neither, and the coarse key (no edep bin); the middle ones only when the classes are on. Array-module
    agnostic (surrogate_jax keys its device cells with it): the dropped classes and edep bin enter as scalars (the
    local class as the activity class rounded down to its whole-microbunch class)."""
    out = [_key(unit, zone, nlay, cur, eb, cfg, cc, ac)]
    nl = _nlact(cfg)
    if nl > 1:
        out.append(_key(unit, zone, nlay, cur, eb, cfg, cc, ac - ac % nl))
    if _nact(cfg) > 1:
        out.append(_key(unit, zone, nlay, cur, eb, cfg, cc, 0))
    if _nctx(cfg) > 1:
        out.append(_key(unit, zone, nlay, cur, eb, cfg, 0, 0))
    out.append(_key(unit, zone, nlay, cur, -1, cfg, 0, 0))
    return out


class Collector:
    """Training data of the library, batch by batch from the exact route: features of every cell and the exact
    coincidences (host-finder tables: the first member's bar gives the unit)."""

    def __init__(self, units, cfg=SurrogateConfig()):
        self.units, self.cfg = units, cfg
        self.cells, self.coinc, self.peaks, self.acts, self.lacts, self.n = [], [], [], [], [], 0

    def add(self, steps, timing, coinc):
        cfg, u = self.cfg, self.units
        n = len(timing.mc_pbtime)
        pe_, pu, nlay, cur, eb, dep = _features(steps, timing, u, cfg)
        ctx, act = _context(cur, pe_, cfg, pu, u)
        g, ng = _agroup(cfg, u)                        # per microbunch and activity group: its onset cells
        self.acts.append(np.bincount(pe_ * ng + g[pu], weights=(cur > 0).sum(1),
                                     minlength=n * ng)[:n * ng].reshape(n, ng).astype(np.int64))
        local = {}
        if _local_on(cfg):
            nt = u.n_atypes
            self.lacts.append(np.bincount(pe_ * nt + u.atype[pu], weights=(cur > 0).sum(1),
                                          minlength=n * nt)[:n * nt].reshape(n, nt).astype(np.int64))
            local = dict(lact=_local_act(cur, pe_, pu, u))
        bar = np.asarray(coinc["bar"], np.int64)
        if np.any(bar < 0):
            raise ValueError("surrogate training needs the host finder's coincidence table (first member's bar)")
        cev = np.asarray(coinc["ev"], np.int64)
        cu = u.unit[bar]
        tb = np.asarray(coinc["tstart"], float) + np.asarray(timing.reco_pbtime, float)[cev]
        # the most energetic deposit bin of the coincidence's unit within delay_search_ns before its start
        pkey = pe_ * u.n + pu
        o = np.argsort(pkey)
        j = np.searchsorted(pkey[o], cev * u.n + cu)
        has = j < len(o)
        has[has] = pkey[o[j[has]]] == (cev * u.n + cu)[has]
        peak = np.full(len(cev), np.nan)
        nb = dep.shape[1]
        centres = (np.arange(nb) + 0.5) * cfg.bin_ns
        for i in np.flatnonzero(has):
            d = tb[i] - centres
            sel = (d >= 0) & (d <= cfg.delay_search_ns)
            row = dep[o[j[i]]]
            if sel.any() and row[sel].max() > 0:
                peak[i] = d[sel][np.argmax(row[sel])]
        live = (nlay > 0)
        p_idx, b_idx = np.nonzero(live)
        self.cells.append(dict(ev=pe_[p_idx] + self.n, unit=pu[p_idx], bin=b_idx, nlay=nlay[p_idx, b_idx],
                               cur=cur[p_idx, b_idx], eb=eb[p_idx, b_idx], ctx=ctx[p_idx, b_idx],
                               act=act[p_idx], **{k: v[p_idx] for k, v in local.items()}))
        rec = {k: np.asarray(coinc[k]) for k in RECORD_FLOATS + RECORD_ARRAYS + RECORD_INTS}
        for k in ("time", "tstart", "tend"):
            rec[k] = np.asarray(rec[k], float) + np.asarray(timing.reco_pbtime, float)[cev]   # digitisation frame
        rec.update(ev=cev + self.n, unit=cu)
        self.coinc.append(rec)
        self.peaks.append(peak)
        self.n += n

    def build(self):
        """The library (a dict of arrays; save with np.savez)."""
        if not self.cells:
            raise ValueError("no training batch: Collector.add first")
        cfg = self.cfg
        cells = {k: np.concatenate([c[k] for c in self.cells]) for k in self.cells[0]}
        rec = {k: np.concatenate([c[k] for c in self.coinc]) for k in self.coinc[0]}
        peaks = np.concatenate(self.peaks)
        delay = cfg.delay_ns
        if delay is None:
            good = np.isfinite(peaks)
            delay = float(np.median(peaks[good])) if good.any() else 0.0
        nb = _bins(cfg)
        cb = np.floor((rec["tstart"] - delay) / cfg.bin_ns).astype(np.int64)
        ok = (cb >= 0) & (cb < nb)
        # the cell of each coincidence among the live cells (see the onset choice below)
        ckey = (cells["ev"] * self.units.n + cells["unit"]) * nb + cells["bin"]
        order = np.argsort(ckey)

        def cell_at(bins):
            rkey = (rec["ev"] * self.units.n + rec["unit"]) * nb + np.clip(bins, 0, nb - 1)
            j = np.searchsorted(ckey[order], rkey)
            found = ok & (bins >= 0) & (j < len(order))
            found[found] = ckey[order[j[found]]] == rkey[found]
            return np.where(found, order[np.minimum(j, len(order) - 1)], -1)
        cell_of = cell_at(cb)
        # among the cells with an onset from lookback_ns before the bin to the bin after it (a start just before its
        # deposits' bin edge), the one with the most layers in its window, then the most onset layers; ties go to the
        # bin itself, then the bin after, then the nearest earlier bin. A track whose deposits straddle a bin edge
        # thus goes to its later cell (all its layers in the window), never to a cell that noise alone can make.
        look = int(round(cfg.lookback_ns / cfg.bin_ns))
        onset, best = np.full(len(cb), -1, np.int64), np.zeros(len(cb), np.int64)
        for off in (0, 1, *range(-1, -look - 1, -1)):
            c = cell_at(cb + off)
            score = np.zeros(len(cb), np.int64)
            has = c >= 0
            has[has] = cells["cur"][c[has]] > 0
            score[has] = cells["nlay"][c[has]] * 8 + cells["cur"][c[has]]
            better = score > best
            onset, best = np.where(better, c, onset), np.where(better, score, best)
        cell_of = np.where(onset >= 0, onset, cell_of)
        # records sorted by cell; per cell: first record and count
        keep = cell_of >= 0
        ro = np.argsort(cell_of[keep], kind="stable")
        r = {k: v[keep][ro] for k, v in rec.items()}
        rc = cell_of[keep][ro]
        count = np.bincount(rc, minlength=len(ckey))
        first = np.cumsum(count) - count
        shift = cells["bin"][rc] * cfg.bin_ns
        for k in ("time", "tstart", "tend"):
            r[k] = r[k] - shift                                   # relative to the cell's bin start
        edges = cfg.activity_edges
        if cfg.activity_quantiles is not None and edges is None:     # fixed here, from the training microbunches
            acts, q = np.concatenate(self.acts), np.asarray(cfg.activity_quantiles, float)   # [microbunches, groups]
            if cfg.activity_scope == "bunch":
                edges = tuple(float(x) for x in np.unique(np.quantile(acts[:, 0], q)))
            else:                      # per group, every quantile kept (equal edges leave a class empty)
                edges = tuple(tuple(float(x) for x in np.quantile(acts[:, j], q)) for j in range(acts.shape[1]))
        ledges = cfg.local_activity_edges
        if cfg.local_activity_quantiles is not None and ledges is None:     # per sector type, every quantile kept
            lacts, q = np.concatenate(self.lacts), np.asarray(cfg.local_activity_quantiles, float)
            ledges = tuple(tuple(float(x) for x in np.quantile(lacts[:, j], q)) for j in range(lacts.shape[1]))
        cfg = dataclasses.replace(cfg, delay_ns=delay, activity_edges=edges, local_activity_edges=ledges)
        zone = _zone(cells["bin"], cfg)
        cc, ac = _classes(cells["ctx"], cells["act"], cfg, _agroup(cfg, self.units)[0][cells["unit"]],
                          cells.get("lact"), self.units.atype[cells["unit"]])
        levels = _levels(cells["unit"], zone, cells["nlay"], cells["cur"], cells["eb"], cc, ac, cfg)
        ko = np.argsort(levels[0], kind="stable")
        out = dict(config=json.dumps(dataclasses.asdict(cfg)),
                   cell_key=levels[0][ko], cell_first=first[ko], cell_count=count[ko], coarse_key=levels[-1][ko],
                   n_units=self.units.n, n_layers=self.units.n_layers, n_bins=nb,
                   activity_types=self.units.atype_values,
                   n_bunches=self.n, n_coinc=len(rec["ev"]), n_attributed=int(keep.sum()),
                   unexplained=float(1.0 - keep.mean()) if len(keep) else 0.0)
        out.update({f"key_l{i}": k[ko] for i, k in enumerate(levels[1:-1], 1)})
        out.update({f"rec_{k}": v for k, v in r.items() if k not in ("ev", "unit")})
        return out


def save(lib, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **lib)


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


_GROUPS = {}


def _groups(lib):
    """Per key level of a library, finest first: (sorted unique keys, first index into the level's order, count,
    order); built once per library object."""
    hit = _GROUPS.get(id(lib))
    if hit is not None and hit[0] is lib:
        return hit[1]
    names = ["cell_key"] + sorted((k for k in lib if k.startswith("key_l")), key=lambda k: int(k[5:])) + ["coarse_key"]
    out = []
    for nm in names:
        k = np.asarray(lib[nm])
        order = np.arange(len(k)) if nm == "cell_key" else np.argsort(k, kind="stable")
        keys, first, count = np.unique(k[order], return_index=True, return_counts=True)
        out.append((keys, first, count, order))
    _GROUPS.clear()                                   # one library at a time
    _GROUPS[id(lib)] = (lib, out)
    return out


def check_library(lib, units):
    """A library built for another geometry (counter units, layers, time bins) keys other modules: refuse it."""
    cfg = _config(lib["config"])
    want = dict(n_units=units.n, n_layers=units.n_layers, n_bins=_bins(cfg))
    have = {k: int(lib[k]) for k in want if k in lib}
    bad = {k: (have[k], v) for k, v in want.items() if k in have and have[k] != v}
    per_type = []
    if cfg.activity_scope != "bunch" and cfg.activity_edges is not None:
        per_type.append(("activity_groups", len(cfg.activity_edges), _agroup(cfg, units)[1]))
    if cfg.local_activity_edges is not None:
        per_type.append(("local_activity_types", len(cfg.local_activity_edges), units.n_atypes))
    for name, have_n, want_n in per_type:
        if have_n != want_n:
            bad[name] = (have_n, want_n)
        elif "activity_types" in lib and not np.array_equal(np.asarray(lib["activity_types"]), units.atype_values):
            bad["activity_types"] = (np.asarray(lib["activity_types"]).tolist(), units.atype_values.tolist())
    if bad:
        raise ValueError(f"library built for another geometry (library, here): {bad}")


def apply(steps, timing, lib, units, rng, draws=None, stats=None):
    """The surrogate coincidence table of a batch of microbunches (events are timing rows; fastmc.coinc_table's
    columns, bar the first member's). draws (optional; rng is then not used): one uniform per cell with a layer above
    threshold, in (microbunch, unit, bin) order, the draw of the cell at whichever key level it resolves (surrogate_jax
    takes the same array: the same table); without them each level draws from rng. stats (optional dict): adds the
    cells resolved per key level (finest first, then unresolved) to stats["levels"]."""
    check_library(lib, units)
    cfg = _config(lib["config"])
    pe_, pu, nlay, cur, eb, _ = _features(steps, timing, units, cfg)
    ctx, act = _context(cur, pe_, cfg, pu, units)
    lact = _local_act(cur, pe_, pu, units) if cfg.local_activity_edges is not None else None
    p_idx, b_idx = np.nonzero(nlay > 0)
    ev, unit, b = pe_[p_idx], pu[p_idx], b_idx
    if draws is not None:
        draws = np.asarray(draws, float)
        if len(draws) < len(ev):
            raise ValueError(f"{len(draws)} draws for {len(ev)} cells")
    zone = _zone(b, cfg)
    cc, ac = _classes(ctx[p_idx, b_idx], act[p_idx], cfg, _agroup(cfg, units)[0][unit],
                      None if lact is None else lact[p_idx], units.atype[unit])
    want = _levels(unit, zone, nlay[p_idx, b_idx], cur[p_idx, b_idx], eb[p_idx, b_idx], cc, ac, cfg)
    groups = _groups(lib)
    if len(groups) != len(want):
        raise ValueError("library key levels do not match its config")
    chosen = np.full(len(unit), -1, np.int64)
    todo = np.ones(len(unit), bool)
    for lvl, ((keys, first, count, order), key) in enumerate(zip(groups, want)):
        if not todo.any():
            break
        if not len(keys):
            continue
        i = np.flatnonzero(todo)
        q = np.searchsorted(keys, key[i])
        qa = np.minimum(q, len(keys) - 1)
        ok = (q < len(keys)) & (keys[qa] == key[i])
        need = 1 if lvl == len(groups) - 1 else max(int(cfg.min_group), 1)
        ok &= count[qa] >= need
        j = i[ok]
        draw = ((rng.random(len(j)) if draws is None else draws[j]) * count[qa[ok]]).astype(np.int64)
        chosen[j] = order[first[qa[ok]] + draw]
        todo[j] = False
        if stats is not None:
            stats.setdefault("levels", [0] * (len(groups) + 1))[lvl] += len(j)
    if stats is not None:
        stats.setdefault("levels", [0] * (len(groups) + 1))[-1] += int(todo.sum())
    live = chosen >= 0
    cell = chosen[live]
    cnt = lib["cell_count"][cell]
    first = lib["cell_first"][cell]
    rows = np.repeat(np.arange(len(cell)), cnt)
    ridx = np.repeat(first, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    cev = ev[live][rows]
    shift = b[live][rows] * cfg.bin_ns - np.asarray(timing.reco_pbtime, float)[cev]
    out = dict(ev=cev.astype(np.int64))
    for k in ("time", "tstart", "tend"):
        out[k] = lib[f"rec_{k}"][ridx] + shift
    for k in ("pe",):
        out[k] = lib[f"rec_{k}"][ridx]
    for k in RECORD_ARRAYS + RECORD_INTS:
        out[k] = lib[f"rec_{k}"][ridx]
    o = np.lexsort((out["time"], out["ev"]))
    return {k: v[o] for k, v in out.items()}


# ------------------------------------------------------------------------------------------------------------ CLI
UNEXPLAINED_MAX = 0.05     # --train-from: a larger share of coincidences without a cell means a mismatched table


def _floats(text):
    return tuple(float(x) for x in text.split(",") if x.strip())


def _ints(text):
    return tuple(int(x) for x in text.split(",") if x.strip())


def _parser():
    import argparse
    ap = argparse.ArgumentParser(description="deadtime ladder with the tabulated coincidence surrogate (CPU, NumPy)")
    ap.add_argument("--lib", type=Path, required=True,
                    help="library npz (deadtime_resident --surrogate-train); with --train-from, the library written")
    ap.add_argument("--train-from", type=Path, default=None, metavar="COINC",
                    help="build the library on the CPU instead of applying it: the exact route's --save-coinc table of "
                         "the same pools, seed, --batch and bunches (its mixed steps are drawn again here)")
    ap.add_argument("--context-ns", type=float, default=None,
                    help="with --train-from: context class, the unit's onset bins this close to a cell (outside its "
                         "own window); off by default")
    ap.add_argument("--context-edges", type=_ints, default=SurrogateConfig.context_edges,
                    help="with --train-from: context class edges (onset bins), comma separated (default 1,2,4)")
    ap.add_argument("--context-side", choices=("both", "before"), default="both",
                    help="with --train-from: the context class counts onset bins on both sides of a cell (default) or "
                         "only before its window")
    ap.add_argument("--activity-quantiles", type=_floats, default=None,
                    help="with --train-from: activity class, the microbunch's onset cells binned at these quantiles "
                         "of the training microbunches, comma separated (e.g. 0.5,0.8,0.95); off by default")
    ap.add_argument("--activity-scope", choices=ACTIVITY_SCOPES, default="bunch",
                    help="with --train-from: the activity class counts the onset cells of the whole microbunch "
                         "(default) or of the cell's sector type (quantiles per sector type)")
    ap.add_argument("--local-activity-quantiles", type=_floats, default=None,
                    help="with --train-from and --activity-quantiles (scope bunch): a second activity class, the "
                         "onset cells of the cell's sector type in its microbunch, at these quantiles per sector type")
    ap.add_argument("--slice-ns", type=float, default=None,
                    help="with --train-from: time slices, the readout window's inside cut into zones of this length "
                         "(e.g. 200); off by default")
    ap.add_argument("--min-group", type=int, default=1,
                    help="with --train-from: a key with fewer entries falls back to the next coarser key (default 1)")
    ap.add_argument("--pools", type=Path, required=True, help="manifest JSON of dumped pool files")
    ap.add_argument("--tracks", type=Path, default=None,
                    help="npz with t_trk: stock selected track times (required unless --train-from)")
    ap.add_argument("--bunches", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--rc", default="run2_v09_mdc2025bj")
    ap.add_argument("--pool-mode", default="randomReplace")
    ap.add_argument("--tracks-per-bunch", type=int, default=8)
    ap.add_argument("--intensity-from", type=Path, default=None)
    ap.add_argument("--save-coinc", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv=None):
    import time
    from crvfastsim import onspill, runconfig
    from . import fastmc as FM
    a = _parser().parse_args(argv)
    t0 = time.perf_counter()
    approx = FM.Approximations(pool_mode=a.pool_mode, tracks_per_bunch=a.tracks_per_bunch)
    pools = FM._pools_from_manifest(a.pools)
    rc = runconfig.get(a.rc)
    counters = runconfig.REGISTRY[a.rc].counters
    units = Units.from_env(rc.geometry(), counters)
    window = tuple(float(x) for x in rc.chain_config(jax=True).window)
    if a.train_from:
        return _train_from(a, pools, units, approx, window)
    if a.tracks is None:
        raise SystemExit("--tracks is required to apply the library")
    lib = load(a.lib)
    t_setup = time.perf_counter() - t0
    rng = np.random.default_rng(a.seed)                 # the exact route's mixing draws, in the same order
    law = FM.StockLaw(empirical=tuple(np.load(a.intensity_from)["nprotons"].astype(np.int64).tolist())
                      if a.intensity_from else None)
    timing_all = FM.event_timing(a.bunches, rng, law)
    srng = np.random.default_rng([a.seed, 3])
    parts, t_mix, t_resp, cursor, n_steps = [], 0.0, 0.0, None, 0
    lstats = {}
    for b0 in range(0, a.bunches, a.batch):
        b1 = min(b0 + a.batch, a.bunches)
        t0 = time.perf_counter()
        steps, _, _, cursor = FM.draw(pools, b1 - b0, rng, law, approx, cursor)
        t_mix += time.perf_counter() - t0
        n_steps += len(steps["event"])
        tm = onspill.EventTiming(timing_all.keys[:b1 - b0], timing_all.mc_pbtime[b0:b1],
                                 timing_all.reco_pbtime[b0:b1], timing_all.event_length[b0:b1], law.period)
        t0 = time.perf_counter()
        c = apply(steps, tm, lib, units, srng, stats=lstats)
        t_resp += time.perf_counter() - t0
        c["ev"] = c["ev"] + b0
        parts.append(c)
    coinc = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    lad, names, coinc = FM.deadtime_ladder(coinc, a.bunches, np.load(a.tracks)["t_trk"],
                                           np.random.default_rng([a.seed, 2]), counters, approx, np.float64)
    rep = dict(route="surrogate", lib=str(a.lib), lib_config=json.loads(str(lib["config"])), bunches=a.bunches,
               seed=a.seed, rc=a.rc, steps=n_steps, coinc=int(len(coinc["ev"])),
               timing_s=dict(setup=t_setup, mix=t_mix, response=t_resp), cells_by_level=lstats.get("levels"),
               s_per_bunch=dict(mix=t_mix / a.bunches, response=t_resp / a.bunches,
                                total=(t_mix + t_resp) / a.bunches),
               coinc_per_bunch=FM.per_bunch_rates(coinc, a.bunches, names), ladder=FM._ladder_rep(lad))
    if a.save_coinc:
        a.save_coinc.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save_coinc, n=a.bunches, route="surrogate", **coinc)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=float))


def _train_from(a, pools, units, approx, window):
    """The library of a saved exact coincidence table: the steps of each batch drawn again in the exact route's order
    (same seed, batch and bunches), the table's coincidences of that batch, Collector.add, build, save."""
    from crvfastsim import onspill
    from . import fastmc as FM
    C = dict(np.load(a.train_from, allow_pickle=False))
    n = int(C.pop("n"))
    if n != a.bunches:
        raise SystemExit(f"{a.train_from} holds {n} microbunches, not --bunches {a.bunches}")
    ev = np.asarray(C["ev"], np.int64)
    rng = np.random.default_rng(a.seed)
    law = FM.StockLaw(empirical=tuple(np.load(a.intensity_from)["nprotons"].astype(np.int64).tolist())
                      if a.intensity_from else None)
    timing_all = FM.event_timing(a.bunches, rng, law)
    if a.min_group < 1:
        raise SystemExit("--min-group must be at least 1")
    cfg = SurrogateConfig(window=window, context_ns=a.context_ns, context_edges=tuple(a.context_edges),
                          context_side=a.context_side, slice_ns=a.slice_ns,
                          activity_quantiles=a.activity_quantiles, activity_scope=a.activity_scope,
                          local_activity_quantiles=a.local_activity_quantiles, min_group=a.min_group)
    collector, cursor = Collector(units, cfg), None
    for b0 in range(0, a.bunches, a.batch):
        b1 = min(b0 + a.batch, a.bunches)
        steps, _, _, cursor = FM.draw(pools, b1 - b0, rng, law, approx, cursor)
        tm = onspill.EventTiming(timing_all.keys[:b1 - b0], timing_all.mc_pbtime[b0:b1],
                                 timing_all.reco_pbtime[b0:b1], timing_all.event_length[b0:b1], law.period)
        sel = (ev >= b0) & (ev < b1)
        c = {k: (v[sel] - b0 if k == "ev" else v[sel]) for k, v in C.items() if np.ndim(v) and len(v) == len(ev)}
        collector.add(steps, tm, c)
    lib = collector.build()
    if float(lib["unexplained"]) > UNEXPLAINED_MAX:
        raise SystemExit(f"{lib['unexplained']:.1%} of the coincidences have no cell: does {a.train_from} come from "
                         "these pools, seed, --batch and intensity law?")
    save(lib, a.lib)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(route="surrogate-train", coinc=str(a.train_from), lib=str(a.lib),
                                     n_coinc=int(lib["n_coinc"]), unexplained=float(lib["unexplained"]),
                                     cells=int(len(lib["cell_key"])), config=json.loads(str(lib["config"]))),
                                indent=1))


if __name__ == "__main__":
    main()
