"""The stock CRV deadtime analysis on flat arrays: signal selection, veto rule, rungs.

Deadtime = fraction of selected signal events that a CRV coincidence vetoes. A coincidence c vetoes event e when
it passes the rule's coincidence cuts and lo < t_trk(e) - t_c < hi. t_trk is the track time at the tracker
entrance; t_c is the coincidence time field of the rule.

Per sector, an event counts once for every sector that has a vetoing coincidence in it, so sector values can sum to
more than the total. The rungs follow the stock study:
1. ``standard``: 8 PE per layer (the finder's own threshold), veto window (0, 150) ns.
2. ``start1680``: coincidences must start before 1680 ns (beam-flash gating).
3. ``qualB``: quality cutset B (PE > 180, PE / nHits > 18, duration < 69 ns, nHits >= 5).
4. ``sector_pe``: per-sector PE/cluster thresholds set from cosmic-ray veto efficiency targets (``SECTOR_PE_H``,
   the stock hierarchical-model column).

Every switchable choice the stock text leaves open (time field, window, quality mode, per-layer threshold
convention) is a field of ``VetoRule``.

All arithmetic is in the dtype passed (float32 or float64); integer bookkeeping is int64.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

QUALITY_B = dict(pe_min=180.0, pe_per_hit_min=18.0, duration_max=69.0, nhits_min=5)

# Per-sector PE/cluster thresholds of the stock study's hierarchical method (Run 2 sectors; C, D: no threshold).
SECTOR_PE_H = {"R1": 420, "R2": 300, "R3": 320, "R4": 170, "R5": 250, "R6": 490, "L1": 270, "L2": 270, "L3": 680,
               "T1": 250, "T2": 240, "T3": 490, "T4": 300, "T5": 630, "E1": 280, "U": 70}

# Stock reference values (8 PE per layer): total per rung, and per sector after rungs 1-3 and after rung 4.
STOCK_TOTAL = {"standard": 0.177, "start1680": 0.137, "qualB": 0.1183, "sector_pe": 0.01253}
STOCK_SECTOR = {
    "qualB": {"R1": 0.00079, "R2": 0.00337, "R3": 0.00003, "R4": 0.00005, "R5": 0.00013, "R6": 0.00040,
              "L1": 0.00260, "L2": 0.00153, "L3": 0.00051, "T1": 0.00018, "T2": 0.00409, "T3": 0.02131,
              "T4": 0.01597, "T5": 0.00068, "E1": 0.03628, "E2": 0.00042, "U": 0.02992},
    "sector_pe": {"R1": 0.00001, "R2": 0.00028, "R3": 0.0, "R4": 0.0, "R5": 0.00002, "R6": 0.0, "L1": 0.00046,
                  "L2": 0.00026, "L3": 0.0, "T1": 0.0, "T2": 0.00008, "T3": 0.00036, "T4": 0.00060, "T5": 0.00003,
                  "E1": 0.00729, "E2": 0.00042, "U": 0.00268},
}


@dataclass(frozen=True)
class Selection:
    """Signal-track selection of the stock deadtime study (one track per event after all cuts)."""
    trkqual_min: float = 0.2
    nactive_min: int = 20
    d0_max: float = 100.0
    maxr: tuple = (450.0, 650.0)
    tandip: tuple = (0.557735, 1.0)
    t0: tuple = (640.0, 1650.0)          # track time at the tracker entrance, ns
    t0err_max: float = 0.9
    trkpid_min: float | None = None      # stock value not stated; None: no PID cut
    trigger: bool = True                 # event passes one of the configured trigger paths
    truth_e: bool = True                 # matched MC particle is an electron
    no_upstream: bool = False            # no good upstream-going fit (pz < 0 at the tracker front, passing the
                                         # quality, hit and fit-time cuts) in the event; off by default: every
                                         # track also has an upstream-hypothesis fit, and the stock rule is unstated
    single: bool = True                  # exactly one track passes; else the first passing track


@dataclass(frozen=True)
class VetoRule:
    """How a coincidence vetoes a selected event."""
    window: tuple = (0.0, 150.0)         # lo < t_trk - t_c < hi, ns
    time_field: str = "time"             # "time" (cluster time), "tstart" or "tend"
    start_max: float | None = None       # keep coincidences with tstart < start_max
    quality: dict | None = None          # e.g. QUALITY_B
    quality_mode: str = "drop"           # "drop": failing coincidences do not veto; "event": events with a failing
                                         # coincidence leave the sample (reported as signal loss, not deadtime)
    layer_pe: float | None = None        # per-layer threshold on the k-th highest layer (k = sector's layers)
    layer_pe_mode: str = "side"          # "side": per readout side (either side passes), "sum": both sides summed
    sector_pe: dict = field(default_factory=dict)   # sector name -> PE/cluster threshold (PEs > threshold)


RUNGS = {
    "standard": VetoRule(),
    "start1680": VetoRule(start_max=1680.0),
    "qualB": VetoRule(start_max=1680.0, quality=QUALITY_B),
    "sector_pe": VetoRule(start_max=1680.0, quality=QUALITY_B, sector_pe=SECTOR_PE_H),
}


def select(tracks, events, sel=Selection()):
    """Selected events and their track times.

    tracks: dict of per-track arrays: ev (event row), pdg, mcpdg, nactive, trkqual, trkpid, d0, maxr, tandip, t_ent,
    t0err, pz_ent, has_ent. events: dict with n (number of events) and trig [n] bool.
    Returns (event rows [m] int64, t_trk [m] float64)."""
    n = int(events["n"])
    ev = np.asarray(tracks["ev"], np.int64)
    has = np.asarray(tracks["has_ent"], bool)
    pz = np.asarray(tracks["pz_ent"], float)
    good = (np.asarray(tracks["trkqual"]) > sel.trkqual_min) & (np.asarray(tracks["nactive"]) >= sel.nactive_min)
    up = has & (pz < 0) & good
    ok = has & (pz > 0) & (np.asarray(tracks["pdg"]) == 11) & good
    ok &= np.abs(np.asarray(tracks["d0"])) < sel.d0_max
    mr, td, t = np.asarray(tracks["maxr"]), np.asarray(tracks["tandip"]), np.asarray(tracks["t_ent"])
    ok &= (mr > sel.maxr[0]) & (mr < sel.maxr[1]) & (td > sel.tandip[0]) & (td < sel.tandip[1])
    ok &= (t > sel.t0[0]) & (t < sel.t0[1]) & (np.asarray(tracks["t0err"]) < sel.t0err_max)
    if sel.trkpid_min is not None:
        ok &= np.asarray(tracks["trkpid"]) > sel.trkpid_min
    if sel.truth_e:
        ok &= np.abs(np.asarray(tracks["mcpdg"])) == 11
    npass = np.bincount(ev[ok], minlength=n)
    keep = npass == 1 if sel.single else npass >= 1
    if sel.trigger:
        keep &= np.asarray(events["trig"], bool)
    if sel.no_upstream:
        keep &= np.bincount(ev[up], minlength=n) == 0
    rows = np.flatnonzero(keep)
    first = np.full(n, -1, np.int64)
    idx = np.flatnonzero(ok)
    u, i0 = np.unique(ev[idx], return_index=True)   # the first passing track of each event
    first[u] = idx[i0]
    return rows.astype(np.int64), t[first[rows]].astype(np.float64)


def _kth_highest(pe, k):
    """[n, L] layer PEs, k [n] -> k-th highest value per row (k >= 1)."""
    s = -np.sort(-pe, axis=1)
    return np.take_along_axis(s, (np.clip(k, 1, pe.shape[1]) - 1)[:, None], axis=1)[:, 0]


def coinc_pass(coinc, rule, sector_names, dtype=np.float64):
    """[ncoinc] bool: coincidences that may veto under ``rule`` (before the time window) and, separately, the ones
    that fail the quality cuts (for quality_mode "event")."""
    dt = np.dtype(dtype).type
    nc = len(coinc["ev"])
    ok = np.ones(nc, bool)
    if rule.start_max is not None:
        ok &= np.asarray(coinc["tstart"], dtype) < dt(rule.start_max)
    qfail = np.zeros(nc, bool)
    if rule.quality:
        q = rule.quality
        pe = np.asarray(coinc["pe"], dtype)
        nh = np.asarray(coinc["nhits"], np.int64)
        dur = np.asarray(coinc["tend"], dtype) - np.asarray(coinc["tstart"], dtype)
        good = (pe > dt(q["pe_min"])) & (pe / np.maximum(nh, 1).astype(dtype) > dt(q["pe_per_hit_min"]))
        good &= (dur < dt(q["duration_max"])) & (nh >= q["nhits_min"])
        qfail = ~good
        if rule.quality_mode == "drop":
            ok &= good
        elif rule.quality_mode != "event":
            raise ValueError(f"quality_mode {rule.quality_mode!r}: 'drop' or 'event'")
    if rule.layer_pe is not None:
        k = np.asarray(coinc["k"], np.int64)
        if rule.layer_pe_mode == "side":
            ps = np.asarray(coinc["pe_side"], dtype).reshape(nc, -1, 2)      # EventNtuple: index layer * 2 + side
            v = np.maximum(_kth_highest(ps[:, :, 0], k), _kth_highest(ps[:, :, 1], k))
        elif rule.layer_pe_mode == "sum":
            v = _kth_highest(np.asarray(coinc["pe_layer"], dtype), k)
        else:
            raise ValueError(f"layer_pe_mode {rule.layer_pe_mode!r}: 'side' or 'sum'")
        ok &= v >= dt(rule.layer_pe)
    if rule.sector_pe:
        thr = np.array([rule.sector_pe.get(n, 0.0) for n in sector_names], dtype)
        sec = np.asarray(coinc["sector"], np.int64)
        valid = sec >= 0
        okp = np.ones(nc, bool)
        okp[valid] = np.asarray(coinc["pe"], dtype)[valid] > thr[sec[valid]]
        ok &= okp
    return ok, qfail


def deadtime(rows, t_trk, coinc, rule, sector_names, dtype=np.float64):
    """Deadtime of ``rule`` on selected events.

    rows [m]: selected event rows (coinc["ev"] uses the same numbering); t_trk [m]: their track times.
    coinc: dict of per-coincidence arrays ev, sector (index into sector_names, -1 unknown), k, time, tstart, tend,
    pe, nhits, pe_layer [n, 4], pe_side [n, 8] (index layer * 2 + side, as EventNtuple sidePEsPerLayer).
    Returns dict(total, err, n, n_vetoed, n_removed, n_veto_coinc_unassigned, sector {name: fraction}, sector_err,
    sector_coinc_per_event). n_veto_coinc_unassigned: vetoing coincidences with sector -1 (no sector box within reach);
    they veto under every rung and skip the sector_pe threshold, so a large count flags a geometry problem."""
    dt = np.dtype(dtype).type
    ok, qfail = coinc_pass(coinc, rule, sector_names, dtype)
    n_all = int(np.max(rows) + 1) if len(rows) else 0
    n_all = max(n_all, int(np.max(coinc["ev"]) + 1) if len(coinc["ev"]) else 0)
    slot = np.full(n_all, -1, np.int64)
    slot[rows] = np.arange(len(rows))
    cev = np.asarray(coinc["ev"], np.int64)
    cs = slot[cev]
    insel = cs >= 0
    m = len(rows)
    alive = np.ones(m, bool)
    if rule.quality and rule.quality_mode == "event":
        alive[np.unique(cs[insel & qfail])] = False
    tc = np.asarray(coinc[rule.time_field], dtype)
    ttrk = np.asarray(t_trk, dtype)
    d = np.zeros(len(cev), dtype)
    d[insel] = ttrk[cs[insel]] - tc[insel]
    veto = ok & insel & (d > dt(rule.window[0])) & (d < dt(rule.window[1]))
    veto[veto] = alive[cs[veto]]                    # no index into alive when no event is selected
    vev = np.zeros(m, bool)
    vev[cs[veto]] = True
    nkeep = int(alive.sum())
    nv = int((vev & alive).sum())
    nsec = len(sector_names)
    sec = np.asarray(coinc["sector"], np.int64)
    vs = veto & (sec >= 0)
    pair = np.unique(cs[vs] * nsec + sec[vs])
    per = np.bincount(pair % nsec, minlength=nsec)
    ncs = np.bincount(sec[vs], minlength=nsec)
    tot = nv / nkeep if nkeep else float("nan")
    out = dict(total=tot, err=float(np.sqrt(tot * (1 - tot) / nkeep)) if nkeep else float("nan"), n=nkeep,
               n_vetoed=nv, n_removed=m - nkeep, n_veto_coinc_unassigned=int((veto & (sec < 0)).sum()),
               sector={}, sector_err={}, sector_coinc_per_event={})
    for s, name in enumerate(sector_names):
        f = per[s] / nkeep if nkeep else float("nan")
        out["sector"][name] = float(f)
        out["sector_err"][name] = float(np.sqrt(f * (1 - f) / nkeep)) if nkeep else float("nan")
        out["sector_coinc_per_event"][name] = float(ncs[s] / nkeep) if nkeep else float("nan")
    return out


def ladder(rows, t_trk, coinc, sector_names, rungs=None, dtype=np.float64, **override):
    """deadtime() for every rung (default RUNGS); ``override`` replaces VetoRule fields in all rungs (e.g.
    time_field="tstart", window=(0, 150))."""
    rungs = RUNGS if rungs is None else rungs
    return {name: deadtime(rows, t_trk, coinc, replace(r, **override), sector_names, dtype)
            for name, r in rungs.items()}
