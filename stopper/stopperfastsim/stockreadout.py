"""W11 S6 delayed module pulse through the stock CRV readout (P3 step C): readout.py's counter steps run through
crvfastsim's port of the stock Offline CRV chain (CrvPhotons -> CrvSiPMCharges -> CrvWaveforms -> CrvRecoPulses ->
CrvCoincidenceFinder), in place of the energy cut on the counters (tag.delayed_pulses, capture.capture_pulses).

The stopper's counter bars (the tag rule's roles, bars of rule.bar_width_mm across v) become one stock sector, R3 by
default: the stock Run 2 module whose counters are 1045 mm long (Offline crv_counters_v10; CRVResponse prolog_v12:
LookupTable_1045_1, reflector -1, 30,482 photons/MeV, yield scale 0.84; CRVReco prolog_v12 R3 coincidence cuts),
taken from crvfastsim's run2_v10 configuration. The geometry is built in the stack frame (u along the bars, v across
them, w through the layers), so the steps need no change of frame. Layers are the rule's roles in order, counters the
bars across v.

Each decay or capture is its own readout event, its steps placed at T_REF_NS + their time from the decay or capture.
Per event: `pulse` (a reconstructed pulse in any counter at or after T_REF_NS - EARLY_NS), the first such pulse's
delay from the decay or capture (`pulse_dt_ns`) and PE, and the same for the first coincidence cluster (`coinc`,
`coinc_dt_ns`). Visible energy: Birks-quenched (electron steps: G4EmSaturation's form with polystyrene's kB; Geant4
steps: g4mucap's edep_q). Approximations: readout.py's (stock_readout_steps); the module alone (no other counters'
pulses, no CRV conditions beyond the nominal ones: every channel live, no photon-yield deviations, no time offsets).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

T_REF_NS = 500.0      # where a decay or capture sits in its readout event
EARLY_NS = 50.0       # pulses from this much before T_REF_NS count (the readout's own delays are positive)
TOL_MM = 1.0          # stopper bar vs lookup-table bar, per half size
OUT_COLS = ["stop", "pulse", "pulse_dt_ns", "pulse_pe", "coinc", "coinc_dt_ns", "n_pulses"]


@dataclass
class Readout:
    geom: object
    counters: dict
    index: dict            # (box, bar) -> geometry bar
    cfg: object
    cond: object
    tables: dict
    pmap: object
    sector: str


def module_geometry(sw, rule, sector="R3"):
    """(CRVGeometry, counters dict, {(box, bar): bar index}) of the rule's counter bars, one module of `sector`."""
    from crvfastsim.geometry import CRVGeometry
    if rule.bar_width_mm is None:
        raise ValueError("the stock readout needs bars (rule.bar_width_mm)")
    w = float(rule.bar_width_mm)
    rows, nb_max = [], 0
    for li, role in enumerate(rule.roles):
        boxes = np.flatnonzero(sw.box_role == role)
        if len(boxes) != 1:
            raise ValueError(f"role {role!r}: the stock readout needs exactly one counter box per role")
        box = int(boxes[0])
        lo, hi = sw.lo_box[box], sw.hi_box[box]
        nb = max(int(np.ceil((hi[1] - lo[1]) / w - 1e-9)), 1)
        nb_max = max(nb_max, nb)
        for b in range(nb):
            v0, v1 = lo[1] + b * w, min(lo[1] + (b + 1) * w, hi[1])
            rows.append((box, b, li, [0.5 * (lo[0] + hi[0]), 0.5 * (v0 + v1), 0.5 * (lo[2] + hi[2])],
                         [0.5 * (hi[0] - lo[0]), 0.5 * (v1 - v0), 0.5 * (hi[2] - lo[2])]))
    n = len(rows)
    geom = CRVGeometry([sector], np.zeros(n, np.int64), np.zeros(n, np.int64),
                       np.array([r[2] for r in rows], np.int64), np.array([r[1] for r in rows], np.int64),
                       np.array([r[3] for r in rows], float), np.array([r[4] for r in rows], float),
                       np.tile(np.array([2, 1, 0], np.int64), (n, 1)))    # (thickness, width, length) = (w, v, u)
    counters = {"crs.sectorNames": [sector], f"crs.sectorType{sector}": 1, f"crs.precedingSectorFor{sector}": -1,
                f"crs.nModules{sector}": 1, f"crs.nCountersPerModule{sector}": nb_max,
                f"crs.sipmsAtSide0{sector}": False, f"crs.sipmsAtSide1{sector}": True}
    return geom, counters, {(r[0], r[1]): i for i, r in enumerate(rows)}


def make(sw, rule, lookup_dir=None, offline_model="v13_52_00", sector="R3", window_ns=26000.0, jax=False,
         photon_map=None):
    """Readout of the stopper's counters: run2_v10's stock settings for `sector`, the digitisation window
    [0, window_ns], `offline_model` (crvfastsim.runconfig.OFFLINE_MODELS); the lookup table and photonMap.root from
    `lookup_dir` (default crvfastsim's: $CRVFS_LOOKUP_DIR or the cvmfs CRVConditions/v6_0)."""
    import dataclasses
    import os

    from crvfastsim import runconfig
    from crvfastsim.response import lookup
    from crvfastsim.response import sipm as SI
    rc = dataclasses.replace(runconfig.get("run2_v10", window=(0.0, float(window_ns))), offline_model=offline_model,
                             sectors={sector: runconfig.RUN2_SECTORS[sector]},
                             cuts={sector: runconfig.RUN2_CUTS[sector]})
    geom, counters, index = module_geometry(sw, rule, sector)
    cfg = rc.chain_config(jax=jax)
    tables = {t: lookup.load(t, lookup_dir) for t in sorted({s.table for s in cfg.response.sectors.values()})}
    L = tables[cfg.response.sectors[sector].table]
    # the photon tables carry their own bar: the stopper's bars must be that bar (full bars; a narrower last bar of a
    # layer that is not a whole number of bars wide is allowed), or steps would light the wrong places or none
    from crvfastsim.geometry import half_local
    half = half_local(geom)                                    # (thickness, width, length)
    want = np.array([L.half_thickness, L.half_width, L.half_length])
    over = np.abs(half - want)
    over[:, 1] = half[:, 1] - want[1]                          # width: a narrower last bar is allowed
    bad = (over > TOL_MM).any(axis=1)
    if bad.any():
        raise ValueError(f"stopper bars (half sizes {np.unique(half[bad].round(2), axis=0)[:3].tolist()}) are not "
                         f"the {L.name} bar (half thickness, width, length {want.round(2).tolist()})")
    if photon_map is None:
        photon_map = os.path.join(lookup_dir or lookup.lookup_dir(), "photonMap.root")
    pmap = SI.photon_map(photon_map)
    return Readout(geom, counters, index, cfg, runconfig.nominal_conditions(geom), tables, pmap, sector)


def visible(steps):
    """Visible energy [MeV] per step: edep_q where the steps carry it (Geant4), else Birks on the raw deposit."""
    from mu2efastsim import eloss, materials
    if "edep_q" in steps:
        return steps["edep_q"].to_numpy(float)
    return eloss.birks(materials.POLYSTYRENE, steps["edep"].to_numpy(float), steps["len"].to_numpy(float))


def module_pulses(steps, ro, rng, stops=None):
    """Per readout event (`stop` of readout.STEP_COLS steps): the stock module pulse and coincidence. `stops`: every
    stop to report (default those with steps; stops without steps get no pulse). Returns a DataFrame of OUT_COLS."""
    from crvfastsim import chain
    stops = np.unique(steps["stop"].to_numpy(np.int64)) if stops is None else np.asarray(stops, np.int64)
    out = pd.DataFrame({"stop": stops, "pulse": False, "pulse_dt_ns": np.nan, "pulse_pe": np.nan, "coinc": False,
                        "coinc_dt_ns": np.nan, "n_pulses": 0})
    if not len(steps):
        return out
    ev_of = {int(s): i for i, s in enumerate(stops)}
    if len(stops) >= 1 << 20:
        raise ValueError("at most 2^20 - 1 readout events per call")
    key = np.array([ev_of[int(s)] for s in steps["stop"].to_numpy(np.int64)], np.int64)
    bar = np.array([ro.index[(int(b), int(k))] for b, k in zip(steps["box"].to_numpy(), steps["bar"].to_numpy())],
                   np.int64)
    st = pd.DataFrame({"subrun": 0, "event": key, "bar": bar, "edep": visible(steps),
                       "t0": T_REF_NS + steps["t0"].to_numpy(float), "t1": T_REF_NS + steps["t1"].to_numpy(float)})
    for c in ("x0", "y0", "z0", "x1", "y1", "z1", "px0", "py0", "pz0", "p1", "len"):
        st[c] = steps[c].to_numpy(float)
    keep = (st["edep"].to_numpy() > 0) & (st["t0"].to_numpy() < ro.cfg.window[1])
    st, pdg = st[keep].reset_index(drop=True), steps["pdg"].to_numpy(np.int64)[keep]
    if not len(st):
        return out
    Q = chain.charges(st, None, ro.geom, ro.cond, ro.cfg, rng, tabs=ro.tables, pmap=ro.pmap, pdg=pdg)
    D = chain.digis(Q, ro.cond, ro.cfg, rng)
    W = chain.reco_waveforms(D, ro.cond)
    outs, _ = chain.clusters(W, ro.cond, ro.geom, ro.counters, ro.cfg, detail=True, rng=rng)
    res = outs[0] if isinstance(outs, (list, tuple)) else outs
    p = res.get("pulses", {})
    if len(p.get("ev", [])):
        pf = pd.DataFrame({"ev": np.asarray(p["ev"], np.int64) & ((1 << 20) - 1),
                           "time": np.asarray(p["time"], float), "pe": np.asarray(p["pe"], float)})
        pf = pf[pf["time"].to_numpy() >= T_REF_NS - EARLY_NS]
        n = pf.groupby("ev").size()
        first = pf.sort_values(["ev", "time"], kind="stable").drop_duplicates("ev").set_index("ev")
        out.loc[first.index, "pulse"] = True
        out.loc[first.index, "pulse_dt_ns"] = first["time"].to_numpy() - T_REF_NS
        out.loc[first.index, "pulse_pe"] = first["pe"].to_numpy()
        out.loc[n.index, "n_pulses"] = n.to_numpy()
    if len(res.get("cl_event", [])):
        cf = pd.DataFrame({"ev": np.asarray(res["cl_event"], np.int64) & ((1 << 20) - 1),
                           "time": np.asarray(res["cl_start"], float)})
        cf = cf[cf["time"].to_numpy() >= T_REF_NS - EARLY_NS]
        first = cf.sort_values(["ev", "time"], kind="stable").drop_duplicates("ev").set_index("ev")
        out.loc[first.index, "coinc"] = True
        out.loc[first.index, "coinc_dt_ns"] = first["time"].to_numpy() - T_REF_NS
    return out


CHUNK_EVENTS = 20000   # captures per readout call


def capture_pulses(events, steps_path, sw, rule, ro, rng, reading="pulse"):
    """Per Geant4 capture (kind 1) of a g4mucap run with steps=1, as capture.capture_pulses: pulse (the stock module
    pulse of `reading`, "pulse" or "coinc"), offset_ns (its delay from the capture), pulse_edep (here its PE), plus
    both readings' flags. Steps before the capture (the muonic cascade's, at the stop) are not read out, as
    capture.capture_pulses drops their deposits."""
    from . import capture as CP
    from . import readout as RO
    cap = events[events["kind"].to_numpy() == 1]
    out = cap[["event", "src_row", "layer", "material", "t_cap"]].reset_index(drop=True)
    st = RO.g4_steps(steps_path, sw, rule, events)
    st = st[st["t0"].to_numpy(float) >= -CP.EARLY_NS]
    ev = out["event"].to_numpy(np.int64)
    parts = []
    for i in range(0, len(ev), CHUNK_EVENTS):
        e = ev[i:i + CHUNK_EVENTS]
        parts.append(module_pulses(st[np.isin(st["stop"].to_numpy(), e)], ro, rng, stops=e))
    r = (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=OUT_COLS)).set_index("stop")
    r = r.reindex(ev)
    sp, sc = r["pulse"].fillna(False).to_numpy(bool), r["coinc"].fillna(False).to_numpy(bool)
    hit = sp if reading == "pulse" else sc
    dt = r["pulse_dt_ns"].to_numpy(float) if reading == "pulse" else r["coinc_dt_ns"].to_numpy(float)
    out["pulse"] = hit
    out["offset_ns"] = np.where(hit, dt, np.nan)
    out["pulse_edep"] = np.where(sp, r["pulse_pe"].to_numpy(float), 0.0)
    out["stock_pulse"], out["stock_coinc"] = sp, sc
    return out
