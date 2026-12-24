"""W11 stages S0-S2: cosmic muons -> stop points in a free-standing stopper -> decay or capture at rest.

S0  CRY (mu2efastsim.cosmic_cry, the extracted-v04 CosmicCRY box) with the kinetic-energy cut of your choice; the
    study default is no cut (`MIN_KE_MEV` = 0: the production 50 MeV cut removes most stopping muons).
S1  the muons whose straight line from the vertex comes within `pad` of the stopper are carried through the world
    material above the tracker to the plane above the straws (trkfastsim.sim.steps.to_plane: height bands, Urban loss,
    correlated Highland to the plane; the stopper lies below that plane). From the plane a straight line in air (mean
    loss) to the stopper's bounding box, then hepsimkernels.transport.step_transport through the stopper's pieces
    (straggled loss, CSDA range-out with range straggling, Highland kinks every `step_mm`): a muon that ranges out
    stops there. The stop point is assigned to the stopper box that holds it (`geometry.Stack.locate`; a point the
    in-step range placement puts in an air gap is moved back along the track to the box it left, at most SNAP_MM).
S2  hepsimkernels.mustop.at_rest in the stop's material: mu+ decay (G4MuonDecayChannel), mu- capture or bound decay
    (G4MuonMinusCapture, G4MuonMinusBoundDecay, G4EmCaptureCascade, G4ElementSelector), as Geant4 11.3.2.

Not here (later W11 stages): the decay electron's transport (S3), tracker and calorimeter (S4, S5), the stop tag (S6),
the event selection (S7), backgrounds (S8). Material between the plane and the stopper other than air (e.g. tracker
support a shallow muon crosses before the stopper) is not counted; the stopper must lie below the plane.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd

from hepsimkernels import mustop
from hepsimkernels import transport as htr
from hepsimkernels import world as hworld
from mu2efastsim import eloss, materials
from mu2efastsim import muon_corrections as MUC
from mu2efastsim.tables import KEY, all_primary_muons
from trkfastsim.sim import steps as trk_steps

C_MM_NS = 299.792458
MIN_KE_MEV = 0.0          # CRY kinetic-energy cut for the stopper study (no cut)
STEP_MM = 2.0             # step_transport step inside the stopper (keep it below the thinnest air gap between layers)
PAD_MM = 1000.0           # pre-selection: straight line from the vertex within this of the stopper box
SNAP_MM = 5.0             # largest move back along the track to put a stop point into the box it left
SNAP_STEP_MM = 0.25


def cosmic_source(gdml, seed, min_ke_mev=MIN_KE_MEV, raw_batch=100000):
    """CRY on the extracted-v04 CosmicCRY box with the kinetic-energy cut min_ke_mev (default none)."""
    from mu2efastsim.cosmic_cry import CosmicConfig, CosmicSource
    cfg = dataclasses.replace(CosmicConfig.extracted(gdml), min_ke_mev=float(min_ke_mev))
    return CosmicSource(cfg, seed=int(seed), raw_batch=raw_batch)


def ray_box(o, d, lo, hi):
    """(t_in, t_out) of lines o + t d against the box [lo, hi]; t_in > t_out where the line misses."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ta, tb = (lo - o) / d, (hi - o) / d
    ta = np.where(np.isnan(ta), -np.inf, ta)
    tb = np.where(np.isnan(tb), np.inf, tb)
    return np.minimum(ta, tb).max(1), np.maximum(ta, tb).min(1)


def preselect(mu, stack, pad=PAD_MM):
    """Muons whose straight line from the vertex (forward only) passes within pad of the stopper's bounding box."""
    p = np.sqrt(mu.px ** 2 + mu.py ** 2 + mu.pz ** 2).to_numpy()
    o = mu[["x", "y", "z"]].to_numpy()
    d = mu[["px", "py", "pz"]].to_numpy() / p[:, None]
    lo, hi = stack.global_bbox(pad)
    t0, t1 = ray_box(o, d, lo, hi)
    return (t1 >= np.maximum(t0, 0.0)) & (d[:, 1] < 0)


class StopperWorld:
    """The stopper's pieces as a hepsimkernels world: PieceSet column with moments and the materials it holds."""

    def __init__(self, stack):
        self.stack = stack
        self.pieces = stack.pieces()
        self.set = hworld.PieceSet(self.pieces)
        self.mats = {m: materials.get(m) for m in self.set.mats}
        self.lo_box, self.hi_box, self.box_mat, self.box_row, self.box_layer, self.box_role = stack.boxes()

    def column(self, o, d, t):
        return self.set.column(o, d, t, moments=True)


def _snap(stack, pos, d):
    """Box index of each stop point; points outside every box move back along -d by up to SNAP_MM."""
    idx = stack.locate(pos)
    miss = np.flatnonzero(idx < 0)
    for k in range(1, int(SNAP_MM / SNAP_STEP_MM) + 1):
        if not len(miss):
            break
        j = stack.locate(pos[miss] - d[miss] * (k * SNAP_STEP_MM))
        ok = j >= 0
        idx[miss[ok]] = j[ok]
        pos[miss[ok]] -= d[miss[ok]] * (k * SNAP_STEP_MM)
        miss = miss[~ok]
    return idx


def range_out(sw, o, d, p, rng, step_mm=STEP_MM):
    """Muons entering the stopper's bounding box at o along d with |p| p: step_transport through the stopper's pieces.
    Returns (indices of the muons that stop in a box, stop positions [k, 3], box index [k], path in the box [k],
    number stopped in air with no box within SNAP_MM)."""
    if not len(o):
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0), 0
    lo, hi = sw.stack.global_bbox(1.0)
    max_iter = int(np.ceil(np.linalg.norm(hi - lo) / step_mm)) + 50      # the longest chord through the box
    # corrections passed explicitly (main's convention): hep-simkernels' step_transport defaults them on since 36df6b08
    segs, dist, p_end, stopped = htr.step_transport(rng, sw.column, sw.mats, o, d, p, lo, hi, step=step_mm,
                                                    max_iter=max_iter, corrections=MUC.flag())
    tr_, start, dirn, offset = segs[0].astype(int), segs[1], segs[2], segs[5]
    if not len(tr_):
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0), 0
    # step_transport drops a track whose |p| falls to 1 MeV/c without the ranged-out flag (and draws its last segment
    # on to the box exit): such a track has stopped where its travelled path ends
    s = np.flatnonzero(stopped | (p_end <= 1.0))
    last = np.r_[np.flatnonzero(np.diff(tr_)), len(tr_) - 1]     # last segment of each track (segments are ordered)
    last_of = np.full(len(o), -1)
    last_of[tr_[last]] = last
    ls = last_of[s]
    pos = start[ls] + dirn[ls] * (dist[s] - offset[ls])[:, None]
    box = _snap(sw.stack, pos, dirn[ls])
    k = box >= 0
    return s[k], pos[k], box[k], dist[s[k]], int((~k).sum())


def straw_box(geom):
    """(lo, hi) [3] of the straw panels' boxes (Mu2e frame): the footprint to_plane's near-tracker cut measures from."""
    from trkfastsim import crossings
    lo, hi = crossings.panel_boxes(geom)
    return lo.min(0), hi.max(0)


def plane_margin(stack, box, pad=PAD_MM):
    """near_margin for to_plane: FOOTPRINT_MARGIN + pad, widened until the straws' x-z footprint (box = straw_box)
    plus the margin holds the stopper's box. to_plane keeps only lines that pass within the margin of the footprint
    between its plane and the straws' bottom, so a muon through any part of the stopper is then carried. ValueError
    for a stopper reaching below the straws' bottom (lines there are not carried)."""
    lo, hi = (np.asarray(b, float) for b in box)
    slo, shi = stack.global_bbox(1.0)
    if slo[1] < lo[1]:
        raise ValueError(f"stopper bottom (y = {slo[1]:.0f} mm) below the straws' bottom (y = {lo[1]:.0f} mm): "
                         "to_plane does not carry muons there")
    need = max(lo[0] - slo[0], shi[0] - hi[0], lo[2] - slo[2], shi[2] - hi[2], 0.0)
    return max(trk_steps.FOOTPRINT_MARGIN + pad, need + 1.0)


def stop_points(gen, stack, geom, world, rng, step_mm=STEP_MM, pad=PAD_MM, sliced_msc=True, sw=None):
    """S1. gen: CRY gen table (one row per particle). Returns (stops DataFrame, counts dict).

    stops: one row per muon that ranges out in a stopper box: KEY, mukey, pdg, charge, stop position (x, y, z), box
    index, material, row, layer, role, |p| at the plane and at the stopper entry, generated time t0 and stop time t
    [ns]: t0 + the flight time to the plane above the straws integrated over the world bands (to_plane's history) + the
    path from the plane to the stop at the muon's speed at the plane. counts: muons generated, pre-selected, alive at
    the plane, reaching the stopper box, stopped, stopped in air (no box within SNAP_MM: kept out of stops)."""
    sw = sw or StopperWorld(stack)
    allmu = all_primary_muons(gen)
    sel = preselect(allmu, stack, pad)
    counts = {"muons": len(allmu), "preselected": int(sel.sum())}
    if not sel.any():
        return pd.DataFrame(), {**counts, "alive": 0, "entered": 0, "stopped": 0, "stopped_air": 0}
    sub = allmu.loc[sel].reset_index(drop=True)
    y_pl = trk_steps.plane_y(geom)
    if stack.global_bbox()[1][1] >= y_pl:
        raise ValueError(f"stopper top above the stage C plane (y = {y_pl:.0f} mm): not supported")
    mu, o, d, p, L, alive = trk_steps.to_plane(sub, geom, rng, world, sliced_msc=sliced_msc,
                                               near_margin=plane_margin(stack, straw_box(geom), pad), history=True)
    t_world = (trk_steps.to_plane.last_history or {}).get("t_world", np.full(len(L), np.nan))
    mu = mu.reset_index(drop=True)
    mu["mukey"] = sub["mukey"].to_numpy()          # keys of the full event (to_plane renumbers within the subset)
    counts["alive"] = int(alive.sum())
    lo, hi = stack.global_bbox(1.0)
    t0, t1 = ray_box(o, d, lo, hi)
    hit = alive & (t1 > np.maximum(t0, 0.0))
    tin = np.where(hit, np.maximum(t0, 0.0), 0.0)
    a = np.flatnonzero(hit)
    counts["entered"] = int(len(a))
    if not len(a):
        return pd.DataFrame(), {**counts, "stopped": 0, "stopped_air": 0}
    o_in = o[a] + d[a] * tin[a, None]
    p_in = htr._p_after(p[a], eloss.dedx_restricted(materials.AIR, np.maximum(p[a], 1.0), 1e9,
                                                    corrections=MUC.flag()) * tin[a])
    live = p_in > 1.0
    a, o_in, p_in = a[live], o_in[live], p_in[live]
    s, pos, box, dist, n_air = range_out(sw, o_in, d[a], p_in, rng, step_mm)
    counts["stopped"] = int(len(s) + n_air)
    counts["stopped_air"] = int(n_air)
    m = a[s]
    beta = p[m] / np.sqrt(p[m] ** 2 + eloss.MMU ** 2)
    below = (tin[m] + dist) / (beta * C_MM_NS)              # ns, plane -> stop at beta at the plane (slow end < 1 ns)
    tw = t_world[m]
    flight = np.where(np.isfinite(tw), tw, L[m] / (beta * C_MM_NS)) + below
    out = mu.loc[m, KEY + ["mukey", "pdg", "t"]].reset_index(drop=True).rename(columns={"t": "t0"})
    out["charge"] = np.where(out.pdg.to_numpy() < 0, 1, -1)    # pdg 13 = mu-, -13 = mu+
    out[["x", "y", "z"]] = pos
    out["box"] = box
    out["material"] = sw.box_mat[box]
    out["row"] = sw.box_row[box]
    out["layer"] = sw.box_layer[box]
    out["role"] = sw.box_role[box]
    out["p_plane"] = p[m]
    out["p_entry"] = p_in[s]
    out["t"] = out.t0.to_numpy() + flight
    return out, counts


def at_rest(stops, rng):
    """S2: decay or capture of each stopped muon in its material (hepsimkernels.mustop.at_rest). Adds decay_dt [ns
    after the stop], e_pdg (-11 e+, 11 e-, 0 captured), e_T [MeV], e_dir (ex, ey, ez), cap_Z, cap_A."""
    out = stops.copy()
    n = len(out)
    dt, pdg, T = np.zeros(n), np.zeros(n, int), np.zeros(n)
    dirn, Z, A = np.zeros((n, 3)), np.zeros(n, int), np.zeros(n, int)
    for name, idx in out.groupby("material").indices.items():
        r = mustop.at_rest(rng, out.charge.to_numpy()[idx], materials.get(name))
        dt[idx], pdg[idx], T[idx], dirn[idx], Z[idx], A[idx] = r.time, r.pdg, r.T, r.direction, r.Z, r.A
    out["decay_dt"], out["e_pdg"], out["e_T"] = dt, pdg, T
    out[["ex", "ey", "ez"]] = dirn
    out["cap_Z"], out["cap_A"] = Z, A
    return out


def run_batch(source, stack, geom, world, rng, events, sw=None, first_event=1, **kw):
    """S0-S2 for `events` accepted CRY events numbered from first_event (give each batch of a run its own range, so
    (run, subrun, event) stays unique): (stops with decays, counts with live_seconds and timings)."""
    t = time.perf_counter()
    gen, _, receipt = source.generate(int(events), first_event=int(first_event))
    t_gen = time.perf_counter() - t
    t = time.perf_counter()
    stops, counts = stop_points(gen, stack, geom, world, rng, sw=sw, **kw)
    t_s1 = time.perf_counter() - t
    t = time.perf_counter()
    if len(stops):
        stops = at_rest(stops, rng)
    t_s2 = time.perf_counter() - t
    counts.update(events=int(events), live_seconds=float(receipt["live_seconds"]),
                  seconds={"s0": t_gen, "s1": t_s1, "s2": t_s2})
    return stops, counts
