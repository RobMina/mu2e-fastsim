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
PAD_MM = 3000.0           # pre-selection: straight line from the vertex within this of the stopper box
SNAP_MM = 5.0             # largest move back along the track to put a stop point into the box it left
SNAP_STEP_MM = 0.25


GENERATORS = ("cry", "cosmicmu")


def cosmic_source(gdml, seed, min_ke_mev=MIN_KE_MEV, raw_batch=100000, gen="cry"):
    """The S0 source on the extracted-v04 CosmicCRY box with the kinetic-energy cut min_ke_mev (default none):
    gen "cry" = CRY showers (mu2efastsim.cosmic_cry), "cosmicmu" = single muons from the EcoMug sea-level flux
    (mu2efastsim.cosmic_mu, on the CPU here; it needs min_ke_mev > 0). Both give the same generate() contract; for
    cosmicmu an event is one accepted muon."""
    from mu2efastsim.cosmic_cry import CosmicConfig, CosmicSource
    cfg = dataclasses.replace(CosmicConfig.extracted(gdml), min_ke_mev=float(min_ke_mev))
    if gen == "cosmicmu":
        from mu2efastsim.cosmic_mu import CosmicMuSource
        return CosmicMuSource(cfg, seed=int(seed), require_gpu=False)
    if gen != "cry":
        raise ValueError(f"unknown generator {gen!r} (one of {GENERATORS})")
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


def line_pad(mu, stack, top=1e5, tol=0.1):
    """Per muon: the smallest pad (mm, to within `tol` above) for which `preselect` keeps it, i.e. how far its
    straight line from the vertex (forward, downward only) misses the stopper's bounding box, each side widened alike
    (0 for a line through the box, inf for an upward line or one that misses even at `top`). A run at a wider pad
    (multi --pad) measures a narrower pad's loss as the share of its stops with pre_pad_mm above the narrower pad."""
    p = np.sqrt(mu.px ** 2 + mu.py ** 2 + mu.pz ** 2).to_numpy()
    o = mu[["x", "y", "z"]].to_numpy()
    d = mu[["px", "py", "pz"]].to_numpy() / p[:, None]
    lo0, hi0 = stack.global_bbox(0.0)

    def keeps(pad):
        t0, t1 = ray_box(o, d, lo0 - pad[:, None], hi0 + pad[:, None])
        return (t1 >= np.maximum(t0, 0.0)) & (d[:, 1] < 0)
    a, b = np.zeros(len(o)), np.full(len(o), float(top))
    ok = keeps(b)
    inside = keeps(a)
    while (b - a).max(initial=0.0) > tol:
        mid = 0.5 * (a + b)
        k = keeps(mid)
        b, a = np.where(k, mid, b), np.where(k, a, mid)
    return np.where(inside, 0.0, np.where(ok, b, np.inf))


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


def range_out(sw, o, d, p, rng, step_mm=STEP_MM, return_segments=False, counts=None):
    """Muons entering the stopper's bounding box at o along d with |p| p: step_transport through the stopper's pieces.
    Returns (indices of the muons that stop in a box, stop positions [k, 3], box index [k], path in the box [k],
    number stopped in air with no box within SNAP_MM); with return_segments also (step_transport's segments, path
    travelled per muon [n], unfinished mask [n]) for box_crossings. A muon still inside the box after max_iter steps
    (step_transport's unfinished="return") is not a stop: it is dropped and counted in counts["unfinished"] when a
    dict is given, so one track cannot abort a batch; its segments end where it was left."""
    empty = (np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0), 0)
    no_segs = ((np.zeros(0),) * 6, np.zeros(len(o)), np.zeros(len(o), bool))
    if not len(o):
        return empty + no_segs if return_segments else empty
    lo, hi = sw.stack.global_bbox(1.0)
    max_iter = int(np.ceil(np.linalg.norm(hi - lo) / step_mm)) + 50      # the longest chord through the box
    # corrections passed explicitly (main's convention): hep-simkernels' step_transport defaults them on since 36df6b08
    segs, dist, p_end, stopped, unfinished = htr.step_transport(rng, sw.column, sw.mats, o, d, p, lo, hi,
                                                                step=step_mm, max_iter=max_iter,
                                                                corrections=MUC.flag(), unfinished="return")
    if counts is not None:
        counts["unfinished"] = counts.get("unfinished", 0) + int(unfinished.sum())
    tr_, start, dirn, offset = segs[0].astype(int), segs[1], segs[2], segs[5]
    extra = (segs, dist, unfinished) if return_segments else ()
    if not len(tr_):
        return empty + extra
    # step_transport drops a track whose |p| falls to 1 MeV/c without the ranged-out flag (and draws its last segment
    # on to the box exit): such a track has stopped where its travelled path ends
    s = np.flatnonzero((stopped | (p_end <= 1.0)) & ~unfinished)
    last = np.r_[np.flatnonzero(np.diff(tr_)), len(tr_) - 1]     # last segment of each track (segments are ordered)
    last_of = np.full(len(o), -1)
    last_of[tr_[last]] = last
    ls = last_of[s]
    pos = start[ls] + dirn[ls] * (dist[s] - offset[ls])[:, None]
    box = _snap(sw.stack, pos, dirn[ls])
    k = box >= 0
    return (s[k], pos[k], box[k], dist[s[k]], int((~k).sum())) + extra


def box_crossings(sw, segs, dist, chunk=20000):
    """Path of each track in each stopper box, from step_transport's segments (each cut at the track's travelled
    path, so a stopped track ends at its stop). Returns a DataFrame, one row per (track, box) with a path > 0:
    track, box, path_mm, s_in_mm (path from the stopper entry to the first point in the box), p_mev (|p| at the start
    of that segment), u_mm, v_mm, w_mm (that point in the stack frame: u along the layer's length, v across the row,
    w through the layers; for bar segmentation and light attenuation in the tag), v_out_mm (v where the track leaves
    the box or stops: the tag splits the path among the bars between v_mm and v_out_mm)."""
    cols = ["track", "box", "path_mm", "s_in_mm", "p_mev", "u_mm", "v_mm", "w_mm", "v_out_mm"]
    tr_ = np.asarray(segs[0]).astype(int)
    if not len(tr_):
        return pd.DataFrame({c: np.zeros(0, int if c in ("track", "box") else float) for c in cols})
    start, dirn, length, p_seg, offset = (np.asarray(x, float) for x in segs[1:6])
    length = np.clip(np.minimum(length, dist[tr_] - offset), 0.0, None)
    lo, hi = sw.lo_box, sw.hi_box
    rows = []
    for c0 in range(0, len(tr_), chunk):
        sl = slice(c0, c0 + chunk)
        xl, ul = sw.stack.local(start[sl], dirn[sl])
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (lo[None] - xl[:, None]) / ul[:, None]
            tb = (hi[None] - xl[:, None]) / ul[:, None]
        inside = (xl[:, None] >= lo[None]) & (xl[:, None] <= hi[None])          # parallel to a face: inside or never
        par = ul[:, None] == 0.0
        ta = np.where(par, np.where(inside, -np.inf, np.inf), ta)
        tb = np.where(par, np.where(inside, np.inf, -np.inf), tb)
        t0 = np.maximum(np.minimum(ta, tb).max(-1), 0.0)
        t1 = np.minimum(np.maximum(ta, tb).min(-1), length[sl, None])
        si, bi = np.nonzero(t1 > t0)
        if not len(si):
            continue
        a = t0[si, bi]
        pt = xl[si] + ul[si] * a[:, None]
        v_out = xl[si, 1] + ul[si, 1] * t1[si, bi]
        rows.append(pd.DataFrame({"track": tr_[sl][si], "box": bi, "path_mm": t1[si, bi] - a,
                                  "s_in_mm": offset[sl][si] + a, "p_mev": p_seg[sl][si],
                                  "u_mm": pt[:, 0], "v_mm": pt[:, 1], "w_mm": pt[:, 2], "v_out_mm": v_out}))
    if not rows:
        return pd.DataFrame({c: np.zeros(0, int if c in ("track", "box") else float) for c in cols})
    df = pd.concat(rows, ignore_index=True).sort_values(["track", "box", "s_in_mm"], kind="stable")
    grp = df.groupby(["track", "box"], sort=False)
    first = grp.first().reset_index()
    first["path_mm"] = grp.path_mm.sum().to_numpy()
    first["v_out_mm"] = grp.v_out_mm.last().to_numpy()
    return first[cols].reset_index(drop=True)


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



def to_plane_states(gen, stacks, geom, world, rng, pad=PAD_MM, sliced_msc=True):
    """S1, shared part: the primary muons that pass within pad of any of the stoppers, carried once through the world
    material to the plane above the straws (trkfastsim to_plane, history on). The result feeds stops_in for each
    stack; each stack keeps only its own pre-selected muons, so its stops follow the same distribution as a run on that
    stack alone (not the same draws: the shared rng is used for every stack's muons)."""
    allmu = all_primary_muons(gen)
    masks = [preselect(allmu, s, pad) for s in stacks]
    sel = np.logical_or.reduce(masks) if masks else np.zeros(len(allmu), bool)
    out = {"muons": len(allmu), "preselected": [int(m.sum()) for m in masks]}
    if not sel.any():
        return {**out, "mu": None}
    sub = allmu.loc[sel].reset_index(drop=True)
    y_pl = trk_steps.plane_y(geom)
    for s in stacks:
        if s.global_bbox()[1][1] >= y_pl:
            raise ValueError(f"stopper top above the stage C plane (y = {y_pl:.0f} mm): not supported")
    box = straw_box(geom)
    margin = max(plane_margin(s, box, pad) for s in stacks)
    mu, o, d, p, L, alive = trk_steps.to_plane(sub, geom, rng, world, sliced_msc=sliced_msc, near_margin=margin,
                                               history=True)
    t_world = (trk_steps.to_plane.last_history or {}).get("t_world", np.full(len(L), np.nan))
    mu = mu.reset_index(drop=True)
    mu["mukey"] = sub["mukey"].to_numpy()          # keys of the full event (to_plane renumbers within the subset)
    return {**out, "mu": mu, "o": o, "d": d, "p": p, "L": L, "alive": alive, "t_world": t_world,
            "mine": [m[sel] for m in masks], "pre_pad": [line_pad(sub, s) for s in stacks]}


def stops_in(ps, k, stack, rng, step_mm=STEP_MM, sw=None, record=False):
    """S1, per stack: stack number k of to_plane_states(ps) from the plane to its stops. Returns (stops, counts) as
    stop_points, and with record also (entered, crossings): every muon that enters the stack's box (KEY, mukey, pdg,
    t0, t_entry [ns], p_plane, p_entry, stopped, stop box, unfinished) and its path in each box (box_crossings, with KEY, mukey and
    the entry time t_ns [ns] at the muon's speed at the plane)."""
    sw = sw or StopperWorld(stack)
    counts = {"muons": ps["muons"], "preselected": ps["preselected"][k]}
    none = (pd.DataFrame(), pd.DataFrame()) if record else ()
    if ps["mu"] is None or not counts["preselected"]:
        return (pd.DataFrame(), {**counts, "alive": 0, "entered": 0, "stopped": 0, "stopped_air": 0,
                                 "unfinished": 0}) + none
    mu, o, d, p, L, t_world = ps["mu"], ps["o"], ps["d"], ps["p"], ps["L"], ps["t_world"]
    alive = ps["alive"] & ps["mine"][k]
    counts["alive"] = int(alive.sum())
    lo, hi = stack.global_bbox(1.0)
    t0, t1 = ray_box(o, d, lo, hi)
    hit = alive & (t1 > np.maximum(t0, 0.0))
    tin = np.where(hit, np.maximum(t0, 0.0), 0.0)
    a = np.flatnonzero(hit)
    counts["entered"] = int(len(a))
    if not len(a):
        return (pd.DataFrame(), {**counts, "stopped": 0, "stopped_air": 0, "unfinished": 0}) + none
    o_in = o[a] + d[a] * tin[a, None]
    p_in = htr._p_after(p[a], eloss.dedx_restricted(materials.AIR, np.maximum(p[a], 1.0), 1e9,
                                                    corrections=MUC.flag()) * tin[a])
    live = p_in > 1.0
    a, o_in, p_in = a[live], o_in[live], p_in[live]
    counts["unfinished"] = 0
    r = range_out(sw, o_in, d[a], p_in, rng, step_mm, return_segments=record, counts=counts)
    s, pos, box, dist, n_air = r[:5]
    counts["stopped"] = int(len(s) + n_air)
    counts["stopped_air"] = int(n_air)
    beta_all = p / np.sqrt(p ** 2 + eloss.MMU ** 2)
    t_plane = mu.t.to_numpy() + np.where(np.isfinite(t_world), t_world, L / (beta_all * C_MM_NS))   # ns at the plane
    m = a[s]
    beta = beta_all[m]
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
    out["pre_pad_mm"] = ps["pre_pad"][k][m] if "pre_pad" in ps else np.nan   # how far the generated line misses
    out["t"] = t_plane[m] + (tin[m] + dist) / (beta * C_MM_NS)   # plane -> stop at beta at the plane (slow end < 1 ns)
    if not record:
        return out, counts
    segs, dist_all, unf = r[5], r[6], r[7]
    ent = mu.loc[a, KEY + ["mukey", "pdg", "t"]].reset_index(drop=True).rename(columns={"t": "t0"})
    ent["t_entry"] = t_plane[a] + tin[a] / (beta_all[a] * C_MM_NS)
    ent["p_plane"] = p[a]
    ent["p_entry"] = p_in
    ent["stopped"] = False
    ent.loc[s, "stopped"] = True
    ent["stop_box"] = -1
    ent.loc[s, "stop_box"] = box
    ent["unfinished"] = np.asarray(unf, bool)        # left inside the box at the step cap: path cut short, never tagged
    cr = box_crossings(sw, segs, dist_all)
    j = cr.track.to_numpy()
    cr = pd.concat([ent.loc[j, KEY + ["mukey"]].reset_index(drop=True), cr.drop(columns="track")], axis=1)
    cr["t_ns"] = ent.t_entry.to_numpy()[j] + cr.s_in_mm.to_numpy() / (beta_all[a][j] * C_MM_NS)
    return out, counts, ent, cr


def stop_points(gen, stack, geom, world, rng, step_mm=STEP_MM, pad=PAD_MM, sliced_msc=True, sw=None):
    """S1. gen: CRY gen table (one row per particle). Returns (stops DataFrame, counts dict).

    stops: one row per muon that ranges out in a stopper box: KEY, mukey, pdg, charge, stop position (x, y, z), box
    index, material, row, layer, role, |p| at the plane and at the stopper entry, generated time t0 and stop time t
    [ns]: t0 + the flight time to the plane above the straws integrated over the world bands (to_plane's history) + the
    path from the plane to the stop at the muon's speed at the plane. counts: muons generated, pre-selected, alive at
    the plane, reaching the stopper box, stopped, stopped in air (no box within SNAP_MM: kept out of stops), unfinished
    (still inside the box after range_out's step limit: kept out of stops)."""
    ps = to_plane_states(gen, [stack], geom, world, rng, pad=pad, sliced_msc=sliced_msc)
    return stops_in(ps, 0, stack, rng, step_mm, sw=sw)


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


def run_batch_multi(source, stacks, geom, world, rng, events, sws=None, first_event=1, subrun=1, record=False,
                    step_mm=STEP_MM, pad=PAD_MM, sliced_msc=True):
    """S0-S2 for several stoppers on one CRY sample: CRY and the world transport to the plane are done once, the
    range-out and the decays per stack (each stack sees the muons a run on it alone would, in distribution). Events
    are numbered from first_event in `subrun` (give each job its own subrun, so (run, subrun, event) stays unique
    across jobs).
    Returns one (stops, counts[, entered, crossings]) per stack, as run_batch (record: stops_in's tables)."""
    t = time.perf_counter()
    gen, _, receipt = source.generate(int(events), subrun=int(subrun), first_event=int(first_event))
    t_gen = time.perf_counter() - t
    t = time.perf_counter()
    ps = to_plane_states(gen, stacks, geom, world, rng, pad=pad, sliced_msc=sliced_msc)
    t_plane = time.perf_counter() - t
    out = []
    for k, stack in enumerate(stacks):
        t = time.perf_counter()
        r = stops_in(ps, k, stack, rng, step_mm, sw=sws[k] if sws else None, record=record)
        t_s1 = time.perf_counter() - t
        t = time.perf_counter()
        stops = at_rest(r[0], rng) if len(r[0]) else r[0]
        t_s2 = time.perf_counter() - t
        counts = dict(r[1])
        counts.update(events=int(events), live_seconds=float(receipt["live_seconds"]),
                      seconds={"s0": t_gen, "s1_shared": t_plane, "s1": t_s1, "s2": t_s2})
        out.append((stops, counts) + tuple(r[2:]))
    return out
