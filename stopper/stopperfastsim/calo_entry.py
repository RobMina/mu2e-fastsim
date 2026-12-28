"""W11 stage S5: the decay electron from the tracker envelope to the calorimeter disks, field off, the coverage of
the W7 per-entrant shower library for these entrants, and the W7 device chain from those entrants to clusters.

From S3b's final state (status 0: the electron left the tracker envelope) the electron goes straight to its first
entry into a disk envelope, in the library's own geometry (calofastsim.showers.entrants): the front face (the front
virtual detector of the disk, radius between the envelope's inner and outer radius, moving along the disk axis) or
the inner edge (the envelope's inner radius, moving outward, between the front and back virtual detectors' planes,
as Offline's inner-edge virtual detector spans the disk only, and inside the library's inner-depth bins). The
air on the way loses energy by the given loss (fieldsteps.electron_loss by default) with no scattering. The result
is the entrant table of calofastsim.entrant_chain.entrants_batch (disk-frame position and momentum).

Coverage: the library was built from conversion electrons (~100 MeV) and draws donors without rescaling their energy,
so a 10-50 MeV entrant gets the energy of whatever donor its cell holds. `coverage` reports, per entrant, the donors
in its cell (species, face, disk, energy, cosine and position bins) and the nearest donor energy in its species,
face and disk, so the mismatch is measured before S5 clusters are used.

Frame: a library's geometry (disk origins, virtual detectors) is the Mu2e frame of the Offline geometry its export
ran: the nominal detector, DetectorSystem at z0 = 10171 mm (geom_common.txt, the W7 CE library), or the extracted
one, the same tracker and calorimeter 14000 mm downstream (detectorSystemZ0 24171, geom_common_extracted_v04.txt;
the e± library of epm_gun), same x and y. `library_frame` tells which from the disk origins. W11 runs the extracted
detector (the extracted GDML's garage volume holds the tracker and calorimeter mothers at their nominal local
positions), so `disk_geometry` moves a nominal library's disks by that shift and leaves an extracted one where it is
(`shift="extracted"`, the default); entrants are handed to the chain in the disk frame, so nothing else changes.

Clusters (`make_calo_chain`, `clusters`): W7's device chain (calofastsim.entrant_chain, the W7 default library rule
and parametric response) has the on-spill readout window (digitisation 450-1795 ns after the proton bunch). The
cosmic event is off-spill and up to 100 us long, so each stop's entrants are moved together to put its first entrant
at PLACE_NS in that window, run as one calo event, and their clusters moved back by the same shift onto the event's
own clock (the clock S7 compares with t_tag). Entrants more than SPAN_NS after their stop's first entrant are dropped
and counted. Different stops of one event, and accidentals, do not share a waveform (no pile-up between them).

Photons (`photon_entrants`): S3a's bremsstrahlung and annihilation photons above `PHOTON_E_MIN_MEV` go straight from
where they are made to their first disk entry (same entry rule, pdg 22, no loss, speed c). In the stopper each one
survives, uncollided, with probability exp(-sum mu L): conversion plus Compton (hepsimkernels.gammasec, Geant4 option
0) over its path L in each piece, and in air (inside the stopper's padded box here, on to the disk in
`entrants_from_tracker`). A photon that interacts is dropped (its scattered photon and pair are not followed), and
the tracker and its supports between the stopper and the disks are not in its way. Its time is the stop time + the
decay time + the straight distance from the decay point to where it was made, at c (the electron's own path there is
at beta > 0.99 and a few mm longer at most). Photon entrants join their stop's calo event with its electron.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd

from mu2efastsim.tables import KEY

C_MM_NS = 299.792458
ME = 0.51099895
T_MIN_MEV = 0.1
PHOTON_E_MIN_MEV = 1.0    # S3a photons below this are not carried to the calorimeter
PHOTON = 22
MAX_CROSSINGS = 10_000
DETECTOR_ORIGIN_NOMINAL = np.array([-3904.0, 0.0, 10171.0])    # geom_common.txt: solenoidOffset, detectorSystemZ0
PLACE_NS = 700.0      # a stop's first calo entrant goes here in W7's window (step times kept from 240 ns, end 1595)
SPAN_NS = 600.0       # entrants later than this after their stop's first one are dropped (and counted): the last
                      # kept lands at 1300 ns, clear of the readout-end survival curve (from 200 ns before 1595)
W7_TIMING = dict(pbtime=0.0, mbtime=1695.0, event_length=1695.0, onspill=True, marker=200.0, crystal_length=200.0)


def extracted_shift():
    """The extracted detector's offset from the nominal one in the Mu2e frame (mm): (0, 0, 14000)."""
    from trkfastsim.geometry import DETECTOR_ORIGIN_EXTRACTED
    return np.asarray(DETECTOR_ORIGIN_EXTRACTED, float) - DETECTOR_ORIGIN_NOMINAL


def library_frame(origin):
    """"nominal" or "extracted": the detector position a library's disk origins (N,3, Mu2e frame) were exported at,
    from their z on either side of halfway between the two detector systems."""
    z = np.asarray(origin, float).reshape(-1, 3)[:, 2]
    mid = DETECTOR_ORIGIN_NOMINAL[2] + extracted_shift()[2] / 2
    if len(z) and np.all(z < mid):
        return "nominal"
    if len(z) and np.all(z > mid):
        return "extracted"
    raise ValueError(f"disk origins z {z.tolist()} are neither all nominal nor all extracted")


def disk_geometry(library, shift="extracted"):
    """Disk ids, origins, rotations (columns: disk x, y, z axes), envelope inner and outer radii, the front VD's local
    z and the inner-depth range, from a library's geometry_* arrays. `shift` puts the library's disks where the run
    has them: "extracted" (W11's detector) or "nominal", from the library's own frame (`library_frame`; a nominal
    library moves by `extracted_shift` to "extracted", an extracted one by minus that to "nominal"), or an explicit
    (x, y, z) offset in mm added to the library's origins."""
    from calofastsim.showers import entrants as E
    ids = np.asarray(library["geometry_disk_disk"], np.int64)
    origin = np.column_stack([library["geometry_disk_origin_" + a] for a in "xyz"]).astype(float)
    rot = np.stack([np.column_stack([library["geometry_disk_axis_" + ax + "_" + a] for a in "xyz"]) for ax in "xyz"],
                   axis=2).astype(float)
    vd_id = np.asarray(library["geometry_vd_id"])
    vd_z = np.asarray(library["geometry_vd_position_z"], float)
    front, back = [], []
    for k, d in enumerate(ids):
        j = np.flatnonzero(vd_id == [vid for vid, (dd, f) in E.VD_FACES.items() if dd == d and f == E.FRONT][0])
        if len(j) != 1:
            raise ValueError(f"disk {d}: one front virtual detector expected")
        jb = np.flatnonzero(vd_id == [vid for vid, (dd, f) in E.VD_FACES.items() if dd == d and f == E.BACK][0])
        if len(jb) > 1:
            raise ValueError(f"disk {d}: at most one back virtual detector expected")
        aligned = abs(rot[k][2, 2]) > 0.999
        local_z = lambda z: ((np.array([0.0, 0.0, z]) - origin[k]) @ rot[k])[2] if aligned else np.nan
        front.append(local_z(vd_z[j[0]]))
        back.append(local_z(vd_z[jb[0]]) if len(jb) else np.inf)      # no back VD: the depth bins bound the edge
    if np.isnan(front).any():
        raise ValueError("disks must be aligned with z (the front VD gives z only)")
    depth = np.asarray(library["bins_inner_depth"], float)
    if isinstance(shift, str):
        if shift not in ("extracted", "nominal"):
            raise ValueError(f"shift: 'extracted', 'nominal' or an offset, not {shift!r}")
        frame = library_frame(origin)
        shift = (extracted_shift() * ((shift == "extracted") - (frame == "extracted"))).astype(float)
    shift = np.asarray(shift, float).reshape(3)
    origin = origin + shift                 # the front VD's local z is unchanged (it moves with the disk)
    return SimpleNamespace(ids=ids, origin=origin, rot=rot, shift=shift,
                           inner=np.asarray(library["geometry_disk_size_x"], float),
                           outer=np.asarray(library["geometry_disk_size_y"], float), front=np.asarray(front),
                           back=np.asarray(back), depth=(float(depth[0]), float(depth[-1])))


def inner_edge_range(g, k):
    """Local z range [mm] of disk k's inner-edge entries: between the front and back VD planes (Offline's inner-edge
    VD spans the disk only) and inside the library's inner-depth bins."""
    return max(g.depth[0], float(g.front[k])), min(g.depth[1], float(g.back[k]))


def _first_entry(o, u, g, k):
    """Distance to the first entry into disk k (front face or inner edge) and its face; inf where none."""
    from calofastsim.showers import entrants as E
    lo = (o - g.origin[k]) @ g.rot[k]
    lu = u @ g.rot[k]
    best = np.full(len(o), np.inf)
    face = np.full(len(o), -1, np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (g.front[k] - lo[:, 2]) / lu[:, 2]
        p = lo[:, :2] + lu[:, :2] * t[:, None]
        r = np.hypot(p[:, 0], p[:, 1])
        ok = (t >= 0) & (lu[:, 2] > 0) & (r >= g.inner[k]) & (r <= g.outer[k])
        best = np.where(ok, t, best)
        face[ok] = E.FRONT
        a = np.einsum("ij,ij->i", lu[:, :2], lu[:, :2])
        b = 2 * np.einsum("ij,ij->i", lo[:, :2], lu[:, :2])
        c = np.einsum("ij,ij->i", lo[:, :2], lo[:, :2]) - g.inner[k] ** 2
        t = (-b + np.sqrt(np.where(b * b - 4 * a * c >= 0, b * b - 4 * a * c, np.nan))) / (2 * a)   # outward root
        z = lo[:, 2] + lu[:, 2] * t
        z_lo, z_hi = inner_edge_range(g, k)
        ok = np.isfinite(t) & (t >= 0) & (z >= z_lo) & (z <= z_hi) & (t < best)
        best = np.where(ok, t, best)
        face[ok] = E.INNER
    return best, face


def mass(pdg):
    """Rest mass [MeV] per pdg code of an S5 entrant: 0 for a photon (22), the electron's for e±."""
    return np.where(np.asarray(pdg) == PHOTON, 0.0, ME)


def photon_rate_per_mm(mat, eg):
    """Conversion + Compton interactions per mm of `mat` for photons of energy eg [MeV] (gammasec, option 0)."""
    from hepsimkernels import gammasec as gs
    eg = np.asarray(eg, float)
    return gs.conv_rate_per_mm(mat, eg) + gs.compton_rate_per_mm(mat, eg)


def _attenuate(rng, mat, eg, path):
    """Survivors (bool) of photons eg crossing `path` mm of `mat` uncollided."""
    return rng.random(len(eg)) < np.exp(-photon_rate_per_mm(mat, eg) * np.asarray(path, float))


def entrants_from_tracker(final, geo, rng, loss=None):
    """(entrant DataFrame, missed count) for the S3b final states that left the tracker envelope (status 0).
    Columns: KEY, stop, pdg, disk, face, time, T_entry, lx, ly, lz (disk frame), lpx, lpy, lpz. An optional column
    s_free [mm] is path whose air loss the state's energy already holds (move_disks): the loss is drawn over the path
    beyond it only (and, for an entry nearer than s_free, the loss over the difference is given back).

    A photon (pdg 22, `photon_entrants`) has no loss: it reaches the disk uncollided in air with probability
    exp(-mu L) over the same path (beyond s_free; nothing is given back for an entry nearer than s_free), and is
    dropped otherwise (counted as missed). Electrons draw exactly as before when no photon is in `final`."""
    if loss is None:
        from trkfastsim.sim.fieldsteps import electron_loss as loss
    from mu2efastsim import materials
    cols = KEY + ["stop", "pdg", "disk", "face", "time", "T_entry", "lx", "ly", "lz", "lpx", "lpy", "lpz"]
    if not len(final):
        return pd.DataFrame(columns=cols), 0
    f = final[final["status"].to_numpy() == 0]
    o = f[["x", "y", "z"]].to_numpy(float)
    p = f[["px", "py", "pz"]].to_numpy(float)
    pm = np.linalg.norm(p, axis=1)
    u = p / pm[:, None]
    dist = np.full(len(f), np.inf)
    disk = np.full(len(f), -1, np.int64)
    face = np.full(len(f), -1, np.int64)
    for k in range(len(geo.ids)):
        d, fc = _first_entry(o, u, geo, k)
        better = d < dist
        dist[better], disk[better], face[better] = d[better], k, fc[better]
    hit = np.isfinite(dist)
    missed = int((~hit).sum())
    f, o, u, pm, dist, disk, face = f[hit], o[hit], u[hit], pm[hit], dist[hit], disk[hit], face[hit]
    m = mass(f["pdg"].to_numpy())
    gam = m == 0.0
    T0 = np.sqrt(pm ** 2 + m ** 2) - m
    T = T0.copy()
    extra = dist - f["s_free"].to_numpy(float) if "s_free" in f.columns else dist
    el = ~gam                                     # electrons only: the same draws as before photons were carried
    if "s_free" in f.columns:
        for sign, sel in ((1.0, extra > 0), (-1.0, extra < 0)):
            sel = sel & el
            if sel.any():
                T[sel] = T0[sel] - sign * loss(rng, materials.AIR, pm[sel], np.abs(extra[sel]))
    elif el.any():
        T[el] = T0[el] - loss(rng, materials.AIR, pm[el], dist[el])
    live = T > T_MIN_MEV
    if gam.any():
        live[gam] &= _attenuate(rng, materials.AIR, T0[gam], np.maximum(extra[gam], 0.0))
    missed += int((~live & gam).sum())
    f, o, u, dist, disk, face, T0, T, m = (f[live], o[live], u[live], dist[live], disk[live], face[live], T0[live],
                                           T[live], m[live])
    beta = np.sqrt(T0 * (T0 + 2 * m)) / (T0 + m)
    x = o + u * dist[:, None]
    lx = np.einsum("nji,nj->ni", geo.rot[disk], x - geo.origin[disk])
    lp = np.einsum("nji,nj->ni", geo.rot[disk], u) * np.sqrt(T * (T + 2 * m))[:, None]
    out = f[KEY].reset_index(drop=True)
    out["stop"], out["pdg"] = f["stop"].to_numpy(), f["pdg"].to_numpy().astype(np.int64)
    out["disk"], out["face"] = geo.ids[disk], face
    out["time"] = f["t"].to_numpy() + dist / (beta * C_MM_NS)
    out["T_entry"] = T
    out[["lx", "ly", "lz"]] = lx
    out[["lpx", "lpy", "lpz"]] = lp
    return out[cols], missed


def check_same_geometry(a, b, tol_mm=0.1):
    """Raise ValueError unless two `disk_geometry` results place the same disks: ids, origins, axes, front and back
    planes, radii and inner-edge depth bins (within `tol_mm`, axes within 1e-6). `reclassify` is exact only for
    entrants saved with the geometry it is given."""
    bad = [] if np.array_equal(a.ids, b.ids) else ["ids"]
    if not bad:
        for k in ("origin", "front", "back", "inner", "outer", "depth"):
            x, y = np.asarray(getattr(a, k), float), np.asarray(getattr(b, k), float)
            if x.shape != y.shape or not np.allclose(x, y, rtol=0.0, atol=tol_mm):
                bad.append(k)
        if not np.allclose(a.rot, b.rot, rtol=0.0, atol=1e-6):
            bad.append("rot")
    if bad:
        raise ValueError(f"calorimeter geometries differ in {', '.join(bad)}: saved entrants need the geometry they "
                         "were saved with")


def reclassify(ent, geo, rng, loss=None, eps_mm=1e-3):
    """Saved S5 entrants (`entrants_from_tracker` columns, e.g. golden --save-entrants) under `geo`'s entry rule.
    `geo` must be the geometry the entrants were saved with (`check_same_geometry`).

    A saved entry that `geo` still allows (a front-face entry, or an inner-edge entry inside `inner_edge_range`) is
    kept as it is. Any other (an inner-edge crossing outside that range, which S5 counted before the range ended at
    the front and back VD planes) has no valid entry between its line's start and the saved point (the current
    rule only narrowed the inner-edge range), so its first entry under `geo` is the line's next one: S5 follows the
    straight line again from `eps_mm` before the saved point, with the saved energy and time and `loss` over the
    extra path (`entrants_from_tracker`). The geometry is exact; the loss over the extra path is a new draw. Rows keep
    their order (a moved row in its place, a dropped one removed). Returns (entrants, counts: kept, moved,
    dropped)."""
    from calofastsim.showers import entrants as E
    cols = KEY + ["stop", "pdg", "disk", "face", "time", "T_entry", "lx", "ly", "lz", "lpx", "lpy", "lpz"]
    if not len(ent):
        return ent, dict(kept=0, moved=0, dropped=0)
    ent = ent.reset_index(drop=True)
    k = np.searchsorted(geo.ids, ent["disk"].to_numpy())
    if np.any(k >= len(geo.ids)) or np.any(geo.ids[np.minimum(k, len(geo.ids) - 1)] != ent["disk"].to_numpy()):
        raise ValueError("saved entrants on a disk the library does not have")
    lz = ent["lz"].to_numpy(float)
    rng_lo, rng_hi = np.array([inner_edge_range(geo, j) for j in range(len(geo.ids))]).T
    inner = ent["face"].to_numpy() == E.INNER
    ok = ~inner | ((lz >= rng_lo[k]) & (lz <= rng_hi[k]))
    redo = ent[~ok]
    if not len(redo):
        return ent[cols], dict(kept=len(ent), moved=0, dropped=0)
    kr = k[~ok]
    x = geo.origin[kr] + np.einsum("nij,nj->ni", geo.rot[kr], redo[["lx", "ly", "lz"]].to_numpy(float))
    p = np.einsum("nij,nj->ni", geo.rot[kr], redo[["lpx", "lpy", "lpz"]].to_numpy(float))
    u = p / np.linalg.norm(p, axis=1)[:, None]
    final = redo[KEY + ["pdg"]].reset_index(drop=True)
    final["stop"] = redo.index.to_numpy()                      # the row, to put each moved entrant back in place
    final[["x", "y", "z"]] = x - u * eps_mm
    final[["px", "py", "pz"]] = p
    final["t"], final["status"] = redo["time"].to_numpy(float), 0
    moved, _ = entrants_from_tracker(final, geo, rng, loss=loss)
    row = moved["stop"].to_numpy()
    moved["stop"] = ent["stop"].to_numpy()[row]
    moved.index = row
    out = pd.concat([ent[ok][cols], moved[cols]]).sort_index(kind="stable").reset_index(drop=True)
    return out, dict(kept=int(ok.sum()), moved=len(moved), dropped=int(len(redo) - len(moved)))


def moved_geometry(geo, dz_mm):
    """`geo` (disk_geometry) with every disk moved dz_mm along +z (the disks' local frames, faces and radii unchanged)."""
    d = np.array([0.0, 0.0, float(dz_mm)])
    return SimpleNamespace(**{**vars(geo), "origin": geo.origin + d, "shift": geo.shift + d})


def move_disks(ent, geo, dz_mm, rng, loss=None, start_z_max=None):
    """Saved S5 entrants (saved with `geo`) onto the disks moved dz_mm >= 0 downstream (`moved_geometry`), e.g. a
    detector whose calorimeter sits further from the tracker. S5's line from the tracker is straight (field off) and
    only air lies where the disks were, so each entrant's line is followed again: from where it crosses the most
    upstream front plane z0 of `geo` (no moved disk lies upstream of it) to its first entry into the moved disks,
    with the saved energy, which already holds the air loss to the old entry: `loss` (as entrants_from_tracker) is
    drawn over the extra path to the new entry only. The saved lines must start upstream of z0 (S3b's tracker
    envelope ends there): `start_z_max`, the most downstream z a line can start at (the envelope's z1), is checked
    against z0. Exact geometry for every saved line; lines that missed `geo`'s disks were not saved, so one that
    would enter only the moved disks is missing. Rows keep their order (a dropped one removed). Returns (entrants on
    the moved geometry, moved geometry, counts: moved, dropped)."""
    if loss is None:
        from trkfastsim.sim.fieldsteps import electron_loss as loss
    if not float(dz_mm) >= 0.0:
        raise ValueError(f"dz {dz_mm} mm: the disks can only move downstream (a line's start upstream is not saved)")
    cols = KEY + ["stop", "pdg", "disk", "face", "time", "T_entry", "lx", "ly", "lz", "lpx", "lpy", "lpz"]
    new = moved_geometry(geo, dz_mm)
    if not len(ent):
        return ent, new, dict(moved=0, dropped=0)
    ent = ent.reset_index(drop=True)
    k = np.searchsorted(geo.ids, ent["disk"].to_numpy())
    if np.any(k >= len(geo.ids)) or np.any(geo.ids[np.minimum(k, len(geo.ids) - 1)] != ent["disk"].to_numpy()):
        raise ValueError("saved entrants on a disk the library does not have")
    x = geo.origin[k] + np.einsum("nij,nj->ni", geo.rot[k], ent[["lx", "ly", "lz"]].to_numpy(float))
    p = np.einsum("nij,nj->ni", geo.rot[k], ent[["lpx", "lpy", "lpz"]].to_numpy(float))
    pm = np.linalg.norm(p, axis=1)
    u = p / pm[:, None]
    z0 = min(float((geo.origin[j] + geo.rot[j][:, 2] * geo.front[j])[2]) for j in range(len(geo.ids)))
    if start_z_max is not None and float(start_z_max) > z0:
        raise ValueError(f"lines may start at z up to {float(start_z_max):.1f} mm, past the disks' front plane "
                         f"z0 {z0:.1f} mm: a restart at z0 would follow a line back past its start")
    fwd = u[:, 2] > 0                                   # a line not moving downstream cannot reach a moved disk
    s_back = np.where(fwd, np.maximum(x[:, 2] - z0, 0.0) / np.where(fwd, u[:, 2], 1.0), 0.0)
    T = np.array(ent["T_entry"], float)                 # the loss to z0 is in it: s_free below
    m = mass(ent["pdg"].to_numpy())
    beta = np.sqrt(T * (T + 2 * m)) / (T + m)
    final = ent.loc[fwd, KEY + ["pdg"]].reset_index(drop=True)
    final["stop"] = np.flatnonzero(fwd)                 # the row, to keep the order
    final[["x", "y", "z"]] = (x - u * s_back[:, None])[fwd]
    final[["px", "py", "pz"]] = (u * np.sqrt(T * (T + 2 * m))[:, None])[fwd]
    final["t"] = (ent["time"].to_numpy(float) - s_back / (beta * C_MM_NS))[fwd]
    final["status"] = 0
    final["s_free"] = s_back[fwd]
    moved, _ = entrants_from_tracker(final, new, rng, loss=loss)
    row = moved["stop"].to_numpy()
    moved["stop"] = ent["stop"].to_numpy()[row]
    moved.index = row
    moved = moved.sort_index(kind="stable").reset_index(drop=True)
    return moved[cols], new, dict(moved=len(moved), dropped=int(len(ent) - len(moved)))


def _box_exit(x, u, lo, hi):
    """Path along u from x (inside the box [lo, hi]) to its boundary."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(u > 0, (hi - x) / u, np.where(u < 0, (lo - x) / u, np.inf))
    return np.clip(t.min(1), 0.0, None)


def photon_paths(world, x, u, lo, hi, eps=1e-6):
    """(path [n, len(world.mats)] of each straight ray (x, u) in each material of `world` (hepsimkernels.estep
    .PieceWorld, columns in world.mats order), path in air between the pieces) until the ray leaves the box [lo, hi]."""
    x = np.array(x, float, copy=True)
    u = np.asarray(u, float)
    n = len(x)
    L, air = np.zeros((n, len(world.mats))), np.zeros(n)
    live = np.ones(n, bool)
    idx = world.locate(x) if n else np.zeros(0, np.int64)
    for _ in range(MAX_CROSSINGS):
        a = np.flatnonzero(live)
        if not len(a):
            return L, air
        tb = _box_exit(x[a], u[a], lo, hi)
        step = np.empty(len(a))
        ins = idx[a] >= 0
        if ins.any():
            i = a[ins]
            d = np.minimum(world.exit_distance(x[i], u[i], idx[i]), tb[ins])
            np.add.at(L, (i, world.mat[idx[i]]), d)
            step[ins] = d
        if (~ins).any():
            j = a[~ins]
            t, _ = world.next_piece(x[j], u[j])
            d = np.minimum(t, tb[~ins])
            air[j] += d
            step[~ins] = d
        x[a] += u[a] * (step + eps)[:, None]
        live[a[step >= tb]] = False
        idx[a] = world.locate(x[a])
    raise RuntimeError(f"photon_paths: rays still inside the box after {MAX_CROSSINGS} crossings")


def photon_entrants(photons, decays, ew, geo, rng, e_min=PHOTON_E_MIN_MEV, attenuate=True, pad=5.0):
    """S5 entrants (`entrants_from_tracker` columns, pdg 22) of S3a's photons (electrons.leave_stopper's photons:
    stop row of `decays`, energy, x, y, z, ux, uy, uz) with energy >= e_min MeV; see the module docstring. ew:
    electrons.ElectronWorld (the stopper's pieces and materials); attenuate False carries every photon out of the
    stopper (no interaction there: an upper bound beside the uncollided default); pad: S3a's box padding
    (electrons.PAD_MM), the box the photons are made in. Returns (entrants, counts: photons,
    above_e_min, interacted (in the stopper's box), missed (no disk entry, or interacted in the air on the way))."""
    from mu2efastsim import materials
    cols = KEY + ["stop", "pdg", "disk", "face", "time", "T_entry", "lx", "ly", "lz", "lpx", "lpy", "lpz"]
    counts = dict(photons=0 if photons is None else len(photons), above_e_min=0, interacted=0, missed=0)
    if photons is None or not len(photons):
        return pd.DataFrame(columns=cols), counts
    ph = photons[photons["energy"].to_numpy(float) >= float(e_min)]
    counts["above_e_min"] = len(ph)
    if not len(ph):
        return pd.DataFrame(columns=cols), counts
    x = ph[["x", "y", "z"]].to_numpy(float)
    u = ph[["ux", "uy", "uz"]].to_numpy(float)
    u = u / np.linalg.norm(u, axis=1)[:, None]
    eg = ph["energy"].to_numpy(float)
    s_free = np.zeros(len(ph))
    keep = np.ones(len(ph), bool)
    if attenuate:
        lo, hi = ew.stack.global_bbox(pad)
        L, air = photon_paths(ew.world, x, u, lo, hi)
        mu = photon_rate_per_mm(materials.AIR, eg) * air
        for k, name in enumerate(ew.world.mats):
            sel = L[:, k] > 0
            if sel.any():
                mu[sel] += photon_rate_per_mm(ew.mats[name], eg[sel]) * L[sel, k]
        keep = rng.random(len(ph)) < np.exp(-mu)
        s_free = L.sum(1) + air
        counts["interacted"] = int((~keep).sum())
    ph, x, u, eg, s_free = ph[keep], x[keep], u[keep], eg[keep], s_free[keep]
    stop = ph["stop"].to_numpy(np.int64)
    dec = decays.iloc[stop]
    final = dec[KEY].reset_index(drop=True)
    final["stop"], final["pdg"] = stop, PHOTON
    final[["x", "y", "z"]] = x
    final[["px", "py", "pz"]] = u * eg[:, None]
    made = np.linalg.norm(x - dec[["x", "y", "z"]].to_numpy(float), axis=1)
    final["t"] = dec["t"].to_numpy(float) + dec["decay_dt"].to_numpy(float) + made / C_MM_NS
    final["status"] = 0
    final["s_free"] = s_free
    ent, missed = entrants_from_tracker(final, geo, rng)
    counts["missed"] = int(missed)
    return ent[cols], counts


def as_entrants(ent, event):
    """The dict of calofastsim.entrant_chain.entrants_batch from an entrant DataFrame and its batch-local events."""
    return {"event": np.asarray(event, np.int64), "pdg": ent.pdg.to_numpy(), "face": ent.face.to_numpy(),
            "disk": ent.disk.to_numpy(), "time": ent.time.to_numpy(),
            "local_position": ent[["lx", "ly", "lz"]].to_numpy(),
            "local_momentum": ent[["lpx", "lpy", "lpz"]].to_numpy()}


def coverage(library, ent):
    """Per entrant: library cell (energy, cosine, position bins), outside_bins, n_cell (donors of its species, face
    and disk in that cell), E_query and the nearest donor energy of its species, face and disk (E_nearest; NaN if the
    group is empty) and the mean donor energy in its cell (E_cell_mean; NaN if the cell is empty)."""
    from calofastsim.showers import entrants as E
    q = as_entrants(ent, np.zeros(len(ent)))
    energy, cosine, key, _ = E.entry_features(q["face"], q["local_position"], q["local_momentum"], q["pdg"])
    cell, outside = E.cells(q["face"], energy, cosine, key, E._binning(library))
    sp = E.species_code(np.asarray(q["pdg"]))
    lsp, lface, ldisk = (np.asarray(library["entry_" + k]) for k in ("species", "face", "disk"))
    lcell, lE = np.asarray(library["entry_cell"]), np.asarray(library["entry_energy"], float)
    n_cell = np.zeros(len(ent), np.int64)
    e_near = np.full(len(ent), np.nan)
    e_mean = np.full(len(ent), np.nan)
    for i in range(len(ent)):
        g = (lsp == sp[i]) & (lface == q["face"][i]) & (ldisk == q["disk"][i])
        if g.any():
            e_near[i] = lE[g][np.argmin(np.abs(lE[g] - energy[i]))]
        c = g & np.all(lcell == cell[i], axis=1)
        n_cell[i] = int(c.sum())
        if n_cell[i]:
            e_mean[i] = lE[c].mean()
    return pd.DataFrame({"E_query": energy, "cosine": cosine, "key": key, "e_bin": cell[:, 0], "c_bin": cell[:, 1],
                         "p_bin": cell[:, 2], "outside_bins": outside, "n_cell": n_cell, "E_nearest": e_near,
                         "E_cell_mean": e_mean})


@dataclass
class CaloChain:
    """W7's entrant chain for S5 (`make_calo_chain`): the jitted chain, its batch (calo events) and entrant capacity."""
    chain: object
    batch: int
    n_entrants: int
    library_hash: str
    settings: dict


def calo_settings(dtype="float64", digi_response="parametric"):
    """The settings S5's W7 chain runs with, as recorded in CaloChain.settings and the run summaries: W7_DEFAULT with
    every named level resolved to the one used (window_tiers "default" -> the plan, or None), plus dtype and
    digi_response."""
    from calofastsim import entrant_chain as ec
    out = dict(ec.W7_DEFAULT, dtype=str(dtype), digi_response=digi_response)
    if "window_tiers" in out and hasattr(ec, "resolve_window_tiers"):
        tiers = ec.resolve_window_tiers(out["window_tiers"], out["selection"], out["nearest_k"])
        out["window_tiers"] = None if tiers is None else [list(t) for t in tiers]
    return out


def make_calo_chain(library, response, batch=256, dtype="float64", digi_response="parametric", any_library=False):
    """W7's device chain (calofastsim.entrant_chain, W7_DEFAULT donor rule, crystal placement) for S5 entrants.
    `library`: the per-entrant library dict (calofastsim.showers.entrants.load); it must be W7's (W7_LIBRARY_HASH)
    unless `any_library`. `response`: calofastsim.device_chain.pack_response (calofastsim.w7_arm.response builds it
    from the calorimeter conditions); its reco bunch-time smear is set to 0 (an off-spill event has no proton bunch).
    Capacities are W7's per calo event (w7_arm), 2 entrants each included: a batch is filled up to either limit."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from calofastsim import device_chain as dc, entrant_chain as ec
    from mu2efastsim.library.hashing import content_hash
    h = content_hash(dict(library))
    if h != ec.W7_LIBRARY_HASH and not any_library:
        raise ValueError(f"library content hash {h[:12]}... is not W7's ({ec.W7_LIBRARY_HASH[:12]}...)")
    lib = ec.pack_entrants(library, dtype=np.dtype(dtype), **ec.W7_DEFAULT)
    B = int(batch)
    caps = dc.Caps(events=B, steps=B * 80, photoelectrons=B * 9000, rows=B * 48, digis=B * 48, digi_length=96,
                   hits=B * 32, event_hits=64, rounds=8)
    chain = ec.make_entrant_chain(lib, replace(response, pbt_reco_sigma=0.0), caps, digi_response=digi_response)
    return CaloChain(chain, B, 2 * B, h, calo_settings(dtype, digi_response))


def _calo_events(ent):
    """Group the entrants by stop (one calo event each): group index per entrant, first-entrant time and late mask."""
    g = ent.groupby(KEY + ["stop"], sort=True).ngroup().to_numpy()
    t = ent["time"].to_numpy(float)
    first = np.full(g.max() + 1 if len(g) else 0, np.inf)
    np.minimum.at(first, g, t)
    late = t - first[g] > SPAN_NS
    return g, first, late


def clusters(ent, cc, key, run=None):
    """S5 clusters of the entrants of `entrants_from_tracker` through the W7 chain `cc` (`make_calo_chain`).

    Each stop's entrants form one calo event, moved by (first entrant time - PLACE_NS) into W7's window and its
    clusters moved back (see the module docstring). `key`: a jax PRNG key, split per batch. Returns (DataFrame KEY +
    stop, disk, e_mev, t (the event's own clock), x, y (disk frame); dict of counts: calo_events, entrants, late
    (dropped), batches, draws, unsupported, and the chain's overflow counts, which stay 0: entrant_chain.run raises on
    an overflow). `run` replaces entrant_chain.run (tests)."""
    import jax
    from calofastsim import device_chain as dc, entrant_chain as ec
    run = ec.run if run is None else run
    cols = KEY + ["stop", "disk", "e_mev", "t", "x", "y"]
    counts = dict(calo_events=0, entrants=0, late=0, batches=0, draws=0, unsupported=0)
    if not len(ent):
        return pd.DataFrame(columns=cols), counts
    ent = ent.reset_index(drop=True)
    g, first, late = _calo_events(ent)
    counts.update(calo_events=len(first), entrants=int((~late).sum()), late=int(late.sum()))
    keep = ~late
    ent, g = ent[keep].reset_index(drop=True), g[keep]
    shift = first - PLACE_NS                                   # per calo event: event clock - W7 window clock
    heads = ent.groupby(g, sort=True).head(1)
    head = pd.DataFrame({"g": g[heads.index]}).join(heads[KEY + ["stop"]].reset_index(drop=True)).set_index("g")
    order = np.argsort(g, kind="stable")
    ids, starts = np.unique(g[order], return_index=True)
    sizes = np.diff(np.append(starts, len(order)))
    if sizes.max() > cc.n_entrants:
        raise ValueError(f"a stop has {sizes.max()} calo entrants (capacity {cc.n_entrants})")
    out = []
    i = 0
    while i < len(ids):
        j, n = i, 0                                            # calo events i..j-1 in this batch
        while j < len(ids) and j - i < cc.batch and n + sizes[j] <= cc.n_entrants:
            n += sizes[j]
            j += 1
        rows = order[starts[i]:starts[i] + n]
        local = np.searchsorted(ids[i:j], g[rows])             # batch-local calo event
        e = as_entrants(ent.iloc[rows], local)
        e["time"] = e["time"] - shift[g[rows]]
        m = j - i
        timing = {k: np.full(m, v) for k, v in W7_TIMING.items()}
        q, t = ec.entrants_batch(e, timing, cc.n_entrants, cc.batch)
        key, sub = jax.random.split(key)
        res = run(cc.chain, q, t, sub)
        for k, v in res["overflow"].items():
            counts[k] = counts.get(k, 0) + int(v)
        for k in ("draws", "unsupported"):
            counts[k] += int(res["stats"][k])
        fl = dc.flat_clusters(res["clusters"])
        ok = np.asarray(fl["event"]) < m
        gg = ids[i:j][np.asarray(fl["event"])[ok]]
        c = head.loc[gg, KEY + ["stop"]].reset_index(drop=True)
        c["disk"] = np.asarray(fl["disk"])[ok].astype(np.int64)
        c["e_mev"] = np.asarray(fl["energy"], float)[ok]
        c["t"] = np.asarray(fl["time"], float)[ok] + shift[gg]
        c["x"] = np.asarray(fl["x"], float)[ok]
        c["y"] = np.asarray(fl["y"], float)[ok]
        out.append(c)
        counts["batches"] += 1
        i = j
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)
    return res[cols], counts
