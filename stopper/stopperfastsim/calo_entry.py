"""W11 stage S5 (entry half): the decay electron from the tracker envelope to the calorimeter disks, field off, and
the coverage of the W7 per-entrant shower library for these entrants.

From S3b's final state (status 0: the electron left the tracker envelope) the electron goes straight to its first
entry into a disk envelope, in the library's own geometry (calofastsim.showers.entrants): the front face (the front
virtual detector of the disk, radius between the envelope's inner and outer radius, moving along the disk axis) or
the inner edge (the envelope's inner radius, moving outward, at a depth inside the library's inner-depth bins). The
air on the way loses energy by the given loss (fieldsteps.electron_loss by default) with no scattering. The result
is the entrant table of calofastsim.entrant_chain.entrants_batch (disk-frame position and momentum).

Coverage: the library was built from conversion electrons (~100 MeV) and draws donors without rescaling their energy,
so a 10-50 MeV entrant gets the energy of whatever donor its cell holds. `coverage` reports, per entrant, the donors
in its cell (species, face, disk, energy, cosine and position bins) and the nearest donor energy in its species,
face and disk, so the mismatch is measured before S5 clusters are used.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mu2efastsim.tables import KEY

C_MM_NS = 299.792458
ME = 0.51099895
T_MIN_MEV = 0.1


def disk_geometry(library):
    """Disk ids, origins, rotations (columns: disk x, y, z axes), envelope inner and outer radii, the front VD's local
    z and the inner-depth range, from a library's geometry_* arrays."""
    from calofastsim.showers import entrants as E
    ids = np.asarray(library["geometry_disk_disk"], np.int64)
    origin = np.column_stack([library["geometry_disk_origin_" + a] for a in "xyz"]).astype(float)
    rot = np.stack([np.column_stack([library["geometry_disk_axis_" + ax + "_" + a] for a in "xyz"]) for ax in "xyz"],
                   axis=2).astype(float)
    vd_id = np.asarray(library["geometry_vd_id"])
    vd_z = np.asarray(library["geometry_vd_position_z"], float)
    front = []
    for k, d in enumerate(ids):
        j = np.flatnonzero(vd_id == [vid for vid, (dd, f) in E.VD_FACES.items() if dd == d and f == E.FRONT][0])
        if len(j) != 1:
            raise ValueError(f"disk {d}: one front virtual detector expected")
        front.append(((np.array([0.0, 0.0, vd_z[j[0]]]) - origin[k]) @ rot[k])[2] if abs(rot[k][2, 2]) > 0.999
                     else np.nan)
    if np.isnan(front).any():
        raise ValueError("disks must be aligned with z (the front VD gives z only)")
    depth = np.asarray(library["bins_inner_depth"], float)
    return SimpleNamespace(ids=ids, origin=origin, rot=rot, inner=np.asarray(library["geometry_disk_size_x"], float),
                           outer=np.asarray(library["geometry_disk_size_y"], float), front=np.asarray(front),
                           depth=(float(depth[0]), float(depth[-1])))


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
        ok = np.isfinite(t) & (t >= 0) & (z >= g.depth[0]) & (z <= g.depth[1]) & (t < best)
        best = np.where(ok, t, best)
        face[ok] = E.INNER
    return best, face


def entrants_from_tracker(final, geo, rng, loss=None):
    """(entrant DataFrame, missed count) for the S3b final states that left the tracker envelope (status 0).
    Columns: KEY, stop, pdg, disk, face, time, T_entry, lx, ly, lz (disk frame), lpx, lpy, lpz."""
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
    T0 = np.sqrt(pm ** 2 + ME ** 2) - ME
    T = T0 - loss(rng, materials.AIR, pm, dist)
    live = T > T_MIN_MEV
    f, o, u, dist, disk, face, T0, T = f[live], o[live], u[live], dist[live], disk[live], face[live], T0[live], T[live]
    beta = np.sqrt(T0 * (T0 + 2 * ME)) / (T0 + ME)
    x = o + u * dist[:, None]
    lx = np.einsum("nji,nj->ni", geo.rot[disk], x - geo.origin[disk])
    lp = np.einsum("nji,nj->ni", geo.rot[disk], u) * np.sqrt(T * (T + 2 * ME))[:, None]
    out = f[KEY].reset_index(drop=True)
    out["stop"], out["pdg"] = f["stop"].to_numpy(), f["pdg"].to_numpy().astype(np.int64)
    out["disk"], out["face"] = geo.ids[disk], face
    out["time"] = f["t"].to_numpy() + dist / (beta * C_MM_NS)
    out["T_entry"] = T
    out[["lx", "ly", "lz"]] = lx
    out[["lpx", "lpy", "lpz"]] = lp
    return out[cols], missed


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
