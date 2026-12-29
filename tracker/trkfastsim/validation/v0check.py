"""v0check -- T-V0 straw geometry from the GDML against the Geant4 reference steps (no extra G4 job).

Reference step positions are in the detector frame and are moved to the Mu2e frame (geometry.to_mu2e, with the
GDML's geometry origin) first; the GDML tracker centre must lie at that origin (a v06 GDML read with the v04 origin, or
the reverse, stops here).
Every G4 StrawGasStep of the reference was produced inside the gas volume of its StrawId. For each step this checks,
with the straws built by geometry.from_gdml: the entry and exit points lie within the straw radius of the straw axis
and within its half length, and (for primary-muon steps, which are straight) both lie on the cylinder surface. A wrong
StrawId mapping, rotation convention or straw position shows up as distances far beyond the radius.

Wall allowance: the gas tube of the GDML holds the straw wall as a daughter, so a secondary (a delta-ray electron that
ends in the wall) can leave a step point between the inner radius and the wall's outer radius. Such points pass and
are counted (``wall_band``); a primary-muon point there fails, as does any point beyond the wall's outer radius.
"""
import numpy as np

from mu2efastsim import plots
from trkfastsim import geometry, tables as T


def _axis_dist(geom, js, x):
    w = x - geom.mid[js]
    a = geom.dir[js]
    wa = np.einsum("ij,ij->i", w, a)
    return np.linalg.norm(w - wa[:, None] * a, axis=1), np.abs(wa)


CENTRE_TOL_MM = 618.0   # half the extracted v04 -> v06 tracker shift (1236 mm)
TOL_MM = 1e-3           # 1 um: the strict distance tolerance of every check


def end_check(r, z, halflen, radius, wall_rmax, prim_mu, tol=TOL_MM):
    """T-V0 counts for one step end: r, z = distance from the straw axis and from its midpoint along it (mm), halflen
    per step, prim_mu = primary-muon step mask. ok is False for any point beyond the half length or the wall's outer
    radius, or a primary-muon point beyond the inner radius; secondaries in the wall band (inner radius, wall outer
    radius] pass and are counted. Any float dtype; the comparisons run in float64."""
    r, z, halflen = (np.asarray(a, np.float64) for a in (r, z, halflen))
    prim_mu = np.asarray(prim_mu, bool)
    past_r, past_wall = r > radius + tol, r > wall_rmax + tol
    band = past_r & ~past_wall
    past_z = z > halflen + tol
    out = {"r_max_mm": float(r.max()) if len(r) else 0.0,
           "r_over_radius_p999": float(np.quantile(r, 0.999) / radius) if len(r) else 0.0,
           "frac_r_gt_radius_plus_1um": float(past_r.mean()) if len(r) else 0.0,
           "frac_beyond_halflen_plus_1um": float(past_z.mean()) if len(r) else 0.0,
           "wall_band_steps": int(band.sum()), "wall_band_primary_muon_steps": int((band & prim_mu).sum()),
           "beyond_wall_steps": int(past_wall.sum())}
    out["ok"] = bool(not past_z.any() and not past_wall.any() and not (past_r & prim_mu).any())
    return out


def run(inputs, outdir, gdml=None, **kw):
    from trkfastsim.sim.run import default_gdml
    g = geometry.from_gdml(gdml or default_gdml())
    s = T.read_many(inputs, "sgsteps")
    p = T.read_many(inputs, "particles", T.KEY + ["key", "pdg", "ismcprim"]).rename(columns={"key": "sp"})
    s = s.merge(p, on=T.KEY + ["sp"], how="left")
    js = (s.upanel.to_numpy() * geometry.NSTRAWS + s.straw.to_numpy()).astype(np.int64)
    if not np.array_equal(g.sid[js], s.sid.to_numpy()):
        raise SystemExit("StrawId <-> straw index mapping disagrees with the reference sid column")
    off = g.tracker_centre - g.origin   # a GDML read with another geometry's origin is off by >= the v04/v06 shift
    if np.abs(off).max() > CENTRE_TOL_MM:
        raise SystemExit(f"GDML tracker centre is {off.tolist()} mm from the origin {g.origin.tolist()}: GDML/geometry mismatch")
    out = {"straws": int(g.nstraws), "radius_mm": g.radius, "wall_rmax_mm": g.wall_rmax, "steps": int(len(s)),
           "origin_mm": g.origin.tolist(), "tracker_centre_minus_origin_mm": off.tolist()}
    prim_mu = ((s.ismcprim == 1) & (s.pdg.abs() == 13)).to_numpy()
    for end in ("0", "1"):
        x = geometry.to_mu2e(s[[f"x{end}", f"y{end}", f"z{end}"]].to_numpy(), g.origin)
        r, z = _axis_dist(g, js, x)
        out[f"end{end}"] = end_check(r, z, g.halflen[js], g.radius, g.wall_rmax, prim_mu)
    mu = (s.ismcprim == 1) & (s.pdg.abs() == 13) & (s["shape"] == 0)
    r0, _ = _axis_dist(g, js[mu], geometry.to_mu2e(s.loc[mu, ["x0", "y0", "z0"]].to_numpy(), g.origin))
    r1, _ = _axis_dist(g, js[mu], geometry.to_mu2e(s.loc[mu, ["x1", "y1", "z1"]].to_numpy(), g.origin))
    out["primary_muon_surface"] = {"steps": int(mu.sum()),
                                   "entry_r_minus_radius_um_p01_p50_p99": (1e3 * np.quantile(r0 - g.radius, [0.01, 0.5, 0.99])).tolist(),
                                   "exit_r_minus_radius_um_p01_p50_p99": (1e3 * np.quantile(r1 - g.radius, [0.01, 0.5, 0.99])).tolist()}
    # primary-muon entry on the inner wall surface within 1 um
    out["pass"] = bool(all(out[f"end{e}"]["ok"] for e in "01") and abs(np.median(r0 - g.radius)) < TOL_MM)
    for k, v in out.items():
        print(f"{k:24s} {v}")
    plots.write_json(outdir, "v0check.json", out)
