"""Particle gun for the decay-electron e± calorimeter library of W11 stage S5 (5-60 MeV entrants).

The W7 library (calofastsim.showers.entrants) holds conversion-electron entrants near 100 MeV and no positrons, so S5
cannot cluster decay positrons and gives 10-53 MeV electrons ~100 MeV donor showers. This gun feeds an Offline
Mu2eG4 job (EventGenerator fromG4BLFile) whose CaloLibraryDumper export builds a library for those entrants.

One e-, e+ or photon per event (a photon with probability `photon_fraction`, else e+ with probability
`positron_fraction`; photons for S5's stopper photons, calo_entry.photon_entrants), kinetic energy uniform over
`t_range` MeV, entering a
disk (half each) at S5's own faces (`calo_entry.disk_geometry`, so the gun and S5 agree on where the faces are):
- front face, a fraction 1 - `inner_fraction`: radius uniform in area between the envelope's inner and outer radius
  on the front virtual detector's plane, cosine to the disk axis uniform over [`cos_min`, 1], azimuth uniform;
- inner edge, a fraction `inner_fraction`: depth along the disk axis uniform over S5's inner-edge range
  (`calo_entry.inner_edge_range`: between the front and back VD planes, inside the library's depth bins) on the
  envelope's inner radius, outward cosine uniform over [`cos_min`, 1], the rest of the direction at a uniform
  angle between the tangent and the disk axis.
Each particle starts `lead_mm` before its face along the reversed direction (that far upstream of the front plane,
or that far inside the inner radius), at time 0, so its first disk entry is the drawn one. Going back along an
inner-edge direction also moves the start sideways by lead_mm * tan(angle); `draw` refuses a `lead_mm` and `cos_min`
whose starts could then reach the inner radius (lead_mm / cos_min**2 >= 2 * inner radius), which would put them in
the disk before the drawn entry. A front-face start near the outer radius with an inward direction lies up to
lead_mm * tan(angle) outside it, where Offline places the FEB crates; the export's first-entrant check measures that.

Positions are in the extracted frame (W11's detector, `calo_entry.disk_geometry` with shift "extracted"), the frame
of the transport FCL (calo/fcl/epm_gun_library.fcl, geom_common_extracted).

`write_list` gives the G4beamline-format list (x y z px py pz t PDGid EventID TrackID ParentID Weight, Mu2e frame,
mm, MeV/c, ns) that `genconfig` points EventGenerator at, with g4beamlineOrigin (0, 0, 0) and one particle per event.
"""
from __future__ import annotations

import numpy as np

from . import calo_entry as CE

ME = CE.ME


def draw(geo, n, rng, *, t_range=(5.0, 60.0), inner_fraction=0.3, cos_min=0.2, lead_mm=20.0, positron_fraction=0.5,
         photon_fraction=0.0):
    """n gun particles at the disks of `geo` (calo_entry.disk_geometry). Returns a dict of arrays: pdg, disk (id),
    face (entrants.FRONT / INNER), T (MeV), entry and start positions and unit directions in the Mu2e frame (N,3),
    the entry in the disk frame (N,3), cosine (to the axis on the front face, outward on the inner edge) and the
    momentum (N,3, MeV/c). photon_fraction 0 draws exactly as before photons were added (they are drawn last)."""
    from calofastsim.showers import entrants as E
    lo, hi = (float(v) for v in t_range)
    n = int(n)
    if n < 1 or not (0 < lo < hi) or not (0 <= inner_fraction <= 1) or not (0 < cos_min < 1) or lead_mm < 0 \
            or not (0 <= positron_fraction <= 1) or not (0 <= photon_fraction <= 1):
        raise ValueError("need n >= 1, 0 < t_min < t_max, fractions in [0, 1], 0 < cos_min < 1 and lead_mm >= 0")
    edge = np.array([CE.inner_edge_range(geo, j) for j in range(len(geo.ids))])
    if inner_fraction > 0:
        if np.any(edge[:, 0] >= edge[:, 1]):
            raise ValueError(f"empty inner-edge range {edge.tolist()}: the library's depth bins end before the front plane")
        # an inner-edge start lies at radius sqrt((R - L)**2 + (L tan(angle) cos(psi))**2), below R for every
        # direction iff L / cos_min**2 < 2 R
        if lead_mm / cos_min ** 2 >= 2 * float(np.min(geo.inner)):
            raise ValueError(f"lead_mm / cos_min**2 = {lead_mm / cos_min ** 2:.0f} mm >= twice the inner radius "
                             f"({2 * float(np.min(geo.inner)):.0f} mm): inner-edge starts could lie in the disk")
    pdg = np.where(rng.random(n) < positron_fraction, -11, 11)
    k = rng.integers(0, len(geo.ids), n)
    face = np.where(rng.random(n) < inner_fraction, E.INNER, E.FRONT)
    T = rng.uniform(lo, hi, n)
    cosine = rng.uniform(cos_min, 1.0, n)
    sine = np.sqrt(1.0 - cosine ** 2)
    phi = rng.uniform(0.0, 2 * np.pi, n)                # front: entry azimuth; inner: entry azimuth on the cylinder
    psi = rng.uniform(0.0, 2 * np.pi, n)                # front: direction azimuth; inner: tangent-to-axis angle
    inner, outer = geo.inner[k], geo.outer[k]
    front = face == E.FRONT
    r = np.where(front, np.sqrt(rng.uniform(inner ** 2, outer ** 2)), inner)
    z = np.where(front, geo.front[k], rng.uniform(edge[k, 0], edge[k, 1]))
    radial = np.column_stack([np.cos(phi), np.sin(phi), np.zeros(n)])
    tangent = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(n)])
    axis = np.tile([0.0, 0.0, 1.0], (n, 1))
    d_front = np.column_stack([sine * np.cos(psi), sine * np.sin(psi), cosine])
    d_inner = cosine[:, None] * radial + sine[:, None] * (np.cos(psi)[:, None] * tangent + np.sin(psi)[:, None] * axis)
    local_dir = np.where(front[:, None], d_front, d_inner)
    local_entry = r[:, None] * radial + z[:, None] * axis
    rot = geo.rot[k]                                    # columns: the disk's x, y, z axes in the Mu2e frame
    entry = geo.origin[k] + np.einsum("nij,nj->ni", rot, local_entry)
    direction = np.einsum("nij,nj->ni", rot, local_dir)
    start = entry - direction * (lead_mm / cosine)[:, None]
    if photon_fraction > 0:
        pdg = np.where(rng.random(n) < photon_fraction, CE.PHOTON, pdg)
    p = np.sqrt(T * (T + 2 * CE.mass(pdg)))
    return dict(pdg=pdg, disk=geo.ids[k], face=face, T=T, cosine=cosine, entry=entry, start=start,
                direction=direction, local_entry=local_entry, momentum=direction * p[:, None])


def write_list(g, path, first_event=1):
    """The G4beamline-format list of `draw`'s particles, one per line and event (EventID from `first_event`).
    Returns the number of lines."""
    n = len(g["pdg"])
    with open(path, "w") as f:
        for i in range(n):
            vals = list(g["start"][i]) + list(g["momentum"][i]) + [0.0]
            f.write(" ".join(f"{float(v):.17g}" for v in vals) + f" {int(g['pdg'][i])} {first_event + i} 1 0 1\n")
    return n


def genconfig(list_path):
    """EventGenerator `inputfile` text (SimpleConfig) that reads one particle per event from `list_path` in the Mu2e
    frame and throws if a start is outside the G4 world."""
    return "\n".join([
        "// e+- calorimeter-library gun (stopperfastsim.epm_gun): one particle per event from a G4beamline list",
        "// positions in the extracted frame: pair with geom_common_extracted (calo/fcl/epm_gun_library.fcl)",
        "bool fromG4BLFile.do = true;",
        f'string fromG4BLFile.filename = "{list_path}";',
        "double fromG4BLFile.mean = -1;",
        "bool fromG4BLFile.targetFrame = false;",
        "vector<double> fromG4BLFile.g4beamlineOrigin = { 0., 0., 0. };",
        "bool fromG4BLFile.throwOnOutOfWorld = true;",
        ""])


def summary(g):
    """Counts per species, disk and face, and the T and cosine ranges of a draw."""
    from calofastsim.showers import entrants as E
    out = dict(particles=int(len(g["pdg"])), T_min=float(g["T"].min()), T_max=float(g["T"].max()),
               cos_min=float(g["cosine"].min()))
    for sp, code in (("e-", 11), ("e+", -11), ("gamma", CE.PHOTON)):
        for d in np.unique(g["disk"]):
            for f in (E.FRONT, E.INNER):
                out[f"{sp}_disk{int(d)}_{E.FACE_NAMES[f]}"] = int(((g["pdg"] == code) & (g["disk"] == d) &
                                                                   (g["face"] == f)).sum())
    return out
