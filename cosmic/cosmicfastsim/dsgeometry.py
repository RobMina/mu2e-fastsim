"""Geometry of the DS region for stage C: material and G4Region by position, and path length per volume along a chord.

Source: the Geant4 GDML export, flattened by hepsimkernels.world.signed_subtree into signed convex pieces (round
solids as n-gon prisms, booleans exactly, mother minus daughters exactly) with a 'volume|material' label per piece.
Vacuum volumes make no pieces: a point inside no piece is vacuum (label 0), where muons do not interact.

G4Regions (Offline Mu2eG4 Mu2eWorld): one region per key of physics.minRangeRegionCuts, rooted at the logical volume
of that name (and TrackerMother when the tracker runs EM option 4); a daughter belongs to its nearest region-root
ancestor, else to the world's default region. `region_of_volumes` reads that from the GDML tree; the region of a
label is the region of its volume.

Two twins, same answers:
* `DSGeometry` (NumPy): `locate(x)` -> label per point, `columns(x0, x1)` -> path length per label along chords;
* `DeviceDSGeometry` (JAX, in the dtype of the positions): the same, with a uniform grid of candidate pieces per cell
  (pieces whose box overlaps the cell grown by `reach`), so a chord no longer than `reach` that starts in a cell needs
  only that cell's candidates.

Solids: hepsimkernels.world.signed_local's (box, tube, cutTube, polycone, booleans; rings, rmin > RING rmax, as one
trapezoid per polygon edge), xtru by vertical slabs, plus cone and polyhedra
(exact up to the n-gon: each face planar between z planes) and torus (straight tube segments cut at the joints), also
inside booleans (`signed_local` here). The approximation is the n-gon of round solids (`ngon`, or per solid from
`chord_tol`; equal-area polygons), polycone sections as tubes (hepsimkernels.world), and the solids still not
supported (skipped, listed in `skipped`); cut planes of cutTubes are ignored.

Tracker straws: `from_gdml(straws=STAGE_C_STRAWS)` leaves the straw volumes out of the pieces and models them as exact
coaxial cylinders (cosmicfastsim.straws), one label per layer (gas, wall, metal coats, wire, plating); both twins add
their paths and labels.

Materials: `gdml_materials` reads the GDML's material table (density, MEE, element fractions); `materials_lookup`
takes the registry's material when it has the name, else the GDML's.

The device grid is adaptive (`build_grid`): a level-0 cell with more than `cap` candidate pieces splits into octants
with a shorter reach (at most `depth` levels), and pieces are grouped by plane count, so the calorimeter's crystals
neither pad every lookup nor need the 100 mm reach; the transport caps each chord by `reach_at` its start.
Units: mm.
"""
from dataclasses import dataclass, field
from typing import NamedTuple
import re
import xml.etree.ElementTree as ET

import numpy as np

from hepsimkernels import world as WD

from . import split as SP

VACUUM = "vacuum"
DEFAULT_REGION = "DefaultRegionForTheWorld"
REGION_ROOTS = tuple(SP.region_copies()) + ("TrackerMother", "CalorimeterMother")
_COPY = re.compile(r"(_[0-9]+)+$")


def _leaf(name):
    return _COPY.sub("", WD._strip(name))


def region_of_volumes(gdml_path, roots=REGION_ROOTS):
    """{volume name (no pointer suffix, no copy indices): G4Region} from the GDML tree; a name placed under two
    different regions is refused."""
    root = ET.parse(gdml_path).getroot()
    vols = {v.get("name"): v for v in root.find("structure").findall("volume")}
    roots = set(roots)
    out = {}

    def walk(lv, region):
        for pv in vols[lv].findall("physvol"):
            child = pv.find("volumeref").get("ref")
            n = _leaf(child)
            reg = n if n in roots else region
            if out.setdefault(n, reg) != reg:
                raise ValueError(f"volume {n} is placed in regions {out[n]} and {reg}")
            walk(child, reg)

    top = root.find("setup/world").get("ref")
    out[_leaf(top)] = DEFAULT_REGION
    walk(top, DEFAULT_REGION)
    return out


# ---- solids beyond hepsimkernels.world.signed_local: cone, polyhedra, torus, and booleans of them ----------------

def _wedge(rv0, rv1, ang, z0, z1):
    """Convex piece (P [K, 4], lo, hi) from the z axis out to the polygon with vertices at angles `ang` (a span below
    180 deg) and radius rv0 at z0, rv1 at z1 (each face planar between them); None if both radii are 0."""
    if rv0 <= 0 and rv1 <= 0:
        return None
    c, s = np.cos(ang), np.sin(ang)
    planes = [[0.0, 0.0, 1.0, z1], [0.0, 0.0, -1.0, -z0], [s[0], -c[0], 0.0, 0.0], [-s[-1], c[-1], 0.0, 0.0]]
    for i in range(len(ang) - 1):
        e = np.array([c[i + 1] - c[i], s[i + 1] - s[i], 0.0])
        p0 = np.array([rv0 * c[i], rv0 * s[i], z0])
        p1 = np.array([rv1 * c[i], rv1 * s[i], z1])
        n = np.cross(e, p1 - p0)
        mid = 0.5 * (ang[i] + ang[i + 1])
        if n[0] * np.cos(mid) + n[1] * np.sin(mid) < 0:
            n = -n
        n = n / np.linalg.norm(n)
        planes.append([*n, float(n @ p0)])
    r = max(rv0, rv1)
    xs, ys = np.r_[0.0, r * c], np.r_[0.0, r * s]
    return np.array(planes), np.array([xs.min(), ys.min(), z0]), np.array([xs.max(), ys.max(), z1])


def _frustum(r0, r1, phi0, dphi, z0, z1, ngon, sides=None):
    """Convex pieces [(P, lo, hi)] of the solid from the axis to radius r0 at z0 and r1 at z1, phi in
    [phi0, phi0 + dphi]: wedges of at most 90 deg; round (equal-area polygon of `ngon` sides per turn, as
    hepsimkernels.world) or, with `sides`, the polygon of that many sides whose radii r0, r1 are the distances to the
    faces (G4Polyhedra)."""
    out = []
    if sides:
        th = dphi / sides
        per = max(1, int(np.floor((np.pi / 2) / th + 1e-9)))
        f = 1.0 / np.cos(th / 2)
        k = 0
        while k < sides:
            m = min(per, sides - k)
            ang = phi0 + th * (k + np.arange(m + 1))
            w = _wedge(r0 * f, r1 * f, ang, z0, z1)
            if w is not None:
                out.append(w)
            k += m
        return out
    nw = max(1, int(np.ceil(dphi / (np.pi / 2) - 1e-9)))
    for k in range(nw):
        a0, w = phi0 + k * dphi / nw, dphi / nw
        m = max(2, int(np.ceil(ngon * w / (2 * np.pi))))
        f = np.sqrt((w / m) / np.sin(w / m))
        piece = _wedge(r0 * f, r1 * f, a0 + w * np.arange(m + 1) / m, z0, z1)
        if piece is not None:
            out.append(piece)
    return out


def _cone(solid, ngon, ang):
    hz = 0.5 * float(solid.get("z"))
    phi0, dphi = float(solid.get("startphi", 0)) * ang, float(solid.get("deltaphi", 360)) * ang
    g = lambda k: float(solid.get(k, 0))
    return ([(1, *p) for p in _frustum(g("rmax1"), g("rmax2"), phi0, dphi, -hz, hz, ngon)]
            + [(-1, *p) for p in _frustum(g("rmin1"), g("rmin2"), phi0, dphi, -hz, hz, ngon)])


def _polyhedra(solid, ang):
    phi0, dphi = float(solid.get("startphi", 0)) * ang, float(solid.get("deltaphi", 360)) * ang
    n = int(solid.get("numsides"))
    zp = sorted((float(z.get("z")), float(z.get("rmin", 0)), float(z.get("rmax"))) for z in solid.findall("zplane"))
    out = []
    for (z0, a0, b0), (z1, a1, b1) in zip(zp[:-1], zp[1:]):
        if z1 > z0:
            out += [(1, *p) for p in _frustum(b0, b1, phi0, dphi, z0, z1, 0, n)]
            out += [(-1, *p) for p in _frustum(a0, a1, phi0, dphi, z0, z1, 0, n)]
    return out


def _torus(solid, ngon, ang, chord_tol=None):
    """Straight tube segments along the arc (vertices at the radius that keeps the arc's length), each cut at the
    planes through the torus axis that bisect the joints: the polygonal torus, tiled without overlap. Sides: `ngon`
    per turn for the arc and the tube, or with chord_tol ngon_for of the torus radius (arc) and the tube radius."""
    rmin, rmax, rtor = (float(solid.get(k, 0)) for k in ("rmin", "rmax", "rtor"))
    phi0, dphi = float(solid.get("startphi", 0)) * ang, float(solid.get("deltaphi", 360)) * ang
    n_arc, n_tube = ngon_for(rtor, ngon, chord_tol), ngon_for(rmax, ngon, chord_tol)
    ns = max(2, int(np.ceil(n_arc * dphi / (2 * np.pi))), int(np.ceil(dphi / (np.pi / 2) - 1e-9)))
    dth = dphi / ns
    rv = rtor * (dth / 2) / np.sin(dth / 2)
    z = np.array([0.0, 0.0, 1.0])
    out = []
    for k in range(ns):
        ta, tb = phi0 + k * dth, phi0 + (k + 1) * dth
        pa, pb = rv * np.array([np.cos(ta), np.sin(ta), 0.0]), rv * np.array([np.cos(tb), np.sin(tb), 0.0])
        d = (pb - pa) / np.linalg.norm(pb - pa)
        R = np.column_stack([z, np.cross(d, z), d])
        hl = 0.5 * np.linalg.norm(pb - pa) + rmax * np.tan(dth / 2) + 1.0
        tube = _annulus(rmin, rmax, 0.0, 2 * np.pi, -hl, hl, n_tube)
        cut = np.array([[np.sin(ta), -np.cos(ta), 0.0, 0.0], [-np.sin(tb), np.cos(tb), 0.0, 0.0]])
        for sg, P, lo, hi in WD._move(tube, R, 0.5 * (pa + pb)):
            out.append((sg, np.vstack([P, cut]), lo, hi))
    return out


def _slabs(v):
    """Convex pieces of a simple polygon v [m, 2] by vertical slabs at its vertices' x (trapezoids between the edges
    that cross each slab, paired inside-out), merged along x where the top and bottom edges continue straight: unlike
    a triangle fan, every piece stays as narrow as the outline's own features."""
    v = np.asarray(v, float)
    xs = np.unique(v[:, 0])
    a, b = v, np.roll(v, -1, axis=0)
    out, prev = [], []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        xm = 0.5 * (x0 + x1)
        cross = (a[:, 0] - xm) * (b[:, 0] - xm) < 0
        ea, eb = a[cross], b[cross]
        y0 = ea[:, 1] + (x0 - ea[:, 0]) / (eb[:, 0] - ea[:, 0]) * (eb[:, 1] - ea[:, 1])
        y1 = ea[:, 1] + (x1 - ea[:, 0]) / (eb[:, 0] - ea[:, 0]) * (eb[:, 1] - ea[:, 1])
        o = np.argsort(y0 + y1)
        y0, y1 = y0[o], y1[o]
        cur = []
        for k in range(0, len(o) - 1, 2):
            t = [x0, x1, y0[k], y1[k], y0[k + 1], y1[k + 1]]     # x range, bottom y at x0, x1, top y at x0, x1
            for q in prev:
                if q is not None and abs(q[1] - x0) < 1e-12 and abs(q[3] - t[2]) < 1e-9 and abs(q[5] - t[4]) < 1e-9:
                    sb0 = (q[3] - q[2]) / (q[1] - q[0])
                    st0 = (q[5] - q[4]) / (q[1] - q[0])
                    if abs((t[3] - t[2]) / (x1 - x0) - sb0) < 1e-9 and abs((t[5] - t[4]) / (x1 - x0) - st0) < 1e-9:
                        prev.remove(q)
                        t = [q[0], x1, q[2], t[3], q[4], t[5]]
                        break
            cur.append(t)
        out += prev
        prev = cur
    out += prev
    return [[[t[0], t[2]], [t[1], t[3]], [t[1], t[5]], [t[0], t[4]]] for t in out]


RING = 0.5     # rmin / rmax above which an annulus is built from trapezoids at the ring, not wedges from the axis


def _annulus(rmin, rmax, phi0, dphi, z0, z1, ngon):
    """Signed pieces of an annulus sector: hepsimkernels.world's wedges from the axis (+ rmax, - rmin), or for a ring
    (rmin > RING rmax) one convex trapezoid per polygon edge between the two radii (same equal-area polygons), so
    the pieces stay at the ring instead of covering its bore."""
    if rmin <= RING * rmax:
        return WD._annulus_sector(rmin, rmax, phi0, dphi, z0, z1, ngon)
    out = []
    nw = max(1, int(np.ceil(dphi / (np.pi / 2) - 1e-9)))
    for k in range(nw):                       # the edges of hepsimkernels.world._annulus_sector, wedge by wedge
        w = dphi / nw
        m = max(2, int(np.ceil(ngon * w / (2 * np.pi))))
        ang = phi0 + k * w + w * np.arange(m + 1) / m
        f = np.sqrt((w / m) / np.sin(w / m))
        c, s_ = np.cos(ang) * f, np.sin(ang) * f
        for i in range(m):
            q = [[rmin * c[i], rmin * s_[i]], [rmax * c[i], rmax * s_[i]],
                 [rmax * c[i + 1], rmax * s_[i + 1]], [rmin * c[i + 1], rmin * s_[i + 1]]]
            out.append((1, *WD._prism(q, z0, z1)))
    return out


def _round(solid, ngon, ang):
    """tube / cutTube (cut planes ignored) and polycone (each section as a tube from its smaller rmin to its larger
    rmax), as hepsimkernels.world, through _annulus."""
    phi0, dphi = float(solid.get("startphi", 0)) * ang, float(solid.get("deltaphi", 360)) * ang
    if solid.tag in ("tube", "cutTube"):
        hz = 0.5 * float(solid.get("z"))
        return _annulus(float(solid.get("rmin", 0)), float(solid.get("rmax")), phi0, dphi, -hz, hz, ngon)
    zp = sorted((float(z.get("z")), float(z.get("rmin", 0)), float(z.get("rmax"))) for z in solid.findall("zplane"))
    out = []
    for (z0, a0, b0), (z1, a1, b1) in zip(zp[:-1], zp[1:]):
        if z1 > z0:
            out += _annulus(min(a0, a1), max(b0, b1), phi0, dphi, z0, z1, ngon)
    return out


def _xtru(solid):
    sec = solid.findall("section")
    if len(sec) != 2 or any(float(x.get("scalingFactor", 1)) != 1 for x in sec):
        return None
    v = [[float(p.get("x")), float(p.get("y"))] for p in solid.findall("twoDimVertex")]
    z0, z1 = float(sec[0].get("zPosition")), float(sec[1].get("zPosition"))
    return [(1, *WD._prism(q, z0, z1)) for q in _slabs(v)]


def signed_local(solid, solids, ngon=WD.NGON, chord_tol=None):
    """hepsimkernels.world.signed_local plus cone, polyhedra (exact) and torus (polygonal), also inside booleans;
    None if a part is not supported. chord_tol: the torus's arc and tube sides by ngon_for."""
    tag = solid.tag
    ang = np.pi / 180 if solid.get("aunit", "deg") == "deg" else 1.0
    if tag == "cone":
        return _cone(solid, ngon, ang)
    if tag == "polyhedra":
        return _polyhedra(solid, ang)
    if tag == "torus":
        return _torus(solid, ngon, ang, chord_tol)
    if tag == "xtru":
        return _xtru(solid)
    if tag in ("tube", "cutTube", "polycone"):
        return _round(solid, ngon, ang)
    if tag in ("subtraction", "union", "intersection"):
        A = signed_local(solids[solid.find("first").get("ref")], solids, ngon, chord_tol)
        B = signed_local(solids[solid.find("second").get("ref")], solids, ngon, chord_tol)
        if A is None or B is None or solid.find("rotationref") is not None or solid.find("positionref") is not None:
            return None
        p = solid.find("position")
        if p is not None or solid.find("rotation") is not None:
            t = np.array([float(p.get(a, 0)) for a in "xyz"]) if p is not None else np.zeros(3)
            B = WD._move(B, WD._rot(solid.find("rotation")), t)
        AB = [q for q in (WD._intersect(a, b) for a in A for b in B) if q is not None]
        if tag == "intersection":
            return AB
        neg = [(-s, P, lo, hi) for s, P, lo, hi in AB]
        return A + neg if tag == "subtraction" else A + B + neg
    return WD.signed_local(solid, solids, ngon)


# ---- materials from the GDML material table --------------------------------------------------------------------

_UNIT_D = {"g/cm3": 1.0, "mg/cm3": 1e-3, "kg/m3": 1e-3}


def gdml_materials(gdml_path):
    """{name: hepsimkernels Material} of the GDML's materials, as Geant4 built them: density, mean excitation energy
    (MEE) and element mass fractions (fractions of elements or of other materials, composites by atom count, or Z
    with its atom mass); state 'gas' kept. An element missing from hepsimkernels.materials.ELEMENTS is added there
    as (Z, A from its isotopes). The density-effect parameters are Sternheimer 1971's (no NIST table)."""
    from hepsimkernels import materials as HM
    root = ET.parse(gdml_path).getroot().find("materials")
    if root is None:
        return {}
    iso, elem, raw = {}, {}, {}
    by_z = {}
    for sym, (zz, _) in HM.ELEMENTS.items():
        by_z.setdefault(int(round(zz)), sym)
    for e in root:
        name = e.get("name")
        if e.tag == "isotope":
            iso[name] = (float(e.find("atom").get("value")), e.get("Z"))
        elif e.tag == "element":
            fr = e.findall("fraction")
            if fr:
                A = sum(float(f.get("n")) * iso[f.get("ref")][0] for f in fr) / sum(float(f.get("n")) for f in fr)
            else:
                A = float(e.find("atom").get("value"))
            Z = e.get("Z") or (iso[fr[0].get("ref")][1] if fr else None)
            sym = WD._strip(name)
            if Z is not None:
                sym = by_z.get(int(round(float(Z))), sym)
            if sym not in HM.ELEMENTS:
                zz = float(Z) if Z is not None else None
                if zz is None:
                    raise ValueError(f"element {name}: no Z")
                HM.ELEMENTS[sym] = (zz, A)
            elem[name] = sym
        elif e.tag == "material":
            raw[name] = e
    mats = {}

    def fractions(name):
        e = raw[name]
        if e.get("Z") is not None:
            z = int(round(float(e.get("Z"))))
            sym = by_z.get(z)
            if sym is None:
                sym = f"Z{z}"
                HM.ELEMENTS[sym] = (float(z), float(e.find("atom").get("value")))
            return {sym: 1.0}
        out = {}
        comp = e.findall("composite")
        if comp:
            w = {elem[c.get("ref")]: float(c.get("n")) * HM.ELEMENTS[elem[c.get("ref")]][1] for c in comp}
            tot = sum(w.values())
            return {k: v / tot for k, v in w.items()}
        for f in e.findall("fraction"):
            n, ref = float(f.get("n")), f.get("ref")
            sub = {elem[ref]: 1.0} if ref in elem else fractions(ref)
            for k, v in sub.items():
                out[k] = out.get(k, 0.0) + n * v
        tot = sum(out.values())
        return {k: v / tot for k, v in out.items()}

    for name, e in raw.items():
        d = e.find("D")
        mee = e.find("MEE")
        if d is None or mee is None:
            continue
        rho = float(d.get("value")) * _UNIT_D[d.get("unit", "g/cm3")]
        I = float(mee.get("value")) * {"eV": 1.0, "keV": 1e3}[mee.get("unit", "eV")]
        key = WD._strip(name)
        mats[key] = HM.Material(key, rho, I, fractions(name), state="gas" if e.get("state") == "gas" else "solid")
    return mats


def materials_lookup(gdml_path, registry=None):
    """name -> Material: the registry's (default mu2efastsim.materials.get) when it has the name, else the GDML's."""
    if registry is None:
        from mu2efastsim import materials as MF
        registry = MF.get
    table = gdml_materials(gdml_path)

    def get(name):
        try:
            return registry(name)
        except (KeyError, ValueError):
            if name in table:
                return table[name]
            raise
    return get


def _rmax(solid, solids):
    """Largest radius of a round solid [mm] (tube, cutTube, polycone, booleans of them), None for flat solids."""
    if solid.tag in ("tube", "cutTube"):
        return float(solid.get("rmax"))
    if solid.tag == "polycone":
        return max(float(z.get("rmax")) for z in solid.findall("zplane"))
    if solid.tag == "cone":
        return max(float(solid.get("rmax1", 0)), float(solid.get("rmax2", 0)))
    if solid.tag == "torus":
        return float(solid.get("rtor")) + float(solid.get("rmax"))     # without chord_tol: one ngon for both
    if solid.tag in ("subtraction", "union", "intersection"):
        r = [_rmax(solids[solid.find(k).get("ref")], solids) for k in ("first", "second")]
        r = [x for x in r if x is not None]
        return max(r) if r else None
    return None


def ngon_for(r, ngon=WD.NGON, chord_tol=None):
    """Polygon sides for a round solid of radius r: `ngon`, or with chord_tol [mm] the fewest sides (a multiple of
    4, at least 8, at most ngon) whose equal-area polygon departs from the circle by about chord_tol at most
    (r (pi / n)^2 / 2)."""
    if chord_tol is None or r is None or r <= 0:
        return ngon
    n = int(np.ceil(np.pi * np.sqrt(r / (2.0 * chord_tol)) / 4.0)) * 4
    return int(min(ngon, max(8, n)))


def subtree_pieces(gdml_path, mothers=None, bbox=None, ngon=WD.NGON, exclude=None, chord_tol=None):
    """hepsimkernels.world.signed_subtree with labels, keeping the mothers' own solids: signed global convex pieces
    [(sign, 'volume|material', P, lo, hi)] of every non-vacuum volume in `mothers` (names; None: the whole world) and
    below them, each daughter subtracted from a non-vacuum mother; and the skipped placements. exclude: a regular
    expression of volume names (no pointer suffix, no copy indices) left out with everything below them, counted in
    the skipped placements as solid "excluded" (their mother is not cut by them: they count as its content).
    chord_tol: polygon sides per solid by ngon_for (default: `ngon` for every round solid)."""
    root = ET.parse(gdml_path).getroot()
    vols = {v.get("name"): v for v in root.find("structure").findall("volume")}
    solids = {x.get("name"): x for x in root.find("solids")}
    vac = re.compile(r"AIR|Vacuum|VACUUM|Galactic")
    want = None if mothers is None else ({mothers} if isinstance(mothers, str) else set(mothers))
    out, skipped = [], {}
    skip = None if not exclude else re.compile(exclude)

    def emit(local, R, t, key, sign):
        for sg, P, lo, hi in WD._move(local, R, t):
            if bbox is not None and (np.any(hi < bbox[0]) or np.any(lo > bbox[1])):
                continue
            out.append((sg * sign, key, P, lo, hi))

    def walk(lv, R, t, inside, mkey):
        for pv in vols[lv].findall("physvol"):
            child = pv.find("volumeref").get("ref")
            n = _leaf(child)
            q = pv.find("position")
            pos = np.array([float(q.get(a, 0)) for a in "xyz"]) if q is not None else np.zeros(3)
            R2, t2 = R @ WD._rot(pv.find("rotation")), R @ pos + t
            ins = inside or (want is not None and n in want)
            key = None
            if ins and skip is not None and skip.fullmatch(n):
                k = (n, "excluded", WD._strip(vols[child].find("materialref").get("ref")))
                skipped[k] = skipped.get(k, 0) + 1
                continue
            if ins:
                mat = WD._strip(vols[child].find("materialref").get("ref"))
                solid = solids[vols[child].find("solidref").get("ref")]
                local = signed_local(solid, solids, ngon_for(_rmax(solid, solids), ngon, chord_tol), chord_tol)
                key = None if vac.search(mat) else f"{n}|{mat}"
                if local is None:
                    if key is not None or mkey is not None:
                        k = (n, solid.tag, mat)
                        skipped[k] = skipped.get(k, 0) + 1
                else:
                    if key is not None:
                        emit(local, R2, t2, key, 1)
                    if mkey is not None:
                        emit(local, R2, t2, mkey, -1)
            walk(child, R2, t2, ins, key)

    walk(root.find("setup/world").get("ref"), np.eye(3), np.zeros(3), want is None, None)
    return out, skipped


@dataclass
class DSGeometry:
    """Signed convex pieces with labels. labels[0] is vacuum; material[i], region[i], volume[i] per label.
    sign [P], label [P] (>= 1), planes [P, K, 4] (n . x <= d, padded with always-true planes), lo / hi [P, 3]."""
    labels: list
    volume: list
    material: list
    region: list
    sign: np.ndarray
    label: np.ndarray
    planes: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    skipped: dict = field(default_factory=dict)
    straws: object = None          # cosmicfastsim.straws.Straws, or None
    straw_label: np.ndarray = None  # [layers] label of each straw layer

    @classmethod
    def from_gdml(cls, gdml_path, mothers=None, bbox=None, roots=REGION_ROOTS, ngon=WD.NGON, exclude=None,
                  chord_tol=None, straws=None):
        """The pieces of the placed volumes `mothers` (logical volume names, or one name; each with everything below
        it), overlapping bbox ((lo, hi) global corners, mm); default: every volume of the world. exclude, chord_tol:
        as subtree_pieces. straws: the straw volume name (cosmicfastsim.straws), modelled as exact cylinders and
        left out of the pieces."""
        if straws:
            exclude = re.escape(straws) if not exclude else f"(?:{exclude})|{re.escape(straws)}"
        pieces, skipped = subtree_pieces(gdml_path, mothers, bbox, ngon, exclude, chord_tol)
        st = None
        if straws:
            from . import straws as ST
            st = ST.Straws.from_gdml(gdml_path, straws, mothers, bbox)
            skipped = {k: v for k, v in skipped.items() if k[0] != straws}
        if not pieces and st is None:
            raise ValueError(f"no material volumes for {mothers} in {gdml_path}")
        return cls.from_pieces(pieces, region_of_volumes(gdml_path, roots), skipped, st)

    @classmethod
    def from_pieces(cls, pieces, regions, skipped=None, straws=None):
        keys = sorted({p[1] for p in pieces} | set(straws.keys if straws is not None else ()))
        labels = [VACUUM] + keys
        idx = {k: i for i, k in enumerate(labels)}
        vol = [VACUUM] + [k.split("|")[0] for k in keys]
        mat = [VACUUM] + [k.split("|")[1] for k in keys]
        reg = [DEFAULT_REGION] + [regions.get(v, DEFAULT_REGION) for v in vol[1:]]
        kmax = max([len(p[2]) for p in pieces] + [1])
        planes = np.zeros((len(pieces), kmax, 4))
        planes[:, :, 3] = 1.0                                         # 0 . x <= 1: always true
        for i, p in enumerate(pieces):
            planes[i, :len(p[2])] = p[2]
        lo = np.array([p[3] for p in pieces], float).reshape(-1, 3)
        hi = np.array([p[4] for p in pieces], float).reshape(-1, 3)
        return cls(labels, vol, mat, reg, np.array([p[0] for p in pieces], np.int64),
                   np.array([idx[p[1]] for p in pieces], np.int64), planes, lo, hi, skipped or {}, straws,
                   None if straws is None else np.array([idx[k] for k in straws.keys], np.int64))

    def extent(self):
        """(lo, hi) [3] of the pieces and straws."""
        lo, hi = [self.lo], [self.hi]
        if self.straws is not None:
            slo, shi = self.straws.box()
            lo.append(slo)
            hi.append(shi)
        return np.concatenate(lo).min(0), np.concatenate(hi).max(0)

    def __len__(self):
        return len(self.sign)

    @property
    def n_labels(self):
        return len(self.labels)

    def label_index(self, key):
        return self.labels.index(key)

    def _counts(self, x, chunk=2048):
        """[n, L] signed piece counts per label at points x [n, 3] (pieces tested only where their box holds x)."""
        x = np.atleast_2d(np.asarray(x, float))
        c = np.zeros((len(x), self.n_labels))
        for a in range(0, len(x), chunk):
            xs = x[a:a + chunk]
            inbox = np.all((xs[:, None] >= self.lo[None] - 1e-9) & (xs[:, None] <= self.hi[None] + 1e-9), axis=2)
            for p in np.nonzero(inbox.any(0))[0]:
                rows = np.nonzero(inbox[:, p])[0]
                P = self.planes[p]
                ins = np.all(xs[rows] @ P[:, :3].T <= P[:, 3] + 1e-9, axis=1)
                c[a + rows[ins], self.label[p]] += self.sign[p]
        return c

    def locate(self, x):
        """[n] label of each point (0: vacuum)."""
        c = self._counts(x)
        best = np.argmax(c, axis=1)
        out = np.where(c[np.arange(len(c)), best] > 0, best, 0)
        if self.straws is not None:
            lay = self.straws.locate_layer(x)
            out = np.where(lay > 0, self.straw_label[np.maximum(lay - 1, 0)], out)
        return out

    def columns(self, x0, x1):
        """[n, L] path length per label along the chords x0 -> x1 (label 0: the rest of the chord)."""
        x0, x1 = np.atleast_2d(np.asarray(x0, float)), np.atleast_2d(np.asarray(x1, float))
        L = np.linalg.norm(x1 - x0, axis=1)
        out = np.zeros((len(x0), self.n_labels))
        blo, bhi = np.minimum(x0, x1), np.maximum(x0, x1)
        hit = np.all((bhi[:, None] >= self.lo[None] - 1e-9) & (blo[:, None] <= self.hi[None] + 1e-9), axis=2)
        for q in np.nonzero(hit.any(0))[0]:
            rows = np.nonzero(hit[:, q])[0]
            t = clip(self.planes[q][None], x0[rows], x1[rows])
            out[rows, self.label[q]] += self.sign[q] * t
        out = np.clip(out, 0.0, None) * L[:, None]
        if self.straws is not None:
            sl = self.straws.layer_columns(x0, x1)
            for j, lab in enumerate(self.straw_label):
                out[:, lab] += sl[:, j]
        out[:, 0] = np.clip(L - out[:, 1:].sum(1), 0.0, None)
        return out

    def regions(self):
        """Sorted region names and [L] region index per label."""
        names = sorted(set(self.region))
        return names, np.array([names.index(r) for r in self.region], np.int64)


def clip(P, x0, x1, xp=np):
    """Fraction of the chords x0 -> x1 inside convex pieces: P [..., K, 4], x0 / x1 [..., 3] broadcast -> [...]."""
    d = x1 - x0
    a = xp.einsum("...kj,...j->...k", P[..., :3], d)
    b = P[..., 3] - xp.einsum("...kj,...j->...k", P[..., :3], x0)
    tiny = 1e-300 if xp is np else xp.finfo(a.dtype).tiny
    r = b / xp.where(xp.abs(a) > tiny, a, 1.0)
    lo = xp.max(xp.where(a < -tiny, r, 0.0), axis=-1)
    hi = xp.min(xp.where(a > tiny, r, 1.0), axis=-1)
    par = xp.all((xp.abs(a) > tiny) | (b >= 0), axis=-1)                # chord parallel to a plane and outside it
    return xp.where(par, xp.clip(hi - lo, 0.0, 1.0) * (hi > lo), 0.0)


BUCKETS = (8, 16, 40, 1 << 30)    # pieces grouped by plane count, so boxes are not padded to the widest wedge


class Grid(NamedTuple):
    """Adaptive candidate grid: level-0 cells of size `cell` (nodes 0..ncell-1); a cell with more than `cap`
    candidates splits into 8 octants (consecutive nodes from child[node]), down to `depth` levels. A leaf lists the
    pieces whose box overlaps the leaf grown by its reach, min(reach, leaf size), so a chord from a point of the leaf
    no longer than that reach needs only the leaf's list. lists: per bucket (offsets [nleaf + 1], items)."""
    origin: np.ndarray
    cell: float
    shape: np.ndarray
    depth: int
    child: np.ndarray      # [N] first child node, -1 for a leaf
    leaf: np.ndarray       # [N] leaf index (-1 for an internal node)
    reach: np.ndarray      # [N] reach of the node
    lists: tuple           # per bucket: (offsets [nleaf + 1], items [k]) into the bucket's pieces
    bucket_pieces: tuple   # per bucket: piece indices of the geometry


def _overlap(lo, hi, blo, bhi):
    return np.all((hi >= blo) & (lo <= bhi), axis=-1)


def _touch(P, c, h):
    """[m] False where the cube of centre c [3] or [m, 3] and half-size h lies wholly outside a face plane of the
    piece P [m, K, 4] (then no chord from the cube's inner cell reaches it); padding planes are always true."""
    n = P[..., :3]
    return np.all(np.einsum("mkj,mj->mk", n, np.broadcast_to(c, (len(P), 3))) - h * np.abs(n).sum(-1)
                  <= P[..., 3] + 1e-6, axis=-1)


def build_grid(geom, cell=100.0, reach=100.0, cap=128, depth=4, gain=0.6):
    """Grid of the geometry's pieces (see Grid). A piece is listed in a node when its box overlaps the node grown by
    the node's reach and no face plane of the piece separates it from that cube. A node splits only when the mean
    of its octants' lists is at most `gain` of its own (else large pieces cover the octants too)."""
    lo, hi = geom.extent()
    lo, hi = lo - reach, hi + reach
    shape = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
    a = np.floor((geom.lo - reach - lo) / cell).astype(int).clip(0, shape - 1)
    b = np.floor((geom.hi + reach - lo) / cell).astype(int).clip(0, shape - 1)
    ncell = int(np.prod(shape))
    cells, pieces = [], []
    for p in range(len(geom)):
        ii, jj, kk = (np.arange(a[p, q], b[p, q] + 1) for q in range(3))
        flat = ((ii[:, None, None] * shape[1] + jj[None, :, None]) * shape[2] + kk[None, None, :]).ravel()
        centre = lo + (np.stack(np.unravel_index(flat, tuple(shape)), 1) + 0.5) * cell
        flat = flat[_touch(np.broadcast_to(geom.planes[p], (flat.size,) + geom.planes[p].shape), centre,
                           0.5 * cell + reach)]
        cells.append(flat)
        pieces.append(np.full(flat.size, p))
    cells = np.concatenate(cells) if cells else np.zeros(0, int)
    pieces = np.concatenate(pieces) if pieces else np.zeros(0, int)
    order = np.argsort(cells, kind="stable")
    cells, pieces = cells[order], pieces[order]
    start = np.searchsorted(cells, np.arange(ncell + 1))
    ijk = np.stack(np.unravel_index(np.arange(ncell), tuple(shape)), 1)
    child = [-1] * ncell
    rch = [float(reach)] * ncell
    cand = [None] * ncell
    node_lo = list(lo + ijk * cell)
    node_size = [float(cell)] * ncell
    for c in range(ncell):
        cand[c] = pieces[start[c]:start[c + 1]]
    queue = [(c, 0) for c in range(ncell) if cand[c].size > cap]
    while queue:
        node, d = queue.pop()
        if d >= depth:
            continue
        s2 = node_size[node] / 2
        r2 = min(float(reach), s2)
        cp = cand[node]
        kids = []
        for o in range(8):
            clo = node_lo[node] + np.array([(o >> 2) & 1, (o >> 1) & 1, o & 1]) * s2
            ck = cp[_overlap(geom.lo[cp], geom.hi[cp], clo - r2, clo + s2 + r2)]
            kids.append((clo, ck[_touch(geom.planes[ck], clo + 0.5 * s2, 0.5 * s2 + r2)]))
        if sum(k[1].size for k in kids) > 8 * gain * cp.size:
            continue                      # large pieces cover the octants too: splitting would not shorten the list
        base = len(child)
        child[node] = base
        for o, (clo, ck) in enumerate(kids):
            child.append(-1)
            rch.append(r2)
            cand.append(ck)
            node_lo.append(clo)
            node_size.append(s2)
            if ck.size > cap:
                queue.append((base + o, d + 1))
        cand[node] = None
    child = np.array(child, np.int64)
    leaves = np.flatnonzero(child < 0)
    leaf = np.full(child.size, -1, np.int64)
    leaf[leaves] = np.arange(leaves.size)
    nplanes = np.array([int((np.abs(P[:, :3]).sum(1) > 0).sum()) for P in geom.planes]) if len(geom) else np.zeros(0)
    kb = np.searchsorted(np.array(BUCKETS), nplanes)
    lists, bp = [], []
    for k in range(len(BUCKETS)):
        mine = np.flatnonzero(kb == k)
        local = np.full(len(geom), -1, np.int64)
        local[mine] = np.arange(mine.size)
        per = [local[cand[n]] for n in leaves]
        per = [x[x >= 0] for x in per]
        off = np.r_[0, np.cumsum([x.size for x in per])].astype(np.int64)
        lists.append((off, np.concatenate(per).astype(np.int64) if per else np.zeros(0, np.int64)))
        bp.append(mine)
    return Grid(lo, float(cell), shape, int(depth), child, leaf, np.array(rch), tuple(lists), tuple(bp))


class DeviceDSGeometry:
    """JAX twin of DSGeometry on an adaptive candidate grid (build_grid). `locate(x)`, `columns(x0, x1)` compute in
    the dtype of x; a chord from x0 must be no longer than `reach_at(x0)` (the leaf's reach; the transport caps its
    steps by it)."""

    def __init__(self, geom, cell=100.0, reach=100.0, dtype=None, cap=128, depth=4):
        import jax.numpy as jnp
        self.geom, self.reach = geom, float(reach)
        g = build_grid(geom, cell, reach, cap, depth)
        self.grid = g
        dt = jnp.float64 if dtype is None else dtype
        self.n_labels = geom.n_labels
        self.origin = jnp.asarray(g.origin, dt)
        self.cell = g.cell
        self.shape = jnp.asarray(g.shape)
        self.depth = g.depth
        self.child = jnp.asarray(g.child)
        self.leaf = jnp.asarray(g.leaf)
        self.node_reach = jnp.asarray(g.reach, dt)
        self.buckets = []
        for (off, items), mine in zip(g.lists, g.bucket_pieces):
            if mine.size == 0:
                continue
            cnt = np.diff(off)
            C = max(1, int(cnt.max()))
            K = max(1, int(max((np.abs(geom.planes[p][:, :3]).sum(1) > 0).sum() for p in mine)))
            P = np.zeros((mine.size + 1, K, 4))
            P[:, :, 3] = 1.0
            for i, p in enumerate(mine):
                rows = geom.planes[p][np.abs(geom.planes[p][:, :3]).sum(1) > 0]
                P[i, :len(rows)] = rows
            P[-1, 0] = [0.0, 0.0, 0.0, -1.0]                      # the last piece: empty, for padding
            self.buckets.append(dict(off=jnp.asarray(off[:-1]), cnt=jnp.asarray(cnt), items=jnp.asarray(
                np.r_[items, mine.size]), C=C, empty=mine.size, planes=jnp.asarray(P, dt),
                sign=jnp.asarray(np.r_[geom.sign[mine], 0]), label=jnp.asarray(np.r_[geom.label[mine], 0])))
        self.max_candidates = sum(b["C"] for b in self.buckets)
        self.straws = None
        if geom.straws is not None:                              # exact straws on the level-0 cells (reach: reach)
            from .straws import DeviceStraws
            self.straws = DeviceStraws(geom.straws, g.origin, g.cell, g.shape, reach, dt)
            self.straw_label = jnp.asarray(geom.straw_label)

    def _node(self, x):
        import jax.numpy as jnp
        org = self.origin.astype(x.dtype)
        ijk = jnp.floor((x - org) / self.cell).astype(jnp.int32)
        ok = jnp.all((ijk >= 0) & (ijk < self.shape), axis=-1)
        ijk = jnp.clip(ijk, 0, self.shape - 1)
        node = (ijk[..., 0] * self.shape[1] + ijk[..., 1]) * self.shape[2] + ijk[..., 2]
        lo = org + ijk.astype(x.dtype) * self.cell
        size = jnp.full(x.shape[:-1], self.cell, x.dtype)
        for _ in range(self.depth):
            ch = self.child[node]
            inner = ch >= 0
            s2 = 0.5 * size
            o = (x - lo >= s2[..., None]).astype(jnp.int32)
            nxt = ch + o[..., 0] * 4 + o[..., 1] * 2 + o[..., 2]
            lo = jnp.where(inner[..., None], lo + o.astype(x.dtype) * s2[..., None], lo)
            size = jnp.where(inner, s2, size)
            node = jnp.where(inner, nxt, node)
        return node, ok

    def reach_at(self, x):
        """[n] the longest chord from x [n, 3] that columns() resolves (the geometry's reach outside the grid)."""
        import jax.numpy as jnp
        node, ok = self._node(x)
        return jnp.where(ok, self.node_reach.astype(x.dtype)[node], self.reach)

    def _cands(self, x):
        """Per bucket: candidate piece indices [n, C] of the leaf of x (the empty piece where none)."""
        import jax.numpy as jnp
        node, ok = self._node(x)
        lf = jnp.maximum(self.leaf[node], 0)
        out = []
        for b in self.buckets:
            i = jnp.arange(b["C"])
            use = ok[:, None] & (i[None, :] < b["cnt"][lf][:, None])
            idx = jnp.where(use, b["off"][lf][:, None] + i[None, :], b["items"].shape[0] - 1)
            out.append((b, jnp.where(use, b["items"][idx], b["empty"])))
        return out

    def _labels(self, b, c, w):
        import jax
        import jax.numpy as jnp
        return jax.vmap(lambda lab, ww: jnp.zeros(self.n_labels, ww.dtype).at[lab].add(ww))(b["label"][c], w)

    def locate(self, x):
        """[n] label of each point x [n, 3] (0: vacuum)."""
        import jax.numpy as jnp
        eps = 1e-9 if x.dtype == jnp.float64 else 1e-4
        cnt = jnp.zeros((x.shape[0], self.n_labels), jnp.int32)
        for b, c in self._cands(x):
            P = b["planes"].astype(x.dtype)[c]                         # [n, C, K, 4]
            inside = jnp.all(jnp.einsum("nckj,nj->nck", P[..., :3], x) <= P[..., 3] + eps, axis=-1)
            cnt = cnt + self._labels(b, c, jnp.where(inside, b["sign"][c], 0))
        best = jnp.argmax(cnt, axis=-1)
        out = jnp.where(jnp.take_along_axis(cnt, best[:, None], 1)[:, 0] > 0, best, 0)
        if self.straws is not None:
            lay = self.straws.locate_layer(x)
            out = jnp.where(lay > 0, self.straw_label[jnp.maximum(lay - 1, 0)], out)
        return out

    def locate_chord(self, x0, pts):
        """[n, T] labels of the points pts [n, T, 3] on the chords from x0 [n, 3] (each within reach_at(x0) of x0),
        tested against the candidates of x0's leaf as columns() does: one gather of the candidates per chord, the
        points one at a time (lax.scan), so the memory is that of one locate of n points, not of n T."""
        import jax
        import jax.numpy as jnp
        eps = 1e-9 if x0.dtype == jnp.float64 else 1e-4
        cands = self._cands(x0)
        Ps = [b["planes"].astype(x0.dtype)[c] for b, c in cands]                  # [n, C, K, 4] per bucket

        def one(_, x):
            cnt = jnp.zeros((x.shape[0], self.n_labels), jnp.int32)
            for (b, c), P in zip(cands, Ps):
                inside = jnp.all(jnp.einsum("nckj,nj->nck", P[..., :3], x) <= P[..., 3] + eps, axis=-1)
                cnt = cnt + self._labels(b, c, jnp.where(inside, b["sign"][c], 0))
            best = jnp.argmax(cnt, axis=-1)
            out = jnp.where(jnp.take_along_axis(cnt, best[:, None], 1)[:, 0] > 0, best, 0)
            if self.straws is not None:
                lay = self.straws.locate_layer(x)
                out = jnp.where(lay > 0, self.straw_label[jnp.maximum(lay - 1, 0)], out)
            return None, out
        return jax.lax.scan(one, None, jnp.swapaxes(pts, 0, 1))[1].T

    def columns(self, x0, x1):
        """[n, L] path length per label along the chords x0 -> x1 [n, 3] (label 0: the rest), candidates of x0's
        leaf."""
        import jax.numpy as jnp
        L = jnp.linalg.norm(x1 - x0, axis=-1)
        out = jnp.zeros((x0.shape[0], self.n_labels), x0.dtype)
        for b, c in self._cands(x0):
            t = clip(b["planes"].astype(x0.dtype)[c], x0[:, None], x1[:, None], jnp)
            out = out + self._labels(b, c, b["sign"][c].astype(x0.dtype) * t)
        out = jnp.clip(out, 0.0, None) * L[:, None]
        if self.straws is not None:
            out = out.at[:, self.straw_label].add(self.straws.layer_columns(x0, x1))
        rest = jnp.clip(L - out[:, 1:].sum(1), 0.0, None)
        return out.at[:, 0].set(rest)


STAGE_C_EXCLUDE = r"TrackerStraw.*|TrackerWire.*"    # the straws' volumes: left out of the pieces
STAGE_C_STRAWS = "TrackerStrawGas"                   # the straws (20,736 x 7 nested tubes): cosmicfastsim.straws
STAGE_C_MOTHERS = ("DSUpEndWallShell", "DSOuterCryoShell", "DSInnerCryoShell", "DSDownEndWallShell",
                   "DSCryoVacuumRegion", "DS1Vacuum", "DS2Vacuum", "DS3Vacuum", "TS5Vacuum", "Coll51")


def summary(geom, materials=None, cell=100.0, reach=100.0, cap=128, depth=4):
    """Counts of one geometry for a check by eye: pieces, labels and pieces per G4Region, materials the lookup does
    not have (materials: name -> Material, default mu2efastsim.materials.get), skipped solids, the box, and the
    candidate grid (build_grid: leaves, reach per level, candidates per leaf and bucket)."""
    if materials is None:
        from mu2efastsim import materials as MF
        materials = MF.get
    missing = []
    for m in sorted(set(geom.material) - {VACUUM}):
        try:
            materials(m)
        except (KeyError, ValueError):
            missing.append(m)
    per = {}
    for r in sorted(set(geom.region)):
        labs = np.flatnonzero(np.array(geom.region) == r)
        per[r] = dict(labels=int(labs.size), pieces=int(np.isin(geom.label, labs).sum()))
    g = build_grid(geom, cell, reach, cap, depth)
    leaves = g.child < 0
    cnt = [np.diff(off) for off, _ in g.lists]
    tot = np.sum(cnt, axis=0)
    return dict(pieces=len(geom), labels=geom.n_labels, regions=per, missing_materials=missing,
                skipped={f"{k[0]} ({k[1]}, {k[2]})": v for k, v in geom.skipped.items()},
                box=[geom.lo.min(0).tolist(), geom.hi.max(0).tolist()], grid_shape=[int(s) for s in g.shape],
                leaves=int(leaves.sum()), leaf_reach={f"{r:g}": int((g.reach[leaves] == r).sum())
                                                      for r in np.unique(g.reach[leaves])},
                candidates_per_bucket={f"<={b}": dict(max=int(c.max()) if c.size else 0, mean=float(c.mean()) if c.size
                                                      else 0.0) for b, c in zip(BUCKETS, cnt)},
                max_candidates=int(tot.max()), mean_candidates=float(tot.mean()), straws=_straw_summary(geom, g, reach))


def _straw_summary(geom, g, reach):
    st = geom.straws
    if st is None:
        return None
    from .straws import panel_candidates
    cand = panel_candidates(st, g.origin, g.cell, g.shape, reach)
    lo, hi = st.box()
    return dict(panels=int(len(st.count)), straws=st.n_straws, layers=dict(zip(st.keys, np.diff(st.radii).tolist())),
                outer_radius=st.rmax, window=st.window(reach + 2 * st.rmax), panels_per_cell=dict(
                    max=int(cand.shape[1]), mean=float((cand >= 0).sum(1).mean())),
                box=[lo.min(0).tolist(), hi.max(0).tolist()])


def main(argv=None):
    import argparse
    import json
    import time
    ap = argparse.ArgumentParser(description="summary of the stage-C DS geometry built from a GDML export")
    ap.add_argument("gdml")
    ap.add_argument("--mothers", default=",".join(STAGE_C_MOTHERS), help="comma-separated placed volumes ('' = all)")
    ap.add_argument("--ngon", type=int, default=WD.NGON)
    ap.add_argument("--cell", type=float, default=100.0)
    ap.add_argument("--reach", type=float, default=100.0)
    ap.add_argument("--exclude", default=STAGE_C_EXCLUDE, help="regular expression of volumes left out ('' = none)")
    ap.add_argument("--straws", default=STAGE_C_STRAWS, help="straw volume modelled as exact cylinders ('' = none)")
    ap.add_argument("--chord-tol", type=float, default=None, help="mm: polygon sides per solid (default: --ngon)")
    ap.add_argument("--cap", type=int, default=128, help="candidates per grid leaf before it splits")
    ap.add_argument("--depth", type=int, default=4, help="most octant levels below the level-0 cells")
    ap.add_argument("--probe", action="append", default=[], help="x,y,z: print the label there (repeatable)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    geom = DSGeometry.from_gdml(a.gdml, [m for m in a.mothers.split(",") if m] or None, ngon=a.ngon,
                                exclude=a.exclude or None, chord_tol=a.chord_tol, straws=a.straws or None)
    s = summary(geom, materials_lookup(a.gdml), cell=a.cell, reach=a.reach, cap=a.cap, depth=a.depth)
    s["build_seconds"] = time.perf_counter() - t0
    if a.probe:
        pts = np.array([[float(v) for v in p.split(",")] for p in a.probe])
        s["probes"] = {p: geom.labels[i] + " / " + geom.region[i] for p, i in zip(a.probe, geom.locate(pts))}
    print(json.dumps(s, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(s, f, indent=1)


if __name__ == "__main__":
    main()
