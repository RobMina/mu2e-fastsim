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

The approximation is the n-gon of round solids (`ngon`, signed_subtree's NGON by default; equal-area polygons) and
the solids signed_local does not support (skipped, listed in `skipped`); cut planes of cutTubes are ignored.
Units: mm.
"""
from dataclasses import dataclass, field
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


def _rmax(solid, solids):
    """Largest radius of a round solid [mm] (tube, cutTube, polycone, booleans of them), None for flat solids."""
    if solid.tag in ("tube", "cutTube"):
        return float(solid.get("rmax"))
    if solid.tag == "polycone":
        return max(float(z.get("rmax")) for z in solid.findall("zplane"))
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
                local = WD.signed_local(solid, solids, ngon_for(_rmax(solid, solids), ngon, chord_tol))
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

    @classmethod
    def from_gdml(cls, gdml_path, mothers=None, bbox=None, roots=REGION_ROOTS, ngon=WD.NGON, exclude=None,
                  chord_tol=None):
        """The pieces of the placed volumes `mothers` (logical volume names, or one name; each with everything below
        it), overlapping bbox ((lo, hi) global corners, mm); default: every volume of the world. exclude, chord_tol:
        as subtree_pieces."""
        pieces, skipped = subtree_pieces(gdml_path, mothers, bbox, ngon, exclude, chord_tol)
        if not pieces:
            raise ValueError(f"no material volumes for {mothers} in {gdml_path}")
        return cls.from_pieces(pieces, region_of_volumes(gdml_path, roots), skipped)

    @classmethod
    def from_pieces(cls, pieces, regions, skipped=None):
        keys = sorted({p[1] for p in pieces})
        labels = [VACUUM] + keys
        idx = {k: i for i, k in enumerate(labels)}
        vol = [VACUUM] + [k.split("|")[0] for k in keys]
        mat = [VACUUM] + [k.split("|")[1] for k in keys]
        reg = [DEFAULT_REGION] + [regions.get(v, DEFAULT_REGION) for v in vol[1:]]
        kmax = max(len(p[2]) for p in pieces)
        planes = np.zeros((len(pieces), kmax, 4))
        planes[:, :, 3] = 1.0                                         # 0 . x <= 1: always true
        for i, p in enumerate(pieces):
            planes[i, :len(p[2])] = p[2]
        return cls(labels, vol, mat, reg, np.array([p[0] for p in pieces], np.int64),
                   np.array([idx[p[1]] for p in pieces], np.int64), planes,
                   np.array([p[3] for p in pieces], float), np.array([p[4] for p in pieces], float), skipped or {})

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
        return np.where(c[np.arange(len(c)), best] > 0, best, 0)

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


def build_grid(geom, cell=100.0, reach=100.0, pad=None):
    """Uniform grid over the pieces' bounding box: (origin [3], cell, shape [3], candidates [ncell, C] (-1 padded))."""
    lo = geom.lo.min(0) - reach
    hi = geom.hi.max(0) + reach
    shape = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
    a = np.floor((geom.lo - reach - lo) / cell).astype(int).clip(0, shape - 1)
    b = np.floor((geom.hi + reach - lo) / cell).astype(int).clip(0, shape - 1)
    lists = [[] for _ in range(int(np.prod(shape)))]
    for p in range(len(geom)):
        ii, jj, kk = (np.arange(a[p, q], b[p, q] + 1) for q in range(3))
        flat = ((ii[:, None, None] * shape[1] + jj[None, :, None]) * shape[2] + kk[None, None, :]).ravel()
        for c in flat:
            lists[c].append(p)
    C = max(1, max(len(x) for x in lists)) if pad is None else pad
    cand = np.full((len(lists), C), -1, np.int64)
    for c, x in enumerate(lists):
        if len(x) > C:
            raise ValueError(f"cell {c} has {len(x)} candidates, more than pad {C}")
        cand[c, :len(x)] = x
    return lo, float(cell), shape, cand


class DeviceDSGeometry:
    """JAX twin of DSGeometry on a candidate grid. `locate(x)`, `columns(x0, x1)` compute in the dtype of x; a chord
    must be no longer than `reach` (checked by `columns` only through the caller's step limit)."""

    def __init__(self, geom, cell=100.0, reach=100.0, dtype=None):
        import jax.numpy as jnp
        self.geom, self.reach = geom, float(reach)
        lo, cell, shape, cand = build_grid(geom, cell, reach)
        dt = jnp.float64 if dtype is None else dtype
        self.n_labels = geom.n_labels
        self.origin = jnp.asarray(lo, dt)
        self.cell = cell
        self.shape = jnp.asarray(shape)
        self.cand = jnp.asarray(cand)
        self.planes = jnp.asarray(np.concatenate([geom.planes, np.tile([[0.0, 0.0, 0.0, -1.0]], (1, geom.planes.shape[1], 1))]), dt)
        self.sign = jnp.asarray(np.r_[geom.sign, 0])                  # the last piece: empty, for padding
        self.label = jnp.asarray(np.r_[geom.label, 0])
        self.empty = len(geom)

    def _cell(self, x):
        import jax.numpy as jnp
        ijk = jnp.floor((x - self.origin.astype(x.dtype)) / self.cell).astype(jnp.int32)
        ok = jnp.all((ijk >= 0) & (ijk < self.shape), axis=-1)
        ijk = jnp.clip(ijk, 0, self.shape - 1)
        flat = (ijk[..., 0] * self.shape[1] + ijk[..., 1]) * self.shape[2] + ijk[..., 2]
        c = self.cand[flat]
        return jnp.where(ok[..., None] & (c >= 0), c, self.empty)

    def locate(self, x):
        """[n] label of each point x [n, 3] (0: vacuum)."""
        import jax
        import jax.numpy as jnp
        c = self._cell(x)                                             # [n, C]
        P = self.planes.astype(x.dtype)[c]                            # [n, C, K, 4]
        eps = 1e-9 if x.dtype == jnp.float64 else 1e-4
        inside = jnp.all(jnp.einsum("nckj,nj->nck", P[..., :3], x) <= P[..., 3] + eps, axis=-1)
        w = jnp.where(inside, self.sign[c], 0)
        cnt = jax.vmap(lambda lab, ww: jnp.zeros(self.n_labels, ww.dtype).at[lab].add(ww))(self.label[c], w)
        best = jnp.argmax(cnt, axis=-1)
        return jnp.where(jnp.take_along_axis(cnt, best[:, None], 1)[:, 0] > 0, best, 0)

    def columns(self, x0, x1):
        """[n, L] path length per label along the chords x0 -> x1 [n, 3] (label 0: the rest), candidates of x0's
        cell."""
        import jax
        import jax.numpy as jnp
        c = self._cell(x0)
        P = self.planes.astype(x0.dtype)[c]
        t = clip(P, x0[:, None], x1[:, None], jnp)                    # [n, C]
        L = jnp.linalg.norm(x1 - x0, axis=-1)
        w = self.sign[c].astype(x0.dtype) * t
        out = jax.vmap(lambda lab, ww: jnp.zeros(self.n_labels, ww.dtype).at[lab].add(ww))(self.label[c], w)
        out = jnp.clip(out, 0.0, None) * L[:, None]
        rest = jnp.clip(L - out[:, 1:].sum(1), 0.0, None)
        return out.at[:, 0].set(rest)


STAGE_C_EXCLUDE = r"TrackerStraw.*|TrackerWire.*"    # the straws: 20,736 x 7 nested tubes (a model of their own)
STAGE_C_MOTHERS = ("DSUpEndWallShell", "DSOuterCryoShell", "DSInnerCryoShell", "DSDownEndWallShell",
                   "DSCryoVacuumRegion", "DS1Vacuum", "DS2Vacuum", "DS3Vacuum", "TS5Vacuum", "Coll51")


def summary(geom, materials=None, cell=100.0, reach=100.0):
    """Counts of one geometry for a check by eye: pieces, labels and pieces per G4Region, materials the registry does
    not have (materials: name -> Material, default mu2efastsim.materials.get), skipped solids, the box and the most
    candidates of a grid cell."""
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
    _, _, shape, cand = build_grid(geom, cell, reach)
    return dict(pieces=len(geom), labels=geom.n_labels, regions=per, missing_materials=missing,
                skipped={f"{k[0]} ({k[1]}, {k[2]})": v for k, v in geom.skipped.items()},
                box=[geom.lo.min(0).tolist(), geom.hi.max(0).tolist()], grid_shape=[int(s) for s in shape],
                max_candidates=int(cand.shape[1]), mean_candidates=float((cand >= 0).sum(1).mean()))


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
    ap.add_argument("--chord-tol", type=float, default=None, help="mm: polygon sides per solid (default: --ngon)")
    ap.add_argument("--probe", action="append", default=[], help="x,y,z: print the label there (repeatable)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    geom = DSGeometry.from_gdml(a.gdml, [m for m in a.mothers.split(",") if m] or None, ngon=a.ngon,
                                exclude=a.exclude or None, chord_tol=a.chord_tol)
    s = summary(geom, cell=a.cell, reach=a.reach)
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
