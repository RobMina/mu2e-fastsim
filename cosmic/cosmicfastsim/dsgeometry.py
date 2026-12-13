"""Geometry of the DS region for stage C: material and G4Region by position, and path length per volume along a chord.

The geometry code is hepsimkernels' (gdml, navigator, navigator_jax); this module wires it to Mu2e: the G4Region
roots, the copy indices of Mu2e's volume names, the tracker straws as the navigator's exact model, Mu2e's material
registry, and the stage-C volume lists.

Source: the Geant4 GDML export, flattened by hepsimkernels.gdml.subtree_pieces into signed convex pieces (round
solids as n-gon prisms, booleans exactly, mother minus daughters exactly) with a 'volume|material' label per piece
(volume: the name without pointer suffix and copy indices, COPY). Vacuum volumes make no pieces: a point inside no
piece is vacuum (label 0), where muons do not interact.

G4Regions (Offline Mu2eG4 Mu2eWorld): one region per key of physics.minRangeRegionCuts, rooted at the logical volume
of that name (and TrackerMother when the tracker runs EM option 4); a daughter belongs to its nearest region-root
ancestor, else to the world's default region. `region_of_volumes` reads that from the GDML tree with REGION_ROOTS;
the region of a label is the region of its volume.

Two twins, same answers:
* `DSGeometry` (hepsimkernels.navigator.Navigator): `locate(x)` -> label per point, `columns(x0, x1)` -> path length
  per label along chords;
* `DeviceDSGeometry` (hepsimkernels.navigator_jax.DeviceNavigator, in the dtype of the positions; tables held in
  float64 unless `dtype` is given): the same on the adaptive candidate grid (`build_grid`), so a chord no longer than
  `reach_at` its start needs only the candidates of its start's leaf; the transport caps each chord by it.

Solids: hepsimkernels.gdml.signed_local (box, tube, cutTube, polycone, xtru by vertical slabs, cone, polyhedra,
torus, rings, booleans). The approximation is the n-gon of round solids (`ngon`, or per solid from `chord_tol`;
equal-area polygons), polycone sections as tubes, and the solids still not supported (skipped, listed in
`skipped`); cut planes of cutTubes are ignored.

Tracker straws: `from_gdml(straws=STAGE_C_STRAWS)` leaves the straw volumes out of the pieces and models them as exact
coaxial cylinders (cosmicfastsim.straws, the navigator's exact model), one label per layer (gas, wall, metal coats,
wire, plating); both twins add their paths and labels.

Materials: `gdml_materials` reads the GDML's material table (density, MEE, element fractions; hepsimkernels.gdml)
and registers the elements it needs in hepsimkernels.materials.ELEMENTS (the kernels read Z and A there);
`materials_lookup` takes the registry's material (mu2efastsim.materials) when it has the name, else the GDML's.
Units: mm.
"""
import numpy as np

from hepsimkernels import gdml as GD, navigator as NV, world as WD
from hepsimkernels.gdml import DEFAULT_REGION, RING, ngon_for, signed_local  # noqa: F401  (re-exported)
from hepsimkernels.navigator import BUCKETS, VACUUM, Grid, build_grid, clip  # noqa: F401  (re-exported)

from . import split as SP

REGION_ROOTS = tuple(SP.region_copies()) + ("TrackerMother", "CalorimeterMother")
COPY = GD.COPY_INDICES          # Mu2e volume names carry copy indices ('TrackerStrawGas_3_12'): stripped for labels


def _leaf(name):
    return GD.leaf(name, COPY)


def region_of_volumes(gdml_path, roots=REGION_ROOTS):
    """{volume name (no pointer suffix, no copy indices): G4Region} from the GDML tree (hepsimkernels.gdml)."""
    return GD.region_of_volumes(gdml_path, roots, copy=COPY)


def subtree_pieces(gdml_path, mothers=None, bbox=None, ngon=WD.NGON, exclude=None, chord_tol=None, **kw):
    """hepsimkernels.gdml.subtree_pieces with Mu2e's copy indices stripped from volume names (unless `copy` is
    given)."""
    kw.setdefault("copy", COPY)
    return GD.subtree_pieces(gdml_path, mothers, bbox, ngon, exclude, chord_tol, **kw)


def gdml_materials(gdml_path):
    """{name: hepsimkernels Material} of the GDML's materials (hepsimkernels.gdml.gdml_materials); the elements they
    use that hepsimkernels.materials.ELEMENTS lacks are added there."""
    from hepsimkernels import materials as HM
    mats, added = GD.gdml_materials(gdml_path)
    HM.ELEMENTS.update(added)
    return mats


def materials_lookup(gdml_path, registry=None):
    """name -> Material: the registry's (default mu2efastsim.materials.get) when it has the name, else the GDML's."""
    if registry is None:
        from mu2efastsim import materials as MF
        registry = MF.get
    return GD.materials_lookup(gdml_materials(gdml_path), registry)


class DSGeometry(NV.Navigator):
    """hepsimkernels.navigator.Navigator with Mu2e's defaults: G4Region roots REGION_ROOTS, copy indices stripped,
    and the tracker straws (cosmicfastsim.straws.Straws) as the exact model (`straws`, `straw_label`)."""

    @classmethod
    def from_gdml(cls, gdml_path, mothers=None, bbox=None, roots=REGION_ROOTS, ngon=WD.NGON, exclude=None,
                  chord_tol=None, straws=None):
        """The pieces of the placed volumes `mothers` (logical volume names, or one name; each with everything below
        it), overlapping bbox ((lo, hi) global corners, mm); default: every volume of the world. exclude, chord_tol:
        as subtree_pieces. straws: the straw volume name (cosmicfastsim.straws), modelled as exact cylinders and
        left out of the pieces."""
        builder = None
        if straws:
            from . import straws as ST
            builder = ST.Straws.from_gdml
        return super().from_gdml(gdml_path, mothers, bbox, roots, ngon, exclude, chord_tol, exact_volume=straws,
                                 exact_builder=builder, copy=COPY)

    @classmethod
    def from_pieces(cls, pieces, regions, skipped=None, straws=None):
        return super().from_pieces(pieces, regions, skipped, straws)

    @property
    def straws(self):
        return self.exact

    @property
    def straw_label(self):
        return self.exact_label


_DEVICE = None


def _device_class():
    """DeviceDSGeometry, built on first use (JAX is imported only then)."""
    global _DEVICE
    if _DEVICE is None:
        import jax.numpy as jnp
        from hepsimkernels import navigator_jax as NJ

        class DeviceDSGeometry(NJ.DeviceNavigator):
            """hepsimkernels.navigator_jax.DeviceNavigator of a DSGeometry, with the straws' device twin
            (cosmicfastsim.straws.DeviceStraws); tables in float64 unless dtype is given (cast to the positions'
            dtype at use)."""

            def __init__(self, geom, cell=100.0, reach=100.0, dtype=None, cap=128, depth=4):
                from .straws import DeviceStraws
                super().__init__(geom, cell, reach, jnp.float64 if dtype is None else dtype, cap, depth,
                                 exact_device=DeviceStraws)

            @property
            def straws(self):
                return self.exact

            @property
            def straw_label(self):
                return self.exact_label

        DeviceDSGeometry.__module__ = __name__
        DeviceDSGeometry.__qualname__ = "DeviceDSGeometry"
        _DEVICE = DeviceDSGeometry
    return _DEVICE


def __getattr__(name):
    if name == "DeviceDSGeometry":
        return _device_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"DeviceDSGeometry"})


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
