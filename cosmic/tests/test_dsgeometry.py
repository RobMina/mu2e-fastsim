"""cosmicfastsim.dsgeometry on a synthetic GDML: G4Regions from the volume tree, labels at points and path lengths
along chords against the analytic solids, the device twin against the reference (float64 here, float32 in a
subprocess)."""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from cosmicfastsim import dsgeometry as G

ROOT = Path(__file__).resolve().parents[2]
NGON = 512
SHELL = (950.0, 970.0, 3000.0)          # rmin, rmax, half length: steel cryostat shell (its own region root)
FOIL = (75.0, 0.1, (-400.0, -200.0, 0.0))   # rmax, half thickness, z of the Al foils in DS2Vacuum
PANEL = (300.0, 300.0, 5.0, 1500.0)     # half x, half y, half z, z: Al box in TrackerMother
HOLE = 20.0                             # a steel plate with a round hole (subtraction) in DS2Vacuum, at z = 2500


def _gdml():
    r = ET.Element("gdml")
    sol = ET.SubElement(r, "solids")
    ET.SubElement(sol, "box", name="WorldBox", x="8000", y="8000", z="10000", lunit="mm")
    ET.SubElement(sol, "tube", name="ShellTube", rmin=str(SHELL[0]), rmax=str(SHELL[1]), z=str(2 * SHELL[2]),
                  deltaphi="360", aunit="deg", lunit="mm")
    ET.SubElement(sol, "tube", name="DS2Tube", rmin="0", rmax=str(SHELL[0]), z=str(2 * SHELL[2]), deltaphi="360",
                  aunit="deg", lunit="mm")
    ET.SubElement(sol, "tube", name="FoilTube", rmin="0", rmax=str(FOIL[0]), z=str(2 * FOIL[1]), deltaphi="360",
                  aunit="deg", lunit="mm")
    ET.SubElement(sol, "tube", name="TrkTube", rmin="0", rmax="700", z="1200", deltaphi="360", aunit="deg",
                  lunit="mm")
    ET.SubElement(sol, "box", name="PanelBox", x=str(2 * PANEL[0]), y=str(2 * PANEL[1]), z=str(2 * PANEL[2]))
    ET.SubElement(sol, "box", name="PlateBox", x="400", y="400", z="10")
    ET.SubElement(sol, "tube", name="HoleTube", rmin="0", rmax=str(HOLE), z="20", deltaphi="360", aunit="deg")
    sub = ET.SubElement(sol, "subtraction", name="PlateWithHole")
    ET.SubElement(sub, "first", ref="PlateBox")
    ET.SubElement(sub, "second", ref="HoleTube")
    st = ET.SubElement(r, "structure")

    def vol(name, mat, solid, kids=()):
        v = ET.SubElement(st, "volume", name=name)
        ET.SubElement(v, "materialref", ref=mat)
        ET.SubElement(v, "solidref", ref=solid)
        for kid, z in kids:
            pv = ET.SubElement(v, "physvol")
            ET.SubElement(pv, "volumeref", ref=kid)
            ET.SubElement(pv, "position", name=kid + "_pos", x="0", y="0", z=str(z), unit="mm")
        return v

    vol("Panel0xa1", "G4_Al", "PanelBox")
    vol("TrackerMother0xa2", "DSVacuum", "TrkTube", [("Panel0xa1", PANEL[3] - 1500.0)])
    vol("Plate0xa4", "StainlessSteel", "PlateWithHole")
    # placements appended in order: the foils get copy-number suffixes as Geant4's exporter writes them
    ds2 = vol("DS2Vacuum0xa5", "DSVacuum", "DS2Tube",
              [("TrackerMother0xa2", 1500.0), ("Plate0xa4", 2500.0)])
    for i, z in enumerate(FOIL[2]):
        name = f"Foil_{i}0xb{i}"
        vol(name, "G4_Al", "FoilTube")
        pv = ET.SubElement(ds2, "physvol")
        ET.SubElement(pv, "volumeref", ref=name)
        ET.SubElement(pv, "position", name=f"f{i}", x="0", y="0", z=str(z))
    vol("DSInnerCryoShell0xa6", "StainlessSteel", "ShellTube")
    vol("World0xa0", "G4_Galactic", "WorldBox", [("DS2Vacuum0xa5", 0.0), ("DSInnerCryoShell0xa6", 0.0)])
    ET.SubElement(ET.SubElement(r, "setup"), "world", ref="World0xa0")
    return r


@pytest.fixture(scope="module")
def gdml(tmp_path_factory):
    p = tmp_path_factory.mktemp("g") / "ds.gdml"
    ET.ElementTree(_gdml()).write(p)
    return p


@pytest.fixture(scope="module")
def geom(gdml):
    return G.DSGeometry.from_gdml(gdml, ngon=NGON)


def _truth(x):
    """Analytic label key per point (None: vacuum)."""
    r = np.hypot(x[:, 0], x[:, 1])
    z = x[:, 2]
    out = np.full(len(x), None, object)
    out[(r > SHELL[0]) & (r < SHELL[1]) & (np.abs(z) < SHELL[2])] = "DSInnerCryoShell|StainlessSteel"
    for zf in FOIL[2]:
        out[(r < FOIL[0]) & (np.abs(z - zf) < FOIL[1])] = "Foil|G4_Al"
    out[(np.abs(x[:, 0]) < PANEL[0]) & (np.abs(x[:, 1]) < PANEL[1]) & (np.abs(z - PANEL[3]) < PANEL[2])] = \
        "Panel|G4_Al"
    out[(np.abs(x[:, 0]) < 200) & (np.abs(x[:, 1]) < 200) & (np.abs(z - 2500) < 5) & (r > HOLE)] = \
        "Plate|StainlessSteel"
    return out


def _near_round_edge(x, tol=0.05):
    r = np.hypot(x[:, 0], x[:, 1])
    return np.any(np.abs(r[:, None] - np.array([SHELL[0], SHELL[1], FOIL[0], HOLE])) < tol, axis=1)


def test_regions_from_the_volume_tree(gdml, geom):
    reg = G.region_of_volumes(gdml)
    assert reg["Panel"] == "TrackerMother" and reg["TrackerMother"] == "TrackerMother"
    assert reg["Foil"] == "DS2Vacuum" and reg["Plate"] == "DS2Vacuum"
    assert reg["DSInnerCryoShell"] == "DSInnerCryoShell" and reg["World"] == G.DEFAULT_REGION
    by = dict(zip(geom.labels, geom.region))
    assert by["Panel|G4_Al"] == "TrackerMother" and by["Foil|G4_Al"] == "DS2Vacuum"
    assert by["DSInnerCryoShell|StainlessSteel"] == "DSInnerCryoShell" and by[G.VACUUM] == G.DEFAULT_REGION
    assert not geom.skipped


def test_locate_matches_the_solids(geom):
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform([-1000, -1000, -3100], [1000, 1000, 3100], (20000, 3)),
              np.c_[rng.uniform(-80, 80, (3000, 2)), rng.choice(FOIL[2], 3000) + rng.uniform(-0.2, 0.2, 3000)],
              np.c_[rng.uniform(-250, 250, (3000, 2)), 2500 + rng.uniform(-6, 6, 3000)]]
    x = x[~_near_round_edge(x)]
    got = np.array([geom.labels[i] for i in geom.locate(x)], object)
    want = np.array([G.VACUUM if t is None else t for t in _truth(x)], object)
    assert (got == want).all(), np.unique(np.c_[got[got != want], want[got != want]], axis=0)[:10]
    assert {"Foil|G4_Al", "Panel|G4_Al", "Plate|StainlessSteel", "DSInnerCryoShell|StainlessSteel"} <= set(got)


def test_columns_against_analytic_chords(geom):
    sh = geom.label_index("DSInnerCryoShell|StainlessSteel")
    # radial chords through the shell at several azimuths: wall length rmax - rmin (n-gon: sagitta < 0.02 mm)
    phi = np.linspace(0, 2 * np.pi, 37)[:-1]
    u = np.c_[np.cos(phi), np.sin(phi), np.zeros_like(phi)]
    c = geom.columns(900.0 * u, 1000.0 * u)
    np.testing.assert_allclose(c[:, sh], SHELL[1] - SHELL[0], atol=0.05)
    np.testing.assert_allclose(c.sum(1), 100.0, rtol=1e-12)
    # along z through the two foils (a hole-free axis) and the plate's hole (no steel)
    f = geom.label_index("Foil|G4_Al")
    c = geom.columns([[10.0, 5.0, -1000.0]], [[10.0, 5.0, 3000.0]])
    np.testing.assert_allclose(c[0, f], len(FOIL[2]) * 2 * FOIL[1], rtol=1e-9)
    np.testing.assert_allclose(c[0, geom.label_index("Panel|G4_Al")], 2 * PANEL[2], rtol=1e-9)
    assert c[0, geom.label_index("Plate|StainlessSteel")] == 0.0
    c = geom.columns([[100.0, 0.0, 2400.0]], [[100.0, 0.0, 2600.0]])
    np.testing.assert_allclose(c[0, geom.label_index("Plate|StainlessSteel")], 10.0, rtol=1e-9)


def test_columns_are_consistent_with_locate(geom):
    """Random short chords: the length per label equals the chord length times the fraction of points there."""
    rng = np.random.default_rng(2)
    x0 = rng.uniform([-1000, -1000, -500], [1000, 1000, 2600], (300, 3))
    x1 = x0 + rng.normal(0, 40, x0.shape)
    c = geom.columns(x0, x1)
    s = np.linspace(0, 1, 1001)[:, None, None]
    pts = (x0[None] + s * (x1 - x0)[None]).reshape(-1, 3)
    lab = geom.locate(pts).reshape(len(s), len(x0))
    L = np.linalg.norm(x1 - x0, axis=1)
    for k in range(geom.n_labels):
        np.testing.assert_allclose(c[:, k], (lab == k).mean(0) * L, atol=L.max() / 150 + 1e-6)


def test_exclude_and_sides_per_solid(gdml):
    """Excluded volumes leave no pieces and are counted; with chord_tol each round solid gets its own sides."""
    g = G.DSGeometry.from_gdml(gdml, ngon=NGON, exclude=r"Foil")
    assert "Foil|G4_Al" not in g.labels
    assert g.skipped[("Foil", "excluded", "G4_Al")] == 3
    assert g.locate(np.array([[0.0, 0.0, -200.0]]))[0] == 0          # a foil point is its mother's (vacuum)
    assert G.ngon_for(2.5, 128, None) == 128
    assert G.ngon_for(2.5, 128, 0.1) == 12
    assert G.ngon_for(1000.0, 128, 0.1) == 128
    assert G.ngon_for(None, 64, 0.1) == 64
    for r in (5.0, 50.0, 300.0):
        n = G.ngon_for(r, 4096, 0.1)
        assert n % 4 == 0 and r * (np.pi / n) ** 2 / 2 <= 0.1 < r * (np.pi / (n - 4)) ** 2 / 2 + 1e-12
    coarse = G.DSGeometry.from_gdml(gdml, ngon=NGON, chord_tol=1.0)
    assert coarse.planes.shape[1] < G.DSGeometry.from_gdml(gdml, ngon=NGON).planes.shape[1]


def test_device_twin_float64(geom):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    d = G.DeviceDSGeometry(geom, cell=100.0, reach=120.0, dtype=jnp.float64)
    rng = np.random.default_rng(3)
    x0 = rng.uniform([-1000, -1000, -3100], [1000, 1000, 3100], (4000, 3))
    x0 = np.r_[x0, np.c_[rng.uniform(-80, 80, (500, 2)), rng.choice(FOIL[2], 500) + rng.uniform(-0.2, 0.2, 500)]]
    x1 = x0 + rng.normal(0, 40, x0.shape).clip(-60, 60)
    np.testing.assert_array_equal(np.asarray(jax.jit(d.locate)(jnp.asarray(x0))), geom.locate(x0))
    np.testing.assert_allclose(np.asarray(jax.jit(d.columns)(jnp.asarray(x0), jnp.asarray(x1))),
                               geom.columns(x0, x1), rtol=1e-12, atol=1e-9)


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp, xml.etree.ElementTree as ET
import cosmicfastsim
from hepsimkernels import precision as dprec
from cosmicfastsim import dsgeometry as G
import test_dsgeometry as T
assert dprec.SINGLE
ET.ElementTree(T._gdml()).write(OUT + ".gdml")
g = G.DSGeometry.from_gdml(OUT + ".gdml", ngon=T.NGON)
d = G.DeviceDSGeometry(g, cell=100.0, reach=120.0, dtype=jnp.float32)
rng = np.random.default_rng(4)
x0 = rng.uniform([-1000, -1000, -3100], [1000, 1000, 3100], (4000, 3))
x1 = x0 + rng.normal(0, 40, x0.shape).clip(-60, 60)
loc = np.asarray(d.locate(jnp.asarray(x0, jnp.float32)))
col = np.asarray(d.columns(jnp.asarray(x0, jnp.float32), jnp.asarray(x1, jnp.float32)))
assert col.dtype == np.float32
np.savez(OUT, loc=loc, col=col, x0=x0, x1=x1)
print("ok")
'''


def test_device_twin_float32(geom, tmp_path):
    pytest.importorskip("jax")
    env = {k: v for k, v in os.environ.items() if k != "MU2EFS_DEVICE_FLOAT"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "cosmic" / "tests"), str(ROOT / "cosmic"), str(ROOT / "core"),
                                         env.get("PYTHONPATH", "")])
    out = str(tmp_path / "f32")
    r = subprocess.run([sys.executable, "-c", f"OUT = {out!r}\n" + FLOAT32], env=env, capture_output=True, text=True,
                       timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    z = np.load(out + ".npz")
    ref_loc = geom.locate(z["x0"])
    near = _near_round_edge(z["x0"], 0.01)
    assert (z["loc"] == ref_loc)[~near].mean() > 0.999
    np.testing.assert_allclose(z["col"], geom.columns(z["x0"], z["x1"]), atol=0.01)
