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

from hepsimkernels import world as WD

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
from hepsimkernels import world as WD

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


# ---- cone, polyhedra, torus; GDML materials; the adaptive grid -------------------------------------------------

def _count(pieces, x):
    """Signed piece count at points x [n, 3] of signed local pieces [(sign, P, lo, hi)]."""
    c = np.zeros(len(x))
    for s, P, lo, hi in pieces:
        c += s * np.all(x @ P[:, :3].T <= P[:, 3] + 1e-9, axis=1)
    return c


def _solid(tag, **kw):
    return ET.Element(tag, {k: str(v) for k, v in kw.items()})


def test_cone_polyhedra_torus_against_the_solids():
    rng = np.random.default_rng(5)
    # hollow cone frustum: rmin 20 -> 40, rmax 100 -> 60 over z in [-50, 50], 270 deg from 30 deg
    cone = _solid("cone", rmin1=20, rmax1=100, rmin2=40, rmax2=60, z=100, startphi=30, deltaphi=270, aunit="deg")
    x = rng.uniform([-110, -110, -60], [110, 110, 60], (40000, 3))
    r, z = np.hypot(x[:, 0], x[:, 1]), x[:, 2]
    phi = np.mod(np.degrees(np.arctan2(x[:, 1], x[:, 0])) - 30, 360)
    f = (z + 50) / 100
    truth = (np.abs(z) < 50) & (r < 100 + f * (60 - 100)) & (r > 20 + f * (40 - 20)) & (phi < 270)
    got = _count(G.signed_local(cone, {}, 512), x) > 0
    edge = (np.abs(r - (100 - 40 * f)) < 0.3) | (np.abs(r - (20 + 20 * f)) < 0.3) | (np.abs(phi) < 0.3) | \
        (np.abs(phi - 270) < 0.3) | (np.abs(np.abs(z) - 50) < 0.3)
    assert np.array_equal(got[~edge], truth[~edge])
    # hexagonal polyhedra, tapered: tangent radii rmax 50 -> 80, rmin 10 over z in [0, 40]: exact
    poly = _solid("polyhedra", startphi=0, deltaphi=360, numsides=6, aunit="deg")
    for zz, rmax in ((0, 50), (40, 80)):
        poly.append(_solid("zplane", z=zz, rmin=10, rmax=rmax))
    x = rng.uniform([-95, -95, -5], [95, 95, 45], (40000, 3))
    a = np.mod(np.arctan2(x[:, 1], x[:, 0]), np.pi / 3) - np.pi / 6     # angle from the face normal
    t = np.hypot(x[:, 0], x[:, 1]) * np.cos(a)                          # distance to the face plane's line
    rm = 50 + 30 * x[:, 2] / 40
    truth = (x[:, 2] > 0) & (x[:, 2] < 40) & (t < rm) & (t > 10)
    edge = (np.abs(t - rm) < 1e-6) | (np.abs(t - 10) < 1e-6)
    assert np.array_equal((_count(G.signed_local(poly, {}), x) > 0)[~edge], truth[~edge])
    # quarter torus: rtor 300, tube 10..25, phi 0..90
    tor = _solid("torus", rmin=10, rmax=25, rtor=300, startphi=0, deltaphi=90, aunit="deg")
    pieces = G.signed_local(tor, {}, 256)
    x = rng.uniform([-30, -30, -30], [330, 330, 30], (200000, 3))
    rho = np.hypot(np.hypot(x[:, 0], x[:, 1]) - 300, x[:, 2])
    ph = np.degrees(np.arctan2(x[:, 1], x[:, 0]))
    truth = (rho < 25) & (rho > 10) & (ph > 0) & (ph < 90)
    got = _count(pieces, x)
    assert got.max() <= 1 and got.min() >= 0                            # segments tile without overlap
    edge = (np.abs(rho - 25) < 0.5) | (np.abs(rho - 10) < 0.5) | (np.abs(ph) < 0.2) | (np.abs(ph - 90) < 0.2)
    assert np.mean(got[~edge].astype(bool) != truth[~edge]) < 1e-3
    vol = 360 * 360 * 60 * got.mean()
    assert vol == pytest.approx(np.pi * (25 ** 2 - 10 ** 2) * 2 * np.pi * 300 / 4, rel=0.02)
    # inside a boolean: the cone minus a box
    sub = ET.Element("subtraction", name="ConeCut")
    ET.SubElement(sub, "first", ref="C")
    ET.SubElement(sub, "second", ref="B")
    sols = {"C": cone, "B": _solid("box", x=400, y=400, z=50)}
    x = rng.uniform([-110, -110, -60], [110, 110, 60], (20000, 3))
    want = (_count(G.signed_local(cone, {}, 512), x) > 0) & (np.abs(x[:, 2]) >= 25)
    near = np.abs(np.abs(x[:, 2]) - 25) < 1e-6
    assert np.array_equal((_count(G.signed_local(sub, sols, 512), x) > 0)[~near], want[~near])


MATS = """<gdml><materials>
<isotope N="27" Z="13" name="Al270x1"><atom unit="g/mole" value="26.9815"/></isotope>
<isotope N="1" Z="1" name="H10x2"><atom unit="g/mole" value="1.00782"/></isotope>
<isotope N="2" Z="1" name="H20x3"><atom unit="g/mole" value="2.0141"/></isotope>
<isotope N="12" Z="6" name="C120x4"><atom unit="g/mole" value="12"/></isotope>
<isotope N="93" Z="41" name="Nb930x5"><atom unit="g/mole" value="92.9064"/></isotope>
<element name="Al0x10"><fraction n="1" ref="Al270x1"/></element>
<element name="H0x11"><fraction n="0.999885" ref="H10x2"/><fraction n="0.000115" ref="H20x3"/></element>
<element name="C0x12"><fraction n="1" ref="C120x4"/></element>
<element name="Nb0x13"><fraction n="1" ref="Nb930x5"/></element>
<material name="Poly0x20" state="solid"><MEE unit="eV" value="57.4"/><D unit="g/cm3" value="0.94"/>
  <composite n="2" ref="H0x11"/><composite n="1" ref="C0x12"/></material>
<material name="Mix0x21" state="solid"><MEE unit="eV" value="150"/><D unit="g/cm3" value="2.0"/>
  <fraction n="0.5" ref="Poly0x20"/><fraction n="0.3" ref="Al0x10"/><fraction n="0.2" ref="Nb0x13"/></material>
<material Z="13" name="TargetAl0x22" state="solid"><MEE unit="eV" value="166"/><D unit="g/cm3" value="2.699"/>
  <atom unit="g/mole" value="26.9815"/></material>
<material name="Gas0x23" state="gas"><MEE unit="eV" value="100"/><D unit="mg/cm3" value="1.7"/>
  <fraction n="1" ref="C0x12"/></material>
</materials></gdml>"""


def test_gdml_materials(tmp_path):
    from hepsimkernels import materials as HM
    p = tmp_path / "m.gdml"
    p.write_text(MATS)
    m = G.gdml_materials(p)
    poly = m["Poly"]
    wh = 2 * HM.ELEMENTS["H"][1] / (2 * HM.ELEMENTS["H"][1] + HM.ELEMENTS["C"][1])
    assert poly.rho == 0.94 and poly.I_eV == 57.4 and poly.fractions["H"] == pytest.approx(wh)
    mix = m["Mix"]
    assert sum(mix.fractions.values()) == pytest.approx(1.0)
    assert mix.fractions["C"] == pytest.approx(0.5 * (1 - wh)) and mix.fractions["Nb"] == pytest.approx(0.2)
    assert HM.ELEMENTS["Nb"][0] == 41
    assert m["TargetAl"].fractions == {"Al": 1.0} and m["Gas"].state == "gas" and m["Gas"].rho == pytest.approx(1.7e-3)
    get = G.materials_lookup(p, registry=HM.get)
    assert get("G4_Al") is HM.ALUMINIUM and get("Mix") == mix
    with pytest.raises(KeyError):
        get("Nothing")


def _dense_geometry():
    """A big steel tube and a 20 x 20 x 2 block of 9 mm Al cubes (pitch 10 mm): one level-0 cell is crowded."""
    rng = np.random.default_rng(3)
    pieces = [(s, "Shell|StainlessSteel", P, lo, hi)
              for s, P, lo, hi in WD.signed_local(_solid("tube", rmin=500, rmax=520, z=2000, deltaphi=360,
                                                         aunit="deg"), {}, 64)]
    for i in range(20):
        for j in range(20):
            for k in range(2):
                c = np.array([i * 10.0 + 5, j * 10.0 + 5, k * 10.0 + 5])
                planes = np.array([[1, 0, 0, c[0] + 4.5], [-1, 0, 0, -c[0] + 4.5], [0, 1, 0, c[1] + 4.5],
                                   [0, -1, 0, -c[1] + 4.5], [0, 0, 1, c[2] + 4.5], [0, 0, -1, -c[2] + 4.5]], float)
                pieces.append((1, "Crystal|G4_Al", planes, c - 4.5, c + 4.5))
    return G.DSGeometry.from_pieces(pieces, {}), rng


def test_adaptive_grid_matches_the_reference():
    jnp = pytest.importorskip("jax.numpy")
    geom, rng = _dense_geometry()
    d = G.DeviceDSGeometry(geom, cell=100.0, reach=100.0, dtype=jnp.float64, cap=32, depth=4)
    g = d.grid
    assert (g.child >= 0).any() and g.reach.min() < 100.0
    assert max(int(np.diff(off).max()) for off, _ in g.lists if off.size > 1) <= 4 * 32
    x = np.r_[rng.uniform([-10, -10, -10], [210, 210, 30], (3000, 3)), rng.uniform(-600, 600, (2000, 3))]
    np.testing.assert_array_equal(np.asarray(d.locate(jnp.asarray(x))), geom.locate(x))
    reach = np.asarray(d.reach_at(jnp.asarray(x)))
    assert reach[:3000].min() < 100.0
    u = rng.normal(size=x.shape)
    x1 = x + u / np.linalg.norm(u, axis=1)[:, None] * (reach * rng.uniform(0.2, 1.0, len(x)))[:, None]
    np.testing.assert_allclose(np.asarray(d.columns(jnp.asarray(x), jnp.asarray(x1))), geom.columns(x, x1),
                               atol=1e-9)
    fr = rng.uniform(0, 1, (len(x), 5))                         # points on the chords, located from x's leaf
    pts = x[:, None] + fr[..., None] * (x1 - x)[:, None]
    np.testing.assert_array_equal(np.asarray(d.locate_chord(jnp.asarray(x), jnp.asarray(pts))),
                                  geom.locate(pts.reshape(-1, 3)).reshape(len(x), 5))


def _even_odd(v, p):
    v = np.asarray(v, float)
    a, b = v, np.roll(v, -1, axis=0)
    inside = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(a, b):
        c = (y0 > p[:, 1]) != (y1 > p[:, 1])
        xi = x0 + (p[:, 1] - y0) * (x1 - x0) / np.where(y1 != y0, y1 - y0, 1.0)
        inside ^= c & (p[:, 0] < xi)
    return inside


def test_xtru_slabs_are_exact_and_few():
    """A stepped ring outline (outer and inner staircases joined by a cut) and a slanted non-convex outline: the
    slab pieces give the polygon exactly, the stairs in about one piece per step and side."""
    rng = np.random.default_rng(9)
    outer = [(0, 0), (100, 0), (100, 20), (80, 20), (80, 40), (60, 40), (60, 60), (0, 60)]
    slant = [(0, 0), (50, 10), (100, 0), (70, 50), (100, 100), (30, 80), (0, 100), (20, 50)]
    for v, most in ((outer, 6), (slant, 12)):
        x = ET.Element("xtru")
        for px, py in v:
            x.append(_solid("twoDimVertex", x=px, y=py))
        x.append(_solid("section", zOrder=0, zPosition=-5, xOffset=0, yOffset=0, scalingFactor=1))
        x.append(_solid("section", zOrder=1, zPosition=5, xOffset=0, yOffset=0, scalingFactor=1))
        pieces = G.signed_local(x, {})
        assert len(pieces) <= most
        p = np.c_[rng.uniform(-5, 105, (20000, 2)), rng.uniform(-6, 6, 20000)]
        got = _count(pieces, p)
        assert got.max() <= 1
        truth = _even_odd(v, p[:, :2]) & (np.abs(p[:, 2]) < 5)
        edge = np.abs(np.abs(p[:, 2]) - 5) < 1e-9
        assert np.array_equal(got[~edge] > 0, truth[~edge])


def test_rings_are_trapezoids_at_the_ring():
    """A tube with rmin > RING rmax is built from one trapezoid per polygon edge: the same polygonal solid as
    hepsimkernels.world's axis wedges, with no piece reaching into the bore."""
    rng = np.random.default_rng(11)
    tube = _solid("tube", rmin=900, rmax=1000, z=200, startphi=10, deltaphi=300, aunit="deg")
    ring = G.signed_local(tube, {}, 64)
    assert all(s == 1 for s, *_ in ring) and len(ring) == 4 * int(np.ceil(64 * 75 / 360))
    assert all(np.hypot(max(lo[0], -hi[0], 0), max(lo[1], -hi[1], 0)) > 600 for _, _, lo, hi in ring)
    x = rng.uniform([-1010, -1010, -110], [1010, 1010, 110], (200000, 3))
    want = _count(WD.signed_local(tube, {}, 64), x)
    got = _count(ring, x)
    assert got.max() <= 1 and np.array_equal(got, want)
    # a thin polycone section too
    pc = _solid("polycone", startphi=0, deltaphi=360, aunit="deg")
    for zz in (0, 30):
        pc.append(_solid("zplane", z=zz, rmin=400, rmax=420))
    assert np.array_equal(_count(G.signed_local(pc, {}, 128), x), _count(WD.signed_local(pc, {}, 128), x))


def test_grid_drops_pieces_a_face_plane_separates():
    """A thin ring's trapezoids are not candidates of cells in its bore, though their boxes overlap them."""
    tube = _solid("tube", rmin=700, rmax=720, z=200, startphi=0, deltaphi=360, aunit="deg")
    pieces = [(s, "Ring|G4_Al", P, lo, hi) for s, P, lo, hi in G.signed_local(tube, {}, 64)]
    geom = G.DSGeometry.from_pieces(pieces, {})
    g = G.build_grid(geom, cell=100.0, reach=100.0, cap=1 << 20)
    tot = np.sum([np.diff(off) for off, _ in g.lists], axis=0)
    centre = g.origin + (np.stack(np.unravel_index(np.arange(tot.size), tuple(g.shape)), 1) + 0.5) * g.cell
    assert tot[np.hypot(centre[:, 0], centre[:, 1]) < 400].max() == 0
    assert tot.max() <= 16
