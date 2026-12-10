"""cosmicfastsim.straws: layers from the GDML, chord paths against the analytic cylinder, panels, the geometry with
straws (host), and the device twin against it (float64 here, float32 in a subprocess)."""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from cosmicfastsim import dsgeometry as G
from cosmicfastsim import straws as ST

ROOT = Path(__file__).resolve().parents[2]
R_GAS, R_WALL_IN, R_METAL_IN, R_WIRE, R_PLATE_IN = 2.5, 2.485, 2.4995, 0.0125, 0.01225
PITCH, NPER = 6.25, 48
PANEL_Z = (-100.0, 100.0)
KEYS = ["TrackerWireCore|G4_W", "TrackerWirePlate|G4_Au", "TrackerStrawGas|StrawGas", "TrackerStrawWall|G4_MYLAR",
        "TrackerStrawWallOuterMetal|Al6061"]
RADII = [0.0, R_PLATE_IN, R_WIRE, R_WALL_IN, R_METAL_IN, R_GAS]


def _gdml():
    r = ET.Element("gdml")
    sol = ET.SubElement(r, "solids")
    st = ET.SubElement(r, "structure")

    def tube(name, rmin, rmax, z):
        ET.SubElement(sol, "tube", name=name, rmin=str(rmin), rmax=str(rmax), z=str(z), deltaphi="360", aunit="deg",
                      lunit="mm")

    def vol(name, mat, solid, kids=()):
        v = ET.SubElement(st, "volume", name=name)
        ET.SubElement(v, "materialref", ref=mat)
        ET.SubElement(v, "solidref", ref=solid)
        for kid, pos, rot in kids:
            pv = ET.SubElement(v, "physvol")
            ET.SubElement(pv, "volumeref", ref=kid)
            if pos is not None:
                ET.SubElement(pv, "position", name=kid + "_p", x=str(pos[0]), y=str(pos[1]), z=str(pos[2]), unit="mm")
            if rot is not None:
                ET.SubElement(pv, "rotation", name=kid + "_r", x=str(rot[0]), y=str(rot[1]), z=str(rot[2]),
                              unit="deg")
        return v

    ET.SubElement(sol, "box", name="WorldBox", x="4000", y="4000", z="4000", lunit="mm")
    tube("TrkTube", 0, 900, 600)
    ET.SubElement(sol, "box", name="EnvBox", x="800", y="800", z="20", lunit="mm")
    ET.SubElement(sol, "box", name="RingBox", x="100", y="100", z="10", lunit="mm")
    kids = []
    for j, L in enumerate((600.0, 500.0)):           # two straw lengths, each its own logical volumes
        tube(f"Gas{j}", 0, R_GAS, L)
        tube(f"Wall{j}", R_WALL_IN, R_GAS, L)
        tube(f"Metal{j}", R_METAL_IN, R_GAS, L)
        tube(f"Wire{j}", 0, R_WIRE, L)
        tube(f"Plate{j}", R_PLATE_IN, R_WIRE, L)
        vol(f"TrackerStrawWallOuterMetal0x1{j}", "Al6061", f"Metal{j}")
        vol(f"TrackerStrawWall0x2{j}", "G4_MYLAR", f"Wall{j}", [(f"TrackerStrawWallOuterMetal0x1{j}", None, None)])
        vol(f"TrackerWirePlate0x3{j}", "G4_Au", f"Plate{j}")
        vol(f"TrackerWireCore0x4{j}", "G4_W", f"Wire{j}", [(f"TrackerWirePlate0x3{j}", None, None)])
        vol(f"TrackerStrawGas0x5{j}", "StrawGas", f"Gas{j}", [(f"TrackerStrawWall0x2{j}", None, None),
                                                               (f"TrackerWireCore0x4{j}", None, None)])
    for layer in (0, 1):
        for i in range(NPER):
            x = -150 + PITCH * i + 0.5 * PITCH * layer
            kids.append((f"TrackerStrawGas0x5{i % 2}", (x, 20.0 * (i % 3), -2.7 + 5.4 * layer), (90, 0, 0)))
    vol("StrawPanelEnvelope0x6", "DSVacuum", "EnvBox", kids)
    vol("Panel0x7", "DSVacuum", "EnvBox", [("StrawPanelEnvelope0x6", None, None)])
    vol("Ring0x8", "G4_Al", "RingBox")
    vol("TrackerMother0x9", "DSVacuum", "TrkTube", [("Panel0x7", (0, 0, PANEL_Z[0]), None),
                                                    ("Panel0x7", (0, 0, PANEL_Z[1]), (180, 0, 60)),
                                                    ("Ring0x8", (0, 0, 250), None)])
    vol("World0xa", "G4_Galactic", "WorldBox", [("TrackerMother0x9", None, None)])
    ET.SubElement(ET.SubElement(r, "setup"), "world", ref="World0xa")
    return r


@pytest.fixture(scope="module")
def gdml(tmp_path_factory):
    p = tmp_path_factory.mktemp("s") / "trk.gdml"
    ET.ElementTree(_gdml()).write(p)
    return p


@pytest.fixture(scope="module")
def geom(gdml):
    return G.DSGeometry.from_gdml(gdml, straws=ST.STRAW_ROOT)


def _analytic(b):
    """Path per layer of an infinite line at distance b from the axis, perpendicular to it."""
    r = np.array(RADII)
    full = 2 * np.sqrt(np.clip(r ** 2 - b ** 2, 0, None))
    return np.diff(full)


def test_layers_from_the_gdml(gdml):
    root = ET.parse(gdml).getroot()
    vols = {v.get("name"): v for v in root.find("structure").findall("volume")}
    solids = {x.get("name"): x for x in root.find("solids")}
    keys, radii = ST.layers("TrackerStrawGas0x50", vols, solids)
    assert keys == KEYS
    np.testing.assert_allclose(radii, RADII)


def test_chord_layers_against_the_cylinder():
    c, a, h = np.zeros(3), np.array([0.0, 0, 1]), 100.0
    r = np.array(RADII)
    for b in (0.005, 0.0124, 1.0, 2.49, 2.4997, 2.6):
        got = ST.chord_layers(np.array([-10.0, b, 3.0]), np.array([10.0, b, 3.0]), c, a, h, r)
        np.testing.assert_allclose(got, _analytic(b), rtol=1e-9, atol=1e-12)
    # along the axis in the gas, through the end: 10 mm inside
    got = ST.chord_layers(np.array([1.0, 0, 90.0]), np.array([1.0, 0, 110.0]), c, a, h, r)
    np.testing.assert_allclose(got, [0, 0, 10.0, 0, 0], atol=1e-12)
    # slanted through the end cap: against fine sampling
    x0, x1 = np.array([-3.0, 0.3, 97.0]), np.array([3.0, 0.3, 103.0])
    got = ST.chord_layers(x0, x1, c, a, h, r)
    t = (np.arange(200000) + 0.5) / 200000
    p = x0 + t[:, None] * (x1 - x0)
    rho = np.hypot(p[:, 0], p[:, 1])
    lay = np.where(np.abs(p[:, 2]) <= h, np.searchsorted(r, rho, side="right"), 0)
    L = np.linalg.norm(x1 - x0)
    assert got[2] == pytest.approx(np.mean(lay == 3) * L, abs=1e-4)
    assert got.sum() == pytest.approx(np.mean((lay > 0) & (lay <= 5)) * L, abs=1e-4)


def test_panels_from_the_gdml(gdml):
    st = ST.Straws.from_gdml(gdml)
    assert len(st.count) == 2 and st.n_straws == 4 * NPER and list(st.count) == [2 * NPER, 2 * NPER]
    assert st.keys == KEYS
    for p in range(2):
        assert np.all(np.diff(st.u[p]) > 0)
        assert abs(st.axis[p] @ st.udir[p]) < 1e-12
        np.testing.assert_allclose(np.sort(st.half[p]), np.sort(np.repeat([300.0, 250.0], NPER)))
    zs = sorted(np.round(st.centre[:, :, 2].mean(1), 6))
    np.testing.assert_allclose(zs, PANEL_Z, atol=1e-9)
    assert st.window(100 + 2 * R_GAS) <= int(np.ceil((100 + 2 * R_GAS) / (PITCH / 2))) + 2


def _straw_points(st, rng, n):
    p = rng.integers(0, len(st.count), n)
    k = rng.integers(0, st.count[p])
    a = st.axis[p]
    e1 = st.udir[p]
    e2 = np.cross(a, e1)
    rho, phi = rng.uniform(0, 2.6, n), rng.uniform(0, 2 * np.pi, n)
    s = rng.uniform(-1.1, 1.1, n) * st.half[p, k]
    x = st.centre[p, k] + s[:, None] * a + (rho * np.cos(phi))[:, None] * e1 + (rho * np.sin(phi))[:, None] * e2
    return x, rho, np.abs(s) <= st.half[p, k]


def test_geometry_with_straws(geom):
    assert set(KEYS) <= set(geom.labels)
    assert not any(k[0].startswith("Tracker") for k in geom.skipped)
    assert {geom.region[geom.label_index(k)] for k in KEYS} == {"TrackerMother"}
    rng = np.random.default_rng(1)
    x, rho, along = _straw_points(geom.straws, rng, 20000)
    lab = geom.locate(x)
    want = np.where(along & (rho < R_GAS), np.searchsorted(RADII, rho, side="right"), 0)
    edge = np.min(np.abs(rho[:, None] - np.array(RADII[1:])), 1) < 1e-9
    got = np.array([KEYS.index(geom.labels[i]) + 1 if geom.labels[i] in KEYS else 0 for i in lab])
    assert np.array_equal(got[~edge], want[~edge])
    assert geom.labels[geom.locate([[0, 0, 250.0]])[0]] == "Ring|G4_Al"
    x0 = x[:500]
    x1 = x0 + rng.normal(0, 30, x0.shape)
    col = geom.columns(x0, x1)
    np.testing.assert_allclose(col.sum(1), np.linalg.norm(x1 - x0, axis=1), rtol=1e-12)
    # against sampling along the chords (thick layers)
    gas = geom.label_index("TrackerStrawGas|StrawGas")
    t = (np.arange(4000) + 0.5) / 4000
    for i in range(40):
        p = x0[i] + t[:, None] * (x1[i] - x0[i])
        L = np.linalg.norm(x1[i] - x0[i])
        assert col[i, gas] == pytest.approx(np.mean(geom.locate(p) == gas) * L, abs=3 * L / 4000 * 8)


def _chords(st, rng, n, reach):
    x0, _, _ = _straw_points(st, rng, n)
    d = rng.normal(size=(n, 3))
    d[: n // 4] = st.udir[rng.integers(0, len(st.count), n // 4)] + rng.normal(0, 0.05, (n // 4, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    return x0, x0 + d * rng.uniform(0, reach, n)[:, None]


def test_device_twin_float64(geom):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    d = G.DeviceDSGeometry(geom, cell=100.0, reach=100.0, dtype=jnp.float64)
    assert d.straws.K < geom.straws.u.shape[1]
    rng = np.random.default_rng(2)
    x0, x1 = _chords(geom.straws, rng, 3000, 100.0)
    np.testing.assert_array_equal(np.asarray(jax.jit(d.locate)(jnp.asarray(x0))), geom.locate(x0))
    np.testing.assert_allclose(np.asarray(jax.jit(d.columns)(jnp.asarray(x0), jnp.asarray(x1))),
                               geom.columns(x0, x1), rtol=1e-10, atol=1e-9)
    fr = rng.uniform(0, 1, (len(x0), 4))
    pts = x0[:, None] + fr[..., None] * (x1 - x0)[:, None]
    np.testing.assert_array_equal(np.asarray(jax.jit(d.locate_chord)(jnp.asarray(x0), jnp.asarray(pts))),
                                  geom.locate(pts.reshape(-1, 3)).reshape(len(x0), 4))


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp, xml.etree.ElementTree as ET
import cosmicfastsim
from hepsimkernels import precision as dprec
from cosmicfastsim import dsgeometry as G, straws as ST
import test_straws as T
assert dprec.SINGLE
ET.ElementTree(T._gdml()).write(OUT + ".gdml")
g = G.DSGeometry.from_gdml(OUT + ".gdml", straws=ST.STRAW_ROOT)
d = G.DeviceDSGeometry(g, cell=100.0, reach=100.0, dtype=jnp.float32)
x0, x1 = T._chords(g.straws, np.random.default_rng(5), 3000, 100.0)
x0, x1 = x0.astype(np.float32).astype(float), x1.astype(np.float32).astype(float)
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
    assert (z["loc"] == geom.locate(z["x0"])).mean() > 0.995
    # float32 rounding near a tangent (a chord grazing a straw wall) moves its path by ~sqrt(2 r ulp): ~0.03 mm here
    err = np.abs(z["col"] - geom.columns(z["x0"], z["x1"]))
    assert np.mean(err < 0.01) > 0.999 and err.max() < 0.1
