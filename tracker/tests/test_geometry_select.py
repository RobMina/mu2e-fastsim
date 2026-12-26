"""Extracted geometry selection (F0, v04 -> v06): the registry and its origins, the origin read from the Offline
geometry text, the origin chosen by GDML file name, and the fast steps of a moved tracker written in its own detector
frame (NumPy and JAX, float64 in-process and float32 in a subprocess). Synthetic inputs only; the pinned origins are
checked against the Offline geometry files in tests/test_extracted_v06_geometry.py (umbrella suite)."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from mu2efastsim.world import CoaxialShells
from trkfastsim import geometry as G
from trkfastsim.sim import run as R, steps as st

V04, V06 = G.select("extracted_v04"), G.select("extracted_v06")
DZ = np.array([0.0, 0.0, -1236.0])   # v06: the detector train (and the DetectorSystem) 1236 mm upstream


def test_registry_and_default_origin_are_v04_bit_for_bit():
    assert G.select() is V04 and G.select(None) is V04 and G.DEFAULT_GEOMETRY == "extracted_v04"
    assert np.array_equal(V04.origin_array, G.DETECTOR_ORIGIN_EXTRACTED)
    assert V04.origin_array.tobytes() == G.DETECTOR_ORIGIN_EXTRACTED.tobytes()
    assert np.array_equal(V06.origin_array - V04.origin_array, DZ)
    assert V06.origin == (-3904.0, 0.0, 22935.0)
    assert R.GDML_NAME == V04.gdml == "crv_fastsim/geometry/mu2e_extracted_v04.gdml"
    assert V06.gdml == "crv_fastsim/geometry/mu2e_extracted_v06.gdml"
    assert V06.geom_text == "Offline/Mu2eG4/geom/geom_common_extracted_v06.txt"
    with pytest.raises(ValueError, match="unknown geometry"):
        G.select("extracted_v05")


def test_detector_origin_from_config():
    cfg = {"mu2e.solenoidOffset": 3904.0, "mu2e.detectorSystemZ0": 22935.0}
    assert np.array_equal(G.detector_origin(cfg), V06.origin_array)


def test_straw_geometry_origin_default_and_check():
    g = _geometry()
    assert np.array_equal(g.origin, G.DETECTOR_ORIGIN_EXTRACTED) and g.origin is not G.DETECTOR_ORIGIN_EXTRACTED
    assert np.array_equal(dataclasses.replace(g, mid=g.mid + 1.0).origin, g.origin)
    assert np.array_equal(_geometry(V06.origin).origin, V06.origin_array)
    for bad in ([1.0, 2.0], [0.0, 0.0, np.nan]):   # valid straws, bad origin only
        with pytest.raises(ValueError, match="origin"):
            dataclasses.replace(g, origin=bad)


# --------------------------------------------------------------------------------------------- GDML file name -> origin
def _gdml_text():
    """A minimal extracted-style straw tree: one StrawPanelEnvelope of 96 straws (gas tube with a wall), placed in 216
    Panel<pl>_<pa> volumes, 6 per TrackerPlaneEnvelope_<pl>, planes placed 20 mm apart about the tracker centre
    (-3904, 0, 24171) in a world."""
    sol = ['<tube name="gas" rmax="2.5085" z="900" deltaphi="360" aunit="deg" lunit="mm"/>',
           '<tube name="wall" rmin="2.5085" rmax="2.5235" z="900" deltaphi="360" aunit="deg" lunit="mm"/>',
           '<box name="b" x="1" y="1" z="1" lunit="mm"/>']
    vol = ['<volume name="TrackerStrawWall_0"><materialref ref="M"/><solidref ref="wall"/></volume>']
    for s in range(G.NSTRAWS):
        vol.append(f'<volume name="TrackerStrawGas_0_0_{s}"><materialref ref="M"/><solidref ref="gas"/>'
                   f'<physvol><volumeref ref="TrackerStrawWall_0"/></physvol></volume>')
    env = ['<volume name="StrawPanelEnvelope"><materialref ref="M"/><solidref ref="b"/>']
    for s in range(G.NSTRAWS):
        env.append(f'<physvol copynumber="{s}"><volumeref ref="TrackerStrawGas_0_0_{s}"/>'
                   f'<position name="p{s}" x="0" y="{5.0 * s}" z="0" unit="mm"/>'
                   f'<rotation name="r{s}" y="90" unit="deg"/></physvol>')
    env.append('</volume>')
    vol += env
    mother = ['<volume name="TrackerMother"><materialref ref="M"/><solidref ref="b"/>']
    for pl in range(G.NPLANES):
        vol.append(f'<volume name="TrackerPlaneEnvelope_{pl}"><materialref ref="M"/><solidref ref="b"/>' + "".join(
            f'<physvol><volumeref ref="Panel{pl}_{pa}"/></physvol>' for pa in range(G.NPANELS)) + '</volume>')
        for pa in range(G.NPANELS):
            vol.insert(-1, f'<volume name="Panel{pl}_{pa}"><materialref ref="M"/><solidref ref="b"/>'
                           f'<physvol><volumeref ref="StrawPanelEnvelope"/></physvol></volume>')
        mother.append(f'<physvol><volumeref ref="TrackerPlaneEnvelope_{pl}"/>'
                      f'<position name="q{pl}" x="0" y="0" z="{20.0 * pl - 350.0}" unit="mm"/></physvol>')
    mother.append('</volume>')
    vol += mother
    vol.append('<volume name="World"><materialref ref="M"/><solidref ref="b"/><physvol><volumeref ref="TrackerMother"/>'
               '<position name="t" x="-3904" y="0" z="24171" unit="mm"/></physvol></volume>')
    return ('<gdml><solids>' + "".join(sol) + '</solids><structure>' + "".join(vol) +
            '</structure><setup name="Default" version="1.0"><world ref="World"/></setup></gdml>')


def test_from_gdml_origin_follows_the_file_name(tmp_path):
    text = _gdml_text()
    paths = {n: tmp_path / n for n in ("mu2e_extracted_v04.gdml", "mu2e_extracted_v06.gdml", "other.gdml")}
    for p in paths.values():
        p.write_text(text)
    g4, g6, go = (G.from_gdml(str(paths[n])) for n in paths)
    assert np.array_equal(g4.origin, V04.origin_array) and np.array_equal(go.origin, G.DETECTOR_ORIGIN_EXTRACTED)
    assert np.array_equal(g6.origin, V06.origin_array)
    assert np.array_equal(g4.mid, g6.mid) and g4.nstraws == G.NPLANES * G.NPANELS * G.NSTRAWS
    np.testing.assert_allclose(g4.tracker_centre, [-3904.0, 0.0, 24171.0], atol=1e-9)
    assert np.array_equal(G.from_gdml(str(paths["other.gdml"]), origin="extracted_v06").origin, V06.origin_array)
    assert np.array_equal(G.from_gdml(str(paths["mu2e_extracted_v06.gdml"]), origin=[1.0, 2.0, 3.0]).origin,
                          [1.0, 2.0, 3.0])


def test_resolve_gdml_pairs(monkeypatch):
    monkeypatch.setenv("M2FS_DATA", "/data")
    assert R.resolve_gdml() == "/data/crv_fastsim/geometry/mu2e_extracted_v04.gdml"
    assert R.resolve_gdml(None, "extracted_v06") == "/data/crv_fastsim/geometry/mu2e_extracted_v06.gdml"
    assert R.resolve_gdml("/x/mu2e_extracted_v06.gdml", "extracted_v06") == "/x/mu2e_extracted_v06.gdml"
    assert R.resolve_gdml("/x/any.gdml") == "/x/any.gdml"
    with pytest.raises(SystemExit, match="extracted_v06"):
        R.resolve_gdml("/x/mu2e_extracted_v04.gdml", "extracted_v06")


# ------------------------------------------------------------------ a moved tracker writes steps in its own frame
NSTRAW = 48


def _geometry(origin=None, shift=np.zeros(3)):
    """Two layers of x-axis straws (y pitch 6 mm, layers 5 mm apart in z) about `origin` (+ shift), Mu2e frame."""
    o = G.DETECTOR_ORIGIN_EXTRACTED if origin is None else np.asarray(origin, float)
    n = NSTRAW
    y = (np.arange(n) // 2) * 6.0 - 70.0
    z = np.where(np.arange(n) % 2 == 0, -2.5, 2.5)
    zeros = np.zeros(n, int)
    return G.StrawGeometry(
        plane=zeros, panel=zeros, straw=np.arange(n), mid=np.c_[np.zeros(n), y, z] + o + shift,
        dir=np.tile([1.0, 0, 0], (n, 1)), halflen=np.full(n, 450.0), radius=2.5085, panel_R=np.eye(3)[None],
        panel_t=(o + shift)[None], plane_R=np.eye(3)[None], plane_t=(o + shift)[None], wall_rmax=2.5235,
        metal_t=0.0001, wire_r=0.0125, wire_plate_t=0.0002, origin=origin)


def _interior(origin):
    """One aluminium ring (r 600-640 mm about the tracker axis, |z| < 400 mm) about the detector origin."""
    o = np.asarray(origin, float)
    shells = CoaxialShells([("Al6061", np.eye(3), o, 600.0, 640.0, 400.0, 0.0, 2 * np.pi)], axis_point=o)
    it = st.TrackerInterior.__new__(st.TrackerInterior)
    it.shells, it.nsub, it.origin = st.InteriorColumn(shells, None), 8, o
    return it


def _gen(n, rng, origin):
    d = np.c_[rng.normal(0, 0.3, n), -np.ones(n), rng.normal(0, 0.01, n)]
    d /= np.linalg.norm(d, axis=1)[:, None]
    aim = np.c_[rng.uniform(-350, 350, n), np.zeros(n), rng.uniform(-3, 3, n)]
    o = aim - d * (720.0 / -d[:, 1])[:, None] + origin
    p = rng.uniform(300, 5000, n)
    return pd.DataFrame({"run": 1, "subrun": 1, "event": np.arange(n), "pdg": 13, "x": o[:, 0], "y": o[:, 1],
                         "z": o[:, 2], "px": d[:, 0] * p, "py": d[:, 1] * p, "pz": d[:, 2] * p, "t": 10.0})


POS = [f"{c}{e}" for e in "01" for c in "xyz"]


def _moved_pair(backend, interior, vertices=None):
    """make_steps on the same muons about the v04 and the v06 origin; vertices: a list that receives each call's
    make_steps.path_vertices (the interior path behind the tracker VD crossings, exit scatter included)."""
    o4, o6 = V04.origin_array, V06.origin_array
    out = []
    for o in (o4, o6):
        kw = dict(stage="A", backend=backend)
        if interior:
            kw.update(interior=_interior(o), exit_scatter=backend == "numpy")
        out.append(st.make_steps(_gen(200, np.random.default_rng(21), o), _geometry(o), np.random.default_rng(5), **kw))
        if vertices is not None:
            vertices.append(st.make_steps.path_vertices)
    return out


@pytest.mark.parametrize("interior", [False, True])
def test_moved_tracker_writes_the_same_detector_frame_steps_numpy(interior):
    vert = []
    (a, pa), (b, pb) = _moved_pair("numpy", interior, vert)
    assert len(a) > 100 and list(a.columns) == list(b.columns)
    rest = [c for c in a.columns if c not in POS]
    pd.testing.assert_frame_equal(a[rest], b[rest], rtol=1e-9, atol=1e-9)
    pd.testing.assert_frame_equal(a[POS], b[POS], rtol=0, atol=1e-8)
    pd.testing.assert_frame_equal(pa, pb, rtol=1e-9, atol=1e-6)
    if interior:   # interior + exit scatter: the VD-crossing path is the same in the detector frame
        va, vb = vert
        assert va is not None and len(va) > 100 and (va.path > 0).any()
        xyz = list("xyz")
        pd.testing.assert_frame_equal(va.drop(columns=xyz), vb.drop(columns=xyz), rtol=1e-9, atol=1e-9)
        pd.testing.assert_frame_equal(va[xyz], vb[xyz], rtol=0, atol=1e-8)


def _exit_lines(n=400):
    rng = np.random.default_rng(4)
    x = np.c_[rng.uniform(-700, 700, (n, 2)), rng.uniform(-1600, 1600, n)]   # detector frame, in and out of the envelope
    d = rng.normal(size=(n, 3))
    return x, d / np.linalg.norm(d, axis=1)[:, None]


def test_envelope_exit_follows_the_origin_numpy():
    x, d = _exit_lines()
    a = st._envelope_exit(x + V04.origin_array, d, V04.origin_array)
    b = st._envelope_exit(x + V06.origin_array, d, V06.origin_array)
    assert (a > 0).sum() > 50
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)
    it = _interior(V06.origin)   # TrackerInterior keeps its geometry's origin for the exit scatter
    assert np.array_equal(it.origin, V06.origin_array)


def test_envelope_exit_follows_the_origin_jax():
    pytest.importorskip("jax")
    from trkfastsim import devfloat
    from trkfastsim.sim import steps_jax as sj
    if devfloat.SINGLE:
        pytest.skip("float64 twin; float32 is covered by test_moved_tracker_steps_jax_float32")
    x, d = _exit_lines()
    ref = st._envelope_exit(x + V04.origin_array, d, V04.origin_array)
    for o in (V04.origin_array, V06.origin_array):
        got = np.asarray(sj._envelope_exit(x + o, d, None, o))
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-8)


def test_validators_use_the_geometry_origin():
    """The validators move detector-frame reference steps to the Mu2e frame with the GDML's origin: the same steps
    against the moved (v06) straws give the same straw features as against the v04 straws, and no validator calls
    to_mu2e with the implicit v04 origin."""
    import ast, inspect
    from trkfastsim import validation
    from trkfastsim.validation import stepcheck as SK
    g4, g6 = _geometry(V04.origin), _geometry(V06.origin)
    n = 50
    rng = np.random.default_rng(2)
    js = rng.integers(0, NSTRAW, n)
    x0 = g4.mid[js] - V04.origin_array + np.c_[rng.uniform(-400, 400, n), rng.uniform(-2, 2, (n, 2))]
    x1 = x0 + np.c_[rng.uniform(-3, 3, n), rng.uniform(-1, 1, (n, 2))]
    s = pd.DataFrame({"upanel": 0, "straw": js, **{f"{c}0": x0[:, i] for i, c in enumerate("xyz")},
                      **{f"{c}1": x1[:, i] for i, c in enumerate("xyz")}, "px": 0.0, "py": -500.0, "pz": 0.0})
    for a, b in zip(SK._features(s, g4), SK._features(s, g6)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
    import importlib
    for name in ("v0check", "stepcheck", "msccheck", "worldcheck", "seccensus", "seedcheck", "v1compare"):
        tree = ast.parse(inspect.getsource(importlib.import_module(f"{validation.__name__}.{name}")))
        bare = [c.lineno for c in ast.walk(tree) if isinstance(c, ast.Call) and getattr(c.func, "attr", None) == "to_mu2e"
                and len(c.args) + len(c.keywords) < 2]
        assert not bare, (name, bare)

def _jax_pair_summary():
    """The v04/v06 JAX step tables of _moved_pair compared on (event, sid): row counts, matched fraction and the largest
    difference of the detector-frame positions, lengths and times (run in-process or in a float32 subprocess)."""
    from trkfastsim import devfloat
    (a, _), (b, _) = _moved_pair("jax", False)
    on = ["event", "sid", "sp", "k"]
    a, b = (x.assign(k=x.groupby(on[:3]).cumcount()) for x in (a, b))
    m = a.merge(b, on=on, suffixes=("_a", "_b"))
    cols = ["len", "t"] + POS
    diff = max(float(np.abs(m[f"{c}_a"] - m[f"{c}_b"]).max()) for c in cols) if len(m) else None
    return {"single": bool(devfloat.SINGLE), "na": len(a), "nb": len(b), "matched": len(m), "diff": diff}


def test_moved_tracker_writes_the_same_detector_frame_steps_jax():
    pytest.importorskip("jax")
    out = _jax_pair_summary()
    assert not out["single"] and out["na"] > 100
    assert out["na"] == out["nb"] == out["matched"] and out["diff"] < 1e-8, out


@pytest.mark.slow   # float32 subprocess (as test_devfloat); per PR: the float64 twin above
def test_moved_tracker_steps_jax_float32(tmp_path):
    """float32 device steps: the kernel frame is centred on each geometry's straws, so the v04 and v06 runs agree to
    float32 rounding of tracker-local quantities (not of the 24 m Mu2e coordinates)."""
    pytest.importorskip("jax")
    import json, os, subprocess, sys
    from pathlib import Path
    tests = Path(__file__).resolve().parent
    env = dict(os.environ, MU2EFS_DEVICE_FLOAT="float32", TRKFASTSIM_DEVICE_FLOAT="core", JAX_PLATFORMS="cpu",
               PYTHONPATH=os.pathsep.join([str(tests), str(tests.parent), os.environ.get("PYTHONPATH", "")]))
    code = "import json; from test_geometry_select import _jax_pair_summary as f; print(json.dumps(f()))"
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["single"] and out["na"] > 100
    assert out["matched"] >= 0.995 * max(out["na"], out["nb"]) and out["diff"] < 2e-3, out


def test_default_geometry_steps_unchanged_by_the_origin_field():
    """v04 is the default: a geometry built without an origin and one given the v04 origin give identical steps."""
    rng = np.random.default_rng(9)
    gen = _gen(150, rng, V04.origin_array)
    a, pa = st.make_steps(gen, _geometry(), np.random.default_rng(3))
    b, pb = st.make_steps(gen, _geometry(V04.origin), np.random.default_rng(3))
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    pd.testing.assert_frame_equal(pa, pb, check_exact=True)
