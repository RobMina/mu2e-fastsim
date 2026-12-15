"""Stage C on the device against the reference (cosmicfastsim.weights.run_muon) on field-free straight paths through
a slab (same counts and spectra of the secondaries, same muon loss), the helix in a uniform field, the decay stream,
the Highland width, and float32 in a subprocess."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402
from scipy import stats                                                    # noqa: E402

from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels import munuclear as N                                   # noqa: E402
from hepsimkernels import precision as dprec                               # noqa: E402

from cosmicfastsim import dsgeometry as DG                                 # noqa: E402
from cosmicfastsim import split as SP                                      # noqa: E402
from cosmicfastsim import stagec_jax as SC                                 # noqa: E402
from cosmicfastsim import weights as W                                     # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# Device-versus-NumPy and lane-versus-lane bounds per device float (MU2EFS_DEVICE_FLOAT). float64: rounding. float32
# (eps 1.2e-7): positions, times and paths of O(1e3-1e4) mm / ns are sums over tens of steps, so they agree to a few
# ulp (measured: 1e-7 relative between lane counts, 2e-6 for the decay path from tau_d * gamma * beta * c); the
# kinetic energy and the helix radius are float32 values of float64 inputs.
SINGLE = dprec.SINGLE
PATH_RTOL = 1e-5 if SINGLE else 1e-9          # one muon's path against its analytic value
ENERGY_RTOL = 1e-6 if SINGLE else 1e-12       # kinetic energy carried unchanged through vacuum
LANES_RTOL = 2e-6 if SINGLE else 1e-12        # same muons, different lane counts: x, t, path, tkin of O(1e3), and u
LANES_ATOL = {k: (1e-6 if k == "u" else 1e-3) if SINGLE else 1e-9 for k in ("x", "u", "t", "path", "tkin")}
SLAB = 200.0                     # mm of copper, z in [0, SLAB]
BOX = ((-1000.0, -1000.0, -20.0), (1000.0, 1000.0, SLAB + 10.0))


def box_piece(key, lo, hi, sign=1):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    planes = [(1, 0, 0, hi[0]), (-1, 0, 0, -lo[0]), (0, 1, 0, hi[1]), (0, -1, 0, -lo[1]), (0, 0, 1, hi[2]),
              (0, 0, -1, -lo[2])]
    return (sign, key, np.array(planes, float), lo, hi)


def slab_geometry(region="DS2Vacuum"):
    return DG.DSGeometry.from_pieces([box_piece("Slab|G4_Cu", (-900, -900, 0), (900, 900, SLAB))], {"Slab": region})


class Uniform:
    def __init__(self, b):
        self.b = jnp.asarray(b)

    def evaluate(self, x):
        return jnp.broadcast_to(self.b.astype(x.dtype), x.shape), jnp.ones(x.shape[0], bool)


@pytest.fixture(scope="module")
def ci_lib():
    return N.library(N.CI_NAME)


def stepper(geom, s, box=BOX, b=(0.0, 0.0, 0.0), lib=None):
    ph = SC.Physics(geom, s, materials=M.get, nuc_lib=lib)
    return SC.Stepper(Uniform(b), DG.DeviceDSGeometry(geom, cell=100.0, reach=100.0), ph, box=box)


def run_device(geom, s, x, p3, charge, box=BOX, b=(0.0, 0.0, 0.0), lib=None, seed=0, chunk=16, lanes=None, st=None,
               shrink=None):
    """transport of all muons at once, or transport_stream through `lanes` lanes; st: a Stepper to reuse (its
    compiled chunk with it)."""
    st = stepper(geom, s, box, b, lib) if st is None else st
    if lanes is not None:
        return SC.transport_stream(st, x, p3, np.zeros(len(x)), charge, jax.random.PRNGKey(seed),
                                   jax.random.PRNGKey(seed + 1), lanes=lanes, chunk=chunk,
                                   shrink=shrink)
    lanes = SC.initial(jax.random.PRNGKey(seed), x, p3, np.zeros(len(x)), charge, s=s)
    return SC.transport(st, lanes, jax.random.PRNGKey(seed + 1), chunk=chunk)


def run_reference(n, tkin, scheme, lib, seed=3, **kw):
    rng = np.random.default_rng(seed)
    path = W.Path.line([(0, "DS2Vacuum", SLAB)])
    return [W.run_muon(rng, [M.COPPER], path, tkin, scheme=scheme, decays=False, nuc_lib=lib, **kw) for _ in range(n)]


def straight(n, tkin):
    p = np.sqrt(tkin * (tkin + 2 * W.MMU))
    return np.tile([0.0, 0.0, -10.0], (n, 1)), np.tile([0.0, 0.0, p], (n, 1)), -np.ones(n)


def per_muon(proc, weight, mu, n, name, weighted):
    """[n] rows (or their weight sum) of process `name` per muon."""
    k = proc == name
    return np.bincount(mu[k], weights=weight[k] if weighted else None, minlength=n)[:n]


def compare_slab(n_dev, n_ref, tkin, scheme, lib, fluct=False, lanes=None, shrink=None):
    s = SC.Settings(scheme=scheme, decays=False, msc="none", fluct=fluct, slots=256, buffer=1 << 18)
    fin, em, info = run_device(slab_geometry(), s, *straight(n_dev, tkin), lib=lib, lanes=lanes, shrink=shrink)
    assert info["fates"]["exited"] == n_dev, info
    assert fin["waits"].sum() == 0
    ref = run_reference(n_ref, tkin, scheme, lib, fluct=fluct)
    rsec = {k: np.concatenate([r.sec[k] for r in ref]) for k in ("process", "weight", "ke", "forced")}
    rsec["mu"] = np.concatenate([np.full(r.sec["ke"].size, i) for i, r in enumerate(ref)]).astype(int)
    for weighted in (False, True):
        for name in SC.PROCESSES[:4]:
            d = per_muon(em["process"], em["weight"], em["mu"], n_dev, name, weighted)
            r = per_muon(rsec["process"], rsec["weight"], rsec["mu"], n_ref, name, weighted)
            sig = np.sqrt(d.var() / n_dev + r.var() / n_ref + 1e-12)
            assert abs(d.mean() - r.mean()) < 4.5 * sig + 0.02 * r.mean(), (name, weighted, d.mean(), r.mean(), sig)
    for name in ("muIoni", "muBrems"):
        a, b = em["ke"][em["process"] == name], rsec["ke"][rsec["process"] == name]
        if min(a.size, b.size) >= 30:
            assert stats.ks_2samp(a, b).pvalue > 1e-3, name
    tend_d, tend_r = fin["tkin"], np.array([r.tkin_end for r in ref])
    sig = np.sqrt(tend_d.var() / n_dev + tend_r.var() / n_ref)
    assert abs(tend_d.mean() - tend_r.mean()) < 4.5 * sig + 1e-3 * (tkin - tend_r.mean()), (tend_d.mean(),
                                                                                          tend_r.mean(), sig)
    if scheme == "split":
        f = em["forced"]
        assert np.all(em["weight"][f] == pytest.approx(1.0 / SP.SPLIT_FACTOR))
        assert np.all(em["ke"][f] <= SP.MAX_ENERGY_DS2)
    return fin, em, info


def test_slab_analog_quick(ci_lib):
    compare_slab(200, 200, 3e3, "analog", ci_lib)


@pytest.mark.parametrize("shrink", [None, 4])
def test_stream_slab_against_reference(ci_lib, shrink):
    """Refilled lanes give the reference's secondaries and loss: 200 muons through 48 lanes (with shrink: the
    drain gathered into 12 and 3 lanes)."""
    fin, em, info = compare_slab(200, 200, 3e3, "analog", ci_lib, lanes=48, shrink=shrink)
    assert info["refills"] == 152
    assert (len(info["lane_shapes"]) > 1) == (shrink is not None), info["lane_shapes"]
    assert set(np.unique(em["mu"])) <= set(range(200)) and np.all(fin["mu"] == np.arange(200))


def test_stream_is_transport_when_the_lanes_hold_every_muon(ci_lib):
    """lanes >= N: transport_stream is transport bit for bit (random losses, Highland, fluctuations)."""
    s = SC.Settings(scheme="analog", decays=False, msc="highland", fluct=True, slots=64, buffer=1 << 14)
    x, p3, q = straight(48, 3e3)
    st = stepper(slab_geometry(), s, lib=ci_lib)
    ref = run_device(None, s, x, p3, q, chunk=4, st=st)
    for lanes in (48, 64):
        got = run_device(None, s, x, p3, q, chunk=4, lanes=lanes, st=st)
        for a, b in ((ref[0], got[0]), (ref[1], got[1])):
            assert a.keys() == b.keys()
            for k in a:
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        assert got[2]["refills"] == 0 and got[2]["chunks"] == ref[2]["chunks"]


def test_stream_refills_straight_lines_in_vacuum():
    """Field-free vacuum, muons of different path lengths to the box: through 6 lanes every muon ends where it
    ends in one transport of all of them, and the lanes are busier."""
    geom = DG.DSGeometry.from_pieces([box_piece("Far|G4_Al", (4000, 4000, 4000), (4100, 4100, 4100))], {})
    n = 20
    ang = np.linspace(0.05, 1.5, n)
    p3 = 2e3 * np.stack([np.sin(ang), np.zeros(n), np.cos(ang)], 1)
    q = np.where(np.arange(n) % 2 == 0, -1.0, 1.0)
    s = SC.Settings(decays=False, msc="none", fluct=False, slots=8, buffer=64)
    box = ((-5000,) * 3, (5000,) * 3)
    st = stepper(geom, s, box)
    fa, ea, ia = run_device(None, s, np.zeros((n, 3)), p3, q, chunk=8, st=st)
    fb, eb, ib = run_device(None, s, np.zeros((n, 3)), p3, q, chunk=8, lanes=6, st=st)
    assert ea["ke"].size == eb["ke"].size == 0
    assert ia["fates"]["exited"] == ib["fates"]["exited"] == n and ib["refills"] == n - 6
    assert len(np.unique(fa["steps"])) > 3
    np.testing.assert_array_equal(fb["mu"], np.arange(n))
    np.testing.assert_array_equal(fb["steps"], fa["steps"])
    for k in ("x", "u", "t", "path", "tkin"):
        np.testing.assert_allclose(fb[k], fa[k], rtol=LANES_RTOL, atol=LANES_ATOL[k], err_msg=k)
    occ_all = fa["steps"].sum() / (ia["chunks"] * 8 * n)
    assert ib["occupancy"] > occ_all
    fc, ec, ic = run_device(None, s, np.zeros((n, 3)), p3, q, chunk=8, lanes=8, st=st, shrink=2)
    assert ic["lane_shapes"][0] == 8 and len(ic["lane_shapes"]) > 1 and ec["ke"].size == 0
    assert set(st._resized) <= {1, 2, 4} and all(r.s.slots < s.slots for r in st._resized.values())
    np.testing.assert_array_equal(fc["mu"], np.arange(n))
    np.testing.assert_array_equal(fc["steps"], fa["steps"])
    for k in ("x", "u", "t", "path", "tkin"):
        np.testing.assert_allclose(fc[k], fa[k], rtol=LANES_RTOL, atol=LANES_ATOL[k], err_msg=k)


@pytest.mark.slow
@pytest.mark.parametrize("scheme,tkin,fluct", [("analog", 3e3, False), ("analog", 3e4, True), ("split", 3e3, False)])
def test_slab_against_reference(ci_lib, scheme, tkin, fluct):
    n = 300 if scheme == "split" else 2000
    compare_slab(n, n, tkin, scheme, ci_lib, fluct)


def test_chunk_takes_tables_as_arguments(ci_lib):
    """The chunk passes the field's, geometry's and physics' arrays as arguments (hoist) and gives what a jit that
    closes over them gives, bit for bit."""
    s = SC.Settings(photonuclear="library")
    geom = slab_geometry()
    ph = SC.Physics(geom, s, materials=M.get, nuc_lib=ci_lib)
    st = SC.Stepper(Uniform((0.0, 0.0, 1.0)), DG.DeviceDSGeometry(geom, cell=100.0, reach=100.0), ph, box=BOX)
    leaves, rebuild = SC.hoist((st.field, st.geom, st.phys))
    assert any(x is ph.sec.br_s for x in leaves) and any(x is ph.nuc.prod_p for x in leaves)
    field, dgeom, phys = rebuild(iter(leaves))
    assert phys.sec.br_s is ph.sec.br_s and dgeom.buckets[0]["planes"] is st.geom.buckets[0]["planes"]
    x, p3, q = straight(64, 5e3)
    lanes = SC.initial(jax.random.PRNGKey(0), x, p3, np.zeros(64), q, s=s)
    buf = SC.empty_emission(s.buffer, lanes.x.dtype)
    key = jax.random.PRNGKey(4)
    run = st.chunk(8)
    assert st.chunk(8) is run and st.chunk(4) is not run
    new = run(key, lanes, buf)

    @jax.jit
    def closed(key, lanes, buf):
        return jax.lax.fori_loop(0, 8, lambda i, c: st.step(jax.random.fold_in(key, i), *c), (lanes, buf))
    old = closed(key, lanes, buf)
    for a, b in zip(jax.tree_util.tree_leaves(new), jax.tree_util.tree_leaves(old)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert run.lower(key, lanes, buf) is not None


def test_skipping_empty_buckets_is_bit_identical(ci_lib, monkeypatch):
    """Buckets no lane fills are skipped (SKIP_EMPTY, lax.cond): the same chunk without the skip gives the same lanes
    and rows, bit for bit (split scheme, decays, muonNuclear library, Highland, fluctuations, 1 T)."""
    s = SC.Settings(photonuclear="library", slots=16, buffer=1 << 14)
    geom = slab_geometry()
    x, p3, q = straight(64, 5e3)
    lanes = SC.initial(jax.random.PRNGKey(0), x, p3, np.zeros(64), q, s=s)
    key = jax.random.PRNGKey(4)
    out = {}
    for skip in (True, False):
        monkeypatch.setattr(SC, "SKIP_EMPTY", skip)
        st = stepper(geom, s, b=(0.0, 0.0, 1.0), lib=ci_lib)
        out[skip] = st.chunk(24)(key, lanes, SC.empty_emission(s.buffer, lanes.x.dtype))
    assert int(out[True][1].count) > 0                     # some buckets fired
    for a, b in zip(jax.tree_util.tree_leaves(out[True]), jax.tree_util.tree_leaves(out[False])):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_host_rows_do_not_hold_the_buffer():
    """_host copies the filled rows: a view of the buffer would keep every chunk's whole buffer in memory."""
    buf = SC.empty_emission(1 << 12, jnp.float64)._replace(count=jnp.asarray(3, jnp.int32))
    rows = SC._host(buf, ["a"])
    for k, v in rows.items():
        assert len(v) == 3 and v.base is None, k


def test_helix_uniform_field():
    """Vacuum in 1 T along z: the transverse radius and the pitch stay the helix's."""
    geom = DG.DSGeometry.from_pieces([box_piece("Far|G4_Al", (4000, 4000, 4000), (4100, 4100, 4100))], {})
    n = 8
    pt, pz = 500.0, 100.0
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p3 = np.stack([pt * np.cos(ang), pt * np.sin(ang), np.full(n, pz)], 1)
    q = np.where(np.arange(n) % 2 == 0, -1.0, 1.0)
    s = SC.Settings(decays=False, msc="none", fluct=False, max_steps=400, slots=8, buffer=64)
    fin, em, info = run_device(geom, s, np.zeros((n, 3)), p3, q, box=((-5000,) * 3, (5000,) * 3), b=(0.0, 0.0, 1.0))
    assert em["ke"].size == 0
    R = pt / (SC.K_HELIX * 1.0)
    u0 = p3 / np.linalg.norm(p3, axis=1)[:, None]
    towards = np.sign(q * SC.K_HELIX)[:, None] * np.cross(u0, [0.0, 0.0, 1.0])
    centre = R * towards / np.linalg.norm(towards, axis=1)[:, None]
    r = np.linalg.norm(fin["x"][:, :2] - centre[:, :2], axis=1)
    np.testing.assert_allclose(r, R, rtol=PATH_RTOL if SINGLE else 1e-6)
    np.testing.assert_allclose(fin["x"][:, 2], fin["path"] * pz / np.hypot(pt, pz), rtol=PATH_RTOL)
    beta = np.hypot(pt, pz) / np.sqrt(pt * pt + pz * pz + W.MMU ** 2)
    np.testing.assert_allclose(fin["t"], fin["path"] / (beta * SC.C_MM_NS), rtol=PATH_RTOL)
    np.testing.assert_allclose(fin["tkin"], np.sqrt(pt * pt + pz * pz + W.MMU ** 2) - W.MMU, rtol=ENERGY_RTOL)


def test_mudif_stream():
    """Every muon decays inside the window, its electron copied DECAY_COPIES times at 1/DECAY_COPIES."""
    geom = DG.DSGeometry.from_pieces([box_piece("Far|G4_Al", (9000, 9000, 9000), (9100, 9100, 9100))], {})
    n = 200
    tkin = 50.0
    p = np.sqrt(tkin * (tkin + 2 * W.MMU))
    s = SC.Settings(stream="mudif", decays=True, msc="none", fluct=False, slots=256, buffer=1 << 14)
    fin, em, info = run_device(geom, s, np.zeros((n, 3)), np.tile([p, 0.0, 0.0], (n, 1)), -np.ones(n),
                               box=((-2e4,) * 3, (2e4,) * 3), chunk=64)
    assert info["fates"]["decayed"] == n, info
    assert info["stream_weight"] == pytest.approx(SP.decay_stream_weight())
    assert np.all(em["process"] == SP.DECAY) and np.all(em["pdg"] == 11)
    assert np.bincount(em["mu"], minlength=n).tolist() == [SP.DECAY_COPIES] * n
    assert np.all(em["forced"]) and np.all(em["weight"] == pytest.approx(1.0 / SP.DECAY_COPIES))
    assert np.all(em["tau"] < SP.DECAY_WINDOW_NS) and np.all(fin["keep"])
    # the decay point is the muon's end, at the path its proper time gives
    gb = p / W.MMU
    np.testing.assert_allclose(fin["path"], fin["tau_d"] * gb * SC.C_MM_NS, rtol=PATH_RTOL)
    assert np.all(np.isfinite(em["ke"])) and np.all(em["ke"] > 0)


def test_highland_width(ci_lib):
    """The projected angle after the slab has Highland's width for the slab's x / X0."""
    n, tkin = 2000, 3e3
    s = SC.Settings(scheme="analog", decays=False, msc="highland", fluct=False, photonuclear="mean_loss", slots=256,
                    buffer=1 << 18)
    fin, _, _ = run_device(slab_geometry(), s, *straight(n, tkin))
    th = fin["u"][:, 0] / fin["u"][:, 2]
    p = np.sqrt(tkin * (tkin + 2 * W.MMU))
    beta2 = p * p / (p * p + W.MMU ** 2)
    x = SLAB / W.E.radiation_length_mm(M.COPPER)
    hl = 13.6 / (np.sqrt(beta2) * p) * np.sqrt(x) * (1 + 0.038 * np.log(x / beta2))
    assert np.std(th) == pytest.approx(hl, rel=0.08)


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp
import cosmicfastsim
from hepsimkernels import precision as dprec, materials as M, munuclear as N
from cosmicfastsim import dsgeometry as DG, stagec_jax as SC, weights as W
import test_stagec_jax as T
assert dprec.SINGLE
lib = N.library(N.CI_NAME)
s = SC.Settings(scheme="analog", decays=False, msc="highland", fluct=True, slots=256, buffer=1 << 18)
fin, em, info = T.run_device(T.slab_geometry(), s, *T.straight(400, 3e3), lib=lib, lanes=160)
assert info["fates"]["exited"] == 400 and info["refills"] == 240, info
assert fin["x"].dtype == np.float32 and em["ke"].dtype == np.float32
geom = DG.DSGeometry.from_pieces([T.box_piece("Far|G4_Al", (4000, 4000, 4000), (4100, 4100, 4100))], {})
p3 = np.array([[500.0, 0.0, 100.0]])
s2 = SC.Settings(decays=False, msc="none", fluct=False, max_steps=400, slots=8, buffer=64)
fh, _, _ = T.run_device(geom, s2, np.zeros((1, 3)), p3, -np.ones(1), box=((-5000,) * 3, (5000,) * 3), b=(0.0, 0.0, 1.0))
np.savez(OUT, tkin=fin["tkin"], proc=np.array([SC.PROCESSES.index(p) for p in em["process"]]), x=fh["x"])
print("ok")
'''


def test_float32_mode(tmp_path, ci_lib):
    env = {k: v for k, v in os.environ.items() if k != "MU2EFS_DEVICE_FLOAT"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "cosmic" / "tests"), str(ROOT / "cosmic"), str(ROOT / "core"),
                                         env.get("PYTHONPATH", "")])
    out = tmp_path / "f32.npz"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + FLOAT32], env=env, capture_output=True,
                       text=True, timeout=1500)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    d = np.load(out)
    ref = run_reference(400, 3e3, "analog", ci_lib, fluct=True)
    tr = np.array([x.tkin_end for x in ref])
    sig = np.sqrt(d["tkin"].var() / 400 + tr.var() / 400)
    assert abs(d["tkin"].mean() - tr.mean()) < 4.5 * sig + 2e-3 * (3e3 - tr.mean())
    n_dev = np.bincount(d["proc"], minlength=5)[:3] / 400
    rp = np.concatenate([x.sec["process"] for x in ref])
    n_ref = np.array([(rp == p).sum() for p in SP.PROCESSES]) / 400
    assert np.all(np.abs(n_dev - n_ref) < 4.5 * np.sqrt((n_dev + n_ref) * 2 / 400) + 0.02 * n_ref), (n_dev, n_ref)
    R = 500.0 / SC.K_HELIX
    r = np.hypot(d["x"][0, 0], d["x"][0, 1] - R)
    assert abs(r - R) < 1e-3 * R
