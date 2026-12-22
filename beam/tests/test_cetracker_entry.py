"""Unit tests: DeviceChain.transport with and without the entry library (opt-in approximation ce_transport=library).

The default path (entry_library=None) must return what main's transport returned, bit for bit, in both dtypes: the
CE chain with fold_in(key, 0), the plane state from its Result, the sampled rows with fold_in(key, 6); the only new
key is "entry" (None). With a library, "cechain" is None and the plane state is the draw's (fold_in(key, 7)).
A chain is assembled without __init__ (no Offline files): toy geometry, a constant field, a toy nrow library."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
NR = pytest.importorskip("trkfastsim.recoresp.nrow")

from beamfastsim import cechain as C              # noqa: E402
from beamfastsim import cechain_jax as CJ         # noqa: E402
from beamfastsim import cetracker as H            # noqa: E402
from beamfastsim import entrylib as EL            # noqa: E402
from beamfastsim import geometry as G             # noqa: E402

AXIS = -3904.0
B = (0.0, 0.0, 1.0)
MAIN_KEYS = {"cechain", "has_entry", "x", "p", "t", "tracker", "nrow", "nrow_dts", "timing"}


def _geom():
    fz = 5800.0 + 22.0 * np.arange(5)
    beam = G.BeamGeometry(AXIS, fz, np.full(5, 21.5), np.full(5, 75.0), np.full(5, 0.0528), 4204.6, 25.4, 235.0,
                          525.0, 300.0, 0.5, 6000.0, 7000.0, 454.0, 4280.0, 8530.0)
    return C.CEGeometry(beam, 454.0, 728.4, 20.0, z_plane=8539.9, ring_t=9.525, ring_hl=6.35)


def _births(n, seed=1):
    rng = np.random.default_rng(seed)
    g = _geom()
    k = rng.integers(0, 5, n)
    r = np.sqrt(rng.uniform(21.5 ** 2, 75.0 ** 2, n))
    ph = rng.uniform(0, 2 * np.pi, n)
    x = np.stack([AXIS + r * np.cos(ph), r * np.sin(ph), g.beam.foil_z[k] + rng.uniform(-0.05, 0.05, n)], axis=1)
    return x, C.isotropic(rng, n), np.full(n, C.P_CE_AL), rng.uniform(0.0, 1000.0, n)


def _nrow_library():
    rng = np.random.default_rng(2)
    n = 4000
    x = np.stack([AXIS + rng.uniform(-300, 300, n), rng.uniform(-300, 300, n), np.full(n, 8539.9)], axis=1)
    p = np.stack([rng.normal(0, 50, n), rng.normal(0, 50, n), rng.uniform(40, 90, n)], axis=1)
    return NR.build(np.ones(n, bool), rng.integers(10, 60, n), x, p, np.array([AXIS, 0.0]), 1.0)


def _chain(dtype, entry=None):
    jax.config.update("jax_enable_x64", True)
    ch = object.__new__(H.DeviceChain)
    ch.dt = np.dtype(dtype)
    ch.cg = _geom()
    ch.maps = np.asarray(B)
    ch.lanes, ch.ce_unroll, ch.ce_shrink, ch._mb = None, True, 2, {}
    ch.nrow = NR.to_device(_nrow_library(), ch.dt)
    ch._nrow_sample = jax.jit(NR.sample)
    ch.entry = entry
    ch.hits = None
    return ch


def _main_transport(ch, births, seed):
    """main's DeviceChain.transport (589ece6f) on the sampled-rows path, as it was written."""
    import jax.numpy as jnp
    from mu2efastsim import eioni
    x, u, p, t0 = (np.asarray(v, float) for v in births)
    key = jax.random.PRNGKey(seed)
    r = CJ.transport(jax.random.fold_in(key, 0), ch.cg, ch.maps, x, u, p, t0, h=10.0, dtype=ch.dt, lanes=ch.lanes,
                     unroll=ch.ce_unroll, shrink=ch.ce_shrink, device_out=True, positron=False, **ch._mb)
    has = r.fate == C.PLANE
    pm = jnp.sqrt(r.T * (r.T + 2.0 * eioni.ME))
    pe = r.u / jnp.linalg.norm(r.u, axis=1, keepdims=True) * pm[:, None]
    nrow = ch._nrow_sample(ch.nrow, jax.random.fold_in(key, 6), has, r.x, pe)
    return dict(cechain=r, has_entry=has, x=r.x, p=pe, t=r.t, tracker=None, nrow=nrow, nrow_dts=None)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_default_transport_is_main_bit_for_bit(dtype):
    ch = _chain(dtype)
    births = _births(400)
    res = ch.transport(births, 11)
    ref = _main_transport(ch, births, 11)
    assert set(res) == MAIN_KEYS | {"entry"} and res["entry"] is None
    for k in ("has_entry", "x", "p", "t", "nrow"):
        np.testing.assert_array_equal(np.asarray(res[k]), np.asarray(ref[k]), err_msg=k)
    for f, v in ref["cechain"]._asdict().items():
        if v is not None:
            np.testing.assert_array_equal(np.asarray(getattr(res["cechain"], f)), np.asarray(v), err_msg=f)
    assert res["tracker"] is None and res["nrow_dts"] is None


def _toy_entry(dtype, tmp_path):
    """A toy library (beam/tests/test_entrylib.py's transfer) on the chain's geometry, on the device."""
    x, u, p, t = _births(30000, seed=4)
    T = np.sqrt(p ** 2 + EL.ME ** 2) - EL.ME
    ok = u[:, 2] > -0.9
    ex = x + 10.0 * u
    has = ok & (u[:, 2] > 0.3)
    rec = dict(species=np.zeros(len(x), np.int8), x0=x, u0=u, T0=T, t0=t, env_ok=ok, env_late=np.zeros(len(x), bool),
               env_side=np.full(len(x), 2, np.int8), env_x=ex, env_u=u, env_T=T - 0.2, env_t=t + 1.0, has_entry=has,
               x1=ex + np.array([0.0, 0.0, 8539.9]) - np.array([0.0, 0.0, 1.0]) * ex[:, 2:3], u1=u, T1=T - 0.3,
               t1=t + 11.0)
    t1, t2 = EL.build([rec], _geom(), "toy-maps", storage=np.float64)
    EL.save_target(tmp_path / "t.npz", t1)
    EL.save_ds(tmp_path / "d.npz", t2)
    return EL.to_device(EL.load(tmp_path / "t.npz", tmp_path / "d.npz", _geom(), "toy-maps"), dtype)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_library_transport_takes_the_draw(dtype, tmp_path):
    import jax.numpy as jnp
    from mu2efastsim import eioni
    dl = _toy_entry(dtype, tmp_path)
    ch = _chain(dtype, entry=dl)
    x, u, p, t0 = births = _births(500, seed=5)
    res = ch.transport(births, 12)
    assert set(res) == MAIN_KEYS | {"entry"} and res["cechain"] is None and res["entry"] is not None
    d = EL.sample(dl, jax.random.fold_in(jax.random.PRNGKey(12), 7), x, u, np.sqrt(p * p + eioni.ME ** 2) - eioni.ME,
                  t0)
    for k in ("has_entry", "x", "t"):
        np.testing.assert_array_equal(np.asarray(res[k]), np.asarray(d[k]), err_msg=k)
    pm = jnp.sqrt(d["T"] * (d["T"] + 2.0 * eioni.ME))
    np.testing.assert_allclose(np.asarray(res["p"]), np.asarray(d["u"] / jnp.linalg.norm(d["u"], axis=1,
                                                                                        keepdims=True) * pm[:, None]),
                               rtol=1e-6 if dtype == np.float32 else 1e-12)
    has = np.asarray(res["has_entry"])
    assert 0.25 < has.mean() < 0.5                          # isotropic with cos(theta) > 0.3: about 0.35
    np.testing.assert_allclose(np.asarray(res["x"])[has, 2], 8539.9, atol=1e-2)
    assert (np.asarray(res["nrow"])[~has] == 0).all() and (np.asarray(res["nrow"])[has] > 0).all()


def test_library_transport_refuses_starts_outside_the_target(tmp_path):
    from mu2efastsim.library.domain import OutOfDomain
    ch = _chain(np.float64, entry=_toy_entry(np.float64, tmp_path))
    x, u, p, t0 = _births(5, seed=6)
    x[0, 2] = 7500.0
    with pytest.raises(OutOfDomain):
        ch.transport((x, u, p, t0), 1)


def test_entry_stream_id_is_not_used_by_another_stream():
    # stream ids folded into the chain's root key PRNGKey(seed): 0 CE chain, 1 tracker, 2 response, 3 digis,
    # 4 albedo, 5 deltas, 6 sampled rows, 7 entry library, POSITRON_STREAM the positron leg
    import inspect
    import re
    src = inspect.getsource(H.DeviceChain)
    ids = re.findall(r"fold_in\(key, (\w+)\)", inspect.getsource(H.DeviceChain.transport))
    assert ids.count("7") == 1 and "7" not in re.findall(r"fold_in\(jax\.random\.PRNGKey\(seed\), (\w+)\)", src)
    assert H.POSITRON_STREAM != 7
