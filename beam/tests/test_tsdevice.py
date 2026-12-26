"""Device TS transport: geometry and field parity with the NumPy route, and transport invariants."""
import gc
import xml.etree.ElementTree as ET

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from beamfastsim import tsdevice as dev, tsphysics as phys  # noqa: E402
from beamfastsim.tsfield import FieldBank  # noqa: E402
from beamfastsim.tsgeometry import Geometry  # noqa: E402
from mu2efastsim import ehelix, eloss_jax, materials  # noqa: E402

from test_tsfield import header  # noqa: E402
from test_tsgeometry import _fixture  # noqa: E402


@pytest.fixture(autouse=True)
def _release_jax_caches_per_test_with_runslow(request):
    """With --runslow: after each test, drop the compiled programs and their buffers (jax.clear_caches()), and
    (defensively) the bench's resident chains, which only a bench run with the TSDEV_* variables fills.
    The suite's conftest releases them per module only; with this module's slow tests added, its chains kept to the
    module's end filled a two-worker --runslow runner's 16 GB (one worker at ~12 GB, the runner shut down). Later
    tests recompile what they need, from the persistent compilation cache where it holds them. The per-change tier
    (no --runslow) keeps the per-module release."""
    yield
    if request.config.getoption("--runslow", default=False):
        jax.clear_caches()
        dev._BENCH_RESIDENT.clear()
        gc.collect()


@pytest.fixture(scope="module")
def geometry(tmp_path_factory):
    path = tmp_path_factory.mktemp("g") / "synthetic.gdml"
    ET.ElementTree(_fixture()).write(path)
    return Geometry(path)


def test_geometry_parity(geometry):
    g = dev.DeviceGeometry(geometry)
    rng = np.random.default_rng(1)
    lo = np.array([-500.0, -400.0, geometry.z_start - 100])
    hi = np.array([4500.0, 400.0, geometry.z_end + 100])
    a = rng.uniform(lo, hi, (4000, 3))
    b = a + rng.normal(0, 30, a.shape)
    np.testing.assert_array_equal(np.asarray(g.inside(jnp.asarray(a))), geometry.inside(a))
    cols = np.asarray(g.columns(jnp.asarray(a), jnp.asarray(b)))
    ref = geometry.columns(a, b)
    for m, name in enumerate(g.names):
        np.testing.assert_allclose(cols[:, m], ref[name], rtol=1e-12, atol=1e-9)
    assert any(ref[name].any() for name in g.names)


def test_field_parity(tmp_path):
    rng = np.random.default_rng(2)
    maps = [header(tmp_path, "a", grid=rng.normal(size=(4, 3, 5, 3)), reflect=True),
            header(tmp_path, "b", offset=(1.5, -2, 0), spacing=(0.5, 1, 1), grid=rng.normal(size=(5, 5, 6, 3)))]
    bank = FieldBank(maps, scale=1.5)
    fd = dev.DeviceField([(*ehelix.read_g4bl(str(h)), "flip" in h.read_text())
                          for h in maps], 1.5)
    x = rng.uniform([-1, -3, -0.5], [4, 3, 5.5], (3000, 3))
    b, ok = bank.evaluate(x)
    bd, okd = (np.asarray(v) for v in fd.evaluate(jnp.asarray(x)))
    np.testing.assert_array_equal(okd, ok)
    np.testing.assert_allclose(bd, b, rtol=1e-12, atol=1e-12)


class Tube:
    """Field-free straight vacuum tube z in [0, 100] with an optional aluminium slab at z in [40, 40 + slab]."""
    z_start, z_end = 0.0, 100.0

    def __init__(self, slab=0.0):
        self.names = ["Al"] if slab else []
        self.consts = [eloss_jax.consts(materials.ALUMINIUM)] if slab else []
        self.x0 = np.array([89.0])[:len(self.names)]
        self.slab = slab

    def inside(self, x):
        return (x[:, 2] >= -1e-8) & (x[:, 2] <= 100 + 1e-8) & (jnp.hypot(x[:, 0] + 100, x[:, 1]) < 500)

    def columns(self, a, b):
        if not self.slab:
            return jnp.zeros((a.shape[0], 0))
        d = b - a
        lo, hi = jnp.minimum(a[:, 2], b[:, 2]), jnp.maximum(a[:, 2], b[:, 2])
        overlap = jnp.clip(jnp.minimum(hi, 40 + self.slab) - jnp.maximum(lo, 40), 0, None)
        dz = jnp.where(hi > lo, hi - lo, 1.0)
        return (jnp.linalg.norm(d, axis=1) * jnp.where(hi > lo, overlap / dz, 0.0))[:, None]

    def columns_d(self, a, d):
        """The float32 (relative-step) form: from a start point and the step increment."""
        return self.columns(a, a + d)


class Zero:
    max_field_t = 0.0

    def evaluate(self, x):
        return jnp.zeros_like(x), jnp.ones(x.shape[0], bool)


class Axial:
    """Uniform axial field (along the tube): no bending of a track along z, but the step caps see |B|."""
    def __init__(self, bz):
        self.bz = bz
        self.max_field_t = abs(bz)

    def evaluate(self, x):
        return jnp.zeros_like(x).at[:, 2].set(self.bz), jnp.ones(x.shape[0], bool)


def _run(geom, pdg, p, n=200, settings=dev.Settings(step_mm=7.0), field=None):
    chunk = dev.make_ts_chunk(Zero() if field is None else field, geom, settings, chunk=64)
    x = np.tile([-100.0, 0, 0], (n, 1))
    return dev.transport_ts(chunk, geom, x, np.tile([0, 0, float(p)], (n, 1)), np.zeros(n), np.full(n, pdg),
                            jax.random.PRNGKey(0), min_bucket=64)


def test_straight_flight_reaches_plane():
    out = _run(Tube(), 13, 1000.0)
    ds = np.asarray(out.fate) == dev.DS
    assert ds.sum() >= 199
    np.testing.assert_allclose(np.asarray(out.x)[ds], np.tile([-100, 0, 100], (ds.sum(), 1)), atol=1e-9)
    np.testing.assert_allclose(np.asarray(out.t)[ds], 100 * np.hypot(1000, phys.MMU) / (1000 * phys.C_MM_NS))


def test_rangeout_in_slab_and_material_cap():
    out = _run(Tube(slab=20.0), 13, 20.0, settings=dev.Settings(step_mm=7.0, material_step_mm=0.1))
    fate = np.asarray(out.fate)
    assert np.all((fate == dev.RANGEOUT) | (fate == dev.MU_DECAY))   # a rare decay in flight is allowed
    rangeout = fate == dev.RANGEOUT
    assert rangeout.sum() >= 195
    assert np.all(np.asarray(out.mpath) < 3)
    assert np.all(np.asarray(out.steps)[rangeout] > 10)     # material-capped steps
    np.testing.assert_array_equal(np.asarray(out.p)[rangeout], 0)


def test_vacuum_step_is_the_default_and_keeps_the_straight_flight():
    """ts_vacuum_step: long steps through the field-free vacuum (the default) reach the plane exactly, in fewer
    steps than the fixed step (vacuum_step_mm 0)."""
    fixed = _run(Tube(), 13, 1000.0, n=50, settings=dev.Settings(step_mm=7.0, vacuum_step_mm=0.0))
    long = _run(Tube(), 13, 1000.0, n=50, settings=dev.Settings(step_mm=7.0, vacuum_step_mm=30.0))
    for out in (fixed, long):
        ds = np.asarray(out.fate) == dev.DS
        assert ds.sum() >= 49
        np.testing.assert_allclose(np.asarray(out.x)[ds], np.tile([-100, 0, 100], (ds.sum(), 1)), atol=1e-9)
        np.testing.assert_allclose(np.asarray(out.t)[ds], 100 * np.hypot(1000, phys.MMU) / (1000 * phys.C_MM_NS))
    assert np.max(np.asarray(long.steps)) <= 5 < np.min(np.asarray(fixed.steps))
    assert (dev.Settings().vacuum_step_mm, dev.Settings().vacuum_turn_cap) == (20.0, 0.1)


def test_vacuum_step_keeps_the_material_steps():
    """A trial chord that crosses material is not taken: the slab is still crossed in capped steps."""
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.1, vacuum_step_mm=30.0)
    out = _run(Tube(slab=20.0), 13, 20.0, settings=settings)
    fate = np.asarray(out.fate)
    rangeout = fate == dev.RANGEOUT
    assert rangeout.sum() >= 195
    assert np.all(np.asarray(out.mpath) < 3)
    assert np.all(np.asarray(out.steps)[rangeout] > 10)
    assert np.all(np.asarray(out.path)[rangeout] >= 40)       # every lane reached the slab


def test_vacuum_turn_cap_levels():
    """In a field the default vacuum step (level long) is capped at 0.1 rad of turning (13.3 mm at R = 133 mm) and
    the 0.25 mm sagitta; level sagitta (turn cap 0) by the sagitta only (sqrt(8 R 0.25) = 16.3 mm): both reach the
    plane exactly, sagitta in the fewest steps. No step is longer than its level's cap."""
    field = Axial(40.0 / (ehelix.K * 133.0))           # R = 133 mm for 40 MeV/c
    runs = {name: _run(Tube(), 13, 40.0, n=20, field=field, settings=dev.Settings(step_mm=7.0, **kw))
            for name, kw in (("sagitta", dict(vacuum_turn_cap=0.0)), ("long", {}), ("fixed", dict(vacuum_step_mm=0.0)))}
    steps = {}
    for name, out in runs.items():
        ds = np.asarray(out.fate) == dev.DS
        assert ds.sum() >= 19, name                     # a rare decay in flight is allowed
        np.testing.assert_allclose(np.asarray(out.x)[ds], np.tile([-100, 0, 100], (ds.sum(), 1)), atol=1e-9)
        steps[name] = np.asarray(out.steps)[ds]
        if name != "fixed":
            cap = np.sqrt(8 * 133.0 * 0.25) if name == "sagitta" else 13.3
            assert np.all(steps[name] * (cap + 0.01) >= np.asarray(out.path)[ds]), name
    assert np.max(steps["sagitta"]) < np.min(steps["long"])
    assert np.max(steps["long"]) < np.min(steps["fixed"])


class HalfSlab(Tube):
    """Tube with the aluminium slab only for lanes at x > -120 mm: lanes at x = -150 mm cross its z range in vacuum."""

    def columns(self, a, b):
        return jnp.where((a[:, 0] > -120.0)[:, None], super().columns(a, b), 0.0)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_material_step_levels(monkeypatch, dtype):
    """ts_material_step: the material cap binds only in material. In one pass, lanes that miss the slab get the same
    transport at the coarse level (1 mm) as at the fine level (0.25 mm), bit for bit (every lane in one layout: no
    gathered material, shortening, dE/dx or DS-plane buckets, no vacuum steps, no compaction below the 256-lane
    bucket, so each lane runs the same arithmetic in both runs). Lanes that hit it range out at both
    levels (a rare decay in flight is allowed), at the coarse level in fewer steps on average, and the mean per-muon
    difference in stopping depth is within 4 sigma plus 2 % of the depth (bound set before any run)."""
    monkeypatch.setattr(dev, "MATERIAL_FRACTION", 0.0)
    monkeypatch.setattr(dev, "SHRINK_LEVELS", ())
    monkeypatch.setattr(dev, "DEDX_FRACTION", 0.0)
    monkeypatch.setattr(dev, "CROSS_FRACTION", 1.0)
    n = 200
    hit = np.arange(n) % 2 == 0
    pz = np.random.default_rng(9).uniform(60.0, 90.0, n)    # muon ranges ~5-25 mm of aluminium
    out = {}
    with dev.precision_scope(dtype):
        geom = HalfSlab(slab=40.0)
        x = np.stack([np.where(hit, -100.0, -150.0), np.zeros(n), np.zeros(n)], 1)
        p = np.stack([np.zeros(n), np.zeros(n), pz], 1)
        for level, cap in (("fine", 0.25), ("coarse", 1.0)):
            settings = dev.Settings(step_mm=7.0, material_step_mm=cap, vacuum_step_mm=0.0)
            chunk = dev.make_ts_chunk(Zero(), geom, settings, chunk=64)
            out[level] = dev.transport_ts(chunk, geom, x, p, np.zeros(n), np.full(n, 13), jax.random.PRNGKey(12),
                                          min_bucket=256)
    fine, coarse = out["fine"], out["coarse"]
    assert np.mean(np.asarray(fine.fate)[~hit] == dev.DS) >= 0.97        # the misses fly through to the plane
    for f in dev.TSState._fields:
        if getattr(fine, f) is not None and f != "hist":
            np.testing.assert_array_equal(np.asarray(getattr(coarse, f))[~hit], np.asarray(getattr(fine, f))[~hit],
                                          err_msg=f)
    both = hit.copy()
    for o in (fine, coarse):
        fate = np.asarray(o.fate)
        assert np.all((fate[hit] == dev.RANGEOUT) | (fate[hit] == dev.MU_DECAY))
        assert not np.any(fate == dev.UNCONVERGED)
        both &= fate == dev.RANGEOUT
    assert both.sum() >= hit.sum() - 5
    assert np.asarray(coarse.steps)[both].mean() < np.asarray(fine.steps)[both].mean()
    d = np.asarray(fine.x, np.float64)[both, 2] - 40.0
    diff = np.asarray(coarse.x, np.float64)[both, 2] - 40.0 - d
    assert abs(diff.mean()) < 4 * diff.std() / np.sqrt(len(diff)) + 0.02 * d.mean(), (diff.mean(), diff.std())


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_eloss_dtype_keyword(monkeypatch, dtype):
    """ts_eloss_dtype: make_ts_chunk(eloss_dtype=) sets the energy-loss sampling dtype and overrides ELOSS_DTYPE
    (TSDEV_ELOSS_DTYPE). Read from the traced sampler and the lowered chunk (an equal program gives an equal
    transport, bit for bit): in a float64 chain eloss_dtype="float32" samples in float32 and lowers to the
    TSDEV_ELOSS_DTYPE=float32 program, eloss_dtype="default" samples in float64 under TSDEV_ELOSS_DTYPE=float32 and
    lowers to the default program, and the float32 program differs from the default; in a float32 chain the float32
    level lowers to the chain level's program. The transport statistics of the float32 level: the nightly
    test_float32_eloss_option."""
    n = 64
    seen = []
    sample = dev.eloss_jax._sample

    def recording(key, c, p, *a, **k):
        seen[-1].add(jnp.result_type(p))
        return sample(key, c, p, *a, **k)

    monkeypatch.setattr(dev.eloss_jax, "_sample", recording)
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.5)
    cases = (("float32", "default"), ("default", "float32"), (None, "float32"), (None, "default"))
    text = {}
    with dev.precision_scope(dtype):
        geom = Tube(slab=10.0)
        key = jax.random.PRNGKey(7)
        st = dev.ts_initial(np.tile([-100.0, 0, 0], (n, 1)), np.tile([0.0, 0, 70.0], (n, 1)), np.zeros(n),
                            np.full(n, 13), len(geom.names), key)
        for kw, env in cases:
            seen.append(set())
            monkeypatch.setattr(dev, "ELOSS_DTYPE", env)
            chunk = dev.make_ts_chunk(Zero(), geom, settings, chunk=16, eloss_dtype=kw)
            monkeypatch.setattr(dev, "ELOSS_DTYPE", "default")     # a change after the build does not reach it
            text[kw, env] = jax.jit(chunk).lower(key, st).as_text()
        with pytest.raises(ValueError, match="TSDEV_ELOSS_DTYPE"):
            dev.make_ts_chunk(Zero(), geom, settings, chunk=16, eloss_dtype="float16")
    fd, f32 = jnp.dtype(dtype), jnp.dtype("float32")
    assert seen == [{f32}, {fd}, {f32}, {fd}]
    assert text["float32", "default"] == text[None, "float32"]
    assert text["default", "float32"] == text[None, "default"]
    if dtype == "float64":
        assert text["float32", "default"] != text[None, "default"]
    else:
        assert text["float32", "default"] == text[None, "default"]


@pytest.mark.slow
def test_full_gather_bucket_defers_lanes(monkeypatch):
    """With a small shrink bucket, over-cap lanes beyond it wait a step; every lane still ranges out."""
    monkeypatch.setattr(dev, "SHRINK_LEVELS", (0.05,))
    out = _run(Tube(slab=20.0), 13, 20.0, n=1000, settings=dev.Settings(step_mm=7.0, material_step_mm=0.1))
    fate = np.asarray(out.fate)
    assert np.all((fate == dev.RANGEOUT) | (fate == dev.MU_DECAY))
    assert np.sum(np.asarray(out.waits)) > 0
    assert not np.any(fate == dev.UNCONVERGED)


def _draw_log():
    """A DRAW_TRACE recorder: per particle (its key), the draw keys it consumed, in step order."""
    log = {}

    def record(lk, go, pk, steps, path, decayed):
        lk, go, pk, steps = (np.asarray(a) for a in (lk, go, pk, steps))
        for i in np.flatnonzero(go):
            log.setdefault(tuple(pk[i]), {})[int(steps[i]) - 1] = tuple(lk[i])
    return log, record


@pytest.mark.slow   # three layouts x two dtypes with the draw trace: ~500 s each dtype on a CI runner
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_lane_layout_changes_no_particle(monkeypatch, dtype):
    """Every particle draws from its own key and step count. Against every lane in one pool, the pool size, the
    compaction floor, a gathered material bucket and a small shortening bucket (both with waits) give:
    1. each particle the same step keys: exactly one per executed step (no counter advance on a wait, none skipped
       or repeated), each fold_in(its own key, step), recorded through DRAW_TRACE (that each draw of a step uses
       its particle's step key is shown by the exact float64 fates and kinematics of 2. and 3.);
    2. each particle the same fate;
    3. the same step count, path, end point, momentum and time: exactly in float64; in float32 a step count may
       differ by one step on at most 1% of the particles (roundoff in the differently shaped programs moves a step
       boundary), and on the others path, x, p and t agree within physics-negligible bounds.
    Muons and pions (decays in flight) through an aluminium slab."""
    monkeypatch.setattr(dev, "GATHER_FLOOR", 8)
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.5)
    n = 600                                         # ~420 pions: about 15 decay in flight in either dtype
    rng = np.random.default_rng(11)
    pdg = np.where(rng.random(n) < 0.7, -211, 13)
    pz = rng.uniform(20.0, 90.0, n)
    layouts = {"every lane": dict(material=0.0, shrink=(), pool=None, min_bucket=512),
               "buckets": dict(material=0.05, shrink=(0.05,), pool=None, min_bucket=16),
               "small pool": dict(material=0.05, shrink=(0.3, 0.015625), pool=64, min_bucket=8)}
    out, draws = {}, {}
    with dev.precision_scope(dtype):
        geom = Tube(slab=6.0)
        x = np.tile([-100.0, 0, 0], (n, 1))
        p = np.stack([np.zeros(n), np.zeros(n), pz], 1)
        for name, lay in layouts.items():
            monkeypatch.setattr(dev, "MATERIAL_FRACTION", lay["material"])
            monkeypatch.setattr(dev, "SHRINK_LEVELS", lay["shrink"])
            draws[name], record = _draw_log()
            monkeypatch.setattr(dev, "DRAW_TRACE", record)
            chunk = dev.make_ts_chunk(Zero(), geom, settings, chunk=16)
            out[name] = dev.transport_ts(chunk, geom, x, p, np.zeros(n), pdg, jax.random.PRNGKey(4),
                                         min_bucket=lay["min_bucket"], pool=lay["pool"])
            jax.effects_barrier()
    ref = out["every lane"]
    fate, steps = np.asarray(ref.fate), np.asarray(ref.steps)
    keys = [tuple(k) for k in np.asarray(ref.key)]
    assert np.any(fate == dev.RANGEOUT) and np.any(fate == dev.DS) and np.any(np.asarray(ref.decayed))
    assert np.sum(np.asarray(out["buckets"].waits)) > 0
    for name, o in out.items():
        # 1. the draws: one draw key per executed step, the same key at the same step of the same particle
        np.testing.assert_array_equal(np.asarray(o.key), np.asarray(ref.key), err_msg=name)
        o_steps = np.asarray(o.steps)
        for i, k in enumerate(keys):
            mine, theirs = draws[name].get(k, {}), draws["every lane"].get(k, {})
            assert sorted(mine) == list(range(o_steps[i])), (name, i)
            assert all(mine[c] == theirs[c] for c in range(min(o_steps[i], steps[i]))), (name, i)
        # 2. the fates
        np.testing.assert_array_equal(np.asarray(o.fate), fate, err_msg=name)
        np.testing.assert_array_equal(np.asarray(o.pdg), np.asarray(ref.pdg), err_msg=name)
        # 3. the steps and the kinematics
        same = o_steps == steps
        if dtype == "float64":
            assert same.all(), name
        else:
            assert np.all(np.abs(o_steps - steps) <= 1) and (~same).mean() <= 0.01, (name, np.flatnonzero(~same))
        if dtype == "float64":
            for f in ("path", "x", "p", "t"):
                np.testing.assert_allclose(np.asarray(getattr(o, f))[same], np.asarray(getattr(ref, f))[same],
                                           rtol=0, atol=1e-9, err_msg=f"{name} {f}")
            continue
        # float32: path, x, p and t start from a 1-ulp difference that energy loss amplifies toward range-out (a
        # slower particle loses more; the kick scales as 1/(p beta); time as 1/beta), so they are bounded at
        # physics-negligible scales chosen up front, far below detector resolution: |dp| <= 1e-3 of the initial |p|,
        # |dx| <= 0.1 mm, |dt| <= 0.01 ns. Path is a sum of step lengths and grows near range-out just as x does, so
        # it has x's scale, |dpath| <= 0.1 mm. (An earlier bound of 64 float32 ulps of the box diagonal, 0.0078 mm,
        # failed on one runner: 1 of 599 particles at 0.0112 mm, near range-out, with the same step count.)
        np.testing.assert_allclose(np.asarray(o.path)[same], np.asarray(ref.path)[same], rtol=0, atol=0.1,
                                   err_msg=f"{name} path")
        dp = np.linalg.norm(np.asarray(o.p, np.float64) - np.asarray(ref.p, np.float64), axis=1)[same]
        assert np.all(dp <= 1e-3 * pz[same]), (name, np.max(dp / pz[same]))
        np.testing.assert_allclose(np.asarray(o.x)[same], np.asarray(ref.x)[same], rtol=0, atol=0.1, err_msg=name)
        np.testing.assert_allclose(np.asarray(o.t)[same], np.asarray(ref.t)[same], rtol=0, atol=0.01, err_msg=name)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_pion_decay_fires_on_the_step_its_decay_length_limits(monkeypatch, dtype):
    """Pions in a field-free vacuum tube decay on the step that reaches their decay length (path = L, from the
    initial proper lifetime), never one short step later: no executed step before the decay step had reached L."""
    n = 1500                                        # decay lengths ~560-840 mm x lifetime: ~13% decay in 100 mm
    rng = np.random.default_rng(5)
    pz = rng.uniform(10.0, 15.0, n)
    pdg = np.full(n, -211)
    key = jax.random.PRNGKey(8)
    log = {}

    def record(lk, go, pk, steps, path, decayed):
        go, pk, steps, path, dec = (np.asarray(a) for a in (go, pk, steps, path, decayed))
        for i in np.flatnonzero(go):
            log.setdefault(tuple(pk[i]), {})[int(steps[i]) - 1] = (float(path[i]), bool(dec[i]))

    monkeypatch.setattr(dev, "DRAW_TRACE", record)
    with dev.precision_scope(dtype):
        geom = Tube()
        x = np.tile([-100.0, 0, 0], (n, 1))
        p = np.stack([np.zeros(n), np.zeros(n), pz], 1)
        st0 = dev.ts_initial(x, p, np.zeros(n), pdg, 0, jax.random.split(key)[0])
        chunk = dev.make_ts_chunk(Zero(), geom, dev.Settings(step_mm=7.0), chunk=16)
        out = dev.transport_ts(chunk, geom, x, p, np.zeros(n), pdg, key, min_bucket=64)
        jax.effects_barrier()
    decay_len = np.asarray(st0.remaining, np.float64) * pz * phys.C_MM_NS / phys.MPI
    rel = 1e-9 if dtype == "float64" else 1e-4
    decayed = np.flatnonzero(np.asarray(out.decayed).astype(bool))
    assert len(decayed) >= 100
    for i, k in ((i, tuple(np.asarray(out.key)[i])) for i in decayed):
        tr = log[k]
        c = min(c for c, (_, d) in tr.items() if d)
        assert tr[c][0] == pytest.approx(decay_len[i], rel=rel), i
        assert c == 0 or tr[c - 1][0] < decay_len[i] * (1 - rel), (i, tr[c - 1][0], decay_len[i])


def test_lifetime_key_is_no_step_key():
    """A particle's lifetime key is not the key of any of its steps (the lifetime tag is above every step count)."""
    pk = dev.particle_keys(jax.random.PRNGKey(3), 4)
    life = np.asarray(dev._sub(pk, dev._DRAW_LIFE))
    steps = {tuple(r) for s in range(0, 300) for r in np.asarray(jax.vmap(jax.random.fold_in)(pk, jnp.full(4, s)))}
    assert not steps & {tuple(r) for r in life}
    assert dev.Settings().max_steps < dev._DRAW_LIFE


@pytest.mark.slow   # two 2000-muon chains: ~400 s on a CI runner
def test_float32_eloss_option(monkeypatch):
    """TSDEV_ELOSS_DTYPE=float32 (an approximation, off by default) runs the TS energy-loss sampler in float32 inside
    a float64 chain: the sampler sees float32 inputs, and the float32 draws are other samples of the same
    distributions (float32 uniforms use the random bits differently), so the range-out fraction and the mean stopping
    depth of muons in a thick slab agree with the default within statistics while the result is not the default's;
    the mode is fixed when the chunk is built, and any other value is refused there."""
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.5)
    n = 2000
    pz = np.random.default_rng(2).uniform(80.0, 120.0, n)     # ranges about the 40 mm slab
    out, seen = {}, {}
    sample = dev.eloss_jax._sample

    def recording(key, c, p, *a, **k):          # the dtype the sampler is traced with, per mode
        seen.setdefault(mode, set()).add(jnp.result_type(p))
        return sample(key, c, p, *a, **k)

    monkeypatch.setattr(dev.eloss_jax, "_sample", recording)
    with dev.precision_scope("float64"):
        geom = Tube(slab=40.0)
        x = np.tile([-100.0, 0, 0], (n, 1))
        p = np.stack([np.zeros(n), np.zeros(n), pz], 1)
        for mode in ("default", "float32"):
            monkeypatch.setattr(dev, "ELOSS_DTYPE", mode)
            chunk = dev.make_ts_chunk(Zero(), geom, settings, chunk=16)
            monkeypatch.setattr(dev, "ELOSS_DTYPE", "default")     # a change after the build does not reach it
            out[mode] = dev.transport_ts(chunk, geom, x, p, np.zeros(n), np.full(n, 13), jax.random.PRNGKey(6),
                                         min_bucket=64)
        assert out["float32"].p.dtype == np.float64
        assert seen == {"default": {jnp.dtype("float64")}, "float32": {jnp.dtype("float32")}}
        monkeypatch.setattr(dev, "ELOSS_DTYPE", "float16")
        with pytest.raises(ValueError, match="TSDEV_ELOSS_DTYPE"):
            dev.make_ts_chunk(Zero(), geom, settings, chunk=16)
    d, f = out["default"], out["float32"]
    assert np.isfinite(np.asarray(d.p)).all() and np.isfinite(np.asarray(f.p)).all()
    stop_d, stop_f = np.asarray(d.fate) == dev.RANGEOUT, np.asarray(f.fate) == dev.RANGEOUT
    assert 0.2 < stop_d.mean() < 0.95
    assert abs(stop_f.mean() - stop_d.mean()) < 4 * np.sqrt(stop_d.mean() * (1 - stop_d.mean()) / n)
    zd, zf = np.asarray(d.x)[stop_d, 2], np.asarray(f.x)[stop_f, 2]
    assert abs(zf.mean() - zd.mean()) < 4 * np.hypot(zd.std() / np.sqrt(len(zd)), zf.std() / np.sqrt(len(zf)))
    assert not np.array_equal(np.asarray(f.p), np.asarray(d.p))


def test_particle_keys_follow_the_index():
    a = np.asarray(dev.particle_keys(jax.random.PRNGKey(3), 5))
    assert len({tuple(r) for r in a}) == 5
    np.testing.assert_array_equal(a[:3], np.asarray(dev.particle_keys(jax.random.PRNGKey(3), 3)))


@pytest.mark.slow
def test_material_bucket_runs_only_in_material_lanes(monkeypatch):
    """Material slots on a gathered bucket, with the every-lane branch when more lanes are in material: the slab
    ranges out as with every lane (fraction 0.9: the bucket once a tenth has stopped; 0.02: mostly every lane)."""
    monkeypatch.setattr(dev, "GATHER_FLOOR", 8)
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.1)
    runs = {}
    for frac in (0.0, 0.9, 0.02):
        monkeypatch.setattr(dev, "MATERIAL_FRACTION", frac)
        runs[frac] = _run(Tube(slab=20.0), 13, 20.0, n=1000, settings=settings)
    ref = np.asarray(runs[0.0].path)[np.asarray(runs[0.0].fate) == dev.RANGEOUT]
    for frac, out in runs.items():
        fate = np.asarray(out.fate)
        assert np.all((fate == dev.RANGEOUT) | (fate == dev.MU_DECAY)), frac
        assert not np.any(fate == dev.UNCONVERGED)
        path = np.asarray(out.path)[fate == dev.RANGEOUT]
        assert abs(path.mean() - ref.mean()) < 5 * np.hypot(path.std() / np.sqrt(len(path)), ref.std() / np.sqrt(len(ref)))


@pytest.mark.pr_params("20.0-float64", "20.0-float32")   # 100 MeV/c nightly: ~220 s each dtype on a CI runner
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("p", [20.0, 100.0])
def test_dedx_bucket_changes_no_particle(monkeypatch, dtype, p):
    """dE/dx on the gathered material lanes only (TSDEV_DEDX_FRACTION), through the bucket (0.5) and mostly the
    every-lane branch (0.02): every TS state array equals the every-lane run. p = 20 MeV/c ranges out in the slab (the
    in-material count falls as lanes stop); 100 MeV/c crosses it."""
    monkeypatch.setattr(dev, "GATHER_FLOOR", 8)
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.1)
    runs = {}
    for frac in (0.0, 0.5, 0.02):
        monkeypatch.setattr(dev, "DEDX_FRACTION", frac)
        with dev.precision_scope(dtype):
            runs[frac] = _host(_run(Tube(slab=20.0), 13, p, n=256, settings=settings))
    ref = runs[0.0]
    assert np.any(np.asarray(ref.mpath) > 0)
    for frac in (0.5, 0.02):
        _agree_to_rounding(runs[frac], ref, dtype)


class Bumpy:
    """Smooth non-uniform field, covered only below z = 95 mm (the lanes that step past it end as field_missing)."""
    max_field_t = 1.2

    def evaluate(self, x):
        b = jnp.stack([0.05 * jnp.sin(x[:, 2] / 7.0), 0.04 * jnp.cos(x[:, 0] / 11.0),
                       1.0 + 0.1 * jnp.sin(x[:, 2] / 13.0 + x[:, 1] / 17.0)], axis=1)
        return b, x[:, 2] < 95.0


def _agree_to_rounding(new, ref, dtype, skip=("b", "bflag")):
    """A lane layout's TS state against the reference layout's. XLA rounds the same per-lane arithmetic differently in
    another fusion or array shape, so bit-equality is not asserted: float64 keeps every integer array (fates, step
    counts, species) and agrees to rounding in the floats; float32, where one rounding difference can change a lane's
    step count and so its draws, keeps the fate and step count of all but a few lanes."""
    ints = [f for f in dev.TSState._fields if f not in skip and np.asarray(getattr(ref, f)).dtype.kind in "iub"]
    if dtype == "float64":
        for name in dev.TSState._fields:
            if name in skip:
                continue
            a, b = np.asarray(getattr(new, name)), np.asarray(getattr(ref, name))
            if name in ints:
                np.testing.assert_array_equal(a, b, err_msg=name)
            else:
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-9, err_msg=name)
        return
    same = (np.asarray(new.fate) == np.asarray(ref.fate)) & (np.asarray(new.steps) == np.asarray(ref.steps))
    assert same.mean() >= 0.98, same.mean()
    np.testing.assert_allclose(np.asarray(new.x)[same], np.asarray(ref.x)[same], rtol=0, atol=1e-2)


@pytest.mark.pr_params("64-float64", "64-float32")   # no pool nightly: ~140 s each dtype on a CI runner
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("pool", [None, 64])
def test_field_reuse_changes_no_particle(monkeypatch, dtype, pool):
    """TSDEV_FIELD_REUSE: the start field read from the previous step's end evaluation gives the TS state of the
    evaluate-every-step run (to rounding: _agree_to_rounding), in a non-uniform field with a coverage edge, with and
    without a refilled pool (fresh lanes make their step evaluate every lane)."""
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.1)
    rng = np.random.default_rng(9)
    n = 256
    p = rng.normal(0, 15, (n, 3)) + np.array([0, 0, 80.0])
    x = np.tile([-100.0, 0, 0], (n, 1))
    runs = {}
    for reuse in (False, True):
        monkeypatch.setattr(dev, "FIELD_REUSE", reuse)
        with dev.precision_scope(dtype):
            chunk = dev.make_ts_chunk(Bumpy(), Tube(slab=5.0), settings, chunk=16)
            runs[reuse] = _host(dev.transport_ts(chunk, Tube(slab=5.0), x, p, np.zeros(n), np.full(n, 13),
                                                 jax.random.PRNGKey(0), min_bucket=64, pool=pool))
    ref, new = runs[False], runs[True]
    fates = np.asarray(ref.fate)
    assert np.any(fates == dev.FIELD_MISSING) and np.any(np.asarray(ref.mpath) > 0)
    assert np.all(np.asarray(new.bflag) > 0)
    _agree_to_rounding(new, ref, dtype)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_unrolled_threefry_changes_no_particle(dtype):
    """TSDEV_THREEFRY_UNROLL: the unrolled threefry lowering on XLA:CPU draws the same numbers as JAX's rolled one, so
    the TS run (slab: Urban Gamma/Poisson draws; non-uniform field with a coverage edge) is that of the rolled run, to
    XLA's rounding in the other fusion (_agree_to_rounding); the suite's own lowering is put back after."""
    if jax.default_backend() != "cpu":
        pytest.skip("the switch is for XLA:CPU")
    if not dev.unrolled_threefry(False):
        pytest.skip("this JAX has no threefry lowering rules")

    def lowered():
        return jax.jit(lambda k: jax.random.bits(k, (8,), jnp.uint32)).lower(jax.random.PRNGKey(0)).as_text()

    settings = dev.Settings(step_mm=7.0, material_step_mm=0.1)
    rng = np.random.default_rng(11)
    n = 128
    p = rng.normal(0, 15, (n, 3)) + np.array([0, 0, 80.0])
    x = np.tile([-100.0, 0, 0], (n, 1))
    runs = {}
    try:
        for unrolled in (False, True):
            assert dev.unrolled_threefry(unrolled)
            jax.clear_caches()
            assert ("stablehlo.while" in lowered()) != unrolled   # the switch took effect
            with dev.precision_scope(dtype):
                chunk = dev.make_ts_chunk(Bumpy(), Tube(slab=5.0), settings, chunk=16)
                runs[unrolled] = _host(dev.transport_ts(chunk, Tube(slab=5.0), x, p, np.zeros(n), np.full(n, 13),
                                                        jax.random.PRNGKey(0), min_bucket=64))
    finally:
        dev.unrolled_threefry(dev.THREEFRY_UNROLL)   # the suite's own setting (TSDEV_THREEFRY_UNROLL)
        jax.clear_caches()
    ref, new = runs[False], runs[True]
    assert np.any(np.asarray(ref.fate) == dev.FIELD_MISSING) and np.any(np.asarray(ref.mpath) > 0)
    _agree_to_rounding(new, ref, dtype)


@pytest.mark.slow   # four layouts: ~240 s each dtype on a runner (TSDEV_VACUUM_FIRST is opt-in)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_vacuum_first_changes_no_particle(monkeypatch, dtype):
    """TSDEV_VACUUM_FIRST: the step_mm step only on the lanes the vacuum trial rejects, through the bucket (0.5) and
    mostly the every-lane branch (0.02), gives the TS state of the every-lane run (to rounding: _agree_to_rounding;
    non-uniform field, slab, coverage edge)."""
    monkeypatch.setattr(dev, "GATHER_FLOOR", 8)
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.1)
    rng = np.random.default_rng(10)
    n = 256
    p = rng.normal(0, 15, (n, 3)) + np.array([0, 0, 80.0])
    x = np.tile([-100.0, 0, 0], (n, 1))
    runs = {}
    for frac, s in ((None, settings._replace(vacuum_step_mm=0.0)), (0.0, settings), (0.5, settings), (0.02, settings)):
        monkeypatch.setattr(dev, "VACUUM_FIRST", frac or 0.0)
        with dev.precision_scope(dtype):
            chunk = dev.make_ts_chunk(Bumpy(), Tube(slab=5.0), s, chunk=16)
            runs[frac] = _host(dev.transport_ts(chunk, Tube(slab=5.0), x, p, np.zeros(n), np.full(n, 13),
                                                jax.random.PRNGKey(0), min_bucket=64))
    ref = runs[0.0]
    # vacuum steps were taken (fewer steps than with the vacuum step off) and material steps too
    assert np.sum(np.asarray(ref.steps)) < np.sum(np.asarray(runs[None].steps)) and np.any(np.asarray(ref.mpath) > 0)
    for frac in (0.5, 0.02):
        _agree_to_rounding(runs[frac], ref, dtype)


def test_lane_layout_defaults_follow_the_backend(monkeypatch):
    """Unset knobs pick the lane layout per backend: on a CPU the gathered dE/dx bucket (0.5), 64-step chunks, a
    2048-lane pool and the DS gather; on a GPU every-lane dE/dx, 256-step chunks, every input in flight and no DS
    gather. A set knob wins on either backend, and load_chain passes the chosen chunk and pool to build_chain."""
    for name in ("DEDX_FRACTION", "TS_CHUNK"):
        monkeypatch.setattr(dev, name, None)
    monkeypatch.delenv("TSDEV_POOL", raising=False)
    monkeypatch.setattr(dev, "_DS_GATHER", "")
    want = {True: (0.5, 64, 2048, True), False: (0.0, 256, None, False)}
    for cpu, expect in want.items():
        monkeypatch.setattr(dev, "_on_cpu", lambda cpu=cpu: cpu)
        assert (dev.dedx_fraction(), dev.ts_chunk(), dev.default_pool(), dev.ds_gather()) == expect
    monkeypatch.setattr(dev, "DEDX_FRACTION", 0.25)
    monkeypatch.setattr(dev, "TS_CHUNK", 32)
    monkeypatch.setenv("TSDEV_POOL", "512")
    for cpu in (True, False):
        monkeypatch.setattr(dev, "_on_cpu", lambda cpu=cpu: cpu)
        assert (dev.dedx_fraction(), dev.ts_chunk(), dev.default_pool()) == (0.25, 32, 512)

    import types
    from beamfastsim import fieldmap, tsgeometry
    seen = []
    monkeypatch.setattr(dev, "build_chain", lambda *a, **k: seen.append(k))
    monkeypatch.setattr(dev, "cache_every_compile", lambda: None)
    monkeypatch.setattr(dev, "DeviceGeometry", lambda g: None)
    monkeypatch.setattr(dev, "DeviceField", types.SimpleNamespace(from_config=lambda *a: None))
    monkeypatch.setattr(dev.dsgeometry, "from_offline", lambda *a: None)
    monkeypatch.setattr(fieldmap, "load", lambda p: None)
    monkeypatch.setattr(fieldmap, "to_device", lambda m: None)
    monkeypatch.setattr(tsgeometry, "Geometry", lambda g: None)
    dev.load_chain(*["x"] * 7)
    dev.load_chain(*["x"] * 7, pool=100)
    assert [(k["ts_chunk"], k["pool"]) for k in seen] == [(32, 512), (32, 100)]


@pytest.mark.parametrize("x64", [True, False])
def test_ds_gather_changes_no_particle(monkeypatch, x64):
    """The DS stage on the gathered DS-entering lanes (TSDEV_DS_GATHER=1) gives every lane the DS state of the run over
    every lane (TSDEV_DS_GATHER=0): each lane is keyed by its input index before the gather; lanes that do not enter
    stay inert (fate 9, foil -1). Real layer, losses and scattering."""
    from beamfastsim import transport as dst
    from test_transport import _uniform_map
    from test_transport_resident import PRM, _exits_geom, _lanes
    prm = PRM._replace(msc=True)
    x, p3, t, q = _lanes(n=1024, seed=5)
    enter = np.random.default_rng(6).random(1024) < 0.1
    out = {}
    with jax.enable_x64(x64):
        fm = _uniform_map(1.0)
        chunk = dev.make_ds_chunk(fm, _exits_geom(), prm)
        for flag in ("0", "1"):
            monkeypatch.setattr(dev, "_DS_GATHER", flag)
            res = dev.transport_ds(chunk, prm, *(jnp.asarray(a) for a in (x, p3, t, q)), jnp.full(1024, 1e9),
                                   jnp.asarray(enter), jax.random.PRNGKey(3))
            out[flag] = {f: np.asarray(getattr(res, f)) for f in dst.State._fields}
    ref, gat = out["0"], out["1"]
    assert np.sum(ref["fate"] == 1) >= 4
    np.testing.assert_array_equal(ref["fate"][~enter], 9)
    np.testing.assert_array_equal(ref["foil"][~enter], -1)
    for f in dst.State._fields:
        np.testing.assert_array_equal(gat[f], ref[f], err_msg=f)


def test_solid_bucket_is_exact(geometry, monkeypatch):
    """Generic-solid interval lengths on a candidate bucket equal the every-lane result to rounding, through the
    bucket and through the every-lane branch."""
    g = dev.DeviceGeometry(geometry)
    if not g.solids:
        pytest.skip("fixture has no generic solid")
    rng = np.random.default_rng(4)
    lo = np.array([-500.0, -400.0, geometry.z_start - 100])
    hi = np.array([4500.0, 400.0, geometry.z_end + 100])
    a = jnp.asarray(rng.uniform(lo, hi, (4000, 3)))
    d = jnp.asarray(rng.normal(0, 30, (4000, 3)))
    monkeypatch.setattr(dev, "GATHER_FLOOR", 4)
    out = {}
    for frac in (0.0, 0.5, 0.001):
        monkeypatch.setattr(dev, "SOLID_FRACTION", frac)
        out[frac] = np.asarray(jax.jit(g.columns_d)(a, d))
    assert out[0.0].any()
    np.testing.assert_allclose(out[0.5], out[0.0], rtol=1e-12, atol=1e-9)    # summation order may differ
    np.testing.assert_allclose(out[0.001], out[0.0], rtol=1e-12, atol=1e-9)


@pytest.mark.slow   # statistical, 4000 pions
def test_pion_decay_fraction():
    out = _run(Tube(), 211, 100.0, n=4000)
    prob = 1 - np.exp(-100 * phys.MPI / (100 * phys.C_MM_NS * phys.TAU_PI_NS))
    n = np.asarray(out.decayed).sum()
    assert abs(n - 4000 * prob) < 5 * np.sqrt(4000 * prob * (1 - prob))
    np.testing.assert_array_equal(np.asarray(out.pdg)[np.asarray(out.decayed)], -13)
    assert not np.any(np.asarray(out.fate) == dev.LIVE)


def test_resident_driver_compacts_and_keeps_rows():
    calls = []

    @jax.jit
    def chunk(key, st):
        return st._replace(fate=jnp.where(st.steps >= 0, jnp.int8(dev.DS), st.fate), steps=st.steps + 1)

    def run(key, st):
        calls.append(st.x.shape[0])
        return chunk(key, st)

    st = dev.ts_initial(np.arange(30.0).reshape(10, 3), np.ones((10, 3)), np.zeros(10), np.full(10, 13), 0,
                        jax.random.PRNGKey(1))
    out, _ = dev.run_resident(run, st, lambda s: s.fate == dev.LIVE, lambda s, pad: s, jax.random.PRNGKey(2))
    np.testing.assert_array_equal(np.asarray(out.fate), dev.DS)
    np.testing.assert_array_equal(np.asarray(out.x), np.arange(30.0).reshape(10, 3))
    assert calls == [10]
    calls.clear()
    out, _ = dev.run_resident(run, st, lambda s: s.fate == dev.LIVE, lambda s, pad: s, jax.random.PRNGKey(2), pool=4)
    np.testing.assert_array_equal(np.asarray(out.fate), dev.DS)          # every input ran once, rows kept
    np.testing.assert_array_equal(np.asarray(out.x), np.arange(30.0).reshape(10, 3))
    np.testing.assert_array_equal(np.asarray(out.steps), 1)
    assert calls == [4, 4, 4]


_COMPILES = []


def _count_compile(event, duration, **kw):
    if event == "/jax/core/compile/backend_compile_duration":
        _COMPILES.append(duration)


jax.monitoring.register_event_duration_secs_listener(_count_compile)


@jax.jit
def _die_at_t(key, st):
    """Toy chunk: a lane finishes once its step count reaches its t (so the live tail follows the data)."""
    steps = jnp.where(st.fate == dev.LIVE, st.steps + 1, st.steps)
    return st._replace(steps=steps, fate=jnp.where((st.fate == dev.LIVE) & (steps >= st.t), jnp.int8(dev.DS), st.fate))


def _toy_state(lifetimes):
    n = len(lifetimes)
    return dev.ts_initial(np.zeros((n, 3)), np.ones((n, 3)), np.asarray(lifetimes, float), np.full(n, 13), 0,
                          jax.random.PRNGKey(1))


def test_warm_ladder_is_exact_and_new_tails_do_not_compile():
    rng = np.random.default_rng(3)
    a, b = _toy_state(rng.integers(1, 6, 96)), _toy_state(np.r_[rng.integers(1, 3, 95), 40])
    assert dev.ladder(16, 4) == [16, 8, 4] and dev.ladder(20, 4) == [20, 16, 8, 4] and dev.ladder(3, 4) == [3]
    kw = dict(min_bucket=4, pool=16)
    for st in (a, b):
        cold, _ = dev.run_resident(_die_at_t, st, dev._ts_live, dev._ts_kill, jax.random.PRNGKey(2), **kw)
        warm, _ = dev.run_resident(_die_at_t, st, dev._ts_live, dev._ts_kill, jax.random.PRNGKey(2), warm_ladder=True,
                                   **kw)
        for x, y in zip(cold, warm):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    c = _toy_state(np.r_[rng.integers(1, 4, 90), [7, 9, 13, 21, 33, 50]])      # a tail through other bucket sizes
    before = len(_COMPILES)
    dev.run_resident(_die_at_t, c, dev._ts_live, dev._ts_kill, jax.random.PRNGKey(5), warm_ladder=True, **kw)
    assert len(_COMPILES) == before


def test_tail_chunk_runs_only_on_small_buckets():
    """run_resident's tail chunk runs on the buckets of at most its lane count, the main chunk on the larger ones;
    results and rows as with one chunk function (both chunks compute the same here), with and without warming."""
    calls = []

    def tagged(tag):
        def run(key, st):
            calls.append((tag, st.x.shape[0]))
            return _die_at_t(key, st)
        return run

    main, tail = tagged("main"), tagged("tail")
    st = _toy_state(np.r_[np.full(60, 1), np.full(20, 3), [6, 9, 12, 20]])
    ref, _ = dev.run_resident(_die_at_t, st, dev._ts_live, dev._ts_kill, jax.random.PRNGKey(2), min_bucket=4, pool=32)
    for warm in (False, True):
        calls.clear()
        out, _ = dev.run_resident(main, st, dev._ts_live, dev._ts_kill, jax.random.PRNGKey(2), min_bucket=4, pool=32,
                                  tail=(8, tail), warm_ladder=warm)
        for x, y in zip(ref, out):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        assert all((tag == "tail") == (m <= 8) for tag, m in calls)
        assert {tag for tag, _ in calls} == {"main", "tail"}


@pytest.mark.slow
def test_tail_layout_step_equals_the_default_to_rounding(geometry, monkeypatch):
    """One TS step with the drain-tail layout (solids and DS-plane step on every lane) equals the default gathered
    layout to rounding, on lanes spread over the fixture geometry (float64)."""
    g = dev.DeviceGeometry(geometry)
    if not g.solids:
        pytest.skip("fixture has no generic solid")
    monkeypatch.setattr(dev, "GATHER_FLOOR", 4)
    rng = np.random.default_rng(6)
    n = 2048
    lo = np.array([-500.0, -400.0, geometry.z_start])
    hi = np.array([4500.0, 400.0, geometry.z_end])
    x = rng.uniform(lo, hi, (n, 3))
    p = rng.normal(0, 20, (n, 3)) + np.array([0, 0, 60.0])
    st = dev.ts_initial(x, p, np.zeros(n), np.where(rng.random(n) < 0.5, 13, -211), len(g.names), jax.random.PRNGKey(3))
    s = dev.Settings(step_mm=40.0)
    out = {}
    for name, lay in (("default", dev.Layout()), ("tail", dev.Layout(0.0, 1.0))):
        step = jax.jit(dev.make_ts_step(Zero(), g, s, lay))
        out[name] = step(jax.random.PRNGKey(4), st)
    a, b = out["default"], out["tail"]
    np.testing.assert_array_equal(np.asarray(a.fate), np.asarray(b.fate))
    for f in ("x", "p", "t", "path", "mpath", "hist"):
        np.testing.assert_allclose(np.asarray(getattr(b, f)), np.asarray(getattr(a, f)), rtol=1e-12, atol=1e-9)
    assert np.asarray(a.mpath).any()
    assert dev.tail_layout() == dev.Layout(0.0, None)


def test_cache_every_compile_only_with_a_cache_dir(monkeypatch, tmp_path):
    keep = (jax.config.jax_compilation_cache_dir, jax.config.jax_persistent_cache_min_compile_time_secs,
            jax.config.jax_persistent_cache_min_entry_size_bytes)
    try:
        jax.config.update("jax_compilation_cache_dir", None)
        assert dev.cache_every_compile() is False
        jax.config.update("jax_compilation_cache_dir", str(tmp_path))
        monkeypatch.setattr(dev, "CACHE_ALL", False)
        assert dev.cache_every_compile() is False
        monkeypatch.setattr(dev, "CACHE_ALL", True)
        assert dev.cache_every_compile() is True
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.0
        assert jax.config.jax_persistent_cache_min_entry_size_bytes == -1
    finally:
        jax.config.update("jax_compilation_cache_dir", keep[0])
        jax.config.update("jax_persistent_cache_min_compile_time_secs", keep[1])
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", keep[2])


def test_float64_shortening_defaults(monkeypatch):
    """Float64 defaults: margin 1e-3 and the float32 cascade buckets; the earlier behaviour stays reachable."""
    import os
    if "TSDEV_SHRINK_MARGIN_F64" not in os.environ:
        assert dev.SHRINK_MARGIN_F64 == 1e-3
    assert dev.SHRINK_LEVELS_F64 == dev.SHRINK_LEVELS_F32 == (0.3, 0.015625, 0.00390625)
    monkeypatch.setattr(dev, "SHRINK_LEVELS", None)
    assert dev.shrink_levels() == dev.SHRINK_LEVELS_F64
    monkeypatch.setattr(dev, "SHRINK_LEVELS", (0.3, 0.25, 0.00390625))
    assert dev.shrink_levels() == (0.3, 0.25, 0.00390625)


def _host(state):
    return state._replace(**{k: np.asarray(v) for k, v in state._asdict().items()})


@pytest.mark.parametrize("p", [20.0, 100.0])
def test_float32_scope_matches_the_former_process_switch(p):
    """A float32 TS run in precision_scope gives exactly the arrays the former process-wide x64-off switch
    (set_dtype("float32")) gave, in the same dtypes, and leaves the process flag on (the hepsimkernels precision
    contract) for every other stage of the process. p = 20 MeV/c ranges out in the slab; 100 MeV/c crosses it
    (loss sampling and scattering kicks)."""
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.1)
    assert jax.config.jax_enable_x64
    with dev.precision_scope("float32"):
        assert not jax.config.jax_enable_x64
        scoped = _host(_run(Tube(slab=20.0), 13, p, n=64, settings=settings))
    keep = jax.config.jax_enable_x64
    assert keep
    jax.config.update("jax_enable_x64", False)     # the former set_dtype("float32")
    try:
        former = _host(_run(Tube(slab=20.0), 13, p, n=64, settings=settings))
    finally:
        jax.config.update("jax_enable_x64", keep)
    assert scoped.x.dtype == np.float32 and scoped.pdg.dtype == np.int32
    for name in dev.TSState._fields:
        a, b = getattr(scoped, name), getattr(former, name)
        assert a.dtype == b.dtype, name
        np.testing.assert_array_equal(a, b, err_msg=name)


def test_float64_scope_is_the_default_run():
    """precision_scope("float64") changes nothing: x64 is already on for the process."""
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.1)
    plain = _host(_run(Tube(slab=20.0), 13, 100.0, n=64, settings=settings))
    with dev.precision_scope("float64"):
        scoped = _host(_run(Tube(slab=20.0), 13, 100.0, n=64, settings=settings))
    assert plain.x.dtype == np.float64
    for name in dev.TSState._fields:
        np.testing.assert_array_equal(getattr(scoped, name), getattr(plain, name), err_msg=name)


def test_precision_scope_and_chain_dtype():
    """Only float32 and float64 chains; a chain runs in float64 unless built otherwise; the scope is undone."""
    with pytest.raises(ValueError):
        dev.precision_scope("bfloat16")
    with pytest.raises(ValueError):
        dev.build_chain(None, None, None, None, dtype="float16")
    assert dev.Chain(None, None, None, None).dtype == "float64"
    assert not hasattr(dev, "set_dtype")
    assert jax.config.jax_enable_x64


@pytest.mark.parametrize("dtype,fdt,idt", [("float32", np.float32, np.int32), ("float64", np.float64, np.int64)])
def test_chain_entry_points_run_in_the_chain_scope(monkeypatch, dtype, fdt, idt):
    """run_chain, run_ds_only and bench_prepare enter precision_scope(chain.dtype): both stages see the chain's x64
    setting and float dtype, and bench inputs land on the device in the chain's dtypes; the flag is back on after."""
    seen = []

    def fake_ts(chunk, geom, x, p, t, pdg, key, pool=None, tail=None):
        seen.append(("ts", jax.config.jax_enable_x64, dev._fdt()))
        n, f = len(pdg), dev._fdt()
        vec, sca, idx = jnp.zeros((n, 3), f), jnp.zeros(n, f), jnp.zeros(n, jnp.int32)
        return dev.TSState(x=vec, p=vec, t=sca, pdg=jnp.asarray(pdg), fate=jnp.full(n, dev.DS), path=sca,
                           remaining=sca, decayed=idx, steps=idx, hist=jnp.zeros((n, 0), f), mpath=jnp.zeros((n, 0), f),
                           waits=idx, key=jnp.zeros((n, 2), jnp.uint32))

    def fake_ds(chunk, prm, x, p3, t, q, tau_max, enter, key, min_bucket=256):
        seen.append(("ds", jax.config.jax_enable_x64, dev._fdt(), jnp.asarray(tau_max).dtype))
        return "ds"

    monkeypatch.setattr(dev, "transport_ts", fake_ts)
    monkeypatch.setattr(dev, "transport_ds", fake_ds)
    chain = dev.Chain(None, None, None, None, dtype=dtype)
    x64 = dtype == "float64"
    x, p, t, pdg = np.zeros((4, 3)), np.ones((4, 3)), np.zeros(4), np.full(4, 13)
    dev.run_chain(chain, x, p, t, pdg)
    dev.run_ds_only(chain, x, p, t, pdg, np.ones(4, bool))
    assert seen == [("ts", x64, fdt), ("ds", x64, fdt, fdt), ("ds", x64, fdt, fdt)]
    assert jax.config.jax_enable_x64
    ref = {"x": np.arange(12.0).reshape(4, 3), "p": np.ones((4, 3)), "t": np.arange(4.0), "pdg": np.arange(4)}
    monkeypatch.setattr(dev, "_bench_resident", lambda: (ref, chain))
    _, data = dev.bench_prepare(6)
    assert [a.dtype for a in data] == [fdt, fdt, fdt, idt]


def test_load_references_and_stream_split(tmp_path, monkeypatch):
    paths = []
    for i, n in enumerate((3, 5)):
        path = tmp_path / f"ref{i}.npz"
        np.savez(path, x=np.full((n, 3), float(i)), p=np.ones((n, 3)), t=np.arange(n, dtype=float),
                 pdg=np.full(n, 13), id=np.arange(n), shard=np.full(n, i), event_id=np.zeros((7, 3)))
        paths.append(path)
    ref = dev.load_references(paths)
    np.testing.assert_array_equal(ref["batch"], [0, 0, 0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(ref["t"], [0, 1, 2, 0, 1, 2, 3, 4])
    assert "event_id" not in ref                      # exposure tables are not per input row

    def fake(chain, x, p, t, pdg, seed):
        st = dev.TSState(*(jnp.asarray(t) for _ in dev.TSState._fields))
        return st, st

    monkeypatch.setattr(dev, "run_chain", fake)
    batches = [{k: ref[k][ref["batch"] == b] for k in ("x", "p", "t", "pdg")} for b in (0, 1)]
    out = dev.stream_chain(None, batches)
    np.testing.assert_array_equal(np.asarray(out[0][0].t), [0, 1, 2])
    np.testing.assert_array_equal(np.asarray(out[1][1].t), [0, 1, 2, 3, 4])
