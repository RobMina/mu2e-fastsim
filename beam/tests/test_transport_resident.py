"""The resident DS driver (transport.transport_resident): the exact step cap with a last partial chunk, the same
per-lane results and lane-step count as the host loop (transport_all) where the physics is deterministic, and the
float32 run under jax.enable_x64(False)."""
import dataclasses
import gc
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from beamfastsim import geometry, transport  # noqa: E402
from test_boundaries import _state  # noqa: E402
from test_transport import _geom, _uniform_map  # noqa: E402


@pytest.fixture(autouse=True)
def _release_jax_caches_per_test_with_runslow(request):
    """With --runslow: after each test, drop the compiled programs and their buffers (jax.clear_caches()).
    The suite's conftest releases them per module only. In the --runslow tier this module shares its shard and
    workers with test_tsdevice.py, whose chains kept to the module's end filled a two-worker runner's 16 GB (one
    worker at ~12 GB, the runner shut down); this module's resident chains add to that worker. Later tests recompile
    what they need, from the persistent compilation cache where it holds them. The per-change tier (no --runslow)
    keeps the per-module release."""
    yield
    if request.config.getoption("--runslow", default=False):
        jax.clear_caches()
        gc.collect()


@pytest.mark.parametrize("cap,chunk", [(7, 4), (3, 8), (8, 4), (13, 5)])
def test_resident_respects_exact_step_cap(cap, chunk):
    prm = transport.Params(ds=2.0, max_steps=cap, msc=False, decay=False)
    result, lane_steps = transport.transport_resident(
        _uniform_map(0.0), _geom(nfoil=1, z0=1e6), prm, jax.random.PRNGKey(1), _state(prm, z=5000.0),
        chunk=chunk, min_bucket=1)
    assert lane_steps == cap
    assert int(result.fate[0]) == 9
    assert float(result.x[0, 2]) == 5000.0 + 2.0 * cap


@pytest.mark.parametrize("chunk", [0, -1, 1.5])
def test_invalid_chunk_rejected(chunk):
    prm = transport.Params(msc=False, decay=False)
    with pytest.raises(ValueError, match="chunk"):
        transport.transport_resident(_uniform_map(), _geom(nfoil=1), prm, jax.random.PRNGKey(1), _state(prm),
                                     chunk=chunk)


def _exits_geom():
    """Three foils (r <= 75 mm) at z 4200-4240, and exits within reach: downstream past z 4400 (ipa_z1), the wall
    at r 150 mm (Params.r_wall), upstream below z 3990 (Params.z_up)."""
    nfoil = 3
    return geometry.BeamGeometry(-3904.0, 4200.0 + np.arange(nfoil) * 20.0, np.zeros(nfoil), np.full(nfoil, 75.0),
                                 np.full(nfoil, 0.5), 1e9, 1.0, 0.0, 0.0, 300.0, 0.5, 2e9, 4400.0, 1e9, 3e9, 3e9 + 1)


def _lanes(n=256, seed=3):
    rng = np.random.default_rng(seed)
    x = np.stack([-3904.0 + rng.normal(0, 60, n), rng.normal(0, 60, n), np.full(n, 4000.0)], 1)
    pz = rng.uniform(2, 40, n) * np.where(rng.random(n) < 0.15, -1.0, 1.0)
    p3 = np.stack([rng.normal(0, 25, n), rng.normal(0, 25, n), pz], 1)
    return x, p3, np.zeros(n), -np.ones(n)


def _stop_at_layer(key, mat, x0, p, u, length, active, prm):
    return p * ~active, u, active


PRM = transport.Params(ds=2.0, max_steps=610, msc=False, decay=False, z_up=3990.0, r_wall=150.0)


def test_resident_matches_host_loop(monkeypatch):
    """With deterministic physics (a foil hit stops the muon; no scattering or decay) both drivers give every lane
    the same fate (stops, downstream, upstream and wall exits, the step cap), foil, end point and time, and count
    the same lane-steps (610 = 12 chunks of 50 and a last chunk of 10)."""
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    fm, g = _uniform_map(1.0), _exits_geom()
    st = transport.initial_state(jax.random.PRNGKey(0), *_lanes(), PRM)
    host, host_steps = transport.transport_all(fm, g, PRM, jax.random.PRNGKey(1), st, chunk=50, min_bucket=8)
    res, lane_steps = transport.transport_resident(fm, g, PRM, jax.random.PRNGKey(1), st, chunk=50, min_bucket=8)
    fate = np.asarray(res.fate)
    assert {1, 6, 7, 8} <= set(fate.tolist())
    np.testing.assert_array_equal(fate, np.asarray(host.fate))
    np.testing.assert_array_equal(np.asarray(res.foil), np.asarray(host.foil))
    np.testing.assert_allclose(np.asarray(res.x), np.asarray(host.x), rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(res.t), np.asarray(host.t), rtol=1e-12)
    assert lane_steps == host_steps


def test_resident_matches_host_loop_with_scattering():
    """With the real layer (losses and scattering; decay off) both drivers give every particle the same fate, foil,
    step count, end point, momentum and time: the draws follow each particle's key and step count, not the chunking
    or the compaction."""
    prm = PRM._replace(msc=True)
    fm, g = _uniform_map(1.0), _exits_geom()
    st = transport.initial_state(jax.random.PRNGKey(0), *_lanes(), prm)
    host, host_steps = transport.transport_all(fm, g, prm, jax.random.PRNGKey(1), st, chunk=50, min_bucket=8)
    res, lane_steps = transport.transport_resident(fm, g, prm, jax.random.PRNGKey(7), st, chunk=64, min_bucket=8)
    assert np.mean(np.asarray(host.nfoil) > 0) > 0.1
    for f in ("fate", "foil", "nstep"):
        np.testing.assert_array_equal(np.asarray(getattr(res, f)), np.asarray(getattr(host, f)), err_msg=f)
    for f in ("x", "p", "t"):
        np.testing.assert_allclose(np.asarray(getattr(res, f)), np.asarray(getattr(host, f)), rtol=0, atol=1e-9,
                                   err_msg=f)


def test_resident_float32(monkeypatch):
    """Under jax.enable_x64(False) the state, the map and the arithmetic are float32; the deterministic fates and
    foils agree with float64 on nearly every lane; the process flag is back on afterwards."""
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    g = _exits_geom()
    lanes_in = _lanes()
    ref, _ = transport.transport_resident(_uniform_map(1.0), g, PRM, jax.random.PRNGKey(1),
                                          transport.initial_state(jax.random.PRNGKey(0), *lanes_in, PRM), chunk=50)
    with jax.enable_x64(False):
        fm = _uniform_map(1.0)
        assert fm.B.dtype == np.float32 and fm.lo.dtype == np.float32
        st = transport.initial_state(jax.random.PRNGKey(0), *lanes_in, PRM)
        for name in ("x", "u", "p", "t", "tau", "tau_max", "q"):
            assert getattr(st, name).dtype == np.float32, name
        res, _ = transport.transport_resident(fm, g, PRM, jax.random.PRNGKey(1), st, chunk=50)
        assert res.x.dtype == np.float32 and res.t.dtype == np.float32
    assert jax.config.jax_enable_x64
    same = np.asarray(res.fate) == np.asarray(ref.fate)
    assert same.mean() >= 0.97
    stop = same & (np.asarray(ref.fate) == 1)
    np.testing.assert_array_equal(np.asarray(res.foil)[stop], np.asarray(ref.foil)[stop])


@pytest.mark.parametrize("x64", [True, False])
def test_pool_refill_keeps_per_particle_results(x64):
    """A lane pool smaller than the inputs (refilled from the next inputs after each chunk) gives every particle the
    fate, foil, step count, end point, momentum and time of the run with every input in flight (real layer, losses
    and scattering): the draws follow each particle's key and step count, not its lane. It runs fewer lane-steps."""
    prm = PRM._replace(msc=True, max_steps=20000)
    g = _exits_geom()
    lanes_in = _lanes(n=512)
    with jax.enable_x64(x64):
        fm = _uniform_map(1.0)
        st = transport.initial_state(jax.random.PRNGKey(0), *lanes_in, prm)
        ref, ref_steps = transport.transport_resident(fm, g, prm, jax.random.PRNGKey(1), st, chunk=50, min_bucket=8)
        res, lane_steps = transport.transport_resident(fm, g, prm, jax.random.PRNGKey(1), st, chunk=50,
                                                       min_bucket=8, pool=64)
    rfate = np.asarray(ref.fate)
    assert np.sum(rfate == 1) >= 4 and len(set(rfate.tolist())) >= 3
    assert lane_steps < ref_steps
    for f in ("fate", "foil", "nfoil", "nstep"):
        np.testing.assert_array_equal(np.asarray(getattr(res, f)), np.asarray(getattr(ref, f)), err_msg=f)
    tol = 1e-9 if x64 else 1e-3
    for f in ("x", "p", "t"):
        np.testing.assert_allclose(np.asarray(getattr(res, f)), np.asarray(getattr(ref, f)), rtol=0, atol=tol,
                                   err_msg=f)


@pytest.mark.parametrize("pool", [0, -2, 1.5, True])
def test_invalid_pool_rejected(pool):
    prm = transport.Params(msc=False, decay=False)
    with pytest.raises(ValueError, match="pool"):
        transport.transport_resident(_uniform_map(), _geom(nfoil=1), prm, jax.random.PRNGKey(1), _state(prm),
                                     pool=pool)


def test_layer_bucket_size():
    """The gathered layer bucket: layer_fraction of the lanes, at least layer_floor, every lane when that is all of
    them or layer_fraction is 0."""
    prm = transport.Params()
    assert transport.layer_bucket(1 << 20, prm) == 1 << 17
    assert transport.layer_bucket(1024, prm) == 256
    assert transport.layer_bucket(200, prm) == 200
    assert transport.layer_bucket(1 << 20, prm._replace(layer_fraction=0.0)) == 1 << 20
    assert transport.layer_bucket(256, prm._replace(layer_fraction=1 / 64, layer_floor=1)) == 4


@pytest.mark.parametrize("x64", [True, False])
def test_layer_bucket_waits_keep_per_lane_results(monkeypatch, x64):
    """With deterministic physics, a 1-lane layer bucket (crossing lanes beyond it wait and repeat their step) gives
    every finished lane the same fate, foil, end point and time as the layer on every lane, in both dtypes. The waits
    happen: lanes start just before the foils, and after a few iterations some lane is behind in its own step count."""
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    g = _exits_geom()
    prm = PRM._replace(max_steps=20000)
    p_ref, p_b = prm._replace(layer_fraction=0.0), prm._replace(layer_fraction=1 / 1024, layer_floor=1)
    lanes_in = _lanes()
    lanes_in[0][:, 2] = 4195.0                      # 5 mm before the first foil: many lanes cross in the same step
    with jax.enable_x64(x64):
        fm = _uniform_map(1.0)
        st = transport.initial_state(jax.random.PRNGKey(0), *lanes_in, prm)
        ref, n_ref = transport.make_stepper(fm, g, p_ref)(jax.random.PRNGKey(1), st)
        res, n_b = transport.make_stepper(fm, g, p_b)(jax.random.PRNGKey(1), st)
        assert transport.layer_bucket(len(lanes_in[0]), p_b) == 1
        behind = 0
        for k in (2, 4, 8):
            r_k, _ = transport.make_stepper(fm, g, p_ref, chunk=k)(jax.random.PRNGKey(1), st)
            b_k, _ = transport.make_stepper(fm, g, p_b, chunk=k)(jax.random.PRNGKey(1), st)
            behind = max(behind, int(np.sum(np.asarray(b_k.nstep) < np.asarray(r_k.nstep))))
    assert behind > 0
    fate, rfate = np.asarray(res.fate), np.asarray(ref.fate)
    done = np.isin(rfate, (1, 6, 7, 8))
    assert done.mean() >= 0.9 and np.sum(rfate == 1) >= 8
    np.testing.assert_array_equal(fate[done], rfate[done])
    np.testing.assert_array_equal(np.asarray(res.foil)[done], np.asarray(ref.foil)[done])
    np.testing.assert_array_equal(np.asarray(res.x)[done], np.asarray(ref.x)[done])
    np.testing.assert_array_equal(np.asarray(res.t)[done], np.asarray(ref.t)[done])
    assert int(n_b) >= int(n_ref)


def test_lane_keys_follow_the_particle():
    """A particle's key depends on its id, not on its position among the lanes."""
    k = jax.random.PRNGKey(5)
    a = np.asarray(transport.lane_keys(k, np.array([3, 1, 7])))
    b = np.asarray(transport.lane_keys(k, np.array([7, 3, 1])))
    np.testing.assert_array_equal(a, b[[1, 2, 0]])
    assert len({tuple(r) for r in a}) == 3


@pytest.mark.parametrize("x64", [True, False])
def test_layer_bucket_leaves_every_particle_unchanged(x64):
    """With the real layer (losses and scattering; decay off), a 4-lane bucket gives every particle the same fate,
    foil, end point, momentum and time as the layer on every lane: each particle draws from its own key and step
    count, so neither the bucket nor the waits change its random numbers."""
    g = _exits_geom()
    prm = transport.Params(ds=2.0, max_steps=20000, msc=True, decay=False, z_up=3990.0, r_wall=150.0)
    lanes_in = _lanes()
    with jax.enable_x64(x64):
        fm = _uniform_map(1.0)
        st = transport.initial_state(jax.random.PRNGKey(0), *lanes_in, prm)
        ref, _ = transport.make_stepper(fm, g, prm._replace(layer_fraction=0.0))(jax.random.PRNGKey(1), st)
        res, _ = transport.make_stepper(fm, g, prm._replace(layer_fraction=1 / 64, layer_floor=1))(
            jax.random.PRNGKey(9), st)
    rfate = np.asarray(ref.fate)
    assert np.sum(rfate == 1) >= 4 and np.mean(np.asarray(ref.nfoil) > 0) > 0.1
    np.testing.assert_array_equal(np.asarray(res.fate), rfate)
    np.testing.assert_array_equal(np.asarray(res.foil), np.asarray(ref.foil))
    np.testing.assert_array_equal(np.asarray(res.nstep), np.asarray(ref.nstep))
    tol = 1e-9 if x64 else 1e-3
    for f in ("x", "p", "t"):
        np.testing.assert_allclose(np.asarray(getattr(res, f)), np.asarray(getattr(ref, f)), rtol=0, atol=tol,
                                   err_msg=f)


def test_layer_bucket_range_out():
    """The real layer through a one-lane bucket: every muon still ranges out in the thick foil."""
    from test_transport import _geom as geom_
    prm = transport.Params(ds=1.0, max_steps=5000, msc=False, decay=False, z_up=-1e9, r_wall=1e9, n_slices=8,
                           layer_fraction=1 / 64, layer_floor=1)
    x = np.array([[-3904.0, 0.0, 5900.0]] * 64)
    p3 = np.array([[0.0, 0.0, 40.0]] * 64)
    st = transport.initial_state(jax.random.PRNGKey(0), x, p3, np.zeros(64), -np.ones(64), prm)
    res, _ = transport.make_stepper(_uniform_map(0.0), geom_(nfoil=1, ht=50.0), prm)(jax.random.PRNGKey(2), st)
    assert np.all(np.asarray(res.fate) == 1)
    assert np.all(np.asarray(res.foil) == 0)


def test_point_copies_tiles_the_table(tmp_path, monkeypatch):
    """beamfastsim point --copies K runs K independent draws of every table muon: K x the muons, the charges tiled
    for the mu- stop fraction and the stops file."""
    from beamfastsim import __main__ as cli, fieldmap, g4ref
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    x, p3, t, q = _lanes(n=8)
    q = np.array([-1.0, 1.0] * 4)
    table = dict(evt=np.arange(8), x=x[:, 0], y=x[:, 1], z=x[:, 2], px=p3[:, 0], py=p3[:, 1], pz=p3[:, 2], time=t, q=q)
    monkeypatch.setattr(g4ref, "load", lambda path: table)
    monkeypatch.setattr(fieldmap, "load", lambda path: _uniform_map(1.0))
    monkeypatch.setattr(fieldmap, "to_device", lambda fm: fm)
    monkeypatch.setattr(cli, "_geom", lambda *args, **kw: _exits_geom())
    out = tmp_path / "pt"
    cli.main(["point", "--g4", "t.npz", "--out", str(out), "--copies", "3", "--z-up", "3990",
              "--stops-out", str(tmp_path / "stops.npz")])
    import json
    m = json.loads((out / "metrics.json").read_text())
    assert m["muons"] == 24.0
    meta = json.loads((out / "point_meta.json").read_text())
    assert meta["copies"] == 3
    stops = np.load(tmp_path / "stops.npz")
    assert int(stops["muons"]) == 24 and len(stops["q"]) == m["stops"]
    assert m["stop_frac_mu_minus"] == pytest.approx(np.sum(stops["q"] < 0) / 12)
    with pytest.raises(SystemExit):
        cli.main(["point", "--g4", "t.npz", "--out", str(out), "--copies", "0"])


@pytest.mark.parametrize("x64", [True, False])
def test_initial_state_slices_keep_each_particle(x64):
    """initial_state with particle ids: a slice of the inputs gets the decay proper time and the key of its rows in
    the whole (the draws follow the particle's id, not the size or offset of its batch)."""
    prm = transport.Params()
    x, p3, t, q = _lanes(n=24)
    k = jax.random.PRNGKey(7)
    with jax.enable_x64(x64):
        whole = transport.initial_state(k, x, p3, t, q, prm)
        parts = [transport.initial_state(k, x[a:b], p3[a:b], t[a:b], q[a:b], prm, pid=np.arange(a, b))
                 for a, b in ((0, 5), (5, 17), (17, 24))]
    for name in ("tau_max", "key"):
        np.testing.assert_array_equal(np.concatenate([np.asarray(getattr(s, name)) for s in parts]),
                                      np.asarray(getattr(whole, name)), err_msg=name)
    assert len(np.unique(np.asarray(whole.tau_max))) == 24


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_run_batch_changes_no_muon(tmp_path, monkeypatch, dtype):
    """beamfastsim run --batch is a layout setting: the muons' draws (lane keys, decay proper time) are keyed by their
    index in the whole input, so every output array is the same for any batch size (real layer physics, copies)."""
    from beamfastsim import __main__ as cli, fieldmap, g4ref
    x, p3, t, q = _lanes(n=8)
    table = dict(evt=np.arange(8), x=x[:, 0], y=x[:, 1], z=x[:, 2], px=p3[:, 0], py=p3[:, 1], pz=p3[:, 2], time=t, q=q)
    monkeypatch.setattr(g4ref, "load", lambda path: table)
    monkeypatch.setattr(fieldmap, "load", lambda path: _uniform_map(1.0))
    monkeypatch.setattr(fieldmap, "to_device", lambda fm: fm)
    monkeypatch.setattr(cli, "_geom", lambda *args, **kw: _exits_geom())
    runs = {}
    for batch in (24, 5, 16):
        out = tmp_path / f"b{batch}.npz"
        cli.main(["run", "--g4", "t.npz", "--out", str(out), "--copies", "3", "--z-up", "3990", "--batch", str(batch),
                  "--dtype", dtype])
        runs[batch] = np.load(out)
    ref = runs[24]
    assert np.any(ref["nfoil"] > 0)
    for batch in (5, 16):
        for name in ("x", "p", "t", "fate", "foil", "nfoil"):
            np.testing.assert_array_equal(runs[batch][name], ref[name], err_msg=f"{batch} {name}")


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_run_batch_changes_no_muon_through_the_layer_bucket(tmp_path, monkeypatch, dtype):
    """As above with the gathered layer bucket on at these lane counts (floor 1 instead of 256, so crossing lanes
    beyond the bucket wait, as at production batch sizes): the waits keep each muon's step count and so its draws.
    The bucket's array shapes differ per batch size, and XLA may round the same per-lane arithmetic differently at
    another shape, so float64 keeps every integer array and agrees to rounding in the floats; float32, where one
    rounding difference can move a foil crossing, keeps the fate and foil of all but one lane."""
    from beamfastsim import __main__ as cli, fieldmap, g4ref
    x, p3, t, q = _lanes(n=8)
    table = dict(evt=np.arange(8), x=x[:, 0], y=x[:, 1], z=x[:, 2], px=p3[:, 0], py=p3[:, 1], pz=p3[:, 2], time=t, q=q)
    monkeypatch.setattr(g4ref, "load", lambda path: table)
    monkeypatch.setattr(fieldmap, "load", lambda path: _uniform_map(1.0))
    monkeypatch.setattr(fieldmap, "to_device", lambda fm: fm)
    monkeypatch.setattr(cli, "_geom", lambda *args, **kw: _exits_geom())
    monkeypatch.setattr(transport, "layer_bucket",
                        lambda n, prm: min(n, max(1, int(np.ceil(n * prm.layer_fraction)))))
    monkeypatch.setattr(transport, "_CACHE", {})      # no stepper compiled with the 256-lane floor
    runs = {}
    for batch in (24, 5, 16):
        out = tmp_path / f"b{batch}.npz"
        cli.main(["run", "--g4", "t.npz", "--out", str(out), "--copies", "3", "--z-up", "3990", "--batch", str(batch),
                  "--dtype", dtype])
        runs[batch] = np.load(out)
    ref = runs[24]
    assert np.any(ref["nfoil"] > 0)
    for batch in (5, 16):
        got = runs[batch]
        same = (got["fate"] == ref["fate"]) & (got["foil"] == ref["foil"]) & (got["nfoil"] == ref["nfoil"])
        if dtype == "float64":
            assert same.all(), batch
            for name in ("x", "p", "t"):
                np.testing.assert_allclose(got[name], ref[name], rtol=1e-12, atol=1e-9, err_msg=f"{batch} {name}")
        else:
            assert (~same).sum() <= 1, batch
            for name in ("x", "p", "t"):
                np.testing.assert_allclose(got[name][same], ref[name][same], rtol=1e-4, atol=1e-2,
                                           err_msg=f"{batch} {name}")


def test_point_ds_step_default_is_the_platform_level(tmp_path, monkeypatch):
    """beamfastsim point without --ds takes transport.b3_ds_step() (approximation ds_step, level platform: 10 mm on a
    CPU device), and without --ds-long transport.b3_ds_long() (approximation ds_long_step, level platform: 20 mm on a
    CPU device); the options override them; both are recorded in point_meta.json."""
    import json
    from beamfastsim import __main__ as cli, fieldmap, g4ref
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    x, p3, t, q = _lanes(n=8)
    table = dict(evt=np.arange(8), x=x[:, 0], y=x[:, 1], z=x[:, 2], px=p3[:, 0], py=p3[:, 1], pz=p3[:, 2], time=t, q=q)
    monkeypatch.setattr(g4ref, "load", lambda path: table)
    monkeypatch.setattr(fieldmap, "load", lambda path: _uniform_map(1.0))
    monkeypatch.setattr(fieldmap, "to_device", lambda fm: fm)
    monkeypatch.setattr(cli, "_geom", lambda *args, **kw: _exits_geom())
    for extra, want in (([], transport.b3_ds_step()), (["--ds", "5"], 5.0), (["--ds", "10"], 10.0)):
        out = tmp_path / f"pt{len(extra)}{want}"
        cli.main(["point", "--g4", "t.npz", "--out", str(out), "--z-up", "3990"] + extra)
        assert json.loads((out / "point_meta.json").read_text())["params"]["ds"] == want
    assert transport.b3_ds_step() == (10.0 if jax.devices()[0].platform == "cpu" else 5.0)
    # a target with a foil gap below 10 mm keeps 5 mm on a CPU (one foil plane per step); 20 mm gaps take 10 mm
    tight = dataclasses.replace(_exits_geom(), foil_z=4200.0 + np.arange(3) * 8.0)
    assert transport.b3_ds_step("cpu", tight) == 5.0 and transport.b3_ds_step("cpu", _exits_geom()) == 10.0
    assert transport.b3_ds_step("gpu", _exits_geom()) == 5.0
    for extra, want in (([], transport.b3_ds_long()), (["--ds-long", "0"], 0.0), (["--ds-long", "20"], 20.0)):
        out = tmp_path / f"long{len(extra)}{want}"
        cli.main(["point", "--g4", "t.npz", "--out", str(out), "--z-up", "3990"] + extra)
        assert json.loads((out / "point_meta.json").read_text())["params"]["ds_long"] == want
    assert transport.b3_ds_long() == (20.0 if jax.devices()[0].platform == "cpu" else 0.0)
    assert (transport.b3_ds_long("cpu"), transport.b3_ds_long("gpu")) == (20.0, 0.0)


@pytest.mark.parametrize("z,expect", [(4000.0, 20.0), (4985.0, 2.0), (5030.0, 20.0), (5015.0, 2.0)])
def test_long_step_only_far_from_the_foils(z, expect):
    """ds_long_step: a lane steps ds_long only when no foil plane lies within one long step of its start (zero field,
    straight flight along z; the foil at z 5000)."""
    prm = transport.Params(ds=2.0, max_steps=10, msc=False, decay=False, z_up=-1e9, ds_long=20.0)
    res, _ = transport.make_stepper(_uniform_map(0.0), _geom(nfoil=1, z0=5000.0), prm, chunk=1)(
        jax.random.PRNGKey(1), _state(prm, z=z))
    assert float(res.x[0, 2]) == pytest.approx(z + expect, abs=1e-9)
    assert float(res.t[0]) == pytest.approx(expect * np.hypot(40.0, transport.eloss.MMU) / (40.0 * transport.C_MM_NS),
                                            rel=1e-6)


def test_long_step_capped_by_the_decay_and_off_by_default():
    """The long step ends at the flight left before the sampled decay (7 mm here), and ds_long 0 (the default)
    keeps the ds step."""
    assert transport.Params().ds_long == 0.0
    prm = transport.Params(ds=2.0, max_steps=10, msc=False, decay=True, z_up=-1e9, ds_long=20.0)
    st = _state(prm, z=4000.0)
    mmu = transport.eloss.MMU
    st = st._replace(tau=jnp.zeros_like(st.tau), tau_max=jnp.full_like(st.tau_max, 7.0 * mmu / (40.0 * transport.C_MM_NS)))
    res, _ = transport.make_stepper(_uniform_map(0.0), _geom(nfoil=1, z0=6000.0), prm, chunk=1)(jax.random.PRNGKey(1), st)
    assert float(res.x[0, 2]) == pytest.approx(4007.0, abs=1e-6)
    off, _ = transport.make_stepper(_uniform_map(0.0), _geom(nfoil=1, z0=6000.0), prm._replace(ds_long=0.0), chunk=1)(
        jax.random.PRNGKey(1), _state(prm, z=4000.0))
    assert float(off.x[0, 2]) == pytest.approx(4002.0, abs=1e-9)


@pytest.mark.parametrize("x64", [True, False])
def test_long_step_keeps_fates_and_foils(monkeypatch, x64):
    """With deterministic physics (a foil hit stops the muon; no scattering or decay) in a 1 T field, the long vacuum
    step gives the lanes the fates (stops, downstream, upstream and wall exits) and foils of the ds step, and fewer
    steps. The stop points move by the RK4 truncation of the longer chords (at most ~0.15 rad of turn per 20 mm step
    here; ~0.2 mm seen after the transport), bounded at 0.5 mm in both precisions."""
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    g = _exits_geom()
    prm = PRM._replace(max_steps=20000)
    lanes_in = _lanes(n=512)
    with jax.enable_x64(x64):
        fm = _uniform_map(1.0)
        st = transport.initial_state(jax.random.PRNGKey(0), *lanes_in, prm)
        ref, _ = transport.transport_resident(fm, g, prm, jax.random.PRNGKey(1), st, chunk=50, min_bucket=8)
        res, _ = transport.transport_resident(fm, g, prm._replace(ds_long=20.0), jax.random.PRNGKey(1), st, chunk=50,
                                              min_bucket=8)
    rfate, fate = np.asarray(ref.fate), np.asarray(res.fate)
    assert {1, 6, 7, 8} <= set(rfate.tolist())
    assert np.sum(np.asarray(res.nstep)) < 0.8 * np.sum(np.asarray(ref.nstep))
    same = fate == rfate
    assert same.mean() >= (0.995 if x64 else 0.98)
    stop = same & (rfate == 1)
    np.testing.assert_array_equal(np.asarray(res.foil)[stop], np.asarray(ref.foil)[stop])
    np.testing.assert_allclose(np.asarray(res.x)[stop], np.asarray(ref.x)[stop], rtol=0, atol=0.5)
