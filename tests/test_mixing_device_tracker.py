"""Physical tracker ports: real kernels compared to the staged JAX reference."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
# The shared test hooks select float64 before precision-aware kernels are imported.
pytest.importorskip("mu2efastsim.testing")
trkfastsim = pytest.importorskip("trkfastsim")

from mixing.device_tracker import Capacities, prepare
from mixing.device_backend import _audit_program


@pytest.fixture(autouse=True, scope="module")
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.fixture(scope="module")
def helpers():
    path = Path(trkfastsim.__file__).parents[1] / "tests" / "test_digi.py"
    if not path.is_file() or not (path.parent / "data" / "digi_job_excerpt.fcl").is_file():
        pytest.skip("tracker checkout with tests/test_digi.py and its public conditions fixture required")
    spec = importlib.util.spec_from_file_location("tracker_fixture", path)
    module = importlib.util.module_from_spec(spec)
    previous_path = sys.path[:]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous_path
    return module


@pytest.fixture(scope="module")
def cond(helpers):
    from trkfastsim.digi import digicond as dc
    d = dc.parse_fhicl_dump(helpers.FIX.read_text())
    preamp = np.zeros((dc.NUSTRAWS, 6))
    preamp[:, 0] = np.arange(dc.NUSTRAWS)
    preamp[:, 3], preamp[:, 4], preamp[:, 5] = 11.996, 11.632, 1.5e6
    return dc.assemble(d, preamp, helpers._geom())


def collection(st, capacity=None):
    capacity = capacity or len(st["ev"])
    return {"columns": {name: np.pad(value, (0, capacity - len(value))) for name, value in st.items() if name != "ev"},
            "event": np.pad(st["ev"], (0, capacity - len(st["ev"]))),
            "mask": np.arange(capacity) < len(st["ev"])}


def timing(lengths, pbtime=None):
    return {"event_length": np.asarray(lengths, np.float64),
            "mc_pbtime": np.zeros(len(lengths)) if pbtime is None else np.asarray(pbtime, np.float64),
            "event_mask": np.ones(len(lengths), bool)}


@pytest.fixture(scope="module")
def wide(cond):
    """wide(onspill): conditions and the (64, 1024, 8, 512, 8, 2) three-event model, compiled once per module."""
    from trkfastsim.digi.digicond import Conditions
    models = {}

    def get(onspill):
        if onspill not in models:
            c = Conditions(cond.s, cond.a)
            c.s["onspill"] = onspill
            models[onspill] = c, prepare(c, Capacities(64, 1024, 8, 512, 8, 2), 3)
        return models[onspill]
    return get


@pytest.fixture(scope="module")
def small(cond):
    """One single-event model for the input-validation tests: each input structure compiles once, not once per test."""
    return prepare(cond, Capacities(16, 128, 4, 128, 4), 1)


def evaluate(model, rows, times, seed=3):
    args = jax.device_put((rows, times, model.assets, jax.random.key(seed)))
    _audit_program(jax.make_jaxpr(model.apply)(*args))
    compiled = jax.jit(model.apply)   # same function object per model, so JAX reuses its compiled program
    with jax.transfer_guard("disallow"):
        result = compiled(*args)
        jax.block_until_ready(result)
    output, errors = jax.device_get(result)
    return {name: value[output["mask"]] for name, value in output.items() if name != "mask"}, errors


def _atol(name):
    """Output tolerance: 1e-6 (digitised integers match); in the float32 tracker mode analog times agree to float32
    rounding of the per-straw relative time, which a different padded width or summation order can move (measured
    1.9e-6 ns, one ulp of a ~20 ns relative time; 1e-5 ns is ANALOG_NS of test_mixing_device_tracker_float32 and covers
    one ulp below 128 ns, the range of these tests' straws; the TDC LSB is 19.5 ps)."""
    from trkfastsim import devfloat as df
    return 1e-5 if df.SINGLE and name == "t_analog" else 1e-6


@pytest.mark.pr_params("True")   # onspill is the mixing mode
@pytest.mark.parametrize("onspill", [False, True])
def test_physical_outputs_match_staged_digis(wide, helpers, onspill):
    from trkfastsim.digi import digi_jax as reference
    c, model = wide(onspill)
    st = helpers._steps([helpers._step(c, 520), helpers._step(c, 521, ion=1),
                         helpers._step(c, 92, t=100.), helpers._step(c, 523, t=2800.),
                         helpers._step(c, 524, eion=1e-6)], ev=[0, 0, 2, 2, 2])
    times = timing([1700., 1675., 1695.] if onspill else [100000.] * 3, [10., -5., 20.])
    got, errors = evaluate(model, collection(st, 8), times)
    assert not any(errors.values()), errors
    expected = reference.digitize(st, 3, c, jax.random.key(3),
                                  event_timing={"pbtime": times["mc_pbtime"], "event_length": times["event_length"]})
    assert len(got["sid"]) > 0
    for name in expected:
        np.testing.assert_allclose(got[name], expected[name], rtol=0, atol=_atol(name), err_msg=name)


def test_cluster_compaction_and_electron_expansion_exact(cond, helpers):
    import jax.numpy as jnp
    from trkfastsim.digi import digitize as dg, digi_clusters_jax as dc
    st = helpers._steps([helpers._step(cond, 520), helpers._step(cond, 521, ion=1),
                         helpers._step(cond, 522), helpers._step(cond, 523, eion=1e-6)])
    st["shape"][1] = 3
    st["us"] = dg.unique_straw(st["sid"])
    st["_ids"] = dc.step_ids(st["ev"])          # set by apply: the steps' random-stream identities
    selected = np.array([True, True, True, False])
    model = prepare(cond, Capacities(64, 1024, 4, 512, 4), 1)
    key = jax.random.fold_in(jax.random.key(5), 0)
    result, errors = jax.jit(model.clusters)(jax.device_put(st), jnp.asarray(selected), jax.device_put(model.assets), key)
    result, errors = jax.device_get((result, errors))
    assert not any(errors.values())
    expected = dc.make_clusters(key, cond, {**st, "_us": st["us"]}, np.flatnonzero(selected))
    for name, values in zip(("step", "pos", "ne"), expected):
        np.testing.assert_array_equal(result[name][result["mask"]], values)


@pytest.mark.pr_params("pairs_per_straw")   # one compile per limit; this one also checks the flag remap
@pytest.mark.parametrize("kind", ["drift_clusters", "clusters_per_step", "straws", "clusters_per_end", "pairs_per_straw"])
def test_no_silent_capacity_truncation(cond, helpers, kind):
    limits = dict(clusters_per_step=64, drift_clusters=1024, straws=4,
                  clusters_per_end=512, pairs_per_straw=8, electronics_batch=1)
    limits[kind] = 1
    times = [1000., 2000., 3000.]
    rows = [helpers._step(cond, 520, t=value) for value in times]
    if kind == "straws":
        rows[1] = helpers._step(cond, 521)
    st = helpers._steps(rows)
    model = prepare(cond, Capacities(**limits), 1)
    _, errors = evaluate(model, collection(st), timing([100000.]))
    assert any(errors.values()), errors
    target = "electronics_search_or_pairs" if kind == "pairs_per_straw" else kind
    assert errors[target]


@pytest.mark.slow   # empty events per PR: test_mixing_device all_empty test
def test_no_steps_empty_event_and_poisoned_padding(cond, helpers):
    st = helpers._steps([helpers._step(cond, 520)])
    rows = collection(st, 4)
    rows["mask"][:] = False
    rows["columns"]["t"][:] = np.nan
    model = prepare(cond, Capacities(16, 128, 4, 128, 4), 3)
    got, errors = evaluate(model, rows, timing([100000.] * 3))
    assert not any(errors.values())
    assert len(got["sid"]) == 0


@pytest.mark.slow   # input-error path per PR: selectors test [shape-nan]
@pytest.mark.parametrize("field,value", [("eion", np.nan), ("len", -1.), ("sid", 65535)])
def test_invalid_inputs_return_errors(small, cond, helpers, field, value):
    st = helpers._steps([helpers._step(cond, 520)])
    st[field][0] = value
    _, errors = evaluate(small, collection(st), timing([100000.]))
    assert errors["input"]


@pytest.mark.pr_params("shape-nan")   # the per-PR input-error case
@pytest.mark.parametrize("name,value", [("shape", np.nan), ("ion", np.nan), ("panel", 8), ("straw", 128)])
def test_selectors_and_component_ids_cannot_alias(small, cond, helpers, name, value):
    st = helpers._steps([helpers._step(cond, 520)])
    sid = st["sid"]
    st.update(plane=sid >> 10, panel=(sid >> 7) & 7, straw=sid & 127)
    st[name] = np.array([value])
    _, errors = evaluate(small, collection(st), timing([100000.]))
    assert errors["input"]


@pytest.mark.parametrize("name", ["sid", "ev"])
def test_fractional_ids_rejected_before_cast(small, cond, helpers, name):
    st = helpers._steps([helpers._step(cond, 520)])
    st[name] = st[name].astype(float) + .5
    with pytest.raises(ValueError, match="integer dtypes"):
        evaluate(small, collection(st), timing([100000.]))


@pytest.mark.slow   # two compiles; block independence per PR: charge block test
def test_larger_capacity_and_batch_preserve_output(cond, helpers):
    st = helpers._steps([helpers._step(cond, 520), helpers._step(cond, 521)], ev=[0, 2])
    times = timing([100000.] * 3)
    a, ae = evaluate(prepare(cond, Capacities(32, 512, 4, 256, 4, 1), 3), collection(st, 4), times)
    b, be = evaluate(prepare(cond, Capacities(64, 1024, 8, 512, 8, 4), 3), collection(st, 8), times)
    assert not any(ae.values()) and not any(be.values())
    for name in a:
        np.testing.assert_allclose(a[name], b[name], atol=_atol(name), rtol=0)


@pytest.mark.slow   # ghost packing runs inside the onspill parity test per PR
def test_ghost_packing_exact_at_boundaries(cond):
    from trkfastsim.digi.digicond import Conditions
    from trkfastsim.digi.timing import ghost_indices
    import jax.numpy as jnp
    c = Conditions(cond.s, cond.a)
    c.s["onspill"] = True
    buf = (c.nADCSamples - c.nADCPresamples) * c.ADCPeriod
    gt = np.array([[buf, c.mbtime - buf], [np.nextafter(np.float32(buf), np.float32(0)),
                   np.nextafter(np.float32(c.mbtime - buf), np.float32(2000))],
                   [50., 50.], [50., 50.]], np.float32)
    cs = np.arange(4)
    st = {"sid": np.full(4, 1000, np.int64), "ev": np.zeros(4, np.int64)}
    cluster = {"step": cs, "mask": np.ones(4, bool)}
    charge, wd = np.arange(4.) + 1, np.arange(8.).reshape(4, 2) + 400
    model = prepare(c, Capacities(4, 4, 1, 16, 4, 1), 1)
    packed, errors = jax.jit(model.pack)(jax.device_put(st), jax.device_put(cluster), jnp.asarray(gt),
        jnp.asarray(charge), jnp.asarray(wd), jax.device_put(timing([1700.])), jax.random.key(3), jax.device_put(model.assets))
    packed, errors = jax.device_get((packed, errors))
    assert not any(errors.values())
    source, times = ghost_indices(gt.ravel(), c.mbtime, buf)
    for end in (0, 1):
        selected = np.flatnonzero(source % 2 == end)
        selected = selected[np.argsort(times[selected], kind="stable")]
        n = len(selected)
        assert packed[4][0, end] == n
        np.testing.assert_array_equal(packed[0][0, end, :n], times[selected])
        np.testing.assert_array_equal(packed[1][0, end, :n], charge[source[selected] // 2])
        np.testing.assert_array_equal(packed[2][0, end, :n], wd[source[selected] // 2, end])
        np.testing.assert_array_equal(packed[3][0, end, :n], source[selected] // 2)


def test_charge_keys_cross_4096_boundary(cond):
    """drift keys every cluster by its step identity and ordinal (digi_jax.cluster_keys), across block boundaries."""
    import jax.numpy as jnp
    from trkfastsim.digi import digi_jax as dj, digi_clusters_jax as dc
    n = 4100
    model = prepare(cond, Capacities(4, n, 1, 4, 1, 1), 1)
    us = np.full(n, 520, np.int64)
    position = np.tile(cond.straw_mid[520], (n, 1)) + [100., 1., 0.]
    cluster = {"step": np.arange(n), "pos": position, "ne": np.ones(n, np.int64), "mask": np.ones(n, bool)}
    ids = dc.step_ids(np.zeros(n, np.int64))
    st = {"us": us, "time": np.full(n, 513.7), "_ids": ids}   # not a whole COMMON_PERIOD: the float32 time frame is exercised
    key = jax.random.key(5)
    got = jax.device_get(jax.jit(model.drift)(jax.device_put(st), jax.device_put(cluster), key, jax.device_put(model.assets)))
    assert not got[-1]
    from trkfastsim import devfloat as df
    pos, time, cref = position, st["time"], np.zeros(n)
    if df.SINGLE:   # float32: positions relative to the straw middle, times to whole COMMON_PERIODs, as digi_jax
        pos = position - np.asarray(cond.straw_mid)[us]
        cref = df.COMMON_PERIOD * np.floor(time / df.COMMON_PERIOD)
        time = time - cref
    for first in (0, 4096):
        take = min(4096, n - first)
        pad = 4096 - take
        keys = dj.cluster_keys(key, np.pad(ids[first:first + take], (0, pad)), np.zeros(4096, np.int64))
        args = (np.pad(us[first:first + take], (0, pad)), np.pad(pos[first:first + take], ((0, pad), (0, 0))),
                np.ones(4096, np.int64), np.pad(time[first:first + take], (0, pad)))
        result = list(jax.device_get(dj._charge_kernel(cond)(keys, *map(jnp.asarray, df.dev(args)))))
        if df.SINGLE:
            result[0] = (cref[first:first + take, None] + result[0][:take].astype(np.float64)).astype(np.float32)
        for actual, expected in zip(got[:3], result):
            # Fused CUDA arithmetic can shift a rounded floating output by one ULP.
            np.testing.assert_array_max_ulp(actual[first:first + take], expected[:take], maxulp=1)


@pytest.mark.slow   # the physical-output parity check at a 130-event shape
def test_marker_jitter_crosses_event_block_and_masked_timing(cond, helpers):
    from trkfastsim.digi import digi_jax as dj
    st = helpers._steps([helpers._step(cond, 520), helpers._step(cond, 521)], ev=[0, 128])
    model = prepare(cond, Capacities(32, 512, 4, 256, 4, 1), 130)
    times = timing([100000.] * 130)
    times["event_mask"][-1] = False
    times["mc_pbtime"][-1] = np.nan
    actual, errors = evaluate(model, collection(st, 4), times)
    assert not any(errors.values())
    expected = dj.digitize(st, 129, cond, jax.random.key(3), event_timing={"pbtime": times["mc_pbtime"][:-1],
                                                                      "event_length": times["event_length"][:-1]})
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=1e-6, err_msg=name)


def _tier_steps(cond, helpers):
    st = helpers._steps([helpers._step(cond, 520), helpers._step(cond, 521, ion=1), helpers._step(cond, 522),
                         helpers._step(cond, 523), helpers._step(cond, 524, eion=1e-6), helpers._step(cond, 525)],
                        ev=[0, 0, 1, 1, 2, 2])
    st["shape"][1] = 3
    return st


@pytest.mark.slow   # tiered clusters per PR: test_long_step_and_end_tiers_digis_equal_wide
def test_tiered_cluster_capacity_exact(cond, helpers):
    """Long steps through the gathered tier give the same clusters, order and electrons as one wide capacity."""
    import jax.numpy as jnp
    from trkfastsim.digi import digitize as dg
    from trkfastsim.digi import digi_clusters_jax as dc
    st = _tier_steps(cond, helpers)
    st["us"] = dg.unique_straw(st["sid"])
    st["_ids"] = dc.step_ids(st["ev"])
    selected = np.ones(len(st["sid"]), bool)
    wide = prepare(cond, Capacities(64, 2048, 8, 512, 4), 3)
    tiered = prepare(cond, Capacities(2, 2048, 8, 512, 4, long_steps=6, clusters_per_long_step=64), 3)
    key = jax.random.fold_in(jax.random.key(5), 0)
    args = (jax.device_put(st), jnp.asarray(selected))
    a, ae = jax.device_get(jax.jit(wide.clusters)(*args, jax.device_put(wide.assets), key))
    b, be = jax.device_get(jax.jit(tiered.clusters)(*args, jax.device_put(tiered.assets), key))
    assert not any(ae.values()) and not any(be.values()), (ae, be)
    np.testing.assert_array_equal(a["mask"], b["mask"])
    assert a["mask"].sum() > 20
    for name in ("step", "pos", "ne"):
        np.testing.assert_array_equal(a[name][a["mask"]], b[name][b["mask"]], err_msg=name)


@pytest.mark.slow   # four compiles; tiers per PR: test_long_step_and_end_tiers_digis_equal_wide
def test_tiered_capacity_digis_and_overflow(cond, helpers):
    st = _tier_steps(cond, helpers)
    times = timing([100000.] * 3)
    a, ae = evaluate(prepare(cond, Capacities(64, 2048, 8, 512, 8, 2), 3), collection(st, 8), times)
    b, be = evaluate(prepare(cond, Capacities(2, 2048, 8, 512, 8, 2, long_steps=6, clusters_per_long_step=64), 3),
                     collection(st, 8), times)
    assert not any(ae.values()) and not any(be.values())
    assert len(a["sid"]) > 0
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    _, errors = evaluate(prepare(cond, Capacities(2, 2048, 8, 512, 8, 2, long_steps=1, clusters_per_long_step=64), 3),
                         collection(st, 8), times)
    assert errors["long_steps"]
    _, errors = evaluate(prepare(cond, Capacities(2, 2048, 8, 512, 8, 2, long_steps=6, clusters_per_long_step=3), 3),
                         collection(st, 8), times)
    assert errors["clusters_per_step"]
    with pytest.raises(ValueError, match="together"):
        Capacities(2, 2048, 8, 512, 8, 2, long_steps=6)
    with pytest.raises(ValueError, match="exceed"):
        Capacities(8, 2048, 8, 512, 8, 2, long_steps=6, clusters_per_long_step=8)


@pytest.mark.slow   # six compiles per case (opt-in end tiers)
@pytest.mark.parametrize("onspill", [False, True])
def test_tiered_straw_electronics_exact(cond, helpers, onspill):
    """Busy straws through the wide electronics tier give the same digis as one wide clusters_per_end."""
    from trkfastsim.digi.digicond import Conditions
    c = Conditions(cond.s, cond.a)
    c.s["onspill"] = onspill
    st = helpers._steps([helpers._step(c, 520), helpers._step(c, 520, t=40.), helpers._step(c, 521, ion=1),
                         helpers._step(c, 522), helpers._step(c, 92, t=100.), helpers._step(c, 523, t=900.)],
                        ev=[0, 0, 0, 1, 1, 2])
    times = timing([1700., 1675., 1695.] if onspill else [100000.] * 3, [10., -5., 20.])
    a, ae = evaluate(prepare(c, Capacities(64, 2048, 8, 512, 8, 2), 3), collection(st, 8), times)
    tiered = Capacities(64, 2048, 8, 4, 8, 2, end_tiers=[(8, 512)])
    b, be = evaluate(prepare(c, tiered, 3), collection(st, 8), times)
    assert not any(ae.values()) and not any(be.values()), (ae, be)
    assert len(a["sid"]) > 0
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    both = Capacities(2, 2048, 8, 4, 8, 2, long_steps=6, clusters_per_long_step=64, end_tiers=[(8, 512)])
    d, de = evaluate(prepare(c, both, 3), collection(st, 8), times)
    assert not any(de.values())
    for name in a:
        np.testing.assert_array_equal(a[name], d[name], err_msg=name)
    _, errors = evaluate(prepare(c, Capacities(64, 2048, 8, 4, 8, 2, end_tiers=[(1, 512)]), 3),
                         collection(st, 8), times)
    assert errors["end_tier_1_straws"]
    three = Capacities(64, 2048, 8, 4, 8, 2, end_tiers=[(8, 16), (4, 512)])
    e, ee = evaluate(prepare(c, three, 3), collection(st, 8), times)
    assert not any(ee.values())
    for name in a:
        np.testing.assert_array_equal(a[name], e[name], err_msg=name)
    _, errors = evaluate(prepare(c, Capacities(64, 2048, 8, 4, 8, 2, end_tiers=[(8, 16)]), 3), collection(st, 8), times)
    assert errors["clusters_per_end"]
    with pytest.raises(ValueError, match="increase"):
        Capacities(64, 2048, 8, 512, 8, 2, end_tiers=[(4, 512)])
    with pytest.raises(ValueError, match="pairs"):
        Capacities(64, 2048, 8, 4, 8, 2, end_tiers=[(4,)])


def test_an_event_s_digis_do_not_depend_on_the_other_events(wide, helpers):
    """The device chain keys every draw by the event and the step's rank among the event's own steps: an extra step in
    event 1, or event 0's steps in another row order, leave the other events' digis bit for bit (their step rows
    moved to the new rows)."""
    c, model = wide(False)
    straws = [520, 521, 520, 521, 522, 523, 522, 523, 520, 522, 520, 522]     # 6 (event, straw) pairs: capacity 8
    ev = np.repeat([0, 1, 2], 4)
    rows = [helpers._step(c, us, b=0.4 * (i % 5) - 0.8, zpos=40. * i - 200., t=500. + 60. * i, eion=1e-3)
            for i, us in enumerate(straws)]
    st = helpers._steps(rows, ev)
    times = timing([100000.] * 3)
    base, errors = evaluate(model, collection(st, 16), times)
    assert not any(errors.values()), errors

    def moved(order, extra=None):
        cols = {k: v if extra is None else np.concatenate([v, extra[k]]) for k, v in st.items()}
        out, errors = evaluate(model, collection({k: v[order] for k, v in cols.items()}, 16), times)
        assert not any(errors.values()), errors
        pos = np.empty(len(order), np.int64)
        pos[order] = np.arange(len(order))
        return out, pos

    extra = {k: v[4:5].copy() for k, v in st.items()}
    extra["t"] = extra["t"] + 7.
    cases = [(np.r_[3, 2, 1, 0, 4:12], (1, 2)),                       # event 0 reversed
             (np.r_[0:6, 12, 6:12], (0, 2))]                          # an extra step inside event 1
    for order, kept in cases:
        out, pos = moved(order, extra if len(order) > 12 else None)
        for e in kept:
            a = {k: np.asarray(v)[np.asarray(base["ev"]) == e] for k, v in base.items()}
            b = {k: np.asarray(v)[np.asarray(out["ev"]) == e] for k, v in out.items()}
            assert len(a["sid"]) > 0, e
            if "step" in a:
                a["step"] = np.where(a["step"] >= 0, pos[np.clip(a["step"], 0, None)], a["step"])
            assert set(a) == set(b)
            for name in a:
                np.testing.assert_array_equal(a[name], b[name], err_msg=f"event {e} {name}")


def test_long_step_and_end_tiers_digis_equal_wide(wide, helpers):
    """Per-PR tier check: the long-step tier and two end tiers together give the wide model's onspill digis."""
    c, model = wide(True)
    st = helpers._steps([helpers._step(c, 520), helpers._step(c, 520, t=40.), helpers._step(c, 521, ion=1),
                         helpers._step(c, 522), helpers._step(c, 92, t=100.), helpers._step(c, 523, t=900.)],
                        ev=[0, 0, 0, 1, 1, 2])
    times = timing([1700., 1675., 1695.], [10., -5., 20.])
    a, ae = evaluate(model, collection(st, 8), times)
    tiered = Capacities(2, 1024, 8, 4, 8, 2, long_steps=6, clusters_per_long_step=64, end_tiers=[(8, 16), (4, 512)])
    b, be = evaluate(prepare(c, tiered, 3), collection(st, 8), times)
    assert not any(ae.values()) and not any(be.values()), (ae, be)
    assert len(a["sid"]) > 0
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    # tier validation (also in the slow tier tests)
    with pytest.raises(ValueError, match="together"):
        Capacities(2, 1024, 8, 512, 8, 2, long_steps=6)
    with pytest.raises(ValueError, match="exceed"):
        Capacities(8, 1024, 8, 512, 8, 2, long_steps=6, clusters_per_long_step=8)
    with pytest.raises(ValueError, match="increase"):
        Capacities(64, 1024, 8, 512, 8, 2, end_tiers=[(4, 512)])
    with pytest.raises(ValueError, match="pairs"):
        Capacities(64, 1024, 8, 4, 8, 2, end_tiers=[(4,)])


def _flat_cluster_steps(c, helpers):
    """Minimum-ionising and non-minimum-ionising multi-cluster steps, a single, an empty and a read-all step."""
    return helpers._steps([helpers._step(c, 520), helpers._step(c, 520, t=40.), helpers._step(c, 521, ion=1),
                           helpers._step(c, 522, eion=3e-4), helpers._step(c, 92, t=100.), helpers._step(c, 523, t=900.),
                           helpers._step(c, 524, eion=1e-6), helpers._step(c, 525, ion=1, eion=5e-4)],
                          ev=[0, 0, 0, 1, 1, 2, 2, 2])


FLAT = {"flat_clusters": 256, "minion_steps": 8, "minion_search": "compare_all", "minion_unroll": 3}


@pytest.mark.slow
@pytest.mark.parametrize("onspill", [False, True])
def test_flat_clusters_equal_dense(wide, helpers, onspill):
    """flat_clusters/minion_steps and the minimum-ionising loop knobs give the wide model's digis exactly."""
    c, model = wide(onspill)
    st = _flat_cluster_steps(c, helpers)
    times = timing([1700., 1675., 1695.] if onspill else [100000.] * 3, [10., -5., 20.])
    a, ae = evaluate(model, collection(st, 8), times)
    assert not any(ae.values()), ae
    assert len(a["sid"]) > 0
    for short in (2, 8):   # most steps long, or most short
        caps = Capacities(short, 1024, 8, 4, 8, 2, long_steps=6, clusters_per_long_step=64,
                          end_tiers=[(8, 16), (4, 512)], **FLAT)
        b, be = evaluate(prepare(c, caps, 3), collection(st, 8), times)
        assert not any(be.values()), be
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=f"{name} clusters_per_step={short}")
    for name, value in (("flat_clusters", 1), ("minion_steps", 1)):   # every step short, so both have demand
        caps = Capacities(64, 1024, 8, 512, 8, 2, long_steps=6, clusters_per_long_step=128, **{**FLAT, name: value})
        _, errors = evaluate(prepare(c, caps, 3), collection(st, 8), times)
        assert errors[name], name
    with pytest.raises(ValueError, match="together"):
        Capacities(8, 1024, 8, 512, 8, 2, long_steps=6, clusters_per_long_step=64, flat_clusters=16)
    with pytest.raises(ValueError, match="long-step tier"):
        Capacities(8, 1024, 8, 512, 8, 2, flat_clusters=16, minion_steps=4)
    with pytest.raises(ValueError, match="minion_search"):
        Capacities(8, 1024, 8, 512, 8, 2, minion_search="binary")
    with pytest.raises(ValueError, match="minion_unroll"):
        Capacities(8, 1024, 8, 512, 8, 2, minion_unroll=0)


def _flat_digit_steps(c, helpers):
    """Three pairs on one straw (digital dead time), a saturated non-minimum-ionising straw, a read-all straw."""
    rows = [helpers._step(c, 520, t=t) for t in (300., 700., 1100.)]
    rows += [helpers._step(c, 1000, eion=.04, ion=1), helpers._step(c, 92, t=100.), helpers._step(c, 523, t=900.)]
    return helpers._steps(rows, ev=[0, 0, 0, 1, 1, 2])


def _saturated_steps(c, helpers):
    """Saturated ends in several electronics launches (two straws per launch in the tests), with unsaturated ones."""
    rows = [helpers._step(c, sid, eion=.04, ion=1, t=t) for sid, t in ((1000, 400.), (1003, 650.), (1100, 500.),
                                                                     (300, 800.), (2050, 450.), (520, 900.))]
    rows += [helpers._step(c, 92, t=100.), helpers._step(c, 523, t=900.)]
    return helpers._steps(rows, ev=[0, 0, 1, 1, 2, 2, 0, 1])   # 8 straws: the test models' capacity


# The flat digitisation's defaults (saturation chunks of one row per straw in float64, tier pool, bounded tiles), the
# 'auto' pool (per launch in float64), narrow and with an end tier, and with every launch run at the straws' positions.
SATURATION_POOL_CAPS = (
    dict(digit_entries_per_straw=2),
    dict(digit_entries_per_straw=2, flat_saturation_pool="auto"),
    dict(end_tiers=[(8, 512)], digit_entries_per_straw=2.5),
    dict(end_tiers=[(8, 512)], digit_entries_per_straw=2.5, flat_saturation_pool="auto"),
    dict(end_tiers=[(8, 512)], digit_entries_per_straw=2.5, electronics_launches="all", narrow_tier="positions"),
)


def _pool_caps(kw):
    return Capacities(64, 1024, 8, 8 if "end_tiers" in kw else 512, 8, 2, **kw)


@pytest.mark.slow
@pytest.mark.parametrize("onspill", [False, True])
def test_flat_digit_entries_equal_pair_loop(wide, helpers, onspill):
    """digit_entries_per_straw digitises the flat (straw, pair) entry list, also in the end tiers: the same digis."""
    c, model = wide(onspill)
    st = _flat_digit_steps(c, helpers)
    times = timing([1700., 1675., 1695.] if onspill else [100000.] * 3, [10., -5., 20.])
    a, ae = evaluate(model, collection(st, 8), times)
    assert not any(ae.values()), ae
    assert len(a["sid"]) > 0 and np.bincount(a["sid"]).max() >= 2
    for caps in (Capacities(64, 1024, 8, 512, 8, 2, digit_entries_per_straw=2),
                 Capacities(64, 1024, 8, 4, 8, 2, end_tiers=[(4, 512)], digit_entries_per_straw=2.5)):
        b, be = evaluate(prepare(c, caps, 3), collection(st, 8), times)
        assert not any(be.values()), be
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    _, errors = evaluate(prepare(c, Capacities(64, 1024, 8, 512, 8, 2, digit_entries_per_straw=0.5), 3),
                         collection(st, 8), times)
    assert errors["digit_entries_per_straw"]
    for bad in (0, 9, "1"):
        with pytest.raises(ValueError, match="digit_entries_per_straw"):
            Capacities(64, 1024, 8, 512, 8, 2, digit_entries_per_straw=bad)
    for bad in ("half", "lanes"):   # 'lanes' (two rows per straw in float64 too) was removed: 'auto' is exact
        with pytest.raises(ValueError, match="flat_saturation_rows"):
            Capacities(64, 1024, 8, 512, 8, 2, digit_entries_per_straw=2, flat_saturation_rows=bad)


@pytest.mark.slow
@pytest.mark.parametrize("onspill", [False, True])
def test_flat_saturation_pool_equals_pair_loop(wide, helpers, onspill):
    """The tier saturation pool (the default; the ends of all launches of a kernel shape saturated together, bounded
    tiles) and the 'auto' pool (per launch in float64) give the pair loop's digis, narrow and with end tiers."""
    c, model = wide(onspill)
    st = _saturated_steps(c, helpers)
    times = timing([1700., 1675., 1695.] if onspill else [100000.] * 3, [10., -5., 20.])
    a, ae = evaluate(model, collection(st, 16), times)
    assert not any(ae.values()), {k for k, v in ae.items() if v}
    assert len(a["sid"]) > 0 and np.any(a["pmp"] > 0)
    for kw in SATURATION_POOL_CAPS:
        b, be = evaluate(prepare(c, _pool_caps(kw), 3), collection(st, 16), times)
        assert not any(be.values()), {k for k, v in be.items() if v}
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=f"{kw} {name}")


def test_flat_saturation_pool_options():
    for bad in ("half", "all"):   # 'all' (every response tile) was removed: 'bounded' is exact
        with pytest.raises(ValueError, match="flat_saturation_tiles"):
            Capacities(64, 1024, 8, 512, 8, 2, digit_entries_per_straw=2, flat_saturation_tiles=bad)
    for bad in ("batch", "launch"):   # 'launch' (per-launch saturation) was removed: 'tier' is exact
        with pytest.raises(ValueError, match="flat_saturation_pool"):
            Capacities(64, 1024, 8, 512, 8, 2, digit_entries_per_straw=2, flat_saturation_pool=bad)
    with pytest.raises(ValueError, match="flat digitisation"):
        Capacities(64, 1024, 8, 512, 8, 2, flat_saturation_pool="tier")
    pooled = {"entries": 4, "saturation_rows": "auto", "saturation_pool": True, "saturation_tiles": "bounded"}
    assert Capacities(64, 1024, 8, 512, 8, 2, digit_entries_per_straw=2).flat_kernel(2) == pooled
    # 'auto' pools in float32 only (test_mixing_device_tracker_float32.py checks the float32 side in its own process)
    from trkfastsim import devfloat as df
    assert Capacities(64, 1024, 8, 512, 8, 2, digit_entries_per_straw=2,
                      flat_saturation_pool="auto").flat_kernel(2) == (
        pooled if df.SINGLE else {"entries": 4, "saturation_rows": "auto"})
    assert Capacities(64, 1024, 8, 512, 8, 2).flat_kernel(2) == {}


def test_layout_defaults():
    """The exact layout keys default where their prerequisites hold; a configuration without them is unchanged, and
    the explicit settings give the same capacities as the defaults."""
    plain = Capacities(64, 1024, 8, 512, 8, 2)
    assert (plain.electronics_launches, plain.narrow_tier) == ("live", None)
    assert (plain.flat_saturation_rows, plain.flat_saturation_pool, plain.flat_saturation_tiles) == (None,) * 3
    assert plain.electronics_loops is None   # not exact (float32 rounding): opt-in
    tiered = dict(end_tiers=[(8, 512)], digit_entries_per_straw=2.5)
    default = Capacities(64, 1024, 8, 8, 8, 2, **tiered)
    explicit = Capacities(64, 1024, 8, 8, 8, 2, **tiered, flat_saturation_rows="auto", flat_saturation_pool="tier",
                          flat_saturation_tiles="bounded", electronics_launches="live", narrow_tier="compact")
    assert default == explicit and default.narrow_tier == "compact" and default.electronics_loops is None
    reference = Capacities(64, 1024, 8, 8, 8, 2, **tiered, electronics_launches="all", narrow_tier="positions")
    assert (reference.electronics_launches, reference.narrow_tier) == ("all", "positions")


@pytest.mark.slow
@pytest.mark.parametrize("onspill", [False, True])
def test_packed_sort_equals_lexsort(wide, helpers, onspill):
    """pack_sort 'packed' (single-key sorts) gives the lexsort path's digis, narrow and with end tiers."""
    c, model = wide(onspill)
    st = _flat_cluster_steps(c, helpers)
    times = timing([1700., 1675., 1695.] if onspill else [100000.] * 3, [10., -5., 20.])
    a, ae = evaluate(model, collection(st, 8), times)
    assert not any(ae.values()) and len(a["sid"]) > 0, ae
    for caps in (Capacities(64, 1024, 8, 512, 8, 2, pack_sort="packed"),
                 Capacities(64, 1024, 8, 4, 8, 2, end_tiers=[(8, 16), (4, 512)], pack_sort="packed")):
        b, be = evaluate(prepare(c, caps, 3), collection(st, 8), times)
        assert not any(be.values()), be
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    with pytest.raises(ValueError, match="pack_sort"):
        Capacities(64, 1024, 8, 512, 8, 2, pack_sort="radix")


@pytest.mark.slow
@pytest.mark.parametrize("onspill", [False, True])
def test_live_launches_equal_all_launches(wide, helpers, onspill):
    """electronics_launches 'live' (empty launches skipped) and narrow_tier 'compact' (both the defaults) give the
    digis of every launch run with the narrow straws at their positions (the 'all' / 'positions' reference), with the
    pair loop, the flat digitisation and the tier saturation pool; launches of 2 straws, so some are empty."""
    c, model = wide(onspill)
    st = _flat_cluster_steps(c, helpers)
    times = timing([1700., 1675., 1695.] if onspill else [100000.] * 3, [10., -5., 20.])
    a, ae = evaluate(prepare(c, Capacities(64, 1024, 8, 512, 8, 2, electronics_launches="all"), 3), collection(st, 8),
                     times)
    assert not any(ae.values()) and len(a["sid"]) > 0, ae
    tiers = dict(end_tiers=[(8, 16), (4, 512)])
    flat = dict(digit_entries_per_straw=2.5)
    for kw in (None, dict(tiers), dict(tiers, narrow_tier="positions"), dict(tiers, electronics_launches="all"),
               dict(tiers, electronics_launches="all", narrow_tier="positions"), dict(tiers, **flat),
               dict(tiers, electronics_launches="all", narrow_tier="positions", **flat)):
        tested = model if kw is None else prepare(c, Capacities(64, 1024, 8, 4, 8, 2, **kw), 3)   # None: defaults
        b, be = evaluate(tested, collection(st, 8), times)
        assert not any(be.values()), (kw, be)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=f"{name} {kw}")
    with pytest.raises(ValueError, match="electronics_launches"):
        Capacities(64, 1024, 8, 512, 8, 2, electronics_launches="some")
    with pytest.raises(ValueError, match="narrow_tier"):
        Capacities(64, 1024, 8, 4, 8, 2, end_tiers=[(8, 16)], narrow_tier="dense")
    with pytest.raises(ValueError, match="needs end_tiers"):
        Capacities(64, 1024, 8, 512, 8, 2, narrow_tier="compact")


@pytest.mark.slow
@pytest.mark.parametrize("onspill", [False, True])
def test_bounded_electronics_loops(wide, helpers, onspill):
    """electronics_loops 'bounded' (fine crossing search stopped once converged, saturated ADC samples summed over the
    response tiles that ran): the wide model's digis, per launch and with the tier saturation pool."""
    c, model = wide(onspill)
    st = _saturated_steps(c, helpers)
    times = timing([1700., 1675., 1695.] if onspill else [100000.] * 3, [10., -5., 20.])
    a, ae = evaluate(model, collection(st, 16), times)
    assert not any(ae.values()) and len(a["sid"]) > 0 and np.any(a["pmp"] > 0), ae
    for kw in SATURATION_POOL_CAPS:
        b, be = evaluate(prepare(c, _pool_caps({**kw, "electronics_loops": "bounded"}), 3), collection(st, 16), times)
        assert not any(be.values()), (kw, be)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=f"{name} {kw}")
    with pytest.raises(ValueError, match="electronics_loops"):
        Capacities(64, 1024, 8, 512, 8, 2, digit_entries_per_straw=2, electronics_loops="early")
    with pytest.raises(ValueError, match="needs the flat digitisation"):
        Capacities(64, 1024, 8, 512, 8, 2, electronics_loops="bounded")


def test_packed_sort_keys_order_like_lexsort(cond):
    """The packed keys order -0.0/+0.0 (equal), negatives, infinities, NaNs (last), ties and sentinels as lexsort."""
    import jax.numpy as jnp
    lexsorted, packed = (prepare(cond, Capacities(4, 64, 8, 4, 8, 2, pack_sort=mode), 3) for mode in ("lexsort", "packed"))
    sentinel = np.iinfo(np.int64).max
    rng = np.random.default_rng(5)
    values = np.array([0., -0., 1.5, -1.5, np.inf, -np.inf, np.nan, -np.nan, 1e-30, -1e-30, 3.25], np.float64)
    t = rng.choice(values, 400)
    labels = rng.choice(np.array([0, 1, 2, 7, 2**28, sentinel]), 400)
    for model in (lexsorted, packed):
        assert callable(model.cluster_order)
    np.testing.assert_array_equal(packed.cluster_order(jnp.asarray(t, jnp.float32), jnp.asarray(labels)),
                                  jnp.lexsort((jnp.asarray(t, jnp.float32), jnp.asarray(labels))))
    sid = rng.integers(0, 36 * 1024, 400)
    ev = rng.choice(np.array([0, 3, 255, sentinel]), 400)
    np.testing.assert_array_equal(packed.output_order(jnp.asarray(t), jnp.asarray(sid), jnp.asarray(ev)),
                                  jnp.lexsort((jnp.asarray(t), jnp.asarray(sid), jnp.asarray(ev))))


def test_auto_saturation_rows_by_mode():
    """flat_saturation_rows 'auto': batch rows per saturation chunk in float64, the loop's 2 x batch in float32."""
    from trkfastsim import devfloat as df
    from trkfastsim.digi import digi_jax as dj
    assert dj._saturation_rows(8192) == 2 * 8192
    assert dj._saturation_rows(8192, "auto") == (2 * 8192 if df.SINGLE else 8192)
    with pytest.raises(ValueError, match="saturation_rows"):
        dj._saturation_rows(8192, "half")


@pytest.mark.slow
def test_float32_tracker_mode_in_subprocess(request):
    """Run the float32 device-versus-staged tests in a process whose tracker device float is float32."""
    import os
    import subprocess
    here = Path(__file__).resolve().parent
    env = {**os.environ, "TRKFASTSIM_DEVICE_FLOAT": "core", "MU2EFS_DEVICE_FLOAT": "float32", "JAX_ENABLE_X64": "1"}
    runslow = ["--runslow"] if request.config.getoption("--runslow", False) else []   # its slow cases run nightly
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *runslow,
                             str(here / "test_mixing_device_tracker_float32.py")],
                            env=env, cwd=here.parent, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-3000:]
    assert " passed" in result.stdout or " skipped" in result.stdout


@pytest.mark.pr_params("2")   # two blocks per launch leave a padded remainder launch
@pytest.mark.parametrize("group", [2, 3])
def test_batched_charge_blocks_equal_sequential(cond, group):
    """charge_blocks_per_launch vmaps blocks with their own keys: same outputs as one block per step."""
    n = 2 * 4096 + 17
    us = np.full(n, 520, np.int64)
    position = np.tile(cond.straw_mid[520], (n, 1)) + [100., 1., 0.]
    position[:, 0] += np.linspace(-50., 50., n)
    cluster = {"step": np.arange(n), "pos": position, "ne": 1 + np.arange(n) % 3, "mask": np.arange(n) < n - 5}
    from trkfastsim.digi import digi_clusters_jax as dc
    st = {"us": us, "time": np.linspace(400., 900., n), "_ids": dc.step_ids(np.zeros(n, np.int64))}
    key = jax.random.key(7)
    def run(capacities):
        model = prepare(cond, capacities, 1)
        return jax.device_get(jax.jit(model.drift)(jax.device_put(st), jax.device_put(cluster), key,
                                                   jax.device_put(model.assets)))
    a = run(Capacities(4, n, 1, 4, 1, 1))
    b = run(Capacities(4, n, 1, 4, 1, 1, charge_blocks_per_launch=group))
    assert not a[-1] and not b[-1]
    for x, y in zip(a[:3], b[:3]):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="positive"):
        Capacities(4, n, 1, 4, 1, 1, charge_blocks_per_launch=0)
