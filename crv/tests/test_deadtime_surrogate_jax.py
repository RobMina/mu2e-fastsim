"""Device response of the tabulated coincidence surrogate (crvfastsim.deadtime.surrogate_jax) against the NumPy
reference (surrogate.apply) on the synthetic samples of test_deadtime_surrogate: with the same explicit uniforms both
give the same table (plain key, readout-window zones, context and activity classes, the min_group fallback, several
groups with padded microbunches, an output buffer that overflows), in float64 and float32. The inputs sit on a grid
(times 1/64 ns, deposits 1/1024 MeV) on which float32 and float64 fold, bin and sum alike, so the keys agree in both;
the record times then agree to float32 rounding."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crvfastsim.deadtime import surrogate as S          # noqa: E402
from crvfastsim.deadtime import surrogate_jax as SJ     # noqa: E402
from test_deadtime_surrogate import DELAY, _sample, _units   # noqa: E402

DTYPES = ["float64", "float32"]
NDRAWS = 20000


def _grid(steps, timing, coinc=None):
    """The sample on the exact grid: times to 1/64 ns (the folds, sums and bin divisions below the bunch period are
    then exact in float32), deposits to 1/1024 MeV (a unit's sums per layer stay exact)."""
    def q(x, s):
        return np.round(np.asarray(x, float) * s) / s
    steps = dict(steps, t0=q(steps["t0"], 64), edep=q(steps["edep"], 1024))
    timing = SimpleNamespace(mc_pbtime=q(timing.mc_pbtime, 64), reco_pbtime=q(timing.reco_pbtime, 64))
    return (steps, timing) if coinc is None else (steps, timing, coinc)


def _library(cfg, batches, n=40, **sample):
    """A library trained on `batches` gridded samples of n microbunches (seeds 0..)."""
    col = S.Collector(_units(), cfg)
    for seed in range(batches):
        col.add(*_grid(*_sample(n, seed, **sample)))
    return col.build()


def _compare(lib, steps, timing, dtype, u=8, seed=7, **kw):
    """Device and NumPy tables of the same sample and draws; returns both and the device route."""
    units = _units()
    draws = np.random.default_rng(seed).random(NDRAWS)
    ref = S.apply(steps, timing, lib, units, None, draws=draws)
    dev = SJ.DeviceSurrogate(lib, units, dtype=dtype, u=u, rows_quantum=256, **kw)
    out = dev.apply(steps, timing, draws=draws)
    _same(ref, out, dtype)
    return ref, out, dev


def _same(ref, out, dtype):
    assert set(out) == set(ref)
    assert len(out["ev"]) == len(ref["ev"])
    np.testing.assert_array_equal(out["ev"], ref["ev"])
    for k in S.RECORD_INTS:
        np.testing.assert_array_equal(out[k], ref[k], err_msg=k)
    tol = dict(rtol=1e-12, atol=1e-9) if dtype == "float64" else dict(rtol=1e-6, atol=2e-3)
    for k in S.RECORD_FLOATS + S.RECORD_ARRAYS:
        assert out[k].shape == np.asarray(ref[k]).shape, k
        np.testing.assert_allclose(out[k], ref[k], err_msg=k, **tol)


def _live(steps, timing, lib):
    return int((S._features(steps, timing, _units(), S._config(lib["config"]))[2] > 0).sum())


@pytest.mark.parametrize("dtype", DTYPES)
def test_plain_key_matches_numpy(dtype):
    lib = _library(S.SurrogateConfig(), 3)
    steps, timing, _ = _grid(*_sample(50, 11))
    ref, out, dev = _compare(lib, steps, timing, dtype)
    assert len(ref["ev"]) > 50                          # tracks made coincidences
    assert dev.stats["groups"] == 7                     # 50 microbunches in groups of 8: the last one padded
    assert dev.stats["cells"] == _live(steps, timing, lib)
    assert dev.stats["rows"] == len(ref["ev"])


@pytest.mark.parametrize("dtype", DTYPES)
def test_window_zones_match_numpy(dtype):
    window = (500.0, 1000.0)
    lib = _library(S.SurrogateConfig(window=window), 3, n=60, span=(100, 1600), window=window)
    assert S._config(lib["config"]).window == window
    steps, timing, _ = _grid(*_sample(80, 21, span=(100, 1600), window=window))
    _compare(lib, steps, timing, dtype, u=16)


@pytest.mark.parametrize("dtype", DTYPES)
def test_time_slices_match_numpy(dtype):
    window = (500.0, 1000.0)
    lib = _library(S.SurrogateConfig(window=window, slice_ns=100.0), 3, n=60, span=(100, 1600), window=window)
    assert S._config(lib["config"]).slice_ns == 100.0
    steps, timing, _ = _grid(*_sample(80, 21, span=(100, 1600), window=window))
    _compare(lib, steps, timing, dtype, u=16)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("side", ["both", "before"])
def test_context_and_activity_classes_match_numpy(dtype, side):
    cfg = S.SurrogateConfig(delay_ns=DELAY, activity_quantiles=(0.5,), context_ns=100.0, context_side=side,
                            min_group=2)
    lib = _library(cfg, 4, n=60, tracks=(4, 8), busy=6)
    assert {"key_l1", "key_l2"} <= set(lib)
    steps, timing, _ = _grid(*_sample(120, 31, tracks=(4, 8), busy=6))
    _compare(lib, steps, timing, dtype, u=32)


@pytest.mark.parametrize("dtype", DTYPES)
def test_sector_type_activity_matches_numpy(dtype):
    cfg = S.SurrogateConfig(delay_ns=DELAY, activity_quantiles=(0.5,), activity_scope="sector_type", min_group=2)
    lib = _library(cfg, 4, n=60, per_sector=(3, 6), busy_sector=6)
    assert {"key_l1"} <= set(lib)
    steps, timing, _ = _grid(*_sample(120, 31, per_sector=(3, 6), busy_sector=6))
    _compare(lib, steps, timing, dtype, u=32)


@pytest.mark.parametrize("dtype", DTYPES)
def test_local_activity_matches_numpy(dtype):
    cfg = S.SurrogateConfig(delay_ns=DELAY, activity_quantiles=(0.5,), local_activity_quantiles=(0.5,), min_group=2)
    lib = _library(cfg, 4, n=60, per_sector=(3, 6), busy_sector=6)
    assert {"key_l1", "key_l2"} <= set(lib)
    steps, timing, _ = _grid(*_sample(120, 31, per_sector=(3, 6), busy_sector=6))
    _compare(lib, steps, timing, dtype, u=32)


@pytest.mark.parametrize("dtype", DTYPES)
def test_min_group_fallback_matches_numpy(dtype):
    lib = _library(S.SurrogateConfig(delay_ns=DELAY, activity_quantiles=(0.5,), min_group=10**9), 3)
    steps, timing, _ = _grid(*_sample(50, 11))
    ref, _, _ = _compare(lib, steps, timing, dtype)
    assert len(ref["ev"]) > 0                           # the coarse key (any group size) answers


@pytest.mark.parametrize("dtype", DTYPES)
def test_over_capacity_is_reported_and_grown(dtype):
    lib = _library(S.SurrogateConfig(), 3)
    steps, timing, _ = _grid(*_sample(50, 11))
    units = _units()
    draws = np.random.default_rng(7).random(NDRAWS)
    ref = S.apply(steps, timing, lib, units, None, draws=draws)
    assert SJ.DeviceSurrogate(lib, units, dtype=dtype, u=50, capacity=1).capacity == SJ.CAPACITY_STEP
    small = SJ.DeviceSurrogate(lib, units, dtype=dtype, u=50, rows_quantum=256)
    small.capacity = 8                                  # below the group's demand (no silent cut)
    with pytest.raises(SJ.SurrogateOverflow) as err:
        small.apply(steps, timing, draws=draws, grow=False)
    assert err.value.demand == len(ref["ev"]) and err.value.capacity == 8
    out = small.apply(steps, timing, draws=draws)       # grows to the demand and runs the group again
    _same(ref, out, dtype)
    assert small.stats["regrown"] == 1 and small.capacity >= len(ref["ev"])


def test_noise_alone_makes_no_coincidences_on_the_device():
    col = S.Collector(_units())
    col.add(*_grid(*_sample(60, 1, aligned=True)))
    lib = col.build()
    steps, timing, _ = _grid(*_sample(30, 2, tracks=0, noise=10))
    out = SJ.DeviceSurrogate(lib, _units(), dtype="float64", u=8, rows_quantum=256).apply(steps, timing, seed=3)
    assert len(out["ev"]) == 0 and out["pe_layer"].shape == (0, 4)


def test_key_draws_repeat_and_keep_the_table_shape():
    """Without explicit draws each group draws from its own key: the same seed gives the same table; the rows are
    live library records of live cells (the counts agree with NumPy's to the draws)."""
    lib = _library(S.SurrogateConfig(), 3)
    steps, timing, coinc = _grid(*_sample(50, 11))
    dev = SJ.DeviceSurrogate(lib, _units(), dtype="float64", u=16, rows_quantum=256)
    a, b = dev.apply(steps, timing, seed=5), dev.apply(steps, timing, seed=5)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert np.all(np.diff(a["ev"]) >= 0)
    assert abs(len(a["ev"]) - len(coinc["ev"])) <= 0.15 * len(coinc["ev"])


def test_draws_must_cover_the_cells():
    lib = _library(S.SurrogateConfig(), 1)
    steps, timing, _ = _grid(*_sample(10, 4))
    few = np.full(3, 0.5)
    with pytest.raises(ValueError, match="draws"):
        S.apply(steps, timing, lib, _units(), None, draws=few)
    with pytest.raises(ValueError, match="draws"):
        SJ.DeviceSurrogate(lib, _units(), dtype="float64", u=10, rows_quantum=256).apply(steps, timing, draws=few)
