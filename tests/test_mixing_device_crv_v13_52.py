"""The device MaxChargesWithinTimeWindow of the Offline v13_52_00 (SimJob MDC2025bj) waveform prefilter
(mixing.device_crv._max_charges_within) against the stock two-pointer loop and the scintfibrefastsim host function, in
the device float of MU2EFS_DEVICE_FLOAT. Synthetic charges, no assets."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("crvfastsim")
import jax.numpy as jnp  # noqa: E402

from mixing import device_crv as D  # noqa: E402
from mu2efastsim import precision as dprec  # noqa: E402
from scintfibrefastsim.backends import waveform as lib  # noqa: E402


def stock_max_charges(times, window):
    """CrvWaveformsGenerator::MaxChargesWithinTimeWindow of one cluster (time-ordered)."""
    most, first = 0, 0
    for last in range(len(times)):
        while times[last] - times[first] > window:
            first += 1
        most = max(most, last - first + 1)
    return most


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("pad", [0, 7])
def test_max_charges_within_is_the_stock_loop(seed, pad):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 40, 25)
    times = [np.sort(rng.choice([0.0, 500.0], n) + rng.exponential(rng.choice([5.0, 40.0, 150.0]), n)) for n in sizes]
    times[3][:] = 100.0                                             # ties
    times[4] = np.arange(len(times[4])) * 103.0                     # spacing exactly at the window
    window = 103.0
    time = np.concatenate(times)
    cid = np.repeat(np.arange(len(sizes)), sizes)
    pos = np.concatenate([np.arange(n) for n in sizes])
    n = len(time)
    mask = np.r_[np.ones(n, bool), np.zeros(pad, bool)]
    time_p = np.r_[time, np.full(pad, 1e9)]
    group = np.r_[cid, np.full(pad, len(sizes))]
    pos_p = np.r_[pos, np.zeros(pad, np.int64)]
    got = jax.jit(D._max_charges_within, static_argnums=(5,))(
        jnp.asarray(time_p, dprec.FLOAT), jnp.asarray(group), jnp.asarray(pos_p), jnp.asarray(mask), window, len(sizes))
    ref = np.array([stock_max_charges(t, window) for t in times])
    np.testing.assert_array_equal(lib.max_charges_within(time, cid, window), ref)
    # float64: exact; float32 device times: the clusters with no pair of charges within the float32 rounding of the
    # window edge (the stock comparison is in double)
    exact = np.ones(len(sizes), bool) if not dprec.SINGLE else np.array(
        [not (np.abs(np.abs(t[:, None] - t[None, :]) - window) < 1e-3).any() or t is times[4] for t in times])
    np.testing.assert_array_equal(np.asarray(got)[exact], ref[exact])


@pytest.mark.parametrize("volt", [-100.0, -20.0, -0.01, 0.0, 0.3, 1.7, 14.2, 20.0, 100.0])
def test_adc_counts_clamp_before_the_int16_narrowing(volt):
    """Mu2e/Offline#1956: the device ADC (device_crv._adc_counts) clamps in float, then narrows; 20 V and 100 V
    (V * 2300 + 100 beyond the int16 range) read max_adc, as scintfibrefastsim adc_counts and the stock code."""
    from crvfastsim.reco import waveform as WF
    w = WF.WaveformConfig()
    v = np.array([volt])
    got = np.asarray(jax.jit(lambda x: D._adc_counts(x, w))(jnp.asarray(v, dprec.FLOAT)))
    np.testing.assert_array_equal(got, lib.adc_counts(v, w))
    if volt * w.adc_conversion + w.pedestal > np.iinfo(np.int16).max:
        assert got[0] == w.max_adc
    if volt * w.adc_conversion + w.pedestal < 0:
        assert got[0] == w.min_adc
