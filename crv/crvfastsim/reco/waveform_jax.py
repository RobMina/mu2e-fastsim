"""JAX twin of waveform.synthesize: CRV waveforms and zero-suppressed digis from SiPM charges, fixed shapes, one jit.

Host side (cheap, numpy): charges are grouped into the stock charge clusters (waveform.charge_clusters) and packed
into a [C, Q] matrix of (time, charge) per cluster, padded; cluster start times, keep flags (count and
MaxChargesWithinTimeWindow prefilter) and end caps follow the stock rules of the configured release
(waveform.cluster_layout; Offline v13_52_00, SimJob MDC2025bj: first FEB tick after first charge - 3 periods, end
at the last charge + undershoot start + 16 periods). Device side (scintfibrefastsim.backends.waveform_jax, here at
the FEB clock and in the device float of MU2EFS_DEVICE_FLOAT, dprec.FLOAT): every charge adds charge/refCharge *
template(t_sample - t_charge) to the L samples of its cluster (a dense [C, Q, L] gather from the 1PE template,
summed over Q; the template index in lock step and the end cap of v13_52_00 as synth_dense's lockstep / maxn),
optional Gaussian noise, the minVoltage zero-suppression window, and ADC conversion. The digi split (12-sample digis
starting where the window opens, scan resumes after each digi) is a lax.scan over samples. Outputs are dense [C, L] samples,
ADCs and digi-start flags; `to_digis` turns them into waveform.synthesize's per-digi dict on the host.
"""
import numpy as np

import jax

from scintfibrefastsim.backends import waveform_jax as _lib

from .pulsefit import PERIOD
from .waveform import N_DIGI_PERIODS_GAP, WaveformConfig, charge_clusters, single_pe_template, template  # noqa: F401
from mu2efastsim import precision as dprec

dprec.register(__name__)   # JAX creators/samplers here follow MU2EFS_DEVICE_FLOAT

jax.config.update("jax_enable_x64", True)

gather_tw = _lib.gather_tw   # float64 gather of pack()'s T and W on the device


def pack(chan, time, charge, tdc0_of_chan, cfg=WaveformConfig(), Q=None, L=None):
    """Host packing: clusters -> padded (t, q) matrices, start times and keep flags. Returns a dict of numpy arrays."""
    tmpl = template(cfg)
    return _lib.pack(chan, time, charge, tdc0_of_chan, cfg, tmpl, period=PERIOD, gap_periods=N_DIGI_PERIODS_GAP,
                     Q=Q, L=L)


def synth_dense(T, W, n, t_start, keep, tmpl, key, L, zs, precision, noise, min_voltage, adc_conv, pedestal, adc_lo,
                adc_hi, *, window_start=None, window_end=None, stock_scan=False, maxn=None, lockstep=False):
    """Dense waveforms, ADCs and digi starts for C clusters (scintfibrefastsim waveform_jax.synth_dense at the FEB
    clock, in the device float). T, W [C,Q]; n, t_start, keep [C]. L (samples), zs (digi length), stock_scan and
    lockstep are compile-time; other numeric parameters are data. key: one PRNG key or one raw key per cluster [C, 2].
    window_start/window_end (None = unbounded) gate digi starts only in stock_scan mode. maxn [C] (None = no end
    time) and lockstep: the v13_52_00 end cap and template indexing (dense_options(pk, cfg) gives both)."""
    return _lib.synth_dense(T, W, n, t_start, keep, tmpl, key, L, zs, precision, noise, min_voltage, adc_conv,
                            pedestal, adc_lo, adc_hi, period=PERIOD, window_start=window_start,
                            window_end=window_end, stock_scan=stock_scan, dtype=dprec.FLOAT, maxn=maxn,
                            lockstep=lockstep)


dense_options = _lib.dense_options   # synth_dense's maxn / lockstep keywords of a pack() result and its cfg


synth_dense._cache_size = _lib.synth_dense._cache_size     # the compile cache of the jitted kernel it calls


def synthesize(chan, time, charge, tdc0_of_chan, cfg=WaveformConfig(), window=(0.0, 1e5), rng_key=None, Q=None,
               L=None, *, stock_scan=False):
    """Same contract as waveform.synthesize (noise from a JAX key; None = no noise).
    stock_scan opts into the stock start gate and nested-loop advance; default output is unchanged.
    """
    pk = pack(chan, time, charge, tdc0_of_chan, cfg, Q, L)
    key = rng_key if rng_key is not None else jax.random.PRNGKey(0)
    wave, adc, starts, last = synth_dense(pk["T"], pk["W"], pk["n"], pk["t_start"], pk["keep"], pk["tmpl"], key,
                                          pk["L"], cfg.samples_zs, cfg.single_pe_precision,
                                          cfg.noise if rng_key is not None else 0.0, cfg.min_voltage,
                                          cfg.adc_conversion, cfg.pedestal, cfg.min_adc, cfg.max_adc,
                                          window_start=window[0] if stock_scan else None,
                                          window_end=window[1] if stock_scan else None, stock_scan=stock_scan,
                                          **dense_options(pk, cfg))
    return to_digis(pk, np.asarray(wave), np.asarray(adc), np.asarray(starts), np.asarray(last), cfg, window)


def to_digis(pk, wave, adc, starts, last, cfg, window):
    """Dense device outputs -> per-digi dict (host), digis outside the digitisation window dropped as stock."""
    return _lib.to_digis(pk, wave, adc, starts, last, cfg, window, period=PERIOD)
