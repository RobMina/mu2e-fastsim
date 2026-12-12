"""Batched CRV waveform synthesis and digitisation from SiPM charges: a vectorised port of Offline CRVResponse
CrvWaveformsGenerator (zero-suppressed path) + MakeCrvWaveforms + CrvDigitizer/MakeCrvDigis.

Stock algorithm per SiPM (Offline v13_39_00 = main 2026-10-16; settings CRVResponse/fcl/prolog_v12.fcl):
  1. charges (time, charge) are split into clusters wherever consecutive charges are more than
     singlePEWaveformMaxTime + 4 periods apart; a cluster is skipped if n_charges * max(1PE waveform) < minVoltage
  2. the cluster's waveform starts at the first FEB clock tick (TDC0 + k*12.5 ns) after first charge - 12.5 ns
  3. every charge adds charge/refCharge * singlePE(t_sample - t_charge) to the samples it reaches (1PE template in
     0.5 ns steps, stretched by 1.047, 100 ns long)
  4. Gaussian electronic noise (0.4 mV) on every sample
  5. zero suppression: a 12-sample digi starts at sample i if any of samples i-2..i+2 exceeds minVoltage (27.5 mV),
     the start lies inside the digitisation window, and the scan resumes after the digi
  6. ADC = int16(V * 2300 + 100 + 0.5) clipped to [0, 4095]; startTDC = lrint((start - TDC0) / 12.5)

TDC0 is per FEB and random within one period in the stock chain; here it is an input (taken from the reference digi MC
when validating, drawn when generating). All loops run over the short sample axis or the template; never over charges.

The front end itself lives in scint-fibre-fastsim (scintfibrefastsim.backends.waveform; JAX twin waveform_jax); this
module keeps the Mu2e layer: the Offline single-PE template file, the FEB clock (PERIOD, 4-period cluster gap) and the
names the CRV chain imports.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from scintfibrefastsim.backends import waveform as _lib

from ..geometry import find_counters
from .pulsefit import PERIOD

N_DIGI_PERIODS_GAP = 4


@dataclass(frozen=True)
class WaveformConfig:
    """CrvWaveforms + CrvDigi settings of Offline CRVResponse/fcl/prolog_v12.fcl (extracted: offspill window)."""
    single_pe_file: str = "Offline/CRVResponse/data/singlePEWaveform_v3.txt"
    single_pe_precision: float = 0.5
    single_pe_stretch: float = 1.047
    single_pe_max_time: float = 100.0
    single_pe_reference_charge: float = 2.652e-13
    min_voltage: float = 0.0275
    noise: float = 4.0e-4
    samples_zs: int = 12
    adc_conversion: float = 2300.0
    pedestal: int = 100
    min_adc: int = 0
    max_adc: int = 4095


@lru_cache(maxsize=4)
def single_pe_template(path, precision, stretch, max_time):
    """Port of MakeCrvWaveforms::LoadSinglePEWaveform: the 1PE template resampled to `precision` ns."""
    raw = np.loadtxt(find_counters(path))
    return _lib.resample_template(raw[:, 0], raw[:, 1], precision, stretch, max_time)


def charge_clusters(chan, time, cfg):
    """Cluster id per charge (charges sorted by channel then time, as CrvSiPMCharges stores them)."""
    return _lib.charge_clusters(chan, time, cfg, period=PERIOD, gap_periods=N_DIGI_PERIODS_GAP)


def _template(cfg):
    return single_pe_template(cfg.single_pe_file, cfg.single_pe_precision, cfg.single_pe_stretch,
                              cfg.single_pe_max_time)


def synthesize(chan, time, charge, tdc0_of_chan, cfg=WaveformConfig(), window=(0.0, 1e5), rng=None,
               max_charges=2_000_000):
    """Zero-suppressed digis from SiPM charges, in batches of whole charge clusters (memory ~ 10 x charges per batch).

    chan [Q] channel id per charge (any int label, charges grouped by chan and time-ordered within it), time [Q] ns,
    charge [Q] C, tdc0_of_chan: callable or array mapping chan -> TDC0 time [ns]. rng None = no noise.
    Returns dict: per-digi 'chan', 'start' (ns), 'starttdc', 'volt' [D,12], 'adc' [D,12]; and per-cluster 'cluster_*'.
    """
    return _lib.synthesize(chan, time, charge, tdc0_of_chan, cfg, _template(cfg), period=PERIOD,
                           gap_periods=N_DIGI_PERIODS_GAP, window=window, rng=rng, max_charges=max_charges)
