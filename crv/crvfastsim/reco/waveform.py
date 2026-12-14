"""Batched CRV waveform synthesis and digitisation from SiPM charges: a vectorised port of Offline CRVResponse
CrvWaveformsGenerator (zero-suppressed path) + MakeCrvWaveforms + CrvDigitizer/MakeCrvDigis.

Stock algorithm per SiPM (Offline v13_52_00, SimJob MDC2025bj; settings CRVResponse/fcl/prolog_v12.fcl):
  0. the 1PE template (singlePEWaveform_v4.txt: 4000 ns with the undershoot and the AFE ringing) is stretched by 0.983
     about its peak time, scaled by 1.139 and resampled every 0.5 ns up to singlePEWaveformEndTime = 4000 ns; the
     undershoot start U is the time after the last positive sample (the very last sample excluded)
  1. charges (time, charge) are split into clusters wherever consecutive charges are more than
     singlePEWaveformEndTime + 4 periods apart; a cluster is skipped if n_charges * max(1PE waveform) < minVoltage, or
     if the largest number of its charges within any interval of length U (MaxChargesWithinTimeWindow) times
     max(1PE waveform) is below minVoltage
  2. the cluster's waveform starts at the first FEB clock tick (TDC0 + k*12.5 ns) after first charge - 3 periods and
     ends at endTime = last charge + U + (numberSamplesZS + 4) periods: at most floor((endTime - start) / 12.5) + 1
     samples (and at least min(floor((last - first + 4000) / 12.5), that) samples)
  3. every charge adds charge/refCharge * singlePE[i] to the samples it reaches: i is rounded once at the charge's
     first sample and advances by 25 (12.5 ns / 0.5 ns) per sample, up to the template end or endTime
  4. Gaussian electronic noise (0.4 mV) on every sample
  5. zero suppression: a 12-sample digi starts at sample i if any of samples i-2..i+2 exceeds minVoltage (31 mV),
     the start lies inside the digitisation window, and the scan resumes after the digi
  6. ADC = int16(clamp(V * 2300 + 100 + 0.5, 0, 4095)); startTDC = lrint((start - TDC0) / 12.5)

WAVEFORM_V13_41 holds the earlier model (Offline v13_41_00, the reference of the Run 1A W5/W6 and MDC2020 deadtime
validations): singlePEWaveform_v3.txt stretched by 1.047 from t = 0, 100 ns, minVoltage 27.5 mV, a 100 ns + 4 period
cluster gap, the start 1 period before the first charge, no window prefilter and no end time, the template index
rounded at every sample.

TDC0 is per FEB and random within one period in the stock chain; here it is an input (taken from the reference digi MC
when validating, drawn when generating). All loops run over the short sample axis or the template; never over charges.

The front end itself lives in scint-fibre-fastsim (scintfibrefastsim.backends.waveform; JAX twin waveform_jax); this
module keeps the Mu2e layer: the Offline single-PE template files and settings, the FEB clock (PERIOD, 4-period
cluster gap) and the names the CRV chain imports.
"""
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np

from scintfibrefastsim.backends import waveform as _lib

from ..geometry import find_counters
from .pulsefit import PERIOD

N_DIGI_PERIODS_GAP = 4
NO_CAP = _lib.NO_CAP


@dataclass(frozen=True)
class WaveformConfig:
    """CrvWaveforms + CrvDigi settings of Offline CRVResponse/fcl/prolog_v12.fcl (Offline v13_52_00, SimJob
    MDC2025bj; extracted: offspill window). single_pe_max_time is singlePEWaveformEndTime (the template length, the
    cluster gap base and the length estimate). The last fields are the algorithm of the release
    (scintfibrefastsim FrontEndConfig options): template stretched about its peak, waveform start 3 periods before the
    first charge, MaxChargesWithinTimeWindow prefilter, end time at (numberSamplesZS + 4) periods after the undershoot
    start, template index advanced in lock step."""
    single_pe_file: str = "Offline/CRVResponse/data/singlePEWaveform_v4.txt"
    single_pe_precision: float = 0.5
    single_pe_stretch: float = 0.983
    single_pe_max_time: float = 4000.0
    single_pe_reference_charge: float = 2.652e-13
    min_voltage: float = 0.031
    noise: float = 4.0e-4
    samples_zs: int = 12
    adc_conversion: float = 2300.0
    pedestal: int = 100
    min_adc: int = 0
    max_adc: int = 4095
    single_pe_scale: float = 1.139
    template_about_peak: bool = True
    lead_periods: int = 3
    cluster_gap: float | None = None
    window_prefilter: bool = True
    end_cap_samples: int | None = 16          # numberSamplesZS + 4
    template_lockstep: bool = True


# Offline v13_41_00 (singlePEWaveform_v3): the reference release of the Run 1A W5/W6 and MDC2020 deadtime validations
WAVEFORM_V13_41 = WaveformConfig(
    single_pe_file="Offline/CRVResponse/data/singlePEWaveform_v3.txt", single_pe_stretch=1.047,
    single_pe_max_time=100.0, min_voltage=0.0275, single_pe_scale=1.0, template_about_peak=False, lead_periods=1,
    window_prefilter=False, end_cap_samples=None, template_lockstep=False)
WAVEFORM_MODELS = {"v13_52_00": WaveformConfig(), "v13_41_00": WAVEFORM_V13_41}


def template_version(path):
    """Version of a single-PE waveform file as CrvRecoPulsesFinder::checkMCwaveform reads it: singlePEWaveform_vN.txt
    -> N, singlePEWaveform.txt -> 1, anything else -> -1. Version 4 and newer include the AFE ringing."""
    m = re.search(r"singlePEWaveform_v([0-9]+)\.txt$", path)
    if m:
        return int(m.group(1))
    return 1 if re.search(r"singlePEWaveform\.txt$", path) else -1


def has_ringing(cfg):
    """The waveforms of cfg were made with a template that includes the AFE ringing (version 4 and newer)."""
    return template_version(cfg.single_pe_file) >= 4


@lru_cache(maxsize=8)
def single_pe_template(path, precision, stretch, max_time, scale=1.0, about_peak=False):
    """Port of MakeCrvWaveforms::LoadSinglePEWaveform: the 1PE template resampled to `precision` ns. about_peak: the
    v13_52_00 loader (stretch about the peak time, height scale, grid 0..max_time inclusive); else the v13_41_00 one
    (stretch from t = 0, grid up to max_time exclusive, no scale)."""
    raw = np.loadtxt(find_counters(path))
    if about_peak:
        return _lib.resample_template_about_peak(raw[:, 0], raw[:, 1], precision, stretch, scale, max_time)
    out = _lib.resample_template(raw[:, 0], raw[:, 1], precision, stretch, max_time)
    return out if scale == 1.0 else out * scale


def template_args(cfg):
    """single_pe_template's arguments for a WaveformConfig."""
    return (cfg.single_pe_file, cfg.single_pe_precision, cfg.single_pe_stretch, cfg.single_pe_max_time,
            getattr(cfg, "single_pe_scale", 1.0), getattr(cfg, "template_about_peak", False))


def template(cfg):
    """The resampled 1PE template of a WaveformConfig."""
    return single_pe_template(*template_args(cfg))


def undershoot_start(cfg):
    """MakeCrvWaveforms::GetUndershootStartTime of a WaveformConfig [ns]."""
    return _lib.positive_lobe_end(template(cfg), cfg.single_pe_precision)


def charge_clusters(chan, time, cfg):
    """Cluster id per charge (charges sorted by channel then time, as CrvSiPMCharges stores them)."""
    return _lib.charge_clusters(chan, time, cfg, period=PERIOD, gap_periods=N_DIGI_PERIODS_GAP)


def cluster_gap(cfg):
    """The charge-cluster gap [ns]: singlePEWaveformEndTime (MaxTime) + 4 periods."""
    return _lib.cluster_gap(cfg, PERIOD, N_DIGI_PERIODS_GAP)


def cluster_layout(chan, time, tdc0_of_chan, cfg):
    """Per-cluster quantities (scintfibrefastsim waveform.cluster_layout at the FEB clock): cid, first, last, n, keep,
    chan, tdc0, t_start, est, maxn, need."""
    return _lib.cluster_layout(chan, time, tdc0_of_chan, cfg, template(cfg), period=PERIOD,
                               gap_periods=N_DIGI_PERIODS_GAP)


adc_counts = _lib.adc_counts   # ADC = int16(clamp(V * adc_conversion + pedestal + 0.5)), clamped before the narrowing


def _template(cfg):
    return template(cfg)


# charge-sample entries per synthesize batch: 2,000,000 charges at the 10-sample reach of the 100 ns v3 template, the
# batch size of the v13_41_00 model (unchanged there)
MAX_CHARGE_SAMPLES = 20_000_000


def charge_reach(cfg):
    """The most samples one charge reaches: ceil(singlePEWaveformMaxTime / period) + 2 (10 for the 100 ns v3 template,
    322 for the 4000 ns v4 template of Offline v13_52_00, SimJob MDC2025bj)."""
    return int(np.ceil(cfg.single_pe_max_time / PERIOD)) + 2


def synthesize(chan, time, charge, tdc0_of_chan, cfg=WaveformConfig(), window=(0.0, 1e5), rng=None,
               max_charges=None):
    """Zero-suppressed digis from SiPM charges, in batches of whole charge clusters.

    Memory per batch ~ charges x charge_reach(cfg) scatter entries (each charge adds to every sample its template
    reaches, up to the end cap) plus clusters x the batch's longest waveform for the dense waveforms. max_charges None
    (the default): MAX_CHARGE_SAMPLES // charge_reach(cfg) charges per batch, which bounds the first term (2,000,000 for
    the v3 template, ~62,000 for v4). The second term is not bounded by the batching: with the v4 cluster gap
    (4050 ns) on-spill clusters need well over a hundred samples and off-spill clusters chain over microseconds
    (hundreds of samples).

    chan [Q] channel id per charge (any int label, charges grouped by chan and time-ordered within it), time [Q] ns,
    charge [Q] C, tdc0_of_chan: callable or array mapping chan -> TDC0 time [ns]. rng None = no noise.
    Returns dict: per-digi 'chan', 'start' (ns), 'starttdc', 'volt' [D,12], 'adc' [D,12]; and per-cluster 'cluster_*'.
    """
    return _lib.synthesize(chan, time, charge, tdc0_of_chan, cfg, _template(cfg), period=PERIOD,
                           gap_periods=N_DIGI_PERIODS_GAP, window=window, rng=rng,
                           max_charges=max_charges or max(1, MAX_CHARGE_SAMPLES // charge_reach(cfg)))
