"""Noise pulses for the direct path: reco pulses with no SiPM charge behind them (dark counts, crosstalk, electronics).

The model lives in scintfibrefastsim.backends.noise; this module keeps the CRV names. A stock waveform is called a
noise waveform when none of its pulses has a pulse on another SiPM of the same counter (4 SiPMs per counter) within
PARTNER_NS (signal light reaches both ends / both SiPMs of an end; a lone pulse does not), optionally also none in
another layer of the same sector. The model, fitted on data, generates noise waveforms per event (negative-binomial
count, per-channel rates, first-pulse time histogram, resampled data pulse lists). An MC reference can be subtracted:
its isolated waveforms are signal (MC noise makes no pulses), so the data rate minus the MC rate per channel is the
rate the direct path has to add. All of it is a tunable model, not a fixed truth.
"""
from scintfibrefastsim.backends.noise import (  # noqa: F401  (the CRV names)
    N_MODELLED,
    PARTNER_NS,
    T_BINS,
    NoiseConfig,
    NoiseModel,
    noise_waveforms,
    partner_flag,
)
