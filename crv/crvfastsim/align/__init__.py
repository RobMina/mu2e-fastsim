"""Differentiable CRV alignment forward: the bar geometry as a JAX function of alignment parameters
(``bars``), the chords of measured lines through the moved bars (``chords``), and the expected response on those
chords (``expected``), and the per-SiPM hit-pattern likelihood of the lines with their offsets profiled (``pattern``), and the fit
from lines and pulses with its closure harness (``closure``).
Shared by the alignment fits and the K-series response-calibration fits.
"""
