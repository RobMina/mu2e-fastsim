"""Free-streaming photon exit from one finite annular foil (lengths in mm).

This is a transparent-foil approximation: no scattering, attenuation, secondary
production, or subsequent-foil transport. It is NOT a complete physical photon
flux prediction. Coordinates match BeamGeometry: axis (axis_x, 0), centre foil_z,
and half-thickness foil_ht. No source-time selection is performed here.

foil_exit (and the face codes) is hep-simkernels' hepsimkernels.geometry.annulus_exit.foil_exit, re-exported here
for every existing import; stock_time_selection (the stock Mu2e detector-step time predicate) stays in beam.
"""
import numpy as np

import mu2efastsim  # noqa: F401,E402  (installs the MU2EFS settings prefix before hepsimkernels)
from hepsimkernels.geometry.annulus_exit import (  # noqa: E402,F401  (foil_exit moved to hep-simkernels)
    INNER_HOLE, INVALID, OUTER_RIM, Z_MINUS, Z_PLUS, foil_exit,
)


def stock_time_selection(t, period=1695):
    """Stock detector-step predicate, NOT a source-time cut (times in ns).

    Use strict fmod(t, period) > 250 OR < 10, including fmod's negative-time
    convention. All finite late times are folded, never discarded by a time cap.
    Nonfinite times return False; period must be a finite positive scalar.
    """
    period = np.asarray(period, dtype=float)
    if period.ndim != 0 or not np.isfinite(period) or period <= 0:
        raise ValueError("period must be a finite positive scalar")
    t = np.asarray(t, dtype=float)
    finite = np.isfinite(t)
    phase = np.fmod(np.where(finite, t, 0.), period)
    return finite & ((phase > 250.) | (phase < 10.))
