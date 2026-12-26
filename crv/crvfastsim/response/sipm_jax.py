"""JAX twin of sipm.simulate: the Mu2e layer over scintfibrefastsim.backends.sipm_pixel_jax.

The per-pixel-stream device model (photon pixels, cross-talk candidates, a scan over (SiPM, pixel) streams and a fixed
point over the active set; see that module) lives in scint-fibre-fastsim. This module binds it to the precision
contract of mu2e-fastsim: every device call runs in the device float of MU2EFS_DEVICE_FLOAT (dprec.FLOAT, read at call
time), and it keeps the Mu2e 41 x 41 pixel grid (NPIX), the stream-table constants the chain and tests read, and the
host fallback to the NumPy port (sipm.simulate). Thermal noise is opt-in; trap afterpulses remain unsupported.
"""
import numpy as np

import jax

from scintfibrefastsim.backends import sipm_pixel_jax as _lib

from . import sipm as SI
from .sipm import NPIX
from mu2efastsim import precision as dprec

dprec.register(__name__)   # JAX creators/samplers here follow MU2EFS_DEVICE_FLOAT

jax.config.update("jax_enable_x64", True)

# Aliases of the library's constants. STREAM_L, LONG_SL and LONG_LL are read here at call time (tests rebind them);
# the others are read-only (device_buckets / long_buckets read the library's own).
GENERATIONS = _lib.GENERATIONS
NP2 = NPIX * NPIX
CT_SAFETY = _lib.CT_SAFETY
STREAM_L = _lib.STREAM_L      # short-table stream length
LONG_SL = _lib.LONG_SL        # first-attempt long table: streams ...
LONG_LL = _lib.LONG_LL        # ... and their length (retried once with measured buckets)
LONG_CELLS_MAX = _lib.LONG_CELLS_MAX
DRAWS = _lib.DRAWS
_bucket = _lib.bucket
MIN_BUCKET = 1 << 12      # default bucket floor (as hepsimkernels.device.shapes.bucket callers use it)
device_buckets = _lib.device_buckets


def device_sipm(*args, **kwargs):
    """scintfibrefastsim sipm_pixel_jax.device_sipm in the device float (same positional and keyword arguments)."""
    return _lib.device_sipm(*args, dtype=dprec.FLOAT, **kwargs)


def long_buckets(r):
    """Long-table shapes (SL, LL) for the measured long streams of a device_sipm result, or None (host path)."""
    return _lib.long_buckets(r, LONG_SL, LONG_LL)


def run_device_sipm(args, cfg, *, pixel_override=None, draws="offset", recovery=True):
    """device_sipm with the default long table, retried once with measured buckets on a stream overflow.
    recovery: False is the library's approximation without recovery (every hit on a fully recovered pixel)."""
    return _lib.run_device_sipm(args, cfg, pixel_override=pixel_override, draws=draws, recovery=recovery,
                                dtype=dprec.FLOAT,
                                tables=(STREAM_L, LONG_SL, LONG_LL),
                                device=lambda *a, **k: device_sipm(*a, **k))   # this module's, read at call time


def _run(args, cfg, **kwargs):
    return run_device_sipm(args, cfg, **kwargs)


def _host_fallback(*args, **kwargs):
    from . import sipm as SI
    return SI.simulate(*args, **kwargs)


def simulate(chan, time, photon, pmap, cfg, rng, key, t_end=1e5, max_photons=1 << 23,
             *, t_start=0.0, thermal_chans=None, recovery=True):
    """JAX equivalent of sipm.simulate, with opt-in thermal noise and no traps.

    thermal_chans must list every eligible channel/event label once, including labels without photons.
    Thermal attempts are generated on the host and share device recovery/cross-talk with optical hits.
    Returns the same dict (host arrays); dark hits and their descendants have photon id -1.
    Chunks that overflow are redone with the numpy port only when thermal_rate is zero.
    recovery: False is the approximation sipm_recovery "off" (scintfibrefastsim sipm_pixel_jax recovery=False: every
    hit on a fully recovered pixel, the same draws); only a cross-talk candidate overflow then reaches the numpy port.
    """
    SI.check_grid(cfg, "sipm_jax")
    return _lib.simulate(chan, time, photon, pmap, cfg, rng, key, t_end, max_photons, t_start=t_start,
                         thermal_chans=thermal_chans, dtype=dprec.FLOAT, host_fallback=_host_fallback, run=_run,
                         recovery=recovery)
