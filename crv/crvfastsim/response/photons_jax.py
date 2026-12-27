"""JAX twin of photons._substep_photons: the Mu2e layer over scintfibrefastsim.response.arrivals_jax.

The per-(step, SiPM) rows and their per-substep photon numbers come from photons.iter_rows (host, numpy rng: cheap, one
draw per row and photon type). The device kernels live in scint-fibre-fastsim (per chunk of rows padded to a
power-of-two bucket):
  kernel A: expand rows to 0.1 mm substeps, position and time per substep, scintillator / fibre membership, the three
            lookup bins, arrival probability x yield factor, and Binomial(n, p) arrivals per substep and photon type;
  kernel B: one entry per arrival (repeat with a padded total length): the time-delay draw from the bin's cumulative
            weights (the three tables are stacked into one [N, D] int32 array, offset per type) and the arrival time.
Only the arrival total crosses to the host between the kernels (to choose kernel B's bucket).

Precision: the tables and kernels run in the device float of MU2EFS_DEVICE_FLOAT (dprec.FLOAT: float32 by default,
float64 on request; crv/docs/device-precision.md), read when a table is built or a kernel is called; host results are
float64. A table built with photon_float="float32" (runchain --photon-float float32, approximation photon_float) runs
the photon kernels in float32 inside a float64 chain; its arrival times are widened to the device float on the way
out. A table built with photon_stride=M (runchain --photon-stride M, approximation photon_substeps) has kernel A take M
substeps as one at the group centre (scintfibrefastsim arrivals_jax, substep stride). No matmuls (the TF32 trap does
not apply). The v6 tables have zero fibre decay time, which this twin requires.
"""
import numpy as np

import jax

from scintfibrefastsim.response import arrivals_jax as _lib

from . import photons
from mu2efastsim import precision as dprec

dprec.register(__name__)   # JAX creators/samplers here follow MU2EFS_DEVICE_FLOAT

jax.config.update("jax_enable_x64", True)

# Read-only aliases of the library's constants and helpers: the library reads its own, so rebinding these here
# changes only this module's callers (device_crv, resident), not substep_photons / device_photons.
MIN_BUCKET = _lib.MIN_BUCKET
ARRIVAL_SAFETY = _lib.ARRIVAL_SAFETY  # kernel-B buffer = 1.25 x expected arrivals + 8 sigma + 4096; overflow flagged
ROW_KEYS = _lib.ROW_KEYS
_bucket = _lib.bucket
_NB = _lib.StaticDict
_row = _lib.row_value
_find_bin = _lib.find_bin


PHOTON_FLOATS = (None, "float32")   # ChainConfig.photon_float: None = the device float


def photon_dtype(photon_float=None):
    """The photon kernels' float for ChainConfig.photon_float: None -> the device float, "float32" -> float32."""
    if photon_float not in PHOTON_FLOATS:
        raise ValueError(f"photon_float must be one of {PHOTON_FLOATS}, not {photon_float!r}")
    return dprec.FLOAT if photon_float is None else np.dtype(photon_float)


def check_stride(photon_stride=1):
    """ChainConfig.photon_stride: a positive integer; above 1 it needs a scint-fibre-fastsim with the substep stride."""
    if isinstance(photon_stride, bool) or int(photon_stride) != photon_stride or photon_stride < 1:
        raise ValueError(f"photon_stride must be a positive integer, not {photon_stride!r}")
    if photon_stride != 1 and not hasattr(_lib, "kernel_substeps"):
        raise RuntimeError("photon_stride needs scint-fibre-fastsim with the arrivals_jax substep stride")
    return int(photon_stride)


class DeviceTable(_lib.DeviceTable):
    """A v6 lookup table on the device (scintfibrefastsim arrivals_jax.DeviceTable), in the device float or in
    ``photon_dtype(photon_float)``; the kernels called with this table run in its ``dtype``, and with
    ``photon_stride`` M kernel A takes M substeps as one (approximation photon_substeps)."""

    def __init__(self, L, photon_float=None, photon_stride=1):
        if L.fiber_decay_time != 0:
            raise NotImplementedError("photons_jax assumes zero fibre decay time (v6 tables)")
        stride = check_stride(photon_stride)
        if stride == 1:
            super().__init__(L, photon_dtype(photon_float))
        else:
            super().__init__(L, photon_dtype(photon_float), stride=stride)
        self.stride = stride


def kernel_substeps(nsub, stride=1):
    """Kernel A substeps per row (scintfibrefastsim arrivals_jax.kernel_substeps): nsub at stride 1."""
    return np.asarray(nsub) if stride == 1 else _lib.kernel_substeps(nsub, stride)


def _kernel_a(rows, key, edges, prob, SB, nb, const, offsets, binomial="jax", dtype=None, stride=1):
    """Rows (padded) -> per substep: arrivals per type [SB, 3], their table bins [SB, 3], times [SB], row ids [SB].
    binomial: "jax" (default) or "stable" (scintfibrefastsim arrivals_jax.kernel_a). dtype, stride: the table's
    (None: the device float; 1: every substep)."""
    dtype = dprec.FLOAT if dtype is None else dtype
    kw = {} if stride == 1 else {"stride": stride}   # the call as before the options (same compiled program)
    if binomial == "jax":
        return _lib.kernel_a(rows, key, edges, prob, SB, nb, const, offsets, dtype=dtype, **kw)
    return _lib.kernel_a(rows, key, edges, prob, SB, nb, const, offsets, dtype=dtype, binomial=binomial, **kw)


def _kernel_b(narr, gbin, t, ri, key, cum, dsum, AB, dtype=None):
    """One entry per arrival: substep, delay draw, time; plus the validity mask of the padded tail. dtype: as
    _kernel_a."""
    return _lib.kernel_b(narr, gbin, t, ri, key, cum, dsum, AB, dtype=dprec.FLOAT if dtype is None else dtype)


def substep_photons(dt, rows, key, max_sub=1 << 22):
    """JAX equivalent of photons._substep_photons(L, rows, rng): (step index, channel, time) of arriving photons."""
    return _lib.substep_photons(dt, rows, key, max_sub=max_sub)


def make_photons(steps, pdg, geom, cfg, device_tables, deviation, rng, key):
    """JAX twin of photons.make_photons. device_tables: {table name: DeviceTable}; rng (numpy) draws the per-row photon
    numbers, key (JAX) the arrivals and delays."""
    outs = []
    for L, rows in photons.iter_rows(steps, pdg, geom, cfg, {k: v.L for k, v in device_tables.items()}, deviation, rng):
        key, sub = jax.random.split(key)
        outs.append(substep_photons(device_tables[L.name.replace("LookupTable_", "")], rows, sub))
    if not outs:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    return tuple(np.concatenate([o[i] for o in outs]) for i in range(3))


def load_device_tables(cfg, directory=None):
    return {k: DeviceTable(v) for k, v in photons.load_tables(cfg, directory).items()}


def _photons_device(chunk, step, chan, key, edges, prob, cum, dsum, SB, AB, nb, const, offsets):
    """Kernels A and B in one call with a static arrival buffer: (step, channel, time, valid, overflow) on device."""
    return _lib.photons_device(chunk, step, chan, key, edges, prob, cum, dsum, SB, AB, nb, const, offsets,
                               dtype=dprec.FLOAT)


def _photons_device_split(chunk, step, chan, key, edges, prob, cum, dsum, SB, AB, nb, const, offsets):
    """_photons_device as two compiled kernels (no cross-kernel fusion); same keys, so the same photons."""
    return _lib.photons_device_split(chunk, step, chan, key, edges, prob, cum, dsum, SB, AB, nb, const, offsets,
                                     dtype=dprec.FLOAT)


def _use_split():
    """oneAPI (Intel PVC): the fused kernel aborts the SPIR-V compiler (integer of a width other than 8/16/32/64)."""
    from ..reco.coinc_jax import is_oneapi
    return is_oneapi()


def device_photons(dt, rows, key, row_step_offset=0, split=None):
    """Photons of one iter_rows block, left on the device. The arrival buffer comes from the expected count (rows'
    photon numbers x mean arrival probability), not from a host sync. Returns dict of device arrays + overflow flag."""
    return _lib.device_photons(dt, rows, key, row_step_offset, _use_split() if split is None else split)
