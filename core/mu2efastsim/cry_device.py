"""JAX CRY 1.7 correlated shower sampling and stock Mu2e selection on the device.

The raw-shower sampler (tables on the device, inverse-CDF draws, `raw`) lives in the experiment-neutral package
cryjax (cryjax.device, extracted from this module on 2026-11-18), and so do the stock CosmicCRY projection, the
energy cuts, the over-energy carry and the CosmicTimeOffset (cryjax.projection_device, moved 2026-12-11). This module
keeps the Mu2e part: the Mu2e frame (cosmic_cry.AXES) and boxes (cosmic_cry.CosmicConfig), the device float, and the
fusion of `raw` and `select` in one program (`accepted`). The device float follows mu2efastsim.precision, passed to
cryjax explicitly. Host code parses/uploads pinned PDF tables; it never draws showers for this backend.

Live-time clock: each device batch starts its clock at 0 and the running total is a float64 offset on the host, as in
cryjax.device.DeviceSource, so a float32 device float never accumulates live time across batches. The stock time
column (CosmicTimeOffset in ns plus the shower delay in s, as CosmicCRY forms it) keeps its arithmetic: the delay is
the shower's absolute time minus its clock, with the clock started at the offset in the device float. In float64
this is main's arithmetic exactly, so float64 outputs are bit-identical to the device-scalar clock it replaces.
A target crossing whose line meets none of the world's five faces is dropped and counted (cryjax.projection_device
select, outside_world; receipt outside_world_dropped, over every raw shower drawn), where stock CosmicCRY aborts. The
extracted target floor (-5000 mm) lies below the world floor (-3530 mm), so a shallow line can cross the target only
below the floor and never enter the world: dropping it is exact. The rest of its shower is kept unchanged; a shower
left with no selected particle makes no event, like a target miss. The host CosmicSource does the same.

Model reference: LLNL UCRL-CODE-227323; notices in docs/third-party/cry.txt.
"""
from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from cryjax import device as _device
from cryjax.device import DevicePdf, draw, inverse  # noqa: F401
from cryjax import projection_device as _projection_device
from cryjax.projection_device import intersection  # noqa: F401
from . import cry_tables
from .cosmic_cry import AXES, CosmicSource, MASS
from . import precision as dprec

dprec.register(__name__)

jax.config.update("jax_enable_x64", True)

FLOAT = dprec.FLOAT.name


def _pdf(pdf):
    return _device.pdf_to_device(pdf, FLOAT)


def device_tables(path=None):
    if path is None:      # the Mu2e default location of the sea-level table
        import os
        from pathlib import Path
        path = Path(os.environ.get("CRYDATAPATH", "/opt/cry/data")) / "cosmics_0.data"
    return _device.device_tables(path, dtype=FLOAT, altitude_m=0)


def uniform(key, tag, shape):
    return _device.uniform(key, tag, shape, dprec.FLOAT)


def raw(t, key, before, *, showers, capacity):
    """All raw-shower sampling on device (cryjax.device.raw in the device float)."""
    return _device.raw(t, key, before, showers=showers, capacity=capacity, dtype=FLOAT)


@partial(dprec.jit, static_argnames=("showers", "selected_capacity"))
def select(r, cfg, key, pending, pending_count, *, showers, selected_capacity):
    """Stock selection/grouping of a device raw batch (cryjax.projection_device.select in the Mu2e frame and the
    device float); exposed separately for deterministic parity tests.

    ``r["delay"]`` is the stock time column's shower delay (s); ``r["clocks"]`` are returned as given (batch-local).
    """
    return _projection_device.select(r, cfg, key, pending, pending_count, showers=showers,
                                     selected_capacity=selected_capacity, axes=AXES, dtype=FLOAT)


@partial(dprec.jit, static_argnames=("showers", "capacity", "selected_capacity"))
def accepted(t, cfg, key, before, pending, pending_count, *, showers, capacity, selected_capacity):
    """Sampling and stock selection execute on the same device; no host shower inputs.

    The raw batch's clocks start at 0 and come back batch-local (``clocks``, ``before_next``); the host adds its
    float64 offset. ``before`` (the offset, rounded to the device float) enters only the stock delay ``t - clock``.
    """
    r = raw(t, key, 0.0, showers=showers, capacity=capacity)
    clock = (jnp.asarray(before, dprec.FLOAT) + r["clocks"])[r["shower"]]
    r = dict(r, delay=(clock + r["delay"]) - clock)
    return select(r, cfg, key, pending, pending_count, showers=showers, selected_capacity=selected_capacity)


def _config(config):
    return _projection_device.device_config(config, MASS)


class DeviceCosmicSource(CosmicSource):
    """Device-generated accepted primaries; host buffering is the existing NumPy-chain boundary."""
    def __init__(self, config, seed=1, *, raw_batch=100000, particle_capacity=None, selected_capacity=8192,
                 table=None, require_gpu=True):
        if type(seed) is not int or not 0 <= seed < 2**64 or type(raw_batch) is not int or not 1 <= raw_batch <= 100000:
            raise ValueError("invalid device CRY seed/raw batch")
        if require_gpu and jax.default_backend() != "gpu":
            raise ValueError("on-device CRY requires the GPU backend; CPU is test-only")
        self.capacity = 4*raw_batch if particle_capacity is None else particle_capacity
        if (type(self.capacity) is not int or not 1 <= self.capacity < 2**31
                or type(selected_capacity) is not int or not 1 <= selected_capacity < 2**31):
            raise ValueError("device CRY capacities must be positive integers")
        self.config, self.raw_batch, self.seed = config, raw_batch, seed
        self.selected_capacity = selected_capacity
        start = time.perf_counter()
        self.tables, self.sampling = device_tables(table)
        self.device_config = dprec.dev(_config(config))   # in the device float once: precision.jit casts float64 leaves
        self.key = jax.random.fold_in(jax.random.key(seed & 0xffffffff, impl="threefry2x32"), seed >> 32)
        self.pending_device = dprec.dev(jnp.zeros((selected_capacity, 9)))   # on every call otherwise (same values)
        self.pending_count = jnp.asarray(0)
        self.before = 0.0     # live time (s) at the end of the last device batch: a float64 host offset
        jax.block_until_ready(self.tables)
        self.setup_s = time.perf_counter()-start
        self.raw_offset = self.overenergy_showers = self.accepted_from_overenergy = self.batches = 0
        self.outside_world = 0          # target crossings dropped because their line meets no world face
        self.last_time = self.kernel_wall_s = self.copy_wall_s = 0.0
        self.buffer, self.clocks = pd.DataFrame(), np.empty(0)
        self._rows, self._slots, self._clock_parts, self._pending_events = [], [], [], 0   # batches not yet in buffer
        self.closed = False
        self.failed = False
        self.device = next(iter(self.pending_device.devices()))
        if require_gpu and self.device.platform != "gpu":
            raise ValueError("device CRY arrays were placed on a non-GPU default device")

    def _fill(self):
        if self.closed or self.failed:
            raise RuntimeError("device CRY source is closed or failed")
        started = time.perf_counter()
        key = jax.random.fold_in(self.key, self.batches)
        out = accepted(self.tables, self.device_config, key, np.float64(self.before), self.pending_device,
                       self.pending_count, showers=self.raw_batch, capacity=self.capacity,
                       selected_capacity=self.selected_capacity)
        jax.block_until_ready(out)
        self.kernel_wall_s += time.perf_counter()-started
        started = time.perf_counter()
        host = jax.device_get({k: v for k, v in out.items() if k not in ("pending", "pending_count")})
        self.copy_wall_s += time.perf_counter()-started
        if host["overflow"]:
            self.failed = True
            raise RuntimeError("device CRY pool overflow; entire batch refused, enlarge capacity without resampling")
        if host["invalid_pdf"]:
            self.failed = True
            raise RuntimeError("device CRY reached undefined PDF")
        self.pending_device, self.pending_count = out["pending"], out["pending_count"]
        offset = self.before
        self.before = offset + np.float64(host["before_next"])
        n, events = int(host["row_count"]), int(host["events"])
        self._rows.append(host["rows"][:n])    # NumPy per batch; one frame per generate call (_flush)
        self._slots.append(host["slots"][:n]+len(self.clocks)+self._pending_events)
        self._clock_parts.append(offset + host["clocks"][:events].astype(np.float64))
        self._pending_events += events
        self.raw_offset += self.raw_batch
        self.overenergy_showers += int(host["overenergy"])
        self.accepted_from_overenergy += int(host["carried"])
        self.outside_world += int(host["outside_world"])
        self.batches += 1

    def _available(self):
        """Accepted events filled so far, staged batches included."""
        return len(self.clocks) + self._pending_events

    def _flush(self):
        """Join the filled batches into buffer/clocks (the same rows, slots and dtypes as one frame per batch joined
        one by one): the batches' NumPy rows and slots are concatenated first and become one frame."""
        if not self._rows:
            return
        frame = pd.DataFrame(np.concatenate(self._rows), columns=["pdg", "e", "x", "y", "z", "px", "py", "pz", "t"])
        frame["slot"] = np.concatenate(self._slots)
        self.buffer = pd.concat([self.buffer, frame], ignore_index=True) if len(self.buffer) else frame
        self.clocks = np.concatenate([self.clocks] + self._clock_parts)
        self._rows, self._slots, self._clock_parts, self._pending_events = [], [], [], 0

    def generate(self, count, **kw):
        if self.closed or self.failed:
            raise RuntimeError("device CRY source is closed or failed")
        gen, subruns, receipt = super().generate(count, **kw)     # fills until _available() >= count, then _flush
        receipt.update(generator="jax-cry-1.7", sampling=self.sampling, device=str(self.device),
                       particle_capacity=self.capacity, selected_capacity=self.selected_capacity,
                       device_batches=self.batches, device_setup_s=self.setup_s,
                       device_kernel_wall_s=self.kernel_wall_s, device_copy_wall_s=self.copy_wall_s,
                       live_clock="float64 host offset; device batches start at 0",
                       rng="jax threefry2x32; independent streams by batch/quantity; not art/CLHEP/mt19937")
        return gen, subruns, receipt

    def close(self):
        self.closed = True
        self.tables = self.pending_device = self.device_config = None
