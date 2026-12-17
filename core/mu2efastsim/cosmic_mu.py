"""Single cosmic-ray muons on the device from hepsimkernels.cosmicmu (the EcoMug method: D. Pagano et al., Nucl.
Instrum. Methods A 1014 (2021) 165732), as an alternative to CRY showers behind the CosmicSource interface.

The muons are generated on a half-sphere that encloses the CosmicConfig target box (its base on the box's floor plane,
so every downward line through the box crosses the dome), kept when their line crosses the target box and the world box
and moved to the highest crossing of the world box: the stock CosmicCRY target test and world projection
(cryjax.projection_device.intersection, five faces, no floor), in the Mu2e frame (y up; cosmic_cry.AXES maps the
generator's z-up frame as it maps CRY's). Generation, selection, projection and the compaction of the accepted muons
run in one device program per batch; the host keeps the accepted rows and their clocks (the NumPy-chain boundary, as
cry_device.DeviceCosmicSource).

What differs from CRY: one muon per event (no shower partners, no other species); the sea-level flux of the paper's
eq. 2 (no latitude, altitude or date); momenta from the kinetic-energy cut up to 1000 GeV/c, every muon kept (no
over-energy carry); t is the CosmicTimeOffset alone (one uniform per event in the device float; a single muon has no
shower delay); genid 5 (Mu2e GenId "cosmic"); no counterpart of CRY's 300 m sub-box, so near-horizontal muons are
generated wherever the dome sees them. A target box may reach below the world floor (extracted: target floor
-5000 mm, world floor -3530 mm); a near-horizontal line can then cross the target only below the floor and meet no
world face (the five faces, no floor, are the only way in). Such a line never enters the world and reaches no
simulated material, so dropping it is exact: it is dropped like a target miss and counted in the receipt
(outside_world_dropped, over the generated batches of device_generated_muons muons); the live clock still counts every
generated index. A line that enters through a side face and crosses the target below the floor is kept. Like device
CRY it requires the GPU backend by default (require_gpu=False for tests and CPU runs). Live time: muons cross the dome
at the generator's absolute rate R (Hz, from eq. 2), so the clock of the muon with global generated index g is
(g + 1) / R, a float64 on the host (the expected arrival time; no Poisson spread). horizontal_rate rescales the flux to
a measured rate (Hz through a horizontal 1 m^2 plane over 0-90 degrees and 0.01-1000 GeV/c; cosmicmu.reference_rate() is
eq. 2's own).

A muon's draws depend only on (seed, global index) (cosmicmu.particle_keys), so the same seed gives the same muons in
any batch size.
"""
from dataclasses import asdict
from functools import partial
import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from cryjax.projection_device import intersection
from hepsimkernels import cosmicmu as CM
from hepsimkernels.device import rng as _rng
from . import precision as dprec
from .cosmic_cry import AXES, COLUMNS, MASS
from .cry_receipts import COSMICMU_GENERATOR as GENERATOR

dprec.register(__name__)
jax.config.update("jax_enable_x64", True)

GENID = 5                                   # Mu2e GenId "cosmic"
P_MAX = 1000.0                              # GeV/c
UP = 1                                      # Mu2e y
_T_STREAM = int.from_bytes(b"mu2eTofs", "little")      # keyed stream of the CosmicTimeOffset draw


def dome(config):
    """cosmicmu.HalfSphere (generator frame, mm) enclosing the target box of a CosmicConfig."""
    lo, hi = np.asarray(config.target_min_mm, float), np.asarray(config.target_max_mm, float)
    c = 0.5 * (lo + hi)
    span = hi - lo
    radius = math.sqrt((0.5 * span[0]) ** 2 + (0.5 * span[2]) ** 2 + span[UP] ** 2) * (1 + 1e-6) + 1.0
    base = np.array([c[0], lo[UP], c[2]])                     # Mu2e frame
    center = tuple(float(base[AXES.index(k)]) for k in range(3))   # generator axis k is Mu2e axis AXES.index(k)
    return CM.HalfSphere(radius, center)


def p_min(config):
    """GeV/c at the CosmicConfig kinetic-energy cut (positive; eq. 2 holds above 0.040 GeV/c, about 7.3 MeV, and is an
    extrapolation below)."""
    if not config.min_ke_mev > 0:
        raise ValueError("cosmicmu needs a positive kinetic-energy cut (CosmicConfig.min_ke_mev): the flux of eq. 2 "
                         "diverges in ln p towards p = 0")
    m = MASS[13]
    return math.sqrt((config.min_ke_mev + m) ** 2 - m * m) / 1000.0


def generator(config):
    return CM.Generator(dome(config), p_range=(p_min(config), P_MAX), unit=1e-3)


def _device_config(config, dt):
    as_dev = partial(jnp.asarray, dtype=dt)
    return {"target_lo": as_dev(config.target_min_mm), "target_hi": as_dev(config.target_max_mm),
            "world_lo": as_dev(config.world_min_mm), "world_hi": as_dev(config.world_max_mm),
            "offset_lo": as_dev(config.offset_ns[0]), "offset_hi": as_dev(config.offset_ns[1])}


def batch_rows(gen, cfg, seed, first, n, dt):
    """Muons first .. first + n - 1 of a seed: (rows [n, 9] = pdg, e, x, y, z, px, py, pz, t in the Mu2e frame, mm,
    MeV, ns; global generated index [n]; count; target crossings that meet no world face), the accepted muons first in
    index order. Traceable (n static)."""
    index = first + jnp.arange(n, dtype=jnp.int64)
    keys = CM.particle_keys(seed, index, jnp)
    m = gen.sample(keys, dtype=dt, xp=jnp)
    axes = list(AXES)
    pos = m.position[:, axes]                                  # Mu2e axis i is generator axis AXES[i]
    mom = m.momentum[:, axes] * 1000.0                         # MeV/c
    d = mom / jnp.linalg.norm(mom, axis=1, keepdims=True)
    _, hit = intersection(pos, d, cfg["target_lo"], cfg["target_hi"], UP)
    start, world = intersection(pos, d, cfg["world_lo"], cfg["world_hi"], UP)
    keep = hit & world & m.ok
    p = m.p * 1000.0
    e = jnp.sqrt(p * p + MASS[13] ** 2)
    u = _rng.keyed_uniform(keys, _T_STREAM, jnp.zeros(1, jnp.uint64), dt, jnp)[:, 0]
    t = cfg["offset_lo"] + (cfg["offset_hi"] - cfg["offset_lo"]) * u
    pdg = jnp.where(m.charge > 0, -13, 13).astype(dt)          # mu+ is -13
    rows = jnp.concatenate([pdg[:, None], e[:, None], start, mom, t[:, None]], axis=1)
    order = jnp.nonzero(keep, size=n, fill_value=n)[0]
    take = jnp.minimum(order, n - 1)
    return rows[take], index[take], jnp.sum(keep), jnp.sum(hit & m.ok & ~world)


class CosmicMuSource:
    """Device-generated single muons with the CosmicSource generate() contract (gen rows, subruns, receipt)."""

    def __init__(self, config, seed=1, *, batch=1 << 20, horizontal_rate=None, require_gpu=True):
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be uint64")
        if type(batch) is not int or not 1 <= batch <= 1 << 26:
            raise ValueError("batch must be in [1, 2**26]")
        if require_gpu and jax.default_backend() != "gpu":
            raise ValueError("require_gpu: the default JAX backend is not a GPU")
        started = time.perf_counter()
        self.config, self.seed, self.batch = config, seed, batch
        self.dtype = np.dtype(dprec.FLOAT)
        self.gen = generator(config)
        self.horizontal_rate = None if horizontal_rate is None else float(horizontal_rate)
        self.rate_hz = self.gen.rate(horizontal_rate=self.horizontal_rate)
        cfg = _device_config(config, self.dtype)
        self._run = jax.jit(lambda first: batch_rows(self.gen, cfg, seed, first, batch, self.dtype))
        self.generated = 0                 # muons drawn so far (the next global index)
        self.last_index = -1               # global index of the last muon handed out
        self.buffer, self.index = np.empty((0, 9)), np.empty(0, np.int64)
        self.batches = 0
        self.outside_world = 0             # target crossings dropped because their line meets no world face
        self.kernel_wall_s = self.copy_wall_s = 0.0
        self.setup_s = time.perf_counter() - started
        self.device = str(jax.devices()[0])

    def _fill(self):
        started = time.perf_counter()
        rows, index, count, outside = self._run(self.generated)
        jax.block_until_ready(rows)
        self.kernel_wall_s += time.perf_counter() - started
        started = time.perf_counter()
        count = int(count)
        self.outside_world += int(outside)
        rows, index = np.asarray(rows)[:count], np.asarray(index)[:count]     # whole arrays: no per-count slice
        self.copy_wall_s += time.perf_counter() - started
        self.buffer = np.concatenate([self.buffer, rows.astype(np.float64)])
        self.index = np.concatenate([self.index, index])
        self.generated += self.batch
        self.batches += 1

    def generate(self, count, *, run=1400, subrun=1, first_event=1):
        """(gen DataFrame in cosmic_cry.COLUMNS, subruns DataFrame, receipt) for the next `count` accepted muons."""
        if type(count) is not int or count <= 0:
            raise ValueError("accepted-event count must be a positive integer")
        ids = (run, subrun, first_event)
        if any(type(x) is not int or not 0 <= x < 2**31 for x in ids):
            raise ValueError("event identifiers must be nonnegative int32")
        if first_event < 1 or first_event + count > 2**31:
            raise ValueError("event range overflows int32")
        while len(self.index) < count:
            self._fill()
        rows, index = self.buffer[:count], self.index[:count]
        self.buffer, self.index = self.buffer[count:], self.index[count:]
        live = (index[-1] - self.last_index) / self.rate_hz
        self.last_index = int(index[-1])
        gen = pd.DataFrame(rows, columns=["pdg", "e", "x", "y", "z", "px", "py", "pz", "t"])
        gen["run"], gen["subrun"], gen["event"] = run, subrun, first_event + np.arange(count)
        gen["idx"], gen["genid"] = 0, GENID
        gen = gen[COLUMNS].reset_index(drop=True)
        for c in ("run", "subrun", "event", "idx", "pdg", "genid"):
            gen[c] = gen[c].astype(np.int32)
        subruns = pd.DataFrame({"run": [run], "subrun": [subrun], "livetime": [live], "primaries": [1]})
        receipt = {"generator": GENERATOR, "seed": self.seed, "batch": self.batch, "accepted_events": count,
                   "live_seconds": float(live), "generated_muons": int(self.last_index + 1),
                   "device_generated_muons": int(self.generated), "outside_world_dropped": int(self.outside_world),
                   "event_range": {"run": run, "subrun": subrun, "first_event": first_event,
                                   "last_event": first_event + count - 1},
                   "cosmic_config": asdict(self.config),
                   "cosmic_time_offset": "one uniform per event in the device float; single muon, no shower delay",
                   "flux": "EcoMug paper eq. 2" + ("" if self.horizontal_rate is None
                                                   else f", scaled to {self.horizontal_rate} Hz/m^2 horizontal"),
                   "generation_surface": {"half_sphere_radius_mm": self.gen.shape.radius,
                                          "center_mm_generator_frame": list(self.gen.shape.center),
                                          "p_range_gev": list(self.gen.p_range), "rate_hz": self.rate_hz},
                   "dtype": self.dtype.name, "device": self.device, "device_batches": self.batches,
                   "device_setup_s": self.setup_s, "device_kernel_wall_s": self.kernel_wall_s,
                   "device_copy_wall_s": self.copy_wall_s,
                   "live_clock": "(global index + 1) / rate, float64 on the host",
                   "rng": "hepsimkernels.cosmicmu per-muon SplitMix64 streams keyed by (seed, global index)"}
        return gen, subruns, receipt

    def close(self):
        self._run = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
