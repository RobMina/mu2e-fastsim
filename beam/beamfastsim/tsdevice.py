"""Opt-in device (JAX) TS transport, joined to the DS transport and stopping in one process.

TS entrance states (x, p, t, pdg) -> TS transport -> DS entrance plane -> DS transport -> stopping-target stops,
with every stage on the device and the per-lane state resident between stages. Nothing imports this module from
the default chains; the NumPy route (`tstransport`) is unchanged.

The TS stage follows `tstransport` (same geometry tables, field bank, material caps, Urban loss, cumulative
Highland scattering, pion decay, fates) with these device simplifications, all inside one step:
  * the material-cap step shortening runs while any lane is over a cap, at most SHRINK_ROUNDS rounds (halving
    after 5, as tstransport); a lane still over a cap ends as `unconverged`, counted, never silently accepted;
  * at most MATERIAL_SLOTS materials (the largest columns of the step) are sampled per step;
  * the DS-plane crossing fraction comes from Newton iterations on the Hermite arc, then one RK4 step of that
    length snapped onto the plane, not bisection;
  * wall exits are detected on the quarter-step points of the cubic Hermite arc through the step's endpoints and
    directions, not extra RK4 probes; a lane that leaves the envelopes ends as `wall`, or `upstream` when the
    first outside point is upstream of the TS1 entrance plane on the production-solenoid side;
  * random numbers come from jax.random, so a seed is not the NumPy route's seed: compare statistically.
Approximation W1 ts_vacuum_step (Settings.vacuum_step_mm / --vacuum-step, Settings.vacuum_turn_cap /
--vacuum-turn-cap): where a long trial step's chord crosses no material, stays inside the envelope and does not reach
the DS plane, the lane takes it instead of the step_mm step. Default level `long`: up to 20 mm, capped so the arc's
sagitta stays below 0.25 mm and it turns at most 0.1 rad. Level `sagitta` drops the turning cap; level `fixed` (vacuum
step 0) takes the step_mm step everywhere. Mu2e stock's Geant4 also limits vacuum steps to 20 mm (bfieldMaxStep), but integrates each
in chords of at most 0.01 mm sagitta (deltaChord) at relative error 1e-5, so the long steps are looser than stock;
the fixed 2.5 mm step is the closer one.
Approximation W1 ts_material_step (Settings.material_step_mm / --material-step): a step through material is shortened
until it holds at most this much material (default level `fine`, 0.25 mm, as tstransport; level `coarse`, 1 mm); the
cap at 5 % of the kinetic energy lost in a step (Settings.loss_fraction) applies at both levels.
Approximation W1 ts_eloss_dtype (TSDEV_ELOSS_DTYPE / --eloss-dtype, see ELOSS_DTYPE): level `float32` samples the TS
energy loss in float32 inside a float64 chain; default level `chain` samples in the chain's dtype.
The DS stage is `transport.make_stepper` unchanged; DS-entrance muons keep their remaining proper lifetime.
Charged pions reaching the DS plane are counted, not transported (the DS stepper is muon-only).

CLI (one process; three passes with the shared warm-rate timer when --bench is given):
  python3 -m beamfastsim.tsdevice --reference reference.npz --gdml ts.gdml --field-config CFG \
      --offline-root ROOT --maps MAPS --ds-geom Offline/Mu2eG4/geom/geom_run1_a.txt --ds-map DSMap.header \
      --out chain.npz [--arm fast|stock-ds|saved-ts --saved fast.npz] [--pool LANES]
Several --reference files stream through one resident pass (stream_chain): the lane pool refills from the next
file, so compilation and the slow-lane tail are paid once per job.
Precision: --dtype float64 (default) or float32. A chain builds and runs in precision_scope(dtype), which turns JAX
x64 off for a float32 chain on the current thread only; the process keeps x64 on, as the hepsimkernels precision
contract requires of every other stage.
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from mu2efastsim import decays_jax, ehelix, eloss, eloss_jax, muon_corrections as MUC
from hepsimkernels import ehelix_jax as HJ, field_jax as FJ, transport_jax as TJ
from hepsimkernels.device import lanes, rng as hsk_rng

from . import geometry as dsgeometry, simpleconfig, transport as dst, tsphysics as phys
from .tstransport import FATES as TS_FATES

jax.config.update("jax_enable_x64", True)

FATES = TS_FATES + ("unconverged",)
LIVE, DS, RANGEOUT, MU_DECAY, WALL, UPSTREAM, PATH_LIMIT, FIELD_MISSING, UNCONVERGED = range(len(FATES))
SHRINK_ROUNDS = 64     # material-cap shortening rounds per step at most (tstransport: halving after 5)
MATERIAL_SLOTS = int(os.environ.get("TSDEV_MATERIAL_SLOTS", 2))  # materials sampled per step (largest first)
# Compile-size / launch-count trade-offs (no physics effect): TS steps per device loop iteration, unrolled loss
# sampling loops, smallest lane bucket after the inputs are exhausted (= pool: one compiled shape).
STEPS_PER_ITERATION = int(os.environ.get("TSDEV_STEPS_PER_ITERATION", 1))
UNROLL_LOSS = os.environ.get("TSDEV_UNROLL_LOSS", "1") == "1"
# Approximation, off by default: TSDEV_ELOSS_DTYPE=float32 runs the TS energy-loss sampler in float32 inside a float64
# chain: its draws, its own mean loss (the centre of the fluctuations) and the Gauss/Gamma/Urban branches. The
# sampler's ionisation accumulator and final combination stay float64 (its zero start is the chain's dtype), and so do
# the tsdevice mean loss (used only as the fallback for a sample above the kinetic energy), the kicks, the decays, the
# DS stage and the transport; the loss is cast back to float64. "default" samples in the chain's dtype; in a float32
# chain (x64 off) float32 changes nothing.
ELOSS_DTYPE = os.environ.get("TSDEV_ELOSS_DTYPE", "default")
MIN_BUCKET = int(os.environ["TSDEV_MIN_BUCKET"]) if os.environ.get("TSDEV_MIN_BUCKET") else None
# smallest gathered sub-batch of the step's shortening cascade and DS-plane re-measure (below it every lane runs the
# round); "" picks it per backend, as the bucket floor
GATHER_FLOOR = int(os.environ["TSDEV_GATHER_FLOOR"]) if os.environ.get("TSDEV_GATHER_FLOOR") else None
CPU_MIN_BUCKET, GPU_MIN_BUCKET, CPU_GATHER_FLOOR, GPU_GATHER_FLOOR = 16, 1024, 16, 256


def _on_cpu():
    return jax.default_backend() == "cpu"


def ts_library_level(ts_library=None, ts_default=True, platform=None):
    """The TS stage of the W1 chain (approximation ts_transport_library): "library" or "transport". ts_library: the
    level's argument, "transport" or "library" (tslib.LIBRARY), None at the default level platform, which draws from
    the library on a CPU device when the TS settings are the defaults the library was trained with (ts_default) and
    transports otherwise. platform: a JAX platform name (default: that of the backend). Level library with TS
    settings other than the defaults is refused: the library replaces the TS stage and was trained with them."""
    if ts_library not in (None, "transport", "library"):
        raise ValueError(f"ts_library: 'transport' or 'library', not {ts_library!r}")
    if ts_library == "library" and not ts_default:
        raise ValueError("ts_transport_library=library replaces the TS stage, so it takes the default TS settings "
                         "only (ts_vacuum_step, ts_material_step, ts_eloss_dtype and the TS step)")
    if ts_library is not None:
        return ts_library
    cpu = _on_cpu() if platform is None else platform == "cpu"
    return "library" if cpu and ts_default else "transport"


_W1_CPU_DS_STEP = {}


def w1_cpu_ds_step(ds_geom_file, ds_offline_root):
    """The DS step of the W1 chain with the library TS on a CPU device (approximation ds_step, level platform):
    transport.b3_ds_step on a CPU for the DS geometry, so a target with a foil gap below 10 mm keeps 5 mm."""
    key = (str(ds_geom_file), str(ds_offline_root))
    if key not in _W1_CPU_DS_STEP:
        _W1_CPU_DS_STEP[key] = dst.b3_ds_step("cpu", dsgeometry.from_offline(ds_geom_file, ds_offline_root))
    return _W1_CPU_DS_STEP[key]


def default_min_bucket():
    """TS lane-bucket floor once the inputs are exhausted: TSDEV_MIN_BUCKET, else 1024 on a GPU (an iteration costs
    about the same at any lane count, so fewer compiled shapes win) and 16 on a CPU (the cost is per lane, so the
    slow-lane tail should run in small buckets). Only the lane layout changes, not the per-lane physics."""
    return MIN_BUCKET if MIN_BUCKET is not None else (CPU_MIN_BUCKET if _on_cpu() else GPU_MIN_BUCKET)


def gather_floor():
    """Gathered sub-batch floor of the step (TSDEV_GATHER_FLOOR, else 256 on a GPU and 16 on a CPU)."""
    return GATHER_FLOOR if GATHER_FLOOR is not None else (CPU_GATHER_FLOOR if _on_cpu() else GPU_GATHER_FLOOR)


# The CPU defaults of dedx_fraction, ts_chunk and default_pool (with ds_gather) change the lane layout only. Every
# particle draws from its own key and step count, so float64 results agree with the GPU layout to rounding; in float32,
# XLA's shape-dependent rounding moves single lanes' step counts, and the samples agree statistically (stop fraction,
# foil profile, stop radius, stop-time quantiles), as the approximations are judged.
def dedx_fraction():
    """Fraction of the lanes in the gathered dE/dx bucket (TSDEV_DEDX_FRACTION, else 0.5 on a CPU and 0 on a GPU)."""
    return DEDX_FRACTION if DEDX_FRACTION is not None else (CPU_DEDX_FRACTION if _on_cpu() else GPU_DEDX_FRACTION)


def ts_chunk():
    """TS steps per resident chunk (TSDEV_TS_CHUNK, else 64 on a CPU and 256 on a GPU)."""
    return TS_CHUNK if TS_CHUNK is not None else (CPU_TS_CHUNK if _on_cpu() else GPU_TS_CHUNK)


def default_pool():
    """TS lanes in flight when load_chain gets none (TSDEV_POOL, read at the call as the bench cache key is, else 2048
    on a CPU and every input on a GPU)."""
    v = os.environ.get("TSDEV_POOL")
    return int(v) if v else (CPU_POOL if _on_cpu() else None)
# Material-cap shortening cascade: per level, the lanes still over a cap gathered into at most this fraction of the
# batch (every lane as the fallback); the last level runs the remaining rounds. "" runs every round on every lane.
SHRINK_MARGIN_F32 = 1e-2
# float64 shortening margin below a material cap. 1e-3 by default (user-approved 2026-11-13 after validation): with
# the earlier 1e-6 (as tstransport) most once-shortened float64 steps still landed a rounding above the cap and took
# further rounds (19 % of the lanes at the second cascade level, against 0.8 % with 1e-3). A capped step is 0.1 %
# shorter; stops, stage counts, stop shapes and the material path agree with 1e-6 (16 held-out seeds). The earlier
# behaviour: TSDEV_SHRINK_MARGIN_F64=1e-6 with TSDEV_SHRINK_LEVELS=0.3,0.25,0.00390625.
SHRINK_MARGIN_F64 = float(os.environ.get("TSDEV_SHRINK_MARGIN_F64", 1e-3))
CROSS_FRACTION = float(os.environ.get("TSDEV_CROSS_FRACTION", 1 / 64))   # DS-plane lanes re-measured per step
# lanes whose step chord has material run the material slots (energy loss, scattering) in a gathered bucket of this
# fraction of the lanes (in-material lanes beyond it wait a step); 0 runs them on every lane. Every particle draws from
# its own key and step count (particle_keys), so the bucket and its waits change no particle's random numbers.
MATERIAL_FRACTION = float(os.environ.get("TSDEV_MATERIAL_FRACTION", 0.5))
# dE/dx of every material (the step caps' mean loss) only on the lanes whose step chord has material, gathered into a
# bucket of this fraction of the lanes when they fit (every lane otherwise, so no lane waits); 0 (default) computes it
# on every lane. A lane without material has a zero column sum, so its caps never read its dE/dx: per-lane results are
# those of the every-lane path. Unset: 0.5 on a CPU (the cost is per lane), 0 on a GPU.
DEDX_FRACTION = float(os.environ["TSDEV_DEDX_FRACTION"]) if os.environ.get("TSDEV_DEDX_FRACTION") else None
CPU_DEDX_FRACTION, GPU_DEDX_FRACTION = 0.5, 0.0
# the field at a step's end point (evaluated for its coverage check) is kept in the state and read as the next step's
# start field instead of evaluating the same point again; a lane whose state holds none (a fresh or refilled lane)
# makes that step evaluate every lane. The same point gives the same field up to XLA's rounding in the two contexts
# (float64 agrees to rounding; in float32 a rounding difference can change a lane's step count and so its draws).
# Opt-in until measured on the production field (1 turns it on).
FIELD_REUSE = os.environ.get("TSDEV_FIELD_REUSE", "0") == "1"
# Exact, off by default: TSDEV_THREEFRY_UNROLL=1 lowers jax.random's threefry hash unrolled on XLA:CPU, as JAX does on
# a GPU (hepsimkernels.device.rng.unrolled_threefry_on_cpu): the same uint32 arithmetic, so the same draws, without the
# host-driven five-round loop JAX's CPU lowering runs per hash (~240 such loops and ~1,300 copies per TS step, mostly
# the Urban sampler's Gamma and Poisson rounds). Process-wide, for computations lowered after the switch; set at
# import. Opt-in until timed (1 turns it on).
THREEFRY_UNROLL = os.environ.get("TSDEV_THREEFRY_UNROLL", "0") == "1"


def unrolled_threefry(enable=True):
    """Switch jax.random's threefry lowering on XLA:CPU to the unrolled form (enable) or back to JAX's rolled one, for
    computations lowered after the call (jax.clear_caches() drops those already compiled). True when set, False when
    this JAX has no such lowering rules (nothing changed). No effect on a GPU run."""
    return hsk_rng.unrolled_threefry_on_cpu(enable)


if THREEFRY_UNROLL:
    unrolled_threefry(True)
# with the vacuum step on: the long vacuum trial runs first on every lane, and the step_mm step and its columns only on
# the live lanes the trial rejects, gathered into a bucket of this fraction of the lanes when they fit (every lane
# otherwise, so no lane waits); 0 (default) runs both on every lane. Per-lane arithmetic is that of the every-lane
# path up to XLA's shape-dependent rounding (float64 agrees to rounding; float32 can move single lanes).
VACUUM_FIRST = float(os.environ.get("TSDEV_VACUUM_FIRST", 0.0))
# TS steps per resident chunk (refill and compaction between): TSDEV_TS_CHUNK, else 64 on a CPU (finished lanes leave
# the per-lane cost sooner) and 256 on a GPU (fewer host round trips)
TS_CHUNK = int(os.environ["TSDEV_TS_CHUNK"]) if os.environ.get("TSDEV_TS_CHUNK") else None
CPU_TS_CHUNK, GPU_TS_CHUNK = 64, 256
# TS lanes in flight for load_chain and the bench hooks (default_pool): TSDEV_POOL, else 2048 on a CPU (smaller
# buckets once the lanes thin out) and every input on a GPU
CPU_POOL = 2048
# generic (non-tube) solids: the lanes whose chord box meets the box of any of them compute their interval lengths
# in a gathered bucket of this fraction of the lanes (every lane when more are candidates); 0 computes every lane
SOLID_FRACTION = float(os.environ.get("TSDEV_SOLID_FRACTION", 0.25))
# The step layout of the drain tail: once the live lanes fit TAIL_LANES, a step is bound by its number of kernels, not
# by its lanes, so the gathered buckets that pay off at full pool (generic-solid candidates, the DS-plane step) cost
# more than they save there. Those chunks run with tail_layout() instead; TSDEV_TAIL_LANES=0 keeps one layout
# throughout. Per-lane arithmetic is that of the every-lane path and the random numbers drawn are the same (full chain
# bit-identical on both Run 1A cohorts in float64).
TAIL_LANES = int(os.environ.get("TSDEV_TAIL_LANES", 8192))


class Layout(NamedTuple):
    """Gathered-bucket fractions of a step; None keeps the module default (SOLID_FRACTION, CROSS_FRACTION)."""
    solid_fraction: object = None
    cross_fraction: object = None


def tail_layout():
    """The drain-tail layout: generic-solid lengths on every lane, both dtypes (per step at 2,048 / 8,192 live lanes on
    an A100-80: float32 -12 % / -9 %, float64 -8 % / -4 %). The DS-plane step on every lane as well would save another
    5 % per float32 tail step but changes float32 results beyond rounding (the every-lane plane step rounds
    differently), so it stays gathered."""
    return Layout(0.0, None)
# material-cap shortening cascade: bucket fraction per level (one round each, the last level runs the remaining
# rounds). Sized from the measured pending share per level over full passes (with at least 1.3x margin): level 0
# about 23 % of the lanes; level 1 under 1 % (in float64 since the 1e-3 margin; with 1e-6 it was about 19 %, hence
# its earlier (0.3, 0.25, 1/256)); the last level under 0.4 %. A pending lane beyond a bucket waits a step.
# With the vacuum step (ts_vacuum_step long or sagitta) level 0 pends more lanes (a CPU census: 30 % on average,
# 50 % at the 99th percentile, 5 % of the lane-steps waiting), but on the GPU the 0.3 bucket stayed 4 % faster than a
# 0.5 bucket that removes the waits, so the levels are the same.
# TSDEV_SHRINK_LEVELS overrides both ("" runs every round on every lane).
SHRINK_LEVELS_F32 = SHRINK_LEVELS_F64 = (0.3, 0.015625, 0.00390625)
_SHRINK_ENV = os.environ.get("TSDEV_SHRINK_LEVELS")
SHRINK_LEVELS = None if _SHRINK_ENV is None else tuple(float(v) for v in _SHRINK_ENV.split(",") if v)


def shrink_levels():
    """The cascade levels in effect: TSDEV_SHRINK_LEVELS (or a value set on SHRINK_LEVELS), else per dtype."""
    if SHRINK_LEVELS is not None:
        return SHRINK_LEVELS
    return SHRINK_LEVELS_F64 if jax.config.jax_enable_x64 else SHRINK_LEVELS_F32
PLANE_TOL_F32 = 1e-2   # mm; float32 rounding of Mu2e coordinates near z = 4179 mm is ~5e-4 mm


def _check_dtype(dtype):
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    return dtype


def precision_scope(dtype):
    """Context in which a chain of this dtype builds its device tables and runs: JAX x64 on for float64, off for
    float32, for the current thread only (jax.enable_x64; the setting is part of the jit cache key). The float32
    chain is written for x64-off defaults throughout (array creators without a dtype, int32 indices, the DS stepper
    `transport`, whose jnp.float64 becomes float32), so the scope keeps its arithmetic exactly as the former
    process-wide switch did, while the process flag stays on: the hepsimkernels precision contract (x64 on in both
    modes) holds for every other stage in the same process."""
    return jax.enable_x64(_check_dtype(dtype) == "float64")


_INF = jnp.inf


# ---------------------------------------------------------------- geometry (tsgeometry.Geometry -> jnp)

from hepsimkernels import csg_jax  # noqa: E402  (the exact CSG navigator's device twin)


class DeviceGeometry(csg_jax.DeviceNavigator):
    """Device twin of a tsgeometry.Geometry: inside(x) and columns(x0, x1) -> (N, M) mm per material
    (hepsimkernels.csg_jax.DeviceNavigator), plus the materials' X0 and loss constants and the TS planes. The
    generic-solid bucket defaults to SOLID_FRACTION and the gather floor to gather_floor()."""

    def __init__(self, geometry):
        super().__init__(geometry)
        self.materials = [geometry.materials[k] for k in self.names]
        self.x0 = np.array([m.x0_mm if hasattr(m, "x0_mm") else eloss.radiation_length_mm(m)
                            for m in self.materials])
        self.consts = [eloss_jax.consts(m) for m in self.materials]
        self.z_start, self.z_end = float(geometry.z_start), float(geometry.z_end)

    def columns(self, x0, x1, solid_fraction=None):
        """(N, M) straight-chord material lengths: analytic for the plain tubes, sort-free intervals otherwise.
        solid_fraction: the generic-solid candidate bucket (None: SOLID_FRACTION; 0: every lane)."""
        return self.columns_d(x0, x1 - x0, solid_fraction)

    def columns_d(self, x0, delta, solid_fraction=None):
        """columns() of the chord from x0 along the increment delta (exact in float32, where x1 - x0 is not)."""
        sf = SOLID_FRACTION if solid_fraction is None else solid_fraction
        return super().columns_d(x0, delta, sf, gather_floor())


# ---------------------------------------------------------------- field bank (tsfield.FieldBank -> jnp)

class DeviceField(FJ.FieldBank):
    """The TS/DS field bank on the device: hepsimkernels.field_jax.FieldBank (first containing map, the G4BL y
    reflection, coverage) read from a Mu2e field config."""

    @classmethod
    def from_config(cls, config, offline_root, maps_dir):
        params = simpleconfig.read(str(config), str(offline_root))
        names = params["bfield.innerMaps"] + params["bfield.outerMaps"]
        return cls.from_g4bl([Path(maps_dir) / Path(n).name for n in names], params["bfield.scaleFactor"])


# ---------------------------------------------------------------- TS stepper

class TSState(NamedTuple):
    x: object
    p: object
    t: object
    pdg: object
    fate: object
    path: object
    remaining: object
    decayed: object
    steps: object
    hist: object        # (N, M) cumulative x/X0 per material
    mpath: object
    waits: object       # steps the lane was deferred (a gather bucket was full); its physics is unchanged
    key: object         # (N, 2) uint32: the particle's own random key; step k draws from fold_in(key, steps = k)
    b: object = None    # (N, 3) field at x after the last step (FIELD_REUSE)
    bflag: object = None  # (N,) int8: 0 b not set, 1 b set and x covered, 2 b set and x not covered


# Per-particle random keys: every random number of a TS step (material losses and kicks, pion decay) comes from
# fold_in(the particle's key, its step count), and its lifetime from its key, so the lane layout (pool size, refill
# order, compaction buckets, gathered material/shortening buckets and the waits they cause) changes no particle's draws.
TS_KEY_TAG = 0x75D5
# tags folded into a step's key (loss 2*slot, kick 2*slot + 1, decay 64); the lifetime is folded into the particle's
# key with a tag no step count reaches, so it never shares a key with a step's draws
_DRAW_LOSS, _DRAW_KICK, _DRAW_DECAY = 0, 1, 64
_DRAW_LIFE = 0x7FFFFFF0


# Draw trace, for tests and diagnostics: when set (before the step is traced) to
# f(draw_keys, stepped, particle_keys, steps, path, decayed), every step calls it with each lane's draw key for that
# step (fold_in(particle key, steps)), whether the lane executed the step (and so consumed draws from that key), and
# the lane's particle key, step count, path and decayed flag after the step (only these, so the host copy per step
# stays small). None in production: nothing is traced.
DRAW_TRACE = None


def particle_keys(key, n):
    """Keys of particles 0..n-1 (the input index): fold_in(fold_in(key, TS_KEY_TAG), index)."""
    root = jax.random.fold_in(key, TS_KEY_TAG)
    return jax.vmap(lambda i: jax.random.fold_in(root, i))(jnp.arange(n, dtype=jnp.uint32))


def _sub(keys, tag):
    return jax.vmap(lambda k: jax.random.fold_in(k, tag))(keys)


class Settings(NamedTuple):
    step_mm: float = 2.5
    max_path_mm: float = 100000.0
    max_steps: int = 20000     # step cap, both dtypes (fate path_limit): bounds the slow-lane tail; on the Run 1A
                               # held-out cohort DS-reaching lanes need at most 13,480 steps
    material_step_mm: float = 0.25    # approximation W1 ts_material_step: 0.25 (fine, default), 1.0 (coarse)
    loss_fraction: float = 0.05
    # approximation W1 ts_vacuum_step: a step of up to this length (0: off, level `fixed`) where its chord crosses
    # no material, stays inside the envelope and does not reach the DS plane, else the step_mm step; the step is
    # capped so the arc's sagitta stays below vacuum_chord_mm (0.25 mm; stock deltaChord is 0.01 mm) and, when
    # vacuum_turn_cap > 0 (level `long`, the default), at that many radians of turning (0: level `sagitta`)
    vacuum_step_mm: float = 20.0
    vacuum_chord_mm: float = 0.25
    vacuum_turn_cap: float = 0.1


def _fdt():
    """The device float dtype: float64 with JAX x64 on, float32 with it off (inside precision_scope("float32"))."""
    return jnp.zeros(()).dtype


def _mass(pdg):
    return jnp.where(jnp.abs(pdg) == 211, phys.MPI, phys.MMU)


def _charge(pdg):
    return jnp.where(jnp.abs(pdg) == 211, jnp.sign(pdg), -jnp.sign(pdg)).astype(_fdt())


def _lifetime(pdg):
    return jnp.where(jnp.abs(pdg) == 211, phys.TAU_PI_NS, phys.TAU_MU_NS)


def _hermite(x0, u0, x1, u1, h, f):
    f2, f3 = f * f, f * f * f
    return ((2 * f3 - 3 * f2 + 1) * x0 + (f3 - 2 * f2 + f) * h[:, None] * u0
            + (-2 * f3 + 3 * f2) * x1 + (f3 - f2) * h[:, None] * u1)


def _first_round(field, geom, x0, u, kq, b0, live, h, xn, un, ok, cols, sc, it=0, margin=1e-6, relative=False,
                 solid_fraction=None):
    """One round of the material-cap shortening (the shrink loop body at round `it`). relative: xn holds the
    increment from x0 (float32). solid_fraction: as DeviceGeometry.columns."""
    changed = live & (sc < 1)
    shrink = sc * (1 - margin)
    h = jnp.where(changed, h * jnp.where(it >= 5, jnp.minimum(0.5, shrink), shrink), h)
    xn2, un2, ok2 = HJ.rk4(field, x0, u, kq, h, b0, relative)
    pick = changed[:, None]
    kw = {} if solid_fraction is None else {"solid_fraction": solid_fraction}
    c2 = geom.columns_d(x0, xn2, **kw) if relative else geom.columns(x0, xn2, **kw)
    return (h, jnp.where(pick, xn2, xn), jnp.where(pick, un2, un), jnp.where(changed, ok2, ok),
            jnp.where(pick, c2, cols), None)


def _loss_dtype(mode=None):
    """The TS energy-loss sampling dtype of `mode` (ELOSS_DTYPE when None): float32, or None for the chain's dtype;
    any other value is refused."""
    mode = ELOSS_DTYPE if mode is None else mode
    if mode not in ("default", "float32"):
        raise ValueError(f"TSDEV_ELOSS_DTYPE must be default or float32, not {mode!r}")
    return jnp.float32 if mode == "float32" else None


def make_ts_step(field, geom, s, layout=Layout(), eloss_dtype=None):
    """One TS step for every lane (finished lanes are inert): (key, TSState) -> TSState. layout: the gathered-bucket
    fractions (Layout; the module defaults when its fields are None). eloss_dtype: "default" or "float32" (see
    ELOSS_DTYPE, read when None)."""
    sf = layout.solid_fraction
    cross_fraction = CROSS_FRACTION if layout.cross_fraction is None else layout.cross_fraction
    ckw = {} if sf is None else {"solid_fraction": sf}
    # float32 (x64 off): DS-plane endpoints are tested this far upstream of the closed envelope face; 0 in float64
    plane_tol = 0.0 if jax.config.jax_enable_x64 else PLANE_TOL_F32
    step_cap = s.max_steps
    loss_dt = _loss_dtype(eloss_dtype)
    if step_cap >= _DRAW_LIFE or 2 * MATERIAL_SLOTS > _DRAW_DECAY:
        raise ValueError("max_steps and MATERIAL_SLOTS must keep step and draw tags apart")
    # step shortening margin below a cap: 1e-6 in float64 (tstransport); float32 chords near |x| ~ 4 m carry ~5e-4 mm
    # of rounding, so a 1e-6 margin would leave lanes just over the cap round after round
    margin = SHRINK_MARGIN_F64 if jax.config.jax_enable_x64 else SHRINK_MARGIN_F32
    # float32 carries the step end as the increment from the start (positions near |x| ~ 4 m resolve only ~5e-4 mm,
    # so x1 - x0 of a short step is mostly rounding); float64 keeps the end point, as tstransport
    rel = not jax.config.jax_enable_x64

    def cols_of(x0, e):
        return geom.columns_d(x0, e, **ckw) if rel else geom.columns(x0, e, **ckw)
    M = len(geom.names)
    x0_mm = jnp.asarray(geom.x0)
    const_tab = [jnp.asarray(np.array([getattr(c, f) for c in geom.consts], float))
                 for f in eloss_jax.MatConsts._fields]
    # muon dE/dx corrections (muon_corrections.ON): every material's correction table (muon mass, no delta cut),
    # picked per lane by its material index; the dE/dx of the step-size cap (dedx_all) stays plain
    corr_tab = MUC.table(geom.materials, eloss.MMU) if M and MUC.flag() else None
    corr_dev = None if corr_tab is None else {dt: MUC.table_device(corr_tab, dt)
                                              for dt in {_fdt(), jnp.dtype(loss_dt or _fdt())}}

    def dedx_all(pm, mass):
        return jnp.stack([eloss_jax._dedx(c, pm, 1e9, mass) for c in geom.consts], axis=1) if M else \
            jnp.zeros((pm.shape[0], 0))

    def step(key, st):
        del key                                    # draws are per particle (st.key, st.steps), not per step
        lk = jax.vmap(jax.random.fold_in)(st.key, st.steps)
        live = st.fate == LIVE
        mass = _mass(st.pdg)
        pm = jnp.linalg.norm(st.p, axis=1)
        pms = jnp.maximum(pm, 1e-12)
        kin = pm ** 2 / (jnp.hypot(pm, mass) + mass)
        fate = jnp.where(live & (kin <= phys.TK_STOP_MEV), RANGEOUT, st.fate)
        live = fate == LIVE
        u = st.p / pms[:, None]
        kq = ehelix.K * _charge(st.pdg) / pms
        decay_path = st.remaining * pm * phys.C_MM_NS / mass
        if FIELD_REUSE and st.b is not None:
            # the kept end-point field when every live lane has one, else every lane evaluates
            b0, valid = lax.cond(jnp.all((st.bflag > 0) | (st.fate != LIVE)),
                                 lambda _: (st.b, st.bflag == 1), lambda _: field.evaluate(st.x), None)
        else:
            b0, valid = field.evaluate(st.x)
        fate = jnp.where(live & ~valid, FIELD_MISSING, fate)
        live = live & valid
        h = jnp.minimum(jnp.minimum(s.step_mm, s.max_path_mm - st.path), decay_path)
        h = jnp.minimum(h, 0.1 * pm / jnp.maximum(ehelix.K * jnp.linalg.norm(b0, axis=1), 1e-30))
        h = jnp.where(live, h, 0.0)

        def scale_of(cols):
            mean = jnp.sum(dedx * cols, axis=1)
            length = jnp.sum(cols, axis=1)
            sc = jnp.minimum(1.0, s.material_step_mm / jnp.maximum(length, 1e-30))
            return jnp.minimum(sc, s.loss_fraction * kin / jnp.maximum(mean, 1e-30))

        # material caps: shorten the step until no lane is over a cap; lanes still over a cap after SHRINK_ROUNDS end
        # as `unconverged` and are counted
        n_lanes = h.shape[0]
        kv = min(n_lanes, max(gather_floor(), int(np.ceil(n_lanes * VACUUM_FIRST)))) if VACUUM_FIRST > 0 else n_lanes
        if s.vacuum_step_mm > s.step_mm and kv < n_lanes:
            # the vacuum trial first on every lane; the step_mm step and its columns only on the live lanes it
            # rejects, gathered into a bucket of VACUUM_FIRST of the lanes when they fit (every lane otherwise). The
            # acceptance reads only the step_mm length, and a non-live lane has h = hv = 0, so every lane gets the
            # values of the path below
            radius = pm / jnp.maximum(ehelix.K * jnp.linalg.norm(b0, axis=1), 1e-30)
            hv = jnp.minimum(jnp.minimum(s.vacuum_step_mm, s.max_path_mm - st.path), decay_path)
            if s.vacuum_turn_cap > 0:
                hv = jnp.minimum(hv, s.vacuum_turn_cap * radius)
            hv = jnp.minimum(hv, jnp.sqrt(8 * radius * s.vacuum_chord_mm))
            hv = jnp.where(live, hv, 0.0)
            xv, uv, okv = HJ.rk4(field, st.x, u, kq, hv, b0, rel)
            colsv = cols_of(st.x, xv)
            endv = st.x + xv if rel else xv
            accept = live & okv & (hv > h) & (jnp.sum(colsv, axis=1) <= 0) & (endv[:, 2] < geom.z_end)
            for f in (0.25, 0.5, 0.75):
                accept = accept & geom.inside(_hermite(st.x, u, endv, uv, hv, f))
            accept = accept & geom.inside(endv)
            short = live & ~accept

            def short_gathered(_):
                idx = jnp.nonzero(short, size=kv, fill_value=n_lanes)[0]
                j = jnp.minimum(idx, n_lanes - 1)
                xs, us, oks = HJ.rk4(field, st.x[j], u[j], kq[j], h[j], b0[j], rel)
                cs = cols_of(st.x[j], xs)
                return (xv.at[idx].set(xs, mode="drop"), uv.at[idx].set(us, mode="drop"),
                        okv.at[idx].set(oks, mode="drop"), colsv.at[idx].set(cs, mode="drop"))

            def short_every(_):
                xs, us, oks = HJ.rk4(field, st.x, u, kq, h, b0, rel)
                pick_s = short[:, None]
                return (jnp.where(pick_s, xs, xv), jnp.where(pick_s, us, uv), jnp.where(short, oks, okv),
                        jnp.where(pick_s, cols_of(st.x, xs), colsv))

            xn, un, ok, cols = lax.cond(jnp.sum(short) <= kv, short_gathered, short_every, None)
            ok = ok | accept
            h = jnp.where(accept, hv, h)
        else:
            xn, un, ok = HJ.rk4(field, st.x, u, kq, h, b0, rel)        # increment when rel (float32)
            cols = cols_of(st.x, xn)
        if s.vacuum_step_mm > s.step_mm and kv >= n_lanes:
            # vacuum step: the long trial replaces the step_mm step only when its chord crosses no material,
            # every quarter point of its Hermite arc and its end are inside the envelope, its field is covered, and
            # it does not reach the DS plane (crossings, material and walls keep the step_mm stepping)
            radius = pm / jnp.maximum(ehelix.K * jnp.linalg.norm(b0, axis=1), 1e-30)
            hv = jnp.minimum(jnp.minimum(s.vacuum_step_mm, s.max_path_mm - st.path), decay_path)
            if s.vacuum_turn_cap > 0:
                hv = jnp.minimum(hv, s.vacuum_turn_cap * radius)
            hv = jnp.minimum(hv, jnp.sqrt(8 * radius * s.vacuum_chord_mm))
            hv = jnp.where(live, hv, 0.0)
            xv, uv, okv = HJ.rk4(field, st.x, u, kq, hv, b0, rel)
            colsv = cols_of(st.x, xv)
            endv = st.x + xv if rel else xv
            accept = live & okv & (hv > h) & (jnp.sum(colsv, axis=1) <= 0) & (endv[:, 2] < geom.z_end)
            for f in (0.25, 0.5, 0.75):
                accept = accept & geom.inside(_hermite(st.x, u, endv, uv, hv, f))
            accept = accept & geom.inside(endv)
            pick = accept[:, None]
            h, xn, un, ok = jnp.where(accept, hv, h), jnp.where(pick, xv, xn), jnp.where(pick, uv, un), ok | accept
            cols = jnp.where(pick, colsv, cols)

        frac = dedx_fraction()
        kd = min(n_lanes, max(gather_floor(), int(np.ceil(n_lanes * frac)))) if frac > 0 else n_lanes
        if kd >= n_lanes or not M:
            dedx = dedx_all(pms, mass)
        else:
            # only the lanes with material on the chord read dE/dx (the caps of a lane with no column are 1 whatever
            # its dE/dx, and shortening never starts for it); every lane when they do not fit the bucket
            has_mat = live & (jnp.sum(cols, axis=1) > 0)

            def gathered_dedx(_):
                idx = jnp.nonzero(has_mat, size=kd, fill_value=n_lanes)[0]
                j = jnp.minimum(idx, n_lanes - 1)
                return jnp.zeros((n_lanes, M), pms.dtype).at[idx].set(dedx_all(pms[j], mass[j]), mode="drop")

            dedx = lax.cond(jnp.sum(has_mat) <= kd, gathered_dedx, lambda _: dedx_all(pms, mass), None)

        def scale_on(cols, dedx_, kin_):
            mean = jnp.sum(dedx_ * cols, axis=1)
            length = jnp.sum(cols, axis=1)
            sc = jnp.minimum(1.0, s.material_step_mm / jnp.maximum(length, 1e-30))
            return jnp.minimum(sc, s.loss_fraction * kin_ / jnp.maximum(mean, 1e-30))

        def shrink_loop(x0, u_, kq_, b0_, live_, dedx_, kin_, h_, xn_, un_, ok_, cols_, it0):
            """Shorten over-cap steps of the given lanes until none is over a cap (at most SHRINK_ROUNDS rounds,
            halving from round 5 on, as tstransport)."""
            def cond(c):
                h_, xn_, un_, ok_, cols_, it = c
                return (it < SHRINK_ROUNDS) & jnp.any(live_ & (scale_on(cols_, dedx_, kin_) < 1))

            def body(c):
                h_, xn_, un_, ok_, cols_, it = c
                sc = scale_on(cols_, dedx_, kin_)
                changed = live_ & (sc < 1)
                shrink = sc * (1 - margin)
                h_ = jnp.where(changed, h_ * jnp.where(it >= 5, jnp.minimum(0.5, shrink), shrink), h_)
                xn2, un2, ok2 = HJ.rk4(field, x0, u_, kq_, h_, b0_, rel)
                pick = changed[:, None]
                return (h_, jnp.where(pick, xn2, xn_), jnp.where(pick, un2, un_), jnp.where(changed, ok2, ok_),
                        jnp.where(pick, cols_of(x0, xn2), cols_), it + 1)

            return lax.while_loop(cond, body, (h_, xn_, un_, ok_, cols_, it0))

        # Shortening cascade: each level gathers the lanes still over a cap into a bucket of at most a fixed
        # fraction of the batch (falling back to every lane when more are pending); the first levels run one round
        # each, the last runs the remaining rounds. Per-lane arithmetic is that of the every-lane loop.

        def gathered(args, pending, frac, it0, rounds):
            """Run the round(s) on the pending lanes, gathered into a bucket of at most frac of the batch (no
            branch: a lane beyond the bucket is not processed and is reported in the returned mask)."""
            k2 = min(n_lanes, max(gather_floor(), int(np.ceil(n_lanes * frac))))

            def run(x0, u_, kq_, b0_, live_, dedx_, kin_, h_, xn_, un_, ok_, cols_):
                if rounds == 1:
                    return _first_round(field, geom, x0, u_, kq_, b0_, live_, h_, xn_, un_, ok_, cols_,
                                        jnp.where(live_, scale_on(cols_, dedx_, kin_), 1.0), it0, margin, rel, sf)[:5]
                return shrink_loop(x0, u_, kq_, b0_, live_, dedx_, kin_, h_, xn_, un_, ok_, cols_, it0)[:5]

            if k2 >= n_lanes:
                return run(st.x, u, kq, b0, pending, dedx, kin, *args), pending
            idx = jnp.nonzero(pending, size=k2, fill_value=n_lanes)[0]
            j = jnp.minimum(idx, n_lanes - 1)
            out = run(st.x[j], u[j], kq[j], b0[j], pending[j] & (idx < n_lanes), dedx[j], kin[j], *(a[j] for a in args))
            done = jnp.zeros(n_lanes, bool).at[idx].set(True, mode="drop")
            return tuple(a.at[idx].set(v, mode="drop") for a, v in zip(args, out)), done

        state = (h, xn, un, ok, cols)
        levels = shrink_levels() or (1.0,)
        deferred = jnp.zeros(n_lanes, bool)
        for level, frac in enumerate(levels):
            last = level == len(levels) - 1
            pending = live & ~deferred & (scale_on(state[4], dedx, kin) < 1)
            state, done = gathered(state, pending, frac, jnp.int32(level), SHRINK_ROUNDS - level if last else 1)
            deferred = deferred | (pending & ~done)
        h, xn, un, ok, cols = state
        if rel:                                   # float32: keep the increment e, and the end point xn
            e, xn = xn, st.x + xn
        unconverged = live & ~deferred & (scale_of(cols) < 1)

        # DS plane (z_end on the DS side, x < 0): Newton on the Hermite arc for the step fraction, then one RK4 step
        # of that length, snapped onto the plane
        cross = live & ~deferred & (st.x[:, 2] < geom.z_end) & (xn[:, 2] >= geom.z_end) & (xn[:, 0] < 0)
        z0, z1, hz0, hz1 = st.x[:, 2], xn[:, 2], h * u[:, 2], h * un[:, 2]
        fr = jnp.clip((geom.z_end - z0) / jnp.where(cross, z1 - z0, 1.0), 0.0, 1.0)
        for _ in range(3):
            f2, f3 = fr * fr, fr * fr * fr
            z = (2 * f3 - 3 * f2 + 1) * z0 + (f3 - 2 * f2 + fr) * hz0 + (-2 * f3 + 3 * f2) * z1 + (f3 - f2) * hz1
            dz = (6 * f2 - 6 * fr) * z0 + (3 * f2 - 4 * fr + 1) * hz0 + (6 * fr - 6 * f2) * z1 + (3 * f2 - 2 * fr) * hz1
            fr = jnp.clip(fr + (geom.z_end - z) / jnp.where(jnp.abs(dz) > 1e-12, dz, 1e-12), 0.0, 1.0)
        hc = jnp.where(cross, h * fr, h)
        kc = min(n_lanes, max(gather_floor(), int(np.ceil(n_lanes * cross_fraction))))
        if kc >= n_lanes:
            xc, uc, okc = HJ.rk4(field, st.x, u, kq, hc, b0, rel)
            pick = cross[:, None]
            if rel:
                ec = xc.at[:, 2].set(geom.z_end - st.x[:, 2])
                e = jnp.where(pick, ec, e)
                xc = st.x + xc
            xn = jnp.where(pick, xc.at[:, 2].set(geom.z_end), xn)
            un = jnp.where(pick, uc, un)
            ok = jnp.where(cross, okc, ok)
            cols = jnp.where(pick, cols_of(st.x, e if rel else xn), cols)
        else:
            # the plane step and its columns only for the DS-plane lanes of the bucket; the others wait a step
            # (deferred: their state is kept, so nothing of this step is used for them)
            idx = jnp.nonzero(cross, size=kc, fill_value=n_lanes)[0]
            j = jnp.minimum(idx, n_lanes - 1)
            x0j = st.x[j]
            xc, uc, okc = HJ.rk4(field, x0j, u[j], kq[j], hc[j], b0[j], rel)
            if rel:
                ec = xc.at[:, 2].set(geom.z_end - x0j[:, 2])
                e = e.at[idx].set(ec, mode="drop")
                xc = x0j + xc
            xc = xc.at[:, 2].set(geom.z_end)
            xn = xn.at[idx].set(xc, mode="drop")
            un = un.at[idx].set(uc, mode="drop")
            ok = ok.at[idx].set(okc, mode="drop")
            cols = cols.at[idx].set(cols_of(x0j, ec if rel else xc), mode="drop")
            deferred = deferred | (cross & ~jnp.zeros(n_lanes, bool).at[idx].set(True, mode="drop"))
        h = hc
        fate = jnp.where(live & ~deferred & ~ok, FIELD_MISSING, fate)
        fate = jnp.where(live & ok & unconverged, UNCONVERGED, fate)
        live = (fate == LIVE) & ~deferred          # deferred lanes keep their state and retry next step

        # wall exits on the Hermite arc
        first_out = jnp.full(h.shape, jnp.nan)
        out_pt = jnp.zeros_like(xn)
        for f in (0.25, 0.5, 0.75, 1.0):
            pt = xn.at[:, 2].add(-jnp.where(cross, plane_tol, 0.0)) if f == 1.0 else _hermite(st.x, u, xn, un, h, f)
            bad = ~geom.inside(pt) & jnp.isnan(first_out)
            first_out = jnp.where(bad, f, first_out)
            out_pt = jnp.where(bad[:, None], pt, out_pt)
        crossed_wall = live & ~jnp.isnan(first_out)
        upstream = crossed_wall & (out_pt[:, 2] < geom.z_start) & (out_pt[:, 0] > 0)
        moving = live & ~crossed_wall

        # material: the two largest columns of the step, largest first (a capped chord rarely spans more), each a
        # frozen-rate Urban loss and a cumulative Highland kick with per-lane material constants
        def material(newp, cols, moving, mass, hist, mpath, keys, pdg):
            """The material slots of the step on these lanes: (momentum, travelled fraction, stopped, x/X0
            history, material path). keys: each lane's key for this step. pdg: muons take the corrections."""
            travelled = jnp.ones(newp.shape[0], newp.dtype)
            stopped = jnp.zeros(newp.shape[0], bool)
            lanes = jnp.arange(newp.shape[0])
            order = jnp.argsort(-cols, axis=1) if M else None
            for slot in range(min(M, MATERIAL_SLOTS)):
                m = order[:, slot]
                mm = cols[lanes, m]
                active = moving & (mm > 0) & ~stopped
                c = eloss_jax.MatConsts(*(tab[m] for tab in const_tab))
                pa = jnp.linalg.norm(newp, axis=1)
                pas = jnp.maximum(pa, 1e-12)
                tk = pa * (pa / (jnp.hypot(pa, mass) + mass))
                cold = tk <= phys.TK_STOP_MEV
                length = jnp.where(active, mm, 1.0)
                mean = eloss_jax._dedx(c, pas, 1e9, mass) * length
                sd = loss_dt or pas.dtype                  # the sampler computes in the dtype of p (float32 opt-in)
                if corr_tab is None:
                    loss = jax.vmap(lambda k, c1, p1, l1, m1: eloss_jax._sample(
                        k, c1, p1[None], l1[None], 1e9, m1, unroll=UNROLL_LOSS)[0])(
                        _sub(keys, _DRAW_LOSS + 2 * slot), c, pas.astype(sd), length.astype(sd),
                        mass.astype(sd)).astype(pas.dtype)
                else:
                    # muons: the corrected mean, each lane with its material and its charge; the sampler draws
                    # around that mean (in its own dtype), and it is the fallback for a sample above T
                    mu, q = jnp.abs(pdg) == 13, _charge(pdg)

                    def dedx_mu(dt):
                        cd, pd, md = eloss_jax._consts_as(c, dt), pas.astype(dt), mass.astype(dt)
                        plain = eloss_jax._dedx(cd, pd, 1e9, md)
                        return jnp.where(mu, MUC.corrected_dedx(plain, cd, pd, md, corr_tab, m, q.astype(dt),
                                                                corr_dev[jnp.dtype(dt)]), plain)
                    mean = dedx_mu(pas.dtype) * length
                    ms = mean if jnp.dtype(sd) == pas.dtype else dedx_mu(sd) * length.astype(sd)
                    loss = jax.vmap(lambda k, c1, p1, l1, m1, s1: eloss_jax._sample(
                        k, c1, p1[None], l1[None], 1e9, m1, unroll=UNROLL_LOSS, mean=s1[None])[0])(
                        _sub(keys, _DRAW_LOSS + 2 * slot), c, pas.astype(sd), length.astype(sd),
                        mass.astype(sd), ms.astype(sd)).astype(pas.dtype)
                loss = jnp.maximum(jnp.where(loss >= tk, mean, loss), 0.0)
                rem = jnp.maximum(tk - loss, 0.0)
                stop = cold | (rem <= phys.TK_STOP_MEV)
                frac = jnp.where(cold, 0.0, jnp.where(stop & (loss > 0), (tk - phys.TK_STOP_MEV) / jnp.where(
                    loss > 0, loss, 1.0), 1.0))
                frac = jnp.clip(frac, 0.0, 1.0)
                newpm = jnp.sqrt(rem * (rem + 2 * mass))
                d = newp / pas[:, None]
                x0m = x0_mm[m]
                prev = hist[lanes, m]
                var = TJ.highland_var_increment(pas, prev, prev + length / x0m, mass)
                kick = jax.vmap(lambda k: jax.random.normal(k, (3,), _fdt()))(_sub(keys, _DRAW_KICK + 2 * slot))
                kick = kick - jnp.sum(kick * d, axis=1)[:, None] * d
                d = d + jnp.sqrt(var)[:, None] * kick
                d = d / jnp.linalg.norm(d, axis=1)[:, None]
                after = jnp.where(stop[:, None], 0.0, d * newpm[:, None])
                newp = jnp.where(active[:, None], after, newp)
                travelled = jnp.where(active, jnp.minimum(travelled, frac), travelled)
                stopped = stopped | (active & stop)
                hist = hist.at[lanes, m].add(jnp.where(active, mm * frac / x0m, 0.0))
                mpath = mpath + jnp.where(active, mm * frac, 0.0)

            return newp, travelled, stopped, hist, mpath

        newp = un * pm[:, None]
        km = n_lanes if MATERIAL_FRACTION <= 0 or not M else \
            min(n_lanes, max(gather_floor(), int(np.ceil(n_lanes * MATERIAL_FRACTION))))
        if km >= n_lanes:
            newp, travelled, stopped, hist, mpath = material(newp, cols, moving, mass, st.hist, st.mpath, lk, st.pdg)
        else:
            # only the lanes with material on the chord run the slots, gathered into a bucket of MATERIAL_FRACTION
            # of the lanes (sized from the measured demand); in-material lanes beyond it wait a step (deferred)
            inmat = moving & (jnp.sum(cols, axis=1) > 0)
            idx = jnp.nonzero(inmat, size=km, fill_value=n_lanes)[0]
            j = jnp.minimum(idx, n_lanes - 1)
            nj, tj, sj, hj, mj = material(newp[j], cols[j], inmat[j] & (idx < n_lanes), mass[j], st.hist[j],
                                          st.mpath[j], lk[j], st.pdg[j])
            over = inmat & ~jnp.zeros(n_lanes, bool).at[idx].set(True, mode="drop")
            newp = newp.at[idx].set(nj, mode="drop")
            travelled = jnp.ones_like(h).at[idx].set(tj, mode="drop")
            stopped = jnp.zeros_like(live).at[idx].set(sj, mode="drop")
            hist = st.hist.at[idx].set(hj, mode="drop")
            mpath = st.mpath.at[idx].set(mj, mode="drop")
            deferred = deferred | over
            live = live & ~over
            moving = moving & ~over
        actual = h * travelled
        go = live
        x = jnp.where(go[:, None], st.x + ((e if rel else xn - st.x) * travelled[:, None]), st.x)
        p = jnp.where(go[:, None], newp, st.p)
        path = st.path + jnp.where(go, actual, 0.0)
        steps = st.steps + go.astype(jnp.int32)
        t = st.t + jnp.where(go, actual * jnp.hypot(pm, mass) / (pms * phys.C_MM_NS), 0.0)
        remaining = st.remaining - jnp.where(go, actual * mass / (pms * phys.C_MM_NS), 0.0)
        fate = jnp.where(go & stopped & moving, RANGEOUT, fate)
        b_end, end_ok = field.evaluate(x)
        fate = jnp.where(go & moving & ~stopped & ~end_ok, FIELD_MISSING, fate)
        running = go & (fate == LIVE)
        # a step its decay length limited ends at the decay. The remaining proper time after it is a difference of
        # two numbers whose float32 roundoff is far above the 1e-9 ns threshold, so the threshold alone could add a
        # spurious short step (whose draws the decay would then read); in float64 the threshold already fires there
        at_decay = running & ((remaining <= 1e-9) | (actual >= decay_path))
        mu = at_decay & (jnp.abs(st.pdg) == 13)
        fate = jnp.where(mu, MU_DECAY, fate)
        pion = at_decay & ~mu
        # pi -> mu nu, isotropic in the pion rest frame (tsphysics.decay_pions)
        kd = _sub(lk, _DRAW_DECAY)
        kc, kp, kl = (_sub(kd, i) for i in range(3))
        pmu = jax.vmap(lambda a, b, p1: decays_jax.two_body_massless(a, b, p1[None], phys.MPI, phys.MMU,
                                                                      _fdt())[0])(kc, kp, p)
        p = jnp.where(pion[:, None], pmu, p)
        pdg = jnp.where(pion, -13 * jnp.sign(st.pdg), st.pdg)
        life = jax.vmap(lambda k: jax.random.exponential(k, (), _fdt()))(kl)
        remaining = jnp.where(pion, life * phys.TAU_MU_NS, remaining)
        decayed = st.decayed | pion
        running = go & (fate == LIVE)
        downstream = (running & cross & ~crossed_wall & (jnp.abs(x[:, 2] - geom.z_end) < max(1e-7, plane_tol))
                      & geom.inside(x.at[:, 2].add(-plane_tol)))
        fate = jnp.where(downstream, DS, fate)
        fate = jnp.where(running & upstream, UPSTREAM, fate)
        outside = running & (crossed_wall | ~geom.inside(x)) & ~upstream & ~downstream
        fate = jnp.where(outside, WALL, fate)
        # the step cap counts the particle's own steps (not its waits), so the lane layout cannot change a fate
        fate = jnp.where((fate == LIVE) & go & ((path >= s.max_path_mm - 1e-8) | (steps >= step_cap)), PATH_LIMIT,
                         fate)
        waits = st.waits + (deferred & (st.fate == LIVE)).astype(jnp.int32)
        kept = (b_end.astype(st.b.dtype), jnp.where(end_ok, 1, 2).astype(jnp.int8)) \
            if FIELD_REUSE and st.b is not None else (st.b, st.bflag)
        out = TSState(x, p, t, pdg, fate.astype(jnp.int8), path, remaining, decayed, steps, hist, mpath, waits, st.key,
                      *kept)
        if DRAW_TRACE is not None:
            jax.debug.callback(DRAW_TRACE, lk, go, out.key, out.steps, out.path, out.decayed)
        return out

    return step


# ---------------------------------------------------------------- resident chunked driver

WARM_LADDER = os.environ.get("TSDEV_WARM_LADDER", "1") != "0"
ladder = lanes.ladder


def run_resident(run_chunk, state, live_of, kill, key, max_chunks=100000, min_bucket=1024, pool=None,
                 strict=True, warm_ladder=False, tail=None):
    """Run a jitted chunk function (key, state) -> state over every lane of `state`, all on the device: the resident
    lane pool hepsimkernels.device.lanes.run_resident (refill, compaction into power-of-two buckets of at least
    min_bucket, optional warm ladder, tail chunk); see there. Returns the full-size final state and the number of
    lane-chunks run. TSDEV_PROGRESS (any value) prints one line per chunk."""
    return lanes.run_resident(run_chunk, state, live_of, kill, key, max_chunks=max_chunks, min_bucket=min_bucket,
                              pool=pool, strict=strict, warm_ladder=warm_ladder, tail=tail,
                              progress=bool(os.environ.get("TSDEV_PROGRESS")))


def make_ts_chunk(field, geom, s, chunk=256, layout=Layout(), eloss_dtype=None):
    """(key, TSState) -> TSState running up to `chunk` steps (STEPS_PER_ITERATION per loop iteration). The field
    grid is an argument of the jitted function, not a closed-over constant: the executables stay small, compile
    faster and load quickly from the persistent compilation cache. layout: as make_ts_step. eloss_dtype: "default"
    or "float32" (approximation ts_eloss_dtype; None: ELOSS_DTYPE, read now)."""
    iterations = max(1, chunk // STEPS_PER_ITERATION)
    # fixed at build: every bucket shape's trace samples alike
    eloss_dtype = ELOSS_DTYPE if eloss_dtype is None else eloss_dtype
    _loss_dtype(eloss_dtype)                     # refuse a bad TSDEV_ELOSS_DTYPE here, not at the first trace

    @jax.jit
    def run_grid(key, st, grid):
        step = make_ts_step(field.with_grid(grid) if grid is not None else field, geom, s, layout, eloss_dtype)

        def cond(c):
            i, st = c
            return (i < iterations) & jnp.any(st.fate == LIVE)

        def body(c):
            i, st = c
            for j in range(STEPS_PER_ITERATION):
                st = step(jax.random.fold_in(key, i * STEPS_PER_ITERATION + j), st)
            return i + 1, st

        return lax.while_loop(cond, body, (jnp.int32(0), st))[1]

    grid = getattr(field, "grid", None)          # duck-typed fields (tests) have no grid
    return lambda key, st: run_grid(key, st, grid)


def ts_initial(x, p, t, pdg, n_materials, key):
    """Initial TS state; particle i (the input index) gets key particle_keys(key, n)[i] and its proper lifetime
    from that key."""
    x, p, t, pdg = (jnp.asarray(a) for a in (x, p, t, pdg))
    n = x.shape[0]
    fd = _fdt()
    keys = particle_keys(key, n)
    life = jax.vmap(lambda k: jax.random.exponential(k, (), fd))(_sub(keys, _DRAW_LIFE))
    return TSState(x.astype(fd), p.astype(fd), t.astype(fd), pdg.astype(jnp.int64 if fd == jnp.float64 else jnp.int32),
                   jnp.zeros(n, jnp.int8), jnp.zeros(n), life * _lifetime(pdg), jnp.zeros(n, bool),
                   jnp.zeros(n, jnp.int32), jnp.zeros((n, n_materials)), jnp.zeros(n), jnp.zeros(n, jnp.int32), keys,
                   jnp.zeros((n, 3), fd), jnp.zeros(n, jnp.int8))


def transport_ts(ts_chunk, geom, x, p, t, pdg, key, min_bucket=None, pool=None, tail=None):
    k0, k1 = jax.random.split(key)
    st = ts_initial(x, p, t, pdg, len(geom.names), k0)
    # chunk limit: a pooled run takes about (inputs / pool) x (chunks per particle) chunks, so the limit grows with
    # the inputs (a 2048-lane pool of 64-step chunks needs about one chunk per 128 inputs)
    n = int(np.shape(pdg)[0])
    return run_resident(ts_chunk, st, _ts_live, _ts_kill, k1, max_chunks=max(100000, n // 8),
                        min_bucket=default_min_bucket() if min_bucket is None else min_bucket, pool=pool,
                        warm_ladder=WARM_LADDER, tail=tail)[0]


def _ts_live(s):
    return s.fate == LIVE


def _ts_kill(s, pad):
    return s._replace(fate=jnp.where(pad, jnp.int8(PATH_LIMIT), s.fate))


def _ds_live(s):
    return s.fate == 0


def _ds_kill(s, pad):
    return s._replace(fate=jnp.where(pad, 9, s.fate))


# ---------------------------------------------------------------- DS stage and the joined chain

DS_CHUNK = 200


def make_ds_chunk(fm, ds_geom, prm, chunk=DS_CHUNK):
    dsgeometry.validate_foils(ds_geom, prm.ds)
    core = dst._build(ds_geom, prm, chunk)
    return lambda key, st: core(fm, key, st)[0]


def ds_initial(x, p3, t, q, tau_max, key):
    """DS State per input lane; the particle ids of the per-particle keys are the input lane indices."""
    pm = jnp.linalg.norm(p3, axis=1)
    n = x.shape[0]
    return dst.State(x, p3 / jnp.maximum(pm, 1e-12)[:, None], pm, t, jnp.zeros(n), tau_max, q,
                     jnp.zeros(n, jnp.int32), jnp.full(n, -1, jnp.int32), jnp.zeros(n, jnp.int32),
                     dst.lane_keys(key, jnp.arange(n)), jnp.zeros(n, jnp.int32))


# The DS stage on the DS-entering lanes only: gathered (in input order, padded to a power of two of at least the
# bucket floor with inert lanes) before the first DS chunk, instead of a first chunk over every TS lane (a few
# percent of which enter the DS). Each lane keeps its own key (ds_initial keys it by its input index first), so
# every particle's DS history is unchanged. TSDEV_DS_GATHER=1 / 0 forces it; unset: on a CPU only, where a chunk
# costs per lane.
_DS_GATHER = os.environ.get("TSDEV_DS_GATHER", "")


def ds_gather():
    """Whether transport_ds gathers the DS-entering lanes first (TSDEV_DS_GATHER, else on a CPU only)."""
    return _DS_GATHER == "1" if _DS_GATHER in ("0", "1") else _on_cpu()


def transport_ds(ds_chunk, prm, x, p3, t, q, tau_max, enter, key, min_bucket=256):
    """DS stage on the lanes with `enter`; other lanes are inert (fate 9) and keep foil -1."""
    k_lane, key = jax.random.split(key)
    st = ds_initial(x, p3, t, q, tau_max, k_lane)
    st = st._replace(fate=jnp.where(enter, 0, 9).astype(jnp.int32))
    budget = int(np.ceil(dst.iteration_budget(prm) / DS_CHUNK))
    n = st.fate.shape[0]
    rows = np.flatnonzero(np.asarray(enter)) if ds_gather() else None
    m = None if rows is None or not len(rows) else max(min_bucket, 1 << int(np.ceil(np.log2(len(rows)))))
    if rows is not None and not len(rows):
        return st._replace(fate=jnp.full_like(st.fate, 9))
    if m is None or m >= n:
        out, _ = run_resident(ds_chunk, st, _ds_live, _ds_kill, key, max_chunks=budget, min_bucket=min_bucket,
                              strict=False, warm_ladder=WARM_LADDER)
    else:
        k = len(rows)
        sel = jnp.asarray(np.concatenate([rows, np.full(m - k, rows[0])]))
        sub = jax.tree_util.tree_map(lambda a: a[sel], st)
        sub = sub._replace(fate=sub.fate.at[k:].set(9))                  # padding lanes are inert
        sub, _ = run_resident(ds_chunk, sub, _ds_live, _ds_kill, key, max_chunks=budget, min_bucket=min_bucket,
                              strict=False, warm_ladder=WARM_LADDER)
        rj = jnp.asarray(rows)
        out = jax.tree_util.tree_map(lambda a, b: a.at[rj].set(b[:k]), st, sub)
    return out._replace(fate=jnp.where(out.fate == 0, 9, out.fate))


class Chain(NamedTuple):
    ts_chunk: object
    ts_geom: object
    ds_chunk: object
    ds_prm: object
    pool: object = None
    ts_tail: object = None      # (lanes, chunk function) for the drain tail, or None
    dtype: str = "float64"      # float64 or float32: the precision_scope the chain runs in


def build_chain(ts_field, ts_geom, ds_fm, ds_geom, settings=Settings(), ds_prm=dst.Params(), ts_chunk=256,
                pool=None, dtype="float64", eloss_dtype=None):
    """Compile-ready chain from device field/geometry objects (DeviceField, DeviceGeometry, DS FieldMap on device,
    DS BeamGeometry), which the caller builds inside precision_scope(dtype) (load_chain does). pool: TS lanes in
    flight (default: all inputs at once). Buckets of at most TAIL_LANES lanes run the tail_layout() chunk. dtype:
    float64 or float32; the chunks (and the DS tables make_ds_chunk puts on the device) are built in its
    precision_scope, and the field/geometry tables must already be in that dtype. eloss_dtype: as make_ts_chunk
    (approximation ts_eloss_dtype; None: ELOSS_DTYPE)."""
    with precision_scope(dtype):
        tail = (TAIL_LANES, make_ts_chunk(ts_field, ts_geom, settings, ts_chunk, tail_layout(), eloss_dtype)) \
            if TAIL_LANES > 0 else None
        return Chain(make_ts_chunk(ts_field, ts_geom, settings, ts_chunk, eloss_dtype=eloss_dtype), ts_geom,
                     make_ds_chunk(ds_fm, ds_geom, ds_prm), ds_prm, pool, tail, dtype)


def run_chain(chain, x, p, t, pdg, seed=20261107):
    """TS entrance states -> stops, all on the device. Returns (TSState, DS State); the DS state is per input lane
    (fate 9 and foil -1 for lanes that did not enter the DS as muons). Target stops: DS fate == 1. Runs in
    precision_scope(chain.dtype); the returned arrays carry the chain's dtypes, but jnp arithmetic on them after the
    call runs with x64 on (a float32 array meeting a non-weak float64 operand promotes to float64)."""
    with precision_scope(chain.dtype):
        key = jax.random.PRNGKey(seed)
        k_ts, k_ds = jax.random.split(key)
        ts = transport_ts(chain.ts_chunk, chain.ts_geom, x, p, t, pdg, k_ts, pool=chain.pool, tail=chain.ts_tail)
        enter = (ts.fate == DS) & (jnp.abs(ts.pdg) == 13)
        ds = transport_ds(chain.ds_chunk, chain.ds_prm, ts.x, ts.p, ts.t, _charge(ts.pdg),
                          jnp.where(enter, ts.remaining, _INF), enter, k_ds)
        return ts, ds


def stream_chain(chain, batches, seed=20261107):
    """Many input batches (e.g. one per input file) through one resident pass, in order. The TS lane pool
    (chain.pool) refills from the next batch as lanes finish, so compilation and the slow-lane tail are paid once
    per job, not once per batch; the DS stage then runs once over every DS-entering muon. A particle's random numbers
    depend on its index in the joined inputs (particle_keys), so a batch streamed after others is a statistically
    equivalent, not identical, sample to the same batch run alone; the pool size and layout do not change them. Returns one (TSState, DS State) pair per batch."""
    sizes = [len(b["pdg"]) for b in batches]
    if not sizes or min(sizes) == 0:
        raise ValueError("stream_chain needs non-empty batches")
    joined = {k: np.concatenate([np.asarray(b[k]) for b in batches]) for k in ("x", "p", "t", "pdg")}
    ts, ds = run_chain(chain, joined["x"], joined["p"], joined["t"], joined["pdg"], seed)
    edges = np.cumsum([0] + sizes)
    return [(jax.tree_util.tree_map(lambda a, i=i: a[edges[i]:edges[i + 1]], ts),
             jax.tree_util.tree_map(lambda a, i=i: a[edges[i]:edges[i + 1]], ds)) for i in range(len(sizes))]


def run_ds_only(chain, x, p, t, pdg, enter, seed=20261107):
    """The DS stage alone from given DS-entrance states (e.g. stock), fresh muon lifetimes; in
    precision_scope(chain.dtype)."""
    with precision_scope(chain.dtype):
        key = jax.random.PRNGKey(seed)
        k_tau, k_ds = jax.random.split(key)
        x, p, t, pdg = (jnp.asarray(a) for a in (x, p, t, pdg))
        tau = jax.random.exponential(k_tau, (x.shape[0],), _fdt()) * phys.TAU_MU_NS
        return transport_ds(chain.ds_chunk, chain.ds_prm, x, p, t, _charge(pdg), tau, jnp.asarray(enter), k_ds)


# ---------------------------------------------------------------- inputs, bench entry points, CLI

CACHE_ALL = os.environ.get("TSDEV_CACHE_ALL", "1") != "0"


def cache_every_compile():
    """With a persistent compilation cache directory configured (JAX_COMPILATION_CACHE_DIR or
    jax_compilation_cache_dir), cache every executable, not only those that took over a second to compile: a chain
    compiles a few hundred small executables (bucket compactions, scatters, refills, eager operations) besides the
    large chunks, and a fresh process otherwise compiles them again. The executables are the same, so outputs are
    unchanged. TSDEV_CACHE_ALL=0 keeps JAX's thresholds. Returns whether the thresholds were lowered."""
    if not CACHE_ALL or not jax.config.jax_compilation_cache_dir:
        return False
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    return True


def load_chain(gdml, field_config, offline_root, maps, ds_geom_file, ds_offline_root, ds_map,
               settings=Settings(), ds_prm=dst.Params(), pool=None, dtype="float64", eloss_dtype=None):
    """Device chain from the TS GDML, the TS field configuration and maps, the DS geometry and the DS field map
    (with a persistent compilation cache configured, every compile is cached: cache_every_compile). The device
    tables are built in precision_scope(dtype), and the chain runs in it (run_chain, stream_chain, run_ds_only).
    pool None: default_pool() (TSDEV_POOL, else 2048 lanes on a CPU and every input on a GPU). eloss_dtype: as
    build_chain."""
    from mu2efastsim import devloops
    from . import fieldmap
    from .tsgeometry import Geometry
    devloops.select("W1")                      # the W1 command-buffer settings, if no JAX backend exists yet
    cache_every_compile()
    with precision_scope(dtype):
        tsg = DeviceGeometry(Geometry(gdml))
        tsf = DeviceField.from_config(field_config, offline_root, maps)
        dsg = dsgeometry.from_offline(ds_geom_file, ds_offline_root)
        fm = fieldmap.to_device(fieldmap.load(ds_map))
        return build_chain(tsf, tsg, fm, dsg, settings, ds_prm, ts_chunk=ts_chunk(),
                           pool=default_pool() if pool is None else pool, dtype=dtype, eloss_dtype=eloss_dtype)


def load_reference(path, limit=None):
    with np.load(path) as d:
        r = {k: d[k] for k in d.files}
    n = len(r["pdg"]) if limit is None else min(limit, len(r["pdg"]))
    return {k: (v[:n] if len(v) == len(r["pdg"]) else v) for k, v in r.items()}


def load_references(paths, limit=None):
    """Per-input-row arrays of several references, concatenated in order, with a `batch` index per row (the
    position of its file in paths). Arrays that are not per input row (exposure tables) are dropped."""
    refs = [load_reference(p, limit) for p in paths]
    keys = [k for k, v in refs[0].items() if len(v) == len(refs[0]["pdg"])
            and all(k in r and len(r[k]) == len(r["pdg"]) for r in refs)]
    out = {k: np.concatenate([r[k] for r in refs]) for k in keys}
    out["batch"] = np.concatenate([np.full(len(r["pdg"]), i) for i, r in enumerate(refs)])
    return out


def _env(name):
    v = os.environ.get(name)
    if not v:
        raise KeyError(f"set {name}")
    return v


_BENCH_RESIDENT = {}


def _ds_params(ds=None, ds_long=0.0):
    """The DS stage's transport.Params: the default step unless ds (approximation ds_step), with ds_long (approximation
    ds_long_step)."""
    return dst.Params(ds_long=float(ds_long)) if ds is None else dst.Params(ds=float(ds), ds_long=float(ds_long))


_VS, _VT = Settings._field_defaults["vacuum_step_mm"], Settings._field_defaults["vacuum_turn_cap"]
_MS = Settings._field_defaults["material_step_mm"]


def _bench_resident(vacuum_step=_VS, vacuum_turn_cap=_VT, ds=None, ds_long=0.0, material_step=_MS,
                    eloss_dtype=None):
    """References and chain for the bench hooks, loaded once per process and configuration (vacuum_step,
    vacuum_turn_cap: approximation ts_vacuum_step, as Settings.vacuum_step_mm and Settings.vacuum_turn_cap; ds:
    approximation ds_step, the DS stage step [mm], None for the chain's transport.Params default; ds_long:
    approximation ds_long_step, as transport.Params.ds_long; material_step: approximation ts_material_step, as
    Settings.material_step_mm; eloss_dtype: approximation ts_eloss_dtype, "default" or "float32", None:
    ELOSS_DTYPE; in a float32 chain both are the same chain)."""
    names = ("TSDEV_REFERENCE", "TSDEV_GDML", "TSDEV_FIELD_CONFIG", "TSDEV_OFFLINE_ROOT", "TSDEV_MAPS", "TSDEV_DS_GEOM",
             "TSDEV_DS_OFFLINE_ROOT", "TSDEV_DS_MAP", "TSDEV_POOL", "TSDEV_DTYPE")
    eloss_dtype = ELOSS_DTYPE if eloss_dtype is None else eloss_dtype
    _loss_dtype(eloss_dtype)
    if os.environ.get("TSDEV_DTYPE", "float64") == "float32":
        eloss_dtype = "default"                  # a float32 chain samples in float32 at either level: one chain
    key = tuple(os.environ.get(name) for name in names) + (float(vacuum_step), float(vacuum_turn_cap),
                                                           None if ds is None else float(ds), float(ds_long),
                                                           float(material_step), eloss_dtype)
    if key not in _BENCH_RESIDENT:
        ref = load_references(_env("TSDEV_REFERENCE").split(":"))
        settings = Settings(vacuum_step_mm=float(vacuum_step), vacuum_turn_cap=float(vacuum_turn_cap),
                            material_step_mm=float(material_step))
        chain = load_chain(_env("TSDEV_GDML"), _env("TSDEV_FIELD_CONFIG"), _env("TSDEV_OFFLINE_ROOT"),
                           _env("TSDEV_MAPS"), _env("TSDEV_DS_GEOM"), _env("TSDEV_DS_OFFLINE_ROOT"),
                           _env("TSDEV_DS_MAP"),
                           settings=settings, ds_prm=_ds_params(ds, ds_long),
                           dtype=os.environ.get("TSDEV_DTYPE", "float64"), eloss_dtype=eloss_dtype)
        _BENCH_RESIDENT[key] = ref, chain
    return _BENCH_RESIDENT[key]


def _bench_eloss_env():
    """The tsdevice bench entries select the TS sampling dtype only through bench_chain(eloss_dtype=), so that the
    bench's approximation record states it: TSDEV_ELOSS_DTYPE other than default is refused."""
    if ELOSS_DTYPE != "default":
        raise ValueError("the tsdevice bench entry does not read TSDEV_ELOSS_DTYPE (its record could not say so): "
                         "select --approx ts_eloss_dtype=float32 instead")


def bench_prepare(n, seed=None):
    """The tsdevice bench entry's prepare: _bench_prepare, refusing TSDEV_ELOSS_DTYPE (_bench_eloss_env)."""
    _bench_eloss_env()
    return _bench_prepare(n, seed)


def _bench_prepare(n, seed=None):
    """Shared-timer prepare: inputs, geometry and field loaded and on the device (reported as prepare_s).
    Paths from TSDEV_REFERENCE (one file, or several separated by ':' to stream them in one pass), TSDEV_GDML,
    TSDEV_FIELD_CONFIG, TSDEV_OFFLINE_ROOT, TSDEV_MAPS, TSDEV_DS_GEOM, TSDEV_DS_OFFLINE_ROOT, TSDEV_DS_MAP; TSDEV_POOL
    sets the lanes in flight.

    Without ``seed`` the inputs tile the (joined) references cyclically to n rows. With ``seed`` (the timer's
    ``--fresh-inputs``) the n rows are drawn from the references with replacement by a generator seeded with
    ``seed``, and the transport of that pass runs with ``seed`` too, so every pass has its own input order and its
    own random histories. The references and the chain are loaded once per process and reused by later calls, as a
    production job loads them once and then processes new events."""
    ref, chain = _bench_resident()
    rows = len(ref["pdg"])
    if seed is None:
        idx = np.arange(n) % rows
    else:
        idx = np.random.default_rng([20261108, int(seed)]).integers(0, rows, size=n)
    with precision_scope(chain.dtype):      # inputs on the device in the chain's dtypes, as the chain makes them
        data = tuple(jnp.asarray(ref[k][idx]) for k in ("x", "p", "t", "pdg"))
    return (chain, data) if seed is None else (chain, data, int(seed))


def bench_chain(prepared, seed=20261107, vacuum_step=_VS, vacuum_turn_cap=_VT, ds=None, ds_long=0.0,
                material_step=_MS, eloss_dtype=None, ts_library=None):
    """Shared-timer entry point: one full pass TS entrance -> stops; returns the device stop arrays. A seeded
    prepare (fresh inputs) carries the transport seed of its pass, which then replaces ``seed``. vacuum_step and
    vacuum_turn_cap other than the defaults (approximation ts_vacuum_step), a DS step ds (approximation ds_step;
    None: the chain's 5 mm, or 10 mm on a CPU with the library TS), ds_long other than 0 (approximation
    ds_long_step), a material step other than 0.25 mm (approximation ts_material_step) and eloss_dtype "float32"
    (approximation ts_eloss_dtype; the bench refuses TSDEV_ELOSS_DTYPE) run on a chain built once for them.
    ts_library (approximation ts_transport_library, :func:`ts_library_level`): None (default, platform) draws the TS
    stage from the library (tslib.library_path, loaded once per process) on a CPU device with the default TS
    settings, and transports it otherwise."""
    _bench_eloss_env()
    chain, (x, p, t, pdg) = prepared[:2]
    f32 = os.environ.get("TSDEV_DTYPE", "float64") == "float32"     # a float32 chain samples in float32 at any level
    ts_default = (vacuum_step, vacuum_turn_cap, material_step) == (_VS, _VT, _MS) and (
        eloss_dtype in (None, "default") or f32)
    library = ts_library_level(ts_library, ts_default) == "library"
    if library and ds is None and _on_cpu():     # approximation ds_step, level platform: the library chain on a CPU
        ds = w1_cpu_ds_step(_env("TSDEV_DS_GEOM"), _env("TSDEV_DS_OFFLINE_ROOT"))
        ds = None if ds == dst.DS_STEP_MM else ds
    if (vacuum_step, vacuum_turn_cap, ds, ds_long, material_step, eloss_dtype) not in (
            (_VS, _VT, None, 0.0, _MS, None), (_VS, _VT, None, 0.0, _MS, "default")):
        chain = _bench_resident(vacuum_step, vacuum_turn_cap, ds, ds_long, material_step, eloss_dtype)[1]
    if len(prepared) == 3:
        seed = prepared[2]
    if library:
        from . import tslib
        ts, ds = tslib.run_chain_library(chain, tslib._bench_library(chain.dtype), x, p, t, pdg, seed)
    else:
        ts, ds = run_chain(chain, x, p, t, pdg, seed)
    return ts.fate, ds.fate, ds.x, ds.t, ds.foil


def summarize(ts, ds):
    ts_fate, ds_fate, pdg = np.asarray(ts.fate), np.asarray(ds.fate), np.asarray(ts.pdg)
    return dict(n=int(len(ts_fate)),
                ts_fates={name: int(np.sum(ts_fate == i)) for i, name in enumerate(FATES)},
                ts_waits=int(np.sum(np.asarray(ts.waits))), ts_lanes_waited=int(np.sum(np.asarray(ts.waits) > 0)),
                ds_entering_muons=int(np.sum((ts_fate == DS) & (np.abs(pdg) == 13))),
                ds_pions=int(np.sum((ts_fate == DS) & (np.abs(pdg) == 211))),
                ds_fates={name: int(np.sum(ds_fate == i)) for i, name in dst.FATES.items()},
                stops=int(np.sum(ds_fate == 1)), stops_mu_minus=int(np.sum((ds_fate == 1) & (np.asarray(ts.pdg) == 13))))


def _cli_ts_stage(a, selection, settings, eloss_dtype, ap):
    """The CLI's TS stage at its ts_transport_library level, with the reason the record gives: (level, reason)."""
    ts_default = settings == Settings() and (eloss_dtype == "default" or a.dtype == "float32")
    try:
        level = ts_library_level(a.ts_library, ts_default)
    except ValueError as e:
        ap.error(str(e))
    if a.ts_library is not None:
        how = ("--approx ts_transport_library=" if selection.levels["ts_transport_library"] != "platform"
               else "--ts-library ")
        return level, how + a.ts_library
    return level, "platform: " + ("a CPU device with the default TS settings" if level == "library" else
                                  "not a CPU device" if ts_default else "TS settings other than the defaults")


def summarize_library(ts, ds):
    """:func:`summarize` of a library TS stage (tslib.LibraryTS: no waits; the donor levels instead)."""
    ts_fate, ds_fate, pdg = np.asarray(ts.fate), np.asarray(ds.fate), np.asarray(ts.pdg)
    from . import tslib
    level = np.asarray(ts.level)
    return dict(n=int(len(ts_fate)),
                ts_fates={name: int(np.sum(ts_fate == i)) for i, name in enumerate(tslib.FATES)},
                ts_levels={str(k): int(np.sum(level == k)) for k in range(4)},
                ds_entering_muons=int(np.sum((ts_fate == DS) & (np.abs(pdg) == 13))),
                ds_pions=int(np.sum((ts_fate == DS) & (np.abs(pdg) == 211))),
                ds_fates={name: int(np.sum(ds_fate == i)) for i, name in dst.FATES.items()},
                stops=int(np.sum(ds_fate == 1)), stops_mu_minus=int(np.sum((ds_fate == 1) & (pdg == 13))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, nargs="+",
                    help="one or more references; several stream through one resident pass (column batch)")
    ap.add_argument("--gdml", required=True)
    ap.add_argument("--field-config", required=True)
    ap.add_argument("--offline-root", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--ds-geom", required=True, help="Offline geometry file for the DS stage, e.g. geom_run1_a.txt")
    ap.add_argument("--ds-offline-root", default=None, help="default: --offline-root")
    ap.add_argument("--ds-map", required=True, help="DS field map .header")
    ap.add_argument("--arm", choices=("fast", "stock-ds", "saved-ts"), default="fast",
                    help="fast: device TS + DS; stock-ds: DS stage from the reference's stock DS-entrance states; "
                         "saved-ts: DS stage from a saved NumPy TS output (--saved)")
    ap.add_argument("--saved")
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--step", type=float, default=2.5)
    ap.add_argument("--vacuum-step", type=float, default=_VS,
                    help="approximation ts_vacuum_step: steps of up to this length [mm] where the chord crosses no "
                         "material (default %(default)s; 0: the --step step everywhere, level fixed)")
    ap.add_argument("--vacuum-turn-cap", type=float, default=_VT,
                    help="approximation ts_vacuum_step: also cap those steps at this turning angle [rad] "
                         "(default %(default)s, level long; 0: the sagitta cap only, level sagitta)")
    ap.add_argument("--material-step", type=float, default=_MS,
                    help="approximation ts_material_step: at most this much material [mm] per TS step (default "
                         "%(default)s, level fine; 1: level coarse)")
    ap.add_argument("--eloss-dtype", choices=("chain", "float32"), default=None,
                    help="approximation ts_eloss_dtype: float32 samples the TS energy loss in float32 inside a "
                         "float64 chain, chain in the chain's dtype (default: TSDEV_ELOSS_DTYPE, else chain)")
    ap.add_argument("--ds", type=float, default=None,
                    help="approximation ds_step: the DS stage step [mm] (default: 10 mm on a CPU device with the "
                         "library TS, else transport.Params.ds, 5 mm)")
    ap.add_argument("--ds-long", type=float, default=0.0,
                    help="approximation ds_long_step: DS steps of up to this length [mm] in vacuum far from foils, "
                         "absorbers and exits (default 0: the 5 mm step everywhere, level short)")
    ap.add_argument("--ts-library", choices=("transport", "library"), default=None,
                    help="approximation ts_transport_library (--arm fast): the TS stage drawn from the TS library "
                         "(tslib.library_path: TSLIB_PATH, else the shipped library) or transported; default "
                         "(platform): the library on a CPU device with the default TS settings, else transported")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--pool", type=int,
                    help="TS lanes in flight (default: TSDEV_POOL, else 2048 on a CPU and all inputs on a GPU)")
    ap.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    ap.add_argument("--out", required=True)
    from mu2efastsim import approximations
    from .approximations import W1
    approximations.add_arguments(ap)
    a = ap.parse_args(argv)
    from mu2efastsim import devloops
    devloops.select("W1")       # before the platform check below creates the JAX backend (load_chain repeats it)
    try:
        selection = approximations.from_args(a, W1)
        selection.apply_namespace(a, ap)
    except ValueError as e:
        ap.error(str(e))
    if a.arm == "stock-ds":
        selection.set_effective("ts_transport", "stock_ds_entrance", "--arm stock-ds")
    if a.vacuum_step <= a.step:      # the vacuum step only runs when it is longer than the step
        selection.set_effective("ts_vacuum_step", "fixed", "--vacuum-step <= --step")
    elif a.vacuum_turn_cap <= 0:
        selection.set_effective("ts_vacuum_step", "sagitta", "--vacuum-turn-cap 0")
    if not a.material_step > 0:
        ap.error("--material-step must be above 0")
    if a.material_step > _MS:              # the record names the level; meta keeps the value (material_step_mm)
        selection.set_effective("ts_material_step", "coarse", f"--material-step {a.material_step:g}")
    eloss_dtype = ELOSS_DTYPE if a.eloss_dtype is None else {"chain": "default"}.get(a.eloss_dtype, a.eloss_dtype)
    _loss_dtype(eloss_dtype)
    if a.dtype == "float32" or eloss_dtype == "default":   # float32 chain: the sampler runs in float32 at any level
        selection.set_effective("ts_eloss_dtype", "chain", "float32 chain" if a.dtype == "float32"
                                else "--eloss-dtype chain")
    else:
        selection.set_effective("ts_eloss_dtype", "float32", "--eloss-dtype float32" if a.eloss_dtype
                                else "TSDEV_ELOSS_DTYPE=float32")
    settings = Settings(step_mm=a.step, vacuum_step_mm=a.vacuum_step, vacuum_turn_cap=a.vacuum_turn_cap,
                        material_step_mm=a.material_step)
    library = None
    t0 = time.perf_counter()
    ref = load_references(a.reference, a.limit)
    if a.arm == "fast":
        level, why = _cli_ts_stage(a, selection, settings, eloss_dtype, ap)
        if level == "library":
            from . import tslib
            ident = tslib.ts_identity(a.gdml, a.field_config, a.offline_root, a.maps, settings)
            try:
                path, pin = tslib.library_path(identity=ident)
                library = tslib.load(path, ident, pin)
                refused = tslib.domain_refusals(library, ref["x"], ref["p"], ref["pdg"])
                if refused:
                    raise tslib.OutOfDomain(tslib.NAME, ", ".join(refused), np.arange(sum(refused.values())))
            except (LookupError, OSError, ValueError) as e:    # registry, download, mismatch, content, domain
                if a.ts_library == "library" or selection.levels["ts_transport_library"] == "library":
                    raise SystemExit(f"tsdevice: the TS library cannot serve this run ({e}); transport the TS with "
                                     "--approx ts_transport_library=transport")
                library, level, why = None, "transport", f"platform: no usable TS library ({str(e)[:160]})"
        selection.set_effective("ts_transport_library", level, why)
        ds_selected = selection.levels["ds_step"]
        if library is not None and a.ds is None and _on_cpu():    # approximation ds_step, platform: the library chain
            a.ds = w1_cpu_ds_step(a.ds_geom, a.ds_offline_root or a.offline_root)
            why_ds = "platform: the library TS on a CPU device"
        else:
            why_ds = f"--ds {a.ds:g}" if a.ds is not None else "platform: the library TS, not on a CPU device"
        if ds_selected == "platform" and (library is not None or a.ds is not None):
            step = dst.DS_STEP_MM if a.ds is None else float(a.ds)
            lvl = {5.0: "fine", 10.0: "coarse"}.get(step)
            if lvl is not None:
                selection.set_effective("ds_step", lvl, why_ds)
    elif a.ts_library == "library":
        ap.error(f"--arm {a.arm} has no TS stage to draw from the library")
    chain = load_chain(a.gdml, a.field_config, a.offline_root, a.maps, a.ds_geom, a.ds_offline_root or a.offline_root,
                       a.ds_map, settings,
                       ds_prm=_ds_params(a.ds, a.ds_long), pool=a.pool, dtype=a.dtype, eloss_dtype=eloss_dtype)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = dict(id=ref["id"], shard=ref["shard"], pdg_in=ref["pdg"], batch=ref["batch"])
    if a.arm == "fast" and library is not None:
        cap = os.environ.get("TSLIB_WINDOW_CAP")
        dl = tslib.to_device(library, a.dtype, window_cap=int(cap) if cap else None)
        ts, ds = tslib.run_chain_library(chain, dl, ref["x"], ref["p"], ref["t"], ref["pdg"], a.seed)
        meta = summarize_library(ts, ds)
        meta["ts_library"] = dict(name=tslib.NAME, file=Path(path).name, pinned=pin is not None,
                                  content_hash=pin or tslib.content_hash(path))
        out.update({f"ts_{k}": np.asarray(v) for k, v in ts._asdict().items()})
        pdg_ds = np.asarray(ts.pdg)
    elif a.arm == "fast":
        ts, ds = run_chain(chain, ref["x"], ref["p"], ref["t"], ref["pdg"], a.seed)
        meta = summarize(ts, ds)
        out.update({f"ts_{k}": np.asarray(v) for k, v in ts._asdict().items() if k != "hist"})
        pdg_ds = np.asarray(ts.pdg)
    else:
        if a.arm == "stock-ds":
            src = {k: ref[f"stock_{k}"] for k in ("x", "p", "t", "pdg")}
            enter = ref["stock_reached"] & (np.abs(ref["stock_pdg"]) == 13)
        else:
            with np.load(a.saved) as d:
                if not np.array_equal(d["id"], ref["id"]):
                    raise ValueError("saved TS output rows differ from the reference")
                src = {k: d[k] for k in ("x", "p", "t", "pdg")}
                enter = (d["fate"] == DS) & (np.abs(d["pdg"]) == 13)
        x = np.where(enter[:, None], src["x"], np.array([-3904.0, 0.0, 4179.0]))
        p = np.where(enter[:, None], src["p"], np.array([0.0, 0.0, 50.0]))
        pdg = np.where(enter, src["pdg"], 13)
        ds = run_ds_only(chain, x, p, np.where(enter, src["t"], 0.0), pdg, enter, a.seed)
        pdg_ds = pdg
        meta = dict(n=int(len(enter)), ds_entering_muons=int(enter.sum()),
                    ds_fates={name: int(np.sum(np.asarray(ds.fate) == i)) for i, name in dst.FATES.items()},
                    stops=int(np.sum(np.asarray(ds.fate) == 1)))
    out.update({f"ds_{k}": np.asarray(v) for k, v in ds._asdict().items()})
    out["pdg_ds"] = np.asarray(pdg_ds)
    jax.block_until_ready(ds.fate)
    meta.update(arm=a.arm, seed=a.seed, step_mm=a.step, vacuum_step_mm=a.vacuum_step,
                vacuum_turn_cap=a.vacuum_turn_cap, material_step_mm=a.material_step, eloss_dtype=eloss_dtype,
                ds_step_mm=dst.Params().ds if a.ds is None else a.ds,
                ds_long_mm=a.ds_long, dtype=a.dtype, load_s=load_s,
                run_s=time.perf_counter() - t0,
                device=str(jax.devices()[0]), ds_geom=a.ds_geom, approximations=selection.record(),
                layout=dict(dedx_fraction=dedx_fraction(), ts_chunk=ts_chunk(), pool=a.pool or default_pool(),
                            ds_gather=ds_gather(), min_bucket=default_min_bucket(), field_reuse=FIELD_REUSE,
                            vacuum_first=VACUUM_FIRST))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, meta=json.dumps(meta), **out)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
