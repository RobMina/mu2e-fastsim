"""Expected photoelectrons per counter end for a crossing of a designed counter (the "scaled optics" model).

The stock response (MakeCrvPhotons) reads photon arrival probabilities from a lookup table made for one counter
cross-section and fiber (v6: 19.28 x 50.84 mm scintillator core, two 1.4 mm fibers 26 mm apart) and one length.
For a designed counter this model:
  1. maps the local point into the table: thickness and width scaled by the ratio of scintillator cores (the coating
     around the core gives no light, as in stock), length by the distance to the read-out end; beyond the table's
     length the last bin is extended with the table's own attenuation length (photons.table_propagation);
  2. multiplies the arrival probability by a capture factor (d / d_stock)^alpha_d x (P_table / P_core)^alpha_g:
     alpha_d from the stock pair of fiber yields (CRV-T 1.8 mm 39794 vs 1.4 mm 30482 photons/MeV, the way stock
     itself models the fiber), P the core perimeter (light reaching the fibers falls with the reflecting surface);
  3. mean number of photons: yield x photon_yield_scale x visible energy (Bethe mean x path), the visible energy
     spread evenly along the chord; photoelectrons per arrival from the SiPM model (fire probability at the
     overvoltage, the 4 x 4 dead centre, mean cross-talk), times a calibration scale fitted to the full chain at the
     nominal design (pe_scale, default 1).
Cherenkov light and fluctuations of the visible energy are not modelled (folded into pe_scale at nominal).
Steps 1-2 are an approximation with no stock counterpart: new lookup tables from the stock optical simulation are
the stock alternative.

``table_mode="native"`` is that alternative: the counter's own tables (crvfastsim.lookupgen, made for its
cross-section and fiber) are read at the local point itself, with no capture factor; the sector yield is taken back
to the 1.4 mm fiber the tables are normalised to (yield x (1.4 / stock fiber)^alpha_d), and ``native_model_scale``
puts the generator's optical model on the scale of the released tables that photon_yield_scale and pe_scale were set
with (default 1 / 1.164, current / v6 scintillation light on the stock 3200 mm counter, docs/lookupgen.md). Native
mode reads triangular counters (module.py): x from the centroid towards the apex (orient u + T / 6), |y|, one fiber;
it is the only mode that does.

The model is scintfibrefastsim.response.optics (experiment-neutral: every constant an argument); this module binds the
Mu2e constants (coating, fibre diameters, stopping power in polystyrene, the SiPM PE per arrival) and reads the Mu2e
lookup tables (TableModel.from_lookup).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scintfibrefastsim.response import optics as _O
from scintfibrefastsim.response.optics import (C_MM_NS, DELAY_STATS, N_SAMPLES, TABLE_MODES,  # noqa: F401
                                               arrival_moments)

from mu2efastsim import eloss, materials
from ..response import photons as PH
from ..response import sipm as SI

FIBER_ALPHA = math.log(39794.0 / 30482.0) / math.log(1.8 / 1.4)
COATING = (0.26, 0.25)   # mm: counter half thickness / half width minus the v6 table's scintillator core (19.80 x 51.34)
V6_OVER_CURRENT = 1.0 / 1.164   # released (v6) over generated (current model) scintillation light, docs/lookupgen.md
NATIVE_FIBER = 1.4        # mm: the fiber diameter the generated (native) tables are normalised to


@dataclass(frozen=True)
class OpticsConfig(_O.OpticsConfig):
    alpha_d: float = FIBER_ALPHA
    alpha_g: float = 1.0
    photon_yield_scale: float = 0.84     # Run 2 CrvPhotons photonYieldScaleFactor
    pe_scale: float = 1.0                # calibration to the full chain at the nominal design
    aging: float = 1.0                   # light-yield factor (1 = new)
    table_mode: str = "scaled"           # "scaled": stock tables scaled to the counter; "native": its own tables
    native_model_scale: float = V6_OVER_CURRENT   # native tables: generated optical model -> released-table scale


def pe_per_arrival(s=SI.MU2E_CRV_SIPM):
    """Mean PE per photon reaching a SiPM: fire probability at Vov, active pixel fraction, mean cross-talk."""
    fire = s.p1 * (1.0 - math.exp(-s.overvoltage / s.p2))
    active = 1.0 - 16.0 / (s.n_pixels_x * s.n_pixels_y)
    return fire * active / (1.0 - s.cross_talk)


def dedx_polystyrene(p_mu):
    """Restricted (no cut) Bethe mean stopping power of a muon of momentum p_mu [MeV/c] in polystyrene [MeV/mm]."""
    return eloss.dedx_restricted(materials.POLYSTYRENE, p_mu, np.inf)


def _mu2e(**kw):
    return dict(dedx=dedx_polystyrene, pe_per_arrival=pe_per_arrival(), **kw)


class TableModel(_O.TableModel):
    """scintfibrefastsim TableModel read from a Mu2e lookup table (crvfastsim.response.lookup)."""

    @classmethod
    def from_lookup(cls, L):
        E = L.edges
        nx, ny, nz = len(E["x"]) - 1, len(E["y"]) - 1, len(E["z"]) - 1
        p = L.tables["scint"].prob.astype(np.float64).reshape(nx, ny, nz)
        inv_v, atten = PH.table_propagation(L)
        return cls(L.name, p, E["x"], E["y"], E["z"], (L.half_thickness, L.half_width, L.half_length),
                   atten, int(L.reflector), bool(E["x"][0] >= 0), bool(E["y"][0] >= 0), float(inv_v),
                   {k: v.reshape(nx, ny, nz) for k, v in delay_stats(L).items()})


def delay_stats(L, chunk=1 << 18):
    """Per-bin photon delay statistics of the scintillation table of a Mu2e lookup table (scintfibrefastsim
    delay_stats, with the table's fiber decay time and emission weights)."""
    T = L.tables["scint"]
    tau = float(getattr(L, "fiber_decay_time", 0.0) or 0.0)
    return _O.delay_stats(T.delays, T.emis if tau > 0 else None, tau, chunk)


def capture_factor(t, w, d, d_stock, tab, cfg):
    return _O.capture_factor(t, w, d, d_stock, tab, cfg, COATING)


def expected_pe(local_in, local_out, halflen, p_mu, table, yield_per_mev, d, d_stock, sides, cfg=OpticsConfig(),
                dtype=np.float64, times=None, n_samples=N_SAMPLES):
    """[n, 2] expected PE at the -l end (side 0) and the +l end (side 1), summed over the two fibers, for chords from
    local_in to local_out (counter-local thickness, width, length, mm) of counters with half lengths halflen [n, 3];
    p_mu [n] muon momentum [MeV/c]; sides: the read-out sides (module.readout_sides). Unread sides are 0.
    times: None, or a DELAY_STATS key: also return the photon arrival time at each end relative to the chord's entry
    (arrival_moments): (pe, t [n, 2], var [n, 2]). n_samples: points per chord (1 for a point deposit)."""
    return _O.expected_pe(local_in, local_out, halflen, p_mu, table, yield_per_mev, d, d_stock, sides, cfg, dtype,
                          times, n_samples, **_mu2e(coating=COATING))


def light_yield_profile(halflen, table, yield_per_mev, d, d_stock, sides, cfg=OpticsConfig(), npos=25,
                        p_mu=1000.0, dtype=np.float64):
    """Expected PE of the better-read end for a muon crossing the counter at normal incidence through its width centre,
    at npos positions along the length (50 mm from each end): [npos]."""
    return _O.light_yield_profile(halflen, table, yield_per_mev, d, d_stock, sides, cfg, npos, p_mu, dtype,
                                  **_mu2e(coating=COATING))


def native_yield(yield_per_mev, d_stock, cfg=OpticsConfig()):
    """Sector scintillation yield taken back to the 1.4 mm fiber the generated tables are normalised to."""
    return _O.native_yield(yield_per_mev, d_stock, cfg, NATIVE_FIBER)


check_native_table = _O.check_native_table


def expected_pe_native(local_in, local_out, halflen, p_mu, table, yield_per_mev, d_stock, sides, orient,
                       cfg=OpticsConfig(), dtype=np.float64, times=None, n_samples=N_SAMPLES):
    """expected_pe with the counter's own table (``table_mode`` "native", module docstring). orient [n]: 0 for
    rectangles (two fibers, the table frame is the counter frame), +1 / -1 for triangular prisms (one fiber; table
    x = orient u + T / 6, |y|). Points in the coating give no light. times: as expected_pe."""
    return _O.expected_pe_native(local_in, local_out, halflen, p_mu, table, yield_per_mev, d_stock, sides, orient,
                                 cfg, dtype, times, n_samples, **_mu2e(d_table=NATIVE_FIBER))


def light_yield_profile_native(halflen, table, yield_per_mev, d_stock, sides, triangle, cfg=OpticsConfig(),
                               npos=25, p_mu=1000.0, dtype=np.float64):
    """light_yield_profile with the counter's own table. Rectangles: the same crossing (normal incidence through the
    width centre, between the two fibers). Triangles: the layer crossing midway between neighbouring fibers (a
    quarter width from a prism's centre line), half its height in each of the two prisms it crosses; per end the
    two are summed (the finder's same-plus-adjacent sum), then the better end is taken."""
    return _O.light_yield_profile_native(halflen, table, yield_per_mev, d_stock, sides, triangle, cfg, npos, p_mu,
                                         dtype, **_mu2e(d_table=NATIVE_FIBER))


# Device light: scintfibrefastsim.response.optics_jax with the Mu2e constants (FomConfig.light_backend).
LIGHT_BACKENDS = ("numpy", "jax", "auto")
_DEVICE_TABLES = {}


_TWIN = []


def twin_available():
    """JAX and scintfibrefastsim's optics_jax import (the "auto" light backend falls back to numpy otherwise)."""
    if not _TWIN:
        try:
            from scintfibrefastsim.response import optics_jax  # noqa: F401
            _TWIN.append(True)
        except Exception:
            _TWIN.append(False)
    return _TWIN[0]


def light_backend(backend):
    """The light backend: "numpy" (the reference, one call per sector), "jax" (every sector's rows in one device call,
    scintfibrefastsim.response.optics_jax; equal to numpy up to float rounding) or "auto" (jax when JAX and the
    twin are installed, else numpy)."""
    if backend not in LIGHT_BACKENDS:
        raise ValueError(f"light backend {backend!r}: expected one of {LIGHT_BACKENDS}")
    if backend == "auto":
        return "jax" if twin_available() else "numpy"
    return backend


def device_tables(tables):
    """optics_jax.DeviceTables holding at least these TableModels. The set grows: a call whose tables are all in the
    last set reuses it (no new upload, no new compile shape), otherwise the last set's tables plus the new ones are
    stacked. Tables are copied to the device when stacked: a TableModel changed in place afterwards is not seen
    (Context.table_for only adds new table objects)."""
    from scintfibrefastsim.response import optics_jax as OJ
    tables = tuple(tables)
    last = _DEVICE_TABLES.get("last")
    if last is not None:
        held = {id(t): t for t in last.tables}
        if all(held.get(id(t)) is t for t in tables):
            return last
    have = list(last.tables) if last is not None else []
    if len(have) > 64:                     # bounded: start again from this call's tables
        have = []
    seen = {id(t) for t in have}
    dt = OJ.DeviceTables(have + [t for t in tables if id(t) not in seen])
    _DEVICE_TABLES["last"] = dt
    return dt


class LightBatch:
    """expected_pe / expected_pe_native calls of several sectors (rows r of the caller's arrays), evaluated together
    in one device call by run(): the same values as the per-sector calls, up to float rounding."""

    def __init__(self):
        self._calls = []

    def scaled(self, r, local_in, local_out, halflen, p_mu, table, yield_per_mev, d, d_stock, sides, cfg):
        """expected_pe of rows r (same arguments)."""
        self._calls.append(("scaled", r, (local_in, local_out, halflen, p_mu, table, yield_per_mev, d, d_stock, sides,
                                          cfg), None))

    def native(self, r, local_in, local_out, halflen, p_mu, table, yield_per_mev, d_stock, sides, orient, cfg,
               post=None):
        """expected_pe_native of rows r (same arguments); post: None, or a per-row factor [len(r)] (in the device
        float) applied to the PE afterwards."""
        self._calls.append(("native", r, (local_in, local_out, halflen, p_mu, table, yield_per_mev, d_stock, sides,
                                          orient, cfg), post))

    def run(self, n, dtype, times=None, n_samples=N_SAMPLES):
        """PE [n, 2] (dtype) of the collected rows (others 0); with times (pe, t [n, 2], var [n, 2]) as the
        per-sector callers return them (t and var float64 arrays of device-float values)."""
        from scintfibrefastsim.response import optics_jax as OJ
        pe = np.zeros((n, 2), dtype)
        tm, tv = np.zeros((n, 2)), np.zeros((n, 2))
        calls = [c for c in self._calls if len(c[1])]
        if not calls:
            return pe if times is None else (pe, tm, tv)
        dt = device_tables({id(c[2][4]): c[2][4] for c in calls}.values())
        rows = []
        for kind, _, a, _ in calls:
            if kind == "scaled":
                rows.append(OJ.scaled_rows(dt, *a, dtype, **_mu2e(coating=COATING)))
            else:
                rows.append(OJ.native_rows(dt, *a, dtype, **_mu2e(d_table=NATIVE_FIBER)))
        out = OJ.light(dt, OJ.concat_rows(rows), n_samples, times, dtype)
        o = out if times is None else out[0]
        s = 0
        for _, r, _, post in calls:
            m = len(r)
            got = o[s:s + m]
            pe[r] = got if post is None else got * post[:, None]
            if times is not None:
                tm[r], tv[r] = out[1][s:s + m], out[2][s:s + m]
            s += m
        return pe if times is None else (pe, tm, tv)
