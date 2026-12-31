"""K2 Asimov Fisher forecast of the CRV response calibration, with the alignment geometry block (stage K2 / K6 of the
calibration-from-data plan).

Which response and calibration constants does a cosmic track sample constrain, and how strongly are they coupled to
the alignment geometry? This module answers it before any fit, from the expected information at nominal values
(Asimov data). Nothing is fitted and no detector data is read: the design is a set of straight tracker lines (where
the tracks cross the CRV) plus a bias-scan layout.

**Cosmic block.** Each line crosses the top sectors (EX, T1, T2); every crossing of a bar entering and leaving through
the two broad faces inside an edge margin gives one row per SiPM (as ``ex_observations``). The expected-mode response
(``response.expected``) gives the expected log PE ``q`` and mean time ``t`` per row. The row model is the censored
crossing likelihood of the expected EX fit (``ex_expected``, mu2e-fastsim #490/#492)::

    m     = q + e[c] (+ overvoltage terms at other bias settings)     e[c]: per-channel log efficiency x gain
    mu_q  = m - v / 2,  v = sigma_0^2 + excess exp(-m)                  (log-normal mean match, "jensen")
    mu_t  = t + o[c]                                                     o[c]: per-channel time offset
    selection: log PE >= log(threshold[sector]) + tau_thr[sector], |time - mu_t(nominal)| <= window

Its expected information per row in the predictors (``hepsimlib.likelihood.censored.censored_information``) is
chained to the parameters. Geometry enters through the chord of each crossing: the line is moved as
``tmplfit.crossing`` moves it (per-sector tracker pose about the sector centre, slope scales e_x, e_z) and each top
module may be translated; the chord end points, times and length are exact functions of the geometry, and the expected
response is evaluated on them with JAX. Every response row depends on its own crossing only, so the Jacobian of all rows
in the per-crossing chord inputs comes from a few forward-mode tangents.

**Scan block.** Per channel and bias step of the scans, the dark-pulse charge spectrum (Borel cross-talk, Gaussian
n-cell peaks; ``hepsimlib.likelihood.spectra``) and the delay spectrum of the next pulse (dark rate and afterpulses),
binned Poisson information. The law (user decision 2026-12-17): gain = s[c] (B - B_bd[c]) with V_bd and the slope per
channel; cross-talk lambda = a V + b V^2, dark rate = r1 V + r2 V^2 and afterpulse probability ap V per FEB, with
V = B - B_bd[c] in bias-DAC units; the PDE p1 (1 - exp(-V / p2)) with p2 in DAC units (global), p1 in the efficiency.
Pedestal and the two peak widths are per-channel nuisances.

**Gauges.** The per-channel log efficiency e[c] carries the light yield: a sector's yield is reported as the mean of
e[c] over its channels (the #492 gauge, mean log gain = 0 with the yield carrying it); the absolute PE scale adds the
scan's error on the gain at the operating point. The tracker-CRV time offset (tmplfit's tau) is the mean of o[c] and is
not a geometry parameter here. Module translations are relative to their sector: per sector and axis, the translations
of the modules with crossings sum to zero. ``combine`` imposes this exactly by eliminating the last such module (its
translation is minus the sum of the others; ``report`` gives its error from theirs). A penalty on the sum cannot do
it: a weight large enough to pin the sum fills the module diagonals, and the relative information then sits below the
null threshold of the unit-diagonal metric.

**Linear-limit approximation.** The overvoltage enters the cosmic rows (only at bias settings other than the operating
one) as the factor PDE(V) / (1 - lambda(V)) relative to nominal, the low-occupancy limit of the SiPM model (cosmic MIPs
fire a few % of the pixels). Dark-count accidentals in the cosmic rows are left out (rate x window x P(n >= threshold),
negligible at thresholds of several PE).

Outputs (``forecast``): Cramér-Rao errors per parameter (per-channel ones as distributions), the weakest
eigen-directions, block correlations, and the joint-vs-sequential assessment of geometry and response
(``hepsimlib.fit.fisher.sequential_assessment``). The information is additive over lines: ``partial`` computes the
cosmic information of one shard of lines and ``combine`` adds shards, the scan block and the alignment block.
"""
from __future__ import annotations

import argparse
import json
import zlib
from dataclasses import asdict, dataclass, field

import numpy as np

SCHEMA = "mu2e-crv-k2-forecast-v1"
C_MM_NS = 299.792458
MUON_PDG = 13
DET_X_OFFSET = -3904.0
TOP_SECTORS = ("EX", "T1", "T2")
TOP_MODULES = ("EX0", "EX1", "EX2", "EX3", "T10", "T11", "T20", "T21")
POSE = ("ax", "ay", "az", "wx", "wy", "wz")
MODULE_DOF = ("dthick", "dwidth", "dlength")
ROW_PREDICTORS = 6              # mu_logq, mu_t, log_sigma_q, log_sigma_t, walk, log_threshold
SMEAR_ROW_MODEL = "line_profile"  # track-position offset: information averaged over it, profiled per line
N_LOCAL = 9                     # per-crossing chord inputs: start (3), end (3) in the bar frame, t0, t1, length
BLOCK = ("e", "o", "B_bd", "s", "ped", "sigma0", "sigma1")   # per-channel nuisances
FEB_LAW = ("xt_a", "xt_b", "dark_r1", "dark_r2", "ap")


@dataclass
class Nominal:
    """Nominal (Asimov) values: user decision 2026-12-17, stock simulation values; widths and cuts as the #492 pilot."""
    threshold_pe: float = 5.0
    window_ns: float = 10.0
    sigma_log_pe: float = 0.25
    excess_noise: float = 1.0
    sigma_time_ns: float = 2.0
    walk_ns_per_log_pe: float = 0.8
    margin_mm: float = 5.0
    p_mu: float = 1000.0
    log_pe_ref: float = 3.5               # walk reference log PE (about the median of KPP EX crossings)
    t1_reflectivity: float = 0.9          # far-end reflector of the one-ended T1 bars, two-exponential model
    # SiPM law in bias-DAC units: stock V_ov 3.0 V, p2 2.7 V at an assumed 20 mV/DAC
    volts_per_dac: float = 0.020
    overvoltage_v: float = 3.0
    p2_v: float = 2.7
    cross_talk: float = 0.04
    dark_rate_per_ns: float = 1e-4
    afterpulse_prob: float = 0.0          # stock TrapType0/1Prob = 0
    trap_lifetimes_ns: tuple = (5.0, 50.0)
    trap_weights: tuple = (0.14, 0.06)    # share only (prolog comment ratio)
    b_op_dac: float = 2747.0              # operating bias; V_bd = b_op - V_ov / volts_per_dac
    # scan design (ECL 5456 / 5566): bias DAC steps
    scan_a: tuple = tuple(0xa64 + 0x19 * k for k in range(8))
    scan_b: tuple = tuple(0xa6a + 0x8 * k for k in range(21))
    pulses_per_channel_run: float = 3e4   # dark pulses per channel per scan run at the operating point (assumed)
    spe_threshold: float = 0.35           # recording threshold, operating-point SPE units
    spe_sigma0: float = 0.12
    spe_sigma1: float = 0.08
    spe_edges: tuple = (0.35, 6.0, 0.05)
    delay_edges_ns: tuple = (150.0, 2000.0, 50.0)
    cosmic_bias_offsets: tuple = ()       # ((delta B [DAC], fraction of the cosmic sample), ...): scenario S2

    @property
    def v_op(self):
        return self.overvoltage_v / self.volts_per_dac

    @property
    def p2(self):
        return self.p2_v / self.volts_per_dac


# ---------------------------------------------------------------------------------------------------------------------
# Lines and crossings

def lines_to_mu2e(lines, detector_z0_mm):
    """(points at y = 0 [n, 3], directions (sx, 1, sz) [n, 3], t0 [n]) in the Mu2e frame from detector-frame lines
    ``x0, z0, t0, sx, sz`` (the y = 0 form of the tracker-CRV dumps)."""
    x0, z0 = np.asarray(lines["x0"], float), np.asarray(lines["z0"], float)
    p = np.stack([x0 + DET_X_OFFSET, np.zeros_like(x0), z0 + detector_z0_mm], 1)
    d = np.stack([np.asarray(lines["sx"], float), np.ones_like(x0), np.asarray(lines["sz"], float)], 1)
    return p, d, np.asarray(lines["t0"], float)


def body_of_bar(geom):
    """Alignment body per bar: index into TOP_MODULES (-1 for other sectors)."""
    names = list(geom.sector_names)
    out = np.full(geom.nbars, -1)
    for k, nm in enumerate(TOP_MODULES):
        sec, mod = nm[:2], int(nm[2])
        if sec in names:
            out[(geom.sector == names.index(sec)) & (geom.module == mod)] = k
    return out


def sector_centres(geom):
    """Bounding-box centre of each top sector's bars (Mu2e frame): the pivot of the pose rotations."""
    names = list(geom.sector_names)
    out = {}
    for s in TOP_SECTORS:
        if s not in names:
            continue
        m = geom.sector == names.index(s)
        lo = (geom.center[m] - geom.halflen[m]).min(0)
        hi = (geom.center[m] + geom.halflen[m]).max(0)
        out[s] = 0.5 * (lo + hi)
    return out


def crossings(p, d, geom, margin_mm, sectors=TOP_SECTORS):
    """Bars each line crosses through both broad faces inside ``margin_mm`` of the edges (across and along the bar),
    one per (line, sector, layer): arrays ``line``, ``bar``."""
    names = list(geom.sector_names)
    L, B = [], []
    for s in sectors:
        if s not in names:
            continue
        isec = names.index(s)
        for layer in np.unique(geom.layer[geom.sector == isec]):
            idx = np.flatnonzero((geom.sector == isec) & (geom.layer == layer))
            ta, wa, la = geom.local_to_world[idx[0]]
            order = idx[np.argsort(geom.center[idx, wa])]
            cw = geom.center[order, wa]
            hw = geom.halflen[order, wa]
            plane = geom.center[order[0], ta]
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = (plane - p[:, ta]) / d[:, ta]
            X = p + lam[:, None] * d
            k = np.clip(np.searchsorted(cw, X[:, wa]), 1, len(cw) - 1)
            k = np.where(np.abs(X[:, wa] - cw[k - 1]) < np.abs(X[:, wa] - cw[k]), k - 1, k)
            bar = order[k]
            half = geom.halflen[bar]
            u = d / np.linalg.norm(d, axis=1, keepdims=True)
            dh = half[:, ta] / np.abs(u[:, ta])
            rel = X - geom.center[bar]
            ok = (np.isfinite(lam) & (np.abs(u[:, ta]) > 1e-9)
                  & (np.abs(rel[:, wa]) + dh * np.abs(u[:, wa]) < hw[k] - margin_mm)
                  & (np.abs(rel[:, la]) + dh * np.abs(u[:, la]) < half[:, la] - margin_mm))
            L.append(np.flatnonzero(ok))
            B.append(bar[ok])
    return np.concatenate(L).astype(np.int64), np.concatenate(B).astype(np.int64)


def feb_of_channel(geom, roc=None, feb=None):
    """FEB label per channel (the per-FEB SiPM laws). With ``roc`` and ``feb`` per channel (Offline's CRVOrdinal map,
    the one reco applies: ``crv_conditions`` columns roc/feb from ``extracted_v04.txt``, user decision 2026-12-21)
    the label is the index of the channel's (roc, feb) in sorted order, and channels without a map entry (absent
    SiPMs; roc or feb < 0) get -1. Without them, the approximation of the synthetic layouts: 64 channels = one module
    end, two layers, (body, end, layer // 2)."""
    nch = 4 * geom.nbars
    if roc is not None or feb is not None:
        if roc is None or feb is None:
            raise ValueError("give both roc and feb")
        roc, feb = (np.asarray(x, np.int64) for x in (roc, feb))
        if roc.shape != (nch,) or feb.shape != (nch,):
            raise ValueError(f"roc and feb need one entry per channel ({nch})")
        ok = (roc >= 0) & (feb >= 0)
        out = np.full(nch, -1, np.int64)
        if ok.any():
            _, inv = np.unique(np.stack([roc[ok], feb[ok]], 1), axis=0, return_inverse=True)
            out[ok] = inv.ravel()
        return out
    ch = np.arange(nch)
    bar, sipm = ch // 4, ch % 4
    key = np.stack([geom.sector[bar], geom.module[bar], sipm % 2, geom.layer[bar] // 2], 1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.ravel()


def check_feb_labels(feb_all, present, geom, sectors=TOP_SECTORS):
    """Refuse a channel map that leaves a SiPM of the ``sectors`` without a FEB: ``feb_all`` the labels of
    :func:`feb_of_channel`, ``present`` the physical sensors (``readout.sensor_mask``). A conditions CSV built without
    ``--ordinal`` (roc/feb all -1), or a map of another geometry, fails here instead of after the forward."""
    feb_all, present = np.asarray(feb_all), np.asarray(present, bool)
    nch = 4 * geom.nbars
    if feb_all.shape != (nch,) or present.shape != (nch,):
        raise ValueError(f"FEB labels and sensor mask need one entry per channel ({nch})")
    names = list(geom.sector_names)
    top = np.isin(geom.sector, [names.index(s) for s in sectors if s in names])
    bad = np.flatnonzero(np.repeat(top, 4) & present & (feb_all < 0))
    if len(bad):
        raise ValueError(f"{len(bad)} SiPMs of {'/'.join(sectors)} have no FEB in the channel map (first: channel "
                         f"{bad[0]}): build the conditions CSV with crv_conditions --ordinal")


# ---------------------------------------------------------------------------------------------------------------------
# Geometry parameters and the traced chord

def geometry_names():
    names = [f"{s}.{p}" for s in TOP_SECTORS for p in POSE] + ["e_x", "e_z"]
    return names + [f"{m}.{d}" for m in TOP_MODULES for d in MODULE_DOF]


N_GEO = len(geometry_names())


def _rot(w):
    import jax.numpy as jnp
    a, b, c = 1e-3 * w[0], 1e-3 * w[1], 1e-3 * w[2]
    one, zero = jnp.ones_like(a), jnp.zeros_like(a)
    Rx = jnp.array([[one, zero, zero], [zero, jnp.cos(a), -jnp.sin(a)], [zero, jnp.sin(a), jnp.cos(a)]])
    Ry = jnp.array([[jnp.cos(b), zero, jnp.sin(b)], [zero, one, zero], [-jnp.sin(b), zero, jnp.cos(b)]])
    Rz = jnp.array([[jnp.cos(c), -jnp.sin(c), zero], [jnp.sin(c), jnp.cos(c), zero], [zero, zero, one]])
    return Rz @ Ry @ Rx


def chord_inputs(theta, p, d, t0, sec, body, centre, l2w, half_t, centre_s, beta):
    """Per crossing (JAX): the chord through its bar for geometry ``theta`` [N_GEO] -> [n, N_LOCAL] (start and end in
    the bar frame (thickness, width, length), t0 and t1 at them, chord length).

    ``p``, ``d`` [n, 3] the line (Mu2e frame, d_y = 1), ``t0`` its time at y = 0; ``sec`` [n] sector index into
    TOP_SECTORS; ``body`` [n] index into TOP_MODULES; ``centre`` [n, 3] the bar centre, ``l2w`` [n, 3] its axes,
    ``half_t`` [n] its half thickness; ``centre_s`` [3 sectors, 3] the pose pivots. The line moves as in
    ``tmplfit.crossing``: slopes scaled by (1 + e) about y = 0, then T^-1 of the sector pose (rotation about the sector
    centre, translation a); a module translation moves its bars, i.e. the line by minus it in the bar frame. The start
    is the upper broad face (the muon goes down) and the time runs at beta c."""
    import jax.numpy as jnp
    pose = theta[:18].reshape(3, 6)
    ex, ez = theta[18], theta[19]
    mod = theta[20:].reshape(8, 3)
    n = p.shape[0]
    R = jnp.stack([_rot(pose[k, 3:]) for k in range(3)])[sec]                        # [n, 3, 3]
    a = pose[sec, :3]
    c = centre_s[sec]
    q = jnp.einsum("ni,nij->nj", p - c - a, R) + c                                   # p @ R
    dd = jnp.stack([d[:, 0] * (1 + ex), d[:, 1], d[:, 2] * (1 + ez)], 1)
    dd = jnp.einsum("ni,nij->nj", dd, R)
    rows = jnp.arange(n)
    # module translation in the bar frame -> world, applied to the line with a minus sign
    dm = jnp.where(body[:, None] >= 0, mod[jnp.maximum(body, 0)], 0.0)                 # [n, 3] (thick, width, length)
    shift = jnp.zeros((n, 3), dd.dtype)
    for j in range(3):
        shift = shift.at[rows, l2w[:, j]].add(dm[:, j])
    q = q - shift
    ta = l2w[:, 0]
    qt, dt_ = q[rows, ta], dd[rows, ta]
    ct = centre[rows, ta]
    up = jnp.where(dt_ > 0, 1.0, -1.0)
    lam_in = (ct + up * half_t - qt) / dt_                                           # upper face (larger y)
    lam_out = (ct - up * half_t - qt) / dt_
    # keep "in" the face nearer larger y: for d_y = 1 (moved d_y ~ 1) larger lambda is higher
    swap = lam_in < lam_out
    lam_in, lam_out = jnp.where(swap, lam_out, lam_in), jnp.where(swap, lam_in, lam_out)
    P_in = q + lam_in[:, None] * dd
    P_out = q + lam_out[:, None] * dd
    norm = jnp.sqrt(jnp.sum(dd * dd, 1))
    v = beta * C_MM_NS
    t_in = t0 - lam_in * norm / v
    t_out = t0 - lam_out * norm / v
    loc_in = jnp.take_along_axis(P_in - centre, l2w, 1)
    loc_out = jnp.take_along_axis(P_out - centre, l2w, 1)
    length = (lam_in - lam_out) * norm
    return jnp.concatenate([loc_in, loc_out, t_in[:, None], t_out[:, None], length[:, None]], 1)


# ---------------------------------------------------------------------------------------------------------------------
# The expected forward on traced chords

def _bucket(n, lo=64):
    """Padded size for ``n``: the smallest of ``lo * 2**(k/4)`` (k = 0, 1, ...; rounded up to a multiple of 8) that
    holds ``n``. Four sizes per octave: at most 25% padding past ``lo`` (~19% once the multiple of 8 is negligible)."""
    k = 0
    while True:
        b = int(np.ceil(lo * 2 ** (k / 4) / 8)) * 8
        if b >= n:
            return b
        k += 1


class ChordForward:
    """Expected log PE and mean time per (crossing, channel) slot of one chunk of crossings of one sector, as a jitted
    function of the per-crossing chord inputs and two broadcast response tangents (log attenuation and log speed
    ratio of every bar).

    Built from a host chunk (``steps`` in the fastsim step layout at the nominal chord); later chunks of the same sector
    and size reuse the compiled function through :meth:`chunk_arrays`. Rows are those of ``response.expected.build_rows``;
    each slot depends on exactly one crossing (checked), which makes per-slot derivatives in broadcast tangents exact.

    ``pad`` (default True): :meth:`evaluate` with a ``group`` (e.g. the sector) pads every chunk of the group to one
    shape, so one trace and compile serve them all: the union of the group's table keys, rows per key, slots and chord
    inputs rounded up to :func:`_bucket` sizes, substep capacities per key, each a high-water mark over the group's
    chunks. Padded rows have no substeps (``nsub`` 0) and write to a slot past the real ones, so they contribute exactly
    zero; padded chord inputs are read by no row.

    ``boundary``: ``expected_arrivals``' boundary mode. True (default): the sampled chain's substep sum, a step function
    of the chord ends where a face or hole crosses a substep centre, with the continuous model's derivative.
    "fractional": each substep counts the fraction of its interval inside the source region, so the value is continuous
    in the chord ends and its derivative is the same (scint-fibre-fastsim #39); the K2 fit's forward uses it.

    ``table_tangents`` (default None: the forward above, unchanged): ``(names, {table name: [M tangents]})``, M extra
    broadcast tangents that move the lookup-table arrays, each a pytree shaped like ``ExpectedTable.arrays`` of that
    table (e.g. ``k4_optical.forward_tangents``: the optical-model parameters). Tangent i adds
    ``eps[N_LOCAL + 2 + i] x tangent`` to the arrays every row of that table reads (tables without tangents stay put),
    so ``jac`` gains M columns after the two response tangents. A tangent's leaf may be None (zero). Only the non-zero
    leaves are kept (a tangent of one source leaves the others' arrays zero), on the device once, and passed to the
    compiled forward as arguments (not traced in as constants)."""

    def __init__(self, geom, cfg, scfg, tables, pmap, dtype="float64", grid_ns=128, n_classes=32, chunk=1 << 12,
                 sb=None, pad=True, boundary=True, table_tangents=None):
        from scintfibrefastsim.backends import sipm_expected_jax as SE
        from ..response import expected as EXP
        self.geom, self.cfg, self.scfg, self.tables = geom, cfg, scfg, tables
        self.dtype = np.dtype(dtype)
        self.grid_ns = grid_ns
        self.chunk = chunk
        self.sb = sb
        self.classes = SE.pixel_classes(pmap, scfg, n_classes)
        self.base = EXP.params_from_config(cfg, scfg, geom, np.zeros(4 * geom.nbars))
        self._ets = {}
        self._fns = {}          # compiled forwards by chunk signature, most recent last (at most MAX_FNS kept)
        self.pad = pad
        self.boundary = boundary
        self._hw = {}           # per group: high-water shapes (rows and capacity per key, slots) and row templates
        self._prop = {}         # table key -> propagation (for keys a padded chunk carries without rows)
        self.n_compiles = 0     # forwards built (one per chunk signature)
        self.n_traces = 0       # jit traces: every new input shape of a built forward traces and compiles again
        self.tangent_names, tangents = ((), {}) if table_tangents is None else (tuple(table_tangents[0]),
                                                                                dict(table_tangents[1]))
        M = len(self.tangent_names)
        for tname, tl in tangents.items():
            if len(tl) != M:
                raise ValueError(f"table {tname}: {len(tl)} tangents for {M} names")
        # per table: ((tangent i, leaf j), ...) of the non-zero leaves and those leaves on the device; a tangent's leaf
        # may be None (zero), and leaf j counts None leaves, as in the table's own ExpectedTable.arrays
        self._tan_idx, self._tan_dev = {}, {}
        import jax
        import jax.numpy as jnp
        for tname, tl in tangents.items():
            idx, leaves = [], []
            for i, t in enumerate(tl):
                for j, leaf in enumerate(jax.tree_util.tree_leaves(t, is_leaf=lambda x: x is None)):
                    if leaf is None:
                        continue
                    a = np.asarray(leaf)
                    if np.any(a):
                        idx.append((i, j))
                        leaves.append(jnp.asarray(a, self.dtype))
            self._tan_idx[tname], self._tan_dev[tname] = tuple(idx), tuple(leaves)

    def adopt(self, ca):
        """Register the tables of a chunk structure (from chunk_arrays, possibly of another forward on the same
        geometry and tables): its keys get their expected tables and propagation here."""
        from scintfibrefastsim.response import expected_jax as EJ
        for k in ca["keys"]:
            if k not in self._ets:
                self._ets[k] = EJ.ExpectedTable(self.tables[ca["propagation"][k][0]], self.dtype)
            self._prop[k] = ca["propagation"][k]

    def chunk_arrays(self, steps, pdg, crossing):
        """Host structure of a chunk: rows per table key (static index arrays and flips), slots, t_ref."""
        from ..response import expected as EXP
        er = EXP.build_rows(steps, pdg, self.geom, self.cfg, self.tables, event=crossing)
        keys = sorted(er.tables)
        fixed = {}
        for k in keys:
            r = er.tables[k]
            refl = int(k.split("/")[1])
            side = r["chan"] % 4 - (1 if refl < 0 else 0)
            flip_l = (refl < 0) ^ np.isin(side, (1, 3))
            flip_w = np.isin(side, (2, 3))
            from scintfibrefastsim.response.arrivals import cerenkov_per_mm
            L = self.tables[er.propagation[k][0]]
            one = np.ones(len(r["beta"]))
            fixed[k] = dict(step=r["step"], nsub=r["nsub"], slot=r["slot"], bar=r["bar"], sector=r["sector"],
                            ch_dev=r["ch_dev"], beta=r["beta"], cks=cerenkov_per_mm(r["beta"], one, L.ck_scint),
                            ckf=cerenkov_per_mm(r["beta"], one, L.ck_fiber),
                            sign=np.stack([np.ones(len(side)), np.where(flip_w, -1.0, 1.0),
                                           np.where(flip_l, -1.0, 1.0)], 1))
        self.adopt(dict(keys=keys, propagation=er.propagation))
        counts = np.zeros(len(er.slots), np.int64)
        for k in keys:
            np.add.at(counts, fixed[k]["slot"], 1)
        if np.any(counts != 1):
            raise ValueError("a slot collects rows of more than one crossing step: broadcast tangents would mix them")
        return dict(keys=tuple(keys), fixed=fixed, slots=er.slots, t_ref=er.t_ref, propagation=er.propagation,
                    raw=er)

    MAX_FNS = 2                 # each compiled forward holds GBs; the chunk signature changes from chunk to chunk

    def _fn(self, keys, propagation, n_slots, sbs, rows=None):
        import jax
        # the tangent names are fixed per forward; keyed anyway so a compiled forward never serves another jac width.
        # Chunk structures (chunk_arrays, adopt) do not depend on the tangents and may be shared across forwards.
        sig = (keys, n_slots, sbs, rows, self.tangent_names)
        if sig in self._fns:
            self._fns[sig] = self._fns.pop(sig)
            return self._fns[sig]
        while len(self._fns) >= self.MAX_FNS:
            self._fns.pop(next(iter(self._fns)))
        import jax.numpy as jnp
        from scintfibrefastsim.backends import sipm_expected_jax as SE
        from scintfibrefastsim.response import expected_jax as EJ
        from ..design.optics import dedx_polystyrene
        dt = self.dtype
        base = tuple(jnp.asarray(v, dt) for v in self.base)
        edges = jnp.asarray(np.arange(self.grid_ns + 1, dtype=np.float64), dt)
        dedx = float(dedx_polystyrene(self.cfg_p_mu))
        ets = {k: self._ets[k] for k in keys}
        M = len(self.tangent_names)
        tabs = tuple(sorted({propagation[k][0] for k in keys} & set(self._tan_idx)))

        def moved(k, eps, targs):
            """The arrays of key k moved along the table tangents (None: the table's own arrays). ``targs``: per
            table the non-zero tangent leaves (``_tan_dev``), arguments of the compiled forward."""
            tname = propagation[k][0]
            if tname not in tabs:
                return None
            e = eps[N_LOCAL + 2:]
            leaves, tree = jax.tree_util.tree_flatten(ets[k].arrays, is_leaf=lambda x: x is None)
            acc = list(leaves)
            for (i, j), t in zip(self._tan_idx[tname], targs[tname]):
                acc[j] = acc[j] + e[i] * t
            return jax.tree_util.tree_unflatten(tree, [a if b is None else a.astype(b.dtype)
                                                       for a, b in zip(acc, leaves)])

        def f(eps, local, fixed, t_ref, slot_chan, targs):
            from ..response.expected import ExpectedParams
            p = ExpectedParams(*base)
            loc = local + jnp.concatenate([eps[:N_LOCAL]])[None, :]
            S = n_slots
            counts = jnp.zeros(S, dt)
            tsum = jnp.zeros(S, dt)
            hist = jnp.zeros((S, self.grid_ns), dt)
            scint = jnp.zeros(S, dt)
            for k in keys:
                r = fixed[k]
                _, inv_v, att = propagation[k]
                st = r["step"]
                sg = r["sign"].astype(dt)
                a = loc[st, 0:3] * sg
                b = loc[st, 3:6] * sg
                dvec = b - a
                dl = jnp.sqrt(jnp.sum(dvec * dvec, 1))
                theta = jnp.arccos(jnp.clip(dvec[:, 2] / jnp.where(dl > 0, dl, 1.0), -1.0, 1.0))
                length = loc[st, 8]
                beta = r["beta"].astype(dt)
                cks, ckf = r["cks"].astype(dt), r["ckf"].astype(dt)
                atten = p.atten_ratio[r["bar"]] * jnp.exp(eps[N_LOCAL])
                speed = p.speed_ratio[r["bar"]] * jnp.exp(eps[N_LOCAL + 1])
                rows = dict(s=a, d=dvec, t0=loc[st, 6], t1=loc[st, 7], beta=beta, theta=theta, nsub=r["nsub"],
                            slot=r["slot"], dev=(p.deviation[r["ch_dev"]] * p.variation_scale + 1.0)
                            * p.photon_yield_scale,
                            mu=(1.0 / atten - 1.0) / att, kdel=inv_v * (1.0 / speed - 1.0),
                            avg=jnp.stack([p.yield_per_mev[r["sector"]] * dedx * length, cks * length,
                                           ckf * length], 1))
                # boundary: the position tangents hold the Leibniz term of the source regions (scint-fibre-fastsim
                # #32), the derivative of the continuous model behind the substep sum
                o = EJ.expected_arrivals(ets[k], rows, S, t_ref=t_ref, grid=(t_ref, edges),
                                         interpolation="linear", chunk=self.chunk, SB=sbs[keys.index(k)],
                                         hist_sources=("scint",), boundary=self.boundary, arrays=moved(k, eps, targs))
                counts, tsum, hist = counts + o["counts"], tsum + o["tsum"], hist + o["hist"]
                scint = scint + o["source_counts"][0]
            h = hist * jnp.where(scint > 0, counts / jnp.where(scint > 0, scint, 1.0), 0.0)[:, None]
            outside = jnp.maximum(counts - h.sum(1), 0.0)
            qct = SE.q_crosstalk_of(p.cross_talk, p.overvoltage, p.p1, p.p2)
            sipm = SE.expected_charge(h, 1.0, self.classes, p.overvoltage, p.time_constant, p.p1, p.p2, qct,
                                      outside=outside, dtype=dt)
            pe = sipm["charge"] * p.gain[slot_chan]
            tm = jnp.where(counts > 0, tsum / jnp.where(counts > 0, counts, 1.0), 0.0)
            return jnp.stack([jnp.log(jnp.maximum(pe, jnp.finfo(dt).tiny)), tm], 1)

        def value_and_jac(local, fixed, t_ref, slot_chan, targs):
            self.n_traces += 1                      # runs only while tracing
            eps = jnp.zeros(N_LOCAL + 2 + M, dt)
            with jax.default_matmul_precision("highest"):
                val = f(eps, local, fixed, t_ref, slot_chan, targs)
                jac = jax.jacfwd(f)(eps, local, fixed, t_ref, slot_chan, targs)     # [S, 2, 11 (+ M)]
            return val, jac

        fn = jax.jit(value_and_jac)
        self._fns[sig] = fn
        self.n_compiles += 1
        return fn

    def padded(self, ca, group):
        """``ca`` padded to the group's high-water shape (class docstring): keys, fixed, slots, t_ref, propagation,
        ``sbs`` and ``n_real`` (the real slots, which come first)."""
        from scintfibrefastsim.response import expected_jax as EJ

        hw = self._hw.setdefault(group, dict(R={}, SB={}, S=0, tmpl={}))
        for k in ca["keys"]:
            hw["tmpl"].setdefault(k, {c: (v.dtype, v.shape[1:]) for c, v in ca["fixed"][k].items()})
        keys = tuple(sorted(set(hw["R"]) | set(ca["keys"])))
        S = len(ca["slots"])
        S_pad = max(hw["S"], _bucket(S + 1))                  # one slot past the real ones takes the padded rows
        hw["S"] = S_pad
        fixed, sbs = {}, []
        for k in keys:
            f = ca["fixed"].get(k)
            R = 0 if f is None else len(f["nsub"])
            Rp = max(hw["R"].get(k, 0), _bucket(R))
            sb = int(self.sb) if self.sb else EJ.capacity(f["nsub"] if f is not None else [0], self.chunk)
            hw["R"][k], hw["SB"][k] = Rp, max(hw["SB"].get(k, 0), sb)
            sbs.append(hw["SB"][k])
            out = {}
            for c, (dt, tail) in hw["tmpl"][k].items():
                fill = {"slot": S, "beta": 0.99, "sign": 1.0}.get(c, 0)
                a = np.full((Rp,) + tail, fill, dt)
                if f is not None:
                    a[:R] = f[c]
                out[c] = a
            fixed[k] = out
        slots = np.zeros((S_pad,) + ca["slots"].shape[1:], ca["slots"].dtype)
        slots[:S] = ca["slots"]
        t_ref = np.zeros(S_pad, np.asarray(ca["t_ref"]).dtype)
        t_ref[:S] = ca["t_ref"]
        return dict(keys=keys, fixed=fixed, slots=slots, t_ref=t_ref, propagation={k: self._prop[k] for k in keys},
                    sbs=tuple(sbs), n_real=S)

    cfg_p_mu = 1000.0

    def evaluate(self, ca, local, group=None):
        """(values [S, 2]: log E[PE], mean time relative to t_ref; jac [S, 2, N_LOCAL + 2 (+ M table tangents)]) for
        chunk structure ``ca``
        and chord inputs ``local`` [n_crossing_steps, N_LOCAL] (NumPy float64). ``group`` (with ``pad``): pad the chunk
        to the group's shape (class docstring); the results are those of the real slots either way."""
        import jax.numpy as jnp
        from scintfibrefastsim.response import expected_jax as EJ
        n_real = len(ca["slots"])
        if self.pad and group is not None:
            ca = self.padded(ca, group)
            hw = self._hw[group]                    # chord inputs too: rows past the real ones are read by no row
            n = len(local)
            hw["L"] = max(hw.get("L", 0), _bucket(n))
            local = np.concatenate([np.asarray(local, np.float64), np.zeros((hw["L"] - n,) + np.shape(local)[1:])])
        keys = ca["keys"]
        sbs = ca.get("sbs") or tuple(int(self.sb) if self.sb else EJ.capacity(ca["fixed"][k]["nsub"], self.chunk)
                                     for k in keys)
        fn = self._fn(keys, ca["propagation"], len(ca["slots"]), sbs, tuple(len(ca["fixed"][k]["nsub"]) for k in keys))
        fixed = {k: {c: jnp.asarray(v) for c, v in ca["fixed"][k].items()} for k in keys}
        tabs = {ca["propagation"][k][0] for k in keys} & set(self._tan_dev) if self.tangent_names else set()
        targs = {t: self._tan_dev[t] for t in sorted(tabs)}
        val, jac = fn(jnp.asarray(local, self.dtype), fixed, jnp.asarray(ca["t_ref"], self.dtype),
                      jnp.asarray(ca["slots"][:, 1]), targs)
        val = np.array(val, np.float64)[:n_real]   # a writable copy (np.asarray of a device array is read-only)
        val[:, 1] += ca["t_ref"][:n_real]
        return val, np.asarray(jac, np.float64)[:n_real]


# ---------------------------------------------------------------------------------------------------------------------
# Parameters

@dataclass
class Layout:
    """Global parameter names (dense part) and per-channel blocks."""
    names: list = field(default_factory=list)
    channels: np.ndarray = None          # channels with crossings
    febs: np.ndarray = None              # FEB labels in use

    def index(self, name):
        return self.names.index(name)


def global_names(febs, t1_modules=("T10", "T11")):
    names = geometry_names()
    names += [f"{m}.log_atten" for m in TOP_MODULES] + [f"{m}.log_speed" for m in TOP_MODULES]
    names += [f"{m}.log_reflector" for m in t1_modules]
    names += ["log_sigma_log_pe", "excess_noise", "log_sigma_time", "walk"]
    names += [f"{s}.log_threshold" for s in TOP_SECTORS]
    names += ["p2_dac"]
    names += [f"feb{f}.{law}" for f in febs for law in FEB_LAW]
    return names


# ---------------------------------------------------------------------------------------------------------------------
# Cosmic information of a shard of lines

def _row_predictors(m, nom, v_extra=0.0):
    """Censored-row predictors and their derivatives in m, log sigma_0 and the excess noise (jensen row model);
    ``v_extra`` (the track-position variance of a smeared row) adds to the log-PE variance. Also returns v."""
    s0sq = nom.sigma_log_pe ** 2
    em = np.exp(-m)
    v = s0sq + nom.excess_noise * em + v_extra
    mu_q = m - 0.5 * v
    lsq = 0.5 * np.log(v)
    d_m = (1 + 0.5 * nom.excess_noise * em, -0.5 * nom.excess_noise * em / v)
    d_ls0 = (-s0sq, s0sq / v)
    d_ex = (-0.5 * em, 0.5 * em / v)
    return mu_q, lsq, d_m, d_ls0, d_ex, v


# local columns of a smeared row's predictors: the forward's chord inputs (9) and module tangents, then the row's own
# parameters (globals and the channel's e, o); ``smeared_maps`` sends them to the globals, the channel and the offset
LOCAL_NAMES = ("c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "log_atten", "log_speed", "log_sigma_log_pe",
               "excess_noise", "log_sigma_time", "walk", "log_threshold", "log_reflector", "e", "o")
K_LOC = len(LOCAL_NAMES)


def smeared_local_information(r, nom, refl, batch=16384):
    """Offset-averaged information of the rows of ``k2_smear.evaluate``, per (pair, SiPM) in ``LOCAL_NAMES``.

    At each point of the offset grid a row is the exact censored crossing row (as the unsmeared path: v from the
    jensen model, no track-position variance) at the point's log PE and time; its predictors' Jacobian in the local
    columns is A [6, K_LOC] and its information A^T I_c A, weighted by the point's Gaussian weight. ``refl`` [n] the
    T1 reflector fraction of each row (0 elsewhere). Returns (keys = 4 pair + SiPM, sorted; Lambda [k, K_LOC,
    K_LOC])."""
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection, censored_information
    key = 4 * np.asarray(r["pair"], np.int64) + np.asarray(r["sipm"], np.int64)
    if np.any(np.diff(key) < 0):
        raise ValueError("rows must be sorted by (pair, SiPM)")
    keys, inv = np.unique(key, return_inverse=True)
    Lam = np.zeros((len(keys), K_LOC, K_LOC))
    thr = np.log(nom.threshold_pe)
    n = len(key)
    for b0 in range(0, n, batch):
        sl = slice(b0, min(n, b0 + batch))
        q, t, w = r["q"][sl], r["t"][sl], r["w"][sl]
        nb = len(q)
        mu_q, lsq, d_m, d_ls0, d_ex, _ = _row_predictors(q, nom)
        pred = CrossingPrediction(mu_q, t, lsq, np.full(nb, np.log(nom.sigma_time_ns)),
                                  np.full(nb, nom.walk_ns_per_log_pe), nom.log_pe_ref)
        sel = Selection(np.full(nb, thr), t - nom.window_ns, t + nom.window_ns)
        I = censored_information(pred, sel)
        A = np.zeros((nb, ROW_PREDICTORS, K_LOC))
        A[:, 0, :11] = d_m[0][:, None] * r["Jq"][sl]
        A[:, 2, :11] = d_m[1][:, None] * r["Jq"][sl]
        A[:, 1, :11] = r["Jt"][sl]
        A[:, 0, 11], A[:, 2, 11] = d_ls0
        A[:, 0, 12], A[:, 2, 12] = d_ex
        A[:, 3, 13] = 1.0
        A[:, 4, 14] = 1.0
        A[:, 5, 15] = 1.0
        A[:, 0, 16], A[:, 2, 16] = d_m[0] * refl[sl], d_m[1] * refl[sl]
        A[:, 0, 17], A[:, 2, 17] = d_m[0], d_m[1]
        A[:, 1, 18] = 1.0
        c = np.einsum("nki,nkl,nlj->nij", A, I * w[:, None, None], A)
        seg = inv[sl]
        starts = np.r_[0, np.flatnonzero(np.diff(seg)) + 1]
        Lam[seg[starts]] += np.add.reduceat(c, starts, axis=0)
    return keys, 0.5 * (Lam + np.swapaxes(Lam, 1, 2))


def smeared_maps(r, keys, sector, gi, P, module_of_bar):
    """Maps of the local columns (``LOCAL_NAMES``) of each (pair, SiPM) ``keys`` to the globals Jg [k, K_LOC, P], the
    channel's (e, o, B_bd) Jb [k, K_LOC, 3] and the line's offset (x, z) Jd [k, K_LOC, 2]; plus the rows' line and
    channel. At a fixed offset the chord inputs move with the geometry as the line's own chord does (its Jacobian
    ``J``), and an offset moves the chord's mid-plane position: across the bar inputs 1 and 4, along 2 and 5."""
    pair, sipm = keys // 4, keys % 4
    k = len(keys)
    bar = r["bar"][pair]
    Jg = np.zeros((k, K_LOC, P))
    Jg[:, :9, :N_GEO] = r["J"][pair][:, :, :N_GEO]
    module = module_of_bar[bar]
    for mi in np.unique(module):
        if mi < 0:
            continue
        m = module == mi
        Jg[m, 9, gi[f"{TOP_MODULES[mi]}.log_atten"]] = 1.0
        Jg[m, 10, gi[f"{TOP_MODULES[mi]}.log_speed"]] = 1.0
        if sector == "T1":
            Jg[m, 16, gi[f"{TOP_MODULES[mi]}.log_reflector"]] = 1.0
    for j, name in ((11, "log_sigma_log_pe"), (12, "excess_noise"), (13, "log_sigma_time"), (14, "walk"),
                    (15, f"{sector}.log_threshold")):
        Jg[:, j, gi[name]] = 1.0
    Jb = np.zeros((k, K_LOC, 3))
    Jb[:, 17, 0] = 1.0
    Jb[:, 18, 1] = 1.0
    Jd = np.zeros((k, K_LOC, 2))
    dc = r["dcol"][pair]
    rows = np.arange(k)
    for i_loc, axis in ((1, 0), (4, 0), (2, 1), (5, 1)):
        Jd[rows, i_loc, dc[:, axis]] = 1.0
    return Jg, Jb, Jd, r["line"][pair], 4 * bar + sipm


# columns of a strip group's information (``smeared_mixture_information``): the shared local columns (``LOCAL_NAMES``
# without e, o), then (e, o) of SiPMs 0-3
MIX_SHARED = K_LOC - 2
MIX_COLS = MIX_SHARED + 8
# per-row fields of ``k2_smear.evaluate`` (the others are per pair or counts)
ROW_FIELDS = ("pair", "sipm", "w", "q", "t", "Jq", "Jt", "xl", "pt", "mix", "iout0", "iout1")


def strip_projected(r):
    """Jacobians ``Jq``, ``Jt`` of the rows of ``k2_smear.evaluate`` held at their place on their strip: on a strip
    across the bar (``iout0`` >= 0) the shift of the chord across, Jq[1] + Jq[4], moves the outer end's input instead
    (the point keeps its distance past the face; the offset over the strip is integrated), G - (G[1] + G[4]) e_out, and
    likewise along (``iout1``, inputs 2 and 5). Rows off the strips are unchanged."""
    out = []
    for G in (r["Jq"], r["Jt"]):
        G = np.array(G, np.float64)
        for ax, key in ((0, "iout0"), (1, "iout1")):
            io = np.asarray(r[key])
            m = np.flatnonzero(io >= 0)
            if len(m):
                sh = G[m, 1 + ax] + G[m, 4 + ax]
                G[m, io[m]] -= sh
        out.append(G)
    return out


def _miss_terms(mq, mt, lsq, lst, walk, ref, thr, lo, hi):
    """P(miss) of censored crossings, d log P(miss) / d predictors [n, 5] and D = d P(miss) / d log threshold (as
    ``censored_information``; flat float64 arrays)."""
    from scipy.special import ndtr
    from hepsimlib.likelihood.censored import CLIP, LOG_SQRT_2PI, CrossingPrediction, Selection, censored_nll
    n = len(mq)
    nll, g = censored_nll(CrossingPrediction(mq, mt, lsq, lst, walk, ref), Selection(thr, lo, hi), np.zeros(n, bool),
                          grad=True)
    p_miss = np.exp(-nll)
    dlog = np.where(np.isfinite(g), -g, 0.0)
    sq, st = np.exp(lsq), np.exp(lst)
    a = np.clip((thr - mq) / sq, -CLIP, CLIP)
    c = mq - ref
    wl = np.clip((lo - mt + walk * (c + sq * a)) / st, -CLIP, CLIP)
    wh = np.clip((hi - mt + walk * (c + sq * a)) / st, -CLIP, CLIP)
    D = np.exp(-0.5 * a * a - LOG_SQRT_2PI) * (ndtr(wh) - ndtr(wl)) / sq
    return p_miss, dlog, np.where(np.isfinite(D), D, 0.0)


def _mixture_batch(cw, have, q, t, Jq, Jt, refl, nom, n_draws, rng, budget=1 << 20):
    """Mixture information of a batch of strip groups, padded to K components ([G, K] weights ``cw``, 0 = padding;
    [G, K, 4] ``have``, ``q``, ``t``, ``refl``; [G, K, 4, 11] ``Jq``, ``Jt``): [G, MIX_COLS, MIX_COLS]."""
    G, K = cw.shape
    W = cw.sum(1)
    pi = cw / W[:, None]
    mu_q, lsq, d_m, d_ls0, d_ex, _ = _row_predictors(np.where(have, q, 0.0), nom)
    sq = np.exp(lsq)
    st = nom.sigma_time_ns
    lst = np.log(st)
    walk, ref = nom.walk_ns_per_log_pe, nom.log_pe_ref
    thr = np.log(nom.threshold_pe)
    # the analysis selects the time window around the line's prediction, the same for every point of the strip
    hp = pi[..., None] * have
    tbar = (hp * t).sum(1) / np.maximum(hp.sum(1), 1e-300)                     # [G, 4]
    lo, hi = tbar - nom.window_ns, tbar + nom.window_ns
    flat = np.flatnonzero(have.ravel())
    p_miss = np.ones(have.shape)
    dlog = np.zeros(have.shape + (5,))
    D = np.zeros(have.shape)
    if len(flat):
        lo_f = np.broadcast_to(lo[:, None], have.shape).ravel()[flat]
        hi_f = np.broadcast_to(hi[:, None], have.shape).ravel()[flat]
        pm, dl, dd = _miss_terms(mu_q.ravel()[flat], t.ravel()[flat], lsq.ravel()[flat], np.full(len(flat), lst),
                                 np.full(len(flat), walk), np.full(len(flat), ref), np.full(len(flat), thr), lo_f, hi_f)
        p_miss.ravel()[flat], D.ravel()[flat] = pm, dd
        dlog.reshape(-1, 5)[flat] = dl
    tiny = np.finfo(np.float64).tiny
    p_seen = 1.0 - p_miss
    s_thr_miss = np.where(have & (p_miss > tiny), D / np.maximum(p_miss, tiny), 0.0)
    s_thr_seen = np.where(have & (p_seen > tiny), -D / np.maximum(p_seen, tiny), 0.0)
    log_pm = np.log(np.maximum(p_miss, tiny))
    # outcomes: a point drawn by weight (stratified over all draws), then each SiPM's (log q, t) from it; in blocks of
    # draws that keep the [G, draws, K, 4] arrays within ``budget``
    cdf = np.cumsum(pi, 1)
    u_all = (np.arange(n_draws)[None] + rng.random((G, n_draws))) / n_draws
    n_valid = (cw > 0).sum(1)[:, None]
    gi_ = np.arange(G)[:, None]
    H_ = have[:, None]
    lpi = np.where(pi > 0, np.log(np.where(pi > 0, pi, 1.0)), -np.inf)[:, None]
    Lam = np.zeros((G, MIX_COLS, MIX_COLS))
    nb = max(1, budget // (G * K * 4))
    for n0 in range(0, n_draws, nb):
        u = u_all[:, n0:n0 + nb]
        kn = np.minimum((cdf[:, None, :] < u[..., None]).sum(-1), n_valid - 1)          # [G, n]
        hv = have[gi_, kn]                                                               # [G, n, 4]
        lq = mu_q[gi_, kn] + sq[gi_, kn] * rng.standard_normal(hv.shape)
        tt = t[gi_, kn] - walk * (lq - ref) + st * rng.standard_normal(hv.shape)
        seen = hv & (lq >= thr) & (tt >= lo[:, None]) & (tt <= hi[:, None])
        # every point's density and score of each outcome: [G, n, K, 4]
        S = seen[:, :, None, :]
        dq = lq[:, :, None, :] - ref
        z = (lq[:, :, None, :] - mu_q[:, None]) / sq[:, None]
        rr = (tt[:, :, None, :] - t[:, None] + walk * dq) / st
        with np.errstate(divide="ignore"):
            logp = np.where(S, np.where(H_, -0.5 * (z * z + rr * rr) - lsq[:, None] - lst - np.log(2 * np.pi), -np.inf),
                            np.where(H_, log_pm[:, None], 0.0)).sum(-1)
        lr = lpi + logp
        lr -= lr.max(-1, keepdims=True)
        rk = np.exp(lr)
        rk /= rk.sum(-1, keepdims=True)                                                  # [G, n, K]
        sc = [np.where(S, z / sq[:, None], dlog[:, None, ..., 0]),
              np.where(S, rr / st, dlog[:, None, ..., 1]),
              np.where(S, z * z - 1.0, dlog[:, None, ..., 2]),
              np.where(S, rr * rr - 1.0, dlog[:, None, ..., 3]),
              np.where(S, -rr * dq / st, dlog[:, None, ..., 4]),
              np.where(S, s_thr_seen[:, None], s_thr_miss[:, None])]
        sc = [np.where(H_, x, 0.0) * rk[..., None] for x in sc]                          # posterior-weighted
        cq = sc[0] * d_m[0][:, None] + sc[2] * d_m[1][:, None]                          # d / d m of (mu_q, lsq)
        out = np.zeros(z.shape[:2] + (MIX_COLS,))
        out[..., :11] = np.einsum("gnks,gksc->gnc", cq, Jq) + np.einsum("gnks,gksc->gnc", sc[1], Jt)
        out[..., 11] = (sc[0] * d_ls0[0] + sc[2] * d_ls0[1][:, None]).sum((2, 3))
        out[..., 12] = (sc[0] * d_ex[0][:, None] + sc[2] * d_ex[1][:, None]).sum((2, 3))
        out[..., 13] = sc[3].sum((2, 3))
        out[..., 14] = sc[4].sum((2, 3))
        out[..., 15] = sc[5].sum((2, 3))
        out[..., 16] = (cq * refl[:, None]).sum((2, 3))
        out[..., MIX_SHARED::2] = cq.sum(2)
        out[..., MIX_SHARED + 1::2] = sc[1].sum(2)
        Lam += np.einsum("gnc,gnd->gcd", out, out)
    Lam *= (W / n_draws)[:, None, None]
    return 0.5 * (Lam + np.swapaxes(Lam, 1, 2))


def smeared_mixture_information(r, nom, refl, sm, rng, budget=1 << 20):
    """Information of the strip groups of ``k2_smear.evaluate`` (rows with ``mix`` >= 0): per group the mixture over
    its points (their Gaussian weights), jointly over the bar's SiPMs, which see the same offset. A point is the exact
    censored crossing row of every SiPM with light (as ``smeared_local_information``; a SiPM without light at a point
    misses there), its Jacobians held at its place on the strip (``strip_projected``), so the group carries no
    information on the offset across its strip. Unlike the averaged rows (each point's own time +- the window) the
    time window is the same for every point of a group: around the weighted mean time of its points, as an analysis
    selects around the line's prediction. The weights are held fixed: their move with the face (the Gaussian's slope
    over the strip, 1 / sigma, and the strip's mass) is left out, as in the averaged rows; at a resolution not much
    wider than the strip (a few mm) that is a first-order approximation.

    The information E[s s^T] of the mixture's score s (the posterior mean over the points of each point's score, in
    the group's columns) is a Monte Carlo average over ``sm.mix_draws`` outcomes per group: a point drawn by weight
    (stratified), the SiPMs' (seen, log q, t) drawn from it; the score of each outcome is exact. The threshold takes the
    detection outcome's information, as ``censored_information``. A group of more than ``sm.mix_max_components``
    points (a corner of a bar end) is resampled to that many by weight. ``refl`` [n] per row (T1 reflector fraction).

    Returns (pair [g], sipm_present [g, 4], Lambda [g, MIX_COLS, MIX_COLS]); the columns are ``LOCAL_NAMES`` without
    e, o, then (e, o) of SiPMs 0-3."""
    sel = np.flatnonzero(np.asarray(r["mix"]) >= 0)
    if not len(sel):
        return np.zeros(0, np.int64), np.zeros((0, 4), bool), np.zeros((0, MIX_COLS, MIX_COLS))
    Jq_all, Jt_all = strip_projected({k: np.asarray(r[k])[sel] for k in ("Jq", "Jt", "iout0", "iout1")})
    order = np.lexsort((r["sipm"][sel], r["pt"][sel], r["mix"][sel]))
    rows = sel[order]
    Jq_all, Jt_all = Jq_all[order], Jt_all[order]
    mix, pt, sp = r["mix"][rows], r["pt"][rows], r["sipm"][rows]
    first = np.r_[True, (mix[1:] != mix[:-1]) | (pt[1:] != pt[:-1])]
    comp = np.cumsum(first) - 1
    nC = int(comp[-1]) + 1
    c_have = np.zeros((nC, 4), bool)
    c_q, c_t, c_refl = np.zeros((nC, 4)), np.zeros((nC, 4)), np.zeros((nC, 4))
    nl = Jq_all.shape[1]
    c_Jq, c_Jt = np.zeros((nC, 4, nl)), np.zeros((nC, 4, nl))
    c_have[comp, sp] = True
    c_q[comp, sp], c_t[comp, sp], c_refl[comp, sp] = r["q"][rows], r["t"][rows], refl[rows]
    c_Jq[comp, sp], c_Jt[comp, sp] = Jq_all, Jt_all
    c_w = np.asarray(r["w"], np.float64)[rows][first]
    c_grp = mix[first]
    ug, g_start, g_n = np.unique(c_grp, return_index=True, return_counts=True)
    pair = np.asarray(r["pair"])[rows][first][g_start]
    present = np.zeros((len(ug), 4), bool)
    np.logical_or.at(present, np.repeat(np.arange(len(ug)), g_n), c_have)
    Lam = np.zeros((len(ug), MIX_COLS, MIX_COLS))
    M = sm.mix_max_components
    # component lists: consecutive per group; a group above M resampled (systematic, by weight)
    big = np.flatnonzero(g_n > M)
    idx_lists, w_lists = {}, {}
    for g in big.tolist():
        cs = np.arange(g_start[g], g_start[g] + g_n[g])
        w = c_w[cs]
        cdf = np.cumsum(w) / w.sum()
        pick = np.minimum(np.searchsorted(cdf, (np.arange(M) + rng.random()) / M), len(cs) - 1)
        up, cnt = np.unique(pick, return_counts=True)
        idx_lists[g], w_lists[g] = cs[up], cnt * (w.sum() / M)
    n_eff = np.where(g_n > M, [len(idx_lists[g]) if g in idx_lists else 0 for g in range(len(ug))], g_n)
    # batches of groups of similar size (padded to a power of two)
    kp_of = np.maximum(1, 1 << np.ceil(np.log2(np.maximum(n_eff, 1))).astype(np.int64))
    for kp in np.unique(kp_of).tolist():
        gs = np.flatnonzero(kp_of == kp)
        per = max(1, budget // (kp * 4 * min(sm.mix_draws, 64)))
        for b0 in range(0, len(gs), per):
            gb = gs[b0:b0 + per]
            idx = np.full((len(gb), kp), -1, np.int64)
            wt = np.zeros((len(gb), kp))
            for i, g in enumerate(gb.tolist()):
                if g in idx_lists:
                    cs_, w_ = idx_lists[g], w_lists[g]
                else:
                    cs_ = np.arange(g_start[g], g_start[g] + g_n[g])
                    w_ = c_w[cs_]
                idx[i, :len(cs_)], wt[i, :len(cs_)] = cs_, w_
            ok = idx >= 0
            ic = np.where(ok, idx, 0)
            hv = c_have[ic] & ok[..., None]
            Lam[gb] = _mixture_batch(wt, hv, c_q[ic], c_t[ic], c_Jq[ic], c_Jt[ic], c_refl[ic], nom, sm.mix_draws, rng,
                                     budget)
    return pair, present, Lam


def mixture_blocks(Lam, Jg):
    """Blocks of strip groups (``smeared_mixture_information``) on the globals and the channels, with the shared
    columns' map to the globals ``Jg`` [g, MIX_SHARED, P] (``smeared_maps``): the dense globals [P, P], per SiPM s the
    channel couplings gb [g, P, 2] and bb [g, 2, 2] of its (e, o), and per SiPM pair s < s' the cross-channel (e, o)
    blocks cc [g, 2, 2]."""
    S, P = MIX_SHARED, Jg.shape[2]
    LJ = np.einsum("gab,gbp->gap", Lam[:, :S, :S], Jg)
    dgg = Jg.reshape(-1, P).T @ LJ.reshape(-1, P)
    gb, bb, cc = {}, {}, {}
    for s in range(4):
        e = slice(S + 2 * s, S + 2 * s + 2)
        gb[s] = np.einsum("gap,gab->gpb", Jg, Lam[:, :S, e])
        bb[s] = Lam[:, e, e]
        for s2 in range(s + 1, 4):
            cc[(s, s2)] = Lam[:, e, S + 2 * s2:S + 2 * s2 + 2]
    return 0.5 * (dgg + dgg.T), gb, bb, cc


def add_strip_groups(acc, prof, line, chs, present, Jg, Jd, Lam):
    """Accumulate strip groups (``smeared_mixture_information``) into ``acc`` (``H_gg`` [P, P] in place, ``H_gb`` and
    ``H_bb``: channel -> [P, 3], [3, 3], ``cc``: lists of channel pairs [n, 2] and (e, o) blocks [n, 2, 2]) and the
    line profile ``prof``: ``Jg``, ``Jd`` [g, MIX_SHARED, *] the shared columns' maps to the globals and the offset,
    ``chs`` [g, 4] the channels of SiPMs 0-3 of each group's bar (``present`` [g, 4])."""
    P = Jg.shape[2]
    dgg, gb, bb, ccb = mixture_blocks(Lam, Jg)
    acc["H_gg"] += dgg
    for s in range(4):
        m = np.flatnonzero(present[:, s])
        if not len(m):
            continue
        uc, inv = np.unique(chs[m, s], return_inverse=True)
        gsum, bsum = np.zeros((len(uc), P, 2)), np.zeros((len(uc), 2, 2))
        np.add.at(gsum, inv, gb[s][m])
        np.add.at(bsum, inv, bb[s][m])
        for c, g_, b_ in zip(uc.tolist(), gsum, bsum):
            if c not in acc["H_gb"]:
                acc["H_gb"][c] = np.zeros((P, 3))
                acc["H_bb"][c] = np.zeros((3, 3))
            acc["H_gb"][c][:, :2] += g_
            acc["H_bb"][c][:2, :2] += b_
    for (s1, s2), blk in ccb.items():
        m = np.flatnonzero(present[:, s1] & present[:, s2])
        if len(m):
            acc["cc"][0].append(np.c_[chs[m, s1], chs[m, s2]])
            acc["cc"][1].append(blk[m])
    prof.add_group(line, chs, present, Jg, Jd, Lam)


def merge_cc(base, extra):
    """Channel-pair (e, o) blocks ``base`` = (keys [n, 2], H [n, 2, 2]) plus the lists ``extra``, summed per pair."""
    ck, cH = base
    if not extra[0]:
        return ck, cH
    ck, inv = np.unique(np.r_[np.asarray(ck, np.int64).reshape(-1, 2), np.concatenate(extra[0])], axis=0,
                        return_inverse=True)
    H = np.zeros((len(ck), 2, 2))
    np.add.at(H, inv.ravel(), np.r_[np.asarray(cH).reshape(-1, 2, 2), np.concatenate(extra[1])])
    return ck, H


class LineProfile:
    """The per-line offset delta (x, z at the CRV) as a nuisance with the Gaussian prior N(0, sigma^2) per coordinate,
    profiled per line: each line's information in (globals, its channels' (e, o, B_bd), delta) gets 1 / sigma^2 on
    delta, and delta is removed by the line's Schur complement,

        H -= H_.d (H_dd + I / sigma^2)^-1 H_d.

    ``add`` takes the delta couplings of rows (as ``cosmic_partial``'s ``add`` takes their other blocks); ``profile``
    returns the corrections: dense globals, per channel (globals x block, block x block) and the (e, o) couplings of
    different channels of one line. A module translation a enters a line only through delta - a: its profiled
    information J / (1 + sigma^2 J) is below 1 / sigma^2 per line."""

    def __init__(self, n_lines, P, sigma):
        self.P, self.sigma = P, float(sigma)
        self.Hgd = np.zeros((n_lines, P, 2))
        self.Hdd = np.zeros((n_lines, 2, 2))
        self.Hbd = {}                                    # (line, channel) -> [3, 2]

    def add(self, line, ch, Jg, Jb, Jd, I, w=None):
        IJd = np.einsum("nkl,nld->nkd", I, Jd)
        if w is not None:
            IJd = IJd * w[:, None, None]
        np.add.at(self.Hgd, line, np.einsum("nkp,nkd->npd", Jg, IJd))
        np.add.at(self.Hdd, line, np.einsum("nke,nkd->ned", Jd, IJd))
        self._add_bd(line, ch, np.einsum("nkb,nkd->nbd", Jb, IJd))

    def add_group(self, line, ch, present, Jg, Jd, Lam):
        """Strip groups (``smeared_mixture_information``): ``Jg`` [g, MIX_SHARED, P] and ``Jd`` [g, MIX_SHARED, 2] map
        the shared columns, ``ch`` [g, 4] the channels of SiPMs 0-3 (``present`` [g, 4])."""
        S = MIX_SHARED
        LJd = np.einsum("gab,gbd->gad", Lam[:, :S, :S], Jd)
        np.add.at(self.Hgd, line, np.einsum("gap,gad->gpd", Jg, LJd))
        np.add.at(self.Hdd, line, np.einsum("gae,gad->ged", Jd, LJd))
        for s in range(4):
            m = np.flatnonzero(present[:, s])
            if not len(m):
                continue
            bd = np.zeros((len(m), 3, 2))
            bd[:, :2] = np.einsum("gab,gbd->gad", Lam[m, S + 2 * s:S + 2 * s + 2, :S], Jd[m])
            self._add_bd(line[m], ch[m, s], bd)

    def _add_bd(self, line, ch, bd):
        key = np.asarray(line, np.int64) * (1 << 32) + np.asarray(ch, np.int64)
        uk, inv = np.unique(key, return_inverse=True)
        acc = np.zeros((len(uk), 3, 2))
        np.add.at(acc, inv, bd)
        for kk, B in zip(uk.tolist(), acc):
            lc = (kk >> 32, kk & 0xFFFFFFFF)
            self.Hbd[lc] = self.Hbd.get(lc, 0.0) + B

    def profile(self):
        """Corrections: ``H_gg`` [P, P], ``channels`` [c], ``H_gb`` [c, P, 3], ``H_bb`` [c, 3, 3], ``cc_channels``
        [k, 2] (c1 < c2) and ``H_cc`` [k, 2, 2] ((e, o) of c1 x (e, o) of c2)."""
        Mi = np.linalg.inv(0.5 * (self.Hdd + np.swapaxes(self.Hdd, 1, 2)) + np.eye(2) / self.sigma ** 2)
        dgg = -np.einsum("lpd,lde,lqe->pq", self.Hgd, Mi, self.Hgd)
        lines = np.array([lc[0] for lc in self.Hbd], np.int64)
        chs = np.array([lc[1] for lc in self.Hbd], np.int64)
        B = np.stack(list(self.Hbd.values())) if self.Hbd else np.zeros((0, 3, 2))
        BM = np.einsum("nbd,nde->nbe", B, Mi[lines]) if len(B) else np.zeros((0, 3, 2))
        gb = -np.einsum("npd,nbd->npb", self.Hgd[lines], BM) if len(B) else np.zeros((0, self.P, 3))
        bb = -np.einsum("nad,nbd->nab", BM, B) if len(B) else np.zeros((0, 3, 3))
        uc, inv = np.unique(chs, return_inverse=True)
        GB = np.zeros((len(uc), self.P, 3))
        BB = np.zeros((len(uc), 3, 3))
        np.add.at(GB, inv, gb)
        np.add.at(BB, inv, bb)
        # couplings of two channels of one line
        order = np.lexsort((chs, lines))
        ls, cs, Bs, BMs = lines[order], chs[order], B[order], BM[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ls)) + 1, len(ls)]
        if np.any(Bs[:, 2, :] != 0):
            raise RuntimeError("cross-channel B_bd couplings: not supported (no cosmic bias offsets)")
        # (e, o) couplings of every two channels of a line, reduced by channel pair as they accumulate (a line at a
        # coarse resolution crosses hundreds of channels)
        ukey, HC = np.zeros((0, 2), np.int64), np.zeros((0, 2, 2))
        ca, cb, cH, n_acc = [], [], [], 0

        def reduce():
            nonlocal ukey, HC, ca, cb, cH, n_acc
            kk = np.r_[ukey, np.c_[np.concatenate(ca), np.concatenate(cb)]]
            ukey, kinv = np.unique(kk, axis=0, return_inverse=True)
            H_ = np.zeros((len(ukey), 2, 2))
            np.add.at(H_, kinv.ravel(), np.r_[HC, np.concatenate(cH)])
            HC = H_
            ca, cb, cH, n_acc = [], [], [], 0
        for a, b in zip(starts[:-1], starts[1:]):
            if b - a < 2:
                continue
            ii, jj = np.triu_indices(b - a, 1)
            ca.append(cs[a + ii])
            cb.append(cs[a + jj])
            cH.append(-np.einsum("nad,nbd->nab", BMs[a + ii, :2], Bs[a + jj, :2]))
            n_acc += len(ii)
            if n_acc > 1 << 21:
                reduce()
        if ca:
            reduce()
        return dict(H_gg=dgg, channels=uc, H_gb=GB, H_bb=BB, cc_channels=ukey, H_cc=HC)


def _pdf_terms(V, nom, law):
    """d/dV of log PDE + -log(1 - lambda) + log V, and the per-parameter derivatives of log PDE - log(1 - lambda),
    at V [DAC] for the law (p2, a, b)."""
    p2, a, b = law
    x = V / p2
    e = np.exp(-x)
    dlogpde_dV = e / (p2 * (1 - e))
    lam = a * V + b * V * V
    dlam_dV = a + 2 * b * V
    D = dlogpde_dV + dlam_dV / (1 - lam) + 1 / V
    d_p2 = -(x / p2) * e / (1 - e)
    d_a = V / (1 - lam)
    d_b = V * V / (1 - lam)
    return D, d_p2, d_a, d_b, lam


def _steps_of_chords(geom, b, loc, p_mu, dedx):
    """Host steps (fastsim step layout, world frame) of chords ``loc`` [n, N_LOCAL] (bar frame) through bars ``b``."""
    import pandas as pd
    l2w_all = geom.local_to_world
    Pin = geom.center[b].copy()
    Pout = geom.center[b].copy()
    for j in range(3):
        Pin[np.arange(len(b)), l2w_all[b, j]] += loc[:, j]
        Pout[np.arange(len(b)), l2w_all[b, j]] += loc[:, 3 + j]
    u = (Pout - Pin) / np.maximum(loc[:, 8:9], 1e-12)
    return pd.DataFrame(dict(bar=b, x0=Pin[:, 0], y0=Pin[:, 1], z0=Pin[:, 2], x1=Pout[:, 0], y1=Pout[:, 1],
                             z1=Pout[:, 2], px0=p_mu * u[:, 0], py0=p_mu * u[:, 1], pz0=p_mu * u[:, 2],
                             p1=np.full(len(b), p_mu), t0=loc[:, 6], t1=loc[:, 7], edep=dedx * loc[:, 8],
                             len=loc[:, 8]))


def smear_functions(p, d, t0, geom, centre_s, beta, fwd, p_mu, dedx, chunk_steps, keep_structure=False):
    """The ``chord(theta, line, bar)`` and ``forward(bar, loc)`` callables of ``k2_smear.evaluate`` for lines ``p``,
    ``d``, ``t0`` (Mu2e frame) and a ``ChordForward``: chord inputs and their geometry Jacobian (padded to powers of
    two of at least 1024 pairs), and the expected log PE and mean time per SiPM with their chord-input derivatives
    (padded to ``chunk_steps`` chords so the compiled forward is reused). ``keep_structure``: later calls on the same
    bars reuse the row structure (substep counts, table keys) of the first, as finite differences need (a moved
    chord keeps its substep count); only for repeated evaluations of one plan."""
    import jax
    import jax.numpy as jnp
    names = list(geom.sector_names)
    l2w_all = geom.local_to_world
    body_all = body_of_bar(geom)
    sec_of_bar = np.zeros(geom.nbars, np.int64)
    for k_, s_ in enumerate(TOP_SECTORS):
        if s_ in names:
            sec_of_bar[geom.sector == names.index(s_)] = k_
    chord = jax.jit(lambda th, *a: chord_inputs(th, *a))
    chord_jac = jax.jit(jax.jacfwd(lambda th, *a: chord_inputs(th, *a)))
    dt = fwd.dtype

    def chord_fn(th, line, bars):
        n = len(line)
        npad = max(1 << 10, 1 << int(np.ceil(np.log2(max(n, 1)))))
        sel = np.r_[np.arange(n), np.zeros(npad - n, np.int64)]
        li, bb = line[sel], bars[sel]
        args = (jnp.asarray(p[li], dt), jnp.asarray(d[li], dt), jnp.asarray(t0[li], dt),
                jnp.asarray(sec_of_bar[bb]), jnp.asarray(body_all[bb]), jnp.asarray(geom.center[bb], dt),
                jnp.asarray(l2w_all[bb]), jnp.asarray(geom.halflen[bb, l2w_all[bb, 0]], dt),
                jnp.asarray(centre_s, dt), beta)
        thj = jnp.asarray(th, dt)
        return (np.asarray(chord(thj, *args), np.float64)[:n], np.asarray(chord_jac(thj, *args), np.float64)[:n])

    cache = {}

    def forward_fn(bars, loc):
        n = len(bars)
        m = max(chunk_steps, n)
        sel = np.r_[np.arange(n), np.resize(np.arange(n), m - n)]
        b, lc = bars[sel], loc[sel]
        # the row structure (substep counts, table keys) of the first call on these bars is kept for later calls on
        # the same bars, as for finite differences in the exact path: a moved chord keeps its substep count
        key = b.tobytes()
        ca = cache.get(key) if keep_structure else None
        if ca is None:
            ca = fwd.chunk_arrays(_steps_of_chords(geom, b, lc, p_mu, dedx), np.full(len(b), MUON_PDG),
                                  np.arange(len(b)))
            if len(cache) >= 4:
                cache.pop(next(iter(cache)))
            cache[key] = ca
        val, jac = fwd.evaluate(ca, lc, group=("smear", int(sec_of_bar[b[0]])))
        slot_step = np.empty(len(ca["slots"]), np.int64)
        for k in ca["keys"]:
            slot_step[ca["fixed"][k]["slot"]] = ca["fixed"][k]["step"]
        keep = slot_step < n
        st, sp = slot_step[keep], ca["slots"][keep, 1] - 4 * b[slot_step[keep]]
        q_, t_ = np.zeros((n, 4)), np.zeros((n, 4))
        J_ = np.zeros((n, 4, 2, N_LOCAL + 2))
        h_ = np.zeros((n, 4), bool)
        q_[st, sp], t_[st, sp], J_[st, sp], h_[st, sp] = val[keep, 0], val[keep, 1], jac[keep], True
        return q_, t_, J_, h_

    return chord_fn, forward_fn


def cosmic_partial(lines, geom, cfg, scfg, tables, pmap, nom, *, detector_z0_mm, dtype="float64",
                   chunk_steps=1024, alignment_theta=None, sector_filter=TOP_SECTORS, smear=None, pad=True,
                   feb_map=None, present=None, table_tangents=None, log=print):
    """Cosmic information of a set of lines: dict with the dense global block ``H_gg``, the channel-block couplings
    ``H_gb`` [n_ch, P, 3] and ``H_bb`` [n_ch, 3, 3] for the channel's (e, o, B_bd) (B_bd couples only with cosmic bias
    offsets, through the overvoltage terms), the channel list, the cross-channel ``H_cc`` (smearing), the
    number of rows and crossings.

    ``smear`` (``k2_smear.Smear``): the tracker line's position offset at the CRV is a nuisance per line with the
    Gaussian prior of the track-position resolution (module ``k2_smear``). The rows are the exact chord rows of the
    moved line, re-intersected with every bar in reach; their information is averaged over the offset, the prior is
    added and the offset profiled per line (``LineProfile``); ``n_crossings`` then counts the (line, bar) pairs in
    reach, those below ``min_weight`` included. The
    channels of a line then couple, ``cc_channels`` [n, 2] (c1 < c2) and ``H_cc`` [n, 2, 2] ((e, o) of c1 x (e, o)
    of c2; empty without smearing). Smearing does not take cosmic bias offsets (their B_bd would couple across
    channels). ``smear.edge_model`` "mixture": the partly-inside strips are row groups with the information of the
    offset mixture over each strip (``smeared_mixture_information``); ``n_rows`` then counts their (group, SiPM)
    entries with the averaged rows. ``pad``: pad every
    chunk of a sector to one shape (``ChordForward``), one compile per sector; off, each new chunk shape compiles.
    ``feb_map`` (roc, feb) per channel (the CRVOrdinal map, :func:`feb_of_channel`); None = the synthetic
    approximation. With ``present`` (the sensor mask) a map that leaves a top-sector SiPM without a FEB is refused
    before the forward (:func:`check_feb_labels`); without it, the first chunk with such a row raises.

    ``table_tangents`` (``ChordForward``): their names become global parameters (one column each, every sector),
    after the parameters of :func:`global_names`; not yet with ``smear``."""
    import jax
    import jax.numpy as jnp
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection, censored_information
    from ..response.photons import particle_props, table_propagation
    if smear is not None and table_tangents is not None:
        raise NotImplementedError("table tangents with track-position smearing: the smeared row maps carry the "
                                  "chord and response tangents only")
    if smear is not None and nom.cosmic_bias_offsets:
        raise NotImplementedError("track-position smearing with cosmic bias offsets: the per-line offset profile would "
                                  "couple the channels' B_bd, which the per-channel scan block does not hold")
    p, d, t0 = lines_to_mu2e(lines, detector_z0_mm)
    il, bar = crossings(p, d, geom, nom.margin_mm, sector_filter)
    names = list(geom.sector_names)
    secname = np.array(names)[geom.sector[bar]]
    sec_idx = np.array([TOP_SECTORS.index(s) for s in secname])
    body = body_of_bar(geom)[bar]
    feb_all = feb_of_channel(geom, *(feb_map if feb_map is not None else (None, None)))
    if feb_map is not None and present is not None:
        check_feb_labels(feb_all, present, geom, [s_ for s_ in sector_filter if s_ in TOP_SECTORS])
    top = np.isin(geom.sector, [names.index(s_) for s_ in TOP_SECTORS if s_ in names])
    febs = np.unique(feb_all[(4 * np.flatnonzero(top)[:, None] + np.arange(4)).ravel()])  # same for every shard
    febs = febs[febs >= 0]                       # absent SiPMs have no map entry
    gnames = global_names(febs)
    tnames = [] if table_tangents is None else list(table_tangents[0])
    if set(tnames) & set(gnames) or len(set(tnames)) != len(tnames):
        raise ValueError("table tangent names must be unique and differ from the global parameter names")
    gnames = gnames + tnames
    P = len(gnames)
    gi = {n: i for i, n in enumerate(gnames)}
    centres = sector_centres(geom)
    centre_s = np.stack([centres.get(s, np.zeros(3)) for s in TOP_SECTORS])
    theta0 = np.zeros(N_GEO) if alignment_theta is None else np.asarray(alignment_theta, float)
    mass = float(particle_props(np.array([MUON_PDG]))[0][0])
    beta = nom.p_mu / np.hypot(nom.p_mu, mass)
    from ..design.optics import dedx_polystyrene
    dedx = float(dedx_polystyrene(nom.p_mu))
    fwd = ChordForward(geom, cfg, scfg, tables, pmap, dtype=dtype, pad=pad, table_tangents=table_tangents)
    fwd.cfg_p_mu = nom.p_mu
    l2w_all = geom.local_to_world

    chord = jax.jit(lambda th, *a: chord_inputs(th, *a))
    chord_jac = jax.jit(jax.jacfwd(lambda th, *a: chord_inputs(th, *a)))

    nch = 4 * geom.nbars
    Hgg = np.zeros((P, P))
    Hgb = {}
    Hbb = {}
    n_rows = 0
    offsets = [(0.0, 1.0)] + [(float(db), float(fr)) for db, fr in nom.cosmic_bias_offsets]
    scale0 = 1.0 - sum(fr for _, fr in offsets[1:])
    offsets[0] = (0.0, scale0)
    law0 = (nom.p2, nom.cross_talk / nom.v_op, 0.0)
    D_op, dp2_op, da_op, db_op, lam_op = _pdf_terms(nom.v_op, nom, law0)
    thr = np.log(nom.threshold_pe)

    def add(ch, cols_g, Jg, cols_b, Jb, Irow, w):
        """Accumulate rows: Jg [n, 6, len(cols_g)] on global columns, Jb [n, 6, kb] on the channel's block."""
        nonlocal Hgg
        IJg = np.einsum("nkl,nlp->nkp", Irow, Jg) * w[:, None, None]
        n6 = Jg.shape[0] * Jg.shape[1]
        Hgg[np.ix_(cols_g, cols_g)] += Jg.reshape(n6, -1).T @ IJg.reshape(n6, -1)
        gb = np.einsum("nkp,nkb->npb", IJg, Jb)                 # [n, pg, kb]
        bb = np.einsum("nka,nkl,nlb->nab", Jb, Irow * w[:, None, None], Jb)
        for c in np.unique(ch):
            m = ch == c
            if c not in Hgb:
                Hgb[c] = np.zeros((P, Jb.shape[2]))
                Hbb[c] = np.zeros((Jb.shape[2], Jb.shape[2]))
            Hgb[c][cols_g] += gb[m].sum(0)
            Hbb[c] += bb[m].sum(0)

    def accumulate(s, ch, q, tm, Dq, Dt, refl, w):
        """Fisher rows of one block of exact chords: (q, t) per row and their derivatives Dq, Dt [n, N_GEO + 2 + M]
        (geometry, then log attenuation and log speed of the row's module, then the M table tangents)."""
        nonlocal n_rows
        if feb_map is not None and np.any(feb_all[ch[w > 0]] < 0):
            raise ValueError(f"channel {ch[(w > 0) & (feb_all[ch] < 0)][0]} has rows but no FEB in the channel map")
        module_of = body_of_bar(geom)[ch // 4]
        G = N_GEO
        for dB, frac in offsets:
            if frac <= 0:
                continue
            V = nom.v_op + dB
            if dB != 0:
                D_v, dp2_v, da_v, db_v, lam_v = _pdf_terms(V, nom, law0)
                pde = (1 - np.exp(-V / nom.p2)) / (1 - np.exp(-nom.v_op / nom.p2))
                dm0 = np.log(pde) + np.log((1 - lam_op) / (1 - lam_v)) + np.log(V / nom.v_op)
            else:
                dm0 = 0.0
            m = q + dm0
            mu_q, lsq, d_m, d_ls0, d_ex, v = _row_predictors(m, nom)
            mu_t = tm
            lst = np.full(len(m), np.log(nom.sigma_time_ns))
            pred = CrossingPrediction(mu_q, mu_t, lsq, lst, np.full(len(m), nom.walk_ns_per_log_pe), nom.log_pe_ref)
            tn = tm
            selc = Selection(np.full(len(m), thr), tn - nom.window_ns, tn + nom.window_ns)
            npred = ROW_PREDICTORS
            # predictors' Jacobian: columns
            Jg = np.zeros((len(m), npred, P))
            Jg[:, 0, :G] = d_m[0][:, None] * Dq[:, :G]
            Jg[:, 2, :G] = d_m[1][:, None] * Dq[:, :G]
            Jg[:, 1, :G] = Dt[:, :G]
            for mi in np.unique(module_of):
                if mi < 0:
                    continue
                msk = module_of == mi
                for cc, j in ((gi[f"{TOP_MODULES[mi]}.log_atten"], G), (gi[f"{TOP_MODULES[mi]}.log_speed"], G + 1)):
                    Jg[msk, 0, cc] = d_m[0][msk] * Dq[msk, j]
                    Jg[msk, 2, cc] = d_m[1][msk] * Dq[msk, j]
                    Jg[msk, 1, cc] = Dt[msk, j]
                if s == "T1":
                    cr = gi[f"{TOP_MODULES[mi]}.log_reflector"]
                    Jg[msk, 0, cr] = d_m[0][msk] * refl[msk]
                    Jg[msk, 2, cr] = d_m[1][msk] * refl[msk]
            for i_, tn_ in enumerate(tnames):
                cc = gi[tn_]
                Jg[:, 0, cc] = d_m[0] * Dq[:, G + 2 + i_]
                Jg[:, 2, cc] = d_m[1] * Dq[:, G + 2 + i_]
                Jg[:, 1, cc] = Dt[:, G + 2 + i_]
            Jg[:, 0, gi["log_sigma_log_pe"]] = d_ls0[0]
            Jg[:, 2, gi["log_sigma_log_pe"]] = d_ls0[1]
            Jg[:, 0, gi["excess_noise"]] = d_ex[0]
            Jg[:, 2, gi["excess_noise"]] = d_ex[1]
            Jg[:, 3, gi["log_sigma_time"]] = 1.0
            Jg[:, 4, gi["walk"]] = 1.0
            Jg[:, 5, gi[f"{s}.log_threshold"]] = 1.0
            # per-channel block (e, o, B_bd)
            Jb = np.zeros((len(m), npred, 3))
            Jb[:, 0, 0] = d_m[0]
            Jb[:, 2, 0] = d_m[1]
            Jb[:, 1, 1] = 1.0
            if dB != 0:
                dmB = -D_v + D_op                                  # d m / d B_bd (V = B - B_bd)
                Jb[:, 0, 2] = d_m[0] * dmB
                Jb[:, 2, 2] = d_m[1] * dmB
                fe = feb_all[ch]
                jp2 = dp2_v - dp2_op
                Jg[:, 0, gi["p2_dac"]] = d_m[0] * jp2
                Jg[:, 2, gi["p2_dac"]] = d_m[1] * jp2
                for f in np.unique(fe):
                    msk = fe == f
                    for nm_, dd_ in (("xt_a", da_v - da_op), ("xt_b", db_v - db_op)):
                        cc = gi[f"feb{f}.{nm_}"]
                        Jg[msk, 0, cc] = d_m[0][msk] * dd_
                        Jg[msk, 2, cc] = d_m[1][msk] * dd_
            wrow = w * frac
            add(ch, np.arange(P), Jg, None, Jb, censored_information(pred, selc), wrow)
            n_rows += int((wrow > 0).sum()) if dB == 0 else 0

    def t1_reflected(s, ch, xloc):
        """T1 reflector: d log PE / d log R = reflected fraction of a two-exponential model at the along-bar position
        ``xloc`` (bar frame) of each row."""
        if s != "T1":
            return np.zeros(len(ch))
        tname = cfg.sectors[s].table
        _, att_mm = table_propagation(tables[tname])
        bb = ch // 4
        la = l2w_all[bb, 2]
        L2 = 2 * geom.halflen[bb, la]
        # table frame: the read-out is at z = -half length; reflector < 0 flips z, so the SiPMs sit at
        # local +half length there and at -half length otherwise
        sgn = -1.0 if cfg.sectors[s].reflector < 0 else 1.0
        dist = L2 / 2 + sgn * xloc                       # to the read-out end
        direct = np.exp(-dist / att_mm)
        back = nom.t1_reflectivity * np.exp(-(2 * L2 - dist) / att_mm)
        return back / (direct + back)

    acc = dict(H_gg=Hgg, H_gb=Hgb, H_bb=Hbb, cc=([], []))
    if smear is not None:
        from . import k2_smear as SM
        pl_all = SM.plan(p, d, geom, smear, [s_ for s_ in sector_filter if s_ in names])
        chord_fn, forward_fn = smear_functions(p, d, t0, geom, centre_s, beta, fwd, nom.p_mu, dedx, chunk_steps)
        prof = LineProfile(len(p), P, smear.sigma_mm)
        module_of_bar = body_of_bar(geom)

        def add_groups(s, gpair, present, GL, r):
            Jg, _, Jd, gline, _ = smeared_maps(r, 4 * gpair, s, gi, P, module_of_bar)
            chs = 4 * r["bar"][gpair][:, None] + np.arange(4)[None]
            add_strip_groups(acc, prof, gline, chs, present, Jg[:, :MIX_SHARED], Jd[:, :MIX_SHARED], GL)

    n_smear = dict(nodes=0, pairs=0)
    import time
    t_start = time.perf_counter()

    def stamp():
        return f"{time.perf_counter() - t_start:.0f} s, {fwd.n_traces} traces"
    for s in sector_filter:
        if s not in names:
            continue
        if smear is not None:
            pl = pl_all.get(s)
            if pl is None or not len(pl["line"]):
                continue
            ranges = SM.chunks(pl, chunk_steps)
            for ic, (g0, g1) in enumerate(ranges):
                r = SM.evaluate(pl, g0, g1, theta0, chord_fn, forward_fn, smear, N_LOCAL,
                                log_threshold=float(np.log(nom.threshold_pe)))
                n_smear["nodes"] += r["n_nodes"]
                n_smear["pairs"] += r["n_pairs"]
                ch = 4 * r["bar"][r["pair"]] + r["sipm"]
                refl = t1_reflected(s, ch, r["xl"])
                n_grp = 0
                if smear.edge_model == "mixture":
                    # streams per chunk from the chunk's own lines (shards of one run differ)
                    tag = zlib.crc32(np.ascontiguousarray(np.c_[p, d][pl["line"][g0:g1]]).tobytes())
                    rng = np.random.default_rng([smear.mix_seed, TOP_SECTORS.index(s), tag])
                    gpair, present, GL = smeared_mixture_information(r, nom, refl, smear, rng)
                    n_grp = len(gpair)
                    if n_grp:
                        add_groups(s, gpair, present, GL, r)
                        n_rows += int(present.sum())
                    off = np.flatnonzero(r["mix"] < 0)
                    r = {k_: (v[off] if k_ in ROW_FIELDS else v) for k_, v in r.items()}
                    refl = refl[off]
                if len(r["q"]):
                    keys, Lam = smeared_local_information(r, nom, refl)
                    Jg, Jb, Jd, kline, kch = smeared_maps(r, keys, s, gi, P, module_of_bar)
                    add(kch, np.arange(P), Jg, None, Jb, Lam, np.ones(len(keys)))
                    prof.add(kline, kch, Jg, Jb, Jd, Lam)
                    n_rows += len(keys)
                    del Jg, Jb, Jd, Lam
                log(f"# {s}: smear chunk {ic + 1}/{len(ranges)} ({g1 - g0} line-layers, {r['n_nodes']} chords, "
                    f"{n_grp} strip groups; {stamp()})")
            continue
        sel = np.flatnonzero(secname == s)
        if not len(sel):
            continue
        starts = range(0, len(sel), chunk_steps)
        for i0 in starts:
            idx = sel[i0:i0 + chunk_steps]
            nreal = len(idx)
            if nreal < chunk_steps:                     # pad with repeats (weight 0) so shapes and compiles repeat
                idx = np.r_[idx, np.resize(sel[:chunk_steps], chunk_steps - nreal)]
            w_step = np.r_[np.ones(nreal), np.zeros(len(idx) - nreal)]
            b = bar[idx]
            args = (jnp.asarray(p[il[idx]]), jnp.asarray(d[il[idx]]), jnp.asarray(t0[il[idx]]),
                    jnp.asarray(sec_idx[idx]), jnp.asarray(body[idx]), jnp.asarray(geom.center[b]),
                    jnp.asarray(l2w_all[b]), jnp.asarray(geom.halflen[b, l2w_all[b, 0]]), jnp.asarray(centre_s),
                    beta)
            th = jnp.asarray(theta0)
            loc = np.asarray(chord(th, *args), np.float64)
            Jloc = np.asarray(chord_jac(th, *args), np.float64)                    # [n, 9, N_GEO]
            # host steps at the nominal chord, in the bar frame -> world
            steps = _steps_of_chords(geom, b, loc, nom.p_mu, dedx)
            Pin = steps[["x0", "y0", "z0"]].to_numpy()
            Pout = steps[["x1", "y1", "z1"]].to_numpy()
            ca = fwd.chunk_arrays(steps, np.full(len(b), MUON_PDG), np.arange(len(b)))
            val, jac = fwd.evaluate(ca, loc, group=s)
            slot_step = np.empty(len(ca["slots"]), np.int64)
            for k in ca["keys"]:
                slot_step[ca["fixed"][k]["slot"]] = ca["fixed"][k]["step"]
            ch = ca["slots"][:, 1]
            w = w_step[slot_step]
            q, tm = val[:, 0], val[:, 1]
            # geometry Jacobian of (q, t): chain the chord-input derivatives
            dq_geo = np.einsum("sk,skg->sg", jac[:, 0, :N_LOCAL], Jloc[slot_step])
            dt_geo = np.einsum("sk,skg->sg", jac[:, 1, :N_LOCAL], Jloc[slot_step])
            Dq = np.concatenate([dq_geo, jac[:, 0, N_LOCAL:]], 1)      # + the response and table tangents
            Dt = np.concatenate([dt_geo, jac[:, 1, N_LOCAL:]], 1)
            refl = np.zeros(len(ch))
            if s == "T1":
                bb = ch // 4
                la = l2w_all[bb, 2]
                mid_world = 0.5 * (Pin + Pout)[slot_step]
                refl = t1_reflected(s, ch, mid_world[np.arange(len(ch)), la] - geom.center[bb, la])
            accumulate(s, ch, q, tm, Dq, Dt, refl, w)
            log(f"# {s}: chunk {i0 // chunk_steps + 1}/{len(starts)} ({nreal} crossings; {stamp()})")
    cc = dict(cc_channels=np.zeros((0, 2), np.int64), H_cc=np.zeros((0, 2, 2)))
    if smear is not None:
        corr = prof.profile()
        Hgg += corr["H_gg"]
        for c, gb, bb in zip(corr["channels"].tolist(), corr["H_gb"], corr["H_bb"]):
            Hgb[c] += gb
            Hbb[c] += bb
        ck, cH = corr["cc_channels"], corr["H_cc"]
        ck, cH = merge_cc((ck, cH), acc["cc"])
        cc = dict(cc_channels=ck, H_cc=cH)
    chans = np.array(sorted(Hgb), np.int64)
    if smear is not None:
        per = {s_: int(len(pl_all[s_]["pair_bar"])) if s_ in pl_all else 0 for s_ in TOP_SECTORS}
        row_model = SMEAR_ROW_MODEL + ("+strip_mixture" if smear.edge_model == "mixture" else "")
        extra = dict(smear=dict(asdict(smear), row_model=row_model), n_chords=int(n_smear["nodes"]))
    else:
        per = {s_: int((secname == s_).sum()) for s_ in TOP_SECTORS}
        extra = {}
    return dict(names=gnames, febs=febs.tolist(), H_gg=Hgg, channels=chans,
                H_gb=np.stack([Hgb[c] for c in chans]) if len(chans) else np.zeros((0, P, 3)),
                H_bb=np.stack([Hbb[c] for c in chans]) if len(chans) else np.zeros((0, 3, 3)),
                n_rows=n_rows, n_crossings=int(sum(per.values())), n_lines=int(len(p)), crossings_per_sector=per,
                feb_of_channel=feb_all, sector_of_channel=np.array(names)[geom.sector[np.arange(nch) // 4]], **cc,
                **extra)


# ---------------------------------------------------------------------------------------------------------------------
# Scan information per channel (identical nominal for every channel)

def scan_channel_information(nom, dtype="float64"):
    """Information of one channel's scan runs in (B_bd, s, ped, sigma0, sigma1 | xt_a, xt_b, dark_r1, dark_r2, ap):
    [10, 10], the sum over the bias steps of both scans of the charge-spectrum and delay-spectrum Poisson
    information. Charges in operating-point SPE units, rates per ns, biases in DAC."""
    import jax
    import jax.numpy as jnp
    from hepsimlib.fit.fisher import poisson_information
    from hepsimlib.likelihood.spectra import delay_spectrum, spe_spectrum
    if dtype == "float64" and not jax.config.read("jax_enable_x64"):
        raise ValueError("scan_channel_information in float64 needs jax_enable_x64")
    dt = jnp.float64 if dtype == "float64" else jnp.float32
    b_bd = nom.b_op_dac - nom.v_op
    theta0 = np.array([b_bd, 1.0 / nom.v_op, 0.0, nom.spe_sigma0, nom.spe_sigma1,
                       nom.cross_talk / nom.v_op, 0.0, nom.dark_rate_per_ns / nom.v_op, 0.0,
                       nom.afterpulse_prob / nom.v_op])
    t_live = nom.pulses_per_channel_run / nom.dark_rate_per_ns
    e0, e1, de = nom.spe_edges
    qe = jnp.asarray(np.arange(e0, e1 + 1e-9, de), dt)
    t0, t1, dtb = nom.delay_edges_ns
    te = jnp.asarray(np.arange(t0, t1 + 1e-9, dtb), dt)
    taus = jnp.asarray(nom.trap_lifetimes_ns, dt)
    wts = jnp.asarray(nom.trap_weights, dt)

    def model(th, B):
        bbd, s, ped, s0, s1, a, b2, r1, r2, ap = th
        V = B - bbd
        rate = r1 * V + r2 * V * V
        n = rate * t_live
        lam = a * V + b2 * V * V
        spe = spe_spectrum(qe, n, s * V, ped, s0, s1, lam)
        # the delays start from the pulses already counted in the charge spectrum: their number is data here, not a
        # second measurement of the rate (no gradient through it)
        n_obs = jax.lax.stop_gradient(jnp.sum(spe))
        dly = delay_spectrum(te, n_obs, rate, ap * V, taus, wts)
        return jnp.concatenate([spe, dly])

    info = np.zeros((10, 10))
    for B in tuple(nom.scan_a) + tuple(nom.scan_b):
        th = jnp.asarray(theta0, dt)
        mu = np.asarray(model(th, B), np.float64)
        J = np.asarray(jax.jacfwd(model)(th, float(B)), np.float64)
        info += poisson_information(J, mu)
    return info, theta0


# ---------------------------------------------------------------------------------------------------------------------
# Combine and report

def _stable_cov(H):
    """Covariance of a dense information by a diagonally scaled eigen-decomposition; directions with scaled
    eigenvalue below 1e-12 of the largest are null and left out of the pseudo-inverse (``report`` gives every
    parameter that loads on one an infinite error)."""
    d = np.sqrt(np.clip(np.diag(H), 1e-300, None))
    Hs = H / np.outer(d, d)
    ev, V = np.linalg.eigh(0.5 * (Hs + Hs.T))
    keep = ev > 1e-12 * ev.max()
    covs = (V[:, keep] / ev[keep]) @ V[:, keep].T
    return covs / np.outer(d, d), ev, V, keep


def combine(partials, nom, *, alignment=None, log=print):
    """Add cosmic shards, the scan block (per channel, Schur-profiled) and the alignment geometry information.

    ``alignment``: dict ``names`` (geometry names in this module's convention) and ``info`` (their information from
    the alignment fit at data size), or None. Returns the dense information of the reported parameters (globals plus
    per-channel e, o) with the scan nuisances profiled, the names, and bookkeeping."""
    from hepsimlib.fit.fisher import profile_blocks
    smears = {json.dumps(pt.get("smear"), sort_keys=True) for pt in partials}
    if len(smears) > 1:
        raise ValueError(f"the partials mix track-position smearing settings ({sorted(smears)}): combine one at a time")
    names = partials[0]["names"]
    P = len(names)
    Hgg = sum(pt["H_gg"] for pt in partials)
    chans = np.unique(np.concatenate([pt["channels"] for pt in partials]))
    pos = {c: i for i, c in enumerate(chans)}
    nC = len(chans)
    Hgb = np.zeros((nC, P, 3))
    Hbb = np.zeros((nC, 3, 3))
    for pt in partials:
        if pt["names"] != names:
            raise ValueError("partials have different parameter layouts (FEB sets): run them on the same geometry")
        for k, c in enumerate(pt["channels"]):
            Hgb[pos[c]] += pt["H_gb"][k]
            Hbb[pos[c]] += pt["H_bb"][k]
    # dense layout: globals, then e[c], o[c] per channel; the channel's B_bd joins the scan block
    D = P + 2 * nC
    H = np.zeros((D, D))
    H[:P, :P] = Hgg
    ie = P + np.arange(nC)
    io = P + nC + np.arange(nC)
    H[:P, ie] = Hgb[:, :, 0].T
    H[:P, io] = Hgb[:, :, 1].T
    H[ie, :P], H[io, :P] = H[:P, ie].T, H[:P, io].T
    H[ie, ie] = Hbb[:, 0, 0]
    H[io, io] = Hbb[:, 1, 1]
    H[ie, io] = H[io, ie] = Hbb[:, 0, 1]
    # cross-channel (e, o) couplings of the per-line offset profile (the channels of a line share its offset)
    cc_c = np.concatenate([np.asarray(pt.get("cc_channels", np.zeros((0, 2))), np.int64).reshape(-1, 2)
                           for pt in partials])
    cc_h = np.concatenate([np.asarray(pt.get("H_cc", np.zeros((0, 2, 2))), float).reshape(-1, 2, 2)
                           for pt in partials])
    if len(cc_c):
        ia, ib = np.searchsorted(chans, cc_c[:, 0]), np.searchsorted(chans, cc_c[:, 1])
        if np.any(chans[np.minimum(ia, nC - 1)] != cc_c[:, 0]) or np.any(chans[np.minimum(ib, nC - 1)] != cc_c[:, 1]):
            raise ValueError("cross-channel couplings of a channel without its own block")
        for r_, a_ in ((0, ie), (1, io)):
            for c_, b_ in ((0, ie), (1, io)):
                np.add.at(H, (a_[ia], b_[ib]), cc_h[:, r_, c_])
                np.add.at(H, (b_[ib], a_[ia]), cc_h[:, r_, c_])
    # scan block per channel: (B_bd, s, ped, sigma0, sigma1) profiled; couples to the FEB laws and (cosmic bias
    # offsets) to e[c] and the globals through B_bd
    Iscan, scan0 = scan_channel_information(nom)
    feb_all = partials[0]["feb_of_channel"]
    for pt in partials[1:]:
        if not np.array_equal(pt["feb_of_channel"], feb_all):
            raise ValueError("the partials label the FEBs differently (another channel map, or one with --conditions "
                             "and one without): combine shards of one map")
    gi = {n: i for i, n in enumerate(names)}
    k = 5
    Hb_gb = np.zeros((nC, D, k))
    Hb_bb = np.zeros((nC, k, k))
    for ci, c in enumerate(chans):
        Hb_bb[ci] = Iscan[:5, :5]
        Hb_bb[ci, 0, 0] += Hbb[ci, 2, 2]
        f = int(feb_all[c])
        if f < 0:
            raise ValueError(f"channel {c} has rows but no FEB in the channel map")
        cols = [gi[f"feb{f}.{law}"] for law in FEB_LAW]
        Hb_gb[ci, cols, :] = Iscan[5:, :5]
        H[np.ix_(cols, cols)] += Iscan[5:, 5:]
        # cosmic couplings of B_bd (non-zero only with cosmic bias offsets)
        Hb_gb[ci, :P, 0] += Hgb[ci, :, 2]
        Hb_gb[ci, ie[ci], 0] += Hbb[ci, 0, 2]
        Hb_gb[ci, io[ci], 0] += Hbb[ci, 1, 2]
    if alignment is not None:
        for i, ni in enumerate(alignment["names"]):
            for j, nj in enumerate(alignment["names"]):
                H[gi[ni], gi[nj]] += alignment["info"][i][j]
    # gauge: a common translation of all modules of a sector is the sector translation (exactly degenerate); module
    # translations are relative to their sector, eliminated exactly (see module_gauge)
    H, Hb_gb, keep, dependent = module_gauge(H, Hb_gb, names)
    gnames = [n for i, n in enumerate(names) if keep[i]]
    # parameters with no information at all (FEBs without channels, p2 without bias offsets, uncrossed modules): fixed
    S, cov_blocks = profile_blocks(H, Hb_gb, Hb_bb)
    free = np.diag(S) > 0
    return dict(S=S, names=gnames + [f"e[{c}]" for c in chans] + [f"o[{c}]" for c in chans], free=free,
                channels=chans, n_global=len(gnames), cov_blocks=cov_blocks, scan_nominal=scan0.tolist(),
                Iscan=Iscan, feb_of_channel=feb_all, dependent=dependent)


def module_gauge(H, Hb_gb, names):
    """Impose the module gauge exactly: per sector and axis, the translations of the modules with information sum to
    zero. The last such module is eliminated (x_last = -sum of the others), i.e. the information is transformed as
    T^T H T with T's column of a kept module x_i equal to e_i - e_last.

    ``H`` [D, D] and ``Hb_gb`` [B, D, k] (the channel-block couplings) with the first ``len(names)`` rows the globals.
    Returns (H, Hb_gb, keep [D] bool, dependent {eliminated name: [the names it is minus the sum of]}). Modules without
    information are left in (``combine`` fixes them); a sector-axis with a single crossed module pins that module.

    "With information" is relative: a module whose diagonal is below ``1e-12`` of the largest in its sector-axis (the
    null cut of ``_stable_cov``) stays out of the gauge. Inside it, its translation with the sector translation would
    be a numerically null direction, as for an uncrossed module."""
    H = np.array(H, np.float64)
    Hb_gb = np.array(Hb_gb, np.float64)
    gi = {n: i for i, n in enumerate(names)}
    keep = np.ones(H.shape[0], bool)
    dependent = {}
    diag = np.diag(H).copy()
    for sec in TOP_SECTORS:
        for dof in MODULE_DOF:
            mods = [f"{m}.{dof}" for m in TOP_MODULES if m.startswith(sec) and f"{m}.{dof}" in gi]
            floor = 1e-12 * max([diag[gi[m]] for m in mods], default=0.0)
            mods = [m for m in mods if diag[gi[m]] > floor and diag[gi[m]] > 0]
            if not mods:
                continue
            last, others = mods[-1], mods[:-1]
            j = gi[last]
            ii = [gi[m] for m in others]
            if ii:
                H[:, ii] -= H[:, [j]]
                H[ii, :] -= H[[j], :]
                Hb_gb[:, ii, :] -= Hb_gb[:, [j], :]
            keep[j] = False
            dependent[last] = others
    H = H[np.ix_(keep, keep)]
    return 0.5 * (H + H.T), Hb_gb[:, keep, :], keep, dependent


def blocks_of(names, n_global):
    """Report blocks by name."""
    out = {}
    for i, n in enumerate(names):
        if i >= n_global:
            b = "channel gain/eff e" if n.startswith("e[") else "channel t0 o"
        elif n.split(".")[-1] in POSE or n in ("e_x", "e_z"):
            b = "geometry: sector pose + slope scales"
        elif n.split(".")[-1] in MODULE_DOF:
            b = "geometry: module translations"
        elif n.endswith(("log_atten", "log_speed", "log_reflector")):
            b = "light: attenuation, speed, reflector"
        elif n in ("log_sigma_log_pe", "excess_noise", "log_sigma_time", "walk"):
            b = "widths and walk"
        elif n.endswith("log_threshold"):
            b = "thresholds"
        else:
            b = "SiPM law (p2, FEB laws)"
        out.setdefault(b, []).append(i)
    return out


def report(comb, partials, nom, *, n_weak=12):
    """The forecast report (dict, JSON-ready)."""
    from hepsimlib.fit.fisher import sequential_assessment
    S, free, names = comb["S"], comb["free"], comb["names"]
    iF = np.flatnonzero(free)
    Sf = S[np.ix_(iF, iF)]
    nf = [names[i] for i in iF]
    cov, ev, V, keep = _stable_cov(Sf)
    err = np.sqrt(np.clip(np.diag(cov), 0, None))
    # a parameter on an exactly degenerate (null) direction is not measured: infinite error, not the pseudo-inverse's
    null_load = (V[:, ~keep] ** 2).sum(1) if (~keep).any() else np.zeros(len(nf))
    on_null = null_load > 1e-6
    err = np.where(on_null, np.inf, err)
    gl = [i for i, n in enumerate(nf) if not n.startswith(("e[", "o["))]
    crb = {nf[i]: float(err[i]) for i in gl}
    # modules eliminated by the gauge: minus the sum of the others of their sector and axis. A module that is the only
    # one with information in its sector-axis is fixed by the gauge (no error: NaN, listed in gauge_fixed); one whose
    # others include a fixed or null parameter is not measured (inf)
    dependent = comb.get("dependent", {})
    pos_f = {n: i for i, n in enumerate(nf)}
    gauge_fixed = [d for d, o in dependent.items() if not o]
    for dep, others in dependent.items():
        if not others:
            crb[dep] = float("nan")
            continue
        ii = [pos_f[o] for o in others if o in pos_f]
        if len(ii) < len(others) or any(on_null[i] for i in ii):
            crb[dep] = float("inf")
        else:
            crb[dep] = float(np.sqrt(max(float(cov[np.ix_(ii, ii)].sum()), 0.0)))
    # per-channel distributions
    def dist(prefix):
        v = np.array([err[i] for i, n in enumerate(nf) if n.startswith(prefix)])
        return {} if not len(v) else dict(n=int(len(v)), median=float(np.median(v)), p16=float(np.percentile(v, 16)),
                                          p84=float(np.percentile(v, 84)), max=float(v.max()))
    out = dict(schema=SCHEMA, nominal=asdict(nom), n_lines=int(sum(p_["n_lines"] for p_ in partials)),
               n_crossings=int(sum(p_["n_crossings"] for p_ in partials)),
               smear=partials[0].get("smear"),
               n_chords=int(sum(p_.get("n_chords", p_["n_crossings"]) for p_ in partials)),
               crossings_per_sector={s: int(sum(p_["crossings_per_sector"][s] for p_ in partials))
                                     for s in TOP_SECTORS},
               n_channels=int(len(comb["channels"])), fixed_no_information=[names[i] for i in np.flatnonzero(~free)],
               null_parameters=([nf[i] for i in np.flatnonzero(on_null) if not nf[i].startswith(("e[", "o["))]
                                + [d for d in dependent if np.isinf(crb[d])]),
               module_gauge={d: ("-(" + " + ".join(o) + ")") if o else "0" for d, o in dependent.items()},
               gauge_fixed=gauge_fixed,
               n_null_channel_terms=int(sum(on_null[i] for i, n in enumerate(nf) if n.startswith(("e[", "o[")))),
               crb_globals=crb, crb_channel_e=dist("e["), crb_channel_o=dist("o["))
    # derived: sector yields = mean e over the sector's channels (gauge mean log gain = 0)
    chans = comb["channels"]
    sec_of = None
    if "sector_of_channel" in partials[0]:
        sec_of = np.asarray(partials[0]["sector_of_channel"])
    if sec_of is not None:
        idx_e = {c: nf.index(f"e[{c}]") for c in chans if f"e[{c}]" in nf}
        yl = {}
        for s in TOP_SECTORS:
            cs = [idx_e[c] for c in chans if c in idx_e and sec_of[c] == s]
            if not cs:
                continue
            w = np.zeros(len(nf))
            w[cs] = 1.0 / len(cs)
            yl[s] = float(np.sqrt(w @ cov @ w))
        out["crb_sector_log_yield_gauge"] = yl
        # absolute scale: plus the scan's error on log G(V_op) = log s + log V_op, averaged over the channels
        cb = comb["cov_blocks"](comb_cov_full(comb, cov, iF))
        jl = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        s0 = comb["scan_nominal"]
        jl[0] = -1.0 / nom.v_op
        jl[1] = 1.0 / s0[1]
        g_err = np.sqrt(np.einsum("i,cij,j->c", jl, cb, jl))
        out["crb_channel_log_gain_at_op_from_scan"] = dict(median=float(np.median(g_err)))
        out["crb_channel_scan"] = {nm: dict(median=float(np.median(np.sqrt(cb[:, i, i]))))
                                   for i, nm in enumerate(("B_bd_dac", "gain_slope", "pedestal", "sigma0", "sigma1"))}
        out["crb_channel_scan"]["gain_slope_relative"] = dict(median=float(np.median(np.sqrt(cb[:, 1, 1]) / s0[1])))
    # weak directions (information scaled to a unit diagonal), loadings of channel terms summarised
    order = np.argsort(ev)
    weak = []
    for j in order[:n_weak]:
        v = V[:, j]
        big = np.argsort(-np.abs(v))
        load = {}
        for i in big[:40]:
            if abs(v[i]) < 0.05:
                break
            key = nf[i] if not nf[i].startswith(("e[", "o[")) else nf[i][0] + "[channel]"
            load[key] = load.get(key, 0.0) + float(v[i] ** 2)
        weak.append(dict(eigenvalue=float(ev[j]), null=bool(not keep[j]),
                         loadings_sq={k: round(x, 4) for k, x in sorted(load.items(), key=lambda kv: -kv[1])}))
    out["weak_directions"] = weak
    out["n_null_directions"] = int((~keep).sum())
    # block correlations
    bl = blocks_of(nf, len(gl))
    rho = cov / np.outer(np.where(err > 0, err, 1), np.where(err > 0, err, 1))
    bc = {}
    bnames = list(bl)
    for a_ in bnames:
        for b_ in bnames:
            if b_ < a_:
                continue
            r = rho[np.ix_(bl[a_], bl[b_])]
            if a_ == b_:
                r = r[~np.eye(len(bl[a_]), dtype=bool)] if len(bl[a_]) > 1 else np.zeros(0)
            if r.size:
                bc[f"{a_} | {b_}"] = dict(max_abs=float(np.nanmax(np.abs(r))), rms=float(np.sqrt(np.nanmean(r ** 2))))
    out["block_correlations"] = bc
    # K6: geometry (a) vs everything else (b)
    # on the measured parameters only (those on exactly degenerate directions are listed in null_parameters)
    ga = [i for i, n in enumerate(nf) if n in set(geometry_names()) and not on_null[i]]
    gb = [i for i in range(len(nf)) if i not in set(ga) and not on_null[i]]
    if ga and gb:
        try:
            sel = np.array(ga + gb)
            Sm = Sf[np.ix_(sel, sel)]
            # near-degenerate (not null) directions: a negligible ridge (1e-9 of each diagonal) keeps the blocks
            # invertible
            k6 = sequential_assessment(Sm + np.diag(np.diag(Sm)) * 1e-9, np.arange(len(ga)),
                                       len(ga) + np.arange(len(gb)), names=[nf[i] for i in sel])
            per = k6["bias_per_parameter"]
            top = []
            for ai in range(per.shape[0]):
                j = int(np.argmax(per[ai]))
                top.append(dict(geometry=k6["names_a"][ai], max_bias_sigma=float(per[ai, j]),
                                from_response=k6["names_b"][j], propagated_sigma=float(k6["bias_propagated"][ai]),
                                sigma_sequential=float(k6["sigma_a_sequential"][ai]),
                                sigma_joint=float(k6["sigma_a_joint"][ai])))
            rr = rho[np.ix_(ga, gb)]
            worst = []
            for ai, a_i in enumerate(ga):
                j = int(np.nanargmax(np.abs(rr[ai])))
                worst.append(dict(geometry=nf[a_i], max_abs_rho=float(abs(rr[ai, j])), with_=nf[gb[j]]))
            max_rho, max_bias = float(k6["max_abs_rho"]), float(k6["max_bias_sigma"])
            # modules eliminated by the gauge are geometry too: x_dep = w . x_a with w = -1 on the others
            dep_rows = _k6_dependent_rows(Sm + np.diag(np.diag(Sm)) * 1e-9, len(ga), [nf[i] for i in ga],
                                          [nf[i] for i in gb], dependent)
            for r in dep_rows:
                top.append(r["bias"])
                worst.append(r["rho"])
                max_rho = max(max_rho, r["rho"]["max_abs_rho"])
                max_bias = max(max_bias, r["bias"]["max_bias_sigma"], r["bias"]["propagated_sigma"])
            out["k6"] = dict(max_abs_rho=max_rho, max_bias_sigma=max_bias,
                             sequential=bool(max_rho < k6["rho_max"] and max_bias < k6["bias_max"]),
                             rule="sequential only if every |rho| < 0.3 and every induced bias < 0.3 sequential "
                             "sigma (gauge-eliminated modules included)", per_geometry=top, rho_per_geometry=worst)
        except np.linalg.LinAlgError as exc:
            out["k6"] = dict(error=f"singular block: {exc}")
    return out


def _k6_dependent_rows(H, na, names_a, names_b, dependent):
    """K6 rows for the gauge-eliminated modules: each is x_dep = w . x_a (w = -1 on the others of its sector-axis), so
    its sequential and joint errors, its bias from each fixed ``b`` parameter and its correlations with ``b`` follow
    from those of block ``a`` (the first ``na`` rows of ``H``). Modules fixed by the gauge, or whose others are not all
    measured, are skipped."""
    from hepsimlib.fit.fisher import fixed_block_bias
    ia, ib = np.arange(na), na + np.arange(H.shape[0] - na)
    pos = {n: i for i, n in enumerate(names_a)}
    cov_a_seq = np.linalg.inv(H[np.ix_(ia, ia)])
    cov_b_first = np.linalg.inv(H[np.ix_(ib, ib)])
    sb_first = np.sqrt(np.diag(cov_b_first))
    M = fixed_block_bias(H, ia, ib)
    cov = np.linalg.inv(H)
    sb_joint = np.sqrt(np.diag(cov)[ib])
    rows = []
    for dep, others in dependent.items():
        if not others or any(o not in pos for o in others):
            continue
        w = np.zeros(na)
        w[[pos[o] for o in others]] = -1.0
        s_seq = float(np.sqrt(w @ cov_a_seq @ w))
        s_joint = float(np.sqrt(w @ cov[np.ix_(ia, ia)] @ w))
        per = np.abs((w @ M) * sb_first) / s_seq
        prop = float(np.sqrt(max(float(w @ M @ cov_b_first @ M.T @ w), 0.0))) / s_seq
        r = np.abs(w @ cov[np.ix_(ia, ib)]) / (s_joint * sb_joint)
        j, k = int(np.argmax(per)), int(np.nanargmax(r))
        rows.append(dict(bias=dict(geometry=dep, max_bias_sigma=float(per[j]), from_response=names_b[j],
                                   propagated_sigma=prop, sigma_sequential=s_seq, sigma_joint=s_joint),
                         rho=dict(geometry=dep, max_abs_rho=float(r[k]), with_=names_b[k])))
    return rows


def scale_partials(parts, n_lines):
    """Cosmic information of a random subset of lines scaled to ``n_lines`` lines (counts scaled alike)."""
    f = float(n_lines) / sum(p_["n_lines"] for p_ in parts)
    out = []
    for p_ in parts:
        q = dict(p_)
        for k in ("H_gg", "H_gb", "H_bb", "H_cc"):
            if k in p_:
                q[k] = np.asarray(p_[k]) * f
        for k in ("n_rows", "n_crossings", "n_lines", "n_chords"):
            if k in p_:
                q[k] = int(round(p_[k] * f))
        q["crossings_per_sector"] = {s: int(round(v * f)) for s, v in p_["crossings_per_sector"].items()}
        q["scale"] = f
        out.append(q)
    return out


def comb_cov_full(comb, cov_free, iF):
    """The dense covariance on every reported parameter (zero for fixed ones)."""
    n = comb["S"].shape[0]
    full = np.zeros((n, n))
    full[np.ix_(iF, iF)] = cov_free
    return full


# ---------------------------------------------------------------------------------------------------------------------
# Alignment block from a tmplfit-joint covariance

def alignment_block(cov, tmplfit_names=None):
    """Information of the geometry from a tmplfit-joint covariance [23 or more]: per sector (EX, T1, T2)
    (ax, ay, az, wx, wy, wz, tau), then e_x, e_z. tau is marginalised (here the time zero is the mean channel offset).
    Returns dict(names, info) in this module's names."""
    C = np.asarray(cov, float)
    tn = tmplfit_names or [f"{s}.{p}" for s in TOP_SECTORS for p in POSE + ("tau",)] + ["e_x", "e_z"]
    keep = [i for i, n in enumerate(tn) if not n.endswith(".tau") and i < C.shape[0]]
    Ck = C[np.ix_(keep, keep)]          # marginalising tau = dropping it from the covariance
    good = np.isfinite(np.diag(Ck)) & (np.diag(Ck) > 0)
    keep = [k for k, g in zip(keep, good) if g]
    Ck = C[np.ix_(keep, keep)]
    return dict(names=[tn[i] for i in keep], info=np.linalg.inv(Ck).tolist())


# ---------------------------------------------------------------------------------------------------------------------
# CLI

def load_partial(path):
    """A partial written by the ``partial`` command (NPZ) as the dict ``cosmic_partial`` returns."""
    with np.load(path, allow_pickle=False) as z:
        return dict(names=[str(x) for x in z["names"]], febs=z["febs"].tolist(), H_gg=z["H_gg"],
                    channels=z["channels"], H_gb=z["H_gb"], H_bb=z["H_bb"], n_rows=int(z["n_rows"]),
                    n_crossings=int(z["n_crossings"]), n_lines=int(z["n_lines"]),
                    crossings_per_sector=json.loads(str(z["crossings_per_sector"])),
                    feb_of_channel=z["feb_of_channel"], sector_of_channel=z["sector_of_channel"],
                    smear=json.loads(str(z["smear"])) if "smear" in z.files else None,
                    n_chords=int(z["n_chords"]) if "n_chords" in z.files else int(z["n_crossings"]),
                    cc_channels=z["cc_channels"] if "cc_channels" in z.files else np.zeros((0, 2), np.int64),
                    H_cc=z["H_cc"] if "H_cc" in z.files else np.zeros((0, 2, 2)))


def _setup(args):
    import jax
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    from .. import geometry, response_config
    from ..response import photons as PH
    from ..response import sipm
    geom = geometry.from_offline_config(geometry.find_counters(args.counters))
    chain = response_config.build(response_config.parse(args.config))
    tables = PH.load_tables(chain.response)
    return geom, chain, tables, sipm.photon_map()


def _nominal(args):
    nom = Nominal()
    if args.nominal:
        over = json.load(open(args.nominal))
        nom = Nominal(**{**asdict(nom), **{k: (tuple(map(tuple, v)) if k == "cosmic_bias_offsets" else
                                               tuple(v) if isinstance(v, list) else v) for k, v in over.items()}})
    return nom


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("partial", help="cosmic information of one shard of lines (NPZ out)")
    a.add_argument("lines", help="NPZ with x0, z0, t0, sx, sz (detector frame, y = 0)")
    a.add_argument("counters")
    a.add_argument("out")
    a.add_argument("--config")
    a.add_argument("--nominal", help="JSON overriding Nominal fields")
    a.add_argument("--detector-z0-mm", type=float, required=True)
    a.add_argument("--shard", type=int, default=0)
    a.add_argument("--nshards", type=int, default=1)
    a.add_argument("--chunk-steps", type=int, default=1024)
    a.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    a.add_argument("--max-lines", type=int, default=0)
    a.add_argument("--position-sigma-mm", type=float, default=0.0,
                   help="track-position resolution at the CRV per coordinate (x, z) [mm]: average the response over "
                        "it (k2_smear); 0 = exact chords")
    a.add_argument("--smear-n-sigma", type=float, default=4.0)
    a.add_argument("--smear-across-cells", type=int, default=8)
    a.add_argument("--smear-along-step", type=float, default=0.5, help="along-bar cell width near an end [sigma]")
    a.add_argument("--edge-sigma-mm", type=float, default=0.5,
                   help="Gaussian width of each bar's edges with smearing (floor on their sharpness; 0: exact)")
    a.add_argument("--edge-model", default="mixture", choices=("mixture", "average"),
                   help="partly-inside strips with smearing: information of the offset mixture over each strip "
                        "(default) or its average (k2_smear)")
    a.add_argument("--mix-draws", type=int, default=32, help="Monte Carlo outcomes per strip group (mixture)")
    a.add_argument("--mix-seed", type=int, default=0)
    a.add_argument("--no-pad", action="store_true", help="compile each chunk shape (default: one shape per sector)")
    a.add_argument("--table-tangents", default=None,
                   help="directory of K4 step-A optical table tangents (k4_optical): adds the optical parameters, "
                        "two independent halves each, as global columns (not with --position-sigma-mm)")
    a.add_argument("--tangent-keys", default=None, help="comma list of optical parameters (default: all)")
    a.add_argument("--conditions", default=None,
                   help="conditions CSV (crv_conditions, built with --ordinal) whose roc/feb columns label the FEBs; "
                        "default: the synthetic approximation")
    c = sub.add_parser("combine", help="add shards, the scan and the alignment block; write the report (JSON)")
    c.add_argument("out")
    c.add_argument("partials", nargs="+")
    c.add_argument("--nominal")
    c.add_argument("--alignment", help="JSON with a tmplfit-joint covariance ('cov') or a list of them ('covs')")
    c.add_argument("--scale-to-lines", type=float, default=0.0,
                   help="scale the cosmic information of the shards to this many lines (the shards are a random "
                        "subset of a shuffled sample; the information is additive over lines)")
    args = ap.parse_args(argv)
    if args.cmd == "partial":
        geom, chain, tables, pmap = _setup(args)
        nom = _nominal(args)
        with np.load(args.lines) as z:
            lines = {k: z[k] for k in ("x0", "z0", "t0", "sx", "sz")}
        n = len(lines["x0"])
        sel = np.arange(n)[args.shard::args.nshards]
        if args.max_lines:
            sel = sel[:args.max_lines]
        lines = {k: v[sel] for k, v in lines.items()}
        smear = None
        if args.position_sigma_mm < 0:
            ap.error("--position-sigma-mm must be >= 0 (0: exact chords)")
        if args.position_sigma_mm > 0:
            from .k2_smear import Smear
            smear = Smear(args.position_sigma_mm, n_sigma=args.smear_n_sigma, across_cells=args.smear_across_cells,
                          along_step=args.smear_along_step, edge_sigma_mm=args.edge_sigma_mm,
                          edge_model=args.edge_model, mix_draws=args.mix_draws, mix_seed=args.mix_seed)
        feb_map = None
        if args.conditions:
            from .crv_conditions import load_csv
            from .. import geometry, readout
            cond = load_csv(args.conditions)
            feb_map = (cond["roc"], cond["feb"])
            with open(geometry.find_counters(args.counters)) as stream:
                present = readout.sensor_mask(geom, geometry.parse_simpleconfig(stream.read()))
            check_feb_labels(feb_of_channel(geom, *feb_map), present, geom)
        tt = None
        if args.table_tangents:
            if smear is not None:
                ap.error("--table-tangents does not take --position-sigma-mm yet")
            from . import k4_optical
            tt = k4_optical.forward_tangents(tables, args.table_tangents, args.dtype,
                                             keys=args.tangent_keys.split(",") if args.tangent_keys else None)
        pt = cosmic_partial(lines, geom, chain.response, chain.sipm, tables, pmap, nom,
                            detector_z0_mm=args.detector_z0_mm, dtype=args.dtype, chunk_steps=args.chunk_steps,
                            smear=smear, pad=not args.no_pad, feb_map=feb_map, table_tangents=tt)
        np.savez(args.out, names=np.array(pt["names"]), febs=np.array(pt["febs"]), H_gg=pt["H_gg"],
                 channels=pt["channels"], H_gb=pt["H_gb"], H_bb=pt["H_bb"], n_rows=pt["n_rows"],
                 n_crossings=pt["n_crossings"], n_lines=pt["n_lines"],
                 crossings_per_sector=json.dumps(pt["crossings_per_sector"]), feb_of_channel=pt["feb_of_channel"],
                 sector_of_channel=pt["sector_of_channel"], smear=json.dumps(pt.get("smear")),
                 n_chords=pt.get("n_chords", pt["n_crossings"]), cc_channels=pt["cc_channels"], H_cc=pt["H_cc"])
        return
    import jax
    jax.config.update("jax_enable_x64", True)
    nom = _nominal(args)
    parts = [load_partial(f) for f in args.partials]
    if args.scale_to_lines:
        parts = scale_partials(parts, args.scale_to_lines)
    align = None
    if args.alignment:
        A = json.load(open(args.alignment))
        covs = A.get("covs") or [A["cov"]]
        align = alignment_block(np.mean([np.asarray(x, float) for x in covs], axis=0), A.get("names"))
    results = {}
    for label, use in (("response_geometry", None), ("with_alignment", align)):
        if label == "with_alignment" and use is None:
            continue
        comb = combine(parts, nom, alignment=use)
        results[label] = report(comb, parts, nom)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1, allow_nan=True, default=float)
        fh.write("\n")


if __name__ == "__main__":
    main()
