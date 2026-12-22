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
SMEAR_ROW_MODEL = "pair_hurdle"  # smeared rows: one crossing outcome per (line, bar), censored rows given it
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


def feb_of_channel(geom):
    """FEB label per channel (approximation: 64 channels = one module end, two layers): (body, end, layer // 2)."""
    ch = np.arange(4 * geom.nbars)
    bar, sipm = ch // 4, ch % 4
    key = np.stack([geom.sector[bar], geom.module[bar], sipm % 2, geom.layer[bar] // 2], 1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.ravel()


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
    zero; padded chord inputs are read by no row."""

    def __init__(self, geom, cfg, scfg, tables, pmap, dtype="float64", grid_ns=128, n_classes=32, chunk=1 << 12,
                 sb=None, pad=True):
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
        self._hw = {}           # per group: high-water shapes (rows and capacity per key, slots) and row templates
        self._prop = {}         # table key -> propagation (for keys a padded chunk carries without rows)
        self.n_compiles = 0     # forwards built (one per chunk signature)
        self.n_traces = 0       # jit traces: every new input shape of a built forward traces and compiles again

    def chunk_arrays(self, steps, pdg, crossing):
        """Host structure of a chunk: rows per table key (static index arrays and flips), slots, t_ref."""
        from ..response import expected as EXP
        from scintfibrefastsim.response import expected_jax as EJ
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
            if k not in self._ets:
                tname = er.propagation[k][0]
                self._ets[k] = EJ.ExpectedTable(self.tables[tname], self.dtype)
            self._prop[k] = er.propagation[k]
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
        sig = (keys, n_slots, sbs, rows)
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

        def f(eps, local, fixed, t_ref, slot_chan):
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
                o = EJ.expected_arrivals(ets[k], rows, S, t_ref=t_ref, grid=(t_ref, edges),
                                         interpolation="linear", chunk=self.chunk, SB=sbs[keys.index(k)],
                                         hist_sources=("scint",))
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

        def value_and_jac(local, fixed, t_ref, slot_chan):
            self.n_traces += 1                      # runs only while tracing
            eps = jnp.zeros(N_LOCAL + 2, dt)
            with jax.default_matmul_precision("highest"):
                val = f(eps, local, fixed, t_ref, slot_chan)
                jac = jax.jacfwd(f)(eps, local, fixed, t_ref, slot_chan)     # [S, 2, 11]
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
        """(values [S, 2]: log E[PE], mean time relative to t_ref; jac [S, 2, N_LOCAL + 2]) for chunk structure ``ca``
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
        val, jac = fn(jnp.asarray(local, self.dtype), fixed, jnp.asarray(ca["t_ref"], self.dtype),
                      jnp.asarray(ca["slots"][:, 1]))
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


def _miss_gradient(pred, sel):
    """P(miss) m of the censored crossing likelihood and its gradient g = d m / d eta [n, 6] in
    ``censored.INFO_PARAMETERS`` (the five predictors, then the log threshold: D of ``censored_information``)."""
    from scipy.special import ndtr
    from hepsimlib.likelihood.censored import LOG_SQRT_2PI, censored_nll
    n = np.broadcast(*[np.asarray(x) for x in tuple(pred) + tuple(sel)]).size
    mq, mt, lsq, lst, walk, ref = (np.broadcast_to(np.asarray(x, float), (n,)) for x in pred)
    lthr, lo, hi = (np.broadcast_to(np.asarray(x, float), (n,)) for x in sel)
    nll, gn = censored_nll(pred, sel, np.zeros(n, bool), grad=True)
    m = np.exp(-nll)
    g = np.zeros((n, 6))
    g[:, :5] = np.where(np.isfinite(gn) & (m > 0)[:, None], -m[:, None] * gn, 0.0)
    sq, st = np.exp(lsq), np.exp(lst)
    a = np.clip((lthr - mq) / sq, -38.0, 38.0)
    c = mq - ref
    pa = np.exp(-0.5 * a * a - LOG_SQRT_2PI)
    D = pa * (ndtr(np.clip((hi - mt + walk * (c + sq * a)) / st, -38.0, 38.0))
              - ndtr(np.clip((lo - mt + walk * (c + sq * a)) / st, -38.0, 38.0))) / sq
    g[:, 5] = np.where(np.isfinite(D), D, 0.0)
    return m, g


def _seen_information(pred, sel):
    """The seen part of the censored crossing information, A = int_seen f s s^T [n, 6, 6] in ``INFO_PARAMETERS``
    (mu_logq, mu_t, log_sigma_q, log_sigma_t, walk, log_threshold), with P(miss) m and g = d m / d eta
    (``_miss_gradient``): the censored information is A + g g^T / m. The threshold keeps the detection-only convention
    of ``censored_information`` (its seen part is D^2 / p_seen, D = g[5])."""
    from hepsimlib.likelihood.censored import censored_information
    Ic, p_seen = censored_information(pred, sel, return_p_seen=True)
    m, g = _miss_gradient(pred, sel)
    tiny = np.finfo(np.float64).tiny
    s = np.where((m > tiny)[:, None], g / np.maximum(m, tiny)[:, None], 0.0)          # d log m
    # A = I_c - g g^T / m: the miss part removed as censored_information added it (threshold terms in closed form)
    A = Ic.copy()
    A[:, :5, :5] -= m[:, None, None] * s[:, :5, None] * s[:, None, :5]
    ok = (m > tiny) & (p_seen > tiny)
    A[:, :5, 5] = np.where(ok[:, None], g[:, 5:6] * s[:, :5] * m[:, None] / np.maximum(p_seen, tiny)[:, None], 0.0)
    A[:, 5, :5] = A[:, :5, 5]
    A[:, 5, 5] = np.where(ok, g[:, 5] ** 2 / np.maximum(p_seen, tiny), 0.0)
    return A, m, g


def _pair_hurdle_information(A, m, g, P, one_minus_P):
    """Expected information of a (line, bar) pair of smeared rows, ``[n, 6 K + 1, 6 K + 1]`` in the K SiPM rows'
    censored predictors eta_k (6 each, ``INFO_PARAMETERS``) and the pair's log P.

    The line crosses the bar with probability P (``one_minus_P`` given separately, accurate near P = 1), an outcome
    shared by the pair's rows; given a crossing, row k is an independent censored crossing (``_seen_information``:
    A [n, K, 6, 6], P(miss) m [n, K], g = d m / d eta [n, K, 6]; an absent row has m = 1, g = 0, A = 0). The pair is
    silent with probability L0 = 1 - P + P M (M = prod_k m_k), so the crossing is not observed then. With M_-k and
    M_-kj the products without row k (and j):

        I[eta_k, eta_k] = P A_k + P (1 - M_-k) g_k g_k^T / m_k + P^2 M_-k^2 g_k g_k^T / L0
        I[eta_k, eta_j] = -P (1 - P) M_-kj g_k g_j^T / L0                                   (k != j)
        I[eta_k, log P] = -P M_-k g_k / L0,      I[log P, log P] = P (1 - M) / L0

    (the information with the crossing observed, P blockdiag(A_k + g_k g_k^T / m_k) + P / (1 - P) on log P, less what
    merging "no crossing" with "crossing, all missed" loses). For one row it is the single-row hurdle (the row's miss
    merged with no crossing: P A + P^2 g g^T / L0, not P times the censored information), and with P = 1 the rows
    are the independent censored rows."""
    n, K = m.shape
    tiny = np.finfo(np.float64).tiny
    eye = np.eye(K, dtype=bool)
    M = m.prod(1)
    Mk = np.where(eye[None], 1.0, m[:, None, :]).prod(2)                                         # [n, K]
    Mkj = np.where((eye[:, None, :] | eye[None, :, :])[None], 1.0, m[:, None, None, :]).prod(3)   # [n, K, K]
    P = np.asarray(P, float)
    q = np.asarray(one_minus_P, float)
    L0 = q + P * M
    iL0 = np.where(L0 > tiny, 1.0 / np.maximum(L0, tiny), 0.0)
    gg = g[:, :, None, :, None] * g[:, None, :, None, :]                                         # [n, K, K, 6, 6]
    blk = -(P * q * iL0)[:, None, None, None, None] * Mkj[..., None, None] * gg
    gm = np.where((m > tiny)[..., None, None], gg[:, np.arange(K), np.arange(K)]
                  / np.maximum(m, tiny)[..., None, None], 0.0)                                   # g g^T / m [n, K, 6, 6]
    diag = (P[:, None, None, None] * A + (P[:, None] * (1 - Mk))[..., None, None] * gm
            + (P ** 2 * iL0)[:, None, None, None] * (Mk ** 2)[..., None, None] * gg[:, np.arange(K), np.arange(K)])
    blk[:, np.arange(K), np.arange(K)] = diag
    out = np.zeros((n, 6 * K + 1, 6 * K + 1))
    out[:, :6 * K, :6 * K] = blk.transpose(0, 1, 3, 2, 4).reshape(n, 6 * K, 6 * K)
    out[:, :6 * K, 6 * K] = (-(P * iL0)[:, None, None] * Mk[..., None] * g).reshape(n, 6 * K)
    out[:, 6 * K, :6 * K] = out[:, :6 * K, 6 * K]
    out[:, 6 * K, 6 * K] = P * (1 - M) * iL0
    return 0.5 * (out + np.swapaxes(out, 1, 2))


def pair_blocks(pair, sipm, ch, logP, miss, DlogP, pred, sel, Jg, Jb, w):
    """Information of smeared rows grouped by (line, bar) pair (``_pair_hurdle_information``).

    Per row: ``pair`` (its pair), ``sipm`` (its slot 0-3), ``ch`` (channel), the pair's ``logP``, ``miss`` (1 - P) and
    ``DlogP`` [n, G] (geometry: the first G global columns), the censored ``pred`` / ``sel``, the predictors' Jacobian
    ``Jg`` [n, 6, P] on the globals and ``Jb`` [n, 6, 3] on the row's channel block (e, o, B_bd), and the weight ``w``
    (one per pair). A pair's predictors are its SiPM rows' six (an absent slot is never seen) and its log P, which
    depends on the geometry only. Returns ``H_gg`` [P, P], ``channels`` [c], ``H_gb`` [c, P, 3], ``H_bb`` [c, 3, 3], and
    the couplings of the channels of a pair, ``cc_channels`` [k, 2] (c1 < c2) and ``H_cc`` [k, 2, 2] ((e, o) of c1 x
    (e, o) of c2). Cross-channel B_bd couplings (cosmic bias offsets) are refused."""
    k6, K = 6, 4
    nP = Jg.shape[2]
    G = DlogP.shape[1]
    up, pid = np.unique(pair, return_inverse=True)
    n = len(up)
    slot = np.asarray(sipm, np.int64)
    if len(np.unique(pid * K + slot)) != len(pid):
        raise ValueError("two rows in one slot of a pair")
    A, mk, gk = _seen_information(pred, sel)
    A4 = np.zeros((n, K, k6, k6))
    m4 = np.ones((n, K))
    g4 = np.zeros((n, K, k6))
    A4[pid, slot], m4[pid, slot], g4[pid, slot] = A, mk, gk
    first = np.zeros(n, np.int64)
    first[pid] = np.arange(len(pid))
    wp = np.zeros(n)
    wp[pid] = w
    I = _pair_hurdle_information(A4, m4, g4, np.exp(logP[first]), miss[first]) * wp[:, None, None]
    D = K * k6 + 1
    J4 = np.zeros((n, K, k6, nP))
    J4[pid, slot] = Jg
    Jl = np.zeros((n, 1, nP))
    Jl[:, 0, :G] = DlogP[first]
    Jp = np.concatenate([J4.reshape(n, K * k6, nP), Jl], 1)
    del J4
    Jb4 = np.zeros((n, K, k6, 3))
    Jb4[pid, slot] = Jb
    ch4 = np.full((n, K), -1, np.int64)
    ch4[pid, slot] = ch
    Hgg = Jp.reshape(n * D, nP).T @ np.einsum("nkl,nlp->nkp", I, Jp).reshape(n * D, nP)
    IJb = np.einsum("nlkd,nkdb->nklb", I[:, :, :K * k6].reshape(n, D, K, k6), Jb4)         # I J_b of slot k [n,K,D,3]
    gb = np.einsum("nlp,nklb->nkpb", Jp, IJb)                                             # [n, K, P, 3]
    bb = np.einsum("nkda,njkdb->nkjab", Jb4, IJb[:, :, :K * k6].reshape(n, K, K, k6, 3))  # [n, k, j, 3, 3]
    nn, kk = np.nonzero(ch4 >= 0)
    uc, inv = np.unique(ch4[nn, kk], return_inverse=True)
    GB = np.zeros((len(uc), nP, 3))
    BB = np.zeros((len(uc), 3, 3))
    np.add.at(GB, inv, gb[nn, kk])
    np.add.at(BB, inv, bb[nn, kk, kk])
    cc_a, cc_b, cc_B = [], [], []
    for k in range(K):
        for j in range(k + 1, K):
            mm = (ch4[:, k] >= 0) & (ch4[:, j] >= 0)
            if not mm.any():
                continue
            B = bb[mm, k, j]
            if np.any(B[:, 2, :] != 0) or np.any(B[:, :, 2] != 0):
                raise RuntimeError("cross-channel B_bd couplings: not supported (no cosmic bias offsets)")
            a, b = ch4[mm, k], ch4[mm, j]
            sw = a > b
            cc_a.append(np.where(sw, b, a))
            cc_b.append(np.where(sw, a, b))
            cc_B.append(np.where(sw[:, None, None], np.swapaxes(B[:, :2, :2], 1, 2), B[:, :2, :2]))
    if cc_a:
        key = np.c_[np.concatenate(cc_a), np.concatenate(cc_b)]
        ukey, kinv = np.unique(key, axis=0, return_inverse=True)
        HC = np.zeros((len(ukey), 2, 2))
        np.add.at(HC, kinv.ravel(), np.concatenate(cc_B))
    else:
        ukey, HC = np.zeros((0, 2), np.int64), np.zeros((0, 2, 2))
    return dict(H_gg=Hgg, channels=uc, H_gb=GB, H_bb=BB, cc_channels=ukey, H_cc=HC)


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
                   log=print):
    """Cosmic information of a set of lines: dict with the dense global block ``H_gg``, the channel-block couplings
    ``H_gb`` [n_ch, P, 3] and ``H_bb`` [n_ch, 3, 3] for the channel's (e, o, B_bd) (B_bd couples only with cosmic bias
    offsets, through the overvoltage terms), the channel list, the cross-channel ``H_cc`` (smearing), the
    number of rows and crossings.

    ``smear`` (``k2_smear.Smear``): average each row's expected response over the tracker line's position resolution
    at the CRV, moving the whole line and re-intersecting it with the bars in reach (module ``k2_smear``); the rows are
    then (line, bar, SiPM) for every bar in reach and ``n_crossings`` counts (line, bar) pairs. The rows of a pair
    share one crossing outcome and are censored rows given a crossing (``_pair_hurdle_information``); the channels of
    a pair then couple, ``cc_channels`` [n, 2] (c1 < c2) and ``H_cc`` [n, 2, 2] ((e, o) of c1 x (e, o) of c2; empty
    without smearing). Smearing does not take cosmic bias offsets (their B_bd would couple across channels).
    ``pad``: pad every
    chunk of a sector to one shape (``ChordForward``), one compile per sector; off, each new chunk shape compiles."""
    import jax
    import jax.numpy as jnp
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection, censored_information
    from ..response.photons import particle_props, table_propagation
    if smear is not None and nom.cosmic_bias_offsets:
        raise NotImplementedError("track-position smearing with cosmic bias offsets: the pair-level rows would couple "
                                  "the channels' B_bd, which the per-channel scan block does not hold")
    p, d, t0 = lines_to_mu2e(lines, detector_z0_mm)
    il, bar = crossings(p, d, geom, nom.margin_mm, sector_filter)
    names = list(geom.sector_names)
    secname = np.array(names)[geom.sector[bar]]
    sec_idx = np.array([TOP_SECTORS.index(s) for s in secname])
    body = body_of_bar(geom)[bar]
    feb_all = feb_of_channel(geom)
    top = np.isin(geom.sector, [names.index(s_) for s_ in TOP_SECTORS if s_ in names])
    febs = np.unique(feb_all[(4 * np.flatnonzero(top)[:, None] + np.arange(4)).ravel()])  # same for every shard
    gnames = global_names(febs)
    P = len(gnames)
    gi = {n: i for i, n in enumerate(gnames)}
    centres = sector_centres(geom)
    centre_s = np.stack([centres.get(s, np.zeros(3)) for s in TOP_SECTORS])
    theta0 = np.zeros(N_GEO) if alignment_theta is None else np.asarray(alignment_theta, float)
    mass = float(particle_props(np.array([MUON_PDG]))[0][0])
    beta = nom.p_mu / np.hypot(nom.p_mu, mass)
    from ..design.optics import dedx_polystyrene
    dedx = float(dedx_polystyrene(nom.p_mu))
    fwd = ChordForward(geom, cfg, scfg, tables, pmap, dtype=dtype, pad=pad)
    fwd.cfg_p_mu = nom.p_mu
    l2w_all = geom.local_to_world

    chord = jax.jit(lambda th, *a: chord_inputs(th, *a))
    chord_jac = jax.jit(jax.jacfwd(lambda th, *a: chord_inputs(th, *a)))

    nch = 4 * geom.nbars
    Hgg = np.zeros((P, P))
    Hgb = {}
    Hbb = {}
    Hcc = {}                      # (c1 < c2) -> (e, o)_c1 x (e, o)_c2 couplings of smeared pairs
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

    def add_pairs(ch, hr, pred, selc, Jg, Jb, w):
        """Accumulate smeared rows by (line, bar) pair (``pair_blocks``)."""
        nonlocal Hgg
        blk = pair_blocks(hr["pair"], hr["sipm"], ch, hr["logP"], hr["miss"], hr["DlogP"][:, :N_GEO], pred, selc, Jg,
                          Jb, w)
        Hgg += blk["H_gg"]
        for c, gb, bb in zip(blk["channels"], blk["H_gb"], blk["H_bb"]):
            if c not in Hgb:
                Hgb[c] = np.zeros((P, 3))
                Hbb[c] = np.zeros((3, 3))
            Hgb[c] += gb
            Hbb[c] += bb
        for (a, b), B in zip(blk["cc_channels"], blk["H_cc"]):
            key = (int(a), int(b))
            Hcc[key] = Hcc.get(key, 0.0) + B

    def accumulate(s, ch, q, tm, Dq, Dt, Dv, Dvt, vpos, vt, refl, w, hurdle=None):
        """Fisher rows of one block: (q, t) per row and their derivatives Dq, Dt [n, N_GEO + 2] (geometry, then log
        attenuation and log speed of the row's module); vpos / vt and Dv / Dvt the track-position variances (smear),
        zero for exact chords. ``hurdle`` (smeared rows): the rows of ``k2_smear.evaluate``; the rows of a (line, bar)
        pair share its crossing outcome (``add_pairs``) and q, tm and the variances give each row's censored log-normal
        given a crossing."""
        nonlocal n_rows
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
            mu_q, lsq, d_m, d_ls0, d_ex, v = _row_predictors(m, nom, vpos)
            mu_t = tm
            st2 = nom.sigma_time_ns ** 2
            lst = np.log(nom.sigma_time_ns) + 0.5 * np.log1p(vt / st2)
            pred = CrossingPrediction(mu_q, mu_t, lsq, lst, np.full(len(m), nom.walk_ns_per_log_pe), nom.log_pe_ref)
            tn = tm
            selc = Selection(np.full(len(m), thr), tn - nom.window_ns, tn + nom.window_ns)
            npred = ROW_PREDICTORS
            # predictors' Jacobian: columns
            Jg = np.zeros((len(m), npred, P))
            Jg[:, 0, :G] = d_m[0][:, None] * Dq[:, :G] - 0.5 * Dv[:, :G]
            Jg[:, 2, :G] = d_m[1][:, None] * Dq[:, :G] + (0.5 / v)[:, None] * Dv[:, :G]
            Jg[:, 1, :G] = Dt[:, :G]
            Jg[:, 3, :G] = (0.5 / (st2 + vt))[:, None] * Dvt[:, :G]
            for mi in np.unique(module_of):
                if mi < 0:
                    continue
                msk = module_of == mi
                for cc, j in ((gi[f"{TOP_MODULES[mi]}.log_atten"], G), (gi[f"{TOP_MODULES[mi]}.log_speed"], G + 1)):
                    Jg[msk, 0, cc] = d_m[0][msk] * Dq[msk, j] - 0.5 * Dv[msk, j]
                    Jg[msk, 2, cc] = d_m[1][msk] * Dq[msk, j] + (0.5 / v[msk]) * Dv[msk, j]
                    Jg[msk, 1, cc] = Dt[msk, j]
                    Jg[msk, 3, cc] = (0.5 / (st2 + vt[msk])) * Dvt[msk, j]
                if s == "T1":
                    cr = gi[f"{TOP_MODULES[mi]}.log_reflector"]
                    Jg[msk, 0, cr] = d_m[0][msk] * refl[msk]
                    Jg[msk, 2, cr] = d_m[1][msk] * refl[msk]
            Jg[:, 0, gi["log_sigma_log_pe"]] = d_ls0[0]
            Jg[:, 2, gi["log_sigma_log_pe"]] = d_ls0[1]
            Jg[:, 0, gi["excess_noise"]] = d_ex[0]
            Jg[:, 2, gi["excess_noise"]] = d_ex[1]
            Jg[:, 3, gi["log_sigma_time"]] = 1.0 / (1.0 + vt / st2)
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
            if hurdle is None:
                add(ch, np.arange(P), Jg, None, Jb, censored_information(pred, selc), wrow)
            else:
                add_pairs(ch, hurdle, pred, selc, Jg, Jb, wrow)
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

    if smear is not None:
        from . import k2_smear as SM
        pl_all = SM.plan(p, d, geom, smear, [s_ for s_ in sector_filter if s_ in names])
        chord_fn, forward_fn = smear_functions(p, d, t0, geom, centre_s, beta, fwd, nom.p_mu, dedx, chunk_steps)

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
                r = SM.evaluate(pl, g0, g1, theta0, chord_fn, forward_fn, smear, N_LOCAL)
                n_smear["nodes"] += r["n_nodes"]
                n_smear["pairs"] += r["n_pairs"]
                ch = 4 * r["bar"] + r["sipm"]
                accumulate(s, ch, r["q"], r["t"], r["Dq"], r["Dt"], r["Dv"], r["Dvt"], r["v"], r["vt"],
                           t1_reflected(s, ch, r["xl"]), np.ones(len(ch)), hurdle=r)
                log(f"# {s}: smear chunk {ic + 1}/{len(ranges)} ({g1 - g0} line-layers, {r['n_nodes']} chords; "
                    f"{stamp()})")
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
            Dq = np.concatenate([dq_geo, jac[:, 0, N_LOCAL:N_LOCAL + 2]], 1)
            Dt = np.concatenate([dt_geo, jac[:, 1, N_LOCAL:N_LOCAL + 2]], 1)
            refl = np.zeros(len(ch))
            if s == "T1":
                bb = ch // 4
                la = l2w_all[bb, 2]
                mid_world = 0.5 * (Pin + Pout)[slot_step]
                refl = t1_reflected(s, ch, mid_world[np.arange(len(ch)), la] - geom.center[bb, la])
            Z = np.zeros_like(Dq)
            zr = np.zeros(len(ch))
            accumulate(s, ch, q, tm, Dq, Dt, Z, Z, zr, zr, refl, w)
            log(f"# {s}: chunk {i0 // chunk_steps + 1}/{len(starts)} ({nreal} crossings; {stamp()})")
    chans = np.array(sorted(Hgb), np.int64)
    cc_keys = sorted(Hcc)
    cc = dict(cc_channels=np.array(cc_keys, np.int64).reshape(-1, 2),
              H_cc=np.stack([Hcc[k] for k in cc_keys]) if cc_keys else np.zeros((0, 2, 2)))
    if smear is not None:
        per = {s_: int(len(pl_all[s_]["pair_bar"])) if s_ in pl_all else 0 for s_ in TOP_SECTORS}
        extra = dict(smear=dict(asdict(smear), row_model=SMEAR_ROW_MODEL), n_chords=int(n_smear["nodes"]))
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
    # cross-channel (e, o) couplings of smeared pairs (the SiPMs of a bar share its crossing)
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
    gi = {n: i for i, n in enumerate(names)}
    k = 5
    Hb_gb = np.zeros((nC, D, k))
    Hb_bb = np.zeros((nC, k, k))
    for ci, c in enumerate(chans):
        Hb_bb[ci] = Iscan[:5, :5]
        Hb_bb[ci, 0, 0] += Hbb[ci, 2, 2]
        f = int(feb_all[c])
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
    a.add_argument("--no-pad", action="store_true", help="compile each chunk shape (default: one shape per sector)")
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
                          along_step=args.smear_along_step)
        pt = cosmic_partial(lines, geom, chain.response, chain.sipm, tables, pmap, nom,
                            detector_z0_mm=args.detector_z0_mm, dtype=args.dtype, chunk_steps=args.chunk_steps,
                            smear=smear, pad=not args.no_pad)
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
    parts = []
    for f in args.partials:
        with np.load(f, allow_pickle=False) as z:
            parts.append(dict(names=[str(x) for x in z["names"]], febs=z["febs"].tolist(), H_gg=z["H_gg"],
                              channels=z["channels"], H_gb=z["H_gb"], H_bb=z["H_bb"], n_rows=int(z["n_rows"]),
                              n_crossings=int(z["n_crossings"]), n_lines=int(z["n_lines"]),
                              crossings_per_sector=json.loads(str(z["crossings_per_sector"])),
                              feb_of_channel=z["feb_of_channel"], sector_of_channel=z["sector_of_channel"],
                              smear=json.loads(str(z["smear"])) if "smear" in z.files else None,
                              n_chords=int(z["n_chords"]) if "n_chords" in z.files else int(z["n_crossings"]),
                              cc_channels=z["cc_channels"] if "cc_channels" in z.files else np.zeros((0, 2), np.int64),
                              H_cc=z["H_cc"] if "H_cc" in z.files else np.zeros((0, 2, 2))))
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
