"""K2 fit of the CRV response and the alignment geometry to cosmic data (stage K2 of the calibration-from-data plan).

The forecast (``k2_forecast``) asks which constants a cosmic sample constrains; this module fits them. It takes the
observation rows of ``crv_observations.sipm_rows`` (one per line, crossed bar and SiPM: seen with charge and time, or
silent) for the straight lines that produced them, and fits the geometry and the response jointly (the K6 verdict).

**Rows and parameters.** As in the forecast: per row the expected log PE ``q`` and mean time ``t`` of the exact chord
of the line through the bar, from the expected forward (``k2_forecast.ChordForward``) on the traced chord
(``k2_forecast.chord_inputs``). The row model is the forecast's::

    m     = q + e[c]                      e[c]: per-channel log efficiency x gain (sector yield = mean e[c])
    mu_q  = m - v / 2,   v = sigma_0^2 + excess exp(-m),   log sigma_q = log(v) / 2
    mu_t  = t + o[c]                      o[c]: per-channel time offset (the tracker-CRV time zero is their mean)
    log threshold = log(threshold_pe) + tau[sector]

Globals: the geometry (``k2_forecast.geometry_names``: per-sector pose, slope scales, module translations), per-module
log attenuation and log speed ratios (relative to the configuration), the T1 log reflectivity (relative to
``Nominal.t1_reflectivity``), log sigma_0, the excess noise, log sigma_t, the walk and tau per sector. Rows are at the
operating bias, where the SiPM law of the bias scans does not enter (the forecast's scan block decouples there); the
bias-scan law stays fixed at its own fit (crv-calib-records).

**Detection (user decision 2026-12-25, D1 option A).** The censored log-normal row likelihood
(``hepsimlib.likelihood.censored``) with an effective threshold tau per sector. A hard cut is not regular in its own
position: a selected pulse just above it pins it. The fit uses the normalised likelihood whose threshold score is the
forecast's (the detection outcome, ``censored_information``)::

    silent:  -log P(miss; thr0 + tau)
    seen:    -log f(log q, t) - log P(seen; thr0 + tau) + log P(seen; thr0)

``f`` is the joint density of the censored model and ``thr0`` the selection threshold of the rows. The selected
pulses keep the shape of the hard selection, and tau sets the detection probability: the outcomes sum to one, and at
tau = 0 this is the plain censored likelihood. K3's Poisson turn-on is fitted afterwards at the fitted forward
(``k3_detection``), as an independent check.

**Fit.** Fisher scoring on the full parameter vector, re-linearised. The rows' predictors are exact functions of
e, o, the widths, walk, tau and the T1 reflector. The T1 reflector is exact in the two-exponential model,
q(R) = q(R0) + log(1 - f + f R / R0), with ``f`` the reflected fraction. The geometry, attenuation and speed enter
through the forward's derivatives at a reference point. Each outer pass re-evaluates the forward at the current
values, with the geometry through ``alignment_theta`` and attenuation and speed through the forward's base ratios. It
stops when no linearised parameter moves by more than ``tol_sigma`` of its error.

**Gauges and the degenerate T1 combination.** Steps never move:
- parameters without information (modules without rows);
- per sector and axis, the sum of the module translations (modules are relative to their sector, as in the forecast);
- the degenerate directions of the T1 light block: attenuation, reflector, yield (mean e of the T1 channels) and
  threshold.

The forecast found one unconstrained combination of those four (K6 verdict). The fit takes the information of the
block with every other parameter profiled. In its unit-diagonal metric it holds the ``t1_null`` weakest eigen-directions
at their starting values, and moves only the combinations the data constrain; none of the four parameters is fixed
by itself (user decision 2026-12-25: "Do NOT fix the reflector at R0"). The covariance is the inverse information on
the subspace that steps may move. The report gives the held directions, the block's eigenvalues and the constrained
combinations with their errors.

**Priors.** The stage-0 alignment (``k2_forecast.alignment_block``: the tmplfit-joint covariance of the poses and slope
scales) as a Gaussian prior on the geometry.

**Closure (K7).** ``closure`` samples pseudo-data from this model at known parameters, with the forward at the truth's
geometry and response. It then fits from the nominal start and reports the pulls. No number from data is quoted
before the closure passes.

**Time reference.** The rows carry the channel time offsets of their conditions CSV (``crv_observations``): CRVTime 332
is the reference for the CRT runs, and the fit with the 304 conditions gives the 332 - 304 systematic as the difference
of the fitted values (K1 settlement).

**Track position.** This module fits exact chords (the tracker line as known). The per-line offset marginal (user
decision 2026-12-25, D2 option i) is ``k2_marginal``. It uses the same rows, forward, outer loop and held directions,
and is selected in the CLI with ``--position-sigma-mm``. It holds the geometry at the start (``theta0``, the
alignment's) and fits the response only (user decision 2026-12-28, option C; ``held_fixed`` and ``marginal`` in the
report). The exact-chord fit and closure take the same hold (``hold_geometry``, CLI ``--hold-geometry``): without it, or
a geometry prior, a sample that does not constrain the module translations (100 KPP lines: sigma ~1e8 mm) leaves the
scoring step undetermined.

Outputs contain detector data: keep them private (no raw KPP numbers in public repos).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from typing import NamedTuple

import numpy as np

from . import k2_forecast as K

SCHEMA = "mu2e-crv-k2-fit-v1"
G = K.N_GEO
T1_MODULES = ("T10", "T11")
# local columns of a row: its module's geometry (its sector's pose, the slope scales, its own translations: GEO_COLS),
# then the row's module and sector terms, the shared response, the channel's e and o
GEO_ROW = [f"sector.{p}" for p in K.POSE] + ["e_x", "e_z"] + [f"module.{d}" for d in K.MODULE_DOF]
NGR = len(GEO_ROW)
LOC = GEO_ROW + ["log_atten", "log_speed", "log_reflector", "log_sigma_log_pe", "excess_noise",
                            "log_sigma_time", "walk", "log_threshold", "e", "o"]
NL = len(LOC)
NG_LOC = NL - 2                       # local columns that map to globals
INFO_CHUNK = 1 << 15


def global_names():
    names = K.geometry_names()
    names += [f"{m}.log_atten" for m in K.TOP_MODULES] + [f"{m}.log_speed" for m in K.TOP_MODULES]
    names += [f"{m}.log_reflector" for m in T1_MODULES]
    names += ["log_sigma_log_pe", "excess_noise", "log_sigma_time", "walk"]
    names += [f"{s}.log_threshold" for s in K.TOP_SECTORS]
    return names


GLOBALS = global_names()
GI = {n: i for i, n in enumerate(GLOBALS)}
P = len(GLOBALS)
I_ATTEN = np.array([GI[f"{m}.log_atten"] for m in K.TOP_MODULES])
I_SPEED = np.array([GI[f"{m}.log_speed"] for m in K.TOP_MODULES])
I_THRESHOLD = np.array([GI[f"{s}.log_threshold"] for s in K.TOP_SECTORS])
I_REFLECTOR = np.array([GI[f"{m}.log_reflector"] for m in T1_MODULES])
T1_MODULE_IDX = np.array([K.TOP_MODULES.index(m) for m in T1_MODULES])
LINEAR = np.r_[np.arange(G), I_ATTEN, I_SPEED]          # globals that enter through the forward's derivatives


def geometry_columns():
    """[8, NGR] global geometry index of each row geometry column (GEO_ROW) for a row of each top module."""
    out = np.zeros((len(K.TOP_MODULES), NGR), np.int64)
    for k, m in enumerate(K.TOP_MODULES):
        out[k] = ([GI[f"{m[:2]}.{p}"] for p in K.POSE] + [GI["e_x"], GI["e_z"]]
                  + [GI[f"{m}.{d}"] for d in K.MODULE_DOF])
    return out


GEO_COLS = geometry_columns()


def to_local(D, module, tol=1e-9):
    """Derivatives [n, G + k] in the global geometry (and k further columns) -> [n, NGR + k] in the row module's
    geometry columns (GEO_COLS). Raises if a geometry column outside the module's is non-zero."""
    D = np.asarray(D)
    mod = np.asarray(module, np.int64)
    if D.ndim != 2 or D.shape[1] < G or len(mod) != len(D):
        raise ValueError("to_local takes [n, N_GEO + k] derivatives and one module per row")
    if np.any(mod < 0):
        raise ValueError("a row of a bar outside the top modules")
    geo = D[:, :G]
    cols = GEO_COLS[mod]
    loc = np.take_along_axis(geo, cols, 1)
    off = geo.copy()
    np.put_along_axis(off, cols, 0.0, 1)
    if len(D) and np.abs(off).max() > tol * max(1.0, float(np.abs(geo).max())):
        raise ValueError("a row depends on the geometry of another module or sector")
    return np.concatenate([loc, D[:, G:]], 1)


def as_local(D, module, extra=2):
    """``D`` in the row geometry columns: unchanged if it already is ([n, NGR + extra]), else :func:`to_local`."""
    D = np.asarray(D)
    return D if D.shape[1] == NGR + extra else to_local(D, module)


def row_geometry(dtheta, module):
    """Geometry moves [G] -> per row its module's columns [n, NGR]."""
    return np.asarray(dtheta, np.float64)[GEO_COLS[np.asarray(module, np.int64)]]


R_MIN_MM = 0.5                        # smallest half-extent of a chord across its bar (the edge floor of k2_smear)
F_MIN = 1e-4                          # clip fraction of a chord outside its bar: log PE 9.2 below the lit chord
Q_UNLIT = float(np.log(1e-3))         # log PE of a chord with no light (the forward gives log 0: about -708 in
                                      # float64, -87 in float32); not k2_smear.Q_FLOOR


def floor_unlit(out):
    """Treat forward jobs without light as unlit, as ``clip_fraction`` treats a chord outside its bar: log PE floored at
    ``Q_UNLIT`` (an expected 0.001 PE, far below any threshold) with zero derivatives. Without it the row model's
    excess-noise term exp(-m) overflows (real lines graze bar corners in the marginal's offset nodes; the closure
    fixtures never did). The exact-length terms (``kq``, ``bq``, ``bt``, when present) are zeroed too, so a floored row
    stays at the floor. ``out``: the dict of :meth:`Forward.jobs`, changed in place and returned."""
    low = out["q"] < Q_UNLIT
    if low.any():
        out["q"][low] = Q_UNLIT
        for k in ("Dq", "dqb", "kq", "bq", "bt"):
            if k in out:
                out[k][low] = 0
    return out


def clip_fraction(w, r, hw):
    """Share of a chord inside its bar across the width, and its derivative in the chord centre ``w`` (bar frame):
    the chord spans [w - r, w + r] across the bar (half width ``hw``), with r floored at ``R_MIN_MM``. Outside the bar
    the share is ``F_MIN`` with derivative 0."""
    re = np.maximum(r, R_MIN_MM)
    ov = np.minimum(w + re, hw) - np.maximum(w - re, -hw)
    f = np.minimum(ov / (2 * re), 1.0)
    d = ((w + re < hw).astype(float) - (w - re > -hw).astype(float)) / (2 * re)
    inside = f > F_MIN
    return np.where(inside, f, F_MIN), np.where(inside, d, 0.0)


def chord_span(w, r, hw, sd):
    """Chord-parameter range [s_lo, s_hi] of the part of the chord inside its bar across the width: the chord is
    w + sd x r x s (s in [-1, 1]; sd the sign of exit - entry across the bar, r floored at ``R_MIN_MM`` as in
    :func:`clip_fraction`), so (s_hi - s_lo) / 2 is the clip fraction. Returns s_lo, s_hi and their derivatives in
    ``w`` (0 where the chord end is inside the bar)."""
    re = np.maximum(r, R_MIN_MM)
    a, b = (-hw - w) / (sd * re), (hw - w) / (sd * re)
    lo_raw, hi_raw = np.minimum(a, b), np.maximum(a, b)
    s_lo, s_hi = np.maximum(-1.0, lo_raw), np.minimum(1.0, hi_raw)
    g = -sd / re
    return s_lo, s_hi, np.where(lo_raw > -1.0, g, 0.0), np.where(hi_raw < 1.0, g, 0.0)


def clipped_end_terms(Ju, scale, span, jl, hv, ht):
    """The exact-length row's derivatives (``Forward.jobs``): ``Ju`` [n, 9, ng] the unclipped chord's local
    coordinates (entry xyz, exit xyz, entry and exit time, length) in the geometry; ``scale`` clipped / unclipped
    length; ``span`` (s_lo, s_hi) of the clipped ends at the reference; ``jl`` [n, 2, 9] d (q, t) / d local
    coordinates of the clipped chord; ``hv`` [n, 3], ``ht`` [n] the unclipped chord's half vector and half time.
    Returns the jacobian of the clipped chord's coordinates at fixed s (the length scaled) and ``bq``, ``bt`` [n, 2]:
    d (q, t) / d s_lo and d s_hi."""
    s_lo, s_hi = span
    Jb = Ju.copy()
    for j0, s_ in ((0, s_lo), (3, s_hi)):
        a, b = (0.5 * (1 - s_))[:, None, None], (0.5 * (1 + s_))[:, None, None]
        Jb[:, j0:j0 + 3] = a * Ju[:, 0:3] + b * Ju[:, 3:6]
    for j, s_ in ((6, s_lo), (7, s_hi)):
        Jb[:, j] = (0.5 * (1 - s_))[:, None] * Ju[:, 6] + (0.5 * (1 + s_))[:, None] * Ju[:, 7]
    Jb[:, 8] = Ju[:, 8] * scale[:, None]
    ends = [np.einsum("nk,nk->n", jl[:, i, j0:j0 + 3], hv) + jl[:, i, 6 + e] * ht
            for i in (0, 1) for e, j0 in ((0, 0), (1, 3))]
    return Jb, np.stack(ends[:2], 1), np.stack(ends[2:], 1)


def module_map():
    """[8, NG_LOC] global index of each local column for a row of each top module (-1: no such parameter)."""
    out = np.full((len(K.TOP_MODULES), NG_LOC), -1, np.int64)
    for k, m in enumerate(K.TOP_MODULES):
        out[k, :NGR] = GEO_COLS[k]
        out[k, NGR] = GI[f"{m}.log_atten"]
        out[k, NGR + 1] = GI[f"{m}.log_speed"]
        out[k, NGR + 2] = GI.get(f"{m}.log_reflector", -1)
        for j, n in enumerate(("log_sigma_log_pe", "excess_noise", "log_sigma_time", "walk")):
            out[k, NGR + 3 + j] = GI[n]
        out[k, NGR + 7] = GI[f"{m[:2]}.log_threshold"]
    return out


MODULE_MAP = module_map()


@dataclass
class Reference:
    """Linearisation point: geometry ``theta`` [N_GEO] and per-module log attenuation / speed ratios [8]."""
    theta: np.ndarray = field(default_factory=lambda: np.zeros(G))
    log_atten: np.ndarray = field(default_factory=lambda: np.zeros(len(K.TOP_MODULES)))
    log_speed: np.ndarray = field(default_factory=lambda: np.zeros(len(K.TOP_MODULES)))

    @classmethod
    def of(cls, x):
        g = np.asarray(x)[:P]
        return cls(g[:G].copy(), g[I_ATTEN].copy(), g[I_SPEED].copy())


# ---------------------------------------------------------------------------------------------------------------------
# Rows of the forward at a reference point

class Linearization(NamedTuple):
    """Per row of the forward (one per line, crossed bar, SiPM): the key ``line * n_channels + channel``, the
    sector (index into TOP_SECTORS) and module (index into TOP_MODULES), the expected log PE ``q`` and mean time ``t``
    at the reference, their derivatives ``Dq``, ``Dt`` [n, NGR + 2] in the row's geometry columns (GEO_COLS) and its log
    attenuation and log speed, and the T1 reflected fraction ``refl`` (0 elsewhere). ``exact``: the forward's
    exact-length slots (``Forward.jobs(exact_length=True)``: w, r, hw, aw, kq, sd, bq, bt), so a chord a geometry
    move clips at a face keeps its exact length (:func:`predictors`); None without them."""
    key: np.ndarray
    line: np.ndarray
    channel: np.ndarray
    sector: np.ndarray
    module: np.ndarray
    q: np.ndarray
    t: np.ndarray
    Dq: np.ndarray
    Dt: np.ndarray
    refl: np.ndarray
    exact: dict = None


def reflected_fraction(geom, cfg, tables, nom, ch, xloc, atten_ratio):
    """T1 reflector: reflected share of the light of a two-exponential model (direct + R0 x reflected) at the
    along-bar position ``xloc`` (bar frame) of each row, with the bar's attenuation length ``att x atten_ratio``.
    d log PE / d log R at R0 = this share, and log PE(R) = log PE(R0) + log(1 - f + f R / R0) exactly."""
    from ..response.photons import table_propagation
    s = "T1"
    if cfg.sectors[s].reflector == 0:                       # no reflector: both ends read, nothing reflected
        return np.zeros(len(ch))
    _, att_mm = table_propagation(tables[cfg.sectors[s].table])
    bb = ch // 4
    la = geom.local_to_world[bb, 2]
    L2 = 2 * geom.halflen[bb, la]
    att = att_mm * atten_ratio[bb]
    sgn = -1.0 if cfg.sectors[s].reflector < 0 else 1.0
    dist = L2 / 2 + sgn * xloc
    direct = np.exp(-dist / att)
    back = nom.t1_reflectivity * np.exp(-(2 * L2 - dist) / att)
    return back / (direct + back)


def clip_chords(loc, half_w, half_l):
    """Chord inputs [n, N_LOCAL] (JAX) clipped to the bar's side and end faces (|width| <= half_w, |length| <=
    half_l in the bar frame): the part of the broad-face-to-broad-face chord inside the bar, with the times
    interpolated and the length scaled. A chord fully inside is unchanged; one fully outside gets length 0."""
    import jax.numpy as jnp
    a, b = loc[:, 0:3], loc[:, 3:6]
    dv = b - a
    big = 1e30

    def interval(a_, d_, h):
        moving = jnp.abs(d_) > 1e-12
        sd = jnp.where(moving, d_, 1.0)
        s1, s2 = (-h - a_) / sd, (h - a_) / sd
        inside = jnp.abs(a_) <= h
        lo = jnp.where(moving, jnp.minimum(s1, s2), jnp.where(inside, -big, big))
        hi = jnp.where(moving, jnp.maximum(s1, s2), jnp.where(inside, big, -big))
        return lo, hi

    lw, hw = interval(a[:, 1], dv[:, 1], half_w)
    ll, hl = interval(a[:, 2], dv[:, 2], half_l)
    s0 = jnp.clip(jnp.maximum(lw, ll), 0.0, 1.0)
    s1 = jnp.clip(jnp.minimum(hw, hl), 0.0, 1.0)
    s1 = jnp.maximum(s1, s0)
    t_in, t_out = loc[:, 6], loc[:, 7]
    return jnp.concatenate([a + s0[:, None] * dv, a + s1[:, None] * dv, (t_in + s0 * (t_out - t_in))[:, None],
                            (t_in + s1 * (t_out - t_in))[:, None], ((s1 - s0) * loc[:, 8])[:, None]], 1)


class Forward:
    """The expected forward at a reference (``ChordForward`` with the reference's attenuation and speed in its base
    ratios) and the per-job chord evaluation: :meth:`jobs` gives (q, t) per (job, SiPM) slot with their derivatives in
    the geometry, the module's log attenuation and log speed, and optionally an along-bar line offset."""

    def __init__(self, geom, cfg, scfg, tables, pmap, nom, ref, *, dtype="float64", pad=True, structure=None):
        from ..design.optics import dedx_polystyrene
        from ..response.photons import particle_props
        if nom.cosmic_bias_offsets:
            raise NotImplementedError("the fit takes rows at the operating bias (no cosmic bias offsets)")
        self.geom, self.cfg, self.tables, self.nom, self.ref = geom, cfg, tables, nom, ref
        mass = float(particle_props(np.array([K.MUON_PDG]))[0][0])
        self.beta = nom.p_mu / np.hypot(nom.p_mu, mass)
        self.dedx = float(dedx_polystyrene(nom.p_mu))
        self.body_bar = K.body_of_bar(geom)
        centres = K.sector_centres(geom)
        self.centre_s = np.stack([centres.get(s, np.zeros(3)) for s in K.TOP_SECTORS])
        # fractional substep membership: the value is continuous in the chord (the substep sum jumped by a substep's light
        # where a fibre hole or face crossed a substep centre, 0.002-0.05 in log PE, while the derivative is the
        # continuous model's), so a re-linearisation and the closures see the model the derivatives describe
        fwd = K.ChordForward(geom, cfg, scfg, tables, pmap, dtype=dtype, pad=pad, boundary="fractional")
        fwd.cfg_p_mu = nom.p_mu
        has = self.body_bar >= 0
        la, ls = np.zeros(geom.nbars), np.zeros(geom.nbars)
        la[has] = np.asarray(ref.log_atten)[self.body_bar[has]]
        ls[has] = np.asarray(ref.log_speed)[self.body_bar[has]]
        self.atten_ratio = np.asarray(fwd.base.atten_ratio, np.float64) * np.exp(la)
        fwd.base = fwd.base._replace(atten_ratio=self.atten_ratio,
                                     speed_ratio=np.asarray(fwd.base.speed_ratio, np.float64) * np.exp(ls))
        self.fwd = fwd
        self._fns = None
        # the row structure (substep counts, table keys) per chunk of chords: a dict shared by the forwards of one fit
        # keeps the first reference's for every later one, so the forward is smooth in the reference (a substep
        # count or table key that changed between references would move a row's q by a step)
        self.structure = structure

    def _functions(self):
        if self._fns is None:
            import jax

            def f(th, db, p, eb, *a):
                loc = K.chord_inputs(th, p + db[:, None] * eb, *a[:-2])
                return clip_chords(loc, a[-2], a[-1])

            def g(th, p, eb, *a):
                z = jax.numpy.zeros(p.shape[0], p.dtype)
                val, dval = jax.jvp(lambda db: f(th, db, p, eb, *a), (z,), (jax.numpy.ones_like(z),))
                jac = jax.jacfwd(lambda t_: f(t_, z, p, eb, *a))(th)
                return val, jac, dval

            def u(th, p, *a):                  # the unclipped chord and its geometry derivatives
                return K.chord_inputs(th, p, *a[:-2]), jax.jacfwd(lambda t_: K.chord_inputs(t_, p, *a[:-2]))(th)

            self._fns = (jax.jit(g), jax.jit(u))
        return self._fns

    def jobs(self, p, d, t0, bar, *, along=None, chunk_steps=1024, group=None, log=None, exact_length=False,
             deriv_dtype=np.float64):
        """Per job (line point ``p`` [n, 3] already offset, direction ``d``, time ``t0``, bar): dict of slot arrays
        ``job``, ``channel``, ``q``, ``t``, ``Dq``, ``Dt`` [n, NGR + 2] (row geometry columns, ``deriv_dtype``),
        ``refl``, ``length`` and, with ``along`` [n] (world axis of an extra line offset per job), its derivatives
        ``dqb``, ``dtb``.

        ``exact_length``: the chord's clipped length is carried exactly (``k2_marginal``). ``Dq`` and ``Dt`` then take
        the unclipped chord's geometry derivatives (its length scaled to the clipped one) in place of the clipped
        chord's, which are singular at the faces. The slots add the unclipped chord's centre ``w`` and half-extent
        ``r`` across the bar, the bar's half width ``hw``, d w / d geometry ``aw`` [n, NGR] and ``kq`` = d q / d log
        length: the row model adds kq x log(clip fraction at the moved centre / at the reference). The clipped ends
        are the points s_lo, s_hi of the unclipped chord (:func:`chord_span`): ``Dq``, ``Dt`` move them at fixed s,
        and ``sd``, ``bq``, ``bt`` [n, 2] (d q, d t / d s_lo, d s_hi) let the row model add the exact change of s at
        the moved centre (the response of the light's position, beside the length)."""
        import jax.numpy as jnp
        geom = self.geom
        l2w = geom.local_to_world
        names = list(geom.sector_names)
        sec_idx = np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[bar]], np.int64)
        eb = np.zeros((len(bar), 3))
        if along is not None:
            eb[np.arange(len(bar)), along] = 1.0
        fn, fu = self._functions()
        keys = ("job", "channel", "q", "t", "Dq", "Dt", "refl", "dqb", "dtb", "length")
        if exact_length:
            keys += ("w", "r", "hw", "aw", "kq", "sd", "bq", "bt")
        out = {k: [] for k in keys}
        th = jnp.asarray(np.asarray(self.ref.theta, np.float64))
        for s in K.TOP_SECTORS:
            sel = np.flatnonzero(sec_idx == K.TOP_SECTORS.index(s))
            for i0 in range(0, len(sel), chunk_steps):
                idx = sel[i0:i0 + chunk_steps]
                nreal = len(idx)
                if nreal < chunk_steps:
                    idx = np.r_[idx, np.resize(sel[:chunk_steps], chunk_steps - nreal)]
                real = np.r_[np.ones(nreal, bool), np.zeros(len(idx) - nreal, bool)]
                b = bar[idx]
                args = (jnp.asarray(d[idx]), jnp.asarray(t0[idx]), jnp.asarray(sec_idx[idx]),
                        jnp.asarray(self.body_bar[b]), jnp.asarray(geom.center[b]), jnp.asarray(l2w[b]),
                        jnp.asarray(geom.halflen[b, l2w[b, 0]]), jnp.asarray(self.centre_s), self.beta,
                        jnp.asarray(geom.halflen[b, l2w[b, 1]]), jnp.asarray(geom.halflen[b, l2w[b, 2]]))
                v, J, dv = fn(th, jnp.asarray(p[idx]), jnp.asarray(eb[idx]), *args)
                loc, Jloc, dloc = (np.asarray(a, np.float64) for a in (v, J, dv))
                inside = loc[:, 8] > 1e-6
                real &= inside
                if not real.any():
                    continue
                # the chunk's chords (line inputs, bars) name its structure, the geometry does not. A structure serves
                # while every chord inside now was inside when it was built: a chord that a move takes out of its bar
                # keeps its slots there (dropped above), so the others keep their substep counts (a new count moves
                # a row's q through the per-substep rounding, by up to 0.08 in log PE)
                skey = (s, b.tobytes(), np.asarray(p[idx]).tobytes(), np.asarray(d[idx]).tobytes())
                hit = None if self.structure is None else self.structure.get(skey)
                if hit is not None and not np.any(inside & ~hit[0]):
                    ca = hit[1]
                    self.fwd.adopt(ca)
                else:
                    steps = K._steps_of_chords(geom, b, np.where(inside[:, None], loc, _dummy_chord(loc)),
                                               self.nom.p_mu, self.dedx)
                    ca = self.fwd.chunk_arrays(steps, np.full(len(b), K.MUON_PDG), np.arange(len(b)))
                    if self.structure is not None:
                        self.structure[skey] = (inside, ca)
                val, jac = self.fwd.evaluate(ca, loc, group=group or s)
                slot_step = np.empty(len(ca["slots"]), np.int64)
                for k in ca["keys"]:
                    slot_step[ca["fixed"][k]["slot"]] = ca["fixed"][k]["step"]
                keep = real[slot_step]
                st = slot_step[keep]
                ch = ca["slots"][:, 1][keep]
                jl = jac[keep]
                mod = self.body_bar[b[st]]
                gq = np.einsum("sk,skg->sg", jl[:, 0, :K.N_LOCAL], Jloc[st])
                gt = np.einsum("sk,skg->sg", jl[:, 1, :K.N_LOCAL], Jloc[st])
                if exact_length:
                    # The clipped chord's geometry derivatives are singular at the faces (its ends slide along the
                    # face as 1 / half-extent). They are replaced by the unclipped chord's (smooth: translations,
                    # slopes, rotations) at the clipped chord's sensitivities, its length scaled to the clipped one;
                    # the clip fraction itself is exact in predictors.
                    lu_, Ju = (np.asarray(a, np.float64) for a in fu(th, jnp.asarray(p[idx]), *args))
                    lu_, Ju = lu_[st], Ju[st]
                    hv, ht_ = 0.5 * (lu_[:, 3:6] - lu_[:, 0:3]), 0.5 * (lu_[:, 7] - lu_[:, 6])
                    wu, ru, sd = 0.5 * (lu_[:, 1] + lu_[:, 4]), np.abs(hv[:, 1]), np.where(hv[:, 1] < 0, -1.0, 1.0)
                    hwb = geom.halflen[b[st], l2w[b[st], 1]]
                    Jb, bq, bt = clipped_end_terms(Ju, loc[st, 8] / lu_[:, 8], chord_span(wu, ru, hwb, sd)[:2],
                                                   jl[:, :2, :K.N_LOCAL], hv, ht_)
                    gq = np.einsum("sk,skg->sg", jl[:, 0, :K.N_LOCAL], Jb)
                    gt = np.einsum("sk,skg->sg", jl[:, 1, :K.N_LOCAL], Jb)
                    out["w"].append(wu)
                    out["r"].append(ru)
                    out["hw"].append(hwb)
                    out["aw"].append(to_local(0.5 * (Ju[:, 1, :] + Ju[:, 4, :]), mod).astype(deriv_dtype))
                    out["kq"].append(jl[:, 0, 8] * loc[st, 8])
                    out["sd"].append(sd)
                    out["bq"].append(bq)
                    out["bt"].append(bt)
                out["job"].append(idx[st])
                out["channel"].append(ch)
                out["q"].append(val[keep, 0])
                out["t"].append(val[keep, 1])
                out["Dq"].append(to_local(np.concatenate([gq, jl[:, 0, K.N_LOCAL:K.N_LOCAL + 2]], 1), mod)
                                 .astype(deriv_dtype))
                out["Dt"].append(to_local(np.concatenate([gt, jl[:, 1, K.N_LOCAL:K.N_LOCAL + 2]], 1), mod)
                                 .astype(deriv_dtype))
                out["dqb"].append(np.einsum("sk,sk->s", jl[:, 0, :K.N_LOCAL], dloc[st]))
                out["dtb"].append(np.einsum("sk,sk->s", jl[:, 1, :K.N_LOCAL], dloc[st]))
                out["length"].append(loc[st, 8])
                refl = np.zeros(len(ch))
                if s == "T1":
                    refl = reflected_fraction(geom, self.cfg, self.tables, self.nom, ch,
                                              0.5 * (loc[st, 2] + loc[st, 5]), self.atten_ratio)
                out["refl"].append(refl)
                if log:
                    log(f"# forward {s}: chunk {i0 // chunk_steps + 1} ({nreal} jobs)")
        shapes = dict(Dq=(0, NGR + 2), Dt=(0, NGR + 2), aw=(0, NGR))
        return floor_unlit({k: (np.concatenate(v) if v else np.zeros(shapes.get(k, (0,)),
                                                                     np.int64 if k in ("job", "channel") else float))
                            for k, v in out.items()})


def _dummy_chord(loc):
    """A short chord through the bar centre for jobs whose clipped chord is empty (their slots are dropped; the
    forward needs a valid step)."""
    d = np.zeros_like(loc)
    d[:, 0], d[:, 3] = 1.0, -1.0
    d[:, 6], d[:, 7], d[:, 8] = loc[:, 6], loc[:, 6] + 1e-3, 2.0
    return d


EXACT_KEYS = ("w", "r", "hw", "aw", "kq", "sd", "bq", "bt")


def linearize(lines, geom, cfg, scfg, tables, pmap, nom, ref, *, detector_z0_mm, dtype="float64", chunk_steps=1024,
              sectors=K.TOP_SECTORS, pad=True, exact_length=True, structure=None, log=print):
    """:class:`Linearization` of every exact-chord row of ``lines`` at reference ``ref`` (the forecast's crossings:
    both broad faces inside the edge margin at the nominal geometry). ``exact_length``: carry the exact clipped
    length, so a chord that a geometry move (the reference's, or the fit's away from it) takes to a face is clipped
    exactly, not through the clipped chord's derivatives (singular there). ``structure``: see :class:`Forward` (one
    dict for every reference of a fit)."""
    p, d, t0 = K.lines_to_mu2e(lines, detector_z0_mm)
    il, bar = K.crossings(p, d, geom, nom.margin_mm, sectors)
    fw = Forward(geom, cfg, scfg, tables, pmap, nom, ref, dtype=dtype, pad=pad, structure=structure)
    r = fw.jobs(p[il], d[il], t0[il], bar, chunk_steps=chunk_steps, log=log, exact_length=exact_length)
    nch = 4 * geom.nbars
    line = il[r["job"]]
    names = list(geom.sector_names)
    lin = Linearization(line * nch + r["channel"], line, r["channel"],
                        np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[r["channel"] // 4]], np.int64),
                        fw.body_bar[r["channel"] // 4], r["q"], r["t"], r["Dq"], r["Dt"], r["refl"],
                        {k: r[k] for k in EXACT_KEYS} if exact_length else None)
    if len(np.unique(lin.key)) != len(lin.key):
        raise ValueError("two forward rows of one (line, channel)")
    return lin


# ---------------------------------------------------------------------------------------------------------------------
# Observations

class Observations(NamedTuple):
    """Per observed row: key ``line * n_channels + channel``, seen, log charge and time (read where seen), the time
    window and the log selection threshold."""
    key: np.ndarray
    seen: np.ndarray
    logq: np.ndarray
    t: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    lthr0: np.ndarray


def observations(rows, n_channels, use=None):
    """:class:`Observations` from ``crv_observations.sipm_rows`` output: the eligible rows of crossed bars (``dbar``
    0), and of ``use`` (a boolean mask over the rows) when given. The window is centred on each row's
    ``nominal_time_ns``, as the rows were selected."""
    m = np.asarray(rows["eligible"], bool) & (np.asarray(rows["dbar"]) == 0)
    if use is not None:
        m &= np.asarray(use, bool)
    pe = np.asarray(rows["pe"], float)[m]
    seen = np.asarray(rows["seen"], bool)[m]
    if np.any(seen & ~(pe > 0)):
        raise ValueError("a seen row without a positive charge")
    nt, hw = np.asarray(rows["nominal_time_ns"], float)[m], np.asarray(rows["time_half_width_ns"], float)[m]
    key = np.asarray(rows["line"], np.int64)[m] * n_channels + np.asarray(rows["channel"], np.int64)[m]
    if len(np.unique(key)) != len(key):
        raise ValueError("two observation rows of one (line, channel)")
    with np.errstate(divide="ignore", invalid="ignore"):
        logq = np.where(seen, np.log(np.where(seen, pe, 1.0)), np.nan)
    return Observations(key, seen, logq, np.where(seen, np.asarray(rows["time_ns"], float)[m], np.nan), nt - hw,
                        nt + hw, np.log(np.asarray(rows["threshold_pe"], float)[m]))


# ---------------------------------------------------------------------------------------------------------------------
# The fit problem: matched rows, parameters

@dataclass
class Layout:
    """Parameter vector: the globals (``GLOBALS``), then e[c] and o[c] of the channels with rows; ``sector`` [nc]
    (index into TOP_SECTORS) of each channel, for the per-sector summaries."""
    channels: np.ndarray
    sector: np.ndarray = None

    @property
    def nc(self):
        return len(self.channels)

    @property
    def n(self):
        return P + 2 * self.nc

    def names(self):
        return GLOBALS + [f"e[{c}]" for c in self.channels] + [f"o[{c}]" for c in self.channels]


class Problem(NamedTuple):
    """Matched rows (forward x observation) and the reference they were linearised at."""
    ci: np.ndarray          # index into Layout.channels
    sector: np.ndarray
    module: np.ndarray
    q: np.ndarray
    t: np.ndarray
    Dq: np.ndarray
    Dt: np.ndarray
    refl: np.ndarray
    seen: np.ndarray
    logq: np.ndarray
    tobs: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    lthr0: np.ndarray
    ref: object
    # exact clipped length (None without it): see Forward.jobs(exact_length=True)
    w: np.ndarray = None
    r: np.ndarray = None
    hw: np.ndarray = None
    aw: np.ndarray = None
    kq: np.ndarray = None
    sd: np.ndarray = None   # sign of the chord across the bar (chord_span)
    bq: np.ndarray = None   # [n, 2] d q / d s_lo, d q / d s_hi: the response to sliding the clipped ends along the chord
    bt: np.ndarray = None   # [n, 2] the same for t


def take(prob, idx):
    """The rows ``idx`` of a :class:`Problem` (every per-row field; the reference kept)."""
    return prob._replace(**{f: getattr(prob, f)[idx] for f in Problem._fields
                            if f != "ref" and getattr(prob, f) is not None})


def match(lin, obs, layout, ref, log=print):
    """Rows present in both the forward and the observations (keys), as a :class:`Problem`. Rows of only one side
    are counted and dropped (an observed row the forward does not predict, a forward row without an eligible
    observation)."""
    k, ia, ib = np.intersect1d(lin.key, obs.key, assume_unique=True, return_indices=True)
    log(f"# match: {len(k)} rows; forward only {len(lin.key) - len(k)}, observed only {len(obs.key) - len(k)}")
    ci = np.searchsorted(layout.channels, lin.channel[ia])
    if np.any(ci >= layout.nc) or np.any(layout.channels[np.minimum(ci, layout.nc - 1)] != lin.channel[ia]):
        raise ValueError("a row of a channel outside the layout")
    if np.any(lin.module[ia] < 0):
        raise ValueError("a row of a bar outside the top modules")
    mod = lin.module[ia]
    ex = {}
    if lin.exact is not None:
        ex = {k: np.asarray(lin.exact[k])[ia] for k in EXACT_KEYS}
        ex["aw"] = as_local(ex["aw"], mod, 0)
    return Problem(ci, lin.sector[ia], mod, lin.q[ia], lin.t[ia], as_local(lin.Dq[ia], mod), as_local(lin.Dt[ia], mod),
                   lin.refl[ia], obs.seen[ib], obs.logq[ib], obs.t[ib], obs.lo[ib], obs.hi[ib], obs.lthr0[ib], ref,
                   **ex)


def start_vector(layout, nom, theta=None):
    """Nominal parameters: the geometry ``theta`` (default 0), configured attenuation and speed, R = R0, the nominal
    widths and walk, tau = 0, e = o = 0."""
    x = np.zeros(layout.n)
    if theta is not None:
        x[:G] = theta
    x[GI["log_sigma_log_pe"]] = np.log(nom.sigma_log_pe)
    x[GI["excess_noise"]] = nom.excess_noise
    x[GI["log_sigma_time"]] = np.log(nom.sigma_time_ns)
    x[GI["walk"]] = nom.walk_ns_per_log_pe
    return x


def seed_channels(prob, layout, x, log_pe_ref):
    """Start e[c], o[c] at the median seen residual of each channel (charge, and time after the walk, at the current
    globals)."""
    x = x.copy()
    pr = predictors(prob, layout, x)
    s = prob.seen
    tm = pr["mu_t"] - pr["walk"] * (np.where(s, prob.logq, 0.0) - log_pe_ref)
    for j, (obs, mod) in enumerate(((prob.logq, pr["m"]), (prob.tobs, tm))):
        off = P + j * layout.nc
        r = obs[s] - mod[s]
        ci = prob.ci[s]
        o = np.argsort(ci, kind="stable")
        ci, r = ci[o], r[o]
        bounds = np.searchsorted(ci, np.arange(layout.nc + 1))
        for c in range(layout.nc):
            if bounds[c + 1] > bounds[c]:
                x[off + c] += float(np.median(r[bounds[c]:bounds[c + 1]]))
    return x


# ---------------------------------------------------------------------------------------------------------------------
# Predictors and their Jacobian

def predictors(prob, layout, x, nom=None, jacobian=False, rows=slice(None)):
    """Row predictors at ``x`` (dict: mu_q, mu_t, lsq, lst, walk, lthr, m) and with ``jacobian`` their derivatives in
    the local columns ``LOC`` [n, 6, NL] (predictors in the order of ``censored_information``)."""
    x = np.asarray(x, np.float64)
    g = x[:P]
    ref = prob.ref
    ci, mod, sec = prob.ci[rows], prob.module[rows], prob.sector[rows]
    Dq, Dt = prob.Dq[rows], prob.Dt[rows]
    dgeo = row_geometry(g[:G] - ref.theta, mod)
    da = g[I_ATTEN] - ref.log_atten
    ds = g[I_SPEED] - ref.log_speed
    rho = np.zeros(len(K.TOP_MODULES))
    rho[T1_MODULE_IDX] = g[I_REFLECTOR]
    f = prob.refl[rows]
    er = np.exp(rho[mod])
    den = 1 - f + f * er
    q = (prob.q[rows] + np.einsum("nk,nk->n", Dq[:, :NGR], dgeo) + Dq[:, NGR] * da[mod] + Dq[:, NGR + 1] * ds[mod]
         + np.log(den))
    lenj, tpos, tposj = None, 0.0, None
    if prob.w is not None:                     # exact clipped length: kq log(clip fraction now / at the reference)
        w0, rr, hw, aw, kq = (getattr(prob, k)[rows] for k in ("w", "r", "hw", "aw", "kq"))
        f1, d1 = clip_fraction(w0 + np.einsum("nk,nk->n", aw, dgeo), rr, hw)
        f0, _ = clip_fraction(w0, rr, hw)
        q = q + kq * (np.log(f1) - np.log(f0))
        lenj = (kq * d1 / f1)[:, None] * aw
        if prob.bq is not None:                # the clipped ends slide along the chord (chord_span), exactly
            sd, bq, bt = prob.sd[rows], prob.bq[rows], prob.bt[rows]
            s0lo, s0hi, _, _ = chord_span(w0, rr, hw, sd)
            s1lo, s1hi, glo, ghi = chord_span(w0 + np.einsum("nk,nk->n", aw, dgeo), rr, hw, sd)
            lit = f1 > F_MIN                   # a chord outside its bar: no position term (it is unlit)
            dlo, dhi = np.where(lit, s1lo - s0lo, 0.0), np.where(lit, s1hi - s0hi, 0.0)
            glo, ghi = np.where(lit, glo, 0.0), np.where(lit, ghi, 0.0)
            q = q + bq[:, 0] * dlo + bq[:, 1] * dhi
            tpos = bt[:, 0] * dlo + bt[:, 1] * dhi
            lenj = lenj + (bq[:, 0] * glo + bq[:, 1] * ghi)[:, None] * aw
            tposj = (bt[:, 0] * glo + bt[:, 1] * ghi)[:, None] * aw
    m = q + x[P + ci]
    s0sq = np.exp(2 * g[GI["log_sigma_log_pe"]])
    ex = g[GI["excess_noise"]]
    em = np.exp(-m)
    v = s0sq + ex * em
    mu_t = (prob.t[rows] + np.einsum("nk,nk->n", Dt[:, :NGR], dgeo) + Dt[:, NGR] * da[mod] + Dt[:, NGR + 1] * ds[mod]
            + x[P + layout.nc + ci] + tpos)
    out = dict(mu_q=m - 0.5 * v, mu_t=mu_t, lsq=0.5 * np.log(v), lst=np.full(len(m), g[GI["log_sigma_time"]]),
               walk=np.full(len(m), g[GI["walk"]]), lthr=prob.lthr0[rows] + g[I_THRESHOLD][sec], m=m)
    if not jacobian:
        return out
    n = len(m)
    dq = np.zeros((n, NGR + 3))
    dq[:, :NGR + 2] = Dq
    if lenj is not None:
        dq[:, :NGR] += lenj
    dq[:, NGR + 2] = f * er / den
    dm0 = 1 + 0.5 * ex * em                    # d mu_q / d m
    dm1 = -0.5 * ex * em / v                   # d lsq / d m
    J = np.zeros((n, 6, NL))
    J[:, 0, :NGR + 3] = dm0[:, None] * dq
    J[:, 2, :NGR + 3] = dm1[:, None] * dq
    J[:, 0, NGR + 3] = -s0sq
    J[:, 2, NGR + 3] = s0sq / v
    J[:, 0, NGR + 4] = -0.5 * em
    J[:, 2, NGR + 4] = 0.5 * em / v
    J[:, 0, NL - 2] = dm0
    J[:, 2, NL - 2] = dm1
    J[:, 1, :NGR + 2] = Dt
    if tposj is not None:
        J[:, 1, :NGR] += tposj
    J[:, 1, NL - 1] = 1.0
    J[:, 3, NGR + 5] = 1.0
    J[:, 4, NGR + 6] = 1.0
    J[:, 5, NGR + 7] = 1.0
    out["J"] = J
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Row likelihood (detection-outcome threshold, module docstring)

_ROW_FNS = {}


PS_MIN = 1e-9                         # P(seen) below which a row's selected part is left out (row_nll, information)


def _row_fn(dtype):
    """Jitted per-row (nll [n], d nll / d (mu_q, mu_t, lsq, lst, walk, lthr) [n, 6]) in ``dtype``."""
    if dtype in _ROW_FNS:
        return _ROW_FNS[dtype]
    import jax
    import jax.numpy as jnp
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection, censored_nll, p_selected

    def nll(mq, mt, lsq, lst, walk, lthr, ref, lthr0, lo, hi, seen, logq, t):
        pred = CrossingPrediction(mq, mt, lsq, lst, walk, ref)
        base = censored_nll(pred, Selection(lthr, lo, hi), seen, logq, t)
        # P(seen) = 1 - P(miss) has no digits left below the floor (it rounds to 0 on a row the moved chord leaves
        # unlit, and log(tiny) = -708 then rewarded a seen pulse there without bound): both are floored alike, so a
        # row below it keeps the plain density (as in detection_information)
        floor = max(PS_MIN, 64 * float(jnp.finfo(mq.dtype).eps))
        ps = p_selected(pred, Selection(lthr, lo, hi))
        ps0 = p_selected(pred, Selection(lthr0, lo, hi))
        return jnp.where(seen, base - jnp.log(jnp.maximum(ps, floor)) + jnp.log(jnp.maximum(ps0, floor)), base)

    def value_grad(preds, rest):
        val, vjp = jax.vjp(lambda *a: nll(*a, *rest), *preds)
        return val, jnp.stack(vjp(jnp.ones_like(val)), -1)

    fn = jax.jit(value_grad)
    _ROW_FNS[dtype] = fn
    return fn


def row_nll(prob, pr, nom, dtype="float64", rows=slice(None)):
    """(nll [n], gradient in the six predictors [n, 6]) as float64 host arrays; the likelihood in ``dtype``."""
    import jax
    import jax.numpy as jnp
    dt = jnp.dtype(dtype)
    if dt == jnp.float64 and not jax.config.jax_enable_x64:
        raise ValueError("float64 needs jax_enable_x64")
    seen = prob.seen[rows]
    n = len(seen)
    if n == 0:
        return np.zeros(0), np.zeros((0, 6))
    nb = max(256, 1 << (n - 1).bit_length())               # padded to a power of two: few jit shapes

    def pad(a):
        a = np.asarray(a)
        return np.concatenate([a, np.repeat(a[-1:], nb - n, 0)]) if nb > n else a

    preds = tuple(jnp.asarray(pad(pr[k]), dt) for k in ("mu_q", "mu_t", "lsq", "lst", "walk", "lthr"))
    rest = (jnp.asarray(np.full(nb, nom.log_pe_ref), dt), jnp.asarray(pad(prob.lthr0[rows]), dt),
            jnp.asarray(pad(prob.lo[rows]), dt), jnp.asarray(pad(prob.hi[rows]), dt), jnp.asarray(pad(seen)),
            jnp.asarray(pad(np.where(seen, prob.logq[rows], 0.0)), dt),
            jnp.asarray(pad(np.where(seen, prob.tobs[rows], 0.0)), dt))
    v, g = _row_fn(str(dt))(preds, rest)
    return np.asarray(v, np.float64)[:n], np.asarray(g, np.float64)[:n]


# ---------------------------------------------------------------------------------------------------------------------
# Value, gradient and expected information in the full parameter vector

@dataclass
class Prior:
    """Gaussian prior on named globals: ``info`` [k, k] about ``mean`` [k]."""
    names: list
    info: np.ndarray
    mean: np.ndarray

    def index(self):
        return np.array([GI[n] for n in self.names], np.int64)


def alignment_prior(cov, theta=None, tmplfit_names=None):
    """The stage-0 alignment as a :class:`Prior` (``k2_forecast.alignment_block``) about ``theta`` (default 0)."""
    a = K.alignment_block(cov, tmplfit_names)
    th = np.zeros(G) if theta is None else np.asarray(theta, float)
    return Prior(list(a["names"]), np.asarray(a["info"], float), th[[GI[n] for n in a["names"]]])


def _scatter(gl, prob, layout, rows):
    """Sum per-row local-column vectors [n, NL] into the full parameter vector."""
    out = np.zeros(layout.n)
    mod = prob.module[rows]
    for k in np.unique(mod):
        sel = mod == k
        cols = MODULE_MAP[k]
        ok = cols >= 0
        out[cols[ok]] += gl[sel][:, :NG_LOC].sum(0)[ok]
    ci = prob.ci[rows]
    out[P:P + layout.nc] += np.bincount(ci, gl[:, NL - 2], layout.nc)
    out[P + layout.nc:] += np.bincount(ci, gl[:, NL - 1], layout.nc)
    return out


_INFO_FNS = {}


def _info_fns(dtype):
    """Jitted (``censored_information``, ``censored_nll`` of a miss with its closed-form gradient) of
    ``hepsimlib.likelihood.censored`` in ``dtype``: the information on the device."""
    if dtype in _INFO_FNS:
        return _INFO_FNS[dtype]
    import jax
    import jax.numpy as jnp
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection, censored_information, censored_nll

    def info(mq, mt, lsq, lst, walk, ref, lthr, lo, hi):
        return censored_information(CrossingPrediction(mq, mt, lsq, lst, walk, ref), Selection(lthr, lo, hi))

    def miss(mq, mt, lsq, lst, walk, ref, lthr, lo, hi):
        return censored_nll(CrossingPrediction(mq, mt, lsq, lst, walk, ref), Selection(lthr, lo, hi),
                            jnp.zeros(mq.shape, bool), grad=True)

    _INFO_FNS[dtype] = (jax.jit(info), jax.jit(miss))
    return _INFO_FNS[dtype]


def _censored_host(kind, dtype, args):
    """``censored_information`` (kind 0) or the miss NLL and gradient (kind 1) of the row arrays ``args`` (mq, mt,
    lsq, lst, walk, ref, lthr, lo, hi): NumPy float64 (``dtype`` None), else on the device in ``dtype`` (padded to a
    power of two: few jit shapes), returned as float64 host arrays."""
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection, censored_information, censored_nll
    n = len(args[0])
    if dtype is None:
        pred, sel = CrossingPrediction(*args[:6]), Selection(*args[6:])
        return censored_information(pred, sel) if kind == 0 else censored_nll(pred, sel, np.zeros(n, bool), grad=True)
    import jax
    import jax.numpy as jnp
    dt = jnp.dtype(dtype)
    if dt == jnp.float64 and not jax.config.jax_enable_x64:
        raise ValueError("float64 needs jax_enable_x64")
    nb = max(256, 1 << (n - 1).bit_length()) if n else 0
    if nb == 0:
        return np.zeros((0, 6, 6)) if kind == 0 else (np.zeros(0), np.zeros((0, 5)))
    pad = [jnp.asarray(np.concatenate([a, np.repeat(a[-1:], nb - n)]) if nb > n else a, dt)
           for a in (np.asarray(a, np.float64) for a in args)]
    out = _info_fns(str(dt))[kind](*pad)
    if kind == 0:
        return np.asarray(out, np.float64)[:n]
    return np.asarray(out[0], np.float64)[:n], np.asarray(out[1], np.float64)[:n]


def detection_information(pr, log_pe_ref, lo, hi, lthr0, dtype=None, ps_min=None):
    """Expected information [n, 6, 6] of the detection-outcome row likelihood (module docstring) in the predictors of
    ``censored_information``, at the effective threshold ``pr["lthr"]`` = thr0 + tau. ``dtype`` None: NumPy float64;
    "float64" / "float32": ``censored_information`` and the miss gradients on the JAX device in that dtype (the
    combination below stays in float64 on the host, but its inputs carry that dtype's precision, so the P(seen) floor
    is the one ``row_nll`` uses for it; ``ps_min`` overrides it, e.g. to compare the NumPy path with a float32 one).

    The outcome is Bernoulli in P(seen; thr), and a seen pulse has the selected density at the fixed thr0. With
    g = d P(seen) / d predictors, P_m = 1 - P_s, c = g / P_s - g0 / P_s0 and r = P_s / P_s0 (0: at thr0)::

        I = g g^T / P_m + r [I_seen(thr0) + g0 c^T + c g0^T + P_s0 c c^T]

    in the first five predictors, I_seen(thr0) the selected part of ``censored_information`` at thr0. The threshold
    row and column are the Bernoulli's at thr: ``censored_information`` at thr. At tau = 0 this is
    ``censored_information``."""
    lthr = np.asarray(pr["lthr"], np.float64)
    n = len(lthr)
    ref = np.full(n, log_pe_ref)
    base = [np.asarray(pr[k], np.float64) for k in ("mu_q", "mu_t", "lsq", "lst", "walk")]
    lo, hi, lthr0 = (np.broadcast_to(np.asarray(a, np.float64), (n,)) for a in (lo, hi, lthr0))
    I = _censored_host(0, dtype, base + [ref, lthr, lo, hi]).copy()
    moved = np.flatnonzero(lthr != lthr0)
    if not len(moved):
        return I
    sub = [b[moved] for b in base] + [ref[moved]]
    lo_, hi_ = lo[moved], hi[moved]
    tiny = np.finfo(np.float64).tiny
    if ps_min is None:                                                                                 # as row_nll
        ps_min = PS_MIN if dtype is None else max(PS_MIN, 64 * float(np.finfo(np.dtype(dtype)).eps))

    def parts(lt):
        nll, gn = _censored_host(1, dtype, sub + [lt, lo_, hi_])
        pm = np.clip(np.exp(-nll), tiny, 1.0)
        g = np.where(np.isfinite(gn), pm[:, None] * gn, 0.0)             # d P(seen) / d predictors
        return pm, g

    I0 = _censored_host(0, dtype, sub + [lthr0[moved], lo_, hi_])
    pm0, g0 = parts(lthr0[moved])
    pm1, g1 = parts(lthr[moved])
    ps0r, ps1r = 1 - pm0, 1 - pm1
    # a row (nearly) never seen: 1 - P(miss) has lost its digits, so g / P(seen) is noise (up to 1e284 where it rounds
    # to zero). The selected part of a row with P(seen) below ps_min at thr0 or thr is left out (below ps_min of the
    # row); where only thr0's is below it, the Bernoulli's g g^T / P(seen) at thr stays
    lit = (ps0r >= ps_min) & (ps1r >= ps_min)
    ps0, ps1 = np.where(lit, ps0r, 1.0), np.where(lit, ps1r, 1.0)
    bern = np.where(~lit & (ps1r >= ps_min), 1.0 / np.where(lit, 1.0, np.maximum(ps1r, ps_min)), 0.0)
    seen0 = I0[:, :5, :5] - g0[:, :, None] * g0[:, None, :] / pm0[:, None, None]
    c = np.where(lit[:, None], g1 / ps1[:, None] - g0 / ps0[:, None], 0.0)
    r = np.where(lit, ps1 / ps0, 0.0)[:, None, None]
    I5 = (g1[:, :, None] * g1[:, None, :] * (1 / pm1 + bern)[:, None, None]
          + r * (seen0 + g0[:, :, None] * c[:, None, :] + c[:, :, None] * g0[:, None, :]
                 + ps0[:, None, None] * c[:, :, None] * c[:, None, :]))
    I[moved, :5, :5] = 0.5 * (I5 + np.swapaxes(I5, 1, 2))
    return I


class InfoAccumulator:
    """Expected information of rows, chained to the parameters: per module the dense local block, per channel the
    couplings to its (e, o) (``dense`` assembles the full matrix)."""

    def __init__(self, layout, dtype=None):
        self.layout = layout
        self.dtype = dtype                    # detection_information's: None NumPy, else on the device in dtype
        self.Hm = np.zeros((len(K.TOP_MODULES), NG_LOC, NG_LOC))
        self.Hgb = np.zeros((layout.nc, NG_LOC, 2))
        self.Hbb = np.zeros((layout.nc, 2, 2))
        self.mod_of = np.full(layout.nc, -1, np.int64)

    def add(self, pr, lo, hi, mod, ci, nom, lthr0, w=None):
        I = detection_information(pr, nom.log_pe_ref, lo, hi, lthr0, dtype=self.dtype)
        J = pr["J"]
        live = np.ones(len(I), bool) if w is None else np.asarray(w) != 0   # a zero weight contributes nothing
        bad_i = live & ~np.all(np.isfinite(I), axis=(1, 2))
        bad_j = live & ~np.all(np.isfinite(J), axis=(1, 2))
        if bad_i.any() or bad_j.any():
            k = int(np.flatnonzero(bad_i | bad_j)[0])
            row = {n: float(np.asarray(pr[n])[k]) for n in ("mu_q", "mu_t", "lsq", "lst", "walk", "lthr", "m")}
            raise FloatingPointError(
                f"non-finite row information: {int(bad_i.sum())} rows in I, {int(bad_j.sum())} in J of {len(I)}; "
                f"first row {k} (module {int(np.asarray(mod)[k])}, channel {int(np.asarray(ci)[k])}): {row}, "
                f"lthr0 {float(np.asarray(lthr0)[k])}, "
                f"window ({float(np.asarray(lo)[k])}, {float(np.asarray(hi)[k])}); "
                f"non-finite I entries {np.argwhere(~np.isfinite(I[k])).tolist()}, "
                f"J columns {sorted(set(np.argwhere(~np.isfinite(J[k]))[:, 1].tolist()))}")
        if w is not None:
            I = np.where(live[:, None, None], I, 0.0) * w[:, None, None]
            J = np.where(live[:, None, None], J, 0.0)
        IJ = np.einsum("nkj,njl->nkl", I, J)
        for k in np.unique(mod):
            sel = mod == k
            self.Hm[k] += np.einsum("nkl,nkm->lm", J[sel][:, :, :NG_LOC], IJ[sel][:, :, :NG_LOC])
        np.add.at(self.Hgb, ci, np.einsum("nkl,nkb->nlb", J[:, :, :NG_LOC], IJ[:, :, NG_LOC:]))
        np.add.at(self.Hbb, ci, np.einsum("nka,nkb->nab", J[:, :, NG_LOC:], IJ[:, :, NG_LOC:]))
        self.mod_of[ci] = mod

    def dense(self):
        layout = self.layout
        H = np.zeros((layout.n, layout.n))
        for k in range(len(K.TOP_MODULES)):
            cols = MODULE_MAP[k]
            ok = np.flatnonzero(cols >= 0)
            H[np.ix_(cols[ok], cols[ok])] += self.Hm[k][np.ix_(ok, ok)]
        ie, io = P + np.arange(layout.nc), P + layout.nc + np.arange(layout.nc)
        for c in np.flatnonzero(self.mod_of >= 0):
            cols = MODULE_MAP[self.mod_of[c]]
            ok = np.flatnonzero(cols >= 0)
            for j, b in enumerate((ie[c], io[c])):
                H[cols[ok], b] += self.Hgb[c][ok, j]
                H[b, cols[ok]] += self.Hgb[c][ok, j]
            H[np.ix_([ie[c], io[c]], [ie[c], io[c]])] += self.Hbb[c]
        return H


def add_prior(prior, x, nll, grad, H):
    if prior is None:
        return nll
    ix = prior.index()
    dlt = x[ix] - prior.mean
    grad[ix] += prior.info @ dlt
    if H is not None:
        H[np.ix_(ix, ix)] += prior.info
    return nll + 0.5 * float(dlt @ prior.info @ dlt)


def evaluate(prob, layout, x, nom, *, dtype="float64", prior=None, info=False, chunk=INFO_CHUNK):
    """(NLL, gradient [n], expected information [n, n] or None) at ``x``: the rows (float64 sums of the per-row
    likelihood in ``dtype``) plus the prior. The information is the censored model's (``censored_information``)
    chained to the parameters (``detection_information``, on the device in ``dtype``)."""
    nll = 0.0
    grad = np.zeros(layout.n)
    acc = InfoAccumulator(layout, dtype) if info else None
    nrow = len(prob.q)
    for r0 in range(0, max(nrow, 1), chunk):
        rows = slice(r0, min(nrow, r0 + chunk))
        pr = predictors(prob, layout, x, jacobian=True, rows=rows)
        v, gp = row_nll(prob, pr, nom, dtype, rows)
        if not np.all(np.isfinite(v)):
            return np.inf, None, None
        nll += float(np.sum(v))
        grad += _scatter(np.einsum("nk,nkl->nl", gp, pr["J"]), prob, layout, rows)
        if info:
            acc.add(pr, prob.lo[rows], prob.hi[rows], prob.module[rows], prob.ci[rows], nom, prob.lthr0[rows])
    H = acc.dense() if info else None
    nll = add_prior(prior, x, nll, grad, H)
    return nll, grad, H


# ---------------------------------------------------------------------------------------------------------------------
# Directions steps never move: no information, module gauge, the degenerate T1 combination

def _unit(n, i):
    v = np.zeros(n)
    v[i] = 1.0
    return v


NO_INFO_REL = 1e-12          # information below this fraction of the largest diagonal counts as none
COLLAPSE_MIN, COLLAPSE_FRAC = 8, 0.1   # a step that swamps the information of more free parameters than this is a
                                       # collapse (a variance driven to zero), not parameters losing their own
SWAMP_REL = 1e-3                       # swamped: below NO_INFO_REL of the largest while keeping this much of its own
NULL_REL = 1e-10             # free directions with an eigenvalue below this in the unit-diagonal metric: null (the
                             # information is accumulated in float64 for either likelihood dtype)


def null_directions(H, V, top=4):
    """Free directions (orthogonal to the held ``V``) that ``H`` does not determine: eigen-directions of the
    information in the unit-diagonal metric (y = sqrt(diag H) x) with an eigenvalue of magnitude below ``NULL_REL``
    x the largest. Where single parameters have information but a
    combination has none (100 KPP lines: T1 and T2 attenuation, speed and reflector at sigma ~1e7), inverting it gives
    steps and variances of rounding noise (negative variances, a line search that fails). Returns (unit vectors in x
    to hold: steps keep v . dx = 0, [their ``top`` largest loadings as (index, weight)]."""
    n = len(H)
    d = np.sqrt(np.diag(H))
    d = np.where(np.isfinite(d) & (d > 0), d, 1.0)
    Hs = H / np.outer(d, d)
    cols = [V[:, j] / d for j in range(V.shape[1])]               # V^T dx = 0 <=> (V / d)^T dy = 0
    Vs = _orth([c / np.linalg.norm(c) for c in cols if np.linalg.norm(c) > 0], n)  # _orth's tolerance: unit vectors
    HV = Hs @ Vs
    A = Hs - Vs @ HV.T - HV @ Vs.T + Vs @ (Vs.T @ HV) @ Vs.T + Vs @ Vs.T    # P Hs P + Vs Vs^T: held -> eigenvalue 1
    w, U = np.linalg.eigh(0.5 * (A + A.T))
    cut = NULL_REL * max(float(w[-1]), 1.0)
    out, load = [], []
    # |w| < cut: rounding leaves a null eigenvalue of either sign; a clearly negative one is not "no information"
    # but an information that is not positive (scoring stops on it). The held directions have eigenvalue 1 in A
    for k in np.flatnonzero(np.abs(w) < cut):
        v = U[:, k] * d                                            # u . dy = (d u) . dx
        v /= np.linalg.norm(v)
        o = np.argsort(-np.abs(U[:, k]))[:top]
        out.append(v)
        load.append([(int(i), round(float(U[i, k]), 3)) for i in o])
    return out, load


def no_information(H):
    """Parameters whose information (diagonal of ``H``) is not above ``NO_INFO_REL`` of the largest."""
    d = np.diag(H)
    return ~(d > NO_INFO_REL * max(float(np.max(d, initial=0.0)), 0.0))


def unseen_channels(prob, layout):
    """Indices of e[c] and o[c] of the channels with rows but no seen row: their charge offset has only an upper
    bound (the scoring step would run it to minus infinity while its information vanishes) and their time offset no
    information."""
    view = getattr(prob, "rows", prob)              # the track-offset marginal: every node's rows
    seen = getattr(view, "seen", None)
    if seen is None:
        return np.zeros(0, np.int64)
    has_seen = np.bincount(view.ci[np.asarray(seen, bool)], minlength=layout.nc) > 0
    c = np.flatnonzero(~has_seen)
    return np.r_[P + c, P + layout.nc + c].astype(np.int64)


def gauge_directions(layout, H, prob=None):
    """Unit vectors of parameters without information (:func:`no_information`) and, given ``prob``, of the e[c] and
    o[c] of channels never seen (:func:`unseen_channels`), and per sector and axis the sum of the translations of the
    modules with information (``k2_forecast.combine``'s gauge)."""
    d = np.diag(H)
    none = no_information(H)
    if prob is not None:
        none[unseen_channels(prob, layout)] = True
    out = [_unit(layout.n, i) for i in np.flatnonzero(none)]
    for s in K.TOP_SECTORS:
        for dof in K.MODULE_DOF:
            idx = [GI[f"{m}.{dof}"] for m in K.TOP_MODULES if m.startswith(s)]
            idx = [i for i in idx if not none[i]]
            if idx:
                v = np.zeros(layout.n)
                v[idx] = 1.0
                out.append(v / np.linalg.norm(v))
    return out


ORTH_TOL = 1e-10              # singular values of the stacked (unit) directions below this: dependent


def _orth(vecs, n):
    """An orthonormal basis [n, r] of the span of ``vecs`` (unit vectors). An SVD, not a QR without pivoting: there a
    column that depends on earlier ones gets an arbitrary orthonormal Q column, and dropping it also drops every later
    column's component along it (a held module translation made the sector's gauge sum dependent, and the T1 null
    after it lost its attenuation part)."""
    if not vecs:
        return np.zeros((n, 0))
    U, sv, _ = np.linalg.svd(np.stack(vecs, 1), full_matrices=False)
    return U[:, sv > ORTH_TOL]


def constrained_inverse(H, V):
    """Inverse of ``H`` on the orthogonal complement of the orthonormal columns ``V`` (zero along them):
    (P H P + V V^T)^-1 - V V^T with P = 1 - V V^T."""
    if V.shape[1] == 0:
        return np.linalg.inv(H)
    HV = H @ V
    PHP = H - V @ HV.T - HV @ V.T + V @ (V.T @ HV) @ V.T
    M = np.linalg.inv(PHP + V @ V.T)
    return M - V @ V.T


def t1_block(layout, H, V, n_null=1, prob=None):
    """The T1 light block (module docstring): its information with every other parameter profiled, in the
    unit-diagonal metric, and the full-vector directions of its ``n_null`` weakest eigen-directions. ``n_null`` a
    float < 1: drop the eigenvalues below it instead. Returns (null vectors [list of n], report dict) or ([], None)
    without T1 rows."""
    d = np.diag(H)
    cols = [GI[f"{m}.log_atten"] for m in T1_MODULES] + [GI[f"{m}.log_reflector"] for m in T1_MODULES]
    cols += [GI["T1.log_threshold"]]
    labels = [GLOBALS[i] for i in cols]
    keep = [k for k, i in enumerate(cols) if d[i] > 0]
    cols, labels = [cols[k] for k in keep], [labels[k] for k in keep]
    t1e = np.zeros(0, np.int64) if prob is None else P + np.unique(prob.ci[prob.sector == K.TOP_SECTORS.index("T1")])
    t1e = t1e[d[t1e] > 0]
    if not cols or not len(t1e):
        return [], None
    n = layout.n
    C = np.stack([_unit(n, i) for i in cols] + [np.isin(np.arange(n), t1e).astype(float)], 1)
    labels = labels + ["T1.yield (mean e)"]
    # complement of span(C): every other unit vector plus the sum-zero contrasts of the T1 e[c] (orthonormal)
    others = np.setdiff1d(np.arange(n), np.r_[cols, t1e])
    from scipy.linalg import null_space
    Hel = null_space(np.ones((1, len(t1e))))                     # [n_t1e, n_t1e - 1]
    R = np.zeros((n, len(others) + Hel.shape[1]))
    R[others, np.arange(len(others))] = 1.0
    R[np.ix_(t1e, len(others) + np.arange(Hel.shape[1]))] = Hel
    Haa = C.T @ H @ C
    Har = C.T @ H @ R
    Hrr = R.T @ H @ R
    VR = _orth([R.T @ V[:, j] for j in range(V.shape[1]) if np.linalg.norm(R.T @ V[:, j]) > 1e-12], R.shape[1])
    Ia = Haa - Har @ constrained_inverse(Hrr, VR) @ Har.T
    Ia = 0.5 * (Ia + Ia.T)
    D = np.sqrt(np.clip(np.diag(Ia), 1e-300, None))
    S = Ia / np.outer(D, D)
    w, U = np.linalg.eigh(S)
    nn = int(np.sum(w < n_null)) if isinstance(n_null, float) and n_null < 1 else int(n_null)
    cn2 = np.sum(C * C, 0)                                         # a = (C^T C)^-1 C^T x: the block's coordinates
    nulls, dirs = [], []
    for k in range(len(w)):
        coef = U[:, k] / D                                         # a-coordinates of the direction
        entry = dict(eigenvalue=float(w[k]), held=k < nn, coefficients=dict(zip(labels, coef.tolist())))
        if k < nn:
            # hold the eigen-coordinate u_k = U_k . (D a): steps keep grad_x u_k . step = 0 (the step along the
            # profiled flat direction itself is the fit's flat direction W, see fit_problem_rows)
            v = C @ (D * U[:, k] / cn2)
            nulls.append(v / np.linalg.norm(v))
        else:
            entry["sigma"] = float(1 / np.sqrt(w[k]))              # of U[:, k] . (D a): coefficients / D scale
        dirs.append(entry)
    return nulls, dict(labels=labels, eigenvalues=w.tolist(), n_held=nn, directions=dirs)


# ---------------------------------------------------------------------------------------------------------------------
# Fisher scoring

def scoring(prob, layout, x0, nom, *, V, dtype="float64", prior=None, max_iter=30, tol=1e-6, log=print,
            evaluator=None):
    """Fisher scoring from ``x0`` with steps orthogonal to ``V``; backtracking on the NLL. Returns dict x, nll,
    H (expected information at x), cov (its constrained inverse), n_iter, decrement, info_error (None, or the
    message of a non-finite information or step, or of an information not positive on the free parameters (a
    negative decrement, or of a step that takes the information of many free parameters away at once: a collapse,
    as where a row's variance runs to zero and its information swamps the rest): scoring stops at the last accepted
    point), V (``V`` plus the unit
    vectors of parameters whose information vanished on the way: :func:`no_information`; they are held from that
    iteration) and lost_information (their names), null_directions (the largest loadings of the free combinations
    without information, :func:`null_directions`, held from the iteration they are found)."""
    evaluate_ = evaluate if evaluator is None else evaluator
    x = np.asarray(x0, float).copy()
    f, g, H = evaluate_(prob, layout, x, nom, dtype=dtype, prior=prior, info=True)
    if not np.isfinite(f):
        raise ValueError("the start has a non-finite NLL")
    dec = np.inf
    it = 0
    info_error = None
    names = layout.names()
    lost, nulls = [], []
    for it in range(1, max_iter + 1):
        new = np.flatnonzero(no_information(H) & ~held_mask(V, layout.n))
        if len(new):                                # information vanished at this point: hold those parameters too
            lost += [names[i] for i in new]
            log(f"# scoring: iteration {it}: {len(new)} parameters lost their information and are held: "
                f"{', '.join(names[i] for i in new[:8])}")
            V = _orth([V[:, j] for j in range(V.shape[1])] + [_unit(layout.n, i) for i in new], layout.n)
        if np.all(np.isfinite(H)) and np.all(np.isfinite(V)):
            nv, load = null_directions(H, V)
            if nv:                                  # combinations without information: held from this iteration
                nulls += [[(names[i], w) for i, w in ld] for ld in load]
                log(f"# scoring: iteration {it}: {len(nv)} free directions without information are held: "
                    f"{nulls[-len(nv):][:3]}")
                V = _orth([V[:, j] for j in range(V.shape[1])] + nv, layout.n)
        Pg = g - V @ (V.T @ g)
        C = constrained_inverse(H, V)
        with np.errstate(invalid="ignore", over="ignore"):
            step = -C @ Pg
        if not np.all(np.isfinite(step)):           # name the source instead of a silent failed line search
            nf = lambda a: int(np.sum(~np.isfinite(a)))                                        # noqa: E731
            info_error = (f"non-finite scoring step at iteration {it}: non-finite entries H {nf(H)}, V {nf(V)}, "
                          f"gradient {nf(g)} {[names[i] for i in np.flatnonzero(~np.isfinite(g))[:6]]}, "
                          f"constrained inverse {nf(C)}, its diagonal "
                          f"{[names[i] for i in np.flatnonzero(~np.isfinite(np.diag(C)))[:6]]}; "
                          f"x {[names[i] for i in np.flatnonzero(~np.isfinite(x))[:6]]}; "
                          f"{_weakest(H, V, names)}")
            log(f"# scoring: {info_error}")
            break
        dec = float(-Pg @ step)
        if dec < -tol:                              # C is not positive on the free subspace: the step is not a descent
            info_error = (f"the information is not positive on the free parameters at iteration {it} (decrement "
                          f"{dec:.3g}): weakly determined directions are free; hold them or give a prior. "
                          f"{_weakest(H, V, names)}")
            log(f"# scoring: {info_error}")
            break
        if dec < tol:
            break
        t = 1.0
        for _ in range(40):
            f1, _, _ = evaluate_(prob, layout, x + t * step, nom, dtype=dtype, prior=prior)
            if np.isfinite(f1) and f1 <= f - 1e-4 * t * dec:
                break
            t *= 0.5
        else:
            log(f"# scoring: line search failed at iteration {it} (decrement {dec:.3g})")
            break
        try:
            f1, g1, H1 = evaluate_(prob, layout, x + t * step, nom, dtype=dtype, prior=prior, info=True)
        except FloatingPointError as err:
            info_error = str(err)
            log(f"# scoring: stopped at iteration {it}: {err}")
            break
        free = ~held_mask(V, layout.n) & ~no_information(H)
        d0, d1 = np.diag(H), np.diag(H1)
        gone = np.flatnonzero(free & no_information(H1))
        if np.all(np.isfinite(d1)):                 # parameters that lose their own information (a channel whose rows
            gone = gone[d1[gone] > SWAMP_REL * d0[gone]]    # go unlit) are held as before; swamped ones are not lost
        if len(gone) > max(COLLAPSE_MIN, COLLAPSE_FRAC * free.sum()):
            # 100 KPP lines: one step took 471 of ~480 free parameters' information (relative to the largest diagonal)
            # away; holding them all then passed as convergence. The step is refused instead
            top = names[int(np.argmax(d1))] if np.all(np.isfinite(d1)) else "non-finite"
            info_error = (f"the step at iteration {it} takes the information of {len(gone)} of {int(free.sum())} free "
                          f"parameters away (largest information there: {top}; a variance driven to zero?): "
                          f"stopped at the last point; {', '.join(names[i] for i in gone[:6])}")
            log(f"# scoring: {info_error}")
            break
        x, f, g, H = x + t * step, f1, g1, H1
        log(f"# scoring {it}: nll {f:.6f}, decrement {dec:.3g}, step {t:g}")
    return dict(x=x, nll=f, H=H, cov=constrained_inverse(H, V), n_iter=it, decrement=dec, info_error=info_error,
                V=V, lost_information=lost, null_directions=nulls)


def _weakest(H, V, names, k=3, top=5):
    """Text: the ``k`` smallest eigenvalues of H on the complement of ``V`` (the matrix
    :func:`constrained_inverse` inverts) and the ``top`` largest loadings of the weakest direction."""
    if not np.all(np.isfinite(H)) or not np.all(np.isfinite(V)):
        return "weakest directions: not computable (non-finite H or V)"
    HV = H @ V
    A = H - V @ HV.T - HV @ V.T + V @ (V.T @ HV) @ V.T + V @ V.T
    w, U = np.linalg.eigh(0.5 * (A + A.T))
    u = U[:, 0]
    o = np.argsort(-np.abs(u))[:top]
    return (f"smallest eigenvalues {[float(f'{v:.3g}') for v in w[:k]]} (largest {w[-1]:.3g}), weakest direction "
            f"{[(names[i], round(float(u[i]), 3)) for i in o]}")


# ---------------------------------------------------------------------------------------------------------------------
# Driver: re-linearised fit

OUTER_HALVINGS = 6         # outer steps halved in one fit at most (a step is halved while the exact NLL rises)


def fit_problem_rows(make_problem, layout, x0, nom, *, dtype="float64", prior=None, t1_null=1, max_outer=6,
                     tol_sigma=0.05, max_iter=30, log=print, seed=True, evaluator=None, final_info=None, hold=None,
                     scoring_tol=1e-6):
    """Outer loop: ``make_problem(ref)`` -> :class:`Problem` at reference ``ref``; scoring; new reference; until no
    linearised parameter moves by more than ``tol_sigma`` of its error. Returns the scoring result of the last pass
    plus ``V`` (held directions), ``t1`` (report), ``n_outer``, ``converged``, ``shifts`` (largest |move| / sigma
    per pass) and ``shift_names`` (the parameter of each finite one), ``untested_linear`` (linearised parameters whose final variance is NaN or negative),
    ``lost_information`` (parameters held during scoring because their information vanished), ``null_directions``
    (free combinations without information, held from the iteration scoring found them), ``halvings`` (outer
    steps halved: a new reference whose exact NLL is above the last accepted reference's is moved half way back to it
    and re-linearised, at most ``OUTER_HALVINGS`` in a fit). The held directions
    start as :func:`gauge_directions` (with the never-seen channels) and the T1 nulls, plus the unit vectors of the
    global indices ``hold`` (held at their values in ``x0``; reported as ``held_fixed``). It stops, not
    converged, when no linearised parameter has an error or scoring met a non-finite or non-positive information
    (``info_error``). ``evaluator(prob, layout, x, nom, dtype=, prior=, info=)`` (default :func:`evaluate`) and
    ``final_info(prob, layout, x, nom, dtype=, prior=)`` (the information of the covariance at the end; default the
    evaluator's) let other row models (the track-offset marginal) use the loop; a problem with ``seed_view()`` seeds
    the channels from that view. ``scoring_tol``: scoring stops at a decrement (the squared step in the metric's
    sigma units) below it."""
    ev = evaluate if evaluator is None else evaluator
    x = np.asarray(x0, float).copy()
    hold = np.zeros(0, np.int64) if hold is None else np.unique(np.asarray(hold, np.int64))
    if len(hold) and (hold.min() < 0 or hold.max() >= P):
        raise ValueError("hold takes global parameter indices")
    fixed = [_unit(layout.n, i) for i in hold]
    V, t1 = None, None
    shifts, shift_names, lost, nulls = [], [], [], []
    res = None
    converged = False
    f_acc, x_acc, halvings = None, None, 0     # the last accepted reference, its exact NLL; steps halved in all
    ntol = max(1e-6, 64 * float(np.finfo(np.dtype(dtype)).eps))
    outer = 0
    while outer < max_outer:
        ref = Reference.of(x)
        prob = make_problem(ref)
        if V is not None:
            # a weakly determined parameter in a nonlinear direction (a sector rotation of sigma 0.2 where the
            # forward is linear to ~0.05) made the outer passes overshoot back and forth (period 2, the exact NLL
            # alternating): a reference whose exact NLL is above the last accepted one's halves the step to it
            f_ref = ev(prob, layout, x, nom, dtype=dtype, prior=prior, info=False)[0]
            if not f_ref <= f_acc + ntol * max(1.0, abs(f_acc)) and halvings < OUTER_HALVINGS:
                log(f"# outer {outer + 1}: exact NLL {f_ref:.6f} above the last reference's {f_acc:.6f}: half step")
                x = x_acc + 0.5 * (x - x_acc)
                halvings += 1
                continue
            f_acc, x_acc = f_ref, x.copy()
        outer += 1
        if V is None:
            if seed:
                x = seed_channels(prob.seed_view() if hasattr(prob, "seed_view") else prob, layout, x,
                                  nom.log_pe_ref)
            _, _, H0 = ev(prob, layout, x, nom, dtype=dtype, prior=prior, info=True)
            if H0 is None:
                raise ValueError("the start has a non-finite NLL: no information to set the held directions")
            gauge = fixed + gauge_directions(layout, H0, prob)
            V0 = _orth(gauge, layout.n)
            t1_dirs, t1 = t1_block(layout, H0, V0, t1_null, prob) if t1_null else ([], None)
            V = _orth(gauge + t1_dirs, layout.n)
            f_acc, x_acc = ev(prob, layout, x, nom, dtype=dtype, prior=prior, info=False)[0], x.copy()
        res = scoring(prob, layout, x, nom, V=V, dtype=dtype, prior=prior, max_iter=max_iter, tol=scoring_tol, log=log,
                      evaluator=ev)
        lost += res["lost_information"]
        nulls += res["null_directions"]
        V = res["V"]                            # parameters whose information vanished stay held from here on
        var = np.diag(res["cov"])[LINEAR]
        # zero: held (spanned by V; rounding may leave it at -1e-16); NaN or negative: no error
        untested = (~np.isfinite(var) | (var < 0)) & ~held_mask(V, layout.n)[LINEAR]
        sig = np.sqrt(np.where(untested, 0.0, np.clip(var, 0.0, None)))
        mv = np.abs(res["x"] - x)[LINEAR]
        ok = (sig > 0) & ~held_mask(V, layout.n)[LINEAR]   # a held parameter (rounding variance) tests nothing
        if untested.any():
            log(f"# warning: {int(untested.sum())} linearised parameters have a non-finite or negative variance: "
                f"their moves are not tested")
        if not ok.any():                       # no linearised parameter has a variance: no convergence test
            log("# warning: no linearised parameter has a positive variance")
            shift = np.inf
        else:
            r = np.where(ok, mv / np.where(ok, sig, 1.0), -np.inf)
            shift = float(np.max(r))
            shift_names.append(np.asarray(layout.names())[:P][LINEAR][int(np.argmax(r))])
        shifts.append(shift)
        x = res["x"]
        log(f"# outer {outer}: largest linearised move {shift:.3g} sigma"
            + (f" ({shift_names[-1]})" if np.isfinite(shift) else ""))
        if not np.isfinite(shift) or res.get("info_error"):    # re-linearising cannot help: stop, not converged
            break
        if shift < tol_sigma:
            converged = True
            break
    if final_info is not None:
        H = final_info(prob, layout, res["x"], nom, dtype=dtype, prior=prior)
        res = dict(res, H=H, cov=constrained_inverse(H, V))
    # flat directions: a held v moves the fit along w = v - cov H v (the other parameters re-optimised); V^T W = 1
    W = V - res["cov"] @ (res["H"] @ V) if V.shape[1] else V
    names = layout.names()
    held = held_mask(V, layout.n)
    neg = [names[i] for i in np.flatnonzero((np.diag(res["cov"]) < 0) & ~held)]
    if neg:
        log(f"# warning: {len(neg)} parameters with a negative variance (information not positive there): "
            f"{', '.join(neg[:8])}")
    vl = np.diag(res["cov"])[LINEAR]
    untested = [names[i] for i in np.arange(layout.n)[LINEAR][(~np.isfinite(vl) | (vl < 0)) & ~held[LINEAR]]]
    return dict(res, V=V, W=W, negative_variance=neg, untested_linear=untested, lost_information=lost,
                null_directions=nulls, t1=t1,
                n_outer=outer, converged=converged, shifts=shifts, shift_names=shift_names, halvings=halvings,
                held_fixed=[GLOBALS[i] for i in hold],
                n_rows=int(len(getattr(prob, "rows", prob).q)),
                ref={k: np.asarray(v).tolist() for k, v in asdict(ref).items()})


def _layout(lin, use=None):
    use = np.ones(len(lin.key), bool) if use is None else use
    ch, i = np.unique(lin.channel[use], return_index=True)
    return Layout(ch, lin.sector[use][i])


def fit(lines, obs, geom, cfg, scfg, tables, pmap, nom, *, detector_z0_mm, theta0=None, prior=None,
        dtype="float64", chunk_steps=1024, t1_null=1, max_outer=6, tol_sigma=0.05, structure=None,
        hold_geometry=False, log=print):
    """Fit observations ``obs`` (:func:`observations`) of ``lines`` from the nominal start (geometry ``theta0``).
    Every reference uses one forward row structure (``structure``, see :class:`Forward`; default a new dict).
    ``hold_geometry``: every geometry parameter held at ``theta0`` (module docstring, Track position)."""
    structure = {} if structure is None else structure
    lin0 = linearize(lines, geom, cfg, scfg, tables, pmap, nom, Reference(
        np.zeros(G) if theta0 is None else np.asarray(theta0, float)), detector_z0_mm=detector_z0_mm, dtype=dtype,
        chunk_steps=chunk_steps, structure=structure, log=log)
    layout = _layout(lin0, np.isin(lin0.key, obs.key))
    first = [True]

    def make(ref):                       # the first pass is at lin0's reference; every later one re-linearises
        lin = lin0 if first[0] else linearize(lines, geom, cfg, scfg, tables, pmap, nom, ref,
                                              detector_z0_mm=detector_z0_mm, dtype=dtype, chunk_steps=chunk_steps,
                                              structure=structure, log=log)
        first[0] = False
        return match(lin, obs, layout, ref, log=log)

    x0 = start_vector(layout, nom, theta0)
    out = fit_problem_rows(make, layout, x0, nom, dtype=dtype, prior=prior, t1_null=t1_null, max_outer=max_outer,
                           tol_sigma=tol_sigma, log=log, hold=np.arange(G) if hold_geometry else None)
    out["layout"] = layout
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Pseudo-data (K7)

def sample(prob, layout, x, nom, rng, max_rounds=200):
    """Pseudo-observations of the rows of ``prob`` at ``x`` from the fit's own model: seen with P(seen; thr0 + tau);
    a seen pulse (log q, t) from the censored joint density inside the selection (thr0, the window). Returns a copy
    of ``prob`` with seen, logq, tobs replaced."""
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection, p_selected
    pr = predictors(prob, layout, x)
    pred = CrossingPrediction(pr["mu_q"], pr["mu_t"], pr["lsq"], pr["lst"], pr["walk"], nom.log_pe_ref)
    ps = np.asarray(p_selected(pred, Selection(pr["lthr"], prob.lo, prob.hi)), float)
    seen = rng.random(len(ps)) < ps
    sq, st = np.exp(pr["lsq"]), np.exp(pr["lst"])
    logq, t = np.full(len(ps), np.nan), np.full(len(ps), np.nan)
    todo = np.flatnonzero(seen)
    for _ in range(max_rounds):
        if not len(todo):
            break
        lq = pr["mu_q"][todo] + sq[todo] * rng.standard_normal(len(todo))
        tt = pr["mu_t"][todo] - pr["walk"][todo] * (lq - nom.log_pe_ref) + st[todo] * rng.standard_normal(len(todo))
        ok = (lq >= prob.lthr0[todo]) & (tt >= prob.lo[todo]) & (tt <= prob.hi[todo])
        logq[todo[ok]], t[todo[ok]] = lq[ok], tt[ok]
        todo = todo[~ok]
    if len(todo):
        raise RuntimeError(f"{len(todo)} seen rows found no pulse inside the selection in {max_rounds} rounds")
    return prob._replace(seen=seen, logq=logq, tobs=t)


def pseudo_observations(lin, nom, window_ns=None):
    """:class:`Observations` template of every forward row (to be filled by :func:`sample`): window centred on the
    reference model time, the nominal selection threshold."""
    w = nom.window_ns if window_ns is None else window_ns
    n = len(lin.key)
    return Observations(lin.key.copy(), np.zeros(n, bool), np.full(n, np.nan), np.full(n, np.nan), lin.t - w,
                        lin.t + w, np.full(n, np.log(nom.threshold_pe)))


def truth_vector(layout, nom, overrides=None, e_sigma=0.1, o_sigma=0.5, rng=None, theta=None):
    """Truth parameters for a closure: the nominal start, ``overrides`` {global name: value}, and per-channel e, o
    drawn N(0, e_sigma), N(0, o_sigma)."""
    x = start_vector(layout, nom, theta)
    for k, v in (overrides or {}).items():
        x[GI[k]] = v
    if rng is not None:
        x[P:P + layout.nc] = e_sigma * rng.standard_normal(layout.nc)
        x[P + layout.nc:] = o_sigma * rng.standard_normal(layout.nc)
    return x


def closure(lines, geom, cfg, scfg, tables, pmap, nom, *, detector_z0_mm, truth_overrides=None, e_sigma=0.1,
            o_sigma=0.5, seed=0, dtype="float64", chunk_steps=1024, t1_null=1, max_outer=6, tol_sigma=0.05,
            prior=None, hold_geometry=False, log=print):
    """K7: pseudo-data from the forward at the truth (geometry, attenuation and speed of ``truth_overrides``), then
    :func:`fit` from the nominal start (``hold_geometry``: the geometry held at the truth's, as
    ``k2_marginal.closure`` holds it). Returns dict truth, fit, pulls (globals), e/o pull summaries. The truth and
    the fit share one forward row structure (the nominal's), so the closure tests the fit, not that discretisation."""
    rng = np.random.default_rng(seed)
    structure = {}
    probe = linearize(lines, geom, cfg, scfg, tables, pmap, nom, Reference(), detector_z0_mm=detector_z0_mm,
                      dtype=dtype, chunk_steps=chunk_steps, structure=structure, log=log)
    layout = _layout(probe)
    xt = truth_vector(layout, nom, truth_overrides, e_sigma, o_sigma, rng)
    ref_t = Reference.of(xt)
    lin_t = linearize(lines, geom, cfg, scfg, tables, pmap, nom, ref_t, detector_z0_mm=detector_z0_mm, dtype=dtype,
                      chunk_steps=chunk_steps, structure=structure, log=log)
    obs = pseudo_observations(lin_t, nom)
    prob_t = match(lin_t, obs, layout, ref_t, log=log)
    smp = sample(prob_t, layout, xt, nom, rng)
    k = np.intersect1d(lin_t.key, obs.key, assume_unique=True, return_indices=True)[2]
    obs = obs._replace(seen=np.zeros(len(obs.key), bool), logq=np.full(len(obs.key), np.nan),
                       t=np.full(len(obs.key), np.nan))
    obs.seen[k], obs.logq[k], obs.t[k] = smp.seen, smp.logq, smp.tobs
    res = fit(lines, obs, geom, cfg, scfg, tables, pmap, nom, detector_z0_mm=detector_z0_mm, prior=prior,
              theta0=xt[:G] if hold_geometry else None, dtype=dtype, chunk_steps=chunk_steps, t1_null=t1_null,
              max_outer=max_outer, tol_sigma=tol_sigma, structure=structure, hold_geometry=hold_geometry, log=log)
    if not np.array_equal(res["layout"].channels, layout.channels):
        raise RuntimeError("the fit's channels differ from the truth's")
    return dict(truth=xt, layout=layout, fit=res, **pulls(res, xt, layout))


def held_mask(V, n):
    """Parameters that lie inside the held subspace (no information, or only along held directions)."""
    return np.sum(V * V, 1) > 1 - 1e-9 if V.shape[1] else np.zeros(n, bool)


def pulls(res, xt, layout):
    """Pulls (fitted - truth) / sigma of the moved globals and of e, o. The held directions are not fitted: the truth
    is moved along the fit's flat directions ``W`` onto the held values (V^T x fixed) before the comparison.
    ``no_variance``: globals that are not held but have no positive variance (left out of the pulls)."""
    x, cov, V = res["x"], res["cov"], res["V"]
    W = res.get("W", V)
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    d = x - xt
    d = d - W @ (V.T @ d)
    held = held_mask(V, len(x))
    free = ~held & (sig > 0)
    no_var = [GLOBALS[i] for i in range(P) if not held[i] and not sig[i] > 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        pl = np.where(free, d / np.where(free, sig, 1.0), np.nan)
    g = {GLOBALS[i]: float(pl[i]) for i in range(P) if free[i]}
    pe, po = pl[P:P + layout.nc], pl[P + layout.nc:]
    def summ(a):
        return dict(n=int(np.isfinite(a).sum()), mean=float(np.nanmean(a)), rms=float(np.sqrt(np.nanmean(a ** 2))),
                    max_abs=float(np.nanmax(np.abs(a))))
    return dict(pulls=g, pulls_e=summ(pe), pulls_o=summ(po), no_variance=no_var)


# ---------------------------------------------------------------------------------------------------------------------
# Report

def report(res, nom, *, label=None):
    """JSON-ready summary: fitted globals with errors, sector yields (mean e) and time zeros (mean o) with errors,
    per-channel e/o distributions, the T1 block, convergence."""
    layout, x, cov = res["layout"], res["x"], res["cov"]
    dg = np.diag(cov)
    sig = np.where(dg >= 0, np.sqrt(np.abs(dg)), np.nan)          # NaN: negative variance (negative_variance)
    held = held_mask(res["V"], len(x))
    glob = {n: dict(value=float(x[i]), sigma=float(sig[i])) for i, n in enumerate(GLOBALS)}
    for i, n in enumerate(GLOBALS):
        if held[i]:
            glob[n] = dict(value=float(x[i]), held=True)   # no information, or only along held directions
    sectors = {}
    if layout.sector is not None:
        for k, s in enumerate(K.TOP_SECTORS):
            idx = np.flatnonzero(layout.sector == k)
            if not len(idx):
                continue
            ent = dict(n_channels=int(len(idx)))
            for nm, off in (("yield_mean_e", P), ("time_zero_mean_o", P + layout.nc)):
                L = np.zeros(len(x))
                L[off + idx] = 1.0 / len(idx)
                ent[nm] = dict(value=float(L @ x), sigma=float(np.sqrt(max(L @ cov @ L, 0.0))))
            sectors[s] = ent
    out = dict(schema=SCHEMA, label=label, n_channels=layout.nc, n_rows=res.get("n_rows"), nll=float(res["nll"]),
               n_outer=res["n_outer"], converged=bool(res["converged"]), shifts=res["shifts"],
               shift_names=list(res.get("shift_names", [])), halvings=res.get("halvings"),
               decrement=float(res["decrement"]), globals=glob, sectors=sectors, t1_block=res["t1"],
               negative_variance=list(res.get("negative_variance", [])), reference=res["ref"], nominal=asdict(nom),
               held_fixed=list(res.get("held_fixed", [])), null_directions=list(res.get("null_directions", [])))
    e, o = x[P:P + layout.nc], x[P + layout.nc:]
    out["channel_spread"] = dict(e=dict(mean=float(e.mean()), rms=float(e.std())) if layout.nc else None,
                                 o=dict(mean=float(o.mean()), rms=float(o.std())) if layout.nc else None)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# CLI

def _load_lines(path, max_lines=0):
    with np.load(path) as z:
        lines = {k: z[k] for k in ("x0", "z0", "t0", "sx", "sz")}
    if max_lines:
        lines = {k: v[:max_lines] for k, v in lines.items()}
    return lines


def _prior(path, names=None):
    if not path:
        return None
    A = json.load(open(path))
    covs = A.get("covs") or [A["cov"]]
    return alignment_prior(np.mean([np.asarray(c, float) for c in covs], axis=0), A.get("theta"), A.get("names"))


def _theta_of(prior):
    th = np.zeros(G)
    th[prior.index()] = prior.mean
    return th


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("fit", "fit observation rows (crv_observations rows NPZ)"),
                      ("closure", "K7 closure on pseudo-data at known parameters")):
        a = sub.add_parser(name, help=hlp)
        a.add_argument("lines", help="NPZ with x0, z0, t0, sx, sz (detector frame, y = 0)")
        if name == "fit":
            a.add_argument("rows", help="rows NPZ of crv_observations (the same lines)")
        a.add_argument("counters")
        a.add_argument("out", help="JSON report (detector data: keep private)")
        a.add_argument("--config")
        a.add_argument("--nominal", help="JSON overriding Nominal fields")
        a.add_argument("--detector-z0-mm", type=float, required=True)
        a.add_argument("--alignment", help="JSON with a tmplfit-joint covariance ('cov' or 'covs'), optional 'theta'")
        a.add_argument("--dtype", default="float64", choices=("float64", "float32"))
        a.add_argument("--chunk-steps", type=int, default=256,
                       help="forward jobs per compiled chunk; 1024 needs more than 8 GB on one CPU core")
        a.add_argument("--max-lines", type=int, default=0)
        a.add_argument("--max-outer", type=int, default=6)
        a.add_argument("--tol-sigma", type=float, default=0.05)
        a.add_argument("--t1-null", type=float, default=1,
                       help="weakest T1 light-block directions held (an integer count; a value < 1 is an eigenvalue "
                            "cut in the unit-diagonal metric)")
        a.add_argument("--label", default=None)
        a.add_argument("--position-sigma-mm", type=float, default=0.0,
                       help="tracker line position resolution at the CRV per coordinate [mm]: marginalise each "
                            "line's offset (k2_marginal; the rows need --neighbours); 0 = exact chords")
        a.add_argument("--marginal-h-mm", type=float, default=2.0, help="largest offset cell [mm]")
        a.add_argument("--marginal-n-sigma", type=float, default=4.0)
        a.add_argument("--marginal-strip-points", type=int, default=6)
        a.add_argument("--p-accidental", type=float, default=1e-4,
                       help="probability of a pulse on a bar the moved line does not cross")
        a.add_argument("--hold-geometry", action="store_true",
                       help="exact chords: hold every geometry parameter (fit: at the alignment's theta, else 0; "
                            "closure: at the truth), as the marginal fit always does")
        if name == "closure":
            a.add_argument("--truth", help="JSON {global name: value} of the truth (others nominal)")
            a.add_argument("--e-sigma", type=float, default=0.1)
            a.add_argument("--o-sigma", type=float, default=0.5)
            a.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    geom, chain, tables, pmap = K._setup(args)
    nom = K._nominal(args)
    lines = _load_lines(args.lines, args.max_lines)
    prior = _prior(args.alignment)
    t1n = int(args.t1_null) if args.t1_null >= 1 else float(args.t1_null)
    kw = dict(detector_z0_mm=args.detector_z0_mm, dtype=args.dtype, chunk_steps=args.chunk_steps, t1_null=t1n,
              max_outer=args.max_outer, tol_sigma=args.tol_sigma, prior=prior)
    mg = None
    if args.position_sigma_mm < 0:
        ap.error("--position-sigma-mm must be >= 0")
    if args.position_sigma_mm > 0:
        from . import k2_marginal as M
        mg = M.Marginal(args.position_sigma_mm, n_sigma=args.marginal_n_sigma, h_max_mm=args.marginal_h_mm,
                        strip_points=args.marginal_strip_points, p_accidental=args.p_accidental)
    if args.cmd == "fit" and mg is not None and prior is None:
        ap.error("the marginal fit holds the geometry at the alignment's: give --alignment")
    if args.cmd == "fit":
        rows = dict(np.load(args.rows))
        if args.max_lines:
            keep = rows["line"] < args.max_lines
            rows = {k: (v[keep] if np.ndim(v) and len(v) == len(keep) else v) for k, v in rows.items()}
        theta0 = None if prior is None else _theta_of(prior)
        if args.hold_geometry and mg is None and prior is None:
            print("# --hold-geometry without --alignment: the geometry is held at the nominal (0)")
        if mg is None:
            obs = observations(rows, 4 * geom.nbars)
            res = fit(lines, obs, geom, chain.response, chain.sipm, tables, pmap, nom, theta0=theta0,
                      hold_geometry=args.hold_geometry, **kw)
        else:
            obs = M.observations(rows, 4 * geom.nbars)
            res = M.fit_data(lines, obs, geom, chain.response, chain.sipm, tables, pmap, nom, mg, theta0=theta0,
                             **kw)
        out = report(res, nom, label=args.label)
        if mg is not None:                       # k2_marginal: geometry held at the alignment's (option C)
            out["marginal"] = dict(asdict(mg), hold_geometry=bool(res["held_fixed"]), geometry_held_at="alignment")
        lay = res["layout"]
        out["channels"] = dict(channel=lay.channels.tolist(), e=res["x"][P:P + lay.nc].tolist(),
                               o=res["x"][P + lay.nc:].tolist(),
                               sigma_e=np.sqrt(np.clip(np.diag(res["cov"])[P:P + lay.nc], 0, None)).tolist(),
                               sigma_o=np.sqrt(np.clip(np.diag(res["cov"])[P + lay.nc:], 0, None)).tolist())
    else:
        truth = json.load(open(args.truth)) if args.truth else None
        if mg is None:
            c = closure(lines, geom, chain.response, chain.sipm, tables, pmap, nom, truth_overrides=truth,
                        e_sigma=args.e_sigma, o_sigma=args.o_sigma, seed=args.seed, hold_geometry=args.hold_geometry,
                        **kw)
        else:
            c = M.closure(lines, geom, chain.response, chain.sipm, tables, pmap, nom, mg, truth_overrides=truth,
                          e_sigma=args.e_sigma, o_sigma=args.o_sigma, seed=args.seed, **kw)
        out = report(dict(c["fit"], layout=c["layout"]), nom, label=args.label)
        if mg is not None:
            out["marginal"] = dict(asdict(mg), hold_geometry=bool(c["fit"]["held_fixed"]), geometry_held_at="truth")
        out.update(truth={n: float(c["truth"][i]) for i, n in enumerate(GLOBALS)}, pulls=c["pulls"],
                   pulls_e=c["pulls_e"], pulls_o=c["pulls_o"])
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1, allow_nan=True, default=float)
        fh.write("\n")


if __name__ == "__main__":
    main()
