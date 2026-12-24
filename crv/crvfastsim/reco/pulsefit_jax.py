"""JAX twin of pulsefit: the same CRV pulse reconstruction as one jitted, fixed-shape function for GPU (and CPU).

Shapes are static so XLA compiles once per (W, L): waveforms are padded to L samples and batched to W rows; up to
P = RecoConfig.max_pulses rounds per waveform; the fit window is a fixed PW = samples_before + samples_after + 1 + G
slots with a mask (G covers plateaus; longer plateaus are flagged `window_overflow` and should go to the numpy path).
Every step mirrors pulsefit.py (which mirrors Offline MakeCrvRecoPulses), in the device float of MU2EFS_DEVICE_FLOAT
(dprec.FLOAT: float32 by default, float64 on request; crv/docs/device-precision.md):
  peak finder: a lax.scan over samples carrying (found, rising, peakStart, peakEnd) per waveform
  fit window: masked gathers instead of the stepwise monotonic walk
  (both, with the near-threshold test, Gumbel shape and std::round, from scintfibrefastsim.backends.pulses_jax)
  fit: fixed-iteration Levenberg-Marquardt in Minuit's sine-mapped coordinates, then Gauss-Newton polish steps
  failed-fit rule, fallback values, rounded subtraction (with the ringing artifact of Offline v13_52_00, SimJob
  MDC2025bj, while no fit failed and remove_ringing_artifacts is set), failure propagation, the reflected-pulse flag
Outputs are dense [W, P] arrays plus a count per waveform; `to_flat` turns them into pulsefit's flat dict on the host.

Only shape-setting settings are compile-time (STATIC_FIELDS: pulse rounds, fit-window sizes, LM iterations); every
physics setting (thresholds, beta and time limits, height ratios, failed-fit tolerance, ringing and reflected-pulse
parameters, the ringing switch) is passed as data, so a new value of a tuning knob reuses the compiled kernel.
"""
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from scintfibrefastsim.backends.pulses_jax import find_peak as _peak, fit_window as _window, gumbel as _gumbel
from scintfibrefastsim.backends.pulses_jax import near_peak as _near_peak, round_half_away as jnp_round_half_away
from hepsimlib.fit.batched import bounded_lm_jax

from .pulsefit import E, PERIOD, RecoConfig, f32
from mu2efastsim import precision as dprec

dprec.register(__name__)   # JAX creators/samplers here follow MU2EFS_DEVICE_FLOAT

jax.config.update("jax_enable_x64", True)

PLATEAU_SLOTS = 6   # extra fit-window slots for flat-topped (saturated) peaks
STATIC_FIELDS = ("max_pulses", "samples_before", "samples_after", "lm_iterations")
KNOBS = ("min_adc_difference", "default_beta", "min_beta", "max_beta", "max_time_difference", "min_pulse_height_ratio",
         "max_pulse_height_ratio", "le_time_factor", "pedestal_undershoot_threshold", "limit_tolerance", "knife_edge_adc",
         "remove_ringing_artifacts", "ringing_height_scale", "ringing_time_shift", "ringing_beta_scale",
         "reflected_max_height_ratio", "reflected_min_dt", "reflected_max_dt")
F32_KNOBS = ("ringing_height_scale", "ringing_time_shift", "ringing_beta_scale", "reflected_max_height_ratio",
             "reflected_min_dt", "reflected_max_dt")   # float fcl parameters: their float32 values, as stock


def knobs_of(cfg):
    """The traced physics settings of a RecoConfig as device scalars (device float; remove_ringing_artifacts as
    1.0 / 0.0; the float fcl parameters of F32_KNOBS at their float32 values)."""
    return {k: jnp.asarray(f32(getattr(cfg, k)) if k in F32_KNOBS else float(getattr(cfg, k)), dprec.FLOAT)
            for k in KNOBS}


def _fit(t, y, w, p0, lo, hi, lm_iter, gn_iter):
    """Batched bounded Gumbel least squares (as pulsefit.fit_gumbel). t, y, w [K,PW]; p0, lo, hi [K,3].

    The fixed-iteration Levenberg-Marquardt and Gauss-Newton polish are hepsimlib.fit.batched.bounded_lm_jax; this
    gives it the Gumbel template A exp(-z - exp(-z)), z = (t - mu) / b, and its Jacobian in (A, mu, b)."""
    def model(p):
        A, mu, b = p[:, 0:1], p[:, 1:2], p[:, 2:3]
        z = (t - mu) / b
        ez = jnp.exp(-z)
        g = jnp.exp(-z - ez)
        f = A * g
        dfdz = f * (ez - 1.0)
        return y - f, jnp.stack([g, dfdz * (-1.0 / b), dfdz * (-z / b)], -1)

    fit = bounded_lm_jax(model, p0, lo, hi, weights=w, lm_iterations=lm_iter, gn_iterations=gn_iter, tiny=dprec.TINY)
    return fit.params, fit.chi2, fit.converged, fit.hess_ok


def _three_point(t, y, w, p0, lo, hi):
    """pulse_model "closed_form" (an approximation of _fit): the Gumbel A exp(-z - exp(-z)), z = (t - mu) / b, through
    the window's largest sample and its two neighbours, in place of the least-squares fit over the window.

    With l = log y at t0 - D, t0, t0 + D, d1 = l0 - l-, d2 = l+ - l0 and s = D / b, the three points give
    h(s) = exp(-s) d1 - d2 - (1 - exp(-s)) s = 0, increasing in q = exp(-s) on (0, 1): one root, found by bisection
    on s between the beta limits. Then u = exp(-z0) = (d2 + s) / (1 - exp(-s)), mu = t0 + b log u, A = exp(l0 + z0 + u).
    Same returns as _fit: parameters clipped to [lo, hi] (a clipped one is at its limit, so the near-limit rule marks
    the fit failed), the weighted chi2 over the window, and converged = hess_ok = the three points defined a pulse
    (the maximum not on the array edge, all three inside the window and positive, not flat)."""
    K, PW = y.shape
    ym = jnp.where(w > 0, y, -jnp.inf)
    imax = jnp.argmax(ym, 1)
    i = jnp.clip(imax, 1, PW - 2)
    take = lambda x, k: jnp.take_along_axis(x, (i + k)[:, None], 1)[:, 0]
    ya, y0, yb = take(y, -1), take(y, 0), take(y, 1)
    t0, D = take(t, 0), take(t, 0) - take(t, -1)
    ok = (take(w, -1) > 0) & (take(w, 0) > 0) & (take(w, 1) > 0) & (jnp.minimum(jnp.minimum(ya, y0), yb) > 0) & (D > 0)
    ok &= imax == i                                     # a maximum on the array edge has no two neighbours
    safe = lambda v: jnp.where(ok, v, 1.0)
    la, l0, lb = jnp.log(safe(ya)), jnp.log(safe(y0)), jnp.log(safe(yb))
    d1, d2 = l0 - la, lb - l0
    ok &= d1 - d2 > 0
    Ds = jnp.where(ok, D, 1.0)
    h = lambda s: jnp.exp(-s) * d1 - d2 - (1 - jnp.exp(-s)) * s
    s_lo, s_hi = Ds / hi[:, 2], Ds / lo[:, 2]          # b at max_beta, min_beta
    def bisect(_, ab):
        a, b = ab
        m = 0.5 * (a + b)
        neg = h(m) < 0                                  # h decreases in s: h(m) < 0 puts the root below m
        return jnp.where(neg, a, m), jnp.where(neg, m, b)
    a, b = lax.fori_loop(0, 48, bisect, (s_lo, s_hi))
    sr = 0.5 * (a + b)
    q = jnp.exp(-sr)
    u = (d2 + sr) / jnp.where(q < 1, 1 - q, 1.0)
    ok &= u > 0
    beta = Ds / sr
    z0 = -jnp.log(jnp.where(ok, u, 1.0))
    mu = t0 - beta * z0
    A = jnp.exp(l0 + z0 + jnp.where(ok, u, 0.0))
    par = jnp.where(ok[:, None], jnp.stack([A, mu, beta], 1), p0)
    par = jnp.clip(par, lo, hi)
    z = (t - par[:, 1:2]) / par[:, 2:3]
    chi2 = jnp.sum(w * (y - par[:, 0:1] * jnp.exp(-z - jnp.exp(-z))) ** 2, 1)
    return par, chi2, ok, ok


def reconstruct_dense(adc, n, start_tdc, pedestal_db, calib_area, calib_height, cfg=RecoConfig(), bounded=False,
                      model="fit"):
    """adc [W,L] (padded), n, start_tdc, pedestal_db, calib_area, calib_height [W]. Dense outputs [W, P].
    Recompiles only for a new (W, L) or a new STATIC_FIELDS value; the other settings of cfg are data.

    bounded=True: the peak scans stop at the longest waveform and the rounds stop once no row found a pulse (a row
    that finds none never finds one later). Found pulses and every field of them are unchanged; the fields of
    rounds that are not run are zero instead of the unused fallback values.

    model "closed_form" (an approximation; default "fit"): each pulse's Gumbel through its largest window sample and
    its two neighbours (_three_point) instead of the Levenberg-Marquardt fit; the peak finder, window, failed-fit
    rule, fallbacks, subtraction and flags are unchanged."""
    if model not in ("fit", "closed_form"):
        raise ValueError(f"pulse model must be 'fit' or 'closed_form', not {model!r}")
    return _reconstruct_dense(adc, n, start_tdc, pedestal_db, calib_area, calib_height, knobs_of(cfg),
                              P=cfg.max_pulses, sb=cfg.samples_before, sa=cfg.samples_after, lm=cfg.lm_iterations,
                              bounded=bounded, model=model)


@partial(dprec.jit, static_argnames=("P", "sb", "sa", "lm", "bounded", "model"))
def _reconstruct_dense(adc, n, start_tdc, pedestal_db, calib_area, calib_height, cfg, P, sb, sa, lm, bounded=False,
                       model="fit"):
    W, L = adc.shape
    cfg = _Knobs(cfg)
    PW = sb + sa + 1 + PLATEAU_SLOTS
    adc = adc.astype(dprec.FLOAT)
    under = pedestal_db - adc[:, 0] > cfg.pedestal_undershoot_threshold
    ped = jnp.where(under, adc[:, 0], pedestal_db)
    valid = jnp.arange(L)[None, :] < n[:, None]
    y0 = jnp.where(valid, adc - ped[:, None], 0.0)
    tgrid = (start_tdc[:, None] + jnp.arange(L)[None, :]).astype(dprec.FLOAT) * PERIOD
    near0 = _near_peak(y0, valid, cfg.min_adc_difference, cfg.knife_edge_adc)

    def round_(carry, _):
        y, start, active, failed_before, near, overflow = carry
        found, ps, pe = _peak(y, n, start, active, cfg.min_adc_difference, bound=jnp.max(n) if bounded else None)
        fs, fe = _window(y, n, ps, pe, found, sb, sa)
        overflow = overflow | (found & (fe - fs + 1 > PW))
        yps = jnp.take_along_axis(y, ps[:, None], 1)[:, 0]
        t_ps = (start_tdc + ps).astype(dprec.FLOAT) * PERIOD
        t_pe = (start_tdc + pe).astype(dprec.FLOAT) * PERIOD
        t_peak = 0.5 * (t_ps + t_pe)
        p0 = jnp.stack([yps * E, t_peak, jnp.full(W, cfg.default_beta)], 1)
        lo = jnp.stack([yps * E * cfg.min_pulse_height_ratio, t_ps - cfg.max_time_difference,
                        jnp.full(W, cfg.min_beta)], 1)
        hi = jnp.stack([yps * E * cfg.max_pulse_height_ratio, t_pe + cfg.max_time_difference,
                        jnp.full(W, cfg.max_beta)], 1)
        hi = jnp.where(found[:, None], hi, lo + 1.0)        # keep idle rows finite
        idx = fs[:, None] + jnp.arange(PW)[None, :]
        mask = (idx <= fe[:, None]) & found[:, None]
        idxc = jnp.clip(idx, 0, L - 1)
        tt = jnp.take_along_axis(tgrid, idxc, 1)
        yy = jnp.take_along_axis(y, idxc, 1)
        if model == "closed_form":
            par, chi2, conv, hok = _three_point(tt, yy, mask.astype(dprec.FLOAT), p0, lo, hi)
        else:
            par, chi2, conv, hok = _fit(tt, yy, mask.astype(dprec.FLOAT), p0, lo, hi, lm, 8)
        npts = mask.sum(1)
        ndf = npts - 3
        span = hi - lo
        near_lim = (((par - lo) / span < cfg.limit_tolerance) | ((hi - par) / span < cfg.limit_tolerance)).any(1)
        failed = ~conv | ~hok | near_lim
        A, mu, b = par[:, 0], par[:, 1], par[:, 2]
        pe_ = jnp.where(failed, yps * E * cfg.default_beta, A * b) / calib_area
        tpulse = jnp.where(failed, t_peak, mu)
        height = jnp.where(failed, yps, A / E)
        beta = jnp.where(failed, cfg.default_beta, b)
        c2 = jnp.where(failed | (ndf <= 0), -1.0, chi2 / jnp.maximum(ndf, 1))
        failed_seq = failed | failed_before
        ring = (cfg.remove_ringing_artifacts > 0.5) & ~failed_seq      # MakeCrvRecoPulses: only while no fit failed
        rA, rmu, rb = A * cfg.ringing_height_scale, mu + cfg.ringing_time_shift, b * cfg.ringing_beta_scale
        g = _gumbel(tgrid, A[:, None], mu[:, None], b[:, None])
        g = jnp.where(ring[:, None], g + _gumbel(tgrid, rA[:, None], rmu[:, None], rb[:, None]), g)
        sub = jnp.where(valid & found[:, None], jnp_round_half_away(g), 0.0)
        y = y - sub
        near = near | (found & _near_peak(y, valid, cfg.min_adc_difference, cfg.knife_edge_adc))
        start = jnp.where(found, fe, start)
        rec = dict(found=found, pe=pe_, peph=height / calib_height, time=tpulse, height=height, beta=beta, chi2=c2,
                   letime=tpulse - cfg.le_time_factor * beta, failed=failed_seq, zerondf=ndf <= 0,
                   fit_A=A, fit_mu=mu, fit_b=b, ring_time=jnp.where(ring, rmu, 0.0),
                   ring_height=jnp.where(ring, (rA / E).astype(jnp.float32).astype(dprec.FLOAT), 0.0),
                   ring_beta=jnp.where(ring, rb.astype(jnp.float32).astype(dprec.FLOAT), 0.0))
        return (y, start, found, jnp.where(found, failed_seq, failed_before), near, overflow), rec

    init = (y0, jnp.zeros(W, jnp.int64), jnp.ones(W, bool), jnp.zeros(W, bool), near0, jnp.zeros(W, bool))
    if bounded:
        shapes = jax.eval_shape(lambda c: round_(c, None)[1], init)
        recs0 = {k: jnp.zeros((P,) + v.shape, v.dtype) for k, v in shapes.items()}

        def more(state):
            r, carry, _ = state
            return (r < P) & jnp.any(carry[2])

        def run_round(state):
            r, carry, recs = state
            carry, rec = round_(carry, None)
            return r + 1, carry, {k: recs[k].at[r].set(rec[k]) for k in recs}
        _, (y, _, _, _, near, overflow), recs = lax.while_loop(more, run_round, (jnp.int64(0), init, recs0))
    else:
        (y, _, _, _, near, overflow), recs = lax.scan(round_, init, None, length=P)
    out = {k: v.T for k, v in recs.items()}                  # [W, P]
    out["reflected"] = _reflected(out, cfg)
    out["npulse"] = out["found"].sum(1)
    out["ped"] = ped
    out["pedfromdb"] = ~under
    out["wf_near_threshold"] = near
    out["window_overflow"] = overflow
    out["rounds_exhausted"] = out["found"][:, -1]   # a pulse in the last round: more may follow -> numpy path
    return out


def _reflected(out, cfg):
    """CrvRecoPulsesFinder's reflectedPulse flag [W, P] (pulsefit.reflected_flags): round 1 only; heights compared in
    float32 as stock, times in the device float."""
    W, P = out["found"].shape
    if P < 2:
        return jnp.zeros((W, P), bool)
    h = out["height"].astype(jnp.float32)
    dt = out["time"][:, 1] - out["time"][:, 0]
    r1 = (out["found"][:, 1] & ~out["failed"][:, 1] & ~out["failed"][:, 0] &
          (h[:, 1] < cfg.reflected_max_height_ratio.astype(jnp.float32) * h[:, 0]) &
          (dt > cfg.reflected_min_dt) & (dt < cfg.reflected_max_dt))
    return jnp.zeros((W, P), bool).at[:, 1].set(r1)


class _Knobs:
    """Attribute access to the traced knob dict inside the kernel (cfg.min_beta etc., as in pulsefit.py)."""
    def __init__(self, d):
        self.__dict__.update(d)


def to_flat(dense):
    """Dense [W,P] outputs -> pulsefit-style flat dict (host numpy), stock order (waveform, then sequence)."""
    d = {k: np.asarray(v) for k, v in dense.items()}
    W, P = d["found"].shape
    wf, seq = np.nonzero(d["found"])
    out = {k: d[k][wf, seq] for k in ("pe", "peph", "time", "height", "beta", "chi2", "letime", "failed", "zerondf",
                                      "fit_A", "fit_mu", "fit_b", "ring_time", "ring_height", "ring_beta",
                                      "reflected") if k in d}
    out.update(wf=wf, seq=seq, ped=d["ped"][wf], pedfromdb=d["pedfromdb"][wf],
               wf_near_threshold=d["wf_near_threshold"], window_overflow=d["window_overflow"],
               rounds_exhausted=d["rounds_exhausted"])
    return out
