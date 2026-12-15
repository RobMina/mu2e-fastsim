"""EX response fit on the expected-mode fastsim (``response.expected``): light yield, attenuation and signal speed of
the light model, and per-SiPM gain and time offset, walk and response widths, with Fisher errors.

The censored crossing likelihood is the one of ``ex_response`` (selected pulse: joint density of log PE and time;
silent: the probability of missing it; exact bivariate-normal miss probability with walk). What changes is the
expected response per crossing: instead of the analytic nominal ``log(pe_per_mm x path) - distance / attenuation``
with linear corrections ``alpha x distance`` / ``beta x distance``, the expected-mode chain (lookup-table optics, SiPM
saturation and cross-talk) evaluated on the crossing's chord through the bar, as a function of the light-model
parameters ``phi = (log photon-yield scale, log attenuation ratio, log speed ratio)`` (relative to the configuration;
the ratios as ``ResponseConfig.atten_ratio`` / ``speed_ratio``, one value for the fitted bars)::

    m    = log E[PE](phi) + g[c]
    mu_q = m [- sigma_q^2(m) / 2 with jensen],   sigma_q^2(m) = sigma_0^2 + excess / exp(m)
    mu_t = E[arrival time](phi) + o[c]

Gauss-Newton: per outer iteration the forward and its Jacobian in phi (``jax.jacfwd``, float64, matmul precision
highest) linearize the predictors, the censored likelihood is maximised in the linearized parameters (attenuation and
speed steps, widths, walk, excess noise, g, o: the ``ex_response`` optimizer and Hessian assembly, generalised to
per-row coefficients), and phi takes the step. The photon-yield scale is degenerate with the mean log gain: it is
solved by a fixed point that moves the mean of g into the yield (gauge: mean g = 0), so the reported light yield
carries the mean-gain error. At convergence (steps below ``tol`` standard errors) the covariance is the inverse of the
observed information of the linearized problem (Gauss-Newton Fisher errors). A fit that does not converge in
``max_outer`` iterations, or whose inner fit stops above ``ex_response.MAX_SCALED_GRADIENT``, raises.

``jensen=True`` (default) matches the log-normal mean: the data's log PE scatters about ``m - sigma_q^2 / 2`` when
E[PE] is the mean of the PE (the expected chain's output). The correction is part of the row model (its width
parameters and m enter through it), so the likelihood, its gradient and the Fisher errors carry its dependence on
sigma_0, the excess noise and the light model; ``jensen=False`` puts mu_q at m.

``reml=True`` (default) adds the Cox-Reid adjustment for the per-channel gains and offsets, 1/2 log det of their
information (approximated per channel by its seen rows), to the NLL. They are incidental parameters with a handful of
crossings each, so the unadjusted widths come out low by about (channels / seen rows) in relative variance; with the
mean match that bias moves the mean log gain and so the light yield (in closure toys drawn from a fit to one KPP run
the unadjusted yield pulled about -2 sigma). The adjusted likelihood is also the one the Fisher errors come from.
``ex_response`` (the analytic surrogate) is not adjusted: its widths stay low by the same relative amount, without
an effect on its light yield (no mean match there).

The light yield's error is the mean-gain error over the mean of d log E[PE] / d log yield (``J_yield``): exact when
the SiPMs do not saturate (J_yield = 1), approximate under uneven saturation, where the yield is not exactly
degenerate with the mean gain. The reported attenuation and speed are those of the first fitted bar's base ratio and
propagation table (the fitted bars share one step in phi); ``model_inv_attenuation_per_mm`` is a pooled, unweighted
slope of log E[PE] on distance (no per-channel intercepts, chord lengths not divided out): a diagnostic, not the
surrogate's profiled slope.

Inputs: an ``ex_observations`` NPZ (with the chord columns), the geometry, the response and SiPM configurations, the
lookup tables and the photon map. Each crossing's chord becomes one muon step (momentum ``p_mu``, mean dE/dx in
polystyrene x path, straight at ``beta c`` about the association's track time); the measured PE also carries the
Landau spread of the deposit, which the widths absorb.

Candidate output only: no conditions are written.
"""

import argparse
import json

import numpy as np
from hepsimlib.fit.fisher import mean_gauge_matrix

from . import ex_response as XR

SCHEMA = "mu2e-crv-ex-expected-v1"
C_MM_NS = 299.792458
MUON_PDG = 13
NOMINAL_P_MU = 1000.0          # MeV/c: the field-off KPP lines carry no momentum
PHI = ("log_photon_yield_scale", "log_atten_ratio", "log_speed_ratio")
NP = 2                         # linearized light-model steps in the inner fit: attenuation, speed
INNER = ("log_atten_ratio", "log_speed_ratio", "log_sigma_log_pe", "log_sigma_time_ns", "walk_ns_per_log_pe",
         "excess_noise")
NG = NP + 4
MIN_PE = 1e-3                  # a crossing with less expected light has no log-PE prediction: not fitted


# ---------------------------------------------------------------------------------------------------------------
# Forward

def chord_steps(obs, rows, p_mu=NOMINAL_P_MU):
    """One muon step per (crossing, bar) of the observation ``rows`` (indices): a pandas DataFrame in the fastsim step
    layout, the pdg codes, and the crossing per step (the expected response's event)."""
    import pandas as pd
    from ..design.optics import dedx_polystyrene
    from ..response.photons import particle_props
    cross = np.asarray(obs["crossing"]).astype(np.int64)[rows]
    bar = np.asarray(obs["channel"]).astype(np.int64)[rows] // 4
    key, first = np.unique(np.c_[cross, bar], axis=0, return_index=True)
    i = np.asarray(rows)[first]
    a, b = np.asarray(obs["chord_in_mm"], float)[i], np.asarray(obs["chord_out_mm"], float)[i]
    d = b - a
    length = np.linalg.norm(d, axis=1)
    if np.any(~np.isfinite(length)) or np.any(length <= 0):
        raise ValueError("observations need finite chords (ex_observations with chord_in_mm / chord_out_mm)")
    u = d / length[:, None]
    mass = float(particle_props(np.array([MUON_PDG]))[0][0])
    beta = p_mu / np.hypot(p_mu, mass)
    half_t = 0.5 * length / (beta * C_MM_NS)
    tc = np.asarray(obs["track_time_ns"], float)[i]
    dedx = float(dedx_polystyrene(p_mu))
    steps = pd.DataFrame(dict(bar=key[:, 1], x0=a[:, 0], y0=a[:, 1], z0=a[:, 2], x1=b[:, 0], y1=b[:, 1], z1=b[:, 2],
                              px0=p_mu * u[:, 0], py0=p_mu * u[:, 1], pz0=p_mu * u[:, 2], p1=np.full(len(i), p_mu),
                              t0=tc - half_t, t1=tc + half_t, edep=dedx * length, len=length))
    return steps, np.full(len(i), MUON_PDG), key[:, 0]


class ExpectedForward:
    """The expected-mode response of EX observation rows as a function of phi (``PHI``, relative to the
    configuration): ``value(phi)`` -> [n, 2] (log expected PE, expected mean time) per row of ``rows`` (observation
    indices), ``jacobian(phi)`` -> [n, 2, 3]. Both jitted with phi traced (one compile).

    ``cfg``: ResponseConfig; ``scfg``: SiPMConfig; ``tables``: {name: LookupTable}; ``pmap``: photon map;
    ``deviation`` [n_channels] (default zero); ``bars``: the bars whose ratios phi scales (default those the rows
    touch); ``dtype``: float64 for fits, float32 for agreement checks."""

    def __init__(self, obs, rows, geom, cfg, scfg, tables, pmap, *, deviation=None, bars=None, p_mu=NOMINAL_P_MU,
                 dtype="float64", interpolation="linear", n_classes=32, grid_ns=None):
        import jax
        import jax.numpy as jnp
        from ..response import expected as EXP
        self.rows = np.asarray(rows)
        steps, pdg, crossing = chord_steps(obs, self.rows, p_mu)
        er = EXP.build_rows(steps, pdg, geom, cfg, tables, event=crossing)
        kw = {} if grid_ns is None else dict(grid_ns=grid_ns)
        self.response = EXP.ExpectedResponse(er, tables, pmap, scfg, dtype=dtype, interpolation=interpolation,
                                             n_classes=n_classes, **kw)
        self.dtype = np.dtype(dtype)
        dev = np.zeros(4 * geom.nbars) if deviation is None else np.asarray(deviation, float)
        self.base = EXP.params_from_config(cfg, scfg, geom, dev)
        # observation row -> slot (crossing, channel)
        key = np.c_[np.asarray(obs["crossing"]).astype(np.int64)[self.rows],
                    np.asarray(obs["channel"]).astype(np.int64)[self.rows]]
        slots = er.slots
        order = np.lexsort(slots.T[::-1])
        s_sorted = slots[order]
        pos = np.searchsorted(s_sorted[:, 0] * (4 * geom.nbars) + s_sorted[:, 1], key[:, 0] * (4 * geom.nbars)
                              + key[:, 1])
        pos = np.clip(pos, 0, len(order) - 1)
        hit = np.all(s_sorted[pos] == key, axis=1)
        self.slot = np.where(hit, order[pos], -1)
        self.bars = np.unique(key[:, 1] // 4) if bars is None else np.asarray(bars)
        mask = np.zeros(geom.nbars, bool)
        mask[self.bars] = True
        self.propagation = er.propagation
        dt = self.dtype
        base = tuple(jnp.asarray(v, dt) for v in self.base)
        m = jnp.asarray(mask)
        slot = jnp.asarray(np.maximum(self.slot, 0))
        miss = jnp.asarray(self.slot < 0)
        resp = self.response

        def params(phi):
            phi = jnp.asarray(phi, dt)
            p = EXP.ExpectedParams(*base)
            return p._replace(photon_yield_scale=p.photon_yield_scale * jnp.exp(phi[0]),
                              atten_ratio=jnp.where(m, p.atten_ratio * jnp.exp(phi[1]), p.atten_ratio),
                              speed_ratio=jnp.where(m, p.speed_ratio * jnp.exp(phi[2]), p.speed_ratio))

        def value(phi):
            with jax.default_matmul_precision("highest"):
                out = resp._evaluate(tuple(params(phi)), resp._fixed, resp.rows.t_ref)
            pe, tm = out["pe"][slot], out["time"][slot]
            pe = jnp.where(miss, 0.0, pe)
            return jnp.stack([jnp.log(jnp.maximum(pe, jnp.finfo(dt).tiny)), tm], 1), pe

        self._value = jax.jit(value)
        self._jac = jax.jit(jax.jacfwd(lambda phi: value(phi)[0]))
        self._params = params

    def value(self, phi):
        """([n, 2] log expected PE and expected time, [n] expected PE) at phi."""
        f, pe = self._value(np.asarray(phi, self.dtype))
        return np.asarray(f, np.float64), np.asarray(pe, np.float64)

    def jacobian(self, phi):
        return np.asarray(self._jac(np.asarray(phi, self.dtype)), np.float64)

    def parameters(self, phi):
        """The ExpectedParams at phi (NumPy)."""
        return type(self.base)(*(np.asarray(v, np.float64) for v in self._params(np.asarray(phi, self.dtype))))


# ---------------------------------------------------------------------------------------------------------------
# Linearized censored fit (ex_response's likelihood; per-row coefficients of the global parameters)

def _coef(J):
    """C [n, 6 row predictors, NG globals]: the linearized steps act on (mu_q, mu_t) through J [n, 2, NP]; the
    widths, walk and excess noise act on their own predictor."""
    n = len(J)
    C = np.zeros((n, XR.NG, NG))
    C[:, 0:2, :NP] = J
    for j in range(4):
        C[:, 2 + j, NP + j] = 1.0
    return C


def _eta(theta, d, nchan):
    g, o = theta[NG:NG + nchan], theta[NG + nchan:]
    step = np.einsum("npk,k->np", d["C"][:, :2, :NP], theta[:NP])
    n = len(d["q0"])
    return np.column_stack([d["q0"] + step[:, 0] + g[d["index"]], d["t0"] + step[:, 1] + o[d["index"]],
                            *(np.full(n, v) for v in theta[NP:NG])])


def _rows(eta, d, ref):
    """Per-crossing NLL terms and their gradient in the row predictors (m, mu_t, log sigma_0, log sigma_t, walk,
    excess): ``ex_response._rows`` with the log-normal mean match mu_q = m - sigma_q^2(m) / 2 when ``d["jensen"]``,
    plus the Cox-Reid adjustment for the per-channel gains and offsets when ``d["reml_w"]`` is set
    (:func:`_reml_weights`)."""
    terms, grad = _rows_unadjusted(eta, d, ref)
    w = d.get("reml_w")
    if w is None:
        return terms, grad
    # + 1/2 log det j_c per channel, j_c ~ (seen rows) x Sigma^-1 with det Sigma = sigma_q^2 sigma_t^2 (the walk
    # shears time on log PE and leaves the determinant): -w (log sigma_q + log sigma_t) per seen row
    m, _, ls0, lst, _, excess = eta.T
    lsq, v = XR._charge_width(m, ls0, excess)
    em = np.exp(-m)
    grad = grad.copy()
    grad[:, 0] += w * excess * em / (2 * v)
    grad[:, 2] -= w * np.exp(2 * ls0) / v
    grad[:, 3] -= w
    grad[:, 5] -= w * em / (2 * v)
    return terms - w * (lsq + lst), grad


def _reml_weights(d, nchan):
    """Per-row weights of the Cox-Reid adjustment: 1 / (seen rows of the channel) on seen rows, 0 elsewhere, so each
    channel with a seen pulse contributes one -(log sigma_q + log sigma_t). The per-channel gain and offset are
    incidental parameters (a handful of crossings each); without the adjustment the widths come out low by about
    (channels / seen rows) in relative variance (Neyman-Scott), and with the log-normal mean match that bias moves
    the mean log gain, hence the light yield. For uncensored Gaussian rows it is REML; for censored rows the
    information on the gain is approximated by the seen rows' (its width dependence is the same to leading order)."""
    seen = np.asarray(d["seen"], bool)
    n = np.bincount(d["index"][seen], minlength=nchan)
    return np.where(seen, 1.0 / np.maximum(n[d["index"]], 1), 0.0)


def _rows_unadjusted(eta, d, ref):
    if not d["jensen"]:
        return XR._rows(eta, d, ref)
    m, mu_t, ls0, lst, walk, excess = eta.T
    lsq, v = XR._charge_width(m, ls0, excess)
    terms, g = XR._core(m - 0.5 * v, mu_t, lsq, lst, walk, d, ref)
    em = np.exp(-m)
    e0 = np.exp(2 * ls0)
    # dv/dm = -excess e^-m, dv/dls0 = 2 e0, dv/dexcess = e^-m; d mu_q = -dv / 2, d lsq = dv / (2 v)
    grad = np.column_stack([g[:, 0] * (1 + 0.5 * excess * em) - g[:, 2] * excess * em / (2 * v), g[:, 1],
                            -g[:, 0] * e0 + g[:, 2] * e0 / v, g[:, 3], g[:, 4],
                            -0.5 * g[:, 0] * em + g[:, 2] * em / (2 * v)])
    return terms, grad


def _row_hessian(eta, d, ref, free_eta):
    """Per-crossing Hessian in the row predictors: central differences of :func:`_rows`' analytic gradient (the
    steps of ``ex_response._row_hessian``)."""
    n = len(eta)
    st = np.exp(eta[0, 3])
    h = 1e-5 * np.array([1., st, 1., 1., st, 1.])
    hess = np.zeros((n, XR.NG, XR.NG))
    for k in np.flatnonzero(free_eta):
        step = np.zeros(XR.NG)
        step[k] = h[k]
        hess[:, :, k] = (_rows(eta + step, d, ref)[1] - _rows(eta - step, d, ref)[1]) / (2 * h[k])
    hess = 0.5 * (hess + hess.transpose(0, 2, 1))
    return hess * np.outer(free_eta, free_eta)


def _nll(theta, d, nchan, ref):
    terms, geta = _rows(_eta(theta, d, nchan), d, ref)
    return terms, np.r_[np.einsum("npk,np->k", d["C"], geta), np.bincount(d["index"], geta[:, 0], minlength=nchan),
                        np.bincount(d["index"], geta[:, 1], minlength=nchan)]


def _hessian(theta, d, nchan, ref, free_global):
    free_eta = np.r_[True, True, np.asarray(free_global[NP:], bool)]
    hr = _row_hessian(_eta(theta, d, nchan), d, ref, free_eta)
    C, idx = d["C"], d["index"]
    P = NG + 2 * nchan
    H = np.zeros((P, P))
    ch_ = np.einsum("npk,npq->nkq", C, hr)                     # C^T hr per row
    H[:NG, :NG] = np.einsum("nkq,nql->kl", ch_, C)
    for k in range(NG):
        H[k, NG:NG + nchan] = np.bincount(idx, ch_[:, k, 0], minlength=nchan)
        H[k, NG + nchan:] = np.bincount(idx, ch_[:, k, 1], minlength=nchan)
    H[NG:, :NG] = H[:NG, NG:].T
    c = np.arange(nchan)
    H[NG + c, NG + c] = np.bincount(idx, hr[:, 0, 0], minlength=nchan)
    H[NG + nchan + c, NG + nchan + c] = np.bincount(idx, hr[:, 1, 1], minlength=nchan)
    H[NG + c, NG + nchan + c] = H[NG + nchan + c, NG + c] = np.bincount(idx, hr[:, 0, 1], minlength=nchan)
    return H


def _limits(theta, d, nchan):
    mu_q = _eta(theta, d, nchan)[:, 0]
    sq_max = float(np.exp(XR._charge_width(mu_q, theta[NP], theta[NP + 3])[0]).max())
    walk_max = 0.9 * XR.MAX_CORRELATION / np.sqrt(1 - XR.MAX_CORRELATION ** 2) * np.exp(theta[NP + 1]) / sq_max
    return {NP: (-7., 3.), NP + 1: (-7., 3.), NP + 2: (-walk_max, walk_max), NP + 3: (0., 20.)}


def _inner(theta, free, d, nchan, ref):
    """Minimize the linearized censored NLL (ex_response._optimize + newton_polish on the generalized design)."""
    from hepsimlib.fit.optimize import lbfgsb, newton_polish
    H0 = _hessian(theta, d, nchan, ref, free[:NG])
    diag = np.diag(H0)[free]
    scale = 1 / np.sqrt(np.where(np.isfinite(diag) & (diag > 0), diag, 1.))

    def value_and_grad(t):
        terms, grad = _nll(t, d, nchan, ref)
        return terms.sum(), grad

    limits = _limits(theta, d, nchan)
    theta, result, at_bound = lbfgsb(value_and_grad, theta, free, scale, limits=limits, snap=(NP + 2, NP + 3),
                                     snap_tol=1e-3, options={"maxiter": 3000, "ftol": 1e-15, "gtol": 1e-7,
                                                             "maxcor": 30})
    free = free.copy()
    for k in at_bound:
        free[k] = False
    theta, pinned = newton_polish(lambda t: _nll(t, d, nchan, ref)[0].sum(), lambda t: _nll(t, d, nchan, ref)[1],
                                  lambda t, f: _hessian(t, d, nchan, ref, f[:NG]), theta, free,
                                  {k: limits[k] for k in (NP + 2, NP + 3)})
    for k in pinned:
        free[k] = False
    terms, grad = _nll(theta, d, nchan, ref)
    # gradient in units of one sigma, from the curvature at the returned point: the start's can be non-positive (a
    # two-sided time window makes a censored channel's offset non-convex away from the optimum)
    h1 = np.diag(_hessian(theta, d, nchan, ref, free[:NG]))
    s1 = 1 / np.sqrt(np.where(np.isfinite(h1) & (h1 > 0), h1, 1.))
    gnorm = float(np.max(np.abs(grad[free] * s1[free]))) if free.any() else 0.
    return theta, free, sorted(set(at_bound) | set(pinned)), dict(message=str(result.message), nit=int(result.nit),
                                                                  max_scaled_gradient=gnorm)


# ---------------------------------------------------------------------------------------------------------------
# Fit

def fit(obs, forward, *, jensen=True, reml=True, walk=True, excess_noise="fit", max_outer=15, tol=1e-3):
    """Fit the expected-mode EX response to the eligible observation rows of ``forward`` (``ExpectedForward`` built on
    them). Returns a candidate report (dict): ``phi`` and the physical photon-yield scale, attenuation and speed ratios
    of the fitted bars with Fisher errors and their covariance, the nuisance parameters in ``ex_response``'s gauge,
    the convergence record, and the expected-model attenuation slope at the fit (``model_inv_attenuation_per_mm``,
    comparable with the surrogate's ``1 / attenuation + delta_attenuation``).

    ``jensen``: log-normal mean match in the row model; ``reml``: Cox-Reid adjustment for the per-channel gains and
    offsets (see the module docstring); ``walk``: fit the time walk; ``excess_noise``: "fit" or a fixed value.
    """
    rows = forward.rows
    obs_rows = {k: np.asarray(v)[rows] for k, v in obs.items() if np.ndim(v) and len(v) == len(obs["channel"])}
    phi = np.zeros(3)
    f, pe = forward.value(phi)
    usable = obs_rows["eligible"] & (forward.slot >= 0) & (pe > MIN_PE)
    obs_rows["eligible"] = usable
    obs_rows["seen"] = obs_rows["seen"] & usable
    channels, d = XR._design(obs_rows, None)
    d["jensen"] = bool(jensen)
    nchan = len(channels)
    if reml:
        d["reml_w"] = _reml_weights(d, nchan)
    keep = np.flatnonzero(usable)
    ref = float(np.median(d["lpe"][d["seen"]]))

    def linearize(phi):
        f, pe = forward.value(phi)
        J = forward.jacobian(phi)
        d["q0"] = f[keep, 0]
        d["t0"] = f[keep, 1]
        d["C"] = _coef(J[keep][:, :, 1:])
        d["J_yield"] = J[keep][:, 0, 0]
        return pe[keep]

    linearize(phi)
    # start: ex_response's positive-only solution on the expected columns (its linear slopes dropped)
    t0_, _ = XR._positive_only_theta(d, nchan)
    theta = np.r_[0., 0., t0_[2:4], 0., 0., t0_[XR.NG:]]
    fit_excess = isinstance(excess_noise, str)
    if fit_excess:
        if excess_noise != "fit":
            raise ValueError('excess_noise must be "fit" or a number')
        theta[NP + 3] = 0.5
        theta[NP] = 0.5 * np.log(max(np.exp(2 * theta[NP]) - 0.5 * np.exp(-ref), 0.09 * np.exp(2 * theta[NP])))
    else:
        theta[NP + 3] = float(excess_noise)
    free = np.ones(len(theta), bool)
    free[NP + 3] = fit_excess
    free[NP + 2] = False
    history = []
    theta, _, _, _ = _inner(theta, free, d, nchan, ref)          # no walk first (as ex_response)
    free[NP + 2] = walk
    converged = False
    for it in range(max_outer):
        theta, free_now, at_bound, info = _inner(theta, free, d, nchan, ref)
        if info["max_scaled_gradient"] > XR.MAX_SCALED_GRADIENT:
            raise RuntimeError(f"expected-mode EX fit: the inner fit stopped at a scaled gradient of "
                               f"{info['max_scaled_gradient']:.3g} (> {XR.MAX_SCALED_GRADIENT}) in outer iteration {it}")
        H = _hessian(theta, d, nchan, ref, free_now[:NG])
        cov = XR._covariance(H, free_now)
        step = theta[:NP].copy()
        gm = float(theta[NG:NG + nchan].mean())
        jy = float(np.mean(d["J_yield"]))
        dy = gm / jy if jy > 0 else 0.
        if cov is not None:
            T = mean_gauge_matrix(NG, nchan, 2)
            c = T @ cov @ T.T
            se = np.sqrt(np.clip(np.diag(c), 0, None))
            se_steps, se_gm = se[:NP], se[NG]
        else:
            se_steps, se_gm = np.full(NP, np.nan), np.nan
        pulls = np.r_[np.abs(step) / np.where(se_steps > 0, se_steps, np.inf), abs(gm) / (se_gm if se_gm > 0 else np.inf)]
        history.append(dict(iteration=it, phi=phi.tolist(), step=step.tolist(), mean_log_gain=gm,
                            max_step_over_error=float(np.nanmax(pulls)), inner=info))
        if it and np.all(np.isfinite(pulls)) and np.nanmax(pulls) < tol:
            converged = True
            break
        phi = phi + np.r_[dy, step]
        theta[:NP] = 0.
        theta[NG:NG + nchan] -= gm
        linearize(phi)
    if cov is None:
        raise RuntimeError("expected-mode EX fit: the Hessian is not positive definite")
    if not converged:
        last = history[-1]["max_step_over_error"]
        raise RuntimeError(f"expected-mode EX fit: not converged in {max_outer} outer iterations (last step "
                           f"{last:.3g} standard errors, tol {tol})")
    return _report(phi, theta, cov, free_now, at_bound, channels, ref, d, forward, history, converged, jensen, reml,
                   n_eligible=len(keep), n_seen=int(d["seen"].sum()), n_dropped=int((~usable).sum()))


def _report(phi, theta, cov, free, at_bound, channels, ref, d, forward, history, converged, jensen, reml, **counts):
    nchan = len(channels)
    T = mean_gauge_matrix(NG, nchan, 2)
    c = T @ cov @ T.T
    se = np.sqrt(np.clip(np.diag(c), 0, None))
    jy = float(np.mean(d["J_yield"]))
    # log yield error: the mean log gain moved into the yield (1 / mean d log E[PE] / d log yield)
    se_phi = np.r_[se[NG] / jy, se[:NP]]
    idx = [NG, 0, 1]
    cphi = c[np.ix_(idx, idx)] * np.outer([1 / jy, 1, 1], [1 / jy, 1, 1])
    p = forward.parameters(phi)
    bars = forward.bars
    ra, rv = p.atten_ratio[bars], p.speed_ratio[bars]
    props = {k: v for k, v in forward.propagation.items()}
    _, inv_v, att = next(iter(props.values()))
    # expected-model attenuation slope at the fit: pooled, unweighted least squares of log E[PE] (no Jensen, no
    # per-channel intercepts, chord length not divided out) on distance: a diagnostic
    x = d["x"] * 1000
    A = np.c_[np.ones_like(x), x]
    slope = float(np.linalg.lstsq(A, d["q0"], rcond=None)[0][1])
    ls0, lst, walk, excess = theta[NP:NG]
    g, o = theta[NG:NG + nchan], theta[NG + nchan:]
    return dict(
        schema=SCHEMA, candidate_only=True, converged=bool(converged), outer_iterations=len(history),
        jensen=bool(jensen), reml=bool(reml), interpolation=forward.response.interpolation, dtype=str(forward.dtype),
        phi=dict(zip(PHI, map(float, phi))), phi_errors=dict(zip(PHI, map(float, se_phi))),
        phi_covariance=cphi.tolist(),
        photon_yield_scale=float(p.photon_yield_scale), photon_yield_scale_error=float(p.photon_yield_scale * se_phi[0]),
        atten_ratio=float(ra[0]), atten_ratio_error=float(ra[0] * se_phi[1]),
        speed_ratio=float(rv[0]), speed_ratio_error=float(rv[0] * se_phi[2]),
        table_attenuation_mm=float(att), attenuation_length_mm=float(ra[0] * att),
        attenuation_length_error_mm=float(ra[0] * att * se_phi[1]),
        signal_speed_mm_ns=float(rv[0] / inv_v), signal_speed_error_mm_ns=float(rv[0] / inv_v * se_phi[2]),
        model_inv_attenuation_per_mm=-slope,
        fitted_bars=[int(b) for b in bars], channel=[int(ch) for ch in channels],
        sigma_log_pe=float(np.exp(ls0)), sigma_time_ns=float(np.exp(lst)), walk_ns_per_log_pe=float(walk),
        excess_noise=float(excess), log_pe_ref=float(ref),
        log_scale=float(g.mean()), log_gain=(g - g.mean()).tolist(), time_zero_ns=float(o.mean()),
        time_offset_ns=(o - o.mean()).tolist(),
        errors=dict(sigma_log_pe=float(se[NP] * np.exp(ls0)), sigma_time_ns=float(se[NP + 1] * np.exp(lst)),
                    walk_ns_per_log_pe=float(se[NP + 2]), excess_noise=float(se[NP + 3]),
                    log_gain=se[NG + 1:NG + 1 + nchan].tolist(), time_zero_ns=float(se[NG + 1 + nchan]),
                    time_offset_ns=se[NG + 2 + nchan:].tolist()),
        held=[INNER[k] for k in at_bound if k < NG], history=history, **counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("observations", help="ex_observations NPZ (with chord columns)")
    parser.add_argument("counters", help="extracted geometry counters file")
    parser.add_argument("out", help="candidate JSON (not a conditions file)")
    parser.add_argument("--config", help="response configuration JSON (default: the nominal one)")
    parser.add_argument("--p-mu", type=float, default=NOMINAL_P_MU, help="muon momentum for dE/dx and beta [MeV/c]")
    parser.add_argument("--interpolation", default="linear", choices=("linear", "nearest"))
    parser.add_argument("--no-jensen", action="store_true", help="mu_q at log E[PE] (no log-normal mean match)")
    parser.add_argument("--no-reml", action="store_true",
                        help="no Cox-Reid adjustment for the per-channel gains and offsets (widths biased low)")
    parser.add_argument("--no-walk", action="store_true")
    parser.add_argument("--excess-noise", default="fit")
    args = parser.parse_args(argv)
    import jax
    jax.config.update("jax_enable_x64", True)
    from .. import geometry, response_config
    from ..response import photons as PH
    from ..response import sipm
    geom = geometry.from_offline_config(geometry.find_counters(args.counters))
    chain = response_config.build(response_config.parse(args.config))
    tables = PH.load_tables(chain.response)
    with np.load(args.observations, allow_pickle=False) as data:
        obs = {k: data[k] for k in data.files}
    rows = np.flatnonzero(obs["eligible"])
    fwd = ExpectedForward(obs, rows, geom, chain.response, chain.sipm, tables, sipm.photon_map(), p_mu=args.p_mu,
                          interpolation=args.interpolation)
    excess = args.excess_noise if args.excess_noise == "fit" else float(args.excess_noise)
    out = fit(obs, fwd, jensen=not args.no_jensen, reml=not args.no_reml, walk=not args.no_walk, excess_noise=excess)
    with open(args.out, "w") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
