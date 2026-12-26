"""K3: the CRV detection layer (calibration-from-data plan, stage K3).

Two pieces, both on the generic likelihoods of ``hepsimlib.likelihood.detection``:

**Pulse-efficiency turn-on.** For every expected crossing of a SiPM (a row of ``crv_observations.sipm_rows``) the
forward gives the expected photoelectron count ``mu``, and the data say seen or silent. Integer thresholds in the
digitizer and the pulse finder (zero suppression, peak threshold in ADC, the PE threshold of the selection) are
replaced by one continuous effective threshold per sector, in PE:

    p_seen = (1 - eps) E_{a ~ Normal(a_sector, w)} [P(a, mu)]

with ``P(a, mu)`` the regularized incomplete gamma function (the Poisson tail, exact at integer ``a``; its generative
model is the arrival of the a-th photoelectron), ``w`` a global threshold jitter in PE (gain spread, waveform noise,
excess charge from cross-talk) and ``eps`` a global plateau inefficiency (dead time, channels lost in a readout gap).
Parameters ``theta = (a_1 .. a_S, log w, log eps)``. ``fit_turn_on`` maximises the seen/silent likelihood at a fixed
forward (NumPy, analytic gradient); ``turn_on_nll`` is the same objective for JAX callers (the joint K2 fit adds it
to the charge and time terms and floats the forward with it). A threshold is degenerate with an overall light
scale: at a fixed forward it is the threshold in units of the forward's PE.

**Background remainder.** Off-track and out-of-time pulses per channel are Poisson with
``exposure * (known_rate + background_scale * template_rate)``. ``known_rate`` is the physics: thermal (dark) pulses
above the channel's effective threshold (the dark rate of the SiPM law times the Borel tail of one avalanche, with the
cross-talk of the law) plus afterpulses. ``template_rate`` is the empirical background library's rate on that
channel. ``background_scale`` (>= 0, one per group: sector or global) then carries only what the physics leaves, and
is censored at zero when the physics already explains the counts.

``sample_seen`` and ``sample_background`` draw from exactly these models, for the K7 closure on pseudo-data at known
parameters. Outputs built from detector data are private (no raw KPP numbers in public repos).
"""
import numpy as np

from hepsimlib.likelihood import detection as D

MAX_FIT_THRESHOLD_PE = 60.0
MIN_WIDTH_PE = 0.01
MAX_WIDTH_PE = 10.0
MIN_INEFFICIENCY = 1e-7
MAX_INEFFICIENCY = 0.5


def _xp(*xs):
    if any(type(x).__module__.split(".")[0] in ("jax", "jaxlib") for x in xs):
        import jax.numpy as jnp
        return jnp
    return np


def unpack(theta, nsector):
    """(thresholds [S], width, log_inefficiency) from ``theta = (a_1 .. a_S, log w, log eps)``."""
    xp = _xp(theta)
    theta = xp.asarray(theta)
    return theta[:nsector], xp.exp(theta[nsector]), theta[nsector + 1]


def pack(thresholds_pe, width_pe, inefficiency):
    return np.r_[np.asarray(thresholds_pe, np.float64), np.log(width_pe), np.log(inefficiency)]


def _check_rows(mu, sector, seen, nsector):
    mu = np.asarray(mu)
    sector = np.asarray(sector)
    if mu.shape != sector.shape or np.shape(seen) != mu.shape:
        raise ValueError("mu, sector and seen need one entry per row")
    if sector.dtype.kind not in "iu" or (sector.size and (sector.min() < 0 or sector.max() >= nsector)):
        raise ValueError(f"sector must be integer indices in [0, {nsector})")


def turn_on_nll(theta, mu, sector, seen, nsector, *, grad=False):
    """Total seen/silent NLL of the rows at ``theta``. NumPy or JAX (inferred from ``theta`` and ``mu``);
    ``grad=True`` (NumPy) also returns ``d nll / d theta`` and ``d nll / d mu`` (per row, for chaining into the
    forward). The JAX path cannot check traced inputs: sector indices outside [0, S) are clamped by the gather and
    thresholds far below ``D.MIN_THRESHOLD`` (a + 8 w < it) give NaN; check them on the host first."""
    xp = _xp(theta, mu)
    a, w, le = unpack(theta, nsector)
    sec = xp.asarray(sector)
    if xp is np:
        _check_rows(mu, sector, seen, nsector)
        if not grad:
            return float(D.turn_on_nll(mu, a[sec], seen, width=np.full(np.shape(mu), w),
                                       log_inefficiency=np.full(np.shape(mu), le)).sum())
        nll, g = D.turn_on_nll(mu, a[sec], seen, width=np.full(np.shape(mu), w),
                               log_inefficiency=np.full(np.shape(mu), le), grad=True)
        gt = np.r_[np.bincount(sec, g[:, 1], minlength=nsector), (g[:, 2] * w).sum(), g[:, 3].sum()]
        return float(nll.sum()), gt, g[:, 0]
    if grad:
        raise ValueError("grad=True is the NumPy analytic derivative; use jax.grad with JAX inputs")
    shape = xp.shape(mu)
    return xp.sum(D.turn_on_nll(mu, a[sec], xp.asarray(seen, mu.dtype), width=xp.full(shape, w, mu.dtype),
                                log_inefficiency=xp.full(shape, le, mu.dtype)))


def fit_turn_on(mu, sector, seen, nsector, *, start=None, fix_width=None, fix_inefficiency=None):
    """Maximum-likelihood turn-on at a fixed forward (NumPy, L-BFGS-B with the analytic gradient; the covariance is
    the inverse of the central-difference Hessian of the analytic gradient). ``fix_width`` / ``fix_inefficiency``
    hold those terms at the given values (inside the fit bounds, else ValueError). Sectors without rows keep their
    start threshold and get NaN errors. A parameter that ends on a bound is flagged in ``at_bound`` and treated as
    fixed for the errors: the covariance is the inverse of the Hessian block of the free parameters away from their
    bounds, and a bound parameter's ``sigma`` (and its row and column of ``cov``) is NaN. Seen rows need ``mu > 0``
    (a seen row with no expected light has zero probability: exclude it or add an accidental term upstream).
    Returns a dict: ``theta``, ``threshold_pe``,
    ``width_pe``, ``inefficiency``, ``cov`` (of the free parameters, in theta coordinates), ``sigma`` (per theta
    entry; NaN when fixed or where the Hessian is not positive), ``free``, ``at_bound``, ``nll``, ``success``,
    ``message``."""
    from scipy import optimize
    mu = np.asarray(mu, np.float64)
    sector = np.asarray(sector)
    seen = np.asarray(seen, np.float64)
    _check_rows(mu, sector, seen, nsector)
    if np.any((seen > 0) & ~(mu > 0)):
        raise ValueError(f"{int(np.sum((seen > 0) & ~(mu > 0)))} seen rows have mu <= 0: the turn-on gives them zero "
                         "probability (exclude them, or model accidentals upstream)")
    th0 = pack(np.full(nsector, 4.0), 0.5, 0.01) if start is None else np.asarray(start, np.float64).copy()
    if th0.shape != (nsector + 2,):
        raise ValueError(f"start needs {nsector + 2} entries (thresholds, log width, log inefficiency)")
    bounds_all = ([(D.MIN_THRESHOLD, MAX_FIT_THRESHOLD_PE)] * nsector
                  + [(np.log(MIN_WIDTH_PE), np.log(MAX_WIDTH_PE))]
                  + [(np.log(MIN_INEFFICIENCY), np.log(MAX_INEFFICIENCY))])
    for value, i, name in ((fix_width, nsector, "fix_width"), (fix_inefficiency, nsector + 1, "fix_inefficiency")):
        if value is not None:
            lv = np.log(value) if value > 0 else -np.inf
            if not bounds_all[i][0] - 1e-12 <= lv <= bounds_all[i][1] + 1e-12:
                raise ValueError(f"{name} must lie in [{np.exp(bounds_all[i][0]):g}, {np.exp(bounds_all[i][1]):g}]")
            th0[i] = min(max(lv, bounds_all[i][0]), bounds_all[i][1])
    used = np.bincount(sector, minlength=nsector) > 0
    free = np.r_[used, fix_width is None, fix_inefficiency is None]
    bounds = [bd for bd, f in zip(bounds_all, free) if f]
    lo_all, hi_all = np.array(bounds_all).T
    th0 = np.where(free, np.clip(th0, lo_all, hi_all), th0)      # only a free start is moved inside its bounds

    def full(x):
        th = th0.copy()
        th[free] = x
        return th

    def fg(x):
        nll, g, _ = turn_on_nll(full(x), mu, sector, seen, nsector, grad=True)
        return nll, g[free]

    res = optimize.minimize(fg, th0[free], jac=True, method="L-BFGS-B", bounds=bounds,
                            options=dict(maxiter=500, ftol=1e-13, gtol=1e-8))
    x = res.x
    k = x.size
    lo_f, hi_f = lo_all[free], hi_all[free]
    at_bound = np.zeros(th0.size, bool)
    at_bound[free] = (x <= lo_f + 1e-9 * np.maximum(1, np.abs(lo_f))) | (x >= hi_f - 1e-9 * np.maximum(1, np.abs(hi_f)))
    g0 = fg(x)[1]
    H = np.empty((k, k))
    for i in range(k):        # central differences; one-sided where a step would leave the bounds
        h = 1e-5 * max(1.0, abs(x[i]))
        e = np.zeros(k)
        e[i] = h
        if x[i] - h < lo_f[i]:
            H[i] = (fg(x + e)[1] - g0) / h
        elif x[i] + h > hi_f[i]:
            H[i] = (g0 - fg(x - e)[1]) / h
        else:
            H[i] = (fg(x + e)[1] - fg(x - e)[1]) / (2 * h)
    H = 0.5 * (H + H.T)
    inner = ~at_bound[free]                  # bound parameters are held for the errors (their gradient is not zero)
    cov = np.full((k, k), np.nan)
    if inner.any():
        try:
            cov[np.ix_(inner, inner)] = np.linalg.inv(H[np.ix_(inner, inner)])
        except np.linalg.LinAlgError:
            pass
    sigma = np.full(th0.size, np.nan)
    dg = np.diag(cov)
    with np.errstate(invalid="ignore"):
        sigma[free] = np.where(dg > 0, np.sqrt(np.where(dg > 0, dg, 1.0)), np.nan)
    th = full(x)
    a, w, le = unpack(th, nsector)
    return dict(theta=th, threshold_pe=np.asarray(a), width_pe=float(w), inefficiency=float(np.exp(le)), cov=cov,
                sigma=sigma, free=free, at_bound=at_bound, nll=float(res.fun), success=bool(res.success),
                message=str(res.message))


def turn_on_table(mu, sector, seen, nsector, edges, theta=None):
    """Binned turn-on per sector: rows, seen rows and the observed efficiency per bin of ``mu`` (``edges``), and with
    ``theta`` the model's mean efficiency over the rows of each bin. Arrays ``[S, nbin]``."""
    mu = np.asarray(mu, np.float64)
    sector = np.asarray(sector)
    seen = np.asarray(seen, np.float64)
    _check_rows(mu, sector, seen, nsector)
    nb = len(edges) - 1
    b = np.clip(np.digitize(mu, edges) - 1, 0, nb - 1)
    inside = (mu >= edges[0]) & (mu < edges[-1])
    key = (sector * nb + b)[inside]
    shape = (nsector, nb)
    rows = np.bincount(key, minlength=nsector * nb).reshape(shape)
    hits = np.bincount(key, seen[inside], minlength=nsector * nb).reshape(shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(rows=rows, seen=hits, efficiency=hits / rows)
        if theta is not None:
            a, w, le = unpack(np.asarray(theta, np.float64), nsector)
            p = np.exp(D.turn_on_logs(mu, a[sector], width=np.full(mu.shape, w),
                                      log_inefficiency=np.full(mu.shape, le))[0])
            out["model"] = np.bincount(key, p[inside], minlength=nsector * nb).reshape(shape) / rows
    return out


def sample_seen(rng, mu, sector, theta, nsector):
    """Seen flags drawn from the turn-on model at ``theta`` (plateau loss, then the jittered threshold, held at
    ``MIN_THRESHOLD``, reached by the photoelectron arrivals: ``Gamma(a, 1) <= mu``)."""
    mu = np.asarray(mu, np.float64)
    a, w, le = unpack(np.asarray(theta, np.float64), nsector)
    aj = np.clip(a[np.asarray(sector)] + w * rng.standard_normal(mu.shape), D.MIN_THRESHOLD, D.MAX_THRESHOLD)
    return (rng.random(mu.shape) >= np.exp(le)) & (rng.gamma(aj) <= mu)


# --- background remainder -------------------------------------------------------------------------------------------
def dark_known_rate(dark_rate_per_ns, xt_lambda, threshold_pe, *, afterpulse_rate_per_ns=0.0, kmax=None):
    """Physics rate of out-of-time pulses above the effective threshold per channel (1/ns): thermal pulses times the
    Borel tail of one avalanche with the law's cross-talk, plus afterpulses above threshold (the caller's rate,
    already multiplied by its own detection probability). NumPy or JAX (``kmax`` static for traced thresholds)."""
    xp = _xp(dark_rate_per_ns, xt_lambda, threshold_pe)
    tail = D.log_p_borel_at_least(xt_lambda, threshold_pe, kmax=kmax)
    return dark_rate_per_ns * xp.exp(tail) + afterpulse_rate_per_ns


def fit_background_remainder(counts, exposure_ns, known_rate, template_rate, group=None, **kw):
    """``background_scale`` per group (``group`` [n_channels] integer labels; None = one global scale) by
    ``hepsimlib.likelihood.detection.fit_remainder``: a dict label -> Remainder(scale, censored, lower, upper,
    limit)."""
    arrs = [np.asarray(x, np.float64) for x in (counts, exposure_ns, known_rate, template_rate)]
    n = np.broadcast_shapes(*(x.shape for x in arrs))
    arrs = [np.broadcast_to(x, n) for x in arrs]
    g = np.zeros(n, np.int64) if group is None else np.asarray(group)
    if g.shape != n:
        raise ValueError("group needs one label per channel")
    return {int(lab) if np.issubdtype(type(lab), np.integer) else lab:
            D.fit_remainder(*(x[g == lab] for x in arrs), **kw) for lab in np.unique(g)}


def sample_background(rng, exposure_ns, known_rate, template_rate, scale):
    """Poisson counts per channel at the given remainder ``scale``."""
    lam = np.asarray(exposure_ns, np.float64) * (np.asarray(known_rate, np.float64)
                                                 + scale * np.asarray(template_rate, np.float64))
    return rng.poisson(lam)
