"""CRV SiPM bias scan: per-channel fits of the reduced dark-pulse spectra (objective.biasscan) and the SiPM law.

Stage 1, per run and channel (all channels of a run in one batched device fit, float32 or float64):

- charge spectrum: the area histogram of first pulses in a fit window around the single-PE peak, fitted with the
  Borel cross-talk spectrum ``hepsimlib.likelihood.spectra.spe_spectrum`` (primaries n, gain g, offset q0, noise s0,
  per-cell spread s1, cross-talk branching lam) by bounded Levenberg-Marquardt (``hepsimlib.fit.batched``) on
  Pearson-weighted residuals (weights from the data, then from the model), errors from (J^T W J)^-1;
- dark rate: pulses / (live events x window), the window from the per-FEB pulse-time histogram (the span where the
  rate is above half its median);
- delayed pulses: later pulses in the same digi per first pulse (the in-digi excess over the dark rate times
  ``delayed_window``), a model-light afterpulse/delayed cross-talk observable;
- delay spectrum above the in-digi region: the dark rate from the delay histogram between ``delay_lo`` and dmax
  (exponential slope), a cross-check of the counting rate.

Stage 2 (needs the bias of every run and FEB, in bias-DAC units): per channel the weighted line
``g = s (V - V_bd)`` over runs (V_bd and s with their covariance, in DAC: the DAC-to-volt conversion is not used); per
FEB the laws ``lam = a V_ov + b V_ov^2``, ``rate = r1 V_ov + r2 V_ov^2`` and ``p_delayed = ap V_ov`` over its
channels and runs, V_ov = V - V_bd of each channel. Rows enter only when the fit converged with a positive-definite
Hessian, chi2/ndf is below a cut and n, gain and q0 are off their bounds (stage 1 records a per-parameter bound mask).
``stage2free`` fits the run biases too (a robust weighted rank-2 fit gauged on a nominal step list; the gauge
covariance is part of every absolute error, and runs without a nominal value are flagged as inferred).

    python -m crvfastsim.objective.biasscan_fit stage1 OUT.npz red_*.npz [--dtype float32|float64]
    python -m crvfastsim.objective.biasscan_fit stage2 OUT.json stage1_*.npz --bias bias.csv
    python -m crvfastsim.objective.biasscan_fit stage2free OUT.json stage1_*.npz --nominal steps.csv
    python -m crvfastsim.objective.biasscan_fit compare A.npz B.npz          (float32 vs float64 agreement)

``bias.csv``: ``run,roc,feb,bias_dac`` rows (one per run and FEB; a row with feb = 0 applies to every FEB of the ROC).
"""
import argparse
import csv
import functools
import json
import sys
from collections import defaultdict

import numpy as np

from crvfastsim.objective import biasscan as B

PNAMES = ("n", "gain", "q0", "s0", "s1", "lam", "p_tail", "tail_scale")
PNAMES_NOTAIL = PNAMES[:6]
SAMPLE_NS = 12.5


# ---------------------------------------------------------------- stage 1 helpers (NumPy)
def merge_by_run(reduced):
    """Group reduced shard dicts by raw file (run) and merge each group: {run: merged dict}."""
    groups = defaultdict(list)
    for d in reduced:
        m = json.loads(str(d["meta"]))
        shards = m.get("shards", [m])
        groups[int(shards[0].get("run", -1))].append(d)
    return {r: (B.merge(ds) if len(ds) > 1 else ds[0]) for r, ds in sorted(groups.items())}


def peak_guess(hist, edges, min_area=150.0):
    """Area of the single-PE peak per channel: the mode of the histogram above ``min_area`` (smoothed over 5 bins)."""
    c = 0.5 * (edges[1:] + edges[:-1])
    h = np.asarray(hist, np.float64)
    k = np.ones(5) / 5.0
    sm = np.apply_along_axis(lambda x: np.convolve(x, k, mode="same"), -1, h)
    sm[..., c < min_area] = -1
    return c[np.argmax(sm, axis=-1)]


def fit_windows(g0, edges, lo_frac=0.6, n_pe_hi=4.5):
    """Mask [K, n_bins] of the fit window per channel: [lo_frac g0, n_pe_hi g0] within the edges."""
    c = 0.5 * (edges[1:] + edges[:-1])
    return (c[None, :] >= lo_frac * g0[:, None]) & (c[None, :] <= n_pe_hi * g0[:, None])


def window_length(time_feb, edges, frac=0.5):
    """Readout window per FEB (ns): the span of time bins whose counts exceed ``frac`` x the median of the non-empty
    bins (first to last such bin), 0 for an empty FEB."""
    tf = np.asarray(time_feb, np.float64)
    w = edges[1] - edges[0]
    out = np.zeros(tf.shape[0])
    for i, h in enumerate(tf):
        nz = h[h > 0]
        if len(nz) < 10:
            continue
        on = np.flatnonzero(h > frac * np.median(nz))
        out[i] = (on[-1] - on[0] + 1) * w
    return out


def dark_rate(d, frac=0.5):
    """Counting dark rate per channel (1/ns) and its Poisson error: pulses / (live events of the ROC x window)."""
    L = window_length(d["time_feb"], d["time_edges"], frac)
    feb_idx = (d["roc"] - 1) * B.NFEB + (d["feb"] - 1)
    live = np.asarray(d["n_live"], np.float64)[d["roc"] - 1]
    expo = live * L[feb_idx]
    n = np.asarray(d["n_pulses"], np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(expo > 0, n / expo, np.nan)
        err = np.where(expo > 0, np.sqrt(n) / expo, np.nan)
    return rate, err, L[feb_idx]


def delayed_fraction(d, rate, delayed_window=55.0):
    """Later pulses in the same digi per first pulse, and the same minus the dark-rate expectation
    ``rate x delayed_window`` (the in-digi acceptance width, ns); binomial-like error from the counts."""
    n0 = np.asarray(d["n_pulses0"], np.float64)
    n1 = np.asarray(d["n_pulses"], np.float64) - n0                   # every later pulse, not only those in the area range
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(n0 > 0, n1 / n0, np.nan)
        err = np.where(n0 > 0, np.sqrt(np.maximum(n1, 1.0)) / n0, np.nan)
    return raw, raw - rate * delayed_window, err


def delay_slope_rate(d, delay_lo=125.0):
    """Dark rate from the delay histogram above ``delay_lo``: the maximum-likelihood exponential rate of the delays
    in [delay_lo, dmax) with the starts that had no next pulse below dmax as censored at dmax (per channel)."""
    e = d["delay_edges"]
    c = 0.5 * (e[1:] + e[:-1])
    h = np.asarray(d["delay"], np.float64)
    sel = c >= delay_lo
    k = h[:, sel].sum(-1)                                             # events in the region
    t = (h[:, sel] * (c[sel] - delay_lo)).sum(-1)                     # time beyond delay_lo
    cens = np.asarray(d["n_starts"], np.float64) - h.sum(-1)          # no next pulse below dmax
    tt = t + cens * (e[-1] - delay_lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(tt > 0, k / tt, np.nan)
        err = np.where(tt > 0, np.sqrt(np.maximum(k, 1.0)) / tt, np.nan)
    return r, err


# ---------------------------------------------------------------- stage 1: batched spectrum fit (JAX)
@functools.lru_cache(maxsize=None)
def _compiled_fit(dtype, tail, n_max, lm_iterations, gn_iterations):
    """The jitted two-pass fit (Neyman weights, then Pearson weights from the first pass's model) with the data as
    arguments, so every block of one shape reuses one compilation. Returns (BatchedFit, weighted Jacobian)."""
    import jax
    import jax.numpy as jnp
    from hepsimlib.fit.batched import bounded_lm_jax
    from hepsimlib.likelihood.spectra import spe_spectrum

    def go(data, e_j, m, p0, lo, hi):
        def mu_row(p):
            if tail:
                return spe_spectrum(e_j, p[0], p[1], p[2], p[3], p[4], p[5], n_max=n_max, p_delayed=p[6],
                                    tail_scale=p[7])
            return spe_spectrum(e_j, p[0], p[1], p[2], p[3], p[4], p[5], n_max=n_max)

        jac_row = jax.jacfwd(mu_row)

        def model(p):
            return data - jax.vmap(mu_row)(p), jax.vmap(jac_row)(p)

        def run(p_start, w):
            return bounded_lm_jax(model, p_start, lo, hi, weights=w, lm_iterations=lm_iterations,
                                  gn_iterations=gn_iterations)

        res = run(p0, m / jnp.sqrt(jnp.maximum(data, 1.0)))
        w2 = m / jnp.sqrt(jnp.maximum(jax.vmap(mu_row)(res.params), 1.0))
        res = run(res.params, w2)
        return res, jax.vmap(jac_row)(res.params) * w2[..., None]

    return jax.jit(go)


def fit_area_spectra(hist, edges, dtype="float64", block=256, **kw):
    """:func:`_fit_area_block` over blocks of ``block`` rows (the last one padded with copies of its first row, so
    every block has one shape and compiles once). The batched model and its forward Jacobian scale with the rows fitted
    together; blocks bound the memory (a run of ~1900 channels at once needs several GB) and leave each row's fit
    unchanged. Same returns as :func:`_fit_area_block`."""
    h = np.asarray(hist)
    K = h.shape[0]
    if K <= block:
        return _fit_area_block(h, edges, dtype, **kw)
    parts = []
    for i0 in range(0, K, block):
        hb = h[i0:i0 + block]
        nb = hb.shape[0]
        if nb < block:
            hb = np.concatenate([hb, np.repeat(hb[:1], block - nb, axis=0)])
        r = _fit_area_block(hb, edges, dtype, **kw)
        parts.append({k: v[:nb] for k, v in r.items()})
    return {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]}


def _fit_area_block(hist, edges, dtype="float64", lo_frac=0.6, n_pe_hi=4.5, lm_iterations=80, gn_iterations=8,
                    min_entries=2000, n_max=12, tail=True):
    """Fit every row of ``hist`` [K, n_bins] (area histograms, shared ``edges``) with the Borel spectrum.

    ``tail`` adds the delayed-charge tail of ``spe_spectrum`` (``p_tail``: fraction of pulses with a delayed
    avalanche partly inside the integration; ``tail_scale``: mean charge fraction it adds, in cells, before the
    truncation at one cell). Returns a dict: ``params`` [K, P] (:data:`PNAMES`, or :data:`PNAMES_NOTAIL` without the
    tail), ``errors`` [K, P], ``chi2``, ``ndf``, ``converged``, ``hess_ok``, ``fitted`` (enough entries in the
    window), ``window`` [K, 2], ``bound`` (:func:`bound_mask`) and ``fit_bytes`` (4 or 8: the dtype the fit ran in)."""
    import jax
    import jax.numpy as jnp

    if dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    dt = jnp.float64 if dtype == "float64" else jnp.float32
    h = np.asarray(hist, np.float64)
    edges = np.asarray(edges, np.float64)
    K = h.shape[0]
    g0 = peak_guess(h, edges)
    mask = fit_windows(g0, edges, lo_frac, n_pe_hi)
    nwin = (h * mask).sum(-1)
    fitted = nwin >= min_entries
    tot = np.maximum(h.sum(-1), 1.0)
    p0 = np.stack([tot, g0, np.zeros(K), 0.08 * g0, 0.05 * g0, np.full(K, 0.05)], -1)
    lo = np.stack([0.3 * tot, 0.5 * g0, -0.4 * g0, 0.005 * g0, 0.0 * g0, np.zeros(K)], -1)
    hi = np.stack([3.0 * tot + 10, 1.6 * g0, 0.4 * g0, 0.5 * g0, 0.5 * g0, np.full(K, 0.6)], -1)
    lo[:, 4] = 1e-4 * g0                                              # s1 > 0 (sine map needs hi > lo)
    if tail:
        p0 = np.concatenate([p0, np.tile([0.05, 0.3], (K, 1))], -1)
        lo = np.concatenate([lo, np.tile([0.0, 0.02], (K, 1))], -1)
        hi = np.concatenate([hi, np.tile([0.6, 3.0], (K, 1))], -1)
    npar = p0.shape[1]
    fit = _compiled_fit(dtype, bool(tail), int(n_max), int(lm_iterations), int(gn_iterations))
    res, J = fit(jnp.asarray(h, dt), jnp.asarray(edges, dt), jnp.asarray(mask, dt), jnp.asarray(p0, dt),
                 jnp.asarray(lo, dt), jnp.asarray(hi, dt))
    JTJ = np.asarray(jnp.einsum("kni,knj->kij", J, J), np.float64)
    err = np.full((K, npar), np.nan)
    for k in range(K):
        try:
            err[k] = np.sqrt(np.clip(np.diag(np.linalg.inv(JTJ[k])), 0, None))
        except np.linalg.LinAlgError:
            pass
    ndf = mask.sum(-1) - npar
    par = np.asarray(res.params, np.float64)
    return {"params": par, "errors": err, "chi2": np.asarray(res.chi2, np.float64),
            "ndf": ndf, "converged": np.asarray(res.converged), "hess_ok": np.asarray(res.hess_ok),
            "fitted": fitted, "window": np.stack([lo_frac * g0, n_pe_hi * g0], -1),
            "bound": bound_mask(par, lo, hi), "fit_bytes": np.full(K, np.dtype(res.params.dtype).itemsize, np.int8)}


def bound_mask(params, lo, hi, eps=1e-3):
    """Bit i set where parameter i sits within ``eps`` x (hi - lo) of a bound. The sine map of ``bounded_lm_jax`` has
    zero slope at a bound, so a pinned parameter still reports ``converged`` and a finite error: the mask is the only
    record of it."""
    span = np.asarray(hi, np.float64) - np.asarray(lo, np.float64)
    near = (params - lo < eps * span) | (hi - params < eps * span)
    return (near.astype(np.int64) << np.arange(params.shape[1])).sum(-1)


def _stage1_run(run, d, dtype, **kw):
    """Stage-1 columns of one run (a merged reduced dict)."""
    f = fit_area_spectra(d["area0"], d["area_edges"], dtype, **kw)
    names = PNAMES if f["params"].shape[1] == len(PNAMES) else PNAMES_NOTAIL
    rate, rate_err, L = dark_rate(d)
    draw, dcorr, derr = delayed_fraction(d, rate)
    srate, srate_err = delay_slope_rate(d)
    K = len(d["channel"])
    cols = {"run": np.full(K, run), "channel": d["channel"], "roc": d["roc"], "feb": d["feb"],
            "febch": d["febch"], "bar": d["bar"], "sipm": d["sipm"], "n_pulses": d["n_pulses"],
            "n_live": np.asarray(d["n_live"])[d["roc"] - 1], "window_ns": L,
            "rate": rate, "rate_err": rate_err, "rate_delay": srate, "rate_delay_err": srate_err,
            "p_delayed_raw": draw, "p_delayed": dcorr, "p_delayed_err": derr,
            "chi2": f["chi2"], "ndf": f["ndf"], "converged": f["converged"], "hess_ok": f["hess_ok"],
            "fitted": f["fitted"], "bound": f["bound"], "fit_bytes": f["fit_bytes"],
            "win_lo": f["window"][:, 0], "win_hi": f["window"][:, 1]}
    for i, p in enumerate(names):
        cols[p] = f["params"][:, i]
        cols[p + "_err"] = f["errors"][:, i]
    return {k: np.asarray(v) for k, v in cols.items()}


def _table(parts, dtype, kw, names):
    out = {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]}
    out["meta"] = json.dumps({"dtype": dtype, "params": list(names), **kw})
    return out


def stage1(reduced, dtype="float64", **kw):
    """Stage-1 table (flat arrays over every (run, channel)) from a list of reduced shard dicts."""
    parts = [_stage1_run(run, d, dtype, **kw) for run, d in merge_by_run(reduced).items()]
    return _table(parts, dtype, kw, PNAMES if kw.get("tail", True) else PNAMES_NOTAIL)


def shard_run(path):
    """Run of a reduced shard file, read from its metadata only (np.load reads members lazily)."""
    with np.load(path, allow_pickle=False) as f:
        m = json.loads(str(f["meta"]))
    return int(m.get("shards", [m])[0].get("run", -1))


def stage1_files(paths, dtype="float64", **kw):
    """:func:`stage1` from shard files, loading and merging one run at a time (memory set by the largest run, not by
    the number of shards)."""
    groups = defaultdict(list)
    for p_ in paths:
        groups[shard_run(p_)].append(p_)
    parts = []
    for run in sorted(groups):
        ds = [B.load(p_) for p_ in groups[run]]
        d = B.merge(ds) if len(ds) > 1 else ds[0]
        del ds
        parts.append(_stage1_run(run, d, dtype, **kw))
        print(f"run {run}: {len(groups[run])} shards, {len(d['channel'])} channels", flush=True)
    return _table(parts, dtype, kw, PNAMES if kw.get("tail", True) else PNAMES_NOTAIL)


# ---------------------------------------------------------------- stage 2 (NumPy)
def read_bias(path):
    """{(run, roc, feb): bias_dac}; feb 0 = every FEB of the ROC."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(row for row in f if not row.startswith("#")):
            out[(int(r["run"]), int(r["roc"]), int(r["feb"]))] = float(r["bias_dac"])
    return out


def bias_of(table, run, roc, feb):
    return table.get((run, roc, feb), table.get((run, roc, 0), np.nan))


def wls(X, y, w):
    """Weighted least squares: (beta, covariance) for y ~ X beta with weights w = 1 / sigma^2."""
    A = X.T @ (X * w[:, None])
    beta = np.linalg.solve(A, X.T @ (w * y))
    return beta, np.linalg.inv(A)


BOUND_PARAMS = ("n", "gain", "q0")


def select_rows(t, chi2_max=5.0, bound_params=BOUND_PARAMS):
    """Rows usable for the gain law: fitted, converged *and* with a positive-definite Hessian, a finite positive gain
    error, chi2/ndf below ``chi2_max``, and none of ``bound_params`` at a fit bound (``bound`` bit mask of stage 1;
    a gain pinned at 0.5 or 1.6 x the peak guess is a failed fit that still reports converged)."""
    ok = (np.asarray(t["fitted"], bool) & np.asarray(t["converged"], bool) & np.asarray(t["hess_ok"], bool)
          & np.isfinite(t["gain_err"]) & (t["gain_err"] > 0) & (t["chi2"] / np.maximum(t["ndf"], 1) < chi2_max))
    if "bound" in t:
        bits = sum(1 << PNAMES.index(p) for p in bound_params)
        ok &= (np.asarray(t["bound"], np.int64) & bits) == 0
    return ok


def stage2(t, bias, min_runs=3, chi2_max=5.0):
    """SiPM law from a stage-1 table ``t`` and a bias table (see :func:`read_bias`). Uses the rows of
    :func:`select_rows`. Returns {"channels": [...], "febs": [...]}."""
    V = np.array([bias_of(bias, int(r), int(c), int(f)) for r, c, f in zip(t["run"], t["roc"], t["feb"])])
    ok = select_rows(t, chi2_max) & np.isfinite(V)
    chans, febs = [], defaultdict(list)
    vbd = {}
    for ch in np.unique(t["channel"][ok]):
        s = ok & (t["channel"] == ch)
        if len(np.unique(V[s])) < min_runs:
            continue
        X = np.stack([V[s], np.ones(s.sum())], -1)                     # g = s V - s V_bd
        try:
            (sl, c0), cov = wls(X, t["gain"][s], 1.0 / t["gain_err"][s] ** 2)
        except np.linalg.LinAlgError:
            continue
        if not (np.isfinite(sl) and sl != 0):
            continue
        vb = -c0 / sl
        jac = np.array([c0 / sl ** 2, -1.0 / sl])                     # d V_bd / d (s, c0)
        vb_err = float(np.sqrt(jac @ cov @ jac))
        resid = (t["gain"][s] - X @ np.array([sl, c0])) / t["gain_err"][s]
        i0 = np.flatnonzero(s)[0]
        vbd[int(ch)] = vb
        chans.append({"channel": int(ch), "roc": int(t["roc"][i0]), "feb": int(t["feb"][i0]),
                      "febch": int(t["febch"][i0]), "bar": int(t["bar"][i0]), "sipm": int(t["sipm"][i0]),
                      "n_runs": int(s.sum()), "slope": float(sl), "slope_err": float(np.sqrt(cov[0, 0])),
                      "v_bd_dac": float(vb), "v_bd_dac_err": vb_err,
                      "chi2": float(resid @ resid), "ndf": int(s.sum() - 2)})
    vov = np.array([V[i] - vbd.get(int(ch), np.nan) for i, ch in enumerate(t["channel"])])
    for (roc, feb) in sorted(set(zip(t["roc"][ok].tolist(), t["feb"][ok].tolist()))):
        s = ok & (t["roc"] == roc) & (t["feb"] == feb) & np.isfinite(vov) & (vov > 0)
        if s.sum() < 3:
            continue
        x = vov[s]
        res = {"roc": int(roc), "feb": int(feb), "n": int(s.sum()), "v_ov_range_dac": [float(x.min()), float(x.max())]}
        for name, y, ye, quad in (("lam", t["lam"][s], t["lam_err"][s], True),
                                  ("rate", t["rate"][s], t["rate_err"][s], True),
                                  ("p_delayed", t["p_delayed"][s], t["p_delayed_err"][s], False)):
            g = np.isfinite(y) & np.isfinite(ye) & (ye > 0)
            if g.sum() < 3:
                continue
            X = np.stack([x[g], x[g] ** 2], -1) if quad else x[g][:, None]
            try:
                beta, cov = wls(X, y[g], 1.0 / ye[g] ** 2)
            except np.linalg.LinAlgError:
                continue
            r = (y[g] - X @ beta) / ye[g]
            res[name] = {"coef": beta.tolist(), "err": np.sqrt(np.diag(cov)).tolist(),
                         "chi2": float(r @ r), "ndf": int(g.sum() - len(beta))}
        febs[(roc, feb)] = res
    return {"channels": chans, "febs": list(febs.values()), "units": "bias DAC (DAC-to-volt conversion not used)"}


def rank2_robust(G, W, u0, min_runs=3, n_clip=5.0, clip_rounds=5, n_iter=200, tol=1e-10):
    """Weighted, outlier-robust rank-2 fit ``G[c, r] ~ a_c u_r + b_c`` over the entries with ``W > 0`` (weights
    1 / sigma^2), by alternating weighted least squares from ``u0``: channel lines for fixed u, then u for fixed lines,
    u normalised to mean 0 and rms 1 after each step (the gauge, so u cannot shrink onto flat lines). After each fit,
    entries whose pull exceeds ``n_clip`` robust sigmas (1.4826 x MAD of the inlier pulls) are dropped and the fit is
    redone; channels left with fewer than ``min_runs`` inliers drop out. Returns a dict: u, a, b, inlier mask, the
    robust pull scale, var_u (the run-coordinate variance, scale^2 / sum_c w a_c^2) and the channel mask."""
    obs = W > 0
    inl = obs.copy()
    u = (u0 - u0.mean()) / u0.std()
    scale = 1.0

    def lines(Wi, Gz, u):
        S0, S1, S2 = Wi.sum(1), Wi @ u, Wi @ (u * u)
        T0, T1 = (Wi * Gz).sum(1), (Wi * Gz) @ u
        det = S0 * S2 - S1 * S1
        ok = det > 1e-12 * np.maximum(S0 * S2, 1e-300)
        dd = np.where(ok, det, 1.0)
        return np.where(ok, (S0 * T1 - S1 * T0) / dd, 0.0), np.where(ok, (S2 * T0 - S1 * T1) / dd, 0.0), ok

    for _ in range(clip_rounds + 1):
        ch = inl.sum(1) >= min_runs
        Wi = np.where(inl & ch[:, None], W, 0.0)
        Gz = np.where(inl, G, 0.0)
        for _ in range(n_iter):
            a, b, okc = lines(Wi, Gz, u)
            Wa = Wi * okc[:, None]
            den = (Wa * a[:, None] ** 2).sum(0)
            if np.any(den <= 0):
                raise ValueError("a run has no channel line left in the rank-2 fit")
            un = (Wa * (Gz - b[:, None]) * a[:, None]).sum(0) / den
            un = (un - un.mean()) / un.std()
            if un @ u < 0:
                un = -un
            step = np.max(np.abs(un - u))
            u = un
            if step < tol:
                break
        a, b, okc = lines(Wi, Gz, u)
        ch &= okc
        pull = np.where(obs, (G - (a[:, None] * u[None, :] + b[:, None])) * np.sqrt(W), np.nan)
        pin = pull[inl & ch[:, None]]
        scale = float(1.4826 * np.median(np.abs(pin - np.median(pin))))
        if not scale > 0:
            scale = 1.0
            break
        new = obs & ch[:, None] & (np.abs(np.nan_to_num(pull, nan=np.inf)) <= n_clip * scale)
        if np.array_equal(new, inl):
            break
        inl = new
    Wa = np.where(inl & ch[:, None], W, 0.0)
    var_u = scale ** 2 / (Wa * a[:, None] ** 2).sum(0)
    return {"u": u, "a": a, "b": b, "inlier": inl & ch[:, None], "scale": scale, "var_u": var_u, "channels": ch}


def stage2_free_bias(t, nominal, chi2_max=5.0, min_runs=3, impute_iterations=200, n_clip=5.0):
    """Stage 2 with the bias of every run a fitted nuisance (the run configuration may not record the scan step).

    ``g_rc = s_c (V_r - V_bd,c)`` makes the channels x runs gain matrix rank 2 (span of V and 1). Rows come from
    :func:`select_rows`. A start for the run coordinate u is the leading right singular vector of the
    channel-centred matrix, with missing entries filled by rank-2 imputation; :func:`rank2_robust` then refits it
    with the fit weights, normalised u and 5-sigma outlier rejection. ``nominal`` ({run: bias_dac}, e.g. an ECL or
    DocDB step list) fixes the affine gauge V = A u + C by least squares over the runs it lists; the gauge covariance
    (scaled by the residual variance) goes into every absolute error, and runs without a nominal value (e.g. the ECL
    5456 scan) are flagged ``bias_inferred``: their bias comes only from the channel lines shared with the gauged
    runs. Channel lines are weighted fits in V over the inlier rows. ``v_bd_dac_err_stat`` is the channel's own error
    (V fixed, scaled by the robust pull scale when above 1), ``v_bd_dac_err_gauge`` the gauge part (common to all
    channels: fully correlated), ``v_bd_dac_err`` both in quadrature. Units: bias DAC."""
    ok = select_rows(t, chi2_max)
    runs = np.unique(t["run"][ok])
    chans = np.unique(t["channel"][ok])
    ri = {r: i for i, r in enumerate(runs)}
    ci = {c: i for i, c in enumerate(chans)}
    R = np.array([ri[r] for r in t["run"][ok]], dtype=int)
    C = np.array([ci[c] for c in t["channel"][ok]], dtype=int)
    g, w = t["gain"][ok], 1.0 / t["gain_err"][ok] ** 2
    nom = np.array([nominal.get(int(r), np.nan) for r in runs])
    hasn = np.isfinite(nom)
    if hasn.sum() < 2:
        raise ValueError("need a nominal bias for at least two runs")
    G = np.full((len(chans), len(runs)), np.nan)
    G[C, R] = g
    Wm = np.zeros_like(G)
    Wm[C, R] = w
    have = np.isfinite(G)
    use = have.sum(axis=1) >= min_runs
    if use.sum() < 2:
        raise ValueError(f"need at least two channels with {min_runs} or more selected runs")
    Gu, Hu = G[use], have[use]
    # start: rank-2 imputation (fill, take the leading singular vector, refit every channel's line, refill)
    col = np.array([np.nanmedian(Gu[:, i] - np.nanmean(Gu, axis=1)) for i in range(len(runs))])
    M = np.where(Hu, Gu, np.nanmean(Gu, axis=1, keepdims=True) + col[None, :])
    for _ in range(impute_iterations):
        _, sv, vt = np.linalg.svd(M - M.mean(axis=1, keepdims=True), full_matrices=False)
        X = np.stack([vt[0], np.ones(len(runs))], -1)
        pred = np.empty_like(M)
        for k in range(len(Gu)):
            h = Hu[k]
            pred[k] = X @ np.linalg.lstsq(X[h], Gu[k, h], rcond=None)[0]
        M_new = np.where(Hu, Gu, pred)
        done = np.max(np.abs(M_new - M)) < 1e-6 * max(1.0, np.max(np.abs(M)))
        M = M_new
        if done:
            break
    rr = rank2_robust(np.where(Hu, Gu, 0.0), np.where(Hu, Wm[use], 0.0), vt[0], min_runs=min_runs, n_clip=n_clip)
    u, inl = rr["u"], rr["inlier"]
    # gauge V = A u + C over the runs with a nominal value, with its covariance
    Xg = np.stack([u[hasn], np.ones(hasn.sum())], -1)
    (A, Cg), *_ = np.linalg.lstsq(Xg, nom[hasn], rcond=None)
    resid_n = nom[hasn] - Xg @ np.array([A, Cg])
    dof = int(hasn.sum()) - 2
    s2 = float(resid_n @ resid_n / dof) if dof > 0 else np.nan
    cov_g = s2 * np.linalg.inv(Xg.T @ Xg)
    V = A * u + Cg
    resid = V - nom
    Xr = np.stack([u, np.ones_like(u)], -1)
    V_err_gauge = np.sqrt(np.einsum("ri,ij,rj->r", Xr, cov_g, Xr))
    V_err_rel = np.abs(A) * np.sqrt(rr["var_u"])
    pred = rr["a"][:, None] * u[None, :] + rr["b"][:, None]
    res2 = np.where(inl, Gu - pred, np.nan)
    infl = max(1.0, rr["scale"])
    out_ch = []
    for k, c in enumerate(chans[use]):
        h = inl[k]
        if h.sum() < min_runs:
            continue
        Xc = np.stack([V[h], np.ones(h.sum())], -1)
        try:
            (s_, k_), cov = wls(Xc, Gu[k, h], Wm[use][k, h])
        except np.linalg.LinAlgError:
            continue
        if not (np.isfinite(s_) and s_ != 0 and np.all(np.diag(cov) > 0)):
            continue
        vb = -k_ / s_
        jac = np.array([k_ / s_ ** 2, -1.0 / s_])
        e_stat = infl * float(np.sqrt(jac @ cov @ jac))
        xb = np.array([(vb - Cg) / A, 1.0])
        e_g = float(np.sqrt(xb @ cov_g @ xb))
        i0 = np.flatnonzero(ok)[np.flatnonzero(C == ci[c])[0]]
        out_ch.append({"channel": int(c), "roc": int(t["roc"][i0]), "feb": int(t["feb"][i0]),
                       "febch": int(t["febch"][i0]), "n_runs": int(h.sum()), "n_outliers": int((Hu[k] & ~h).sum()),
                       "slope": float(s_), "slope_err": infl * float(np.sqrt(cov[0, 0])), "v_bd_dac": float(vb),
                       "v_bd_dac_err_stat": e_stat, "v_bd_dac_err_gauge": e_g,
                       "v_bd_dac_err": float(np.hypot(e_stat, e_g))})
    return {"runs": [{"run": int(r), "bias_fit_dac": float(V[i]),
                      "bias_fit_err_dac": float(np.hypot(V_err_gauge[i], V_err_rel[i])),
                      "bias_fit_err_rel_dac": float(V_err_rel[i]),
                      "bias_inferred": not bool(hasn[i]),
                      "bias_nominal_dac": None if not hasn[i] else float(nom[i]),
                      "residual_dac": None if not hasn[i] else float(resid[i]),
                      "rank2_rms_gain": float(np.sqrt(np.nanmean(res2[:, i] ** 2))),
                      "n_channels": int(inl[:, i].sum()), "n_outliers": int((Hu[:, i] & ~inl[:, i]).sum())}
                     for i, r in enumerate(runs)],
            "gauge": {"note": "least-squares affine map V = scale u + offset of the robust rank-2 run coordinate onto "
                              "the nominal list; its covariance (residual variance x (X^T X)^-1) is in every absolute "
                              "error and is common to all channels",
                      "scale": float(A), "offset": float(Cg), "cov": cov_g.tolist(),
                      "rms_residual_dac": float(np.sqrt(np.mean(resid[hasn] ** 2))), "n_nominal_runs": int(hasn.sum()),
                      "singular_value_ratios": (sv[:4] / sv[0]).tolist(), "n_channels_svd": int(rr["channels"].sum()),
                      "pull_scale": rr["scale"], "n_clip": n_clip,
                      "n_outliers": int((Hu & ~inl).sum()), "n_entries": int(Hu.sum())},
            "channels": out_ch,
            "units": "bias DAC (DAC-to-volt conversion unknown; scale and offset fixed by the nominal list)"}


def compare(a, b, keys=("gain", "lam", "q0", "s0", "s1", "p_tail", "tail_scale")):
    """float32 vs float64 agreement of two stage-1 tables on the same rows: max |a - b| / err per parameter."""
    s = a["fitted"] & b["fitted"] & a["converged"] & b["converged"] & a["hess_ok"] & b["hess_ok"]
    out = {}
    for k in (k for k in keys if k in a and k in b):
        e = np.maximum(a[k + "_err"][s], 1e-30)
        z = np.abs(a[k][s] - b[k][s]) / e
        out[k] = {"max_pull": float(np.nanmax(z)) if z.size else None,
                  "median_pull": float(np.nanmedian(z)) if z.size else None}
    out["n_rows"] = int(s.sum())
    return out


def _save(path, d):
    np.savez_compressed(path, **d)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("stage1")
    s1.add_argument("out")
    s1.add_argument("inputs", nargs="+")
    s1.add_argument("--dtype", default="float64", choices=("float32", "float64"))
    s1.add_argument("--lo-frac", type=float, default=0.6)
    s1.add_argument("--n-pe-hi", type=float, default=4.5)
    s1.add_argument("--no-tail", action="store_true", help="Borel + Gaussian only (no delayed-charge tail)")
    s2 = sub.add_parser("stage2")
    s2.add_argument("out")
    s2.add_argument("inputs", nargs="+")
    s2.add_argument("--bias", required=True)
    s3 = sub.add_parser("stage2free", help="stage 2 with every run's bias fitted, gauge = a nominal step list")
    s3.add_argument("out")
    s3.add_argument("inputs", nargs="+")
    s3.add_argument("--nominal", required=True, help="CSV run,bias_dac (an ECL or DocDB step list)")
    s3.add_argument("--chi2-max", type=float, default=5.0, help="row cut on chi2/ndf of the spectrum fit")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "stage1":
        t = stage1_files(a.inputs, a.dtype, lo_frac=a.lo_frac, n_pe_hi=a.n_pe_hi, tail=not a.no_tail)
        _save(a.out, t)
        ok = select_rows(t, np.inf)
        print(f"{len(t['run'])} rows, {int(t['fitted'].sum())} fitted, {int(ok.sum())} converged with a positive "
              f"Hessian and n, gain, q0 off their bounds, median chi2/ndf {np.nanmedian(t['chi2'][ok] / np.maximum(t['ndf'][ok], 1)):.2f}")
    elif a.cmd == "stage2":
        ts = [B.load(p) for p in a.inputs]
        t = {k: np.concatenate([x[k] for x in ts]) for k in ts[0] if k != "meta"}
        res = stage2(t, read_bias(a.bias))
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"{len(res['channels'])} channels, {len(res['febs'])} FEBs")
    elif a.cmd == "stage2free":
        ts = [B.load(p) for p in a.inputs]
        t = {k: np.concatenate([x[k] for x in ts]) for k in ts[0] if k != "meta"}
        with open(a.nominal) as f:
            nominal = {int(r["run"]): float(r["bias_dac"]) for r in csv.DictReader(x for x in f if not x.startswith("#"))}
        res = stage2_free_bias(t, nominal, chi2_max=a.chi2_max)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"{len(res['runs'])} runs, {len(res['channels'])} channels, gauge rms {res['gauge']['rms_residual_dac']:.2f} DAC")
    else:
        print(json.dumps(compare(B.load(a.a), B.load(a.b)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
