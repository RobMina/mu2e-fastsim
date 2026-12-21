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
channels and runs, V_ov = V - V_bd of each channel.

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
    n1 = np.asarray(d["area1"], np.float64).sum(-1)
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
    window) and ``window`` [K, 2]."""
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
    return {"params": np.asarray(res.params, np.float64), "errors": err, "chi2": np.asarray(res.chi2, np.float64),
            "ndf": ndf, "converged": np.asarray(res.converged), "hess_ok": np.asarray(res.hess_ok),
            "fitted": fitted, "window": np.stack([lo_frac * g0, n_pe_hi * g0], -1)}


def stage1(reduced, dtype="float64", **kw):
    """Stage-1 table (flat arrays over every (run, channel)) from a list of reduced shard dicts."""
    rows = defaultdict(list)
    for run, d in merge_by_run(reduced).items():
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
                "fitted": f["fitted"], "win_lo": f["window"][:, 0], "win_hi": f["window"][:, 1]}
        for i, p in enumerate(names):
            cols[p] = f["params"][:, i]
            cols[p + "_err"] = f["errors"][:, i]
        for k, v in cols.items():
            rows[k].append(np.asarray(v))
    out = {k: np.concatenate(v) for k, v in rows.items()}
    out["meta"] = json.dumps({"dtype": dtype, **{k: v for k, v in kw.items()}})
    return out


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


def stage2(t, bias, min_runs=3, chi2_max=5.0):
    """SiPM law from a stage-1 table ``t`` and a bias table (see :func:`read_bias`). Uses fitted, converged rows with
    chi2/ndf below ``chi2_max``. Returns {"channels": [...], "febs": [...]}."""
    V = np.array([bias_of(bias, int(r), int(c), int(f)) for r, c, f in zip(t["run"], t["roc"], t["feb"])])
    ok = (t["fitted"] & t["converged"] & np.isfinite(V) & np.isfinite(t["gain_err"]) & (t["gain_err"] > 0)
          & (t["chi2"] / np.maximum(t["ndf"], 1) < chi2_max))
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


def stage2_free_bias(t, nominal, chi2_max=5.0, min_runs=3, require_converged=True, impute_iterations=200):
    """Stage 2 with the bias of every run a fitted nuisance (the run configuration may not record the scan step).

    ``g_rc = s_c (V_r - V_bd,c)`` makes the channels x runs gain matrix rank 2 (span of V and 1), so after centring
    each channel over the runs, the leading right singular vector is V up to an affine map. That map is fixed by
    ``nominal`` ({run: bias_dac}, e.g. an ECL or DocDB step list) with a least-squares fit over the runs that have a
    nominal value. Channels with at least ``min_runs`` selected runs enter; their missing runs are filled by rank-2
    imputation (refit the singular vector and each channel's line, refill, repeat). Each channel's line is then a
    weighted fit in that scale. The estimate is direct (no iteration), so it cannot collapse onto flat lines the way
    an alternating fit with a refitted gauge does. Returns the per-run fitted bias, the nominal one and the residual,
    the gauge map, the rank-2 residual per run and the per-channel lines (bias DAC)."""
    ok = (t["fitted"] & (t["converged"] if require_converged else t["hess_ok"]) & np.isfinite(t["gain_err"])
          & (t["gain_err"] > 0) & (t["chi2"] / np.maximum(t["ndf"], 1) < chi2_max))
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
    have = np.isfinite(G)
    use = have.sum(axis=1) >= min_runs
    if use.sum() < 2:
        raise ValueError(f"need at least two channels with {min_runs} or more selected runs")
    Gu, Hu = G[use], have[use]
    # missing entries: rank-2 imputation (fill, take the leading singular vector, refit every channel's line, refill)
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
    v = vt[0]
    a, b = np.polyfit(v[hasn], nom[hasn], 1)
    V = a * v + b
    resid = V - nom
    X = np.stack([V, np.ones_like(V)], -1)
    rank2 = np.where(Hu, Gu - (X @ np.linalg.lstsq(X, M.T, rcond=None)[0]).T, np.nan)
    out_ch = []
    for c in chans:
        s = C == ci[c]
        if len(np.unique(R[s])) < min_runs:
            continue
        Xc = np.stack([V[R[s]], np.ones(s.sum())], -1)
        try:
            (s_, k_), cov = wls(Xc, g[s], w[s])
        except np.linalg.LinAlgError:
            continue
        if not (np.isfinite(s_) and s_ != 0 and np.all(np.diag(cov) > 0)):
            continue
        jac = np.array([k_ / s_ ** 2, -1.0 / s_])
        i0 = np.flatnonzero(ok)[np.flatnonzero(s)[0]]
        out_ch.append({"channel": int(c), "roc": int(t["roc"][i0]), "feb": int(t["feb"][i0]),
                       "febch": int(t["febch"][i0]), "n_runs": int(s.sum()), "slope": float(s_),
                       "slope_err": float(np.sqrt(cov[0, 0])), "v_bd_dac": float(-k_ / s_),
                       "v_bd_dac_err": float(np.sqrt(jac @ cov @ jac))})
    return {"runs": [{"run": int(r), "bias_fit_dac": float(V[i]),
                      "bias_nominal_dac": None if not hasn[i] else float(nom[i]),
                      "residual_dac": None if not hasn[i] else float(resid[i]),
                      "rank2_rms_gain": float(np.sqrt(np.nanmean(rank2[:, i] ** 2))), "n_channels": int(Hu[:, i].sum())} for i, r in enumerate(runs)],
            "gauge": {"note": "least-squares affine map of the leading singular vector onto the nominal list",
                      "scale": float(a), "offset": float(b), "rms_residual_dac": float(np.sqrt(np.mean(resid[hasn] ** 2))),
                      "singular_value_ratios": (sv[:4] / sv[0]).tolist(), "n_channels_svd": int(use.sum())},
            "channels": out_ch, "units": "bias DAC (scale and offset fixed by the nominal list)"}


def compare(a, b, keys=("gain", "lam", "q0", "s0", "s1", "p_tail", "tail_scale")):
    """float32 vs float64 agreement of two stage-1 tables on the same rows: max |a - b| / err per parameter."""
    s = a["fitted"] & b["fitted"] & a["converged"] & b["converged"]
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
    s3.add_argument("--all-fitted", action="store_true",
                    help="use every fitted row with a positive-definite Hessian, not only converged ones")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "stage1":
        t = stage1([B.load(p) for p in a.inputs], a.dtype, lo_frac=a.lo_frac, n_pe_hi=a.n_pe_hi,
                   tail=not a.no_tail)
        _save(a.out, t)
        ok = t["fitted"] & t["converged"]
        print(f"{len(t['run'])} rows, {int(t['fitted'].sum())} fitted, {int(ok.sum())} converged, "
              f"median chi2/ndf {np.nanmedian(t['chi2'][ok] / np.maximum(t['ndf'][ok], 1)):.2f}")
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
        res = stage2_free_bias(t, nominal, chi2_max=a.chi2_max, require_converged=not a.all_fitted)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"{len(res['runs'])} runs, {len(res['channels'])} channels, gauge rms {res['gauge']['rms_residual_dac']:.2f} DAC")
    else:
        print(json.dumps(compare(B.load(a.a), B.load(a.b)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
