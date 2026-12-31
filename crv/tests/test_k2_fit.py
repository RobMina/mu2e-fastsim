"""K2 fit driver (``k2_fit``): the row likelihood and its gradient, the expected information, the gauges and the
degenerate T1 combination, closure on a synthetic linearised problem in float32 and float64, and the K7 closure through
the real forward on the synthetic layer (slow)."""
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.likelihood.censored")
jax.config.update("jax_enable_x64", True)

from crvfastsim.objective import k2_fit as F  # noqa: E402
from crvfastsim.objective import k2_forecast as K  # noqa: E402

NOM = K.Nominal()
T1 = K.TOP_SECTORS.index("T1")


def _problem(seed=0, n_per=260, mods=("EX0", "EX1", "T10", "T11"), per_mod=6, t1_flat=False):
    """Synthetic linearised rows: ``per_mod`` channels per module, ``n_per`` rows per channel, random derivatives in
    the geometry and the module's attenuation and speed; T1 rows carry a reflected fraction. ``t1_flat``: the T1 rows'
    attenuation derivative is one constant (exactly degenerate with the T1 yield)."""
    rng = np.random.default_rng(seed)
    chans, mod_of = [], []
    for k, m in enumerate(mods):
        for j in range(per_mod):
            chans.append(1000 * k + j)
            mod_of.append(K.TOP_MODULES.index(m))
    layout = F.Layout(np.array(chans), np.array([K.TOP_SECTORS.index(K.TOP_MODULES[k][:2]) for k in mod_of]))
    ci = np.repeat(np.arange(layout.nc), n_per)
    module = np.array(mod_of)[ci]
    sector = np.array([K.TOP_SECTORS.index(K.TOP_MODULES[k][:2]) for k in module])
    n = len(ci)
    Dq = np.zeros((n, F.NGR + 2))                   # the row module's geometry columns (GEO_COLS), atten, speed
    Dt = np.zeros((n, F.NGR + 2))
    Dq[:, :F.NGR] = rng.normal(0, 0.05, (n, F.NGR))
    Dt[:, :F.NGR] = rng.normal(0, 0.05, (n, F.NGR))
    Dq[:, F.NGR] = rng.uniform(-0.6, 0.6, n)        # log attenuation: position dependent
    Dt[:, F.NGR + 1] = rng.uniform(-3, 3, n)        # log speed: distance dependent
    refl = np.where(sector == T1, rng.uniform(0.1, 0.4, n), 0.0)
    if t1_flat:
        Dq[sector == T1, F.NGR] = 0.3
        Dt[sector == T1, F.NGR] = 0.0
    q = rng.uniform(2.3, 4.5, n)
    t = rng.uniform(0, 30, n)
    prob = F.Problem(ci, sector, module, q, t, Dq, Dt, refl, np.zeros(n, bool), np.full(n, np.nan),
                     np.full(n, np.nan), t - NOM.window_ns, t + NOM.window_ns, np.full(n, np.log(NOM.threshold_pe)),
                     F.Reference())
    return prob, layout


def _relinearize(prob0):
    """make_problem for the synthetic rows: exactly linear in the linearised globals, so a new reference only moves
    q and t along the derivatives."""
    def make(ref):
        dg = F.row_geometry(ref.theta, prob0.module)
        dq = np.einsum("nk,nk->n", prob0.Dq[:, :F.NGR], dg) + prob0.Dq[:, F.NGR] * ref.log_atten[prob0.module] \
            + prob0.Dq[:, F.NGR + 1] * ref.log_speed[prob0.module]
        dt = np.einsum("nk,nk->n", prob0.Dt[:, :F.NGR], dg) + prob0.Dt[:, F.NGR] * ref.log_atten[prob0.module] \
            + prob0.Dt[:, F.NGR + 1] * ref.log_speed[prob0.module]
        return prob0._replace(q=prob0.q + dq, t=prob0.t + dt, ref=ref)
    return make


def _geometry_prior(sigma=0.5, slope=None):
    """Independent Gaussian priors on the geometry (``sigma``); ``slope``: a separate width for the slope scales
    e_x, e_z (fractions)."""
    names = K.geometry_names()
    w = np.array([slope if slope is not None and n in ("e_x", "e_z") else sigma for n in names], float)
    return F.Prior(names, np.diag(1.0 / w ** 2), np.zeros(len(names)))


TRUTH = {"EX0.log_atten": 0.06, "T10.log_atten": -0.04, "EX1.log_speed": 0.03, "T10.log_reflector": 0.15,
         "log_sigma_log_pe": np.log(0.28), "excess_noise": 1.2, "log_sigma_time": np.log(1.8), "walk": 0.7,
         "EX.log_threshold": 0.05, "T1.log_threshold": -0.04, "EX.az": 0.2, "T1.wy": 0.3}


def _truth(layout, seed=1):
    return F.truth_vector(layout, NOM, TRUTH, 0.1, 0.5, np.random.default_rng(seed))


def test_names_and_maps():
    assert len(F.GLOBALS) == F.P and len(set(F.GLOBALS)) == F.P
    assert F.NL == F.NGR + 10 and F.LOC[F.NGR + 7] == "log_threshold" and F.NGR == 11
    for k, m in enumerate(K.TOP_MODULES):
        cols = F.MODULE_MAP[k]
        assert [F.GLOBALS[i] for i in cols[:F.NGR]] == (
            [f"{m[:2]}.{p}" for p in K.POSE] + ["e_x", "e_z"] + [f"{m}.{d}" for d in K.MODULE_DOF])
        assert F.GLOBALS[cols[F.NGR]] == f"{m}.log_atten"
        assert F.GLOBALS[cols[F.NGR + 7]] == f"{m[:2]}.log_threshold"
        assert (cols[F.NGR + 2] >= 0) == (m in F.T1_MODULES)


def test_to_local_compresses_and_refuses_foreign_geometry():
    rng = np.random.default_rng(0)
    mod = np.array([0, 4, 6])
    D = np.zeros((3, F.G + 2))
    for j, k in enumerate(mod):
        D[j, F.GEO_COLS[k]] = rng.normal(size=F.NGR)
    D[:, F.G:] = rng.normal(size=(3, 2))
    out = F.to_local(D, mod)
    assert out.shape == (3, F.NGR + 2)
    for j, k in enumerate(mod):
        np.testing.assert_array_equal(out[j, :F.NGR], D[j, F.GEO_COLS[k]])
    np.testing.assert_array_equal(out[:, F.NGR:], D[:, F.G:])
    assert F.as_local(out, mod) is out
    D[0, F.GEO_COLS[6][0]] = 1.0                    # a T2 pose derivative on an EX row
    with pytest.raises(ValueError, match="another module"):
        F.to_local(D, mod)


def test_clip_fraction():
    hw = np.full(6, 25.0)
    w = np.array([0.0, 21.9, 25.0, 27.9, 40.0, 24.8])             # off the kinks at w = hw -+ r
    r = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 0.0])
    f, d = F.clip_fraction(w, r, hw)
    np.testing.assert_allclose(f[:4], [1.0, 1.0, 0.5, 0.1 / 6])
    np.testing.assert_allclose(d[:4], [0.0, 0.0, -1 / 6, -1 / 6])
    assert f[4] == F.F_MIN and d[4] == 0.0
    np.testing.assert_allclose(f[5], (25.0 - 24.8 + F.R_MIN_MM) / (2 * F.R_MIN_MM))     # the half-extent floor
    eps = 1e-6
    fp, _ = F.clip_fraction(w + eps, r, hw)
    fm, _ = F.clip_fraction(w - eps, r, hw)
    np.testing.assert_allclose(d[[0, 1, 2, 3, 5]], ((fp - fm) / (2 * eps))[[0, 1, 2, 3, 5]], atol=1e-6)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_floor_unlit_keeps_the_row_model_finite(dtype):
    """``floor_unlit`` on a jobs dict: a job without light (log 0 comes back as about -708 in float64 and -87 in
    float32, as for real lines grazing a bar corner in the marginal's offset nodes) is floored at Q_UNLIT with zero
    derivatives and zero exact-length terms; lit jobs are untouched; the excess-noise term is finite at the floor.
    (The helper only: the floor's effect on a closure is checked on real lines, not here.)"""
    q = np.array([4.2, -708.4 if dtype == "float64" else -87.3, -3.0, -700.0], dtype)
    one = dict(Dq=np.ones((4, F.NGR + 2), dtype), dqb=np.ones(4, dtype), kq=np.ones(4, dtype),
               bq=np.ones((4, 2), dtype), bt=np.ones((4, 2), dtype))
    out = dict(q=q.copy(), t=np.arange(4, dtype=dtype), **{k: v.copy() for k, v in one.items()})
    F.floor_unlit(out)
    np.testing.assert_array_equal(out["q"], np.array([4.2, F.Q_UNLIT, -3.0, F.Q_UNLIT], dtype))
    for k in one:
        assert not out[k][[1, 3]].any(), k
        np.testing.assert_array_equal(out[k][[0, 2]], 1)
    np.testing.assert_array_equal(out["t"], np.arange(4))
    with np.errstate(over="raise", invalid="raise"):
        m = out["q"].astype(np.float64)
        v = 0.12 ** 2 + 0.3 * np.exp(-m)               # the excess-noise term of predictors
        assert np.all(np.isfinite(m - 0.5 * v)) and np.all(np.isfinite(0.5 * np.log(v)))
    empty = dict(q=np.zeros(0), Dq=np.zeros((0, F.NGR + 2)), dqb=np.zeros(0))
    assert F.floor_unlit(empty)["q"].shape == (0,)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gradient_matches_finite_differences(dtype):
    prob, layout = _problem(n_per=40)
    xt = _truth(layout)
    prob = F.sample(prob, layout, xt, NOM, np.random.default_rng(3))
    x = xt + np.random.default_rng(4).normal(0, 0.02, layout.n)
    f0, g, _ = F.evaluate(prob, layout, x, NOM, dtype=dtype, prior=_geometry_prior())
    rng = np.random.default_rng(5)
    idx = np.r_[[F.GI[n] for n in TRUTH], F.P + rng.integers(0, layout.nc, 3), F.P + layout.nc + rng.integers(0, 3, 3)]
    h = 1e-5 if dtype == "float64" else 3e-3
    rtol = 1e-5 if dtype == "float64" else 5e-2
    for i in idx:
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fd = (F.evaluate(prob, layout, xp, NOM, dtype=dtype, prior=_geometry_prior())[0]
              - F.evaluate(prob, layout, xm, NOM, dtype=dtype, prior=_geometry_prior())[0]) / (2 * h)
        tol = rtol * max(1.0, abs(g[i])) if dtype == "float64" else rtol * max(5.0, abs(g[i]))
        assert abs(fd - g[i]) < tol, (layout.names()[i], fd, g[i])


def test_threshold_likelihood_reduces_to_censored_at_tau_zero():
    """At tau = 0 the detection-outcome correction vanishes: the row NLL is the plain censored NLL."""
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection, censored_nll
    prob, layout = _problem(n_per=30)
    x = _truth(layout)
    x[F.I_THRESHOLD] = 0.0
    prob = F.sample(prob, layout, x, NOM, np.random.default_rng(8))
    pr = F.predictors(prob, layout, x)
    v, _ = F.row_nll(prob, pr, NOM)
    ref = censored_nll(CrossingPrediction(pr["mu_q"], pr["mu_t"], pr["lsq"], pr["lst"], pr["walk"], NOM.log_pe_ref),
                       Selection(pr["lthr"], prob.lo, prob.hi), prob.seen, prob.logq, prob.tobs)
    np.testing.assert_allclose(v, ref, rtol=1e-10, atol=1e-10)
    assert prob.seen.any() and (~prob.seen).any()


@pytest.mark.parametrize("tau", [0.0, 0.25])
def test_expected_information_is_the_score_covariance(tau):
    """The chained detection information equals the covariance of the score over pseudo-data at the truth (and the
    score has mean zero), at tau = 0 (``censored_information``) and away from it."""
    prob, layout = _problem(n_per=25, per_mod=3)
    x = _truth(layout)
    x[F.I_THRESHOLD] = 0.0
    x[F.GI["EX.log_threshold"]] = tau
    x[F.GI["T1.log_threshold"]] = -0.8 * tau
    _, _, H = F.evaluate(prob, layout, x, NOM, info=True)
    rng = np.random.default_rng(9)
    S = []
    for _ in range(400):
        p = F.sample(prob, layout, x, NOM, rng)
        S.append(F.evaluate(p, layout, x, NOM)[1])
    S = np.array(S)
    idx = [F.GI[n] for n in ("EX0.log_atten", "T10.log_reflector", "log_sigma_log_pe", "excess_noise", "walk",
                             "log_sigma_time", "EX.log_threshold")] + [F.P, F.P + layout.nc]
    emp = np.cov(S[:, idx].T)
    d = np.sqrt(np.diag(H)[idx])
    np.testing.assert_allclose(np.diag(emp) / d ** 2, 1.0, atol=0.2)
    assert np.all(np.abs(S[:, idx].mean(0)) < 4 * d / np.sqrt(len(S)))
    corr_e, corr_h = emp / np.outer(d, d), H[np.ix_(idx, idx)] / np.outer(d, d)
    np.testing.assert_allclose(corr_e, corr_h, atol=0.2)


@pytest.mark.parametrize("tau", [0.2, -0.15])
def test_detection_information_matches_quadrature(tau):
    """One row near threshold: ``detection_information`` equals E[s s^T] of the row likelihood's score in the six
    predictors, by 2D Gauss-Legendre quadrature over the seen region (log q >= thr0, t in the window) plus the
    silent outcome."""
    from types import SimpleNamespace
    lthr0 = np.log(NOM.threshold_pe)
    pr1 = dict(mu_q=np.array([lthr0 + 0.3]), mu_t=np.array([12.0]), lsq=np.array([np.log(0.45)]),
               lst=np.array([np.log(1.6)]), walk=np.array([0.7]), lthr=np.array([lthr0 + tau]))
    lo, hi = 2.0, 22.0
    gq, wq = np.polynomial.legendre.leggauss(160)
    gt, wt = np.polynomial.legendre.leggauss(160)
    qa, qb = lthr0, pr1["mu_q"][0] + 9 * 0.45
    LQ = 0.5 * (qb - qa) * gq + 0.5 * (qb + qa)
    TT = 0.5 * (hi - lo) * gt + 0.5 * (hi + lo)
    lq, tt = (a.ravel() for a in np.meshgrid(LQ, TT, indexing="ij"))
    w = np.outer(0.5 * (qb - qa) * wq, 0.5 * (hi - lo) * wt).ravel()
    n = len(lq) + 1
    rows = SimpleNamespace(seen=np.r_[np.ones(n - 1, bool), False], logq=np.r_[lq, np.nan], tobs=np.r_[tt, np.nan],
                           lthr0=np.full(n, lthr0), lo=np.full(n, lo), hi=np.full(n, hi))
    pr = {k: np.repeat(v, n) for k, v in pr1.items()}
    v, g = F.row_nll(rows, pr, NOM)
    p = np.r_[w * np.exp(-v[:-1]), np.exp(-v[-1])]
    np.testing.assert_allclose(p.sum(), 1.0, atol=1e-8)                 # the outcomes' probabilities
    I_q = np.einsum("n,ni,nj->ij", p, g, g)
    I = F.detection_information(pr1, NOM.log_pe_ref, np.array([lo]), np.array([hi]), np.array([lthr0]))[0]
    np.testing.assert_allclose(I, I_q, atol=1e-6 * np.abs(I_q).max(), rtol=1e-5)


@pytest.mark.parametrize("tau", [0.2, -0.15])
def test_detection_information_of_unlit_rows_is_small(tau):
    """Rows far below the threshold (the moved chord leaves the bar: P(seen) rounds to zero) at a moved threshold:
    their information is finite and negligible (``k2_fit.PS_MIN``)."""
    lthr0 = np.log(NOM.threshold_pe)
    d = np.array([3.0, 6.0, 8.0, 12.0, 20.0, 40.0])                    # log PE below the threshold
    n = len(d)
    pr = dict(mu_q=lthr0 - d, mu_t=np.full(n, 12.0), lsq=np.full(n, np.log(0.45)), lst=np.full(n, np.log(1.6)),
              walk=np.full(n, 0.7), lthr=np.full(n, lthr0 + tau))
    I = F.detection_information(pr, NOM.log_pe_ref, np.full(n, 2.0), np.full(n, 22.0), np.full(n, lthr0))
    assert np.all(np.isfinite(I))
    assert np.abs(I[1:]).max() < 1e-6                                 # P(seen) < 1e-20 there
    assert np.abs(I[0]).max() < 0.1


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_detection_information_on_the_device_matches_numpy(dtype):
    """``detection_information(dtype=...)`` (``censored_information`` and the miss gradients jitted on the JAX device)
    equals the NumPy float64 one with the same P(seen) floor, at the selection threshold and at a moved one (tau: the
    Bernoulli combination, moved either way), on rows from far below to far above the threshold; scalar ``lo``/
    ``hi``/``lthr0``, one row and no rows give the same shapes; ``InfoAccumulator`` carries the dtype."""
    rng = np.random.default_rng(9)
    lthr0 = np.log(NOM.threshold_pe)
    n = 300
    pr = dict(mu_q=lthr0 + rng.uniform(-6.0, 4.0, n), mu_t=rng.uniform(5.0, 20.0, n),
              lsq=np.log(rng.uniform(0.25, 0.6, n)), lst=np.log(rng.uniform(1.0, 2.5, n)), walk=rng.uniform(0.4, 1.0, n))
    lo, hi, l0 = np.full(n, 2.0), np.full(n, 22.0), np.full(n, lthr0)
    atol = 1e-9 if dtype == "float64" else 3e-4
    floor = max(F.PS_MIN, 64 * float(np.finfo(np.dtype(dtype)).eps))  # the device's P(seen) floor, as row_nll's
    for tau in (0.0, 0.15, -0.15):
        p = dict(pr, lthr=l0 + tau)
        ref = F.detection_information(p, NOM.log_pe_ref, lo, hi, l0, ps_min=floor)
        got = F.detection_information(p, NOM.log_pe_ref, lo, hi, l0, dtype=dtype)
        assert got.shape == ref.shape and np.all(np.isfinite(got))
        scale = np.sqrt(np.outer(np.diag(ref.sum(0)), np.diag(ref.sum(0)))) / n
        np.testing.assert_allclose(got / scale, ref / scale, atol=atol)
        scalar = F.detection_information(p, NOM.log_pe_ref, 2.0, 22.0, lthr0, dtype=dtype)
        np.testing.assert_allclose(scalar, got, rtol=0, atol=0)              # the same rows and jit shape
        for m in (1, 0):
            q = {k: v[:m] for k, v in p.items()}
            one = F.detection_information(q, NOM.log_pe_ref, 2.0, 22.0, lthr0, dtype=dtype)
            assert one.shape == (m, 6, 6) == F.detection_information(q, NOM.log_pe_ref, 2.0, 22.0, lthr0).shape
            np.testing.assert_allclose(one, got[:m], rtol=0,                   # another jit shape: last bits
                                       atol=(1e-12 if dtype == "float64" else 1e-5) * np.abs(got[:m]).max(initial=1.0))
    assert F.InfoAccumulator(F.Layout(np.arange(3), np.zeros(3, np.int64)), dtype).dtype == dtype


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_seen_row_far_below_threshold_is_bounded(dtype):
    """A seen pulse on a row the moved chord leaves unlit (P(seen) rounds to zero at thr0 and thr): its NLL stays the
    plain density (it once gained log(tiny) = -708 there, which the marginal fit followed to thresholds of -5)."""
    from types import SimpleNamespace
    lthr0 = np.log(NOM.threshold_pe)
    n = 3
    pr = dict(mu_q=np.array([-130.0, -40.0, lthr0 + 1.0]), mu_t=np.full(n, 80.0), lsq=np.full(n, np.log(15.8)),
              lst=np.full(n, np.log(1.9)), walk=np.full(n, 0.7), lthr=np.full(n, lthr0 - 0.8))
    pr["lsq"][2] = np.log(0.4)
    rows = SimpleNamespace(seen=np.ones(n, bool), logq=np.full(n, 4.5), tobs=np.full(n, 79.0), lthr0=np.full(n, lthr0),
                           lo=np.full(n, 70.0), hi=np.full(n, 90.0))
    v, g = F.row_nll(rows, pr, NOM, dtype)
    assert np.all(np.isfinite(v)) and np.all(np.isfinite(g))
    z = (4.5 - pr["mu_q"]) / np.exp(pr["lsq"])
    plain = 0.5 * z ** 2 + pr["lsq"] + pr["lst"]                       # the density alone, up to constants
    assert np.all(v[:2] > plain[:2])


def _fit(prob, layout, nom=NOM, dtype="float64", **kw):
    x0 = F.start_vector(layout, nom)
    return F.fit_problem_rows(_relinearize(prob), layout, x0, nom, dtype=dtype, prior=_geometry_prior(),
                              log=lambda *_: None, **kw)


@pytest.fixture(scope="module")
def closure_fits():
    prob, layout = _problem(seed=11)
    xt = _truth(layout, seed=12)
    data = F.sample(_relinearize(prob)(F.Reference.of(xt)), layout, xt, NOM, np.random.default_rng(13))
    data = data._replace(q=prob.q, t=prob.t, ref=F.Reference())        # the fit starts at the nominal reference
    return xt, layout, {dt: _fit(data, layout, dtype=dt) for dt in ("float64", "float32")}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_closure_on_linearised_rows(closure_fits, dtype):
    xt, layout, fits = closure_fits
    res = fits[dtype]
    assert res["converged"] and res["n_outer"] <= 4
    p = F.pulls(res, xt, layout)
    assert all(abs(v) < 4 for v in p["pulls"].values()), p["pulls"]
    for k in ("pulls_e", "pulls_o"):
        assert p[k]["max_abs"] < 4.5 and abs(p[k]["mean"]) < 0.5 and 0.6 < p[k]["rms"] < 1.4, (k, p[k])
    # the T1 block: one direction held, the rest constrained
    assert res["t1"]["n_held"] == 1 and len(res["t1"]["eigenvalues"]) == 6


def test_float32_agrees_with_float64(closure_fits):
    _, _, fits = closure_fits
    a, b = fits["float64"], fits["float32"]
    sig = np.sqrt(np.clip(np.diag(a["cov"]), 0, None))
    m = sig > 0
    assert np.max(np.abs(a["x"] - b["x"])[m] / sig[m]) < 0.05
    np.testing.assert_allclose(np.sqrt(np.diag(b["cov"]))[m], sig[m], rtol=2e-2)


def test_gauges_hold_module_sums_and_empty_parameters():
    prob, layout = _problem(seed=21, n_per=60, per_mod=3)
    xt = _truth(layout, seed=22)
    data = F.sample(prob, layout, xt, NOM, np.random.default_rng(23))
    res = _fit(data, layout, t1_null=0)
    x = res["x"]
    for s in K.TOP_SECTORS:
        for dof in K.MODULE_DOF:
            mods = [m for m in K.TOP_MODULES if m.startswith(s)]
            assert abs(sum(x[F.GI[f"{m}.{dof}"]] for m in mods)) < 1e-9
    # T2 has no rows: its modules' attenuation, speed and threshold stay at the start with zero error
    sig = np.sqrt(np.clip(np.diag(res["cov"]), 0, None))
    held = F.held_mask(res["V"], layout.n)
    for n in ("T20.log_atten", "T21.log_speed", "T2.log_threshold"):
        i = F.GI[n]
        assert abs(x[i]) < 1e-12 and sig[i] < 1e-6 and held[i]
    assert not held[F.GI["T10.log_reflector"]] and not held[F.GI["EX0.log_atten"]]
    rep = F.report(dict(res, layout=layout), NOM)
    json.dumps(rep, allow_nan=True, default=float)                   # as the CLI writes it (T1 rows: t1_block nulls)
    assert rep["globals"]["T2.log_threshold"]["held"] and "sigma" in rep["globals"]["EX0.log_atten"]
    assert set(rep["sectors"]) == {"EX", "T1"} and rep["sectors"]["EX"]["yield_mean_e"]["sigma"] > 0


def test_held_subspace_keeps_every_direction():
    """``_orth`` keeps the whole span when held units make later directions dependent: with the geometry held (unit
    vectors), the per-sector translation sums depend on them, and a T1-like direction given after them (attenuation
    and threshold parts) must still lie in the held subspace; duplicated units are kept once."""
    layout = F.Layout(np.arange(8), np.zeros(8, np.int64))
    n = layout.n
    units = [F._unit(n, i) for i in range(F.G)]
    sums = []
    for s_ in K.TOP_SECTORS:
        for dof in K.MODULE_DOF:
            v = np.zeros(n)
            v[[F.GI[f"{m}.{dof}"] for m in K.TOP_MODULES if m.startswith(s_)]] = 1.0
            sums.append(v / np.linalg.norm(v))
    null = np.zeros(n)
    null[[F.GI["T10.log_atten"], F.GI["T11.log_atten"], F.GI["T1.log_threshold"]]] = [0.6, -0.5, 0.3]
    null /= np.linalg.norm(null)
    empty = F._unit(n, F.GI["EX1.log_atten"])
    V = F._orth(units + sums + [F._unit(n, 0), empty, null], n)
    np.testing.assert_allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-12)
    assert V.shape[1] == F.G + 2
    for v in [null, empty] + units:
        np.testing.assert_allclose(V @ (V.T @ v), v, atol=1e-12)
    held = F.held_mask(V, n)
    assert held[:F.G].all() and held[F.GI["EX1.log_atten"]] and not held[F.GI["T10.log_atten"]]


def test_never_seen_channel_is_held():
    prob, layout = _problem(seed=31, n_per=150, per_mod=3)
    xt = _truth(layout, seed=32)
    data = F.sample(prob, layout, xt, NOM, np.random.default_rng(33))
    gone = data.ci == 0                             # channel 0: rows but no seen row
    data = data._replace(seen=np.where(gone, False, data.seen), logq=np.where(gone, np.nan, data.logq),
                         tobs=np.where(gone, np.nan, data.tobs))
    np.testing.assert_array_equal(F.unseen_channels(data, layout), [F.P, F.P + layout.nc])
    res = _fit(data, layout)
    held = F.held_mask(res["V"], layout.n)
    assert held[F.P] and held[F.P + layout.nc] and not held[F.P + 1]
    assert res["converged"] and not res["lost_information"] and np.all(np.isfinite(res["cov"]))


def test_scoring_holds_a_parameter_whose_information_vanishes():
    layout = F.Layout(np.array([7]), np.array([0]))
    n = layout.n
    rng = np.random.default_rng(3)
    B = rng.normal(0, 0.1, (n, n))
    A = np.eye(n) * 4.0 + B @ B.T
    a = rng.normal(0, 0.2, n)
    k = F.GI["EX0.log_speed"]
    calls = []

    def evaluator(prob, layout, x, nom, dtype=None, prior=None, info=False):
        d = x - a
        f, g = 0.5 * d @ A @ d, A @ d
        if not info:
            return f, None, None
        calls.append(1)
        H = A.copy()
        if len(calls) > 1:                          # after the first step the parameter's information is gone
            H[k, :] = H[:, k] = 0.0
            H[k, k] = 1e-320
        return f, g, H

    res = F.scoring(None, layout, np.zeros(n), NOM, V=np.zeros((n, 0)), evaluator=evaluator, log=lambda *_: None)
    assert res["lost_information"] == ["EX0.log_speed"] and res["info_error"] is None
    assert F.held_mask(res["V"], n)[k] and np.all(np.isfinite(res["cov"]))
    assert np.all(np.isfinite(res["x"]))


def test_scoring_stops_where_the_information_is_not_positive():
    """An information that is not positive on the free parameters (weak directions left free: 100 KPP lines with the
    module translations free gave a first step ~1e13 too large, then a negative decrement that passed as convergence)
    gives no descent step: scoring stops with an ``info_error`` at the start point."""
    layout = F.Layout(np.array([7]), np.array([0]))
    n = layout.n
    A = np.eye(n)
    A[0, 1] = A[1, 0] = 2.0                         # a positive diagonal, eigenvalue -1 along (1, -1)
    a = np.zeros(n)
    a[:2] = 0.1, -0.1                               # the start lies along that direction

    def evaluator(prob, layout, x, nom, dtype=None, prior=None, info=False):
        d = x - a
        f, g = 0.5 * d @ np.abs(A) @ d, A @ d
        return (f, g, A.copy()) if info else (f, None, None)

    res = F.scoring(None, layout, np.zeros(n), NOM, V=np.zeros((n, 0)), evaluator=evaluator, log=lambda *_: None)
    assert res["info_error"] and "not positive" in res["info_error"]
    assert np.array_equal(res["x"], np.zeros(n))


def test_scoring_refuses_a_step_that_collapses_the_information():
    """A step to a point where one parameter's information swamps the rest (a row variance run to zero: 100 KPP lines
    lost 471 of ~480 parameters in one step, then every parameter was held and the fit passed as converged) is
    refused: scoring stops at the last point with an ``info_error`` and holds nothing."""
    layout = F.Layout(np.array([7]), np.array([0]))
    n = layout.n
    A = np.eye(n)
    a = np.full(n, 0.1)

    def evaluator(prob, layout, x, nom, dtype=None, prior=None, info=False):
        d = x - a
        H = A.copy()
        if np.any(x):
            H[0, 0] = 1e15                          # beyond NO_INFO_REL of every other diagonal
        return (0.5 * d @ d, d, H) if info else (0.5 * d @ d, None, None)

    res = F.scoring(None, layout, np.zeros(n), NOM, V=np.zeros((n, 0)), evaluator=evaluator, log=lambda *_: None)
    assert res["info_error"] and "takes the information" in res["info_error"]
    assert np.array_equal(res["x"], np.zeros(n)) and not res["lost_information"] and res["V"].shape[1] == 0


def test_scoring_holds_many_parameters_that_lose_their_own_information():
    """Many parameters whose own information vanishes in one step (the rows of many channels going unlit) are not a
    collapse: they are held, and scoring goes on."""
    layout = F.Layout(np.array([7]), np.array([0]))
    n = layout.n
    a = np.full(n, 0.1)
    lose = np.arange(20)

    def evaluator(prob, layout, x, nom, dtype=None, prior=None, info=False):
        d = x - a
        H = np.eye(n)
        if np.any(x):
            H[lose, lose] = 0.0
        return (0.5 * d @ d, d, H) if info else (0.5 * d @ d, None, None)

    res = F.scoring(None, layout, np.zeros(n), NOM, V=np.zeros((n, 0)), evaluator=evaluator, log=lambda *_: None)
    assert res["info_error"] is None
    assert set(res["lost_information"]) == {layout.names()[i] for i in lose}
    assert F.held_mask(res["V"], n)[lose].all()


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_scoring_holds_a_combination_without_information(dtype):
    """Two parameters that each have information but whose difference has none (scaled 1e3 apart, as response
    parameters of different units are): the combination is held (``null_directions``), the step and the covariance
    stay finite with no negative variance, and the determined parameters still reach the optimum."""
    layout = F.Layout(np.array([7]), np.array([0]))
    n = layout.n
    rng = np.random.default_rng(5)
    i, j = F.GI["T10.log_atten"], F.GI["T10.log_reflector"]
    J = rng.normal(0, 1.0, (3 * n, n))
    J[:, j] = 1e3 * J[:, i]                         # column j = 1e3 x column i: x_i + 1e3 x_j is all the rows see
    J = J.astype(dtype).astype(np.float64)          # derivatives rounded to the fit dtype, summed in float64
    A = J.T @ J
    a = rng.normal(0, 0.1, n)

    def evaluator(prob, layout, x, nom, dtype=None, prior=None, info=False):
        d = x - a
        f, g = 0.5 * d @ A @ d, A @ d
        return (f, g, A.copy()) if info else (f, None, None)

    res = F.scoring(None, layout, np.zeros(n), NOM, V=np.zeros((n, 0)), dtype=dtype, evaluator=evaluator,
                    log=lambda *_: None)
    assert res["info_error"] is None and len(res["null_directions"]) == 1
    assert {nm for nm, _ in res["null_directions"][0][:2]} == {"T10.log_atten", "T10.log_reflector"}
    assert np.all(np.isfinite(res["x"])) and np.all(np.isfinite(res["cov"]))
    assert np.diag(res["cov"]).min() > -1e-9 * np.diag(res["cov"]).max()
    others = np.setdiff1d(np.arange(n), [i, j])
    # float32-rounded derivatives leave the null combination ~eps32 off exact: the held direction then carries a
    # little of the other parameters (1e-6 of a 0.1 start in CI)
    t_o, t_c = (1e-6, 1e-6) if dtype == "float64" else (1e-5, 1e-3)
    np.testing.assert_allclose(res["x"][others], a[others], atol=t_o)
    np.testing.assert_allclose(res["x"][i] + 1e3 * res["x"][j], a[i] + 1e3 * a[j], atol=t_c)


def test_null_directions_leave_determined_problems_alone():
    """A well-conditioned information has no null direction, with or without held directions (they are not null)."""
    n = 12
    B = np.random.default_rng(6).normal(0, 1.0, (40, n))
    H = B.T @ B * np.outer(np.logspace(0, 4, n), np.logspace(0, 4, n)) ** 0.5   # diagonals 1 .. 1e4
    V = F._orth([F._unit(n, 0), F._unit(n, 3) + F._unit(n, 7)], n)
    assert F.null_directions(H, V)[0] == []
    assert F.null_directions(H, np.zeros((n, 0)))[0] == []


def test_t1_degenerate_combination_is_held():
    """T1 rows whose attenuation derivative is one constant c: attenuation and yield are exactly degenerate
    (d atten = 1 with d e = -c leaves every row unchanged). The held direction is that one, and the rest closes."""
    prob, layout = _problem(seed=31, mods=("EX0", "T10"), t1_flat=True)
    xt = _truth(layout, seed=32)
    for k in ("T11.log_atten", "EX1.log_speed"):
        xt[F.GI[k]] = 0.0
    data = F.sample(prob, layout, xt, NOM, np.random.default_rng(33))
    res = _fit(data, layout)
    t1 = res["t1"]
    held = [d for d in t1["directions"] if d["held"]]
    assert len(held) == 1 and held[0]["eigenvalue"] < 1e-8
    c = held[0]["coefficients"]
    big = {k for k, v in c.items() if abs(v) > 1e-6 * max(abs(u) for u in c.values())}
    assert big == {"T10.log_atten", "T1.yield (mean e)"}
    np.testing.assert_allclose(c["T1.yield (mean e)"] / c["T10.log_atten"], -0.3, rtol=1e-6)
    p = F.pulls(res, xt, layout)
    assert all(abs(v) < 4 for v in p["pulls"].values()), p["pulls"]
    # the held values are a choice along the fit's flat directions W (V^T W = 1): a truth moved along them pulls the
    # same (a projection along V instead of W would not: the held T1 normal is not the flat direction)
    V, W = res["V"], res["W"]
    np.testing.assert_allclose(V.T @ W, np.eye(V.shape[1]), atol=1e-8)
    p2 = F.pulls(res, xt + W @ np.random.default_rng(34).normal(0, 0.2, W.shape[1]), layout)
    for k, v in p["pulls"].items():
        assert abs(p2["pulls"][k] - v) < 1e-6, k
    # the reflector is fitted, not fixed
    i = F.GI["T10.log_reflector"]
    assert np.sqrt(res["cov"][i, i]) > 0


def test_observations_from_rows():
    rows = dict(line=np.array([0, 0, 1, 1, 2]), channel=np.array([4, 5, 4, 5, 9]),
                eligible=np.array([True, True, True, False, True]), dbar=np.array([0, 0, 0, 0, 1]),
                seen=np.array([True, False, True, True, True]), pe=np.array([12.0, np.nan, 7.0, 9.0, 8.0]),
                time_ns=np.array([3.0, np.nan, 4.0, 5.0, 6.0]), nominal_time_ns=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
                time_half_width_ns=np.full(5, 10.0), threshold_pe=np.full(5, 5.0))
    obs = F.observations(rows, 16)
    np.testing.assert_array_equal(obs.key, [4, 5, 20])
    np.testing.assert_allclose(obs.logq[[0, 2]], np.log([12.0, 7.0]))
    assert np.isnan(obs.logq[1]) and not obs.seen[1]
    np.testing.assert_allclose(obs.lo, [-9.0, -8.0, -7.0])
    bad = dict(rows, pe=np.array([0.0, np.nan, 7.0, 9.0, 8.0]))
    with pytest.raises(ValueError, match="positive charge"):
        F.observations(bad, 16)


def test_float64_requires_x64():
    prob, layout = _problem(n_per=5, per_mod=1)
    pr = F.predictors(prob, layout, F.start_vector(layout, NOM))
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(ValueError, match="jax_enable_x64"):
            F.row_nll(prob, pr, NOM, "float64")
    finally:
        jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------------------------------------------------
# K7 closure through the forward on the synthetic EX layer

def _diag(res):
    """Failure context of a fit (a string: pytest prints it whole): passes, shifts, variances, the information's
    spectrum and the scoring error."""
    cov, H = np.asarray(res["cov"]), np.asarray(res["H"])
    dg = np.diag(cov)
    w = np.linalg.eigvalsh(0.5 * (H + H.T)) if np.all(np.isfinite(H)) else np.array([np.nan])
    V = np.asarray(res.get("V", np.zeros((0, 0))))
    t1 = res.get("t1") or {}
    return str(dict(n_outer=res.get("n_outer"), shifts=res.get("shifts"), shift_names=res.get("shift_names"),
                n_iter=res.get("n_iter"),
                nan_cov=int(np.isnan(cov).sum()), nan_H=int(np.sum(~np.isfinite(H))),
                nonfinite_V=int(np.sum(~np.isfinite(V))), nonfinite_x=int(np.sum(~np.isfinite(res["x"]))),
                t1_eigenvalues=t1.get("eigenvalues"), n_neg_var=int(np.sum(dg < 0)),
                n_zero_var=int(np.sum(dg == 0)), held=int(res["V"].shape[1]), eig_H=(float(w.min()), float(w.max())),
                untested_linear=res.get("untested_linear"), lost_information=res.get("lost_information"),
                info_error=res.get("info_error")))


def _smooth_pmap(n=40):
    """A smooth response map (the re-linearised fit converges on it; a random cell map has kinks at the scale of the
    moves, where a linearisation does not hold)."""
    g = np.linspace(0.0, 1.0, n)
    return 0.2 + 0.08 * np.add.outer(np.sin(2.5 * g), np.cos(1.7 * g))


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_closure_through_the_forward(dtype):
    from test_expected_mode import _config, _geometry, _table
    from crvfastsim.response import sipm
    from test_k2_forecast import _lines
    geom, cfg, L = _geometry(8), _config(), _table()
    pmap = _smooth_pmap()
    lines = _lines(geom, 200, seed=41)
    # The slope scales get a 2e-3 prior: still ~20x the KPP forecast error (1e-4), inside the range where the forward
    # is linear in them (a 1.25e-3 move: slope 1.06). With 0.3 (a 30 % slope error) 200 lines leave e_z at ~0.03,
    # where rows at the fibre-hole edges saturate (a 0.02 move gives half the linear response); the outer passes then
    # crawl along that nonlinear valley (the exact NLL still falls by ~1 per pass after 6) in a regime no data fit
    # reaches.
    prior = _geometry_prior(0.3, slope=2e-3)
    # EX.az 0.03 mrad, not 0.15: 200 lines give it sigma ~0.2 mrad while the forward is linear in it to ~0.05 mrad
    # (rows at the fibre-hole edges: a 0.05 move has slope 0.92, rows off by 0.02). At 0.15 the exact NLL is rough
    # by 0.2-0.5 between references, the outer passes overshoot and, halved, crawl at ~0.1 sigma per pass. That is
    # the test's size: the row kinks add up like sqrt(N) and the curvature like N, so a data fit with far more lines
    # sees the roughness at a far smaller fraction of its sigma
    truth = {"EX0.log_atten": 0.05, "EX0.log_speed": -0.03, "EX.az": 0.03, "EX.wy": 0.2,
             "log_sigma_log_pe": np.log(0.27), "walk": 0.7, "EX.log_threshold": 0.04}
    c = F.closure(lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, detector_z0_mm=0.0,
                  truth_overrides=truth, seed=5, dtype=dtype, chunk_steps=64, prior=prior, log=lambda *_: None)
    res = c["fit"]
    assert res["converged"], _diag(res)
    assert c["pulls"] and all(abs(v) < 4 for v in c["pulls"].values()), f"{c['pulls']} {_diag(res)}"
    for k in ("pulls_e", "pulls_o"):
        assert c[k]["n"] > 0 and c[k]["max_abs"] < 4.5 and abs(c[k]["mean"]) < 0.6, f"{k} {c[k]} {_diag(res)}"
    # the linearised parameters are recovered through re-linearisation
    sig = np.sqrt(np.diag(res["cov"]))
    for n in ("EX0.log_atten", "EX0.log_speed"):
        i = F.GI[n]
        assert sig[i] > 0 and abs(res["x"][i] - c["truth"][i]) < 4 * sig[i]


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_closure_through_the_forward_holds_geometry(dtype):
    """``hold_geometry`` (option C for exact chords): no geometry prior, every geometry parameter held at the truth's
    (here moved: EX.az, EX.wy), the response fitted; it closes and the geometry does not move."""
    from test_expected_mode import _config, _geometry, _table
    from crvfastsim.response import sipm
    from test_k2_forecast import _lines
    geom, cfg, L = _geometry(8), _config(), _table()
    lines = _lines(geom, 200, seed=41)
    truth = {"EX0.log_atten": 0.05, "EX0.log_speed": -0.03, "EX.az": 0.03, "EX.wy": 0.2,
             "log_sigma_log_pe": np.log(0.27), "walk": 0.7, "EX.log_threshold": 0.04}
    c = F.closure(lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, _smooth_pmap(), NOM, detector_z0_mm=0.0,
                  truth_overrides=truth, seed=5, dtype=dtype, chunk_steps=64, hold_geometry=True,
                  log=lambda *_: None)
    res = c["fit"]
    assert res["converged"] and res["info_error"] is None, _diag(res)
    assert res["held_fixed"] == list(F.GLOBALS[:F.G])
    assert all(isinstance(nm, str) for d in res["null_directions"] for nm, _ in d)  # loadings, not the T1 vectors
    json.dumps(F.report(res, NOM), allow_nan=True, default=float)    # as the CLI writes it
    np.testing.assert_allclose(res["x"][:F.G], c["truth"][:F.G], rtol=0, atol=1e-9)   # held through V: rounding
    assert F.held_mask(res["V"], len(res["x"]))[:F.G].all()
    assert c["pulls"] and all(abs(v) < 4 for v in c["pulls"].values()), f"{c['pulls']} {_diag(res)}"
    assert not set(c["pulls"]) & set(F.GLOBALS[:F.G])
    for k in ("pulls_e", "pulls_o"):
        assert c[k]["n"] > 0 and c[k]["max_abs"] < 4.5 and abs(c[k]["mean"]) < 0.6, f"{k} {c[k]} {_diag(res)}"
