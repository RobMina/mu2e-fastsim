"""K2 fit driver (``k2_fit``): the row likelihood and its gradient, the expected information, the gauges and the
degenerate T1 combination, closure on a synthetic linearised problem in float32 and float64, and the K7 closure through
the real forward on the synthetic layer (slow)."""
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
    Dq = np.zeros((n, F.G + 2))
    Dt = np.zeros((n, F.G + 2))
    Dq[:, :F.G] = rng.normal(0, 0.05, (n, F.G))
    Dt[:, :F.G] = rng.normal(0, 0.05, (n, F.G))
    Dq[:, F.G] = rng.uniform(-0.6, 0.6, n)          # log attenuation: position dependent
    Dt[:, F.G + 1] = rng.uniform(-3, 3, n)          # log speed: distance dependent
    refl = np.where(sector == T1, rng.uniform(0.1, 0.4, n), 0.0)
    if t1_flat:
        Dq[sector == T1, F.G] = 0.3
        Dt[sector == T1, F.G] = 0.0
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
        dq = prob0.Dq[:, :F.G] @ ref.theta + prob0.Dq[:, F.G] * ref.log_atten[prob0.module] \
            + prob0.Dq[:, F.G + 1] * ref.log_speed[prob0.module]
        dt = prob0.Dt[:, :F.G] @ ref.theta + prob0.Dt[:, F.G] * ref.log_atten[prob0.module] \
            + prob0.Dt[:, F.G + 1] * ref.log_speed[prob0.module]
        return prob0._replace(q=prob0.q + dq, t=prob0.t + dt, ref=ref)
    return make


def _geometry_prior(sigma=0.5):
    names = K.geometry_names()
    return F.Prior(names, np.eye(len(names)) / sigma ** 2, np.zeros(len(names)))


TRUTH = {"EX0.log_atten": 0.06, "T10.log_atten": -0.04, "EX1.log_speed": 0.03, "T10.log_reflector": 0.15,
         "log_sigma_log_pe": np.log(0.28), "excess_noise": 1.2, "log_sigma_time": np.log(1.8), "walk": 0.7,
         "EX.log_threshold": 0.05, "T1.log_threshold": -0.04, "EX.az": 0.2, "T1.wy": 0.3}


def _truth(layout, seed=1):
    return F.truth_vector(layout, NOM, TRUTH, 0.1, 0.5, np.random.default_rng(seed))


def test_names_and_maps():
    assert len(F.GLOBALS) == F.P and len(set(F.GLOBALS)) == F.P
    assert F.NL == F.G + 10 and F.LOC[F.G + 7] == "log_threshold"
    for k, m in enumerate(K.TOP_MODULES):
        cols = F.MODULE_MAP[k]
        assert F.GLOBALS[cols[F.G]] == f"{m}.log_atten"
        assert F.GLOBALS[cols[F.G + 7]] == f"{m[:2]}.log_threshold"
        assert (cols[F.G + 2] >= 0) == (m in F.T1_MODULES)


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


def test_expected_information_is_the_score_covariance():
    """At tau = 0 the chained censored information equals the covariance of the score over pseudo-data at the truth
    (and the score has mean zero)."""
    prob, layout = _problem(n_per=25, per_mod=3)
    x = _truth(layout)
    x[F.I_THRESHOLD] = 0.0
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
    assert rep["globals"]["T2.log_threshold"]["held"] and "sigma" in rep["globals"]["EX0.log_atten"]
    assert set(rep["sectors"]) == {"EX", "T1"} and rep["sectors"]["EX"]["yield_mean_e"]["sigma"] > 0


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

@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_closure_through_the_forward(dtype):
    from test_expected_mode import _config, _geometry, _table
    from crvfastsim.response import sipm
    from test_k2_forecast import _lines
    geom, cfg, L = _geometry(8), _config(), _table()
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    lines = _lines(geom, 400, seed=41)
    prior = _geometry_prior(0.3)
    truth = {"EX0.log_atten": 0.05, "EX0.log_speed": -0.03, "EX.az": 0.15, "EX.wy": 0.2,
             "log_sigma_log_pe": np.log(0.27), "walk": 0.7, "EX.log_threshold": 0.04}
    c = F.closure(lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, detector_z0_mm=0.0,
                  truth_overrides=truth, seed=5, dtype=dtype, chunk_steps=64, prior=prior, log=lambda *_: None)
    res = c["fit"]
    assert res["converged"], res["shifts"]
    assert all(abs(v) < 4 for v in c["pulls"].values()), c["pulls"]
    for k in ("pulls_e", "pulls_o"):
        assert c[k]["max_abs"] < 4.5 and abs(c[k]["mean"]) < 0.6, (k, c[k])
    # the linearised parameters are recovered through re-linearisation
    sig = np.sqrt(np.diag(res["cov"]))
    for n in ("EX0.log_atten", "EX0.log_speed"):
        i = F.GI[n]
        assert sig[i] > 0 and abs(res["x"][i] - c["truth"][i]) < 4 * sig[i]
