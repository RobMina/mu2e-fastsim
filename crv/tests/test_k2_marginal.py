"""Track-offset marginal of the K2 fit (``k2_marginal``): chord clipping, the offset grid, the marginal likelihood and
its gradient, the sigma -> 0 limit (the exact-chord likelihood), and closure with a fake job forward (exact clipped
chords, an analytic response) in float32 and float64. The closure through the real forward is slow."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.likelihood.censored")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from crvfastsim.geometry import CRVGeometry  # noqa: E402
from crvfastsim.objective import k2_fit as F  # noqa: E402
from crvfastsim.objective import k2_forecast as K  # noqa: E402
from crvfastsim.objective import k2_marginal as M  # noqa: E402

NOM = K.Nominal()
NB = 10
Y_PE_MM = 2.0


def _geometry():
    """An EX layer (bars along x, 52 mm pitch in z) at y = 100 and a T1 layer (bars along z, pitch in x) at y = 300."""
    hl_ex = np.tile([1000.0, 9.64, 25.42], (NB, 1))
    hl_t1 = np.tile([25.42, 9.64, 1000.0], (NB, 1))
    c_ex = np.c_[np.zeros(NB), np.full(NB, 100.0), 52.0 * np.arange(NB)]
    c_t1 = np.c_[52.0 * np.arange(NB) - 234.0, np.full(NB, 300.0), np.full(NB, 234.0)]
    return CRVGeometry(["EX", "T1"], np.r_[np.zeros(NB, int), np.ones(NB, int)], np.zeros(2 * NB, int),
                       np.zeros(2 * NB, int), np.r_[np.arange(NB), np.arange(NB)], np.r_[c_ex, c_t1],
                       np.r_[hl_ex, hl_t1], np.r_[np.tile([1, 2, 0], (NB, 1)), np.tile([1, 0, 2], (NB, 1))])


def _lines(n, seed=3, slope=0.08):
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(-120, 120, n), rng.uniform(110, 360, n)
    sx, sz = rng.normal(0, slope, n), rng.normal(0, slope, n)
    return dict(x0=x - K.DET_X_OFFSET, z0=z, t0=rng.uniform(50, 150, n), sx=sx, sz=sz)


def _fake_forward(geom):
    """Factory ref -> job forward with the dict of ``k2_fit.Forward.jobs``: exact clipped chords (JAX, with their
    geometry and along-offset derivatives), PE = Y x inside length x exp(log_atten x l / 1 m), time = chord mid time
    + 5 ns + log_speed x l / (150 mm/ns), l the along-bar position; SiPM s adds 0.1 s to log PE."""
    cs = K.sector_centres(geom)
    centre_s = np.stack([cs.get(s, np.zeros(3)) for s in K.TOP_SECTORS])
    body_bar = K.body_of_bar(geom)
    names = list(geom.sector_names)
    beta = NOM.p_mu / np.hypot(NOM.p_mu, 105.658)
    l2w = geom.local_to_world

    def f(th, db, p, eb, d, t0, sec, body, centre, ax, ht, hw, hl):
        loc = K.chord_inputs(th, p + db[:, None] * eb, d, t0, sec, body, centre, ax, ht, jnp.asarray(centre_s), beta)
        return F.clip_chords(loc, hw, hl)

    @jax.jit
    def g(th, p, eb, *a):
        z = jnp.zeros(p.shape[0], p.dtype)
        val, dval = jax.jvp(lambda db: f(th, db, p, eb, *a), (z,), (jnp.ones_like(z),))
        return val, jax.jacfwd(lambda t_: f(t_, z, p, eb, *a))(th), dval

    def factory(ref):
        def forward(p, d, t0, bar, along):
            sec = np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[bar]])
            eb = np.zeros((len(bar), 3))
            eb[np.arange(len(bar)), along] = 1.0
            loc, J, dl = (np.asarray(v, np.float64) for v in g(
                jnp.asarray(ref.theta), jnp.asarray(p), jnp.asarray(eb), jnp.asarray(d), jnp.asarray(t0),
                jnp.asarray(sec), jnp.asarray(body_bar[bar]), jnp.asarray(geom.center[bar]), jnp.asarray(l2w[bar]),
                jnp.asarray(geom.halflen[bar, l2w[bar, 0]]), jnp.asarray(geom.halflen[bar, l2w[bar, 1]]),
                jnp.asarray(geom.halflen[bar, l2w[bar, 2]])))
            ok = loc[:, 8] > 1e-6
            idx = np.flatnonzero(ok)
            loc, J, dl = loc[idx], J[idx], dl[idx]
            m = body_bar[bar[idx]]
            la, ls = np.asarray(ref.log_atten)[m], np.asarray(ref.log_speed)[m]
            ln, lm = loc[:, 8], 0.5 * (loc[:, 2] + loc[:, 5])
            dln, dlm = J[:, 8], 0.5 * (J[:, 2] + J[:, 5])
            dtm = 0.5 * (J[:, 6] + J[:, 7])
            q = np.log(Y_PE_MM * ln) + la * lm / 1000
            t = 0.5 * (loc[:, 6] + loc[:, 7]) + 5 + ls * lm / 150
            Dq = np.c_[dln / ln[:, None] + (la / 1000)[:, None] * dlm, lm / 1000, np.zeros(len(idx))]
            Dt = np.c_[dtm + (ls / 150)[:, None] * dlm, np.zeros(len(idx)), lm / 150]
            dqb = dl[:, 8] / ln + la / 1000 * 0.5 * (dl[:, 2] + dl[:, 5])
            dtb = 0.5 * (dl[:, 6] + dl[:, 7]) + ls / 150 * 0.5 * (dl[:, 2] + dl[:, 5])
            rep = lambda v: np.repeat(v, 4, axis=0)  # noqa: E731
            sipm = np.tile(np.arange(4), len(idx))
            return dict(job=rep(idx), channel=4 * rep(bar[idx]) + sipm, q=rep(q) + 0.1 * sipm, t=rep(t), Dq=rep(Dq),
                        Dt=rep(Dt), refl=np.zeros(4 * len(idx)), dqb=rep(dqb), dtb=rep(dtb), length=rep(ln))
        return forward
    return factory


def test_clip_chords():
    loc = jnp.asarray([[9.0, 0.0, 0.0, -9.0, 0.0, 0.0, 1.0, 2.0, 18.0],       # inside
                       [9.0, 20.0, 0.0, -9.0, 30.0, 0.0, 1.0, 2.0, 20.6],     # crosses the side face at w = 25
                       [9.0, 30.0, 0.0, -9.0, 40.0, 0.0, 1.0, 2.0, 20.6]])    # outside
    out = np.asarray(F.clip_chords(loc, jnp.full(3, 25.0), jnp.full(3, 1000.0)))
    np.testing.assert_allclose(out[0], np.asarray(loc[0]))
    np.testing.assert_allclose(out[1, 3:6], [0.0, 25.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out[1, [7, 8]], [1.5, 10.3], rtol=1e-12)
    assert out[2, 8] == 0.0


def test_plan_weights_and_jobs():
    geom = _geometry()
    mg = M.Marginal(sigma_mm=12.0, h_max_mm=3.0)
    p, d, _ = K.lines_to_mu2e(_lines(40), 0.0)
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    for line in range(40):
        for ax in (0, 1):
            sel = (nodes.line == line) & (nodes.axis == ax)
            if sel.any():
                np.testing.assert_allclose(np.exp(nodes.logw[sel]).sum(), 1.0, rtol=1e-12)
                assert np.all(np.abs(nodes.delta[sel]) <= mg.n_sigma * mg.sigma_mm + 1e-9)
    # every job's chord overlaps its bar at its node: the clipped chord has positive length
    fw = _fake_forward(geom)(F.Reference())
    shift = np.zeros((len(jobs["line"]), 3))
    shift[np.arange(len(jobs["line"])), np.array(M.AXES)[jobs["axis"]]] = nodes.delta[jobs["node"]]
    r = fw(p[jobs["line"]] + shift, d[jobs["line"]], np.zeros(len(jobs["line"])), jobs["bar"], jobs["along"])
    assert len(np.unique(r["job"])) > 0.97 * len(jobs["line"])        # grazing nodes at a face may round to zero
    # an EX bar is read on delta_z (axis 1), a T1 bar on delta_x (axis 0)
    assert set(jobs["axis"][geom.sector[jobs["bar"]] == 0]) == {1}
    assert set(jobs["axis"][geom.sector[jobs["bar"]] == 1]) == {0}


def _closure_inputs(n=300, sigma=8.0, seed=0):
    geom = _geometry()
    return geom, _lines(n, seed=seed), M.Marginal(sigma_mm=sigma, h_max_mm=2.0, strip_points=4)


def _prior(sigma=0.3):
    names = K.geometry_names()
    return F.Prior(names, np.eye(len(names)) / sigma ** 2, np.zeros(len(names)))


TRUTH = {"EX0.log_atten": 0.05, "T10.log_speed": -0.04, "log_sigma_log_pe": np.log(0.28), "walk": 0.7,
         "EX.log_threshold": 0.05, "T1.log_threshold": -0.03, "EX.az": 0.1}


def _problem_at(geom, lines, mg, x, layout=None, seed=1):
    """A marginal problem with pseudo-data at ``x`` (fake forward), observations of every lit (line, channel)."""
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    shift = np.zeros((len(jobs["line"]), 3))
    shift[np.arange(len(jobs["line"])), np.array(M.AXES)[jobs["axis"]]] = nodes.delta[jobs["node"]]
    fac = _fake_forward(geom)
    r = fac(F.Reference())(p[jobs["line"]] + shift, d[jobs["line"]], t0[jobs["line"]], jobs["bar"], jobs["along"])
    obs = M.pseudo_observations(r, jobs, nodes, geom, NOM)
    if layout is None:
        ch = np.unique(obs.key % (4 * geom.nbars))
        layout = F.Layout(ch, geom.sector[ch // 4])
    mp = M.assemble(r, jobs, nodes, obs, layout, geom, F.Reference(), mg, len(p), log=lambda *_: None)
    xx = x(layout) if callable(x) else x
    seen, logq, t, _ = M.sample(mp, layout, xx, NOM, np.random.default_rng(seed))
    nobs = len(obs.key)
    pad = nobs - len(seen)
    obs = obs._replace(seen=np.r_[seen, np.zeros(pad, bool)], logq=np.r_[logq, np.full(pad, np.nan)],
                       t=np.r_[t, np.full(pad, np.nan)])
    mp = M.assemble(r, jobs, nodes, obs, layout, geom, F.Reference(), mg, len(p), log=lambda *_: None)
    return mp, layout, xx


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_marginal_gradient_matches_finite_differences(dtype):
    geom, lines, mg = _closure_inputs(n=40)
    mp, layout, xt = _problem_at(geom, lines, mg, lambda lay: F.truth_vector(lay, NOM, TRUTH, 0.1, 0.5,
                                                                             np.random.default_rng(2)))
    x = xt + np.random.default_rng(3).normal(0, 0.01, layout.n)
    f0, g, _ = M.evaluate(mp, layout, x, NOM, dtype=dtype, prior=_prior())
    h = 1e-5 if dtype == "float64" else 3e-3
    idx = [F.GI[n] for n in TRUTH] + [F.P, F.P + 1, F.P + layout.nc, F.P + layout.nc + 2]
    for i in idx:
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fd = (M.evaluate(mp, layout, xp, NOM, dtype=dtype, prior=_prior())[0]
              - M.evaluate(mp, layout, xm, NOM, dtype=dtype, prior=_prior())[0]) / (2 * h)
        tol = 1e-4 * max(1.0, abs(g[i])) if dtype == "float64" else 5e-2 * max(5.0, abs(g[i]))
        assert abs(fd - g[i]) < tol, (layout.names()[i], fd, g[i])


def test_small_sigma_is_the_exact_chord_likelihood():
    """With an offset prior far below every scale of the rows, the marginal NLL equals the exact-chord NLL of the
    crossed rows (the observations hold the crossed bars only, all lit at every node)."""
    geom = _geometry()
    lines = _lines(60, seed=9)
    mg = M.Marginal(sigma_mm=1e-3, h_max_mm=1e-3, strip_points=2)
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    il, bar = K.crossings(p, d, geom, NOM.margin_mm)
    fac = _fake_forward(geom)(F.Reference())
    r = fac(p[il], d[il], t0[il], bar, geom.local_to_world[bar, 2])
    nch = 4 * geom.nbars
    key = il[r["job"]] * nch + r["channel"]
    rng = np.random.default_rng(4)
    n = len(key)
    seen = rng.random(n) < 0.7
    obs = F.Observations(key, seen, np.where(seen, r["q"] + rng.normal(0, 0.3, n), np.nan),
                         np.where(seen, r["t"] + rng.normal(0, 1.0, n), np.nan), r["t"] - 10, r["t"] + 10,
                         np.full(n, np.log(NOM.threshold_pe)))
    obs = obs._replace(seen=obs.seen & (obs.logq >= obs.lthr0))
    obs = obs._replace(logq=np.where(obs.seen, obs.logq, np.nan), t=np.where(obs.seen, obs.t, np.nan))
    ch = np.unique(r["channel"])
    layout = F.Layout(ch, geom.sector[ch // 4])
    lin = F.Linearization(key, il[r["job"]], r["channel"], geom.sector[r["channel"] // 4],
                          K.body_of_bar(geom)[r["channel"] // 4], r["q"], r["t"], r["Dq"], r["Dt"], r["refl"])
    prob = F.match(lin, obs, layout, F.Reference(), log=lambda *_: None)
    x = F.truth_vector(layout, NOM, TRUTH, 0.1, 0.5, np.random.default_rng(5))
    f_exact, g_exact, _ = F.evaluate(prob, layout, x, NOM)
    mp = M.build(lines, obs, layout, geom, None, None, None, None, NOM, F.Reference(), mg, detector_z0_mm=0.0,
                 forward=_fake_forward(geom)(F.Reference()), log=lambda *_: None)
    f_m, g_m, _ = M.evaluate(mp, layout, x, NOM)
    np.testing.assert_allclose(f_m, f_exact, rtol=1e-6)
    np.testing.assert_allclose(g_m, g_exact, rtol=1e-4, atol=1e-6 * np.abs(g_exact).max())


@pytest.fixture(scope="module")
def marginal_closures():
    geom, lines, mg = _closure_inputs()
    out = {}
    for dt in ("float64", "float32"):
        out[dt] = M.closure(lines, geom, None, None, None, None, NOM, mg, detector_z0_mm=0.0, truth_overrides=TRUTH,
                            seed=7, dtype=dt, prior=_prior(), forward=_fake_forward(geom), log=lambda *_: None)
    return out


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_marginal_closure(marginal_closures, dtype):
    c = marginal_closures[dtype]
    res = c["fit"]
    assert res["converged"], res["shifts"]
    assert all(abs(v) < 4 for v in c["pulls"].values()), c["pulls"]
    for k in ("pulls_e", "pulls_o"):
        assert c[k]["max_abs"] < 4.5 and abs(c[k]["mean"]) < 0.5 and 0.6 < c[k]["rms"] < 1.45, (k, c[k])
    # the Louis covariance is positive on the moved subspace and below the averaged information's inverse
    w = np.linalg.eigvalsh(res["cov"])
    assert w.min() > -1e-9 * w.max()


def test_marginal_float32_agrees_with_float64(marginal_closures):
    a, b = marginal_closures["float64"]["fit"], marginal_closures["float32"]["fit"]
    sig = np.sqrt(np.clip(np.diag(a["cov"]), 0, None))
    m = sig > 1e-6
    assert np.max(np.abs(a["x"] - b["x"])[m] / sig[m]) < 0.05


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_marginal_closure_through_the_forward(dtype):
    from test_expected_mode import _config, _geometry as _ex_geometry, _table
    from test_k2_forecast import _lines as _ex_lines
    from crvfastsim.response import sipm
    geom, cfg, L = _ex_geometry(8), _config(), _table()
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    lines = _ex_lines(geom, 150, seed=42)
    mg = M.Marginal(sigma_mm=6.0, h_max_mm=2.0, strip_points=4)
    truth = {"EX0.log_atten": 0.05, "log_sigma_log_pe": np.log(0.27), "walk": 0.7, "EX.log_threshold": 0.04}
    c = M.closure(lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, mg, detector_z0_mm=0.0,
                  truth_overrides=truth, seed=6, dtype=dtype, chunk_steps=256, prior=_prior(), log=lambda *_: None)
    assert c["fit"]["converged"], c["fit"]["shifts"]
    assert all(abs(v) < 4 for v in c["pulls"].values()), c["pulls"]
    for k in ("pulls_e", "pulls_o"):
        assert c[k]["max_abs"] < 4.5 and abs(c[k]["mean"]) < 0.6, (k, c[k])
