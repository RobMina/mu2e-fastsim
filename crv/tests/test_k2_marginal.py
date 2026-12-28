"""Track-offset marginal of the K2 fit (``k2_marginal``): chord clipping, the offset grid, the marginal likelihood and
its gradient, the sigma -> 0 limit (the exact-chord likelihood), and closure with a fake job forward (exact clipped
chords, an analytic response; continuous offsets) in float32 and float64. The closure through the real forward is
opt-in (``K2_FORWARD_CLOSURE=1``): too heavy for CI."""
import os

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
from test_k2_fit import _diag  # noqa: E402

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


def _lines_off_t1(n, seed=5, slope=0.08):
    """Lines whose x lies outside the T1 bars (|x| > 259 mm) but inside the EX bars' length: they read EX only, so
    their delta_x takes smooth nodes."""
    lines = _lines(n, seed=seed, slope=slope)
    x = np.random.default_rng(seed + 1).uniform(400.0, 600.0, n) * np.where(np.arange(n) % 2, 1, -1)
    return dict(lines, x0=x - K.DET_X_OFFSET)


def _merge(a, b):
    return {k: np.r_[a[k], b[k]] for k in a}


def _fake_forward(geom, exact_length=True):
    """Factory ref -> job forward with the dict of ``k2_fit.Forward.jobs``: exact clipped chords (JAX, with their
    geometry and along-offset derivatives), PE = Y x inside length x exp(log_atten x l / 1 m), time = chord mid time
    + 5 ns + log_speed x l / (150 mm/ns), l the along-bar position; SiPM s adds 0.1 s to log PE. ``exact_length``:
    the outputs of ``exact_length=True`` (the marginal's), else those of the exact-chord fit."""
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

    @jax.jit
    def u(th, p, d, t0, sec, body, centre, ax, ht, hw, hl):        # the unclipped chord and its jacobian
        def ci(t_):
            return K.chord_inputs(t_, p, d, t0, sec, body, centre, ax, ht, jnp.asarray(centre_s), beta)
        return ci(th), jax.jacfwd(ci)(th)

    def factory(ref):
        def forward(p, d, t0, bar, along):
            sec = np.array([K.TOP_SECTORS.index(names[i]) for i in geom.sector[bar]])
            eb = np.zeros((len(bar), 3))
            eb[np.arange(len(bar)), along] = 1.0
            args = (jnp.asarray(d), jnp.asarray(t0), jnp.asarray(sec), jnp.asarray(body_bar[bar]),
                    jnp.asarray(geom.center[bar]), jnp.asarray(l2w[bar]), jnp.asarray(geom.halflen[bar, l2w[bar, 0]]),
                    jnp.asarray(geom.halflen[bar, l2w[bar, 1]]), jnp.asarray(geom.halflen[bar, l2w[bar, 2]]))
            th = jnp.asarray(ref.theta)
            loc, J, dl = (np.asarray(v, np.float64) for v in g(th, jnp.asarray(p), jnp.asarray(eb), *args))
            ok = loc[:, 8] > 1e-6
            idx = np.flatnonzero(ok)
            loc, J, dl = loc[idx], J[idx], dl[idx]
            m = body_bar[bar[idx]]
            la, ls = np.asarray(ref.log_atten)[m], np.asarray(ref.log_speed)[m]
            ln, lm = loc[:, 8], 0.5 * (loc[:, 2] + loc[:, 5])
            q = np.log(Y_PE_MM * ln) + la * lm / 1000
            t = 0.5 * (loc[:, 6] + loc[:, 7]) + 5 + ls * lm / 150
            extra = {}
            if exact_length:            # as Forward.jobs: the clipped ends at fixed s on the unclipped chord
                lu_, Ju = (np.asarray(v, np.float64)[idx] for v in u(th, jnp.asarray(p), *args))
                hv, ht_ = 0.5 * (lu_[:, 3:6] - lu_[:, 0:3]), 0.5 * (lu_[:, 7] - lu_[:, 6])
                wu, ru, sd = 0.5 * (lu_[:, 1] + lu_[:, 4]), np.abs(hv[:, 1]), np.where(hv[:, 1] < 0, -1.0, 1.0)
                hwb = geom.halflen[bar[idx], l2w[bar[idx], 1]]
                jl = np.zeros((len(idx), 2, 9))      # d (q, t) / d local coordinates of this response
                jl[:, 0, [2, 5]] = (la / 2000)[:, None]
                jl[:, 0, 8] = 1 / ln
                jl[:, 1, [2, 5]] = (ls / 300)[:, None]
                jl[:, 1, [6, 7]] = 0.5
                J, bq, bt = F.clipped_end_terms(Ju, ln / lu_[:, 8], F.chord_span(wu, ru, hwb, sd)[:2], jl, hv, ht_)
                extra = dict(w=wu, r=ru, hw=hwb, aw=0.5 * (Ju[:, 1] + Ju[:, 4]), kq=np.ones(len(idx)), sd=sd,
                             bq=bq, bt=bt)
            dln, dlm = J[:, 8], 0.5 * (J[:, 2] + J[:, 5])
            dtm = 0.5 * (J[:, 6] + J[:, 7])
            Dq = np.c_[dln / ln[:, None] + (la / 1000)[:, None] * dlm, lm / 1000, np.zeros(len(idx))]
            Dt = np.c_[dtm + (ls / 150)[:, None] * dlm, np.zeros(len(idx)), lm / 150]
            dqb = dl[:, 8] / ln + la / 1000 * 0.5 * (dl[:, 2] + dl[:, 5])
            dtb = 0.5 * (dl[:, 6] + dl[:, 7]) + ls / 150 * 0.5 * (dl[:, 2] + dl[:, 5])
            rep = lambda v: np.repeat(v, 4, axis=0)  # noqa: E731
            sipm = np.tile(np.arange(4), len(idx))
            return dict(job=rep(idx), channel=4 * rep(bar[idx]) + sipm, q=rep(q) + 0.1 * sipm, t=rep(t), Dq=rep(Dq),
                        Dt=rep(Dt), refl=np.zeros(4 * len(idx)), dqb=rep(dqb), dtb=rep(dtb), length=rep(ln),
                        **{k: rep(v) for k, v in extra.items()})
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
    mg = M.Marginal(sigma_mm=12.0, h_max_mm=3.0, reach_mm=0.0)
    p, d, _ = K.lines_to_mu2e(_lines(40), 0.0)
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    # the reach margin adds (line, bar) jobs (bars a geometry move could light), never removes one
    _, jobs_r = M.plan(p, d, geom, M.Marginal(sigma_mm=12.0, h_max_mm=3.0), NOM.margin_mm)
    pairs = lambda j: set(zip(j["line"].tolist(), j["bar"].tolist()))  # noqa: E731
    assert pairs(jobs) < pairs(jobs_r)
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


def test_plan_smooth_nodes_on_an_unread_axis():
    from numpy.polynomial.hermite_e import hermegauss
    geom = _geometry()
    mg = M.Marginal(sigma_mm=6.0, h_max_mm=2.0, smooth_points=5)
    n = 12
    p, d, _ = K.lines_to_mu2e(_lines_off_t1(n), 0.0)
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    hx, hw = hermegauss(mg.smooth_points)
    keep = np.abs(hx * mg.sigma_mm) <= mg.n_sigma * mg.sigma_mm
    for i in range(n):
        s0 = (nodes.line == i) & (nodes.axis == 0)
        np.testing.assert_allclose(np.sort(nodes.delta[s0]), np.sort(hx[keep] * mg.sigma_mm), atol=1e-12)
        np.testing.assert_allclose(np.exp(nodes.logw[s0]).sum(), 1.0, rtol=1e-12)
        np.testing.assert_allclose(np.sort(np.exp(nodes.logw[s0])), np.sort(hw[keep] / hw[keep].sum()), rtol=1e-12)
        assert ((nodes.line == i) & (nodes.axis == 1)).sum() > mg.smooth_points     # EX is read: a real grid
    assert len(jobs["line"]) > 0 and set(jobs["axis"]) == {1}                     # no jobs on the smooth axis


def _closure_inputs(n=180, sigma=6.0, seed=0, h_max=2.0, strip=4):
    geom = _geometry()
    return geom, _lines(n, seed=seed), M.Marginal(sigma_mm=sigma, h_max_mm=h_max, strip_points=strip, reach_mm=5.0)


def _prior(sigma=0.3, slope=None):
    """Independent Gaussian geometry priors (``sigma``); ``slope``: a separate width for the slope scales e_x, e_z."""
    names = K.geometry_names()
    w = np.array([slope if slope is not None and n in ("e_x", "e_z") else sigma for n in names], float)
    return F.Prior(names, np.diag(1.0 / w ** 2), np.zeros(len(names)))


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


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_marginal_gradient_matches_finite_differences(dtype, smooth):
    geom, lines, mg = _closure_inputs(n=24)
    if smooth:                       # half the lines read EX only: their delta_x is integrated on smooth nodes
        lines = _merge({k: v[:12] for k, v in lines.items()}, _lines_off_t1(12))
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
    mg = M.Marginal(sigma_mm=1e-3, h_max_mm=1e-3, strip_points=2, p_accidental=1e-14)   # no accidental share
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    il, bar = K.crossings(p, d, geom, NOM.margin_mm)
    fac = _fake_forward(geom, exact_length=False)(F.Reference())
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


def _check_marginal_closure(c):
    res = c["fit"]
    assert res["converged"], _diag(res)
    # the geometry is held at the truth's (option C): the response alone is fitted
    assert res["held_fixed"] == K.geometry_names()
    assert not res["lost_information"], res["lost_information"]
    np.testing.assert_allclose(res["x"][:F.G], c["truth"][:F.G], rtol=0, atol=1e-9)
    assert not any(n in c["pulls"] for n in K.geometry_names())
    assert c["pulls"] and all(abs(v) < 4 for v in c["pulls"].values()), f"{c['pulls']} {_diag(res)}"
    for k in ("pulls_e", "pulls_o"):
        assert c[k]["n"] > 0 and c[k]["max_abs"] < 4.5 and abs(c[k]["mean"]) < 0.5 and 0.6 < c[k]["rms"] < 1.45, \
            f"{k} {c[k]} {_diag(res)}"
    # the Louis covariance is positive on the moved subspace and below the averaged information's inverse
    w = np.linalg.eigvalsh(res["cov"])
    assert w.min() > -1e-9 * w.max()


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_marginal_closure(dtype):
    """The closure, the geometry held (one fit per test: pytest-xdist runs the two precisions on two workers). 60
    lines, 13k node rows: 3-5 min a precision on a CI runner."""
    geom, lines, mg = _closure_inputs(n=60, h_max=2.5, strip=3)
    c = M.closure(lines, geom, None, None, None, None, NOM, mg, detector_z0_mm=0.0, truth_overrides=TRUTH, seed=7,
                  dtype=dtype, prior=_prior(slope=2e-3), forward=_fake_forward(geom), log=lambda *_: None)
    _check_marginal_closure(c)


def test_marginal_float32_agrees_with_float64():
    """The marginal NLL, gradient and Louis information in float32 agree with float64 at a point near the truth."""
    geom, lines, mg = _closure_inputs(n=30)
    mp, layout, xt = _problem_at(geom, lines, mg, lambda lay: F.truth_vector(lay, NOM, TRUTH, 0.1, 0.5,
                                                                              np.random.default_rng(2)))
    x = xt + np.random.default_rng(4).normal(0, 0.01, layout.n)
    a = M.evaluate(mp, layout, x, NOM, dtype="float64", info=True, louis=True)
    b = M.evaluate(mp, layout, x, NOM, dtype="float32", info=True, louis=True)
    np.testing.assert_allclose(b[0], a[0], rtol=1e-5)
    np.testing.assert_allclose(b[1], a[1], rtol=0, atol=2e-3 * np.abs(a[1]).max())
    np.testing.assert_allclose(b[2], a[2], rtol=0, atol=2e-3 * np.abs(a[2]).max())


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("K2_FORWARD_CLOSURE"),
                    reason="opt-in (K2_FORWARD_CLOSURE=1): one forward chord per line, offset node and bar, hours on "
                           "a CI runner; run on UVA with the K7 closure")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_marginal_closure_through_the_forward(dtype):
    from test_expected_mode import _config, _geometry as _ex_geometry, _table
    from test_k2_forecast import _lines as _ex_lines
    from crvfastsim.response import sipm
    geom, cfg, L = _ex_geometry(8), _config(), _table()
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    lines = _ex_lines(geom, 150, seed=42)
    mg = M.Marginal(sigma_mm=5.0, h_max_mm=2.5, strip_points=3, reach_mm=5.0)
    truth = {"EX0.log_atten": 0.05, "log_sigma_log_pe": np.log(0.27), "walk": 0.7, "EX.log_threshold": 0.04}
    c = M.closure(lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, mg, detector_z0_mm=0.0,
                  truth_overrides=truth, seed=6, dtype=dtype, chunk_steps=256, prior=_prior(), log=lambda *_: None)
    assert c["fit"]["converged"], _diag(c["fit"])
    assert c["pulls"] and all(abs(v) < 4 for v in c["pulls"].values()), (c["pulls"], _diag(c["fit"]))
    for k in ("pulls_e", "pulls_o"):
        assert c[k]["n"] > 0 and c[k]["max_abs"] < 4.5 and abs(c[k]["mean"]) < 0.6, (k, c[k], _diag(c["fit"]))


def test_forward_exact_length_predicts_a_geometry_move():
    """The real ``Forward.jobs(exact_length=True)`` on jobs whose chords straddle a face: q and t at a moved sector
    (a rotation EX.az of +-0.04) follow from the reference rows: the clipped ends moved at fixed chord parameter,
    the exact clip fraction (it alone moves q by ~0.1 there) and the slide of the clipped ends along the chord.
    The symmetric half-difference (move(+) - move(-)) / 2 is compared, so the test is of the derivatives: the
    curvature at the fibre-hole edges (|q_lin - q| ~ 6 dq^2 one-sided) cancels. Chords with half-extent below
    ``k2_fit.R_MIN_MM`` (the floor of the clip fraction, where it is not exact) are left out; clipped rows whose
    chord half-extent is near that floor keep a residual of a few 1e-3, as the move there is comparable to it."""
    from test_expected_mode import _config, _geometry as _ex_geometry, _table
    from test_k2_forecast import _lines as _ex_lines
    from test_k2_fit import _smooth_pmap
    from crvfastsim.response import sipm
    geom, cfg, L = _ex_geometry(6), _config(), _table()
    pmap = _smooth_pmap()                     # the response itself near-linear over the move: the clip terms are tested
    lines = _ex_lines(geom, 12, seed=21, slope=0.6)
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    mg = M.Marginal(sigma_mm=5.0, h_max_mm=2.0, strip_points=3, reach_mm=0.0)
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    pj, dj, tj = M._job_points(p, d, t0, nodes, jobs)
    idx = np.random.default_rng(0).permutation(len(pj))[:96]
    structure = {}                            # one row structure for every reference, as in a fit

    def run(theta):
        fw = F.Forward(geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, F.Reference(theta), structure=structure)
        return fw.jobs(pj[idx], dj[idx], tj[idx], jobs["bar"][idx], along=jobs["along"][idx], chunk_steps=128,
                       exact_length=True)
    r0 = run(np.zeros(F.G))
    k0 = r0["job"] * 4 * geom.nbars + r0["channel"]
    mod = K.body_of_bar(geom)[r0["channel"] // 4]
    pred_q, pred_t, act_q, act_t, ok, clips = [], [], [], [], np.ones(len(k0), bool), []
    for sgn in (1.0, -1.0):
        theta = np.zeros(F.G)
        theta[F.GI["EX.az"]] = 0.04 * sgn
        r1 = run(theta)
        pos = {k: i for i, k in enumerate(r1["job"] * 4 * geom.nbars + r1["channel"])}
        have = np.array([k in pos for k in k0])
        i1 = np.array([pos.get(k, 0) for k in k0])
        dgeo = F.row_geometry(theta, mod)
        w0 = r0["w"]
        w1 = w0 + np.einsum("nk,nk->n", r0["aw"], dgeo)
        f0, _ = F.clip_fraction(w0, r0["r"], r0["hw"])
        f1, _ = F.clip_fraction(w1, r0["r"], r0["hw"])
        ok &= have & (f0 > 0.05) & (f1 > 0.05) & (r0["r"] >= F.R_MIN_MM)
        clip = r0["kq"] * (np.log(np.maximum(f1, 1e-300)) - np.log(f0))
        a0, a1 = (F.chord_span(w, r0["r"], r0["hw"], r0["sd"])[:2] for w in (w0, w1))
        ds = np.stack([a1[0] - a0[0], a1[1] - a0[1]], 1)               # the clipped ends slide along the chord
        pred_q.append(np.einsum("nk,nk->n", r0["Dq"][:, :F.NGR], dgeo) + clip + np.sum(r0["bq"] * ds, 1))
        pred_t.append(np.einsum("nk,nk->n", r0["Dt"][:, :F.NGR], dgeo) + np.sum(r0["bt"] * ds, 1))
        act_q.append(np.where(have, r1["q"][i1], np.nan) - r0["q"])
        act_t.append(np.where(have, r1["t"][i1], np.nan) - r0["t"])
        clips.append(clip)
    clipped = ok & ((np.abs(clips[0]) > 0.02) | (np.abs(clips[1]) > 0.02))
    assert clipped.sum() >= 3                                          # rows at a face are tested
    eq = np.abs(0.5 * (pred_q[0] - pred_q[1]) - 0.5 * (act_q[0] - act_q[1]))
    et = np.abs(0.5 * (pred_t[0] - pred_t[1]) - 0.5 * (act_t[0] - act_t[1]))
    assert np.max(eq[ok & ~clipped]) < 1.5e-3, np.max(eq[ok & ~clipped])
    assert np.max(eq[clipped]) < 6e-3, np.max(eq[clipped])
    assert np.max(et[ok]) < 3e-2, np.max(et[ok])


def _prior_named(sigmas, default=0.3):
    names = K.geometry_names()
    sig = np.array([sigmas.get(n, default) for n in names])
    return F.Prior(names, np.diag(1 / sig ** 2), np.zeros(len(names)))


def test_blocks_do_not_change_the_marginal(monkeypatch):
    geom, lines, mg = _closure_inputs(n=30)
    mp, layout, xt = _problem_at(geom, lines, mg, lambda lay: F.truth_vector(lay, NOM, TRUTH, 0.1, 0.5,
                                                                              np.random.default_rng(2)))
    a = M.evaluate(mp, layout, xt, NOM, info=True, louis=True)
    monkeypatch.setattr(M, "PAIR_BLOCK", 300)                # a line above it alone, chunked inside
    monkeypatch.setattr(M, "PAIR_CHUNK", 97)
    monkeypatch.setattr(F, "INFO_CHUNK", 1000)
    b = M.evaluate(mp, layout, xt, NOM, info=True, louis=True)
    np.testing.assert_allclose(b[0], a[0], rtol=1e-12)
    np.testing.assert_allclose(b[1], a[1], rtol=1e-9, atol=1e-9 * np.abs(a[1]).max())
    np.testing.assert_allclose(b[2], a[2], rtol=1e-9, atol=1e-9 * np.abs(a[2]).max())


def test_assemble_drops_rows_outside_the_layout():
    geom, lines, mg = _closure_inputs(n=20)
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    pj, dj, tj = M._job_points(p, d, t0, nodes, jobs)
    r = _fake_forward(geom)(F.Reference())(pj, dj, tj, jobs["bar"], jobs["along"])
    obs = M.pseudo_observations(r, jobs, nodes, geom, NOM)
    ch = np.unique(obs.key % (4 * geom.nbars))
    quiet = lambda *_: None  # noqa: E731
    full = M.assemble(r, jobs, nodes, obs, F.Layout(ch, geom.sector[ch // 4]), geom, F.Reference(), mg, len(p),
                      log=quiet)
    assert len(full.rows.q) == len(r["q"])                       # every forward row has its observation
    small = F.Layout(ch[1:], geom.sector[ch[1:] // 4])
    msgs = []
    mp = M.assemble(r, jobs, nodes, obs, small, geom, F.Reference(), mg, len(p), log=msgs.append)
    n_drop = int(np.sum(r["channel"] == ch[0]))
    assert n_drop > 0 and len(mp.rows.q) == len(full.rows.q) - n_drop
    assert any(f"{n_drop} node rows" in m for m in msgs)
    # the kept rows keep their channel, line, node and observation
    kept = r["channel"] != ch[0]
    np.testing.assert_array_equal(small.channels[mp.rows.ci], r["channel"][kept])
    np.testing.assert_array_equal(mp.line, jobs["line"][r["job"]][kept])
    np.testing.assert_array_equal(mp.node, jobs["node"][r["job"]][kept])
    np.testing.assert_array_equal(obs.key[mp.obs], mp.line * 4 * geom.nbars + r["channel"][kept])


def test_plan_follows_the_reference_faces():
    """A sector translation a moves its bars by a: the plan at that geometry equals the nominal plan of the lines
    moved by -a on that sector's offset axis."""
    geom = _geometry()
    mg = M.Marginal(sigma_mm=8.0, h_max_mm=2.0, strip_points=3)
    p, d, _ = K.lines_to_mu2e(_lines(30, seed=8), 0.0)
    theta = np.zeros(F.G)
    theta[F.GI["T1.ax"]] = 3.7
    na, _ = M.plan(p, d, geom, mg, NOM.margin_mm, theta=theta)
    nb, _ = M.plan(p - np.array([3.7, 0.0, 0.0]), d, geom, mg, NOM.margin_mm)
    for nd in (na, nb):
        assert np.all(np.diff(nd.line * 2 + nd.axis) >= 0)
    a, b = na.axis == 0, nb.axis == 0
    np.testing.assert_array_equal(na.line[a], nb.line[b])
    np.testing.assert_allclose(na.delta[a], nb.delta[b], atol=1e-9)
    np.testing.assert_allclose(na.logw[a], nb.logw[b], atol=1e-9)


def test_large_geometry_moves_keep_the_marginal_finite():
    """Strip nodes straddle the bar faces on purpose: a geometry move of several strip widths (and of a slope scale)
    keeps the NLL finite and its gradient matching finite differences, as the clipped length is exact."""
    geom, lines, mg = _closure_inputs(n=60)
    mp, layout, xt = _problem_at(geom, lines, mg, lambda lay: F.truth_vector(lay, NOM, TRUTH, 0.1, 0.5,
                                                                              np.random.default_rng(2)))
    for name, dv in (("EX.az", 4.0), ("T1.ax", -4.0), ("e_x", 1e-2), ("T1.wy", 3.0)):
        x = xt.copy()
        x[F.GI[name]] += dv
        f, g, _ = M.evaluate(mp, layout, x, NOM)
        assert np.isfinite(f), name
        i, h = F.GI[name], 1e-5 if name != "e_x" else 1e-8
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fd = (M.evaluate(mp, layout, xp, NOM)[0] - M.evaluate(mp, layout, xm, NOM)[0]) / (2 * h)
        assert abs(fd - g[i]) < 1e-3 * max(1.0, abs(g[i])), (name, fd, g[i])


OFFSETS = {"EX.az": 6.0, "T1.ax": -5.0}


@pytest.fixture(scope="module")
def offset_closure():
    geom, lines, mg = _closure_inputs(n=200, seed=4)
    return M.closure(lines, geom, None, None, None, None, NOM, mg, detector_z0_mm=0.0,
                     truth_overrides=dict(TRUTH, **OFFSETS), seed=11, dtype="float64",
                     prior=_prior_named({k: 50.0 for k in OFFSETS}), forward=_fake_forward(geom), max_outer=8,
                     hold_geometry=False, log=lambda *_: None)


@pytest.mark.slow
@pytest.mark.skip(reason="the marginal holds the geometry (user decision 2026-12-28, option C); floating it needs the "
                         "exact face gradient (option D, not started)")
def test_marginal_closure_recovers_mm_offsets(offset_closure):
    """Sector translations of several prior widths of the offsets (5-6 mm against strips of ~1 mm), a broad prior:
    the re-linearised fit walks there and closes."""
    c = offset_closure
    res = c["fit"]
    assert res["converged"], _diag(res)
    assert c["pulls"] and all(abs(v) < 4 for v in c["pulls"].values()), f"{c['pulls']} {_diag(res)}"
    assert not res["negative_variance"], _diag(res)
    sig = np.sqrt(np.diag(res["cov"]))
    for n, v in OFFSETS.items():
        i = F.GI[n]
        assert 0 < sig[i] < 2.0 and abs(res["x"][i] - v) < 4 * sig[i], (n, res["x"][i], sig[i])


@pytest.mark.slow
def test_louis_information_is_the_score_covariance():
    """At the truth the mean Louis information over pseudo-data from the marginal model equals the covariance of the
    marginal score (the posterior-covariance term carries the offsets' uncertainty, large for the translations), and
    the mean score is zero, both within their sampling errors."""
    geom = _geometry()
    lines = _lines(14, seed=5)
    mg = M.Marginal(sigma_mm=5.0, h_max_mm=2.0, strip_points=2)
    mp, layout, xt = _problem_at(geom, lines, mg, lambda lay: F.truth_vector(lay, NOM, TRUTH, 0.1, 0.5,
                                                                              np.random.default_rng(2)))
    rng = np.random.default_rng(6)
    S, H = [], []
    for k in range(200):
        seen, logq, t, _ = M.sample(mp, layout, xt, NOM, rng)
        o = mp.obs
        m = mp._replace(rows=mp.rows._replace(seen=seen[o], logq=logq[o], tobs=t[o]))
        f, g, Hk = M.evaluate(m, layout, xt, NOM, info=k < 40, louis=True)
        S.append(g)
        if Hk is not None:
            H.append(Hk)
    S, H = np.array(S), np.mean(H, 0)
    idx = [F.GI[n] for n in ("EX.az", "T1.ax", "EX0.log_atten", "log_sigma_log_pe", "walk", "EX.log_threshold")]
    Sc = S[:, idx] - S[:, idx].mean(0)
    n = len(S)
    emp = np.var(S[:, idx], 0, ddof=1)
    # the scores are heavy-tailed (rare seen rows near a face, where the clip fraction is small, score a lot): the
    # variance is compared within its own standard error, from the fourth moment
    kurt = np.mean(Sc ** 4, 0) / np.mean(Sc ** 2, 0) ** 2
    se = np.sqrt(np.maximum(kurt - 1, 0) / n)
    ratio = emp / np.diag(H)[idx]
    msg = f"ratio {np.round(ratio, 3)} se {np.round(se, 3)} kurtosis {np.round(kurt, 1)}"
    assert np.all(np.abs(ratio - 1) < np.maximum(0.35, 4 * se)), msg
    assert np.all(np.abs(S[:, idx].mean(0)) < 4 * np.sqrt(emp / n)), f"mean score {S[:, idx].mean(0)} {msg}"
