"""Expected-mode CRV response (response.expected) and the expected-mode EX fit (objective.ex_expected).

Synthetic lookup tables (exponential attenuation, a delay that grows with the distance to the SiPM end) and a
synthetic EX layer; no Mu2e assets. Closure against the sampled chain (photons.make_photons, sipm.simulate),
float32 against float64, finite-difference gradient checks (hepsimlib.testing.gradcheck), no recompile when the
parameters change, and a fit closure on crossings drawn from the expected model.
"""
import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.expected")
jax.config.update("jax_enable_x64", True)

from hepsimlib.testing.gradcheck import check_gradient  # noqa: E402

from crvfastsim.geometry import CRVGeometry  # noqa: E402
from crvfastsim.objective import ex_expected as XE  # noqa: E402
from crvfastsim.response import expected as EXP  # noqa: E402
from crvfastsim.response import lookup, photons as PH, sipm  # noqa: E402

HALF_LENGTH, ATT_MM, SPEED = 1000.0, 3000.0, 160.0


def _table(seed=0):
    rng = np.random.default_rng(seed)
    edges = {"x": np.linspace(0, 10, 5), "y": np.linspace(-26, 26, 9), "z": np.linspace(-HALF_LENGTH, HALF_LENGTH, 21),
             "beta": np.linspace(0.4, 1, 4), "theta": np.linspace(0, np.pi, 5), "phi": np.linspace(0, np.pi, 4),
             "r": np.linspace(0, 0.7, 4)}
    zc = 0.5 * (edges["z"][1:] + edges["z"][:-1])
    D, E = 40, 3

    def tab(shape, p0, zax):
        n = int(np.prod(shape))
        z = np.broadcast_to(zc.reshape([-1 if i == zax else 1 for i in range(len(shape))]), shape).ravel()
        d = z + HALF_LENGTH
        prob = p0 * np.exp(-d / ATT_MM) * rng.uniform(0.8, 1.2, n)
        j = np.arange(D)
        centre = 4.0 + d / SPEED
        w = np.rint(40 * np.exp(-0.5 * ((j[None, :] - centre[:, None]) / 2.5) ** 2)).astype(np.uint8)
        w[:, 0] = np.maximum(w[:, 0], 1)
        e = rng.integers(0, 40, (n, E)).astype(np.uint8)
        return lookup.Table(prob.astype(np.float32), w, w.sum(1, dtype=np.int32), e, e.sum(1, dtype=np.int32))

    nx, ny, nz = 4, 8, 20
    # bin order as arrivals.ORDER (slowest first): scint (x, y, z), ckscint (x, y, z, beta), ckfiber (beta, theta, phi,
    # r, z)
    T = {"scint": tab((nx, ny, nz), 0.004, 2), "ckscint": tab((nx, ny, nz, 3), 0.004, 2),
         "ckfiber": tab((3, 4, 3, 3, nz), 0.02, 4)}
    return lookup.LookupTable("LookupTable_synth", (6, 0), 0, 9.64, 25.42, HALF_LENGTH, 26.0, 2.0, 1.0, 0.7, 1.75,
                              0.126, 0.0, np.array([[0.5, 0], [1, 20.0]]), np.array([[0.5, 0], [1, 20.0]]), edges, T)


def _geometry(nbars=4):
    # EX layer: bars along Mu2e x (length), thickness along y, width along z (as test_ex_calibration)
    return CRVGeometry(["EX"], np.zeros(nbars, int), np.zeros(nbars, int), np.zeros(nbars, int), np.arange(nbars),
                       np.c_[np.zeros(nbars), np.full(nbars, 100.0), 52.0 * np.arange(nbars)],
                       np.tile([HALF_LENGTH, 9.64, 25.42], (nbars, 1)), np.tile([1, 2, 0], (nbars, 1)))


def _config(photon_yield_scale=0.5):
    return PH.ResponseConfig(sectors={"EX": PH.SectorConfig("synth", 0, 39794.0)}, photon_yield_scale=photon_yield_scale,
                             atten_ratio={"EX": 0.9}, speed_ratio={"EX": 1.1})


def _steps(geom, n, seed=1):
    """One vertical muon step per crossing (through the thickness), at random positions along and across the bar."""
    rng = np.random.default_rng(seed)
    bar = rng.integers(0, geom.nbars, n)
    c = geom.center[bar]
    x = rng.uniform(-0.9, 0.9, n) * HALF_LENGTH
    z = c[:, 2] + rng.uniform(-18, 18, n)
    slope = rng.normal(0, 0.2, n)
    y0, y1 = c[:, 1] - 9.64, c[:, 1] + 9.64
    a = np.c_[x - slope * 9.64, y0, z]
    b = np.c_[x + slope * 9.64, y1, z]
    ln = np.linalg.norm(b - a, axis=1)
    u = (b - a) / ln[:, None]
    t = rng.uniform(50, 150, n)
    return pd.DataFrame(dict(bar=bar, x0=a[:, 0], y0=a[:, 1], z0=a[:, 2], x1=b[:, 0], y1=b[:, 1], z1=b[:, 2],
                             px0=1000 * u[:, 0], py0=1000 * u[:, 1], pz0=1000 * u[:, 2], p1=np.full(n, 1000.0),
                             t0=t, t1=t + ln / 299.8, edep=0.2 * ln, len=ln)), np.full(n, 13)


@pytest.fixture(scope="module")
def setup():
    geom, cfg, L = _geometry(), _config(), _table()
    steps, pdg = _steps(geom, 12)
    event = np.arange(len(steps))
    tables = {"synth": L}
    rows = EXP.build_rows(steps, pdg, geom, cfg, tables, event=event)
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    return dict(geom=geom, cfg=cfg, tables=tables, steps=steps, pdg=pdg, event=event, rows=rows, pmap=pmap,
                scfg=sipm.SiPMConfig())


def _params(s, **kw):
    p = EXP.params_from_config(s["cfg"], s["scfg"], s["geom"], np.zeros(4 * s["geom"].nbars))
    return p._replace(**kw)


def _sampled_photons(s, reps, seed=10):
    """Per slot: mean photon count and mean arrival time over ``reps`` sampled runs, and the arrivals of each run."""
    slots = s["rows"].slots
    key = slots[:, 0] * 10_000 + slots[:, 1]
    n = np.zeros((reps, len(slots)))
    tsum = np.zeros(len(slots))
    runs = []
    for r in range(reps):
        step, chan, t = PH.make_photons(s["steps"], s["pdg"], s["geom"], s["cfg"], s["tables"],
                                        np.zeros(4 * s["geom"].nbars), np.random.default_rng(seed + r))
        k = np.searchsorted(key, s["event"][step] * 10_000 + chan)
        n[r] = np.bincount(k, minlength=len(slots))
        tsum += np.bincount(k, t, minlength=len(slots))
        runs.append((k, t))
    return n, tsum / np.maximum(n.sum(0), 1), runs


@pytest.mark.slow
def test_nearest_arrivals_are_the_sampled_mean(setup):
    s = setup
    resp = EXP.ExpectedResponse(s["rows"], s["tables"], s["pmap"], s["scfg"], interpolation="nearest")
    out = resp(_params(s))
    n, tmean, _ = _sampled_photons(s, 100)
    mu, err = n.mean(0), n.std(0, ddof=1) / np.sqrt(len(n))
    exp = np.asarray(out["arrivals"])
    assert np.all(mu > 20)
    pull = (exp - mu) / np.maximum(err, 1e-9)
    assert np.max(np.abs(pull)) < 5, pull
    assert abs(exp.sum() / mu.sum() - 1) < 4 * np.sqrt(np.sum(err ** 2)) / mu.sum()
    # mean arrival time: within 5 x the spread of the mean (arrival times scatter by a few ns)
    assert np.max(np.abs(np.asarray(out["time"]) - tmean)) < 0.3


@pytest.mark.slow
def test_expected_charge_matches_the_sampled_sipm(setup):
    s = setup
    resp = EXP.ExpectedResponse(s["rows"], s["tables"], s["pmap"], s["scfg"], interpolation="nearest")
    out = resp(_params(s))
    reps = 40
    _, _, runs = _sampled_photons(s, reps, seed=100)
    pe = np.zeros(len(s["rows"].slots))
    for r, (k, t) in enumerate(runs):
        q = sipm.simulate(k, t, np.arange(len(k)), s["pmap"], s["scfg"], np.random.default_rng(1000 + r))
        pe += np.bincount(q["chan"], q["pe"], minlength=len(pe))
    pe /= reps
    ratio = np.asarray(out["pe"]) / pe
    assert np.all(np.abs(ratio - 1) < 0.05), ratio
    assert abs(np.asarray(out["pe"]).sum() / pe.sum() - 1) < 0.02


def test_float32_matches_float64(setup):
    s = setup
    o = {dt: EXP.ExpectedResponse(s["rows"], s["tables"], s["pmap"], s["scfg"], dtype=dt)(_params(s))
         for dt in ("float32", "float64")}
    assert np.asarray(o["float32"]["pe"]).dtype == np.float32
    np.testing.assert_allclose(np.asarray(o["float32"]["pe"]), np.asarray(o["float64"]["pe"]), rtol=2e-4)
    np.testing.assert_allclose(np.asarray(o["float32"]["time"]), np.asarray(o["float64"]["time"]), atol=2e-3)


def test_no_recompile_when_parameters_change(setup):
    s = setup
    resp = EXP.ExpectedResponse(s["rows"], s["tables"], s["pmap"], s["scfg"])
    a = resp(_params(s))
    b = resp(_params(s, photon_yield_scale=np.float64(0.6), overvoltage=np.float64(3.3),
                     atten_ratio=np.full(s["geom"].nbars, 1.05)))
    assert resp._fn._cache_size() == 1
    assert not np.allclose(np.asarray(a["pe"]), np.asarray(b["pe"]))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gradients_match_finite_differences(setup, dtype):
    s = setup
    resp = EXP.ExpectedResponse(s["rows"], s["tables"], s["pmap"], s["scfg"], dtype=dtype)
    base = _params(s)
    nb = s["geom"].nbars
    w = np.linspace(0.5, 1.5, len(s["rows"].slots))
    import jax.numpy as jnp

    def f(v):
        p = base._replace(photon_yield_scale=v[0], atten_ratio=jnp.full(nb, v[1]), speed_ratio=jnp.full(nb, v[2]),
                          overvoltage=v[3], cross_talk=v[4], gain=jnp.full(4 * nb, v[5]))
        o = resp._fn(tuple(p), resp._fixed, resp.rows.t_ref)
        return jnp.sum(w * jnp.log(o["pe"])) + 0.01 * jnp.sum(w * o["time"])

    check_gradient(f, np.array([0.5, 0.9, 1.1, 3.0, 0.04, 1.0]), dtype=dtype).assert_ok()


# ---------------------------------------------------------------------------------------------------------------
# Expected-mode EX fit

def _observations(geom, n_cross, seed=3):
    """EX observation rows (ex_observations layout) for vertical crossings of the synthetic layer."""
    rng = np.random.default_rng(seed)
    bar = rng.integers(0, geom.nbars, n_cross)
    c = geom.center[bar]
    x = rng.uniform(-0.85, 0.85, n_cross) * HALF_LENGTH
    z = c[:, 2] + rng.uniform(-15, 15, n_cross)
    slope = rng.normal(0, 0.15, n_cross)
    a = np.c_[x - slope * 9.64, c[:, 1] - 9.64, z]
    b = np.c_[x + slope * 9.64, c[:, 1] + 9.64, z]
    sign = np.array([1., -1., 1., -1.])
    rep = lambda v: np.repeat(v, 4, axis=0)   # noqa: E731
    chan = (4 * bar[:, None] + np.arange(4)).ravel()
    distance = (HALF_LENGTH + x[:, None] * sign).ravel()
    return dict(channel=chan, crossing=rep(np.arange(n_cross)), chord_in_mm=rep(a), chord_out_mm=rep(b),
                track_time_ns=rep(rng.uniform(80, 120, n_cross)), distance_mm=distance,
                eligible=np.ones(len(chan), bool), threshold_pe=np.full(len(chan), 8.0),
                time_half_width_ns=np.full(len(chan), 25.0), path_mm=rep(np.linalg.norm(b - a, axis=1)))


@pytest.mark.slow
def test_ex_expected_fit_closure():
    geom, cfg, L = _geometry(), _config(0.06), _table()          # dim light: a third to a half of the SiPMs miss
    tables = {"synth": L}
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    obs = _observations(geom, 600)
    rows = np.arange(len(obs["channel"]))
    fwd = XE.ExpectedForward(obs, rows, geom, cfg, sipm.SiPMConfig(), tables, pmap)
    truth = np.array([0.08, -0.12, 0.06])
    f, _ = fwd.value(truth)
    rng = np.random.default_rng(4)
    nch = 4 * geom.nbars
    g = rng.normal(0, 0.08, nch)
    o = rng.normal(0, 0.5, nch)
    g -= g.mean()
    sq, st = 0.3, 1.5
    ch = obs["channel"]
    lq = f[:, 0] - 0.5 * sq ** 2 + g[ch] + sq * rng.standard_normal(len(ch))
    tm = f[:, 1] + 2.0 + o[ch] + st * rng.standard_normal(len(ch))
    centre = f[:, 1] + 2.0
    pe = np.exp(lq)
    seen = (pe >= obs["threshold_pe"]) & (np.abs(tm - centre) <= obs["time_half_width_ns"])
    obs.update(seen=seen, pe=np.where(seen, pe, np.nan), time_ns=np.where(seen, tm, np.nan),
               nominal_log_pe=f[:, 0], nominal_time_ns=centre)
    assert 0.3 < seen.mean() < 0.97
    out = XE.fit(obs, fwd, excess_noise=0.0, walk=False)
    assert out["converged"]
    phi = np.array([out["phi"][k] for k in XE.PHI])
    err = np.array([out["phi_errors"][k] for k in XE.PHI])
    assert np.all(err > 0) and np.all(np.isfinite(err))
    pull = (phi - truth) / err
    assert np.all(np.abs(pull) < 4), (phi, truth, err)
    assert abs(out["sigma_log_pe"] - sq) < 0.05 and abs(out["sigma_time_ns"] - st) < 0.15


def test_ex_expected_forward_jacobian(setup):
    geom, cfg, L = _geometry(), _config(), _table()
    obs = _observations(geom, 20)
    fwd = XE.ExpectedForward(obs, np.arange(len(obs["channel"])), geom, cfg, sipm.SiPMConfig(), {"synth": L},
                             setup["pmap"])
    J = fwd.jacobian(np.zeros(3))
    h = 1e-5
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        fd = (fwd.value(e)[0] - fwd.value(-e)[0]) / (2 * h)
        np.testing.assert_allclose(J[:, :, k], fd, rtol=1e-5, atol=1e-7)
    # yield moves log PE by ~1 (saturation below), attenuation and speed move it with distance
    assert np.all(J[:, 0, 0] > 0.5) and np.all(J[:, 0, 0] <= 1.0 + 1e-9)
    assert np.corrcoef(J[:, 1, 2], obs["distance_mm"])[0, 1] < -0.9


def _linear_design(jensen, seed=11, n=400, nchan=6):
    """A linearized EX design (ex_response._design's fields plus the per-row coefficients) with some pulses seen."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nchan, n)
    q0 = rng.uniform(1.5, 4.0, n)
    t0 = rng.uniform(90, 110, n)
    J = np.zeros((n, 2, XE.NP))
    J[:, 0, 0] = -rng.uniform(0.1, 1.0, n)
    J[:, 1, 1] = rng.uniform(1.0, 5.0, n)
    lq = q0 + 0.4 * rng.standard_normal(n)
    tm = t0 + 1.5 * rng.standard_normal(n)
    seen = (lq > np.log(8.0)) & (np.abs(tm - t0) < 4.0)
    d = dict(index=idx, x=rng.uniform(0, 2, n), q0=q0, t0=t0, lthr=np.full(n, np.log(8.0)), lo=t0 - 4.0,
             hi=t0 + 4.0, seen=seen, lpe=np.where(seen, lq, 0.0), tm=np.where(seen, tm, t0), C=XE._coef(J),
             jensen=jensen)
    theta = np.r_[0.02, -0.03, np.log(0.4), np.log(1.5), 0.1, 0.6, rng.normal(0, 0.05, nchan),
                  rng.normal(0, 0.3, nchan)]
    return d, theta, nchan, float(np.median(lq[seen]))


@pytest.mark.parametrize("reml", [False, True])
@pytest.mark.parametrize("jensen", [True, False])
def test_ex_expected_likelihood_derivatives(jensen, reml):
    """The linearized NLL's analytic gradient and its assembled Hessian (the Fisher information) against finite
    differences in every parameter: with the log-normal mean match in the row model, sigma_0, the excess noise and
    the gains enter mu_q through sigma_q^2 / 2, and the gradient and Hessian carry that dependence; so does the
    Cox-Reid adjustment's -(log sigma_q + log sigma_t) per channel."""
    d, theta, nchan, ref = _linear_design(jensen)
    if reml:
        d["reml_w"] = XE._reml_weights(d, nchan)
        assert np.isclose(d["reml_w"].sum(), len(np.unique(d["index"][d["seen"]])))
    assert 0.2 < d["seen"].mean() < 0.9
    value = lambda t: XE._nll(t, d, nchan, ref)[0].sum()  # noqa: E731
    grad = lambda t: XE._nll(t, d, nchan, ref)[1]  # noqa: E731
    g = grad(theta)
    H = XE._hessian(theta, d, nchan, ref, np.ones(XE.NG, bool))
    h = 1e-6
    fd_g, fd_H = np.zeros_like(g), np.zeros_like(H)
    for k in range(len(theta)):
        e = np.zeros(len(theta))
        e[k] = h
        fd_g[k] = (value(theta + e) - value(theta - e)) / (2 * h)
        fd_H[:, k] = (grad(theta + e) - grad(theta - e)) / (2 * h)
    np.testing.assert_allclose(g, fd_g, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(H, fd_H, rtol=1e-4, atol=1e-5 * np.abs(H).max())
    if jensen:   # the coupling of sigma_0 to the gains: zero without the mean match, present with it
        d0 = dict(d, jensen=False)
        H0 = XE._hessian(theta, d0, nchan, ref, np.ones(XE.NG, bool))
        assert not np.allclose(H[XE.NP, XE.NG:XE.NG + nchan], H0[XE.NP, XE.NG:XE.NG + nchan], rtol=1e-3)


def _incidental_design(seed=5, nchan=400, per=5, sigma0=0.7, sigma_t=1.5):
    """Many channels with a few crossings each, drawn from the linearized row model with the log-normal mean match
    (no walk, no excess noise, J_yield = 1): the gains are incidental parameters."""
    rng = np.random.default_rng(seed)
    n = nchan * per
    idx = np.repeat(np.arange(nchan), per)
    g = rng.normal(0, 0.1, nchan)
    g -= g.mean()
    o = rng.normal(0, 0.3, nchan)
    q0 = rng.uniform(2.5, 4.0, n)
    t0 = rng.uniform(90, 110, n)
    lq = q0 + g[idx] - 0.5 * sigma0 ** 2 + sigma0 * rng.standard_normal(n)
    tm = t0 + o[idx] + sigma_t * rng.standard_normal(n)
    lthr = np.full(n, np.log(8.0))
    seen = (lq >= lthr) & (np.abs(tm - t0) <= 4.0)
    J = np.zeros((n, 2, XE.NP))
    J[:, 1, 1] = 1.0
    d = dict(index=idx, x=np.zeros(n), q0=q0, t0=t0, lthr=lthr, lo=t0 - 4.0, hi=t0 + 4.0, seen=seen,
             lpe=np.where(seen, lq, 0.0), tm=np.where(seen, tm, t0), C=XE._coef(J), jensen=True)
    theta = np.r_[0., 0., np.log(sigma0), np.log(sigma_t), 0., 0., np.zeros(nchan), o]
    free = np.ones(len(theta), bool)
    free[:XE.NP] = False
    free[XE.NP + 2:XE.NG] = False                 # walk and excess noise held at their (zero) truth
    return d, theta, free, nchan, float(np.median(lq[seen]))


def test_ex_expected_reml_removes_the_incidental_width_bias():
    """Neyman-Scott: with ~5 crossings per channel the unadjusted fit's sigma_0 is low by ~(channels / seen rows)
    in variance, and through the log-normal mean match the mean log gain (the light yield's gauge) is pulled low by
    half that variance; the Cox-Reid adjustment recovers both."""
    sigma0 = 0.7
    d, theta, free, nchan, ref = _incidental_design(sigma0=sigma0)
    assert 0.8 < d["seen"].mean() < 0.95
    out = {}
    for reml in (False, True):
        dd = dict(d, reml_w=XE._reml_weights(d, nchan) if reml else None)
        t, free_t, held, info = XE._inner(theta.copy(), free, dd, nchan, ref)
        if not info["max_scaled_gradient"] < 1e-2:
            H0 = XE._hessian(theta, dd, nchan, ref, free[:XE.NG])
            g = XE._nll(t, dd, nchan, ref)[1]
            bad = [(int(k), float(H0[k, k]), float(g[k])) for k in np.flatnonzero(free_t) if not H0[k, k] > 0]
            raise AssertionError(dict(reml=reml, info=info, held=held, nonpositive_curvature=bad[:10], n_bad=len(bad),
                                      widths=np.exp(t[XE.NP:XE.NP + 2]).tolist()))
        out[reml] = (np.exp(t[XE.NP]) / sigma0, float(t[XE.NG:XE.NG + nchan].mean()))
    (s_raw, g_raw), (s_adj, g_adj) = out[False], out[True]
    # sigma_0: statistical error ~ 1/sqrt(2 x seen rows) ~ 0.017 relative; the raw fit is low by ~12%
    assert s_raw < 0.95 and abs(s_adj - 1) < 0.05, out
    # the mean log gain moves by half the recovered variance (paired: the same toys, nearly noise-free) ...
    shift = 0.5 * sigma0 ** 2 * (s_adj ** 2 - s_raw ** 2)
    assert shift > 0.025 and abs((g_adj - g_raw) - shift) < 0.25 * shift, (out, shift)
    # ... and the adjusted one is unbiased within ~3 x its statistical error (~0.017)
    assert abs(g_adj) < 0.05, out


def test_expected_response_reports_clamped(setup):
    """ExpectedResponse returns the count of substeps whose arrival probability exceeds one, where the sampled chain
    clamps it (none at the nominal synthetic response, some when the yield is scaled far up)."""
    s = setup
    resp = EXP.ExpectedResponse(s["rows"], s["tables"], s["pmap"], s["scfg"])
    out = resp(_params(s))
    assert np.asarray(out["clamped"]).shape == () and int(out["clamped"]) == 0
    p = _params(s)
    assert int(resp(p._replace(photon_yield_scale=p.photon_yield_scale * 1e3))["clamped"]) > 0
