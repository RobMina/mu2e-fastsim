"""K3 detection layer (objective.k3_detection): the per-sector continuous-threshold turn-on (closure on sampled
rows at known parameters, analytic gradients = finite differences, JAX twin in float32 and float64, binned table)
and the background remainder after the dark-count physics (Borel tail, closure, censoring at zero)."""
import numpy as np
import pytest

from hepsimlib.likelihood import detection as D  # a pinned dependency: a broken environment must fail, not skip
from hepsimlib.testing import assert_gradient

from crvfastsim.objective import k3_detection as K3

NSEC = 3
TRUTH = K3.pack([3.5, 4.5, 6.0], 1.0, 0.02)


def _rows(rng, n):
    mu = np.exp(rng.uniform(np.log(0.5), np.log(30.0), n))
    sector = rng.integers(0, NSEC, n)
    return mu, sector


def test_turn_on_closure_at_known_parameters():
    rng = np.random.default_rng(21)
    mu, sector = _rows(rng, 5000)
    seen = K3.sample_seen(rng, mu, sector, TRUTH, NSEC)
    fit = K3.fit_turn_on(mu, sector, seen, NSEC)
    assert fit["success"], fit["message"]
    pull = (fit["theta"] - TRUTH) / fit["sigma"]
    assert np.all(np.abs(pull) < 4), (fit["theta"], fit["sigma"], pull)
    # a fixed width and plateau: only the thresholds float
    fixed = K3.fit_turn_on(mu, sector, seen, NSEC, fix_width=1.0, fix_inefficiency=0.02)
    assert np.all(np.isnan(fixed["sigma"][NSEC:])) and np.all(np.isfinite(fixed["sigma"][:NSEC]))
    assert np.all(np.abs(fixed["threshold_pe"] - TRUTH[:NSEC]) < 4 * fixed["sigma"][:NSEC])
    # the binned table agrees with the fitted model
    edges = np.geomspace(0.5, 30.0, 9)
    tab = K3.turn_on_table(mu, sector, seen, NSEC, edges, theta=fit["theta"])
    assert tab["rows"].sum() == len(mu)
    err = np.sqrt(tab["model"] * (1 - tab["model"]) / tab["rows"]) + 1e-3
    assert np.all(np.abs(tab["efficiency"] - tab["model"]) < 5 * err)


def test_threshold_at_its_lower_bound_does_not_crash():
    rng = np.random.default_rng(17)
    mu, sector = _rows(rng, 1500)
    truth = K3.pack([0.5, 4.5, 6.0], 1.0, 0.02)
    seen = K3.sample_seen(rng, mu, sector, truth, NSEC)
    seen[(sector == 0)] = True                       # sector 0 sees everything: its threshold runs to the floor
    fit = K3.fit_turn_on(mu, sector, seen, NSEC, fix_inefficiency=0.02)
    assert fit["at_bound"][0] and fit["threshold_pe"][0] == pytest.approx(0.5)
    assert np.all(np.isfinite(fit["theta"]))
    # bound parameters are held for the errors (NaN sigma); the other sectors' thresholds keep finite errors.
    # The width may also end on its floor here (sector 0 is a step), so it is not asserted finite.
    assert np.all(np.isnan(fit["sigma"][fit["at_bound"]])) and np.all(np.isfinite(fit["sigma"][1:NSEC]))
    bad = seen.copy()
    bad[0], mu0 = True, mu.copy()
    mu0[0] = 0.0
    with pytest.raises(ValueError, match="mu <= 0"):
        K3.fit_turn_on(mu0, sector, bad, NSEC)
    with pytest.raises(ValueError, match="start needs"):
        K3.fit_turn_on(mu, sector, seen, NSEC, start=np.zeros(NSEC))
    with pytest.raises(ValueError):
        K3.fit_turn_on(mu, sector, seen, NSEC, fix_width=20.0)
    with pytest.raises(ValueError):
        K3.fit_turn_on(mu, sector, seen, NSEC, fix_inefficiency=0.0)
    edge = K3.fit_turn_on(mu, sector, seen, NSEC, fix_width=K3.MIN_WIDTH_PE, fix_inefficiency=K3.MAX_INEFFICIENCY)
    assert edge["width_pe"] == pytest.approx(K3.MIN_WIDTH_PE)


def test_sector_without_rows_keeps_its_start():
    rng = np.random.default_rng(5)
    mu, sector = _rows(rng, 1500)
    sector = np.where(sector == 2, 0, sector)
    seen = K3.sample_seen(rng, mu, sector, TRUTH, NSEC)
    fit = K3.fit_turn_on(mu, sector, seen, NSEC)
    assert np.isnan(fit["sigma"][2]) and fit["threshold_pe"][2] == 4.0


def test_turn_on_gradients_match_differences():
    rng = np.random.default_rng(8)
    mu, sector = _rows(rng, 200)
    seen = K3.sample_seen(rng, mu, sector, TRUTH, NSEC).astype(float)
    th = TRUTH + np.array([0.2, -0.3, 0.1, 0.15, -0.2])
    _, g, gmu = K3.turn_on_nll(th, mu, sector, seen, NSEC, grad=True)
    assert_gradient(lambda t: K3.turn_on_nll(t, mu, sector, seen, NSEC), th, g, rel_step=1e-6)
    i = np.arange(5)
    assert_gradient(lambda m: K3.turn_on_nll(th, np.r_[m, mu[5:]], sector, seen, NSEC), mu[i], gmu[i],
                    rel_step=1e-6)
    with pytest.raises(ValueError):
        K3.turn_on_nll(th, mu, sector + NSEC, seen, NSEC)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_turn_on_jax_twin(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    previous = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        rng = np.random.default_rng(9)
        mu, sector = _rows(rng, 128)
        seen = K3.sample_seen(rng, mu, sector, TRUTH, NSEC).astype(float)
        ref, gref, gmu = K3.turn_on_nll(TRUTH, mu, sector, seen, NSEC, grad=True)
        f = jax.jit(lambda t, m: K3.turn_on_nll(t, m, jnp.asarray(sector), jnp.asarray(seen, dtype), NSEC))
        jt, jm = jnp.asarray(TRUTH, dtype), jnp.asarray(mu, dtype)
        out = f(jt, jm)
        assert out.dtype == dtype
        tol = 1e-10 if dtype == "float64" else 3e-4
        np.testing.assert_allclose(float(out), ref, rtol=tol)
        gt, gm = jax.grad(f, argnums=(0, 1))(jt, jm)
        gtol = 1e-8 if dtype == "float64" else 5e-3
        np.testing.assert_allclose(np.asarray(gt, np.float64), gref, rtol=gtol, atol=gtol * np.abs(gref).max())
        np.testing.assert_allclose(np.asarray(gm, np.float64), gmu, rtol=gtol, atol=gtol * np.abs(gmu).max())
    finally:
        jax.config.update("jax_enable_x64", previous)


# ------------------------------------------------------------------------------------------------ background
def test_dark_known_rate():
    r = K3.dark_known_rate(1e-4, 0.05, 1.0)
    np.testing.assert_allclose(r, 1e-4, rtol=1e-12)              # every avalanche passes a 1 PE threshold
    t = np.array([1.0, 1.5, 2.0, 3.5, 5.0])
    rates = K3.dark_known_rate(1e-4, 0.05, t)
    assert np.all(np.diff(rates) < 0)
    np.testing.assert_allclose(K3.dark_known_rate(1e-4, 0.05, 2.0, afterpulse_rate_per_ns=1e-6),
                               1e-4 * (1 - np.exp(-0.05)) + 1e-6, rtol=1e-10)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_dark_known_rate_jax(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    previous = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:
        lam = np.array([0.03, 0.06, 0.1])
        t = np.array([1.5, 2.5, 4.0])
        ref = K3.dark_known_rate(1e-4, lam, t, kmax=5)
        out = K3.dark_known_rate(jnp.asarray(1e-4, dtype), jnp.asarray(lam, dtype), jnp.asarray(t, dtype), kmax=5)
        assert out.dtype == dtype
        np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-10 if dtype == "float64" else 1e-4)
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_background_remainder_closure_and_censoring():
    rng = np.random.default_rng(13)
    nch = 120
    exposure = rng.uniform(2e6, 5e6, nch)                 # ns of open window
    known = K3.dark_known_rate(rng.uniform(5e-5, 2e-4, nch), rng.uniform(0.02, 0.08, nch), 2.5)
    template = rng.uniform(2e-6, 8e-6, nch)
    group = np.repeat([0, 1], nch // 2)
    scale = np.where(group == 0, 0.4, 0.0)
    counts = rng.poisson(exposure * (known + scale * template))
    fits = K3.fit_background_remainder(counts, exposure, known, template, group)
    assert set(fits) == {0, 1}
    f0 = fits[0]
    width = 0.5 * (f0.upper - f0.lower)
    assert not f0.censored and abs(f0.scale - 0.4) < 4 * width
    f1 = fits[1]
    assert f1.scale < 4 * 0.5 * (f1.upper - f1.lower) and f1.limit > f1.scale
    # one global scale, and the sampler
    g = K3.fit_background_remainder(counts, exposure, known, template)
    assert set(g) == {0}
    assert K3.sample_background(rng, exposure, known, template, 0.4).shape == (nch,)
    with pytest.raises(ValueError):
        K3.fit_background_remainder(counts, exposure, known, template, group[:-1])
    # counts well below the physics alone: the remainder is censored at zero with a positive upper limit
    low = rng.poisson(0.3 * exposure * known)
    c = K3.fit_background_remainder(low, exposure, known, template)[0]
    assert c.censored and c.scale == 0.0 and c.lower == 0.0 and c.limit > 0.0
    # scalar counts broadcast against per-channel exposure
    assert set(K3.fit_background_remainder(5.0, exposure, known, template)) == {0}
