"""pulse_model "closed_form" (an approximation of the CRV pulse fit, pulsefit_jax._three_point): noiseless Gumbel
pulses are recovered exactly from their largest window sample and its two neighbours; on noisy pulses PE and time
stay close to the Levenberg-Marquardt fit; the first round finds the fit's pulses; bad model names are refused."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
jax = pytest.importorskip("jax")
from crvfastsim.reco import pulsefit as PF                 # noqa: E402
from crvfastsim.reco import pulsefit_jax as PJ             # noqa: E402
from mu2efastsim import precision as dprec                 # noqa: E402

CFG = PF.RecoConfig()
RTOL = 2e-3 if dprec.SINGLE else 1e-6


def _pulses(W, noise, seed=1, n=24, start=10):
    rng = np.random.default_rng(seed)
    A = rng.uniform(300, 2000, W)
    mu = (start + 6) * PF.PERIOD + rng.uniform(-6, 6, W)
    b = rng.uniform(14, 24, W)
    t = (start + np.arange(n)) * PF.PERIOD
    y = PF.gumbel(t[None, :], A[:, None], mu[:, None], b[:, None]) + 100.0 + rng.normal(0, noise, (W, n))
    return A, mu, b, t, y


def test_three_point_is_exact_on_noiseless_pulses():
    W = 64
    A, mu, b, t, y = _pulses(W, 0.0)
    y = y - 100.0
    i = np.argmax(y, 1)
    PW = 9
    idx = np.clip(i[:, None] + np.arange(PW)[None, :] - PW // 2, 0, y.shape[1] - 1)
    tt, yy = np.take_along_axis(np.broadcast_to(t, y.shape), idx, 1), np.take_along_axis(y, idx, 1)
    F = dprec.FLOAT
    p0 = np.stack([y.max(1) * np.e, mu, np.full(W, 20.0)], 1)
    lo = np.stack([y.max(1) * np.e * 0.5, mu - 50, np.full(W, CFG.min_beta)], 1)
    hi = np.stack([y.max(1) * np.e * 2.0, mu + 50, np.full(W, CFG.max_beta)], 1)
    par, chi2, ok, hok = PJ._three_point(*(jax.numpy.asarray(x, F) for x in (tt, yy, np.ones_like(yy), p0, lo, hi)))
    par = np.asarray(par)
    assert np.all(np.asarray(ok)) and np.all(np.asarray(hok))
    np.testing.assert_allclose(par[:, 0], A, rtol=RTOL)
    np.testing.assert_allclose(par[:, 1], mu, rtol=RTOL)
    np.testing.assert_allclose(par[:, 2], b, rtol=RTOL)


def test_closed_form_close_to_the_fit_on_noisy_pulses():
    W = 200
    A, mu, b, t, y = _pulses(W, 2.0)
    adc = np.round(y).astype(np.int64)
    args = (adc, np.full(W, 24), np.full(W, 10), np.full(W, 100.0), np.ones(W), np.ones(W))
    fit = PJ.reconstruct_dense(*args, cfg=CFG)
    cf = PJ.reconstruct_dense(*args, cfg=CFG, model="closed_form")
    found_fit, found_cf = np.asarray(fit["found"]), np.asarray(cf["found"])
    assert np.array_equal(found_fit[:, 0], found_cf[:, 0]) and found_fit[:, 0].all()
    ok = ~np.asarray(fit["failed"])[:, 0] & ~np.asarray(cf["failed"])[:, 0]
    assert ok.mean() > 0.9
    pe_fit, pe_cf = np.asarray(fit["pe"])[ok, 0], np.asarray(cf["pe"])[ok, 0]
    t_fit, t_cf = np.asarray(fit["time"])[ok, 0], np.asarray(cf["time"])[ok, 0]
    assert np.median(np.abs(pe_cf / pe_fit - 1)) < 0.03
    assert np.median(np.abs(t_cf - t_fit)) < 0.5


def test_bad_model_refused():
    with pytest.raises(ValueError):
        PJ.reconstruct_dense(np.zeros((1, 8), np.int64), np.full(1, 8), np.zeros(1, np.int64), np.zeros(1),
                             np.ones(1), np.ones(1), cfg=CFG, model="nope")
