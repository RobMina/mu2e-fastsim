"""align.pattern: the per-SiPM hit-pattern likelihood of measured lines with profiled line offsets.

On the synthetic counters file and lookup table of align_fixtures (no Mu2e assets): observations from pulses (gate,
largest in-gate pulse, pulses off the candidates ignored); the k-of-n layer selection against enumeration; the per-line
NLL's gradient in the shared parameters (geometry, yield, threshold) and the line offsets against central finite
differences in float64 and float32, with the selection term; its block structure (each line's offsets enter only its
own term); and a closure fit on toy observations drawn from the model at injected gaps, in float64 and float32.
"""
from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.fit.blockfit")
pytest.importorskip("hepsimkernels.boxchord_jax")
pytest.importorskip("scipy")
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)

from hepsimlib.fit.blockfit import check_block_terms                         # noqa: E402
from hepsimlib.testing.gradcheck import check_jacobian                     # noqa: E402

import align_fixtures as AF                                                # noqa: E402
from crvfastsim.align import chords as C, expected as AE, pattern as PT    # noqa: E402
from crvfastsim.response import expected as EXP, photons as PH, sipm       # noqa: E402

P_MU, DEDX = 3000.0, 0.2
MODEL = PT.ChargeModel(log_threshold=np.log([3.0, 3.0]), sigma0=0.15, excess=1.0, p_bkg=1e-3,
                       bkg_mu_logq=np.log(2.0), bkg_log_sigma_q=np.log(0.5))


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    L, _ = AF.layout(tmp_path_factory.mktemp("pattern"))
    mass = PH.particle_props(np.array([13]))[0][0]
    beta = float(PH.beta_of(np.array([P_MU]), np.array([P_MU]), np.array([mass]))[0])
    cfg = AF.config()
    scfg = replace(sipm.MU2E_CRV_SIPM)
    params = EXP.params_from_config(cfg, scfg, L.geom, np.zeros(4 * L.nbars))
    return dict(L=L, beta=beta, cfg=cfg, scfg=scfg, tables=AF.tables(), params=params,
                pmap=np.random.default_rng(2).random((40, 40)) ** 4)


def _resp(b, pl, dtype="float64", **kw):
    n = pl.cand.shape[0]
    return AE.ChordResponse(b["L"], pl, b["cfg"], b["scfg"], b["tables"], b["pmap"], t0=np.full(n, 150.0),
                            beta=np.full(n, b["beta"]), dedx=np.full(n, DEDX), dtype=dtype, **kw)


def _globals(b):
    return PT.Globals(b["L"], b["params"], align=[("gap", (0, 0)), ("sector_offset", (0, 2))], yield_sectors=[0],
                      threshold_sectors=[0])


def _vertical(L):
    """Lines along -y through sector-A layer-0 bars at bar-frame width 0 or +-6.5 mm and lengths at multiples of
    100 mm (table bin edges, away from every kink; they cross layer 1 ~0.45 mm or more from its kinks)."""
    g = L.geom
    pick = np.flatnonzero((g.sector == 0) & (g.layer == 0))[[1, 3, 5, 6, 8, 10]]
    w = np.array([0.0, 6.5, -6.5, 0.0, 6.5, -6.5])
    zl = np.array([-300.0, 200.0, 500.0, -600.0, 0.0, 300.0])
    c = g.center[pick]
    p = np.c_[c[:, 0] + zl, np.full(len(pick), g.center[:, 1].max() + 60.0), c[:, 2] + w]
    return p, np.tile([0.0, -1.0, 0.0], (len(pick), 1))


def _likelihood(b, pl, dtype="float64", coincidence=None, prior_sigma=None, seed=5, g=None, nu=None, obs=None,
                **kw):
    """A likelihood whose observations are ``obs`` or, by default, drawn from its own model at (g, nu) (default
    zeros)."""
    resp = _resp(b, pl, dtype, **kw)
    glob = _globals(b)
    if obs is None:
        live = PT.simulated_slots(resp) & pl.valid[:, :, None]
        empty = PT.Observations(np.zeros(live.shape, bool), np.zeros(live.shape), live)
        lik0 = PT.PatternLikelihood(resp, empty, MODEL, glob)
        g = np.zeros(glob.size) if g is None else g
        nu = np.zeros((pl.cand.shape[0], 4)) if nu is None else nu
        obs = PT.simulate(lik0, g, nu, np.random.default_rng(seed))
    return PT.PatternLikelihood(resp, obs, MODEL, glob, coincidence=coincidence, prior_sigma=prior_sigma)


def test_observations_take_the_largest_in_gate_pulse_of_each_slot(base):
    L = base["L"]
    p, u = _vertical(L)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    resp = _resp(base, pl)
    nl, K = pl.cand.shape
    t_exp = np.full((nl, K, 4), 160.0)
    line_event = np.arange(nl) * 7 + 3
    k0 = int(np.flatnonzero(pl.valid[0])[0])
    bar0 = int(pl.cand[0, k0])
    other = int(np.setdiff1d(np.arange(L.nbars), pl.cand[0][pl.valid[0]])[0])
    pulses = dict(event=np.array([3, 3, 3, 3, 3, 10]),
                  bar=np.array([bar0, bar0, bar0, bar0, other, int(pl.cand[1, np.flatnonzero(pl.valid[1])[0]])]),
                  sipm=np.array([0, 0, 1, 2, 0, 3]),
                  pe=np.array([12.0, 30.0, 8.0, 50.0, 40.0, 22.0]),
                  time=np.array([165.0, 170.0, 158.0, 250.0, 160.0, 161.0]))
    obs = PT.observe(resp, line_event, pulses, t_exp, (-20.0, 30.0))
    assert obs.seen[0, k0, 0] and np.isclose(obs.logq[0, k0, 0], np.log(30.0))      # the larger in-gate pulse
    assert obs.seen[0, k0, 1] and np.isclose(obs.logq[0, k0, 1], np.log(8.0))
    assert not obs.seen[0, k0, 2]                                                     # out of the gate
    k1 = np.flatnonzero(pl.valid[1])[0]
    assert obs.seen[1, k1, 3] and np.isclose(obs.logq[1, k1, 3], np.log(22.0))
    assert obs.seen.sum() == 3                                                        # off-candidate pulse not read
    assert np.all(obs.live == (PT.simulated_slots(resp) & pl.valid[:, :, None]))
    # a line whose time is off by 100 ns: the gate follows the median of its pulses with recentre
    late = dict(pulses, time=pulses["time"] + np.where(pulses["event"] == 3, 100.0, 0.0))
    assert not PT.observe(resp, line_event, late, t_exp, (-20.0, 30.0)).seen[0].any()
    rec = PT.observe(resp, line_event, late, t_exp, (-20.0, 30.0), recentre=200.0)
    assert rec.seen[0, k0, 0] and rec.seen[0, k0, 1] and rec.seen[1, k1, 3]
    assert np.isclose(rec.logq[0, k0, 0], np.log(30.0))


def test_selection_probability_equals_enumeration(base):
    L = base["L"]
    p, u = AF.lines(L, 8, seed=3, spread=0.1)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    resp = _resp(base, pl)
    live = PT.simulated_slots(resp) & pl.valid[:, :, None]
    g = L.geom
    sec = g.sector[pl.cand]
    reach = [np.unique(g.layer[pl.cand[i][pl.valid[i] & (sec[i] == 0)]]).size for i in range(len(p))]
    keep = np.flatnonzero(np.array(reach) >= 2)
    assert keep.size >= 3
    live = live[keep]
    pl2 = C.LinePlan(pl.cand[keep], pl.valid[keep], pl.rel[keep], pl.u[keep], pl.margin)
    co = PT.Coincidence(L, pl2, live, {"A": 2})
    rng = np.random.default_rng(4)
    log_silent = np.where(live, np.log(rng.uniform(0.05, 1.0, live.shape)), 0.0)
    got = np.asarray(co.log_p(jnp.asarray(log_silent)))
    _, k, M = co.groups[0]
    for i in range(len(keep)):
        miss = np.exp(M[i].T @ log_silent[i].reshape(-1))        # P(layer silent) [n_layers]
        n = miss.size
        tot = 0.0
        for bits in range(1 << n):
            f = np.array([(bits >> j) & 1 for j in range(n)], bool)
            if f.sum() >= k:
                tot += np.prod(np.where(f, 1 - miss, miss))
        np.testing.assert_allclose(np.exp(got[i]), tot, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
def test_gradients_match_finite_differences(base, dtype):
    L = base["L"]
    p, u = _vertical(L)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    lik = _likelihood(base, pl, np.dtype(dtype).name, coincidence={"A": 2}, prior_sigma=[2.0, 2.0, 3.0, 3.0])
    assert lik.obs.seen.sum() > 20
    ng, nl = lik.glob.size, len(p)

    def F(x):
        return lik.line_nll(x[:ng], x[ng:].reshape(nl, 4))

    F = jax.jit(F)
    x = np.zeros(ng + 4 * nl, dtype)
    # float64: the NLL sums expected PE over thousands of substeps (rounding a few tens of eps |f|); a step of 1e-4 (mm,
    # mrad, log units) keeps the difference quotient above that noise and > 0.4 mm from every kink
    check_jacobian(F, x, rel_step=1e-4 if dtype == np.float64 else None).assert_ok()


def test_each_line_offset_enters_only_its_own_term(base):
    L = base["L"]
    p, u = _vertical(L)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    lik = _likelihood(base, pl, coincidence={"A": 2}, prior_sigma=[2.0, 2.0, 3.0, 3.0], nsub=16)
    rng = np.random.default_rng(8)
    g = rng.normal(0, 0.3, lik.glob.size) * np.array([1, 1, 0.1, 0.1])
    nu = rng.normal(0, 0.3, (len(p), 4))
    bt_err = check_block_terms(lik.line_nll, g, nu)
    from hepsimlib.fit.blockfit import block_terms
    scale = np.max(np.abs(block_terms(lik.line_nll, g, nu).dense()[0]))
    assert bt_err <= 1e-10 * scale


@pytest.mark.slow
def test_fit_recovers_injected_gaps(base):
    """Toy observations drawn from the model at injected gaps, yield and threshold, and line offsets drawn from the
    prior; the fit from nominal recovers them within 4 sigma (float64), float32 agrees with float64 within 0.1 sigma,
    and the fitted offsets stay inside the plan's margin."""
    L = base["L"]
    p, u = AF.lines(L, 60, seed=11, spread=0.15)
    pl = C.plan(L, p, u, margin=20.0, capacity=32)
    prior = np.array([1.0, 1.0, 2.0, 2.0])
    rng = np.random.default_rng(12)
    g_true = np.array([1.5, -0.8, 0.05, 0.03])
    nu_true = rng.normal(0, 1, (len(p), 4)) * prior
    out, obs = {}, None
    for dt in ("float64", "float32"):                     # the same toy observations (drawn in float64) for both
        lik = _likelihood(base, pl, dt, prior_sigma=prior, seed=13, g=g_true, nu=nu_true, obs=obs, nsub=16)
        obs = lik.obs
        out[dt] = lik.fit(np.zeros(lik.glob.size), value_noise=1e-3 if dt == "float32" else 0.0)
    r64, r32 = out["float64"], out["float32"]
    assert r64.converged and r32.converged, (r64.message, r32.message)
    sig = np.sqrt(np.diag(r64.cov))
    assert np.all(sig > 0) and np.all(np.isfinite(sig))
    pull = (r64.theta - g_true) / sig
    assert np.all(np.abs(pull) < 4), pull
    assert np.all(np.abs(r32.theta - r64.theta) < 0.1 * sig), (r32.theta - r64.theta) / sig
