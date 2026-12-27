"""align.pattern: the per-SiPM hit-pattern likelihood of measured lines with profiled line offsets.

On the synthetic counters file and lookup table of align_fixtures (no Mu2e assets): observations from pulses (gate,
largest in-gate pulse, pulses off the candidates or on SiPMs a reflector sector does not read ignored, a bar shared by
two lines of one event not live); the k-of-n layer selection against enumeration, with the layer membership checked
slot by slot; the per-line NLL's gradient in the shared parameters (geometry, yield, threshold) and the line offsets
against central finite differences in float64 and float32 (and with reflectors), with the selection term and the prior
away from zero; its block structure (each line's offsets enter only its own term); argument checks; and (slow) closure
fits on toy observations drawn from the model at injected gaps, in float64 and float32, without and with the
selection (the selected lines only, so the sign of the selection term matters).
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
# the fits' response: soft membership over 0.5 mm with substeps shorter than that (48 per padded chord); production fits
# take the 0.15 mm default with 0.1 mm substeps, ~5 times the cost
FIT = dict(boundary="soft", soft_width=0.5, nsub=48)
MODEL = PT.ChargeModel(log_threshold=np.log([3.0, 3.0]), sigma0=0.15, excess=1.0, p_bkg=1e-3,
                       bkg_mu_logq=np.log(2.0), bkg_log_sigma_q=np.log(0.5), threshold_width=0.15)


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
    """The response the tests use: the linear SiPM (the full recovery scan is too heavy for second derivatives) and,
    by default, fractional substep membership (continuous values, cheap at 16 substeps; the fits pass ``FIT``)."""
    n = pl.cand.shape[0]
    kw.setdefault("sipm", "linear")
    kw.setdefault("boundary", "fractional")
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
                model=MODEL, **kw):
    """A likelihood whose observations are ``obs`` or, by default, drawn from its own model at (g, nu) (default
    zeros)."""
    resp = _resp(b, pl, dtype, **kw)
    glob = _globals(b)
    if obs is None:
        live = PT.simulated_slots(resp) & pl.valid[:, :, None]
        empty = PT.Observations(np.zeros(live.shape, bool), np.zeros(live.shape), live)
        lik0 = PT.PatternLikelihood(resp, empty, model, glob)
        g = np.zeros(glob.size) if g is None else g
        nu = np.zeros((pl.cand.shape[0], 4)) if nu is None else nu
        obs = PT.simulate(lik0, g, nu, np.random.default_rng(seed))
    return PT.PatternLikelihood(resp, obs, model, glob, coincidence=coincidence, prior_sigma=prior_sigma)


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
    # lines 0 and 1 in one event: the bars both cross are not live for either; the others still are
    both = np.intersect1d(pl.cand[0][pl.valid[0]], pl.cand[1][pl.valid[1]])
    same = line_event.copy()
    same[1] = same[0]
    sh = PT.observe(resp, same, pulses, t_exp, (-20.0, 30.0))
    for i in (0, 1):
        k_sh = np.isin(pl.cand[i], both) & pl.valid[i]
        assert not sh.live[i][k_sh].any()
        np.testing.assert_array_equal(sh.live[i][~k_sh], obs.live[i][~k_sh])
    np.testing.assert_array_equal(sh.live[2:], obs.live[2:])
    with pytest.raises(ValueError, match="SiPM"):
        PT.observe(resp, line_event, dict(pulses, sipm=pulses["sipm"] + 4), t_exp, (-20.0, 30.0))


def test_a_reflector_end_reads_no_pulses(base):
    L = base["L"]
    p, u = _vertical(L)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    resp = _resp(dict(base, cfg=AF.config((-1, 1))), pl)
    sim = PT.simulated_slots(resp)
    nl, K = pl.cand.shape
    off = np.argwhere(pl.valid[:, :, None] & ~sim)
    on = np.argwhere(pl.valid[:, :, None] & sim)
    assert len(off) and len(on)
    (i0, k0, s0), (i1, k1, s1) = off[0], on[0]
    pulses = dict(event=np.array([i0, i1]), bar=np.array([pl.cand[i0, k0], pl.cand[i1, k1]]),
                  sipm=np.array([s0, s1]), pe=np.array([20.0, 20.0]), time=np.array([160.0, 160.0]))
    obs = PT.observe(resp, np.arange(nl), pulses, np.full((nl, K, 4), 160.0), (-20.0, 30.0))
    assert not obs.live[i0, k0, s0] and not obs.seen[i0, k0, s0]
    assert obs.seen[i1, k1, s1] and obs.seen.sum() == 1
    np.testing.assert_array_equal(obs.live, sim & pl.valid[:, :, None])


def test_selection_probability_equals_enumeration(base):
    L = base["L"]
    p, u = AF.lines(L, 48, seed=3, spread=0.1)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    resp = _resp(base, pl)
    live = PT.simulated_slots(resp) & pl.valid[:, :, None]
    g = L.geom
    sec = g.sector[pl.cand]
    reach = [np.unique(g.layer[pl.cand[i][pl.valid[i] & (sec[i] == 0)]]).size for i in range(len(p))]
    keep = np.flatnonzero(np.array(reach) >= 2)[:8]
    assert keep.size >= 3
    live = live[keep]
    pl2 = C.LinePlan(pl.cand[keep], pl.valid[keep], pl.rel[keep], pl.u[keep], pl.margin)
    co = PT.Coincidence(L, pl2, live, {"A": 2})
    rng = np.random.default_rng(4)
    log_silent = np.where(live, np.log(rng.uniform(0.05, 1.0, live.shape)), 0.0)
    got = np.asarray(co.log_p(jnp.asarray(log_silent)))
    _, k, M = co.groups[0]
    layers = np.unique(g.layer[g.sector == 0])
    for i in range(len(keep)):                                   # layer membership, slot by slot
        for kk in range(pl2.cand.shape[1]):
            for sp in range(4):
                want = np.zeros(layers.size)
                b = pl2.cand[i, kk]
                if live[i, kk, sp] and g.sector[b] == 0:
                    want[np.searchsorted(layers, g.layer[b])] = 1.0
                np.testing.assert_array_equal(M[i, kk * 4 + sp], want)
    for i in range(len(keep)):
        miss = np.exp(M[i].T @ log_silent[i].reshape(-1))        # P(layer silent) [n_layers]
        n = miss.size
        tot = 0.0
        for bits in range(1 << n):
            f = np.array([(bits >> j) & 1 for j in range(n)], bool)
            if f.sum() >= k:
                tot += np.prod(np.where(f, 1 - miss, miss))
        np.testing.assert_allclose(np.exp(got[i]), tot, rtol=1e-12)


@pytest.mark.parametrize("dtype,reflectors,soft", [(np.float64, (0, 0), False), (np.float32, (0, 0), False),
                                                   (np.float64, (-1, 1), False), (np.float64, (0, 0), True),
                                                   (np.float32, (0, 0), True)],
                         ids=["float64", "float32", "float64-reflectors", "float64-soft", "float32-soft"])
def test_gradients_match_finite_differences(base, dtype, reflectors, soft):
    # soft: the fits' response (FIT), chords through the padded bars and the smooth membership
    L = base["L"]
    p, u = _vertical(L)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    b = base if reflectors == (0, 0) else dict(base, cfg=AF.config(reflectors))
    kw = FIT if soft else {}
    lik = _likelihood(b, pl, np.dtype(dtype).name, coincidence={"A": 2}, prior_sigma=[2.0, 2.0, 3.0, 3.0], **kw)
    assert lik.obs.seen.sum() > (20 if reflectors == (0, 0) else 10)
    ng, nl = lik.glob.size, len(p)

    def F(x):
        return lik.line_nll(x[:ng], x[ng:].reshape(nl, 4))

    F = jax.jit(F)
    # away from zero, so that the prior's gradient is not zero (small: the lines stay > 0.4 mm from every kink)
    x = 0.03 * np.random.default_rng(6).normal(size=ng + 4 * nl)
    if dtype == np.float64:
        # the NLL sums expected PE over thousands of substeps (rounding a few tens of eps |f|); a step of 1e-4 (mm,
        # mrad, log units) keeps the difference quotient above that noise and > 0.4 mm from every kink
        check_jacobian(F, x, rel_step=1e-4).assert_ok()
        return
    # float32: per-line NLLs of a few hundred carry ~3e-5 of rounding, too much for a difference quotient over a step
    # that stays clear of the kinks; its Jacobian is held to float64's (checked above) on the same observations
    lik64 = _likelihood(b, pl, "float64", coincidence={"A": 2}, prior_sigma=[2.0, 2.0, 3.0, 3.0], obs=lik.obs, **kw)
    J32 = np.asarray(jax.jacfwd(F)(jnp.asarray(x, np.float32)), np.float64)
    J64 = np.asarray(jax.jacfwd(lambda y: lik64.line_nll(y[:ng], y[ng:].reshape(nl, 4)))(jnp.asarray(x)), np.float64)
    np.testing.assert_allclose(J32, J64, rtol=2e-3, atol=2e-3 * np.abs(J64).max())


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
    ex = block_terms(lik.line_nll, g, nu)
    scale = np.max(np.abs(ex.dense()[0]))
    assert bt_err <= 1e-10 * scale
    # the fits' Gauss-Newton terms (the response as the inner map): the same NLL and gradient
    gn = lik.objective()[0](g, nu)
    np.testing.assert_allclose(gn.nll, ex.nll, rtol=1e-12)
    ge = ex.dense()[1]
    np.testing.assert_allclose(gn.dense()[1], ge, rtol=0, atol=1e-9 * np.abs(ge).max())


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
        lik = _likelihood(base, pl, dt, prior_sigma=prior, seed=13, g=g_true, nu=nu_true, obs=obs, **FIT)
        obs = lik.obs
        out[dt] = lik.fit(np.zeros(lik.glob.size), value_noise=1e-3 if dt == "float32" else 0.0)
    r64, r32 = out["float64"], out["float32"]
    assert r64.converged and r32.converged, (r64.message, r32.message)
    sig = np.sqrt(np.diag(r64.cov))
    assert np.all(sig > 0) and np.all(np.isfinite(sig))
    pull = (r64.theta - g_true) / sig
    assert np.all(np.abs(pull) < 4), pull
    assert np.all(np.abs(r32.theta - r64.theta) < 0.1 * sig), (r32.theta - r64.theta) / sig


def test_arguments_are_checked(base):
    L = base["L"]
    p, u = _vertical(L)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    lik = _likelihood(base, pl)
    resp, obs, glob = lik.resp, lik.obs, lik.glob
    for bad in ([("gap", (0,))], [("gap", (0, 99))], [("sector_offset", (0,))], [("module_offset", (5, 0, 0))]):
        with pytest.raises(ValueError):
            PT.Globals(L, base["params"], align=bad)
    with pytest.raises(ValueError, match="sector"):
        PT.Globals(L, base["params"], yield_sectors=[7])
    with pytest.raises(ValueError, match="prior_sigma"):
        PT.PatternLikelihood(resp, obs, MODEL, glob, prior_sigma=[1.0, 2.0, 3.0, 3.0])
    with pytest.raises(ValueError, match="prior_sigma"):
        PT.PatternLikelihood(resp, obs, MODEL, glob, prior_sigma=[0.0, 0.0, 3.0, 3.0])
    with pytest.raises(ValueError, match="soft turn-on"):
        PT.PatternLikelihood(resp, obs, MODEL._replace(threshold_width=0.0), glob)
    from types import SimpleNamespace
    pl_long = C.LinePlan(pl.cand, pl.valid, pl.rel, 2.0 * np.asarray(pl.u), pl.margin)
    with pytest.raises(ValueError, match="unit"):        # checked before the response is used
        PT.PatternLikelihood(SimpleNamespace(pl=pl_long, L=L, dtype=np.float64), obs, MODEL, glob)


@pytest.mark.slow
def test_fit_of_selected_lines_recovers_injected_gaps(base):
    """Toy observations at injected parameters; only the lines that pass the 2-of-n layer selection of sector A are
    kept, as in data, and fitted with the selection term: pulls within 4 sigma (float64)."""
    L = base["L"]
    g_geo = L.geom
    p, u = AF.lines(L, 240, seed=21, spread=0.15)
    pl = C.plan(L, p, u, margin=20.0, capacity=32)
    sec = g_geo.sector[pl.cand]
    reach = np.array([np.unique(g_geo.layer[pl.cand[i][pl.valid[i] & (sec[i] == 0)]]).size for i in range(len(p))])
    keep = np.flatnonzero(reach >= 2)[:60]
    assert keep.size >= 25
    pl = C.LinePlan(pl.cand[keep], pl.valid[keep], pl.rel[keep], pl.u[keep], pl.margin)
    # thresholds near the typical PE, so that layers go silent and the selection removes lines
    model = MODEL._replace(log_threshold=np.log([12.0, 12.0]))
    prior = np.array([1.0, 1.0, 2.0, 2.0])
    g_true = np.array([1.2, -0.6, 0.05, 0.03])
    nu_true = np.random.default_rng(22).normal(0, 1, (keep.size, 4)) * prior
    toy = _likelihood(base, pl, prior_sigma=prior, seed=23, g=g_true, nu=nu_true, **FIT, coincidence={"A": 2},
                      model=model)
    sel = PT.selected(toy.obs, toy.coinc)
    assert 15 <= sel.sum() < sel.size                            # the selection removes lines
    pl_s = C.LinePlan(pl.cand[sel], pl.valid[sel], pl.rel[sel], pl.u[sel], pl.margin)
    obs_s = PT.Observations(toy.obs.seen[sel], toy.obs.logq[sel], toy.obs.live[sel])
    lik = _likelihood(base, pl_s, prior_sigma=prior, obs=obs_s, **FIT, coincidence={"A": 2}, model=model)
    res = lik.fit(np.zeros(lik.glob.size))
    assert res.converged, res.message
    pull = (res.theta - g_true) / np.sqrt(np.diag(res.cov))
    assert np.all(np.abs(pull) < 4), pull


def test_the_linear_sipm_with_a_frozen_factor_follows_the_full_model(base):
    """sipm="linear" with :meth:`freeze_sipm` equals the full SiPM model at the freeze point; at a geometry moved by
    millimetres (the factor's change left out) it stays within 0.5 % on average and 5 % per slot (measured: 0.2 % and
    2.5 %, on slots whose light changes by tens of percent), and re-freezing there makes it the full model again."""
    from crvfastsim.align import bars as BA
    L = base["L"]
    p, u = AF.lines(L, 12, seed=41, spread=0.15)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    full = _resp(base, pl, sipm="full", nsub=16)
    lin = _resp(base, pl, nsub=16)
    th0 = BA.AlignParams.zeros(L)
    r = lin.freeze_sipm(th0, base["params"], chunk_slots=97)          # an odd chunk exercises the chunking
    assert r.shape == lin.shape and np.all(np.isfinite(r)) and np.all(r > 0) and np.all(r <= 1 + 1e-6)
    a, b = np.asarray(full(th0, base["params"])["pe"]), np.asarray(lin(th0, base["params"])["pe"])
    np.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-12)
    th = th0._replace(gap=th0.gap + 1.5, sector_offset=th0.sector_offset + np.array([[0.8, 0.0, -1.2], [0.0, 0.0, 0.0]]))
    a, b = np.asarray(full(th, base["params"])["pe"]), np.asarray(lin(th, base["params"])["pe"])
    on = a > 1.0
    assert on.sum() >= 30
    rel = np.abs(b[on] / a[on] - 1)
    print(f"frozen-factor linear SiPM vs full at a moved geometry: max {rel.max():.2e}, mean {rel.mean():.2e}; "
          f"unfrozen linear / full at nominal: min {r[r < 1].min() if (r < 1).any() else 1:.4f}")
    assert rel.mean() < 5e-3 and rel.max() < 5e-2
    lin.freeze_sipm(th, base["params"])
    np.testing.assert_allclose(np.asarray(lin(th, base["params"])["pe"]), a, rtol=1e-10, atol=1e-12)


@pytest.mark.slow
def test_refreeze_fits_again_with_the_factor_at_the_result(base):
    """fit(refreeze=1): the factor is re-frozen at the first pass's result and the second pass fits with it (its
    returned NLL is the NLL of the re-frozen response at the result, whose PE there is close to the full SiPM model's:
    the factor is frozen at the first pass's result, and the second pass moves the optimum only a little)."""
    from crvfastsim.align import bars as BA
    L = base["L"]
    p, u = AF.lines(L, 12, seed=43, spread=0.15)
    pl = C.plan(L, p, u, margin=20.0, capacity=24)
    prior = np.array([1.0, 1.0, 2.0, 2.0])
    g_true = np.array([1.5, -0.8, 0.05, 0.03])
    toy = _likelihood(base, pl, prior_sigma=prior, seed=44, g=g_true, **FIT)
    lik = _likelihood(base, pl, prior_sigma=prior, obs=toy.obs, **FIT)
    r0 = np.array(lik.resp.freeze_sipm(BA.AlignParams.zeros(L), base["params"]))
    res = lik.fit(np.zeros(lik.glob.size), refreeze=1)
    assert res.converged, res.message
    r1 = lik.resp.sipm_ratio.reshape(r0.shape)
    assert np.max(np.abs(r1 - r0)) > 1e-6                       # the factor moved with the geometry
    fresh = float(np.sum(np.asarray(lik.line_nll(jnp.asarray(res.theta), jnp.asarray(res.nu)), np.float64)))
    np.testing.assert_allclose(res.nll, fresh, rtol=1e-10)
    # frozen at the first pass's result: at the final result the linear response is within 1e-3 of the full one
    th, par, _ = lik.glob.split(jnp.asarray(res.theta))
    dp, du = PT.line_offsets(lik.frame, np.asarray(res.nu))
    full = np.asarray(_resp(base, pl, sipm="full", **FIT)(th, par, dp, du)["pe"])
    nominal = _resp(base, pl, sipm="linear", **FIT)
    nominal.freeze_sipm(BA.AlignParams.zeros(L), base["params"])
    on = full > 1.0
    assert on.sum() >= 30
    rel = np.abs(np.asarray(lik.resp(th, par, dp, du)["pe"])[on] / full[on] - 1).max()
    rel0 = np.abs(np.asarray(nominal(th, par, dp, du)["pe"])[on] / full[on] - 1).max()
    print(f"linear / full SiPM PE at the result: max |ratio - 1| {rel:.2e} re-frozen, {rel0:.2e} frozen at nominal")
    assert rel < 1e-3
