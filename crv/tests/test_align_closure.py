"""align.closure: the alignment fit from lines and pulses, and the closure harness (replicas, summaries, paired
responses, forecast).

On the synthetic counters file and lookup table of align_fixtures (no Mu2e assets): pulses made from toy observations
drawn from the likelihood's own model at injected gaps go through the whole path (plan, response, observations with the
time gate, the selection filter, the fit) and the fit recovers the injection in float64 and float32; the toy-averaged
forecast errors agree with the fit's; lines without a bar or whose pulses fail the selection are dropped; replica
numbers are stable per event and equal a reference splitmix64; summaries and paired responses on known inputs
(pairing by replica, unknown names, fits that did not converge); the crvline conversion; the summarize CLI.
"""
import json
from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.fit.blockfit")
pytest.importorskip("hepsimkernels.boxchord_jax")
pytest.importorskip("scipy")
jax.config.update("jax_enable_x64", True)

import align_fixtures as AF                                                # noqa: E402
from crvfastsim.align import closure as CL, pattern as PT                 # noqa: E402
from crvfastsim.response import expected as EXP, sipm                     # noqa: E402

SPEC = dict(align=[["gap", "A", 0], ["gap", "A", 1]], yield_sectors=["A"], threshold_sectors=["A"],
            threshold_pe={"A": 3.0, "B": 3.0}, sigma0=0.15, excess=1.0, p_bkg=1e-3, bkg_pe=2.0, bkg_sigma_log=0.5,
            prior_sigma=[1.0, 1.0, 2.0, 2.0], window=[-20.0, 40.0], recentre=200.0, margin=20.0, capacity=32,
            nsub=16)
# the fits' response: soft membership over 0.5 mm with substeps shorter than that (test_align_pattern.FIT)
FIT = dict(boundary="soft", soft_width=0.5, nsub=48)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    L, _ = AF.layout(tmp_path_factory.mktemp("closure"))
    cfg = AF.config()
    scfg = replace(sipm.MU2E_CRV_SIPM)
    params0 = EXP.params_from_config(cfg, scfg, L.geom, np.zeros(4 * L.nbars))
    inputs = CL.Inputs(cfg, scfg, AF.tables(), np.random.default_rng(2).random((40, 40)) ** 4, params0)
    p, u = AF.lines(L, 50, seed=31, spread=0.15)
    lines = dict(event=np.arange(50) * 3 + 1000, p=p, u=u, t0=np.full(50, 150.0))
    return dict(L=L, inputs=inputs, lines=lines)


def _module_lines(L, per_module, seed, sector=0, spread=0.15):
    """Lines through every module of ``sector`` (``per_module`` each, inside its footprint, points 60 mm above the top
    bar, directions as ``align_fixtures.lines``): each module's alignment then has crossings to fit."""
    rng = np.random.default_rng(seed)
    g = L.geom
    top = (g.center + g.halflen).max(0)[1] + 60.0
    ps, us = [], []
    for m in np.unique(g.module[g.sector == sector]):
        on = (g.sector == sector) & (g.module == m)
        lo, hi = (g.center[on] - g.halflen[on]).min(0), (g.center[on] + g.halflen[on]).max(0)
        ps.append(np.c_[rng.uniform(lo[0] + 50, hi[0] - 50, per_module), np.full(per_module, top),
                        rng.uniform(lo[2] + 15, hi[2] - 15, per_module)])
        us.append(np.c_[rng.normal(0, spread, per_module), -np.ones(per_module), rng.normal(0, spread, per_module)])
    p, u = np.concatenate(ps), np.concatenate(us)
    return p, u / np.linalg.norm(u, axis=1, keepdims=True)


def _pulses(lik, obs, event, rng):
    """Pulses of the seen slots of ``obs``: the event of the slot's line, its bar and SiPM, exp(log q) PE, a time near
    the expected one (spread inside the gate)."""
    t_exp = lik.resp(PT.B.AlignParams.zeros(lik.resp.L), lik.glob.params0)["time"]
    l, k, s = np.nonzero(obs.seen)
    return dict(event=np.asarray(event)[l], bar=lik.resp.pl.cand[l, k], sipm=s, pe=np.exp(obs.logq[l, k, s]),
                time=t_exp[l, k, s] + rng.normal(0, 2.0, l.size))


def _toy(b, spec, g, nu, seed):
    """(likelihood, info, pulses) of toy observations drawn at (g, nu [all lines of ``b``, 4]) for the lines of
    ``b`` that reach a bar."""
    empty = dict(event=np.zeros(0, np.int64), bar=np.zeros(0, np.int64), sipm=np.zeros(0, np.int64), pe=np.zeros(0),
                 time=np.zeros(0))
    lik, info = CL.build(spec, b["L"], b["lines"], empty, b["inputs"], observed_selection=False)
    rng = np.random.default_rng(seed)
    obs = PT.simulate(lik, g, np.asarray(nu)[info["lines"]], rng)    # the lines that reach a bar
    return lik, info, _pulses(lik, obs, b["lines"]["event"][info["lines"]], rng)


@pytest.mark.slow
def test_fit_from_pulses_recovers_injected_gaps_and_the_forecast_agrees(base):
    # lines through every sector-A module: a module no line crosses leaves its gap free to wander off at no cost (a
    # fit from nominal then moved it 127 mm along the gap direction, where the margin check stops it)
    p, u = _module_lines(base["L"], 12, seed=31)
    n = len(p)
    base = dict(base, lines=dict(event=np.arange(n) * 3 + 1000, p=p, u=u, t0=np.full(n, 150.0)))
    spec = CL.FitSpec.from_json(dict(SPEC, **FIT))
    g_true = np.array([1.5, -1.0, 0.05, 0.03])
    nu_true = np.random.default_rng(32).normal(0, 1, (n, 4)) * np.array(spec.prior_sigma)
    lik, info, pulses = _toy(base, spec, g_true, nu_true, seed=33)
    nu_fit = nu_true[info["lines"]]
    out = CL.fit_lines(spec, base["L"], base["lines"], pulses, base["inputs"])
    assert out["converged"], out["message"]
    assert out["boundary"] == "soft" and out["soft_width"] == FIT["soft_width"]
    assert out["names"] == ["gap[0,0]", "gap[0,1]", "log_yield[A]", "tau[A]"]
    assert out["n_fit"] == info["n_fit"] >= 15 and out["dropped_reach"] == info["dropped_reach"]
    pull = (np.array(out["theta"]) - g_true) / np.array(out["errors"])
    assert np.all(np.abs(pull) < 4), pull
    out32 = CL.fit_lines(replace(spec, dtype="float32"), base["L"], base["lines"], pulses, base["inputs"])
    assert out32["converged"] and out32["dtype"] == "float32", out32["message"]
    d = (np.array(out32["theta"]) - np.array(out["theta"])) / np.array(out["errors"])
    assert np.all(np.abs(d) < 0.1), d
    fc = CL.forecast(lik, g_true, nu_fit, n_toys=6, seed=34)
    ratio = np.array(fc["errors"]) / np.array(out["errors"])
    assert np.all((ratio > 0.6) & (ratio < 1.6)), ratio
    lik32, _, _ = _toy(base, replace(spec, dtype="float32"), g_true, nu_true, seed=33)
    fc32 = CL.forecast(lik32, g_true, nu_fit, n_toys=6, seed=34)
    np.testing.assert_allclose(fc32["errors"], fc["errors"], rtol=0.05)
    json.dumps(CL._jsonable(out))
    json.dumps(CL._jsonable(fc))


def test_lines_the_selection_cannot_accept_are_dropped(base):
    spec = CL.FitSpec.from_json(dict(SPEC, coincidence={"A": 2}))
    lik, info, pulses = _toy(base, CL.FitSpec.from_json(SPEC), np.zeros(4), np.zeros((50, 4)), seed=35)
    g = base["L"].geom
    pl = PT.C.plan(base["L"], base["lines"]["p"], base["lines"]["u"], margin=spec.margin, capacity=spec.capacity)
    n_layers = []                                     # layers of sector A each line can reach, counted directly
    for i in range(50):
        bars_a = [b for b, v in zip(pl.cand[i], pl.valid[i]) if v and g.sector[b] == 0]
        n_layers.append(len({int(g.layer[b]) for b in bars_a}))
    reach = np.array(n_layers) >= 2
    assert 0 < reach.sum() < 50
    # remove every pulse of two lines that reach: their observed pattern cannot pass
    ev = base["lines"]["event"]
    gone = ev[np.flatnonzero(reach)[:2]]
    cut = {k: v[~np.isin(pulses["event"], gone)] for k, v in pulses.items()}
    lik2, info2 = CL.build(spec, base["L"], base["lines"], cut, base["inputs"])
    assert info2["dropped_reach"] == int((~reach).sum())
    assert info2["dropped_selection"] >= 2
    assert info2["n_fit"] == int(reach.sum()) - info2["dropped_selection"]
    kept = ev[info2["lines"]]
    assert not np.isin(gone, kept).any() and np.isin(kept, ev[reach]).all()
    assert np.all(PT.selected(lik2.obs, lik2.coinc))
    # a line that reaches no bar is dropped without a selection too
    far = {k: np.concatenate([v, v[:1]]) for k, v in base["lines"].items()}
    far["p"] = far["p"].copy()
    far["p"][-1] += [0.0, 0.0, 1e6]
    far["event"][-1] = 10 ** 9
    _, info3 = CL.build(CL.FitSpec.from_json(SPEC), base["L"], far, pulses, base["inputs"])
    n_off = int((~pl.valid.any(1)).sum())
    assert info3["dropped_reach"] == n_off + 1 and info3["n_fit"] == 50 - n_off


def test_replicas_are_stable_per_event():
    ev = np.arange(20000) * 7 + 5
    r = CL.replica_of(ev, 10, seed=3)
    assert np.array_equal(r, CL.replica_of(ev, 10, seed=3))
    perm = np.random.default_rng(1).permutation(ev.size)
    assert np.array_equal(CL.replica_of(ev[perm], 10, seed=3), r[perm])           # depends on the id, not the order
    assert not np.array_equal(r, CL.replica_of(ev, 10, seed=4))
    def splitmix64(x):                                # the reference, in Python integers
        m = (1 << 64) - 1
        x = (x + 0x9E3779B97F4A7C15) & m
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & m
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & m
        return x ^ (x >> 31)

    assert [int(v) for v in r[:50]] == [splitmix64(int(e) ^ 3) % 10 for e in ev[:50]]
    assert int(CL.replica_of(np.array([2 ** 40 + 17]), 7)[0]) == splitmix64(2 ** 40 + 17) % 7
    with pytest.raises(ValueError):
        CL.select_replica(dict(event=ev), 10, 10)
    counts = np.bincount(r, minlength=10)
    chi2 = np.sum((counts - ev.size / 10) ** 2 / (ev.size / 10))
    assert chi2 < 30
    lines = dict(event=ev, p=np.zeros((ev.size, 3)))
    parts = [CL.select_replica(lines, i, 10, seed=3)["event"] for i in range(10)]
    assert sum(p.size for p in parts) == ev.size and np.unique(np.concatenate(parts)).size == ev.size


def test_summaries_and_paired_responses():
    rng = np.random.default_rng(5)
    th = 1.0 + rng.normal(0, 0.2, (400, 2))
    res = [dict(names=["a", "b"], theta=t.tolist(), errors=[0.2, 0.2], converged=True) for t in th]
    s = CL.summarize(res, {"a": 1.0, "b": 1.0})
    assert np.all(np.abs(np.array(s["pull_mean"])) < 0.2) and np.all(np.abs(np.array(s["pull_std"]) - 1) < 0.1)
    s = CL.summarize(res, {"a": 0.9})
    assert np.isclose(s["bias"][0], th[:, 0].mean() - 0.9) and np.isclose(s["bias"][1], th[:, 1].mean())
    with pytest.raises(ValueError, match="not parameters"):
        CL.summarize(res, {"c": 1.0})
    with pytest.raises(ValueError, match="different parameters"):
        CL.summarize(res + [dict(res[0], names=["a", "c"])])
    bad = [dict(res[0], converged=False, theta=[99.0, 99.0])]
    s2 = CL.summarize(res + bad, {"a": 1.0, "b": 1.0})
    assert s2["n"] == 400 and s2["n_left_out"] == 1 and np.allclose(s2["mean"], CL.summarize(res)["mean"])
    moved = [dict(names=["a", "b"], theta=(t + [0.5, 0.0]).tolist(), replica=i, n_replicas=400, seed=0)
             for i, t in enumerate(th)]
    nominal = [dict(names=["a", "b"], theta=t.tolist(), replica=i, n_replicas=400, seed=0) for i, t in enumerate(th)]
    order = np.random.default_rng(6).permutation(len(nominal))        # pairs by replica, not by list position
    pr = CL.paired_response(moved, [nominal[i] for i in order], {"a": 0.5})
    assert np.isclose(pr["response"][0], 1.0) and pr["response_sem"][0] < 1e-12 and np.isnan(pr["response"][1])
    pr = CL.paired_response(moved[:-3], nominal, {"a": 0.5})
    assert pr["n"] == 397 and pr["n_unpaired"] == 3
    with pytest.raises(ValueError, match="replica"):
        CL.paired_response([dict(m, replica=None) for m in moved], nominal, {"a": 0.5})


def test_width_bias_extrapolates_the_paired_shift_in_the_width_squared():
    """Fits of the same replicas at w and 2 w: a bias b w^2 / w0^2 per fit gives the paired shift 3 b at w = w0, and
    width_bias returns b; sets of mixed or equal widths, or of fits without a soft width, are refused."""
    rng = np.random.default_rng(7)
    th = 1.0 + rng.normal(0, 0.2, (50, 2))
    b = np.array([0.03, -0.01])

    def at(w):
        return [dict(names=["a", "b"], theta=(t + b * (w / 0.15) ** 2).tolist(), errors=[0.2, 0.1], converged=True,
                     replica=i, n_replicas=50, seed=0, boundary="soft", soft_width=w) for i, t in enumerate(th)]

    wb = CL.width_bias(at(0.15), at(0.3))
    assert wb["n"] == 50 and wb["soft_width"] == 0.15 and wb["soft_width_2"] == 0.3
    np.testing.assert_allclose(wb["shift"], 3 * b, rtol=1e-9)
    np.testing.assert_allclose(wb["bias"], b, rtol=1e-9)
    np.testing.assert_allclose(wb["bias_over_sigma"], b / [0.2, 0.1], rtol=1e-9)
    assert np.all(np.array(wb["bias_sem"]) < 1e-9)
    with pytest.raises(ValueError, match="same soft width"):
        CL.width_bias(at(0.15), at(0.15))
    with pytest.raises(ValueError, match="one soft width"):
        CL.width_bias(at(0.15)[:25] + at(0.2)[25:], at(0.3))
    with pytest.raises(ValueError, match="one soft width"):
        CL.width_bias([dict(r, soft_width=None) for r in at(0.15)], at(0.3))
    with pytest.raises(ValueError, match="dtype"):
        CL.width_bias(at(0.15), [dict(r, dtype="float32") for r in at(0.3)])
    wb = CL.width_bias(at(0.3), at(0.15))                     # the second width below the first: the same model
    np.testing.assert_allclose(wb["bias"], 4 * b, rtol=1e-9)


def test_lines_from_crvline_are_downward_unit_lines_through_the_reference_plane():
    from crvfastsim.objective import crvline as CLN, k2_forecast as K2
    out = dict(nev=3, okz=np.array([True, True, False]), okx=np.array([True, False, True]),
               x0=np.array([10.0, 0, 0]), z0=np.array([-20.0, 0, 0]), sx=np.array([0.1, 0, 0]),
               sz=np.array([-0.2, 0, 0]))
    d = CL.lines_from_crvline(out, 1000.0, event=np.array([7, 8, 9]))
    assert d["event"].tolist() == [7]
    np.testing.assert_allclose(d["p"][0], [10.0 + K2.DET_X_OFFSET, CLN.Y_REF, 980.0])
    np.testing.assert_allclose(np.linalg.norm(d["u"], axis=1), 1.0)
    assert d["u"][0, 1] < 0
    np.testing.assert_allclose(d["u"][0, [0, 2]] / d["u"][0, 1], [0.1, -0.2])


def test_summarize_cli(tmp_path):
    paths = []
    for i, t in enumerate([[1.1, 2.0], [0.9, 2.2]]):
        p = tmp_path / f"r{i}.json"
        p.write_text(json.dumps(dict(names=["a", "b"], theta=t, errors=[0.1, 0.1], converged=True)))
        paths.append(str(p))
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"a": 1.0, "b": 2.0}))
    out = tmp_path / "s.json"
    assert CL.main(["summarize", str(out), *paths, "--truth", str(truth)]) == 0
    s = json.loads(out.read_text())
    np.testing.assert_allclose(s["bias"], [0.0, 0.1], atol=1e-12)
    pair = []
    for i, w in enumerate([0.15, 0.3]):
        p = tmp_path / f"w{i}.json"
        p.write_text(json.dumps(dict(names=["a"], theta=[1.0 + 0.03 * (w / 0.15) ** 2], errors=[0.1], converged=True,
                                     replica=0, n_replicas=1, seed=0, soft_width=w)))
        pair.append(str(p))
    assert CL.main(["summarize", str(out), pair[0], "--width-pair", pair[1]]) == 0
    np.testing.assert_allclose(json.loads(out.read_text())["bias"], [0.03], rtol=1e-9)


def test_spec_needs_every_sector_threshold(base):
    spec = CL.FitSpec.from_json(dict(SPEC, threshold_pe={"A": 3.0}))
    with pytest.raises(ValueError, match="threshold_pe"):
        CL.build(spec, base["L"], base["lines"], CL._EMPTY, base["inputs"], observed_selection=False)
    assert CL.FitSpec.from_json(CL.FitSpec.from_json(SPEC).to_json()) == CL.FitSpec.from_json(SPEC)
