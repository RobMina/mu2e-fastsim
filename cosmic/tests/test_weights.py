"""The weighting schemes of cosmicfastsim.weights: the copy rule, families, stage-1 copies, and that analog, split (W1)
and forced (W2) give the same expectation of the secondaries (counts and spectra) and of the decays (two streams)."""
import numpy as np
import pytest

from hepsimkernels import materials as M
from hepsimkernels import munuclear as N
from hepsimkernels import musecondaries as S

from cosmicfastsim import split as SP
from cosmicfastsim import weights as W

MATS = [M.COPPER, M.LEAD, M.ALUMINIUM, M.AIR]
LAYERS = [(0, "DS2Vacuum", 100.0), (1, "DSInnerCryoShell", 50.0), (2, "TrackerMother", 30.0), (2, "Elsewhere", 30.0)]
T0 = 5000.0


def _expected(layers, tkin, cut=SP.SOFT_KILL_KE, step=1.0):
    """Expected interactions per process along the mean path (continuous loss only), per region."""
    out = {}
    for m, reg, length in layers:
        acc = np.zeros(3)
        s = 0.0
        while s < length:
            h = min(step, length - s)
            acc += W.rates(MATS[m], tkin, cut) * h
            tkin -= float(W.continuous_dedx(MATS[m], tkin, cut)) * h
            s += h
        out[reg] = out.get(reg, 0.0) + acc
    return out, tkin


def _weighted(results, sel):
    """Per muon: sum of weights of the secondaries passing sel(sec) -> (mean, standard error)."""
    v = np.array([np.sum(r.sec["weight"][sel(r.sec)]) for r in results])
    return v.mean(), v.std(ddof=1) / np.sqrt(v.size), v


def test_copy_rule_matches_mu2eg4_process_copier():
    ke = np.array([[100.0, 0.0], [6000.0, 0.0], [200.0, 7000.0]])
    rows = W.copies_of(None, ke, None, SP.Copies(3, 5000.0))
    # sample 0: kept at 1/3; sample 1: the hard one deleted (not last); sample 2 (last): 200 at 1/3, 7000 at 1
    assert rows == [(0, 0, 1 / 3, True), (2, 0, 1 / 3, True), (2, 1, 1.0, False)]
    assert W.copies_of(None, ke[:1], None, SP.Copies()) == [(0, 0, 1.0, False)]
    assert W.copies_of(None, ke, None, SP.Copies(3, 0.0)) == [(0, 0, 1 / 3, True), (1, 0, 1 / 3, True),
                                                             (2, 0, 1 / 3, True), (2, 1, 1 / 3, True)]


def test_upstream_constants():
    assert SP.region_copies()["DS2Vacuum"] == SP.Copies(100, 5000.0)
    assert SP.region_copies()["TrackerMother"] == SP.Copies(10, 50000.0)
    assert len(SP.WALL_REGIONS) == 8 and all(SP.region_copies()[r].factor == 10 for r in SP.WALL_REGIONS)
    assert abs(SP.decay_stream_weight() - 0.0225) < 1e-4


def test_stage1_copies():
    n, w = W.stage1_copies([11, 22, -11, 11, 13], [50.0, 100.0, 9000.0, 20000.0, 500.0])
    assert list(n) == [1, 14, 14, 1, 1] and np.allclose(w, 1 / n)
    n, _ = W.stage1_copies([22] * 31, [100.0] * 31)
    assert (n == 1).all()


def test_families_weights_add_to_the_stream_weight():
    rng = np.random.default_rng(3)
    path = W.Path.line(LAYERS)
    res = [W.run_muon(rng, MATS, path, T0, scheme="split", decays=False, photonuclear="mean_loss")
           for _ in range(60)]
    ev, rows = W.families(res, "split")
    for n in np.unique(ev["n"]):
        m = ev["n"] == n
        assert abs(ev["weight"][m].sum() - 1.0) < 1e-12
        assert (ev["ev"][m] == n * SP.STRIDE + ev["j"][m]).all()
    assert rows["j"].max() == max(int(r.sec["forced"].sum()) for r in res)


FORCED_REGIONS = ["DS2Vacuum", "DSInnerCryoShell", "TrackerMother"]
MIN_DRAWS = 25          # a (process, region) is checked only where the scheme makes that many draws on average


def _draws(scheme, reg, n, e):
    """Mean number of independent interactions behind an expectation e per muon over n muons: the forced scheme
    forces one per muon and region crossing; split copies each analog interaction (its occurrence stays analog)."""
    return float(n) if scheme == "forced" and reg in FORCED_REGIONS else n * e


def _check_schemes(scheme, n, layers=LAYERS):
    rng = np.random.default_rng({"analog": 1, "split": 2, "forced": 3}[scheme])
    path = W.Path.line(layers)
    res = [W.run_muon(rng, MATS, path, T0, scheme=scheme, decays=False, forced_regions=FORCED_REGIONS,
                        photonuclear="mean_loss")
           for _ in range(n)]
    exp, _ = _expected(layers, T0)
    checked = set()
    for p, pname in enumerate(SP.PROCESSES):
        mult = 2 if p == 2 else 1
        for reg in exp:
            e = exp[reg][p] * mult
            if _draws(scheme, reg, n, e / mult) < MIN_DRAWS:
                continue
            mean, se, _ = _weighted(res, lambda s: (s["process"] == pname) & (s["region"] == reg) & (s["ke"] > 0))
            assert abs(mean - e) < 4.5 * se + 0.02 * e, (scheme, pname, reg, mean, se, e)
            checked.add(pname)
    return checked


@pytest.mark.slow   # NumPy stepping of 600-3000 muons: minutes per scheme
@pytest.mark.parametrize("scheme,n", [("analog", 3000), ("split", 600), ("forced", 600)])
def test_schemes_give_the_expected_secondaries(scheme, n):
    checked = _check_schemes(scheme, n)
    assert "muIoni" in checked and len(checked) >= (1 if scheme != "forced" else 3), checked


def test_forced_scheme_quick():
    """Per PR: 60 muons through the DS2Vacuum layer, every process forced (split: test_copy_rule_* per PR, the
    expectations in the slow test)."""
    assert _check_schemes("forced", 60, LAYERS[:1]) == set(SP.PROCESSES)


@pytest.mark.slow   # 2800 muons through 100 mm of copper
def test_forced_has_lower_variance_than_split_and_analog():
    rng = np.random.default_rng(5)
    path = W.Path.line(LAYERS[:1])
    sel = lambda s: (s["pdg"] == 11) & (s["ke"] > 80.0) & (s["ke"] < 200.0)
    var = {}
    for scheme, n in (("analog", 2000), ("split", 400), ("forced", 400)):
        res = [W.run_muon(rng, MATS, path, T0, scheme=scheme, decays=False, photonuclear="mean_loss")
               for _ in range(n)]
        var[scheme] = _weighted(res, sel)[2].var()
    assert var["forced"] < var["split"] < var["analog"]


@pytest.mark.slow   # 8000 muons through 4 m of air
def test_decay_streams_add_up_to_the_analog_decay_rate():
    rng = np.random.default_rng(7)
    path = W.Path.line([(3, "Elsewhere", 4000.0)])           # 4 m of air: no loss to speak of, ~13 ns proper time
    tk = 300.0
    p = np.sqrt(tk * (tk + 2 * W.MMU))
    tau_path = 4000.0 * W.MMU / (p * W.C_MM_NS)
    expect = -np.expm1(-tau_path / SP.TAU_MU_NS)
    n = 4000
    run = lambda stream: W.run_muon(rng, MATS, path, tk, scheme="split", stream=stream, step_max=4000.0,
                                    photonuclear="mean_loss")
    mudif = [run("mudif") for _ in range(n)]
    main = [run("main") for _ in range(n)]
    c_mudif = np.array([r.stream_weight * r.sec["weight"][r.sec["process"] == SP.DECAY].sum() if r.keep else 0.0
                        for r in mudif])
    c_main = np.array([r.sec["weight"][r.sec["process"] == SP.DECAY].sum() if r.keep else 0.0 for r in main])
    tot = c_mudif.mean() + c_main.mean()
    se = np.hypot(c_mudif.std() / np.sqrt(n), c_main.std() / np.sqrt(n))
    assert abs(tot - expect) < 4 * se + 1e-3 * expect, (tot, se, expect)
    assert c_main.sum() == 0                                  # every decay in the path is before the window: dropped
    assert all(r.sec["forced"][r.sec["process"] == SP.DECAY].all() for r in mudif)
    assert all(abs(r.stream_weight - SP.decay_stream_weight()) < 1e-12 for r in mudif)


@pytest.fixture(scope="module")
def ci_lib():
    return N.library(N.CI_NAME)          # Al, Fe, Cu, Pb, both signs: shipped in git


def test_nuclear_secondaries(ci_lib):
    rng = np.random.default_rng(11)
    n_sec = 0
    for _ in range(300):
        eps, pdg, ke, d = W.nuclear(rng, M.COPPER, 2.0e4, [0.0, 0.0, 1.0], SP.SOFT_KILL_KE, -1, ci_lib)
        assert 0 < eps < 2.0e4
        assert set(pdg.tolist()) <= {22, 11, -11} and (ke > SP.SOFT_KILL_KE).all()
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, rtol=1e-12)
        n_sec += ke.size
    assert n_sec > 0


def test_photonuclear_switch_moves_the_loss(ci_lib, monkeypatch):
    """With the rate scaled up (plumbing, not physics): library makes Poisson(rate L) muonNuclear interactions per
    muon, their secondaries at weight 1 in every scheme, and its continuous loss leaves the photonuclear part out."""
    for tk in (2e3, 2e4):
        assert W.continuous_dedx(M.LEAD, tk, 80.0, False) < W.continuous_dedx(M.LEAD, tk, 80.0, True)
    rate = 2e-3                                                          # per mm
    monkeypatch.setattr(N, "nuclear_rate_per_mm", lambda mat, tkin, mass=W.MMU: np.full(np.size(tkin), rate))
    path = W.Path.line([(0, "DS2Vacuum", 200.0)])
    rng = np.random.default_rng(12)
    for scheme in ("split", "forced"):
        res = [W.run_muon(rng, MATS, path, T0, scheme=scheme, decays=False, nuc_lib=ci_lib) for _ in range(400)]
        nuc = [r.sec["process"] == W.NUCLEAR for r in res]
        assert all((r.sec["weight"][m] == 1.0).all() and not r.sec["forced"][m].any() for r, m in zip(res, nuc))
        assert sum(m.sum() for m in nuc) > 0
        mean = np.mean([r.extra["n_nuclear"] for r in res])
        assert abs(mean - rate * 200.0) < 4.5 * np.sqrt(rate * 200.0 / 400)
    off = [W.run_muon(rng, MATS, path, T0, scheme="split", decays=False, photonuclear="mean_loss") for _ in range(50)]
    assert all((r.sec["process"] != W.NUCLEAR).all() and r.extra.get("n_nuclear", 0) == 0 for r in off)


def test_pair_xs_switch():
    for tk in (1.0e3, 1.1e3):
        assert W.rates(M.COPPER, tk, 80.0, "table")[2] < W.rates(M.COPPER, tk, 80.0, "model")[2]
    np.testing.assert_allclose(W.rates(M.COPPER, 3e4, 80.0, "table")[2], W.rates(M.COPPER, 3e4, 80.0, "model")[2],
                               rtol=0.01)
    for xs in W.PAIR_XS:                         # the cached lambda table gives musecondaries' rate exactly
        for tk in (900.0, 1.1e3, 5e3, 3e5):
            assert W.rates(M.COPPER, tk, 80.0, xs)[2] == pytest.approx(
                S.pair_rate_per_mm(M.COPPER, np.array([tk]), 80.0, xs=xs)[0], rel=1e-13, abs=0.0)
    with pytest.raises(ValueError):
        W.run_muon(np.random.default_rng(0), MATS, W.Path.line(LAYERS[:1]), T0, pair_xs="other")
