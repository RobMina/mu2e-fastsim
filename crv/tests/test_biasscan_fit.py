"""Bias-scan fits (objective.biasscan_fit): the batched Borel spectrum fit recovers known parameters from Poisson
samples in float64 and float32 (and the two agree), the counting and delay rates, and stage 2 recovers per-channel
gain lines (V_bd, slope in bias DAC) and per-FEB laws from a synthetic stage-1 table."""
import numpy as np
import pytest

from crvfastsim.objective import biasscan as B
from crvfastsim.objective import biasscan_fit as F


def _spectra(rng, truth, n_max=12):
    from hepsimlib.likelihood.spectra import spe_spectrum
    mu = np.stack([spe_spectrum(B.AREA_EDGES, *t, n_max=n_max) for t in truth])
    return rng.poisson(mu).astype(np.int64)


TRUTH = np.array([[60000, 560.0, 5.0, 45.0, 25.0, 0.05],
                  [80000, 480.0, -8.0, 40.0, 20.0, 0.12],
                  [50000, 620.0, 0.0, 50.0, 30.0, 0.08],
                  [70000, 400.0, 3.0, 35.0, 18.0, 0.20]])


@pytest.fixture(scope="module")
def fits():
    pytest.importorskip("jax")
    pytest.importorskip("hepsimlib.fit.batched")
    pytest.importorskip("hepsimlib.likelihood.spectra")
    h = _spectra(np.random.default_rng(11), TRUTH)
    return h, {dt: F.fit_area_spectra(h, B.AREA_EDGES, dt, tail=False) for dt in ("float64", "float32")}


TAIL_TRUTH = np.array([[60000, 560.0, 5.0, 45.0, 25.0, 0.10, 0.20, 0.30],
                       [80000, 480.0, -8.0, 40.0, 20.0, 0.20, 0.30, 0.25],
                       [70000, 620.0, 0.0, 50.0, 30.0, 0.15, 0.10, 0.50]])


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_tail_fit_recovers_lam_and_tail_free_fit_is_biased(dtype):
    pytest.importorskip("jax")
    pytest.importorskip("hepsimlib.fit.batched")
    pytest.importorskip("hepsimlib.likelihood.spectra")
    from hepsimlib.likelihood.spectra import spe_spectrum                     # the pin must have the tail: no skip
    mu = np.stack([spe_spectrum(B.AREA_EDGES, *t[:6], p_delayed=t[6], tail_scale=t[7]) for t in TAIL_TRUTH])
    h = np.random.default_rng(21).poisson(mu).astype(np.int64)
    r = F.fit_area_spectra(h, B.AREA_EDGES, dtype, tail=True)
    assert r["fitted"].all() and r["hess_ok"].all() and np.all((r["bound"] & 0b111) == 0)
    assert np.all(r["fit_bytes"] == (8 if dtype == "float64" else 4))
    for i in (1, 5, 6):                                   # gain, cross-talk, tail fraction
        pull = (r["params"][:, i] - TAIL_TRUTH[:, i]) / r["errors"][:, i]
        assert np.all(np.abs(pull) < 5), (F.PNAMES[i], pull)
    assert np.all(r["chi2"] / r["ndf"] < 2.0)
    r0 = F.fit_area_spectra(h, B.AREA_EDGES, dtype, tail=False)
    bias = (r0["params"][:, 5] - TAIL_TRUTH[:, 5]) / r["errors"][:, 5]
    assert np.all(bias > 0) and np.median(bias) > 5, bias                         # lam absorbs the continuum
    assert np.median(r0["chi2"] / r0["ndf"]) > 2.0


def test_spectrum_fit_recovers_truth(fits):
    _, f = fits
    r = f["float64"]
    assert r["fitted"].all() and r["converged"].all()
    for i in (1, 5):                                     # gain and cross-talk
        pull = (r["params"][:, i] - TRUTH[:, i]) / r["errors"][:, i]
        assert np.all(np.abs(pull) < 5), (F.PNAMES[i], pull)
    assert np.all(r["chi2"] / r["ndf"] < 2.0)


def test_float32_agrees_with_float64(fits):
    _, f = fits
    a, b = f["float64"], f["float32"]
    assert np.all(a["fit_bytes"] == 8) and np.all(b["fit_bytes"] == 4)                # each ran in its own dtype
    assert b["converged"].all() and b["hess_ok"].all()
    for i in (1, 5):
        assert np.all(np.abs(a["params"][:, i] - b["params"][:, i]) < 0.5 * a["errors"][:, i])


def test_peak_guess_and_window():
    pytest.importorskip("hepsimlib.likelihood.spectra")
    rng = np.random.default_rng(2)
    h = _spectra(rng, TRUTH[:2])
    g0 = F.peak_guess(h, B.AREA_EDGES)
    assert np.all(np.abs(g0 - TRUTH[:2, 1]) < 0.1 * TRUTH[:2, 1])
    m = F.fit_windows(g0, B.AREA_EDGES)
    c = 0.5 * (B.AREA_EDGES[1:] + B.AREA_EDGES[:-1])
    assert c[m[0]].min() >= 0.6 * g0[0] and c[m[0]].max() <= 4.5 * g0[0]


def test_window_and_rates():
    edges = B.TIME_EDGES
    tf = np.zeros((B.NROC * B.NFEB, len(edges) - 1))
    on = (edges[:-1] >= 125) & (edges[:-1] < 3075)
    tf[0, on] = 1000
    L = F.window_length(tf, edges)
    assert L[0] == pytest.approx(on.sum() * 12.5) and L[1] == 0
    d = {"time_feb": tf, "time_edges": edges, "roc": np.array([1]), "feb": np.array([1]),
         "n_live": np.array([1000, 0, 0, 0]), "n_pulses": np.array([295000])}
    rate, err, Lc = F.dark_rate(d)
    assert rate[0] == pytest.approx(295000 / (1000 * L[0]))


def test_delay_slope_rate_recovers_exponential():
    rng = np.random.default_rng(5)
    rate, n = 1e-4, 400000
    t = rng.exponential(1 / rate, n)
    e = np.arange(0.0, 1000.0 + 1e-9, 2.5)
    h, _ = np.histogram(t, e)
    d = {"delay_edges": e, "delay": h[None, :].astype(float), "n_starts": np.array([n])}
    r, err = F.delay_slope_rate(d, 125.0)
    assert abs(r[0] - rate) < 4 * err[0]


def test_stage2_recovers_lines_and_laws():
    rng = np.random.default_rng(7)
    runs = np.arange(10)
    bias = {(int(r), 1, 0): 2600.0 + 25.0 * r for r in runs}
    rows = {k: [] for k in ("run", "channel", "roc", "feb", "febch", "bar", "sipm", "gain", "gain_err", "lam",
                            "lam_err", "rate", "rate_err", "p_delayed", "p_delayed_err", "chi2", "ndf")}
    truth = {}
    for ch in range(8):
        vbd, sl = 2450.0 + 3 * ch, 3.5 + 0.1 * ch
        truth[ch] = (vbd, sl)
        for r in runs:
            V = bias[(int(r), 1, 0)]
            vov = V - vbd
            g = sl * vov
            vals = dict(run=r, channel=ch, roc=1, feb=1, febch=ch, bar=ch // 4, sipm=ch % 4,
                        gain=g + rng.normal(0, 1.0), gain_err=1.0,
                        lam=0.001 * vov + 2e-6 * vov ** 2 + rng.normal(0, 0.002), lam_err=0.002,
                        rate=1e-6 * vov + 1e-9 * vov ** 2 + rng.normal(0, 1e-6), rate_err=1e-6,
                        p_delayed=5e-5 * vov + rng.normal(0, 1e-4), p_delayed_err=1e-4, chi2=50.0, ndf=50)
            for k, v in vals.items():
                rows[k].append(v)
    t = {k: np.asarray(v) for k, v in rows.items()}
    t["fitted"] = t["converged"] = t["hess_ok"] = np.ones(len(t["run"]), bool)
    res = F.stage2(t, bias)
    assert len(res["channels"]) == 8
    for c in res["channels"]:
        vbd, sl = truth[c["channel"]]
        assert abs(c["v_bd_dac"] - vbd) < 5 * c["v_bd_dac_err"]
        assert abs(c["slope"] - sl) < 5 * c["slope_err"]
    feb = res["febs"][0]
    assert abs(feb["lam"]["coef"][0] - 0.001) < 5 * feb["lam"]["err"][0]
    assert abs(feb["p_delayed"]["coef"][0] - 5e-5) < 5 * feb["p_delayed"]["err"][0]


def test_stage2_free_bias_finds_repeated_step():
    rng = np.random.default_rng(9)
    true_v = {r: 2600.0 + 25.0 * r for r in range(8)}
    true_v[8] = true_v[3]                                   # a repeated step the nominal list does not know
    nominal = {r: 2600.0 + 25.0 * r for r in range(9)}       # nominal says run 8 is a new step (2800)
    rows = {k: [] for k in ("run", "channel", "roc", "feb", "febch", "gain", "gain_err", "chi2", "ndf")}
    for ch in range(40):
        vbd, sl = 2450.0 + rng.normal(0, 5), 3.5 + rng.normal(0, 0.2)
        for r, V in true_v.items():
            for k, v in dict(run=r, channel=ch, roc=1, feb=1 + ch // 64, febch=ch % 64,
                             gain=sl * (V - vbd) + rng.normal(0, 0.5), gain_err=0.5, chi2=50.0, ndf=50).items():
                rows[k].append(v)
    t = {k: np.asarray(v) for k, v in rows.items()}
    t["fitted"] = t["converged"] = t["hess_ok"] = np.ones(len(t["run"]), bool)
    res = F.stage2_free_bias(t, nominal)
    fit = {x["run"]: x["bias_fit_dac"] for x in res["runs"]}
    assert abs(fit[8] - fit[3]) < 2.0                       # the data say run 8 repeats run 3
    assert max(abs(x["residual_dac"]) for x in res["runs"]) > 50


def test_stage2_free_bias_survives_missing_high_bias_rows():
    """Rows missing at high bias for most channels (as when spectrum fits fail there) must not collapse the run scale."""
    rng = np.random.default_rng(11)
    true_v = {r: 2666.0 + 8.0 * r for r in range(21)}
    rows = {k: [] for k in ("run", "channel", "roc", "feb", "febch", "gain", "gain_err", "chi2", "ndf")}
    for ch in range(64):
        vbd, sl = 2580.0 + rng.normal(0, 8), 2.0 + rng.normal(0, 0.1)
        for r, V in true_v.items():
            if r > 10 and ch >= 8:                           # only 8 channels keep their high-bias rows
                continue
            for k, v in dict(run=r, channel=ch, roc=1, feb=1, febch=ch, gain=sl * (V - vbd) + rng.normal(0, 0.3),
                             gain_err=0.3 * (1 + rng.random()), chi2=50.0, ndf=50).items():
                rows[k].append(v)
    t = {k: np.asarray(v) for k, v in rows.items()}
    t["fitted"] = t["converged"] = t["hess_ok"] = np.ones(len(t["run"]), bool)
    res = F.stage2_free_bias(t, true_v)
    assert res["gauge"]["rms_residual_dac"] < 1.0
    assert len(res["channels"]) == 64
    vbd_fit = np.array([c["v_bd_dac"] for c in res["channels"]])
    assert np.all(np.abs(vbd_fit - 2580.0) < 40)


def _free_bias_table(rng, true_v, nch=48, err=0.4):
    rows = {k: [] for k in ("run", "channel", "roc", "feb", "febch", "gain", "gain_err", "chi2", "ndf")}
    truth = {}
    for ch in range(nch):
        vbd, sl = 2580.0 + rng.normal(0, 8), 2.0 + rng.normal(0, 0.1)
        truth[ch] = vbd
        for r, V in true_v.items():
            for k, v in dict(run=r, channel=ch, roc=1, feb=1, febch=ch, gain=sl * (V - vbd) + rng.normal(0, err),
                             gain_err=err, chi2=50.0, ndf=50).items():
                rows[k].append(v)
    t = {k: np.asarray(v) for k, v in rows.items()}
    n = len(t["run"])
    t["fitted"], t["converged"], t["hess_ok"] = np.ones(n, bool), np.ones(n, bool), np.ones(n, bool)
    t["bound"] = np.zeros(n, np.int64)
    return t, truth


def test_select_rows_drops_bound_unconverged_and_bad_chi2():
    t = {"fitted": np.ones(6, bool), "converged": np.array([1, 1, 0, 1, 1, 1], bool),
         "hess_ok": np.array([1, 1, 1, 0, 1, 1], bool), "gain_err": np.ones(6), "chi2": np.array([10.] * 5 + [900.]),
         "ndf": np.full(6, 10), "bound": np.array([0, 1 << F.PNAMES.index("gain"), 0, 0, 1 << F.PNAMES.index("lam"), 0])}
    assert F.select_rows(t).tolist() == [True, False, False, False, True, False]     # lam at 0 is allowed


def test_stage2_free_bias_rejects_outliers_and_pinned_rows():
    """Wrong gains (a failed peak guess) in 3% of the rows: flagged at a bound they are cut, unflagged they are
    rejected as outliers; the run biases and V_bd stay within their errors."""
    rng = np.random.default_rng(13)
    true_v = {r: 2666.0 + 8.0 * r for r in range(21)}
    t, truth = _free_bias_table(rng, true_v)
    bad = rng.random(len(t["run"])) < 0.03
    t["gain"] = np.where(bad, 1.6 * t["gain"] + 40.0, t["gain"])
    t["bound"][bad[:]] = np.where(rng.random(bad.sum()) < 0.5, 1 << F.PNAMES.index("gain"), 0)
    res = F.stage2_free_bias(t, true_v)
    assert res["gauge"]["n_outliers"] > 0
    for x in res["runs"]:
        assert abs(x["bias_fit_dac"] - true_v[x["run"]]) < 5 * x["bias_fit_err_dac"] + 0.5
        assert not x["bias_inferred"]
    pulls = [(c["v_bd_dac"] - truth[c["channel"]]) / c["v_bd_dac_err"] for c in res["channels"]]
    assert len(pulls) == 48 and np.max(np.abs(pulls)) < 5


def test_stage2_free_bias_flags_runs_without_nominal_and_carries_the_gauge():
    """Runs 0-9 of a second scan with no nominal value are inferred through the shared channel lines; a nominal list
    with a 3 DAC scatter gives a gauge error that dominates the absolute V_bd error and is common to all channels."""
    rng = np.random.default_rng(17)
    true_v = {r: 2666.0 + 8.0 * r for r in range(21)}
    true_v.update({100 + r: 2600.0 + 15.0 * r for r in range(10)})
    t, truth = _free_bias_table(rng, true_v)
    nominal = {r: true_v[r] + rng.normal(0, 3.0) for r in range(21)}
    res = F.stage2_free_bias(t, nominal)
    inferred = {x["run"]: x for x in res["runs"] if x["bias_inferred"]}
    assert sorted(inferred) == list(range(100, 110))
    for r, x in inferred.items():
        assert x["bias_nominal_dac"] is None and abs(x["bias_fit_dac"] - true_v[r]) < 5 * x["bias_fit_err_dac"]
    eg = np.array([c["v_bd_dac_err_gauge"] for c in res["channels"]])
    es = np.array([c["v_bd_dac_err_stat"] for c in res["channels"]])
    assert np.all(eg > 0) and np.median(eg) > np.median(es)
    assert np.ptp(eg) < 0.5 * np.median(eg)                     # one gauge for all: varies only with V_bd
    pulls = [(c["v_bd_dac"] - truth[c["channel"]]) / c["v_bd_dac_err"] for c in res["channels"]]
    assert np.max(np.abs(pulls)) < 5


def test_delayed_fraction_counts_every_later_pulse():
    d = {"n_pulses0": np.array([100]), "n_pulses": np.array([130]), "area1": np.zeros((1, 600))}
    d["area1"][0, 10] = 20                                                         # 10 later pulses out of range
    raw, corr, err = F.delayed_fraction(d, np.array([1e-4]), 50.0)
    assert raw[0] == pytest.approx(0.30) and corr[0] == pytest.approx(0.30 - 5e-3)


def _reduced_run(run, truth, rng):
    """A reduced dict of one run whose first-pulse area spectra follow ``truth`` rows (channels 0.. of FEB 1)."""
    from hepsimlib.likelihood.spectra import spe_spectrum
    K = len(truth)
    counts = np.array([K])
    p = {"ROC": np.ones(K, np.int64), "FEB": np.ones(K, np.int64), "FEBchannel": np.arange(K), "time": np.full(K, 300.),
         "pulseHeight": np.full(K, 20.), "pulseBeta": np.full(K, 10.), "sequenceIndex": np.zeros(K, np.int64)}
    p["barId"], p["SiPMId"], p["sectorId"] = np.arange(K) // 4, np.arange(K) % 4, np.zeros(K, np.int64)
    acc = B.Accumulator()
    acc.add(counts, p, np.ones(B.NROC))
    d = acc.to_dict({"run": run, "url": f"r{run}"})
    d["area0"] = rng.poisson(np.stack([spe_spectrum(B.AREA_EDGES, *t, n_max=12) for t in truth])).astype(np.int64)
    return d


def test_stage1_tables_from_dicts_and_files_agree(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("hepsimlib.fit.batched")
    pytest.importorskip("hepsimlib.likelihood.spectra")
    rng = np.random.default_rng(23)
    ds = [_reduced_run(124291, TRUTH[:3], rng), _reduced_run(124292, TRUTH[1:], rng)]
    t = F.stage1(ds, "float64", tail=False)
    assert t["run"].tolist() == [124291] * 3 + [124292] * 3
    assert np.all(t["fit_bytes"] == 8) and F.select_rows(t).all()
    want = np.concatenate([TRUTH[:3, 1], TRUTH[1:, 1]])
    assert np.all(np.abs(t["gain"] - want) < 5 * t["gain_err"])
    paths = []
    for i, d in enumerate(ds[::-1]):                                               # file order must not matter
        paths.append(tmp_path / f"red_{i}.npz")
        B.save(paths[-1], d)
    assert [F.shard_run(p) for p in paths] == [124292, 124291]
    tf = F.stage1_files(paths, "float64", tail=False)
    for k in ("run", "channel", "gain", "lam", "bound"):
        assert np.allclose(tf[k], t[k], rtol=1e-6, atol=0), k
