"""Scoring at extra PE thresholds on the same crossings (FomConfig.extra_pe_thresholds), per-muon P_miss for paired
comparisons (keep_p_miss, scan.py), and the chord-length breakdown of the PE closure and stock comparison
(closure.chord_bins). Synthetic counters, both dtypes."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crvfastsim.design import closure as CL                              # noqa: E402
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import kit_task as KT                             # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import optics as O                                # noqa: E402
from crvfastsim.design import scan as S                                  # noqa: E402
from crvfastsim.design import stockcmp as SC                             # noqa: E402
from crvfastsim.design import veto as V                                  # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402

DTYPES = [np.float32, np.float64]


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


@pytest.mark.parametrize("dtype", DTYPES)
def test_extra_thresholds_equal_a_design_at_that_threshold(counters, dtype):
    mu = _muons(3000, seed=21)
    d = M.Design(layer_shifts=(0.0, 20.0, 40.0, 20.0))
    r = F.evaluate(d, mu, _ctx(counters), F.FomConfig(extra_pe_thresholds=(5.0, 12.0)), dtype=dtype)
    base = F.evaluate(d, mu, _ctx(counters), dtype=dtype)
    assert r["inefficiency"] == base["inefficiency"]                   # the design's own thresholds are untouched
    assert r["deadtime_rate_ratio"] == base["deadtime_rate_ratio"] and "inefficiency_pe" not in base
    assert set(r["inefficiency_pe"]) == {"5", "12"}
    for t in (5.0, 12.0):
        one = F.evaluate(M.Design(layer_shifts=d.layer_shifts, pe_threshold=t), mu, _ctx(counters), dtype=dtype)
        got = r["inefficiency_pe"][f"{t:g}"]
        assert got["inefficiency"] == pytest.approx(one["inefficiency"], rel=1e-12)
        assert got["inefficiency_err"] == pytest.approx(one["inefficiency_err"], rel=1e-12)
        assert got["inefficiency_sector"] == pytest.approx(one["inefficiency_sector"], rel=1e-12)
    # a higher threshold loses more muons
    assert r["inefficiency_pe"]["12"]["inefficiency"] >= r["inefficiency_pe"]["5"]["inefficiency"]


@pytest.mark.parametrize("dtype", DTYPES)
def test_keep_p_miss_is_the_inefficiency_per_muon(counters, dtype):
    mu = _muons(3000, seed=22)
    r = F.evaluate(M.Design(), mu, _ctx(counters), F.FomConfig(keep_p_miss=True, extra_pe_thresholds=(12.0,)),
                   dtype=dtype)
    pm = r["p_miss"]
    assert set(pm) == {"design", "12"} and all(q.dtype == np.float32 and len(q) == 3000 for q in pm.values())
    assert float(np.nanmean(pm["design"].astype(np.float64))) == pytest.approx(r["inefficiency"], rel=1e-5)
    assert float(np.nanmean(pm["12"].astype(np.float64))) == pytest.approx(
        r["inefficiency_pe"]["12"]["inefficiency"], rel=1e-5)
    assert np.isnan(pm["design"]).sum() == round(r["stopped_fraction"] * 3000)


def test_pe_threshold_results_agree_between_dtypes(counters):
    mu = _muons(3000, seed=23)
    cfg = F.FomConfig(extra_pe_thresholds=(8.0, 12.0))
    d = M.Design(layer_shifts=(0.0, 25.68, 12.84, 38.52))
    r64 = F.evaluate(d, mu, _ctx(counters), cfg, dtype=np.float64)
    r32 = F.evaluate(d, mu, _ctx(counters), cfg, dtype=np.float32)
    for lab in ("8", "12"):
        a, b = r64["inefficiency_pe"][lab], r32["inefficiency_pe"][lab]
        assert b["inefficiency"] == pytest.approx(a["inefficiency"], rel=1e-3, abs=1e-6)


def test_paired_difference():
    a = np.array([0.1, 0.2, np.nan, 0.4, 0.0], np.float32)
    b = np.array([0.0, 0.2, 0.3, np.nan, 0.1], np.float32)
    d, se, n = S.paired(a, b)
    diff = np.array([0.1, 0.0, -0.1])
    assert n == 3 and d == pytest.approx(diff.mean(), abs=1e-7)
    assert se == pytest.approx(diff.std(ddof=1) / np.sqrt(3), rel=1e-6)
    assert S.paired(a[:1], b[:1])[2] == 1 and np.isnan(S.paired(a[:1], b[:1])[0])


def test_scan_pairs_every_point_with_the_references(counters, tmp_path, monkeypatch):
    mu = _muons(2000, seed=24)
    ctx = _ctx(counters)
    monkeypatch.setattr(KT, "setup", lambda a: (ctx, F.FomConfig(), mu))
    pts = [dict(label="uniform", design=["layer_offset=42"]),
           dict(label="chevron", design=["layer_shift_1=20", "layer_shift_2=40", "layer_shift_3=20"]),
           dict(label="flat", design=["layer_offset=0"])]
    (tmp_path / "pts.json").write_text(json.dumps(pts))
    args = ["--out", str(tmp_path), "--muons", "x.npz", "--lookup-dir", "x", "--dtype", "float64",
            "--pe-scale", "1", "--kappa", "1", "--f-acc", "0.5", "--beta", "1", "--aging-c1", "1", "--aging-ref", "1",
            "--designs", str(tmp_path / "pts.json"), "--pe-thresholds", "12", "--refs", "uniform", "flat",
            "--save-p-miss"]
    assert S.main(args) == 0
    out = json.loads((tmp_path / "scan.json").read_text())
    rows = {r["label"]: r for r in out["rows"]}
    assert [r["label"] for r in out["rows"]] == ["uniform", "chevron", "flat"] and out["refs"] == ["uniform", "flat"]
    for lab, r in rows.items():
        assert set(r["paired"]) == {"uniform", "flat"} and set(r["paired"]["flat"]) == {"design", "12"}
        if lab != "chevron":                       # a reference against itself
            assert r["paired"][lab]["design"]["d_ineff"] == 0.0
        z = np.load(tmp_path / f"p_miss_{lab}.npz")
        for ref in ("uniform", "flat"):
            q = np.load(tmp_path / f"p_miss_{ref}.npz")
            for t in ("design", "12"):
                d, se, n = S.paired(z[t], q[t])
                assert r["paired"][ref][t]["d_ineff"] == pytest.approx(d, abs=1e-15)
        # the paired difference is the difference of the inefficiencies when no muon stops
        if r["stopped_fraction"] == 0.0 and rows["uniform"]["stopped_fraction"] == 0.0:
            assert r["paired"]["uniform"]["design"]["d_ineff"] == pytest.approx(
                r["inefficiency"] - rows["uniform"]["inefficiency"], abs=1e-6)
    assert rows["chevron"]["gap_census"]["layer_shifts_mm"] == [0.0, 20.0, 40.0, 20.0]


def test_scan_refuses_unknown_references(counters, tmp_path, monkeypatch):
    (tmp_path / "pts.json").write_text(json.dumps([dict(label="a", design=[])]))
    monkeypatch.setattr(KT, "setup", lambda a: pytest.fail("no scoring before the check"))
    args = ["--out", str(tmp_path), "--muons", "x", "--lookup-dir", "x", "--dtype", "float32", "--pe-scale", "1",
            "--kappa", "1", "--f-acc", "0.5", "--beta", "1", "--aging-c1", "1", "--aging-ref", "1",
            "--designs", str(tmp_path / "pts.json"), "--refs", "b"]
    with pytest.raises(SystemExit):
        S.main(args)


def test_chord_bins():
    chord = np.array([1.0, 3.0, 4.0, 19.8, 25.0, 50.0])
    hit = np.array([0, 1, 0, 1, 1, 1], bool)
    p = np.array([0.2, 0.6, 0.4, 0.99, 1.0, 1.0])
    pa = np.array([1.0, 9.0, 3.0, 40.0, 50.0, 90.0])
    pb = np.array([2.0, 9.0, 3.0, 40.0, 50.0, 100.0])
    out = CL.chord_bins(chord, hit, p, pa, pb)
    assert sum(b["rows"] for b in out) == 6
    b25 = next(b for b in out if b["chord_lo_mm"] == 2.0)
    assert b25["rows"] == 2 and b25["hit_a"] == 0.5 and b25["hit_b"] == pytest.approx(0.5)
    assert b25["pe_ratio"] == 1.0
    assert out[-1]["chord_hi_mm"] == np.inf and out[-1]["pe_ratio"] == pytest.approx(0.9)


@pytest.mark.parametrize("dtype", DTYPES)
def test_stockcmp_by_chord_closes_on_the_model_itself(counters, dtype):
    """Stock arm = the model's own expected PE: every chord bin has PE ratio 1 and covers every layer row."""
    ctx = _ctx(counters)
    mu = _muons(500, seed=7)
    dg = M.build(M.Design(), counters, {n: s.yield_per_mev for n, s in ctx.sectors.items()})
    idx, pos = V.sector_crossings(dg, mu["origin"], mu["direction"])
    pe = F.sector_pe(dg, ctx, idx, pos, mu["p"], O.OpticsConfig(), np.float64)
    ev, bar, side, pv = idx[:, 0], np.repeat(idx[:, 1], 2), np.tile([0, 1], len(idx)), pe.reshape(-1)
    keep = pv > 0
    pev = np.repeat(ev, 2)[keep]
    pulses = dict(event=pev, idx=np.zeros(keep.sum(), np.int64), bar=bar[keep], side=side[keep], pe=pv[keep])
    first = np.unique(pev * 16 + dg.sector[pulses["bar"]], return_index=True)[1]
    clusters = dict(event=pev[first], cluster=np.arange(len(first)), bar=pulses["bar"][first])
    stock = dict(n_events=len(mu["p"]), muons=dict(event=np.arange(len(mu["p"])), **mu), pulses=pulses,
                 clusters=clusters)
    out = SC.compare(stock, M.Design(), ctx, dtype=dtype)
    assert out["by_chord"]
    tol = 1e-5 if dtype == np.float64 else 1e-3              # float32 crossings move the PE by ~1e-4
    for b in out["by_chord"]:
        assert b["pe_ratio"] == pytest.approx(1.0, rel=tol)
    for s in out["sectors"].values():
        assert sum(b["rows"] for b in s["by_chord"]) >= sum(r["rows"] for r in s["pe"]) > 0


def test_finder_correction_is_the_departure_from_the_stock_offset(counters):
    nominal = M.build(M.Design(), counters)
    assert not F.finder_x_correction(nominal, counters).any()
    stock = M.build(M.Design(layer_offset=42.0), counters)
    np.testing.assert_allclose(F.finder_x_correction(stock, counters), 0.0, atol=1e-12)
    d = M.Design(layer_shifts=(0.0, 30.0, 30.0, 0.0))
    dg = M.build(d, counters)
    corr = F.finder_x_correction(dg, counters)
    u = np.array([0.0, 30.0, 30.0, 0.0]) - 42.0 * np.arange(4)
    np.testing.assert_allclose(np.abs(corr), np.abs(u[dg.layer]), atol=1e-12)   # offsetDirection on the width axis
    # removing it puts the layers back on the stock steps: the finder x of layer j moves by j x 42 x (sign)
    x, _ = V.finder_positions(dg, np.arange(dg.nbars))
    x0, _ = V.finder_positions(stock, np.arange(stock.nbars))
    np.testing.assert_allclose(x - corr, x0, atol=1e-9)


@pytest.mark.parametrize("dtype", DTYPES)
def test_finder_arms(counters, dtype):
    mu = _muons(3000, seed=25)
    cfg = F.FomConfig(extra_pe_thresholds=(12.0,), finder_arms=("corrected", "off"), keep_p_miss=True)
    nom = F.evaluate(M.Design(), mu, _ctx(counters), cfg, dtype=dtype)
    pe = nom["inefficiency_pe"]
    assert set(pe) == {"12", "design|corrected", "12|corrected", "design|off", "12|off"}
    # nothing to correct on the nominal design
    assert pe["design|corrected"]["inefficiency"] == nom["inefficiency"]
    assert pe["12|corrected"]["inefficiency"] == pe["12"]["inefficiency"]
    for d in (M.Design(), M.Design(layer_shifts=(0.0, 30.0, 30.0, 0.0)), M.Design(layer_offset=9.0)):
        r = F.evaluate(d, mu, _ctx(counters), cfg, dtype=dtype)
        q = r["p_miss"]
        for t in ("design", "12"):
            # without the finder cuts no muon is missed more often (finder_factor <= 1)
            assert np.all(q[f"{t}|off"] <= q[t] + 1e-6) and np.all(q[f"{t}|off"] <= q[f"{t}|corrected"] + 1e-6)
    with pytest.raises(ValueError):
        F.evaluate(M.Design(), mu, _ctx(counters), F.FomConfig(finder_arms=("wide",)), dtype=dtype)


def test_corrected_finder_of_a_pattern_sees_the_stock_slopes(counters):
    """The corrected finder's slopes for a V are those of the stock offset: a muon crossing the same counters by index
    has the same corrected x in both."""
    d = M.Design(layer_shifts=(0.0, 30.0, 30.0, 0.0))
    dg, st = M.build(d, counters), M.build(M.Design(), counters)
    assert dg.nbars == st.nbars and np.array_equal(dg.layer, st.layer)
    x, y = V.finder_positions(dg, np.arange(dg.nbars))
    xs, ys = V.finder_positions(st, np.arange(st.nbars))
    np.testing.assert_allclose(x - F.finder_x_correction(dg, counters), xs, atol=1e-9)
    np.testing.assert_allclose(y, ys, atol=1e-9)


def test_parse_finder_arm():
    assert F.parse_finder_arm("corrected") == dict(off=False, corrected=True, nospread=False, slope_test=None,
                                                   slope_windows=())
    assert F.parse_finder_arm("line+slope:T3=-6:6")["slope_test"] == "line"
    assert F.parse_finder_arm("stock+nospread")["slope_test"] == "stock"
    w = F.parse_finder_arm("corrected+slope:T3=-6:6,R1=-5:5+nospread")
    assert w["corrected"] and w["nospread"] and w["slope_windows"] == (("T3", -6.0, 6.0), ("R1", -5.0, 5.0))
    assert F.parse_finder_arm("off")["off"]
    for bad in ("wide", "off+corrected", "corrected+corrected", "slope:", "slope:T3=6:-6", "", "nospread+",
                "slope:T3=-6:6+slope:R1=-5:5", "line+stock", "line+nospread", "line+corrected", "line+line",
                "off+line"):
        with pytest.raises(ValueError):
            F.parse_finder_arm(bad)


@pytest.mark.parametrize("dtype", DTYPES)
def test_finder_arm_combinations(counters, dtype):
    """A slope arm equals a job scored with those windows; widening or dropping a cut never misses a muon more often,
    narrowing never less; corrected combines with a slope arm."""
    import dataclasses
    mu, ctx = _muons(3000, seed=27), _ctx(counters)
    arms = ("slope:A=-0.05:0.05", "slope:A=-9:9", "nospread", "slope:A=-9:9+nospread", "corrected+slope:A=-0.05:0.05",
            "off")
    cfg = F.FomConfig(extra_pe_thresholds=(12.0,), finder_arms=arms, keep_p_miss=True)
    for d in (M.Design(), M.Design(layer_shifts=(0.0, 30.0, 30.0, 0.0))):
        r = F.evaluate(d, mu, ctx, cfg, dtype=dtype)
        q = r["p_miss"]
        job = F.evaluate(d, mu, ctx, dataclasses.replace(cfg, finder_arms=(), slope_windows=(("A", -0.05, 0.05),)),
                         dtype=dtype)
        assert r["inefficiency_pe"]["design|slope:A=-0.05:0.05"]["inefficiency"] == job["inefficiency"]
        np.testing.assert_array_equal(q["12|slope:A=-0.05:0.05"], job["p_miss"]["12"])
        for t in ("design", "12"):
            ok = np.isfinite(q[t])
            assert np.all(q[f"{t}|slope:A=-0.05:0.05"][ok] >= q[t][ok] - 1e-6)
            assert np.all(q[f"{t}|slope:A=-9:9"][ok] <= q[t][ok] + 1e-6)
            assert np.all(q[f"{t}|nospread"][ok] <= q[t][ok] + 1e-6)
            assert np.all(q[f"{t}|slope:A=-9:9+nospread"][ok] <= q[f"{t}|slope:A=-9:9"][ok] + 1e-6)
            assert np.all(q[f"{t}|off"][ok] <= q[f"{t}|slope:A=-9:9+nospread"][ok] + 1e-6)
        if d.layer_shifts is None:            # nothing to correct on the nominal design
            np.testing.assert_array_equal(q["design|corrected+slope:A=-0.05:0.05"], q["design|slope:A=-0.05:0.05"])
    with pytest.raises(ValueError):
        F.evaluate(M.Design(), mu, ctx, F.FomConfig(finder_arms=("slope:Z9=-1:1",)), dtype=dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_arms_reuse_the_time_window_factor_unchanged(counters, dtype):
    """With a time window the arms share one time-window factor per threshold set (veto.p_miss tw_cache): each arm's
    P_miss equals a job scored with that finder alone, at every threshold."""
    import dataclasses
    mu, ctx = _muons(3000, seed=29), _ctx(counters)
    tw = V.TimeWindowConfig(sigma0=3.0, sigma0_chain=3.0, windows=(("A", 0.5), ("B", 0.5)))
    d = M.Design(layer_shifts=(0.0, 30.0, 30.0, 0.0))
    cfg = F.FomConfig(time_window=tw, extra_pe_thresholds=(12.0,), finder_arms=("slope:A=-9:9", "off"),
                      keep_p_miss=True)
    r = F.evaluate(d, mu, ctx, cfg, dtype=dtype)
    assert set(r["p_miss_timing_s"]) == {"design", "12", "design|slope:A=-9:9", "12|slope:A=-9:9", "design|off",
                                         "12|off"}
    one = dataclasses.replace(cfg, finder_arms=())
    wide = F.evaluate(d, mu, ctx, dataclasses.replace(one, slope_windows=(("A", -9.0, 9.0),)), dtype=dtype)
    off = F.evaluate(d, mu, ctx, dataclasses.replace(one, finder_cuts=False), dtype=dtype)
    for t in ("design", "12"):
        np.testing.assert_array_equal(r["p_miss"][f"{t}|slope:A=-9:9"], wide["p_miss"][t])
        np.testing.assert_array_equal(r["p_miss"][f"{t}|off"], off["p_miss"][t])
    plain = F.evaluate(d, mu, ctx, F.FomConfig(time_window=tw), dtype=dtype)
    assert r["inefficiency"] == plain["inefficiency"] and r["inefficiency"] > 0


def test_line_slope_test_unit():
    """veto._line_ok: hits that one straight line crosses pass whatever the layer pattern; a kinked set fails; the
    window applies to the slopes of the lines that cross every counter."""
    pitch = 51.34
    hx, hy = np.full(4, pitch / 2), np.full(4, 10.0)   # abutting counters: every x is in one of them
    y = np.arange(4) * 30.0
    lo, hi = np.array([-6.0]), np.array([6.0])
    g = np.zeros(4, np.int64)
    for shifts in ((0, 42, 84, 126), (0, 14, 14, 0), (0, 25.68, 38.52, 12.84), (0, 25.68, 12.84, 38.52)):
        for b in (0.0, 0.3, -1.2, 2.5):            # a straight track; each layer's hit counter is the one it crosses
            xt = 7.0 + b * y
            x = np.array([s_ + pitch * np.round((xt_ - s_) / pitch) for xt_, s_ in zip(xt, shifts)])
            assert np.all(np.abs(x - xt) <= hx)
            assert V._line_ok(g, x, y, hx, hy, lo, hi, 1)[0]
    x = np.array([0.0, 0.0, 120.0, 0.0])           # no line crosses all four
    assert not V._line_ok(g, x, y, hx, hy, lo, hi, 1)[0]
    x = 2.0 * y                                     # slope 2, outside a [-1, 1] window by more than the tolerance
    assert not V._line_ok(g, x, y, hx, hy, np.array([-1.0]), np.array([1.0]), 1)[0]
    assert V._line_ok(g, x, y, hx, hy, np.array([1.5]), np.array([2.5]), 1)[0]
    assert V._line_ok(np.zeros(1, np.int64), x[:1], y[:1], hx[:1], hy[:1], lo, hi, 1)[0]   # one layer passes
    two = np.r_[g, np.ones(4, np.int64)]            # two groups, one fails
    xx = np.r_[np.zeros(4), [0.0, 0.0, 120.0, 0.0]]
    np.testing.assert_array_equal(V._line_ok(two, xx, np.r_[y, y], np.r_[hx, hx], np.r_[hy, hy],
                                             np.r_[lo, lo], np.r_[hi, hi], 2), [True, False])


@pytest.mark.parametrize("design", [M.Design(), M.Design(layer_shifts=(0.0, 25.68, 12.84, 38.52)),
                                    M.Design(tilt_deg=20.0)])
def test_finder_half_extents_are_the_counter_width_and_thickness(counters, design):
    """veto.finder_half_extents: in every sector (counters along x, y or z; tilted or not) a rectangular counter's box
    along the finder's x is its half width and along y its half thickness, never its half length (dg.halflen is local
    thickness, width, length; the finder axes are Mu2e vectors)."""
    dg = M.build(design, counters)
    bars = np.arange(dg.nbars)
    hx, hy = V.finder_half_extents(dg, bars)
    np.testing.assert_allclose(hx, dg.halflen[:, 1], rtol=0, atol=1e-9)
    np.testing.assert_allclose(hy, dg.halflen[:, 0], rtol=0, atol=1e-9)
    assert np.all(hx < dg.halflen[:, 2])
    assert len(np.unique(dg.sector)) == len(dg.sector_names)    # every sector of the test geometry is covered


@pytest.mark.parametrize("dtype", DTYPES)
def test_line_slope_test_cuts_slopes_outside_the_window(counters, dtype):
    """The line test is a slope cut: with a window far from the muons' slopes it rejects most muons the k-of-N rule
    keeps (a counter box a half length wide in x would let such slopes through), and every muon it keeps is also kept
    with the window wide open."""
    mu, ctx = _muons(3000, seed=37), _ctx(counters)
    far, wide = "slope:A=50:51,B=50:51", "slope:A=-100000:100000,B=-100000:100000"
    cfg = F.FomConfig(finder_arms=(f"line+{far}", f"line+{wide}", "off"), keep_p_miss=True)
    q = F.evaluate(M.Design(), mu, ctx, cfg, dtype=dtype)["p_miss"]
    kept = np.isfinite(q["design"]) & (q["design|off"] < 0.5)
    assert kept.sum() > 50
    lost = q[f"design|line+{far}"][kept] - q["design|off"][kept]
    assert np.mean(lost > 0.5) > 0.5
    assert np.all(q[f"design|line+{far}"][kept] >= q[f"design|line+{wide}"][kept] - 1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_line_slope_test_passes_every_straight_muon(counters, dtype):
    """With windows wide open the line test never rejects a muon (its hit counters are the ones it crosses, on any
    layer pattern), so it equals the stock finder without its slope and spread cuts; at the stock windows it misses
    no muon more often than with them wide open; switchable through FomConfig.finder_slope_test and the arm word."""
    import dataclasses
    mu, ctx = _muons(3000, seed=31), _ctx(counters)
    wide = "slope:A=-100000:100000,B=-100000:100000"
    arms = (f"line+{wide}", f"nospread+{wide}", "line", "stock")
    cfg = F.FomConfig(extra_pe_thresholds=(12.0,), finder_arms=arms, keep_p_miss=True)
    for d in (M.Design(), M.Design(layer_shifts=(0.0, 30.0, 30.0, 0.0)),
              M.Design(layer_shifts=(0.0, 25.68, 38.52, 12.84)), M.Design(layer_shifts=(0.0, 25.68, 12.84, 38.52))):
        r = F.evaluate(d, mu, ctx, cfg, dtype=dtype)
        q = r["p_miss"]
        for t in ("design", "12"):
            ok = np.isfinite(q[t])
            np.testing.assert_allclose(q[f"{t}|line+{wide}"][ok], q[f"{t}|nospread+{wide}"][ok], rtol=0, atol=1e-6)
            assert np.all(q[f"{t}|line"][ok] >= q[f"{t}|line+{wide}"][ok] - 1e-6)
            np.testing.assert_array_equal(q[f"{t}|stock"], q[t])
        line = F.evaluate(d, mu, ctx, dataclasses.replace(cfg, finder_arms=(), finder_slope_test="line"), dtype=dtype)
        np.testing.assert_array_equal(line["p_miss"]["12"], q["12|line"])
        assert line["inefficiency"] == r["inefficiency_pe"]["design|line"]["inefficiency"]
    with pytest.raises(ValueError):
        F.evaluate(M.Design(), mu, ctx, F.FomConfig(finder_slope_test="line", finder_arms=("nospread",)), dtype=dtype)
    with pytest.raises(ValueError):
        F.evaluate(M.Design(), mu, ctx, F.FomConfig(finder_slope_test="kinked"), dtype=dtype)
