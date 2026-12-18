"""crvfastsim.design.swap: stock modules replaced by more granular modules of the same envelope. Synthetic counters
file and lookup tables only."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import swap as S                                  # noqa: E402
from crvfastsim.design import veto as V                                  # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402
from test_design_triangle import _rect_table, _tri_table                 # noqa: E402

GROUPS = (("A", "gA"), ("B", "gB"))
DTYPES = [np.float64, np.float32]


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


def _dg0(counters):
    return M.build(M.Design(), counters)


def _local(dg, bars, s):
    A = dg.axes[s]
    loc = dg.center[bars] @ A.T
    return loc - dg.halflen[bars], loc + dg.halflen[bars]


def _native_ctx(counters, t=19.8, w=40.0, tri=True):
    ctx = _ctx(counters)
    mk = _tri_table if tri else _rect_table
    ctx.native_lookup_dir = "synthetic"
    ctx.native_tables = {"3000_0": mk(t=t, w=w), "3000_1": mk("3000_1", 1, t=t, w=w)}
    return ctx


REPS = [S.Replacement(counters=32), S.Replacement(n_layers=8), S.Replacement(n_layers=8, stack="split"),
        S.Replacement(n_layers=6, thickness=12.0, counters=24, coincidence_layers=4),
        S.Replacement(profile="triangle", width=40.0, thickness=19.8, optics="native"),
        S.Replacement(n_layers=3, profile="triangle", width=42.38, thickness=30.0, flip=True),
        S.Replacement(n_layers=3, thickness=30.0, width=42.38)]


def test_identity_swap_rebuilds_the_stock_module(counters):
    dg0 = _dg0(counters)
    sw = S.build({("A", 1): S.Replacement()}, dg0, counters)
    p = sw.pseudo["A.m1"]
    new = np.flatnonzero(sw.dg.sector == p["index"])
    old = sw.removed_bars
    assert len(new) == len(old) == 64
    o1 = np.lexsort((dg0.center[old, 2], dg0.center[old, 1], dg0.center[old, 0]))
    o2 = np.lexsort((sw.dg.center[new, 2], sw.dg.center[new, 1], sw.dg.center[new, 0]))
    np.testing.assert_allclose(sw.dg.center[new][o2], dg0.center[old][o1], atol=1e-9)
    np.testing.assert_allclose(sw.dg.halflen[new][o2], dg0.halflen[old][o1], atol=1e-9)
    na = np.flatnonzero(sw.dg.abs_sector == p["index"])
    assert len(na) == len(sw.removed_abs) == 3
    np.testing.assert_allclose(np.sort(sw.dg.abs_center[na], 0), np.sort(dg0.abs_center[sw.removed_abs], 0), atol=1e-9)
    np.testing.assert_allclose(np.sort(sw.dg.abs_halflen[na], 0), np.sort(dg0.abs_halflen[sw.removed_abs], 0),
                               atol=1e-9)
    assert sw.dg.nbars == dg0.nbars and sw.dg.sector_names[-1] == "A.m1"


@pytest.mark.parametrize("rep", REPS, ids=lambda r: f"{r.profile}{r.n_layers}{r.stack}")
def test_replacements_stay_in_the_stock_envelope(counters, rep):
    dg0 = _dg0(counters)
    env = S.envelopes(dg0)[("A", 1)]
    sw = S.build({("A", 1): rep}, dg0, counters)
    p = sw.pseudo["A.m1"]
    b = np.flatnonzero(sw.dg.sector == p["index"])
    lo, hi = _local(sw.dg, b, env.sector)
    a = np.flatnonzero(sw.dg.abs_sector == p["index"])
    A = sw.dg.axes[env.sector]
    alo = sw.dg.abs_center[a] @ A.T - sw.dg.abs_halflen[a]
    ahi = sw.dg.abs_center[a] @ A.T + sw.dg.abs_halflen[a]
    g = [env.g_low + j * env.off_step for j in range(env.n_layers)]
    box_lo = np.array([env.n_low, min(g), env.l_center - env.l_half]) - 1e-6
    box_hi = np.array([env.n_low + env.height, max(g) + env.span, env.l_center + env.l_half]) + 1e-6
    for L_, H_ in ((lo, hi), (alo, ahi)):
        assert np.all(L_ >= box_lo) and np.all(H_ <= box_hi)
    assert len(b) == rep.n_layers * p["counters"]
    # every layer within the stock span along g, layers stacked without overlap along n
    for j in range(rep.n_layers):
        r = sw.dg.layer[b] == j
        assert hi[r, 1].max() - lo[r, 1].min() <= env.span + 1e-6
    tops = [hi[sw.dg.layer[b] == j, 0].max() for j in range(rep.n_layers)]
    bots = [lo[sw.dg.layer[b] == j, 0].min() for j in range(rep.n_layers)]
    assert all(bots[j + 1] >= tops[j] - 1e-9 for j in range(rep.n_layers - 1))
    if rep.profile == "rect":                    # rectangles of one layer do not overlap
        for j in range(rep.n_layers):
            r = np.flatnonzero(sw.dg.layer[b] == j)
            gl, gh = np.sort(lo[r, 1]), np.sort(hi[r, 1])
            assert np.all(gl[1:] >= gh[:-1] - 1e-9)
    else:
        assert set(np.unique(sw.dg.orient[b])) == {-1, 1}


@pytest.mark.parametrize("rep", [S.Replacement(), S.Replacement(counters=24), S.Replacement(counters=48),
                                 S.Replacement(n_layers=8, stack="split"), S.Replacement(n_layers=6),
                                 S.Replacement(n_layers=3, thickness=30.0)], ids=lambda r: f"{r.n_layers}{r.stack}"
                                                                                        f"{r.counters}")
def test_layers_keep_the_stock_footprints(counters, rep):
    """A swapped module tiles with its stock neighbours layer by layer: layer j of a split stack covers stock layer
    j // 2's footprint, a uniform stack runs from stock layer 0's to stock layer 3's in equal steps."""
    dg0 = _dg0(counters)
    env = S.envelopes(dg0)[("A", 1)]
    sw = S.build({("A", 1): rep}, dg0, counters)
    b = np.flatnonzero(sw.dg.sector == sw.pseudo["A.m1"]["index"])
    lo, hi = _local(sw.dg, b, env.sector)
    old = sw.removed_bars
    olo, ohi = _local(dg0, old, env.sector)
    order = sorted(range(4), key=lambda j: olo[dg0.layer[old] == j, 0].min())     # stock layers from the bottom up
    stock = [(olo[dg0.layer[old] == j, 1].min(), ohi[dg0.layer[old] == j, 1].max()) for j in order]
    n = rep.n_layers
    for j in range(n):
        r = sw.dg.layer[b] == j
        if rep.stack == "split":
            want = stock[j // (n // 4)]
        else:
            f = j / (n - 1)
            want = tuple(stock[0][i] + f * (stock[3][i] - stock[0][i]) for i in (0, 1))
        assert lo[r, 1].min() == pytest.approx(want[0], abs=1e-6)
        assert hi[r, 1].max() == pytest.approx(want[1], abs=1e-6)


@pytest.mark.pr_params("float32")   # the float64 search (~140 s cold) runs with --runslow
@pytest.mark.parametrize("dtype", DTYPES)
def test_mixed_layer_counts_search(counters, dtype):
    """Modules of another layer count: 'either' is the per-muon minimum of 'alone' and 'slots'; a module with the
    stock layer count is grouped with its parent whatever the mode."""
    mu = _muons(4000)
    ctx = _ctx(counters)
    cfg = F.FomConfig(coincidence_groups=GROUPS)
    nom = S.nominal(mu, ctx, cfg, dtype)
    for rep in (S.Replacement(n_layers=8, stack="split"), S.Replacement(n_layers=6, coincidence_layers=4)):
        sw = {("A", 1): rep, ("A", 2): rep}
        r = {m: S.evaluate(sw, mu, ctx, cfg, dtype, nom=nom, mixed=m) for m in S.MIXED}
        assert r["either"]["inefficiency"] <= min(r["alone"]["inefficiency"], r["slots"]["inefficiency"]) + 1e-15
        assert r["either"]["slot_searched"] == r["slots"]["slot_searched"] == ["A.m1", "A.m2"]
        assert r["alone"]["slot_searched"] == [] and r["either"]["grouped_with_parent"] == []
    r = {m: S.evaluate({("A", 1): S.Replacement(counters=32)}, mu, ctx, cfg, dtype, nom=nom, mixed=m)
         for m in S.MIXED}
    assert r["alone"]["inefficiency"] == r["slots"]["inefficiency"] == r["either"]["inefficiency"]
    assert r["either"]["grouped_with_parent"] == ["A.m1"] and r["either"]["slot_searched"] == []
    with pytest.raises(ValueError):
        S.evaluate({("A", 1): S.Replacement()}, mu, ctx, cfg, dtype, nom=nom, mixed="both")


def test_any_combination_search():
    from crvfastsim.design import veto as V
    # second layer: the most-lit counter gives slope 4 (window -6..3), its neighbour slope 1
    assert V._any_combination([[0.0], [40.0, 10.0]], [[0.0], [10.0, 10.0]], 2, -6, 3, 3) is True
    assert V._any_combination([[0.0], [40.0]], [[0.0], [10.0]], 2, -6, 3, 3) is False
    # 2 of 3 layers: the middle layer is off the line, the outer two pass
    assert V._any_combination([[0.0], [100.0], [20.0]], [[0.0], [10.0], [20.0]], 2, -6, 3, 3) is True
    assert V._any_combination([[0.0], [100.0], [20.0]], [[0.0], [10.0], [20.0]], 3, -6, 3, 3) is False


@pytest.mark.pr_params("float32")   # the float64 searches (~110 s cold) run with --runslow
@pytest.mark.parametrize("dtype", DTYPES)
def test_rect_finder_any_only_recovers(counters, dtype):
    """Offline's combination search passes every track the most-lit rule passes; the identity swap stays exact."""
    mu = _muons(4000)
    ctx = _ctx(counters)
    lit = F.FomConfig(coincidence_groups=GROUPS, rect_finder="most_lit")
    anyc = F.FomConfig(coincidence_groups=GROUPS, rect_finder="any")
    a = S.nominal(mu, ctx, lit, dtype)
    b = S.nominal(mu, ctx, anyc, dtype)
    assert np.all(b.scored.pm <= a.scored.pm + 1e-12)
    r = S.evaluate({("A", 1): S.Replacement(), ("B", 0): S.Replacement()}, mu, ctx, anyc, dtype, nom=b)
    assert abs(r["delta_inefficiency"]) < 1e-12
    for rep in (S.Replacement(counters=32), S.Replacement(n_layers=8, stack="split")):
        r1 = S.evaluate({("A", 1): rep}, mu, ctx, lit, dtype, nom=a)
        r2 = S.evaluate({("A", 1): rep}, mu, ctx, anyc, dtype, nom=b)
        assert r2["inefficiency"] <= r1["inefficiency"] + 1e-15
    with pytest.raises(ValueError):
        S.nominal(mu, ctx, F.FomConfig(rect_finder="best"), dtype)


def test_stacks():
    env = S.Envelope(0, 0, 0.0, 4 * 19.8 + 3 * 9.525, 0.0, -42.0, 822.84, 0.0, 1000.0, 4, 19.8, 51.34, 16,
                     (9.525,) * 3)
    t, gaps = S.stack(S.Replacement(n_layers=8, stack="split"), env)
    assert t == pytest.approx(9.9)
    assert [g for g, _ in gaps] == pytest.approx([0, 9.525, 0, 9.525, 0, 9.525, 0])
    assert [a for _, a in gaps] == [False, True, False, True, False, True, False]
    t, gaps = S.stack(S.Replacement(n_layers=8), env)
    assert t == pytest.approx(9.9) and gaps[0][0] == pytest.approx(3 * 9.525 / 7)
    t, gaps = S.stack(S.Replacement(), env)
    assert t == pytest.approx(19.8) and gaps[0][0] == pytest.approx(9.525)
    with pytest.raises(ValueError):
        S.stack(S.Replacement(n_layers=4, thickness=30.0), env)
    with pytest.raises(ValueError):
        S.stack(S.Replacement(n_layers=6, stack="split"), env)


def test_replacement_validation():
    with pytest.raises(ValueError):
        S.Replacement(profile="triangle")
    with pytest.raises(ValueError):
        S.Replacement(flip=True)
    assert S.Replacement(width=30.0).width == 30.0          # rectangles of a given width, as many as fit
    with pytest.raises(ValueError):
        S.Replacement(n_layers=4, coincidence_layers=5)
    with pytest.raises(ValueError):
        S.Replacement(profile="triangle", width=40.0, fiber_diameter=2.0)
    assert S.parse_modules("T4.m6, R2.m10") == [("T4", 6), ("R2", 10)]
    with pytest.raises(ValueError):
        S.parse_modules("T4m6")
    with pytest.raises(ValueError):
        S.parse_modules("T4.m6,T4.m6")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("groups", [(), GROUPS])
def test_nominal_equals_fom_evaluate(counters, dtype, groups):
    mu = _muons(3000)
    cfg = F.FomConfig(coincidence_groups=groups)
    nom = S.nominal(mu, _ctx(counters), cfg, dtype)
    r = F.evaluate(M.Design(), mu, _ctx(counters), cfg, dtype=dtype)
    live = ~nom.scored.stopped
    assert nom.scored.pm[live].mean() == pytest.approx(r["inefficiency"], rel=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_nominal_cache_round_trip(counters, dtype, tmp_path):
    mu = _muons(3000)
    cfg = F.FomConfig(coincidence_groups=GROUPS)
    cache = str(tmp_path / "cache")
    a = S.nominal(mu, _ctx(counters), cfg, dtype)
    b = S.nominal(mu, _ctx(counters), cfg, dtype, cache_dir=cache)          # scored and saved
    assert len(list((tmp_path / "cache").glob("nominal_*.npz"))) == 1
    c = S.nominal(mu, _ctx(counters), cfg, dtype, cache_dir=cache)          # loaded
    for x in (b, c):
        for k in ("pm", "stopped", "idx"):
            np.testing.assert_array_equal(getattr(x.scored, k), getattr(a.scored, k))
        assert list(x.scored.top) == list(a.scored.top) and x.scored.names == a.scored.names
    rep = S.Replacement(n_layers=8, stack="split")
    r0 = S.evaluate({("A", 1): rep}, mu, _ctx(counters), cfg, dtype, nom=a)
    r1 = S.evaluate({("A", 1): rep}, mu, _ctx(counters), cfg, dtype, nom=c)
    for k in ("inefficiency", "inefficiency_stock", "delta_inefficiency", "deadtime_rate_ratio", "ly_margin"):
        assert r0[k] == r1[k], k
    key = S.nominal_key(mu, _ctx(counters), cfg, dtype)
    assert S.nominal_key(_muons(3000, seed=2), _ctx(counters), cfg, dtype) != key
    assert S.nominal_key(mu, _ctx(counters), F.FomConfig(), dtype) != key
    assert S.nominal_key(mu, _ctx(counters), cfg, np.float32 if dtype == np.float64 else np.float64) != key


@pytest.mark.parametrize("dtype", DTYPES)
def test_identity_swap_grouped_is_exact(counters, dtype):
    mu = _muons(3000)
    cfg = F.FomConfig(coincidence_groups=GROUPS)
    r = S.evaluate({("A", 1): S.Replacement(), ("B", 0): S.Replacement()}, mu, _ctx(counters), cfg, dtype)
    assert r["grouped_with_parent"] == ["A.m1", "B.m0"]
    assert r["inefficiency"] == pytest.approx(r["inefficiency_stock"], rel=1e-9, abs=1e-15)
    assert abs(r["delta_inefficiency"]) < 1e-12
    assert r["deadtime_rate_ratio"] == pytest.approx(1.0, rel=1e-12)
    assert r["cost"] == pytest.approx(1.0) and r["module_cost"] == pytest.approx(1.0)
    assert r["channels_added"] == 0
    assert r["ly_ratio"] == pytest.approx(1.0, rel=1e-9)
    assert r["ly_margin"] == pytest.approx(F.FomConfig().aging_c1 / F.FomConfig().aging_ref, rel=1e-9)


# split8 in float64 (~250 s cold) runs with --runslow; per PR the other two replacements in float64 and all three in
# float32
@pytest.mark.pr_params("rect32-float64", "tri-float64", "split8-float32", "rect32-float32", "tri-float32")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rep", [S.Replacement(n_layers=8, stack="split", coincidence_layers=6),
                                 S.Replacement(counters=32),
                                 S.Replacement(profile="triangle", width=40.0, thickness=19.8, optics="native")],
                         ids=["split8", "rect32", "tri"])
def test_affected_subset_equals_full_rescore(counters, dtype, rep):
    mu = _muons(3000)
    ctx = _native_ctx(counters)
    for cfg in (F.FomConfig(), F.FomConfig(coincidence_groups=GROUPS)):
        nom = S.nominal(mu, ctx, cfg, dtype)
        sw = {("A", 1): rep, ("A", 2): rep}
        a = S.evaluate(sw, mu, ctx, cfg, dtype, nom=nom)
        b = S.evaluate(sw, mu, ctx, cfg, dtype, nom=nom, full=True)
        assert 0 < a["n_affected"] < b["n_affected"] == len(mu["p"])
        for k in ("inefficiency", "delta_inefficiency", "deadtime_rate_ratio", "cost", "ly_margin"):
            assert a[k] == pytest.approx(b[k], rel=1e-12, abs=1e-15), k


def test_more_layers_change_the_figures(counters):
    mu = _muons(4000)
    ctx = _ctx(counters)
    cfg = F.FomConfig()
    nom = S.nominal(mu, ctx, cfg)
    sw = {("A", 1): S.Replacement(n_layers=8, stack="split", coincidence_layers=6)}
    r = S.evaluate(sw, mu, ctx, cfg, nom=nom)
    assert r["channels_added"] == 64 * 2 * 2              # 64 more counters, 2 fibers, read at both ends (A)
    assert r["module_cost_rel"]["channels"] == pytest.approx(2.0)
    assert r["module_cost_rel"]["scint_m3"] == pytest.approx(1.0)
    assert r["module_cost_rel"]["absorber_t"] == pytest.approx(1.0)
    assert r["ly_ratio"] < 0.7                           # half-thickness counters
    assert r["coincidence"]["A.m1"] == "6 of 8, 8 PE"
    assert r["grouped_with_parent"] == []
    assert np.isfinite(r["deadtime_rate_ratio"]) and r["deadtime_rate_ratio"] > 0


def test_scaled_prisms_at_the_reference_section_equal_native(counters):
    mu = _muons(3000)
    ctx = _native_ctx(counters)
    cfg = F.FomConfig()
    nom = S.nominal(mu, ctx, cfg)
    nat = S.Replacement(profile="triangle", width=40.0, thickness=19.8, optics="native")
    sca = dataclasses.replace(nat, optics="scaled")
    a = S.evaluate({("A", 1): nat}, mu, ctx, cfg, nom=nom)
    b = S.evaluate({("A", 1): sca}, mu, ctx, cfg, nom=nom, ref_prism=(19.8, 40.0))
    assert b["replacement"]["A.m1"]["optics_mode"] == "tri_scaled"
    for k in ("inefficiency", "ly_margin", "deadtime_rate_ratio"):
        assert a[k] == pytest.approx(b[k], rel=1e-9), k
    with pytest.raises(ValueError):
        S.evaluate({("A", 1): sca}, mu, ctx, cfg, nom=nom)
    # a smaller prism read on the reference table: light scales with the path (thickness) and the perimeter ratio
    c = S.evaluate({("A", 1): dataclasses.replace(sca, thickness=15.0, width=30.0)}, mu, ctx, cfg, nom=nom,
                   ref_prism=(19.8, 40.0))
    expect = 15.0 / 19.8 * (S.prism_perimeter(19.8, 40.0) / S.prism_perimeter(15.0, 30.0)) ** cfg.optics.alpha_g
    assert c["ly_ratio"] / b["ly_ratio"] == pytest.approx(expect, rel=1e-4)


@pytest.mark.parametrize("dtype", DTYPES)
def test_identity_swap_ungrouped_is_exact(counters, dtype):
    """With no coincidence groups (the kit default) the swapped module is searched with its own parent sector."""
    mu = _muons(3000)
    r = S.evaluate({("A", 1): S.Replacement(), ("B", 0): S.Replacement()}, mu, _ctx(counters), F.FomConfig(), dtype)
    assert r["grouped_with_parent"] == ["A.m1", "B.m0"]
    assert r["inefficiency"] == pytest.approx(r["inefficiency_stock"], rel=1e-9, abs=1e-15)
    assert abs(r["delta_inefficiency"]) < 1e-12


@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_takes_the_parent_slope_window(counters, dtype):
    """slope_windows reach the swap path: a pseudo-sector takes its parent's window, so the identity swap stays exact
    under a narrow window, and the window does change the score."""
    mu = _muons(3000)
    ctx = _ctx(counters)
    reps = {("A", 1): S.Replacement(), ("B", 0): S.Replacement()}
    base = S.evaluate(reps, mu, ctx, F.FomConfig(), dtype)
    cfg = dataclasses.replace(F.FomConfig(), slope_windows=(("A", -0.05, 0.05),))
    r = S.evaluate(reps, mu, ctx, cfg, dtype)
    assert r["inefficiency_stock"] > base["inefficiency_stock"]
    assert r["inefficiency"] == pytest.approx(r["inefficiency_stock"], rel=1e-9, abs=1e-15)


def test_emptied_sector_keeps_each_sector_k(counters, monkeypatch):
    """A sector emptied by the swap has no deadtime term; the remaining terms keep their own k (by name)."""
    seen = {}

    def capture(terms, terms0, *a, **kw):
        seen["terms"], seen["terms0"] = terms, terms0
        return real(terms, terms0, *a, **kw)

    real = S.DT.evaluate
    monkeypatch.setattr(S.DT, "evaluate", capture)
    rep = S.Replacement(n_layers=8, stack="split", coincidence_layers=6)
    S.evaluate({("B", 0): rep, ("B", 1): rep}, _muons(2000), _ctx(counters), F.FomConfig())
    k = {t["name"]: t["k"] for t in seen["terms"]}
    assert "B" not in k and k["B.m0"] == k["B.m1"] == 6
    assert k["A"] == {t["name"]: t["k"] for t in seen["terms0"]}["A"]


def test_emptied_sector(counters):
    mu = _muons(3000)
    ctx = _ctx(counters)
    r = S.evaluate({("B", 0): S.Replacement(counters=32), ("B", 1): S.Replacement(counters=32)}, mu, ctx,
                   F.FomConfig())
    assert np.isfinite(r["deadtime_rate_ratio"]) and np.isfinite(r["ly_margin"])
    assert r["inefficiency_sector"]["B"] == 0.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_rank(counters, dtype):
    mu = _muons(4000)
    ctx = _ctx(counters)
    cfg = F.FomConfig(coincidence_groups=GROUPS)
    nom = S.nominal(mu, ctx, cfg, dtype)
    r = S.rank(mu, ctx, cfg, dtype, nom=nom, top_n=5)
    assert r["n_modules"] == 5
    g = [m["gain"] for m in r["modules"]]
    assert g == sorted(g, reverse=True)
    cur = [c["gain"] for c in r["greedy"]]
    assert cur == sorted(cur) and cur[0] == pytest.approx(g[0])
    assert cur[-1] <= r["inefficiency"] + 1e-15
    # the bound of the top module, by hand
    top = r["modules"][0]
    env = S.envelopes(nom.dg0)
    trk, _ = S.crossing_rows(nom.dg0, *S.envelope_boxes(nom.dg0, [(top["sector"], top["index"])], env, pad=0.0), mu)
    live = ~nom.scored.stopped
    t = np.unique(trk)
    t = t[live[t]]
    assert top["gain"] == pytest.approx(nom.scored.pm[t].sum() / live.sum(), rel=1e-12)
    assert all(0 <= m["n_gap_edge"] <= m["n_cross"] for m in r["modules"])


def test_finder_positions_of_mixed_geometries(counters):
    """A prism module swapped into a rectangular sector: muons that miss its envelope (rectangles only, the prism
    geometry's orient array present) keep their stock P_miss, so rectangles keep the stock most-lit position."""
    dg0 = _dg0(counters)
    rep = S.Replacement(profile="triangle", width=40.0, thickness=19.8, optics="native")
    sw = S.build({("A", 1): rep}, dg0, counters)
    assert sw.dg.orient is not None and not sw.dg.triangle[sw.dg.sector == 0].any()
    mu = _muons(3000)
    ctx = _native_ctx(counters)
    cfg = F.FomConfig()
    stock = S.nominal(mu, ctx, cfg).scored
    mixed = S.score(sw, mu, ctx, cfg)
    env = S.envelopes(dg0)
    trk, _ = S.crossing_rows(dg0, *S.envelope_boxes(dg0, [("A", 1)], env), mu)
    away = ~np.isin(np.arange(len(mu["p"])), trk)
    in_a = np.isin(np.arange(len(mu["p"])), stock.idx[dg0.sector[stock.idx[:, 1]] == 0, 0])
    assert (away & in_a).sum() > 100
    np.testing.assert_allclose(mixed.pm[away], stock.pm[away], rtol=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_subset_rescore_equals_full_with_the_time_window(counters, dtype):
    """The time window's sampled factor is keyed by each muon's own state, so the affected-subset rescore and an
    identity-geometry rescore reproduce the nominal exactly (a batch-ordered stream did not)."""
    mu = _muons(3000)
    ctx = _ctx(counters)
    tw = V.TimeWindowConfig(sigma0=3.0, sigma0_chain=3.0, windows=(("A", 0.5), ("B", 0.5)))
    cfg = F.FomConfig(finder_cuts=False, time_window=tw)
    nom = S.nominal(mu, ctx, cfg, dtype)
    assert nom.scored.pm.mean() > S.nominal(mu, ctx, dataclasses.replace(cfg, time_window=None), dtype).scored.pm.mean()
    sw = {("A", 1): S.Replacement(n_layers=8, stack="split", coincidence_layers=6)}
    a = S.evaluate(sw, mu, ctx, cfg, dtype, nom=nom)
    b = S.evaluate(sw, mu, ctx, cfg, dtype, nom=nom, full=True)
    assert 0 < a["n_affected"] < b["n_affected"]
    for k in ("inefficiency", "delta_inefficiency"):
        assert a[k] == pytest.approx(b[k], rel=1e-12, abs=1e-15), k
    sw0 = S.Swapped(nom.dg0, {}, np.zeros(0, np.int64), np.zeros(0, np.int64))
    sel = np.arange(0, len(mu["p"]), 3)
    part = S.score(sw0, S._sub(mu, sel), ctx, cfg, dtype)
    np.testing.assert_allclose(part.pm, nom.scored.pm[sel], rtol=1e-12, atol=1e-15)
