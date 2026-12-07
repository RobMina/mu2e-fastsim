"""crvfastsim.design: parametric module geometry, tilted crossings, scaled optics, P(miss), deadtime and cost model.
Synthetic counters files and lookup tables only (no Mu2e-internal inputs); the nominal-layout check on a stock
counters file runs where that file can be found."""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crvfastsim import geometry as G                                    # noqa: E402
from crvfastsim.design import deadtime as DT                             # noqa: E402
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import optics as O                                # noqa: E402
from crvfastsim.design import veto as V                                  # noqa: E402
from crvfastsim.reco import coinc as C                                   # noqa: E402
from crvfastsim.response import photons as PH                            # noqa: E402

COUNTERS = """
vector<string> crs.sectorNames = {"A", "B"};
int crs.nLayers = 4;
double crs.scintillatorBarThickness = 19.80;
double crs.scintillatorBarWidth = 51.34;
double crs.layerOffset = 42;
double crs.gapLarge = 0.2;
double crs.gapSmall = 0.0;
double crs.gapBetweenModules = 3.66;
vector<double> crs.gapBetweenLayers = {9.525, 9.525, 9.525};
string crs.absorberMaterialName = "G4_Al";
vector<double> crs.layerDirectionA = {0, 1, 0};
vector<double> crs.gapDirectionA = {0, 0, 1};
vector<double> crs.offsetDirectionA = {0, 0, -1};
double crs.scintillatorBarLengthA = 3000;
int crs.nModulesA = 3;
int crs.nCountersPerModuleA = 16;
vector<double> crs.firstCounterA = {0, 3000, 0};
vector<double> crs.layerDirectionB = {-1, 0, 0};
vector<double> crs.gapDirectionB = {0, 0, 1};
vector<double> crs.offsetDirectionB = {0, 0, -1};
double crs.scintillatorBarLengthB = 2000;
int crs.nModulesB = 2;
int crs.nCountersPerModuleB = 16;
vector<double> crs.firstCounterB = {-2000, 1500, 0};
"""


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


def _table(name="3000_0", reflector=0, length=3000.0):
    ex = np.linspace(0, 9.64, 5)
    ey = np.linspace(-25.42, 25.42, 9)
    ez = np.linspace(-length / 2, length / 2, 31)
    zc = 0.5 * (ez[1:] + ez[:-1]) + length / 2
    prob = np.ones((4, 8, 30)) * 0.0005 * np.exp(-zc / 4000.0)[None, None, :]
    return O.TableModel(name, prob, ex, ey, ez, (9.64, 25.42, length / 2), 4000.0, reflector)


def _ctx(counters):
    sec = {"A": PH.SectorConfig("3000_0", 0, 30482.0), "B": PH.SectorConfig("3000_1", 1, 39794.0)}
    cuts = {n: C.SectorCuts(8, 10, 20, -6, 6, 3, 3, 0, 250, 0) for n in sec}
    ctx = F.Context(counters=counters, sectors=sec, cuts=cuts)
    ctx.tables = {"3000_0": _table(), "3000_1": _table("3000_1", 1)}
    return ctx


def _muons(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    o = np.stack([rng.uniform(-2500, 500, n), np.full(n, 6000.0), rng.uniform(-200, 5000, n)], 1)
    d = np.stack([rng.normal(0, 0.3, n), -np.ones(n), rng.normal(0, 0.3, n)], 1)
    d /= np.linalg.norm(d, axis=1)[:, None]
    return dict(origin=o, direction=d, p=rng.uniform(500, 5000, n))


def _same_as_stock(path):
    geo = G.from_offline_config(path)
    dg = M.build(M.Design(), path)
    got = M.to_crv_geometry(dg)
    assert got.nbars == geo.nbars                                   # same creation order: sector, module, layer
    assert np.array_equal(got.sector, geo.sector) and np.array_equal(got.layer, geo.layer)
    assert np.array_equal(got.module, geo.module)
    np.testing.assert_allclose(got.center, geo.center, atol=1e-6)
    np.testing.assert_allclose(got.halflen, geo.halflen, atol=1e-9)
    assert np.array_equal(got.local_to_world, geo.local_to_world)


def test_nominal_design_reproduces_stock_bars(counters):
    _same_as_stock(counters)


@pytest.mark.parametrize("name", ["Offline/Mu2eG4/geom/crv_counters_extracted_v04.txt", M.RUN2_COUNTERS])
def test_nominal_design_reproduces_stock_offline_file(name, monkeypatch):
    monkeypatch.setenv("CRVFS_NO_FETCH", "1")
    try:
        path = G.find_counters(name)
    except FileNotFoundError:
        pytest.skip(f"{name} not on MU2E_SEARCH_PATH")
    _same_as_stock(path)


def test_layers_absorber_and_segments(counters):
    dg = M.build(M.Design(n_layers=5, absorber=20.0, max_length=1100.0, absorber_material="MildSteel"), counters)
    a = dg.sector == 0
    assert int(dg.layer[a].max()) == 4
    y = np.unique(np.round(dg.center[a & (dg.segment == 0) & (dg.counter == 0), 1], 6))
    np.testing.assert_allclose(np.diff(y), 19.80 + 20.0)
    assert dg.segment[a].max() == 2 and np.allclose(dg.halflen[a, 2], 1000.0 / 2)
    nmod = dg.module[a].max() + 1
    assert (dg.abs_sector == 0).sum() == nmod * 4 and np.allclose(2 * dg.abs_halflen[dg.abs_sector == 0, 0], 20.0)
    assert dg.absorber_material == "MildSteel"


@pytest.mark.parametrize("tilt", [5.0, 20.0, 45.0])
def test_tilt_rotates_modules_without_overlap(counters, tilt):
    dg = M.build(M.Design(tilt_deg=tilt), counters)
    dg0 = M.build(M.Design(), counters)
    for s in range(2):
        A = dg.axes[s]
        np.testing.assert_allclose(A @ A.T, np.eye(3), atol=1e-12)
        assert math.isclose(abs(A[0] @ dg0.axes[s][0]), math.cos(math.radians(tilt)), rel_tol=1e-12)
        b = dg.sector == s
        loc = dg.center[b] @ A.T
        lo, hi = loc - dg.halflen[b], loc + dg.halflen[b]
        mods = dg.module[b]
        for m in range(mods.max()):
            assert not M._overlap(lo[mods == m], hi[mods == m], lo[mods == m + 1], hi[mods == m + 1])
        louver = 822.84 * math.cos(math.radians(tilt)) + 3.66
        assert dg.module_pitch[s] >= louver - 1e-9
        if tilt >= 20.0:
            assert math.isclose(dg.module_pitch[s], louver, rel_tol=1e-12)


def test_crossing_path_lengths(counters):
    o = np.array([[-500.0, 6000.0, 1000.0]])
    d = np.array([[0.0, -1.0, 0.0]])
    dg = M.build(M.Design(), counters)
    idx, pos = V.sector_crossings(dg, o, d)
    a = dg.sector[idx[:, 1]] == 0
    path = np.linalg.norm(pos[a, 3:] - pos[a, :3], axis=1)
    assert sorted(dg.layer[idx[a, 1]].tolist()) == [0, 1, 2, 3] and np.allclose(path, 19.80, rtol=1e-12)
    dg = M.build(M.Design(tilt_deg=30.0), counters)
    rng = np.random.default_rng(2)
    o = np.stack([rng.uniform(-1400, 1400, 300), np.full(300, 6000.0), rng.uniform(300, 2000, 300)], 1)
    idx, pos = V.sector_crossings(dg, o, np.tile(d, (300, 1)))
    assert np.all(np.abs(pos[:, :3]) <= dg.halflen[idx[:, 1]] + 1e-6)
    assert np.all(np.abs(pos[:, 3:]) <= dg.halflen[idx[:, 1]] + 1e-6)
    assert len(np.unique(idx[dg.sector[idx[:, 1]] == 0, 0])) == 300          # louvers: every vertical line meets one


def test_tilt_enters_only_through_the_module_frame(counters):
    """Tilt is module-local: a tilted module seen by rigidly rotated muons gives the untilted module's local crossings
    and PE, because crossings and response use the counter-local entrance state only (no global-layout binning)."""
    d0, d1 = M.build(M.Design(), counters), M.build(M.Design(tilt_deg=20.0), counters)
    s = 0
    m0, m1 = (d0.sector == s) & (d0.module == 0), (d1.sector == s) & (d1.module == 0)
    assert np.array_equal(np.flatnonzero(m0), np.flatnonzero(m1))
    piv = d0.center[m0].mean(0)
    np.testing.assert_allclose(d1.center[m1].mean(0), piv, atol=1e-9)
    R = d0.axes[s].T @ d1.axes[s]                        # row vectors: v -> v @ R (untilted -> tilted module)
    mu = _muons(3000, seed=5)
    i0, p0 = V.sector_crossings(d0, mu["origin"], mu["direction"])
    i1, p1 = V.sector_crossings(d1, piv + (mu["origin"] - piv) @ R, mu["direction"] @ R)
    k0, k1 = m0[i0[:, 1]], m1[i1[:, 1]]
    i0, p0, i1, p1 = i0[k0], p0[k0], i1[k1], p1[k1]
    o0, o1 = np.lexsort((i0[:, 1], i0[:, 0])), np.lexsort((i1[:, 1], i1[:, 0]))
    assert len(o0) > 100 and np.array_equal(i0[o0], i1[o1])
    np.testing.assert_allclose(p1[o1], p0[o0], atol=1e-6)
    tab = _table()
    pe = [O.expected_pe(p[o, :3], p[o, 3:], d.halflen[i[o, 1]], mu["p"][i[o, 0]], tab, 30482.0, 1.4, 1.4, (0, 1))
          for d, i, p, o in ((d0, i0, p0, o0), (d1, i1, p1, o1))]
    np.testing.assert_allclose(pe[1], pe[0], rtol=1e-9, atol=1e-9)


def test_coincidence_rule_and_threshold_knobs(counters):
    mu = _muons()
    ctx = _ctx(counters)
    cal = {"source": "synthetic", "total": 0.05}
    base = F.evaluate(M.Design(), mu, ctx, calibration=cal)
    assert set(base["coincidence"].values()) == {"3 of 4, 8 PE"}
    same = F.evaluate(M.Design(coincidence_layers=3), mu, _ctx(counters), calibration=cal)
    assert same["inefficiency"] == base["inefficiency"] and same["deadtime"] == base["deadtime"]
    strict = F.evaluate(M.Design(coincidence_layers=4), mu, _ctx(counters), calibration=cal)
    assert strict["inefficiency"] > base["inefficiency"] and strict["deadtime"] < base["deadtime"]
    loose = F.evaluate(M.Design(n_layers=5, coincidence_layers=2), mu, _ctx(counters), calibration=cal)
    assert loose["inefficiency"] <= base["inefficiency"] and loose["deadtime"] > base["deadtime"]
    assert set(loose["coincidence"].values()) == {"2 of 5, 8 PE"}
    high = F.evaluate(M.Design(pe_threshold=30.0), mu, _ctx(counters), calibration=cal)
    assert high["inefficiency"] > base["inefficiency"] and high["deadtime"] < base["deadtime"]
    spare = F.evaluate(M.Design(n_layers=5, spare_layers=3), mu, _ctx(counters), calibration=cal)
    assert spare["inefficiency"] == loose["inefficiency"] and spare["deadtime"] == loose["deadtime"]
    with pytest.raises(ValueError):
        M.Design(n_layers=3, spare_layers=3)
    with pytest.raises(ValueError):
        M.Design(coincidence_layers=3, spare_layers=1)
    with pytest.raises(ValueError):
        M.Design(n_layers=3, coincidence_layers=4)
    with pytest.raises(ValueError):
        F.evaluate(M.Design(coincidence_layers=5), mu, _ctx(counters))       # stock 4 layers
    with pytest.raises(ValueError):
        M.Design(pe_threshold=0.0)


def test_absorber_mass_in_tonnes(counters):
    from mu2efastsim import materials
    dg = M.build(M.Design(), counters)
    vol = float(np.prod(2 * dg.abs_halflen, axis=1).sum()) * 1e-9          # m^3
    ct = M.cost_terms(dg, {"A": 0, "B": 1}, materials.get("G4_Al").rho)
    assert ct["absorber_t"] == pytest.approx(vol * materials.get("G4_Al").rho) and 0.1 < ct["absorber_t"] < 10


def test_p_coincidence_matches_enumeration():
    rng = np.random.default_rng(3)
    mu = rng.uniform(0, 15, (50, 5, 2))
    thr = rng.choice([4.0, 8.0, 12.0], 50)
    k = rng.integers(1, 6, 50)
    got = V.p_coincidence(mu, thr, k)
    from scipy.stats import poisson
    for g in range(50):
        p = 1 - poisson.cdf(thr[g] - 1, mu[g]).prod(1)
        tot = sum(np.prod([p[j] if h else 1 - p[j] for j, h in enumerate(hits)])
                  for hits in itertools.product([0, 1], repeat=5) if sum(hits) >= k[g])
        assert math.isclose(got[g], tot, rel_tol=1e-10, abs_tol=1e-14)


def test_expected_pe_scaling():
    tab = _table()
    h = np.array([[9.9, 25.67, 1500.0]])
    a, b = np.array([[-9.9, 3.0, 0.0]]), np.array([[9.9, 3.0, 0.0]])
    p = np.array([1000.0])
    pe = O.expected_pe(a, b, h, p, tab, 30482.0, 1.4, 1.4, (0, 1))
    pe2 = O.expected_pe(a * 0.5, b * 0.5, h, p, tab, 30482.0, 1.4, 1.4, (0, 1))
    np.testing.assert_allclose(pe2, pe / 2, rtol=1e-12)
    pe_f = O.expected_pe(a, b, h, p, tab, 30482.0, 1.8, 1.4, (0, 1))
    np.testing.assert_allclose(pe_f / pe, 39794.0 / 30482.0, rtol=1e-12)
    one = O.expected_pe(a, b, h, p, tab, 30482.0, 1.4, 1.4, (0,))
    assert one[0, 1] == 0 and one[0, 0] == pe[0, 0]
    far = O.expected_pe(a + [0, 0, 1400.0], b + [0, 0, 1400.0], h, p, tab, 30482.0, 1.4, 1.4, (0, 1))
    assert far[0, 0] < pe[0, 0] < far[0, 1]
    with pytest.raises(ValueError):
        O.capture_factor(0.4, 50.0, 1.4, 1.4, tab, O.OpticsConfig())


def test_evaluate_nominal_and_dtypes(counters):
    mu = _muons()
    r64 = F.evaluate(M.Design(), mu, _ctx(counters), dtype=np.float64)
    r32 = F.evaluate(M.Design(), mu, _ctx(counters), dtype=np.float32)
    assert 0 <= r64["inefficiency"] <= 1 and r64["n_crossings"] > 0
    assert math.isclose(r64["cost"], 1.0) and math.isclose(r64["deadtime_rate_ratio"], 1.0, rel_tol=1e-9)
    assert math.isclose(r64["ly_margin"], 0.94 ** 5 / 0.86, rel_tol=1e-9)
    assert abs(r32["inefficiency"] - r64["inefficiency"]) <= 1e-4 + 1e-3 * r64["inefficiency"]
    assert r64["inefficiency"] >= r64["inefficiency_covered"]
    json.dumps(r64, default=float)


def test_evaluate_design_moves_metrics(counters):
    mu = _muons()
    base = F.evaluate(M.Design(), mu, _ctx(counters))
    thick = F.evaluate(M.Design(thickness=30.0), mu, _ctx(counters))
    assert thick["cost_rel"]["scint_m3"] > 1.4 and thick["ly_margin"] > 1.2 * base["ly_margin"]
    five = F.evaluate(M.Design(n_layers=5), mu, _ctx(counters))
    assert five["cost_rel"]["channels"] == pytest.approx(1.25)
    weak = F.evaluate(M.Design(fiber_diameter=0.5), mu, _ctx(counters))
    assert weak["ly_margin"] < base["ly_margin"] and weak["inefficiency_covered"] > base["inefficiency_covered"]


def test_deadtime_calibration_and_absorber(counters):
    ctx = _ctx(counters)
    cal = {"source": "synthetic", "total": 0.10}
    nom = F.evaluate(M.Design(), _muons(200), ctx, calibration=cal)
    assert math.isclose(nom["deadtime"], 0.10, rel_tol=1e-9)
    heavy = F.evaluate(M.Design(absorber=30.0), _muons(200), ctx, calibration=cal)
    assert heavy["deadtime"] < nom["deadtime"]
    cfg = F.FomConfig(deadtime=DT.DeadtimeConfig(kappa=3.0))
    hot = F.evaluate(M.Design(), _muons(200), ctx, cfg, calibration=cal)
    assert hot["deadtime"] > 0.25 and hot["deadtime_rate_ratio"] > 3.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_deadtime_per_k_calibration(counters, dtype):
    """Schema 2: the measured stock deadtime at the design's k is used when the layer count is the stock one; a new
    layer count is extrapolated from the stock k; groups are the Poisson union of their sectors."""
    ctx = _ctx(counters)
    cal = {"source": "synthetic", "rung": "standard",
           "sector": {"A": {"k": {"2": 0.08, "3": 0.06, "4": 0.01}, "f_acc": 0.5},
                      "B": {"k": {"3": 0.04, "4": 0.005}, "f_acc": 0.5}}}
    mu = _muons(200)
    nom = F.evaluate(M.Design(), mu, ctx, calibration=cal, dtype=dtype)
    assert math.isclose(nom["deadtime"], 1 - 0.94 * 0.96, rel_tol=1e-9)
    assert nom["deadtime_sector"] == pytest.approx({"A": 0.06, "B": 0.04}, rel=1e-9)
    assert nom["deadtime_group"] == pytest.approx({"A": 0.06, "B": 0.04}, rel=1e-9)
    assert nom["k_source"] == {"A": "measured", "B": "measured"}
    four = F.evaluate(M.Design(coincidence_layers=4), mu, ctx, calibration=cal, dtype=dtype)
    assert math.isclose(four["deadtime"], 1 - 0.99 * 0.995, rel_tol=1e-9)
    assert math.isclose(four["deadtime_rate_ratio"],
                        math.log(0.99 * 0.995) / math.log(0.94 * 0.96), rel_tol=1e-9)
    five = F.evaluate(M.Design(n_layers=5), mu, ctx, calibration=cal, dtype=dtype)
    assert five["k_source"] == {"A": "extrapolated", "B": "extrapolated"} and 0 < five["deadtime"] < 1
    old = F.evaluate(M.Design(), mu, ctx, calibration={"source": "s", "deadtime": {"A": 0.06, "B": 0.04}},
                     dtype=dtype)
    assert math.isclose(old["deadtime"], nom["deadtime"], rel_tol=1e-12)


def test_cli_geometry_and_evaluate(counters, tmp_path, monkeypatch):
    from crvfastsim.design import __main__ as CLI
    out = tmp_path / "g.json"
    assert CLI.main(["geometry", "--counters", counters, "--design", '{"tilt_deg": 10}', "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["n_bars"] > 0 and rep["design"]["tilt_deg"] == 10
    with pytest.raises(SystemExit):
        CLI.main(["evaluate", "--muons", "x.npz"])            # --dtype is required
    with pytest.raises(KeyError):
        M.Design.from_dict({"layers": 3})


def test_proxy_selection():
    o = np.array([[-3904.0, 5000.0, 8000.0], [5000.0, 5000.0, 8000.0], [-3904.0, 5000.0, 20000.0]])
    d = np.array([[0.0, -1.0, 0.0]] * 3)
    assert F.proxy_hits(o, d).tolist() == [True, False, False]


def test_closure_against_full_chain_where_tables_are(tmp_path):
    import os
    lk = os.environ.get("CRVFS_LOOKUP_DIR", "")
    if not all(os.path.exists(os.path.join(lk, f)) for f in ("LookupTable_6000_0", "photonMap.root")):
        pytest.skip("Mu2e-internal lookup tables not available (CRVFS_LOOKUP_DIR)")
    from crvfastsim.design import closure
    p = tmp_path / "c.txt"
    p.write_text(COUNTERS.replace("BarLengthA = 3000", "BarLengthA = 6000").replace("BarLengthB = 2000",
                                                                                     "BarLengthB = 3200"))
    sec = {"A": PH.SectorConfig("6000_0", 0, 39794.0), "B": PH.SectorConfig("3200_0", 0, 28610.0)}
    cuts = {n: C.SectorCuts(8, 10, 20, -6, 6, 3, 3, 0, 250, 0) for n in sec}
    ctx = F.Context(counters=str(p), sectors=sec, cuts=cuts, lookup_dir=lk)
    out = closure.run(M.Design(), _muons(1500), ctx, photon_map=os.path.join(lk, "photonMap.root"))
    assert out["skipped_sectors"] == [] and 0.5 < out["pe_scale_fit"] < 2.0
    for s in out["sectors"].values():
        assert s["crossings"] > 100 and abs(s["pe_ratio"] - out["pe_scale_fit"]) < 0.2


def test_finder_positions_are_the_stock_world_coordinates(counters):
    dg = M.build(M.Design(), counters)
    geo = G.from_offline_config(counters)
    b = np.arange(dg.nbars)
    x, y = V.finder_positions(dg, b)
    lw = geo.local_to_world                                   # Mu2e axis of (thickness, width, length) per bar
    np.testing.assert_allclose(x, geo.center[b, lw[b, 1]], atol=1e-9)
    np.testing.assert_allclose(y, geo.center[b, lw[b, 0]], atol=1e-9)


def test_group_index():
    assert V.group_index(["A", "B", "C"]) is None
    assert V.group_index(["A", "B", "C"], ()) is None
    assert V.group_index(["A", "B", "C"], {"C": "A"}).tolist() == [0, 1, 0]
    assert V.group_index(["A", "B", "C"], (("B", "x"), ("C", "x"))).tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        V.group_index(["A", "B"], {"Z": "A"})


def test_p_miss_coincidence_groups():
    # one track, 4-layer sectors 0 and 1, 3 of 4 required: layers 0, 1 lit in sector 0 and layers 2, 3 in sector 1
    track, sector, layer = np.zeros(4, int), np.array([0, 0, 1, 1]), np.array([0, 1, 2, 3])
    pe = np.full((4, 2), 50.0)
    nl, thr, k = np.array([4, 4]), np.array([8.0, 8.0]), np.array([3, 3])
    alone, (gt, gs, pc) = V.p_miss(1, track, sector, layer, pe, nl, thr, k)
    assert alone[0] == pytest.approx(1.0) and np.allclose(pc, 0.0)
    same, rows = V.p_miss(1, track, sector, layer, pe, nl, thr, k, group=np.array([0, 1]))
    assert same[0] == alone[0] and np.array_equal(rows[1], gs)          # identity groups = no groups
    grouped, (gt, gs, pc) = V.p_miss(1, track, sector, layer, pe, nl, thr, k, group=np.array([0, 0]))
    assert grouped[0] == pytest.approx(0.0, abs=1e-12)                  # the group sees 4 lit layers
    assert gs.tolist() == [0, 1] and np.allclose(pc, 1.0)               # one row per crossed member, group's P_coinc
    with pytest.raises(ValueError):                                     # group ids are representative sectors
        V.p_miss(1, track, sector, layer, pe, nl, thr, k, group=np.array([1, 0]))


def test_p_miss_group_per_hit_cuts():
    # Offline's finder: each hit keeps its own sector's threshold; k is the lowest required among the hits
    track, sector, layer = np.zeros(4, int), np.array([0, 0, 1, 1]), np.array([0, 1, 2, 3])
    pe = np.full((4, 2), 50.0)
    nl, k = np.array([4, 4]), np.array([3, 3])
    thr = np.array([8.0, 60.0])                                         # sector 1 layers mostly below threshold
    got, (_, _, pc) = V.p_miss(1, track, sector, layer, pe, nl, thr, k, group=np.array([0, 0]))
    mu = np.full((1, 4, 2), 50.0)
    want = V.p_coincidence(mu, np.array([[8.0, 8.0, 60.0, 60.0]]), np.array([3]))
    assert got[0] == pytest.approx(1.0 - want[0], rel=1e-12) and 0.0 < want[0] < 0.5
    # a layer crossed in both sectors takes the lower threshold
    tr2, se2, la2 = np.zeros(5, int), np.array([0, 0, 1, 1, 0]), np.array([0, 1, 2, 3, 2])
    pe2 = np.r_[np.full((4, 2), 50.0), np.zeros((1, 2))]
    got2, _ = V.p_miss(1, tr2, se2, la2, pe2, nl, thr, k, group=np.array([0, 0]))
    want2 = V.p_coincidence(mu, np.array([[8.0, 8.0, 8.0, 60.0]]), np.array([3]))
    assert got2[0] == pytest.approx(1.0 - want2[0], rel=1e-12)
    # mixed k: the lowest k of the crossed members
    got3, _ = V.p_miss(1, track, sector, layer, pe, nl, np.array([8.0, 8.0]), np.array([2, 4]), group=np.array([0, 0]))
    assert got3[0] == pytest.approx(1.0 - V.p_coincidence(mu, np.array([8.0]), np.array([2]))[0], rel=1e-12)


def test_sector_type_groups():
    text = """vector<string> crs.sectorNames = {"R1", "R2", "T1", "R2F"};
int crs.sectorTypeR1 = 1;
int crs.sectorTypeR2 = 1;
int crs.sectorTypeT1 = 3;
double crs.sectorTypeR2F = 1;
"""
    g = F.sector_type_groups(text)
    assert g == (("R1", "type1"), ("R2", "type1"), ("T1", "type3"), ("R2F", "type1"))
    assert V.group_index(["R1", "R2", "T1", "R2F"], g).tolist() == [0, 0, 2, 0]


@pytest.mark.parametrize("design", [M.Design(), M.Design(coincidence_layers=4), M.Design(n_layers=5)])
def test_deadtime_api_matches_fom(counters, design):
    """crvfastsim.deadtime.api (no muons) gives fom.evaluate's deadtime; scan outputs select the rung's block."""
    from crvfastsim.deadtime import api
    ctx = _ctx(counters)
    block = {"source": "synthetic", "rung": "qualB",
             "sector": {"A": {"k": {"3": 0.06, "4": 0.01}}, "B": {"k": {"3": 0.04, "4": 0.005}}}}
    scan_out = {"calibration": {"standard": dict(block, rung="standard"), "qualB": block}}
    a = api.evaluate(design, ctx, scan_out, rung="qualB")
    f = F.evaluate(design, _muons(200), ctx, calibration=block)
    assert a["rung"] == "qualB" and a["deadtime"] == pytest.approx(f["deadtime"], rel=1e-12)
    assert a["deadtime_group"] == pytest.approx(f["deadtime_group"], rel=1e-12) and a["k_source"] == f["k_source"]
    with pytest.raises(ValueError):
        api.load_calibration({"calibration": {"standard": block}}, rung="none")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rebin_steps(counters, dtype):
    """Step re-binning: points inside a counter map to it; a finer design in the same envelope keeps the deposits; a
    step across two counters splits its energy; triangular prisms keep only their half of the box."""
    from crvfastsim.deadtime import rebin as R
    dg = M.build(M.Design(), counters)
    rng = np.random.default_rng(5)
    b = rng.integers(0, dg.nbars, 300)
    u = rng.uniform(-0.9, 0.9, (300, 3)) * dg.halflen[b]
    pts = dg.center[b] + np.einsum("ni,nij->nj", u, dg.axes[dg.sector[b]])
    assert (R.locate(dg, pts, dtype=dtype) == b).all()
    steps = dict(x0=pts[:, 0], y0=pts[:, 1], z0=pts[:, 2], x1=pts[:, 0], y1=pts[:, 1], z1=pts[:, 2],
                 t0=np.zeros(300), t1=np.ones(300), edep=np.ones(300), ev=np.arange(300))
    fine = M.build(M.Design(width=dg.halflen[0, 1], counters_per_module=32), counters)   # half-width counters
    pieces, cov = R.rebin(steps, fine, dtype=dtype)
    assert cov > 0.95 and fine.nbars > 1.8 * dg.nbars and set(pieces["ev"]) <= set(range(300))
    # one step from the centre of counter 0 to the centre of its neighbour in the same layer: energy split in two
    s0 = dg.sector[0]
    nb = np.flatnonzero((dg.sector == s0) & (dg.layer == dg.layer[0]) & (dg.counter == dg.counter[0] + 1))[0]
    c0, c1 = dg.center[0], dg.center[nb]
    one = dict(x0=[c0[0]], y0=[c0[1]], z0=[c0[2]], x1=[c1[0]], y1=[c1[1]], z1=[c1[2]], t0=[0.0], t1=[1.0],
               edep=[2.0])
    p1, _ = R.rebin(one, dg, m=8, dtype=dtype)
    got = {int(k): float(v) for k, v in zip(*np.unique(p1["bar"], return_inverse=False, return_counts=True))}
    assert set(got) == {0, int(nb)} and p1["edep"].sum() == pytest.approx(2.0, rel=1e-6)
    tri = M.build(M.Design(profile="triangle"), counters)
    pt, ct = R.rebin(steps, tri, dtype=dtype)
    assert 0 < ct <= 1 + 1e-6 and tri.triangle[pt["bar"]].all()


def test_deadtime_groups_from_sector_type():
    """Deadtime groups follow crs.sectorType, not the name: a placed segment or filler joins its parent's type."""
    text = """vector<string> crs.sectorNames = {"R1", "R1s90", "T4F", "X1", "Z1"};
int crs.sectorTypeR1 = 1;
int crs.sectorTypeR1s90 = 1;
int crs.sectorTypeT4F = 3;
int crs.sectorTypeX1 = 5;
int crs.sectorTypeZ1 = 9;
"""
    g = DT.type_groups(text)
    assert g == {"R1": "R", "R1s90": "R", "T4F": "T", "X1": "U", "Z1": "type9"}
    assert DT.group_of("X1", g) == "U" and DT.group_of("E2") == "E"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_evaluate_coincidence_groups(counters, dtype):
    mu = _muons(3000, seed=12)
    ctx = _ctx(counters)
    base = F.evaluate(M.Design(), mu, ctx, dtype=dtype)
    own = F.evaluate(M.Design(), mu, ctx, F.FomConfig(coincidence_groups=(("A", "a"), ("B", "b"))), dtype=dtype)
    assert own["inefficiency"] == base["inefficiency"]                  # every sector its own group = no groups
    # without the finder's slope test (which a joint group may fail across sectors) a joint search loses nothing
    alone = F.evaluate(M.Design(), mu, ctx, F.FomConfig(finder_cuts=False), dtype=dtype)
    joint = F.evaluate(M.Design(), mu, ctx, F.FomConfig(finder_cuts=False, coincidence_groups=(("B", "A"),)),
                       dtype=dtype)
    assert joint["inefficiency"] <= alone["inefficiency"] + 1e-12


def test_finder_cuts_slope_window_and_cluster_pe(counters):
    import dataclasses as dc
    mu = _muons(3000, seed=11)
    wide = _ctx(counters)
    for n in wide.cuts:
        wide.cuts[n] = dc.replace(wide.cuts[n], min_slope=-1e9, max_slope=1e9, max_slope_diff=1e9, min_cluster_pes=0)
    off = F.evaluate(M.Design(), mu, wide, F.FomConfig(finder_cuts=False))
    on = F.evaluate(M.Design(), mu, wide)
    assert on["inefficiency"] == pytest.approx(off["inefficiency"], rel=1e-12)
    narrow = _ctx(counters)
    for n in narrow.cuts:
        narrow.cuts[n] = dc.replace(narrow.cuts[n], min_slope=0.0, max_slope=0.01)
    one_sided = F.evaluate(M.Design(), mu, narrow)
    assert one_sided["inefficiency"] > off["inefficiency"] + 0.1          # half the muon directions fail the window
    heavy = _ctx(counters)
    for n in heavy.cuts:
        heavy.cuts[n] = dc.replace(heavy.cuts[n], min_cluster_pes=1e6)
    assert F.evaluate(M.Design(), mu, heavy)["inefficiency_covered"] > 0.99 - off["uncovered_fraction"]


def test_stack_range_stops_slow_muons(counters):
    from mu2efastsim import eloss
    dg = M.build(M.Design(), counters)
    o = np.array([[-500.0, 6000.0, 1000.0]] * 2)
    d = np.array([[0.0, -1.0, 0.0]] * 2)
    idx, pos = V.sector_crossings(dg, o, d)
    a = dg.sector[idx[:, 1]] == 0
    idx, pos = idx[a], pos[a]
    ke = 12.0                                                    # MeV: about 2.5 counters of polystyrene
    p_slow = np.sqrt((ke + eloss.MMU) ** 2 - eloss.MMU ** 2)
    keep, stopped = V.stack_range(dg, o, d, np.array([5000.0, p_slow]), idx, pos)
    fast, slow = keep[idx[:, 0] == 0], keep[idx[:, 0] == 1]
    assert fast.all() and fast.size == 4 and 1 <= slow.sum() < 4 and stopped.tolist() == [False, True]
    mu = _muons()
    mean = F.FomConfig(stack_model="mean")
    on, off = F.evaluate(M.Design(), mu, _ctx(counters), mean), F.evaluate(M.Design(), mu, _ctx(counters),
                                                                           F.FomConfig(stack_range=False))
    assert on["stopped_fraction"] == 0.0 and on["inefficiency"] == pytest.approx(off["inefficiency"], rel=1e-12)
    rng = F.evaluate(M.Design(), mu, _ctx(counters))          # stock range_out: |p| falls through the stack
    assert rng["stopped_fraction"] == 0.0 and rng["inefficiency"] == pytest.approx(off["inefficiency"], rel=0.05)


def test_stockcmp_bookkeeping(counters):
    """A synthetic 'stock' arm that is the model's own expected PE (rounded) and one cluster per crossed sector:
    ratio 1 within rounding, and every crossed event has a stock coincidence."""
    from crvfastsim.design import stockcmp as SC
    ctx = _ctx(counters)
    mu = _muons(500, seed=7)
    dg = M.build(M.Design(), counters, {n: s.yield_per_mev for n, s in ctx.sectors.items()})
    idx, pos = V.sector_crossings(dg, mu["origin"], mu["direction"])
    pe = F.sector_pe(dg, ctx, idx, pos, mu["p"], O.OpticsConfig(), np.float64)
    ev = idx[:, 0]
    bar = np.repeat(idx[:, 1], 2)
    side = np.tile([0, 1], len(idx))
    pv = pe.reshape(-1)
    keep = pv > 0
    pidx = np.zeros(keep.sum(), np.int64)
    pev = np.repeat(ev, 2)[keep]
    for e in np.unique(pev):
        m = pev == e
        pidx[m] = np.arange(m.sum())
    pulses = dict(event=pev, idx=pidx, bar=bar[keep], side=side[keep], pe=pv[keep])
    first = np.unique(pev * 16 + dg.sector[pulses["bar"]], return_index=True)[1]
    clusters = dict(event=pev[first], cluster=np.arange(len(first)), bar=pulses["bar"][first])
    stock = dict(n_events=len(mu["p"]), muons=dict(event=np.arange(len(mu["p"])), **mu), pulses=pulses,
                 clusters=clusters)
    out = SC.compare(stock, M.Design(), ctx)
    for s in out["sectors"].values():
        assert s["pe_ratio"][0] == pytest.approx(1.0, rel=1e-9) and s["coinc_stock"] == 1.0
        assert 0.0 <= s["coinc_model"] <= 1.0 and s["events"] > 5
        for row in s["pe"]:
            assert row["ratio_end0"] == pytest.approx(1.0, rel=1e-9)


def test_window_edge_events(monkeypatch):
    import pandas as pd
    from crvfastsim.design import stockcmp as SC
    parts = pd.DataFrame(dict(run=[1] * 5, subrun=[0] * 5, event=[1, 2, 3, 3, 4], isprim=[1, 1, 1, 0, 1],
                              pdg=[13, -13, 13, 13, 11], st=[50.0, 99_850.0, 99_700.0, 99_990.0, 99_990.0]))
    monkeypatch.setattr(SC.T, "read_many", lambda paths, tree, cols=None: parts)
    keys, info = SC.window_edge_events(["x"], 100_000.0, 200.0)
    # event 2: primary muon after 99,800 ns; event 3's late particle is no primary; event 4's late primary no muon
    assert keys.tolist() == [SC._ekey(1, 0, 2)]
    assert info["late_primaries"] == 1 and info["primaries"] == 3 and info["early_primaries"] == 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cost_weights(counters, dtype):
    mu = _muons(1000, seed=13)
    ctx = _ctx(counters)
    d = M.Design(n_layers=5, absorber=20.0, fiber_diameter=1.8)
    base = F.evaluate(d, mu, ctx, dtype=dtype)
    rel = base["cost_rel"]
    assert set(rel) == set(F.COST_TERMS)
    assert base["cost"] == float(np.mean(list(rel.values())))               # default: the plain mean, unchanged
    price = (("channels", 0.514), ("fiber_m_mm2", 0.188), ("scint_m3", 0.153), ("absorber_t", 0.145))
    pw = F.evaluate(d, mu, ctx, F.FomConfig(cost_weights=price), dtype=dtype)
    assert pw["cost"] == pytest.approx(sum(w * rel[k] for k, w in price) / sum(w for _, w in price), rel=1e-12)
    assert pw["inefficiency"] == base["inefficiency"] and pw["cost_rel"] == rel   # only the cost changes
    equal = F.evaluate(d, mu, ctx, F.FomConfig(cost_weights=tuple((k, 1.0) for k in F.COST_TERMS)), dtype=dtype)
    assert equal["cost"] == pytest.approx(base["cost"], rel=1e-12)
    for bad in ((("channels", 1.0),), price + (("channels", 1.0),), (("channels", -1.0),) + price[1:]):
        with pytest.raises(ValueError):
            F.cost_of(rel, bad)

