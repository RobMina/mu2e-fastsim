"""Per-design deadtime MC (deadtime.designmc): finder geometry of a design equals the stock finder's on the nominal
layout, deposit PE adds up to the chord model, pulse merging and timing, and an end-to-end coincidence."""
import numpy as np
import pytest

from crvfastsim import geometry as G
from crvfastsim import onspill
from crvfastsim.deadtime import designmc as D
from crvfastsim.design import fom as F
from crvfastsim.design import module as M
from crvfastsim.design import optics as O
from crvfastsim.reco import coinc as C
from crvfastsim.response import photons as PH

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
int crs.sectorTypeA = 3;
int crs.precedingSectorForA = -1;
bool crs.sipmsAtSide0A = true;
bool crs.sipmsAtSide1A = true;
vector<double> crs.layerDirectionB = {0, 1, 0};
vector<double> crs.gapDirectionB = {0, 0, 1};
vector<double> crs.offsetDirectionB = {0, 0, -1};
double crs.scintillatorBarLengthB = 3000;
int crs.nModulesB = 2;
int crs.nCountersPerModuleB = 16;
vector<double> crs.firstCounterB = {0, 3000, 2600};
int crs.sectorTypeB = 3;
int crs.precedingSectorForB = 0;
bool crs.sipmsAtSide0B = true;
bool crs.sipmsAtSide1B = false;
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
    sec = {"A": PH.SectorConfig("3000_0", 0, 30482.0), "B": PH.SectorConfig("3000_1", 1, 30482.0)}
    cuts = {n: C.SectorCuts(8, 10, 20, -6, 6, 3, 3, 0, 250, 0) for n in sec}
    ctx = F.Context(counters=counters, sectors=sec, cuts=cuts)
    ctx.tables = {"3000_0": _table(), "3000_1": _table("3000_1", 1)}
    return ctx


def test_sector_geom_equals_stock_finder_geometry(counters):
    dg = M.build(M.Design(), counters)
    got = D.sector_geom(dg, counters)
    geo = G.from_offline_config(counters)
    ref = C.sector_geom(geo, G.parse_simpleconfig(open(counters).read()))
    assert got.sector_names == ref.sector_names
    for k in ("sector", "layer", "counter_in_type", "length_dir", "sector_type", "sipms_side0", "sipms_side1"):
        assert np.array_equal(np.asarray(getattr(got, k)), np.asarray(getattr(ref, k))), k
    for k in ("x", "y", "pos", "pos_side0", "pos_side1"):
        np.testing.assert_allclose(getattr(got, k), getattr(ref, k), atol=1e-6, err_msg=k)


def test_deposit_pe_adds_up_to_the_chord_model(counters):
    """A chord through one counter cut into 8 deposits (dE/dx x piece length) gives the chord's expected PE."""
    from mu2efastsim import eloss, materials
    ctx = _ctx(counters)
    dg = M.build(M.Design(), counters)
    bar = 5
    s = dg.sector[bar]
    h = dg.halflen[bar]
    a_loc = np.array([-h[0] * 0.999, 3.0, 400.0])
    b_loc = np.array([h[0] * 0.999, -2.0, 420.0])
    p = 1500.0
    ref = F.sector_pe(dg, ctx, np.array([[0, bar]]), np.concatenate([a_loc, b_loc])[None], np.array([p]),
                      O.OpticsConfig(), np.float64)
    f = (np.arange(8) + 0.5) / 8
    loc = a_loc[None] + f[:, None] * (b_loc - a_loc)[None]
    world = dg.center[bar] + loc @ dg.axes[s]
    dedx = float(eloss.dedx_restricted(materials.POLYSTYRENE, np.array([p]), np.inf)[0])
    seg = np.linalg.norm(b_loc - a_loc) / 8
    pieces = dict(bar=np.full(8, bar), x=world[:, 0], y=world[:, 1], z=world[:, 2], edep=np.full(8, dedx * seg))
    pe, delay = D.deposit_pe(pieces, dg, ctx, O.OpticsConfig())
    np.testing.assert_allclose(pe.sum(0), ref[0], rtol=2e-3)
    assert (delay[:, 0] > 0).all() and (delay[:, 1] > 0).all()


def _timing(n, mc=-210.0, reco=-210.3):
    keys = np.stack([np.zeros(n, int), np.zeros(n, int), np.arange(n)], 1)
    return onspill.EventTiming(keys, np.full(n, mc), np.full(n, reco), np.full(n, 68.0))


def test_make_pulses_merging_window_and_timing():
    pieces = dict(event=np.array([0, 0, 0, 0, 1, 0]), bar=np.array([3, 3, 3, 3, 3, 4]),
                  t=np.array([500.0, 505.0, 520.0, 600.0, 500.0, 50.0]))
    pe = np.array([[1e4, 0], [1e4, 0], [1e4, 0], [1e4, 0], [1e4, 0], [1e4, 0]])
    delay = np.zeros((6, 2))
    P = D.make_pulses(pieces, pe, delay, _timing(2), np.random.default_rng(1),
                      D.DesignResponse(merge_ns=20.0, sipms_per_end=1, zs_pe=0.0))
    # event 0 bar 3: {500, 505, 520} one pulse, {600} a second; bar 4 at 50 - 210 folds to 1535 > 1500: gated out
    assert P["ev"].tolist() == [0, 0, 1] and P["bar"].tolist() == [3, 3, 3] and P["sipm"].tolist() == [0, 0, 0]
    np.testing.assert_allclose(P["time"][0], (500 + 505 + 520) / 3 - 210 + 210.3, rtol=1e-12)
    np.testing.assert_allclose(P["time"][1], 600 - 210 + 210.3)
    assert abs(P["pe"][0] / 3e4 - 1) < 0.05 and abs(P["pe"][1] / 1e4 - 1) < 0.05
    assert P["idx"].tolist() == [0, 1, 0]


def test_respond_finds_the_four_layer_crossing(counters):
    """Steps of one vertical particle through the four layers of a sector A counter column -> one coincidence; the
    same steps 3 m away (outside every counter) -> coverage drops, no coincidence."""
    ctx = _ctx(counters)
    dg = M.build(M.Design(), counters)
    col = np.flatnonzero((dg.sector == 0) & (dg.module == 1) & (dg.counter == 20))
    rows = []
    for b in col:
        c = dg.center[b]
        rows.append((c[0], c[1] + 9.0, c[2] + 3.0, c[0], c[1] - 9.0, c[2] + 3.0, 700.0, 700.1, 6.0, 0))
    rows += [(r[0] + 3000, r[1], r[2], r[3] + 3000, r[4], r[5], r[6], r[7], r[8], 1) for r in rows]
    a = np.array(rows)
    steps = {k: a[:, i] for i, k in enumerate(("x0", "y0", "z0", "x1", "y1", "z1", "t0", "t1", "edep"))}
    steps["event"] = a[:, 9].astype(np.int64)
    tab, cov = D.respond(steps, _timing(2), dg, ctx, O.OpticsConfig(), np.random.default_rng(3), use_jax=False)
    assert cov == pytest.approx(0.5)
    assert tab["ev"].tolist() == [0]
    assert tab["nlayers"][0] == 4 and tab["stype"][0] == 3
    assert 600.0 < tab["time"][0] < 800.0


def test_respond_float32_matches_float64(counters):
    """The run precision reaches the design MC: float32 deposit PE are float32 and give the float64 coincidences."""
    ctx = _ctx(counters)
    dg = M.build(M.Design(), counters)
    col = np.flatnonzero((dg.sector == 0) & (dg.module == 1) & (dg.counter == 20))
    a = np.array([(dg.center[b][0], dg.center[b][1] + 9.0, dg.center[b][2] + 3.0, dg.center[b][0],
                   dg.center[b][1] - 9.0, dg.center[b][2] + 3.0, 700.0, 700.1, 6.0, 0) for b in col])
    steps = {k: a[:, i] for i, k in enumerate(("x0", "y0", "z0", "x1", "y1", "z1", "t0", "t1", "edep"))}
    steps["event"] = a[:, 9].astype(np.int64)
    pieces = dict(bar=col, x=a[:, 0], y=a[:, 1] - 9.0, z=a[:, 2], edep=a[:, 8])
    p64, _ = D.deposit_pe(pieces, dg, ctx, O.OpticsConfig(), dtype=np.float64)
    p32, _ = D.deposit_pe(pieces, dg, ctx, O.OpticsConfig(), dtype=np.float32)
    assert p32.dtype == np.float32
    np.testing.assert_allclose(p32, p64, rtol=1e-5)
    out = [D.respond(steps, _timing(1), dg, ctx, O.OpticsConfig(), np.random.default_rng(3), use_jax=False, dtype=dt)
           for dt in (np.float64, np.dtype("float32"))]     # a dtype instance, as fastmc may pass
    assert out[0][0]["ev"].tolist() == out[1][0]["ev"].tolist() == [0]
    assert out[0][0]["nlayers"][0] == out[1][0]["nlayers"][0] == 4


@pytest.mark.parametrize("profile", ["rect", "triangle"])
def test_locate_points_near_counter_ends(counters, profile):
    """Points anywhere along metres-long counters, ends included, map to their counter (candidates from length
    samples, not counter centres)."""
    from crvfastsim.deadtime import rebin as R
    dg = M.build(M.Design(profile=profile), counters)
    rng = np.random.default_rng(9)
    b = np.repeat(np.arange(dg.nbars), 3)
    u = np.stack([rng.uniform(-0.2, 0.2, len(b)), rng.uniform(-0.2, 0.2, len(b)),
                  rng.choice([-0.995, -0.5, 0.5, 0.995], len(b))], 1)
    if profile == "triangle":       # stay inside the prism: near the centroid line across, any position along
        u[:, :2] *= 0.3
    pts = dg.center[b] + np.einsum("ni,nij->nj", u * dg.halflen[b], dg.axes[dg.sector[b]])
    assert (R.locate(dg, pts) == b).all()


def test_sipm_split_and_zero_suppression():
    """Each end's PE is shared by its two SiPMs (sipm = side + 2 x fiber); SiPM pulses below zs_pe are dropped."""
    n = 4000
    pieces = dict(event=np.zeros(n, np.int64), bar=np.arange(n), t=np.full(n, 600.0))
    pe = np.stack([np.full(n, 12.0), np.full(n, 3.0)], 1)
    P = D.make_pulses(pieces, pe, np.zeros((n, 2)), _timing(1), np.random.default_rng(4), D.DesignResponse())
    s0 = np.isin(P["sipm"], (0, 2))
    assert set(P["sipm"].tolist()) <= {0, 1, 2, 3} and (P["pe"] >= 5.5).all()
    # side 0: 12 PE shared by two SiPMs; a SiPM keeps its pulse when its share reaches 6 (P(Poisson(6) >= 6) = 0.55)
    assert s0.sum() / (2 * n) == pytest.approx(0.554, abs=0.02)
    # side 1: 3 PE in all, so a SiPM share of 6 or more is rare (P(Poisson(1.5) >= 6) = 0.0045)
    assert (~s0).sum() / (2 * n) < 0.01
    allp = D.make_pulses(pieces, pe, np.zeros((n, 2)), _timing(1), np.random.default_rng(4),
                         D.DesignResponse(zs_pe=0.0))
    m0 = np.isin(allp["sipm"], (0, 2))
    # without suppression every non-empty share is a pulse: mean PE of Poisson(6) given >= 1
    assert allp["pe"][m0].mean() == pytest.approx(6.0 / (1 - np.exp(-6.0)), rel=0.03)


def test_rebin_split_only_long_steps(counters):
    """With split_mm only steps longer than it are cut into m pieces; energy and step identity are kept."""
    from crvfastsim.deadtime import rebin as R
    dg = M.build(M.Design(), counters)
    c = dg.center[7]
    ax = dg.axes[dg.sector[7]]
    a = np.array([c, c, c])
    b = a + np.array([[0.0, 0.0, 400.0], [0.0, 2.0, 0.0], [0.1, 0.0, 0.0]]) @ ax     # local (thickness, width, length)
    steps = dict(x0=a[:, 0], y0=a[:, 1], z0=a[:, 2], x1=b[:, 0], y1=b[:, 1], z1=b[:, 2], t0=np.zeros(3),
                 t1=np.ones(3), edep=np.array([1.0, 2.0, 3.0]), event=np.array([0, 1, 2]))
    exact, cov0 = R.rebin(steps, dg, m=4)
    fast, cov1 = R.rebin(steps, dg, m=4, split_mm=5.0)
    lens = np.linalg.norm(b - a, axis=1)
    assert len(exact["bar"]) == 12 and len(fast["bar"]) == int(np.where(lens > 5.0, 4, 1).sum())
    assert cov0 == pytest.approx(cov1) and fast["edep"].sum() == pytest.approx(exact["edep"].sum())
    np.testing.assert_allclose(np.bincount(fast["event"], fast["edep"]), np.bincount(exact["event"], exact["edep"]))


def test_consolidate_conserves_energy_and_weights_positions(counters):
    dg = M.build(M.Design(), counters)
    c = dg.center[9]
    ax = dg.axes[dg.sector[9]]
    loc = np.array([[0, 0.2, 100.0], [0, 1.5, 103.0], [0, 0.2, 100.0], [0, 0.2, 135.0], [0, 0.2, 100.0]])
    w = c + loc @ ax
    pieces = dict(event=np.array([0, 0, 0, 0, 1]), bar=np.full(5, 9), x=w[:, 0], y=w[:, 1], z=w[:, 2],
                  t=np.array([500.0, 500.5, 530.0, 500.2, 500.0]), edep=np.array([1.0, 3.0, 2.0, 1.0, 1.0]))
    out = D.consolidate(pieces, dg, 10.0, 2.0)
    # joined: the first two (same event, 2 x 2 x 10 mm cell, 2 ns bin); apart: a later time, 35 mm along, another event
    assert len(out["bar"]) == 4 and out["edep"].sum() == pytest.approx(8.0)
    j = np.flatnonzero(out["edep"] == 4.0)[0]
    np.testing.assert_allclose(D.piece_local({k: out[k][j:j + 1] for k in ("bar", "x", "y", "z")}, dg)[0],
                               (loc[0] * 1 + loc[1] * 3) / 4, atol=1e-9)
    assert out["t"][j] == pytest.approx((500.0 + 3 * 500.5) / 4)
    assert D.consolidate(pieces, dg, 0.0, 2.0) is pieces
    moved = dict(pieces, y=pieces["y"].copy())
    w2 = c + np.array([0, 2.5, 103.0]) @ ax                     # 2.3 mm across from the first: another cell
    moved["x"], moved["y"], moved["z"] = moved["x"].copy(), moved["y"], moved["z"].copy()
    moved["x"][1], moved["y"][1], moved["z"][1] = w2
    assert len(D.consolidate(moved, dg, 10.0, 2.0)["bar"]) == 5


def test_consolidate_folds_times_a_period_apart(counters):
    dg = M.build(M.Design(), counters)
    c = dg.center[9]
    w = np.tile(c, (2, 1))
    pieces = dict(event=np.zeros(2, np.int64), bar=np.full(2, 9), x=w[:, 0], y=w[:, 1], z=w[:, 2],
                  t=np.array([100.0, 100.0 + 1695.0]), edep=np.ones(2))
    out = D.consolidate(pieces, dg, 10.0, 2.0, period=1695.0)
    assert len(out["bar"]) == 1 and out["t"][0] == pytest.approx(100.0)


def test_respond_more_than_four_layers_needs_the_numpy_finder(counters):
    """reco.coinc takes a design sector's own layer count; the JAX finder is 4-layer only and refuses the design."""
    ctx = _ctx(counters)
    dg = M.build(M.Design(n_layers=5, thickness=15.0), counters)
    steps = {k: np.zeros(0) for k in ("x0", "y0", "z0", "x1", "y1", "z1", "t0", "t1", "edep")}
    steps["event"] = np.zeros(0, np.int64)
    with pytest.raises(ValueError, match="layer"):
        D.respond(steps, _timing(1), dg, ctx, O.OpticsConfig(), np.random.default_rng(0), use_jax=True)
    D.respond(steps, _timing(1), dg, ctx, O.OpticsConfig(), np.random.default_rng(0), use_jax=False)


def test_rebin_missing_end_time_uses_the_start_time(counters):
    from crvfastsim.deadtime import rebin as R
    dg = M.build(M.Design(), counters)
    c = dg.center[3]
    steps = dict(x0=c[:1], y0=c[1:2], z0=c[2:3], x1=c[:1], y1=c[1:2], z1=c[2:3] + 0.1, t0=np.array([700.0]),
                 t1=np.array([np.nan]), edep=np.array([1.0]), event=np.array([0]))
    p, _ = R.rebin(steps, dg, m=4)
    np.testing.assert_allclose(p["t"], 700.0)


def test_table_bin_cache_matches_fresh_lookups():
    tab = _table()
    rng = np.random.default_rng(2)
    x, y, d = rng.uniform(0, 9, 50), rng.uniform(-25, 25, 50), rng.uniform(0, 3000, 50)
    first = tab.prob_at(x, y, d)
    assert tab._bin(x, y, d) is tab._bin(x, y, d)                       # same arrays: the cached bins
    np.testing.assert_array_equal(tab.prob_at(x, y, d), first)
    d2 = d[::-1].copy()                                                 # other arrays: binned afresh
    np.testing.assert_array_equal(tab.prob_at(x, y, d2), _table().prob_at(x, y, d2))


def test_design_setups_share_one_context(counters, tmp_path, monkeypatch):
    """fastmc --designs: every design gets its own geometry on one shared Context (tables load once)."""
    import json
    from types import SimpleNamespace
    from crvfastsim import runconfig
    from crvfastsim.deadtime import fastmc as FM
    ctx = _ctx(counters)
    monkeypatch.setitem(runconfig.REGISTRY, "test_rc", SimpleNamespace(counters=counters, sectors=ctx.sectors,
                                                                       cuts=ctx.cuts, photon_yield_scale=1.0))
    p = tmp_path / "designs.json"
    p.write_text(json.dumps({"nominal": "nominal", "k4": {"coincidence_layers": 4}}))
    a = SimpleNamespace(rc="test_rc", design=None, design_only=True, designs=p, native_lookup_dir=None,
                        table_mode="scaled", design_response='{"zs_pe": 6.0}')
    st = FM._design_setups(a)
    assert [n for n, _ in st] == ["nominal", "k4"]
    assert st[0][1][1] is st[1][1][1]
    assert st[0][1][0].design.coincidence_layers is None and st[1][1][0].design.coincidence_layers == 4
    assert st[1][1][3].zs_pe == 6.0
    a.designs = None
    assert [n for n, _ in FM._design_setups(a)] == ["design"]


def test_sector_calibration_scales_and_offsets():
    """Per-sector PE scale and time offset (DesignResponse.sector_pe_scale / sector_t_offset): applied per
    piece by its bar's sector, 1 / 0 elsewhere; unknown sector names are refused; sector_calibration moves a scale by
    (full / design)^(1 / gamma) within clip and keeps sectors without coincidences."""
    from types import SimpleNamespace
    dg = SimpleNamespace(sector_names=["A", "B"], sector=np.array([0, 0, 1, 1]))
    pieces = dict(bar=np.array([0, 1, 2, 3, 2]))
    pe = np.ones((5, 2), np.float32)
    delay = np.zeros((5, 2))
    cfg = D.DesignResponse(sector_pe_scale=(("B", 2.0),), sector_t_offset=(("A", -3.0),))
    pe2, d2 = D._sector_calibrate(pe, delay, pieces, dg, cfg)
    np.testing.assert_array_equal(pe2[:, 0], [1, 1, 2, 2, 2])
    np.testing.assert_array_equal(d2[:, 1], [-3, -3, 0, 0, 0])
    assert pe2.dtype == np.float32
    with pytest.raises(ValueError, match="not in the design"):
        D._sector_calibrate(pe, delay, pieces, dg, D.DesignResponse(sector_pe_scale=(("C", 1.0),)))
    new = dict(D.sector_calibration({"A": 2.0, "B": 1.0, "C": 0.0}, {"A": 0.5, "B": 1.0, "C": 0.3},
                                    current=(("B", 1.2),), gamma=2.0, clip=(0.5, 1.5)))
    assert new == {"A": 1.5, "B": 1.2, "C": 1.0}                     # A: (4)^(1/2) = 2, clipped to 1.5
    from crvfastsim.deadtime import fastmc as FMC
    r = FMC._design_response('{"pe_scale": 1.1, "sector_pe_scale": [["B", 2]], "sector_t_offset": [["A", -3]]}')
    assert r.sector_pe_scale == (("B", 2.0),) and r.sector_t_offset == (("A", -3.0),) and r.pe_scale == 1.1


def test_pulse_summary_accumulates():
    from crvfastsim.deadtime import fastmc as FMC
    acc = FMC.pulse_summary({}, dict(pe=np.array([10.0, 20.0]), time=np.array([300.0, 500.0])))
    FMC.pulse_summary(acc, dict(pe=np.array([30.0]), time=np.array([700.0])))
    assert acc["pulses"] == 3 and acc["pulse_pe_sum"] == 60.0 and acc["pulse_pe_sq"] == 1400.0
    assert acc["pulse_time_sum"] == 1500.0 and acc["pulse_time_sq"] == 830000.0
