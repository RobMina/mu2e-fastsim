"""Stock CRV deadtime ladder on synthetic events (crvfastsim.deadtime.ladder), float32 and float64."""
import numpy as np
import pytest

from crvfastsim.deadtime import ladder as L

NAMES = ["R1", "T3", "E1", "U"]


def _tracks(n, t):
    one = np.ones(n)
    return dict(ev=np.arange(n), pdg=np.full(n, 11), mcpdg=np.full(n, 11), nactive=np.full(n, 30),
                trkqual=0.9 * one, trkpid=0.9 * one, d0=0 * one, maxr=500 * one, tandip=0.8 * one,
                t_ent=np.asarray(t, float), t0err=0.5 * one, pz_ent=60 * one, has_ent=np.ones(n, bool))


def _coinc(ev, sector, time, pe=300.0, nhits=8, dur=20.0, k=3):
    ev = np.asarray(ev)
    n = len(ev)
    time = np.asarray(time, float)
    pe = np.broadcast_to(np.asarray(pe, float), (n,)).copy()
    return dict(ev=ev, sector=np.asarray(sector), k=np.full(n, k), time=time, tstart=time - dur / 2,
                tend=time + dur / 2, pe=pe, nhits=np.full(n, nhits), pe_layer=np.tile(pe[:, None] / 4, (1, 4)),
                pe_side=np.tile(pe[:, None] / 8, (1, 8)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_window_and_sectors(dtype):
    t = np.array([800.0, 900.0, 1000.0, 1100.0])
    rows, tt = L.select(_tracks(4, t), dict(n=4, trig=np.ones(4, bool)))
    assert rows.tolist() == [0, 1, 2, 3]
    # event 0: T3 50 ns before (veto); event 1: U 200 ns before (outside); event 2: E1 and T3 both veto; event 3: after
    c = _coinc([0, 1, 2, 2, 3], [1, 3, 2, 1, 0], [750.0, 700.0, 950.0, 980.0, 1150.0])
    r = L.deadtime(rows, tt, c, L.VetoRule(), NAMES, dtype)
    assert r["n_vetoed"] == 2 and r["total"] == pytest.approx(0.5)
    assert r["sector"] == pytest.approx({"R1": 0.0, "T3": 0.5, "E1": 0.25, "U": 0.0})
    r2 = L.deadtime(rows, tt, c, L.VetoRule(window=(-100.0, 150.0)), NAMES, dtype)
    assert r2["n_vetoed"] == 3 and r2["sector"]["R1"] == pytest.approx(0.25)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rungs_cut_coincidences(dtype):
    t = np.full(4, 1600.0)
    rows, tt = L.select(_tracks(4, t), dict(n=4, trig=np.ones(4, bool)))
    # 0: late start (gated by 1680 with a window reaching after the track); 1: low PE (fails quality B);
    # 2: E1 with 250 PE (passes B, below the E1 threshold 280); 3: U with 100 PE (U threshold 70: survives)
    c = _coinc([0, 1, 2, 3], [1, 1, 2, 3], [1700.0, 1550.0, 1550.0, 1550.0], pe=[300.0, 100.0, 250.0, 100.0], dur=10)
    c["nhits"] = np.array([8, 8, 8, 5])
    ov = dict(window=(-150.0, 150.0))
    res = L.ladder(rows, tt, c, NAMES, dtype=dtype, **ov)
    assert res["standard"]["n_vetoed"] == 4
    assert res["start1680"]["n_vetoed"] == 3
    assert res["qualB"]["n_vetoed"] == 1          # event 1 (PE 100 < 180) and event 3 (PE 100) drop
    c["pe"][3] = 200.0
    res = L.ladder(rows, tt, c, NAMES, dtype=dtype, **ov)
    assert res["qualB"]["n_vetoed"] == 2
    assert res["sector_pe"]["n_vetoed"] == 1      # E1 250 <= 280 removed; U 200 > 70 kept
    assert res["sector_pe"]["sector"]["U"] == pytest.approx(0.25)


def test_quality_event_mode_removes_events():
    t = np.full(3, 1000.0)
    rows, tt = L.select(_tracks(3, t), dict(n=3, trig=np.ones(3, bool)))
    c = _coinc([0, 1], [1, 1], [950.0, 400.0], pe=[300.0, 50.0])
    r = L.deadtime(rows, tt, c, L.VetoRule(quality=L.QUALITY_B, quality_mode="event"), NAMES)
    assert r["n"] == 2 and r["n_removed"] == 1 and r["n_vetoed"] == 1


def test_layer_threshold_kth_highest_per_side():
    t = np.full(2, 1000.0)
    rows, tt = L.select(_tracks(2, t), dict(n=2, trig=np.ones(2, bool)))
    c = _coinc([0, 1], [1, 1], [950.0, 950.0])
    side0 = np.array([[40, 40, 40, 5], [40, 40, 20, 5]], float)
    side1 = np.array([[1, 1, 1, 1], [5, 5, 20, 40]], float)
    c["pe_side"] = np.stack([side0, side1], axis=2).reshape(2, 8)          # index layer * 2 + side
    c["pe_layer"] = side0 + side1
    r = L.deadtime(rows, tt, c, L.VetoRule(layer_pe=35.0), NAMES)       # k = 3: 3rd highest on a side >= 35
    assert r["n_vetoed"] == 1
    r = L.deadtime(rows, tt, c, L.VetoRule(layer_pe=35.0, layer_pe_mode="sum"), NAMES)
    assert r["n_vetoed"] == 2


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_no_selected_event(dtype):
    c = _coinc([0, 1], [1, 3], [750.0, 700.0])
    r = L.deadtime(np.zeros(0, np.int64), np.zeros(0), c, L.VetoRule(), NAMES, dtype)
    assert r["n"] == 0 and r["n_vetoed"] == 0 and np.isnan(r["total"])


def test_unassigned_coincidences_counted():
    rows, tt = L.select(_tracks(2, [800.0, 900.0]), dict(n=2, trig=np.ones(2, bool)))
    c = _coinc([0, 1], [-1, 1], [750.0, 850.0])
    r = L.deadtime(rows, tt, c, L.VetoRule(), NAMES)
    assert r["n_vetoed"] == 2 and r["n_veto_coinc_unassigned"] == 1


def test_select_first_passing_track_time():
    tr = _tracks(4, [1000.0, 600.0, 900.0, 950.0])
    tr["ev"] = np.array([0, 0, 1, 1])               # event 0: the 600 ns track fails t0, event 1: two pass
    rows, t = L.select(tr, dict(n=2, trig=np.ones(2, bool)), L.Selection(single=False))
    assert rows.tolist() == [0, 1] and t.tolist() == [1000.0, 900.0]


def test_selection_cuts():
    tr = _tracks(5, [1000.0, 600.0, 1000.0, 1000.0, 1000.0])
    tr["trkqual"][2] = 0.1
    tr["mcpdg"][3] = 13
    tr["ev"] = np.array([0, 1, 2, 3, 0])            # event 0 has two passing tracks: not single
    rows, _ = L.select(tr, dict(n=4, trig=np.ones(4, bool)))
    assert rows.tolist() == []
    rows, _ = L.select(tr, dict(n=4, trig=np.ones(4, bool)), L.Selection(single=False))
    assert rows.tolist() == [0]


def test_float32_matches_float64_on_random_sample():
    rng = np.random.default_rng(3)
    n = 2000
    t = rng.uniform(650, 1640, n)
    rows, tt = L.select(_tracks(n, t), dict(n=n, trig=np.ones(n, bool)))
    nc = 5000
    c = _coinc(rng.integers(0, n, nc), rng.integers(0, 4, nc), rng.uniform(300, 1750, nc),
               pe=rng.exponential(200, nc), dur=rng.uniform(5, 100, nc).mean())
    r64 = L.ladder(rows, tt, c, NAMES, dtype=np.float64, window=(-150.0, 150.0))
    r32 = L.ladder(rows, tt, c, NAMES, dtype=np.float32, window=(-150.0, 150.0))
    for k in r64:
        assert r32[k]["n_vetoed"] == r64[k]["n_vetoed"]


def test_factorised_sector_rung():
    from crvfastsim.deadtime import scan as S
    t = np.full(4, 1000.0)
    rows, tt = L.select(_tracks(4, t), dict(n=4, trig=np.ones(4, bool)))
    # E1 (index 2): two vetoing coincidences, one below its 280 PE threshold; U (3): one, above 70
    c = _coinc([0, 1, 2, 3], [2, 2, 3, 1], [950.0, 950.0, 950.0, 950.0], pe=[200.0, 400.0, 100.0, 300.0])
    red = S.reduction_fractions(rows, tt, c, NAMES, L.VetoRule(), {"E1": 280.0, "U": 70.0}, "coinc")
    assert red["E1"] == pytest.approx(0.5) and red["U"] == pytest.approx(0.0) and red["R1"] is None
    ev = S.reduction_fractions(rows, tt, c, NAMES, L.VetoRule(), {"E1": 280.0}, "event")
    assert ev["E1"] == pytest.approx(0.5)
    f = S.factorised({"R1": 0.0, "T3": 0.25, "E1": 0.5, "U": 0.25}, red)
    assert f["sector"]["E1"] == pytest.approx(0.25) and f["total"] == pytest.approx(0.75)


def test_sector_assignment_along_long_counters(tmp_path):
    """Positions anywhere along a counter (metres from its centre) go to that counter's sector; no type match: -1."""
    import importlib.util
    from pathlib import Path
    from crvfastsim.deadtime.sectors import SectorMap
    spec = importlib.util.spec_from_file_location("td", Path(__file__).with_name("test_design.py"))
    td = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(td)
    p = tmp_path / "crv_counters_types.txt"
    p.write_text(td.COUNTERS + "int crs.sectorTypeA = 1;\nint crs.sectorTypeB = 1;\n")
    sm = SectorMap(str(p))
    rng = np.random.default_rng(2)
    b = rng.integers(0, len(sm.bar_sector), 400)
    u = rng.uniform(-0.95, 0.95, (400, 3))
    pts = sm.center[b] + u * sm.halflen[b]                       # inside the counter, anywhere along it
    got = sm.assign(pts, np.ones(400, np.int64), frame="mu2e")
    assert (got == sm.bar_sector[b]).all()
    assert (sm.assign(pts[:5], np.full(5, 7), frame="mu2e") == -1).all()
