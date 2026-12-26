"""W11 S1 on several stoppers at once (one CRY sample, the world transport shared) and the box crossings the stop tag
reads. The world transport is stubbed: muons fall straight down from a plane above the stacks."""
import json

import numpy as np
import pandas as pd
import pytest

from hepsimkernels import transport as htr
from mu2efastsim import eloss, materials
from stopperfastsim import __main__ as M
from stopperfastsim import geometry as G
from stopperfastsim import stops as S

import _stopper_toy as T  # noqa: E402

Y_PLANE = 0.5 * T.toy().height + 300.0            # 300 mm above the toy's top face (stacks centred at y = 0)


def _p_for_range(mat, r_mm):
    lo, hi = 10.0, 5000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(htr.csda_range(mat, np.array([mid]))[0]) < r_mm else (lo, mid)
    return 0.5 * (lo + hi)


def _falling(xs, p0, z=T.PLATE_W):
    """One muon per entry of xs, falling straight down from 5 m above the plane, one event per muon."""
    n = len(xs)
    i = np.arange(n)
    return pd.DataFrame({"run": 1400, "subrun": 1, "event": i + 1, "idx": 0, "pdg": np.where(i % 2 == 0, -13, 13),
                         "x": np.asarray(xs, float), "y": Y_PLANE + 5000.0, "z": z, "px": 0.0, "py": -p0, "pz": 0.0,
                         "t": 10.0 + i})


@pytest.fixture
def straight_world(monkeypatch):
    """to_plane stub: every muon reaches the plane straight below its vertex, 40 ns after its start, no draws."""
    def to_plane(sub, geom, rng, world, **kw):
        assert kw.get("history")
        k = len(sub)
        to_plane.last_history = {"t_world": np.full(k, 40.0)}
        o = np.c_[sub.x.to_numpy(), np.full(k, Y_PLANE), sub.z.to_numpy()]
        p = np.sqrt(sub.px ** 2 + sub.py ** 2 + sub.pz ** 2).to_numpy()
        return sub.copy(), o, np.tile([0.0, -1.0, 0.0], (k, 1)), p, np.full(k, 5000.0), np.ones(k, bool)

    monkeypatch.setattr(S.trk_steps, "to_plane", to_plane)
    monkeypatch.setattr(S.trk_steps, "plane_y", lambda geom: Y_PLANE)
    monkeypatch.setattr(S, "straw_box", lambda geom: (np.full(3, -1e9), np.full(3, 1e9)))


def _two_stacks():
    return T.toy(G.Pose(centre=(0.0, 0.0, 0.0))), T.toy(G.Pose(centre=(5000.0, 0.0, 0.0)))


def test_each_stack_gets_what_a_run_on_it_alone_gets(straight_world):
    """With the transport to the plane shared, stack A's stops equal a run on A alone with the same random stream,
    and no muon pre-selected only for the other stack reaches A's tables."""
    a, b = _two_stacks()
    p0 = _p_for_range(materials.get(G.AL6061), 60.0)
    gen = _falling(np.r_[np.zeros(150), np.full(150, 5000.0)], p0)
    alone, c_alone = S.stop_points(gen, a, None, None, np.random.default_rng(5), pad=1000.0)   # 5000 mm apart
    rng = np.random.default_rng(5)
    ps = S.to_plane_states(gen, [a, b], None, None, rng, pad=1000.0)
    sa, ca = S.stops_in(ps, 0, a, rng)
    pd.testing.assert_frame_equal(sa, alone)
    assert ca == c_alone and ca["preselected"] == 150
    sb, cb = S.stops_in(ps, 1, b, rng)
    assert cb["preselected"] == 150 and len(sb) >= 0.95 * 150
    assert np.all(np.abs(sa.x.to_numpy()) < 0.5 * T.LENGTH) and np.all(np.abs(sb.x.to_numpy() - 5000.0) < 0.5 * T.LENGTH)
    assert not set(sa.event) & set(sb.event)


def _segs(track, start, length, p, offset):
    n = len(track)
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    return (np.asarray(track, float), np.asarray(start, float), d, np.asarray(length, float), np.asarray(p, float),
            np.asarray(offset, float))


def test_box_crossings_of_straight_tracks():
    """Two tracks along +w through row 2 of the toy, each in two segments split inside the plate: track 0 crosses
    every layer; track 1 stops in the middle of the plate (its path ends at 200 mm)."""
    sw = S.StopperWorld(T.toy(G.Pose(centre=(0.0, 0.0, 0.0))))
    start0 = [10.0, 0.0, -200.0]
    start1 = [10.0, 0.0, 0.0]
    segs = _segs([0, 0, 1, 1], [start0, start1, start0, start1], [200.0, 200.0, 200.0, 200.0],
                 [300.0, 290.0, 300.0, 290.0], [0.0, 200.0, 0.0, 200.0])
    cr = S.box_crossings(sw, segs, np.array([400.0, 200.0]))
    h = -0.5 * (2 * T.COUNTER_T + 2 * T.GAP_T + T.PLATE_T)          # upstream face of the stack (w)
    up, plate, down = (T.ROWS * j + 2 for j in range(3))             # row 2 of the three material layers
    t0 = cr[cr.track == 0].set_index("box")
    assert list(t0.index) == [up, plate, down]
    np.testing.assert_allclose(t0.path_mm, [T.COUNTER_T, T.PLATE_T, T.COUNTER_T])
    np.testing.assert_allclose(t0.s_in_mm, 200.0 + h + np.array([0.0, T.COUNTER_T + T.GAP_T,
                                                                   T.COUNTER_T + 2 * T.GAP_T + T.PLATE_T]))
    np.testing.assert_allclose(t0.p_mev, [300.0, 300.0, 290.0])
    np.testing.assert_allclose(t0.u_mm, 10.0)
    np.testing.assert_allclose(t0.v_mm, 0.0, atol=1e-9)
    t1 = cr[cr.track == 1].set_index("box")
    assert list(t1.index) == [up, plate]
    np.testing.assert_allclose(t1.path_mm, [T.COUNTER_T, 0.5 * T.PLATE_T])


def test_recorded_tables_close_on_the_stops(straight_world):
    """With record: one entered row per muon reaching the stack, stopped exactly for the stops, and for each stop
    the crossing of its own box ends at the stop: s_in + path = (t - t_entry) x beta c, the path to the stop (a stop
    the range placement put in an air gap is moved back into the box it left, by at most SNAP_MM)."""
    a, _ = _two_stacks()
    p0 = _p_for_range(materials.get(G.AL6061), 60.0)
    gen = _falling(np.zeros(200), p0)
    rng = np.random.default_rng(9)
    ps = S.to_plane_states(gen, [a], None, None, rng)
    stops, counts, ent, cr = S.stops_in(ps, 0, a, rng, record=True)
    assert len(ent) == counts["entered"] == 200 and int(ent.stopped.sum()) == len(stops) > 0.95 * 200
    st = ent[ent.stopped].set_index(["event", "mukey"])
    sk = stops.set_index(["event", "mukey"])
    np.testing.assert_array_equal(st.loc[sk.index, "stop_box"], sk.box)
    own = cr.merge(stops[["event", "mukey", "box", "t", "p_plane"]], on=["event", "mukey", "box"])
    assert len(own) == len(stops)
    beta = own.p_plane / np.hypot(own.p_plane, eloss.MMU)
    t_entry = ent.set_index(["event", "mukey"]).loc[list(zip(own.event, own.mukey)), "t_entry"].to_numpy()
    gap = (own.t - t_entry) * beta * S.C_MM_NS - (own.s_in_mm + own.path_mm)
    assert np.all(gap > -1e-6) and np.all(gap < S.SNAP_MM + 1e-6)
    assert (np.abs(gap) < 1e-6).mean() > 0.9
    assert np.all(cr.t_ns.to_numpy() >= ent.t_entry.min()) and np.all(cr.path_mm > 0)


def test_plan_reads_stacks_and_refuses_duplicate_names(tmp_path):
    (tmp_path / "toy.json").write_text(json.dumps(T.SPEC))
    plan = {"stacks": [{"name": "a", "spec": "toy.json"}, {"name": "b", "spec": "toy.json", "gap_mm": 50.0,
                                                           "tilt_deg": 30.0, "x_mm": 100.0}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    p = M.load_plan(str(tmp_path / "plan.json"))
    assert [e["name"] for e in p] == ["a", "b"]
    assert (p[0]["gap"], p[0]["pose"].tilt_deg, p[0]["x"]) == (T.SPEC["gap_mm"], 90.0, -3904.0)
    assert (p[1]["gap"], p[1]["pose"].tilt_deg, p[1]["x"]) == (50.0, 30.0, 100.0)
    plan["stacks"][1]["name"] = "a"
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(SystemExit):
        M.load_plan(str(tmp_path / "plan.json"))
