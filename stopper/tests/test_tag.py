"""W11 S6 stop tag on recorded box crossings: the rule (hits in a window, the bottom-row veto, bars), the deposits,
and end to end on stops_in's tables with the world transport stubbed."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hepsimkernels import transport as htr
from mu2efastsim import eloss, materials
from stopperfastsim import geometry as G
from stopperfastsim import stops as S
from stopperfastsim import tag as TG

import _stopper_toy as T  # noqa: E402
from test_multi import Y_PLANE, _falling, straight_world  # noqa: F401  (fixture)

RULE = TG.TagRule(roles=("up", "down"), threshold_mev=0.5, min_hits=2, window_ns=20.0, veto="lowest")
UP, DOWN = 0, 2 * T.ROWS          # box index of row 0 of the up and the down counters (rows follow within a layer)


def _toy():
    return S.StopperWorld(T.toy(G.Pose(centre=(0.0, 0.0, 0.0))))


def _tables(rows):
    """entered + crossings from (event, box, t_ns, path_mm, p_mev, v_mm) rows; nobody stops."""
    cr = pd.DataFrame(rows, columns=["event", "box", "t_ns", "path_mm", "p_mev", "v_mm"])
    cr["run"], cr["subrun"], cr["mukey"] = 1400, 1, 1
    cr["s_in_mm"], cr["u_mm"], cr["w_mm"] = 0.0, 0.0, 0.0
    ev = sorted(set(cr.event))
    ent = pd.DataFrame({"run": 1400, "subrun": 1, "event": ev, "mukey": 1, "stop_box": -1})
    return ent, cr


def test_two_counters_in_the_window_tag_and_the_bottom_row_vetoes():
    sw = _toy()
    ent, cr = _tables([
        (1, UP + 4, 100.0, 20.0, 1000.0, 0.0), (1, UP + 3, 101.0, 20.0, 1000.0, 0.0),      # two rows, 1 ns: tagged
        (2, UP + 4, 100.0, 20.0, 1000.0, 0.0), (2, UP + 3, 130.0, 20.0, 1000.0, 0.0),      # 30 ns apart: no
        (3, UP + 2, 100.0, 20.0, 1000.0, 0.0), (3, UP + 1, 101.0, 20.0, 1000.0, 0.0),
        (3, DOWN + 0, 102.0, 20.0, 1000.0, 0.0),                                           # bottom row lit: vetoed
        (4, UP + 4, 100.0, 20.0, 1000.0, 0.0), (4, UP + 3, 101.0, 0.01, 1000.0, 0.0),      # 0.01 mm: below threshold
        (5, T.ROWS + 4, 100.0, 25.0, 1000.0, 0.0), (5, UP + 4, 100.5, 20.0, 1000.0, 0.0),   # plate: not a counter
    ])
    out = TG.tag(sw, RULE, ent, cr).set_index("event")
    assert out.tagged.to_dict() == {1: True, 2: False, 3: False, 4: False, 5: False}
    assert out.vetoed.to_dict() == {1: False, 2: False, 3: True, 4: False, 5: False}
    assert out.n_window.to_dict() == {1: 2, 2: 1, 3: 3, 4: 1, 5: 1}
    assert out.t_tag[1] == 100.0 and np.isnan(out.t_tag[2])
    no_veto = TG.tag(sw, TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=None), ent, cr).set_index("event")
    assert no_veto.tagged[3] and not no_veto.vetoed[3]
    by_role = TG.tag(sw, TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=("down",)), ent, cr)
    assert by_role.set_index("event").vetoed[3]


def test_a_muon_left_unfinished_at_the_step_cap_is_never_tagged():
    """stops_in marks a muon still inside the box at the step cap (its path, and so its lit counters, cut short):
    the tag rule passes on its counters but it is not tagged."""
    sw = _toy()
    ent, cr = _tables([(1, UP + 4, 100.0, 20.0, 1000.0, 0.0), (1, UP + 3, 101.0, 20.0, 1000.0, 0.0),
                       (2, UP + 4, 100.0, 20.0, 1000.0, 0.0), (2, UP + 3, 101.0, 20.0, 1000.0, 0.0)])
    ent["unfinished"] = [False, True]
    out = TG.tag(sw, RULE, ent, cr).set_index("event")
    assert out.tagged.to_dict() == {1: True, 2: False} and out.n_window.to_dict() == {1: 2, 2: 2}
    assert np.isnan(out.t_tag[2])


def test_deposit_is_the_mean_loss_or_all_of_it_where_the_muon_stops():
    sw = _toy()
    ent, cr = _tables([(1, UP + 4, 0.0, 20.0, 1000.0, 0.0), (1, UP + 3, 1.0, 20.0, 80.0, 0.0),
                       (1, UP + 2, 2.0, 20.0, 40.0, 0.0)])
    e = TG.deposits(sw, cr, ent)
    scint = materials.get(G.SCINT)

    def mean_loss(p):
        return float(eloss.dedx_restricted(scint, np.array([p]), TG.TCUT_MEV)[0]) * 20.0

    def T(p):
        return np.hypot(p, eloss.MMU) - eloss.MMU

    assert e[0] == pytest.approx(mean_loss(1000.0))
    assert mean_loss(80.0) < T(80.0) and e[1] == pytest.approx(mean_loss(80.0))    # slow, but it gets through
    assert mean_loss(40.0) > T(40.0) and e[2] == pytest.approx(T(40.0))            # 20 mm would take more than T
    ent.loc[0, "stop_box"] = UP + 4
    assert TG.deposits(sw, cr, ent)[0] == pytest.approx(T(1000.0))


def test_bars_split_a_layer_into_counters():
    """A CRV-like module: one box per bar layer, split into 50 mm bars across the row; two hits in one bar are one
    counter, hits in neighbouring bars two; the lowest bars veto."""
    s = G.crv_module(1000.0, 400.0, pose=G.Pose(centre=(0.0, 0.0, 0.0)))
    sw = S.StopperWorld(s)
    bar1 = int(np.flatnonzero(sw.box_role == "bar1")[0])
    rule = TG.TagRule(roles=("bar1", "bar2", "bar3", "bar4"), threshold_mev=0.5, bar_width_mm=50.0)
    ent, cr = _tables([(1, bar1, 0.0, 20.0, 1000.0, 10.0), (1, bar1, 1.0, 20.0, 1000.0, 20.0),
                       (2, bar1, 0.0, 20.0, 1000.0, 10.0), (2, bar1, 1.0, 20.0, 1000.0, 60.0),
                       (3, bar1, 0.0, 20.0, 1000.0, -160.0), (3, bar1, 1.0, 20.0, 1000.0, -190.0)])
    out = TG.tag(sw, rule, ent, cr).set_index("event")
    assert out.n_window.to_dict() == {1: 1, 2: 2, 3: 1}
    assert out.tagged.to_dict() == {1: False, 2: True, 3: False} and out.vetoed[3]


def test_split_bars_follows_the_chord_through_every_bar():
    """With v_out_mm recorded (as box_crossings writes it): a chord across a bar edge lights both bars, a chord down
    to the lowest bar is vetoed, the path is shared by the extent in v, and a muon stopping in the box leaves what is
    left of its kinetic energy in the last bar."""
    s = G.crv_module(1000.0, 400.0, pose=G.Pose(centre=(0.0, 0.0, 0.0)))
    sw = S.StopperWorld(s)
    bar1 = int(np.flatnonzero(sw.box_role == "bar1")[0])
    lo_v = float(sw.lo_box[bar1, 1])
    rule = TG.TagRule(roles=("bar1", "bar2", "bar3", "bar4"), threshold_mev=0.3, bar_width_mm=50.0)
    ent, cr = _tables([(1, bar1, 0.0, 20.0, 1000.0, lo_v + 240.0),      # 240 -> 260: bars 4 and 5, half each
                       (2, bar1, 0.0, 20.0, 1000.0, lo_v + 225.0),      # 225 -> 230: bar 4 only
                       (3, bar1, 0.0, 20.0, 1000.0, lo_v + 120.0)])     # 120 -> 10: bars 2, 1, 0 (the lowest)
    cr["v_out_mm"] = [lo_v + 260.0, lo_v + 230.0, lo_v + 10.0]
    sp = TG.split_bars(sw, rule, cr)
    assert sp.groupby("event").size().to_dict() == {1: 2, 2: 1, 3: 3}
    np.testing.assert_allclose(sp.path_mm[sp.event == 1], [10.0, 10.0])
    np.testing.assert_allclose(sp.path_mm[sp.event == 3], [20.0 * 20 / 110, 20.0 * 50 / 110, 20.0 * 40 / 110])
    np.testing.assert_allclose(sp.v_mm[sp.event == 3] - lo_v, [125.0, 75.0, 25.0])
    assert sp.ends.tolist() == [False, True, True, False, False, True]
    assert TG.split_bars(sw, TG.TagRule(roles=("bar1",), threshold_mev=0.3), cr) is cr       # no bars: unchanged
    out = TG.tag(sw, rule, ent, cr).set_index("event")
    assert out.n_window.to_dict() == {1: 2, 2: 1, 3: 3}
    assert out.tagged.to_dict() == {1: True, 2: False, 3: False} and out.vetoed[3] and not out.vetoed[1]
    ent.loc[ent.event == 1, "stop_box"] = bar1                          # event 1 stops in bar 5
    e = TG.deposits(sw, sp, ent)
    p = 1000.0
    T_kin = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    assert e[0] < T_kin and e[0] + e[1] == pytest.approx(T_kin)


def test_rule_from_spec():
    r = TG.rule_from_spec({"tag": {"roles": ["up"], "threshold_mev": 1, "veto": ["down"], "bar_width_mm": 51.3}})
    assert r == TG.TagRule(roles=("up",), threshold_mev=1.0, veto=("down",), bar_width_mm=51.3)
    with pytest.raises(ValueError):
        TG.TagRule(roles=(), threshold_mev=1.0)
    with pytest.raises(ValueError):
        TG.TagRule(roles=("up",), threshold_mev=1.0, veto="bottom")


def _p_for_range(mat, r_mm):
    lo, hi = 10.0, 5000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(htr.csda_range(mat, np.array([mid]))[0]) < r_mm else (lo, mid)
    return 0.5 * (lo + hi)


def test_end_to_end_down_the_counter_column(straight_world):  # noqa: F811
    """Muons falling down the up-counter column: those that range out after ~150 mm of plastic light two rows and
    stop (tagged); fast ones cross all five rows and light the bottom one (vetoed)."""
    s = T.toy(G.Pose(centre=(0.0, 0.0, 0.0)))
    w_up = -0.5 * (2 * T.COUNTER_T + 2 * T.GAP_T + T.PLATE_T) + 0.5 * T.COUNTER_T
    slow = _p_for_range(materials.get(G.SCINT), 150.0)
    gen = pd.concat([_falling(np.zeros(100), slow, z=w_up), _falling(np.zeros(100), 3000.0, z=w_up)],
                    ignore_index=True)
    gen["event"] = np.arange(1, len(gen) + 1)
    rng = np.random.default_rng(3)
    ps = S.to_plane_states(gen, [s], None, None, rng)
    stops, counts, ent, cr = S.stops_in(ps, 0, s, rng, record=True)
    out = TG.tag(S.StopperWorld(s), RULE, ent, cr).set_index("event")
    slow_ev, fast_ev = np.arange(1, 101), np.arange(101, 201)
    assert out.loc[fast_ev].vetoed.mean() > 0.9 and not out.loc[fast_ev].tagged.any()
    assert out.loc[slow_ev].stopped.mean() > 0.9
    assert out.loc[slow_ev][out.loc[slow_ev].stopped].tagged.mean() > 0.9
    ts = TG.tag_stops(stops, out.reset_index())
    assert len(ts) == len(stops) and ts.tagged.mean() > 0.9


# --- the delayed module pulse (P3) -----------------------------------------------------------------------------------

def _sec(track=(), energy=(), position=None):
    track = np.asarray(track, np.int64)
    pos = np.zeros((0, 3)) if position is None else np.asarray(position, float)
    return SimpleNamespace(track=track, energy=np.asarray(energy, float), position=pos)


def test_counter_deposits_share_each_box_deposit_among_its_bars_by_the_steps():
    """Hand-made S3a result: track 0 leaves 6 MeV in an up counter box with three steps there (losses 2, 3 in bar 0,
    5 in bar 1, of which a 0.7 MeV delta made in bar 1: continuous 2, 3, 4.3) and 4 MeV in the plate (not a counter);
    track 1 leaves 1.5 MeV in a down counter box where it has no step midpoint (its centre's bar)."""
    stack = T.toy(G.Pose(centre=(0.0, 0.0, 0.0)))
    sw = S.StopperWorld(stack)
    lo, hi, *_ = stack.boxes()
    rule = TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=None, bar_width_mm=50.0)

    def at(box, v_frac):                      # a point inside `box` at fraction v_frac of its height
        p = 0.5 * (lo[box] + hi[box])
        p[1] = lo[box][1] + v_frac * (hi[box][1] - lo[box][1])
        return stack.to_global(p[None])[0]

    up0, plate, down2 = UP + 0, T.ROWS + 0, DOWN + 2
    a = np.array([at(up0, 0.2), at(up0, 0.25), at(up0, 0.8), at(plate, 0.5)])
    tr = np.array([0, 0, 0, 0])
    T0 = np.array([30.0, 28.0, 25.0, 20.0])
    res = SimpleNamespace(segments=(tr, a, a, T0), T=np.array([17.0, 0.0]),
                          edep={up0: np.array([6.0, 0.0]), plate: np.array([4.0, 0.0]), down2: np.array([0.0, 1.5])},
                          deltas=_sec([0, 0], [0.7, 0.4], [at(up0, 0.9), at(plate, 0.5)]),
                          photons=_sec(), annihilation=_sec())
    d = TG.electron_counter_deposits(sw, rule, res, np.array([7, 9])).sort_values(["stop", "edep"])
    assert d.stop.tolist() == [7, 7, 9] and d.role.tolist() == ["up", "up", "down"]
    np.testing.assert_allclose(d.edep, [6.0 * 5.0 / 9.3, 6.0 * 4.3 / 9.3 + 0.7, 1.5])
    assert d.cid.iloc[0] != d.cid.iloc[1]                            # two bars of one counter row
    whole = TG.electron_counter_deposits(sw, TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=None),
                                         res, np.array([7, 9]))
    assert sorted(whole.edep.round(9).tolist()) == [1.5, 6.7]          # one counter per box: S3a's deposit
    empty = SimpleNamespace(segments=(np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)),
                            T=np.zeros(0), edep={}, deltas=_sec(), photons=_sec(), annihilation=_sec())
    assert len(TG.electron_counter_deposits(sw, rule, empty, np.zeros(0))) == 0


def test_counter_deposits_share_by_the_continuous_loss_and_keep_the_counter_ids():
    """A step that makes a 5 MeV photon and a step where the positron annihilates in flight (two photons of 0.511 +
    0.5 MeV): the shares follow the continuous loss of each step (6 - 5 = 1 and 4 - 1 = 3), not the drop in kinetic
    energy. A counter's id does not depend on which bars the call's tracks reached."""
    stack = T.toy(G.Pose(centre=(0.0, 0.0, 0.0)))
    sw = S.StopperWorld(stack)
    lo, hi, *_ = stack.boxes()
    rule = TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=None, bar_width_mm=50.0)

    def at(box, v_frac):
        p = 0.5 * (lo[box] + hi[box])
        p[1] = lo[box][1] + v_frac * (hi[box][1] - lo[box][1])
        return stack.to_global(p[None])[0]

    up1 = UP + 1
    a = np.array([at(up1, 0.2), at(up1, 0.8)])
    me = 0.51099895
    res = SimpleNamespace(segments=(np.array([0, 0]), a, a, np.array([30.0, 24.0])), T=np.array([20.0]),
                          edep={up1: np.array([5.0])}, deltas=_sec(),
                          photons=_sec([0], [5.0], [at(up1, 0.21)]),
                          annihilation=_sec([0, 0], [me + 0.5, me + 0.5], [at(up1, 0.79), at(up1, 0.79)]))
    d = TG.electron_counter_deposits(sw, rule, res, np.array([3])).sort_values("edep")
    np.testing.assert_allclose(d.edep, [5.0 * 0.25, 5.0 * 0.75])
    one = SimpleNamespace(segments=(np.array([0]), a[:1], a[:1], np.array([30.0])), T=np.array([25.0]),
                          edep={up1: np.array([5.0])}, deltas=_sec(), photons=_sec(), annihilation=_sec())
    d1 = TG.electron_counter_deposits(sw, rule, one, np.array([3]))
    assert len(d1) == 1 and d1.cid.iloc[0] == d.cid.iloc[0]            # bar 0 of the box: one id in both calls


def test_counter_deposits_close_on_s3a_per_role_deposits():
    """Real S3a transport (estep) of decay positrons born in the toy's plates: summed over each role's counters (one
    per box, or the boxes' bars) the counter deposits equal leave_stopper's per-role columns."""
    pytest.importorskip("hepsimkernels.estep")
    from hepsimkernels import mustop
    from stopperfastsim import electrons as EL
    rng = np.random.default_rng(21)
    stack = T.toy(G.Pose(centre=(-3904.0, 0.0, 22400.0)))
    sw, ew = S.StopperWorld(stack), EL.ElectronWorld(stack)
    lo, hi, mat, row, lay, role = stack.boxes()
    plates = np.flatnonzero(role == "plate")
    n = 300
    b = plates[rng.integers(0, len(plates), n)]
    _, T_e, d = mustop.mu_plus_decay(rng, n)
    dec = pd.DataFrame({"e_pdg": np.full(n, -11), "e_T": T_e})
    dec[["x", "y", "z"]] = stack.to_global(lo[b] + rng.random((n, 3)) * (hi[b] - lo[b]))
    dec[["ex", "ey", "ez"]] = d
    out, _, res = EL.leave_stopper(dec, ew, rng, segments=True)
    for rule in (TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=None),
                 TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=None, bar_width_mm=30.0)):
        dep = TG.electron_counter_deposits(sw, rule, res, out["stop"].to_numpy(), locate=ew.world.locate)
        per = dep.pivot_table(index="stop", columns="role", values="edep", aggfunc="sum").reindex(range(n)).fillna(0.0)
        for r in ("up", "down"):
            want = out.set_index("stop")[f"edep_{r}"].reindex(range(n)).fillna(0.0).to_numpy()
            got = per[r].to_numpy() if r in per else np.zeros(n)
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9)
            assert (want > 0).sum() > 20                              # the counters are reached
        if rule.bar_width_mm:                                     # bars split the boxes: more counters than boxes
            assert dep.groupby("stop").size().mean() > 1.0
    lit = TG.delayed_pulses(dec.assign(t=0.0, decay_dt=1000.0, tagged=True, t_tag=0.0), dep, rule)
    assert 0.05 < lit.pulse.mean() < 1.0                         # sanity band only, not a validation


def test_delayed_pulse_needs_the_threshold_and_the_tag():
    rule = TG.TagRule(roles=("up",), threshold_mev=1.0, veto=None)
    dec = pd.DataFrame({"t": [100.0, 200.0, 300.0, 400.0], "decay_dt": [2000.0, 500.0, 50.0, 800.0],
                        "tagged": [True, True, False, True], "t_tag": [95.0, 190.0, np.nan, 399.0]})
    dep = pd.DataFrame({"stop": [0, 0, 1, 2], "cid": [1, 2, 1, 1], "role": "up", "edep": [0.4, 1.5, 0.9, 5.0]})
    out = TG.delayed_pulses(dec, dep, rule)
    assert out.pulse.tolist() == [True, False, True, False]
    np.testing.assert_allclose(out.pulse_edep, [1.5, 0.9, 5.0, 0.0])
    assert out.pulse_delay_ns[0] == pytest.approx(100.0 + 2000.0 - 95.0)
    assert out.pulse_delay_ns[1:].isna().all()                   # below threshold, untagged, no electron
