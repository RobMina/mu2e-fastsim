"""W11 S7: the golden-event selection (golden.select) on hand-made stops, lines and clusters around the toy stopper,
and the S4 trigger reference (tracker_reco.trigger_ref, trigger_offset)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from _stopper_toy import LENGTH, toy
from stopperfastsim import geometry as G, golden as GD, tracker_reco as TR
from trkfastsim import geometry as TG

C = GD.C_MM_NS
CENTRE = TG.to_mu2e(np.array([0.0, 1000.0, 0.0]))        # the toy stopper 1 m above the detector origin, upright


def _stack():
    s = toy(G.Pose(centre=tuple(CENTRE), tilt_deg=90.0))
    assert np.allclose(s.axes, np.eye(3))                  # premise: local (u, v, w) = Mu2e (x, y, z)
    return s


def _line(x_mu2e, d, t_at_x):
    """F2 parameters of the line through x_mu2e (Mu2e frame) along d = (dx, -1, dz), at time t_at_x there."""
    p = TG.to_detector(np.asarray(x_mu2e, float))
    d = np.asarray(d, float)
    s = p[1]                                                 # p + s d reaches y = 0
    q = p + s * d
    return dict(a0=q[0], b0=q[2], a1=d[0], b1=d[2], t0=t_at_x + s * np.linalg.norm(d) / C)


def _tracks(rows):
    out = pd.DataFrame([dict(run=1, subrun=2, event=e, goodfit=g, **_line(x, d, t)) for e, x, d, t, g in rows])
    return out


def _stops(events, tagged, t_tag, t=None):
    n = len(events)
    return pd.DataFrame({"run": 1, "subrun": 2, "event": events, "mukey": 1, "pdg": 13,
                         "t": np.zeros(n) if t is None else t, "tagged": tagged, "t_tag": t_tag})


def test_box_chord_crossings_misses_and_parallel_lines():
    lo, hi = np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])
    p = np.array([[0.0, 5.0, 0.0], [3.0, 5.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 9.0]])
    u = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    cross, s_in, s_out = GD.box_chord(p, u, lo, hi)
    assert cross.tolist() == [True, False, True, False]
    assert np.allclose([s_in[0], s_out[0]], [4.0, 6.0]) and np.allclose([s_in[2], s_out[2]], [-1.5, 0.5])


def test_line_at_stopper_time_and_the_pad_edge():
    s = _stack()
    pad = GD.PAD_MM
    edge = 0.5 * LENGTH + pad
    tr = _tracks([(1, CENTRE, (0.1, -1.0, 0.2), 5000.0, True),
                  (2, CENTRE + [edge - 1.0, 0.0, 0.0], (0.0, -1.0, 0.0), 0.0, True),
                  (3, CENTRE + [edge + 1.0, 0.0, 0.0], (0.0, -1.0, 0.0), 0.0, True)])
    cross, t = GD.line_at_stopper(tr, s, pad)
    assert cross.tolist() == [True, True, False]
    assert t[0] == pytest.approx(5000.0, abs=1e-6)          # the chord through the centred box is centred on CENTRE
    assert t[2] == pytest.approx(0.0, abs=1e-6)             # a miss: closest approach to the centre, same height


def test_line_at_stopper_for_an_electron_going_up_and_downstream():
    """The real layout: the stopper upstream of the tracker, the electron rising along +z to the tracker centre. The
    F2 direction (a1, -1, b1) then points back at the stopper, against the electron; the time at the stopper is still
    the time at the hits less the flight."""
    up = TG.to_mu2e(np.array([0.0, -100.0, -2000.0]))
    s = toy(G.Pose(centre=tuple(up), tilt_deg=90.0))
    t_hits = 13000.0
    tr = _tracks([(1, TG.to_mu2e(np.zeros(3)), (0.0, -1.0, -20.0), t_hits, True)])
    cross, t = GD.line_at_stopper(tr, s)
    assert cross.tolist() == [True]
    assert t[0] == pytest.approx(t_hits - np.hypot(100.0, 2000.0) / C, abs=1e-6)


def test_g3_and_g4_must_hold_on_the_same_line():
    s = _stack()
    tag = 10000.0
    far = CENTRE + [0.5 * LENGTH + GD.PAD_MM + 10.0, 0.0, 0.0]
    stops = _stops([1], [True], [tag])
    tr = _tracks([(1, far, (0.0, -1.0, 0.0), tag + 3000.0, True),          # delayed, misses the stopper
                  (1, CENTRE, (0.0, -1.0, 0.0), tag + 50.0, True)])         # through the stopper, too early
    out = GD.select(stops, tr, None, s)
    assert out.g3_delayed.tolist() == [True] and out.g4_pointing.tolist() == [False]
    assert out.pointing_track.tolist() == [True]


def test_select_cumulative_cuts_window_and_calo():
    s = _stack()
    tag = 10000.0
    far = CENTRE + [0.5 * LENGTH + GD.PAD_MM + 10.0, 0.0, 0.0]
    stops = _stops([1, 2, 3, 4, 5, 5], [True, True, False, True, True, False],
                   [tag, tag, np.nan, tag, tag + 50.0, np.nan])
    tracks = _tracks([(1, CENTRE, (0.1, -1.0, 0.2), tag + 3000.0, True),     # golden
                      (1, CENTRE, (0.0, -1.0, 0.0), tag + 3000.0, False),    # a bad fit is ignored
                      (2, CENTRE, (0.0, -1.0, 0.0), tag + 100.0, True),      # too early: fails G3
                      (3, CENTRE, (0.0, -1.0, 0.0), tag + 3000.0, True),     # no tag: fails G1
                      (4, far, (0.0, -1.0, 0.0), tag + 3000.0, True),        # misses the padded box: fails G4
                      (5, CENTRE, (0.0, -1.0, 0.0), tag + 3050.0, True)])    # passes G1-G4, calo too soft
    clusters = pd.DataFrame({"run": 1, "subrun": 2, "event": [1, 1, 2, 4, 5],
                             "e_mev": [30.0, 40.0, 30.0, 30.0, 9.0], "t": [tag + 3010.0, tag + 25000.0,
                                                                         tag + 3000.0, tag + 3000.0, tag + 3060.0]})
    out = GD.select(stops, tracks, clusters, s).set_index("event")
    assert out.index.tolist() == [1, 2, 3, 4, 5]
    assert out.t_tag.tolist()[4] == tag + 50.0
    assert out.g1_tag.tolist() == [True, True, False, True, True]
    assert out.g2_track.tolist() == [True, True, False, True, True]
    assert out.g3_delayed.tolist() == [True, False, False, True, True]
    assert out.g4_pointing.tolist() == [True, False, False, False, True]
    assert out.golden.tolist() == [True, False, False, False, False]
    assert out.pointing_track.tolist() == [True, True, True, False, True]
    assert out.calo.tolist() == [True, True, False, True, False]


def test_select_undoes_the_s4_clock_shift_and_without_calo_is_na():
    s = _stack()
    stops = _stops([1], [True], [10000.0])
    ref = TR.trigger_ref(stops, "tag")
    tr = _tracks([(1, CENTRE, (0.0, -1.0, 0.0), 500.0 + 3000.0, True)])     # shifted clock: t - t_ref + 500
    out = GD.select(stops, tr, None, s, t_ref=ref, offset_ns=500.0)
    assert out.g4_pointing.tolist() == [True] and out.golden.isna().all() and out.calo.isna().all()
    assert GD.select(stops, tr, None, s).g3_delayed.tolist() == [False]  # read unshifted, the line is before the tag
    with pytest.raises(ValueError, match="t_ref"):
        GD.select(stops, tr, None, s, t_ref=ref.iloc[:0], offset_ns=500.0)
    assert len(GD.select(stops.iloc[:0], None, None, s)) == 0


def test_trigger_ref_tag_and_stop_modes():
    stops = _stops([1, 1, 2, 3], [True, True, False, True], [900.0, 800.0, np.nan, np.nan], t=[5.0, 3.0, 7.0, 1.0])
    tag = TR.trigger_ref(stops, "tag")
    assert tag.event.tolist() == [1] and tag.t_ref.tolist() == [800.0]       # untagged events are not read out
    stop = TR.trigger_ref(stops, "stop")
    assert stop.event.tolist() == [1, 2, 3] and stop.t_ref.tolist() == [3.0, 7.0, 1.0]
    with pytest.raises(ValueError, match="trigger mode"):
        TR.trigger_ref(stops, "none")
    with pytest.raises(ValueError, match="tag columns"):
        TR.trigger_ref(stops.drop(columns=["t_tag"]), "tag")
    assert len(TR.trigger_ref(stops.iloc[:0], "stop")) == 0


def test_trigger_offset_margins():
    dc = SimpleNamespace(onspill=False, eventWindowLength=100000.0)
    assert TR.trigger_offset(dc) == 0.0                     # 200 ns after the trigger already leaves 200 ns
    assert TR.trigger_offset(dc, lo_ns=50.0) == 150.0
    assert TR.trigger_offset(SimpleNamespace(onspill=False, eventWindowLength=20200.0)) == 0.0
    run1a = SimpleNamespace(onspill=False, eventWindowLength=100000.0, digitizationStart=450.0)
    assert TR.trigger_offset(run1a) == 450.0                # the TDC start of the normal straws is the window's edge
    st = pd.DataFrame({"t": [449.0, 450.0, 100000.0, 100001.0]})
    assert TR.outside_window(st, run1a).tolist() == [True, False, False, True]
    with pytest.raises(ValueError, match="too short"):
        TR.trigger_offset(SimpleNamespace(onspill=False, eventWindowLength=20199.0))
    with pytest.raises(ValueError, match="off spill"):
        TR.trigger_offset(SimpleNamespace(onspill=True, eventWindowLength=1e5))
