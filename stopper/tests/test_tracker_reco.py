"""W11 S4: event keys, the per-event clock shift into the off-spill window, the track frame, and the digitise +
reconstruct glue against trkfastsim's tracker-point chain (kitpoint.run) on the tracker tests' fixtures."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stopperfastsim import tracker_reco as TR

TRACKER_TESTS = Path(__file__).resolve().parents[2] / "tracker" / "tests"


def _frame(events, t):
    return pd.DataFrame({"run": 1400, "subrun": 2, "event": events, "t": t})


def test_event_keys_sorted_unique_over_frames():
    a = _frame([5, 3, 3], [0.0, 1.0, 2.0])
    b = pd.DataFrame({"run": [1399, 1400], "subrun": [9, 2], "event": [1, 4]})
    assert TR.event_keys(a, b, None, pd.DataFrame()).tolist() == [[1399, 9, 1], [1400, 2, 3], [1400, 2, 4],
                                                                  [1400, 2, 5]]
    assert TR.event_keys().shape == (0, 3)


def test_shift_to_window_per_event_and_the_window_mask():
    st = _frame([1, 1, 2], [5000.0, 5100.0, 20000.0])
    ref = pd.DataFrame({"run": 1400, "subrun": 2, "event": [2, 1], "t_ref": [19000.0, 4000.0]})
    out = TR.shift_to_window(st, ref, offset_ns=500.0)
    assert out.t.tolist() == [1500.0, 1600.0, 1500.0] and st.t.tolist() == [5000.0, 5100.0, 20000.0]
    with pytest.raises(ValueError, match="t_ref"):
        TR.shift_to_window(st, ref[ref.event == 1])
    dc = SimpleNamespace(onspill=False, eventWindowLength=1550.0)
    assert TR.outside_window(out, dc).tolist() == [False, True, False]
    assert TR.outside_window(_frame([1], [-1.0]), dc).tolist() == [True]
    with pytest.raises(ValueError, match="off spill"):
        TR.outside_window(out, SimpleNamespace(onspill=True, eventWindowLength=1e5))


def test_track_frame_maps_events_and_converts_the_line():
    """Downward-going lines (u_y < 0: the F2 direction (a1, -1, b1)) survive KinematicLine -> F2 -> KinematicLine."""
    from trkfastsim.reco import linefit
    kl = {"d0": np.array([12.0, -40.0]), "phi0": np.array([-0.3, -2.0]), "z0": np.array([-150.0, 300.0]),
          "theta": np.array([1.2, 2.0]), "t0": np.array([700.0, 900.0])}
    x = linefit.from_kinematic_line(*kl.values())
    keys = np.array([[1400, 2, 7], [1400, 2, 9], [1400, 3, 1]])
    tb = {"ev": np.array([2, 0]), "x": np.c_[x, np.full(2, linefit.MOM)], "chi2": np.array([3.0, 8.0]),
          "ndof": np.array([4, 6]), "goodfit": np.array([1, 0], np.int32)}
    f = TR.track_frame(tb, keys)
    assert f[["run", "subrun", "event"]].to_numpy().tolist() == [[1400, 3, 1], [1400, 2, 7]]
    for k in ("d0", "phi0", "z0", "theta"):
        np.testing.assert_allclose(f[k], kl[k], atol=1e-9)
    np.testing.assert_allclose(f.t0_kl, kl["t0"], atol=1e-9)
    np.testing.assert_allclose(f[list(TR.PARAMS)].to_numpy(), x)
    assert f.goodfit.tolist() == [True, False] and f.ndof.tolist() == [4, 6]
    assert len(TR.track_frame(None, keys)) == 0


def test_no_events_reconstruct_nothing():
    tb, d, stats = TR.reconstruct(pd.DataFrame(), np.zeros((0, 3)), SimpleNamespace(onspill=False), None, None,
                                  np.random.default_rng(0))
    assert tb is None and d is None and stats == {}


@pytest.mark.parametrize("nstep", [0, 1])
def test_reconstruct_is_the_tracker_point_chain(tmp_path, monkeypatch, nstep):
    """The same steps through TR.reconstruct and through kitpoint.run (the tracker point chain on the tracker tests'
    toy conditions): the same digis, hits, seeds and good fits."""
    pytest.importorskip("jax")
    monkeypatch.syspath_prepend(str(TRACKER_TESTS))
    from test_digi import _assemble, FIX
    from test_kitpoint import _sgs, inputs
    from mu2efastsim import tables
    from trkfastsim.digi import fastdigi
    from trkfastsim.kit import kitpoint
    from trkfastsim.reco import hitreco
    from trkfastsim.reco.cli import _drift_table
    cond = _assemble(FIX)
    inp = inputs.__wrapped__(tmp_path, cond)
    sgs = _sgs(cond, nstep)
    monkeypatch.setattr(kitpoint, "simulate", lambda g, gdml, seed: (sgs, g[g.pdg.abs() == 13]))
    m = kitpoint.run(**inp, outdir=tmp_path / "point")
    keys = kitpoint.generated_keys(tables.read(str(inp["gen"]), "gen"))
    dc = fastdigi.digicond.Conditions.load(str(inp["digi_cond"]))
    rc = hitreco.load_conditions(str(inp["reco_cond"]))
    drift = kitpoint.validate_drift(_drift_table(str(inp["drift_source"])))
    tb, d, _ = TR.reconstruct(sgs, keys, dc, rc, drift, np.random.default_rng([1, 0, 3]), compact=False)
    assert (len(d["sid"]), tb["meta"]["n_hits"], tb["meta"]["n_seeds"], tb["meta"]["n_good"]) == \
        (m["digis"], m["hits"], m["seeds"], m["fit_successes"])
    assert len(TR.track_frame(tb, keys)) == tb["meta"]["n_written"]
