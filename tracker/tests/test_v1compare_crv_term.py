"""T-V1 on filtered references: the CRV-term event subset (v1compare --crv-term)."""
import numpy as np
import pandas as pd
import pytest

from trkfastsim import tables as T
from trkfastsim.validation import v1compare as V


def _crv_steps(dtype):
    # subrun 1: event 1 passes (0.5 MeV, |p| 100); event 2 only below the edep threshold; event 3 passes twice,
    # earliest passing step at t0 = 7; event 4 deposits enough but below the momentum window (|p| 40);
    # event 5 above the window (|p| 2e6); event 6 sits exactly on the edep threshold (0.1 in the column's dtype).
    # subrun 2: event 1 again, failing, so a key on `event` alone would wrongly keep it.
    ev = [1, 1, 2, 3, 3, 4, 5, 6, 1]
    sr = [1, 1, 1, 1, 1, 1, 1, 1, 2]
    return pd.DataFrame({"run": 1, "subrun": sr, "event": ev,
                         "edep": np.array([0.5, 0.01, 0.09, 3.0, 0.2, 0.5, 0.5, 0.1, 0.01], dtype),
                         "px0": np.zeros(9, dtype),
                         "py0": np.array([-100, -100, -100, -100, -100, -40, -2e6, -100, -100], dtype),
                         "pz0": np.zeros(9, dtype),
                         "t0": np.array([5, 1, 1, 9, 7, 1, 1, 1, 1], dtype)})


def _stub(monkeypatch, frames):
    def read_many(paths, tree, cols=None):
        df = frames[tree]
        return df[cols] if cols else df
    monkeypatch.setattr(T, "read_many", read_many)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_crv_term_events_follow_the_primary_filter(monkeypatch, dtype):
    _stub(monkeypatch, {"steps": _crv_steps(dtype)})
    ev = V.crv_term_events(["synthetic"])
    assert list(ev.columns) == T.KEY + ["t_crv"]
    got = list(zip(ev.subrun, ev.event))
    # float32(0.1) > 0.1 in double, as in the C++ filter; float64 0.1 is not above the threshold
    assert got == ([(1, 1), (1, 3), (1, 6)] if dtype is np.float32 else [(1, 1), (1, 3)])
    assert ev.t_crv.tolist()[:2] == [5.0, 7.0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_crv_term_pass_matches_seedcheck(dtype):
    from trkfastsim.validation import seedcheck as sc
    s = _crv_steps(dtype)
    assert sc.crv_pass_from(s)[T.KEY].equals(s.loc[T.crv_term_pass(s), T.KEY].drop_duplicates())


def test_restrict_keeps_only_subset_events():
    steps = pd.DataFrame({"run": 1, "subrun": [1, 1, 1, 2], "event": [1, 2, 3, 1], "sid": [10, 11, 13, 14]})
    ev = pd.DataFrame({"run": [1, 1], "subrun": [1, 1], "event": [1, 3], "t_crv": [0.0, 0.0]})
    out = V._restrict(steps, ev)
    assert out.sid.tolist() == [10, 13] and list(out.columns) == list(steps.columns)


def _subruns(*srs):
    return pd.DataFrame({"run": 1, "subrun": list(srs), "livetime": 1.0})


def test_crv_subset_restricts_every_frame(monkeypatch):
    _stub(monkeypatch, {"steps": _crv_steps(np.float64), "subruns": _subruns(1, 2)})
    frames = [pd.DataFrame({"run": 1, "subrun": [1, 1, 2], "event": [1, 2, 1], "k": [i, i, i]}) for i in range(4)]
    ev, out = V._crv_subset(["crv"], ["g4"], frames)
    assert len(out) == 4 and all(list(zip(o.subrun, o.event)) == [(1, 1)] for o in out)


def test_crv_subset_refuses_mismatched_files(monkeypatch):
    calls = iter([_subruns(1), _subruns(1, 2)])
    monkeypatch.setattr(T, "read_many", lambda paths, tree, cols=None: next(calls))
    with pytest.raises(SystemExit, match="subruns"):
        V._crv_subset(["crv"], ["g4"], [])


def test_crv_subset_refuses_an_empty_subset(monkeypatch):
    s = _crv_steps(np.float64).assign(edep=0.0)
    _stub(monkeypatch, {"steps": s, "subruns": _subruns(1, 2)})
    with pytest.raises(SystemExit, match="no event"):
        V._crv_subset(["crv"], ["g4"], [])


def test_crv_after_tracker_share():
    ev = pd.DataFrame({"run": 1, "subrun": 1, "event": [1, 3], "t_crv": [5.0, 7.0]})
    r = pd.DataFrame({"run": 1, "subrun": 1, "event": [1, 1, 3], "t": [6.0, 8.0, 2.0]})
    assert V._crv_after_tracker(ev, r) == 0.5
