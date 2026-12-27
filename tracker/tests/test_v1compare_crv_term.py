"""T-V1 on filtered references: the CRV-term event subset (v1compare --crv-term)."""
import pandas as pd

from trkfastsim import tables as T
from trkfastsim.validation import v1compare as V


def _crv_steps():
    # event 1: one step above the visible-energy threshold; event 2: only below it; event 3: two above
    return pd.DataFrame({"run": 1, "subrun": 1, "event": [1, 1, 2, 2, 3, 3],
                         "edep": [0.5, 0.01, 0.05, 0.09, 0.2, 3.0]})


def test_crv_term_events_follow_the_primary_filter(monkeypatch):
    monkeypatch.setattr(T, "read_many", lambda paths, tree, cols=None: _crv_steps()[cols] if cols else _crv_steps())
    ev = V.crv_term_events(["synthetic"])
    assert list(ev.columns) == T.KEY
    assert ev.event.tolist() == [1, 3]


def test_restrict_keeps_only_subset_events():
    steps = pd.DataFrame({"run": 1, "subrun": 1, "event": [1, 2, 2, 3], "sid": [10, 11, 12, 13]})
    ev = pd.DataFrame({"run": [1, 1], "subrun": [1, 1], "event": [1, 3]})
    out = V._restrict(steps, ev)
    assert out.event.tolist() == [1, 3] and out.sid.tolist() == [10, 13]
