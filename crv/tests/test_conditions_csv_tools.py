"""Stock-job conditions dump -> the fast chain's CSVs, and their comparison (scripts/conditions_csv_tools.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import uproot

from crvfastsim import chain

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("conditions_csv_tools", ROOT / "scripts/conditions_csv_tools.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _dump(path, channels):
    n = len(channels)
    cols = {"run": np.full(n, 1400, np.int32), "channel": np.asarray(channels, np.int32),
            "pedestal": np.full(n, 100.0), "pulsearea": np.full(n, 394.6), "pulseheight": np.full(n, 11.4),
            "timeoffset": np.linspace(-0.053, 0.738, n), "status": (np.arange(n) % 3 == 2).astype(np.int32),
            "roc": np.ones(n, np.int32), "feb": np.asarray(channels, np.int32) % 4, "febch": np.arange(n, dtype=np.int32)}
    with uproot.recreate(path) as f:
        f.mktree("crvdump/calib", {k: v.dtype for k, v in cols.items()})
        f["crvdump/calib"].extend(cols)


def test_calib_from_dump_layout_and_load(tmp_path):
    m = _mod()
    _dump(tmp_path / "d.root", [2, 0, 1, 3])                     # unsorted rows come out by channel
    out = tmp_path / "calib.csv"
    m.main(["from-dump", str(tmp_path / "d.root"), str(out)])
    lines = out.read_text().splitlines()
    assert lines[0] == "# channel,pedestal,pulsearea,pulseheight,timeoffset,status,roc,feb,febch"
    assert lines[1].startswith("0,100.0000,394.6000,11.4000,")
    assert [int(x.split(",")[0]) for x in lines[1:]] == [0, 1, 2, 3]
    cond = chain.Conditions.from_csv(str(out))
    assert cond.pedestal.tolist() == [100.0] * 4 and cond.pulsearea.tolist() == [394.6] * 4
    assert cond.status.tolist() == [0, 1, 0, 0] and cond.feb.tolist() == [0, 1, 2, 3]


def test_calib_from_dump_refuses_duplicate_channels(tmp_path):
    m = _mod()
    _dump(tmp_path / "d.root", [0, 1, 1])
    with pytest.raises(ValueError):
        m.main(["from-dump", str(tmp_path / "d.root"), str(tmp_path / "c.csv")])


def test_photon_csv_keeps_database_text_and_skips_headers(tmp_path):
    m = _mod()
    (tmp_path / "content.txt").write_text("# channel,photonYieldDeviation\n1,-0.056\n0,0.051\nsome log line\n")
    out = tmp_path / "photon.csv"
    m.main(["photon-csv", str(tmp_path / "content.txt"), str(out)])
    assert out.read_text() == "0,0.051\n1,-0.056\n"
    _dump(tmp_path / "d.root", [0, 1])
    m.main(["from-dump", str(tmp_path / "d.root"), str(tmp_path / "c.csv")])
    cond = chain.Conditions.from_csv(str(tmp_path / "c.csv"), str(out))
    assert cond.deviation.tolist() == [0.051, -0.056]


def test_diff_reports_identity_and_column_changes(tmp_path):
    m = _mod()
    _dump(tmp_path / "a.root", [0, 1, 2])
    m.main(["from-dump", str(tmp_path / "a.root"), str(tmp_path / "a.csv")])
    same = m.diff(str(tmp_path / "a.csv"), str(tmp_path / "a.csv"))
    assert same["bytes_identical"] and set(same["channels_differing"].values()) == {0}
    b = np.loadtxt(tmp_path / "a.csv", delimiter=",", comments="#")
    b[1, 4] += 0.5                                               # one time offset moves
    np.savetxt(tmp_path / "b.csv", b, delimiter=",", fmt=m.CALIB_FMT, header=",".join(m.CALIB_COLUMNS))
    r = m.diff(str(tmp_path / "a.csv"), str(tmp_path / "b.csv"))
    assert not r["bytes_identical"] and r["channels_differing"]["timeoffset"] == 1
    assert r["max_abs_diff"]["timeoffset"] == pytest.approx(0.5, abs=1e-4)
    assert r["only_a"] == r["only_b"] == 0


def test_diff_matches_channels_in_unsorted_files(tmp_path):
    m = _mod()
    (tmp_path / "a.csv").write_text("0,0.051\n1,0.020\n2,-0.010\n")
    (tmp_path / "b.csv").write_text("2,-0.010\n0,0.051\n1,0.025\n")           # same channels, another order
    r = m.diff(str(tmp_path / "a.csv"), str(tmp_path / "b.csv"))
    assert r["only_a"] == r["only_b"] == 0 and r["channels_differing"]["deviation"] == 1
    assert r["max_abs_diff"]["deviation"] == pytest.approx(0.005, abs=1e-9)


def test_calib_from_dump_checks_the_run(tmp_path):
    m = _mod()
    _dump(tmp_path / "d.root", [0, 1])                           # run 1400
    m.main(["from-dump", str(tmp_path / "d.root"), str(tmp_path / "c.csv"), "--run", "1400"])
    with pytest.raises(ValueError, match="run"):
        m.main(["from-dump", str(tmp_path / "d.root"), str(tmp_path / "c.csv"), "--run", "1401"])


def test_diff_counts_channels_in_one_file_only(tmp_path):
    m = _mod()
    (tmp_path / "a.csv").write_text("0,0.051\n1,-0.056\n2,0.010\n")
    (tmp_path / "b.csv").write_text("0,0.051\n2,0.010\n3,0.020\n")
    r = m.diff(str(tmp_path / "a.csv"), str(tmp_path / "b.csv"))
    assert (r["only_a"], r["only_b"]) == (1, 1) and r["channels_differing"]["deviation"] == 0


def test_diff_refuses_duplicates_and_unknown_layouts(tmp_path):
    m = _mod()
    (tmp_path / "a.csv").write_text("0,0.051\n1,-0.056\n")
    (tmp_path / "dup.csv").write_text("0,0.051\n1,-0.056\n1,0.500\n")
    (tmp_path / "three.csv").write_text("0,0.051,1\n1,-0.056,2\n")
    with pytest.raises(ValueError, match="duplicate"):
        m.diff(str(tmp_path / "a.csv"), str(tmp_path / "dup.csv"))
    with pytest.raises(ValueError, match="columns"):
        m.diff(str(tmp_path / "three.csv"), str(tmp_path / "three.csv"))
    with pytest.raises(ValueError, match="column count"):
        m.diff(str(tmp_path / "a.csv"), str(tmp_path / "three.csv"))
