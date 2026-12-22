"""Per-period CRV conditions tables mapped to the forward's channel ids (crv_conditions, stage K1)."""

import numpy as np
import pytest

from crvfastsim.objective import crv_conditions as cc

TEXT = """
# dbTool print-content style
TABLE CRVSiPM
# channel,pedestal,pulseHeight,pulseArea
0,1.5,20,400
1,2.5,21,410
3,0,22,420
TABLE CRVTime
0,1.0
1,-2.0
2,3.0
TABLE CRVBadChan
3,4
"""


def test_parse_tables():
    t = cc.parse_tables(TEXT)
    assert sorted(t) == ["CRVBadChan", "CRVSiPM", "CRVTime"]
    assert t["CRVSiPM"].shape == (3, 4) and t["CRVTime"].shape == (3, 2) and t["CRVBadChan"].shape == (1, 2)
    np.testing.assert_array_equal(t["CRVSiPM"][:, 3], [400, 410, 420])


def test_build_dense_arrays_and_missing_bits():
    c = cc.build(cc.parse_tables(TEXT), nchan=5)
    np.testing.assert_array_equal(c["channel"], np.arange(5))
    np.testing.assert_array_equal(c["pedestal"], [1.5, 2.5, np.nan, 0, np.nan])
    np.testing.assert_array_equal(c["pulseheight"], [20, 21, np.nan, 22, np.nan])
    np.testing.assert_array_equal(c["pulsearea"], [400, 410, np.nan, 420, np.nan])
    np.testing.assert_array_equal(c["timeoffset"], [1, -2, 3, np.nan, np.nan])
    np.testing.assert_array_equal(c["status"], [0, 0, 0, 4, 0])        # unlisted in CRVBadChan: status 0
    np.testing.assert_array_equal(c["missing"], [0, 0, 1, 2, 3])       # bit 0 no CRVSiPM, bit 1 no CRVTime
    for k in ("roc", "feb", "febch"):
        np.testing.assert_array_equal(c[k], -1)


def test_build_without_tables_marks_everything_missing():
    c = cc.build({}, nchan=3, fill=0.0)
    np.testing.assert_array_equal(c["missing"], 3)
    np.testing.assert_array_equal(c["pedestal"], 0.0)


@pytest.mark.parametrize("text, match", [
    ("TABLE CRVFoo\n0,1\n", "unknown CRV table"),
    ("TABLE CRVTime\n0,1,2\n", "expected 2 columns"),
    ("0,1\n", "before any TABLE"),
    ("TABLE CRVTime\n0,1\nTABLE CRVTime\n1,1\n", "appears twice"),
    ("TABLE\n", "bad TABLE line"),
])
def test_parse_errors(text, match):
    with pytest.raises(ValueError, match=match):
        cc.parse_tables(text)


@pytest.mark.parametrize("text, match", [
    ("TABLE CRVTime\n0,1\n0,2\n", "duplicate channel"),
    ("TABLE CRVTime\n7,1\n", "outside the geometry"),
    ("TABLE CRVTime\n1.5,1\n", "nonnegative integers"),
    ("TABLE CRVBadChan\n1,0.5\n", "bit mask"),
])
def test_build_errors(text, match):
    with pytest.raises(ValueError, match=match):
        cc.build(cc.parse_tables(text), nchan=5)


def test_csv_roundtrip_template_and_compare(tmp_path):
    template = {k: np.zeros(5) for k in ("pedestal", "pulsearea", "pulseheight", "timeoffset")}
    template.update(channel=np.arange(5), status=np.zeros(5, int), roc=np.full(5, 1), feb=np.arange(5) // 2,
                    febch=np.arange(5) % 2)
    cc.write_csv(tmp_path / "template.csv", template)
    a = cc.build(cc.parse_tables(TEXT), nchan=5, template=tmp_path / "template.csv")
    np.testing.assert_array_equal(a["roc"], 1)
    np.testing.assert_array_equal(a["feb"], [0, 0, 1, 1, 2])
    np.testing.assert_array_equal(a["febch"], [0, 1, 0, 1, 0])
    cc.write_csv(tmp_path / "a.csv", a, header="test ids")
    b = cc.load_csv(tmp_path / "a.csv")
    for k in cc.COLUMNS:
        np.testing.assert_array_equal(b[k], a[k])
    b["timeoffset"] = b["timeoffset"] + 1.0
    b["status"][0] = 1
    d = cc.compare(a, b)
    assert d["timeoffset"]["n"] == 3
    assert d["timeoffset"]["median"] == pytest.approx(1.0) and d["timeoffset"]["rms"] == pytest.approx(1.0)
    assert d["pulsearea"]["max_abs"] == 0.0
    assert d["status_changed"] == 1


def test_cli(tmp_path, capsys):
    (tmp_path / "sipm.txt").write_text(TEXT.split("TABLE CRVTime")[0])
    (tmp_path / "rest.txt").write_text("TABLE CRVTime" + TEXT.split("TABLE CRVTime")[1])
    cc.main([str(tmp_path / "sipm.txt"), str(tmp_path / "rest.txt"), "--nchan", "5", "--out",
             str(tmp_path / "out.csv"), "--label", "ids 1/2/3"])
    out = cc.load_csv(tmp_path / "out.csv")
    np.testing.assert_array_equal(out["status"], [0, 0, 0, 4, 0])
    assert "no CRVSiPM 2, no CRVTime 2, status != 0 1" in capsys.readouterr().out
    with pytest.raises(ValueError, match="given twice"):
        cc.main([str(tmp_path / "sipm.txt"), str(tmp_path / "sipm.txt"), "--nchan", "5", "--out",
                 str(tmp_path / "x.csv")])


def test_missing_column_reaches_the_rows(tmp_path):
    from crvfastsim.objective import crv_observations as co
    cc.write_csv(tmp_path / "c.csv", cc.build(cc.parse_tables(TEXT), nchan=5))
    assert open(tmp_path / "c.csv").read().splitlines()[0].endswith("febch,missing")
    np.testing.assert_array_equal(cc.load_csv(tmp_path / "c.csv")["missing"], [0, 0, 1, 2, 3])
    status, uncal = co._load_conditions(tmp_path / "c.csv", 5)
    np.testing.assert_array_equal(status, [0, 0, 0, 4, 0])
    np.testing.assert_array_equal(uncal, [False, False, True, True, True])
    # an older nine-column CSV: no missing bits, a NaN pedestal still disables the channel
    a = np.loadtxt(tmp_path / "c.csv", delimiter=",", ndmin=2)[:, :9]
    np.savetxt(tmp_path / "old.csv", a, delimiter=",", fmt="%.6g")
    np.testing.assert_array_equal(cc.load_csv(tmp_path / "old.csv")["missing"], 0)
    np.testing.assert_array_equal(co._load_conditions(tmp_path / "old.csv", 5)[1], [False, False, True, False, True])
