"""FomConfig.slope_windows: the finder's per-sector slope window replaced (stock windows by default), its kit param
slope_windows and the filler inheritance in fom.finder_config. Synthetic counters only."""
import dataclasses
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import kit_task as KT                             # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


def test_kit_param_parses_and_refuses():
    assert KT.slope_windows("") == () and KT.slope_windows(None) == ()
    assert KT.slope_windows("T3=-6:6, R1=-5.5:5.") == (("T3", -6.0, 6.0), ("R1", -5.5, 5.0))
    for bad in ("T3=6:-6", "T3=-6", "T3:-6:6", "t3=-6:6", "T3=-6:6,T3=-5:5", "T3=a:6", "T3=-6:6:7"):
        with pytest.raises(ValueError):
            KT.slope_windows(bad)
    assert "slope_windows" in KT.FIXED and KT.DEFAULTS["slope_windows"] == ""
    assert "--slope-windows @p_slope_windows@" in KT.BODY
    from mu2efastsim.endpoints import parameters as PR
    p = PR.validate("crv_design", {"task": "crv_design", "slope_windows": "T3=-6:6"}, KT.PARAMS, KT.DEFAULTS)
    assert p["slope_windows"] == "T3=-6:6"
    assert PR.validate("crv_design", {"task": "crv_design"}, KT.PARAMS, KT.DEFAULTS)["slope_windows"] == ""


def _cuts(lo, hi):
    return types.SimpleNamespace(min_slope=lo, max_slope=hi, max_slope_diff=3.0, min_cluster_pes=0.0)


def test_finder_config_replaces_the_sector_and_its_fillers():
    dg = types.SimpleNamespace(sector_names=["T3", "T3F", "T4"])
    cuts = {"T3": _cuts(-4, 3), "T3F": _cuts(-4, 3), "T4": _cuts(-6, 6)}
    base = F.finder_config(dg, cuts, np.zeros(0, int))
    assert base["min_slope"].tolist() == [-4, -4, -6] and base["max_slope"].tolist() == [3, 3, 6]
    wide = F.finder_config(dg, cuts, np.zeros(0, int), slope_windows=(("T3", -6.0, 6.0),),
                           parent={"T3": "T3", "T3F": "T3", "T4": "T4"})
    assert wide["min_slope"].tolist() == [-6, -6, -6] and wide["max_slope"].tolist() == [6, 6, 6]
    alone = F.finder_config(dg, cuts, np.zeros(0, int), slope_windows=(("T3", -6.0, 6.0),))
    assert alone["min_slope"].tolist() == [-6, -4, -6]          # no parent map: the filler is its own sector
    with pytest.raises(ValueError):
        F.finder_config(dg, cuts, np.zeros(0, int), slope_windows=(("R1", -6.0, 6.0),))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_evaluate_stock_window_unchanged_and_narrow_window_loses(counters, dtype):
    mu, ctx = _muons(3000), _ctx(counters)
    cfg = F.FomConfig()
    base = F.evaluate(M.Design(), mu, ctx, cfg, dtype=dtype)
    stock = (("A", -6.0, 6.0), ("B", -6.0, 6.0))                  # = _ctx's cuts
    same = F.evaluate(M.Design(), mu, ctx, dataclasses.replace(cfg, slope_windows=stock), dtype=dtype)
    assert same["inefficiency"] == base["inefficiency"]
    narrow = F.evaluate(M.Design(), mu, ctx, dataclasses.replace(cfg, slope_windows=(("A", -0.05, 0.05),)),
                        dtype=dtype)
    assert narrow["inefficiency"] > base["inefficiency"]


def test_evaluate_dtypes_agree_with_a_replaced_window(counters):
    mu, ctx = _muons(3000), _ctx(counters)
    cfg = dataclasses.replace(F.FomConfig(), slope_windows=(("A", -0.3, 0.3),))
    r64 = F.evaluate(M.Design(), mu, ctx, cfg, dtype=np.float64)
    r32 = F.evaluate(M.Design(), mu, ctx, cfg, dtype=np.float32)
    assert abs(r32["inefficiency"] - r64["inefficiency"]) <= 2 * r64["inefficiency_err"] + 1e-12
