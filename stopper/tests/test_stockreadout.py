"""P3 step C: the stopper module read out by crvfastsim's stock CRV chain (stopperfastsim.stockreadout).

The geometry tests need crvfastsim only. The readout tests also need the stock R3 photon table and photon map:
LookupTable_1045_1 and photonMap.root in $CRVFS_LOOKUP_DIR (skipped without them)."""
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("crvfastsim")

from stopperfastsim import geometry as G  # noqa: E402
from stopperfastsim import readout as RO  # noqa: E402
from stopperfastsim import stockreadout as SR  # noqa: E402
from stopperfastsim import stops as S  # noqa: E402
from stopperfastsim import tag as TG  # noqa: E402

W = 51.3
RULE = TG.TagRule(roles=("bar1", "bar2", "bar3", "bar4"), threshold_mev=1.0, veto=None, bar_width_mm=W)


def _module():
    return S.StopperWorld(G.crv_module(1045.0, 16 * W))


def _lookup():
    d = os.environ.get("CRVFS_LOOKUP_DIR")
    if not d or not all(os.path.exists(os.path.join(d, f)) for f in ("LookupTable_1045_1", "photonMap.root")):
        pytest.skip("needs LookupTable_1045_1 and photonMap.root in $CRVFS_LOOKUP_DIR")
    return d


def test_module_geometry_is_the_rule_bars_in_the_stack_frame():
    sw = _module()
    geom, counters, index = SR.module_geometry(sw, RULE)
    assert geom.nbars == 64 and len(index) == 64 and geom.sector_names == ["R3"]
    np.testing.assert_array_equal(np.bincount(geom.layer), [16] * 4)
    from crvfastsim.geometry import half_local
    np.testing.assert_allclose(half_local(geom)[0], [9.9, W / 2, 522.5])     # (thickness, width, length)
    for li, role in enumerate(RULE.roles):                                  # layer li is the li-th role's box
        box = int(np.flatnonzero(sw.box_role == role)[0])
        i = index[(box, 3)]
        assert geom.layer[i] == li and geom.counter[i] == 3
        np.testing.assert_allclose(geom.center[i, 1], sw.lo_box[box, 1] + 3.5 * W)
        np.testing.assert_allclose(geom.center[i, 2], 0.5 * (sw.lo_box[box, 2] + sw.hi_box[box, 2]))
    assert counters["crs.nCountersPerModuleR3"] == 16 and counters["crs.sipmsAtSide1R3"]
    with pytest.raises(ValueError, match="needs bars"):
        SR.module_geometry(sw, TG.TagRule(roles=RULE.roles, threshold_mev=1.0, veto=None))


def test_make_refuses_bars_that_are_not_the_table_bar():
    d = _lookup()
    sw = S.StopperWorld(G.crv_module(2000.0, 16 * W))                       # 2 m bars: not the 1045 mm table
    with pytest.raises(ValueError, match="not the LookupTable_1045_1 bar"):
        SR.make(sw, RULE, lookup_dir=d)


def _crossing(sw, roles, bar, u=0.0, edep_per_mm=0.2, pdg=13, p=300.0, stop=0):
    """Straight steps through bar `bar` of each role's box along w (through the layer), at u along the bar."""
    rows = []
    for role in roles:
        box = int(np.flatnonzero(sw.box_role == role)[0])
        lo, hi = sw.lo_box[box], sw.hi_box[box]
        v = lo[1] + (bar + 0.5) * W
        L = hi[2] - lo[2]
        rows.append(dict(stop=stop, box=box, bar=bar, x0=u, y0=v, z0=lo[2] + 1e-3, x1=u, y1=v, z1=hi[2] - 1e-3,
                         t0=0.0, t1=0.1, px0=0.0, py0=0.0, pz0=p, p1=p, len=L, edep=edep_per_mm * L, pdg=pdg))
    return pd.DataFrame(rows)[RO.STEP_COLS]


@pytest.mark.parametrize("model", ["v13_52_00", "v13_41_00"])
def test_a_mip_through_one_bar_pulses_and_a_whisper_does_not(model):
    d = _lookup()
    sw = _module()
    ro = SR.make(sw, RULE, lookup_dir=d, offline_model=model, window_ns=3000.0)
    mip = _crossing(sw, ["bar2"], 5, stop=0)                                 # ~4 MeV through 19.8 mm
    tiny = _crossing(sw, ["bar2"], 5, edep_per_mm=0.0005, stop=1)            # ~0.01 MeV
    out = SR.module_pulses(pd.concat([mip, tiny], ignore_index=True), ro, np.random.default_rng(3),
                           stops=[0, 1, 2]).set_index("stop")
    assert out.loc[0, "pulse"] and not out.loc[1, "pulse"] and not out.loc[2, "pulse"]
    assert 10.0 < out.loc[0, "pulse_pe"] < 500.0
    assert -SR.EARLY_NS <= out.loc[0, "pulse_dt_ns"] < 100.0
    assert not out.loc[0, "coinc"]                                           # one layer: no 3-layer coincidence


def test_a_track_through_three_layers_makes_a_coincidence():
    d = _lookup()
    sw = _module()
    ro = SR.make(sw, RULE, lookup_dir=d, window_ns=3000.0)
    st = _crossing(sw, ["bar1", "bar2", "bar3"], 7, stop=4)
    out = SR.module_pulses(st, ro, np.random.default_rng(5), stops=[4]).set_index("stop")
    assert out.loc[4, "pulse"] and out.loc[4, "coinc"] and out.loc[4, "n_pulses"] >= 3
    assert abs(out.loc[4, "coinc_dt_ns"] - out.loc[4, "pulse_dt_ns"]) < 100.0


def test_steps_are_read_out_at_their_own_time():
    """A step 2 us after the decay gives a pulse ~2 us later than one at the decay."""
    d = _lookup()
    sw = _module()
    ro = SR.make(sw, RULE, lookup_dir=d, window_ns=5000.0)
    a = _crossing(sw, ["bar2"], 5, stop=0)
    b = _crossing(sw, ["bar2"], 5, stop=1)
    b[["t0", "t1"]] += 2000.0
    out = SR.module_pulses(pd.concat([a, b], ignore_index=True), ro, np.random.default_rng(7)).set_index("stop")
    np.testing.assert_allclose(out.loc[1, "pulse_dt_ns"] - out.loc[0, "pulse_dt_ns"], 2000.0, atol=15.0)
