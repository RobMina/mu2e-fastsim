"""Design.layer_offset: the across-bar offset of one layer from the next, its re-tiling (layout.offset_plan) and the
gap census against the stock offset (gaps.compare). Synthetic counters always; the Run 2 placement where the public
Offline files can be found (MU2E_SEARCH_PATH)."""
import dataclasses
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crvfastsim import geometry as G                                    # noqa: E402
from crvfastsim.design import envelope as E                              # noqa: E402
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import gaps as GP                                 # noqa: E402
from crvfastsim.design import kit_task as KT                             # noqa: E402
from crvfastsim.design import layout as L                                # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import placement as P                             # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402

PAIR = 2 * 51.34 + 0.2 + 0.0          # two counters with their glue gaps: the re-tiling quantum


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


def _subset(dg, keep):
    """dg with only the bars in the boolean mask keep."""
    arrays = ("sector", "module", "layer", "counter", "segment", "center", "halflen")
    return dataclasses.replace(dg, **{k: getattr(dg, k)[keep] for k in arrays})


def test_stock_offset_is_the_nominal_design(counters):
    dg0, dg = M.build(M.Design(), counters), M.build(M.Design(layer_offset=42.0), counters)
    assert np.array_equal(dg.center, dg0.center) and np.array_equal(dg.halflen, dg0.halflen)
    c0 = GP.stock_config(counters)
    assert L.layer_offset(c0, M.Design()) == 42.0 and L.layer_offset(c0, M.Design(layer_offset=30)) == 30.0
    assert GP.reference(M.Design(layer_offset=30, n_layers=5)) == M.Design(n_layers=5)


@pytest.mark.parametrize("bad", [-1.0, 501.0, math.nan, math.inf])
def test_layer_offset_domain(bad):
    with pytest.raises(ValueError):
        M.Design(layer_offset=bad)


@pytest.mark.parametrize("off", [0.0, 30.0, 60.0])
def test_offset_moves_each_layer_and_keeps_the_module_gaps(counters, off):
    dg0, dg = M.build(M.Design(), counters), M.build(M.Design(layer_offset=off), counters)
    assert np.array_equal(dg.layer, dg0.layer) and np.array_equal(dg.module, dg0.module)
    # offsetDirection (0, 0, -1) on both sectors: layer j moves by j * (off - 42) * (0, 0, -1)
    want = dg0.center + dg0.layer[:, None] * (off - 42.0) * np.array([0.0, 0.0, -1.0])
    np.testing.assert_allclose(dg.center, want, atol=1e-9)
    np.testing.assert_array_equal(dg.module_pitch, dg0.module_pitch)
    for s in range(len(dg.sector_names)):                      # every gap within a layer is the stock gap
        for j in range(4):
            m = (dg.sector == s) & (dg.layer == j)
            np.testing.assert_allclose(np.diff(np.sort(dg.center[m, 2])), np.diff(np.sort(dg0.center[m, 2])),
                                       atol=1e-9)


def test_census_of_the_reference_is_clean(counters):
    dg0 = M.build(M.Design(), counters)
    r = GP.compare(dg0, dg0, GP.stock_config(counters))
    assert r["ok"] and r["n_violations"] == 0 and r["violations"] == []
    assert all(v == 0.0 for f in r["free_ends"].values() for v in f.values())


def test_census_flags_a_new_joint_and_a_plane_step(counters):
    dg0, c0 = M.build(M.Design(), counters), GP.stock_config(counters)
    a = dg0.sector_names.index("A")
    mid = np.flatnonzero((dg0.sector == a) & (dg0.layer == 1))
    mid = mid[np.argsort(dg0.center[mid, 2])][8]                     # inside module 0
    r = GP.compare(_subset(dg0, np.arange(len(dg0.sector)) != mid), dg0, c0)
    assert not r["ok"] and "new joint" in {v["kind"] for v in r["violations"]}
    assert {v["layer"] for v in r["violations"]} == {1}
    step = dg0.center.copy()
    step[(dg0.sector == a) & (dg0.layer == 0) & (dg0.module == 0), 1] += 1.0      # one module's layer 0 off plane
    r = GP.compare(dataclasses.replace(dg0, center=step), dg0, c0)
    assert "plane step" in {v["kind"] for v in r["violations"]}


def test_census_flags_a_wider_module_gap(counters):
    dg0, c0 = M.build(M.Design(), counters), GP.stock_config(counters)
    a = dg0.sector_names.index("A")
    c = dg0.center.copy()
    c[(dg0.sector == a) & (dg0.layer == 2) & (dg0.module >= 1), 2] += 1.0    # module 0 | 1 gap 3.66 -> 4.66 mm
    r = GP.compare(dataclasses.replace(dg0, center=c), dg0, c0)
    assert [(v["kind"], v["layer"]) for v in r["violations"]] == [("wider joint", 2)]
    assert r["violations"][0]["mm"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("off", [0.0, 20.0, 41.0, 43.0, 60.0, 100.0])
def test_offset_plan_covers_every_layer_with_whole_counter_pairs(counters, off):
    c0 = GP.stock_config(counters)
    plans = L.offset_plan(c0, M.Design(layer_offset=off))
    assert {tuple(p["sectors"]) for p in plans} == {("A",), ("B",)}          # one chain per wall
    need = 3 * abs(off - 42.0)
    for p in plans:
        assert p["extra_counters"] % 2 == 0 and p["extra_counters"] >= 2
        assert p["extension_mm"] == pytest.approx(p["extra_counters"] / 2 * PAIR)
        assert need <= p["extension_mm"] < need + PAIR + 1e-6                  # the fewest pairs that cover
        assert p["slack_mm"] == pytest.approx(p["extension_mm"] - need, abs=1e-3)
        u = np.asarray(p["layer_shift_mm"])
        np.testing.assert_allclose(u, np.arange(4) * (off - 42.0) * -1.0)        # offsetDirection . gapDirection = -1
        # layer j spans [u_j + shift, u_j + shift + stock + extension]: none short of its stock extent at either end
        low, high = -(p["shift_mm"] + u.max()), p["shift_mm"] + p["extension_mm"] + u.min()
        assert low >= -1e-3 and high >= -1e-3 and low + high == pytest.approx(p["slack_mm"], abs=1e-3)
        assert p["protrude_low_mm"] == pytest.approx(-(p["shift_mm"] + u.min()), abs=1e-3)
    assert L.offset_plan(c0, M.Design(layer_offset=42.0)) == [] and L.offset_plan(c0, M.Design()) == []
    assert L.offset_plan(c0, M.Design(layer_offset=off), L.LayoutConfig(offset_retile=False)) == []


def test_offset_anchor_moves_the_slack(counters):
    c0 = GP.stock_config(counters)
    lo = L.offset_plan(c0, M.Design(layer_offset=30.0), L.LayoutConfig(offset_anchor=0.0))[0]
    hi = L.offset_plan(c0, M.Design(layer_offset=30.0), L.LayoutConfig(offset_anchor=1.0))[0]
    assert lo["shift_mm"] == pytest.approx(-36.0, abs=1e-3)                   # the least shift that covers layer 3
    assert hi["shift_mm"] - lo["shift_mm"] == pytest.approx(-lo["slack_mm"], abs=1e-3)
    with pytest.raises(ValueError):
        L.LayoutConfig(offset_anchor=1.5)


def test_offset_clip_moves_the_chain_toward_its_high_end(counters):
    c0 = GP.stock_config(counters)
    d = M.Design(layer_offset=60.0)
    a0 = {p["sectors"][0]: p for p in L.offset_plan(c0, d)}
    a1 = {p["sectors"][0]: p for p in L.offset_plan(c0, d, L.LayoutConfig(offset_clip=(("A", 10.0),)))}
    assert a1["A"]["shift_mm"] == pytest.approx(a0["A"]["shift_mm"] + 10.0)
    assert a1["A"]["extra_counters"] == a0["A"]["extra_counters"]           # the high end still follows the others
    assert a1["A"]["clip_mm"] == 10.0 and a1["A"]["low_short_mm"] == pytest.approx(10.0)
    assert a0["A"]["low_short_mm"] == 0.0 and a1["B"] == a0["B"]            # other chains unchanged
    with pytest.raises(ValueError):
        L.LayoutConfig(offset_clip=(("A", -1.0),))


def test_cut_back_moves_one_face_of_every_piece_of_a_volume():
    ps = E.PieceSet.boxes(["blk", "blk", "other"], [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                          [[10, 10, 100], [10, 10, 60], [10, 10, 100]])
    cut = E.cut_back(ps, [("blk", 20.0, 2, 1)])
    np.testing.assert_allclose(cut.hi[:, 2], [80.0, 60.0, 100.0])                # the face of blk moves back 20 mm
    np.testing.assert_allclose(cut.lo, ps.lo)
    low = E.cut_back(ps, [("other", 5.0, 2, -1)])
    assert low.lo[2, 2] == 5.0 and np.array_equal(low.hi, ps.hi)
    with pytest.raises(ValueError):
        E.cut_back(ps, [("blk", 200.0, 2, 1)])


def test_offset_plan_refuses_other_counters(counters):
    with pytest.raises(NotImplementedError):
        L.offset_plan(GP.stock_config(counters), M.Design(layer_offset=30.0, width=40.0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_evaluate_reports_the_census_in_both_dtypes(counters, dtype):
    mu = _muons(3000)
    base = F.evaluate(M.Design(), mu, _ctx(counters), dtype=dtype)
    r = F.evaluate(M.Design(layer_offset=30.0), mu, _ctx(counters), dtype=dtype)
    assert "gap_census" not in base and not set(KT.CENSUS_METRICS) & set(KT.metrics_of(base))
    gc = r["gap_census"]
    assert gc["layer_offset_mm"] == 30.0 and gc["extension_counters"] == 0 and gc["offset_retile"] == []
    assert gc["ok"]                     # the two synthetic walls are far apart: no corner to widen
    assert set(gc["free_ends"]) == {"A", "B"} and max(gc["free_ends"]["A"].values()) == pytest.approx(36.0, abs=1e-3)
    m = KT.metrics_of(r)
    assert m["layer_offset_mm"] == 30.0 and m["gap_census_ok"] == 1.0 and m["offset_extension_counters"] == 0.0
    assert 0.0 <= r["inefficiency"] <= 1.0 and np.isfinite(r["inefficiency_err"])


def test_evaluate_agrees_between_dtypes(counters):
    mu = _muons(3000)
    r64 = F.evaluate(M.Design(layer_offset=20.0), mu, _ctx(counters), dtype=np.float64)
    r32 = F.evaluate(M.Design(layer_offset=20.0), mu, _ctx(counters), dtype=np.float32)
    assert abs(r32["inefficiency"] - r64["inefficiency"]) <= 2 * r64["inefficiency_err"] + 1e-12
    assert r32["gap_census"]["ok"] == r64["gap_census"]["ok"]


def test_kit_params():
    assert "layer_offset" in KT.FLOAT_KNOBS and "place_tie_walls" in KT.PLACE and KT.DEFAULTS["place_tie_walls"] == 0
    assert KT.design_dict(["layer_offset=30.0", "width="]) == {"layer_offset": 30.0}
    assert "layer_offset=@p_layer_offset@" in KT.BODY and "--place-tie-walls @p_place_tie_walls@" in KT.BODY
    assert KT.placement_config("first", 0, 3, 120, 500, "", 1.0).tie_walls
    assert not KT.placement_config("first", 0, 3, 120, 500, "").tie_walls
    assert KT.OFFSET_ENDS == P.OFFSET_ENDS and "--place-offset-ends @p_place_offset_ends@" in KT.BODY
    assert KT.placement_config("first", 0, 3, 120, 500, "", 1.0, "notch").offset_ends == "notch"
    assert KT.placement_config("first", 0, 3, 120, 500, "").offset_ends == "strict"
    from mu2efastsim.endpoints import parameters as PR
    p = PR.validate("crv_design", {"task": "crv_design", "layer_offset": 30.0, "place_tie_walls": 1.0},
                    KT.PARAMS, KT.DEFAULTS)
    assert p["layer_offset"] == 30.0 and p["place_tie_walls"] == 1
    assert PR.validate("crv_design", {"task": "crv_design", "place_offset_ends": "clip"}, KT.PARAMS,
                       KT.DEFAULTS)["place_offset_ends"] == "clip"
    for bad in ({"layer_offset": -1.0}, {"layer_offset": 501.0}, {"place_tie_walls": 2.0},
                {"place_offset_ends": "trim"}):
        with pytest.raises(ValueError):
            PR.validate("crv_design", {"task": "crv_design", **bad}, KT.PARAMS, KT.DEFAULTS)


# Run 2: the placement re-tiles T1..T5, R1..R6 and L1..L3 and keeps every gap of the stock layout

@pytest.fixture(scope="module")
def run2():
    try:
        for f in (M.RUN2_COUNTERS, E.UPSTREAM, E.DOWNSTREAM, E.HALL):
            G.find_counters(f)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    return M.build(M.Design()), GP.stock_config()


TIED = P.PlacementConfig(tie_walls=True, stagger_mm=(0.0,))


def test_run2_chains():
    try:
        c0 = GP.stock_config()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    chains = {tuple(s) for s, _, _ in L.offset_chains(c0)}
    assert chains == {("T1", "T2", "T3", "T4", "T5"), ("R1", "R2", "R3", "R4", "R5", "R6"), ("L1", "L2", "L3")}


@pytest.mark.parametrize("off", [0.0, 30.0, 40.0])
def test_run2_placed_offset_keeps_every_gap(run2, off):
    dg0, c0 = run2
    design = M.Design(layer_offset=off)
    v = P.place(design, cfg=TIED)[0]
    assert v.feasible, v.violations[:3]
    dg = L.build(design, v.text, None, v.layout)
    r = GP.compare(dg, dg0, c0)
    assert r["ok"], r["violations"][:5]
    plans = L.offset_plan(c0, design, v.layout)
    pairs = math.ceil(3 * abs(off - 42.0) / PAIR - 1e-9)                  # whole pairs per chain (0 mm: 2)
    assert len(plans) == 3 and all(p["extra_counters"] == 2 * pairs for p in plans)
    d = {v.placement.shifts.get(s, 0.0) for s in ("D1", "D2", "D3", "D4")}
    assert len(d) == 1                                         # tie_walls: D1..D4 move together
    census = F._placed_census(design, v, dg0, types.SimpleNamespace(counters=M.RUN2_COUNTERS),
                              F.FomConfig(placement=TIED))
    assert census["ok"] and census["extension_counters"] == 6 * pairs and census["layer_offset_mm"] == off


def test_run2_stock_positions_widen_the_cracks(run2):
    dg0, c0 = run2
    r = GP.compare(M.build(M.Design(layer_offset=30.0)), dg0, c0)
    assert not r["ok"] and {v["kind"] for v in r["violations"]} == {"wider crack"}


def test_run2_offset_above_the_room_does_not_place(run2):
    v = P.place(M.Design(layer_offset=50.0), cfg=TIED)[0]
    assert not v.feasible                                      # L1's top layer reaches the downstream shielding


def _ends(off, mode):
    design = M.Design(layer_offset=off)
    v = P.place(design, cfg=dataclasses.replace(TIED, offset_ends=mode))[0]
    return design, v


def test_run2_clip_and_notch_agree_with_strict_below_the_stock_offset(run2):
    s = P.place(M.Design(layer_offset=30.0), cfg=TIED)[0]
    for mode in ("clip", "notch"):
        _, v = _ends(30.0, mode)
        assert v.feasible and v.offset_ends == dict(mode=mode, clip={}, notch={})
        assert v.placement.shifts == s.placement.shifts and v.text == s.text


@pytest.mark.parametrize("off", [45.0, 50.0])
def test_run2_clip_and_notch_place_above_the_stock_offset(run2, off):
    dg0, c0 = run2
    deep = 3 * (off - 42.0)                                    # how far L1's top layer reaches into the shielding
    for mode in ("clip", "notch"):
        design, v = _ends(off, mode)
        assert v.feasible, v.violations[:3]
        r = GP.compare(L.build(design, v.text, None, v.layout), dg0, c0)
        assert r["ok"], r["violations"][:5]
        if mode == "clip":                                     # the L chain stops short at the shielding
            assert set(v.offset_ends["clip"]) == {"L1"} and v.offset_ends["clip"]["L1"] == pytest.approx(deep, abs=0.2)
            assert not v.offset_ends["notch"] and not v.shield_modified
        else:                                                  # the shielding is cut back instead
            assert not v.offset_ends["clip"] and v.shield_modified
            n = v.offset_ends["notch"]
            assert max(n.values()) == pytest.approx(deep, abs=0.2) and "ExtShieldDownstreamBox_45" in n
        census = F._placed_census(design, v, dg0, types.SimpleNamespace(counters=M.RUN2_COUNTERS),
                                  F.FomConfig(placement=dataclasses.replace(TIED, offset_ends=mode)))
        assert census["clip_max_mm"] == pytest.approx(max(v.offset_ends["clip"].values(), default=0.0), abs=1e-3)
        assert census["notch_max_mm"] == pytest.approx(max(v.offset_ends["notch"].values(), default=0.0), abs=1e-3)


def test_run2_sixty_mm_places_with_wider_corner_cracks_only(run2):
    dg0, c0 = run2
    design, v = _ends(60.0, "clip")
    assert v.feasible and v.offset_ends["clip"]["T1"] > 0 and v.offset_ends["clip"]["R1"] > 0
    assert v.placement.shifts.get("U", 0.0) == 0.0             # U holds; the T and R chains stop short at it
    r = GP.compare(L.build(design, v.text, None, v.layout), dg0, c0)
    assert not r["ok"] and {x["kind"] for x in r["violations"]} == {"wider crack"}


def test_run2_clip_shield_agrees_with_strict_below_and_with_clip_above_the_stock_offset(run2):
    """clip_shield clips a chain only at the fixed shielding and leaves U free: below 42 mm it is strict, at 45 and
    50 mm (only L1 reaches the shielding, nothing reaches U) it is clip."""
    s = P.place(M.Design(layer_offset=30.0), cfg=TIED)[0]
    _, v = _ends(30.0, "clip_shield")
    assert v.feasible and v.placement.shifts == s.placement.shifts and v.text == s.text
    for off in (45.0, 50.0):
        _, c = _ends(off, "clip")
        _, v = _ends(off, "clip_shield")
        assert v.feasible, v.violations[:3]
        assert set(v.offset_ends["clip"]) == {"L1"} and not v.shield_modified
        assert v.offset_ends["clip"]["L1"] == pytest.approx(c.offset_ends["clip"]["L1"], abs=1e-6)
        assert v.placement.shifts == c.placement.shifts and v.text == c.text


def test_run2_clip_shield_moves_u_where_clip_stops_the_chains_short(run2):
    """At 60 mm clip stops T1 and R1 short at U; clip_shield moves U instead and clips only L1 at the shielding."""
    _, v = _ends(60.0, "clip_shield")
    assert v.feasible, v.violations[:3]
    assert set(v.offset_ends["clip"]) == {"L1"} and not v.shield_modified
    assert abs(v.placement.shifts.get("U", 0.0)) > 0.0
