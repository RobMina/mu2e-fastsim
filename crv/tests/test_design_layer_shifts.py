"""Design.layer_shifts: a per-layer offset pattern (V, zigzag, ...) instead of the uniform layer offset; its re-tiling
(layout.offset_plan), the counters text (crs.layerShifts), the gap census and the kit params. Synthetic counters
always; the Run 2 placement where the public Offline files can be found (MU2E_SEARCH_PATH)."""
import dataclasses
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crvfastsim.design import envelope as E                              # noqa: E402
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import gaps as GP                                 # noqa: E402
from crvfastsim.design import kit_task as KT                             # noqa: E402
from crvfastsim.design import kit_uva as KU                              # noqa: E402
from crvfastsim.design import layout as L                                # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import placement as P                             # noqa: E402
from crvfastsim import geometry as G                                     # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402

PAIR = 2 * 51.34 + 0.2 + 0.0          # two counters with their glue gaps: the re-tiling quantum
OFFDIR = np.array([0.0, 0.0, -1.0])   # offsetDirection of both synthetic sectors
PATTERNS = {"V": (0.0, 30.0, 30.0, 0.0), "inverted V": (0.0, -30.0, -30.0, 0.0), "zigzag": (0.0, 30.0, 0.0, 30.0),
            "chevron": (0.0, 20.0, 40.0, 20.0), "steps": (0.0, 10.0, 35.0, 45.0)}


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


@pytest.mark.parametrize("off", [0.0, 30.0, 42.0, 41.3])
def test_uniform_shifts_are_the_scalar_offset(counters, off):
    a = M.build(M.Design(layer_shifts=tuple(j * off for j in range(4))), counters)
    b = M.build(M.Design(layer_offset=off), counters)
    np.testing.assert_allclose(a.center, b.center, atol=1e-9)
    np.testing.assert_array_equal(a.halflen, b.halflen)
    np.testing.assert_allclose(a.abs_center, b.abs_center, atol=1e-9)
    c0 = GP.stock_config(counters)
    np.testing.assert_allclose(L.layer_shifts(c0, M.Design(layer_offset=off)), np.arange(4) * off)
    assert L.mean_step(L.layer_shifts(c0, M.Design(layer_shifts=(0, 30, 30, 0)))) == 0.0


def test_layer_shifts_domain():
    d = M.Design.from_dict({"layer_shifts": [0, 30, 30, 0]})
    assert d.layer_shifts == (0.0, 30.0, 30.0, 0.0) and hash(d) == hash(M.Design(layer_shifts=(0, 30, 30, 0)))
    for bad in (dict(layer_shifts=(5.0, 30.0, 30.0, 0.0)), dict(layer_shifts=(0.0,)),
                dict(layer_shifts=(0.0, math.nan, 0.0, 0.0)), dict(layer_shifts=(0.0, 501.0, 0.0, 0.0)),
                dict(layer_shifts=(0.0, 30.0, 30.0, 0.0), layer_offset=30.0),
                dict(layer_shifts=(0.0, 30.0, 30.0, 0.0), n_layers=5), dict(layer_shifts="abc")):
        with pytest.raises(ValueError):
            M.Design(**bad)
    assert GP.reference(M.Design(layer_shifts=(0, 1, 2, 3), n_layers=4)) == M.Design(n_layers=4)


@pytest.mark.parametrize("name", sorted(PATTERNS))
def test_pattern_moves_each_layer_and_keeps_the_module_gaps(counters, name):
    sh = np.asarray(PATTERNS[name])
    dg0, dg = M.build(M.Design(), counters), M.build(M.Design(layer_shifts=tuple(sh)), counters)
    assert np.array_equal(dg.layer, dg0.layer) and np.array_equal(dg.module, dg0.module)
    want = dg0.center + (sh[dg0.layer] - 42.0 * dg0.layer)[:, None] * OFFDIR
    np.testing.assert_allclose(dg.center, want, atol=1e-9)
    np.testing.assert_array_equal(dg.module_pitch, dg0.module_pitch)
    for s in range(len(dg.sector_names)):          # neighbouring modules nest: every gap of a layer is the stock gap
        for j in range(4):
            m = (dg.sector == s) & (dg.layer == j)
            np.testing.assert_allclose(np.diff(np.sort(dg.center[m, 2])), np.diff(np.sort(dg0.center[m, 2])),
                                       atol=1e-9)
    # the absorber between layers j and j+1 follows layer j, as in CosmicRayShieldMaker
    a0, a = dg0.abs_center, dg.abs_center
    k = np.arange(len(a)) % 3                                      # three absorbers per module, layer order
    np.testing.assert_allclose(a, a0 + (sh[k] - 42.0 * k)[:, None] * OFFDIR, atol=1e-9)


@pytest.mark.parametrize("name", sorted(PATTERNS))
def test_offset_plan_of_a_pattern_covers_every_layer(counters, name):
    c0 = GP.stock_config(counters)
    sh = np.asarray(PATTERNS[name])
    plans = L.offset_plan(c0, M.Design(layer_shifts=tuple(sh)))
    u_want = (sh - 42.0 * np.arange(4)) * -1.0                     # offsetDirection . gapDirection = -1
    need = float(np.ptp(u_want))
    assert {tuple(p["sectors"]) for p in plans} == {("A",), ("B",)}
    for p in plans:
        u = np.asarray(p["layer_shift_mm"])
        np.testing.assert_allclose(u, u_want, atol=1e-9)
        assert p["extra_counters"] % 2 == 0 and need <= p["extension_mm"] < need + PAIR + 1e-6
        low, high = -(p["shift_mm"] + u.max()), p["shift_mm"] + p["extension_mm"] + u.min()
        assert low >= -1e-3 and high >= -1e-3                      # no layer short of its stock extent
    assert L.offset_plan(c0, M.Design(layer_shifts=(0.0, 42.0, 84.0, 126.0))) == []    # = the reference


def test_counters_text_carries_the_pattern(counters):
    d = M.Design(layer_shifts=PATTERNS["V"])
    text = L.counters_text(d, base=counters)
    c = G.parse_simpleconfig(text.split("\n", 1)[1])
    assert list(np.atleast_1d(c["crs.layerShifts"]).astype(float)) == list(PATTERNS["V"])
    assert float(c["crs.layerOffset"]) == 42.0                     # the reference stays; the vector wins
    a, b = L.build(d, text), L.build(M.Design(), text)              # a counters file alone gives the same bars
    np.testing.assert_allclose(a.center, b.center, atol=1e-9)
    assert "crs.layerShifts" not in L.counters_text(M.Design(layer_offset=30.0), base=counters)
    with pytest.raises(ValueError):
        M.build(M.Design(), text.replace("{0, 30, 30, 0}", "{0, 30, 30}"))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_evaluate_reports_the_pattern_census_in_both_dtypes(counters, dtype):
    mu = _muons(3000)
    r = F.evaluate(M.Design(layer_shifts=PATTERNS["chevron"]), mu, _ctx(counters), dtype=dtype)
    gc = r["gap_census"]
    assert gc["layer_shifts_mm"] == list(PATTERNS["chevron"]) and gc["layer_offset_mm"] == pytest.approx(20.0 / 3, abs=1e-3)
    assert gc["ok"]
    m = KT.metrics_of(r)
    assert m["layer_shift_span_mm"] == 40.0 and m["gap_census_ok"] == 1.0
    assert 0.0 <= r["inefficiency"] <= 1.0 and np.isfinite(r["inefficiency_err"])


def test_evaluate_pattern_agrees_between_dtypes(counters):
    mu = _muons(3000)
    d = M.Design(layer_shifts=PATTERNS["V"])
    r64 = F.evaluate(d, mu, _ctx(counters), dtype=np.float64)
    r32 = F.evaluate(d, mu, _ctx(counters), dtype=np.float32)
    assert abs(r32["inefficiency"] - r64["inefficiency"]) <= 2 * r64["inefficiency_err"] + 1e-12


def test_kit_params():
    assert set(KT.SHIFT_KNOBS) <= set(KT.FLOAT_KNOBS) and "layer_shift_span_mm" in KT.CENSUS_METRICS
    assert KT.design_dict(["layer_shift_1=30", "layer_shift_2=30.0", "layer_shift_3=0", "layer_offset="]) == \
        {"layer_shifts": (0.0, 30.0, 30.0, 0.0)}
    assert M.Design(**KT.design_dict(["layer_shift_1=30", "layer_shift_2=30", "layer_shift_3=0"])).layer_shifts == \
        PATTERNS["V"]
    with pytest.raises(ValueError):
        KT.design_dict(["layer_shift_1=30", "layer_shift_2=30"])
    assert all(f"{k}=@p_{k}@" in KT.BODY for k in KT.SHIFT_KNOBS)
    base = {"task": "crv_design"}
    assert "clip_shield" in KT.OFFSET_ENDS and KU.validate({**base, "place_offset_ends": "clip_shield"})[
        "place_offset_ends"] == "clip_shield"
    assert KT.placement_config("first", 0, 3, 120, 500, "", 1.0, "clip_shield").offset_ends == "clip_shield"
    p = KU.validate({**base, "layer_shift_1": 30.0, "layer_shift_2": -30.0, "layer_shift_3": 0.0})
    assert (p["layer_shift_1"], p["layer_shift_2"]) == (30.0, -30.0)
    for bad in ({"layer_shift_1": 30.0}, {"layer_shift_1": 1.0, "layer_shift_2": 2.0, "layer_shift_3": 3.0,
                                          "layer_offset": 30.0},
                {"layer_shift_1": 1.0, "layer_shift_2": 2.0, "layer_shift_3": 3.0, "n_layers": 5},
                {"layer_shift_1": 501.0, "layer_shift_2": 0.0, "layer_shift_3": 0.0}):
        with pytest.raises(ValueError):
            KU.validate({**base, **bad})


def test_stagger_refuses_a_pattern(counters):
    with pytest.raises(NotImplementedError):
        L.counters_text(M.Design(layer_shifts=PATTERNS["V"], max_length=1000.0), base=counters,
                        cfg=L.LayoutConfig(split=True, stagger_mm=10.0))


# Run 2: the placement re-tiles T1..T5, R1..R6 and L1..L3 for a pattern and keeps every gap of the stock layout

@pytest.fixture(scope="module")
def run2():
    try:
        for f in (M.RUN2_COUNTERS, E.UPSTREAM, E.DOWNSTREAM, E.HALL):
            G.find_counters(f)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    return M.build(M.Design()), GP.stock_config()


TIED = P.PlacementConfig(tie_walls=True, stagger_mm=(0.0,))


@pytest.mark.parametrize("sh,mode", [((0.0, -42.0, -42.0, 0.0), "strict"), ((0.0, 42.0, 0.0, 42.0), "strict"),
                                     ((0.0, 28.0, 28.0, 0.0), "clip_shield"),
                                     ((0.0, 25.68, 38.52, 12.84), "clip_shield")])
def test_run2_placed_pattern_keeps_every_gap(run2, sh, mode):
    dg0, c0 = run2
    design = M.Design(layer_shifts=sh)
    cfg = dataclasses.replace(TIED, offset_ends=mode)
    v = P.place(design, cfg=cfg)[0]
    assert v.feasible, v.violations[:3]
    r = GP.compare(L.build(design, v.text, None, v.layout), dg0, c0)
    assert r["ok"], r["violations"][:5]
    census = F._placed_census(design, v, dg0, types.SimpleNamespace(counters=M.RUN2_COUNTERS),
                              F.FomConfig(placement=cfg))
    need = float(np.ptp(np.asarray(sh) - 42.0 * np.arange(4)))
    pairs = math.ceil(need / PAIR - 1e-9)
    assert census["ok"] and census["extension_counters"] == 6 * pairs
    assert census["layer_shifts_mm"] == list(sh)
    if mode == "clip_shield":                  # only L1 stops short, at the downstream shielding; U may move
        assert set(v.offset_ends["clip"]) == {"L1"} and not v.shield_modified


def test_run2_v_above_the_u_wedge_widens_the_cracks_at_u(run2):
    """The V's middle layers stick out 84 + o and 42 + o at the upstream chain ends, the Run 2 stack end leaves
    120 and 78 mm (less the clearance): above about 30 mm U moves upstream and the cracks at U widen by as much."""
    dg0, c0 = run2
    design = M.Design(layer_shifts=(0.0, 42.0, 42.0, 0.0))
    v = P.place(design, cfg=dataclasses.replace(TIED, offset_ends="clip_shield"))[0]
    assert v.feasible and v.placement.shifts["U"] > 10.0
    r = GP.compare(L.build(design, v.text, None, v.layout), dg0, c0)
    assert {x["kind"] for x in r["violations"]} == {"wider crack"}
    assert {x["other"] for x in r["violations"] if x["wall"] != "U"} == {"U"}


def test_run2_placed_pattern_matches_its_counters_text(run2):
    design = M.Design(layer_shifts=(0.0, 28.0, 28.0, 0.0))
    v = P.place(design, cfg=dataclasses.replace(TIED, offset_ends="clip_shield"))[0]
    a, b = L.build(design, v.text, None, v.layout), L.build(M.Design(), v.text, None, v.layout)
    np.testing.assert_allclose(a.center, b.center, atol=1e-9)
    assert dataclasses.replace(design, layer_shifts=None) == M.Design()
