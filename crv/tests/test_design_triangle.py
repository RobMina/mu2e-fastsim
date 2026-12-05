"""crvfastsim.design with triangular counters (Design.profile "triangle"): interleaved prisms, chord clipping, native
optics, cost and deadtime terms, and the rectangular default left unchanged. Synthetic counters and tables only."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import optics as O                                # noqa: E402
from crvfastsim.design import veto as V                                  # noqa: E402
from crvfastsim.response import photons as PH                            # noqa: E402
from test_design import COUNTERS, _ctx, _muons, _table                   # noqa: E402

TRI = M.Design(n_layers=4, thickness=30.0, width=42.38, profile="triangle")


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


def _inside(u, v, t, w, o):
    return (np.abs(u) <= t / 2) & (np.abs(v) <= (w / 2) * (t / 2 - o * u) / t)


def _tri_table(name="3000_0", reflector=0, length=3000.0, t=30.0, w=42.38, coat=0.25, apex_only=False):
    """A table in the triangle's frame: x from the centroid (signed), |y|; uniform, or light only at x > 0."""
    ex = np.array([-t / 3, -5.0, 0.0, 5.0, 2 * t / 3])
    ey = np.linspace(0.0, w / 2, 5)
    ez = np.linspace(-length / 2, length / 2, 31)
    zc = 0.5 * (ez[1:] + ez[:-1]) + length / 2
    prob = np.ones((4, 4, 30)) * 0.0005 * np.exp(-zc / 4000.0)[None, None, :]
    if apex_only:
        prob[:2] = 0.0
    return O.TableModel(name, prob, ex, ey, ez, (t / 2 - coat, w / 2 - coat, length / 2), 4000.0, reflector,
                        fold_x=False, fold_y=True)


def _rect_table(name="3000_0", reflector=0, length=3000.0, t=30.0, w=42.38, coat=0.25):
    ex = np.linspace(0, t / 2, 5)
    ey = np.linspace(-w / 2, w / 2, 9)
    ez = np.linspace(-length / 2, length / 2, 31)
    zc = 0.5 * (ez[1:] + ez[:-1]) + length / 2
    prob = np.ones((4, 8, 30)) * 0.0005 * np.exp(-zc / 4000.0)[None, None, :]
    return O.TableModel(name, prob, ex, ey, ez, (t / 2 - coat, w / 2 - coat, length / 2), 4000.0, reflector)


def _native_ctx(counters, tri=True):
    ctx = _ctx(counters)
    mk = _tri_table if tri else _rect_table
    ctx.native_lookup_dir = "synthetic"
    ctx.native_tables = {"3000_0": mk(), "3000_1": mk("3000_1", 1)}
    return ctx


NATIVE = F.FomConfig(optics=O.OpticsConfig(table_mode="native"))


def test_prisms_interleave_and_fill_the_layer(counters):
    dg = M.build(TRI, counters)
    rect = M.build(M.Design(n_layers=4, thickness=30.0, width=42.38), counters)
    assert rect.orient is None and dg.orient is not None
    b = (dg.sector == 0) & (dg.module == 0) & (dg.layer == 0) & (dg.segment == 0)
    assert b.sum() == 32                                      # 2 x the stock 16 counters per module
    g = dg.center[b] @ dg.axes[0][1]
    assert np.allclose(np.diff(g), 42.38 / 2)                 # every half width, no gap
    assert np.array_equal(dg.orient[b], np.tile([1, -1], 16))
    assert dg.module_pitch[0] == pytest.approx(33 * 42.38 / 2 + 3.66)
    assert dg.triangle.all() and not rect.triangle.any()
    with pytest.raises(ValueError):
        M.to_crv_geometry(dg)
    with pytest.raises(ValueError):
        M.Design(profile="hexagon")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_clip_prisms_against_point_sampling(dtype):
    rng = np.random.default_rng(4)
    n = 3000
    t, w = 30.0, 42.38
    half = np.tile([t / 2, w / 2, 500.0], (n, 1)).astype(dtype)
    a = rng.uniform(-1, 1, (n, 3)) * half
    b = rng.uniform(-1, 1, (n, 3)) * half
    o = rng.choice([1, -1], n)
    a2, b2, keep = V.clip_prisms(a.astype(dtype), b.astype(dtype), half, o)
    s = np.linspace(0, 1, 2001)
    pts = a[:, None, :] + (b - a)[:, None, :] * s[None, :, None]
    ins = _inside(pts[..., 0], pts[..., 1], t, w, o[:, None])
    frac = ins.mean(1)
    clipped = np.where(keep, np.linalg.norm(b2 - a2, axis=1) / np.linalg.norm(b - a, axis=1), 0.0)
    tol = 2e-3 if dtype == np.float64 else 3e-3
    assert np.all(np.abs(clipped - frac) < tol)
    mid = 0.5 * (a2 + b2)[keep]
    assert _inside(mid[:, 0], mid[:, 1], t, w, o[keep]).all()
    z, _, zk = V.clip_prisms(a, b, half, np.zeros(n, int))       # orient 0 (rectangles): unchanged
    assert zk.all() and np.array_equal(z, a)


def test_a_layer_is_a_solid_slab(counters):
    """Vertical lines through the middle of sector A: about two prisms per layer, path per layer = thickness."""
    dg = M.build(TRI, counters)
    n = 400
    x = np.full(n, -1000.0)
    z = np.linspace(300.0, 500.0, n)                           # module 0 in every layer (stagger 42 mm per layer)
    o = np.stack([x, np.full(n, 6000.0), z], 1)
    d = np.tile([0.0, -1.0, 0.0], (n, 1))
    idx, pos = V.sector_crossings(dg, o, d)
    a = idx[dg.sector[idx[:, 1]] == 0]
    p = pos[dg.sector[idx[:, 1]] == 0]
    path = np.linalg.norm(p[:, 3:] - p[:, :3], axis=1)
    lay = dg.layer[a[:, 1]]
    tot = np.zeros((n, 4))
    cnt = np.zeros((n, 4), int)
    np.add.at(tot, (a[:, 0], lay), path)
    np.add.at(cnt, (a[:, 0], lay), 1)
    assert np.allclose(tot, 30.0, atol=1e-6) and set(np.unique(cnt)) <= {1, 2}


def test_native_pe_and_frame():
    t, w = 30.0, 42.38
    h = np.array([[t / 2, w / 2, 1500.0]])
    p = np.array([1000.0])
    tab = _tri_table()
    up_a, up_b = np.array([[-t / 2, 0.0, 0.0]]), np.array([[t / 2, 0.0, 0.0]])
    pe = O.expected_pe_native(up_a, up_b, h, p, tab, 30482.0, 1.4, (0, 1), np.array([1]))
    half = O.expected_pe_native(up_a * [0.5, 1, 1], up_b * [0.5, 1, 1], h, p, tab, 30482.0, 1.4, (0, 1),
                                np.array([1]))
    np.testing.assert_allclose(half, pe / 2, rtol=1e-12)          # uniform table: PE ~ path
    f18 = O.expected_pe_native(up_a, up_b, h, p, tab, 39794.0, 1.8, (0, 1), np.array([1]))
    np.testing.assert_allclose(f18, pe, rtol=1e-12)              # the stock-fiber factor is taken out of the yield
    # light only at table x > 0 (towards the apex): apex-up prism -> upper half; apex-down -> lower half
    ap = _tri_table(apex_only=True)
    top, bot = np.array([[0.0, 0.0, 0.0]]), np.array([[t / 2, 0.0, 0.0]])
    lo_a, lo_b = np.array([[-t / 2, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]])
    up_top = O.expected_pe_native(top, bot, h, p, ap, 30482.0, 1.4, (0,), np.array([1]))[0, 0]
    up_low = O.expected_pe_native(lo_a, lo_b, h, p, ap, 30482.0, 1.4, (0,), np.array([1]))[0, 0]
    dn_top = O.expected_pe_native(top, bot, h, p, ap, 30482.0, 1.4, (0,), np.array([-1]))[0, 0]
    dn_low = O.expected_pe_native(lo_a, lo_b, h, p, ap, 30482.0, 1.4, (0,), np.array([-1]))[0, 0]
    assert up_top > 0 and up_top == pytest.approx(dn_low, rel=1e-12)
    assert up_low == pytest.approx(3 / 8 * up_top) and dn_top == pytest.approx(3 / 8 * dn_low)   # 3 of 8 points
    with pytest.raises(ValueError, match="frame"):
        O.expected_pe_native(up_a, up_b, h, p, _rect_table(), 30482.0, 1.4, (0,), np.array([1]))
    with pytest.raises(ValueError, match="cross-section"):
        O.expected_pe_native(up_a, up_b, np.array([[12.0, w / 2, 1500.0]]), p, tab, 30482.0, 1.4, (0,),
                             np.array([1]))


def test_scaled_mode_refuses_triangles(counters):
    with pytest.raises(ValueError, match="native"):
        F.evaluate(TRI, _muons(500), _ctx(counters))
    with pytest.raises(ValueError, match="table_mode"):
        O.OpticsConfig(table_mode="other")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_evaluate_triangle_native(counters, dtype):
    mu = _muons()
    tri = F.evaluate(TRI, mu, _native_ctx(counters), NATIVE, dtype=dtype)
    rect = F.evaluate(M.Design(n_layers=4, thickness=30.0, width=42.38), mu, _native_ctx(counters, tri=False),
                      NATIVE, dtype=dtype)
    for r in (tri, rect):
        assert 0 <= r["inefficiency"] <= 1 and r["n_crossings"] > 0 and r["ly_margin"] > 0
        assert r["native_table_substitutions"] == {}
    assert tri["profile"] == "triangle" and tri["n_bars"] == pytest.approx(2 * rect["n_bars"], rel=0.1)
    # same scintillator slab and channel count per module: cost terms within a few % of the rectangles
    assert tri["cost_rel"]["scint_m3"] == pytest.approx(rect["cost_rel"]["scint_m3"], rel=0.05)
    assert tri["cost_rel"]["channels"] == pytest.approx(rect["cost_rel"]["channels"], rel=0.1)
    assert tri["cost_rel"]["fiber_m_mm2"] == pytest.approx(rect["cost_rel"]["fiber_m_mm2"], rel=0.1)
    assert tri["n_crossings"] > 1.6 * rect["n_crossings"]       # about two prisms per layer


def test_native_rect_and_nominal_use_their_tables(counters):
    """Native mode reads the design's own tables; the nominal design keeps the stock (scaled) tables, so a native
    evaluation of the nominal design with tables equal to the stock ones gives the scaled result."""
    mu = _muons(2000)

    def ctx14():                       # both sectors with 1.4 mm fibers (a native table holds its own fiber)
        c = _ctx(counters)
        c.sectors = dict(c.sectors, B=PH.SectorConfig("3000_1", 1, 30482.0))
        return c
    ctx = ctx14()
    ctx.native_lookup_dir = "synthetic"
    ctx.native_tables = {"3000_0": _table(), "3000_1": _table("3000_1", 1)}
    nat = F.evaluate(M.Design(), mu, ctx, F.FomConfig(optics=O.OpticsConfig(table_mode="native",
                                                                            native_model_scale=1.0)))
    sc = F.evaluate(M.Design(), mu, ctx14())
    assert nat["ly_margin"] == pytest.approx(sc["ly_margin"], rel=0.02)
    assert nat["inefficiency"] == pytest.approx(sc["inefficiency"], rel=0.05, abs=1e-4)
    with pytest.raises(ValueError, match="native_lookup_dir"):
        F.evaluate(M.Design(), mu, _ctx(counters), NATIVE)


def test_default_rect_is_unchanged(counters):
    """The rectangular default has no orient and the cost terms of the plain box formula."""
    dg = M.build(M.Design(), counters)
    assert dg.orient is None
    ct = M.cost_terms(dg, {"A": 0, "B": 1}, 2.7)
    assert ct["scint_m3"] == float(np.prod(2 * dg.halflen, axis=1).sum()) * 1e-9
    assert ct["channels"] == int(2 * (2 * (dg.sector == 0).sum() + (dg.sector == 1).sum()))
    assert math.isclose(F.evaluate(M.Design(), _muons(1000), _ctx(counters))["cost"], 1.0)


def test_kit_profile_param():
    from crvfastsim.design import kit_task as KT
    from crvfastsim.design import kit_uva as KU
    assert KT.PROFILES == M.PROFILES and "profile" in KT.PARAMS and KT.DEFAULTS["profile"] == ""
    assert KT.design_dict(["profile=triangle", "width=42.38"]) == {"profile": "triangle", "width": 42.38}
    p = {"task": "crv_design", "n_layers": 5.0}
    assert KU.validate(p)["profile"] == "" and KU.validate({**p, "profile": "rect"})["profile"] == "rect"
    for bad in ({"profile": "triangle"}, {"profile": "hexagon"},       # triangles need table_mode native
                {"profile": "triangle", "table_mode": "native"},       # ... and a counter that names a table set
                {"profile": "triangle", "table_mode": "native", "thickness": 25.0, "width": 42.38,
                 "fiber_diameter": 1.548}):
        with pytest.raises(ValueError):
            KU.validate({**p, **bad})
    tri = {**p, "profile": "triangle", "table_mode": "native", "thickness": 30.0, "width": 42.38,
           "fiber_diameter": 1.548, "interlock": 1.0}
    assert KU.validate(tri)["interlock"] == 1.0


def test_compare_points(counters, tmp_path):
    import json
    from crvfastsim.design.__main__ import main
    mu = _muons(1000)
    a = F.evaluate(M.Design(), mu, _ctx(counters))
    b = F.evaluate(TRI, mu, _native_ctx(counters), NATIVE)
    files = []
    for i, r in enumerate((a, b)):
        f = tmp_path / f"e{i}.json"
        f.write_text(json.dumps(r, default=float))
        files.append(str(f))
    out = tmp_path / "cmp.json"
    assert main(["compare", *files, "--labels", "rect", "tri", "--out", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert [r["label"] for r in rows] == ["rect", "tri"] and rows[0]["d_ineff_sigma"] == 0
    assert rows[1]["profile"] == "triangle" and rows[0]["ly_min_ratio_min"] == pytest.approx(1.0)


def test_interlocked_modules_close_the_edge_wedges(counters):
    """Interlocked prism modules: the pattern continues across module boundaries (pitch n w / 2 + gap L / t), so a
    vertical line crossing a module boundary sees the full thickness in every layer except within the slanted gap;
    without interlock the boundary has a wedge where the layer is thin."""
    t, w = 30.0, 42.38
    lock = M.Design(n_layers=4, thickness=t, width=w, profile="triangle", interlock=True)
    dg = M.build(lock, counters)
    gm = 3.66
    assert dg.module_pitch[0] == pytest.approx(32 * w / 2 + gm * math.hypot(w / 2, t) / t)
    o0 = dg.orient[(dg.sector == 0) & (dg.layer == 0) & (dg.segment == 0)]
    assert np.array_equal(o0, np.tile([1, -1], len(o0) // 2))
    a = (dg.sector == 0) & (dg.abs_sector.size > 0)
    ab = dg.abs_sector == 0
    span = 2 * dg.abs_halflen[ab, 1]
    assert np.allclose(span, 32 * w / 2)                          # absorber shares do not overlap
    assert a.any()

    def layer_paths(design, z):
        g = M.build(design, counters)
        n = len(z)
        o = np.stack([np.full(n, -1000.0), np.full(n, 6000.0), z], 1)
        idx, pos = V.sector_crossings(g, o, np.tile([0.0, -1.0, 0.0], (n, 1)))
        m = g.sector[idx[:, 1]] == 0
        tot = np.zeros((n, 4))
        np.add.at(tot, (idx[m, 0], g.layer[idx[m, 1]]), np.linalg.norm(pos[m, 3:] - pos[m, :3], axis=1))
        return g, tot
    open_ = M.Design(n_layers=4, thickness=t, width=w, profile="triangle")
    for des, want_thin in ((open_, True), (lock, False)):
        g, _ = layer_paths(des, np.array([0.0]))
        edge = g.module_pitch[0] - 21.19 - (0.0 if des.interlock else 0.0)    # layer 0 module boundary
        z = edge + np.linspace(-25.0, 25.0, 501)
        _, tot = layer_paths(des, z)
        thin = (tot[:, 0] < 0.2 * t).sum() * 0.1                  # mm of boundary with < 20 % of the thickness
        if want_thin:
            assert thin > 8.0
        else:
            assert thin < 5.0
    with pytest.raises(ValueError, match="interlock"):
        M.Design(interlock=True)


def test_interlocked_sector_chain(tmp_path):
    """Two closed-up sectors in a chain (A2 starts where A's stock extent ends): with interlocked prisms the pattern
    continues across the sector boundary (no thin zone in a layer); without interlock the boundary keeps the wedges."""
    from crvfastsim.design import layout as L
    ext = 3 * (16 * 51.34 + 7 * 0.2 + 3.66)
    text = COUNTERS.replace('{"A", "B"}', '{"A", "A2", "B"}') + "\n".join([
        "vector<double> crs.layerDirectionA2 = {0, 1, 0};", "vector<double> crs.gapDirectionA2 = {0, 0, 1};",
        "vector<double> crs.offsetDirectionA2 = {0, 0, -1};", "double crs.scintillatorBarLengthA2 = 3000;",
        "int crs.nModulesA2 = 3;", "int crs.nCountersPerModuleA2 = 16;",
        f"vector<double> crs.firstCounterA2 = {{0, 3000, {ext}}};", ""])
    assert L.sector_chains(L.G.parse_simpleconfig(text)) == {"A2": "A"}
    t, w = 30.0, 42.38
    for lock, want_thin in ((False, True), (True, False)):
        des = M.Design(n_layers=4, thickness=t, width=w, profile="triangle", interlock=lock)
        ct = L.counters_text(des, None, text, L.LayoutConfig(fillers=False))
        g = L.build(des, ct, None, L.LayoutConfig(fillers=False))
        s0, s1 = g.sector_names.index("A"), g.sector_names.index("A2")
        za = g.center[(g.sector == s0) & (g.layer == 0)] @ g.axes[s0][1]
        zb = g.center[(g.sector == s1) & (g.layer == 0)] @ g.axes[s1][1]
        edge = 0.5 * (za.max() + zb.min())
        z = edge + np.linspace(-30.0, 30.0, 601)
        n = len(z)
        o = np.stack([np.full(n, -1000.0), np.full(n, 6000.0), z], 1)
        idx, pos = V.sector_crossings(g, o, np.tile([0.0, -1.0, 0.0], (n, 1)))
        m = np.isin(g.sector[idx[:, 1]], [s0, s1]) & (g.layer[idx[:, 1]] == 0)
        tot = np.zeros(n)
        np.add.at(tot, idx[m, 0], np.linalg.norm(pos[m, 3:] - pos[m, :3], axis=1))
        thin = (tot < 0.2 * t).sum() * 0.1
        assert (thin > 8.0) if want_thin else (thin < 5.0), (lock, thin)


def test_prism_finder_positions(counters):
    """The finder's layer position for prisms: PE-weighted over the crossed prisms (default) passes at least as many
    slope tests as the stock most-lit counter; rectangles do not depend on it."""
    mu = _muons(3000)
    w = F.evaluate(TRI, mu, _native_ctx(counters), NATIVE)
    m = F.evaluate(TRI, mu, _native_ctx(counters), F.FomConfig(optics=NATIVE.optics, prism_finder_positions="most_lit"))
    assert w["inefficiency"] <= m["inefficiency"] + 1e-12
    rect = M.Design(n_layers=4, thickness=30.0, width=42.38)
    a = F.evaluate(rect, mu, _native_ctx(counters, tri=False), NATIVE)
    b = F.evaluate(rect, mu, _native_ctx(counters, tri=False),
                   F.FomConfig(optics=NATIVE.optics, prism_finder_positions="most_lit"))
    assert a["inefficiency"] == b["inefficiency"]
