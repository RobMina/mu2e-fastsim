"""crvfastsim.design.below: material between the MSC plane and the bars as replica tracks of the affected muons
(FomConfig.below). Synthetic counters file, lookup tables and a slab world only."""
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mu2efastsim import eloss, materials                                 # noqa: E402
from crvfastsim.design import below as BL                                # noqa: E402
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import swap as S                                  # noqa: E402
from crvfastsim.design import veto as V                                  # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402

DTYPES = [np.float64, np.float32]


@pytest.fixture(autouse=True)
def _fresh_below_caches():
    """No BelowWorld or StepTransport kept by one test reaches another (below_world / device_transport reuse)."""
    BL._WORLDS.clear(), BL._TRANSPORTS.clear()
    yield
    BL._WORLDS.clear(), BL._TRANSPORTS.clear()


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


class SlabWorld(BL.BelowWorld):
    """One horizontal slab y in [ya, yb] of one material, in place of a GDML world."""

    def __init__(self, ya, yb, mat=materials.CONCRETE_MARS):
        self.ya, self.yb, self.name = ya, yb, mat.name
        self.n_pieces, self.pieces, self.tubes = 1, None, []
        self.mats = [mat.name]
        self.material = {mat.name: mat}
        self.substituted, self.from_gdml = [], []
        self.x0 = {mat.name: eloss.radiation_length_mm(mat)}
        self._range = {}

    def column(self, o, d, t, moments=False):
        o, d = np.asarray(o, float), np.asarray(d, float)
        t = np.asarray(t, float) * np.ones(len(o))
        with np.errstate(divide="ignore", invalid="ignore"):
            sa, sb = (self.ya - o[:, 1]) / d[:, 1], (self.yb - o[:, 1]) / d[:, 1]
        inside = (o[:, 1] >= self.ya) & (o[:, 1] <= self.yb)
        a = np.where(d[:, 1] == 0, np.where(inside, 0.0, np.inf), np.minimum(sa, sb))
        b = np.where(d[:, 1] == 0, np.where(inside, np.inf, -np.inf), np.maximum(sa, sb))
        lo, hi = np.maximum(a, 0.0), np.minimum(b, t)
        ok = hi > lo
        lo, hi = np.where(ok, lo, 0.0), np.where(ok, hi, 0.0)
        ln = hi - lo
        if not ok.any():
            return {}
        if not moments:
            return {self.name: ln}
        return {self.name: (ln, (hi ** 2 - lo ** 2) / 2, (hi ** 3 - lo ** 3) / 3)}


def _straight(mu, aff, R=3):
    """Replicas that are the muons' own straight lines (one unbounded segment each)."""
    aff = np.asarray(aff, np.int64)
    k = len(aff)
    return BL.Replicas(len(mu["p"]), R, aff, np.arange(k * R), np.repeat(mu["origin"][aff], R, 0),
                       np.repeat(mu["direction"][aff], R, 0), np.full(k * R, 1e9), np.repeat(mu["p"][aff], R),
                       np.zeros(k * R))


def _with(mu, rp):
    out = dict(mu)
    out["below"] = rp
    return out


def test_no_replicas_is_the_straight_view():
    mu = _muons(50)
    assert BL.track_view(mu).straight
    assert BL.track_view(_with(mu, _straight(mu, []))).straight
    tv = BL.track_view(_with(mu, _straight(mu, [3, 7])))
    assert not tv.straight and tv.n == 50 and tv.n_rep == 50 + 6
    np.testing.assert_allclose(np.bincount(tv.rep_muon, weights=tv.rep_w), 1.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_straight_replicas_reproduce_the_straight_score(counters, dtype):
    mu = _muons(3000)
    ctx = _ctx(counters)
    a = F.evaluate(M.Design(), mu, ctx, F.FomConfig(), dtype=dtype)
    b = F.evaluate(M.Design(), _with(mu, _straight(mu, np.arange(0, 3000, 3))), ctx, F.FomConfig(), dtype=dtype)
    assert a["inefficiency"] > 0
    rel = 1e-9 if dtype == np.float64 else 1e-6     # replicas score on the device backend: float32 to rounding
    for k in ("inefficiency", "inefficiency_covered", "uncovered_fraction", "stopped_fraction"):
        assert b[k] == pytest.approx(a[k], rel=rel, abs=1e-12), k
    for nm in a["inefficiency_sector"]:
        assert b["inefficiency_sector"][nm] == pytest.approx(a["inefficiency_sector"][nm], rel=rel, abs=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_straight_replicas_reproduce_the_swap_score(counters, dtype):
    mu = _muons(3000)
    ctx = _ctx(counters)
    cfg = F.FomConfig()
    sw = {("A", 1): S.Replacement(counters=32)}
    a = S.evaluate(sw, mu, ctx, cfg, dtype, nom=S.nominal(mu, ctx, cfg, dtype))
    mb = _with(mu, _straight(mu, np.arange(1, 3000, 4)))
    b = S.evaluate(sw, mb, ctx, cfg, dtype, nom=S.nominal(mb, ctx, cfg, dtype))
    for k in ("inefficiency", "inefficiency_stock", "delta_inefficiency", "stopped_fraction"):
        assert b[k] == pytest.approx(a[k], rel=1e-9, abs=1e-12), k
    assert b["n_affected"] >= a["n_affected"]


@pytest.mark.parametrize("dtype", DTYPES)
def test_replica_subset_rescore_equals_full_with_the_time_window(counters, dtype):
    """Distinct replica lines with the time window on: the swap's affected-subset rescore reproduces the full one, so
    the keyed samples follow each replica line (sub_rep), not its position in the batch."""
    mu = _muons(3000)
    ctx = _ctx(counters)
    rp = _straight(mu, np.arange(1, 3000, 4))
    d = rp.direction + np.random.default_rng(7).normal(0.0, 0.01, rp.direction.shape)
    rp.direction = d / np.linalg.norm(d, axis=1, keepdims=True)
    mb = _with(mu, rp)
    tw = V.TimeWindowConfig(sigma0=3.0, sigma0_chain=3.0, windows=(("A", 0.5), ("B", 0.5)))
    cfg = F.FomConfig(finder_cuts=False, time_window=tw)
    nom = S.nominal(mb, ctx, cfg, dtype)
    sw = {("A", 1): S.Replacement(n_layers=8, stack="split", coincidence_layers=6)}
    a = S.evaluate(sw, mb, ctx, cfg, dtype, nom=nom)
    b = S.evaluate(sw, mb, ctx, cfg, dtype, nom=nom, full=True)
    assert 0 < a["n_affected"] < b["n_affected"]
    for k in ("inefficiency", "delta_inefficiency"):
        assert a[k] == pytest.approx(b[k], rel=1e-12, abs=1e-15), k

def test_cut_replicas_stop_and_weigh(counters):
    """A replica that ends before the CE-like region stops its muon's share (its line enters the region)."""
    dg0 = M.build(M.Design(), counters)
    o = np.array([[F.PROXY["x"], 6000.0, 8000.0]] * 3)
    d = np.array([[0.0, -1.0, 0.0]] * 3)
    mu = dict(origin=o, direction=d, p=np.full(3, 2000.0))
    rp = _straight(mu, [0, 1], R=2)
    rp.length[:2] = 100.0                     # muon 0: both replicas end 100 mm below the plane
    rp.length[2] = 100.0                      # muon 1: one of two
    tv = BL.track_view(_with(mu, rp))
    idx, pos = BL.crossings(dg0, tv, np.float64)
    for stack in (True, False):
        rc = BL.stack_reach(dg0, tv, idx, pos, stack=stack)
        _, lw = BL.per_muon(rc, np.zeros(rc.n_rep))
        np.testing.assert_allclose(lw, [0.0, 0.5, 1.0])


def _vertical_A(counters, ke):
    """Muons straight down through sector A (4 layers along +y) with kinetic energies ke [MeV]."""
    from mu2efastsim import eloss as E
    dg = M.build(M.Design(), counters)
    ke = np.asarray(ke, float)
    o = np.tile([-500.0, 6000.0, 1000.0], (len(ke), 1))
    d = np.tile([0.0, -1.0, 0.0], (len(ke), 1))
    mu = dict(origin=o, direction=d, p=np.sqrt((ke + E.MMU) ** 2 - E.MMU ** 2))
    tv = BL.track_view(mu)
    idx, pos = BL.crossings(dg, tv, np.float64)
    a = dg.sector[idx[:, 1]] == 0
    return dg, mu, tv, idx[a], pos[a]


def _reached_layers(dg, rc, idx):
    """Expected number of distinct layers reached per muon."""
    out = np.zeros(rc.n)
    for r in range(rc.n_rep):
        rows = rc.uniq[rc.rows[rc.rep == r]]
        out[rc.rep_muon[r]] += rc.rep_w[r] * len(np.unique(dg.layer[idx[rows, 1]]))
    return out


def test_module_sheets_follow_offline(counters):
    dg = M.build(M.Design(), counters)
    sec, cen, hl = BL.module_sheets(dg)
    assert len(sec) == 2 * (3 + 2)                          # two sheets per module, sectors A (3) and B (2)
    a = np.flatnonzero(sec == 0)
    loc = cen[a] @ dg.axes[0].T
    bars = np.flatnonzero(dg.sector == 0)
    n_bars = dg.center[bars] @ dg.axes[0].T
    lo0 = (n_bars[:, 0] - dg.halflen[bars, 0]).min()
    hi3 = (n_bars[:, 0] + dg.halflen[bars, 0]).max()
    thick = np.sort(np.unique(np.round(2 * hl[a, 0], 3)))
    np.testing.assert_allclose(thick, [BL.SHEET_THIN_MM, BL.SHEET_STRONGBACK_MM])
    sb = a[np.isclose(2 * hl[a, 0], BL.SHEET_STRONGBACK_MM)]
    np.testing.assert_allclose((cen[sb] @ dg.axes[0].T)[:, 0], lo0 - BL.SHEET_STRONGBACK_MM / 2)
    th = a[np.isclose(2 * hl[a, 0], BL.SHEET_THIN_MM)]
    np.testing.assert_allclose((cen[th] @ dg.axes[0].T)[:, 0], hi3 + BL.SHEET_THIN_MM / 2)


def test_range_tables_invert():
    tabs = BL._tables([materials.POLYSTYRENE, materials.get("G4_Al"), materials.CONCRETE_MARS])
    rt = BL._RangeTables(tabs)
    T = np.array([1.0, 10.0, 100.0, 1000.0, 5000.0, 20.0, 30.0, 300.0, 7.0])   # Bethe: no rise below ~3 MeV in Al
    c = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    np.testing.assert_allclose(rt.energy(rt.range(T, c), c), T, rtol=1e-6)
    assert np.all(np.diff(rt.rg, axis=1) >= 0)


def test_in_module_range_out(counters):
    """A slow muon stops inside the module: it reaches fewer layers, the more slowly the fewer, weights sum to 1;
    a fast one reaches all four at weight 1."""
    ke = np.r_[5000.0, np.linspace(3.0, 90.0, 88)]
    dg, mu, tv, idx, pos = _vertical_A(counters, ke)
    rc = BL.stack_reach(dg, tv, idx, pos)
    np.testing.assert_allclose(np.bincount(rc.rep_muon, weights=rc.rep_w, minlength=rc.n), 1.0, atol=1e-12)
    nl = _reached_layers(dg, rc, idx)
    assert nl[0] == pytest.approx(4.0)
    assert np.all(np.diff(nl[1:]) >= -1e-9) and nl[1] < 1.0 and nl[-1] == pytest.approx(4.0)
    assert 0 < (np.abs(nl[1:] - np.round(nl[1:])) > 1e-3).sum()   # straggling: some muons split between layer sets
    _, lw = BL.per_muon(rc, np.zeros(rc.n_rep))
    # lines that miss the region stop when they stop in the stack
    assert lw[0] == 1.0 and lw[1] == 0.0 and lw[-1] == 1.0
    # light: the stopping bar's path is cut, |p| falls through the stack
    fast = rc.rep[rc.rows] == 0
    assert np.all(rc.p[rc.rows[fast]] > 4000.0)
    # the mean model is veto.stack_range
    old = BL.stack_reach(dg, tv, idx, pos, model="mean")
    keep, stopped = V.stack_range(dg, mu["origin"], mu["direction"], mu["p"], idx, pos,
                                  F.proxy_entry_t(mu["origin"], mu["direction"]))
    np.testing.assert_array_equal(old.uniq, np.flatnonzero(keep))
    np.testing.assert_array_equal(old.stopped, stopped)
    assert _reached_layers(dg, old, idx)[5] >= nl[5]        # no sheets, no dE/dx rise: the mean model goes deeper


def test_world_path_slows_and_stops(counters):
    """Concrete on the straight line before the module (mode range): fewer layers for a slow muon, none when it ranges
    out in the concrete, unchanged for a fast one."""
    ke = np.array([5000.0, 80.0, 80.0, 30.0])
    dg, mu, tv, idx, pos = _vertical_A(counters, ke)
    wp = BL.WorldPath(4, ("CONCRETE_MARS",), np.array([1, 2, 3]), np.full(3, 1000.0, np.float32),
                      np.array([100.0, 100.0, 1000.0], np.float32), np.zeros(3, np.int16))
    tw = BL.track_view(dict(mu, world=wp.subset(np.arange(4))))
    assert tw.world is not None
    r0 = BL.stack_reach(dg, tv, idx, pos)
    r1 = BL.stack_reach(dg, tw, idx, pos)
    n0, n1 = _reached_layers(dg, r0, idx), _reached_layers(dg, r1, idx)
    assert n1[0] == pytest.approx(4.0) and n0[0] == pytest.approx(4.0)
    assert n1[1] < n0[1] and n1[3] == 0.0
    assert BL.WorldPath.subset(wp, np.array([3, 1])).muon.tolist() == [0, 1]


GDML_MATS = """<gdml><materials>
    <element name="H0x1"><atom value="1.008"/></element>
    <material name="BoratedPE0x3e2cc90" state="solid">
      <T unit="K" value="293.15"/>
      <MEE unit="eV" value="57.3188495114806"/>
      <D unit="g/cm3" value="0.95"/>
      <fraction n="0.13566" ref="H0x3e07dd0"/>
      <fraction n="0.81434" ref="C0x3e080f0"/>
      <fraction n="0.05" ref="B0x3e17340"/>
    </material>
    <material name="Mix0x2" state="solid">
      <MEE unit="eV" value="100"/>
      <D unit="g/cm3" value="2.0"/>
      <fraction n="0.5" ref="BoratedPE0x3e2cc90"/>
      <fraction n="0.5" ref="Fe0x9"/>
    </material>
    <material name="Odd0x3" state="solid">
      <MEE unit="eV" value="100"/>
      <D unit="g/cm3" value="2.0"/>
      <fraction n="1" ref="Unobtainium0x9"/>
    </material>
</materials></gdml>
"""


def test_unknown_materials_come_from_the_gdml(counters, tmp_path):
    """A world material without fastsim constants is built from its GDML block (density, I, fractions; material refs
    expanded); concrete only when the block cannot be built; the definitions travel with the WorldPath."""
    g = tmp_path / "w.gdml"
    g.write_text(GDML_MATS)
    pe = BL.gdml_material(str(g), "BoratedPE")
    assert pe.rho == 0.95 and pe.I_eV == pytest.approx(57.3188495114806)
    assert pe.fractions == pytest.approx({"H": 0.13566, "C": 0.81434, "B": 0.05})
    mix = BL.gdml_material(str(g), "Mix")
    assert mix.fractions["Fe"] == pytest.approx(0.5) and mix.fractions["C"] == pytest.approx(0.40717)
    got, conc = BL.resolve_materials(str(g), ["G4_Al", "BoratedPE", "Odd", "Missing"])
    assert got["G4_Al"] is materials.get("G4_Al") and got["BoratedPE"].rho == 0.95
    assert conc == ["Missing", "Odd"] and got["Odd"] is materials.CONCRETE_MARS
    # same areal path: 300 mm of PE (0.95) slows a 120 MeV muon less than 300 mm of concrete (2.35)
    defs = '[["BoratedPE", 0.95, 57.3188495114806, {"H": 0.13566, "C": 0.81434, "B": 0.05}]]'
    ke = np.array([120.0, 120.0])
    dg, mu, tv, idx, pos = _vertical_A(counters, ke)
    reach = []
    for name, d in (("BoratedPE", defs), ("CONCRETE_MARS", "[]")):
        wp = BL.WorldPath(2, (name,), np.array([0, 1]), np.full(2, 1000.0, np.float32), np.full(2, 300.0, np.float32),
                          np.zeros(2, np.int16), d)
        wp.save(tmp_path / "wp.npz")
        wp = BL.WorldPath.load(tmp_path / "wp.npz")
        assert wp.materials()[0].rho == (0.95 if name == "BoratedPE" else materials.CONCRETE_MARS.rho)
        reach.append(_reached_layers(dg, BL.stack_reach(dg, BL.track_view(dict(mu, world=wp)), idx, pos), idx)[0])
    assert reach[0] > reach[1]


@pytest.mark.parametrize("dtype", DTYPES)
def test_stack_models_agree_for_fast_muons(counters, dtype):
    mu = _muons(3000)
    ctx = _ctx(counters)
    a = F.evaluate(M.Design(), mu, ctx, F.FomConfig(stack_model="mean"), dtype=dtype)
    b = F.evaluate(M.Design(), mu, ctx, F.FomConfig(), dtype=dtype)
    assert a["stopped_fraction"] == b["stopped_fraction"] == 0.0
    assert b["inefficiency"] == pytest.approx(a["inefficiency"], rel=0.05)


def test_subset_keeps_each_muons_replicas():
    mu = _muons(40)
    rp = _straight(mu, [2, 5, 11, 30], R=2)
    rp.length[:] = np.arange(len(rp.length)) + 1.0
    sel = np.array([30, 5, 6])
    sub = rp.subset(sel)
    assert sub.n == 3 and list(sub.aff) == [0, 1]
    np.testing.assert_array_equal(sub.length, [7.0, 8.0, 3.0, 4.0])
    np.testing.assert_array_equal(sub.seg_rep, [0, 1, 2, 3])


def test_save_load_roundtrip(tmp_path):
    mu = _muons(20)
    rp = _straight(mu, [1, 4])
    rp.save(tmp_path / "r.npz")
    q = BL.Replicas.load(tmp_path / "r.npz")
    for f in dataclasses.fields(rp):
        np.testing.assert_array_equal(getattr(q, f.name), getattr(rp, f.name))


def _vertical(n, p, x=0.0):
    o = np.tile([x, 0.0, 0.0], (n, 1))
    d = np.tile([0.0, -1.0, 0.0], (n, 1))
    return o, d, np.full(n, float(p))


def test_transport_ranges_out_at_the_csda_range():
    bw = SlabWorld(-3000.0, -1000.0)
    o, d, p = _vertical(400, 300.0)
    lo, hi = np.array([-5000.0, -4000.0, -5000.0]), np.array([5000.0, 1.0, 5000.0])
    rng = np.random.default_rng(3)
    seg, dist, pc, stopped = BL.transport_replicas(rng, bw, o, d, p, lo, hi, step=200.0)
    assert stopped.all()
    r = bw.range_mm(bw.name, np.array([300.0]))[0]
    depth = dist - 1000.0 - 0.0                # the slab starts 1 m down; air loss above it is tiny at this |p|
    assert np.mean(depth) == pytest.approx(r, rel=0.03)
    assert 0.01 < np.std(depth) / np.mean(depth) < 0.08     # straggled (RANGE_STRAGGLE 3.3 % plus the slab steps)
    # each replica's segments are contiguous in path
    for k in range(0, 400, 97):
        s = np.flatnonzero(seg[0] == k)
        np.testing.assert_allclose(seg[5][s][1:], (seg[5] + seg[3])[s][:-1], atol=1e-6)


def test_transport_scatters_as_highland():
    bw = SlabWorld(-1500.0, -1000.0)
    o, d, p = _vertical(4000, 5000.0)
    lo, hi = np.array([-5000.0, -2000.0, -5000.0]), np.array([5000.0, 1.0, 5000.0])
    seg, dist, pc, stopped = BL.transport_replicas(np.random.default_rng(4), bw, o, d, p, lo, hi, step=600.0)
    assert not stopped.any()
    last = np.r_[seg[0][1:] != seg[0][:-1], True]
    dx = seg[2][last][:, 0]
    x = 500.0 / bw.x0[bw.name]
    th0 = 13.6 / 5000.0 * np.sqrt(x) * (1 + 0.038 * np.log(x))
    assert np.std(dx) == pytest.approx(th0, rel=0.1)
    assert np.mean(pc) < 5000.0                 # it lost energy in the slab


def test_affected_only_where_material_is_met():
    bw = SlabWorld(-1500.0, -1000.0)
    o = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    d = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])             # down through the slab; sideways above it
    lo, hi = np.array([-5000.0, -2000.0, -5000.0]), np.array([5000.0, 1.0, 5000.0])
    aff = BL.affected(bw, o, d, np.array([3000.0, 3000.0]), lo, hi, 0.02, 2.0)
    np.testing.assert_array_equal(aff, [True, False])


# ---------------------------------------------------------------------------------------------------------------------
# crossings backend "jax" (segments_jax): the rows of the numpy path

def _scattered(counters, n=600, seed=11):
    """Muons scattered in a concrete slab above the counters (several segments per replica): (dg, muons with
    'below', their track view)."""
    mu = _muons(n)
    bw = SlabWorld(4000.0, 5000.0)                              # 1 m of concrete between the start and the bars
    dg = M.build(M.Design(), counters)
    lo, hi = BL.bars_box(dg, 1000.0)
    R = 3
    o, d, p = (np.repeat(mu[k], R, 0) for k in ("origin", "direction", "p"))
    seg, _, _, _ = BL.transport_replicas(np.random.default_rng(seed), bw, o, d, p, lo, hi, step=250.0)
    mb = _with(mu, BL.Replicas(n, R, np.arange(n), *seg))
    return dg, mb, BL.track_view(mb)


def _rows(idx, pos):
    o = np.lexsort((idx[:, 1], idx[:, 0]))
    return idx[o], pos[o]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("design", ["rect", "tri"])
def test_jax_crossings_are_the_numpy_rows(counters, dtype, design):
    pytest.importorskip("jax")
    from crvfastsim.design import segments_jax as SJ
    des = M.Design() if design == "rect" else M.Design(n_layers=4, thickness=30.0, width=42.38, profile="triangle")
    dg = M.build(des, counters)
    mu = _muons(3000)
    a = V.sector_crossings(dg, mu["origin"], mu["direction"], dtype)
    b = SJ.sector_crossings(dg, mu["origin"], mu["direction"], dtype=dtype)
    assert len(a[0]) > 1000
    np.testing.assert_array_equal(a[0], b[0])                  # same rows in the same order
    np.testing.assert_array_equal(a[1], b[1])
    assert b[1].dtype == np.dtype(dtype)
    # forced overflow: the lines with more candidates than the capacity go to the numpy path
    c = SJ.sector_crossings(dg, mu["origin"], mu["direction"], dtype=dtype, capacity=1)
    np.testing.assert_array_equal(_rows(*a)[0], _rows(*c)[0])
    np.testing.assert_array_equal(_rows(*a)[1], _rows(*c)[1])


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_crossings_of_replica_segments(counters, dtype):
    pytest.importorskip("jax")
    dg, _, tv = _scattered(counters)
    assert not tv.straight and len(tv.t0) > tv.n_rep           # several segments per replica
    a = BL.crossings(dg, tv, dtype, "numpy")
    b = BL.crossings(dg, tv, dtype, "jax")
    c = BL.crossings(dg, tv, dtype)                             # default "auto": jax on replica segments
    np.testing.assert_array_equal(b[0], c[0])
    assert len(a[0]) > 500
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    with pytest.raises(ValueError):
        BL.crossings(dg, tv, dtype, "cuda")


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_backend_scores_the_same(counters, dtype):
    pytest.importorskip("jax")
    _, mb, _ = _scattered(counters, n=400)
    mu = {k: mb[k] for k in ("origin", "direction", "p")}
    ctx = _ctx(counters)
    for m in (mu, mb):                                          # straight lines, then the scattered replicas
        a = F.evaluate(M.Design(), m, ctx, F.FomConfig(crossings_backend="numpy"), dtype=dtype)
        for be in ("jax", "auto", "device"):
            b = F.evaluate(M.Design(), m, ctx, F.FomConfig(crossings_backend=be), dtype=dtype)
            exact = be == "jax" or m is mu                      # device (auto on replicas): values to rounding
            rel = 1e-9 if dtype == np.float64 else 1e-6
            for k in ("inefficiency", "inefficiency_covered", "uncovered_fraction", "stopped_fraction", "n_crossings"):
                if exact or k == "n_crossings":
                    assert b[k] == a[k], (be, k)
                else:
                    assert b[k] == pytest.approx(a[k], rel=rel, abs=1e-12), (be, k)
        if m is mb:                                             # a design with no absorbers (and so no sheets)
            bare = M.Design(absorber=0.0)
            a = F.evaluate(bare, m, ctx, F.FomConfig(crossings_backend="jax"), dtype=dtype)
            b = F.evaluate(bare, m, ctx, F.FomConfig(crossings_backend="device"), dtype=dtype)
            assert b["n_crossings"] == a["n_crossings"]
            assert b["inefficiency"] == pytest.approx(a["inefficiency"], rel=rel, abs=1e-12)


def _window_rows(ab, tv):
    """veto._paths rows (track, box, t_in, t_out) whose entry lies in the track's window, as stack_reach keeps them."""
    sa = ab[:, 0].astype(np.int64)
    ok = (ab[:, 2] >= tv.t0[sa]) & (ab[:, 2] < tv.t1[sa]) & (ab[:, 3] > ab[:, 2])
    return ab[ok]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("view", ["straight", "replicas"])
def test_jax_box_paths_are_the_numpy_rows(counters, dtype, view):
    """segments_jax.box_paths: veto._paths' rows in each segment's window (absorbers and module sheets), the same values
    in the same order, also when every line overflows the candidate capacity."""
    pytest.importorskip("jax")
    from crvfastsim.design import segments_jax as SJ
    _, mb, tv = _scattered(counters)
    if view == "straight":
        tv = BL.track_view({k: mb[k] for k in ("origin", "direction", "p")})
    dg = M.build(M.Design(absorber=20.0), counters)               # absorbers between the layers
    assert len(dg.abs_sector)
    o, d = np.asarray(tv.origin, np.float64), np.asarray(tv.direction, np.float64)
    sets = [BL.module_sheets(dg), (dg.abs_sector, dg.abs_center, dg.abs_halflen)]
    n_rows = 0
    for bs, bc, bh in sets:
        a = _window_rows(V._paths(dg.axes, bs, bc, bh, o, d), tv)
        for cap in (SJ.CAPACITY, 1):
            b = _window_rows(SJ.box_paths(dg.axes, bs, bc, bh, o, d, tv.t0, tv.t1, dtype, capacity=cap), tv)
            np.testing.assert_array_equal(a, b)
        n_rows += len(a)
    assert n_rows > 200


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_stack_reach_is_the_numpy_reach(counters, dtype):
    """stack_reach with the absorber and sheet crossings on the device: every field of the Reach as with numpy."""
    pytest.importorskip("jax")
    dg, _, tv = _scattered(counters)
    idx, pos = BL.crossings(dg, tv, dtype, "numpy")
    assert len(dg.abs_sector) and len(BL.module_sheets(dg)[0])   # absorbers and sheets for box_paths to cross
    for stack in (True, False):
        a = BL.stack_reach(dg, tv, idx, pos, stack=stack)
        if stack:                                               # the stack material splits and stops sub-tracks
            assert not a.identity and a.stopped.any()
        for be in ("jax", "auto"):
            b = BL.stack_reach(dg, tv, idx, pos, stack=stack, backend=be, dtype=dtype)
            for f in dataclasses.fields(BL.Reach):
                va, vb = getattr(a, f.name), getattr(b, f.name)
                if isinstance(va, np.ndarray):
                    np.testing.assert_array_equal(va, vb, err_msg=f"{be} {f.name}")
                else:
                    assert va == vb, (be, f.name)
    with pytest.raises(ValueError):
        BL.stack_reach(dg, tv, idx, pos, stack=False, backend="cuda")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("design", ["rect", "tri"])
def test_device_crossings_reach_is_the_jax_reach(counters, dtype, design, monkeypatch):
    """crossings_reach "device" (stack_jax: crossings, absorbers, sheets and the range-out in one device call): the
    bar rows and every Reach field of the "jax" path (crossings, then stack_reach), integers equal, values to
    rounding; also after capacity overflows (the call repeated with larger capacities)."""
    pytest.importorskip("jax")
    from crvfastsim.design import stack_jax as SX
    des = M.Design(absorber=20.0) if design == "rect" else \
        M.Design(n_layers=4, thickness=30.0, width=42.38, profile="triangle", absorber=20.0)
    _, mb, tv = _scattered(counters)
    dg = M.build(des, counters)
    a_idx, a_pos, a = BL.crossings_reach(dg, tv, dtype, backend="jax")
    assert len(a_idx) > 500 and not a.identity and a.stopped.any()
    # float32: local coordinates to ~1e-2 mm (the prism clip of a grazing row amplifies an ulp of its inputs)
    tol = dict(rtol=1e-10, atol=1e-9) if dtype == np.float64 else dict(rtol=1e-5, atol=1e-2)
    for small in (False, True):
        if small:                                       # every capacity overflows at first: per pair, pairs, rows
            monkeypatch.setattr(SX, "CHUNK", 16)
            monkeypatch.setattr(SX, "_CAPS", {})
            monkeypatch.setattr(SX, "_caps", lambda kind, n: (1, 16, 16))
        b_idx, b_pos, b = BL.crossings_reach(dg, tv, dtype, backend="device")
        if small:                                       # the reruns grew every bar capacity, and the boxes'
            assert all(c > f for c, f in zip(SX._CAPS["bars"], (1, 16, 16)))
            assert any(c > f for c, f in zip(SX._CAPS["boxes"], (1, 16, 16)))
        np.testing.assert_array_equal(a_idx, b_idx)
        assert b_pos.dtype == np.dtype(dtype)
        np.testing.assert_allclose(a_pos, b_pos, **tol)
        for f in dataclasses.fields(BL.Reach):
            va, vb = getattr(a, f.name), getattr(b, f.name)
            if isinstance(va, np.ndarray) and va.dtype.kind == "f":
                np.testing.assert_allclose(va, vb, rtol=1e-9, atol=1e-9 if dtype == np.float64 else 1e-2,
                                           err_msg=f.name)
            elif isinstance(va, np.ndarray):
                np.testing.assert_array_equal(va, vb, err_msg=f.name)
            else:
                assert va == vb, f.name
    # straight lines and stack off: the two calls
    st = BL.track_view({k: mb[k] for k in ("origin", "direction", "p")})
    for kw, view in ((dict(), st), (dict(stack=False), tv)):
        c = BL.crossings_reach(dg, view, dtype, backend="device", **kw)
        d = BL.crossings_reach(dg, view, dtype, backend="jax", **kw)
        np.testing.assert_array_equal(c[0], d[0])
        np.testing.assert_array_equal(c[2].uniq, d[2].uniq)
    with pytest.raises(ValueError):
        BL.crossings_reach(dg, tv, dtype, backend="cuda")


def test_replicas_are_the_default_below_model(tmp_path):
    g = tmp_path / "w.gdml"
    g.write_text("<gdml/>")
    c = BL.config(str(g))
    assert (c.mode, c.replicas, c.tubes, c.affect) == ("replicas", BL.REPLICAS, False, "material")
    assert BL.config(str(g), 0).mode == "range"


@pytest.mark.parametrize("dtype", DTYPES)
def test_jax_time_window_on_replicas(counters, dtype):
    """The scattered replicas with the finder's time window: backend jax (the default) equals numpy up to float
    rounding."""
    pytest.importorskip("jax")
    from crvfastsim.design import veto as V
    _, mb, _ = _scattered(counters, n=400)
    ctx = _ctx(counters)
    tw = V.TimeWindowConfig(sigma0=3.0, sigma0_chain=3.0, windows=(("A", 2.0), ("B", 2.0)))
    a = F.evaluate(M.Design(), mb, ctx, F.FomConfig(time_window=tw, time_window_backend="numpy", p_miss_backend="numpy"),
                   dtype=dtype)
    b = F.evaluate(M.Design(), mb, ctx, F.FomConfig(time_window=tw, p_miss_backend="numpy"), dtype=dtype)
    assert b["inefficiency"] == pytest.approx(a["inefficiency"], rel=1e-12)
    assert b["n_crossings"] == a["n_crossings"]


def _half_scattered(counters, n=300, seed=5):
    """Muons whose first half has scattered replicas (several segments each) and whose second half stays straight
    lines: blocks of the second half have no affected muons, yet are scored in the sample's replica view."""
    mu = _muons(n, seed=seed)
    bw = SlabWorld(4000.0, 5000.0)
    dg = M.build(M.Design(), counters)
    lo, hi = BL.bars_box(dg, 1000.0)
    R, aff = 3, np.arange(n // 2)
    o, d, p = (np.repeat(mu[k][aff], R, 0) for k in ("origin", "direction", "p"))
    seg, _, _, _ = BL.transport_replicas(np.random.default_rng(seed), bw, o, d, p, lo, hi, step=250.0)
    return mu, _with(mu, BL.Replicas(n, R, aff, *seg))


def test_blocks_of_a_replica_sample_keep_the_replica_view(counters):
    """fom.sub_muons marks the blocks of a sample with replicas, so a block with no affected muons is still the replica
    view (its lines unbounded segments, as in the whole sample's view) and crossings_reach takes the same path for its
    muons in any block; a sample without replicas stays straight lines."""
    mu, mb = _half_scattered(counters)
    whole = BL.track_view(mb)
    blk = F.sub_muons(mb, slice(200, 237))
    assert not len(blk["below"].aff)
    tv = BL.track_view(blk)
    assert not tv.straight and tv.n == 37 and tv.n_rep == 37
    rows = np.flatnonzero(np.isin(whole.rep, np.arange(200, 237)))     # the muons' own lines in the whole view
    for f in ("origin", "direction", "p", "t0", "t1"):
        np.testing.assert_array_equal(getattr(tv, f), getattr(whole, f)[rows], err_msg=f)
    np.testing.assert_array_equal(tv.rep_proxy, whole.rep_proxy[200:237])
    np.testing.assert_array_equal(tv.rep_w, 1.0)
    assert F.sub_muons(F.sub_muons(mb, slice(150, 300)), slice(0, 10)).get("replica_view")
    assert BL.track_view(F.sub_muons(mu, slice(0, 37))).straight
    assert "replica_view" not in F.sub_muons(mu, slice(0, 37))
    none = _with(mu, _straight(mu, []))                   # replicas, none affected: straight lines in every block
    assert BL.track_view(none).straight and BL.track_view(F.sub_muons(none, slice(0, 37))).straight
    assert "replica_view" not in F.sub_muons(none, slice(0, 37))


def test_block_is_the_subset(counters):
    _, mb = _half_scattered(counters)
    rp = mb["below"]
    for a, b in ((0, 37), (37, 150), (140, 160), (150, 300), (0, 300)):
        x, y = rp.block(a, b), rp.subset(np.arange(a, b))
        for f in ("n", "R", "aff", "seg_rep", "start", "direction", "length", "p", "offset"):
            np.testing.assert_array_equal(getattr(x, f), getattr(y, f), err_msg=f"{f} {a}:{b}")
    wp = BL.WorldPath(6, ("CONCRETE_MARS",), np.array([0, 0, 2, 3, 3, 5]), np.arange(6, dtype=np.float32),
                      np.ones(6, np.float32), np.zeros(6, np.int16))
    for a, b in ((0, 2), (2, 4), (1, 6)):
        x, y = wp.block(a, b), wp.subset(np.arange(a, b))
        for f in ("n", "muon", "t", "L", "mat"):
            np.testing.assert_array_equal(getattr(x, f), getattr(y, f), err_msg=f"{f} {a}:{b}")


FOM_KEYS = ("inefficiency", "inefficiency_err", "inefficiency_covered", "uncovered_fraction", "inefficiency_sector",
            "n_muons", "n_crossings", "stopped_fraction")


# per PR the auto time-window backend in float64 (FomConfig.block_muons is 5000, so the per-PR samples score in one
# block); the other cases (~500 s cold, the numpy time window and no window) run with --runslow
@pytest.mark.pr_params("auto-float64")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("timing", [False, True, "auto"])
def test_blocks_do_not_change_the_score(counters, dtype, timing):
    """Scoring in muon blocks (FomConfig.block_muons) gives the one-call figures of merit and per-muon P_miss exactly:
    straight lines, and replicas with blocks of unaffected muons among them; with and without the time window."""
    mu, mb = _half_scattered(counters)
    ctx = _ctx(counters)
    tw = V.TimeWindowConfig(sigma0=3.0, sigma0_chain=3.0, windows=(("A", 2.0), ("B", 2.0))) if timing else None
    one = F.FomConfig(time_window=tw, time_window_backend="auto" if timing == "auto" else "numpy", block_muons=0)
    sw = {("A", 1): S.Replacement(n_layers=8, stack="split", coincidence_layers=6)}
    dg0 = M.build(M.Design(), ctx.counters, {nm: s.yield_per_mev for nm, s in ctx.sectors.items()})
    sw0 = S.Swapped(dg0, {}, np.zeros(0, np.int64), np.zeros(0, np.int64))
    for m in (mu, mb):
        a = F.evaluate(M.Design(), m, ctx, one, dtype=dtype)
        sa = S.score(sw0, m, ctx, one, dtype)
        ea = S.evaluate(sw, m, ctx, one, dtype)
        for size in (37, 150, 1000):
            cfg = dataclasses.replace(one, block_muons=size)
            b = F.evaluate(M.Design(), m, ctx, cfg, dtype=dtype)
            for k in FOM_KEYS:
                assert b[k] == a[k], (size, k)
            sb = S.score(sw0, m, ctx, cfg, dtype)
            for f in ("pm", "stopped", "top", "lw"):
                x, y = getattr(sb, f), getattr(sa, f)
                assert (x is None) == (y is None), (size, f)
                if x is not None:
                    np.testing.assert_array_equal(x, y, err_msg=f"{size} {f}")
            np.testing.assert_array_equal(np.unique(sb.idx, axis=0), np.unique(sa.idx, axis=0))
            eb = S.evaluate(sw, m, ctx, cfg, dtype)
            for k in ("inefficiency", "inefficiency_stock", "delta_inefficiency", "stopped_fraction", "n_affected"):
                assert eb[k] == ea[k], (size, k)


def test_replicas_build_in_blocks(counters, tmp_path, monkeypatch):
    """build_replicas transports affected muons in blocks of BUILD_BLOCK: a sample of one block is the one-call
    transport, block i > 0 draws from the stream (seed, i); segments stay in replica order; the cache key changes only
    for samples above one block."""
    g = tmp_path / "w.gdml"
    g.write_text("<gdml/>")
    monkeypatch.setattr(BL, "BelowWorld", lambda *a, **k: SlabWorld(4000.0, 5000.0))
    mu = _muons(120, seed=3)
    dg = M.build(M.Design(), counters)
    cfg = BL.BelowConfig(gdml=str(g), mode="replicas", replicas=3, affect="all", backend="numpy")
    blo, bhi = BL.bars_box(dg, cfg.crv_pad_mm)

    def direct(sel, seed):
        o, d, p = (np.repeat(mu[k][sel], 3, 0) for k in ("origin", "direction", "p"))
        return BL.transport_replicas(np.random.default_rng(seed), SlabWorld(4000.0, 5000.0), o, d, p, blo, bhi,
                                     step=cfg.step_mm)[0]

    one = BL.build_replicas(mu, cfg, dg)
    seg = direct(slice(None), cfg.seed)
    for j, f in enumerate(("seg_rep", "start", "direction", "length", "p", "offset")):
        np.testing.assert_array_equal(getattr(one, f), seg[j], err_msg=f)
    k_all, k_small = BL.replicas_key(mu, cfg, dg), BL.replicas_key(_muons(40, seed=3), cfg, dg)
    monkeypatch.setattr(BL, "BUILD_BLOCK", 50)
    assert BL.replicas_key(mu, cfg, dg) != k_all
    assert BL.replicas_key(_muons(40, seed=3), cfg, dg) == k_small
    blk = BL.build_replicas(mu, cfg, dg)
    assert (np.diff(blk.seg_rep) >= 0).all() and set(blk.seg_rep.tolist()) == set(range(120 * 3))
    for i, (a, b) in enumerate(((0, 50), (50, 100), (100, 120))):
        seg = direct(slice(a, b), cfg.seed if i == 0 else [cfg.seed, i])
        part = blk.block(a, b)
        for j, f in enumerate(("seg_rep", "start", "direction", "length", "p", "offset")):
            np.testing.assert_array_equal(getattr(part, f), seg[j], err_msg=f"{f} block {i}")


# ---------------------------------------------------------------------------------------------------------------------
# replica build backend "jax": hep-simkernels transport_jax.StepTransport on the BelowWorld's pieces

class BoxWorld(BL.BelowWorld):
    """Horizontal slabs (material, y_bottom, y_top) as convex pieces (a world.PieceSet), the form BelowWorld holds."""

    def __init__(self, *layers):
        from mu2efastsim import world as W
        pieces = []
        for m, ya, yb in layers:
            lo, hi = np.array([-1e5, ya, -1e5]), np.array([1e5, yb, 1e5])
            planes = [[1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]], [0, 0, 1, hi[2]],
                      [0, 0, -1, -lo[2]]]
            pieces.append((m.name, planes, lo, hi))
        self.pieces = W.PieceSet(pieces).build_grid(250.0)
        self.n_pieces, self.tubes = len(pieces), []
        self.mats = sorted({m.name for m, _, _ in layers})
        self.material = {m.name: m for m, _, _ in layers}
        self.substituted, self.from_gdml = [], []
        self.x0 = {k: eloss.radiation_length_mm(v) for k, v in self.material.items()}
        self._range = {}


def _box_case(counters, n=2000, seed=21):
    mu = _muons(n, seed=seed)
    bw = BoxWorld((materials.CONCRETE_MARS, 4000.0, 5000.0), (materials.BY_NAME["MildSteel"], 3000.0, 3200.0))
    dg = M.build(M.Design(), counters)
    lo, hi = BL.bars_box(dg, 1000.0)
    return mu, bw, lo, hi


def test_device_replicas_have_the_host_distributions(counters):
    pytest.importorskip("jax")
    mu, bw, lo, hi = _box_case(counters)
    R = 3
    o, d, p = (np.repeat(mu[k], R, 0) for k in ("origin", "direction", "p"))
    ref = BL.transport_replicas(np.random.default_rng(5), bw, o, d, p, lo, hi, step=250.0)
    got = BL.device_transport(bw, lo, hi, step=250.0, batch_size=2048).run(o, d, p, 5)
    n = len(p)
    (sr, _, pr, st_r), (sg, _, pg, st_g) = ref, got
    assert np.array_equal(np.unique(sg[0]), np.arange(n)) and (np.diff(sg[0]) >= 0).all()
    f = st_r.mean()
    assert abs(st_g.mean() - f) < 4 * np.sqrt(2 * max(f * (1 - f), 1e-3) / n)
    assert np.mean(pg[~st_g]) == pytest.approx(np.mean(pr[~st_r]), rel=0.02)
    assert len(sg[0]) / n == pytest.approx(len(sr[0]) / n, abs=0.1)
    # the replicas score like the host's (live weight of the sample)
    rg, rr = BL.Replicas(len(mu["p"]), R, np.arange(len(mu["p"])), *sg), BL.Replicas(len(mu["p"]), R,
                                                                                      np.arange(len(mu["p"])), *sr)
    assert rg.length.sum() == pytest.approx(rr.length.sum(), rel=0.03)


def test_device_affected_is_the_host_affected(counters):
    pytest.importorskip("jax")
    from mu2efastsim import precision as dprec
    mu, bw, lo, hi = _box_case(counters, n=3000, seed=22)
    o, d, p = (np.asarray(mu[k], np.float64) for k in ("origin", "direction", "p"))
    host = BL.affected(bw, o, d, p, lo, hi, 0.02, 2.0)
    dev = BL.device_affected(BL.device_transport(bw, lo, hi), o, d, p, lo, hi, 0.02, 2.0)
    assert 0 < host.sum() < len(p)
    assert (dev != host).mean() <= (0.002 if dprec.SINGLE else 0.0)


def test_replica_backend_choice_and_cache_key(counters, tmp_path, monkeypatch):
    g = tmp_path / "w.gdml"
    g.write_text("<gdml/>")
    with pytest.raises(ValueError):
        BL.replica_backend("cuda")
    assert BL.replica_backend("numpy") == "numpy" and BL.replica_backend("jax") == "jax"
    assert BL.config(str(g), 16, "jax").backend == "jax" and BL.config(str(g)).backend == "auto"
    mu = _muons(30, seed=4)
    dg = M.build(M.Design(), counters)
    a = BL.BelowConfig(gdml=str(g), mode="replicas", backend="numpy")
    # the world does not depend on the replica backend
    assert BL.world_key(mu, a, dg) == BL.world_key(mu, dataclasses.replace(a, backend="jax"), dg)
    tubes = BoxWorld((materials.CONCRETE_MARS, 4000.0, 5000.0))
    tubes.tubes = [("CONCRETE_MARS",)]
    with pytest.raises(NotImplementedError, match="tube"):
        BL.device_transport(tubes, *BL.bars_box(dg, 1000.0))
    # auto never picks the device for a world with tube shells (no device column): the NumPy build, the NumPy key
    t = dataclasses.replace(a, backend="auto", tubes=True)
    assert BL.replica_backend("auto", tubes=True) == "numpy"
    assert BL.replicas_key(mu, t, dg) == BL.replicas_key(mu, dataclasses.replace(t, backend="numpy"), dg)
    # the key follows the hep-simkernels sources (not only the transport module): change one byte of muradiative
    import hepsimkernels.muradiative as MR
    k0 = BL.replicas_key(mu, a, dg)
    real_open = open

    def changed_open(path, mode="r", *args, **kw):
        f = real_open(path, mode, *args, **kw)
        if os.path.abspath(str(path)) == os.path.abspath(MR.__file__) and "b" in mode:
            import io
            return io.BytesIO(f.read() + b"#")
        return f
    monkeypatch.setattr(BL, "open", changed_open, raising=False)
    assert BL.replicas_key(mu, a, dg) != k0
    monkeypatch.undo()
    pytest.importorskip("jax")                # the jax key hashes the device kernel sources and the device dtype
    from mu2efastsim import precision as dprec
    j = dataclasses.replace(a, backend="jax")
    kj = BL.replicas_key(mu, j, dg)
    assert BL.replicas_key(mu, a, dg) != kj
    monkeypatch.setattr(dprec, "NAME", "float64" if dprec.NAME == "float32" else "float32")
    assert BL.replicas_key(mu, j, dg) != kj


def test_device_replicas_order_is_undone(counters):
    """device_replicas runs the replicas in predicted-step order and hands them back in replica order: the segments
    of a run in replica order with the same track ids (muon index x R + replica)."""
    pytest.importorskip("jax")
    from mu2efastsim import precision as dprec
    bw = BoxWorld((materials.CONCRETE_MARS, 4000.0, 5000.0), (materials.BY_NAME["MildSteel"], 3000.0, 3200.0))
    mu = _muons(90, seed=5)
    dg = M.build(M.Design(), counters)
    lo, hi = BL.bars_box(dg, 1000.0)
    st = BL.device_transport(bw, lo, hi, 500.0, batch_size=64)
    o, d, p = (np.asarray(mu[k], np.float64) for k in ("origin", "direction", "p"))
    idx, R = np.random.default_rng(2).permutation(np.arange(5, 90, 2)), 3   # any order: index = position in idx
    got = BL.device_replicas(st, o, d, p, idx, R, 11, lo, hi)
    ro, rd, rp = np.repeat(o[idx], R, 0), np.repeat(d[idx], R, 0), np.repeat(p[idx], R)
    steps = np.ceil(BL.exit_t(ro, rd, lo, hi) / 500.0)
    assert not (np.diff(steps) >= 0).all()                 # the run order really differs from the replica order
    ref = st.run(ro, rd, rp, 11, ids=(idx[:, None] * R + np.arange(R)).ravel())[0]
    np.testing.assert_array_equal(got[0], ref[0])
    tol = 1e-4 if dprec.SINGLE else 1e-9
    for x, y in zip(got[1:], ref[1:]):
        np.testing.assert_allclose(x, y, rtol=tol, atol=tol)
    with pytest.raises(ValueError, match="32-bit"):
        BL.device_replicas(st, o, d, p, np.array([2 ** 31]), 3, 11, lo, hi)


def test_device_build_replicas_in_blocks(counters, tmp_path, monkeypatch):
    """build_replicas on the device backend: each replica draws from its own stream (device_replicas), so blocks give
    the one-call replicas exactly and other device batch sizes the same replicas to rounding (the same segments here);
    the replica index offset of each block is applied to the device output, segments stay in replica order (and along
    each path, after the run in predicted-step order), and a rebuild is identical."""
    pytest.importorskip("jax")
    g = tmp_path / "w.gdml"
    g.write_text("<gdml/>")
    bw = BoxWorld((materials.CONCRETE_MARS, 4000.0, 5000.0), (materials.BY_NAME["MildSteel"], 3000.0, 3200.0))
    monkeypatch.setattr(BL, "BelowWorld", lambda *a, **k: bw)
    mu = _muons(120, seed=3)
    dg = M.build(M.Design(), counters)
    cfg = BL.BelowConfig(gdml=str(g), mode="replicas", replicas=3, affect="all", backend="jax")
    one = BL.build_replicas(mu, cfg, dg)
    assert (np.diff(one.seg_rep) >= 0).all() and set(one.seg_rep.tolist()) == set(range(120 * 3))
    monkeypatch.setattr(BL, "BUILD_BLOCK", 50)
    blk = BL.build_replicas(mu, cfg, dg)
    BL._WORLDS.clear(), BL._TRANSPORTS.clear()                  # the rebuild: a fresh world and transport
    again = BL.build_replicas(mu, cfg, dg)
    assert (np.diff(blk.seg_rep) >= 0).all() and set(blk.seg_rep.tolist()) == set(range(120 * 3))
    for f in ("seg_rep", "start", "direction", "length", "p", "offset"):
        np.testing.assert_array_equal(getattr(blk, f), getattr(again, f), err_msg=f)
    # every replica's segments are contiguous along its path, in each block
    for k in (0, 149, 150, 299, 300, 359):
        s = np.flatnonzero(blk.seg_rep == k)
        np.testing.assert_allclose(blk.offset[s][1:], (blk.offset + blk.length)[s][:-1], rtol=1e-5, atol=1e-3)
    # blocks (own streams, the same device batch): the one-call replicas exactly; another device batch size: the same
    # replicas to rounding
    for f in ("seg_rep", "start", "direction", "length", "p", "offset"):
        np.testing.assert_array_equal(getattr(blk, f), getattr(one, f), err_msg=f)
    from mu2efastsim import precision as dprec
    tol = 1e-3 if dprec.SINGLE else 1e-9   # float32: transport rounding depends on the batch shape (a slow end segment)
    real = BL.device_transport
    monkeypatch.setattr(BL, "device_transport", lambda *a, **k: real(*a, **dict(k, batch_size=37)))
    small = BL.build_replicas(mu, cfg, dg)
    np.testing.assert_array_equal(small.seg_rep, one.seg_rep)
    for f in ("start", "direction", "length", "p", "offset"):
        np.testing.assert_allclose(getattr(small, f), getattr(one, f), rtol=tol, atol=tol, err_msg=f)



def test_world_and_transport_are_reused(counters, tmp_path, monkeypatch):
    """below_world hands back the same BelowWorld for the same arguments and an unchanged GDML file (a changed file or
    other arguments build a new one); device_transport the same StepTransport for the same world and arguments, so
    its compiled programs are reused; a second build_replicas builds neither again and gives the same replicas."""
    g = tmp_path / "w.gdml"
    g.write_text("<gdml/>")
    built = []

    def make(*a, **k):
        built.append(a)
        return BoxWorld((materials.CONCRETE_MARS, 4000.0, 5000.0), (materials.BY_NAME["MildSteel"], 3000.0, 3200.0))
    monkeypatch.setattr(BL, "BelowWorld", make)
    dg = M.build(M.Design(), counters)
    lo, hi = BL.bars_box(dg, 1000.0)
    a = BL.below_world(str(g), lo, hi, 6001.0)
    assert BL.below_world(str(g), lo.copy(), hi.copy(), 6001.0) is a and len(built) == 1
    assert BL.below_world(str(g), lo, hi, 6002.0) is not a
    g.write_text("<gdml></gdml>")                 # the file changed: built again
    assert BL.below_world(str(g), lo, hi, 6001.0) is not a and len(built) == 3
    pytest.importorskip("jax")
    st = BL.device_transport(a, lo, hi, 500.0)
    assert BL.device_transport(a, lo.copy(), hi.copy(), 500.0) is st
    assert BL.device_transport(a, lo, hi, 250.0) is not st
    assert BL.device_transport(BL.below_world(str(g), lo, hi, 6001.0), lo, hi, 500.0) is not st
    mu = _muons(60, seed=8)
    cfg = BL.BelowConfig(gdml=str(g), mode="replicas", replicas=2, affect="all", backend="jax")
    n0 = len(built)
    one = BL.build_replicas(mu, cfg, dg)
    two = BL.build_replicas(mu, cfg, dg)
    assert len(built) == n0 + 1
    BL._WORLDS.clear(), BL._TRANSPORTS.clear()
    fresh = BL.build_replicas(mu, cfg, dg)                      # a fresh world and transport: the same replicas
    assert len(built) == n0 + 2
    for f in ("seg_rep", "start", "direction", "length", "p", "offset"):
        np.testing.assert_array_equal(getattr(one, f), getattr(two, f), err_msg=f)
        np.testing.assert_array_equal(getattr(one, f), getattr(fresh, f), err_msg=f)
    assert BL.device_transport(a, lo, hi, 500.0, reuse=False) is not BL.device_transport(a, lo, hi, 500.0)


def test_device_batch_is_smaller_on_the_cpu_backend(monkeypatch):
    """below.device_batch: DEVICE_BATCH_CPU on JAX's CPU backend, DEVICE_BATCH on an accelerator; device_transport uses
    it when no batch_size is given."""
    jax = pytest.importorskip("jax")
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert BL.device_batch() == BL.DEVICE_BATCH_CPU == 2048
    seen = []

    class FakeStep:
        def __init__(self, *a, batch_size=None, **k):
            seen.append(batch_size)
    from mu2efastsim import transport_jax as HT
    monkeypatch.setattr(HT, "StepTransport", FakeStep)
    bw = type("W", (), {"tubes": False, "pieces": (), "material": ()})()
    BL.device_transport(bw, np.zeros(3), np.ones(3), reuse=False)
    BL.device_transport(bw, np.zeros(3), np.ones(3), batch_size=64, reuse=False)
    assert seen == [2048, 64]
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert BL.device_batch() == BL.DEVICE_BATCH == 8192
