"""crvfastsim.design.below_cuts: the below-plane world of a design that cuts the fixed shielding back (placement
offset_ends "notch"). Synthetic GDML worlds (a box slab, an L-shaped extrusion), synthetic counters; the Run 2
placement where the public Offline files can be found (MU2E_SEARCH_PATH)."""
import dataclasses
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mu2efastsim import world as W                                       # noqa: E402
from crvfastsim import geometry as G                                     # noqa: E402
from crvfastsim.design import below as BL                                # noqa: E402
from crvfastsim.design import below_cuts as BC                           # noqa: E402
from crvfastsim.design import envelope as E                              # noqa: E402
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import placement as P                             # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402

DTYPES = [np.float64, np.float32]
SLAB, LXT, OTHER = "ExtShieldDownstreamBox_1", "ExtShieldDownstreamBox_2", "ExtShieldUpstreamBox_3"
# the slab (z -1000..6000) loses z > 2500; the L extrusion (x -2500..500, z -1000..6000) loses z > 2500 and x < -1900
CUTS = ((SLAB, 3500.0, 2, 1, 2500.0), (LXT, 3500.0, 2, 1, 2500.0), (LXT, 600.0, 0, -1, 1900.0))
L_UV = [(-1500, -100), (1500, -100), (1500, 100), (0, 100), (0, 300), (-1500, 300)]        # local, centre x -1000
L_UV_CUT = [(-900, -100), (1500, -100), (1500, 100), (0, 100), (0, 300), (-900, 300)]       # x >= -1900 globally


def _gdml(path, slab_z=(-1000.0, 6000.0), l_uv=L_UV, l_z=(-1000.0, 6000.0)):
    """A world of a concrete slab (y 4000..5000), an L-shaped steel extrusion along z (y 3300..3700) and a concrete
    sheet (y 5200..5400) between the muons' start (y 6000) and the counters (y ~3000)."""
    zc, zh = 0.5 * (slab_z[0] + slab_z[1]), slab_z[1] - slab_z[0]
    lc, lh = 0.5 * (l_z[0] + l_z[1]), 0.5 * (l_z[1] - l_z[0])
    verts = "".join(f'<twoDimVertex x="{u}" y="{v}"/>' for u, v in l_uv)
    Path(path).write_text(f"""<gdml><materials/>
<solids>
 <box name="WorldBox0x1" x="1e6" y="1e6" z="1e6" lunit="mm"/>
 <box name="SlabBox0x2" x="5000" y="1000" z="{zh}" lunit="mm"/>
 <box name="SheetBox0x3" x="5000" y="200" z="7000" lunit="mm"/>
 <xtru name="LXtru0x4" lunit="mm">{verts}
  <section zOrder="0" zPosition="{-lh}" xOffset="0" yOffset="0" scalingFactor="1"/>
  <section zOrder="1" zPosition="{lh}" xOffset="0" yOffset="0" scalingFactor="1"/></xtru>
</solids>
<structure>
 <volume name="{SLAB}0x10"><materialref ref="CONCRETE_MARS0xa"/><solidref ref="SlabBox0x2"/></volume>
 <volume name="{LXT}0x11"><materialref ref="MildSteel0xb"/><solidref ref="LXtru0x4"/></volume>
 <volume name="{OTHER}0x12"><materialref ref="CONCRETE_MARS0xa"/><solidref ref="SheetBox0x3"/></volume>
 <volume name="World0x13"><materialref ref="G4_AIR0xc"/><solidref ref="WorldBox0x1"/>
  <physvol name="pv10x20"><volumeref ref="{SLAB}0x10"/><position name="q1" x="-1000" y="4500" z="{zc}"/></physvol>
  <physvol name="pv20x21"><volumeref ref="{LXT}0x11"/><position name="q2" x="-1000" y="3400" z="{lc}"/></physvol>
  <physvol name="pv30x22"><volumeref ref="{OTHER}0x12"/><position name="q3" x="-1000" y="5300" z="2500"/></physvol>
 </volume>
</structure>
<setup name="Default" version="1.0"><world ref="World0x13"/></setup>
</gdml>
""")
    return str(path)


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


@pytest.fixture
def worlds(tmp_path):
    """(the GDML, the same world with the cut volumes built short: what CUTS leave)"""
    return _gdml(tmp_path / "w.gdml"), _gdml(tmp_path / "short.gdml", slab_z=(-1000.0, 2500.0), l_uv=L_UV_CUT,
                                             l_z=(-1000.0, 2500.0))


def _lines(n, seed=5):
    rng = np.random.default_rng(seed)
    o = np.stack([rng.uniform(-4000, 2000, n), np.full(n, 6000.0), rng.uniform(-2000, 7000, n)], 1)
    d = np.stack([rng.normal(0, 0.4, n), -np.ones(n), rng.normal(0, 0.4, n)], 1)
    return o, d / np.linalg.norm(d, axis=1)[:, None], np.full(n, 4000.0)


def _col(ps, o, d, t, mats):
    c = ps.column(o, d, t) if ps is not None else {}
    return np.stack([c.get(m, np.zeros(len(o))) for m in mats])


def test_cut_faces_are_the_cut_back_faces():
    ps = E.PieceSet.boxes(["blk", "blk", "other"], [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                          [[10, 10, 100], [10, 10, 60], [10, 10, 100]])
    f = E.cut_faces(ps, [("blk", 20.0, 2, 1), ("other", 5.0, 0, -1)])
    assert f == [("blk", 20.0, 2, 1, 80.0), ("other", 5.0, 0, -1, -5.0)]
    cut = E.cut_back(ps, [("blk", 20.0, 2, 1), ("other", 5.0, 0, -1)])
    assert cut.hi[0, 2] == 80.0 and -cut.lo[2, 0] == -5.0
    with pytest.raises(ValueError):
        E.cut_faces(ps, [("none", 1.0, 0, 1)])


def test_canonical_cuts_validate_and_sort():
    assert BC.canonical(reversed(CUTS)) == tuple(sorted(CUTS))
    with pytest.raises(ValueError):
        BC.canonical([(SLAB, 1.0, 3, 1, 0.0)])
    with pytest.raises(ValueError):
        BC.canonical([(SLAB, 1.0, 2, 1)])


def test_cut_pieces_split_the_material_exactly(worlds):
    """Kept + removed = the uncut pieces on every line (the extrusion's triangles included); nothing is removed on
    the kept side of the faces, nothing kept beyond them."""
    names = []
    pieces = W.load(worlds[0], names=names)
    kept, gone = BC.cut_pieces(pieces, names, CUTS)
    assert len(gone) > 0 and {names[i] for i, _ in gone} == {SLAB, LXT}
    o, d, t = _lines(4000)
    mats = sorted({q[0] for q in pieces})
    full = _col(W.PieceSet(pieces), o, d, t, mats)
    k = _col(W.PieceSet([q for _, q in kept]), o, d, t, mats)
    r = _col(W.PieceSet([q for _, q in gone]), o, d, t, mats)
    np.testing.assert_allclose(k + r, full, atol=1e-6)
    assert (r.sum(0) > 0).sum() > 100 and (k.sum(0) > 0).sum() > 100
    end = o + d * t[:, None]
    safe = (np.maximum(o[:, 2], end[:, 2]) < 2500.0) & (np.minimum(o[:, 0], end[:, 0]) > -1900.0)
    assert safe.sum() > 100 and np.all(r[:, safe] == 0)
    short = []
    ps_short = W.PieceSet(W.load(worlds[1], names=short))
    np.testing.assert_allclose(k, _col(ps_short, o, d, t, mats), atol=1e-6)    # = the world built short


def test_cut_world_is_the_world_built_short(worlds, counters):
    dg = M.build(M.Design(), counters)
    blo, bhi = BL.bars_box(dg, 2000.0)
    cw = BC.CutWorld(worlds[0], blo, bhi, 6001.0, CUTS)
    bw = BL.BelowWorld(worlds[0], blo, bhi, 6001.0)
    sw = BL.BelowWorld(worlds[1], blo, bhi, 6001.0)
    assert cw.n_removed > 0 and cw.mats == bw.mats == sw.mats
    o, d, t = _lines(3000, seed=8)
    a, b, s = cw.column(o, d, t), bw.column(o, d, t), sw.column(o, d, t)
    rm = _col(cw.removed, o, d, t, cw.mats)
    for i, m in enumerate(cw.mats):
        np.testing.assert_allclose(a[m], s[m], atol=1e-6)
        np.testing.assert_allclose(a[m] + rm[i], b[m], atol=1e-6)


def test_without_cuts_the_cut_world_is_the_below_world(worlds, counters):
    """CutWorld re-implements BelowWorld's selection: with no cuts the two are the same world."""
    dg = M.build(M.Design(), counters)
    blo, bhi = BL.bars_box(dg, 2000.0)
    cw = BC.CutWorld(worlds[0], blo, bhi, 6001.0, ())
    bw = BL.BelowWorld(worlds[0], blo, bhi, 6001.0)
    assert cw.removed is None and cw.n_pieces == bw.n_pieces and cw.mats == bw.mats
    assert cw.substituted == bw.substituted and cw.from_gdml == bw.from_gdml
    np.testing.assert_array_equal(cw.pieces.P, bw.pieces.P)
    np.testing.assert_array_equal(cw.pieces.lo, bw.pieces.lo)
    o, d, t = _lines(500, seed=3)
    a, b = cw.column(o, d, t), bw.column(o, d, t)
    for m in bw.mats:
        np.testing.assert_array_equal(a[m], b[m])


def test_untouched_muons_transport_alike_in_both_worlds(worlds, counters):
    """The claim behind keeping their replicas: the affected muons whose lines stay away from the removed material
    (a selection that does not use the replicas' draws), transported on a fresh stream through the uncut and the cut
    world, give the same segments (no step of theirs looks up removed material)."""
    mu = _muons(400, seed=4)
    dg = M.build(M.Design(), counters)
    cfg = _cfg(worlds[0])
    base = BL.build_replicas(mu, cfg, dg)
    blo, bhi = BL.bars_box(dg, cfg.margin_mm)
    lo, hi = BL.bars_box(dg, cfg.crv_pad_mm)
    cw = BC.CutWorld(cfg.gdml, blo, bhi, 6001.0, CUTS)
    bw = BL.BelowWorld(cfg.gdml, blo, bhi, 6001.0)
    near, scat = BC.touched(cw, base, mu["origin"], mu["direction"], lo, hi, cfg.step_mm)
    assert len(scat) <= 0.05 * len(near) + 2                  # the scattering rarely brings a far muon there
    tm = np.union1d(near, scat)
    keep = np.setdiff1d(base.aff, tm)
    assert len(keep) > 50 and len(tm) > 10
    o, d, p = (np.repeat(mu[k][keep], 4, 0) for k in ("origin", "direction", "p"))
    a = BL.transport_replicas(np.random.default_rng(77), bw, o, d, p, lo, hi, step=cfg.step_mm)
    b = BL.transport_replicas(np.random.default_rng(77), cw, o, d, p, lo, hi, step=cfg.step_mm)
    for x, y in zip(a[0], b[0]):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)
    for x, y in zip(a[1:], b[1:]):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)
    # the touched ones do differ (they cross the removed material)
    o, d, p = (np.repeat(mu[k][tm], 4, 0) for k in ("origin", "direction", "p"))
    a = BL.transport_replicas(np.random.default_rng(77), bw, o, d, p, lo, hi, step=cfg.step_mm)
    b = BL.transport_replicas(np.random.default_rng(77), cw, o, d, p, lo, hi, step=cfg.step_mm)
    assert len(a[0][0]) != len(b[0][0]) or not np.allclose(a[0][4], b[0][4])


def test_a_cut_volume_the_gdml_lacks_is_refused(worlds, counters):
    dg = M.build(M.Design(), counters)
    blo, bhi = BL.bars_box(dg, 2000.0)
    with pytest.raises(ValueError, match="no volume"):
        BC.CutWorld(worlds[0], blo, bhi, 6001.0, (("ExtShieldDownstreamBox_99", 10.0, 2, 1, 0.0),))


def _cfg(gdml, R=4, backend="numpy"):
    return BL.BelowConfig(gdml=gdml, mode="replicas", replicas=R, backend=backend)


def _per_muon(rep, m):
    s = rep.subset([m])
    return [getattr(s, f) for f in ("aff", "seg_rep", "start", "direction", "length", "p", "offset")]


def test_cut_replicas_redo_only_the_muons_the_cut_can_change(worlds, counters):
    """Muons that cannot see the removed material keep their replicas bit for bit; the rest are carried again in the
    cut world, which is the world built short: the same affected muons and, on a fresh stream, the same
    distributions as a full build there."""
    mu = _muons(400, seed=4)
    dg = M.build(M.Design(), counters)
    cfg = _cfg(worlds[0])
    base = BL.build_replicas(mu, cfg, dg)
    rep, info = BC.build_cut_replicas(mu, cfg, dg, CUTS, base=base)
    full = BL.build_replicas(mu, dataclasses.replace(cfg, gdml=worlds[1]), dg)          # a full build, built short
    assert 0 < info["touched"] < len(base.aff)
    assert info["recomputed"] + info["dropped"] == info["touched"]
    np.testing.assert_array_equal(rep.aff, full.aff)                                    # the affected test agrees
    assert (np.diff(rep.aff) > 0).all() and (np.diff(rep.seg_rep) >= 0).all()
    blo, bhi = BL.bars_box(dg, cfg.crv_pad_mm)
    near, scat = BC.touched(BC.CutWorld(cfg.gdml, *BL.bars_box(dg, cfg.margin_mm), 6001.0, CUTS), base,
                            mu["origin"], mu["direction"], blo, bhi, cfg.step_mm)
    tm = np.union1d(near, scat)
    assert len(tm) == info["touched"] and info["by_scatter"] == len(scat) <= 0.05 * len(near) + 2
    for m in np.setdiff1d(base.aff, tm)[:60]:
        for x, y in zip(_per_muon(rep, m), _per_muon(base, m)):
            np.testing.assert_array_equal(x, y)
    redo = np.intersect1d(tm, rep.aff)

    def last_p(r, sel):
        s = r.subset(sel)
        last = np.r_[s.seg_rep[1:] != s.seg_rep[:-1], True]
        return s.p[last]
    a, b = last_p(rep, redo), last_p(full, redo)
    assert len(a) == len(b) == len(redo) * cfg.replicas
    dm = (a - b).reshape(len(redo), cfg.replicas).mean(1)                              # per-muon mean difference
    assert abs(dm.mean()) < 4 * dm.std(ddof=1) / np.sqrt(len(dm))
    assert not np.array_equal(a, last_p(base, redo))                                    # they did change


def test_no_cuts_keep_the_base_replicas_and_cache(worlds, counters, tmp_path):
    """No cuts: the base replicas themselves, nothing written. Cuts: their own cache file next to the base one, which
    is not touched; the second call loads it."""
    mu = _muons(200, seed=6)
    dg = M.build(M.Design(), counters)
    cfg = _cfg(worlds[0])
    cache = tmp_path / "cache"
    base = BL.build_replicas(mu, cfg, dg, str(cache))
    files = sorted(os.listdir(cache))
    assert files == [f"below_{BL.replicas_key(mu, cfg, dg)}.npz"]
    before = (cache / files[0]).read_bytes()
    rep, info = BC.build_cut_replicas(mu, cfg, dg, (), str(cache), base=base)
    assert rep is base and info["touched"] == 0 and sorted(os.listdir(cache)) == files
    rep, info = BC.build_cut_replicas(mu, cfg, dg, CUTS, str(cache), base=base)
    assert (cache / files[0]).read_bytes() == before
    cut_files = sorted(set(os.listdir(cache)) - set(files))
    assert len(cut_files) == 1 and cut_files[0].startswith("below_cut_")
    assert (cache / cut_files[0]).stat().st_size < len(before)          # the delta only, not a copy of the base
    again, info2 = BC.build_cut_replicas(mu, cfg, dg, reversed(CUTS), str(cache))       # the same cuts, from cache
    assert info2 == info
    for f in ("aff", "seg_rep", "start", "direction", "length", "p", "offset"):
        np.testing.assert_array_equal(getattr(again, f), getattr(rep, f))
    other = BC.cut_key(BL.replicas_key(mu, cfg, dg), CUTS[:1], base)
    assert other != BC.cut_key(BL.replicas_key(mu, cfg, dg), CUTS, base)
    sub = base.subset(np.arange(100))                                                   # another base: another delta
    assert BC.cut_key("k", CUTS, sub) != BC.cut_key("k", CUTS, base)


def test_the_below_module_does_not_depend_on_the_cuts():
    """below.py's replica keys hash its own source: the cut world lives in below_cuts, which below.py does not use,
    so every cache built without cuts keeps its key."""
    src = Path(BL.__file__).read_text()
    assert "below_cuts" not in src and "notch" not in src


@pytest.mark.parametrize("dtype", DTYPES)
def test_placed_notch_scores_the_cut_world(worlds, counters, dtype):
    """fom._cut_below: a placed variant with notch_cuts is scored on the cut world's replicas, one without on the
    muons as they are; mode range is refused rather than scored in removed shielding. Both dtypes score the cut
    replicas alike."""
    mu = _muons(1500, seed=9)
    ctx = _ctx(counters)
    dg0 = M.build(M.Design(), counters)
    cfg = F.FomConfig(below=_cfg(worlds[0]))
    F.attach_below(mu, cfg, dg0)
    same, info = F._cut_below(mu, cfg, dg0, types.SimpleNamespace(notch_cuts=()))
    assert same is mu and info is None
    cut, info = F._cut_below(mu, cfg, dg0, types.SimpleNamespace(notch_cuts=CUTS))
    assert cut["below"] is not mu["below"] and info["touched"] > 0 and cut["origin"] is mu["origin"]
    with pytest.raises(NotImplementedError):
        F._cut_below(mu, F.FomConfig(below=BL.BelowConfig(gdml=worlds[0])), dg0,
                     types.SimpleNamespace(notch_cuts=CUTS))
    r = F.evaluate(M.Design(), cut, ctx, cfg, dtype=dtype)
    r64 = F.evaluate(M.Design(), cut, ctx, cfg, dtype=np.float64)
    assert np.isfinite(r["inefficiency"]) and r["inefficiency"] > 0
    assert abs(r["inefficiency"] - r64["inefficiency"]) <= 2 * r64["inefficiency_err"] + 1e-12


def test_jax_backend_builds_the_cut_replicas(worlds, counters):
    pytest.importorskip("jax")
    mu = _muons(300, seed=12)
    dg = M.build(M.Design(), counters)
    cfg = _cfg(worlds[0], backend="jax")
    base = BL.build_replicas(mu, cfg, dg)
    rep, info = BC.build_cut_replicas(mu, cfg, dg, CUTS, base=base)
    full = BL.build_replicas(mu, dataclasses.replace(cfg, gdml=worlds[1]), dg)
    assert info["touched"] > 0
    np.testing.assert_array_equal(rep.aff, full.aff)
    keep = np.setdiff1d(base.aff, np.union1d(*BC.touched(
        BC.CutWorld(cfg.gdml, *BL.bars_box(dg, cfg.margin_mm), 6001.0, CUTS), base, mu["origin"], mu["direction"],
        *BL.bars_box(dg, cfg.crv_pad_mm), cfg.step_mm)))
    for m in keep[:40]:
        for x, y in zip(_per_muon(rep, m), _per_muon(base, m)):
            np.testing.assert_array_equal(x, y)


# ---------------------------------------------------------------------------------------------------------------------
# Run 2: a notch placement records the half-spaces its envelope was cut with

@pytest.fixture(scope="module")
def run2():
    try:
        for f in (M.RUN2_COUNTERS, E.UPSTREAM, E.DOWNSTREAM, E.HALL):
            G.find_counters(f)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    return E.Envelope.load(G.parse_simpleconfig(open(G.find_counters(M.RUN2_COUNTERS)).read()))


@pytest.mark.parametrize("off", [45.0, 60.0])
def test_run2_notch_records_its_cut_faces(run2, off):
    cfg = P.PlacementConfig(tie_walls=True, stagger_mm=(0.0,), offset_ends="notch")
    v = P.place(M.Design(layer_offset=off), cfg=cfg)[0]
    assert v.feasible and v.notch_cuts
    assert {c[0]: c[1] for c in v.notch_cuts} == v.offset_ends["notch"]
    env = run2.fixed
    cut = E.cut_back(env, [c[:4] for c in v.notch_cuts])
    for vol, depth, axis, sign, face in v.notch_cuts:
        idx = [i for i, n in enumerate(env.volume) if n == vol]
        old = max(sign * (env.hi[i, axis] if sign > 0 else env.lo[i, axis]) for i in idx)
        new = max(sign * (cut.hi[i, axis] if sign > 0 else cut.lo[i, axis]) for i in idx)
        assert face == pytest.approx(old - depth, abs=1e-9) and new == pytest.approx(face, abs=1e-9)
    clip = P.place(M.Design(layer_offset=off), cfg=dataclasses.replace(cfg, offset_ends="clip"))[0]
    assert clip.notch_cuts == ()
