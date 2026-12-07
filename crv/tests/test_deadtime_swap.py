"""Per-design deadtime MC of module swaps (deadtime.designmc with design.swap): an identity swap gives the stock
coincidences, a module with other layers is searched alone and on its parent's layer slots with the coincidences
united, a split-layer module (8 layers, beyond the stock finder) on the slots only, the per-module validity numbers,
and fastmc's swap spec."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from crvfastsim.deadtime import designmc as D
from crvfastsim.design import fom as F
from crvfastsim.design import module as M
from crvfastsim.design import optics as O
from crvfastsim.design import swap as S
from test_deadtime_designmc import COUNTERS, _ctx, _timing  # noqa: F401  (synthetic two-sector layout + tables)


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


def _swap(counters, rep, mixed="either", notes=None):
    ctx = _ctx(counters)
    dg0 = M.build(M.Design(), counters)
    sw = S.build({("A", 1): rep}, dg0, counters)
    sctx = S.context(ctx, sw)
    searches = D.swap_searches(sw, sctx, counters, F.sector_type_groups(counters), mixed, notes)

    def pe_fn(idx, pos, p, cfg, dtype, times=None, n_samples=O.N_SAMPLES):
        return S.sector_pe(sw, sctx, idx, pos, p, cfg, dtype, times=times, n_samples=n_samples)
    return ctx, dg0, sw, sctx, searches, pe_fn


def _columns(dg0, columns=((1, 20), (0, 4)), edep=6.0):
    """Steps of one vertical particle per event through the four stock layers of sector A at one counter column
    (event i: columns[i] = (module, counter index in the sector's layer))."""
    rows = []
    for ev, (m, counter) in enumerate(columns):
        col = np.flatnonzero((dg0.sector == 0) & (dg0.module == m) & (dg0.counter == counter))
        assert len(col) == 4
        for b in col:
            c = dg0.center[b]
            rows.append((c[0], c[1] + 9.0, c[2] + 3.0, c[0], c[1] - 9.0, c[2] + 3.0, 700.0, 700.1, edep, ev))
    a = np.array(rows)
    steps = {k: a[:, i] for i, k in enumerate(("x0", "y0", "z0", "x1", "y1", "z1", "t0", "t1", "edep"))}
    steps["event"] = a[:, 9].astype(np.int64)
    return steps


def test_identity_swap_gives_the_stock_coincidences(counters):
    """Replacement() rebuilds the stock module, grouped with its parent: one search, the stock coincidences."""
    ctx, dg0, sw, sctx, searches, pe_fn = _swap(counters, S.Replacement())
    assert len(searches) == 1 and searches[0].keep is None
    steps = _columns(dg0)
    ref, cov0 = D.respond(steps, _timing(2), dg0, ctx, O.OpticsConfig(), np.random.default_rng(3), use_jax=False)
    got, cov = D.respond(steps, _timing(2), sw.dg, sctx, O.OpticsConfig(), np.random.default_rng(3), use_jax=False,
                         searches=searches, pe_fn=pe_fn)
    assert cov == pytest.approx(cov0)
    assert got["ev"].tolist() == ref["ev"].tolist() == [0, 1]
    assert got["nlayers"].tolist() == ref["nlayers"].tolist() == [4, 4]
    assert got["stype"].tolist() == ref["stype"].tolist() == [3, 3]
    np.testing.assert_allclose(got["time"], ref["time"], atol=1e-9)
    cov_m = D.swap_step_coverage(steps, sw, dg0)
    assert cov_m["A.m1"][0] == pytest.approx(cov_m["A.m1"][1]) and cov_m["A.m1"][1] > 0
    assert D.swap_volume_inside(sw, dg0)["A.m1"] == pytest.approx(1.0)


def _respond(counters, rep, mixed, dtype):
    ctx, dg0, sw, sctx, searches, pe_fn = _swap(counters, rep, mixed)
    tab, _ = D.respond(_columns(dg0), _timing(2), sw.dg, sctx, O.OpticsConfig(), np.random.default_rng(3),
                       use_jax=False, searches=searches, pe_fn=pe_fn, dtype=dtype)
    return searches, tab


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fewer_layers_searched_alone_and_on_slots(counters, dtype):
    """Three thicker layers in the stock module: the alone search (own sector type, 3 layers) fires on the column
    through the swapped module and the stock column; "slots" alone searches the whole design on the parent's slots;
    under "either" the slots search keeps only swapped-module clusters, so the stock column is found once."""
    rep = S.Replacement(n_layers=3)
    out = {}
    for mixed in ("alone", "slots", "either"):
        searches, out[mixed] = _respond(counters, rep, mixed, dtype)
        assert len(searches) == (2 if mixed == "either" else 1)
    a, s, e = out["alone"], out["slots"], out["either"]
    assert a["ev"].tolist() == [0, 1] and a["stype"].tolist() == [1000, 3] and a["nlayers"].tolist() == [3, 4]
    assert 1 in s["ev"].tolist() and set(s["stype"].tolist()) == {3} and set(s["nlayers"].tolist()) <= {3, 4}
    assert e["ev"].tolist().count(1) == 1 and set(e["ev"].tolist()) == {0, 1} and 1000 in e["stype"].tolist()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_split_layers_searched_on_slots(counters, dtype):
    """Each stock layer split in two (8 x 9.9 mm): more layers than the stock finder combines, so "alone" refuses;
    under "either" the alone search is dropped (k >= 5 of 8 covers the parent's 3 of 4 slots) and the slots search
    keeps every cluster: the swapped column on the parent's type and 4 slots, the stock column as stock."""
    rep = S.Replacement(n_layers=8, stack="split")
    with pytest.raises(ValueError, match="cannot search alone"):
        _swap(counters, rep, "alone")
    notes = {}
    _, _, _, _, searches, _ = _swap(counters, rep, "either", notes)
    assert len(searches) == 1 and searches[0].keep is None and "A.m1" in notes
    for mixed in ("slots", "either"):
        _, t = _respond(counters, rep, mixed, dtype)
        assert t["ev"].tolist() == [0, 1] and t["stype"].tolist() == [3, 3] and t["nlayers"].tolist() == [4, 4]


def test_split_layers_refused_when_not_contained(counters):
    """A split module whose k leaves an alone coincidence outside the parent's k slots is refused."""
    kp = int(_ctx(counters).cuts["A"].coincidence_layers)
    rep = S.Replacement(n_layers=8, stack="split", coincidence_layers=2 * (kp - 1))
    with pytest.raises(ValueError, match="not contained"):
        _swap(counters, rep, "either")


def test_swap_cuts_take_the_replacement_rule(counters):
    """A pseudo-sector's own search uses its own k of N and PE threshold (swap.rules); its slots search the parent's
    k with its own threshold."""
    rep = S.Replacement(n_layers=3, coincidence_layers=2, pe_threshold=12.0)
    ctx, dg0, sw, sctx, searches, _ = _swap(counters, rep)
    alone, slots = searches
    assert alone.cuts["A.m1"].coincidence_layers == 2 and alone.cuts["A.m1"].pe_threshold == 12.0
    assert slots.cuts["A.m1"].coincidence_layers == alone.cuts["A"].coincidence_layers
    assert slots.cuts["A.m1"].pe_threshold == 12.0
    assert alone.cuts["A"].coincidence_layers == ctx.cuts["A"].coincidence_layers


@pytest.mark.parametrize("rep,inside", [
    (S.Replacement(n_layers=8, stack="split"), True),
    (S.Replacement(counters=32), True),
    (S.Replacement(n_layers=5, scint_share=0.95), False),
])
def test_volume_inside_stock_scintillator(counters, rep, inside):
    """Split layers and narrower counters stay inside the stock scintillator; five thicker layers reach into the
    aluminium (a design that needs new transport)."""
    _, dg0, sw, _, _, _ = _swap(counters, rep)
    v = D.swap_volume_inside(sw, dg0)["A.m1"]
    assert (v >= 0.98) == inside


def test_keep_clusters_and_union():
    out = dict(cl_event=np.array([0, 0, 1]), cl_type=np.array([3, 1000, 3]), cl_pe=np.ones(3), cl_start=np.zeros(3),
               cl_end=np.zeros(3), cl_avgtime=np.zeros(3), cl_pos=np.zeros((3, 3)),
               mem_cl=np.array([0, 0, 1, 2]), mem_idx=np.array([0, 1, 2, 0]), mem_event=np.array([0, 0, 0, 1]),
               pulses=dict(ev=np.array([0, 0, 0, 1]), idx=np.array([0, 1, 2, 0]), bar=np.array([1, 2, 7, 1]),
                           sipm=np.zeros(4, int), pe=np.ones(4)))
    keep = np.zeros(10, bool)
    keep[7] = True
    k = D._keep_clusters(out, keep)
    assert k["cl_type"].tolist() == [1000] and k["mem_cl"].tolist() == [0] and k["mem_idx"].tolist() == [2]
    t1 = dict(ev=np.array([0, 2]), pe_layer=np.ones((2, 4)), pe_side=np.ones((2, 8)))
    t2 = dict(ev=np.array([1]), pe_layer=np.ones((1, 8)), pe_side=np.ones((1, 16)))
    u = D._union([t1, t2])
    assert u["ev"].tolist() == [0, 1, 2] and u["pe_layer"].shape == (3, 8) and u["pe_side"].shape == (3, 16)
    assert u["pe_layer"][0, 4:].sum() == 0


def test_fastmc_swap_spec(counters, tmp_path, monkeypatch):
    """fastmc --designs with {"swap": ...}: the swapped geometry, its searches and optics; the stock Context shared."""
    from crvfastsim import runconfig
    from crvfastsim.deadtime import fastmc as FM
    ctx = _ctx(counters)
    monkeypatch.setitem(runconfig.REGISTRY, "test_rc", SimpleNamespace(counters=counters, sectors=ctx.sectors,
                                                                       cuts=ctx.cuts, photon_yield_scale=1.0))
    p = tmp_path / "designs.json"
    p.write_text(json.dumps({"nominal": "nominal",
                             "split": {"swap": {"modules": "A.m1,A.m0", "n_swap": 1,
                                                "rep": {"n_layers": 8, "stack": "split"}}},
                             "k4": {"coincidence_layers": 4}}))
    a = SimpleNamespace(rc="test_rc", design=None, design_only=True, designs=p, native_lookup_dir=None,
                        table_mode="scaled", design_response="{}")
    st = dict(FM._design_setups(a))
    dg, sctx, _, _, ex = st["split"]
    assert "A.m1" in dg.sector_names and "A.m0" not in dg.sector_names
    assert len(ex["searches"]) == 1 and ex["swap"]["n_swapped"] == 1 and ex["swap"]["mixed"] == "either"
    assert "A.m1" in ex["swap"]["notes"]
    assert ex["base_ctx"] is st["nominal"][1] is st["k4"][1]
    assert "A.m1" in sctx.cuts and "A.m1" not in st["nominal"][1].cuts
    assert ex["volume_inside"]["A.m1"] == pytest.approx(1.0)
