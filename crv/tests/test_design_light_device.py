"""FomConfig.light_backend "jax": the expected PE and arrival times of every sector in one device call
(optics.LightBatch over scintfibrefastsim optics_jax) against the per-sector NumPy reference, float32 and float64.
Synthetic counters file and lookup tables only."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("scintfibrefastsim.response.optics_jax")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import optics as O                                # noqa: E402
from crvfastsim.design import swap as S                                  # noqa: E402
from crvfastsim.design import veto as V                                  # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402
from test_design_triangle import TRI, _rect_table, _tri_table            # noqa: E402

DTYPES = [np.float64, np.float32]
TW = V.TimeWindowConfig(sigma0=3.0, sigma0_chain=3.0, windows=(("A", 0.5), ("B", 0.5)))


def _tol(dtype):
    # float rounding only: the device may fuse a multiply and an add (one rounding instead of two)
    return dict(rtol=2e-5, atol=1e-6) if dtype == np.float32 else dict(rtol=1e-11, atol=1e-12)


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


def _with_dstat(tables, seed=0):
    """The same tables with per-bin delay statistics (the synthetic tables have none: propagation-only times)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, t in tables.items():
        sh = t.prob.shape
        mean = rng.uniform(5.0, 12.0, sh)
        out[k] = dataclasses.replace(t, dstat={"mean": mean, "m2": mean ** 2 + rng.uniform(1.0, 9.0, sh),
                                               "q10": mean - rng.uniform(1.0, 3.0, sh), "q50": mean - 0.5})
    return out


def _native(counters, tri=True, **kw):
    ctx = _ctx(counters)
    mk = _tri_table if tri else _rect_table
    ctx.native_lookup_dir = "synthetic"
    ctx.native_tables = _with_dstat({"3000_0": mk(**kw), "3000_1": mk("3000_1", 1, **kw)}, 1)
    return ctx


def _same(a, b, dtype):
    if isinstance(a, tuple):
        assert isinstance(b, tuple) and len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y, dtype)
        return
    assert a.shape == b.shape and a.dtype == b.dtype
    np.testing.assert_allclose(b, a, **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("times", [None, "mean", "q10"])
def test_sector_pe_scaled(counters, dtype, times):
    ctx = _ctx(counters)
    ctx.tables = _with_dstat(ctx.tables)
    ctx.tables["3000_1"] = dataclasses.replace(ctx.tables["3000_1"], dstat=None)   # one table without delays
    mu = _muons(1500)
    dg = M.build(M.Design(), counters, {n: s.yield_per_mev for n, s in ctx.sectors.items()})
    idx, pos = V.sector_crossings(dg, mu["origin"], mu["direction"])
    perm = np.random.default_rng(5).permutation(len(idx))        # sectors interleaved (crossings come grouped)
    idx, pos = idx[perm], pos[perm]
    cfg = O.OpticsConfig(aging=0.9)
    a = F.sector_pe(dg, ctx, idx, pos, mu["p"], cfg, dtype, times=times)
    b = F.sector_pe(dg, ctx, idx, pos, mu["p"], cfg, dtype, times=times, backend="jax")
    sec = dg.sector[idx[:, 1]]
    lit = (a if times is None else a[0]).max(1) > 0
    assert len(idx) > 1000 and all(lit[sec == s].any() for s in range(len(dg.sector_names)))
    _same(a, b, dtype)
    only = sec == 1                                                  # the first sector has no rows
    _same(F.sector_pe(dg, ctx, idx[only], pos[only], mu["p"], cfg, dtype, times=times),
          F.sector_pe(dg, ctx, idx[only], pos[only], mu["p"], cfg, dtype, times=times, backend="jax"), dtype)
    e = F.sector_pe(dg, ctx, idx[:0], pos[:0], mu["p"], cfg, dtype, times=times, backend="jax")
    assert (e if times is None else e[0]).shape == (0, 2)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tri", [True, False])
def test_sector_pe_native(counters, dtype, tri):
    ctx = _native(counters, tri)
    mu = _muons(1500)
    dg = M.build(TRI if tri else M.Design(n_layers=4, thickness=30.0, width=42.38), counters)
    idx, pos = V.sector_crossings(dg, mu["origin"], mu["direction"])
    cfg = O.OpticsConfig(table_mode="native")
    for times in (None, "q50"):
        a = F.sector_pe(dg, ctx, idx, pos, mu["p"], cfg, dtype, times=times)
        b = F.sector_pe(dg, ctx, idx, pos, mu["p"], cfg, dtype, times=times, backend="jax")
        assert ((a if times is None else a[0]) > 0).any()
        _same(a, b, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_sector_pe_every_mode(counters, dtype):
    """swap.sector_pe with stock (scaled) sectors and a swapped module read natively, on a reference prism table
    (tri_scaled: mapped chords and a per-row factor) or scaled: one device call each, the reference's values."""
    mu = _muons(1500)
    dg0 = M.build(M.Design(), counters)
    reps = ((S.Replacement(profile="triangle", width=40.0, thickness=19.8, optics="native"), None),
            (S.Replacement(profile="triangle", width=30.0, thickness=15.0, optics="scaled"), (19.8, 40.0)),
            (S.Replacement(n_layers=8), None))
    for rep, ref in reps:
        ctx = _native(counters, t=19.8, w=40.0)
        sw = S.build({("A", 1): rep}, dg0, counters)
        sctx = S.context(ctx, sw)
        idx, pos = V.sector_crossings(sw.dg, mu["origin"], mu["direction"])
        perm = np.random.default_rng(6).permutation(len(idx))
        idx, pos = idx[perm], pos[perm]
        swapped = np.isin(sw.dg.sector[idx[:, 1]], [sw.dg.sector_names.index(n) for n in sw.pseudo])
        assert swapped.any()
        for times in (None, "q10"):
            a = S.sector_pe(sw, sctx, idx, pos, mu["p"], O.OpticsConfig(), dtype, times=times, ref_prism=ref)
            b = S.sector_pe(sw, sctx, idx, pos, mu["p"], O.OpticsConfig(), dtype, times=times, ref_prism=ref,
                            backend="jax")
            assert ((a if times is None else a[0])[swapped] > 0).any()       # the swapped module's rows get light
            _same(a, b, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_scores_agree(counters, dtype):
    """The figures of merit with the device light equal the reference's to rounding; "auto" is "jax"."""
    ctx = _ctx(counters)
    ctx.tables = _with_dstat(ctx.tables)
    mu = _muons(2000)
    keys = ("inefficiency", "inefficiency_covered", "uncovered_fraction", "stopped_fraction")
    for tw in (None, TW):
        a = F.evaluate(M.Design(), mu, ctx, F.FomConfig(light_backend="numpy", time_window=tw), dtype=dtype)
        b = F.evaluate(M.Design(), mu, ctx, F.FomConfig(light_backend="jax", time_window=tw), dtype=dtype)
        c = F.evaluate(M.Design(), mu, ctx, F.FomConfig(light_backend="auto", time_window=tw), dtype=dtype)
        assert a["n_crossings"] == b["n_crossings"] and a["inefficiency"] > 0
        for k in keys:
            assert b[k] == pytest.approx(a[k], rel=1e-4 if dtype == np.float32 else 1e-9, abs=1e-12), (tw, k)
            assert c[k] == b[k], (tw, k)
    nom_a = S.nominal(mu, ctx, F.FomConfig(light_backend="numpy"), dtype)
    nom_b = S.nominal(mu, ctx, F.FomConfig(light_backend="jax"), dtype)
    np.testing.assert_allclose(nom_b.scored.pm, nom_a.scored.pm, **_tol(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_scores_through_the_config(counters, dtype):
    """swap.evaluate of a tri_scaled module with the time window: the device light (FomConfig.light_backend) gives
    the reference's figures to rounding."""
    mu = _muons(2000)
    ctx = _native(counters, t=19.8, w=40.0)
    rep = S.Replacement(profile="triangle", width=30.0, thickness=15.0, optics="scaled")
    out = {}
    for lb in ("numpy", "jax"):
        cfg = F.FomConfig(light_backend=lb, time_window=TW)
        nom = S.nominal(mu, ctx, cfg, dtype)
        out[lb] = S.evaluate({("A", 1): rep}, mu, ctx, cfg, dtype, nom=nom, ref_prism=(19.8, 40.0))
    for k in ("inefficiency", "delta_inefficiency", "ly_ratio"):
        assert out["jax"][k] == pytest.approx(out["numpy"][k], rel=1e-4 if dtype == np.float32 else 1e-9,
                                              abs=1e-12), k


def test_light_backend_names(monkeypatch):
    assert O.light_backend("numpy") == "numpy" and O.light_backend("jax") == "jax"
    assert O.light_backend("auto") == "jax"
    monkeypatch.setattr(O, "_TWIN", [False])                        # no twin (JAX alone, or an older package)
    assert O.light_backend("auto") == "numpy"
    with pytest.raises(ValueError):
        O.light_backend("cuda")


def test_device_tables_grow_and_reuse(counters):
    ctx = _ctx(counters)
    t0, t1 = ctx.table_for("A"), ctx.table_for("B")
    O._DEVICE_TABLES.clear()
    a = O.device_tables([t0])
    b = O.device_tables([t1])                                       # grows: the last set plus the new table
    assert [x is y for x, y in zip(b.tables, (t0, t1))] == [True, True]
    assert O.device_tables([t1, t0]) is b and O.device_tables([t0]) is b
    t0b = dataclasses.replace(t0)                                    # a new table object: a new set
    c = O.device_tables([t0b])
    assert c is not b and c.tables[-1] is t0b and a is not b
