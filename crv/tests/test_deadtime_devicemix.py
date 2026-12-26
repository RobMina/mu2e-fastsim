"""Device-resident mixing (crvfastsim.deadtime.devicemix): fastmc.draw split into its draws and its overlay keeps the
stock draws and step order; the device overlay of the same donors gives fastmc.overlay's steps (rows, order and the
surrogate's casts) group by group; and the device surrogate fed from it gives the table it gives on the host steps
(and NumPy's), in float64 and float32."""
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crvfastsim.deadtime import devicemix as DMX        # noqa: E402
from crvfastsim.deadtime import fastmc as M             # noqa: E402
from crvfastsim.deadtime import surrogate as S          # noqa: E402
from crvfastsim.deadtime import surrogate_jax as SJ     # noqa: E402
from test_deadtime_fastmc import _pool                  # noqa: E402
from test_deadtime_surrogate import _sample, _units     # noqa: E402
from test_deadtime_surrogate_jax import NDRAWS, _grid, _library, _same   # noqa: E402

DTYPES = ["float64", "float32"]
MODES = ["randomReplace", "sequential"]
LAW = M.StockLaw(empirical=(20000, 26000, 31000))       # ~0.5-4 donors per stream and microbunch


def _draw_reference(pools, n, rng, law, approx, cursor=None):
    """fastmc.draw before the split (the stock order of draws and rows), kept here as the reference."""
    rates = law.rates()
    inten = law.intensity(rng, n)
    mult = rng.poisson(inten[:, None] * np.array([rates[s] for s in M.STREAMS])[None, :])
    cols, evs = [], []
    cursor = dict(cursor or {})
    for js, s in enumerate(M.STREAMS):
        plist = pools[s]
        base = np.r_[0, np.cumsum([p.nevents for p in plist])]
        total = int(mult[:, js].sum())
        if approx.pool_mode == "randomReplace":
            donor = rng.integers(base[-1], size=total)
        else:
            c = cursor.get(s, int(rng.integers(base[-1])))
            donor = (c + np.arange(total)) % base[-1]
            cursor[s] = int((c + total) % base[-1])
        owner = np.repeat(np.arange(n), mult[:, js])
        f = np.searchsorted(base, donor, side="right") - 1
        local = donor - base[f]
        for ip, p in enumerate(plist):
            sel = f == ip
            if not sel.any():
                continue
            a, b = p.first[local[sel]], p.first[local[sel] + 1]
            cnt = b - a
            if cnt.sum() == 0:
                continue
            idx = np.repeat(a - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
            cols.append({k: v[idx] for k, v in p.steps.items()})
            evs.append(np.repeat(owner[sel], cnt))
    steps = {k: np.concatenate([c[k] for c in cols]) for k in cols[0]}
    o = np.argsort(np.concatenate(evs), kind="stable")
    steps = {k: v[o] for k, v in steps.items()}
    steps["event"] = np.concatenate(evs)[o]
    return steps, inten, mult, cursor


def _pools(seed, empty=True):
    """Three files per stream (one without events) with unique bars, some donor events empty."""
    rng = np.random.default_rng(seed)
    pools, nbar = {}, 0
    for s in M.STREAMS:
        pools[s] = []
        for nev in (40, 0, 25):
            lengths = rng.integers(0 if empty else 1, 6, nev)
            p = _pool(s, lengths, rng)
            p.steps["bar"] = p.steps["bar"] + nbar
            nbar += int(lengths.sum())
            pools[s].append(p)
    return pools


@pytest.mark.parametrize("mode", MODES)
def test_split_draw_keeps_the_stock_draws_and_order(mode):
    pools, approx = _pools(1), M.Approximations(pool_mode=mode)
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    cur1 = cur2 = None
    for _ in range(3):                                   # several batches: the cursor carries over
        ref, i1, m1, cur1 = _draw_reference(pools, 17, r1, LAW, approx, cur1)
        got, i2, m2, cur2 = M.draw(pools, 17, r2, LAW, approx, cur2)
        np.testing.assert_array_equal(i1, i2)
        np.testing.assert_array_equal(m1, m2)
        assert cur1 == cur2
        for k in ref:
            np.testing.assert_array_equal(got[k], ref[k], err_msg=k)
    assert r1.random() == r2.random()                    # the same generator state afterwards


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("u", [4, 7])
def test_device_overlay_gives_the_host_steps(dtype, mode, u):
    pools = _pools(2)
    dp = DMX.DevicePools(pools, dtype=dtype, donor_quantum=64)
    n = 30
    inten, mult, donors, _ = M.draw_donors(pools, n, np.random.default_rng(3), LAW, M.Approximations(pool_mode=mode))
    host = M.overlay(pools, n, mult, donors)
    batch = dp.batch(n, mult, donors)
    assert batch.n_steps == len(host["event"]) and batch.n_donors == int(mult.sum())
    ev = np.asarray(host["event"], np.int64)
    edges = np.searchsorted(ev, np.arange(0, n + u, u))
    for g, b0 in enumerate(range(0, n, u)):
        a, b = int(edges[g]), int(edges[g + 1])
        rows = (b - a) + 5                               # padded rows
        st, _ = dp.overlay(batch, b0, u, rows)
        st = jax.device_get(st)
        k = b - a
        assert st["valid"][:k].all() and not st["valid"][k:].any()
        np.testing.assert_array_equal(st["event"][:k], (ev[a:b] - b0).astype(np.int32))
        np.testing.assert_array_equal(st["bar"][:k], host["bar"][a:b].astype(np.int32))
        for c in ("t0", "edep"):
            assert st[c].dtype == np.dtype(dtype)
            np.testing.assert_array_equal(st[c][:k], np.asarray(host[c][a:b], dtype), err_msg=c)
            assert not st[c][k:].any()
        assert not st["event"][k:].any() and not st["bar"][k:].any()


def test_pool_offsets_must_cover_the_steps():
    pools = _pools(6)
    p = pools["MuBeamFlash"][0]
    pools["MuBeamFlash"][0] = M.Pool(p.name, p.stream, {k: v[:-1] for k, v in p.steps.items()}, p.first)
    with pytest.raises(ValueError, match="offsets end at"):
        DMX.DevicePools(pools, dtype="float64")


def test_batch_rejects_donors_outside_their_pool():
    pools = _pools(4)
    dp = DMX.DevicePools(pools, dtype="float64", donor_quantum=64)
    mult = np.zeros((2, 4), np.int64)
    mult[0, 1] = 1
    donors = [np.zeros(0, np.int64), np.array([65]), np.zeros(0, np.int64), np.zeros(0, np.int64)]
    with pytest.raises(ValueError, match="outside its pool"):
        dp.batch(2, mult, donors)
    with pytest.raises(ValueError, match="donors for"):
        dp.batch(2, mult, [np.zeros(0, np.int64)] * 4)


def _sample_pools(seed, nev=60):
    """Pools whose donor events are the microbunches of a gridded synthetic sample (bars of the test geometry)."""
    steps, _, _ = _grid(*_sample(nev, seed))
    ev = np.asarray(steps["event"], np.int64)
    pools, lo = {}, 0
    per = nev // 8
    for s in M.STREAMS:
        pools[s] = []
        for _ in range(2):
            a, b = np.searchsorted(ev, lo), np.searchsorted(ev, lo + per)
            first = np.r_[0, np.cumsum(np.bincount(ev[a:b] - lo, minlength=per))]
            cols = {k: np.zeros(b - a) for k in M.CRV_FIELDS}
            cols.update(bar=np.asarray(steps["bar"][a:b], np.int64), t0=np.asarray(steps["t0"][a:b], float),
                        edep=np.asarray(steps["edep"][a:b], float), pdg=np.full(b - a, 13, np.int64))
            pools[s].append(M.Pool(f"{s}_{lo}", s, cols, first))
            lo += per
    return pools


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("u", [8, 11])
def test_surrogate_from_the_device_overlay_equals_the_host_route(dtype, u):
    lib = _library(S.SurrogateConfig(), 2)
    pools = _sample_pools(31)
    n = 30
    _, timing, _ = _grid(*_sample(n, 32))
    inten, mult, donors, _ = M.draw_donors(pools, n, np.random.default_rng(9), LAW, M.Approximations())
    steps = M.overlay(pools, n, mult, donors)
    draws = np.random.default_rng(7).random(NDRAWS)
    host = SJ.DeviceSurrogate(lib, _units(), dtype=dtype, u=u, rows_quantum=256).apply(steps, timing, draws=draws)
    dev = SJ.DeviceSurrogate(lib, _units(), dtype=dtype, u=u, rows_quantum=256)
    dp = DMX.DevicePools(pools, dtype=dtype, donor_quantum=64)
    out = dev.apply_mixed(dp, dp.batch(n, mult, donors), timing, draws=draws)
    assert len(host["ev"]) > 0
    surrogate_compiles = dev.stats["compiles"] - dp.stats["compiles"]
    again = dev.apply(steps, timing, draws=draws)          # the host route reuses the programs apply_mixed compiled
    assert dev.stats["compiles"] - dp.stats["compiles"] == surrogate_compiles
    for k in again:
        np.testing.assert_array_equal(again[k], host[k], err_msg=k)
    for k in host:
        np.testing.assert_array_equal(out[k], host[k], err_msg=k)
    _same(S.apply(steps, timing, lib, _units(), None, draws=draws), out, dtype)
    prof = dev.stats["profile"]
    assert prof["mix_s"] > 0 and dp.stats["groups"] == -(-n // u)
    # key draws: the same table as apply's for the same seed
    a = SJ.DeviceSurrogate(lib, _units(), dtype=dtype, u=u, rows_quantum=256).apply(steps, timing, seed=4)
    b = dev.apply_mixed(dp, dp.batch(n, mult, donors), timing, seed=4)
    for k in a:
        np.testing.assert_array_equal(b[k], a[k], err_msg=k)


def test_apply_mixed_checks_dtype_and_timing():
    lib = _library(S.SurrogateConfig(), 1)
    pools = _sample_pools(33)
    _, timing, _ = _grid(*_sample(10, 34))
    _, mult, donors, _ = M.draw_donors(pools, 10, np.random.default_rng(1), LAW, M.Approximations())
    dp = DMX.DevicePools(pools, dtype="float32", donor_quantum=64)
    dev = SJ.DeviceSurrogate(lib, _units(), dtype="float64", u=4, rows_quantum=256)
    with pytest.raises(ValueError, match="pools in float32"):
        dev.apply_mixed(dp, dp.batch(10, mult, donors), timing)
    dp64 = DMX.DevicePools(pools, dtype="float64", donor_quantum=64)
    _, mult9, donors9, _ = M.draw_donors(pools, 9, np.random.default_rng(1), LAW, M.Approximations())
    with pytest.raises(ValueError, match="timing rows"):
        dev.apply_mixed(dp64, dp64.batch(9, mult9, donors9), timing)

