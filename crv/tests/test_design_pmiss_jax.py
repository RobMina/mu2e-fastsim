"""crvfastsim.design.pmiss_jax: veto.p_miss on the device (p_miss backend "jax") against its host twin (backend
"numpy"). The inputs are the ones fom.evaluate passes to p_miss (recorded with a spy), so groups, finder cuts and the
time window see real crossings. Bound (pmiss_jax docstring): |P_miss - host| <= 1e-12 per track, the same rows.
The float32/float64 parameters are the chain dtype; the device precision mode (MU2EFS_DEVICE_FLOAT) is the CI lane's
(float64 per PR, float32 in the nightly lane); P_miss is float64 in both."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
pytest.importorskip("jax")
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import pmiss_jax as PJ                            # noqa: E402
from crvfastsim.design import veto as V                                  # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402
from test_design_triangle import NATIVE, TRI, _native_ctx                # noqa: E402

BOUND = 1e-12


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


def _record(monkeypatch, design, mu, ctx, cfg, dtype):
    """The arguments of every p_miss call fom.evaluate makes (backend numpy), and the evaluation."""
    calls = []
    real = V.p_miss

    def spy(*a, **k):
        calls.append((a, dict(k)))
        return real(*a, **k)
    monkeypatch.setattr(V, "p_miss", spy)
    res = F.evaluate(design, mu, ctx, F.dataclasses.replace(cfg, p_miss_backend="numpy"), dtype=dtype)
    monkeypatch.setattr(V, "p_miss", real)
    assert calls
    return calls, res


def _args(a, k):
    names = ("n_tracks", "track", "sector", "layer", "pe_sides", "n_layers_sec", "thr_sec", "k_sec", "finder",
             "group", "timing", "tw_cache", "backend")
    d = dict(zip(names, a))
    d.update(k)
    d.pop("backend", None)
    d.pop("tw_cache", None)
    return d


def _compare(calls, need_lt1=10):
    n_lt1 = 0
    for a, k in calls:
        d = _args(a, k)
        pm_h, (t_h, s_h, pc_h) = V.p_miss(**d, backend="numpy")
        pm_d, (t_d, s_d, pc_d) = V.p_miss(**d, backend="jax")
        assert pm_d.dtype == np.float64 and pm_d.shape == pm_h.shape
        np.testing.assert_array_equal(t_d, t_h)
        np.testing.assert_array_equal(s_d, s_h)
        assert np.max(np.abs(pm_d - pm_h), initial=0.0) <= BOUND
        assert np.max(np.abs(pc_d - pc_h), initial=0.0) <= BOUND
        n_lt1 += int((pm_h < 1).sum())
    assert n_lt1 >= need_lt1


TW = V.TimeWindowConfig(sigma0=3.0, sigma0_chain=3.0, windows=(("A", 2.0), ("B", 2.0)))
TW_PHASE = V.TimeWindowConfig(sigma0=3.0, sigma0_chain=3.0, windows=(("A", 4.0), ("B", 4.0)), **V.OFFLINE_MC)
ARMS = {
    "kofn": F.FomConfig(finder_cuts=False),
    "finder": F.FomConfig(),
    "groups": F.FomConfig(coincidence_groups=(("B", "A"),)),
    "window": F.FomConfig(time_window=TW),
    "window_groups": F.FomConfig(time_window=TW, coincidence_groups=(("B", "A"),)),
    "window_phase": F.FomConfig(time_window=TW_PHASE),
    "thresholds": F.FomConfig(time_window=TW, extra_pe_thresholds=(4.0, 12.0)),
    "xcorr": F.FomConfig(finder_arms=("corrected",)),
}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("arm", sorted(ARMS))
def test_device_p_miss_matches_host(monkeypatch, counters, arm, dtype):
    ctx, mu = _ctx(counters), _muons(3000)
    calls, _ = _record(monkeypatch, M.Design(), mu, ctx, ARMS[arm], dtype)
    _compare(calls)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("arm", ["finder", "window", "most_lit_prisms"])
def test_device_p_miss_matches_host_on_prisms(monkeypatch, counters, arm, dtype):
    ctx, mu = _native_ctx(counters), _muons(3000)          # prisms: native optics on synthetic prism tables
    cfg = {"finder": NATIVE, "window": F.dataclasses.replace(NATIVE, time_window=TW),
           "most_lit_prisms": F.dataclasses.replace(NATIVE, prism_finder_positions="most_lit")}[arm]
    calls, _ = _record(monkeypatch, TRI, mu, ctx, cfg, dtype)
    _compare(calls)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_evaluate_backends_agree_and_auto_is_jax(counters, dtype):
    ctx, mu = _ctx(counters), _muons(3000)
    cfg = F.FomConfig(time_window=TW, coincidence_groups=(("B", "A"),))
    r = {be: F.evaluate(M.Design(), mu, ctx, F.dataclasses.replace(cfg, p_miss_backend=be), dtype=dtype)
         for be in ("numpy", "jax", "auto")}
    assert F.FomConfig().p_miss_backend == "auto"
    assert r["auto"]["inefficiency"] == r["jax"]["inefficiency"]
    assert abs(r["jax"]["inefficiency"] - r["numpy"]["inefficiency"]) <= BOUND
    with pytest.raises(ValueError):
        F.evaluate(M.Design(), mu, ctx, F.dataclasses.replace(cfg, p_miss_backend="cuda"), dtype=dtype)


def test_unsupported_options_stay_on_the_host(monkeypatch, counters):
    ctx, mu = _ctx(counters), _muons(1500)
    calls, _ = _record(monkeypatch, M.Design(), mu, ctx, F.FomConfig(finder_slope_test="line"), np.float64)
    d = _args(*calls[0])
    assert V.p_miss_backend("auto", d["finder"], d["timing"]) == "numpy"
    with pytest.raises(ValueError, match="slope_test"):
        V.p_miss(**d, backend="jax")
    timing = dict(t=np.zeros((1, 2)), var=np.zeros((1, 2)), window=np.ones(2), cfg=TW)
    assert PJ.supported(None, timing) == "time window without track keys"
    assert V.p_miss_backend("auto", None, None) == "jax"


def test_device_p_miss_does_not_depend_on_the_batch(monkeypatch, counters):
    """With track keys, a track's P_miss is the same in any subset of tracks (and so in any block or chunk)."""
    ctx, mu = _ctx(counters), _muons(3000)
    calls, _ = _record(monkeypatch, M.Design(), mu, ctx, F.FomConfig(time_window=TW), np.float64)
    d = _args(*calls[0])
    full, _ = V.p_miss(**d, backend="jax")
    tr = np.asarray(d["track"])
    sub = np.unique(tr)[::3]
    keep = np.isin(tr, sub)
    remap = np.full(d["n_tracks"], -1)
    remap[sub] = np.arange(len(sub))
    tm = dict(d["timing"])
    for k_ in ("t", "var", "feb", "chain", "key"):
        if tm.get(k_) is not None:
            tm[k_] = np.asarray(tm[k_])[keep]
    fd = dict(d["finder"], bar=np.asarray(d["finder"]["bar"])[keep])
    part, _ = V.p_miss(len(sub), remap[tr[keep]], np.asarray(d["sector"])[keep], np.asarray(d["layer"])[keep],
                       np.asarray(d["pe_sides"])[keep], d["n_layers_sec"], d["thr_sec"], d["k_sec"], fd, d["group"],
                       tm, backend="jax")
    np.testing.assert_array_equal(part, full[sub])


def test_ordered_sums_are_numpys():
    """hepsimkernels.device.sums.add_at_ordered / multiply_at_ordered give np.add.at / np.multiply.at bit for bit."""
    import jax.numpy as jnp
    from hepsimkernels.device import sums
    rng = np.random.default_rng(4)
    idx = rng.integers(0, 50, 4000)
    v = rng.normal(0, 1, 4000) * 10.0 ** rng.uniform(-8, 8, 4000)
    ref = np.zeros(50)
    np.add.at(ref, idx, v)
    got = np.asarray(sums.add_at_ordered(jnp.zeros(50), jnp.asarray(idx), jnp.asarray(v)))
    np.testing.assert_array_equal(got, ref)
    w = rng.uniform(0.5, 1.0, 4000)
    ref = np.ones(50)
    np.multiply.at(ref, idx, w)
    got = np.asarray(sums.multiply_at_ordered(jnp.ones(50), jnp.asarray(idx), jnp.asarray(w)))
    np.testing.assert_array_equal(got, ref)
    v2 = np.stack([v, v * w, v ** 2], 1)                    # stacked values (pmiss_jax's shared-cell sums)
    stacked = np.asarray(sums.add_at_ordered(jnp.zeros((50, 3)), jnp.asarray(idx), jnp.asarray(v2)))
    for c in range(3):
        np.testing.assert_array_equal(stacked[:, c],
                                      np.asarray(sums.add_at_ordered(jnp.zeros(50), jnp.asarray(idx),
                                                                     jnp.asarray(v2[:, c]))))


def test_window_capacity_retry_and_host_fallback(monkeypatch, counters):
    """Tiny window tiers and FEB slots: the overflow retry gives the same P_miss; beyond MAX_TIERS, "jax" raises and
    "auto" runs the block on the host."""
    ctx, mu = _ctx(counters), _muons(1500)
    calls, _ = _record(monkeypatch, M.Design(), mu, ctx, F.FomConfig(time_window=TW_PHASE), np.float64)
    monkeypatch.setattr(PJ, "_CAPS", {"KF": 1, "BMAX": 2})
    _compare(calls, need_lt1=1)
    assert PJ._CAPS["BMAX"] > 2 and PJ._CAPS["KF"] > 1                   # the retry ran
    monkeypatch.setattr(PJ, "_CAPS", {"KF": 1, "BMAX": 2})
    monkeypatch.setattr(PJ, "MAX_TIERS", 2)
    d = _args(*calls[0])
    with pytest.raises(PJ.CapacityError):
        V.p_miss(**d, backend="jax")
    np.testing.assert_array_equal(V.p_miss(**d, backend="auto")[0], V.p_miss(**d, backend="numpy")[0])


def test_pad_sizes_are_quarter_octaves():
    """Rows and tracks pad to the smallest 2^k x (1, 1.25, 1.5, 1.75) that holds them (at least 1024): at most 25 %."""
    sizes = [PJ._pad_size(n) for n in range(1, 70_000, 37)]
    assert all(s >= max(n, 1024) and s <= 1.25 * max(n, 1024) for n, s in zip(range(1, 70_000, 37), sizes))
    assert {PJ._pad_size(n) for n in (1025, 1280, 1281, 1536, 1537, 1792, 1793)} == {1280, 1536, 1792, 2048}
    assert PJ._pad_size(1) == 1024 and PJ._pad_size(2 ** 20) == 2 ** 20 and PJ._pad_size(2 ** 20 + 1) == 1310720
