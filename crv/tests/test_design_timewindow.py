"""crvfastsim.design: the finder's coincidence time window (veto.time_window_factor, optics arrival times,
fom.timing_config). Synthetic inputs only."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import optics as O                                # noqa: E402
from crvfastsim.design import veto as V                                  # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402,F401


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


def _factor(times, sig, k, window, pe=200.0, sides=(0,), n_samples=4096, thr=8.0, seed=3):
    """One group: one crossing per layer at the given times (ns) on the given sides, per-end time sd sig."""
    n = len(times)
    pe_s = np.zeros((n, 2))
    pe_s[:, list(sides)] = pe
    t = np.repeat(np.asarray(times, float)[:, None], 2, 1)
    cfg = V.TimeWindowConfig(sigma0=sig, sigma0_chain=sig, c=0.0, offset_sd=0.0, n_samples=n_samples, seed=seed)
    return V.time_window_factor(np.zeros(n, np.int64), np.arange(n), pe_s, t, np.zeros((n, 2)), 1, n,
                                np.array([thr]), np.array([k]), np.array([window]), cfg)[0]


def test_wide_window_is_exactly_one():
    assert _factor([0, 3, 50, 7], 2.0, 3, 1e4) == 1.0


def test_two_layers_match_the_gaussian_difference():
    s, w = 3.0, 5.0
    want = math.erf(w / (2 * s))                    # P(|T1 - T2| <= w), T1 - T2 ~ N(0, 2 s^2)
    got = _factor([0, 0], s, 2, w, n_samples=200_000)
    assert abs(got - want) < 0.005


def test_k_of_n_picks_the_layers_in_time():
    # one late layer: 3 of 4 still fit the window, 4 of 4 never do
    assert _factor([0, 1, 2, 40], 0.01, 3, 10.0) == pytest.approx(1.0)
    assert _factor([0, 1, 2, 40], 0.01, 4, 10.0) == pytest.approx(0.0, abs=1e-12)


def test_sides_are_searched_separately():
    # side 1 has the late layer only on its own times: shift side 1 by hand
    n = 4
    pe_s = np.full((n, 2), 200.0)
    t = np.stack([[0, 1, 2, 3], [0, 1, 2, 40]], 1).astype(float)
    cfg = V.TimeWindowConfig(sigma0=0.01, sigma0_chain=0.01, c=0.0, offset_sd=0.0)
    f = V.time_window_factor(np.zeros(n, np.int64), np.arange(n), pe_s, t, np.zeros((n, 2)), 1, n, np.array([8.0]),
                             np.array([4]), np.array([10.0]), cfg)
    assert f[0] == pytest.approx(1.0)                # side 0 makes the coincidence
    t[:, 0] = [0, 1, 2, 40]
    f = V.time_window_factor(np.zeros(n, np.int64), np.arange(n), pe_s, t, np.zeros((n, 2)), 1, n, np.array([8.0]),
                             np.array([4]), np.array([10.0]), cfg)
    assert f[0] == pytest.approx(0.0, abs=1e-12)


def test_low_light_layers_weight_the_patterns():
    # layer 3 is late and dim: k = 3 of 4 passes through layers 0-2 whenever they fire
    pe = np.array([[200, 0], [200, 0], [200, 0], [9, 0]], float)
    t = np.array([[0, 0], [1, 0], [2, 0], [40, 0]], float)
    cfg = V.TimeWindowConfig(sigma0=0.01, sigma0_chain=0.01, c=0.0, offset_sd=0.0)
    f = V.time_window_factor(np.zeros(4, np.int64), np.arange(4), pe, t, np.zeros((4, 2)), 1, 4, np.array([8.0]),
                             np.array([3]), np.array([10.0]), cfg)
    assert f[0] == pytest.approx(1.0)


def test_jitter_grows_with_photon_variance_over_pe():
    a = _factor([0, 0], 0.0, 2, 4.0, n_samples=50_000)          # no jitter: always in time
    cfg = V.TimeWindowConfig(sigma0=0.0, sigma0_chain=0.0, c=1.0, offset_sd=0.0, n_samples=50_000)
    pe = np.array([[25.0, 0], [25.0, 0]])
    var = np.array([[100.0, 0], [100.0, 0]])                    # sd 10 ns photons, 25 PE -> 2 ns per end
    f = V.time_window_factor(np.zeros(2, np.int64), np.arange(2), pe, np.zeros((2, 2)), var, 1, 2,
                             np.array([8.0]), np.array([2]), np.array([4.0]), cfg)
    assert a == 1.0 and abs(f[0] - math.erf(4.0 / (2 * 2.0))) < 0.01


def test_feb_phase_is_shared_within_a_feb():
    # two layers, no other jitter: on one FEB the phase cancels, on two FEBs |U1 - U2| <= W has 1 - (1 - W / P)^2
    pe = np.array([[200.0, 0], [200.0, 0]])
    cfg = V.TimeWindowConfig(sigma0=0.0, sigma0_chain=0.0, c=0.0, offset_sd=0.0, n_samples=100_000,
                             feb_phase_ns=12.5)
    args = (np.zeros(2, np.int64), np.arange(2), pe, np.zeros((2, 2)), np.zeros((2, 2)), 1, 2, np.array([8.0]),
            np.array([2]), np.array([5.0]), cfg)
    assert V.time_window_factor(*args, feb=np.array([7, 7]))[0] == 1.0
    got = V.time_window_factor(*args, feb=np.array([7, 8]))[0]
    assert abs(got - (1 - (1 - 5.0 / 12.5) ** 2)) < 0.005
    # both ends lit: the phase is common to both sides, so the union is not 1 - (1 - P_side)^2
    both = V.time_window_factor(*((args[0], args[1], np.full((2, 2), 200.0)) + args[3:]), feb=np.array([7, 8]))[0]
    assert abs(both - got) < 1e-12
    # a layer split over two FEBs takes the PE-weighted phase
    pe3 = np.array([[100.0, 0], [100.0, 0], [200.0, 0]])
    f = V.time_window_factor(np.zeros(3, np.int64), np.array([0, 0, 1]), pe3, np.zeros((3, 2)), np.zeros((3, 2)), 1,
                             2, np.array([8.0]), np.array([2]), np.array([20.0]), cfg, feb=np.array([1, 2, 1]))
    assert f[0] == 1.0


def test_offline_bar_index_orders_segments_before_modules(counters):
    from crvfastsim.design import module as M
    dg = M.build(M.Design(max_length=1100.0), counters)
    ix = F.offline_bar_index(dg)
    assert sorted(ix) == list(range(dg.nbars))
    key = np.stack([dg.sector, dg.segment, dg.module, dg.layer, dg.counter], 1)[np.argsort(ix)]
    assert all(tuple(a) < tuple(b) for a, b in zip(key[:-1], key[1:]))


def test_p_miss_timing_none_and_wide_window_unchanged():
    rng = np.random.default_rng(0)
    m = 400
    track = rng.integers(0, 100, m)
    sector = rng.integers(0, 2, m)
    layer = rng.integers(0, 4, m)
    pe = rng.uniform(0, 30, (m, 2))
    a, (_, _, pa) = V.p_miss(100, track, sector, layer, pe, np.array([4, 4]), np.array([8.0, 8.0]), np.array([3, 3]))
    tim = dict(t=rng.normal(0, 3, (m, 2)), var=np.full((m, 2), 4.0), window=np.array([1e5, 1e5]),
               cfg=V.TimeWindowConfig())
    b, (_, _, pb) = V.p_miss(100, track, sector, layer, pe, np.array([4, 4]), np.array([8.0, 8.0]),
                             np.array([3, 3]), timing=tim)
    assert np.array_equal(a, b) and np.array_equal(pa, pb)
    tim["window"] = np.array([2.0, 2.0])
    c, _ = V.p_miss(100, track, sector, layer, pe, np.array([4, 4]), np.array([8.0, 8.0]), np.array([3, 3]),
                    timing=tim)
    assert np.all(c >= a - 1e-15) and np.any(c > a)


def test_delay_at_reads_bins_and_extends_the_table():
    tab = O.TableModel("t", np.ones((1, 1, 2)), np.array([0.0, 1.0]), np.array([0.0, 1.0]),
                       np.array([-10.0, 0.0, 10.0]), (1.0, 1.0, 10.0), 4000.0, 0, inv_v=0.01,
                       dstat={"mean": np.array([[[3.0, 5.0]]]), "m2": np.array([[[10.0, 26.0]]]),
                              "q10": np.array([[[1.0, 2.0]]]), "q50": np.array([[[2.5, 4.5]]])})
    x, y = np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5])
    d = np.array([5.0, 15.0, 115.0])                    # first bin, second bin, 100 mm beyond the last bin centre
    np.testing.assert_allclose(tab.delay_at(x, y, d, "mean"), [3.0, 5.0, 5.0 + 0.01 * 100])
    np.testing.assert_allclose(tab.delay_at(x, y, d, "m2"), [10.0, 26.0, 26.0 + 2 * 5.0 * 1.0 + 1.0])
    np.testing.assert_allclose(tab.prob_at(x, y, d), [1.0, 1.0, math.exp(-100 / 4000.0)])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_evaluate_with_time_window(counters, dtype):
    ctx, mu = _ctx(counters), _muons(3000)
    base = F.evaluate(F.M.Design(), mu, ctx, F.FomConfig(finder_cuts=False), dtype=dtype)
    wide = F.evaluate(F.M.Design(), mu, ctx, F.FomConfig(finder_cuts=False, time_window=V.TimeWindowConfig(
        windows=(("A", 1e5), ("B", 1e5)))), dtype=dtype)
    assert wide["inefficiency"] == base["inefficiency"]
    tight = F.evaluate(F.M.Design(), mu, ctx, F.FomConfig(finder_cuts=False, time_window=V.TimeWindowConfig(
        sigma0=3.0, sigma0_chain=3.0, windows=(("A", 0.5), ("B", 0.5)))), dtype=dtype)
    assert tight["inefficiency"] > base["inefficiency"]
    with pytest.raises(ValueError, match="unknown sectors"):
        F.evaluate(F.M.Design(), mu, ctx, F.FomConfig(time_window=V.TimeWindowConfig(windows=(("Z", 1.0),))),
                   dtype=dtype)


def _two_layer(chain, sig=3.0, w=5.0, pe=(200.0, 200.0), n_samples=100_000, **kw):
    pe_s = np.array([[pe[0], 0.0], [pe[1], 0.0]])
    cfg = V.TimeWindowConfig(sigma0=sig, sigma0_chain=sig, c=0.0, offset_sd=0.0, n_samples=n_samples, **kw)
    return V.time_window_factor(np.zeros(2, np.int64), np.arange(2), pe_s, np.zeros((2, 2)), np.zeros((2, 2)), 1, 2,
                                np.array([8.0]), np.array([2]), np.array([w]), cfg,
                                chain=np.full(2, chain))[0]


def test_single_counters_offer_one_hit_per_sipm():
    # a prism chain is one hit per layer; a single counter gives each SiPM pulse, and the finder picks the pair in time
    s, w = 3.0, 5.0
    assert abs(_two_layer(True, s, w) - math.erf(w / (2 * s))) < 0.005
    rng = np.random.default_rng(5)
    a, b = rng.normal(0, s, (400_000, 2)), rng.normal(0, s, (400_000, 2))
    want = (np.abs(a[:, :, None] - b[:, None, :]) <= w).any((1, 2)).mean()
    got = _two_layer(False, s, w)
    assert got > math.erf(w / (2 * s)) + 0.05 and abs(got - want) < 0.006


def test_dim_single_counter_ends_give_no_hits():
    # layer 0 has a bright and a dim counter: the dim end (below candidate_min_frac x threshold) offers no pulses
    pe_s = np.array([[200.0, 0], [2.0, 0], [200.0, 0]])
    t = np.array([[30.0, 0], [0.0, 0], [0.0, 0]])                # only the dim end is in time with layer 1
    cfg = V.TimeWindowConfig(sigma0=0.01, sigma0_chain=0.01, c=0.0, offset_sd=0.0)
    args = (np.zeros(3, np.int64), np.array([0, 0, 1]), pe_s, t, np.zeros((3, 2)), 1, 2, np.array([8.0]),
            np.array([2]), np.array([5.0]), cfg)
    assert V.time_window_factor(*args, chain=np.zeros(3, bool))[0] == pytest.approx(0.0, abs=1e-12)
    cfg_all = V.TimeWindowConfig(sigma0=0.01, sigma0_chain=0.01, c=0.0, offset_sd=0.0, candidate_min_frac=0.0)
    assert V.time_window_factor(*(args[:-1] + (cfg_all,)), chain=np.zeros(3, bool))[0] == pytest.approx(1.0)


def test_keyed_random_numbers_are_uniform_and_normal():
    key = V.track_keys(np.arange(6.0).reshape(2, 3), np.eye(3)[:2], np.array([100.0, 200.0]))
    assert key.dtype == np.uint64 and key[0] != key[1]
    u = V._keyed_uniform(key, 0, (20_000, 3))
    assert u.shape == (2, 20_000, 3) and (u > 0).all() and (u < 1).all()
    assert abs(u.mean() - 0.5) < 0.005 and abs(u.var() - 1 / 12) < 0.002
    z = V._keyed_normal(key, 1, (20_000, 2))
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1.0) < 0.02
    # an element's value depends on its key and indices only, not on the array's width
    np.testing.assert_array_equal(V._keyed_uniform(key, 0, (5, 2)), V._keyed_uniform(key, 0, (5, 7))[:, :, :2])
    np.testing.assert_array_equal(V._keyed_normal(key, 1, (5, 2, 3)), V._keyed_normal(key, 1, (5, 2, 9))[..., :3])


def test_keyed_samples_match_the_gaussian_difference():
    s, w = 3.0, 5.0
    pe_s = np.array([[200.0, 0.0], [200.0, 0.0]])
    cfg = V.TimeWindowConfig(sigma0=s, sigma0_chain=s, c=0.0, offset_sd=0.0, n_samples=200_000)
    got = V.time_window_factor(np.zeros(2, np.int64), np.arange(2), pe_s, np.zeros((2, 2)), np.zeros((2, 2)), 1, 2,
                               np.array([8.0]), np.array([2]), np.array([w]), cfg,
                               key_g=np.array([12345], np.uint64))[0]
    assert abs(got - math.erf(w / (2 * s))) < 0.005


def test_keyed_samples_do_not_depend_on_the_batch():
    """With track keys a group's factor is the same alone, in a batch, or with the batch reordered (a subset rescore
    reproduces the full one); without keys the samples follow the batch order."""
    times = [[0.0, 4.0, 1.0], [0.0, 6.0, 2.0], [0.0, 3.0, 5.0]]
    keys = np.array([11, 22, 33], np.uint64)
    cfg = V.TimeWindowConfig(sigma0=2.0, sigma0_chain=2.0, c=0.0, offset_sd=0.0, n_samples=256, feb_phase_ns=12.5)

    def run(groups, keyed=True):
        gi = np.repeat(np.arange(len(groups)), 3)
        lay = np.tile(np.arange(3), len(groups))
        t = np.repeat(np.concatenate([times[g] for g in groups])[:, None], 2, 1)
        pe = np.tile([[30.0, 30.0]], (len(gi), 1))
        feb = np.tile([0, 0, 1], len(groups))
        ng = len(groups)
        return V.time_window_factor(gi, lay, pe, t, np.zeros((len(gi), 2)), ng, 3, np.full(ng, 8.0), np.full(ng, 2),
                                    np.full(ng, 3.0), cfg, feb=feb, key_g=keys[groups] if keyed else None)

    full = run([0, 1, 2])
    assert (full < 1).all()
    for g in range(3):
        assert run([g])[0] == full[g]
    np.testing.assert_array_equal(run([2, 0, 1]), full[[2, 0, 1]])
    assert run([1], keyed=False)[0] != run([0, 1, 2], keyed=False)[1]


def _random_groups(seed=5, ng=60, nmax=4):
    rng = np.random.default_rng(seed)
    n_per = rng.integers(1, 9, ng)
    gi = np.repeat(np.arange(ng), n_per)
    m = len(gi)
    lay = rng.integers(0, nmax, m)
    pe = rng.uniform(2.0, 60.0, (m, 2)) * (rng.random((m, 2)) > 0.1)
    t = rng.normal(0.0, 4.0, (m, 1)) + rng.normal(0.0, 1.0, (m, 2))
    var = rng.uniform(0.0, 20.0, (m, 2))
    return dict(gi=gi, layer=lay, pe_sides=pe, t_sides=t, var_sides=var, ng=ng, nmax=nmax,
                thr_g=np.full(ng, 8.0), k_g=rng.integers(2, 4, ng), window_g=rng.uniform(3.0, 10.0, ng),
                feb=rng.integers(0, 3, m), chain=rng.random(m) < 0.4,
                key_g=rng.integers(1, 1 << 62, ng).astype(np.uint64))


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize("phase", [0.0, 12.5])
def test_jax_window_matches_numpy(keyed, phase):
    """backend "jax" (timewindow_jax): the same samples and window logic, equal up to float rounding; 300 groups
    span several of numpy's chunks (unkeyed, its rng stream is drawn per chunk)."""
    pytest.importorskip("jax")
    a = _random_groups(ng=300)
    if not keyed:
        a["key_g"] = None
    cfg = V.TimeWindowConfig(n_samples=128, feb_phase_ns=phase, offset_sd=0.5 if phase else 0.0)
    f_np = V.time_window_factor(cfg=cfg, **a)
    f_jx = V.time_window_factor(cfg=cfg, backend="jax", **a)
    assert (f_np < 1).sum() > 10
    np.testing.assert_allclose(f_jx, f_np, rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError):
        V.time_window_factor(cfg=cfg, backend="cuda", **a)


def test_jax_window_does_not_depend_on_the_batch():
    pytest.importorskip("jax")
    a = _random_groups(seed=9, ng=24)
    cfg = V.TimeWindowConfig(n_samples=64, feb_phase_ns=12.5)
    full = V.time_window_factor(cfg=cfg, backend="jax", **a)
    sub = np.array([3, 17, 5])
    keep = np.isin(a["gi"], sub)
    remap = np.full(a["ng"], -1)
    remap[sub] = np.arange(len(sub))
    b = dict(a, gi=remap[a["gi"][keep]], layer=a["layer"][keep], pe_sides=a["pe_sides"][keep],
             t_sides=a["t_sides"][keep], var_sides=a["var_sides"][keep], feb=a["feb"][keep], chain=a["chain"][keep],
             ng=len(sub), thr_g=a["thr_g"][sub], k_g=a["k_g"][sub], window_g=a["window_g"][sub], key_g=a["key_g"][sub])
    np.testing.assert_array_equal(V.time_window_factor(cfg=cfg, backend="jax", **b), full[sub])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_evaluate_time_window_backends_agree(counters, dtype):
    pytest.importorskip("jax")
    ctx, mu = _ctx(counters), _muons(3000)
    tw = V.TimeWindowConfig(sigma0=3.0, sigma0_chain=3.0, windows=(("A", 2.0), ("B", 2.0)))
    r = {be: F.evaluate(F.M.Design(), mu, ctx, F.FomConfig(time_window=tw, time_window_backend=be,
                                                           p_miss_backend="numpy"), dtype=dtype)
         for be in ("numpy", "jax")}                                     # host p_miss: its time window backend
    assert F.FomConfig().time_window_backend == "auto"
    assert F.evaluate(F.M.Design(), mu, ctx, F.FomConfig(time_window=tw, p_miss_backend="numpy"),
                      dtype=dtype)["inefficiency"] == r["jax"]["inefficiency"]   # auto is jax when installed
    with pytest.raises(ValueError):
        F.evaluate(F.M.Design(), mu, ctx, F.FomConfig(time_window=tw, time_window_backend="cuda"), dtype=dtype)
    assert r["jax"]["inefficiency"] == pytest.approx(r["numpy"]["inefficiency"], rel=1e-12)
    assert r["jax"]["inefficiency"] > F.evaluate(F.M.Design(), mu, ctx, F.FomConfig(), dtype=dtype)["inefficiency"]


def test_jax_keyed_draws_are_the_numpy_ones():
    """timewindow_jax draws the keyed uniforms bit for bit as veto._keyed_uniform, the normals to an ulp."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from crvfastsim.design import timewindow_jax as TJ
    kk = V._mix(np.arange(1, 40, dtype=np.uint64))
    s_, sd, j_ = np.meshgrid(np.arange(8, dtype=np.uint64), np.arange(2, dtype=np.uint64),
                             np.arange(16, dtype=np.uint64), indexing="ij")
    ctr = (s_ << np.uint64(40)) | (sd << np.uint64(20)) | j_
    for stream in (0, 2, 3):
        np.testing.assert_array_equal(np.asarray(TJ._uniform(jnp.asarray(kk), stream, jnp.asarray(ctr))),
                                      V._keyed_uniform(kk, stream, (8, 2, 16)))
    np.testing.assert_allclose(np.asarray(TJ._normal(jnp.asarray(kk), 1, jnp.asarray(ctr))),
                               V._keyed_normal(kk, 1, (8, 2, 16)), rtol=1e-13, atol=1e-13)


class _NoReuse(O.TableModel):
    """Every prob_at / delay_at call looks its bins up again (the lookups before bins= existed)."""
    def bins(self, x, y, d):
        return None


def _random_table(rng, fold_x=True, fold_y=False, half=(9.75, 24.75, 2000.0), cls=O.TableModel):
    nx, ny, nz = 7, 9, 41
    ex = np.linspace(0 if fold_x else -half[0], half[0], nx + 1)
    ey = np.linspace(0 if fold_y else -half[1], half[1], ny + 1)
    ez = np.linspace(-half[2], half[2], nz + 1)
    sh = (nx, ny, nz)
    m = rng.uniform(5, 40, sh)
    dstat = {"mean": m, "m2": m * m + rng.uniform(1, 9, sh), "q10": 0.5 * m, "q50": 0.9 * m}
    return cls("r", rng.uniform(0, 1e-3, sh), ex, ey, ez, half, 4000.0, 0, fold_x, fold_y, 1 / 170.0, dstat)


def _chords(rng, n, hl):
    a = rng.uniform(-1, 1, (n, 3)) * hl
    b = rng.uniform(-1, 1, (n, 3)) * hl
    a[:, 0], b[:, 0] = -hl[0], hl[0]
    return a, b, np.broadcast_to(hl, (n, 3)), rng.uniform(200, 5000, n)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("stat", ["mean", "q50"])
def test_one_bin_lookup_per_fiber_gives_the_same_light_and_times(dtype, stat):
    rng = np.random.default_rng(11)
    tab = _random_table(rng)
    ref = _NoReuse(**{k: getattr(tab, k) for k in tab.__dataclass_fields__})
    hl = np.array([10.0, 25.0, 2200.0])                 # 200 mm of the chords' length lie beyond the table
    a, b, h, p = _chords(rng, 500, hl)
    got = O.expected_pe(a, b, h, p, tab, 10.0, 1.8, 1.4, (0, 1), dtype=dtype, times=stat)
    want = O.expected_pe(a, b, h, p, ref, 10.0, 1.8, 1.4, (0, 1), dtype=dtype, times=stat)
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and np.array_equal(g, w)
    assert np.array_equal(O.expected_pe(a, b, h, p, tab, 10.0, 1.8, 1.4, (1,), dtype=dtype),
                          O.expected_pe(a, b, h, p, ref, 10.0, 1.8, 1.4, (1,), dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("tri", [False, True])
def test_one_bin_lookup_per_fiber_in_native_tables(dtype, tri):
    rng = np.random.default_rng(12)
    hl = np.array([10.0, 25.0, 2200.0])
    tab = _random_table(rng, fold_x=not tri, fold_y=tri, half=(hl[0] - 0.25, hl[1] - 0.25, 2000.0))
    ref = _NoReuse(**{k: getattr(tab, k) for k in tab.__dataclass_fields__})
    a, b, h, p = _chords(rng, 500, hl)
    orient = rng.choice([-1, 1], 500) if tri else np.zeros(500, int)
    got = O.expected_pe_native(a, b, h, p, tab, 10.0, 1.4, (0, 1), orient, dtype=dtype, times="q50")
    want = O.expected_pe_native(a, b, h, p, ref, 10.0, 1.4, (0, 1), orient, dtype=dtype, times="q50")
    for g, w in zip(got, want):
        assert g.dtype == w.dtype and np.array_equal(g, w)


def test_groups_of_one_track_draw_independent_samples(monkeypatch):
    """Each coincidence group of a track is keyed by the track and its group (the first sector's name), so two groups of
    one muon do not share their jitter and phase samples (shared samples correlate the group factors and bias the
    product of misses up); the same group keeps its key when the design numbers its sectors differently."""
    seen = []
    real = V.time_window_factor

    def spy(*a, **k):
        seen.append(np.array(a[13]))                     # key_g
        return real(*a, **k)

    monkeypatch.setattr(V, "time_window_factor", spy)
    pe = np.full((4, 2), 200.0)
    tim = dict(t=np.zeros((4, 2)), var=np.full((4, 2), 4.0), window=np.array([5.0, 5.0]), cfg=V.TimeWindowConfig(),
               key=np.full(4, 123, np.uint64), salt=V.name_salts(["A", "B"]))
    V.p_miss(1, np.zeros(4, np.int64), np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), pe, np.array([2, 2]),
             np.array([8.0, 8.0]), np.array([2, 2]), timing=tim)
    assert len(seen[-1]) == 2 and seen[-1][0] != seen[-1][1]
    key_b = seen[-1][1]
    tim1 = dict(tim, t=np.zeros((2, 2)), var=np.full((2, 2), 4.0), window=np.array([5.0]),
                key=np.full(2, 123, np.uint64), salt=V.name_salts(["B"]))
    V.p_miss(1, np.zeros(2, np.int64), np.zeros(2, np.int64), np.array([0, 1]), pe[:2], np.array([2]),
             np.array([8.0]), np.array([2]), timing=tim1)
    assert seen[-1][0] == key_b                          # group B alone, now sector 0: the same key
    tim.pop("salt")                                       # no names: salted by the group index, still distinct
    V.p_miss(1, np.zeros(4, np.int64), np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), pe, np.array([2, 2]),
             np.array([8.0, 8.0]), np.array([2, 2]), timing=tim)
    assert seen[-1][0] != seen[-1][1]


def test_sub_track_keys_follow_the_line_not_the_stack():
    """Sub-tracks are the stack's weighted alternatives of one line (straight or replica): they share the line's key,
    and a line keeps its key when another design's stack splits the muon's lines differently."""
    from types import SimpleNamespace
    from crvfastsim.design import below as BL
    mu = dict(origin=np.array([[0.0, 6000.0, 0.0]]), direction=np.array([[0.0, -1.0, 0.0]]), p=np.array([1000.0]))
    a = BL.sub_track_keys(mu, SimpleNamespace(rep_muon=np.zeros(4, np.int64), sub_rep=np.array([0, 0, 1, 2])))
    b = BL.sub_track_keys(mu, SimpleNamespace(rep_muon=np.zeros(4, np.int64), sub_rep=np.array([0, 1, 2, 2])))
    assert a[0] == a[1] and b[2] == b[3]
    assert [a[0], a[2], a[3]] == [b[0], b[1], b[2]] and len({a[0], a[2], a[3]}) == 3
    old = BL.sub_track_keys(mu, SimpleNamespace(rep_muon=np.zeros(4, np.int64), sub_rep=None))
    assert len(set(old.tolist())) == 4 and old[0] == a[0]
