"""The stock slope test of veto.finder_factor follows Offline's CrvCoincidenceFinder: per read-out side, every k-layer
subset and every candidate hit per layer (checkCoincidence + checkCombination), not only the most-lit counter of each
layer with the first or the last layer dropped. Synthetic counters, and one muon's crossings from the stock Geant4 +
Offline cross-check of the layer-offset scan."""
import dataclasses
import itertools
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crvfastsim.design import fom as F                                   # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402
from crvfastsim.design import veto as V                                  # noqa: E402
from test_design import COUNTERS, _ctx, _muons                           # noqa: E402

T3 = dict(lo=-4.0, hi=3.0, msd=3.0, k=3, thr=8.0)   # prolog_v11 CRV-T3: slope window, slope difference, 3 of 4, 8 PE

# A steep CRV-T3 muon (dz/|dy| ~ 3.5) of the uniform 15 mm offset design (layer shifts 0, 15, 30, 45 mm): the model's
# crossed counters, (layer, finder x = z, finder y = y [mm], expected PE side 0, side 1). Geant4 + Offline's stock
# finder makes a 4-layer cluster for it (slope -2.98); the most-lit counters step -4.01, -4.02, -2.27 per layer.
U15_STEEP = np.array([
    (0, 3072.3, 2663.1, 205.2, 401.5), (0, 3020.8, 2663.1, 75.3, 148.1),
    (1, 3005.8, 2692.5, 42.1, 84.2), (1, 2954.4, 2692.5, 211.4, 432.0), (1, 2902.9, 2692.5, 10.2, 21.1),
    (2, 2887.9, 2721.8, 113.8, 230.5), (2, 2836.5, 2721.8, 162.9, 335.0),
    (3, 2770.0, 2751.1, 186.4, 390.1), (3, 2718.7, 2751.1, 94.0, 193.1)])
# Offline's hits of that cluster (counter centres): its 4-layer combinations fail at -4.02, 3-layer ones pass
U15_OFFLINE = np.array([(0, 3020.8, 2663.1), (1, 2954.4, 2692.5), (2, 2836.5, 2721.8), (2, 2887.9, 2721.8),
                        (3, 2770.0, 2751.1)])


def _dg(x, y):
    """A one-sector stand-in for a designed geometry whose finder axes are x = z (width) and y = y (thickness)."""
    n = len(x)
    return types.SimpleNamespace(design=types.SimpleNamespace(tilt_deg=0.0), orient=None,
                                 axes=np.array([[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]]),
                                 sector=np.zeros(n, np.int64),
                                 center=np.stack([np.zeros(n), np.asarray(y, float), np.asarray(x, float)], 1))


def _factor(hits, pe, dtype=np.float64, thr=T3["thr"], k=T3["k"], lo=T3["lo"], hi=T3["hi"], msd=T3["msd"]):
    """finder_factor of one group made of `hits` (layer, x, y) with expected PE per side `pe` [n, 2]."""
    hits = np.asarray(hits, dtype)
    n = len(hits)
    dg = _dg(hits[:, 1], hits[:, 2])
    return V.finder_factor(np.zeros(n, np.int64), hits[:, 0].astype(np.int64), np.arange(n), np.asarray(pe, dtype),
                           dg, np.zeros(1, np.int64), np.array([k]), np.array([lo]), np.array([hi]),
                           np.array([msd]), np.array([0.0]), thr=None if thr is None else np.array([thr]))[0]


def _old_most_lit_test(hits, pe, lo, hi, msd, k):
    """The slope test the model used before (kept here for the comparison only): the most-lit counter of each layer,
    all layers, or the first or the last layer dropped if more than k remain."""
    lay = hits[:, 0].astype(int)
    tot = pe.sum(1)
    pts = np.array([hits[lay == j][tot[lay == j].argmax(), 1:3] for j in np.unique(lay)])

    def ok(p):
        s = np.diff(p[:, 0]) / np.diff(p[:, 1])
        return bool(np.all((s >= lo) & (s <= hi)) and (len(s) < 2 or s.max() - s.min() <= msd))
    return ok(pts) or (len(pts) - 1 >= k and (ok(pts[1:]) or ok(pts[:-1])))


def _brute(hits, lo, hi, msd, m):
    """Offline's checkCoincidence + checkCombination by brute force on one side's hits (layer, x, y): some m-layer
    subset of the hit layers and one hit per layer in it with consecutive slopes in [lo, hi] and spread <= msd (hits
    in fewer than m layers fail; m <= 1 passes with a hit)."""
    by = {}
    for lay, x, y in hits:
        by.setdefault(int(lay), []).append((x, y))
    if not by or len(by) < m:
        return False
    if m <= 1:
        return True
    for sub in itertools.combinations(sorted(by), m):
        for combo in itertools.product(*(by[j] for j in sub)):
            s = [(b[0] - a[0]) / (b[1] - a[1]) for a, b in zip(combo, combo[1:])]
            if all(lo <= v <= hi for v in s) and max(s) - min(s) <= msd:
                return True
    return False


def test_u15_steep_t3_muon_fails_the_most_lit_test_and_passes_offlines():
    """The discordant event: the model's old test rejects the muon whatever layer it drops; Offline's combination
    search over the same crossings finds a passing 3-layer combination, as Offline did on the Geant4 hits."""
    h, pe = U15_STEEP[:, :3], U15_STEEP[:, 3:]
    assert not _old_most_lit_test(h, pe, T3["lo"], T3["hi"], T3["msd"], T3["k"])
    lit = [np.flatnonzero(h[:, 0] == j)[pe[h[:, 0] == j].sum(1).argmax()] for j in range(4)]
    s = np.diff(h[lit, 1]) / np.diff(h[lit, 2])
    np.testing.assert_allclose(s, [-4.01, -4.02, -2.27], atol=0.01)
    # most-lit counters only: no k-subset passes either (two steps of two pitches plus 15 mm are below -4)
    assert not V._combination_ok(np.zeros(4, np.int64), h[lit, 0].astype(np.int64), h[lit, 1], h[lit, 2],
                                 T3["lo"], T3["hi"], T3["msd"], np.array([3]), 1, 4)[0]
    # every candidate counter: layers 0-2 through the less-lit counters of layers 0 and 2 step -2.26, -2.27
    assert _brute(h, T3["lo"], T3["hi"], T3["msd"], T3["k"])
    assert V._combination_ok(np.zeros(len(h), np.int64), h[:, 0].astype(np.int64), h[:, 1], h[:, 2],
                             T3["lo"], T3["hi"], T3["msd"], np.array([3]), 1, 4)[0]
    # Offline's own hits: no 4-layer combination passes, the 3-layer ones do (its cluster is their union)
    o = U15_OFFLINE
    args = (np.zeros(len(o), np.int64), o[:, 0].astype(np.int64), o[:, 1], o[:, 2], T3["lo"], T3["hi"], T3["msd"])
    assert not V._combination_ok(*args, np.array([4]), 1, 4)[0]
    assert V._combination_ok(*args, np.array([3]), 1, 4)[0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_u15_steep_t3_muon_through_finder_factor(dtype):
    h, pe = U15_STEEP[:, :3], U15_STEEP[:, 3:]
    assert _factor(h, pe, dtype) == 1.0
    assert _factor(h, pe, dtype, k=4) == 0.0                     # a 4-of-4 sector would reject it, as Offline
    assert _factor(h, pe, dtype, lo=-2.0) == 0.0                 # and so does a window that excludes its slope


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_hits_of_one_combination_share_a_readout_side(dtype):
    # two layers, slope 1 between the counters; a combination takes its hits from one side (filterHits per side)
    h = np.array([(0, 0.0, 0.0), (1, 30.0, 30.0)])
    assert _factor(h, [[50.0, 50.0], [50.0, 50.0]], dtype, k=2) == 1.0
    assert _factor(h, [[50.0, 0.0], [50.0, 0.0]], dtype, k=2) == 1.0
    assert _factor(h, [[50.0, 0.0], [0.0, 50.0]], dtype, k=2) == 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dim_counters_are_not_finder_hits(dtype):
    # layer 1: a bright counter off the line and a dim one on it; the dim end (below candidate_min_frac x threshold,
    # the time-window model's candidates) is no hit, unless thr is None (every counter with light is a hit)
    h = np.array([(0, 0.0, 0.0), (1, 300.0, 30.0), (1, 30.0, 30.0)])
    pe = [[100.0, 100.0], [100.0, 100.0], [2.0, 2.0]]
    assert _factor(h, pe, dtype, k=2) == 0.0
    assert _factor(h, pe, dtype, k=2, thr=None) == 1.0
    pe[2] = [4.0, 4.0]                                           # at half the 8 PE threshold it is a hit
    assert _factor(h, pe, dtype, k=2) == 1.0


def test_combination_search_is_offlines_brute_force():
    """_combination_ok against Offline's combination loops by brute force on random hit sets (0-3 hits per layer,
    combination size 1-4, random windows and spreads), several groups at once."""
    rng = np.random.default_rng(7)
    n_g, nmax = 400, 4
    rows, want = [], []
    lo = rng.uniform(-6, 0, n_g)
    hi = lo + rng.uniform(0.5, 8, n_g)
    msd = rng.choice([0.5, 1.5, 3.0, np.inf], n_g)
    k = rng.integers(1, 5, n_g)
    for g in range(n_g):
        x0, b = rng.uniform(-500, 500), rng.uniform(-5, 5)
        hits = []
        for j in range(nmax):
            for _ in range(rng.integers(0, 4)):
                y = 29.3 * j
                hits.append((j, x0 + b * y + rng.normal(0, 60), y))
        rows += [(g,) + h for h in hits]
        want.append(_brute(hits, lo[g], hi[g], msd[g], k[g]))
    r = np.array(rows)
    got = V._combination_ok(r[:, 0].astype(np.int64), r[:, 1].astype(np.int64), r[:, 2], r[:, 3], lo, hi, msd, k,
                            n_g, nmax)
    assert np.array_equal(got, np.array(want)) and 0.1 < np.mean(want) < 0.9


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_more_candidate_hits_never_miss_more(counters, dtype, monkeypatch):
    """On the synthetic counters with a uniform 15 mm offset and a zigzag: the combination search over every candidate
    hit misses no muon more often than the search over the most-lit hit of each layer, and counting every lit end as
    a hit (FomConfig.finder_hit_frac 0) misses none more often than the default rule."""
    mu = _muons(3000, seed=31)
    cfg = F.FomConfig(keep_p_miss=True, finder_arms=("off",))
    out = []
    for d in (M.Design(layer_offset=15.0), M.Design(layer_shifts=(0.0, 32.0, 16.0, 48.0))):
        full = F.evaluate(d, mu, _ctx(counters), cfg, dtype=dtype)
        with monkeypatch.context() as mp:
            mp.setattr(V, "FINDER_MAX_HITS", 1)
            lit = F.evaluate(d, mu, _ctx(counters), cfg, dtype=dtype)
        every = F.evaluate(d, mu, _ctx(counters), dataclasses.replace(cfg, finder_hit_frac=0.0), dtype=dtype)
        q, ql, qo = full["p_miss"]["design"], lit["p_miss"]["design"], full["p_miss"]["design|off"]
        qe = every["p_miss"]["design"]                       # every end with light is a hit (FomConfig switch)
        assert np.all(q <= ql + 1e-6) and np.all(qo <= qe + 1e-6) and np.all(qe <= q + 1e-6)
        out.append(full["inefficiency"])
    assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in out)


def test_dtypes_agree_on_a_zigzag(counters):
    mu = _muons(3000, seed=31)
    d = M.Design(layer_shifts=(0.0, 32.0, 16.0, 48.0))
    cfg = dataclasses.replace(F.FomConfig(), keep_p_miss=True)
    r64 = F.evaluate(d, mu, _ctx(counters), cfg, dtype=np.float64)
    r32 = F.evaluate(d, mu, _ctx(counters), cfg, dtype=np.float32)
    assert abs(r32["inefficiency"] - r64["inefficiency"]) <= 2 * r64["inefficiency_err"] + 1e-12
    q32, q64 = r32["p_miss"]["design"], r64["p_miss"]["design"]
    live = np.isfinite(q64)
    assert np.mean(np.abs(q32[live] - q64[live]) > 1e-3) < 0.01
