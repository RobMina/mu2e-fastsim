"""The vectorised combination check of the NumPy finder fallback in bounded blocks (time windows + index chunks) gives
the per-combination reference result, also when a dense group is split."""
import numpy as np
import pytest

from crvfastsim.reco import coinc as C


def _cluster(rng, per_layer, layers, t_span):
    cuts = C.SectorCuts(8, 10, 20, -6, 6, 3, layers, 0, 250, 0)
    hits, i = [], 0
    for lay in range(4):
        for _ in range(per_layer):
            hits.append(dict(idx=i, layer=lay, x=float(rng.normal(0.0, 30.0)), y=20.0 * lay + float(rng.normal(0, 1)),
                             t=float(rng.uniform(0.0, t_span)), cuts=cuts))
            i += 1
    return hits


@pytest.mark.parametrize("layers,per_layer,t_span", [(4, 12, 400.0), (3, 20, 300.0), (4, 6, 30.0)])
def test_blocked_fallback_matches_reference(layers, per_layer, t_span):
    rng = np.random.default_rng(layers * 100 + per_layer)
    cl = _cluster(rng, per_layer, layers, t_span)
    cfg = C.FinderConfig()
    ref = C._check_coincidence([dict(h) for h in cl], cfg)
    assert ref, "test cluster should have passing combinations"
    for chunk in (7, 64, 2_000_000):
        got = C._check_coincidence_vec([dict(h) for h in cl], cfg, chunk=chunk)
        assert [h["idx"] for h in got] == [h["idx"] for h in ref]
        assert np.allclose([h["maxd"] for h in got], [h["maxd"] for h in ref])


@pytest.mark.parametrize("n_layers,k,per_layer,t_span", [(8, 6, 5, 60.0), (8, 5, 4, 40.0), (5, 3, 8, 200.0)])
def test_more_layers_match_reference(n_layers, k, per_layer, t_span):
    """A design sector with more than 4 layers (k of N): the pruned vectorised search gives the per-combination
    reference (every slope pair checked)."""
    rng = np.random.default_rng(n_layers * 10 + k)
    cuts = C.SectorCuts(8, 10, 20, -6, 6, 3, k, 0, 250, 0)
    cl, i = [], 0
    for lay in range(n_layers):
        for _ in range(per_layer):
            cl.append(dict(idx=i, layer=lay, x=float(rng.normal(0.0, 15.0)), y=10.0 * lay + float(rng.normal(0, 0.5)),
                           t=float(rng.uniform(0.0, t_span)), cuts=cuts))
            i += 1
    cfg = C.FinderConfig()
    ref = C._check_coincidence([dict(h) for h in cl], cfg)
    assert ref, "test cluster should have passing combinations"
    for chunk in (5, 64, 2_000_000):
        got = C._check_coincidence_vec([dict(h) for h in cl], cfg, chunk=chunk)
        assert [h["idx"] for h in got] == [h["idx"] for h in ref]
        assert np.allclose([h["maxd"] for h in got], [h["maxd"] for h in ref])


def test_combos_bounded_and_complete():
    rng = np.random.default_rng(5)
    T = rng.uniform(0, 1000, 400)
    by_layer = [list(range(k, 400, 4)) for k in range(4)]
    blocks = list(C._combos(by_layer, 4, T, 20.0, 1000))
    assert max(len(b) for b in blocks) <= 1000
    got = {tuple(r) for b in blocks for r in b.tolist()}
    # every combination within the time cut is generated (brute force over the 100^4 grid, on times only)
    t = [T[np.array(q)] for q in by_layer]
    want = set()
    for a in range(100):
        for b in np.flatnonzero(np.abs(t[1] - t[0][a]) <= 20):
            for c in np.flatnonzero((np.abs(t[2] - t[0][a]) <= 20) & (np.abs(t[2] - t[1][b]) <= 20)):
                tt = np.array([t[0][a], t[1][b], t[2][c]])
                for d in np.flatnonzero((t[3] >= tt.max() - 20) & (t[3] <= tt.min() + 20)):
                    want.add((by_layer[0][a], by_layer[1][b], by_layer[2][c], by_layer[3][d]))
    assert want and want <= got


@pytest.mark.parametrize("n,opposite,seed", [(3, False, 1), (40, False, 2), (300, True, 3), (900, False, 4),
                                            (900, True, 5)])
def test_find_clusters_matches_loop_reference(n, opposite, seed):
    """Vectorised findClusters: same clusters with members in the same order as the loop reference."""
    rng = np.random.default_rng(seed)
    hits = [dict(idx=i, x=float(rng.uniform(0, 3000)), t=float(rng.uniform(0, 1500)), side=int(rng.integers(2)),
                 maxd=float(rng.choice([50.0, 250.0]))) for i in range(n)]
    for max_dt in (5.0, 20.0, 60.0):
        got = C._find_clusters(hits, max_dt, opposite, 21.4)
        ref = C._find_clusters_ref(hits, max_dt, opposite, 21.4)
        assert [[h["idx"] for h in c] for c in got] == [[h["idx"] for h in c] for c in ref]
