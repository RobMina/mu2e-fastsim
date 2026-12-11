"""NumPy finder fallback at (event, sector type) granularity: find_event(types=...) is the per-type part of the full
result, the vectorised PE filter gives the loop's result on dense events, and the JAX finder redoes only the sector
type that overflowed (the other types keep their device clusters) with the same final clusters."""
import numpy as np
import pytest

from crvfastsim.reco import coinc as C

NB = 8   # bars per sector: 4 layers x 2 counters


def geometry():
    """Two sectors, T1 (type 1) and T2 (type 3), 8 bars each."""
    layer = np.tile(np.repeat(np.arange(4), 2), 2)
    x = np.tile([0., 40.], 8)
    y = layer * 20.
    return C.SectorGeom(np.repeat([0, 1], NB), layer, np.tile([0, 1], 8), x, y,
                        np.column_stack([x, y, np.zeros(16)]), np.array([2, 2]), np.array([1, 3]), ['T1', 'T2'],
                        np.array([-1400., -1400.]), np.array([1400., 1400.]), np.array([True, True]),
                        np.array([True, True]))


def dense_event(rng, n_per_sector=(40, 40), t_span=60.):
    """Random pulses on both sectors (both sides, a few secondary pulses), dense enough to make several clusters."""
    rows = []
    for s, n in enumerate(n_per_sector):
        if n:   # one sure 4-layer coincidence per sector, then random pulses
            rows += [(s * NB + 2 * lay, 0, 110. + lay, 20., 0) for lay in range(4)]
        for _ in range(n):
            rows.append((s * NB + int(rng.integers(NB)), int(rng.integers(4)), 100. + rng.uniform(0, t_span),
                         rng.uniform(2., 30.), int(rng.random() < 0.1)))
    a = np.asarray(rows)
    return dict(idx=np.arange(len(a)), bar=a[:, 0].astype(int), sipm=a[:, 1].astype(int), time=a[:, 2],
                pe=a[:, 3], seq=a[:, 4].astype(int))


def keys(rows):
    return sorted((r['sectortype'], tuple(r['pulses'])) for r in rows)


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_vectorised_pe_filter_and_types_match_reference(seed):
    G, status = geometry(), np.zeros(64, int)
    p = dense_event(np.random.default_rng(seed))
    ref = C.find_event(p, G, status)
    assert len({r['sectortype'] for r in ref}) == 2, 'both sector types should have clusters'
    vec = C.find_event(p, G, status, vectorized=True)
    assert keys(vec) == keys(ref)
    for a, b in zip(sorted(ref, key=lambda r: (r['sectortype'], r['pulses'])),
                    sorted(vec, key=lambda r: (r['sectortype'], r['pulses']))):
        for k in ('pe', 'start', 'end', 'slope', 'avgtime'):
            assert a[k] == b[k]
    for tt in (1, 3):
        part = C.find_event(p, G, status, vectorized=True, types={tt})
        assert keys(part) == [k for k in keys(ref) if k[0] == tt]


def test_pe_filter_blocks_equal_single_block():
    rng = np.random.default_rng(7)
    G, status = geometry(), np.zeros(64, int)
    p = dense_event(rng, (60, 0))
    hits = []
    for i in range(len(p['idx'])):
        hits.append(dict(side=int(p['sipm'][i]) % 2, layer=int(G.layer[p['bar'][i]]),
                         counter=int(G.counter_in_type[p['bar'][i]]), t=float(p['time'][i]), pe=float(p['pe'][i]),
                         cuts=C.EXTRACTED_V04['T1'], idx=i))
    for side in (0, 1):
        whole = [h['idx'] for h in C._pe_filter_vec(hits, side)]
        assert whole == [h['idx'] for h in C._pe_filter_vec(hits, side, chunk=5)]


def test_jax_redoes_only_the_overflowing_type():
    pytest.importorskip('jax')
    from crvfastsim.reco import coinc_jax as J
    G, status = geometry(), np.zeros(64, int)
    rng = np.random.default_rng(11)
    ps = [dense_event(rng, (6, 6), 20.) for _ in range(3)]
    ps[1] = dense_event(rng, (6, 40), 20.)            # type 3 of event 1 overflows H = 16
    ev = np.concatenate([np.full(len(p['idx']), e) for e, p in enumerate(ps)])
    cols = [np.concatenate([p[k] for p in ps]) for k in ('idx', 'bar', 'sipm', 'time', 'pe', 'seq')]
    expected = {(e, r['sectortype'], tuple(sorted(r['pulses']))) for e, p in enumerate(ps)
                for r in C.find_event(p, G, status)}
    out = J.finish(J.find_async(ev, *cols, G, status, tiers=((16, 8, 2),), split=False, with_pos=True))
    assert J.cluster_keys(out) == expected
    assert out['fallback_events'].tolist() == [1]
    assert out['fallback_pairs'].tolist() == [[1, 3]]
