"""align.chords: chords of lines through the moved CRV bars (the Mu2e layer of hepsimkernels.boxchord_jax).

Against the host crossings (crvfastsim.crossings) of the CRVGeometry of a translated geometry, against a NumPy slab in
each rotated bar's frame, candidate coverage under moves within the margin, readout distances and times, gradients
against central finite differences in float32 and float64 away from kinks, reverse against forward mode, float32
against float64.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimkernels.boxchord_jax")
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)

from hepsimlib.testing.gradcheck import check_jacobian                     # noqa: E402

import align_fixtures as AF                                                # noqa: E402
from crvfastsim import crossings as X                                      # noqa: E402
from crvfastsim.align import bars as B, chords as C                        # noqa: E402

MARGIN = 12.0


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    L, _ = AF.layout(tmp_path_factory.mktemp("chords"))
    p, u = AF.lines(L, 300)
    return L, p, u, C.plan(L, p, u, margin=MARGIN)


def test_translated_geometry_matches_host_crossings(setup):
    L, p, u, pl = setup
    rng = np.random.default_rng(2)
    for _ in range(3):
        th = AF.theta(L, rng)
        b = B.bars(L, th)
        assert C.covers(L, pl, b)
        ch = C.chords(pl, b)
        xs = X.crossings(p, u, B.moved_geometry(L, th))
        it, bar = xs[:, 0].astype(int), xs[:, 1].astype(int)
        hit = np.asarray(ch.hit)
        assert hit.sum() == len(xs) > 100
        cand = pl.cand
        j = np.array([np.flatnonzero((cand[i] == k) & pl.valid[i])[0] for i, k in zip(it, bar)])
        assert np.all(hit[it, j])
        np.testing.assert_allclose(np.asarray(ch.lam_in)[it, j], xs[:, 2], rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.asarray(ch.lam_out)[it, j], xs[:, 3], rtol=0, atol=1e-8)
        np.testing.assert_allclose(np.asarray(ch.length)[it, j], xs[:, 4], rtol=0, atol=1e-8)


def _numpy_chords(L, th, p, u):
    """[n, nbars] lengths and local entry points by a NumPy slab in each bar's (rotated) frame."""
    c, axes = (np.asarray(x) for x in B.centres(L, th))
    h = L.half_local
    a = np.einsum("bij,nbj->nbi", axes, p[:, None, :] - c[None])
    d = np.einsum("bij,nj->nbi", axes, u)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-h[None] - a) / d, (h[None] - a) / d
    lo, hi = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    hit = hi > lo
    return np.where(hit, hi - lo, 0.0), hit, a + lo[..., None] * d


def test_rotated_geometry_matches_numpy_and_candidates_cover_it(setup):
    L, p, u, pl = setup
    rng = np.random.default_rng(3)
    th = AF.theta(L, rng, rotations=True)
    b = B.bars(L, th)
    assert C.covers(L, pl, b)
    ch = C.chords(pl, b)
    length, hit, loc = _numpy_chords(L, th, p, u)
    got = np.zeros_like(length)
    gl = np.zeros(loc.shape)
    rows = np.repeat(np.arange(len(p)), pl.cand.shape[1])
    v = pl.valid.ravel()
    got[rows[v], pl.cand.ravel()[v]] = np.asarray(ch.length).ravel()[v]
    gl[rows[v], pl.cand.ravel()[v]] = np.asarray(ch.local_in).reshape(-1, 3)[v]
    np.testing.assert_allclose(got, length, rtol=0, atol=1e-8)     # every crossed bar is a candidate, same chord
    np.testing.assert_allclose(gl[hit], loc[hit], rtol=0, atol=1e-8)


def test_readout_distances_and_times(setup):
    L, p, u, pl = setup
    th = AF.theta(L, np.random.default_rng(4), rotations=True)
    ch = C.chords(pl, B.bars(L, th))
    hit = np.asarray(ch.hit)
    hl = L.half_local[pl.cand, 2]
    np.testing.assert_allclose((np.asarray(ch.dist_minus) + np.asarray(ch.dist_plus))[hit], 2 * hl[hit], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(ch.along)[hit],
                               0.5 * (np.asarray(ch.local_in)[..., 2] + np.asarray(ch.local_out)[..., 2])[hit])
    beta = np.full(len(p), 0.99)
    t_in, t_out = C.times(pl, ch, np.zeros(len(p)), beta)
    np.testing.assert_allclose((np.asarray(t_out) - np.asarray(t_in))[hit],
                               np.asarray(ch.length)[hit] / (0.99 * C.C_MM_NS), rtol=1e-12)
    # world entry points: the line point plus lam u
    a, _ = C.world_points(L, pl, ch)
    want = p[:, None, :] + np.asarray(ch.lam_in)[..., None] * u[:, None, :]
    np.testing.assert_allclose(a[hit], want[hit], rtol=0, atol=1e-8)


def _smooth(L, pl, ch, half, margin=2.0):
    """Hit pairs whose entry and exit lie at least margin from every edge of their faces and enter at an angle."""
    li, lo = np.asarray(ch.local_in), np.asarray(ch.local_out)
    fi, fo = np.asarray(ch.face_in), np.asarray(ch.face_out)
    ok = np.asarray(ch.hit).copy()
    for loc, f in ((li, fi), (lo, fo)):
        for k in range(3):
            other = (f // 2) != k
            ok &= ~other | (np.abs(loc[..., k]) <= half[..., k] - margin)
    ok &= np.asarray(ch.length) > 5.0
    return np.argwhere(ok)


def _F(L, pl, th0, dtype, pairs):
    leaves, tree = jax.tree_util.tree_flatten(th0)
    sizes = [int(np.size(x)) for x in leaves]
    flat0 = np.concatenate([np.ravel(x) for x in leaves])
    idx = np.arange(0, len(flat0), 2)
    i, j = pairs[:, 0], pairs[:, 1]

    def F(x):
        flat = jnp.asarray(flat0, dtype).at[idx].add(x[:len(idx)])
        parts = jnp.split(flat, np.cumsum(sizes)[:-1])
        th = jax.tree_util.tree_unflatten(tree, [q.reshape(np.shape(v)) for q, v in zip(parts, leaves)])
        dp = jnp.broadcast_to(x[len(idx):len(idx) + 3], (len(pl.u), 3))
        du = jnp.broadcast_to(jnp.concatenate([x[len(idx) + 3:len(idx) + 4], jnp.zeros(1, dtype),
                                               x[len(idx) + 4:len(idx) + 5]]) * 1e-3, (len(pl.u), 3))   # mrad
        ch = C.chords(pl, B.bars(L, th, dtype), dp, du)
        return jnp.concatenate([ch.length[i, j], ch.local_in[i, j].ravel(), ch.local_out[i, j].ravel(),
                                ch.dist_minus[i, j]])
    return F, len(idx) + 5


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
def test_gradients_match_finite_differences(setup, dtype):
    L, p, u, pl = setup
    th0 = AF.theta(L, np.random.default_rng(5), scale=0.5, rotations=True)
    ch = C.chords(pl, B.bars(L, th0))
    pairs = _smooth(L, pl, ch, L.half_local[pl.cand])[::7][:40]
    assert len(pairs) >= 20
    F, n = _F(L, pl, th0, dtype, pairs)
    F = jax.jit(F)
    x = np.zeros(n, dtype)
    assert F(jnp.asarray(x)).dtype == dtype
    check_jacobian(F, x).assert_ok()


def test_reverse_mode_equals_forward_mode(setup):
    L, p, u, pl = setup
    th0 = AF.theta(L, np.random.default_rng(6), scale=0.5, rotations=True)
    ch = C.chords(pl, B.bars(L, th0))
    pairs = _smooth(L, pl, ch, L.half_local[pl.cand])[::11][:20]
    F, n = _F(L, pl, th0, np.float64, pairs)
    x = jnp.zeros(n)
    jf, jr = np.asarray(jax.jacfwd(F)(x)), np.asarray(jax.jacrev(F)(x))
    np.testing.assert_allclose(jr, jf, rtol=1e-10, atol=1e-10 * np.abs(jf).max())


def test_float32_matches_float64(setup):
    L, p, u, pl = setup
    th = AF.theta(L, np.random.default_rng(7), rotations=True)
    c64 = C.chords(pl, B.bars(L, th, np.float64))
    c32 = C.chords(pl, B.bars(L, th, np.float32))
    assert c32.length.dtype == np.float32
    ok = np.asarray(c64.hit) & np.asarray(c32.hit)
    assert (np.asarray(c64.hit) != np.asarray(c32.hit)).sum() <= 2       # grazing pairs may flip
    np.testing.assert_allclose(np.asarray(c32.length)[ok], np.asarray(c64.length)[ok], rtol=0, atol=2e-3)
    np.testing.assert_allclose(np.asarray(c32.along)[ok], np.asarray(c64.along)[ok], rtol=0, atol=2e-3)


def test_capacity_and_margin_checks(setup):
    L, p, u, pl = setup
    with pytest.raises(ValueError, match="capacity"):
        C.plan(L, p, u, margin=MARGIN, capacity=1)
    th = AF.theta(L, np.random.default_rng(8))._replace(common_offset=np.array([0.0, 2 * MARGIN, 0.0]))
    assert not C.covers(L, pl, B.bars(L, th))
    # line offsets count too: a shift, or a turn whose lever arm over the bars exceeds the margin
    b0 = B.bars(L, B.AlignParams.zeros(L))
    assert C.covers(L, pl, b0) and C.covers(L, pl, b0, dp=np.full(3, 0.1 * MARGIN))
    assert not C.covers(L, pl, b0, dp=np.array([2 * MARGIN, 0.0, 0.0]))
    assert C.covers(L, pl, b0, du=np.array([1e-6, 0.0, 0.0]))
    assert not C.covers(L, pl, b0, du=np.array([0.05, 0.0, 0.0]))
