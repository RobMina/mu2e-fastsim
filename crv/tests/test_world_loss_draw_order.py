"""Draw-order identity of the library world_loss with crv's former fork (_world_loss_fork_reference): same outputs bit
for bit and the same generator state after the call, on the piece list and on the banded world (mat_order)."""
import numpy as np
import pytest

from crvfastsim import transport as T
from mu2efastsim import transport as core_tr

from _world_loss_fork_reference import world_loss as fork_world_loss


def _piece(name, x0, x1, bottom, top):
    planes = np.array([[1, 0, 0, x1], [-1, 0, 0, -x0], [0, 1, 0, top],
                       [0, -1, 0, -bottom], [0, 0, 1, 3000], [0, 0, -1, 3000]], float)
    return name, planes, np.array([x0, bottom, -3000.]), np.array([x1, top, 3000.])


# first appearance per band differs from the sorted order a banded PieceSet gives; "NoConstants" takes the fallback
# material (CONCRETE_MARS), as the fork's BY_NAME.get(name, CONCRETE_MARS)
PIECES = [_piece("MildSteel", -3000, 3000, 13000, 13200), _piece("G4_Al", -3000, 0, 11000, 11500),
          _piece("CONCRETE_MARS", 0, 3000, 11000, 12500), _piece("NoConstants", -3000, 3000, 9200, 9600),
          _piece("MBOverburden", -1000, 1000, 6500, 8200), _piece("G4_Al", -3000, 3000, 5200, 5300),
          _piece("ShieldingConcrete", -2000, 2000, 5300, 5800)]


def _muons(seed, n=3000):
    g = np.random.default_rng(seed)
    ct = np.sqrt(g.uniform(0.2, 1.0, n))                        # cos^2-like zenith
    ph = g.uniform(0, 2 * np.pi, n)
    st = np.sqrt(1 - ct ** 2)
    d = np.c_[st * np.cos(ph), -ct, st * np.sin(ph)]
    o = np.c_[g.uniform(-2000, 2000, n), np.full(n, 15400.0), g.uniform(-2000, 2000, n)] - 4000 * d * [1, 0, 1]
    p = np.exp(g.uniform(np.log(150.0), np.log(1e5), n))     # many range out in the concrete
    return o, d, p


@pytest.mark.parametrize("banded", [False, True])
@pytest.mark.parametrize("seed", [1, 2])
def test_library_world_loss_repeats_the_fork_draws(banded, seed):
    edges = T.BAND_EDGES_Y
    world = T.banded_world(PIECES, edges) if banded else PIECES
    o, d, p = _muons(seed)
    outs, states = [], []
    for fn in (fork_world_loss, T.world_loss, lambda *a: core_tr.world_loss(*a)):
        rng = np.random.default_rng([7, seed])
        outs.append(fn(rng, o, d, p, world, edges))
        states.append(rng.bit_generator.state)
    ref = outs[0]
    assert 0.01 < (~ref[2]).mean() < 0.99                      # some muons range out, most do not
    for out, state in zip(outs[1:], states[1:]):
        assert state == states[0]
        for a, b in zip(ref, out[:5]):
            np.testing.assert_array_equal(a, b)


def test_banded_order_differs_from_the_sorted_order():
    """The check is not vacuous: without mat_order the banded world draws in another order and the output differs."""
    world = core_tr.BandedWorld(PIECES, T.BAND_EDGES_Y)
    o, d, p = _muons(3)
    a = fork_world_loss(np.random.default_rng(9), o, d, p, T.banded_world(PIECES, T.BAND_EDGES_Y), T.BAND_EDGES_Y)
    b = core_tr.world_loss(np.random.default_rng(9), o, d, p, world, T.BAND_EDGES_Y)
    assert not np.array_equal(a[0], b[0])


def test_banded_world_mat_order_is_the_former_first_appearance_lists():
    """banded_world's mat_order (core first_appearance_order) equals the comprehension crv's banded_world used before."""
    edges = T.BAND_EDGES_Y
    old = [list(dict.fromkeys(q[0] for q in PIECES if q[3][1] >= edges[k + 1] and q[2][1] <= edges[k]))
           for k in range(len(edges) - 1)]
    assert T.banded_world(PIECES, edges).mat_order == old
