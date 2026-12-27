"""align.bars: the CRV bar geometry as a JAX function of alignment parameters.

The absolute centres equal, bit for bit, the CRVGeometry rebuilt (geometry.from_offline_config) from the counters file
edited as the parameters say, at nominal and under moves (sector and common offsets, module translations and gaps,
per-sector pitch and stagger); on a synthetic counters file (always) and on the extracted v04 file (when it can be
found or fetched). The displacement form (float32 and float64) equals absolute minus nominal; module rotations match a
NumPy Rodrigues reference; gradients against central finite differences in both dtypes; no recompile when the
parameters change; the displacement bound used for the candidate margin.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)

from hepsimlib.testing.gradcheck import check_jacobian                     # noqa: E402

from crvfastsim import geometry as G                                       # noqa: E402
from crvfastsim.align import bars as B                                      # noqa: E402

V04 = "Offline/Mu2eG4/geom/crv_counters_extracted_v04.txt"

# A small counters file: a 3-module sector with bars along x (EX-like), a 2-module sector with bars along z stacked in
# x (a side sector), and a one-module sector without absorbers between layers (countersOnly).
SYNTH = """
vector<string> crs.sectorNames = {"A", "B", "C"};
int    crs.nLayers = 4;
double crs.scintillatorBarThickness = 19.8;
double crs.scintillatorBarWidth = 51.3;
double crs.layerOffset = 42;
double crs.gapLarge = 0.2;
double crs.gapSmall = 0.05;
double crs.gapBetweenModules = 4.433;
vector<double> crs.gapBetweenLayers = {9.525, 9.525, 9.525};
double crs.scintillatorBarLengthA = 2000;
double crs.scintillatorBarLengthB = 1500;
double crs.scintillatorBarLengthC = 800;
int crs.nModulesA = 3;
int crs.nModulesB = 2;
int crs.nModulesC = 1;
int crs.nCountersPerModuleA = 6;
int crs.nCountersPerModuleB = 4;
int crs.nCountersPerModuleC = 2;
vector<double> crs.firstCounterA = {-3904.00, 4387, 21439.55};
vector<double> crs.firstCounterB = {-2101.37, 3500.25, 22266.18};
vector<double> crs.firstCounterC = {-3509.10, 4649.4, 23026.58};
vector<double> crs.layerDirectionA = {0, 1, 0};
vector<double> crs.layerDirectionB = {1, 0, 0};
vector<double> crs.layerDirectionC = {0, 1, 0};
vector<double> crs.gapDirectionA = {0, 0, 1};
vector<double> crs.gapDirectionB = {0, 1, 0};
vector<double> crs.gapDirectionC = {0, 0, 1};
vector<double> crs.offsetDirectionA = {0, 0, -1};
vector<double> crs.offsetDirectionB = {0, -1, 0};
vector<double> crs.offsetDirectionC = {0, 0, 1};
bool crs.countersOnlyC = true;
"""


def _write(tmp_path, text, name="counters.txt"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


@pytest.fixture(scope="module", params=["synthetic", "v04"])
def case(request, tmp_path_factory):
    if request.param == "synthetic":
        text = SYNTH
    else:
        try:
            text = open(G.find_counters(V04)).read()
        except FileNotFoundError as e:
            pytest.skip(str(e))
    path = _write(tmp_path_factory.mktemp(request.param), text)
    return text, B.layout(path)


def _theta(L, rng, scale=1.0, rotations=False, per_sector=True):
    z = B.AlignParams.zeros(L)
    S, M = L.n_sectors, L.n_modules_max
    th = z._replace(sector_offset=rng.normal(0, 3, (S, 3)) * scale, common_offset=rng.normal(0, 5, 3) * scale,
                    module_offset=rng.normal(0, 1.5, (S, M, 3)) * scale, gap=rng.normal(0, 2, z.gap.shape) * scale)
    if per_sector:
        th = th._replace(gap_small=rng.normal(0, 0.2, S) * scale, gap_large=rng.normal(0, 0.2, S) * scale,
                         layer_offset=rng.normal(0, 0.5, S) * scale)
    if rotations:
        th = th._replace(module_rotation=rng.normal(0, 2.0, (S, M, 3)) * scale)
    return th


def _edited_geometry(tmp_path, text, L, th):
    """The moved bars from edited counters files: one copy per sector when per-sector deltas are present."""
    per_sector = any(np.any(np.asarray(getattr(th, k)) != 0) for k in ("gap_small", "gap_large", "layer_offset"))
    if not per_sector:
        return G.from_offline_config(_write(tmp_path, B.edited_text(text, L, th))).center
    out = np.full((L.nbars, 3), np.nan)
    for s in range(L.n_sectors):
        g = G.from_offline_config(_write(tmp_path, B.edited_text(text, L, th, sector=s), f"s{s}.txt"))
        m = g.sector == s
        out[m] = g.center[m]
    return out


def test_nominal_is_the_file_geometry_bit_for_bit(case):
    _, L = case
    c, axes = B.centres(L, B.AlignParams.zeros(L))
    np.testing.assert_array_equal(np.asarray(c), L.geom.center)
    np.testing.assert_array_equal(np.asarray(axes), np.eye(3)[L.geom.local_to_world])
    b = B.bars(L, B.AlignParams.zeros(L))
    assert np.all(np.asarray(b.delta) == 0)
    rows = np.arange(L.nbars)[:, None]
    np.testing.assert_array_equal(np.asarray(b.half), L.geom.halflen[rows, L.geom.local_to_world])


@pytest.mark.parametrize("per_sector", [False, True], ids=["common-keys", "per-sector-copies"])
def test_moves_equal_the_edited_counters_file_bit_for_bit(case, tmp_path, per_sector):
    text, L = case
    rng = np.random.default_rng(7)
    for _ in range(3):
        th = _theta(L, rng, per_sector=per_sector)
        c, _ = B.centres(L, th)
        want = _edited_geometry(tmp_path, text, L, th)
        np.testing.assert_array_equal(np.asarray(c), want)
        np.testing.assert_array_equal(B.moved_geometry(L, th).center, want)


def test_file_module_offsets_compose_with_moves(tmp_path):
    base = SYNTH + "vector<double> crs.moduleOffsetsA = {0.5, -1.25, 2.0, 0, 0, 0, -0.75, 0.3, 1.1};\n"
    path = _write(tmp_path, base, "base.txt")
    L = B.layout(path)
    plain = G.from_offline_config(_write(tmp_path, SYNTH, "plain.txt"))
    off = np.array([[0.5, -1.25, 2.0], [0, 0, 0], [-0.75, 0.3, 1.1]])
    a = plain.sector == 0
    np.testing.assert_allclose(L.geom.center[a] - plain.center[a], off[plain.module[a]], atol=1e-9)
    np.testing.assert_array_equal(L.geom.center[~a], plain.center[~a])
    np.testing.assert_array_equal(np.asarray(B.centres(L, B.AlignParams.zeros(L))[0]), L.geom.center)
    th = _theta(L, np.random.default_rng(8), per_sector=False)
    np.testing.assert_array_equal(np.asarray(B.centres(L, th)[0]), _edited_geometry(tmp_path, base, L, th))
    with pytest.raises(ValueError):
        G.from_offline_config(_write(tmp_path, SYNTH + "vector<double> crs.moduleOffsetsB = {1, 2};\n", "bad.txt"))


@pytest.mark.parametrize("dtype,atol", [(np.float64, 1e-9), (np.float32, 1e-4)], ids=["float64", "float32"])
def test_displacement_form_equals_absolute_minus_nominal(case, dtype, atol):
    _, L = case
    rng = np.random.default_rng(9)
    for _ in range(3):
        th = _theta(L, rng, rotations=True)
        c, axes = B.centres(L, th)
        b = B.bars(L, AlignCast(th, dtype), dtype)
        assert b.delta.dtype == dtype and b.axes.dtype == dtype
        np.testing.assert_allclose(np.asarray(b.delta, np.float64), np.asarray(c) - L.geom.center, rtol=0, atol=atol)
        np.testing.assert_allclose(np.asarray(b.axes, np.float64), np.asarray(axes), rtol=0, atol=10 * np.finfo(dtype).eps)


def AlignCast(th, dtype):
    return B.AlignParams(*(np.asarray(v, dtype) for v in th))


def _rodrigues(w):
    t = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) if t == 0 else np.eye(3) + np.sin(t) / t * K + (1 - np.cos(t)) / t ** 2 * K @ K


def test_module_rotations_match_a_numpy_reference(case):
    _, L = case
    rng = np.random.default_rng(10)
    th = _theta(L, rng, rotations=True)
    c, axes = (np.asarray(x) for x in B.centres(L, th))
    pos, _ = B.centres(L, th._replace(module_rotation=np.zeros_like(th.module_rotation)))
    pos = np.asarray(pos)
    g = L.geom
    for s in range(L.n_sectors):
        for m in range(L.n_modules[s]):
            sel = (g.sector == s) & (g.module == m)
            R = _rodrigues(1e-3 * np.asarray(th.module_rotation[s, m]))
            piv = pos[sel].mean(0)
            np.testing.assert_allclose(c[sel], piv + (pos[sel] - piv) @ R.T, rtol=0, atol=1e-9)
            np.testing.assert_allclose(axes[sel], np.eye(3)[g.local_to_world[sel]] @ R.T, atol=1e-14)
    # orthonormal axes; the series and the closed form of R - I agree across the switch
    np.testing.assert_allclose(np.einsum("nij,nkj->nik", axes, axes), np.broadcast_to(np.eye(3), axes.shape),
                               atol=1e-14)
    for t in (np.sqrt(1e-4) * (1 - 1e-9), np.sqrt(1e-4) * (1 + 1e-9), 0.3):
        w = t * np.array([0.6, -0.48, 0.64])
        np.testing.assert_allclose(np.asarray(B.rotation_minus_identity(jnp.asarray(w))), _rodrigues(w) - np.eye(3),
                                   rtol=0, atol=1e-15)


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
def test_gradients_match_finite_differences(case, dtype):
    _, L = case
    th0 = _theta(L, np.random.default_rng(11), scale=0.5, rotations=True)
    leaves, tree = jax.tree_util.tree_flatten(th0)
    sizes = [int(np.size(x)) for x in leaves]
    flat0 = np.concatenate([np.ravel(x) for x in leaves])
    # a subset of the bars (every 7th) and of the parameters (every 3rd) keeps the check small
    pick = np.arange(0, L.nbars, 7)
    idx = np.arange(0, len(flat0), 3)

    def F(x):
        flat = jnp.asarray(flat0, dtype).at[idx].add(x)
        parts = jnp.split(flat, np.cumsum(sizes)[:-1])
        th = jax.tree_util.tree_unflatten(tree, [p.reshape(np.shape(v)) for p, v in zip(parts, leaves)])
        b = B.bars(L, th, dtype)
        return jnp.concatenate([b.delta[pick].ravel(), b.axes[pick].ravel()])

    F = jax.jit(F)
    x = np.zeros(len(idx), dtype)
    assert F(jnp.asarray(x)).dtype == dtype
    check_jacobian(F, x).assert_ok()


def test_no_recompile_when_parameters_change(case):
    _, L = case
    f = jax.jit(lambda th: B.bars(L, th, jnp.float64).delta)
    rng = np.random.default_rng(12)
    a = f(_theta(L, rng, rotations=True))
    b = f(_theta(L, rng, rotations=True))
    assert f._cache_size() == 1
    assert not np.allclose(np.asarray(a), np.asarray(b))


def test_displacement_bound_holds_at_the_corners(case):
    _, L = case
    rng = np.random.default_rng(13)
    th = _theta(L, rng, rotations=True)
    b = B.bars(L, th)
    bound = np.asarray(B.max_displacement(L, b))
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    e = np.eye(3)[L.geom.local_to_world]
    h = np.asarray(b.half)
    moved = np.asarray(b.delta)[:, None] + np.einsum("ck,nk,nkj->ncj", signs, h, np.asarray(b.axes))
    nominal = np.einsum("ck,nk,nkj->ncj", signs, h, e)
    worst = np.linalg.norm(moved - nominal, axis=2).max(1)
    assert np.all(worst <= bound + 1e-9)
    assert np.all(bound <= 4 * worst + 1e-9)


def test_refusals(case):
    _, L = case
    th = _theta(L, np.random.default_rng(14), rotations=True)
    g = B.moved_geometry(L, th)              # rotations: the geometry carries the rotated bar axes
    np.testing.assert_array_equal(g.axes, np.asarray(B.centres(L, th)[1]))
    with pytest.raises(ValueError):          # but a counters file cannot hold them
        B.edits(L, th)
    with pytest.raises(ValueError):          # per-sector pitch without a sector copy
        B.edits(L, _theta(L, np.random.default_rng(15)))
    prism = SYNTH + 'string crs.counterProfileC = "prism";\n'
    with pytest.raises(NotImplementedError):
        B.layout(G.parse_simpleconfig(prism))
