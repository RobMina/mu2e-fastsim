"""K2 Asimov Fisher forecast (objective.k2_forecast) on the synthetic EX layer and lookup table of
test_expected_mode: the traced chord (exact geometry at nominal, Jacobian = finite differences in float64 and float32),
the traced expected forward (equal to response.expected.ExpectedResponse on build_rows of the same steps; its local and
broadcast-tangent derivatives = finite differences), and the shard -> combine -> report path (symmetric, positive
semi-definite information, float32 close to float64, a JSON-ready report with the K6 assessment). The traced-forward
and shard/report tests are @pytest.mark.slow (minutes of compilation on one core)."""
import json

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.expected")
pytest.importorskip("hepsimlib.likelihood.spectra")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from hepsimlib.testing.gradcheck import check_jacobian  # noqa: E402

from crvfastsim.objective import k2_forecast as K  # noqa: E402
from scintfibrefastsim.response import expected_jax as EJ  # noqa: E402
from crvfastsim.response import expected as EXP  # noqa: E402
from crvfastsim.response import sipm  # noqa: E402
from test_expected_mode import HALF_LENGTH, _config, _geometry, _table  # noqa: E402

NBARS = 8
HALF_T = 9.64
BETA = 1000.0 / np.hypot(1000.0, 105.658)


@pytest.fixture(scope="module")
def setup():
    geom, cfg, L = _geometry(NBARS), _config(), _table()
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    return dict(geom=geom, cfg=cfg, tables={"synth": L}, pmap=pmap, scfg=sipm.MU2E_CRV_SIPM)


def _lines(geom, n, seed=4, slope=0.15):
    """Straight lines through the synthetic layer, detector frame at y = 0 (detector z0 = 0)."""
    rng = np.random.default_rng(seed)
    bar = rng.integers(0, geom.nbars, n)
    c = geom.center[bar]
    x = rng.uniform(-0.8, 0.8, n) * HALF_LENGTH
    z = c[:, 2] + rng.uniform(-14, 14, n)
    sx, sz = rng.normal(0, slope, n), rng.normal(0, 0.3 * slope, n)
    y = c[:, 1]
    return dict(x0=x - sx * y - K.DET_X_OFFSET, z0=z - sz * y, t0=rng.uniform(50, 150, n), sx=sx, sz=sz)


def _chord_args(s, lines, dtype="float64"):
    geom = s["geom"]
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    il, bar = K.crossings(p, d, geom, 5.0)
    l2w = geom.local_to_world[bar]
    cs = K.sector_centres(geom)
    centre_s = np.stack([cs.get(n, np.zeros(3)) for n in K.TOP_SECTORS])
    sec = np.array([K.TOP_SECTORS.index(geom.sector_names[i]) for i in geom.sector[bar]])
    dt = jnp.dtype(dtype)
    args = (jnp.asarray(p[il], dt), jnp.asarray(d[il], dt), jnp.asarray(t0[il], dt), jnp.asarray(sec),
            jnp.asarray(K.body_of_bar(geom)[bar]), jnp.asarray(geom.center[bar], dt), jnp.asarray(l2w),
            jnp.asarray(geom.halflen[bar, l2w[:, 0]], dt), jnp.asarray(centre_s, dt), BETA)
    return args, il, bar


def test_crossings_and_nominal_chord(setup):
    s = setup
    geom = s["geom"]
    lines = _lines(geom, 200, slope=0.0)            # vertical lines
    args, il, bar = _chord_args(s, lines)
    assert len(il) > 150                            # most pass the margins; each line crosses one bar of the layer
    loc = np.asarray(K.chord_inputs(jnp.zeros(K.N_GEO), *args))
    c = geom.center[bar]
    x = lines["x0"][il] + K.DET_X_OFFSET
    np.testing.assert_allclose(loc[:, 0], HALF_T, atol=1e-9)              # enters through the upper face
    np.testing.assert_allclose(loc[:, 3], -HALF_T, atol=1e-9)
    np.testing.assert_allclose(loc[:, 1], lines["z0"][il] - c[:, 2], atol=1e-9)
    np.testing.assert_allclose(loc[:, 2], x - c[:, 0], atol=1e-9)
    np.testing.assert_allclose(loc[:, 8], 2 * HALF_T, atol=1e-9)
    v = BETA * K.C_MM_NS
    np.testing.assert_allclose(loc[:, 6], lines["t0"][il] - (c[:, 1] + HALF_T) / v, atol=1e-9)
    np.testing.assert_allclose(loc[:, 7], lines["t0"][il] - (c[:, 1] - HALF_T) / v, atol=1e-9)
    # a line that leaves the bar through a narrow face is rejected by the width margin
    edge = dict(x0=np.array([-K.DET_X_OFFSET]), z0=np.array([c[0, 2] + 25.0]), t0=np.array([0.0]),
                sx=np.array([0.0]), sz=np.array([0.0]))
    assert len(K.crossings(*K.lines_to_mu2e(edge, 0.0)[:2], geom, 5.0)[0]) == 0
    # module translation along the width moves the chord by minus it in the bar frame
    th = np.zeros(K.N_GEO)
    th[K.geometry_names().index("EX0.dwidth")] = 2.0
    loc2 = np.asarray(K.chord_inputs(jnp.asarray(th), *args))
    np.testing.assert_allclose(loc2[:, 1] - loc[:, 1], -2.0, atol=1e-9)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_chord_jacobian_matches_finite_differences(setup, dtype):
    s = setup
    args, _, _ = _chord_args(s, _lines(s["geom"], 12, seed=9), dtype)
    th0 = np.zeros(K.N_GEO)
    th0[K.geometry_names().index("EX.wx")] = 0.4             # off zero so the rotation terms are not all degenerate
    th0[K.geometry_names().index("e_z")] = 0.002

    def F(th):
        return K.chord_inputs(th, *args).ravel()

    check_jacobian(F, th0, dtype=dtype).assert_ok()


def _steps_from_chord(geom, bar, loc, p_mu=1000.0):
    from crvfastsim.design.optics import dedx_polystyrene
    l2w = geom.local_to_world[bar]
    r = np.arange(len(bar))
    Pin, Pout = geom.center[bar].copy(), geom.center[bar].copy()
    for j in range(3):
        Pin[r, l2w[:, j]] += loc[:, j]
        Pout[r, l2w[:, j]] += loc[:, 3 + j]
    u = (Pout - Pin) / loc[:, 8:9]
    dedx = float(dedx_polystyrene(p_mu))
    return pd.DataFrame(dict(bar=bar, x0=Pin[:, 0], y0=Pin[:, 1], z0=Pin[:, 2], x1=Pout[:, 0], y1=Pout[:, 1],
                             z1=Pout[:, 2], px0=p_mu * u[:, 0], py0=p_mu * u[:, 1], pz0=p_mu * u[:, 2],
                             p1=np.full(len(bar), p_mu), t0=loc[:, 6], t1=loc[:, 7], edep=dedx * loc[:, 8],
                             len=loc[:, 8]))


@pytest.fixture(scope="module")
def chunk(setup):
    s = setup
    args, _, bar = _chord_args(s, _lines(s["geom"], 10, seed=11))
    loc = np.asarray(K.chord_inputs(jnp.zeros(K.N_GEO), *args), np.float64)
    steps = _steps_from_chord(s["geom"], bar, loc)
    return dict(loc=loc, bar=bar, steps=steps, pdg=np.full(len(bar), 13), event=np.arange(len(bar)))


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_traced_forward_equals_expected_response(setup, chunk, dtype):
    s, c = setup, chunk
    fwd = K.ChordForward(s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], dtype=dtype)
    ca = fwd.chunk_arrays(c["steps"], c["pdg"], c["event"])
    val, jac = fwd.evaluate(ca, c["loc"])
    rows = EXP.build_rows(c["steps"], c["pdg"], s["geom"], s["cfg"], s["tables"], event=c["event"])
    np.testing.assert_array_equal(rows.slots, ca["slots"])
    resp = EXP.ExpectedResponse(rows, s["tables"], s["pmap"], s["scfg"], dtype=dtype)
    base = EXP.params_from_config(s["cfg"], s["scfg"], s["geom"], np.zeros(4 * s["geom"].nbars))
    out = resp(base)
    tol = 1e-9 if dtype == "float64" else 3e-4
    np.testing.assert_allclose(val[:, 0], np.log(np.asarray(out["pe"], np.float64)), atol=tol)
    np.testing.assert_allclose(val[:, 1], np.asarray(out["time"], np.float64), atol=200 * tol)
    assert jac.shape == (len(ca["slots"]), 2, K.N_LOCAL + 2) and np.all(np.isfinite(jac))

    # broadcast tangents: d/d log(attenuation ratio) and d/d log(speed ratio) of every bar = finite differences
    if dtype == "float64":
        nb = s["geom"].nbars
        h = 1e-5
        for j, field in ((K.N_LOCAL, "atten_ratio"), (K.N_LOCAL + 1, "speed_ratio")):
            up = resp(base._replace(**{field: getattr(base, field) * np.exp(h)}))
            dn = resp(base._replace(**{field: getattr(base, field) * np.exp(-h)}))
            fd_q = (np.log(np.asarray(up["pe"])) - np.log(np.asarray(dn["pe"]))) / (2 * h)
            fd_t = (np.asarray(up["time"]) - np.asarray(dn["time"])) / (2 * h)
            # a tangent mixed between slots or wrongly scaled is off by O(1); a few slots sit near a kink of the
            # expected chain (seen: 2 of 40 slots at 2e-3 relative in the attenuation tangent)
            np.testing.assert_allclose(jac[:, 0, j], fd_q, rtol=5e-3, atol=1e-6)
            np.testing.assert_allclose(jac[:, 1, j], fd_t, rtol=5e-3, atol=1e-5)
            assert np.median(np.abs(jac[:, 0, j] - fd_q) / np.maximum(np.abs(fd_q), 1e-12)) < 1e-5
            assert np.all(np.isfinite(fd_q)) and nb > 0


@pytest.mark.slow
def test_traced_forward_local_derivatives(setup, chunk):
    """d (log PE, time) / d chord inputs: forward-mode tangents = central differences of the traced value, for the
    inputs whose move crosses no source boundary inside the strip (along the bar, times, length). The width tangent
    holds the boundary (Leibniz) term of scint-fibre-fastsim#32 at the fibre holes and fibres, the derivative of the
    continuous model, which a difference of the substep sum does not resolve (tested against the continuous model in
    scint-fibre-fastsim); here it is only checked to be finite."""
    s, c = setup, chunk
    fwd = K.ChordForward(s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], dtype="float64")
    ca = fwd.chunk_arrays(c["steps"], c["pdg"], c["event"])
    _, jac = fwd.evaluate(ca, c["loc"])
    slot_step = np.empty(len(ca["slots"]), np.int64)
    for k in ca["keys"]:
        slot_step[ca["fixed"][k]["slot"]] = ca["fixed"][k]["step"]
    assert np.all(np.isfinite(jac[:, :, 1]))
    for j, h in ((2, 1e-2), (6, 1e-4), (7, 1e-4), (8, 1e-4)):
        lu, ld = c["loc"].copy(), c["loc"].copy()
        lu[:, j] += h
        ld[:, j] -= h
        vu, _ = fwd.evaluate(ca, lu)
        vd, _ = fwd.evaluate(ca, ld)
        fd = (vu - vd) / (2 * h)
        np.testing.assert_allclose(jac[:, :, j], fd, rtol=2e-4, atol=2e-6, err_msg=f"chord input {j}")


def _tangent_tables(L, h, dlog, dq):
    """``L`` with the scintillation table moved by h along (dlog, dq): probabilities x (1 + h dlog), float delay weights
    pmf0 + h dq (pmf0 the normalised stock weights; rows of dq sum to 0), the table ExpectedTable.tangent describes."""
    import dataclasses
    T = L.tables["scint"]
    w0 = T.delays.astype(np.float64)
    pmf0 = w0 / w0.sum(1, keepdims=True)
    w = pmf0 + h * dq
    new = dataclasses.replace(T, prob=np.asarray(T.prob, np.float64) * (1 + h * dlog), delays=w, delay_sum=w.sum(1))
    return dataclasses.replace(L, tables={**L.tables, "scint": new})


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_table_tangents(setup, chunk, dtype):
    """ChordForward(table_tangents=...): without them the forward is the default one (values and jac); with them the
    values are unchanged (the tangents enter at eps = 0), the first N_LOCAL + 2 columns agree and each extra column
    is the derivative along its table tangent: central differences of forwards on tables moved along it (float64;
    a yield tangent and a delay-shape tangent of the scintillation table; the latter also with boundary="fractional",
    the K2 fit's mode)."""
    s, c = setup, chunk
    L = s["tables"]["synth"]
    rng = np.random.default_rng(7)
    N, D = L.tables["scint"].delays.shape
    dlog = rng.uniform(-1, 1, N)
    m = L.tables["scint"].delays > 0                    # a delay-shape change inside each bin's support, rows sum 0
    dq = rng.normal(size=(N, D)) * m
    dq = 1e-2 * (dq - m * dq.sum(1, keepdims=True) / m.sum(1, keepdims=True))
    et = EJ.ExpectedTable(L, dtype)
    tans = [et.tangent("scint", dlog), et.tangent("scint", None, dq),
            et.tangent("ckscint", rng.uniform(-1, 1, len(L.tables["ckscint"].prob)))]

    def run(tables=None, tt=None, boundary=True):
        fwd = K.ChordForward(s["geom"], s["cfg"], s["scfg"], tables or s["tables"], s["pmap"], dtype=dtype,
                             table_tangents=tt, boundary=boundary)
        ca = fwd.chunk_arrays(c["steps"], c["pdg"], c["event"])
        return fwd.evaluate(ca, c["loc"])
    v0, j0 = run()
    vn, jn = run(tt=None)
    np.testing.assert_array_equal(vn, v0)
    np.testing.assert_array_equal(jn, j0)
    vt, jt = run(tt=(("a", "b", "c"), {"synth": tans}))
    assert j0.shape[2] == K.N_LOCAL + 2 and jt.shape == j0.shape[:2] + (K.N_LOCAL + 5,)
    tol = 1e-12 if dtype == "float64" else 1e-5
    np.testing.assert_allclose(vt, v0, rtol=tol, atol=tol)
    np.testing.assert_allclose(jt[:, :, :K.N_LOCAL + 2], j0, rtol=tol, atol=tol * np.abs(j0).max())
    assert np.all(np.isfinite(jt)) and np.abs(jt[:, 0, K.N_LOCAL + 2]).max() > 0
    # tangents with their zero leaves as None (as k4_optical.table_tangents gives them): the same forward
    sparse = [jax.tree_util.tree_map(lambda a: a if np.any(np.asarray(a)) else None, t) for t in tans]
    assert any(v is None for v in jax.tree_util.tree_leaves(sparse[0], is_leaf=lambda x: x is None))
    vs, js = run(tt=(("a", "b", "c"), {"synth": sparse}))
    np.testing.assert_allclose(vs, vt, rtol=tol, atol=tol)
    np.testing.assert_allclose(js, jt, rtol=tol, atol=tol * np.abs(jt).max())
    # the K2 fit's boundary mode: the tangents leave its values and first columns alike
    vf, jf = run(boundary="fractional")
    vft, jft = run(tt=(("a", "b", "c"), {"synth": tans}), boundary="fractional")
    np.testing.assert_allclose(vft, vf, rtol=tol, atol=tol)
    np.testing.assert_allclose(jft[:, :, :K.N_LOCAL + 2], jf, rtol=tol, atol=tol * np.abs(jf).max())
    assert np.all(np.isfinite(jft)) and np.abs(jft[:, 0, K.N_LOCAL + 2]).max() > 0
    with pytest.raises(ValueError):
        K.ChordForward(s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], table_tangents=(("a",), {"synth": tans}))
    if dtype != "float64":
        return
    for i, (dl, d_) in enumerate(((dlog, np.zeros_like(dq)), (np.zeros(N), dq))):
        h = 1e-4
        vu, _ = run({"synth": _tangent_tables(L, h, dl, d_)})
        vd, _ = run({"synth": _tangent_tables(L, -h, dl, d_)})
        fd = (vu - vd) / (2 * h)
        col = jt[:, :, K.N_LOCAL + 2 + i]
        np.testing.assert_allclose(col, fd, rtol=1e-4, atol=1e-6 * max(1.0, np.abs(fd).max()), err_msg=f"tangent {i}")
        assert np.abs(fd).max() > 0
    # the delay-shape tangent again in the K2 fit's boundary mode
    h = 1e-4
    vu, _ = run({"synth": _tangent_tables(L, h, np.zeros(N), dq)}, boundary="fractional")
    vd, _ = run({"synth": _tangent_tables(L, -h, np.zeros(N), dq)}, boundary="fractional")
    fd = (vu - vd) / (2 * h)
    np.testing.assert_allclose(jft[:, :, K.N_LOCAL + 3], fd, rtol=1e-4, atol=1e-6 * max(1.0, np.abs(fd).max()),
                               err_msg="delay-shape tangent, fractional boundary")
    assert np.abs(fd).max() > 0


def _chunks(s, seeds=(31, 32, 33), n=(14, 9, 20)):
    """Host chunks of different sizes (rows per table key, slots, substep capacity differ)."""
    out = []
    for seed, k in zip(seeds, n):
        args, _, bar = _chord_args(s, _lines(s["geom"], k, seed=seed))
        loc = np.asarray(K.chord_inputs(jnp.zeros(K.N_GEO), *args), np.float64)
        out.append((_steps_from_chord(s["geom"], bar, loc), bar, loc))
    return out


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_padded_chunk_shapes(setup, dtype):
    # host side only (no compile): every chunk of a group pads to one shape once the high-water marks are set;
    # the real rows and slots come first and are unchanged, padded rows have no substeps and write past them
    s = setup
    fwd = K.ChordForward(s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], dtype=dtype)
    cas = [fwd.chunk_arrays(st, np.full(len(b), 13), np.arange(len(b))) for st, b, _ in _chunks(s)]
    assert len({(tuple(len(ca["fixed"][k]["nsub"]) for k in ca["keys"]), len(ca["slots"])) for ca in cas}) > 1
    for ca in cas:
        fwd.padded(ca, "g")

    def shape(p):
        return p["keys"], len(p["slots"]), p["sbs"], tuple((k, c, v.shape, v.dtype.str) for k in p["keys"]
                                                           for c, v in p["fixed"][k].items())

    shapes = set()
    for ca in cas:
        p = fwd.padded(ca, "g")
        shapes.add(shape(p))
        S = len(ca["slots"])
        assert p["n_real"] == S and len(p["slots"]) > S
        np.testing.assert_array_equal(p["slots"][:S], ca["slots"])
        np.testing.assert_array_equal(p["t_ref"][:S], ca["t_ref"])
        for k in p["keys"]:
            f, q = ca["fixed"].get(k), p["fixed"][k]
            R = 0 if f is None else len(f["nsub"])
            for c in q:
                if f is not None:
                    np.testing.assert_array_equal(q[c][:R], f[c])
            assert np.all(q["nsub"][R:] == 0) and np.all(q["slot"][R:] == S)
            if f is not None:
                assert p["sbs"][p["keys"].index(k)] >= EJ.capacity(f["nsub"], fwd.chunk)
    assert len(shapes) == 1
    # another group keeps its own shapes
    p2 = fwd.padded(cas[1], "h")
    assert p2["keys"] == cas[1]["keys"]


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_padded_forward_matches_unpadded(setup, dtype):
    # padded rows contribute exactly zero: values and Jacobians of the real slots agree with the unpadded forward to
    # rounding, and once the group's shape is set no chunk compiles again
    s = setup
    chunks = _chunks(s)
    raw = K.ChordForward(s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], dtype=dtype, pad=False)
    pad = K.ChordForward(s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], dtype=dtype)
    cas = [pad.chunk_arrays(st, np.full(len(b), 13), np.arange(len(b))) for st, b, _ in chunks]
    for ca in cas:
        pad.padded(ca, "g")                                        # set the high-water shape
    tol = dict(rtol=1e-12, atol=1e-12) if dtype == "float64" else dict(rtol=1e-5, atol=1e-5)
    for ca, (st, b, loc) in zip(cas, chunks):
        v0, j0 = raw.evaluate(raw.chunk_arrays(st, np.full(len(b), 13), np.arange(len(b))), loc)
        v1, j1 = pad.evaluate(ca, loc, group="g")
        assert v1.shape == v0.shape and j1.shape == j0.shape
        np.testing.assert_allclose(v1, v0, **tol)
        np.testing.assert_allclose(j1, j0, rtol=tol["rtol"], atol=tol["atol"] * max(1.0, np.abs(j0).max()))
    # three chunk shapes, at least two distinct; padded, one forward and one trace (chord inputs padded too)
    assert pad.n_compiles == 1 and pad.n_traces == 1 and raw.n_traces >= 2


def test_bucket_sizes():
    sizes = [K._bucket(n) for n in range(1, 4097)]
    assert sizes[0] == 64 and all(b >= n for n, b in enumerate(sizes, 1)) and sizes == sorted(sizes)
    assert all(b % 8 == 0 for b in sizes) and max(b / n for n, b in enumerate(sizes, 1) if n > 64) <= 1.25
    assert len(set(sizes)) == 4 * 6 + 1 and sizes[-1] == 4096     # 64 .. 4096: four sizes per octave


@pytest.fixture(scope="module")
def partials(setup):
    s = setup
    nom = K.Nominal()
    lines = _lines(s["geom"], 24, seed=21)
    out = {}
    for dt in ("float64", "float32"):
        for pad in (True, False):
            out[dt if pad else dt + "-nopad"] = K.cosmic_partial(
                lines, s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], nom, detector_z0_mm=0.0, dtype=dt,
                chunk_steps=32, pad=pad, log=lambda *_: None)
    return nom, out


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_cosmic_partial_padding_changes_nothing(partials, dtype):
    _, out = partials
    a, b = out[dtype], out[dtype + "-nopad"]
    rtol = 1e-10 if dtype == "float64" else 1e-4
    np.testing.assert_array_equal(a["channels"], b["channels"])
    assert a["n_rows"] == b["n_rows"] and a["n_crossings"] == b["n_crossings"]
    for k in ("H_gg", "H_gb", "H_bb"):
        np.testing.assert_allclose(a[k], b[k], rtol=rtol, atol=rtol * np.abs(b[k]).max(), err_msg=k)


@pytest.mark.slow
def test_cosmic_partial_table_tangent_columns(setup, partials):
    """cosmic_partial(table_tangents=...): the tangent names follow the global names; the information of the other
    parameters is that of the run without them; the tangent columns are filled; smearing is refused."""
    s = setup
    nom, out = partials
    L = s["tables"]["synth"]
    et = EJ.ExpectedTable(L, "float64")
    rng = np.random.default_rng(8)
    tans = [et.tangent("scint", rng.uniform(-1, 1, len(L.tables["scint"].prob)))]
    tt = (("opt.A.x",), {"synth": tans})
    pt = K.cosmic_partial(_lines(s["geom"], 24, seed=21), s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], nom,
                          detector_z0_mm=0.0, dtype="float64", chunk_steps=32, table_tangents=tt,
                          log=lambda *_: None)
    ref = out["float64"]
    P = len(ref["names"])
    assert pt["names"] == ref["names"] + ["opt.A.x"]
    np.testing.assert_allclose(pt["H_gg"][:P, :P], ref["H_gg"], rtol=1e-10, atol=1e-10 * np.abs(ref["H_gg"]).max())
    np.testing.assert_allclose(pt["H_gb"][:, :P], ref["H_gb"], rtol=1e-10, atol=1e-10 * np.abs(ref["H_gb"]).max())
    assert pt["H_gg"][P, P] > 0 and np.all(np.isfinite(pt["H_gg"]))
    from crvfastsim.objective.k2_smear import Smear
    with pytest.raises(NotImplementedError):
        K.cosmic_partial(_lines(s["geom"], 4, seed=21), s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], nom,
                         detector_z0_mm=0.0, smear=Smear(1.0), table_tangents=tt, log=lambda *_: None)


@pytest.mark.slow
def test_cosmic_partial_information(partials):
    nom, out = partials
    pt = out["float64"]
    H = pt["H_gg"]
    assert pt["n_crossings"] > 16 and pt["crossings_per_sector"]["EX"] == pt["n_crossings"]
    np.testing.assert_allclose(H, H.T, rtol=1e-10, atol=1e-10 * np.abs(H).max())
    ev = np.linalg.eigvalsh(H)
    assert ev.min() > -1e-8 * ev.max()
    for B in pt["H_bb"]:
        assert np.all(np.linalg.eigvalsh(B[:2, :2]) > 0)       # e, o of every crossed channel are constrained
    gi = {n: i for i, n in enumerate(pt["names"])}
    for name in ("EX0.log_atten", "EX0.log_speed", "walk", "log_sigma_time", "EX.log_threshold"):
        assert H[gi[name], gi[name]] > 0, name
    for name in ("T1.ax", "T10.log_reflector", "p2_dac"):                  # no T1 crossings, no bias offsets
        assert H[gi[name], gi[name]] == 0, name
    # float32 forward: the information agrees on the well-measured diagonal
    d64, d32 = np.diag(H), np.diag(out["float32"]["H_gg"])
    ok = d64 > 1e-6 * d64.max()
    np.testing.assert_allclose(d32[ok], d64[ok], rtol=2e-2)


@pytest.mark.slow
def test_combine_and_report(partials):
    nom, out = partials
    pt = out["float64"]
    comb = K.combine([pt], nom)
    S = comb["S"]
    np.testing.assert_allclose(S, S.T, atol=1e-9 * np.abs(S).max())
    rep = K.report(comb, [pt], nom, n_weak=4)
    json.dumps(rep, default=float)
    assert rep["crb_globals"]["EX0.log_atten"] > 0 and np.isfinite(rep["crb_globals"]["EX0.log_atten"])
    assert rep["crb_channel_e"]["n"] == len(comb["channels"])
    assert "EX" in rep["crb_sector_log_yield_gauge"]
    assert "k6" in rep and isinstance(rep["k6"].get("sequential", False), bool)
    # the module translations are gauged relative to their sector: the EX sector translation is not a null direction
    assert "EX.ay" not in rep["null_parameters"]
    assert all(np.isinf(rep["crb_globals"][n]) for n in rep["null_parameters"] if n in rep["crb_globals"])
    assert len(rep["weak_directions"]) == 4
    # an alignment block enters the geometry rows: a tight external constraint caps that parameter's error
    al = dict(names=["EX.ay"], info=[[1.0 / 0.1 ** 2]])
    comb2 = K.combine([pt], nom, alignment=al)
    i = comb2["names"].index("EX.ay")
    assert comb2["S"][i, i] >= 1.0 / 0.1 ** 2
    rep2 = K.report(comb2, [pt], nom, n_weak=2)
    assert rep2["crb_globals"]["EX.ay"] <= 0.1 * 1.001          # Sherman-Morrison: sigma^2 <= 1 / c


def _gauge_partial(big, seed=5, n_rows=900):
    """A synthetic cosmic partial: each row sees one module translation together with its sector translation (the
    exact gauge degeneracy), the rotations and response terms at random, and e_x with a lever arm ``big`` (the slope
    scales are dimensionless, so their information is many orders above that of a translation in mm)."""
    rng = np.random.default_rng(seed)
    febs = np.array([0])
    names = K.global_names(febs)
    gi = {n: i for i, n in enumerate(names)}
    P = len(names)
    axis = dict(dthick="ay", dwidth="az", dlength="ax")
    J = np.zeros((n_rows, P))
    resp = [i for i, n in enumerate(names) if n.endswith(("log_atten", "log_speed", "log_reflector", "threshold"))
            or n in ("log_sigma_log_pe", "excess_noise", "log_sigma_time", "walk")]
    for r in range(n_rows):
        mod = K.TOP_MODULES[rng.integers(len(K.TOP_MODULES))]
        dof = K.MODULE_DOF[rng.integers(3)]
        c = rng.normal(1.0, 0.3)
        J[r, gi[f"{mod}.{dof}"]] = c
        J[r, gi[f"{mod[:2]}.{axis[dof]}"]] = c
        for p_ in ("wx", "wy", "wz"):
            J[r, gi[f"{mod[:2]}.{p_}"]] = rng.normal()
        J[r, gi["e_x"]] = big * rng.normal()
        J[r, gi["e_z"]] = rng.normal()
        J[r, resp] = rng.normal(size=len(resp))
    pt = dict(names=names, febs=febs.tolist(), H_gg=J.T @ J, channels=np.array([0, 1]),
              H_gb=np.zeros((2, P, 3)), H_bb=np.tile(np.diag([1.0, 1.0, 0.0]), (2, 1, 1)), n_rows=n_rows,
              n_crossings=n_rows, n_lines=n_rows, crossings_per_sector=dict(EX=n_rows, T1=0, T2=0),
              feb_of_channel=np.zeros(8, int), sector_of_channel=np.array(["EX"] * 8))
    return pt, J


def test_module_gauge_keeps_relative_translations():
    """The module gauge is exact: relative module translations keep their information next to a slope scale whose
    information is ~1e10 times larger (with the former penalty gauge they fell on the numerical null space), and the
    errors equal the constrained inverse Z (Z^T H Z)^-1 Z^T on the sum-zero subspace (computed independently)."""
    nom = K.Nominal()
    pt, J = _gauge_partial(big=1e5)
    comb = K.combine([pt], nom)
    rep = K.report(comb, [pt], nom, n_weak=4)
    json.dumps(rep, default=float)
    mods = [n for n in K.geometry_names() if n.split(".")[-1] in K.MODULE_DOF]
    assert not [n for n in rep["null_parameters"] if n in mods]
    assert len(rep["module_gauge"]) == 9
    assert rep["module_gauge"]["EX3.dthick"] == "-(EX0.dthick + EX1.dthick + EX2.dthick)"
    # reference: geometry + response columns (the FEB laws and p2 do not couple to them here)
    names = pt["names"]
    cols = np.flatnonzero(np.abs(J).sum(0) > 0)
    G = (J.T @ J)[np.ix_(cols, cols)]
    sub = [names[i] for i in cols]
    A = []
    for sec in K.TOP_SECTORS:
        for dof in K.MODULE_DOF:
            a = np.zeros(len(cols))
            a[[sub.index(f"{m}.{dof}") for m in K.TOP_MODULES if m.startswith(sec)]] = 1.0
            A.append(a)
    _, _, Vt = np.linalg.svd(np.array(A))
    Z = Vt[len(A):].T                                          # orthonormal basis of the sum-zero subspace
    C = Z @ np.linalg.inv(Z.T @ G @ Z) @ Z.T
    for n in mods + ["EX.ay", "T1.ay", "T2.az", "e_x", "T1.wx"]:
        np.testing.assert_allclose(rep["crb_globals"][n], np.sqrt(C[sub.index(n), sub.index(n)]), rtol=1e-6,
                                   err_msg=n)
    # same answer for a modest lever arm: the elimination does not depend on the scale of the other parameters
    pt2, J2 = _gauge_partial(big=3.0)
    rep2 = K.report(K.combine([pt2], nom), [pt2], nom, n_weak=2)
    G2 = (J2.T @ J2)[np.ix_(cols, cols)]
    C2 = Z @ np.linalg.inv(Z.T @ G2 @ Z) @ Z.T
    for n in mods:
        np.testing.assert_allclose(rep2["crb_globals"][n], np.sqrt(C2[sub.index(n), sub.index(n)]), rtol=1e-6)


def test_module_gauge_transform():
    """module_gauge = T^T H T (and T^T on the channel couplings) with T's kept-module column e_i - e_last; a module
    without information stays out of the gauge."""
    rng = np.random.default_rng(1)
    names = K.geometry_names()
    P = len(names)
    A = rng.normal(size=(3 * P, P))
    gi = {n: i for i, n in enumerate(names)}
    A[:, gi["T21.dwidth"]] = 0.0                               # uncrossed: not in the T2 width gauge
    H = A.T @ A
    Hb = rng.normal(size=(4, P, 2))
    Hr, Hbr, keep, dep = K.module_gauge(H, Hb, names)
    assert dep["T20.dwidth"] == [] and dep["EX3.dthick"] == ["EX0.dthick", "EX1.dthick", "EX2.dthick"]
    assert "T21.dwidth" not in dep and keep[gi["T21.dwidth"]]
    T = np.eye(P)[:, keep]
    for d, others in dep.items():
        for o in others:
            T[gi[d], list(np.flatnonzero(keep)).index(gi[o])] = -1.0
    np.testing.assert_allclose(Hr, T.T @ H @ T, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(Hbr, np.einsum("dr,bdk->brk", T, Hb), rtol=1e-12, atol=1e-10)
    # roundoff-level information (diagonal 1e-16 of the others') is treated as none: out of the gauge
    A2 = A.copy()
    A2[:, gi["EX2.dlength"]] *= 1e-8
    _, _, keep2, dep2 = K.module_gauge(A2.T @ A2, Hb, names)
    assert keep2[gi["EX2.dlength"]] and "EX2.dlength" not in dep2
    assert dep2["EX3.dlength"] == ["EX0.dlength", "EX1.dlength"]


def test_module_gauge_report_edge_cases():
    """A sector-axis with one crossed module: that module is fixed by the gauge (NaN error, listed in gauge_fixed, not
    null) and the uncrossed one is fixed for lack of information. K6 tests the gauge-eliminated modules too, with
    the error of minus the sum of the others."""
    nom = K.Nominal()
    pt, J = _gauge_partial(big=3.0)
    gi = {n: i for i, n in enumerate(pt["names"])}
    J[:, gi["T21.dwidth"]] = 0.0
    pt["H_gg"] = J.T @ J
    rep = K.report(K.combine([pt], nom), [pt], nom, n_weak=2)
    json.dumps(rep, default=float)
    assert rep["gauge_fixed"] == ["T20.dwidth"] and rep["module_gauge"]["T20.dwidth"] == "0"
    assert np.isnan(rep["crb_globals"]["T20.dwidth"])
    assert "T20.dwidth" not in rep["null_parameters"] and "T21.dwidth" in rep["fixed_no_information"]
    k6 = rep["k6"]
    per = {r["geometry"]: r for r in k6["per_geometry"]}
    rho = {r["geometry"]: r for r in k6["rho_per_geometry"]}
    deps = [d for d, o in rep["module_gauge"].items() if o != "0"]
    assert len(deps) == 8 and all(d in per and d in rho for d in deps)
    assert "T20.dwidth" not in per
    for d in deps:
        np.testing.assert_allclose(per[d]["sigma_joint"], rep["crb_globals"][d], rtol=1e-4, err_msg=d)
        assert per[d]["sigma_sequential"] <= per[d]["sigma_joint"] * (1 + 1e-9)
        assert per[d]["max_bias_sigma"] <= k6["max_bias_sigma"] and rho[d]["max_abs_rho"] <= k6["max_abs_rho"]
    assert k6["sequential"] == (k6["max_abs_rho"] < 0.3 and k6["max_bias_sigma"] < 0.3)


def test_combine_refuses_mixed_feb_maps():
    # shards labelled with different channel maps (or one with --conditions and one without) must not be added
    nom = K.Nominal()
    a, _ = _gauge_partial(big=3.0)
    b, _ = _gauge_partial(big=3.0, seed=6)
    b["feb_of_channel"] = np.r_[np.zeros(4, int), np.ones(4, int)]
    with pytest.raises(ValueError, match="label the FEBs differently"):
        K.combine([a, b], nom)
    K.combine([a, dict(a)], nom)                  # same labels: fine


def test_combine_refuses_channel_without_feb():
    nom = K.Nominal()
    pt, _ = _gauge_partial(big=3.0)
    pt["feb_of_channel"] = np.r_[-1, np.zeros(7, int)]   # channel 0 has rows
    with pytest.raises(ValueError, match="channel 0 has rows but no FEB"):
        K.combine([pt], nom)


def test_check_feb_labels():
    from types import SimpleNamespace
    geom = SimpleNamespace(nbars=3, sector=np.array([0, 1, 2]), sector_names=["EX", "T1", "TAG"])
    present = np.ones(12, bool)
    present[[4, 6]] = False                       # a T1 bar read at one end
    lab = np.arange(12)
    lab[[4, 6]] = -1                              # absent SiPMs: no map entry, fine
    lab[8:] = -1                                  # outside the top sectors: not checked
    K.check_feb_labels(lab, present, geom)
    bad = lab.copy()
    bad[5] = -1
    with pytest.raises(ValueError, match="1 SiPMs of EX/T1/T2 have no FEB.*channel 5"):
        K.check_feb_labels(bad, present, geom)
    with pytest.raises(ValueError, match="2 SiPMs"):   # a CSV without roc/feb: every label -1
        K.check_feb_labels(np.full(12, -1), np.r_[np.ones(2, bool), np.zeros(10, bool)], geom)
    with pytest.raises(ValueError, match="one entry per channel"):
        K.check_feb_labels(lab[:8], present, geom)
    # the map must cover the geometry exactly (no silent truncation of a longer map)
    with pytest.raises(ValueError, match="one entry per channel"):
        K.feb_of_channel(geom, np.zeros(16, int), np.zeros(16, int))


def test_combine_refuses_mixed_smearing():
    # shards of different track-position resolutions (or smeared with exact) must not be added
    with pytest.raises(ValueError, match="mix track-position smearing"):
        K.combine([dict(smear=None), dict(smear=dict(sigma_mm=24.0))], K.Nominal())


def test_combine_adds_cross_channel_couplings():
    # the per-line offset profile couples the (e, o) of the channels of a line: combine places H_cc (c1 < c2) and
    # its transpose
    nom = K.Nominal()
    pt, _ = _gauge_partial(big=1.0)
    B = np.array([[0.3, 0.1], [0.05, 0.2]])
    pt_cc = dict(pt, cc_channels=np.array([[0, 1]]), H_cc=B[None])
    S0, S1 = K.combine([pt], nom)["S"], K.combine([pt_cc], nom)
    names = S1["names"]
    i = {n: names.index(n) for n in ("e[0]", "o[0]", "e[1]", "o[1]")}
    dS = S1["S"] - S0
    np.testing.assert_allclose(dS[np.ix_([i["e[0]"], i["o[0]"]], [i["e[1]"], i["o[1]"]])], B, rtol=0, atol=1e-12)
    np.testing.assert_allclose(dS, dS.T, rtol=0, atol=1e-12)
    others = [k for k in range(len(names)) if k not in i.values()]
    np.testing.assert_allclose(dS[others], 0.0, atol=1e-12)
    # a coupling to a channel without its own block is refused
    with pytest.raises(ValueError, match="without its own block"):
        K.combine([dict(pt, cc_channels=np.array([[0, 7]]), H_cc=B[None])], nom)
    np.testing.assert_allclose(K.scale_partials([pt_cc], 3 * pt["n_lines"])[0]["H_cc"], 3 * B[None])


def test_scale_partials():
    rng = np.random.default_rng(3)
    pt = dict(H_gg=rng.normal(size=(4, 4)), H_gb=rng.normal(size=(2, 4, 3)), H_bb=rng.normal(size=(2, 3, 3)),
              n_rows=40, n_crossings=10, n_lines=25, n_chords=12, crossings_per_sector=dict(EX=6, T1=4, T2=0))
    sc = K.scale_partials([pt], 75)[0]
    assert sc["n_chords"] == 36
    np.testing.assert_allclose(sc["H_gg"], 3 * pt["H_gg"])
    np.testing.assert_allclose(sc["H_bb"], 3 * pt["H_bb"])
    assert sc["n_lines"] == 75 and sc["crossings_per_sector"] == dict(EX=18, T1=12, T2=0) and sc["scale"] == 3.0


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_scan_information(dtype):
    nom = K.Nominal()
    I, th0 = K.scan_channel_information(nom, dtype=dtype)
    assert I.shape == (10, 10)
    np.testing.assert_allclose(I, I.T, rtol=1e-10, atol=1e-12 * np.abs(I).max())
    # the per-channel block (B_bd, gain slope, pedestal, widths) is constrained by the scan alone
    assert np.all(np.linalg.eigvalsh(I[:5, :5]) > 0)
    if dtype == "float32":
        I64, _ = K.scan_channel_information(nom, dtype="float64")
        np.testing.assert_allclose(np.diag(I)[:5], np.diag(I64)[:5], rtol=2e-2)


def test_alignment_block_drops_tau():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 23))
    C = np.linalg.inv(A.T @ A)
    out = K.alignment_block(C)
    assert len(out["names"]) == 20 and not any(n.endswith(".tau") for n in out["names"])
    keep = [i for i in range(23) if i % 7 != 6 or i >= 21]
    np.testing.assert_allclose(np.linalg.inv(out["info"]), C[np.ix_(keep, keep)], rtol=1e-8)
