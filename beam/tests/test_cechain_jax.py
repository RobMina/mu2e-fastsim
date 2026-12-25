"""Unit tests: the device conversion-electron chain (beamfastsim.cechain_jax) against the NumPy chain (cechain)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from beamfastsim import cechain as C            # noqa: E402
from beamfastsim import cechain_jax as CJ       # noqa: E402
from beamfastsim import geometry as G           # noqa: E402

AXIS = -3904.0


def _geom(foil_z=(5800.0, 5822.0, 5844.0), ipa=(300.0, 0.5, 6900.0, 7900.0), opa=(454.0, 728.4, 20.0), ring=0.0):
    n = len(foil_z)
    beam = G.BeamGeometry(AXIS, np.array(foil_z), np.full(n, 21.5), np.full(n, 75.0), np.full(n, 0.0528),
                          4204.6, 25.4, 235.0, 525.0, ipa[0], ipa[1], ipa[2], ipa[3], opa[0], 4280.0, 8530.0)
    return C.CEGeometry(beam, opa[0], opa[1], opa[2], z_plane=8539.9, ring_t=ring, ring_hl=6.35 if ring else 0.0)


def _starts(n, rng, z=5700.0, r=40.0, cos=(0.5, 0.8)):
    ct = rng.uniform(*cos, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    st = np.sqrt(1 - ct ** 2)
    u = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=1)
    return np.tile([AXIS + r, 0.0, z], (n, 1)), u


VACUUM = dict(foil_z=(5000.0,), ipa=(300.0, 0.5, 9000.0, 9001.0), opa=(900.0, 900.0, 1.0))


@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-9), (np.float32, 1e-4)])
def test_vacuum_tracks_and_recording_plane_equal_the_numpy_chain(dtype, tol):
    rng = np.random.default_rng(1)
    g = _geom(**VACUUM)
    x, u = _starts(300, rng, r=10.0, cos=(0.6, 0.8))
    B = [0.05, 0.0, 1.0]
    a = C.transport(rng, g, B, x, u, C.P_CE_AL, 3.0, z_record=7000.0)
    b = CJ.transport(jax.random.PRNGKey(0), g, B, x, u, C.P_CE_AL, 3.0, z_record=7000.0, dtype=dtype,
                     min_bucket=64)
    assert (a.fate == C.PLANE).all() and (b.fate == C.PLANE).all()
    for f in ("x", "u", "T", "t", "path", "rec_x", "rec_u", "rec_T", "rec_t"):
        va, vb = getattr(a, f), getattr(b, f)
        assert np.allclose(vb, va, rtol=tol, atol=tol if dtype == np.float64 else 0.2), f   # float32: 0.2 mm, ns
    assert b.rec_ok.all() and not (b.nfoil + b.nipa + b.nopa + b.nring).any()


@pytest.mark.slow   # device fates; same check on the NumPy chain per PR
def test_upstream_and_wall_losses_end_the_track():
    g = _geom(**VACUUM)
    x = np.tile([AXIS + 10.0, 0.0, 5700.0], (2, 1))
    u = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    res = CJ.transport(jax.random.PRNGKey(0), g, [0.0, 0.0, 0.0], x, u, C.P_CE_AL, 0.0, min_bucket=4)
    assert list(res.fate) == [C.UPSTREAM, C.WALL]
    assert res.path[0] < 5700.0 - g.z_up + 20.0 and res.path[1] < g.r_wall + 20.0


@pytest.mark.slow   # statistical NumPy-device comparison, 1500 tracks
def test_foil_births_shells_and_rings_agree_with_the_numpy_chain():
    # electrons born in the foils, isotropic, 1 T axial: fates, crossings and the plane energy as the NumPy chain
    rng = np.random.default_rng(2)
    g = _geom(foil_z=tuple(5800.0 + 22.0 * np.arange(5)), ipa=(300.0, 0.5, 6000.0, 7000.0), ring=9.525)
    n = 1500
    k = rng.integers(0, 5, n)
    r = np.sqrt(rng.uniform(21.5 ** 2, 75.0 ** 2, n))
    ph = rng.uniform(0, 2 * np.pi, n)
    x = np.stack([AXIS + r * np.cos(ph), r * np.sin(ph), g.beam.foil_z[k] + rng.uniform(-0.05, 0.05, n)], axis=1)
    u = C.isotropic(rng, n)
    a = C.transport(np.random.default_rng(3), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, backend="jax")
    b = CJ.transport(jax.random.PRNGKey(3), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, min_bucket=256)
    assert (b.nfoil >= 1).all() and (b.fate != C.LIVE).all()
    for fv in (C.PLANE, C.STOPPED, C.ABSORBED):
        fa, fb = (a.fate == fv).mean(), (b.fate == fv).mean()
        assert fb == pytest.approx(fa, abs=5 * np.sqrt(max(fa, 0.01) / n)), C.FATES[fv]
    for f in ("nfoil", "nipa", "nring"):
        assert getattr(b, f).mean() == pytest.approx(getattr(a, f).mean(), abs=0.1 + 0.1 * getattr(a, f).mean()), f
    pa, pb = a.fate == C.PLANE, b.fate == C.PLANE
    T0 = np.hypot(C.P_CE_AL, 0.511) - 0.511
    assert np.median(T0 - b.T[pb]) == pytest.approx(np.median(T0 - a.T[pa]), rel=0.15)
    assert np.allclose(b.x[pb, 2], g.z_plane, atol=1e-6)
    assert (b.t[pb] >= b.path[pb] / C.C_MM_NS - 1e-6).all()


@pytest.mark.slow   # unroll build; chunking per PR: test_ce_capped_gather
def test_refill_and_unroll_keep_the_vacuum_result():
    # refilling 64 lanes from 300 starts, and the unrolled loops, give the same deterministic vacuum transport
    rng = np.random.default_rng(5)
    g = _geom(**VACUUM)
    x, u = _starts(300, rng, r=10.0, cos=(0.6, 0.8))
    a = CJ.transport(jax.random.PRNGKey(0), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, min_bucket=64)
    for kw in (dict(lanes=64, chunk=32), dict(unroll=True)):
        b = CJ.transport(jax.random.PRNGKey(0), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, min_bucket=64, **kw)
        assert np.array_equal(a.fate, b.fate)
        for f in ("x", "u", "t", "path", "nvac"):
            assert np.allclose(getattr(b, f), getattr(a, f), rtol=1e-10, atol=1e-9), f


@pytest.mark.slow   # comparison CLI on two device runs
def test_pair_comparison_of_two_runs_of_the_same_starts(tmp_path):
    # cecompare pair on two device runs of the same starts: same rows, paired yields and the start check
    from beamfastsim import cecompare as CC
    rng = np.random.default_rng(7)
    g = _geom(**VACUUM)
    x, u = _starts(200, rng, r=10.0, cos=(0.6, 0.8))
    for name, key in (("a", 0), ("b", 1)):
        r = CJ.transport(jax.random.PRNGKey(key), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, min_bucket=64)
        np.savez(tmp_path / f"{name}.npz", idx=np.arange(200), t0=np.zeros(200), wall=1.0,
                 **{k: v for k, v in r._asdict().items() if v is not None})
    out = CC.pair(str(tmp_path / "a.npz"), str(tmp_path / "b.npz"), g, lambda xx: np.tile([0.0, 0.0, 1.0], (len(xx), 1)))
    c = out["cuts"]["450.0"]
    assert out["rows"] == 200 and c["yield_per_start"]["diff"] == 0.0
    assert c["same_start"]["dp"]["n"] == 0 or abs(c["same_start"]["dp"]["mean"]) < 1e-9
    np.savez(tmp_path / "c.npz", idx=np.arange(200)[::-1], t0=np.zeros(200), wall=1.0,
             **{k: v for k, v in r._asdict().items() if v is not None})
    with pytest.raises(ValueError, match="same starts"):
        CC.pair(str(tmp_path / "a.npz"), str(tmp_path / "c.npz"), g, lambda xx: np.zeros((len(xx), 3)))


def test_device_out_returns_the_same_result_as_device_arrays():
    # device_out keeps the outputs on the device; values equal the host-returned result of the same key and lanes
    rng = np.random.default_rng(7)
    g = _geom()
    x, u = _starts(200, rng)
    kw = dict(min_bucket=64, lanes=64, chunk=64)
    a = CJ.transport(jax.random.PRNGKey(3), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 5.0, **kw)
    b = CJ.transport(jax.random.PRNGKey(3), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 5.0, device_out=True, **kw)
    assert isinstance(b.x, jax.Array) and isinstance(b.fate, jax.Array)
    for f in C.Result._fields:
        va, vb = getattr(a, f), getattr(b, f)
        if va is None:
            assert vb is None
            continue
        assert np.array_equal(np.asarray(vb), va), f


@pytest.mark.pr_params("float64")   # the float32 case: slow
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_geometries_share_one_compile_and_padding_changes_nothing(dtype, monkeypatch):
    # two target designs (foil count, thicknesses, IPA position) run through one compiled chain; each result is
    # bit-identical to the same design run alone with other padded array sizes (PAD), i.e. its own compile
    rng = np.random.default_rng(11)
    designs = [_geom(foil_z=tuple(5800.0 + 22.0 * np.arange(5)), ipa=(300.0, 0.5, 6000.0, 7000.0), ring=9.525),
               _geom(foil_z=tuple(5790.0 + 20.0 * np.arange(7)), ipa=(300.0, 0.5, 6100.0, 7100.0), ring=9.525)]
    designs[1].beam.foil_ht[:] = np.linspace(0.04, 0.09, 7)
    n = 600
    starts = []
    for g in designs:
        k = rng.integers(0, g.beam.foil_z.size, n)
        r = np.sqrt(rng.uniform(21.5 ** 2, 75.0 ** 2, n))
        ph = rng.uniform(0, 2 * np.pi, n)
        x = np.stack([AXIS + r * np.cos(ph), r * np.sin(ph), g.beam.foil_z[k]], axis=1)
        starts.append((x, C.isotropic(rng, n)))
    kw = dict(min_bucket=256, dtype=dtype)
    CJ._BUILT.clear()
    shared = [CJ.transport(jax.random.PRNGKey(3), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, **kw)
              for g, (x, u) in zip(designs, starts)]
    assert len(CJ._BUILT) == 1
    for g, (x, u), a in zip(designs, starts, shared):
        monkeypatch.setattr(CJ, "PAD", 8)
        CJ._BUILT.clear()
        CJ._PARAMS.clear()
        b = CJ.transport(jax.random.PRNGKey(3), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, **kw)
        for f, va in a._asdict().items():
            if va is not None:
                assert np.asarray(va).tobytes() == np.asarray(getattr(b, f)).tobytes(), f



@pytest.mark.pr_params("float64-1e-09")   # the float32 case: slow
@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-9), (np.float32, 1e-4)])
def test_a_positron_in_B_follows_the_electron_path_in_minus_B(dtype, tol):
    # no material on the way: charge +1 in B is charge -1 in -B, step for step (device and NumPy chains)
    rng = np.random.default_rng(11)
    g = _geom(**VACUUM)
    x, u = _starts(200, rng, r=10.0, cos=(0.6, 0.8))
    B = np.array([0.05, 0.0, 1.0])
    kw = dict(z_record=7000.0, dtype=dtype, min_bucket=64)
    e = CJ.transport(jax.random.PRNGKey(0), g, -B, x, u, C.P_CE_AL, 3.0, **kw)
    p = CJ.transport(jax.random.PRNGKey(0), g, B, x, u, C.P_CE_AL, 3.0, positron=True, **kw)
    assert (p.fate == C.PLANE).all()
    for f in ("x", "u", "T", "t", "path", "rec_x", "rec_u", "rec_T", "rec_t"):
        assert np.allclose(getattr(p, f), getattr(e, f), rtol=tol, atol=tol if dtype == np.float64 else 0.2), f
    a = C.transport(np.random.default_rng(1), g, -B, x, u, C.P_CE_AL, 3.0)
    b = C.transport(np.random.default_rng(1), g, B, x, u, C.P_CE_AL, 3.0, positron=True)
    for f in ("x", "u", "T", "t", "path"):
        assert np.allclose(getattr(b, f), getattr(a, f), rtol=1e-12, atol=1e-9), f
    # and the positron in B curls the other way round: not the electron path in B
    c = CJ.transport(jax.random.PRNGKey(0), g, B, x, u, C.P_CE_AL, 3.0, **kw)
    assert np.abs(c.x[:, :2] - p.x[:, :2]).max() > 10.0


@pytest.mark.slow   # statistical NumPy-device comparison of the positron chain, 1000 tracks
def test_positron_foil_births_agree_with_the_numpy_chain():
    rng = np.random.default_rng(12)
    g = _geom(foil_z=tuple(5800.0 + 22.0 * np.arange(5)), ipa=(300.0, 0.5, 6000.0, 7000.0), ring=9.525)
    n = 1000
    k = rng.integers(0, 5, n)
    r = np.sqrt(rng.uniform(21.5 ** 2, 75.0 ** 2, n))
    ph = rng.uniform(0, 2 * np.pi, n)
    x = np.stack([AXIS + r * np.cos(ph), r * np.sin(ph), g.beam.foil_z[k] + rng.uniform(-0.05, 0.05, n)], axis=1)
    u = C.isotropic(rng, n)
    a = C.transport(np.random.default_rng(13), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, backend="jax", positron=True)
    b = CJ.transport(jax.random.PRNGKey(13), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, min_bucket=256, positron=True)
    assert (b.nfoil >= 1).all() and (b.fate != C.LIVE).all()
    for fv in (C.PLANE, C.STOPPED, C.ABSORBED):
        fa, fb = (a.fate == fv).mean(), (b.fate == fv).mean()
        assert fb == pytest.approx(fa, abs=5 * np.sqrt(max(fa, 0.01) / n)), C.FATES[fv]
    for f in ("nfoil", "nipa", "nring"):
        assert getattr(b, f).mean() == pytest.approx(getattr(a, f).mean(), abs=0.1 + 0.1 * getattr(a, f).mean()), f
    pa, pb = a.fate == C.PLANE, b.fate == C.PLANE
    T0 = np.hypot(C.P_CE_AL, 0.511) - 0.511
    assert np.median(T0 - b.T[pb]) == pytest.approx(np.median(T0 - a.T[pa]), rel=0.15)


@pytest.mark.pr_params("float64-1e-09")   # the float32 case: slow
@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-9), (np.float32, 1e-4)])
def test_envelope_exit_through_the_end_face_is_the_recording_plane_crossing(dtype, tol):
    # vacuum, forward tracks near the axis: the first exit of a long, wide envelope is its downstream face, the same
    # crossing as a recording plane there; the transport itself is unchanged by the record
    rng = np.random.default_rng(21)
    g = _geom(**VACUUM)
    x, u = _starts(200, rng, r=10.0, cos=(0.6, 0.8))
    B = [0.05, 0.0, 1.0]
    kw = dict(dtype=dtype, min_bucket=64)
    a = CJ.transport(jax.random.PRNGKey(0), g, B, x, u, C.P_CE_AL, 3.0, z_record=6500.0, **kw)
    b = CJ.transport(jax.random.PRNGKey(0), g, B, x, u, C.P_CE_AL, 3.0, z_record=6500.0,
                     envelope=(850.0, 5600.0, 6500.0), **kw)
    for f in ("fate", "x", "u", "T", "t", "path", "rec_x", "rec_t"):
        np.testing.assert_array_equal(getattr(b, f), getattr(a, f), err_msg=f)
    assert b.env_ok.all() and not b.env_late.any() and (b.env_side == 1).all()
    for e, r in (("env_x", "rec_x"), ("env_u", "rec_u"), ("env_T", "rec_T"), ("env_t", "rec_t")):
        assert np.allclose(getattr(b, e), getattr(a, r), rtol=tol, atol=tol if dtype == np.float64 else 0.2), e
    assert a.env_ok is None


# Per PR: the small case in float64 (256 lanes, enough for the 5 % late-exit bound, in one bucket, so two compiles, with
# and without the record; a 6 m path limit, still past the plane 2.7 m downstream). The full case (600 lanes, buckets
# 1024 down to 64: ten compiles; 30 m) took 190-600 s on a CI runner. The full case and float32 run nightly.
@pytest.mark.pr_params("small-float64")
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("case", ["small", "full"])
def test_envelope_record_of_foil_births_leaves_the_transport_unchanged(dtype, case):
    # electrons born in the foils, isotropic, 1 T: identical transport with and without the record; exits on the
    # envelope surface (radius or end faces), before the plane in time and energy; stopped electrons have none
    rng = np.random.default_rng(22)
    g = _geom(foil_z=tuple(5800.0 + 22.0 * np.arange(5)), ipa=(300.0, 0.5, 6000.0, 7000.0), ring=9.525)
    n, s_max, bucket = (256, 6000.0, 256) if case == "small" else (600, 30000.0, 64)
    k = rng.integers(0, 5, n)
    r = np.sqrt(rng.uniform(21.5 ** 2, 75.0 ** 2, n))
    ph = rng.uniform(0, 2 * np.pi, n)
    x = np.stack([AXIS + r * np.cos(ph), r * np.sin(ph), g.beam.foil_z[k] + rng.uniform(-0.05, 0.05, n)], axis=1)
    u = C.isotropic(rng, n)
    env = (76.0, 5800.0 - 1.0, 5800.0 + 88.0 + 1.0)
    kw = dict(dtype=dtype, min_bucket=bucket, s_max=s_max)
    a = CJ.transport(jax.random.PRNGKey(4), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, **kw)
    b = CJ.transport(jax.random.PRNGKey(4), g, [0.0, 0.0, 1.0], x, u, C.P_CE_AL, 0.0, envelope=env, **kw)
    for f in ("fate", "x", "u", "T", "t", "path", "nfoil", "nipa", "nvac", "nslab", "nstall"):
        np.testing.assert_array_equal(getattr(b, f), getattr(a, f), err_msg=f)
    assert not ((b.fate == C.PLANE) & ~b.env_ok).any()       # nothing reaches the plane without leaving the target
    ok = b.env_ok & ~b.env_late
    assert ok.mean() > 0.9 and b.env_late.mean() < 0.05
    rr = np.hypot(b.env_x[:, 0] - AXIS, b.env_x[:, 1])
    on = np.where(b.env_side == 2, np.abs(rr - env[0]),
                  np.where(b.env_side == 1, np.abs(b.env_x[:, 2] - env[2]), np.abs(b.env_x[:, 2] - env[1])))
    assert np.all(on[ok] < (1e-3 if dtype == np.float64 else 0.05))
    pl = (b.fate == C.PLANE) & b.env_ok
    assert pl.any()    # the plane check below is not empty
    assert np.all(b.env_t[pl] <= b.t[pl] + 1e-3) and np.all(b.env_T[pl] >= b.T[pl] - 1e-3)
    with pytest.raises(ValueError, match="envelope"):
        CJ.transport(jax.random.PRNGKey(4), g, [0.0, 0.0, 1.0], x[:2], u[:2], C.P_CE_AL, 0.0, envelope=(1.0, 2.0, 1.0))
