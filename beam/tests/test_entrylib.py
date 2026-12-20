"""Unit tests: the two-stage stop -> tracker-entry transfer libraries (beamfastsim.entrylib), on synthetic records of
an axially symmetric toy transfer (no transport): build, save/load checks, host vs device draws, the azimuth fold,
the energy and time shifts, refusals."""
import numpy as np
import pytest

from beamfastsim import cechain as C
from beamfastsim import entrylib as EL
from beamfastsim import geometry as G
from mu2efastsim.library.domain import OutOfDomain

AXIS = -3904.0
NF = 5


def _geom(foil_z0=5800.0, plane=8539.9):
    fz = foil_z0 + 22.0 * np.arange(NF)
    beam = G.BeamGeometry(AXIS, fz, np.full(NF, 21.5), np.full(NF, 75.0), np.full(NF, 0.0528), 4204.6, 25.4, 235.0,
                          525.0, 300.0, 0.5, 6000.0, 7000.0, 454.0, 4280.0, 8530.0)
    return C.CEGeometry(beam, 454.0, 728.4, 20.0, z_plane=plane)


def _starts(rng, n, geom, mono=None):
    """Start states in the foils: isotropic; T half at 104.5 MeV and half U(60, 105), or all at ``mono``."""
    b = geom.beam
    k = rng.integers(0, NF, n)
    r = np.sqrt(rng.uniform(21.5 ** 2, 75.0 ** 2, n))
    ph = rng.uniform(-np.pi, np.pi, n)
    x = np.stack([AXIS + r * np.cos(ph), r * np.sin(ph), b.foil_z[k] + rng.uniform(-0.05, 0.05, n)], axis=1)
    u = C.isotropic(rng, n)
    T = np.where(rng.uniform(size=n) < 0.5, 104.5, rng.uniform(60.0, 105.0, n)) if mono is None else np.full(n, mono)
    return x, u, T, rng.uniform(0.0, 1000.0, n)


def _toy_record(x, u, T, t, positron=False):
    """An axially symmetric toy transfer: exit 10 mm along the direction (side 2), lost when going far upstream;
    entry 100 mm further along it and 2700 mm downstream, reached when cos(theta) > 0.3; fixed energy and time
    changes."""
    n = len(x)
    ok = u[:, 2] > -0.9
    ex = x + 10.0 * u
    has = ok & (u[:, 2] > 0.3)
    return dict(species=np.full(n, int(positron), np.int8), x0=x, u0=u, T0=T, t0=t, env_ok=ok,
                env_late=np.zeros(n, bool), env_side=np.full(n, 2, np.int8), env_x=ex, env_u=u, env_T=T - 0.2,
                env_t=t + 1.0, has_entry=has, x1=ex + 100.0 * u + np.array([0.0, 0.0, 2700.0]), u1=u, T1=T - 0.3,
                t1=t + 11.0)


ZP = 8539.9                                                # toy tracker plane


def _beta(T):
    return np.sqrt(T * (T + 2 * EL.ME)) / (T + EL.ME)


def _surface_toy_record(geom, x, u, T, t):
    """The toy transfer with each exit on the target envelope (radius or end face, labelled with its side), so that
    the stage-2 keys locate the exit as they do for chain exits; same losses and energy shifts. Straight flights at
    constant speed: to the envelope, then (cos(theta) > 0.3) on to the plane z = ZP, times from the path lengths, so
    that a donor's time change depends on where it starts."""
    fr = EL.target_frame(geom)
    rel = x[:, :2] - np.array([fr["ax"], 0.0])
    a = u[:, 0] ** 2 + u[:, 1] ** 2
    b = 2.0 * np.sum(rel * u[:, :2], axis=1)
    c = np.sum(rel * rel, axis=1) - fr["r_env"] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where(a > 1e-12, (-b + np.sqrt(b * b - 4.0 * a * c)) / (2.0 * a), np.inf)
        lz = np.where(u[:, 2] > 0, (fr["z_hi"] - x[:, 2]) / u[:, 2],
                      np.where(u[:, 2] < 0, (fr["z_lo"] - x[:, 2]) / u[:, 2], np.inf))
    side = np.where(lr < lz, 2, np.where(u[:, 2] > 0, 1, 0)).astype(np.int8)
    rec = _toy_record(x, u, T, t)
    l1 = np.minimum(lr, lz)
    rec["env_x"] = x + l1[:, None] * u
    rec["env_side"] = side
    rec["env_t"] = t + l1 / (EL.C_MM_NS * _beta(T))
    l2 = np.where(rec["has_entry"], (ZP - rec["env_x"][:, 2]) / np.where(rec["has_entry"], u[:, 2], 1.0), 0.0)
    rec["x1"] = rec["env_x"] + l2[:, None] * u
    rec["t1"] = rec["env_t"] + l2 / (EL.C_MM_NS * _beta(rec["env_T"]))
    return rec


@pytest.fixture(scope="module")
def lib():
    rng = np.random.default_rng(1)
    g = _geom()
    rec = _toy_record(*_starts(rng, 60000, g))
    t1, t2 = EL.build([rec], g, "toy-maps", storage=np.float64)
    return g, t1, t2


@pytest.fixture(scope="module")
def ce_lib():
    """A CE-like toy library (one energy, exits on the envelope): dense enough that most queries find their nearest
    donors within MAX_DISTANCE (about 18 stage-1 donors inside it per query, against about 0.5 in the mixed-energy
    toy, where most queries are level 1 by design: the cell's nearest donors, beyond MAX_DISTANCE)."""
    rng = np.random.default_rng(5)
    g = _geom()
    rec = _surface_toy_record(g, *_starts(rng, 60000, g, mono=104.5))
    t1, t2 = EL.build([rec], g, "toy-maps", storage=np.float64)
    return g, t1, t2


def _loaded(tmp_path, g, t1, t2):
    EL.save_target(tmp_path / "t.npz", t1)
    EL.save_ds(tmp_path / "d.npz", t2)
    return EL.load(tmp_path / "t.npz", tmp_path / "d.npz", g, "toy-maps")


def test_keys_numpy_and_jax_agree(lib):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    g = lib[0]
    fr = EL.target_frame(g)
    x, u, T, _ = _starts(np.random.default_rng(2), 500, g)
    k, phi, kk = EL.keys1(np, fr, x, u, T)
    kj, phij, kkj = EL.keys1(jnp, {**fr, "foil_z": jnp.asarray(fr["foil_z"]), "foil_ht": jnp.asarray(fr["foil_ht"])},
                             jnp.asarray(x), jnp.asarray(u), jnp.asarray(T))
    np.testing.assert_array_equal(np.asarray(kj), k)
    np.testing.assert_allclose(np.asarray(kkj), kk, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(np.asarray(phij), phi, atol=1e-12)
    assert set(np.unique(k)) == set(range(NF)) and (kk[:, 0] >= 0).all() and (kk[:, 0] <= 1).all()


def test_build_layout_and_manifest(lib, tmp_path):
    g, t1, t2 = lib
    assert t1["order"].size == 60000 and t2["order"].size == int(t2["count"].sum())
    assert (np.diff(t1["skey"][t1["start"][0]:t1["start"][0] + t1["count"][0]]) >= 0).all()   # sorted in cos
    m1 = EL.save_target(tmp_path / "t.npz", t1)
    m2 = EL.save_ds(tmp_path / "d.npz", t2)
    assert m1["kind"] == "transfer" and m2["kind"] == "transfer" and m1["subsystem"] == "beam"
    assert m1["name"] == EL.TARGET and m2["name"] == EL.DS
    assert any(a["name"] == "axial symmetry" for a in m1["assumptions"])
    assert any(a["name"] == "time transfer" for a in m2["assumptions"])
    assert any(a["name"] == "pitch transfer" for a in m2["assumptions"])
    assert any(a["name"] == "mirror edge in pitch" for a in m2["assumptions"])
    assert {"z0", "uz0", "T0"} <= {o["name"] for o in m1["outputs"]} and {"z0", "uz0", "T0"} <= set(t2)
    assert "ds_row" in {o["name"] for o in m1["outputs"]}
    assert any(a["name"] == "far stage-2 continuation" for a in m2["assumptions"])
    # each record's own stage-2 row: the exits in record order
    ex = t1["exited"]
    assert (t1["ds_row"][~ex] == -1).all()
    np.testing.assert_array_equal(t1["ds_row"][ex], np.arange(ex.sum()))
    np.testing.assert_allclose(t2["T0"][t1["ds_row"][ex]], t1["T0"][ex] + t1["dT"][ex], rtol=1e-12)


@pytest.mark.parametrize("which", ("lib", "ce_lib"))
def test_host_and_device_draw_the_same_donors_with_the_same_uniforms(which, request, tmp_path):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    g, t1, t2 = request.getfixturevalue(which)
    L = _loaded(tmp_path, g, t1, t2)
    rng = np.random.default_rng(3)
    x, u, T, t = _starts(rng, 3000, g, mono=104.5 if which == "ce_lib" else None)
    us = rng.uniform(size=(3000, 4))
    h = EL.sample_numpy_uniforms(L, us, x, u, T, t)
    d = {k: np.asarray(v) for k, v in EL.sample_uniforms(EL.to_device(L, np.float64), us, x, u, T, t).items()}
    for k in ("has_entry", "exited", "level1", "level2"):
        np.testing.assert_array_equal(d[k], h[k], err_msg=k)
    m = h["has_entry"]
    for k in ("x", "u", "T", "t"):
        np.testing.assert_allclose(d[k][m], h[k][m], rtol=1e-10, atol=1e-8, err_msg=k)
    if which == "ce_lib":
        assert (h["level1"] == 0).mean() > 0.5             # most queries find near donors in the dense toy
    assert set(np.unique(h["level1"])) <= {0, 1, 2}


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_draws_reproduce_the_toy_transfer(ce_lib, tmp_path, dtype):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    g, t1, t2 = ce_lib
    L = _loaded(tmp_path, g, t1, t2)
    x, u, T, t = _starts(np.random.default_rng(4), 20000, g, mono=104.5)
    d = {k: np.asarray(v) for k, v in EL.sample(EL.to_device(L, dtype), jax.random.PRNGKey(0), x, u, T, t).items()}
    truth = (u[:, 2] > 0.3)
    assert abs(d["has_entry"].mean() - truth.mean()) < 0.02
    m = d["has_entry"]
    tol = 1e-3 if dtype == np.float32 else 1e-9
    np.testing.assert_allclose(d["T"][m], T[m] - 0.3, atol=10 * tol + 1e-4)      # energy change carried as a shift
    assert ((d["level1"][m] == 0) & (d["level2"][m] == 0)).mean() > 0.5
    # the drawn entry follows the query's own entry (nearest donors, the azimuth turned back): its error is well
    # below the spread between different queries' entries, which an in-cell draw would reproduce
    true = _surface_toy_record(g, x, u, T, t)
    x1 = true["x1"][m]
    other = x1[np.random.default_rng(7).permutation(len(x1))]

    def r(v):
        return np.hypot(v[:, 0] - AXIS, v[:, 1])
    assert np.median(np.abs(r(d["x"][m]) - r(x1))) < 0.5 * np.median(np.abs(r(other) - r(x1)))
    # times: the donors' transit placed at the query's start is unbiased, within the donors' spread in cos(theta);
    # compared where the query itself reaches the plane too (near cos(theta) = 0.3 a donor can differ)
    assert (m & ~true["has_entry"]).mean() < 0.03
    mt = m & true["has_entry"]
    dt_err = d["t"][mt] - true["t1"][mt]
    assert abs(np.mean(dt_err)) < 0.1 and np.median(np.abs(dt_err)) < 1.0
    # directions: the toy keeps the start direction to the plane, so the pitch transfers give the query's own cos(theta)
    cerr = d["u"][mt, 2] - u[mt, 2]
    assert np.median(np.abs(cerr)) < 1e-4 and np.mean(np.abs(cerr)) < 2e-3


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_pitch_transfer_scales_the_transverse_momentum(dtype):
    """The plane direction keeps the donor's transverse azimuth and u_z sign; its transverse momentum is the donor's
    times the query's over the donor's at the exit. Equal exits change nothing; near-axial exits keep the donor's
    direction; the plane sine is capped. Host and device agree."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    rng = np.random.default_rng(3)
    n = 400
    u1 = C.isotropic(rng, n)
    u1[:, 2] = np.where(np.arange(n) % 2, 1.0, -1.0) * (np.abs(u1[:, 2]) + 0.05)     # both signs of u_z
    u1 /= np.linalg.norm(u1, axis=1)[:, None]
    T1, T1d = rng.uniform(90.0, 105.0, n), rng.uniform(90.0, 105.0, n)
    Tq, Td = rng.uniform(95.0, 105.0, n), rng.uniform(95.0, 105.0, n)
    uzq, uzd = rng.uniform(-0.9, 0.9, n), rng.uniform(-0.9, 0.9, n)
    out = EL._pitch(np, u1, T1, T1d, uzq, Tq, uzd, Td)
    p = lambda T: np.sqrt(T * (T + 2 * EL.ME))                # noqa: E731
    s1 = np.hypot(u1[:, 0], u1[:, 1])
    raw = s1 * p(T1d) / p(T1) * p(Tq) * np.sqrt(1 - uzq ** 2) / (p(Td) * np.sqrt(1 - uzd ** 2))
    want = np.minimum(raw, np.maximum(EL.S_CAP, s1))
    np.testing.assert_allclose(np.hypot(out[:, 0], out[:, 1]), want, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(np.arctan2(out[:, 1], out[:, 0]), np.arctan2(u1[:, 1], u1[:, 0]), atol=1e-12)
    assert (np.sign(out[:, 2]) == np.sign(u1[:, 2])).all()
    np.testing.assert_allclose(EL._pitch(np, u1, T1, T1, uzq, Tq, uzq, Tq), u1, atol=1e-12)
    axial = np.full(n, 0.5 * EL.PERP_MIN)
    np.testing.assert_array_equal(EL._pitch(np, u1, T1, T1d, np.sqrt(1 - axial ** 2), Tq, uzd, Td), u1)
    dev = np.asarray(EL._pitch(jnp, *(jnp.asarray(v, dtype) for v in (u1, T1, T1d, uzq, Tq, uzd, Td))))
    np.testing.assert_allclose(dev, out, atol=1e-4 if dtype == np.float32 else 1e-12)


def test_stage2_cos_key_is_weighted_going_upstream(lib):
    """The stage-2 cos(theta) key is cos(theta) at and above zero and BACK_W times it below (monotonic, so the window
    order is kept); stage 1 is unweighted."""
    g = lib[0]
    fr = EL.target_frame(g)
    x, u, T, _ = _starts(np.random.default_rng(8), 500, g)
    _, kk = EL.keys2(np, fr, x, u, T, np.full(len(x), 2))
    c = u[:, 2] / np.linalg.norm(u, axis=1)
    np.testing.assert_allclose(kk[:, EL.W2], np.where(c < 0, EL.BACK_W * c, c), rtol=1e-12)
    assert (np.diff(kk[np.argsort(c), EL.W2]) >= 0).all()
    np.testing.assert_allclose(EL.keys1(np, fr, x, u, T)[2][:, EL.W1], c, rtol=1e-12)


def test_transit_places_the_donor_time_at_the_query_start():
    """Straight flight to a plane at constant speed: the donor's time change at another start z (same direction)
    and another energy (same path) is the query's exactly, downstream or upstream; opposite directions or a slow
    axial speed take no axial shift."""
    uz = np.array([0.5, 0.8, 0.95])
    zd, zq = np.array([10.0, -40.0, 3.0]), np.array([-25.0, 12.0, 3.0])
    Td, Tq = np.array([104.5, 2.0, 0.8]), np.array([104.5, 2.0, 0.8])
    path = lambda z: (ZP - z) / uz
    dt_d = path(zd) / (EL.C_MM_NS * _beta(Td))
    np.testing.assert_allclose(EL._transit(np, dt_d, Td, zd, uz, Tq, zq, uz), path(zq) / (EL.C_MM_NS * _beta(Tq)),
                               rtol=1e-12)
    Tq2 = np.array([50.0, 0.5, 3.0])                       # another energy, the same start: the speed ratio
    np.testing.assert_allclose(EL._transit(np, dt_d, Td, zd, uz, Tq2, zd, uz), path(zd) / (EL.C_MM_NS * _beta(Tq2)),
                               rtol=1e-12)
    zu = -500.0                                            # an upstream plane, reached going upstream
    up = lambda z: (z - zu) / uz
    dt_u = up(zd) / (EL.C_MM_NS * _beta(Td))
    np.testing.assert_allclose(EL._transit(np, dt_u, Td, zd, -uz, Td, zq, -uz), up(zq) / (EL.C_MM_NS * _beta(Td)),
                               rtol=1e-12)
    np.testing.assert_allclose(EL._transit(np, dt_d, Td, zd, uz, Td, zq, -uz), dt_d, rtol=1e-12)   # opposite
    slow = np.full(3, 0.5 * EL.UZ_MIN)
    np.testing.assert_allclose(EL._transit(np, dt_d, Td, zd, slow, Td, zq, slow), dt_d, rtol=1e-12)


@pytest.mark.parametrize("backend", ("numpy", "jax"))
def test_entry_row_continues_the_stage1_donor_only_when_far_and_entering(backend):
    """The entry state's row: the drawn one at levels other than 1; at level 1 the stage-1 donor's own stage-2 row
    where that path exists, reaches the plane and leaves the query energy above zero."""
    if backend == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as xp
    else:
        xp = np
    t1 = dict(ds_row=xp.asarray([0, -1, 1, 2]))
    t2 = dict(has_entry=xp.asarray([True, False, True]), dT=xp.asarray([-1.0, -1.0, -5.0]))
    r1 = xp.asarray([0, 0, 1, 2, 3, 3])
    l2 = xp.asarray([0, 1, 1, 1, 1, 1])
    Te = xp.asarray([10.0, 10.0, 10.0, 10.0, 3.0, 10.0])
    got = EL._entry_row(xp, t1, t2, r1, xp.full(6, 1), l2, Te)
    # level 0 | own path | stage-1 donor did not exit | own path does not enter | energy runs out | own path
    np.testing.assert_array_equal(np.asarray(got), [1, 0, 1, 1, 1, 2])


@pytest.fixture(scope="module")
def corr_lib():
    """The mixed-energy toy with a per-record loss w ~ U(0, 1) MeV in both stages (stage 1 loses 0.2 + w, stage 2
    0.1 + w): along one training path the two stages' losses are equal, so the total loss is 0.3 + 2w (variance 1/3);
    two independent donors would give variance 1/6."""
    rng = np.random.default_rng(21)
    g = _geom()
    x, u, T, t = _starts(rng, 60000, g)
    rec = _toy_record(x, u, T, t)
    w = rng.uniform(size=len(T))
    rec["env_T"] = T - 0.2 - w
    rec["T1"] = rec["env_T"] - 0.1 - w
    t1, t2 = EL.build([rec], g, "toy-maps", storage=np.float64)
    return g, t1, t2


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_far_stage2_draws_keep_the_correlation_of_the_two_stages_losses(corr_lib, tmp_path, dtype):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    g, t1, t2 = corr_lib
    L = _loaded(tmp_path, g, t1, t2)
    x, u, T, t = _starts(np.random.default_rng(22), 6000, g)
    h = EL.sample_numpy(L, np.random.default_rng(23), x, u, T, t)
    d = {k: np.asarray(v) for k, v in EL.sample(EL.to_device(L, dtype), jax.random.PRNGKey(2), x, u, T, t).items()}
    tol = 2e-3 if dtype == np.float32 else 1e-9
    for out in (h, d):
        far = (out["level2"] == 1) & out["has_entry"]
        assert far.sum() > 300
        loss = T[far] - out["T"][far]
        assert loss.min() > 0.3 - tol and loss.max() < 2.3 + tol
        assert np.var(loss) > 0.27                          # 1/3 along own paths; 1/6 from independent donors


def test_sparse_cells_take_the_nearest_donor_not_a_uniform_one(lib, tmp_path):
    """In the mixed-energy toy most queries have no donor within MAX_DISTANCE (level 1). Their donor is still the
    cell's nearest, so whether they reach the plane (cos(theta) > 0.3 in the toy) follows the query; a uniform
    donor of the cell would agree only about half the time."""
    g, t1, t2 = lib
    L = _loaded(tmp_path, g, t1, t2)
    x, u, T, t = _starts(np.random.default_rng(12), 4000, g)
    h = EL.sample_numpy(L, np.random.default_rng(13), x, u, T, t)
    far = h["level1"] == 1
    assert far.mean() > 0.2
    truth = u[:, 2] > 0.3
    assert (h["has_entry"][far] == truth[far]).mean() > 0.85


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_a_query_whose_energy_runs_out_has_no_entry(lib, tmp_path, dtype):
    """The toy loses 0.2 MeV to the envelope and 0.1 MeV more to the plane: a start at 0.25 MeV exits and stops
    before the plane (no entry, as the chain stops a lane at T <= 0); one at 0.15 MeV does not exit."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    g, t1, t2 = lib
    L = _loaded(tmp_path, g, t1, t2)
    x, u, _, t = _starts(np.random.default_rng(14), 400, g)
    u = np.tile([0.0, 0.0, 1.0], (400, 1)) + 0.05 * np.random.default_rng(15).normal(size=(400, 3))
    for T0, exits in ((0.25, True), (0.15, False)):
        T = np.full(400, T0)
        h = EL.sample_numpy(L, np.random.default_rng(16), x, u, T, t)
        d = {k: np.asarray(v) for k, v in EL.sample(EL.to_device(L, dtype), jax.random.PRNGKey(1), x, u, T, t).items()}
        for out in (h, d):
            assert not out["has_entry"].any()
            assert out["exited"].all() == exits and out["exited"].any() == exits


def test_the_draw_turns_with_the_query_azimuth(lib, tmp_path):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    g, t1, t2 = lib
    L = _loaded(tmp_path, g, t1, t2)
    dl = EL.to_device(L, np.float64)
    rng = np.random.default_rng(5)
    x, u, T, t = _starts(rng, 2000, g)
    us = rng.uniform(size=(2000, 4))
    a = 1.234

    def turn(v, centre):
        w = v - centre
        c, s = np.cos(a), np.sin(a)
        return np.stack([c * w[:, 0] - s * w[:, 1], s * w[:, 0] + c * w[:, 1], w[:, 2]], axis=1) + centre
    axis = np.array([AXIS, 0.0, 0.0])
    d0 = {k: np.asarray(v) for k, v in EL.sample_uniforms(dl, us, x, u, T, t).items()}
    d1 = {k: np.asarray(v) for k, v in EL.sample_uniforms(dl, us, turn(x, axis), turn(u, 0.0), T, t).items()}
    same = (d0["level1"] == d1["level1"]) & (d0["level2"] == d1["level2"])
    assert same.mean() > 0.99                              # the keys do not see the azimuth (rounding aside)
    m = same & d0["has_entry"] & d1["has_entry"]
    np.testing.assert_allclose(d1["x"][m], turn(d0["x"][m], axis), atol=1e-6)
    np.testing.assert_allclose(d1["u"][m], turn(d0["u"][m], 0.0), atol=1e-9)


def test_refusals(lib, tmp_path):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    g, t1, t2 = lib
    L = _loaded(tmp_path, g, t1, t2)
    x, u, T, t = _starts(np.random.default_rng(6), 10, g)
    x[3, 2] += 500.0                                       # outside the target envelope
    with pytest.raises(OutOfDomain) as e:
        EL.sample_numpy(L, np.random.default_rng(0), x, u, T, t)
    assert e.value.rows.tolist() == [3] and e.value.library == EL.TARGET
    with pytest.raises(OutOfDomain) as e:
        EL.sample(EL.to_device(L), jax.random.PRNGKey(0), x, u, T, t)
    assert e.value.rows.tolist() == [3]
    with pytest.raises(OutOfDomain):
        EL.record(g, (0.0, 0.0, 1.0), x, u, np.full(10, 100.0), t)
    with pytest.raises(ValueError, match="physics"):
        EL.record(g, (0.0, 0.0, 1.0), x[:3], u[:3], np.full(3, 100.0), t[:3], msc=False)
    with pytest.raises(EL.LibraryMismatch, match="another target"):          # stage 1 pins the field too
        EL.load(tmp_path / "t.npz", tmp_path / "d.npz", g, "other-maps")
    with pytest.raises(EL.LibraryMismatch, match="another layout"):
        EL.load(tmp_path / "t.npz", tmp_path / "d.npz", _geom(plane=8600.0), "toy-maps")
    with pytest.raises(EL.LibraryMismatch, match="another target"):
        EL.load(tmp_path / "t.npz", tmp_path / "d.npz", _thin(), "toy-maps")
    t1b, t2b = EL.build([_toy_record(*_starts(np.random.default_rng(8), 2000, g))], g, "toy-maps")
    EL.save_target(tmp_path / "t_other.npz", t1b)
    t2c = dict(t2b, target_identity=np.array("another stage 1"))
    EL.save_ds(tmp_path / "d_other.npz", t2c)
    with pytest.raises(EL.LibraryMismatch, match="another target library"):
        EL.load(tmp_path / "t_other.npz", tmp_path / "d_other.npz", g, "toy-maps")
    with pytest.raises(ValueError, match="no shipped"):
        EL.resolve("default")


def _thin():
    g = _geom()
    b = g.beam
    beam = G.BeamGeometry(b.axis_x, b.foil_z, b.foil_rin, b.foil_rout, b.foil_ht * 2, b.tsda_z, b.tsda_hl, b.tsda_rin,
                          b.tsda_rout, b.ipa_r, b.ipa_t, b.ipa_z0, b.ipa_z1, b.opa_rin, b.opa_z0, b.opa_z1)
    return C.CEGeometry(beam, 454.0, 728.4, 20.0, z_plane=8539.9)


def test_identities_pin_placement_field_and_outer_absorber():
    g, h = _geom(), _geom(foil_z0=5900.0)
    assert EL.target_identity(EL.target_frame(g), "m") != EL.target_identity(EL.target_frame(h), "m")  # moved
    assert EL.target_identity(EL.target_frame(g), "m") != EL.target_identity(EL.target_frame(g), "n")  # field
    assert EL.layout_identity(g, "m") != EL.layout_identity(h, "m")
    import dataclasses
    tapered = dataclasses.replace(g, opa_rin1=g.opa_rin1 + 10.0)
    assert EL.layout_identity(g, "m") != EL.layout_identity(tapered, "m")


def test_maps_identity_covers_the_grids(tmp_path):
    (tmp_path / "A.header").write_text("h")
    (tmp_path / "A.bin").write_bytes(b"1")
    one = EL.maps_identity([tmp_path / "A.header"])
    (tmp_path / "A.bin").write_bytes(b"2")
    assert EL.maps_identity([tmp_path / "A.header"]) != one


def test_surface_bins_survive_tied_coordinates(lib):
    g = lib[0]
    rec = _toy_record(*_starts(np.random.default_rng(9), 4000, g))
    face = np.arange(4000) % 2 == 0
    rec["env_side"] = np.where(face, 1, 2).astype(np.int8)
    rec["env_x"][face] = [AXIS + 30.0, 0.0, 5900.0]            # every end-face exit at one radius
    t1, t2 = EL.build([rec], g, "toy-maps")
    assert t2["s_edges"].shape == (2, EL.NS2 + 1)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_chunked_draws_equal_one_step_and_directions_need_not_be_unit(lib, tmp_path, dtype):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    g, t1, t2 = lib
    dl = EL.to_device(_loaded(tmp_path, g, t1, t2), dtype)
    rng = np.random.default_rng(10)
    x, u, T, t = _starts(rng, 1000, g)
    us = rng.uniform(size=(1000, 4))
    one = EL.sample_uniforms(dl, us, x, u, T, t)
    for got in (EL.sample_uniforms(dl, us, x, u, T, t, chunk=96), EL.sample_uniforms(dl, us, x, 3.0 * u, T, t)):
        for k in ("has_entry", "exited", "level1", "level2"):
            np.testing.assert_array_equal(np.asarray(got[k]), np.asarray(one[k]), err_msg=k)
        m = np.asarray(one["has_entry"])
        for k in ("x", "u", "T", "t"):
            np.testing.assert_allclose(np.asarray(got[k])[m], np.asarray(one[k])[m],
                                       rtol=1e-5 if dtype == np.float32 else 1e-12, atol=1e-3, err_msg=k)


def test_domain_counts_count_the_levels():
    c = EL.domain_counts(np.array([0, 0, 1, 3]), np.array([0, 2, -1, -1]))
    assert c.lookups == 4


def test_ce_transport_level_sets_the_entry_library():
    from beamfastsim import approximations as BA
    a = [x for x in BA.W2.approximations if x.name == "ce_transport"][0]
    assert a.default == "transported" and a.sets == {"library": {"entry_library": "default"}}
