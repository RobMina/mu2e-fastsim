"""Unit tests: the TS transfer library (beamfastsim.tslib), on synthetic records of a toy TS transfer and on toy device
chains (the straight tube of test_tsdevice, the uniform-field DS of test_transport_resident): exact donor outcomes,
the transfers by hand, the levels and the domain counter, refusals, host vs device draws in both dtypes, save/load,
the training records and starts, and the library chain against the DS stage."""
import inspect
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from beamfastsim import approximations as BA  # noqa: E402
from beamfastsim import tsdevice as TD, tslib as TL, tsphysics as phys  # noqa: E402
from mu2efastsim.library.domain import OutOfDomain  # noqa: E402

Z0, X0, ZE = -4004.0, 3904.0, 4179.0        # toy TS entrance plane, its axis x, and the DS entrance plane
L = 6000.0                                  # toy TS path length
F = 0.8                                     # toy exit sin(theta) over the entrance one
DP = -3.0                                   # toy |p| change


def _mass(pdg):
    return np.where(np.abs(pdg) == 211, phys.MPI, phys.MMU)


def _beta(pm, m):
    return pm / np.hypot(pm, m)


def _starts(rng, n, sp=None):
    """Entrance states on the plane z = Z0 about x = X0: cos(theta) U(0.6, 1), |p| log-uniform 20-200 MeV/c, the
    species uniform (or ``sp``)."""
    sp = rng.integers(0, 4, n) if sp is None else np.full(n, sp)
    pdg = np.asarray(TL.PDGS)[sp]
    x = np.stack([X0 + rng.normal(0, 30, n), rng.normal(0, 30, n), np.full(n, Z0)], 1)
    c, ph = rng.uniform(0.6, 1.0, n), rng.uniform(-np.pi, np.pi, n)
    s = np.sqrt(1 - c * c)
    pm = np.exp(rng.uniform(np.log(20.0), np.log(200.0), n))
    return x, np.stack([s * np.cos(ph), s * np.sin(ph), c], 1) * pm[:, None], rng.uniform(0, 100, n), pdg


def _toy_records(x, p, t, pdg):
    """A toy TS: the DS plane is reached when cos(theta) > 0.7 and |p| > 30 MeV/c (else a wall); |p| changes by DP;
    the exit sin(theta) is F times the entrance one, the azimuth turned by 1 rad; the transit is L at the entrance
    speed; x, y on the DS side, mirrored and halved; pions below 100 MeV/c arrive as muons (-13 sign(pdg))."""
    pm = np.linalg.norm(p, axis=1)
    u = p / pm[:, None]
    fate = np.where((u[:, 2] > 0.7) & (pm > 30.0), TD.DS, TD.WALL).astype(np.int8)
    pdg1 = np.where((np.abs(pdg) == 211) & (pm < 100.0), -13 * np.sign(pdg), pdg).astype(np.int64)
    s1, ph = F * np.hypot(u[:, 0], u[:, 1]), np.arctan2(u[:, 1], u[:, 0]) + 1.0
    u1 = np.stack([s1 * np.cos(ph), s1 * np.sin(ph), np.sqrt(1 - s1 * s1)], 1)
    x1 = np.stack([-X0 - 0.5 * (x[:, 0] - X0), 0.5 * x[:, 1], np.full(len(x), ZE)], 1)
    return dict(species=TL.species(np, pdg).astype(np.int8), x0=x, p0=p, t0=t, pdg0=pdg, fate=fate, x1=x1,
                p1=(pm + DP)[:, None] * u1, t1=t + L / (phys.C_MM_NS * _beta(pm, _mass(pdg))), pdg1=pdg1,
                enter=(fate == TD.DS) & (np.abs(pdg1) == 13))


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(1)
    rec = _toy_records(*_starts(rng, 40000))
    return rec, TL.build(rec, "toy-ts", storage=np.float64)


def _host(d):
    return {k: np.asarray(v) for k, v in d.items()}


def _dev(tab, dtype, us, life, x, p, t, pdg, **kw):
    return _host(TL.sample_uniforms(TL.to_device(tab, dtype), us, life, x, p, t, pdg, **kw))


DTYPES = (np.float64, np.float32)


@pytest.mark.parametrize("dtype", (None,) + DTYPES)
def test_a_query_equal_to_a_donor_start_takes_the_donor_outcome(toy, dtype):
    """Level 0 with the first of the K nearest picked (uniform 0): the query is its own donor, and the transfers
    change nothing (equal |p|, speed and sine), so it gets the donor's fate, species and DS-entrance state."""
    rec, tab = toy
    rows = np.random.default_rng(2).choice(len(rec["fate"]), 400, replace=False)
    q = [rec[k][rows] for k in ("x0", "p0", "t0", "pdg0")]
    us, life = np.zeros((400, 2)), np.full(400, 123.0)
    out = TL.sample_numpy_uniforms(tab, us, life, *q) if dtype is None else _dev(tab, dtype, us, life, *q)
    same = out["donor"] == rows
    assert same.mean() == 1.0 if dtype != np.float32 else same.mean() > 0.99
    assert (out["level"][same] == 0).all()
    np.testing.assert_array_equal(out["fate"][same], rec["fate"][rows][same])
    np.testing.assert_array_equal(out["pdg"][same], rec["pdg1"][rows][same])
    np.testing.assert_array_equal(out["enter"][same], rec["enter"][rows][same])
    ds = same & (rec["fate"][rows] == TD.DS)
    assert ds.sum() > 100 and (rec["enter"][rows][same] != rec["enter"][rows][same][0]).any()
    f32 = dtype == np.float32
    np.testing.assert_allclose(out["x"][ds], rec["x1"][rows][ds], rtol=0, atol=5e-3 if f32 else 1e-9)
    np.testing.assert_allclose(out["p"][ds], rec["p1"][rows][ds], rtol=1e-5 if f32 else 1e-12,
                               atol=1e-4 if f32 else 1e-9)
    np.testing.assert_allclose(out["t"][ds], rec["t1"][rows][ds], rtol=1e-5 if f32 else 1e-12)
    ent = same & rec["enter"][rows]
    np.testing.assert_allclose(out["remaining"][ent], 123.0, rtol=1e-6)
    assert (out["remaining"][~out["enter"]] == 0).all()


def _hand_records():
    """Three donors: a mu- reaching the DS (|p| 40 -> 38, sin(theta) 0.3 -> 0.4 at azimuth 90 degrees, 50 ns), a pi-
    arriving as a mu- (|p| 60 -> 55, sine 0.2 -> 0.1 at azimuth 0, 40 ns), a mu+ lost on a wall."""
    def d(s, phi=0.0):
        return np.array([s * np.cos(phi), s * np.sin(phi), np.sqrt(1 - s * s)])
    x0 = np.array([[X0, 0.0, Z0], [X0 + 3.0, 1.0, Z0], [X0 - 2.0, 4.0, Z0]])
    p0 = np.stack([40.0 * d(0.3), 60.0 * d(0.2), 50.0 * d(0.5)])
    p1 = np.stack([38.0 * d(0.4, np.pi / 2), 55.0 * d(0.1), np.zeros(3)])
    x1 = np.array([[-X0 + 5.0, 2.0, ZE], [-X0 - 7.0, -3.0, ZE], [0.0, 0.0, 0.0]])
    pdg0, pdg1 = np.array([13, -211, -13]), np.array([13, 13, -13])
    fate = np.array([TD.DS, TD.DS, TD.WALL], np.int8)
    return dict(species=TL.species(np, pdg0).astype(np.int8), x0=x0, p0=p0, t0=np.zeros(3), pdg0=pdg0, fate=fate,
                x1=x1, p1=p1, t1=np.array([50.0, 40.0, 3.0]), pdg1=pdg1, enter=np.array([True, True, False]))


def _hand_queries():
    """mu- (|p| 30, sine 0.45 at 90 degrees, t 7); pi- (|p| 45, sine 0.2, t 0: an empty |p| bin); mu+ (wall); pi+
    (no donor); mu- at |p| 1.5 (runs out); mu- equal to its donor's start."""
    def d(s, phi=0.0):
        return np.array([s * np.cos(phi), s * np.sin(phi), np.sqrt(1 - s * s)])
    x = np.array([[X0 + 10.0, -5.0, Z0], [X0, 0.0, Z0], [X0, 0.0, Z0], [X0, 0.0, Z0], [X0, 0.0, Z0], [X0, 0.0, Z0]])
    p = np.stack([30.0 * d(0.45, np.pi / 2), 45.0 * d(0.2), 50.0 * d(0.5), 50.0 * d(0.5), 1.5 * d(0.3),
                  40.0 * d(0.3)])
    return x, p, np.array([7.0, 0.0, 0.0, 0.0, 0.0, 0.0]), np.array([13, -211, -13, 211, 13, 13])


@pytest.mark.parametrize("dtype", (None,) + DTYPES)
def test_transfers_by_hand(dtype):
    tab = TL.build(_hand_records(), "hand", storage=np.float64)
    x, p, t, pdg = _hand_queries()
    life = np.arange(1.0, 7.0) * 100.0
    us = np.full((6, 2), 0.5)
    out = TL.sample_numpy_uniforms(tab, us, life, x, p, t, pdg) if dtype is None else \
        _dev(tab, dtype, us, life, x, p, t, pdg)
    tol = dict(rtol=1e-5, atol=1e-4) if dtype == np.float32 else dict(rtol=1e-12, atol=1e-9)
    bq = lambda pm, m: pm / np.hypot(pm, m)                                  # noqa: E731
    # mu-: |p| 30 - 2; time 7 + 50 x beta(40) / beta(30); sine 0.4 x 0.45 / 0.3 = 0.6 at the donor's azimuth
    assert out["enter"][0] and out["fate"][0] == TD.DS and out["pdg"][0] == 13 and out["donor"][0] == 0
    np.testing.assert_allclose(out["p"][0], 28.0 * np.array([0.0, 0.6, 0.8]), **tol)
    np.testing.assert_allclose(out["t"][0], 7.0 + 50.0 * bq(40.0, phys.MMU) / bq(30.0, phys.MMU), **tol)
    np.testing.assert_allclose(out["x"][0], [-X0 + 5.0, 2.0, ZE], **tol)
    np.testing.assert_allclose(out["remaining"][0], 100.0, **tol)
    # pi- -> mu-: |p| 45 - 5; time 40 x beta(60) / beta(45) at the pion mass; the same sine
    assert out["enter"][1] and out["pdg"][1] == 13 and out["level"][1] == 2 and out["donor"][1] == 1
    np.testing.assert_allclose(out["p"][1], 40.0 * np.array([0.1, 0.0, np.sqrt(0.99)]), **tol)
    np.testing.assert_allclose(out["t"][1], 40.0 * bq(60.0, phys.MPI) / bq(45.0, phys.MPI), **tol)
    # mu+: the donor's wall; pi+: no donor; mu- at 1.5 MeV/c: 1.5 - 2 <= 0 ranges out
    assert not out["enter"][2] and out["fate"][2] == TD.WALL and out["pdg"][2] == -13
    assert not out["enter"][3] and out["fate"][3] == TL.NO_DONOR and out["level"][3] == 3 and out["donor"][3] == -1
    assert out["pdg"][3] == 211
    assert not out["enter"][4] and out["fate"][4] == TD.RANGEOUT
    for i in (2, 3, 4):
        assert (out["p"][i] == 0).all() and out["t"][i] == 0 and out["remaining"][i] == 0


@pytest.mark.parametrize("dtype", (None,) + DTYPES)
def test_levels_and_the_domain_counter(dtype):
    """Level 0: a query at its donor's start; 1: a far query in an occupied cell; 2: an empty cell of a species with
    donors; 3: a species without donors. The counter counts them."""
    tab = TL.build(_hand_records(), "hand", storage=np.float64)
    x, p, t, pdg = _hand_queries()
    us = np.full((6, 2), 0.5)
    out = TL.sample_numpy_uniforms(tab, us, np.ones(6), x, p, t, pdg) if dtype is None else \
        _dev(tab, dtype, us, np.ones(6), x, p, t, pdg)
    np.testing.assert_array_equal(out["level"], [1, 2, 1, 3, 1, 0])
    c = TL.domain_counts(out["level"])
    assert c.lookups == 6 and c.levels[TL.FALLBACK] == {"0": 1, "1": 3, "2": 1, "3": 1}
    assert c.fallback(TL.FALLBACK) == 5
    c2 = TL.domain_counts(out["level"], c)
    assert c2.lookups == 12


@pytest.mark.parametrize("backend", ("numpy", "jax"))
def test_queries_outside_the_domain_are_refused(backend):
    tab = TL.build(_hand_records(), "hand", storage=np.float64)
    x, p, t, pdg = _hand_queries()
    us = np.full((6, 2), 0.5)

    def run(x, p, pdg):
        if backend == "numpy":
            return TL.sample_numpy_uniforms(tab, us, np.ones(6), x, p, t, pdg)
        return TL.sample_uniforms(TL.to_device(tab), us, np.ones(6), x, p, t, pdg)
    bad = pdg.copy()
    bad[2] = 11
    with pytest.raises(OutOfDomain, match="species") as e:
        run(x, p, bad)
    assert e.value.rows.tolist() == [2] and e.value.library == TL.NAME
    p0 = p.copy()
    p0[4] = 0.0
    with pytest.raises(OutOfDomain, match="momentum") as e:
        run(x, p0, pdg)
    assert e.value.rows.tolist() == [4]
    off = x.copy()
    off[1, 2] += 5.0
    with pytest.raises(OutOfDomain, match="entrance plane") as e:
        run(off, p, pdg)
    assert e.value.rows.tolist() == [1]


def test_manifest_and_a_mismatch_refused_at_load(toy, tmp_path):
    _, tab = toy
    m = TL.save(tmp_path / "lib.npz", tab, seeds=dict(jitter=1))
    assert m["kind"] == "transfer" and m["name"] == TL.NAME and m["subsystem"] == "beam"
    assert m["geometry"]["hash"] == "toy-ts" and m["seeds"] == dict(jitter=1)
    assert {a["name"] for a in m["assumptions"]} >= {"no azimuth fold", "pitch transfer", "time transfer"}
    assert any(o["name"] == "enter" and o["dtype"] == "bool" for o in m["outputs"])
    TL.load(tmp_path / "lib.npz", "toy-ts")
    with pytest.raises(TL.LibraryMismatch, match="another TS geometry"):
        TL.load(tmp_path / "lib.npz", "another-ts")
    TL.save(tmp_path / "old.npz", dict(tab, schema=np.int64(0)))
    with pytest.raises(TL.LibraryMismatch, match="schema 0.*rebuild"):
        TL.load(tmp_path / "old.npz", "toy-ts")


def test_save_load_round_trip(toy, tmp_path):
    rec, tab = toy
    TL.save(tmp_path / "lib.npz", tab)
    back = TL.load(tmp_path / "lib.npz", "toy-ts")
    assert set(back) == set(tab)
    for k in tab:
        np.testing.assert_array_equal(np.asarray(back[k]), np.asarray(tab[k]), err_msg=k)
    rng = np.random.default_rng(3)
    x, p, t, pdg = _starts(rng, 500)
    us, life = rng.uniform(size=(500, 2)), rng.exponential(phys.TAU_MU_NS, 500)
    a, b = (TL.sample_numpy_uniforms(lib, us, life, x, p, t, pdg) for lib in (tab, back))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    # storage float32 halves the floats and keeps the indices
    t32 = TL.build(rec, "toy-ts")
    assert t32["keys"].dtype == np.float32 and t32["x1"].dtype == np.float32 and t32["order"].dtype == np.int64


@pytest.mark.parametrize("dtype", DTYPES)
def test_device_draw_agrees_with_the_host_twin(toy, dtype):
    _, tab = toy
    rng = np.random.default_rng(4)
    x, p, t, pdg = _starts(rng, 3000)
    us, life = rng.uniform(size=(3000, 2)), rng.exponential(phys.TAU_MU_NS, 3000)
    h = TL.sample_numpy_uniforms(tab, us, life, x, p, t, pdg)
    d = _dev(tab, dtype, us, life, x, p, t, pdg)
    assert set(np.unique(h["level"])) <= {0, 1, 2} and h["enter"].any() and (~h["enter"]).any()
    same = d["donor"] == h["donor"]
    if dtype == np.float64:
        assert same.all()
        for k in ("enter", "fate", "pdg", "level"):
            np.testing.assert_array_equal(d[k], h[k], err_msg=k)
        for k in ("x", "p", "t", "remaining"):
            np.testing.assert_allclose(d[k], h[k], rtol=1e-12, atol=1e-9, err_msg=k)
        return
    # float32: the keys round, so a near tie may pick another donor; where the donor is the same the outcome is
    assert same.mean() > 0.99
    for k in ("enter", "fate", "pdg"):
        np.testing.assert_array_equal(d[k][same], h[k][same], err_msg=k)
    assert d["x"].dtype == np.float32
    np.testing.assert_allclose(d["x"][same], h["x"][same], rtol=0, atol=5e-3)
    np.testing.assert_allclose(d["p"][same], h["p"][same], rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(d["t"][same], h["t"][same], rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(d["remaining"][same], h["remaining"][same], rtol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_chunked_draws_equal_one_step(toy, dtype):
    _, tab = toy
    rng = np.random.default_rng(5)
    x, p, t, pdg = _starts(rng, 1000)
    us, life = rng.uniform(size=(1000, 2)), np.ones(1000)
    one = _dev(tab, dtype, us, life, x, p, t, pdg)
    chunked = _dev(tab, dtype, us, life, x, p, t, pdg, chunk=97)
    for k in ("enter", "fate", "pdg", "level", "donor"):
        np.testing.assert_array_equal(chunked[k], one[k], err_msg=k)
    for k in ("x", "p", "t", "remaining"):
        np.testing.assert_allclose(chunked[k], one[k], rtol=1e-5 if dtype == np.float32 else 1e-12, atol=1e-6,
                                   err_msg=k)
    assert 1 <= TL.default_chunk(TL.to_device(tab)) <= TL.CHUNK


@pytest.mark.parametrize("cpu", [True, False])
def test_default_chunk_follows_the_backend(monkeypatch, cpu):
    # a 1,024-candidate window: 256 queries per draw step on a CPU, 4,096 on a GPU; a narrow window: CHUNK on both
    from types import SimpleNamespace
    monkeypatch.setattr(TD, "_on_cpu", lambda: cpu)
    assert TL.draw_chunk_pairs() == (TL.CPU_CHUNK_PAIRS if cpu else TL.CHUNK_PAIRS)
    assert TL.default_chunk(SimpleNamespace(static=(1024, 12, True))) == (256 if cpu else 4096)
    assert TL.default_chunk(SimpleNamespace(static=(8, 4, False))) == TL.CHUNK


@pytest.mark.parametrize("dtype", DTYPES)
def test_draws_reproduce_the_toy_transfer(toy, dtype):
    """New queries: the toy's |p| shift, entrance-speed transit and sine ratio are what the transfers assume, so the
    entering queries get their own |p|, time and exit sine whatever donor they draw (the sine where the donor's
    entrance sine is above PERP_MIN; below it the donor's own direction); whether they enter follows them (the toy's
    edges aside)."""
    rec, tab = toy
    rng = np.random.default_rng(6)
    x, p, t, pdg = _starts(rng, 6000)
    out = _host(TL.sample(TL.to_device(tab, dtype), jax.random.PRNGKey(0), x, p, t, pdg))
    true = _toy_records(x, p, t, pdg)
    pm = np.linalg.norm(p, axis=1)
    # the toy's entry is set by its sharp edges (cos(theta) 0.7, |p| 30 MeV/c, pions at 100 MeV/c). A query whose
    # picked donor started on the same side of every edge must get its true entry exactly; a donor across an edge
    # (within the K nearest of a query near it) gives the donor's, which is the library's resolution
    pion = np.abs(pdg) == 211
    d = out["donor"]
    assert (d >= 0).all()
    cd, pd = np.asarray(tab["uz0"], float)[d], np.asarray(tab["p0"], float)[d]

    def sides(c, q):
        return np.stack([c > 0.7, q > 30.0, pion & (q < 100.0)], 1)

    same = (sides(p[:, 2] / pm, pm) == sides(cd, pd)).all(1)
    assert same.mean() > 0.8
    np.testing.assert_array_equal(out["enter"][same], true["enter"][same])
    sq = np.hypot(p[:, 0], p[:, 1]) / pm
    m = out["enter"] & (sq > 0.1)
    assert m.sum() > 1000
    tol = dict(rtol=1e-5, atol=1e-3) if dtype == np.float32 else dict(rtol=1e-12, atol=1e-9)
    po = np.linalg.norm(out["p"], axis=1)
    np.testing.assert_allclose(po[m], pm[m] + DP, **tol)
    np.testing.assert_allclose(out["t"][m], t[m] + L / (phys.C_MM_NS * _beta(pm[m], _mass(pdg[m]))), **tol)
    d = out["donor"][m]
    sd = np.hypot(rec["p0"][d, 0], rec["p0"][d, 1]) / np.linalg.norm(rec["p0"][d], axis=1)
    want = np.where(sd > TL.EL.PERP_MIN, F * sq[m], F * sd)
    np.testing.assert_allclose(np.hypot(out["p"][m, 0], out["p"][m, 1]) / po[m], want, **tol)
    np.testing.assert_allclose(out["x"][m, 2], ZE, **tol)
    assert (np.abs(out["pdg"][out["enter"]]) == 13).all()
    life = out["remaining"][out["enter"]]
    assert (life > 0).all() and abs(life.mean() / phys.TAU_MU_NS - 1) < 0.1
    # the lifetimes are the per-index draws of the call's key, and a query's does not change with the call size
    k_life = jax.random.split(jax.random.PRNGKey(0))[1]
    all_ = np.asarray(TL.lifetimes(k_life, 6000, np.dtype(dtype)))
    np.testing.assert_allclose(all_[out["enter"]], life, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(TL.lifetimes(k_life, 50, np.dtype(dtype))), all_[:50])


def test_jitter_starts_keep_species_plane_and_momentum():
    rng = np.random.default_rng(7)
    x, p, t, pdg = _starts(rng, 4000)
    ref = dict(x=x, p=p, t=t, pdg=pdg)
    same = TL.jitter_starts(ref, 1000, np.random.default_rng(8), 0.0)
    np.testing.assert_allclose(same["x"], x[same["row"]], atol=1e-12)
    np.testing.assert_allclose(same["p"], p[same["row"]], rtol=1e-12)
    j = TL.jitter_starts(ref, 40000, np.random.default_rng(8), 0.1)
    r = j["row"]
    np.testing.assert_array_equal(j["pdg"], pdg[r])
    np.testing.assert_array_equal(j["t"], t[r])
    np.testing.assert_array_equal(j["x"][:, 2], x[r, 2])
    pm = np.linalg.norm(j["p"], axis=1)
    assert (pm > 0).all()
    spread = TL.spreads(x, p, pdg)
    sp = TL.species(np, pdg[r])
    ix, ip = TL.KEYS.index("x"), TL.KEYS.index("p")
    for s in range(4):
        m = sp == s
        assert abs(np.std((j["x"][m, 0] - x[r][m, 0]) / spread[s, ix]) - 0.1) < 0.01
        assert abs(np.std((pm[m] - np.linalg.norm(p[r][m], axis=1)) / spread[s, ip]) - 0.1) < 0.01
    with pytest.raises(OutOfDomain, match="species"):
        TL.jitter_starts(dict(ref, pdg=np.where(np.arange(4000) == 9, 11, pdg)), 10, rng, 0.1)


def test_ts_identity_pins_geometry_maps_and_settings(tmp_path):
    (tmp_path / "ts.gdml").write_text("<gdml/>")
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps" / "A.header").write_text("h")
    (tmp_path / "maps" / "A.bin").write_bytes(b"1")
    cfg = tmp_path / "field.txt"
    cfg.write_text('vector<string> bfield.innerMaps = {"Mu2e/A.header"};\nvector<string> bfield.outerMaps = {};\n'
                   "double bfield.scaleFactor = 1.0;\n")
    args = (tmp_path / "ts.gdml", cfg, tmp_path, tmp_path / "maps")
    one = TL.ts_identity(*args)
    assert TL.ts_identity(*args) == one == TL.ts_identity(*args, TD.Settings())
    assert TL.ts_identity(*args, TD.Settings(vacuum_step_mm=0.0)) != one
    (tmp_path / "maps" / "A.bin").write_bytes(b"2")
    two = TL.ts_identity(*args)
    assert two != one
    (tmp_path / "ts.gdml").write_text("<gdml> </gdml>")
    assert TL.ts_identity(*args) != two


@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_record_runs_the_fast_ts_and_marks_entering_muons(dtype):
    """record() on the straight field-free tube of test_tsdevice: everything reaches the plane z = 100; muons enter,
    pions (1 GeV/c, almost never decaying in 100 mm) reach it as pions and do not. The outcomes are tsdevice's
    transport_ts with run_chain's TS key."""
    from test_tsdevice import Tube, Zero
    n = 64
    with TD.precision_scope(dtype):
        geom = Tube()
        chain = TD.Chain(TD.make_ts_chunk(Zero(), geom, TD.Settings(step_mm=7.0), chunk=64), geom, None, None,
                         dtype=dtype)
    x, p = np.tile([-100.0, 0.0, 0.0], (n, 1)), np.tile([0.0, 0.0, 1000.0], (n, 1))
    pdg = np.where(np.arange(n) % 2, 13, -211)
    rec = TL.record(chain, x, p, np.zeros(n), pdg, seed=5)
    ds = rec["fate"] == TD.DS
    assert ds.mean() > 0.95                                 # a rare decay in flight is allowed
    np.testing.assert_allclose(rec["x1"][ds, 2], 100.0, atol=1e-3)
    np.testing.assert_array_equal(rec["enter"], np.abs(rec["pdg1"]) == 13)
    assert rec["enter"][pdg == 13].all() and rec["enter"][pdg == -211].mean() < 0.1
    assert rec["species"].tolist() == TL.species(np, pdg).tolist()
    with TD.precision_scope(dtype):
        k_ts, _ = jax.random.split(jax.random.PRNGKey(5))
        ts = TD.transport_ts(chain.ts_chunk, geom, x, p, np.zeros(n), pdg, k_ts)
        np.testing.assert_array_equal(np.asarray(ts.fate), rec["fate"])
        np.testing.assert_array_equal(np.asarray(ts.pdg), rec["pdg1"])


@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_run_chain_library_gives_entering_lanes_the_ds_stage(toy, dtype):
    """On the uniform-field DS of test_transport_resident: the lanes that enter as muons run the DS stage and the
    others stay inert (fate 9, foil -1), as run_chain; the result is the DS stage of the library's draw with
    run_chain's key split, in the chain's dtypes."""
    from beamfastsim import transport
    from test_transport import _uniform_map
    from test_transport_resident import _exits_geom
    _, tab = toy
    prm = transport.Params(ds=2.0, max_steps=610, msc=False, decay=False, z_up=3990.0, r_wall=150.0)
    with TD.precision_scope(dtype):
        chain = TD.Chain(None, None, TD.make_ds_chunk(_uniform_map(1.0), _exits_geom(), prm), prm, dtype=dtype)
    dl = TL.to_device(tab, dtype)
    x, p, t, pdg = _starts(np.random.default_rng(9), 400)
    ts, ds = TL.run_chain_library(chain, dl, x, p, t, pdg, seed=3)
    fd = np.float64 if dtype == "float64" else np.float32
    assert np.asarray(ts.x).dtype == fd and np.asarray(ds.x).dtype == fd
    enter = (np.asarray(ts.fate) == TD.DS) & (np.abs(np.asarray(ts.pdg)) == 13)
    assert enter.sum() > 50 and (~enter).sum() > 50
    fate, foil = np.asarray(ds.fate), np.asarray(ds.foil)
    assert (fate[~enter] == 9).all() and (foil[~enter] == -1).all()
    assert (fate[enter] != 9).mean() > 0.95
    with TD.precision_scope(dtype):
        k_ts, k_ds = jax.random.split(jax.random.PRNGKey(3))
        lts = TL._library_ts(dl, k_ts, x, p, t, pdg, dtype)
        e2 = (lts.fate == TD.DS) & (jnp.abs(lts.pdg) == 13)
        ds2 = TD.transport_ds(chain.ds_chunk, prm, lts.x, lts.p, lts.t, TD._charge(lts.pdg),
                              jnp.where(e2, lts.remaining, TD._INF), e2, k_ds)
    np.testing.assert_array_equal(np.asarray(ds2.fate), fate)
    np.testing.assert_array_equal(np.asarray(ds2.foil), foil)
    np.testing.assert_array_equal(np.asarray(ds2.x), np.asarray(ds.x))
    with pytest.raises(ValueError, match="to_device"):
        TL.run_chain_library(chain, TL.to_device(tab, "float32" if dtype == "float64" else "float64"),
                             x, p, t, pdg)


@pytest.mark.parametrize("dtype,fdt,idt", [("float32", np.float32, np.int32), ("float64", np.float64, np.int64)])
def test_bench_hooks(monkeypatch, toy, dtype, fdt, idt):
    """bench_prepare adds the library in the chain's dtype to tsdevice's prepared inputs; bench_chain runs the library
    chain only with the approximation's argument and returns tsdevice.bench_chain's arrays."""
    _, tab = toy
    chain = TD.Chain(None, None, None, None, dtype=dtype)
    ref = {"x": np.arange(12.0).reshape(4, 3), "p": np.ones((4, 3)), "t": np.arange(4.0), "pdg": np.full(4, 13)}
    built = []
    ds_chain = TD.Chain(None, None, None, None, dtype=dtype)

    def resident(**kw):
        built.append(kw)
        return ref, (ds_chain if kw else chain)
    monkeypatch.setattr(TD, "_bench_resident", resident)
    monkeypatch.setattr(TL, "_bench_library", lambda d: ("dl", d))
    prepared = TL.bench_prepare(6)
    assert prepared[0] is chain and prepared[1] == ("dl", dtype)
    assert [a.dtype for a in prepared[2]] == [fdt, fdt, fdt, idt]
    assert len(TL.bench_prepare(6, seed=2)) == 4
    seen, chains = [], []

    def fake(chain_, dl, x, p, t, pdg, seed):
        seen.append(seed)
        chains.append(chain_)
        ds = TD.dst.State(*(jnp.zeros(4) for _ in TD.dst.State._fields))
        return TL.LibraryTS(*(jnp.zeros(4) for _ in TL.LibraryTS._fields)), ds
    monkeypatch.setattr(TL, "run_chain_library", fake)
    with pytest.raises(ValueError, match="ts_transport_library=library"):
        TL.bench_chain(prepared)
    assert len(TL.bench_chain(prepared, ts_library=TL.LIBRARY)) == 5
    TL.bench_chain(TL.bench_prepare(6, seed=2), seed=1, ts_library=TL.LIBRARY)
    assert seen == [20261107, 2] and chains == [chain, chain]
    # the DS approximations build the DS stage's chain (ds_step, ds_long_step); the default builds none; the TS step
    # settings are not keywords (the bench refuses ts_vacuum_step levels for the library entry)
    del built[:]
    TL.bench_chain(prepared, ts_library=TL.LIBRARY, ds=10.0, ds_long=20.0)
    TL.bench_chain(prepared, ts_library=TL.LIBRARY, ds=None, ds_long=0.0)
    assert built == [dict(ds=10.0, ds_long=20.0)] and chains[2:] == [ds_chain, chain]
    assert not {"vacuum_step", "vacuum_turn_cap"} & set(inspect.signature(TL.bench_chain).parameters)


def test_the_w1_level_sets_the_tsdevice_and_tslib_arguments():
    """ts_transport_library: the default (platform) sets nothing; transport and library set ts_library, a keyword of
    the tsdevice bench entry and an option of its CLI; the library entry takes level library."""
    a = BA.W1.get("ts_transport_library")
    assert a.default == "platform" and a.fidelity == "transport" and a.levels == ("platform", "transport", "library")
    assert a.sets == {"transport": {"ts_library": "transport"}, "library": {"ts_library": TL.LIBRARY}}
    for entry in (TD.bench_chain, TL.bench_chain):
        assert "ts_library" in inspect.signature(entry).parameters
    for level in ("transport", "library"):
        assert BA.W1.select("default", {"ts_transport_library": level}).apply_kwargs({}) == {"ts_library": level}
    for preset in ("default", "fast"):
        assert "ts_library" not in BA.W1.select(preset).apply_kwargs({})
    assert BA.W1.select("fidelity").apply_kwargs({}).get("ts_library") == "transport"


def test_platform_level_draws_on_a_cpu_with_the_default_ts_settings(monkeypatch):
    """platform: the library on a CPU device with the default TS settings, the transport otherwise; the explicit
    levels hold on any device; level library with other TS settings is refused."""
    assert TD.ts_library_level(None, True, "cpu") == "library"
    assert TD.ts_library_level(None, True, "gpu") == "transport"
    assert TD.ts_library_level(None, False, "cpu") == "transport"
    assert TD.ts_library_level("transport", True, "cpu") == "transport"
    assert TD.ts_library_level("library", True, "gpu") == "library"
    with pytest.raises(ValueError, match="default TS settings"):
        TD.ts_library_level("library", False, "cpu")
    with pytest.raises(ValueError):
        TD.ts_library_level("TSLIB_PATH", True, "cpu")
    for cpu, level in ((True, "library"), (False, "transport")):
        monkeypatch.setattr(TD, "_on_cpu", lambda cpu=cpu: cpu)
        assert TD.ts_library_level() == level


@pytest.mark.parametrize("cpu", (True, False))
def test_tsdevice_bench_default_level(monkeypatch, cpu):
    """tsdevice.bench_chain at the default level: on a CPU the library chain with the 10 mm DS step (a chain built
    once for it), elsewhere the transported chain on the prepared one; transport and library hold on any device;
    TS settings other than the defaults transport the TS at the default level."""
    monkeypatch.setattr(TD, "_on_cpu", lambda: cpu)
    steps = [TD.dst.DS_STEP_CPU_MM]
    monkeypatch.setattr(TD, "w1_cpu_ds_step", lambda *a: steps[0])
    monkeypatch.setenv("TSDEV_DS_GEOM", "g")
    monkeypatch.setenv("TSDEV_DS_OFFLINE_ROOT", "o")
    chain, ds_chain = TD.Chain(None, None, None, None), TD.Chain(None, None, None, None, dtype="float32")
    built, ran = [], []
    monkeypatch.setattr(TD, "_bench_resident", lambda *a: built.append(a) or (None, ds_chain))
    monkeypatch.setattr(TL, "_bench_library", lambda dtype: ("dl", dtype))
    out = (jnp.zeros(1),) * 5
    state = TD.dst.State(*(jnp.zeros(1) for _ in TD.dst.State._fields))

    def library(chain_, dl, *a):
        ran.append(("library", chain_, dl))
        return TL.LibraryTS(*(jnp.zeros(1) for _ in TL.LibraryTS._fields)), state

    def transport(chain_, *a):
        ran.append(("transport", chain_))
        return TL.LibraryTS(*(jnp.zeros(1) for _ in TL.LibraryTS._fields)), state
    monkeypatch.setattr(TL, "run_chain_library", library)
    monkeypatch.setattr(TD, "run_chain", transport)
    prepared = (chain, (jnp.zeros((1, 3)), jnp.zeros((1, 3)), jnp.zeros(1), jnp.zeros(1, jnp.int32)))
    assert len(TD.bench_chain(prepared)) == len(out)
    if cpu:
        assert ran[-1] == ("library", ds_chain, ("dl", "float32"))
        assert built[-1][2] == TD.dst.DS_STEP_CPU_MM
    else:
        assert ran[-1] == ("transport", chain) and not built
    TD.bench_chain(prepared, ts_library="transport")
    assert ran[-1][0] == "transport"
    TD.bench_chain(prepared, ts_library="library", ds=5.0)
    assert ran[-1][0] == "library" and built[-1][2] == 5.0
    TD.bench_chain(prepared, material_step=1.0)
    assert ran[-1][0] == "transport"
    with pytest.raises(ValueError, match="default TS settings"):
        TD.bench_chain(prepared, ts_library="library", material_step=1.0)
    if cpu:                     # a target with a foil gap below 10 mm keeps the 5 mm step: no chain rebuilt
        steps[0], n = TD.dst.DS_STEP_MM, len(built)
        TD.bench_chain(prepared)
        assert ran[-1] == ("library", chain, ("dl", "float64")) and len(built) == n


def test_library_path_takes_tslib_path_else_the_registered_library(monkeypatch, tmp_path, toy):
    """library_path: TSLIB_PATH when set (no pin), else the registry's shipped library from the cache, pinned by its
    content hash; load refuses another content than the pinned one."""
    from mu2efastsim.library.registry import Registry
    _, tab = toy
    monkeypatch.setenv(TL.SOURCE, str(tmp_path / "own.npz"))
    assert TL.library_path() == (tmp_path / "own.npz", None)
    monkeypatch.delenv(TL.SOURCE)
    cache = tmp_path / "cache"
    cache.mkdir()
    TL.save(cache / "lib.npz", tab)
    reg = Registry(cache=cache, path=tmp_path / "reg.json")
    reg.add("beam.tslib-ts-v1", reg.entry(cache / "lib.npz", url="https://example.invalid/lib.npz", identity="toy-ts"))
    reg.write()
    monkeypatch.setattr(TL, "REGISTRY", tmp_path / "reg.json")
    monkeypatch.setenv(TL.CACHE_ENV, str(cache))
    path, pin = TL.library_path(download=False)
    assert path == cache / "lib.npz" and pin == TL.content_hash(path)
    assert TL.library_path(download=False, identity="toy-ts")[0] == path
    (cache / "lib.npz").rename(cache / "away.npz")        # another identity is refused before any fetch
    with pytest.raises(TL.LibraryMismatch):
        TL.library_path(download=True, identity="another-ts")
    (cache / "away.npz").rename(cache / "lib.npz")
    assert TL.load(path, "toy-ts", pin)["schema"] == TL.SCHEMA
    with pytest.raises(Exception, match="content_hash"):
        TL.load(path, "toy-ts", "0" * 64)


def test_the_shipped_library_is_registered():
    """The registry names the shipped library: one entry of NAME, a release asset under its tag, with sha256 and
    content hash."""
    reg = TL.registry()
    key = reg.find(TL.SHIPPED)
    e = reg.entries[key]
    assert e["name"] == TL.NAME and int(e["version"]) >= 1
    assert e["url"].endswith(f"/lib-{TL.NAME}-v{int(e['version'])}/{e['file']}")
    assert len(e["sha256"]) == 64 and len(e["content_hash"]) == 64


class Reached(Exception):
    pass


def test_tsdevice_cli_default_level(monkeypatch, tmp_path):
    """The tsdevice CLI at the default level: on a CPU with the default TS settings it loads the library
    (tslib.library_path with the run's TS identity), takes the CPU DS step and records both effective levels; other
    TS settings, the transport level or a GPU transport the TS; a library that cannot serve the run (another
    identity, inputs out of its domain) falls back to the transport with the reason recorded at the default level and
    is refused at level library; --ts-library library on the stock-ds arm is refused; raw options are recorded."""
    from mu2efastsim import approximations as A
    n = 2
    ref = dict(id=np.arange(n), shard=np.zeros(n), pdg=np.full(n, 13), batch=np.zeros(n), x=np.zeros((n, 3)),
               p=np.ones((n, 3)), t=np.zeros(n))
    monkeypatch.setattr(TD, "_on_cpu", lambda: True)
    monkeypatch.setattr(TD, "ELOSS_DTYPE", "default")
    monkeypatch.setattr(TD, "load_references", lambda refs, limit: ref)
    monkeypatch.setattr(TD, "w1_cpu_ds_step", lambda *a: TD.dst.DS_STEP_CPU_MM)
    monkeypatch.setattr(TL, "library_path", lambda identity=None: (tmp_path / "lib.npz", "pin"))
    monkeypatch.setattr(TL, "ts_identity", lambda *a: ("ident", a[4]))
    monkeypatch.setattr(TL, "domain_refusals", lambda lib, x, p, pdg: {})
    loads, chains, records = [], [], []

    def load(path, ident, pin):
        loads.append((path, ident, pin))
        return "lib"
    monkeypatch.setattr(TL, "load", load)

    def load_chain(*a, **k):
        chains.append(k["ds_prm"].ds)
        raise Reached
    monkeypatch.setattr(TD, "load_chain", load_chain)
    from_args = A.from_args
    monkeypatch.setattr(A, "from_args", lambda *a, **k: records.append(from_args(*a, **k)) or records[-1])
    base = ["--reference", "r", "--gdml", "g", "--field-config", "f", "--offline-root", "o", "--maps", "m",
            "--ds-geom", "d", "--ds-map", "dm", "--out", str(tmp_path / "o.npz")]

    def run(extra):
        n0 = len(loads)
        with pytest.raises(Reached):
            TD.main(base + extra)
        return len(loads) > n0, chains[-1], records[-1].effective_levels(), records[-1].record()
    lib, ds, lv, _ = run([])
    assert lib and ds == 10.0 and lv["ts_transport_library"] == "library" and lv["ds_step"] == "coarse"
    lib, ds, lv, _ = run(["--material-step", "1"])
    assert not lib and ds == 5.0 and lv["ts_transport_library"] == "transport" and lv["ds_step"] == "platform"
    lib, ds, lv, _ = run(["--approx", "ts_transport_library=transport"])
    assert not lib and ds == 5.0 and lv["ts_transport_library"] == "transport"
    lib, ds, lv, _ = run(["--approx", "ts_transport_library=library", "--ds", "5"])
    assert lib and ds == 5.0 and lv["ds_step"] == "fine"
    lib, ds, lv, _ = run(["--approx", "ds_step=fine"])
    assert lib and ds == 5.0 and lv["ds_step"] == "fine"
    lib, ds, lv, _ = run(["--dtype", "float32", "--eloss-dtype", "float32"])   # a float32 chain: the default TS
    assert lib and lv["ts_transport_library"] == "library"
    monkeypatch.setattr(TD, "_on_cpu", lambda: False)
    lib, ds, lv, _ = run([])
    assert not lib and ds == 5.0 and lv["ts_transport_library"] == "transport"
    lib, ds, lv, _ = run(["--ts-library", "library"])            # raw option on a GPU: the record says library
    assert lib and ds == 5.0 and lv["ts_transport_library"] == "library"
    monkeypatch.setattr(TD, "_on_cpu", lambda: True)
    lib, ds, lv, _ = run(["--ts-library", "transport"])          # raw option on a CPU: the record says transport
    assert not lib and lv["ts_transport_library"] == "transport"
    with pytest.raises(SystemExit):              # level library takes the default TS settings only
        TD.main(base + ["--approx", "ts_transport_library=library", "--step", "2.0"])
    with pytest.raises(SystemExit):
        TD.main(base + ["--arm", "stock-ds", "--approx", "ts_transport_library=library"])

    def mismatch(*a):
        raise TL.LibraryMismatch("built for another TS")
    for name, fake in (("load", mismatch), ("domain_refusals", lambda *a: {"entrance plane z": 2})):
        monkeypatch.setattr(TL, name, fake)
        lib, ds, lv, rec = run([])               # the default level falls back to the transport, saying why
        assert lv["ts_transport_library"] == "transport" and ds == 5.0
        assert "no usable TS library" in json.dumps(rec)
        with pytest.raises(SystemExit, match="ts_transport_library=transport"):
            TD.main(base + ["--approx", "ts_transport_library=library"])
        monkeypatch.setattr(TL, name, load if name == "load" else (lambda *a: {}))


def test_nearest_occupied_cell_of_the_same_species():
    """Level 2 borrows the nearest occupied |p| bin of the query's species (the lower on a tie), never another
    species' and never the whole species' donors; a species without donors gets -1."""
    count = np.array([0, 3, 0, 0, 2,   0, 0, 0, 0, 0,   5, 0, 0, 0, 0])
    np.testing.assert_array_equal(TL.nearest_occupied(count, 5),
                                  [1, 1, 1, 4, 4, -1, -1, -1, -1, -1, 10, 10, 10, 10, 10])


@pytest.mark.parametrize("dtype", (None,) + DTYPES)
def test_level_2_draws_from_the_nearest_momentum_bin(dtype):
    """A mu- query in an empty |p| bin takes a donor of the occupied mu- bin nearest in |p| (here the 150 MeV/c
    donor, not the 25 MeV/c one), on the host and the device alike."""
    rec = _hand_records()
    n = len(rec["fate"])
    lo = {k: v[:1] for k, v in rec.items()}
    hi = {k: v[:1].copy() for k, v in rec.items()}
    hi["p0"] = rec["p0"][:1] * (150.0 / np.linalg.norm(rec["p0"][0]))
    lo["p0"] = rec["p0"][:1] * (25.0 / np.linalg.norm(rec["p0"][0]))
    both = TL.concat([lo, hi, {k: v[1:n] for k, v in rec.items()}])
    tab = TL.build(both, "hand", storage=np.float64)
    e = np.asarray(tab["p_edges"])
    nb = len(e) - 1
    mu = TL.species(np, np.array([13]))[0]
    assert (np.flatnonzero(np.asarray(tab["count"])[mu * nb + np.arange(nb)] > 0) == [0, nb - 1]).all()
    x, p, t, pdg = _hand_queries()
    q = np.array([0])
    pd = p[q] / np.linalg.norm(p[q], axis=1)[:, None] * 130.0
    assert 0 < TL._bins(e, np.array([130.0]))[0] < nb - 1          # an empty mu- bin, nearer the 150 MeV/c donor
    us, life = np.full((1, 2), 0.5), np.ones(1)
    out = TL.sample_numpy_uniforms(tab, us, life, x[q], pd, t[q], pdg[q]) if dtype is None else \
        _dev(tab, dtype, us, life, x[q], pd, t[q], pdg[q])
    assert out["level"][0] == 2 and out["donor"][0] == 1
    assert not out["coarse"][0]          # an empty coarse cell: the level-2 draw, not a coarse-cell draw


@pytest.mark.parametrize("dtype", DTYPES)
def test_pick_uniforms_are_per_query(dtype):
    """The donor-pick uniforms come from each query's own key: a query's do not change with the call size."""
    k = jax.random.PRNGKey(3)
    all_ = np.asarray(TL.pick_uniforms(k, 600, np.dtype(dtype)))
    np.testing.assert_array_equal(np.asarray(TL.pick_uniforms(k, 50, np.dtype(dtype))), all_[:50])
    assert all_.shape == (600, 2) and (all_ >= 0).all() and (all_ < 1).all()


def test_build_refuses_records_of_the_same_draws(tmp_path):
    """Two records files of the same seed, references, n and frac hold the same draws: build refuses them."""
    meta = dict(identity="hand", dtype="float64", seed=5, references=["r.npz"], n=3, frac=0.1, settings={})
    paths = []
    for i in range(2):
        paths.append(str(tmp_path / f"r{i}.npz"))
        TL.save_records(paths[-1], _hand_records(), meta)
    with pytest.raises(SystemExit, match="same draws"):
        TL.main(["build", "--records", *paths, "--out", str(tmp_path / "lib")])


def test_fine_edges_are_equal_population_bins_per_species():
    """fine_edges: per species, each fine key splits into NF bins of about equal population; a species without rows
    gets one bin (infinite edges); fine_bin's mixed-radix index covers [0, NF**4)."""
    rng = np.random.default_rng(11)
    x, p, t, pdg = _starts(rng, 20000)
    pdg = np.where(pdg == 211, 13, pdg)                       # no pi+ rows
    k, _, _ = TL.keys(np, x, p)
    sp = TL.species(np, pdg)
    inner = TL.fine_edges(k, sp, 4)
    assert inner.shape == (4, 4, 3)
    assert np.isinf(inner[TL.PDGS.index(211)]).all()
    idx = TL.fine_bin(np, inner, sp, k)
    assert idx.min() >= 0 and idx.max() < 4 ** 4
    for s in {TL.PDGS.index(c) for c in (-211, 13, -13)}:
        rows = sp == s
        for j in range(4):
            digit = (idx[rows] // 4 ** (3 - j)) % 4
            frac = np.bincount(digit, minlength=4) / rows.sum()
            np.testing.assert_allclose(frac, 0.25, atol=0.01)
    pip = np.full(len(sp), TL.PDGS.index(211))
    assert (TL.fine_bin(np, inner, pip, k) == 0).all()


@pytest.mark.parametrize("dtype", (None,) + DTYPES)
def test_queries_draw_in_their_fine_cell_when_it_is_served(toy, dtype):
    """With coarse fine cells (NF 2: most hold at least FINE_MIN donors) a query draws in its own fine cell: its
    donor has the query's fine bin, and only queries whose fine cell holds under FINE_MIN donors fall back to the
    coarse cell. Host and device agree on the fallback."""
    rec, _ = toy
    tab = TL.build(rec, "toy-ts", storage=np.float64, nf=2)
    occ = TL.fine_occupancy(tab)
    assert occ["fine_cells"] == 4 * (len(tab["p_edges"]) - 1) * 2 ** 4 and occ["fine_served"] > 0
    rng = np.random.default_rng(12)
    x, p, t, pdg = _starts(rng, 2000)
    us, life = rng.uniform(size=(2000, 2)), np.ones(2000)
    out = TL.sample_numpy_uniforms(tab, us, life, x, p, t, pdg) if dtype is None else \
        _dev(tab, dtype, us, life, x, p, t, pdg)
    host = TL.sample_numpy_uniforms(tab, us, life, x, p, t, pdg)
    agree = out["coarse"] == host["coarse"]
    assert agree.all() if dtype != np.float32 else agree.mean() > 0.99
    fine = ~out["coarse"]
    assert fine.mean() > 0.5
    sp = TL.species(np, pdg)
    kq, _, _ = TL.keys(np, x, p)
    inner = np.asarray(tab["fine_inner"])
    d = out["donor"][fine]
    kd, _, _ = TL.keys(np, rec["x0"][d], rec["p0"][d])
    same_bin = TL.fine_bin(np, inner, sp[fine], kq[fine]) == TL.fine_bin(np, inner, rec["species"][d].astype(int), kd)
    assert same_bin.mean() == 1.0 if dtype != np.float32 else same_bin.mean() > 0.99


def test_one_fine_cell_draws_as_the_coarse_cell(toy, monkeypatch):
    """NF 1 makes each fine cell its whole coarse cell: the draws in the fine cells equal those with every query sent
    to its coarse cell (FINE_MIN above any cell), so the doubled table keeps both cells' donors and order."""
    rec, _ = toy
    tab = TL.build(rec, "toy-ts", storage=np.float64, nf=1)
    rng = np.random.default_rng(13)
    x, p, t, pdg = _starts(rng, 1500)
    us, life = rng.uniform(size=(1500, 2)), np.ones(1500)
    a = TL.sample_numpy_uniforms(tab, us, life, x, p, t, pdg)
    monkeypatch.setattr(TL, "FINE_MIN", 10 ** 9)
    b = TL.sample_numpy_uniforms(tab, us, life, x, p, t, pdg)
    assert (~a["coarse"]).mean() > 0.9 and b["coarse"].all()
    for k in ("donor", "level", "fate"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


@pytest.mark.parametrize("dtype", (None,) + DTYPES)
def test_capped_window_is_centred_on_the_query(toy, dtype):
    """A window cap below the full window bounds the candidates (the compile constant) and centres them on the
    query's cos(theta): a query equal to a donor's start still takes that donor at level 0, and device and host pick
    the same donors."""
    rec, _ = toy
    tab = TL.build(rec, "toy-ts", storage=np.float64, window_cap=16)
    assert int(tab["window"]) == 16 < int(tab["window_full"])
    dl = TL.to_device(tab, np.float64 if dtype is None else dtype)
    assert dl.static[0] == 16 and dl.static[2]
    assert TL.to_device(tab, window_cap=10 ** 9).static[0] == int(tab["window_full"])
    assert not TL.to_device(tab, window_cap=10 ** 9).static[2]
    rows = np.random.default_rng(14).choice(len(rec["fate"]), 300, replace=False)
    q = [rec[k][rows] for k in ("x0", "p0", "t0", "pdg0")]
    us, life = np.zeros((300, 2)), np.ones(300)
    out = TL.sample_numpy_uniforms(tab, us, life, *q) if dtype is None else _dev(tab, dtype, us, life, *q)
    same = out["donor"] == rows
    assert same.mean() == 1.0 if dtype != np.float32 else same.mean() > 0.99
    assert (out["level"][same] == 0).all()
    rng = np.random.default_rng(15)
    x, p, t, pdg = _starts(rng, 1500)
    us = rng.uniform(size=(1500, 2))
    h = TL.sample_numpy_uniforms(tab, us, np.ones(1500), x, p, t, pdg)
    d = h if dtype is None else _dev(tab, dtype, us, np.ones(1500), x, p, t, pdg)
    assert (d["donor"] == h["donor"]).mean() == 1.0 if dtype != np.float32 else (d["donor"] == h["donor"]).mean() > 0.99


def test_build_cli_takes_the_fine_bins_and_the_cap(tmp_path, capsys):
    """tslib build --nf --window-cap reach the library: its fine edges, its window (at most the cap) and the printed
    occupancy summary."""
    rng = np.random.default_rng(16)
    rec = _toy_records(*_starts(rng, 4000))
    meta = dict(identity="toy-ts", dtype="float64", seed=5, references=["r.npz"], n=4000, frac=0.1, settings={})
    path = str(tmp_path / "rec.npz")
    TL.save_records(path, rec, meta)
    TL.main(["build", "--records", path, "--nf", "3", "--window-cap", "8", "--out", str(tmp_path / "lib.npz")])
    printed = json.loads(capsys.readouterr().out)
    assert printed["nf"] == 3 and printed["window"] <= 8 and printed["fine_cells"] > 0
    lib = TL.load(tmp_path / "lib.npz", "toy-ts")
    assert np.asarray(lib["fine_inner"]).shape == (4, 4, 2) and int(lib["window"]) <= 8


def test_build_cli_records_one_sample_per_records_file(tmp_path, capsys):
    """The manifest's source lists one sample per records file (its references joined), so the sample events add up to
    the donors, however many references a file drew from."""
    from mu2efastsim.library import store as LS
    rng = np.random.default_rng(17)
    paths = []
    for seed in (5, 6):
        rec = _toy_records(*_starts(rng, 2000))
        meta = dict(identity="toy-ts", dtype="float64", seed=seed, references=["a.npz", "b.npz"], n=2000, frac=0.1,
                    settings={})
        paths.append(str(tmp_path / f"rec{seed}.npz"))
        TL.save_records(paths[-1], rec, meta)
    TL.main(["build", "--records", *paths, "--out", str(tmp_path / "lib.npz")])
    capsys.readouterr()
    m = LS.load(tmp_path / "lib.npz").manifest
    samples = m["source"]["samples"]
    assert [x["dataset"] for x in samples] == ["a.npz + b.npz"] * 2
    assert sum(x["events"] for x in samples) == m["arrays"]["dp"]["shape"][0] == 4000
    assert m["arrays"]["keys"]["shape"][0] == 2 * 4000 and "once in its coarse cell" in m["dtype"]["notes"]


def test_p_edges_span_the_training_bulk_not_its_outliers():
    """A few near-zero training momenta (as jittered starts can give) do not stretch the |p| bins: with the default
    P_TAIL the NP bins span the bulk (20-200 MeV/c) and every bin holds donors, the outliers in the first bin; with
    p_tail 0 the bins span the whole range, as before, and most fall below the bulk with no donor. (2 outliers in
    50000 rows: the default tail quantile sits at row ~5, well inside the bulk.)"""
    rng = np.random.default_rng(21)
    rec = _toy_records(*_starts(rng, 50000, sp=1))                   # mu- only
    rec["p0"][:2] *= 1e-4 / np.linalg.norm(rec["p0"][:2], axis=1)[:, None]
    e = np.asarray(TL._log_edges(np.linalg.norm(rec["p0"], axis=1), TL.NP))
    assert len(e) == TL.NP + 1 and 19.0 < e[1] and e[-2] < 201.0
    mu = TL.PDGS.index(13)
    for p_tail, full in ((TL.P_TAIL, True), (0.0, False)):
        tab = TL.build(rec, "toy-ts", storage=np.float64, p_tail=p_tail)
        e = np.asarray(tab["p_edges"])
        count = np.asarray(tab["count"])[mu * TL.NP + np.arange(TL.NP)]
        assert float(tab["p_tail"]) == p_tail
        assert (count > 0).all() == full
        assert TL._bins(e, np.array([1e-4]))[0] == 0 and count[0] >= 2
        if not full:
            assert e[1] < 1e-3 and (count == 0).sum() >= TL.NP // 2
    with pytest.raises(ValueError, match="p_tail"):
        TL.build(rec, "toy-ts", p_tail=0.5)


WEIGHT_U = np.array([0.3, 0.0, np.sqrt(1 - 0.09)])       # the query's and the near donors' direction


def _weight_records():
    """mu- donors at the query's direction (WEIGHT_U): 0-7 at its |p| (49 MeV/c) but 10 mm off in x, 8-15 at its x
    but at 52 MeV/c; and two far donors (|p| 10 and 500 MeV/c, x -/+300 mm, azimuth -/+0.5 rad at the same cos) that
    set the spreads (u_x and u_y too, so no key has a rounding-noise spread) and the |p| range."""
    n = 18
    phi = np.r_[np.zeros(16), -0.5, 0.5]
    u = np.stack([0.3 * np.cos(phi), 0.3 * np.sin(phi), np.full(n, WEIGHT_U[2])], 1)
    u[:16] = WEIGHT_U
    pm = np.r_[np.full(8, 49.0), np.full(8, 52.0), 10.0, 500.0]
    dx = np.r_[np.full(8, 10.0), np.zeros(8), -300.0, 300.0]
    x0 = np.stack([X0 + dx, np.zeros(n), np.full(n, Z0)], 1)
    pdg = np.full(n, 13)
    return dict(species=TL.species(np, pdg).astype(np.int8), x0=x0, p0=pm[:, None] * u, t0=np.zeros(n), pdg0=pdg,
                fate=np.full(n, TD.WALL, np.int8), x1=np.zeros((n, 3)), p1=np.zeros((n, 3)), t1=np.zeros(n),
                pdg1=pdg, enter=np.zeros(n, bool))


@pytest.mark.parametrize("dtype", (None,) + DTYPES)
def test_p_weight_tightens_the_momentum_match(dtype):
    """With p_weight 1 the K nearest donors of a mu- query are the 8 at its x but 3 MeV/c off; with p_weight 10 the 8
    at its |p| but 10 mm off (the full scaled distances checked first), on the host and the device alike; the |p|
    scale is the weight-1 one over the weight."""
    rec = _weight_records()
    x = np.array([[X0, 0.0, Z0]])
    p = 49.0 * WEIGHT_U[None, :]
    t, pdg = np.zeros(1), np.array([13])
    ip, mu = TL.KEYS.index("p"), TL.PDGS.index(13)
    tabs = {w: TL.build(rec, "hand", storage=np.float64, nf=1, p_tail=0.0, p_weight=w) for w in (1.0, 10.0)}
    sc1, sc10 = (np.asarray(tabs[w]["scales"])[mu] for w in (1.0, 10.0))
    np.testing.assert_allclose(sc10[ip], sc1[ip] / 10.0, rtol=1e-12)
    np.testing.assert_array_equal(np.delete(sc10, ip), np.delete(sc1, ip))
    for w, want in ((1.0, range(8, 16)), (10.0, range(0, 8))):
        tab = tabs[w]
        sc = (TL.COS_SCALE / np.asarray(tab["scales"])[mu])[None, :]
        d = np.linalg.norm(TL.keys(np, rec["x0"], rec["p0"])[0] * sc - TL.keys(np, x, p)[0] * sc, axis=1)
        other = np.setdiff1d(np.arange(len(d)), list(want))
        assert d[list(want)].max() < 0.5 * d[other].min(), (w, d)
        for u in (0.0, 0.5, 0.99):
            us, life = np.array([[u, 0.5]]), np.ones(1)
            out = TL.sample_numpy_uniforms(tab, us, life, x, p, t, pdg) if dtype is None else \
                _dev(tab, dtype, us, life, x, p, t, pdg)
            assert int(out["donor"][0]) in want, (w, u, int(out["donor"][0]))


def test_build_cli_takes_the_p_weight_and_tail(tmp_path, capsys):
    """tslib build --p-weight --p-tail reach the library (stored, printed, in the |p| scale and edges, and in the
    manifest's config hash); a weight at or below 0 or a tail outside [0, 0.5) is refused. A library without the two
    stored (built before them) hashes as weight 1 and tail 0."""
    rng = np.random.default_rng(17)
    rec = _toy_records(*_starts(rng, 4000))
    meta = dict(identity="toy-ts", dtype="float64", seed=5, references=["r.npz"], n=4000, frac=0.1, settings={})
    path = str(tmp_path / "rec.npz")
    TL.save_records(path, rec, meta)
    TL.main(["build", "--records", path, "--p-weight", "4", "--p-tail", "0.01", "--out", str(tmp_path / "w4.npz")])
    printed = json.loads(capsys.readouterr().out)
    assert printed["p_weight"] == 4.0 and printed["p_tail"] == 0.01
    lib = TL.load(tmp_path / "w4.npz", "toy-ts")
    ref = TL.build(rec, "toy-ts")
    assert float(lib["p_weight"]) == 4.0 and float(lib["p_tail"]) == 0.01
    ip = TL.KEYS.index("p")
    np.testing.assert_allclose(np.asarray(lib["scales"])[:, ip], np.asarray(ref["scales"])[:, ip] / 4.0, rtol=1e-12)
    assert np.asarray(lib["p_edges"])[1] > np.asarray(ref["p_edges"])[1]
    assert TL._p_config(lib) == dict(p_weight=4.0, p_tail=0.01)
    w1, w4 = (TL.build(rec, "toy-ts", p_weight=w, p_tail=0.01) for w in (1.0, 4.0))   # same edges and window
    assert int(w1["window"]) == int(w4["window"])
    assert TL.manifest(w1)["config_hash"] != TL.manifest(w4)["config_hash"]
    old = TL.build(rec, "toy-ts", p_weight=1.0, p_tail=0.0)
    legacy = {k: v for k, v in old.items() if k not in ("p_weight", "p_tail")}
    assert TL.manifest(legacy)["config_hash"] == TL.manifest(old)["config_hash"]
    for bad in (["--p-weight", "0"], ["--p-weight", "inf"], ["--p-tail", "0.5"], ["--p-tail", "-0.1"]):
        with pytest.raises(SystemExit):
            TL.main(["build", "--records", path, *bad, "--out", str(tmp_path / "bad.npz")])
        assert "--p-weight must be finite and > 0" in capsys.readouterr().err
    assert not (tmp_path / "bad.npz").exists()


def test_sparse_fine_cells_fall_back_to_the_coarse_cell(toy):
    """With NF 4 the toy's fine cells hold a few donors each: queries in a cell under FINE_MIN draw in their coarse
    cell (``coarse``), the others in their fine cell; the occupancy summary counts both."""
    rec, tab = toy
    occ = TL.fine_occupancy(tab)
    assert occ["fine_served"] < occ["fine_occupied"] <= occ["fine_cells"] and occ["coarse_max"] >= occ["fine_max"]
    rng = np.random.default_rng(17)
    x, p, t, pdg = _starts(rng, 2000)
    out = TL.sample_numpy_uniforms(tab, rng.uniform(size=(2000, 2)), np.ones(2000), x, p, t, pdg)
    nc = 4 * (len(tab["p_edges"]) - 1)
    sp = TL.species(np, pdg)
    k, _, pm = TL.keys(np, x, p)
    coarse = sp * (len(tab["p_edges"]) - 1) + TL._bins(np.asarray(tab["p_edges"]), pm)
    fine = nc + coarse * 4 ** 4 + TL.fine_bin(np, np.asarray(tab["fine_inner"]), sp, k)
    count = np.asarray(tab["count"])
    np.testing.assert_array_equal(out["coarse"], (count[fine] < TL.FINE_MIN) & (count[coarse] > 0))
    assert out["coarse"].mean() > 0.5


def test_build_and_device_refuse_no_fine_bins_and_a_cap_below_k(toy):
    """nf < 1 would put every species in one cell and a cap below K would weaken the K-nearest pick: refused."""
    rec, tab = toy
    for kw in (dict(nf=0), dict(nf=-2), dict(window_cap=TL.K - 1)):
        with pytest.raises(ValueError):
            TL.build(rec, "toy-ts", storage=np.float64, **kw)
    with pytest.raises(ValueError):
        TL.to_device(tab, window_cap=TL.K - 1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_capped_placement_keeps_the_cos_block_when_it_fits(dtype):
    """A capped window is placed on the rows within MAX_DISTANCE of the query (all of them candidates) when they fit
    the cap, even when they lie mostly on one side of the query; it is centred on the query only when they do not
    fit. Host and device agree."""
    import jax.numpy as jnp
    md, q0 = TL.MAX_DISTANCE, 0.5
    skey = np.sort(np.concatenate([np.linspace(q0 - 5 * md, q0 - 1.5 * md, 2000),     # far below
                                   np.linspace(q0 - 0.9 * md, q0 - 0.1 * md, 10),     # within, below
                                   np.linspace(q0 + 0.1 * md, q0 + 0.9 * md, 200),    # within, above
                                   np.linspace(q0 + 1.5 * md, q0 + 5 * md, 2000)])).astype(dtype)
    start, count, q = np.array([0]), np.array([len(skey)]), np.array([q0], dtype)
    iters = int(len(skey)).bit_length() + 1
    for window, capped, want in ((256, True, md), (128, True, 0.0), (128, False, md)):
        h = TL._placement(np, skey, start, count, q, window, capped)
        d = TL._placement(jnp, jnp.asarray(skey), jnp.asarray(start), jnp.asarray(count), jnp.asarray(q), window,
                          capped, iters)
        np.testing.assert_allclose(h, [want], rtol=1e-6)
        np.testing.assert_allclose(np.asarray(d), [want], rtol=1e-6)
