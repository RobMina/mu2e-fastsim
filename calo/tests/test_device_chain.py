"""Device chain against the host reference: library draw, placement, and the deterministic response-to-clusters path."""
import dataclasses

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from calofastsim import device_chain as dc  # noqa: E402
from calofastsim.chain import run_chain  # noqa: E402
from calofastsim.cluster import Geometry, make_clusters  # noqa: E402,F401
from calofastsim.pulse import PulseCache  # noqa: E402
from calofastsim.readout import PropagationTable, ReadoutConfig  # noqa: E402
from calofastsim.showers.crystal_placement import place_crystals  # noqa: E402
from calofastsim.showers.library import build, sample  # noqa: E402
from calofastsim.showers.response import place  # noqa: E402

PITCH, SIZE, DEPTH, INNER, OUTER, DZ = 34.3, 34.0, 200.0, 374.0, 660.0, 700.0


def _grid():
    n = int(np.ceil(OUTER / PITCH)) + 1
    c = (np.arange(-n, n + 1)) * PITCH
    x, y = [v.ravel() for v in np.meshgrid(c, c, indexing="ij")]
    r = np.hypot(x, y)
    keep = (r - SIZE / np.sqrt(2) >= INNER) & (r + SIZE / np.sqrt(2) <= OUTER)
    x, y = x[keep], y[keep]
    m = len(x)
    pos = np.zeros((2 * m, 3))
    pos[:m, :2] = pos[m:, :2] = np.column_stack((x, y))
    pos[m:, 2] = DZ
    disk = np.repeat([0, 1], m)
    return pos, disk


def _geometry_keys(pos, disk):
    g = dict(geometry_crystal_crystal=np.arange(len(disk)), geometry_crystal_disk=disk,
             geometry_disk_disk=np.array([0, 1]), geometry_vd_id=np.array([73, 75]),
             geometry_vd_position_z=np.array([-1.0, DZ - 1.0]),
             geometry_disk_size_x=np.full(2, INNER), geometry_disk_size_y=np.full(2, OUTER))
    for k, axis in enumerate("xyz"):
        g["geometry_crystal_position_" + axis] = pos[:, k]
        g["geometry_crystal_size_" + axis] = np.full(len(disk), DEPTH if axis == "z" else SIZE)
        g["geometry_disk_origin_" + axis] = np.array([0.0, DZ]) if axis == "z" else np.zeros(2)
        for coord in "xyz":
            g["geometry_disk_axis_" + axis + "_" + coord] = np.full(2, float(axis == coord))
    return g


def _containing(pos, disk, p, d):
    inside = ((np.abs(p[:, None, :2] - pos[None, :, :2]) <= SIZE / 2).all(axis=2) &
              (p[:, None, 2] - pos[None, :, 2] >= 0) & (p[:, None, 2] - pos[None, :, 2] <= DEPTH) &
              (disk[None, :] == d[:, None]))
    return np.where(inside.any(axis=1), inside.argmax(axis=1), -1)


def _entries(rng, n):
    d = rng.integers(0, 2, n)
    r = rng.uniform(INNER + 10, OUTER - 10, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    cos = rng.uniform(0.3, 1.0, n)
    sin = np.sqrt(1 - cos ** 2)
    a = rng.uniform(-np.pi, np.pi, n)
    return dict(energy=rng.uniform(30.0, 108.0, n), cosine=cos, radius=r, disk=d, time=rng.uniform(500, 1500, n),
                event_row=np.arange(n), position=np.column_stack((r * np.cos(phi), r * np.sin(phi), DZ * d)),
                direction=np.column_stack((sin * np.cos(a), sin * np.sin(a), cos)))


@pytest.fixture(scope="module")
def library():
    rng = np.random.default_rng(20261107)
    pos, disk = _grid()
    e = _entries(rng, 600)
    rows, p, sd = [], [], []
    for i in range(600):
        k = int(rng.integers(0, 14))
        off = np.column_stack((rng.normal(0, 30, k), rng.normal(0, 30, k), rng.uniform(1, 190, k)))
        other = rng.random(k) < 0.15
        q = e["position"][i] + off
        q[other, 2] += DZ * (1 - 2 * e["disk"][i])
        dd = np.where(other, 1 - e["disk"][i], e["disk"][i])
        c = _containing(pos, disk, q, dd)
        ok = c >= 0
        rows += [i] * int(ok.sum())
        p.append(q[ok])
        sd.append(dd[ok])
    p, sd = np.concatenate(p), np.concatenate(sd)
    n = len(rows)
    s = dict(entry=np.array(rows), energy_g4=rng.uniform(0.1, 20, n), energy_birks=rng.uniform(0.1, 20, n),
             time=e["time"][rows] + rng.uniform(0, 3, n), crystal=_containing(pos, disk, p, sd), disk=sd, position=p)
    lib = build(e, s, development=np.ones(600, bool))
    lib.update(_geometry_keys(pos, disk))
    return lib


def _uniforms(entries, lib, seed):
    """The uniforms library.sample consumes, in query order (one array per disk that has donors)."""
    rng = np.random.default_rng(seed)
    u = np.zeros(len(entries["energy"]))
    for disk in np.unique(entries["disk"]):
        where = np.flatnonzero(entries["disk"] == disk)
        if np.any(lib["entry_disk"] == disk):
            u[where] = rng.random(len(where))
    return u


def _queries(n=300, seed=5):
    q = _entries(np.random.default_rng(seed), n)
    q["energy"][:3] = [120.0, 5.0, 60.0]   # out-of-range and sparse cells use the fallback
    return q


@pytest.mark.pr_params("crystal-0", "geometric-3")
@pytest.mark.parametrize("neighbors", [0, 3])
@pytest.mark.parametrize("placement", ["crystal", "geometric"])
def test_draw_and_placement_match_host(library, neighbors, placement):
    query = _queries()
    host = sample(library, query, np.random.default_rng(11), orientation="disk", radius_neighbors=neighbors)
    placed = place_crystals(library, query, host) if placement == "crystal" else place(library, host)
    lib = dc.pack_library(library, radius_neighbors=neighbors, placement=placement)
    q, _ = dc.entries_batch(query, _timing(1), np.arange(len(query["energy"])), 320)
    u = np.zeros(320)
    u[:300] = _uniforms(query, library, 11)

    @jax.jit
    def stages(q, u):
        donor, fallback, slot = dc.sample_donors(lib, q, u)
        st, over = dc.gather_steps(lib, q, donor, slot, 4096)
        crystal, depth, mapped = dc.place_steps(lib, q, st)
        return donor, fallback, st, crystal, depth, mapped, over

    donor, fallback, st, crystal, depth, mapped, over = jax.tree_util.tree_map(
        np.asarray, stages({k: jnp.asarray(v) for k, v in q.items()}, jnp.asarray(u)))
    np.testing.assert_array_equal(donor[:300], host["donor"])
    np.testing.assert_array_equal(fallback[:300], host["fallback"])
    n = len(host["entry"])
    assert int(over) == 0 and st["valid"].sum() == n
    np.testing.assert_allclose(st["position"][:n], host["position"], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(st["time"][:n], host["time"])
    np.testing.assert_array_equal(mapped[:n], placed["mapped"])
    np.testing.assert_array_equal(library["geometry_crystal_crystal"][crystal[:n][mapped[:n]]],
                                  placed["crystal"][placed["mapped"]])
    np.testing.assert_allclose(depth[:n][mapped[:n]], placed["local_position"][placed["mapped"], 2], atol=1e-9)
    assert 0 < mapped.sum() < n


def _pulse():
    x = (np.arange(6200) + 0.5) * 0.05
    return PulseCache.from_histogram((x / 20.0) ** 2 * np.exp(-x / 10.0), 0.0, 310.0, 5.0)


def _geom(pos, disk):
    near = ((np.abs(pos[:, None, 0] - pos[None, :, 0]) < 1.5 * PITCH) &
            (np.abs(pos[:, None, 1] - pos[None, :, 1]) < 1.5 * PITCH) & (disk[:, None] == disk[None, :]))
    return Geometry(pos, disk, near & ~np.eye(len(disk), dtype=bool), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, DZ]]))


def _sim(n):
    return {"lru": np.zeros(n, np.float32), "pe_per_mev": np.full((n, 2), 30.0, np.float32),
            "adc_per_mev": np.full((n, 2), 16.0, np.float32)}


def _timing(n, marker=200.0):
    return {"pbtime": np.full(n, -200.0, np.float32), "mbtime": np.full(n, 1695.0, np.float32),
            "event_length": np.full(n, 1700.0), "onspill": np.ones(n, bool),
            "marker": np.full(n, marker, np.float32), "crystal_length": np.full(n, 200.0, np.float32)}


@pytest.mark.parametrize("marker", [200.0, 202.5])
def test_response_to_clusters_matches_host_chain(marker):
    """Photon statistics, travel time and the bunch-time smear off, constant noise (the stock fit objective divides by
    the baseline): digis exact, clusters to roundoff. A marker of 202.5 ns puts the digi t0 offset on a half tick
    (std::lround, Offline v13_52_00)."""
    pos, disk = _grid()
    geom = _geom(pos, disk)
    rng = np.random.default_rng(3)
    n_ev, per = 6, 12
    ev = np.repeat(np.arange(n_ev), per)
    seedc = rng.integers(0, len(disk), n_ev)
    near = np.argsort(np.linalg.norm(pos[None, :, :] - pos[seedc][:, None, :], axis=2), axis=1)[:, :5]
    crystal = near[ev, rng.integers(0, 5, ev.size)]
    steps = {"event": ev, "crystal": crystal, "energy_g4": rng.uniform(0.5, 25, ev.size).astype(np.float32),
             "energy_birks": rng.uniform(0.5, 25, ev.size).astype(np.float32),
             "time": rng.uniform(600, 1400, n_ev)[ev] + rng.uniform(0, 1.5, ev.size),
             "z_local": rng.uniform(5, 195, ev.size).astype(np.float32),
             "lru": np.zeros(ev.size, np.float32), "yields": np.full((ev.size, 2), 30.0, np.float32)}
    timing = _timing(n_ev, marker)
    pulse = _pulse()
    ro = ReadoutConfig(pe_stat=False, travel=False)
    noise = np.full(10000, 12.0)
    host = run_chain(steps, timing, lambda s: np.full(np.shape(s), np.float32(16) / np.float32(30)), pulse, noise,
                     geom, np.random.default_rng(1), ro_cfg=ro, pbt_reco_sigma=0.0)
    table = PropagationTable(np.ones((1, 1), np.float32), np.zeros(1, np.float32), np.float32(1.0))
    resp = dc.pack_response(_sim(len(disk)), pulse, noise, table, geom, ro_cfg=ro, pbt_reco_sigma=0.0)
    caps = dc.Caps(events=8, steps=ev.size, rows=128, digis=128, digi_length=64, hits=128, event_hits=32, rounds=6)

    @jax.jit
    def downstream(t, key):
        q = {"event": jnp.asarray(ev)}
        st = dict(row=jnp.arange(ev.size), time=jnp.asarray(steps["time"]), valid=jnp.ones(ev.size, bool),
                  energy_g4=jnp.asarray(steps["energy_g4"]), energy_birks=jnp.asarray(steps["energy_birks"]))
        c = jnp.asarray(crystal)
        e, s, pt, w, ok, _ = dc.photoelectrons(resp, q, t, st, c, jnp.asarray(steps["z_local"]),
                                               jnp.ones(ev.size, bool), key, 0)
        dg, over = dc.digitise(resp, t, e, s, pt, w, ok, key, caps)
        hits, _, _ = dc.fit_and_hits(resp, t, dg, t["pbtime"], caps)
        cl, over_cl = dc.clusters(resp, hits, caps.events, caps)
        return dg, cl, over, over_cl

    t = {k: jnp.asarray(v) for k, v in dc.entries_batch({k: np.zeros((0, 3) if k in ("position", "direction") else 0)
                                                         for k in ("energy", "cosine", "radius", "disk", "time",
                                                                   "position", "direction")},
                                                        timing, np.zeros(0, int), caps.events)[1].items()}
    dg, cl, over, over_cl = jax.tree_util.tree_map(np.asarray, downstream(t, jax.random.PRNGKey(0)))
    assert not any(int(v) for v in over.values()) and not any(int(v) for v in over_cl.values())
    ok = dg["ok"]
    d = host["digis"]
    np.testing.assert_array_equal(dg["t0"][ok], d["t0"])
    np.testing.assert_array_equal(dg["length"][ok], np.diff(d["offsets"]))
    flat = np.concatenate([dg["samples"][i, :n] for i, n in zip(np.flatnonzero(ok), dg["length"][ok])])
    np.testing.assert_array_equal(flat, d["samples"])
    got, ref = dc.flat_clusters(cl), host["clusters"]
    assert len(ref["event"]) >= n_ev
    for k in ("event", "size", "disk", "split"):
        np.testing.assert_array_equal(got[k], ref[k])
    for k in ("energy", "x", "y", "z"):
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(got["time"], ref["time"], atol=1e-3)


def test_full_chain_runs_and_conserves_scale(library):
    """Everything on (draws, PE statistics, travel, noise, smear): clusters carry the sampled visible energy."""
    pos, disk = _grid()
    geom = _geom(pos, disk)
    pulse = _pulse()
    table = PropagationTable(np.array([[0.5, 1.0]], np.float32), np.array([0.5, 1.5], np.float32), np.float32(400.0))
    noise = np.random.default_rng(2).normal(12.0, 1.0, 20000)
    resp = dc.pack_response(_sim(len(disk)), pulse, noise, table, geom)
    lib = dc.pack_library(library, radius_neighbors=0, placement="crystal")
    query = _queries(60, seed=9)
    caps = dc.Caps(events=64, steps=2048, photoelectrons=1 << 19, rows=1024, digis=1024, digi_length=96,
                   hits=1024, event_hits=48, rounds=6)
    q, t = dc.entries_batch(query, _timing(60), np.arange(60), caps.events)
    chain = dc.make_chain(lib, resp, caps, digi_response="waveform")
    out = dc.run(chain, q, t, jax.random.PRNGKey(7))
    cl = dc.flat_clusters(out["clusters"])
    assert out["stats"]["draws"] == 60 and out["stats"]["mapped"] > 0
    assert len(cl["event"]) > 0 and set(cl["event"]) <= set(range(60))
    host = sample(library, query, np.random.default_rng(0), orientation="disk")
    visible = np.bincount(host["entry"], weights=host["energy_birks"], minlength=60)
    # leading cluster energy against the donor's visible energy: same scale, not paired (independent draws)
    lead = np.zeros(64)
    np.maximum.at(lead, cl["event"], cl["energy"])
    assert 0.5 < lead[:60].sum() / visible.sum() < 1.5
    again = dc.run(chain, q, t, jax.random.PRNGKey(7))
    np.testing.assert_array_equal(again["clusters"]["energy"], out["clusters"]["energy"])


@pytest.mark.slow
def test_cluster_truth_opt_in(library):
    """truth=True adds per-cluster etrue (visible energy of the steps in the cluster's crystals) and ttrue (earliest
    step time) and leaves every other output bit-identical."""
    pos, disk = _grid()
    geom = _geom(pos, disk)
    table = PropagationTable(np.array([[0.5, 1.0]], np.float32), np.array([0.5, 1.5], np.float32), np.float32(400.0))
    noise = np.random.default_rng(2).normal(12.0, 1.0, 20000)
    resp = dc.pack_response(_sim(len(disk)), _pulse(), noise, table, geom)
    lib = dc.pack_library(library, radius_neighbors=0, placement="crystal")
    query = _queries(40, seed=5)
    caps = dc.Caps(events=48, steps=2048, photoelectrons=1 << 19, rows=1024, digis=1024, digi_length=96,
                   hits=1024, event_hits=48, rounds=6)
    q, t = dc.entries_batch(query, _timing(40), np.arange(40), caps.events)
    base = dc.run(dc.make_chain(lib, resp, caps, digi_response="waveform"), q, t, jax.random.PRNGKey(3))
    tru = dc.run(dc.make_chain(lib, resp, caps, digi_response="waveform", truth=True), q, t, jax.random.PRNGKey(3))
    for k, v in base["clusters"].items():
        np.testing.assert_array_equal(tru["clusters"][k], v)
    cl = tru["clusters"]
    ok = cl["valid"]
    assert ok.sum() > 0
    assert np.all(cl["etrue"][ok] >= 0) and np.all(cl["etrue"][~ok] == 0)
    # truth is the deposited visible energy, close to the reconstructed energy in scale
    assert 0.5 < cl["energy"][ok].sum() / cl["etrue"][ok].sum() < 1.5
    assert np.all(np.isfinite(cl["ttrue"][ok])) and np.all(np.isinf(cl["ttrue"][~ok]))


@pytest.mark.slow
def test_more_cluster_rounds_leave_the_clusters_unchanged(library):
    """A larger rounds capacity changes nothing for events that fit the smaller one (only more slots)."""
    pos, disk = _grid()
    geom = _geom(pos, disk)
    table = PropagationTable(np.array([[0.5, 1.0]], np.float32), np.array([0.5, 1.5], np.float32), np.float32(400.0))
    noise = np.random.default_rng(2).normal(12.0, 1.0, 20000)
    resp = dc.pack_response(_sim(len(disk)), _pulse(), noise, table, geom)
    lib = dc.pack_library(library, radius_neighbors=0, placement="crystal")
    query = _queries(40, seed=6)
    out = {}
    for r in (6, 10):
        caps = dc.Caps(events=48, steps=2048, photoelectrons=1 << 19, rows=1024, digis=1024, digi_length=96,
                       hits=1024, event_hits=48, rounds=r)
        q, t = dc.entries_batch(query, _timing(40), np.arange(40), caps.events)
        out[r] = dc.run(dc.make_chain(lib, resp, caps, digi_response="waveform", truth=True), q, t,
                        jax.random.PRNGKey(3))
    a, b = out[6]["clusters"], out[10]["clusters"]
    assert not b["valid"][:, 6:].any()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k][:, :6], err_msg=k)


def test_float32_draw_and_placement_close_to_host(library):
    """Single-precision geometry: same donors; crystals and depths agree except at float32 boundary roundoff."""
    query = _queries()
    host = sample(library, query, np.random.default_rng(11), orientation="disk")
    placed = place_crystals(library, query, host)
    lib = dc.pack_library(library, placement="crystal", dtype=np.float32)
    q, _ = dc.entries_batch(query, _timing(1), np.arange(300), 320)
    q["position"], q["direction"] = q["position"].astype(np.float32), q["direction"].astype(np.float32)
    u = np.zeros(320)
    u[:300] = _uniforms(query, library, 11)

    @jax.jit
    def stages(q, u):
        donor, _, slot = dc.sample_donors(lib, q, u)
        st, _ = dc.gather_steps(lib, q, donor, slot, 4096)
        return (donor, st["position"]) + dc.place_steps(lib, q, st)

    donor, pos, crystal, depth, mapped = jax.tree_util.tree_map(
        np.asarray, stages({k: jnp.asarray(v) for k, v in q.items()}, jnp.asarray(u)))
    n = len(host["entry"])
    np.testing.assert_array_equal(donor[:300], host["donor"])
    assert pos.dtype == np.float32
    np.testing.assert_allclose(pos[:n], host["position"], atol=2e-3)
    same = mapped[:n] == placed["mapped"]
    assert same.mean() > 0.995
    both = mapped[:n] & placed["mapped"]
    assert (library["geometry_crystal_crystal"][crystal[:n][both]] == placed["crystal"][both]).all()
    np.testing.assert_allclose(depth[:n][both], placed["local_position"][both, 2], atol=2e-3)


def test_float32_fit_and_clusters_close_to_double():
    """Single-precision waveform and template fit: the fit really runs in float32; clusters agree with double."""
    pos, disk = _grid()
    geom = _geom(pos, disk)
    rng = np.random.default_rng(3)
    n_ev, per = 6, 12
    ev = np.repeat(np.arange(n_ev), per)
    seedc = rng.integers(0, len(disk), n_ev)
    near = np.argsort(np.linalg.norm(pos[None, :, :] - pos[seedc][:, None, :], axis=2), axis=1)[:, :5]
    steps = {"event": ev, "crystal": near[ev, rng.integers(0, 5, ev.size)],
             "energy_g4": rng.uniform(0.5, 25, ev.size).astype(np.float32),
             "energy_birks": rng.uniform(0.5, 25, ev.size).astype(np.float32),
             "time": rng.uniform(600, 1400, n_ev)[ev] + rng.uniform(0, 1.5, ev.size),
             "z_local": rng.uniform(5, 195, ev.size).astype(np.float32)}
    pulse = _pulse()
    table = PropagationTable(np.ones((1, 1), np.float32), np.zeros(1, np.float32), np.float32(1.0))
    ro = ReadoutConfig(pe_stat=False, travel=False)
    caps = dc.Caps(events=8, steps=ev.size, rows=128, digis=128, digi_length=64, hits=128, event_hits=32, rounds=6)
    t = dc.entries_batch({k: np.zeros((0, 3) if k in ("position", "direction") else 0) for k in
                          ("energy", "cosine", "radius", "disk", "time", "position", "direction")},
                         _timing(n_ev), np.zeros(0, int), caps.events)[1]
    out = {}
    for dtype in (np.float64, np.float32):
        resp = dc.pack_response(_sim(len(disk)), pulse, np.full(10000, 12.0), table, geom, ro_cfg=ro,
                                pbt_reco_sigma=0.0, dtype=dtype)
        chain = dc.make_steps_chain(resp, caps, digi_response="waveform")
        out[dtype] = dc.run(chain, dc.steps_batch(steps, caps.steps), t, jax.random.PRNGKey(0))
        if dtype is np.float32:
            from calofastsim.templatefit import _compiled
            fit = _compiled(pulse, resp.fit_cfg, 64, jnp.float32)(
                jnp.zeros((4, 64), jnp.float32) + jnp.arange(64, dtype=jnp.float32) * 5, jnp.full((4, 64), 12.0, jnp.float32),
                jnp.ones((4, 64), bool), jnp.full(4, 64))
            assert fit["amp"].dtype == jnp.float32 and fit["chi2"].dtype == jnp.float32
    a, b = dc.flat_clusters(out[np.float64]["clusters"]), dc.flat_clusters(out[np.float32]["clusters"])
    for k in ("event", "size", "disk"):
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_allclose(b["energy"], a["energy"], rtol=2e-3)
    np.testing.assert_allclose(b["time"], a["time"], atol=0.05)
    np.testing.assert_allclose(np.column_stack((b["x"], b["y"])), np.column_stack((a["x"], a["y"])), atol=0.5)


def test_float32_products_ask_for_highest_matmul_precision():
    """float32 frames, pulse-table product and centroids run in full float32 (not TF32); float64 keeps XLA's default."""
    def centroid(w, pos):
        return jnp.einsum("bhc,bhk->bck", w, pos, precision=dc._physics(w, pos))
    for dtype, highest in ((jnp.float32, True), (jnp.float64, False)):
        x = jnp.ones((2, 3, 4), dtype)
        assert ("HIGHEST" in jax.jit(centroid).lower(x, x).as_text()) is highest


def _ring_crystals(pos, disk, d, n, radius=517.0, phase=0.0):
    """n crystals of disk d spread on a ring (far apart: no neighbours, beyond the split / merge distances)."""
    phi = phase + 2 * np.pi * np.arange(n) / n
    target = np.column_stack((radius * np.cos(phi), radius * np.sin(phi)))
    on = np.flatnonzero(disk == d)
    return on[np.argmin(np.linalg.norm(pos[on, None, :2] - target[None, :, :], axis=2), axis=0)]


def _many_cluster_hits(pos, disk):
    """Four events: 0 = one main seed and 12 isolated split hits (12 split rounds), 1 = 16 isolated main seeds
    (16 main clusters), 2 and 3 = a small cluster plus one isolated hit."""
    ev, cr, t, e = [], [], [], []

    def add(i, crystals, time, energy):
        ev.extend([i] * len(crystals))
        cr.extend(crystals)
        t.extend(np.broadcast_to(time, len(crystals)))
        e.extend(np.broadcast_to(energy, len(crystals)))

    ring = _ring_crystals(pos, disk, 0, 13)
    add(0, ring[:1], 700.0, 30.0)
    add(0, ring[1:], 700.5, 2.0)
    add(1, np.r_[_ring_crystals(pos, disk, 0, 8), _ring_crystals(pos, disk, 1, 8, phase=0.2)],
        800.0 + 0.1 * np.arange(16), 20.0 + np.arange(16))
    for i, time in ((2, 900.0), (3, 950.0)):
        c = _ring_crystals(pos, disk, i - 2, 2, phase=0.3)
        near = np.flatnonzero((disk == disk[c[0]]) & (np.linalg.norm(pos[:, :2] - pos[c[0], :2], axis=1) < 1.5 * PITCH))
        add(i, near[:3], time + np.array([0.0, 0.3, 0.6]), np.array([25.0, 5.0, 3.0]))
        add(i, c[1:], time + 0.4, 4.0)
    order = np.argsort(np.asarray(ev), kind="stable")
    return {k: np.asarray(v)[order] for k, v in (("event", ev), ("crystal", cr), ("t", t), ("e", e))}


def test_clusters_recluster_events_over_the_rounds():
    """An event with more main or split clusters than ``rounds`` is clustered again with ``event_hits`` rounds: the
    same clusters as with that many rounds (its ``rounds`` most energetic), the host clusters, no overflow; the
    other events are bit-identical to the run without the fallback."""
    pos, disk = _grid()
    geom = _geom(pos, disk)
    table = PropagationTable(np.ones((1, 1), np.float32), np.zeros(1, np.float32), np.float32(1.0))
    resp = dc.pack_response(_sim(len(disk)), _pulse(), np.full(1000, 12.0), table, geom)
    h = _many_cluster_hits(pos, disk)
    n, cap, B = len(h["event"]), 64, 4
    hits = {"ok": np.arange(cap) < n}
    for k, dt in (("event", np.int64), ("crystal", np.int64), ("t", np.float32), ("e", np.float32)):
        hits[k] = np.zeros(cap, dt)
        hits[k][:n] = h[k]
    hits = {k: jnp.asarray(v) for k, v in hits.items()}
    small = dc.Caps(events=B, hits=cap, event_hits=24, rounds=4)
    out = {}
    for name, caps in (("fallback", small), ("off", dataclasses.replace(small, recluster=False)),
                       ("wide", dataclasses.replace(small, rounds=24))):
        cl, over = jax.jit(lambda x, c=caps: dc.clusters(resp, x, B, c))(hits)
        out[name] = jax.tree_util.tree_map(np.asarray, (cl, over))
    (fb, ofb), (off, ooff), (wide, owide) = out["fallback"], out["off"], out["wide"]
    assert int(ooff["main_rounds"]) == 1 and int(ooff["split_rounds"]) == 2 and int(ooff["recluster"]) == 0
    assert {k: int(v) for k, v in ofb.items()} == dict(event_hits=0, main_rounds=0, split_rounds=0, recluster=2,
                                                       cluster_slots=1)
    assert not any(int(v) for v in owide.values())
    for k, v in fb.items():
        assert v.shape[1] == 4
        np.testing.assert_array_equal(v[:2], wide[k][:2, :4])      # re-clustered: the wide result's top slots
        np.testing.assert_array_equal(v[2:], off[k][2:])          # untouched events: bit-identical
    assert wide["valid"][1].sum() == 16 and fb["valid"][0].sum() == 1
    ref = make_clusters({"event": h["event"], "crystal": h["crystal"], "time": h["t"], "energy": h["e"],
                         "energy_error": np.ones(n), "time_error": np.ones(n)}, B, geom)
    got = dc.flat_clusters(wide)
    for k in ("event", "size", "disk", "split"):
        np.testing.assert_array_equal(got[k], ref[k])
    for k in ("energy", "x", "y", "z", "time"):
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-6, atol=1e-6)


def test_chains_compile_without_command_buffers(monkeypatch):
    """make_chain / make_steps_chain jit with COMPILER_OPTIONS (no XLA command buffers: the device-loop command buffers
    gave wrong clusters on GPUs), and those options compile here."""
    seen = []
    real = jax.jit

    def spy(f, **kw):
        seen.append(kw.get("compiler_options"))
        return real(f, **kw)

    pos, disk = _grid()
    table = PropagationTable(np.ones((1, 1), np.float32), np.zeros(1, np.float32), np.float32(1.0))
    resp = dc.pack_response(_sim(len(disk)), _pulse(), np.full(1000, 12.0), table, _geom(pos, disk))
    caps = dc.Caps(events=4, steps=64, photoelectrons=4096, rows=64, digis=64, digi_length=64, hits=64, event_hits=16,
                   rounds=4)
    monkeypatch.setattr(jax, "jit", spy)
    chain = dc.make_steps_chain(resp, caps, digi_response="waveform")
    monkeypatch.setattr(jax, "jit", real)
    assert seen == [dc.COMPILER_OPTIONS] and dc.COMPILER_OPTIONS == {"xla_gpu_enable_command_buffer": ""}
    t = dc.entries_batch({k: np.zeros((0, 3) if k in ("position", "direction") else 0) for k in
                          ("energy", "cosine", "radius", "disk", "time", "position", "direction")},
                         _timing(4), np.zeros(0, int), caps.events)[1]
    steps = dc.steps_batch({"event": [0, 0], "crystal": [5, 5], "energy_g4": [20.0, 5.0], "energy_birks": [20.0, 5.0],
                            "time": [700.0, 700.5], "z_local": [50.0, 60.0]}, caps.steps)
    out = dc.run(chain, steps, t, jax.random.PRNGKey(0))
    assert out["clusters"]["valid"][0].sum() == 1


@pytest.mark.parametrize("big_event", [False, True])
@pytest.mark.pr_params("True")
def test_cluster_fast_path_equals_one_pass(big_event):
    """clusters on 16 hits per event, then (only for a batch with a larger event) on event_hits: the same clusters
    and counts as one pass on event_hits."""
    pos, disk = _grid()
    table = PropagationTable(np.ones((1, 1), np.float32), np.zeros(1, np.float32), np.float32(1.0))
    resp = dc.pack_response(_sim(len(disk)), _pulse(), np.full(10000, 12.0), table, _geom(pos, disk))
    rng = np.random.default_rng(11)
    n_ev = 32
    seeds = rng.integers(0, len(disk), n_ev)
    near = np.argsort(np.linalg.norm(pos[None, :, :] - pos[seeds][:, None, :], axis=2), axis=1)
    counts = rng.integers(0, 14, n_ev)
    if big_event:
        counts[5] = 28
    ev = np.repeat(np.arange(n_ev), counts)
    j = np.concatenate([rng.permutation(min(c + 4, 40))[:c] for c in counts]).astype(int)
    crystal = near[ev, j]
    H = 1024
    m = len(ev)
    pad = lambda a, f, dt: np.concatenate([a.astype(dt), np.full(H - m, f, dt)])  # noqa: E731
    t0 = rng.uniform(500, 1500, n_ev)
    hits = dict(ok=jnp.asarray(np.arange(H) < m), event=jnp.asarray(pad(ev, 0, np.int64)),
                crystal=jnp.asarray(pad(crystal, 0, np.int64)), nsipm=jnp.asarray(np.full(H, 2, np.int64)),
                t=jnp.asarray(pad(t0[ev] + rng.normal(0, 0.6, m) + np.where(rng.random(m) < 0.1, 30.0, 0.0), 0,
                                  np.float32)),
                t_err=jnp.ones(H, jnp.float32), e=jnp.asarray(pad(rng.exponential(8.0, m) + 0.5, 0, np.float32)),
                e_err=jnp.ones(H, jnp.float32))
    caps = dc.Caps(events=n_ev, hits=H, event_hits=32, rounds=8)
    one = dataclasses.replace(caps, event_hits_fast=0)
    a = jax.tree_util.tree_map(np.asarray, jax.jit(lambda h: dc.clusters(resp, h, n_ev, caps))(hits))
    b = jax.tree_util.tree_map(np.asarray, jax.jit(lambda h: dc.clusters(resp, h, n_ev, one))(hits))
    for k in a[0]:
        np.testing.assert_array_equal(a[0][k], b[0][k], err_msg=k)
    assert {k: int(v) for k, v in a[1].items()} == {k: int(v) for k, v in b[1].items()}
    assert a[0]["valid"].sum() > n_ev // 2


def test_steps_batch_ships_narrow_indices():
    s = dc.steps_batch({"event": [0, 3], "crystal": [5, 1347], "energy_g4": [1.0, 2.0], "energy_birks": [1.0, 2.0],
                        "time": [600.0, 700.0], "z_local": [10.0, 20.0]}, 4)
    assert s["event"].dtype == np.int32 and s["crystal"].dtype == np.int16
    assert list(s["crystal"]) == [5, 1347, -1, -1]
    with pytest.raises(ValueError, match="int16"):
        dc.steps_batch({"event": [0], "crystal": [40000], "energy_g4": [1.0], "energy_birks": [1.0],
                        "time": [600.0], "z_local": [10.0]}, 4)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.pr_params("float64")
def test_cluster_shape_opt_in(dtype):
    """shape=True adds seed_energy and the energy-weighted second moments of each cluster (the host clusters' member
    hits give the same values) and leaves every other output bit-identical; the steps chain also returns the hits."""
    pos, disk = _grid()
    geom = _geom(pos, disk)
    table = PropagationTable(np.ones((1, 1), np.float32), np.zeros(1, np.float32), np.float32(1.0))
    resp = dc.pack_response(_sim(len(disk)), _pulse(), np.full(10000, 12.0), table, geom, dtype=dtype)
    tol = dict(rtol=1e-6, atol=1e-3) if dtype == np.float64 else dict(rtol=2e-4, atol=0.5)
    rng = np.random.default_rng(17)
    n_ev = 24
    seeds = rng.integers(0, len(disk), n_ev)
    near = np.argsort(np.linalg.norm(pos[None, :, :] - pos[seeds][:, None, :], axis=2), axis=1)
    counts = rng.integers(1, 12, n_ev)
    ev = np.repeat(np.arange(n_ev), counts)
    crystal = near[ev, np.concatenate([rng.permutation(c + 3)[:c] for c in counts]).astype(int)]
    t = (rng.uniform(500, 1500, n_ev)[ev] + rng.normal(0, 0.6, ev.size)).astype(np.float32)
    e = (rng.exponential(8.0, ev.size) + 0.5).astype(np.float32)
    H, m = 512, ev.size
    pad = lambda a, f, dt: np.concatenate([a.astype(dt), np.full(H - m, f, dt)])  # noqa: E731
    hits = dict(ok=jnp.asarray(np.arange(H) < m), event=jnp.asarray(pad(ev, 0, np.int64)),
                crystal=jnp.asarray(pad(crystal, 0, np.int64)), t=jnp.asarray(pad(t, 0, np.float32)),
                e=jnp.asarray(pad(e, 0, np.float32)))
    caps = dc.Caps(events=n_ev, hits=H, event_hits=32, rounds=8)
    base, _ = jax.tree_util.tree_map(np.asarray, jax.jit(lambda h: dc.clusters(resp, h, n_ev, caps))(hits))
    shp, _ = jax.tree_util.tree_map(np.asarray, jax.jit(lambda h: dc.clusters(resp, h, n_ev, caps, shape=True))(hits))
    for k, v in base.items():
        np.testing.assert_array_equal(shp[k], v, err_msg=k)
    assert {"seed_energy", "mxx", "myy", "mxy"} <= set(shp)
    ref = make_clusters({"event": ev, "crystal": crystal, "time": t, "energy": e, "energy_error": np.ones(m),
                         "time_error": np.ones(m)}, n_ev, geom)
    got = dc.flat_clusters(shp)
    np.testing.assert_array_equal(got["event"], ref["event"])
    hc = ref["hit_cluster"]
    n_cl = len(ref["event"])
    seed = np.zeros(n_cl)
    np.maximum.at(seed, hc[hc >= 0], e[hc >= 0])
    w = np.bincount(hc[hc >= 0], weights=e[hc >= 0].astype(np.float64), minlength=n_cl)
    mom = {}
    cx = np.bincount(hc[hc >= 0], weights=e[hc >= 0] * pos[crystal[hc >= 0], 0], minlength=n_cl) / w
    cy = np.bincount(hc[hc >= 0], weights=e[hc >= 0] * pos[crystal[hc >= 0], 1], minlength=n_cl) / w
    dx, dy = pos[crystal[hc >= 0], 0] - cx[hc[hc >= 0]], pos[crystal[hc >= 0], 1] - cy[hc[hc >= 0]]
    for k, v in (("mxx", dx * dx), ("myy", dy * dy), ("mxy", dx * dy)):
        mom[k] = np.bincount(hc[hc >= 0], weights=e[hc >= 0] * v, minlength=n_cl) / w
    np.testing.assert_allclose(got["seed_energy"], seed, rtol=1e-6)
    for k in ("mxx", "myy", "mxy"):
        np.testing.assert_allclose(got[k], mom[k], **tol)
    assert np.any(got["mxx"] > 1.0) and np.all(got["mxx"] >= -1e-6)
    # chains: shape=True returns the flat hits as well; clusters unchanged otherwise
    chain_caps = dc.Caps(events=4, steps=64, photoelectrons=4096, rows=64, digis=64, digi_length=64, hits=64,
                         event_hits=16, rounds=4)
    tt = dc.entries_batch({k: np.zeros((0, 3) if k in ("position", "direction") else 0) for k in
                           ("energy", "cosine", "radius", "disk", "time", "position", "direction")},
                          _timing(4), np.zeros(0, int), chain_caps.events)[1]
    steps = dc.steps_batch({"event": [0, 0, 1], "crystal": [5, 6, 40], "energy_g4": [20.0, 5.0, 12.0],
                            "energy_birks": [20.0, 5.0, 12.0], "time": [700.0, 700.5, 900.0],
                            "z_local": [50.0, 60.0, 30.0]}, chain_caps.steps)
    a = dc.run(dc.make_steps_chain(resp, chain_caps), steps, tt, jax.random.PRNGKey(0))
    b = dc.run(dc.make_steps_chain(resp, chain_caps, shape=True), steps, tt, jax.random.PRNGKey(0))
    for k, v in a["clusters"].items():
        np.testing.assert_array_equal(b["clusters"][k], v, err_msg=k)
    assert "hits" not in a and set(b["hits"]) == {"e", "event", "ok"} and b["hits"]["ok"].sum() >= 2
