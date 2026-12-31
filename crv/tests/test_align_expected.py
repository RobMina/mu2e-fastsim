"""align.expected: the expected CRV response on traced chords.

On a synthetic counters file and lookup table (no Mu2e assets): in a moved geometry the response equals
response.expected.ExpectedResponse on host rows built from the same chords (the host path: world steps, the CRVGeometry
of the moved geometry, photons.step_inputs); with the sampled chain's bins and substep counts its expected arrivals are
the mean of the sampled photon chain (photons.make_photons) run in the moved geometry; frozen substep counts change
the response only by the quadrature; gradients in the geometry, the line offsets and the response parameters against
central finite differences in float64 and float32; float32 against float64; no recompile when theta or the parameters
change.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.expected")
pytest.importorskip("hepsimkernels.boxchord_jax")
import jax.numpy as jnp                                                    # noqa: E402

jax.config.update("jax_enable_x64", True)

from hepsimlib.testing.gradcheck import check_jacobian                     # noqa: E402

import align_fixtures as AF                                                # noqa: E402
from crvfastsim.align import bars as B, chords as C, expected as AE        # noqa: E402
from crvfastsim.response import expected as EXP, photons as PH, sipm       # noqa: E402

P_MU, DEDX = 3000.0, 0.2


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    L, _ = AF.layout(tmp_path_factory.mktemp("expected"))
    p, u = AF.lines(L, 10, seed=21, spread=0.15)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    mass = PH.particle_props(np.array([13]))[0][0]
    beta = PH.beta_of(np.full(len(p), P_MU), np.full(len(p), P_MU), np.full(len(p), mass))
    t0 = np.random.default_rng(22).uniform(100, 200, len(p))
    tables = AF.tables()
    return dict(L=L, p=p, u=u, pl=pl, beta=beta, t0=t0, tables=tables, cfg=AF.config(),
                pmap=np.random.default_rng(2).random((40, 40)) ** 4, scfg=replace(sipm.MU2E_CRV_SIPM),
                theta=AF.theta(L, np.random.default_rng(23)))


def _params(s, random=False, **kw):
    """Parameters of the setup's configuration; ``random``: per-channel deviation, gain and t0 drawn at random (so
    that a channel or bar indexing error shows)."""
    n = 4 * s["L"].nbars
    rng = np.random.default_rng(31)
    p = EXP.params_from_config(s["cfg"], s["scfg"], s["L"].geom, rng.normal(0, 0.1, n) if random else np.zeros(n))
    if random:
        p = p._replace(gain=rng.uniform(0.8, 1.2, n), t0=rng.uniform(-3, 3, n))
    return p._replace(**kw)


def _resp(s, **kw):
    return AE.ChordResponse(s["L"], s["pl"], s["cfg"], s["scfg"], s["tables"], s["pmap"], t0=s["t0"], beta=s["beta"],
                            dedx=np.full(len(s["p"]), DEDX), **kw)


def _with_reflectors(s, reflectors):
    return s if reflectors == (0, 0) else dict(s, cfg=AF.config(reflectors))


def _steps(s, th):
    """One host step per chord of the lines through the bars of geometry th (Mu2e frame), and its (line, candidate)."""
    L, pl = s["L"], s["pl"]
    ch = C.chords(pl, B.bars(L, th))
    hit = np.asarray(ch.hit)
    a, b = C.world_points(L, pl, ch)
    t_in, t_out = (np.asarray(t, np.float64) for t in C.times(pl, ch, s["t0"], s["beta"]))
    i, j = np.nonzero(hit)
    length = np.asarray(ch.length, np.float64)[i, j]
    u = s["u"][i]
    st = pd.DataFrame(dict(bar=pl.cand[i, j], x0=a[i, j, 0], y0=a[i, j, 1], z0=a[i, j, 2], x1=b[i, j, 0],
                           y1=b[i, j, 1], z1=b[i, j, 2], px0=P_MU * u[:, 0], py0=P_MU * u[:, 1], pz0=P_MU * u[:, 2],
                           p1=np.full(len(i), P_MU), t0=t_in[i, j], t1=t_out[i, j], edep=DEDX * length, len=length))
    return st, np.full(len(i), 13), i * pl.cand.shape[1] + j


@pytest.mark.parametrize("reflectors", [(0, 0), (-1, 1)], ids=["no-reflector", "reflectors-minus-plus"])
@pytest.mark.parametrize("interpolation", ["linear", "nearest"])
def test_equals_the_host_path_in_a_moved_geometry(setup, interpolation, reflectors):
    """Per-channel deviation, gain and t0 at random, and sectors with a reflector at either end, so that the side,
    flip and channel conventions and the per-channel indexing are compared with the host path's."""
    s = _with_reflectors(setup, reflectors)
    th = s["theta"]
    steps, pdg, pair = _steps(s, th)
    geom = B.moved_geometry(s["L"], th)
    rows = EXP.build_rows(steps, pdg, geom, s["cfg"], s["tables"], event=pair)
    par = _params(s, random=True)
    ref = EXP.ExpectedResponse(rows, s["tables"], s["pmap"], s["scfg"], interpolation=interpolation)(par)
    out = _resp(s, interpolation=interpolation, freeze=th)(th, par)
    slot = rows.slots[:, 0] * 4 + rows.slots[:, 1] % 4
    assert len(slot) > (40 if reflectors == (0, 0) else 20)               # a reflector end has no SiPMs
    for k, rtol in (("arrivals", 1e-9), ("pe", 1e-7)):
        got = np.asarray(out[k]).reshape(-1)
        np.testing.assert_allclose(got[slot], np.asarray(ref[k]), rtol=rtol)
        others = np.setdiff1d(np.arange(got.size), slot)
        assert np.all(got[others] == 0)
    np.testing.assert_allclose(np.asarray(out["time"]).reshape(-1)[slot], np.asarray(ref["time"]), rtol=0, atol=1e-6)


def test_nearest_arrivals_are_the_sampled_mean_in_a_moved_geometry(setup):
    s = setup
    th = s["theta"]
    steps, pdg, pair = _steps(s, th)
    geom = B.moved_geometry(s["L"], th)
    out = _resp(s, interpolation="nearest", freeze=th)(th, _params(s))
    exp = np.asarray(out["arrivals"]).reshape(-1)
    reps = 100
    n = np.zeros((reps, exp.size))
    for r in range(reps):
        step, chan, _ = PH.make_photons(steps, pdg, geom, s["cfg"], s["tables"], np.zeros(4 * geom.nbars),
                                        np.random.default_rng(1000 + r))
        n[r] = np.bincount(pair[step] * 4 + chan % 4, minlength=exp.size)
    mu, err = n.mean(0), n.std(0, ddof=1) / np.sqrt(reps)
    live = mu > 20
    assert live.sum() > 40
    pull = (exp[live] - mu[live]) / err[live]
    assert np.max(np.abs(pull)) < 5, pull
    assert abs(exp[live].sum() / mu[live].sum() - 1) < 4 * np.sqrt(np.sum(err[live] ** 2)) / mu[live].sum()
    assert np.all(exp[mu == 0] == 0)


def test_frozen_substep_counts_change_only_the_quadrature(setup):
    s = setup
    th = s["theta"]
    a = np.asarray(_resp(s, freeze=th)(th, _params(s))["arrivals"]).reshape(-1)
    b = np.asarray(_resp(s)(th, _params(s))["arrivals"]).reshape(-1)         # frozen at the file's geometry
    live = a > 20
    np.testing.assert_allclose(b[live], a[live], rtol=5e-3)
    assert abs(b.sum() / a.sum() - 1) < 1e-3


def test_a_candidate_missed_at_the_frozen_geometry_that_a_move_makes_a_hit(setup):
    """A vertical line 3 mm beside the outermost bar of a sector misses at the file's geometry; moving the sector 6 mm
    makes it cross the bar. Its time origin comes from the margin-widened bar and its substep count from the chord
    through the bar's centre (here the moved chord's), so the response with counts frozen at the file's geometry
    matches the one frozen at the moved geometry (the host path's), and the call refuses a move beyond the margin."""
    s = dict(setup)
    L = s["L"]
    g = L.geom
    a0 = np.flatnonzero((g.sector == 0) & (g.layer == 0))
    bar = a0[np.argmax(g.center[a0, 2])]
    p = np.array([[g.center[bar, 0] + 200.0, g.center[:, 1].max() + 60.0,
                   g.center[bar, 2] + g.halflen[bar, 2] + 3.0]])
    u = np.array([[0.0, -1.0, 0.0]])
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    k = int(np.flatnonzero(pl.cand[0] == bar)[0])
    assert pl.valid[0, k] and not np.any(np.asarray(C.chords(pl, B.bars(L, B.AlignParams.zeros(L))).hit))
    th = B.AlignParams.zeros(L)._replace(sector_offset=np.zeros((2, 3)) + np.array([[0.0, 0.0, 6.0], [0, 0, 0]]))
    assert bool(np.asarray(C.chords(pl, B.bars(L, th)).hit)[0, k])
    s.update(p=p, u=u, pl=pl, t0=np.full(1, 150.0), beta=s["beta"][:1])
    a = _resp(s)(th, _params(s))
    b = _resp(s, freeze=th)(th, _params(s))
    for key in ("arrivals", "pe"):
        np.testing.assert_allclose(np.asarray(a[key])[0, k], np.asarray(b[key])[0, k], rtol=5e-3)
    assert np.asarray(b["pe"])[0, k].sum() > 10
    np.testing.assert_allclose(np.asarray(a["time"])[0, k], np.asarray(b["time"])[0, k], atol=0.05)
    far = th._replace(sector_offset=np.zeros((2, 3)) + np.array([[0.0, 0.0, 30.0], [0, 0, 0]]))
    with pytest.raises(ValueError, match="margin"):
        _resp(s)(far, _params(s))


def _vertical(s, n_lines=6):
    """Lines along -y through sector-A bars of the file's geometry at bar-frame width 0 or +-6.5 mm (table bin edges,
    3.25 mm from every multilinear kink, 6.5 mm from the fibre holes) and lengths at multiples of 100 mm (bin edges)."""
    L = s["L"]
    g = L.geom
    pick = np.flatnonzero((g.sector == 0) & (g.layer == 0))[[1, 3, 5, 6, 8, 10]][:n_lines]
    w = np.array([0.0, 6.5, -6.5, 0.0, 6.5, -6.5])[:n_lines]
    zl = np.array([-300.0, 200.0, 500.0, -600.0, 0.0, 300.0])[:n_lines]
    c = g.center[pick]
    p = np.c_[c[:, 0] + zl, np.full(len(pick), g.center[:, 1].max() + 60.0), c[:, 2] + w]
    u = np.tile([0.0, -1.0, 0.0], (len(pick), 1))
    return pick, p, u


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
def test_gradients_match_finite_differences(setup, dtype):
    s = dict(setup)
    L = s["L"]
    pick, p, u = _vertical(s)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    s.update(p=p, u=u, pl=pl, t0=np.full(len(p), 150.0), beta=np.full(len(p), s["beta"][0]))
    resp = _resp(s, dtype=dtype)
    j = np.array([np.flatnonzero(pl.cand[i] == b)[0] for i, b in enumerate(pick)])
    slots = ((np.arange(len(pick)) * pl.cand.shape[1] + j)[:, None] * 4 + np.arange(4)).ravel()
    z = B.AlignParams.zeros(L)
    base = _params(s)
    nb = L.nbars

    def F(x):
        th = z._replace(sector_offset=jnp.zeros((2, 3), dtype).at[0].set(x[0:3]),
                        gap=jnp.zeros(z.gap.shape, dtype).at[0].set(x[3:5]),
                        layer_offset=jnp.zeros(2, dtype).at[0].set(x[5]),
                        module_rotation=jnp.zeros(z.module_rotation.shape, dtype).at[0, :].set(x[6:9]),
                        common_offset=jnp.zeros(3, dtype).at[1].set(x[9]))
        th = B.AlignParams(*(jnp.asarray(v, dtype) for v in th))
        dp = jnp.broadcast_to(x[10:13], (len(p), 3))
        du = jnp.broadcast_to(jnp.stack([x[13], jnp.zeros((), dtype), x[14]]) * 1e-3, (len(p), 3))   # mrad
        par = base._replace(yield_per_mev=jnp.asarray(base.yield_per_mev, dtype) * (1 + x[15]),
                            atten_ratio=jnp.full(nb, 0.9, dtype) * (1 + x[16]))
        o = resp.traced(th, par, dp, du)
        return jnp.concatenate([o["pe"][slots], o["time_rel"][slots]])

    F = jax.jit(F)
    x = np.zeros(17, dtype)
    v = np.asarray(F(jnp.asarray(x)))
    assert v.dtype == dtype and np.all(v[:len(slots)] > 1)
    # float64: the expected PE sums thousands of substep terms, so its rounding is a few tens of eps |f|, above the
    # check's 10 eps |f| floor at the default step (~6e-6); a step of 1e-4 (mm, mrad) keeps the difference quotient
    # above that noise and still lies > 3 mm from every kink of the table or the chords
    check_jacobian(F, x, rel_step=1e-4 if dtype == np.float64 else None).assert_ok()


@pytest.mark.parametrize("dtype", [np.float64, np.float32], ids=["float64", "float32"])
def test_soft_membership_keeps_the_light_of_plane_crossings(setup, dtype):
    """boundary="soft" (chords through bars grown by SOFT_PAD widths, a smooth membership over soft_width): lines
    across a bar's thickness, 6.5 mm from the holes, cross plane faces only, whose blurred edge keeps the light (to
    the table's slope across it), so the PE is the fractional sum's; a non-positive width is refused."""
    s = dict(setup)
    L = s["L"]
    pick, p, u = _vertical(s)
    pl = C.plan(L, p, u, margin=10.0, capacity=24)
    s.update(p=p, u=u, pl=pl, t0=np.full(len(p), 150.0), beta=np.full(len(p), s["beta"][0]))
    j = np.array([np.flatnonzero(pl.cand[i] == b)[0] for i, b in enumerate(pick)])
    th, par = B.AlignParams.zeros(L), _params(s)
    soft = _resp(s, dtype=dtype, boundary="soft")
    assert soft.pad == AE.SOFT_PAD * soft.soft_width
    pe = {b: np.asarray(r(th, par)["pe"])[np.arange(len(pick)), j] for b, r in
          (("soft", soft), ("fractional", _resp(s, dtype=dtype, boundary="fractional")))}
    assert np.all(pe["fractional"] > 1)
    np.testing.assert_allclose(pe["soft"], pe["fractional"], rtol=2e-3)
    with pytest.raises(ValueError):
        _resp(s, boundary="soft", soft_width=0.0)


def test_float32_matches_float64(setup):
    s = setup
    th = s["theta"]
    o = {dt: _resp(s, dtype=dt)(th, _params(s)) for dt in ("float32", "float64")}
    assert np.asarray(o["float32"]["pe"]).dtype == np.float32
    live = np.asarray(o["float64"]["pe"]) > 1
    np.testing.assert_allclose(np.asarray(o["float32"]["pe"])[live], np.asarray(o["float64"]["pe"])[live], rtol=5e-4)
    np.testing.assert_allclose(np.asarray(o["float32"]["time"])[live], np.asarray(o["float64"]["time"])[live],
                               atol=5e-3)


def test_no_recompile_when_theta_or_parameters_change(setup):
    s = setup
    resp = _resp(s, thresholds=np.full(s["pl"].cand.shape + (4,), 5))
    a = resp(s["theta"], _params(s))
    b = resp(AF.theta(s["L"], np.random.default_rng(24)), _params(s, photon_yield_scale=np.float64(0.6)))
    assert resp._fn._cache_size() == 1
    assert not np.allclose(np.asarray(a["pe"]), np.asarray(b["pe"]))
    from hepsimlib.likelihood.detection import p_detect
    np.testing.assert_allclose(np.asarray(a["p_detect"]), np.asarray(p_detect(a["pe"], 5)), rtol=1e-12)
