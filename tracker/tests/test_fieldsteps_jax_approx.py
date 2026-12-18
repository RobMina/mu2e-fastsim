"""sim.fieldsteps_jax opt-in approximations (beamfastsim.approximations): tracker_chord, tracker_material_steps,
tracker_msc, tracker_field, tracker_loss_dtype and tracker_reach. Synthetic geometry, no data files."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from trkfastsim import geometry  # noqa: E402
from trkfastsim.sim import fieldsteps as fs  # noqa: E402
from trkfastsim.sim import fieldsteps_jax as FJ  # noqa: E402

B = np.array([0.0, 0.0, 1.0])
NSTRAW = 48


def _geometry(y0=-70.0):
    """Two layers of x-axis straws (y pitch 6 mm from y0, layers at z = -2.5 and +2.5), 900 mm long."""
    n = NSTRAW
    y = (np.arange(n) // 2) * 6.0 + y0
    z = np.where(np.arange(n) % 2 == 0, -2.5, 2.5)
    zeros = np.zeros(n, int)
    return geometry.StrawGeometry(
        plane=zeros, panel=zeros, straw=np.arange(n), mid=np.c_[np.zeros(n), y, z], dir=np.tile([1.0, 0, 0], (n, 1)),
        halflen=np.full(n, 450.0), radius=2.5085, panel_R=np.eye(3)[None], panel_t=np.zeros((1, 3)),
        plane_R=np.eye(3)[None], plane_t=np.zeros((1, 3)), wall_rmax=2.5235, metal_t=0.0001, wire_r=0.0125,
        wire_plate_t=0.0002)


def _grid():
    n = np.array([5, 5, 5])
    return np.array([-1000.0, -1000.0, -1000.0]), np.array([500.0, 500.0, 500.0]), n, np.broadcast_to(B, (5, 5, 5, 3)).copy()


def _tracker(y0=-70.0, **kw):
    geom = _geometry(y0)
    env = fs.Envelope(geom, pad_r=10.0, pad_z=10.0, axis_xy=(0.0, 0.0))
    return FJ.Tracker(geom, _grid(), None, env, np.zeros(3), B, **kw)


def _lines(n, seed):
    rng = np.random.default_rng(seed)
    o = np.c_[rng.uniform(-300, 300, n), rng.uniform(-60, 60, n), np.full(n, -40.0)]
    d = np.c_[rng.normal(0, 0.05, n), rng.normal(0, 0.3, n), np.ones(n)]
    return o, d / np.linalg.norm(d, axis=1)[:, None]


def _same_rows(a, b):
    for k in a.steps:
        assert np.array_equal(np.asarray(a.steps[k]), np.asarray(b.steps[k]), equal_nan=True), k


def _final_p(r):
    f = {k: np.asarray(v) for k, v in r.final.items()}
    return np.sqrt(f["px"] ** 2 + f["py"] ** 2 + f["pz"] ** 2)


def test_the_defaults_set_nothing():
    cfg = _tracker().cfg
    assert (cfg.p_cap, cfg.k_chord, cfg.material_every, cfg.field_mode, cfg.loss_f32, cfg.reach_r) == (
        FJ.P_CAP, FJ.K_CHORD, 1, "map", False, 0.0)
    assert "bnom" not in _tracker().T and "l32" not in _tracker().T


@pytest.mark.parametrize("bad", [dict(material_every=3), dict(material_every=0), dict(material_every=True),
                                 dict(field_mode="axial"), dict(reach_margin_mm=-1.0),
                                 dict(loss_f32=True, dtype=np.float32)])
def test_bad_options_are_refused(bad):
    with pytest.raises(ValueError):
        _tracker(**bad)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("k", [2, 4])
def test_material_every_k_without_material_physics_gives_the_same_rows(dtype, k):
    """With loss and scattering off the chords do not depend on the material, so k chords per trip give the
    rows of one chord per trip."""
    o, d = _lines(60, 1)
    a = FJ.transport(_tracker(dtype=dtype, eloss_on=False, msc=False), jax.random.PRNGKey(2), o, d * 105.0, np.zeros(60))
    b = FJ.transport(_tracker(dtype=dtype, eloss_on=False, msc=False, material_every=k), jax.random.PRNGKey(2), o,
                     d * 105.0, np.zeros(60))
    _same_rows(a, b)
    assert a.stats["iterations"] == b.stats["iterations"]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("k", [2, 4])
def test_material_every_k_keeps_the_mean_loss_including_tracks_that_leave_between(dtype, k):
    """The loss summed over k chords: the mean momentum lost through the layers (most tracks leave a few chords after
    the last straw, so their loss is pending when they leave) agrees with the per-chord loss."""
    o, d = _lines(800, 3)
    ref = FJ.transport(_tracker(dtype=dtype), jax.random.PRNGKey(4), o, d * 105.0, np.zeros(800))
    app = FJ.transport(_tracker(dtype=dtype, material_every=k), jax.random.PRNGKey(5), o, d * 105.0, np.zeros(800))
    la, lb = 105.0 - _final_p(ref), 105.0 - _final_p(app)
    assert lb.mean() > 0.5 * la.mean() > 0
    se = np.hypot(la.std(), lb.std()) / np.sqrt(len(la))
    assert abs(la.mean() - lb.mean()) < 5 * se
    na, nb = np.asarray(ref.steps["valid"]).sum(), np.asarray(app.steps["valid"]).sum()
    assert abs(na - nb) < 0.03 * na
    for s in (ref.stats, app.stats):
        assert s["delta_cap"] == 0 and s["chord_overflow"] == 0 and s["panel_overflow"] == 0


def test_rounds_must_be_a_multiple_of_material_every():
    o, d = _lines(4, 6)
    with pytest.raises(ValueError):
        FJ.transport(_tracker(material_every=4), jax.random.PRNGKey(0), o, d * 105.0, np.zeros(4), rounds_it=258)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_uniform_field_equals_a_uniform_map(dtype):
    """In a uniform map the nominal field everywhere is the same field (to the map interpolation's rounding)."""
    o, d = _lines(60, 7)
    kw = dict(dtype=dtype, eloss_on=False, msc=False)
    a = FJ.transport(_tracker(**kw), jax.random.PRNGKey(8), o, d * 105.0, np.zeros(60))
    b = FJ.transport(_tracker(field_mode="uniform", **kw), jax.random.PRNGKey(8), o, d * 105.0, np.zeros(60))
    va, vb = np.asarray(a.steps["valid"]), np.asarray(b.steps["valid"])
    assert np.array_equal(va, vb) and va.any()
    tol = 1e-6 if dtype == np.float64 else 2e-2
    for k in ("x0", "y0", "z0", "x1", "y1", "z1", "len"):
        np.testing.assert_allclose(np.asarray(a.steps[k])[va], np.asarray(b.steps[k])[vb], atol=tol)


def test_float32_loss_in_float64_keeps_the_mean_loss():
    o, d = _lines(800, 9)
    ref = FJ.transport(_tracker(), jax.random.PRNGKey(10), o, d * 105.0, np.zeros(800))
    app = FJ.transport(_tracker(loss_f32=True), jax.random.PRNGKey(11), o, d * 105.0, np.zeros(800))
    assert app.final["px"].dtype == np.float64
    la, lb = 105.0 - _final_p(ref), 105.0 - _final_p(app)
    se = np.hypot(la.std(), lb.std()) / np.sqrt(len(la))
    assert abs(la.mean() - lb.mean()) < 5 * se and lb.mean() > 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_reach_skips_only_tracks_that_cannot_reach_a_straw(dtype):
    """Straws from y = 130 mm; tracks from the axis: small transverse momentum curls inside 130 mm (no steps either
    way), large transverse momentum toward +y reaches the straws. Without loss and scattering the reached tracks'
    rows are the same with and without the cut; the skipped ones are LEFT at their start."""
    n = 40
    rng = np.random.default_rng(12)
    st = np.where(np.arange(n) % 2 == 0, 0.08, 0.97)    # sin theta: rho 28 mm, or 340 mm (y ~150 mm at the straws)
    phi = rng.uniform(-0.3, 0.3, n)
    d = np.c_[st * np.sin(phi), st * np.cos(phi), np.sqrt(1 - st ** 2)]
    o = np.c_[np.zeros(n), np.zeros(n), np.full(n, -40.0)]
    kw = dict(dtype=dtype, eloss_on=False, msc=False, y0=130.0)
    trk = _tracker(reach_margin_mm=5.0, **kw)
    assert 120.0 < trk.cfg.reach_r < 125.0
    a = FJ.transport(_tracker(**kw), jax.random.PRNGKey(13), o, d * 105.0, np.zeros(n))
    b = FJ.transport(trk, jax.random.PRNGKey(13), o, d * 105.0, np.zeros(n))
    va, vb = np.asarray(a.steps["valid"]), np.asarray(b.steps["valid"])
    small = st < 0.5
    assert not va[small].any() and not vb[small].any() and vb[~small].any()
    assert (np.asarray(b.final["status"])[small] == FJ.LEFT).all()
    assert (np.asarray(b.final["chords"])[small] == 0).all() and (np.asarray(a.final["chords"])[small] > 0).all()
    _same_rows(a, b)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_longer_chords_raise_the_crossing_caps_and_keep_the_crossings(dtype):
    """20 mm chords at a 0.1 mm sagitta: the panel and crossing caps scale with the chord, nothing overflows, and the
    straws crossed are those of the default chords (no loss or scattering: the same helix)."""
    o, d = _lines(80, 14)
    kw = dict(dtype=dtype, eloss_on=False, msc=False)
    trk = _tracker(chord_mm=20.0, sagitta_mm=0.1, **kw)
    assert trk.cfg.k_chord == 2 * FJ.K_CHORD and trk.cfg.p_cap == 2 * FJ.P_CAP
    a = FJ.transport(_tracker(**kw), jax.random.PRNGKey(15), o, d * 105.0, np.zeros(80))
    b = FJ.transport(trk, jax.random.PRNGKey(15), o, d * 105.0, np.zeros(80))
    assert b.stats["chord_overflow"] == 0 and b.stats["panel_overflow"] == 0
    assert b.stats["iterations"] <= a.stats["iterations"]
    sa = [set(r[v]) for r, v in zip(np.asarray(a.steps["straw_index"]), np.asarray(a.steps["valid"]))]
    sb = [set(r[v]) for r, v in zip(np.asarray(b.steps["straw_index"]), np.asarray(b.steps["valid"]))]
    assert np.mean([x == y for x, y in zip(sa, sb)]) > 0.95
    la = np.asarray(a.steps["len"]).sum(1)
    lb = np.asarray(b.steps["len"]).sum(1)
    np.testing.assert_allclose(lb, la, rtol=0.02, atol=0.05)
