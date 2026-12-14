"""beamfastsim.fieldaccuracy in a uniform field, where the helix is exact: the integrators, step rules and metrics."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from hepsimkernels import ehelix_jax as HJ, field_jax as FJ  # noqa: E402
from beamfastsim import fieldaccuracy as FA  # noqa: E402

B = np.array([0.0, 0.0, 1.0])                 # T
P = 50.0                                       # MeV/c
R = P / (FA.K * 1.0)                           # mm, bending radius of the full momentum


def _state(n=1, cz=0.6):
    st = np.sqrt(1 - cz * cz)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u = np.stack([st * np.cos(a), st * np.sin(a), np.full(n, cz)], 1)
    return (jnp.zeros((n, 3)), jnp.asarray(u), jnp.full(n, P), jnp.full(n, -1.0))


def _exact(x, u, p, q, s):
    return HJ.helix(x, u, p, q, jnp.broadcast_to(jnp.asarray(B), x.shape), jnp.full(x.shape[0], s))


def _bank(dtype=jnp.float64):
    """A uniform-field bank: lower corner -4 m, spacing 4 m, 3 points per axis, so |x|, |y|, |z| <= 4 m."""
    n = (3, 3, 3)
    grid = np.broadcast_to(B, n + (3,)).copy()
    return FJ.FieldBank([((-4000.0, -4000.0, -4000.0), (4000.0, 4000.0, 4000.0), n, grid, False)], 1.0, dtype)


def test_rk4_local_error_matches_series():
    """One RK4 step turning phi = h / R: position error R phi^5 / 120 (the first term RK4 drops; times u_T for a
    general pitch, here u_T = 1)."""
    x, u, p, q = _state(cz=0.0)
    for phi in (0.1, 0.3, 0.6):
        h = phi * R
        rule = FA.Rule("t", "ts", "rk4", h)
        xn, un, ok = FA.rule_step(rule, B, x, u, p, q, jnp.full(1, h))
        xe, ue = _exact(x, u, p, q, h)
        err = float(jnp.linalg.norm(xn - xe))
        assert bool(ok[0])
        assert err == pytest.approx(R * phi ** 5 / 120, rel=0.15)


def test_rk4_renormalisation_drifts_pitch_toward_the_axis():
    """RK4 shrinks the transverse direction by phi^6 / 144 per step; renormalising the direction then raises u_z by
    that times u_z u_T^2 per step: a pitch bias at large turning per step, below 1e-7 at 0.1 rad."""
    cz, phi, nstep = 0.6, 0.5, 20
    x, u, p, q = _state(cz=cz)
    h = phi * R                                   # the transverse direction turns by h / R per step
    rule = FA.Rule("t", "ts", "rk4", h)
    xs, us = x, u
    for _ in range(nstep):
        xs, us, _ = FA.rule_step(rule, B, xs, us, p, q, jnp.full(1, h))
    du = float(us[0, 2]) - cz
    expect = nstep * phi ** 6 / 144 * cz * (1 - cz * cz)
    assert du == pytest.approx(expect, rel=0.15)
    xs, us = x, u
    small = FA.Rule("t", "ts", "rk4", 0.1 * R)
    for _ in range(nstep):
        xs, us, _ = FA.rule_step(small, B, xs, us, p, q, jnp.full(1, 0.1 * R))
    assert abs(float(us[0, 2]) - cz) < 1e-7


def test_helix_midpoint_is_exact_in_a_uniform_field():
    x, u, p, q = _state(4)
    rule = FA.Rule("t", "ce", "helix_mid", 10.0)
    xn, un, _ = FA.rule_step(rule, B, x, u, p, q, jnp.full(4, 37.0))
    xe, ue = _exact(x, u, p, q, 37.0)
    assert float(jnp.max(jnp.linalg.norm(xn - xe, axis=1))) < 1e-9
    assert float(jnp.max(jnp.linalg.norm(un - ue, axis=1))) < 1e-12


def test_rule_lengths():
    b = jnp.asarray([B])
    p = jnp.asarray([P])
    assert float(FA.rule_h(FA.Rule("a", "ts", "rk4", 20.0, 0.1, 0.25), b, p)[0]) == pytest.approx(0.1 * R)
    assert float(FA.rule_h(FA.Rule("a", "ts", "rk4", 20.0, None, 0.25), b, p)[0]) == pytest.approx(
        min(20.0, np.sqrt(8 * R * 0.25)))
    assert float(FA.rule_h(FA.Rule("a", "ts", "rk4", 2.5), b, p)[0]) == 2.5
    # tsdevice: the fixed step is min(2.5, 0.1 R); the vacuum trial replaces it only where longer (accept needs hv > h)
    slow = jnp.asarray([FA.K * 10.0])                            # R = 10 mm: 0.1 R = 1 mm < 2.5 mm
    fix = dict(fallback=2.5, fallback_turn=0.1)
    assert float(FA.rule_h(FA.Rule("a", "ts", "rk4", 2.5, 0.1), b, slow)[0]) == pytest.approx(1.0)
    assert float(FA.rule_h(FA.Rule("a", "ts", "rk4", 20.0, 0.1, 0.25, **fix), b, slow)[0]) == pytest.approx(1.0)
    assert float(FA.rule_h(FA.Rule("a", "ts", "rk4", 20.0, None, 0.25, **fix), b, slow)[0]) == pytest.approx(
        np.sqrt(8 * 10.0 * 0.25))
    fast = jnp.asarray([FA.K * 60.0])                            # R = 60 mm: fixed 2.5, long 6, sagitta sqrt(120)
    assert float(FA.rule_h(FA.Rule("a", "ts", "rk4", 20.0, 0.1, 0.25, **fix), b, fast)[0]) == pytest.approx(6.0)
    assert float(FA.rule_h(FA.Rule("a", "ts", "rk4", 20.0, None, 0.25, **fix), b, fast)[0]) == pytest.approx(
        np.sqrt(120.0))


def test_run_rule_lands_on_the_path():
    x, u, p, q = _state(3)
    rule = FA.Rule("t", "ds", "rk4", 5.0)
    xs, us, ok, k = FA.run_rule(rule, B, x, u, p, q, jnp.full(3, 103.0))
    xe, _ = _exact(x, u, p, q, 103.0)
    assert np.all(np.asarray(ok))
    assert np.all(np.asarray(k) == 21)
    assert float(jnp.max(jnp.linalg.norm(xs - xe, axis=1))) < 1e-4


def test_reference_converges_to_the_helix():
    x, u, p, q = _state(4)
    xr, ur, ok, k = FA.reference(B, x, u, p, q, jnp.full(4, 2000.0))
    xe, ue = _exact(x, u, p, q, 2000.0)
    assert np.all(np.asarray(ok))
    assert float(jnp.max(jnp.linalg.norm(xr - xe, axis=1))) < 1e-6
    assert float(jnp.max(jnp.linalg.norm(ur - ue, axis=1))) < 1e-8


def test_pitch_metric_does_not_cancel_along_and_against_the_field():
    """A drift toward the field axis counts positive for lanes running along and against B."""
    bhat = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    ur = np.array([[0.8, 0.0, 0.6], [0.8, 0.0, -0.6]])
    us = np.array([[0.79, 0.0, 0.61], [0.79, 0.0, -0.61]])
    c = FA.compare(np.zeros((2, 3)), ur, np.zeros((2, 3)), us, np.ones(2), bhat)
    assert np.all(c["dcos_pitch"] > 0) and c["dcos_pitch"][0] == pytest.approx(c["dcos_pitch"][1])


def test_stock_equivalent_respects_its_tolerances():
    """deltaChord 0.01 mm sets the chord, the 20 mm physical step is never crossed, and the error stays within the
    per-step epsilon budget eps * path."""
    x, u, p, q = _state(4)
    S = 1000.0
    xs, us, ok, k = FA.stock_equivalent(B, x, u, p, q, jnp.full(4, S))
    xe, _ = _exact(x, u, p, q, S)
    rho = R / np.sqrt(1 - 0.6 ** 2)                # space-curve radius of curvature p / (K B u_T)
    assert np.all(np.asarray(k) >= np.ceil(S / np.sqrt(8 * rho * FA.STOCK_DELTA_CHORD_MM)))
    assert np.all(np.asarray(k) >= S / FA.STOCK_MAX_STEP_MM)
    assert float(jnp.max(jnp.linalg.norm(xs - xe, axis=1))) <= FA.STOCK_EPS * S
    # the chord binds: the error control alone (no chord, no physical step) takes fewer, longer steps
    _, _, _, ke = FA.run_dp45(B, x, u, p, q, jnp.full(4, S), FA.STOCK_EPS, h0=FA.STOCK_MAX_STEP_MM)
    assert np.all(np.asarray(ke) < np.asarray(k))
    # the first chord is at the deltaChord limit (uniform field: h^2 kappa / 8 = deltaChord exactly)
    h1, _, _ = FA.stock_first_chord(B, x, u, p, q)
    assert np.allclose(np.asarray(h1), np.sqrt(8 * rho * FA.STOCK_DELTA_CHORD_MM), rtol=1e-6)


def test_stage_rules_follow_the_stage_code():
    rules, frame = FA.stage_rules("ts")
    names = {r.name: r for r in rules}
    assert names["ts_fixed"].h_max == 2.5 and names["ts_fixed"].turn == 0.1
    assert names["ts_long"].turn == 0.1 and names["ts_long"].sagitta == 0.25
    assert names["ts_sagitta"].turn is None and names["ts_sagitta"].sagitta == 0.25
    assert names["ts_long"].fallback == names["ts_sagitta"].fallback == 2.5
    assert names["ts_long"].fallback_turn == names["ts_sagitta"].fallback_turn == 0.1
    assert FA.stage_rules("ds")[0][0].h_max == 5.0
    assert FA.stage_rules("ce")[0][0].integrator == "helix_mid"
    assert frame.origin == (0.0, 0.0, 0.0)


def test_measure_end_to_end_uniform():
    st = FA.states_disk((0.0, 0.0, 0.0), 100.0, 40.0, 60.0, 0.3, 0.9, n=6, seed=3)
    out = FA.measure("ds", _bank(jnp.float64), _bank(jnp.float32), st, (100.0, 400.0), log=lambda m: None)
    r64 = out["results"]["ds_fixed:float64"]["checkpoints"][-1]
    r32 = out["results"]["ds_fixed:float32"]["checkpoints"][-1]
    se = out["results"]["stock_equiv:float64"]["checkpoints"][-1]
    assert r64["n"] == 6 and r64["dropped"] == 0
    assert r64["dx_mm"]["max"] < 1e-3                       # RK4 at 5 mm, R >= 130 mm
    assert r32["dx_mm"]["max"] < 1e-2                       # float32 positions near 100 mm
    assert se["dx_mm"]["max"] <= FA.STOCK_EPS * 400.0
    assert out["reference_convergence"][-1]["dx_mm"]["max"] < 1e-7
    first = out["results"]["stock_equiv:float64"]["first_step"]
    assert first["chord_distance_mm"]["max"] <= FA.STOCK_DELTA_CHORD_MM * 1.01
    assert first["chord_distance_mm"]["median"] >= FA.STOCK_DELTA_CHORD_MM * 0.99     # the chord is at its limit
