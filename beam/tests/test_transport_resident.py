"""The resident DS driver (transport.transport_resident): the exact step cap with a last partial chunk, the same
per-lane results and lane-step count as the host loop (transport_all) where the physics is deterministic, and the
float32 run under jax.enable_x64(False)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from beamfastsim import geometry, transport  # noqa: E402
from test_boundaries import _state  # noqa: E402
from test_transport import _geom, _uniform_map  # noqa: E402


@pytest.mark.parametrize("cap,chunk", [(7, 4), (3, 8), (8, 4), (13, 5)])
def test_resident_respects_exact_step_cap(cap, chunk):
    prm = transport.Params(ds=2.0, max_steps=cap, msc=False, decay=False)
    result, lane_steps = transport.transport_resident(
        _uniform_map(0.0), _geom(nfoil=1, z0=1e6), prm, jax.random.PRNGKey(1), _state(prm, z=5000.0),
        chunk=chunk, min_bucket=1)
    assert lane_steps == cap
    assert int(result.fate[0]) == 9
    assert float(result.x[0, 2]) == 5000.0 + 2.0 * cap


@pytest.mark.parametrize("chunk", [0, -1, 1.5])
def test_invalid_chunk_rejected(chunk):
    prm = transport.Params(msc=False, decay=False)
    with pytest.raises(ValueError, match="chunk"):
        transport.transport_resident(_uniform_map(), _geom(nfoil=1), prm, jax.random.PRNGKey(1), _state(prm),
                                     chunk=chunk)


def _exits_geom():
    """Three foils (r <= 75 mm) at z 4200-4240, and exits within reach: downstream past z 4400 (ipa_z1), the wall
    at r 150 mm (Params.r_wall), upstream below z 3990 (Params.z_up)."""
    nfoil = 3
    return geometry.BeamGeometry(-3904.0, 4200.0 + np.arange(nfoil) * 20.0, np.zeros(nfoil), np.full(nfoil, 75.0),
                                 np.full(nfoil, 0.5), 1e9, 1.0, 0.0, 0.0, 300.0, 0.5, 2e9, 4400.0, 1e9, 3e9, 3e9 + 1)


def _lanes(n=256, seed=3):
    rng = np.random.default_rng(seed)
    x = np.stack([-3904.0 + rng.normal(0, 60, n), rng.normal(0, 60, n), np.full(n, 4000.0)], 1)
    pz = rng.uniform(2, 40, n) * np.where(rng.random(n) < 0.15, -1.0, 1.0)
    p3 = np.stack([rng.normal(0, 25, n), rng.normal(0, 25, n), pz], 1)
    return x, p3, np.zeros(n), -np.ones(n)


def _stop_at_layer(key, mat, x0, p, u, length, active, prm):
    return p * ~active, u, active


PRM = transport.Params(ds=2.0, max_steps=610, msc=False, decay=False, z_up=3990.0, r_wall=150.0)


def test_resident_matches_host_loop(monkeypatch):
    """With deterministic physics (a foil hit stops the muon; no scattering or decay) both drivers give every lane
    the same fate (stops, downstream, upstream and wall exits, the step cap), foil, end point and time, and count
    the same lane-steps (610 = 12 chunks of 50 and a last chunk of 10)."""
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    fm, g = _uniform_map(1.0), _exits_geom()
    st = transport.initial_state(jax.random.PRNGKey(0), *_lanes(), PRM)
    host, host_steps = transport.transport_all(fm, g, PRM, jax.random.PRNGKey(1), st, chunk=50, min_bucket=8)
    res, lane_steps = transport.transport_resident(fm, g, PRM, jax.random.PRNGKey(1), st, chunk=50, min_bucket=8)
    fate = np.asarray(res.fate)
    assert {1, 6, 7, 8} <= set(fate.tolist())
    np.testing.assert_array_equal(fate, np.asarray(host.fate))
    np.testing.assert_array_equal(np.asarray(res.foil), np.asarray(host.foil))
    np.testing.assert_allclose(np.asarray(res.x), np.asarray(host.x), rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(res.t), np.asarray(host.t), rtol=1e-12)
    assert lane_steps == host_steps


def test_resident_float32(monkeypatch):
    """Under jax.enable_x64(False) the state, the map and the arithmetic are float32; the deterministic fates and
    foils agree with float64 on nearly every lane; the process flag is back on afterwards."""
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    g = _exits_geom()
    lanes_in = _lanes()
    ref, _ = transport.transport_resident(_uniform_map(1.0), g, PRM, jax.random.PRNGKey(1),
                                          transport.initial_state(jax.random.PRNGKey(0), *lanes_in, PRM), chunk=50)
    with jax.enable_x64(False):
        fm = _uniform_map(1.0)
        assert fm.B.dtype == np.float32 and fm.lo.dtype == np.float32
        st = transport.initial_state(jax.random.PRNGKey(0), *lanes_in, PRM)
        for name in ("x", "u", "p", "t", "tau", "tau_max", "q"):
            assert getattr(st, name).dtype == np.float32, name
        res, _ = transport.transport_resident(fm, g, PRM, jax.random.PRNGKey(1), st, chunk=50)
        assert res.x.dtype == np.float32 and res.t.dtype == np.float32
    assert jax.config.jax_enable_x64
    same = np.asarray(res.fate) == np.asarray(ref.fate)
    assert same.mean() >= 0.97
    stop = same & (np.asarray(ref.fate) == 1)
    np.testing.assert_array_equal(np.asarray(res.foil)[stop], np.asarray(ref.foil)[stop])
