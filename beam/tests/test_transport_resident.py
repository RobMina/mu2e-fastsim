"""The resident DS driver (transport.transport_resident): the exact step cap, the same per-lane results as the host
loop (transport_all) where the physics is deterministic, and the float32 run under jax.enable_x64(False)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from beamfastsim import transport  # noqa: E402
from test_boundaries import _state  # noqa: E402
from test_transport import _geom, _uniform_map  # noqa: E402


@pytest.mark.parametrize("cap,chunk", [(7, 4), (3, 8), (8, 4), (3000, 400)])
def test_exact_chunk_divides_the_cap(cap, chunk):
    c = transport._exact_chunk(cap, chunk)
    assert cap % c == 0 and c <= chunk
    assert all(cap % d for d in range(c + 1, min(chunk, cap) + 1))


@pytest.mark.parametrize("cap,chunk", [(7, 4), (3, 8), (8, 4)])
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


def _lanes(n=256, seed=3):
    rng = np.random.default_rng(seed)
    x = np.stack([-3904.0 + rng.normal(0, 60, n), rng.normal(0, 60, n), np.full(n, 4000.0)], 1)
    p3 = np.stack([rng.normal(0, 15, n), rng.normal(0, 15, n), rng.uniform(5, 40, n)], 1)
    return x, p3, np.zeros(n), -np.ones(n)


def _stop_at_layer(key, mat, x0, p, u, length, active, prm):
    return p * ~active, u, active


def test_resident_matches_host_loop(monkeypatch):
    """With deterministic physics (a foil hit stops the muon; no scattering or decay) both drivers give every lane
    the same fate, foil and end point, over lanes that stop, miss the foils, leave or reach the step cap."""
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    fm, g = _uniform_map(1.0), _geom(nfoil=3, ht=0.5, z0=4200.0)
    prm = transport.Params(ds=2.0, max_steps=600, msc=False, decay=False, z_up=-1e9, r_wall=1e9)
    st = transport.initial_state(jax.random.PRNGKey(0), *_lanes(), prm)
    host, _ = transport.transport_all(fm, g, prm, jax.random.PRNGKey(1), st, chunk=50, min_bucket=8)
    res, lane_steps = transport.transport_resident(fm, g, prm, jax.random.PRNGKey(1), st, chunk=50, min_bucket=8)
    fate = np.asarray(res.fate)
    assert len(set(fate.tolist())) >= 2 and lane_steps <= len(fate) * 600
    np.testing.assert_array_equal(fate, np.asarray(host.fate))
    np.testing.assert_array_equal(np.asarray(res.foil), np.asarray(host.foil))
    np.testing.assert_allclose(np.asarray(res.x), np.asarray(host.x), rtol=0, atol=1e-9)
    np.testing.assert_allclose(np.asarray(res.t), np.asarray(host.t), rtol=1e-12)


def test_resident_float32(monkeypatch):
    """Under jax.enable_x64(False) the state, map and arithmetic are float32 and the deterministic fates agree with
    float64 on nearly every lane; the process flag is back on afterwards."""
    monkeypatch.setattr(transport, "_layer", _stop_at_layer)
    g = _geom(nfoil=3, ht=0.5, z0=4200.0)
    prm = transport.Params(ds=2.0, max_steps=600, msc=False, decay=False, z_up=-1e9, r_wall=1e9)
    lanes_in = _lanes()
    ref, _ = transport.transport_resident(_uniform_map(1.0), g, prm, jax.random.PRNGKey(1),
                                          transport.initial_state(jax.random.PRNGKey(0), *lanes_in, prm), chunk=50)
    with jax.enable_x64(False):
        fm = _uniform_map(1.0)
        st = transport.initial_state(jax.random.PRNGKey(0), *lanes_in, prm)
        assert st.x.dtype == np.float32 and st.p.dtype == np.float32
        res, _ = transport.transport_resident(fm, g, prm, jax.random.PRNGKey(1), st, chunk=50)
        assert res.x.dtype == np.float32
    assert jax.config.jax_enable_x64
    assert np.mean(np.asarray(res.fate) == np.asarray(ref.fate)) >= 0.97
    np.testing.assert_array_equal(np.asarray(res.foil)[np.asarray(res.fate) == 1] >= 0, True)
