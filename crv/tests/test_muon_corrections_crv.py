"""Opt-in muon dE/dx corrections (muon_corrections.ON) in the CRV cosmic chain: charge-blind, device and host twins;
the world slabs and range-out tables fail closed where the installed hep-simkernels cannot apply them. Runs in the
device float of the process (MU2EFS_DEVICE_FLOAT)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
from crvfastsim import eloss_transport_jax as sampling, range_out_jax as ro  # noqa: E402
from crvfastsim import transport as nt, transport_jax as jt  # noqa: E402
from mu2efastsim import eloss, eloss_jax as ej, materials, muon_corrections as MUC  # noqa: E402
from mu2efastsim import precision as dprec, transport as ct, transport_jax as HT  # noqa: E402

from test_transport_jax import gen, geom  # noqa: E402

TOL = 1e-5 if dprec.SINGLE else 1e-11


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(MUC, "ON", True)


def _first_bar_p(steps):
    first = steps.sort_values(["event", "t0"]).groupby("event").head(1)
    return np.hypot(np.hypot(first.px0, first.py0), first.pz0).to_numpy()


@pytest.mark.parametrize("p", [300.0, 3000.0])
def test_stage_a_air_loss_is_corrected_on_device_and_host(monkeypatch, p):
    """Momentum at the first bar after ~6 m of air (deterministic): device and host agree with the corrections on,
    both equal p after the corrected mean air loss, and the host's differs from the plain loss."""
    g, a = geom(), gen(8, p=p)
    off = _first_bar_p(nt.transport(a, g, np.random.default_rng(3), stage="A")[0])
    monkeypatch.setattr(MUC, "ON", True)
    dev = _first_bar_p(jt.transport(a, g, np.random.default_rng(3), stage="A", batch_size=8)[0])
    host = _first_bar_p(nt.transport(a, g, np.random.default_rng(3), stage="A")[0])
    np.testing.assert_allclose(dev, host, rtol=TOL)
    air = 6000.0 - (g.center[0, 1] + g.halflen[0, 1])
    want = ct._p_after(np.full(len(a), p),
                       eloss.dedx_restricted(materials.AIR, np.full(len(a), p), 1e9, corrections=True) * air)
    np.testing.assert_allclose(host, want, rtol=1e-12)
    assert (host > off).all() or (host < off).all()   # the host is float64 in both device floats


def test_bar_sampler_and_delta_rate_take_the_corrections(on):
    """The bar sampler passes the corrections to hep-simkernels' sampler; delta rates take the radiative factor."""
    p = np.linspace(200.0, 5000.0, 16)
    key = jax.random.key(4)
    got = sampling.sample_loss(key, materials.POLYSTYRENE, p, 20.0, 0.0872, corrections=True)
    ref = ej.sample_loss_rounds(key, materials.POLYSTYRENE, np.asarray(p, dprec.FLOAT), 20.0, 0.0872,
                                corrections=True, charge=None)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))
    plain = sampling.sample_loss(key, materials.POLYSTYRENE, p, 20.0, 0.0872)
    assert not np.array_equal(np.asarray(got), np.asarray(plain))
    np.testing.assert_array_equal(np.asarray(ro.delta_rate(p, 0.0872)),
                                  np.asarray(ej.delta_rate(materials.POLYSTYRENE, p, 0.0872, corrections=True)))


def test_world_slabs_and_range_out_fail_closed_without_support(on):
    """Stage C world slabs (device and host) and the range-out tables: applied when hep-simkernels supports them,
    else NotImplementedError instead of an uncorrected loss."""
    c, p, length = ej.consts(materials.CONCRETE_MARS), np.full(8, 2000.0), np.full(8, 500.0)
    if MUC.supports(HT.slab_loss, "corr"):
        assert np.isfinite(np.asarray(jt.slab_loss(jax.random.key(1), c, p, length, MUC.plan(materials.CONCRETE_MARS)))).all()
    else:
        with pytest.raises(NotImplementedError, match="world slabs"):
            jt.slab_loss(jax.random.key(1), c, p, length, MUC.plan(materials.CONCRETE_MARS))
    if MUC.supports(ct.slab_loss):
        assert np.isfinite(nt._slab(np.random.default_rng(1), materials.CONCRETE_MARS, p, length, True)).all()
    else:
        with pytest.raises(NotImplementedError, match="world slabs"):
            nt._slab(np.random.default_rng(1), materials.CONCRETE_MARS, p, length, True)
    if MUC.supports(ct.range_table):
        assert len(ro.table(materials.ALUMINIUM)) == 2
    else:
        with pytest.raises(NotImplementedError, match="range-out"):
            ro.table(materials.ALUMINIUM)
    if not MUC.supports(ct.world_loss):
        with pytest.raises(NotImplementedError, match="world"):
            nt._world_kw()


def test_off_calls_are_unchanged():
    """Off: the host helpers make the calls of before (the same draws)."""
    p, length = np.full(8, 2000.0), np.full(8, 500.0)
    np.testing.assert_array_equal(nt._slab(np.random.default_rng(1), materials.CONCRETE_MARS, p, length, False),
                                  ct.slab_loss(np.random.default_rng(1), materials.CONCRETE_MARS, p, length))
    assert nt._world_kw() == {}
