"""response.resident: the same charges, photon count and rng state as the two-stage JAX twins (CPU JAX, synthetic tables)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax")

from crvfastsim import chain, geometry, readout, runconfig  # noqa: E402
from crvfastsim.response import photons_jax, resident, sipm_jax  # noqa: E402
from test_readout_execution import _optical_table  # noqa: E402

SEED = 20261107


def setup(run="run1a_v01", events=3):
    rc = runconfig.get(run)
    names = list(rc.sectors)
    sector = np.arange(len(names), dtype=np.int64)[::-1].copy()
    n = len(sector)
    geom = geometry.CRVGeometry(
        names, sector, np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64),
        np.zeros((n, 3)), np.tile([9.64, 25.42, 1000.], (n, 1)), np.tile([0, 1, 2], (n, 1)))
    cfg = rc.chain_config(jax=True)
    cfg = replace(cfg, response=replace(cfg.response, sectors={
        s: replace(v, table=f"readout_execution_{abs(v.reflector)}") for s, v in rc.sectors.items()}))
    tabs = {f"readout_execution_{r}": photons_jax.DeviceTable(_optical_table(r))
            for r in {abs(v.reflector) for v in rc.sectors.values()}}
    m = n * events
    steps = pd.DataFrame({
        "subrun": np.ones(m, np.int64), "event": np.repeat(np.arange(1, events + 1), n),
        "bar": np.tile(np.arange(n), events), "edep": np.full(m, .004), "len": np.full(m, .3),
        "t0": np.full(m, 500.) + np.arange(m), "t1": np.full(m, 500.3) + np.arange(m),
        "x0": np.full(m, 2.), "x1": np.full(m, 2.2), "y0": np.zeros(m), "y1": np.full(m, .1),
        "z0": np.linspace(-300, 300, m), "z1": np.linspace(-300, 300, m) + .2,
        "px0": np.full(m, 1000.), "py0": np.zeros(m), "pz0": np.zeros(m), "p1": np.full(m, 1000.)})
    cond = runconfig.nominal_conditions(geom)
    cond.status[::7] = 1                                  # some channels masked (bit 0)
    return geom, cfg, tabs, steps, np.full(m, 13, np.int64), cond


def two_stage(geom, cfg, tabs, steps, pdg, cond, max_photons):
    rng, key = np.random.default_rng(SEED), jax.random.PRNGKey(SEED)
    k1, k2 = jax.random.split(key)
    s, c, t = photons_jax.make_photons(steps, pdg, geom, cfg.response, tabs, cond.deviation, rng, k1)
    keep = (readout.effective_status(cond)[c] & 0b101) == 0
    s, c, t = s[keep], c[keep], t[keep]
    label = chain.event_key(steps)[s] * chain.CHAN_MULT + c
    q = sipm_jax.simulate(label, t, s, np.ones((40, 40)), cfg.sipm, rng, k2, t_end=cfg.window[1],
                          max_photons=max_photons)
    return q, len(s), rng.random(4)


def resident_path(geom, cfg, tabs, steps, pdg, cond, max_photons):
    rng, key = np.random.default_rng(SEED), jax.random.PRNGKey(SEED)
    timers = {}
    q = resident.charges(steps, pdg, geom, cond, cfg, rng, key, tabs, np.ones((40, 40)),
                         readout.effective_status(cond), chain.event_key(steps), chain.CHAN_MULT, timers,
                         max_photons=max_photons)
    return q, timers["photons"], rng.random(4)


@pytest.mark.pr_params("8388608")
@pytest.mark.parametrize("max_photons", [1 << 23, 64])
def test_resident_equals_two_stage(max_photons):
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        args = setup()
        a, na, ra = two_stage(*args, max_photons)
        b, nb, rb = resident_path(*args, max_photons)
    assert len(a["chan"]) > 50 and na == nb
    for k in ("chan", "time", "charge", "pe", "photon"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        assert a[k].dtype == b[k].dtype, k
    np.testing.assert_array_equal(ra, rb)


def test_chain_charges_flag_routes_to_resident(monkeypatch):
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        geom, cfg, tabs, steps, pdg, cond = setup(events=1)
        seen = []
        real = resident.charges
        monkeypatch.setattr(resident, "charges", lambda *a, **k: seen.append(1) or real(*a, **k))
        off = chain.charges(steps, None, geom, cond, cfg, np.random.default_rng(1), key=jax.random.PRNGKey(1),
                            tabs=tabs, pmap=np.ones((40, 40)), pdg=pdg)
        assert not seen
        on = chain.charges(steps, None, geom, cond, replace(cfg, resident_response=True), np.random.default_rng(1),
                           key=jax.random.PRNGKey(1), tabs=tabs, pmap=np.ones((40, 40)), pdg=pdg)
        assert seen
    for k in off:
        np.testing.assert_array_equal(off[k], on[k], err_msg=k)


@pytest.mark.slow   # compiles both paths in float32 (CI shard time)
def test_float32_photon_tables_two_stage_equals_resident():
    """Approximation photon_float=float32: tables built with photon_float="float32" run the photon kernels in float32;
    the two-stage and resident paths still give the same charges, and the arrival times are float32 values widened to
    float64 on the host."""
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        geom, cfg, tabs, steps, pdg, cond = setup()
        tabs32 = {k: photons_jax.DeviceTable(v.L, "float32") for k, v in tabs.items()}
        assert all(t.dtype == np.float32 and t.prob.dtype == np.float32 for t in tabs32.values())
        a, na, ra = two_stage(geom, cfg, tabs32, steps, pdg, cond, 1 << 23)
        b, nb, rb = resident_path(geom, cfg, tabs32, steps, pdg, cond, 1 << 23)
        _, _, t = photons_jax.make_photons(steps, pdg, geom, cfg.response, tabs32, cond.deviation,
                                           np.random.default_rng(SEED), jax.random.PRNGKey(SEED))
    assert len(a["chan"]) > 50 and na == nb
    for k in ("chan", "time", "charge", "pe", "photon"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        assert a[k].dtype == b[k].dtype, k
    np.testing.assert_array_equal(ra, rb)
    assert t.dtype == np.float64 and len(t) > 50
    np.testing.assert_array_equal(t, t.astype(np.float32).astype(np.float64))
    with pytest.raises(ValueError, match="photon_float"):
        photons_jax.photon_dtype("bfloat16")



def test_photon_float_refuses_other_floats():
    assert photons_jax.photon_dtype("float32") == np.float32
    with pytest.raises(ValueError, match="photon_float"):
        photons_jax.photon_dtype("bfloat16")


def test_chain_refuses_tables_of_another_photon_level():
    """chain.charges refuses photon tables whose float or stride is not the level its config records."""
    geom, cfg, tabs, steps, pdg, cond = setup()
    chain._check_photon_tables(tabs, cfg)                               # the default tables, the default config
    if photons_jax.photon_dtype(None) == np.float32:
        pytest.skip("device float32: the default tables are float32 tables")
    with pytest.raises(ValueError, match="photon table"):
        chain._check_photon_tables(tabs, replace(cfg, photon_float="float32"))


def test_photon_stride_is_refused_without_the_library_stride(monkeypatch):
    """Approximation photon_substeps is fail-closed: without scint-fibre-fastsim's substep stride a table with
    photon_stride above 1 is refused (the library's stride is hidden when it has one)."""
    from scintfibrefastsim.response import arrivals_jax as lib
    monkeypatch.delattr(lib, "kernel_substeps", raising=False)
    geom, cfg, tabs, steps, pdg, cond = setup()
    with pytest.raises(RuntimeError, match="substep stride"):
        photons_jax.DeviceTable(next(iter(tabs.values())).L, photon_stride=4)


@pytest.mark.slow   # compiles both paths with the stride (CI shard time)
def test_photon_stride_two_stage_equals_resident():
    """Approximation photon_substeps: tables built with photon_stride=4 take 4 substeps as one in kernel A on both
    paths (the same charges, the same photon law within the quantisation)."""
    from scintfibrefastsim.response import arrivals_jax as lib
    if not hasattr(lib, "kernel_substeps"):
        pytest.skip("needs scint-fibre-fastsim with the substep stride")
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        geom, cfg, tabs, steps, pdg, cond = setup()
        tabs4 = {k: photons_jax.DeviceTable(v.L, photon_stride=4) for k, v in tabs.items()}
        assert all(t.stride == 4 for t in tabs4.values())
        a, na, ra = two_stage(geom, cfg, tabs4, steps, pdg, cond, 1 << 23)
        b, nb, rb = resident_path(geom, cfg, tabs4, steps, pdg, cond, 1 << 23)
        ref, nref, _ = two_stage(geom, cfg, tabs, steps, pdg, cond, 1 << 23)
    assert len(a["chan"]) > 50 and na == nb
    for k in ("chan", "time", "charge", "pe", "photon"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    np.testing.assert_array_equal(ra, rb)
    assert abs(na / nref - 1) < 0.1 + 5 / np.sqrt(nref)          # the same law within the quantisation
