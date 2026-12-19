"""runchain.prepare on the device path (jax=True) seals a context that holds device optical tables, in both floats.

The device tables carry their float as a NumPy dtype object (DeviceTable.dtype), which the context audit
(hepsimlib.library.fingerprint) must accept: the CPU-only prepared-context tests never build device tables, so a
fingerprint that rejects dtype objects broke runchain, runchain_bench and e2e_bench on the GPU unseen. Tiny synthetic
table, CPU JAX, no assets.
"""
from functools import lru_cache

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from test_e2e_bench import R, pipeline  # noqa: E402,F401  (fixture)


@pytest.mark.parametrize("name", ["float32", "float64"])
def test_prepare_seals_device_tables_in_both_floats(pipeline, monkeypatch, name):  # noqa: F811
    from crvfastsim.reco import waveform as WF
    from crvfastsim.response import bench, photons_jax
    from mu2efastsim import precision as dprec

    @lru_cache(maxsize=4)
    def template(*args):
        return np.array([0., 1., 0.])

    L = bench.synthetic_table(np.random.default_rng(1), prob=0.0015)
    monkeypatch.setattr(WF, "single_pe_template", template)
    monkeypatch.setattr(R.PH, "_TABLE_PROP", {})
    monkeypatch.setattr(R.PH, "load_tables", lambda response, directory=None: {"6000_0": L})

    def propagation(table):   # the flat synthetic table has no attenuation slope to fit; any fixed pair will do
        R.PH._TABLE_PROP[(table.name, table.half_length)] = (0.006, 4000.0)
        return R.PH._TABLE_PROP[(table.name, table.half_length)]

    monkeypatch.setattr(R.PH, "table_propagation", propagation)
    # DeviceTable reads dprec.FLOAT when it is built; the import-time flags (SINGLE, NAME, ...) keep the session's
    # values, which this test does not use.
    monkeypatch.setattr(dprec, "FLOAT", np.dtype(name))

    ctx = R.prepare(library=pipeline["library"], calib="nominal", gdml=pipeline["gdml"], jax=True)

    table = ctx.payload["tabs"]["6000_0"]
    assert isinstance(table, photons_jax.DeviceTable)
    assert table.dtype == np.dtype(name)
    assert isinstance(ctx.fingerprint, str) and len(ctx.fingerprint) == 64
    ctx.audit()   # re-fingerprints the payload, device tables included
    # a second context: same configuration (JAX arrays are fingerprinted by identity, so its digest differs)
    again = R.prepare(library=pipeline["library"], calib="nominal", gdml=pipeline["gdml"], jax=True)
    assert again.signature == ctx.signature
    again.audit()
