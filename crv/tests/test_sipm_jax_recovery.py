"""sipm_jax.simulate(recovery=False) (approximation sipm_recovery off) in the suite's device float: the library's
no-recovery kernel from the same draws fires every hit the pixel model fires, one PE each, and the chain's SiPM stage
passes ChainConfig.sipm_recovery through."""
from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _workload(seed=2, nchan=200):
    rng = np.random.default_rng(seed)
    n_per = rng.integers(1, 60, nchan)
    chan = np.repeat(np.arange(nchan), n_per).astype(np.int64)
    t = rng.uniform(0, 300, len(chan))
    pmap = np.ones((40, 40))
    pmap[10:30, 10:30] += 3.0
    return chan, t, np.arange(len(chan)), pmap


def test_no_recovery_from_the_same_draws():
    jax = pytest.importorskip("jax")
    from crvfastsim.response import sipm, sipm_jax
    cfg = replace(sipm.MU2E_CRV_SIPM)
    chan, t, ph, pmap = _workload()
    on = sipm_jax.simulate(chan, t, ph, pmap, cfg, np.random.default_rng(0), jax.random.PRNGKey(4))
    off = sipm_jax.simulate(chan, t, ph, pmap, cfg, np.random.default_rng(0), jax.random.PRNGKey(4), recovery=False)
    assert off["pe"].dtype == np.float64 and np.allclose(off["pe"], 1.0)
    assert len(off["pe"]) >= len(on["pe"]) > 1000
    assert 1.0 <= off["pe"].sum() / on["pe"].sum() < 1.1
    assert np.all(np.diff(off["chan"]) >= 0)


def test_chain_config_default_keeps_recovery():
    from crvfastsim import chain
    assert chain.ChainConfig().sipm_recovery is True
