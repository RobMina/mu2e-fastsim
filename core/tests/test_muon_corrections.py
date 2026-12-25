"""muon_corrections: the opt-in switch of the muon dE/dx corrections (off by default; JAX only when on)."""
import importlib

import numpy as np
import pytest

from mu2efastsim import muon_corrections as MUC


def test_off_by_default_and_env_switch(monkeypatch):
    monkeypatch.delenv("MU2EFS_MUON_CORRECTIONS", raising=False)
    try:
        assert importlib.reload(MUC).ON is False
        assert MUC.flag() is False and MUC.plan(object()) is None and MUC.stacked([object()]) is None
        monkeypatch.setenv("MU2EFS_MUON_CORRECTIONS", "1")
        assert importlib.reload(MUC).ON is True and MUC.flag() is True
    finally:
        monkeypatch.delenv("MU2EFS_MUON_CORRECTIONS", raising=False)
        importlib.reload(MUC)
    assert MUC.ON is False


def test_require_fails_closed_only_when_on(monkeypatch):
    def plain(x):
        return x

    def corrected(x, corrections=False):
        return x
    assert MUC.supports(corrected) and not MUC.supports(plain)
    MUC.require(plain, "a stage")          # off: nothing to apply
    monkeypatch.setattr(MUC, "ON", True)
    MUC.require(corrected, "a stage")
    with pytest.raises(NotImplementedError, match="a stage"):
        MUC.require(plain, "a stage")


def test_plans_when_on(monkeypatch):
    pytest.importorskip("jax")
    from hepsimkernels import mucorr_jax
    from mu2efastsim import materials
    monkeypatch.setattr(MUC, "ON", True)
    pl = MUC.plan(materials.ALUMINIUM)
    ref = mucorr_jax.plan(materials.ALUMINIUM)
    assert all(np.array_equal(a, b) for a, b in zip(pl, ref))
    st = MUC.stacked([materials.ALUMINIUM, materials.POLYSTYRENE])
    assert all(np.shape(a)[0] == 2 for a in st)
