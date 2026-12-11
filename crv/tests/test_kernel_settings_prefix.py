"""Whichever crvfastsim module a script imports first, the hep-simkernels modules read the MU2EFS_ settings.

hepsimkernels.settings fixes its variable prefix when it is first imported; crvfastsim/__init__ imports mu2efastsim
(which sets HEPSIMKERNELS_ENV_PREFIX=MU2EFS) before any crvfastsim module reaches the kernels. Each case runs in a
fresh process, because the prefix is fixed once per process.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _fresh(code, **env):
    e = {k: v for k, v in os.environ.items() if k != "HEPSIMKERNELS_ENV_PREFIX"}
    e.update(env)
    e["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH", "")) if p)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=e)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_capacity_first_keeps_the_mu2efs_prefix():
    assert _fresh("import crvfastsim.capacity, hepsimkernels.settings as s; print(s.PREFIX)") == ["MU2EFS"]


@pytest.mark.parametrize("module", ["crvfastsim.response.sipm_jax", "crvfastsim.reco.coinc_jax",
                                    "crvfastsim.reco.chain_jax", "crvfastsim.reco.cli"])
def test_device_module_first_reads_mu2efs_device_float(module):
    pytest.importorskip("jax")
    code = f"import {module}; from hepsimkernels import precision as p; print(p.FLOAT.name)"
    assert _fresh(code, MU2EFS_DEVICE_FLOAT="float64", HEPSIMK_DEVICE_FLOAT="float32") == ["float64"]
    assert _fresh(code, MU2EFS_DEVICE_FLOAT="float32", HEPSIMK_DEVICE_FLOAT="float64") == ["float32"]
