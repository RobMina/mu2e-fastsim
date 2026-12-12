"""Whichever trkfastsim module a script imports first, the hep-simkernels modules read the MU2EFS_ settings.

hepsimkernels.settings fixes its variable prefix when it is first imported; trkfastsim/__init__ imports mu2efastsim
(which sets HEPSIMKERNELS_ENV_PREFIX=MU2EFS) before any trkfastsim module reaches the kernels. Each case runs in a
fresh process, because the prefix is fixed once per process.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _fresh(code, **env):
    e = {k: v for k, v in os.environ.items() if k not in ("HEPSIMKERNELS_ENV_PREFIX", "TRKFASTSIM_DEVICE_FLOAT")}
    e.update(env)
    e["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH", "")) if p)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=e)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


@pytest.mark.parametrize("module", ["trkfastsim.sim.steps_jax", "trkfastsim.digi.digi_jax",
                                    "trkfastsim.digi.digi_clusters_jax", "trkfastsim.digi.digi_resident",
                                    "trkfastsim.reco.hitreco_jax"])
def test_device_module_first_reads_mu2efs_settings(module):
    pytest.importorskip("jax")
    code = (f"import {module}; import hepsimkernels.settings as s; from hepsimkernels import precision as p; "
            "print(s.PREFIX, p.FLOAT.name)")
    assert _fresh(code, MU2EFS_DEVICE_FLOAT="float64", HEPSIMK_DEVICE_FLOAT="float32") == ["MU2EFS", "float64"]
