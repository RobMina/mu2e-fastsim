"""trigger.device modules imported first in a fresh process: the hep-simkernels modules read the MU2EFS_ settings
(trigger/device/__init__ imports mu2efastsim before the kernels fix their variable prefix)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("module", ["trigger.device.digis", "trigger.device.hits"])
def test_trigger_module_first_reads_mu2efs_settings(module):
    pytest.importorskip("jax")
    e = {k: v for k, v in os.environ.items() if k != "HEPSIMKERNELS_ENV_PREFIX"}
    e.update(MU2EFS_DEVICE_FLOAT="float64", HEPSIMK_DEVICE_FLOAT="float32")
    e["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH", "")) if p)
    code = (f"import {module}; import hepsimkernels.settings as s; from hepsimkernels import precision as p; "
            "print(s.PREFIX, p.FLOAT.name)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=e, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["MU2EFS", "float64"]
