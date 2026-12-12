"""calofastsim.digi_device imported first in a fresh process: the hep-simkernels modules read the MU2EFS_ settings
(it imports mu2efastsim before the kernels fix their variable prefix, which happens once per process)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_digi_device_first_reads_mu2efs_settings():
    e = {k: v for k, v in os.environ.items() if k != "HEPSIMKERNELS_ENV_PREFIX"}
    e.update(MU2EFS_DEVICE_FLOAT="float64", HEPSIMK_DEVICE_FLOAT="float32")
    e["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH", "")) if p)
    code = "import calofastsim.digi_device, hepsimkernels.settings as s; print(s.PREFIX, s.get('DEVICE_FLOAT'))"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=e)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["MU2EFS", "float64"]
