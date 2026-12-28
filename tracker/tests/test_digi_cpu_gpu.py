"""The same digis on the CPU and on a GPU, in each tracker device float (TRKFASTSIM_DEVICE_FLOAT=float64, and =core
with MU2EFS_DEVICE_FLOAT=float32).

float64: every integer word (event, straw, steps, TDC, TOT, ADC) is identical and the float columns agree to
roundoff. The backends' primitives still differ by a few ulps (transcendentals, sum order, the CPU's fused
multiply-adds), but every discrete decision is taken on float64 quantities: the cluster counts come from
hepsimkernels' backend-stable Poisson draws, and the response sums are formed in float64 from the float32 table
entries, so a decision flips only at a float64 roundoff of its boundary.
float32: equivalent, not identical. Times carry float32 roundoff, and Offline's crossing search stops at a 0.020 ns
step (wider than one TDC count), so a roundoff can move a crossing by one count. The same digis come out, and a
few words differ, by at most a few counts.

Each backend runs in its own process (JAX_PLATFORMS), so no kernel or condition array is shared between them."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

HERE = Path(__file__).resolve().parent
WORDS = ("ev", "sid", "step", "tdc", "tot", "adc")

_SCRIPT = r"""
import sys, numpy as np, jax
sys.path.insert(0, sys.argv[1])
from test_digi import _assemble, FIX, _step, _steps
from trkfastsim import devfloat as df
from trkfastsim.digi import digi_jax as DJ
c = _assemble(FIX)
rng = np.random.default_rng(23)
n, nev = 3000, 24
us = rng.integers(0, len(c.straw_mid), n)
rows = [_step(c, int(u), b=float(rng.uniform(0, 2.2)), zpos=float(rng.uniform(-400, 400)),
              t=float(rng.uniform(400, 1700)), eion=float(rng.lognormal(np.log(2e-3), 0.8)),
              ion=int(rng.uniform() < 0.05)) for u in us]
heavy = rng.choice(n, 40, replace=False)          # saturating deposits: the pooled saturation path
for i in heavy:
    rows[i]["eion"], rows[i]["ion"] = 0.04, 1
st = _steps(rows, ev=np.sort(rng.integers(0, nev, n)))
out = DJ.digitize(st, nev, c, jax.random.key(29))
np.savez(sys.argv[2], backend=jax.default_backend(), float=df.NAME, **out)
"""


def _gpu_platform():
    probe = subprocess.run([sys.executable, "-c", "import jax, json; print(json.dumps("
                            "[d.platform for d in jax.devices()]))"], capture_output=True, text=True,
                           env=dict(os.environ))
    platforms = json.loads(probe.stdout.strip().splitlines()[-1]) if probe.returncode == 0 else []
    return "cuda" if "gpu" in platforms else None


FLOATS = {"float64": {"TRKFASTSIM_DEVICE_FLOAT": "float64", "MU2EFS_DEVICE_FLOAT": "float64"},
          "float32": {"TRKFASTSIM_DEVICE_FLOAT": "core", "MU2EFS_DEVICE_FLOAT": "float32"}}


def _run(platform, out, name):
    env = dict(os.environ, JAX_PLATFORMS=platform, **FLOATS[name])
    done = subprocess.run([sys.executable, "-c", _SCRIPT, str(HERE), str(out)], env=env, capture_output=True,
                          text=True, cwd=HERE)
    assert done.returncode == 0, done.stderr[-4000:]
    return dict(np.load(out))


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(FLOATS))
def test_cpu_and_gpu_digis(tmp_path, name):
    platform = _gpu_platform()
    if platform is None:
        pytest.skip("needs a GPU backend next to the CPU")
    a, b = _run("cpu", tmp_path / "cpu.npz", name), _run(platform, tmp_path / "gpu.npz", name)
    assert str(a.pop("backend")) == "cpu" and str(b.pop("backend")) == "gpu"
    assert str(a.pop("float")) == name and str(b.pop("float")) == name
    assert a.keys() == b.keys()
    assert len(a["sid"]) > 1000
    if name == "float64":
        for k in WORDS:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        for k in sorted(set(a) - set(WORDS)):
            if a[k].dtype.kind == "f":
                np.testing.assert_allclose(a[k], b[k], rtol=1e-12, atol=1e-9, err_msg=k)
            else:
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        return
    # float32: the same digis; a word differs in few of them and by a few counts
    for k in ("ev", "sid", "step"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    differ = np.zeros(len(a["sid"]), bool)
    for k in ("tdc", "tot", "adc"):
        d = np.abs(a[k].astype(np.int64) - b[k].astype(np.int64)).reshape(len(differ), -1)
        assert d.max(initial=0) <= 3, (k, d.max())
        differ |= d.max(1) > 0
    assert differ.mean() <= 5e-3, differ.mean()
