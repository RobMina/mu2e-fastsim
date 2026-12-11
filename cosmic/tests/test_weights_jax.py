"""cosmicfastsim.weights_jax is hepsimkernels.variance_reduction_jax (tested there against the reference in both
dtypes); here: the alias, and the float32 device path under mu2e-fastsim's own setting (MU2EFS_DEVICE_FLOAT) in a
subprocess."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from scipy import stats                                                    # noqa: E402

from hepsimkernels import materials as M                                   # noqa: E402
from hepsimkernels import variance_reduction_jax as VJ                     # noqa: E402

from cosmicfastsim import split as SP                                      # noqa: E402
from cosmicfastsim import weights as W                                     # noqa: E402
from cosmicfastsim import weights_jax as WJ                                # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CUT = SP.SOFT_KILL_KE


def test_weights_jax_is_the_library():
    assert WJ is VJ
    for name in ("draw", "copy_rule", "split_samples", "Reservoir", "reservoir", "reservoir_update", "reservoir_emit",
                 "reservoir_flush", "stripped_weights"):
        assert hasattr(WJ, name), name


FLOAT32 = r'''
import numpy as np, jax, jax.numpy as jnp
import cosmicfastsim
from hepsimkernels import precision as dprec, materials as M, musecondaries_jax as SJ
from cosmicfastsim import weights_jax as WJ
assert dprec.SINGLE
tab = SJ.table([M.COPPER], 80.0)
n, nmax = 400, 100
f32 = lambda a: jnp.asarray(a, jnp.float32)
d = jax.jit(WJ.split_samples, static_argnums=(2, 8))(jax.random.PRNGKey(0), tab, 0, f32(np.full(n, 5e3)),
    jnp.zeros(n, int), f32(np.tile([0.0, 0.0, 1.0], (n, 1))), jnp.full(n, nmax), f32(np.zeros(n)), nmax)
for k in ("ke", "dir", "weight", "transfer"):
    assert d[k].dtype == np.float32, (k, d[k].dtype)
res = WJ.reservoir(n, jnp.float32)
res = WJ.reservoir_update(res, jax.random.PRNGKey(1), f32(np.full((n, 3), 0.1)), f32(np.full(n, 5e3)),
                          f32(np.tile([0.0, 0.0, 1.0], (n, 1))), f32(np.zeros((n, 3))), f32(np.ones(n)), f32(np.zeros(n)),
                          jnp.ones(n, bool), jnp.zeros(n, jnp.int32))
e = WJ.reservoir_emit(jax.random.PRNGKey(2), tab, res, 2)
assert e["ke"].dtype == np.float32 and bool(jnp.all(jnp.isfinite(e["dir"])))
np.savez(OUT, ke=np.asarray(d["ke"])[np.asarray(d["keep"])])
print("ok")
'''


def test_float32_mode(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "MU2EFS_DEVICE_FLOAT"}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "cosmic"), str(ROOT / "core"), env.get("PYTHONPATH", "")])
    out = tmp_path / "f32.npz"
    r = subprocess.run([sys.executable, "-c", f"OUT = {str(out)!r}\n" + FLOAT32], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
    ke = np.load(out)["ke"]
    ref = W.draw(np.random.default_rng(0), M.COPPER, 0, 5e3, [0, 0, 1.0], ke.size, CUT)[1][:, 0]
    assert stats.ks_2samp(ke, ref).pvalue > 1e-3
