"""Opt-in MU2EFS_PULSE_KERNEL=pallas: the electronics voltage sum of the run's own lanes through
hepsimkernels.device.pulses (interpreted, or Triton on CUDA) digitises as the default XLA form does (integer columns bit
for bit, float columns to rounding; float64), on clusters that overlap in time and large deposits."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
from trkfastsim import devfloat as df
from trkfastsim.digi import digi_jax as DJ
from test_digi import cond, _step, _steps   # noqa: F401 (fixture)

ROWS = ((1000, 1.0, 1000.0, 2e-3), (1000, 0.5, 1020.0, 4e-3), (1000, 0.3, 1060.0, 3e-3), (1100, 2.0, 1200.0, 5e-2),
        (1100, 0.2, 1210.0, 2e-3), (2000, 1.5, 900.0, 1e-3), (2000, 1.4, 905.0, 8e-2))

f64_only = pytest.mark.skipif(df.FLOAT != jnp.float64, reason="bit-identical only with the float64 sum")


def _digis(c, impl, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(DJ.pulses, "default_impl", lambda: impl)
        DJ._electronics_kernel.cache_clear()
        DJ._electronics_parts_cached.cache_clear()
        try:
            st = _steps([_step(c, us, b=b, t=t, eion=e) for us, b, t, e in ROWS], ev=[1, 1, 1, 1, 1, 2, 2])
            return DJ.digitize(st, 3, c, jax.random.key(11))
        finally:
            DJ._electronics_kernel.cache_clear()
            DJ._electronics_parts_cached.cache_clear()


def _same(a, b):
    """Integer columns bit for bit; float columns to rounding (the kernel sums the same terms in another order on
    some processors)."""
    assert set(a) == set(b)
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.dtype.kind == "f":
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-9, err_msg=k)
        else:
            np.testing.assert_array_equal(x, y, err_msg=k)


def test_default_is_xla(monkeypatch):
    monkeypatch.delenv("MU2EFS_PULSE_KERNEL", raising=False)
    assert DJ.pulses.default_impl() == "xla"


@f64_only
def test_interpreted_kernel_digitises_as_xla(cond, monkeypatch):
    ref = _digis(cond, "xla", monkeypatch)
    assert len(ref["ev"]) > 0
    _same(ref, _digis(cond, "interpret", monkeypatch))


@f64_only
@pytest.mark.skipif(not DJ.pulses.cuda_backend(), reason="Triton kernel needs an NVIDIA CUDA device")
def test_triton_kernel_digitises_as_xla(cond, monkeypatch):
    assert DJ.pulses.pallas_available(), DJ.pulses.provenance()
    _same(_digis(cond, "xla", monkeypatch), _digis(cond, "pallas", monkeypatch))
