"""Opt-in electronics approximations of digi_jax (TRKFASTSIM_APPROX): parsing and refusals, the exact default, an
approximation that cannot apply leaving the digis bit for bit (a window covering the pile: integer columns bit
for bit, float columns to rounding), and the approximations running on dense straws with
digis close to the exact ones. Both device floats are covered through the module's own float (df.FLOAT)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
from trkfastsim.digi import digi_jax as DJ
from test_digi import cond, _step, _steps   # noqa: F401  (cond is a fixture)


def _clear():
    DJ._electronics_kernel.cache_clear()
    DJ._electronics_parts_cached.cache_clear()


@pytest.fixture
def approx(monkeypatch):
    def set_(value):
        monkeypatch.setenv(DJ.APPROX_ENV, value)
        _clear()
    yield set_
    monkeypatch.delenv(DJ.APPROX_ENV, raising=False)
    _clear()


def test_approx_key(monkeypatch):
    monkeypatch.delenv(DJ.APPROX_ENV, raising=False)
    assert DJ.approx_key() == ()
    assert DJ.approx_key("sat_rebin=1") == ()                       # the exact level
    assert DJ.approx_key("volt_window=8, table_float=float16") == (("table_float", "float16"), ("volt_window", 8))
    assert DJ.approx_key({"sat_rebin": "2"}) == (("sat_rebin", 2),)
    assert DJ.approx_key("fine_tol=0.020,fine_iters=10") == ()        # the exact levels
    assert DJ.approx_key("fine_tol=0.1,fine_iters=3") == (("fine_iters", 3), ("fine_tol", 0.1))
    monkeypatch.setenv(DJ.APPROX_ENV, "volt_window=4")
    assert DJ.approx_key() == (("volt_window", 4),)
    for bad in ("nope=1", "volt_window=0", "sat_rebin=-1", "table_float=float64", "volt_window=x", "fine_tol=0",
                "fine_iters=0"):
        with pytest.raises(ValueError):
            DJ.approx_key(bad)


def _dense(c, n=10, us=1000, spacing=8.0):
    """One straw with n chords spaced in time (a pile of a few hundred clusters, below MAX_ROW_CLUSTERS, on one end)
    plus a quiet straw."""
    rows = [_step(c, us, b=0.5 + 0.05 * i, t=900.0 + spacing * i) for i in range(n)]
    rows.append(_step(c, us + 7, t=1100.0))
    return _steps(rows)


def _digis(c, seed=5):
    return DJ.digitize(_dense(c), 1, c, jax.random.key(seed))


@pytest.mark.slow
def test_default_and_inapplicable_levels_are_exact(cond, approx):
    approx("")
    exact = _digis(cond)
    # a window wider than any bucket; a window that covers every contributing cluster of this pile; the exact level
    for level in ("volt_window=4096", "volt_window=64", "sat_rebin=1"):
        approx(level)
        out = _digis(cond)
        for k in exact:
            if level == "volt_window=64" and exact[k].dtype.kind == "f":   # same clusters, another reduction order
                np.testing.assert_allclose(out[k], exact[k], rtol=1e-6, atol=1e-6, err_msg=f"{level} {k}")
            else:
                assert np.array_equal(exact[k], out[k]), (level, k)


@pytest.mark.slow
@pytest.mark.parametrize("level", ["sat_rebin=2", "table_float=float16", "table_float=bfloat16", "fine_tol=0.1",
                                   "fine_iters=3", "sat_rebin=2,table_float=float16,fine_tol=0.1"])
def test_levels_run_and_stay_close(cond, approx, level):
    approx("")
    exact = _digis(cond)
    approx(level)
    out = _digis(cond)
    assert set(out) == set(exact)
    n_exact, n_out = len(exact["ev"]), len(out["ev"])
    assert n_exact > 0 and abs(n_out - n_exact) <= max(1, n_exact // 5), (level, n_exact, n_out)
    if n_out == n_exact:   # threshold crossings move by a bounded number of TDC counts on these piles
        assert np.max(np.abs(out["tdc"].astype(np.int64) - exact["tdc"].astype(np.int64))) < 200, level
    if "table_float" in level:   # half-precision tables change the response values: the level is applied
        assert n_out != n_exact or any(not np.array_equal(out[k], exact[k]) for k in exact), level


@pytest.mark.slow
@pytest.mark.parametrize("window", [2, 8, 32])
def test_narrow_volt_windows_run(cond, approx, window):
    """Windows narrower than the pile drop the older clusters' tails from the threshold sums: the crossings move
    (by hundreds of TDC counts at 16 clusters or fewer on this pile, the fidelity cost of the level), the digi count
    and the fixed output shape stay."""
    approx("")
    exact = _digis(cond)
    approx(f"volt_window={window}")
    out = _digis(cond)
    assert set(out) == set(exact) and len(out["ev"]) == len(exact["ev"]) > 0
    assert all(out[k].shape == exact[k].shape and out[k].dtype == exact[k].dtype for k in exact)
    assert np.all(out["tdc"] > 0)
    if window <= 8:   # the window drops contributing clusters of this pile: the crossings move
        assert not np.array_equal(out["tdc"], exact["tdc"]), window


def test_kernel_cache_follows_the_level(cond, monkeypatch):
    """The electronics kernel cache keys on the approximation level: a level set in TRKFASTSIM_APPROX after a kernel
    was built gives another kernel (no cache_clear needed), and the explicit approx= and the environment agree."""
    _clear()
    monkeypatch.setenv(DJ.APPROX_ENV, "table_float=float16")
    approx = DJ._electronics_kernel(cond, 4, 4, 1)
    monkeypatch.delenv(DJ.APPROX_ENV)
    exact = DJ._electronics_kernel(cond, 4, 4, 1)
    assert approx is not exact
    assert DJ._electronics_kernel(cond, 4, 4, 1, approx="table_float=float16") is approx
    assert DJ._electronics_kernel(cond, 4, 4, 1, approx="") is exact
    _clear()
