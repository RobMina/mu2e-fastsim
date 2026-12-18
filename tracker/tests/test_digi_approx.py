"""Opt-in electronics approximations of digi_jax (TRKFASTSIM_APPROX): parsing and refusals, the exact default, an
approximation that cannot apply leaving the digis bit for bit, and the approximations running on dense straws with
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
    monkeypatch.setenv(DJ.APPROX_ENV, "volt_window=4")
    assert DJ.approx_key() == (("volt_window", 4),)
    for bad in ("nope=1", "volt_window=0", "sat_rebin=-1", "table_float=float64", "volt_window=x"):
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
    for level in ("volt_window=4096", "sat_rebin=1"):          # window wider than any bucket; the exact level
        approx(level)
        out = _digis(cond)
        assert all(np.array_equal(exact[k], out[k]) for k in exact), level


@pytest.mark.slow
@pytest.mark.parametrize("level", ["volt_window=8", "volt_window=2", "sat_rebin=2", "table_float=float16",
                                   "table_float=bfloat16", "volt_window=8,sat_rebin=2,table_float=float16"])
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
