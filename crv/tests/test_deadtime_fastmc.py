"""Fast MC deadtime driver: stock mixing law, donor overlay, event timing, cluster table, ladder pairing."""
import numpy as np
import pytest

from crvfastsim.deadtime import fastmc as M


def _pool(stream, lengths, rng, t0=500.0):
    first = np.r_[0, np.cumsum(lengths)]
    n = int(first[-1])
    steps = {k: rng.random(n) for k in M.CRV_FIELDS}
    steps["bar"] = np.arange(n, dtype=np.int64)
    steps["t0"] = t0 + np.arange(n, dtype=float)
    steps["pdg"] = np.full(n, 22, np.int64)
    return M.Pool(f"{stream}_p", stream, steps, first)


def test_stock_rates_and_intensity():
    law = M.StockLaw()
    r = law.rates()
    assert r["NeutralsFlash"] == pytest.approx(0.66796258 * 0.000229256568610944, rel=1e-6)
    assert r["MuStopPileup"] == pytest.approx(0.00434661193223865 * 0.000358368658965344 * 0.0218192285 * 1000,
                                              rel=1e-6)
    rng = np.random.default_rng(1)
    x = law.intensity(rng, 200000)
    assert x.max() <= law.cut_max and x.min() >= 0
    # beam-primary weighting: x f(x) is lognormal with mu + s^2 (uncut mean extended_mean / SDF); cutMax truncates it
    from scipy.special import ndtr
    s = np.sqrt(-np.log(law.sdf))

    def truncated_mean(mu):
        c = np.log(law.cut_max)
        return np.exp(mu + s * s / 2) * ndtr((c - mu - s * s) / s) / ndtr((c - mu) / s)
    mu0 = np.log(law.extended_mean) - s * s / 2
    assert truncated_mean(mu0 + s * s) < law.extended_mean / law.sdf
    assert x.mean() == pytest.approx(truncated_mean(mu0 + s * s), rel=0.01)
    y = law.intensity(rng, 200000, beam_primary=False)
    assert y.mean() == pytest.approx(truncated_mean(mu0), rel=0.01)


@pytest.mark.parametrize("mode", ["randomReplace", "sequential"])
def test_draw_overlays_whole_donor_events(mode):
    rng = np.random.default_rng(2)
    pools = {s: [_pool(s, rng.integers(0, 4, 50), rng), _pool(s, rng.integers(0, 3, 30), rng)] for s in M.STREAMS}
    law = M.StockLaw(extended_mean=2e5, cut_max=2e6)
    steps, inten, mult, cur = M.draw(pools, 25, rng, law, M.Approximations(pool_mode=mode))
    assert len(inten) == 25 and mult.shape == (25, 4)
    assert np.all(np.diff(steps["event"]) >= 0) and steps["event"].max() < 25
    for k in (*M.CRV_FIELDS, "pdg", "run", "subrun"):
        assert len(steps[k]) == len(steps["event"])
    # each donor contributes all its steps: bars (unique per pool) appear in whole donor blocks
    assert set(cur) == (set(M.STREAMS) if mode == "sequential" else set())


def test_event_timing_matches_stock_marker():
    rng = np.random.default_rng(3)
    t = M.event_timing(1000, rng, phase0=-0.3)
    assert np.all((t.mc_pbtime <= -200.0) & (t.mc_pbtime > -225.0))
    ph = t.mc_pbtime + 200.0
    assert np.allclose(ph[:5], [-7.5, -12.5, -17.5, -22.5, -2.5])     # -0.3 tick, then -5 ns per bunch, wrapped
    assert set(np.unique(t.event_length)) <= {1675.0, 1700.0}
    assert np.std(t.reco_pbtime - t.mc_pbtime) == pytest.approx(0.5, rel=0.1)


class _Geom:
    layer = np.array([0, 1, 2, 3, 0, 1])


def test_coinc_table_member_sums():
    out = dict(cl_event=np.array([0, 2]), cl_type=np.array([1, 5]), cl_pe=np.array([60.0, 30.0]),
               cl_start=np.array([500.0, 900.0]), cl_end=np.array([520.0, 905.0]), cl_avgtime=np.array([510., 902.]),
               cl_pos=np.zeros((2, 3)), mem_cl=np.array([0, 0, 0, 1, 1]), mem_idx=np.array([0, 1, 2, 0, 1]),
               mem_event=np.array([0, 0, 0, 2, 2]),
               pulses=dict(ev=np.array([0, 0, 0, 2, 2, 2]), idx=np.array([0, 1, 2, 0, 1, 2]),
                           bar=np.array([0, 1, 1, 4, 5, 5]), sipm=np.array([0, 1, 0, 2, 3, 3]),
                           pe=np.array([10., 20., 30., 12., 18., 99.])))
    c = M.coinc_table([out], _Geom())
    assert c["nhits"].tolist() == [3, 2]
    assert c["nlayers"].tolist() == [2, 2]
    assert c["pe_layer"][0].tolist() == [10., 50., 0., 0.]
    assert c["pe_side"][0].tolist() == [10., 0., 30., 20., 0., 0., 0., 0.]     # layer * 2 + sipm % 2
    assert c["bar"].tolist() == [0, 4]
    assert c["tend"].tolist() == [520., 905.]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ladder_pairing_counts_each_bunch_m_times(dtype, monkeypatch):
    class SM:
        names = ["U"]

        def __init__(self, counters):
            pass

        def annotate(self, c, frame):
            c["sector"] = np.zeros(len(c["ev"]), np.int64)
            c["k"] = np.full(len(c["ev"]), 4)
            return c
    monkeypatch.setattr(M, "SectorMap", SM)
    n = 4
    coinc = dict(ev=np.array([0]), time=np.array([1000.0]), tstart=np.array([995.0]), tend=np.array([1010.0]),
                 pe=np.array([300.0]), nhits=np.array([8]), pe_layer=np.full((1, 4), 75.0),
                 pe_side=np.full((1, 8), 37.5), stype=np.array([5]), pos=np.zeros((1, 3)))
    lad, names, _ = M.deadtime_ladder(coinc, n, np.array([1100.0]), np.random.default_rng(0), "x",
                                      M.Approximations(tracks_per_bunch=3), dtype=dtype)
    assert lad["standard"]["total"] == pytest.approx(1 / n)          # one of four bunches vetoed, every pairing
    assert lad["standard"]["n"] == n * 3


@pytest.mark.parametrize("name", ["float32", "float64"])
def test_cli_precision_follows_mu2efs_env(name):
    """fastmc's report precision is the device precision MU2EFS_DEVICE_FLOAT asks for (fresh process: the setting
    is read once, at the first import of the precision module)."""
    pytest.importorskip("jax")      # the device precision module needs JAX
    import os
    import subprocess
    import sys
    env = {**os.environ, "MU2EFS_DEVICE_FLOAT": name}
    env.pop("HEPSIMK_DEVICE_FLOAT", None)
    code = "from crvfastsim.deadtime import fastmc; print(fastmc._precision().NAME)"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == name


def test_empirical_intensity_resamples_the_given_values():
    law = M.StockLaw(empirical=(10, 20, 30))
    x = law.intensity(np.random.default_rng(1), 3000)
    assert set(np.unique(x).tolist()) == {10, 20, 30} and x.dtype == np.int64
    assert x.mean() == pytest.approx(20, rel=0.03)
