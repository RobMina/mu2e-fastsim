"""Tabulated coincidence surrogate (crvfastsim.deadtime.surrogate; OPTDT A8): on a synthetic layout where every
four-layer deposit makes one coincidence a fixed delay later and single-layer noise makes none, the library learns
the delay, and its response reproduces each microbunch's coincidences (count, unit, time to a bin, records)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from crvfastsim.deadtime import surrogate as S          # noqa: E402

DELAY = 40.0
# 2 sectors x 2 modules x 4 layers x 2 counters: bar = ((sector * 2 + module) * 4 + layer) * 2 + counter
SECTOR, MODULE, LAYER = (np.repeat(np.arange(n), r) for n, r in ((2, 16), (4, 8), (16, 2)))
MODULE, LAYER = MODULE % 2, LAYER % 4
K = np.array([3, 4])


def _units():
    return S.Units(SECTOR, MODULE, LAYER, K)


def _sample(n, seed, tracks=3, noise=6, aligned=False):
    """Steps of n microbunches: per microbunch `tracks` tracks (a deposit in each layer of one unit at one time) and
    `noise` single-layer deposits; the exact coincidences: one per track, DELAY after it (reco frame). aligned: the
    tracks' deposits inside one 25 ns bin (none straddles a bin edge)."""
    rng = np.random.default_rng(seed)
    ev, bar, t0, ed, cev, cbar, ct, unit_t = [], [], [], [], [], [], [], []
    timing = SimpleNamespace(mc_pbtime=rng.uniform(0, 100, n), reco_pbtime=rng.uniform(0, 10, n))
    for e in range(n):
        for _ in range(tracks):
            s, m = rng.integers(0, 2), rng.integers(0, 2)
            t = 25.0 * rng.integers(10, 52) + 10.0 if aligned else rng.uniform(250, 1300)
            bars = ((s * 2 + m) * 4 + np.arange(4)) * 2 + rng.integers(0, 2)
            ev += [e] * 4
            bar += list(bars)
            t0 += list(t + rng.uniform(0, 2, 4) - timing.mc_pbtime[e])
            ed += list(rng.uniform(2, 6, 4))
            cev.append(e)
            cbar.append(bars[0])
            ct.append(t + DELAY - timing.reco_pbtime[e])
        for _ in range(noise):
            ev.append(e)
            bar.append(rng.integers(0, 32))
            t0.append(rng.uniform(250, 1300) - timing.mc_pbtime[e])
            ed.append(rng.uniform(0.6, 1.5))
    o = np.argsort(ev, kind="stable")
    steps = dict(event=np.asarray(ev)[o], bar=np.asarray(bar)[o], t0=np.asarray(t0)[o], edep=np.asarray(ed)[o])
    m = len(cev)
    coinc = dict(ev=np.asarray(cev), bar=np.asarray(cbar), time=np.asarray(ct) + 5, tstart=np.asarray(ct),
                 tend=np.asarray(ct) + 10, pe=rng.uniform(30, 90, m), stype=np.zeros(m, np.int64),
                 nhits=np.full(m, 8), nlayers=np.full(m, 4), pe_layer=rng.uniform(5, 20, (m, 4)),
                 pe_side=rng.uniform(2, 10, (m, 8)), pos=rng.normal(size=(m, 3)))
    return steps, timing, coinc


def test_units():
    u = _units()
    assert u.n == 4 and u.n_layers == 4
    np.testing.assert_array_equal(u.unit, np.repeat(np.arange(4), 8))
    np.testing.assert_array_equal(u.k, [3, 3, 4, 4])


def test_library_learns_the_delay_and_reproduces_the_coincidences():
    units = _units()
    col = S.Collector(units)
    for seed in range(3):                         # three batches
        steps, timing, coinc = _sample(40, seed)
        col.add(steps, timing, coinc)
    lib = col.build()
    cfg = S.SurrogateConfig(**__import__("json").loads(str(lib["config"])))
    assert abs(cfg.delay_ns - DELAY) <= cfg.bin_ns
    assert lib["n_coinc"] == 360 and lib["unexplained"] < 0.02
    steps, timing, coinc = _sample(50, 11)
    out = S.apply(steps, timing, lib, units, np.random.default_rng(0))
    n_ref = np.bincount(coinc["ev"], minlength=50)
    n_out = np.bincount(out["ev"], minlength=50)
    # a track whose deposits straddle a bin edge, or share a cell with noise or another track, can draw another
    # outcome: the counts agree to that
    assert abs(int(n_out.sum()) - int(n_ref.sum())) <= 0.08 * n_ref.sum()
    assert np.mean(n_out == n_ref) > 0.75
    # each surrogate coincidence lies within two bins of an exact one of its microbunch and unit
    ref_u = units.unit[coinc["bar"]]
    out_u = units.unit[out["bar"]]
    for e, u, t in zip(out["ev"], out_u, out["tstart"]):
        d = np.abs(coinc["tstart"][(coinc["ev"] == e) & (ref_u == u)] - t)
        assert len(d) and d.min() <= 2 * cfg.bin_ns
    assert set(out) >= {"ev", "time", "tstart", "tend", "pe", "nhits", "nlayers", "pe_layer", "pe_side", "pos",
                        "stype", "bar"}
    assert out["pe_layer"].shape == (len(out["ev"]), 4) and out["pe_side"].shape == (len(out["ev"]), 8)


def test_noise_alone_makes_no_coincidences():
    units = _units()
    col = S.Collector(units)
    steps, timing, coinc = _sample(60, 1, aligned=True)    # no straddling track shares a key with noise
    col.add(steps, timing, coinc)
    lib = col.build()
    steps, timing, _ = _sample(30, 2, tracks=0, noise=10)
    out = S.apply(steps, timing, lib, units, np.random.default_rng(1))
    assert len(out["ev"]) == 0


def test_training_needs_the_first_bar():
    col = S.Collector(_units())
    steps, timing, coinc = _sample(5, 0)
    coinc["bar"] = np.full(len(coinc["bar"]), -1)
    with pytest.raises(ValueError, match="host finder"):
        col.add(steps, timing, coinc)
