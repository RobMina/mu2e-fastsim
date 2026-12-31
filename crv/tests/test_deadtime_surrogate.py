"""Tabulated coincidence surrogate (crvfastsim.deadtime.surrogate): on a synthetic layout where every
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
TYPES = np.array([5, 7])                  # one sector type per sector (numbered 0, 1 in the Units)


def _units():
    return S.Units(SECTOR, MODULE, LAYER, K, TYPES)


def _sample(n, seed, tracks=3, noise=6, aligned=False, span=(250, 1300), window=None, busy=None, per_sector=None,
            busy_sector=None):
    """Steps of n microbunches: per microbunch `tracks` tracks (a deposit in each layer of one unit at one time; a
    tuple: the count drawn from it per microbunch) and `noise` single-layer deposits; the exact coincidences: one per
    track, DELAY after it (reco frame). aligned: the tracks' deposits inside one 25 ns bin (none straddles a bin
    edge). span: the tracks' times; window: only tracks inside it make a coincidence (a readout window). busy: in a
    microbunch with at least this many tracks each track makes two more coincidences, 10 and 20 ns after its first
    (a response that depends on the activity around a cell, not on its own deposits). per_sector: instead of
    `tracks`, each sector's track count drawn from it; busy_sector: a track whose own sector holds at least this many
    tracks makes the two more coincidences (a burst in one sector of a microbunch)."""
    rng = np.random.default_rng(seed)
    ev, bar, t0, ed, cev, cbar, ct, unit_t = [], [], [], [], [], [], [], []
    timing = SimpleNamespace(mc_pbtime=rng.uniform(0, 100, n), reco_pbtime=rng.uniform(0, 10, n))
    for e in range(n):
        if per_sector is not None:
            secs = [s for s in (0, 1) for _ in range(int(rng.choice(per_sector)))]
            nt = len(secs)
        else:
            secs, nt = None, (int(rng.choice(tracks)) if np.ndim(tracks) else tracks)
        trk = []
        for i in range(nt):
            s = rng.integers(0, 2) if secs is None else secs[i]
            m = rng.integers(0, 2)
            t = 25.0 * rng.integers(10, 52) + 10.0 if aligned else rng.uniform(*span)
            bars = ((s * 2 + m) * 4 + np.arange(4)) * 2 + rng.integers(0, 2)
            ev += [e] * 4
            bar += list(bars)
            t0 += list(t + rng.uniform(0, 2, 4) - timing.mc_pbtime[e])
            ed += list(rng.uniform(2, 6, 4))
            trk.append((int(s), t, bars))
        in_sector = np.bincount(np.asarray([x[0] for x in trk], np.int64), minlength=2)
        for s, t, bars in trk:
            if window is not None and not window[0] <= t <= window[1]:
                continue
            hot = (busy is not None and nt >= busy) or (busy_sector is not None and in_sector[s] >= busy_sector)
            for extra in ((0.0, 10.0, 20.0) if hot else (0.0,)):
                cev.append(e)
                cbar.append(bars[0])
                ct.append(t + DELAY + extra - timing.reco_pbtime[e])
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
    np.testing.assert_array_equal(u.atype, [0, 0, 1, 1])
    assert u.n_atypes == 2
    plain = S.Units(SECTOR, MODULE, LAYER, K)             # without sector types: one activity group
    assert plain.n_atypes == 1 and not plain.atype.any()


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


def test_zones_of_the_readout_window():
    cfg = S.SurrogateConfig(window=(400.0, 1200.0), edge_ns=50.0)       # start bin 16, end bin 48, 2 bins per edge
    zones = S._zone(np.array([0, 13, 14, 16, 18, 19, 40, 45, 46, 48, 50, 51, 67]), cfg)
    np.testing.assert_array_equal(zones, [0, 0, 1, 3, 5, 6, 6, 6, 7, 9, 11, 12, 12])
    assert S._nzones(cfg) == 13 and S._nzones(S.SurrogateConfig()) == 1
    assert not S._zone(np.arange(68), S.SurrogateConfig()).any()


def test_time_slices_cut_the_window_inside():
    cfg = S.SurrogateConfig(window=(400.0, 1200.0), edge_ns=50.0, slice_ns=200.0)   # inside: bins 19-45, 8 per slice
    zones = S._zone(np.array([0, 13, 14, 16, 18, 19, 26, 27, 42, 43, 45, 46, 48, 50, 51, 67]), cfg)
    np.testing.assert_array_equal(zones, [0, 0, 1, 3, 5, 6, 6, 7, 8, 9, 9, 10, 12, 14, 15, 15])
    assert S._nzones(cfg) == 16
    flat = S.SurrogateConfig(slice_ns=200.0)                                       # no window: the whole period
    np.testing.assert_array_equal(S._zone(np.array([0, 7, 8, 63, 64, 67]), flat), [0, 0, 1, 7, 8, 8])
    assert S._nzones(flat) == 9
    with pytest.raises(ValueError, match="below one bin"):
        S._nzones(S.SurrogateConfig(slice_ns=5.0))


def _later_after(coinc, timing, at=800.0, by=20.0):
    """The sample's coincidences of tracks at or after `at` (folded frame) come `by` later: a response that depends on
    where in the microbunch a track is."""
    t = np.asarray(coinc["tstart"], float) + np.asarray(timing.reco_pbtime, float)[coinc["ev"]] - DELAY
    late = t >= at
    out = dict(coinc)
    for k in ("time", "tstart", "tend"):
        out[k] = np.where(late, np.asarray(coinc[k], float) + by, coinc[k])
    return out


def test_time_slices_follow_a_time_dependent_response():
    """Coincidences of late tracks come 20 ns later: the plain key draws a mixture (early ones late, late ones
    early); keyed on the time slice each part keeps its own delay."""
    units = _units()
    libs = {}
    for name, cfg in (("plain", S.SurrogateConfig(delay_ns=DELAY)),
                      ("slices", S.SurrogateConfig(delay_ns=DELAY, slice_ns=400.0))):
        col = S.Collector(units, cfg)
        for seed in range(4):
            steps, timing, coinc = _sample(60, seed)
            col.add(steps, timing, _later_after(coinc, timing))
        libs[name] = col.build()
        assert libs[name]["unexplained"] < 0.02
    steps, timing, coinc = _sample(200, 41)
    ref = _later_after(coinc, timing)

    def halves(c):
        t = np.asarray(c["tstart"], float)
        early = t + np.asarray(timing.reco_pbtime, float)[c["ev"]] - DELAY < 800.0
        return t[early].mean(), t[~early].mean()
    r_early, r_late = halves(ref)
    d = {}
    for name, lib in libs.items():
        o_early, o_late = halves(S.apply(steps, timing, lib, units, np.random.default_rng(6)))
        d[name] = (o_early - r_early, o_late - r_late)
    assert d["plain"][0] > 5 and d["plain"][1] < -5, d
    assert abs(d["slices"][0]) < 3 and abs(d["slices"][1]) < 3, d


def test_window_zones_keep_deposits_outside_the_window_silent():
    """Tracks outside the readout window make no coincidence: keyed on the window zone, their cells draw only
    their own (empty) cells; without the zone they draw the inside cells' coincidences (the count, an average over
    the window, stays about right; the times do not)."""
    units, window = _units(), (500.0, 1000.0)
    lib = {}
    for name, cfg in (("zones", S.SurrogateConfig(window=window)), ("plain", S.SurrogateConfig())):
        col = S.Collector(units, cfg)
        for seed in range(3):
            col.add(*_sample(60, seed, span=(100, 1600), window=window))
        lib[name] = col.build()
    assert S._config(lib["zones"]["config"]).window == window
    steps, timing, coinc = _sample(80, 21, span=(100, 1600), window=window)
    n_ref = len(coinc["ev"])
    out = {k: S.apply(steps, timing, v, units, np.random.default_rng(3)) for k, v in lib.items()}
    assert abs(len(out["zones"]["ev"]) - n_ref) <= 0.15 * n_ref

    def outside(o):                                  # share of coincidences whose track lies outside the window
        t = o["tstart"] + timing.reco_pbtime[o["ev"]] - DELAY
        return float(np.mean((t < window[0] - 2 * 25.0) | (t > window[1] + 2 * 25.0)))
    assert outside(out["zones"]) == 0.0 and outside(out["plain"]) > 0.3


def test_context_counts_the_unit_onsets_outside_the_own_window():
    cfg = S.SurrogateConfig(context_ns=100.0)                  # 4 bins either side; lookback 50 ns = 2 bins
    cur = np.zeros((2, 20), np.int64)
    cur[0, [2, 5, 6, 12]] = [1, 2, 4, 1]
    cur[1, 0] = 3
    ctx, act = S._context(cur, np.array([0, 1]), cfg)
    assert ctx[0, 6] == 1 and ctx[0, 12] == 0 and ctx[0, 3] == 2 and ctx[0, 9] == 3
    np.testing.assert_array_equal(act, [4, 1])
    before, _ = S._context(cur, np.array([0, 1]), S.SurrogateConfig(context_ns=100.0, context_side="before"))
    assert before[0, 6] == 1 and before[0, 9] == 2 and before[0, 12] == 1 and before[0, 3] == 0
    with pytest.raises(ValueError, match="context_side"):
        S._context(cur, np.array([0, 1]), S.SurrogateConfig(context_ns=100.0, context_side="after"))
    off, act0 = S._context(cur, np.array([0, 1]), S.SurrogateConfig())
    assert not off.any() and list(act0) == [4, 1]
    cc, ac = S._classes(ctx, act, S.SurrogateConfig(context_ns=100.0, activity_edges=(2.0,)))
    assert cc[0, 9] == 2 and cc[0, 12] == 0 and list(ac) == [1, 0]


def test_activity_class_restores_the_per_microbunch_spread():
    """Busy microbunches make three coincidences per track, quiet ones one: the plain key draws an average and the
    per-microbunch counts vary too little; keyed on the microbunch's activity, the spread and the mean come back."""
    units = _units()
    cfgs = {"plain": S.SurrogateConfig(delay_ns=DELAY),
            "classes": S.SurrogateConfig(delay_ns=DELAY, activity_quantiles=(0.5,), context_ns=100.0, min_group=2)}
    lib = {}
    for name, cfg in cfgs.items():
        col = S.Collector(units, cfg)
        for seed in range(4):
            col.add(*_sample(60, seed, tracks=(4, 8), busy=6))
        lib[name] = col.build()
    cls = S._config(lib["classes"]["config"])
    assert cls.activity_edges is not None and len(cls.activity_edges) == 1
    assert {"key_l1", "key_l2"} <= set(lib["classes"]) and "key_l1" not in lib["plain"]
    steps, timing, coinc = _sample(200, 31, tracks=(4, 8), busy=6)
    n_ref = np.bincount(coinc["ev"], minlength=200).astype(float)
    n_out = {k: np.bincount(S.apply(steps, timing, v, units, np.random.default_rng(5))["ev"],
                            minlength=200).astype(float) for k, v in lib.items()}
    assert n_out["plain"].std() < 0.7 * n_ref.std()
    assert abs(n_out["classes"].std() / n_ref.std() - 1) < 0.1
    assert abs(n_out["classes"].sum() / n_ref.sum() - 1) < 0.08


def test_sector_type_activity_counts_the_own_sector_type():
    units = _units()
    cur = np.zeros((2, 20), np.int64)
    cur[0, [2, 5, 6, 12]] = [1, 2, 4, 1]
    cur[1, 0] = 3
    st = S.SurrogateConfig(activity_scope="sector_type", activity_quantiles=(0.5,))
    _, act_t = S._context(cur, np.array([0, 0]), st, np.array([0, 2]), units)    # one microbunch; types 0 and 1
    np.testing.assert_array_equal(act_t, [4, 1])
    _, act_b = S._context(cur, np.array([0, 0]), S.SurrogateConfig())
    np.testing.assert_array_equal(act_b, [5, 5])
    with pytest.raises(ValueError, match="pairs' units"):
        S._context(cur, np.array([0, 0]), st)
    with pytest.raises(ValueError, match="activity_scope"):
        S.SurrogateConfig(activity_scope="unit", activity_quantiles=(0.5,))
    with pytest.raises(ValueError, match="needs activity_quantiles"):
        S.SurrogateConfig(activity_scope="sector_type")
    for scope, edges in (("bunch", ((1.0,), (2.0,))), ("sector_type", (1.0, 2.0)),
                         ("sector_type", ((1.0,), (1.0, 2.0))), ("sector_type", ())):
        with pytest.raises(ValueError, match="activity_edges"):
            S.SurrogateConfig(activity_scope=scope, activity_edges=edges)
    edges = S.SurrogateConfig(activity_scope="sector_type", activity_edges=((3.0,), (2.0,)))
    assert S._nact(edges) == 2
    _, ac = S._classes(np.zeros(2, np.int64), act_t, edges, np.array([0, 1]))
    assert list(ac) == [1, 0]
    with pytest.raises(ValueError, match="group"):
        S._classes(np.zeros(2, np.int64), act_t, edges)


def test_sector_type_activity_follows_a_burst_in_one_sector():
    """Each sector holds 4 or 8 tracks; a track makes three coincidences when its own sector holds 8, one otherwise.
    The whole-microbunch activity cannot tell which sector is busy when only one is (its classes split the totals
    8 / 12 / 16 at their best), so the per-sector counts vary too little; counted per sector type (one sector per
    type here, edges between 4 and 8 onset cells) the spread and the mean come back."""
    units = _units()
    base = dict(delay_ns=DELAY, min_group=2)
    cfgs = {"bunch": S.SurrogateConfig(**base, activity_edges=(10.0, 14.0)),
            "sector_type": S.SurrogateConfig(**base, activity_scope="sector_type", activity_edges=((4.5,), (4.5,)))}
    sample = dict(per_sector=(4, 8), busy_sector=8, aligned=True, noise=0)
    lib = {}
    for name, cfg in cfgs.items():
        col = S.Collector(units, cfg)
        for seed in range(4):
            col.add(*_sample(60, seed, **sample))
        lib[name] = col.build()
    assert S._config(lib["sector_type"]["config"]).activity_edges == ((4.5,), (4.5,))
    n = 300
    steps, timing, coinc = _sample(n, 41, **sample)

    def per_sector(tab):
        sec = SECTOR[np.asarray(tab["bar"], np.int64)]
        return np.stack([np.bincount(np.asarray(tab["ev"])[sec == s], minlength=n) for s in (0, 1)], 1).astype(float)
    ref = per_sector(coinc)
    out = {k: per_sector(S.apply(steps, timing, v, units, np.random.default_rng(5))) for k, v in lib.items()}
    ratio = {k: v.std(0) / ref.std(0) for k, v in out.items()}
    assert np.all(np.abs(ratio["sector_type"] - 1) < 0.1), ratio
    assert np.abs(ratio["bunch"] - 1).max() > 2 * np.abs(ratio["sector_type"] - 1).max(), ratio
    assert abs(out["sector_type"].sum() / ref.sum() - 1) < 0.08


def test_library_refuses_other_activity_groups():
    units = _units()
    col = S.Collector(units, S.SurrogateConfig(delay_ns=DELAY, activity_quantiles=(0.5,), activity_scope="sector_type"))
    col.add(*_sample(20, 0))
    lib = col.build()
    edges = S._config(lib["config"]).activity_edges        # quantiles per sector type, kept as a tuple per type
    assert len(edges) == units.n_atypes == 2 and all(isinstance(e, tuple) and len(e) == 1 for e in edges)
    S.apply(*_sample(5, 1)[:2], lib, units, np.random.default_rng(0))
    with pytest.raises(ValueError, match="activity_groups"):
        S.apply(*_sample(5, 1)[:2], lib, S.Units(SECTOR, MODULE, LAYER, K), np.random.default_rng(0))
    np.testing.assert_array_equal(lib["activity_types"], TYPES)
    with pytest.raises(ValueError, match="activity_types"):           # as many types, other ones: other edges
        S.apply(*_sample(5, 1)[:2], lib, S.Units(SECTOR, MODULE, LAYER, K, np.array([5, 9])),
                np.random.default_rng(0))


def test_local_activity_class_counts_the_own_sector_type():
    units = _units()
    cur = np.zeros((2, 20), np.int64)
    cur[0, [2, 5, 6, 12]] = [1, 2, 4, 1]
    cur[1, 0] = 3
    np.testing.assert_array_equal(S._local_act(cur, np.array([0, 0]), np.array([0, 2]), units), [4, 1])
    for bad in (dict(local_activity_quantiles=(0.5,)),                                  # no whole-microbunch class
                dict(activity_scope="sector_type", activity_quantiles=(0.5,), local_activity_quantiles=(0.5,))):
        with pytest.raises(ValueError, match="local activity class"):
            S.SurrogateConfig(**bad)
    for edges in ((1.0, 2.0), ((1.0,), (1.0, 2.0)), ()):
        with pytest.raises(ValueError, match="local_activity_edges"):
            S.SurrogateConfig(activity_edges=(2.0,), local_activity_edges=edges)
    cfg = S.SurrogateConfig(activity_edges=(2.0,), local_activity_edges=((3.0,), (2.0,)))
    assert S._nlact(cfg) == 2 and S._nact(cfg) == 4
    act, lact, ltype = np.array([1, 5, 5]), np.array([4, 1, 2]), np.array([0, 1, 1])
    _, ac = S._classes(np.zeros(3, np.int64), act, cfg, None, lact, ltype)
    assert list(ac) == [1, 2, 3]                       # whole-microbunch class x 2 + local class
    with pytest.raises(ValueError, match="local activity"):
        S._classes(np.zeros(3, np.int64), act, cfg)
    one = np.zeros(3, np.int64)
    levels = S._levels(one, one, one + 4, one + 1, one, one, ac, cfg)
    assert len(levels) == 4                            # full, without the local class, neither, coarse
    np.testing.assert_array_equal(levels[1], S._key(one, one, one + 4, one + 1, one, cfg, one, np.array([0, 2, 2])))
    with pytest.raises(ValueError, match="at least one quantile"):
        S.SurrogateConfig(activity_quantiles=(0.5,), local_activity_quantiles=())


def test_local_activity_follows_a_burst_on_top_of_the_bunch_class():
    """As test_sector_type_activity_follows_a_burst_in_one_sector: the whole-microbunch class alone cannot tell which
    sector is busy; with the local class added on top of it the per-sector spread and the mean come back."""
    units = _units()
    base = dict(delay_ns=DELAY, min_group=2, activity_edges=(10.0, 14.0))
    cfgs = {"bunch": S.SurrogateConfig(**base),
            "local": S.SurrogateConfig(**base, local_activity_edges=((4.5,), (4.5,)))}
    sample = dict(per_sector=(4, 8), busy_sector=8, aligned=True, noise=0)
    lib = {}
    for name, cfg in cfgs.items():
        col = S.Collector(units, cfg)
        for seed in range(4):
            col.add(*_sample(60, seed, **sample))
        lib[name] = col.build()
    assert {"key_l1", "key_l2"} <= set(lib["local"]) and "key_l2" not in lib["bunch"]
    n = 300
    steps, timing, coinc = _sample(n, 41, **sample)

    def per_sector(tab):
        sec = SECTOR[np.asarray(tab["bar"], np.int64)]
        return np.stack([np.bincount(np.asarray(tab["ev"])[sec == s], minlength=n) for s in (0, 1)], 1).astype(float)
    ref = per_sector(coinc)
    out = {k: per_sector(S.apply(steps, timing, v, units, np.random.default_rng(5))) for k, v in lib.items()}
    ratio = {k: v.std(0) / ref.std(0) for k, v in out.items()}
    assert np.all(np.abs(ratio["local"] - 1) < 0.1), ratio
    assert np.abs(ratio["bunch"] - 1).max() > 2 * np.abs(ratio["local"] - 1).max(), ratio
    assert abs(out["local"].sum() / ref.sum() - 1) < 0.08


def test_local_activity_edges_are_learned_per_sector_type():
    units = _units()
    col = S.Collector(units, S.SurrogateConfig(delay_ns=DELAY, activity_quantiles=(0.5,),
                                               local_activity_quantiles=(0.5, 0.8)))
    col.add(*_sample(20, 0))
    lib = col.build()
    cfg = S._config(lib["config"])
    assert len(cfg.local_activity_edges) == units.n_atypes == 2
    assert all(isinstance(e, tuple) and len(e) == 2 for e in cfg.local_activity_edges)
    S.apply(*_sample(5, 1)[:2], lib, units, np.random.default_rng(0))
    with pytest.raises(ValueError, match="local_activity_types"):
        S.apply(*_sample(5, 1)[:2], lib, S.Units(SECTOR, MODULE, LAYER, K), np.random.default_rng(0))
    with pytest.raises(ValueError, match="'activity_types'"):                # as many types, other ones
        S.apply(*_sample(5, 1)[:2], lib, S.Units(SECTOR, MODULE, LAYER, K, np.array([5, 9])),
                np.random.default_rng(0))


def test_min_group_falls_back_to_a_coarser_key():
    units = _units()
    col = S.Collector(units, S.SurrogateConfig(delay_ns=DELAY, activity_quantiles=(0.5,), min_group=10**9))
    for seed in range(3):
        col.add(*_sample(40, seed))
    lib = col.build()
    steps, timing, coinc = _sample(50, 11)
    stats = {}
    out = S.apply(steps, timing, lib, units, np.random.default_rng(0), stats=stats)
    # every key level but the coarse one is refused: every cell resolves at the coarse key (no edep bin)
    lev = stats["levels"]
    assert len(lev) == 4 and lev[0] == lev[1] == 0 and lev[2] >= 0.9 * sum(lev)
    assert abs(len(out["ev"]) - len(coinc["ev"])) <= 0.2 * len(coinc["ev"])
    assert S._config(lib["config"]).min_group == 10**9
    plain = {}
    S.apply(steps, timing, lib | {"config": lib["config"].replace('"min_group": 1000000000', '"min_group": 1')},
            units, np.random.default_rng(0), stats=plain)
    assert plain["levels"][0] > 0                  # the same library at min_group 1 resolves at the finest key


def test_context_both_sides_with_a_short_context():
    """context_ns below the lookback: the count is the onset bins on either side outside the own window, never
    negative."""
    cur = np.zeros((1, 20), np.int64)
    cur[0, [3, 4, 9]] = 1
    ctx, _ = S._context(cur, np.array([0]), S.SurrogateConfig(context_ns=25.0))     # 1 bin; lookback 2 bins
    assert ctx.min() == 0 and ctx[0, 5] == 0 and ctx[0, 8] == 1 and ctx[0, 2] == 1


def test_library_refuses_another_geometry():
    units = _units()
    col = S.Collector(units)
    col.add(*_sample(20, 0))
    lib = col.build()
    assert int(lib["n_units"]) == units.n and int(lib["n_bins"]) == 68
    with pytest.raises(ValueError, match="another geometry"):
        S.apply(*_sample(5, 1)[:2], lib | {"n_units": np.int64(units.n + 1)}, units, np.random.default_rng(0))
    with pytest.raises(ValueError, match="no training batch"):
        S.Collector(units).build()
