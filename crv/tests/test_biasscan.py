"""Bias-scan reducer (objective.biasscan) on synthetic pulse arrays: channel indexing, the delay histogram and its
start counting, the live-ROC selection (a ROC whose fragment failed in an event), the stock area definition, shard
merging equal to one pass, and the npz round trip."""
import json

import numpy as np
import pytest

from crvfastsim.objective import biasscan as B


def _pulses(rows):
    """Flat pulse dict and per-event counts from (event, ROC, FEB, ch, t, height, beta, seq) rows."""
    rows = sorted(rows, key=lambda r: r[0])
    nev = max(r[0] for r in rows) + 1
    counts = np.bincount([r[0] for r in rows], minlength=nev)
    col = lambda i, dt=np.float64: np.array([r[i] for r in rows], dt)                      # noqa: E731
    p = {"ROC": col(1, np.int64), "FEB": col(2, np.int64), "FEBchannel": col(3, np.int64), "time": col(4),
         "pulseHeight": col(5), "pulseBeta": col(6), "sequenceIndex": col(7, np.int64)}
    p["barId"] = (p["FEB"] * 100 + p["FEBchannel"]) // 4
    p["SiPMId"] = p["FEBchannel"] % 4
    p["sectorId"] = np.zeros_like(p["ROC"])
    return counts, p


def test_channel_index_roundtrip():
    idx = B.channel_index([1, 2, 4, 5, 1], [1, 24, 3, 1, 0], [0, 63, 7, 0, 0])
    assert idx[3] == -1 and idx[4] == -1
    roc, feb, ch = B.channel_key(idx[:3])
    assert roc.tolist() == [1, 2, 4] and feb.tolist() == [1, 24, 3] and ch.tolist() == [0, 63, 7]
    assert len(set(B.channel_index(*np.meshgrid([1, 2], [1, 24], [0, 63])).ravel())) == 8


def test_delay_histogram_and_starts():
    counts, p = _pulses([(0, 1, 1, 0, 100.0, 20, 10, 0), (0, 1, 1, 0, 130.0, 15, 10, 1),
                         (0, 1, 1, 0, 600.0, 20, 10, 0), (0, 1, 1, 1, 2000.0, 20, 10, 0),
                         (0, 1, 1, 1, 2010.0, 20, 10, 1)])
    acc = B.Accumulator(tstart_max=1800, dmax=1000, dbin=2.5)
    acc.add(counts, p, np.ones(B.NROC))
    a, b = B.channel_index(1, 1, 0), B.channel_index(1, 1, 1)
    assert acc.n_starts[a] == 3 and acc.n_starts[b] == 0          # pulses after tstart_max start nothing
    assert acc.delay[a].sum() == 2 and acc.delay[b].sum() == 0
    assert acc.delay[a][int(30 / 2.5)] == 1 and acc.delay[a][int(470 / 2.5)] == 1
    assert acc.n_pulses[a] == 3 and acc.n_pulses0[a] == 2 and acc.n_pulses[b] == 2
    assert acc.time_feb[0].sum() == 5


def test_delay_order_independent_of_input_order():
    rows = [(0, 1, 2, 5, t, 20, 10, 0) for t in (900.0, 120.0, 400.0)]
    c, p = _pulses(rows)
    acc = B.Accumulator()
    acc.add(c, p, np.ones(B.NROC))
    i = B.channel_index(1, 2, 5)
    assert acc.delay[i][int(280 / 2.5)] == 1 and acc.delay[i][int(500 / 2.5)] == 1


def test_live_roc_selection_drops_failed_fragments():
    rows = []
    for e in range(20):
        nroc2 = 40 if e % 2 else 1                                      # ROC 2 fails in even events
        rows += [(e, 1, 1 + k % 24, k % 64, 200.0 + k, 20, 10, 0) for k in range(50)]
        rows += [(e, 2, 1 + k % 6, k % 64, 300.0 + k, 20, 10, 0) for k in range(nroc2)]
    counts, p = _pulses(rows)
    mult = B.Accumulator.roc_multiplicity(counts, p["ROC"])
    thr = B.Accumulator.live_thresholds(mult, 0.25)
    assert thr[0] == pytest.approx(12.5) and thr[1] == pytest.approx(10.0)          # 0.25 x the 90th percentile (40)
    acc = B.Accumulator()
    acc.add(counts, p, thr)
    assert acc.n_live[0] == 20 and acc.n_live[1] == 10
    assert acc.n_dropped == 10                                          # the single ROC 2 pulse of each even event
    sel = B.channel_key(np.arange(B.NCH))[0] == 2
    assert acc.n_pulses[sel].sum() == 400
    assert acc.mult_roc[1, 40] == 10 and acc.mult_roc[1, 1] == 10


def test_live_roc_threshold_holds_when_most_events_fail():
    """ROC 2 fails in 70% of the events and keeps 2 pulses there: a median threshold would fall to 1 and count every
    failed event as live; the 90th-percentile threshold stays at the live level."""
    rows = []
    for e in range(20):
        nroc2 = 2 if e % 10 < 7 else 40
        rows += [(e, 1, 1 + k % 24, k % 64, 200.0 + k, 20, 10, 0) for k in range(50)]
        rows += [(e, 2, 1 + k % 6, k % 64, 300.0 + k, 20, 10, 0) for k in range(nroc2)]
    counts, p = _pulses(rows)
    mult = B.Accumulator.roc_multiplicity(counts, p["ROC"])
    assert max(1.0, 0.25 * np.median(mult[:, 1])) == 1.0                # what the median rule would give
    thr = B.Accumulator.live_thresholds(mult, 0.25)
    assert thr[1] == pytest.approx(10.0)
    acc = B.Accumulator()
    acc.add(counts, p, thr)
    assert acc.n_live[0] == 20 and acc.n_live[1] == 6
    assert acc.n_dropped == 14 * 2


def test_area_is_stock_definition():
    counts, p = _pulses([(0, 1, 1, 0, 500.0, 20.0, 10.0, 0), (0, 1, 1, 0, 700.0, 10.0, 8.0, 1)])
    acc = B.Accumulator()
    acc.add(counts, p, np.ones(B.NROC))
    i = B.channel_index(1, 1, 0)
    assert np.flatnonzero(acc.area0[i]).tolist() == [int(20 * 10 * np.e // 5)]
    assert np.flatnonzero(acc.area1[i]).tolist() == [int(10 * 8 * np.e // 5)]
    assert np.flatnonzero(acc.height0[i]).tolist() == [40]


def _random_rows(rng, nev, roc_fail_even=False):
    rows = []
    for e in range(nev):
        for roc, nfeb in ((1, 24), (2, 6)):
            if roc == 2 and roc_fail_even and e % 2 == 0:
                continue
            n = rng.poisson(60)
            feb = rng.integers(1, nfeb + 1, n)
            ch = rng.integers(0, 64, n)
            t = rng.uniform(120, 3000, n)
            h = rng.normal(20, 3, n)
            b = rng.normal(11, 1, n)
            s = (rng.random(n) < 0.02).astype(int)
            rows += [(e, roc, int(feb[k]), int(ch[k]), float(t[k]), float(h[k]), float(b[k]), int(s[k]))
                     for k in range(n)]
    return rows


def test_merge_equals_single_pass(tmp_path):
    """Merge arithmetic with one set of live thresholds for both halves (reduce_file takes them per shard, so there a
    merge equals one pass only when the shards' thresholds agree; test_reduce_file covers the per-shard path)."""
    rng = np.random.default_rng(3)
    rows = _random_rows(rng, 30, roc_fail_even=True)
    counts, p = _pulses(rows)
    thr = B.Accumulator.live_thresholds(B.Accumulator.roc_multiplicity(counts, p["ROC"]))
    one = B.Accumulator()
    one.add(counts, p, thr)
    c1, c2 = counts[:15], counts[15:]                                            # events 0..14 | 15..29
    n1 = counts[:15].sum()
    p1 = {k: v[:n1] for k, v in p.items()}
    p2 = {k: v[n1:] for k, v in p.items()}
    a1, a2 = B.Accumulator(), B.Accumulator()
    a1.add(c1, p1, thr)
    a2.add(c2, p2, thr)
    f1, f2 = tmp_path / "a.npz", tmp_path / "b.npz"
    B.save(f1, a1.to_dict({"shard": 1}))
    B.save(f2, a2.to_dict({"shard": 2}))
    m = B.merge([B.load(f1), B.load(f2)])
    ref = one.to_dict()
    assert np.array_equal(m["channel"], ref["channel"])
    for k in B.ROW_KEYS + ("time_feb", "mult_roc", "n_live", "n_events", "n_dropped"):
        assert np.array_equal(np.asarray(m[k], np.int64), np.asarray(ref[k], np.int64)), k
    assert [s["shard"] for s in json.loads(str(m["meta"]))["shards"]] == [1, 2]


def test_merge_refuses_duplicate_shards():
    rng = np.random.default_rng(6)
    counts, p = _pulses(_random_rows(rng, 3))
    a = B.Accumulator()
    a.add(counts, p, np.ones(B.NROC))
    d1, d2 = a.to_dict({"url": "f1", "skip": 0}), a.to_dict({"url": "f1", "skip": 100})
    m = B.merge([d1, d2])                                                # different shards of one file: fine
    with pytest.raises(ValueError, match="twice"):
        B.merge([d1, d1])
    with pytest.raises(ValueError, match="twice"):
        B.merge([m, d2])                                                 # a shard already inside a merge


def test_merge_refuses_different_settings(tmp_path):
    rng = np.random.default_rng(4)
    counts, p = _pulses(_random_rows(rng, 3))
    a, b = B.Accumulator(dmax=1000), B.Accumulator(dmax=500)
    for acc in (a, b):
        acc.add(counts, p, np.ones(B.NROC))
    with pytest.raises(ValueError):
        B.merge([a.to_dict(), b.to_dict()])


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(5)
    counts, p = _pulses(_random_rows(rng, 4))
    acc = B.Accumulator()
    acc.add(counts, p, np.ones(B.NROC))
    d = acc.to_dict({"file": "x"})
    B.save(tmp_path / "r.npz", d)
    r = B.load(tmp_path / "r.npz")
    for k in B.ROW_KEYS:
        assert np.array_equal(np.asarray(r[k], np.int64), d[k])
    assert r["area0"].dtype == np.uint32
    assert "ROC 1:" in B.summary(r) and json.loads(str(r["meta"]))["file"] == "x"


class _FakeTree:
    """The slice of an uproot TTree that reduce_file uses: iterate over crvpulses branches, evtinfo leaves."""

    def __init__(self, counts, p, run=124291, subrun=3, ev0=1000):
        import awkward as ak
        self.n = len(counts)
        self.jag = {f"crvpulses.{b}": ak.unflatten(np.asarray(p[b]), counts) for b in B.BRANCHES}
        self.ev = {"evtinfo/event": np.arange(ev0, ev0 + self.n), "evtinfo/run": np.full(self.n, run),
                   "evtinfo/subrun": np.full(self.n, subrun)}

    def iterate(self, names, step_size, library):
        import awkward as ak
        for i0 in range(0, self.n, step_size):
            yield ak.Array({k: self.jag[k][i0:i0 + step_size] for k in names})

    def __getitem__(self, name):
        arr = self.ev[name]
        return type("Leaf", (), {"array": lambda self_, library: arr})()


def test_reduce_file_thresholds_per_file_and_chunking(monkeypatch):
    """reduce_file over a fake ntuple read in chunks of 7 events: live thresholds from the whole file's multiplicity,
    histograms equal to one Accumulator pass with those thresholds, the shard metadata filled."""
    pytest.importorskip("awkward")
    import sys
    rng = np.random.default_rng(8)
    rows = _random_rows(rng, 30, roc_fail_even=True)
    rows += [(e, 2, 1, 0, 500.0, 20.0, 10.0, 0) for e in range(0, 30, 2)]        # failed events keep one pulse
    counts, p = _pulses(rows)
    p = {k: p[k] for k in B.BRANCHES}
    tree = _FakeTree(counts, p)
    root = {"EventNtuple/ntuple": tree}
    fake = type(sys)("uproot")
    fake.open = lambda path: type("F", (), {"__enter__": lambda s: root, "__exit__": lambda s, *a: False})()
    monkeypatch.setitem(sys.modules, "uproot", fake)
    d = B.reduce_file("fake.root", step=7, meta={"url": "fake"})
    thr = B.Accumulator.live_thresholds(B.Accumulator.roc_multiplicity(counts, p["ROC"]))
    ref = B.Accumulator()
    ref.add(counts, p, thr)
    r = ref.to_dict()
    m = json.loads(str(d["meta"]))
    assert m["thresholds"] == thr.tolist() and m["run"] == 124291 and m["subrun"] == 3
    assert (m["event_first"], m["event_last"], m["url"]) == (1000, 1029, "fake")
    assert int(d["n_live"][1]) == 15 and int(d["n_dropped"]) == 15
    assert np.array_equal(d["channel"], r["channel"])
    for k in B.ROW_KEYS + ("time_feb", "mult_roc", "n_live", "n_events", "n_dropped"):
        assert np.array_equal(np.asarray(d[k], np.int64), np.asarray(r[k], np.int64)), k
