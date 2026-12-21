"""CRV SiPM bias scan: per-channel dark-pulse spectra from the lowth_crv runs (reducer and shard merge).

The grid dump (``crv/grid/fcl/biasscan_dump.fcl``) writes a CRV-only EventNtuple of every reco pulse of a lowth_crv
raw run. This module turns one ntuple shard into per-channel histograms, small enough to copy back, and merges shards:

    python biasscan.py reduce NTUPLE.root OUT.npz [--tstart-max 1800 --dmax 1000]
    python biasscan.py merge OUT.npz IN1.npz IN2.npz ...
    python biasscan.py summary IN.npz

Only NumPy, plus uproot and awkward to read the ntuple; no package imports, so a grid worker runs the file by path
(Mu2e ``pyenv ana``). Per channel (ROC, FEB, FEB channel):

- ``area0``/``area1``: pulse area ``beta * height * e`` (the stock CrvCalibration definition, ADC ns) of the first
  pulse in a digi (sequence index 0, the dark-pulse charge spectrum) and of later pulses in the same digi;
  ``height0``: pulse height (ADC) of first pulses;
- ``delay``: time from each pulse to the next pulse on the same channel in the same event, for starting pulses at
  ``t <= tstart_max``; ``n_starts`` counts every such start, with or without a next pulse, so ``n_starts - sum(delay)``
  is the number of starts with no next pulse within ``dmax``. With ``tstart_max + dmax`` inside the readout window
  (check ``time_feb``) the histogram is not censored by the window end;
- ``n_pulses0``/``n_pulses``: first pulses and all pulses; ``time_feb``: pulse times per FEB (the window edges).

A ROC whose fragment fails to decode in an event loses its pulses there (run 124291: the remapped ROC 4 in every even
event). An event counts for a ROC only when the ROC has at least ``live_frac`` times the 90th percentile of its
multiplicity (over the events where it has any pulse; version 1 used the median, which drops to the failed level when
the ROC fails in more than half of the events); pulses of a ROC outside its live events are dropped everywhere, and
``n_live`` counts the live events per ROC (the denominator of the dark rate). ``mult_roc`` keeps the multiplicity
histogram per ROC, so the live count of a version-1 shard can be redone with another threshold. Liveness is per ROC:
a FEB lost inside a live ROC is not caught here (its ``time_feb`` row is empty or low).
"""
import argparse
import json
import sys

import numpy as np

VERSION = 2                                      # 2: live threshold from the 90th percentile
NROC, NFEB, NCHF = 4, 24, 64                     # ROC 1..4, FEB 1..24, FEB channel 0..63
NCH = NROC * NFEB * NCHF
AREA_EDGES = np.arange(0.0, 3000.0 + 1e-9, 5.0)  # ADC ns (stock CrvCalibration range, 2x finer)
HEIGHT_EDGES = np.arange(0.0, 150.0 + 1e-9, 0.5)  # ADC
TIME_EDGES = np.arange(0.0, 4000.0 + 1e-9, 12.5)  # ns, one sample per bin
MULT_MAX = 4096
BRANCHES = ["ROC", "FEB", "FEBchannel", "barId", "SiPMId", "sectorId", "pulseHeight", "pulseBeta", "time",
            "sequenceIndex"]
ROW_KEYS = ("area0", "area1", "height0", "delay", "n_starts", "n_pulses0", "n_pulses", "bar", "sipm", "sector")


def channel_index(roc, feb, febch):
    """Dense channel index of (ROC 1..4, FEB 1..24, FEB channel 0..63); -1 where out of range."""
    roc, feb, febch = (np.asarray(x, np.int64) for x in (roc, feb, febch))
    ok = (roc >= 1) & (roc <= NROC) & (feb >= 1) & (feb <= NFEB) & (febch >= 0) & (febch < NCHF)
    return np.where(ok, ((roc - 1) * NFEB + (feb - 1)) * NCHF + febch, -1)


def channel_key(idx):
    """Inverse of :func:`channel_index`: (ROC, FEB, FEB channel) arrays."""
    idx = np.asarray(idx, np.int64)
    return idx // (NFEB * NCHF) + 1, (idx // NCHF) % NFEB + 1, idx % NCHF


def _bin(x, edges):
    """Bin index of x in uniform edges, -1 outside [edges[0], edges[-1])."""
    w = edges[1] - edges[0]
    b = np.floor((np.asarray(x, np.float64) - edges[0]) / w).astype(np.int64)
    return np.where((b >= 0) & (b < len(edges) - 1), b, -1)


def _fill(hist, rows, bins):
    """hist[rows, bins] += 1 for bins >= 0 (rows, bins int arrays of equal length)."""
    ok = bins >= 0
    n = hist.shape[1]
    hist += np.bincount(rows[ok] * n + bins[ok], minlength=hist.size).reshape(hist.shape).astype(hist.dtype)


class Accumulator:
    """Per-channel histograms of one or more ntuple chunks (see the module docstring)."""

    def __init__(self, tstart_max=1800.0, dmax=1000.0, dbin=2.5):
        self.tstart_max, self.dmax, self.dbin = float(tstart_max), float(dmax), float(dbin)
        self.delay_edges = np.arange(0.0, self.dmax + 1e-9, self.dbin)
        nb = lambda e: len(e) - 1                                                    # noqa: E731
        self.area0 = np.zeros((NCH, nb(AREA_EDGES)), np.int64)
        self.area1 = np.zeros((NCH, nb(AREA_EDGES)), np.int64)
        self.height0 = np.zeros((NCH, nb(HEIGHT_EDGES)), np.int64)
        self.delay = np.zeros((NCH, nb(self.delay_edges)), np.int64)
        self.time_feb = np.zeros((NROC * NFEB, nb(TIME_EDGES)), np.int64)
        self.n_starts = np.zeros(NCH, np.int64)
        self.n_pulses0 = np.zeros(NCH, np.int64)
        self.n_pulses = np.zeros(NCH, np.int64)
        self.bar = np.full(NCH, -1, np.int64)
        self.sipm = np.full(NCH, -1, np.int64)
        self.sector = np.full(NCH, -1, np.int64)
        self.mult_roc = np.zeros((NROC, MULT_MAX + 1), np.int64)
        self.n_live = np.zeros(NROC, np.int64)
        self.n_events = 0
        self.n_dropped = 0          # pulses of a ROC outside its live events
        self.n_bad_channel = 0      # pulses with an out-of-range (ROC, FEB, channel)

    @staticmethod
    def roc_multiplicity(counts, roc):
        """Pulses per (event, ROC) [n_events, NROC] from per-event pulse counts and the flat ROC array."""
        counts = np.asarray(counts, np.int64)
        ev = np.repeat(np.arange(len(counts)), counts)
        r = np.asarray(roc, np.int64) - 1
        ok = (r >= 0) & (r < NROC)
        return np.bincount(ev[ok] * NROC + r[ok], minlength=len(counts) * NROC).reshape(len(counts), NROC)

    @staticmethod
    def live_thresholds(mult, live_frac=0.25, quantile=0.9):
        """Per-ROC live threshold: ``live_frac`` x the ``quantile`` of the multiplicity over events with any pulse
        (at least 1). A high quantile, not the median, so the threshold stays at the live level when the ROC's
        fragment fails in most events (failed events may keep a few pulses); it fails only if fewer than
        1 - ``quantile`` of the events are live."""
        thr = np.ones(NROC)
        for r in range(NROC):
            m = mult[:, r][mult[:, r] > 0]
            if len(m):
                thr[r] = max(1.0, live_frac * float(np.quantile(m, quantile)))
        return thr

    def add(self, counts, p, thresholds):
        """Add one chunk: ``counts`` pulses per event, ``p`` dict of flat pulse arrays (keys :data:`BRANCHES`),
        ``thresholds`` the per-ROC live thresholds (:meth:`live_thresholds` over the whole shard)."""
        counts = np.asarray(counts, np.int64)
        nev = len(counts)
        ev = np.repeat(np.arange(nev), counts)
        mult = self.roc_multiplicity(counts, p["ROC"])
        live = mult >= np.asarray(thresholds)[None, :]                               # [nev, NROC]
        self.mult_roc += np.stack([np.bincount(np.minimum(mult[:, r], MULT_MAX), minlength=MULT_MAX + 1)
                                   for r in range(NROC)])
        self.n_live += live.sum(axis=0)
        self.n_events += nev

        ch = channel_index(p["ROC"], p["FEB"], p["FEBchannel"])
        good = ch >= 0
        self.n_bad_channel += int((~good).sum())
        r = np.clip(np.asarray(p["ROC"], np.int64) - 1, 0, NROC - 1)
        keep = good & live[ev, r]
        self.n_dropped += int((good & ~keep).sum())
        ev, ch = ev[keep], ch[keep]
        t = np.asarray(p["time"], np.float64)[keep]
        h = np.asarray(p["pulseHeight"], np.float64)[keep]
        beta = np.asarray(p["pulseBeta"], np.float64)[keep]
        seq = np.asarray(p["sequenceIndex"], np.int64)[keep]
        for name, src in (("bar", "barId"), ("sipm", "SiPMId"), ("sector", "sectorId")):
            arr = getattr(self, name)
            arr[ch] = np.asarray(p[src], np.int64)[keep]

        area = beta * h * np.e
        first = seq == 0
        _fill(self.area0, ch[first], _bin(area[first], AREA_EDGES))
        _fill(self.area1, ch[~first], _bin(area[~first], AREA_EDGES))
        _fill(self.height0, ch[first], _bin(h[first], HEIGHT_EDGES))
        _fill(self.time_feb, ch // NCHF, _bin(t, TIME_EDGES))
        self.n_pulses += np.bincount(ch, minlength=NCH)
        self.n_pulses0 += np.bincount(ch[first], minlength=NCH)

        # delay to the next pulse on the same channel in the same event
        key = ev * NCH + ch
        o = np.lexsort((t, key))
        key, t, ch = key[o], t[o], ch[o]
        start = t <= self.tstart_max
        self.n_starts += np.bincount(ch[start], minlength=NCH)
        nxt = np.zeros(len(key), bool)
        nxt[:-1] = key[1:] == key[:-1]
        d = np.full(len(key), -1.0)
        d[:-1] = t[1:] - t[:-1]
        sel = start & nxt
        _fill(self.delay, ch[sel], _bin(d[sel], self.delay_edges))

    def to_dict(self, meta=None):
        """Rows of the channels that saw any pulse, plus the edges and the counters."""
        rows = np.flatnonzero(self.n_pulses > 0)
        roc, feb, febch = channel_key(rows)
        out = {"channel": rows, "roc": roc, "feb": feb, "febch": febch,
               "area_edges": AREA_EDGES, "height_edges": HEIGHT_EDGES, "delay_edges": self.delay_edges,
               "time_edges": TIME_EDGES, "time_feb": self.time_feb, "mult_roc": self.mult_roc,
               "n_live": self.n_live, "n_events": np.int64(self.n_events), "n_dropped": np.int64(self.n_dropped),
               "n_bad_channel": np.int64(self.n_bad_channel),
               "meta": json.dumps({"version": VERSION, "tstart_max": self.tstart_max, "dmax": self.dmax,
                                   "dbin": self.dbin, **(meta or {})})}
        for k in ROW_KEYS:
            out[k] = getattr(self, k)[rows]
        return out


def save(path, d):
    """Write a reduced dict (histograms as uint32 where they fit)."""
    out = {}
    for k, v in d.items():
        v = np.asarray(v)
        if v.dtype == np.int64 and v.ndim == 2 and (v.size == 0 or (v.min() >= 0 and v.max() < 2 ** 32)):
            v = v.astype(np.uint32)
        out[k] = v
    np.savez_compressed(path, **out)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


_SETTINGS = ("version", "tstart_max", "dmax", "dbin")


def _shards(d):
    """The shard metadata a reduced dict covers (one entry, or the list a merge recorded)."""
    m = json.loads(str(d["meta"]))
    return m.get("shards", [m])


def merge(ds):
    """Sum reduced dicts channel by channel (union of channels); edges and settings must agree, and no shard may
    appear twice (a shard is identified by its metadata, e.g. url and skip; shards without metadata are not checked)."""
    m0 = json.loads(str(ds[0]["meta"]))
    for d in ds[1:]:
        m = json.loads(str(d["meta"]))
        for k in ("version", "tstart_max", "dmax", "dbin"):
            if m[k] != m0[k]:
                raise ValueError(f"cannot merge: {k} {m[k]} != {m0[k]}")
        for k in ("area_edges", "height_edges", "delay_edges", "time_edges"):
            if not np.array_equal(d[k], ds[0][k]):
                raise ValueError(f"cannot merge: {k} differ")
    shards = [sh for d in ds for sh in _shards(d)]
    seen = set()
    for sh in shards:
        key = json.dumps({k: v for k, v in sh.items() if k not in _SETTINGS}, sort_keys=True)
        if key != "{}" and key in seen:
            raise ValueError(f"cannot merge: shard {key} appears twice")
        seen.add(key)
    chans = np.unique(np.concatenate([d["channel"] for d in ds]))
    out = {"channel": chans}
    out["roc"], out["feb"], out["febch"] = channel_key(chans)
    for k in ROW_KEYS:
        ref = ds[0][k]
        fill = -1 if k in ("bar", "sipm", "sector") else 0
        acc = np.full((len(chans),) + ref.shape[1:], fill, np.int64)
        for d in ds:
            pos = np.searchsorted(chans, d["channel"])
            if fill == -1:
                v = d[k].astype(np.int64)
                acc[pos] = np.where(v >= 0, v, acc[pos])
            else:
                acc[pos] += d[k].astype(np.int64)
        out[k] = acc
    for k in ("time_feb", "mult_roc", "n_live", "n_events", "n_dropped", "n_bad_channel"):
        out[k] = sum(np.asarray(d[k], np.int64) for d in ds)
    for k in ("area_edges", "height_edges", "delay_edges", "time_edges"):
        out[k] = ds[0][k]
    out["meta"] = json.dumps({k: m0[k] for k in ("version", "tstart_max", "dmax", "dbin")} | {"shards": shards})
    return out


def _read_chunks(path, step):
    """Yield (pulses per event, flat pulse dict) per chunk of the EventNtuple."""
    import awkward as ak
    import uproot
    with uproot.open(path) as f:
        t = f["EventNtuple/ntuple"]
        names = [f"crvpulses.{b}" for b in BRANCHES]
        for a in t.iterate(names, step_size=step, library="ak"):
            counts = ak.to_numpy(ak.num(a[names[0]]))
            yield counts, {b: ak.to_numpy(ak.flatten(a[f"crvpulses.{b}"])) for b in BRANCHES}


def reduce_file(path, tstart_max=1800.0, dmax=1000.0, dbin=2.5, live_frac=0.25, step=10000, meta=None):
    """Reduce one EventNtuple file: a first pass over the ROC branch for the live thresholds, then the histograms."""
    import awkward as ak
    import uproot
    with uproot.open(path) as f:
        t = f["EventNtuple/ntuple"]
        mult = []
        for a in t.iterate(["crvpulses.ROC"], step_size=step, library="ak"):
            counts = ak.to_numpy(ak.num(a["crvpulses.ROC"]))
            mult.append(Accumulator.roc_multiplicity(counts, ak.to_numpy(ak.flatten(a["crvpulses.ROC"]))))
        ev = t["evtinfo/event"].array(library="np")
        run = t["evtinfo/run"].array(library="np")
        sub = t["evtinfo/subrun"].array(library="np")
    mult = np.concatenate(mult) if mult else np.zeros((0, NROC), np.int64)
    thr = Accumulator.live_thresholds(mult, live_frac)
    acc = Accumulator(tstart_max, dmax, dbin)
    for counts, p in _read_chunks(path, step):
        acc.add(counts, p, thr)
    info = {"thresholds": thr.tolist(), "live_frac": live_frac,
            "run": int(run[0]) if len(run) else -1, "subrun": int(sub[0]) if len(sub) else -1,
            "event_first": int(ev.min()) if len(ev) else -1, "event_last": int(ev.max()) if len(ev) else -1}
    return acc.to_dict({**info, **(meta or {})})


def summary(d):
    """One-line-per-ROC text summary of a reduced dict."""
    m = json.loads(str(d["meta"]))
    lines = [f"events {int(d['n_events'])}  channels {len(d['channel'])}  dropped {int(d['n_dropped'])}  "
             f"bad-channel {int(d['n_bad_channel'])}  tstart_max {m['tstart_max']}  dmax {m['dmax']}"]
    for r in range(NROC):
        sel = d["roc"] == r + 1
        if not sel.any():
            continue
        lines.append(f"ROC {r + 1}: live events {int(d['n_live'][r])}  channels {int(sel.sum())}  "
                     f"pulses {int(d['n_pulses'][sel].sum())}  starts {int(d['n_starts'][sel].sum())}  "
                     f"delays<dmax {int(d['delay'][sel].sum())}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reduce")
    r.add_argument("ntuple")
    r.add_argument("out")
    r.add_argument("--tstart-max", type=float, default=1800.0)
    r.add_argument("--dmax", type=float, default=1000.0)
    r.add_argument("--dbin", type=float, default=2.5)
    r.add_argument("--live-frac", type=float, default=0.25)
    r.add_argument("--meta", default="{}", help="JSON object stored with the shard (file, skip, ...)")
    r.add_argument("--allow-bad-channels", action="store_true",
                   help="exit 0 even when pulses had an out-of-range (ROC, FEB, channel); default: exit 3")
    mg = sub.add_parser("merge")
    mg.add_argument("out")
    mg.add_argument("inputs", nargs="+")
    s = sub.add_parser("summary")
    s.add_argument("input")
    a = ap.parse_args(argv)
    if a.cmd == "reduce":
        d = reduce_file(a.ntuple, a.tstart_max, a.dmax, a.dbin, a.live_frac, meta=json.loads(a.meta))
        save(a.out, d)
        if int(d["n_bad_channel"]) and not a.allow_bad_channels:
            print(summary(d))
            print(f"ERROR: {int(d['n_bad_channel'])} pulses with an out-of-range (ROC, FEB, channel): the channel "
                  "map (1-based FEB, ROC 1-4) does not match the data")
            return 3
    elif a.cmd == "merge":
        d = merge([load(p) for p in a.inputs])
        save(a.out, d)
    else:
        d = load(a.input)
    print(summary(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
