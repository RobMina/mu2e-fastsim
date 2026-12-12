"""EventNtuple skim for the deadtime ladder: per-track selection inputs and every CRV coincidence (flat arrays).

python -m crvfastsim.deadtime.nts OUT.npz FILE.root [FILE.root ...] [--trig PATH ...]

Track entrance quantities come from the tracker-front segment (SurfaceId TT_Front = 0) and the loop-helix
parameters of the same segment. Events keep their row in the input order (all files concatenated); a track or a
coincidence refers to that row.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

TRIG_DEFAULT = ("trig_cprDe_highP_stopTarg", "trig_apr_highP_stopTarg")
TT_FRONT = 0
CB = "crvcoincs/crvcoincs."
COINC_FIELDS = {"sectorType": "stype", "timeStart": "tstart", "timeEnd": "tend", "time": "time", "PEs": "pe",
                "nHits": "nhits", "nLayers": "nlayers", "angle": "angle"}


def _flat(a, dtype):
    import awkward as ak
    return np.asarray(ak.to_numpy(ak.flatten(a, axis=None)), dtype)


def skim_tree(t, trig=TRIG_DEFAULT, ev0=0, step="200 MB"):
    """Yield per-chunk dicts (events, tracks, coinc) from an EventNtuple tree; event rows start at ev0."""
    import awkward as ak
    br = ["evtinfo/run", "evtinfo/subrun", "evtinfo/event", "trk/trk.pdg", "trk/trk.nactive", "trkqual/trkqual.result",
          "trkpid/trkpid.result", "trksegs", "trksegpars_lh", "trkmcsim"] + list(trig)
    br += [CB + f for f in COINC_FIELDS] + [CB + f"pos.fCoordinates.f{x}" for x in "XYZ"]
    br += [CB + "PEsPerLayer[4]", CB + "sidePEsPerLayer[8]"]
    keys = set(t.keys(recursive=True))
    for b in ("crvcoincsmc/crvcoincsmc.pdgId", "crvcoincsmc/crvcoincsmc.primaryPdgId"):
        if b in keys:
            br.append(b)
    for a in t.iterate(br, step_size=step, library="ak"):
        n = len(a)
        evrow = ev0 + np.arange(n)
        events = dict(run=_flat(a["evtinfo/run"], np.int64), subrun=_flat(a["evtinfo/subrun"], np.int64),
                      event=_flat(a["evtinfo/event"], np.int64),
                      trig=np.any(np.stack([_flat(a[p], bool) for p in trig]), axis=0) if trig else np.ones(n, bool))
        ntrk = ak.num(a["trk/trk.pdg"])
        segs, lh = a["trksegs"], a["trksegpars_lh"]
        front = segs.sid == TT_FRONT
        has = ak.any(front, axis=2)
        idx = ak.argmax(front, axis=2, keepdims=True)
        seg = ak.firsts(segs[idx], axis=2)
        par = ak.firsts(lh[idx], axis=2)
        mcpdg = ak.fill_none(ak.firsts(a["trkmcsim"].pdg, axis=2), 0)
        tev = np.repeat(evrow, ak.to_numpy(ntrk))
        tracks = dict(ev=tev, pdg=_flat(a["trk/trk.pdg"], np.int64), nactive=_flat(a["trk/trk.nactive"], np.int64),
                      trkqual=_flat(a["trkqual/trkqual.result"], np.float64),
                      trkpid=_flat(a["trkpid/trkpid.result"], np.float64), mcpdg=_flat(mcpdg, np.int64),
                      has_ent=_flat(has, bool),
                      t_ent=_flat(ak.fill_none(seg.time, np.nan), np.float64),
                      pz_ent=_flat(ak.fill_none(seg.mom.fCoordinates.fZ, np.nan), np.float64),
                      p_ent=_flat(ak.fill_none(np.sqrt(seg.mom.fCoordinates.fX ** 2 + seg.mom.fCoordinates.fY ** 2
                                                       + seg.mom.fCoordinates.fZ ** 2), np.nan), np.float64))
        for k, f in (("maxr", "maxr"), ("d0", "d0"), ("tandip", "tanDip"), ("t0err", "t0err")):
            tracks[k] = _flat(ak.fill_none(par[f], np.nan), np.float64)
        nco = ak.to_numpy(ak.num(a[CB + "time"]))
        coinc = dict(ev=np.repeat(evrow, nco))
        for f, k in COINC_FIELDS.items():
            coinc[k] = _flat(a[CB + f], np.int64 if k in ("stype", "nhits", "nlayers") else np.float64)
        coinc["pos"] = np.stack([_flat(a[CB + f"pos.fCoordinates.f{x}"], np.float64) for x in "XYZ"], axis=1)
        coinc["pe_layer"] = _flat(a[CB + "PEsPerLayer[4]"], np.float64).reshape(-1, 4)
        coinc["pe_side"] = _flat(a[CB + "sidePEsPerLayer[8]"], np.float64).reshape(-1, 8)
        if "crvcoincsmc/crvcoincsmc.pdgId" in a.fields:
            coinc["mcpdg"] = _flat(a["crvcoincsmc/crvcoincsmc.pdgId"], np.int64)
            coinc["mcprim"] = _flat(a["crvcoincsmc/crvcoincsmc.primaryPdgId"], np.int64)
        yield n, events, tracks, coinc
        ev0 += n


def _cat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}


def skim(paths, trig=TRIG_DEFAULT, tree="EventNtuple/ntuple"):
    """Concatenated skim of EventNtuple files: dict(events, tracks, coinc, files, n)."""
    import uproot
    ev0, E, T, C, files = 0, [], [], [], []
    for p in paths:
        with uproot.open(p) as f:
            n0 = ev0
            for n, e, tr, c in skim_tree(f[tree], trig, ev0):
                E.append(e), T.append(tr), C.append(c)
                ev0 += n
            files.append((str(p), n0, ev0))
    return dict(events=_cat(E), tracks=_cat(T), coinc=_cat(C), files=files, n=ev0)


def save(path, s):
    flat = {f"{g}.{k}": v for g in ("events", "tracks", "coinc") for k, v in s[g].items()}
    np.savez_compressed(path, n=s["n"], files=np.array([f[0] for f in s["files"]]),
                        file_rows=np.array([f[1:] for f in s["files"]], np.int64).reshape(-1, 2), **flat)


def load(path):
    """Inverse of save; several paths are concatenated with event rows offset (each skim numbers rows from 0)."""
    paths = [path] if isinstance(path, (str, os.PathLike)) else list(path)
    parts, ev0 = [], 0
    for p in paths:
        d = np.load(p, allow_pickle=False)
        s = dict(events={}, tracks={}, coinc={}, n=int(d["n"]))
        for k in d.files:
            if "." in k:
                g, f = k.split(".", 1)
                s[g][f] = d[k]
        s["tracks"]["ev"] = s["tracks"]["ev"] + ev0
        s["coinc"]["ev"] = s["coinc"]["ev"] + ev0
        parts.append(s)
        ev0 += s["n"]
    out = dict(n=ev0, **{g: {k: np.concatenate([q[g][k] for q in parts]) for k in parts[0][g]}
                          for g in ("events", "tracks", "coinc")})
    out["events"]["n"] = ev0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--trig", nargs="*", default=list(TRIG_DEFAULT))
    a = ap.parse_args(argv)
    s = skim(a.files, tuple(a.trig))
    save(a.out, s)
    print(f"{a.out}: {s['n']} events, {len(s['tracks']['ev'])} tracks, {len(s['coinc']['ev'])} coincidences")


if __name__ == "__main__":
    main()
