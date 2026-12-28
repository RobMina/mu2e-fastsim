"""Fast MC CRV deadtime: pool CRV steps mixed with the stock law, the fast CRV response and finder, then the stock
deadtime ladder against the conversion-electron track-time distribution.

The default run configuration is ``run2_v09_mdc2025bj``: the CRV response and reconstruction of SimJob MDC2025bj
(Offline v13_52_00, CRVResponse/CRVReco epilog_MDC2020_v01) on the mixing law below. ``--rc run2_v09`` reproduces
the reference sample's own CRV response and reconstruction.

Stock reference (the DocDB 58017 sample, nts.mu2e.CeEndpointMix2BBTriggered.MDC2020-001):
  digitisation  MDC2020aw (Offline v10_41_00): CRVResponse prolog_v11 on crv_counters_v09, Mix.fcl + TwoBB.fcl
                (PBISim lognormal: extendedMean 3.93e7, SDF 0.6, cutMax 2.36e8, beam primary), SimEfficiencies2 of
                MDC2020_best v1_3 (conditions cid 107), MuStopPileup prescale 1000, EventTiming
                TimeFromProtonsToDRMarker 200 ns, 25 ns clock, 5 on-spill phase bins;
  reconstruction MDC2020bf (Offline v13_00_04): CRVReco prolog_v12 (usePulseOverlaps false), the cuts of
                runconfig.RUN2_CUTS.
Pools: MDC2020p MuStopPileupCat, EleBeamFlashCat, MuBeamFlashCat, NeutralsFlashCat; their step times already carry
the proton-pulse offsets (CompressDetStepMCs), so frames are overlaid without an extra offset.

Pipeline (each step a function, so a study can stop at any stage):
  load_pool       one CrvStepTableDumper file + its EventLister census -> Pool (steps, pdg per step, event offsets)
  draw            per microbunch: intensity, Poisson multiplicity per stream, donor events -> mixed steps
  event_timing    the stock EventWindowMarker bunch times (MC and reconstructed) and event lengths
  respond         onspill CRV response, reco pulses and coincidence finder in chunks -> coincidence table
  deadtime_ladder the ladder of ``ladder.RUNGS`` with track times drawn from the stock selected tracks

Switchable approximations (``Approximations``), each with its fidelity cost and speed gain in deadtime-mc.md:
pool reuse mode, nominal conditions, thermal noise, independent track-time pairing.
"""
from __future__ import annotations

import dataclasses
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import ladder as L
from .sectors import SectorMap

STREAMS = ("MuStopPileup", "EleBeamFlash", "MuBeamFlash", "NeutralsFlash")
POOL_DATASET = {"MuStopPileup": "MuStopPileupCat", "EleBeamFlash": "EleBeamFlashCat",
                "MuBeamFlash": "MuBeamFlashCat", "NeutralsFlash": "NeutralsFlashCat"}
CRV_FIELDS = ("bar", "sp", "t0", "t1", "edep", "x0", "y0", "z0", "x1", "y1", "z1", "px0", "py0", "pz0", "p1", "len")
IDS = ("run", "subrun", "event")


@dataclass(frozen=True)
class StockLaw:
    """The stock mixing law and event timing of the reference campaign (values in the module docstring)."""
    extended_mean: float = 3.93e7
    sdf: float = 0.6
    cut_max: float = 2.36e8
    stop_prescale: float = 1000.0
    efficiencies: dict = field(default_factory=lambda: dict(
        MuBeamCat=0.00434661193223865, EleBeamCat=0.164631937638753, NeutralsCat=0.66796258,
        MuminusStopsCat=0.000358368658965344, MuBeamFlashCat=0.00559090231039679,
        EleBeamFlashCat=0.000128954204328717, NeutralsFlashCat=0.000229256568610944,
        MuStopPileupCat=0.0218192285))
    t_dr_marker: float = 200.0       # ns, TimeFromProtonsToDRMarker
    clock: float = 25.0              # ns, nominal DAQ clock tick
    onspill_bins: int = 5            # phase bins per clock tick (the 68 -> 67 tick cycle)
    max_ticks: int = 68              # on-spill event length in ticks
    reco_pbtime_err: float = 0.5     # ns, EWMProducer RecoFromMCTruthErr
    period: float = 1695.0           # ns, microbunch period
    empirical: tuple | None = None   # protons per microbunch to resample instead of the lognormal (intensity())

    def rates(self):
        """Mean donor events per proton, per stream (product of the SimEfficiencies2 chain, prescale on stops)."""
        chains = {"MuStopPileup": ("MuBeamCat", "MuminusStopsCat", "MuStopPileupCat"),
                  "EleBeamFlash": ("EleBeamCat", "EleBeamFlashCat"), "MuBeamFlash": ("MuBeamCat", "MuBeamFlashCat"),
                  "NeutralsFlash": ("NeutralsCat", "NeutralsFlashCat")}
        out = {}
        for s, tags in chains.items():
            f = float(np.prod([np.float32(self.efficiencies[t]) for t in tags], dtype=np.float64))
            out[s] = f * (self.stop_prescale if s == "MuStopPileup" else 1.0)
        return out

    def intensity(self, rng, n, beam_primary=True):
        """Protons per microbunch: truncated lognormal, weighted by x for a beam primary (the CE comes from a stopped
        muon), rounded to integers (stock ProtonBunchIntensityLogNormal). With ``empirical`` set: drawn with
        replacement from those values instead (e.g. the reference sample's own evtinfomc.nprotons, whose trigger
        selection shifts the law)."""
        if self.empirical is not None:
            return rng.choice(np.asarray(self.empirical, np.int64), n, replace=True)
        from scipy.special import ndtr, ndtri
        s = np.sqrt(-np.log(self.sdf))
        mu = np.log(self.extended_mean) - 0.5 * s * s + (s * s if beam_primary else 0.0)
        hi = ndtr((np.log(self.cut_max) - mu) / s)
        p = np.clip(hi * rng.random(n), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        return np.rint(np.minimum(np.exp(mu + s * ndtri(p)), self.cut_max)).astype(np.int64)


@dataclass(frozen=True)
class Approximations:
    """Switches of the fast chain against the stock; the defaults are the reference fast configuration."""
    pool_mode: str = "randomReplace"   # donors drawn with replacement from the loaded pool ("sequential": stock)
    nominal_conditions: bool = True    # nominal CRV calibration, all channels live (stock: MDC2020_best DB tables)
    thermal_noise: bool = True         # SiPM thermal noise at the stock 0.1 MHz (False: no noise, faster)
    tracks_per_bunch: int = 8          # stock track times paired with each fast microbunch (independent draws)


# ------------------------------------------------------------------------------------------------------------ pools
@dataclass
class Pool:
    name: str
    stream: str
    steps: dict            # column -> [nsteps] (CRV_FIELDS + pdg), rows ordered by pool event
    first: np.ndarray      # [nevents + 1] step offsets per pool event (census order, empty events included)

    @property
    def nevents(self):
        return len(self.first) - 1


def read_census(log_path):
    """[n, 3] (run, subrun, event) of every event the dump job saw, from its EventLister lines."""
    m = re.findall(r"^Event:\s*\d+ run:\s*(\d+) subRun:\s*(\d+) event:\s*(\d+)\s*$", Path(log_path).read_text(),
                   flags=re.MULTILINE)
    return np.asarray(m, dtype=np.int64).reshape(-1, 3)


def _key(ids):
    """(run, subrun, event) -> one int64, 21 bits each."""
    ids = np.asarray(ids, np.int64).reshape(-1, 3)
    if len(ids) and (ids.min() < 0 or ids.max() >= 1 << 21):
        raise ValueError("run, subrun and event must lie in [0, 2**21) for the packed key")
    return (ids[:, 0] << 42) | (ids[:, 1] << 21) | ids[:, 2]


def load_pool(root_path, log_path, stream, name=None):
    """One dumped pool file -> Pool. Steps keep their order within an event; pdg is the step's particle's."""
    import uproot
    census = read_census(log_path)
    ck = _key(census)
    if len(np.unique(ck)) != len(ck):
        raise ValueError(f"{log_path}: duplicate census events")
    with uproot.open(root_path) as f:
        st = f["crv/steps"].arrays([*IDS, *CRV_FIELDS], library="np")
        pa = f["crv/particles"].arrays([*IDS, "key", "pdg"], library="np")
    sk = _key(np.column_stack([st[k] for k in IDS]))
    order = np.argsort(ck, kind="stable")
    ev = order[np.clip(np.searchsorted(ck[order], sk), 0, len(ck) - 1)]
    if len(sk) and np.any(ck[ev] != sk):
        raise ValueError(f"{root_path}: steps of events outside the census")
    # pdg by (census event, particle key): one int64 key per pair (census index above bit 40, key below)
    pkey = pa["key"].astype(np.int64)
    sp = st["sp"].astype(np.int64)
    if (len(pkey) and pkey.max() >= 1 << 40) or (len(sp) and sp.max() >= 1 << 40):
        raise ValueError(f"{root_path}: particle keys beyond 2**40")
    pev = order[np.clip(np.searchsorted(ck[order], _key(np.column_stack([pa[k] for k in IDS]))), 0, len(ck) - 1)]
    pair = (pev.astype(np.int64) << 40) | pkey
    want = (ev.astype(np.int64) << 40) | sp
    pord = np.argsort(pair, kind="stable")
    j = pord[np.clip(np.searchsorted(pair[pord], want), 0, max(len(pord) - 1, 0))] if len(pord) else want
    ok = pair[j] == want if len(pord) else np.zeros(len(want), bool)
    if not ok.all():
        raise ValueError(f"{root_path}: {int((~ok).sum())} steps without their particle")
    pdg = pa["pdg"].astype(np.int64)[j]
    srt = np.argsort(ev, kind="stable")
    steps = {k: np.asarray(st[k])[srt] for k in CRV_FIELDS}
    steps["pdg"] = pdg[srt]
    first = np.r_[0, np.cumsum(np.bincount(ev, minlength=len(census)))]
    return Pool(name or Path(root_path).stem, stream, steps, first)


# ------------------------------------------------------------------------------------------------------------ mixing
def draw(pools, n, rng, law=StockLaw(), approx=Approximations(), cursor=None):
    """n microbunches -> (steps dict with run/subrun/event keys, intensity [n], donors per stream [n, 4]).
    pools: {stream: [Pool, ...]}; a stream's files form one pool, drawn with replacement (approx.pool_mode
    "randomReplace") or sequentially from a random start as the stock mixer does ("sequential"). The draws
    (``draw_donors``) and the overlay (``overlay``) are separate steps: a device route can overlay the same donors
    from pools held on the device (crvfastsim.deadtime.devicemix)."""
    inten, mult, donors, cursor = draw_donors(pools, n, rng, law, approx, cursor)
    return overlay(pools, n, mult, donors), inten, mult, cursor


def draw_donors(pools, n, rng, law=StockLaw(), approx=Approximations(), cursor=None):
    """The random part of ``draw``, in its order: intensity [n], multiplicities [n, 4] and per stream the donor
    events drawn (indices into the stream's files laid end to end, in draw order: the owners are
    repeat(arange(n), mult[:, js])), and the updated cursor."""
    rates = law.rates()
    inten = law.intensity(rng, n)
    mult = rng.poisson(inten[:, None] * np.array([rates[s] for s in STREAMS])[None, :])
    cursor = dict(cursor or {})
    donors = []
    for js, s in enumerate(STREAMS):
        plist = pools.get(s, [])
        if not plist:
            raise ValueError(f"no pool for stream {s}")
        nev = int(sum(p.nevents for p in plist))
        total = int(mult[:, js].sum())
        if approx.pool_mode == "randomReplace":
            donor = rng.integers(nev, size=total)
        elif approx.pool_mode == "sequential":
            c = cursor.get(s, int(rng.integers(nev)))
            donor = (c + np.arange(total)) % nev
            cursor[s] = int((c + total) % nev)
        else:
            raise ValueError("pool_mode: randomReplace or sequential")
        donors.append(donor)
    return inten, mult, donors, cursor


def overlay(pools, n, mult, donors):
    """The donors' steps of ``draw_donors`` overlaid on their microbunches: steps sorted by event (stable), within an
    event by stream, then pool file, then draw order, each donor's steps in pool order."""
    cols, evs = [], []
    for js, s in enumerate(STREAMS):
        plist = pools[s]
        sizes = np.array([p.nevents for p in plist], np.int64)
        base = np.r_[0, np.cumsum(sizes)]
        donor = donors[js]
        owner = np.repeat(np.arange(n), mult[:, js])
        f = np.searchsorted(base, donor, side="right") - 1
        local = donor - base[f]
        for ip, p in enumerate(plist):
            sel = f == ip
            if not sel.any():
                continue
            a, b = p.first[local[sel]], p.first[local[sel] + 1]
            cnt = b - a
            if cnt.sum() == 0:
                continue
            idx = np.repeat(a - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
            cols.append({k: v[idx] for k, v in p.steps.items()})
            evs.append(np.repeat(owner[sel], cnt))
    if cols:
        steps = {k: np.concatenate([c[k] for c in cols]) for k in cols[0]}
        ev = np.concatenate(evs)
    else:
        steps = {k: np.zeros(0) for k in (*CRV_FIELDS, "pdg")}
        ev = np.zeros(0, np.int64)
    o = np.argsort(ev, kind="stable")
    steps = {k: v[o] for k, v in steps.items()}
    steps.update(run=np.ones(len(o), np.int64), subrun=np.zeros(len(o), np.int64), event=ev[o].astype(np.int64))
    return steps


def event_timing(n, rng, law=StockLaw(), phase0=None):
    """onspill.EventTiming of n microbunches: MC bunch time -T + phase (EventWindowMarkerProducer: phase cycles in
    -clock/bins steps from a random initial phase per run), reconstructed = MC + N(0, err), length 68 or 67 ticks."""
    from crvfastsim import onspill
    phase0 = -rng.random() if phase0 is None else phase0
    shift = -law.clock / law.onspill_bins
    ph = phase0 * law.clock + (np.arange(n) % law.onspill_bins) * shift
    ph = np.where(ph < -law.clock, ph + law.clock, ph)
    length = np.where(ph < -law.clock - shift, (law.max_ticks - 1) * law.clock, law.max_ticks * law.clock)
    mc = -law.t_dr_marker + ph
    reco = mc + rng.normal(0.0, law.reco_pbtime_err, n)
    keys = np.column_stack([np.ones(n, np.int64), np.zeros(n, np.int64), np.arange(n, dtype=np.int64)])
    return onspill.EventTiming(keys, mc, reco, length, law.period)


# ------------------------------------------------------------------------------------------------------------ response
def setup(rc_name="run2_v09_mdc2025bj", approx=Approximations()):
    """(rc, geom, counters_cfg, cond, cfg, tabs, pmap) for the onspill chain."""
    from crvfastsim import runconfig
    from crvfastsim.response import lookup, photons_jax, sipm
    rc = runconfig.get(rc_name)
    geom, counters = rc.geometry(), rc.counters_cfg()
    if not approx.nominal_conditions:
        raise NotImplementedError("stock DB conditions: export MDC2020_best CRVCalib/CRVPhoton first")
    cond = runconfig.nominal_conditions(geom)
    cfg = rc.chain_config(jax=True)
    cfg = dataclasses.replace(cfg, sipm=dataclasses.replace(cfg.sipm, thermal_rate=1e-4 if approx.thermal_noise
                                                             else 0.0))
    with lookup.pinned(rc.asset_pin_map()):
        tabs, pmap = photons_jax.load_device_tables(cfg.response), sipm.photon_map()
    return rc, geom, counters, cond, cfg, tabs, pmap


def _frame(steps, rows):
    import pandas as pd
    return pd.DataFrame({k: steps[k][rows] for k in (*IDS, *CRV_FIELDS)})


def _rss_gb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # Linux: kB
    except Exception:  # pragma: no cover
        return float("nan")


def respond(steps, timing, env, seed, chunk=64, timers=None, verbose=False):
    """Mixed steps -> coincidence table (ev, stype, time, tstart, tend, pe, nhits, nlayers, pe_layer [n, 4],
    pe_side [n, 8], pos [n, 3] Mu2e frame, bar of the first member). Events are timing rows."""
    import jax
    from crvfastsim import onspill
    rc, geom, counters, cond, cfg, tabs, pmap = env
    ev = np.asarray(steps["event"], np.int64)
    n = len(timing.keys)
    outs = []
    timers = timers if timers is not None else {}
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        rows = np.arange(np.searchsorted(ev, a), np.searchsorted(ev, b))
        t = onspill.EventTiming(timing.keys[a:b], timing.mc_pbtime[a:b], timing.reco_pbtime[a:b],
                                timing.event_length[a:b], timing.period)
        rng = np.random.default_rng(np.random.SeedSequence([seed, a]))
        out = onspill.run(_frame(steps, rows), steps["pdg"][rows].astype(np.int64), geom, cond, cfg, rng, timing=t,
                          counters_cfg=counters, key=jax.random.fold_in(jax.random.key(seed), a), tabs=tabs,
                          pmap=pmap, timers=timers, detail=True)
        if verbose:
            print(json.dumps({"chunk": [a, b], "steps": int(len(rows)), "charges": int(len(out["Q"]["time"])),
                              "digis": int(len(out["D"]["adc"])) if "adc" in out["D"] else None,
                              "max_rss_gb": round(_rss_gb(), 2)}), flush=True)
        for c in out["clusters"]:
            c = dict(c)
            c["cl_event"] = np.asarray(c["cl_event"], np.int64) + a
            c["mem_event"] = np.asarray(c["mem_event"], np.int64) + a
            c["pulses"] = dict(c["pulses"], ev=np.asarray(c["pulses"]["ev"], np.int64) + a)
            outs.append(c)
    return coinc_table(outs, geom)


CL = ("cl_event", "cl_type", "cl_pe", "cl_start", "cl_end", "cl_avgtime", "cl_pos", "mem_idx", "mem_event")
PL = ("ev", "idx", "bar", "sipm", "pe")


def _concat(outs):
    """Chunk outputs -> one cluster table (mem_cl renumbered) and one pulse table (cl_start/cl_end kept)."""
    C = {k: [] for k in (*CL, "mem_cl")}
    P = {k: [] for k in PL}
    off = 0
    for o in outs:
        for k in CL:
            C[k].append(np.asarray(o[k]).reshape(-1, 3) if k == "cl_pos" else np.asarray(o[k]))
        C["mem_cl"].append(np.asarray(o["mem_cl"], np.int64) + off)
        off += len(o["cl_event"])
        for k in PL:
            P[k].append(np.asarray(o["pulses"][k]))
    C = {k: (np.concatenate(v) if v else np.zeros((0, 3) if k == "cl_pos" else 0)) for k, v in C.items()}
    return C, {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in P.items()}


def pulse_summary(acc, P):
    """Accumulate a pulse table's count and the sums of its PE and times (and their squares) into acc: the reco pulse
    PE mean, pulses per microbunch and time mean of a route, for comparing routes on the same microbunches."""
    pe, t = np.asarray(P["pe"], float), np.asarray(P["time"], float)
    for k, v in (("pulses", len(pe)), ("pulse_pe_sum", pe.sum()), ("pulse_pe_sq", (pe * pe).sum()),
                 ("pulse_time_sum", t.sum()), ("pulse_time_sq", (t * t).sum())):
        acc[k] = acc.get(k, 0) + (int(v) if k == "pulses" else float(v))
    return acc


def coinc_table(outs, geom):
    C, P = _concat(outs)
    ncl = len(C["cl_event"])
    ev_p = np.asarray(P["ev"], np.int64)
    pkey = ev_p * (1 << 20) + np.asarray(P["idx"], np.int64)
    po = np.argsort(pkey, kind="stable")
    mkey = np.asarray(C["mem_event"], np.int64) * (1 << 20) + np.asarray(C["mem_idx"], np.int64)
    if len(po):
        j = po[np.clip(np.searchsorted(pkey[po], mkey), 0, len(po) - 1)]
        ok = pkey[j] == mkey
    else:
        j, ok = np.zeros(0, np.int64), np.zeros(0, bool)
    j, mcl = j[ok], np.asarray(C["mem_cl"], np.int64)[ok]
    bar = np.asarray(P["bar"], np.int64)[j]
    lay = np.asarray(geom.layer, np.int64)[bar]
    side = np.asarray(P["sipm"], np.int64)[j] % 2
    pe = np.asarray(P["pe"], float)[j]
    nl = max(4, int(np.max(geom.layer)) + 1)     # designs may have more than 4 layers
    pel = np.zeros((ncl, nl))
    np.add.at(pel, (mcl, lay), pe)
    pes = np.zeros((ncl, 2 * nl))
    np.add.at(pes, (mcl, lay * 2 + side), pe)
    lh = np.zeros((ncl, nl), bool)
    lh[mcl, lay] = True
    firstbar = np.full(ncl, -1, np.int64)
    u, i0 = np.unique(mcl, return_index=True)       # each cluster's first member
    firstbar[u] = bar[i0]
    return dict(ev=np.asarray(C["cl_event"], np.int64), stype=np.asarray(C["cl_type"], np.int64),
                time=np.asarray(C["cl_avgtime"], float), tstart=np.asarray(C["cl_start"], float),
                tend=np.asarray(C["cl_end"], float), pe=np.asarray(C["cl_pe"], float),
                nhits=np.bincount(mcl, minlength=ncl).astype(np.int64), nlayers=lh.sum(1).astype(np.int64),
                pe_layer=pel, pe_side=pes, pos=np.asarray(C["cl_pos"], float).reshape(-1, 3), bar=firstbar)


# ------------------------------------------------------------------------------------------------------------ ladder
def deadtime_ladder(coinc, n, t_trk_pool, rng, counters, approx=Approximations(), dtype=np.float64):
    """Ladder over n fast microbunches, each paired with approx.tracks_per_bunch stock track times drawn from
    t_trk_pool (the stock selected tracks' entrance times). The pairing is independent: the coincidences of a
    microbunch do not depend on its conversion electron."""
    sm = SectorMap(counters)
    c = sm.annotate(dict(coinc), frame="mu2e")
    m = int(approx.tracks_per_bunch)
    t = rng.choice(np.asarray(t_trk_pool, float), size=n * m, replace=True)
    rows = np.arange(n * m)
    rep = {k: (np.repeat(v, m, axis=0) if np.ndim(v) else v) for k, v in c.items()}
    rep["ev"] = (np.repeat(c["ev"], m) * m + np.tile(np.arange(m), len(c["ev"]))).astype(np.int64)
    lad = L.ladder(rows, t, rep, sm.names, dtype=dtype)
    # binomial errors on n * m pairs understate the error: the bunch, not the pair, is the independent unit
    for r in lad.values():
        r["err_bunch"] = float(r["err"] * np.sqrt(m)) if np.isfinite(r["err"]) else float("nan")
    return lad, sm.names, c


def per_bunch_rates(coinc, n, names):
    """Coincidences per microbunch per sector (all times), the pool-independent check against the stock skim."""
    s = np.asarray(coinc["sector"], np.int64)
    cnt = np.bincount(s[s >= 0], minlength=len(names))
    return {nm: float(cnt[i] / n) for i, nm in enumerate(names)}


# ------------------------------------------------------------------------------------------------------------ CLI
def _pools_from_manifest(path):
    """manifest JSON: [{"stream": ..., "root": ..., "log": ...}, ...] -> {stream: [Pool]}."""
    out = {}
    for e in json.loads(Path(path).read_text()):
        out.setdefault(e["stream"], []).append(load_pool(e["root"], e["log"], e["stream"]))
    return out


def _ladder_rep(lad):
    return {k: dict(total=v["total"], err=v["err"], err_bunch=v["err_bunch"], sector=v["sector"],
                    sector_err=v["sector_err"]) for k, v in lad.items()}


SWAP_ENERGY_INDICATIVE = 0.90   # a swapped module keeping less of the stock deposit energy removes enough
                                # scintillator that the stock showers no longer match: in scope, but indicative
SWAP_COVERAGE_MIN = 0.98   # every swapped module's volume inside stock scintillator, and the global coverage:
                           # re-binning is exact above this (designmc module docstring); below, new transport. The
                           # per-module energy coverage is reported: deposits in the design's own new gaps are
                           # dropped as in a segment gap, a property of the design, not a missing transport


def _design_response(text):
    """designmc.DesignResponse from --design-response JSON (per-sector calibrations as tuples of pairs)."""
    from . import designmc as DM
    fields = json.loads(text)
    for k in ("sector_pe_scale", "sector_t_offset"):
        if k in fields:
            v = fields[k]
            fields[k] = tuple((str(n), float(x)) for n, x in (v.items() if isinstance(v, dict) else v))
    return DM.DesignResponse(**fields)


def _design_setup(a, spec=None, ctx=None):
    """(design geometry, fom.Context, OpticsConfig, DesignResponse, extra) of a design spec ("nominal", a JSON path
    or string of module.Design fields, or {"swap": ...}: _swap_setup; default --design) on the run configuration's
    counters. ctx: a Context to share (its lookup tables load once); extra: {} for a design, the swap's pieces for a
    module swap (with "base_ctx", the Context to share)."""
    from crvfastsim import runconfig
    from ..design import fom as F
    from ..design import module as M
    from ..design import optics as O
    from . import designmc as DM
    rc = runconfig.REGISTRY[a.rc]
    spec = spec if spec is not None else (a.design or "nominal")
    if isinstance(spec, dict) and "swap" in spec:
        return _swap_setup(a, spec["swap"], ctx)
    if isinstance(spec, dict):
        fields = spec
    elif spec == "nominal":
        fields = {}
    else:
        p = Path(spec)
        fields = json.loads(p.read_text() if p.exists() else spec)
    design = M.Design(**fields)
    ctx = ctx or F.Context(counters=rc.counters, sectors=dict(rc.sectors), cuts=dict(rc.cuts),
                           native_lookup_dir=a.native_lookup_dir)
    dg = M.build(design, ctx.counters, {n: s.yield_per_mev for n, s in ctx.sectors.items()})
    optics = O.OpticsConfig(photon_yield_scale=rc.photon_yield_scale, table_mode=a.table_mode)
    return dg, ctx, optics, _design_response(a.design_response), {}


def _swap_setup(a, sp, ctx=None):
    """_design_setup of a module swap (design.swap) on the stock design: sp = {"modules": "S.m<i>,...", "n_swap": n
    (the first n; default all), "rep": swap.Replacement dict (or a list, one per module), "mixed": "either" | "alone"
    | "slots" (designmc.swap_searches; default "either"), "ref_prism": [thickness, base] of the native prism tables
    for reference-scaled prisms}. Native tables come from --native-lookup-dir."""
    from crvfastsim import runconfig
    from ..design import fom as F
    from ..design import module as M
    from ..design import optics as O
    from ..design import swap as S
    from . import designmc as DM
    rc = runconfig.REGISTRY[a.rc]
    ctx = ctx or F.Context(counters=rc.counters, sectors=dict(rc.sectors), cuts=dict(rc.cuts),
                           native_lookup_dir=a.native_lookup_dir)
    dg0 = M.build(M.Design(), ctx.counters, {n: s.yield_per_mev for n, s in ctx.sectors.items()})
    mods = S.parse_modules(sp["modules"])
    mods = mods[:int(sp["n_swap"])] if sp.get("n_swap") else mods
    rj = sp.get("rep", {})
    reps = [S.Replacement.from_dict(x) for x in (rj if isinstance(rj, list) else [rj] * len(mods))]
    sw = S.build(dict(zip(mods, reps)), dg0, ctx.counters)
    sctx = S.context(ctx, sw)
    ref = tuple(float(x) for x in sp["ref_prism"]) if sp.get("ref_prism") else None
    mixed = sp.get("mixed", "either")
    searches = DM.swap_searches(sw, sctx, ctx.counters, F.sector_type_groups(ctx.counters), mixed)

    def pe_fn(idx, pos, p, cfg, dtype, times=None, n_samples=O.N_SAMPLES):
        return S.sector_pe(sw, sctx, idx, pos, p, cfg, dtype, times=times, ref_prism=ref, n_samples=n_samples)

    optics = O.OpticsConfig(photon_yield_scale=rc.photon_yield_scale, table_mode=a.table_mode)
    extra = dict(sw=sw, dg0=dg0, searches=searches, pe_fn=pe_fn, base_ctx=ctx, step_cov={},
                 swap=dict(sp, mixed=mixed, n_swapped=len(mods),
                           replacements=[r.as_dict() for r in reps], searches=len(searches)),
                 volume_inside=DM.swap_volume_inside(sw, dg0))
    return sw.dg, sctx, optics, _design_response(a.design_response), extra


def _design_setups(a):
    """[(name, _design_setup)] of --designs (JSON {name: fields or "nominal"}) or of --design; one shared Context."""
    if a.designs is not None:
        specs = json.loads(Path(a.designs).read_text())
    elif a.design or a.design_only:
        specs = {"design": a.design or "nominal"}
    else:
        return []
    out, ctx = [], None
    for name, spec in specs.items():
        st = _design_setup(a, spec, ctx)
        ctx = st[4].get("base_ctx", st[1])
        out.append((name, st))
    return out


def _precision():
    """The device precision module through mu2efastsim, so MU2EFS_DEVICE_FLOAT applies (importing
    hepsimkernels.precision first reads the unprefixed setting and fixes float32 for the whole process)."""
    from mu2efastsim import precision
    return precision


def _parser():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pools", type=Path, required=True, help="manifest JSON of dumped pool files")
    ap.add_argument("--tracks", type=Path, required=True, help="npz with t_trk: stock selected track times")
    ap.add_argument("--bunches", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=1000, help="microbunches mixed and responded per batch")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--rc", default="run2_v09_mdc2025bj")
    ap.add_argument("--pool-mode", default="randomReplace")
    ap.add_argument("--no-thermal", action="store_true")
    ap.add_argument("--tracks-per-bunch", type=int, default=8)
    ap.add_argument("--save-coinc", type=Path)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--design", help="design.module.Design fields as JSON (a file or inline), or 'nominal': also "
                                     "run the per-design deposit response (designmc) on the same mixed bunches")
    ap.add_argument("--design-only", action="store_true", help="skip the full chain (designs off the stock layout)")
    ap.add_argument("--design-finder", choices=("numpy", "jax"), default="numpy",
                    help="coincidence finder of the design MC (design pulses overflow the JAX tiers: NumPy is faster)")
    ap.add_argument("--designs", type=Path, default=None,
                    help="JSON {name: Design fields or \"nominal\"}: every design on the same bunches and response draws")
    ap.add_argument("--design-response", default="{}", help="designmc.DesignResponse fields as JSON")
    ap.add_argument("--table-mode", default="scaled", help="design optics: scaled stock tables or native tables")
    ap.add_argument("--native-lookup-dir", default=None)
    ap.add_argument("--intensity-from", type=Path, default=None,
                    help="npz with 'nprotons': resample these intensities (the reference sample's) instead of the law")
    return ap


def main(argv=None):
    a = _parser().parse_args(argv)
    precision = _precision()
    fdt = np.dtype(precision.NAME).type   # host arithmetic of the design MC and the ladder follows the device precision
    approx = Approximations(pool_mode=a.pool_mode, thermal_noise=not a.no_thermal,
                            tracks_per_bunch=a.tracks_per_bunch)
    t0 = time.perf_counter()
    pools = _pools_from_manifest(a.pools)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    env = None if a.design_only else setup(a.rc, approx)
    t_setup = time.perf_counter() - t0
    dsns = _design_setups(a)
    # the design arm's finder follows the stock model of the run configuration, as the stock arm (setup: rc.finder())
    from crvfastsim import runconfig
    from crvfastsim.reco import coinc as C
    design_finder = C.FINDER_MODELS[runconfig.REGISTRY[a.rc].offline_model]
    dparts = {nm: [] for nm, _ in dsns}
    dtimers = {nm: {} for nm, _ in dsns}
    kept = {nm: 0.0 for nm, _ in dsns}
    tot_e = 0.0
    rng = np.random.default_rng(a.seed)
    law = StockLaw(empirical=tuple(np.load(a.intensity_from)["nprotons"].astype(np.int64).tolist())
                   if a.intensity_from else None)
    parts, n_steps, t_mix, t_resp, timers, cursor, inten_all, mult_all = [], 0, 0.0, 0.0, {}, None, [], []
    timing_all = event_timing(a.bunches, rng, law)
    for b0 in range(0, a.bunches, a.batch):
        b1 = min(b0 + a.batch, a.bunches)
        t0 = time.perf_counter()
        steps, inten, mult, cursor = draw(pools, b1 - b0, rng, law, approx, cursor)
        t_mix += time.perf_counter() - t0
        n_steps += len(steps["event"])
        inten_all.append(inten), mult_all.append(mult)
        from crvfastsim import onspill
        tm = onspill.EventTiming(timing_all.keys[:b1 - b0], timing_all.mc_pbtime[b0:b1],
                                 timing_all.reco_pbtime[b0:b1], timing_all.event_length[b0:b1], law.period)
        t0 = time.perf_counter()
        if a.verbose:
            per = np.bincount(steps["event"], minlength=b1 - b0)
            print(json.dumps({"batch": [b0, b1], "steps": int(per.sum()),
                              "steps_per_bunch_q": np.quantile(per, [0.1, 0.5, 0.9, 1.0]).tolist(),
                              "donors_mean": mult.mean(0).round(1).tolist(), "max_rss_gb": round(_rss_gb(), 2)}),
                  flush=True)
        c = respond(steps, tm, env, a.seed + b0, a.chunk, timers, a.verbose) if env is not None else None
        t_resp += time.perf_counter() - t0
        if c is not None:
            c["ev"] = c["ev"] + b0
            parts.append(c)
        if dsns:
            from . import designmc as DM
            tot_e += float(np.sum(steps["edep"]))
        for nm, (dg, ctx, optics, dcfg, ex) in dsns:
            t0 = time.perf_counter()
            drng = np.random.default_rng(np.random.SeedSequence([a.seed, b0, 1]))   # common draws for every design
            cd, cov = DM.respond(steps, tm, dg, ctx, optics, drng, dcfg, a.chunk,
                                 use_jax=a.design_finder == "jax", timers=dtimers[nm], dtype=fdt,
                                 searches=ex.get("searches"), pe_fn=ex.get("pe_fn"), finder=design_finder)
            if "sw" in ex:
                DM.swap_step_coverage(steps, ex["sw"], ex["dg0"], ex["step_cov"])
            kept[nm] += cov * float(np.sum(steps["edep"])) if np.isfinite(cov) else 0.0
            dtimers[nm]["response_s"] = dtimers[nm].get("response_s", 0.0) + time.perf_counter() - t0
            cd["ev"] = cd["ev"] + b0
            dparts[nm].append(cd)
        print(json.dumps({"bunches_done": b1, "coinc": int(len(c["ev"])) if c is not None else None,
                          **({"design_coinc": {nm: int(len(dparts[nm][-1]["ev"])) for nm, _ in dsns},
                              "design_s": {nm: round(dtimers[nm]["response_s"], 1) for nm, _ in dsns}}
                             if dsns else {}),
                          "response_s": round(t_resp, 1),
                          "max_rss_gb": round(_rss_gb(), 2),
                          **({"stages_s": {k: round(v, 1) for k, v in timers.items()
                                           if k.endswith("_s") and isinstance(v, float)}} if a.verbose else {})}),
              flush=True)
    t_trk = np.load(a.tracks)["t_trk"]
    from crvfastsim import runconfig
    counters = runconfig.REGISTRY[a.rc].counters
    if parts:
        coinc = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        lad, names, coinc = deadtime_ladder(coinc, a.bunches, t_trk, np.random.default_rng([a.seed, 2]), counters,
                                            approx, fdt)
    inten = np.concatenate(inten_all)
    mult = np.concatenate(mult_all)
    rep = dict(bunches=a.bunches, rc=a.rc, precision=precision.NAME, approximations=dataclasses.asdict(approx),
               seed=a.seed, steps=n_steps, steps_per_bunch=n_steps / a.bunches,
               intensity_law="empirical" if law.empirical is not None else "lognormal",
               intensity_mean=float(inten.mean()), donors_per_bunch=dict(zip(STREAMS, mult.mean(0).tolist())),
               pool_events={s: int(sum(p.nevents for p in v)) for s, v in pools.items()},
               timing_s=dict(load=t_load, setup=t_setup, mix=t_mix, response=t_resp))
    if parts:
        rep.update(coinc=int(len(coinc["ev"])), bunches_per_s_response=a.bunches / t_resp if t_resp else None,
                   stages=timers, coinc_per_bunch=per_bunch_rates(coinc, a.bunches, names),
                   unassigned=float(np.mean(coinc["sector"] < 0)) if len(coinc["sector"]) else 0.0,
                   ladder=_ladder_rep(lad))
    dcs = {}
    for nm, st in dsns:
        dc = {k: np.concatenate([p[k] for p in dparts[nm]]) for k in dparts[nm][0]}
        dlad, dnames, dc = deadtime_ladder(dc, a.bunches, t_trk, np.random.default_rng([a.seed, 2]), counters, approx,
                                           fdt)
        dcs[nm] = dc
        block = dict(design=dataclasses.asdict(st[0].design), response=dataclasses.asdict(st[3]),
                     finder=a.design_finder,
                     table_mode=a.table_mode, coverage=kept[nm] / tot_e if tot_e > 0 else None,
                     coinc=int(len(dc["ev"])), stages=dtimers[nm],
                     bunches_per_s_response=a.bunches / dtimers[nm]["response_s"],
                     coinc_per_bunch=per_bunch_rates(dc, a.bunches, dnames),
                     unassigned=float(np.mean(dc["sector"] < 0)) if len(dc["sector"]) else 0.0,
                     ladder=_ladder_rep(dlad))
        ex = st[4]
        if "sw" in ex:
            mc = {n: dict(energy=(v[0] / v[1]) if v[1] > 0 else None, energy_total_mev=v[1],
                          volume_inside=ex["volume_inside"][n]) for n, v in ex["step_cov"].items()}
            vol = min([m["volume_inside"] for m in mc.values()] or [1.0])
            en = min([m["energy"] for m in mc.values() if m["energy"] is not None] or [1.0])
            glob = block["coverage"] if block["coverage"] is not None else 1.0
            # "either": a coincidence on a module searched alone is also found by the slots search, so coinc and
            # coinc_per_bunch count it twice; the ladder (vetoed events) does not
            block.update(coinc_counts_both_searches=len(ex["searches"]) > 1)
            block.update(swap=ex["swap"], module_coverage=mc, module_volume_inside_min=vol, module_energy_min=en,
                         in_scope=bool(vol >= SWAP_COVERAGE_MIN and glob >= SWAP_COVERAGE_MIN),
                         indicative=bool(en < SWAP_ENERGY_INDICATIVE))
        if a.designs is None:
            rep["design"] = block
        else:
            rep.setdefault("designs", {})[nm] = block
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    if a.save_coinc and parts:
        np.savez_compressed(a.save_coinc, n=a.bunches, **{k: v for k, v in coinc.items()})
    for nm, dc in dcs.items():
        if a.save_coinc:
            suffix = "_design" if a.designs is None else f"_design_{nm}"
            np.savez_compressed(a.save_coinc.with_name(a.save_coinc.stem + suffix + ".npz"), n=a.bunches, **dc)
    print(json.dumps({k: rep.get(k) for k in ("bunches", "steps_per_bunch", "coinc", "bunches_per_s_response")}))
    if parts:
        print(json.dumps({k: v["total"] for k, v in rep["ladder"].items()}))
    blocks = {"design": rep["design"]} if "design" in rep else rep.get("designs", {})
    for nm, blk in blocks.items():
        print(json.dumps({nm: {k: v["total"] for k, v in blk["ladder"].items()}, "coverage": blk["coverage"],
                          "coinc": blk["coinc"]}))


if __name__ == "__main__":
    main()
