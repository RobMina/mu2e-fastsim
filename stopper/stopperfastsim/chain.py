"""W11 S2-S7 at recorded stops: decays thrown again at the stops of an S0-S2 run, then the decay electron through the
stopper (S3a), to and through the tracker (S3b), the tracker digitiser and line reconstruction (S4), the calorimeter
entrants and W7 clusters (S5), with each muon's stop tag (S6) kept from the recorded run, and the golden selection
(S7). One row per thrown decay.

Sampling (`sample_stops`): "each" takes every recorded stop once (its natural mix of sign and material: the cosmic
sample); "gun" draws `n` stops of one charge uniformly with replacement (a stop gun at the recorded stop
distribution, as the per-stop fractions of a gun study). Each draw is a new event with its own key (GUN_RUN, the
chunk as subrun, 1.. as event); the recorded stop's key and muon are kept as src_* so errors can be clustered by
stop. S2 (`stops.at_rest`) is thrown again for every draw: decays of one stop are independent given the stop, so
reusing a stop is not an approximation of the decay; the stop distribution is the recorded one.

Readout (S4): t_ref is the stop tag's time t_tag for a tagged stop (the golden path, trigger A) and the true stop time
for an untagged one (read out only for the gun fractions). The clock offset puts [0, hi] after t_ref inside the
digitised window with margins (tracker_reco.trigger_offset with lo = 0), so the golden window [lo, hi] and the gun
window [0, hi] are both read out.

Selections (S7, golden.select): `golden` columns with the tag (G1-G5 after t_tag, DELAYED_NS); `gun_` columns with
every stop counted as tagged at its true stop time and the window [0, hi] (no tag, no delay: the per-stopped-muon
fractions). Accidentals are not modelled.

Calorimeter coverage (S5): W7's per-entrant library (calo_entry.make_calo_chain) holds conversion-electron donors,
e- at ~100 MeV with few below 50 MeV, and no e+. A decay positron's entrant is unsupported (no donor, no cluster:
counts["calo_unsupported"]) and a 10-53 MeV electron draws from the few low-energy donors of its cell, so G5 and
golden are not physics results until S5 has a decay-electron library; the gun cuts G1-G4 do not use the calorimeter.

Photons (S5, `Chain(photons=...)`): S3a's bremsstrahlung and annihilation photons go straight on to the disks
(calo_entry.photon_entrants: uncollided out of the stopper, `photons="uncollided"`, the default; "all" carries every
one out, an upper bound; None leaves them out, as before 2026-12-28) and join their stop's calo event. The e± library
of epm_gun holds no photon donors above a few MeV, so a photon entrant needs a library with photons (epm_gun
photon_fraction) before its clusters mean anything (counts calo_unsupported; W7's own gamma donors are low-energy
shower secondaries). Each photon of at least the threshold takes draws from the run's NumPy stream after S5, so
with photons on, every later draw differs from a run before photons were carried: reproduce such a run with
photons=None (golden --photons none).

Saved entrants (`Chain(keep_entrants=True)`, `golden --save-entrants`): each decay's calorimeter entrants (the S5
input) are returned with the rows, so S5 and G5 can be run again on them with another library (`redo_calo`,
`golden-calo`) without S3a-S4. Only G5 and the calo columns change; G1-G4 come from the saved rows.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from mu2efastsim.tables import KEY

from . import electrons as EL
from . import golden as GD
from . import stops as S
from . import to_tracker as TT
from . import tracker_reco as TR

GUN_RUN = 7011              # run number of the thrown events (keys: GUN_RUN, chunk, 1..n)
MODES = ("each", "gun")
SRC = ["src_run", "src_subrun", "src_event"]
STOP_COLS = ["mukey", "pdg", "charge", "x", "y", "z", "box", "material", "row", "layer", "role", "t", "tagged",
             "t_tag"]


def sample_stops(stops, mode, rng, n=None, charge=None, chunk=1, first=0):
    """Stops to throw decays at, one row per decay with a new event key (see the module docstring).
    stops: S0-S2 stops with S6's tag columns (tag.tag_stops). mode "each": rows [first, first + n) of stops (all
    from first when n is None), each once; "gun": n draws with replacement among the stops of `charge` (+1 mu+, -1
    mu-). Returns KEY, SRC, src_row (row in stops) and STOP_COLS. Events are numbered first + 1, ... in each mode,
    so "each" jobs split by `first` keep distinct keys (give each job its own chunk as well: it seeds the job)."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: one of {MODES}")
    missing = [c for c in KEY + STOP_COLS if c not in stops]
    if missing:
        raise ValueError(f"stops lack {missing} (the S0-S2 stops with the tag columns of tag.tag_stops)")
    if int(first) < 0:
        raise ValueError(f"first {first} < 0")
    if mode == "each":
        stop = len(stops) if n is None else min(len(stops), first + int(n))
        rows = np.arange(int(first), stop)
    else:
        if charge not in (1, -1) or n is None:
            raise ValueError("gun mode needs n and charge +1 or -1")
        pool = np.flatnonzero(stops["charge"].to_numpy() == charge)
        if not len(pool):
            raise ValueError(f"no stops of charge {charge}")
        rows = pool[rng.integers(0, len(pool), int(n))]
    if not len(rows):
        raise ValueError(f"no decays to throw: mode {mode}, first {first}, n {n}, {len(stops)} stops")
    src = stops.iloc[rows]
    out = pd.DataFrame({"run": GUN_RUN, "subrun": int(chunk), "event": np.arange(int(first) + 1, int(first) + len(rows) + 1,
                                                                             dtype=np.int64)})
    for k, c in zip(KEY, SRC):
        out[c] = src[k].to_numpy()
    out["src_row"] = rows
    for c in STOP_COLS:
        out[c] = src[c].to_numpy()
    out["tagged"] = _bool(out["tagged"])
    return out


def _bool(s):
    """A column as a NumPy bool array, NA as False."""
    return pd.array(s, dtype="boolean").fillna(False).to_numpy(bool)


def readout_ref(decays):
    """S4 t_ref per event (KEY + t_ref): t_tag for a tagged stop, the true stop time t otherwise."""
    tagged = _bool(decays["tagged"]) & np.isfinite(decays["t_tag"].to_numpy(float))
    return decays[KEY].assign(t_ref=np.where(tagged, decays["t_tag"].to_numpy(float), decays["t"].to_numpy(float)))


def gun_view(decays):
    """The decays as S7 sees them for the gun fractions: every stop tagged at its true stop time."""
    return decays.assign(tagged=True, t_tag=decays["t"].to_numpy(float))


def _per_event(frame, col, how, name, keys, fill=0):
    """keys (DataFrame KEY) with frame's `col` aggregated by `how` per event as `name` (fill where none)."""
    if frame is None or not len(frame):
        return keys.assign(**{name: fill})
    agg = frame.groupby(KEY).agg(**{name: (col, how)}).reset_index()
    out = keys.merge(agg, on=KEY, how="left")
    out[name] = out[name].fillna(fill)
    if how == "size":
        out[name] = out[name].astype(np.int64)
    return out


class Chain:
    """The stages after S2 for one placed stopper: built once, run on batches of decays (`run`).

    stack: the placed stack (as `stops` ran it); geom, interior: the tracker straws and supports
    (trkfastsim.geometry.from_gdml, trkfastsim.sim.steps.TrackerInterior; interior None leaves the supports out);
    dc, rc, drift: the off-spill digitiser conditions, the reco conditions and the drift calibration; calo_geo,
    calo_chain: calo_entry.disk_geometry and calo_entry.make_calo_chain (None: no calo, golden is NA);
    keep_entrants: return each batch's calorimeter entrants (run's info["entrants"]; needs calo_geo);
    photons: "uncollided" (default), "all" or None (module docstring), photon_e_min: their threshold [MeV]."""

    PHOTON_MODES = ("uncollided", "all", None)

    def __init__(self, stack, geom, dc, rc, drift, calo_geo=None, calo_chain=None, interior=None, envelope=None,
                 window_ns=TR.DELAYED_NS, margin_ns=TR.MARGIN_NS, keep_entrants=False, photons="uncollided",
                 photon_e_min=None):
        if keep_entrants and calo_chain is None:
            raise ValueError("keep_entrants needs the calorimeter (calo_geo and calo_chain)")
        if photons not in self.PHOTON_MODES:
            raise ValueError(f"photons {photons!r}: one of {self.PHOTON_MODES}")
        from . import calo_entry as CE
        self.photons = photons
        self.photon_e_min = CE.PHOTON_E_MIN_MEV if photon_e_min is None else float(photon_e_min)
        if not self.photon_e_min >= CE.T_MIN_MEV:
            raise ValueError(f"photon_e_min {self.photon_e_min} MeV: at least S5's T_MIN_MEV {CE.T_MIN_MEV}")
        self.keep_entrants = bool(keep_entrants)
        from trkfastsim.sim import fieldsteps as fs
        self.stack, self.geom, self.interior = stack, geom, interior
        self.dc, self.rc, self.drift = dc, rc, drift
        self.calo_geo, self.calo_chain = calo_geo, calo_chain
        self.envelope = fs.Envelope(geom) if envelope is None else envelope
        self.ew = EL.ElectronWorld(stack)
        self.window = (float(window_ns[0]), float(window_ns[1]))
        self.gun_window = (0.0, self.window[1])
        self.offset = TR.trigger_offset(dc, 0.0, self.window[1], margin_ns)

    def run(self, decays, rng, key):
        """S3a-S7 for `decays` (sample_stops rows after stops.at_rest; one stop per event). rng: NumPy Generator;
        key: jax PRNG key for the calo chain. Returns (one row per decay, counts and stage seconds)."""
        sec = {}
        counts = {"decays": len(decays)}
        dec = decays.reset_index(drop=True)
        keys = dec[KEY]
        t = time.perf_counter()
        el, photons, _ = EL.leave_stopper(dec, self.ew, rng)
        sec["s3a"] = time.perf_counter() - t
        counts["electrons"] = len(el)
        t = time.perf_counter()
        start, missed = TT.start_states(el, dec, self.envelope, rng)
        steps, final = TT.through_tracker(start, self.geom, rng, self.envelope, self.interior)
        sec["s3b"] = time.perf_counter() - t
        counts.update(missed_envelope=int(missed), at_envelope=len(start), straw_steps=len(steps))
        t = time.perf_counter()
        tref = readout_ref(dec)
        sh = TR.shift_to_window(steps, tref, self.offset)
        out_w = TR.outside_window(sh, self.dc) if len(sh) else np.zeros(0, bool)
        counts["steps_outside_window"] = int(out_w.sum())
        ev = TR.event_keys(sh)
        stages = {}
        tb, digis, _ = TR.reconstruct(sh, ev, self.dc, self.rc, self.drift, rng, stages=stages)
        tracks = TR.track_frame(tb, ev)
        sec["s4"] = time.perf_counter() - t
        t = time.perf_counter()
        clusters = ent = None
        if self.calo_chain is not None:
            from . import calo_entry as CE
            ent, cmiss = CE.entrants_from_tracker(final, self.calo_geo, rng)
            if self.photons is not None:
                pent, pc = CE.photon_entrants(photons, dec, self.ew, self.calo_geo, rng, e_min=self.photon_e_min,
                                              attenuate=self.photons == "uncollided", pad=EL.PAD_MM)
                counts.update({k if k == "photons" else f"photon_{k}": v for k, v in pc.items()},
                              photon_entrants=len(pent))
                if len(pent):
                    ent = pd.concat([ent, pent], ignore_index=True) if len(ent) else pent
            clusters, cc = CE.clusters(ent, self.calo_chain, key)
            counts.update(calo_missed=int(cmiss), **{f"calo_{k.removeprefix('calo_')}": int(v) for k, v in cc.items()})
        sec["s5"] = time.perf_counter() - t
        t = time.perf_counter()
        gold = GD.select(dec, tracks, clusters, self.stack, tref, self.offset, window_ns=self.window)
        gun = GD.select(gun_view(dec), tracks, clusters, self.stack, tref, self.offset, window_ns=self.gun_window)
        sec["s7"] = time.perf_counter() - t

        out = dec.copy()
        e = el.set_index("stop") if len(el) else pd.DataFrame()
        idx = np.arange(len(dec))
        out["e_escaped"] = (e["escaped"].reindex(idx).fillna(False).astype(bool).to_numpy() if len(e)
                            else np.zeros(len(dec), bool))
        out["e_T_exit"] = e["T"].reindex(idx).to_numpy() if len(e) else np.nan
        for c in (sorted(c for c in e.columns if c.startswith("edep_")) if len(e) else []):
            out[c] = e[c].reindex(idx).fillna(0.0).to_numpy()
        at_env = np.zeros(len(dec), bool)
        at_env[start["stop"].to_numpy(int)] = True
        out["at_envelope"] = at_env
        per = keys.copy()
        per = _per_event(sh, "t", "size", "straw_steps", per)
        n_digi = np.zeros(len(ev), np.int64)
        n_tc = np.zeros(len(ev), np.int64)
        if digis is not None and len(ev):
            n_digi = np.bincount(np.asarray(digis["ev"], np.int64), minlength=len(ev))
            tc = stages.get("clusters")
            if tc is not None and len(tc["ev"]):
                n_tc = np.bincount(np.asarray(tc["ev"], np.int64), minlength=len(ev))   # tc["ev"]: digi event
        evf = pd.DataFrame(ev, columns=KEY).assign(digis=n_digi, time_clusters=n_tc)
        per = per.merge(evf, on=KEY, how="left").fillna({"digis": 0, "time_clusters": 0})
        per = per.astype({"digis": np.int64, "time_clusters": np.int64})
        good = tracks[tracks["goodfit"].astype(bool)] if len(tracks) else tracks
        per = _per_event(tracks, "goodfit", "size", "lines", per)
        per = _per_event(good, "goodfit", "size", "good_lines", per)
        if clusters is not None:
            per = _per_event(clusters, "e_mev", "max", "calo_e_max", per, fill=0.0)
        out = out.merge(per, on=KEY, how="left")
        g = gold.drop(columns=["t_tag"])
        out = out.merge(g, on=KEY, how="left")
        gn = gun.drop(columns=["t_tag"]).rename(columns={c: f"gun_{c}" for c in gun.columns if c not in KEY})
        out = out.merge(gn, on=KEY, how="left")
        if clusters is None:                                    # no calo: G5 and golden are NA, not 0
            counts["golden"] = counts["gun_golden"] = None
        else:
            counts["golden"] = int(_bool(out["golden"]).sum())
            counts["gun_golden"] = int(_bool(out["gun_golden"]).sum())
        info = {"counts": counts, "seconds": sec}
        if self.keep_entrants:
            info["entrants"] = ent
        return out, info


def run_decays(chain, picks, rng, key, batch=5000):
    """stops.at_rest on the picks (sample_stops rows) and Chain.run in batches of `batch` decays (one jax key split
    per batch). Returns (rows, totals: counts summed, seconds summed per stage, s2 included)."""
    import jax
    rows, ents, tot = [], [], {"counts": {}, "seconds": {}}
    for i in range(0, len(picks), int(batch)):
        p = picks.iloc[i:i + int(batch)]
        t = time.perf_counter()
        d = S.at_rest(p.reset_index(drop=True), rng)
        s2 = time.perf_counter() - t
        key, sub = jax.random.split(key)
        r, c = chain.run(d, rng, sub)
        rows.append(r)
        if c.get("entrants") is not None and len(c["entrants"]):
            ents.append(c["entrants"])
        for k, v in c["counts"].items():
            tot["counts"][k] = None if v is None else tot["counts"].get(k, 0) + v
        c["seconds"]["s2"] = s2
        for k, v in c["seconds"].items():
            tot["seconds"][k] = tot["seconds"].get(k, 0.0) + v
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    edep = [c for c in out.columns if c.startswith("edep_")]
    if edep:                                   # a piece no electron of a batch touched has no column in that batch
        out[edep] = out[edep].fillna(0.0)
    if getattr(chain, "keep_entrants", False):                # a chain without the option keeps none
        tot["entrants"] = pd.concat(ents, ignore_index=True) if ents else None
    return out, tot


CALO_COLS = ("g5_calo", "golden", "calo")


def redo_calo(rows, clusters, window_ns, gun_window_ns):
    """G5 again on saved rows (Chain.run's per-decay table) with new S5 clusters (DataFrame KEY + e_mev + t, event
    clock, e.g. calo_entry.clusters on the saved entrants). Returns (rows with g5_calo, golden, calo, their gun_
    columns and calo_e_max replaced, counts golden and gun_golden). G1-G4 are the saved ones; the windows are the
    original run's (its summary's window_ns and gun_window_ns)."""
    if clusters is None:
        raise ValueError("redo_calo needs clusters (an empty frame for none)")
    out = rows.copy()
    gold = GD.calo_cuts(out[KEY + ["t_tag", "g1_tag", "g4_pointing"]].copy(), clusters, window_ns)
    gun = out[KEY].assign(t_tag=out["t"].to_numpy(float), g1_tag=_bool(out["gun_g1_tag"]),
                          g4_pointing=_bool(out["gun_g4_pointing"]))
    gun = GD.calo_cuts(gun, clusters, gun_window_ns)
    for col in CALO_COLS:                                      # nullable boolean, as select writes them
        out[col] = gold[col].array
        out["gun_" + col] = gun[col].array
    e_max = _per_event(clusters, "e_mev", "max", "calo_e_max", out[KEY], fill=0.0)
    out["calo_e_max"] = e_max["calo_e_max"].to_numpy(float)
    counts = {"golden": int(_bool(out["golden"]).sum()), "gun_golden": int(_bool(out["gun_golden"]).sum())}
    return out, counts
