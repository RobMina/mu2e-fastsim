"""The art end of the fast cosmic chain: the kept events as tables for art, and their read-back from an EventNtuple.

The device keeps events in the form of the upstream split cosmic stage 2 (Mu2e/Production JobConfig/cosmic,
FamilySplitSource of Mu2e/Offline): one event per interaction family, numbered ``ev = n * STRIDE + j`` (``j = 0`` the
stripped event, everything outside the families, at ``1 - sum`` of its families' weights, which can be negative;
``j >= 1`` one family each, at its own weight), and each stream (main, mudif) is its own dataset with its own
livetime. ``write_art_tables`` checks the transport's tables against that contract and writes one ROOT file per
stream with TTrees in ``dump/``, which the art job ``cosmic/art/CosmicFastSim/fcl/tables_to_dts.fcl`` reads:

- ``FamilyTableSource`` (source): ``families`` and ``livetime`` -> the events, ``EventWeight`` "FamilySplit" and the
  SubRun ``CosmicLivetime`` "CosmicResampler:mixed" (and ``GenEventCount`` "genCounter" with a ``gen_count`` column);
- ``StrawGasStepsFromTable`` (label compressDetStepMCs): ``particles``, ``gen``, ``sgsteps``, ``crvsteps``,
  ``calosteps``, ``surfsteps``, ``trajpts`` -> SimParticles, GenParticles, StrawGasSteps, CrvSteps, CaloShowerSteps,
  SurfaceSteps, MCTrajectories, matched by (run, subrun, ev).

Stock digitization, reconstruction and EventNtuple then run unchanged. ``check_ntuple`` reads an EventNtuple made
from such a file back and checks every event's ``evtwt`` FamilySplit and every subrun's ``cosmicLivetime``.

Two producers of these tables exist: the device transport (cosmicfastsim, the families of its W1 split), and
``split_dump``, which splits the events of a dumped official CosmicSignal dts file into synthetic families (the art
round trip on real detector steps). ``synthetic_tables`` makes a small fully synthetic set for the unit tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# FamilySplitSource stride of Mu2e/Production JobConfig/cosmic/prolog.fcl: at most 3,999 families per source event,
# and source event numbers up to 536,869, since EventNtuple stores the event number as a signed 32-bit int.
STRIDE = 4000
INT_MAX = 2**31 - 1
SUB = ["run", "subrun"]
KEY = ["run", "subrun", "ev"]
STREAMS = ("main", "mudif")
# the decay stream's events carry the probability that a muon decays within the forced window (Production#604):
# 1 - exp(-50 ns / 2196.98 ns)
MUDIF_BASE_WEIGHT = 1.0 - np.exp(-50.0 / 2196.98)

FAMILIES, LIVETIME = "families", "livetime"
STEP_TREES = ("sgsteps", "crvsteps", "calosteps", "surfsteps", "trajpts")
EVENT_TREES = ("particles", "gen") + STEP_TREES
# columns StrawGasStepsFromTable reads (others are kept and ignored)
REQUIRED = {
    FAMILIES: ("run", "subrun", "ev", "weight"),
    LIVETIME: ("run", "subrun", "livetime_s"),
    "particles": ("key", "parent", "pdg", "isprim"),
    "gen": ("idx", "pdg", "genid", "x", "y", "z", "px", "py", "pz", "e", "t"),
    "sgsteps": ("plane", "panel", "straw", "shape", "ion", "sp", "eion", "len", "width",
                "x0", "y0", "z0", "x1", "y1", "z1", "px", "py", "pz", "t"),
    "crvsteps": ("bar", "sp", "edep", "x0", "y0", "z0", "x1", "y1", "z1", "px0", "py0", "pz0", "p1", "len", "t0", "t1"),
    "calosteps": ("volume", "sp", "time", "energy_g4", "energy_birks", "momentum_in", "pos_x", "pos_y", "pos_z"),
    "surfsteps": ("surf", "sp", "x0", "y0", "z0", "x1", "y1", "z1", "px", "py", "pz", "t"),
    "trajpts": ("sp", "ipt", "x", "y", "z", "t", "ke"),
}
# the particles' start/end state columns StrawGasStepsFromTable takes together, if any of them is there
PARTICLE_STATE = ("sx", "sy", "sz", "ex", "ey", "ez", "spx", "spy", "spz", "st", "epx", "epy", "epz", "et")


class ArtTableError(ValueError):
    """The tables break the contract of the art injection, worded for the caller."""


def _need(df, tree):
    missing = [c for c in REQUIRED[tree] if c not in df.columns]
    if missing:
        raise ArtTableError(f"{tree}: missing columns {missing}")


def _stream(df, stream, tree):
    """The rows of one stream; a table without a stream column holds one stream only."""
    if "stream" not in df.columns:
        return df
    bad = set(df["stream"].unique()) - set(STREAMS)
    if bad:
        raise ArtTableError(f"{tree}: unknown streams {sorted(bad)}, expected {STREAMS}")
    return df[df["stream"] == stream]


def check_families(families: pd.DataFrame, stride: int = STRIDE, event_weight_sum: float | None = None) -> dict:
    """Check the families table (one row per output event) and return its summary.

    ev = n * stride + j with j < stride, the n and j columns where given; (run, subrun, ev) unique; ev fits the
    EventNtuple int; weights finite (negative allowed: a stripped event whose families add up to more than 1).
    With event_weight_sum, the weights of each source event (run, subrun, n) must add up to it (1 for the main stream,
    MUDIF_BASE_WEIGHT for the decay stream); only for tables that keep every event of a source event.
    """
    _need(families, FAMILIES)
    ev = families["ev"].to_numpy(np.int64)
    w = families["weight"].to_numpy(np.float64)
    if (ev < 0).any() or (ev > INT_MAX).any():
        raise ArtTableError(f"families: ev outside 0..{INT_MAX} (EventNtuple stores an int), e.g. {ev[(ev < 0) | (ev > INT_MAX)][0]}")
    n, j = ev // stride, ev % stride
    for col, want in (("n", n), ("j", j)):
        if col in families.columns:
            got = families[col].to_numpy(np.int64)
            if (got != want).any():
                i = np.flatnonzero(got != want)[0]
                raise ArtTableError(f"families: ev {ev[i]} is not n * {stride} + j ({col} = {got[i]})")
    if not np.isfinite(w).all():
        raise ArtTableError(f"families: {int((~np.isfinite(w)).sum())} weights are not finite")
    if families.duplicated(KEY).any():
        raise ArtTableError(f"families: {int(families.duplicated(KEY).sum())} repeated (run, subrun, ev)")
    src = pd.DataFrame({"run": families["run"].to_numpy(), "subrun": families["subrun"].to_numpy(), "n": n, "w": w})
    sums = src.groupby(["run", "subrun", "n"], sort=False)["w"].sum()
    if event_weight_sum is not None:
        off = np.abs(sums.to_numpy() - event_weight_sum) > 1e-6 * max(1.0, abs(event_weight_sum))
        if off.any():
            raise ArtTableError(f"families: the weights of {int(off.sum())} source events do not add up to "
                                f"{event_weight_sum:g} (e.g. {sums.to_numpy()[off][0]:g})")
    return {"n_events": len(families), "n_source_events": len(sums), "n_family_events": int((j > 0).sum()),
            "n_negative": int((w < 0).sum()), "sum_w": float(w.sum()), "min_w": float(w.min()) if len(w) else 0.0}


def check_livetime(livetime: pd.DataFrame, families: pd.DataFrame | None = None) -> dict:
    """One row per (run, subrun), finite positive livetime_s; every subrun of the families has one."""
    _need(livetime, LIVETIME)
    if livetime.duplicated(SUB).any():
        raise ArtTableError("livetime: a (run, subrun) has two rows")
    lt = livetime["livetime_s"].to_numpy(np.float64)
    if not (np.isfinite(lt) & (lt > 0)).all():
        raise ArtTableError("livetime: livetime_s must be finite and positive in every subrun")
    if families is not None:
        have = pd.MultiIndex.from_frame(livetime[SUB].astype(np.int64))
        need = pd.MultiIndex.from_frame(families[SUB].drop_duplicates().astype(np.int64))
        missing = need.difference(have)
        if len(missing):
            raise ArtTableError(f"livetime: no row for {len(missing)} subruns of the families, e.g. {missing[0]}")
    return {"n_subruns": len(livetime), "livetime_s": float(lt.sum())}


def _with_run_subrun(df, families, tree):
    """Step tables may carry ev only, if ev is unique across the families' subruns: take run, subrun from there."""
    if "ev" not in df.columns:
        raise ArtTableError(f"{tree}: no ev column")
    if "run" in df.columns and "subrun" in df.columns:
        return df
    if families["ev"].duplicated().any():
        raise ArtTableError(f"{tree}: has no run/subrun, and ev repeats across the families' subruns")
    return df.merge(families[KEY], on="ev", how="left", validate="many_to_one")


def check_events(trees: dict, families: pd.DataFrame) -> dict:
    """Every event tree row belongs to a families event; every step's sp is a particle of its event."""
    fam = pd.MultiIndex.from_frame(families[KEY].astype(np.int64))
    parts = trees.get("particles")
    pkeys = None if parts is None else pd.MultiIndex.from_frame(parts[KEY + ["key"]].astype(np.int64))
    counts = {}
    for tree, df in trees.items():
        if df is None:
            continue
        _need(df, tree)
        idx = pd.MultiIndex.from_frame(df[KEY].astype(np.int64))
        bad = ~idx.isin(fam)
        if bad.any():
            raise ArtTableError(f"{tree}: {int(bad.sum())} rows of events that are not in the families, e.g. {idx[bad][0]}")
        if tree in STEP_TREES:
            if pkeys is None:
                raise ArtTableError(f"{tree} without particles")
            sp = pd.MultiIndex.from_frame(pd.concat([df[KEY], df["sp"].rename("key")], axis=1).astype(np.int64))
            orphan = ~sp.isin(pkeys)
            if orphan.any():
                raise ArtTableError(f"{tree}: {int(orphan.sum())} steps point to no particle of their event, e.g. {sp[orphan][0]}")
        counts[tree] = len(df)
    if parts is not None:
        if parts.duplicated(KEY + ["key"]).any():
            raise ArtTableError("particles: a key repeats in one event")
        state = [c for c in PARTICLE_STATE if c in parts.columns]
        if state and len(state) != len(PARTICLE_STATE):
            raise ArtTableError(f"particles: start/end state needs all of {PARTICLE_STATE}, has only {state}")
    return counts


def write_art_tables(path: str, families: pd.DataFrame, livetime: pd.DataFrame, trees: dict, stream: str = "main",
                     stride: int = STRIDE, event_weight_sum: float | None = None) -> dict:
    """Check one stream's tables and write them as the art injection reads them; returns the checks' summary.

    families: ev, run, subrun, weight (+ n, j; scheme and stream are not written). livetime: run, subrun,
    livetime_s (+ stream, primaries, area, low_e, high_e, flux_constant, gen_count). trees: {name: DataFrame} for
    EVENT_TREES, each keyed by ev (+ run, subrun). Text columns are dropped: art reads numbers only.
    """
    from mu2efastsim.tables import write

    if stream not in STREAMS:
        raise ArtTableError(f"stream {stream!r} must be one of {STREAMS}")
    unknown = set(trees) - set(EVENT_TREES)
    if unknown:
        raise ArtTableError(f"unknown trees {sorted(unknown)}; the art injection reads {EVENT_TREES}")
    fam = _stream(families, stream, FAMILIES).sort_values(KEY, kind="stable").reset_index(drop=True)
    live = _stream(livetime, stream, LIVETIME).reset_index(drop=True)
    summary = {"stream": stream, **check_families(fam, stride, event_weight_sum), **check_livetime(live, fam)}
    out = {t: _with_run_subrun(_stream(df, stream, t), fam, t) for t, df in trees.items() if df is not None}
    summary["rows"] = check_events(out, fam)
    numeric = {FAMILIES: fam, LIVETIME: live, **out}
    numeric = {t: df[[c for c in df.columns if pd.api.types.is_numeric_dtype(df[c].dtype)]].reset_index(drop=True)
               for t, df in numeric.items()}
    write(path, numeric, as_ttree=True)
    return summary


# --- tables from an official dts: synthetic families on real detector steps ------------------------------------------

def _descendants(parts: pd.DataFrame, roots: pd.DataFrame) -> pd.DataFrame:
    """(run, subrun, event, key, fam) of every particle at or below a root (roots: run, subrun, event, key, fam)."""
    out = [roots]
    front = roots
    edges = parts[["run", "subrun", "event", "key", "parent"]]
    while len(front):
        kids = edges.merge(front.rename(columns={"key": "parent"}), on=["run", "subrun", "event", "parent"])
        front = kids.drop(columns="parent")
        out.append(front)
    return pd.concat(out, ignore_index=True).drop_duplicates(["run", "subrun", "event", "key"])


def split_dump(dump_paths, rng: np.random.Generator, max_events: int | None = None, max_families: int = 2,
               factor: int = 10, negative_every: int = 5, stride: int = STRIDE):
    """Split the events of a dumped dts file (StrawGasStepTableDumper with writeCosmicTables) into synthetic families.

    In each source event up to max_families daughters of the primary's trunk (the primary and its same-species
    continuations) whose family (the daughter and everything below it) has a tracker step become families at weight
    1/factor; in every negative_every-th source event with two
    families they get 0.75 each, so its stripped event's weight is negative. As upstream, the stripped event holds the
    steps of everything outside the families, a family event those plus the family's own, and every output event the
    whole SimParticle and GenParticle collections of its source event. The weights test the bookkeeping only: they do
    not keep the events' expectation. Returns (families, livetime, trees) for write_art_tables.
    """
    from mu2efastsim.tables import expand, read

    paths = expand(dump_paths if isinstance(dump_paths, (list, tuple)) else [dump_paths])
    raw = {t: pd.concat([read(p, t) for p in paths], ignore_index=True) for t in
           ("particles", "gen", "sgsteps", "crvsteps", "calosteps", "surfsteps", "trajpts", "subruns")}
    src_key = ["run", "subrun", "event"]
    events = raw["particles"][src_key].drop_duplicates().sort_values(src_key).reset_index(drop=True)
    if max_events is not None:
        events = events.iloc[:max_events]
    # source event number n: the dts event number where n * stride + j fits the EventNtuple int, else renumbered
    n = events["event"].to_numpy(np.int64)
    if n.max(initial=0) * stride + stride - 1 > INT_MAX:
        n = events.groupby(SUB).cumcount().to_numpy(np.int64)
    events["n"] = n
    pick = lambda df: df.merge(events[src_key], on=src_key)
    t = {k: pick(v) for k, v in raw.items() if k != "subruns"}
    parts = t["particles"]

    # the trunk: each primary and its continuations of the same species (the stage-2 restart of a stage-1 muon is
    # a daughter of the stage-1 particle); its other daughters are the candidate families, as upstream, where the
    # families are the interactions of the muon and the muon itself is in every output event
    front = parts.loc[parts["isprim"] != 0, src_key + ["key", "pdg"]]
    trunk = [front]
    edges = parts[src_key + ["key", "parent", "pdg"]]
    while len(front):
        kids = edges.merge(front.rename(columns={"key": "parent", "pdg": "ppdg"}), on=src_key + ["parent"])
        front = kids.loc[kids["pdg"] == kids["ppdg"], src_key + ["key", "pdg"]]
        trunk.append(front)
    trunk = pd.concat(trunk, ignore_index=True).drop_duplicates(src_key + ["key"])[src_key + ["key"]]
    cand = edges.merge(trunk.rename(columns={"key": "parent"}), on=src_key + ["parent"])
    cand = cand.merge(trunk.assign(_trunk=True), on=src_key + ["key"], how="left")
    cand = cand.loc[cand["_trunk"].isna(), src_key + ["key"]].copy()
    cand["fam"] = cand["key"]
    members = _descendants(parts, cand)
    hit = members.merge(t["sgsteps"][src_key + ["sp"]].rename(columns={"sp": "key"}).drop_duplicates(), on=src_key + ["key"])
    good = hit[src_key + ["fam"]].drop_duplicates()
    good = good.assign(r=rng.random(len(good))).sort_values(src_key + ["r"])
    good = good[good.groupby(src_key).cumcount() < max_families].drop(columns="r")
    good["j"] = good.groupby(src_key).cumcount() + 1
    nfam = good.groupby(src_key).size().rename("nfam").reset_index()
    events = events.merge(nfam, on=src_key, how="left").fillna({"nfam": 0})
    events["nfam"] = events["nfam"].astype(np.int64)
    neg = (events["nfam"] >= 2) & (np.arange(len(events)) % negative_every == 0)
    good = good.merge(events[src_key + ["n"]].assign(neg=neg.to_numpy()), on=src_key)
    good["weight"] = np.where(good["neg"], 0.75, 1.0 / factor)
    members = members.merge(good[src_key + ["fam", "j"]], on=src_key + ["fam"])[src_key + ["key", "j"]]

    fam_rows = good[src_key + ["n", "j", "weight"]]
    strip = events[src_key + ["n"]].merge(fam_rows.groupby(src_key)["weight"].sum().rename("wf").reset_index(),
                                          on=src_key, how="left").fillna({"wf": 0.0})
    strip = strip.assign(j=0, weight=1.0 - strip["wf"]).drop(columns="wf")
    families = pd.concat([strip, fam_rows], ignore_index=True)
    families["ev"] = families["n"] * stride + families["j"]
    families = families.sort_values(KEY).reset_index(drop=True)
    outs = families[src_key + ["ev", "j"]]

    def per_output(df, by_sp):
        """Rows of the source events in each of their output events: outside every family in all, a family's in its own."""
        if not len(df):
            return None
        if by_sp:
            m = df.merge(members.rename(columns={"key": "sp", "j": "fj"}), on=src_key + ["sp"], how="left")
            m["fj"] = m["fj"].fillna(-1).astype(np.int64)
            everywhere = m[m["fj"] < 0].drop(columns="fj").merge(outs, on=src_key)
            own = m[m["fj"] >= 0].merge(outs, left_on=src_key + ["fj"], right_on=src_key + ["j"]).drop(columns="fj")
            df = pd.concat([everywhere, own], ignore_index=True)
        else:
            df = df.merge(outs, on=src_key)
        return df.drop(columns=["event", "j"]).sort_values(KEY, kind="stable").reset_index(drop=True)

    trees = {"particles": per_output(parts, False), "gen": per_output(t["gen"], False)}
    for name in STEP_TREES:
        trees[name] = per_output(t[name], True)
    s = raw["subruns"].drop_duplicates(SUB).rename(columns={"livetime": "livetime_s"})
    if "gen_count" in s.columns and (s["gen_count"] < 0).any():
        s = s.drop(columns="gen_count")
    livetime = s.merge(events[SUB].drop_duplicates(), on=SUB).reset_index(drop=True)
    return families.rename(columns={"event": "src_event"}), livetime, trees


# --- a small synthetic set for the unit tests -------------------------------------------------------------------------

def synthetic_tables(rng: np.random.Generator, n_source: int = 20, run: int = 1430, subruns=(1, 2), factor: int = 10):
    """A few source events of one muon each, with 0-3 families of one electron each: tables for write_art_tables.

    The positions and momenta are placeholders: these tables test the bookkeeping, not the detector response.
    """
    rows, parts, sgs, crv, calo, gen = [], [], [], [], [], []
    for i in range(n_source):
        sr = subruns[i % len(subruns)]
        n = 1 + i // len(subruns)
        k = int(rng.integers(0, 4))
        w = np.full(k, 1.0 / factor) if i % 7 else np.full(k, 0.6)
        rows += [(run, sr, n * STRIDE, n, 0, 1.0 - w.sum())] + [(run, sr, n * STRIDE + j, n, j, w[j - 1]) for j in range(1, k + 1)]
        for j in range(k + 1):
            ev = n * STRIDE + j
            gen.append((run, sr, ev, 0, 13, 38, 0.0, 5000.0, 10000.0, 0.0, -2000.0, 0.0, 2003.0, 100.0))
            parts.append((run, sr, ev, 1, -1, 13, 1, 0))
            for jj in range(1, k + 1):                 # every particle of the source event in every output event
                parts.append((run, sr, ev, 1 + jj, 1, 11, 0, -1))
            crv.append((run, sr, ev, 4000 + i, 1, 5.0, 0.0, 2600.0, 10000.0, 0.0, 2580.0, 10000.0, 0.0, -2000.0, 0.0,
                        1999.0, 20.0, 10.0, 10.1))
            mine = [1] + ([j + 1] if j else [])       # stripped: the muon only; family j: the muon and electron j
            for sp in mine:
                for s in range(3):
                    sgs.append((run, sr, ev, s, 0, 10 + s, 0, 0, sp, 1e-3, 5.0, 0.1, 0.0, 300.0, -1500.0 + s, 0.0, 305.0,
                                -1500.0 + s, 0.0, -100.0, 10.0, 500.0 + s))
            calo.append((run, sr, ev, 17, mine[-1], 1, 600.0, 30.0, 28.0, 100.0, 1.0, 2.0, 50.0))
    families = pd.DataFrame(rows, columns=["run", "subrun", "ev", "n", "j", "weight"]).assign(scheme="split", stream="main")
    livetime = pd.DataFrame({"run": run, "subrun": list(subruns), "livetime_s": [1.5 + s for s in subruns],
                             "primaries": [1000 * s for s in subruns], "stream": "main"})
    cols = {
        "particles": ["run", "subrun", "ev", "key", "parent", "pdg", "isprim", "genidx"],
        "gen": ["run", "subrun", "ev"] + list(REQUIRED["gen"]),
        "sgsteps": ["run", "subrun", "ev", "plane", "panel", "straw", "shape", "ion", "sp", "eion", "len", "width",
                    "x0", "y0", "z0", "x1", "y1", "z1", "px", "py", "pz", "t"],
        "crvsteps": ["run", "subrun", "ev"] + list(REQUIRED["crvsteps"]),
        "calosteps": ["run", "subrun", "ev", "volume", "sp", "n_compress", "time", "energy_g4", "energy_birks",
                      "momentum_in", "pos_x", "pos_y", "pos_z"],
    }
    trees = {name: pd.DataFrame(data, columns=cols[name]) for name, data in
             (("particles", parts), ("gen", gen), ("sgsteps", sgs), ("crvsteps", crv), ("calosteps", calo))}
    return families, livetime, trees


# --- read-back from the EventNtuple ----------------------------------------------------------------------------------

def read_tables(path: str) -> dict:
    """The families and livetime trees of a file written by write_art_tables."""
    from mu2efastsim.tables import read
    return {FAMILIES: read(path, FAMILIES), LIVETIME: read(path, LIVETIME)}


def check_ntuple(ntuple_paths, tables: dict, weight_name: str = "FamilySplit", rtol: float = 1e-6) -> dict:
    """Read EventNtuple files made from a write_art_tables file and check them against its families and livetime.

    Every ntuple event must be a families event with evtwt.<weight_name> equal to its weight (EventNtuple stores
    floats: rtol); every ntuple subrun must carry the table's livetime in subrunNtuple cosmicLivetime. Returns the
    counts; raises ArtTableError on the first disagreement.
    """
    import uproot

    paths = list(ntuple_paths) if isinstance(ntuple_paths, (list, tuple)) else [ntuple_paths]
    ev_parts, sr_parts = [], []
    for p in paths:
        with uproot.open(p) as f:
            nt = f["EventNtuple/ntuple"]
            a = nt.arrays(["run", "subrun", "event"], library="np")
            if "evtwt." not in nt.keys():
                raise ArtTableError(f"{p}: no evtwt branch, so no EventWeight reached the ntuple")
            wt = nt["evtwt."].array(library="ak")
            if weight_name not in wt.fields:
                raise ArtTableError(f"{p}: evtwt has {wt.fields}, no {weight_name}")
            a["w"] = np.asarray(wt[weight_name], dtype=np.float64)
            ev_parts.append(pd.DataFrame(a))
            s = f["EventNtuple/subrunNtuple"].arrays(library="np")
            if "cosmicLivetime" not in s:
                raise ArtTableError(f"{p}: subrunNtuple has no cosmicLivetime")
            sr_parts.append(pd.DataFrame({k: s[k] for k in ("run", "subrun", "cosmicLivetime")}))
    ev = pd.concat(ev_parts, ignore_index=True).rename(columns={"event": "ev"})
    sr = pd.concat(sr_parts, ignore_index=True)
    return match_ntuple(ev, sr, tables, weight_name, rtol)


def match_ntuple(ev: pd.DataFrame, sr: pd.DataFrame, tables: dict, weight_name: str = "FamilySplit",
                 rtol: float = 1e-6) -> dict:
    """check_ntuple on the ntuple's events (run, subrun, ev, w) and subruns (run, subrun, cosmicLivetime)."""
    fam, live = tables[FAMILIES], tables[LIVETIME]
    m = ev.merge(fam[KEY + ["weight"]], on=KEY, how="left", indicator=True)
    lost = m["_merge"] != "both"
    if lost.any():
        raise ArtTableError(f"{int(lost.sum())} ntuple events are not in the families, e.g. {m.loc[lost, KEY].iloc[0].tolist()}")
    if ev.duplicated(KEY).any():
        raise ArtTableError("an event is in the ntuple twice")
    bad = ~np.isclose(m["w"], m["weight"], rtol=rtol, atol=0.0)
    if bad.any():
        i = np.flatnonzero(bad)[0]
        raise ArtTableError(f"{int(bad.sum())} events with a wrong {weight_name}: e.g. {m.loc[i, KEY].tolist()} "
                            f"has {m['w'][i]!r}, the table {m['weight'][i]!r}")
    ms = sr.merge(live[SUB + ["livetime_s"]], on=SUB, how="left")
    if ms["livetime_s"].isna().any():
        raise ArtTableError("an ntuple subrun has no livetime row in the tables")
    badl = ~np.isclose(ms["cosmicLivetime"], ms["livetime_s"], rtol=rtol, atol=0.0)
    if badl.any():
        raise ArtTableError(f"{int(badl.sum())} subruns with a wrong cosmicLivetime, e.g. "
                            f"{ms.loc[badl, SUB].iloc[0].tolist()}: {ms.loc[badl, 'cosmicLivetime'].iloc[0]!r} "
                            f"against {ms.loc[badl, 'livetime_s'].iloc[0]!r}")
    j = m["ev"].to_numpy(np.int64) % STRIDE
    return {"n_ntuple_events": len(ev), "n_family_events": int((j > 0).sum()), "n_negative": int((m["w"] < 0).sum()),
            "n_table_events": len(fam), "n_ntuple_subruns": len(sr), "n_table_subruns": len(live),
            "livetime_s": float(ms.drop_duplicates(SUB)["cosmicLivetime"].sum()),
            "sum_w": float(m["w"].sum())}


def main(argv=None):
    """CLI: ``split`` (dumped dts -> art tables) and ``check`` (EventNtuple against the tables)."""
    import argparse
    import json

    ap = argparse.ArgumentParser(prog="python -m cosmicfastsim.artout", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="StrawGasStepTableDumper output -> art tables with synthetic families")
    s.add_argument("dump", nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--max-events", type=int)
    s.add_argument("--seed", type=int, default=1)
    c = sub.add_parser("check", help="EventNtuple files against the art tables they were made from")
    c.add_argument("tables")
    c.add_argument("ntuples", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "split":
        fam, live, trees = split_dump(a.dump, np.random.default_rng(a.seed), max_events=a.max_events)
        res = write_art_tables(a.out, fam, live, trees, "main", event_weight_sum=1.0)
    else:
        res = check_ntuple(a.ntuples, read_tables(a.tables))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
