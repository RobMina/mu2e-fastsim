"""Conversion electrons from their birth to tracker StrawGasSteps with the field on: cechain -> fieldsteps (opt-in).

beamfastsim.cechain carries each electron to the tracker entry plane (VD TT_FrontHollow, z = 8539.9 mm); its state
there (position, direction, kinetic energy, global time; Mu2e frame) becomes one start row of the field-on tracker
transport trkfastsim.sim.fieldsteps (position, momentum, time, PDG 11), with the event identity of the start it came
from. Electrons with any other cechain fate get no tracker start and stay in the event denominator. The entry plane
lies inside the fieldsteps envelope, so the tracker transport starts from the hand-off state unchanged. (In the Run 1A
MDC2025ba geometry the Geant4 VD13 is at z = 8539.48 mm, 0.42 mm upstream of the cechain plane, both in vacuum.)

The tracker transport writes StrawGasSteps rows; `write_injector` puts them in the table layout of the art module
StrawGasStepsFromTable (one primary per event, SimParticle key 1), for stock digitisation and reconstruction.
First passage only: no secondaries, no return after the tracker envelope.

  python3 -m beamfastsim.cetracker TABLE.root [...] --offline-root OFF --maps DSMap.header TSdMap.header \
      --gdml mu2e_run1a_v01.gdml --outdir DIR [--backend numpy|device] [--seed S] [--max-events N]

TABLE: StrawGasStepTableDumper tables of Geant4 CeEndpoint events (trees dump/gen, dump/particles); the generated
electron of each event is the start. Instead of tables, `--starts FILE` takes the births from a generator file in the
cechain reference format, e.g. DIO (`beamfastsim.diospec starts`) or RPC (`beamfastsim.rpcspec`) electrons, one event
per row (`--shards FIRST LAST` keeps a range of diospec shards). `--tracker device` (opt-in) runs the tracker transport
on the device as well (trkfastsim.sim.fieldsteps_jax, from the device cechain states, no host round trip in between).
Writes DIR/fasttrk_field.root (injector table), DIR/states.root (starts,
hand-off states, final tracker states), DIR/cechain.npz and DIR/handoff.json (counts and timings).

DeviceChain / run (opt-in, Python API): stops or births -> tracker entry -> field-on tracker steps -> digis -> track
observables, every stage on one device. The track observables come from the reco response layer
(trkfastsim.recoresp: efficiency and residual tables measured from stock LoopHelix reconstruction), applied per
event to the device entry state and the number of step rows. Digitisation (optional) runs the device digitiser
(trkfastsim.digi.digi_jax), whose host packing reads the steps once.

Pair events (`positrons=`): a second leg of positron births, one per electron birth of the same event (e.g. the e+ e-
pair of an RPC internal conversion), runs through the same stages with charge +1 (cechain_jax and fieldsteps_jax
positron=True: positron loss and scattering tables), its own albedo and deltas; its straw steps are appended to the
event's rows before digitisation. The track observables stay those of the electron (the reco response is the
electron's). starts(paths, pdg=-11) reads the positron births from the dumper tables, positron_births_from_starts
from an RPC generator file. For W4 (RPC) pairs are the default: the generator-file bench entry (bench_prepare_starts,
bench_run_starts) transports both legs of every RPC pair when it makes digis (without digis the electron alone, which
gives the same observables); approximation `rpc_legs=electron` keeps the electron only.
The cetracker CLI writes the electron's injector table and records `rpc_legs` as electron for an RPC file.

Births per call: every stage of a DeviceChain call ends with a drain whose cost does not grow with the call, so a W3/W4
generator file runs fastest in large calls. run_batches cuts births into calls of BIRTHS_PER_CALL for the dtype
(500,000 in both dtypes) and pair events into calls of PAIRS_PER_CALL (500,000 float32, 150,000 float64: two legs per
event, so the float64 size is set by device memory on an 80 GB card). With sampled rows (nrow_library, approximation
tracker_rows=sampled: no tracker transport, about 2-4 GB at 2,000,000 births) calls of SAMPLED_BIRTHS_PER_CALL
(2,000,000) pay the slowest lanes' drain once per more births. The W3 and W4 bench rows without digis (one leg) are to
time one call of BIRTHS_PER_CALL, or SAMPLED_BIRTHS_PER_CALL with sampled rows (`--events`); W4 rows with digis run
pairs, PAIRS_PER_CALL. With drawn digis (hit_library, approximation tracker_hits=library) run_batches uses calls of
HIT_BIRTHS_PER_CALL (1,000,000). The W2 rows with the hit library are timed and scored at one call of
HIT_BIRTHS_PER_CALL CE births (`--events 1000000`, both dtypes): the CE chain's drain, most of such a row's time, is
paid once per 1,000,000 births. The random stream depends on the births per call (draws are keyed per call and lane).
Within W2's criteria the distributions do not: the same 1,000,000 births in one call and in five calls of 200,000
agree in both dtypes (CE-selected yield within 0.13 %, 1 sigma 0.12 %; p bias within 0.5 keV/c; core resolution
within 0.5 %; digis per track within 0.1 %).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mu2efastsim import eioni, tables

from . import cechain

KEY = tables.KEY
STATE = ["x", "y", "z", "px", "py", "pz", "t"]
PDG_E = 11
PDG_POSITRON = -11
POSITRON_STREAM = 0x2B                    # DeviceChain: the positron leg's random keys are folded with this
ORIGIN = (-3904.0, 0.0, 10171.0)          # tracker (detector) origin in the Mu2e frame, Run 1A [mm]
B_DS_MIN = 0.5                            # [T] the first map must give at least this field at ORIGIN (DS map)
# The selection of every primary dts (Production JobConfig/primary/prolog.fcl, PrimaryFilter, a DetectorStepFilter):
# an event is kept if one particle made at least DTS_MIN_STEPS StrawGasSteps with |p| > DTS_MIN_P (ionizing energy
# > 1 eV each), or the calorimeter got at least DTS_MIN_CALO of visible (Birks) energy.
DTS_MIN_P = 50.0                          # [MeV/c]
DTS_MIN_STEPS = 12
DTS_MIN_EION = 1.0e-6                     # [MeV]
DTS_MIN_CALO = 45.0                       # [MeV]
STEP_COLS = KEY + ["nsgs", "sid", "plane", "panel", "straw", "upanel", "shape", "ion", "sp", "eion", "len",
                   "width", "t", "x0", "y0", "z0", "x1", "y1", "z1", "px", "py", "pz"]


def starts(paths, pdg=PDG_E):
    """The generated electron of each event (Mu2e frame), one row per event, from the dumper tables: the electron in the
    gen tree, or, for an event whose gen tree holds no electron (CeEndpoint dts keep the stopped muon there), the
    birth state of its primary electron SimParticle. pdg=-11 (PDG_POSITRON): the generated positron instead (the e+
    of an RPC pair), with the same rules."""
    g = tables.read_many(paths, "gen")
    for k in KEY:
        g[k] = g[k].astype(np.uint64)
    events = g[KEY].drop_duplicates()
    g = g[g.pdg == pdg]
    missing = events.merge(g[KEY].drop_duplicates(), on=KEY, how="left", indicator=True)
    missing = missing[missing._merge == "left_only"][KEY]
    if len(missing):
        p = tables.read_many(paths, "particles")
        for k in KEY:
            p[k] = p[k].astype(np.uint64)
        p = p[(p.pdg == pdg) & ((p.isprim == 1) | (p.ismcprim == 1))].rename(
            columns={"sx": "x", "sy": "y", "sz": "z", "spx": "px", "spy": "py", "spz": "pz", "st": "t"})
        g = pd.concat([g[KEY + ["pdg"] + STATE], p.merge(missing, on=KEY)[KEY + ["pdg"] + STATE]], ignore_index=True)
    what = "electron" if pdg == PDG_E else f"pdg {pdg}"
    if g.empty:
        raise ValueError(f"no generated {what} in the tables")
    g = g[KEY + ["pdg"] + STATE].copy()
    if g.duplicated(KEY).any():
        raise ValueError(f"more than one generated {what} in an event")
    return g.sort_values(KEY).reset_index(drop=True)


def births_from_stops(rng, stops, keys):
    """One conversion electron per row of `keys` (KEY columns of carrier events), drawn as the CeEndpoint generator
    does: a stop resampled with replacement from `stops` (npz with x, y, z [mm, Mu2e frame] and t, the stop time [ns]),
    isotropic direction, |p| = cechain.P_CE_AL, time = stop time + Exp(cechain.TAU_MU_AL). Not filtered by any
    detector selection, so every row is a generated electron."""
    xs = np.stack([np.asarray(stops[c], float) for c in ("x", "y", "z")], axis=1)
    x, u, p, t, _ = cechain.from_stops(rng, xs, np.asarray(stops["t"], float), len(keys))
    g = keys[KEY].reset_index(drop=True).copy()
    g["pdg"] = PDG_E
    g[["x", "y", "z"]] = x
    g[["px", "py", "pz"]] = u * p[:, None]
    g["t"] = t
    return g


PAIR_COLUMNS = ("positron_p", "positron_u")    # the positron of each pair in an RPC generator file (rpcspec, rpcstudy)
RPC_LEGS = ("pair", "electron")                 # W4 approximation rpc_legs: both leptons (default) or the electron only


def has_pairs(src):
    """True when a generator file carries the positron of each pair (RPC internal conversion, rpcspec / rpcstudy)."""
    return all(k in src for k in PAIR_COLUMNS)


def _starts_frame(src, shards, momentum, pdg):
    """Births of one leg of a generator file; momentum(src) gives (px, py, pz) after the column checks."""
    for k in ("x", "y", "z", "px", "py", "pz", "time"):
        if k not in src:
            raise ValueError(f"generator file has no column {k!r} (cechain reference format expected)")
    n = np.asarray(src["x"]).size
    if "pdg" in src and np.any(np.asarray(src["pdg"]) != PDG_E):
        raise ValueError("generator file holds particles other than electrons")
    sub = np.asarray(src["shard"], np.int64) if "shard" in src else np.zeros(n, np.int64)
    keep = np.ones(n, bool)
    if shards is not None:
        if "shard" not in src:
            raise ValueError("--shards needs a generator file with a shard column (diospec starts)")
        keep = (sub >= shards[0]) & (sub <= shards[1])
    order = np.argsort(sub, kind="stable")
    event = np.empty(n, np.int64)
    event[order] = np.arange(n) - np.searchsorted(sub[order], sub[order], side="left") + 1
    g = pd.DataFrame({"run": np.zeros(n, np.uint64), "subrun": sub.astype(np.uint64),
                      "event": event.astype(np.uint64), "pdg": pdg})
    for k in ("x", "y", "z"):
        g[k] = np.asarray(src[k], float)
    for k, v in zip(("px", "py", "pz"), momentum(src)):
        g[k] = np.asarray(v, float)
    g["t"] = np.asarray(src["time"], float)
    return g[keep].reset_index(drop=True)


def births_from_starts(src, shards=None):
    """Births from a generator file in the cechain reference format (x, y, z [mm, Mu2e frame], px, py, pz [MeV/c],
    time [ns]): the starts `beamfastsim.diospec starts` writes (DIO), or the output of `beamfastsim.rpcspec` /
    `rpcstudy starts` (RPC: the electron of each pair; positron_births_from_starts gives the positron). One event per
    row, so every row is a generated electron.

    Event identities: run 0, subrun = the row's shard (`shard` column, e.g. diospec or rpcstudy) or 0, event = 1, 2,
    ... within the subrun in row order. Rows keep their order.
    shards: optional (first, last) inclusive range of diospec shards to keep."""
    return _starts_frame(src, shards, lambda s: [s[k] for k in ("px", "py", "pz")], PDG_E)


def positron_births_from_starts(src, shards=None):
    """The positron of each pair of an RPC generator file (columns positron_p [MeV/c] and positron_u, the unit
    direction): one row per electron row of births_from_starts(src, shards), with the same event identities, position
    and time, and pdg -11. The positron leg of DeviceChain.transport_pair / run(positrons=)."""
    if not has_pairs(src):
        raise ValueError(f"generator file has no positron columns {PAIR_COLUMNS} (RPC pairs expected)")
    def momentum(s):
        pp, pu = np.asarray(s["positron_p"]), np.asarray(s["positron_u"])
        return [pp * pu[:, j] for j in range(3)]
    return _starts_frame(src, shards, momentum, PDG_POSITRON)


def handoff(keys, result, plane_fate=cechain.PLANE):
    """fieldsteps start rows (KEY, sp, pdg, x, y, z, px, py, pz, t) of the electrons that reached the entry plane.

    keys: DataFrame with the KEY columns, row i = start i of the cechain result (rows are matched by position)."""
    if len(keys) != len(result.fate):
        raise ValueError("cechain result and start rows differ in length")
    ok = np.asarray(result.fate) == plane_fate
    out = keys.loc[ok, KEY].reset_index(drop=True)
    T = np.asarray(result.T)[ok]
    p = np.sqrt(T * (T + 2.0 * eioni.ME))
    u = np.asarray(result.u)[ok]
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    out[["x", "y", "z"]] = np.asarray(result.x)[ok]
    out[["px", "py", "pz"]] = u * p[:, None]
    out["t"] = np.asarray(result.t)[ok]
    out["sp"], out["pdg"] = 1, PDG_E
    return out[KEY + ["sp", "pdg"] + STATE]


def run_cechain(g, geom, maps, seed=1, backend="numpy", step=10.0, device_float="float64", lanes=None):
    """cechain on the starts g (KEY + STATE columns): numpy (host loop) or device (cechain_jax). Returns the Result."""
    x = g[["x", "y", "z"]].to_numpy(float)
    pv = g[["px", "py", "pz"]].to_numpy(float)
    p = np.linalg.norm(pv, axis=1)
    u = pv / p[:, None]
    t0 = g["t"].to_numpy(float)
    if backend == "device":
        from types import SimpleNamespace
        a = SimpleNamespace(maps=maps, seed=seed, chunk=0, step=step, no_msc=False, no_layer_field=False,
                            z_record=None, flat_shells=False, device_float=device_float, batch=0, lanes=lanes,
                            chunk_iters=256, min_bucket=64, shrink=2, cand_frac=0.125, slab_frac=0.5, unroll=False)
        res, _ = cechain._device(a, geom, x, u, p, t0)
        return res
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    return cechain.transport(rng, geom, cechain.field_maps(maps), x, u, p, t0, h=step)


def tracker_steps(start, gdml, maps, seed=1, origin=ORIGIN, chord_mm=10.0, complete_outer_wall=False):
    """Field-on tracker StrawGasSteps of the hand-off starts (trkfastsim.sim.fieldsteps, electron loss model, the
    tracker support from the GDML). Uses the tracker default StrawGas material (gas state). The tracker field is the
    first map of `maps` alone, which must be the DS map (checked: |B| at the origin >= B_DS_MIN). Returns
    (steps, final)."""
    from mu2efastsim import ehelix
    from trkfastsim import geometry
    from trkfastsim.sim import fieldsteps as fs
    geom = geometry.from_gdml(gdml)
    org = np.asarray(origin, float)
    env = fs.Envelope(geom, axis_xy=org[:2])
    support = fs.interior(gdml, geom, env, origin=org)
    field = ehelix.grid_field(*ehelix.read_g4bl(maps[0]))
    bnom = ehelix.field_at(field, org[None])[0]
    if np.linalg.norm(bnom) < B_DS_MIN:
        raise ValueError(f"first map {maps[0]} gives |B| = {np.linalg.norm(bnom):.3f} T at the tracker origin: "
                         "the DS map must come first")
    return fs.transport(np.random.default_rng(np.random.SeedSequence([seed, 1])), start, geom, field, support,
                        chord_mm=chord_mm, sagitta_mm=0.02, envelope=env, origin=org, bnom=bnom,
                        loss=fs.electron_loss, tail=False, complete_outer_wall=complete_outer_wall)


def write_injector(path, steps, entries):
    """Injector table (dump/sgsteps, dump/particles as TTrees): one primary electron per event, SimParticle key 1."""
    s = steps.copy()
    s["sp"] = 1
    p = entries[KEY].assign(key=1, pdg=PDG_E, parent=-1, isprim=1, ismcprim=1)
    tables.write(str(path), {"sgsteps": s[STEP_COLS], "particles": p}, as_ttree=True)


def dts_rows(steps, min_p=DTS_MIN_P):
    """Per track: the step rows the dts PrimaryFilter counts (valid, |p| > min_p, ionizing energy > 1 eV), from
    fieldsteps_jax step records ([n, slots] device arrays). Device array [n]."""
    import jax.numpy as jnp
    p2 = steps["px"] ** 2 + steps["py"] ** 2 + steps["pz"] ** 2
    ok = steps["valid"] & (p2 > min_p * min_p) & (steps["eion"] > DTS_MIN_EION)
    return jnp.sum(ok, axis=1)


def dts_keep(nrow_dts, calo_vis=None, min_steps=DTS_MIN_STEPS, min_calo=DTS_MIN_CALO):
    """Emulated dts PrimaryFilter per event (host bool array): nrow_dts (DeviceChain's `nrow_dts`) >= min_steps, or
    calo_vis (visible calorimeter energy of the electron's shower, MeV; None: tracker only) >= min_calo."""
    keep = np.asarray(nrow_dts) >= min_steps
    if calo_vis is not None:
        keep = keep | (np.nan_to_num(np.asarray(calo_vis, float)) >= min_calo)
    return keep


DIGI_COLS = ("shape", "ion", "eion", "len", "width", "t", "x0", "y0", "z0", "x1", "y1", "z1")


def _timing(event_timing, e0, ne):
    return {} if event_timing is None else {"event_timing": {k: np.asarray(v)[e0:e0 + ne]
                                                             for k, v in event_timing.items()}}


def _concat(outs, cond):
    from trkfastsim.digi import digi_jax
    if not outs:
        return digi_jax._empty(cond)
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


_RESIDENT = []


def _resident_steps():
    """Jitted (flat, chunk) for DeviceChain._digitize_resident. flat(s, size): the valid steps of the [event, slot]
    arrays in (event, slot) order as flat columns (DIGI_COLS, sid, ev) of length size, zero beyond them. chunk(st, a,
    n, e0, size): rows a..a+n of those with ev - e0, zero beyond n (digi_resident.pad_steps' layout)."""
    if not _RESIDENT:
        from functools import partial
        import jax
        import jax.numpy as jnp

        @partial(jax.jit, static_argnames=("size",))
        def flat(s, size):
            valid = s["valid"]
            keep = jnp.arange(size) < jnp.sum(valid)
            tr, sl = jnp.nonzero(valid, size=size, fill_value=0)
            out = {k: s[k][tr, sl] for k in DIGI_COLS}
            out["sid"] = ((s["plane"][tr, sl].astype(jnp.int64) << 10)
                          | (s["panel"][tr, sl].astype(jnp.int64) << 7) | s["straw"][tr, sl])
            out["ev"] = tr.astype(jnp.int64)
            return {k: jnp.where(keep, v, jnp.zeros_like(v)) for k, v in out.items()}

        @partial(jax.jit, static_argnames=("size",))
        def chunk(st, a, n, e0, size):
            i = jnp.arange(size)
            keep = i < n
            idx = jnp.where(keep, a + i, 0)
            out = {k: v[idx] for k, v in st.items()}
            out["ev"] = out["ev"] - e0
            return {k: jnp.where(keep, v, jnp.zeros_like(v)) for k, v in out.items()}

        _RESIDENT.append((flat, chunk))
    return _RESIDENT[0]


class DeviceChain:
    """Conversion electrons on one device: births (or stops) -> cechain_jax to the tracker entry -> fieldsteps_jax
    StrawGasSteps -> (optional) device digis -> reco response track observables. Built once (geometry, field maps,
    tracker and response tables); each call runs one batch. Per-event outputs stay device arrays.

    offline_root, maps (G4BL headers, DS map first), gdml: as the CLI. response: reco response tables (.npz,
    trkfastsim.recoresp.table), "default" (the shipped default: "fulldts", the response of the full Geant4 events, every
    StrawGasStep, with pools), "ceonly" (the conversion electron's own steps, the earlier default), another recoresp.table.NAMED name, or None (no track
    observables). digi_cond: device digitiser conditions (.npz,
    trkfastsim.digi.digicond) or None (no digis). ce_unroll, ce_shrink: cechain_jax's unroll and bucket shrink
    factor (a large shrink compacts less often and compiles fewer bucket shapes). digi_chunk: events per digitiser
    call (default 8,000; the digis do not depend on it: each event's draws are keyed by its index in the batch). resident_digis: use trkfastsim.digi.digi_resident (the same digis as digi_jax for the same keys and chunks,
    with the packing on the device; both tracker device floats). albedo: the downstream albedo of the tracked electrons
    (trkfastsim.sim.albedo): "default" (the shipped Geant4 Run 1A library, on by default), a library .npz or
    albedo.Library, or None (off: the transport before the albedo); albedo_species "all" (the electron and its shower
    electrons) or "ce" (the electron's own returns); albedo_max_chords: chord budget of the return transport (None:
    no budget). deltas: delta-ray straw steps (trkfastsim.sim.deltas): None (off, default), "default" (the shipped
    Geant4 library) or a library .npz / deltas.Library. response_config: a recoresp.config manifest (dict, JSON or
    path) or its hash; the response table must carry the same hash (tables built with table.build(..., config=...)),
    or DeviceChain raises. response_cuts: CE selection cuts applied at run time (table.with_cuts: tandip, d0, rmax as
    (low, high), fitcon; fitcon needs all-track pools). digi_electronics: levers of the resident digitiser's
    electronics (trkfastsim.digi.digi_resident.electronics_options: entries_per_straw, saturation_rows,
    saturation_pool, saturation_tiles; the same digis): "default" (DIGI_ELECTRONICS), a dict, or None (the pair
    loop); the last call's demand counters are in digi_stats.
    nrow_library (opt-in approximation tracker_rows=sampled):
    None (default: the tracker and albedo transport give nrow), or "default" / an .npz of trkfastsim.recoresp.nrow:
    nrow is drawn from the library given the entry helix and the tracker is not transported (no steps, no digis,
    no deltas; a call with digis and digi_cond is refused; the albedo option has no effect on nrow, the library
    holds the default chain's rows). track_observables: "quality" (default: the track observables are NaN unless the
    fit passes the quality) or, opt-in, "fit" (kept for every fitted track; same draws)). eloss_rounds: Poisson rounds
    of the tracker's Urban loss sampler (opt-in approximation eloss_poisson_rounds). lane_floor (opt-in approximation
    lane_floor): None (default: each transport's own floor, 64 lanes) or a power of two: the CE-chain, tracker and
    albedo transports compact their live lanes into buckets of at least this many lanes. Their draws are positional
    in the bucket, so another floor is a new random stream of the same model (other events, the same
    distributions), cheaper on a CPU core where padded lanes cost full price. The albedo's return buffer keeps its
    64-row minimum (its first launch); the floor applies to the return transport's compaction.
    entry_library (opt-in approximation ce_transport=library): None (default: the CE chain, cechain_jax, transports
    each birth to the tracker entry plane), or a pair (target library, downstream library) of beamfastsim.entrylib
    files: the entry state is drawn in two donor stages instead (start -> target-envelope exit -> tracker plane),
    checked against this geometry and field maps (refused otherwise); births outside the target envelope are
    refused. Everything downstream of the plane is unchanged; the transport result's "cechain" is None and "entry"
    holds the draw (exit flags and donor levels).
    hit_library (opt-in approximation tracker_hits=library): None (default: tracker transport, albedo and the
        digitiser), or a trkfastsim.digi.hitlib library file: each event's digis and nrow drawn whole from the
        nearest default-chain training track and moved by the tracker's rotational symmetry and the entry-time
        difference (no tracker steps; no event_timing).

    Births taken from a primary dts (e.g. CeEndpoint) are conditioned on Geant4's own transport of them passing the
    dts PrimaryFilter; this chain transports them afresh, so some of them fail it here (an entry with few or no step
    rows, often after a large energy loss upstream). Compare per generated electron, or apply the emulated filter to
    both arms: `nrow_dts` with `dts_keep` (with the calorimeter's visible energy where there is one)."""

    entry = None                                   # entrylib draw tables (set by __init__ with entry_library)
    hits = None                                    # hitlib draw tables (set by __init__ with hit_library)

    def __init__(self, offline_root, maps, gdml, geom="Offline/Mu2eG4/geom/geom_2021_PhaseI_v03.txt",
                 response=None, digi_cond=None, dtype="float64", origin=ORIGIN, chord_mm=10.0, lanes=None,
                 ce_unroll=True, ce_shrink=2, digi_chunk=8000, resident_digis=True, complete_outer_wall=False,
                 albedo="default", albedo_species="all", albedo_max_chords=8192, deltas=None, response_config=None,
                 response_cuts=None, nrow_library=None, track_observables="quality", digi_electronics="default",
                 eloss_rounds=32, lane_floor=None, entry_library=None, hit_library=None):
        if track_observables not in ("quality", "fit"):
            raise ValueError("track_observables: 'quality' or 'fit'")
        self.track_observables = track_observables
        if lane_floor is not None and (isinstance(lane_floor, (bool, np.bool_))
                                       or not isinstance(lane_floor, (int, np.integer))
                                       or lane_floor < 1 or lane_floor & (lane_floor - 1)):
            raise ValueError(f"lane_floor must be None or a power of two, not {lane_floor!r}")
        if hit_library is not None and (nrow_library is not None or deltas is not None or response is None):
            raise ValueError("hit_library (drawn digis and rows) replaces the tracker transport and nrow_library: it "
                             "takes no nrow_library or deltas, and needs a response")
        if nrow_library is not None and (deltas is not None or response is None):
            raise ValueError("nrow_library (sampled rows) has no tracker steps and feeds only the response: it takes "
                             "no deltas, and needs a response")
        from mu2efastsim import devloops
        devloops.select("W2")                      # the W2 command-buffer settings, if no JAX backend exists yet
        import jax  # noqa: F401  (device backend)
        from mu2efastsim import ehelix
        from trkfastsim.sim import fieldsteps_jax as FJ
        from . import cechain_jax
        self.dt = np.dtype(dtype)
        self.lanes = lanes
        # approximation lane_floor: nothing passed at the default, so each transport keeps its own floor
        self._mb = {} if lane_floor is None else {"min_bucket": int(lane_floor)}
        self.ce_unroll = ce_unroll
        self.ce_shrink = ce_shrink                 # cechain_jax compaction: bucket shrink factor (2 = its default)
        self.digi_chunk = digi_chunk
        self.resident_digis = resident_digis       # trkfastsim.digi.digi_resident: same digis, packing on the device
        if isinstance(digi_electronics, str) and digi_electronics == "default":
            digi_electronics = DIGI_ELECTRONICS if resident_digis else None
        if digi_electronics is not None:           # electronics levers of the resident digitiser (the same digis)
            from trkfastsim.digi import digi_resident as DR
            if not resident_digis:
                raise ValueError("digi_electronics needs resident_digis=True")
            digi_electronics = DR.electronics_options(digi_electronics)
        self.digi_electronics = digi_electronics
        self.digi_stats = {}                       # with digi_electronics: the last digitize call's demand counters
        self.cg = cechain.from_offline(geom, offline_root)
        self.maps = cechain_jax.device_maps(maps, self.dt)
        org = np.asarray(origin, float)
        field = ehelix.grid_field(*ehelix.read_g4bl(maps[0]))
        if np.linalg.norm(ehelix.field_at(field, org[None])[0]) < B_DS_MIN:
            raise ValueError(f"first map {maps[0]}: the DS map must come first")
        self.trk = FJ.Tracker.from_gdml(gdml, maps[0], org, chord_mm=chord_mm, dtype=self.dt,
                                        complete_outer_wall=complete_outer_wall, eloss_rounds=eloss_rounds)
        self.resp = None
        if response is not None:
            from trkfastsim.recoresp import device as RD, table as RT
            tab = RT.load(RT.resolve(response))       # a shipped name, a path or a registered stock-input hash
            if response_config is not None:          # the table must come from the requested stock inputs
                RT.check_config(tab, response_config)
            if response_cuts:                        # run-time CE selection (table.with_cuts)
                tab = RT.with_cuts(tab, **response_cuts)
            self.resp = RD.to_device(tab, self.dt)
        self.cond = None
        if digi_cond is not None:
            from trkfastsim.digi import digicond
            self.cond = digicond.Conditions.load(digi_cond)
        self.alb = None                            # trkfastsim.sim.albedo: downstream returns (None: off)
        if albedo is not None:
            from trkfastsim.sim import albedo as AL
            lib = (albedo if isinstance(albedo, AL.Library)
                   else AL.Library.load() if isinstance(albedo, str) and albedo == "default" else AL.Library.load(albedo))
            self.alb = AL.DeviceLibrary(lib.select(albedo_species), self.dt)
            self.alb_max_chords = albedo_max_chords
            self.alb_bz = float(ehelix.field_at(field, np.array([[AL.AXIS_XY[0], AL.AXIS_XY[1], AL.VD_Z]]))[0][2])
        self.nrow = None                           # trkfastsim.recoresp.nrow: sampled rows (None: transported)
        if nrow_library is not None:
            from trkfastsim.recoresp import nrow as NR
            self.nrow = NR.to_device(NR.load(nrow_library), self.dt)
            self._nrow_sample = jax.jit(NR.sample)
        self.hits = None                           # trkfastsim.digi.hitlib: drawn digis and rows (None: transported)
        if hit_library is not None:
            from trkfastsim.digi import hitlib as HL
            self.hits = HL.to_device(HL.load(hit_library), self.dt)
            self._hit_sample = jax.jit(HL.sample)
        self.entry = None                          # beamfastsim.entrylib: drawn CE-chain transport (None: transported)
        if entry_library is not None:
            from . import entrylib as EL
            self.entry = EL.to_device(EL.load(*EL.resolve(entry_library), self.cg, EL.maps_identity(maps)), self.dt)
        self.dl = None                             # trkfastsim.sim.deltas: delta-ray straw steps (None: off)
        if deltas is not None:
            from trkfastsim.sim import deltas as DL
            lib = (deltas if isinstance(deltas, DL.Library)
                   else DL.Library.load() if isinstance(deltas, str) and deltas == "default" else DL.Library.load(deltas))
            self.dl = DL.DeviceLibrary(lib, self.dt)

    @staticmethod
    def births(stops, n, seed):
        """n CeEndpoint births from a stop table (dict or npz with x, y, z, t), host arrays (x, u, p, t)."""
        xs = np.stack([np.asarray(stops[c], float) for c in ("x", "y", "z")], axis=1)
        x, u, p, t, _ = cechain.from_stops(np.random.default_rng(np.random.SeedSequence([seed, 2])), xs,
                                           np.asarray(stops["t"], float), n)
        return x, u, p, t

    def transport(self, births, seed, positron=False):
        """cechain + tracker transport of births ((x, u, p, t) host or device arrays, or a DataFrame with KEY +
        STATE columns). Returns a dict: cechain (Result, device), has_entry, entry x, p, t, tracker
        (fieldsteps_jax.Result), nrow (step rows per event), nrow_dts (the electron's first-passage rows the dts
        PrimaryFilter counts, `dts_rows`; None with sampled rows), timing (enqueue wall seconds; the device may still
        run). positron (opt-in): the births are positrons (charge +1 in cechain_jax and fieldsteps_jax, positron
        tables; own albedo returns as positrons); their random keys are folded with POSITRON_STREAM."""
        import jax
        import jax.numpy as jnp
        from trkfastsim.sim import fieldsteps_jax as FJ
        from . import cechain_jax
        if isinstance(births, pd.DataFrame):
            x = births[["x", "y", "z"]].to_numpy(float)
            pv = births[["px", "py", "pz"]].to_numpy(float)
            p = np.linalg.norm(pv, axis=1)
            u = pv / p[:, None]
            t0 = births["t"].to_numpy(float)
        else:
            x, u, p, t0 = (np.asarray(v, float) for v in births)
        key = jax.random.PRNGKey(seed)
        if positron:
            if self.nrow is not None or self.hits is not None:
                raise ValueError("positron leg: nrow_library / hit_library have no tracker steps")
            key = jax.random.fold_in(key, POSITRON_STREAM)
        tic = time.perf_counter()
        entry = None
        if self.entry is not None:                 # drawn transport (ce_transport=library): two donor stages
            from . import entrylib as EL
            entry = EL.sample(self.entry, jax.random.fold_in(key, 7), x, u, np.sqrt(p * p + eioni.ME ** 2) - eioni.ME,
                              t0, positron=bool(positron))
            r, has, xe, ue, T, te = None, entry["has_entry"], entry["x"], entry["u"], entry["T"], entry["t"]
        else:
            r = cechain_jax.transport(jax.random.fold_in(key, 0), self.cg, self.maps, x, u, p, t0, h=10.0,
                                      dtype=self.dt, lanes=self.lanes, unroll=self.ce_unroll, shrink=self.ce_shrink,
                                      device_out=True, positron=bool(positron), **self._mb)
            has, xe, ue, T, te = r.fate == cechain.PLANE, r.x, r.u, r.T, r.t
        t_ce = time.perf_counter() - tic
        pm = jnp.sqrt(T * (T + 2.0 * eioni.ME))
        un = ue / jnp.linalg.norm(ue, axis=1, keepdims=True)
        pe = un * pm[:, None]
        tic = time.perf_counter()
        if self.hits is not None:                  # drawn digis and rows: no tracker transport (tracker_hits=library)
            draw = self._hit_sample(self.hits, jax.random.fold_in(key, 8), has, xe, pe, te)
            return dict(cechain=r, entry=entry, has_entry=has, x=xe, p=pe, t=te, tracker=None, nrow=draw["nrow"],
                        nrow_dts=None, hits=draw,
                        timing=dict(cechain_s=round(t_ce, 3), tracker_s=round(time.perf_counter() - tic, 3)))
        if self.nrow is not None:                  # sampled rows: no tracker transport (tracker_rows=sampled)
            nrow = self._nrow_sample(self.nrow, jax.random.fold_in(key, 6), has, xe, pe)
            return dict(cechain=r, entry=entry, has_entry=has, x=xe, p=pe, t=te, tracker=None, nrow=nrow,
                        nrow_dts=None,
                        timing=dict(cechain_s=round(t_ce, 3), tracker_s=round(time.perf_counter() - tic, 3)))
        trk = FJ.transport(self.trk, jax.random.fold_in(key, 1), xe, pe, te, active=has, positron=bool(positron),
                           **self._mb)
        nrow = trk.steps["valid"].sum(axis=1)       # the conversion electron's rows (the response layer's input)
        nrow_dts = dts_rows(trk.steps)               # its rows the dts PrimaryFilter counts (first passage)
        out = {}
        if self.alb is not None:
            # the response tables count every row of the Geant4 conversion electron, its own albedo included
            trk, out["albedo"], ce_rows = self._albedo(trk, jax.random.fold_in(key, 4), positron=bool(positron))
            nrow = nrow + ce_rows
        if self.dl is not None:                    # after the albedo: the returns' crossings get deltas too
            trk, out["deltas"] = self._deltas(trk, jax.random.fold_in(key, 5))
        t_trk = time.perf_counter() - tic
        return dict(cechain=r, entry=entry, has_entry=has, x=xe, p=pe, t=te, tracker=trk, nrow=nrow, nrow_dts=nrow_dts,
                    timing=dict(cechain_s=round(t_ce, 3), tracker_s=round(t_trk, 3)), **out)

    def _deltas(self, trk, key):
        """Delta-ray straw steps (trkfastsim.sim.deltas) for every gas record: a Geant4 crossing of the record's path
        length bin, its attributed steps placed relative to the record and appended to the track's rows (beyond R_CAP
        dropped and counted). One host read (the step count)."""
        import jax
        import jax.numpy as jnp
        from trkfastsim.sim import albedo as AL, deltas as DL, fieldsteps_jax as FJ
        g = self.dl.pick(key, trk.steps)
        total = int(jnp.sum(jnp.where(g >= 0, self.dl.g_count[jnp.maximum(g, 0)], 0)))
        if not total:
            return trk, dict(steps=0, kept=0, dropped=0, overflow=0, outside=0)
        # buffer from the batch size only (one compiled shape per batch shape); steps beyond it are dropped, counted
        size = max(4096, 1 << int(np.ceil(np.log2(g.shape[0] * DL.STEPS_PER_EVENT))))
        ext, row, ok = self.dl.make(g, trk.steps, self.trk.T, size)
        steps, dropped = AL.merge_records(trk.steps, ext, row, ok, FJ.R_CAP)
        h = jax.device_get(dict(kept=jnp.sum(ok), dropped=dropped))
        over = max(total - size, 0)
        return trk._replace(steps=steps), dict(steps=total, kept=int(h["kept"]), dropped=int(h["dropped"]), overflow=over,
                                               outside=total - over - int(h["kept"]))

    def _albedo(self, trk, key, positron=False):
        """Downstream albedo (trkfastsim.sim.albedo): tracks that left the tracker downstream pick a Geant4 exit of
        their bin; its returns are transported from the tracker's back plane and their records appended to the
        track's rows (beyond R_CAP dropped and counted). Returns (tracker result, stats, the rows of the electron's
        own returns per track, before the R_CAP cut). One host read (the return count). positron: the tracks are
        positrons; the library (built from electron exits) is used as it is, the track's own returns (isce) are
        transported as positrons and the shower returns as electrons."""
        import jax
        import jax.numpy as jnp
        from trkfastsim.sim import albedo as AL, fieldsteps_jax as FJ
        f = trk.final
        x = jnp.stack([f["x"], f["y"], f["z"]], 1).astype(jnp.float64)
        pv = jnp.stack([f["px"], f["py"], f["pz"]], 1).astype(jnp.float64)
        p = jnp.linalg.norm(pv, axis=1)
        u = pv / jnp.maximum(p, 1e-12)[:, None]
        ex = (f["status"] == FJ.LEFT) & (f["z"] > AL.VD_Z - 1.0) & (f["pz"] > 0)
        g, phi, te = self.alb.pick(jax.random.fold_in(key, 0), x, u, jnp.maximum(p, 1e-6),
                                   f["t"].astype(jnp.float64), ex, self.alb_bz)
        cnt = jnp.where(g >= 0, self.alb.g_count[jnp.maximum(g, 0)], 0)
        h = jax.device_get(dict(total=jnp.sum(cnt), exits=jnp.sum(ex), picked=jnp.sum(g >= 0)))
        stats = {k: int(v) for k, v in h.items()}
        if not stats["total"]:
            return trk, dict(stats, dropped=0), jnp.zeros_like(trk.steps["valid"].sum(axis=1))
        size = max(64, 1 << int(np.ceil(np.log2(stats["total"]))))
        rr = self.alb.returns(g, phi, te, jnp.arange(g.shape[0]), size)
        act = (rr["valid"] & ~rr["isce"]) if positron else rr["valid"]
        # record buffer of the batch's rows (or more): the return transport, whose size follows the return count,
        # then runs the compiled loops of the batch's own tracker call instead of compiling a ladder per count
        rows = g.shape[0]
        ret = FJ.transport(self.trk, jax.random.fold_in(key, 1), rr["x"], rr["p"], rr["t"], active=act,
                           max_chords=self.alb_max_chords, rows=rows, **self._mb)
        if positron:                               # the positron's own returns: charge +1, merged lane by lane
            own = rr["valid"] & rr["isce"]
            rp = FJ.transport(self.trk, jax.random.fold_in(key, 2), rr["x"], rr["p"], rr["t"], active=own,
                              max_chords=self.alb_max_chords, positron=True, rows=rows, **self._mb)
            pick = lambda a, b: jnp.where(own.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
            ret = ret._replace(steps={k: pick(rp.steps[k], v) for k, v in ret.steps.items()},
                               final={k: pick(rp.final[k], v) for k, v in ret.final.items()})
        stats["capped"] = int(jnp.sum((ret.final["status"] == FJ.CAPPED) & rr["valid"]))
        steps, dropped = AL.merge_records(trk.steps, ret.steps, rr["track"], rr["valid"], FJ.R_CAP)
        stats["dropped"] = int(dropped)
        rows = jnp.sum(ret.steps["valid"], axis=1) * (rr["valid"] & rr["isce"])
        ce_rows = jnp.zeros(g.shape[0], rows.dtype).at[rr["track"]].add(rows, mode="drop")   # integer: exact
        stats["return_rows"] = int(jnp.sum(ret.steps["valid"] & rr["valid"][:, None]))
        return trk._replace(steps=steps), stats, ce_rows.astype(trk.steps["valid"].sum(axis=1).dtype)

    def digitize(self, res, seed, event_timing=None, chunk=None):
        """Device digitiser on the chain's steps (trkfastsim.digi.digi_jax; its host packing reads the steps once).
        event_timing: pbtime and event_length per event (default 0 and the conditions' event window). Returns the
        digis (host arrays, `ev` = event index of the batch). chunk: events per digitiser call (fewer, larger calls
        are faster); a chunk beyond the digitiser's cluster capacity is split in two and retried. One key for every
        chunk, and each chunk's first event as the digitiser's event_offset: an event's draws are keyed by its index in
        the batch, so the digis do not depend on the chunking or on a retry."""
        import jax
        from trkfastsim.digi import digi_jax
        chunk = self.digi_chunk if chunk is None else chunk
        s = res["tracker"].steps
        nev = s["valid"].shape[0]
        if event_timing is None and self.cond.onspill:
            event_timing = dict(pbtime=np.zeros(nev), event_length=np.full(nev, float(self.cond.eventWindowLength)))
        key = jax.random.fold_in(jax.random.PRNGKey(seed), 3)
        if self.resident_digis:
            return self._digitize_resident(s, nev, key, chunk, event_timing)
        valid = np.asarray(s["valid"])
        tr, sl = np.nonzero(valid)
        st = {k: np.asarray(s[k])[tr, sl] for k in DIGI_COLS}
        st["sid"] = ((np.asarray(s["plane"])[tr, sl].astype(np.int64) << 10)
                     | (np.asarray(s["panel"])[tr, sl].astype(np.int64) << 7) | np.asarray(s["straw"])[tr, sl])
        st["ev"] = tr.astype(np.int64)
        outs = []
        todo = [(e0, min(chunk, nev - e0)) for e0 in range(0, nev, chunk)]
        while todo:                                   # event chunks, as fastdigi.digitize_steps (cluster capacity)
            e0, ne = todo.pop(0)
            m = (st["ev"] >= e0) & (st["ev"] < e0 + ne)
            if not m.any():
                continue
            sub = {k: v[m] for k, v in st.items()}
            sub["ev"] = sub["ev"] - e0
            try:
                d = digi_jax.digitize(sub, ne, self.cond, key, event_offset=e0, **_timing(event_timing, e0, ne))
            except OverflowError:                     # beyond the digitiser's cluster capacity: halve the chunk
                if ne == 1:
                    raise
                h = ne // 2
                todo[:0] = [(e0, h), (e0 + h, ne - h)]
                continue
            d = {k: np.asarray(v) for k, v in d.items()}
            d["ev"] = d["ev"] + e0
            rows = np.flatnonzero(m)
            d["step"] = rows[d["step"]] if len(d["step"]) else d["step"]   # row of the flat steps
            outs.append(d)
        return _concat(outs, self.cond)

    def _digitize_resident(self, s, nev, key, chunk, event_timing):
        """digitize with digi_resident: the flat steps and every event chunk are made on the device at power-of-two
        sizes (jitted; zero beyond the steps, as digi_resident pads them), and the digis come back at a power-of-two
        length and are cut on the host, so new data recompiles nothing unless a size crosses a power of two. Same
        steps, keys and chunks as the per-chunk slicing it replaces: the same digis bit for bit."""
        import jax
        import jax.numpy as jnp
        from trkfastsim.digi import digi_resident as DR
        flat, chunk_steps = _resident_steps()
        start = np.concatenate([[0], np.cumsum(np.asarray(jnp.sum(s["valid"], axis=1)))])   # event -> first row
        nv = int(start[-1])
        st = flat({k: s[k] for k in DIGI_COLS + ("plane", "panel", "straw", "valid")}, DR._b(nv))
        outs = []
        stats = {} if self.digi_electronics is not None else None
        elec = {} if self.digi_electronics is None else {"electronics": self.digi_electronics, "stats": stats}
        todo = [(e0, min(chunk, nev - e0)) for e0 in range(0, nev, chunk)]
        while todo:                                   # event chunks (steps are in event order: contiguous rows)
            e0, ne = todo.pop(0)
            a, b = int(start[e0]), int(start[e0 + ne])
            if b == a:
                continue
            sub = chunk_steps(st, jnp.int64(a), jnp.int64(b - a), jnp.int64(e0), DR._b(b - a))
            try:
                d, cnt = DR.digitize(sub, ne, self.cond, key, nstep=b - a, padded=True, event_offset=e0,
                                     **_timing(event_timing, e0, ne), **elec)
            except OverflowError:                     # beyond the digitiser's cluster capacity: halve the chunk
                if ne == 1:
                    raise
                h = ne // 2
                todo[:0] = [(e0, h), (e0 + h, ne - h)]
                continue
            d = {k: np.asarray(v)[:cnt] for k, v in d.items()}
            d["ev"] = d["ev"] + e0
            rows = np.arange(a, b)
            d["step"] = rows[d["step"]] if len(d["step"]) else d["step"]   # row of the flat steps
            outs.append(d)
        if stats is not None:
            self.digi_stats = stats
        return _concat(outs, self.cond)

    def observables(self, res, seed):
        """Reco response track observables per event (device arrays; trkfastsim.recoresp.device.apply)."""
        import jax
        from trkfastsim.recoresp import device as RD
        return RD.apply(self.resp, jax.random.fold_in(jax.random.PRNGKey(seed), 2), res["has_entry"], res["nrow"],
                        res["x"], res["p"], res["t"], observables=self.track_observables)

    def transport_pair(self, births, positrons, seed):
        """Pair events: the electron births and, one per event in the same order, the positron births, each leg
        through transport (the positron with positron=True); the positron leg's straw steps (with its albedo and
        deltas) are appended to the event's rows (albedo.merge_records; beyond R_CAP dropped and counted). Returns the
        electron leg's dict with the merged tracker steps and nrow_dts (both legs), `positron` (the positron leg's
        has_entry, x, p, t, nrow, nrow_dts, cechain, stats) and `pair` (dropped records)."""
        import jax.numpy as jnp
        from trkfastsim.sim import albedo as AL, fieldsteps_jax as FJ
        re = self.transport(births, seed)
        rp = self.transport(positrons, seed, positron=True)
        n = int(re["has_entry"].shape[0])
        if int(rp["has_entry"].shape[0]) != n:
            raise ValueError(f"transport_pair: {n} electron births but {int(rp['has_entry'].shape[0])} positron births")
        steps, dropped = AL.merge_records(re["tracker"].steps, rp["tracker"].steps, jnp.arange(n),
                                          jnp.ones(n, bool), FJ.R_CAP)
        out = dict(re, tracker=re["tracker"]._replace(steps=steps))
        if re.get("nrow_dts") is not None and rp.get("nrow_dts") is not None:
            out["nrow_dts"] = re["nrow_dts"] + rp["nrow_dts"]      # the dts PrimaryFilter counts both legs' steps
        out["positron"] = {k: v for k, v in rp.items() if k != "tracker"}
        out["positron"]["final"] = rp["tracker"].final
        out["pair"] = dict(dropped=int(dropped))
        return out

    def __call__(self, births, seed, digis=True, event_timing=None, positrons=None):
        """One batch: transport (or transport_pair with positrons: positron births, one per electron birth, same
        order), digis (optional) and the electron's track observables."""
        if digis and self.cond is not None and self.nrow is not None:
            raise ValueError("nrow_library (sampled rows) has no tracker steps to digitise: call with digis=False")
        res = self.transport(births, seed) if positrons is None else self.transport_pair(births, positrons, seed)
        if digis and self.cond is not None and self.hits is not None:
            if event_timing is not None:
                raise ValueError("hit_library digis: event_timing is not supported (entry-time transfer only)")
            from trkfastsim.digi import hitlib as HL
            res["digis"] = HL.transfer(self.hits, res["hits"], HL.cond_scalars(self.cond))
        elif digis and self.cond is not None:
            res["digis"] = self.digitize(res, seed, event_timing)
        if self.resp is not None:
            res["track"] = self.observables(res, seed)
        return res


_CHAIN = {}
# The resident digitiser's electronics levers on by default (trkfastsim.digi.digi_resident.electronics_options; the
# same digis): flat entries sized from the W2 census (largest launch demand 1.000 pairs per straw slot, 25 % margin),
# float64 saturation rows, the bucket saturation pool and bounded tiles.
DIGI_ELECTRONICS = {"entries_per_straw": 1.25, "saturation_rows": "auto", "saturation_pool": True,
                    "saturation_tiles": "bounded"}


def run(stops_or_births, seed, *, n=None, digis=True, event_timing=None, positrons=None, **chain_kw):
    """One batch through DeviceChain (built once per process and configuration): stops_or_births is a stop table
    (dict/npz with x, y, z, t; then n births are drawn) or births ((x, u, p, t), or a DataFrame with KEY + STATE
    columns such as births_from_starts gives). positrons: positron births in the same form, one per electron birth
    (pair events, DeviceChain.transport_pair; the W4 default for RPC). Returns DeviceChain's dict."""
    key = tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else tuple(sorted(v.items())) if isinstance(v, dict)
                        else v) for k, v in chain_kw.items()))
    if key not in _CHAIN:
        _CHAIN[key] = DeviceChain(**chain_kw)
    ch = _CHAIN[key]
    if not isinstance(stops_or_births, pd.DataFrame) and (hasattr(stops_or_births, "keys")
                                                          or hasattr(stops_or_births, "files")):
        if positrons is not None:
            raise ValueError("run: positrons need electron births, not a stop table")
        births = ch.births(stops_or_births, int(n), seed)
    else:
        births = stops_or_births
    return ch(births, seed, digis=digis, event_timing=event_timing, positrons=positrons)


# Births per DeviceChain call for generator-file births (W3 DIO, W4 RPC; run_batches and the W3/W4 bench rows). Every
# stage ends a call with a drain (its last lanes run with the device mostly idle), whose cost does not grow with the
# call, so larger calls cost less per birth. One leg per birth (DIO electrons, RPC electrons without the positron):
# 500,000 births fit an 80 GB card in both dtypes (float64 device peak about 51 GB, float32 about 33 GB, on DIO and RPC
# electrons, with the previous call's outputs still held). Pair events (run_batches with positrons runs both legs,
# with or without digis) carry two legs per call: PAIRS_PER_CALL, whose float64 size is set by device memory.
BIRTHS_PER_CALL = {"float32": 500_000, "float64": 500_000}
PAIRS_PER_CALL = {"float32": 500_000, "float64": 150_000}
# With sampled rows (nrow_library) a call holds no tracker records: device peak about 2.2 GB float32 and 3.7 GB float64
# at 2,000,000 births, and the slowest lanes' drain (most of a 500,000-birth call's cechain time) is paid once per call.
SAMPLED_BIRTHS_PER_CALL = {"float32": 2_000_000, "float64": 2_000_000}
# With drawn digis (hit_library) the transfer buffer grows with the digis (~30 per tracker entry): 1,000,000 births per
# call, measured to fit one A100-80 in both dtypes.
HIT_BIRTHS_PER_CALL = {"float32": 1_000_000, "float64": 1_000_000}


def run_batches(births, seed, *, positrons=None, batch=None, **chain_kw):
    """Generator-file births (births_from_starts; W3 DIO, W4 RPC) through run() in calls of `batch` births (default
    BIRTHS_PER_CALL for chain_kw's dtype, float64 as DeviceChain; PAIRS_PER_CALL with positrons;
    SAMPLED_BIRTHS_PER_CALL with nrow_library, sampled rows; HIT_BIRTHS_PER_CALL with hit_library, drawn hits).
    positrons (pair events): the positron births of the same rows, cut at the same rows; refused with nrow_library
    or hit_library, which have no tracker steps for a positron leg. Each call has its own seed,
    SeedSequence([seed, call]), so a call does not repeat another's draws. Yields (first row of the call, run()'s
    dict) per call; the dicts are those of run(). The sizes allow one call's device outputs at a time: copy what you
    keep to the host and drop each dict before taking the next (a list of the dicts keeps every call's device
    outputs, its tracker records or its 2,000,000-lane cechain result, on the device). The last call, of n % batch
    births, has a shape of its own and compiles once more."""
    n = len(births)
    if positrons is not None and len(positrons) != n:
        raise ValueError(f"run_batches: {n} births but {len(positrons)} positron births")
    if positrons is not None and (chain_kw.get("nrow_library") is not None or chain_kw.get("hit_library") is not None):
        raise ValueError("run_batches: nrow_library / hit_library have no tracker steps for a positron leg: pass the "
                         "electron births only (with nrow_library, which makes no digis, the electron alone gives the "
                         "same observables; with hit_library it is the approximation rpc_legs=electron)")
    dt = np.dtype(chain_kw.get("dtype", "float64")).name
    if batch is None:
        sizes = PAIRS_PER_CALL if positrons is not None else \
            HIT_BIRTHS_PER_CALL if chain_kw.get("hit_library") is not None else \
            SAMPLED_BIRTHS_PER_CALL if chain_kw.get("nrow_library") is not None else BIRTHS_PER_CALL
        batch = sizes[dt]
    batch = int(batch)
    if batch <= 0:
        raise ValueError(f"run_batches: batch must be positive, not {batch}")
    for k, a in enumerate(range(0, n, batch)):
        b = min(a + batch, n)
        cut = lambda f: None if f is None else f.iloc[a:b].reset_index(drop=True)
        s = int(np.random.SeedSequence([int(seed), k]).generate_state(1, np.uint32)[0])
        yield a, run(cut(births), s, positrons=cut(positrons), **chain_kw)


def bench_prepare(n, seed=None):
    """mu2efastsim.bench --prepare: the stop table named by $CETRACKER_STOPS, in host memory. With seed (the bench's
    --fresh-inputs passes seed=S+i before every pass), the n births of that seed are drawn here, outside the clock,
    and bench_run uses the same seed for the chain."""
    import os
    with np.load(os.environ["CETRACKER_STOPS"]) as f:
        stops = {k: np.asarray(f[k]) for k in ("x", "y", "z", "t")}
    if seed is None:
        return stops, int(n)
    return DeviceChain.births(stops, int(n), int(seed)), int(n), int(seed)


def bench_run(prepared, seed=1, digis=True, rpc_legs="pair", **chain_kw):
    """mu2efastsim.bench entry point: n births drawn from the stops (or the births bench_prepare drew for its seed,
    which then replaces `seed`), then the whole device chain. Returns the device outputs the timer waits on.
    rpc_legs (W4 approximation) has no effect here: CE births from stops have no positron."""
    if rpc_legs not in RPC_LEGS:
        raise ValueError(f"rpc_legs must be one of {RPC_LEGS}, not {rpc_legs!r}")
    if len(prepared) == 3:
        births, n, seed = prepared
        res = run(births, seed, digis=digis, **chain_kw)
    else:
        stops, n = prepared
        res = run(stops, seed, n=n, digis=digis, **chain_kw)
    return dict(track=res.get("track"), nrow=res["nrow"],
                steps_len=None if res["tracker"] is None else res["tracker"].steps["len"],
                digis=None if "digis" not in res else res["digis"]["adc"])


def bench_prepare_starts(n, seed=None):
    """mu2efastsim.bench --prepare for generator-file births (W3 DIO, W4 RPC): the file named by $CETRACKER_STARTS,
    n consecutive rows (births_from_starts; for an RPC file also positron_births_from_starts), outside the clock.
    Without a seed rows 0..n-1; with a seed (--fresh-inputs passes S+i before every pass) the n rows from seed*n on,
    wrapping at the end of the file, and bench_run_starts uses that seed for the chain.
    Returns (births, positrons or None, n, seed or None)."""
    import os
    with np.load(os.environ["CETRACKER_STARTS"], allow_pickle=False) as src:
        g = births_from_starts(src)
        gp = positron_births_from_starts(src) if has_pairs(src) else None
    rows = (int(seed or 0) * int(n) + np.arange(int(n))) % len(g)
    take = lambda f: None if f is None else f.iloc[rows].reset_index(drop=True)
    return take(g), take(gp), int(n), None if seed is None else int(seed)


def bench_run_starts(prepared, seed=1, digis=True, rpc_legs="pair", **chain_kw):
    """mu2efastsim.bench entry point for generator-file births (bench_prepare_starts): the whole device chain on the
    prepared births. An RPC file runs pair events (both legs, transport_pair) unless rpc_legs="electron" (W4
    approximation rpc_legs); a DIO file has no positrons and runs the electrons. With digis=False an RPC file runs the
    electron only whatever rpc_legs says (an exact speed setting): without digis the positron leg changes no track
    observable or tracker-entry state, only the merged straw steps and the dts-filter row count nrow_dts. Returns the
    device outputs the timer waits on."""
    if rpc_legs not in RPC_LEGS:
        raise ValueError(f"rpc_legs must be one of {RPC_LEGS}, not {rpc_legs!r}")
    births, positrons, n, s = prepared
    if s is not None:
        seed = s
    pair = rpc_legs == "pair" and digis                 # no digis: the positron leg changes no observable (exact)
    res = run(births, seed, digis=digis, positrons=positrons if pair else None, **chain_kw)
    return dict(track=res.get("track"), nrow=res["nrow"],
                steps_len=None if res["tracker"] is None else res["tracker"].steps["len"],
                digis=None if "digis" not in res else res["digis"]["adc"])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python3 -m beamfastsim.cetracker", description=__doc__.split("\n")[0])
    ap.add_argument("tables", nargs="*", help="StrawGasStepTableDumper tables of the Geant4 events (starts); "
                                              "none with --starts")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--gdml", required=True, help="tracker GDML (e.g. mu2e_run1a_v01.gdml)")
    ap.add_argument("--maps", nargs="+", required=True, help="G4BL .header files, first match wins; the DS map first (the tracker uses it alone)")
    ap.add_argument("--offline-root", required=True)
    ap.add_argument("--geom", default="Offline/Mu2eG4/geom/geom_common.txt")
    ap.add_argument("--backend", choices=("numpy", "device"), default="numpy")
    ap.add_argument("--device-float", choices=("float64", "float32"), default="float64")
    ap.add_argument("--device-loops", choices=("auto", "on", "off"), default="auto",
                    help="XLA device-side loops (mu2efastsim.devloops): auto (default: the W2 setting, off) or forced")
    ap.add_argument("--lanes", type=int, help="device chain: lanes per launch (default all)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-events", type=int)
    ap.add_argument("--chord-mm", type=float, default=10.0)
    ap.add_argument("--origin", nargs=3, type=float, default=ORIGIN)
    ap.add_argument("--stops", help="stop table npz (x, y, z, t): fresh unfiltered CE births, one per event of the "
                                    "tables, which then only carry the event identities")
    ap.add_argument("--starts", help="generator file in the cechain reference format instead of tables: DIO "
                                     "(diospec starts) or RPC (rpcspec) electrons, one event per row (the CLI writes "
                                     "the electron's injector table; RPC pairs run through bench_run_starts or "
                                     "run(positrons=))")
    ap.add_argument("--rpc-legs", choices=RPC_LEGS, default="pair",
                    help="W4 approximation rpc_legs; the CLI writes the electron's injector table either way and "
                         "records electron for an RPC file")
    ap.add_argument("--shards", nargs=2, type=int, metavar=("FIRST", "LAST"),
                    help="with --starts: keep these diospec shards (inclusive)")
    ap.add_argument("--complete-outer-wall", action="store_true",
                    help="tracker transport: the complete outer-minus-gas straw wall, wall-only chords included "
                         "(opt-in; default the gas-gated wall)")
    ap.add_argument("--eloss-rounds", type=int, choices=(16, 32), default=32,
                    help="device tracker: Poisson rounds of the Urban loss sampler (default 32; 16: approximation "
                         "eloss_poisson_rounds)")
    ap.add_argument("--lane-floor", type=int, choices=(8, 64), default=64,
                    help="device tracker: lane floor of the CE-chain, tracker and albedo transports (default 64; 8: "
                         "approximation lane_floor, a new random stream of the same model)")
    ap.add_argument("--albedo", default="default",
                    help="device tracker: downstream albedo library ('default': the shipped one; 'none': off)")
    ap.add_argument("--tracker", choices=("numpy", "device"), default="numpy",
                    help="tracker transport: NumPy fieldsteps (default) or the device twin (needs --backend device)")
    from mu2efastsim import approximations
    from .approximations import W2
    approximations.add_arguments(ap)
    a = ap.parse_args(argv)
    from mu2efastsim import devloops
    devloops.select("W2", a.device_loops)        # before the device modules create a JAX backend
    eloss_flag = a.eloss_rounds                  # as given (before the approximations set theirs)
    floor_flag = a.lane_floor
    try:
        selection = approximations.from_args(a, W2)
        selection.apply_namespace(a, ap)
    except ValueError as e:
        ap.error(str(e))
    if a.tracker != "device" or a.albedo == "none":
        selection.set_effective("calo_albedo", "none", "--albedo none" if a.tracker == "device" else
                                "the NumPy tracker has no albedo")
    if a.complete_outer_wall:
        selection.set_effective("straw_wall", "complete", "--complete-outer-wall")
    if a.tracker != "device":
        if eloss_flag != 32:
            ap.error("--eloss-rounds is a device tracker option (--tracker device)")
        if a.eloss_rounds != 32:                 # set by a preset or --approx: the NumPy tracker has no cap
            a.eloss_rounds = 32
            selection.set_effective("eloss_poisson_rounds", "rounds32", "the NumPy tracker's Poisson counts have "
                                    "no fixed rounds")
    elif eloss_flag == 16:
        selection.set_effective("eloss_poisson_rounds", "rounds16", "--eloss-rounds 16")
    if a.tracker != "device":
        if floor_flag != 64:
            ap.error("--lane-floor is a device tracker option (--tracker device)")
        if a.lane_floor != 64:                   # set by a preset or --approx: the NumPy tracker has no lanes
            a.lane_floor = 64
            selection.set_effective("lane_floor", "floor64", "lane_floor is wired for the device tracker only")
    elif floor_flag == 8:
        selection.set_effective("lane_floor", "floor8", "--lane-floor 8")
    if a.starts and (a.tables or a.stops):
        ap.error("--starts replaces the tables and --stops")
    if not a.starts and not a.tables:
        ap.error("give tables or --starts")
    if a.shards and not a.starts:
        ap.error("--shards needs --starts")
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if a.starts:
        paths = [a.starts]
        with np.load(a.starts, allow_pickle=False) as src:
            g = births_from_starts(src, a.shards)
            if has_pairs(src) and a.rpc_legs == "pair":
                selection.set_effective("rpc_legs", "electron", "the cetracker CLI writes the electron's injector "
                                        "table; pair events run through bench_run_starts or run(positrons=)")
    else:
        paths = tables.expand(a.tables)
        g = starts(paths)
    if a.stops:
        g = births_from_stops(np.random.default_rng(np.random.SeedSequence([a.seed, 2])), np.load(a.stops), g)
    if a.max_events is not None:
        g = g.iloc[:a.max_events].reset_index(drop=True)
    cg = cechain.from_offline(a.geom, a.offline_root)
    if a.tracker == "device":
        if a.backend != "device":
            raise SystemExit("--tracker device needs --backend device")
        ch = DeviceChain(a.offline_root, a.maps, a.gdml, geom=a.geom, dtype=a.device_float, origin=a.origin,
                         chord_mm=a.chord_mm, lanes=a.lanes, complete_outer_wall=a.complete_outer_wall,
                         eloss_rounds=a.eloss_rounds, lane_floor=None if a.lane_floor == 64 else a.lane_floor,
                         albedo=None if a.albedo == "none" else a.albedo)
        tic = time.perf_counter()
        res = ch.transport(g, a.seed)
        t_ce, t_trk = res["timing"]["cechain_s"], res["timing"]["tracker_s"]
        r = cechain.Result(**{k: (None if v is None else np.asarray(v)) for k, v in res["cechain"]._asdict().items()})
        ent = handoff(g, r)
        np.savez_compressed(out / "cechain.npz", **{k: v for k, v in r._asdict().items() if v is not None},
                            **{k: g[k].to_numpy() for k in KEY})
        from trkfastsim.sim import fieldsteps_jax as FJ
        keys = g[KEY].assign(sp=1)
        sel = np.asarray(res["has_entry"])
        steps = FJ.to_frame(res["tracker"], keys)                    # tracks without an entry have no rows
        final = FJ.final_frame(res["tracker"], keys)[sel].reset_index(drop=True)
    else:
        tic = time.perf_counter()
        r = run_cechain(g, cg, a.maps, seed=a.seed, backend=a.backend, device_float=a.device_float, lanes=a.lanes)
        t_ce = time.perf_counter() - tic
        ent = handoff(g, r)
        np.savez_compressed(out / "cechain.npz", **{k: v for k, v in r._asdict().items() if v is not None},
                            **{k: g[k].to_numpy() for k in KEY})
        tic = time.perf_counter()
        steps, final = tracker_steps(ent, a.gdml, a.maps, seed=a.seed, origin=a.origin, chord_mm=a.chord_mm,
                                     complete_outer_wall=a.complete_outer_wall)
        t_trk = time.perf_counter() - tic
    write_injector(out / "fasttrk_field.root", steps, ent)
    fin = final.reset_index(drop=True)
    if not set(KEY) <= set(fin.columns):
        fin = pd.concat([ent[KEY].reset_index(drop=True), fin], axis=1)
    tables.write(str(out / "states.root"), {"gen": g, "entries": ent, "final": fin}, as_ttree=True)
    report = dict(inputs=[Path(p).name for p in paths], events=len(g), seed=a.seed, backend=a.backend,
                  tracker=a.tracker,
                  births=("stops " + Path(a.stops).name if a.stops else
                          "starts " + Path(a.starts).name if a.starts else "tables"),
                  geom=a.geom, maps=[Path(m).name for m in a.maps], gdml=Path(a.gdml).name,
                  ce_fates={f: int((r.fate == k).sum()) for k, f in enumerate(cechain.FATES)},
                  entries=len(ent), steps=len(steps), events_with_steps=int(len(steps[KEY].drop_duplicates())),
                  ce_transport_s=round(t_ce, 3), tracker_transport_s=round(t_trk, 3))
    if a.complete_outer_wall:
        report["complete_outer_wall"] = True
    report["approximations"] = selection.record()
    (out / "handoff.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
