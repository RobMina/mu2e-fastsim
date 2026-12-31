"""TS transfer library (approximation W1 ``ts_transport_library``: the default on a CPU device, level platform, and
level library on any device): TS entrance -> DS entrance plane.

The W1 chain (:mod:`beamfastsim.tsdevice`) transports every TS-entrance state through the TS on the device
(``transport_ts``) and starts the DS stage (``transport_ds``) on the muons that reach the DS plane (z = geom.z_end, on
the DS side). This library replaces the TS transport by one donor draw (a hep-simlib transfer library, kind
``transfer``, name :data:`NAME`): the query's TS-entrance state (x, p, t, pdg) -> whether it reaches the DS plane as a
muon (``enter``) and, where it does, its DS-entrance state (x on the plane, p, t, pdg) and a remaining proper lifetime.

The donors are training transports of the fast TS itself (:func:`record`: tsdevice.transport_ts from jittered starts
of a reference, :func:`jitter_starts`), so the library error comes on top of the chain's own, and the stock references
stay the judge. A library depends on the TS geometry, the field and the TS Settings of its training chain: their
identity (:func:`ts_identity`: the GDML hash, the field configuration's map names and scale and the maps' contents,
the Settings and the physics knobs of tsdevice) is pinned in its manifest, and :func:`load` refuses another
(:class:`LibraryMismatch`).

Keys. Cells are species (pi-, mu-, pi+, mu+; the groups, :data:`PDGS`) x entrance |p| bin (:data:`NP` log-spaced
bins between the :data:`P_TAIL` and 1 - :data:`P_TAIL` quantiles of the training |p|; the rows beyond fall in the end
bins, so a few near-zero training momenta do not stretch the bins over a range without donors). Within a cell the
distance is taken in the keys :data:`KEYS`: cos(theta) of the direction about +z (the window key, in its own units),
and the entrance x, y, u_x, u_y and |p|, each scaled so that :data:`SPREAD_STEP` of its per-species spread in the
training starts counts as :data:`COS_SCALE` in cos(theta), the |p| step divided by the build's ``p_weight``
(:data:`P_WEIGHT`; above 1 the |p| match is tighter: the |p| change is transferred additively, and the fate of a
low-|p| query, which ranges out or not, depends steeply on |p|; the scaled distances grow with the weight while
MAX_DISTANCE stays, so more draws are level 1). There
is no azimuth fold: the TS bends in x and is not symmetric about any axis, so the entrance position and direction are
keys and every donor outcome is used in the global frame.

Cells: the coarse cell (species x |p| bin) is split into :data:`NF` ** 4 fine cells by equal-population bins of
:data:`FINE_KEYS` (per species, from the training starts). A query draws in its fine cell when that holds at least
:data:`FINE_MIN` donors, else in its coarse cell (``coarse`` in the output). Both kinds of cell sit in one table (each
donor once in each), so every query makes one draw of one compiled shape.

A draw: within the query's cell, the :data:`K` nearest donors in the scaled keys among a window of at most
:data:`WINDOW_CAP` of the cell's donors around the query in cos(theta) (hepsimlib.donors.nearest_centered_jax; a donor
outside the window is not considered), one picked by a uniform. The fine cells and the cap bound the candidates per
draw (the coarse-cell window of a large library holds ~1e6 donors); both are approximations of the coarse-cell search:
a donor across a fine-cell edge, or beyond the cap in cos(theta), is not a candidate. A capped window is centred on
the query's cos(theta); an uncapped one holds every donor within MAX_DISTANCE of it. Level 0: the pick is within
:data:`MAX_DISTANCE`; level 1: it is farther (still one of the K nearest in the window, not a uniform donor); level 2:
the coarse cell is empty, a uniform donor of the nearest occupied |p| bin of the query's species
(:func:`nearest_occupied`); level 3: the species has no donor, the query does not enter (fate :data:`NO_DONOR`).
:func:`domain_counts` counts the levels. A query of another species, with |p| <= 0, or off the training entrance
plane (z beyond the training starts' range by more than :data:`Z_TOL`) is refused before any draw (OutOfDomain).

Transfers from the picked donor (same species as the query):

- fate: the donor's TS fate (DS, wall, decay, ...); ``enter`` is fate DS with a muon, as tsdevice.run_chain's;
- |p| at the DS entrance: the query's entrance |p| plus the donor's change (exit minus entrance |p|), so a donor at a
  nearby momentum serves a continuous spectrum; a sum at or below zero has ranged out (fate RANGEOUT, no entry);
- time: the query's t plus the donor's transit times the donor's entrance speed over the query's (path length kept;
  the speed is that of the entrance species, the same for both; a pion that decays on the way is scaled alike);
- direction: the donor's exit direction with its sin(theta) about z scaled by the query's over the donor's sin(theta)
  at the entrance (entrylib's ``_pitch``: the TS1 and TS5 fields both run along z, the field sets the ratio of the
  sines, and material loss scales the transverse and total momentum alike; multiple scattering does not scale with the
  sine, so the ratio also stretches the donor's own scattering); the transverse azimuth and the sign of u_z stay the
  donor's; renormalised;
- position: the donor's exit x, y on the plane (its z is the plane's);
- species: the donor's exit species. Donors share the query's entrance species, so this is the chain's rule applied to
  the query: a muon keeps its pdg, a pion that decayed in the TS is a muon of pdg -13 * sign(pion pdg) (tsdevice);
- remaining proper lifetime at the DS entrance: a fresh Exp(tau_mu) draw (muon decay is memoryless), from a key
  derived per query index (tsdevice.particle_keys).

The draw sees the donor only through its entrance keys, so correlations of the exit state with anything else of the
query (its time, its history before the TS) are not carried. Device draws run in chunks of queries (at most
:data:`CHUNK`, fewer when the cos(theta) window is wide: :func:`default_chunk`), so their memory does not grow with the
call size.

    rec = record(chain, x, p, t, pdg, seed=..)            # host: training TS transport of jittered starts
    tab = build([rec, ...], ts_identity(gdml, cfg, root, maps, settings))
    save(path, tab, **provenance)
    dl = to_device(load(path, identity), dtype)
    ts, ds = run_chain_library(chain, dl, x, p, t, pdg, seed)   # device: library TS, then tsdevice.transport_ds

The shipped library: :data:`REGISTRY` names it (:data:`SHIPPED`, a release asset of the repository, downloaded into
the cache :data:`CACHE_ENV`, else MU2EFS_LIBRARY_CACHE, else ~/.cache/mu2efastsim/libraries/tslib, on first use,
its sha256 and content hash pinned). TSLIB_PATH, when
set, names another library file instead (development libraries; the run records its content hash either way).
:func:`library_path` resolves the two. The default level of the W1 chain on a CPU device (platform) and level library
draw from it: tsdevice.bench_chain and the tsdevice CLI (``--ts-library``), and the library-only bench entry below.

Known systematic of the shipped library (v1, 20M donors from 2 x 4 x 2.5M jittered starts of the development
lineages, p_weight 2), held out against the transported TS on 25,334 TS entrances x 8 seeds with the 10 mm DS step:
the DS-entrance y of entering muons is low by 1.3-1.7 mm (about 3 mm in the lowest-|p| fifth), against a 48 mm spread
of y; x, p, pT, t, the counts, the foil profile and the stop-time quantiles agree. The fidelity record is in
``beam/docs/tslib.md``.

CLI (training records with the TSDEV_* chain, then the library; or the two steps in two jobs):
  python -m beamfastsim.tslib build --reference DEV.npz --n N --frac F --seed S --out LIB.npz [--dtype ...]
  python -m beamfastsim.tslib records --reference DEV.npz --n N --frac F --seed S --out REC.npz [--dtype ...]
  python -m beamfastsim.tslib build --records REC.npz [REC2.npz ...] --out LIB.npz [--p-weight W] [--p-tail Q]
Bench entry: ``beamfastsim.tslib:bench_chain`` with ``--prepare beamfastsim.tslib:bench_prepare`` and
``--approx ts_transport_library=library`` (the library on any device), the library from :func:`library_path`; the
tsdevice entry draws from it at the default level on a CPU device. Mu2e frame, mm, ns, MeV.
"""
import argparse
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from mu2efastsim.library import hashing as LH
from mu2efastsim.library import store as LS
from mu2efastsim.library.domain import DomainCounter, OutOfDomain
from mu2efastsim.library.registry import Registry, default_cache

from . import entrylib as EL, tsdevice as TD, tsphysics as phys


class LibraryMismatch(ValueError):
    """A TS library built for another TS geometry, field or TS settings than the run's (refused at load)."""


SCHEMA = 2
NAME = "beam.tslib-ts"
FALLBACK = "donor_level"        # 0 nearest within max_distance, 1 nearest beyond, 2 nearest |p| bin, 3 none
PDGS = (-211, 13, 211, -13)     # the groups: pi-, mu-, pi+, mu+
K = 8                           # nearest donors drawn among
MAX_DISTANCE = 0.06             # window half width in cos(theta), and the far threshold of the scaled distance
COS_SCALE = 0.02                # one scale step of a key counts as this much cos(theta)
SPREAD_STEP = 0.1               # one scale step of a fine key: this fraction of its per-species training spread
KEYS = ("cos", "x", "y", "ux", "uy", "p")
W = KEYS.index("cos")           # the window key
NP = 16                         # log-spaced entrance |p| bins (at most)
P_TAIL = 1e-4                   # the |p| bins span the training |p| between this quantile and 1 - it (build time)
P_WEIGHT = 1.0                  # weight of the |p| key: its scale step is SPREAD_STEP of its spread / this (build time)
FINE_KEYS = ("x", "y", "ux", "uy")      # binned within a coarse cell into the fine cells
NF = 4                          # equal-population bins per fine key and species (build time; NF**4 fine cells)
FINE_MIN = K                    # a query's fine cell serves it when it holds at least this many donors
WINDOW_CAP = 1024               # candidate donors per draw, at most (the cos(theta)-centred window; draw time)
Z_TOL = 1.0                     # mm: queries this far beyond the training starts' z range are refused
CHUNK = 16384                   # queries per device draw step, at most
CHUNK_PAIRS = 1 << 22           # query x window-candidate pairs per draw step on a GPU, at most (memory ~ pairs x keys)
CPU_CHUNK_PAIRS = 1 << 18       # the same on a CPU: a step's window arrays stay in cache (draw_chunk_pairs)
NO_DONOR = len(TD.FATES)        # fate of a query without any donor of its species (level 3)
FATES = TD.FATES + ("no_donor",)
LIFE_TAG = 0x7FFFFFF1           # folded into each query's key for its DS-entrance lifetime
PICK_TAG = 0x7FFFFFF2           # folded into each query's key for its two donor-pick uniforms
LIBRARY = "library"             # the argument of level library (ts_library=); level transport sets "transport"
SOURCE = "TSLIB_PATH"           # a library file other than the shipped one (development libraries), when set
SHIPPED = NAME                  # the registry name of the shipped library (its highest version)
REGISTRY = Path(__file__).resolve().parent / "data" / "tslib_registry.json"
CACHE_ENV = "MU2EFS_TSLIB_CACHE"     # download cache of the shipped library (else the library cache, tslib/)
IDENTITY_ENV = ("TSDEV_GDML", "TSDEV_FIELD_CONFIG", "TSDEV_OFFLINE_ROOT", "TSDEV_MAPS")


# ---- identity ------------------------------------------------------------------------------------------------------

def _settings_dict(settings):
    s = TD.Settings() if settings is None else settings
    return {k: float(v) for k, v in s._asdict().items()}


def ts_identity(gdml, field_config, offline_root, maps, settings=None):
    """Hash of what the TS transfer depends on: the TS GDML (sha256), the field configuration's map names and scale
    factor with each map's contents (entrylib.maps_identity: header and grid), the TS Settings of the training chain
    (default tsdevice.Settings()) and the physics knobs tsdevice reads from the environment (material slots, loss
    sampling dtype, float64 shortening margin). The training precision is not part of it: one library serves both
    dtypes (it is recorded in the table, ``train_dtype``)."""
    from . import simpleconfig
    params = simpleconfig.read(str(field_config), str(offline_root))
    names = [Path(n).name for n in list(params["bfield.innerMaps"]) + list(params["bfield.outerMaps"])]
    return LH.digest(dict(gdml=LH.file_sha256(gdml), map_names=names,
                          maps=str(EL.maps_identity([Path(maps) / n for n in names])),
                          scale=str(params.get("bfield.scaleFactor")), settings=_settings_dict(settings),
                          material_slots=int(TD.MATERIAL_SLOTS), eloss_dtype=str(TD.ELOSS_DTYPE),
                          shrink_margin_f64=float(TD.SHRINK_MARGIN_F64)))


def env_identity(settings=None):
    """:func:`ts_identity` of the TSDEV_* chain (TSDEV_GDML, TSDEV_FIELD_CONFIG, TSDEV_OFFLINE_ROOT, TSDEV_MAPS)."""
    return ts_identity(*(TD._env(n) for n in IDENTITY_ENV), settings)


# ---- keys (NumPy or jax.numpy through xp) --------------------------------------------------------------------------

def species(xp, pdg):
    """Group index of each pdg in :data:`PDGS` (-1: not a TS species)."""
    code = xp.full(pdg.shape, -1)
    for i, c in enumerate(PDGS):
        code = xp.where(pdg == c, i, code)
    return code


def keys(xp, x, p):
    """Unscaled keys [n, 6] in :data:`KEYS` order, the unit directions and |p| of entrance states."""
    pm = xp.linalg.norm(p, axis=1)
    u = p / xp.maximum(pm, 1e-30)[:, None]
    return xp.stack([u[:, 2], x[:, 0], x[:, 1], u[:, 0], u[:, 1], pm], axis=1), u, pm


def _spreads_of(k, sp):
    """Per-species standard deviation of each key [4, 6]; the all-species one where a species has under 2 rows."""
    out = np.tile(np.std(k, axis=0) if len(k) else np.zeros(len(KEYS)), (len(PDGS), 1))
    for s in range(len(PDGS)):
        if np.sum(sp == s) >= 2:
            out[s] = np.std(k[sp == s], axis=0)
    return out


def spreads(x, p, pdg):
    """Per-species spreads [4, 6] (:data:`KEYS` order) of entrance states (host)."""
    k, _, _ = keys(np, np.asarray(x, float), np.asarray(p, float))
    return _spreads_of(k, species(np, np.asarray(pdg)))


def _scales(spread, p_weight=P_WEIGHT):
    """Key scales [4, 6]: cos(theta) in its own units (:data:`COS_SCALE`), the other keys :data:`SPREAD_STEP` times
    their spread (one natural unit times SPREAD_STEP for a key without spread), the |p| one divided by p_weight."""
    sc = SPREAD_STEP * np.where(spread > 0, spread, 1.0)
    sc[:, W] = COS_SCALE
    sc[:, KEYS.index("p")] /= p_weight
    return sc


def _log_edges(v, nb, tail=P_TAIL):
    """At most nb log-spaced bins between the ``tail`` and 1 - ``tail`` quantiles of the positive values of v (tail
    0: their whole range); the outer edges at -/+1e30, so the values beyond fall in the end bins."""
    v = v[np.isfinite(v) & (v > 0)]
    lo, hi = (np.quantile(v, [tail, 1.0 - tail]) if len(v) else (0.0, 0.0))
    if not hi > lo:
        return np.array([-1e30, 1e30])
    e = np.geomspace(lo, hi, nb + 1)
    e[0], e[-1] = -1e30, 1e30
    return e


def _bins(edges, v, xp=np):
    return xp.clip(xp.searchsorted(edges, v, side="right") - 1, 0, edges.shape[0] - 2)


FINE_IDX = tuple(KEYS.index(k) for k in FINE_KEYS)


def fine_edges(k, sp, nf=NF):
    """Inner bin edges [4 species, 4 fine keys, nf - 1] of :data:`FINE_KEYS`: the per-species quantiles at 1/nf,
    2/nf, ... of the unscaled keys ``k`` [n, 6] (equal-population bins); a species without rows gets +inf edges
    (one bin)."""
    out = np.full((len(PDGS), len(FINE_KEYS), max(nf - 1, 0)), np.inf)
    if nf <= 1:
        return out
    q = np.arange(1, nf) / nf
    for s in range(len(PDGS)):
        rows = k[sp == s]
        if len(rows):
            out[s] = np.quantile(rows[:, FINE_IDX], q, axis=0).T
    return out


def fine_bin(xp, inner, sp, k):
    """Fine-cell index in [0, nf**4) of each row: its bin of each fine key (the number of its species' inner edges at
    or below the key) in mixed radix, ``inner`` from :func:`fine_edges`."""
    nf = inner.shape[2] + 1
    kf = xp.stack([k[:, i] for i in FINE_IDX], axis=1)
    b = xp.sum(kf[:, :, None] >= inner[sp], axis=2)
    idx = xp.zeros_like(b[:, 0])
    for j in range(len(FINE_KEYS)):
        idx = idx * nf + b[:, j]
    return idx


# ---- training starts and records (host) ----------------------------------------------------------------------------

def _refuse_species(pdg):
    bad = np.flatnonzero(species(np, np.asarray(pdg)) < 0)
    if bad.size:
        raise OutOfDomain(NAME, "species (pdg)", bad)


def jitter_starts(ref, n, rng, frac):
    """n training starts drawn with replacement from a reference's rows (x, p, t, pdg; tsdevice.load_reference),
    each key smeared by Gaussian noise of ``frac`` times that key's per-species spread in the reference
    (:func:`spreads`): x and y in the entrance plane (z, t and pdg are the row's), the direction (u_x, u_y and
    u_z = cos(theta), then renormalised) and |p| (a smeared |p| at or below zero keeps the row's). Returns dict x, p,
    t, pdg and ``row`` (the reference row of each start)."""
    x, p, t = (np.asarray(ref[k], float) for k in ("x", "p", "t"))
    pdg = np.asarray(ref["pdg"]).astype(np.int64)
    _refuse_species(pdg)
    sp = species(np, pdg)
    k, u, pm = keys(np, x, p)
    s = frac * _spreads_of(k, sp)
    idx = rng.integers(0, len(pdg), int(n))
    s = s[sp[idx]]
    g = rng.normal(size=(len(idx), 6))
    x1 = x[idx].copy()
    x1[:, 0] += g[:, 0] * s[:, KEYS.index("x")]
    x1[:, 1] += g[:, 1] * s[:, KEYS.index("y")]
    u1 = u[idx] + np.stack([g[:, 2] * s[:, KEYS.index("ux")], g[:, 3] * s[:, KEYS.index("uy")], g[:, 4] * s[:, W]], 1)
    norm = np.linalg.norm(u1, axis=1)
    u1 = np.where(norm[:, None] > 0, u1 / np.where(norm > 0, norm, 1.0)[:, None], u[idx])
    pm1 = pm[idx] + g[:, 5] * s[:, KEYS.index("p")]
    pm1 = np.where(pm1 > 0, pm1, pm[idx])
    return dict(x=x1, p=u1 * pm1[:, None], t=t[idx].copy(), pdg=pdg[idx].copy(), row=idx)


def env_chain(settings=None, dtype=None):
    """The TSDEV_* chain (tsdevice.load_chain, as tsdevice._bench_resident reads the variables; the DS offline root
    defaults to TSDEV_OFFLINE_ROOT). settings: the TS Settings (default tsdevice.Settings()); dtype: default
    TSDEV_DTYPE or float64."""
    root = TD._env("TSDEV_OFFLINE_ROOT")
    return TD.load_chain(TD._env("TSDEV_GDML"), TD._env("TSDEV_FIELD_CONFIG"), root, TD._env("TSDEV_MAPS"),
                         TD._env("TSDEV_DS_GEOM"), os.environ.get("TSDEV_DS_OFFLINE_ROOT") or root,
                         TD._env("TSDEV_DS_MAP"), settings=TD.Settings() if settings is None else settings,
                         pool=int(os.environ["TSDEV_POOL"]) if os.environ.get("TSDEV_POOL") else None,
                         dtype=dtype or os.environ.get("TSDEV_DTYPE", "float64"))


def record(chain, x, p, t, pdg, seed=0):
    """Training transport: the fast TS (tsdevice.transport_ts of ``chain``, or of :func:`env_chain` when None) from
    host starts, with the TS key of tsdevice.run_chain(seed) (so the TS stage of run_chain on the same inputs and seed
    gives the same outcomes). Returns host arrays per start: species, the entrance state (x0, p0, t0, pdg0), the TS
    fate, the end state (x1, p1, t1, pdg1; on the DS plane where fate is DS) and ``enter`` (fate DS as a muon)."""
    x, p, t = (np.asarray(v, float) for v in (x, p, t))
    pdg = np.asarray(pdg).astype(np.int64)
    _refuse_species(pdg)
    chain = env_chain() if chain is None else chain
    with TD.precision_scope(chain.dtype):
        k_ts, _ = jax.random.split(jax.random.PRNGKey(seed))
        ts = TD.transport_ts(chain.ts_chunk, chain.ts_geom, x, p, t, pdg, k_ts, pool=chain.pool, tail=chain.ts_tail)
        fate, pdg1 = np.asarray(ts.fate).astype(np.int8), np.asarray(ts.pdg).astype(np.int64)
        x1, p1, t1 = (np.asarray(v, float) for v in (ts.x, ts.p, ts.t))
    return dict(species=species(np, pdg).astype(np.int8), x0=x, p0=p, t0=t, pdg0=pdg, fate=fate, x1=x1, p1=p1, t1=t1,
                pdg1=pdg1, enter=(fate == TD.DS) & (np.abs(pdg1) == 13))


def save_records(path, rec, meta=None):
    """Records with their metadata (JSON: identity, settings, dtype, seeds, ...)."""
    np.savez_compressed(path, meta=np.array(json.dumps(meta or {})), **rec)


def load_records(path):
    """(records, metadata) of :func:`save_records`."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files if k != "meta"}, json.loads(str(z["meta"])) if "meta" in z.files else {}


def concat(records):
    return {k: np.concatenate([r[k] for r in records]) for k in records[0]}


# ---- build (host) --------------------------------------------------------------------------------------------------

def _table(group, fine, n_coarse, n_groups, skeys, outputs):
    """Donors sorted by (cell, window key, row), per-cell start/count and the window (hepsimlib.donors.window_table),
    each donor once in its coarse cell (``group``, below n_coarse) and once in its fine cell (``fine``); ``order``
    gives the record row of each sorted entry. Outputs in record order. The level-2 draw reads the coarse cells'
    blocks (:func:`nearest_occupied`)."""
    from hepsimlib import donors as HD
    n = len(group)
    both = np.concatenate([group, fine])
    order, start, count, ks, window = HD.window_table(both, np.concatenate([skeys[:, W], skeys[:, W]]), n_groups,
                                                      MAX_DISTANCE)
    rows = (order % n) if n else order
    out = dict(order=rows.astype(np.int64), start=start, count=count, skey=ks, keys=skeys[rows],
               window=np.int64(window))
    out.update(outputs)
    return out


def build(records, identity, storage=np.float32, train_dtype="unrecorded", nf=NF, window_cap=WINDOW_CAP,
          p_weight=P_WEIGHT, p_tail=P_TAIL):
    """The library from training records (:func:`record`, concatenated or a list) of the chain whose identity is
    ``identity`` (:func:`ts_identity`, or a tag). Floats stored as ``storage`` (float32: about 1e-4 mm of rounding at
    TS coordinates). train_dtype: the training chain's precision, recorded. nf: fine bins per fine key; window_cap:
    the default candidate cap (:func:`to_device` can lower or raise it up to the full window). p_weight: weight of
    the |p| key (:data:`P_WEIGHT`); p_tail: the tail quantile of the |p| bins (:data:`P_TAIL`). Both are stored."""
    if int(nf) < 1 or int(window_cap) < K:
        raise ValueError(f"tslib.build: nf must be >= 1 (got {nf}) and window_cap >= K = {K} (got {window_cap})")
    if not (np.isfinite(float(p_weight)) and float(p_weight) > 0) or not 0 <= float(p_tail) < 0.5:
        raise ValueError(f"tslib.build: p_weight must be finite and > 0 (got {p_weight}) and p_tail in [0, 0.5) "
                         f"(got {p_tail})")
    rec = concat(records) if isinstance(records, (list, tuple)) else records
    st = np.dtype(storage)
    sp = rec["species"].astype(np.int64)
    k, u0, pm0 = keys(np, np.asarray(rec["x0"], float), np.asarray(rec["p0"], float))
    spread = _spreads_of(k, sp)
    scales = _scales(spread, float(p_weight))
    e = _log_edges(pm0, NP, float(p_tail))
    nb = len(e) - 1
    group = sp * nb + _bins(e, pm0)
    inner = fine_edges(k, sp, nf)
    n_coarse, n_fine = len(PDGS) * nb, nf ** len(FINE_KEYS)
    fine = n_coarse + group * n_fine + fine_bin(np, inner, sp, k)
    fate = np.asarray(rec["fate"]).astype(np.int8)
    pdg1 = np.asarray(rec["pdg1"]).astype(np.int64)
    ds = fate == TD.DS
    p1 = np.asarray(rec["p1"], float)
    pm1 = np.linalg.norm(p1, axis=1)
    u1 = p1 / np.maximum(pm1, 1e-30)[:, None]
    out = dict(fate=fate, enter=ds & (np.abs(pdg1) == 13), pdg1=pdg1,
               x1=np.where(ds[:, None], rec["x1"], 0.0).astype(st), u1=np.where(ds[:, None], u1, 0.0).astype(st),
               dp=np.where(ds, pm1 - pm0, 0.0).astype(st), dt=np.where(ds, rec["t1"] - rec["t0"], 0.0).astype(st),
               uz0=u0[:, 2].astype(st), p0=pm0.astype(st))
    z0 = np.asarray(rec["x0"], float)[:, 2]
    tab = _table(group, fine, n_coarse, n_coarse * (1 + n_fine), (k * (COS_SCALE / scales[sp])).astype(st), out)
    tab["window_full"] = tab["window"]
    tab["window"] = np.int64(min(int(tab["window"]), int(window_cap)))
    tab.update(schema=np.int64(SCHEMA), p_edges=e, spread=spread, scales=scales, fine_inner=inner,
               p_weight=np.float64(p_weight), p_tail=np.float64(p_tail),
               z_lo=np.float64(z0.min() if len(z0) else 0.0), z_hi=np.float64(z0.max() if len(z0) else 0.0),
               pdgs=np.asarray(PDGS, np.int64), identity=np.array(str(identity)),
               train_dtype=np.array(str(train_dtype)))
    return tab


# ---- manifest, save, load ------------------------------------------------------------------------------------------

def manifest(tab, **provenance):
    outputs = [dict(name="enter", unit="1", dtype="bool", description="reached the DS entrance plane as a muon"),
               dict(name="fate", unit="1", dtype="int8", description="the donor's TS fate (tsdevice.FATES)"),
               dict(name="pdg1", unit="1", dtype="int64", description="the donor's species at its TS end"),
               dict(name="x1", unit="mm", dtype="float", description="DS-entrance position (fate DS; else 0)"),
               dict(name="u1", unit="1", dtype="float", description="DS-entrance direction (fate DS; else 0)"),
               dict(name="dp", unit="MeV/c", dtype="float", description="DS-entrance minus TS-entrance |p| (fate DS)"),
               dict(name="dt", unit="ns", dtype="float", description="DS-entrance minus TS-entrance time (fate DS)"),
               dict(name="uz0", unit="1", dtype="float", description="TS-entrance direction z (pitch transfer)"),
               dict(name="p0", unit="MeV/c", dtype="float", description="TS-entrance |p| (speed ratio)")]
    fields = dict(
        name=NAME, subsystem="beam", version=1, kind="transfer",
        description="TS transfer: TS-entrance state (species, |p| bin, cos(theta), x, y, u_x, u_y, |p|) -> DS "
                    "entrance plane state as a muon or not, drawn whole from the nearest training donors of the fast "
                    "TS transport (approximation W1 ts_transport_library: the default on a CPU device, and level "
                    "library); the TS geometry, field and TS settings are pinned by identity.",
        axes=[], outputs=outputs,
        dtype=dict(storage={"keys and outputs": str(tab["keys"].dtype), "edges and spreads": "float64",
                            "indices": "int64"}, compute=["float32", "float64"],
                   notes="keys and outputs cast to the compute dtype on the device; indices int64 (JAX x64); the "
                         f"training chain ran in {tab['train_dtype']}; the per-donor outputs have one row per donor "
                         "and the cell table (keys, skey, order) two, each donor once in its fine cell and once in "
                         "its coarse cell"),
        rng=dict(host="numpy.random.Generator: two uniforms and one exponential per row (sample_numpy)",
                 device="jax.random key: split into a pick key and a lifetime key, each giving one key per query "
                        "index (tsdevice.particle_keys) for its two uniforms and its lifetime; the chain passes its "
                        "TS key",
                 draws_per_row=3),
        domain=dict(coverage="TS-entrance states of the four species on the training entrance plane (z within "
                             f"{Z_TOL} mm of the training starts' range), |p| > 0; others are refused",
                    fallbacks=[dict(name=FALLBACK, levels={
                        "0": "the picked donor (one of the K nearest) within max_distance",
                        "1": "the picked donor (still one of the K nearest in the cos(theta) window) beyond "
                             "max_distance",
                        "2": "uniform in the nearest occupied |p| bin of the species (empty coarse cell)",
                        "3": "no donor of the species: not entering"},
                        description="the level is the picked donor's")]),
        assumptions=[dict(name="no azimuth fold", description="the TS is not symmetric: entrance x, y and direction "
                          "are keys and donor outcomes are used in the global frame", tested=False),
                     dict(name="momentum shift", description="the query takes the donor's |p| change; a sum at or "
                          "below zero has ranged out", tested=False),
                     dict(name="time transfer", description="the donor's transit scaled by its entrance speed over "
                          "the query's (same species, path length kept)", tested=False),
                     dict(name="pitch transfer", description="the donor's exit sin(theta) about z scaled by the "
                          "query's over the donor's at the entrance (entrylib._pitch); multiple scattering does not "
                          "scale with the sine, so the ratio also stretches the donor's scattering", tested=False),
                     dict(name="exit position", description="the donor's exit x, y on the DS plane, unchanged",
                          tested=False),
                     dict(name="memoryless decay", description="a fresh Exp(tau_mu) lifetime at the DS entrance",
                          tested=False),
                     dict(name="fine cells and candidate cap", description="the K nearest are searched in the "
                          "query's fine cell (equal-population bins of x, y, u_x, u_y; its coarse cell when the fine "
                          f"one holds under {FINE_MIN} donors) among at most window_cap donors centred on its "
                          "cos(theta), not in the whole coarse cell", tested=False)],
        geometry=dict(tag="TS GDML, field maps and TS Settings (tslib.ts_identity)", hash=str(tab["identity"])),
        config_hash=LH.digest(dict(K=K, max_distance=MAX_DISTANCE, cos_scale=COS_SCALE, spread_step=SPREAD_STEP,
                                   keys=KEYS, np=NP, z_tol=Z_TOL, draw="nearest_centered", **_p_config(tab),
                                   fine_keys=FINE_KEYS, nf=int(np.asarray(tab["fine_inner"]).shape[2]) + 1,
                                   fine_min=FINE_MIN, window_cap=int(tab["window"]), pitch="sine_ratio",
                                   entrylib_pitch=dict(perp_min=EL.PERP_MIN, s_cap=EL.S_CAP), schema=SCHEMA)))
    reasons = dict(source="not given to save()", generator="not given to save()", release="not given to save()",
                   seeds="not given to save()", split="not given to save()")
    fields.update(provenance)
    if "validation" not in provenance:
        fields["validation"] = dict(status="not validated", record=None)
    unrecorded = dict(provenance.get("unrecorded", {}))
    for k, why in reasons.items():
        if fields.get(k) is None:
            fields[k] = None
            unrecorded.setdefault(k, why)
    fields["unrecorded"] = unrecorded
    return fields


def _p_config(tab):
    """The |p| build constants of a library for its config hash: its p_weight and p_tail, none when they are weight 1
    and tail 0 (the whole |p| range), which is how a library built before they were stored was built, so its hash
    is unchanged."""
    c = dict(p_weight=float(tab.get("p_weight", 1.0)), p_tail=float(tab.get("p_tail", 0.0)))
    return {} if c == dict(p_weight=1.0, p_tail=0.0) else c


def save(path, tab, **provenance):
    return LS.save(Path(path), tab, manifest(tab, **provenance))


def registry(path=None, cache=None):
    """The TS library registry (file, sha256, content hash, TS identity and release asset URL per library; path None:
    :data:`REGISTRY`)."""
    return Registry.read(REGISTRY if path is None else path, cache=cache or default_cache(CACHE_ENV, "tslib"))


def library_path(download=True, identity=None):
    """The library file of level platform (on a CPU) and level library: TSLIB_PATH when set, else the shipped
    library (:data:`SHIPPED` in :data:`REGISTRY`, fetched into the cache, sha256 checked). Returns (path, the content
    hash to pin or None for a TSLIB_PATH file). identity: the run's TS identity (:func:`ts_identity`); a registered
    library built for another is refused (:class:`LibraryMismatch`) before it is downloaded."""
    own = os.environ.get(SOURCE)
    if own:
        return Path(own), None
    reg = registry()
    key = reg.find(SHIPPED)
    built = reg.entries[key].get("identity")
    if identity is not None and built is not None and str(built) != str(identity):
        raise LibraryMismatch(f"the shipped {NAME} ({key}) is built for another TS geometry, field or TS settings "
                              f"({built} != {identity})")
    return reg.fetch(key, download=download), reg.entries[key]["content_hash"]


def domain_refusals(lib, x, p, pdg):
    """Rows the library would refuse (:func:`_codes`: species, |p|, entrance plane z), as {axis: count}; empty when it
    answers every row."""
    codes = np.asarray(_codes(np, float(lib["z_lo"]), float(lib["z_hi"]), np.asarray(x, float),
                              np.asarray(p, float), np.asarray(pdg)))
    names = {1: "species (pdg)", 2: "momentum |p| > 0", 3: "entrance plane z"}
    return {names[c]: int(np.sum(codes == c)) for c in (1, 2, 3) if np.any(codes == c)}


def content_hash(path):
    """The content hash in a library file's manifest (read from the manifest alone; :func:`load` checks it)."""
    with np.load(Path(path), allow_pickle=False) as z:
        return json.loads(str(z["__manifest__"]))["content_hash"]


def load(path, identity, pin=None):
    """The library (arrays, read-only), checked against the run's TS identity (:func:`ts_identity`, or the tag it was
    built with) and, when given, its pinned content hash ``pin``. Another schema, identity or content is refused."""
    expect = {"name": NAME} if pin is None else {"name": NAME, "content_hash": pin}
    t = LS.load(Path(path), expect=expect).as_dict()
    if int(t["schema"]) != SCHEMA:
        raise LibraryMismatch(f"{path}: {NAME} schema {int(t['schema'])}, this code reads schema {SCHEMA}; rebuild "
                              "the library from its training records")
    if str(t["identity"]) != str(identity):
        raise LibraryMismatch(f"{path}: {NAME} built for another TS geometry, field or TS settings "
                              f"({t['identity']} != {identity})")
    return t


# ---- draws and transfers -------------------------------------------------------------------------------------------

def _cells(xp, tab, x, p, pdg):
    """Per query: the cell it draws in (its fine cell when that holds at least FINE_MIN donors, else its coarse
    cell), its coarse cell, the scaled keys, unit direction and |p|, and whether it drew in its (non-empty) coarse
    cell instead of its fine cell (False for a level-2/3 query, whose coarse cell is empty)."""
    k, u, pm = keys(xp, x, p)
    sp = species(xp, pdg)
    e = xp.asarray(tab["p_edges"])
    coarse = sp * (e.shape[0] - 1) + _bins(e, pm, xp)
    inner = xp.asarray(tab["fine_inner"]).astype(k.dtype)
    n_fine = (inner.shape[2] + 1) ** len(FINE_KEYS)
    fine = len(PDGS) * (e.shape[0] - 1) + coarse * n_fine + fine_bin(xp, inner, sp, k)   # after the coarse cells
    count = xp.asarray(tab["count"])
    use_coarse = count[fine] < FINE_MIN
    group = xp.where(use_coarse, coarse, fine)
    return group, coarse, k * (COS_SCALE / xp.asarray(tab["scales"])[sp]), u, pm, use_coarse & (count[coarse] > 0)


def _transfer(xp, tab, row, level, u, pm, t, pdg, life):
    """The query's outcome from its picked donor ``row`` (level 3: none)."""
    ok = level < 3
    r = xp.maximum(row, 0)
    fd = tab["fate"][r]
    reach = ok & (fd == TD.DS)
    pout = pm + tab["dp"][r]
    ran_out = reach & (pout <= 0)
    ds = reach & ~ran_out
    fate = xp.where(ok, xp.where(ran_out, TD.RANGEOUT, fd), NO_DONOR).astype(np.int8)
    pdg_out = xp.where(ok, tab["pdg1"][r], pdg)
    enter = ds & (xp.abs(pdg_out) == 13)
    mass = xp.where(xp.abs(pdg) == 211, phys.MPI, phys.MMU)
    p0 = tab["p0"][r]
    ratio = (p0 / xp.hypot(p0, mass)) / xp.maximum(pm / xp.hypot(pm, mass), 1e-12)
    u1 = EL._pitch(xp, tab["u1"][r], u[:, 2], tab["uz0"][r])
    u1 = u1 / xp.maximum(xp.linalg.norm(u1, axis=1), 1e-30)[:, None]
    return dict(enter=enter, fate=fate, x=xp.where(ds[:, None], tab["x1"][r], 0.0),
                p=xp.where(ds[:, None], xp.maximum(pout, 0.0)[:, None] * u1, 0.0),
                t=xp.where(ds, t + tab["dt"][r] * ratio, 0.0), pdg=pdg_out, remaining=xp.where(enter, life, 0.0),
                level=level.astype(np.int8), donor=xp.where(ok, row, -1))


def _placement(xp, skey, start, count, q, window, capped, iters=None):
    """Per query, the half width its candidate window is placed on (hepsimlib.donors.nearest_centered*): MAX_DISTANCE
    (the window centred on the cell's rows within MAX_DISTANCE of the query in cos(theta), so all of them are
    candidates) when those rows fit the window, as always for the full window; 0 when a capped window cannot hold
    them, so it is centred on the query itself (not started at the query's cos(theta) minus MAX_DISTANCE)."""
    if not capped:
        return xp.full(q.shape, MAX_DISTANCE, q.dtype)
    if xp is np:
        lo, hi = (np.array([s + np.searchsorted(skey[s:s + c], v + sgn * MAX_DISTANCE, side=side)
                            for s, c, v in zip(start, count, q)], np.int64).reshape(len(q))
                  for sgn, side in ((-1, "left"), (1, "right")))
    else:
        from hepsimlib import donors as HD
        lo = HD.segment_searchsorted_jax(skey, start, start + count, q - MAX_DISTANCE, "left", iters)
        hi = HD.segment_searchsorted_jax(skey, start, start + count, q + MAX_DISTANCE, "right", iters)
    return xp.where(hi - lo > window, 0.0, MAX_DISTANCE).astype(q.dtype)


def _draw_numpy(t, group, coarse, kq, u, window_cap=None):
    """Host twin of the device draw (hepsimlib.donors.nearest_centered; tests and small checks). window_cap as
    :func:`to_device`'s."""
    from hepsimlib import donors as HD
    keys_ = t["keys"]

    def metric(i, pos):
        d = keys_[pos] - kq[i]
        return np.sum(d * d, axis=1)
    start, count = t["start"][group], t["count"][group]
    window = int(t["window"]) if window_cap is None else min(int(window_cap), int(t["window_full"]))
    md = _placement(np, t["skey"], start, count, kq[:, W], window, window < int(t["window_full"]))
    row, d2 = np.full(len(group), -1, np.int64), np.full(len(group), np.inf)
    for m in np.unique(md):          # the host rule takes one placement per call
        idx = np.flatnonzero(md == m)
        row[idx], d2[idx] = HD.nearest_centered(t["skey"], t["order"], start[idx], count[idx], kq[idx, W], float(m),
                                                window, lambda i, pos, idx=idx: metric(idx[i], pos), u[idx, 0], k=K)
    level = np.where(count > 0, np.where(d2 <= MAX_DISTANCE ** 2, 0, 1), 3).astype(np.int8)
    for i in np.flatnonzero(count == 0):
        g = int(t["near"][coarse[i]])
        if g >= 0:
            cs, cc = int(t["start"][g]), int(t["count"][g])
            row[i], level[i] = t["order"][cs + min(int(u[i, 1] * cc), cc - 1)], 2
    return np.where(level < 3, row, -1), level


def _refuse(z_lo, z_hi, codes):
    """Raise OutOfDomain for the first kind of refused query (codes: 0 in the domain, 1 species, 2 |p|, 3 z)."""
    codes = np.asarray(codes)
    for code, axis in ((1, "species (pdg)"), (2, "momentum |p| > 0"),
                       (3, f"entrance plane z in [{z_lo - Z_TOL}, {z_hi + Z_TOL}]")):
        bad = np.flatnonzero(codes == code)
        if bad.size:
            raise OutOfDomain(NAME, axis, bad)


def _codes(xp, z_lo, z_hi, x, p, pdg):
    pm = xp.linalg.norm(p, axis=1)
    zin = (x[:, 2] >= z_lo - Z_TOL) & (x[:, 2] <= z_hi + Z_TOL)
    return xp.where(species(xp, pdg) < 0, 1, xp.where(~(pm > 0) | ~xp.isfinite(pm), 2, xp.where(zin, 0, 3)))


def nearest_occupied(count, nb):
    """Per cell (species x |p| bin, nb bins per species): the occupied cell of the same species with the nearest |p|
    bin (the lower one on a tie; the cell itself when occupied), -1 when the species has no donor. The level-2 draw
    takes a uniform donor of it, so an empty cell borrows the closest momenta, not the whole species'."""
    count = np.asarray(count).reshape(-1, nb)
    bins = np.arange(nb)
    near = np.full(count.shape, -1, np.int64)
    for s in range(count.shape[0]):
        occ = np.flatnonzero(count[s] > 0)
        if occ.size:
            near[s] = s * nb + occ[np.argmin(np.abs(bins[:, None] - occ[None, :]), axis=1)]
    return near.reshape(-1)


def fine_occupancy(tab):
    """Fine-cell summary of a library: cells, occupied cells, those with at least FINE_MIN donors, and the largest
    fine and coarse cells (donors)."""
    nc = len(PDGS) * (len(np.asarray(tab["p_edges"])) - 1)
    count = np.asarray(tab["count"])
    fine = count[nc:]
    return dict(fine_cells=int(fine.size), fine_occupied=int(np.sum(fine > 0)),
                fine_served=int(np.sum(fine >= FINE_MIN)), fine_max=int(fine.max()) if fine.size else 0,
                coarse_max=int(count[:nc].max()) if nc else 0)


def _near(lib):
    nb = len(np.asarray(lib["p_edges"])) - 1
    nc = len(PDGS) * nb
    return nearest_occupied(np.asarray(lib["count"])[:nc], len(np.asarray(lib["p_edges"])) - 1)


def _host(lib):
    out = {k: (np.asarray(v, float) if np.asarray(v).dtype.kind == "f" else np.asarray(v)) for k, v in lib.items()}
    out["near"] = _near(lib)
    return out


def sample_numpy(lib, rng, x, p, t, pdg, window_cap=None):
    """Host twin of :func:`sample` (float64; draws the same distribution, not the same numbers)."""
    n = len(pdg)
    return sample_numpy_uniforms(lib, rng.uniform(size=(n, 2)), rng.exponential(phys.TAU_MU_NS, size=n), x, p, t, pdg,
                                 window_cap)


def sample_numpy_uniforms(lib, us, life, x, p, t, pdg, window_cap=None):
    """:func:`sample_numpy` with the uniforms (n, 2) and the DS-entrance lifetimes (n,) given: with the same float64
    uniforms it picks the device draw's donors (:func:`sample_uniforms`). window_cap as :func:`to_device`'s."""
    tab = _host(lib)
    x, p, t, us, life = (np.asarray(v, float) for v in (x, p, t, us, life))
    pdg = np.asarray(pdg).astype(np.int64)
    _refuse(float(tab["z_lo"]), float(tab["z_hi"]), _codes(np, float(tab["z_lo"]), float(tab["z_hi"]), x, p, pdg))
    group, coarse, kq, u, pm, fell = _cells(np, tab, x, p, pdg)
    row, level = _draw_numpy(tab, group, coarse, kq, us, window_cap)
    return dict(_transfer(np, tab, row, level, u, pm, t, pdg, life), coarse=fell)


class DeviceTS(NamedTuple):
    tab: dict                   # device arrays of the library
    z_lo: float                 # training starts' z range
    z_hi: float
    static: tuple               # (window, bisection steps, capped): compile constants
    dtype: str                  # float32 or float64


def to_device(lib, dtype=np.float64, window_cap=None):
    """Device copy: float tables in dtype, indices int64 (needs jax_enable_x64, as tsdevice sets at import).
    window_cap: candidates per draw, at most (default: the library's, set at build; at most its full window)."""
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("tslib.to_device: needs jax_enable_x64 (int64 donor indices); call it outside a float32 "
                           "precision_scope")
    if window_cap is not None and int(window_cap) < K:
        raise ValueError(f"tslib.to_device: window_cap must be >= K = {K} (got {window_cap})")
    dt = np.dtype(dtype)
    tab = {}
    for k, v in lib.items():
        a = np.asarray(v)
        if a.dtype.kind in "US" or a.ndim == 0:
            continue
        tab[k] = jnp.asarray(a, dt) if a.dtype.kind == "f" else jnp.asarray(a)
    tab["near"] = jnp.asarray(_near(lib))
    window = int(lib["window"]) if window_cap is None else min(int(window_cap), int(lib["window_full"]))
    static = (window, int(np.max(lib["count"])).bit_length() + 1, window < int(lib["window_full"]))
    return DeviceTS(tab, float(lib["z_lo"]), float(lib["z_hi"]), static, dt.name)


def draw_chunk_pairs():
    """Query x window-candidate pairs per draw step, at most: :data:`CHUNK_PAIRS` on a GPU, :data:`CPU_CHUNK_PAIRS` on
    a CPU. On one CPU core, with a 1,024-candidate window and hep-simlib's selection pick (ranked_pick_jax, hep-simlib
    #34), 256 queries per step (2^18 pairs) drew 1.5x (float32) and 1.3x (float64) faster than 4,096 (2^22). Only the
    lane layout changes; the compiled step's shape can change rounding: on 8,192 held-out queries the donors and
    levels were the same and the transferred states differed by rounding (test_chunked_draws_equal_one_step)."""
    return CPU_CHUNK_PAIRS if TD._on_cpu() else CHUNK_PAIRS


def default_chunk(dl):
    """Queries per draw step: :data:`CHUNK`, fewer when the window is wide (at most :func:`draw_chunk_pairs` pairs)."""
    return max(1, min(CHUNK, draw_chunk_pairs() // max(int(dl.static[0]), 1)))


def lifetimes(key, n, dtype):
    """DS-entrance proper lifetimes, Exp(tau_mu), one per query index from its own key (tsdevice.particle_keys)."""
    ks = TD.particle_keys(key, n)
    return jax.vmap(lambda k: jax.random.exponential(jax.random.fold_in(k, LIFE_TAG), (), dtype))(ks) * phys.TAU_MU_NS


def pick_uniforms(key, n, dtype):
    """The two donor-pick uniforms of each query index, from its own key (tsdevice.particle_keys), so a query's do not
    change with the call size."""
    ks = TD.particle_keys(key, n)
    return jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, PICK_TAG), (2,), dtype))(ks)


def sample(dl, key, x, p, t, pdg, chunk=None):
    """Device draw of the DS-entrance state of each TS-entrance state (x, p [n, 3], t, pdg; device or host arrays,
    computed in the library's device dtype). Returns dict enter, fate (tsdevice codes, :data:`NO_DONOR` without a
    donor), x, p, t (the DS-entrance state where fate is DS, else 0), pdg, remaining (the lifetime where enter, else
    0), level and donor (the picked training row, -1 at level 3). Queries outside the domain are refused before any
    draw (one host read). chunk: queries per draw step (default :func:`default_chunk`)."""
    dt = dl.tab["keys"].dtype
    n = int(np.shape(pdg)[0])
    k_u, k_life = jax.random.split(key)
    return sample_uniforms(dl, pick_uniforms(k_u, n, dt), lifetimes(k_life, n, dt), x, p, t, pdg, chunk)


def sample_uniforms(dl, us, life, x, p, t, pdg, chunk=None):
    """:func:`sample` with the uniforms (n, 2) and lifetimes (n,) given."""
    dt = dl.tab["keys"].dtype
    x, p, t, us, life = (jnp.asarray(v, dt) for v in (x, p, t, us, life))
    pdg = jnp.asarray(pdg).astype(jnp.int64)
    _refuse(dl.z_lo, dl.z_hi, _codes(jnp, dl.z_lo, dl.z_hi, x, p, pdg))
    return _sample_jit()(dl.tab, us, life, x, p, t, pdg, static=dl.static, chunk=int(chunk or default_chunk(dl)))


def _sample_impl(tab, us, life, x, p, t, pdg, static, chunk):
    """The draw of every query, in steps of ``chunk`` queries (lax.map; the last step padded with copies of the
    first query), so the (queries x window x keys) gathers stay bounded."""
    n = x.shape[0]
    if n <= chunk:
        return _sample_rows(tab, us, life, x, p, t, pdg, static)
    m = -(-n // chunk)
    pad = m * chunk - n

    def steps(a):
        a = jnp.concatenate([a, jnp.broadcast_to(a[:1], (pad,) + a.shape[1:])]) if pad else a
        return a.reshape((m, chunk) + a.shape[1:])
    out = jax.lax.map(lambda a: _sample_rows(tab, *a, static), tuple(map(steps, (us, life, x, p, t, pdg))))
    return {k: v.reshape((m * chunk,) + v.shape[2:])[:n] for k, v in out.items()}


def _draw_jax(t, window, iters, capped, group, coarse, kq, u):
    from hepsimlib import donors as HD
    start, count = t["start"][group], t["count"][group]

    def metric(ci):
        d = t["keys"][ci] - kq[:, None, :]
        return jnp.sum(d * d, axis=-1)
    md = _placement(jnp, t["skey"], start, count, kq[:, W], window, capped, iters)
    row, d2 = HD.nearest_centered_jax(t["skey"], t["order"], start, count, kq[:, W], md, window, iters, metric,
                                      u[:, 0], k=K)
    g = t["near"][coarse]
    gc = jnp.maximum(g, 0)
    cs, cc = t["start"][gc], jnp.where(g >= 0, t["count"][gc], 0)
    last = t["order"].shape[0] - 1
    crs = t["order"][jnp.clip(cs + jnp.minimum((u[:, 1] * cc).astype(jnp.int64), cc - 1), 0, last)]
    level = jnp.where(count > 0, jnp.where(d2 <= MAX_DISTANCE * MAX_DISTANCE, 0, 1),
                      jnp.where(cc > 0, 2, 3)).astype(jnp.int8)
    return jnp.where(level == 2, crs, row), level


def _sample_rows(tab, us, life, x, p, t, pdg, static):
    window, iters, capped = static
    group, coarse, kq, u, pm, fell = _cells(jnp, tab, x, p, pdg)
    row, level = _draw_jax(tab, window, iters, capped, group, coarse, kq, us)
    return dict(_transfer(jnp, tab, row, level, u, pm, t, pdg, life), coarse=fell)


_JIT = []


def _sample_jit():
    """The jitted draw (tables are arguments, not constants; compiled per shape, dtype and static constants)."""
    if not _JIT:
        _JIT.append(jax.jit(_sample_impl, static_argnames=("static", "chunk")))
    return _JIT[0]


def domain_counts(level, counter=None):
    """DomainCounter of a set of draws: the donor levels (host array from sample/sample_numpy)."""
    counter = counter or DomainCounter(NAME)
    lv = np.asarray(level)
    counter.add_lookups(int(lv.size))
    counter.add_levels(FALLBACK, lv)
    return counter


# ---- the chain -----------------------------------------------------------------------------------------------------

class LibraryTS(NamedTuple):
    """The TS stage's result from the library (tsdevice.TSState's fields that the DS stage and the fates need)."""
    x: object
    p: object
    t: object
    pdg: object
    fate: object                # tsdevice codes; NO_DONOR (9) without a donor
    remaining: object           # DS-entrance proper lifetime where entering, else 0
    level: object               # donor level 0-3
    donor: object               # training row, -1 at level 3
    coarse: object              # drew in its coarse cell (its fine cell held under FINE_MIN donors)


def _library_ts(dl, key, x, p, t, pdg, dtype):
    """The library draw, run with JAX x64 on (its donor indices are int64) and returned in the chain's dtypes."""
    with jax.enable_x64(True):
        out = sample(dl, key, x, p, t, pdg)
        fd, idt = (jnp.float64, jnp.int64) if dtype == "float64" else (jnp.float32, jnp.int32)
        return LibraryTS(out["x"].astype(fd), out["p"].astype(fd), out["t"].astype(fd), out["pdg"].astype(idt),
                         out["fate"], out["remaining"].astype(fd), out["level"], out["donor"].astype(idt),
                         out["coarse"])


def run_chain_library(chain, dl, x, p, t, pdg, seed=20261107):
    """tsdevice.run_chain with the library in place of transport_ts: TS-entrance states -> (LibraryTS, DS State), all
    on the device, in precision_scope(chain.dtype). The keys split as run_chain's (the TS key drives the draw, the DS
    key the DS stage); the DS stage runs on the lanes that enter as muons, with their drawn lifetimes, and leaves the
    others inert (fate 9, foil -1), as run_chain. ``dl`` must be in the chain's dtype (:func:`to_device`)."""
    if dl.dtype != chain.dtype:
        raise ValueError(f"tslib: a {dl.dtype} library on a {chain.dtype} chain; to_device(lib, {chain.dtype!r})")
    with TD.precision_scope(chain.dtype):
        key = jax.random.PRNGKey(seed)
        k_ts, k_ds = jax.random.split(key)
        ts = _library_ts(dl, k_ts, x, p, t, pdg, chain.dtype)
        enter = (ts.fate == TD.DS) & (jnp.abs(ts.pdg) == 13)
        ds = TD.transport_ds(chain.ds_chunk, chain.ds_prm, ts.x, ts.p, ts.t, TD._charge(ts.pdg),
                             jnp.where(enter, ts.remaining, TD._INF), enter, k_ds)
        return ts, ds


# ---- bench entry points --------------------------------------------------------------------------------------------

_BENCH = {}


def _bench_library(dtype):
    """The bench library on the device in ``dtype`` (:func:`library_path`, checked against the TSDEV_* chain's
    identity with the default TS Settings; TSLIB_WINDOW_CAP caps the candidate window), loaded once per process."""
    key = (os.environ.get(SOURCE), dtype, os.environ.get("TSLIB_WINDOW_CAP")) + tuple(
        os.environ.get(n) for n in IDENTITY_ENV)
    if key not in _BENCH:
        cap = os.environ.get("TSLIB_WINDOW_CAP")
        path, pin = library_path()
        _BENCH[key] = to_device(load(path, env_identity(), pin), dtype, window_cap=int(cap) if cap else None)
    return _BENCH[key]


def bench_prepare(n, seed=None):
    """Shared-timer prepare: tsdevice.bench_prepare's inputs and chain (TSDEV_* variables) and the library
    (:func:`library_path`) on the device in the chain's dtype, checked against the TSDEV_* chain's identity with the
    default TS Settings (loaded once per process)."""
    prepared = TD._bench_prepare(n, seed)     # the library replaces the TS stage: TSDEV_ELOSS_DTYPE is its identity's
    return (prepared[0], _bench_library(prepared[0].dtype)) + tuple(prepared[1:])


def bench_chain(prepared, seed=20261107, ts_library=None, ds=None, ds_long=0.0):
    """Shared-timer entry point: one full pass TS entrance -> stops with the library TS (:func:`run_chain_library`) on
    any device; returns the device stop arrays as tsdevice.bench_chain. ts_library: the argument of approximation
    ts_transport_library=library (:data:`LIBRARY`); without it the entry refuses to run, so a run's approximation
    record always says library (tsdevice.bench_chain draws from the library at the default level on a CPU). A seeded
    prepare (fresh inputs) carries the seed of its pass. The DS stage takes the DS approximations as
    tsdevice.bench_chain does: a DS step ds (ds_step; None: the chain's 5 mm here, where tsdevice.bench_chain takes
    the CPU library chain's 10 mm) and ds_long other than 0
    (ds_long_step) run on a chain built once for them. The TS stage approximations (ts_vacuum_step,
    ts_material_step, ts_eloss_dtype) are not keywords here, so the bench refuses a level of them: the library
    replaces the TS stage, and its training settings are part of the identity it was checked against."""
    if ts_library != LIBRARY:
        raise ValueError("tslib.bench_chain draws the TS stage from the library on any device: select it with "
                         "--approx ts_transport_library=library")
    chain, dl, (x, p, t, pdg) = prepared[:3]
    if (ds, ds_long) != (None, 0.0):
        chain = TD._bench_resident(ds=ds, ds_long=ds_long)[1]
    if len(prepared) == 4:
        seed = prepared[3]
    ts, ds = run_chain_library(chain, dl, x, p, t, pdg, seed)
    return ts.fate, ds.fate, ds.x, ds.t, ds.foil


# ---- CLI -----------------------------------------------------------------------------------------------------------

def _make_records(a, settings):
    ref = TD.load_references(a.reference)
    starts = jitter_starts(ref, a.n, np.random.default_rng([int(a.seed), 1]), a.frac)
    dtype = a.dtype or os.environ.get("TSDEV_DTYPE", "float64")
    rec = record(env_chain(settings, dtype), starts["x"], starts["p"], starts["t"], starts["pdg"], seed=a.seed)
    meta = dict(identity=env_identity(settings), settings=_settings_dict(settings), dtype=dtype, seed=int(a.seed),
                frac=float(a.frac), n=int(a.n), references=[Path(r).name for r in a.reference])
    return rec, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    s0 = TD.Settings()
    for name in ("records", "build"):
        s = sub.add_parser(name)
        s.add_argument("--reference", nargs="+", help="TS-entrance references (x, p, t, pdg) to jitter")
        s.add_argument("--n", type=int, help="training starts")
        s.add_argument("--frac", type=float, help="jitter: Gaussian sigma as a fraction of each key's spread")
        s.add_argument("--seed", type=int, default=0, help="jitter and TS transport seed")
        s.add_argument("--dtype", choices=("float64", "float32"), help="training chain (default TSDEV_DTYPE)")
        s.add_argument("--step", type=float, default=s0.step_mm)
        s.add_argument("--vacuum-step", type=float, default=s0.vacuum_step_mm)
        s.add_argument("--vacuum-turn-cap", type=float, default=s0.vacuum_turn_cap)
        s.add_argument("--out", required=True)
        if name == "build":
            s.add_argument("--records", nargs="+", help="records files (instead of --reference)")
            s.add_argument("--storage", choices=("float32", "float64"), default="float32")
            s.add_argument("--nf", type=int, default=NF, help="fine bins per fine key (default %(default)s)")
            s.add_argument("--window-cap", type=int, default=WINDOW_CAP,
                           help="candidate donors per draw, at most (default %(default)s)")
            s.add_argument("--p-weight", type=float, default=P_WEIGHT,
                           help="weight of the |p| key, finite and > 0 (default %(default)s; above 1: a tighter "
                                "|p| match, more level-1 draws)")
            s.add_argument("--p-tail", type=float, default=P_TAIL,
                           help="the |p| bins span the training |p| between this quantile and 1 - it, in [0, 0.5) "
                                "(default %(default)s)")
    a = ap.parse_args(argv)
    if a.command == "build" and not (np.isfinite(a.p_weight) and a.p_weight > 0 and 0 <= a.p_tail < 0.5):
        ap.error(f"--p-weight must be finite and > 0 (got {a.p_weight}) and --p-tail in [0, 0.5) "
                 f"(got {a.p_tail})")
    from_records = a.command == "build" and a.records
    if not from_records and (not a.reference or a.n is None or a.frac is None):
        ap.error("give --reference, --n and --frac" + (" (or --records)" if a.command == "build" else ""))
    if from_records and a.reference:
        ap.error("give --reference or --records, not both")
    settings = TD.Settings(step_mm=a.step, vacuum_step_mm=a.vacuum_step, vacuum_turn_cap=a.vacuum_turn_cap)
    if a.command == "records":
        rec, meta = _make_records(a, settings)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        save_records(a.out, rec, meta)
        print(json.dumps(dict(meta, records=len(rec["fate"]), entering=int(rec["enter"].sum())), indent=1))
        return
    if from_records:
        loaded = [load_records(r) for r in a.records]
        metas = [m for _, m in loaded]
        if len({m.get("identity") for m in metas}) != 1 or metas[0].get("identity") is None:
            raise SystemExit("tslib build: the records files have different or missing TS identities")
        if len({m.get("dtype") for m in metas}) != 1:
            raise SystemExit("tslib build: the records files come from chains of different precision")
        draws = [(m.get("seed"), tuple(m.get("references", ())), m.get("n"), m.get("frac")) for m in metas]
        if len(set(draws)) != len(draws):
            raise SystemExit("tslib build: two records files have the same seed, references, n and frac (the same "
                             "draws): every donor would count twice")
        rec = concat([r for r, _ in loaded])
    else:
        rec, meta = _make_records(a, settings)
        metas = [meta]
    m0 = metas[0]
    tab = build(rec, m0["identity"], storage=np.dtype(a.storage), train_dtype=m0["dtype"], nf=a.nf,
                window_cap=a.window_cap, p_weight=a.p_weight, p_tail=a.p_tail)
    provenance = dict(
        seeds={f"records{i}": dict(jitter=[m["seed"], 1], transport=m["seed"]) for i, m in enumerate(metas)},
        source=dict(samples=[dict(dataset=" + ".join(m["references"]), events=m["n"],
                                  selection=f"{m['n']} jittered starts (frac {m['frac']}) drawn with replacement from "
                                            "the joined references") for m in metas],
                    description="one sample per records file: TS-entrance starts drawn with replacement from the "
                                "file's references joined and smeared (tslib.jitter_starts), transported by the fast "
                                "TS (tsdevice.transport_ts); one donor per start"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save(a.out, tab, **provenance)
    print(json.dumps(dict(identity=m0["identity"], records=len(rec["fate"]), entering=int(np.sum(tab["enter"])),
                          window=int(tab["window"]), window_full=int(tab["window_full"]), nf=a.nf,
                          p_bins=len(tab["p_edges"]) - 1, p_weight=a.p_weight, p_tail=a.p_tail,
                          **fine_occupancy(tab), out=Path(a.out).name), indent=1))


if __name__ == "__main__":
    main()
