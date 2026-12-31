"""A saved premixed background pool (mixing.device_premix), built once and loaded by every job.

The pool build digitises shifts x P background events with the exact tracker and the CRV adapter: about the exact
file's rate on a GPU (5 x 10k events in about 75 s), far longer on a CPU. The pool depends only on
- the pool seed (`premix_seed`, else the configured `tracker_seed`);
- the four donor pools (event IDs and every collection's rows, hashed by content, so the paths do not matter), the
  sampling law, rates and skip bounds, the batch size and donor capacity of the build;
- the tracker conditions, the CRV adapter (configuration, conditions and capacities) and both device floats;
- the premix setup (`events_per_shift`, `build_tracker`), the tracker capacities of the build and any opt-in tracker
  electronics level or pulse kernel it ran with (`TRKFASTSIM_APPROX`, `MU2EFS_PULSE_KERNEL`);
- its time shifts, P (events_per_shift raised to be coprime with the shifts' signal counts) and the event length.

A saved pool holds the first four in its key and refuses to load on any difference. It holds its shifts, P and
event length, and refuses a job with a signal time shift it has no pool for (to 1e-6 ns), longer events, P below the
batch size or a shift whose signal count shares a factor with P. Build it once for the union of the production's
shifts (`build`, or the first job with `premix_table_shifts`), then point every job at it with `premix_table`.

The donor descriptors are stored per stream as an index in the donor pool, so a job with another signal pool loads
the same pool. A shared pool repeats each background event over the whole production.

    python3 -m mixing.device_premix_table build CONFIG.json OUT.npz [--shifts S1,S2,...]

CONFIG.json is a `mixing.device_bench` configuration whose capacity file has a premix block (its `out` is not used).

A saved signal library (premix signal "library", `premix_library`) works the same way: `obtain_library` loads it if
the path exists, else builds it (device_premix.build_library: every signal frame's primary digitised alone) and saves
it there. It depends on the library seed (the pool's), the signal pool (event IDs and every collection's rows, by
content), the signal frames' mc_pbtime and event length, the tracker conditions, the tracker float, the build's
tracker capacities and batch size, and any opt-in tracker electronics level; its key holds all of them and refuses to
load on any difference. Loading it skips the build (minutes on one CPU core); the arrays are the builder's (on another
device or JAX build, its digis are that device's).

Both files also record the build's JAX backend and the JAX / jaxlib / NumPy versions (not part of the key: a pool built
on a GPU may be used on CPU jobs). A job on another backend or version loads the file with a warning: its digis are
the build's, not bit for bit those the job would build itself. A file that cannot be read, or a library whose arrays
are missing or inconsistent, is refused.
"""
import argparse
import dataclasses
import json
import os
import socket
import uuid
import warnings
import zipfile
import zlib
from collections.abc import Mapping
from math import gcd
from pathlib import Path

import numpy as np
from hepsimlib.library.hashing import content_hash, digest

from .device_reuse_table import SHIFT_TOLERANCE, conditions_digest

VERSION = 4                     # bump when the pool's content, layout or key changes (4: tracker draws keyed by
                                # event and step; older pools hold the old random numbers and are refused)
LIBRARY_VERSION = 2             # bump when the signal library's content, layout or key changes (2: tracker draws
                                # keyed by event and step, as for VERSION 4)
SCALARS = ("shifts", "events_per_shift", "length", "margin", "pairs", "reco_pbtime")


def pools_digest(data, pools=(1, 2, 3, 4)):
    """Content hash of the donor pools: per pool its event IDs and, per collection, the row counts and columns."""
    parts = {}
    for k in pools:
        lo, hi = int(data["starts"][k]), int(data["starts"][k] + data["sizes"][k])
        if "ids" in data:
            parts[f"{k}/ids"] = np.asarray(data["ids"][lo:hi], np.uint64)
        if "maxkey" in data:
            parts[f"{k}/maxkey"] = np.asarray(data["maxkey"][lo:hi], np.int64)
        for name, collection in data["collections"].items():
            offsets, columns = collection["offsets"], collection["columns"]
            parts[f"{k}/{name}/rows"] = np.diff(offsets[lo:hi + 1]).astype(np.int64)
            r0, r1 = int(offsets[lo]), int(offsets[hi])
            parts.update({f"{k}/{name}/columns/{column}": np.asarray(columns[column][r0:r1]) for column in columns})
    return content_hash(parts)


def _flatten(obj, prefix, out):
    if isinstance(obj, dict):
        for key in sorted(obj):
            _flatten(obj[key], f"{prefix}/{key}", out)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            _flatten(value, f"{prefix}/{i}", out)
    else:
        out[prefix] = np.asarray(obj)
    return out


def _canonical(value):
    """A JSON form of a configuration value that does not depend on repr formatting: dataclasses and named tuples by
    field, mappings by sorted key, sequences and arrays as lists, numpy scalars as Python ones."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _canonical(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, tuple) and hasattr(value, "_asdict"):
        return {k: _canonical(v) for k, v in value._asdict().items()}
    if isinstance(value, Mapping):
        return {str(k): _canonical(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "values": value.tolist()}
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"no canonical form for a {type(value).__name__} in the CRV adapter's configuration")


def crv_digest(crv):
    """sha256 of the CRV adapter: its assets by content and every other field of the adapter (configuration, options,
    capacities, sizes) in a canonical form, so an option added to the adapter is in the key without a change here."""
    config = {f.name: _canonical(getattr(crv, f.name)) for f in dataclasses.fields(crv) if f.name != "assets"}
    return digest({"config": config, "assets": content_hash(_flatten(crv.assets, "crv", {}))}, length=None)


def table_key(c, crv, capacity, data, law, layout, seed):
    """What the pool depends on, apart from its shifts, P and length (the saved pool's key)."""
    from mu2efastsim import precision
    from trkfastsim import devfloat
    from .device_premix import PremixCapacities
    caps = PremixCapacities(**capacity["premix"])
    setup = {"events_per_shift": caps.events_per_shift, "build_tracker": caps.build_tracker,
             "tracker": capacity["tracker"], "batch_events": int(layout.batch_events),
             "max_donors": int(layout.max_donors),
             "law": {k: (None if v is None else float(v)) for k, v in dict(law).items()},
             "rates": np.asarray(data["rates"], np.float64).tolist(), "skip": np.asarray(data["skip"]).tolist()}
    _electronics(setup)
    return {"version": VERSION, "premix_seed": int(seed), "tracker_float": devfloat.NAME, "crv_float": precision.NAME,
            "pools": pools_digest(data), "conditions": conditions_digest(c), "crv": crv_digest(crv),
            "setup": digest(setup, length=None)}


def _electronics(setup):
    """The opt-in tracker electronics levels / pulse kernel the build digitises with (as the reuse table's key): absent
    for the exact electronics, so the key of an exact build does not change."""
    from trkfastsim.digi import digi_jax
    electronics = digi_jax.electronics_key()
    if electronics:
        setup["electronics"] = [list(item) for item in electronics]


def library_key(c, capacity, data, layout, timing, seed):
    """What the signal library (device_premix.build_library) depends on: its saved key."""
    from trkfastsim import devfloat
    frames = int(np.asarray(data["sizes"])[0])
    times = {name: np.asarray(timing[name], np.float64)[:frames] for name in ("mc_pbtime", "event_length")}
    setup = {"tracker": capacity["tracker"], "batch_events": int(layout.batch_events), "timing": content_hash(times)}
    _electronics(setup)
    return {"version": LIBRARY_VERSION, "kind": "premix signal library", "premix_seed": int(seed),
            "tracker_float": devfloat.NAME, "signal": pools_digest(data, pools=(0,)), "conditions": conditions_digest(c),
            "setup": digest(setup, length=None)}


def build_info():
    """The build's JAX backend and JAX / jaxlib / NumPy versions (saved with a pool or library, outside the key)."""
    info = {"numpy": np.__version__}
    try:
        import jax
        import jaxlib
        info.update(backend=jax.default_backend(), jax=jax.__version__, jaxlib=jaxlib.__version__)
    except ImportError:
        pass
    return info


def _read(path, key, what):
    """The arrays of a saved file whose key equals `key` (refused otherwise, and when the file cannot be read). A file
    built on another JAX backend or version loads with a warning (its digis are the build's)."""
    unreadable = (zipfile.BadZipFile, EOFError, OSError, ValueError, zlib.error)
    try:
        f = np.load(path, allow_pickle=False)
    except unreadable as error:          # not an npz (np.load refuses pickled data with a ValueError), truncated, ...
        raise ValueError(f"{what} {path} cannot be read ({error})") from error
    if not isinstance(f, np.lib.npyio.NpzFile):
        raise ValueError(f"{what} {path} cannot be read (not an npz archive)")
    with f:
        if "key" not in f.files:
            raise ValueError(f"{what} {path} holds no key (not a saved {what})")
        try:
            saved = json.loads(str(f["key"]))
        except unreadable as error:
            raise ValueError(f"{what} {path} cannot be read ({error})") from error
        bad = sorted(name for name in set(saved) | set(key) if saved.get(name) != key.get(name))
        if bad:
            raise ValueError(f"{what} {path} was made for another {', '.join(bad)} ({what} "
                             f"{[saved.get(n) for n in bad]}, job {[key.get(n) for n in bad]})")
        try:
            built = json.loads(str(f["build"])) if "build" in f.files else {}
            arrays = {name: f[name] for name in f.files if name not in ("key", "build")}
        except unreadable as error:      # a damaged member
            raise ValueError(f"{what} {path} cannot be read ({error})") from error
    here = build_info()
    differ = sorted(name for name in ("backend", "jax", "jaxlib") if name in built and built[name] != here.get(name))
    if differ:
        warnings.warn(f"{what} {path} was built with {', '.join(f'{n} {built[n]}' for n in differ)}; this job runs "
                      f"{', '.join(f'{n} {here.get(n)}' for n in differ)}: its digis are the build's, not bit for bit "
                      "those this job would build", stacklevel=3)
    return arrays


LIBRARY_ARRAYS = ("trk_offsets", "jitter") + tuple("trk_" + name for name in
                                                   ("sid", "tdc", "tot", "adc", "pmp", "t_analog", "dtime"))


def _check_library(library, path, frames):
    """Refuse a library whose arrays are missing or do not fit together (one CSR entry per signal frame)."""
    missing = [name for name in LIBRARY_ARRAYS if name not in library]
    if missing:
        raise ValueError(f"premix signal library {path} lacks {missing}")
    offsets = np.asarray(library["trk_offsets"])
    if len(offsets) != frames + 1:
        raise ValueError(f"premix signal library {path} does not hold one entry per signal frame")
    rows = len(library["trk_sid"])
    if offsets[0] != 0 or np.any(np.diff(offsets) < 0) or offsets[-1] != rows:
        raise ValueError(f"premix signal library {path}: offsets do not cover its {rows} digis")
    short = [name for name in LIBRARY_ARRAYS[2:] if len(library[name]) != rows]
    if short or len(library["jitter"]) != frames:
        raise ValueError(f"premix signal library {path}: arrays of another length {short or ['jitter']}")


def obtain_library(path, c, capacity, data, law, layout, timing, seed, *, log=None):
    """The signal library for a job: loaded from `path` if it exists, else built and, with a path, saved there."""
    from . import device_premix
    key = library_key(c, capacity, data, layout, timing, seed)
    if path is not None and Path(path).exists():
        library = _read(path, key, "premix signal library")
        _check_library(library, path, int(np.asarray(data["sizes"])[0]))
        if log is not None:
            log(f"signal library loaded from {path}: {len(library['trk_offsets']) - 1} frames, "
                f"{len(library['trk_sid'])} tracker digis")
        return library
    library = device_premix.build_library(c, capacity, data, law, layout, timing, seed, log=log)
    if path is not None:
        save(path, library, key)
        if log is not None:
            log(f"signal library saved to {path}")
    return library


def save(path, pool, key, starts=None):
    """Write the pool (device_premix.build output) with its key. Written to a temporary file, then renamed."""
    arrays = {name: np.asarray(value) for name, value in pool.items()}
    arrays["key"] = np.array(json.dumps(key, sort_keys=True))
    arrays["build"] = np.array(json.dumps(build_info(), sort_keys=True))
    path = Path(path)
    # unique per writer (jobs on several nodes may share a pid): a rename never moves another writer's partial file
    tmp = path.with_name(path.name + f".tmp.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def check(pool, path, *, shifts=None, counts=None, length=None, batch_events=None):
    """Refuse a pool for a job: a signal shift with no pool, longer events, P below the batch size, or a shift whose
    signal count shares a factor with P (a (signal, pool) pair would repeat before P passes)."""
    have = np.asarray(pool["shifts"], np.float64)
    P = int(pool["events_per_shift"])
    if shifts is not None:
        shifts = np.asarray(shifts, np.float64)
        counts = np.ones(len(shifts), np.int64) if counts is None else np.asarray(counts, np.int64)
        near = np.min(np.abs(shifts[:, None] - have[None, :]), axis=1)
        missing = (near > SHIFT_TOLERANCE) & (counts > 0)
        if np.any(missing):
            raise ValueError(f"premix pool {path} has no pool at shifts {shifts[missing].tolist()} "
                             f"(pools at {have.tolist()})")
        shared = [float(s) for s, n in zip(shifts, counts) if n > 0 and gcd(int(n), P) > 1]
        if shared:
            raise ValueError(f"premix pool {path}: P = {P} shares a factor with the signal count of shifts {shared}; "
                             "rebuild with these counts")
    if length is not None and float(length) > float(pool["length"]) + 1e-9:
        raise ValueError(f"premix pool {path} was made for events up to {float(pool['length'])} ns, the job's reach "
                         f"{float(length)} ns")
    if batch_events is not None and P < batch_events:
        raise ValueError(f"premix pool {path} has {P} events per shift, below the batch size {batch_events}")


def load(path, key, *, shifts=None, counts=None, length=None, batch_events=None):
    """Read a saved pool for a job; refuse it if its key differs from the job's (table_key) or check() fails."""
    pool = _read(path, key, "premix pool")
    for name in SCALARS:
        if name != "shifts":
            pool[name] = pool[name][()]
    check(pool, path, shifts=shifts, counts=counts, length=length, batch_events=batch_events)
    return pool


def obtain(path, c, crv, capacity, data, law, layout, seed, *, shifts, counts, length, log=None):
    """The pool for a job: loaded from `path` if it exists, else built (for `shifts`, with P coprime with `counts`)
    and, with a path, saved there. Without a path: built, not saved."""
    from . import device_premix
    if path is not None and Path(path).exists():
        pool = load(path, table_key(c, crv, capacity, data, law, layout, seed), shifts=shifts, counts=counts,
                    length=length, batch_events=layout.batch_events)
        if log is not None:
            log(f"premix pool loaded from {path}: {len(pool['shifts'])} shifts x {int(pool['events_per_shift'])} "
                f"events")
        return pool
    pool = device_premix.build(c, crv, capacity, data, law, layout, seed, shifts=shifts, counts=counts,
                               length=length, log=log)
    if path is not None:
        save(path, pool, table_key(c, crv, capacity, data, law, layout, seed))
        if log is not None:
            log(f"premix pool saved to {path}")
    return pool


def build(config, out, shifts=()):
    """Build and save the pool of a device_bench configuration, for its signal events' shifts plus `shifts`."""
    from .device_backend import Source
    from .device_bench import configuration
    from .device_source import Layout
    from . import device_physics
    args = configuration(config)
    capacity = json.loads(Path(args.device_capacities).read_text())
    if "premix" not in capacity.get("response", {}):
        raise ValueError(f"{args.device_capacities} has no premix block")
    if Path(out).exists():
        raise FileExistsError(out)
    args.premix_table = Path(out)
    args.premix_table_shifts = list(shifts)
    source = Source(args.frames_manifest, seed=args.sampling_seed, max_selected_rows=args.max_selected_rows)
    layout = Layout(args.batch_events, capacity["max_donors"], capacity["rows"], args.max_selected_rows)
    return device_physics.model(args, source, layout)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m mixing.device_premix_table", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build and save the premixed pool of a device_bench configuration")
    b.add_argument("config")
    b.add_argument("out")
    b.add_argument("--shifts", default="", help="comma-separated event time shifts (ns) to add")
    a = p.parse_args(argv)
    build(a.config, a.out, [float(s) for s in a.shifts.split(",") if s.strip()])


if __name__ == "__main__":
    main()
