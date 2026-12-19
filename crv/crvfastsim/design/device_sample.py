"""Design muon sample generated on the device: CRY showers (mu2efastsim.cry_device, a CosmicCRY preset) carried through
the overburden by the device stage-C transport (entry_jax), then the CE-like proxy (sample.crv_entry_states).

The CRY source runs in chunks of accepted events; each chunk's selected primaries cross to the host once (the existing
CRY boundary), the preselected muons of all chunks go back to the device together for the world transport
(EntryTransport.run_many: each chunk keeps its own seed and batch keys, so the draws are those of one transport per
chunk; values to rounding), and only the proxy muons are kept. The overburden world and its device kernels are built once per process
(per GDML, counters and batch size) and reused by later builds.
entry_compare compares two such samples (or a device sample with the host one) per generated CRY event and per live
second; merge joins independent shards (distinct seeds and runs) into one sample.
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import fom as F
from . import sample as S


_COUNTS = ("n_generated_muons", "n_generated_events", "n_preselected", "n_ranged_out", "n_selected_generated_lines")


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _world(gdml, counters):
    """The overburden inputs of a build: GDML and counters file names and sha256 (counters resolved as EntryWorld does)."""
    import os
    c = S.G.find_counters(counters)
    return {"gdml": os.path.basename(str(gdml)), "gdml_sha256": _sha256(gdml),
            "counters": os.path.basename(str(c)), "counters_sha256": _sha256(c)}


_ENTRY = {}     # (EntryWorld factory, world inputs, transport batch) -> EntryWorld: GDML load and kernels once per process


def _entry_world(gdml, counters, world, backend, transport_batch):
    key = (S.EntryWorld, world["gdml_sha256"], world["counters_sha256"], transport_batch if backend == "jax" else None)
    if key not in _ENTRY:
        _ENTRY[key] = ew = S.EntryWorld(gdml, counters)
        if backend == "jax":
            ew.device(transport_batch)
    ew = _ENTRY[key]
    if backend == "jax" and ew.device().batch_size != transport_batch:
        raise RuntimeError("cached entry world holds another transport batch size")
    return ew


def _code():
    """Versions of the packages that make the sample: distribution version and, for a git checkout, its HEAD commit."""
    import importlib
    import importlib.metadata as md
    import subprocess
    from pathlib import Path
    out = {}
    for mod, dist in (("cryjax", "cryjax"), ("mu2efastsim", "mu2efastsim"), ("crvfastsim", None),
                      ("hep_simkernels", "hep-simkernels")):
        rec = {}
        try:
            rec["version"] = md.version(dist) if dist else None
        except md.PackageNotFoundError:
            rec["version"] = None
        try:
            where = Path(importlib.import_module(mod).__file__).resolve().parent
            r = subprocess.run(["git", "-C", str(where), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
            rec["commit"] = r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            rec["commit"] = None
        out[mod] = rec
    return out


def build(preset, gdml, counters, events, seed, *, chunk=200_000, proxy=F.PROXY, require_gpu=True,
          selected_capacity=8192, transport_batch=4096, backend="jax", run=1400, source="cry"):
    """dict of the sample arrays (as sample.crv_entry_states, concatenated over chunks) plus generation provenance.

    source: "cry" (CRY showers, mu2efastsim.cry_device) or "cosmicmu" (single muons, mu2efastsim.cosmic_mu, the
    preset's target box and cuts).

    run: the run number of every event (event_key column 0); shards meant to be merged take distinct runs."""
    from mu2efastsim.cosmic_cry import PRESETS
    from mu2efastsim.cry_device import DeviceCosmicSource
    from mu2efastsim import precision as dprec
    if events < 1 or chunk < 1:
        raise ValueError("events and chunk must be positive")
    if backend not in ("jax", "numpy"):
        raise ValueError(f"unknown entry-state backend: {backend}")
    if source not in ("cry", "cosmicmu"):
        raise ValueError(f"unknown muon source: {source}")
    config = PRESETS[preset](gdml)
    world = _world(gdml, counters)
    t0 = time.perf_counter()
    ew = _entry_world(gdml, counters, world, backend, transport_batch)
    setup_s = time.perf_counter() - t0
    parts, pending, live, gen_s, tr_s, receipt = [], [], 0.0, 0.0, 0.0, {}
    if source == "cosmicmu":
        from mu2efastsim.cosmic_mu import CosmicMuSource
        opened = CosmicMuSource(config, seed=seed, require_gpu=require_gpu)
    else:
        opened = DeviceCosmicSource(config, seed=seed, require_gpu=require_gpu, selected_capacity=selected_capacity)
    with opened as src:
        for i, start in enumerate(range(0, events, chunk)):
            n = min(chunk, events - start)
            a = time.perf_counter()
            gen, subruns, receipt = src.generate(n, run=run, subrun=i + 1)
            b = time.perf_counter()
            rng = np.random.default_rng(np.random.SeedSequence([seed, i, 0x454E54]))
            if backend == "jax":     # crv_entry_states' preselection and seed draw; the transport of all chunks below
                pre = S.preselect(gen, proxy)
                pending.append((pre, int(rng.integers(0, 2 ** 32, dtype=np.uint64))))
            else:
                parts.append(S.crv_entry_states(gen, gdml, counters, rng, proxy, backend=backend, prepared=ew))
            tr_s += time.perf_counter() - b
            gen_s += b - a
            live += float(subruns.livetime.sum())
    if pending:
        b = time.perf_counter()
        dev = ew.device()
        res = dev.run_many([(q["o"], q["d"], q["p"], sd) for q, sd in pending])
        parts = [S.finish(q, *r, ew.y_plane, proxy, concrete_substituted=dev.substituted)
                 for (q, _), r in zip(pending, res)]
        tr_s += time.perf_counter() - b
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("origin", "direction", "p", "p_generated", "event_key")}
    for k in _COUNTS:
        out[k] = int(sum(p[k] for p in parts))
    out["y_plane"] = parts[0]["y_plane"]
    out["live_seconds"] = live
    keep = ("generator", "sampling", "device", "particle_capacity", "selected_capacity", "device_batches",
            "device_setup_s", "device_kernel_wall_s", "device_copy_wall_s", "rng", "cosmic_config", "flux",
            "generation_surface", "generated_muons")
    out["provenance"] = dict(preset=preset, source=source, seed=seed, run=run, events=events, chunk=chunk,
                             transport=backend,
                             transport_batch=transport_batch,
                             transport_group=ew.device().group if backend == "jax" else None, world=world, code=_code(),
                             concrete_substituted=ew.device().substituted if backend == "jax" else None, precision=dprec.provenance(),
                             setup_s=setup_s, generation_s=gen_s, transport_s=tr_s,
                             cry={k: receipt[k] for k in keep if k in receipt})   # the source's receipt (CRY or cosmicmu)
    return out


def save(path, m, proxy, states="crv_entry"):
    extra = {k: v for k, v in m.items() if k.startswith("n_") or k in ("y_plane", "live_seconds")}
    np.savez(path, origin=m["origin"], direction=m["direction"], p=m["p"], p_generated=m["p_generated"],
             event_key=m["event_key"], proxy=json.dumps(proxy), states=states,
             provenance=json.dumps(m.get("provenance", {}), default=str), **extra)


BINS = {"p": np.geomspace(100.0, 1e6, 41), "p_generated": np.geomspace(100.0, 1e6, 41),
        "coszenith": np.linspace(0.0, 1.0, 41), "azimuth": np.linspace(-np.pi, np.pi, 37),
        "x": np.linspace(-6000.0, -1800.0, 43), "z": np.linspace(2000.0, 15200.0, 45)}


def _columns(z):
    o, d = z["origin"], z["direction"]
    return {"p": z["p"], "p_generated": z["p_generated"] if "p_generated" in z else None, "coszenith": -d[:, 1],
            "azimuth": np.arctan2(d[:, 2], d[:, 0]), "x": o[:, 0], "z": o[:, 2]}


def entry_compare(paths, n_events=None):
    """Per-generated-event rate and spectra of CE-proxy entry samples against the first (the reference).

    n_events: generated CRY events of each sample where the npz does not record n_generated_events. Spectra: counts per
    generated event in BINS (under/overflow included), Pearson chi2 of the difference with Poisson errors on both
    arms (bins with >= 10 entries in both), and the two-sample KS p-value of the unbinned shapes."""
    from scipy.stats import chi2 as chi2_dist, ks_2samp
    samples = []
    for i, path in enumerate(paths):
        z = dict(np.load(path, allow_pickle=False))
        ne = int(z["n_generated_events"]) if "n_generated_events" in z else (n_events[i] if n_events else None)
        if ne is None:
            raise ValueError(f"{path}: no n_generated_events; pass the generated event count")
        samples.append((path, z, ne))
    ref_path, ref, ref_n = samples[0]
    rc = _columns(ref)
    out = {"reference": ref_path, "samples": []}
    for path, z, ne in samples:
        c = _columns(z)
        n = len(z["p"])
        rate, rate_ref = n / ne, len(ref["p"]) / ref_n
        ratio = rate / rate_ref
        err = np.sqrt(1 / max(n, 1) + 1 / max(len(ref["p"]), 1))
        rec = {"path": path, "selected": n, "generated_events": ne, "rate_per_event": rate,
               "rate_ratio": ratio, "rate_ratio_err": ratio * err, "spectra": {}}
        if "live_seconds" in z and "live_seconds" in ref:     # device CRY samples: per live second as well
            live, live_ref = float(z["live_seconds"]), float(ref["live_seconds"])
            lr = (n / live) / (len(ref["p"]) / live_ref)
            rec.update(live_seconds=live, rate_per_live_second=n / live, live_rate_ratio=lr,
                       live_rate_ratio_err=lr * err)
        for k, edges in BINS.items():
            if c[k] is None or rc[k] is None:
                continue
            e = np.r_[-np.inf, edges, np.inf]
            h, hr = np.histogram(c[k], e)[0], np.histogram(rc[k], e)[0]
            a, b = h / ne, hr / ref_n
            var = h / ne ** 2 + hr / ref_n ** 2
            use = (h >= 10) & (hr >= 10)
            chi2 = float(np.sum((a - b)[use] ** 2 / var[use]))
            ndf = int(use.sum())
            rec["spectra"][k] = {"edges": edges.tolist(), "per_event": a.tolist(), "reference_per_event": b.tolist(),
                                 "chi2": chi2, "ndf": ndf, "chi2_p": float(chi2_dist.sf(chi2, ndf)) if ndf else None,
                                 "ks_p": float(ks_2samp(c[k], rc[k]).pvalue) if n and len(rc[k]) else None,
                                 "mean": float(np.mean(c[k])) if n else None,
                                 "reference_mean": float(np.mean(rc[k])) if len(rc[k]) else None}
        out["samples"].append(rec)
    return out


def subset(path, chunks, out):
    """The first `chunks` CRY chunks of a device sample (subruns 1..chunks) as its own sample: the same events as a
    shorter run with the same seed and chunk size."""
    z = dict(np.load(path, allow_pickle=False))
    prov = json.loads(str(z["provenance"]))
    if "merged_from" in prov:
        raise ValueError(f"{path} is a merged sample: take the subset of one of its shards")
    chunk, events = int(prov["chunk"]), int(prov["events"])
    if chunks < 1 or chunks * chunk > events:
        raise ValueError(f"{path} holds {events} events in chunks of {chunk}: cannot take {chunks} chunks")
    keep = z["event_key"][:, 1] <= chunks
    m = {k: z[k][keep] for k in ("origin", "direction", "p", "p_generated", "event_key")}
    m["n_generated_events"] = chunks * chunk
    m["y_plane"] = float(z["y_plane"])
    m["provenance"] = dict(prov, subset_of=str(path), chunks=chunks, events=chunks * chunk)
    save(out, m, json.loads(str(z["proxy"])))
    return m


_SAME = ("preset", "source", "chunk", "transport", "transport_batch", "concrete_substituted", "world", "code")
_SAME_CRY = ("generator", "cosmic_config", "sampling", "flux", "generation_surface")
_DEFAULTS = {"source": "cry"}           # shards built before the source was recorded are CRY


def _signature(z, prov):
    """What shards of one sample must share. Keys a shard's provenance lacks (world, code: shards built before they
    were recorded) compare as None, so they match only shards that lack them too."""
    return dict({k: prov.get(k, _DEFAULTS.get(k)) for k in _SAME}, **{k: prov.get("cry", {}).get(k) for k in _SAME_CRY},
                proxy=str(z["proxy"]), states=str(z["states"]), y_plane=float(z["y_plane"]),
                device_float=prov.get("precision", {}).get("device_float"),
                counts=sorted(k for k in z if k.startswith("n_")))


def merge(paths, out):
    """Independent device-CRY shards as one sample: arrays concatenated in the given order, n_* and live_seconds summed,
    provenance of every shard kept (path, sha256, seed, run, events, muons, live seconds and its own provenance).

    The shards must agree on preset, chunk, transport and transport batch, concrete substitution, overburden (GDML and
    counters sha256), code versions, CRY config and sampling tables, proxy, states, y_plane, device float and the set
    of n_* counts, and differ in seed and in run (event_key column 0, one run per shard), so the merged event keys of
    different shards never collide. Merged samples are not merged again (merge their shards instead)."""
    if len(paths) < 2:
        raise ValueError("merge needs at least two shards")
    shards, arrays, sums = [], {k: [] for k in ("origin", "direction", "p", "p_generated", "event_key")}, {}
    first = None
    for path in paths:
        sha = _sha256(path)
        z = dict(np.load(path, allow_pickle=False))
        prov = json.loads(str(z["provenance"]))
        if "merged_from" in prov:
            raise ValueError(f"{path} is already a merged sample: merge its shards instead")
        if "seed" not in prov or "live_seconds" not in z:
            raise ValueError(f"{path}: not a device-CRY sample (no seed or live_seconds)")
        runs = np.unique(z["event_key"][:, 0]).tolist()
        run = int(prov["run"]) if "run" in prov else (runs[0] if len(runs) == 1 else None)
        if run is None or runs not in ([], [run]):
            raise ValueError(f"{path}: a shard holds one run, found {runs} (provenance run {prov.get('run')})")
        sig = _signature(z, prov)
        if first is None:
            first = sig
        elif sig != first:
            bad = sorted(k for k in sig if sig[k] != first[k])
            raise ValueError(f"{path}: differs from {paths[0]} in {bad}")
        shards.append(dict(path=str(path), sha256=sha, seed=prov["seed"], run=run, events=prov.get("events"),
                           muons=int(len(z["p"])), n_generated_events=int(z["n_generated_events"]),
                           live_seconds=float(z["live_seconds"]), provenance=prov))
        for k in arrays:
            arrays[k].append(z[k])
        for k, v in z.items():
            if k.startswith("n_") or k == "live_seconds":
                sums[k] = sums.get(k, 0) + v.item()
    for key in ("seed", "run"):
        vals = [s[key] for s in shards]
        if len(set(vals)) != len(vals):
            raise ValueError(f"shards repeat a {key}: {vals}")
    m = {k: np.concatenate(v) for k, v in arrays.items()}
    m.update({k: (float(v) if k == "live_seconds" else int(v)) for k, v in sums.items()})
    m["y_plane"] = first["y_plane"]
    m["provenance"] = dict({k: first[k] for k in _SAME}, device_float=first["device_float"],
                           cry={k: first[k] for k in _SAME_CRY},
                           events=sum(s["n_generated_events"] for s in shards), merged_from=shards)
    save(out, m, json.loads(first["proxy"]))
    return m


def summary_lines(cmp):
    """Compact text of an entry_compare result: per sample the rate ratio and each spectrum's chi2/ndf and KS p."""
    lines = []
    for s in cmp["samples"]:
        live = (f", per live second {s['live_rate_ratio']:.4f} +- {s['live_rate_ratio_err']:.4f}"
                if "live_rate_ratio" in s else "")
        lines.append(f"{s['path']}: {s['selected']} of {s['generated_events']} events, rate ratio "
                     f"{s['rate_ratio']:.4f} +- {s['rate_ratio_err']:.4f}{live}")
        for k, v in s["spectra"].items():
            lines.append(f"  {k:12s} chi2/ndf {v['chi2']:.1f}/{v['ndf']} (p {v['chi2_p']})  KS p {v['ks_p']}  "
                         f"mean {v['mean']} vs {v['reference_mean']}")
    return lines
