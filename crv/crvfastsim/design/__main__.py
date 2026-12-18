"""python -m crvfastsim.design {muons, entrycmp, subset, merge, geometry, gaps, evaluate, closure, stockcmp,
compare}: CRV module design points (docs/design.md)."""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import sys

import numpy as np

from .approximations import WORKFLOW

DTYPES = {"float32": np.float32, "float64": np.float64}


_COMPILE = {}          # compile-cache provenance of this run: settings at the start (cold or warm), totals at the end
COMPILING = ("muons", "evaluate")   # the subcommands that compile device kernels (muons only in its device modes)


def _compile_cache_start(a):
    """--compile-cache DIR: JAX's persistent compilation cache (crvfastsim.compile_cache), turned on before the first
    compile; with --compile-cache-by-device in one subdirectory per device model and JAX version. Records where a cache
    came from (also JAX_COMPILATION_CACHE_DIR from the job environment) and whether it started cold or warm: in the
    output with --compile-cache, on stderr only for a cache from the environment (outputs are then unchanged).
    Without JAX installed a cache from the environment is ignored (main() rejects --compile-cache)."""
    if not a.compile_cache and not os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        return
    if importlib.util.find_spec("jax") is None:
        return
    from .. import compile_cache
    if a.compile_cache:
        compile_cache.enable(a.compile_cache, by_device=a.compile_cache_by_device)
    _COMPILE["start"] = compile_cache.snapshot()
    _COMPILE["in_output"] = bool(a.compile_cache)
    _COMPILE["base"] = compile_cache.totals()   # listen from here on; the record gives this run's counts
    print(f"# compile cache: {json.dumps(_COMPILE['start'], default=str)}", file=sys.stderr, flush=True)


def _compile_record():
    """The run's compile-cache record for its output, or None without a cache."""
    if "start" not in _COMPILE:
        return None
    from .. import compile_cache
    now = compile_cache.totals()
    return dict(start=_COMPILE["start"], totals={k: v - _COMPILE["base"][k] for k, v in now.items()})


def _add_compile_record(out):
    """Add the compile-cache record to an output (a dict) when --compile-cache was given."""
    if _COMPILE.get("in_output"):
        out["compile_cache"] = _compile_record()
    return out


def _design(text):
    from .module import Design
    if text is None:
        return Design()
    if text.lstrip().startswith("{"):
        return Design.from_dict(json.loads(text))
    with open(text) as f:
        return Design.from_dict(json.load(f))


def cmd_muons(a):
    from mu2efastsim import tables
    from . import fom
    proxy = dict(fom.PROXY, r=a.proxy_r, z0=a.proxy_z[0], z1=a.proxy_z[1])
    cols = ["pdg", "x", "y", "z", "px", "py", "pz"]
    if a.run is not None and not a.device_cry:
        raise SystemExit("--run sets the run of a --device-cry sample")
    if a.source != "cry" and not a.device_cry:
        raise SystemExit("--source cosmicmu generates on the device: give --device-cry <preset> (its target box and cuts)")
    if a.device_cry:                                 # CRY and the overburden on the device, no gen tables
        from . import device_sample
        if a.gen or not a.world or not a.events:
            raise SystemExit("--device-cry takes no gen tables and needs --world and --events")
        m = device_sample.build(a.device_cry, a.world, a.counters, a.events, a.seed, chunk=a.chunk, proxy=proxy,
                                require_gpu=not a.allow_cpu, selected_capacity=a.selected_capacity,
                                transport_batch=a.transport_batch, backend=a.transport,
                                run=1400 if a.run is None else a.run, source=a.source)
        device_sample.save(a.out, m, proxy)
        extra = {k: v for k, v in m.items() if k.startswith("n_") or k in ("y_plane", "live_seconds", "provenance")}
    elif a.world:                                    # CRV-entry states: world material + scattering to the MSC plane
        from . import device_sample, sample
        if not a.gen:
            raise SystemExit("muons needs gen tables (or --device-cry)")
        gen = tables.read_many(a.gen, "gen", tables.KEY + cols)
        m = sample.crv_entry_states(gen, a.world, a.counters, np.random.default_rng(a.seed), proxy,
                                    backend=a.transport)
        m["provenance"] = dict(gen=a.gen, seed=a.seed, transport=a.transport)
        if a.transport == "jax":
            m["provenance"]["concrete_substituted"] = m.pop("concrete_substituted")
        device_sample.save(a.out, m, proxy)
        extra = {k: v for k, v in m.items() if k.startswith("n_") or k in ("y_plane", "provenance")}
    else:
        if not a.gen:
            raise SystemExit("muons needs gen tables")
        gen = tables.read_many(a.gen, "gen", cols)
        m = fom.muons_from_gen(gen, proxy)
        extra = {}
        np.savez(a.out, origin=m["origin"], direction=m["direction"], p=m["p"],
                 n_generated_muons=m["n_generated_muons"], proxy=json.dumps(proxy), states="generated")
    _add_compile_record(extra)
    print(json.dumps(dict(selected=len(m["p"]), generated_muons=m["n_generated_muons"], out=a.out, **extra),
                     default=str))


def cmd_entrycmp(a):
    from . import device_sample
    out = device_sample.entry_compare(a.samples, a.events or None)
    if a.out:
        with open(a.out, "w") as f:
            f.write(json.dumps(out, indent=1, default=float) + "\n")
    print("\n".join(device_sample.summary_lines(out)))


def cmd_subset(a):
    from . import device_sample
    m = device_sample.subset(a.sample, a.chunks, a.out)
    print(json.dumps(dict(selected=len(m["p"]), generated_events=m["n_generated_events"], out=a.out)))


def cmd_merge(a):
    from . import device_sample
    m = device_sample.merge(a.shards, a.out)
    print(json.dumps(dict(selected=len(m["p"]), generated_events=m["n_generated_events"],
                          live_seconds=m["live_seconds"], shards=len(a.shards), out=a.out)))


def cmd_geometry(a):
    from . import module as M
    dg = M.build(_design(a.design), a.counters)
    rep = dict(design=dg.design.as_dict(), n_bars=int(dg.nbars), n_absorbers=int(len(dg.abs_sector)),
               module_pitch=dict(zip(dg.sector_names, dg.module_pitch.tolist())),
               modules=dict(zip(dg.sector_names, [int(dg.module[dg.sector == s].max()) + 1
                                                  for s in range(len(dg.sector_names))])))
    _write(a.out, rep)


def cmd_evaluate(a):
    from . import deadtime as DT
    from . import fom
    from . import optics as O
    cfg = fom.FomConfig(optics=O.OpticsConfig(pe_scale=a.pe_scale, alpha_g=a.alpha_g),
                        deadtime=DT.DeadtimeConfig(kappa=a.kappa, f_acc=a.f_acc, beta=a.beta),
                        aging_o1=a.aging_o1, aging_c1=a.aging_c1, aging_ref=a.aging_ref)
    z = np.load(a.muons)
    n = len(z["p"]) if a.max_muons <= 0 else min(a.max_muons, len(z["p"]))
    muons = dict(origin=z["origin"][:n], direction=z["direction"][:n], p=z["p"][:n])
    cal = DT.load_calibration(a.calibration) if a.calibration else None
    ctx = fom.Context(counters=a.counters, lookup_dir=a.lookup_dir)
    out = fom.evaluate(_design(a.design), muons, ctx, cfg, cal, DTYPES[a.dtype])
    out["config"] = dict(fom=dataclasses.asdict(cfg), muons=a.muons, counters=a.counters)
    out["approximations"] = WORKFLOW.select("default").record()
    _write(a.out, _add_compile_record(out))


def cmd_closure(a):
    from . import closure
    from . import fom
    from . import optics as O
    z = np.load(a.muons)
    n = len(z["p"]) if a.max_muons <= 0 else min(a.max_muons, len(z["p"]))
    muons = dict(origin=z["origin"][:n], direction=z["direction"][:n], p=z["p"][:n])
    cfg = fom.FomConfig(optics=O.OpticsConfig(pe_scale=a.pe_scale))
    ctx = fom.Context(counters=a.counters, lookup_dir=a.lookup_dir)
    out = closure.run(_design(a.design), muons, ctx, cfg, a.photon_map, a.mode, a.seed, DTYPES[a.dtype])
    _write(a.out, out)


def cmd_stockcmp(a):
    from . import fom
    from . import optics as O
    from . import stockcmp
    cfg = fom.FomConfig(optics=O.OpticsConfig(pe_scale=a.pe_scale))
    ctx = fom.Context(counters=a.counters, lookup_dir=a.lookup_dir)
    design = _design(a.design)
    stock = stockcmp.read_stock(a.stock)
    out = stockcmp.compare(stock, design, ctx, cfg, DTYPES[a.dtype], a.sectors)
    if a.geometry_check:
        out["geometry_check"] = stockcmp.geometry_check(a.stock, design, ctx)
    if a.gen:
        out["inefficiency"] = stockcmp.inefficiency(stock, a.gen, design, ctx, cfg, DTYPES[a.dtype])
    out["config"] = dict(stock=a.stock, counters=a.counters)
    out["approximations"] = WORKFLOW.select("default").record()
    _write(a.out, out)


COMPARE_KEYS = ("inefficiency", "inefficiency_err", "deadtime_rate_ratio", "ly_margin", "cost", "n_bars",
                "n_crossings")


def compare_points(evals, labels=None):
    """Rows of the headline metrics of eval.json results (the first is the reference): the inefficiency difference
    to the reference in its combined standard errors, each sector's minimum light yield over the reference's, and the
    table mode, profile, k and substitutions. Same muons in every point, so the errors are an upper bound."""
    labels = labels or [str(i) for i in range(len(evals))]
    ref = evals[0]
    rows = []
    for lab, r in zip(labels, evals):
        d = r["inefficiency"] - ref["inefficiency"]
        se = (r["inefficiency_err"] ** 2 + ref["inefficiency_err"] ** 2) ** 0.5
        ly = {k: v / ref["ly_min"][k] for k, v in r["ly_min"].items() if ref["ly_min"].get(k)}
        rows.append(dict(label=lab, **{k: r.get(k) for k in COMPARE_KEYS},
                         d_ineff_sigma=(d / se if se > 0 else 0.0), ly_min_ratio_min=min(ly.values()) if ly else None,
                         ly_min_ratio_max=max(ly.values()) if ly else None,
                         table_mode=r.get("config", {}).get("fom", {}).get("optics", {}).get("table_mode", "scaled"),
                         profile=r.get("profile", "rect"), coincidence=sorted(set(r.get("coincidence", {}).values())),
                         variant=(r.get("placement") or {}).get("variant"),
                         native_table_substitutions=r.get("native_table_substitutions", {})))
    return rows


def cmd_compare(a):
    evals = []
    for f in a.evals:
        with open(f) as fh:
            evals.append(json.load(fh))
    _write(a.out, compare_points(evals, a.labels))


def _write(path, obj):
    text = json.dumps(obj, indent=1, default=float)
    if path:
        with open(path, "w") as f:
            f.write(text + "\n")
    print(text)


def cmd_gaps(a):
    """Gap census of a design against the same design at the stock layer offset (gaps.compare); exit 1 if any gap is
    new or wider."""
    from . import fom
    from . import gaps as GP
    from . import layout as L
    from . import module as M
    from . import placement as P
    design = _design(a.design)
    ref_design = GP.reference(design)
    if a.placed:
        cfg = P.PlacementConfig(tie_walls=a.tie_walls, offset_ends=a.offset_ends)
        v = P.place(design, a.counters, cfg)[0]
        dg = L.build(design, v.text, None, v.layout)
        if ref_design == M.Design():
            ref = M.build(ref_design, a.counters)
        else:
            rv = P.place(ref_design, a.counters, cfg)[0]
            ref = L.build(ref_design, rv.text, None, rv.layout)
        plans = L.offset_plan(GP.stock_config(a.counters), design, v.layout)
        place = v.summary()
    else:
        dg, ref, plans, place = M.build(design, a.counters), M.build(ref_design, a.counters), [], None
    out = fom.gap_census(design, dg, ref, a.counters, plans, (place or {}).get("offset_ends", {}).get("notch"))
    if place is not None:
        out["placement"] = {k: place[k] for k in ("feasible", "offset_anchor", "offset_ends", "shifts", "n_violations",
                                                  "violations") if k in place}
    text = json.dumps(out, indent=1, default=float)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(json.dumps({k: out[k] for k in ("ok", "n_violations", "layer_offset_mm", "extension_counters",
                                          "clip_max_mm", "notch_max_mm")}))
    if not out["ok"] or (place is not None and not place["feasible"]):
        raise SystemExit(1)


def main(argv=None):
    from .module import RUN2_COUNTERS
    p = argparse.ArgumentParser(prog="python -m crvfastsim.design", description=__doc__)
    p.add_argument("--compile-cache", metavar="DIR", default=None,
                   help="JAX persistent compilation cache directory (crvfastsim.compile_cache): a later run on the "
                        "same device model and JAX version reads the compiled kernels; same outputs; default off")
    p.add_argument("--compile-cache-by-device", action="store_true",
                   help="with --compile-cache: one subdirectory per device model and JAX/jaxlib version")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("muons", help="CE-like proxy muons from CRY gen tables")
    m.add_argument("gen", nargs="*")
    m.add_argument("--out", required=True)
    m.add_argument("--proxy-r", type=float, default=800.0)
    m.add_argument("--proxy-z", type=float, nargs=2, default=(5400.0, 11800.0))
    m.add_argument("--world", help="GDML world: carry the muons through the material above the CRV (stage C) and "
                                   "start them on the MSC plane (design.sample)")
    m.add_argument("--counters", default=RUN2_COUNTERS)
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--transport", choices=("numpy", "jax"), default="numpy",
                   help="overburden transport: host reference or the device stage-C kernels (design.entry_jax)")
    m.add_argument("--device-cry", choices=("extracted", "run2"),
                   help="generate CRY on the device with this CosmicCRY preset instead of reading gen tables")
    m.add_argument("--source", choices=("cry", "cosmicmu"), default="cry",
                   help="--device-cry: CRY showers (default) or single muons from hepsimkernels.cosmicmu (EcoMug method) "
                        "in the preset's target box")
    m.add_argument("--events", type=int, help="--device-cry: accepted CRY events to generate")
    m.add_argument("--chunk", type=int, default=200000, help="--device-cry: accepted events per CRY chunk")
    m.add_argument("--selected-capacity", type=int, default=8192, help="--device-cry: selected rows per raw batch")
    m.add_argument("--transport-batch", type=int, default=4096)
    m.add_argument("--run", type=int, default=None,
                   help="--device-cry: run number of the events (one per shard; default 1400)")
    m.add_argument("--allow-cpu", action="store_true", help="--device-cry on the JAX CPU backend (tests only)")
    m.set_defaults(func=cmd_muons)
    ec = sub.add_parser("entrycmp", help="rate and spectra of CRV-entry samples against the first, per CRY event")
    ec.add_argument("samples", nargs="+", help="muons npz files; the first is the reference")
    ec.add_argument("--events", type=int, nargs="*", help="generated CRY events per sample, where the npz has none")
    ec.add_argument("--out")
    ec.set_defaults(func=cmd_entrycmp)
    sb = sub.add_parser("subset", help="the first CRY chunks of a --device-cry sample as a smaller sample")
    sb.add_argument("sample")
    sb.add_argument("--chunks", type=int, required=True)
    sb.add_argument("--out", required=True)
    sb.set_defaults(func=cmd_subset)
    mg = sub.add_parser("merge", help="join independent --device-cry shards (distinct seeds and runs) into one sample")
    mg.add_argument("shards", nargs="+")
    mg.add_argument("--out", required=True)
    mg.set_defaults(func=cmd_merge)
    g = sub.add_parser("geometry", help="build a design and summarise it")
    g.add_argument("--design")
    g.add_argument("--counters", default=RUN2_COUNTERS)
    g.add_argument("--out")
    g.set_defaults(func=cmd_geometry)
    gp = sub.add_parser("gaps", help="gap census of a design against the stock layer offset (exit 1: a gap is new "
                                     "or wider)")
    gp.add_argument("--design", help="JSON object or file (module.Design keys); absent = nominal")
    gp.add_argument("--counters", default=RUN2_COUNTERS)
    gp.add_argument("--placed", action="store_true", help="lay the design out and place it (re-tiles layer_offset)")
    gp.add_argument("--tie-walls", action="store_true", help="placement: the sectors of one wall move together")
    gp.add_argument("--offset-ends", default="strict", choices=("strict", "clip", "notch", "clip_shield"),
                    help="placement: a chain's low end without room (PlacementConfig.offset_ends)")
    gp.add_argument("--out")
    gp.set_defaults(func=cmd_gaps)
    e = sub.add_parser("evaluate", help="figures of merit of one design point")
    e.add_argument("--design", help="JSON object or file (module.Design keys); absent = nominal")
    e.add_argument("--muons", required=True, help="npz from the muons subcommand")
    e.add_argument("--dtype", required=True, choices=sorted(DTYPES))
    e.add_argument("--counters", default=RUN2_COUNTERS)
    e.add_argument("--lookup-dir")
    e.add_argument("--calibration", help="deadtime calibration JSON (deadtime.load_calibration)")
    e.add_argument("--kappa", type=float, default=1.0)
    e.add_argument("--f-acc", type=float, default=0.5)
    e.add_argument("--beta", type=float, default=1.0)
    e.add_argument("--alpha-g", type=float, default=1.0)
    e.add_argument("--pe-scale", type=float, default=1.0)
    e.add_argument("--aging-o1", type=float, default=1.0)
    e.add_argument("--aging-c1", type=float, default=0.94 ** 5)
    e.add_argument("--aging-ref", type=float, default=0.86)
    e.add_argument("--max-muons", type=int, default=0)
    e.add_argument("--out")
    e.set_defaults(func=cmd_evaluate)
    c = sub.add_parser("closure", help="optics model vs the full photon + SiPM chain on the same chords")
    c.add_argument("--design")
    c.add_argument("--muons", required=True)
    c.add_argument("--dtype", required=True, choices=sorted(DTYPES))
    c.add_argument("--counters", default=RUN2_COUNTERS)
    c.add_argument("--lookup-dir")
    c.add_argument("--photon-map")
    c.add_argument("--mode", choices=("mean", "sampled"), default="mean")
    c.add_argument("--pe-scale", type=float, default=1.0)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--max-muons", type=int, default=0)
    c.add_argument("--out")
    c.set_defaults(func=cmd_closure)
    s = sub.add_parser("stockcmp", help="paired comparison with a stock G4 + CRV reco sample of the same muons")
    s.add_argument("stock", nargs="+", help="TFileService files with dump/ and crvdump/ trees")
    s.add_argument("--design", help="the design the stock geometry implements; absent = nominal")
    s.add_argument("--dtype", required=True, choices=sorted(DTYPES))
    s.add_argument("--counters", default=RUN2_COUNTERS)
    s.add_argument("--lookup-dir")
    s.add_argument("--pe-scale", type=float, default=1.0)
    s.add_argument("--sectors", nargs="*")
    s.add_argument("--gen", nargs="*", help="gen dumps of every generated event: adds the CE-proxy inefficiency")
    s.add_argument("--geometry-check", action="store_true", help="stock CrvSteps inside the design's bars")
    s.add_argument("--out")
    s.set_defaults(func=cmd_stockcmp)
    q = sub.add_parser("compare", help="headline metrics of eval.json results against the first")
    q.add_argument("evals", nargs="+")
    q.add_argument("--labels", nargs="*")
    q.add_argument("--out")
    q.set_defaults(func=cmd_compare)
    a = p.parse_args(argv)
    if a.compile_cache_by_device and not a.compile_cache:
        p.error("--compile-cache-by-device needs --compile-cache DIR")
    if a.compile_cache and a.cmd not in COMPILING:
        p.error(f"--compile-cache applies to {', '.join(COMPILING)}; {a.cmd} compiles no device kernels")
    if a.compile_cache and importlib.util.find_spec("jax") is None:
        p.error("--compile-cache needs JAX")
    _COMPILE.clear()
    if a.cmd in COMPILING:
        _compile_cache_start(a)
    a.func(a)
    if "start" in _COMPILE:
        print(f"# compile cache totals: {json.dumps(_compile_record()['totals'], default=str)}", file=sys.stderr,
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
