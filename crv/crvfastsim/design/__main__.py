"""python -m crvfastsim.design {muons, geometry, evaluate, closure, stockcmp, compare}: CRV module design points
(docs/design.md)."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys

import numpy as np

from .approximations import WORKFLOW

DTYPES = {"float32": np.float32, "float64": np.float64}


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
    if a.world:                                      # CRV-entry states: world material + scattering to the MSC plane
        from . import sample
        gen = tables.read_many(a.gen, "gen", tables.KEY + cols)
        m = sample.crv_entry_states(gen, a.world, a.counters, np.random.default_rng(a.seed), proxy)
        extra = {k: v for k, v in m.items() if k.startswith("n_") or k == "y_plane"}
        np.savez(a.out, origin=m["origin"], direction=m["direction"], p=m["p"], event_key=m["event_key"],
                 proxy=json.dumps(proxy), states="crv_entry", **extra)
    else:
        gen = tables.read_many(a.gen, "gen", cols)
        m = fom.muons_from_gen(gen, proxy)
        extra = {}
        np.savez(a.out, origin=m["origin"], direction=m["direction"], p=m["p"],
                 n_generated_muons=m["n_generated_muons"], proxy=json.dumps(proxy), states="generated")
    print(json.dumps(dict(selected=len(m["p"]), generated_muons=m["n_generated_muons"], out=a.out, **extra)))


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
    _write(a.out, out)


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


def main(argv=None):
    from .module import RUN2_COUNTERS
    p = argparse.ArgumentParser(prog="python -m crvfastsim.design", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("muons", help="CE-like proxy muons from CRY gen tables")
    m.add_argument("gen", nargs="+")
    m.add_argument("--out", required=True)
    m.add_argument("--proxy-r", type=float, default=800.0)
    m.add_argument("--proxy-z", type=float, nargs=2, default=(5400.0, 11800.0))
    m.add_argument("--world", help="GDML world: carry the muons through the material above the CRV (stage C) and "
                                   "start them on the MSC plane (design.sample)")
    m.add_argument("--counters", default=RUN2_COUNTERS)
    m.add_argument("--seed", type=int, default=1)
    m.set_defaults(func=cmd_muons)
    g = sub.add_parser("geometry", help="build a design and summarise it")
    g.add_argument("--design")
    g.add_argument("--counters", default=RUN2_COUNTERS)
    g.add_argument("--out")
    g.set_defaults(func=cmd_geometry)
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
    a.func(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
