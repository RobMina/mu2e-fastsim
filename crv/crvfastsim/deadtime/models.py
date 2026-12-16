"""Cheap analytic deadtime models scored against the per-design deadtime MC.

Each model is calibrated on the nominal design's MC deadtime per sector (schema 1, so a change of k is carried by
the model, never read from a measurement) and predicts every other design:
  F      method F (design.deadtime) with the accidental share f_acc = 0.5;
  kofN   method F with f_acc = 1: pure k-of-N accidentals of single-counter rates (volume, light yield, k, window);
  depth  method F with f_acc = 0: penetrating showers only (area, absorber attenuation), no k dependence;
  rate   rate scaling: each sector's rate times its scintillator volume ratio (no k, no light yield);
  F_loo  method F with f_acc fitted to the other designs (leave-one-out), the best F can do without this design.
Scores over the non-nominal designs, on ratios to nominal r = D / D_nominal (the model's over its own nominal,
the MC's over the MC nominal): bias = mean(r_model / r_MC - 1),
spread = std of the same, Spearman rank correlation of model and MC deadtime (nominal included), and the mean pull
(r_model - r_MC) / sigma_MC.

``python -m crvfastsim.deadtime.models --runs RUNS.json --out SCORES.json`` where RUNS.json maps a design name to
{"design": <Design fields or "nominal">, "report": <fastmc report JSON of a --design run>}; one entry is "nominal".
The run configuration is the one the reports record (all must agree); ``--rc``, if given, must match it.
"""
from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
from mu2efastsim.stats import spearman   # Spearman rank correlation, average ranks for ties

from ..design import deadtime as DT
from ..design import fom as F
from ..design import module as M
from ..design import veto as V
from . import api

MODELS = ("F", "kofN", "depth", "rate", "F_loo")
F_GRID = np.linspace(0.0, 1.0, 21)


def mc_deadtime(report, rung=api.RUNG_DEFAULT):
    """(total, its error, {sector: fraction}) of a fastmc report's design ladder at ``rung``."""
    lad = report["design"]["ladder"][rung]
    return float(lad["total"]), float(lad.get("err", 0.0)), {k: float(v) for k, v in lad["sector"].items()}


def calibration_from(sector_deadtime, source="design MC, nominal"):
    """Schema-1 calibration (per-sector fractions at the stock k) from the nominal design's MC."""
    return {"source": source, "deadtime": dict(sector_deadtime)}


def _rate_scaling(design, ctx, calibration, nominal=None):
    """Deadtime with each sector's calibrated rate scaled by its scintillator volume ratio to nominal."""
    yields = {n: s.yield_per_mev for n, s in ctx.sectors.items()}
    dg = M.build(design, ctx.counters, yields)
    dg0 = nominal or M.build(M.Design(), ctx.counters, yields)
    req = F._stock_required(ctx.cuts)
    ly = np.ones(len(dg.sector_names))
    t1 = DT.sector_terms(dg, ctx.cuts, ly, req)
    t0 = DT.sector_terms(dg0, ctx.cuts, ly, req)
    dt_veto = DT.DeadtimeConfig().dt_veto
    tot = 0.0
    for a, b in zip(t1, t0):
        d0 = float(calibration["deadtime"].get(b["name"], 0.0))
        r0 = -math.log(max(1.0 - d0, 1e-300)) / dt_veto
        den = b["n_roads"] * b["N"] * b["vol"]
        tot += r0 * (a["n_roads"] * a["N"] * a["vol"]) / den if den > 0 and r0 > 0 else 0.0
    return 1.0 - math.exp(-dt_veto * tot)


def predict(design, ctx, calibration, model, f_acc=None, optics=None, nominal=None):
    """Deadtime of ``design`` under ``model`` (F, kofN, depth, rate; F with f_acc for F_loo)."""
    if model == "rate":
        return _rate_scaling(design, ctx, calibration, nominal)
    fa = {"F": 0.5, "kofN": 1.0, "depth": 0.0}.get(model, f_acc)
    if fa is None:
        raise ValueError(f"model {model!r} needs f_acc")
    cfg = dataclasses.replace(DT.DeadtimeConfig(), f_acc=float(fa))
    return float(api.evaluate(design, ctx, calibration, cfg=cfg, optics=optics, nominal=nominal)["deadtime"])


def score(pred, mc, mc_err, nominal="nominal"):
    """Bias, spread, Spearman and mean pull of predicted deadtimes against the MC (dicts keyed by design)."""
    names = [n for n in mc if n != nominal and n in pred]
    d0 = mc[nominal]
    p0 = pred.get(nominal, d0)                  # each side's own nominal: the model's union of sectors need not
    rm = np.array([pred[n] / p0 for n in names])  # equal the MC's event-level total
    rt = np.array([mc[n] / d0 for n in names])
    se = np.array([math.hypot(mc_err[n] / d0, mc[n] * mc_err[nominal] / d0 ** 2) for n in names])
    rel = rm / rt - 1.0
    allnames = [nominal] + names
    return dict(n=len(names), bias=float(rel.mean()), spread=float(rel.std(ddof=1)) if len(names) > 1 else 0.0,
                spearman=spearman([pred[n] for n in allnames], [mc[n] for n in allnames]),
                pull=float(np.mean((rm - rt) / np.where(se > 0, se, np.nan))),
                ratio={n: dict(model=float(a), mc=float(b), err=float(c)) for n, a, b, c in zip(names, rm, rt, se)})


def evaluate_set(designs, mc, mc_err, mc_sector_nominal, ctx, optics=None, models=MODELS):
    """{model: score} for designs {name: Design} with MC deadtimes; F_loo refits f_acc without each design."""
    cal = calibration_from(mc_sector_nominal)
    yields = {n: s.yield_per_mev for n, s in ctx.sectors.items()}
    nominal = M.build(M.Design(), ctx.counters, yields)
    out = {}
    grid = {}
    if "F_loo" in models:
        for n, d in designs.items():
            grid[n] = np.array([predict(d, ctx, cal, "F_loo", f_acc=f, optics=optics, nominal=nominal) for f in F_GRID])
    for m in models:
        if m == "F_loo":
            pred, fits = {}, {}
            others = [n for n in designs if n != "nominal"]
            for n in designs:
                fit_on = [o for o in others if o != n]
                cost = sum((np.log(np.maximum(grid[o], 1e-300)) - math.log(max(mc[o], 1e-300))) ** 2 for o in fit_on)
                j = int(np.argmin(cost)) if fit_on else 10
                pred[n], fits[n] = float(grid[n][j]), float(F_GRID[j])
            out[m] = dict(score(pred, mc, mc_err), f_acc=fits, deadtime=pred)
        else:
            pred = {n: predict(d, ctx, cal, m, optics=optics, nominal=nominal) for n, d in designs.items()}
            out[m] = dict(score(pred, mc, mc_err), deadtime=pred)
    return out


def main(argv=None):
    import argparse
    from pathlib import Path

    from crvfastsim import runconfig
    from ..design import optics as O
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rung", default=api.RUNG_DEFAULT)
    ap.add_argument("--rc", default=None, help="run configuration; default: the one recorded in the reports "
                                             "(run2_v09 for reports that predate the field)")
    ap.add_argument("--table-mode", default="scaled")
    ap.add_argument("--native-lookup-dir", default=None)
    a = ap.parse_args(argv)
    runs = json.loads(a.runs.read_text())
    if "nominal" not in runs:
        raise SystemExit("--runs needs a 'nominal' entry")
    reports = {n: json.loads(Path(r["report"]).read_text()) for n, r in runs.items()}
    recorded = {rep.get("rc", "run2_v09") for rep in reports.values()}
    if len(recorded) != 1 or (a.rc is not None and recorded != {a.rc}):
        raise SystemExit(f"run configurations differ: reports {sorted(recorded)}, --rc {a.rc}")
    rc = runconfig.REGISTRY[recorded.pop()]
    ctx = F.Context(counters=rc.counters, sectors=dict(rc.sectors), cuts=dict(rc.cuts),
                    native_lookup_dir=a.native_lookup_dir)
    optics = O.OpticsConfig(photon_yield_scale=rc.photon_yield_scale, table_mode=a.table_mode)
    designs, mc, err = {}, {}, {}
    sec0 = None
    for n, r in runs.items():
        d = r.get("design", "nominal")
        designs[n] = M.Design() if d == "nominal" else M.Design(**d)
        mc[n], err[n], sec = mc_deadtime(reports[n], a.rung)
        if n == "nominal":
            sec0 = sec
    res = evaluate_set(designs, mc, err, sec0, ctx, optics)
    res["mc"] = {n: dict(deadtime=mc[n], err=err[n]) for n in mc}
    res["rung"] = a.rung
    res["rc"] = rc.name
    req = F._stock_required(ctx.cuts)
    res["k"] = {}
    for n, d in designs.items():
        dg = M.build(d, ctx.counters)
        res["k"][n] = {s: int(V.required_layers(int(nl), req[s], d.coincidence_layers, d.spare_layers))
                       for s, nl in zip(dg.sector_names, dg.n_layers)}
    a.out.write_text(json.dumps(res, indent=1))
    for m in MODELS:
        s = res[m]
        print(f"{m:6s} bias {s['bias']:+.3f} spread {s['spread']:.3f} spearman {s['spearman']:+.2f} pull {s['pull']:+.2f}")


if __name__ == "__main__":
    main()
