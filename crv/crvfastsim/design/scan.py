"""Score a list of design points in one job, on the same muons, with paired differences between them.

python -m crvfastsim.design.scan --designs points.json --pe-thresholds 8 12 --refs run2 [kit_task run arguments]

points.json: a list of {"label": str, "design": ["knob=value", ...]} (the kit's --design words, kit_task.design_dict).
Every point is scored with the same set-up as one kit job (kit_task.setup: muons, optics, placement, coincidence
grouping, time window) and FomConfig.extra_pe_thresholds, so each point also reports its inefficiency at one PE
threshold in every sector for each listed value, and with --finder-arms each threshold with each finder variant
(labels "<threshold>|<arm>", arms such as line, corrected, off, nospread, slope:T3=-6:6 and their + combinations). The
reference points (--refs, default the first) keep their per-muon P_miss in memory (they are scored first); every point
then gets, for each reference and each threshold label ("design" or the value), the paired inefficiency difference
mean(P_miss - P_miss_ref) over the muons that reach the CE-like region in both, with its paired standard error. Same
muons in every point, so the paired error is the one that decides small differences (compare_points' combined error is
an upper bound). Writes scan.json (one row per point, rewritten after every point; "complete" once all are in) into
--out, and with --save-p-miss p_miss_<label>.npz (float32 per threshold label; with below-plane replicas also
live_weight, each muon's weight in the inefficiency and in the paired differences).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from . import kit_task as KT

ROW_KEYS = ("inefficiency", "inefficiency_err", "inefficiency_sector", "inefficiency_pe", "p_miss_timing_s",
            "stopped_fraction", "uncovered_fraction", "n_bars", "wall_s")


def paired(a, b, wa=None, wb=None):
    """mean(a - b) and its standard error over the entries finite in both (P_miss arrays, NaN = stopped), and their
    count. With live weights (fom p_miss_weight, below-plane replicas) each muon counts with min(wa, wb), as the
    inefficiency weights it (the same muons live in both designs when the stacks match)."""
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m].astype(np.float64) - b[m].astype(np.float64)
    if wa is None and wb is None:
        n = int(m.sum())
        if n < 2:
            return float("nan"), float("nan"), n
        return float(d.mean()), float(d.std(ddof=1) / np.sqrt(n)), n
    one = np.ones(len(a))
    w = np.minimum(one if wa is None else np.asarray(wa, np.float64), one if wb is None else np.asarray(wb, np.float64))
    w = w[m]
    n, sw = int((w > 0).sum()), float(w.sum())
    if n < 2 or sw <= 0:
        return float("nan"), float("nan"), n
    mean = float((w * d).sum() / sw)
    return mean, float(np.sqrt((w ** 2 * (d - mean) ** 2).sum()) / sw), n


def paired_block(p_miss, refs, weight=None, ref_weights=None):
    """{ref: {threshold label: paired difference}} of one point's P_miss arrays against each reference's (weights:
    the point's and each reference's live weights, None without replicas)."""
    out = {}
    for ref, pm_ref in refs.items():
        out[ref] = {}
        for lab, q in p_miss.items():
            if lab in pm_ref:
                d, se, n = paired(q, pm_ref[lab], weight, (ref_weights or {}).get(ref))
                out[ref][lab] = dict(d_ineff=d, d_ineff_err=se, n=n)
    return out


def row_of(label, r):
    """One scan.json row: headline metrics and the placement and gap census summary."""
    row = dict(label=label, **{k: r.get(k) for k in ROW_KEYS})
    pl = r.get("placement") or {}
    row["placement"] = {k: pl.get(k) for k in ("variant", "feasible", "n_violations", "shifts", "shift_max_abs_mm",
                                               "shield_modified") if k in pl}
    gc = r.get("gap_census") or {}
    row["gap_census"] = {k: gc.get(k) for k in ("ok", "n_violations", "layer_offset_mm", "layer_shifts_mm",
                                                "extension_counters", "clip_max_mm") if k in gc}
    return row


def main(argv=None):
    import dataclasses

    from . import fom
    from . import module as M
    from .approximations import WORKFLOW
    p = KT.parser("python -m crvfastsim.design.scan")
    p.add_argument("--designs", required=True, help="JSON list of {label, design: [knob=value, ...]}")
    p.add_argument("--pe-thresholds", type=float, nargs="*", default=[],
                   help="extra PE thresholds, one value in every sector (FomConfig.extra_pe_thresholds)")
    p.add_argument("--finder-arms", nargs="*", default=[],
                   help="extra finder variants on the same crossings at every threshold (FomConfig.finder_arms): "
                        "line, stock, corrected, off, nospread, slope:SEC=MIN:MAX[,...], joined by + "
                        "(fom.parse_finder_arm)")
    p.add_argument("--refs", nargs="*", default=None, help="labels of the reference points (default: the first)")
    p.add_argument("--save-p-miss", action="store_true", help="write p_miss_<label>.npz per point")
    a = p.parse_args(argv)
    with open(a.designs) as f:
        points = json.load(f)
    labels = [pt["label"] for pt in points]
    if len(set(labels)) != len(labels):
        raise SystemExit("scan: duplicate labels")
    bad = [lab for lab in labels if not lab or "/" in lab or lab.startswith(".")]
    if bad:
        raise SystemExit(f"scan: labels name the p_miss_<label>.npz files: {bad}")
    refs_wanted = list(dict.fromkeys(a.refs)) if a.refs is not None else labels[:1]
    missing = set(refs_wanted) - set(labels)
    if missing:
        raise SystemExit(f"scan: reference labels not in the points: {sorted(missing)}")
    designs = [M.Design(**KT.design_dict(pt["design"])) for pt in points]     # all validated before any scoring
    if len(set(a.finder_arms)) != len(a.finder_arms):
        raise SystemExit("scan: duplicate finder arms")
    for arm in a.finder_arms:
        try:
            fom.parse_finder_arm(arm)
        except ValueError as e:
            raise SystemExit(f"scan: {e}") from None
    ctx, cfg, muons = KT.setup(a)
    cfg = dataclasses.replace(cfg, extra_pe_thresholds=tuple(a.pe_thresholds), finder_arms=tuple(a.finder_arms),
                              keep_p_miss=True)
    dtype = np.float64 if a.dtype == "float64" else np.float32
    order = [labels.index(r) for r in refs_wanted] + [i for i, lab in enumerate(labels) if lab not in refs_wanted]
    refs, rows, weights, t0 = {}, {}, {}, time.perf_counter()

    def write(rows, complete):
        """scan.json after every point (complete False until the last): a job that runs out of time keeps its rows."""
        out = dict(dtype=a.dtype, muons=os.path.basename(a.muons), n_muons=len(muons["p"]), refs=refs_wanted,
                   pe_thresholds=list(a.pe_thresholds), finder_arms=list(a.finder_arms), complete=complete,
                   rows=[rows[i] for i in range(len(points)) if i in rows],
                   config=dict(fom={k: v for k, v in dataclasses.asdict(cfg).items() if k != "keep_p_miss"}),
                   approximations=WORKFLOW.select("default").record(), wall_s=time.perf_counter() - t0)
        tmp = os.path.join(a.out, "scan.json.tmp")
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1, default=float)
        os.replace(tmp, os.path.join(a.out, "scan.json"))
    for i in order:
        r = fom.evaluate(designs[i], muons, ctx, cfg, None, dtype)
        KT.check_tables(r, a)
        pm = r.pop("p_miss")
        wt = r.pop("p_miss_weight", None)
        r.pop("counters_text", None)
        weights[labels[i]] = wt
        if labels[i] in refs_wanted:
            refs[labels[i]] = pm
        rows[i] = row_of(labels[i], r)
        rows[i]["design"] = designs[i].as_dict()
        rows[i]["paired"] = (paired_block(pm, refs, wt, {k: weights[k] for k in refs})
                             if len(refs) == len(refs_wanted) else None)
        if a.save_p_miss:
            np.savez_compressed(os.path.join(a.out, f"p_miss_{labels[i]}.npz"),
                                **pm, **({} if wt is None else {"live_weight": wt}))
        print(json.dumps(dict(label=labels[i], inefficiency=r["inefficiency"], wall_s=r["wall_s"],
                              p_miss_timing_s=r.get("p_miss_timing_s"))), flush=True)
        if len(refs) == len(refs_wanted):      # the references are scored first: pair them once all are in
            for lab in refs_wanted:
                rows[labels.index(lab)]["paired"] = paired_block(refs[lab], refs, weights[lab],
                                                                 {k: weights[k] for k in refs})
        write(rows, complete=len(rows) == len(points))
    return 0


if __name__ == "__main__":
    sys.exit(main())
