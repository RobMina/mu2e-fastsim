"""Definition scan of the stock deadtime ladder on a skimmed sample, and the calibration it yields.

The stock ladder's numbers fix choices its write-up leaves implicit; this scan runs every candidate on the same
sample and reports which reproduces them:
- the veto window (lo, hi on t_trk - t_c) and the coincidence time field, from the standard total and the relative
  drop the coincidence start-time gate gives (the gate acts only when the window takes coincidences after the track);
- the quality cuts as a coincidence cut or an event cut;
- the per-sector PE/cluster rung as a direct cut, or as the qualB deadtime times a per-sector reduction fraction
  measured on a looser base (the stock table's "% BG reduced" column);
- the 35 PE per layer variant (k-th highest layer, per side or summed).

``python -m crvfastsim.deadtime.scan OUT.json SKIM.npz [SKIM.npz ...] --counters FILE`` writes the scan (every
variant's total and per-sector values) and a schema-2 calibration block for ``design.deadtime``.
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace

import numpy as np

from . import ladder as L
from . import nts
from .sectors import SectorMap, stock_k

WINDOW_LO = (-150.0, -125.0, -100.0, -75.0, -50.0, -25.0, 0.0)
WINDOW_HI = (50.0, 100.0, 125.0, 150.0, 200.0)
TIME_FIELDS = ("time", "tstart")


def _veto_coinc(rows, t_trk, coinc, rule, dtype):
    """[ncoinc] bool: coincidences that veto a selected event under rule (drop-mode cuts only)."""
    ok, _ = L.coinc_pass(coinc, replace(rule, sector_pe={}, quality_mode="drop"), [], dtype)
    n_all = max(int(np.max(rows) + 1) if len(rows) else 0, int(np.max(coinc["ev"]) + 1) if len(coinc["ev"]) else 0)
    slot = np.full(n_all, -1, np.int64)
    slot[rows] = np.arange(len(rows))
    cs = slot[np.asarray(coinc["ev"], np.int64)]
    insel = cs >= 0
    d = np.full(len(cs), np.nan)
    d[insel] = np.asarray(t_trk)[cs[insel]] - np.asarray(coinc[rule.time_field], float)[insel]
    return ok & insel & (d > rule.window[0]) & (d < rule.window[1]), cs


def reduction_fractions(rows, t_trk, coinc, names, base_rule, thresholds, how, dtype=np.float64):
    """Per sector: fraction of the base removed by PE/cluster > threshold.
    how "coinc": vetoing coincidences of the sector under base_rule; "event": events the sector vetoes under
    base_rule; "all": every coincidence of the sector in selected events (no window)."""
    out = {}
    sec = np.asarray(coinc["sector"], np.int64)
    pe = np.asarray(coinc["pe"], float)
    if how == "all":
        _, cs = _veto_coinc(rows, t_trk, coinc, base_rule, dtype)
        base = cs >= 0
    else:
        base, cs = _veto_coinc(rows, t_trk, coinc, base_rule, dtype)
    for s, n in enumerate(names):
        th = thresholds.get(n)
        m = base & (sec == s)
        if th is None or not m.any():
            out[n] = None if th is None else float("nan")
            continue
        if how == "event":
            ev_all = np.unique(cs[m])
            ev_keep = np.unique(cs[m & (pe > th)])
            out[n] = 1.0 - len(ev_keep) / len(ev_all)
        else:
            out[n] = float(np.mean(pe[m] <= th))
    return out


def factorised(base_sector, red):
    """Per-sector remaining deadtime = base x (1 - reduction); total = their sum (the stock table's Sum)."""
    rem = {n: base_sector[n] * (1.0 - (red.get(n) or 0.0)) if red.get(n) is not None and np.isfinite(red[n])
           else base_sector[n] for n in base_sector}
    return dict(total=float(sum(rem.values())), sector=rem)


def _brief(r):
    return dict(total=r["total"], err=r["err"], n=r["n"], n_vetoed=r["n_vetoed"], n_removed=r["n_removed"],
                sector=r["sector"], sector_coinc_per_event=r["sector_coinc_per_event"])


def _score(r_std, r_gate):
    """Distance of (standard total, gate's relative drop) from the stock (17.7 %, 22.6 %)."""
    drop = 1.0 - r_gate["total"] / r_std["total"] if r_std["total"] > 0 else 0.0
    return abs(r_std["total"] - L.STOCK_TOTAL["standard"]) / 0.01 + abs(drop - 0.226) / 0.02, drop


def scan(sample, counters, sel=L.Selection(), dtype=np.float64, rule=None):
    """rule: dict(window=(lo, hi), time_field=...) for the ladder and calibration; None = the best-scoring
    window of the scan (a diagnostic: the stock definition is window (0, 150) on the cluster time)."""
    sm = SectorMap(counters)
    coinc = sm.annotate(sample["coinc"])
    names = sm.names
    rows, t_trk = L.select(sample["tracks"], sample["events"], sel)
    res = dict(n_events=int(sample["n"]), n_selected=int(len(rows)), n_coinc=int(len(coinc["ev"])),
               unassigned=float(np.mean(coinc["sector"] < 0)), sectors=names, windows=[])
    # 1. window x time field: standard and start-gated totals
    best = None
    for (lo, hi), tf in itertools.product(itertools.product(WINDOW_LO, WINDOW_HI), TIME_FIELDS):
        ov = dict(window=(lo, hi), time_field=tf)
        r0 = L.deadtime(rows, t_trk, coinc, replace(L.RUNGS["standard"], **ov), names, dtype)
        r1 = L.deadtime(rows, t_trk, coinc, replace(L.RUNGS["start1680"], **ov), names, dtype)
        sc, drop = _score(r0, r1)
        res["windows"].append(dict(window=[lo, hi], time_field=tf, standard=r0["total"], start1680=r1["total"],
                                   gate_drop=drop, score=sc))
        if best is None or sc < best[0]:
            best = (sc, ov)
    res["best"] = dict(window=list(best[1]["window"]), time_field=best[1]["time_field"], score=best[0])
    ov = best[1] if rule is None else dict(window=tuple(rule["window"]), time_field=rule["time_field"])
    res["rule"] = dict(window=list(ov["window"]), time_field=ov["time_field"])
    # 2. the ladder at the best window, both quality modes, f32 check
    lad = L.ladder(rows, t_trk, coinc, names, dtype=dtype, **ov)
    res["ladder"] = {k: _brief(v) for k, v in lad.items()}
    ev = L.deadtime(rows, t_trk, coinc, replace(L.RUNGS["qualB"], quality_mode="event", **ov), names, dtype)
    res["qualB_event_mode"] = _brief(ev)
    l32 = L.ladder(rows, t_trk, coinc, names, dtype=np.float32, **ov)
    res["f32_minus_f64"] = {k: l32[k]["total"] - lad[k]["total"] for k in lad}
    # 3. per-sector PE/cluster rung: direct vs factorised on several bases
    th = L.SECTOR_PE_H
    stock_red = {n: 1.0 - L.STOCK_SECTOR["sector_pe"][n] / L.STOCK_SECTOR["qualB"][n]
                 for n in L.STOCK_SECTOR["qualB"] if L.STOCK_SECTOR["qualB"][n] > 0}
    res["stock_reduction"] = stock_red
    fac = {}
    for base_name, how in itertools.product(("standard", "start1680", "qualB"), ("coinc", "event", "all")):
        rule = replace(L.RUNGS[base_name], **ov)
        red = reduction_fractions(rows, t_trk, coinc, names, rule, th, how, dtype)
        f = factorised(lad["qualB"]["sector"], red)
        common = [n for n in stock_red if red.get(n) is not None and np.isfinite(red[n])]
        rms = float(np.sqrt(np.mean([(red[n] - stock_red[n]) ** 2 for n in common]))) if common else float("nan")
        fac[f"{base_name}/{how}"] = dict(reduction=red, total=f["total"], sector=f["sector"], rms_vs_stock=rms)
    res["sector_pe_factorised"] = fac
    # 4. 35 PE per layer (k-th highest layer), per side and summed
    res["layer35"] = {}
    for mode in ("side", "sum"):
        rr = {k: replace(r, layer_pe=35.0, layer_pe_mode=mode) for k, r in L.RUNGS.items() if k != "sector_pe"}
        res["layer35"][mode] = {k: _brief(v) for k, v in L.ladder(rows, t_trk, coinc, names, rr, dtype, **ov).items()}
    # 5. per-k (k = stock, and 4 for 3-of-4 sectors through nLayers == 4) at the standard rung: calibration
    res["calibration"] = calibration(rows, t_trk, coinc, names, ov, dtype)
    return res


def calibration(rows, t_trk, coinc, names, ov, dtype=np.float64, rungs=("standard", "start1680", "qualB")):
    """Schema-2 calibration blocks (one per rung): measured deadtime per sector at its stock k, and at k = 4 for the
    3-of-4 sectors from the coincidences with all four layers hit."""
    nl = np.asarray(coinc.get("nlayers", np.full(len(coinc["ev"]), 4)), np.int64)
    four = {g: v[nl >= 4] if isinstance(v, np.ndarray) and len(v) == len(nl) else v for g, v in coinc.items()}
    out = {}
    for rn in rungs:
        rule = replace(L.RUNGS[rn], **ov)
        r = L.deadtime(rows, t_trk, coinc, rule, names, dtype)
        r4 = L.deadtime(rows, t_trk, four, rule, names, dtype)
        sec = {}
        for n in names:
            k0 = stock_k(n)
            kk = {str(k0): r["sector"][n]}
            if k0 == 3:
                kk["4"] = r4["sector"][n]
            sec[n] = dict(k=kk, err=r["sector_err"][n])
        out[rn] = dict(source="stock ladder (validation)", rung=rn, window=list(ov["window"]),
                       time_field=ov["time_field"], total=r["total"], sector=sec)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("skims", nargs="+")
    ap.add_argument("--counters", default="Offline/Mu2eG4/geom/crv_counters_v09.txt")
    ap.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    ap.add_argument("--window", nargs=2, type=float, default=(0.0, 150.0),
                    help="lo hi on t_trk - t_c for the ladder and calibration (stock: 0 150)")
    ap.add_argument("--time-field", default="time", choices=("time", "tstart", "tend"))
    ap.add_argument("--best-fit", action="store_true", help="use the best-scoring scan window instead")
    a = ap.parse_args(argv)
    s = nts.load(a.skims)
    rule = None if a.best_fit else dict(window=a.window, time_field=a.time_field)
    res = scan(s, a.counters, dtype=np.dtype(a.dtype), rule=rule)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    b, r = res["best"], res["rule"]
    print(f"{a.out}: {res['n_selected']} selected; rule {r['window']} on {r['time_field']} (best fit {b['window']} on "
          f"{b['time_field']}); ladder "
          + ", ".join(f"{k} {v['total']:.4f}" for k, v in res["ladder"].items()))


if __name__ == "__main__":
    main()
