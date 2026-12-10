"""V4 of the fast cosmic chain: the fast sample against a reference through the unchanged analysis-mcp cosmic scorer.

Cosmic scoring belongs to analysis-mcp (``cosmic_rate``, ``fullsim/cosmics.py``): this module scores nothing itself.
For each sample it runs, in analysis-mcp's own Python and checkout (a subprocess, so none of its dependencies come
into this package):

- the scorer as a whole, ``tools.analysis_tools.run_analysis("cosmic_rate", ...)`` with the cut set (default
  ``run1a_v01``) and ``p_window`` 90,130: the rate per s per MeV/c, its error, the weighted count and the livetime;
- the selection the scorer counts with, through the functions ``cosmic_rate.run`` calls (``selection_settings``,
  ``reduce_file``, ``cosmics.load_sample``, ``cosmics.cosmic_counts``, ``cosmics.in_window``), for each counted track
  its momentum, time and rate weight and the family group its error is grouped by.

It then compares the two samples here: the rate ratio and its error, and the weighted momentum and time
distributions of the counted tracks, per livetime (absolute) and normalised (shape), with errors that add each
family group's weights first, as the scorer's own errors do. The fast sample's main and decay streams go in together
(the scorer adds datasets as rates).

Only numbers from production Mu2eBO run from the release are results; anything this tool prints from local or fork
runs is validation.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

CUT_SET = "run1a_v01"
P_WINDOW = (90.0, 130.0)
P_EDGES = np.arange(90.0, 130.0 + 1e-9, 5.0)
# the scorer's time window is its cut set's; these bins only display what it counted
T_BINS = 10

# Runs inside the analysis-mcp checkout. Reads a JSON request on stdin, writes JSON on stdout (after a marker, so
# that whatever the scorer prints does not break it).
HELPER = r'''
import json, sys
import numpy as np
from pathlib import Path
req = json.load(sys.stdin)
from tools.analysis_tools import run_analysis
from tools.analyses import cosmic_rate as cr
params = dict(req["parameters"])
res = run_analysis(analysis="cosmic_rate", output_dir=req["output_dir"], data_files=req["files"],
                   parameters=params, timeout_s=req.get("timeout_s", 7200))
status = getattr(res, "status", None)
meta = dict(getattr(res, "metadata", {}) or {})
out = {"status": status, "message": getattr(res, "message", ""), "metadata": meta}
if status != "error":
    full = {p.name: p.default for p in cr.SPEC.parameters}
    full.update(params)
    sel = cr.selection_settings(full)
    lo, hi = cr.parse_window(full["p_window"], "p_window", "MeV/c")
    groups = cr.cosmics.dataset_groups([Path(f) for f in req["files"]])
    sample = cr.cosmics.load_sample(groups, lambda path: cr.reduce_file(
        path, sel["cuts"], sel["trkqual_min"], sel["trkpid_min"], sel["trigger_paths"], sel["cut_set"]))
    ev = sample["ev"]
    inside = cr.cosmics.cosmic_counts(ev, sel["time_window"]) & cr.cosmics.in_window(ev["p"], (lo, hi))
    out["tracks"] = {"p": np.asarray(ev["p"])[inside].tolist(), "t": np.asarray(ev["t"])[inside].tolist(),
                     "rate_w": np.asarray(sample["rate_w"])[inside].tolist(),
                     "group": np.asarray(sample["group"])[inside].tolist()}
    out["time_window"] = list(sel["time_window"])
print("@@COSMICFASTSIM@@" + json.dumps(out, default=float))
'''
MARKER = "@@COSMICFASTSIM@@"


class ValidationError(RuntimeError):
    """The scorer could not be run or refused a sample, worded for the caller."""


def score(files, analysis_mcp: str, python: str = sys.executable, cut_set: str = CUT_SET,
          p_window=P_WINDOW, extra_parameters: dict | None = None, output_dir: str | None = None,
          timeout_s: int = 7200) -> dict:
    """Run the analysis-mcp cosmic scorer on one sample (a list of EventNtuple files) and return its result."""
    params = {"cut_set": cut_set, "p_window": f"{p_window[0]:g},{p_window[1]:g}", **(extra_parameters or {})}
    req = {"files": [os.path.abspath(f) for f in files], "parameters": params, "timeout_s": timeout_s,
           "output_dir": output_dir or tempfile.mkdtemp(prefix="cosmic_rate_")}
    env = dict(os.environ, PYTHONPATH=os.path.abspath(analysis_mcp) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.run([python, "-c", HELPER], input=json.dumps(req), capture_output=True, text=True,
                          cwd=analysis_mcp, env=env, timeout=timeout_s + 600)
    line = next((ln for ln in proc.stdout.splitlines()[::-1] if ln.startswith(MARKER)), None)
    if proc.returncode != 0 or line is None:
        raise ValidationError(f"the scorer did not run (exit {proc.returncode}): {proc.stderr.strip()[-2000:]}")
    out = json.loads(line[len(MARKER):])
    if out["status"] == "error":
        raise ValidationError(f"the scorer refused the sample: {out['message']}")
    return out


def binned(x, rate_w, group, edges) -> tuple[np.ndarray, np.ndarray]:
    """Weighted rate per bin and its error: the weights of one family group add first (copies of one source event
    are correlated), as the scorer's own count errors."""
    x, w, g = np.asarray(x, float), np.asarray(rate_w, float), np.asarray(group, np.int64)
    b = np.digitize(x, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    rate = np.bincount(b[ok], weights=w[ok], minlength=len(edges) - 1)
    if not ok.any():
        return rate, np.zeros_like(rate)
    _, gi = np.unique(np.stack([b[ok], g[ok]], axis=1), axis=0, return_inverse=True)
    gi = gi.reshape(-1)
    per = np.bincount(gi, weights=w[ok])
    gbin = np.zeros(len(per), np.int64)
    gbin[gi] = b[ok]
    err = np.sqrt(np.bincount(gbin, weights=per**2, minlength=len(edges) - 1))
    return rate, err


def compare_hist(a, ea, b, eb, shape: bool) -> dict:
    """chi2 of two binned rates (shape: each normalised to 1 first, an approximate error that ignores the
    normalisation's correlation), over bins where either is non-zero."""
    a, ea, b, eb = (np.asarray(v, float) for v in (a, ea, b, eb))
    if shape:
        sa, sb = a.sum(), b.sum()
        if sa <= 0 or sb <= 0:
            return {"chi2": float("nan"), "ndf": 0}
        a, ea, b, eb = a / sa, ea / sa, b / sb, eb / sb
    var = ea**2 + eb**2
    use = var > 0
    chi2 = float(((a - b)[use] ** 2 / var[use]).sum())
    ndf = int(use.sum()) - (1 if shape else 0)
    return {"chi2": chi2, "ndf": max(ndf, 0)}


def compare(fast: dict, ref: dict, p_edges=P_EDGES, t_bins: int = T_BINS) -> dict:
    """The fast sample's scorer result against the reference's: rate ratio, and p and t distributions."""
    mf, mr = fast["metadata"], ref["metadata"]
    rf, rr = mf["cosmic_rate_per_s_per_mev"], mr["cosmic_rate_per_s_per_mev"]
    ef, er = mf["rate_rel_err"], mr["rate_rel_err"]
    out = {"rate_fast_per_s_per_mev": rf, "rate_ref_per_s_per_mev": rr,
           "ratio": rf / rr if rr > 0 else float("nan"), "ratio_rel_err": float(np.hypot(ef, er)),
           "fast": {k: mf.get(k) for k in ("n_tracks", "sum_w", "n_eff", "livetime_s", "max_weight_share")},
           "ref": {k: mr.get(k) for k in ("n_tracks", "sum_w", "n_eff", "livetime_s", "max_weight_share")}}
    tw = ref.get("time_window") or fast.get("time_window")
    t_edges = np.linspace(tw[0], tw[1], t_bins + 1) if tw else None
    for name, edges in (("p", np.asarray(p_edges, float)), ("t", t_edges)):
        if edges is None:
            continue
        hf = binned(fast["tracks"][name], fast["tracks"]["rate_w"], fast["tracks"]["group"], edges)
        hr = binned(ref["tracks"][name], ref["tracks"]["rate_w"], ref["tracks"]["group"], edges)
        out[name] = {"edges": edges.tolist(), "fast": hf[0].tolist(), "fast_err": hf[1].tolist(),
                     "ref": hr[0].tolist(), "ref_err": hr[1].tolist(),
                     "absolute": compare_hist(*hf, *hr, shape=False), "shape": compare_hist(*hf, *hr, shape=True)}
    return out


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m cosmicfastsim.validate", description=__doc__.split("\n")[0])
    ap.add_argument("--fast", nargs="+", required=True, help="EventNtuple files of the fast sample (both streams)")
    ap.add_argument("--reference", nargs="+", required=True,
                    help="EventNtuple files of the reference, e.g. the official MDC2025be CosmicSignalOnSpill")
    ap.add_argument("--analysis-mcp", required=True, help="an analysis-mcp checkout with the cosmic scorer")
    ap.add_argument("--python", default=sys.executable, help="the Python analysis-mcp runs in")
    ap.add_argument("--cut-set", default=CUT_SET)
    ap.add_argument("--p-window", default=f"{P_WINDOW[0]:g},{P_WINDOW[1]:g}")
    ap.add_argument("--out", help="write the comparison here as JSON (keep it out of the public repository)")
    a = ap.parse_args(argv)
    pw = tuple(float(x) for x in a.p_window.split(","))
    fast = score(a.fast, a.analysis_mcp, a.python, a.cut_set, pw)
    ref = score(a.reference, a.analysis_mcp, a.python, a.cut_set, pw)
    res = compare(fast, ref, p_edges=np.linspace(pw[0], pw[1], int(round((pw[1] - pw[0]) / 5)) + 1))
    text = json.dumps(res, indent=1, default=float)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(f"rate fast/reference {res['ratio']:.4g} +- {res['ratio'] * res['ratio_rel_err']:.2g} "
          f"(p {pw[0]:g}-{pw[1]:g} MeV/c, cut set {a.cut_set}); p shape chi2 {res['p']['shape']['chi2']:.3g}/"
          f"{res['p']['shape']['ndf']}" + (f"; t shape chi2 {res['t']['shape']['chi2']:.3g}/{res['t']['shape']['ndf']}"
                                            if "t" in res else ""))
    return res


if __name__ == "__main__":
    main()
