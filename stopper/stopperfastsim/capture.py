"""W11 capture response: the module pulse after a mu- nuclear capture, from Geant4 (stopper/g4/mucap).

S2 (stops.at_rest) captures a mu- without products (e_pdg 0), so S6 (tag.delayed_pulses) gives a capture no pulse.
This module carries a Geant4 table of what the capture products leave in the counters:

1. write_g4_inputs: mu- at rest (T = 0) at stop points drawn from tagged stops, and the stack as boxes in its own
   frame (u, v, w: axis-aligned, so y in Geant4 is v, the bar coordinate), for g4mucap.
2. capture_pulses: per Geant4 capture, the counters of the tag rule (bars of bar_width_mm, as tag._counters), the
   first time a counter collects >= threshold_mev within window_ns (a sliding window over its deposits), and that
   time less the capture time (the pulse offset).
3. build_library / save / load: per layer of the stack (the bins; the library is applied to the stop population it
   was drawn from, so the depth profile within a layer is averaged as in the application), captures, pulses, and
   the offsets and largest windowed deposits of the pulsing captures with their layers.
4. heldout_test: P(pulse) per bin of a library against held-out Geant4 captures.
5. apply: capture rows of `pulses` output get a pulse with the library's P(pulse) of their stop's layer, and the
   offset and deposit of a pulsing Geant4 capture drawn in that layer: pulse_delay_ns = t + decay_dt + offset - t_tag
   (decay_dt is the capture time).

Approximations (approximations.py, W11 "capture_products_library"): P(pulse) per layer only (no dependence on the
stop's place within the layer beyond the population average); the stack alone in air (no hall, floor or
neighbours); raw deposited energy against the rule's threshold by default (Birks-quenched as an option, edep_q)."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

from mu2efastsim import materials

from . import tag as T

MU_MINUS = 13
EARLY_NS = 1e-3          # deposits earlier than the capture by more than this (the cascade's) are not counted;
                         # cascade deposits that land after t_cap (a capture within ns of the stop) still count
WORLD_PAD_MM = 1000.0
LIB_VERSION = 2


def stops_in_layers(stops, materials_of_layer):
    """Row positions of the tagged mu- stops (charge < 0) in one of materials_of_layer (a set of names)."""
    from .chain import _bool
    keep = (stops["charge"].to_numpy() < 0) & _bool(stops["tagged"]) & stops["material"].astype(str).isin(
        materials_of_layer).to_numpy()
    return np.flatnonzero(keep)


def draw_gun(stops, n_by_material, rng):
    """Rows of `stops` drawn with replacement, n_by_material {material: n} (tagged mu- stops of each material).
    Returns DataFrame src_row (row position in stops, as chain.sample_stops), x, y, z, layer, material."""
    parts = []
    for m, n in n_by_material.items():
        pool = stops_in_layers(stops, {m})
        if not len(pool):
            raise ValueError(f"no tagged mu- stops in {m}")
        parts.append(pool[rng.integers(0, len(pool), int(n))])
    rows = np.concatenate(parts) if parts else np.zeros(0, int)
    s = stops.iloc[rows]
    return pd.DataFrame({"src_row": rows, "x": s["x"].to_numpy(float), "y": s["y"].to_numpy(float),
                         "z": s["z"].to_numpy(float), "layer": s["layer"].to_numpy(int),
                         "material": s["material"].astype(str).to_numpy()})


def geometry_text(stack, rule):
    """g4mucap geometry: the stack's boxes in its own frame, the counter boxes of `rule` scored, Birks constants."""
    lo, hi, mat, _, _, role = stack.boxes()
    elo, ehi = stack.envelope()
    half = np.maximum(np.abs(elo), np.abs(ehi)) + WORLD_PAD_MM
    lines = [f"world G4_AIR {half[0]:.6f} {half[1]:.6f} {half[2]:.6f}"]
    for a, b, m, r in zip(lo, hi, mat, role):
        c, h = 0.5 * (a + b), 0.5 * (b - a)
        lines.append(f"box {m} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f} {h[0]:.6f} {h[1]:.6f} {h[2]:.6f} "
                     f"{int(r in rule.roles)}")
    for m in sorted(set(mat)):
        kb = getattr(materials.get(m), "birks_mm_per_MeV", None)
        if kb:
            lines.append(f"birks {m} {float(kb):.9g}")
    return "\n".join(lines) + "\n"


def primaries_text(stack, gun):
    """g4mucap primaries: mu- at rest at the gun's points, in the stack frame."""
    xl = stack.local(gun[["x", "y", "z"]].to_numpy(float))
    return "".join(f"{MU_MINUS} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 0 0 1 0\n" for p in xl)


def write_g4_inputs(stack, rule, gun, base):
    """BASE.geo, BASE.prim and BASE_gun.parquet (the gun rows, event = row order) for g4mucap."""
    with open(base + ".geo", "w") as fh:
        fh.write(geometry_text(stack, rule))
    with open(base + ".prim", "w") as fh:
        fh.write(primaries_text(stack, gun))
    gun.reset_index(drop=True).rename_axis("event").reset_index().to_parquet(base + "_gun.parquet")


def read_g4(base):
    """(events, deposits, json) of one g4mucap run, the gun rows joined to the events."""
    ev = pd.read_csv(base + "_events.csv")
    dep = pd.read_csv(base + "_deposits.csv")
    gun = pd.read_parquet(base + "_gun.parquet")
    if len(gun) != len(ev):
        raise ValueError(f"{base}: {len(gun)} gun rows but {len(ev)} Geant4 events")
    ev = ev.merge(gun[["event", "src_row", "layer", "material"]], on="event", how="left", validate="1:1")
    with open(base + ".json") as fh:
        meta = json.load(fh)
    return ev, dep, meta


def _read_or_none(path):
    try:
        with open(path) as fh:
            return fh.read().split()[0]
    except (OSError, IndexError):
        return None


def check_runs(runs, held, geometry):
    """Checks that g4mucap runs can be pooled into one library and tested against the held-out ones: every run's
    .geo is `geometry` (geometry_text of the library's stack and rule), no run is given twice, no two runs share
    (gun seed, task, Geant4 seed), and all record and share Geant4 physics, tmax_ns and g4mucap source (BASE.src). Returns
    (physics, tmax_ns, source hash); raises ValueError."""
    every = [os.path.realpath(b) for b in list(runs) + list(held)]
    if len(set(every)) != len(every):
        raise ValueError("a run is given twice (training and held-out runs must be distinct)")
    keys, cfgs = {}, {}
    for b in list(runs) + list(held):
        with open(b + ".geo") as fh:
            if fh.read() != geometry:
                raise ValueError(f"{b}.geo: not the geometry of this stack and tag rule")
        with open(b + "_gun.json") as fh:
            gj = json.load(fh)
        with open(b + ".json") as fh:
            cfg = json.load(fh).get("config", {})
        k = (gj.get("seed"), gj.get("task"), cfg.get("seed"))
        if k in keys:
            raise ValueError(f"{b} and {keys[k]}: same gun seed, task and Geant4 seed (identical events)")
        keys[k] = b
        cfgs[b] = (cfg.get("physics"), cfg.get("tmax_ns"), _read_or_none(b + ".src"))
        if None in cfgs[b]:
            raise ValueError(f"{b}: no Geant4 physics, tmax_ns or source hash (BASE.json config, BASE.src): "
                             "rerun it with run_g4.sbatch")
    if len(set(cfgs.values())) > 1:
        raise ValueError(f"runs differ in Geant4 physics, tmax_ns or g4mucap source: {sorted(set(cfgs.values()), key=str)}")
    return next(iter(cfgs.values())) if cfgs else (None, None, None)


def _first_crossing(t, e, threshold, window):
    """Threshold-crossing time: the first t_j (sorted t) at which the sum of e over [t_j - window, t_j] reaches
    threshold, else NaN; and the largest such sum (the counter fires when it has collected the threshold, not at the
    start of the window)."""
    c = np.r_[0.0, np.cumsum(e)]
    j0 = np.searchsorted(t, t - window, side="left")
    s = c[1:] - c[j0]
    hit = np.flatnonzero(s >= threshold)
    return (float(t[hit[0]]) if len(hit) else np.nan), float(s.max()) if len(s) else 0.0


def capture_pulses(events, deposits, sw, rule, energy="edep"):
    """Per Geant4 capture (kind 1): pulse (a counter of `rule` collects >= threshold within window_ns), offset_ns
    (pulse time - t_cap), pulse_edep (the largest windowed sum over its counters). Deposits before the capture (the
    muonic cascade's, at the stop) are not counted. energy: "edep" (raw) or "edep_q" (Birks-quenched)."""
    cap = events[events["kind"].to_numpy() == 1].copy()
    out = cap[["event", "src_row", "layer", "material", "t_cap"]].reset_index(drop=True)
    out["pulse"] = False
    out["offset_ns"] = np.nan
    out["pulse_edep"] = 0.0
    d = deposits[np.isin(deposits["event"].to_numpy(), cap["event"].to_numpy())]
    t_cap = pd.Series(cap["t_cap"].to_numpy(float), index=cap["event"].to_numpy())
    d = d[d["t"].to_numpy(float) >= t_cap.reindex(d["event"].to_numpy()).to_numpy() - EARLY_NS]   # cascade X-rays
    if not len(d):
        return out
    is_c, cid, _ = T._counters(sw, rule, pd.DataFrame({"box": d["box"].to_numpy(int), "v_mm": d["y"].to_numpy(float)}),
                               nb=T._max_bars(sw, rule))
    d = pd.DataFrame({"event": d["event"].to_numpy(), "cid": cid, "t": d["t"].to_numpy(float),
                      "e": d[energy].to_numpy(float)})[is_c].sort_values(["event", "cid", "t"], kind="stable")
    res = {}
    for (evt, _), g in d.groupby(["event", "cid"], sort=False):
        tp, smax = _first_crossing(g["t"].to_numpy(), g["e"].to_numpy(), rule.threshold_mev, rule.window_ns)
        best = res.get(evt, (np.nan, 0.0))
        tfirst = tp if np.isnan(best[0]) else (best[0] if np.isnan(tp) else min(best[0], tp))
        res[evt] = (tfirst, max(best[1], smax))
    idx = {e: i for i, e in enumerate(out["event"].to_numpy())}
    for evt, (tp, smax) in res.items():
        i = idx[evt]
        out.at[i, "pulse_edep"] = smax
        if not np.isnan(tp):
            out.at[i, "pulse"] = True
            out.at[i, "offset_ns"] = tp - out.at[i, "t_cap"]
    return out


def build_library(captures, n_layers, meta=None):
    """Library dict: per layer, captures and pulses; per pulsing capture its layer, offset and pulse_edep."""
    lay = captures["layer"].to_numpy(int)
    if len(lay) and (lay.min() < 0 or lay.max() >= n_layers):
        raise ValueError(f"capture layers outside 0..{n_layers - 1}")
    n = np.bincount(lay, minlength=n_layers)
    k = np.bincount(lay, weights=captures["pulse"].to_numpy(float), minlength=n_layers)
    hit = captures["pulse"].to_numpy(bool)
    off = captures.loc[hit, "offset_ns"].to_numpy(float)
    if np.any(~np.isfinite(off)) or np.any(off < -EARLY_NS):
        raise ValueError("pulse offsets must be finite and not before the capture")
    edep = captures.loc[hit, "pulse_edep"].to_numpy(float) if "pulse_edep" in captures else np.full(len(off), np.nan)
    return dict(version=LIB_VERSION, n_capture=n.astype(np.int64), n_pulse=k.astype(np.int64), offsets_ns=off,
                offset_layer=lay[hit].astype(np.int64), offset_edep=edep, meta=dict(meta or {}))


def save(lib, path):
    path = os.fspath(path)
    if not path.endswith(".npz"):
        raise ValueError(f"{path}: a capture library path ends in .npz")
    np.savez(path, version=lib["version"], n_capture=lib["n_capture"], n_pulse=lib["n_pulse"],
             offsets_ns=lib["offsets_ns"], offset_layer=lib["offset_layer"], offset_edep=lib["offset_edep"],
             meta=json.dumps(lib["meta"]))
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load(path):
    z = np.load(path, allow_pickle=False)
    if int(z["version"]) != LIB_VERSION:
        raise ValueError(f"{path}: library version {int(z['version'])}, this code reads {LIB_VERSION}")
    return dict(version=int(z["version"]), n_capture=z["n_capture"], n_pulse=z["n_pulse"],
                offsets_ns=z["offsets_ns"], offset_layer=z["offset_layer"], offset_edep=z["offset_edep"],
                meta=json.loads(str(z["meta"])))


def p_pulse(lib):
    n = lib["n_capture"].astype(float)
    return np.where(n > 0, lib["n_pulse"] / np.where(n > 0, n, 1.0), np.nan)


def heldout_test(lib, captures, min_n=20):
    """Per layer with >= min_n captures in both: z = (P_lib - P_held) / sqrt(var_lib + var_held) (binomial). Returns
    dict rows (layer, n_lib, p_lib, n_held, p_held, z), chi2, ndf. Tests P(pulse) only, not the offset or pulse_edep
    distributions that apply also draws."""
    if int(min_n) < 1:
        raise ValueError("min_n must be >= 1")
    held = build_library(captures, len(lib["n_capture"]))
    rows = []
    for j in range(len(lib["n_capture"])):
        n1, n2 = int(lib["n_capture"][j]), int(held["n_capture"][j])
        if n1 < min_n or n2 < min_n:
            continue
        p1, p2 = lib["n_pulse"][j] / n1, held["n_pulse"][j] / n2
        pp = (lib["n_pulse"][j] + held["n_pulse"][j]) / (n1 + n2)    # pooled for the variance (no zero-variance bins)
        v = pp * (1 - pp) * (1 / n1 + 1 / n2)
        rows.append(dict(layer=j, n_lib=n1, p_lib=float(p1), n_held=n2, p_held=float(p2),
                         z=float((p1 - p2) / np.sqrt(v)) if v > 0 else 0.0))
    return dict(rows=rows, chi2=float(sum(r["z"] ** 2 for r in rows)), ndf=len(rows))


def apply(rows, stops, lib, rng, dtype="float64"):
    """Capture rows (charge < 0, e_pdg 0, no pulse) of `pulses` output: pulse drawn with the library's P(pulse) of
    the stop's layer (stops: the tagged stops the rows' src_row points into), offset and pulse_edep drawn among the
    library's pulsing captures in that layer. Adds capture_pulse (bool); other rows are unchanged. Comparisons in
    dtype (float32 or float64). Refuses rows that already have capture pulses, and stops whose material at src_row
    differs from the rows'."""
    dt = np.dtype(dtype)
    if "capture_pulse" in rows:
        raise ValueError("these rows already have capture pulses")
    src = rows["src_row"].to_numpy(np.int64)
    if len(src) and (src.min() < 0 or src.max() >= len(stops)):
        raise ValueError("src_row outside the stops")
    if "material" in rows and len(src) and not np.array_equal(
            rows["material"].astype(str).to_numpy(), stops["material"].astype(str).to_numpy()[src]):
        raise ValueError("the stops are not the ones the rows' src_row points into (material differs)")
    out = rows.reset_index(drop=True).copy()
    out["capture_pulse"] = False
    cap = ((out["charge"].to_numpy() < 0) & (out["e_pdg"].to_numpy() == 0) & ~out["pulse"].to_numpy(bool))
    idx = np.flatnonzero(cap)
    if not len(idx):
        return out
    layer = stops["layer"].to_numpy(int)[src[idx]]
    lay_mat = lib["meta"].get("layer_materials")
    if lay_mat is not None and "material" in stops:
        smat = stops["material"].astype(str).to_numpy()[src[idx]]
        lm = np.array(lay_mat + [None], object)[np.minimum(layer, len(lay_mat))]
        if np.any(lm != smat):
            bad = sorted({(int(j), str(m)) for j, m in zip(layer[lm != smat], smat[lm != smat])})
            raise ValueError(f"capture library layers are not the stops' layers (layer, stop material): {bad[:5]}")
    p = p_pulse(lib)
    if np.any(layer >= len(p)) or np.any(np.isnan(p[np.minimum(layer, len(p) - 1)])):
        bad = sorted(set(layer[(layer >= len(p)) | np.isnan(p[np.minimum(layer, len(p) - 1)])].tolist()))
        raise ValueError(f"capture library has no captures in layers {bad}")
    u = rng.random(len(idx), dtype=dt)
    hit = u < p[layer].astype(dt)
    k = idx[hit]
    o, e = np.zeros(len(k)), np.zeros(len(k))
    olay = np.asarray(lib["offset_layer"], np.int64)
    for j in np.unique(layer[hit]):
        pool = np.flatnonzero(olay == j)
        if not len(pool):
            raise ValueError(f"capture library has pulses but no offsets in layer {j}")
        w = np.flatnonzero(layer[hit] == j)
        pick = pool[rng.integers(0, len(pool), len(w))]
        o[w], e[w] = lib["offsets_ns"][pick], lib["offset_edep"][pick]
    out.loc[k, "pulse"] = True
    out.loc[k, "pulse_edep"] = e
    out.loc[k, "capture_pulse"] = True
    tagged = pd.array(out.loc[k, "tagged"], dtype="boolean").fillna(False).to_numpy(bool)
    t_tag = out.loc[k, "t_tag"].to_numpy(float)
    delay = (out.loc[k, "t"].to_numpy(float) + out.loc[k, "decay_dt"].to_numpy(float) + o - t_tag)
    out.loc[k, "pulse_delay_ns"] = np.where(tagged & np.isfinite(t_tag), delay, np.nan)
    return out


def library_path_info(path):
    with open(path, "rb") as fh:
        return dict(path=os.path.abspath(path), sha256=hashlib.sha256(fh.read()).hexdigest())
