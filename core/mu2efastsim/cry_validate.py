"""Inspect native CRY software provenance and the stock gen-table schema on a compute node."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import uproot

from .cry_native import CrySource
from .cry_receipts import EXTRACTED_V04_GDML_SHA256


def inspect(reference, gdml):
    with uproot.open(reference) as f:
        report = {"trees": f.classnames(recursive=True)}
        gen = f["dump/gen"].arrays(library="pd")
        report["gen_columns"] = list(gen.columns)
        report["gen_head"] = gen.head(8).to_dict(orient="list")
        report["gen_minmax"] = {k: [float(gen[k].min()), float(gen[k].max())]
                                 for k in ("x", "y", "z", "t", "idx", "genid") if k in gen}
        report["reference_subruns"] = f["dump/subruns"].arrays(library="pd").to_dict(orient="list")
        report["reference_events"] = gen[["run", "subrun", "event"]].drop_duplicates().shape[0]
    root = ET.parse(gdml).getroot()
    world = root.find("setup/world").get("ref")
    vols = {v.get("name"): v for v in root.find("structure").findall("volume")}
    report["gdml_world"] = ET.tostring(vols[world], encoding="unicode")[:2000]
    solid = vols[world].find("solidref").get("ref")
    solids = {s.get("name"): s for s in root.find("solids")}
    report["gdml_world_solid"] = [ET.tostring(solids[solid], encoding="unicode")]
    for pv in vols[world].findall("physvol"):
        if pv.get("name", "").startswith(("worldDirtBottom", "HallAir")):
            v = vols[pv.find("volumeref").get("ref")]
            report[pv.get("name")] = {"position": ET.tostring(pv.find("position"), encoding="unicode"),
                                       "solid": ET.tostring(solids[v.find("solidref").get("ref")], encoding="unicode")}
    report["gdml_sha256"] = hashlib.sha256(Path(gdml).read_bytes()).hexdigest()
    start = time.perf_counter()
    with CrySource(seed=1234567) as source:
        report["init_s"] = time.perf_counter() - start
        start = time.perf_counter()
        batch = source.next_showers(10000)
    report["raw_generation_s"] = time.perf_counter() - start
    report["raw_showers"] = len(batch.cumulative_seconds)
    report["raw_particles"] = len(batch.particles)
    report["raw_live_seconds"] = batch.live_seconds
    report["image_version"] = Path("/opt/cry/VERSION").read_text()
    report["image_build_sha256"] = Path("/opt/cry/BUILD.sha256").read_text()
    report["shim_bytes"] = Path("/opt/cry/lib/libmu2ecry.so").stat().st_size
    return report


def _world_edges(config):
    """World-plane position bins: the extracted ranges (5 km bins), else the config's world box in 61/50/62 bins."""
    if config.geometry_sha256 == EXTRACTED_V04_GDML_SHA256:
        return {"x": np.linspace(-155000, 150000, 62), "y": np.linspace(-5000, 20000, 51),
                "z": np.linspace(-130000, 180000, 63)}
    lo, hi = config.world_min_mm, config.world_max_mm
    return {a: np.linspace(lo[j], hi[j], n) for j, (a, n) in enumerate(zip("xyz", (62, 51, 63)))}


def _summarise(gen, live, config):
    from .cosmic_cry import MASS, highest_intersection
    momentum = gen[["px", "py", "pz"]].to_numpy()
    target, hit = highest_intersection(gen[["x", "y", "z"]].to_numpy(), momentum,
                                       config.target_min_mm, config.target_max_mm)
    if not np.all(hit):
        raise ValueError("reference primary misses configured target box")
    gen = gen.copy()
    for j, a in enumerate("xyz"):
        gen["target_" + a] = target[:, j]
    key = ["run", "subrun", "event"]
    counts = gen.groupby(key, sort=False).size().to_numpy()
    n = len(counts)
    mu = gen[gen.pdg.abs() == 13]
    mus = mu.groupby(key, sort=False).size().to_numpy()
    result = {"accepted_per_s": n / live, "live_per_event_us": live / n * 1e6,
              "multiprimary_fraction": float(np.mean(counts > 1)),
              "multimuon_fraction": float(np.sum(mus > 1) / n),
              "mean_multiplicity": len(gen) / n, "shard_max_multiplicity": int(counts.max())}
    pdg_keys = (11, -11, 13, -13, 22, 2112, 2212, 211, -211, 321, -321)
    hist = {}
    for pdg in pdg_keys:
        rows = gen[gen.pdg == pdg]
        label = str(pdg)
        result[f"rate_pdg_{label}"] = len(rows) / live
        if not len(rows):
            continue
        kinetic = rows.e.to_numpy() - MASS[abs(pdg)]
        p = np.sqrt(np.maximum(rows.e.to_numpy()**2 - MASS[abs(pdg)]**2, 0))
        arrays = {"ke": (kinetic, np.geomspace(50, 200000, 45)),
                  "coszenith": (-rows.py.to_numpy() / np.maximum(p, 1e-30), np.linspace(-1, 1, 41)),
                  "azimuth": (np.arctan2(rows.pz.to_numpy(), rows.px.to_numpy()), np.linspace(-np.pi, np.pi, 41)),
                  **{a: (rows[a].to_numpy(), e) for a, e in _world_edges(config).items()},
                  "t": (rows.t.to_numpy(), np.linspace(0, 100005, 51)),
                  **{"target_"+a: (rows["target_"+a].to_numpy(),
                                   np.linspace(config.target_min_mm[j], config.target_max_mm[j], 41))
                     for j, a in enumerate("xyz")}}
        for name, (values, edges) in arrays.items():
            h = np.histogram(values, np.r_[-np.inf, edges, np.inf])[0]
            hist[f"{label}:{name}"] = {"edges": edges.tolist(), "counts_per_event": (h / n).tolist()}
    hist["multiplicity"] = {"edges": list(range(1, 10)),
                             "counts_per_event": (np.bincount(np.minimum(counts, 9), minlength=10)[1:] / n).tolist()}
    if np.any(counts > 1):
        extent = gen.groupby(key, sort=False).agg(xlo=("target_x", "min"), xhi=("target_x", "max"),
                                                 zlo=("target_z", "min"), zhi=("target_z", "max"),
                                                 tlo=("t", "min"), thi=("t", "max"), n=("idx", "size"))
        extent = extent[extent.n > 1]
        spread = np.hypot(extent.xhi - extent.xlo, extent.zhi - extent.zlo) / 1000
        result["multi_lateral_median_m"] = float(np.median(spread))
        result["multi_lateral_p90_m"] = float(np.quantile(spread, .9))
        result["multi_dt_max_ns"] = float((extent.thi - extent.tlo).max())
        multi = gen[gen.duplicated(key, keep=False)]
        pairs = multi.merge(multi, on=key, suffixes=("_a", "_b"))
        pairs = pairs[pairs.idx_a < pairs.idx_b]
        for plane in ("world", "target"):
            prefix = "target_" if plane == "target" else ""
            distance = np.hypot(pairs[prefix+"x_a"]-pairs[prefix+"x_b"],
                                 pairs[prefix+"z_a"]-pairs[prefix+"z_b"])/1000
            result[f"multi_pair_{plane}_xz_median_m"] = float(np.median(distance))
            result[f"multi_pair_{plane}_xz_p90_m"] = float(np.quantile(distance, .9))
            edges = np.linspace(0, 100 if plane == "world" else 25, 51)
            hist[f"multi_pair_{plane}_xz"] = {"edges": edges.tolist(),
                "counts_per_event": (np.histogram(distance, np.r_[-np.inf, edges, np.inf])[0]/n).tolist()}
    return {"events": n, "particles": len(gen), "live_seconds": live, "metrics": result, "histograms": hist}


METHOD = ("Welch t across independent shards; bins require >=20 particles per arm; Bonferroni across all tested bins; "
          "descriptive, no predeclared admission band")


def _statistics(native, stock):
    """(metrics, histograms, spectra) of the generated (native/device) shards against the stock shards, in this
    report's layout, from cryjax.compare: shard-mean ratios (errors None for one shard) and, with two or more shards
    per arm, per-bin Welch tests (bins with >= 20 particles per arm: each shard's count per event times its events,
    summed) with a Bonferroni family over all tested bins. Several generated shards against one stock shard keep the
    spectrum entries (no tested bins, the L1 difference) with difference errors None."""
    from cryjax.compare import compare_metrics, compare_spectra
    metrics = {key: {"native": m["a"], "stock": m["b"], "native_se": m["a_se"], "stock_se": m["b_se"],
                     "ratio": m["ratio"], "ratio_se": m["ratio_se"]}
               for key, m in compare_metrics(native, stock).items()}
    hkeys = sorted(set.intersection(*[set(row["histograms"]) for row in stock + native]))
    # the counts are integers rebuilt from counts per event (float rounding either side): the gate at 19.5 is >= 20
    tests, family = (compare_spectra(native, stock, min_count=19.5, normalized="counts_per_event", size="events")
                     if len(native) > 1 and len(stock) > 1 else (None, None))
    hist, spectra = {}, {}
    for key in hkeys:
        if tests is None:
            mean = {arm: np.array([row["histograms"][key]["counts_per_event"] for row in rows]).mean(axis=0).tolist()
                    for arm, rows in (("native", native), ("stock", stock))}
            hist[key] = {"edges": stock[0]["histograms"][key]["edges"], **mean, "difference_se": None}
            if len(native) > 1:          # one stock shard: no spread, so no tested bins; the shape difference stays
                hist[key].update(tested_bins=[], welch_pvalues=[])
                l1 = float(np.abs(np.array(mean["native"]) - np.array(mean["stock"])).sum())
                spectra[key] = {"tested_bins": 0, "max_abs_t": None, "min_unadjusted_p": None,
                                "per_event_L1_difference": l1, "bonferroni_min_p": None}
            continue
        t = tests[key]
        hist[key] = {"edges": stock[0]["histograms"][key]["edges"], "native": t["a"], "stock": t["b"],
                     "difference_se": t["difference_se"], "tested_bins": t["tested_index"],
                     "welch_pvalues": t["pvalues"]}
        spectra[key] = {"tested_bins": t["tested_bins"], "max_abs_t": t["max_abs_t"],
                        "min_unadjusted_p": t["min_p"], "per_event_L1_difference": t["l1_difference"],
                        "bonferroni_min_p": t["bonferroni_min_p"]}
    if family is not None:
        spectra["family_summary"] = {"tested_bins": family["tested_bins"],
                                     "minimum_bonferroni_p": family["bonferroni_min_p"], "method": METHOD}
    elif len(native) > 1:
        spectra["family_summary"] = {"tested_bins": 0, "minimum_bonferroni_p": None, "method": METHOD}
    return metrics, hist, spectra


def compare(references, gdml, events, seed, native_out=None, native_inputs=None, backend="native", preset="extracted",
            shards=None):
    if backend not in ("native", "device"):
        raise ValueError("unknown CRY validation backend")
    from . import tables
    from .cosmic_cry import PRESETS, CosmicSource
    config = PRESETS[preset](gdml)
    if backend == "device":
        from .cry_device import DeviceCosmicSource
        Source = DeviceCosmicSource
    else:
        Source = CosmicSource
    if native_inputs and len(native_inputs) != len(references):
        raise ValueError("native-input and reference lists must have the same number of shards")
    shards = len(references) if shards is None else shards
    if shards < 1 or (native_inputs and shards != len(references)):
        raise ValueError("shards must be positive and equal the reference count with native inputs")
    native, stock, receipts, elapsed = [], [], [], []
    for path in references:
        g = tables.read(path, "gen")
        sr = tables.read(path, "subruns")
        stock.append(_summarise(g, float(sr.livetime.sum()), config))
    for i in range(shards):
        start = time.perf_counter()
        if native_inputs:
            ng = tables.read(native_inputs[i], "gen")
            ns = tables.read(native_inputs[i], "subruns")
            receipt = {"reused_native_input": native_inputs[i]}
        else:
            with Source(config, seed=seed+i) as source:
                ng, ns, receipt = source.generate(events, subrun=1000+i)
        elapsed.append(time.perf_counter()-start)
        receipt["input_wall_s" if native_inputs else "generation_wall_s_including_init"] = elapsed[-1]
        receipts.append(receipt)
        native.append(_summarise(ng, float(ns.livetime.sum()), config))
        if native_out:
            tables.write(str(Path(native_out) / f"gen.native.{i:04d}.root"), {"gen": ng, "subruns": ns}, as_ttree=True)
    metrics, hist, spectra = _statistics(native, stock)
    return {"backend": backend, "config": preset, "spectra_summary": spectra,
            "error_method": "independent native/stock shard means; sample-SE over shards, no pairing; K=1 errors indeterminate",
            "native_events": sum(x["events"] for x in native), "stock_events": sum(x["events"] for x in stock),
            "native_max_multiplicity": max(x["metrics"]["shard_max_multiplicity"] for x in native),
            "stock_max_multiplicity": max(x["metrics"]["shard_max_multiplicity"] for x in stock),
            "native_input_read_wall_s" if native_inputs else "native_generation_wall_s": elapsed,
            "metrics": metrics, "histograms": hist, "receipts": receipts,
            "reference_files": references, "native_raw": native, "stock_raw": stock}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, nargs="+")
    p.add_argument("--gdml", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--events", type=int)
    p.add_argument("--seed", type=int, default=20261029)
    p.add_argument("--backend", choices=("native", "device"), default="native")
    p.add_argument("--native-out")
    p.add_argument("--native-input", nargs="+")
    p.add_argument("--config", choices=("extracted", "run2"), default="extracted",
                   help="CosmicCRY preset the stock references were generated with (cosmic_cry.PRESETS)")
    p.add_argument("--shards", type=int, help="independent generated shards (default: one per reference shard)")
    a = p.parse_args()
    report = (compare(a.reference, a.gdml, a.events, a.seed, a.native_out, a.native_input, a.backend, a.config,
                      a.shards) if a.events
              else inspect(a.reference[0], a.gdml))
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("histograms", "native_raw", "stock_raw")}, indent=2))


if __name__ == "__main__":
    main()
