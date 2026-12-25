"""python -m stopperfastsim: W11 (cosmic-muon stopper) command line.

  stops     S0-S2 for a stopper spec: CRY events -> stop points -> decay or capture; writes the stops table
            (parquet) and a JSON summary (counts, stops per day by material, role and charge, live time, timings).
  multi     S0-S2 for several stoppers on one CRY sample (a JSON plan of stacks); per stack the stops table, a JSON
            summary and, with --record, every muon entering the stack and its path in each box (for the stop tag).
  geometry  print a stopper spec's size, layers, box count and masses.

The stopper is a JSON spec (--spec; format in geometry.stack_from_spec). Its optional "gap_mm" is the distance from
its downstream face to the first straw plane, and its optional "pose" gives the tilt and yaw; --gap, --tilt and --yaw
override them (the CLI places the centre itself: --x, --y and the gap).

The GDML is the extracted v04 world (--gdml, or $M2FS_DATA/crv_fastsim/geometry/mu2e_extracted_v04.gdml).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from . import geometry as G

def _gap(a, spec):
    gap = a.gap if a.gap is not None else spec.get("gap_mm")
    if gap is None:
        raise SystemExit("give --gap or a \"gap_mm\" in the spec")
    if float(gap) < 0:
        raise SystemExit(f"gap {gap} mm < 0 would put the stopper inside the tracker")
    return float(gap)


def _pose(a, spec):
    """Tilt and yaw: --tilt / --yaw, else the spec's pose, else upright (90 deg) and no yaw."""
    sp = spec.get("pose", {})
    tilt = a.tilt if a.tilt is not None else float(sp.get("tilt_deg", G.Pose().tilt_deg))
    yaw = a.yaw if a.yaw is not None else float(sp.get("yaw_deg", G.Pose().yaw_deg))
    return G.Pose(tilt_deg=tilt, yaw_deg=yaw)


def stack_for(spec, gap, pose, y, x, geom):
    from trkfastsim import crossings
    s = G.stack_from_spec(spec, pose)
    z_face = float(crossings.panel_boxes(geom)[0][:, 2].min())
    return G.in_front_of(s, z_face, gap, y=y, x=x), z_face


def _gdml(a):
    if a.gdml:
        return a.gdml
    from trkfastsim.sim import run as trk_run
    return trk_run.default_gdml()


def summarise(stops, counts):
    live = counts["live_seconds"]
    per_day = 86400.0 / live if live > 0 else float("nan")
    out = dict(counts)
    out["stops_per_day"] = len(stops) * per_day
    if len(stops):
        for col in ("material", "role", "charge"):
            out[f"per_day_by_{col}"] = {str(k): float(v) * per_day for k, v in stops.groupby(col).size().items()}
        e = stops.e_pdg.to_numpy() != 0
        out["decay_electrons_per_stop"] = float(e.mean())
        out["mu_plus_fraction"] = float((stops.charge.to_numpy() > 0).mean())
    return out


class _Totals:
    """Sum of run_batch counts over batches (timings summed per stage)."""

    def __init__(self):
        self.total = None

    def add(self, c):
        if self.total is None:
            self.total = {k: v for k, v in c.items() if k != "seconds"}
            self.total["seconds"] = dict(c["seconds"])
            return
        for k, v in c.items():
            if k == "seconds":
                for kk, vv in v.items():
                    self.total["seconds"][kk] = self.total["seconds"].get(kk, 0.0) + vv
            else:
                self.total[k] += v


def cmd_stops(a):
    import pandas as pd
    from trkfastsim import geometry as tg
    from trkfastsim.sim import steps as trk_steps
    from . import stops as S
    if a.pad is None:
        a.pad = S.PAD_MM
    gdml = _gdml(a)
    geom = tg.from_gdml(gdml)
    spec = G.load_spec(a.spec)
    gap = _gap(a, spec)
    pose = _pose(a, spec)
    stack, z_face = stack_for(spec, gap, pose, a.y, a.x, geom)
    world = trk_steps.load_world(gdml, geom)
    sw = S.StopperWorld(stack)
    rng = np.random.default_rng([int(a.seed), 7])
    tables, tot = [], _Totals()
    t_start = time.perf_counter()
    with S.cosmic_source(gdml, a.seed, a.min_ke, gen=a.gen) as src:
        done = 0
        while done < a.events:
            n = min(a.batch, a.events - done)
            st, c = S.run_batch(src, stack, geom, world, rng, n, sw=sw, first_event=done + 1, step_mm=a.step,
                                pad=a.pad)
            if len(st):
                tables.append(st)
            tot.add(c)
            done += n
            print(f"# {done:,} events, {sum(len(t) for t in tables):,} stops, {tot.total['live_seconds']:.1f} s live, "
                  f"{time.perf_counter() - t_start:.0f} s wall", flush=True)
    total = tot.total
    stops = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    summary = summarise(stops, total)
    summary.update(spec=spec.get("name", ""), gap_mm=gap, tilt_deg=pose.tilt_deg,
                   yaw_deg=pose.yaw_deg, y_mm=a.y, x_mm=a.x, z_first_straw_plane_mm=z_face, centre_mm=list(stack.pose.centre),
                   generator=a.gen, min_ke_mev=a.min_ke, step_mm=a.step, pad_mm=a.pad, seed=a.seed, wall_seconds=time.perf_counter() - t_start,
                   s1_muons_per_second=total["preselected"] / max(total["seconds"]["s1"], 1e-9))
    if a.stops_out:                                   # written even when empty, for the steps that read it
        stops.to_parquet(a.stops_out)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("events", "live_seconds", "stops_per_day", "stopped_air", "wall_seconds")
                      if k in summary}, default=float))


def load_plan(path):
    """A multi-stack plan: {"stacks": [{"name": str, "spec": path (relative to the plan's folder), "gap_mm": mm,
    "tilt_deg": deg, "yaw_deg": deg, "x_mm": mm, "y_mm": mm}, ...]}. gap, tilt and yaw default to the spec's (as for
    `stops`); x_mm and y_mm to the detector axis (-3904, 0). Names must be unique (they name the output files)."""
    with open(path) as f:
        plan = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    out = []
    for e in plan["stacks"]:
        spec = G.load_spec(e["spec"] if os.path.isabs(e["spec"]) else os.path.join(base, e["spec"]))
        ns = argparse.Namespace(gap=e.get("gap_mm"), tilt=e.get("tilt_deg"), yaw=e.get("yaw_deg"))
        out.append({"name": str(e["name"]), "spec": spec, "gap": _gap(ns, spec), "pose": _pose(ns, spec),
                    "x": float(e.get("x_mm", -3904.0)), "y": float(e.get("y_mm", 0.0))})
    names = [e["name"] for e in out]
    if len(set(names)) != len(names) or not names:
        raise SystemExit(f"plan needs at least one stack and unique names: {names}")
    return out


def cmd_multi(a):
    import pandas as pd
    from trkfastsim import geometry as tg
    from trkfastsim.sim import steps as trk_steps
    from . import stops as S
    if a.pad is None:
        a.pad = S.PAD_MM
    gdml = _gdml(a)
    geom = tg.from_gdml(gdml)
    plan = load_plan(a.plan)
    stacks, faces = zip(*(stack_for(e["spec"], e["gap"], e["pose"], e["y"], e["x"], geom) for e in plan))
    sws = [S.StopperWorld(s) for s in stacks]
    world = trk_steps.load_world(gdml, geom)
    rng = np.random.default_rng([int(a.seed), 11])
    os.makedirs(a.outdir, exist_ok=True)
    keep = [{"stops": [], "entered": [], "crossings": []} for _ in plan]
    tots = [_Totals() for _ in plan]
    t_start = time.perf_counter()
    with S.cosmic_source(gdml, a.seed, a.min_ke, gen=a.gen) as src:
        done = 0
        while done < a.events:
            n = min(a.batch, a.events - done)
            res = S.run_batch_multi(src, list(stacks), geom, world, rng, n, sws=sws, first_event=done + 1,
                                    subrun=a.subrun, record=a.record, step_mm=a.step, pad=a.pad)
            for k, r in enumerate(res):
                for name, tab in zip(("stops", "entered", "crossings"), (r[0],) + tuple(r[2:])):
                    if len(tab):
                        keep[k][name].append(tab)
                tots[k].add(r[1])
            done += n
            print(f"# {done:,} events, stops " + ", ".join(f"{e['name']} {sum(len(t) for t in kk['stops']):,}"
                                                         for e, kk in zip(plan, keep))
                  + f", {tots[0].total['live_seconds']:.1f} s live, {time.perf_counter() - t_start:.0f} s wall",
                  flush=True)
    wall = time.perf_counter() - t_start
    for e, stack, z_face, kk, tot in zip(plan, stacks, faces, keep, tots):
        tabs = {name: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for name, v in kk.items()}
        summary = summarise(tabs["stops"], tot.total)
        summary.update(name=e["name"], spec=e["spec"].get("name", ""), gap_mm=e["gap"], tilt_deg=e["pose"].tilt_deg,
                       yaw_deg=e["pose"].yaw_deg, y_mm=e["y"], x_mm=e["x"], z_first_straw_plane_mm=z_face,
                       centre_mm=list(stack.pose.centre), generator=a.gen, min_ke_mev=a.min_ke, step_mm=a.step, pad_mm=a.pad,
                       seed=a.seed, subrun=a.subrun, stacks_in_run=len(plan),
                       wall_seconds=wall)
        for name, tab in tabs.items():
            if len(tab):
                tab.to_parquet(os.path.join(a.outdir, f"{e['name']}_{name}.parquet"))
        with open(os.path.join(a.outdir, f"{e['name']}.json"), "w") as f:
            json.dump(summary, f, indent=1, default=float)
    print(json.dumps({"events": a.events, "live_seconds": tots[0].total["live_seconds"], "wall_seconds": wall,
                      "stops_per_day": {e["name"]: summarise(pd.concat(kk["stops"]) if kk["stops"] else pd.DataFrame(),
                                                             t.total)["stops_per_day"]
                                        for e, kk, t in zip(plan, keep, tots)}}, default=float))


def cmd_geometry(a):
    from mu2efastsim import materials
    spec = G.load_spec(a.spec)
    s = G.stack_from_spec(spec, _pose(a, spec))
    lo, hi, mat, row, lay, role = s.boxes()
    print(f"{s.name}: {s.rows} rows, pitch {s.row_pitch} mm, thickness {s.thickness:.2f} mm, height {s.height:.1f} mm,"
          f" length {s.length:.1f} mm, {len(mat)} boxes")
    for j, l in enumerate(s.layers):
        print(f"  layer {j}: {l.material:15s} {l.thickness:7.3f} mm  {l.role}")
    dens = {m: materials.get(m).rho for m in set(mat)}
    print("  mass [kg]: " + ", ".join(f"{m} {v:.1f}" for m, v in s.material_mass_kg(dens).items()))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stopperfastsim", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stops", help="S0-S2: CRY -> stop points -> decay or capture")
    p.add_argument("--spec", required=True, help="stopper spec (JSON, see geometry.stack_from_spec)")
    p.add_argument("--gap", type=float, default=None, help="mm from the downstream face to the first straw plane")
    p.add_argument("--tilt", type=float, default=None, help="deg (default: the spec's pose, else 90 = upright)")
    p.add_argument("--yaw", type=float, default=None, help="deg (default: the spec's pose, else 0)")
    p.add_argument("--y", type=float, default=0.0, help="stack centre height [mm, Mu2e frame]")
    p.add_argument("--x", type=float, default=-3904.0, help="stack centre x [mm, Mu2e frame; default the axis]")
    p.add_argument("--events", type=int, required=True, help="accepted events (CRY events, or muons with --gen cosmicmu)")
    p.add_argument("--batch", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--min-ke", type=float, default=0.0, help="CRY kinetic-energy cut [MeV] (default none)")
    p.add_argument("--gen", choices=("cry", "cosmicmu"), default="cry",
                   help="S0 source: cry (default) or cosmicmu (EcoMug single muons; needs --min-ke > 0)")
    p.add_argument("--step", type=float, default=2.0, help="step in the stopper [mm]")
    p.add_argument("--pad", type=float, default=None,
                   help="pre-selection pad around the stopper [mm] (default stops.PAD_MM, 3000)")
    p.add_argument("--gdml")
    p.add_argument("--out", required=True, help="JSON summary")
    p.add_argument("--stops-out", help="parquet stops table")
    p.set_defaults(fn=cmd_stops)
    m = sub.add_parser("multi", help="S0-S2 for several stoppers on one CRY sample")
    m.add_argument("--plan", required=True, help="JSON plan of stacks (see load_plan)")
    m.add_argument("--events", type=int, required=True, help="accepted events (CRY events, or muons with --gen cosmicmu)")
    m.add_argument("--batch", type=int, default=200_000)
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--subrun", type=int, default=1, help="CRY subrun (one per job keeps event keys unique)")
    m.add_argument("--min-ke", type=float, default=0.0, help="CRY kinetic-energy cut [MeV] (default none)")
    m.add_argument("--gen", choices=("cry", "cosmicmu"), default="cry",
                   help="S0 source: cry (default) or cosmicmu (EcoMug single muons; needs --min-ke > 0)")
    m.add_argument("--step", type=float, default=2.0, help="step in the stopper [mm]")
    m.add_argument("--pad", type=float, default=None,
                   help="pre-selection pad around each stopper [mm] (default stops.PAD_MM, 3000)")
    m.add_argument("--record", action="store_true", help="also write the entered muons and their box crossings")
    m.add_argument("--gdml")
    m.add_argument("--outdir", required=True, help="folder for <name>.json and <name>_{stops,entered,crossings}"
                                                    ".parquet")
    m.set_defaults(fn=cmd_multi)
    g = sub.add_parser("geometry", help="print a stopper spec")
    g.add_argument("--spec", required=True, help="stopper spec (JSON)")
    g.add_argument("--tilt", type=float, default=None, help="deg (default: the spec's pose, else 90 = upright)")
    g.add_argument("--yaw", type=float, default=None, help="deg (default: the spec's pose, else 0)")
    g.set_defaults(fn=cmd_geometry)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
