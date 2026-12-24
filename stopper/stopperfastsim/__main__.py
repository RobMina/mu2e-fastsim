"""python -m stopperfastsim: W11 (cosmic-muon stopper) command line.

  stops     S0-S2 for a stopper spec: CRY events -> stop points -> decay or capture; writes the stops table
            (parquet) and a JSON summary (counts, stops per day by material, role and charge, live time, timings).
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


def cmd_stops(a):
    import pandas as pd
    from trkfastsim import geometry as tg
    from trkfastsim.sim import steps as trk_steps
    from . import stops as S
    gdml = _gdml(a)
    geom = tg.from_gdml(gdml)
    spec = G.load_spec(a.spec)
    gap = _gap(a, spec)
    pose = _pose(a, spec)
    stack, z_face = stack_for(spec, gap, pose, a.y, a.x, geom)
    world = trk_steps.load_world(gdml, geom)
    sw = S.StopperWorld(stack)
    rng = np.random.default_rng([int(a.seed), 7])
    tables, total = [], None
    t_start = time.perf_counter()
    with S.cosmic_source(gdml, a.seed, a.min_ke) as src:
        done = 0
        while done < a.events:
            n = min(a.batch, a.events - done)
            st, c = S.run_batch(src, stack, geom, world, rng, n, sw=sw, first_event=done + 1, step_mm=a.step,
                                pad=a.pad)
            if len(st):
                tables.append(st)
            if total is None:
                total = {k: v for k, v in c.items() if k != "seconds"}
                total["seconds"] = dict(c["seconds"])
            else:
                for k, v in c.items():
                    if k == "seconds":
                        for kk, vv in v.items():
                            total["seconds"][kk] += vv
                    else:
                        total[k] += v
            done += n
            print(f"# {done:,} events, {sum(len(t) for t in tables):,} stops, {total['live_seconds']:.1f} s live, "
                  f"{time.perf_counter() - t_start:.0f} s wall", flush=True)
    stops = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    summary = summarise(stops, total)
    summary.update(spec=spec.get("name", ""), gap_mm=gap, tilt_deg=pose.tilt_deg,
                   yaw_deg=pose.yaw_deg, y_mm=a.y, x_mm=a.x, z_first_straw_plane_mm=z_face, centre_mm=list(stack.pose.centre),
                   min_ke_mev=a.min_ke, step_mm=a.step, pad_mm=a.pad, seed=a.seed, wall_seconds=time.perf_counter() - t_start,
                   s1_muons_per_second=total["preselected"] / max(total["seconds"]["s1"], 1e-9))
    if a.stops_out:                                   # written even when empty, for the steps that read it
        stops.to_parquet(a.stops_out)
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("events", "live_seconds", "stops_per_day", "stopped_air", "wall_seconds")
                      if k in summary}, default=float))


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
    p.add_argument("--events", type=int, required=True, help="accepted CRY events")
    p.add_argument("--batch", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--min-ke", type=float, default=0.0, help="CRY kinetic-energy cut [MeV] (default none)")
    p.add_argument("--step", type=float, default=2.0, help="step in the stopper [mm]")
    p.add_argument("--pad", type=float, default=1000.0, help="pre-selection pad around the stopper [mm]")
    p.add_argument("--gdml")
    p.add_argument("--out", required=True, help="JSON summary")
    p.add_argument("--stops-out", help="parquet stops table")
    p.set_defaults(fn=cmd_stops)
    g = sub.add_parser("geometry", help="print a stopper spec")
    g.add_argument("--spec", required=True, help="stopper spec (JSON)")
    g.add_argument("--tilt", type=float, default=None, help="deg (default: the spec's pose, else 90 = upright)")
    g.add_argument("--yaw", type=float, default=None, help="deg (default: the spec's pose, else 0)")
    g.set_defaults(fn=cmd_geometry)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
