"""python -m stopperfastsim: W11 (cosmic-muon stopper) command line.

  stops     S0-S2 for a stopper spec: CRY events -> stop points -> decay or capture; writes the stops table
            (parquet) and a JSON summary (counts, stops per day by material, role and charge, live time, timings).
  multi     S0-S2 for several stoppers on one CRY sample (a JSON plan of stacks); per stack the stops table, a JSON
            summary and, with --record, every muon entering the stack and its path in each box (for the stop tag).
  tagged    merge the recorded stops of one stack over the jobs of a `multi --record` run, with the stop tag (S6)
            applied per job; writes the tagged stops (parquet) and a JSON summary (jobs, events, live time, stops).
  golden    S2-S7 at the tagged stops of `tagged`: decays thrown again at each stop ("each") or at stops drawn from
            one charge ("gun"), then the electron through the stopper, tracker and calorimeter, the reconstruction and
            the golden selection (chain.py); one parquet row per decay and a JSON summary (counts, stage timings).
  golden-calo  S5 and G5 again on a golden run's saved entrants: another calorimeter library, the disks moved
            downstream (--calo-shift-z), the clusters and entrants written out (for a track-cluster match).
  pulses    S2, S3a and the delayed module pulse (tag.delayed_pulses) at the tagged stops of `tagged`, each stop
            thrown --repeat times: one parquet row per decay at a tagged stop (the P3 delay of the first module
            pulse after the tag) and a JSON summary.
  geometry  print a stopper spec's size, layers, box count and masses.
  epm-gun   the particle list and EventGenerator config of the e± calorimeter-library gun (epm_gun.py) at S5's
            disk faces, from a library's geometry, plus a JSON summary (counts per species, disk and face).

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


def _tag_rule(a, spec):
    from . import tag as T
    if a.tag_rule:
        with open(a.tag_rule) as f:
            r = json.load(f)
        veto = r.get("veto", "lowest")
        return T.TagRule(roles=tuple(r["roles"]), threshold_mev=float(r["threshold_mev"]),
                         min_hits=int(r.get("min_hits", 2)), window_ns=float(r.get("window_ns", 20.0)),
                         veto=tuple(veto) if isinstance(veto, list) else veto,
                         bar_width_mm=None if r.get("bar_width_mm") is None else float(r["bar_width_mm"]))
    if "tag" not in spec:
        raise SystemExit("the spec has no \"tag\" block: give --tag-rule")
    return T.rule_from_spec(spec)


def cmd_tagged(a):
    import glob
    import pandas as pd
    from . import stops as S
    from . import tag as T
    e = {x["name"]: x for x in load_plan(a.plan)}.get(a.name)
    if e is None:
        raise SystemExit(f"no stack {a.name!r} in {a.plan}")
    sw = S.StopperWorld(G.stack_from_spec(e["spec"], e["pose"]))     # tag heights: placing the stack only translates
    rule = _tag_rule(a, e["spec"])
    out, jobs, events, live = [], 0, 0, 0.0
    for j in sorted(glob.glob(os.path.join(a.root, "j*"))):
        f = {k: os.path.join(j, f"{a.name}_{k}.parquet") for k in ("stops", "entered", "crossings")}
        js = os.path.join(j, f"{a.name}.json")
        if not os.path.exists(js):
            continue
        with open(js) as fh:
            summ = json.load(fh)
        jobs += 1
        events += int(summ["events"])
        live += float(summ["live_seconds"])
        if not os.path.exists(f["stops"]):
            continue
        if not os.path.exists(f["entered"]):
            raise SystemExit(f"{j}: stops but no {a.name}_entered.parquet: the multi run needs --record")
        st, en = pd.read_parquet(f["stops"]), pd.read_parquet(f["entered"])
        cr = pd.read_parquet(f["crossings"]) if os.path.exists(f["crossings"]) else pd.DataFrame()
        out.append(T.tag_stops(st, T.tag(sw, rule, en, cr)))
    if not jobs:
        raise SystemExit(f"no {a.name}.json under {a.root}/j*")
    stops = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    from mu2efastsim.tables import KEY
    if len(stops) and stops.duplicated(KEY + ["mukey"]).any():
        raise SystemExit("duplicate (run, subrun, event, mukey) across jobs: give each job its own subrun")
    stops.to_parquet(a.out)
    per_day = 86400.0 / live if live > 0 else float("nan")
    n_tag = int(stops["tagged"].eq(True).sum()) if len(stops) else 0
    summary = dict(name=a.name, root=os.path.abspath(a.root), jobs=jobs, events=events, live_seconds=live,
                   stops=len(stops), tagged=n_tag, stops_per_day=len(stops) * per_day, tagged_per_day=n_tag * per_day,
                   tag_rule=dict(roles=list(rule.roles), threshold_mev=rule.threshold_mev, min_hits=rule.min_hits,
                                 window_ns=rule.window_ns,
                                 veto=list(rule.veto) if isinstance(rule.veto, tuple) else rule.veto,
                                 bar_width_mm=rule.bar_width_mm))
    with open(a.summary, "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("jobs", "live_seconds", "stops", "tagged", "stops_per_day")},
                     default=float))


def cmd_golden(a):
    import pandas as pd
    from mu2efastsim.tables import KEY
    from trkfastsim import geometry as tg
    from . import chain as CH
    env_dt = os.environ.get("HEPSIMK_DEVICE_FLOAT")
    if env_dt and env_dt != a.dtype:
        raise SystemExit(f"--dtype {a.dtype} but HEPSIMK_DEVICE_FLOAT={env_dt}: run both stages in one dtype")
    if (a.calo_library is None) != (a.calo_inputs is None):
        raise SystemExit("give both --calo-library and --calo-inputs, or neither (no calo: golden is NA)")
    if a.save_entrants and a.calo_library is None:
        raise SystemExit("--save-entrants needs the calorimeter (--calo-library and --calo-inputs)")
    t_start = time.perf_counter()
    gdml = _gdml(a)
    geom = tg.from_gdml(gdml)
    e = {x["name"]: x for x in load_plan(a.plan)}.get(a.name)
    if e is None:
        raise SystemExit(f"no stack {a.name!r} in {a.plan}")
    stack, _ = stack_for(e["spec"], e["gap"], e["pose"], e["y"], e["x"], geom)
    ch = CH.Chain(stack, geom, *_tracker_conditions(a), *_calo(a), interior=_interior(a, gdml, geom),
                  keep_entrants=a.save_entrants is not None,
                  photons=None if a.photons == "none" else a.photons, photon_e_min=a.photon_e_min)
    t_setup = time.perf_counter() - t_start
    stops = pd.read_parquet(a.stops)
    rng = np.random.default_rng([int(a.seed), int(a.chunk), int(a.first), 13])      # jobs split by --first differ
    picks = CH.sample_stops(stops, a.mode, rng, n=a.decays, charge=a.charge, chunk=a.chunk, first=a.first)
    import jax
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(int(a.seed)), int(a.chunk)), int(a.first))
    rows, tot = CH.run_decays(ch, picks, rng, key, batch=a.batch)
    rows.to_parquet(a.out)
    if a.save_entrants:
        ent = tot.pop("entrants")
        (ent if ent is not None else pd.DataFrame(columns=KEY)).to_parquet(a.save_entrants)
    summary = dict(name=a.name, mode=a.mode, charge=a.charge, decays=len(picks), first=a.first, chunk=a.chunk,
                   seed=a.seed, dtype=a.dtype, stops=os.path.abspath(a.stops), stops_rows=len(stops),
                   window_ns=list(ch.window), gun_window_ns=list(ch.gun_window), offset_ns=ch.offset,
                   interior=not a.no_interior, calo=a.calo_library is not None,
                   calo_library=_abs(a.calo_library), entrants=_abs(a.save_entrants),
                   calo_settings=ch.calo_chain.settings if ch.calo_chain is not None else None,
                   photons=(ch.photons or "none") if ch.calo_chain is not None else None,
                   photon_e_min=ch.photon_e_min if ch.photons and ch.calo_chain is not None else None,
                   counts=tot["counts"], seconds=dict(tot["seconds"], setup=t_setup),
                   wall_seconds=time.perf_counter() - t_start)
    with open(a.summary, "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("name", "mode", "decays", "wall_seconds")} | summary["counts"],
                     default=float))


def _tracker_conditions(a):
    from trkfastsim.digi import digicond
    from trkfastsim.kit.kitpoint import validate_drift
    from trkfastsim.reco import hitreco
    from trkfastsim.reco.cli import _drift_table
    return (digicond.Conditions.load(a.digi_cond), hitreco.load_conditions(a.reco_cond),
            validate_drift(_drift_table(a.drift_source)))


def _abs(path):
    return os.path.abspath(path) if path else None


def cmd_golden_calo(a):
    """S5 and G5 again on a golden run's saved entrants with another calorimeter library (any library: W7's hash
    guard applies to the golden run only; the summary records the library's content hash). The library must place the
    disks where the golden run's library did (calo_entry.check_same_geometry). The saved entrants first go through
    S5's entry rule with this geometry (calo_entry.reclassify), so a run saved before the inner edge ended at the VD
    planes is redone under the current rule. --calo-shift-z moves the disks that far downstream (calo_entry.move_disks:
    exact for the saved lines; lines that missed the saved disks are not saved; the tracker envelope of --gdml must
    end upstream of the disks). --clusters-out and --entrants-out write the S5 clusters (disk-frame x, y) and the
    entrants the clusters were made from."""
    import pandas as pd
    if not a.calo_shift_z >= 0.0:
        raise SystemExit(f"--calo-shift-z {a.calo_shift_z}: the disks can only move downstream (>= 0 mm)")
    env_dt = os.environ.get("HEPSIMK_DEVICE_FLOAT")
    if env_dt and env_dt != a.dtype:
        raise SystemExit(f"--dtype {a.dtype} but HEPSIMK_DEVICE_FLOAT={env_dt}: run both stages in one dtype")
    with open(a.golden_summary) as fh:
        src = json.load(fh)
    if src.get("dtype") != a.dtype:
        raise SystemExit(f"the golden run was {src.get('dtype')}; redo its calorimeter in the same dtype")
    if not src.get("calo") or src.get("entrants") != os.path.abspath(a.entrants):
        raise SystemExit(f"{a.golden_summary} is not the golden run that saved {a.entrants} (--save-entrants)")
    t_start = time.perf_counter()
    rows = pd.read_parquet(a.rows)
    if len(rows) != src.get("decays"):
        raise SystemExit(f"{a.rows} has {len(rows)} rows, the golden run {src.get('decays')} decays")
    import jax                                             # after the guards, which need no JAX
    from . import calo_entry as CE
    from . import chain as CH
    ent = pd.read_parquet(a.entrants)
    geo, cc = _calo(a, any_library=True)
    if src.get("calo_library") and os.path.abspath(src["calo_library"]) != os.path.abspath(a.calo_library):
        from calofastsim.showers import entrants as EN
        CE.check_same_geometry(CE.disk_geometry(EN.load(src["calo_library"])[0]), geo)
    saved = len(ent)
    ent, moved = CE.reclassify(ent, geo, np.random.default_rng([int(a.seed), int(src["chunk"]), int(src["first"]), 6]))
    shifted = {}
    if a.calo_shift_z:
        from trkfastsim import geometry as tg
        from trkfastsim.sim import fieldsteps as fs
        z1 = float(fs.Envelope(tg.from_gdml(_gdml(a))).z1)     # where S3b's lines may start, at most
        try:
            ent, _, shifted = CE.move_disks(ent, geo, a.calo_shift_z, np.random.default_rng(
                [int(a.seed), int(src["chunk"]), int(src["first"]), 7]), start_z_max=z1)
        except ValueError as err:
            raise SystemExit(f"--calo-shift-z: {err}")
    key = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(int(a.seed)),
                                                                   int(src["chunk"])), int(src["first"])), 5)
    clusters, n = CE.clusters(ent, cc, key)                # no entrants: an empty frame, no cluster anywhere
    out, counts = CH.redo_calo(rows, clusters, src["window_ns"], src["gun_window_ns"])
    out.to_parquet(a.out)
    counts.update({f"calo_{k.removeprefix('calo_')}": int(v) for k, v in n.items()})
    counts.update({f"s5_entrants_{k}": int(v) for k, v in moved.items()})
    counts.update({f"s5_shift_{k}": int(v) for k, v in shifted.items()})
    if a.clusters_out:
        clusters.to_parquet(a.clusters_out)
    if a.entrants_out:
        ent.to_parquet(a.entrants_out)
    summary = dict(golden_summary=_abs(a.golden_summary), rows=_abs(a.rows), entrants=_abs(a.entrants),
                   entrant_rows=saved, decays=len(out), calo_library=_abs(a.calo_library),
                   calo_library_hash=cc.library_hash, calo_settings=cc.settings,
                   calo_shift_z_mm=float(a.calo_shift_z),
                   clusters_out=_abs(a.clusters_out), entrants_out=_abs(a.entrants_out),
                   dtype=a.dtype, seed=a.seed, window_ns=src["window_ns"],
                   gun_window_ns=src["gun_window_ns"], counts=counts,
                   wall_seconds=time.perf_counter() - t_start)
    with open(a.summary, "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(json.dumps(counts))


PULSE_COLS = ["src_row", "charge", "material", "role", "t", "tagged", "t_tag", "decay_dt", "e_pdg", "e_T", "cap_Z",
              "pulse_edep", "pulse", "pulse_delay_ns"]


def _stock_args(p):
    p.add_argument("--stock-readout", metavar="LOOKUP_DIR",
                   help="the delayed module pulse from the stock CRV readout (stockreadout: crvfastsim, R3 counters) "
                        "with LookupTable_1045_1 and photonMap.root from LOOKUP_DIR")
    p.add_argument("--stock-pulse", choices=("pulse", "coinc"), default="pulse",
                   help="stock readout: the module pulse is the first reco pulse (default) or coincidence cluster")
    p.add_argument("--offline-model", default="v13_52_00", help="stock readout: crvfastsim stock model")
    p.add_argument("--readout-seed", type=int, default=1, help="stock readout: seed stream")


def _stock_readout(a, sw, rule):
    if not getattr(a, "stock_readout", None):
        return None
    from . import stockreadout as SR
    return SR.make(sw, rule, lookup_dir=a.stock_readout, offline_model=a.offline_model)


STOCK_COLS = ["ecut_pulse", "ecut_pulse_delay_ns", "stock_pulse_delay_ns", "stock_pulse_pe", "stock_coinc",
              "stock_coinc_delay_ns", "stock_n_pulses"]


def _stock_columns(p, res, reading):
    """With the stock readout: the energy-cut pulse kept as ecut_*, the stock module pulse (`reading`: "pulse" or
    "coinc") in pulse / pulse_delay_ns (the decay's delay plus the readout's), both readings' columns alongside."""
    import pandas as pd
    tagged = (pd.array(p["tagged"], dtype="boolean").fillna(False).to_numpy(bool)
              & np.isfinite(p["t_tag"].to_numpy(float)))
    base = p["t"].to_numpy(float) + p["decay_dt"].to_numpy(float) - p["t_tag"].to_numpy(float)
    r = res.set_index("stop").reindex(np.arange(len(p)))
    p["ecut_pulse"], p["ecut_pulse_delay_ns"] = p["pulse"], p["pulse_delay_ns"]
    sp, sc = r["pulse"].fillna(False).to_numpy(bool), r["coinc"].fillna(False).to_numpy(bool)
    p["stock_pulse_delay_ns"] = np.where(sp & tagged, base + r["pulse_dt_ns"].to_numpy(float), np.nan)
    p["stock_pulse_pe"] = r["pulse_pe"].to_numpy(float)
    p["stock_coinc"] = sc
    p["stock_coinc_delay_ns"] = np.where(sc & tagged, base + r["coinc_dt_ns"].to_numpy(float), np.nan)
    p["stock_n_pulses"] = r["n_pulses"].fillna(0).to_numpy(np.int64)
    p["pulse"] = sp if reading == "pulse" else sc
    p["pulse_delay_ns"] = p["stock_pulse_delay_ns"] if reading == "pulse" else p["stock_coinc_delay_ns"]
    return p


def cmd_pulses(a):
    """S2 (decays thrown again), S3a and the delayed module pulse (tag.delayed_pulses) at the tagged stops of
    `tagged`: every tagged stop of rows [first, first + n) thrown `repeat` times (decays given a stop are independent;
    the repeats share the stop, so errors on stop properties such as the charge ratio are clustered by src_row). The
    counters are the tag rule's (--tag-rule or the spec's). Events: GUN_RUN, chunk * 1000 + repeat, row + 1."""
    import pandas as pd
    from mu2efastsim.tables import KEY
    from trkfastsim import geometry as tg
    from . import chain as CH
    from . import electrons as EL
    from . import stops as S
    from . import tag as T
    if not 1 <= a.repeat < 1000:
        raise SystemExit(f"--repeat {a.repeat}: 1 to 999")
    if a.batch < 1:
        raise SystemExit(f"--batch {a.batch}: at least 1")
    t_start = time.perf_counter()
    e = {x["name"]: x for x in load_plan(a.plan)}.get(a.name)
    if e is None:
        raise SystemExit(f"no stack {a.name!r} in {a.plan}")
    stack, _ = stack_for(e["spec"], e["gap"], e["pose"], e["y"], e["x"], tg.from_gdml(_gdml(a)))
    rule = _tag_rule(a, e["spec"])
    sw, ew = S.StopperWorld(stack), EL.ElectronWorld(stack)
    stops = pd.read_parquet(a.stops)
    rng = np.random.default_rng([int(a.seed), int(a.chunk), int(a.first), 17])
    ro = _stock_readout(a, sw, rule)
    rrng = np.random.default_rng([int(a.readout_seed), int(a.chunk), int(a.first), 29])
    cols = PULSE_COLS + (STOCK_COLS if ro is not None else [])
    out, counts = [], dict(decays=0, electrons=0, pulses=0)
    for r in range(int(a.repeat)):
        picks = CH.sample_stops(stops, "each", rng, n=a.n, chunk=int(a.chunk) * 1000 + r, first=a.first)
        picks = picks[picks["tagged"].to_numpy(bool)].reset_index(drop=True)
        for i in range(0, len(picks), int(a.batch)):
            d = S.at_rest(picks.iloc[i:i + int(a.batch)].reset_index(drop=True), rng)
            el, _, res = EL.leave_stopper(d, ew, rng, segments=True)
            dep = (T.electron_counter_deposits(sw, rule, res, el["stop"].to_numpy(), locate=ew.world.locate)
                   if res is not None
                   else pd.DataFrame(columns=["stop", "cid", "role", "edep"]))
            p = T.delayed_pulses(d, dep, rule)
            if ro is not None:
                from . import readout as RO
                from . import stockreadout as SR
                st = (RO.electron_steps(sw, rule, res, el["stop"].to_numpy(), el["pdg"].to_numpy(),
                                        locate=ew.world.locate)
                      if res is not None else pd.DataFrame(columns=RO.STEP_COLS))
                p = _stock_columns(p, SR.module_pulses(st, ro, rrng, stops=np.arange(len(p))), a.stock_pulse)
            counts["decays"] += len(p)
            counts["electrons"] += len(el)
            counts["pulses"] += int(p["pulse"].sum())
            out.append(p[KEY + cols])
    rows = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=KEY + cols)
    rows.to_parquet(a.out)
    summary = dict(name=a.name, stops=os.path.abspath(a.stops), stops_rows=len(stops), first=a.first, n=a.n,
                   repeat=a.repeat, chunk=a.chunk, seed=a.seed,
                   tag_rule=dict(roles=list(rule.roles), threshold_mev=rule.threshold_mev,
                                 bar_width_mm=rule.bar_width_mm),
                   stock_readout=(dict(lookup_dir=os.path.abspath(a.stock_readout), pulse=a.stock_pulse,
                                       offline_model=a.offline_model, readout_seed=a.readout_seed)
                                  if ro is not None else None),
                   counts=counts, wall_seconds=time.perf_counter() - t_start)
    with open(a.summary, "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(json.dumps(counts))


def _calo(a, any_library=False):
    if a.calo_library is None:
        return None, None
    from calofastsim.showers import entrants as EN
    from calofastsim.w7_arm import response
    from . import calo_entry as CE
    library, _ = EN.load(a.calo_library)
    return CE.disk_geometry(library), CE.make_calo_chain(library, response(a.calo_inputs, a.dtype), dtype=a.dtype,
                                                         any_library=any_library)


def _interior(a, gdml, geom):
    if a.no_interior:
        return None
    from trkfastsim.sim import steps as trk_steps
    return trk_steps.TrackerInterior(gdml, geom)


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


def cmd_epm_gun(a):
    from calofastsim.showers import entrants as EN
    from . import calo_entry as CE
    from . import epm_gun as EG
    library, _ = EN.load(a.calo_library)
    geo = CE.disk_geometry(library, shift="extracted")   # the frame of calo/fcl/epm_gun_library.fcl
    g = EG.draw(geo, a.events, np.random.default_rng([int(a.seed), 11]), t_range=(a.t_min, a.t_max),
                inner_fraction=a.inner_fraction, cos_min=a.cos_min, lead_mm=a.lead_mm,
                photon_fraction=a.photon_fraction)
    EG.write_list(g, a.out_list, first_event=a.first_event)
    with open(a.genconfig, "w") as fh:
        fh.write(EG.genconfig(os.path.abspath(a.out_list)))
    summary = dict(EG.summary(g), calo_library=os.path.abspath(a.calo_library), detector="extracted", seed=a.seed,
                   first_event=a.first_event, list=os.path.abspath(a.out_list), lead_mm=a.lead_mm,
                   photon_fraction=a.photon_fraction,
                   disk_origin=geo.origin.tolist())
    with open(a.summary, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "disk_origin"}))


def _placed_stack(a):
    from trkfastsim import geometry as tg
    e = {x["name"]: x for x in load_plan(a.plan)}.get(a.name)
    if e is None:
        raise SystemExit(f"no stack {a.name!r} in {a.plan}")
    stack, _ = stack_for(e["spec"], e["gap"], e["pose"], e["y"], e["x"], tg.from_gdml(_gdml(a)))
    return stack, _tag_rule(a, e["spec"])


def _positive_int(text):
    v = int(text)
    if v < 1:
        raise argparse.ArgumentTypeError(f"{text}: must be >= 1")
    return v


def cmd_capture_gun(a):
    """mu- at rest at tagged stops for stopper/g4/mucap (capture.write_g4_inputs)."""
    import pandas as pd
    from . import capture as CP
    stack, rule = _placed_stack(a)
    n = {}
    for item in a.n:
        m, _, k = item.partition("=")
        if not m or not k.isdigit() or int(k) < 1:
            raise SystemExit(f"--n {item!r}: MATERIAL=N with N >= 1")
        if m in n:
            raise SystemExit(f"--n: {m} given twice")
        n[m] = int(k)
    stops = pd.read_parquet(a.stops)
    gun = CP.draw_gun(stops, n, np.random.default_rng([int(a.seed), int(a.task), 29]))
    CP.write_g4_inputs(stack, rule, gun, a.out_base)
    summary = dict(name=a.name, stops=os.path.abspath(a.stops), n=n, seed=a.seed, task=a.task, events=len(gun),
                   layers=gun["layer"].value_counts().sort_index().to_dict())
    with open(a.out_base + "_gun.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=int)
    print(json.dumps(summary, default=int))


def cmd_capture_library(a):
    """Capture library from Geant4 runs, tested against held-out runs (capture.build_library, heldout_test)."""
    import pandas as pd
    from scipy import stats
    from . import capture as CP
    from . import stops as S
    stack, rule = _placed_stack(a)
    sw = S.StopperWorld(stack)
    n_layers = len(stack.layers)

    geo = CP.geometry_text(stack, rule)
    if (a.energy == "stock") != bool(a.stock_readout):
        raise SystemExit("--energy stock and --stock-readout go together")
    ro = _stock_readout(a, sw, rule)
    rrng = np.random.default_rng([int(a.readout_seed), 31])
    from . import stockreadout as SR
    try:
        physics, tmax_ns, src = CP.check_runs(list(a.runs), list(a.held or []), geo)
    except ValueError as err:
        raise SystemExit(str(err))

    def captures(bases):
        caps, kinds, g4 = [], dict(decay=0, capture=0, other=0), set()
        prods = []
        for b in bases:
            ev, dep, meta = CP.read_g4(b)
            g4.add(meta.get("geant4", "?"))
            for k, v in meta.get("kinds", {}).items():
                kinds[k] = kinds.get(k, 0) + int(v)
            if a.energy == "stock":
                c1 = SR.capture_pulses(ev, b + "_steps.csv", sw, rule, ro, rrng, reading=a.stock_pulse)
            else:
                c1 = CP.capture_pulses(ev, dep, sw, rule, energy=a.energy)
            caps.append(c1.assign(run=os.path.basename(b)))
            prods.append(ev[ev["kind"] == 1])
        c = pd.concat(caps, ignore_index=True)
        p = pd.concat(prods, ignore_index=True)
        cols = ("n_n", "n_gamma", "n_p", "n_d", "n_t", "n_he3", "n_alpha")
        mean = {k: float(p[k].mean()) for k in cols} if len(p) else {}
        return c, kinds, sorted(g4), mean

    train, k_tr, g4_tr, prod_tr = captures(a.runs)
    rule_d = dict(roles=list(rule.roles), threshold_mev=rule.threshold_mev, window_ns=rule.window_ns,
                  bar_width_mm=rule.bar_width_mm)
    stock = (dict(lookup_dir=os.path.abspath(a.stock_readout), pulse=a.stock_pulse, offline_model=a.offline_model,
                  readout_seed=a.readout_seed) if ro is not None else None)
    lib = CP.build_library(train, n_layers, meta=dict(runs=[os.path.abspath(b) for b in a.runs], energy=a.energy,
                                                       stock_readout=stock,
                                                       rule=rule_d, geant4=g4_tr, plan=os.path.abspath(a.plan),
                                                       name=a.name, physics=physics, tmax_ns=tmax_ns, g4mucap_src=src,
                                                       layer_materials=[l.material for l in stack.layers]))
    sha = CP.save(lib, a.out)
    summary = dict(library=os.path.abspath(a.out), sha256=sha, energy=a.energy, geant4=g4_tr, physics=physics,
                   tmax_ns=tmax_ns, g4mucap_src=src, kinds_train=k_tr,
                   products_per_capture=prod_tr, n_capture=lib["n_capture"].tolist(), n_pulse=lib["n_pulse"].tolist(),
                   p_pulse=[None if np.isnan(x) else float(x) for x in CP.p_pulse(lib)],
                   layers=[dict(layer=j, material=l.material, role=l.role) for j, l in enumerate(stack.layers)],
                   offsets_ns=dict(n=int(len(lib["offsets_ns"])),
                                   quantiles={q: float(np.quantile(lib["offsets_ns"], q)) for q in (0.5, 0.9, 0.99)}
                                   if len(lib["offsets_ns"]) else {}))
    if a.held:
        held, k_ho, _, _ = captures(a.held)
        t = CP.heldout_test(lib, held, min_n=a.min_n)
        n = max(t["ndf"], 1)
        zmax = float(stats.norm.ppf(1 - 0.05 / (2 * n)))
        mz = max((abs(r["z"]) for r in t["rows"]), default=None)
        cp = float(stats.chi2.sf(t["chi2"], t["ndf"])) if t["ndf"] else None
        # passed: chi2 p > 0.01 and no |z| above the multiple-test threshold; None when no layer was testable
        t.update(kinds_held=k_ho, chi2_p=cp, max_abs_z=mz, multi_test_z=zmax,
                 all_within_2sigma=all(abs(r["z"]) <= 2 for r in t["rows"]) if t["ndf"] else None,
                 passed=bool(mz <= zmax and cp > 0.01) if t["ndf"] else None)
        summary["heldout"] = t
    if a.captures_out:
        train.to_parquet(a.captures_out)
    with open(a.summary, "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(json.dumps({k: summary[k] for k in ("sha256", "n_capture", "n_pulse", "p_pulse")}))


def cmd_capture_rescore(a):
    """Capture pulses added to `pulses` outputs (capture.apply): one output per input, same name, in --out-dir."""
    import glob
    import pandas as pd
    import zlib
    from . import capture as CP
    files = sorted(glob.glob(a.pulses))
    if not files:
        raise SystemExit(f"no files match {a.pulses!r}")
    names = [os.path.basename(f) for f in files]
    if len(set(names)) != len(names):
        raise SystemExit("--pulses: two inputs share a file name (outputs keep the input's name)")
    if os.path.realpath(a.out_dir) in {os.path.realpath(os.path.dirname(f)) for f in files}:
        raise SystemExit("--out-dir is an input folder: it would overwrite the inputs")
    lib = CP.load(a.library)
    stops = pd.read_parquet(a.stops)
    os.makedirs(a.out_dir, exist_ok=True)
    counts = dict(rows=0, captures=0, capture_pulses=0, pulses_before=0, pulses_after=0)
    for f in files:
        rows = pd.read_parquet(f)
        key = zlib.crc32(os.path.basename(f).encode())          # per-file stream, independent of the glob's other files
        out = CP.apply(rows, stops, lib, np.random.default_rng([int(a.seed), key, 23]), dtype=a.dtype)
        counts["rows"] += len(out)
        counts["captures"] += int(((out["charge"] < 0) & (out["e_pdg"] == 0)).sum())
        counts["capture_pulses"] += int(out["capture_pulse"].sum())
        counts["pulses_before"] += int(rows["pulse"].sum())
        counts["pulses_after"] += int(out["pulse"].sum())
        out.to_parquet(os.path.join(a.out_dir, os.path.basename(f)))
    summary = dict(CP.library_path_info(a.library), pulses=a.pulses, files=len(files), stops=os.path.abspath(a.stops),
                   seed=a.seed, dtype=a.dtype, counts=counts)
    with open(a.summary, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(counts))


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
                   help="pre-selection pad around the stopper [mm] (default stops.PAD_MM)")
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
                   help="pre-selection pad around each stopper [mm] (default stops.PAD_MM)")
    m.add_argument("--record", action="store_true", help="also write the entered muons and their box crossings")
    m.add_argument("--gdml")
    m.add_argument("--outdir", required=True, help="folder for <name>.json and <name>_{stops,entered,crossings}"
                                                    ".parquet")
    m.set_defaults(fn=cmd_multi)
    t = sub.add_parser("tagged", help="merge one stack's recorded stops over the jobs, with the stop tag (S6)")
    t.add_argument("--plan", required=True, help="the JSON plan the multi run used")
    t.add_argument("--name", required=True, help="stack name in the plan")
    t.add_argument("--root", required=True, help="folder of the multi --record job folders (j*/)")
    t.add_argument("--tag-rule", help="JSON tag rule (tag.TagRule fields; default: the spec's \"tag\" block)")
    t.add_argument("--out", required=True, help="tagged stops (parquet)")
    t.add_argument("--summary", required=True, help="JSON summary")
    t.set_defaults(fn=cmd_tagged)
    o = sub.add_parser("golden", help="S2-S7 at the tagged stops: decays thrown again, golden selection")
    o.add_argument("--plan", required=True, help="the JSON plan the multi run used (places the stack)")
    o.add_argument("--name", required=True, help="stack name in the plan")
    o.add_argument("--stops", required=True, help="tagged stops of `tagged` (parquet)")
    o.add_argument("--mode", choices=("each", "gun"), required=True,
                   help="each: every stop once (rows --first..); gun: --decays draws of one --charge")
    o.add_argument("--charge", type=int, choices=(1, -1), help="gun: +1 mu+, -1 mu-")
    o.add_argument("--decays", type=int, help="gun: draws; each: rows from --first (default all)")
    o.add_argument("--first", type=int, default=0, help="each: first stops row")
    o.add_argument("--chunk", type=int, default=1, help="subrun of the thrown events (one per job) and seed stream")
    o.add_argument("--seed", type=int, default=1)
    o.add_argument("--batch", type=int, default=5000, help="decays per chain pass")
    o.add_argument("--digi-cond", required=True, help="off-spill digitiser conditions (digicond npz)")
    o.add_argument("--reco-cond", required=True, help="reco conditions (JSON)")
    o.add_argument("--drift-source", required=True, help="drift calibration source (ROOT)")
    o.add_argument("--calo-library", help="W7 per-entrant library (npz); with --calo-inputs")
    o.add_argument("--calo-inputs", help="calorimeter conditions folder (w7_arm.response)")
    o.add_argument("--dtype", choices=("float64", "float32"), default="float64",
                   help="calo chain dtype; must match HEPSIMK_DEVICE_FLOAT when set")
    o.add_argument("--no-interior", action="store_true", help="leave the tracker supports out of S3b")
    o.add_argument("--gdml")
    o.add_argument("--save-entrants", help="also write each decay's calorimeter entrants (parquet), for golden-calo")
    o.add_argument("--photons", choices=("uncollided", "all", "none"), default="uncollided",
                   help="S3a photons to the calorimeter: uncollided out of the stopper (default), all, or none")
    o.add_argument("--photon-e-min", type=float, default=None, help="MeV (default calo_entry.PHOTON_E_MIN_MEV)")
    o.add_argument("--out", required=True, help="one row per decay (parquet)")
    o.add_argument("--summary", required=True, help="JSON summary")
    o.set_defaults(fn=cmd_golden)
    r = sub.add_parser("golden-calo", help="S5 and G5 again on a golden run's saved entrants (another library)")
    r.add_argument("--rows", required=True, help="the golden run's rows (parquet)")
    r.add_argument("--entrants", required=True, help="the golden run's --save-entrants (parquet)")
    r.add_argument("--golden-summary", required=True, help="the golden run's JSON summary (windows, chunk, dtype)")
    r.add_argument("--calo-library", required=True, help="per-entrant library (npz)")
    r.add_argument("--calo-inputs", required=True, help="calorimeter conditions folder (w7_arm.response)")
    r.add_argument("--dtype", choices=("float64", "float32"), default="float64",
                   help="calo chain dtype; must match the golden run and HEPSIMK_DEVICE_FLOAT when set")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--calo-shift-z", type=float, default=0.0,
                   help="move the disks this far downstream [mm, >= 0] (calo_entry.move_disks)")
    r.add_argument("--clusters-out", help="also write the S5 clusters (parquet: KEY, stop, disk, e_mev, t, x, y)")
    r.add_argument("--entrants-out", help="also write the entrants the clusters were made from (parquet)")
    r.add_argument("--gdml", help="the tracker GDML of the golden run (its envelope bounds --calo-shift-z's restart)")
    r.add_argument("--out", required=True, help="the rows with G5 and the calo columns redone (parquet)")
    r.add_argument("--summary", required=True, help="JSON summary")
    r.set_defaults(fn=cmd_golden_calo)
    u = sub.add_parser("pulses", help="S2, S3a and the delayed module pulse at the tagged stops (P3)")
    u.add_argument("--plan", required=True, help="the JSON plan the multi run used (places the stack)")
    u.add_argument("--name", required=True, help="stack name in the plan")
    u.add_argument("--stops", required=True, help="tagged stops of `tagged` (parquet)")
    u.add_argument("--tag-rule", help="JSON tag rule (default: the spec's \"tag\" block)")
    u.add_argument("--repeat", type=int, default=1, help="decays thrown at each tagged stop")
    u.add_argument("--first", type=int, default=0, help="first stops row")
    u.add_argument("--n", type=int, help="stops rows from --first (default all)")
    u.add_argument("--chunk", type=int, default=1, help="subrun base of the thrown events and seed stream")
    u.add_argument("--seed", type=int, default=1)
    u.add_argument("--batch", type=int, default=5000,
                   help="decays per S3a pass (S2 draws its random numbers per batch: keep it fixed to reproduce a run)")
    u.add_argument("--gdml")
    _stock_args(u)
    u.add_argument("--out", required=True, help="one row per decay at a tagged stop (parquet)")
    u.add_argument("--summary", required=True, help="JSON summary")
    u.set_defaults(fn=cmd_pulses)
    c = sub.add_parser("capture-gun", help="mu- at rest at tagged stops for the Geant4 capture response (g4mucap)")
    c.add_argument("--plan", required=True, help="the JSON plan the multi run used (places the stack)")
    c.add_argument("--name", required=True, help="stack name in the plan")
    c.add_argument("--stops", required=True, help="tagged stops of `tagged` (parquet)")
    c.add_argument("--tag-rule", help="JSON tag rule (default: the spec's \"tag\" block): its counters are scored")
    c.add_argument("--n", action="append", required=True, help="MATERIAL=N: N stops drawn among the tagged mu- stops "
                   "in MATERIAL (repeat for each material)")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--task", type=int, default=1, help="task number (seed stream)")
    c.add_argument("--gdml")
    c.add_argument("--out-base", required=True, help="writes OUT_BASE.geo, .prim, _gun.parquet, _gun.json")
    c.set_defaults(fn=cmd_capture_gun)
    cl = sub.add_parser("capture-library", help="capture response library from g4mucap runs, held-out test")
    cl.add_argument("--plan", required=True)
    cl.add_argument("--name", required=True)
    cl.add_argument("--tag-rule")
    cl.add_argument("--gdml")
    cl.add_argument("--runs", nargs="+", required=True, help="g4mucap output bases (with their capture-gun files)")
    cl.add_argument("--held", nargs="*", default=[], help="held-out g4mucap output bases")
    cl.add_argument("--energy", choices=("edep", "edep_q", "stock"), default="edep",
                    help="raw or Birks-quenched deposits against the rule's threshold, or the stock CRV readout of "
                         "g4mucap's steps (steps=1; --stock-readout)")
    _stock_args(cl)
    cl.add_argument("--min-n", type=_positive_int, default=20, help="held-out test: least captures per layer in both")
    cl.add_argument("--captures-out", help="also write the training captures (parquet)")
    cl.add_argument("--out", required=True, help="library (npz)")
    cl.add_argument("--summary", required=True, help="JSON summary")
    cl.set_defaults(fn=cmd_capture_library)
    cr = sub.add_parser("capture-rescore", help="capture pulses added to `pulses` outputs from a capture library")
    cr.add_argument("--pulses", required=True, help="glob of `pulses` outputs (parquet)")
    cr.add_argument("--stops", required=True, help="the tagged stops their src_row points into (parquet)")
    cr.add_argument("--library", required=True, help="capture library (npz)")
    cr.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    cr.add_argument("--seed", type=int, default=1)
    cr.add_argument("--out-dir", required=True)
    cr.add_argument("--summary", required=True)
    cr.set_defaults(fn=cmd_capture_rescore)
    g = sub.add_parser("geometry", help="print a stopper spec")
    g.add_argument("--spec", required=True, help="stopper spec (JSON)")
    g.add_argument("--tilt", type=float, default=None, help="deg (default: the spec's pose, else 90 = upright)")
    g.add_argument("--yaw", type=float, default=None, help="deg (default: the spec's pose, else 0)")
    g.set_defaults(fn=cmd_geometry)
    e = sub.add_parser("epm-gun", help="particle list for the e± calorimeter-library gun at S5's disk faces")
    e.add_argument("--calo-library", required=True, help="a per-entrant library (npz) whose geometry places the disks")
    e.add_argument("--events", type=int, required=True, help="particles, one per event")
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--first-event", type=int, default=1, help="EventID of the first line")
    e.add_argument("--t-min", type=float, default=5.0, help="MeV")
    e.add_argument("--t-max", type=float, default=60.0, help="MeV")
    e.add_argument("--inner-fraction", type=float, default=0.3, help="share entering the inner edge")
    e.add_argument("--cos-min", type=float, default=0.2, help="lowest face cosine")
    e.add_argument("--lead-mm", type=float, default=20.0, help="start this far before the face")
    e.add_argument("--photon-fraction", type=float, default=0.0,
                   help="share of photons (pdg 22, energy uniform over --t-min..--t-max); 0 draws as before")
    e.add_argument("--out-list", required=True, help="G4beamline-format particle list")
    e.add_argument("--genconfig", required=True,
                   help="EventGenerator inputfile (SimpleConfig text; names the list by its absolute path)")
    e.add_argument("--summary", required=True, help="JSON summary")
    e.set_defaults(fn=cmd_epm_gun)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
