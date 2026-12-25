"""beamfastsim CLI.

  python3 -m beamfastsim g4table --nts F.root [...] --out g4ref.npz [--start-vd ID --events N]
  python3 -m beamfastsim run --g4 g4ref.npz --out fast.npz [--n N] [--seed S] [--ds MM] [--batch B] [--no-msc]
                             [--dtype float64|float32] [--driver resident|host]
  python3 -m beamfastsim point --g4 g4ref.npz --out DIR [--geom F] [--n N] [--repeat R] [--stops-out F]
                               [--dtype float64|float32] [--driver resident|host]   (fastsimkit beam_point)
                               [--pool LANES] [--min-bucket M]      (resident driver lane pool / drain bucket floor)
  python3 -m beamfastsim compare --g4 g4ref.npz --fast fast.npz --out DIR
  python3 -m beamfastsim fieldcheck            (field map lookups vs the text map at sampled grid points)
  python3 -m beamfastsim gunfile --g4 g4ref.npz --out particles.txt [--charge keep|plus|minus]

The DS transport runs with its lanes resident on the device (transport.transport_resident, the default) or with the
host loop of transport.transport_all (--driver host): the same stepper and per-lane physics, different random
numbers. --dtype float32 runs the map, the state and the arithmetic in float32 (default float64).

Inputs from CVMFS: Offline of the reference release (OFFLINE_ROOT, default MDC2025ac's v10_47_00) and the Mau13 maps.
"""
import argparse
import json
import os
import time

import numpy as np

CVMFS = "/cvmfs/mu2e.opensciencegrid.org"
OFFLINE_ROOT = os.environ.get("BEAMFS_OFFLINE_ROOT", f"{CVMFS}/Musings/Offline/v10_47_00")
GEOM_FILE = os.environ.get("BEAMFS_GEOM", "Offline/Mu2eG4/geom/geom_common.txt")
MAPS = os.environ.get("BEAMFS_MAPS", f"{CVMFS}/DataFiles/BFieldMaps/Mau13")
MAP = os.environ.get("BEAMFS_MAP", "DSMap")


def _geom(path=None, target_contract=False):
    from . import geometry, simpleconfig
    selected = path or GEOM_FILE
    if target_contract:
        baseline = os.path.join(OFFLINE_ROOT, "Offline/Mu2eG4/geom/geom_common.txt")
        candidate = selected if os.path.isabs(selected) else os.path.join(OFFLINE_ROOT, selected)
        geometry.check_overlay(simpleconfig.read(candidate, OFFLINE_ROOT), simpleconfig.read(baseline, OFFLINE_ROOT))
    return geometry.from_offline(selected, OFFLINE_ROOT)


def cmd_g4table(a):
    from . import g4ref
    t = g4ref.read(a.nts, _geom(a.geom), start_vd=a.start_vd)
    if a.events:
        t["events"] = np.array(a.events)   # generated events of the G4 job (muons per event = rows / events)
    g4ref.save(t, a.out)
    per = f", {len(t['evt']) / a.events:.5f} per event" if a.events else ""
    print(f"{len(t['evt'])} DS-stage muons{per}, {np.sum(t['foil'] >= 0)} stopped in a foil -> {a.out}")


def cmd_gunfile(a):
    from . import g4ref
    g = g4ref.load(a.g4)
    n = g4ref.write_gunfile(g, a.out, None if a.charge == "keep" else (1 if a.charge == "plus" else -1))
    print(f"{n} muons -> {a.out} (charge {a.charge})")


def cmd_reference_audit(a):
    from . import reference_audit
    report = reference_audit.audit(a.nts, table=a.g4, artifacts=a.artifact,
                                   geom_file=a.geom, offline_root=a.offline_root, baseline_geom=a.baseline_geom)
    with open(a.out, "w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
    if report["duplicate_primary_ids"] or (a.g4 and (
            not report["table"]["all_raw_columns_match"] or
            not report["table"].get("all_derived_columns_match", True))):
        raise SystemExit(1)


def cmd_run(a):
    import jax
    from . import g4ref, transport
    g = g4ref.load(a.g4)
    n = min(a.n or len(g["evt"]), len(g["evt"]))
    geom = _geom(a.geom, target_contract=True)
    over = {k: getattr(a, k) for k in ("z_up", "ds_long_turn") if getattr(a, k, None) is not None}
    ds = a.ds if getattr(a, "ds", None) is not None else transport.b3_ds_step(geom=geom)   # approximation ds_step
    # approximation ds_long_step
    over["ds_long"] = a.ds_long if getattr(a, "ds_long", None) is not None else transport.b3_ds_long()
    prm = transport.Params(ds=ds, msc=not a.no_msc, decay=not a.no_decay, n_slices=a.slices, tcut=a.tcut,
                           max_steps=getattr(a, "max_steps", 3000), **over)
    if getattr(a, "layer_fraction", None) is not None:
        prm = prm._replace(layer_fraction=a.layer_fraction)
    dtype, driver = getattr(a, "dtype", "float64"), getattr(a, "driver", "resident")
    with jax.enable_x64(dtype == "float64"):       # float32: map, state and arithmetic (transport's dtype rule)
        return _run(a, g, n, geom, prm, dtype, driver)


def _run(a, g, n, geom, prm, dtype, driver):
    import jax
    from . import fieldmap, transport

    def go(key, st):
        if driver == "host":
            return transport.transport_all(fm, geom, prm, key, st, chunk=a.chunk)
        return transport.transport_resident(fm, geom, prm, key, st, chunk=a.chunk,
                                            min_bucket=getattr(a, "min_bucket", 256), pool=getattr(a, "pool", None))
    t0 = time.time()
    fm = fieldmap.to_device(fieldmap.load(f"{MAPS}/{MAP}.header"))
    t_load = time.time() - t0
    copies = _copies(a)
    x = np.tile(np.stack([g["x"], g["y"], g["z"]], 1)[:n], (copies, 1))
    p3 = np.tile(np.stack([g["px"], g["py"], g["pz"]], 1)[:n], (copies, 1))
    t0s, qs = np.tile(g["time"][:n], copies), np.tile(g["q"][:n], copies)
    n *= copies                  # every copy of a muon draws its own lifetime, losses and scattering
    key = jax.random.PRNGKey(a.seed)
    out = {k: [] for k in ("x", "p", "t", "fate", "foil", "nfoil")}
    timings = []
    for b0 in range(0, n, a.batch):
        b1 = min(n, b0 + a.batch)
        # the draws are keyed by the muon's index in the whole input (not by its batch), so --batch is a layout setting
        st = transport.initial_state(jax.random.fold_in(key, 1), x[b0:b1], p3[b0:b1], t0s[b0:b1], qs[b0:b1], prm,
                                     pid=np.arange(b0, b1))
        t1 = time.time()
        res, nst = go(jax.random.fold_in(key, 2), st)   # the pass's key, not the batch's (the stepper draws none)
        jax.block_until_ready(res.fate)
        timings.append((b1 - b0, time.time() - t1, int(nst)))
        for k in out:
            out[k].append(np.asarray(getattr(res, k)))
    o = {k: np.concatenate(v) for k, v in out.items()}
    for r in range(a.repeat):   # warm passes over the same muons (compiled shapes reused); results not kept
        for b0 in range(0, n, a.batch):
            b1 = min(n, b0 + a.batch)
            kr = jax.random.fold_in(key, 1000 + r)
            st = transport.initial_state(jax.random.fold_in(kr, 1), x[b0:b1], p3[b0:b1], t0s[b0:b1], qs[b0:b1],
                                         prm, pid=np.arange(b0, b1))
            t1 = time.time()
            res, nst = go(jax.random.fold_in(kr, 2), st)
            jax.block_until_ready(res.fate)
            timings.append((b1 - b0, time.time() - t1, int(nst)))
    nb = -(-n // a.batch)
    warm = timings[nb:] if len(timings) > nb else timings
    rate = sum(m for m, _, _ in warm) / sum(s for _, s, _ in warm)
    meta = dict(n=n, device=str(jax.devices()[0]), field_load_s=t_load, first_batch_s=timings[0][1],
                first_pass_s=sum(s for _, s, _ in timings[:nb]), warm_passes=a.repeat, muons_per_s_warm=rate,
                geom=a.geom or GEOM_FILE, lane_steps=[s for _, _, s in timings], params=prm._asdict(), ds_long_active=bool(prm.ds_long > prm.ds), map=MAP,
                dtype=dtype, driver=driver, chunk=a.chunk, copies=copies)
    np.savez_compressed(a.out, **o, meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))


def _copies(a):
    copies = getattr(a, "copies", 1)
    if isinstance(copies, bool) or not isinstance(copies, int) or copies < 1:
        raise SystemExit("--copies must be a positive integer")
    return copies


def cmd_point(a):
    """run + stopping-target metrics for one geometry -> OUT/metrics.json (flat, for the fastsimkit beam_point task)."""
    os.makedirs(a.out, exist_ok=True)
    a.no_msc = a.no_decay = False
    a.slices, a.tcut = 4, 1.0
    fast = os.path.join(a.out, "fast.npz")
    out_dir = a.out
    a.out = fast
    cmd_run(a)
    from . import g4ref
    f = dict(np.load(fast))
    meta = json.loads(str(f["meta"]))
    g = g4ref.load(a.g4)
    n = len(f["fate"])
    q = np.tile(g["q"][:n // _copies(a)], _copies(a))
    geom = _geom(a.geom)
    stop = f["fate"] == 1
    nf = len(geom.foil_z)
    neg = q < 0
    r = np.hypot(f["x"][stop, 0] - geom.axis_x, f["x"][stop, 1])
    # the error of the table sample (copies share their starting kinematics): binomial over the table's muons
    m = dict(stop_frac=stop.mean(), stop_frac_err=np.sqrt(stop.mean() * (1 - stop.mean()) / (n // _copies(a))),
             stop_frac_mu_minus=stop[neg].mean(), stops=stop.sum(), muons=n, foils=nf,
             stops_foil_mean=f["foil"][stop].mean() if stop.any() else -1.0,
             stop_r_mean=r.mean() if stop.any() else -1.0,
             stop_frac_upstream_half=np.mean(f["foil"][stop] < nf / 2) if stop.any() else -1.0,
             muons_per_s_warm=meta["muons_per_s_warm"] if a.repeat else -1.0, first_pass_s=meta["first_pass_s"])
    m = {k: float(v) for k, v in m.items()}
    json.dump(m, open(os.path.join(out_dir, "metrics.json"), "w"))
    json.dump(dict(meta, foil_profile=np.bincount(f["foil"][stop], minlength=nf).tolist()),
              open(os.path.join(out_dir, "point_meta.json"), "w"), indent=1)
    if getattr(a, "stops_out", None):   # target stops for the CE chain (beamfastsim.cesob)
        np.savez_compressed(a.stops_out, x=f["x"][stop], t=f["t"][stop], foil=f["foil"][stop], q=q[stop],
                            muons=n)
    os.remove(fast)
    print(json.dumps(m))


def cmd_compare(a):
    from . import compare, g4ref
    m = compare.run(g4ref.load(a.g4), dict(np.load(a.fast)), _geom(a.geom), a.out)
    print(json.dumps(m, indent=1))


def cmd_fieldcheck(a):
    from . import fieldmap
    import jax.numpy as jnp
    fm = fieldmap.load(f"{MAPS}/{MAP}.header")
    rng = np.random.default_rng(0)
    idx = rng.integers(0, fm.n - 1, size=(2000, 3))
    frac = rng.random((2000, 3))
    pos = fm.lo + (idx + frac) * fm.d
    got = np.asarray(fieldmap.field(fieldmap.to_device(fm), jnp.asarray(pos)))
    # reference: explicit trilinear on the numpy grid (BFGridMap::interpolateTriLinear weights)
    ref = np.zeros_like(pos)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = np.prod(np.where([dx, dy, dz], frac, 1 - frac), axis=1)
                ref += w[:, None] * fm.B[idx[:, 0] + dx, idx[:, 1] + dy, idx[:, 2] + dz]
    print(f"max |dB| {np.abs(got - ref).max():.3e} T; |B| at the target centre "
          f"{np.linalg.norm(np.asarray(fieldmap.field(fieldmap.to_device(fm), jnp.asarray([[-3904., 0., 5871.]])))):.4f} T")


def _physics_args(s):
    s.add_argument("--z-up", dest="z_up", type=float, default=None,
                   help="upstream exit plane [mm] (default 4100); lower it for tables that start upstream, e.g. at VD 8")
    s.add_argument("--ds-long", dest="ds_long", type=float, default=None,
                   help="approximation ds_long_step: vacuum step [mm] far from foils, absorbers and exits (default: "
                        "20 on a CPU device, 0 otherwise; 0: off, every step --ds)")
    s.add_argument("--ds-long-turn", dest="ds_long_turn", type=float, default=None,
                   help="ds_long_step cap in radians of the local gyration (default transport.Params, 0.25)")


def _copies_arg(s):
    s.add_argument("--copies", type=int, default=1,
                   help="independent draws of every table muon (the table tiled; size --batch to hold them for one "
                        "resident pass per batch)")


def _device_args(s):
    s.add_argument("--dtype", choices=("float64", "float32"), default="float64",
                   help="precision of the DS transport (map, state, arithmetic)")
    s.add_argument("--driver", choices=("resident", "host"), default="resident",
                   help="lanes resident on the device (default) or the host loop with NumPy compaction")
    s.add_argument("--layer-fraction", dest="layer_fraction", type=float, default=None,
                   help="gathered foil/IPA layer bucket as a fraction of the lanes (default transport.Params; 0: the "
                        "layer on every lane); a speed setting, the per-lane physics is the same")
    s.add_argument("--pool", type=int, default=None,
                   help="resident driver: lanes in flight, refilled from the next inputs as lanes finish (default: "
                        "the whole batch at once); a speed setting, the per-lane physics is the same")
    s.add_argument("--min-bucket", dest="min_bucket", type=int, default=256,
                   help="resident driver: smallest power-of-two lane bucket of the drain (default 256)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="beamfastsim")
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("g4table"); s.add_argument("--nts", nargs="+", required=True); s.add_argument("--out", required=True)
    s.add_argument("--geom", default=None)
    s.add_argument("--start-vd", dest="start_vd", type=int, default=None,
                   help="start each muon at its first crossing of this virtual detector id (e.g. 8, Coll5_Out)")
    s.add_argument("--events", type=int, default=0, help="generated events of the G4 job, stored with the table")
    s = sp.add_parser("run")
    s.add_argument("--g4", required=True); s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=0); s.add_argument("--seed", type=int, default=1)
    s.add_argument("--ds", type=float, default=None,
                   help="DS step [mm] (approximation ds_step; default: 10 on a CPU device, 5 otherwise)")
    s.add_argument("--batch", type=int, default=20000)
    s.add_argument("--max-steps", type=int, default=3000, help="numerical path cap, not a design parameter")
    s.add_argument("--slices", type=int, default=4); s.add_argument("--tcut", type=float, default=1.0)
    s.add_argument("--no-msc", action="store_true"); s.add_argument("--no-decay", action="store_true")
    s.add_argument("--chunk", type=int, default=200)
    s.add_argument("--repeat", type=int, default=0, help="warm passes for the throughput figure")
    _copies_arg(s)
    s.add_argument("--geom", default=None, help="geometry file (absolute, or relative to the Offline root)")
    _physics_args(s)
    _device_args(s)
    s = sp.add_parser("compare")
    s.add_argument("--g4", required=True); s.add_argument("--fast", required=True); s.add_argument("--out", required=True)
    s.add_argument("--geom", default=None)
    s = sp.add_parser("point")
    s.add_argument("--g4", required=True); s.add_argument("--out", required=True); s.add_argument("--geom", default=None)
    s.add_argument("--n", type=int, default=0); s.add_argument("--seed", type=int, default=1)
    s.add_argument("--batch", type=int, default=131072); s.add_argument("--chunk", type=int, default=400)
    s.add_argument("--ds", type=float, default=None,
                   help="DS step [mm] (approximation ds_step; default: 10 on a CPU device, 5 otherwise)")
    s.add_argument("--repeat", type=int, default=0)
    _copies_arg(s)
    s.add_argument("--stops-out", dest="stops_out", default=None, help="also write the target stops (npz)")
    _physics_args(s)
    _device_args(s)
    s = sp.add_parser("reference-audit", help="certify persisted reference coverage and table identity")
    s.add_argument("--nts", nargs="+", required=True); s.add_argument("--g4")
    s.add_argument("--geom", help="opt in to derived-label and current geometry include-closure audit")
    s.add_argument("--offline-root", default=OFFLINE_ROOT)
    s.add_argument("--baseline-geom", help="also check allowed target-overlay changes against this config")
    s.add_argument("--artifact", action="append", default=[]); s.add_argument("--out", required=True)
    s = sp.add_parser("gunfile", help="particle list of the reference starts for fcl/g4ref_gun_ntpart.fcl")
    s.add_argument("--g4", required=True); s.add_argument("--out", required=True)
    s.add_argument("--charge", choices=["keep", "plus", "minus"], default="keep")
    sp.add_parser("fieldcheck")
    a = ap.parse_args(argv)
    {"g4table": cmd_g4table, "run": cmd_run, "point": cmd_point, "compare": cmd_compare,
     "fieldcheck": cmd_fieldcheck, "reference-audit": cmd_reference_audit,
     "gunfile": cmd_gunfile}[a.cmd](a)


if __name__ == "__main__":
    main()
