"""One production-target design point: device target + PS chain -> TS-entrance states (cached per design) -> tsdevice
-> stops per POT (opt-in; the fastsimkit task `ptgt_point`).

The rod family of the G4beamline deck (Use_Proton_Target=4): length Tlength and outer radii R_up (the end the protons
leave), R_mid, R_dn (the end they enter), linear between, on the deck's placement. The PS stage is the validated
configuration of the device model (ENVELOPE, SLABS below: absorbing PS envelope with the HRS bore, the three TS-window
steel rings as thin slabs, the TS-entrance plane), so a point differs from another only by its rod.

    python3 -m beamfastsim.ptgt_point --rod TLENGTH R_UP R_MID R_DN --pot N --seed S --dtype float64 --platform cpu \
        --bank BANK.npz --slab-bank SLAB.npz --ps-map PSMap.header --cache DIR \
        --gdml TS.gdml --field-config CFG --offline-root ROOT --maps DIR --ds-geom GEOM --ds-map DSMap.header --out DIR

The TS-entrance states are cached under --cache by `design_key` (rod, POT, seed, dtype, the banks' content hashes, the
field map's sha256, the PS configuration and CACHE_VERSION): a repeated point skips the chain. Writes OUT/metrics.json
(numbers only) and OUT/point.json (the full record).
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

CACHE_VERSION = 2     # raise when the chain's output for the same inputs changes (2: target heat in the meta)
ENVELOPE = dict(env_z=(-9929, -7858.01, -7858, -6658, -4068, -4067.99, -4000),
                env_r=(750, 750, 650, 200, 200, 249.8, 249.8), z_min=-8368.0, r_plane=249.3, z_plane=-4044.45)
SLABS = ((-4147.3, 158.8, 174.6, 6.35), (-4140.7, 158.8, 174.6, 6.35), (-4134.4, 158.8, 174.6, 6.35))
POOL = {"cpu": 16384, "gpu": 262144}
# tsdevice lanes on the GPU: a fixed pool (the board scoring passes' value), so the compiled executables do not
# depend on the design's entrant count and the persistent cache serves every design (without it each design
# recompiled: 215-407 s per design on an A100 for ~80k entrants). CPU keeps tsdevice's default (all inputs).
TS_POOL = {"cpu": None, "gpu": 262144}
TS_SEED = 1
TS_SIGNAL = (13, -211)        # mu- and pi- at the TS entrance (the board objective)
# The Stickman family (--stickman R0 R1 R2 LENGTH A0 A2): the Offline Stickman v1.0 target of --stickman-geom with the
# 6D plate profile of the Mu2eBO plate study, its thickness profile set by the total length and the end ratios
# (ptgt_deck.stickman_length_6d), in Inconel718 (the caller passes the Inconel bank and the Offline PS map).
# --stickman-t R0 R1 R2 T0 T1 T2 gives the same profile by its thickness control points, the knobs of Mu2eBO's
# prodtarget6d study (no length bound: the stack and its mother grow with the plates).
STICKMAN_MATERIAL = "Inconel718"
STICKMAN_RHO = 8.19           # g/cm3, Inconel718: the core mass of a plate for the plate dose
# Display only: the device's peak plate dose -> the Mu2eG4 board's (log-log fit on the Stickman V0 designs with the
# BertiniAs11_2 Inconel bank, both dtypes: 7 % rms). The device deposits EM energy locally (an upper bound, x3.2-4.5
# here); the search ranks on the device value, whose order matches the board's (Spearman 0.97-0.98).
DOSE_CAL = (3.892505e-03, 0.7748)
STICKMAN_FAMILY = {"length": "stickman", "t": "stickman6d"}   # stickman_form -> design family (keys, queue requests)
MIN_PLATE_MM = 0.5            # thinnest plate a profile may reach (as ptgt_deck.stickman_length_6d)


def _sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def field_map_sha(header):
    """sha256 of a field map .header and the .bin next to it (what the chain reads)."""
    h = Path(header)
    return hashlib.sha256((_sha256(h) + _sha256(h.with_suffix(".bin"))).encode()).hexdigest()


def design_key(rod, pot, seed, dtype, bank_hash, slab_hash, map_sha, envelope=ENVELOPE, slabs=SLABS, stickman=None,
               geom_sha=None, stickman_form="length"):
    """Cache key of the TS-entrance states of one design: everything the chain's output depends on. A Stickman design
    (stickman, the geometry file's geom_sha) replaces the rod; rod keys are unchanged. stickman_form "t" (the
    control points R0 R1 R2 T0 T1 T2) keys as family stickman6d; the length form's keys are unchanged."""
    from mu2efastsim.library import hashing
    shape = (dict(rod=[round(float(v), 6) for v in rod]) if stickman is None else
             dict(family=STICKMAN_FAMILY[stickman_form], stickman=[round(float(v), 6) for v in stickman], geom=geom_sha))
    return hashing.digest(dict(version=CACHE_VERSION, **shape, pot=int(pot),
                               seed=int(seed), dtype=str(dtype), bank=bank_hash, slab_bank=slab_hash, map=map_sha,
                               envelope={k: list(v) if isinstance(v, tuple) else v for k, v in envelope.items()},
                               slabs=[list(s) for s in slabs]))


def stickman_plates(a):
    """(r_ctrl, t_ctrl, rOut, thickness, lug, length) of the Stickman design a.stickman on a.stickman_geom."""
    from beamfastsim import ptgt_deck
    cfg = ptgt_deck.read_simpleconfig(a.stickman_geom)
    if getattr(a, "stickman_form", "length") == "t":
        r_ctrl, t_ctrl = tuple(float(v) for v in a.stickman[:3]), tuple(float(v) for v in a.stickman[3:])
    else:
        r_ctrl, t_ctrl = ptgt_deck.stickman_length_6d(cfg, a.stickman[:3], *a.stickman[3:])
    r, th, lug = ptgt_deck.stickman_6d(r_ctrl, t_ctrl, n=int(cfg["targetPS_numberOfPlates"]))
    if th.min() < MIN_PLATE_MM or r.min() <= 0:
        raise ValueError(f"Stickman profile r {r_ctrl}, t {t_ctrl} reaches a plate thinner than {MIN_PLATE_MM} mm "
                         "or a radius <= 0")
    ends = 2.0 * (float(cfg["targetPS_supportRingLength"]) + 2.0 * float(cfg["targetPS_spacerHalfLength"]))
    return r_ctrl, t_ctrl, r, th, lug, ends + float(lug.sum())


def design_record(a):
    """The design as recorded with its numbers."""
    if getattr(a, "stickman", None) is None:
        return dict(rod=list(a.rod))
    r_ctrl, t_ctrl, *_, length = stickman_plates(a)
    form = getattr(a, "stickman_form", "length")
    return dict(**({} if form == "length" else dict(stickman_form=form)), stickman=list(a.stickman),
                r_ctrl=list(r_ctrl), t_ctrl=list(t_ctrl), length_mm=length)


def chain_argv(a, out):
    """ptgt_chain_jax arguments for one rod (the validated PS configuration)."""
    e = ENVELOPE
    argv = ["--bank", a.bank, "--map", a.ps_map, "--env-z", *map(str, e["env_z"]), "--env-r", *map(str, e["env_r"]),
            "--z-min", str(e["z_min"]), "--r-plane", str(e["r_plane"]), "--z-plane", str(e["z_plane"]),
            *design_argv(a), "--point", "0", "--pot", str(a.pot), "--warm-pot", "0",
            "--pool", str(a.pool or POOL[a.platform]), "--steps", "64", "--dtype", a.dtype, "--seed", str(a.seed),
            "--slab-bank", a.slab_bank, "--out", str(out)]
    for s in SLABS:
        argv += ["--slab", *map(str, s)]
    return argv


def design_argv(a):
    """The chain's target arguments: the rod, or the Stickman file and its 6D profile."""
    if getattr(a, "stickman", None) is None:
        return ["--rod", *map(str, a.rod)]
    r_ctrl, t_ctrl, *_ = stickman_plates(a)
    return ["--stickman", a.stickman_geom, "--stickman-6d", *map(repr, (*r_ctrl, *t_ctrl)), "--material",
            STICKMAN_MATERIAL]


def tsdevice_argv(a, reference, out):
    return ["--reference", str(reference), "--gdml", a.gdml, "--field-config", a.field_config,
            "--offline-root", a.offline_root, "--maps", a.maps, "--ds-geom", a.ds_geom,
            "--ds-offline-root", a.ds_offline_root or a.offline_root, "--ds-map", a.ds_map,
            "--seed", str(TS_SEED), "--dtype", a.dtype, "--out", str(out),
            # the TS transported on every platform: design points stay comparable across CPU and GPU (the CPU
            # default draws the TS stage from the TS library, trained on the Run 1A target's TS entrances)
            "--approx", "ts_transport_library=transport"] + (
                ["--pool", str(TS_POOL[a.platform])] if TS_POOL[a.platform] else [])


def states(a, key, run_chain):
    """(reference path, cached, chain seconds): the cached TS-entrance states of this design, made if missing."""
    d = Path(a.cache) / key
    ref = d / "reference.npz"
    if ref.exists() and (d / "key.json").exists():
        return ref, True, 0.0
    tmp = Path(a.cache) / f".{key}.{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    run_chain(chain_argv(a, tmp / "reference.npz"))
    dt = time.perf_counter() - t0
    (tmp / "key.json").write_text(json.dumps(dict(key=key, **design_record(a), pot=a.pot, seed=a.seed, dtype=a.dtype,
                                                  chain_s=dt), indent=1))
    try:
        os.replace(tmp, d)            # atomic publish; a concurrent writer of the same design wins harmlessly
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    return ref, False, dt


def metrics(reference, ts_out, cached, chain_s, ts_s, batch=None, plates=None):
    """The point's numbers: stops per POT (Poisson error: the reference is one shard), the TS-entrance yields and the
    target's peak heat (largest deposit per gram in a local-z slice per POT, Gy/POT; an upper bound, see
    ptgt_chain.heat_summary) when the chain recorded it. batch: this reference's position in a tsdevice pass over
    several references (ptgt_queue): only its rows of ts_out count. plates (a Stickman design: stickman_plates) adds
    the peak plate dose as the Mu2eBO plate study defines it (the deposit in the plate's pitch over its core mass
    pi rOut^2 t rho, max over plates, Gy/POT; the chain's heat slices are the plate pitches), its plate, the board-
    calibrated display value (DOSE_CAL), the length and the mu+- reaching the DS plane (TS5 exit) per POT."""
    import numpy as np
    with np.load(reference) as r:
        pot = float(r["parent_shard_event_counts"].sum())
        pdg = r["pdg"]
        heat = json.loads(str(r["build_meta"][0])).get("heat") if "build_meta" in r.files else None
    with np.load(ts_out) as o:
        rows = slice(None) if batch is None else o["batch"] == batch
        if batch is not None and int(np.sum(rows)) != len(pdg):
            raise ValueError(f"{ts_out}: batch {batch} has {int(np.sum(rows))} rows, the reference {len(pdg)}")
        stop = o["ds_fate"][rows] == 1
        mu_minus = o["pdg_ds"][rows] == 13
        ts5_mu = float(np.sum((o["ts_fate"][rows] == 1) & (np.abs(o["ts_pdg"][rows]) == 13))) if "ts_fate" in o.files else None
    n = float(stop.sum())
    sig = float(np.isin(pdg, TS_SIGNAL).sum())
    extra = {}
    if plates is not None:
        if not heat:
            raise ValueError(f"{reference}: no heat summary for the plate dose")
        r_ctrl, t_ctrl, r, th, lug, length = plates
        mev = np.asarray(heat["slice_MeV_per_g_per_pot"]) * np.asarray(heat["mass_g"])      # MeV/POT per slice
        if mev.size < r.size + 2:
            raise ValueError(f"{reference}: {mev.size} heat slices for {r.size} plates")
        from beamfastsim import ptgt_device
        dose = mev[1:1 + r.size] / (np.pi * r ** 2 * th * STICKMAN_RHO * 1e-3) * ptgt_device.MEV_PER_G_TO_GY
        k = int(np.argmax(dose))
        extra = dict(peak_plate_dose_Gy_per_pot=float(dose[k]), peak_plate=float(k),
                     peak_plate_dose_board_Gy_per_pot=float(DOSE_CAL[0] * dose[k] ** DOSE_CAL[1]), length_mm=float(length),
                     t0=float(t_ctrl[0]), t1=float(t_ctrl[1]), t2=float(t_ctrl[2]),
                     ts5_mu_pm_per_pot=(ts5_mu / pot) if ts5_mu is not None else float("nan"))
    return dict(**extra, stops_per_pot=n / pot, stops_per_pot_err=max(n, 1.0) ** 0.5 / pot,
                mu_minus_stops_per_pot=float((stop & mu_minus).sum()) / pot, stops=n, pot=pot,
                ts_entrances=float(len(pdg)), ts_mu_minus_pi_minus_per_pot=sig / pot,
                ts_mu_minus_pi_minus_per_pot_err=max(sig, 1.0) ** 0.5 / pot, ts_mu_pi_per_pot=len(pdg) / pot,
                cached=float(cached), chain_s=float(chain_s), ts_s=float(ts_s),
                **({} if not heat else dict(peak_heat_Gy_per_pot=float(heat["peak_Gy_per_pot"]),
                                            peak_heat_Gy_per_pot_err=float(heat["peak_Gy_err"]),
                                            target_edep_MeV_per_pot=float(heat["total_MeV_per_pot"]))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rod", nargs=4, type=float, metavar=("TLENGTH", "R_UP", "R_MID", "R_DN"))
    ap.add_argument("--stickman", nargs=6, type=float, metavar=("R0", "R1", "R2", "LENGTH", "A0", "A2"),
                    help="a Stickman design (see STICKMAN_MATERIAL) instead of a rod; needs --stickman-geom")
    ap.add_argument("--stickman-t", nargs=6, type=float, metavar=("R0", "R1", "R2", "T0", "T1", "T2"),
                    help="a Stickman design by its radius and thickness control points (Mu2eBO prodtarget6d)")
    ap.add_argument("--stickman-geom", help="the Offline Stickman geometry file (ProductionTarget_Stickman_v1_0.txt)")
    ap.add_argument("--pot", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    ap.add_argument("--platform", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--pool", type=int, help="device lanes (default: POOL of the platform)")
    ap.add_argument("--queue", help="hand the design to a ptgt_queue worker through this directory and wait for its "
                                    "result (the other inputs are the worker's)")
    ap.add_argument("--data-sha256", help="with --queue: JSON {file: sha256} the worker's data must match")
    ap.add_argument("--wait-s", type=float, default=None, help="with --queue: give up after this many seconds")
    ap.add_argument("--bank")
    ap.add_argument("--slab-bank")
    ap.add_argument("--ps-map", help="PS field map .header (the .bin next to it)")
    ap.add_argument("--cache", help="directory of the cached TS-entrance states")
    ap.add_argument("--gdml")
    ap.add_argument("--field-config")
    ap.add_argument("--offline-root")
    ap.add_argument("--maps")
    ap.add_argument("--ds-geom")
    ap.add_argument("--ds-offline-root")
    ap.add_argument("--ds-map")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if sum(v is not None for v in (a.rod, a.stickman, a.stickman_t)) != 1:
        ap.error("give exactly one of --rod, --stickman and --stickman-t")
    a.stickman_form = "t" if a.stickman_t is not None else "length"
    if a.stickman_t is not None:
        a.stickman = a.stickman_t
    if a.pot < 1 or (a.rod is not None and min(a.rod) <= 0) or (a.stickman is not None and min(a.stickman) <= 0):
        ap.error("need --pot >= 1 and a positive design")
    if a.queue:
        from beamfastsim import ptgt_queue
        shape = (dict(rod=list(a.rod)) if a.rod is not None else
                 dict(family=STICKMAN_FAMILY[a.stickman_form], stickman=list(a.stickman)))
        req = dict(**shape, pot=a.pot, seed=a.seed, dtype=a.dtype, platform=a.platform,
                   data_sha256=json.loads(a.data_sha256) if a.data_sha256 else None)
        m = ptgt_queue.submit_and_wait(a.queue, req, a.out, wait_s=a.wait_s)
        print(json.dumps(m))
        return
    missing = [k for k in ("bank", "slab_bank", "ps_map", "cache", "gdml", "field_config", "offline_root", "maps",
                           "ds_geom", "ds_map") if getattr(a, k) is None]
    if a.stickman is not None and not a.stickman_geom:
        missing.append("stickman_geom")
    if missing:
        ap.error("without --queue these are required: " + ", ".join("--" + k.replace("_", "-") for k in missing))
    os.environ.setdefault("JAX_PLATFORMS", "cuda" if a.platform == "gpu" else "cpu")   # before jax is imported
    from beamfastsim import ptgt_chain_jax, ptgt_device, tsdevice
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bank_hash = ptgt_device.Bank.load(a.bank).lib.content_hash
    slab_hash = ptgt_device.Bank.load(a.slab_bank).lib.content_hash
    key = design_key(a.rod, a.pot, a.seed, a.dtype, bank_hash, slab_hash, field_map_sha(a.ps_map),
                     stickman=a.stickman, geom_sha=_sha256(a.stickman_geom) if a.stickman is not None else None,
                     stickman_form=a.stickman_form)
    ref, cached, chain_s = states(a, key, ptgt_chain_jax.main)
    t0 = time.perf_counter()
    tsdevice.main(tsdevice_argv(a, ref, out / "tsdevice.npz"))
    ts_s = time.perf_counter() - t0
    m = metrics(ref, out / "tsdevice.npz", cached, chain_s, ts_s,
                plates=stickman_plates(a) if a.stickman is not None else None)
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    import numpy as np
    with np.load(out / "tsdevice.npz") as o:    # the TS run's approximation levels (e.g. ts_vacuum_step)
        ts_approx = json.loads(str(o["meta"])).get("approximations") if "meta" in o.files else None
    (out / "point.json").write_text(json.dumps(dict(key=key, **design_record(a), pot=a.pot, seed=a.seed, dtype=a.dtype,
                                                    platform=a.platform, bank=bank_hash, slab_bank=slab_hash,
                                                    ts_approximations=ts_approx, metrics=m), indent=1))
    (out / "tsdevice.npz").unlink()   # per-muon output: the point keeps its numbers only
    print(json.dumps(m))


if __name__ == "__main__":
    main()
