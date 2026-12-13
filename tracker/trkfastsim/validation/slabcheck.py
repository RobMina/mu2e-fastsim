"""slabcheck -- the stage C world transport on one concrete slab, against Geant4 (art/run_slab.sh, g4study ConstructEnvBox).

The fast arms and observables are hepsimkernels.muslabcompare; this module reads the Mu2e g4study slab dumps and drives
the comparison.

The fast arm sends mu- at normal incidence through one G4_CONCRETE box (the study geometry has NIST materials only) with the exact stage C functions
(transport.world_loss for the sliced energy loss and the band inputs, transport.msc_to_plane for the correlated
scattering with or without the per-band |p|, the single-scattering tail on or off). The slab is split into `--nbands`
equal bands, as the height bands of the real world. Muons travel along -y (the transport's convention); G4 muons
travel along +z and are rotated onto the same frame. Per (thickness, |p|): survival, exit |p| (median, q10, q90, binned
ratio), exit space angle (q50, q90, q99), lateral displacement at the exit face (q50, q90) and its correlation with the
angle in one transverse plane.

    slabcheck G4_SLAB.root [...] --outdir DIR [--nbands 4] [--nmu 100000]

--model interior: the fast arm is the tracker-interior kink (steps.slab_group: the code path of TrackerInterior.transport
for one support segment: Highland increment on the group's x/X0, lever arm at mid-segment, tail), on a slab of the NIST
material of the G4 run (--material, default: the input's parent directory name, e.g. slab/G4_Cu/). Per point: the
plane-projected exit angle (both planes pooled), width = half the 16-84 % range, q90 and q99 of |angle|, G4/fast ratios.

    slabcheck "slab/G4_Al/slab.*.root" "slab/G4_Cu/slab.*.root" --model interior --outdir DIR

This is a single unsplit group at the exit momentum; it does not validate support-segment splitting, straw crossings,
or production transport. Effective settings are recorded in slabcheck_interior.json.
"""
import json
import os
import re

import numpy as np

from hepsimkernels import muslabcompare as msc_slab
from hepsimkernels.muslabcompare import G4_CONCRETE, VARIANTS, fast  # noqa: F401  (moved there; names kept)
from mu2efastsim import materials, stats
from trkfastsim import tables as T

RHO = G4_CONCRETE.rho
_TAG = re.compile(r"t(\d+(?:\.\d+)?)_p(\d+)")
_slab_world = msc_slab.slab_world
_project = msc_slab.project
_summ = msc_slab.summarise
_wq = msc_slab.projected_width


def g4(path):
    """Primary muon end state from the slab dump: alive (left through the exit face), |p|, direction, position, in the
    fast frame (G4 +z -> -y, G4 x -> x, G4 y -> z), positions relative to the gun point (1 um before the entry face)."""
    pa = T.read(path, "particles")
    m = pa[(pa.isprim == 1) & (pa.pdg.abs() == 13)]
    pe = m[["epx", "epy", "epz"]].to_numpy(float)
    xe = m[["ex", "ey", "ez"]].to_numpy(float)
    p = np.linalg.norm(pe, axis=1)
    alive = pe[:, 2] > 0                                    # still moving forward when it left the world
    rot = lambda v: np.c_[v[:, 0], -v[:, 2], v[:, 1]]
    x0 = m[["sx", "sy", "sz"]].to_numpy(float)
    return alive, p, rot(pe) / np.maximum(p, 1e-30)[:, None], rot(xe - x0)   # entry face (gun point) at y = 0


def _proj_g4(path):
    """G4 primary end state, projected exit angles [n, 2] (rad) of the muons that left through the exit face, and |p|."""
    pa = T.read(path, "particles")
    m = pa[(pa.isprim == 1) & (pa.pdg.abs() == 13)]
    pe = m[["epx", "epy", "epz"]].to_numpy(float)
    ok = pe[:, 2] > 0
    pe = pe[ok]
    return np.c_[np.arctan2(pe[:, 0], pe[:, 2]), np.arctan2(pe[:, 1], pe[:, 2])], np.linalg.norm(pe, axis=1), int(len(m))


def run_interior(inputs, outdir, nmu=30000, seed=1, material=None, tail_k=None):
    from trkfastsim.sim import steps as st
    rows = []
    for path in T.expand(inputs):
        mt = _TAG.search(os.path.basename(path))
        if not mt:
            continue
        name = material or os.path.basename(os.path.dirname(os.path.abspath(path)))
        mat = materials.BY_NAME[name]
        tg, pm = float(mt.group(1)), int(mt.group(2))
        gth, gp, ng = _proj_g4(path)
        rng = np.random.default_rng([int(seed), int(round(tg * 1000)), pm])
        row, why = msc_slab.interior_row(st.slab_group, name, mat, tg, pm, gth, ng, rng, nmu, tail_k=tail_k)
        if why == "g4_stops":                   # muons stop in the slab: no width to compare
            print(f"# {name} t{tg} p{pm}: {len(gp)} of {ng} G4 muons leave the slab, skipped")
            continue
        if why == "fast_stops":
            print(f"# {name} t{tg} p{pm}: fast muons stop in the slab, skipped")
            continue
        rows.append(row)
    rows.sort(key=lambda r: (r["material"], r["xx0"], r["p_MeV"]))
    os.makedirs(outdir, exist_ok=True)
    out = {"rows": rows, "settings": {"model": "interior", "scattering_momentum": "exit",
            "segment_model": "single_unsplit_group", "nmu": int(nmu), "seed": int(seed), "tail_k": tail_k}}
    with open(os.path.join(outdir, "slabcheck_interior.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("material x/X0 p | width q90 q99 G4 [mrad] | G4/fast width q90 q99 | surv G4 fast")
    for r in rows:
        print(f"{r['material']:6s} {r['xx0']:5.2f} {r['p_MeV']:5d} | " + " ".join(f"{v:6.2f}" for v in r["g4"])
              + " | " + " ".join(f"{v:.3f}" for v in r["ratio"]) + f" | {r['surv_g4']:.3f} {r['fast_surv']:.3f} | pexit {r['p_exit_frac']:.2f}")
    print(f"wrote {os.path.join(outdir, 'slabcheck_interior.json')}")
    return out


def run(inputs, outdir, nbands=4, nmu=100000, seed=1, model="world", material=None, **kw):
    outdir = outdir or "plots/slabcheck"
    if model == "interior":
        return run_interior(inputs, outdir, nmu=nmu, seed=seed, material=material)
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for path in T.expand(inputs):
        mt = _TAG.search(os.path.basename(path))
        if not mt:
            continue
        tg, pm = int(mt.group(1)), int(mt.group(2))   # integer g/cm2 of the concrete runs
        thick = tg / RHO * 10.0
        ga, gp, gd, gx = g4(path)
        gx = _project(gx, gd, thick)
        ref = _summ(ga, gp, gd, gx)
        row = {"g_cm2": tg, "p_MeV": pm, "thick_mm": thick, "g4": ref}
        for name, sl, tl, tk, cs in VARIANTS:
            rng = np.random.default_rng([int(seed), tg, pm])
            ok, p, d, pos = fast(rng, pm, thick, int(nmu), nbands=int(nbands), sliced=sl, tail=tl, tail_k=tk, core_scale=cs)
            f = _summ(ok, p, d, pos)
            for k in ("_p", "_ang", "_lat"):
                if len(f[k]) > 100 and len(ref[k]) > 100:
                    f[k[1:] + "_band"] = stats.ratio_band(f[k], ref[k], min_ref=100)["max_abs_dev_minus_2sigma"]
            row[name] = f
        rows.append(row)
    rows.sort(key=lambda r: (r["g_cm2"], r["p_MeV"]))
    clean = [{k: ({kk: vv for kk, vv in v.items() if not kk.startswith("_")} if isinstance(v, dict) else v)
              for k, v in r.items()} for r in rows]
    with open(os.path.join(outdir, "slabcheck.json"), "w") as fh:
        json.dump(clean, fh, indent=1)
    print(f"{'g/cm2':>5} {'p':>5} | {'surv G4':>7} {'fast':>6} | {'p50 G4':>7} {'fast':>7} | "
          f"{'ang q50/q90/q99 G4 [mrad]':>26} {'fast':>20} {'noslice':>20} {'notail':>20} | {'lat q90 G4':>10} {'fast':>6}")
    print("angle quantiles relative to G4 (fast / G4 - 1) for each variant: q50 q90 q99")
    for r in clean:
        g = r["g4"]["angle_mrad_q50_q90_q99"]
        if not g:
            continue
        cells = []
        for name, *_ in VARIANTS:
            f = r[name]["angle_mrad_q50_q90_q99"]
            cells.append(f"{name}: " + " ".join(f"{a / b - 1:+.2f}" for a, b in zip(f, g)) if f else f"{name}: -")
        print(f"{r['g_cm2']:>5} {r['p_MeV']:>5} | " + " | ".join(cells))
    for r in clean:
        g, f, ns, nt = r["g4"], r["fast"], r["fast_noslice"], r["fast_notail"]
        fa = lambda x: "/".join(f"{v:.0f}" for v in x.get("angle_mrad_q50_q90_q99", [])) or "-"
        print(f"{r['g_cm2']:>5} {r['p_MeV']:>5} | {g['survival']:>7.3f} {f['survival']:>6.3f} | "
              f"{(g['p_q10_q50_q90'] or [0, 0])[1]:>7.0f} {(f['p_q10_q50_q90'] or [0, 0])[1]:>7.0f} | "
              f"{fa(g):>26} {fa(f):>20} {fa(ns):>20} {fa(nt):>20} | "
              f"{(g['lateral_mm_q50_q90'] or [0, 0])[1]:>10.1f} {(f['lateral_mm_q50_q90'] or [0, 0])[1]:>6.1f}")
    print(f"wrote {os.path.join(outdir, 'slabcheck.json')}")
