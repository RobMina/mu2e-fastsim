"""Compare mu2efastsim.eslab with a Geant4 electron-gun slab reference (Mu2eG4 readback files; the comparison itself is
hepsimkernels.slabcompare).

Reference layout (one directory per case, one or more chunkNN/ subdirectories): `case.json` (material, thickness_mm,
T_MeV, pdg, events, seed, msc), `job.log` (the Geant4 couple table, from which the production cuts are read) and
`foil.root` with the Mu2eG4StudyReadBack `readback/tpart` tree: a slab of thickness t centred on z = 0 in a vacuum
world, a fixed-energy gun along +z, every secondary killed after its first step. The primary's end point and momentum
at the world boundary give its fate (transmitted, reflected, stopped inside, annihilated) and, straight back to the
slab face, its exit angle and lateral displacement; its brem photons (process code 16), delta rays (17) and
annihilation photons (2) are its direct children.

Each observable is compared with a two-sample chi2 on shared bins, sum (sqrt(m/n) a - sqrt(n/m) b)^2 / (a + b) over
bins with entries, which is chi2-distributed with one degree of freedom per bin when both samples come from the same
distribution. Usage:
    python3 -m mu2efastsim.eslab_g4 CASE_DIR [CASE_DIR ...] [--msc] [--no-annihilation] [--events N] [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from hepsimkernels import slabcompare
from hepsimkernels.slabcompare import (ME, UNIT, Sample, chi2, chi2_bins, compare_samples, cuts_from_log,  # noqa: F401
                                       quantile_edges, run_fast, summary, table)  # (moved there; names kept)

from . import emsc

CODE = {"annihil": 2, "eBrem": 16, "eIoni": 17, "primary": 56}
BRANCHES = ["evt", "trk", "pdg", "code", "parent_id", "p", "px", "py", "pz", "x", "y", "z", "pstop", "pxstop",
            "pystop", "pzstop", "xstop", "ystop", "zstop", "codestop", "endvol"]


def read_g4(chunks, thickness):
    """Concatenate the chunks of one Geant4 case into a Sample."""
    import uproot
    parts, off = [], 0
    for d in chunks:
        t = uproot.open(Path(d) / "foil.root")["readback/tpart"].arrays(BRANCHES, library="np")
        n = json.loads((Path(d) / "case.json").read_text())["events"]
        ev = t["evt"].astype(np.int64)
        ev = ev - ev.min()
        prim = (t["code"] == CODE["primary"]) & (t["trk"] == 1)
        if prim.sum() != n or np.unique(ev[prim]).size != n:
            raise ValueError(f"{d}: {prim.sum()} primaries for {n} events")
        order = np.argsort(ev[prim])
        g = {k: t[k][prim][order].astype(float) for k in BRANCHES}
        pst = np.maximum(g["pstop"], 1e-30)
        dirn = np.stack([g["pxstop"], g["pystop"], g["pzstop"]], axis=1) / pst[:, None]
        inside = g["endvol"] != 0
        annih = inside & (g["codestop"] == CODE["annihil"]) & (g["pstop"] > 0)   # in flight
        refl = ~inside & (dirn[:, 2] < 0)
        trans = ~inside & ~refl
        texit = np.where(inside, 0.0, np.sqrt(g["pstop"] ** 2 + ME * ME) - ME)
        face = np.where(refl, -thickness / 2, thickness / 2)
        lever = (g["zstop"] - face) / np.where(dirn[:, 2] != 0, dirn[:, 2], 1.0)
        x = g["xstop"] - lever * dirn[:, 0]
        y = g["ystop"] - lever * dirn[:, 1]
        child = t["parent_id"] == 1
        p = t["p"].astype(float)
        theta = np.arctan2(np.hypot(t["px"].astype(float), t["py"].astype(float)), t["pz"].astype(float))
        sec = {}
        for name, code, pdg in (("photons", CODE["eBrem"], 22), ("deltas", CODE["eIoni"], 11),
                                ("annihilation", CODE["annihil"], 22)):
            m = child & (t["code"] == code) & (t["pdg"] == pdg)
            e = p[m] if pdg == 22 else np.sqrt(p[m] ** 2 + ME * ME) - ME
            sec[name] = (ev[m] + off, e, theta[m])
        parts.append(dict(T=texit, trans=trans, refl=refl, stop=inside & ~annih, annih=annih,
                          theta=np.arctan2(np.hypot(g["pxstop"], g["pystop"]), g["pzstop"]), r=np.hypot(x, y), sec=sec,
                          n=n))
        off += n
    return _merge(parts)


def _merge(parts):
    out = Sample(n=sum(p["n"] for p in parts))
    for k in ("T", "trans", "refl", "stop", "annih", "theta", "r"):
        out[k] = np.concatenate([p[k] for p in parts])
    out["sec"] = {name: tuple(np.concatenate([p["sec"][name][i] for p in parts]) for i in range(3))
                  for name in parts[0]["sec"]}
    return out


def compare(case_dir, msc=True, annihilation=True, events=None, seed=None, **kw):
    """Report of one Geant4 case directory against the fast slab (hepsimkernels.slabcompare.compare_case)."""
    return slabcompare.compare_case(*_side(case_dir), msc, annihilation, events, seed, **kw)


def _side(case_dir):
    """(case, Geant4 Sample, tcut, kcut) of one case directory."""
    chunks = sorted(str(p) for p in Path(case_dir).glob("chunk*") if (p / "foil.root").exists())
    case = json.loads((Path(chunks[0]) / "case.json").read_text())
    kcut, tcut = cuts_from_log((Path(chunks[0]) / "job.log").read_text(), case["material"])
    return case, read_g4(chunks, case["thickness_mm"]), tcut, kcut


def loss_pair(dir_a, dir_b, msc=True, events=None, seed=None):
    """Loss of transmitted primaries in two cases of the same slab (hepsimkernels.slabcompare.loss_pair)."""
    return slabcompare.loss_pair(_side(dir_a), _side(dir_b), msc=msc, events=events, seed=seed)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m mu2efastsim.eslab_g4")
    ap.add_argument("cases", nargs="+", help="Geant4 case directories, or report JSON files with --table")
    ap.add_argument("--table", action="store_true", help="print a markdown table of report JSON files")
    ap.add_argument("--msc", action="store_true", help="fast arm with multiple scattering")
    ap.add_argument("--no-annihilation", action="store_true")
    ap.add_argument("--events", type=int, help="fast-arm primaries (default: as many as Geant4)")
    ap.add_argument("--seed", type=int, help="fast-arm seed (default: the case's)")
    ap.add_argument("--max-step", type=float, help="fast-arm msc step cap [mm] (default: thickness / 10)")
    ap.add_argument("--hard-per-step", type=float, help="fast-arm least hard collisions per msc step cap")
    ap.add_argument("--mott", choices=("table", "mckinley", "none"), help="e- Mott factor on hard collisions "
                    "(default: emsc.MOTT); mckinley and none are diagnostics")
    ap.add_argument("--pair", action="store_true", help="loss_pair of the two case directories given")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.pair:
        text = json.dumps(loss_pair(*a.cases, msc=a.msc, events=a.events, seed=a.seed), indent=1)
        print(text)
        if a.out:
            Path(a.out).write_text(text)
        return
    if a.mott:
        emsc.MOTT = a.mott
    if a.table:
        print(table([r for c in a.cases for r in (lambda x: x if isinstance(x, list) else [x])(
            json.loads(Path(c).read_text()))]))
        return
    kw = {k: v for k, v in (("max_step", a.max_step), ("hard_per_step", a.hard_per_step)) if v is not None}
    rep = [compare(c, a.msc, not a.no_annihilation, a.events, a.seed, **kw) for c in a.cases]
    text = json.dumps(rep, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
