"""Fidelity cost and speed of W10's `photonuclear` switch (library vs mean_loss), at the secondary level.

Fidelity cost of ``mean_loss``: the e+-/gamma above the 80 MeV secondary cut, and in the CE window (95-110 MeV), that
the muon's photonuclear interactions make and ``mean_loss`` leaves out, as a share of everything the muon makes there
(muIoni, muBrems, muPairProd and muonNuclear), per mm of material at fixed muon energies. Rates are Geant4's
(hepsimkernels.musecondaries, .munuclear); the per-interaction multiplicities and the window shares come from
`--draws` sampled interactions per process.

Speed: the NumPy reference (cosmicfastsim.weights.run_muon, analog, no decays) through a path of material, per muon,
with each level. The device cost is measured with the transport.

    python3 -m cosmicfastsim.bench_photonuclear --out summary.json
"""
import argparse
import json
import time

import numpy as np

from hepsimkernels import materials as M
from hepsimkernels import munuclear as N

from . import split as SP
from . import weights as W

CE_WINDOW = (95.0, 110.0)
MATERIALS = {"Al": M.ALUMINIUM, "Cu": M.COPPER, "Pb": M.LEAD}
TKIN_GEV = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


def per_mm(rng, mat, tkin, cut, draws, lib):
    """Secondaries per mm above the cut and in the CE window, per process (muIoni, muBrems, muPairProd, muonNuclear)."""
    lam = W.rates(mat, tkin, cut)
    out = {}
    for p, name in enumerate(SP.PROCESSES):
        _, ke, _, _ = W.draw(rng, mat, p, tkin, [0.0, 0.0, 1.0], draws, cut)
        above = (ke > cut).sum() / draws
        win = ((ke > CE_WINDOW[0]) & (ke < CE_WINDOW[1])).sum() / draws
        out[name] = (lam[p] * above, lam[p] * win)
    rate = float(N.nuclear_rate_per_mm(mat, np.array([tkin]))[0])
    above = win = 0
    for _ in range(draws):
        _, _, ke, _ = W.nuclear(rng, mat, tkin, [0.0, 0.0, 1.0], cut, -1, lib)
        above += ke.size
        win += int(((ke > CE_WINDOW[0]) & (ke < CE_WINDOW[1])).sum())
    out[W.NUCLEAR] = (rate * above / draws, rate * win / draws)
    return out


def speed(rng, mat, tkin, length, n, lib):
    path = W.Path.line([(0, "Elsewhere", length)])
    t = {}
    for level in W.PHOTONUCLEAR:
        W.run_muon(rng, [mat], path, tkin, scheme="analog", decays=False, photonuclear=level, nuc_lib=lib)
        t0 = time.perf_counter()
        for _ in range(n):
            W.run_muon(rng, [mat], path, tkin, scheme="analog", decays=False, photonuclear=level, nuc_lib=lib)
        t[level] = (time.perf_counter() - t0) / n
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--speed-muons", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    lib = N.library()
    cut = SP.SOFT_KILL_KE
    rows = []
    for mname, mat in MATERIALS.items():
        for tg in TKIN_GEV:
            r = per_mm(rng, mat, tg * 1e3, cut, a.draws, lib)
            tot = [sum(v[i] for v in r.values()) for i in (0, 1)]
            rows.append(dict(material=mname, tkin_gev=tg,
                             per_mm={k: {"above_cut": v[0], "ce_window": v[1]} for k, v in r.items()},
                             nuclear_share_above_cut=r[W.NUCLEAR][0] / tot[0] if tot[0] > 0 else 0.0,
                             nuclear_share_ce_window=r[W.NUCLEAR][1] / tot[1] if tot[1] > 0 else 0.0))
            print(f"{mname} {tg:7.1f} GeV: muonNuclear share above cut {rows[-1]['nuclear_share_above_cut']:.4f}, "
                  f"in the CE window {rows[-1]['nuclear_share_ce_window']:.4f}", flush=True)
    sp = {f"{t:g}GeV": speed(rng, M.ALUMINIUM, t * 1e3, 1000.0, a.speed_muons, lib) for t in (3.0, 30.0)}
    for k, v in sp.items():
        print(f"reference, 1 m Al, {k}: library {v['library'] * 1e3:.2f} ms/muon, mean_loss "
              f"{v['mean_loss'] * 1e3:.2f} ms/muon", flush=True)
    with open(a.out, "w") as f:
        json.dump(dict(cut_mev=cut, ce_window_mev=CE_WINDOW, draws=a.draws, rows=rows,
                       reference_seconds_per_muon_1m_al=sp, library=N.LIB_NAME), f, indent=1)


if __name__ == "__main__":
    main()
