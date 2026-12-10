"""CRV-induced deadtime of a design: a factorised rate model (method F), not a simulation.

The fast chain has no beam-induced (neutron, gamma) CRV simulation. This model carries the stock deadtime of the
nominal design to other designs with two components per sector s, each calibrated at the nominal design:
  accidental  R_acc = n_roads x C(N, k) x k x (m lambda)^k x tau^(k-1), with lambda = phi_s kappa (V / V_0)
              (Y / Y_0)^beta the singles rate of one counter (V counter volume, Y expected PE per MeV over the PE
              threshold relative to stock, beta the threshold exponent of the deposit spectrum), m = 2 counters per road (same plus adjacent), tau the
              sector's coincidence window, n_roads the counters per layer;
  correlated  R_cor = psi_s kappa (A / A_0) prod over absorber gaps exp(-a / lambda_att), multi-layer showers that
              cross the stack, attenuated by the absorbers (1 MeV photon attenuation lengths).
Deadtime (uniform signal t0 over the live window) = 1 - exp(-dt_veto x sum_s (R_acc + R_cor)).
Calibration: per-sector stock deadtime fractions D_s and the accidental share f_acc fix phi_s and psi_s; kappa is the
beam-intensity scenario. Without a calibration file only the rate ratio to the nominal design is defined
(uniform per sector area): ``rate_ratio``.
Triangular prisms (module.py): V is the prism volume (half the bounding box), the sector area counts each prism's
half base (the prisms tile the layer at a pitch of half a width), n_roads the prisms per layer; the road keeps m = 2
counters. The model is not calibrated for prisms (nor in k: its k dependence is under revision).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

ATTEN_MM = {"G4_Al": 61.0, "MildSteel": 21.0, "G4_Pb": 13.0, "G4_POLYETHYLENE": 150.0}   # 1 MeV photons (XCOM)


@dataclass(frozen=True)
class DeadtimeConfig:
    kappa: float = 1.0          # beam intensity relative to the calibration
    f_acc: float = 0.5          # accidental share of the nominal deadtime
    beta: float = 1.0           # singles ~ (light yield)^beta
    roads: int = 2              # counters per layer in one road
    dt_veto: float = 150.0      # ns: veto window after a coincidence


def sector_terms(dg, sector_cuts, ly_per_mev, stock_required, thr_ratio=None):
    """Per sector with counters: (n_roads, N, k, tau, counter volume [mm^3], sector area [mm^2], absorber
    transmission).
    k follows dg.design.coincidence_layers (veto.required_layers); thr_ratio [nsec]: design PE threshold over the
    stock threshold (a higher threshold acts like a lower light yield on the singles rate)."""
    from .veto import required_layers
    out = []
    for s, name in enumerate(dg.sector_names):
        b = dg.sector == s
        if not b.any():                  # a sector emptied by a module swap (swap.py): no counters, no rate
            continue
        nl = int(dg.n_layers[s])
        k = int(required_layers(nl, stock_required[name], dg.design.coincidence_layers, dg.design.spare_layers))
        n_roads = int(b.sum() // nl)
        vol = float(np.prod(2 * dg.halflen[b][0]))
        area = float((4 * dg.halflen[b][:, 1] * dg.halflen[b][:, 2]).sum() / nl)
        if dg.orient is not None and dg.orient[np.flatnonzero(b)[0]] != 0:     # prisms: half box, pitch w / 2
            vol, area = 0.5 * vol, 0.5 * area
        ab = dg.abs_sector == s
        nmod = int(dg.module[b].max()) + 1
        gaps = 2 * dg.abs_halflen[ab][:, 0][: max(len(dg.abs_halflen[ab]) // max(nmod, 1), 0)]
        trans = float(np.exp(-gaps.sum() / ATTEN_MM.get(dg.absorber_material, 61.0)))
        out.append(dict(name=name, n_roads=n_roads, N=nl, k=k, tau=float(sector_cuts[name].max_dt), vol=vol,
                        area=area, trans=trans,
                        ly=float(ly_per_mev[s]) / (1.0 if thr_ratio is None else float(thr_ratio[s]))))
    return out


def _acc(t, lam, roads):
    return t["n_roads"] * math.comb(t["N"], t["k"]) * t["k"] * (roads * lam) ** t["k"] * t["tau"] ** (t["k"] - 1)


GROUPS = ("R", "L", "T", "E", "U", "D", "C")
TYPE_GROUP = {1: "R", 2: "L", 3: "T", 4: "E", 5: "U", 6: "D", 7: "C"}   # crs.sectorType -> group


def type_groups(counters):
    """{sector: group} from a counters file or text: crs.sectorType 1-7 = R, L, T, E, U, D, C (other types:
    "type<t>"). Placed filler and segment sectors carry their parent's crs.sectorType, so they land in its group."""
    from .fom import sector_type_groups
    out = {}
    for n, t in sector_type_groups(counters):
        k = int(t[len("type"):])
        out[n] = TYPE_GROUP.get(k, t)
    return out


def group_of(name, groups=None):
    """Sector-type group of a sector: from ``groups`` ({sector: group}, type_groups) when it holds the sector, else
    the name's leading letter (a fallback for synthetic layouts without crs.sectorType)."""
    return groups[name] if groups and name in groups else name[0]


def _calibrated_rates(calibration, names, k0, k, n0, n, dt_veto):
    """Per sector: (stock-design rate R0 at the base k, the stock design's rate at its own k, base k, k source).
    Schema 2 ({"sector": {name: {"k": {k: fraction}, "f_acc": share}}}) uses the measured fraction at the design's k when the layer count is the stock
    one ("measured"); otherwise the stock k ("extrapolated" when k differs). Schema 1: {"deadtime": {name: fraction}}
    at the stock k."""
    R, Rn, base, src = {}, {}, {}, {}
    for i, nm in enumerate(names):
        if "sector" in calibration:
            row = calibration["sector"].get(nm, {})
            kk = {int(a): float(b) for a, b in row.get("k", {}).items()}
            fn = kk.get(k0[i], 0.0)
            if n[i] == n0[i] and k[i] in kk:
                b, f, how = k[i], kk[k[i]], "measured"
            else:
                b, f = k0[i], fn
                how = "measured" if k[i] == k0[i] and n[i] == n0[i] else "extrapolated"
        else:
            b, f = k0[i], float(calibration["deadtime"].get(nm, 0.0))
            fn = f
            how = "measured" if k[i] == k0[i] and n[i] == n0[i] else "extrapolated"
        R[nm] = -math.log(max(1.0 - f, 1e-300)) / dt_veto
        Rn[nm] = -math.log(max(1.0 - fn, 1e-300)) / dt_veto
        base[nm], src[nm] = b, how
    return R, Rn, base, src


def _ratio(a, b):
    """a / b, or 1 where the stock design has none of it (e.g. a sector without light yield): such a sector's
    calibrated rate is zero, so the ratio never changes the result."""
    return a / b if b > 0 else 1.0


def evaluate(terms, terms0, cfg=DeadtimeConfig(), calibration=None, groups=None):
    """dict: rate_ratio (always), and with a calibration deadtime, its per-sector rates and calibration source.
    terms / terms0: sector_terms of the design and of the nominal design. calibration: {"source": str,
    "deadtime": {sector: fraction} or "total": fraction (spread over sectors by area)}, or schema 2
    ({"source", "rung", "sector": {name: {"k": {k: fraction}, "f_acc": share}}}): per-k measured stock deadtime,
    used directly at the design's k when its layer count is the stock one (then only volume, light-yield, area and
    absorber terms scale), else carried from the stock k by the accidental combinatorics (k_source
    "extrapolated"). With a calibration the result also has deadtime_group (sector-type groups, Poisson union of
    their sectors; ``groups`` {sector: group} from type_groups, else leading letters) and k_source."""
    names = [t["name"] for t in terms0]
    a0 = np.array([t["area"] for t in terms0])
    src = None if calibration is None else calibration.get("source", "")
    k_src = {n: "uncalibrated" for n in names}
    base_k = {t["name"]: t["k"] for t in terms0}
    fac = {n: cfg.f_acc for n in names}
    if calibration is not None and ("deadtime" in calibration or "sector" in calibration):
        R, Rn, base_k, k_src = _calibrated_rates(calibration, names, [t["k"] for t in terms0],
                                                 [t["k"] for t in terms], [t["N"] for t in terms0],
                                                 [t["N"] for t in terms], cfg.dt_veto)
        if "sector" in calibration:
            fac = {n: float(calibration["sector"].get(n, {}).get("f_acc", cfg.f_acc)) for n in names}
    else:   # a total spread by area (uncalibrated: any total, only the ratio is used)
        total = 0.01 if calibration is None else float(calibration["total"])
        rt = -math.log(max(1.0 - total, 1e-300)) / cfg.dt_veto
        R = {n: rt * a / a0.sum() for n, a in zip(names, a0)}
        Rn = R
    r_nom, r_new, per = 0.0, 0.0, {}
    for t, t0 in zip(terms, terms0):
        R0 = R[t0["name"]]
        tb = dict(t0, k=base_k[t0["name"]])            # the stock design at the calibration's k
        f_acc = fac[t0["name"]]
        acc0, cor0 = f_acc * R0, (1 - f_acc) * R0
        lam0 = (acc0 / max(_acc(tb, 1.0, cfg.roads), 1e-300)) ** (1.0 / tb["k"]) if acc0 > 0 else 0.0
        lam = lam0 * cfg.kappa * _ratio(t["vol"], t0["vol"]) * _ratio(t["ly"], t0["ly"]) ** cfg.beta if lam0 > 0 else 0.0
        acc = _acc(t, lam, cfg.roads)
        cor = cor0 * cfg.kappa * _ratio(t["area"], t0["area"]) * _ratio(t["trans"], t0["trans"]) if cor0 > 0 else 0.0
        per[t["name"]] = acc + cor
        r_nom += Rn[t0["name"]]                        # the stock design at its own k
        r_new += acc + cor
    out = dict(rate_ratio=r_new / r_nom if r_nom > 0 else float("nan"))
    if calibration is not None:
        grp = {}
        for n, r in per.items():
            g = group_of(n, groups)
            grp[g] = grp.get(g, 0.0) + r
        out.update(deadtime=1.0 - math.exp(-cfg.dt_veto * r_new), calibration_source=src,
                   deadtime_sector={n: 1.0 - math.exp(-cfg.dt_veto * r) for n, r in per.items()},
                   deadtime_group={g: 1.0 - math.exp(-cfg.dt_veto * r) for g, r in grp.items()},
                   k_source=k_src)
    return out


def load_calibration(path):
    with open(path) as f:
        cal = json.load(f)
    if "deadtime" not in cal and "total" not in cal and "sector" not in cal:
        raise ValueError(f"{path}: needs 'sector' (schema 2), 'deadtime' {{sector: fraction}} or 'total'")
    return cal
