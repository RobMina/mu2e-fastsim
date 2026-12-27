"""CRV photons at the SiPMs from CrvSteps: a vectorised port of Offline CRVResponse MakeCrvPhotons + CrvPhotonGenerator.

Per step and simulated SiPM (stock loop, MakeCrvPhotons::MakePhotons):
  1. local coordinates in the bar (thickness, width, length); the table describes SiPM 0, the other SiPMs by mirroring
     (1: z -> -z, 2: y -> -y, 3: both). With a reflector only SiPMs 0 and 2 are simulated; reflector < 0 flips z first
     and stores SiPM s's photons at s + 1 (its photon-yield deviation is still that of channel s, as in the stock code).
  2. photon numbers: scintillation Y * edep_visible, Cerenkov (scintillator and fibre) photons/mm(beta) * |q| * path;
     one Gauss (mean > 10) or Poisson draw per type, divided by the number of 0.1 mm substeps and rounded (lrint).
  3. each substep: in the scintillator (box, minus the elliptical fibre holes and rounded corners) the scintillation
     and scintillator-Cerenkov bins; else in a fibre the fibre-Cerenkov bin (beta, theta, phi, r, z).
  4. each photon arrives with the bin probability x (deviation * variationScale + 1) * photonYieldScaleFactor; its time
     is the substep time + fibre-emission decays (decay time 0 in the v6 tables) + a delay drawn from the bin.
  5. light propagation per bar relative to its table (Offline CRVLightPropagation / DbTable CRVPropagation,
     MakeCrvPhotons::SetLightPropagation): speed ratio r_v adds d / v_table (1 / r_v - 1) to the arrival time, d the
     distance to the SiPM end; attenuation-length ratio r_a multiplies the probability by
     exp(-z (1 / r_a - 1) / L_table), z along the bar from its centre. v_table and L_table are measured from the
     table (table_propagation).
Arrivals are drawn as Binomial(n, p) per substep and photon type (the stock code draws n Bernoullis: same law).
Vectorised over steps x SiPMs x substeps in chunks; no per-step loops.

Steps 3 and 4 (the substep loop over a table: membership, bins, Binomial arrivals, delay draws) and the generic helpers
(beta, Cerenkov yield, findBin, photon-number draws) live in scint-fibre-fastsim (scintfibrefastsim.response.arrivals);
this module keeps the Mu2e layer: sector configuration, step inputs, mirroring to the four SiPMs, light propagation
relative to the tables, and the domain census.
"""
from dataclasses import dataclass, field

import numpy as np

from scintfibrefastsim.response import arrivals as _arr
from scintfibrefastsim.response.arrivals import beta_of, cerenkov_per_mm, find_bin  # noqa: F401  (re-exported)

from . import lookup

assert tuple(lookup.TABLES) == _arr.TABLES

PRECISION_MM = 0.1
PHOTON_FLOATS = (None, "float32")   # ChainConfig.photon_float (photons_jax): None = the device float


def photon_stride_value(photon_stride=1):
    """ChainConfig.photon_stride as a positive int (ValueError otherwise); photons_jax.check_stride adds the library
    check. Kept here (no JAX import) so runchain validates the option where JAX is not installed."""
    try:
        ok = not isinstance(photon_stride, bool) and int(photon_stride) == photon_stride and photon_stride >= 1
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"photon_stride must be a positive integer, not {photon_stride!r}")
    return int(photon_stride)


@dataclass
class SectorConfig:
    table: str
    reflector: int
    yield_per_mev: float


# Offline CRVResponse/fcl/epilog_extracted_v05.fcl (included by Production digitize/Extracted.fcl)
EXTRACTED_V05 = {
    "EX": SectorConfig("6000_0", 0, 39794.0), "T1": SectorConfig("2370_1", -1, 28610.0),
    "T2": SectorConfig("3200_0", 0, 28610.0),
    **{f"M{i}": SectorConfig("2370_1", 1, 28610.0) for i in range(1, 9)},
}


@dataclass
class ResponseConfig:
    sectors: dict = field(default_factory=lambda: dict(EXTRACTED_V05))
    photon_yield_scale: float = 0.94
    photon_yield_variation_scale: float = 1.0
    # light propagation relative to the lookup tables, {key: ratio}; key = sector (EX, T1, T2, M1..M8; TAG = all M*) or
    # module (sector name + module index for sectors with several modules: EX0..EX3, T10, T11, T20, T21); module wins
    speed_ratio: dict = field(default_factory=dict)
    atten_ratio: dict = field(default_factory=dict)
    # a CrvStep with a NaN end time (made before Mu2e/Offline#2072 when the particle stopped in the bar): "start" uses
    # its start time (Offline v13_52_00, SimJob MDC2025bj; Mu2e/Offline#2073, #2186), "skip" drops it (earlier releases)
    nan_end_time: str = "start"


NAN_END_TIME_MODELS = {"v13_52_00": "start", "v13_41_00": "skip"}


def step_end_times(t0, t1, cfg):
    """(t0, t1, usable) of CrvSteps as CrvPhotonGenerator reads them: with nan_end_time "start" a NaN end time becomes
    the start time; a step with a NaN (or, here, infinite) time left is not used."""
    t0, t1 = np.asarray(t0, float), np.asarray(t1, float)
    mode = getattr(cfg, "nan_end_time", "skip")
    if mode not in ("start", "skip"):
        raise ValueError("nan_end_time must be 'start' or 'skip'")
    if mode == "start":
        t1 = np.where(np.isnan(t1), t0, t1)
    return t0, t1, np.isfinite(t0) & np.isfinite(t1)


# pdg -> (mass MeV, charge e); ions 100ZZZAAAI handled in particle_props
_PDG = {11: (0.51099895, -1), -11: (0.51099895, 1), 13: (105.6583755, -1), -13: (105.6583755, 1),
        22: (0.0, 0), 211: (139.57039, 1), -211: (139.57039, -1), 111: (134.9768, 0), 321: (493.677, 1),
        -321: (493.677, -1), 130: (497.611, 0), 310: (497.611, 0), 2212: (938.272088, 1), -2212: (938.272088, -1),
        2112: (939.565420, 0), -2112: (939.565420, 0), 12: (0, 0), -12: (0, 0), 14: (0, 0), -14: (0, 0),
        3122: (1115.683, 0), 3222: (1189.37, 1), 3112: (1197.449, -1)}
AMU = 931.49410242


def particle_props(pdg):
    """Mass [MeV] and charge [e] per pdg code (ions: 100ZZZAAAI -> charge Z, mass A * amu). Unknown -> (0, 0)."""
    pdg = np.asarray(pdg, np.int64)
    m, q = np.zeros(len(pdg)), np.zeros(len(pdg))
    for code, (mm, qq) in _PDG.items():
        s = pdg == code
        m[s], q[s] = mm, qq
    ion = np.abs(pdg) >= 1_000_000_000
    a = (np.abs(pdg[ion]) // 10) % 1000
    z = (np.abs(pdg[ion]) // 10000) % 1000
    m[ion], q[ion] = a * AMU, z * np.sign(pdg[ion])
    known = np.isin(pdg, list(_PDG)) | ion
    return m, q, known


_draw_counts = _arr.draw_counts       # Gauss(avg, sqrt avg) if avg > 10, else Poisson (GetNumberOfPhotonsFromAverage)
_per_substep = _arr.per_substep
_sample_delays = _arr.sample_delays   # first j with u * sum <= cumsum_j (stock GetRandomTime)
_sample_emissions = _arr.sample_emissions


def _inside_scint(L, x, y, z):
    return _arr.inside_scint(L, x, y, z)


def _inside_fiber(L, x, y, z, dx, dy):
    """In a fibre: (flag, r, phi); phi is the angle between the step direction and the radius vector in (x, y)."""
    return _arr.inside_fiber(L, x, y, z, dx, dy)


def _substep_photons(L, rows, rng, max_sub=4_000_000):
    """rows: dict of per-(step, SiPM) arrays (local start/end, t0, t1, n per substep per type, beta, devfactor, out
    channel, step index). Returns (step index, channel, time) of the arriving photons (arrivals.substep_photons)."""
    return _arr.substep_photons(L, rows, rng, max_sub=max_sub)


_TABLE_PROP = {}


def table_propagation(L):
    """(inverse signal speed [ns/mm], attenuation length [mm]) of a table, as MakeCrvPhotons::FindTablePropagation:
    slope of the 10 % quantile of the scintillation delays vs the distance d to the SiPM end, and -1 / slope of the log
    of the summed arrival probability vs d (0.2 < d / half length < 1.8)."""
    key = (L.name, L.half_length)
    if key in _TABLE_PROP:
        return _TABLE_PROP[key]
    E, T = L.edges, L.tables["scint"]
    nx, ny, nz = len(E["x"]) - 1, len(E["y"]) - 1, len(E["z"]) - 1
    p = T.prob.astype(np.float64).reshape(nx, ny, nz)
    ds = T.delay_sum.astype(np.float64).reshape(nx, ny, nz)
    w = np.where(ds > 0, p / np.where(ds > 0, ds, 1.0), 0.0)
    h = np.einsum("xyz,xyzj->zj", w, T.delays.astype(np.float64).reshape(nx, ny, nz, -1))
    d = 0.5 * (E["z"][1:] + E["z"][:-1]) + L.half_length
    tot = h.sum(1)
    ok = tot > 0
    q = np.argmax(np.cumsum(h, 1) >= 0.1 * tot[:, None], axis=1)
    inv_v = np.polyfit(d[ok], q[ok].astype(float), 1)[0]
    P = p.sum((0, 1))
    a = (P > 0) & (d > 0.2 * L.half_length) & (d < 1.8 * L.half_length)
    sl = np.polyfit(d[a], np.log(P[a]), 1)[0]
    if not sl < 0:
        raise ValueError(f"cannot determine the attenuation length of {L.name}")
    _TABLE_PROP[key] = (float(inv_v), float(-1.0 / sl))
    return _TABLE_PROP[key]


def bar_keys(geom):
    """Per bar: (sector key, module key); module key = sector name + module index if the sector has several modules."""
    names = np.array(geom.sector_names, dtype=object)
    nmod = np.zeros(len(names), np.int64)
    np.maximum.at(nmod, geom.sector, geom.module + 1)
    sk = names[geom.sector]
    mk = np.where(nmod[geom.sector] > 1, sk + geom.module.astype(str).astype(object), sk)
    return sk, mk


def bar_ratios(values, geom):
    """Per-bar ratio array from {key: ratio} (keys as ResponseConfig.speed_ratio); unlisted bars 1."""
    out = np.ones(geom.nbars)
    if not values:
        return out
    sk, mk = bar_keys(geom)
    known = set(sk) | set(mk) | {"TAG"}
    bad = sorted(set(values) - known)
    if bad:
        raise KeyError(f"unknown propagation keys {bad}; known: {sorted(known)}")
    tag = np.array([str(n).startswith("M") for n in sk])
    for k, v in values.items():
        if k == "TAG":
            out[tag] = v
    for k, v in values.items():
        if k != "TAG" and k in set(sk):
            out[sk == k] = v
    for k, v in values.items():
        if k in set(mk) and k not in set(sk):
            out[mk == k] = v
    if not np.all(out > 0):
        raise ValueError("propagation ratios must be positive")
    return out


def step_inputs(steps, pdg, geom):
    """Per step: local start and end (thickness, width, length) in the bar, beta, charge, and the known-pdg flag.
    Rotated bars (geometry ``axes``, a moved geometry with module rotations): the local coordinates are the
    projections on the bar's rotated axes."""
    bar = steps.bar.to_numpy().astype(np.int64)
    if getattr(geom, "axes", None) is not None:
        from .. import geometry as G
        s_loc = G.to_local(geom, bar, np.stack([steps[f"{a}0"].to_numpy() for a in "xyz"], 1))
        e_loc = G.to_local(geom, bar, np.stack([steps[f"{a}1"].to_numpy() for a in "xyz"], 1))
    else:
        l2w = geom.local_to_world[bar]
        r = np.arange(len(bar))
        c = geom.center[bar]
        s_loc = np.stack([(steps[f"{a}0"].to_numpy() - c[:, j]) for j, a in enumerate("xyz")], 1)[r[:, None], l2w]
        e_loc = np.stack([(steps[f"{a}1"].to_numpy() - c[:, j]) for j, a in enumerate("xyz")], 1)[r[:, None], l2w]
    mass, charge, known = particle_props(pdg)
    p0 = np.sqrt(steps.px0.to_numpy() ** 2 + steps.py0.to_numpy() ** 2 + steps.pz0.to_numpy() ** 2)
    return s_loc, e_loc, beta_of(p0, steps.p1.to_numpy(), mass), charge, known


def iter_rows(steps, pdg, geom, cfg, tables, deviation, rng):
    """Yield (lookup table, rows) per (table, reflector, simulated SiPM): the per-(step, SiPM) inputs of the substep
    loop, with the photon numbers per substep already drawn (rng). Shared by the numpy and JAX substep kernels."""
    bar = steps.bar.to_numpy().astype(np.int64)
    s_loc, e_loc, beta, charge, _ = step_inputs(steps, pdg, geom)
    edep, length = steps.edep.to_numpy(), steps.len.to_numpy()
    t0, t1, good = step_end_times(steps.t0.to_numpy(), steps.t1.to_numpy(), cfg)
    names = list(geom.sector_names)
    sec = geom.sector[bar]
    r_speed, r_atten = bar_ratios(cfg.speed_ratio, geom)[bar], bar_ratios(cfg.atten_ratio, geom)[bar]
    for tname in sorted({cfg.sectors[n].table for n in names}):
        L = tables[tname]
        for refl in sorted({cfg.sectors[n].reflector for n in names if cfg.sectors[n].table == tname}):
            sids = [i for i, n in enumerate(names) if cfg.sectors[n].table == tname and cfg.sectors[n].reflector == refl]
            m = np.isin(sec, sids) & good
            if not m.any():
                continue
            if abs(refl) != L.reflector:
                raise ValueError(f"reflector {refl} does not match lookup table {tname} ({L.reflector})")
            Y = np.array([cfg.sectors[names[i]].yield_per_mev for i in range(len(names))])[sec[m]]
            idx = np.flatnonzero(m)
            inv_v, att = table_propagation(L)
            k = inv_v * (1.0 / r_speed[idx] - 1.0)                  # extra delay per mm to the SiPM end [ns/mm]
            mu = (1.0 / r_atten[idx] - 1.0) / att                   # extra attenuation, pivot at the bar centre [1/mm]
            sl, el = s_loc[m].copy(), e_loc[m].copy()
            if refl < 0:
                sl[:, 2], el[:, 2] = -sl[:, 2], -el[:, 2]
            for s in ((0, 1, 2, 3) if refl == 0 else (0, 2)):
                a, b = sl.copy(), el.copy()
                if s in (1, 3):
                    a[:, 2], b[:, 2] = -a[:, 2], -b[:, 2]
                if s in (2, 3):
                    a[:, 1], b[:, 1] = -a[:, 1], -b[:, 1]
                d = b - a
                dl = np.linalg.norm(d, axis=1)
                theta = np.where(dl > 0, np.arccos(np.clip(d[:, 2] / np.where(dl > 0, dl, 1.0), -1, 1)), 0.0)
                nsub = np.maximum((dl / PRECISION_MM).astype(np.int64), 1)
                ch_dev = bar[idx] * 4 + s
                # speed: in the table frame (z flipped for sides 1, 3) the readout is at z = -half_length, so the delay
                # k d is linear in z: exact through t0/t1
                ta = t0[idx] + k * (a[:, 2] + L.half_length)
                tb = t1[idx] + k * (b[:, 2] + L.half_length)
                dev = (deviation[ch_dev] * cfg.photon_yield_variation_scale + 1.0) * cfg.photon_yield_scale
                yield L, {"s": a, "d": d, "t0": ta, "t1": tb, "nsub": nsub, "beta": beta[idx],
                          "theta": theta, "dev": dev, "mu": mu, "step": idx,
                          "chan": bar[idx] * 4 + (s + 1 if refl < 0 else s),
                          "n_scint": _per_substep(Y * edep[idx], nsub, rng),
                          "n_ck_s": _per_substep(cerenkov_per_mm(beta[idx], charge[idx], L.ck_scint) * length[idx],
                                                 nsub, rng),
                          "n_ck_f": _per_substep(cerenkov_per_mm(beta[idx], charge[idx], L.ck_fiber) * length[idx],
                                                 nsub, rng)}


def make_photons(steps, pdg, geom, cfg, tables, deviation, rng):
    """Photons at the SiPMs for a CrvStep table.

    steps: DataFrame with bar, edep, t0, t1, x0..z1, px0, py0, pz0, p1, len (Mu2e frame, mm, ns, MeV);
    pdg: [nsteps] particle code of each step; geom: crvfastsim CRVGeometry; cfg: ResponseConfig;
    tables: {table name: lookup.LookupTable}; deviation: [nbars * 4] photon-yield deviation (CRVPhoton table).
    Returns (step index, channel = bar*4 + SiPM, arrival time ns) arrays. NaN step times as CrvPhotonGenerator
    (step_end_times: a NaN end time is the start time with cfg.nan_end_time "start", else the step is skipped).
    """
    outs = [_substep_photons(L, rows, rng) for L, rows in iter_rows(steps, pdg, geom, cfg, tables, deviation, rng)]
    if not outs:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    return tuple(np.concatenate([o[i] for o in outs]) for i in range(3))


def load_tables(cfg, directory=None):
    """{table name: LookupTable} of the configuration's sectors; inside lookup.pinned(...) every table is checked
    against the pinned asset set (RunConfig.lookup_tables), otherwise the loads are recorded unpinned."""
    return {t: lookup.load(t, directory) for t in sorted({s.table for s in cfg.sectors.values()})}


def _domain_codes(edges, v):
    from mu2efastsim.library.axes import ABOVE, BELOW, IN, NONFINITE
    b = find_bin(edges, v)
    return np.where(b >= 0, IN, np.where(~np.isfinite(v), NONFINITE, np.where(v < edges[0], BELOW, ABOVE)))


def domain_counts_rows(L, rows, counter):
    """Add the lookups of one table's substep rows (iter_rows) to a DomainCounter: substeps whose scintillator
    (x, y, z), beta or fiber (theta, phi, r) bin is outside the table (stock findBin -1: no photons from that table)."""
    nsub = rows["nsub"]
    ri = np.repeat(np.arange(len(nsub)), nsub)
    k = np.arange(len(ri)) - np.repeat(np.r_[0, np.cumsum(nsub)][:-1], nsub)
    p = rows["s"][ri] + rows["d"][ri] * ((k + 0.5) / nsub[ri])[:, None]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    E = L.edges
    insc = _inside_scint(L, x, y, z)
    infb, r, phi = _inside_fiber(L, x, y, z, rows["d"][ri, 0], rows["d"][ri, 1])
    infb &= ~insc
    counter.add_lookups(int((insc | infb).sum()))
    for name, v, m in (("x", np.abs(x), insc), ("y", y, insc), ("z", z, insc | infb),
                       ("beta", rows["beta"][ri], insc | infb), ("theta", rows["theta"][ri], infb),
                       ("phi", phi, infb), ("r", r, infb)):
        counter.add_codes(name, _domain_codes(E[name], v), mask=m)
    return counter


def domain_counts(steps, pdg, geom, cfg, tables, deviation, rng=None, counter=None):
    """DomainCounter of the lookups a set of steps makes (host), per domain_counts_rows. rng: the generator of the
    substep photon numbers (a separate one: the numbers do not change where the substeps are)."""
    from mu2efastsim.library.domain import DomainCounter
    counter = counter or DomainCounter("crv.lookup.v6")
    rng = rng if rng is not None else np.random.default_rng(0)
    for L, rows in iter_rows(steps, pdg, geom, cfg, tables, deviation, rng):
        domain_counts_rows(L, rows, counter)
    return counter
