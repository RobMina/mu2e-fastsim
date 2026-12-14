"""Vectorised numpy port of Offline StrawHitReco (FitType 1, peakminuspedavg) on dumped StrawDigis.

Reference: TrkHitReco/src/StrawHitReco_module.cc + StrawHitRecoUtils::createComboHit, StrawResponse
(calibrateTimes, wireDistance/halfPropV/wpRes, TOTdriftTime), Offline v13_52_00 (SimJob MDC2025bj). Inputs are the
StrawHitTableDumper tables; conditions come from the text file written by `conditions` (extracted from the dumper's
conditions tree). float32 casts follow the stock types (TDCTimes/TOTTimes/ComboHit members are float).

The StrawResponse calibration (energy grid, eHalfPVScale, tdCentralRes, tdResSlope, centralWirePos, the TOT tables and
the per-straw strawHalfPropVelocity) is data of the conditions, never a constant here: Offline v13_52_00 defaults to
the Run 1A tracker conditions (Offline #2112: 12 energy bins of 0.5 keV, central region 0 mm, 96 per-straw-number
velocities, 16 x 12 TOT bins) and the Run 2 scenario (TrackerConditions/fcl/run2conditions_epilog.fcl, included by
Production's run2 epilogs) restores the earlier tables (59 bins of 0.1 keV, 65 mm, one default velocity, 16 x 5).
`response_tables` builds them from a strawResponse configuration as StrawResponseMaker does.
"""
import json
import math

import awkward as ak
import numpy as np
import uproot

F32 = np.float32
INV3 = np.float64(np.float32(1.0 / 3.0))   # stock `static const float inv3 = 1.0/3.0`; vvar = rout * rout * inv3

FLAG = {"energysel": 1, "radsel": 2, "timesel": 3, "tdiv": 10, "panelcombo": 21, "dead": 23, "noisy": 24, "nhitsel": 25}
NSTRAWS, NPANELS = 96, 6
NUSTRAWS = 36 * NPANELS * NSTRAWS        # StrawId::_nustraws
# wireLengthBuffer, strawLengthFactor, errorFactor of the TrackerConditions prolog (both scenarios): the values of
# conditions files written before the dumper wrote the response tables
WBUF, SLFAC, ERRFAC = 2.0, 0.9, 1.0
# The response grid that conditions files written before the dumper wrote the response tables (sr_* branches) imply:
# the pre-#2112 tables (Offline v13_39..v13_41, and the Run 2 scenario of v13_52_00): 59 energy bins of 0.1 keV,
# centralWirePos 65 mm, 5 TOT energy bins, one velocity for every straw. Only legacy files are read with them.
LEGACY_EBINS, LEGACY_EBIN, LEGACY_CENTRAL_WIRE_POS, LEGACY_TOT_EBINS = 59, 0.1, 65.0, 5

# makeSH settings: TrkHitReco prolog + NoPileup_epilog + OffSpillTiming_epilog (MC); data adds reco_data_vst.fcl
SH_SETTINGS = {
    "mc":   dict(minT=0.0, maxT=100.0e3, minE=0.0, maxE=1.0, minR=300.0, maxR=800.0),
    "data": dict(minT=0.0, maxT=256000.0, minE=0.0, maxE=1.0, minR=300.0, maxR=800.0),
    # recoMC/OnSpill.fcl (Run 1A mixed events)
    "onspill": dict(minT=400.0, maxT=1710.0, minE=1.0e-4, maxE=5.0e-3, minR=350.0, maxR=750.0),
}


def tree(path, name="events"):
    """The dumper tree `name` of a StrawHitTableDumper file: under trkdump/ (dump_strawhits_mc.fcl, the T-VR tables)
    or under the module label of another dump (e.g. stagedump/ of dump_recostages_ce.fcl)."""
    f = uproot.open(path)
    keys = sorted({k.split(";")[0] for k in f.keys()})
    if f"trkdump/{name}" in keys:
        return f[f"trkdump/{name}"]
    hits = [k for k in keys if k.endswith("/" + name) and k.count("/") == 1]
    if len(hits) != 1:
        raise KeyError(f"{path}: no single StrawHitTableDumper {name} tree (found {hits})")
    return f[hits[0]]


def _size_t_bin(q, nbins):
    """min(nbins - 1, size_t(q)) of a double quotient: the cast truncates toward zero, and a quotient of -1 or below
    wraps to a huge size_t, so it takes the last bin."""
    q = np.asarray(q).astype(np.int64)
    return np.where(q < 0, int(nbins) - 1, np.minimum(int(nbins) - 1, q))


def tot_energy_bin(energy, width, nbins):
    """StrawResponse::TOTdriftTime's energy bin min(nbins - 1, size_t(edep / width)), the quotient in double (the float
    energy is promoted, as in the C++ call); an energy below the pedestal (pileup) of -width or less takes the last
    bin."""
    return _size_t_bin(np.asarray(energy, np.float64) / float(width), nbins)


def tot_time_bin(tot, width, nbins):
    """StrawResponse::TOTdriftTime's TOT bin min(nbins - 1, size_t(tot / width)), the quotient in double."""
    return _size_t_bin(np.asarray(tot, np.float64) / float(width), nbins)


def tot_index(cond, tot, energy):
    """Index into the TOT tables (totTBins x totEBins, row-major) of TOTdriftTime(straw, tot, energy)."""
    ntb, wtb, neb, web = cond["tot_bins"]
    return tot_time_bin(tot, wtb, ntb) * int(neb) + tot_energy_bin(energy, web, neb)


def straw_halfvp(cfg, n=NUSTRAWS):
    """StrawResponseMaker's mean half propagation velocity of unique straws 0..n-1: defaultHalfPropVelocity when
    strawHalfPropVelocity is empty, else the list value at uniqueStraw % size (a multiple of 96 values: Offline
    v13_52_00's 96 per-straw-number values; or one per unique straw)."""
    v = [float(x) for x in (cfg.get("strawHalfPropVelocity") or [])]
    if not v:
        return np.full(n, float(cfg["defaultHalfPropVelocity"]))
    if len(v) % NSTRAWS:
        raise ValueError("StrawResponse calibration vector lengths incorrect (strawHalfPropVelocity)")
    return np.asarray(v, np.float64)[np.arange(n) % len(v)]


def response_tables(cfg, totdtime=None):
    """StrawResponseMaker for the members the hit reco reads, from a strawResponse configuration (a fhicl-dump table,
    or the dumper's sr_* branches): the energy grid width (edep[i] = eBinWidth * i, i < eBins), eHalfPVScale,
    tdCentralRes, tdResSlope, centralWirePos, the TOT grids and tables (TOTdriftTime's value: the table minus its
    0.1 ns; `totdtime` gives those values directly), the truncation constants and the per-unique-straw velocity.
    The port implements rmsLongErrors and truncateLongitudinal true (both scenarios): other settings are refused."""
    if not cfg["rmsLongErrors"] or not cfg["truncateLongitudinal"]:
        raise ValueError("strawResponse rmsLongErrors / truncateLongitudinal false: not ported")
    ebins = float(cfg["eBins"])                           # fhicl::Atom<double>; edep has one entry per int i < eBins
    n = max(0, math.ceil(ebins))
    tabs = {k: np.asarray(cfg[c], np.float64) for k, c in (("halfvpscale", "eHalfPVScale"), ("centres", "tdCentralRes"),
                                                            ("resslope", "tdResSlope"))}
    ntb, neb = int(cfg["totTBins"]), int(cfg["totEBins"])
    tot = np.asarray(cfg["totDriftTime"], np.float64) - 0.1 if totdtime is None else np.asarray(totdtime, np.float64)
    toterr = np.asarray(cfg["totDriftError"], np.float64)
    if any(len(v) != ebins for v in tabs.values()) or n < 2:
        raise ValueError("StrawResponse calibration vector lengths incorrect (eBins)")
    if len(tot) != ntb * neb or len(toterr) != ntb * neb:
        raise ValueError("StrawResponse calibration vector lengths incorrect (TOT tables)")
    return {**tabs, "ebin": float(cfg["eBinWidth"]), "central": float(cfg["centralWirePos"]), "totdtime": tot,
            "totderror": toterr, "tot_bins": [ntb, float(cfg["totTBinWidth"]), neb, float(cfg["totEBinWidth"])],
            "wbuf": float(cfg["wireLengthBuffer"]), "slfac": float(cfg["strawLengthFactor"]),
            "errfac": float(cfg["errorFactor"]), "halfvp": straw_halfvp(cfg)}


def unique_panel(sid):
    return (sid >> 10) * NPANELS + ((sid & 0x380) >> 7)


def unique_straw(sid):
    return unique_panel(sid) * NSTRAWS + (sid & 0x7F)


def _dumped_response(g):
    """The response tables of a dumper conditions tree with the sr_* branches (the job's strawResponse configuration,
    checked by the dumper against the StrawResponse in use; TOT tables as TOTdriftTime returns them)."""
    cfg = {"eBins": int(g["sr_ebins"]), "eBinWidth": float(g["sr_ebinwidth"]), "eHalfPVScale": g["sr_halfvpscale"],
           "centralWirePos": float(g["sr_central"]), "tdCentralRes": g["sr_centres"], "tdResSlope": g["sr_resslope"],
           "rmsLongErrors": bool(g["sr_rmslong"]), "truncateLongitudinal": bool(g["sr_trunclong"]),
           "totTBins": int(g["sr_tottbins"]), "totTBinWidth": float(g["sr_tottbinwidth"]),
           "totEBins": int(g["sr_totebins"]), "totEBinWidth": float(g["sr_totebinwidth"]), "totDriftError": g["sr_totde"],
           "wireLengthBuffer": float(g["sr_wbuf"]), "strawLengthFactor": float(g["sr_slfac"]),
           "errorFactor": float(g["sr_errfac"]), "defaultHalfPropVelocity": 0.0}
    r = response_tables(cfg, totdtime=g["sr_totdt"])
    r["halfvp"] = np.asarray(g["halfvp"], np.float64)     # per dumped straw (sid order)
    return r


def _legacy_response(g):
    """The response tables of a conditions tree written before the dumper wrote the sr_* branches, recovered from its
    probes on the pre-#2112 grid (LEGACY_*): the probes of #2112 tables (per-straw velocities, more TOT energy bins)
    are refused, since this grid does not describe them."""
    totdt = np.asarray(g["totdt"]).reshape(100, 10)
    if np.ptp(g["hpv2"]) != 0 or np.any(totdt[:, LEGACY_TOT_EBINS:] != totdt[:, LEGACY_TOT_EBINS - 1:LEGACY_TOT_EBINS]):
        raise ValueError("conditions tree without the response tables (sr_* branches) and with Offline #2112 response "
                         "tables: dump it again with the current StrawHitTableDumper")
    idx = np.rint(np.arange(LEGACY_EBINS) * LEGACY_EBIN / 0.005).astype(int)   # probe points at the 0.1 keV knots
    hpv_scale0 = g["hpv_s0"][idx]                                     # halfvpscale_i * meanv(straw 0)
    centres = g["wpres0"][idx]
    resslope = (g["wpres200"][idx] - centres) / (200.0 - LEGACY_CENTRAL_WIRE_POS)
    it, ie = np.meshgrid(np.arange(100), np.arange(10), indexing="ij")
    neb = LEGACY_TOT_EBINS
    tb, eb = np.minimum(15, (2 * it + 1) // 5), np.minimum(neb - 1, ie)
    totdt, totde = np.zeros(16 * neb), np.zeros(16 * neb)
    totdt[(tb * neb + eb).ravel()] = g["totdt"]
    totde[(tb * neb + eb).ravel()] = g["totde"]
    scale = hpv_scale0 / hpv_scale0[0]
    halfvp = g["hpv2"] / _pieceline(np.arange(LEGACY_EBINS) * LEGACY_EBIN, scale, np.array([2.0]))[0]
    return {"halfvpscale": scale, "centres": centres, "resslope": resslope, "ebin": LEGACY_EBIN,
            "central": LEGACY_CENTRAL_WIRE_POS, "totdtime": totdt, "totderror": totde, "tot_bins": [16, 5.0, neb, 0.0005],
            "wbuf": WBUF, "slfac": SLFAC, "errfac": ERRFAC, "halfvp": np.asarray(halfvp, np.float64)}


def extract_conditions(ref_path, out_txt):
    """Conditions tree of one dumper file -> JSON text file of every constant the hit reco needs."""
    t = tree(ref_path, "conditions").arrays(library="np")
    g = {k: np.asarray(v[0]) for k, v in t.items()}
    k = g["kgrid"]
    resp = _dumped_response(g) if "sr_ebins" in g else _legacy_response(g)
    us = unique_straw(g["sid"].astype(np.int64))
    n = int(us.max()) + 1
    per = {}
    names = ["midx", "midy", "midz", "dirx", "diry", "dirz", "hlen", "pmpscale", "toff_hv", "toff_cal", "dead", "noisy"]
    if "sr_elecdelay" in g:                       # calibrateTimes' separate terms (dumper with the sr_elecdelay branch)
        names += list(TOFF_TERMS)
    for name in names:
        a = np.zeros(n)
        a[us] = g[name]
        per[name] = a.tolist()
    hv = np.zeros(n)
    hv[us] = resp.pop("halfvp")
    per["halfvp"] = hv.tolist()
    cond = {"source": str(ref_path), "kgrid_check": [float(k[0]), float(k[-1])],
            "scalar": {s: float(g[s]) for s in ("tdcLSB", "adcLSB", "totLSB", "strawGain", "eionPerQ", "pmpScaleAvg",
                                                 "strawOuterRadius")} | {"nADCPreSamples": int(g["nADCPreSamples"])}
            | ({"electronicsTimeDelay": float(g["sr_elecdelay"])} if "sr_elecdelay" in g else {}),
            **{key: (v.tolist() if isinstance(v, np.ndarray) else v) for key, v in resp.items()}, "straw": per}
    with open(out_txt, "w") as f:
        json.dump(cond, f, indent=1)
    return cond


def load_conditions(path):
    """A conditions text file (extract_conditions). Files written before the response tables were dumped carry the
    pre-#2112 tables without their grid: the legacy grid is filled in for them, and refused for any other table."""
    with open(path) as f:
        c = json.load(f)
    c["straw"] = {k: np.asarray(v) for k, v in c["straw"].items()}
    for k in ("halfvpscale", "centres", "resslope", "totdtime", "totderror"):
        c[k] = np.asarray(c[k])
    if "ebin" not in c:
        hv = c["straw"]["halfvp"]
        if len(c["halfvpscale"]) != LEGACY_EBINS or int(c["tot_bins"][2]) != LEGACY_TOT_EBINS or np.ptp(hv[hv != 0]) != 0:
            raise ValueError(f"{path}: conditions file without the response grid and not of the pre-#2112 tables: "
                             "extract it again from a current StrawHitTableDumper output")
        c.update(ebin=LEGACY_EBIN, central=LEGACY_CENTRAL_WIRE_POS, wbuf=WBUF, slfac=SLFAC, errfac=ERRFAC)
    return c


def _pieceline(xv, yv, x):
    """StrawResponse::PieceLine: uniform-grid linear interpolation, linear extrapolation beyond the ends, in its
    operation order (slope = dy / xbin, then yval + (x - xval) * slope)."""
    xbin = (xv[-1] - xv[0]) / (len(xv) - 1)
    ib = np.clip(np.floor((x - xv[0]) / xbin).astype(np.int64), 0, len(xv) - 2)
    slope = (yv[ib + 1] - yv[ib]) / xbin
    return yv[ib] + (x - xv[ib]) * slope


def egrid(cond):
    """StrawResponse's energy grid (keV): edep[i] = eBinWidth * i."""
    return np.arange(len(cond["halfvpscale"])) * cond["ebin"]


def half_prop_v(cond, kedep, us):
    """StrawResponse::halfPropV(strawId, kedep): PieceLine(edep, eHalfPVScale, kedep) x the straw's mean half
    propagation velocity (per unique straw us)."""
    return _pieceline(egrid(cond), cond["halfvpscale"], kedep) * cond["straw"]["halfvp"][us]


def wp_res(cond, kedep, wlen):
    """StrawResponse::wpRes(kedep, wlen) with rmsLongErrors: the central resolution, plus (wlen - centralWirePos) x the
    slope outside the central region, at least 30 mm."""
    e, central = egrid(cond), cond["central"]
    wres = _pieceline(e, cond["centres"], kedep)
    return np.maximum(30.0, wres + np.where(wlen > central, (wlen - central) * _pieceline(e, cond["resslope"], kedep), 0.0))


TOFF_TERMS = ("toff_panel", "toff_strawhv", "toff_strawcal")


def time_offsets(cond):
    """StrawResponse::calibrateTimes' terms (electronicsTimeDelay; per unique straw: its panel's offset and its own hv
    and cal offsets), as `times = float(tdc * tdcLSB - delay + panel + straw)` adds them. Conditions without them
    (dumps made before the dumper wrote the separate terms) carry only calibrateTimes at TDC 0 (toff_hv / toff_cal):
    they are read as delay 0, panel 0 and that value as the straw offset, which is calibrateTimes exactly when the delay
    and the panel offsets are 0 and the straw offsets are float values (as in the MC conditions)."""
    sc, st = cond["scalar"], cond["straw"]
    if all(k in st for k in TOFF_TERMS):
        return (float(sc.get("electronicsTimeDelay", 0.0)), np.asarray(st["toff_panel"], np.float64),
                np.asarray(st["toff_strawhv"], np.float64), np.asarray(st["toff_strawcal"], np.float64))
    hv = np.asarray(st["toff_hv"], np.float64)
    return 0.0, np.zeros_like(hv), hv, np.asarray(st["toff_cal"], np.float64)


def read_digis(paths):
    """Dumper events tree -> flat per-digi numpy arrays (+ event index and per-event pbt/spill)."""
    out = {k: [] for k in ("ev", "sid", "tdc0", "tdc1", "tot0", "tot1", "nadc", "adc", "pbt", "evkey")}
    off = 0
    for p in paths:
        a = tree(p).arrays(["run", "subrun", "event", "pbt", "d_sid", "d_tdc0", "d_tdc1",
                                                      "d_tot0", "d_tot1", "d_nadc", "d_adc"])
        nd = ak.to_numpy(ak.num(a.d_sid))
        out["ev"].append(np.repeat(np.arange(len(a)) + off, nd))
        out["pbt"].append(ak.to_numpy(a.pbt))
        out["evkey"].append(np.stack([ak.to_numpy(a.run), ak.to_numpy(a.subrun), ak.to_numpy(a.event)], 1))
        for k in ("sid", "tdc0", "tdc1", "tot0", "tot1", "nadc", "adc"):
            out[k].append(ak.to_numpy(ak.flatten(a["d_" + k])))
        off += len(a)
    return {k: np.concatenate(v) for k, v in out.items()}


def peak_minus_ped(adc_flat, nadc, npre):
    """StrawHitRecoUtils::peakMinusPedWF: max over samples >= npre minus the float mean of the first npre."""
    if len(nadc) == 0:
        return np.zeros(0, np.float64)
    start = np.concatenate([[0], np.cumsum(nadc)[:-1]])
    pos = np.arange(len(adc_flat)) - np.repeat(start, nadc)
    ped = (np.add.reduceat(np.where(pos < npre, adc_flat, 0), start) / F32(npre)).astype(F32)
    peak = np.maximum.reduceat(np.where(pos >= npre, adc_flat, np.iinfo(np.int32).min), start)
    return peak.astype(np.float64) - ped.astype(np.float64)


def straw_hits(d, cond, settings="mc"):
    """All digis -> single-straw ComboHit columns (FilterHits false: one hit per digi, flags carry the cuts). settings:
    a SH_SETTINGS key or a dict of the same keys."""
    s = SH_SETTINGS[settings] if isinstance(settings, str) else settings
    sc, st = cond["scalar"], cond["straw"]
    us = unique_straw(d["sid"].astype(np.int64))
    pmp = peak_minus_ped(d["adc"].astype(np.int64), d["nadc"], sc["nADCPreSamples"])
    charge = pmp * (sc["adcLSB"] / sc["strawGain"]) * sc["pmpScaleAvg"]
    energy = F32(sc["eionPerQ"] * charge)
    pbt = np.asarray(d["pbt"], np.float64)[d["ev"]]
    delay, panel, off_hv, off_cal = time_offsets(cond)
    # calibrateTimes: float(tdc * tdcLSB - electronicsTimeDelay + panel offset + straw offset), left to right in double;
    # then times[iend] -= pbtOffset: float -= double, the double difference rounded
    t_cal = F32(F32(((d["tdc0"] * sc["tdcLSB"] - delay) + panel[us]) + off_cal[us]).astype(np.float64) - pbt)
    t_hv = F32(F32(((d["tdc1"] * sc["tdcLSB"] - delay) + panel[us]) + off_hv[us]).astype(np.float64) - pbt)
    eend = (t_hv < t_cal).astype(np.int64)                 # 1 = hv, 0 = cal
    tot_cal, tot_hv = F32(d["tot0"] * sc["totLSB"]), F32(d["tot1"] * sc["totLSB"])
    tot_sel = np.where(eend == 1, tot_hv, tot_cal)
    dt = (t_hv - t_cal).astype(np.float64)                  # float - float, then double
    kedep = 1000.0 * energy.astype(np.float64)
    halfpv = half_prop_v(cond, kedep, us)
    wdist = halfpv * dt
    wres = wp_res(cond, kedep, np.abs(wdist))
    hlen = st["hlen"][us]
    trunc = np.abs(wdist) > hlen + cond["wbuf"] * wres
    wdist = np.where(trunc, np.copysign(hlen * cond["slfac"], wdist), wdist)
    wres = np.where(trunc, wres * cond["errfac"], wres)
    esign = 2.0 * (eend - 0.5)
    propd = F32(hlen + esign * wdist)
    ptime = F32(propd / (2 * halfpv))
    x = F32(st["midx"][us] + wdist * st["dirx"][us])
    y = F32(st["midy"][us] + wdist * st["diry"][us])
    z = F32(st["midz"][us] + wdist * st["dirz"][us])
    rho = np.sqrt(x * x + y * y)                            # XYZVectorF::Rho in float
    itot = tot_index(cond, tot_sel, energy)
    dtime = cond["totdtime"][itot]                                       # TOTdriftTime's value: includes its -0.1 ns
    tres = cond["totderror"][itot]
    t_early = np.where(eend == 1, t_hv, t_cal)
    time_d = (t_early - ptime).astype(np.float64) - dtime     # (float - float) - double
    time = F32(time_d)
    cut = lambda k: F32(s[k])                                 # StrawHitRecoUtils' cuts are float members
    flag = np.zeros(len(us), np.uint32)
    for bit, ok in ((FLAG["dead"], st["dead"][us] > 0), (FLAG["noisy"], st["noisy"][us] > 0),
                    (FLAG["energysel"], (energy <= cut("maxE")) & (energy >= cut("minE"))),
                    (FLAG["radsel"], (rho >= cut("minR")) & (rho <= cut("maxR"))),
                    # the double time against the float cut (promoted)
                    (FLAG["timesel"], (time_d >= np.float64(cut("minT"))) & (time_d <= np.float64(cut("maxT")))),
                    (FLAG["tdiv"], ~trunc)):
        flag |= np.where(ok, np.uint32(1 << bit), np.uint32(0))
    rout = sc["strawOuterRadius"]
    return {"ev": d["ev"], "sid": d["sid"], "upanel": unique_panel(d["sid"].astype(np.int64)), "straw": d["sid"] & 0x7F,
            "time": time, "et0": t_cal, "et1": t_hv, "tot0": tot_cal, "tot1": tot_hv, "edep": energy, "eend": eend,
            "dtime": F32(dtime), "ptime": ptime, "wdist": F32(wdist), "uvar": F32(wres * wres),
            "vvar": np.full(len(us), F32(rout * rout * INV3)), "timevar": F32(tres * tres), "x": x, "y": y, "z": z,
            "udx": F32(st["dirx"][us]), "udy": F32(st["diry"][us]), "flag": flag, "halfpv": halfpv}
