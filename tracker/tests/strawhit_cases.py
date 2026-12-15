"""Shared cases for the straw-hit port tests (tracker/tests/test_strawresponse.py: numpy and JAX ports; the umbrella's
tests/test_trigger_device_strawresponse.py: trigger.device.hits, float32 and float64 chains): the tracker conditions of
Offline v13_52_00 (SimJob MDC2025bj) in both scenarios, StrawResponse probe points, and full digis with conditions for
createComboHit against the transcription (strawresponse_reference.combo_hit). Imports no workflow package."""
from pathlib import Path

import numpy as np

import strawresponse_reference as REF
from trkfastsim.digi import digicond as DC
from trkfastsim.reco import hitreco

DATA = Path(__file__).resolve().parent / "data"
FIX, FIX_RUN2 = DATA / "digi_job_excerpt.fcl", DATA / "digi_job_excerpt_run2.fcl"

SCENARIOS = {"run1a": FIX, "run2": FIX_RUN2}


def _cfg(scenario):
    return DC.parse_fhicl_dump(SCENARIOS[scenario].read_text())["services"]["ProditionsService"]["strawResponse"]


def _tables(scenario):
    """hitreco conditions with the response tables of the scenario (straw part: the per-unique-straw velocity)."""
    c = hitreco.response_tables(_cfg(scenario))
    c["straw"] = {"halfvp": c.pop("halfvp")}
    return c


def _sids(rng, n=40):
    sids = [(int(pl) << 10) | (int(pa) << 7) | int(st)
            for pl, pa, st in zip(rng.integers(0, 36, n), rng.integers(0, 6, n), rng.integers(0, 96, n))]
    return np.array(sids + [0, 95, (35 << 10) | (5 << 7) | 95, (17 << 10) | (3 << 7) | 48], np.int64)


def _energies(ref):
    """Float32 ComboHit energies (MeV): every TOT energy-bin edge and its float32 neighbours, bin centres, values below
    zero (pileup: the size_t wrap) and above the last bin."""
    w, n = ref.totEBinWidth, ref.totEBins
    edges = np.float32(np.arange(-2, n + 3) * w)
    e = np.concatenate([edges, np.nextafter(edges, np.float32(-1)), np.nextafter(edges, np.float32(1)),
                        np.float32((np.arange(n) + 0.5) * w), np.float32([-0.0061, -0.0004, 0.0, 0.01, 0.05])])
    return e.astype(np.float32)


def _kedeps(ref):
    """keV: the knots of the energy grid and their neighbours, points between them, extrapolation on both sides, and
    1000 x the float32 energies."""
    k = np.asarray(ref.edep)
    x = np.concatenate([k, np.nextafter(k, -1.0), np.nextafter(k, 1e9), k + 0.37 * (k[1] - k[0]),
                        [-0.3, k[-1] + 0.9, 3 * k[-1], 12.0], 1000.0 * _energies(ref).astype(np.float64)])
    return x


def _wlens(ref):
    """|wdist| (mm) around the edge of the central region and along the straw."""
    c = ref.central
    return np.array([0.0, c, np.nextafter(c, 1e9), c + 0.5, 30.0, 64.9, 65.0, 65.1, 200.0, 650.0, 1500.0])


def _tots():
    """Float32 TOTs (ns): the 5 ns TOT counts and values off them, beyond the last bin."""
    return np.float32(np.concatenate([np.arange(0, 20) * 5.0, [2.5, 7.4999, 79.9, 80.0, 120.0, 0.001]]))


def _cases(scenario, seed=11):
    cfg = _cfg(scenario)
    ref = REF.StrawResponse(cfg)
    rng = np.random.default_rng(seed)
    sid, kedep = np.meshgrid(_sids(rng), _kedeps(ref), indexing="ij")
    kw, wl = np.meshgrid(_kedeps(ref), _wlens(ref), indexing="ij")
    tot, en = np.meshgrid(_tots(), _energies(ref), indexing="ij")
    want = {"hpv": np.array([ref.halfPropV(int(s), float(k)) for s, k in zip(sid.ravel(), kedep.ravel())]),
            "wres": np.array([ref.wpRes(float(k), float(w)) for k, w in zip(kw.ravel(), wl.ravel())]),
            "dtime": np.array([ref.TOTdriftTime(float(t), float(e)) for t, e in zip(tot.ravel(), en.ravel())]),
            "tres": np.array([ref.TOTdriftTimeError(float(t), float(e)) for t, e in zip(tot.ravel(), en.ravel())])}
    args = {"sid": sid.ravel(), "kedep": kedep.ravel(), "kw": kw.ravel(), "wl": wl.ravel(), "tot": tot.ravel(),
            "en": en.ravel()}
    return args, want


def _bits_equal(got, want, what):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    bad = np.flatnonzero(got.view(np.int64) != want.view(np.int64))
    assert bad.size == 0, (what, bad[:5], got[bad[:5]], want[bad[:5]])


SH_SCALAR = {"tdcLSB": 0.0390625, "adcLSB": 0.4883, "totLSB": 4.0, "strawGain": 3000.0, "eionPerQ": 0.0277,
             "pmpScaleAvg": 1.3, "strawOuterRadius": 2.5, "nADCPreSamples": 3, "electronicsTimeDelay": 0.3187}
WIDE = dict(minT=-1.0e6, maxT=1.0e6, minE=0.0, maxE=1.0, minR=300.0, maxR=800.0)   # first pass: every hit selected
NPIN = 8


def _terms(st, u):
    """calibrateTimes' terms of unique straw u (REF.combo_hit's straw keys)."""
    return dict(delay=SH_SCALAR["electronicsTimeDelay"], panel=float(st["toff_panel"][u]),
                straw_cal=float(st["toff_strawcal"][u]), straw_hv=float(st["toff_strawhv"][u]))


def _one_offset(tdc, lsb, toff):
    """The earlier port form of calibrateTimes: tdc * tdcLSB + calibrateTimes at TDC 0, rounded to float."""
    return REF.F(tdc * lsb + toff)


def _pinned(rng, st, u):
    """(tdc0, tdc1, pbt) digis on unique straw u whose times pin the float steps:
    - `calib`: the one-offset form tdc * tdcLSB + float(calibrateTimes(0)) rounds differently from calibrateTimes'
      sequence (pbt 0, so the hit time is calibrateTimes' value);
    - `pbt`: float(t) - float(pbt) != float(t - pbt) (TDCTimes -= pbtOffset subtracts the double);
    - `dt`: the float difference t_hv - t_cal is not the double one (cal time near 0 after the bunch time)."""
    lsb, tm = SH_SCALAR["tdcLSB"], _terms(st, u)
    cal = lambda c: REF.calibrateTimes(c, lsb, tm["delay"], tm["panel"], tm["straw_cal"])
    hv = lambda c: REF.calibrateTimes(c, lsb, tm["delay"], tm["panel"], tm["straw_hv"])
    out = {"calib": [], "pbt": [], "dt": []}
    for _ in range(20000):
        if all(len(v) >= NPIN for v in out.values()):
            break
        t0 = int(rng.integers(1, 3000))                               # short times: a float ulp near the offsets'
        if len(out["calib"]) < NPIN and _one_offset(t0, lsb, st["toff_cal"][u]) != cal(t0):
            out["calib"].append((t0, t0 + int(rng.integers(0, 300)), 0.0))
        t0 = int(rng.integers(800, 3000))
        b = float(rng.uniform(0.0, 50.0))
        t = cal(t0)
        if len(out["pbt"]) < NPIN and REF.F(t - REF.F(b)) != REF.F(float(t) - b):
            out["pbt"].append((t0, t0 + int(rng.integers(-300, 300)), b))
        b = float(t) - float(rng.uniform(0.05, 1.0))                  # cal time 0.05 - 1 ns after the bunch time
        t1 = t0 + int(rng.integers(100, 300))
        e0, e1 = REF.F(float(t) - b), REF.F(float(hv(t1)) - b)
        if len(out["dt"]) < NPIN and float(e1 - e0) != float(e1) - float(e0):
            out["dt"].append((t0, t1, b))
    assert all(len(v) == NPIN for v in out.values()), {k: len(v) for k, v in out.items()}
    return out["calib"] + out["pbt"] + out["dt"]


def hit_case(scenario, seed=23):
    """Conditions and digis for the full straw-hit arithmetic: random straws (3D directions, so every position sum is
    exercised), calibrateTimes' separate terms (a nonzero electronicsTimeDelay, per-panel and per-straw offsets in
    double; toff_cal / toff_hv hold calibrateTimes at TDC 0 as the earlier dumps did), per-event bunch times, TDCs over
    short and long times, plus the pinned digis of `_pinned` (each its own event, the last 3 x NPIN digis, in the order
    calib, pbt, dt). Returns (cond, digis, pmp per digi for the device port)."""
    rng = np.random.default_rng(seed)
    resp = hitreco.response_tables(_cfg(scenario))
    n = hitreco.NUSTRAWS
    u = rng.normal(size=(3, n))
    u /= np.linalg.norm(u, axis=0)
    us_all = np.arange(n)
    panel = rng.normal(0, 2, n // hitreco.NSTRAWS)[us_all // hitreco.NSTRAWS]
    off_hv, off_cal = rng.normal(0, 1, n), rng.normal(0, 1, n)
    delay = SH_SCALAR["electronicsTimeDelay"]
    st = {"midx": rng.uniform(-700, 700, n), "midy": rng.uniform(-700, 700, n), "midz": rng.uniform(-1500, 1500, n),
          "dirx": u[0], "diry": u[1], "dirz": u[2], "hlen": rng.uniform(200, 600, n),
          "toff_panel": panel, "toff_strawhv": off_hv, "toff_strawcal": off_cal,
          "toff_hv": np.float32(((0.0 - delay) + panel) + off_hv).astype(np.float64),
          "toff_cal": np.float32(((0.0 - delay) + panel) + off_cal).astype(np.float64),
          "dead": np.zeros(n), "noisy": np.zeros(n), "halfvp": resp.pop("halfvp"), "pmpscale": rng.uniform(0.9, 1.1, n)}
    cond = {"scalar": dict(SH_SCALAR), **resp, "straw": st}
    nev, per = 200, 10
    ev = np.repeat(np.arange(nev), per)
    sid = (rng.integers(0, 36, ev.size) << 10) | (rng.integers(0, 6, ev.size) << 7) | rng.integers(0, 96, ev.size)
    tdc0 = np.where(rng.uniform(size=ev.size) < 0.7, rng.integers(500, 3000, ev.size),
                    rng.integers(3000, 2_000_000, ev.size))
    tdc1 = tdc0 + rng.integers(-300, 300, ev.size)
    pbt = list(rng.uniform(0.0, 50.0, nev))
    s0 = (17 << 10) | (3 << 7) | 48
    u0 = int(hitreco.unique_straw(np.int64(s0)))
    for t0, t1, b in _pinned(rng, st, u0):
        ev, sid = np.append(ev, len(pbt)), np.append(sid, s0)
        tdc0, tdc1 = np.append(tdc0, t0), np.append(tdc1, t1)
        pbt.append(b)
    m = ev.size
    nadc = rng.integers(8, 16, m)
    d = {"ev": ev, "sid": sid.astype(np.uint16), "tdc0": tdc0, "tdc1": tdc1, "tot0": rng.integers(0, 20, m),
         "tot1": rng.integers(0, 20, m), "nadc": nadc, "adc": rng.integers(0, 1024, nadc.sum()),
         "pbt": np.asarray(pbt, np.float64), "evkey": np.zeros((len(pbt), 3), int)}
    return cond, d, rng.integers(0, 1024, m)                   # StrawDigi PMP: a uint16 ADC count


def reference_hits(scenario, cond, d, edep, cuts=None):
    """REF.combo_hit for every digi, with the port's float energy (and the selection bits under cuts)."""
    srep = REF.StrawResponse(_cfg(scenario))
    st, sc = cond["straw"], cond["scalar"]
    rows = []
    for i in range(len(d["ev"])):
        u = int(hitreco.unique_straw(np.int64(d["sid"][i])))
        straw = {k: float(st[k][u]) for k in ("midx", "midy", "midz", "dirx", "diry", "dirz", "hlen")} | _terms(st, u)
        rows.append(REF.combo_hit(srep, int(d["sid"][i]), straw, (int(d["tdc0"][i]), int(d["tdc1"][i])),
                                  (int(d["tot0"][i]), int(d["tot1"][i])), REF.F(edep[i]), float(d["pbt"][d["ev"][i]]),
                                  sc["tdcLSB"], sc["totLSB"], cuts))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def edge_cuts(want):
    """Time cuts on two hits' float times where the stock comparison (double time against the float cut) and a
    comparison of the stored float time disagree: minT = float(time) of a hit whose double time is below it, maxT =
    float(time) of a later hit whose double time is above it (minE, maxE: values that are not floats)."""
    t, td = want["time"], want["time_d"]
    lo = np.flatnonzero(td < t.astype(np.float64))
    hi = np.flatnonzero(td > t.astype(np.float64))
    i = lo[np.argmin(t[lo])]
    j = hi[np.argmax(t[hi])]
    assert t[i] < t[j]
    return dict(minT=float(t[i]), maxT=float(t[j]), minE=1.0e-4, maxE=5.0e-3, minR=350.0, maxR=750.0), i, j


def check_hits(scenario, cond, d, got, cuts, ports_ptime, tolerance=False):
    """A port's straw hits (columns, eend, tdiv and the selection bits under cuts) against the transcription, bit for
    bit (tolerance: et0 / et1 bit for bit, the other float columns within 2 float32 ulp: JAX off the CPU); and the
    pinned digis pin what they are meant to."""
    want = reference_hits(scenario, cond, d, np.asarray(got["edep"], np.float32), cuts)
    m = len(d["ev"])
    i = np.arange(m - 3 * NPIN, m)
    us = hitreco.unique_straw(d["sid"][i].astype(np.int64))
    st, lsb = cond["straw"], SH_SCALAR["tdcLSB"]
    c, p, q = i[:NPIN], i[NPIN:2 * NPIN], i[2 * NPIN:]
    old = np.array([_one_offset(int(d["tdc0"][k]), lsb, st["toff_cal"][u]) for k, u in zip(c, us[:NPIN])])
    assert np.all(d["pbt"][d["ev"][c]] == 0.0) and np.all(old != want["et0"][c]), (old, want["et0"][c])
    t = np.array([REF.calibrateTimes(int(d["tdc0"][k]), lsb, *(_terms(st, u)[n] for n in ("delay", "panel", "straw_cal")))
                  for k, u in zip(p, us[NPIN:2 * NPIN])])
    oldp = (t - np.float32(d["pbt"][d["ev"][p]])).astype(np.float32)
    assert np.all(oldp != want["et0"][p]), (oldp, want["et0"][p])
    e0, e1 = want["et0"][q], want["et1"][q]
    assert np.all((e1 - e0).astype(np.float64) != e1.astype(np.float64) - e0.astype(np.float64))
    flag = np.asarray(got["flag"])
    bit = lambda b: ((flag >> hitreco.FLAG[b]) & 1) == 1
    for b in ("tdiv", "energysel", "radsel", "timesel"):
        assert np.array_equal(bit(b), want[b]), (b, np.flatnonzero(bit(b) != want[b])[:5])
    assert np.array_equal(np.asarray(got["eend"]).astype(np.int64), want["eend"])
    keys = ["et0", "et1", "time", "wdist", "x", "y", "z", "uvar", "timevar", "dtime"] + (["ptime"] if ports_ptime else [])
    if "vvar" in got:   # stock: vvar = rout * rout * inv3 with `static const float inv3 = 1.0/3.0`, stored as float
        rout = SH_SCALAR["strawOuterRadius"]
        vvar = np.float32(rout * rout * np.float64(np.float32(1.0 / 3.0)))
        assert vvar != np.float32(rout * rout / 3.0)              # the case separates the float inv3 from a double 1/3
        _bits_equal(got["vvar"], np.full(len(np.asarray(got["vvar"])), vvar, np.float32), "vvar")
    if tolerance:
        for k in ("et0", "et1"):
            _bits_equal(got[k], want[k], k)
        for k in keys:
            a = np.asarray(got[k], np.float64)
            assert np.all(np.abs(a - want[k]) <= 2 * np.spacing(np.abs(want[k]).astype(np.float32))), k
    else:
        for k in keys:
            _bits_equal(got[k], want[k], k)
    return want
