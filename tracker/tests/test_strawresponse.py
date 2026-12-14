"""StrawResponse halfPropV, wpRes and the TOTdriftTime binning of the straw-hit ports against a scalar transcription
(strawresponse_reference.py), with the tracker conditions of Offline v13_52_00 (SimJob MDC2025bj): the Run 1A default
of Offline #2112 (12 energy bins of 0.5 keV, centralWirePos 0, 96 per-straw-number half propagation velocities,
16 x 12 TOT bins) and the Run 2 scenario of run2conditions_epilog.fcl (59 bins of 0.1 keV, 65 mm, one velocity,
16 x 5 TOT bins). Ports: trkfastsim.reco.hitreco (numpy), hitreco_jax, trigger.device.hits (float32 and float64
chains), and the conditions files (extract_conditions / load_conditions)."""
import json

import numpy as np
import pytest

import strawresponse_reference as REF
from test_digi import FIX, FIX_RUN2
from trkfastsim.digi import digicond as DC
from trkfastsim.reco import hitreco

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


@pytest.mark.parametrize("scenario", ["run1a", "run2"])
def test_response_tables_follow_the_scenario(scenario):
    """response_tables is StrawResponseMaker: the energy grid, the per-energy tables, the TOT grids and tables (minus
    the 0.1 ns TOTdriftTime subtracts) and the per-unique-straw velocity of the configuration."""
    cfg = _cfg(scenario)
    ref = REF.StrawResponse(cfg)
    r = hitreco.response_tables(cfg)
    if scenario == "run1a":
        assert (r["ebin"], len(r["halfvpscale"]), r["central"]) == (0.5, 12, 0.0)
        assert r["tot_bins"] == [16, 5.0, 12, 0.0005]
        assert len(cfg["strawHalfPropVelocity"]) == 96 and np.ptp(r["halfvp"]) > 50.0
    else:
        assert (r["ebin"], len(r["halfvpscale"]), r["central"]) == (0.1, 59, 65.0)
        assert r["tot_bins"] == [16, 5.0, 5, 0.0005]
        assert cfg["strawHalfPropVelocity"] == [] and np.all(r["halfvp"] == 100.0)
    assert (r["wbuf"], r["slfac"], r["errfac"]) == (2.0, 0.9, 1.0)
    assert np.array_equal(np.arange(len(r["halfvpscale"])) * r["ebin"], ref.edep)
    assert np.array_equal(r["halfvp"], ref.strawHalfvp)
    assert np.array_equal(r["halfvp"][:96], np.asarray(cfg["strawHalfPropVelocity"] or [100.0] * 96, float))
    assert np.array_equal(r["totdtime"], np.asarray(ref.totdtime) - 0.1)
    assert np.array_equal(r["totderror"], ref.totderror)
    for k, v in (("halfvpscale", ref.halfvpscale), ("centres", ref.centres), ("resslope", ref.resslope)):
        assert np.array_equal(r[k], v), k


def test_response_tables_refuse_what_is_not_ported():
    """Lengths as StrawResponseMaker checks them, a strawHalfPropVelocity list that is not a multiple of 96, and the
    rmsLongErrors / truncateLongitudinal false branches (not ported) are refused."""
    for kw in (dict(eHalfPVScale=[1.0] * 11), dict(eBins=13), dict(totEBins=11), dict(totDriftError=[1.0]),
               dict(strawHalfPropVelocity=[90.0] * 95), dict(rmsLongErrors=False), dict(truncateLongitudinal=False)):
        with pytest.raises(ValueError):
            hitreco.response_tables({**_cfg("run1a"), **kw})
    assert len(hitreco.response_tables({**_cfg("run1a"), "strawHalfPropVelocity": [90.0] * 192})["halfvp"]) == 20736


@pytest.mark.parametrize("scenario", ["run1a", "run2"])
def test_numpy_port_matches_reference(scenario):
    """hitreco.half_prop_v, wp_res and the TOT tables at tot_index equal the transcription bit for bit."""
    a, want = _cases(scenario)
    c = _tables(scenario)
    us = hitreco.unique_straw(a["sid"])
    _bits_equal(hitreco.half_prop_v(c, a["kedep"], us), want["hpv"], "halfPropV")
    _bits_equal(hitreco.wp_res(c, a["kw"], a["wl"]), want["wres"], "wpRes")
    i = hitreco.tot_index(c, a["tot"], a["en"])
    _bits_equal(c["totdtime"][i], want["dtime"], "TOTdriftTime")
    _bits_equal(c["totderror"][i], want["tres"], "TOTdriftTimeError")


@pytest.mark.parametrize("scenario", ["run1a", "run2"])
def test_jax_port_matches_reference(scenario):
    """hitreco_jax's response pieces (jitted, float64 with explicit casts) equal the transcription bit for bit on the
    CPU; on a GPU within 2 ulp (XLA may reassociate there)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trkfastsim.reco import hitreco_jax as HJ
    a, want = _cases(scenario)
    t = _tables(scenario)
    c = {k: jnp.asarray(np.asarray(t[k], np.float64)) for k in ("halfvpscale", "centres", "resslope")}
    c.update(halfvp=jnp.asarray(t["straw"]["halfvp"]), ebin=jnp.float64(t["ebin"]), central=jnp.float64(t["central"]))
    tb = tuple(t["tot_bins"])
    f = jax.jit(lambda c, k, us, kw, wl, tot, en: (HJ.half_prop_v(c, k, us), HJ.wp_res(c, kw, wl),
                                                   HJ.tot_index(tb, tot, en)))
    hpv, wres, i = f(c, a["kedep"], hitreco.unique_straw(a["sid"]), a["kw"], a["wl"], a["tot"], a["en"])
    i = np.asarray(i)
    _bits_equal(t["totdtime"][i], want["dtime"], "TOTdriftTime")
    _bits_equal(t["totderror"][i], want["tres"], "TOTdriftTimeError")
    if jax.default_backend() == "cpu":
        _bits_equal(hpv, want["hpv"], "halfPropV")
        _bits_equal(wres, want["wres"], "wpRes")
    else:
        np.testing.assert_allclose(np.asarray(hpv), want["hpv"], rtol=4.5e-16, atol=0)
        np.testing.assert_allclose(np.asarray(wres), want["wres"], rtol=4.5e-16, atol=0)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("scenario", ["run1a", "run2"])
def test_device_hits_match_reference(scenario, precision):
    """trigger.device.hits' halfPropV, wpRes and TOT binning (stock-exact: float64 steps in either chain precision,
    products not fused) equal the transcription bit for bit; the float32 chain runs eagerly with the global x64 flag
    off, the float64 chain jitted."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import exact, hits
    a, want = _cases(scenario)
    t = _tables(scenario)
    c = {k: np.asarray(t[k], np.float64) for k in ("halfvpscale", "centres", "resslope")}
    c.update(halfvp=np.asarray(t["straw"]["halfvp"], np.float64), ebin=np.float64(t["ebin"]),
             central=np.float64(t["central"]))
    tb = tuple(t["tot_bins"])
    us = hitreco.unique_straw(a["sid"])
    # the ComboHit energy and TOT are float: kedep = 1000 * double(energy); the wpRes |wdist| here float32-exact
    en, tot = a["en"].astype(np.float32), a["tot"].astype(np.float32)
    e_hpv = np.float32(a["kedep"] / 1000.0)
    kedep_hpv = 1000.0 * e_hpv.astype(np.float64)
    e_w = np.float32(a["kw"] / 1000.0)
    kedep_w = 1000.0 * e_w.astype(np.float64)
    wl = a["wl"].astype(np.float32)
    ref = REF.StrawResponse(_cfg(scenario))
    want_hpv = np.array([ref.halfPropV(int(s), float(k)) for s, k in zip(a["sid"], kedep_hpv)])
    want_w = np.array([ref.wpRes(float(k), float(w)) for k, w in zip(kedep_w, wl.astype(np.float64))])

    def run(e1, u, e2, w, tt, ee):
        with exact.strict(u):
            cj = {k: jnp.asarray(v) for k, v in c.items()}
            d = lambda x: jnp.asarray(x).astype(jnp.float64)
            return (hits.half_prop_v(cj, 1000.0 * d(e1), jnp.asarray(u)), hits.wp_res(cj, 1000.0 * d(e2), d(w)),
                    hits.tot_index(tb, d(tt), d(ee)))

    with jax.enable_x64(precision == "float64"):
        f = jax.jit(run) if precision == "float64" else run
        hpv, wres, i = f(e_hpv, us, e_w, wl, tot, en)
        hpv, wres, i = np.asarray(hpv), np.asarray(wres), np.asarray(i)
    assert hpv.dtype == np.float64 and wres.dtype == np.float64
    _bits_equal(hpv, want_hpv, "halfPropV")
    _bits_equal(wres, want_w, "wpRes")
    _bits_equal(t["totdtime"][i], want["dtime"], "TOTdriftTime")
    _bits_equal(t["totderror"][i], want["tres"], "TOTdriftTimeError")


def _dumper_tree(scenario, legacy=False):
    """A StrawHitTableDumper conditions row for three straws: with the sr_* response branches (the job's strawResponse
    and TOTdriftTime at every bin), or (legacy) only the older probes."""
    cfg = _cfg(scenario)
    ref = REF.StrawResponse(cfg)
    sids = np.array([0, 1, (3 << 10) | (2 << 7) | 40], np.int64)
    us = hitreco.unique_straw(sids)
    g = {"sid": sids, "kgrid": 0.005 * np.arange(1201)}
    for k in ("midx", "midy", "midz", "dirx", "diry", "dirz", "hlen", "pmpscale", "toff_hv", "toff_cal", "dead",
              "noisy"):
        g[k] = np.arange(3, dtype=np.float64) + 1.0
    g.update({k: 1.0 for k in ("tdcLSB", "adcLSB", "totLSB", "strawGain", "eionPerQ", "pmpScaleAvg",
                               "strawOuterRadius")}, nADCPreSamples=5)
    s0 = int(sids[0])
    g["hpv2"] = np.array([ref.halfPropV(int(s), 2.0) for s in sids])
    g["hpv_s0"] = np.array([ref.halfPropV(s0, k) for k in g["kgrid"]])
    g["wpres0"] = np.array([ref.wpRes(k, 0.0) for k in g["kgrid"]])
    g["wpres200"] = np.array([ref.wpRes(k, 200.0) for k in g["kgrid"]])
    g["totdt"] = np.array([ref.TOTdriftTime(2.0 * i + 1.0, 0.0005 * j + 0.00025) for i in range(100) for j in range(10)])
    g["totde"] = np.array([ref.TOTdriftTimeError(2.0 * i + 1.0, 0.0005 * j + 0.00025) for i in range(100)
                           for j in range(10)])
    if not legacy:
        nt, ne = ref.totTBins, ref.totEBins
        g.update(sr_ebins=len(ref.edep), sr_ebinwidth=float(cfg["eBinWidth"]), sr_halfvpscale=ref.halfvpscale,
                 sr_central=ref.central, sr_centres=ref.centres, sr_resslope=ref.resslope, sr_rmslong=1, sr_trunclong=1,
                 sr_tottbins=nt, sr_tottbinwidth=ref.totTBinWidth, sr_totebins=ne, sr_totebinwidth=ref.totEBinWidth,
                 sr_wbuf=2.0, sr_slfac=0.9, sr_errfac=1.0, halfvp=np.array([ref.strawHalfvp[u] for u in us]),
                 sr_totdt=[ref.TOTdriftTime(ref.totTBinWidth * (i + 0.5), ref.totEBinWidth * (j + 0.5))
                           for i in range(nt) for j in range(ne)],
                 sr_totde=[ref.TOTdriftTimeError(ref.totTBinWidth * (i + 0.5), ref.totEBinWidth * (j + 0.5))
                           for i in range(nt) for j in range(ne)])
    return g, us


class _Tree:
    def __init__(self, g):
        self.g = g

    def arrays(self, library="np"):
        return {k: [np.asarray(v)] for k, v in self.g.items()}


@pytest.mark.parametrize("scenario", ["run1a", "run2"])
def test_extract_conditions_from_dumped_tables(scenario, tmp_path, monkeypatch):
    """extract_conditions with the dumper's sr_* branches: the response tables and the per-straw velocity of the job,
    through the JSON file and load_conditions, give the transcription's halfPropV / wpRes / TOT bins."""
    g, us = _dumper_tree(scenario)
    monkeypatch.setattr(hitreco, "tree", lambda path, name="events": _Tree(g))
    hitreco.extract_conditions("ref.root", tmp_path / "c.json")
    c = hitreco.load_conditions(tmp_path / "c.json")
    want = hitreco.response_tables(_cfg(scenario))
    for k in ("ebin", "central", "tot_bins", "wbuf", "slfac", "errfac"):
        assert c[k] == want[k], k
    for k in ("halfvpscale", "centres", "resslope", "totdtime", "totderror"):
        assert np.array_equal(c[k], want[k]), k
    assert np.array_equal(c["straw"]["halfvp"][us], want["halfvp"][us])
    a, w = _cases(scenario)
    keep = np.isin(hitreco.unique_straw(a["sid"]), us)
    _bits_equal(hitreco.half_prop_v(c, a["kedep"][keep], hitreco.unique_straw(a["sid"][keep])), w["hpv"][keep],
                "halfPropV")
    _bits_equal(hitreco.wp_res(c, a["kw"], a["wl"]), w["wres"], "wpRes")


def test_legacy_conditions_only_for_the_earlier_tables(tmp_path, monkeypatch):
    """A conditions tree without the sr_* branches is read on the pre-#2112 grid only when its probes show the earlier
    tables (Run 2 scenario: one velocity, 5 TOT energy bins); the Run 1A tables are refused. Conditions files written
    before the grid was stored get it filled in on the same condition."""
    g, _ = _dumper_tree("run1a", legacy=True)
    monkeypatch.setattr(hitreco, "tree", lambda path, name="events": _Tree(g))
    with pytest.raises(ValueError, match="#2112"):
        hitreco.extract_conditions("ref.root", tmp_path / "a.json")
    g, _ = _dumper_tree("run2", legacy=True)
    monkeypatch.setattr(hitreco, "tree", lambda path, name="events": _Tree(g))
    c = hitreco.extract_conditions("ref.root", tmp_path / "b.json")
    assert (c["ebin"], c["central"], c["tot_bins"]) == (0.1, 65.0, [16, 5.0, 5, 0.0005])
    r = hitreco.response_tables(_cfg("run2"))
    np.testing.assert_allclose(c["halfvpscale"], r["halfvpscale"] / r["halfvpscale"][0], rtol=1e-14)
    np.testing.assert_allclose(c["centres"], r["centres"], rtol=1e-14)
    np.testing.assert_allclose(c["resslope"], r["resslope"], rtol=1e-9, atol=1e-15)
    assert np.array_equal(c["totdtime"], r["totdtime"]) and np.array_equal(c["totderror"], r["totderror"])
    old = json.loads((tmp_path / "b.json").read_text())
    for k in ("ebin", "central", "wbuf", "slfac", "errfac"):
        old.pop(k)
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert hitreco.load_conditions(tmp_path / "old.json")["ebin"] == 0.1
    old["straw"]["halfvp"] = [90.0, 80.0, 70.0]
    (tmp_path / "bad.json").write_text(json.dumps(old))
    with pytest.raises(ValueError):
        hitreco.load_conditions(tmp_path / "bad.json")


SH_SCALAR = {"tdcLSB": 0.0390625, "adcLSB": 0.4883, "totLSB": 4.0, "strawGain": 3000.0, "eionPerQ": 0.0277,
             "pmpScaleAvg": 1.3, "strawOuterRadius": 2.5, "nADCPreSamples": 3}


def _pinned(rng, tc, th):
    """(tdc0, tdc1, pbt) digis on one straw (calibrated offsets tc, th) whose times pin the float steps: `pbt` ones where
    float(t) - float(pbt) != float(t - pbt) (TDCTimes -= pbtOffset subtracts the double), `dt` ones where the float
    difference t_hv - t_cal is not the double one (cal time near 0 after the bunch time)."""
    lsb = SH_SCALAR["tdcLSB"]
    pbt, dts = [], []
    for _ in range(4000):
        if len(pbt) >= 8 and len(dts) >= 8:
            break
        t0 = int(rng.integers(800, 3000))
        b = float(rng.uniform(0.0, 50.0))
        t = REF.F(t0 * lsb + tc)
        if len(pbt) < 8 and REF.F(t - REF.F(b)) != REF.F(float(t) - b):
            pbt.append((t0, t0 + int(rng.integers(-300, 300)), b))
        b = float(t) - float(rng.uniform(0.05, 1.0))                  # cal time 0.05 - 1 ns after the bunch time
        t1 = t0 + int(rng.integers(100, 300))
        e0, e1 = REF.F(float(t) - b), REF.F(float(REF.F(t1 * lsb + th)) - b)
        if len(dts) < 8 and float(e1 - e0) != float(e1) - float(e0):
            dts.append((t0, t1, b))
    assert len(pbt) == 8 and len(dts) == 8, (len(pbt), len(dts))
    return pbt + dts


def _hit_case(scenario, seed=23):
    """Conditions and digis for the full straw-hit arithmetic: random straws (3D directions, so every position sum is
    exercised), float calibrated offsets, per-event bunch times, TDCs over short and long times, plus the pinned digis
    of `_pinned` (each its own event)."""
    rng = np.random.default_rng(seed)
    resp = hitreco.response_tables(_cfg(scenario))
    n = hitreco.NUSTRAWS
    u = rng.normal(size=(3, n))
    u /= np.linalg.norm(u, axis=0)
    st = {"midx": rng.uniform(-700, 700, n), "midy": rng.uniform(-700, 700, n), "midz": rng.uniform(-1500, 1500, n),
          "dirx": u[0], "diry": u[1], "dirz": u[2], "hlen": rng.uniform(200, 600, n),
          "toff_hv": np.float32(rng.normal(0, 1, n)).astype(np.float64),
          "toff_cal": np.float32(rng.normal(0, 1, n)).astype(np.float64), "dead": np.zeros(n), "noisy": np.zeros(n),
          "halfvp": resp.pop("halfvp"), "pmpscale": rng.uniform(0.9, 1.1, n)}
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
    for t0, t1, b in _pinned(rng, st["toff_cal"][u0], st["toff_hv"][u0]):
        ev, sid = np.append(ev, len(pbt)), np.append(sid, s0)
        tdc0, tdc1 = np.append(tdc0, t0), np.append(tdc1, t1)
        pbt.append(b)
    m = ev.size
    nadc = rng.integers(8, 16, m)
    d = {"ev": ev, "sid": sid.astype(np.uint16), "tdc0": tdc0, "tdc1": tdc1, "tot0": rng.integers(0, 20, m),
         "tot1": rng.integers(0, 20, m), "nadc": nadc, "adc": rng.integers(0, 1024, nadc.sum()),
         "pbt": np.asarray(pbt, np.float64), "evkey": np.zeros((len(pbt), 3), int)}
    return cond, d, rng.uniform(-20.0, 1000.0, m)


def _reference_hits(scenario, cond, d, edep):
    """REF.combo_hit for every digi, with the port's float energy."""
    srep = REF.StrawResponse(_cfg(scenario))
    st, sc = cond["straw"], cond["scalar"]
    rows = []
    for i in range(len(d["ev"])):
        u = int(hitreco.unique_straw(np.int64(d["sid"][i])))
        straw = {k: float(st[k][u]) for k in ("midx", "midy", "midz", "dirx", "diry", "dirz", "hlen", "toff_cal",
                                               "toff_hv")}
        rows.append(REF.combo_hit(srep, int(d["sid"][i]), straw, (int(d["tdc0"][i]), int(d["tdc1"][i])),
                                  (int(d["tot0"][i]), int(d["tot1"][i])), REF.F(edep[i]), float(d["pbt"][d["ev"][i]]),
                                  sc["tdcLSB"], sc["totLSB"]))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


@pytest.mark.parametrize("port", ["numpy", "jax", "device-float32", "device-float64"])
@pytest.mark.parametrize("scenario", ["run1a", "run2"])
def test_straw_hits_follow_the_stock_float_steps(scenario, port):
    """Full straw hits against REF.combo_hit, bit for bit: the bunch time subtracted from the float TDC time in double
    (float -= double), the float t_hv - t_cal and t_early - ptime, the double position sums rounded to float, Rho in
    float, and no product fused into the add after it (hitreco_jax: `_rounded`; device: exact.m). The pinned digis
    are hits where float(t) - float(pbt) differs from float(t - pbt), and where the float t_hv - t_cal differs from the
    double difference. The device chain runs in float32 (eager, global x64 off) and float64 (jitted)."""
    cond, d, pmp = _hit_case(scenario)
    want_keys = ("et0", "et1", "eend", "time", "wdist", "x", "y", "z", "uvar", "timevar", "dtime")
    if port == "numpy":
        got = hitreco.straw_hits(d, cond, "mc")
    elif port == "jax":
        jax = pytest.importorskip("jax")
        from trkfastsim.reco import hitreco_jax
        got = hitreco_jax.straw_hits(d, cond, "mc")
    else:
        jax = pytest.importorskip("jax")
        from trigger.device import hits
        c, tb = hits.device_conditions(cond)
        s = hits.sh_settings({"MinimumTime": 0.0, "MaximumTime": 1.0e5, "MinimumEnergy": 0.0, "MaximumEnergy": 1.0,
                              "MinimumRadius": 300.0, "MaximumRadius": 800.0, "FitType": 5})
        s["kalfit"] = True
        nev = len(d["pbt"])
        sel = [np.flatnonzero(d["ev"] == e) for e in range(nev)]
        p = hits.pack_events({"sid": [d["sid"][i].astype(np.int64) for i in sel], "tdc0": [d["tdc0"][i] for i in sel],
                              "tdc1": [d["tdc1"][i] for i in sel], "tot0": [d["tot0"][i] for i in sel],
                              "tot1": [d["tot1"][i] for i in sel], "pmp": [pmp[i] for i in sel], "pbt": d["pbt"],
                              "spill": np.ones(nev, np.int64)})
        with jax.enable_x64(port == "device-float64"):
            if port == "device-float64":
                out = jax.jit(lambda p, c: hits.straw_hits(p, c, s, tb))(p, c)
            else:
                out = hits.straw_hits(p, c, s, tb)
            out = {k: np.asarray(v) for k, v in out.items()}
        valid = out["valid"]
        got = {k: v[valid] for k, v in out.items() if v.shape == valid.shape}  # rows in event order = digi order
    want = _reference_hits(scenario, cond, d, np.asarray(got["edep"], np.float32))
    # the pinned digis: float(t) - float(pbt) is not the stock time; the float t_hv - t_cal is not the double one
    i = np.arange(len(d["ev"]) - 16, len(d["ev"]))
    us = hitreco.unique_straw(d["sid"][i].astype(np.int64))
    t = np.float32(d["tdc0"][i] * SH_SCALAR["tdcLSB"] + cond["straw"]["toff_cal"][us])
    old = (t - np.float32(d["pbt"][d["ev"][i]])).astype(np.float32)
    assert np.all(old[:8] != want["et0"][i[:8]]), (old[:8], want["et0"][i[:8]])
    e0, e1 = want["et0"][i[8:]], want["et1"][i[8:]]
    assert np.all((e1 - e0).astype(np.float64) != e1.astype(np.float64) - e0.astype(np.float64))
    flag = np.asarray(got["flag"])
    bit = lambda b: ((flag >> hitreco.FLAG[b]) & 1) == 1
    assert np.array_equal(bit("tdiv"), want["tdiv"])
    assert np.array_equal(bit("radsel"), (want["rho"] >= np.float32(300.0)) & (want["rho"] <= np.float32(800.0)))
    assert np.array_equal(np.asarray(got["eend"]).astype(np.int64), want["eend"])
    keys = [k for k in want_keys if k != "eend"] + (["ptime"] if port in ("numpy", "jax") else [])
    if port == "jax" and jax.default_backend() != "cpu":
        for k in ("et0", "et1"):
            _bits_equal(got[k], want[k], k)
        for k in keys:
            a = np.asarray(got[k], np.float64)
            assert np.all(np.abs(a - want[k]) <= 2 * np.spacing(np.abs(want[k]).astype(np.float32))), k
        return
    for k in keys:
        _bits_equal(got[k], want[k], k)
