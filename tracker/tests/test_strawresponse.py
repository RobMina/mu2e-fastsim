"""StrawResponse halfPropV, wpRes and the TOTdriftTime binning of the straw-hit ports against a scalar transcription
(strawresponse_reference.py), with the tracker conditions of Offline v13_52_00 (SimJob MDC2025bj): the Run 1A default
of Offline #2112 (12 energy bins of 0.5 keV, centralWirePos 0, 96 per-straw-number half propagation velocities,
16 x 12 TOT bins) and the Run 2 scenario of run2conditions_epilog.fcl (59 bins of 0.1 keV, 65 mm, one velocity,
16 x 5 TOT bins); full straw hits against createComboHit's transcription. Ports here: trkfastsim.reco.hitreco (numpy),
hitreco_jax, and the conditions files (extract_conditions / load_conditions). The device port (trigger.device.hits)
runs the same cases in the umbrella's tests/test_trigger_device_strawresponse.py: the tracker suite imports no
workflow package."""
import json

import numpy as np
import pytest

import strawresponse_reference as REF
from strawhit_cases import WIDE, _bits_equal, _cases, _cfg, _tables, check_hits, edge_cuts, hit_case, reference_hits
from trkfastsim.reco import hitreco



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
                           for i in range(nt) for j in range(ne)],
                 sr_elecdelay=0.3187, toff_panel=np.array([0.25, 0.25, -1.75]),
                 toff_strawhv=np.array([0.1, -0.3, 0.7]), toff_strawcal=np.array([-0.2, 0.4, 0.9]))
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
    delay, panel, hv, cal = hitreco.time_offsets(c)                   # calibrateTimes' separate terms
    assert delay == 0.3187
    for k, v in (("toff_panel", panel), ("toff_strawhv", hv), ("toff_strawcal", cal)):
        assert np.array_equal(v[us], g[k]), k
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
    delay, panel, hv, cal = hitreco.time_offsets(hitreco.load_conditions(tmp_path / "b.json"))
    us = hitreco.unique_straw(np.asarray(g["sid"], np.int64))       # without the separate terms: calibrateTimes(0)
    assert delay == 0.0 and np.all(panel == 0.0)
    assert np.array_equal(hv[us], g["toff_hv"]) and np.array_equal(cal[us], g["toff_cal"])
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


@pytest.mark.parametrize("port", ["numpy", "jax"])
@pytest.mark.parametrize("scenario", ["run1a", "run2"])
def test_straw_hits_follow_the_stock_float_steps(scenario, port):
    """Full straw hits against REF.combo_hit, bit for bit: calibrateTimes' terms added in its order
    (tdc * tdcLSB - electronicsTimeDelay + panel offset + straw offset, in double, then float), the bunch time
    subtracted in double (float -= double), the float t_hv - t_cal and t_early - ptime, the double position sums rounded
    to float, Rho in float, no product fused into the add after it (hitreco_jax: `_rounded`), and the selection bits as
    StrawHitRecoUtils compares (float cuts; the double time). Pinned digis: the one-offset calibrateTimes form rounds
    differently, float(t) - float(pbt) differs from float(t - pbt), the float t_hv - t_cal differs from the double
    difference; the time cuts sit on two hits whose float time equals the cut and whose double time is outside."""
    cond, d, _ = hit_case(scenario)
    if port == "numpy":
        run = lambda s: hitreco.straw_hits(d, cond, s)
    else:
        jax = pytest.importorskip("jax")
        from trkfastsim.reco import hitreco_jax
        run = lambda s: hitreco_jax.straw_hits(d, cond, s)
    first = run(WIDE)
    cuts, i, j = edge_cuts(reference_hits(scenario, cond, d, np.asarray(first["edep"], np.float32)))
    got = run(cuts)
    want = check_hits(scenario, cond, d, got, cuts, ports_ptime=True,
                      tolerance=port == "jax" and jax.default_backend() != "cpu")
    assert not want["timesel"][i] and not want["timesel"][j]
    assert want["time"][i] == np.float32(cuts["minT"]) and want["time"][j] == np.float32(cuts["maxT"])


@pytest.mark.parametrize("scenario", ["run1a", "run2"])
def test_straw_hits_with_conditions_as_jit_constants(scenario):
    """The production device chains jit the straw hits with the conditions and settings closed over (compile-time
    constants, where XLA would turn a division by a constant into a reciprocal product): the same columns, bit for bit,
    as the conditions passed as arguments. hitreco_jax runs in float64; the float32 trigger port (trigger/device/hits.py)
    has its own jitted-constants test (tests/test_trigger_device_strawresponse.py)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trkfastsim.reco import hitreco_jax as HJ
    cond, d, _ = hit_case(scenario)
    dcond = HJ.device_conditions(cond)
    p = HJ.pack_digis(d, dcond["npre"])
    arrs = {k: jnp.asarray(v) for k, v in p.items() if k != "n"}
    tab = {k: v for k, v in dcond.items() if k not in ("tot_bins", "npre")}
    s = {k: jnp.float64(HJ.SH_SETTINGS["mc"][k]) for k in HJ.SH_KEYS}
    args = HJ._straw_hits_jit(arrs, tab, s, npre=dcond["npre"], tot_bins=dcond["tot_bins"])
    const = jax.jit(lambda a: HJ._straw_hits(a, tab, s, dcond["npre"], dcond["tot_bins"]))(arrs)
    n = p["n"]
    for k in args:
        a, b = np.asarray(args[k])[:n], np.asarray(const[k])[:n]
        assert a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8)), k
