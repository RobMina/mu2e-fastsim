"""JAX pulse reco (pulsefit_jax) against the numpy reference (pulsefit) on synthetic waveforms: identical pulse finding
and parameters to fit tolerance, including double pulses, below-threshold, undershoot pedestal and saturation."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
jax = pytest.importorskip("jax")
from crvfastsim.reco import pulsefit as PF                 # noqa: E402
from crvfastsim.reco import pulsefit_jax as PJ             # noqa: E402
from crvfastsim.reco.waveform import WAVEFORM_MODELS as WF_MODELS   # noqa: E402
from mu2efastsim import precision as dprec                 # noqa: E402

# JAX vs NumPy bounds per device float (MU2EFS_DEVICE_FLOAT). float64: the two fits and sums agree to rounding.
# float32: the Levenberg-Marquardt fit runs in float32 (eps 1.2e-7) over ~10 iterations, so PE (an area of the fitted
# Gumbel) agrees to ~1e-4 relative (measured: up to 7e-5) and the time to ~1e-3 ns (float32 spacing at 1e3 ns is 6e-5
# ns, times the fit's conditioning); the waveform volts are float32 sums of O(10) charges of O(0.1) V (1e-6 V), so an
# ADC count can differ by one where V * 2300 + pedestal lies within 2e-3 of a rounding edge.
PE_RTOL = 5e-4 if dprec.SINGLE else 1e-6
TIME_ATOL = 1e-2 if dprec.SINGLE else 1e-4
VOLT_ATOL = 1e-6 if dprec.SINGLE else 1e-12
ADC_DIFF = 1 if dprec.SINGLE else 0


def _compiles(f):
    """Compiled-variant count of a jitted kernel; dprec.jit's float32 wrapper keeps its jax.jit under .jitted."""
    return getattr(f, "jitted", f)._cache_size()

# Small coincidence tiers for the chain_jax.run tests (the tiers of test_coinc_jax_per_sector_cuts). The default
# coinc_jax.TIERS pad every chunk to their full row capacity (16384/8192/2048 rows per sector type), which set the time
# and memory of these tests, not the event count. Groups beyond the last tier take the NumPy fallback, as in
# production. The production tiers still run per PR in test_chain_reco_contract.
TIERS_T = ((16, 6, 256), (64, 12, 64))


@pytest.fixture
def small_tiers(monkeypatch):
    from crvfastsim.reco import coinc_jax as CJ
    original = CJ.find_async
    monkeypatch.setattr(CJ, "find_async", lambda *a, **kw: original(*a, **kw, tiers=TIERS_T))


def _batch(W=300, L=36, seed=2):
    rng = np.random.default_rng(seed)
    t = (100 + np.arange(L)) * PF.PERIOD
    adc = np.zeros((W, L), np.int64)
    for i in range(W):
        y = PF.gumbel(t, rng.uniform(150, 3000), t[4] + rng.uniform(-6, 6), rng.uniform(12, 24))
        if i % 3 == 0:   # second pulse
            y += PF.gumbel(t, rng.uniform(100, 1500), t[12] + rng.uniform(-6, 6), rng.uniform(12, 24))
        adc[i] = np.clip(np.round(y + 2045 + rng.normal(0, 2.0, L)), 0, 4095)
    adc[0, :] = 2045                       # flat: no pulse
    adc[1, 0] = 2030                       # pedestal undershoot
    n = np.full(W, L)
    n[5] = 12
    return adc, n, np.full(W, 100), np.full(W, 2045.0), np.full(W, 400.0), np.full(W, 30.0)


@pytest.mark.parametrize("model", sorted(PF.RECO_MODELS))
def test_jax_matches_numpy(model):
    args = _batch()
    cfg = PF.RECO_MODELS[model]
    ref = PF.reconstruct(*args, cfg)
    d = PJ.reconstruct_dense(*[np.asarray(a) for a in args], cfg=cfg)
    out = PJ.to_flat(d)
    assert not out["window_overflow"].any()
    assert np.array_equal(out["wf"], ref["wf"]) and np.array_equal(out["seq"], ref["seq"])
    assert np.array_equal(out["failed"], ref["failed"])
    good = ~ref["failed"]
    assert np.max(np.abs(out["pe"][good] / ref["pe"][good] - 1)) < PE_RTOL
    assert np.max(np.abs(out["time"][good] - ref["time"][good])) < TIME_ATOL
    assert np.array_equal(out["wf_near_threshold"], ref["wf_near_threshold"])
    assert np.array_equal(out["reflected"], ref["reflected"])


@pytest.mark.parametrize("model", sorted(WF_MODELS))
def test_waveform_jax_matches_numpy(model):
    from crvfastsim.reco import waveform as WF
    from crvfastsim.reco import waveform_jax as WJ
    cfg = WF.WAVEFORM_MODELS[model]
    rng = np.random.default_rng(4)
    rows = []
    for c in range(60):
        n = rng.integers(1, 60)
        t = np.sort(300.0 + rng.exponential(10.0, n) + (500.0 if c % 5 == 0 else 0.0) * (np.arange(n) > n // 2))
        rows.append((np.full(n, c), t, rng.uniform(0.8, 1.2, n) * cfg.single_pe_reference_charge))
    chan = np.concatenate([r[0] for r in rows]); t = np.concatenate([r[1] for r in rows]); q = np.concatenate([r[2] for r in rows])
    tdc0 = rng.random(60) * 12.5
    a = WF.synthesize(chan, t, q, tdc0, cfg)
    b = WJ.synthesize(chan, t, q, tdc0, cfg)
    assert len(a["chan"]) == len(b["chan"]) > 0
    assert np.array_equal(a["chan"], b["chan"]) and np.array_equal(a["starttdc"], b["starttdc"])
    assert np.max(np.abs(np.asarray(a["adc"], np.int64) - np.asarray(b["adc"], np.int64))) <= ADC_DIFF
    assert np.max(np.abs(a["volt"] - b["volt"])) < VOLT_ATOL


def test_coinc_jax_matches_numpy():
    """JAX coincidence finder == coinc.py (scalar and vectorized) on synthetic tracks, noise and showers, with small
    tiers so promotion and the numpy fallback are exercised."""
    from crvfastsim.reco import coinc as C
    from crvfastsim.reco import coinc_jax as CJ
    from crvfastsim.reco import synth
    from crvfastsim.reco.cli import _coinc_geom
    G = _coinc_geom()
    P = synth.coinc_events(300, G, seed=7, shower_frac=0.1, shower_mean=40)
    status = np.zeros(4 * len(G.sector), np.int64)
    status[np.random.default_rng(1).choice(len(status), 40, replace=False)] = 1   # PE compensation path
    cols = [P[k] for k in ("ev", "idx", "bar", "sipm", "time", "pe", "seq")]
    out = CJ.find(*cols, G, status, tiers=((8, 4, 256), (16, 6, 128), (32, 8, 64)))
    assert len(out["fallback_events"]) > 0
    ref, refv = set(), set()
    ev = P["ev"]
    for e in np.unique(ev):
        a, b = np.searchsorted(ev, e), np.searchsorted(ev, e, side="right")
        p = {k: P[k][a:b] for k in ("idx", "bar", "sipm", "time", "pe", "seq")}
        ref |= {(int(e), r["sectortype"], tuple(sorted(r["pulses"]))) for r in C.find_event(p, G, status)}
        refv |= {(int(e), r["sectortype"], tuple(sorted(r["pulses"]))) for r in C.find_event(p, G, status, vectorized=True)}
    assert len(ref) > 100
    assert refv == ref
    assert CJ.cluster_keys(out) == ref


@pytest.mark.slow   # production tiers; chunk invariance per PR in test_reco_dispatch
def test_chain_jax_chunking_and_consistency():
    """Pipelined pulses -> coincidences: the clusters do not depend on the chunking and equal coinc_jax.find run on the
    chain's own pulses."""
    from crvfastsim.reco import chain_jax, synth
    from crvfastsim.reco import coinc_jax as CJ
    from crvfastsim.reco.cli import _coinc_geom
    G = _coinc_geom()
    W = synth.chain_events(400, G, seed=11)
    status = np.zeros(4 * len(G.sector), np.int64)
    key = lambda outs: set().union(*[CJ.cluster_keys(o) for o in outs])
    a, _ = chain_jax.run(W, G, status, n_chunks=1, batch=4096)
    b, _ = chain_jax.run(W, G, status, n_chunks=3, batch=4096)
    assert len(key(a)) > 100 and key(a) == key(b)
    import dataclasses
    cfg = dataclasses.replace(PF.RecoConfig(), max_pulses=3)
    rows = np.arange(len(W["ev"]))
    wrow, seq, pe, tm, _ = chain_jax._pulse_collect(chain_jax._pulse_dispatch(W, rows, cfg, 4096, 12), W, rows,
                                                    PF.RecoConfig())
    ev = W["ev"][wrow]
    ref = CJ.find(ev, np.arange(len(ev)) - np.searchsorted(ev, ev), W["bar"][wrow], W["sipm"][wrow], tm, pe, seq, G,
                  status)
    assert CJ.cluster_keys(ref) == key(a)


def test_repro_bit_identical_per_seed(small_tiers):
    """R5: the jitted stages are bit-identical for the same seed and differ for another seed."""
    from crvfastsim.reco import repro
    from crvfastsim.reco.cli import _coinc_geom
    G = _coinc_geom()
    a, b, c = (repro.fingerprint(repro.run(150, G, seed=s, batch=2048)) for s in (5, 5, 6))
    assert a == b
    assert all(a[k] != c[k] for k in repro.STAGES)


def test_knobs_are_runtime_data_no_recompile():
    """Physics settings of the pulse reco, waveform synthesis and coincidence finder are data: sweeping them reuses the
    compiled kernels (one compilation per shape), and the result follows the knob."""
    import dataclasses
    from crvfastsim.reco import coinc as C
    from crvfastsim.reco import coinc_jax as CJ
    from crvfastsim.reco import synth
    from crvfastsim.reco import waveform as WF
    from crvfastsim.reco import waveform_jax as WJ
    from crvfastsim.reco.cli import _coinc_geom
    args = [np.asarray(a) for a in _batch(W=64)]
    base = PF.RecoConfig()
    n0 = _compiles(PJ._reconstruct_dense)
    npul = []
    for thr in (30.0, 40.0, 80.0, 160.0):
        for b in (17.0, 19.0):
            cfg = dataclasses.replace(base, min_adc_difference=thr, default_beta=b, max_beta=45.0)
            npul.append(int(PJ.reconstruct_dense(*args, cfg=cfg)["npulse"].sum()))
    assert _compiles(PJ._reconstruct_dense) - n0 == 1
    assert npul[0] >= npul[2] >= npul[4] >= npul[6] and npul[0] > npul[6]
    # waveform: noise and threshold
    rng = np.random.default_rng(1)
    chan = np.repeat(np.arange(20), 15)
    t = 300.0 + np.sort(rng.exponential(8.0, (20, 15)), 1).ravel()
    q = np.full(len(t), WF.WaveformConfig().single_pe_reference_charge)
    n1 = _compiles(WJ.synth_dense)
    nd = []
    for noise, mv in ((0.0, 0.0275), (4e-4, 0.0275), (8e-4, 0.05)):
        # the Offline v13_41_00 front end fits L=24 (v13_52_00 waveforms run to the end cap, 16 periods further)
        cfg = dataclasses.replace(WF.WAVEFORM_V13_41, noise=noise, min_voltage=mv)
        nd.append(len(WJ.synthesize(chan, t, q, np.zeros(20), cfg, rng_key=__import__("jax").random.PRNGKey(0),
                                    Q=16, L=24)["chan"]))
    assert _compiles(WJ.synth_dense) - n1 == 1 and nd[0] > 0
    # coincidence finder: PE threshold and time window of every sector
    G = _coinc_geom()
    P = synth.coinc_events(200, G, seed=3)
    status = np.zeros(4 * len(G.sector), np.int64)
    cols = [P[k] for k in ("ev", "idx", "bar", "sipm", "time", "pe", "seq")]
    tiers = ((32, 8, 256), (64, 12, 64))
    CJ.find(*cols, G, status, tiers=tiers)
    n2 = _compiles(CJ.find_dense)
    ncl = []
    for thr, dt in ((4.0, 20.0), (8.0, 10.0), (30.0, 10.0)):
        cuts = {k: dataclasses.replace(c, pe_threshold=thr, max_dt=dt if k != "EX" else 2 * dt)
                for k, c in C.EXTRACTED_V04.items()}
        ncl.append(len(CJ.find(*cols, G, status, cfg=C.FinderConfig(cuts=cuts), tiers=tiers)["cl_event"]))
    assert _compiles(CJ.find_dense) == n2
    assert ncl[0] >= ncl[1] >= ncl[2] and ncl[0] > ncl[2]


def test_coinc_jax_per_sector_cuts():
    """Cuts that differ between sectors of one type (Run 2 style) match the numpy port event by event."""
    import dataclasses
    from crvfastsim.reco import coinc as C
    from crvfastsim.reco import coinc_jax as CJ
    from crvfastsim.reco import synth
    from crvfastsim.reco.cli import _coinc_geom
    G = _coinc_geom()
    P = synth.coinc_events(300, G, seed=21, shower_frac=0.1, shower_mean=40)
    status = np.zeros(4 * len(G.sector), np.int64)
    cuts = dict(C.EXTRACTED_V04)
    for m in ("M1", "M3", "M5", "M7"):
        cuts[m] = dataclasses.replace(cuts[m], coincidence_layers=3, max_dt_adjacent=6.0)
    cuts["M2"] = dataclasses.replace(cuts["M2"], pe_threshold=20.0, max_slope_diff=1.0)
    cuts["M4"] = dataclasses.replace(cuts["M4"], min_slope=-1.0, max_slope=1.0, final_max_distance=80.0)
    cuts["T1"] = dataclasses.replace(cuts["T1"], coincidence_layers=3, max_dt=14.0)
    cuts["T2"] = dataclasses.replace(cuts["T2"], min_cluster_pes=400.0)
    cfg = C.FinderConfig(cuts=cuts)
    assert CJ.type_params(G, cfg)[4].ns == (3, 4)
    out = CJ.find(*[P[k] for k in ("ev", "idx", "bar", "sipm", "time", "pe", "seq")], G, status, cfg=cfg,
                  tiers=((16, 6, 256), (64, 12, 64)))
    ref, ev = set(), P["ev"]
    for e in np.unique(ev):
        a, b = np.searchsorted(ev, e), np.searchsorted(ev, e, side="right")
        p = {k: P[k][a:b] for k in ("idx", "bar", "sipm", "time", "pe", "seq")}
        ref |= {(int(e), r["sectortype"], tuple(sorted(r["pulses"]))) for r in C.find_event(p, G, status, cfg)}
    assert len(ref) > 100
    assert CJ.cluster_keys(out) == ref


def test_chain_jax_adds_db_time_offsets(small_tiers):
    """chain_jax.run shifts pulse times by the per-waveform DB time offset W['toff'] (CrvRecoPulsesFinder
    useTimeOffsetDB); with toff = 0 the clusters equal the run without it, and a uniform shift moves every cluster
    time by the same amount."""
    from crvfastsim.reco import chain_jax, synth
    from crvfastsim.reco.cli import _coinc_geom
    G = _coinc_geom()
    W = synth.chain_events(150, G, seed=4)
    status = np.zeros(4 * len(G.sector), np.int64)
    cat = lambda outs, k: np.concatenate([o[k] for o in outs])
    a, _ = chain_jax.run(W, G, status, n_chunks=1, batch=4096)
    b, _ = chain_jax.run(dict(W, toff=np.zeros(len(W["ev"]))), G, status, n_chunks=1, batch=4096)
    c, _ = chain_jax.run(dict(W, toff=np.full(len(W["ev"]), 7.5)), G, status, n_chunks=1, batch=4096)
    assert np.array_equal(cat(a, "cl_start"), cat(b, "cl_start")) and len(cat(a, "cl_start")) > 50
    assert np.allclose(cat(c, "cl_start") - cat(a, "cl_start"), 7.5)


def test_backend_tiers_skip_h32_on_oneapi(monkeypatch):
    """On oneAPI the H=32 tier is dropped (SPIR-V compile abort); other backends keep every tier."""
    import jax
    from crvfastsim.reco import coinc_jax as CJ
    tiers = ((16, 6, 1), (32, 8, 1), (64, 12, 1))
    assert CJ.backend_tiers(tiers) == ((tiers[0], tiers[2]) if CJ.is_oneapi() else tiers)

    class Client:
        platform_version = "x"

    class OneapiDevice:   # the plugin reports platform 'gpu'; the type name and device kind identify it
        platform, device_kind, client = "gpu", "Intel(R) Data Center GPU Max 1550", Client()
    monkeypatch.setattr(CJ.jax, "devices", lambda *a: [OneapiDevice()])
    assert CJ.is_oneapi() and CJ.backend_tiers(tiers) == (tiers[0], tiers[2])


def test_chain_jax_detail_matches_numpy_finder(small_tiers):
    """keep_pulses / with_pos (the EventNtuple view of the fast chain): the clusters and, per cluster, the JAX position
    equal coinc.py's on the chain's own pulses, the default output is unchanged, and the member table points into the
    kept pulses."""
    from crvfastsim.reco import chain_jax, synth
    from crvfastsim.reco import coinc as C
    from crvfastsim.reco import coinc_jax as CJ
    from crvfastsim.reco.cli import _coinc_geom
    G = _coinc_geom()
    W = synth.chain_events(200, G, seed=7)
    status = np.zeros(4 * len(G.sector), np.int64)
    a, _ = chain_jax.run(W, G, status, n_chunks=2, batch=4096)
    b, _ = chain_jax.run(W, G, status, n_chunks=2, batch=4096, keep_pulses=True, with_pos=True)
    assert set().union(*[CJ.cluster_keys(o) for o in a]) == set().union(*[CJ.cluster_keys(o) for o in b])
    n = 0
    for o in b:
        P = o["pulses"]
        assert o["cl_pos"].shape == (len(o["cl_event"]), 3)
        ref = {}
        for e in np.unique(P["ev"]):
            lo, hi = np.searchsorted(P["ev"], e), np.searchsorted(P["ev"], e, side="right")
            p = {k: P[k][lo:hi] for k in ("idx", "bar", "sipm", "time", "pe", "seq")}
            for r in C.find_event(p, G, status):
                ref[(int(e), r["sectortype"], tuple(sorted(r["pulses"])))] = np.asarray(r["pos"])
        oc = np.lexsort((o["mem_idx"], o["mem_cl"]))
        for i in range(len(o["cl_event"])):
            mem = tuple(sorted(o["mem_idx"][o["mem_cl"] == i].tolist()))
            k = (int(o["cl_event"][i]), int(o["cl_type"][i]), mem)
            assert np.allclose(o["cl_pos"][i], ref[k], atol=1e-6)
            n += 1
        assert len(o["cl_event"]) == len(ref)
        assert len(oc) == len(o["mem_idx"])
    assert n > 50


def test_ntview_links_and_frame(small_tiers):
    """reco.ntview: crvHitIndex points at the pulse's own cluster, nHits/PEsPerLayer are member sums, positions are
    in the detector frame."""
    from crvfastsim import geometry
    from crvfastsim.reco import chain_jax, ntview, synth
    from crvfastsim.reco.cli import _coinc_geom
    import awkward as ak
    G = _coinc_geom()
    geom = geometry.from_offline_config(geometry.find_counters("Offline/Mu2eG4/geom/crv_counters_extracted_v04.txt"))
    W = synth.chain_events(120, G, seed=5)
    status = np.zeros(4 * len(G.sector), np.int64)
    outs, _ = chain_jax.run(W, G, status, n_chunks=1, batch=4096, keep_pulses=True, with_pos=True)
    c, p, ev = ntview.build(outs, geom)
    assert len(c) == len(p) == len(ev)
    hi = p["crvpulses.crvHitIndex"]
    assert ak.all(hi < ak.num(c["crvcoincs.sectorType"]))
    nh = ak.to_numpy(ak.flatten(c["crvcoincs.nHits"]))
    cnt = ak.to_numpy(ak.flatten(ak.run_lengths(ak.sort(hi[hi >= 0]))))
    assert nh.sum() == cnt.sum() == int(ak.sum(hi >= 0))
    pe_l = ak.to_numpy(ak.flatten(ak.sum(c["crvcoincs.PEsPerLayer[4]"], axis=-1)))
    assert np.allclose(pe_l, ak.to_numpy(ak.flatten(c["crvcoincs.PEs"])), rtol=1e-4)
    y = ak.to_numpy(ak.flatten(p["crvpulses.pos.fCoordinates.fY"]))
    z = ak.to_numpy(ak.flatten(p["crvpulses.pos.fCoordinates.fZ"]))
    assert y.min() > 4000 and np.abs(z).max() < 5000


def test_bounded_scan_matches_dense():
    """bounded=True (peak scans to the longest waveform, rounds until none finds a pulse) changes no found pulse."""
    adc, n, start, ped, area, height = _batch(W=120)
    L = adc.shape[1]
    adc = np.concatenate([adc, np.full((adc.shape[0], 2 * L), 2045, np.int64)], 1)   # padding past every n
    n = n.copy()
    n[7] = 24
    args = [np.asarray(a) for a in (adc, n, start, ped, area, height)]
    cfg = PF.RecoConfig()
    dense = jax.device_get(PJ.reconstruct_dense(*args, cfg=cfg))
    bounded = jax.device_get(PJ.reconstruct_dense(*args, cfg=cfg, bounded=True))
    assert dense["npulse"].max() < cfg.max_pulses        # some rounds are skipped
    found = dense["found"]
    assert found.any() and (~found).any()
    for k in ("found", "npulse", "ped", "pedfromdb", "wf_near_threshold", "window_overflow", "rounds_exhausted"):
        np.testing.assert_array_equal(bounded[k], dense[k], err_msg=k)
    for k, v in dense.items():
        if v.shape == found.shape and k != "found":
            np.testing.assert_array_equal(bounded[k][found], v[found], err_msg=k)


def test_coinc_cpu_groups_per_call_give_the_same_clusters(monkeypatch):
    """CPU_GROUPS_PER_CALL caps each tier's groups per kernel call on a CPU backend: the same clusters and cluster
    properties as the uncapped tiers, with calls split into several (cap 16 on tiers of 256 / 64: more find_dense
    calls, none above 16 groups), quiet events and showers, uniform and per-sector cuts; the cap applies on a CPU only
    and None turns it off."""
    import dataclasses
    from crvfastsim.reco import coinc as C
    from crvfastsim.reco import coinc_jax as CJ
    from crvfastsim.reco import synth
    from crvfastsim.reco.cli import _coinc_geom
    G = _coinc_geom()
    status = np.zeros(4 * len(G.sector), np.int64)
    cuts = dict(C.EXTRACTED_V04)
    cuts["M2"] = dataclasses.replace(cuts["M2"], max_slope_diff=1.0)
    tiers = ((16, 6, 256), (64, 12, 64))
    original, calls = CJ.find_dense, []

    def spy(valid, *a, **k):   # groups per kernel call
        calls.append(valid.shape[0])
        return original(valid, *a, **k)
    monkeypatch.setattr(CJ, "find_dense", spy)
    monkeypatch.setattr(CJ.jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(CJ, "CPU_GROUPS_PER_CALL", 16)
    assert CJ.backend_tiers(tiers) == ((16, 6, 16), (64, 12, 16))
    for shower in (0.0, 0.2):
        P = synth.coinc_events(200, G, seed=13, shower_frac=shower, shower_mean=60)
        cols = [P[k] for k in ("ev", "idx", "bar", "sipm", "time", "pe", "seq")]
        for cfg in (C.FinderConfig(), C.FinderConfig(cuts=cuts)):
            out, shapes = {}, {}
            for cap in (None, 16):
                monkeypatch.setattr(CJ, "CPU_GROUPS_PER_CALL", cap)
                calls.clear()
                out[cap] = CJ.find(*cols, G, status, cfg=cfg, tiers=tiers)
                shapes[cap] = list(calls)
            assert max(shapes[16]) <= 16 < max(shapes[None]) and len(shapes[16]) > len(shapes[None])
            a, b = out[None], out[16]
            assert len(a["cl_event"]) > 50
            assert set(a) == set(b)
            for k in a:
                np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=k)
    monkeypatch.setattr(CJ, "CPU_GROUPS_PER_CALL", 16)
    monkeypatch.setattr(CJ.jax, "default_backend", lambda: "gpu")
    assert CJ.backend_tiers(tiers) == tiers


def test_coinc_k_tiers_give_the_same_clusters(monkeypatch):
    """find_dense with combination slot-count tiers (k_tiers, the device mixing default on CPU): the same clusters and
    cluster properties as the single K, with uniform and per-sector cuts, quiet events (small tiers) and showers (busy
    (side, layer) slots: the full K)."""
    import dataclasses
    from functools import partial
    from crvfastsim.reco import coinc as C
    from crvfastsim.reco import coinc_jax as CJ
    from crvfastsim.reco import synth
    from crvfastsim.reco.cli import _coinc_geom
    G = _coinc_geom()
    status = np.zeros(4 * len(G.sector), np.int64)
    cuts = dict(C.EXTRACTED_V04)
    for m in ("M1", "M3"):
        cuts[m] = dataclasses.replace(cuts[m], coincidence_layers=3)
    cuts["M2"] = dataclasses.replace(cuts["M2"], max_slope_diff=1.0)
    original = CJ.find_dense
    for shower in (0.0, 0.2):
        P = synth.coinc_events(200, G, seed=11, shower_frac=shower, shower_mean=60)
        cols = [P[k] for k in ("ev", "idx", "bar", "sipm", "time", "pe", "seq")]
        for cfg in (C.FinderConfig(), C.FinderConfig(cuts=cuts)):
            out = {}
            for kt in (None, (2, 4, 8)):
                monkeypatch.setattr(CJ, "find_dense", partial(original, k_tiers=kt) if kt else original)
                out[kt] = CJ.find(*cols, G, status, cfg=cfg, tiers=((16, 6, 256), (64, 12, 64)))
            a, b = out[None], out[(2, 4, 8)]
            assert len(a["cl_event"]) > 50
            assert set(a) == set(b)
            for k in a:
                np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=k)
