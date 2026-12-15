"""Device calo trigger stage on synthetic digis: the geometry as Offline builds it, and the hit, cluster and filter
ports (Offline v13_52_00, SimJob MDC2025bj) against the literal stock transcription (`calo_reference`), bit for bit."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

HITS = {"deltaTPulses": 11.0, "nPEperMeV": 30.0, "noiseLevelMeV": 0.55, "nSigmaNoise": 4.0,
        "caphriEDepMax": 5.0, "caphriEDepMin": 1.0}
CLUSTERS = {"EminSeed": 10.0, "EnoiseCut": 1.0, "ExpandCut": 1.0, "deltaTime": 10.0, "timeOffset": -61.0,
            "minSiPMPerHit": 2, "extendSearch": True}
CALIB = {"ADC2MeVCsI": 0.0625, "ADC2MeVlyso": 0.00375, "timeoffset": 0.0, "useDb": False}
COUNTER = {"DiskID": [0, 1], "MinClusterEnergy": 50.0, "MaxClusterEnergy": 200.0, "MinNCel": 1, "MaxNCel": 20,
           "MinClusterRadius": 0.0, "MinNCl": 1}
RMC = {"DiskID": [0, 1], "MinClusterEnergy": 20.0, "MaxClusterEnergy": 200.0, "MinNCel": 2, "MaxNCel": 10,
       "MinClusterRadius": 490.0, "MinNCl": 1}
COSMIC = {"MinNCrystalHits": 0, "MinEnergy": 20.0, "MaxEnergy": 600.0, "MinNumCelinout": 1, "MinNumCeldiagver": 2,
          "MinCelEneCut": 3.0, "OutRadius": 580.0, "InnerRadius": 460.0, "diagminval": 1.5, "diagmaxval": 2.5,
          "dyminval": 50.0}
NN_EVAL = {"minEtoTest": 20.0, "maxEtoTest": 2000.0, "minRtoTest": 0.0, "maxRtoTest": 1000.0, "minTtoTest": 0.0,
           "maxTtoTest": 1600.0}
NN_FILTER = {**NN_EVAL, "minMVAScore": 0.5}
LH = {"MinClusterEnergy": 20.0, "ClusterEnergyStep": 10.0, "MinClusterRadialDist": 350.0,
      "ClusterRadialDistStep": 50.0, "MinLikelihoodCut": [-5.0, -5.0]}


def _geo():
    from trigger.device import calogeom
    return calogeom.build()


def test_calo_geometry_as_offline_builds_it():
    """674 crystals per disk from Offline's crystal file; first ring of at most 6 and second of at most 12
    neighbours, symmetric, on the same disk; the FF frame is the disk-local x, y."""
    g = _geo()
    assert g["disk"].tolist() == [0] * 674 + [1] * 674
    nb, nn = g["neighbors"], g["next_neighbors"]
    assert (nb >= 0).sum(1).max() == 6 and (nn >= 0).sum(1).max() == 12
    for c in range(1348):
        for x in nb[c][nb[c] >= 0]:
            assert c in nb[x] and g["disk"][x] == g["disk"][c]
        for x in nn[c][nn[c] >= 0]:
            assert c in nn[x] and x not in nb[c]
    assert np.array_equal(g["ff"][:, 0], g["local_x"]) and np.array_equal(g["ff"][:, 1], g["local_y"])
    assert np.allclose(g["ff"][:, 2], 0.0, atol=1e-9)
    assert g["caphri"].sum() == 4 and abs(g["crystal_size"] - 34.3) < 1e-12


def _events(rng, n_events, geo):
    """Synthetic digis: a few showers of neighbouring crystals per event, two SiPMs each (with readout noise), some
    lone SiPMs, a pin diode, a short waveform; and pulses at other times."""
    nb = geo["neighbors"]
    rows = []
    for e in range(n_events):
        ev = []
        for _ in range(rng.integers(0, 4)):
            seed = int(rng.integers(0, 1348))
            ring = [seed] + [int(x) for x in nb[seed] if x >= 0 and rng.random() < 0.7]
            for x in list(ring[1:]):
                ring += [int(y) for y in nb[x] if y >= 0 and rng.random() < 0.2]
            t0 = int(rng.integers(40, 300))
            e0 = rng.uniform(5, 120)
            for k, c in enumerate(dict.fromkeys(ring)):
                ec = e0 * (1.0 if k == 0 else rng.uniform(0.01, 0.4))
                dt = int(rng.integers(0, 2))
                pk0 = int(rng.integers(2, 20))
                for sp in (0, 1):
                    if rng.random() < 0.05:
                        continue
                    amp = max(1, int(ec / 0.0625 * rng.normal(1, 0.04)))
                    pk = pk0 + int(rng.integers(0, 2))
                    length = int(rng.integers(3, 40)) if rng.random() < 0.03 else int(rng.integers(pk + 2, 60))
                    wf = (rng.integers(0, 6, length) + 50).tolist()
                    if pk < length:
                        wf[pk] = 50 + amp
                    ev.append((2 * c + sp, t0 + dt, min(pk, length - 1), wf))
        for _ in range(rng.integers(0, 3)):
            c = int(rng.integers(0, 1348))
            ev.append((2 * c, int(rng.integers(0, 400)), 5, (rng.integers(0, 6, 30) + 50 + 300 * (np.arange(30) == 5)).tolist()))
        if rng.random() < 0.2:
            ev.append((2696 + int(rng.integers(0, 4)), 100, 5, [50] * 30))
        order = rng.permutation(len(ev))
        rows.append([ev[i] for i in order])
    return rows


def _flat(rows):
    out = {k: [] for k in ("entry", "sipm", "t0", "peakpos", "wf_start", "wf_len")}
    samples = []
    for e, ev in enumerate(rows):
        for sipm, t0, pk, wf in ev:
            out["entry"].append(e); out["sipm"].append(sipm); out["t0"].append(t0); out["peakpos"].append(pk)
            out["wf_start"].append(len(samples)); out["wf_len"].append(len(wf)); samples += wf
    out = {k: np.asarray(v, np.int64) for k, v in out.items()}
    out["samples"] = np.asarray(samples, np.int64)
    out["n"] = np.asarray([len(ev) for ev in rows], np.int64)
    return out


@pytest.fixture(scope="module")
def stage():
    pytest.importorskip("jax")
    import jax
    from trigger.device import calo
    import calo_reference as ref
    geo = _geo()
    s = calo.settings(HITS, CLUSTERS, CALIB, geo)
    rng = np.random.default_rng(11)
    rows = _events(rng, 96, geo)
    pbt = rng.uniform(-230, -190, len(rows)).astype(np.float32)
    dg = calo.pack_digis(_flat(rows), len(rows))
    keys = ("valid", "sipm", "t0", "peakpos", "wf_len", "s0", "s1", "s2", "s3", "s_peak")
    hits, cl = jax.jit(lambda d, p: calo.reconstruct(d, p, s))({k: dg[k] for k in keys}, pbt)
    hits = {k: np.asarray(v) for k, v in hits.items()}
    cl = {k: np.asarray(v) for k, v in cl.items()}
    adc = lambda sipm: np.float32(0.00375) if geo["caphri"][sipm // 2] else np.float32(0.0625)
    want = []
    for e, ev in enumerate(rows):
        h, _ = ref.make_hits([r[0] for r in ev], [r[1] for r in ev], [r[2] for r in ev], [r[3] for r in ev],
                             pbt[e], HITS, adc)
        want.append((h, ref.make_clusters(h, geo, CLUSTERS)))
    return {"s": s, "geo": geo, "hits": hits, "cl": cl, "want": want, "dg": dg, "calo": calo, "ref": ref,
            "pbt": pbt, "keys": keys}


def test_calo_hits_and_clusters_match_the_stock_transcription(stage):
    hits, cl, want = stage["hits"], stage["cl"], stage["want"]
    n_cl = 0
    assert not hits["tie"].any() and not cl["tie"].any() and not cl["fallback"].any()
    for e, (h, c) in enumerate(want):
        n = int(hits["n"][e])
        assert n == len(h), e
        got = [(int(hits["crystal"][e, i]), int(hits["nsipm"][e, i]), hits["time"][e, i], hits["edep"][e, i])
               for i in range(n)]
        assert got == h, e
        assert int(cl["n"][e]) == len(c), e
        for j, ref_c in enumerate(c):
            for k in ("disk", "time", "energy", "cog_x", "cog_y", "size"):
                assert cl[k][e, j] == ref_c[k], (e, j, k)
            assert cl["members"][e, j, :ref_c["size"]].tolist() == ref_c["members"], (e, j)
            n_cl += 1
    assert n_cl > 100 and max(len(c) for _, c in want) >= 3
    assert any(m["size"] >= 4 for _, c in want for m in c)


@pytest.mark.parametrize("x64", [False, True])
def test_calo_filters_match_the_stock_transcription(stage, tmp_path, x64):
    """The filters on random templates and many clusters, in either chain precision (x64 off: the float32 chain). As in
    CaloPaths._decide, reconstruct and the filters run in one jit, so the clusters' double cog never crosses a jit
    boundary; the filter arithmetic is strict float64 in both precisions."""
    import jax
    with jax.enable_x64(x64):
        _filters_match_the_stock_transcription(stage, tmp_path)


def _filters_match_the_stock_transcription(stage, tmp_path):
    import jax
    import jax.numpy as jnp
    calo, ref = stage["calo"], stage["ref"]
    s, geo = stage["s"], stage["geo"]
    rng = np.random.default_rng(3)
    net = {"act": "relu", "norm": True,
           "offset": np.array([0, 1, 0, 0, 0, 0, 0], np.float32), "scale": np.full(7, 0.25, np.float32),
           "layers": [rng.normal(0, 1, (8, 7)).astype(np.float32), rng.normal(0, 1, (8, 1)).astype(np.float32)]}
    tpl_paths = _write_templates(tmp_path, rng)
    tpl = calo.load_templates(*tpl_paths, LH["MinClusterRadialDist"], LH["ClusterRadialDistStep"])
    rtpl = ref.Templates(*tpl_paths, LH["MinClusterRadialDist"], LH["ClusterRadialDistStep"])
    def decide(dg, pbt):                                 # CaloPaths._decide: reconstruct and filters in one jit
        hits, cl = calo.reconstruct(dg, pbt, s)
        with calo.strict(dg["sipm"]):
            return cl, {"counter": calo.counter_pass(cl, COUNTER), "rmc": calo.counter_pass(cl, RMC),
                        "cosmic": calo.cosmic_pass(cl, hits, s, COSMIC),
                        "nn": calo.nn_pass(cl, hits, s, net, NN_EVAL, NN_FILTER),
                        "lh": calo.likelihood_pass(cl, hits, s, tpl, LH)}
    cl, got = jax.jit(decide)({k: stage["dg"][k] for k in stage["keys"]}, stage["pbt"])
    for k in ("n", "members"):                           # the same clusters as the transcription in this precision
        assert np.array_equal(np.asarray(cl[k]), stage["cl"][k]), k
    got = {k: np.asarray(v) for k, v in got.items()}
    for e, (h, c) in enumerate(stage["want"]):
        assert got["counter"][e] == ref.counter_pass(c, COUNTER), e
        assert got["rmc"][e] == ref.counter_pass(c, RMC), e
        assert got["cosmic"][e] == ref.cosmic_pass(c, h, geo, COSMIC), e
        assert got["nn"][e] == ref.nn_pass(c, ref.nn_scores(c, h, geo, net, NN_EVAL), NN_FILTER), e
        assert got["lh"][e] == ref.likelihood_pass(c, h, geo, rtpl, LH), e
    for k in ("counter", "nn", "lh"):
        assert 0 < got[k].sum() < got[k].size, (k, got[k].sum())


def _cluster_cases(geo):
    """Hit lists (crystal, nSiPM, time, eDep) that exercise the v13_52_00 CaloClusterFast scan (Offline#2121), with
    the clusters stock now makes: (hits, [(size, members)]). The first four give other clusters under v13_41; the
    last two are regression checks."""
    nb = [int(x) for x in geo["neighbors"][100] if x >= 0]
    c0, c1, c2 = 100, nb[0], nb[1]
    f = np.float32
    return [
        # the first time-sorted hit joins the later seed's cluster (the scan reaches back to hits.begin())
        ([(c1, 2, f(500.0), f(5.0)), (c0, 2, f(502.0), f(50.0))], [(2, [1, 0])]),
        # a selected hit whose index equals the number of selected hits is no longer taken as used
        ([(c0, 1, f(300.0), f(50.0)), (10, 2, f(200.0), f(30.0)), (700, 2, f(600.0), f(30.0)),
          (c1, 2, f(900.0), f(40.0))], [(1, [1]), (1, [2]), (1, [3])]),
        # the sentinel also dropped a non-seed member: hit 2 (index = 2 selected hits) now joins the seed's cluster
        ([(c2, 1, f(100.0), f(50.0)), (c0, 2, f(500.0), f(50.0)), (c1, 2, f(502.0), f(5.0))], [(2, [1, 2])]),
        # the backward scan passes over a used hit and reaches the first hit, which joins (v13_41: [(1, [1]), (1, [2])])
        ([(c1, 2, f(495.0), f(5.0)), (1000, 2, f(498.0), f(40.0)), (c0, 2, f(502.0), f(50.0))],
         [(1, [1]), (2, [2, 0])]),
        # regression checks, the same clusters under v13_41 and v13_52_00:
        # the backward scan stops after an unused hit outside deltaTime (a neighbour, left out of the cluster)
        ([(c2, 2, f(100.0), f(5.0)), (c1, 2, f(500.0), f(5.0)), (c0, 2, f(502.0), f(50.0))], [(2, [2, 1])]),
        # used hits are passed over by the backward scan, unused ones within deltaTime are kept
        ([(1000, 2, f(480.0), f(40.0)), (c1, 2, f(495.0), f(5.0)), (c0, 2, f(502.0), f(50.0)),
          (c2, 2, f(503.0), f(4.0))], [(1, [0]), (3, [2, 1, 3])]),
    ]


@pytest.mark.parametrize("x64", [False, True])
def test_calo_cluster_scan_follows_offline_2121(x64):
    """CaloClusterFast at v13_52_00 (isUsed flags, backward scan on std::prev): the device clusters equal the
    transcription and the clusters stock makes on hand-made hits, in both precisions of the chain."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    import calo_reference as ref
    from trigger.device import calo
    geo = _geo()
    s = calo.settings(HITS, CLUSTERS, CALIB, geo)
    cases = _cluster_cases(geo)
    H = max(len(h) for h, _ in cases)
    pad = lambda col, fill, dt: np.asarray([[r[col] for r in h] + [fill] * (H - len(h)) for h, _ in cases], dt)
    hits = {"crystal": pad(0, -1, np.int32), "nsipm": pad(1, 0, np.int32), "time": pad(2, 0.0, np.float32),
            "edep": pad(3, 0.0, np.float32), "valid": np.asarray([[i < len(h) for i in range(H)] for h, _ in cases])}

    def run(h):
        with calo.strict(h["crystal"]):
            return jax.vmap(lambda x: calo._clusters_event(x, s, H))(h)

    with jax.enable_x64(x64):
        cl = jax.jit(run)({k: jnp.asarray(v) for k, v in hits.items()})
    cl = {k: np.asarray(v) for k, v in cl.items()}
    for e, (h, want) in enumerate(cases):
        r = ref.make_clusters(h, geo, CLUSTERS)
        assert [(c["size"], c["members"]) for c in r] == want, e
        assert int(cl["n"][e]) == len(want) and not cl["tie"][e] and not cl["overflow"][e], e
        for j, c in enumerate(r):
            for k in ("disk", "time", "energy", "cog_x", "cog_y", "size"):
                assert cl[k][e, j] == c[k], (e, j, k)
            assert cl["members"][e, j, :c["size"]].tolist() == c["members"], (e, j)


# _th1f / _th2f build ROOT histograms with uproot.writing.identify.to_TH1x / to_TH2x, which are not documented API:
# their positional signatures have changed between uproot releases, so an uproot upgrade must re-check these two.
def _th1f(values, edges):
    """A TH1F (stock CaloLikelihood reads TH1F): uproot writes a (values, edges) tuple as a TH1D."""
    from uproot.writing.identify import to_TAxis, to_TH1x
    v = np.asarray(values, np.float32)
    data = np.zeros(len(v) + 2, np.float32)
    data[1:-1] = v
    ax = to_TAxis("xaxis", "", len(v), float(edges[0]), float(edges[-1]))
    return to_TH1x("", "", data, float(v.size), float(v.sum()), float((v * v).sum()), 0.0, 0.0,
                   np.zeros(0, np.float64), ax)


def _th2f(values, xedges, yedges):
    """A TH2F of in-range values [x bin, y bin]; ROOT's global bin is x + (nx + 2) * y."""
    from uproot.writing.identify import to_TAxis, to_TH2x
    v = np.asarray(values, np.float32)
    nx, ny = v.shape
    full = np.zeros((ny + 2, nx + 2), np.float32)
    full[1:-1, 1:-1] = v.T
    xa = to_TAxis("xaxis", "", nx, float(xedges[0]), float(xedges[-1]))
    ya = to_TAxis("yaxis", "", ny, float(yedges[0]), float(yedges[-1]))
    return to_TH2x("", "", full.ravel(), float(v.size), float(v.sum()), float((v * v).sum()), 0.0, 0.0, 0.0, 0.0,
                   0.0, np.zeros(0, np.float64), xa, ya)


def _write_templates(tmp_path, rng):
    """Small CaloLikelihood templates in the stock layout (TH1F rDist, TH2F x = radius, y = variable)."""
    uproot = pytest.importorskip("uproot")
    names2 = {"eRDist": (0, 800), "e1RDist": (0, 1.2), "e2RDist": (0, 1.2), "e2e1RDist": (0, 1.2), "e3RDist": (0, 1.2),
              "e4RDist": (0, 1.2), "nCrRDist": (0, 20)}
    paths = []
    for kind, sub, suffix in (("sig", "cluster_electron", "2"), ("bkg", "cluster_all", "0")):
        p = tmp_path / f"lh_{kind}.root"
        with uproot.recreate(p) as f:
            for disk in (0, 1):
                f[f"ceAna/{sub}/clDisk{disk}_rDist{suffix}"] = _th1f(rng.random(40).astype(np.float32) + 0.05,
                                                                    np.linspace(0, 800, 41))
                for nm in ("E", "e1eRatio", "nCr", "e2eRatio", "e2e1Ratio"):   # loaded (and checked) by stock only
                    f[f"ceAna/{sub}/clDisk{disk}_{nm}{suffix}"] = _th1f(np.ones(10, np.float32), np.linspace(0, 1, 11))
                for nm, (lo, hi) in names2.items():
                    f[f"ceAna/{sub}/clDisk{disk}_{nm}{suffix}"] = _th2f(
                        (rng.random((80, 24)) * (rng.random((80, 24)) > 0.2)).astype(np.float32),
                        np.linspace(0, 800, 81), np.linspace(lo, hi, 25))
        paths.append(str(p))
    return paths


def test_calo_digi_count_and_paths_plan():
    pytest.importorskip("jax")
    from trigger.device import calo, calopaths, menu
    n = np.array([0, 199, 200, 5000, 5001])
    ok = np.asarray(calo.digi_count_pass(n, {"useCaloDigi": True, "useStrawDigi": False, "minNCaloDigi": 200,
                                             "maxNCaloDigi": 5000, "maxCaloEnergy": -1}))
    assert ok.tolist() == [False, False, True, True, False]
    cfg = menu.parse_fcl(PLAN_MENU)
    assert calopaths.plan(cfg) == {"calo_cluster_50": ("counter", ["F50"]), "calo_NNCE": ("nn", ["NE", "NF"]),
                                   "minBias_CDCount": ("digicount", ["DC"])}


PLAN_MENU = """
physics: {
  producers: {
    CaloHitMakerFast: { module_type: "CaloHitMakerFast" }
    CaloClusterFast: { module_type: "CaloClusterFast" }
    NE: { module_type: "CaloNNEval" }
    TZ: { module_type: "TZClusterFinder" }
  }
  filters: {
    PS: { module_type: "PrescaleEvent" }
    F50: { module_type: "CaloClusterCounterFilter" }
    NF: { module_type: "FilterEcalNNTrigger" }
    DC: { module_type: "DigiFilter" useCaloDigi: true }
    TCF: { module_type: "TimeClusterFilter" }
    TI: { module_type: "MergeTriggerInfo" }
  }
  calo_cluster_50: [ PS, CaloHitMakerFast, CaloClusterFast, F50, TI ]
  calo_NNCE: [ PS, CaloHitMakerFast, CaloClusterFast, NE, NF, TI ]
  minBias_CDCount: [ PS, DC ]
  apr_TC_calo: [ PS, CaloHitMakerFast, CaloClusterFast, TZ, TCF, TI ]
  trigger_paths: [ "425:calo_cluster_50", "401:calo_NNCE", "610:minBias_CDCount", "511:apr_TC_calo" ]
}
"""


def test_calo_seed_sort_is_libstdcxx_on_the_tolerant_comparator():
    """calo._sort_lt gives the order of the reference's libstdc++ std::sort with CaloClusterFast's comparator
    (|dt| < 1e-3 -> crystal order, else time order; not a strict weak order), below and above 16 elements."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    import calo_reference as ref
    from trigger.device import calo
    rng = np.random.default_rng(7)
    N, L = 300, 40
    base = rng.choice([500.0, 502.5, 505.0, 507.5], (N, L)).astype(np.float32)
    jitter = (rng.integers(-3, 4, (N, L)) * np.float32(6.1e-5)).astype(np.float32)   # a few ulps at 500 ns
    t = (base + jitter).astype(np.float32)
    cry = rng.integers(0, 1348, (N, L)).astype(np.int32)
    sel = rng.random((N, L)) < rng.uniform(0.2, 1.0, N)[:, None]

    def lt_of(tt, cc):
        dtm = tt[:, None] - tt[None, :]
        return jnp.where(jnp.abs(dtm).astype(jnp.float64) < 1e-3, cc[:, None] < cc[None, :], dtm < 0)

    with jax.enable_x64(True):
        perm, n, fb = jax.jit(jax.vmap(lambda tt, cc, ss: calo._sort_lt(lt_of(tt, cc), ss)))(
            jnp.asarray(t), jnp.asarray(cry), jnp.asarray(sel))
    perm, n, fb = map(np.asarray, (perm, n, fb))
    big = 0
    for k in range(N):
        def less(a, b):
            dt = np.float32(t[k, a] - t[k, b])
            return bool(cry[k, a] < cry[k, b]) if float(abs(dt)) < 1e-3 else bool(dt < 0)
        want = ref.std_sort([int(i) for i in np.flatnonzero(sel[k])], less)
        assert not fb[k] and perm[k, :n[k]].tolist() == want, k
        big += len(want) > 16
    assert big > 100


def _bc(payload):
    import struct
    return struct.pack(">I", 0x40000000 | len(payload)) + payload


def test_calo_art_decoders_on_memberwise_blobs():
    """caloart decodes the memberwise CaloDigi (v10), CaloCluster (v1, with checksum), ProtonBunchTime and
    HLTPathStatus layouts, including empty collections, and rejects a wrong length."""
    import struct
    from trigger.device import caloart
    digis = [[(110, 282, 16, [13, 14, 15, 700, 12]), (111, 281, 2, [9, 8, 300])], []]
    blobs = []
    for ev in digis:
        n = len(ev)
        body = struct.pack(">HHi", 0x400A, 10, n)
        body += b"".join(struct.pack(">i", d[0]) for d in ev) + b"".join(struct.pack(">i", d[1]) for d in ev)
        if n:
            wf = b"".join(struct.pack(">i", len(d[3])) + b"".join(struct.pack(">i", x) for x in d[3]) for d in ev)
            body += _bc(struct.pack(">H", 10) + wf)
        body += b"".join(struct.pack(">i", d[2]) for d in ev)
        blobs.append(_bc(body))
    data = np.frombuffer(b"".join(blobs), np.uint8)
    off = np.r_[0, np.cumsum([len(b) for b in blobs])]
    dg = caloart.decode_digis(data, off)
    assert dg["n"].tolist() == [2, 0] and dg["sipm"].tolist() == [110, 111] and dg["t0"].tolist() == [282, 281]
    assert dg["peakpos"].tolist() == [16, 2] and dg["wf_len"].tolist() == [5, 3]
    assert dg["samples"][dg["wf_start"][1]:dg["wf_start"][1] + 3].tolist() == [9, 8, 300]
    with pytest.raises(ValueError):
        caloart.decode_digis(data[:-4], off - np.r_[0, 0, 4])

    cl = [(1, 660.5, 14.9765625, -154.35, -445.9, 1, False), (0, 1646.75, 80.328125, -422.15, 12.9, 4, True)]
    body = struct.pack(">HHIi", 0x400A, 0, 0xDC2D5AD4, len(cl))
    body += b"".join(struct.pack(">i", c[0]) for c in cl)
    for k in (1, None, 2, None):
        body += b"".join(struct.pack(">f", c[k] if k is not None else 0.0) for c in cl)
    body += b"".join(_bc(struct.pack(">H", 11) + struct.pack(">ddd", c[3], c[4], 0.0)) for c in cl)
    body += _bc(struct.pack(">HH", 0x400A, 10) + b"\x00" * 20)                      # Ptr block, skipped
    body += b"".join(struct.pack(">I", c[5]) for c in cl) + bytes(int(c[6]) for c in cl)
    blob = _bc(body)
    empty = _bc(struct.pack(">HHIi", 0x400A, 0, 0xDC2D5AD4, 0))
    data = np.frombuffer(blob + empty, np.uint8)
    c = caloart.decode_clusters(data, np.array([0, len(blob), len(blob) + len(empty)]))
    assert c["n"].tolist() == [2, 0] and c["disk"].tolist() == [1, 0] and c["size"].tolist() == [1, 4]
    assert c["energy"].tolist() == [np.float32(14.9765625), np.float32(80.328125)] and c["cog_x"].tolist() == [-154.35, -422.15]
    assert c["is_split"].tolist() == [False, True]

    pbt = b"".join(_bc(struct.pack(">HIff", 0, 0xD7B521F8, v, 0.5)) for v in (-217.73679, -221.5181))
    assert caloart.decode_pbt(np.frombuffer(pbt, np.uint8), np.array([0, 18, 36])).tolist() == \
        [np.float32(-217.73679), np.float32(-221.5181)]

    words = [0x29, 0x31, 0x2E]
    vec = _bc(struct.pack(">HHI", 0x400A, 10, len(words)) + b"".join(struct.pack(">H", w) for w in words))
    tr = _bc(struct.pack(">H", 12) + _bc(struct.pack(">H", 10) + vec) + b"\x00" * 24)
    got = caloart.decode_trigger(np.frombuffer(tr, np.uint8), np.array([0, len(tr)]))
    assert got.tolist() == [words] and caloart.accepted(got).tolist() == [[True, True, False]]


def _write_hand_templates(tmp_path):
    """Templates with exact (dyadic) contents for the hand-computed CaloLikelihood test. rDist: 8 bins over [0, 800);
    the TH2F: x (radius) 16 bins over [0, 800), filled in x bins 8 ([350, 400)) and 9 ([400, 450)) only."""
    uproot = pytest.importorskip("uproot")
    f32 = np.float32
    r_sig = np.full(8, 0.125, f32)
    r_sig[3], r_sig[4] = 0.25, 0.625                  # bins 4 ([300, 400)) and 5 ([400, 500))
    tables = {  # name: (y edges, {kind: {x bin: y contents}})
        "eRDist": (np.linspace(0, 200, 5), {"sig": {9: [1, 1, 2, 0], 8: [5, 0, 0, 1]}, "bkg": {9: [1, 1, 1, 1]}}),
        "e1RDist": (np.linspace(0, 1.5, 4), {"sig": {9: [0, 1, 3], 8: [0, 3, 0]}, "bkg": {9: [1, 1, 2]}}),
        "nCrRDist": (np.linspace(0, 20, 21), {"sig": {9: [1, 3] + [0] * 18}, "bkg": {9: [2, 2] + [0] * 18}}),
    }
    paths = []
    for kind, sub, suffix in (("sig", "cluster_electron", "2"), ("bkg", "cluster_all", "0")):
        p = tmp_path / f"hand_{kind}.root"
        with uproot.recreate(p) as f:
            for disk in (0, 1):
                d = f"ceAna/{sub}/clDisk{disk}_"
                r = r_sig if kind == "sig" else np.full(8, 0.125, f32)
                f[d + "rDist" + suffix] = _th1f(r, np.linspace(0, 800, 9))
                for nm in ("E", "e1eRatio", "nCr", "e2eRatio", "e2e1Ratio"):
                    f[d + nm + suffix] = _th1f(np.ones(4, f32), np.linspace(0, 1, 5))
                for nm in ("eRDist", "e1RDist", "e2RDist", "e2e1RDist", "e3RDist", "e4RDist", "nCrRDist"):
                    ye, fill = tables.get(nm, (np.linspace(0, 1, 3), {}))
                    v = np.zeros((16, len(ye) - 1), f32)
                    for xb, row in fill.get(kind, {}).items():
                        v[xb - 1] = row                       # ROOT x bin xb is column xb - 1 of the in-range values
                    f[d + nm + suffix] = _th2f(v, np.linspace(0, 800, 17), ye)
        paths.append(str(p))
    return paths


@pytest.mark.parametrize("x64", [False, True])
def test_calo_likelihood_hand_computed_offline_2123(tmp_path, x64):
    """CaloLikelihood at v13_52_00 (Offline#2123) on one single-crystal cluster (energy 100 MeV, radius in (410, 440)
    mm, disk 0), with templates of exact contents. By hand, with TAxis::FindFixBin bins (1-based) and the radial
    slice 1, [400, 450), projected from x bin 9 only (FindFixBin(400) = 9, FindFixBin(450) - 1 = 9):
      rDist   bin 1 + int(8 r / 800) = 5:              0.625 / 0.125           -> log 5
      energy  slice 1, bin 1 + int(4 * 100 / 200) = 3: (2/4) / (1/4)           -> log 2
      e1 = 1  slice 1, bin 1 + int(3 * 1 / 1.5) = 3:   (3/4) / (2/4)           -> log 1.5
      nCr = 1 slice 1, bin 1 + int(20 * 1 / 20) = 2:   (3/4) / (2/4)           -> log 1.5
    lhValue = log 22.5 (radial term once). Stock v13_41 gave log(32 / 7) = 1.52 on the same templates (0-based bins:
    rDist 0.25 / 0.125 twice, e1 (4/7) / (1/4) over x bins 8-9, nCr (1/4) / (2/4), an energy term of 0), below the
    first two cuts."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    from trigger.device import calo
    geo = _geo()
    s = calo.settings(HITS, CLUSTERS, CALIB, geo)
    lh = math.log(22.5)
    paths = _write_hand_templates(tmp_path)
    cfg = dict(LH, MinClusterEnergy=50.0)
    tpl = calo.load_templates(*paths, cfg["MinClusterRadialDist"], cfg["ClusterRadialDistStep"])
    xy = np.asarray(s["pos"])[:674, :2] - np.asarray(s["origin"])[0, :2]
    near = np.flatnonzero((np.hypot(xy[:, 0], xy[:, 1]) > 410) & (np.hypot(xy[:, 0], xy[:, 1]) < 440))
    assert near.size, "no disk-0 crystal 410-440 mm from the axis"
    c = int(near[0])
    hits = {"crystal": jnp.asarray([[c]], jnp.int32), "edep": jnp.asarray([[100.0]], jnp.float32)}
    cl = {"members": jnp.asarray([[[0]]], jnp.int32), "valid": jnp.asarray([[True]]), "disk": jnp.asarray([[0]]),
          "energy": jnp.asarray([[100.0]], jnp.float32), "size": jnp.asarray([[1]], jnp.int32)}
    got = []
    with jax.enable_x64(x64):
        for cut in (lh - 1e-9, lh + 1e-9, 1.0):
            with calo.strict(hits["crystal"]):
                got.append(bool(np.asarray(calo.likelihood_pass(cl, hits, s, tpl,
                                                                dict(cfg, MinLikelihoodCut=[cut, cut])))[0]))
    assert got == [True, False, True]
    import calo_reference as ref
    rtpl = ref.Templates(*paths, cfg["MinClusterRadialDist"], cfg["ClusterRadialDistStep"])
    h = [(c, 2, np.float32(100.0), np.float32(100.0))]
    clr = [dict(disk=0, time=np.float32(0), energy=np.float32(100.0), cog_x=0.0, cog_y=0.0, size=1, members=[0])]
    assert [ref.likelihood_pass(clr, h, geo, rtpl, dict(cfg, MinLikelihoodCut=[k, k])) for k in
            (lh - 1e-9, lh + 1e-9)] == [True, False]


@pytest.mark.parametrize("x64", [False, True])
def test_find_fix_bin_is_taxis_find_fix_bin(x64):
    """TAxis::FindFixBin on hand-picked points of a fixed axis [0, 800) with 16 bins and of a variable one: the host
    helper, the transcription, and the device lookup (`_prob`, content = bin number, 1e-17 outside bins 1..N)."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    import calo_reference as ref
    from trigger.device import calo
    fixed = (0.0, 800.0, 16, None)
    pts = [-1e-9, 0.0, 49.999, 50.0, 350.0, 399.999, 400.0, 799.999, 800.0, float("nan"), float("inf"), float("-inf")]
    want = [0, 1, 1, 2, 8, 8, 9, 16, 17, 17, 17, 0]
    assert [calo.find_fix_bin(x, fixed) for x in pts] == want
    assert [ref.find_fix_bin(x, (0.0, 800.0, 16, [])) for x in pts] == want
    edges = [0.0, 1.0, 5.0, 10.0]
    vpts = [-0.5, 0.0, 0.99, 1.0, 4.99, 5.0, 9.99, 10.0]
    vwant = [0, 1, 1, 2, 2, 3, 3, 4]
    assert [calo.find_fix_bin(x, (0.0, 10.0, 3, np.asarray(edges))) for x in vpts] == vwant
    assert [ref.find_fix_bin(x, (0.0, 10.0, 3, edges)) for x in vpts] == vwant
    with jax.enable_x64(x64):
        with calo.strict(jnp.zeros(1, jnp.int32)):
            x = jnp.asarray(pts, jnp.float64)
            n = len(pts)
            got = calo._prob(x, jnp.broadcast_to(jnp.arange(18, dtype=jnp.float64), (n, 18)), jnp.zeros(n),
                             jnp.full(n, 800.0), jnp.full(n, 16), jnp.zeros(n, bool), jnp.full((n, 17), jnp.inf))
            xv = jnp.asarray(vpts, jnp.float64)
            m = len(vpts)
            gotv = calo._prob(xv, jnp.broadcast_to(jnp.arange(18, dtype=jnp.float64), (m, 18)), jnp.zeros(m),
                              jnp.full(m, 10.0), jnp.full(m, 3), jnp.ones(m, bool),
                              jnp.broadcast_to(jnp.asarray(edges + [jnp.inf] * 14), (m, 18)))
            got, gotv = np.asarray(got), np.asarray(gotv)
    assert got.tolist() == [b if 1 <= b <= 16 else 1e-17 for b in want]
    assert gotv.tolist() == [b if 1 <= b <= 3 else 1e-17 for b in vwant]
