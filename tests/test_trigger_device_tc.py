"""Device TimeClusterFinder (trigger/device/timecluster.py) against the literal transcription of the stock module
(tests/time_cluster_reference.py), in both precisions of the chain: synthetic events with calo seeds and synthetic
MLPs; the pieces (weighted P^2 median, glibc expf, evalMVA, strtof); and, when TRIGGER_TC_DUMP (a pickled list of
events: hits, cc, tc) and TRIGGER_TC_MVA / TRIGGER_TC_CALO_MVA (the TimeCluster and TimeClusterCalo weight files) are
set, the stored stock TimeClusters of a replay."""
from pathlib import Path
import math
import os
import pickle
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

# the TrigTimeClusterFinder table of the trigger menu (TrigTimeClusterFinderUe: AveragePitch -0.63)
TCF = {"AveragePitch": 0.6, "CaloClusterMinE": 50, "CaloClusterWeight": 10, "DtMax": 25, "MaxdPhi": 1.5,
       "MinAddHitMVA": 0.2, "MinKeepHitMVA": 0.2, "MinNHits": 10, "PeakWidth": 1, "PrefilterCluster": True,
       "RecoverHits": True, "RefineClusters": True, "T0Calculator": {"CaloTimeErr": 0.5, "TrkToCaloTimeOffset": 0},
       "Tbin": 15, "TestFlag": False, "Tmax": 100000, "Tmin": 0, "UseCaloCluster": True,
       "UseCaloClusterPosition": True, "Ymin": 5}
PITCHES = (0.6, -0.63)
FK = ("time", "x", "y", "z", "uvar", "wdist")
IK = ("ncombo", "plane")
CK = ("disk", "time", "energy", "cog_x", "cog_y", "cog_z")
VARS = [(8.7e-04, 6.0e+01), (9.9e-05, 3.1e+00), (1.56e+05, 4.22e+05), (1.0, 4.0), (0.0, 35.0), (18.6, 95.0),
        (0.0, 522.9)]


def _xml(rng, scale=1.5):
    """A TMVA MLP weight file with the TimeCluster layout (7 inputs, sigmoid 7-6 hidden, N normalisation)."""
    def num(v):
        return f"{v:.16e}"
    var = "".join(f'<Variable VarIndex="{i}" Min="{num(lo)}" Max="{num(hi)}"/>' for i, (lo, hi) in enumerate(VARS))
    sizes = [8, 8, 7, 1]
    layers = []
    for li in range(3):
        nsyn = sizes[li + 1] - (1 if li < 2 else 0)
        neur = "".join(f'<Neuron NSynapses="{nsyn}">' + " ".join(num(v) for v in rng.normal(0, scale, nsyn))
                       + "</Neuron>" for _ in range(sizes[li]))
        layers.append(f'<Layer Index="{li}" NNeurons="{sizes[li]}">{neur}</Layer>')
    layers.append('<Layer Index="3" NNeurons="1"><Neuron NSynapses="0"/></Layer>')
    return ('<?xml version="1.0"?><MethodSetup Method="MLP::MLP"><GeneralInfo>'
            '<Info name="TMVA Release" value="4.2.1 [262657]"/></GeneralInfo><Options>'
            '<Option name="NeuronType" modified="No">sigmoid</Option>'
            '<Option name="VarTransform" modified="Yes">N</Option></Options>'
            f'<Variables NVar="7">{var}</Variables><Weights><Layout NLayers="4">{"".join(layers)}</Layout>'
            '</Weights></MethodSetup>')


def _nets(tmp_path, seed=5):
    import time_cluster_reference as R
    from trigger.device import mva
    rng = np.random.default_rng(seed)
    out = []
    for name in ("tc.xml", "tccalo.xml"):
        p = tmp_path / name
        p.write_text(_xml(rng))
        out.append((R.load_mva(p), mva.load(p)))
    return (out[0][0], out[1][0]), (out[0][1], out[1][1])


def _event(rng, kind):
    """Hits (collection order) and calo clusters of one synthetic event."""
    hits = []

    def hit(r, phi, z, t, nsh=None):
        hits.append({"time": t, "x": r * math.cos(phi), "y": r * math.sin(phi), "z": z,
                     "uvar": rng.uniform(18.7, 94.0) ** 2, "wdist": rng.uniform(-500, 500),
                     "ncombo": int(nsh or rng.integers(1, 4)), "plane": int(rng.integers(0, 36))})

    def track(t0, phi0, n, lam=None, spread=3.0):
        lam = lam if lam is not None else rng.choice([-1, 1]) * rng.uniform(170, 260)
        for z in np.sort(rng.uniform(-1500, 1500, n)):
            hit(rng.uniform(380, 640), phi0 + z / lam / 4 + rng.normal(0, 0.15), z,
                t0 + z / (0.6 * 299.792458) + rng.normal(0, spread))

    def noise(n, lo=500, hi=1700):
        for _ in range(n):
            hit(rng.uniform(380, 680), rng.uniform(-math.pi, math.pi), rng.uniform(-1500, 1500), rng.uniform(lo, hi))

    cc = []
    if kind == "calo":
        track(1000, 1.0, 22)
        noise(10)
        cc.append({"disk": 0, "time": 1006.0, "energy": 80.0, "cog_x": -420.123456789, "cog_y": 310.5})
        cc.append({"disk": 1, "time": 1500.0, "energy": 30.0, "cog_x": 400.0, "cog_y": 5.0})       # below MinE
    elif kind == "two":
        track(900, -2.0, 18)
        track(1300, 2.5, 20)
        noise(12)
    elif kind == "calo2":
        track(1100, 0.3, 25)
        track(1400, -1.2, 15)
        noise(8)
        cc.append({"disk": 1, "time": 1408.3, "energy": 70.0, "cog_x": -100.25, "cog_y": -520.75})
        cc.append({"disk": 0, "time": 1110.0, "energy": 95.0, "cog_x": 330.5, "cog_y": 60.125})
    elif kind == "edge":                       # calo seed outside the histogram (underflow), a far one (overflow)
        track(700, 0.8, 16)
        noise(6)
        cc.append({"disk": 0, "time": -50.0, "energy": 60.0, "cog_x": 0.0, "cog_y": 450.0})
        cc.append({"disk": 1, "time": 100090.0, "energy": 60.0, "cog_x": 300.0, "cog_y": -300.0})
    elif kind == "dense":                      # many hits: refinement and recovery do work
        track(1200, -0.4, 40, spread=6.0)
        noise(40, 1150, 1250)
    else:
        noise(30)
    h = {k: np.array([x[k] for x in hits], np.float32) for k in FK}
    h.update({k: np.array([x[k] for x in hits], np.int64) for k in IK})
    c = {k: np.array([x[k] for x in cc], np.float64 if k.startswith("cog") else np.float32) for k in CK if k != "cog_z"}
    c["disk"] = np.array([x["disk"] for x in cc], np.int32)
    c["cog_z"] = np.zeros(len(cc))
    return h, c


def _events():
    rng = np.random.default_rng(17)
    return [_event(rng, k) for k in ("calo", "two", "calo2", "edge", "dense", "noise", "calo", "two")]


def _arrays(evs, ft, H=None, C=4):
    E = len(evs)
    H = H or max(64, max(len(h["x"]) for h, _ in evs))
    it = np.int64 if ft == np.float64 else np.int32
    ph = {k: np.zeros((E, H), ft) for k in FK}
    ph.update({k: np.zeros((E, H), it) for k in IK})
    ph["valid"] = np.zeros((E, H), bool)
    cl = {k: np.zeros((E, C), np.float64 if k.startswith("cog") else np.float32) for k in CK}
    cl["disk"] = np.zeros((E, C), np.int32)
    cl["valid"] = np.zeros((E, C), bool)
    for e, (h, c) in enumerate(evs):
        n = len(h["x"])
        for k in FK + IK:
            ph[k][e, :n] = h[k]
        ph["valid"][e, :n] = True
        m = len(c["time"])
        for k in CK:
            cl[k][e, :m] = c[k]
        cl["valid"][e, :m] = True
    return ph, cl


def _cl_pack(cl):
    """The calo clusters for a jit argument: each double cog as three floats (hi, mid, lo: exact), since a float64
    argument is rounded to float32 when x64 is off (in the chain the cog is made on the device in double)."""
    out = dict(cl)
    for k in ("cog_x", "cog_y", "cog_z"):
        a = np.asarray(cl[k], np.float64)
        hi = a.astype(np.float32)
        r = a - hi
        mid = r.astype(np.float32)
        out[k] = np.stack([hi, mid, (r - mid).astype(np.float32)], -1)
    return out


def _cl_unpack(cl):
    import jax
    import jax.numpy as jnp
    out = dict(cl)
    with jax.enable_x64(True):
        for k in ("cog_x", "cog_y", "cog_z"):
            b = jnp.asarray(cl[k]).astype(jnp.float64)
            out[k] = (b[..., 0] + b[..., 1]) + b[..., 2]
    return out


def _unpack(r, e, order_none):
    out = []
    for c in np.flatnonzero(r["valid"][e]):
        key = r["order"][e, c]
        mem = np.flatnonzero(key < order_none)
        out.append({"hits": [int(i) for i in mem[np.argsort(key[mem], kind="stable")]], "t0": float(r["t0"][e, c]),
                    "t0err": float(r["t0err"][e, c]), "pos": np.asarray(r["pos"][e, c], np.float32),
                    "nsh": int(r["nsh"][e, c]), "calo": int(r["calo"][e, c])})
    return out


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert list(x["hits"]) == [int(i) for i in y["hits"]]
        assert x["nsh"] == y["nsh"] and x["calo"] == y["calo"]
        assert np.float64(x["t0"]).tobytes() == np.float64(y["t0"]).tobytes(), (x["t0"], y["t0"])
        assert np.float64(x["t0err"]).tobytes() == np.float64(y["t0err"]).tobytes(), (x["t0err"], y["t0err"])
        assert np.asarray(x["pos"], np.float32).tobytes() == np.asarray(y["pos"], np.float32).tobytes()


def _close(a, b, t0err_rtol=1e-5, t0err_atol=0.0, t0_rtol=2e-7):
    """_same for an approximation level: the same clusters and hits, t0 / t0err / position to float rounding."""
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert list(x["hits"]) == [int(i) for i in y["hits"]]
        assert x["nsh"] == y["nsh"] and x["calo"] == y["calo"]
        np.testing.assert_allclose(x["t0"], y["t0"], rtol=t0_rtol)
        np.testing.assert_allclose(x["t0err"], y["t0err"], rtol=t0err_rtol, atol=t0err_atol)
        np.testing.assert_allclose(x["pos"], y["pos"], rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_time_clusters_match_the_transcription(precision, tmp_path):
    """8 synthetic events, both pitches: the device clusters (collection order, hits in _strawHitIdxs order, t0 and
    t0err as doubles, pos, nsh, calo index) equal the transcription's, in the full, pairs and compact paths; the
    sample has calo seeds (one below CaloClusterMinE, seeds in the under- and overflow bins), several peaks,
    prefilter removals, MVA refinement and recovery."""
    jax = pytest.importorskip("jax")
    import time_cluster_reference as R
    from trigger.device import timecluster as TC
    rnets, dnets = _nets(tmp_path)
    m = {**TCF, "MinKeepHitMVA": 0.45, "MinAddHitMVA": 0.55}
    ft = np.float64 if precision == "float64" else np.float32
    evs = _events()
    ph, cl = _arrays(evs, ft)
    ss = [{**TC.settings(m, pitch=p), "order": True} for p in PITCHES]
    jax.config.update("jax_enable_x64", precision == "float64")
    E = len(evs)
    cl = _cl_pack(cl)
    full = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi(p, ss, dnets[0], _cl_unpack(c), dnets[1]))(
        ph, cl))
    pairs = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi_pairs(p, ss, dnets[0], 2 * E, _cl_unpack(c),
                                                                             dnets[1]))(ph, cl))
    comp = []
    for s in ss:
        cand = jax.jit(lambda p, c: TC.candidates(p, s, _cl_unpack(c)))(ph, cl)
        comp.append(jax.device_get(jax.jit(lambda c_: TC.refine_pairs(*c_, s, dnets[0], E * 4, dnets[1]))(cand)))
    diag, ncl, ncalo = {}, 0, 0
    for j, p in enumerate(PITCHES):
        rs = R.settings(m, pitch=p)
        assert full[j]["t0"].dtype == np.float64 and full[j]["pos"].dtype == np.float32
        for e, (h, c) in enumerate(evs):
            ref = R.time_clusters(h, c, rs, rnets, diag=diag)
            ncl += len(ref)
            ncalo += sum(r["calo"] >= 0 for r in ref)
            for res in (full[j], pairs[j], comp[j]):
                assert res["overflow"][e] == 0
                _same(_unpack(res, e, TC.ORDER_NONE), ref)
    assert ncl >= 12 and ncalo >= 4, (ncl, ncalo)
    for key in ("prefiltered", "refined", "recovered", "p2_linear"):
        assert diag.get(key, 0) > 0, (key, diag)


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.slow
def test_pair_lanes_give_the_same_clusters(precision, tmp_path, monkeypatch):
    """The gathered clusters one per mapped step (the CPU default), three per step and all at once (vmapped: the GPU
    default) give bit-identical clusters in the pairs and compact paths; the backend default is 1 on a CPU and all of
    them elsewhere."""
    jax = pytest.importorskip("jax")
    from trigger.device import timecluster as TC
    _, dnets = _nets(tmp_path)
    m = {**TCF, "MinKeepHitMVA": 0.45, "MinAddHitMVA": 0.55}
    ft = np.float64 if precision == "float64" else np.float32
    evs = _events()
    ph, cl = _arrays(evs, ft)
    ss = [{**TC.settings(m, pitch=p), "order": True} for p in PITCHES]
    jax.config.update("jax_enable_x64", precision == "float64")
    E = len(evs)
    cl = _cl_pack(cl)
    K = 16 * E
    ncand = sum(int(np.asarray(jax.jit(lambda p, c, s=s: TC.candidates(p, s, _cl_unpack(c)))(ph, cl)[2]).sum())
                for s in ss)
    assert 0 < ncand <= K, ncand                     # the pairs branch (not the full fallback) runs
    res = {}
    for lanes in (1, 3, 10 ** 6):
        monkeypatch.setattr(TC, "LANES", lanes)
        pairs = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi_pairs(p, ss, dnets[0], K,
                                                                                 _cl_unpack(c), dnets[1]))(ph, cl))
        cand = jax.jit(lambda p, c: TC.candidates(p, ss[0], _cl_unpack(c)))(ph, cl)
        comp = jax.device_get(jax.jit(lambda c_: TC.refine_pairs(*c_, ss[0], dnets[0], E * 4, dnets[1]))(cand))
        res[lanes] = pairs + [comp]
    for lanes in (3, 10 ** 6):
        for a, b in zip(res[1], res[lanes]):
            assert a.keys() == b.keys()
            for k in a:
                x, y = np.asarray(a[k]), np.asarray(b[k])
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), (lanes, k)
    assert sum(int(np.asarray(r["valid"]).sum()) for r in res[1]) >= 12
    monkeypatch.setattr(TC, "LANES", None)
    assert TC._lanes(7) == (1 if jax.default_backend() == "cpu" else 7)
    monkeypatch.setattr(TC, "LANES", 0)
    assert TC._lanes(7) == 1


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.slow
def test_loop_unroll_and_refine_chunks_give_the_same_clusters(precision, tmp_path, monkeypatch):
    """The P^2 median and clusterMean loops at 1, 3 and 4 samples per iteration, and the refinement's MVA on the
    members 3 rows at a time (several chunks) or on every hit (REFINE_CAP above the hit axis), give bit-identical
    clusters, in the full, pairs and compact paths; so do the pair capacity tiers (a capacity of 2 pairs: the next
    tier or the full path); the sample refines and recovers."""
    jax = pytest.importorskip("jax")
    from trigger.device import timecluster as TC
    _, dnets = _nets(tmp_path)
    m = {**TCF, "MinKeepHitMVA": 0.45, "MinAddHitMVA": 0.55}
    ft = np.float64 if precision == "float64" else np.float32
    evs = _events()
    ph, cl = _arrays(evs, ft)
    ss = [{**TC.settings(m, pitch=p), "order": True} for p in PITCHES]
    jax.config.update("jax_enable_x64", precision == "float64")
    E = len(evs)
    cl = _cl_pack(cl)
    res = {}
    for unroll, cap in ((1, 10 ** 6), (3, 10 ** 6), (4, 3), (1, 3)):
        monkeypatch.setattr(TC, "UNROLL", unroll)
        monkeypatch.setattr(TC, "REFINE_CAP", cap)
        full = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi(p, ss, dnets[0], _cl_unpack(c),
                                                                          dnets[1]))(ph, cl))
        pairs = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi_pairs(p, ss, dnets[0], 16 * E,
                                                                                 _cl_unpack(c), dnets[1]))(ph, cl))
        cand = jax.jit(lambda p, c: TC.candidates(p, ss[0], _cl_unpack(c)))(ph, cl)
        comp = jax.device_get(jax.jit(lambda c_: TC.refine_pairs(*c_, ss[0], dnets[0], E * 4, dnets[1]))(cand))
        res[unroll, cap] = full + pairs + [comp]
    ref = res[1, 10 ** 6]
    for key, r in res.items():
        for a, b in zip(ref, r):
            for k in a:
                x, y = np.asarray(a[k]), np.asarray(b[k])
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), (key, k)
    assert int(np.asarray(ref[0]["members"]).sum(-1).max()) > 3      # clusters with more members than a chunk
    # pair capacity tiers: the smallest capacity that holds the candidates runs, else the full path; the cases take
    # a middle tier, a capacity equal to the count, the full path, and a capacity clipped to all pairs
    monkeypatch.setattr(TC, "UNROLL", 1)
    monkeypatch.setattr(TC, "REFINE_CAP", 10 ** 6)
    oks = [np.asarray(jax.jit(lambda p, c: TC.candidates(p, s, _cl_unpack(c)))(ph, cl)[2]) for s in ss]
    nc, pec = sum(int(o.sum()) for o in oks), sum(o.size for o in oks)
    assert 2 <= nc < pec
    cases = (((1, 2, 4), -(-nc // 2), 1), ((1,), nc, 0), ((1,), nc - 1, 1), ((1, 10 ** 4), 1, 1))
    for tiers, K, branch in cases:
        ks = sorted({min(K * t, pec) for t in tiers})
        assert sum(k < nc for k in ks) == branch          # branch len(ks) is the full path
        monkeypatch.setattr(TC, "PAIR_TIERS", tiers)
        got = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi_pairs(p, ss, dnets[0], K, _cl_unpack(c),
                                                                               dnets[1]))(ph, cl))
        for a, b in zip(ref[len(PITCHES):2 * len(PITCHES)], got):    # the clusters (the full path fills the
            assert np.array_equal(a["overflow"], b["overflow"])     # empty slots otherwise)
            for e in range(E):
                _same(_unpack(b, e, TC.ORDER_NONE), _unpack(a, e, TC.ORDER_NONE))
    monkeypatch.setattr(TC, "UNROLL", None)
    assert TC._unroll() == (1 if jax.default_backend() == "cpu" else 4)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_weighted_p_square_median_matches_the_transcription(precision):
    """boost's weighted P^2 median on the device equals the transcription's for 1..60 float samples with integer
    weights, with and without a final double sample of weight 10 (the calo cog)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import time_cluster_reference as R
    from trigger.device import timecluster as TC
    from trigger.device.exact import strict
    jax.config.update("jax_enable_x64", precision == "float64")
    rng = np.random.default_rng(4)
    v = rng.normal(0, 300, 64).astype(np.float32)
    w = rng.integers(1, 4, 64).astype(np.float32)

    def med(v, w, on, extra, eon):
        with strict(on.astype(jnp.int32)):
            st = TC._seq_scan(lambda st, x, ww, o: TC._wp2_step(st, x[None], ww[None], o[None]), TC._wp2_init(1),
                              (v.astype(jnp.float64), w, on))
            mi, n = TC._members(on)
            st2 = TC._wp2_run(v.astype(jnp.float64)[:, None], w, mi, n)          # the cluster's form
            out = []
            for s_ in (st, st2):
                s_ = TC._wp2_step(s_, extra[None], jnp.full(1, np.float32(10)), eon[None])
                out.append(s_[2][0, 2])
            return out

    fn = jax.jit(med)
    for n in (1, 2, 3, 4, 5, 6, 7, 12, 40, 60):
        on = np.arange(64) < n
        for extra in (None, -123.456789012345):
            a = R.WeightedP2()
            for x, ww in zip(v[:n], w[:n]):
                a.add(x, ww)
            if extra is not None:
                a.add(extra, np.float32(10))
            got = jax.device_get(fn(v, w, on, np.float64(extra or 0.0), np.bool_(extra is not None)))
            assert np.float32(got[0]) == a.result() and np.float32(got[1]) == a.result(), (n, extra, got)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_exact_weighted_median_is_the_lower_weighted_median(precision):
    """Approximation tc_median: _wmed gives, per column, the smallest float sample whose cumulative weight reaches
    half the total (0 with no weight), for 0..60 members, contiguous or not, with integer weights, with and without
    an extra sample of weight 10 in some columns (the calo cog)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import timecluster as TC
    jax.config.update("jax_enable_x64", precision == "float64")
    rng = np.random.default_rng(7)
    v = rng.normal(0, 300, (64, 4))
    w = rng.integers(1, 4, 64).astype(np.float32)
    extra = np.array([0.0, -123.456789012345, 77.7, 0.0])
    fn = jax.jit(lambda v, m, on: TC._wmed(jnp.asarray(v, jnp.float64), w, m, jnp.asarray(extra, jnp.float64),
                                           np.float32(10), on))

    def ref(x, ww):
        if x.size == 0:
            return np.float32(0.0)                       # no weight: 0, as the P^2 state
        o = np.argsort(x, kind="stable")
        cw = np.cumsum(ww[o].astype(np.float64))
        return x[o][np.searchsorted(cw, 0.5 * cw[-1])]

    masks = [np.arange(64) < n for n in (0, 1, 2, 3, 4, 5, 6, 7, 12, 40, 60)]
    masks += [rng.random(64) < f for f in (0.1, 0.3, 0.7)]          # members not in index order
    for m in masks:
        for on in (np.zeros(4, bool), np.array([False, True, True, False])):
            got = np.asarray(jax.device_get(fn(v, m, on)))
            assert got.dtype == np.float32
            for j in range(4):
                x = v[m, j].astype(np.float32)
                ww = w[m]
                if on[j]:
                    x, ww = np.append(x, np.float32(extra[j])), np.append(ww, np.float32(10))
                assert got[j] == ref(x, ww), (int(m.sum()), j, on[j])


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.pr_params("float64")
def test_tc_loops_levels(precision, tmp_path, monkeypatch):
    """LOOPS = "bulk" / "once" (approximation tc_loops): the full, pairs and compact paths give the same valid clusters
    as each other at each level (the same hits in the same order, nsh and calo; t0, t0err and position to float
    rounding: the bulk sums are not the stock operation order, so the compiled fusion of a path may move their last
    bits); most stock clusters stay valid and keep t0 within 5 ns and their member count within two hits on the
    synthetic sample; members are valid hits and every valid cluster has members, also when refinement removes every
    member (then bulk / once keep no cluster); another value is refused."""
    jax = pytest.importorskip("jax")
    from trigger.device import timecluster as TC
    assert TC.LOOPS == "stock"
    _, dnets = _nets(tmp_path)
    m = {**TCF, "MinKeepHitMVA": 0.45, "MinAddHitMVA": 0.55}
    ft = np.float64 if precision == "float64" else np.float32
    evs = _events()
    ph, cl = _arrays(evs, ft)
    ss = [{**TC.settings(m, pitch=p), "order": True} for p in PITCHES]
    jax.config.update("jax_enable_x64", precision == "float64")
    E = len(evs)
    cl = _cl_pack(cl)
    res = {}
    for lv in ("stock", "bulk", "once"):
        monkeypatch.setattr(TC, "LOOPS", lv)
        full = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi(p, ss, dnets[0], _cl_unpack(c),
                                                                          dnets[1]))(ph, cl))
        pairs = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi_pairs(p, ss, dnets[0], 2 * E,
                                                                                 _cl_unpack(c), dnets[1]))(ph, cl))
        cand = jax.jit(lambda p, c: TC.candidates(p, ss[0], _cl_unpack(c)))(ph, cl)
        comp = jax.device_get(jax.jit(lambda c_: TC.refine_pairs(*c_, ss[0], dnets[0], E * 4, dnets[1]))(cand))
        same = _same if lv == "stock" else _close
        for e in range(E):
            for j in range(len(ss)):
                same(_unpack(pairs[j], e, TC.ORDER_NONE), _unpack(full[j], e, TC.ORDER_NONE))
            same(_unpack(comp, e, TC.ORDER_NONE), _unpack(full[0], e, TC.ORDER_NONE))
        res[lv] = full
    for lv in ("bulk", "once"):
        nboth = nkept = 0
        dt0, dn = [], []
        for a, b in zip(res["stock"], res[lv]):
            va, vb = np.asarray(a["valid"]), np.asarray(b["valid"])
            both = va & vb
            nboth, nkept = nboth + int(both.sum()), nkept + int(va.sum())
            dt0.append(np.abs(np.asarray(a["t0"])[both] - np.asarray(b["t0"])[both]))
            ma, mb = np.asarray(a["order"]) < TC.ORDER_NONE, np.asarray(b["order"]) < TC.ORDER_NONE
            dn.append(np.abs(ma.sum(-1) - mb.sum(-1))[both])
            assert not np.any(mb & ~np.asarray(ph["valid"])[:, None, :]), lv      # members are valid hits
            assert np.all(mb.any(-1)[vb]), lv                                       # a valid cluster has members
        dt0, dn = np.concatenate(dt0), np.concatenate(dn)
        assert nkept >= 12 and nboth >= 0.5 * nkept, (lv, nboth, nkept)
        assert np.mean(dt0 < 5.0) >= 0.5 and np.mean(dn <= 2) >= 0.5, (lv, np.sort(dt0), np.sort(dn))
    # refinement that removes every member (MinKeepHitMVA above any MVA value): bulk / once empty the cluster at once
    # and drop it (count 0, no recovery); stock removes the hits one by one, its last removal keeps one hit's count,
    # and recovery may then add hits back. No level keeps an empty valid cluster
    ss_all = [{**TC.settings({**m, "MinKeepHitMVA": 1.1}, pitch=p), "order": True} for p in PITCHES]
    nvalid = {}
    for lv in ("stock", "bulk", "once"):
        monkeypatch.setattr(TC, "LOOPS", lv)
        full = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi(p, ss_all, dnets[0], _cl_unpack(c),
                                                                          dnets[1]))(ph, cl))
        nvalid[lv] = 0
        for r in full:
            v = np.asarray(r["valid"])
            mem = np.asarray(r["order"]) < TC.ORDER_NONE
            assert np.all(mem.any(-1)[v]), lv
            nvalid[lv] += int(v.sum())
    assert nvalid["bulk"] == nvalid["once"] == 0, nvalid
    monkeypatch.setattr(TC, "LOOPS", "twice")
    with pytest.raises(ValueError):
        TC._loops()


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.pr_params("float64")
def test_tc_loops_once_lanes(precision, tmp_path, monkeypatch):
    """With LOOPS "once" (approximation tc_loops) the backend default runs every gathered cluster in one vmapped step,
    on a CPU too (stock and bulk keep one cluster per step there). In the pairs and compact paths one cluster per step
    and all at once give the same clusters: validity, the same hits in the same order, nsh and calo bit for bit, t0,
    t0err and position to float rounding; also with tc_median=exact and tc_sums=tree (no per-cluster loop left), whose
    float32 tree sums allow t0 to 1e-6 and t0err (a difference of sums) to 0.05 ns."""
    jax = pytest.importorskip("jax")
    from trigger.device import timecluster as TC
    _, dnets = _nets(tmp_path)
    m = {**TCF, "MinKeepHitMVA": 0.45, "MinAddHitMVA": 0.55}
    ft = np.float64 if precision == "float64" else np.float32
    evs = _events()
    ph, cl = _arrays(evs, ft)
    ss = [{**TC.settings(m, pitch=p), "order": True} for p in PITCHES]
    jax.config.update("jax_enable_x64", precision == "float64")
    E = len(evs)
    cl = _cl_pack(cl)
    K = 16 * E
    monkeypatch.setattr(TC, "LOOPS", "once")
    ncand = sum(int(np.asarray(jax.jit(lambda p, c, s=s: TC.candidates(p, s, _cl_unpack(c)))(ph, cl)[2]).sum())
                for s in ss)
    assert 0 < ncand <= K, ncand                     # the pairs branch (not the full fallback) runs
    for med, sums in (("p2", "stock"), ("exact", "tree")):
        monkeypatch.setattr(TC, "MEDIAN", med)
        monkeypatch.setattr(TC, "SUMS", sums)
        res = {}
        for lanes in (1, None):
            monkeypatch.setattr(TC, "LANES", lanes)
            pairs = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi_pairs(p, ss, dnets[0], K,
                                                                                     _cl_unpack(c), dnets[1]))(ph, cl))
            cand = jax.jit(lambda p, c: TC.candidates(p, ss[0], _cl_unpack(c)))(ph, cl)
            comp = jax.device_get(jax.jit(lambda c_: TC.refine_pairs(*c_, ss[0], dnets[0], E * 4, dnets[1]))(cand))
            res[lanes] = pairs + [comp]
        nvalid = 0
        for a, b in zip(res[1], res[None]):
            assert a.keys() == b.keys()
            for k in ("valid", "nsh", "calo", "members", "order", "overflow"):
                x, y = np.asarray(a[k]), np.asarray(b[k])
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), (med, sums, k)
            for k in ("t0", "t0err", "pos"):
                assert np.asarray(a[k]).dtype == np.asarray(b[k]).dtype, (med, sums, k)
            for e in range(E):
                # stock sums are float64: float rounding only. tc_sums=tree reduces float32 sums in another order
                # with vmapped lanes: t0 (~1e3 ns) moved by 4 float32 ulps in CI (2.4e-4 ns), and t0err, the
                # difference wm2 / sw - mean^2, by 0.0155 ns on this sample (a cancellation, not a bound; as pairs
                # vs full in test_tc_sums_levels); the W8 decisions stayed equal
                tol = dict(t0err_rtol=1e-5) if sums == "stock" else dict(t0err_rtol=2e-3, t0err_atol=0.05,
                                                                          t0_rtol=1e-6)
                _close(_unpack(a, e, TC.ORDER_NONE), _unpack(b, e, TC.ORDER_NONE), **tol)
            nvalid += int(np.asarray(a["valid"]).sum())
        assert nvalid >= 12, (med, sums, nvalid)
    monkeypatch.setattr(TC, "LANES", None)
    cpu = jax.default_backend() == "cpu"
    for lv, want in (("stock", 1 if cpu else 7), ("bulk", 1 if cpu else 7), ("once", 7)):
        monkeypatch.setattr(TC, "LOOPS", lv)
        assert TC._lanes(7) == want, lv
    monkeypatch.setattr(TC, "LANES", 2)
    assert TC._lanes(7) == 2                         # LANES set wins over the level


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.pr_params("float64")
def test_tc_median_exact_level(precision, tmp_path, monkeypatch):
    """MEDIAN = "exact" (approximation tc_median): the exact median is traced only at that level (the default, p2,
    never calls it); the full, pairs and compact paths give the same valid clusters as each other; most of the
    default's clusters stay valid and most keep t0 within 5 ns on the synthetic sample (the prefilter may keep other
    hits in a few); another value is refused."""
    jax = pytest.importorskip("jax")
    from trigger.device import timecluster as TC
    assert TC.MEDIAN == "p2"
    _, dnets = _nets(tmp_path)
    m = {**TCF, "MinKeepHitMVA": 0.45, "MinAddHitMVA": 0.55}
    ft = np.float64 if precision == "float64" else np.float32
    evs = _events()
    ph, cl = _arrays(evs, ft)
    ss = [{**TC.settings(m, pitch=p), "order": True} for p in PITCHES]
    jax.config.update("jax_enable_x64", precision == "float64")
    E = len(evs)
    cl = _cl_pack(cl)
    res, wmed, traced = {}, TC._wmed, []

    def spy(*a, **kw):
        traced.append(1)
        return wmed(*a, **kw)
    monkeypatch.setattr(TC, "_wmed", spy)
    for med in ("p2", "exact"):
        monkeypatch.setattr(TC, "MEDIAN", med)
        traced.clear()
        full = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi(p, ss, dnets[0], _cl_unpack(c),
                                                                          dnets[1]))(ph, cl))
        pairs = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi_pairs(p, ss, dnets[0], 2 * E,
                                                                                 _cl_unpack(c), dnets[1]))(ph, cl))
        cand = jax.jit(lambda p, c: TC.candidates(p, ss[0], _cl_unpack(c)))(ph, cl)
        comp = jax.device_get(jax.jit(lambda c_: TC.refine_pairs(*c_, ss[0], dnets[0], E * 4, dnets[1]))(cand))
        assert bool(traced) == (med == "exact"), (med, len(traced))
        for e in range(E):                       # valid slots only: the full path fills the empty slots otherwise
            for j in range(len(ss)):
                _same(_unpack(pairs[j], e, TC.ORDER_NONE), _unpack(full[j], e, TC.ORDER_NONE))
            _same(_unpack(comp, e, TC.ORDER_NONE), _unpack(full[0], e, TC.ORDER_NONE))
        res[med] = full
    nboth = nkept = nexact = 0
    dt0 = []
    for a, b in zip(res["p2"], res["exact"]):
        va, vb = np.asarray(a["valid"]), np.asarray(b["valid"])
        both = va & vb
        nboth, nkept, nexact = nboth + int(both.sum()), nkept + int(va.sum()), nexact + int(vb.sum())
        dt0.append(np.abs(np.asarray(a["t0"])[both] - np.asarray(b["t0"])[both]))
    dt0 = np.concatenate(dt0)
    # the median seeds the prefilter only (clusterMean sets t0): most clusters keep their t0
    assert nkept >= 12 and nexact >= 12 and nboth >= 0.5 * nkept, (nboth, nkept, nexact)
    assert np.mean(dt0 < 5.0) >= 0.5, np.sort(dt0)
    monkeypatch.setattr(TC, "MEDIAN", "mean")
    with pytest.raises(ValueError):
        TC._median()


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_expf_and_mva_match_the_transcription(precision, tmp_path):
    """glibc's expf (generic build) and MVATools::evalMVA on the device equal the transcription's, bit for bit."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import time_cluster_reference as R
    from trigger.device import mva
    from trigger.device.exact import strict
    jax.config.update("jax_enable_x64", precision == "float64")
    rng = np.random.default_rng(9)
    x = np.concatenate([rng.uniform(-110, 95, 20000), rng.normal(0, 3, 20000), [-np.inf, 0.0, -0.0, 88.8, -104.0]])
    x = x.astype(np.float32)

    def ex(x):
        # the guards' zero from an input (a constant one lets XLA fold them; small ints: |INT_MIN| is not >= 0)
        with strict(jnp.isnan(x).astype(jnp.int32)):
            return mva.expf(x)
    got = np.asarray(jax.device_get(jax.jit(ex)(x)))
    ref = R.expf(x)
    # XLA's CPU code flushes float32 subnormals to zero (glibc returns them for x in about [-104, -87.3]); the MVA's
    # sigmoid 1 / (1 + expf(-a)) is 1.0 either way
    sub = (ref != 0) & (np.abs(ref) < np.finfo(np.float32).tiny)
    assert np.array_equal(got[~sub].view(np.uint32), ref[~sub].view(np.uint32))
    assert sub.any() and np.all((got[sub] == 0) | (got[sub] == ref[sub]))
    rnets, dnets = _nets(tmp_path, seed=3)
    X = np.stack([rng.uniform(lo, hi, 4000) for lo, hi in VARS], 1).astype(np.float32)

    def ev(X):
        with strict(jnp.isnan(X).astype(jnp.int32)):
            return mva.evaluate_stock(dnets[0], X)
    got = np.asarray(jax.device_get(jax.jit(ev)(X)))
    ref = R.eval_mva(rnets[0], X)
    assert np.array_equal(got, ref)
    assert np.ptp(ref) > 0.05                       # the inputs span the net's response
    for a, b in zip(rnets[0]["layers"], dnets[0]["layers"]):
        assert np.array_equal(a, b)
    assert np.array_equal(rnets[0]["scale"], dnets[0]["scale"])


def test_strtof_rounds_once():
    """strtof is the correctly rounded decimal-to-float conversion (the double-then-float path rounds twice on this
    input)."""
    pytest.importorskip("jax")
    from trigger.device import mva
    s = "1.00000005960464477550"           # just above the midpoint between 1 and the next float
    assert mva.strtof(s) == np.nextafter(np.float32(1), np.float32(2))
    assert np.float32(float("1.0000000596046447")) == np.float32(1.0)    # the midpoint itself: ties to even
    assert mva.strtof("4.2340006549771914e-01") == np.float32(0.42340006549771914)


def test_settings_and_calo_inputs_are_checked():
    pytest.importorskip("jax")
    from trigger.device import timecluster as TC
    with pytest.raises(ValueError, match="TestFlag"):
        TC.settings({**TCF, "TestFlag": True})
    with pytest.raises(ValueError, match="UseTOTDrift"):
        TC.settings({**TCF, "T0Calculator": {"UseTOTDrift": False}})
    s = TC.settings(TCF)
    ph, cl = _arrays(_events()[:1], np.float32)
    with pytest.raises(ValueError, match="ClusterCaloMVA"):
        TC.time_clusters(ph, s, {"act": "sigmoid"}, cl)


DUMP = os.environ.get("TRIGGER_TC_DUMP")
MVA = os.environ.get("TRIGGER_TC_MVA")
CMVA = os.environ.get("TRIGGER_TC_CALO_MVA")


@pytest.mark.skipif(not (DUMP and MVA and CMVA), reason="TRIGGER_TC_DUMP / TRIGGER_TC_MVA / TRIGGER_TC_CALO_MVA")
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_dump_matches_stock(precision):
    """The first 96 events of a replay dump: the transcription and the device give the stored stock TimeClusters of
    TrigTimeClusterFinder and TrigTimeClusterFinderUe."""
    jax = pytest.importorskip("jax")
    import time_cluster_reference as R
    from trigger.device import mva, timecluster as TC
    evs = pickle.load(open(DUMP, "rb"))[:96]
    rnets = (R.load_mva(MVA), R.load_mva(CMVA))
    dnets = (mva.load(MVA), mva.load(CMVA))
    ft = np.float64 if precision == "float64" else np.float32
    jax.config.update("jax_enable_x64", precision == "float64")
    ss = [{**TC.settings(TCF, pitch=p), "order": True} for p in PITCHES]
    fn = jax.jit(lambda p, c: TC.time_clusters_multi_pairs(p, ss, dnets[0], 64, _cl_unpack(c), dnets[1]))
    for lo in range(0, len(evs), 32):
        part = [(e["hits"], e["cc"]) for e in evs[lo:lo + 32]]
        H = max(64, 1 << (max(len(h["x"]) for h, _ in part) - 1).bit_length())
        ph, cl = _arrays(part, ft, H=H, C=8)
        res = jax.device_get(fn(ph, _cl_pack(cl)))
        for j, (inst, p) in enumerate(zip(("De", "Ue"), PITCHES)):
            rs = R.settings(TCF, pitch=p)
            for e, ev in enumerate(evs[lo:lo + 32]):
                ref = R.time_clusters(ev["hits"], ev["cc"], rs, rnets)
                _same(ref, ev["tc"][inst])
                _same(_unpack(res[j], e, TC.ORDER_NONE), ref)


def test_bench_sets_the_median_only_before_the_first_step(monkeypatch):
    """trigger.device.bench: step(tc_median=) sets timecluster.MEDIAN before the chain is traced; an unknown level,
    or another level once a step ran, is refused (the jitted stages keep the median they were traced with)."""
    pytest.importorskip("jax")
    from trigger.device import bench, timecluster as TC
    monkeypatch.setattr(TC, "MEDIAN", "p2")
    monkeypatch.setattr(bench, "_STEPPED", [False])
    monkeypatch.setattr(bench, "_WARM", set())
    with pytest.raises(ValueError):
        bench._set_median("mean")
    bench._set_median("exact")
    assert TC.MEDIAN == "exact"
    bench._STEPPED[0] = True
    bench._set_median("exact")                       # the same level: nothing to do
    with pytest.raises(ValueError):
        bench._set_median("p2")
    assert TC.MEDIAN == "exact"


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.pr_params("float64")
def test_tc_sums_levels(precision, tmp_path, monkeypatch):
    """SUMS = "tree" (approximation tc_sums): clusterMean's sums as one reduction each. On the synthetic sample most
    stock clusters stay valid with the same members, their t0 within 1e-3 ns and position within 1e-3 mm (the
    sums' rounding only); the full and pairs paths agree at the tree level; another value is refused."""
    jax = pytest.importorskip("jax")
    from trigger.device import timecluster as TC
    assert TC.SUMS == "stock"
    _, dnets = _nets(tmp_path)
    m = {**TCF, "MinKeepHitMVA": 0.45, "MinAddHitMVA": 0.55}
    ft = np.float64 if precision == "float64" else np.float32
    evs = _events()
    ph, cl = _arrays(evs, ft)
    ss = [{**TC.settings(m, pitch=p), "order": True} for p in PITCHES]
    jax.config.update("jax_enable_x64", precision == "float64")
    E = len(evs)
    cl = _cl_pack(cl)
    res = {}
    for lv in ("stock", "tree"):
        monkeypatch.setattr(TC, "SUMS", lv)
        full = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi(p, ss, dnets[0], _cl_unpack(c),
                                                                          dnets[1]))(ph, cl))
        pairs = jax.device_get(jax.jit(lambda p, c: TC.time_clusters_multi_pairs(p, ss, dnets[0], 2 * E,
                                                                                 _cl_unpack(c), dnets[1]))(ph, cl))
        for e in range(E):
            for j in range(len(ss)):
                # tree: the pairs path reduces gathered rows (another shape, another sum order); t0err comes from
                # the float difference wm2 / sw - mean^2 with t0 ~ 1e3 ns, where a float32 rounding of wm2 / sw is
                # ~0.1 ns^2: up to ~0.02 ns in t0err for a narrow cluster
                tol = (1e-5, 0.0) if lv == "stock" else (2e-3, 0.05)
                _close(_unpack(pairs[j], e, TC.ORDER_NONE), _unpack(full[j], e, TC.ORDER_NONE), *tol)
        res[lv] = full
    nkept = nsame = 0
    for a, b in zip(res["stock"], res["tree"]):
        va, vb = np.asarray(a["valid"]), np.asarray(b["valid"])
        same = va & vb & np.all(np.asarray(a["order"]) == np.asarray(b["order"]), axis=-1)
        nkept, nsame = nkept + int(va.sum()), nsame + int(same.sum())
        assert np.all(np.abs(np.asarray(a["t0"]) - np.asarray(b["t0"]))[same] < 1e-3)
        assert np.all(np.abs(np.asarray(a["pos"]) - np.asarray(b["pos"]))[same] < 1e-3)
    assert nkept >= 12 and nsame >= 0.8 * nkept, (nsame, nkept)
    monkeypatch.setattr(TC, "SUMS", "kahan")
    with pytest.raises(ValueError):
        TC._sums()


def test_approx_levels_set_and_refused_after_the_first_step(monkeypatch):
    """trigger.device.approx: each level sets its module settings; bench refuses another level once a step ran."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import approx, bench, helix, mva, timecluster as TC
    for mod, attr in ((TC, "MEDIAN"), (mva, "LEVEL"), (TC, "F64"), (helix, "F64"), (TC, "NCAND"), (TC, "NPEAK"),
                      (TC, "NTC"), (TC, "LOOPS"), (TC, "SUMS"), (helix, "LSTEP"), (approx, "EARLY_REJECT")):
        monkeypatch.setattr(mod, attr, getattr(mod, attr))
    monkeypatch.setattr(bench, "_STEPPED", [False])
    monkeypatch.setattr(bench, "_WARM", set())
    assert approx.current() == approx.DEFAULTS
    approx.apply(mva="fast", strict_float="f32", tc_slots="32x12", tc_loops="bulk", tc_sums="tree", helix_lstep="x4",
                 early_reject="32")
    assert (mva.LEVEL, TC.F64, helix.F64, TC.NCAND, TC.NPEAK, TC.NTC, TC.LOOPS, TC.SUMS, helix.LSTEP,
            approx.EARLY_REJECT) == ("fast", jnp.float32, jnp.float32, 32, 12, 12, "bulk", "tree", 4, "32")
    assert approx.current() == {**approx.DEFAULTS, "mva": "fast", "strict_float": "f32", "tc_slots": "32x12",
                                "tc_loops": "bulk", "tc_sums": "tree", "helix_lstep": "x4", "early_reject": "32"}
    approx.apply(helix_lstep="x2")
    assert helix.LSTEP == 2 and approx.current()["helix_lstep"] == "x2"
    helix.LSTEP = 3                                     # set by hand outside the levels: refused, readably
    with pytest.raises(ValueError, match="LSTEP"):
        approx.current()
    approx.apply(helix_lstep="x2")
    for bad in ({"mva": "int8"}, {"tc_slots": "8x4"}, {"tc_loops": "twice"}, {"tc_sums": "kahan"},
                {"helix_lstep": "x3"}, {"early_reject": "20"}, {"bogus": "x"}):
        with pytest.raises(ValueError):
            approx.apply(**bad)
    bench._set_approx({"mva": "tf32"})                  # before a step: the others go back to their defaults
    assert approx.current() == {**approx.DEFAULTS, "mva": "tf32"}
    bench._STEPPED[0] = True
    bench._set_approx({"mva": "tf32"})                  # the same levels: nothing to do
    with pytest.raises(ValueError):
        bench._set_approx({"mva": "stock"})
    with pytest.raises(ValueError):
        bench._set_approx({"mva": "tf32", "tc_slots": "16x8"})
    bench._set_approx({"mva": "tf32", "early_reject": "exact"})     # a bench-only level may change after a step
    assert approx.current() == {**approx.DEFAULTS, "mva": "tf32", "early_reject": "exact"}


def test_mva_levels_agree_with_the_stock_evaluation(monkeypatch):
    """mva.evaluate_level: stock is evaluate_stock; fast agrees with the network evaluated in float64 (NumPy) to float32
    rounding, tf32 and bf16 to their input precision, with per-row layers too. (On the shipped ClusterMVA weights the
    levels are scored against stock in the chain: decision flips per level.)"""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import exact, mva
    rng = np.random.default_rng(3)
    net = {"act": "sigmoid", "norm": True, "offset": rng.normal(size=4).astype(np.float32),
           "scale": rng.uniform(0.5, 2, 4).astype(np.float32),
           "layers": [rng.normal(size=(5, 6)).astype(np.float32), rng.normal(size=(7, 1)).astype(np.float32)]}
    x = rng.normal(size=(50, 4)).astype(np.float32)
    rows = [np.broadcast_to(w, (50,) + w.shape) * rng.uniform(0.9, 1.1, (50, 1, 1)).astype(np.float32)
            for w in net["layers"]]
    out = {}
    for layers in (None, rows):
        for lvl in ("stock", "fast", "tf32", "bf16"):
            monkeypatch.setattr(mva, "LEVEL", lvl)
            with exact.strict(jnp.zeros(1, jnp.int32)):
                out[lvl] = np.asarray(jax.jit(lambda a, l=layers: mva.evaluate_level(net, a, l))(x))
        with exact.strict(jnp.zeros(1, jnp.int32)):
            ref = np.asarray(jax.jit(lambda a, l=layers: mva.evaluate_stock(net, a, l))(x))
        np.testing.assert_array_equal(out["stock"], ref)
        h = (x.astype(np.float64) - net["offset"]) * net["scale"] - 1.0
        for w in (net["layers"] if layers is None else layers):
            hb = np.concatenate([h, np.ones(h.shape[:-1] + (1,))], -1)
            h = 1.0 / (1.0 + np.exp(-np.einsum("...i,...ij->...j", hb, np.asarray(w, np.float64))))
        f64 = h[..., 0]
        np.testing.assert_allclose(out["fast"], f64, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(out["tf32"], f64, atol=1e-2)
        np.testing.assert_allclose(out["bf16"], f64, atol=5e-2)
    monkeypatch.setattr(mva, "LEVEL", "int8")
    with pytest.raises(ValueError):
        mva.evaluate_level(net, x)
