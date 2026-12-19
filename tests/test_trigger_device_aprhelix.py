"""Device AgnosticHelixFinder and MergeHelices (UseCalo) on synthetic events against the literal transcriptions of
the stock modules (tests/agnostic_helix_reference.py, tests/merge_helices_reference.py), in both precisions."""
import functools
from pathlib import Path
import math
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# the TrigAprHelixFinder and TrigAprHelixMerger tables of the trigger menu
AHF = {"caloClusterSigma": 30, "chi2LineSaveThresh": 5, "doAverageFlag": True, "doEDepFlag": True,
       "doIsolationFlag": True, "eDepFlagThresh": 3e-3, "findMultipleHelices": True, "intenseClusterThresh": 60,
       "intenseEventThresh": 30, "isoMinHitsNear": 2, "isoRad": 150, "max2PiAmbigResidual": 2,
       "maxCircleRecoverSigma": 3, "maxDphiDz": 2.5e-2, "maxEDepAvg": 2.5e-3, "maxHelixMomentum": 400,
       "maxHelixPerpMomentum": 140, "maxLineRecoverSigma": 3, "maxNHitsRatio": 1.5, "maxPhiZResidual": 2,
       "maxSeedCircleResidual": 2, "maxSeedLineGap": 250, "maxSegmentChi2": 2, "maxTripletDz": 500,
       "maxZWindow": 700, "minDistCut": 20, "minFinalSeedHits": 7, "minHelixMomentum": 30,
       "minHelixPerpMomentum": 20, "minLineSegmentHits": 3, "minNHelixComboHits": 10, "minNHelixStrawHits": 12,
       "minSeedCircleHits": 7, "minTripletArea": 10000, "minTripletDist": 50, "minTripletDz": 50,
       "minTripletSeedZ": 0, "segMultiplier": 3, "tzSlopeSigThresh": 5, "useStoppingTarget": True,
       "validHelixDirections": ["downstream", "upstream", "unknown"]}
# the Run 1A TrigAprHelixFinder (mu2e-trig-config v8_16_00 run1a.fcl: hit minima, phi-z seed lines, best of three
# candidates with an early accept at 20 straw hits, the target refit) and the Offline #2038 defaults it leaves
AHF_1A = {**AHF, "maxSeedLineGap": 600, "maxNHitsRatio": 3, "minNHelixStrawHits": 8, "minNHelixComboHits": 6,
          "minSeedCircleHits": 5, "minFinalSeedHits": 5, "segMultiplier": 2, "maxSegmentChi2": 4,
          "maxPhiZResidual": 3, "maxHelixCandidates": 3, "acceptHelixStrawHits": 20, "minAliasGap": 0.,
          "targetRefitSigma": 100, "targetRefitPhiWindow": 0.5, "targetRefitDphiDzBins": 100}
MERGER = {"MinHitOverlapFraction": 0.5, "MinNHitOverlap": 10, "deltanh": 5, "scaleXY": 1.1, "scaleZPhi": 0.75}
E, H, KT, C = 10, 128, 4, 4


def _zplane(p):
    return -1500.0 + 85.7 * p


def _event(rng, kind):
    """Hits (collection order), time clusters (hit lists in stored order, calo index) and calo clusters."""
    hits, tcs, cls = [], [], []

    def hit(x, y, z, t, edep=None, nsh=None):
        a = rng.uniform(0, 2 * math.pi)
        su, sv = 18.0, 3.0
        u, v = rng.normal(0, su), rng.normal(0, sv)
        hits.append({"x": x + u * math.cos(a) - v * math.sin(a), "y": y + u * math.sin(a) + v * math.cos(a),
                     "z": z, "udx": math.cos(a), "udy": math.sin(a), "uvar": su * su, "vvar": sv * sv,
                     "edep": edep if edep is not None else rng.uniform(1.2e-3, 2.6e-3), "time": t + rng.normal(0, 3),
                     "timevar": 9.0, "ncombo": int(nsh or rng.integers(1, 3)), "flag": 0})
        return len(hits) - 1

    def track(edep=None, planes=None, lam=None, d0=(-50, 50), nsh=None):
        R, f0 = rng.uniform(240, 300), rng.uniform(0, 2 * math.pi)
        rc = R + rng.uniform(*d0)                      # by default near the target, as a conversion electron
        lam = lam if lam is not None else rng.choice([-1, 1]) * rng.uniform(170, 260)
        phi0 = rng.uniform(0, 2 * math.pi)
        cx, cy = rc * math.cos(f0), rc * math.sin(f0)
        idx = []
        for p in planes if planes is not None else range(35, -1, -1):
            if rng.random() < 0.15:
                continue
            z = _zplane(p) + rng.choice([-10.0, 10.0])
            ph = phi0 + z / lam
            idx.append(hit(cx + R * math.cos(ph), cy + R * math.sin(ph), z, 1000 + 0.004 * z, edep, nsh))
        return idx, (cx, cy, R, phi0, lam)

    def noise(k):
        out = []
        for _ in range(k):
            r, a = rng.uniform(380, 700), rng.uniform(0, 2 * math.pi)
            out.append(hit(r * math.cos(a), r * math.sin(a), _zplane(int(rng.integers(0, 36))), 1000))
        return out

    def calo(par):
        cx, cy, R, phi0, lam = par
        ph = phi0 + 1550.0 / lam
        cls.append({"disk": 0, "cog_x": float(np.float32(cx + R * math.cos(ph))),
                    "cog_y": float(np.float32(cy + R * math.sin(ph)))})
        return len(cls) - 1

    if kind == "short":               # Run 1A: short single-straw tracks below acceptHelixStrawHits (candidates)
        a, pa = track(planes=range(35, 19, -1), nsh=1)
        tcs.append({"hits": a + noise(4), "calo": calo(pa) if rng.random() < 0.5 else -1})
    elif kind == "offset":            # Run 1A: |d0| > targetRefitSigma, short: the target refit of the best candidate
        a, pa = track(planes=range(30, 14, -1), d0=(150, 250), nsh=1)
        tcs.append({"hits": a + noise(3), "calo": calo(pa) if rng.random() < 0.5 else -1})
    elif kind in ("gap", "gapcalo"):  # a large z gap between the hits of one track (resolveGapAlias)
        a, pa = track(planes=[*range(35, 27, -1), *range(12, 4, -1)], nsh=1)
        tcs.append({"hits": a + noise(3), "calo": calo(pa) if kind == "gapcalo" else -1})
    elif kind in ("alias", "aliascalo"):  # a short near segment far from the rest: the phi-z winding across the gap
        lam = rng.choice([-1, 1]) * rng.uniform(130, 190)
        a, pa = track(planes=[*range(35, 31, -1), *range(14, 2, -1)], lam=lam, nsh=1)
        tcs.append({"hits": a + noise(2), "calo": calo(pa) if kind == "aliascalo" else -1})
    elif kind in ("mixed", "mixed_rev"):  # a short track below acceptHelixStrawHits and a long one above it
        lo, hi = (range(35, 23, -1), range(20, 2, -1)) if kind == "mixed" else (range(14, 2, -1), range(35, 17, -1))
        a, pa = track(planes=lo, nsh=1)
        b, _ = track(planes=hi, nsh=2)
        tcs.append({"hits": a + b + noise(3), "calo": -1})
    elif kind == "two":               # two helices in one (not intense) time cluster: a second findHelix
        a, pa = track(planes=range(35, 11, -1))
        b, _ = track(planes=range(30, 6, -1))
        tcs.append({"hits": a + b + noise(6), "calo": calo(pa)})
    elif kind == "edep":              # a helix dropped by maxEDepAvg (its hits stay inHelix), and another
        a, _ = track(edep=2.9e-3, planes=range(35, 11, -1))
        b, pb = track(planes=range(33, 9, -1))
        tcs.append({"hits": b + a + noise(4), "calo": -1})
    elif kind == "intense":           # more than intenseClusterThresh hits: triplets start at the calo / target
        a, pa = track()
        b, _ = track()
        tcs.append({"hits": a + b + noise(30), "calo": calo(pa)})
    elif kind == "ties":              # many hits at equal z (std::sort ties above 16 elements), two clusters
        a, pa = track()
        for i in a[::2]:
            hits.append(dict(hits[i], x=hits[i]["x"] + 25.0, y=hits[i]["y"] - 25.0))
            a.append(len(hits) - 1)
        tcs.append({"hits": a + noise(3), "calo": -1})
        b, pb = track(planes=range(30, 5, -1))
        tcs.append({"hits": b + noise(8), "calo": calo(pb)})
    elif kind == "dup":               # the same hits in two clusters, the second with a calo cluster (as a TZ
        a, pa = track()                 # calo copy): MergeHelices keeps the seed with the calo cluster
        a = a + noise(3)
        tcs.append({"hits": list(a), "calo": -1})
        tcs.append({"hits": list(a), "calo": calo(pa)})
    else:                             # one helix with noise, sometimes a calo cluster
        a, pa = track()
        tcs.append({"hits": a + noise(int(rng.integers(0, 12))), "calo": calo(pa) if rng.random() < 0.5 else -1})
    for t in tcs:
        t["hits"] = [int(i) for i in rng.permutation(t["hits"])]
    return hits, tcs, cls


def _ref_hits(hs):
    out = {k: np.array([h[k] for h in hs], np.float32) for k in ("x", "y", "z", "udx", "udy", "uvar", "vvar",
                                                                    "edep", "time", "timevar")}
    out["ncombo"] = np.array([h["ncombo"] for h in hs], np.int64)
    out["flag"] = np.array([h["flag"] for h in hs], np.int64)
    return out


def _arrays(evs, ft):
    ph = {k: np.zeros((E, H), ft) for k in ("x", "y", "z", "udx", "udy", "uvar", "vvar", "edep", "time", "timevar")}
    ph["ncombo"] = np.zeros((E, H), np.int32)
    ph["flag"] = np.zeros((E, H), np.int32)
    tc = {"valid": np.zeros((E, KT), bool), "order": np.full((E, KT, H), -1, np.int32),
          "calo": np.full((E, KT), -1, np.int32)}
    cl = {"disk": np.zeros((E, C), np.int32), "cog_x": np.zeros((E, C), ft), "cog_y": np.zeros((E, C), ft)}
    for e, (hs, tcs, cls) in enumerate(evs):
        r = _ref_hits(hs)
        for k in ph:
            ph[k][e, :len(hs)] = r[k]
        for k, t in enumerate(tcs):
            tc["valid"][e, k] = True
            tc["order"][e, k, :len(t["hits"])] = t["hits"]
            tc["calo"][e, k] = t["calo"]
        for j, c in enumerate(cls):
            for k in cl:
                cl[k][e, j] = c[k]
    return ph, tc, cl


def _ref_cc(cls):
    return {"disk": np.array([c["disk"] for c in cls], np.int64),
            "cog_x": np.array([c["cog_x"] for c in cls], np.float64),
            "cog_y": np.array([c["cog_y"] for c in cls], np.float64)}


def _events():
    rng = np.random.default_rng(5)
    kinds = ["two", "edep", "intense", "ties", "one", "dup", "two", "one", "ties", "one"]
    return [_event(rng, k) for k in kinds]


ALIAS_R, ALIAS_STEP, ALIAS_RES, ALIAS_WA = 270.0, 0.47, 2.2, 4.0
ALIAS_EVENTS = ((1, 2.0), (-1, 4.0), (1, 4.5), (-1, 1.5))      # (helicity sign, phase of segment A's centroid)


def _alias_geometry():
    """The phi-z design of _alias_event from the plane positions: segment A on planes 35-32, segment B on planes 3
    and 1; A's slope tw (ALIAS_STEP rad per plane), B's slope tr = tw - dl with dl one turn over the distance of the
    centroids; the isotropic position errors (mm) sa of A (W_A dl^2 = ALIAS_WA) and sb of B (B's hits ALIAS_RES
    sigma off A's line extended)."""
    za = [_zplane(p) for p in (35, 34, 33, 32)]
    zb = [_zplane(p) for p in (3, 1)]
    ma, mb = sum(za) / len(za), sum(zb) / len(zb)
    tw = ALIAS_STEP / 85.7
    dl = 2 * math.pi / (ma - mb)
    sxa = sum((z - ma) ** 2 for z in za)
    return {"za": za, "zb": zb, "ma": ma, "mb": mb, "tw": tw, "dl": dl, "tr": tw - dl,
            "sa": ALIAS_R * dl * math.sqrt(sxa / ALIAS_WA), "sb": ALIAS_R * dl * (zb[0] - zb[1]) / (2 * ALIAS_RES)}


def _alias_event(sign, phi_a):
    """One time cluster whose phi-z windings after the z gap are one turn off until resolveGapAlias shifts them.
    Six noise-free hits on a circle of radius ALIAS_R through the target (the stopping-target triplet gives the
    circle; the target sits in the widest empty arc), isotropic errors. Segment A (four hits) lies on a phi-z line of
    slope sign*tw; segment B (two hits, 2.5 m below) has its centroid on A's line extended (mod 2 pi) and its own
    slope sign*tr, one turn less across the gap. A is the only seed segment (B has fewer than minLineSegmentHits and
    lies beyond maxZWindow), so the 2-pi resolution gives B A's winding, with B's hits ALIAS_RES sigma off the line
    (inside maxPhiZResidual). B's lever arm outweighs A's (W_B dl^2 = 2 ALIAS_RES^2 against ALIAS_WA), so the fit with
    B shifted by one turn has the lower chi2, and its slope (sign*tr) is inside the momentum window: resolveGapAlias
    changes the helix. A's step (ALIAS_STEP) keeps its inner hits within isoRad of two others and its neighbours
    farther apart in phi than their errors (no opposite-sign segment); 24 straw hits accept the helix at once."""
    g = _alias_geometry()
    ph = [phi_a + sign * g["tw"] * (z - g["ma"]) for z in g["za"]]
    ph += [phi_a + sign * (g["tw"] * (g["mb"] - g["ma"]) + g["tr"] * (z - g["mb"])) for z in g["zb"]]
    sig = [g["sa"]] * len(g["za"]) + [g["sb"]] * len(g["zb"])
    zs = g["za"] + g["zb"]
    srt = sorted(p % (2 * math.pi) for p in ph)
    arcs = [(srt[(k + 1) % len(srt)] - srt[k]) % (2 * math.pi) for k in range(len(srt))]
    k = int(np.argmax(arcs))
    po = srt[k] + arcs[k] / 2                       # the target's phase about the centre
    cx, cy = -ALIAS_R * math.cos(po), -ALIAS_R * math.sin(po)
    hits = [{"x": cx + ALIAS_R * math.cos(p), "y": cy + ALIAS_R * math.sin(p), "z": z, "udx": 1.0, "udy": 0.0,
             "uvar": s * s, "vvar": s * s, "edep": 2.0e-3, "time": 1000 + 0.004 * z, "timevar": 9.0, "ncombo": 4,
             "flag": 0} for p, z, s in zip(ph, zs, sig)]
    return hits, [{"hits": [5, 2, 0, 4, 3, 1], "calo": -1}], []


def _compare(evs, cfg, precision, diag=None):
    """The device seeds and merged seeds of the events (at most E) against the transcriptions with the finder table
    cfg; returns (transcription diag, added to `diag` if given, seeds, seeds removed by the merge)."""
    jax = pytest.importorskip("jax")
    import agnostic_helix_reference as R
    import merge_helices_reference as MR
    from trigger.device import aprhelix
    ft = np.float64 if precision == "float64" else np.float32
    ph, tc, cl = _arrays(evs, ft)
    s, rs = aprhelix.settings(cfg), R.settings(cfg)
    ms = aprhelix.merge_settings(MERGER)
    jax.config.update("jax_enable_x64", precision == "float64")     # after the imports: some modules enable x64
    fz = np.linspace(-1500, 1500, 72).astype(np.float32)
    sd, _ = jax.jit(lambda p, t, c: aprhelix.helices(p, t, c, s, K=6, NH=96, M=3, LC=12, B=4))(ph, tc, cl)
    mg = jax.device_get(jax.jit(lambda x: aprhelix.merge(x, H, ms, fz))(sd))
    sd = jax.device_get(sd)
    assert sd["t0"].dtype == ft and sd["rcent"].dtype == ft
    diag = {} if diag is None else diag
    nseeds, nmerged = 0, 0
    mcfg = {**MERGER}
    for e, (hs, tcs, cls) in enumerate(evs):
        rh = _ref_hits(hs)
        ref = R.agnostic_helices(rh, tcs, _ref_cc(cls), rs, diag)
        assert sd["overflow"][e] == 0
        assert int(sd["nseeds"][e]) == len(ref), e
        nseeds += len(ref)
        for k, r in enumerate(ref):
            m = sd["mask"][e, k]
            assert [int(x) for x in sd["ci"][e, k][m]] == r["hits"], (e, k)
            assert np.array_equal(sd["hphi"][e, k][m], np.asarray(r["hphi"], np.float32).astype(ft)), (e, k)
            for f in ("rcent", "fcent", "radius", "lambda", "fz0", "chi2xy", "chi2zphi", "edep_avg"):
                assert sd[f][e, k] == ft(r[f]), (e, k, f)
            assert sd["t0"][e, k] == ft(r["t0"]) and sd["t0err"][e, k] == ft(r["t0err"]), (e, k)
            if precision == "float32":                   # the fit lanes' t0: stock's double, through the merge
                for d in (sd, mg):
                    with jax.enable_x64(True):
                        t0d = float(jax.lax.bitcast_convert_type(jax.numpy.asarray(d["t0_bits"][e, k]), np.float64))
                    assert t0d == float(r["t0"]), (e, k)
            assert int(sd["helicity"][e, k]) == r["helicity"] and int(sd["tc"][e, k]) == r["tc"], (e, k)
        # MergeHelices: the transcription on the transcription's seeds
        hd = [{k: rh[k][i] for k in ("x", "y", "z", "udx", "udy", "uvar", "vvar")} | {"nsh": int(rh["ncombo"][i])}
              for i in range(len(hs))]
        seeds = [{**r, "i": i, "has_calo": r["calo"] >= 0, "hit_copies": [{"hphi": p, "flag": 0} for p in r["hphi"]]}
                 for i, r in enumerate(ref)]
        kept = MR.merge_helices(seeds, hd, mcfg, 1 << 8)
        alive = np.flatnonzero(mg["ok"][e])
        nmerged += len(ref) - len(kept)
        assert [k["i"] for k in kept] == alive.tolist(), e
        for k, a in zip(kept, alive):
            assert mg["chi2xy"][e, a] == ft(k["chi2xy"]) and mg["chi2zphi"][e, a] == ft(k["chi2zphi"]), (e, a)
    return diag, nseeds, nmerged


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_apr_helices_match_the_transcription(precision):
    """10 synthetic events: the device seeds (count, collection order, every helix field, t0, the hit lists in hhits
    order and their hphi) equal the transcription's, and MergeHelices (UseCalo) keeps the seeds the merger
    transcription keeps, with its chi2; the sample exercises two helices per cluster, a seed dropped by maxEDepAvg,
    an intense cluster, z-sort ties, hit recovery, phi-line refinement and a merge decided by the calo cluster."""
    diag, nseeds, nmerged = _compare(_events(), AHF, precision)
    assert nseeds >= 8 and nmerged > 0, (nseeds, nmerged)
    for key in ("recovered", "refine_removed", "dropped_edep", "sort_ties"):
        assert diag.get(key, 0) > 0, (key, diag)
    assert diag["max_helices_tc"] >= 2 and diag["max_tchits"] > 62, diag
    assert "candidates" not in diag and "target_refits" not in diag, diag    # the defaults: the v13_41_01 search


# the transcription counters of the Run 1A branches that change seeds: a target refit taken, the K-th candidate
# triggering saveCandidates, a straw-hit tie between candidates, an early accept after earlier candidates; with the
# alias test, an alias shift applied and an alias fit with a calo cluster
NEED_1A = ("target_refits_taken", "candidates_full", "candidate_ties", "accept_after_candidates")
NEED_ALIAS = ("alias_changed", "alias_tested_calo")
DRAW_KINDS = ("mixed", "mixed_rev", "offset", "short", "alias", "aliascalo", "gapcalo", "gap")
MAX_DRAWS = 400


@functools.lru_cache(maxsize=None)
def _events_1a(alias):
    """A fixed sample (with the alias test, also the _alias_event clusters, where the alias shift must apply), then
    synthetic events drawn from DRAW_KINDS (fixed seed), each kept when it reaches a counter of NEED_1A (and
    NEED_ALIAS with the alias test) that is still at zero in the transcription, until all are reached or MAX_DRAWS
    draws; at most 3 E events. Returns (events, the counters still at zero)."""
    import agnostic_helix_reference as R
    rs = R.settings({**AHF_1A, "minAliasGap": alias})
    need = NEED_1A + (NEED_ALIAS if alias > 0 else ())
    rng = np.random.default_rng(11)
    kinds = ["short", "offset", "two", "short", "offset", "one", "gap", "offset", "short", "edep"]
    evs, diag = [_event(rng, k) for k in kinds], {}
    if alias > 0:
        evs += [_alias_event(sg, ph) for sg, ph in ALIAS_EVENTS]

    def run(ev):
        d = {}
        R.agnostic_helices(_ref_hits(ev[0]), ev[1], _ref_cc(ev[2]), rs, d)
        return d

    for ev in evs:
        for k, v in run(ev).items():
            diag[k] = diag.get(k, 0) + v
    for i in range(MAX_DRAWS):
        if all(diag.get(k, 0) > 0 for k in need) or len(evs) >= 3 * E:
            break
        ev = _event(rng, DRAW_KINDS[i % len(DRAW_KINDS)])
        d = run(ev)
        if any(diag.get(k, 0) == 0 and d.get(k, 0) > 0 for k in need):
            evs.append(ev)
            for k, v in d.items():
                diag[k] = diag.get(k, 0) + v
    return evs, tuple(k for k in need if diag.get(k, 0) == 0)


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("alias", [0.0, 150.0])
@pytest.mark.pr_params("0.0-float64", "150.0-float64")
def test_run1a_options_match_the_transcription(precision, alias):
    """Offline #2038 with the Run 1A table (mu2e-trig-config v8_16_00): best of three candidates, the early accept
    at 20 straw hits, the target refit with its dphi/dz scan, and (alias > 0) resolveGapAlias; the device seeds and
    merged seeds equal the transcription's in both precisions, on events that reach every branch that changes a
    seed (NEED_1A, NEED_ALIAS)."""
    evs, missing = _events_1a(alias)
    assert missing == (), missing
    cfg = {**AHF_1A, "minAliasGap": alias}
    diag, nseeds = {}, 0
    for lo in range(0, len(evs), E):
        _, n, _ = _compare(evs[lo:lo + E], cfg, precision, diag)
        nseeds += n
    assert nseeds >= 6, (nseeds, diag)
    for key in ("candidates", "target_refits") + NEED_1A + (NEED_ALIAS if alias > 0 else ()):
        assert diag.get(key, 0) > 0, (key, diag)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_gap_alias_shift_matches_the_transcription(precision):
    """resolveGapAlias on the constructed clusters of _alias_event (both helicities): in the transcription the alias
    test shifts the windings after the gap in every cluster and the saved helix takes the shifted slope (tr, not the
    seed segment's tw); the device seeds and merged seeds equal the transcription's in both precisions."""
    import agnostic_helix_reference as R
    cfg = {**AHF_1A, "minAliasGap": 150.0}
    rs = R.settings(cfg)
    g = _alias_geometry()
    evs = [_alias_event(sg, ph) for sg, ph in ALIAS_EVENTS]
    for (sg, ph), (hs, tcs, cls) in zip(ALIAS_EVENTS, evs):
        d = {}
        ref = R.agnostic_helices(_ref_hits(hs), tcs, _ref_cc(cls), rs, d)
        assert d.get("alias_tested", 0) == 1 and d.get("alias_changed", 0) == 1 and len(ref) == 1, (sg, ph, d)
        slope = 1.0 / float(ref[0]["lambda"])
        assert abs(slope - sg * g["tr"]) < abs(slope - sg * g["tw"]), (sg, ph, slope, g["tr"], g["tw"])
    diag, nseeds, _ = _compare(evs, cfg, precision)
    assert nseeds == len(evs) and diag.get("alias_changed", 0) == len(evs), (nseeds, diag)


def test_settings_reject_unsupported():
    """The port refuses the settings it does not reproduce."""
    pytest.importorskip("jax")
    from trigger.device import aprhelix
    with pytest.raises(ValueError, match="validHelixDirections"):
        aprhelix.settings({**AHF, "validHelixDirections": ["downstream"]})
    with pytest.raises(ValueError, match="maxSeedCircleHits"):
        aprhelix.settings({**AHF, "maxSeedCircleHits": 20})
    with pytest.raises(ValueError, match="timeoutMs"):
        aprhelix.settings({**AHF_1A, "timeoutMs": 5})


def test_settings_reject_unknown_keys():
    """An AgnosticHelixFinder or MergeHelices key the port does not know is an error, not ignored; the Offline
    v13_52_00 keys are accepted."""
    pytest.importorskip("jax")
    from trigger.device import aprhelix
    s = aprhelix.settings({**AHF_1A, "diagLevel": 0, "doTiming": 0, "chCollLabel": "TrigFlagPH", "module_label": "AHF",
                           "tcCollLabel": "TrigTZClusterFinder", "ccCollLabel": "CaloClusterFast",
                           "diagPlugin": {"tool_type": "AgnosticHelixFinderDiag"}, "module_type": "AgnosticHelixFinder",
                           "maxSeedCircleHits": -1, "timeoutMs": 0})
    assert (s["maxcand"], s["accept"], s["tgtsig"], s["tgtbins"]) == (3, 20, np.float32(100), 100)
    d = aprhelix.settings(AHF)                       # a menu without the #2038 keys: the defaults
    assert (d["maxcand"], d["accept"], d["aliasgap"], d["tgtsig"]) == (1, 0, 0, 0)
    with pytest.raises(ValueError, match="unknown configuration keys maxHelixCandidatez"):
        aprhelix.settings({**AHF, "maxHelixCandidatez": 3})
    aprhelix.merge_settings({**MERGER, "module_type": "MergeHelices", "module_label": "M",
                             "debugLevel": 0, "UseCalo": True,
                             "SelectBest": True, "BadHitFlags": ["Outlier"], "HelixFinders": ["TrigAprHelixFinder"]})
    with pytest.raises(ValueError, match="unknown configuration keys"):
        aprhelix.merge_settings({**MERGER, "scaleZphi": 1.0})


def test_run1a_options_are_detected():
    """aprhelix.run1a_options: the Offline #2038 options a finder table sets away from the earlier search (the chain
    refuses them with the approximate apr helices)."""
    pytest.importorskip("jax")
    from trigger.device import aprhelix
    assert aprhelix.run1a_options(AHF) == {}
    assert aprhelix.run1a_options({**AHF, "maxHelixCandidates": 1, "acceptHelixStrawHits": 0, "minAliasGap": 0.,
                                   "targetRefitSigma": 0., "targetRefitPhiWindow": 0.3}) == {}
    assert aprhelix.run1a_options(AHF_1A) == {"maxHelixCandidates": 3, "acceptHelixStrawHits": 20,
                                              "targetRefitSigma": 100}
    assert aprhelix.run1a_options({**AHF, "minAliasGap": 150.}) == {"minAliasGap": 150.}


def _antiqsort(n):
    """McIlroy's adversary ("A killer adversary for quicksort") against the reference std::sort: keys that drive
    introsort to its depth limit, so that libstdc++ heap sorts the range."""
    import agnostic_helix_reference as R
    gas = n
    val = [gas] * n
    st = {"solid": 0, "cand": None}

    def freeze(i):
        val[i] = st["solid"]
        st["solid"] += 1

    def less(x, y):
        if val[x] == gas and val[y] == gas:
            freeze(x if x == st["cand"] else y)
        if val[x] == gas:
            st["cand"] = x
        elif val[y] == gas:
            st["cand"] = y
        return val[x] < val[y]

    R.std_sort(list(range(n)), less)
    return val


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_z_sort_heap_fallback_matches_the_transcription(precision):
    """The device z sort equals libstdc++'s std::sort (the transcription) slot for slot: adversarial keys that reach
    the introsort depth limit (heap-sort fallback, ties among the unfrozen keys), and tie-heavy random keys."""
    jax = pytest.importorskip("jax")
    import agnostic_helix_reference as R
    from trigger.device import aprhelix
    jax.config.update("jax_enable_x64", precision == "float64")
    rng = np.random.default_rng(3)
    fn = jax.jit(aprhelix._zsort)
    cases = [(np.asarray(_antiqsort(n), np.float32), np.ones(n, bool)) for n in (40, 64, 100)]
    for n in (20, 57, 90):
        key = rng.integers(0, 6, 128).astype(np.float32) * np.float32(85.7)
        sel = np.zeros(128, bool)
        sel[rng.choice(128, n, replace=False)] = True
        cases.append((key, sel))
    heaps = 0
    for key, sel in cases:
        d = {}
        ref = R.std_sort([int(i) for i in np.flatnonzero(sel)], lambda a, b: key[a] < key[b], d)
        perm, n, heap = jax.device_get(fn(key, sel))
        assert int(n) == len(ref) and [int(i) for i in perm[:len(ref)]] == ref
        assert bool(heap) == (d.get("heap_sort", 0) > 0)
        heaps += int(bool(heap))
    assert heaps >= 2, heaps


def test_chain_apr_helix_needs_tz():
    pytest.importorskip("jax")
    from trigger.device import chain
    with pytest.raises(ValueError, match="tz=True"):
        chain.Chain({"physics": {"producers": {}, "filters": {}, "trigger_paths": []}}, None, None,
                    deltafinder=True, apr_helix=True)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_apr_dead_straws_change_the_live_hit_ratio_and_the_filter(precision):
    """Offline#2035 on the exact apr path (Offline v13_52_00 HelixFilter weights the hit ratio by the live straws with
    useTrackerStatus, which mu2e-trig-config v8_16_00 sets): dead planes (every straw of planes 8-27) through
    helix.faces / live_geometry give the merged AgnosticHelixFinder seeds a `hitratio_live` above the nominal ratio
    where the helix crosses them, with the seeds and the nominal ratio unchanged, and a HelixFilter decision that
    useTrackerStatus flips (tests/test_trigger_device.py::_live_ratio_flips_the_filter)."""
    jax = pytest.importorskip("jax")
    sys.path.insert(0, str(ROOT / "tests"))
    from test_trigger_device import _live_ratio_flips_the_filter
    from trigger.device import aprhelix, helix
    ft = np.float64 if precision == "float64" else np.float32
    ph, tc, cl = _arrays(_events(), ft)
    s, ms = aprhelix.settings(AHF), aprhelix.merge_settings(MERGER)
    jax.config.update("jax_enable_x64", precision == "float64")     # after the imports: some modules enable x64
    g = helix.TRACKER_GEOM                               # HelixTool's face z on the nominal tracker (as helix.face_z)
    fz = np.array([[np.float32((helix.nominal_straw_z(g, p, f, 0) + helix.nominal_straw_z(g, p, f, 1)) / 2.)
                    for f in (0, 1)] for p in range(36)]).ravel().astype(np.float64)
    live = np.ones((36, 6, 96), bool)
    live[8:28] = False
    sd, _ = jax.jit(lambda p, t, c: aprhelix.helices(p, t, c, s, K=6, NH=96, M=3, LC=12, B=4))(ph, tc, cl)
    nom = jax.device_get(aprhelix.merge(sd, H, ms, helix.faces(fz)))
    dead = jax.device_get(aprhelix.merge(sd, H, ms, helix.faces(fz, helix.live_geometry(None, live.ravel()))))
    seeds, raised = _live_ratio_flips_the_filter(nom, dead)
    assert seeds >= 5 and raised >= 1, (seeds, raised)


def test_entry_points_can_run_the_exact_apr_finder(tmp_path, monkeypatch):
    """Menus with the Run 1A AgnosticHelixFinder options need the exact finder: run.py decide (--apr-helix --tz
    --deltafinder), the bench (TRIGGER_DEVICE_APR_HELIX / _TZ / _DELTAFINDER) and centuple trigger (--exact-apr) build
    that Chain."""
    pytest.importorskip("jax")
    from trigger.device import bench, chain as C, menu as M, response as RS, run as R

    class Stop(Exception):
        pass
    seen = {}

    def fake(*a, **k):
        seen.clear()
        seen.update(k)
        raise Stop
    monkeypatch.setattr(C, "Chain", fake)
    monkeypatch.setattr(M, "parse_fcl", lambda text: {})
    monkeypatch.setattr(RS, "load", lambda r: None)
    monkeypatch.setattr(R, "conditions", lambda *a: None)
    monkeypatch.setattr(R, "load_response", lambda r: None)
    exact = lambda: (seen["deltafinder"], seen["tz"], seen["apr_helix"])
    (tmp_path / "m.fcl").write_text("")
    with pytest.raises(Stop):
        R.cmd_decide(_decide_args(R, tmp_path, ["--apr-helix", "--tz", "--deltafinder"]))
    assert exact() == (True, True, True)
    with pytest.raises(Stop):
        R.cmd_decide(_decide_args(R, tmp_path, []))
    assert exact() == (False, False, False)
    for flag in ("0", "1"):
        for k in ("TRIGGER_DEVICE_APR_HELIX", "TRIGGER_DEVICE_TZ", "TRIGGER_DEVICE_DELTAFINDER"):
            monkeypatch.setenv(k, flag)
        monkeypatch.setenv("TRIGGER_DEVICE_MENU", str(tmp_path / "m.fcl"))
        monkeypatch.setenv("TRIGGER_DEVICE_MVA", "mva")
        bench._CHAINS.clear()
        with pytest.raises(Stop):
            bench._chain([str(tmp_path / "d.root")], "tree")
        assert exact() == ((flag == "1"),) * 3
    beam = pytest.importorskip("beamfastsim.centuple.trigger")
    np.savez(tmp_path / "d.npz", run=[1], subrun=[1], event=[1], ev=[0], sid=[0], tdc=[0], tot=[0], pmp=[0])
    for flag in (False, True):
        with pytest.raises(Stop):
            beam.decide(tmp_path / "d.npz", tmp_path / "m.fcl", "c", "mva", exact_apr=flag)
        assert exact() == (flag,) * 3


def _decide_args(R, tmp_path, flags):
    """run.py decide's parsed arguments (the parser of R.main) for a menu file and one dump."""
    import argparse
    captured = {}

    def grab(args):
        captured["args"] = args
    orig = R.cmd_decide
    try:
        R.cmd_decide = grab
        try:
            R.main(["decide", "--menu", str(tmp_path / "m.fcl"), "--tc-mva", "mva", "--dump", str(tmp_path / "d.root"),
                    "--output", str(tmp_path / "o.npz")]
                   + flags)
        except SystemExit:
            pass
    finally:
        R.cmd_decide = orig
    assert isinstance(captured.get("args"), argparse.Namespace)
    return captured["args"]
