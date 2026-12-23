"""Per-path decisions from the device time clusters and helices, with the menu's filter settings.

TimeClusterFilter and HelixFilter are evaluated as the stock filters do. KalSeedFilter needs the stock seed fit,
which the device does not run (decision D1: a reco response layer): its cuts are applied to the helix quantities
(momentum, |tanDip|, d0, straw hits) and its remaining loss (fit failure, momentum error, chi2) enters as a pass
probability per path measured from the stock filter's pass counts on development shards. Its draw is keyed by the
event number, so a run is reproducible. HelixFilter's phi-dependent prescale (`prescaleUsingD0Phi`) counts its own
invocations; that counter is kept on the host, in event order, exactly as the stock filter does.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .menu import unknown_keys


def _cuts(c, key, default):
    return float(c.get(key, default))


# --- configuration checks: a key the device does not know, or a setting it does not reproduce, is an error -----------
# (the filter Config tables of Offline v13_52_00, TrkFilters; a menu from a later release may carry a new key)

TC_KEYS = frozenset(("timeClusterCollection", "ComboHitCollection", "requireCaloCluster",
                     "minNStrawHits", "minNPlanes", "minPlaneSpan", "debugLevel", "noFilter"))
HS_KEYS = frozenset(("helixSeedCollection", "posHelicitySelection", "negHelicitySelection",
                     "debugLevel", "noFilter", "minNHelices", "maxDt0", "useTrackerStatus"))
# HelixCutsConfig: the cuts _check_helix applies, and those it does not (HelixFilter's eDepAvg and mass cuts, Offline
# #2055 / #2057, and the reco-direction slope significance: the device seeds carry neither the hit energies nor the
# t vs z slope)
HELIX_CUTS = frozenset(("configured", "doHelicityCheck", "minNStrawHits", "minHitRatio", "minMomentum", "maxMomentum",
                        "minPt", "maxChi2XY", "maxChi2PhiZ", "maxD0", "minD0", "maxAbsLambda", "minAbsLambda",
                        "maxNLoops", "minNLoops", "prescaleUsingD0Phi", "prescalerPar", "requireCaloCluster",
                        "helixFitFlag"))
HELIX_CUTS_UNSUPPORTED = frozenset(("minEDepAvg", "maxEDepAvg", "minMass", "maxMass", "slopeSigMin", "slopeSigMax"))
KS_KEYS = frozenset(("kalSeedCollections", "KalSeedCuts", "debugLevel", "noFilter", "noInfo",
                     "minNTrks", "momSurface"))
KS_CUTS = frozenset(("requireCaloCluster", "fitparticle", "fitdirection", "minFitCons", "minNStrawHits",
                     "minMomentum", "maxMomentum", "minTanDip", "maxTanDip", "maxChi2DOF", "maxMomErr", "minD0", "maxD0",
                     "minNStereo", "minNPlanes", "seedFitFlag"))
FIT_DIRECTIONS = ("downstream", "upstream")


def _unknown(cfg, known, what):
    bad = unknown_keys(cfg, known)                 # module_type, module_label: menu.FRAMEWORK_KEYS
    if bad:
        raise ValueError(f"device {what}: unknown configuration keys {', '.join(bad)}")


def check_tc(cfg):
    """TimeClusterFilter settings the device reproduces (raises otherwise)."""
    _unknown(cfg, TC_KEYS, "TimeClusterFilter")
    if int(cfg.get("minNPlanes", 0)) > 0 or int(cfg.get("minPlaneSpan", 0)) > 0:
        raise ValueError("device TimeClusterFilter: minNPlanes / minPlaneSpan are not on the device")
    if cfg.get("noFilter", False):
        raise ValueError("device TimeClusterFilter: noFilter is not on the device")


def check_helix_cuts(cut):
    """One HelixCutsConfig (posHelicitySelection / negHelicitySelection): raises for a key the device does not know,
    and, in a configured set, for a cut it does not apply."""
    _unknown(cut, HELIX_CUTS | HELIX_CUTS_UNSUPPORTED, "HelixFilter cut set")
    if not cut.get("configured", False):
        return                                   # stock reads no cut of an unconfigured set
    bad = sorted(k for k in HELIX_CUTS_UNSUPPORTED if k in cut)
    if cut.get("requireCaloCluster", False):
        bad.append("requireCaloCluster")
    if list(cut.get("helixFitFlag", ["HelixOK"])) != ["HelixOK"]:
        bad.append("helixFitFlag " + str(cut["helixFitFlag"]))
    if bad:
        raise ValueError("device HelixFilter does not apply " + ", ".join(bad))


def check_hs(cfg):
    """HelixFilter settings the device reproduces (raises otherwise)."""
    _unknown(cfg, HS_KEYS, "HelixFilter")
    if cfg.get("noFilter", False):
        raise ValueError("device HelixFilter: noFilter is not on the device")
    for side in ("posHelicitySelection", "negHelicitySelection"):
        check_helix_cuts(cfg.get(side, {}))


def check_ks(cfg, unknown_direction=False):
    """KalSeedFilter settings either device KalSeedFilter applies (the response layer, `kalseed_pass`, and the kalfit
    port, kinkal.filter_settings): the keys, the fit direction names (Offline #2208: an unknown fitdirection is a
    configuration error in stock; unknown_direction=True accepts it, as the kalfit port's KinKal v3.9.0 / Offline
    v13_41_01 mode does), no noFilter / momSurface, no stereo or plane counts, the default seedFitFlag."""
    _unknown(cfg, KS_KEYS, "KalSeedFilter")
    bad = []
    if cfg.get("noFilter", False) or "momSurface" in cfg:
        bad.append("noFilter or momSurface")
    for c in cfg.get("KalSeedCuts", []):
        _unknown(c, KS_CUTS, "KalSeedFilter cut set")
        if "fitdirection" in c and c["fitdirection"] not in FIT_DIRECTIONS and not unknown_direction:
            raise ValueError(f"KalSeedFilter: unknown fitdirection {c['fitdirection']!r} (Offline #2208)")
        if int(c.get("minNStereo", 0)) > 0 or int(c.get("minNPlanes", 0)) > 0 \
                or list(c.get("seedFitFlag", ["SeedOK"])) != ["SeedOK"]:
            bad.append("minNStereo, minNPlanes or seedFitFlag")
    if bad:
        raise ValueError("device KalSeedFilter does not apply " + "; ".join(sorted(set(bad))))


def check_ks_response(cfg):
    """The KalSeedFilter settings the response layer (`kalseed_pass`) cannot apply on helix quantities, on top of
    check_ks: minNTrks other than 1, a cut set without fitdirection or fitparticle (stock: no direction / particle
    cut), requireCaloCluster. The kalfit port applies them; the chain checks them on the other paths when it plans."""
    bad = []
    if int(cfg.get("minNTrks", 1)) != 1:
        bad.append("minNTrks != 1")
    for c in cfg.get("KalSeedCuts", []):
        if "fitdirection" not in c or "fitparticle" not in c:
            bad.append("a cut set without fitdirection or fitparticle")
        if c.get("requireCaloCluster", False):
            bad.append("requireCaloCluster")
    if bad:
        raise ValueError("device KalSeedFilter response layer does not apply " + "; ".join(sorted(set(bad))))


CHECKS = {"tc": check_tc, "hs": check_hs, "ks": check_ks}


def check(role, cfg):
    """The configuration check of a filter role of `menu.device_paths` (tc, hs, ks; sd is checked by digi_pass)."""
    if role in CHECKS:
        CHECKS[role](cfg)


def tc_pass(tc, cfg):
    """TimeClusterFilter: a cluster with minNStrawHits straw hits (and, with requireCaloCluster, a calo cluster: only
    clusters that carry their calo cluster index, `calo`, as the TZClusterFinder port's; other device clusters
    carry none and fail). The plane requirements are not on the device (an error)."""
    check_tc(cfg)
    ok = tc["valid"] & (tc["nsh"] >= int(cfg["minNStrawHits"]))
    if cfg.get("requireCaloCluster", False):
        if "calo" not in tc:
            return jnp.zeros(tc["valid"].shape[0], bool)
        ok = ok & (tc["calo"] >= 0)
    return jnp.any(ok, axis=1)


def _check_helix(h, cut, helicity):
    """HelixCutsTool::checkHelix for the helices of one helicity (configured=false passes). A cut it does not apply
    (eDepAvg, mass, slope significance, requireCaloCluster, another helixFitFlag) or an unknown key is an error."""
    check_helix_cuts(cut)
    if not cut.get("configured", False):
        return h["ok"]
    ok = h["ok"]
    if cut.get("doHelicityCheck", False):
        ok &= h["helicity"] == helicity
    g = lambda k, d: _cuts(cut, k, d)
    ok &= (h["nsh"] >= g("minNStrawHits", 0)) & (h["pt"] >= g("minPt", 0)) & \
        (h["chi2xy"] <= g("maxChi2XY", 1e30)) & (h["chi2zphi"] <= g("maxChi2PhiZ", 1e30)) & \
        (h["d0"] <= g("maxD0", 1e30)) & (h["d0"] >= g("minD0", -1e30)) & \
        (jnp.abs(h["lambda"]) <= g("maxAbsLambda", 1e30)) & (jnp.abs(h["lambda"]) >= g("minAbsLambda", 0)) & \
        (h["nloops"] <= g("maxNLoops", 1e30)) & (h["nloops"] >= g("minNLoops", 0)) & \
        (h["p"] >= g("minMomentum", 0)) & (h["p"] <= g("maxMomentum", 1e30))
    if g("minHitRatio", 0) > 0:                 # last, and only for a positive cut (Offline v13_52_00, #2035)
        ok &= h["hitratio"] >= g("minHitRatio", 0)
    return ok


def helix_pass(h, cfg):
    """Per helix [E, NTC]: passes HelixFilter's helicity-matched cuts (before the D0-phi prescale).

    HelixFilter::checkHelixFromHelicity sends a helix to the cut set whose helicity it has; a cut set records its
    helicity only when it is configured, so the helices of an unconfigured helicity match neither set and fail
    (they do not reach checkHelix's `configured: false` pass). Example: the De helix paths configure only the
    positive helicity, and the finder also fits negative-helicity helices (an RPC e+ going downstream). With
    useTrackerStatus the hit ratio is the live-straw one (`hitratio_live`, present when the chain has dead straws)."""
    if cfg.get("useTrackerStatus", False) and "hitratio_live" in h:   # HelixTool with the TrackerStatus (#2035)
        h = {**h, "hitratio": h["hitratio_live"]}
    pc, nc = cfg["posHelicitySelection"], cfg["negHelicitySelection"]
    pos = _check_helix(h, pc, 1.0) & bool(pc.get("configured", False))
    neg = _check_helix(h, nc, -1.0) & bool(nc.get("configured", False))
    return jnp.where(h["helicity"] > 0, pos, jnp.where(h["helicity"] < 0, neg, False))


SPILL = {"OffSpill": 0, "OnSpill": 1}           # EventWindowMarker::SpillType


def prescale_pass(events, spill, factors):
    """PrescaleEvent: in the event's mode (the EventWindowMarker spill type), pass when the event number is a multiple
    of the mode's factor; a factor <= 0, or a mode the module does not configure, rejects (stateless in stock)."""
    ok = jnp.zeros(events.shape, bool)
    for mode, f in factors.items():
        if f > 0:
            ok = ok | ((spill == SPILL[mode]) & (events % f == 0))
    return ok


def digi_pass(nsd, cfg):
    """DigiFilter on the straw digi count (useStrawDigi only; useCaloDigi is not on the device)."""
    if cfg.get("useCaloDigi", False) or not cfg.get("useStrawDigi", False):
        raise ValueError("device DigiFilter supports useStrawDigi true, useCaloDigi false")
    return (nsd >= int(cfg["minNStrawDigi"])) & (nsd <= int(cfg["maxNStrawDigi"]))


def lumi_stream(reached, run, subrun, cfg):
    """Host: LumiStreamFilter over the events of one job in processing order. It counts the events that reach it,
    passes when the count reaches a multiple of eventFreq (then restarts the count) and, with passFirst, the first
    event of every subrun; the count and the first-event flag restart at each subrun's end. Data are not read."""
    reached = np.asarray(reached, bool)
    n = reached.size
    out = np.zeros(n, bool)
    if n == 0:
        return out
    freq, first = int(cfg.get("eventFreq", 0)), bool(cfg.get("passFirst", False))
    if int(cfg.get("duplications", 0)) != 0:
        raise ValueError("device LumiStreamFilter supports duplications 0")
    run, subrun = np.asarray(run), np.asarray(subrun)
    newsub = np.ones(n, bool)
    newsub[1:] = (run[1:] != run[:-1]) | (subrun[1:] != subrun[:-1])
    seg = np.cumsum(newsub) - 1
    count = np.zeros(n, np.int64)                  # events that reached the filter in the subrun, up to this one
    for s in np.unique(seg):                       # a few subruns per job
        m = seg == s
        count[m] = np.cumsum(reached[m])
    if freq > 0:                                   # the count restarts at every pass: a pass at each multiple
        out |= reached & (count % freq == 0)
    if first:
        firsts = reached & (count == 1)
        out |= firsts
    return out


def draw(events, salt):
    """Reproducible uniform draw per event number."""
    key = jax.random.PRNGKey(salt)
    return jax.vmap(lambda e: jax.random.uniform(jax.random.fold_in(key, e)))(events)


def check_draw_words():
    """draw_words reproduces draw's float64 value only with JAX's partitionable threefry (the default)."""
    if not jax.config.jax_threefry_partitionable or jax.config.jax_default_prng_impl != "threefry2x32":
        raise ValueError("float64 draws in 32-bit arithmetic need jax_threefry_partitionable and the threefry2x32 PRNG")


def draw_words(events, salt):
    """The two 32-bit threefry words behind draw's float64 value, computed with 32-bit types: with x64 on,
    jax.random.uniform takes the bits hi:lo (partitionable threefry, counts (0, 0) for one value) and returns
    ((hi:lo) >> 12) 2^-52. Returns (hi, lo) [E] uint32."""
    import jax.extend.random as jxr
    key = jax.random.PRNGKey(salt)
    zero = jnp.zeros(2, jnp.uint32)
    w = jax.vmap(lambda e: jxr.threefry_2x32(jax.random.fold_in(key, e), zero))(events)
    return w[:, 0], w[:, 1]


def thresholds64(f):
    """Host: pass probabilities f (float64, clipped to [0, 1]; NaN as 0, since u < NaN is false) as T = ceil(f 2^52)
    in uint32 words (hi, lo): a float64 draw m 2^-52 is below f exactly when m < T."""
    f = np.asarray(f, np.float64)
    t = np.ceil(np.ldexp(np.clip(np.where(np.isnan(f), 0.0, f), 0.0, 1.0), 52)).astype(np.uint64)
    return (t >> np.uint64(32)).astype(np.uint32), (t & np.uint64(0xFFFFFFFF)).astype(np.uint32)


def below64(hi, lo, t_hi, t_lo):
    """The float64 draw of words (hi, lo) below the threshold words (t_hi, t_lo) (thresholds64), in uint32: the
    52-bit mantissa m = (hi:lo) >> 12 as m_hi (20 bits) : m_lo (32 bits), compared in that order."""
    m_hi = hi >> np.uint32(12)
    m_lo = (hi << np.uint32(20)) | (lo >> np.uint32(12))
    t_hi, t_lo = jnp.asarray(t_hi, jnp.uint32), jnp.asarray(t_lo, jnp.uint32)
    return (m_hi < t_hi) | ((m_hi == t_hi) & (m_lo < t_lo))


def edges_up32(e):
    """Host: float64 bin edges as the smallest float32 at or above each, so a float32 x satisfies e32 <= x exactly
    when e <= x (searchsorted side="right" as in float64)."""
    e = np.asarray(e, np.float64)
    e32 = e.astype(np.float32)
    up = e32.astype(np.float64) < e
    e32[up] = np.nextafter(e32[up], np.float32(np.inf))
    return jnp.asarray(e32)


# (helicity, fit direction) -> fit particle: a positive-helicity helix is a downstream e- or an upstream e+
PARTICLE = {(1.0, "downstream"): 11, (-1.0, "downstream"): -11, (1.0, "upstream"): -11, (-1.0, "upstream"): 11}


def kalseed_pass(h, cfg, helix_mask_mom, eff, events, salt):
    """Response layer for KalSeedFilter: each cut set (fit particle, direction) on the helix quantities of the
    helices that hypothesis describes, times a per-path pass probability `eff` drawn per event."""
    check_ks(cfg)                                # the chain skips such paths when it plans (paths.check)
    check_ks_response(cfg)
    out = jnp.zeros(h["ok"].shape, bool)
    for c in cfg["KalSeedCuts"]:
        dirn = c["fitdirection"]
        hels = [hel for (hel, d), part in PARTICLE.items() if d == dirn and part == int(c["fitparticle"])]
        if not hels:
            continue
        sign = 1.0 if dirn == "downstream" else -1.0
        ok = h["ok"] & (h["helicity"] == hels[0]) & (h["p"] >= helix_mask_mom)
        ok &= (h["p"] > float(c["minMomentum"])) & (h["p"] < float(c["maxMomentum"]))
        td = sign * h["tandip"]
        ok &= (td > float(c["minTanDip"])) & (td < float(c["maxTanDip"]))
        ok &= (h["d0"] > float(c["minD0"])) & (h["d0"] < float(c["maxD0"]))
        ok &= h["nsh"] >= int(c["minNStrawHits"])
        out = out | ok
    hit = jnp.any(out, axis=1)
    return hit & (draw(events, salt) < eff) if eff < 1.0 else hit     # a uniform draw in [0, 1) is always < 1


def ipa_prescale(n_calls, fcent, par):
    """HelixFilter::evalIPAPresc and the `_nevt % prescaler` test (host; n_calls counts filter invocations)."""
    presc = np.trunc(par["amplitude"] - (par["amplitude"] - 1) * np.sin(par["frequency"] * fcent + par["phase"])).astype(np.int64)
    return (n_calls[:, None] % np.maximum(presc, 1)) == 0
