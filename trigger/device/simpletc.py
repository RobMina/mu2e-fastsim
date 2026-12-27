"""SimpleTimeCluster (CosmicReco) of Offline v13_52_00 (SimJob MDC2025bj) on the device, for the cosmic-seed trigger
paths (cst_*).

The stock module sorts the event's ComboHits by time and walks them once; since Offline#2211 the walk continues after
the last hit of each cluster, so clusters share no hit, and a cluster also needs minNGoodStrawHits straw hits whose
flags have all of HitNonNoiseSelectionBits. At the settings the trigger uses (useTimeStep true, useTimeWindow false,
TestFlag false, no non-noise bits, minNPanels <= 1, one panel/plane off) the walk reduces to:

- a run is a maximal sequence of time-sorted hits whose consecutive gaps are <= TimeStep;
- a run is a cluster when its time span is <= TimeWindow and its straw-hit count (the sum of nStrawHits) is
  >= minNStrawHits and >= minNGoodStrawHits (with no non-noise bits every hit counts as non-noise).

Every cluster's nStrawHits is its straw-hit count, which is all a TimeClusterFilter without plane cuts reads. Runs
need no loop: start flags, a cumulative maximum for the run start, and cumulative sums for the counts. The runs and
their counts do not depend on the order of hits with equal times.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .exact import strict
from .hits import take_in


def settings(m):
    """SimpleTimeCluster module settings -> kernel scalars; raises for settings the device does not reduce."""
    bad = []
    if m.get("TestFlag", False):
        bad.append("TestFlag true")
    if not m.get("useTimeStep", False) or m.get("useTimeWindow", False):
        bad.append("useTimeStep false or useTimeWindow true")
    if m.get("UseOnlyOnePanel", False) or m.get("UseOnlyOnePlane", False):
        bad.append("UseOnlyOnePanel/Plane")
    if m.get("HitNonNoiseSelectionBits", []):
        bad.append("HitNonNoiseSelectionBits")
    if int(m.get("minNPanels", 0)) > 1:
        bad.append("minNPanels > 1")
    if "maxNStrawHits" in m:
        bad.append("maxNStrawHits")
    if bad:
        raise ValueError("device SimpleTimeCluster does not support " + ", ".join(bad))
    return {"tstep": float(m["TimeStep"]), "twin": float(m["TimeWindow"]), "minnsh": int(m["minNStrawHits"]),
            "minngood": int(m.get("minNGoodStrawHits", 1))}             # the fhicl default


def clusters(ph, s):
    """Panel ComboHits [E, H] -> time clusters [E, H] ({"valid", "nsh"}), each in the slot of its run's last hit in
    time order. The gaps and spans are float64 in both chain precisions, as stock's double (exact.strict: x64 is off
    in the float32 chain)."""
    with strict(ph["ncombo"]):
        out = _clusters(ph, s)
    return {"valid": out["valid"], "nsh": out["nsh"].astype(ph["ncombo"].dtype)}


def _clusters(ph, s):
    v = ph["valid"]
    E, H = v.shape
    order = jnp.argsort(jnp.where(v, ph["time"], jnp.inf), axis=1, stable=True)
    t = take_in(ph["time"], order).astype(jnp.float64)   # float times: exact differences in x64 (argsort: in bounds)
    vs = take_in(v, order)
    n = jnp.where(vs, take_in(ph["ncombo"], order), 0)
    jpos = jnp.broadcast_to(jnp.arange(H)[None, :], (E, H))
    gap = jnp.concatenate([jnp.full((E, 1), jnp.inf, t.dtype), t[:, 1:] - t[:, :-1]], axis=1)
    start = vs & (gap > s["tstep"])
    nxt_start = jnp.concatenate([start[:, 1:] | ~vs[:, 1:], jnp.ones((E, 1), bool)], axis=1)
    end = vs & nxt_start
    rs = jax.lax.cummax(jnp.where(start, jpos, 0), axis=1)
    cs = jnp.cumsum(n, axis=1)
    count = cs - take_in(cs - n, rs)                                          # rs: a cummax of positions, in [0, H)
    span = t - take_in(t, rs)
    ok = end & (span <= s["twin"]) & (count >= s["minnsh"]) & (count >= s["minngood"])
    return {"valid": ok, "nsh": count}
