"""W8 approximation switches (trigger/approximations.py declares them): module settings that the chain reads when it
is traced, so they are set before the first compile (bench.step keywords, run decide --approx).

- tc_median: timecluster.MEDIAN, "p2" (stock: boost's weighted P^2) or "exact" (the lower weighted median by a sort).
- mva: mva.LEVEL, the time-cluster MVA (TimeClusterFinder's refinement and recovery): "stock" (MVATools::evalMVA's
  sequential float sums and glibc's expf), "fast" (float32 matmuls at full precision, jnp.exp), "tf32" (the same with
  TF32 matmul inputs on GPUs that have it), "bf16" (bfloat16 matmul inputs, float32 sums).
- strict_float: "f64" (stock: the double steps that timecluster.py and helix.py take in their own F64 in float64, in
  either precision) or "f32" (timecluster.F64 and helix.F64 set to float32; the time clusters' running t0 / t0err
  updates go through mpr._d and stay float64).
- tc_slots: "64x16" (stock capacity: timecluster.NCAND candidate bins and NPEAK peak slots per event), "32x12" (above
  the development dumps' largest event: 25 candidates, 10 peaks) or "16x8" (below it: overflow is flagged and counted).
- tc_loops: timecluster.LOOPS, the per-cluster prefilter, refinement and recovery loops: "stock" (one hit removed or
  added per iteration, the cluster updated in between), "bulk" (every offending hit at once per iteration, until an
  iteration changes nothing) or "once" (one bulk iteration each).
- tc_sums: timecluster.SUMS, clusterMean's weighted sums: "stock" (float sums in hit order, one hit per loop step) or
  "tree" (one reduction per sum, no loop: the sums' rounding changes).
- helix_lstep: helix.LSTEP, the step of the compact helix fit's phi-z lambda scan: "stock" (fitFZStepLambda), "x2" or
  "x4" (twice or four times it: half or a quarter of the scan rows). The weighted line fit after the scan refines
  lambda, but the grid is coarser in 1/lambda by the step over lambda^2: small-|lambda| helices are the ones whose
  best row can sit off the coherence peak or unwrap wrongly. The exact-port finders keep their own scans.
- early_reject: EARLY_REJECT here, read by the bench (bench.step): events with fewer StrawDigis than a bound get every
  path false without running the chain, and tiered blocks whose events are all below it are not run. "off" (stock),
  "exact" (the smallest MinNHits of the time-cluster producers: such an event has no time cluster, so the same
  decisions; only when every path is a tpr / apr / disabled one) or a digi count ("16" ... "128", above the exact
  bound: events that would pass are rejected).
- x64: X64 here, read when the chain is built (Chain x64=; run decide; the bench's TRIGGER_DEVICE_X64, which must
  agree with the level): the float64 chain with x64 on in every stage ("all", stock) or traced as the float32 chain
  with the response draws as the float64 chain's in 32-bit arithmetic ("paths"; float64 one-call path only).
"""
from __future__ import annotations

import jax.numpy as jnp

from . import helix, mva, timecluster

LEVELS = {"tc_median": ("p2", "exact"), "mva": ("stock", "fast", "tf32", "bf16"), "strict_float": ("f64", "f32"),
          "tc_slots": ("64x16", "32x12", "16x8"), "tc_loops": ("stock", "bulk", "once"), "tc_sums": ("stock", "tree"),
          "helix_lstep": ("stock", "x2", "x4"),
          "early_reject": ("off", "exact", "16", "24", "32", "48", "64", "96", "128"), "x64": ("all", "paths")}
DEFAULTS = {"tc_median": "p2", "mva": "stock", "strict_float": "f64", "tc_slots": "64x16", "tc_loops": "stock",
            "tc_sums": "stock", "helix_lstep": "stock", "early_reject": "off", "x64": "all"}
LSTEPS = {"stock": 1, "x2": 2, "x4": 4}
EARLY_REJECT = "off"
X64 = "all"


def current():
    """The levels the chain would be traced with now."""
    return {"tc_median": timecluster.MEDIAN, "mva": mva.LEVEL,
            "strict_float": "f32" if timecluster.F64 == jnp.float32 else "f64",
            "tc_slots": f"{timecluster.NCAND}x{timecluster.NPEAK}", "tc_loops": timecluster.LOOPS,
            "tc_sums": timecluster.SUMS, "helix_lstep": {v: k for k, v in LSTEPS.items()}[helix._lstep()],
            "early_reject": EARLY_REJECT, "x64": X64}


def check(levels):
    """Raise on an unknown approximation or level."""
    for k, v in levels.items():
        if k not in LEVELS:
            raise ValueError(f"unknown W8 approximation {k!r} (known: {', '.join(LEVELS)})")
        if v not in LEVELS[k]:
            raise ValueError(f"{k} must be one of {', '.join(LEVELS[k])}, not {v!r}")


def apply(**levels):
    """Set the module settings of the given levels (the others stay)."""
    check(levels)
    if "tc_median" in levels:
        timecluster.MEDIAN = levels["tc_median"]
    if "mva" in levels:
        mva.LEVEL = levels["mva"]
    if "strict_float" in levels:
        f = jnp.float32 if levels["strict_float"] == "f32" else jnp.float64
        timecluster.F64 = helix.F64 = f
    if "tc_slots" in levels:
        ncand, npeak = (int(x) for x in levels["tc_slots"].split("x"))
        timecluster.NCAND, timecluster.NPEAK, timecluster.NTC = ncand, npeak, npeak
    if "tc_loops" in levels:
        timecluster.LOOPS = levels["tc_loops"]
    if "tc_sums" in levels:
        timecluster.SUMS = levels["tc_sums"]
    if "helix_lstep" in levels:
        helix.LSTEP = LSTEPS[levels["helix_lstep"]]
    global EARLY_REJECT, X64
    if "early_reject" in levels:
        EARLY_REJECT = levels["early_reject"]
    if "x64" in levels:
        X64 = levels["x64"]
