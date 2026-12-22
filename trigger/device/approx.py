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
"""
from __future__ import annotations

import jax.numpy as jnp

from . import helix, mva, timecluster

LEVELS = {"tc_median": ("p2", "exact"), "mva": ("stock", "fast", "tf32", "bf16"), "strict_float": ("f64", "f32"),
          "tc_slots": ("64x16", "32x12", "16x8"), "tc_loops": ("stock", "bulk", "once")}
DEFAULTS = {"tc_median": "p2", "mva": "stock", "strict_float": "f64", "tc_slots": "64x16", "tc_loops": "stock"}


def current():
    """The levels the chain would be traced with now."""
    return {"tc_median": timecluster.MEDIAN, "mva": mva.LEVEL,
            "strict_float": "f32" if timecluster.F64 == jnp.float32 else "f64",
            "tc_slots": f"{timecluster.NCAND}x{timecluster.NPEAK}", "tc_loops": timecluster.LOOPS}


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
