"""W11 stage S4: the decay electron's straw-gas steps (S3b) through the tracker digitiser and the off-spill line
reconstruction, as trkfastsim.kit.devchain runs them: fastdigi.digitize_steps (the conditions of the run reproduced,
off spill) -> hitreco.straw_hits -> SimpleTimeCluster -> LineFinder -> F2 KinematicLine fit (tracktable.from_f2_digis,
settings "mc", 4 iterations, every seed's fit kept with its goodfit flag).

Times: the digitiser's off-spill window starts at the event's own zero. The electron comes microseconds after the
muon, so the caller moves each event's clock to the time the readout would be triggered (shift_to_window: t - t_ref
+ offset); steps that then fall outside [0, eventWindowLength] are counted, not moved. The choice of t_ref and the
offset (the trigger the reproduced run used) is the caller's configuration.

The F2 fit is a straight line at a fixed 2 GeV/c with no material: a 10-50 MeV electron that scatters in the straws
is fit as a line all the same (its chi2 carries the scattering).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mu2efastsim.tables import KEY

PARAMS = ("a0", "b0", "a1", "b1", "t0")     # F2 line: through (a0, 0, b0), direction (a1, -1, b1), tracker frame


def event_keys(*frames):
    """Sorted unique (run, subrun, event) [n, 3] int64 over the KEY columns of the frames."""
    parts = [f[KEY].to_numpy(np.int64) for f in frames if f is not None and len(f)]
    if not parts:
        return np.zeros((0, 3), np.int64)
    k = np.unique(np.concatenate(parts), axis=0)
    return k[np.lexsort((k[:, 2], k[:, 1], k[:, 0]))]


def shift_to_window(steps, t_ref, offset_ns=0.0):
    """steps with t -> t - t_ref + offset_ns per event. t_ref: DataFrame with KEY and t_ref [ns]; every event of
    steps must have one."""
    if not len(steps):
        return steps.copy()
    m = steps[KEY].merge(t_ref[KEY + ["t_ref"]].drop_duplicates(KEY), on=KEY, how="left")
    if m.t_ref.isna().any():
        raise ValueError("an event of the steps has no t_ref")
    out = steps.copy()
    out["t"] = steps["t"].to_numpy() - m.t_ref.to_numpy() + offset_ns
    return out


def outside_window(steps, dc):
    """Mask of the steps outside the nominal off-spill window [0, dc.eventWindowLength] ns."""
    if getattr(dc, "onspill", False):
        raise ValueError("W11 reads the tracker off spill: on-spill digitiser conditions given")
    t = steps["t"].to_numpy() if len(steps) else np.zeros(0)
    return (t < 0) | (t > dc.eventWindowLength)


def reconstruct(steps, keys, dc, rc, drift, rng, backend="numpy", compact=True):
    """Digitise the steps of the events `keys` and reconstruct lines. Returns (track table of from_f2_digis, digis in
    hitreco.read_digis layout, digitiser stats); (None, None, stats) when there are no events. steps:
    fieldsteps.transport rows (fastdigi.STEP_COLS present)."""
    from trkfastsim.digi import fastdigi
    from trkfastsim.reco import tracktable
    if getattr(dc, "onspill", False):
        raise ValueError("W11 reads the tracker off spill: on-spill digitiser conditions given")
    keys = np.asarray(keys, np.int64).reshape(-1, 3)
    stats = {}
    if not len(keys):
        return None, None, stats
    s = steps[fastdigi.STEP_COLS] if len(steps) else steps.reindex(columns=fastdigi.STEP_COLS)
    _, digis, _ = fastdigi.digitize_steps(s, dc, rng, keys=keys, chunk=1000, stats=stats, backend=backend,
                                          compact=compact)
    d = fastdigi.digis_as_read(keys, digis, dc.nADCSamples)
    tb = tracktable.from_f2_digis(d, fastdigi.events_as_read(keys), rc, settings="mc", niter=4, all_fits=True,
                                  drift=drift)
    return tb, d, stats


def track_frame(tb, keys):
    """One row per fitted seed: KEY, the F2 parameters (PARAMS), KinematicLine (d0, phi0, z0, theta, t0_kl), chi2,
    ndof, goodfit."""
    from trkfastsim.reco import linefit
    keys = np.asarray(keys, np.int64).reshape(-1, 3)
    if tb is None:
        return pd.DataFrame(columns=KEY + list(PARAMS) + ["d0", "phi0", "z0", "theta", "t0_kl", "chi2", "ndof",
                                                          "goodfit"])
    ev = np.asarray(tb["ev"], np.int64)
    out = pd.DataFrame(keys[ev], columns=KEY)
    x = np.asarray(tb["x"])[:, :5]
    for i, k in enumerate(PARAMS):
        out[k] = x[:, i]
    kl = linefit.to_kinematic_line(x) if len(x) else {k: np.zeros(0) for k in ("d0", "phi0", "z0", "theta", "t0")}
    for k in ("d0", "phi0", "z0", "theta"):
        out[k] = kl[k]
    out["t0_kl"] = kl["t0"]
    out["chi2"], out["ndof"] = np.asarray(tb["chi2"]), np.asarray(tb["ndof"])
    out["goodfit"] = np.asarray(tb["goodfit"]).astype(bool)
    return out
