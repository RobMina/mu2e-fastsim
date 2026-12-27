"""W11 stage S7: the golden-event selection, per event, from the stop tag (S6), the tracker lines (S4) and the calo
clusters.

Cuts, cumulative in this order (an event is golden at most once):

  G1 tag       the event has a tagged stop; t_tag = the earliest tagged stop's coincidence time (S6)
  G2 track     at least one F2 line with goodfit
  G3 delayed   such a line's time at the stopper is in [t_tag + lo, t_tag + hi] (DELAYED_NS)
  G4 pointing  that same line, extended both ways, crosses the stopper's envelope padded by pad_mm on every side
  G5 calo      a calo cluster with E > E_CALO_MEV and its time in the same delayed window (no match to the line's time)

The line's time at the stopper: the fit's time where the line passes closest to the detector origin (the tracker
centre, where the hits are), less the distance from there to the middle of its chord through the padded envelope (to
the point of closest approach to the envelope's centre for a line that misses it) at c. The F2 line runs along
(a1, -1, b1) in the detector frame (trkfastsim.geometry.to_mu2e takes it to the Mu2e frame of the stack) with its
time growing downward, as for a cosmic; a decay electron always moves away from the stopper, whichever way it goes,
so the time is taken back along the line from the hits rather than with the fit's own time direction.

Times: S4 moved each event's clock to t - t_ref + offset; `t_ref` and `offset_ns` undo that for the line times. Calo
cluster times are on the event's own clock (the CRY clock of S0-S3). Accidentals are not modelled: golden counts are
signal only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mu2efastsim.tables import KEY

from .tracker_reco import DELAYED_NS

C_MM_NS = 299.792458
PAD_MM = 50.0               # G4: the stopper envelope padded by this on every side
E_CALO_MEV = 10.0           # G5: cluster energy above this
CUTS = ("g1_tag", "g2_track", "g3_delayed", "g4_pointing", "g5_calo")


def box_chord(p, u, lo, hi):
    """Line x = p + s u (u unit) against the box [lo, hi]: (crosses [n] bool, s_in [n], s_out [n]) by the slab test
    (the whole line, s of either sign)."""
    p, u = np.asarray(p, float), np.asarray(u, float)
    s_in = np.full(len(p), -np.inf)
    s_out = np.full(len(p), np.inf)
    for k in range(3):
        par = np.abs(u[:, k]) < 1e-15
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (lo[k] - p[:, k]) / u[:, k]
            b = (hi[k] - p[:, k]) / u[:, k]
        inside = (p[:, k] >= lo[k]) & (p[:, k] <= hi[k])
        e_in = np.where(par, np.where(inside, -np.inf, np.inf), np.minimum(a, b))     # parallel and outside: empty
        e_out = np.where(par, np.where(inside, np.inf, -np.inf), np.maximum(a, b))
        s_in = np.maximum(s_in, e_in)
        s_out = np.minimum(s_out, e_out)
    return s_in <= s_out, s_in, s_out


def line_at_stopper(tracks, stack, pad_mm=PAD_MM, origin=None):
    """Per line of `tracks` (S4 track_frame rows): (crosses the padded envelope [n] bool, time at the stopper [n] on
    the tracks' clock)."""
    from trkfastsim import geometry as TG
    n = len(tracks)
    if not n:
        return np.zeros(0, bool), np.zeros(0)
    a0, b0, a1, b1, t0 = (tracks[k].to_numpy(float) for k in ("a0", "b0", "a1", "b1", "t0"))
    p = np.stack([a0, np.zeros(n), b0], 1)
    d = np.stack([a1, -np.ones(n), b1], 1)
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    s_hits = -np.einsum("ij,ij->i", p, u)                   # closest approach to the detector origin (tracker centre)
    t_hits = t0 + s_hits / C_MM_NS                          # the fit's time there
    p = TG.to_mu2e(p) if origin is None else TG.to_mu2e(p, origin)
    pl, ul = stack.local(p, u)
    lo, hi = stack.envelope()
    cross, s_in, s_out = box_chord(pl, ul, lo - pad_mm, hi + pad_mm)
    s_poca = -np.einsum("ij,ij->i", pl, ul)                 # closest approach to the envelope centre (local origin)
    with np.errstate(invalid="ignore"):                    # misses: -inf + inf, replaced by s_poca
        s = np.where(cross, 0.5 * (s_in + s_out), s_poca)
    return cross, t_hits - np.abs(s - s_hits) / C_MM_NS


def select(stops, tracks, clusters, stack, t_ref=None, offset_ns=0.0, pad_mm=PAD_MM, window_ns=DELAYED_NS,
           e_calo_mev=E_CALO_MEV, origin=None):
    """S7 per event of `stops` (S2 stops with S6's tag columns, tag.tag_stops). tracks: S4 track_frame rows (or None);
    t_ref / offset_ns: the S4 clock shift of those rows (t_ref DataFrame KEY + t_ref; None = no shift). clusters:
    DataFrame KEY + e_mev + t (event clock), or None when no calo was run (then g5_calo and golden are NA).
    Returns one row per event: KEY, t_tag, CUTS (cumulative), golden, and, not cumulative, pointing_track (a good
    line crossing the padded envelope, at any time) and calo (G1 + a cluster in the window, with or without a line)."""
    lo_w, hi_w = float(window_ns[0]), float(window_ns[1])
    cols = KEY + ["t_tag", *CUTS, "golden", "pointing_track", "calo"]
    if not len(stops):
        return pd.DataFrame(columns=cols)
    ev = stops[KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True)
    tagged = stops["tagged"].eq(True).to_numpy() & np.isfinite(stops["t_tag"].to_numpy(float))
    tt = stops.loc[tagged, KEY + ["t_tag"]].groupby(KEY, as_index=False)["t_tag"].min()
    out = ev.merge(tt, on=KEY, how="left")
    out["g1_tag"] = np.isfinite(out["t_tag"].to_numpy(float))

    g2 = g3 = g4 = pt = np.zeros(len(out), bool)
    if tracks is not None and len(tracks):
        tr = tracks[tracks["goodfit"].astype(bool)].reset_index(drop=True)
        if len(tr):
            cross, t_st = line_at_stopper(tr, stack, pad_mm, origin)
            if t_ref is not None:
                m = tr[KEY].merge(t_ref[KEY + ["t_ref"]].drop_duplicates(KEY), on=KEY, how="left")
                if m.t_ref.isna().any():
                    raise ValueError("a track's event has no t_ref")
                t_st = t_st - float(offset_ns) + m.t_ref.to_numpy(float)
            j = tr[KEY].merge(out[KEY + ["t_tag"]], on=KEY, how="left")
            dt = t_st - j["t_tag"].to_numpy(float)
            delayed = (dt >= lo_w) & (dt <= hi_w)
            per = tr[KEY].assign(g2=True, g3=delayed, g4=delayed & cross, pt=cross)
            per = per.groupby(KEY, as_index=False)[["g2", "g3", "g4", "pt"]].any()
            per = out[KEY].merge(per, on=KEY, how="left")
            g2, g3, g4, pt = (per[k].eq(True).to_numpy() for k in ("g2", "g3", "g4", "pt"))
    out["g2_track"] = out["g1_tag"].to_numpy() & g2
    out["g3_delayed"] = out["g2_track"].to_numpy() & g3
    out["g4_pointing"] = out["g3_delayed"].to_numpy() & g4
    out["pointing_track"] = pt

    return calo_cuts(out, clusters, window_ns, e_calo_mev)[cols]


def calo_cuts(out, clusters, window_ns=DELAYED_NS, e_calo_mev=E_CALO_MEV):
    """G5 on S7 rows `out` (KEY, t_tag, g1_tag, g4_pointing): sets g5_calo, golden and calo (NA when clusters is
    None) and returns `out`. A cluster above `e_calo_mev` in [t_tag + window_ns[0], t_tag + window_ns[1]] (event
    clock) counts. select uses it, and chain.redo_calo uses it on saved entrants."""
    lo_w, hi_w = float(window_ns[0]), float(window_ns[1])
    if clusters is None:
        out["g5_calo"] = pd.array([pd.NA] * len(out), dtype="boolean")
        out["golden"] = pd.array([pd.NA] * len(out), dtype="boolean")
        out["calo"] = pd.array([pd.NA] * len(out), dtype="boolean")
        return out
    c = clusters[clusters["e_mev"].to_numpy(float) > e_calo_mev]
    calo = np.zeros(len(out), bool)
    if len(c):
        j = c[KEY + ["t"]].merge(out[KEY + ["t_tag"]], on=KEY, how="inner")
        dt = j["t"].to_numpy(float) - j["t_tag"].to_numpy(float)
        ok = j.loc[(dt >= lo_w) & (dt <= hi_w), KEY].drop_duplicates().assign(ok=True)
        calo = out[KEY].merge(ok, on=KEY, how="left")["ok"].eq(True).to_numpy()
    out["g5_calo"] = pd.array(out["g4_pointing"].to_numpy() & calo, dtype="boolean")
    out["golden"] = out["g5_calo"]
    out["calo"] = pd.array(out["g1_tag"].to_numpy() & calo, dtype="boolean")
    return out

