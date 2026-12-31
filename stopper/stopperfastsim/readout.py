"""W11 S6 delayed module pulse through a stock CRV readout (P3 step C): the counters' energy-deposit steps of decay
electrons (S3a segments) and of Geant4 muon-capture products (g4mucap steps=1), in one table for the stock response.

Step table (STEP_COLS), one row per step in a counter bar of the tag rule, in the stack frame (u: along the bars,
v: across them, w: through the layers; mm, ns, MeV, MeV/c):
  stop      the decay row (electrons) or Geant4 event (captures) the step belongs to
  box, bar  the counter box (stack.boxes() index) and its bar (bars of rule.bar_width_mm across v, as tag._counters)
  x0 y0 z0 x1 y1 z1   start and end point (u, v, w)
  t0 t1     start and end time, relative to the decay or capture (the readout adds the event's own time)
  px0 py0 pz0  start momentum; p1 end momentum magnitude; len step length
  edep      deposited energy; pdg the depositing particle

Decay electrons: each segment of S3a's transport in a counter box carries the box's continuous deposit shared by the
segments' own losses (as tag.electron_counter_deposits, so per (stop, counter) the steps sum to its edep exactly), and
each delta ray made in a counter box is a zero-length step at its birth point. Approximations (approximations.py,
"stock_readout_steps"): times from the path length at the segment's start kinetic energy (no time of flight inside a
segment); deltas carry the parent segment's time and direction; the stopping muon's own steps are not included."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mu2efastsim import eloss

from . import tag as T

STEP_COLS = ["stop", "box", "bar", "x0", "y0", "z0", "x1", "y1", "z1", "t0", "t1", "px0", "py0", "pz0", "p1",
             "len", "edep", "pdg"]
C_MM_PER_NS = 299.792458


def bars(sw, rule, box, v):
    """Bar index across v (0 without bars) of points with stack-frame coordinate v in counter boxes `box`."""
    box = np.asarray(box, np.int64)
    if rule.bar_width_mm is None:
        return np.zeros(len(box), np.int64)
    lo, hi = sw.lo_box[box, 1], sw.hi_box[box, 1]
    nbar = np.maximum(np.ceil((hi - lo) / rule.bar_width_mm - 1e-9).astype(np.int64), 1)
    return np.clip(np.floor((np.asarray(v, float) - lo) / rule.bar_width_mm).astype(np.int64), 0, nbar - 1)


def _momentum(T, m):
    T = np.asarray(T, float)
    return np.sqrt(np.maximum(T * (T + 2.0 * m), 0.0))


def electron_steps(sw, rule, result, stop, pdg, locate=None):
    """Counter steps of the decay electrons of one leave_stopper(..., segments=True) call. `stop`: the decay row of
    each transported track (electrons["stop"], in track order); `pdg`: its pdg (electrons["pdg"]); `locate` places
    the deltas (default the stack's; give electrons.ElectronWorld.world.locate as tag.electron_counter_deposits).
    Returns a DataFrame of STEP_COLS (times from the decay)."""
    locate = sw.stack.locate if locate is None else locate
    stop = np.asarray(stop, np.int64)
    pdg = np.asarray(pdg, np.int64)
    counter = np.isin(sw.box_role, np.array(rule.roles, object))
    tr, a, b, T0 = result.segments
    tr = np.asarray(tr, np.int64)
    if not len(tr):
        return pd.DataFrame(columns=STEP_COLS)
    a, b, T0 = np.asarray(a, float), np.asarray(b, float), np.asarray(T0, float)
    same = np.r_[tr[1:] == tr[:-1], False]                      # segments are in order per track
    T1 = np.where(same, np.r_[T0[1:], 0.0], np.asarray(result.T, float)[tr])
    length = np.linalg.norm(b - a, axis=1)
    beta = _momentum(T0, eloss.ME) / np.maximum(T0 + eloss.ME, 1e-12)
    dt = length / (np.maximum(beta, 1e-6) * C_MM_PER_NS)
    first = np.r_[True, tr[1:] != tr[:-1]]
    csum = np.cumsum(dt)
    start = np.repeat(csum[first] - dt[first], np.diff(np.r_[np.flatnonzero(first), len(tr)]))
    t0 = csum - dt - start
    w = np.maximum(T0 - T1 - T._secondaries_per_segment(result, tr, a, b), 0.0)
    mid = 0.5 * (a + b)
    box = sw.stack.locate(mid)
    parts = []
    for piece, dep in result.edep.items():
        dep = np.asarray(dep, float)
        trk = np.flatnonzero(dep > 0)
        if not counter[piece] or not len(trk):
            continue
        k = np.flatnonzero((box == piece) & np.isin(tr, trk))
        tot = pd.Series(w[k]).groupby(tr[k]).transform("sum").to_numpy(float)
        cnt = pd.Series(w[k]).groupby(tr[k]).transform("size").to_numpy(float)
        share = np.where(tot > 0, w[k] / np.where(tot > 0, tot, 1.0), 1.0 / np.maximum(cnt, 1))
        parts.append(_segment_rows(sw, rule, k, piece, a, b, T0, T1, t0, dt, length, dep[tr[k]] * share,
                                   stop[tr[k]], pdg[tr[k]]))
        bare = np.setdiff1d(trk, tr[k])                         # no segment midpoint in the box: a point at its centre
        if len(bare):
            c = 0.5 * (sw.lo_box[piece] + sw.hi_box[piece])
            parts.append(_point_rows(sw, rule, np.full(len(bare), piece), np.tile(c, (len(bare), 1)),
                                     np.zeros(len(bare)), np.zeros((len(bare), 3)), dep[bare], stop[bare],
                                     pdg[bare]))
    dl = result.deltas
    if len(dl.track):
        pos = np.asarray(dl.position, float)
        where = np.asarray(locate(pos))
        keep = where >= 0
        keep[keep] = counter[where[keep]]
        if keep.any():
            dtr = np.asarray(dl.track, np.int64)[keep]
            # the parent's nearest segment start: its time and direction
            seg = _nearest_segment(tr, a, b, dtr, pos[keep])
            u = (b[seg] - a[seg]) / np.maximum(length[seg], 1e-12)[:, None]
            e = np.asarray(dl.energy, float)[keep]
            parts.append(_point_rows(sw, rule, where[keep], sw.stack.local(pos[keep]), t0[seg],
                                     sw.stack.local(np.zeros((len(u), 3)), u)[1] * _momentum(e, eloss.ME)[:, None],
                                     e, stop[dtr], np.full(len(dtr), 11)))
    if not parts:
        return pd.DataFrame(columns=STEP_COLS)
    out = pd.concat(parts, ignore_index=True)[STEP_COLS]
    return out[out["edep"].to_numpy(float) > 0].reset_index(drop=True)


def _segment_rows(sw, rule, k, piece, a, b, T0, T1, t0, dt, length, edep, stop, pdg):
    xa, ua = sw.stack.local(a[k], (b[k] - a[k]) / np.maximum(length[k], 1e-12)[:, None])
    xb = sw.stack.local(b[k])
    p0 = _momentum(T0[k], eloss.ME)
    v = 0.5 * (xa[:, 1] + xb[:, 1])
    return pd.DataFrame({"stop": stop, "box": piece, "bar": bars(sw, rule, np.full(len(k), piece), v),
                         "x0": xa[:, 0], "y0": xa[:, 1], "z0": xa[:, 2], "x1": xb[:, 0], "y1": xb[:, 1],
                         "z1": xb[:, 2], "t0": t0[k], "t1": t0[k] + dt[k], "px0": ua[:, 0] * p0,
                         "py0": ua[:, 1] * p0, "pz0": ua[:, 2] * p0, "p1": _momentum(T1[k], eloss.ME),
                         "len": length[k], "edep": edep, "pdg": pdg})


def _point_rows(sw, rule, box, xl, t, p, edep, stop, pdg):
    box = np.asarray(box, np.int64)
    return pd.DataFrame({"stop": stop, "box": box, "bar": bars(sw, rule, box, xl[:, 1]),
                         "x0": xl[:, 0], "y0": xl[:, 1], "z0": xl[:, 2], "x1": xl[:, 0], "y1": xl[:, 1],
                         "z1": xl[:, 2], "t0": t, "t1": t, "px0": p[:, 0], "py0": p[:, 1], "pz0": p[:, 2],
                         "p1": np.linalg.norm(p, axis=1), "len": 0.0, "edep": edep, "pdg": pdg})


def _nearest_segment(tr, a, b, track, pos):
    """Index of the segment of `track` nearest to each point `pos` (tracks without a segment: their first index 0)."""
    out = np.zeros(len(track), np.int64)
    order = np.argsort(tr, kind="stable")
    lo = np.searchsorted(tr[order], track, "left")
    hi = np.searchsorted(tr[order], track, "right")
    for i in np.flatnonzero(hi > lo):
        c = order[lo[i]:hi[i]]
        d = b[c] - a[c]
        dd = np.einsum("ij,ij->i", d, d)
        q = np.clip(np.einsum("ij,ij->i", pos[i] - a[c], d) / np.where(dd > 0, dd, 1.0), 0.0, 1.0)
        out[i] = c[np.argmin(np.linalg.norm(a[c] + q[:, None] * d - pos[i], axis=1))]
    return out


def g4_steps(path, sw, rule, events):
    """Counter steps of Geant4 capture products from g4mucap's BASE_steps.csv (steps=1). `events`: read_g4's events
    (event, kind, t_cap, ...); only capture events are kept and times are made relative to t_cap. `stop` is the
    Geant4 event number. Returns a DataFrame of STEP_COLS (edep raw; the quenched edep_q kept as an extra column)."""
    s = pd.read_csv(path)
    ev = events.set_index("event")
    s = s[s["event"].isin(ev.index[ev["kind"].to_numpy() == 1])].reset_index(drop=True)
    tcap = ev.loc[s["event"], "t_cap"].to_numpy(float)
    counter = np.isin(sw.box_role, np.array(rule.roles, object))
    box = s["box"].to_numpy(np.int64)
    if len(box) and not counter[box].all():
        raise ValueError("g4mucap steps outside the rule's counter boxes")
    out = pd.DataFrame({"stop": s["event"].to_numpy(np.int64), "box": box,
                        "bar": bars(sw, rule, box, 0.5 * (s["y0"].to_numpy(float) + s["y1"].to_numpy(float)))})
    for c in ("x0", "y0", "z0", "x1", "y1", "z1", "p1", "len", "edep", "edep_q", "pdg"):
        out[c] = s[c].to_numpy()
    for c in ("px", "py", "pz"):                               # g4mucap names the start momentum px py pz
        out[c + "0"] = s[c].to_numpy()
    out["t0"] = s["t0"].to_numpy(float) - tcap
    out["t1"] = s["t1"].to_numpy(float) - tcap
    return out[STEP_COLS + ["edep_q"]]
