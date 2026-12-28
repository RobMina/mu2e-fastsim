"""W11 S6: the stop tag, applied to the box crossings that `stops.stops_in(..., record=True)` writes.

A muon is tagged when at least `min_hits` counters are lit within `window_ns` of each other and no veto counter is
lit (the tagger rule "two counters within 20 ns, the bottom counter dark" when the veto is "lowest": the counters
whose centres are the lowest in the stack, i.e. the ones a muon passing through the stack would leave by).

Counters are the stopper boxes with one of the rule's `roles`; with `bar_width_mm` a box is split into bars of that
width across its row (v), each bar a counter (a CRV module layer); a crossing's straight chord through the box
(from v_mm to v_out_mm) lights every bar it passes, its path shared by the extent in v. A counter is lit when the
muon's energy deposit in it is at least `threshold_mev`: the mean restricted loss (delta rays above TCUT_MEV leave the counter) over the
path at the |p| where the muon entered it, at most its kinetic energy there; in the box where the muon stops, all of
its kinetic energy. Light yield, attenuation, photo-statistics and the electronics are not modelled (the threshold is
on deposited energy). The rule is part of the stopper spec:

  "tag": {"roles": ["up1", ...], "threshold_mev": 0.5, "min_hits": 2, "window_ns": 20.0, "veto": "lowest" | null |
          ["role", ...], "bar_width_mm": null}
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mu2efastsim import eloss, materials
from mu2efastsim.tables import KEY

TCUT_MEV = 1.0          # delta rays above this leave a counter (range of a 1 MeV electron in plastic ~4 mm)
LOWEST_TOL_MM = 1.0     # counters whose centre is within this of the lowest counter centre form the bottom row


@dataclass(frozen=True)
class TagRule:
    roles: tuple
    threshold_mev: float
    min_hits: int = 2
    window_ns: float = 20.0
    veto: object = "lowest"          # "lowest", None, or a tuple of roles
    bar_width_mm: float | None = None

    def __post_init__(self):
        if not self.roles or self.threshold_mev <= 0 or self.min_hits < 1 or self.window_ns < 0:
            raise ValueError(f"bad tag rule {self}")
        if not (self.veto is None or self.veto == "lowest" or isinstance(self.veto, tuple)):
            raise ValueError(f"veto must be 'lowest', None or a tuple of roles, not {self.veto!r}")


def rule_from_spec(spec):
    """The TagRule of a stopper spec's "tag" block (KeyError when the spec has none)."""
    t = dict(spec["tag"])
    veto = t.get("veto", "lowest")
    return TagRule(roles=tuple(t["roles"]), threshold_mev=float(t["threshold_mev"]),
                   min_hits=int(t.get("min_hits", 2)), window_ns=float(t.get("window_ns", 20.0)),
                   veto=tuple(veto) if isinstance(veto, list) else veto,
                   bar_width_mm=(None if t.get("bar_width_mm") is None else float(t["bar_width_mm"])))


def deposits(sw, crossings, entered):
    """Energy deposit [MeV] of each crossing (see the module docstring); crossings and entered as stops_in writes."""
    if not len(crossings):
        return np.zeros(0)
    box = crossings.box.to_numpy()
    p = np.maximum(crossings.p_mev.to_numpy(), 1e-3)
    T = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    e = np.zeros(len(crossings))
    mats = sw.box_mat[box]
    for m in np.unique(mats):
        k = mats == m
        e[k] = eloss.dedx_restricted(materials.get(m), p[k], TCUT_MEV) * crossings.path_mm.to_numpy()[k]
    e = np.minimum(e, T)
    stop_box = crossings[KEY + ["mukey"]].merge(entered[KEY + ["mukey", "stop_box"]], on=KEY + ["mukey"],
                                                how="left").stop_box.to_numpy()
    here = stop_box == box
    if "ends" in crossings:                          # split into bars (split_bars): the stop is in the last piece,
        ends = crossings["ends"].to_numpy().astype(bool)     # which takes what the earlier pieces left of T
        xrow = crossings["xrow"].to_numpy()
        before = np.bincount(xrow[~ends], weights=e[~ends], minlength=int(xrow.max()) + 1)[xrow]
        here &= ends
        e[here] = np.maximum(T[here] - before[here], 0.0)
        return e
    e[here] = T[here]
    return e


def split_bars(sw, rule, crossings):
    """With bar segmentation and v_out_mm recorded: each crossing split into one row per bar its chord passes,
    in the order the track passes them, the path shared by the chord's extent in v (all of it to one bar when v does
    not change), v_mm set to that bar's centre, and `ends` True on the last piece (where the track leaves the box or
    stops). Crossings without v_out_mm, or a rule without bars, come back unchanged."""
    if rule.bar_width_mm is None or "v_out_mm" not in crossings or not len(crossings):
        return crossings
    w = float(rule.bar_width_mm)
    box = crossings.box.to_numpy()
    lo_v, hi_v = sw.lo_box[box, 1], sw.hi_box[box, 1]
    nbar = np.maximum(np.ceil((hi_v - lo_v) / w - 1e-9).astype(int), 1)
    v0 = np.clip(crossings.v_mm.to_numpy(float), lo_v, hi_v)
    v1 = np.clip(crossings.v_out_mm.to_numpy(float), lo_v, hi_v)
    b0 = np.clip(np.floor((v0 - lo_v) / w).astype(int), 0, nbar - 1)
    b1 = np.clip(np.floor((v1 - lo_v) / w).astype(int), 0, nbar - 1)
    n = np.abs(b1 - b0) + 1
    row = np.repeat(np.arange(len(box)), n)
    j = np.arange(len(row)) - np.repeat(np.cumsum(n) - n, n)
    step = np.sign(b1 - b0)[row]
    b = b0[row] + step * j
    edge_lo = lo_v[row] + b * w
    edge_hi = np.minimum(edge_lo + w, hi_v[row])
    a, c = np.minimum(v0, v1)[row], np.maximum(v0, v1)[row]
    dv = c - a
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(dv > 1e-9, (np.minimum(c, edge_hi) - np.maximum(a, edge_lo)) / dv, 1.0)
    out = crossings.iloc[row].reset_index(drop=True)
    out["path_mm"] = out.path_mm.to_numpy() * np.clip(frac, 0.0, 1.0)
    out["v_mm"] = 0.5 * (edge_lo + edge_hi)
    out["ends"] = j == n[row] - 1
    out["xrow"] = row
    return out


def _counters(sw, rule, crossings, nb=None):
    """(is_counter [c], counter id [c], centre height [c] in the Mu2e frame) per crossing. The id is box x nb + bar
    (nb default: the most bars among these crossings, so the ids are consistent within one call only)."""
    box = crossings.box.to_numpy()
    is_c = np.isin(sw.box_role[box], np.array(rule.roles, object))
    lo, hi = sw.lo_box[box], sw.hi_box[box]
    if rule.bar_width_mm is None:
        bar = np.zeros(len(box), int)
        vc = 0.5 * (lo[:, 1] + hi[:, 1])
    else:
        bar = np.floor((crossings.v_mm.to_numpy() - lo[:, 1]) / rule.bar_width_mm).astype(int)
        nbar = np.maximum(np.ceil((hi[:, 1] - lo[:, 1]) / rule.bar_width_mm - 1e-9).astype(int), 1)
        bar = np.clip(bar, 0, nbar - 1)
        vc = np.minimum(lo[:, 1] + (bar + 0.5) * rule.bar_width_mm, hi[:, 1])
    if nb is None:
        nb = int(bar.max()) + 1 if len(bar) else 1
    cid = box * nb + bar
    centre = np.c_[np.zeros(len(box)), vc, 0.5 * (lo[:, 2] + hi[:, 2])]
    height = sw.stack.to_global(centre)[:, 1] if len(box) else np.zeros(0)
    return is_c, cid, height


def _lowest_height(sw, rule):
    """Height of the lowest counter centre in the stack (bars included)."""
    keep = np.isin(sw.box_role, np.array(rule.roles, object))
    lo, hi = sw.lo_box[keep], sw.hi_box[keep]
    pts = []
    for a, b in zip(lo, hi):
        if rule.bar_width_mm is None:
            vs = [0.5 * (a[1] + b[1])]
        else:
            n = max(int(np.ceil((b[1] - a[1]) / rule.bar_width_mm - 1e-9)), 1)
            vs = [min(a[1] + (j + 0.5) * rule.bar_width_mm, b[1]) for j in range(n)]
        for v in vs:
            for u in (a[0], b[0]):                       # a tilted or yawed stack: either end of the counter
                pts.append((u, v, 0.5 * (a[2] + b[2])))
    return float(sw.stack.to_global(np.array(pts)).min(0)[1]) if pts else -np.inf


def tag(sw, rule, entered, crossings):
    """S6 per entered muon: entered + columns n_lit, n_window (most lit counters within window_ns), vetoed, tagged,
    t_tag [ns] (time of the earliest lit counter in the tagging window; NaN if not tagged)."""
    out = entered.reset_index(drop=True)            # row labels = positions (used below)
    out["n_lit"] = 0
    out["n_window"] = 0
    out["vetoed"] = False
    out["tagged"] = False
    out["t_tag"] = np.nan
    if not len(crossings) or not len(entered):
        return out
    crossings = split_bars(sw, rule, crossings)
    e = deposits(sw, crossings, entered)
    is_c, cid, height = _counters(sw, rule, crossings)
    lit = is_c & (e >= rule.threshold_mev)
    c = crossings.loc[lit, KEY + ["mukey", "t_ns", "box"]].copy()
    c["cid"] = cid[lit]
    c["height"] = height[lit]
    if not len(c):
        return out
    c = c.sort_values("t_ns", kind="stable").groupby(KEY + ["mukey", "cid"], sort=False).first().reset_index()
    key = out[KEY + ["mukey"]].reset_index()
    c = c.merge(key, on=KEY + ["mukey"], how="inner")      # 'index' = the muon's row in entered
    c = c.sort_values(["index", "t_ns"], kind="stable").reset_index(drop=True)
    g = c["index"].to_numpy()
    t = c.t_ns.to_numpy()
    rank = np.unique(g, return_inverse=True)[1]
    big = 10.0 * (np.ptp(t) + rule.window_ns + 1.0)
    ts = t + rank * big                                     # groups far apart: one sorted array, no group mixing
    n_in = np.searchsorted(ts, ts + rule.window_ns, side="right") - np.arange(len(ts))
    best = pd.DataFrame({"index": g, "n": n_in, "t": t}).sort_values(["index", "n", "t"], ascending=[True, False, True])
    best = best.groupby("index", sort=False).first()
    n_lit = pd.Series(g).value_counts()
    out.loc[n_lit.index, "n_lit"] = n_lit.to_numpy()
    out.loc[best.index, "n_window"] = best.n.to_numpy()
    if rule.veto == "lowest":
        v = c.height.to_numpy() <= _lowest_height(sw, rule) + LOWEST_TOL_MM
    elif rule.veto is None:
        v = np.zeros(len(c), bool)
    else:
        v = np.isin(sw.box_role[c.box.to_numpy()], np.array(rule.veto, object))
    vetoed = np.unique(g[v])
    out.loc[vetoed, "vetoed"] = True
    ok = (out.n_window.to_numpy() >= rule.min_hits) & ~out.vetoed.to_numpy()
    if "unfinished" in out:                  # stops_in: transport cut short at the step cap, its counters incomplete
        ok &= ~out["unfinished"].eq(True).to_numpy()
    out["tagged"] = ok
    tt = np.full(len(out), np.nan)
    tt[best.index.to_numpy()] = best.t.to_numpy()
    out["t_tag"] = np.where(ok, tt, np.nan)
    return out


def tag_stops(stops, tagged):
    """The stops table with the tag columns of its muons (tagged, n_window, vetoed, t_tag)."""
    cols = KEY + ["mukey", "tagged", "n_window", "vetoed", "t_tag"]
    return stops.merge(tagged[cols], on=KEY + ["mukey"], how="left")


def electron_counter_deposits(sw, rule, result, stop, locate=None):
    """Energy [MeV] each decay electron leaves in each counter of `rule` (see the module docstring), from
    hepsimkernels.estep.transport's result with segments (electrons.leave_stopper(..., segments=True)). The energy is
    S3a's own: each counter box's continuous deposit (result.edep) and the deltas made in it (located by `locate`,
    default the stack's; give electrons.ElectronWorld.world.locate to locate them as leave_stopper does), so summed
    over a role's counters it is leave_stopper's edep_<role>. Within a box the continuous deposit is shared among the
    bars by the track's steps there (each step's continuous loss to the bar holding its midpoint: its loss of kinetic
    energy less the photons, deltas and annihilation photons (less m_e each) it made, each secondary charged to the
    nearest step of its track). `stop`: the decay row of each transported track (leave_stopper's electrons["stop"],
    in track order). Returns DataFrame stop, cid (box x the most bars of a counter box of `rule` + bar: the same in
    every call for one stack and rule), role, edep: one row per electron and counter it left energy in."""
    cols = ["stop", "cid", "role", "edep"]
    stop = np.asarray(stop, np.int64)
    locate = sw.stack.locate if locate is None else locate
    counter = np.isin(sw.box_role, np.array(rule.roles, object))
    lo_v, hi_v = sw.lo_box[:, 1], sw.hi_box[:, 1]
    tr, a, b, T0 = result.segments
    tr = np.asarray(tr, np.int64)
    if len(tr):
        same = np.r_[tr[1:] == tr[:-1], False]              # segments are in order per track
        T_next = np.where(same, np.r_[np.asarray(T0, float)[1:], 0.0], np.asarray(result.T, float)[tr])
        a, b = np.asarray(a, float), np.asarray(b, float)
        mid = 0.5 * (a + b)
        w = np.asarray(T0, float) - T_next - _secondaries_per_segment(result, tr, a, b)
        seg = pd.DataFrame({"track": tr, "box": sw.stack.locate(mid), "v": sw.stack.local(mid)[:, 1],
                            "w": np.maximum(w, 0.0)})
        seg = seg[seg["box"].to_numpy() >= 0]
    else:
        seg = pd.DataFrame(columns=["track", "box", "v", "w"])
    parts = []
    for piece, dep in result.edep.items():
        dep = np.asarray(dep, float)
        trk = np.flatnonzero(dep > 0)
        if not counter[piece] or not len(trk):
            continue
        s = seg[(seg["box"].to_numpy() == piece) & np.isin(seg["track"].to_numpy(), trk)]
        tot = s.groupby("track")["w"].transform("sum").to_numpy(float)
        cnt = s.groupby("track")["w"].transform("size").to_numpy(float)
        share = np.where(tot > 0, s["w"].to_numpy(float) / np.where(tot > 0, tot, 1.0), 1.0 / np.maximum(cnt, 1))
        parts.append(pd.DataFrame({"track": s["track"].to_numpy(), "box": piece, "v": s["v"].to_numpy(float),
                                   "e": dep[s["track"].to_numpy()] * share}))
        bare = np.setdiff1d(trk, s["track"].to_numpy())     # no step midpoint in the box: its centre
        if len(bare):
            parts.append(pd.DataFrame({"track": bare, "box": piece, "v": 0.5 * (lo_v[piece] + hi_v[piece]),
                                       "e": dep[bare]}))
    dl = result.deltas
    if len(dl.track):
        where = np.asarray(locate(np.asarray(dl.position, float)))
        k = where >= 0
        k[k] = counter[where[k]]
        if k.any():
            pos = np.asarray(dl.position, float)[k]
            parts.append(pd.DataFrame({"track": np.asarray(dl.track, np.int64)[k], "box": where[k],
                                       "v": sw.stack.local(pos)[:, 1], "e": np.asarray(dl.energy, float)[k]}))
    if not parts:
        return pd.DataFrame(columns=cols)
    e = pd.concat(parts, ignore_index=True)
    e["v"] = np.clip(e["v"].to_numpy(float), lo_v[e["box"].to_numpy()], hi_v[e["box"].to_numpy()])
    _, cid, _ = _counters(sw, rule, e.rename(columns={"v": "v_mm"}), nb=_max_bars(sw, rule))
    d = pd.DataFrame({"stop": stop[e["track"].to_numpy(np.int64)], "cid": cid,
                      "role": sw.box_role[e["box"].to_numpy()], "edep": e["e"].to_numpy(float)})
    return d.groupby(["stop", "cid", "role"], as_index=False, sort=True)["edep"].sum()[cols]


def _max_bars(sw, rule):
    """The most bars of one counter box of `rule` (1 without bars)."""
    keep = np.isin(sw.box_role, np.array(rule.roles, object))
    if rule.bar_width_mm is None or not keep.any():
        return 1
    h = sw.hi_box[keep, 1] - sw.lo_box[keep, 1]
    return int(np.maximum(np.ceil(h / rule.bar_width_mm - 1e-9), 1).max())


def _secondaries_per_segment(result, tr, a, b):
    """Energy [MeV] of the secondaries each segment made (photons, deltas, annihilation photons less m_e each):
    each secondary goes to the segment of its track nearest to its position (0 for a track with no segment)."""
    out = np.zeros(len(tr))
    parts = []
    for name, less in (("photons", 0.0), ("deltas", 0.0), ("annihilation", eloss.ME)):
        sec = getattr(result, name, None)
        if sec is not None and len(sec.track):
            parts.append((np.asarray(sec.track, np.int64), np.asarray(sec.energy, float) - less,
                          np.asarray(sec.position, float)))
    if not parts or not len(tr):
        return out
    st = np.concatenate([p[0] for p in parts])
    se = np.concatenate([p[1] for p in parts])
    sp = np.concatenate([p[2] for p in parts])
    order = np.argsort(tr, kind="stable")                # segment rows grouped by track
    first = np.searchsorted(tr[order], st, "left")
    last = np.searchsorted(tr[order], st, "right")
    n = last - first
    has = n > 0
    if not has.any():
        return out
    rep = np.repeat(np.flatnonzero(has), n[has])           # one row per (secondary, segment of its track)
    cand = order[np.concatenate([np.arange(f, l) for f, l in zip(first[has], last[has])])]
    d = b[cand] - a[cand]
    dd = np.einsum("ij,ij->i", d, d)
    q = np.clip(np.einsum("ij,ij->i", sp[rep] - a[cand], d) / np.where(dd > 0, dd, 1.0), 0.0, 1.0)
    dist = np.linalg.norm(a[cand] + q[:, None] * d - sp[rep], axis=1)
    best = pd.DataFrame({"s": rep, "c": cand, "d": dist}).sort_values(["s", "d"], kind="stable").drop_duplicates("s")
    np.add.at(out, best["c"].to_numpy(), se[best["s"].to_numpy()])
    return out


def delayed_pulses(decays, deposits, rule):
    """The delayed module pulse per decay row (decays: S2 rows with t, decay_dt, tagged, t_tag; deposits:
    electron_counter_deposits, `stop` = row position in decays). Adds pulse_edep (largest deposit in one counter),
    pulse (pulse_edep >= threshold_mev), pulse_delay_ns (t + decay_dt - t_tag for a tagged stop with a pulse, NaN
    otherwise)."""
    out = decays.reset_index(drop=True).copy()
    e = np.zeros(len(out))
    if len(deposits):
        m = deposits.groupby("stop")["edep"].max()
        e[m.index.to_numpy(np.int64)] = m.to_numpy(float)
    out["pulse_edep"] = e
    out["pulse"] = e >= rule.threshold_mev
    tagged = pd.array(out["tagged"], dtype="boolean").fillna(False).to_numpy(bool)
    ok = out["pulse"].to_numpy() & tagged & np.isfinite(out["t_tag"].to_numpy(float))
    delay = out["t"].to_numpy(float) + out["decay_dt"].to_numpy(float) - out["t_tag"].to_numpy(float)
    out["pulse_delay_ns"] = np.where(ok, delay, np.nan)
    return out
