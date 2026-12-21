"""Per-SiPM observation rows of straight lines through the top CRV sectors: the data inputs of the K2 forward (stage K1
of the calibration-from-data plan).

The K2 forward (``k2_forecast.cosmic_partial`` and the fit that follows it) takes straight lines in the y = 0 form of
the tracker-CRV dumps (detector frame: ``x0, z0, t0, sx, sz``, slopes per unit y) and, for every bar a line crosses
through both broad faces inside an edge margin (``k2_forecast.crossings``), one row per SiPM. This module produces
those rows from data, for two samples:

- **Tracker lines** (the CRT runs, TrkCrvMatch): the selected quality KKLine track of ``ex_observations``, its line
  rebuilt from the association's crossing states (``lines_from_association``). The association's own EX rows stay
  in ``ex_observations``; this module gives the same row content for every top sector from the line.
- **CRV-only lines** (``kpp_crv`` runs): the per-event seed line of ``crvline`` (EX/T2 bar centres in z, T1/tagger bar
  centres and EX/T2 timing points in x), and every first pulse of the top sectors and taggers in time with the EX
  cluster (``crvonly_dump``). The forward profiles the line per event (route R), so the seed only decides which bars
  are predicted; the dump keeps the pulses themselves, not layer points.

Rows (``sipm_rows``): one per (line, crossed bar, SiPM), with the observed charge and time of the single first pulse
(``sequenceIndex == 0``, the user's 2026-10-15 rule) on that exact channel within ``time_window_ns`` of the nominal
time, or NaN (a miss). The miss is only meaningful when the ntuple holds every pulse (``crv.keepUnclusteredPulses:
true``): with clustered pulses only, a missed pulse is confounded with a pulse outside a coincidence, and the export
refuses. Channel ids are Offline's (4 x bar index + SiPM number), the ids of the conditions tables
(``crv_conditions``).

Outputs contain detector data: keep them private (no raw KPP numbers in public repos).
"""
from __future__ import annotations

import argparse

import numpy as np

from .k2_forecast import DET_X_OFFSET, TOP_SECTORS, crossings

C_MM_NS = 299.792458
DET_Z0_NOMINAL = 24171.0          # mu2e.detectorSystemZ0 of the extracted v04 nominal geometry
TAGGER = "TAG"                    # crvline slot name of the muon taggers
PULSE_MATCH = "crvpulses_exact_sipm"
LINE_KEYS = ("x0", "z0", "t0", "sx", "sz")
SIGN = np.array([1., -1., 1., -1.])   # SiPMs 0, 2 read the low length-axis end (side 0), 1, 3 the high end


# ---------------------------------------------------------------------------------------------------------------------
# Lines

def line_at_y(lines, y):
    """Points (x, z) and time of y = 0 lines at height ``y`` (detector frame; the muon goes down, so t rises as y
    falls)."""
    sx, sz = np.asarray(lines["sx"], float), np.asarray(lines["sz"], float)
    x = np.asarray(lines["x0"], float) + sx * y
    z = np.asarray(lines["z0"], float) + sz * y
    t = np.asarray(lines["t0"], float) - y * np.sqrt(1 + sx * sx + sz * sz) / C_MM_NS
    return x, z, t


def lines_to_y0(x_ref, z_ref, t_ref, sx, sz, y_ref):
    """y = 0 form of lines given by their point and time at height ``y_ref`` (detector frame)."""
    sx, sz = np.asarray(sx, float), np.asarray(sz, float)
    t0 = np.asarray(t_ref, float) + y_ref * np.sqrt(1 + sx * sx + sz * sz) / C_MM_NS
    return dict(x0=np.asarray(x_ref, float) - sx * y_ref, z0=np.asarray(z_ref, float) - sz * y_ref, t0=t0,
                sx=sx, sz=sz)


def lines_from_association(rows, sectors=TOP_SECTORS, sector_names=None, inbounds_only=False):
    """The selected track's line per event from its association crossings (``ex_observations.association_rows``; for
    the K2 rows read them with ``require_match=False``, so that the lines carry no CRV requirement).

    The track is a KKLine, so every crossing state lies on one straight line, projections onto extended sector planes
    included: the line is taken from the event's first crossing (in ``sectors`` when ``sector_names`` is given; only
    in-bounds ones with ``inbounds_only``), its position, direction and time.
    Returns the y = 0 line dict plus ``event`` (index into the ntuple's events) and ``n_crossings``."""
    ev = np.asarray(rows["x_ev"]).astype(np.int64)
    pos, d = np.asarray(rows["x_pos"], float), np.asarray(rows["x_dir"], float)
    t, inb = np.asarray(rows["x_time"], float), np.asarray(rows["x_inbounds"], bool)
    use = np.isfinite(pos).all(1) & np.isfinite(d).all(1) & np.isfinite(t) & (np.abs(d[:, 1]) > 1e-9)
    if inbounds_only:
        use &= inb
    if sector_names is not None:
        want = [list(sector_names).index(s) for s in sectors if s in list(sector_names)]
        use &= np.isin(np.asarray(rows["x_sector"]), want)
    idx = np.flatnonzero(use)
    first = idx[np.r_[True, ev[idx][1:] != ev[idx][:-1]]] if len(idx) else idx
    sx, sz = d[first, 0] / d[first, 1], d[first, 2] / d[first, 1]
    out = lines_to_y0(pos[first, 0], pos[first, 2], t[first], sx, sz, pos[first, 1])
    out["event"] = ev[first]
    out["n_crossings"] = np.bincount(ev[idx], minlength=int(ev.max()) + 1 if len(ev) else 0)[ev[first]]
    return out


def association_dump(rows, sector_names, sectors=TOP_SECTORS, inbounds_only=False, pulse_sectors=None):
    """Tracker lines and their events' pulses in the format of ``crvonly_dump`` (``LINE_KEYS``, run / subrun / event,
    ``n_crossings``, flat ``p_*`` pulses indexed by line), from ``ex_observations.association_rows`` (read with
    ``require_match=False``). Every pulse of a line's event is kept (``sipm_rows`` selects in time)."""
    L = lines_from_association(rows, sectors=sectors, sector_names=sector_names, inbounds_only=inbounds_only)
    nev = len(np.asarray(rows["event"]))
    ev2line = np.full(nev, -1)
    ev2line[L["event"]] = np.arange(len(L["event"]))
    pl = ev2line[np.asarray(rows["p_ev"]).astype(np.int64)]
    m = pl >= 0
    out = {k: np.asarray(L[k]) for k in LINE_KEYS}
    out["n_crossings"] = np.asarray(L["n_crossings"])
    for k in ("run", "subrun", "event"):
        out[k] = np.asarray(rows[k])[L["event"]]
    bar = np.asarray(rows["p_bar"]).astype(np.int64)
    out.update(p_line=pl[m], p_channel=(4 * bar + np.asarray(rows["p_sipm"]).astype(np.int64))[m],
               p_pe=np.asarray(rows["p_pe"])[m].astype(np.float32),
               p_time=np.asarray(rows["p_time"])[m].astype(np.float32),
               p_seq=np.asarray(rows["p_seq"])[m].astype(np.int16), p_hit=np.asarray(rows["p_hit"])[m].astype(np.int32))
    out["n_events"] = np.int64(nev)
    out["n_unclustered"] = np.int64(int((np.asarray(rows["p_hit"]) < 0).sum()))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Rows

def _check_pulses(p, nchan, n_lines):
    for k in ("p_line", "p_channel", "p_pe", "p_time", "p_seq"):
        if k not in p:
            raise KeyError(f"pulses need {k}")
    line, chan = np.asarray(p["p_line"]).astype(np.int64), np.asarray(p["p_channel"]).astype(np.int64)
    if np.any((line < 0) | (line >= n_lines)) or np.any((chan < 0) | (chan >= nchan)):
        raise ValueError("pulse line or channel index out of range")
    return line, chan


def sipm_rows(geom, lines, pulses, present, status, *, detector_z0_mm, margin_mm, threshold_pe, time_window_ns,
              speed_mm_ns, delay_ns, sectors=TOP_SECTORS, allow_clustered_only=False, t0_from_pulses=False,
              t0_window_ns=50.0, neighbours=0):
    """One row per (line, crossed bar, SiPM) of the top sectors, plus with ``neighbours`` = n the rows of the n bars on
    each side of the crossed bar in the same layer (``dbar`` -n..n, 0 = crossed).

    ``lines``: y = 0 lines (detector frame, ``LINE_KEYS``). ``pulses``: flat arrays ``p_line`` (index into the
    lines), ``p_channel`` (Offline channel id), ``p_pe``, ``p_time``, ``p_seq`` (sequenceIndex) and optionally
    ``p_hit`` (crvHitIndex; -1 = unclustered). ``present`` [n_channels] bool (a SiPM exists) and ``status``
    [n_channels] the CRVBadChan bit mask (bits 0-2 disable a channel, as the stock charge generator and
    ``ex_observations``).

    The nominal time of a SiPM is the line's time at the bar's mid-plane plus ``delay_ns`` (a scalar, or one value per
    channel such as ``channel_delays`` of a wide-window pass: the per-channel time offsets the forward fits) plus the
    along-bar distance
    to that end over ``speed_mm_ns``; the pulse is the single first pulse on the exact channel within
    ``time_window_ns`` of it with at least ``threshold_pe`` (more than one: ``ambiguous``, not eligible).

    ``t0_from_pulses`` (CRV-only lines, whose seed time is the EX cluster's mean pulse time and so carries the mean
    light-propagation delay): before matching, each line's time is shifted by the median residual of the closest
    first pulse per row within ``t0_window_ns`` (``t0_shift_ns``, from ``t0_pulses`` rows). The forward profiles the
    line time per event anyway; this only centres the selection window on it.

    ``neighbours`` (tracker lines): the tracker's pointing at the CRV (about 60 mm) is wider than a 51 mm bar, so the
    muon's bar is often a neighbour of the predicted one; the forward marginalises the line displacement (route R) and
    needs the observed hit pattern around the line. A neighbour row has the crossed bar's line position (its distance,
    time and chord), ``path_mm`` 0 (no nominal chord), and its own channel and observation. Rows are unique per
    (line, channel). The t0 profile uses the crossed bars only.
    """
    positive = (threshold_pe, time_window_ns, speed_mm_ns, t0_window_ns)
    if not np.isfinite((*positive, margin_mm, detector_z0_mm)).all() or min(positive) <= 0 or margin_mm < 0:
        raise ValueError("invalid selection or nominal response")
    nchan = 4 * geom.nbars
    delay = np.broadcast_to(np.asarray(delay_ns, float), (nchan,)) if np.ndim(delay_ns) == 0 else np.asarray(delay_ns,
                                                                                                          float)
    if delay.shape != (nchan,) or not np.isfinite(delay).all():
        raise ValueError("delay_ns must be a finite scalar or one value per geometry channel")
    present, status = np.asarray(present), np.asarray(status)
    if present.shape != (nchan,) or present.dtype.kind != "b" or status.shape != (nchan,):
        raise ValueError("present and status must cover all geometry channels")
    if status.dtype.kind not in "iu" or np.any(status < 0):
        raise ValueError("status must contain nonnegative integer bit masks")
    n_lines = len(np.asarray(lines["x0"]))
    pline, pchan = _check_pulses(pulses, nchan, n_lines)
    hit = np.asarray(pulses.get("p_hit", np.zeros(0)))
    if len(hit) and not (hit < 0).any() and not allow_clustered_only:
        raise ValueError("pulses hold clustered pulses only (no crvHitIndex = -1): a miss would include pulses outside "
                         "coincidences; produce the ntuple with crv.keepUnclusteredPulses: true")

    # Mu2e-frame lines (y = 0 point, direction (sx, 1, sz)) and their crossings
    x0, z0 = np.asarray(lines["x0"], float), np.asarray(lines["z0"], float)
    p = np.stack([x0 + DET_X_OFFSET, np.zeros_like(x0), z0 + detector_z0_mm], 1)
    d = np.stack([np.asarray(lines["sx"], float), np.ones_like(x0), np.asarray(lines["sz"], float)], 1)
    good = np.isfinite(p).all(1) & np.isfinite(d).all(1) & np.isfinite(np.asarray(lines["t0"], float))
    il, bar = crossings(np.where(good[:, None], p, 0.0), np.where(good[:, None], d, 1.0), geom, margin_mm, sectors)
    keep = good[il]
    il, bar = il[keep], bar[keep]
    order = np.lexsort((bar, il))
    il, bar = il[order], bar[order]
    dbar = np.zeros(len(bar), np.int64)
    centre_bar = bar
    if neighbours:
        # rank of each bar along its layer's width axis, and the ordered bars of every (sector, layer)
        rank = np.full(geom.nbars, -1)
        group = np.full(geom.nbars, -1)
        ordered = []
        for g, (isec, lay) in enumerate(sorted(set(zip(geom.sector.tolist(), geom.layer.tolist())))):
            idx = np.flatnonzero((geom.sector == isec) & (geom.layer == lay))
            idx = idx[np.argsort(geom.center[idx, geom.local_to_world[idx[0], 1]])]
            rank[idx], group[idx] = np.arange(len(idx)), g
            ordered.append(idx)
        IL, B, D, C = [il], [bar], [dbar], [bar]
        for off in [o for k in range(1, int(neighbours) + 1) for o in (-k, k)]:
            r = rank[bar] + off
            ok = np.array([0 <= rr < len(ordered[g]) for rr, g in zip(r, group[bar])], bool)
            nb = np.array([ordered[g][rr] for rr, g in zip(r[ok], group[bar][ok])], np.int64)
            IL.append(il[ok]), B.append(nb), D.append(np.full(len(nb), off)), C.append(bar[ok])
        il, bar, dbar, centre_bar = (np.concatenate(v) for v in (IL, B, D, C))
        order = np.lexsort((dbar, centre_bar, il))
        il, bar, dbar, centre_bar = il[order], bar[order], dbar[order], centre_bar[order]
        # a bar that is a neighbour of one crossing and crossed (or nearer) in another of the same line: keep one row
        key = il * geom.nbars + bar
        o = np.lexsort((np.abs(dbar), key))
        first = np.r_[True, key[o][1:] != key[o][:-1]]
        keepi = np.sort(o[first])
        il, bar, dbar, centre_bar = il[keepi], bar[keepi], dbar[keepi], centre_bar[keepi]

    axes = geom.local_to_world[centre_bar]
    k = np.arange(len(bar))
    thick, along = axes[:, 0], axes[:, 2]
    half = geom.halflen[centre_bar]
    u = d[il] / np.linalg.norm(d[il], axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = (geom.center[centre_bar, thick] - p[il, thick]) / d[il, thick]
    mid = p[il] + lam[:, None] * d[il]                    # the line at the bar's mid-plane (Mu2e frame)
    dh = half[k, thick] / np.abs(u[k, thick])
    chord_in, chord_out = mid + dh[:, None] * u, mid - dh[:, None] * u   # upper face first (u_y > 0, muon goes down)
    t_mid = np.asarray(lines["t0"], float)[il] - mid[:, 1] * np.linalg.norm(d[il], axis=1) / C_MM_NS
    u_along = mid[k, along] - geom.center[bar, along]
    half_along = geom.halflen[bar][k, along]

    chan = (4 * bar[:, None] + np.arange(4)).ravel()
    rep = lambda v: np.repeat(v, 4)
    distance = (half_along[:, None] + u_along[:, None] * SIGN).ravel()
    nominal_time = rep(t_mid) + delay[chan] + distance / speed_mm_ns
    line4 = rep(il)
    dbar4 = rep(dbar)
    enabled = present[chan] & ((status[chan] & 0b111) == 0)

    pp, pt = np.asarray(pulses["p_pe"], float), np.asarray(pulses["p_time"], float)
    cand = np.flatnonzero((np.asarray(pulses["p_seq"]) == 0) & np.isfinite(pp) & np.isfinite(pt) & (pp >= threshold_pe))
    # each candidate pulse -> its row (rows are unique per (line, channel)); -1 if the line predicts no such row
    key_r = line4 * nchan + chan
    order_r = np.argsort(key_r, kind="stable")
    key_p = pline[cand] * nchan + pchan[cand]
    pos = np.clip(np.searchsorted(key_r[order_r], key_p), 0, max(len(key_r) - 1, 0))
    row_p = np.where((len(key_r) > 0) & (key_r[order_r][pos] == key_p), order_r[pos], -1) if len(key_r) else \
        np.full(len(cand), -1)
    on = row_p >= 0
    cand, row_p = cand[on], row_p[on]
    on = enabled[row_p]
    cand, row_p = cand[on], row_p[on]

    t0_shift = np.zeros(n_lines)
    n_t0 = np.zeros(n_lines, np.int64)
    if t0_from_pulses:
        # per line: the median residual of the closest first pulse per row within t0_window_ns (a profile of the
        # line time, as the forward profiles it; the seed time of CRV-only lines carries the mean propagation delay)
        r = pt[cand] - nominal_time[row_p]
        w = (np.abs(r) <= t0_window_ns) & (dbar4[row_p] == 0)
        rr, rowr = r[w], row_p[w]
        o = np.lexsort((np.abs(rr), rowr))
        first = np.r_[True, rowr[o][1:] != rowr[o][:-1]] if len(o) else np.zeros(0, bool)
        rr, ln = rr[o][first], line4[rowr[o][first]]
        o = np.lexsort((rr, ln))
        rr, ln = rr[o], ln[o]
        n_t0 = np.bincount(ln, minlength=n_lines)
        starts = np.r_[0, np.cumsum(n_t0)[:-1]]
        has = n_t0 > 0
        lo_i, hi_i = starts + (n_t0 - 1) // 2, starts + n_t0 // 2
        t0_shift[has] = 0.5 * (rr[lo_i[has]] + rr[hi_i[has]])
        nominal_time = nominal_time + t0_shift[line4]
        t_mid = t_mid + t0_shift[il]

    near = np.abs(pt[cand] - nominal_time[row_p]) <= time_window_ns
    nnear = np.bincount(row_p[near], minlength=len(chan))
    single = near & (nnear[row_p] == 1)
    pe, tm = np.full(len(chan), np.nan), np.full(len(chan), np.nan)
    pe[row_p[single]], tm[row_p[single]] = pp[cand[single]], pt[cand[single]]
    ambiguous = nnear > 1
    names = np.asarray(geom.sector_names)
    return dict(line=line4, channel=chan, sector=names[geom.sector[chan // 4]], layer=geom.layer[chan // 4],
                present=present[chan], status=status[chan], eligible=enabled & ~ambiguous, ambiguous=ambiguous,
                seen=np.isfinite(pe), dbar=dbar4, path_mm=rep(np.where(dbar == 0, 2 * dh, 0.0)), distance_mm=distance,
                track_time_ns=rep(t_mid),
                threshold_pe=np.full(len(chan), float(threshold_pe)), nominal_time_ns=nominal_time,
                time_half_width_ns=np.full(len(chan), float(time_window_ns)), pe=pe, time_ns=tm,
                chord_in_mm=np.repeat(chord_in, 4, axis=0), chord_out_mm=np.repeat(chord_out, 4, axis=0),
                t0_shift_ns=t0_shift[line4], t0_pulses=n_t0[line4], pulse_match=np.array(PULSE_MATCH))


def channel_delays(rows, nchan, base_delay_ns=0.0, min_seen=20, by_sector=True):
    """Per-channel delays for ``sipm_rows``: ``base_delay_ns`` plus the median time residual of the seen eligible rows
    of each channel. A channel with fewer than ``min_seen`` such rows gets the median of its sector (``by_sector``;
    sectors with fewer than ``min_seen`` rows, and channels never in a row, get the median over all channels)."""
    m = np.asarray(rows["seen"]) & np.asarray(rows["eligible"])
    ch = np.asarray(rows["channel"])[m]
    r = (np.asarray(rows["time_ns"]) - np.asarray(rows["nominal_time_ns"]))[m]
    base = np.broadcast_to(np.asarray(base_delay_ns, float), (nchan,)).copy()
    if not len(r):
        return base
    med = np.full(nchan, np.median(r))
    if by_sector:
        sec_all = np.asarray(rows["sector"]).astype(str)
        sec = sec_all[m]
        for s in np.unique(sec):
            rs = r[sec == s]
            if len(rs) >= min_seen:
                med[np.unique(np.asarray(rows["channel"])[sec_all == s])] = np.median(rs)
    o = np.lexsort((r, ch))
    ch, r = ch[o], r[o]
    n = np.bincount(ch, minlength=nchan)
    starts = np.r_[0, np.cumsum(n)[:-1]]
    ok = n >= min_seen
    med[ok] = 0.5 * (r[(starts + (n - 1) // 2)[ok]] + r[(starts + n // 2)[ok]])
    return base + med


# ---------------------------------------------------------------------------------------------------------------------
# CRV-only dump from an EventNtuple with every pulse

def _event_ids(tree, entry_start, entry_stop):
    keys = set(tree.keys(recursive=True))
    out = []
    for name in ("run", "subrun", "event"):
        for key in (f"evtinfo.{name}", f"evtinfo/{name}", f"evtinfo/evtinfo.{name}", name):
            if key in keys:
                out.append(np.asarray(tree[key].array(entry_start=entry_start, entry_stop=entry_stop, library="np")))
                break
        else:
            raise KeyError(f"EventNtuple has no evtinfo.{name}")
    return out


def crvonly_dump(tree, *, window_ns=40.0, require_3d=True, chunk=50_000, entry_stop=None, log=None):
    """Seed lines and in-time first pulses of the CRV-only lines of one EventNtuple tree (every pulse kept).

    Per kept event (a z line through EX/T2 and, with ``require_3d``, an x line through T1/taggers): the crvline seed
    in the y = 0 form (``LINE_KEYS``, t0 from ``t_ex`` at the EX mid-plane: the PE-weighted mean time of the chosen EX
    cluster's first pulses; ``t_coinc_ex`` is the crvcoincs time, about 40 ns earlier), the line fit quality, run /
    subrun / event. Per pulse of a kept event: every top-sector and tagger pulse within ``window_ns`` of the EX cluster
    time (first and later pulses, clustered or not; the rows use the first ones), with its channel, PE, time,
    sequenceIndex, crvHitIndex and whether it is in a chosen line cluster."""
    import awkward as ak

    from . import bars as G
    from . import crvline as CL

    n = tree.num_entries if entry_stop is None else min(entry_stop, tree.num_entries)
    keys = set(tree.keys(recursive=True))
    if not any(k == "crvpulses.crvHitIndex" or k.endswith("/crvpulses.crvHitIndex") for k in keys):
        raise KeyError("EventNtuple has no crvpulses.crvHitIndex (EventNtuple >= v06_12_00 needed)")
    E = {k: [] for k in ("run", "subrun", "event", *LINE_KEYS, "chi2z", "nz", "chi2x", "nx", "t_ex", "t_coinc_ex",
                         "pe_ex", "has_T1", "has_T2", "has_TAG")}
    P = {k: [] for k in ("p_line", "p_channel", "p_pe", "p_time", "p_seq", "p_hit", "p_chosen")}
    n_kept = n_events = n_unclustered = 0
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        c = tree.arrays(CL.COINC_BR, entry_start=start, entry_stop=stop)
        pa = tree.arrays(CL.PULSE_BR, entry_start=start, entry_stop=stop)
        o = CL.fit_arrays(c, pa)
        run, subrun, event = _event_ids(tree, start, stop)
        keep = o["okz"] & (o["okx"] if require_3d else True)
        nev = o["nev"]
        n_events += nev
        # time reference: PE-weighted mean time of the chosen EX cluster's first pulses (the crvcoincs time sits about
        # 40 ns before its pulses, so it cannot centre a pulse window)
        hx = o["hit_slot"] == 0
        w = np.bincount(o["hit_evt"][hx], o["hit_pe"][hx], nev)
        t_ex = np.bincount(o["hit_evt"][hx], o["hit_pe"][hx] * o["hit_time"][hx], nev) / np.where(w > 0, w, 1.0)
        t_ex = np.where(w > 0, t_ex, np.nan)
        keep &= np.isfinite(t_ex)
        kev = np.flatnonzero(keep)
        lines = lines_to_y0(np.where(o["okx"], o["x0"], np.nan), o["z0"], t_ex, np.where(o["okx"], o["sx"], np.nan),
                            o["sz"], CL.Y_REF)
        for k in ("run", "subrun", "event"):
            E[k].append(dict(run=run, subrun=subrun, event=event)[k][kev])
        for k in LINE_KEYS:
            E[k].append(lines[k][kev])
        for k, v in (("chi2z", o["chi2z"]), ("nz", o["nz"]), ("chi2x", o["chi2x"]), ("nx", o["nx"]), ("t_ex", t_ex),
                     ("t_coinc_ex", o["feat"]["t_EX"]), ("pe_ex", o["feat"]["pe_EX"]), ("has_T1", o["has"]["T1"]),
                     ("has_T2", o["has"]["T2"]),
                     ("has_TAG", o["has"][TAGGER])):
            E[k].append(np.asarray(v)[kev])
        # pulses of kept events in time with the EX cluster
        counts = ak.to_numpy(ak.num(pa["crvpulses.barId"]))
        evt = np.repeat(np.arange(nev), counts)
        flat = {k: ak.to_numpy(ak.flatten(pa[k])) for k in ("crvpulses.barId", "crvpulses.SiPMId", "crvpulses.PEs",
                                                         "crvpulses.time", "crvpulses.sequenceIndex",
                                                         "crvpulses.crvHitIndex")}
        n_unclustered += int((flat["crvpulses.crvHitIndex"] < 0).sum())
        slot, _, _ = G.bar_slot_body_layer(flat["crvpulses.barId"])
        newidx = np.full(nev, -1)
        newidx[kev] = np.arange(len(kev)) + n_kept
        sel = (newidx[evt] >= 0) & (np.abs(flat["crvpulses.time"] - t_ex[evt]) <= window_ns)
        hidx = flat["crvpulses.crvHitIndex"]
        ch_idx, _ = CL._choose_clusters(c)                 # crvline's chosen cluster per slot (-1: none)
        mat = np.stack([ch_idx[s] for s in range(len(G.SLOT_NAME))], 1)
        in_chosen = (hidx >= 0) & (hidx == mat[evt, slot])
        P["p_line"].append(newidx[evt[sel]])
        P["p_channel"].append((4 * flat["crvpulses.barId"][sel] + flat["crvpulses.SiPMId"][sel]).astype(np.int64))
        P["p_pe"].append(flat["crvpulses.PEs"][sel].astype(np.float32))
        P["p_time"].append(flat["crvpulses.time"][sel].astype(np.float32))
        P["p_seq"].append(flat["crvpulses.sequenceIndex"][sel].astype(np.int16))
        P["p_hit"].append(hidx[sel].astype(np.int32))
        P["p_chosen"].append(in_chosen[sel])
        n_kept += len(kev)
        if log:
            log(f"# entries {start}-{stop}: {len(kev)} lines kept of {nev} events")
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in {**E, **P}.items()}
    out["n_events"] = np.int64(n_events)
    out["n_unclustered"] = np.int64(n_unclustered)
    out["window_ns"] = np.float64(window_ns)
    out["require_3d"] = np.bool_(require_3d)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# CLI

def _load_conditions(path, nchan):
    from .crv_conditions import load_csv
    c = load_csv(path)
    if len(c["status"]) < nchan:
        raise ValueError("conditions CSV must cover all geometry channels")
    return c["status"][:nchan].astype(np.int64)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="CRV-only seed lines + in-time pulses of one EventNtuple (every pulse kept)")
    d.add_argument("ntuple")
    d.add_argument("out", help="output NPZ (detector data: keep private)")
    d.add_argument("--window-ns", type=float, default=40.0)
    d.add_argument("--allow-2d", action="store_true", help="keep z-only lines (no T1/tagger x line)")
    d.add_argument("--entry-stop", type=int, default=None)
    t = sub.add_parser("trkdump", help="tracker lines + their events' pulses of one EventNtuple (TrkCrvMatch)")
    t.add_argument("ntuple")
    t.add_argument("counters", help="counters file (sector names)")
    t.add_argument("out", help="output NPZ (detector data: keep private)")
    t.add_argument("--inbounds-only", action="store_true", help="lines from in-bounds crossings only")
    r = sub.add_parser("rows", help="per-SiPM rows from a crvonly dump or a tracker-line NPZ")
    r.add_argument("lines", help="NPZ with LINE_KEYS and p_* pulse arrays (dump or trkdump)")
    r.add_argument("counters", help="extracted_v04 counters file")
    r.add_argument("conditions", help="per-channel conditions CSV (crv_conditions; status column)")
    r.add_argument("out")
    r.add_argument("--detector-z0-mm", type=float, default=DET_Z0_NOMINAL)
    r.add_argument("--allow-clustered-only", action="store_true")
    r.add_argument("--t0-from-pulses", action="store_true", help="profile each line's time from its pulses (CRV-only)")
    r.add_argument("--t0-window-ns", type=float, default=50.0)
    r.add_argument("--neighbours", type=int, default=0,
                   help="rows for n bars each side of a crossed bar (tracker lines)")
    r.add_argument("--channel-delays", action="store_true",
                   help="first pass with --t0-window-ns as the window, per-channel delays from it, then the export")
    for knob, default in (("margin-mm", 2.0), ("threshold-pe", 5.0), ("time-window-ns", 10.0),
                          ("speed-mm-ns", 140.0), ("delay-ns", 0.0)):
        r.add_argument(f"--{knob}", type=float, default=default)
    args = parser.parse_args(argv)
    if args.cmd == "dump":
        import uproot
        with uproot.open(args.ntuple) as root:
            out = crvonly_dump(root["EventNtuple/ntuple"], window_ns=args.window_ns, require_3d=not args.allow_2d,
                               entry_stop=args.entry_stop, log=print)
        np.savez_compressed(args.out, **out)
        print(f"wrote {args.out}: {len(out['x0'])} lines from {int(out['n_events'])} events, {len(out['p_line'])} "
              f"pulses ({int(out['n_unclustered'])} unclustered pulses in the input)")
        return
    from .. import geometry, readout
    counters = geometry.find_counters(args.counters)
    geom = geometry.from_offline_config(counters)
    if args.cmd == "trkdump":
        from .ex_observations import association_rows
        out = association_dump(association_rows(args.ntuple, require_match=False), geom.sector_names,
                               inbounds_only=args.inbounds_only)
        np.savez_compressed(args.out, **out)
        print(f"wrote {args.out}: {len(out['x0'])} lines from {int(out['n_events'])} events, {len(out['p_line'])} "
              f"pulses ({int(out['n_unclustered'])} unclustered)")
        return
    with open(counters) as stream:
        present = readout.sensor_mask(geom, geometry.parse_simpleconfig(stream.read()))
    status = _load_conditions(args.conditions, 4 * geom.nbars)
    z = dict(np.load(args.lines))
    kw = dict(detector_z0_mm=args.detector_z0_mm, margin_mm=args.margin_mm, threshold_pe=args.threshold_pe,
              speed_mm_ns=args.speed_mm_ns, allow_clustered_only=args.allow_clustered_only,
              t0_from_pulses=args.t0_from_pulses, t0_window_ns=args.t0_window_ns, neighbours=args.neighbours)
    lines = {k: z[k] for k in LINE_KEYS}
    delay = args.delay_ns
    if args.channel_delays:
        wide = sipm_rows(geom, lines, z, present, status, time_window_ns=args.t0_window_ns, delay_ns=delay, **kw)
        delay = channel_delays(wide, 4 * geom.nbars, delay)
    rows = sipm_rows(geom, lines, z, present, status, time_window_ns=args.time_window_ns, delay_ns=delay, **kw)
    rows["channel_delay_ns"] = np.broadcast_to(np.asarray(delay, float), (4 * geom.nbars,))[rows["channel"]]
    for k in ("run", "subrun", "event"):
        if k in z:
            rows[k] = z[k][rows["line"]]
    np.savez_compressed(args.out, **rows)
    print(f"wrote {args.out}: {len(rows['channel'])} sensor rows, {int(rows['eligible'].sum())} eligible, "
          f"{int(rows['seen'].sum())} seen, {int(rows['ambiguous'].sum())} ambiguous")


if __name__ == "__main__":
    main()
