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

Self-tagging: a CRV-only seed is built from the chosen clusters' bars and timed by the EX cluster's pulses, so plain
``sipm_rows`` of those lines score the bars that made the line (``in_seed``): their efficiency is biased high and their
time residuals too narrow. Such rows are not valid for an efficiency or a timing fit; ``leave_one_out_rows``
(``rows --leave-one-out``) refits the seed without each probe layer and takes the line time from the other sectors.
Channels without calibration or switched off for a period are disabled (``calibrated``, ``dead_period``), and the CLI
takes one run per conditions CSV, so that neither reads as a miss.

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
T0_MIN_PULSES = 3                 # other-sector rows a line-time profile needs (t0_from_pulses)
FRAME_MIN_SEEN = 0.5              # share of lines with an eligible crossed row that must see a pulse (check_frame)
DEAD_MIN_ROWS = 20                # eligible rows of a (period, channel) with no pulse at all that mark it dead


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


def _group_median(v, g, n):
    """Median and count of ``v`` per group ``g`` (integers in [0, n)); NaN where a group is empty."""
    v, g = np.asarray(v, float), np.asarray(g).astype(np.int64)
    cnt = np.bincount(g, minlength=n)[:n] if len(g) else np.zeros(n, np.int64)
    med = np.full(n, np.nan)
    if not len(v):
        return med, cnt
    o = np.lexsort((v, g))
    v = v[o]
    starts = np.r_[0, np.cumsum(cnt)[:-1]]
    has = cnt > 0
    med[has] = 0.5 * (v[(starts + (cnt - 1) // 2)[has]] + v[(starts + cnt // 2)[has]])
    return med, cnt


def _per_row(out, n):
    return [k for k, v in out.items() if np.ndim(v) >= 1 and len(v) == n]


def sipm_rows(geom, lines, pulses, present, status, *, detector_z0_mm, margin_mm, threshold_pe, time_window_ns,
              speed_mm_ns, delay_ns, sectors=TOP_SECTORS, allow_clustered_only=False, t0_from_pulses=False,
              t0_window_ns=50.0, t0_min_pulses=T0_MIN_PULSES, neighbours=0, uncalibrated=None, delay_group=None,
              probe=None):
    """One row per (line, crossed bar, SiPM) of the top sectors, plus with ``neighbours`` = n the rows of the n bars on
    each side of the crossed bar in the same layer (``dbar`` -n..n, 0 = crossed).

    ``lines``: y = 0 lines (detector frame, ``LINE_KEYS``). ``pulses``: flat arrays ``p_line`` (index into the
    lines), ``p_channel`` (Offline channel id), ``p_pe``, ``p_time``, ``p_seq`` (sequenceIndex), optionally ``p_hit``
    (crvHitIndex; -1 = unclustered) and ``p_chosen`` (the pulse is in a cluster that built the CRV-only seed).
    ``present`` [n_channels] bool (a SiPM exists), ``status`` [n_channels] the CRVBadChan bit mask (bits 0-2 disable a
    channel, as the stock charge generator and ``ex_observations``) and ``uncalibrated`` [n_channels] bool (no
    CRVSiPM / CRVTime entry or a NaN pedestal: disabled as well; ``calibrated`` in the rows).

    The nominal time of a SiPM is the line's time at the bar's mid-plane plus its delay plus the along-bar distance to
    that end over ``speed_mm_ns``. ``delay_ns`` is a scalar, one value per channel, or one row of per-channel values
    per line group (``delay_group`` [n_lines] picks the row; ``channel_delays`` cross-fitted on the other group). The
    observation is the first pulse (``sequenceIndex == 0``) on the exact channel within ``time_window_ns`` of the
    nominal time with at least ``threshold_pe``; with more than one such pulse the row is ``ambiguous`` (seen, with the
    earliest pulse, ``n_window`` the count, and not ``eligible`` for the charge and time fit: an efficiency counts it as
    seen). The K2 likelihood must use the per-row ``nominal_time_ns`` and ``time_half_width_ns``: the window is centred
    here, not on the model time.

    ``t0_from_pulses`` (CRV-only lines, whose seed time is the EX cluster's mean pulse time and so carries the mean
    light-propagation delay): each row's line time is shifted by the median residual of the closest first pulse (within
    ``t0_window_ns``) of the line's crossed rows in the other sectors (``t0_shift_ns``, from ``t0_pulses`` rows), so a
    row's own pulse never centres its window. A row with fewer than ``t0_min_pulses`` such rows has ``t0_ok`` false and
    is not eligible.

    Seed flags (from ``p_chosen``; false and 0 without it): ``in_seed``, the row's bar has a chosen first pulse of the
    line (its position or time built the seed); ``seed_layers_other``, the layers of the row's sector other than its
    own with a chosen first pulse. Rows with ``in_seed`` are self-tagged: use ``leave_one_out_rows`` for efficiencies.

    ``neighbours`` (tracker lines): the tracker's pointing at the CRV (about 60 mm) is wider than a 51 mm bar, so the
    muon's bar is often a neighbour of the predicted one; the forward marginalises the line displacement (route R) and
    needs the observed hit pattern around the line. A neighbour row has the crossed bar's line position (its distance
    and time), ``path_mm`` 0 and NaN chord (the line does not cross it), and its own channel and observation. Rows are
    unique per (line, channel). The t0 profile uses the crossed bars only.

    ``probe`` = (sector name, layer): rows of that layer only (the t0 profile still uses every sector), for
    ``leave_one_out_rows``.
    """
    positive = (threshold_pe, time_window_ns, speed_mm_ns, t0_window_ns, t0_min_pulses)
    if not np.isfinite((*positive, margin_mm, detector_z0_mm)).all() or min(positive) <= 0 or margin_mm < 0:
        raise ValueError("invalid selection or nominal response")
    nchan = 4 * geom.nbars
    n_lines = len(np.asarray(lines["x0"]))
    delay = np.asarray(delay_ns, float)
    delay = np.full((1, nchan), float(delay)) if delay.ndim == 0 else (delay[None] if delay.ndim == 1 else delay)
    if delay.ndim != 2 or delay.shape[1] != nchan or not np.isfinite(delay).all():
        raise ValueError("delay_ns must be a finite scalar, one value per geometry channel, or one such row per group")
    group = np.zeros(n_lines, np.int64) if delay_group is None else np.asarray(delay_group).astype(np.int64)
    if group.shape != (n_lines,) or np.any((group < 0) | (group >= len(delay))):
        raise ValueError("delay_group must give one delay row per line")
    present, status = np.asarray(present), np.asarray(status)
    uncal = np.zeros(nchan, bool) if uncalibrated is None else np.asarray(uncalibrated)
    if (present.shape != (nchan,) or present.dtype.kind != "b" or status.shape != (nchan,)
            or uncal.shape != (nchan,) or uncal.dtype.kind != "b"):
        raise ValueError("present, status and uncalibrated must cover all geometry channels")
    if status.dtype.kind not in "iu" or np.any(status < 0):
        raise ValueError("status must contain nonnegative integer bit masks")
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
        grp = np.full(geom.nbars, -1)
        ordered = []
        for g, (isec, lay) in enumerate(sorted(set(zip(geom.sector.tolist(), geom.layer.tolist())))):
            idx = np.flatnonzero((geom.sector == isec) & (geom.layer == lay))
            idx = idx[np.argsort(geom.center[idx, geom.local_to_world[idx[0], 1]])]
            rank[idx], grp[idx] = np.arange(len(idx)), g
            ordered.append(idx)
        IL, B, D, C = [il], [bar], [dbar], [bar]
        for off in [o for k in range(1, int(neighbours) + 1) for o in (-k, k)]:
            r = rank[bar] + off
            ok = np.array([0 <= rr < len(ordered[g]) for rr, g in zip(r, grp[bar])], bool)
            nb = np.array([ordered[g][rr] for rr, g in zip(r[ok], grp[bar][ok])], np.int64)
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
    crossed = (dbar == 0)[:, None]
    chord_in = np.where(crossed, mid + dh[:, None] * u, np.nan)   # upper face first (u_y > 0, muon goes down)
    chord_out = np.where(crossed, mid - dh[:, None] * u, np.nan)
    t_mid = np.asarray(lines["t0"], float)[il] - mid[:, 1] * np.linalg.norm(d[il], axis=1) / C_MM_NS
    u_along = mid[k, along] - geom.center[bar, along]
    half_along = geom.halflen[bar][k, along]

    chan = (4 * bar[:, None] + np.arange(4)).ravel()
    nrow = len(chan)
    rep = lambda v: np.repeat(v, 4)
    distance = (half_along[:, None] + u_along[:, None] * SIGN).ravel()
    line4 = rep(il)
    chan_delay = delay[group[line4], chan]
    nominal_time = rep(t_mid) + chan_delay + distance / speed_mm_ns
    dbar4 = rep(dbar)
    sec4, lay4 = geom.sector[chan // 4], geom.layer[chan // 4]
    enabled = present[chan] & ((status[chan] & 0b111) == 0) & ~uncal[chan]

    # seed flags: chosen first pulses of the line on the row's bar / in the other layers of its sector
    in_seed, seed_other = np.zeros(nrow, bool), np.zeros(nrow, np.int64)
    if "p_chosen" in pulses:
        cs = np.asarray(pulses["p_chosen"], bool) & (np.asarray(pulses["p_seq"]) == 0)
        sl, sb = pline[cs], pchan[cs] // 4
        in_seed = np.isin(line4 * geom.nbars + chan // 4, sl * geom.nbars + sb)
        nsec, nlay = len(geom.sector_names), int(geom.layer.max()) + 1
        lay_key = np.unique((sl * nsec + geom.sector[sb]) * nlay + geom.layer[sb])
        n_lay = np.bincount(lay_key // nlay, minlength=n_lines * nsec)
        seed_other = n_lay[line4 * nsec + sec4] - np.isin((line4 * nsec + sec4) * nlay + lay4, lay_key)

    pp, pt = np.asarray(pulses["p_pe"], float), np.asarray(pulses["p_time"], float)
    cand = np.flatnonzero((np.asarray(pulses["p_seq"]) == 0) & np.isfinite(pp) & np.isfinite(pt) & (pp >= threshold_pe))
    # each candidate pulse -> its row (rows are unique per (line, channel)); -1 if the line predicts no such row
    key_r = line4 * nchan + chan
    order_r = np.argsort(key_r, kind="stable")
    key_p = pline[cand] * nchan + pchan[cand]
    if nrow:
        pos = np.clip(np.searchsorted(key_r[order_r], key_p), 0, nrow - 1)
        row_p = np.where(key_r[order_r][pos] == key_p, order_r[pos], -1)
    else:
        row_p = np.full(len(cand), -1)
    on = row_p >= 0
    cand, row_p = cand[on], row_p[on]
    on = enabled[row_p]
    cand, row_p = cand[on], row_p[on]

    t0_shift, n_t0, t0_ok = np.zeros(nrow), np.zeros(nrow, np.int64), np.ones(nrow, bool)
    if t0_from_pulses:
        # the closest first pulse of every crossed row within t0_window_ns; a row's shift is the median of those of
        # the line's rows in other sectors (a profile of the line time that never uses the row's own sector)
        r = pt[cand] - nominal_time[row_p]
        w = (np.abs(r) <= t0_window_ns) & (dbar4[row_p] == 0)
        rr, rowr = r[w], row_p[w]
        o = np.lexsort((np.abs(rr), rowr))
        first = np.r_[True, rowr[o][1:] != rowr[o][:-1]] if len(o) else np.zeros(0, bool)
        rr, rowr = rr[o][first], rowr[o][first]
        for s in np.unique(sec4):
            m = sec4[rowr] != s
            med, cnt = _group_median(rr[m], line4[rowr[m]], n_lines)
            rs = sec4 == s
            t0_shift[rs], n_t0[rs] = med[line4[rs]], cnt[line4[rs]]
        t0_ok = n_t0 >= t0_min_pulses
        t0_shift = np.where(t0_ok, t0_shift, 0.0)
        nominal_time = nominal_time + t0_shift
        enabled &= t0_ok
        on = enabled[row_p]
        cand, row_p = cand[on], row_p[on]

    near = np.abs(pt[cand] - nominal_time[row_p]) <= time_window_ns
    ci, ri = cand[near], row_p[near]
    n_window = np.bincount(ri, minlength=nrow)
    o = np.lexsort((pt[ci], ri))
    first = np.r_[True, ri[o][1:] != ri[o][:-1]] if len(o) else np.zeros(0, bool)
    pe, tm = np.full(nrow, np.nan), np.full(nrow, np.nan)
    pe[ri[o][first]], tm[ri[o][first]] = pp[ci[o][first]], pt[ci[o][first]]
    ambiguous = n_window > 1
    names = np.asarray(geom.sector_names)
    out = dict(line=line4, channel=chan, sector=names[sec4], layer=lay4, present=present[chan], status=status[chan],
               calibrated=~uncal[chan], eligible=enabled & ~ambiguous, ambiguous=ambiguous, n_window=n_window,
               seen=np.isfinite(pe), dbar=dbar4, path_mm=rep(np.where(dbar == 0, 2 * dh, 0.0)), distance_mm=distance,
               track_time_ns=rep(t_mid) + t0_shift, threshold_pe=np.full(nrow, float(threshold_pe)),
               nominal_time_ns=nominal_time, time_half_width_ns=np.full(nrow, float(time_window_ns)), pe=pe,
               time_ns=tm, chord_in_mm=np.repeat(chord_in, 4, axis=0), chord_out_mm=np.repeat(chord_out, 4, axis=0),
               channel_delay_ns=chan_delay, t0_shift_ns=t0_shift, t0_pulses=n_t0, t0_ok=t0_ok, in_seed=in_seed,
               seed_layers_other=seed_other, pulse_match=np.array(PULSE_MATCH))
    if probe is not None:
        sel = (out["sector"] == probe[0]) & (lay4 == probe[1])
        for key in _per_row(out, nrow):
            out[key] = out[key][sel]
    return out


def seed_refit(geom, lines, pulses, *, detector_z0_mm, exclude=None):
    """The CRV-only seed refitted from the dump's chosen first pulses (``p_chosen``), without those of ``exclude`` =
    (sector name, layer): ``crvline``'s two weighted fits in y, z from the bars stacked in z (EX/T2; every layer of a
    module total weight 1/SIG_STACK^2, shared by PE) and x from the bars stacked in x (T1/taggers) plus one along-bar
    point per z-stacked module read at both ends (x = bar centre + V_FIBER (t_side0 - t_side1) / 2, PE-weighted,
    weight 1/SIG_LONG^2: crvline takes this point from the crvcoincs position instead). The time at Y_REF is the input
    line's (``sipm_rows`` re-centres it with ``t0_from_pulses``). A fit without two distinct heights, or an x fit
    without an x-stacked bar, gives NaN (the line has no rows)."""
    from . import crvline as CL

    n = len(np.asarray(lines["x0"]))
    pline, pchan = _check_pulses(pulses, 4 * geom.nbars, n)
    pe, t = np.asarray(pulses["p_pe"], float), np.asarray(pulses["p_time"], float)
    m = np.asarray(pulses["p_chosen"], bool) & (np.asarray(pulses["p_seq"]) == 0) & np.isfinite(pe) & (pe > 0) \
        & np.isfinite(t)
    bar = pchan // 4
    if exclude is not None:
        names = np.asarray(geom.sector_names)
        m &= ~((names[geom.sector[bar]] == exclude[0]) & (geom.layer[bar] == exclude[1]))
    line, ch, bar, pe, t = pline[m], pchan[m], bar[m], pe[m], t[m]
    c = geom.center[bar]
    xd, yd, zd = c[:, 0] - DET_X_OFFSET, c[:, 1], c[:, 2] - detector_z0_mm
    nsec, nmod, nlay = len(geom.sector_names), int(geom.module.max()) + 1, int(geom.layer.max()) + 1
    mkey = (line * nsec + geom.sector[bar]) * nmod + geom.module[bar]
    _, inv = np.unique(mkey * nlay + geom.layer[bar], return_inverse=True)
    w = pe / np.bincount(inv, pe)[inv] / CL.SIG_STACK ** 2
    width, length = geom.local_to_world[bar, 1], geom.local_to_world[bar, 2]
    zs, xs = width == 2, width == 0
    az, bz, _, _, okz = CL._wls(line[zs], yd[zs], zd[zs], w[zs], n)
    zl = zs & (length == 0)
    k = mkey[zl] * 2 + ch[zl] % 2
    uk, inv = np.unique(k, return_inverse=True)
    W = np.bincount(inv, pe[zl])
    T, Y, X = (np.bincount(inv, pe[zl] * v[zl]) / W for v in (t, yd, xd))
    kk, ss = uk // 2, uk % 2
    both = np.flatnonzero((kk[1:] == kk[:-1]) & (ss[:-1] == 0) & (ss[1:] == 1))
    lx = 0.5 * (X[both] + X[both + 1]) + CL.V_FIBER * (T[both] - T[both + 1]) / 2.0
    ly, le = 0.5 * (Y[both] + Y[both + 1]), kk[both] // nmod // nsec
    ax, bx, _, _, okx = CL._wls(np.concatenate([line[xs], le]), np.concatenate([yd[xs], ly]),
                                np.concatenate([xd[xs], lx]),
                                np.concatenate([w[xs], np.full(len(le), 1.0 / CL.SIG_LONG ** 2)]), n)
    okx &= np.bincount(line[xs], minlength=n) > 0
    _, _, t_ref = line_at_y(lines, CL.Y_REF)
    nan = np.nan
    return lines_to_y0(np.where(okx, ax, nan), np.where(okz, az, nan), t_ref, np.where(okx, bx, nan),
                       np.where(okz, bz, nan), CL.Y_REF)


def leave_one_out_rows(geom, lines, pulses, present, status, *, detector_z0_mm, sectors=TOP_SECTORS, **kw):
    """Rows of CRV-only lines without self-tagging: for every probe layer of ``sectors``, the seed is refitted without
    the probe layer's chosen pulses (``seed_refit``) and the line time is profiled from the other sectors
    (``sipm_rows`` with ``t0_from_pulses``); the probe layer's rows of that line are kept. The rows of all probe
    layers together, sorted by (line, channel), with ``leave_one_out`` true.

    The event selection still needs a cluster in EX (and in T1 when there is no tagger cluster): a row whose sector's
    cluster could not have formed without the probe layer (``in_seed`` and ``seed_layers_other`` below the cluster's
    layer requirement) is selected by its own response; an efficiency keeps the other rows."""
    if "p_chosen" not in pulses:
        raise ValueError("leave-one-out rows need p_chosen (a CRV-only dump)")
    kw = dict(kw, t0_from_pulses=True)
    names = list(geom.sector_names)
    parts = []
    for s in sectors:
        if s not in names:
            continue
        for lay in np.unique(geom.layer[geom.sector == names.index(s)]):
            L = seed_refit(geom, lines, pulses, detector_z0_mm=detector_z0_mm, exclude=(s, int(lay)))
            parts.append(sipm_rows(geom, L, pulses, present, status, detector_z0_mm=detector_z0_mm, sectors=sectors,
                                   probe=(s, int(lay)), **kw))
    if not parts:
        raise ValueError("no probe sector in the geometry")
    keys = _per_row(parts[0], len(parts[0]["line"]))
    out = {k: (np.concatenate([q[k] for q in parts]) if k in keys else parts[0][k]) for k in parts[0]}
    o = np.lexsort((out["channel"], out["line"]))
    for k in keys:
        out[k] = out[k][o]
    out["leave_one_out"] = np.bool_(True)
    return out


def channel_delays(rows, nchan, base_delay_ns=0.0, min_seen=20, by_sector=True, use=None):
    """Per-channel delays for ``sipm_rows``: ``base_delay_ns`` plus the median time residual of the seen eligible rows
    (restricted to ``use`` when given, e.g. the other half of the lines for a cross-fit) of each channel. A channel with
    fewer than ``min_seen`` such rows gets the median of its sector (``by_sector``; sectors with fewer than
    ``min_seen`` rows, and channels never in a row, get the median over all channels).

    The residuals are taken against the line's own time (``nominal_time_ns - t0_shift_ns``), not the per-row
    profiled time: a profile from the other sectors differs between sectors by their offsets, which a delay must not
    absorb (with the delays applied, the profile of the next pass then only follows the per-line jitter)."""
    m = np.asarray(rows["seen"]) & np.asarray(rows["eligible"])
    if use is not None:
        m &= np.asarray(use, bool)
    ch = np.asarray(rows["channel"])[m]
    nominal = np.asarray(rows["nominal_time_ns"]) - np.asarray(rows.get("t0_shift_ns", 0.0))
    r = (np.asarray(rows["time_ns"]) - nominal)[m]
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
    own, n = _group_median(r, ch, nchan)
    ok = n >= min_seen
    med[ok] = own[ok]
    return base + med


def check_frame(rows, n_lines, min_share=FRAME_MIN_SEEN):
    """Share of the lines with an eligible crossed row that have a seen eligible row; refuses below ``min_share``
    (a detector frame origin or a delay that does not match the data turns every row into a miss)."""
    if not n_lines:
        return np.nan
    line = np.asarray(rows["line"])
    crossed = np.asarray(rows["eligible"]) & (np.asarray(rows["dbar"]) == 0)
    want = np.unique(line[crossed])
    if not len(want):
        raise ValueError(f"none of {n_lines} lines has an eligible crossed row: check detector_z0_mm (the reco "
                         "geometry's detector frame origin), the delay and the t0 window")
    share = float(np.isin(want, line[np.asarray(rows["seen"]) & np.asarray(rows["eligible"])]).mean())
    if share < min_share:
        raise ValueError(f"only {share:.0%} of the lines with an eligible crossed row have a seen row: "
                         "detector_z0_mm (the reco geometry's detector frame origin) or the delay does not match")
    return share


def flag_dead_periods(rows, period, min_rows=DEAD_MIN_ROWS):
    """Marks ``dead_period`` the rows of every (``period``, channel) with at least ``min_rows`` eligible rows and no
    pulse at all (a channel or FEB off for that period: conditions, not response) and removes them from
    ``eligible``. ``period`` [n_rows] is an integer label, such as the subrun. Returns the number of such groups."""
    key = np.asarray(period).astype(np.int64) * (int(np.max(rows["channel"], initial=0)) + 1) + rows["channel"]
    _, inv = np.unique(key, return_inverse=True)
    n_el = np.bincount(inv, np.asarray(rows["eligible"], float))
    n_seen = np.bincount(inv, np.asarray(rows["seen"], float))
    dead = (n_el >= min_rows) & (n_seen == 0)
    rows["dead_period"] = dead[inv]
    rows["eligible"] = np.asarray(rows["eligible"]) & ~rows["dead_period"]
    return int(dead.sum())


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


DIGI_PERIOD_NS = 12.5          # Offline CRVConditions/inc/CRVDigitizationPeriod.hh
DIGI_BR = ["crvdigis.adc", "crvdigis.time", "crvdigis.barId", "crvdigis.SiPMId", "crvdigis.ROC", "crvdigis.FEB",
           "crvdigis.FEBchannel"]
PULSE_FIT_BR = ["crvpulses.pulseHeight", "crvpulses.pulseBeta", "crvpulses.pulseFitChi2"]
DIGI_DTYPES = dict(d_line=np.int64, d_channel=np.int64, d_roc=np.int16, d_feb=np.int16, d_febch=np.int16,
                   d_t0=np.float32, d_len=np.int16, d_first=np.int64, d_adc=np.int16, d_matched=np.bool_,
                   p_digi=np.int64, p_digi_dt=np.float32, p_digi_ncand=np.int8, p_height=np.float32,
                   p_beta=np.float32, p_fitchi2=np.float32)
DIGI_MAX_DT_NS = 50.0          # largest distance of a pulse time from its digi's sample span (CRVTime offsets)


def split_digis(evt, channel, time, period_ns=DIGI_PERIOD_NS, tol=0.25):
    """Digis of EventNtuple's ``crvdigis.`` branch, which holds one entry per ADC sample, digi after digi, samples in
    order (CrvInfoHelper::FillCrvDigiInfoCollections; time = (startTDC + k) x period). A digi starts where the event
    or the channel changes or the time step is not one period (within ``tol`` periods). Two digis of one SiPM that
    follow each other without a gap become one longer digi (their samples are contiguous). The step is computed in
    float64 whatever the input dtype. Returns (first sample index, number of samples) per digi."""
    evt, channel = np.asarray(evt), np.asarray(channel)
    t = np.asarray(time, np.float64)
    n = len(t)
    if not (len(evt) == len(channel) == n):
        raise ValueError("split_digis: evt, channel and time must have one entry per sample")
    new = np.ones(n, bool)
    if n > 1:
        new[1:] = (evt[1:] != evt[:-1]) | (channel[1:] != channel[:-1]) | \
            (np.abs(np.diff(t) - period_ns) > tol * period_ns)
    first = np.flatnonzero(new)
    return first, np.diff(np.append(first, n))


def match_pulses_to_digis(p_evt, p_channel, p_time, d_evt, d_channel, d_t0, d_len, period_ns=DIGI_PERIOD_NS,
                          max_dt_ns=DIGI_MAX_DT_NS):
    """The digi of each pulse: among the digis of its event and channel, the one whose sample span
    [t0, t0 + len x period) is nearest to the pulse time (distance 0 inside), if within ``max_dt_ns``. Reco pulse
    times carry the CRVTime offset and digi times do not, hence the tolerance. Ties go to the digi whose span centre
    is nearer. Distances are computed in float64. Returns (digi index or -1, number of digis of the pulse's event
    and channel within ``max_dt_ns``)."""
    p_evt, p_channel = np.asarray(p_evt, np.int64), np.asarray(p_channel, np.int64)
    pt = np.asarray(p_time, np.float64)
    d_evt, d_channel = np.asarray(d_evt, np.int64), np.asarray(d_channel, np.int64)
    t0 = np.asarray(d_t0, np.float64)
    t1 = t0 + np.asarray(d_len, np.float64) * period_ns
    span = max(int(d_channel.max(initial=0)), int(p_channel.max(initial=0))) + 1
    dkey, pkey = d_evt * span + d_channel, p_evt * span + p_channel
    order = np.lexsort((t0, dkey))
    sk = dkey[order]
    lo, hi = np.searchsorted(sk, pkey, "left"), np.searchsorted(sk, pkey, "right")
    best = np.full(len(pt), -1, np.int64)
    best_d = np.full(len(pt), np.inf)
    best_c = np.full(len(pt), np.inf)
    ncand = np.zeros(len(pt), np.int64)
    for k in range(int((hi - lo).max(initial=0))):
        has = lo + k < hi
        j = order[np.where(has, lo + k, 0)]
        dist = np.where(has, np.maximum(np.maximum(t0[j] - pt, pt - t1[j]), 0.0), np.inf)
        cen = np.abs(pt - 0.5 * (t0[j] + t1[j]))
        ncand += dist <= max_dt_ns
        better = (dist < best_d) | ((dist == best_d) & (cen < best_c))
        best = np.where(better, j, best)
        best_d = np.where(better, dist, best_d)
        best_c = np.where(better, cen, best_c)
    best[best_d > max_dt_ns] = -1
    return best, ncand


def crvonly_dump(tree, *, window_ns=40.0, require_3d=True, chunk=50_000, entry_stop=None, log=None, digis=False,
                 digi_max_dt_ns=DIGI_MAX_DT_NS):
    """Seed lines and in-time first pulses of the CRV-only lines of one EventNtuple tree (every pulse kept).

    Per kept event (a z line through EX/T2 and, with ``require_3d``, an x line through T1/taggers): the crvline seed
    in the y = 0 form (``LINE_KEYS``, t0 from ``t_ex`` at the EX mid-plane: the PE-weighted mean time of the chosen EX
    cluster's first pulses; ``t_coinc_ex`` is the crvcoincs time, about 40 ns earlier), the line fit quality, run /
    subrun / event. Per pulse of a kept event: every top-sector and tagger pulse within ``window_ns`` of the EX cluster
    time (first and later pulses, clustered or not; the rows use the first ones), with its channel, PE, time,
    sequenceIndex, crvHitIndex and whether it is in a chosen line cluster (``p_chosen``: the seed's own pulses, for
    ``in_seed`` and ``leave_one_out_rows``). The rows' t0 window must not exceed ``window_ns``.

    ``digis`` (stage K5, needs an EventNtuple made with ``crv.fillDigis: true``): also the ADC samples of every digi
    of a kept event whose span overlaps the pulse window widened by ``digi_max_dt_ns`` (``d_matched``: it holds a
    kept pulse, ``match_pulses_to_digis``; unmatched ones are digis where reco made no kept pulse), one copy per digi.
    Per digi: ``d_line``, ``d_channel``, ``d_roc``, ``d_feb``, ``d_febch``, ``d_t0`` (time of the first sample in the
    digitizer frame: no CRVTime offset), ``d_len``, ``d_first`` (index of the first sample in ``d_adc``, int16 ADC
    counts with the pedestal) and ``d_matched``. Per pulse: ``p_digi`` (-1: no digi within ``digi_max_dt_ns``),
    ``p_digi_dt`` (pulse time - d_t0: the pulse's position in its digi plus its channel's CRVTime offset, NaN without
    a digi), ``p_digi_ncand`` (digis within the tolerance; > 1: ambiguous) and the reco fit's ``p_height``,
    ``p_beta``, ``p_fitchi2``. Pulse and line times carry the CRVTime offsets of the conditions the reco ran with;
    subtract the channel's CRVTime offset (CRV conditions of that run) to put a pulse in the digi frame."""
    import awkward as ak

    from . import bars as G
    from . import crvline as CL

    n = tree.num_entries if entry_stop is None else min(entry_stop, tree.num_entries)
    keys = set(tree.keys(recursive=True))
    if not any(k == "crvpulses.crvHitIndex" or k.endswith("/crvpulses.crvHitIndex") for k in keys):
        raise KeyError("EventNtuple has no crvpulses.crvHitIndex (EventNtuple >= v06_12_00 needed)")
    if digis and not any(k == "crvdigis.adc" or k.endswith("/crvdigis.adc") for k in keys):
        raise KeyError("EventNtuple has no crvdigis.adc: make it with crv.fillDigis: true (and crv.digisTag: CrvDigi)")
    E = {k: [] for k in ("run", "subrun", "event", *LINE_KEYS, "chi2z", "nz", "chi2x", "nx", "t_ex", "t_coinc_ex",
                         "pe_ex", "has_T1", "has_T2", "has_TAG")}
    P = {k: [] for k in ("p_line", "p_channel", "p_pe", "p_time", "p_seq", "p_hit", "p_chosen")}
    D = {k: [] for k in ("d_line", "d_channel", "d_roc", "d_feb", "d_febch", "d_t0", "d_len", "d_first", "d_adc",
                         "d_matched")}
    PD = ("p_digi", "p_digi_dt", "p_digi_ncand", "p_height", "p_beta", "p_fitchi2")
    for k in PD:
        P[k] = []
    n_kept = n_events = n_unclustered = 0
    n_digis = n_samples = n_digi_samples_in = n_ambiguous = 0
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
        if digis:
            dg = _chunk_digis(tree, start, stop, newidx, t_ex, window_ns, evt[sel], P["p_channel"][-1],
                              flat["crvpulses.time"][sel], digi_max_dt_ns, n_digis, n_samples)
            for k in D:
                D[k].append(dg[k])
            for k in ("p_digi", "p_digi_dt", "p_digi_ncand"):
                P[k].append(dg[k])
            pf = tree.arrays(PULSE_FIT_BR, entry_start=start, entry_stop=stop)
            for k, b in zip(("p_height", "p_beta", "p_fitchi2"), PULSE_FIT_BR):
                P[k].append(ak.to_numpy(ak.flatten(pf[b]))[sel].astype(np.float32))
            n_digis += len(dg["d_line"])
            n_samples += len(dg["d_adc"])
            n_digi_samples_in += dg["n_in"]
            n_ambiguous += int((dg["p_digi_ncand"] > 1).sum())
        n_kept += len(kev)
        if log:
            log(f"# entries {start}-{stop}: {len(kev)} lines kept of {nev} events")
    if not digis:
        for k in PD:
            del P[k]
        D = {}
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in {**E, **P, **D}.items()}
    if digis:
        for k, dt in DIGI_DTYPES.items():
            out[k] = out[k].astype(dt)
        out["digi_period_ns"] = np.float64(DIGI_PERIOD_NS)
        out["digi_max_dt_ns"] = np.float64(digi_max_dt_ns)
        out["n_digi_samples_kept_events"] = np.int64(n_digi_samples_in)
        out["n_pulses_ambiguous_digi"] = np.int64(n_ambiguous)
    out["n_events"] = np.int64(n_events)
    out["n_unclustered"] = np.int64(n_unclustered)
    out["window_ns"] = np.float64(window_ns)
    out["require_3d"] = np.bool_(require_3d)
    return out


def _chunk_digis(tree, start, stop, newidx, t_ex, window_ns, p_evt, p_channel, p_time, max_dt_ns, digi_offset,
                 sample_offset):
    """One chunk's digis for crvonly_dump: split the kept events' samples, match the kept pulses, keep every digi
    that holds a kept pulse or overlaps the widened pulse window, once each."""
    import awkward as ak

    kept = np.flatnonzero(newidx >= 0)
    da = tree.arrays(DIGI_BR, entry_start=start, entry_stop=stop)[newidx >= 0]     # kept events before flattening
    cnt = ak.to_numpy(ak.num(da["crvdigis.adc"]))
    s_evt = np.repeat(kept, cnt)
    fl = {k: ak.to_numpy(ak.flatten(da[k])) for k in DIGI_BR}
    s_ch = (4 * fl["crvdigis.barId"] + fl["crvdigis.SiPMId"]).astype(np.int64)
    s_t = fl["crvdigis.time"]
    first, length = split_digis(s_evt, s_ch, s_t)
    d_evt = s_evt[first]
    t0 = np.asarray(s_t[first], np.float64)
    t1 = t0 + length * DIGI_PERIOD_NS
    pd, nc = match_pulses_to_digis(p_evt, p_channel, p_time, d_evt, s_ch[first], t0, length, max_dt_ns=max_dt_ns)
    matched = np.zeros(len(first), bool)
    matched[pd[pd >= 0]] = True
    te = np.asarray(t_ex, np.float64)[d_evt]
    inwin = (t1 > te - window_ns - max_dt_ns) & (t0 < te + window_ns + max_dt_ns)
    used = np.flatnonzero(matched | inwin)
    remap = np.full(len(first), -1, np.int64)
    remap[used] = np.arange(len(used))
    L = length[used]
    offs = np.concatenate([[0], np.cumsum(L)[:-1]]).astype(np.int64) if len(used) else np.zeros(0, np.int64)
    take = np.repeat(first[used] - offs, L) + np.arange(int(L.sum()))
    a = np.asarray(fl["crvdigis.adc"], np.float64)[take]
    if np.any(a != np.round(a)) or np.any(np.abs(a) > np.iinfo(np.int16).max):
        raise ValueError("crvdigis.adc values are not int16 ADC counts")
    ix = np.where(pd >= 0, pd, len(first))               # a sentinel slot for unmatched pulses (also when no digis)
    fu = first[used]
    return dict(d_line=newidx[d_evt[used]].astype(np.int64), d_channel=s_ch[fu],
                d_roc=fl["crvdigis.ROC"][fu].astype(np.int16), d_feb=fl["crvdigis.FEB"][fu].astype(np.int16),
                d_febch=fl["crvdigis.FEBchannel"][fu].astype(np.int16), d_t0=t0[used].astype(np.float32),
                d_len=L.astype(np.int16), d_first=sample_offset + offs, d_adc=a.astype(np.int16),
                d_matched=matched[used],
                p_digi=np.append(digi_offset + remap, -1)[ix].astype(np.int64),
                p_digi_dt=(np.asarray(p_time, np.float64) - np.append(t0, np.nan)[ix]).astype(np.float32),
                p_digi_ncand=np.minimum(nc, 127).astype(np.int8), n_in=int(len(s_evt)))


# ---------------------------------------------------------------------------------------------------------------------
# CLI

def _load_conditions(path, nchan):
    """Status bit masks and the uncalibrated mask (a ``missing`` CRVSiPM / CRVTime entry or a NaN pedestal) of the
    geometry's channels from a ``crv_conditions`` CSV."""
    from .crv_conditions import load_csv
    c = load_csv(path)
    if len(c["status"]) < nchan:
        raise ValueError("conditions CSV must cover all geometry channels")
    uncal = ((c["missing"][:nchan] & 0b11) != 0) | ~np.isfinite(c["pedestal"][:nchan])
    return c["status"][:nchan].astype(np.int64), uncal


def _load_delays(path, nchan):
    z = np.load(path)
    d = np.asarray(z["channel_delay_ns"], float)
    if d.shape != (nchan,):
        raise ValueError(f"{path}: channel_delay_ns must have one value per geometry channel ({nchan})")
    return d


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="CRV-only seed lines + in-time pulses of one EventNtuple (every pulse kept)")
    d.add_argument("ntuple")
    d.add_argument("out", help="output NPZ (detector data: keep private)")
    d.add_argument("--window-ns", type=float, default=40.0)
    d.add_argument("--allow-2d", action="store_true", help="keep z-only lines (no T1/tagger x line; they give no rows)")
    d.add_argument("--entry-stop", type=int, default=None)
    d.add_argument("--digis", action="store_true",
                   help="also the ADC samples of the digis near the kept pulses (K5; needs crv.fillDigis: true)")
    d.add_argument("--digi-max-dt-ns", type=float, default=DIGI_MAX_DT_NS,
                   help="largest pulse distance from its digi's sample span")
    d.add_argument("--chunk", type=int, default=50_000, help="entries per chunk (lower it with --digis)")
    t = sub.add_parser("trkdump", help="tracker lines + their events' pulses of one EventNtuple (TrkCrvMatch)")
    t.add_argument("ntuple")
    t.add_argument("counters", help="counters file (sector names)")
    t.add_argument("out", help="output NPZ (detector data: keep private)")
    t.add_argument("--inbounds-only", action="store_true", help="lines from in-bounds crossings only")
    r = sub.add_parser("rows", help="per-SiPM rows from a crvonly dump or a tracker-line NPZ")
    r.add_argument("lines", help="NPZ with LINE_KEYS and p_* pulse arrays (dump or trkdump)")
    r.add_argument("counters", help="extracted_v04 counters file")
    r.add_argument("conditions", help="per-channel conditions CSV of the input's run (crv_conditions)")
    r.add_argument("out")
    r.add_argument("--detector-z0-mm", type=float, required=True,
                   help="the reco geometry's mu2e.detectorSystemZ0 (24171 extracted v04, 22935 v05/v06)")
    dl = r.add_mutually_exclusive_group(required=True)
    dl.add_argument("--delay-ns", type=float, help="one delay for every channel (base of --channel-delays)")
    dl.add_argument("--delays-in", help="NPZ with channel_delay_ns per channel, from another sample (--delays-out)")
    r.add_argument("--channel-delays", action="store_true",
                   help="per-channel delays from a wide first pass, cross-fitted: each half of the lines (by index "
                        "parity) uses the delays of the other half")
    r.add_argument("--delays-out", help="write the delays of the whole sample's wide pass (for --delays-in)")
    r.add_argument("--leave-one-out", action="store_true",
                   help="CRV-only: refit the seed without each probe layer, line time from the other sectors")
    r.add_argument("--allow-clustered-only", action="store_true")
    r.add_argument("--allow-multi-run", action="store_true",
                   help="accept input spanning runs (the conditions CSV must hold for all of them)")
    r.add_argument("--t0-from-pulses", action="store_true",
                   help="profile each row's line time from the other sectors' pulses (on for CRV-only dumps)")
    r.add_argument("--t0-window-ns", type=float, default=None,
                   help="t0 profile and wide-pass window (default 50, at most the dump window)")
    r.add_argument("--t0-min-pulses", type=int, default=T0_MIN_PULSES)
    r.add_argument("--neighbours", type=int, default=0,
                   help="rows for n bars each side of a crossed bar (tracker lines)")
    r.add_argument("--dead-min-rows", type=int, default=DEAD_MIN_ROWS,
                   help="flag (subrun, channel) with this many eligible rows and no pulse (0: off)")
    r.add_argument("--min-frame-share", type=float, default=FRAME_MIN_SEEN)
    for knob, default in (("margin-mm", 2.0), ("threshold-pe", 5.0), ("time-window-ns", 10.0),
                          ("speed-mm-ns", 140.0)):
        r.add_argument(f"--{knob}", type=float, default=default)
    args = parser.parse_args(argv)
    if args.cmd == "dump":
        import uproot
        with uproot.open(args.ntuple) as root:
            out = crvonly_dump(root["EventNtuple/ntuple"], window_ns=args.window_ns, require_3d=not args.allow_2d,
                               entry_stop=args.entry_stop, log=print, digis=args.digis,
                               digi_max_dt_ns=args.digi_max_dt_ns, chunk=args.chunk)
        np.savez_compressed(args.out, **out)
        print(f"wrote {args.out}: {len(out['x0'])} lines from {int(out['n_events'])} events, {len(out['p_line'])} "
              f"pulses ({int(out['n_unclustered'])} unclustered pulses in the input)")
        if args.digis:
            print(f"  digis: {len(out['d_line'])} digis, {len(out['d_adc'])} samples; "
                  f"{int((out['p_digi'] >= 0).sum())} of {len(out['p_digi'])} pulses matched, "
                  f"{int(out['n_pulses_ambiguous_digi'])} ambiguous")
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
    nchan = 4 * geom.nbars
    with open(counters) as stream:
        present = readout.sensor_mask(geom, geometry.parse_simpleconfig(stream.read()))
    status, uncal = _load_conditions(args.conditions, nchan)
    z = dict(np.load(args.lines))
    n_lines = len(z["x0"])
    is_dump = "t_ex" in z
    if args.leave_one_out and "p_chosen" not in z:
        raise SystemExit("--leave-one-out needs a CRV-only dump (p_chosen)")
    t0 = args.t0_from_pulses or is_dump or args.leave_one_out
    if t0 and not args.t0_from_pulses:
        print("# CRV-only dump: line time profiled from the pulses (the seed time carries the mean propagation delay)")
    dump_window = float(z["window_ns"]) if "window_ns" in z else None
    t0w = args.t0_window_ns if args.t0_window_ns is not None else min(50.0, dump_window or 50.0)
    if dump_window is not None and t0w > dump_window:
        raise SystemExit(f"--t0-window-ns {t0w} is wider than the dump's pulse window {dump_window}")
    runs = np.unique(z["run"]) if "run" in z else np.zeros(0)
    if len(runs) > 1 and not args.allow_multi_run:
        raise SystemExit(f"input spans runs {runs.tolist()}: give one run per conditions CSV (or --allow-multi-run)")
    n_nox = int((~np.isfinite(z["x0"]) | ~np.isfinite(z["sx"])).sum())
    if n_nox:
        print(f"# {n_nox} lines without an x line (--allow-2d dumps) give no rows")
    kw = dict(detector_z0_mm=args.detector_z0_mm, margin_mm=args.margin_mm, threshold_pe=args.threshold_pe,
              speed_mm_ns=args.speed_mm_ns, allow_clustered_only=args.allow_clustered_only, t0_from_pulses=t0,
              t0_window_ns=t0w, t0_min_pulses=args.t0_min_pulses, neighbours=args.neighbours, uncalibrated=uncal)
    lines = {k: z[k] for k in LINE_KEYS}
    group = None
    if args.delays_in:
        delay, source = _load_delays(args.delays_in, nchan), "file"
    else:
        delay, source = args.delay_ns, "scalar"
    if args.channel_delays or args.delays_out:
        wide = sipm_rows(geom, lines, z, present, status, time_window_ns=t0w, delay_ns=delay, **kw)
        check_frame(wide, n_lines, args.min_frame_share)
        if args.delays_out:
            np.savez(args.delays_out, channel_delay_ns=channel_delays(wide, nchan, delay),
                     run=runs, n_lines=np.int64(n_lines))
        if args.channel_delays:
            fold = np.arange(n_lines) % 2
            delay = np.stack([channel_delays(wide, nchan, delay, use=fold[wide["line"]] != f) for f in (0, 1)])
            group, source = fold, f"crossfit({source})"
    make = leave_one_out_rows if args.leave_one_out else sipm_rows
    rows = make(geom, lines, z, present, status, time_window_ns=args.time_window_ns, delay_ns=delay,
                delay_group=group, **kw)
    share = check_frame(rows, n_lines, args.min_frame_share)
    for k in ("run", "subrun", "event"):
        if k in z:
            rows[k] = z[k][rows["line"]]
    n_dead = 0
    if args.dead_min_rows > 0:
        period = rows["subrun"] if "subrun" in rows else np.zeros(len(rows["line"]), np.int64)
        n_dead = flag_dead_periods(rows, period, args.dead_min_rows)
    rows["delay_source"] = np.array(source)
    rows["frame_share"] = np.float64(share)
    rows["leave_one_out"] = np.bool_(args.leave_one_out)
    np.savez_compressed(args.out, **rows)
    print(f"wrote {args.out}: {len(rows['channel'])} sensor rows, {int(rows['eligible'].sum())} eligible, "
          f"{int(rows['seen'].sum())} seen, {int(rows['ambiguous'].sum())} ambiguous, {int(rows['in_seed'].sum())} "
          f"in the seed, {int((~rows['calibrated']).sum())} uncalibrated, {n_dead} dead (subrun, channel); "
          f"delays {source}; frame share {share:.2f}")


if __name__ == "__main__":
    main()
