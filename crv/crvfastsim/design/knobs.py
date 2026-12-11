"""The crv_design knob parsers the simulation shares with the kit: coincidence groups, the finder's time window and
slope windows from their kit params. No numpy at import (the kit's parameter checks run without it)."""
from __future__ import annotations

import re

COINC_GROUPS = ("sector_type",)          # coinc_groups values (empty = every sector alone)
TIME_WINDOWS = ("stock", "offline_mc")  # time_window values (empty = no time window; offline_mc adds the MC terms)
WINDOW_SECTORS = {"window_side": ("R", "L"), "window_top": ("T",)}   # param -> stock sector-name initials


def coincidence_groups(mode, counters):
    """fom.FomConfig.coincidence_groups from the coinc_groups param: () when empty, Offline's sector-type grouping
    of the counters file for "sector_type"."""
    if not mode:
        return ()
    if mode not in COINC_GROUPS:
        raise ValueError(f"crv_design: coinc_groups {mode!r}: expected one of {COINC_GROUPS} or empty")
    from . import fom
    return fom.sector_type_groups(counters)


def time_window(mode, pairs):
    """fom.FomConfig.time_window from the time_window and window_* params: None when empty; "stock" with each
    sector's max_dt, the window_* values (ns, "k=v" pairs, empty = stock) replacing it in the sectors whose stock
    parent starts with the param's initials (veto.TimeWindowConfig.type_windows); "offline_mc" the same plus the
    timing terms only Offline's MC has (veto.OFFLINE_MC: per-FEB digitisation phase, DB offsets), to compare with
    Offline references."""
    vals = {}
    for kv in pairs:
        k, _, v = kv.partition("=")
        if k not in WINDOW_SECTORS:
            raise ValueError(f"crv_design: unknown window param {k!r}")
        if v not in ("", "None"):
            vals[k] = float(v)
            if not vals[k] > 0:
                raise ValueError(f"crv_design: {k} must be > 0 ns, got {v}")
    if not mode:
        if vals:
            raise ValueError(f"crv_design: {sorted(vals)} need a time_window")
        return None
    if mode not in TIME_WINDOWS:
        raise ValueError(f"crv_design: time_window {mode!r}: expected one of {TIME_WINDOWS} or empty")
    from . import veto as V
    extra = V.OFFLINE_MC if mode == "offline_mc" else {}
    return V.TimeWindowConfig(type_windows=tuple((init, vals[k]) for k, inits in WINDOW_SECTORS.items() if k in vals
                                                 for init in inits), **extra)


_SLOPE = re.compile(r"^([A-Z][A-Za-z0-9]*)=([-+]?\d+(?:\.\d*)?):([-+]?\d+(?:\.\d*)?)$")


def slope_windows(text):
    """fom.FomConfig.slope_windows from the slope_windows param, checked without numpy: () when empty; else
    "SECTOR=MIN:MAX" items, comma-separated (e.g. "T3=-6:6"), each replacing that stock sector's finder slope window
    (Offline's minSlope / maxSlope, dz per layer step over the layer pitch). Raises ValueError."""
    out = []
    for it in (x.strip() for x in (text or "").split(",")):
        if not it:
            continue
        m = _SLOPE.match(it)
        if not m or not float(m.group(2)) < float(m.group(3)):
            raise ValueError(f"crv_design: slope window {it!r}: expected SECTOR=MIN:MAX with MIN < MAX, e.g. T3=-6:6")
        out.append((m.group(1), float(m.group(2)), float(m.group(3))))
    names = [n for n, _, _ in out]
    if len(set(names)) != len(names):
        raise ValueError("crv_design: slope_windows names each sector once")
    return tuple(out)
