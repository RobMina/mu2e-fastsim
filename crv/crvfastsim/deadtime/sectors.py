"""Coincidence sector from its position and sector type (EventNtuple crvcoincs carry no sector number).

A coincidence position is a PE-weighted mean of its counters, so it lies inside its sector's counter volume; the
sector is the one of the coincidence's sector type whose box (the union of its counters, axis-aligned in Mu2e
coordinates) is closest, distance 0 inside. Counter centres would not do: counters are metres long and a coincidence
lies anywhere along them.
"""
from __future__ import annotations

import numpy as np

from .. import geometry as G

# EventNtuple positions are in the detector frame (tracker centre); Mu2e = detector + DETECTOR_ORIGIN.
DETECTOR_ORIGIN = np.array([-3904.0, 0.0, 10171.0])

# Layers a stock coincidence needs (k of 4): 4 in T1, E, U and D, else 3.


def stock_k(name):
    return 4 if name == "T1" or name.startswith(("E", "U", "D")) else 3


class SectorMap:
    """Sector names, types and counter centres of an Offline counters file (e.g. crv_counters_v09.txt)."""

    def __init__(self, counters):
        path = G.find_counters(counters)
        cfg = G.parse_simpleconfig(open(path).read())
        geo = G.from_offline_config(path)
        self.names = list(cfg["crs.sectorNames"])
        self.types = np.array([int(cfg[f"crs.sectorType{n}"]) for n in self.names], np.int64)
        self.k = np.array([stock_k(n) for n in self.names], np.int64)
        self.center = np.asarray(geo.center, float)
        self.bar_sector = np.asarray(geo.sector, np.int64)
        h = np.asarray(geo.halflen, float)                       # Mu2e x, y, z half lengths
        self.halflen = h
        ns = len(self.names)
        self.lo = np.full((ns, 3), np.inf)
        self.hi = np.full((ns, 3), -np.inf)
        np.minimum.at(self.lo, self.bar_sector, self.center - h)
        np.maximum.at(self.hi, self.bar_sector, self.center + h)

    def assign(self, pos, stype, max_dist=300.0, frame="detector"):
        """[n] sector index (-1 when no sector of that type lies within max_dist mm of the point). frame: "detector"
        (EventNtuple) or "mu2e"."""
        pos = np.asarray(pos, float).reshape(-1, 3) + (DETECTOR_ORIGIN if frame == "detector" else 0.0)
        stype = np.asarray(stype, np.int64)
        out = np.full(len(pos), -1, np.int64)
        for t in np.unique(stype):
            secs = np.flatnonzero((self.types == t) & np.isfinite(self.lo[:, 0]))
            sel = np.flatnonzero(stype == t)
            if len(secs) == 0 or len(sel) == 0:
                continue
            p = pos[sel][:, None, :]
            gap = np.maximum(np.maximum(self.lo[secs][None] - p, p - self.hi[secs][None]), 0.0)
            d = np.linalg.norm(gap, axis=2)                       # [n, nsec of this type]
            j = np.argmin(d, axis=1)
            out[sel] = np.where(d[np.arange(len(sel)), j] < max_dist, secs[j], -1)
            tie = np.flatnonzero((d <= 0.0).sum(axis=1) > 1)     # inside overlapping sector boxes (staggered ends)
            if len(tie):
                out[sel[tie]] = self._nearest_bar(pos[sel[tie]], np.isin(self.bar_sector, secs))
        return out

    def _nearest_bar(self, pts, bar_mask, chunk=2048):
        """Sector of the counter box nearest each point (distance 0 inside), among the bars in bar_mask."""
        bars = np.flatnonzero(bar_mask)
        lo, hi = self.center[bars] - self.halflen[bars], self.center[bars] + self.halflen[bars]
        out = np.empty(len(pts), np.int64)
        for a in range(0, len(pts), chunk):
            p = pts[a:a + chunk, None, :]
            g = np.maximum(np.maximum(lo[None] - p, p - hi[None]), 0.0)
            out[a:a + chunk] = self.bar_sector[bars[np.argmin((g * g).sum(axis=2), axis=1)]]
        return out

    def annotate(self, coinc, frame="detector"):
        """Add sector and k to a skim's coinc dict (in place) and return it."""
        coinc["sector"] = self.assign(coinc["pos"], coinc["stype"], frame=frame)
        coinc["k"] = np.where(coinc["sector"] >= 0, self.k[np.maximum(coinc["sector"], 0)], 3)
        return coinc
