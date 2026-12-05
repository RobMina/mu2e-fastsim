"""Coincidence sector from its position and sector type (EventNtuple crvcoincs carry no sector number).

A coincidence position is a PE-weighted mean of its counters, so it lies inside its sector's counter volume; the
sector is the one whose nearest counter centre (among sectors of the coincidence's sector type) is closest.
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

    def assign(self, pos, stype, max_dist=600.0, frame="detector"):
        """[n] sector index (-1 when no counter of that type lies within max_dist mm). frame: "detector"
        (EventNtuple) or "mu2e"."""
        from scipy.spatial import cKDTree
        pos = np.asarray(pos, float).reshape(-1, 3) + (DETECTOR_ORIGIN if frame == "detector" else 0.0)
        stype = np.asarray(stype, np.int64)
        out = np.full(len(pos), -1, np.int64)
        for t in np.unique(stype):
            bars = np.flatnonzero(self.types[self.bar_sector] == t)
            sel = np.flatnonzero(stype == t)
            if len(bars) == 0 or len(sel) == 0:
                continue
            d, i = cKDTree(self.center[bars]).query(pos[sel])
            out[sel] = np.where(d < max_dist, self.bar_sector[bars[i]], -1)
        return out

    def annotate(self, coinc, frame="detector"):
        """Add sector and k to a skim's coinc dict (in place) and return it."""
        coinc["sector"] = self.assign(coinc["pos"], coinc["stype"], frame=frame)
        coinc["k"] = np.where(coinc["sector"] >= 0, self.k[np.maximum(coinc["sector"], 0)], 3)
        return coinc
