"""Deadtime of a CRV design point without a muon sample: the design rate model calibrated on the stock ladder.

``evaluate(design, ctx, calibration, rung)`` builds the design and the nominal layout, computes the per-sector rate
terms of ``design.deadtime`` and returns its deadtime with per-sector and per-group values and each sector's k
source. ``calibration`` is a schema-2 block, a path to one, or the output of ``python -m crvfastsim.deadtime.scan``
(which holds one block per rung; pick it with ``rung``). Placed layouts (fillers, segments) go through
``design.fom.evaluate`` with the same calibration; their filler sectors join their parent's terms and group there.
"""
from __future__ import annotations

import dataclasses
import json
import os

import numpy as np

from ..design import deadtime as DT
from ..design import fom as F
from ..design import module as M
from ..design import veto as V

RUNG_DEFAULT = "qualB"


def load_calibration(cal, rung=RUNG_DEFAULT):
    """A schema-2 (or schema-1) calibration dict from a dict or JSON path; scan outputs give the block of ``rung``."""
    if isinstance(cal, (str, os.PathLike)):
        with open(cal) as f:
            cal = json.load(f)
    if "calibration" in cal and isinstance(cal["calibration"], dict):
        cal = cal["calibration"]
    if rung in cal and isinstance(cal[rung], dict) and "sector" in cal[rung]:
        cal = cal[rung]
    if not any(k in cal for k in ("sector", "deadtime", "total")):
        raise ValueError(f"no calibration block for rung {rung!r}")
    return cal


def evaluate(design, ctx, calibration, rung=RUNG_DEFAULT, cfg=DT.DeadtimeConfig(), optics=None, nominal=None):
    """dict: deadtime, deadtime_sector, deadtime_group, k_source, rate_ratio, calibration_source, rung.
    design: design.module.Design; ctx: design.fom.Context (counters, sectors, cuts, tables); optics: OpticsConfig
    (default FomConfig's); nominal: a prebuilt nominal layout."""
    optics = optics or F.FomConfig().optics
    cal = load_calibration(calibration, rung)
    yields = {n: s.yield_per_mev for n, s in ctx.sectors.items()}
    dg = M.build(design, ctx.counters, yields)
    dg0 = nominal or M.build(M.Design(), ctx.counters, yields)
    names = dg.sector_names
    req = F._stock_required(ctx.cuts)
    thr0 = np.array([ctx.cuts[n].pe_threshold for n in names], np.float64)
    thr = np.full_like(thr0, design.pe_threshold) if design.pe_threshold is not None else thr0
    nom = optics if optics.table_mode == "scaled" else dataclasses.replace(optics, table_mode="scaled")
    _, ly_mev = F.light_yield(dg, ctx, optics)
    _, ly0_mev = F.light_yield(dg0, ctx, nom)
    terms = DT.sector_terms(dg, ctx.cuts, ly_mev, req, thr / thr0)
    terms0 = DT.sector_terms(dg0, ctx.cuts, ly0_mev, req)
    try:
        groups = DT.type_groups(ctx.counters)
    except (KeyError, OSError):
        groups = None
    out = DT.evaluate(terms, terms0, cfg, cal, groups=groups)
    out["rung"] = cal.get("rung", rung)
    out["coincidence"] = {n: int(V.required_layers(int(dg.n_layers[s]), req[n], design.coincidence_layers,
                                                   design.spare_layers)) for s, n in enumerate(names)}
    return out
