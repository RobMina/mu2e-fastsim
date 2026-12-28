"""K4: the optical-model parameters of the CRV photon tables as tangents of the expected-response forward (stage K4 of
the calibration-from-data plan, the optical Fisher scan).

The stock lookup tables are photon-transport results for one optical model. scint-fibre-fastsim's path records
(``core.reweight``, route R-W) reweight that transport exactly to other values of its 16 optical parameters
(``reweight.PARAMS``: bulk absorption, fibre attenuation, TiO2 and end reflectivities, quantum yields, PDE scale,
scintillation and WLS decay times). ``reweight.table_tangents`` gives per table bin the derivative of the log arrival
probability and of the normalised delay distribution in each parameter, from two independent halves of the records
(even and odd records; step A of the scan, a CPU job over the records). This module turns those per-bin derivatives
into tangents of the forward's table arrays (``scintfibrefastsim.response.expected_jax.ExpectedTable.tangent``), one
per parameter and half, for the counter tables the KPP top sectors read:

====================  =========================  ===========================================================
table                 records (counter)          sectors
====================  =========================  ===========================================================
``6000_0``            ``EX_6000_0_f1p8``         EX (1.8 mm fibre)
``2370_1``            ``T1_2370_1``              T1 (reflector at the far end)
``3200_0``            ``T2_3200_0``              T2
====================  =========================  ===========================================================

Relative derivatives carry over from the records to a table made from another sample of the same model: the yield
moves by prob x d log prob, the delay CDF by the cumulative change of the delay distribution. The scintillation table
gets the full delay-shape tangent (the forward's time histogram reads it); the two Cerenkov tables get the yield and the
mean-delay channel only (the forward reads only their counts and mean times).

Parameters are taken per unit of log theta (``relative``, default): d / d log theta = theta0 d / d theta, so the
information is in relative units for every parameter. A parameter with theta0 = 0 (``refl_reflector`` on the counters
without a reflector) has no relative tangent there; the records cannot reweight a decision with probability 0.

Noise: a tangent estimated from records carries their sampling noise, and information chained through one estimate is
biased upward by its variance. :func:`unbiased_block` replaces the optical block by the symmetrised cross product of the
two halves, whose expectation is the information of the exact tangent; the optical-nuisance couplings take the mean of
the halves.
"""
from __future__ import annotations

import json
import os

import numpy as np

COUNTERS = {"6000_0": "EX_6000_0_f1p8", "2370_1": "T1_2370_1", "3200_0": "T2_3200_0"}
SOURCES = ("scint", "ckscint", "ckfiber")        # sim types 0, 1, 2 (scintfibrefastsim.response.arrivals.TABLES)
HALVES = ("A", "B")


def load(directory, counter):
    """The step-A tangents of one counter: dict per source of the npz arrays (``tangents_s<st>.npz`` in
    ``directory/<records counter name>``) plus ``keys`` and ``theta0`` (from the records' metadata)."""
    base = os.path.join(directory, COUNTERS.get(counter, counter))
    out = {}
    for st, src in enumerate(SOURCES):
        z = np.load(os.path.join(base, f"tangents_s{st}.npz"))
        out[src] = {k: z[k] for k in z.files if k not in ("meta", "keys")}
        keys = tuple(str(k) for k in z["keys"])
        meta = json.loads(str(z["meta"]))
        th = [b["theta0"] for b in meta["blocks"].values()]
        if any(t != th[0] for t in th):
            raise ValueError(f"{base}: blocks of sim type {st} have different theta0")
        out["keys"], out["theta0"], out["target"] = keys, th[0], meta.get("target")
    return out


def names(keys, halves=HALVES):
    """Global parameter names of the tangent columns: ``opt.<half>.<key>`` (halves outer)."""
    return [f"opt.{h}.{k}" for h in halves for k in keys]


def table_tangents(et, tg, half, relative=True):
    """Tangents of ``et.arrays`` (one per key of ``tg``, in key order) from the step-A tangents ``tg`` of the counter
    whose table ``et`` holds (:func:`load`), half ``half``. Checks the bin counts."""
    import jax
    import jax.numpy as jnp
    keys = tg["keys"]
    out = []
    for i, k in enumerate(keys):
        s = float(tg["theta0"][k]) if relative else 1.0
        tot = None
        for src in SOURCES:
            t = tg[src]
            N = int(np.asarray(et.timed[src]._yield).shape[0])
            if t[f"dlog_{half}"].shape[0] != N:
                raise ValueError(f"{src}: the tangents have {t[f'dlog_{half}'].shape[0]} bins, the table {N}")
            dlog = s * t[f"dlog_{half}"][:, i]
            if src == "scint":
                tan = et.tangent(src, dlog, s * np.asarray(t[f"dpmf_{half}"][:, :, i], np.float64))
            else:
                tan = et.tangent(src, dlog)
                prob = np.asarray(et.timed[src]._yield, np.float64)[:, 0]
                y = tan["mean"][src]["yield_"]
                tan["mean"][src]["yield_"] = y.at[:, 1].add(jnp.asarray(prob * s * t[f"dmd_{half}"][:, i], y.dtype))
            tot = tan if tot is None else jax.tree_util.tree_map(jnp.add, tot, tan)
        out.append(tot)
    return out


def forward_tangents(tables, directory, dtype="float64", relative=True, halves=HALVES, keys=None):
    """(names, {table name: [tangent pytrees in names order]}) for the forward's tables ``tables`` (name -> photon
    table) that have records; ``keys`` (default all) a subset of the parameters."""
    from scintfibrefastsim.response import expected_jax as EJ
    per = {}
    allkeys = None
    for tname, L in tables.items():
        if tname not in COUNTERS:
            continue
        tg = load(directory, tname)
        if keys is not None:
            idx = [tg["keys"].index(k) for k in keys]
            tg = dict(tg, keys=tuple(keys))
            for src in SOURCES:
                tg[src] = {k: (v[..., idx] if k.startswith(("dlog_", "dmd_", "dpmf_")) else v)
                           for k, v in tg[src].items()}
        if allkeys is None:
            allkeys = tg["keys"]
        elif tg["keys"] != allkeys:
            raise ValueError("counters with different parameter lists")
        et = EJ.ExpectedTable(L, dtype)
        per[tname] = [t for h in halves for t in table_tangents(et, tg, h, relative)]
    if allkeys is None:
        raise ValueError(f"no table of {sorted(tables)} has records (known: {sorted(COUNTERS)})")
    return names(allkeys, halves), per


def unbiased_block(H, gnames, keys, halves=HALVES):
    """The information matrix with the optical block free of the tangent noise bias, from ``H`` over ``gnames`` that
    holds the columns of both halves (:func:`names`): the optical block is the symmetrised cross product of the halves
    (H_AB + H_BA) / 2, the couplings to the other parameters the mean of the halves. Returns (H' over
    ``other + opt.<key>``, its names). The noise bias the single-half blocks carry is (H_AA + H_BB) / 2 - (H_AB +
    H_BA) / 2 (a diagnostic: large where the records do not resolve a parameter)."""
    H = np.asarray(H, float)
    gi = {n: i for i, n in enumerate(gnames)}
    ia = [gi[f"opt.{halves[0]}.{k}"] for k in keys]
    ib = [gi[f"opt.{halves[1]}.{k}"] for k in keys]
    opt = set(ia) | set(ib)
    io = [i for i in range(len(gnames)) if i not in opt]
    Hoo = H[np.ix_(io, io)]
    Hop = 0.5 * (H[np.ix_(io, ia)] + H[np.ix_(io, ib)])
    Hpp = 0.5 * (H[np.ix_(ia, ib)] + H[np.ix_(ib, ia)])
    out = np.block([[Hoo, Hop], [Hop.T, Hpp]])
    return out, [gnames[i] for i in io] + [f"opt.{k}" for k in keys]


__all__ = ["COUNTERS", "SOURCES", "HALVES", "load", "names", "table_tangents", "forward_tangents", "unbiased_block"]
