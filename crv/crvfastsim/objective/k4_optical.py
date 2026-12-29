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
the halves. Profiling the other parameters is quadratic in those couplings, so :func:`optical_report` profiles with the
cross product of the halves' couplings as well (the mean would bring back half the single-half noise there).

Step-A files (one per counter and sim type st = 0, 1, 2: ``<directory>/<records counter>/tangents_s<st>.npz``; written
by the scan's step-A driver with the arithmetic of ``scintfibrefastsim.core.reweight.table_tangents``, v6 counting),
at every table bin in the table's global bin order (N bins), for the halves h = A, B:

* ``nall_h`` [N]: reweighted arrivals at theta0; ``md_h`` [N]: their mean delay (1 ns bins, centre j);
* ``dlog_h`` [N, K]: d log nall / d theta_k (0 where nall_h is 0);
* ``dpmf_h`` [N, NT, K]: d of the normalised delay pmf on the 1 ns bins (sim type 0 only);
* ``dmd_h`` [N, K]: d of the mean delay, sum_j j dpmf_j over the NT bins (every sim type);
* ``gen`` [N]; ``keys`` [K]; ``meta`` (JSON): ``target`` (the records' target table or null) and per block
  ``theta0`` (the generating parameters).

The Cerenkov mean-delay tangent is taken over the records' NT bins while the table's mean delay uses its own D bins;
they differ by the delay mass past the table's last bin (below the stock writers' rounding, 1/510 per bin).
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
        this = dict(keys=keys, theta0=th[0], target=meta.get("target"))
        for k, v in this.items():               # the sim types of one counter share one parameter list and point
            if k in out and out[k] != v:
                raise ValueError(f"{base}: sim type {st} has another {k} ({v!r}) than sim type 0 ({out[k]!r})")
            out[k] = v
    return out


def names(keys, halves=HALVES):
    """Global parameter names of the tangent columns: ``opt.<half>.<key>`` (halves outer)."""
    return [f"opt.{h}.{k}" for h in halves for k in keys]


def table_tangents(et, tg, half, relative=True):
    """Tangents of ``et.arrays`` (one per key of ``tg``, in key order) from the step-A tangents ``tg`` of the counter
    whose table ``et`` holds (:func:`load`), half ``half``. Checks the bin counts. Each tangent is a pytree shaped like
    ``et.arrays`` with host arrays and None for the leaves it leaves at zero (``ChordForward`` keeps only the others),
    so only one dense tangent exists at a time."""
    import jax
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
                tan["mean"][src]["yield_"] = y.at[:, 1].add(np.asarray(prob * s * t[f"dmd_{half}"][:, i], y.dtype))
            tan = jax.tree_util.tree_map(np.asarray, tan)
            tot = tan if tot is None else jax.tree_util.tree_map(np.add, tot, tan)
        out.append(jax.tree_util.tree_map(lambda a: a if np.any(a) else None, tot))
    return out


def forward_tangents(tables, directory, dtype="float64", relative=True, halves=HALVES, keys=None, target=None):
    """(names, {table name: [tangent pytrees in names order]}) for the forward's tables ``tables`` (name -> photon
    table) that have records; ``keys`` (default all) a subset of the parameters. ``target``: the table the step-A
    tangents must have been taken at (None: the records' generating tables, as for the stock tables). Without
    ``relative`` the counters must share theta0 (one linearisation point per parameter)."""
    from scintfibrefastsim.response import expected_jax as EJ
    per = {}
    allkeys = th0 = None
    for tname, L in tables.items():
        if tname not in COUNTERS:
            continue
        tg = load(directory, tname)
        if tg["target"] != target:
            raise ValueError(f"{tname}: tangents taken at target {tg['target']!r}, expected {target!r}")
        if not relative:
            th = {k: tg["theta0"][k] for k in (keys or tg["keys"])}
            if th0 is not None and th != th0:
                raise ValueError(f"{tname}: theta0 {th} differs from another counter's {th0} (absolute units)")
            th0 = th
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
    H_BA) / 2 (a diagnostic: large where the records do not resolve a parameter). Every entry of H' is unbiased, but
    its inverse is not (profiling is quadratic in the couplings): :func:`optical_report` profiles without that bias."""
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


def optical_report(S, gnames, keys, fixed=(), halves=HALVES, n_weak=6):
    """Identifiability of the optical parameters from a combined information ``S`` over ``gnames`` (``k2_forecast
    .combine``: the scan nuisances profiled; the optical columns do not couple to them, so the split-half correction
    applies after it) holding both halves of each key. Parameters named in ``fixed`` (exact names or ``*suffix``
    patterns, e.g. ``*.log_atten``) are held fixed; the others are profiled.

    The other parameters are profiled with the cross product of the halves' couplings,
    F = H_pp,AB - (H_oA^T C H_oB + H_oB^T C H_oA) / 2 with C the profiled covariance of the others, unbiased in the
    tangent noise (the couplings of each half carry independent noise).

    Returns a dict: per key the marginal error ``sigma`` (relative units: of log theta), the conditional error
    ``sigma_cond`` with the other optical parameters fixed (the non-optical ones profiled), the noise ratio
    (single-half minus cross-half diagonal, over the cross-half one: the share of the single-half information that is
    record noise); the eigen-decomposition of the
    profiled optical information (eigenvalues ascending, 1 / sigma^2 of each direction, and the weakest ``n_weak``
    directions); ``indefinite``: the profiled cross-half block has a negative eigenvalue beyond rounding (the records
    do not resolve that direction: more records, or drop the parameters it loads on); ``unresolved``: keys whose
    profiled cross-half information is not positive (sigma inf, left out of the eigen-decomposition of the rest, their
    correlations NaN)."""
    from .k2_forecast import _stable_cov
    S = np.asarray(S, float)
    keys = [k for k in keys if f"opt.{halves[0]}.{k}" in gnames]
    gi = {n: i for i, n in enumerate(gnames)}
    ia = np.array([gi[f"opt.{halves[0]}.{k}"] for k in keys], int)
    ib = np.array([gi[f"opt.{halves[1]}.{k}"] for k in keys], int)
    single = 0.5 * (np.diag(S)[ia] + np.diag(S)[ib])

    def is_fixed(n):
        return any(n == f or (f.startswith("*") and n.endswith(f[1:])) for f in fixed)
    P = len(keys)
    opt = set(ia.tolist()) | set(ib.tolist())
    dS = np.diag(S)
    other = [i for i in range(len(gnames)) if i not in opt and not is_fixed(gnames[i]) and dS[i] > 0]
    Hoo = S[np.ix_(other, other)]
    HoA, HoB = S[np.ix_(other, ia)], S[np.ix_(other, ib)]
    Hpp = 0.5 * (S[np.ix_(ia, ib)] + S[np.ix_(ib, ia)])
    cov_oo = _stable_cov(Hoo)[0] if len(other) else np.zeros((0, 0))
    # the optical information with the others profiled: the cross product of the halves' couplings (the mean of the
    # halves would leave half a single half's noise variance, projected on the others, in the subtracted term)
    F = Hpp - 0.5 * (HoA.T @ cov_oo @ HoB + HoB.T @ cov_oo @ HoA)
    F = 0.5 * (F + F.T)
    fd = np.diag(F)
    ok = fd > 1e-300                                   # a key the records do not resolve: inf, the others go on
    sig = np.full(P, np.inf)
    cov = np.full((P, P), np.nan)
    indefinite = bool(np.any(fd < 0))
    if ok.any():
        Fk = F[np.ix_(ok, ok)]
        d = np.sqrt(fd[ok])
        ev, V = np.linalg.eigh(Fk / np.outer(d, d))
        indefinite |= bool(ev.min() < -1e-9 * max(ev.max(), 1e-300))
        pos = ev > 1e-12 * max(ev.max(), 1e-300)
        ck = (V[:, pos] / ev[pos]) @ V[:, pos].T / np.outer(d, d)
        sig[ok] = np.where(np.abs(V[:, ~pos]).max(1, initial=0) > 1e-3, np.inf, np.sqrt(np.clip(np.diag(ck), 0, None)))
        cov[np.ix_(ok, ok)] = ck
    evr, Vr = np.linalg.eigh(F)
    weak = [dict(info=float(evr[j]), sigma=float(1 / np.sqrt(evr[j])) if evr[j] > 0 else float("inf"),
                 direction={k: float(v) for k, v in zip(keys, Vr[:, j]) if abs(v) > 0.05})
            for j in range(min(n_weak, P))]
    cross = np.diag(Hpp)
    return dict(keys=keys, fixed=list(fixed), sigma={k: float(v) for k, v in zip(keys, sig)},
                sigma_cond={k: float(1 / np.sqrt(v)) if v > 0 else float("inf") for k, v in zip(keys, np.diag(F))},
                noise_ratio={k: float((a - c) / c) if c > 0 else float("inf") for k, a, c in zip(keys, single, cross)},
                eigenvalues=[float(x) for x in evr], weakest=weak, indefinite=indefinite,
                unresolved=[k for k, g in zip(keys, ok) if not g],
                correlation=(cov / np.outer(np.sqrt(np.abs(np.diag(cov))) + 1e-300,
                                            np.sqrt(np.abs(np.diag(cov))) + 1e-300)).tolist())


def main(argv=None):
    """``report OUT PARTIALS...``: combine K2 partials made with ``--table-tangents`` and write the optical report
    (JSON) for the variants: the K2 response parameters free, and with the per-module attenuation and T1 reflector
    fixed (the optical parameters then carry them)."""
    import argparse
    from . import k2_forecast as K
    ap = argparse.ArgumentParser(description=main.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("out")
    r.add_argument("partials", nargs="+")
    r.add_argument("--nominal")
    r.add_argument("--scale-to-lines", type=float, default=0.0)
    args = ap.parse_args(argv)
    import jax
    jax.config.update("jax_enable_x64", True)
    nom = K._nominal(args)
    parts = [K.load_partial(f) for f in args.partials]
    if args.scale_to_lines:
        parts = K.scale_partials(parts, args.scale_to_lines)
    keys = [n.split(".", 2)[2] for n in parts[0]["names"] if n.startswith(f"opt.{HALVES[0]}.")]
    if not keys:
        ap.error("the partials have no optical columns (run partial with --table-tangents)")
    comb = K.combine(parts, nom)
    free = np.asarray(comb["free"], bool)
    names = [n for n, f in zip(comb["names"], free) if f]
    S = np.asarray(comb["S"])[np.ix_(free, free)]
    out = dict(n_lines=int(sum(p["n_lines"] for p in parts)), n_rows=int(sum(p["n_rows"] for p in parts)),
               variants={"k2_response_free": optical_report(S, names, keys),
                         "atten_reflector_fixed": optical_report(S, names, keys,
                                                                 fixed=("*.log_atten", "*.log_reflector"))})
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1, allow_nan=True)
        fh.write("\n")


__all__ = ["COUNTERS", "SOURCES", "HALVES", "load", "names", "table_tangents", "forward_tangents", "unbiased_block",
           "optical_report"]


if __name__ == "__main__":
    main()
