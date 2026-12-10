"""Step re-binning: stock CRV energy deposits re-assigned to a design's counters (the per-design deadtime route that
needs no new transport).

Each CrvStep (start and end points, energy, times) is cut into ``m`` equal pieces; every piece is placed in the
design counter that contains its midpoint (rectangular box, or triangular prism for ``orient`` != 0) and pieces in no
counter are dropped. Energy and time are shared linearly along the step.

Validity: the deposits stay where the stock transport put them, so the result is close to a re-simulation only when
the design keeps scintillator where stock has it (finer counters, other profiles, counter or module offsets inside
the stock module envelope). Scintillator in new places (extra layers, moved modules) sees no deposits; absorber or
shielding changes are not modelled. ``coverage`` reports the fraction of stock deposit energy kept, the
first check of a design's eligibility.
"""
from __future__ import annotations

import numpy as np



SAMPLE_MM = 100.0   # spacing of the candidate sample points along each counter's length


def _samples(dg, step=SAMPLE_MM):
    """Points along every counter's length axis (spacing <= step, ends included) and the counter of each point. A
    point in a counter lies within step / 2 along the length (and its half width and thickness across) of one of its
    counter's samples, so counter centres alone (metres apart on long counters) are not used as candidates."""
    L = dg.halflen[:, 2]
    n = np.maximum(np.ceil(2 * L / step).astype(np.int64), 1) + 1
    bar = np.repeat(np.arange(dg.nbars), n)
    first = np.r_[0, np.cumsum(n)[:-1]]
    f = (np.arange(len(bar)) - np.repeat(first, n)) / np.repeat(n - 1, n).clip(1) * 2 - 1      # -1 .. 1
    f = np.where(np.repeat(n, n) == 1, 0.0, f)
    ldir = dg.axes[dg.sector[bar], 2]
    return dg.center[bar] + (f * L[bar])[:, None] * ldir, bar


def _candidates(dg, pts, k):
    """[n, k'] candidate counters of each point: the counters of its k nearest length samples (repeats allowed)."""
    from scipy.spatial import cKDTree
    key = id(dg)
    cache = _candidates.__dict__.setdefault("cache", {})
    if key not in cache or cache[key][0] is not dg:
        sp, sb = _samples(dg)
        cache.clear()
        cache[key] = (dg, cKDTree(sp), sb)
    _, tree, sb = cache[key]
    kk = min(k, len(sb))
    _, idx = tree.query(pts, k=kk)
    return sb[idx.reshape(len(pts), kk)]


def locate(dg, pts, k=16, dtype=np.float64, k_first=4):
    """[n] design counter containing each Mu2e point [n, 3] (-1: none). The counters of the k nearest length samples
    (_samples) are tested: first the k_first nearest, then all k for the points still unplaced."""
    pts = np.asarray(pts, dtype)
    out = np.full(len(pts), -1, np.int64)
    if len(pts) == 0:
        return out
    if 0 < k_first < k:
        out = _locate_in(dg, pts, _candidates(dg, pts, k_first), out, dtype)
        rest = np.flatnonzero(out < 0)
        if len(rest):
            out[rest] = _locate_in(dg, pts[rest], _candidates(dg, pts[rest], k), out[rest], dtype)
        return out
    return _locate_in(dg, pts, _candidates(dg, pts, k), out, dtype)


def _locate_in(dg, pts, cand, out, dtype):
    """out with each unplaced point (-1) set to the first candidate counter [n, k'] that contains it."""
    tri = dg.triangle
    for j in range(cand.shape[1]):
        b = cand[:, j]
        todo = out < 0
        if not todo.any():
            break
        b_t = b[todo]
        ax = dg.axes[dg.sector[b_t]].astype(dtype)                       # [n, 3, 3]
        d = np.einsum("nij,nj->ni", ax, pts[todo] - dg.center[b_t].astype(dtype))
        h = dg.halflen[b_t].astype(dtype)
        inside = np.all(np.abs(d) <= h, axis=1)
        if tri.any():
            o = np.where(tri[b_t], dg.orient[b_t], 0).astype(dtype)
            t = o * d[:, 0] / h[:, 0]                                      # +1 at the apex, -1 at the base
            inside &= (o == 0) | (np.abs(d[:, 1]) <= h[:, 1] * (1 - t) / 2)
        hit = np.flatnonzero(todo)[inside]
        out[hit] = b_t[inside]
    return out


def rebin(steps, dg, m=4, k=16, dtype=np.float64, split_mm=0.0):
    """Steps re-assigned to dg's counters. steps: dict of arrays x0, y0, z0, x1, y1, z1, t0, t1, edep and any per-step
    keys to carry (e.g. ev, sp, pdg). Returns (pieces dict with bar, sector, layer, x, y, z, t, edep and the carried
    keys, coverage = kept / total energy). Each step is cut into m pieces; with split_mm > 0 only steps longer than
    split_mm are (shorter ones keep one piece at their midpoint: almost all pool steps are sub-mm)."""
    a = np.stack([np.asarray(steps[c], dtype) for c in ("x0", "y0", "z0")], 1)
    b = np.stack([np.asarray(steps[c], dtype) for c in ("x1", "y1", "z1")], 1)
    n = len(a)
    if split_mm > 0:
        mi = np.where(np.linalg.norm(b - a, axis=1) > split_mm, m, 1)
    else:
        mi = np.full(n, m)
    src = np.repeat(np.arange(n), mi)
    first = np.cumsum(mi) - mi
    f = ((np.arange(len(src)) - first[src]) + 0.5) / mi[src]             # piece midpoints along the step
    f = f.astype(dtype)
    pts = a[src] + f[:, None] * (b - a)[src]
    bar = locate(dg, pts, k, dtype)
    ok = bar >= 0
    e = np.asarray(steps["edep"], dtype)
    t0 = np.asarray(steps["t0"], dtype)
    t1 = np.asarray(steps["t1"], dtype)
    t1 = np.where(np.isnan(t1), t0, t1)                                   # pool steps without a post-step time
    tt = t0[src] + f * (t1 - t0)[src]
    out = dict(bar=bar[ok], sector=dg.sector[bar[ok]], layer=dg.layer[bar[ok]], x=pts[ok, 0], y=pts[ok, 1],
               z=pts[ok, 2], t=tt[ok], edep=(e[src] / mi[src])[ok], step=src[ok])
    for key, v in steps.items():
        if key in ("x0", "y0", "z0", "x1", "y1", "z1", "t0", "t1", "edep", "bar"):
            continue
        v = np.asarray(v)
        if v.shape[:1] == (n,):
            out[key] = v[src[ok]]
    tot = float(e.sum())
    return out, (float(out["edep"].sum()) / tot if tot > 0 else float("nan"))


def coverage(steps, dg, m=4, k=16, by_sector_of=None):
    """Fraction of stock deposit energy that lands in dg's counters, in total and per stock sector (by_sector_of
    [nsteps]: stock sector name of each step)."""
    pieces, tot = rebin(steps, dg, m, k)
    if by_sector_of is None:
        return dict(total=tot)
    e = np.asarray(steps["edep"], float)
    sec = np.asarray(by_sector_of)
    kept = np.bincount(pieces["step"], weights=pieces["edep"], minlength=len(e))
    per = {}
    for s in np.unique(sec):
        msk = sec == s
        per[str(s)] = float(kept[msk].sum() / e[msk].sum()) if e[msk].sum() > 0 else float("nan")
    return dict(total=tot, sector=per)
