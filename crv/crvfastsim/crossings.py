"""CRV bar crossings: the generic slab method of mu2efastsim.crossings applied to the CRV bar boxes.

V0 found every bar axis-aligned and none rotated, so a bar is the box center +- halflen (geometry.py). A moved
geometry with module rotations (geometry ``axes``, align.bars.moved_geometry) has rotated bars: they are found with
the box that encloses them (geometry.bounds), then each such crossing is cut to the rotated bar by the slab method in
the bar's own frame; crossings of unrotated bars are unchanged bit for bit.
"""
import numpy as np

from mu2efastsim import crossings as _core
from mu2efastsim.crossings import HAVE_JAX, slab_crossings  # noqa: F401  (re-exported for the CRV code and tests)

from . import geometry as _G


def bar_bounds(geom):
    """(lo, hi) of every bar's Mu2e-axis-aligned box (enclosing for rotated bars; geometry.bounds)."""
    return _G.bounds(geom)


def oriented(origin, direction, geom, x):
    """Crossing rows ``x`` (track, bar, t_in, t_out, path) found with the enclosing boxes, cut to the rotated bars of
    ``geom``: t_in, t_out from the slab method in the bar frame (rotation preserves the line parameter), rows that miss
    the rotated bar dropped. Rows of unrotated bars, and every row without geometry ``axes``, are returned as they are."""
    if getattr(geom, "axes", None) is None or not len(x):
        return x
    rot = _G.rotated_bars(geom)
    ib = x[:, 1].astype(np.int64)
    r = np.flatnonzero(rot[ib])
    if not len(r):
        return x
    it, b = x[r, 0].astype(np.int64), ib[r]
    A = np.asarray(geom.axes)[b]
    h = _G.half_local(geom)[b]
    o = np.sum(A * (np.asarray(origin)[it] - np.asarray(geom.center)[b])[:, None, :], -1)
    d = np.sum(A * np.asarray(direction)[it][:, None, :], -1)
    inv = 1.0 / np.where(d == 0.0, 1e-300, d)
    t1, t2 = (-h - o) * inv, (h - o) * inv
    t_in = np.maximum(np.minimum(t1, t2).max(1), 0.0)
    t_out = np.maximum(t1, t2).min(1)
    x = x.copy()
    x[r, 2], x[r, 3], x[r, 4] = t_in, t_out, t_out - t_in
    keep = np.ones(len(x), bool)
    keep[r] = t_out > t_in
    return x[keep]


def crossings(origin, direction, geom, chunk: int = 32768, backend=None, per_module_above=1000):
    """Sparse crossings with the CRV bars: rows (track index, bar index, t_in, t_out, path length).

    Geometries with more than per_module_above bars (Run 1A 1,280; Run 2 5,344) are cut in two levels: tracks against
    the (sector, module) boxes, then each track against the bars of the modules it enters only (same rows, same order;
    the [tracks, bars] slab array of the full CRV would be ~10 GB per chunk)."""
    lo, hi = bar_bounds(geom)
    if geom.nbars <= per_module_above:
        return oriented(origin, direction, geom, _core.crossings(origin, direction, lo, hi, chunk=chunk, backend=backend))
    mod = geom.sector.astype(np.int64) * 1000 + geom.module
    um, inv = np.unique(mod, return_inverse=True)
    mlo = np.full((len(um), 3), np.inf)
    mhi = np.full((len(um), 3), -np.inf)
    np.minimum.at(mlo, inv, lo)
    np.maximum.at(mhi, inv, hi)
    mx = _core.crossings(origin, direction, mlo, mhi, chunk=chunk, backend=backend)      # (track, module) pairs
    if not len(mx):
        return np.zeros((0, 5))
    bars_of = np.argsort(inv, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(um)))]
    it_m, im = mx[:, 0].astype(np.int64), mx[:, 1].astype(np.int64)
    cnt = start[im + 1] - start[im]
    it = np.repeat(it_m, cnt)
    ib = bars_of[np.repeat(start[im], cnt) + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
    out = []
    for s in range(0, len(it), 1 << 22):
        a, b = it[s:s + (1 << 22)], ib[s:s + (1 << 22)]
        o, d = origin[a], direction[a]
        inv_d = 1.0 / np.where(d == 0.0, 1e-300, d)
        t1, t2 = (lo[b] - o) * inv_d, (hi[b] - o) * inv_d
        t_in = np.maximum(np.minimum(t1, t2).max(1), 0.0)
        t_out = np.maximum(t1, t2).min(1)
        k = t_out > t_in
        out.append(np.stack([a[k], b[k], t_in[k], t_out[k], t_out[k] - t_in[k]], 1))
    x = np.concatenate(out)
    return oriented(origin, direction, geom, x[np.lexsort((x[:, 1], x[:, 0]))])
