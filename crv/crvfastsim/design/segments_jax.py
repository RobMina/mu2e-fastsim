"""Bar crossings of line segments for the design scoring, on the JAX device (veto.sector_crossings' counterpart for
below-plane replica polylines: below.crossings with backend "jax").

Each line runs o + t d with a window t in [t0, t1) (t1 = inf: a straight line). Per sector, in the sector frame:
  1. one kernel over all lines and all sectors: slab test against each sector's bar box, so a sector only sees the
     lines that can reach it (veto.sector_crossings' prefilter);
  2. per sector, the candidate lines padded to a bucket size: slab test against the sector's bars (grown by GROW_MM),
     a crossing where t_out > max(t_in, 0) that overlaps the line's window (widened by WINDOW_PAD_MM), and the first
     `capacity` of them per line (lax.top_k on the entry) brought back to the host.
Only [lines, capacity] rows leave the device, not the dense [lines, bars] slab matrices that dominate the numpy path.
The device only nominates candidates (a superset); the host recomputes each candidate's slab in float64 from the
dtype-rounded inputs exactly as veto.sector_crossings' kernel does (mu2efastsim.crossings), builds local entry and
exit and clips prisms the same way, and below.crossings applies the window on the clipped entry, so the rows are those
of the numpy path in both dtypes. A line with more than `capacity` candidates in one sector is redone on the numpy path
(no truncation).
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

CAPACITY = 16          # crossings kept per line and sector (overflow: the line goes to the numpy path)
WINDOW_PAD_MM = 1.0    # the device keeps crossings within this of the window; the host applies it exactly
GROW_MM = 0.05         # device boxes grown by this, so its candidates (float32 too) are a superset of the exact rows
BUCKET = 4096          # candidate lines per sector padded to a multiple of this (few shapes, few recompiles)
_TINY = 1e-30


def _slab(o, d, lo, hi):
    inv = 1.0 / jnp.where(d == 0, _TINY, d)
    a = (lo[None] - o[:, None]) * inv[:, None]
    b = (hi[None] - o[:, None]) * inv[:, None]
    return jnp.minimum(a, b).max(-1), jnp.maximum(a, b).min(-1)


@partial(jax.jit, static_argnames=("dtype",))
def _sector_reach(o, d, t0, t1, A, lo, hi, dtype):
    """[nsec, n] bool: the window of each line meets each sector's bar box (A [nsec, 3, 3] rows = sector axes)."""
    o, d = o.astype(dtype), d.astype(dtype)
    hp = jax.lax.Precision.HIGHEST                 # no TF32 / bf16 passes on GPUs: full float32 / float64
    ol = jnp.einsum("sij,nj->sni", A.astype(dtype), o, precision=hp)
    dl = jnp.einsum("sij,nj->sni", A.astype(dtype), d, precision=hp)

    def one(oo, dd, l_, h_):
        ti, to = _slab(oo, dd, l_[None].astype(dtype), h_[None].astype(dtype))
        ti, to = ti[:, 0], to[:, 0]
        return (to > jnp.maximum(ti, 0)) & (to >= t0.astype(dtype) - WINDOW_PAD_MM) & \
            (ti < t1.astype(dtype) + WINDOW_PAD_MM)
    return jax.vmap(one)(ol, dl, lo, hi)


@partial(jax.jit, static_argnames=("dtype", "capacity"))
def _sector_bars(o, d, t0, t1, valid, lo, hi, dtype, capacity):
    """Lines (sector frame) against the sector's bars: (bar [n, k], t_in [n, k], ok [n, k], count [n])."""
    o, d = o.astype(dtype), d.astype(dtype)
    ti, to = _slab(o, d, lo.astype(dtype), hi.astype(dtype))
    ti = jnp.maximum(ti, 0)
    hit = (to > ti) & (to >= t0.astype(dtype)[:, None] - WINDOW_PAD_MM) & \
        (ti < t1.astype(dtype)[:, None] + WINDOW_PAD_MM) & valid[:, None]
    k = min(capacity, lo.shape[0])
    _, bar = jax.lax.top_k(-jnp.where(hit, ti, jnp.inf), k)
    ok = jnp.take_along_axis(hit, bar, axis=1)
    return bar, jnp.take_along_axis(ti, bar, axis=1), ok, hit.sum(1)


def _pad(n, step=BUCKET):
    return max(step, -(-n // step) * step)


def sector_crossings(dg, origin, direction, t0=None, t1=None, dtype=np.float64, capacity=CAPACITY):
    """veto.sector_crossings on the device for lines with windows [t0, t1) (None: whole lines): (idx [m, 2] track,
    bar; pos [m, 6] local entry, exit). Rows are those of veto.sector_crossings restricted to crossings whose device
    entry is within WINDOW_PAD_MM of the window (the caller applies the window exactly, below.crossings)."""
    from . import veto as V
    from mu2efastsim import crossings as XC
    origin = np.asarray(origin, dtype)
    direction = np.asarray(direction, dtype)
    n = len(origin)
    t0 = np.zeros(n) if t0 is None else np.asarray(t0, np.float64)
    t1 = np.full(n, np.inf) if t1 is None else np.asarray(t1, np.float64)
    jdt = jnp.float64 if np.dtype(dtype) == np.float64 else jnp.float32
    secs = [s for s in range(len(dg.sector_names)) if (dg.sector == s).any()]
    if not n or not secs:
        return np.zeros((0, 2), np.int64), np.zeros((0, 6), dtype)
    A = np.stack([dg.axes[s] for s in secs])
    blo, bhi, bars_of, cens, hls = [], [], [], [], []   # sector boxes (grown), bars, local centres and half lengths
    for s in secs:
        bars = np.flatnonzero(dg.sector == s)
        c = (dg.center[bars] @ dg.axes[s].T).astype(dtype)
        h = dg.halflen[bars].astype(dtype)
        bars_of.append(bars), cens.append(c), hls.append(h)
        blo.append((c - h).min(0) - GROW_MM), bhi.append((c + h).max(0) + GROW_MM)
    npad = _pad(n)
    op = np.zeros((npad, 3)); op[:n] = origin
    dp = np.ones((npad, 3)); dp[:n] = direction
    t0p = np.zeros(npad); t0p[:n] = t0
    t1p = np.full(npad, -np.inf); t1p[:n] = t1                    # padding rows: empty window
    with np.errstate(invalid="ignore"):
        reach = np.asarray(_sector_reach(op, dp, t0p, np.where(np.isinf(t1p), 1e30 * np.sign(t1p), t1p),
                                         A, np.asarray(blo, np.float64), np.asarray(bhi, np.float64), jdt))[:, :n]
    idx, pos = [], []
    for j, s in enumerate(secs):
        tk = np.flatnonzero(reach[j])
        if not len(tk):
            continue
        Am = dg.axes[s].astype(dtype)
        c, h, bars = cens[j], hls[j], bars_of[j]
        lo, hi = c - h, c + h
        O, D = origin @ Am.T, direction @ Am.T                   # all lines, as veto.sector_crossings (same rounding)
        _, box = V._box_hits(O[tk], D[tk], lo.min(0), hi.max(0))   # and its sector-box prefilter in dtype
        tk = tk[box]
        if not len(tk):
            continue
        o, d = O[tk], D[tk]
        m = len(tk)
        mp = _pad(m)
        ol = np.zeros((mp, 3), dtype); ol[:m] = o
        dl = np.ones((mp, 3), dtype); dl[:m] = d
        valid = np.zeros(mp, bool); valid[:m] = True
        w0 = np.zeros(mp); w0[:m] = t0[tk]
        w1 = np.full(mp, 1e30); w1[:m] = np.minimum(t1[tk], 1e30)
        bar, ti, ok, cnt = (np.asarray(x) for x in _sector_bars(ol, dl, w0, w1, valid, lo - GROW_MM, hi + GROW_MM,
                                                                 jdt, capacity))
        bar, ti, ok, cnt = bar[:m], ti[:m], ok[:m], cnt[:m]
        over = np.flatnonzero(cnt > capacity)
        r, k = np.nonzero(ok & (cnt <= capacity)[:, None])
        it, ib = r, bar[r, k].astype(np.int64)
        if len(over):                                             # overflow: those lines on the numpy path
            x = XC.crossings(o[over], d[over], lo, hi)
            if len(x):
                it = np.r_[it, over[x[:, 0].astype(np.int64)]]
                ib = np.r_[ib, x[:, 1].astype(np.int64)]
        if not len(it):
            continue
        # exact rows as veto.sector_crossings: the row's own slab in float64 from the dtype-rounded inputs, as
        # mu2efastsim.crossings computes it, then local entry / exit in dtype
        oo, dd = o[it], d[it]
        o64, d64 = oo.astype(np.float64), dd.astype(np.float64)
        inv = 1.0 / np.where(d64 == 0.0, 1e-300, d64)
        a_, b_ = (lo[ib].astype(np.float64) - o64) * inv, (hi[ib].astype(np.float64) - o64) * inv
        tin = np.maximum(np.minimum(a_, b_).max(1), 0.0)
        tout = np.maximum(a_, b_).min(1)
        keep = tout > tin
        it, ib, oo, dd, tin, tout = it[keep], ib[keep], oo[keep], dd[keep], tin[keep], tout[keep]
        order = np.lexsort((ib, it))
        it, ib, oo, dd, tin, tout = it[order], ib[order], oo[order], dd[order], tin[order], tout[order]
        p_in = oo + dd * tin[:, None].astype(dtype) - c[ib]
        p_out = oo + dd * tout[:, None].astype(dtype) - c[ib]
        gi = tk[it]
        if dg.orient is not None:
            p_in, p_out, okp = V.clip_prisms(p_in, p_out, h[ib], dg.orient[bars[ib]])
            gi, ib, p_in, p_out = gi[okp], ib[okp], p_in[okp], p_out[okp]
        idx.append(np.stack([gi, bars[ib]], 1))
        pos.append(np.concatenate([p_in, p_out], 1))
    if not idx:
        return np.zeros((0, 2), np.int64), np.zeros((0, 6), dtype)
    return np.concatenate(idx), np.concatenate(pos).astype(dtype)
