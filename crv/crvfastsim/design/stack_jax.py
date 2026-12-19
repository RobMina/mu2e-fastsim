"""below.crossings and below.stack_reach (stock range_out, stack on) on the device, one call per block: the bar
crossings of the view's lines and replica segments inside their windows, the absorber and module-sheet crossings, the
range-out chain through them in path order, each bar's reach probability, |p| and kept fraction, and the gate's
(hep-simkernels framed_jax and rangeout_jax). Only the bar rows and the per-replica gate come back to the host, where
below._sub_tracks builds the Reach from them as stack_reach does from its host arrays.

The rows are below.crossings' (backend "jax") and stack_reach's absorber / sheet rows: the same candidate search and
the same float64 slab from the frame coordinates rounded to the scoring dtype. The device computes those coordinates,
the entry window, the chain and the probabilities itself, so values agree with the host path to rounding (an ulp of
a matrix product or a fused multiply-add), not bitwise; a row can only change where a line grazes a box within that
rounding. A capacity the block outgrows is a resource limit: the call is repeated with larger capacities
(framed_jax.next_caps), which later blocks keep.
"""
from __future__ import annotations

from functools import partial
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from hepsimkernels import framed_jax as FJ
from hepsimkernels import rangeout_jax as RJ
from hepsimkernels.device.shapes import bucket
from mu2efastsim import eloss, materials

jax.config.update("jax_enable_x64", True)

CHUNK = 4096           # (frame, line) pairs per candidate step
CAPACITY = 16          # first per-pair candidate capacity (segments_jax.CAPACITY)
GROW_MM = 0.05         # segments_jax.GROW_MM
WINDOW_PAD_MM = 1.0    # segments_jax.WINDOW_PAD_MM
_CAPS = {}             # kind -> (capacity, pair_cap, row_cap) high-water marks of this process (_learn)
_GEOMETRY = []         # recent (dg, dtype, Geometry)


class Geometry(NamedTuple):
    bars: object           # framed_jax.Frames of the bars, by sector (boxes rounded to the scoring dtype)
    bar_id: object         # [F, K] bar index of each slot (-1: padding)
    bar_c: object          # [F, K, 3] local centre (scoring dtype)
    bar_h: object          # [F, K, 3] local half lengths (scoring dtype)
    bar_orient: object     # [F, K] prism orientation (0: rectangle)
    bar_center: object     # [F, K, 3] float64 Mu2e centre
    bar_axes: object       # [F, 3, 3] float64 sector axes
    boxes: object          # framed_jax.Frames of the absorbers then the module sheets, by sector (float64)
    box_code: object       # [F2, K2] 1 absorber, 2 sheet
    tables: object         # rangeout_jax.RangeTables: polystyrene, the absorber material, G4_Al
    rho_code: object       # [3] g/cm3
    tg0: object            # polystyrene's own (T, range) table (|p| at the middle of a bar)
    rg0: object


def geometry(dg, dtype):
    """Device geometry of design dg for the scoring dtype (the recent ones kept per design object)."""
    for g_dg, g_dt, g in _GEOMETRY:
        if g_dg is dg and g_dt == np.dtype(dtype):
            return g
    from . import below as BL
    dtype = np.dtype(dtype)
    nb = len(dg.sector)
    lo, hi = np.zeros((nb, 3)), np.zeros((nb, 3))
    cl, hl = np.zeros((nb, 3), dtype), np.zeros((nb, 3), dtype)
    for s in range(len(dg.sector_names)):            # segments_jax.sector_crossings' bar frames, in dtype
        bars = np.flatnonzero(dg.sector == s)
        if not len(bars):
            continue
        c = (dg.center[bars] @ dg.axes[s].T).astype(dtype)
        h = dg.halflen[bars].astype(dtype)
        cl[bars], hl[bars], lo[bars], hi[bars] = c, h, c - h, c + h
    bf, fid, bid = FJ.frames(dg.axes, dg.sector, lo, hi)
    pad = np.maximum(bid, 0)
    orient = np.zeros(nb, np.int64) if dg.orient is None else np.asarray(dg.orient, np.int64)
    ssec, scen, shl = BL.module_sheets(dg)
    secs, blo, bhi, code = [], [], [], []
    for c_, (bs, bc, bh) in ((1, (dg.abs_sector, dg.abs_center, dg.abs_halflen)), (2, (ssec, scen, shl))):
        bs = np.asarray(bs, np.int64)
        lo_, hi_ = np.zeros((len(bs), 3)), np.zeros((len(bs), 3))
        for s in np.unique(bs):                      # segments_jax.box_paths' box frames, in float64
            boxes = np.flatnonzero(bs == s)
            c = np.asarray(bc, np.float64)[boxes] @ np.asarray(dg.axes[s], np.float64).T
            h = np.asarray(bh, np.float64)[boxes]
            lo_[boxes], hi_[boxes] = c - h, c + h
        secs.append(bs), blo.append(lo_), bhi.append(hi_), code.append(np.full(len(bs), c_))
    xf, _, xid = FJ.frames(dg.axes, np.concatenate(secs), np.concatenate(blo), np.concatenate(bhi))
    codes = np.concatenate(code).astype(np.int64)
    # no absorbers (absorber 0, one layer, counters only): no boxes either, and the padding frame's slots get code 0
    xcode = codes[np.maximum(xid, 0)] if len(codes) else np.zeros(np.shape(xid), np.int64)
    mlist = [materials.POLYSTYRENE, materials.get(dg.absorber_material), materials.get("G4_Al")]
    tabs = BL._tables(mlist)
    g = Geometry(bf, bid, cl[pad], hl[pad], np.where(bid >= 0, orient[pad], 0), np.asarray(dg.center, np.float64)[pad],
                 np.asarray(dg.axes, np.float64)[fid], xf, xcode, RJ.tables(tabs, BL._RANGE_CODE_OFFSET),
                 np.array([m.rho for m in mlist], np.float64), np.asarray(tabs[0][0]), np.asarray(tabs[0][1]))
    g = jax.tree_util.tree_map(jnp.asarray, g)
    _GEOMETRY.append((dg, np.dtype(dtype), g))
    del _GEOMETRY[:-4]
    return g


def _phi(z):
    """below._phi (Abramowitz-Stegun 7.1.26)."""
    x = jnp.abs(z) / jnp.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
        * jnp.exp(-x * x)
    return 0.5 * (1.0 + jnp.sign(z) * y)


def _interp(x, xp, fp):
    """np.interp's arithmetic: slope (fp[j+1] - fp[j]) / (xp[j+1] - xp[j]) times (x - xp[j]) plus fp[j], fp[j] at a
    grid point, the end values outside (xp increasing)."""
    n = xp.shape[0]
    j = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, n - 1)
    j1 = jnp.minimum(j + 1, n - 1)
    dx = jnp.where(j1 > j, xp[j1] - xp[j], 1.0)
    r = jnp.where(x == xp[j], fp[j], (fp[j1] - fp[j]) / dx * (x - xp[j]) + fp[j])
    return jnp.where(x < xp[0], fp[0], jnp.where(x >= xp[-1], fp[-1], r))


def _clip_prisms(a, b, half, orient):
    """hepsimkernels.convex.clip_prisms in the rows' dtype."""
    t, w = 2 * half[:, 0], 2 * half[:, 1]
    o = orient.astype(a.dtype)
    tri = o != 0
    lo, hi = jnp.zeros(a.shape[0], a.dtype), jnp.ones(a.shape[0], a.dtype)
    for s in (1.0, -1.0):
        nu, nv, h = o * w / 2, s * t, w * t / 4
        f0 = nu * a[:, 0] + nv * a[:, 1] - h
        f1 = nu * b[:, 0] + nv * b[:, 1] - h
        den = f0 - f1
        tau = f0 / jnp.where(den != 0, den, 1)
        lo = jnp.where(tri & (f0 > 0), jnp.where(f1 > 0, 2.0, jnp.maximum(lo, tau)), lo)
        hi = jnp.where(tri & (f0 <= 0) & (f1 > 0), jnp.minimum(hi, tau), hi)
    ab = b - a
    return a + lo[:, None] * ab, a + hi[:, None] * ab, hi > lo


def _proxy_entry_t(o, d, px):
    """fom.proxy_entry_t (float64)."""
    o = o - jnp.array([px["x"], px["y"], 0.0])
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2 * (o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1])
    c = o[:, 0] ** 2 + o[:, 1] ** 2 - px["r"] ** 2
    disc = b * b - 4 * a * c
    ok = (disc > 0) & (a > 0)
    t = jnp.where(ok, (-b - jnp.sqrt(jnp.maximum(disc, 0.0))) / jnp.where(a > 0, 2 * a, 1.0), jnp.inf)
    sq = jnp.sqrt(jnp.where(ok, disc, 0.0))
    t1, t2 = (-b - sq) / jnp.where(ok, 2 * a, 1), (-b + sq) / jnp.where(ok, 2 * a, 1)
    z1, z2 = o[:, 2] + t1 * d[:, 2], o[:, 2] + t2 * d[:, 2]
    hits = ok & (jnp.maximum(z1, z2) > px["z0"]) & (jnp.minimum(z1, z2) < px["z1"])
    return jnp.where(hits, jnp.maximum(t, 0.0), jnp.inf)


class Out(NamedTuple):
    line: object       # [rb] bar rows: line, bar, local entry / exit (scoring dtype), in crossing-table order
    bar: object
    pos: object
    n_rows: object
    rep: object        # [rb] bar elements in path order: replica, material path, P_reach, crossing row, kept
    m_in: object       # fraction, |p| at the middle
    P: object
    brow: object
    frac: object
    p_mid: object
    P_g: object        # [n_rep] gate reach probability and material path
    m_gate: object
    overflow: object   # (bars, boxes)
    bar_rows: object   # framed_jax.Rows counts for next_caps
    box_rows: object


@partial(jax.jit, static_argnames=("dtype", "bcaps", "xcaps", "n_rep", "prisms", "proxy", "straggle", "rho_poly"))
def _block(g, o, d, t0, t1, valid, p, rep, rep_proxy, dtype, bcaps, xcaps, n_rep, prisms, proxy, straggle, rho_poly):
    f64 = jnp.float64
    dt = jnp.dtype(dtype)
    hp = jax.lax.Precision.HIGHEST
    px = dict(proxy)
    # bar rows: below.crossings (the window on the clipped entry, below._row_t)
    B = FJ.windowed_crossings(g.bars, o, d, t0, t1, valid, coords=dtype, search=dtype, capacity=bcaps[0],
                              pair_cap=bcaps[1], row_cap=bcaps[2], chunk=CHUNK, grow=GROW_MM, pad=WINDOW_PAD_MM)
    c = g.bar_c[B.frame, B.box]
    p_in = B.o + B.d * B.t_in.astype(dt)[:, None] - c
    p_out = B.o + B.d * B.t_out.astype(dt)[:, None] - c
    ok = B.valid
    if prisms:
        p_in, p_out, okp = _clip_prisms(p_in, p_out, g.bar_h[B.frame, B.box], g.bar_orient[B.frame, B.box])
        ok = ok & okp
    cw = g.bar_center[B.frame, B.box] + jnp.einsum("mi,mij->mj", p_in.astype(f64), g.bar_axes[B.frame], precision=hp)
    t_row = jnp.einsum("mi,mi->m", cw - o[B.line], d[B.line], precision=hp)
    ok = ok & (t_row >= t0[B.line]) & (t_row < t1[B.line])
    rcap = ok.shape[0]
    n_rows = ok.sum(dtype=jnp.int32)
    (kr,) = jnp.nonzero(ok, size=rcap, fill_value=0)
    rv = jnp.arange(rcap) < n_rows
    bline, bbar = B.line[kr], g.bar_id[B.frame[kr], B.box[kr]]
    bpos = jnp.concatenate([p_in[kr], p_out[kr]], 1)
    bt = t_row[kr]
    bL = jnp.linalg.norm((p_out[kr] - p_in[kr]).astype(f64), axis=1)
    # absorber and sheet rows: stack_reach's (the window on t_in)
    X = FJ.windowed_crossings(g.boxes, o, d, t0, t1, valid, coords="float64", search=dtype, capacity=xcaps[0],
                              pair_cap=xcaps[1], row_cap=xcaps[2], chunk=CHUNK, grow=GROW_MM, pad=WINDOW_PAD_MM)
    okx = X.valid & (X.t_in >= t0[X.line]) & (X.t_in < t1[X.line]) & (X.t_out > X.t_in)
    # elements in path order per replica: (replica, t), ties bars < absorbers < sheets, then table order
    e_line = jnp.concatenate([bline, X.line])
    e_t = jnp.concatenate([bt, X.t_in])
    e_L = jnp.concatenate([bL, X.t_out - X.t_in])
    e_code = jnp.concatenate([jnp.zeros(rcap, jnp.int32), g.box_code[X.frame, X.box].astype(jnp.int32)])
    e_row = jnp.concatenate([jnp.arange(rcap, dtype=jnp.int32), jnp.full(X.valid.shape[0], -1, jnp.int32)])
    e_ok = jnp.concatenate([rv, okx])
    e_rep = jnp.where(e_ok, rep[e_line], n_rep).astype(jnp.int32)
    E = e_ok.shape[0]
    *_, perm = jax.lax.sort((e_rep, jnp.where(e_ok, e_t, jnp.inf), e_code, jnp.arange(E, dtype=jnp.int32)),
                            num_keys=4)
    s_rep, s_line, s_t, s_L, s_code, s_row = (x[perm] for x in (e_rep, e_line, e_t, e_L, e_code, e_row))
    count = jnp.zeros(n_rep + 1, jnp.int32).at[s_rep].add(1)[:n_rep]
    start = jnp.cumsum(count) - count
    ke = jnp.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU
    tp = _proxy_entry_t(o, d, px)
    inwin = jnp.isfinite(tp) & (tp >= t0) & (tp < t1) & valid
    t_px = jnp.full(n_rep, jnp.inf).at[jnp.where(inwin, rep, n_rep)].min(tp, mode="drop")
    ch = RJ.chain(g.tables, start, count, ke[s_line], s_L, s_code, g.rho_code[s_code], g.rho_code, t=s_t,
                  t_gate=t_px)
    m_stop = ch.m_stop
    sig = straggle * jnp.where(jnp.isfinite(m_stop), m_stop, 0.0)

    def p_reach(r, m):
        z = (m_stop[r] - m) / jnp.where(sig[r] > 0, sig[r], 1.0)
        return jnp.where(jnp.isinf(m_stop[r]), 1.0, jnp.where(sig[r] > 0, _phi(z), (m < m_stop[r]).astype(f64)))

    # bars in path order: reach, |p| at the middle of the traversed path, the stopping bar cut at the stop
    isb = (s_code == 0) & (s_rep < n_rep)
    (bi,) = jnp.nonzero(isb, size=rcap, fill_value=0)
    rb, m_in, R_in, L_b, brow = s_rep[bi], ch.m_in[bi], ch.r_in[bi], s_L[bi], s_row[bi]
    rb = jnp.where(rv, rb, 0)
    P_b = p_reach(rb, m_in)
    post = m_in >= jnp.where(jnp.isfinite(m_stop[rb]), m_stop[rb], jnp.inf)
    r_virt = jnp.maximum((m_stop[rb] + sig[rb] - m_in) * 10.0 / rho_poly, 0.5)
    Rb = jnp.where(post, r_virt, R_in)
    Leff = jnp.minimum(L_b, Rb)
    Ti = _interp(jnp.maximum(Rb - Leff / 2, 0.0), g.rg0, g.tg0)
    p_mid = jnp.sqrt(Ti ** 2 + 2 * eloss.MMU * Ti)
    frac = jnp.where(L_b > 0, Leff / jnp.where(L_b > 0, L_b, 1.0), 1.0)
    # gate: the CE-like region (its muon's line enters it) or, for lines that miss it, the end of the stack
    m_gate = jnp.where(rep_proxy, ch.m_gate, ch.m_total)
    allr = jnp.arange(n_rep)
    P_g = jnp.where(rep_proxy, jnp.where(jnp.isfinite(t_px), p_reach(allr, m_gate), 0.0),
                    jnp.where(ch.m_total > 0, p_reach(allr, m_gate), 1.0))
    cnt = lambda R: (R.count, R.n_pairs, R.most)                                        # noqa: E731
    return Out(bline, bbar, bpos, n_rows, rb, m_in, P_b, brow, frac, p_mid, P_g, m_gate,
               jnp.stack([B.overflow, X.overflow]), cnt(B), cnt(X))


def _caps(kind, n):
    """Capacities for a block of n (padded) lines: the high-water marks of the blocks so far, else a first guess that
    holds most blocks (an overflow reruns the block with larger ones)."""
    c = _CAPS.get(kind)
    return c if c is not None else (CAPACITY, max(-(-bucket(n) // CHUNK) * CHUNK, CHUNK), bucket(2 * n))


def _learn(kind, counts):
    """Raise kind's high-water capacities to what a block counted (count, n_pairs, most), with 25% headroom: the
    next blocks compact and sort that many slots, not the first guess's."""
    count, pairs, most = (int(x) for x in counts)
    pair_cap = max(-(-bucket(int(1.25 * pairs) + 1) // CHUNK) * CHUNK, CHUNK)
    tight = (bucket(max(int(1.25 * most) + 1, CAPACITY)), pair_cap, bucket(int(1.25 * count) + 1, lo=64))
    c = _CAPS.get(kind)
    _CAPS[kind] = tight if c is None else tuple(max(a, b) for a, b in zip(c, tight))


def crossings_reach(dg, tv, dtype):
    """(idx, pos, Reach): below.crossings and below.stack_reach (range_out, stack on) of a view with replica segments,
    on the device. idx [m, 2] (line, bar) and pos [m, 6] are the bar rows in crossing-table order."""
    from . import below as BL
    from . import fom as F
    from .. import transport as TR
    if tv.straight or tv.world is not None:
        raise ValueError("stack_jax.crossings_reach: a view with replica segments and no straight-line world")
    g = geometry(dg, dtype)
    n, n_rep = len(tv.p), tv.n_rep
    npad, rpad = bucket(max(n, 1), lo=1024), bucket(max(n_rep, 1), lo=1024)
    pad = lambda a, fill, m=npad: np.concatenate([a, np.full((m - len(a),) + a.shape[1:], fill, a.dtype)])  # noqa
    o = pad(np.asarray(tv.origin, np.float64), 0.0)
    d = pad(np.asarray(tv.direction, np.float64), 1.0)
    t0 = pad(np.asarray(tv.t0, np.float64), 0.0)
    t1 = pad(np.asarray(tv.t1, np.float64), -np.inf)
    valid = np.arange(npad) < n
    p = pad(np.asarray(tv.p, np.float64), 1000.0)
    rep = pad(np.asarray(tv.rep, np.int32), 0)
    proxy = pad(np.asarray(tv.rep_proxy, bool), False, rpad)
    static = dict(dtype=np.dtype(dtype).name, n_rep=rpad, prisms=dg.orient is not None,
                  proxy=tuple(sorted(F.PROXY.items())), straggle=float(TR.RANGE_STRAGGLE),
                  rho_poly=float(materials.POLYSTYRENE.rho))
    args = tuple(jnp.asarray(x) for x in (o, d, t0, t1, valid, p, rep, proxy))
    bcaps, xcaps = _caps("bars", npad), _caps("boxes", npad)
    for _ in range(4):
        dev = _block(g, *args, bcaps=bcaps, xcaps=xcaps, **static)
        ovf, b_cnt, x_cnt, n_rows = jax.device_get((dev.overflow, dev.bar_rows, dev.box_rows, dev.n_rows))
        ob, ox = (bool(x) for x in ovf)
        if not (ob or ox):
            break
        if ob:
            bcaps = FJ.next_caps(FJ.Rows(*([None] * 8), *b_cnt, True), *bcaps, CHUNK)
        if ox:
            xcaps = FJ.next_caps(FJ.Rows(*([None] * 8), *x_cnt, True), *xcaps, CHUNK)
    else:
        raise RuntimeError("stack_jax: capacities still overflow after 4 rounds")
    _learn("bars", b_cnt)
    _learn("boxes", x_cnt)
    m = int(n_rows)
    k = min(bucket(max(m, 1), lo=64), dev.line.shape[0])   # fetch the used rows only (power-of-two prefix)
    out = jax.device_get(tuple(x[:k] for x in (dev.line, dev.bar, dev.pos, dev.rep, dev.m_in, dev.P, dev.brow,
                                                dev.frac, dev.p_mid)) + (dev.P_g, dev.m_gate))
    line, bar, bpos, rep_, m_in, P, brow, frac, p_mid, P_g, m_gate = out
    idx = np.stack([np.asarray(line[:m], np.int64), np.asarray(bar[:m], np.int64)], 1)
    pos = np.asarray(bpos[:m]).astype(dtype)
    rc = BL._sub_tracks(tv, np.asarray(rep_[:m], np.int64), np.asarray(m_in[:m]), np.asarray(P[:m]),
                        np.asarray(brow[:m], np.int64), np.asarray(frac[:m]), np.asarray(p_mid[:m]),
                        np.asarray(P_g[:n_rep]), np.asarray(m_gate[:n_rep]), pos)
    return idx, pos, rc
