"""Gap census of a CRV design geometry against a reference: where the layers leave a muon a way through.

walls     stock sectors grouped by wall (layout.wall_groups: the same layer and gap directions, layer 0 in one
          plane: T1..T5, R1..R6, L1..L3, E1-E2, D1..D4, C1-C2, U); a design sector belongs to the wall of its stock
          parent (fillers, layout.parent_of).
bands     per wall and layer the bars are projected on (gap, length); the length axis is cut at every bar end, and in
          each band the bars that span it cover intervals along the gap axis: the band's extent, its holes and the
          length by which bars overlap. A hole no wider than crs.gapLarge is the glue gap inside a counter pair
          (every counter pair a module gains brings one); wider holes are joints (module gaps, sector joints).
planes    per wall and layer, the spread of the bar centres along the layer direction (0: one plane).
corners   per pair of walls within ``near`` of each other, and per layer of either wall, the smallest separation of
          that layer's bars from the other wall's bars: the crack a line passes through where two walls meet.
compare   the design passes against the reference (the same design at its reference layer offset, or nominal Run 2)
          when
            joints   no band has more joints than the reference band it overlaps, its joints sorted by width are each
                     no wider than the reference's, and no glue gap is wider (a joint may move, not open or widen);
            covered  every reference band is still covered in the same layer;
            planes   no layer of a wall spreads along the layer direction more than in the reference;
            overlaps no two bars overlap;
            corners  no layer of a wall is farther from the facing wall than in the reference.
          Any failure is a violation; ``ok`` is True when there is none. A band end that faces no other wall (the
          end of a chain against the shielding or open space, e.g. L1 upstream, R5 below R6) is not a gap between
          modules: how far each one moves is reported (``free_ends``), not checked. Untilted designs only.
"""
from __future__ import annotations

import numpy as np

from .. import geometry as G
from . import layout as L
from . import module as M

TOL = 0.01          # mm: widths and positions closer than this are equal
NEAR = 300.0        # mm: wall pairs closer than this in the reference are corners


def wall_of(dg, c0):
    """Per design sector index, the wall index; and the walls' stock sector names."""
    walls = L.wall_groups(c0, singletons=True)
    stock = list(c0["crs.sectorNames"])
    idx = {nm: i for i, grp in enumerate(walls) for nm in grp}
    return np.array([idx[L.parent_of(nm, stock)] for nm in dg.sector_names], np.int64), walls


def _union(lo, hi):
    """Sorted union of intervals: (merged [k, 2], overlap length)."""
    o = np.argsort(lo, kind="stable")
    lo, hi = lo[o], hi[o]
    out = []
    for a, b in zip(lo.tolist(), hi.tolist()):
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    m = np.array(out, float).reshape(-1, 2)
    return m, float((hi - lo).sum() - (m[:, 1] - m[:, 0]).sum())


def _box(dg, b):
    hw = np.abs(np.einsum("bj,bji->bi", dg.halflen[b], dg.axes[dg.sector[b]]))
    return dg.center[b] - hw, dg.center[b] + hw


def census(dg, c0, near=NEAR):
    """The census of a design geometry (module docstring) on the stock counters c0 (parsed): dict walls, bands
    [{wall, layer, l0, l1, lo, hi, holes, overlap_mm}], planes {(wall, layer): spread}, corners {(wa, wb): mm}."""
    if dg.design.tilt_deg != 0.0:
        raise ValueError("the gap census needs untilted modules")
    wall, walls = wall_of(dg, c0)
    bw = wall[dg.sector]
    bands, planes = [], {}
    for w in range(len(walls)):
        sb = np.flatnonzero(bw == w)
        if not len(sb):
            continue
        A = dg.axes[dg.sector[sb[0]]]
        nc, gc, lc = dg.center @ A[0], dg.center @ A[1], dg.center @ A[2]
        for j in np.unique(dg.layer[sb]):
            b = sb[dg.layer[sb] == j]
            planes[(w, int(j))] = float(np.ptp(nc[b]))
            l_lo, l_hi = lc[b] - dg.halflen[b, 2], lc[b] + dg.halflen[b, 2]
            edges = np.unique(np.round(np.concatenate([l_lo, l_hi]), 3))
            for a, e in zip(edges[:-1], edges[1:]):
                if e - a <= TOL:
                    continue
                m = (l_lo <= a + TOL) & (l_hi >= e - TOL)
                if not m.any():
                    continue
                iv, ovl = _union(gc[b[m]] - dg.halflen[b[m], 1], gc[b[m]] + dg.halflen[b[m], 1])
                holes = iv[1:, 0] - iv[:-1, 1]
                bands.append(dict(wall=w, layer=int(j), l0=float(a), l1=float(e), lo=float(iv[0, 0]),
                                  hi=float(iv[-1, 1]), holes=sorted((float(h) for h in holes if h > TOL),
                                                                    reverse=True), overlap_mm=ovl))
    lo, hi = _box(dg, np.arange(dg.nbars))
    corners = {}

    def sep(ia, ib):
        best = np.inf
        for i in range(0, len(ia), 512):
            aa = ia[i:i + 512]
            gap = np.maximum(lo[ib][None] - hi[aa][:, None], lo[aa][:, None] - hi[ib][None]).max(2)
            best = min(best, float(gap.min()))
        return best
    for wa in range(len(walls)):
        a = np.flatnonzero(bw == wa)
        for wb in range(wa + 1, len(walls)):
            b = np.flatnonzero(bw == wb)
            if not len(a) or not len(b):
                continue
            alo, ahi, blo, bhi = lo[a].min(0), hi[a].max(0), lo[b].min(0), hi[b].max(0)
            if np.max(np.maximum(blo - ahi, alo - bhi)) > near:
                continue
            ka = a[np.all((lo[a] < bhi + near) & (hi[a] > blo - near), axis=1)]
            kb = b[np.all((lo[b] < ahi + near) & (hi[b] > alo - near), axis=1)]
            for (w1, w2, k1, k2) in ((wa, wb, ka, kb), (wb, wa, kb, ka)):
                for j in np.unique(dg.layer[k1]):
                    corners[(w1, int(j), w2)] = sep(k1[dg.layer[k1] == j], k2)
    return dict(walls=walls, bands=bands, planes=planes, corners=corners)


def compare(dg, ref, c0, near=NEAR):
    """The design geometry dg against the reference geometry ref (module docstring): dict ok, n_violations,
    violations [{kind, wall, layer, ..., mm}], free_ends (the largest move of each wall's ends that face no other
    wall, + out / - back), extent per wall and layer, corners per wall, layer and facing wall."""
    d, r = census(dg, c0, near), census(ref, c0, near)
    glue = float(c0.get("crs.gapLarge", 0.0)) + TOL
    names = ["-".join(w) if len(w) <= 3 else f"{w[0]}..{w[-1]}" for w in r["walls"]]
    viol = []

    def add(kind, w, mm, **kw):
        viol.append(dict(kind=kind, wall=names[w], mm=round(float(mm), 3), **kw))
    by = {}
    for bd in d["bands"]:
        by.setdefault((bd["wall"], bd["layer"]), []).append(bd)
    facing = {}                                          # (wall, layer) -> walls it faces in the reference
    for (w1, j, w2), v in r["corners"].items():
        if v <= near:
            facing.setdefault((w1, j), set()).add(w2)
    free = {}
    for rb in r["bands"]:
        w, j = rb["wall"], rb["layer"]
        over = [bd for bd in by.get((w, j), []) if min(bd["l1"], rb["l1"]) - max(bd["l0"], rb["l0"]) > TOL]
        cov, _ = _union(np.array([bd["l0"] for bd in over], float), np.array([bd["l1"] for bd in over], float)) \
            if over else (np.zeros((0, 2)), 0.0)
        miss = (rb["l1"] - rb["l0"]) - float(np.clip(np.minimum(cov[:, 1], rb["l1"]) - np.maximum(cov[:, 0], rb["l0"]),
                                                     0, None).sum())
        if miss > TOL:
            add("uncovered", w, miss, layer=j, l=[rb["l0"], rb["l1"]])
        rj = [h for h in rb["holes"] if h > glue]
        rg = max([h for h in rb["holes"] if h <= glue] + [0.0])
        for bd in over:
            where = dict(layer=j, l=[round(max(bd["l0"], rb["l0"]), 2), round(min(bd["l1"], rb["l1"]), 2)])
            f = free.setdefault(names[w], dict(low_out_mm=0.0, low_back_mm=0.0, high_out_mm=0.0, high_back_mm=0.0))
            for end, mv in (("low", rb["lo"] - bd["lo"]), ("high", bd["hi"] - rb["hi"])):
                f[f"{end}_out_mm"] = max(f[f"{end}_out_mm"], mv)
                f[f"{end}_back_mm"] = max(f[f"{end}_back_mm"], -mv)
            dj = [h for h in bd["holes"] if h > glue]
            if len(dj) > len(rj):
                add("new joint", w, dj[len(rj)], n=len(dj), n_ref=len(rj), **where)
            for hd, hr in zip(dj, rj):
                if hd > hr + TOL:
                    add("wider joint", w, hd - hr, width=hd, width_ref=hr, **where)
                    break
            dgl = max([h for h in bd["holes"] if h <= glue] + [0.0])
            if dgl > max(rg, glue - TOL) + TOL:
                add("wider glue gap", w, dgl - rg, **where)
            if bd["overlap_mm"] > TOL:
                add("overlap", w, bd["overlap_mm"], **where)
    for (w, j), sp in d["planes"].items():
        if sp > r["planes"].get((w, j), 0.0) + TOL:
            add("plane step", w, sp - r["planes"].get((w, j), 0.0), layer=j)
    corners = {}
    for (w1, j, w2), rc in r["corners"].items():
        if rc > near:
            continue
        dc = d["corners"].get((w1, j, w2), np.inf)
        corners[f"{names[w1]}:{j}|{names[w2]}"] = dict(crack_mm=round(dc, 3), ref_mm=round(rc, 3))
        if dc > rc + TOL:
            add("wider crack", w1, dc - rc, layer=j, other=names[w2], crack=round(dc, 3), crack_ref=round(rc, 3))
    for (w1, j, w2), dc in d["corners"].items():
        if dc < -TOL and w1 < w2:
            add("overlap", w1, -dc, layer=j, other=names[w2])
    ext = {}
    for bd in d["bands"]:
        k = f"{names[bd['wall']]}:{bd['layer']}"
        e = ext.setdefault(k, dict(lo=bd["lo"], hi=bd["hi"], joints=0, max_joint_mm=0.0))
        e["lo"], e["hi"] = min(e["lo"], bd["lo"]), max(e["hi"], bd["hi"])
        jj = [h for h in bd["holes"] if h > glue]
        e["joints"] = max(e["joints"], len(jj))
        e["max_joint_mm"] = max([e["max_joint_mm"]] + jj)
    return dict(ok=not viol, n_violations=len(viol), violations=viol[:200],
                free_ends={k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in free.items()}, extent=ext,
                corners=corners)


def reference(design):
    """The reference design of a census: the same design at its reference layer offset (uniform, no layer_shifts)."""
    import dataclasses
    return dataclasses.replace(design, layer_offset=None, layer_shifts=None)


def stock_config(counters=M.RUN2_COUNTERS):
    return G.parse_simpleconfig(L.read_text(counters))
