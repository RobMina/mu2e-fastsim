"""Deadtime of a CRV design from beam-background deposits: the per-design Monte Carlo reference for the analytic models.

The full chain (fastmc) needs stock counters (lookup tables and CRVGeometry per counter type). For a design, this
module keeps the stock mixing and replaces the response by a deposit-level model on the design's own counters:

1. ``fastmc.draw`` mixes pool CRV steps with the stock law (unchanged).
2. ``rebin.rebin`` cuts each step into ``m`` pieces and places each piece in the design counter containing its
   midpoint (boxes or triangular prisms); pieces outside the design's scintillator are dropped (``coverage``).
3. ``deposit_pe``: expected PE at each read-out end per piece from the design optics (``design.fom.sector_pe``: the
   scaled-table or native-table model the design figures of merit use), evaluated on a 1 mm chord through the piece
   and scaled to the piece's deposit (deposit / (dE/dx(p_ref) x 1 mm)); the photon arrival time per end from the same
   tables (mean delay) plus the piece time.
4. ``make_pulses``: per counter end, pieces whose arrivals follow each other within ``merge_ns`` form one pulse:
   PE ~ Poisson(sum of expected PE x ``pe_scale``), shared binomially by the end's SiPMs (one per fiber; Offline
   SiPM numbering: side + 2 x fiber), each SiPM pulse kept if it reaches ``zs_pe`` (the digitiser's zero suppression
   in PE); time = expected-PE-weighted mean arrival + ``t_offset``, folded into the bunch and gated to the
   digitisation window like the full chain (``onspill``), then shifted by the reconstructed bunch time. No thermal
   noise, no waveform fit: those are the rung's approximations, and ``pe_scale`` / ``t_offset`` are calibrated on the
   nominal design against the full chain (paired run, ``fastmc --design``).
5. The stock coincidence finder (``reco.coinc_jax``, NumPy fallback) on the design's ``SectorGeom`` (``sector_geom``),
   then the coincidence table and the stock ladder of ``fastmc``.

Valid where re-binning is valid (``rebin`` docstring): designs that keep scintillator where stock has it.

Module swaps (``design.swap``: the stock CRV with chosen modules refilled inside their envelope) run the same chain
on the swapped geometry with the swap's own optics (``swap.sector_pe``: scaled or native rectangles, native or
reference-scaled prisms), each swapped module's k and PE threshold (``swap.rules``) and the swap's coincidence
searches (``swap_searches``): a module grouped with its parent (rectangles with the parent's layer count) joins the
parent's sector type; any other is searched "alone" (its own sector type, k and threshold), on its parent's layer
"slots" (``swap.slot_view``: the parent's type and k), or "either": both, their coincidences united, since a bunch
is vetoed when either search fires (the deadtime counterpart of the P_miss minimum the swap figures of merit take).
Approximation: a swapped module's counters are numbered apart from its neighbours', so the finder's adjacent-counter
PE sum does not cross the module boundary. Validity per swapped module (``swap_volume_inside``,
``swap_step_coverage``): the share of its new counters' volume inside stock scintillator and the share of the stock
deposits in its old counters that land in its new ones; both near 1 means re-binning is exact for it. Scintillator
added where stock had aluminium or air holds no pool deposits (they were never tracked there), and the global
``coverage`` does not see it.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from ..reco import coinc as C


@dataclass(frozen=True)
class DesignResponse:
    m: int = 4                    # pieces per step longer than split_mm (shorter steps: one piece)
    split_mm: float = 5.0         # 0: every step in m pieces
    cluster_mm: float = 0.0       # deposits of one event in one counter within one cell (cluster_xy_mm across it,
    cluster_xy_mm: float = 2.0    # cluster_mm along it) and one cluster_ns time bin join before the optics
    cluster_ns: float = 2.0       # (energy-weighted position and time); cluster_mm 0: no clustering
    merge_ns: float = 20.0        # arrivals at one counter end closer than this to the previous one join its pulse
    p_ref: float = 1000.0         # MeV/c: momentum of the reference chord (its dE/dx is divided out)
    pe_scale: float = 1.0         # pulse PE scale (calibrated at the nominal design against the full chain)
    zs_pe: float = 5.5            # PE per SiPM pulse below which it is zero-suppressed: minVoltage 27.5 mV / the 1PE
                                  # template peak 4.99 mV (CRVResponse prolog_v12, singlePEWaveform_v3, stretch 1.047);
                                  # Offline v13_52_00 (SimJob MDC2025bj, v4 template, 31 mV) keeps 5.5 PE by design
    sipms_per_end: int = 2        # the PE of an end is shared binomially by its SiPMs (one per fiber)
    t_offset: float = 0.0         # ns: reconstructed pulse time minus mean photon arrival (calibrated likewise)
    window: tuple = (200.0, 1500.0)   # digitisation window in the bunch, as onspill (stock 200-1500 ns)
    period: float = 1695.0
    # per-sector calibration on top of pe_scale / t_offset (an approximation; empty: none): ((sector name, value),
    # ...), e.g. from sector_calibration() on a paired run against the full chain; sectors not listed keep 1 / 0
    sector_pe_scale: tuple = ()
    sector_t_offset: tuple = ()


# ------------------------------------------------------------------------------------------------------- geometry
def _counters_values(counters):
    from .. import geometry as G
    from ..design import layout as LA
    return G.parse_simpleconfig(LA.read_text(counters))


def sector_geom(dg, counters, parent=None, types=None):
    """coinc.SectorGeom of a design (boxes or prisms): counters numbered across the sectors of one sector type as the
    stock finder does (crs.precedingSectorFor), positions along width and thickness in Mu2e coordinates, read-out end
    positions along the length. Sectors absent from the counters file (fillers, segments) take their parent's
    settings and follow it in the chain. parent: {sector: stock sector} for sectors layout.parent_of does not know
    (module swaps' pseudo-sectors); types: {sector: finder sector type} overriding the counters file's."""
    from ..design import layout as LA
    c = _counters_values(counters)
    names = list(dg.sector_names)
    stock = [n for n in names if f"crs.sectorType{n}" in c]

    def key(n):
        if parent and n in parent:
            return parent[n]
        return n if n in stock else LA.parent_of(n, stock)

    ns = len(names)
    st = np.array([int(types[n]) if types and n in types else int(c[f"crs.sectorType{key(n)}"]) for n in names])
    per_layer = np.array([int(dg.counter[dg.sector == s].max()) + 1 if (dg.sector == s).any() else 0
                          for s in range(ns)])
    # Offline numbering: a stock sector's counters follow those of its precedingSectorFor chain (design counts per
    # layer); sectors without a counters-file entry (fillers, segments) get their own range, adjacent to nothing
    sec_of = {n: i for i, n in enumerate(names)}
    order = list(c["crs.sectorNames"])
    preceding = np.zeros(ns, np.int64)
    for s, n in enumerate(names):
        if n not in stock:
            preceding[s] = 1_000_000 * (s + 1)
            continue
        p = int(c[f"crs.precedingSectorFor{n}"])
        while p != -1:
            pn = order[p]
            preceding[s] += per_layer[sec_of[pn]] if pn in sec_of else \
                int(c[f"crs.nModules{pn}"]) * int(c[f"crs.nCountersPerModule{pn}"])
            p = int(c[f"crs.precedingSectorFor{pn}"])
    a = np.abs(np.rint(dg.axes)).astype(int)                 # [nsec, 3 (thickness, width, length), 3 Mu2e]
    ax = np.argmax(a, axis=2)                                # Mu2e axis index of thickness, width, length
    dt, dw, dl = ax[dg.sector, 0], ax[dg.sector, 1], ax[dg.sector, 2]
    b = np.arange(dg.nbars)
    x, y = dg.center[b, dw], dg.center[b, dt]
    length_dir = ax[:, 2]
    p0, p1 = np.zeros(ns), np.zeros(ns)
    for s in range(ns):
        bs = np.flatnonzero(dg.sector == s)
        if len(bs):
            cl = dg.center[bs, length_dir[s]]
            h = dg.halflen[bs, 2]
            p0[s], p1[s] = (cl - h).min(), (cl + h).max()
    side0 = np.array([bool(int(c.get(f"crs.sipmsAtSide0{key(n)}", 1))) for n in names])
    side1 = np.array([bool(int(c.get(f"crs.sipmsAtSide1{key(n)}", 1))) for n in names])
    cit = preceding[dg.sector] + dg.counter
    return C.SectorGeom(np.asarray(dg.sector), np.asarray(dg.layer), cit, x, y, np.asarray(dg.center), length_dir,
                        st, names, p0, p1, side0, side1)


def finder_cuts(dg, cuts, k=None, thr=None):
    """Finder cuts per design sector name (fillers and segments take their parent's), with the design's PE threshold
    and its k of N (design.veto.required_layers) when the design sets them. k, thr: per design sector index,
    replacing both (module swaps: swap.rules)."""
    from dataclasses import replace
    from ..design import layout as LA
    from ..design import veto as V
    stock = [n for n in dg.sector_names if n in cuts]
    d = dg.design
    out = {}
    for s, n in enumerate(dg.sector_names):
        c = cuts[n if n in cuts else LA.parent_of(n, stock)]
        if k is not None:
            out[n] = replace(c, coincidence_layers=int(k[s]),
                             pe_threshold=float(thr[s]) if thr is not None else c.pe_threshold)
            continue
        kk = int(V.required_layers(int(dg.n_layers[s]), int(c.coincidence_layers), d.coincidence_layers,
                                  d.spare_layers))
        out[n] = replace(c, coincidence_layers=kk,
                         **({"pe_threshold": float(d.pe_threshold)} if d.pe_threshold is not None else {}))
    return out


@dataclass
class Search:
    """One coincidence search of the design MC: finder geometry G and cuts per sector, the geometry whose layers the
    coincidence table reads (dg), and keep [nbars]: a cluster is kept only with a hit on such a bar (None: all)."""
    G: object
    cuts: dict
    dg: object
    keep: object = None


def swap_searches(sw, ctx, counters, base, mixed="either"):
    """The coincidence searches of a module swap (module docstring). ctx: swap.context(ctx, sw); base: the stock
    groups (fom.sector_type_groups); mixed: "alone", "slots" or "either" (swap.MIXED). The slots search keeps only
    clusters with a hit in a slot-mapped module (the others repeat the alone search) when both run. A module with
    more than 4 layers is searched alone with its own k of N (reco.coinc beyond the stock; NumPy finder only)."""
    from ..design import swap as S
    if mixed not in S.MIXED:
        raise ValueError(f"mixed must be one of {S.MIXED}")
    parent = {n: p["parent"] for n, p in sw.pseudo.items()}
    _, thr, k = S.rules(sw, ctx)
    joined = {n for n, _ in S.groups(sw, base)}
    types = {n: 1000 + i for i, n in enumerate(n for n in sw.pseudo if n not in joined)}
    alone = Search(sector_geom(sw.dg, counters, parent, types), finder_cuts(sw.dg, ctx.cuts, k, thr), sw.dg)
    sv = S.slot_view(sw, base) if mixed != "alone" else None
    if sv is None:
        return [alone]
    dg2, _, todo = sv
    k2 = k.copy()
    for si, pi in todo.items():          # the parent's k on its layer slots, as swap.score
        k2[si] = k[pi]
    only = mixed == "slots"
    slots = Search(sector_geom(dg2, counters, parent), finder_cuts(dg2, ctx.cuts, k2, thr), dg2,
                   None if only else np.isin(sw.dg.sector, list(todo)))
    return [slots] if only else [alone, slots]


def swap_volume_inside(sw, dg0, n_per_bar=256, seed=0):
    """{pseudo-sector: share of its counters' volume inside stock scintillator (any counter of dg0)}: points uniform
    in each counter (drawn in its bounding box and kept where the swapped geometry places them in that counter, so
    prisms too)."""
    from . import rebin as RB
    rng = np.random.default_rng(seed)
    out = {}
    for n, p in sw.pseudo.items():
        bars = np.flatnonzero(sw.dg.sector == p["index"])
        loc = rng.uniform(-1.0, 1.0, (len(bars), n_per_bar, 3)) * sw.dg.halflen[bars][:, None, :]
        pts = (sw.dg.center[bars][:, None, :] + loc @ sw.dg.axes[p["index"]]).reshape(-1, 3)
        own = RB.locate(sw.dg, pts) == np.repeat(bars, n_per_bar)
        out[n] = float(np.mean(RB.locate(dg0, pts[own]) >= 0)) if own.any() else float("nan")
    return out


def swap_step_coverage(steps, sw, dg0, acc=None):
    """Accumulate {pseudo-sector: [kept, total]} deposit energy of steps (at their midpoints) in the stock counters
    the swap removed from that module (total) and the part of it inside the module's new counters (kept)."""
    from . import rebin as RB
    acc = {} if acc is None else acc
    if not sw.pseudo:
        return acc
    mid = 0.5 * (np.stack([np.asarray(steps[c], np.float64) for c in ("x0", "y0", "z0")], 1)
                 + np.stack([np.asarray(steps[c], np.float64) for c in ("x1", "y1", "z1")], 1))
    e = np.asarray(steps["edep"], np.float64)
    removed = np.zeros(dg0.nbars, bool)
    removed[np.asarray(sw.removed_bars, np.int64)] = True
    near = np.zeros(len(mid), bool)            # cheap pre-selection: inside a removed bar's bounding sphere
    rb = np.flatnonzero(removed)
    for s in np.unique(dg0.sector[rb]):
        b = rb[dg0.sector[rb] == s]
        lo = (dg0.center[b] - np.linalg.norm(dg0.halflen[b], axis=1)[:, None]).min(0)
        hi = (dg0.center[b] + np.linalg.norm(dg0.halflen[b], axis=1)[:, None]).max(0)
        near |= np.all((mid >= lo) & (mid <= hi), axis=1)
    i = np.flatnonzero(near)
    b0 = RB.locate(dg0, mid[i])
    j = b0 >= 0
    i, b0 = i[j], b0[j]
    j = removed[b0]
    i, b0 = i[j], b0[j]
    b1 = RB.locate(sw.dg, mid[i])
    for n, p in sw.pseudo.items():
        m = (dg0.sector[b0] == dg0.sector_names.index(p["parent"])) & (dg0.module[b0] == p["module"])
        a = acc.setdefault(n, [0.0, 0.0])
        a[1] += float(e[i[m]].sum())
        a[0] += float(e[i[m]][(b1[m] >= 0) & (sw.dg.sector[np.maximum(b1[m], 0)] == p["index"])].sum())
    return acc


def _keep_clusters(out, keep):
    """A find() output reduced to the clusters with at least one member on a bar where keep is True."""
    P = out["pulses"]
    ncl = len(out["cl_event"])
    if ncl == 0:
        return out
    pkey = np.asarray(P["ev"], np.int64) * (1 << 20) + np.asarray(P["idx"], np.int64)
    po = np.argsort(pkey, kind="stable")
    mcl = np.asarray(out["mem_cl"], np.int64)
    mkey = np.asarray(out["mem_event"], np.int64) * (1 << 20) + np.asarray(out["mem_idx"], np.int64)
    j = po[np.clip(np.searchsorted(pkey[po], mkey), 0, len(po) - 1)] if len(po) else np.zeros(0, np.int64)
    hit = (pkey[j] == mkey) & keep[np.asarray(P["bar"], np.int64)[j]] if len(po) else np.zeros(len(mcl), bool)
    ok = np.zeros(ncl, bool)
    ok[mcl[hit]] = True
    new = np.cumsum(ok) - 1
    res = {k: np.asarray(v)[ok] for k, v in out.items() if k.startswith("cl_")}
    m = ok[mcl]
    res.update(mem_cl=new[mcl[m]], mem_idx=np.asarray(out["mem_idx"])[m], mem_event=np.asarray(out["mem_event"])[m],
               pulses=P)
    return res


def _union(tables):
    """Coincidence tables of several searches as one (events in order; per-layer columns padded to the widest)."""
    if len(tables) == 1:
        return tables[0]
    nl = max(t["pe_layer"].shape[1] for t in tables)
    out = {}
    for k in tables[0]:
        if k == "pe_layer":
            parts = [np.pad(t[k], ((0, 0), (0, nl - t[k].shape[1]))) for t in tables]
        elif k == "pe_side":
            parts = [np.pad(t[k], ((0, 0), (0, 2 * nl - t[k].shape[1]))) for t in tables]
        else:
            parts = [t[k] for t in tables]
        out[k] = np.concatenate(parts)
    o = np.argsort(out["ev"], kind="stable")
    return {k: v[o] for k, v in out.items()}


# ------------------------------------------------------------------------------------------------------- response
def consolidate(pieces, dg, cluster_mm=10.0, cluster_ns=2.0, cluster_xy_mm=2.0, period=1695.0):
    """Pieces of one event in one counter that fall in the same cell (cluster_xy_mm across the counter, cluster_mm
    along it) and cluster_ns time bin joined into one: summed edep, edep-weighted x, y, z, t. Expected PE adds, so
    only the position and time inside a cell are averaged (the light response varies on mm scales across a counter,
    near the fibres: keep cluster_xy_mm small). Time bins and the averaged time are taken on the time folded into the
    bunch (period), as the pulses are; the output t is folded."""
    n = len(pieces["bar"])
    if n == 0 or cluster_mm <= 0 or cluster_ns <= 0:
        return pieces
    ev = np.asarray(pieces["event"], np.int64)
    bar = np.asarray(pieces["bar"], np.int64)
    tf = np.mod(np.nan_to_num(np.asarray(pieces["t"], np.float64), nan=0.0), period)   # folded: pool times reach
                                                          # 1e36 ns (long-lived decays); make_pulses folds again
    loc = piece_local(pieces, dg)
    cell = np.floor(loc / np.array([cluster_xy_mm, cluster_xy_mm, cluster_mm])).astype(np.int64)
    tb = np.floor(tf / cluster_ns).astype(np.int64)
    o = np.lexsort((tb, cell[:, 2], cell[:, 1], cell[:, 0], bar, ev))
    ev, bar, cell, tb = ev[o], bar[o], cell[o], tb[o]
    new = np.r_[True, (ev[1:] != ev[:-1]) | (bar[1:] != bar[:-1]) | np.any(cell[1:] != cell[:-1], axis=1)
                | (tb[1:] != tb[:-1])]
    st = np.flatnonzero(new)
    w = np.asarray(pieces["edep"], np.float64)[o]
    W = np.add.reduceat(w, st)
    safe = np.where(W > 0, W, 1.0)
    out = dict(event=ev[st], bar=bar[st], sector=dg.sector[bar[st]], layer=dg.layer[bar[st]], edep=W)
    for k in ("x", "y", "z", "t"):
        v = (tf if k == "t" else np.asarray(pieces[k], np.float64))[o]   # t: pieces a period apart share a bin
        mean = np.add.reduceat(v * w, st) / safe
        out[k] = np.where(W > 0, mean, v[st])
    return out


def piece_local(pieces, dg):
    """Counter-local coordinates (thickness, width, length) of each piece [n, 3]."""
    b = np.asarray(pieces["bar"], np.int64)
    pts = np.stack([pieces["x"], pieces["y"], pieces["z"]], 1).astype(np.float64)
    return np.einsum("nij,nj->ni", dg.axes[dg.sector[b]], pts - dg.center[b])


def deposit_pe(pieces, dg, ctx, optics, cfg=DesignResponse(), dtype=np.float64, pe_fn=None):
    """Expected PE [n, 2] and mean photon arrival delay [n, 2] (ns after the deposit) at the two ends of each piece.
    pe_fn(idx, pos, p, optics, dtype, times=, n_samples=): the design optics (default fom.sector_pe on dg; module
    swaps: swap.sector_pe)."""
    from mu2efastsim import eloss, materials
    from ..design import fom as F
    n = len(pieces["bar"])
    if n == 0:
        return np.zeros((0, 2), dtype), np.zeros((0, 2))
    loc = piece_local(pieces, dg)
    half = 0.5
    a, b = loc.copy(), loc.copy()
    a[:, 2] -= half
    b[:, 2] += half
    idx = np.stack([np.zeros(n, np.int64), np.asarray(pieces["bar"], np.int64)], 1)
    p = np.array([cfg.p_ref])
    if pe_fn is None:
        def pe_fn(*x, **kw):
            return F.sector_pe(dg, ctx, *x, **kw)
    pe, tm, _ = pe_fn(idx, np.concatenate([a, b], 1), p, optics, dtype, times="mean",
                      n_samples=1)                   # a point deposit: the 1 mm chord at its midpoint
    dedx = float(eloss.dedx_restricted(materials.POLYSTYRENE, np.array([cfg.p_ref]), np.inf)[0])
    scale = np.asarray(pieces["edep"], np.float64) / (dedx * 2 * half)
    return (pe * scale[:, None]).astype(dtype), np.asarray(tm, np.float64)


def _per_bar(dg, pairs, fill):
    """A per-bar array of a ((sector name, value), ...) calibration (fill where a sector is not listed)."""
    pairs = dict((str(k), float(v)) for k, v in pairs)
    unknown = set(pairs) - set(dg.sector_names)
    if unknown:
        raise ValueError(f"sector calibration names {sorted(unknown)} not in the design's sectors")
    per_sector = np.array([pairs.get(n, fill) for n in dg.sector_names])
    return per_sector[np.asarray(dg.sector, np.int64)]


def _sector_calibrate(pe, delay, pieces, dg, cfg):
    """Per-sector PE scale and arrival-time offset (DesignResponse.sector_pe_scale / sector_t_offset) per piece."""
    bar = np.asarray(pieces["bar"], np.int64)
    if cfg.sector_pe_scale:
        pe = (pe * _per_bar(dg, cfg.sector_pe_scale, 1.0)[bar][:, None]).astype(pe.dtype)
    if cfg.sector_t_offset:
        delay = delay + _per_bar(dg, cfg.sector_t_offset, 0.0)[bar][:, None]
    return pe, delay


def sector_calibration(full, design, current=(), gamma=2.0, clip=(0.5, 2.0)):
    """One step of the per-sector PE-scale calibration against the full chain: full, design {sector: coincidences
    per microbunch} of a paired run (fastmc --design nominal: the same mixed bunches), current the scales used.
    A sector's coincidence rate grows about as its PE scale to the power gamma near the threshold, so the new scale
    is current x (full / design)^(1 / gamma), each step's factor within clip; sectors without coincidences in
    either keep theirs. Returns ((sector, scale), ...) for DesignResponse.sector_pe_scale; iterate to closure."""
    cur = dict((str(k), float(v)) for k, v in current)
    out = []
    for name in sorted(set(full) | set(design) | set(cur)):
        f, d, c = float(full.get(name, 0.0)), float(design.get(name, 0.0)), cur.get(name, 1.0)
        step = (f / d) ** (1.0 / gamma) if f > 0 and d > 0 else 1.0
        out.append((name, c * float(np.clip(step, *clip))))
    return tuple(out)


def make_pulses(pieces, pe, delay, timing, rng, cfg=DesignResponse()):
    """SiPM pulses: dict ev, idx, bar, sipm, time, pe, seq, sorted by event with collection order (bar, sipm, time)
    inside. timing: onspill.EventTiming of the bunches (row = event)."""
    ev = np.asarray(pieces["event"], np.int64)
    n = len(ev)
    out = {k: np.zeros(0, np.int64 if k in ("ev", "idx", "bar", "sipm", "seq") else np.float64)
           for k in ("ev", "idx", "bar", "sipm", "time", "pe", "seq")}
    if n == 0:
        return out
    t0 = np.asarray(pieces["t"], np.float64)
    rows = []
    for side in (0, 1):
        lam = pe[:, side]
        keep = lam > 0
        if not keep.any():
            continue
        e, bar, t, w = ev[keep], np.asarray(pieces["bar"], np.int64)[keep], t0[keep] + delay[keep, side], lam[keep]
        o = np.lexsort((t, bar, e))
        e, bar, t, w = e[o], bar[o], t[o], w[o]
        # pulse boundaries: a new (event, bar), or a gap of more than merge_ns after the previous arrival
        newp = np.r_[True, (e[1:] != e[:-1]) | (bar[1:] != bar[:-1]) | (np.diff(t) > cfg.merge_ns)]
        pid = np.cumsum(newp) - 1
        npul = int(pid[-1]) + 1
        lam_p = np.bincount(pid, weights=w, minlength=npul)
        tw = np.bincount(pid, weights=w * t, minlength=npul) / np.where(lam_p > 0, lam_p, 1.0)
        firsti = np.r_[0, np.flatnonzero(np.diff(pid)) + 1]
        rows.append((e[firsti], bar[firsti], np.full(npul, side), tw, lam_p))
    if not rows:
        return out
    e = np.concatenate([r[0] for r in rows])
    bar = np.concatenate([r[1] for r in rows])
    sipm = np.concatenate([r[2] for r in rows])
    t = np.concatenate([r[3] for r in rows])
    lam = np.concatenate([r[4] for r in rows])
    npe = rng.poisson(lam * cfg.pe_scale)
    k = int(cfg.sipms_per_end)
    if k > 1:                     # binomial shares, one SiPM per fiber: sipm = side + 2 x fiber
        parts, left = [], npe.copy()
        for f in range(k - 1):
            x = rng.binomial(left, 1.0 / (k - f))
            parts.append(x)
            left = left - x
        parts.append(left)
        e, bar, t = np.tile(e, k), np.tile(bar, k), np.tile(t, k)
        sipm = np.concatenate([sipm + 2 * f for f in range(k)])
        npe = np.concatenate(parts)
    npe = npe.astype(np.float64)
    tb = np.mod(t + timing.mc_pbtime[e], timing.period)          # digitisation time in the bunch (onspill fold)
    lo, hi = cfg.window
    ok = (npe > 0) & (npe >= cfg.zs_pe) & (tb >= lo) & (tb < hi)
    e, bar, sipm, npe = e[ok], bar[ok], sipm[ok], npe[ok]
    t = tb[ok] - timing.reco_pbtime[e] + cfg.t_offset            # reconstructed bunch correction, pulse offset
    o = np.lexsort((t, sipm, bar, e))
    e, bar, sipm, t, npe = e[o], bar[o], sipm[o], t[o], npe[o]
    idx = np.arange(len(e)) - np.searchsorted(e, e)
    return dict(ev=e, idx=idx.astype(np.int64), bar=bar, sipm=sipm.astype(np.int64), time=t, pe=npe,
                seq=np.zeros(len(e), np.int64))


def find(P, G, cuts, nbars, fcfg=None, use_jax=True, finder=None):
    """Clusters of the pulses with the stock finder (JAX tiers + NumPy fallback, or NumPy only): the cluster dict
    fastmc.coinc_table reads (with cl_pos and the pulse table under "pulses"). fcfg: the full finder configuration;
    else `finder` (the stock model's FinderConfig, coinc.FINDER_MODELS; None = the default model) with these cuts."""
    fcfg = fcfg or dataclasses.replace(finder or C.FinderConfig(), cuts=dict(cuts))
    status = np.zeros(nbars * 4, np.int64)
    cols = [P[k] for k in ("idx", "bar", "sipm", "time", "pe", "seq")]
    if use_jax and int(np.max(G.layer)) >= C.N_LAYERS:
        raise ValueError(f"the JAX finder is {C.N_LAYERS}-layer only: use the NumPy finder for this design")
    if use_jax:
        from ..reco import coinc_jax as J
        out = J.finish(J.find_async(P["ev"], *cols, G, status, fcfg, with_pos=True))
    else:
        out = {k: [] for k in ("cl_event", "cl_type", "cl_pe", "cl_start", "cl_end", "cl_avgtime", "cl_pos",
                               "mem_cl", "mem_idx", "mem_event")}
        ue, lo = np.unique(P["ev"], return_index=True)
        hi = np.r_[lo[1:], len(P["ev"])]
        for e, a, b in zip(ue, lo, hi):
            p = {k: np.asarray(P[k][a:b]) for k in ("idx", "bar", "sipm", "time", "pe", "seq")}
            for r in C.find_event(p, G, status, fcfg, vectorized=True):
                i = len(out["cl_event"])
                for k, src in (("cl_type", "sectortype"), ("cl_pe", "pe"), ("cl_start", "start"),
                               ("cl_end", "end"), ("cl_avgtime", "avgtime")):
                    out[k].append(r[src])
                out["cl_event"].append(int(e))
                out["cl_pos"].append(np.asarray(r["pos"], float))
                out["mem_cl"] += [i] * len(r["pulses"])
                out["mem_idx"] += list(r["pulses"])
                out["mem_event"] += [int(e)] * len(r["pulses"])
        out = {k: (np.asarray(v, float).reshape(-1, 3) if k == "cl_pos" else np.asarray(v)) for k, v in out.items()}
    out["pulses"] = {k: P[k] for k in ("ev", "idx", "bar", "sipm", "pe")}
    return out


def respond(steps, timing, dg, ctx, optics, rng, cfg=DesignResponse(), chunk=10, use_jax=True, timers=None,
            dtype=np.float64, searches=None, pe_fn=None, finder=None):
    """Mixed pool steps (fastmc.draw) -> coincidence table on the design (fastmc.coinc_table columns) and the
    deposit coverage (kept / total deposit energy). dtype: the deposit PE arithmetic (float32 or float64).
    searches: [Search] whose coincidences are united (default: the stock finder on dg; module swaps:
    swap_searches); pe_fn: deposit_pe's optics; finder: the stock model's FinderConfig (coinc.FINDER_MODELS of the run
    configuration's offline_model: timeOffset, reflected-pulse cut; None = the default model), cuts from the searches."""
    dtype = np.dtype(dtype).type          # the optics take the scalar type (np.float32), not a dtype instance
    import time as _time
    from . import fastmc as FM
    from . import rebin as RB
    timers = timers if timers is not None else {}
    searches = searches or [Search(sector_geom(dg, ctx.counters), finder_cuts(dg, ctx.cuts), dg)]
    ev = np.asarray(steps["event"], np.int64)
    n = len(timing.keys)
    outs, kept, tot = [[] for _ in searches], 0.0, 0.0
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        r = slice(np.searchsorted(ev, a), np.searchsorted(ev, b))
        s = {k: np.asarray(steps[k])[r] for k in ("x0", "y0", "z0", "x1", "y1", "z1", "t0", "t1", "edep", "event")}
        t0 = _time.perf_counter()
        pieces, cov = RB.rebin(s, dg, m=cfg.m, split_mm=cfg.split_mm)
        pieces = consolidate(pieces, dg, cfg.cluster_mm, cfg.cluster_ns, cfg.cluster_xy_mm, cfg.period)
        e = float(np.sum(s["edep"]))
        kept += cov * e if np.isfinite(cov) else 0.0
        tot += e
        t1 = _time.perf_counter()
        pe, delay = deposit_pe(pieces, dg, ctx, optics, cfg, dtype, pe_fn)
        if cfg.sector_pe_scale or cfg.sector_t_offset:
            pe, delay = _sector_calibrate(pe, delay, pieces, dg, cfg)
        t2 = _time.perf_counter()
        P = make_pulses(pieces, pe, delay, timing, rng, cfg)
        t3 = _time.perf_counter()
        for i, sr in enumerate(searches):
            o = find(P, sr.G, sr.cuts, dg.nbars, use_jax=use_jax, finder=finder)
            outs[i].append(o if sr.keep is None else _keep_clusters(o, sr.keep))
        t4 = _time.perf_counter()
        for k, v in (("rebin_s", t1 - t0), ("optics_s", t2 - t1), ("pulses_s", t3 - t2), ("finder_s", t4 - t3)):
            timers[k] = timers.get(k, 0.0) + v
        timers["pulses"] = timers.get("pulses", 0) + len(P["ev"])
        timers["deposits"] = timers.get("deposits", 0) + len(pieces["bar"])
    table = _union([FM.coinc_table(o, sr.dg) for o, sr in zip(outs, searches)])
    return table, (kept / tot if tot > 0 else float("nan"))
