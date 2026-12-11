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
"""
from __future__ import annotations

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
                                  # template peak 4.99 mV (CRVResponse prolog_v12, singlePEWaveform_v3, stretch 1.047)
    sipms_per_end: int = 2        # the PE of an end is shared binomially by its SiPMs (one per fiber)
    t_offset: float = 0.0         # ns: reconstructed pulse time minus mean photon arrival (calibrated likewise)
    window: tuple = (200.0, 1500.0)   # digitisation window in the bunch, as onspill (stock 200-1500 ns)
    period: float = 1695.0


# ------------------------------------------------------------------------------------------------------- geometry
def _counters_values(counters):
    from .. import geometry as G
    from ..design import layout as LA
    return G.parse_simpleconfig(LA.read_text(counters))


def sector_geom(dg, counters):
    """coinc.SectorGeom of a design (boxes or prisms): counters numbered across the sectors of one sector type as the
    stock finder does (crs.precedingSectorFor), positions along width and thickness in Mu2e coordinates, read-out end
    positions along the length. Sectors absent from the counters file (fillers, segments) take their parent's
    settings and follow it in the chain."""
    from ..design import layout as LA
    c = _counters_values(counters)
    names = list(dg.sector_names)
    stock = [n for n in names if f"crs.sectorType{n}" in c]

    def key(n):
        return n if n in stock else LA.parent_of(n, stock)

    ns = len(names)
    st = np.array([int(c[f"crs.sectorType{key(n)}"]) for n in names])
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


def finder_cuts(dg, cuts):
    """Finder cuts per design sector name (fillers and segments take their parent's), with the design's PE threshold
    and its k of N (design.veto.required_layers) when the design sets them."""
    from dataclasses import replace
    from ..design import layout as LA
    from ..design import veto as V
    stock = [n for n in dg.sector_names if n in cuts]
    d = dg.design
    out = {}
    for s, n in enumerate(dg.sector_names):
        c = cuts[n if n in cuts else LA.parent_of(n, stock)]
        k = int(V.required_layers(int(dg.n_layers[s]), int(c.coincidence_layers), d.coincidence_layers,
                                  d.spare_layers))
        out[n] = replace(c, coincidence_layers=k,
                         **({"pe_threshold": float(d.pe_threshold)} if d.pe_threshold is not None else {}))
    return out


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


def deposit_pe(pieces, dg, ctx, optics, cfg=DesignResponse(), dtype=np.float64):
    """Expected PE [n, 2] and mean photon arrival delay [n, 2] (ns after the deposit) at the two ends of each piece."""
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
    pe, tm, _ = F.sector_pe(dg, ctx, idx, np.concatenate([a, b], 1), p, optics, dtype, times="mean",
                             n_samples=1)            # a point deposit: the 1 mm chord at its midpoint
    dedx = float(eloss.dedx_restricted(materials.POLYSTYRENE, np.array([cfg.p_ref]), np.inf)[0])
    scale = np.asarray(pieces["edep"], np.float64) / (dedx * 2 * half)
    return (pe * scale[:, None]).astype(dtype), np.asarray(tm, np.float64)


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


def find(P, G, cuts, nbars, fcfg=None, use_jax=True):
    """Clusters of the pulses with the stock finder (JAX tiers + NumPy fallback, or NumPy only): the cluster dict
    fastmc.coinc_table reads (with cl_pos and the pulse table under "pulses")."""
    fcfg = fcfg or C.FinderConfig(cuts=dict(cuts))
    status = np.zeros(nbars * 4, np.int64)
    cols = [P[k] for k in ("idx", "bar", "sipm", "time", "pe", "seq")]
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
            dtype=np.float64):
    """Mixed pool steps (fastmc.draw) -> coincidence table on the design (fastmc.coinc_table columns) and the
    deposit coverage (kept / total deposit energy). dtype: the deposit PE arithmetic (float32 or float64)."""
    dtype = np.dtype(dtype).type          # the optics take the scalar type (np.float32), not a dtype instance
    import time as _time
    from . import fastmc as FM
    from . import rebin as RB
    timers = timers if timers is not None else {}
    nl = int(np.max(dg.n_layers))
    if nl > C.N_LAYERS:            # the finder's layer slots: a 5th layer would be dropped or read as the other side
        raise ValueError(f"design MC: {nl} layers per module; the stock finder (reco.coinc) handles at most "
                         f"{C.N_LAYERS}")
    G = sector_geom(dg, ctx.counters)
    cuts = finder_cuts(dg, ctx.cuts)
    ev = np.asarray(steps["event"], np.int64)
    n = len(timing.keys)
    outs, kept, tot = [], 0.0, 0.0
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
        pe, delay = deposit_pe(pieces, dg, ctx, optics, cfg, dtype)
        t2 = _time.perf_counter()
        P = make_pulses(pieces, pe, delay, timing, rng, cfg)
        t3 = _time.perf_counter()
        outs.append(find(P, G, cuts, dg.nbars, use_jax=use_jax))
        t4 = _time.perf_counter()
        for k, v in (("rebin_s", t1 - t0), ("optics_s", t2 - t1), ("pulses_s", t3 - t2), ("finder_s", t4 - t3)):
            timers[k] = timers.get(k, 0.0) + v
        timers["pulses"] = timers.get("pulses", 0) + len(P["ev"])
        timers["deposits"] = timers.get("deposits", 0) + len(pieces["bar"])
    return FM.coinc_table(outs, dg), (kept / tot if tot > 0 else float("nan"))
