"""The design model against a stock Geant4 + CRV response and reco sample of the same generated muons (paired).

Stock input: TFileService files holding the CrvStepTableDumper trees (``dump/gen``) and the CrvRecoTableDumper trees
(``crvdump/pulses``, ``crvdump/clusters``, ``crvdump/events``) of one job, every generated event kept. The geometry of
the stock job must be the design's (the nominal Design reproduces the stock bar indices, so bar b is the same counter
in both arms).

Fast side: every generated muon (|pdg| 13) of an event as a straight line from its generated state; expected PE per
counter end (optics), per (event, sector, layer, end) summed over the crossed counters, P(layer hit) and P(k of N).
Per sector, paired over events:
  pe            stock PE (pulses on the sector's counters) over the model's, per layer and read-out end, as the ratio
                of sums with its paired standard error (events where the model crosses that layer);
  layer_hit     fraction of (event, layer) rows with an end at or above the PE threshold, stock vs model mean P;
  by_chord      the layer_hit rows binned by the model's total chord in the layer (closure.chord_bins; arm a stock,
                arm b the model): short chords are the corner crossings next to gaps;
  coincidence   fraction of events with a stock coincidence cluster in the sector (a member pulse on one of its
                counters) vs the model's mean P_coinc, over events whose muons cross the sector.
Electrons, photons and secondaries reach the stock arm only; the model has primary muons (W9 primary_muon_lines).
"""
from __future__ import annotations

import awkward as ak
import numpy as np
from hepsimbench.paired import paired_ratio
from scipy.special import pdtr

from .. import tables as T
from ..reco import reftables as RT
from . import closure as CL
from . import fom as F
from . import module as M
from . import veto as V


def _ekey(run, subrun, event):
    return (np.asarray(run, np.int64) << 42) | (np.asarray(subrun, np.int64) << 21) | np.asarray(event, np.int64)


def read_stock(paths):
    """dict: events (keys), muons (event index, origin, direction, p), pulses (event index, bar, side, pe), clusters
    (event index, member bars as a list per cluster)."""
    ev = RT.read(paths, "events", ["run", "subrun", "event"])
    keys = np.unique(_ekey(ak.to_numpy(ev.run), ak.to_numpy(ev.subrun), ak.to_numpy(ev.event)))
    gen = T.read_many(paths, "gen", T.KEY + ["pdg", "x", "y", "z", "px", "py", "pz"])
    gen = gen[np.abs(gen.pdg.to_numpy()) == 13]
    gi = np.searchsorted(keys, _ekey(gen.run, gen.subrun, gen.event))
    pv = gen[["px", "py", "pz"]].to_numpy(np.float64)
    p = np.linalg.norm(pv, axis=1)
    muons = dict(event=gi, origin=gen[["x", "y", "z"]].to_numpy(np.float64), direction=pv / p[:, None], p=p)
    pu = RT.read(paths, "pulses", ["run", "subrun", "event", "idx", "bar", "sipm", "pe"])
    pe_ev = np.searchsorted(keys, _ekey(ak.to_numpy(pu.run), ak.to_numpy(pu.subrun), ak.to_numpy(pu.event)))
    pulses = dict(event=pe_ev, idx=ak.to_numpy(pu.idx).astype(np.int64), bar=ak.to_numpy(pu.bar).astype(np.int64),
                  side=np.where(np.isin(ak.to_numpy(pu.sipm) % 4, (0, 2)), 0, 1), pe=ak.to_numpy(pu.pe).astype(float))
    cl = RT.read(paths, "clusters", ["run", "subrun", "event", "pulses"])
    cl_ev = np.searchsorted(keys, _ekey(ak.to_numpy(cl.run), ak.to_numpy(cl.subrun), ak.to_numpy(cl.event)))
    # member pulse keys -> bars, through (event, pulse idx)
    pk = pulses["event"] * (1 << 20) + pulses["idx"]
    order = np.argsort(pk)
    n = ak.to_numpy(ak.num(cl.pulses))
    mem = ak.to_numpy(ak.flatten(cl.pulses)).astype(np.int64)
    mk = np.repeat(cl_ev, n) * (1 << 20) + mem
    pos = order[np.searchsorted(pk[order], mk)]
    if len(pos) and not np.array_equal(pk[pos], mk):
        raise ValueError("a cluster member pulse is missing from crvdump/pulses")
    clusters = dict(event=np.repeat(cl_ev, n), cluster=np.repeat(np.arange(len(n)), n), bar=pulses["bar"][pos])
    return dict(n_events=len(keys), muons=muons, pulses=pulses, clusters=clusters, paths=list(paths))


def _ratio(a, b):
    """Ratio of sums of paired samples a, b with its delta-method standard error (hepsimbench.paired.paired_ratio)."""
    if len(a) < 2 or float(b.sum()) <= 0:
        return float("nan"), float("nan")
    q = paired_ratio(b, a)
    return q["ratio"], q["ratio_se"]


def compare(stock, design=M.Design(), ctx=None, cfg=F.FomConfig(), dtype=np.float64, sectors=None):
    """Per-sector paired comparison (dict) of ``stock`` (read_stock) with the design model on the same muons."""
    ctx = ctx or F.Context()
    yields = {n: s.yield_per_mev for n, s in ctx.sectors.items()}
    dg = M.build(design, ctx.counters, yields)
    mu = stock["muons"]
    idx, pos = V.sector_crossings(dg, mu["origin"], mu["direction"], dtype)
    if cfg.stack_range:                          # crossings the muon reaches through the designed stack
        keep, _ = V.stack_range(dg, mu["origin"], mu["direction"], mu["p"], idx, pos)
        idx, pos = idx[keep], pos[keep]
    pe = F.sector_pe(dg, ctx, idx, pos, mu["p"], cfg.optics, dtype).astype(np.float64)
    names = dg.sector_names
    req = F._stock_required(ctx.cuts)
    nev, nl = stock["n_events"], int(dg.n_layers.max())
    ev_x = mu["event"][idx[:, 0]]
    sec_x, lay_x = dg.sector[idx[:, 1]], dg.layer[idx[:, 1]]
    path = np.linalg.norm(np.asarray(pos[:, 3:], np.float64) - np.asarray(pos[:, :3], np.float64), axis=1)
    all_rows = []
    pu, cl = stock["pulses"], stock["clusters"]
    sec_p, lay_p = dg.sector[pu["bar"]], dg.layer[pu["bar"]]
    # the model's P_coinc per (muon, sector), with the finder cuts when the config has them, combined per event
    thr_s = np.array([float(design.pe_threshold or ctx.cuts[nm].pe_threshold) for nm in names])
    k_s = np.array([int(V.required_layers(int(dg.n_layers[s]), req[nm], design.coincidence_layers,
                                          design.spare_layers)) for s, nm in enumerate(names)])
    _, (gt, gs, pcm) = V.p_miss(len(mu["p"]), idx[:, 0], sec_x, lay_x, pe, dg.n_layers, thr_s, k_s,
                                F._finder_cfg(dg, ctx, idx[:, 1], cfg, None) if cfg.finder_cuts else None,
                                V.group_index(names, cfg.coincidence_groups))
    miss_es = np.ones((nev, len(names)))
    np.multiply.at(miss_es, (mu["event"][gt], gs), 1.0 - pcm)
    out = dict(n_events=nev, n_muons=len(mu["p"]), n_crossings=int(len(idx)), dtype=np.dtype(dtype).name,
               pe_scale=cfg.optics.pe_scale, design=design.as_dict(), sectors={},
               finder_cuts=bool(cfg.finder_cuts))
    for s, nm in enumerate(names):
        if sectors and nm not in sectors:
            continue
        xs = sec_x == s
        if not xs.any():
            continue
        thr, k = float(thr_s[s]), int(k_s[s])
        # (event, layer, end) sums, both arms, on the events the model crosses
        fast = np.zeros((nev, nl, 2))
        np.add.at(fast, (ev_x[xs], lay_x[xs]), pe[xs])
        st = np.zeros((nev, nl, 2))
        ps = sec_p == s
        np.add.at(st, (pu["event"][ps], lay_p[ps], pu["side"][ps]), pu["pe"][ps])
        crossed = np.zeros((nev, nl), bool)
        crossed[ev_x[xs], lay_x[xs]] = True
        rows = np.argwhere(crossed)
        per_layer = []
        for j in range(int(dg.n_layers[s])):
            r = rows[rows[:, 1] == j, 0]
            if len(r) < 2:
                continue
            ends = [_ratio(st[r, j, e], fast[r, j, e]) for e in (0, 1)]
            per_layer.append(dict(layer=j, rows=int(len(r)), pe_stock=float(st[r, j].sum(1).mean()),
                                  pe_model=float(fast[r, j].sum(1).mean()), ratio_end0=ends[0][0],
                                  ratio_end0_err=ends[0][1], ratio_end1=ends[1][0], ratio_end1_err=ends[1][1]))
        hit_st = (st[rows[:, 0], rows[:, 1]] >= thr).any(1)
        p_end = 1.0 - np.where(fast > 0, pdtr(np.ceil(thr) - 1.0, fast), 1.0)
        p_hit = 1.0 - (1.0 - p_end).prod(2)
        ph = p_hit[rows[:, 0], rows[:, 1]]
        chord = np.zeros((nev, nl))
        np.add.at(chord, (ev_x[xs], lay_x[xs]), path[xs])
        lc = chord[rows[:, 0], rows[:, 1]]
        all_rows.append((lc, hit_st, ph, st[rows[:, 0], rows[:, 1]].sum(1), fast[rows[:, 0], rows[:, 1]].sum(1)))
        evs = np.unique(ev_x[xs])
        pc = 1.0 - miss_es[evs, s]
        has_cl = np.zeros(nev, bool)
        has_cl[cl["event"][dg.sector[cl["bar"]] == s]] = True
        c_st = has_cl[evs]
        out["sectors"][nm] = dict(
            events=int(len(evs)), rule=f"{k} of {int(dg.n_layers[s])}, {thr:g} PE", pe=per_layer,
            pe_ratio=_ratio(st[rows[:, 0], rows[:, 1]].sum(1), fast[rows[:, 0], rows[:, 1]].sum(1)),
            layer_hit_stock=float(hit_st.mean()), layer_hit_model=float(ph.mean()),
            layer_hit_diff_err=float(np.std(hit_st - ph, ddof=1) / np.sqrt(len(ph))) if len(ph) > 1 else float("nan"),
            coinc_stock=float(c_st.mean()), coinc_model=float(pc.mean()),
            coinc_diff_err=float(np.std(c_st - pc, ddof=1) / np.sqrt(len(pc))) if len(pc) > 1 else float("nan"),
            miss_stock=int((~c_st).sum()), miss_model=float((1 - pc).sum()),
            by_chord=CL.chord_bins(*all_rows[-1]))
    out["by_chord"] = CL.chord_bins(*(np.concatenate(c) for c in zip(*all_rows))) if all_rows else []
    return out


def geometry_check(paths, design=M.Design(), ctx=None, max_steps=500_000, tol=0.01):
    """Stock CrvStep midpoints (dump/steps) in the design bar of the same index, in its local frame: the fraction
    inside (within tol mm; the dump stores float32 positions) and the largest excess. 1.0 means the stock geometry
    is the design's."""
    ctx = ctx or F.Context()
    dg = M.build(design, ctx.counters, {n: s.yield_per_mev for n, s in ctx.sectors.items()})
    st = T.read_many(paths, "steps", ["bar", "x0", "y0", "z0", "x1", "y1", "z1"]).head(max_steps)
    b = st.bar.to_numpy().astype(np.int64)
    mid = 0.5 * (st[["x0", "y0", "z0"]].to_numpy(np.float64) + st[["x1", "y1", "z1"]].to_numpy(np.float64))
    loc = np.einsum("mj,mij->mi", mid - dg.center[b], dg.axes[dg.sector[b]])
    excess = (np.abs(loc) - dg.halflen[b]).max(1)
    return dict(steps=int(len(b)), inside=float((excess <= tol).mean()) if len(b) else float("nan"),
                max_excess_mm=float(excess.max()) if len(b) else float("nan"))


def window_edge_events(paths, window_end, margin):
    """Event keys to leave out of a paired comparison, in both arms: events with a primary muon whose truth start time
    (dump/particles st, the cosmic time offset included) is at or after window_end - margin [ns]. Their CRV hits can
    fall after the end of the digitised event window, so the stock chain records nothing while the model (no time
    window) sees the crossings. Also returns counts at both window edges for the record."""
    pa = T.read_many(paths, "particles", T.KEY + ["isprim", "pdg", "st"])
    pa = pa[(pa.isprim.to_numpy() == 1) & (np.abs(pa.pdg.to_numpy()) == 13)]
    st = pa.st.to_numpy(np.float64)
    k = _ekey(pa.run, pa.subrun, pa.event)
    late = st >= window_end - margin
    info = dict(window_end_ns=float(window_end), margin_ns=float(margin), primaries=int(len(st)),
                start_min_ns=float(st.min()) if len(st) else float("nan"),
                start_max_ns=float(st.max()) if len(st) else float("nan"),
                late_primaries=int(late.sum()), early_primaries=int((st < margin).sum()))
    return np.unique(k[late]), info


def inefficiency(stock, gen_paths, design=M.Design(), ctx=None, cfg=F.FomConfig(), dtype=np.float64,
                 proxy=F.PROXY, window=None):
    """CE-proxy veto inefficiency, paired over generated events: events with a proxy muon (fom.proxy_hits) among
    every generated event of the gen dump; stock miss = no coincidence cluster anywhere (events absent from the
    stock reco, which keeps only events with CRV steps, are misses); model = prod over the event's muons of P_miss.
    window: None (all events) or (window_end, margin) ns: leave out, in both arms, the events of window_edge_events."""
    ctx = ctx or F.Context()
    dg = M.build(design, ctx.counters, {n: s.yield_per_mev for n, s in ctx.sectors.items()})
    gen = T.read_many(gen_paths, "gen", T.KEY + ["pdg", "x", "y", "z", "px", "py", "pz"])
    ek_all = _ekey(gen.run, gen.subrun, gen.event)
    n_gen_events = int(len(np.unique(ek_all)))
    gen = gen[np.abs(gen.pdg.to_numpy()) == 13]
    o = gen[["x", "y", "z"]].to_numpy(np.float64)
    pv = gen[["px", "py", "pz"]].to_numpy(np.float64)
    p = np.linalg.norm(pv, axis=1)
    d = pv / np.where(p > 0, p, 1.0)[:, None]
    ek = _ekey(gen.run, gen.subrun, gen.event)
    sel = np.isin(ek, np.unique(ek[F.proxy_hits(o, d, proxy) & (p > 0)]))
    o, d, p, ek = o[sel], d[sel], p[sel], ek[sel]
    idx, pos = V.sector_crossings(dg, o, d, dtype)
    if cfg.stack_range:
        keep, _ = V.stack_range(dg, o, d, p, idx, pos)
        idx, pos = idx[keep], pos[keep]
    pe = F.sector_pe(dg, ctx, idx, pos, p, cfg.optics, dtype)
    names = dg.sector_names
    req = F._stock_required(ctx.cuts)
    thr0 = np.array([ctx.cuts[nm].pe_threshold for nm in names], np.float64)
    thr = np.full_like(thr0, design.pe_threshold) if design.pe_threshold is not None else thr0
    k = np.array([V.required_layers(int(dg.n_layers[s]), req[nm], design.coincidence_layers, design.spare_layers)
                  for s, nm in enumerate(names)])
    pm, _ = V.p_miss(len(p), idx[:, 0], dg.sector[idx[:, 1]], dg.layer[idx[:, 1]], pe, dg.n_layers, thr, k,
                     F._finder_cfg(dg, ctx, idx[:, 1], cfg, None) if cfg.finder_cuts else None,
                     V.group_index(names, cfg.coincidence_groups))
    ue, inv = np.unique(ek, return_inverse=True)
    pm_ev = np.ones(len(ue))
    np.multiply.at(pm_ev, inv, pm)
    win_info = None
    if window is not None:
        late, win_info = window_edge_events(stock["paths"], *window)
        keep_ev = ~np.isin(ue, late)
        win_info["dropped_events"] = int((~keep_ev).sum())
        ue, pm_ev = ue[keep_ev], pm_ev[keep_ev]
    # stock: events with a cluster (stock keys are run/subrun/event of the reco dump)
    ev = RT.read(stock["paths"], "events", ["run", "subrun", "event"])
    sk = np.unique(_ekey(ak.to_numpy(ev.run), ak.to_numpy(ev.subrun), ak.to_numpy(ev.event)))
    has = np.zeros(len(sk), bool)
    has[np.unique(stock["clusters"]["event"])] = True
    pos_ = np.searchsorted(sk, ue)
    found = (pos_ < len(sk)) & (sk[np.minimum(pos_, len(sk) - 1)] == ue)
    miss_st = ~(found & has[np.minimum(pos_, len(sk) - 1)])
    n = len(ue)
    diff = miss_st.astype(float) - pm_ev
    return dict(generated_events=n_gen_events, proxy_events=int(n), stock_misses=int(miss_st.sum()),
                stock_inefficiency=float(miss_st.mean()), model_expected_misses=float(pm_ev.sum()),
                model_inefficiency=float(pm_ev.mean()),
                diff=float(diff.mean()), diff_err=float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                both_miss=int((miss_st & (pm_ev > 0.5)).sum()), window=win_info)
