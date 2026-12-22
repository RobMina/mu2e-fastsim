"""Figures of merit of one CRV design point: veto inefficiency, deadtime, light-yield margin and cost proxy.

  inefficiency       mean over the muon sample of P_miss (veto.py), with its standard error, leaving out the muons
                     that stop in the CRV before the CE-like region (stack_range; stopped_fraction); split into
                     ``inefficiency_covered`` (muons that cross at least one counter) and ``uncovered_fraction``;
                     per sector: each muon assigned to the highest sector (largest y of its crossings);
  deadtime           deadtime.py (absolute with a calibration file, ``deadtime_rate_ratio`` always);
  ly_margin          min over sectors of the design's minimum light yield along the counter (better end, normal
                     incidence, aged by ``aging_c1``) over the nominal design's (aged by ``aging_ref``);
  cost               mean of the four cost terms (module.cost_terms), each normalised to the nominal design, or
                     with FomConfig.cost_weights their weighted mean (sum w_k term_k / sum w_k), e.g. by price;
  inefficiency_pe    with FomConfig.extra_pe_thresholds: the inefficiency (and its per-sector split) at each listed
                     threshold, one PE threshold in every sector, on the same crossings and expected PE (the
                     deadtime and the other figures stay at the design's thresholds); with FomConfig.finder_arms
                     also each threshold ("design" or the value) with each finder arm, labelled "<threshold>|<arm>"
                     (arms: parse_finder_arm, e.g. "corrected", "off", "slope:T3=-6:6+nospread").
With FomConfig.keep_p_miss the result also carries ``p_miss``: {label: float32 [n] P_miss per muon, NaN for the
muons that stop}, label "design" for the design's thresholds and the threshold for each extra one, for paired
comparisons of designs on the same muons (not JSON: pop it before writing). With below-plane replicas (not every muon
one unweighted track) P_miss is NaN only where no replica lives, and ``p_miss_weight`` (float32 [n]) carries each
muon's live weight, the weight it has in the inefficiency.
The nominal design is the Design() of the same counters file, run through the same code.
"""
from __future__ import annotations

import dataclasses
import os
import time
from dataclasses import dataclass, field

import numpy as np

from mu2efastsim import eloss, materials
from .. import runconfig as RC
from ..response import lookup
from . import deadtime as DT
from . import module as M
from . import optics as O
from . import veto as V

COST_TERMS = ("scint_m3", "channels", "absorber_t", "fiber_m_mm2")   # module.cost_terms keys


def cost_of(rel, weights=()):
    """Cost proxy from the per-term ratios to the nominal design: the mean (weights empty) or sum w_k rel_k / sum w_k
    over (term, weight) pairs naming every COST_TERMS key once with weights >= 0 and a positive sum."""
    if not weights:
        return float(np.mean(list(rel.values())))
    w = dict(weights)
    if len(w) != len(tuple(weights)) or set(w) != set(COST_TERMS):
        raise ValueError(f"cost_weights must name each of {COST_TERMS} once, got {tuple(w)}")
    if any(v < 0 for v in w.values()) or sum(w.values()) <= 0:
        raise ValueError(f"cost_weights must be >= 0 with a positive sum, got {w}")
    return float(sum(w[k] * rel[k] for k in COST_TERMS) / sum(w.values()))


# CE-like proxy region (Mu2e mm): a cylinder about the DS axis from the stopping target to the tracker end
PROXY = dict(x=-3904.0, y=0.0, r=800.0, z0=5400.0, z1=11800.0)


BLOCK_MUONS = 5000   # FomConfig.block_muons: replicas peak near 0.8 GB per 1k muons in a block (rectangles)


def muon_blocks(n, size):
    """Consecutive slices of n muons, `size` each (one slice when size <= 0 or n <= size)."""
    size = int(size) if size and size > 0 else max(n, 1)
    return [slice(a, min(a + size, n)) for a in range(0, n, size)] or [slice(0, 0)]


def sub_muons(muons, sel):
    """The muons at positions sel (a slice or indices): their lines and below-plane material (FomConfig.below). A
    sample with replica segments marks its blocks ("replica_view"), so a block without affected muons is still scored
    as the sample's view (below.track_view): each muon then takes the same path in every block."""
    out = {k: np.asarray(muons[k])[sel] for k in ("origin", "direction", "p")}
    rp = muons.get("below")
    if muons.get("replica_view") or (rp is not None and len(rp.aff)):
        out["replica_view"] = True
    for k in ("below", "world"):
        if muons.get(k) is not None:
            if isinstance(sel, slice) and sel.indices(len(muons["p"]))[2] == 1:
                a, b, _ = sel.indices(len(muons["p"]))
                out[k] = muons[k].block(a, b)
            else:
                out[k] = muons[k].subset(np.arange(len(muons["p"]))[sel] if isinstance(sel, slice) else sel)
    return out


@dataclass(frozen=True)
class FomConfig:
    optics: O.OpticsConfig = field(default_factory=O.OpticsConfig)
    deadtime: DT.DeadtimeConfig = field(default_factory=DT.DeadtimeConfig)
    aging_o1: float = 1.0      # light-yield factor for the inefficiency
    aging_c1: float = 0.94 ** 5   # Mu2e-II end of run (6 %/yr, 5 yr)
    aging_ref: float = 0.86    # nominal Run 2 counter at the end of Mu2e
    finder_cuts: bool = True   # the finder's slope and minimum-cluster-PE cuts in P_coinc (veto.finder_factor)
    stack_range: bool = True   # muons lose energy in the designed stack; those that stop before the CE-like region
                               # are left out of the inefficiency (they cannot reach the tracker)
    stack_model: str = "range_out"   # below.stack_reach: "range_out" (stock range_out: bars, absorbers and module
                                     # sheets in path order, CSDA range tables, straggled stop point) or "mean"
                                     # (veto.stack_range: mean loss at the entry |p|, no sheets; straight lines only)
    cost_weights: tuple = ()   # (cost term, weight) pairs over COST_TERMS: cost = sum w_k rel_k / sum w_k;
                               # () = the plain mean of the four terms (equal weights)
    coincidence_groups: tuple = ()   # (sector, group label) pairs: sectors searched together for coincidences, as
                                     # Offline's finder searches one sector type (sector_type_groups), each hit with
                                     # its own sector's cuts; () = every sector alone (veto.p_miss)
    prism_finder_positions: str = "weighted"   # triangular prisms: the finder's layer position (veto.finder_factor)
    rect_finder: str = "any"   # rectangles, stock slope test: "any" combination of the crossed counters per read-out
                               # side, as Offline's finder searches them, or the earlier "most_lit" counter per layer
                               # (veto.finder_factor)
    time_window: object = None   # veto.TimeWindowConfig: the finder's coincidence time window (veto.p_miss timing);
                                 # None = no time window (the k-of-N, threshold and finder cuts only)
    slope_windows: tuple = ()   # (stock sector, min_slope, max_slope): the finder's slope window of that sector and
                                # its placed fillers replaced (finder_config); () = Offline's stock windows
    placement: object = None   # placement.PlacementConfig: lay the design out (layout.py) and place it in the
                               # detector envelope (placement.py), scoring every placed variant; None = module.build
                               # on the stock sector positions, no envelope
    extra_pe_thresholds: tuple = ()   # PE thresholds (one value in every sector) also scored for the inefficiency
                                      # (``inefficiency_pe``), on the same crossings
    keep_p_miss: bool = False  # return the per-muon P_miss arrays (``p_miss``) for paired comparisons
    finder_arms: tuple = ()    # extra finder variants scored on the same crossings at every threshold
                               # (``inefficiency_pe`` labels "<threshold>|<arm>"; parse_finder_arm): e.g. "off" = no
                               # slope or cluster-PE cuts (k-of-N only), "slope:T3=-6:6" = a wider window, "corrected"
                               # = finder_x_correction (a diagnostic), "line" / "stock" = that slope test
    finder_slope_test: str = "stock"   # the finder's slope test (veto.finder_factor slope_test): "stock" = Offline's
                                       # consecutive-slope window and spread cuts on the hit counters' centres, over
                                       # every k-layer combination of hits per read-out side; "line"
                                       # = one straight line through every hit counter with its slope in the window
                                       # (the slope cut fixed for layers that do not step uniformly)
    finder_hit_frac: float = None   # stock slope test: a crossed counter end is a finder hit if its expected PE is
                                    # >= this x the layer's PE threshold (the layer's most-lit end always is); None =
                                    # time_window.candidate_min_frac, else veto.TimeWindowConfig's (0.5); 0 = every
                                    # end with light (veto.finder_factor candidate_min_frac)
    below: object = None   # below.BelowConfig: material between the MSC plane and the bars (the stock tier-1 chain:
                           # straggled loss, range-out, Highland at material centroids) as replica tracks of the
                           # affected muons; None = straight lines from the MSC plane (no material below it)
    crossings_backend: str = "auto"    # bar, absorber and sheet crossings of the lines and replica segments:
                                       # "numpy" (veto.sector_crossings, veto._paths), "jax" (segments_jax: slab
                                       # and window on the device; the same rows), "device" (stack_jax: those
                                       # crossings and the stack's range-out in one device call per block; the
                                       # same rows, values to rounding) or "auto" (device for replicas when
                                       # installed, numpy for lines)
    time_window_backend: str = "auto"  # the time window's samples and window search (veto.time_window_factor):
                                       # "jax" (timewindow_jax: equal to "numpy" up to float rounding, about 2x
                                       # (lines) to 4x (replicas) faster), "numpy", or "auto" (jax when installed);
                                       # used by the host p_miss only (the device p_miss has its own window)
    light_backend: str = "auto"        # expected PE and arrival times of the reached rows (optics.expected_pe(_native)):
                                       # "jax" (every sector in one device call, scintfibrefastsim optics_jax: equal
                                       # to "numpy" up to float rounding), "numpy", or "auto" (jax when installed)
    p_miss_backend: str = "auto"       # P_miss per block (veto.p_miss: groups, k-of-N, finder cuts, time window):
                                       # "jax" (pmiss_jax: one device call per block, within 1e-12 of "numpy"),
                                       # "numpy", or "auto" (jax when installed and the finder options allow it)
    block_muons: int = BLOCK_MUONS     # muons scored together (crossings, stack, light, P_miss), so memory does not
                                       # grow with the sample; per-muon results do not depend on it. 0 = all at once


def attach_below(muons, cfg, dg0, cache_dir=None, log=None):
    """With cfg.below, add the below-plane material (design-independent, below.py) to the muons: mode "range" the world
    along the straight lines (muons['world'], below.build_world), mode "replicas" the replica tracks of the affected
    muons (muons['below'], below.build_replicas). cache_dir defaults to $CRVFS_BELOW_CACHE. Returns muons."""
    if cfg.below is None or muons.get("below") is not None or muons.get("world") is not None:
        return muons
    from . import below as BL
    cache_dir = cache_dir or os.environ.get("CRVFS_BELOW_CACHE")
    if cfg.below.mode == "replicas":
        muons["below"] = BL.build_replicas(muons, cfg.below, dg0, cache_dir, log)
    elif cfg.below.mode == "range":
        muons["world"] = BL.build_world(muons, cfg.below, dg0, cache_dir, log)
    else:
        raise ValueError(f"below mode {cfg.below.mode!r}: expected 'range' or 'replicas'")
    return muons


def _cut_below(muons, cfg, dg0, placed, cache_dir=None):
    """(muons, info) for scoring a placed variant: with below-plane replicas and a placement that cuts the fixed
    shielding back (Placed.notch_cuts, offset_ends notch), the muons with the replicas of the cut world
    (below_cuts.build_cut_replicas: the muons the cuts can change carried again) and what was redone; else the muons
    as they are and None. Mode "range" has no cut world: refused rather than scored in shielding the design removed."""
    cuts = getattr(placed, "notch_cuts", ())
    if cfg.below is None or not cuts:
        return muons, None
    if cfg.below.mode != "replicas":
        raise NotImplementedError("below mode 'range' with offset_ends notch: the straight-line world is not cut back; "
                                  "use below replicas (> 0)")
    from . import below_cuts as BC
    cache_dir = cache_dir or os.environ.get("CRVFS_BELOW_CACHE")
    rep, info = BC.build_cut_replicas(muons, cfg.below, dg0, cuts, cache_dir, base=muons.get("below"))
    return dict(muons, below=rep), info


def proxy_entry_t(origin, direction, proxy=PROXY):
    """Path parameter where each line enters the proxy cylinder (inf for lines that miss it)."""
    o = np.asarray(origin, np.float64) - [proxy["x"], proxy["y"], 0.0]
    d = np.asarray(direction, np.float64)
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2 * (o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1])
    c = o[:, 0] ** 2 + o[:, 1] ** 2 - proxy["r"] ** 2
    disc = b * b - 4 * a * c
    t = np.where((disc > 0) & (a > 0), (-b - np.sqrt(np.maximum(disc, 0.0))) / np.where(a > 0, 2 * a, 1.0), np.inf)
    return np.where(proxy_hits(origin, direction, proxy), np.maximum(t, 0.0), np.inf)


def proxy_hits(origin, direction, proxy=PROXY):
    """Lines (origin, direction) that pass through the proxy cylinder (axis along z)."""
    o = np.asarray(origin, np.float64) - [proxy["x"], proxy["y"], 0.0]
    d = np.asarray(direction, np.float64)
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2 * (o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1])
    c = o[:, 0] ** 2 + o[:, 1] ** 2 - proxy["r"] ** 2
    disc = b * b - 4 * a * c
    ok = (disc > 0) & (a > 0)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    t1, t2 = (-b - sq) / np.where(ok, 2 * a, 1), (-b + sq) / np.where(ok, 2 * a, 1)
    z1, z2 = o[:, 2] + t1 * d[:, 2], o[:, 2] + t2 * d[:, 2]
    zlo, zhi = np.minimum(z1, z2), np.maximum(z1, z2)
    return ok & (zhi > proxy["z0"]) & (zlo < proxy["z1"])


def muons_from_gen(gen, proxy=PROXY):
    """CE-like proxy muons from a CRY gen table (pandas: pdg, x, y, z, px, py, pz): dict origin, direction, p."""
    mu = gen[np.abs(gen.pdg.to_numpy()) == 13]
    o = mu[["x", "y", "z"]].to_numpy(np.float64)
    pv = mu[["px", "py", "pz"]].to_numpy(np.float64)
    p = np.linalg.norm(pv, axis=1)
    d = pv / np.where(p > 0, p, 1.0)[:, None]
    k = proxy_hits(o, d, proxy) & (p > 0)
    return dict(origin=o[k], direction=d[k], p=p[k], n_generated_muons=int(len(mu)))


@dataclass
class Context:
    """What one evaluation reads: counters file, per-sector stock response and cuts, lookup tables."""
    counters: str = M.RUN2_COUNTERS
    sectors: dict = field(default_factory=lambda: dict(RC.RUN2_SECTORS))
    cuts: dict = field(default_factory=lambda: dict(RC.RUN2_CUTS))
    lookup_dir: str | None = None
    tables: dict = field(default_factory=dict)
    substitutions: dict = field(default_factory=dict)
    native_lookup_dir: str | None = None   # tables of the design's own counters (OpticsConfig.table_mode "native")
    native_tables: dict = field(default_factory=dict)
    native_substitutions: dict = field(default_factory=dict)

    def table_for(self, name, native=False):
        """The sector's stock table if present, else the available table of the same reflector kind closest in
        length (recorded in substitutions); native: the same from native_lookup_dir (native_substitutions)."""
        want = self.sectors[name].table
        if native and not self.native_lookup_dir:
            raise ValueError("table_mode 'native' needs Context.native_lookup_dir")
        d = self.native_lookup_dir if native else self.lookup_dir
        tables, subs = (self.native_tables, self.native_substitutions) if native else (self.tables, self.substitutions)
        if want not in tables:
            try:
                tables[want] = O.TableModel.from_lookup(lookup.load(want, d))
            except FileNotFoundError:
                tables[want] = None
        if tables[want] is not None:
            return tables[want]
        import glob
        import os
        avail = [os.path.basename(p)[len("LookupTable_"):] for p in
                 glob.glob(os.path.join(d or lookup.lookup_dir(), "LookupTable_*"))]
        avail = [a for a in avail if not a.endswith(".json")]
        refl = want.endswith("_1")
        cands = [a for a in avail if a.endswith("_1") == refl] or avail
        if not cands:
            raise FileNotFoundError(f"no lookup tables in {d or lookup.lookup_dir()}")
        best = min(cands, key=lambda a: abs(float(a.split("_")[0]) - float(want.split("_")[0])))
        subs[want] = best
        if best not in tables:
            tables[best] = O.TableModel.from_lookup(lookup.load(best, d))
        return tables[best]


def sector_type_groups(counters):
    """FomConfig.coincidence_groups of Offline's finder: every sector grouped by its crs.sectorType, as
    CrvCoincidenceFinder keys its hit map (pairs (sector, "type<t>")). counters: a counters file (Offline-relative or
    absolute path, as module.build) or its text."""
    from .. import geometry as G
    cfg = G.parse_simpleconfig(counters if "crs.sectorNames" in counters else open(G.find_counters(counters)).read())
    return tuple((n, f"type{int(float(cfg[f'crs.sectorType{n}']))}") for n in cfg["crs.sectorNames"])


def _stock_required(cuts):
    return {n: int(c.coincidence_layers) for n, c in cuts.items()}


def finder_config(dg, cuts, bars, prism_positions="weighted", slope_windows=(), parent=None, rect_finder="any",
                  slope_test="stock"):
    """veto.p_miss `finder` argument: the sector cuts' slope window, slope difference and minimum cluster PE, the
    rectangles' search (rect_finder, veto.RECT_FINDER) and the slope test (veto.SLOPE_TESTS).
    slope_windows: (stock sector, min, max) replacing the slope window of that sector and of every sector whose
    parent (placed fillers; parent: {sector: stock sector}, None = every sector its own) it is. rect_finder:
    veto.p_miss's rectangle search ("most_lit" or "any")."""
    names = dg.sector_names
    lo = np.array([cuts[n].min_slope for n in names], float)
    hi = np.array([cuts[n].max_slope for n in names], float)
    par = [n if parent is None else parent.get(n, n) for n in names]
    for sec, a, b in slope_windows:
        hit = [i for i, p in enumerate(par) if p == sec]
        if not hit:
            raise ValueError(f"finder_config: slope window for {sec!r}, which the layout does not have")
        lo[hit], hi[hit] = a, b
    if slope_test not in V.SLOPE_TESTS:
        raise ValueError(f"finder_config: slope_test must be one of {V.SLOPE_TESTS}")
    if rect_finder not in V.RECT_FINDER:
        raise ValueError(f"finder_config: rect_finder must be one of {V.RECT_FINDER}")
    return dict(dg=dg, bar=bars, prism_positions=prism_positions, rect_finder=rect_finder, slope_test=slope_test,
                min_slope=lo, max_slope=hi,
                max_slope_diff=np.array([cuts[n].max_slope_diff for n in names], float),
                min_pe=np.array([cuts[n].min_cluster_pes for n in names], float))


# FomConfig.finder_arms words (parse_finder_arm)
FINDER_ARMS = ("corrected", "off", "nospread", "line", "stock", "slope:")


def parse_finder_arm(spec):
    """One FomConfig.finder_arms entry: words joined by "+", checked without numpy. "corrected": the finder subtracts
    the design's layer shifts (finder_x_correction); "nospread": no max_slope_diff cut; "slope:SEC=MIN:MAX[,...]":
    those stock sectors' slope windows replaced on top of FomConfig.slope_windows (knobs.slope_windows syntax);
    "off": no slope or cluster-PE cuts at all (alone); "line" / "stock": that slope test (veto.finder_factor;
    without either the arm keeps FomConfig.finder_slope_test). corrected and nospread change the stock test only, so
    they do not combine with line. E.g. "corrected+slope:T3=-6:6", "slope:T3=-6:6+nospread", "line+slope:T3=-6:6".
    Returns dict(off, corrected, nospread, slope_test (None = the config's), slope_windows). Raises ValueError."""
    from .knobs import slope_windows as parse_windows
    words = [w for w in str(spec).split("+")]
    out = dict(off=False, corrected=False, nospread=False, slope_test=None, slope_windows=())
    for w in words:
        if w in ("off", "corrected", "nospread") and not out[w]:
            out[w] = True
        elif w in ("line", "stock") and out["slope_test"] is None:
            out["slope_test"] = w
        elif w.startswith("slope:") and not out["slope_windows"]:
            out["slope_windows"] = parse_windows(w[len("slope:"):])
            if not out["slope_windows"]:
                raise ValueError(f"finder_arms: {spec!r}: empty slope window list")
        else:
            raise ValueError(f"finder_arms: {spec!r}: {w!r} is not one of corrected, off, nospread, line, stock, "
                             "slope:SEC=MIN:MAX (each once, one of line and stock, joined by +)")
    if out["off"] and len(words) > 1:
        raise ValueError(f"finder_arms: {spec!r}: off drops every finder cut, it takes no other word")
    if out["slope_test"] == "line" and (out["corrected"] or out["nospread"]):
        raise ValueError(f"finder_arms: {spec!r}: corrected and nospread change the stock slope test, not line")
    return out


def finder_x_correction(dg, counters, parent=None):
    """[nbars] mm to subtract from each counter's finder x (veto.finder_factor x_corr): the design's departure of
    layer j from the stock uniform offset, (s_j - j x crs.layerOffset) along the sector's offsetDirection, projected
    on the finder's x axis; zero for the nominal design and for sectors without an offset direction. A diagnostic:
    it restores the stock slopes of muons that hit the same counter index in every layer (module ends, corners), but
    hit counters elsewhere already follow the track, so it biases their slopes by the same amount (for uniform offsets
    below 42 mm it scores worse than the stock finder). Not a model of a finder that reads the layer shifts.
    parent: {sector: stock sector} for the fillers of a placed layout."""
    from . import gaps as GP
    from . import layout as L
    corr = np.zeros(dg.nbars)
    if not M.has_offset(dg.design):
        return corr
    c = GP.stock_config(counters)
    sh = np.asarray(L.layer_shifts(c, dg.design), float)
    u = sh - np.arange(len(sh)) * float(c["crs.layerOffset"])
    ax, _ = V.finder_axes(dg, np.arange(dg.nbars))
    for s, name in enumerate(dg.sector_names):
        odir = np.asarray(c[f"crs.offsetDirection{(parent or {}).get(name, name)}"], float)
        b = np.flatnonzero(dg.sector == s)
        corr[b] = u[np.minimum(dg.layer[b], len(u) - 1)] * (ax[b] @ odir)
    return corr


def sector_pe(dg, ctx, idx, pos, p, cfg, dtype, times=None, n_samples=O.N_SAMPLES, backend="numpy"):
    """Expected PE [m, 2] for the crossing rows (idx [m, 2] track, bar; pos [m, 6] local in/out). times: None, or an
    optics.DELAY_STATS key: (pe, t [m, 2], var [m, 2]) with the photon arrival time per end from the muon's entry
    into the counter (optics.arrival_moments). n_samples: points per chord (optics.expected_pe). backend:
    optics.light_backend ("jax": every sector's rows in one device call, equal up to float rounding)."""
    batch = O.LightBatch() if O.light_backend(backend) == "jax" else None
    pe = np.zeros((len(idx), 2), dtype)
    tm, tv = np.zeros((len(idx), 2)), np.zeros((len(idx), 2))
    sec = dg.sector[idx[:, 1]]
    native = cfg.table_mode == "native"
    for s, name in enumerate(dg.sector_names):
        r = np.flatnonzero(sec == s)
        if not len(r):
            continue
        sc = ctx.sectors[name]
        tab = ctx.table_for(name, native)
        if native:
            orient = dg.orient[idx[r, 1]] if dg.orient is not None else np.zeros(len(r), np.int64)
            if batch is not None:
                batch.native(r, pos[r, :3], pos[r, 3:], dg.halflen[idx[r, 1]], p[idx[r, 0]], tab, sc.yield_per_mev,
                             dg.stock_fiber[s], M.readout_sides(sc.reflector), orient, cfg)
                continue
            o = O.expected_pe_native(pos[r, :3], pos[r, 3:], dg.halflen[idx[r, 1]], p[idx[r, 0]], tab,
                                     sc.yield_per_mev, dg.stock_fiber[s], M.readout_sides(sc.reflector), orient,
                                     cfg, dtype, times=times, n_samples=n_samples)
        elif batch is not None:
            batch.scaled(r, pos[r, :3], pos[r, 3:], dg.halflen[idx[r, 1]], p[idx[r, 0]], tab, sc.yield_per_mev,
                         dg.fiber_diameter[s], dg.stock_fiber[s], M.readout_sides(sc.reflector), cfg)
            continue
        else:
            o = O.expected_pe(pos[r, :3], pos[r, 3:], dg.halflen[idx[r, 1]], p[idx[r, 0]], tab, sc.yield_per_mev,
                              dg.fiber_diameter[s], dg.stock_fiber[s], M.readout_sides(sc.reflector), cfg, dtype,
                              times=times, n_samples=n_samples)
        if times is None:
            pe[r] = o
        else:
            pe[r], tm[r], tv[r] = o
    if batch is not None:
        return batch.run(len(idx), dtype, times, n_samples)
    return pe if times is None else (pe, tm, tv)


FIBER_SIGNAL_SPEED = 140.0   # mm/ns, CrvCoincidenceFinder fiberSignalSpeed (CRVReco prolog_v12)


def timing_config(dg, cuts, idx, pos, muons, tm, tv, groups, tw, prism_positions="weighted", key=None,
                  backend="numpy"):
    """veto.p_miss `timing` argument. Per crossing end: the muon's time at the counter entry (path / c from the
    line's origin) + the arrival time from the entry (sector_pe times), shifted as CrvCoincidenceFinder shifts every
    pulse to the outermost end of its sector type (the members of one coincidence group; side 0: (own side-0 end -
    the group's lowest) / fiberSignalSpeed, side 1 mirrored). Windows: each sector's max_dt, or tw.windows /
    tw.type_windows. FEB per crossing: Offline bar index x 4 channels // channels_per_feb. chain: the crossing is a
    prism whose layer hit is the chain's PE-weighted mean (prism_positions "weighted"); other counters give one hit per
    SiPM pulse. key [m]: each crossing's track key (below.sub_track_keys), so its time samples do not depend on the
    batch (veto.time_window_factor key_g). backend: veto.time_window_factor's."""
    from . import veto as V
    names = list(dg.sector_names)
    bar, trk = idx[:, 1], idx[:, 0]
    sec = dg.sector[bar]
    cw = dg.center[bar] + np.einsum("mi,mij->mj", np.asarray(pos[:, :3], np.float64), dg.axes[sec])
    o, d = np.asarray(muons["origin"], np.float64), np.asarray(muons["direction"], np.float64)
    t0 = np.einsum("mi,mi->m", cw - o[trk], d[trk]) / O.C_MM_NS
    nsec = len(names)
    lo, hi = np.full(nsec, np.inf), np.full(nsec, -np.inf)
    for s in range(nsec):
        b = np.flatnonzero(dg.sector == s)
        if len(b):
            zl = dg.center[b] @ dg.axes[s][2]
            lo[s], hi[s] = (zl - dg.halflen[b, 2]).min(), (zl + dg.halflen[b, 2]).max()
    grp = V.group_index(names, groups)
    rep = np.arange(nsec) if grp is None else grp
    glo, ghi = np.full(nsec, np.inf), np.full(nsec, -np.inf)
    np.minimum.at(glo, rep, lo)
    np.maximum.at(ghi, rep, hi)
    shift = np.stack([np.where(np.isfinite(lo), lo - glo[rep], 0.0), np.where(np.isfinite(hi), ghi[rep] - hi, 0.0)],
                     1) / FIBER_SIGNAL_SPEED                                         # [nsec, 2]
    over = dict(tw.windows)
    unknown = set(over) - set(names)
    if unknown:
        raise ValueError(f"time_window.windows names unknown sectors {sorted(unknown)}")
    from . import layout as L
    stock = [n for n in names if not (n.endswith(L.FILLER) and n[:-len(L.FILLER)] in names)]
    for pre, w in tw.type_windows:
        for n in names:
            if n not in dict(tw.windows) and L.parent_of(n, stock).startswith(pre):
                over[n] = w
    window = np.array([float(over.get(n, cuts[n].max_dt)) for n in names])
    return dict(t=t0[:, None] + np.asarray(tm, np.float64) + shift[sec], var=np.asarray(tv, np.float64),
                window=window, cfg=tw, feb=offline_bar_index(dg)[bar] * 4 // int(tw.channels_per_feb),
                chain=dg.triangle[bar] & (prism_positions == "weighted"), key=key, salt=V.name_salts(names),
                backend=backend)


def offline_bar_index(dg):
    """Offline's bar index of every design bar [nbars]: Offline numbers bars by sector, segment (its own sector),
    module, layer, counter; the design orders sector, module, segment, layer, counter."""
    order = np.lexsort((dg.counter, dg.layer, dg.module, dg.segment, dg.sector))
    out = np.empty(len(order), np.int64)
    out[order] = np.arange(len(order))
    return out


def light_yield(dg, ctx, cfg):
    """Per sector: (minimum better-end PE along the longest counter, PE per MeV at the counter centre)."""
    out_min, out_mev = [], []
    dedx = float(eloss.dedx_restricted(materials.POLYSTYRENE, np.array([1000.0]), np.inf)[0])
    for s, name in enumerate(dg.sector_names):
        b = np.flatnonzero(dg.sector == s)
        h = dg.halflen[b[np.argmax(dg.halflen[b, 2])]]
        sc = ctx.sectors[name]
        if cfg.table_mode == "native":
            prof = O.light_yield_profile_native(h, ctx.table_for(name, True), sc.yield_per_mev, dg.stock_fiber[s],
                                                M.readout_sides(sc.reflector), bool(dg.triangle[b[0]]), cfg)
        else:
            prof = O.light_yield_profile(h, ctx.table_for(name), sc.yield_per_mev, dg.fiber_diameter[s],
                                         dg.stock_fiber[s], M.readout_sides(sc.reflector), cfg)
        out_min.append(float(prof.min()))
        out_mev.append(float(prof[len(prof) // 2] / (dedx * 2 * h[0])))
    return np.array(out_min), np.array(out_mev)


def evaluate(design, muons, ctx=None, cfg=FomConfig(), calibration=None, dtype=np.float64, nominal=None):
    """Metrics of one design point (dict). muons: dict origin [n, 3], direction [n, 3], p [n] (muons_from_gen).
    With cfg.placement the design is placed first (evaluate_placed)."""
    t0 = time.perf_counter()
    ctx = ctx or Context()
    _check_optics(design, cfg)
    if cfg.placement is not None:
        return evaluate_placed(design, muons, ctx, cfg, calibration, dtype, nominal)
    yields = {n: s.yield_per_mev for n, s in ctx.sectors.items()}
    dg = M.build(design, ctx.counters, yields)
    dg0 = nominal or M.build(M.Design(), ctx.counters, yields)
    attach_below(muons, cfg, dg0)
    r = _score(design, dg, dg0, muons, ctx, cfg, calibration, dtype, t0)
    if M.has_offset(design):                   # on the stock positions: no re-tiling
        from . import gaps as GP
        ref = dg0 if GP.reference(design) == M.Design() else M.build(GP.reference(design), ctx.counters, yields)
        r["gap_census"] = gap_census(design, dg, ref, ctx.counters, [])
    return r


def gap_census(design, dg, ref, counters, plans, notch=None):
    """gaps.compare of a layer-offset design against its reference (the same design at the stock offset), with the
    per-layer shifts and their mean step (layer_offset_mm: the offset of a uniform pattern), the counters the
    re-tiling added and its clips (layout.offset_plan of each chain), and the shielding cut back for it (placement
    offset_ends notch: {piece: mm})."""
    from . import gaps as GP
    from . import layout as L
    c0 = GP.stock_config(counters)
    r = GP.compare(dg, ref, c0)
    notch = dict(notch or {})
    sh = L.layer_shifts(c0, design)
    return dict(r, layer_offset_mm=round(L.mean_step(sh), 4), layer_shifts_mm=[round(float(x), 4) for x in sh],
                extension_counters=int(sum(p["extra_counters"] for p in plans)), offset_retile=plans,
                clip_max_mm=float(max([p.get("clip_mm", 0.0) for p in plans] + [0.0])),
                notch_max_mm=float(max(list(notch.values()) + [0.0])), notch=notch)


def _check_optics(design, cfg):
    if design.profile == "triangle" and cfg.optics.table_mode != "native":
        raise ValueError("triangular counters need OpticsConfig(table_mode='native') and their own lookup tables")


def _merge_fillers(terms, parent):
    """Deadtime terms with each filler sector's counters added to its parent sector (same counters and cuts: a
    filler is one more module of its parent)."""
    out = {t["name"]: dict(t) for t in terms if parent[t["name"]] == t["name"]}
    for t in terms:
        p = parent[t["name"]]
        if p != t["name"]:
            out[p]["n_roads"] += t["n_roads"]
            out[p]["area"] += t["area"]
    return list(out.values())


def _with_fillers(ctx, cfg, names, parent):
    """ctx and coincidence groups extended to filler sectors (their parent's response, cuts and group)."""
    if all(parent[n] == n for n in names):
        return ctx, cfg.coincidence_groups
    sectors = {**ctx.sectors, **{n: ctx.sectors[parent[n]] for n in names if parent[n] != n}}
    cuts = {**ctx.cuts, **{n: ctx.cuts[parent[n]] for n in names if parent[n] != n}}
    grp = dict(cfg.coincidence_groups)
    groups = tuple(cfg.coincidence_groups) + tuple((n, grp[parent[n]]) for n in names
                                                   if parent[n] != n and parent[n] in grp)
    return dataclasses.replace(ctx, sectors=sectors, cuts=cuts), groups


def evaluate_placed(design, muons, ctx=None, cfg=FomConfig(), calibration=None, dtype=np.float64, nominal=None):
    """Metrics of a design placed in the detector envelope (placement.place with cfg.placement). Every feasible
    variant (the base placement, or each remedy with policy "each") is scored; the result is the variant with the
    lowest inefficiency, with all variants under ``placement_variants``. With no feasible variant the first one is
    scored and flagged (placement.feasible False). A variant that thins or trims a sheet has its deadtime flagged as
    uncalibrated: deadtime.py is calibrated on the stock shielding and has no shield term."""
    from . import layout as L
    from . import placement as P
    t0 = time.perf_counter()
    ctx = ctx or Context()
    _check_optics(design, cfg)
    variants = P.place(design, ctx.counters, cfg.placement)
    t_place = time.perf_counter() - t0
    yields = {n: s.yield_per_mev for n, s in ctx.sectors.items()}
    dg0 = nominal or M.build(M.Design(), ctx.counters, yields)
    attach_below(muons, cfg, dg0)
    stock = list(dg0.sector_names)
    scored = [v for v in variants if v.feasible] or variants[:1]
    results = []
    for v in scored:
        ts = time.perf_counter()
        dg = L.build(design, v.text, yields, v.layout)
        parent = {n: L.parent_of(n, stock) for n in dg.sector_names}
        ctx_v, groups = _with_fillers(ctx, cfg, dg.sector_names, parent)
        mu_v, cut_info = _cut_below(muons, cfg, dg0, v)
        r = _score(design, dg, dg0, mu_v, ctx_v, cfg, calibration, dtype, ts, groups=groups, parent=parent)
        if cut_info is not None:
            r["below_cuts"] = cut_info
        r["placement"] = dict(v.summary(), shield_overlay=v.shield_overlay())
        r["deadtime_shield_uncalibrated"] = bool(v.shield_modified)
        results.append((v, r))
    best_v, best = min(results, key=lambda vr: (not vr[0].feasible, vr[1]["inefficiency"]))
    best["table_substitutions"] = dict(ctx.substitutions)
    if cfg.optics.table_mode == "native":
        best["native_table_substitutions"] = dict(ctx.native_substitutions)
    keys = ("inefficiency", "inefficiency_err", "deadtime_rate_ratio", "ly_margin", "cost", "uncovered_fraction",
            "n_bars")
    scores = {id(v): r for v, r in results}
    best["placement_variants"] = [
        dict(variant=v.label, feasible=v.feasible, remedy=v.remedy, scored=id(v) in scores,
             n_violations=len(v.violations), shield_modified=v.shield_modified,
             deadtime_shield_uncalibrated=v.shield_modified, **{k: scores[id(v)][k] for k in keys if id(v) in scores})
        for v in variants]
    best["placement_wall_s"] = t_place
    if M.has_offset(design):
        best["gap_census"] = _placed_census(design, best_v, dg0, ctx, cfg)
    best["counters_text"] = best_v.text
    best["wall_s"] = time.perf_counter() - t0
    return best


def _placed_census(design, v, dg0, ctx, cfg):
    """gap_census of a placed variant against its reference: the stock layout when only the offset differs from the
    nominal design, else the same design at the stock offset placed with the same configuration."""
    from . import gaps as GP
    from . import layout as L
    from . import placement as P
    dg = L.build(design, v.text, None, v.layout)
    ref_design = GP.reference(design)
    if ref_design == M.Design():
        ref = dg0
    else:
        rv = P.place(ref_design, ctx.counters, dataclasses.replace(cfg.placement, remedies=()))
        rv = next((x for x in rv if x.feasible), rv[0])
        ref = L.build(ref_design, rv.text, None, rv.layout)
    plans = L.offset_plan(GP.stock_config(ctx.counters), design, v.layout)
    return gap_census(design, dg, ref, ctx.counters, plans, v.offset_ends.get("notch"))


def _block_scores(dg, muons, ctx, cfg, dtype, groups, thr, k, parent=None):
    """Per muon of one block (FomConfig.block_muons): P_miss, live weight, stopped, covered (crosses a bar), the sector
    of its highest crossed bar (-1: none); the crossing count, and whether every muon is one unweighted sub-track
    (below.Reach.identity). Every value depends on the muon alone, not on the rest of the block."""
    o1 = dataclasses.replace(cfg.optics, aging=cfg.optics.aging * cfg.aging_o1)
    from . import below as BL
    tv = BL.track_view(muons)                # straight lines, or the below-plane replicas of the affected muons
    idx, pos, rc = BL.crossings_reach(dg, tv, dtype, cfg.stack_model, cfg.stack_range,
                                      cfg.crossings_backend)   # the bar rows; the stack: rows reached, sub-tracks
    idx_u = idx[rc.uniq]
    lines = muons if tv.straight else dict(origin=tv.origin, direction=tv.direction)
    pe_idx = np.stack([np.arange(len(idx_u)), idx_u[:, 1]], 1)    # light per reached row at its own |p|
    tw = cfg.time_window
    if tw is None:
        pe = sector_pe(dg, ctx, pe_idx, rc.pos, rc.p, o1, dtype, backend=cfg.light_backend)[rc.rows]
    else:
        pe, tm, tvar = sector_pe(dg, ctx, pe_idx, rc.pos, rc.p, o1, dtype, times=tw.stat, backend=cfg.light_backend)
        pe, tm, tvar = pe[rc.rows], tm[rc.rows], tvar[rc.rows]
    idx, pos = idx_u[rc.rows], rc.pos[rc.rows]
    n, trow, stopped = rc.n_rep, rc.rep, rc.stopped
    names = dg.sector_names
    fcfg = _finder_cfg(dg, ctx, idx[:, 1], cfg, parent) if cfg.finder_cuts else None
    gidx = V.group_index(names, groups)
    tcfg = None if tw is None else timing_config(dg, ctx.cuts, idx, pos, lines, tm, tvar, groups, tw,
                                                 cfg.prism_finder_positions, BL.sub_track_keys(muons, rc)[trow],
                                                 cfg.time_window_backend)
    tw_cache, timing_s = {}, {}       # the time-window factor per threshold set, shared by the finder arms

    def p_miss_at(th, finder, label):
        t0_ = time.perf_counter()
        q = V.p_miss(n, trow, dg.sector[idx[:, 1]], dg.layer[idx[:, 1]], pe, dg.n_layers, th, k, finder, gidx, tcfg,
                     tw_cache, cfg.p_miss_backend)[0]
        timing_s[label] = time.perf_counter() - t0_
        return q

    raw = {"design": p_miss_at(thr, fcfg, "design")}
    for t in cfg.extra_pe_thresholds:
        raw[f"{float(t):g}"] = p_miss_at(np.full_like(thr, float(t)), fcfg, f"{float(t):g}")
    for arm, fa in _finder_arms(dg, ctx, idx[:, 1], cfg, parent).items():
        raw[f"design|{arm}"] = p_miss_at(thr, fa, f"design|{arm}")
        for t in cfg.extra_pe_thresholds:
            raw[f"{float(t):g}|{arm}"] = p_miss_at(np.full_like(thr, float(t)), fa, f"{float(t):g}|{arm}")
    pms = {}
    for lab, q in raw.items():                # sub-tracks -> muons: P_miss over the live ones, live weight
        pms[lab], lw = BL.per_muon(rc, q)
    pm = pms["design"]
    if not rc.identity:
        stopped = lw < 0.5
        idx = np.stack([rc.rep_muon[trow], idx[:, 1]], 1) if len(idx) else idx
        n = rc.n
    covered = np.zeros(n, bool)
    covered[idx[:, 0]] = True
    top = np.full(n, -1)
    if len(idx):
        cy = dg.center[idx[:, 1], 1]
        order = np.lexsort((cy, idx[:, 0]))
        last = np.r_[idx[order[1:], 0] != idx[order[:-1], 0], True]
        top[idx[order[last], 0]] = dg.sector[idx[order[last], 1]]
    return dict(pm=pm, lw=lw, stopped=stopped, covered=covered, top=top, n_crossings=len(idx),
                identity=rc.identity, pms=pms, timing_s=timing_s)


def _finder_cfg(dg, ctx, bars, cfg, parent, slope_windows=None, slope_test=None):
    """finder_config of the scored design with FomConfig's finder settings (finder_hit_frac included)."""
    fc = finder_config(dg, ctx.cuts, bars, cfg.prism_finder_positions,
                       cfg.slope_windows if slope_windows is None else slope_windows, parent, cfg.rect_finder,
                       slope_test=cfg.finder_slope_test if slope_test is None else slope_test)
    if cfg.finder_hit_frac is not None:
        if not 0.0 <= float(cfg.finder_hit_frac) <= 1.0:
            raise ValueError(f"finder_hit_frac must be in [0, 1], not {cfg.finder_hit_frac}")
        fc["candidate_min_frac"] = float(cfg.finder_hit_frac)
    return fc


def _finder_arms(dg, ctx, bars, cfg, parent):
    """{arm: veto.p_miss finder argument (None = no finder cuts)} of FomConfig.finder_arms (parse_finder_arm)."""
    arms = {}
    for arm in cfg.finder_arms:
        w = parse_finder_arm(arm)
        if w["off"]:
            arms[arm] = None
            continue
        sw = dict((sec, (a, b)) for sec, a, b in cfg.slope_windows)
        sw.update((sec, (a, b)) for sec, a, b in w["slope_windows"])
        test = w["slope_test"] or cfg.finder_slope_test
        if test == "line" and (w["corrected"] or w["nospread"]):
            raise ValueError(f"finder_arms: {arm!r}: corrected and nospread change the stock slope test, and "
                             "finder_slope_test is line")
        fa = _finder_cfg(dg, ctx, bars, cfg, parent, tuple((sec, a, b) for sec, (a, b) in sw.items()), test)
        if w["corrected"]:
            fa["x_corr"] = finder_x_correction(dg, ctx.counters, parent)
        if w["nospread"]:
            fa["max_slope_diff"] = np.full_like(fa["max_slope_diff"], np.inf)
        arms[arm] = fa
    return arms


def _score(design, dg, dg0, muons, ctx, cfg, calibration, dtype, t0, groups=None, parent=None):
    """The figures of merit of design geometry dg against the nominal dg0 (module docstring)."""
    groups = cfg.coincidence_groups if groups is None else groups
    names = dg.sector_names
    req = _stock_required(ctx.cuts)
    thr0 = np.array([ctx.cuts[nm].pe_threshold for nm in names], np.float64)
    thr = np.full_like(thr0, design.pe_threshold) if design.pe_threshold is not None else thr0
    k = np.array([V.required_layers(int(dg.n_layers[s]), req[nm], design.coincidence_layers, design.spare_layers)
                  for s, nm in enumerate(names)])
    parts = [_block_scores(dg, sub_muons(muons, b), ctx, cfg, dtype, groups, thr, k, parent)
             for b in muon_blocks(len(muons["p"]), cfg.block_muons)]
    identity = all(b["identity"] for b in parts)
    pm, lw, stopped, covered, top = (np.concatenate([b[x] for b in parts])
                                     for x in ("pm", "lw", "stopped", "covered", "top"))
    pms = {lab: np.concatenate([b["pms"][lab] for b in parts]) for lab in parts[0]["pms"]}
    timing_s = {lab: float(sum(b["timing_s"].get(lab, 0.0) for b in parts)) for lab in parts[0]["timing_s"]}
    n, n_cross = len(pm), sum(b["n_crossings"] for b in parts)
    live = ~stopped                                    # muons that reach the CE-like region

    def summary(q):
        """(inefficiency, its error, per sector) of per-muon P_miss q."""
        if identity:
            nl_ = max(int(live.sum()), 1)
            return (float(q[live].mean()) if live.any() else float("nan"),
                    float(q[live].std(ddof=1) / np.sqrt(nl_)) if nl_ > 1 else float("nan"),
                    {nm: float(q[(top == s) & live].sum() / nl_) for s, nm in enumerate(names)})
        nl_ = max(float(lw.sum()), 1e-300)             # replicas: live weights
        mean = float((lw * q).sum() / nl_) if lw.sum() > 0 else float("nan")
        return (mean, float(np.sqrt((lw * (q - mean) ** 2).sum()) / nl_),
                {nm: float((lw * q)[top == s].sum() / nl_) for s, nm in enumerate(names)})

    ineff, se, per = summary(pm)
    if identity:
        nl_ = max(int(live.sum()), 1)
        ineff_cov = float(pm[covered & live].sum() / nl_)
        unc = float((~covered[live]).mean())
        stop_frac = float(stopped.mean())
    else:
        nl_ = max(float(lw.sum()), 1e-300)
        ineff_cov = float((lw * pm)[covered].sum() / nl_)
        unc = float(lw[~covered].sum() / nl_)
        stop_frac = float(1.0 - lw.mean())
    extra = {}
    for lab, q in pms.items():
        if lab != "design":
            a_, e_, s_ = summary(q)
            extra[lab] = dict(inefficiency=a_, inefficiency_err=e_, inefficiency_sector=s_)
    # light yield (C1) and deadtime
    c1 = dataclasses.replace(cfg.optics, aging=cfg.optics.aging * cfg.aging_c1)
    c0 = dataclasses.replace(cfg.optics, aging=cfg.optics.aging * cfg.aging_ref)
    nom = cfg.optics if cfg.optics.table_mode == "scaled" else dataclasses.replace(cfg.optics, table_mode="scaled")
    c0 = c0 if nom is cfg.optics else dataclasses.replace(c0, table_mode="scaled")   # the nominal: stock tables
    ly, _ = light_yield(dg, ctx, c1)
    ly0, _ = light_yield(dg0, ctx, c0)
    _, ly_mev = light_yield(dg, ctx, cfg.optics)      # deadtime: both designs at the same aging
    _, ly0_mev = light_yield(dg0, ctx, nom)
    terms = DT.sector_terms(dg, ctx.cuts, ly_mev, req, thr / thr0)
    terms0 = DT.sector_terms(dg0, ctx.cuts, ly0_mev, req)
    if parent is not None:                             # placed layouts: fillers belong to their parent sector
        ly0 = ly0[[list(dg0.sector_names).index(parent[n]) for n in names]]
        terms = _merge_fillers(terms, parent)
    try:                                               # deadtime groups by crs.sectorType of the stock counters
        tgroups = DT.type_groups(ctx.counters) if calibration is not None and ctx.counters else None
    except (KeyError, OSError, FileNotFoundError):
        tgroups = None
    dt = DT.evaluate(terms, terms0, cfg.deadtime, calibration, groups=tgroups)
    # cost
    refl = {nm: ctx.sectors[nm].reflector for nm in names}
    dens = materials.get(dg.absorber_material).rho
    ct, ct0 = M.cost_terms(dg, refl, dens), M.cost_terms(dg0, refl, materials.get(dg0.absorber_material).rho)
    rel = {k_: (ct[k_] / ct0[k_] if ct0[k_] else 1.0) for k_ in ct}
    out = dict(
        inefficiency=ineff, inefficiency_err=se, inefficiency_covered=ineff_cov, uncovered_fraction=unc,
        inefficiency_sector=per, n_muons=n, n_crossings=int(n_cross), stopped_fraction=stop_frac,
        deadtime_rate_ratio=dt["rate_ratio"], ly_min=dict(zip(names, ly.tolist())),
        ly_margin=float(np.min(ly / ly0)), cost=cost_of(rel, cfg.cost_weights), cost_terms=ct, cost_rel=rel,
        n_bars=int(dg.nbars), module_pitch=dict(zip(names, dg.module_pitch.tolist())),
        coincidence=dict(zip(names, [f"{int(kk)} of {int(nn)}, {tt:g} PE" for kk, nn, tt in zip(k, dg.n_layers, thr)])),
        table_substitutions=dict(ctx.substitutions), dtype=np.dtype(dtype).name, wall_s=time.perf_counter() - t0)
    if cfg.optics.table_mode == "native":
        out["native_table_substitutions"] = dict(ctx.native_substitutions)
        out["profile"] = design.profile
    for k_ in ("deadtime", "deadtime_sector", "deadtime_group", "k_source", "calibration_source"):
        if k_ in dt:
            out[k_] = dt[k_]
    if extra:
        out["inefficiency_pe"] = extra
        out["p_miss_timing_s"] = timing_s         # seconds per P_miss pass (the first pass of a threshold set pays
                                                  # the time-window factor, the arms after it reuse it)
    if cfg.keep_p_miss:
        if identity:
            out["p_miss"] = {lab: np.where(live, q, np.nan).astype(np.float32) for lab, q in pms.items()}
        else:                        # replicas: each muon counts with its live weight (summary), NaN where none lives
            out["p_miss"] = {lab: np.where(lw > 0, q, np.nan).astype(np.float32) for lab, q in pms.items()}
            out["p_miss_weight"] = lw.astype(np.float32)
    return out
