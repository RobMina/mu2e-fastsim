"""JAX twin of reco/coinc.py (the port of Offline CrvCoincidenceFinder), jitted with fixed shapes.

Layout: one row per (event, sector type) group, hits padded to H per group in collection order; one jitted call per
sector type (cuts are static per type). Equivalences used to get fixed shapes:
  - stock findClusters joins until no hit is added and its link test is symmetric, so a cluster is the connected
    component of its seed; components come from the boolean transitive closure (log2 H squarings)
  - checkCoincidence combinations are a dense tensor over K filtered hits per (side, layer) slot; the maxDistance
    widening is a max over passing combinations (order-independent); the stable x-sort is reproduced with ranks.
    Large tiers (CLUSTER_TIERS) slot the hits per first-stage cluster instead, as stock checks the combinations inside
    each first-stage cluster (CrvCoincidenceFinder, #1772): the same combinations, so the same clusters
  - only n == coincidenceLayers combinations are checked (cuts are uniform within a sector type: asserted)
Groups with more than H hits, or a slot unit ((side, layer), or (first-stage cluster, layer) in the cluster tiers) with
more than K filtered hits, are promoted to the next tier and, beyond the last, redone by coinc.py.
"""
import functools
from functools import partial
from itertools import combinations

import numpy as np

import jax
import jax.numpy as jnp

from . import coinc as C
from hepsimkernels.device import graph
from hepsimkernels.device.shapes import bucket
from mu2efastsim import precision as dprec

dprec.register(__name__)   # JAX creators/samplers here follow MU2EFS_DEVICE_FLOAT

jax.config.update("jax_enable_x64", True)

H_DEFAULT = 32
K_DEFAULT = 8
# (H, K, groups per call); (512, 12), (1024, 16) and (2048, 16) slot per first-stage cluster (CLUSTER_TIERS)
TIERS = ((16, 6, 16384), (32, 8, 8192), (64, 12, 2048), (128, 16, 256), (256, 24, 32), (512, 12, 4), (512, 48, 4),
         (1024, 16, 1), (1024, 96, 1), (2048, 16, 1))
# oneAPI (Intel PVC): the H=32 kernel aborts the SPIR-V compiler (32-component vector needs SPV_EXT_long_vector)
ONEAPI_SKIP_H = (32,)


# Groups per kernel call on a CPU backend. TIERS' groups per call are sized for a GPU; every call is padded to them, so
# on a CPU a tier with fewer groups computes the padding (16,384 groups at H=16 for a few thousand). Capping the calls
# keeps one fixed shape per tier. Cluster sums may round with the batch shape (_dispatch_tier; crv/docs/limitations.md);
# measured on jax 0.11.2 CPU, the outputs were identical with and without the cap (a one-core W5 run, 3,000 events,
# every output array, both dtypes; the cap test). The cap keys on jax.default_backend(). Capacity files: coinc_hits is
# per call, so record it on the backend that uses it. None keeps TIERS' batches.
CPU_GROUPS_PER_CALL = 1024


def backend_tiers(tiers):
    """Tiers usable on the current backend: on oneAPI those with H in ONEAPI_SKIP_H are dropped (rows go one tier up);
    on a CPU each tier's groups per call are capped at CPU_GROUPS_PER_CALL."""
    tiers = tuple(t for t in tiers if t[0] not in ONEAPI_SKIP_H) if is_oneapi() else tuple(tiers)
    if CPU_GROUPS_PER_CALL and jax.default_backend() == "cpu":
        tiers = tuple((h, k, min(int(b), int(CPU_GROUPS_PER_CALL))) for h, k, b in tiers)
    return tiers


def is_oneapi():
    """True on the JAX oneAPI plugin (Intel GPUs), which reports its platform as 'gpu'."""
    try:
        d = jax.devices()[0]
    except Exception:
        return False
    tags = (getattr(d, "platform", ""), type(d).__name__, getattr(d, "device_kind", ""), getattr(d.client, "platform_version", ""))
    return any(k in str(t).lower() for t in tags for k in ("oneapi", "sycl", "level_zero", "intel"))


# Slot counts the combination check may run at instead of K (find_dense k_tiers): the dense [G, 2, K, K, K(, K)]
# combination tensors cost K^3-K^4 per group whatever the occupancy, and a call's busiest (side, layer) rarely needs
# K. The widths are the same at any slot count that holds every filtered hit. Used where the tensors run one element
# after another (CPU) by the device mixing backend; a GPU keeps the single K.
K_TIERS = (4, 8, 16, 32)
K_MAX_4LAYER = 32   # the 4-layer combination tensor is [2, K, K, K, K]: cap K there (overflow -> next tier/numpy)   # (H, K, groups per call)

# Tiers whose combinations are slotted per first-stage cluster (find_dense cluster_slots): (H, K) -> C, at most C
# first-stage clusters with hits in two or more layers per row, at most K filtered hits per (cluster, layer). The
# tensors are [G, C, K^n] instead of [G, 2, K^n] with K bounded by the busiest (side, layer) of the whole row, so a
# busy row (Mix2BB pileup: hundreds of filtered hits per side and layer) stays on the device. Each cluster tier comes
# before the per-(side, layer) tier of the same H and batch, so a row that overflows it (one first-stage cluster with
# more than K hits in a layer) runs where it ran before; every row the side tiers hold stays on the device. Tiers not
# listed keep the per-(side, layer) slots.
CLUSTER_TIERS = {(512, 12): 64, (1024, 16): 128, (2048, 16): 256}


CUT_COLS = ("pe_threshold", "max_dt_adjacent", "max_dt", "min_slope", "max_slope", "max_slope_diff",
            "coincidence_layers", "min_cluster_pes", "initial_max_distance", "final_max_distance")
TP_COLS = ("max_dt", "p0", "p1", "both", "fiber_signal_speed", "max_time_interval", "time_offset",
           "add_opposite_side_pulses")


class TypeParams:
    """One sector type: compile-time structure (length axis `ld`, combination sizes `ns`) and the type-level settings
    as data (`tp`, TP_COLS). Per-sector cuts travel with each hit (hit_tables()['cuts'], CUT_COLS)."""
    def __init__(self, ld, ns, tp, cuts):
        self.ld, self.ns, self.tp, self.cuts = ld, ns, tp, cuts
        self.uniform = len(set(cuts)) == 1      # all sectors of the type share their cuts: scalar fast path
        self.cu = np.array([float(getattr(cuts[0], c)) for c in CUT_COLS], np.float64)

    @property
    def max_layers(self):
        return max(self.ns)


def type_params(G, cfg=C.FinderConfig()):
    """TypeParams per sector type. The cuts may differ between the sectors of a type (as Run 2 per-sector thresholds):
    the kernel applies them per hit as the stock finder does."""
    lim = C._type_limits(G, cfg)
    out = {}
    for t, L in lim.items():
        secs = [s for s in np.flatnonzero(G.sector_type == t) if G.sector_names[s] in cfg.cuts]
        cuts = [cfg.cuts[G.sector_names[s]] for s in secs]
        lds = {int(G.length_dir[s]) for s in secs}
        assert len(lds) == 1
        nl = [c.coincidence_layers for c in cuts]
        assert set(nl) <= {2, 3, 4}
        ns = tuple(n for n, need in ((2, min(nl) == 2), (3, min(nl) <= 3 <= max(nl)), (4, max(nl) == 4)) if need)
        tp = np.array([L["max_dt"], L["p0"], L["p1"], float(L["side0"] and L["side1"]), cfg.fiber_signal_speed,
                       cfg.max_time_interval, cfg.time_offset, float(cfg.add_opposite_side_pulses)], np.float64)
        out[t] = TypeParams(lds.pop(), ns, tp, cuts)
    return out


def hit_tables(G, status, cfg=C.FinderConfig()):
    """Per-channel (bar*4+sipm) lookups: sector type (-1 = no cuts), time correction, PE factor."""
    lim = C._type_limits(G, cfg)
    nch = 4 * len(G.sector)
    ch = np.arange(nch)
    bar, sipm = ch // 4, ch % 4
    s = G.sector[bar]
    st = G.sector_type[s]
    ok = np.array([G.sector_names[k] in cfg.cuts for k in s])
    p0 = np.array([lim[int(t)]["p0"] if o else 0.0 for t, o in zip(st, ok)])
    p1 = np.array([lim[int(t)]["p1"] if o else 0.0 for t, o in zip(st, ok)])
    tc = np.where(sipm % 2 == 0, (G.pos_side0[s] - p0), (p1 - G.pos_side1[s])) / cfg.fiber_signal_speed
    other = bar * 4 + np.where(sipm < 2, sipm + 2, sipm - 2)
    st_o = np.asarray(status)[other].astype(np.int64)
    comp = np.zeros(nch, bool)
    for b in cfg.compensate_status_bits:
        comp |= ((st_o >> b) & 1).astype(bool)
    cut_tab = np.zeros((len(G.sector_names), len(CUT_COLS)))
    for k, name in enumerate(G.sector_names):
        if name in cfg.cuts:
            cut_tab[k] = [float(getattr(cfg.cuts[name], c)) for c in CUT_COLS]
    return dict(stype=np.where(ok, st, -1), tcorr=tc, pefac=np.where(comp, 2.0, 1.0), cuts=cut_tab[s])


def pack(ev, idx, bar, sipm, time, pe, seq, G, tables, t_type, H=H_DEFAULT, cfg=C.FinderConfig(), events=None):
    """Flat pulses (sorted by event, collection order within) -> padded [Ng, H] hit arrays of one sector type
    (optionally only the given sorted events). Returns arrays, the event of each group row, and the overflow events."""
    ch = bar * 4 + sipm
    m = tables["stype"][ch] == t_type
    if cfg.ignore_secondary_pulses:
        m &= seq == 0
    if events is not None:
        m &= np.isin(ev, events)
    e = ev[m]
    gev, first, cnt = np.unique(e, return_index=True, return_counts=True)
    g = np.repeat(np.arange(len(gev)), cnt)
    r = np.arange(len(e)) - first[g]
    keep = r < H
    g, r = g[keep], r[keep]
    sel = np.flatnonzero(m)[keep]
    b = bar[sel]
    Ng = len(gev)

    def dense(v, fill=0.0, dt=np.float64):
        a = np.full((Ng, H) + v.shape[1:], fill, dt)
        a[g, r] = v
        return a
    out = dict(valid=dense(np.ones(len(sel), bool), False, bool),
               idx=dense(idx[sel], -1, np.int64),
               side=dense(sipm[sel] % 2, 0, np.int64),
               bar=dense(b, -1, np.int64), sipm=dense(sipm[sel], -1, np.int64),
               first=dense(seq[sel] == 0, False, bool),
               layer=dense(G.layer[b], 0, np.int64),
               counter=dense(G.counter_in_type[b], 0, np.int64),
               x=dense(G.x[b]), y=dense(G.y[b]),
               t=dense(time[sel] + tables["tcorr"][ch[sel]]),
               pe=dense(pe[sel] * tables["pefac"][ch[sel]]),
               pos=dense(G.pos[b]),
               cut=dense(tables["cuts"][ch[sel]]))
    if dprec.SINGLE and Ng:   # reduced device precision: hit times and x/y relative to the group's first hit
        _centre(out)
    return out, gev, gev[cnt > H]


def _centre(out):
    """Subtract each group's first-hit t, x, y from its hits (host, float64) and keep them as tref/xref/yref: the
    kernel's differences, moments and slopes then work on small numbers. Cluster times get tref back in finish();
    positions and slopes are translation invariant."""
    v = out["valid"]
    for k in ("t", "x", "y"):
        ref = out[k][:, 0].copy()
        out[k] = np.where(v, out[k] - ref[:, None], out[k])
        out[k + "ref"] = ref


def link_scales(G, P):
    """Largest time and x separation over which any finder step can link two hits of one sector type: filterHits
    (maxTimeDifferenceAdjacentPulses), clustering (maxTimeDifference + opposite-side fibre delay; initialMaxDistance,
    finalMaxDistance, and maxDistance widened at most to |slope| x layer-stack thickness)."""
    max_dt, p0, p1, both, v = P.tp[:5]
    dt_adj = max(c.max_dt_adjacent for c in P.cuts)
    maxd0 = max(c.initial_max_distance for c in P.cuts)
    maxd_f = max(c.final_max_distance for c in P.cuts)
    smax = max(max(abs(c.min_slope), abs(c.max_slope)) for c in P.cuts)
    t_link = max(dt_adj, max_dt + (2.0 * (p1 - p0) / 2.0 / v if both else 0.0))
    return t_link, maxd0, maxd_f, smax


def split_scales(G, P, tables, tt):
    """(t_link, x_link) of sector type tt for split_blocks: the time scale of link_scales, and in x the largest of the
    clustering distances and the widened maxDistance (|slope| x the type's layer-stack thickness)."""
    t_link, maxd0, maxd_f, smax = link_scales(G, P)
    bars = np.flatnonzero(tables["stype"][np.arange(0, 4 * len(G.sector), 4)] == tt)
    ys = G.y[bars]
    return t_link, max(maxd0, maxd_f, smax * (ys.max() - ys.min()))


def split_blocks(key, t, x, t_link, x_link, max_iter=16):
    """Refine group ids so that hits are only in one block if they are chained by gaps <= the link scales, alternately
    in time and in x, until stable. Hits in different blocks can never be linked by the finder (exact split)."""
    key = np.unique(key, return_inverse=True)[1].ravel()
    nb = key.max() + 1 if len(key) else 0
    for _ in range(max_iter):
        before = nb
        for v, lim in ((t, t_link), (x, x_link)):
            o = np.lexsort((v, key))
            ko, vo = key[o], v[o]
            new = np.r_[True, (ko[1:] != ko[:-1]) | (np.diff(vo) > lim)]
            key = np.empty_like(key)
            key[o] = np.cumsum(new) - 1
            nb = int(key.max()) + 1 if len(key) else 0
        if nb == before:
            break
    return key


# Device split (block_rows): the link scales are widened by this relative margin, so a gap the device float rounds
# below a scale is never cut (a coarser split is still exact: blocks are only ever merged, never cut)
SPLIT_SLACK = 1e-4


def split_blocks_device(key, t, x, t_link, x_link, max_iter=16):
    """split_blocks on the device (jittable; fixed shapes): the same alternating time and x passes until the number of
    blocks is stable, at most max_iter rounds. key [N] int (group of each hit), t, x [N]. Returns each hit's block id,
    0 .. blocks - 1, numbered in (key, last-pass order): the blocks of a key are contiguous ids, keys ascending."""
    n = key.shape[0]

    def one(k, v, lim):
        o = jnp.lexsort((v, k))
        ko, vo = k[o], v[o]
        new = jnp.concatenate([jnp.ones(1, bool), (ko[1:] != ko[:-1]) | (jnp.diff(vo) > lim)])
        return jnp.zeros(n, jnp.int64).at[o].set(jnp.cumsum(new) - 1)

    def blocks(k):
        return jnp.max(k) + 1

    def body(state):
        k, before, _, i = state
        k = one(one(k, t, t_link), x, x_link)
        return k, blocks(k), before, i + 1

    k0 = one(key.astype(jnp.int64), jnp.zeros(n, t.dtype), jnp.inf)          # dense ids, as np.unique
    nb = blocks(k0)
    k, _, _, _ = jax.lax.while_loop(lambda s: (s[3] < max_iter) & ((s[3] == 0) | (s[1] != s[2])), body,
                                    (k0, nb, nb, jnp.int64(0)))
    return k


def next_fit(size, cap, rows):
    """Next-fit packing of units, in order, into rows of cap slots (jittable; static cap and rows): a row takes the
    following units while their slots fit, a unit is never cut across rows, and a unit larger than cap takes a row of
    its own (the caller's overflow). size [n] (0: no unit). Built with fixed shapes by binary lifting on the next-row
    map (no sequential loop over units). Returns each unit's row (rows: beyond the rows; -1: a zero unit
    before the first unit), its first slot in the row, and the rows the units need (exact, also above rows)."""
    n = size.shape[0]
    size = size.astype(jnp.int64)
    end = jnp.cumsum(size)
    start = end - size
    i = jnp.arange(n)
    # the first unit of the row after one that starts at unit b: the first unit whose end does not fit (after a unit
    # wider than cap, the next non-empty one: a row never starts on an empty unit)
    live = jnp.concatenate([jax.lax.cummin(jnp.where(size > 0, i, n), reverse=True), jnp.array([n])])
    nxt = live[jnp.minimum(jnp.maximum(jnp.searchsorted(end, start + cap, side="right"), i + 1), n)]
    jumps = [jnp.concatenate([nxt, jnp.array([n])])]                       # n: past the last unit
    levels = max(int(n).bit_length(), int(rows).bit_length(), 1)
    for _ in range(levels - 1):
        jumps.append(jumps[-1][jumps[-1]])
    any_unit = end[-1] > 0
    b0 = jnp.argmax(size > 0)                    # the first row starts at the first unit (the next rows at units too)
    cur, count = b0, jnp.int64(0)
    for k in reversed(range(levels)):            # the row starts below n: the orbit of b0
        step = jumps[k][cur]
        ok = step < n
        cur, count = jnp.where(ok, step, cur), count + jnp.where(ok, 1 << k, 0)
    need = jnp.where(any_unit, count + 1, 0)
    r = jnp.arange(rows + 1)
    first = jnp.full(rows + 1, b0, jnp.int64)
    for k in range(levels):                      # the first unit of rows 0 .. rows (rows: the first one beyond)
        first = jnp.where(((r >> k) & 1) == 1, jumps[k][first], first)
    first = jnp.where(any_unit, first, n)
    row = jnp.searchsorted(first, i, side="right") - 1
    slot = start - start[jnp.minimum(first[jnp.clip(row, 0, rows)], n - 1)]
    return row, slot, need


def block_rows(ev, live, t, x, n_events, t_link, x_link, widths, rows, max_iter=16):
    """The live hits of events as exact link-blocks (split_blocks_device per event; the host finder's split) packed
    into hit-capped rows (jittable). widths, rows (static, widths ascending): the tiers' row widths and row counts.
    Each block goes to the smallest tier whose width holds it (the widest when none does), and each tier's blocks are
    packed next_fit, in block order, so several blocks (of one event or of several) share a row and a block is never
    cut across rows. ev [N] (event, 0 .. n_events - 1), live [N], t [N] (hit time with its correction), x [N] (bar x);
    the hits of a block keep their input order (collection order within the event). Returns per hit: tier (index
    into widths, -1 not live), row, col (held where row < rows[tier] and col < widths[tier]: a block wider than the
    widest tier is not held past it), block (the find_dense segment), first (index of the block's first hit), size
    (the block's hits); and need [tiers] (the rows each tier's blocks need, exact), largest (the largest block)."""
    N = ev.shape[0]
    key = jnp.where(live, ev, n_events)
    # dead hits (other sectors, padding) share one group at zero time and x, so they need no split rounds
    t, x = jnp.where(live, t, 0), jnp.where(live, x, 0)
    block = jnp.where(live, split_blocks_device(key, t, x, t_link, x_link, max_iter), N)
    size = jnp.zeros(N + 1, jnp.int64).at[block].add(1)[:N]               # per block id
    order = jnp.argsort(block, stable=True)
    sb = block[order]
    lead = jnp.searchsorted(sb, sb, side="left")                            # sorted position of each block's first hit
    off = jnp.zeros(N, jnp.int64).at[order].set(jnp.arange(N) - lead)
    first = jnp.zeros(N, jnp.int64).at[order].set(order[lead])
    btier = jnp.minimum(jnp.searchsorted(jnp.asarray(widths, jnp.int64), size, side="left"), len(widths) - 1)
    b = jnp.minimum(block, N - 1)
    tier = jnp.where(live, btier[b], -1)
    row, col, need = jnp.full(N, -1, jnp.int64), jnp.zeros(N, jnp.int64), []
    for k, (H, G) in enumerate(zip(widths, rows)):
        r, s, nk = next_fit(jnp.where(btier == k, size, 0), int(H), int(G))
        here = tier == k
        row = jnp.where(here, r[b], row)
        col = jnp.where(here, s[b] + off, col)
        need.append(nk)
    return dict(tier=tier, row=row, col=col, block=jnp.where(live, block, -1), first=first,
                size=jnp.where(live, size[b], 0), need=jnp.stack(need), largest=jnp.max(size))


# Connected-component label per hit (smallest hit index of its component, -1 where not valid) of a symmetric boolean
# adjacency [..., H, H] with the valid diagonal set: reachability by boolean matrix squaring.
_labels = graph.components


def _attach_opposite(lab, kept, filt, comp, idx, bar, sipm, first, t, enabled, window, sep=None):
    """Snapshot attachment; O(G H²) storage, with stock seed-order and candidate-order ties. sep [G, H, H] (optional):
    the hit pairs of one segment (find_dense seg); a hit attaches only within its segment."""
    H = lab.shape[1]
    ordinal = jnp.arange(H)
    side = sipm % 2
    members = kept[:, None, :] & (lab[:, None, :] == ordinal[None, :, None])
    same_bar = bar[:, :, None] == bar[:, None, :]
    if sep is not None:
        same_bar = same_bar & sep
    same_side = side[:, :, None] == side[:, None, :]
    occupied = jnp.matmul((same_bar & same_side).astype(jnp.float32),
                          jnp.swapaxes(members.astype(jnp.float32), 1, 2), precision=dprec.TF32_EXACT) > 0
    anchor_occupied = jnp.take_along_axis(occupied, jnp.maximum(lab, 0)[:, None, :], axis=2)
    eligible = (enabled & filt & ~kept & first)[:, :, None] & (kept & first)[:, None, :]
    eligible &= same_bar & ~same_side & ~anchor_occupied
    dt = jnp.abs(t[:, :, None] - t[:, None, :])
    eligible &= dt < window
    distance = jnp.where(eligible, dt, jnp.inf)
    best_dt = jnp.min(distance, -1)
    # Stock seeds follow side, initial component seed, then pulse Ptr order.
    order = jnp.lexsort((idx, comp, side), axis=-1)
    rank = jnp.argsort(order, axis=-1)
    root_rank = jnp.min(jnp.where(members, rank[:, None, :], H), -1)
    anchor_rank = jnp.take_along_axis(root_rank, jnp.maximum(lab, 0), axis=1)
    tied = eligible & (distance == best_dt[:, :, None])
    choice = jnp.argmin(jnp.where(tied, anchor_rank[:, None, :], H), -1)
    chosen_lab = jnp.take_along_axis(lab, choice, axis=1)
    candidate = jnp.isfinite(best_dt)
    same_slot = (same_bar & (sipm[:, :, None] == sipm[:, None, :]) &
                 (chosen_lab[:, :, None] == chosen_lab[:, None, :]))
    better = (best_dt[:, None, :] < best_dt[:, :, None]) | (
        (best_dt[:, None, :] == best_dt[:, :, None]) & (ordinal[None, None, :] < ordinal[None, :, None]))
    selected = candidate & ~jnp.any(same_slot & candidate[:, None, :] & better, -1)
    return jnp.where(selected, chosen_lab, lab), kept | selected


@partial(dprec.jit, static_argnames=("ld", "ns", "uniform", "K", "k_tiers", "cluster_slots", "demand",
                                                 "windows"))
def find_dense(valid, idx, side, bar, sipm, first, layer, counter, x, y, t, pe, pos, cut, tp, cu, ld, ns, uniform, K=K_DEFAULT,
               k_tiers=None, cluster_slots=0, demand=False, windows=0, seg=None):
    """One sector type, [G, H] hits -> per-hit cluster label (root hit, -1 = no cluster) and per-root properties.
    cut [G, H, len(CUT_COLS)]: each hit's sector cuts; cu [len(CUT_COLS)]: the shared cuts when `uniform`;
    tp [len(TP_COLS)]: type-level settings. Static: ld (length axis), ns (combination sizes that can be needed),
    uniform (one set of cuts for the whole type: scalar path, same result), K (slots per side and layer), k_tiers
    (smaller slot counts, ascending: the combinations run at the smallest that holds this call's busiest (side, layer),
    with the same results; None: always K). cluster_slots C > 0: the slots are per first-stage cluster instead (K
    filtered hits per (cluster, layer), at most C clusters with hits in two or more layers per row; clusters in one
    layer pass no combination): the same combinations as the per-(side, layer) slots, so the same outputs; a row beyond
    either bound sets overflow. demand (static; off by default, which keeps the outputs and the program without it)
    adds, per row, slot_demand: the slots the row needs (the largest slot count of a filtered hit's (side, layer), or
    of a clustered hit's (cluster, layer) with cluster_slots), and cluster_demand: the first-stage clusters with hits
    in two or more layers (cluster_slots only; else 0). overflow is slot_demand > K, or cluster_demand >
    cluster_slots.
    windows W > 0 (exclusive with cluster_slots; K is then unused): the combinations are enumerated from each filtered
    hit as their earliest member (by time, then index), over the hits of its first-stage cluster in the other layers
    that are at most the coincidence time window later (W per layer). A passing combination spans at most that window,
    so it is enumerated once, with the same members, slopes and widths: the same outputs as the slot modes, with no
    bound on the hits per (side or cluster, layer) or on the clusters per row; the cost is n x H x W^(n-1) per
    combination of n layers (each position takes the anchors of its layer). slot_demand is then the largest window
    a hit needs; overflow is slot_demand > W. k_tiers then gives the smaller window counts.
    seg [G, H] (optional, int; None leaves the program as it was): the segment of each hit. Hits of different segments
    are never linked (filterHits, both clusterings, the opposite-side attachment; the combinations stay inside a
    first-stage cluster), so a row holding several exact link-blocks (block_rows), of one event or of several, gives
    each block the clusters of a row of its own. The slot and window demands are the row's (the largest)."""
    max_dt, p0, p1, both, v, mti, toff, attach = (tp[i] for i in range(len(TP_COLS)))
    both = both > 0.5
    src = cu if uniform else cut
    (thr, dt_adj, cmax_dt, lo_h, hi_h, msd_h, ncl_h, minpe_h, maxd0_h, maxdf_h) = (src[..., i] for i in range(len(CUT_COLS)))
    pair = (lambda a: a) if uniform else (lambda a: jnp.maximum(a[:, :, None], a[:, None, :]))
    row = (lambda a: a) if uniform else (lambda a: a[:, :, None])
    Gn, H = valid.shape
    I = jnp.eye(H, dtype=bool)
    vv = valid[:, :, None] & valid[:, None, :]
    sep = None if seg is None else seg[:, :, None] == seg[:, None, :]
    if sep is not None:
        vv = vv & sep
    dx = jnp.abs(x[:, :, None] - x[:, None, :])
    dtt = jnp.abs(t[:, :, None] - t[:, None, :])
    same_side = side[:, :, None] == side[:, None, :]
    # filterHits (per side, same layer, |dt| <= maxTimeDifferenceAdjacentPulses)
    near = vv & same_side & (layer[:, :, None] == layer[:, None, :]) & (dtt <= row(dt_adj))
    dc = counter[:, None, :] - counter[:, :, None]
    pej = jnp.broadcast_to(pe[:, None, :], near.shape)
    s0 = jnp.sum(jnp.where(near & (dc == 0), pej, 0.0), -1)
    s1 = jnp.sum(jnp.where(near & (dc == -1), pej, 0.0), -1)
    s2 = jnp.sum(jnp.where(near & (dc == 1), pej, 0.0), -1)
    filt = valid & ((s0 + s1 >= thr) | (s0 + s2 >= thr))
    # first clustering per side: |dx| <= initialMaxDistance, |dt| < maxTimeDifference
    ff = filt[:, :, None] & filt[:, None, :]
    A1 = ff & same_side & (((dx <= pair(maxd0_h)) & (dtt < max_dt)) | I)
    if sep is not None:
        A1 = A1 & sep
    comp = _labels(A1, filt)
    if not uniform:   # coincidence layers required in each first-stage cluster: min and max over its hits
        same_c = filt[:, :, None] & filt[:, None, :] & (comp[:, :, None] == comp[:, None, :])
        nmin = jnp.min(jnp.where(same_c, ncl_h[:, None, :], 99.0), -1)
        nmax = jnp.max(jnp.where(same_c, ncl_h[:, None, :], -1.0), -1)
    before = jnp.arange(H)[None, None, :] < jnp.arange(H)[None, :, None]
    same_layer = layer[:, :, None] == layer[:, None, :]
    if windows:
        if cluster_slots:
            raise ValueError("find_dense windows and cluster_slots are exclusive")
        # window of each anchor a: the filtered hits h of its first-stage cluster in another layer, later than a (time,
        # then index) by at most the coincidence window (per-hit cuts: the row's largest); slot = rank in (a, layer)
        hidx = jnp.arange(H)
        dt_ah = t[:, None, :] - t[:, :, None]
        later = (dt_ah > 0) | ((dt_ah == 0) & (hidx[None, None, :] > hidx[None, :, None]))
        tw = cmax_dt if uniform else jnp.max(jnp.where(filt, cmax_dt, -jnp.inf), -1)[:, None, None]
        same_c = filt[:, :, None] & filt[:, None, :] & (comp[:, :, None] == comp[:, None, :])
        cand = same_c & ~same_layer & later & ~(dt_ah > tw)
        slot = sum(jnp.where(layer[:, None, :] == l, jnp.cumsum(cand & (layer == l)[:, None, :], -1) - 1, 0)
                   for l in range(C.N_LAYERS))
        overflow = jnp.any(cand & (slot >= windows), (1, 2))
        put = filt
        slot_demand = jnp.max(jnp.where(cand, slot + 1, 0), (1, 2))
        cluster_demand = jnp.zeros_like(slot_demand)
    elif cluster_slots:
        # slot of each filtered hit within its (first-stage cluster, layer); the clusters with hits in two or more
        # layers are numbered by root hit (comp is the smallest member index, so each cluster has one root)
        if min(ns) < 2:
            raise ValueError(f"cluster_slots needs combinations of two or more layers (ns {ns})")
        same_c = filt[:, :, None] & filt[:, None, :] & (comp[:, :, None] == comp[:, None, :])
        slot = jnp.sum(same_c & same_layer & before, -1)
        nlay = sum(jnp.any(same_c & (layer == l)[:, None, :], -1).astype(jnp.int64) for l in range(C.N_LAYERS))
        root = filt & (comp == jnp.arange(H)[None, :]) & (nlay >= 2)
        number = jnp.cumsum(root, -1) - 1
        cl = jnp.take_along_axis(jnp.where(root, number, -1), jnp.maximum(comp, 0), axis=1)
        live = filt & (cl >= 0)
        overflow = jnp.any(live & ((slot >= K) | (cl >= cluster_slots)), -1)
        put = live & (slot < K) & (cl < cluster_slots)
        U, unit = cluster_slots, cl
        slot_demand = jnp.max(jnp.where(live, slot + 1, 0), -1)
        cluster_demand = jnp.sum(root, -1)
    else:
        # slot of each filtered hit within its (side, layer)
        slot = jnp.sum(filt[:, None, :] & same_side & same_layer & before, -1)
        overflow = jnp.any(filt & (slot >= K), -1)
        put = filt & (slot < K)
        U, unit = 2, side
        slot_demand = jnp.max(jnp.where(filt, slot + 1, 0), -1)
        cluster_demand = jnp.zeros_like(slot_demand)

    def check(n, X, Y, T, ok, A_, first, g):
        """The coincidence test of combinations of n layers, positions in layer order (X, Y, T, ok broadcast to the
        combination shape): each position's widened distance, -inf where the combination fails. A_(a): the slot
        attribute a at each position; first(a): a at any position (nmin/nmax: constant in a first-stage cluster);
        g: the per-hit cut attributes of the slots (sdt, slo, shi, smsd, sncl, snmin, snmax; None with uniform
        cuts)."""
        tmax, tmin = T[0], T[0]
        for p in range(1, n):
            tmax, tmin = jnp.maximum(tmax, T[p]), jnp.minimum(tmin, T[p])
        if uniform:
            c_dt, c_lo, c_hi, msd = cmax_dt, lo_h, hi_h, msd_h
        else:
            red = lambda f, xs: functools.reduce(f, xs)
            c_dt, c_lo, c_hi, msd = (red(f, A_(g[a])) for f, a in ((jnp.maximum, "sdt"), (jnp.minimum, "slo"),
                                                                   (jnp.maximum, "shi"), (jnp.maximum, "smsd")))
            # this combination size is checked for the cluster (nmin/nmax) and not every hit asks for more layers
            nmn, nmx = first(g["snmin"]), first(g["snmax"])
            need = (nmn == 2) if n == 2 else ((nmn <= 3) & (nmx >= 3)) if n == 3 else (nmx == 4)
            ok = ok & need & ~red(jnp.logical_and, [c > n for c in A_(g["sncl"])])
        ok = ok & ~(tmax - tmin > c_dt)
        S = []
        for p in range(n - 1):
            s = (X[p + 1] - X[p]) / jnp.where(Y[p + 1] == Y[p], 1.0, Y[p + 1] - Y[p])
            ok = ok & ~((s < c_lo) | (s > c_hi))
            S.append(s)
        if n > 2:
            ok = ok & ~(jnp.abs(S[0] - S[1]) > msd)
        if n > 3:
            ok = ok & ~((jnp.abs(S[0] - S[2]) > msd) | (jnp.abs(S[1] - S[2]) > msd))
        rank = [sum(((X[q] < X[p]) | ((X[q] == X[p]) & (q < p))).astype(jnp.int64) for q in range(n) if q != p)
                for p in range(n)]
        ws = []
        for p in range(n):
            w = jnp.zeros_like(ok, dtype=dprec.FLOAT)
            for q in range(n):
                if q == p:
                    continue
                w = jnp.maximum(w, jnp.where(rank[q] == rank[p] + 1, X[q] - X[p], 0.0))
                w = jnp.maximum(w, jnp.where(rank[q] == rank[p] - 1, X[p] - X[q], 0.0))
            ws.append(jnp.where(ok, jnp.broadcast_to(w, ok.shape), -jnp.inf))
        return ws

    def widths(Kc):
        """Each filtered hit's widened distance from the coincidence combinations (-inf: in none passing), with the
        slot table [G, U, 4, Kc] -> hit index (H = empty), U the sides or the first-stage clusters. Any Kc at least the
        largest slot count gives the same widths: the further slots are empty, so their combinations fail and add -inf
        to each max."""
        flat = jnp.where(put, (unit * C.N_LAYERS + layer) * Kc + slot, U * C.N_LAYERS * Kc)
        tab = jnp.full((Gn, U * C.N_LAYERS * Kc + 1), H, jnp.int64)
        tab = tab.at[jnp.arange(Gn)[:, None], flat].set(jnp.arange(H)[None, :])[:, :-1].reshape(Gn, U, C.N_LAYERS, Kc)
        pad = lambda a, f: jnp.concatenate([a, jnp.full((Gn, 1), f, a.dtype)], 1)
        gi = jnp.arange(Gn)[:, None, None, None]
        sx, sy, st_ = pad(x, 0.0)[gi, tab], pad(y, 0.0)[gi, tab], pad(t, 0.0)[gi, tab]
        sc, sv = pad(comp, -2)[gi, tab], tab < H
        if not uniform:
            g = dict(zip(("sdt", "slo", "shi", "smsd", "sncl"),
                         (pad(a, 0.0)[gi, tab] for a in (cmax_dt, lo_h, hi_h, msd_h, ncl_h))))
            g.update(snmin=pad(nmin, 99.0)[gi, tab], snmax=pad(nmax, -1.0)[gi, tab])
        else:
            g = None
        wid = jnp.full((Gn, U, C.N_LAYERS, Kc), -jnp.inf)
        for layers in (c for n_ in ns for c in combinations(range(C.N_LAYERS), n_)):
            n = len(layers)

            def at(a, p, l):   # slot attribute of layer l on combo axis p: [G, U, 1.., Kc, ..1]
                shp = [Gn, U] + [1] * n
                shp[2 + p] = Kc
                return a[:, :, l, :].reshape(shp)
            X = [at(sx, p, l) for p, l in enumerate(layers)]
            Y = [at(sy, p, l) for p, l in enumerate(layers)]
            T = [at(st_, p, l) for p, l in enumerate(layers)]
            ok = at(sv, 0, layers[0])
            for p in range(1, n):
                ok = ok & at(sv, p, layers[p]) & (at(sc, p, layers[p]) == at(sc, 0, layers[0]))
            ws = check(n, X, Y, T, ok, lambda a: [at(a, p, l) for p, l in enumerate(layers)],
                       lambda a: at(a, 0, layers[0]), g)
            for p, l in enumerate(layers):
                axes = tuple(2 + q for q in range(n) if q != p)
                red = jnp.max(ws[p], axis=axes).reshape(Gn, U, Kc)
                wid = wid.at[:, :, l, :].max(red)
        return jnp.where(put, wid.reshape(Gn, -1)[jnp.arange(Gn)[:, None], jnp.minimum(flat, U * C.N_LAYERS * Kc - 1)],
                       -jnp.inf)

    def window_widths(Wc):
        """widths() of the windows mode: the window table [G, H anchors, 4, Wc] -> hit index (H = empty); each
        combination of n layers holds its anchor on one position and window slots on the others. Any Wc at least the
        largest window gives the same widths."""
        use = cand & (slot < Wc)
        flat = jnp.where(use, (hidx[None, :, None] * C.N_LAYERS + layer[:, None, :]) * Wc + slot, H * C.N_LAYERS * Wc)
        tab = jnp.full((Gn, H * C.N_LAYERS * Wc + 1), H, jnp.int64)
        tab = tab.at[jnp.arange(Gn)[:, None, None], flat].set(jnp.broadcast_to(hidx[None, None, :], flat.shape))
        tab = tab[:, :-1].reshape(Gn, H, C.N_LAYERS, Wc)
        pad = lambda a, f: jnp.concatenate([a, jnp.full((Gn, 1), f, a.dtype)], 1)
        gi = jnp.arange(Gn)[:, None, None, None]
        wx, wy, wt, wv = pad(x, 0.0)[gi, tab], pad(y, 0.0)[gi, tab], pad(t, 0.0)[gi, tab], tab < H
        hit = dict(x=x, y=y, t=t)
        if not uniform:
            hit.update(sdt=cmax_dt, slo=lo_h, shi=hi_h, smsd=msd_h, sncl=ncl_h, snmin=nmin, snmax=nmax)
            win = dict(zip(("sdt", "slo", "shi", "smsd", "sncl"),
                           (pad(a, 0.0)[gi, tab] for a in (cmax_dt, lo_h, hi_h, msd_h, ncl_h))))
            win.update(snmin=pad(nmin, 99.0)[gi, tab], snmax=pad(nmax, -1.0)[gi, tab])
        wid = jnp.full((Gn, H + 1), -jnp.inf)
        g3 = jnp.arange(Gn)[:, None, None]
        for layers in (c for n_ in ns for c in combinations(range(C.N_LAYERS), n_)):
            n = len(layers)
            for pa, la in enumerate(layers):   # the anchor's position

                def at(name, p, l, pa=pa, n=n):   # [G, H, 1.., Wc, ..1] (window) or [G, H, 1..] (anchor)
                    if p == pa:
                        return hit[name].reshape([Gn, H] + [1] * n)
                    shp = [Gn, H] + [1] * n
                    shp[2 + p] = Wc
                    return (wv if name == "v" else win[name] if name in win_names else
                            dict(x=wx, y=wy, t=wt)[name])[:, :, l, :].reshape(shp)
                X = [at("x", p, l) for p, l in enumerate(layers)]
                Y = [at("y", p, l) for p, l in enumerate(layers)]
                T = [at("t", p, l) for p, l in enumerate(layers)]
                ok = (filt & (layer == la)).reshape([Gn, H] + [1] * n)
                for p, l in enumerate(layers):
                    if p != pa:
                        ok = ok & at("v", p, l)
                ws = check(n, X, Y, T, ok, lambda a: [at(a, p, l) for p, l in enumerate(layers)],
                           lambda a: at(a, pa, la), None if uniform else {k: k for k in win_names})
                for p, l in enumerate(layers):
                    if p == pa:
                        wid = wid.at[:, :H].max(jnp.max(ws[p], axis=tuple(range(2, 2 + n))))
                    else:
                        axes = tuple(2 + q for q in range(n) if q != p)
                        red = jnp.max(ws[p], axis=axes).reshape(Gn, H, Wc)
                        wid = wid.at[g3, tab[:, :, l, :]].max(red)
        return jnp.where(filt, wid[:, :H], -jnp.inf)

    win_names = () if uniform else ("sdt", "slo", "shi", "smsd", "sncl", "snmin", "snmax")
    fill, cap = (window_widths, windows) if windows else (widths, K)
    if k_tiers:   # the smallest slot (window) count holding every filtered hit of this call (see K_TIERS)
        tiers = tuple(sorted({min(int(k), cap) for k in k_tiers} | {cap}))
        need = (jnp.max(jnp.where(cand & (slot < cap), slot + 1, 0)) if windows else
                jnp.max(jnp.where(put, slot + 1, 0)))
        hw = jax.lax.switch(jnp.searchsorted(jnp.asarray(tiers), need), [partial(fill, k) for k in tiers])
    else:
        hw = fill(cap)
    kept = put & (hw > -jnp.inf)
    maxd = jnp.maximum(maxdf_h, hw)
    # final clustering across both readout sides
    kk = kept[:, :, None] & kept[:, None, :]
    mt = max_dt + jnp.where(both & ~same_side, 2.0 * (p1 - p0) / 2.0 / v, 0.0)
    md = jnp.maximum(maxd[:, :, None], maxd[:, None, :])
    A2 = kk & (((dx <= md) & (dtt < mt)) | I)
    if sep is not None:
        A2 = A2 & sep
    lab = _labels(A2, kept)
    lab, kept = _attach_opposite(lab, kept, filt, comp, idx, bar, sipm, first, t,
                                 both & (attach > 0.5), max_dt + 2.0 * (p1 - p0) / 2.0 / v, sep)
    # clusterProperties per root
    M = (lab[:, None, :] == jnp.arange(H)[None, :, None]) & kept[:, None, :]
    Mf = M.astype(dprec.FLOAT)
    sm = lambda a: jnp.einsum("grh,gh->gr", Mf, a)
    tot = sm(pe)
    is_root = jnp.any(M, -1)
    min_pe = minpe_h if uniform else jnp.min(jnp.where(M, minpe_h[:, None, :], jnp.inf), -1)
    ok_r = is_root & ~(tot < min_pe)
    safe = jnp.where(tot != 0, tot, 1.0)
    posw = jnp.einsum("grh,ghk->grk", Mf, pos * pe[..., None]) / safe[..., None]
    spx, spy = sm(pe * x), sm(pe * y)
    slope = (tot * sm(pe * x * y) - spx * spy) / (tot * sm(pe * y * y) - spy ** 2)
    big = jnp.inf
    start = jnp.min(jnp.where(M, t[:, None, :], big), -1)
    end = jnp.max(jnp.where(M, t[:, None, :], -big), -1)
    nh, spe, stt, tmn, tmx = [], [], [], [], []
    for s in (0, 1):
        Ms = M & ((side == s) & (pe > 0))[:, None, :]
        nh.append(jnp.sum(Ms, -1))
        e_ = jnp.einsum("grh,gh->gr", Ms.astype(dprec.FLOAT), pe)
        spe.append(e_)
        stt.append(jnp.where(e_ > 0, jnp.einsum("grh,gh->gr", Ms.astype(dprec.FLOAT), t * pe) /
                             jnp.where(e_ > 0, e_, 1.0), 0.0))
        tmn.append(jnp.min(jnp.where(Ms, t[:, None, :], big), -1))
        tmx.append(jnp.max(jnp.where(Ms, t[:, None, :], -big), -1))
    has0, has1 = nh[0] > 0, nh[1] > 0
    org_c = 0.5 * (v * (stt[0] - stt[1]) + (p0 + p1))
    calc = has0 & has1 & (p0 < org_c) & (org_c < p1) & (tmx[0] - tmn[0] < mti) & (tmx[1] - tmn[1] < mti)
    org_p = posw[..., ld]
    org = jnp.where(calc, org_c, org_p)
    t0 = stt[0] - (org - p0) / v
    t1 = stt[1] - (p1 - org) / v
    avg = jnp.where(calc, t0, jnp.where(has0 & has1, 0.5 * (t0 + t1), jnp.where(has0, t0, t1)))
    posw = posw.at[..., ld].set(org)
    lay = jnp.stack([jnp.any(M & (layer == l)[:, None, :], -1) for l in range(C.N_LAYERS)], -1)
    return dict(label=jnp.where(kept, lab, -1), root=ok_r, pe=tot, start=start, end=end, slope=slope,
                avgtime=avg - toff, poscalc=calc, pos=posw, sidepe=jnp.stack(spe, -1), sidetime=jnp.stack(stt, -1),
                sidehits=jnp.stack(nh, -1), layers=lay, overflow=overflow,
                **(dict(slot_demand=slot_demand, cluster_demand=cluster_demand) if demand else {}))


SPLIT_MIN = 64   # only (event, sector type) groups larger than this are split into blocks
OUT_KEYS = ("label", "root", "pe", "start", "end", "slope", "avgtime", "poscalc", "overflow")
POS_KEYS = OUT_KEYS + ("pos",)   # with_pos: cluster positions too (transferred only when asked for)


def _dispatch_tier(arr, P, K, batch):
    """Launch the jitted kernel on fixed-shape batches without waiting (JAX async dispatch)."""
    Ng = len(arr["valid"])
    outs = []
    for a in range(0, Ng, batch):
        sl = {k: v[a:a + batch] for k, v in arr.items()}
        n = len(sl["valid"])
        if n < batch:   # fixed shapes: the batch shape changes the rounding of the cluster sums
            sl = {k: np.concatenate([v, np.zeros((batch - n,) + v.shape[1:], v.dtype)]) for k, v in sl.items()}
        d = find_dense(*[jnp.asarray(sl[k]) for k in ("valid", "idx", "side", "bar", "sipm", "first", "layer", "counter", "x", "y", "t",
                                                      "pe", "pos", "cut")], jnp.asarray(P.tp), jnp.asarray(P.cu), ld=P.ld, ns=P.ns,
                       uniform=P.uniform, **_slots(sl["valid"].shape[1], K))
        outs.append(({k: d[k] for k in POS_KEYS}, n))
    return outs


def _collect_tier(outs, keys=OUT_KEYS):
    host = [({k: dprec.host(d[k]) for k in keys}, n) for d, n in outs]
    return {k: np.concatenate([d[k][:n] for d, n in host]) for k in keys}


def _run_tier(arr, P, K, batch, keys=OUT_KEYS):
    return _collect_tier(_dispatch_tier(arr, P, K, batch), keys)


def _kfor(P, K):
    return min(K, K_MAX_4LAYER) if P.max_layers == 4 else K


def _slots(H, K):
    """find_dense slot settings of tier (H, K): per first-stage cluster where CLUSTER_TIERS lists it, else K per
    (side, layer)."""
    c = CLUSTER_TIERS.get((int(H), int(K)))
    return dict(K=K, cluster_slots=c) if c else dict(K=K)


DEVICE_PACK = True   # kernel inputs built on the device from the hits (_pack_device): the same arrays as pack()
HIT_LO = 1024        # smallest hit buffer of a device-packed batch (power-of-two buckets above, or a capacity)
DENSE_KEYS = ("valid", "idx", "side", "bar", "sipm", "first", "layer", "counter", "x", "y", "t", "pe", "pos", "cut")


def _device_tables(G, tables):
    """Per-bar and per-channel lookups of pack() on the device (float64; uploaded once per tables dict)."""
    d = tables.get("_device")
    if d is None:
        f64 = lambda a: jnp.asarray(np.asarray(a, np.float64), dtype=jnp.float64)
        i64 = lambda a: jnp.asarray(np.asarray(a, np.int64), dtype=jnp.int64)
        d = dict(layer=i64(G.layer), counter=i64(G.counter_in_type), x=f64(G.x), y=f64(G.y), pos=f64(G.pos),
                 tcorr=f64(tables["tcorr"]), pefac=f64(tables["pefac"]), cuts=f64(tables["cuts"]))
        tables["_device"] = d
    return d


@partial(jax.jit, static_argnames=("B", "H", "single"))
def _pack_device(slot, idx, bar, sipm, first, time, pe, nrows, D, B, H, single):
    """pack() on the device for one kernel batch: hits scattered to [B, H] at slot = row * H + column (slots >= B * H
    are padding and dropped). Rows below nrows get pack()'s fill values, rows from nrows on are zero as the host's batch
    padding. Floating columns are computed in float64 as on the host (same operations, so the same values), centred
    in reduced precision as _centre does; find_dense casts them to the device float as it does the host arrays."""
    real = jnp.arange(B) < nrows

    def dense(v, fill, dt):
        tail = v.shape[1:]
        base = jnp.where(real.reshape((B,) + (1,) * (1 + len(tail))), jnp.asarray(fill, dt), jnp.zeros((), dt))
        base = jnp.broadcast_to(base, (B, H) + tail).reshape((B * H,) + tail)
        return base.at[slot].set(v.astype(dt), mode="drop").reshape((B, H) + tail)
    ch = bar * 4 + sipm
    f8, i8 = jnp.float64, jnp.int64
    out = dict(valid=dense(jnp.ones(slot.shape, bool), False, bool), idx=dense(idx, -1, i8),
               side=dense(sipm % 2, 0, i8), bar=dense(bar, -1, i8), sipm=dense(sipm, -1, i8),
               first=dense(first, False, bool), layer=dense(D["layer"][bar], 0, i8),
               counter=dense(D["counter"][bar], 0, i8), x=dense(D["x"][bar], 0.0, f8), y=dense(D["y"][bar], 0.0, f8),
               t=dense(time + D["tcorr"][ch], 0.0, f8), pe=dense(pe * D["pefac"][ch], 0.0, f8),
               pos=dense(D["pos"][bar], 0.0, f8), cut=dense(D["cuts"][ch], 0.0, f8))
    if single:
        for k in ("t", "x", "y"):
            out[k] = jnp.where(out["valid"], out[k] - out[k][:, :1], out[k])
    return out


def _launch(hit, rows, col, n, H, K, batch, P, D, tables, caps=None):
    """Device-packed kernel batches of one tier: hits (columns idx, bar, sipm, first, time, pe; ordered by row) at
    (row, col) of n kernel rows. Returns the kernel outputs as _dispatch_tier, and the host part of pack()'s arrays
    that finish() reads (idx [n, H]; tref in reduced precision)."""
    outs = []
    starts = np.arange(0, n, batch)
    bounds = np.searchsorted(rows, np.r_[starts, n])
    for b, a in enumerate(starts):
        lo, hi = bounds[b], bounds[b + 1]
        m = int(hi - lo)
        M = bucket(m, HIT_LO)
        if caps is not None:
            M = caps.size("coinc_hits", m, M, q=H)
        slot = np.full(M, batch * H, np.int64)
        slot[:m] = (rows[lo:hi] - a) * H + col[lo:hi]
        pad = lambda v: np.concatenate([v[lo:hi], np.zeros(M - m, v.dtype)])
        arr = _pack_device(slot, *(pad(hit[k]) for k in ("idx", "bar", "sipm", "first", "time", "pe")),
                           np.int64(min(batch, n - a)), D, B=batch, H=H, single=bool(dprec.SINGLE))
        d = find_dense(*[arr[k] for k in DENSE_KEYS], jnp.asarray(P.tp), jnp.asarray(P.cu), ld=P.ld, ns=P.ns,
                       uniform=P.uniform, **_slots(H, K))
        outs.append(({k: d[k] for k in POS_KEYS}, int(min(batch, n - a))))
    host = dict(idx=np.full((n, H), -1, np.int64))
    host["idx"][rows, col] = hit["idx"]
    if dprec.SINGLE and n:
        f = col == 0
        ch = hit["bar"][f] * 4 + hit["sipm"][f]
        host["tref"] = np.zeros(n)
        host["tref"][rows[f]] = hit["time"][f] + tables["tcorr"][ch]
    return outs, host


def _tier_hits(gcols, inv, pick):
    """Hits of the groups `pick` (sorted positions into the unique groups; inv: group position of each hit) as
    _launch columns, with each hit's kernel row (rank of its group in pick)."""
    mark = np.zeros(int(inv.max()) + 1 if len(inv) else 0, bool)
    mark[pick] = True
    hidx = np.flatnonzero(mark[inv])
    rows = np.searchsorted(pick, inv[hidx])
    _, idx, bar, sipm, time, pe, seq = gcols
    hit = dict(idx=idx[hidx], bar=bar[hidx], sipm=sipm[hidx], first=seq[hidx] == 0, time=time[hidx], pe=pe[hidx])
    return hit, rows, hidx


def _groups(tt, P, ev, idx, bar, sipm, time, pe, seq, G, tables, cfg, split, split_min, timers, reflected=None):
    """Hits of one sector type as kernel groups: (event) or, for groups above split_min hits, exact blocks.
    reflected: per-pulse reflected-pulse flags, dropped with ignore_reflected_pulses (coinc.py's rule)."""
    import time as _time
    ch = bar * 4 + sipm
    m = tables["stype"][ch] == tt
    if cfg.ignore_secondary_pulses:
        m &= seq == 0
    if reflected is not None and getattr(cfg, "ignore_reflected_pulses", False):
        m &= ~np.asarray(reflected, bool)
    sel = np.flatnonzero(m)
    e = ev[sel]
    if not split or not len(sel):
        return dict(g=e, sel=sel, gev_of=None)
    t0 = _time.perf_counter()
    ue, inv, cnt = np.unique(e, return_inverse=True, return_counts=True)
    big = cnt[inv] > split_min
    gid = inv.astype(np.int64)
    if big.any():
        t_link, x_link = split_scales(G, P, tables, tt)
        bs = sel[big]
        blk = split_blocks(e[big], time[bs] + tables["tcorr"][ch[bs]], G.x[bar[bs]], t_link, x_link)
        gid[big] = len(ue) + blk
    o = np.lexsort((sel, gid))
    sel, gid = sel[o], gid[o]
    g, gid = np.unique(gid, return_inverse=True)
    gev_of = np.zeros(len(g), ev.dtype)
    gev_of[gid] = ev[sel]
    timers["split_s"] = timers.get("split_s", 0.0) + _time.perf_counter() - t0
    timers[f"groups_t{tt}"] = int(len(g))
    return dict(g=gid, sel=sel, gev_of=gev_of)


def find_async(ev, idx, bar, sipm, time, pe, seq, G, status, cfg=C.FinderConfig(), tiers=TIERS, split=True,
               split_min=SPLIT_MIN, timers=None, params=None, tables=None, with_pos=False, device_pack=None, caps=None,
               reflected=None):
    """Host preparation and kernel launch for all sector types and first-choice tiers; returns a handle for finish().
    reflected (optional, per pulse): CrvRecoPulse reflected-pulse flags; with cfg.ignore_reflected_pulses those pulses
    are not hits (as stock CrvCoincidenceFinder; None = no pulse flagged).
    The GPU starts on the first type while the host prepares the next. with_pos: finish() also returns cl_pos [n, 3]
    (Mu2e frame, length axis from the timing when cl_poscalc). device_pack (default DEVICE_PACK): the kernel inputs are
    built on the device from the hits (_pack_device) instead of packed and padded on the host (pack); the kernels get
    the same arrays. caps (crvfastsim.capacity): fixed hit-buffer sizes of the device pack (coinc_hits per H)."""
    import time as _time
    tiers = backend_tiers(tiers)
    timers = timers if timers is not None else {}
    params = params or type_params(G, cfg)
    tables = tables or hit_tables(G, status, cfg)
    device_pack = DEVICE_PACK if device_pack is None else bool(device_pack)
    D = _device_tables(G, tables) if device_pack else None
    jobs = []
    for tt, P in sorted(params.items()):
        gr = _groups(tt, P, ev, idx, bar, sipm, time, pe, seq, G, tables, cfg, split, split_min, timers, reflected)
        sel = gr["sel"]
        gcols = (gr["g"], idx[sel], bar[sel], sipm[sel], time[sel], pe[sel], seq[sel])
        gev, first, cnt = np.unique(gr["g"], return_index=True, return_counts=True)   # g is sorted (contiguous groups)
        inv = np.repeat(np.arange(len(gev)), cnt)
        col = np.arange(len(inv)) - first[inv]
        tier = np.searchsorted([h for h, _, _ in tiers], cnt)       # smallest tier with H >= count
        for ti, (H, K, batch) in enumerate(tiers):
            todo = tier == ti
            if not todo.any():
                continue
            t0 = _time.perf_counter()
            if device_pack:
                pick = np.flatnonzero(todo)
                hit, rows, hidx = _tier_hits(gcols, inv, pick)
                tg = gev[pick]
            else:
                arr, tg, _ = pack(*gcols, G, tables, tt, H, cfg, events=gev[todo])
            timers["pack_s"] = timers.get("pack_s", 0.0) + _time.perf_counter() - t0
            t0 = _time.perf_counter()
            if device_pack:
                outs, arr = _launch(hit, rows, col[hidx], len(pick), H, _kfor(P, K), batch, P, D, tables, caps)
            else:
                outs = _dispatch_tier(arr, P, _kfor(P, K), batch)
            jobs.append(dict(tt=tt, P=P, ti=ti, arr=arr, tg=tg, outs=outs))
            timers["dispatch_s"] = timers.get("dispatch_s", 0.0) + _time.perf_counter() - t0
            timers[f"groups_H{H}"] = timers.get(f"groups_H{H}", 0) + len(tg)
        jobs.append(dict(tt=tt, meta=True, gcols=gcols, gev_of=gr["gev_of"], gev=gev, tier=tier, inv=inv, col=col))
    return dict(jobs=jobs, cols=(ev, idx, bar, sipm, time, pe, seq), G=G, status=status, cfg=cfg, tiers=tiers,
                tables=tables, timers=timers, with_pos=with_pos, device=D, caps=caps, reflected=reflected)


def _to_ev(meta):
    return (lambda b, m=meta: m["gev_of"][b]) if meta["gev_of"] is not None else (lambda b: b)


class _Finish:
    """finish() of one find_async handle in steps: collect (first-choice tiers), promotions (_promote, possibly batched
    with other handles), complete (concatenation and numpy fallback). Clusters are numbered in take order."""

    def __init__(self, h):
        self.h = h
        self.keys = POS_KEYS if h.get("with_pos") else OUT_KEYS
        self.rows, self.mems, self.redo, self.ncl = [], [], set(), 0
        self.meta = {}
        for m in h["jobs"]:
            if m.get("meta"):
                self.meta.setdefault(m["tt"], m)
        self.pend = {}

    def take(self, d, arr, tg, tt):
        to_ev = _to_ev(self.meta[tt])
        good = ~d["overflow"]
        g, r = np.nonzero(d["root"] & good[:, None])
        row = dict(cl_event=to_ev(tg[g]), cl_type=np.full(len(g), tt), **{f"cl_{k}": d[k][g, r] for k in
                   ("pe", "start", "end", "slope", "avgtime", "poscalc") + (("pos",) if "pos" in d else ())})
        if "tref" in arr:   # centred hit times (reduced precision): back to absolute cluster times
            for k in ("cl_start", "cl_end", "cl_avgtime"):
                row[k] = row[k] + arr["tref"][g]
        self.rows.append(row)
        cmap = np.full(d["root"].shape, -1, np.int64)
        cmap[g, r] = self.ncl + np.arange(len(g))
        self.ncl += len(g)
        hg, hh = np.nonzero((d["label"] >= 0) & good[:, None])
        cl = cmap[hg, d["label"][hg, hh]]
        self.mems.append(dict(mem_cl=cl[cl >= 0], mem_idx=arr["idx"][hg, hh][cl >= 0],
                              mem_event=to_ev(tg[hg][cl >= 0])))
        return tg[d["overflow"]]

    def collect(self):
        import time as _time
        t0 = _time.perf_counter()
        for j in self.h["jobs"]:
            if j.get("meta"):
                continue
            ov = self.take(_collect_tier(j["outs"], self.keys), j["arr"], j["tg"], j["tt"])
            if len(ov):
                self.pend.setdefault(j["tt"], []).append((j["ti"], ov))
        timers = self.h["timers"]
        timers["kernel_s"] = timers.get("kernel_s", 0.0) + _time.perf_counter() - t0
        return self

    def promote_one(self):
        """The promotions of this handle alone (host pack, or a handle that cannot be batched)."""
        h = self.h
        G, cfg, tiers, tables, timers = h["G"], h["cfg"], h["tiers"], h["tables"], h["timers"]
        for tt, lst in self.pend.items():
            meta = self.meta[tt]
            P = type_params(G, cfg)[tt]
            for ti0, ov in lst:
                ti = ti0 + 1
                while len(ov) and ti < len(tiers):
                    H, K, batch = tiers[ti]
                    if h.get("device") is not None:
                        pick = np.searchsorted(meta["gev"], ov)
                        hit, hrow, hidx = _tier_hits(meta["gcols"], meta["inv"], pick)
                        outs, arr = _launch(hit, hrow, meta["col"][hidx], len(pick), H, _kfor(P, K), batch, P,
                                            h["device"], tables, h.get("caps"))
                        tg, d = ov, _collect_tier(outs, self.keys)
                    else:
                        arr, tg, _ = pack(*meta["gcols"], G, tables, tt, H, cfg, events=ov)
                        d = _run_tier(arr, P, _kfor(P, K), batch, self.keys)
                    timers[f"promoted_H{H}"] = timers.get(f"promoted_H{H}", 0) + len(tg)
                    ov = self.take(d, arr, tg, tt)
                    ti += 1
                self.redo.update((e, tt) for e in _to_ev(meta)(ov).tolist())
        self.pend = {}

    def complete(self, fallback=True):
        import time as _time
        h = self.h
        tiers = h["tiers"]
        for m in h["jobs"]:   # groups larger than the last tier never ran
            if m.get("meta"):
                self.redo.update((e, m["tt"]) for e in _to_ev(m)(m["gev"][m["tier"] >= len(tiers)]).tolist())
        rows, mems = self.rows, self.mems
        cat = lambda L, k: np.concatenate([x[k] for x in L]) if L else np.zeros(0)
        out = {k: cat(rows, k) for k in ("cl_event", "cl_type", "cl_pe", "cl_start", "cl_end", "cl_slope",
                                          "cl_avgtime", "cl_poscalc")}
        out.update({k: cat(mems, k) for k in ("mem_cl", "mem_idx", "mem_event")})
        if h.get("with_pos"):
            out["cl_pos"] = np.concatenate([x["cl_pos"] for x in rows]) if rows else np.zeros((0, 3))
        pairs = np.array(sorted(self.redo), np.int64).reshape(-1, 2)
        out["fallback_events"] = np.unique(pairs[:, 0])
        out["fallback_pairs"] = pairs
        if fallback and len(pairs):
            t0 = _time.perf_counter()
            _replace_with_numpy(out, pairs, *h["cols"], h["G"], h["status"], h["cfg"], reflected=h.get("reflected"))
            timers = h["timers"]
            timers["fallback_s"] = timers.get("fallback_s", 0.0) + _time.perf_counter() - t0
        return out


def _promote(states):
    """Promotions of several handles (the chunks of one run): per sector type and first-choice tier, each promotion
    level runs once for the overflowing groups of all handles, device-packed into the same kernel batches. A kernel
    row depends only on its own hits and the batch shape, so every handle takes the same clusters, in the same order,
    as from its own promotions (promote_one). Handles that cannot share calls (host pack, different tables, tiers,
    geometry, settings or outputs) are promoted one by one."""
    states = [s for s in states if s.pend]
    if not states:
        return
    h0 = states[0].h
    same = all(s.h.get("device") is not None and s.h["tables"] is h0["tables"] and s.h["tiers"] == h0["tiers"]
               and s.h["G"] is h0["G"] and s.h["cfg"] == h0["cfg"] and s.keys == states[0].keys
               and s.h.get("caps") is h0.get("caps") for s in states)
    if not same:
        for s in states:
            s.promote_one()
        return
    G, cfg, tiers, tables, keys = h0["G"], h0["cfg"], h0["tiers"], h0["tables"], states[0].keys
    for tt in sorted({tt for s in states for tt in s.pend}):
        P = type_params(G, cfg)[tt]
        for ti0 in sorted({t for s in states for t, _ in s.pend.get(tt, [])}):
            cur = {i: ov for i, s in enumerate(states) for t, ov in s.pend.get(tt, []) if t == ti0}
            ti = ti0 + 1
            while any(len(ov) for ov in cur.values()) and ti < len(tiers):
                H, K, batch = tiers[ti]
                hits, hrows, cols, spans, off = [], [], [], {}, 0
                for i, ov in cur.items():
                    if not len(ov):
                        continue
                    meta = states[i].meta[tt]
                    pick = np.searchsorted(meta["gev"], ov)
                    hit, hrow, hidx = _tier_hits(meta["gcols"], meta["inv"], pick)
                    hits.append(hit)
                    hrows.append(hrow + off)
                    cols.append(meta["col"][hidx])
                    spans[i] = (off, len(pick))
                    off += len(pick)
                hit = {k: np.concatenate([x[k] for x in hits]) for k in hits[0]}
                outs, arr = _launch(hit, np.concatenate(hrows), np.concatenate(cols), off, H, _kfor(P, K), batch, P,
                                    h0["device"], tables, h0.get("caps"))
                d = _collect_tier(outs, keys)
                for i, (a, n) in spans.items():
                    sl = slice(a, a + n)
                    timers = states[i].h["timers"]
                    timers[f"promoted_H{H}"] = timers.get(f"promoted_H{H}", 0) + n
                    cur[i] = states[i].take({k: v[sl] for k, v in d.items()}, {k: v[sl] for k, v in arr.items()},
                                            cur[i], tt)
                ti += 1
            for i, ov in cur.items():
                states[i].redo.update((e, tt) for e in _to_ev(states[i].meta[tt])(ov).tolist())
    for s in states:
        s.pend = {}


def collect(h):
    """First step of finish(): the first-choice tier kernels of a find_async handle. Pass the result to
    complete_all() (with the collected handles of the other chunks, to batch their promotions)."""
    return _Finish(h).collect()


def complete_all(states, fallback=True):
    """Promotions (batched across the collected handles) and the outputs of each, as finish() of each handle."""
    _promote(states)
    return [s.complete(fallback) for s in states]


def finish(h, fallback=True):
    """Collect the kernels of a find_async handle; overflowing groups are promoted to the next tier (synchronously),
    groups beyond the last tier send their event to coinc.py. Returns cl_* per cluster and the member table mem_*.
    For several handles (the chunks of a run) collect() each and complete_all() them: the promotions then share calls."""
    return complete_all([collect(h)], fallback)[0]


def find(ev, idx, bar, sipm, time, pe, seq, G, status, cfg=C.FinderConfig(), tiers=TIERS, fallback=True,
         timers=None, split=True, split_min=SPLIT_MIN, device_pack=None, reflected=None):
    """Flat pulses of many events (sorted by event, collection order within) -> clusters (find_async + finish).
    split: (event, sector type) groups above split_min hits are cut into independent blocks at time and x gaps larger
    than any link (split_blocks, exact); each kernel row runs in the smallest (H, K) tier it fits, promoted on
    overflow; rows beyond the last tier send their event to coinc.py ('fallback_events'). reflected: as find_async."""
    return finish(find_async(ev, idx, bar, sipm, time, pe, seq, G, status, cfg, tiers, split, split_min, timers,
                             device_pack=device_pack, reflected=reflected), fallback)


def _replace_with_numpy(out, pairs, ev, idx, bar, sipm, time, pe, seq, G, status, cfg, reflected=None):
    """Drop the JAX clusters of the redo (event, sector type) pairs and append coinc.find_event results for them (the
    finder is independent per sector type, so the other types of the event keep their JAX clusters). reflected: the
    find_async flags, passed on to coinc.find_event."""
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    if len(out["cl_event"]):
        code = out["cl_event"].astype(np.int64) * (1 << 16) + out["cl_type"].astype(np.int64)
        keep_cl = ~np.isin(code, pairs[:, 0] * (1 << 16) + pairs[:, 1])
    else:
        keep_cl = np.zeros(0, bool)
    newid = np.cumsum(keep_cl) - 1
    km = keep_cl[out["mem_cl"].astype(np.int64)] if len(out["mem_cl"]) else np.zeros(0, bool)
    pos = "cl_pos" in out
    for k in ("cl_event", "cl_type", "cl_pe", "cl_start", "cl_end", "cl_slope", "cl_avgtime", "cl_poscalc") + \
            (("cl_pos",) if pos else ()):
        out[k] = out[k][keep_cl]
    out["mem_cl"] = newid[out["mem_cl"].astype(np.int64)[km]]
    out["mem_idx"], out["mem_event"] = out["mem_idx"][km], out["mem_event"][km]
    redo, first = np.unique(pairs[:, 0], return_index=True)
    types = np.split(pairs[:, 1], first[1:])
    lo, hi = np.searchsorted(ev, redo), np.searchsorted(ev, redo, side="right")
    add = {k: [] for k in ("cl_event", "cl_type", "cl_pe", "cl_start", "cl_end", "cl_slope", "cl_avgtime",
                           "cl_poscalc", "mem_cl", "mem_idx", "mem_event")}
    nxt = len(out["cl_event"])
    for e, tts, a, b in zip(redo, types, lo, hi):
        p = dict(idx=idx[a:b], bar=bar[a:b], sipm=sipm[a:b], time=time[a:b], pe=pe[a:b], seq=seq[a:b])
        if reflected is not None:
            p["reflected"] = np.asarray(reflected, bool)[a:b]
        for r in C.find_event(p, G, status, cfg, vectorized=True, types=set(tts.tolist())):
            for k, src in (("cl_type", "sectortype"), ("cl_pe", "pe"), ("cl_start", "start"), ("cl_end", "end"),
                           ("cl_slope", "slope"), ("cl_avgtime", "avgtime"), ("cl_poscalc", "poscalc")):
                add[k].append(r[src])
            add["cl_event"].append(e)
            if pos:
                add.setdefault("cl_pos", []).append(np.asarray(r["pos"], float))
            add["mem_cl"] += [nxt] * len(r["pulses"])
            add["mem_idx"] += list(r["pulses"])
            add["mem_event"] += [e] * len(r["pulses"])
            nxt += 1
    for k, v in add.items():
        out[k] = np.concatenate([out[k], np.asarray(v, dtype=out[k].dtype if len(out[k]) else None)]) if v else out[k]


def cluster_keys(out):
    """Set of (event, sectortype, sorted pulse idx tuple) for comparisons."""
    o = np.lexsort((out["mem_idx"], out["mem_cl"]))
    cl, ix = out["mem_cl"][o].astype(np.int64), out["mem_idx"][o].astype(np.int64)
    b = np.flatnonzero(np.diff(cl)) + 1
    groups = np.split(ix, b)
    ids = cl[np.r_[0, b]] if len(cl) else []
    return {(int(out["cl_event"][i]), int(out["cl_type"][i]), tuple(g.tolist())) for i, g in zip(ids, groups)}
