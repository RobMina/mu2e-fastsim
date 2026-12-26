"""Entry points for the shared warm-rate timer (`python3 -m mu2efastsim.bench`), boundary "StrawDigis -> decisions".

    TRIGGER_DEVICE_DUMPS=a.root,b.root TRIGGER_DEVICE_MENU=replay.fcl TRIGGER_DEVICE_MVA=TimeCluster.weights.xml \
    [TRIGGER_DEVICE_RESPONSE=ce|dio|rpc|none|response.json] [TRIGGER_DEVICE_BATCH=1024] [TRIGGER_DEVICE_PRECISION=float32] \
    [TRIGGER_DEVICE_ORDER=hits|input] [TRIGGER_DEVICE_HMIN=64] [TRIGGER_DEVICE_COMPACT=0|1] [TRIGGER_DEVICE_PAIRS=0|1] [TRIGGER_DEVICE_MPR=0|1] \
    python3 -m mu2efastsim.bench trigger.device.bench:step --prepare trigger.device.bench:load --events N \
        --dtype float64 (or float32, matching TRIGGER_DEVICE_PRECISION) --workflow W8 --boundary "StrawDigis -> tracker trigger path decisions" --out bench.json

TRIGGER_DEVICE_RESPONSE is a named response of trigger/device/response.py (default ce, the binned CE/DIO response;
rpc for RPC events; none for no response layer) or a response JSON file.
Batch and hit-axis floor default to run.CPU_BATCHING on a CPU backend (16, 32) and to 1024, 64 otherwise (the batch
sizes fixed blocks only); the compact path is on only on a CPU without tiered blocks (tiered blocks, the default
everywhere, run the one-call path); the variables override them. TRIGGER_DEVICE_PAIRS (default 1) runs cluster
refinement and helix fits of the one-call path on the gathered candidate pairs (0: the full batched path; the same
decisions).
TRIGGER_DEVICE_MPR=1 adds the mpr paths (RobustMultiHelixFinder port; off by default, it is not tuned for speed).
TRIGGER_DEVICE_KALFIT=1 fits the KalSeeds on the device (LoopHelixFit port, kinkal.py; TRIGGER_KF_GEOM, TRIGGER_KF_MAPS).
TRIGGER_DEVICE_DELTAFINDER=1 runs the TrigFlagPH DeltaFinder port (off by default); TRIGGER_DEVICE_TZ=1 the
TZClusterFinder port and TRIGGER_DEVICE_APR_HELIX=1 the exact AgnosticHelixFinder port (with TZ and DeltaFinder; needed
for menus that set the Run 1A finder options).
`step(data, tc_median="exact", mva="fast", strict_float="f32", tc_slots="32x12", tc_loops="bulk", tc_sums="tree",
helix_lstep="x2", early_reject="exact")` (the timer's `--approx NAME=LEVEL`) selects approximation levels (trigger/device/approx.py;
defaults: the stock behaviour) before the first compile (early_reject, which the bench applies itself, may change
between steps; it needs tiered blocks).
TRIGGER_DEVICE_X64=paths (float64 only; it runs the one-call path, as kalfit does): the chain traced as the float32
chain, the response draws as the float64 chain's in 32-bit arithmetic (Chain x64; approximation x64). The chain is
built in load, so the variable sets it, and the step's x64 level (the timer's --approx x64=paths, which the report
records) must agree with it: either alone is refused. Float results are float32 values and the helix cuts read them,
so its decisions equal the default "all" only as measured (the development dumps: all equal). One x64 mode per process.
TRIGGER_DEVICE_FETCH=block: each block's results copied to the host as it finishes and unpacked while the later blocks
run (default all: one transfer after the pass; the same results).
`load(N)` reads the first N events' digis into host memory and packs them into dense event blocks (not timed).
`load(N, seed=S)` (the timer's `--fresh-inputs`, called before every pass) takes the disjoint slice of events
[S x N, (S + 1) x N) of the dumps read in order, so each seed gets its own events; it raises if the dumps hold fewer
than (S + 1) x N events. The chain and the read dumps are kept for later calls in the process (built once, as in a
production job);
TRIGGER_DEVICE_BLOCKS=tiered (default with the hit order, on a GPU and on a CPU): the pass's events of all files
sorted by digi count and blocked by their hit axis (run.tiered_batches: E x H <= TRIGGER_DEVICE_HITBUDGET, default
2^18 padded hit slots, E from 128 to TRIGGER_DEVICE_EMAX = 8192), so most events share a few wide blocks and the host
pays the per-call cost of a few calls per pass; every file still gets its own prescale counters; the same decisions
bit for bit.
fixed (default when TRIGGER_DEVICE_COMPACT=1 is set): TRIGGER_DEVICE_BATCH events per block, per file.
`step(data)` runs a whole pass: host -> device transfer, hit reconstruction, time clusters, helices, every evaluated
path's decision on the device, and the host-side D0-phi prescale counter; it returns the decisions.
"""
from __future__ import annotations

import os
from pathlib import Path

import jax
import numpy as np

from . import approx, chain as chainmod, menu, response, run, timecluster


_CHAINS = {}
_DUMPS = {}


def _chain(dumps, tree):
    compact_default = "1" if _cpu().get("compact") and not _use_tiered() else "0"   # tiered blocks: one-call path
    compact = os.environ.get("TRIGGER_DEVICE_COMPACT", compact_default) == "1"
    pairs = os.environ.get("TRIGGER_DEVICE_PAIRS", "1") == "1"
    use_mpr = os.environ.get("TRIGGER_DEVICE_MPR", "0") == "1"
    use_df = os.environ.get("TRIGGER_DEVICE_DELTAFINDER", "0") == "1"
    use_kf = os.environ.get("TRIGGER_DEVICE_KALFIT", "0") == "1"
    use_tz = os.environ.get("TRIGGER_DEVICE_TZ", "0") == "1"
    use_apr = os.environ.get("TRIGGER_DEVICE_APR_HELIX", "0") == "1"
    compact = compact and not use_kf and _x64() == "all"     # kalfit and x64=paths run the one-call path
    key = (dumps[0], tree, os.environ["TRIGGER_DEVICE_MENU"], os.environ["TRIGGER_DEVICE_MVA"],
           _response(), os.environ.get("TRIGGER_DEVICE_PRECISION", "float64"), compact, pairs, use_mpr, use_df, use_kf,
           use_tz, use_apr, _x64())
    if key not in _CHAINS:
        cfg = menu.parse_fcl(Path(os.environ["TRIGGER_DEVICE_MENU"]).read_text())
        cond = run.conditions(dumps[0], tree)
        resp = response.load(_response())
        _CHAINS[key] = chainmod.Chain(cfg, cond, os.environ["TRIGGER_DEVICE_MVA"], response=resp,
                                      precision=os.environ.get("TRIGGER_DEVICE_PRECISION", "float64"), compact=compact,
                                      pairs=pairs, mpr=use_mpr, deltafinder=use_df, tz=use_tz, apr_helix=use_apr,
                                      kalfit=use_kf, x64=_x64())
    return _CHAINS[key]


def _x64():
    """TRIGGER_DEVICE_X64 (float64 only): "all" (default: x64 on in every stage) or "paths" (traced as the float32
    chain, the response draws as the float64 chain's: Chain x64)."""
    mode = os.environ.get("TRIGGER_DEVICE_X64", "all")
    if mode not in chainmod.X64_MODES:
        raise ValueError(f"TRIGGER_DEVICE_X64 must be one of {', '.join(chainmod.X64_MODES)}, not {mode!r}")
    return mode


def _response():
    """TRIGGER_DEVICE_RESPONSE: a named response or a file (default response.DEFAULT)."""
    return os.environ.get("TRIGGER_DEVICE_RESPONSE") or response.DEFAULT


def _cpu():
    """run.CPU_BATCHING on a CPU backend (the TRIGGER_DEVICE_* variables override it), else {}."""
    return run.CPU_BATCHING if run.on_cpu() else {}


def _order():
    """TRIGGER_DEVICE_ORDER: "hits" (default: events batched by digi count, results put back in event order; the same
    decisions bit for bit, less padding of the hit axis: A100 batch 1024 +51 % float32 / +58 % float64, one CPU core
    batch 64 2.0x / 2.2x) or "input" (the dumps' event order in each batch, the order before 2026-11-10)."""
    order = os.environ.get("TRIGGER_DEVICE_ORDER", "hits")
    if order not in ("input", "hits"):
        raise ValueError(f"TRIGGER_DEVICE_ORDER must be input or hits, not {order!r}")
    return order


def _dump(path, tree):
    if (path, tree) not in _DUMPS:
        keys, ev, _ = run.load_dump(path, tree)
        _DUMPS[path, tree] = keys, ev
    return _DUMPS[path, tree]


def load(n, seed=None):
    if n < 1:
        raise ValueError("n must be positive")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("seed must be a nonnegative integer")
    dumps = os.environ["TRIGGER_DEVICE_DUMPS"].split(",")
    tree = os.environ.get("TRIGGER_DEVICE_TREE", "trigph")
    ch = _chain(dumps, tree)
    size = int(os.environ.get("TRIGGER_DEVICE_BATCH", _cpu().get("batch", 1024)))
    hmin = int(os.environ.get("TRIGGER_DEVICE_HMIN", _cpu().get("hmin", 64)))
    skip = 0 if seed is None else seed * n           # events of the dumps (in order) before this slice
    tiered = _use_tiered()
    if not tiered and os.environ.get("TRIGGER_DEVICE_BLOCKS") == "tiered":
        raise ValueError("TRIGGER_DEVICE_BLOCKS=tiered needs TRIGGER_DEVICE_ORDER=hits")
    if tiered and getattr(ch, "compact", False):     # the compact warm-up compiles one block size's capacities
        raise ValueError("TRIGGER_DEVICE_BLOCKS=tiered with the compact path (TRIGGER_DEVICE_COMPACT=1): use "
                         "TRIGGER_DEVICE_BLOCKS=fixed or TRIGGER_DEVICE_COMPACT=0")
    blocks, left, pool = [], n, []
    for d in dumps:
        if left <= 0:
            break
        keys, ev = _dump(d, tree)
        lo = min(skip, len(keys))
        skip -= lo
        keys = keys[lo:lo + left]
        if not keys:
            continue
        ev = {k: v[lo:lo + len(keys)] for k, v in ev.items()}
        left -= len(keys)
        if tiered:                                   # gathered over the files, blocked after the loop
            pool.append((keys, ev))
        elif _order() == "hits":
            blocks.append([(nb, b, rows) for rows, nb, b in run.sorted_batches(keys, ev, size, hmin=hmin)])
        else:
            blocks.append([(nb, b, None) for _, nb, b in run.batches(keys, ev, size, hmin)])
    if pool:
        blocks.append(_tiered(pool, hmin))
    if left > 0:
        if seed is None:
            raise ValueError(f"only {n - left} events in the dumps")
        raise ValueError(f"the dumps hold too few events for seed {seed}: its slice is events [{seed * n}, "
                         f"{(seed + 1) * n}) and only {n - left} of its {n} events exist (fresh inputs never reuse "
                         f"events; add dumps or lower --seed or --events)")
    return ch, blocks


class Pass(list):
    """TRIGGER_DEVICE_BLOCKS=tiered: one pass's blocks [(n, block, rows)] over all its files (rows index the files'
    events in file order, concatenated); `files` = the event count of each file, in order; `shapes` = every block
    shape of its tiers (compiled by _warmup in the first pass)."""
    files = ()
    shapes = ()
    counts = None


def _blocks():
    """TRIGGER_DEVICE_BLOCKS: "tiered" (default: the pass's events of all files in digi-count order, blocks sized by
    their hit axis, run.tiered_batches; the same decisions bit for bit, fewer blocks per pass; on one CPU core with the
    one-call path f32 388.6 -> 713.1 events/s against fixed blocks with the compact path, 13,000 x 3 passes) or "fixed"
    (TRIGGER_DEVICE_BATCH events per block, each file on its own; the default when TRIGGER_DEVICE_COMPACT=1 asks for
    the compact path, since it compiles one block size's capacities; kalfit and x64=paths run the one-call path, so
    they keep tiered blocks). Tiered needs the hit order."""
    mode = os.environ.get("TRIGGER_DEVICE_BLOCKS")
    if mode is None:
        compact = (os.environ.get("TRIGGER_DEVICE_COMPACT") == "1" and _x64() == "all"
                   and os.environ.get("TRIGGER_DEVICE_KALFIT", "0") != "1")
        mode = "fixed" if compact else "tiered"
    if mode not in ("fixed", "tiered"):
        raise ValueError(f"TRIGGER_DEVICE_BLOCKS must be fixed or tiered, not {mode!r}")
    return mode


def _use_tiered():
    """Tiered blocks in effect: TRIGGER_DEVICE_BLOCKS (or its default) is tiered and the order is hits."""
    return _blocks() == "tiered" and _order() == "hits"


def _tiered(pool, hmin):
    """The files' events (in file order, concatenated) blocked by run.tiered_batches (TRIGGER_DEVICE_HITBUDGET padded
    hit slots per block, default 2^18; blocks of min(128, EMAX) to TRIGGER_DEVICE_EMAX events, a power of two, default
    8192). `shapes`: every tier's block shape up to TRIGGER_DEVICE_WARM_HMAX digis (default 1024) or the pass's largest
    event, which _warmup compiles in the first pass; an event above both reaches its tier's shape in a later pass,
    which then compiles it (the development dumps' largest event has 542 digis)."""
    keys = [k for ks, _ in pool for k in ks]
    ev = {}
    for k in pool[0][1]:
        vs = [e[k] for _, e in pool]
        ev[k] = [x for v in vs for x in v] if isinstance(vs[0], list) else np.concatenate([np.asarray(v) for v in vs])
    emax = int(os.environ.get("TRIGGER_DEVICE_EMAX", 8192))
    kw = dict(budget=int(os.environ.get("TRIGGER_DEVICE_HITBUDGET", 1 << 18)), hmin=hmin, emin=min(128, emax), emax=emax)
    out = Pass((nb, b, rows) for rows, nb, b in run.tiered_batches(keys, ev, **kw))
    cnt = np.array([len(s) for s in ev["sid"]], np.int64)
    out.counts = [cnt[rows] for _, _, rows in out]   # the StrawDigis of each block's events (approximation early_reject)
    out.files = tuple(len(ks) for ks, _ in pool)
    hmax = max([int(os.environ.get("TRIGGER_DEVICE_WARM_HMAX", 1024))] + [len(s) for s in ev["sid"]])
    out.shapes = tuple(run.tiered_shapes(hmax, **kw))
    return out


_WARM = set()
_STEPPED = [False]     # a step ran: the chain is traced with the approximation levels (approx.current())


def _warmup(ch, blocks):
    """In the first pass (inside the timer: setup). Tiered blocks: compile every tier's block shape (Pass.shapes), so
    a later pass meets no new shape (a pass holds only the tiers its events reach). TRIGGER_DEVICE_COMPACT: compile the
    compact path's capacities for every hit-axis size from the smallest block's up to 512 hits (larger blocks compile
    when they come)."""
    if not blocks or not blocks[0]:
        return
    if not getattr(ch, "compact", False):
        for fb in blocks:
            if not getattr(fb, "shapes", ()):
                continue
            _, b, _ = fb[0]
            E0, h0 = b["valid"].shape
            for E, H in fb.shapes:
                if (id(ch), E, H) in _WARM:
                    continue
                if (E, H) not in {bb["valid"].shape for _, bb, _ in fb}:   # the pass's own shapes compile in it
                    dummy = {k: np.zeros((E, H) + v.shape[2:] if v.ndim >= 2 and v.shape[1] == h0 else
                                         (E,) + v.shape[1:], v.dtype) if v.ndim >= 1 and v.shape[0] == E0 else v
                             for k, v in b.items()}
                    jax.block_until_ready(ch.decide_packed(dummy)[1])
                _WARM.add((id(ch), E, H))
        return
    _, b, _ = blocks[0][0]
    E, h0 = b["valid"].shape
    hmax = max(512, max(bb["valid"].shape[1] for fb in blocks for _, bb, _ in fb))
    h = 1 << int(np.ceil(np.log2(max(h0, 1))))
    while h <= hmax:
        if (id(ch), E, h) not in _WARM:
            ch.warmup({k: np.zeros((E, h) + v.shape[2:], v.dtype) if v.ndim >= 2 and v.shape[1] == h0 else v
                       for k, v in b.items()})
            _WARM.add((id(ch), E, h))
        h *= 2


def _fetch():
    """TRIGGER_DEVICE_FETCH: "all" (default: one host transfer of every block's results after the pass) or "block"
    (each block's results copied as it finishes and unpacked while the later blocks run; the same results)."""
    mode = os.environ.get("TRIGGER_DEVICE_FETCH", "all")
    if mode not in ("all", "block"):
        raise ValueError(f"TRIGGER_DEVICE_FETCH must be all or block, not {mode!r}")
    return mode


def reject_bound(ch):
    """The StrawDigi count below which approximation early_reject (approx.EARLY_REJECT) rejects an event: 0 when off;
    "exact": the smallest MinNHits of the chain's time-cluster producers (an event with fewer StrawDigis has fewer
    straw hits, so no time cluster and no tpr / apr path passes); a digi count otherwise. Refused when a path of
    another family runs (its decision does not need a time cluster) or a stage seeds clusters without straw hits."""
    level = approx.EARLY_REJECT
    if level == "off":
        return 0
    fams = {p["family"] for p in ch.plan.values()}
    if fams - {"tpr", "apr", "disabled"} or ch.tc_calo or ch.tz_s or ch.cpr_tp or ch.mprs or ch.stc or ch.lumi:
        raise ValueError(f"early_reject needs a menu of tpr / apr paths only (families {sorted(fams)})")
    labels = list(ch._tc_labels())
    if not labels:
        raise ValueError("early_reject needs a time-cluster stage (the menu has none)")
    exact = min(int(timecluster.settings(ch.mods[lbl])["minnhits"]) for lbl in labels)
    return exact if level == "exact" else max(exact, int(level))


BENCH_ONLY = ("early_reject",)    # levels the bench applies itself (no compiled stage reads them): free to change


def _set_approx(levels):
    """The approximation levels (trigger/device/approx.py) before the first compile; a different level after it is
    refused (the jitted stages keep the levels they were traced with). Levels left None keep their default."""
    want = {**approx.DEFAULTS, **{k: v for k, v in levels.items() if v is not None}}
    approx.check(want)
    now = approx.current()
    if want == now:
        return
    diff = {k: v for k, v in want.items() if now[k] != v and k not in BENCH_ONLY}
    if diff and (_WARM or _STEPPED[0]):
        raise ValueError(f"approximation levels {diff} after the chain compiled with {now}: start a new process")
    approx.apply(**want)


def _set_median(level):
    """tc_median alone (as _set_approx)."""
    if level not in ("p2", "exact"):
        raise ValueError(f"tc_median must be 'p2' or 'exact', not {level!r}")
    _set_approx({"tc_median": level})


def step(data, tc_median=None, mva=None, strict_float=None, tc_slots=None, tc_loops=None, tc_sums=None,
         helix_lstep=None, early_reject=None, x64=None):
    ch, blocks = data
    # the timer passes an approximation's keyword only for a level other than its default (trigger/approximations.py)
    _set_approx({"tc_median": tc_median, "mva": mva, "strict_float": strict_float, "tc_slots": tc_slots,
                 "tc_loops": tc_loops, "tc_sums": tc_sums, "helix_lstep": helix_lstep, "early_reject": early_reject,
                 "x64": x64})
    built = getattr(ch, "x64", "all")
    if approx.X64 != built:                          # the chain's x64 mode is fixed when load builds it
        raise ValueError(f"approximation x64={approx.X64} with a chain built with TRIGGER_DEVICE_X64={built}: set "
                         f"TRIGGER_DEVICE_X64={approx.X64} and pass x64={approx.X64} (--approx x64={approx.X64}) "
                         "together, so the report records the level the chain runs")
    _STEPPED[0] = True
    _warmup(ch, blocks)
    bound = reject_bound(ch)
    fetch = _fetch()
    out = []
    for file_blocks in blocks:                       # one file = one prescale-counter sequence
        res, ns = [], 0
        counts = getattr(file_blocks, "counts", None)
        if bound and counts is None:
            raise ValueError("early_reject needs tiered blocks (TRIGGER_DEVICE_BLOCKS=tiered)")
        last = len(file_blocks) - 1
        for i, (nb, b, _) in enumerate(file_blocks):
            if bound and i < last and int(counts[i].max()) < bound:
                res.append((nb, None, None))         # every event below the bound: not run (the last block always
            else:                                    # runs: its results give the arrays' names and types)
                key, arrs = ch.decide_packed(b)
                if fetch == "block":                 # each block's copy starts when the block is done
                    for a in arrs:
                        getattr(a, "copy_to_host_async", lambda: None)()
                res.append((nb, key, arrs))
            ns += nb
        # one host transfer of every block's results, stacked on the device into a few arrays per block (one copy
        # per array otherwise: about 180 per block)
        ran = [r for r in res if r[2] is not None]
        if fetch == "block":                         # block by block: the host unpacks a block while later ones run
            host = (jax.device_get(arrs) for _, _, arrs in ran)
        else:
            host = iter(jax.device_get([arrs for _, _, arrs in ran]))
        dec, aux = [], []
        for nb, key, arrs in res:
            if arrs is None:
                dec.append(None)
                aux.append(None)
                continue
            d, a = ch.unpack(key, next(host))
            dec.append({k: np.asarray(v)[:nb] for k, v in d.items()})
            aux.append({k: np.asarray(v)[:nb] for k, v in a.items()})
        if bound:                                    # rejected events: every array zero (decisions false)
            for i, (nb, _, _) in enumerate(res):
                low = counts[i] < bound
                if dec[i] is None:
                    dec[i] = {k: np.zeros((nb,) + v.shape[1:], v.dtype) for k, v in dec[-1].items()}
                    aux[i] = {k: np.zeros((nb,) + v.shape[1:], v.dtype) for k, v in aux[-1].items()}
                elif low.any():
                    zero = lambda v: np.where(low.reshape((-1,) + (1,) * (v.ndim - 1)), np.zeros((), v.dtype), v)
                    dec[i] = {k: zero(v) for k, v in dec[i].items()}
                    aux[i] = {k: zero(v) for k, v in aux[i].items()}
        if file_blocks[0][2] is not None:            # hit-sorted blocks: back to event order (prescale counter)
            rows = [r for _, _, r in file_blocks]
            dec, aux = run.unsort(rows, dec), run.unsort(rows, aux)
        else:
            dec = {k: np.concatenate([d[k] for d in dec]) for k in dec[0]}
            aux = {k: np.concatenate([a[k] for a in aux]) for k in aux[0]}
        files = getattr(file_blocks, "files", ())
        if not files:
            out.append(ch.finish(dec, aux, ns))
            continue
        lo = 0                                       # a tiered pass: each file's events, its own counter sequence
        for nf in files:
            out.append(ch.finish({k: v[lo:lo + nf] for k, v in dec.items()}, {k: v[lo:lo + nf] for k, v in aux.items()},
                                 nf))
            lo += nf
    return out
