"""Device (JAX) response of the tabulated coincidence surrogate (``surrogate.apply``, an approximation, opt-in).

The same response as the NumPy ``surrogate.apply`` (the reference), in fixed-shape jitted programs of ``u``
microbunches each, the library resident on the device:

- Inputs of a program (``pack``): the steps of its microbunches padded to a row tier (``event`` as the row of the
  group, ``bar``, ``t0``, ``edep`` in the device float, ``valid``), the microbunches' MC and reconstructed bunch
  times (padded to u), the library (below) and the draws: a JAX key (``fold_in(key(seed), first microbunch of the
  group)``, one float64 uniform per dense cell) or an explicit array of uniforms consumed in cell order from an
  offset (the ``draws`` of ``surrogate.apply``: the same table).
- Features: the deposits scatter-added into a dense [u, units, bins, layers] grid (units: ``Units.n``, ~90 counter
  modules of a run-2 geometry; bins: period / bin_ns = 68; layers 4; ~23k values per microbunch), then per cell
  (microbunch, unit, bin) the layers above threshold in the lookback window, the onset layers, the bin of the k-th
  layer deposit, the zone of the bin, the context and activity classes, the key levels (``surrogate._levels``, the
  same function), as ``surrogate._features`` / ``_context`` / ``_classes`` compute them for the pairs with steps. The
  activity edges compare as their ceilings (exact for integer counts in either float); with ``activity_scope``
  "sector_type" the onset cells are summed per (microbunch, sector type) and each unit compares with its type's
  edges; the local activity class (``local_activity_quantiles``) sums them per (microbunch, sector type) the same
  way and is the minor digit of the activity class.
- Lookup: per level (finest first) ``searchsorted`` in the level's sorted unique keys; a cell resolves at the first
  level holding its key with at least ``min_group`` entries (any count at the coarse level) and draws entry
  ``order[first + floor(uniform * count)]``.
- Output: the chosen entries' records, cells in (microbunch, unit, bin) order and each entry's records in library
  order (the NumPy order), gathered into ``capacity`` rows with a valid mask: row r belongs to the cell whose
  cumulative record count passes r. ``demand`` (the rows the group needs) comes back with them; a group over its
  capacity is never cut: ``apply`` grows the capacity to CAPACITY_MARGIN x the demand (rounded up to CAPACITY_STEP),
  recompiles and runs the group again with the same draws (``grow=False``: raises SurrogateOverflow with the demand).
  Times are moved to the cell's bin and the microbunch's reconstructed bunch time as in NumPy (record + (bin x bin_ns
  - reco_pbtime)); rows sorted by (microbunch, time) on the host after the mask, as ``surrogate.apply`` sorts.

Library on the device (``DeviceSurrogate``): per non-empty key level the sorted unique keys (int64), each key's first
position and entry count in the level's order (int32), and that order (int32; the cell-key level is in entry order and
carries none); per entry its first record and record count (int32); the records as columns (``time``, ``tstart``,
``tend``, ``pe``, ``pe_layer``, ``pe_side``, ``pos`` in the device float, ``stype``, ``nhits``, ``nlayers``, ``bar``
int32); per bar its unit and layer, per unit its sector's k. Built once from ``surrogate._groups`` (the NumPy levels).

Precision: integer keys, indices and counts are 64- or 32-bit (x64 must be on, as everywhere in the repo); deposits,
times and records in the device float (``mu2efastsim.precision.FLOAT`` unless ``dtype`` is given). In float64 the
table equals NumPy's for the same draws up to the order of the deposit sums (host np.add.at against an XLA
scatter-add: a sum within rounding of a threshold or edep edge can key its cell otherwise; the tests use exactly
representable inputs); in float32 a step within float32 rounding of a bin edge, or a deposit sum
within it of a threshold or edep edge, can key its cell otherwise, and record times carry float32 rounding (~1e-4 ns
at 1e3 ns).

Profile (``stats["profile"]``, the resident route's fields): pack_s (host padding and casts), put_s (host to device),
run_s (the program), get_s (device to host), gather_s (mask, sort, casts), put_bytes, get_bytes, runs; compile_s and
the compile log per (rows, capacity) program.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import surrogate as S

ROWS_QUANTUM = 65536          # step rows of a tier: the group's rows rounded up to this
NEW_TIER_MARGIN = 1.25        # rows of a new tier: the group's rows times this, rounded up
CAPACITY_STEP = 1024          # output rows of a program: a multiple of this
CAPACITY_MARGIN = 1.25        # a group over its capacity grows it to its demand times this
CAPACITY_PER_BUNCH = 64       # default starting capacity per microbunch of a program
FLOAT_RECORDS = ("time", "tstart", "tend", "pe", "pe_layer", "pe_side", "pos")
INT_RECORDS = S.RECORD_INTS


class SurrogateOverflow(RuntimeError):
    """A group needs more output rows than its program holds (grow=False)."""

    def __init__(self, demand, capacity, b0):
        super().__init__(f"surrogate group of microbunches from {b0} needs {demand} coincidence rows, the program "
                         f"holds {capacity}")
        self.demand, self.capacity, self.b0 = int(demand), int(capacity), int(b0)


def _round_up(n, step):
    return int(math.ceil(max(int(n), 1) / step) * step)


class DeviceSurrogate:
    """A surrogate library resident on the device and its compiled programs (one per row tier and capacity) for
    groups of ``u`` microbunches. ``apply`` is the device counterpart of ``surrogate.apply``."""

    surrogate = True          # deadtime_resident.respond: this route answers with apply

    def __init__(self, lib, units, dtype=None, u=50, capacity=None, rows_quantum=ROWS_QUANTUM):
        import jax
        if not jax.config.jax_enable_x64:
            raise RuntimeError("surrogate_jax needs jax_enable_x64 (64-bit keys and indices)")
        if dtype is None:
            from mu2efastsim import precision
            dtype = precision.FLOAT
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError(f"dtype must be float32 or float64, not {self.dtype}")
        if int(u) < 1:
            raise ValueError("u must be at least 1")
        self.u, self.rows_quantum = int(u), int(rows_quantum)
        self.capacity = _round_up(capacity if capacity else CAPACITY_PER_BUNCH * self.u, CAPACITY_STEP)
        S.check_library(lib, units)
        self.cfg = cfg = S._config(lib["config"])
        self.nb, self.nl, self.nu = S._bins(cfg), int(units.n_layers), int(units.n)
        self._agrp, self._nagrp = S._agroup(cfg, units)
        self._atype, self._natype = np.asarray(units.atype, np.int64), int(units.n_atypes)
        groups = S._groups(lib)
        nlev = 2 + (S._nact(cfg) > 1) + (S._nctx(cfg) > 1) + (S._nlact(cfg) > 1)
        if len(groups) != nlev:
            raise ValueError("library key levels do not match its config")
        levels, self._need, self._ordered = [], [], []
        for lvl, (keys, first, count, order) in enumerate(groups):
            if not len(keys):
                continue                                  # surrogate.apply skips an empty level too
            self._need.append(1 if lvl == len(groups) - 1 else max(int(cfg.min_group), 1))
            self._ordered.append(lvl > 0)                 # the cell-key level is in entry order
            d = dict(keys=np.asarray(keys, np.int64), first=np.asarray(first, np.int32),
                     count=np.asarray(count, np.int32))
            if lvl > 0:
                d["order"] = np.asarray(order, np.int32)
            levels.append(d)
        self._level_index = [i for i, (k, *_) in enumerate(groups) if len(k)]

        def pad1(v):                                      # gathers need one row (never valid when empty)
            v = np.asarray(v)
            return v if len(v) else np.zeros((1, *v.shape[1:]), v.dtype)
        rec = {k: pad1(np.asarray(lib[f"rec_{k}"], self.dtype)) for k in FLOAT_RECORDS}
        rec.update({k: pad1(np.asarray(lib[f"rec_{k}"], np.int32)) for k in INT_RECORDS})
        self._host_rec = {k: np.asarray(lib[f"rec_{k}"]) for k in (*FLOAT_RECORDS, *INT_RECORDS)}
        host = dict(levels=levels, cell_first=pad1(np.asarray(lib["cell_first"], np.int32)),
                    cell_count=pad1(np.asarray(lib["cell_count"], np.int32)), rec=rec,
                    unit=np.asarray(units.unit, np.int32), layer=np.asarray(units.layer, np.int32),
                    k=np.asarray(units.k, np.int32))
        self.lib_bytes = int(sum(np.asarray(v).nbytes for v in jax.tree_util.tree_leaves(host)))
        self._lib = jax.device_put(host)
        self.tiers = []                                   # step-row tiers, ascending
        self._programs = {}
        self.stats = dict(groups=0, regrown=0, new_tiers=0, compiles=0, compile_s=0.0, device_s=0.0, cells=0,
                          unresolved=0, rows=0, demand_max=0, capacity=self.capacity, lib_bytes=self.lib_bytes,
                          compile_log=[], groups_by_tier={},
                          profile=dict(pack_s=0.0, put_s=0.0, run_s=0.0, get_s=0.0, gather_s=0.0, put_bytes=0,
                                       get_bytes=0, runs=0))

    # ---------------------------------------------------------------------------------------------------- programs
    def _kernel(self, capacity, explicit):
        """The program body for groups of u microbunches and capacity output rows; explicit: the draws are an array
        of uniforms in cell order from an offset, else a JAX key."""
        import jax
        import jax.numpy as jnp
        cfg, U, nu, nb, nl, fdt = self.cfg, self.u, self.nu, self.nb, self.nl, self.dtype
        M = U * nu * nb
        look = int(round(cfg.lookback_ns / cfg.bin_ns))
        zone_of_bin = S._zone(np.arange(nb), cfg)
        edep_edges = np.asarray(cfg.edep_edges, fdt)
        ctx_edges = (np.ceil(np.asarray(cfg.context_edges, float)).astype(np.int64)
                     if cfg.context_ns is not None else None)
        act_edges = (np.ceil(np.asarray(cfg.activity_edges, float)).astype(np.int64)
                     if cfg.activity_edges is not None else None)
        need, ordered, level_index = list(self._need), list(self._ordered), list(self._level_index)
        agrp, ng = np.asarray(self._agrp, np.int64), int(self._nagrp)
        lact_edges = (np.ceil(np.asarray(cfg.local_activity_edges, float)).astype(np.int64)
                      if cfg.local_activity_edges is not None else None)
        atype, nt, nlc = self._atype, self._natype, S._nlact(cfg)

        def run(steps, timing, lib, rand, draw0):
            ev, bar, t0, ed = steps["event"], steps["bar"], steps["t0"], steps["edep"]
            nbars = lib["unit"].shape[0]
            ok = steps["valid"] & jnp.isfinite(t0) & (ed > 0) & (bar >= 0)
            inside = (bar < nbars) & (ev >= 0) & (ev < U)
            bad = jnp.any(ok & ~inside)                    # NumPy fails on such a bar: flagged, never binned
            ok &= inside
            evc, barc = jnp.clip(ev, 0, U - 1), jnp.clip(bar, 0, nbars - 1)
            tb = jnp.mod(t0 + timing["mc_pbtime"][evc], cfg.period)
            b = jnp.minimum(jnp.where(ok, tb / cfg.bin_ns, 0).astype(jnp.int64), nb - 1)
            cell = (evc.astype(jnp.int64) * nu + lib["unit"][barc]) * nb + b
            dep = jnp.zeros((M, nl), fdt).at[cell, lib["layer"][barc]].add(jnp.where(ok, ed, 0).astype(fdt))
            dep = dep.reshape(U * nu, nb, nl)
            cs = jnp.cumsum(dep, axis=1)
            win = cs
            if look and look + 1 < nb:
                win = jnp.concatenate([cs[:, :look + 1], cs[:, look + 1:] - cs[:, :-(look + 1)]], axis=1)
            nlay = (win >= cfg.layer_mev).sum(-1).astype(jnp.int64)          # [U * nu, nb]
            cur = (dep >= cfg.layer_mev).sum(-1).astype(jnp.int64)
            k = jnp.tile(jnp.clip(lib["k"], 1, nl), U)
            srt = -jnp.sort(-win, axis=-1)
            kth = jnp.take_along_axis(srt, jnp.broadcast_to((k - 1)[:, None, None], (U * nu, nb, 1)), axis=-1)[..., 0]
            eb = jnp.where(nlay > 0, jnp.searchsorted(jnp.asarray(edep_edges), kth, side="right"), -1)
            onset = (cur > 0).astype(jnp.int64)
            act = onset.reshape(U, nu * nb).sum(1)
            if ctx_edges is not None:
                c = int(round(cfg.context_ns / cfg.bin_ns))
                cs1 = jnp.concatenate([jnp.zeros((U * nu, 1), jnp.int64), jnp.cumsum(onset, axis=1)], axis=1)
                bb = np.arange(nb)

                def span(lo, hi):                          # surrogate._context's span (static bounds)
                    lo, hi = np.clip(lo, 0, nb), np.clip(hi + 1, 0, nb)
                    return cs1[:, np.maximum(hi, lo)] - cs1[:, lo]
                cc = jnp.searchsorted(jnp.asarray(ctx_edges), S._context_count(span, bb, c, look, cfg.context_side),
                                      side="right").astype(jnp.int64)
            else:
                cc = jnp.zeros((U * nu, nb), jnp.int64)
            if act_edges is None:
                ac = jnp.zeros((U, nu), jnp.int64)
            elif cfg.activity_scope == "bunch":
                ac = jnp.broadcast_to(jnp.searchsorted(jnp.asarray(act_edges), act, side="right")
                                      .astype(jnp.int64)[:, None], (U, nu))
            else:                                          # per (microbunch, sector type), the type's edges
                per_unit = onset.reshape(U, nu, nb).sum(2)
                per_grp = jnp.zeros((U, ng), jnp.int64).at[:, agrp].add(per_unit)
                ac = (jnp.asarray(act_edges)[agrp][None] <= per_grp[:, agrp][..., None]).sum(-1).astype(jnp.int64)
            if lact_edges is not None:                     # per (microbunch, sector type), the minor digit
                per_unit = onset.reshape(U, nu, nb).sum(2)
                per_type = jnp.zeros((U, nt), jnp.int64).at[:, atype].add(per_unit)
                lc = (jnp.asarray(lact_edges)[atype][None] <= per_type[:, atype][..., None]).sum(-1).astype(jnp.int64)
                ac = ac * nlc + lc
            # flat cells in (microbunch, unit, bin) order: surrogate.apply's order
            flat = jnp.arange(M, dtype=jnp.int64)
            unit = (flat // nb) % nu
            zone = jnp.asarray(zone_of_bin)[flat % nb]
            nlay, cur, eb, cc = nlay.reshape(M), cur.reshape(M), eb.reshape(M).astype(jnp.int64), cc.reshape(M)
            ac = jnp.repeat(ac.reshape(U * nu), nb)
            want = S._levels(unit, zone, nlay, cur, eb, cc, ac, cfg)
            live = nlay > 0
            if explicit:
                rank = jnp.cumsum(live.astype(jnp.int64)) - 1
                uni = rand[jnp.clip(draw0 + rank, 0, rand.shape[0] - 1)]
            else:
                uni = jax.random.uniform(rand, (M,), dtype=jnp.float64)
            chosen = jnp.full(M, -1, jnp.int64)
            todo = live
            for j, lvl in enumerate(level_index):
                L, key = lib["levels"][j], want[lvl]
                K = L["keys"].shape[0]
                q = jnp.searchsorted(L["keys"], key)
                qa = jnp.minimum(q, K - 1)
                cnt = L["count"][qa].astype(jnp.int64)
                hit = todo & (q < K) & (L["keys"][qa] == key) & (cnt >= need[j])
                d = jnp.minimum((uni * cnt).astype(jnp.int64), jnp.maximum(cnt - 1, 0))
                pos = L["first"][qa].astype(jnp.int64) + d
                entry = L["order"][pos].astype(jnp.int64) if ordered[j] else pos
                chosen = jnp.where(hit, entry, chosen)
                todo = todo & ~hit
            got = chosen >= 0
            ce = jnp.maximum(chosen, 0)
            cnt = jnp.where(got, lib["cell_count"][ce].astype(jnp.int64), 0)
            first = lib["cell_first"][ce].astype(jnp.int64)
            incl = jnp.cumsum(cnt)
            total = incl[-1]
            r = jnp.arange(capacity, dtype=jnp.int64)
            ci = jnp.minimum(jnp.searchsorted(incl, r, side="right"), M - 1)
            mask = r < total
            ridx = jnp.where(mask, first[ci] + (r - (incl[ci] - cnt[ci])), 0)
            oev = ci // (nu * nb)
            shift = (ci % nb).astype(fdt) * cfg.bin_ns - timing["reco_pbtime"][oev]
            rec = lib["rec"]
            out = dict(mask=mask, ev=oev.astype(jnp.int32))
            for name in FLOAT_RECORDS + INT_RECORDS:
                out[name] = rec[name][ridx]
            for name in ("time", "tstart", "tend"):
                out[name] = out[name] + shift
            stats = dict(demand=total, cells=live.sum(), unresolved=todo.sum(), bad_input=bad)
            return out, stats
        return run

    def program(self, rows, capacity, args, explicit=False):
        """The compiled program of a row tier and capacity (args: a group's steps, timing, draws (a key, or with
        explicit an array of uniforms) and draw offset, for the shapes)."""
        import jax
        key = (rows, capacity, explicit, args[2].shape if explicit else None)
        if key not in self._programs:
            t0 = time.perf_counter()
            fn = jax.jit(self._kernel(capacity, explicit)).lower(args[0], args[1], self._lib, *args[2:]).compile()
            dt = time.perf_counter() - t0
            self._programs[key] = fn
            self.stats["compiles"] += 1
            self.stats["compile_s"] += dt
            self.stats["compile_log"].append(dict(rows=rows, capacity=capacity, compile_s=dt))
        return self._programs[key]

    def tier_for(self, n):
        """The smallest step-row tier holding n rows; above the top one a new tier of NEW_TIER_MARGIN x n rows."""
        for rows in self.tiers:
            if rows >= n:
                return rows
        rows = _round_up(n * NEW_TIER_MARGIN, self.rows_quantum)
        self.tiers = sorted({*self.tiers, rows})
        self.stats["new_tiers"] += 1
        return rows

    # ---------------------------------------------------------------------------------------------------- response
    def pack(self, cols, timing, a, b, b0, rows):
        """Device inputs of the steps [a, b) of microbunches [b0, b0 + u), padded to rows and u (cols: the batch's
        event, bar, t0, edep columns)."""
        k = b - a
        st = {}
        for name, dt in (("event", np.int32), ("bar", np.int32), ("t0", self.dtype), ("edep", self.dtype)):
            v = np.zeros(rows, dt)
            v[:k] = cols[name][a:b] - b0 if name == "event" else cols[name][a:b]
            st[name] = v
        st["valid"] = np.zeros(rows, bool)
        st["valid"][:k] = True
        return st, self.pack_timing(timing, b0)

    def pack_timing(self, timing, b0):
        """The MC and reconstructed bunch times of microbunches [b0, b0 + u), padded to u."""
        n = min(self.u, len(timing.mc_pbtime) - b0)
        tm = {}
        for name in ("mc_pbtime", "reco_pbtime"):
            v = np.zeros(self.u, self.dtype)
            v[:n] = np.asarray(getattr(timing, name), float)[b0:b0 + n]
            tm[name] = v
        return tm

    def apply(self, steps, timing, seed=0, draws=None, grow=True):
        """surrogate.apply on the device: the coincidence table of a batch of microbunches (events are timing rows,
        steps sorted by event; the same columns and order). draws: surrogate.apply's explicit uniforms (the same
        table); else the draws of each group come from fold_in(key(seed), its first microbunch). grow: a group over
        the capacity grows it and runs again (else SurrogateOverflow)."""
        import jax
        prof = self.stats["profile"]
        t0 = time.perf_counter()
        ev = np.asarray(steps["event"], np.int64)
        if len(ev) and np.any(np.diff(ev) < 0):
            raise ValueError("steps must be sorted by event (fastmc.draw order)")
        if len(ev) and (ev[0] < 0 or ev[-1] >= len(timing.mc_pbtime)):
            raise ValueError(f"step events {ev[0]}..{ev[-1]} outside the {len(timing.mc_pbtime)} timing rows")
        cols = dict(event=ev, bar=np.asarray(steps["bar"]), t0=np.asarray(steps["t0"], self.dtype),
                    edep=np.asarray(steps["edep"], self.dtype))
        n, U = len(timing.mc_pbtime), self.u
        edges = np.searchsorted(ev, np.arange(0, n + U, U))
        prof["pack_s"] += time.perf_counter() - t0

        def groups():
            for g, b0 in enumerate(range(0, n, U)):
                a, b = int(edges[g]), int(edges[g + 1])
                rows = self.tier_for(b - a)
                t0 = time.perf_counter()
                st, tm = self.pack(cols, timing, a, b, b0, rows)
                prof["pack_s"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                args = jax.block_until_ready(jax.device_put((st, tm)))
                t1 = time.perf_counter()
                prof["put_s"] += t1 - t0
                prof["put_bytes"] += sum(int(v.nbytes) for v in (*st.values(), *tm.values()))
                self.stats["device_s"] += t1 - t0
                yield b0, rows, args
        return self._respond(groups(), seed, draws, grow)

    def apply_mixed(self, pools, batch, timing, seed=0, draws=None, grow=True):
        """apply on the steps of a devicemix.Batch overlaid on the device from devicemix.DevicePools (the table
        apply gives on fastmc.overlay's steps of the same donors): no host steps, no step transfer."""
        import jax
        if pools.dtype != self.dtype:
            raise ValueError(f"pools in {pools.dtype}, surrogate in {self.dtype}")
        n, U = batch.n, self.u
        if n != len(timing.mc_pbtime):
            raise ValueError(f"{n} microbunches for {len(timing.mc_pbtime)} timing rows")
        prof = self.stats["profile"]
        for k in ("mix_s", "mix_put_s", "mix_put_bytes"):
            prof.setdefault(k, 0)

        def groups():
            for b0 in range(0, n, U):
                rows = self.tier_for(pools.rows(batch, b0, U))
                p0 = dict(pools.stats["profile"])
                t0 = time.perf_counter()
                st, compile_s = pools.overlay(batch, b0, U, rows)
                dt = time.perf_counter() - t0 - compile_s
                self.stats["compile_s"] += compile_s
                self.stats["compiles"] += int(compile_s > 0)
                pp = pools.stats["profile"]
                prof["mix_put_s"] += pp["put_s"] - p0["put_s"]
                prof["mix_put_bytes"] += pp["put_bytes"] - p0["put_bytes"]
                prof["mix_s"] += dt
                self.stats["device_s"] += dt
                t0 = time.perf_counter()
                tm = self.pack_timing(timing, b0)
                prof["pack_s"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                tm = jax.block_until_ready(jax.device_put(tm))
                t1 = time.perf_counter()
                prof["put_s"] += t1 - t0
                prof["put_bytes"] += sum(int(np.asarray(v).nbytes) for v in tm.values())
                self.stats["device_s"] += t1 - t0
                yield b0, rows, (st, tm)
        return self._respond(groups(), seed, draws, grow)

    def _respond(self, groups, seed, draws, grow):
        """The surrogate programs over the groups (b0, row tier, device (steps, timing)) -> the table."""
        import jax
        prof = self.stats["profile"]
        dev_draws = None if draws is None else jax.device_put(np.asarray(draws, np.float64))
        offset, parts = 0, []
        for b0, rows, args in groups:
            rand = (jax.random.fold_in(jax.random.key(seed), b0) if dev_draws is None else dev_draws)
            draw0 = np.int64(offset)
            while True:
                fn = self.program(rows, self.capacity, (*args, rand, draw0), explicit=dev_draws is not None)
                t1 = time.perf_counter()
                out = jax.block_until_ready(fn(*args, self._lib, rand, draw0))
                t2 = time.perf_counter()
                o, s = jax.device_get(out)
                t3 = time.perf_counter()
                prof["run_s"] += t2 - t1
                prof["get_s"] += t3 - t2
                prof["runs"] += 1
                prof["get_bytes"] += sum(int(np.asarray(v).nbytes) for v in jax.tree_util.tree_leaves((o, s)))
                self.stats["device_s"] += t3 - t1
                if bool(s["bad_input"]):
                    raise ValueError(f"group of microbunches from {b0}: a step's bar is outside the geometry")
                demand = int(s["demand"])
                self.stats["demand_max"] = max(self.stats["demand_max"], demand)
                if demand <= self.capacity:
                    break
                if not grow:
                    raise SurrogateOverflow(demand, self.capacity, b0)
                self.capacity = _round_up(demand * CAPACITY_MARGIN, CAPACITY_STEP)
                self.stats["capacity"] = self.capacity
                self.stats["regrown"] += 1
            cells = int(s["cells"])
            if dev_draws is not None and offset + cells > len(draws):
                raise ValueError(f"{len(draws)} draws for at least {offset + cells} cells")
            offset += cells
            self.stats["groups"] += 1
            self.stats["groups_by_tier"][rows] = self.stats["groups_by_tier"].get(rows, 0) + 1
            self.stats["cells"] += cells
            self.stats["unresolved"] += int(s["unresolved"])
            self.stats["rows"] += demand
            t0 = time.perf_counter()
            keep = np.asarray(o["mask"])
            part = dict(ev=np.asarray(o["ev"])[keep].astype(np.int64) + b0)
            for name in FLOAT_RECORDS:
                part[name] = np.asarray(o[name])[keep].astype(np.float64)
            for name in INT_RECORDS:
                part[name] = np.asarray(o[name])[keep].astype(np.int64)
            srt = np.lexsort((part["time"], part["ev"]))
            parts.append({k: v[srt] for k, v in part.items()})
            prof["gather_s"] += time.perf_counter() - t0
        if not parts:
            empty = dict(ev=np.zeros(0, np.int64))
            empty.update({k: v[:0].astype(np.float64) for k, v in self._host_rec.items() if k in FLOAT_RECORDS})
            empty.update({k: v[:0].astype(np.int64) for k, v in self._host_rec.items() if k in INT_RECORDS})
            return empty
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
