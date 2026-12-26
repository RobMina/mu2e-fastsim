"""Device-resident mixing for the deadtime routes: the pools' step columns live on the device and each group of
microbunches is overlaid there from its donor ids, so the host draws and ships donor ids (~10^4 per microbunch)
instead of building and shipping the mixed steps (~10^5 per microbunch).

Exact: the host keeps ``fastmc.draw``'s random draws (``fastmc.draw_donors``: intensity, multiplicities, donor
events, in the same order from the same generator), and the device overlay gives the steps ``fastmc.overlay`` gives
for the same donors (the same rows, in the same order: by microbunch, then stream, then pool file, then draw order,
each donor's steps in pool order), cast as ``surrogate_jax.DeviceSurrogate.pack`` casts them. A route fed from here
therefore returns the table it returns from ``fastmc.draw``'s steps.

Layout on the device (``DevicePools``): the files of every stream laid end to end in ``fastmc.STREAMS`` order (a
donor's global event is its stream's base plus its index in the stream, as ``draw_donors`` draws it); per global
event its first step (int64) and step count (int32); per global file its first event (for the order key); the step
columns ``bar`` (int32), ``t0`` and ``edep`` (the device float).

A group's program (``overlay``, one per row tier and donor tier): the group's donors (padded to a donor tier, padding
not valid) are stably sorted by (microbunch, file), which is ``fastmc.overlay``'s order since the donors of each
stream arrive in draw order; row r of the row tier belongs to the donor whose cumulative step count passes r. The
output is the step dict of ``DeviceSurrogate.pack`` (``event`` as the row of the group, ``bar``, ``t0``, ``edep``,
``valid``; padding rows zero), so the surrogate's compiled programs take it unchanged.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from . import fastmc as FM

DONOR_QUANTUM = 16384        # donors of a group's program: rounded up to this
NEW_TIER_MARGIN = 1.25       # a donor tier above the top one: the group's donors times this


def _round_up(n, step):
    return int(math.ceil(max(int(n), 1) / step) * step)


@dataclass
class Batch:
    """A batch's donors as the groups need them: per stream the global events (int64, draw order), their owners
    (microbunch of the batch, nondecreasing) and step counts, the per-stream donor offsets of each microbunch, and the
    steps per microbunch."""
    n: int
    gid: list
    owner: list
    edges: list
    steps_per_bunch: np.ndarray

    @property
    def n_steps(self):
        return int(self.steps_per_bunch.sum())

    @property
    def n_donors(self):
        return int(sum(len(g) for g in self.gid))


class DevicePools:
    """Pools ({stream: [fastmc.Pool]}) resident on the device, and the compiled overlay programs."""

    def __init__(self, pools, dtype=None, donor_quantum=DONOR_QUANTUM):
        import jax
        if not jax.config.jax_enable_x64:
            raise RuntimeError("devicemix needs jax_enable_x64 (64-bit step offsets)")
        if dtype is None:
            from mu2efastsim import precision
            dtype = precision.FLOAT
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError(f"dtype must be float32 or float64, not {self.dtype}")
        self.donor_quantum = int(donor_quantum)
        files = []
        for s in FM.STREAMS:
            if not pools.get(s):
                raise ValueError(f"no pool for stream {s}")
            files += pools[s]
        for p in files:
            if len(p.steps["bar"]) != int(p.first[-1]):
                raise ValueError(f"pool {p.name}: {len(p.steps['bar'])} steps, its offsets end at {int(p.first[-1])}")
        nev = np.array([p.nevents for p in files], np.int64)
        nst = np.array([int(p.first[-1]) for p in files], np.int64)
        fev = np.r_[0, np.cumsum(nev)]                   # global first event of each file
        fst = np.r_[0, np.cumsum(nst)]                   # global first step of each file
        per_stream = [sum(p.nevents for p in pools[s]) for s in FM.STREAMS]
        self.ebase = np.r_[0, np.cumsum(per_stream)].astype(np.int64)
        first = np.concatenate([np.asarray(p.first[:-1], np.int64) + fst[i] for i, p in enumerate(files)]
                               + [np.array([fst[-1]], np.int64)])
        self.count = np.diff(first).astype(np.int64)     # host: the rows of each group
        self.n_events, self.n_steps, self.n_files = int(fev[-1]), int(fst[-1]), len(files)

        def col(name, dt):
            v = np.concatenate([np.asarray(p.steps[name]) for p in files]) if files else np.zeros(0)
            v = np.asarray(v, dt)
            return v if len(v) else np.zeros(1, dt)      # gathers need one row (never valid when empty)
        host = dict(first=first, count=self.count.astype(np.int32), file_first=fev[:-1].astype(np.int64),
                    bar=col("bar", np.int32), t0=col("t0", self.dtype), edep=col("edep", self.dtype))
        self.bytes = int(sum(v.nbytes for v in host.values()))
        self._dev = jax.device_put(host)
        self.tiers = []                                  # donor tiers, ascending
        self._programs = {}
        self.stats = dict(groups=0, donors=0, compiles=0, compile_s=0.0, new_tiers=0, compile_log=[],
                          profile=dict(prep_s=0.0, put_s=0.0, run_s=0.0, put_bytes=0))

    # ---------------------------------------------------------------------------------------------------- host side
    def batch(self, n, mult, donors):
        """fastmc.draw_donors' multiplicities [n, 4] and donors (per stream) -> Batch."""
        mult = np.asarray(mult, np.int64)
        gid, owner, edges = [], [], []
        per = np.zeros(n, np.int64)
        for js in range(len(FM.STREAMS)):
            d = np.asarray(donors[js], np.int64)
            if len(d) != int(mult[:, js].sum()):
                raise ValueError(f"stream {FM.STREAMS[js]}: {len(d)} donors for {int(mult[:, js].sum())} draws")
            g = self.ebase[js] + d
            if len(g) and (d.min() < 0 or g.max() >= self.ebase[js + 1]):
                raise ValueError(f"stream {FM.STREAMS[js]}: donor outside its pool")
            o = np.repeat(np.arange(n), mult[:, js])
            per += np.bincount(o, weights=self.count[g], minlength=n).astype(np.int64)
            gid.append(g), owner.append(o), edges.append(np.r_[0, np.cumsum(mult[:, js])])
        return Batch(n, gid, owner, edges, per)

    def donor_tier(self, n):
        """The smallest donor tier holding n donors; above the top one a new tier of NEW_TIER_MARGIN x n."""
        for d in self.tiers:
            if d >= n:
                return d
        d = _round_up(n * NEW_TIER_MARGIN, self.donor_quantum)
        self.tiers = sorted({*self.tiers, d})
        self.stats["new_tiers"] += 1
        return d

    def rows(self, batch, b0, u):
        """The step rows of microbunches [b0, b0 + u) of a batch."""
        return int(batch.steps_per_bunch[b0:b0 + u].sum())

    def group_inputs(self, batch, b0, u):
        """Host arrays of a group's donors in stream order (each stream's in draw order), padded to a donor tier:
        global event (int32 where it fits), owner as the row of the group (int32), valid."""
        b1 = min(b0 + u, batch.n)
        g = np.concatenate([batch.gid[js][batch.edges[js][b0]:batch.edges[js][b1]] for js in range(len(batch.gid))])
        o = np.concatenate([batch.owner[js][batch.edges[js][b0]:batch.edges[js][b1]]
                            for js in range(len(batch.gid))])
        D = self.donor_tier(len(g))
        it = np.int32 if self.n_events < 2 ** 31 else np.int64
        gid = np.zeros(D, it)
        gid[:len(g)] = g
        own = np.zeros(D, np.int32)
        own[:len(o)] = o - b0
        valid = np.zeros(D, bool)
        valid[:len(g)] = True
        return dict(gid=gid, owner=own, valid=valid)

    # ---------------------------------------------------------------------------------------------------- device
    def _kernel(self, rows, u):
        import jax.numpy as jnp
        nf = self.n_files
        fdt = self.dtype

        def run(pool, d):
            gid = d["gid"].astype(jnp.int64)
            D = gid.shape[0]
            f = jnp.searchsorted(pool["file_first"], gid, side="right") - 1
            key = jnp.where(d["valid"], d["owner"].astype(jnp.int64) * nf + f, jnp.int64(u) * nf)
            o = jnp.argsort(key, stable=True)
            g, ow, v = gid[o], d["owner"][o], d["valid"][o]
            cnt = jnp.where(v, pool["count"][g].astype(jnp.int64), 0)
            incl = jnp.cumsum(cnt)
            r = jnp.arange(rows, dtype=jnp.int64)
            di = jnp.minimum(jnp.searchsorted(incl, r, side="right"), D - 1)
            mask = r < incl[-1]
            idx = jnp.where(mask, pool["first"][g[di]] + r - (incl[di] - cnt[di]), 0)
            zero = jnp.zeros((), fdt)
            return dict(event=jnp.where(mask, ow[di], 0).astype(jnp.int32),
                        bar=jnp.where(mask, pool["bar"][idx], 0).astype(jnp.int32),
                        t0=jnp.where(mask, pool["t0"][idx], zero), edep=jnp.where(mask, pool["edep"][idx], zero),
                        valid=mask), incl[-1]
        return run

    def program(self, rows, u, args):
        import jax
        key = (rows, u, args["gid"].shape[0], args["gid"].dtype)
        if key not in self._programs:
            t0 = time.perf_counter()
            fn = jax.jit(self._kernel(rows, u)).lower(self._dev, args).compile()
            dt = time.perf_counter() - t0
            self._programs[key] = fn
            self.stats["compiles"] += 1
            self.stats["compile_s"] += dt
            self.stats["compile_log"].append(dict(rows=rows, donors=int(args["gid"].shape[0]), compile_s=dt))
        return self._programs[key]

    def overlay(self, batch, b0, u, rows):
        """The device steps of microbunches [b0, b0 + u) of a batch padded to rows (DeviceSurrogate.pack's step dict
        on the device), and the compile seconds this call spent."""
        import jax
        prof = self.stats["profile"]
        c0 = self.stats["compile_s"]
        t0 = time.perf_counter()
        d = self.group_inputs(batch, b0, u)
        t1 = time.perf_counter()
        dd = jax.block_until_ready(jax.device_put(d))
        t2 = time.perf_counter()
        prof["prep_s"] += t1 - t0
        prof["put_s"] += t2 - t1
        prof["put_bytes"] += sum(int(v.nbytes) for v in d.values())
        fn = self.program(rows, u, dd)
        t3 = time.perf_counter()
        st, total = jax.block_until_ready(fn(self._dev, dd))
        prof["run_s"] += time.perf_counter() - t3
        want = self.rows(batch, b0, u)
        if int(total) != want:                  # the host's count sizes the tier: never cut a group
            raise RuntimeError(f"device overlay of microbunches from {b0}: {int(total)} steps, host counted {want}")
        self.stats["groups"] += 1
        self.stats["donors"] += int(d["valid"].sum())
        return st, self.stats["compile_s"] - c0
