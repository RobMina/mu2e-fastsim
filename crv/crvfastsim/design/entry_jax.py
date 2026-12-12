"""Device overburden transport for the design muon sample: the stage-C world loss and band-weighted Highland
scattering to the MSC plane of transport_jax.DeviceTransport (the extracted/KPP device chain), without the bar loop.

Materials without constants are transported as CONCRETE_MARS, the host world_loss rule (the device chain itself fails
closed on them); EntryTransport.substituted lists them. Host code pads the preselected muons into fixed-shape batches;
each batch runs as one jitted program in the device float (mu2efastsim.precision) and returns (origin, direction on the plane, |p| at the plane, survived?). RNG: threefry keys
folded by batch index, so a sample is reproducible for a fixed seed, batch size and runtime; not the host RNG stream.
run_many carries the batches of several runs (each with its own seed) through one vmapped program per group of
batches: the world steps are latency-bound, so the batches of a whole sample share them; each batch keeps run's key.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mu2efastsim import materials
from mu2efastsim import precision as dprec
from mu2efastsim import transport as core_tr

from .. import transport as TR
from .. import transport_jax as TJ

dprec.register(__name__)


def host_material_rule(world):
    """(world, substituted names): pieces of materials without constants renamed CONCRETE_MARS, as world_loss treats
    them; the world itself when every material is known."""
    banded = isinstance(world, core_tr.BandedWorld)
    pieces = world._pieces if banded else world
    unknown = sorted({q[0] for q in pieces} - materials.BY_NAME.keys())
    if not unknown:
        return world, []
    sub = [(materials.CONCRETE_MARS.name if q[0] in unknown else q[0],) + tuple(q[1:]) for q in pieces]
    return (TR.banded_world(sub, world.edges) if banded else sub), unknown


class EntryTransport:
    """World constants on the device (one DeviceTransport, stage C); reuse it for every gen chunk of a sample."""

    def __init__(self, geom, world, batch_size=4096, group=32):
        if batch_size < 1 or group < 1:
            raise ValueError("batch_size and group must be positive")
        world, self.substituted = host_material_rule(world)
        self.dev = TJ.DeviceTransport(geom, world, stage="C", batch_size=batch_size)
        self.y_plane, self.batch_size, self.group = self.dev.y, batch_size, group
        self.kernel = dprec.jit(self._batch)
        self._impl = jax.random.key_impl(jax.random.key(0))     # run's keys: jax.random.key(seed) (the default impl)
        self.kernel_many = dprec.jit(jax.vmap(self._batch_data))

    def _batch(self, key, o, d, p, active):
        pp, alive, xx, bh = self.dev.world(jax.random.fold_in(key, 0), o, d, p, active)
        pm = jnp.maximum(jnp.sqrt(p * jnp.maximum(pp, 1.)), 1.)
        o2, d2, _ = TJ.scatter(jax.random.fold_in(key, 1), o, d, pm, self.y_plane, xx, bh)
        return o2, d2, pp, alive & active

    def _batch_data(self, key_data, o, d, p, active):
        return self._batch(jax.random.wrap_key_data(key_data, impl=self._impl), o, d, p, active)

    def _lines(self, o, d, p):
        o, d, p = (np.asarray(a, np.float64) for a in (o, d, p))
        if len(p) and (not np.isfinite(o).all() or not np.isfinite(d).all() or (p <= 0).any() or (d[:, 1] >= 0).any()):
            raise ValueError("entry transport needs finite downward lines with positive momentum")
        return o, d, p

    def _pad(self, o, d, p, start, m):
        """Batch rows [start, start + m) padded to batch_size with a vertical line above the plane (inactive)."""
        b = self.batch_size
        ob = np.zeros((b, 3)); ob[:, 1] = self.y_plane + 1.0; ob[:m] = o[start:start + m]
        db = np.zeros((b, 3)); db[:, 1] = -1.0; db[:m] = d[start:start + m]
        pb = np.full(b, 1000.0); pb[:m] = p[start:start + m]
        return ob, db, pb

    def run(self, o, d, p, seed):
        """(origin [n, 3] on the plane, direction [n, 3], p [n] at the plane, alive [n]) for downward lines o + s d."""
        o, d, p = self._lines(o, d, p)
        n = len(p)
        key = jax.random.key(int(seed) & 0xffffffff)
        out = [np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n), np.zeros(n, bool)]
        b = self.batch_size
        for i, start in enumerate(range(0, n, b)):
            m = min(b, n - start)
            ob, db, pb = self._pad(o, d, p, start, m)
            res = dprec.host(jax.device_get(self.kernel(jax.random.fold_in(key, i), jnp.asarray(ob), jnp.asarray(db),
                                                        jnp.asarray(pb), jnp.arange(b) < m)))
            for k in range(4):
                out[k][start:start + m] = res[k][:m]
        return tuple(out)

    def run_many(self, jobs):
        """[run(o, d, p, seed) for (o, d, p, seed) in jobs], the same rows: every job's batches, keyed as run keys them
        (seed, batch index), go through one vmapped program per group of `group` batches (a short last group is padded
        with inactive batches, so one program shape serves every call)."""
        b, g = self.batch_size, self.group
        outs, items = [], []      # items: (job, start, m, key data, padded batch)
        for j, (o, d, p, seed) in enumerate(jobs):
            o, d, p = self._lines(o, d, p)
            n = len(p)
            outs.append([np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n), np.zeros(n, bool)])
            key = jax.random.key(int(seed) & 0xffffffff)
            for i, start in enumerate(range(0, n, b)):
                m = min(b, n - start)
                items.append((j, start, m, np.asarray(jax.random.key_data(jax.random.fold_in(key, i))),
                              self._pad(o, d, p, start, m)))
        for first in range(0, len(items), g):
            part = items[first:first + g]
            pad = g - len(part)
            kd = np.stack([it[3] for it in part] + [part[0][3]] * pad)
            ob, db, pb = (np.stack([it[4][q] for it in part] + [part[0][4][q]] * pad) for q in range(3))
            act = np.zeros((g, b), bool)
            for r, it in enumerate(part):
                act[r, :it[2]] = True
            res = dprec.host(jax.device_get(self.kernel_many(jnp.asarray(kd), jnp.asarray(ob), jnp.asarray(db),
                                                             jnp.asarray(pb), jnp.asarray(act))))
            for r, (j, start, m, _, _) in enumerate(part):
                for k in range(4):
                    outs[j][k][start:start + m] = res[k][r, :m]
        return [tuple(x) for x in outs]
