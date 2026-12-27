"""Opt-in JAX twin of the extracted straight-line CRV transport.

Physics follows transport.py: legacy or explicit range_out kinetic/substep/CSDA
rules, unsliced MSC momentum and generated-beta clock. RNG streams differ.
World preparation and table assembly are host operations; numeric batches remain
on the selected JAX device until the host tier-1b boundary.
"""
import time

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from jax import lax

from mu2efastsim import eloss, eloss_jax as ej, materials, muon_corrections as MUC, transport as ct, world as wm
from mu2efastsim import muradiative_jax as RJ
from mu2efastsim import transport_jax as HT, world_jax as WJ
from . import tables
from . import transport as nt
from .crossings_jax import crossings, slab
from . import eloss_transport_jax as sampling
from mu2efastsim import precision as dprec
from hepsimkernels import msc_jax as MJ

dprec.register(__name__)   # JAX creators/samplers here follow MU2EFS_DEVICE_FLOAT
RAD_FOLD = 0x52414401      # radiative stream of a world slab: fold_in(slab key, RAD_FOLD)
# float32 device: a step's kinetic energy at exit is the host's float64 sqrt(pin^2 + m^2) - m - loss of the device's
# float32 pin and loss. When the device ranged the muon out, loss is its own float32 kinetic energy at entry (the
# legacy kernel: within 3u E of the exact value, E = sqrt(pin^2 + m^2), u = 2**-24) or the range-out kernel's
# tin share + tin (1 - share), or the substeps' total (a further 4u tin at most), so the host residual is within
# 7u E of zero instead of exactly zero. Residuals below STOP_ULPS u E are ranged-out muons: p1 = 0 (float64: unchanged).
STOP_ULPS = 8

jax.config.update("jax_enable_x64", True)


# generic device kernels from hep-simkernels: |p| after a loss, the sliced slab loss (with this package's fast Urban
# sampler, eloss_transport_jax) and the convex-piece column
p_after = HT.p_after


def slab_loss(key, c, p, length, corr=None):
    """hep-simkernels transport_jax.slab_loss (core slab_loss slicing, stopping and mean-tail rules with fixed-shape
    lanes) drawing each slice with eloss_transport_jax.sample_loss. corr: the material's mucorr_jax plan (muon dE/dx
    corrections, charge-blind) or None."""
    if corr is None:
        return HT.slab_loss(key, c, p, length, sampling.sample_loss)
    MUC.require(HT.slab_loss, "the CRV world slabs", name="corr")
    return HT.slab_loss(key, c, p, length, sampling.sample_loss, corr=corr)


column = WJ.column   # (o, d, length, planes, mat, lo, hi, nmats): path length per material


def pack(pieces):
    ps = pieces if isinstance(pieces, wm.PieceSet) else wm.PieceSet(pieces)
    unknown = sorted(set(ps.mats) - materials.BY_NAME.keys())
    if unknown:
        raise ValueError(f"JAX transport requires explicit material constants: {unknown}")
    return (jnp.asarray(ps.P), jnp.asarray(ps.mat), jnp.asarray(ps.lo), jnp.asarray(ps.hi)), ps.mats


@dprec.jit
def scatter(key, o, d, p, y_plane, xx0, bh):
    """CRV default band-weighted Highland covariance and projection onto the plane (hepsimkernels.msc_jax.band_scatter
    with this module's normals: split(key) into the angle and displacement draws, in the device float)."""
    kt, ky = jax.random.split(key)
    zt = jax.random.normal(kt, (len(o), 2), dprec.FLOAT)
    zy = jax.random.normal(ky, (len(o), 2), dprec.FLOAT)
    return MJ.band_scatter(zt, zy, o, d, p, y_plane, xx0, bh)


ALIGN_BOX_MARGIN = 100.0   # mm: a moved geometry's muons are those of the reference's box grown by this (stage C)


class DeviceTransport:
    """Prepared immutable geometry/world constants; reuse for warm passes."""
    def __init__(self, geom, world=None, absorbers=None, tagger_bar=None, bar_cut=None,
                 stage="C", air_loss=True, absorber_straggling=True, batch_size=4096, capacity=64, range_out=False,
                 reference=None):
        """reference: the geometry of the world side (MSC plane, world bands, the near-CRV footprint) when ``geom``
        is a moved geometry (align.sampled); default geom. Rotated bars (geometry ``axes``) and, in stage C, bars
        moved above the reference plane are refused (the NumPy transport handles both)."""
        if getattr(geom, "axes", None) is not None:
            raise NotImplementedError("JAX transport: rotated bars (geometry axes) need the NumPy transport")
        if stage not in ("A", "C"):
            raise ValueError("JAX transport supports stages A and C only")
        if batch_size < 1 or capacity < 1:
            raise ValueError("batch_size and capacity must be positive")
        self.geom, self.stage, self.range_out = geom, stage, bool(range_out)
        if self.range_out and stage != "C":
            raise ValueError("device range_out supports stage C only")
        self.batch_size, self.capacity = batch_size, capacity
        self.reference = geom if reference is None else reference
        self.y = float(nt.msc_plane(self.reference))   # Python floats: weak-typed in the device kernels
        if reference is not None and stage == "C" and float((geom.center + geom.halflen)[:, 1].max()) > self.y:
            raise NotImplementedError("JAX transport: bars moved above the reference MSC plane need the NumPy "
                                      "transport (it extends the lines back above the plane)")
        if reference is not None:
            rlo, rhi = nt.G.bounds(reference)
            if (np.any((geom.center - geom.halflen).min(0) < rlo.min(0) - ALIGN_BOX_MARGIN)
                    or np.any((geom.center + geom.halflen).max(0) > rhi.max(0) + ALIGN_BOX_MARGIN)):
                raise ValueError(f"JAX transport: the moved bars leave the reference box grown by {ALIGN_BOX_MARGIN} mm")
        self.lo, self.hi = (jnp.asarray(a) for a in (geom.center - geom.halflen, geom.center + geom.halflen))
        # the footprint of the near-CRV cut (batch): the bars of the reference geometry
        self.foot_lo, self.foot_hi = ((self.lo, self.hi) if reference is None else
                                      (jnp.asarray(a) for a in nt.G.bounds(reference)))
        tag = np.arange(geom.nbars) >= nt.TAGGER_FIRST_BAR if tagger_bar is None else np.asarray(tagger_bar, bool)
        cut = np.where(tag, materials.POLYSTYRENE.cuts_e_MeV["tagger"], materials.POLYSTYRENE.cuts_e_MeV["crv"])
        self.cut = jnp.asarray(cut if bar_cut is None else bar_cut)
        self.bands = []
        self.edges = world.edges if isinstance(world, ct.BandedWorld) else nt.band_edges(self.y)
        if stage == "C":
            if world is None:
                raise ValueError("stage C requires a world (an empty list is allowed)")
            for k in range(len(self.edges) - 1):
                ps = world.band(k) if isinstance(world, ct.BandedWorld) else [
                    q for q in world if q[3][1] >= self.edges[k+1] and q[2][1] <= self.edges[k]]
                data, names = pack(ps)
                order = (world.mat_order[k] if hasattr(world, "mat_order") else
                         names if isinstance(ps, wm.PieceSet) else list(dict.fromkeys(q[0] for q in ps)))
                self.bands.append((data, names, order))
        self.absorbers = None
        if absorbers is not None:
            alo, ahi, mat = absorbers
            mat = materials.BY_NAME[mat] if isinstance(mat, str) else mat
            self.absorbers = (jnp.asarray(alo), jnp.asarray(ahi), ej.consts(mat))
            self.absorber_plan = MUC.plan(mat)   # muon dE/dx corrections of the absorber (None: off)
        self.range_knots = None
        if self.range_out:
            from . import range_out_jax as ro
            if absorbers is not None:
                self.range_knots = ro.table(mat)
            self.bar_kernel = ro.make_kernel(self, air_loss, absorber_straggling)
        else:
            self.bar_kernel = self._make_bar_kernel(air_loss, absorber_straggling)
        self.batch_kernel = dprec.jit(self.batch)

    def world(self, key, o, d, p, active):
        loss = jnp.zeros_like(p)
        length = jnp.maximum((o[:, 1] - self.y) / -jnp.where(d[:, 1] < 0, d[:, 1], -1.), 0.)
        bxx, bh = [], []
        for k, (data, names, order) in enumerate(self.bands):
            top, bot = (float(e) for e in self.edges[k:k+2])
            st = jnp.clip((o[:, 1] - top) / -jnp.where(d[:, 1] < 0, d[:, 1], -1.), 0., length)
            sb = jnp.clip((o[:, 1] - bot) / -jnp.where(d[:, 1] < 0, d[:, 1], -1.), 0., length)
            seg = jnp.where(active, sb - st, 0.)
            col = column(o + d * st[:, None], d, seg, *data, len(names))
            solid, xx = jnp.zeros_like(p), jnp.zeros_like(p)
            for j, name in enumerate(order):
                mat = materials.BY_NAME[name]
                c = col[:, names.index(name)]
                kj = jax.random.fold_in(key, k * 100 + j)
                pin = p_after(p, loss)
                dl = slab_loss(kj, ej.consts(mat), pin, c, MUC.plan(mat))
                dl = RJ.after_ionisation(jax.random.fold_in(kj, RAD_FOLD), RJ.table(mat), pin, c, dl)  # core default
                loss += jnp.where(c > 0., dl, 0.)
                solid += c
                xx += c / float(eloss.radiation_length_mm(mat))
            air = jnp.maximum(seg - solid, 0.)
            loss += ej.dedx_restricted(materials.AIR, jnp.maximum(p_after(p, loss), 1.), 1e9,
                                       **MUC.kw()) * air
            bxx.append(xx + air / float(eloss.radiation_length_mm(materials.AIR)))
            bh.append(length - .5 * (st + sb))
        alive = jnp.sqrt(p*p + eloss.MMU**2) - eloss.MMU - loss > .5
        return p_after(p, loss), alive, jnp.stack(bxx, 1), jnp.stack(bh, 1)

    def _make_bar_kernel(self, air_loss, absorber_straggling):
        lo, hi, cut, capacity, ab, stage = self.lo, self.hi, self.cut, self.capacity, self.absorbers, self.stage
        on, ab_corr = MUC.flag(), getattr(self, "absorber_plan", None)   # muon dE/dx corrections (charge-blind)
        @dprec.jit
        def kernel(key, o, d, p, offset, active):
            xs = crossings(o, d, lo, hi, capacity, active)
            bar, ti, to, valid, overflow = xs
            valid &= active[:, None]
            path = to - ti
            air = ej.dedx_restricted(materials.AIR, p, 1e9, **MUC.kw(on))[:, None] * (
                ti + (0. if stage == "C" else offset[:, None]))
            if stage != "C" and not air_loss:
                air = jnp.zeros_like(ti)
            gap = jnp.zeros_like(ti)
            if ab is not None:
                ai, ao = slab(o, d, ab[0], ab[1])
                prev = jnp.concatenate([jnp.full((len(o), 1), -jnp.inf), to[:, :-1]], 1)
                def gap_one(a, b):
                    return jnp.maximum(jnp.minimum(ao, b[:, None]) - jnp.maximum(ai, a[:, None]), 0.).sum(1)
                gap = jax.vmap(gap_one, in_axes=(1, 1), out_axes=1)(prev, ti)
            def step(state, inputs):
                carried, live = state
                k, b, a, ln, gl, ok = inputs
                pa = p_after(p, a + carried)
                if ab is not None:
                    hit = live & ok & (pa > 1.) & (gl > 0.)
                    dl = (lax.cond(jnp.any(hit),
                                   lambda: sampling.sample_loss(jax.random.fold_in(key, 2*k), ab[2], pa, gl, 1e9,
                                                                **MUC.kw(ab_corr)),
                                   lambda: jnp.zeros_like(pa))
                          if absorber_straggling else ej.dedx_restricted(ab[2], pa, 1e9, **MUC.kw(ab_corr)) * gl)
                    carried += jnp.where(hit, dl, 0.)
                ph = p_after(p, a + carried)
                go = live & ok & (ph > 1.)
                loss = lax.cond(jnp.any(go),
                                lambda: sampling.sample_loss(jax.random.fold_in(key, 2*k+1), materials.POLYSTYRENE,
                                                       ph, ln, cut[b], **MUC.kw(on)), lambda: jnp.zeros_like(ph))
                tk = jnp.sqrt(ph*ph + eloss.MMU**2) - eloss.MMU
                stops = loss >= tk
                ln = jnp.where(stops, jnp.minimum(ln, tk / ej.dedx_restricted(materials.POLYSTYRENE, ph, 1e9,
                                                                              **MUC.kw(on))), ln)
                loss = jnp.where(go, jnp.minimum(loss, tk), 0.)
                return (carried + loss, live & (~ok | ((ph > 1.) & ~stops))), (ph, ln, loss, go & (loss > 0))
            inputs = (jnp.arange(bar.shape[1]), bar.T, air.T, path.T, gap.T, valid.T)
            _, out = lax.scan(step, (jnp.zeros_like(p), jnp.ones(len(p), bool)), inputs)
            pin, path, loss, keep = (a.T for a in out)
            vis = loss / (1. + materials.POLYSTYRENE.birks_mm_per_MeV * loss / jnp.where(path > 0, path, 1.))
            return bar, ti, to, pin, path, loss, vis, keep, overflow
        return kernel

    def batch(self, key, o, d, p, active):
        offset = jnp.zeros_like(p)
        if self.stage == "C":
            length = (o[:, 1] - self.y) / -jnp.where(d[:, 1] < 0, d[:, 1], -1.)
            plane = o + d * length[:, None]
            near = (active & (d[:, 1] < 0) & (plane[:, 0] > self.foot_lo[:, 0].min() - nt.CRV_FOOTPRINT_MARGIN)
                    & (plane[:, 0] < self.foot_hi[:, 0].max() + nt.CRV_FOOTPRINT_MARGIN)
                    & (plane[:, 2] > self.foot_lo[:, 2].min() - nt.CRV_FOOTPRINT_MARGIN)
                    & (plane[:, 2] < self.foot_hi[:, 2].max() + nt.CRV_FOOTPRINT_MARGIN))
            pp, alive, xx, bh = self.world(jax.random.fold_in(key, 0), o, d, p, near)
            pm = jnp.maximum(jnp.sqrt(p * jnp.maximum(pp, 1.)), 1.)
            os, ds, ls = scatter(jax.random.fold_in(key, 1), o, d, pm, self.y, xx, bh)
            o, d, offset = jnp.where(near[:, None], os, o), jnp.where(near[:, None], ds, d), jnp.where(near, ls, 0.)
            p = jnp.where(near, jnp.where(alive, pp, 0.), p)
        result = self.bar_kernel(jax.random.fold_in(key, 2), o, d, p, offset, active)
        return o, d, offset, result


def transport(gen, geom, rng, *, stage="C", world=None, absorbers=None, tagger_bar=None, bar_cut=None,
              air_loss=True, all_muons=True, absorber_straggling=True, prepared=None, timers=None,
              batch_size=4096, capacity=64, range_out=None, reference=None, **unsupported):
    """Return ordinary CrvStep/particle frames at the host tier-1b boundary.

    Optional NumPy physics variants are rejected, never silently approximated.
    An explicit prepared DeviceTransport avoids geometry transfers between passes.
    reference: the nominal geometry of a moved geom (DeviceTransport); a prepared transport must have been built with
    the same one.
    """
    bad = [k for k, v in unsupported.items() if v is not None and v is not False]
    if bad:
        raise ValueError(f"JAX transport does not support: {bad}")
    a = time.perf_counter()
    effective_range = prepared.range_out if range_out is None and prepared is not None else bool(range_out)
    dev = prepared or DeviceTransport(geom, world, absorbers, tagger_bar, bar_cut, stage, air_loss,
                                      absorber_straggling, batch_size, capacity, range_out=effective_range,
                                      reference=reference)
    if dev.geom is not geom or dev.stage != stage or dev.range_out != effective_range:
        raise ValueError("prepared transport does not match the geometry/stage")
    if reference is not None and dev.reference is not reference:
        raise ValueError("prepared transport was built with another reference geometry")
    mu = nt.all_primary_muons(gen) if all_muons else tables.primary_muons(gen)
    mukey = mu.mukey.to_numpy() if all_muons else np.ones(len(mu), np.int64)
    mom = mu[["px", "py", "pz"]].to_numpy()
    p0 = np.linalg.norm(mom, axis=1)
    if not np.isfinite(p0).all() or (p0 <= 0).any():
        raise ValueError("JAX transport requires finite nonzero generated momentum")
    origins = mu[["x", "y", "z"]].to_numpy()
    if not np.isfinite(origins).all():
        raise ValueError("JAX transport requires finite origins")
    direction = mom / p0[:, None]
    key = jax.random.key(int(rng.integers(0, 2**32, dtype=np.uint64)))
    if timers is not None:
        timers["prepare_s"] = time.perf_counter() - a
    a = time.perf_counter()
    rows = []
    indices = np.arange(len(mu))
    if stage == "C":
        lo, hi = (geom.center-geom.halflen).min(0), (geom.center+geom.halflen).max(0)
        if dev.reference is not geom:   # the reference box (grown): the same muons, rows and draws in every geometry
            rlo, rhi = nt.G.bounds(dev.reference)
            lo, hi = rlo.min(0) - ALIGN_BOX_MARGIN, rhi.max(0) + ALIGN_BOX_MARGIN
        ti, to = nt.crossings.slab_crossings(origins, direction, lo[None], hi[None], backend="numpy")
        indices = np.flatnonzero(nt.near_crv(origins, direction, dev.reference, y_plane=dev.y)
                                 | (to[:, 0] > np.maximum(ti[:, 0], 0.)))
    for start in range(0, len(indices), dev.batch_size):
        selected = indices[start:start+dev.batch_size]
        n = len(selected)
        o = np.zeros((dev.batch_size, 3)); o[:n] = origins[selected]
        d = np.zeros_like(o); d[:, 1] = -1.; d[:n] = direction[selected]
        p = np.ones(dev.batch_size); p[:n] = p0[selected]
        out = dev.batch_kernel(jax.random.fold_in(key, start), jnp.asarray(o), jnp.asarray(d), jnp.asarray(p),
                        jnp.arange(dev.batch_size) < n)
        o, d, offset, result = dprec.host(jax.device_get(out))
        bar, ti, to, pin, path, loss, vis, keep, overflow = result
        if overflow:
            raise RuntimeError(f"JAX crossing capacity {dev.capacity} exceeded; increase capacity, no table published")
        it, rank = np.nonzero(keep)
        ix = (it, rank)
        rows.append((selected[it], bar[ix], ti[ix], to[ix], pin[ix], path[ix], loss[ix], vis[ix],
                     o[it], d[it], offset[it]))
    if rows:
        it, bar, ti, to, pin, path, loss, vis, o, d, offset = (np.concatenate([r[k] for r in rows]) for k in range(11))
    else:
        it = bar = np.zeros(0, np.int64)
        ti = to = pin = path = loss = vis = offset = np.zeros(0)
        o = d = np.zeros((0, 3))
    if timers is not None:
        timers["device_and_transfer_s"] = time.perf_counter() - a
    a = time.perf_counter()
    beta = p0[it] / np.sqrt(p0[it]**2 + eloss.MMU**2)
    t0 = mu.t.to_numpy()[it] + (ti + offset) / (beta * nt.C_MM_PER_NS)
    steps = pd.DataFrame({k: mu[k].to_numpy()[it] for k in tables.KEY})
    steps["nstep"] = np.bincount(it, minlength=len(mu))[it]
    steps["bar"], steps["sp"] = bar.astype(np.int64), mukey[it]
    steps["t0"], steps["t1"] = t0, t0 + path / (beta * nt.C_MM_PER_NS)
    pos0, pos1 = o + d * ti[:, None], o + d * to[:, None]
    for j, c in enumerate("xyz"):
        steps[f"{c}0"], steps[f"{c}1"], steps[f"p{c}0"] = pos0[:, j], pos1[:, j], d[:, j] * pin
    p1 = ct._p_after(pin, loss)
    if dprec.SINGLE:
        e = np.sqrt(pin ** 2 + eloss.MMU ** 2)
        p1 = np.where(e - eloss.MMU - loss <= STOP_ULPS * 2.0 ** -24 * e, 0., p1)
    steps["p1"] = p1
    steps["len"], steps["edep"] = path, vis
    parts = pd.DataFrame({k: mu[k].to_numpy() for k in tables.KEY})
    parts["key"], parts["parent"], parts["pdg"], parts["isprim"] = mukey, -1, mu.pdg.to_numpy(), 1
    if timers is not None:
        timers["table_assembly_s"] = time.perf_counter() - a
    return steps, parts
