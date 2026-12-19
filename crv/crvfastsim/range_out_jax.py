"""Device twin of the default kinetic-loss, substep and absorber-range rules."""
import jax
import jax.numpy as j
from jax import lax

from mu2efastsim import eloss as E, eloss_jax as ej, materials as M, muon_corrections as MUC
from mu2efastsim import transport as core_tr, transport_jax as core_tj
from . import eloss_transport_jax as sampling, transport as T
from mu2efastsim import precision as dprec

dprec.register(__name__)   # JAX creators/samplers here follow MU2EFS_DEVICE_FLOAT

jax.config.update("jax_enable_x64", True)


def table(mat):
    """Prepare the exact NumPy reference interpolation knots once, not per event: hep-simkernels
    transport.range_table(mat) as device arrays (created here, so they follow the device float); from the corrected
    dE/dx when muon_corrections.ON."""
    if not MUC.flag():
        return tuple(j.asarray(a) for a in core_tr.range_table(mat))
    MUC.require(core_tr.range_table, "the CRV range-out tables")
    return tuple(j.asarray(a) for a in core_tr.range_table(mat, corrections=True))


def range_loss(p, length, knots, normal=None):
    """hep-simkernels transport_jax.range_loss in this module's argument order (knots = table(mat); normal: standard
    normals that straggle the range)."""
    return core_tj.range_loss(*knots, p, length, normal)


def delta_rate(p, cut):
    """Mean delta electrons above cut per mm in polystyrene: hep-simkernels eloss_jax.delta_rate (muon mass; the
    radiative correction with muon_corrections.ON)."""
    return ej.delta_rate(M.POLYSTYRENE, p, cut, corrections=MUC.flag())


def delta_sum(key, p, length, cut):
    """Summed delta-electron energy above cut along length in polystyrene: hep-simkernels eloss_jax.delta_sum (Poisson
    count, then batched spin-1/2 rejection; no tail or count cap; the radiative factor with muon_corrections.ON)."""
    return ej.delta_sum(key, M.POLYSTYRENE, p, length, cut, corrections=MUC.flag())


def absorber_loss(key, mat, p, length, knots, straggling=True, corr=None):
    """corr: the absorber's mucorr_jax plan (muon dE/dx corrections, charge-blind) or None."""
    ka, kr = jax.random.split(key)
    naive = ej.dedx_restricted(mat, p, 1e9, corrections=corr) * length
    dl = sampling.sample_loss(ka, mat, p, length, 1e9, corrections=corr) if straggling else naive
    rl = range_loss(p, length, knots)
    tin = j.sqrt(p * p + E.MMU ** 2) - E.MMU
    dl *= rl / j.maximum(naive, dprec.TINY)
    normal = jax.random.normal(kr, p.shape, dprec.FLOAT)
    return j.where(rl > T.RANGE_NEAR * tin, range_loss(p, length, knots, normal), dl)


def bar_loss(keys, p, length, cut):
    """Entry draw plus ten running-momentum substeps when mean loss exceeds 10% of T."""
    from .transport_jax import p_after
    main, sub, delta = keys
    tin = j.sqrt(p * p + E.MMU ** 2) - E.MMU
    on = MUC.flag()   # muon dE/dx corrections (charge-blind)
    dep = sampling.sample_loss(main, M.POLYSTYRENE, p, length, cut, corrections=on)
    dk = delta_sum(jax.random.fold_in(delta, 0), p, length, cut)
    stops = dep + dk >= tin
    near = ej.dedx_restricted(M.POLYSTYRENE, p, 1e9, corrections=on) * length > T.SUBSTEP_FRACTION * tin
    ds = length / T.SUBSTEP_N
    def substeps():
        def body(k, state):
            total, deposited, plen, done = state
            go = near & ~done
            pc = j.maximum(p_after(p, total), 1.)
            step = j.where(go, ds, 0.)
            dl = sampling.sample_loss(jax.random.fold_in(sub, k), M.POLYSTYRENE, pc, step, cut, corrections=on)
            kd = dl + delta_sum(jax.random.fold_in(delta, k + 1), pc, step, cut)
            rest = tin - total
            out = go & (kd >= rest)
            frac = j.where(out, rest / j.maximum(kd, dprec.TINY), 1.)
            return (total + j.where(go, j.minimum(kd, rest), 0.), deposited + j.where(go, dl * frac, 0.),
                    j.where(out, (k + frac) * ds, plen), done | out)
        return lax.fori_loop(0, T.SUBSTEP_N, body, (j.zeros_like(p), j.zeros_like(p), length, j.zeros(p.shape, bool)))
    total, subdep, plen, done = lax.cond(j.any(near), substeps,
                                       lambda: (j.zeros_like(p), j.zeros_like(p), length, j.zeros(p.shape, bool)))
    dep, dk = j.where(near, subdep, dep), j.where(near, total - subdep, dk)
    stops = j.where(near, done, stops)
    length = j.where(near & done, plen, length)
    ordinary_stop = stops & ~(near & done)
    share = dep / j.maximum(dep + dk, dprec.TINY)
    dep = j.where(ordinary_stop, tin * share, dep)
    dk = j.where(ordinary_stop, tin * (1 - share), dk)
    stop_path = tin / ej.dedx_restricted(M.POLYSTYRENE, p, 1e9, corrections=on)
    length = j.where(ordinary_stop, j.minimum(length, stop_path), length)
    return dep, dk, length, stops


def make_kernel(dev, air_loss, absorber_straggling):
    from .crossings_jax import crossings, slab
    from .transport_jax import p_after
    ab, knots, ab_corr = dev.absorbers, dev.range_knots, getattr(dev, "absorber_plan", None)
    @dprec.jit
    def kernel(key, o, d, p, offset, active):
        bar, ti, to, valid, overflow = crossings(o, d, dev.lo, dev.hi, dev.capacity, active)
        valid &= active[:, None]
        path = to - ti
        air = ej.dedx_restricted(M.AIR, p, 1e9, corrections=MUC.flag())[:, None] * (
            ti + (0. if dev.stage == "C" else offset[:, None]))
        if dev.stage != "C" and not air_loss:
            air = j.zeros_like(ti)
        gap = j.zeros_like(ti)
        if ab is not None:
            ai, ao = slab(o, d, ab[0], ab[1])
            prev = j.concatenate((j.full((len(o), 1), -j.inf), to[:, :-1]), axis=1)
            def gap_one(a, b):
                return j.maximum(j.minimum(ao, b[:, None]) - j.maximum(ai, a[:, None]), 0.).sum(1)
            gap = jax.vmap(gap_one, in_axes=(1, 1), out_axes=1)(prev, ti)
        def step(state, inputs):
            carried, live = state
            k, b, a, ln, gl, ok = inputs
            pa = p_after(p, a + carried)
            if ab is not None:
                hit = live & ok & (pa > 1.) & (gl > 0.)
                dl = lax.cond(j.any(hit),
                              lambda: absorber_loss(jax.random.fold_in(key, 4*k), ab[2], j.maximum(pa, 1.),
                                                    j.where(hit, gl, 0.), knots, absorber_straggling, ab_corr),
                              lambda: j.zeros_like(pa))
                carried += j.where(hit, dl, 0.)
            ph = p_after(p, a + carried)
            go = live & ok & (ph > 1.)
            keys = tuple(jax.random.fold_in(key, 4*k+i) for i in (1, 2, 3))
            dep, dk, ln, stop = lax.cond(j.any(go),
                        lambda: bar_loss(keys, j.maximum(ph, 1.), j.where(go, ln, 0.), dev.cut[b]),
                        lambda: (j.zeros_like(ph), j.zeros_like(ph), ln, j.zeros(ph.shape, bool)))
            dep, dk = j.where(go, dep, 0.), j.where(go, dk, 0.)
            return (carried + dep + dk, live & (~ok | ((ph > 1.) & ~stop))), (ph, ln, dep, dk, go & (dep > 0))
        inputs = (j.arange(bar.shape[1]), bar.T, air.T, path.T, gap.T, valid.T)
        _, out = lax.scan(step, (j.zeros_like(p), j.ones(len(p), bool)), inputs)
        pin, path, dep, dk, keep = (a.T for a in out)
        vis = dep / (1 + M.POLYSTYRENE.birks_mm_per_MeV * dep / j.where(path > 0, path, 1.))
        return bar, ti, to, pin, path, dep + dk, vis, keep, overflow
    return kernel
