"""Batched muon transport from the DS entrance to the stopping target and beyond, in JAX (CPU or GPU).

Each muon is a lane; all lanes take fixed RK4 steps of `ds` mm in the field map (Lorentz force on the unit direction,
du/ds = (0.2998 q / p) u x B, B in T, p in MeV/c) until they stop, decay, leave the region or hit the step cap.
Materials are thin layers crossed between two steps:
  * target foils: planes z = foil_z with an annulus [rin, rout]; path 2 ht / |u_z| split in slices, each with a
    G4 Urban sampled loss (mu2efastsim.eloss_jax) at the slice momentum, then a Highland kick in two planes;
    a muon whose kinetic energy drops below T_STOP stops in that foil;
  * IPA: cylinder r = ipa_r for z in [ipa_z0, ipa_z1], same treatment with its wall thickness;
  * TSdA and the outer proton absorber are perfect absorbers (5 cm and 2 cm of polyethylene);
  * decay in flight: proper lifetime sampled at the start (memoryless), proper time accumulated per step.
The layer runs on the crossing lanes only, gathered into a bucket (Params.layer_fraction); a crossing lane beyond it
waits a step. Every particle draws its layer random numbers from its own key and step count (State.key, nstep), so the
lane layout (buckets, compaction, waits) does not change them.
Fate codes: see FATES.
"""
from functools import partial
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from hepsimkernels import ehelix_jax as HJ, msc_jax as MJ
from hepsimkernels.device import lanes
from hepsimkernels.device.shapes import bucket
from mu2efastsim import eloss, eloss_jax, muon_corrections as MUC

from . import fieldmap, geometry

jax.config.update("jax_enable_x64", True)

C_MM_NS = 299.792458
K_LORENTZ = 0.299792458      # (MeV/c) / (T mm)
TAU_MU = 2196.9811           # ns
T_STOP = 0.1                 # MeV: below this kinetic energy the muon is stopped where it is
FATES = {0: "alive", 1: "stop_foil", 2: "stop_ipa", 3: "absorbed_tsda", 4: "absorbed_opa", 5: "decay",
         6: "downstream", 7: "upstream", 8: "wall", 9: "step_cap"}


DS_STEP_MM = 5.0         # the DS step (Params.ds) of the W1 chain and of beamfastsim run/point off a CPU
DS_STEP_CPU_MM = 10.0    # beamfastsim run/point (B3) on a CPU device: approximation ds_step, level platform


def b3_ds_step(platform=None, geom=None):
    """The DS step [mm] of beamfastsim run/point when --ds is not given (approximation ds_step, default level
    platform): DS_STEP_CPU_MM on a CPU device, DS_STEP_MM otherwise. platform: a JAX platform name (default: that of
    the first device). geom: the DS geometry; a stopping target with a foil gap below DS_STEP_CPU_MM (the stepper
    takes at most one foil plane per step) keeps DS_STEP_MM."""
    if platform is None:
        platform = jax.devices()[0].platform
    if platform != "cpu":
        return DS_STEP_MM
    if geom is not None:
        z = np.asarray(geom.foil_z, float)
        if z.size > 1 and np.min(np.diff(z)) < DS_STEP_CPU_MM:
            return DS_STEP_MM
    return DS_STEP_CPU_MM


DS_LONG_CPU_MM = 20.0    # beamfastsim run/point (B3) on a CPU device: approximation ds_long_step, level platform


def b3_ds_long(platform=None):
    """The DS vacuum step [mm] of beamfastsim run/point when --ds-long is not given (approximation ds_long_step,
    default level platform): DS_LONG_CPU_MM on a CPU device, 0 (off: every step Params.ds) otherwise. platform: a JAX
    platform name (default: that of the first device)."""
    if platform is None:
        platform = jax.devices()[0].platform
    return DS_LONG_CPU_MM if platform == "cpu" else 0.0


class Params(NamedTuple):
    ds: float = DS_STEP_MM      # step [mm]
    n_slices: int = 4           # energy-loss slices per layer crossing
    tcut: float = 1.0           # delta-ray production threshold [MeV] (restricted loss; G4 Al cut is ~0.6 MeV)
    max_steps: int = 3000
    z_up: float = 4100.0        # leaves upstream below this z
    r_wall: float = 950.0       # DS inner cryostat radius [mm]
    msc: bool = True
    decay: bool = True
    # The foil / IPA layer (energy-loss slices, scattering) runs only on the lanes crossing one in this step, gathered
    # into a bucket of layer_fraction of the lanes (at least layer_floor). A crossing lane beyond the bucket waits:
    # it repeats the same step next iteration. Each particle draws from its own key (State.key, State.nstep), so the
    # bucket and the waits change no particle's random numbers or results. layer_fraction 0 (or a bucket that would
    # hold every lane) runs the layer on every lane whenever any lane crosses.
    layer_fraction: float = 0.125
    layer_floor: int = 256
    # Approximation ds_long_step, off by default (0): in vacuum far from everything the stepper tests, a lane steps
    # ds_long instead of ds. Every point of a step of arc length L is within L of its start, so the long step is taken
    # only when no foil plane, the IPA wall, the TSdA and OPA regions and the exit surfaces lie within L of the start
    # point: no crossing, absorber or exit is stepped over. L is also capped at ds_long_turn radians of the local
    # gyration (RK4 chord accuracy) and at the flight left before the sampled decay (a decay ends a step at most ds
    # late, as with ds steps). What changes is the RK4 integration over the longer vacuum steps.
    ds_long: float = 0.0
    ds_long_turn: float = 0.25


class State(NamedTuple):
    x: object       # (N, 3) mm
    u: object       # (N, 3) unit direction
    p: object       # (N,) MeV/c
    t: object       # (N,) ns
    tau: object     # (N,) proper time so far, ns
    tau_max: object  # (N,) sampled proper lifetime
    q: object       # (N,) charge
    fate: object    # (N,) int
    foil: object    # (N,) int: foil of the stop, -1 otherwise
    nfoil: object   # (N,) int: foil crossings
    key: object     # (N, 2) uint32: the particle's own random key (lane_keys)
    nstep: object   # (N,) int: steps taken; the layer's random numbers come from fold_in(key, nstep)


LANE_KEY_TAG = 0x1A7E
TAU_KEY_TAG = 0x7A0D     # the decay proper time's root (initial_state), apart from the lane keys'


def lane_keys(key, pid):
    """Per-particle random keys: fold_in(fold_in(key, LANE_KEY_TAG), particle id). A particle's draws then depend on
    its id and its step count only, not on its lane, its bucket or the steps it waited."""
    root = jax.random.fold_in(key, LANE_KEY_TAG)
    return jax.vmap(lambda i: jax.random.fold_in(root, i))(jnp.asarray(pid, jnp.uint32))


def _layer_keyed(keys, mat_c, x0_mm, p, u, length, active, prm, corr=None, mat_i=None, q=None):
    """_layer with one key per lane (vmapped over lanes): each lane's losses and kick come from its own key. corr: the
    muon dE/dx correction table of the layer materials with its device arrays, (muon_corrections.table,
    muon_corrections.table_device), with each lane's material index mat_i and charge q, or None (no corrections)."""
    if corr is None:
        def one(k, c, x0, p1, u1, l1, a1):
            pn, un, s = _layer(k, eloss_jax.MatConsts(*(f[None] for f in c)), x0[None], p1[None], u1[None], l1[None],
                               a1[None], prm)
            return pn[0], un[0], s[0]
        return jax.vmap(one)(keys, mat_c, x0_mm, p, u, length, active)

    tab, dev = corr

    def one_corr(k, c, x0, p1, u1, l1, a1, i1, q1):
        pn, un, s = _layer_table(k, eloss_jax.MatConsts(*(f[None] for f in c)), x0[None], p1[None], u1[None],
                                 l1[None], a1[None], prm, tab, dev, i1[None], q1[None])
        return pn[0], un[0], s[0]
    return jax.vmap(one_corr)(keys, mat_c, x0_mm, p, u, length, active, mat_i, q)


def _layer_table(key, c, x0_mm, p, u, length, active, prm, tab, dev, idx, charge):
    """_layer with the muon dE/dx corrections from the tabulated bracket (muon_corrections.table at prm.tcut, material
    index idx, charge in units of e): hepsimkernels msc_jax.thin_layer step for step (the same keys, slices, Urban
    sampler and Highland kick), with each slice's mean loss muon_corrections.corrected_dedx of the plain restricted
    one, where thin_layer(corrections=) evaluates mucorr_jax's analytic bracket per lane."""
    mass = eloss.MMU
    kl, km = jax.random.split(key)
    c = eloss_jax.MatConsts(*(jnp.asarray(v, p.dtype) for v in c))
    length = jnp.asarray(length, p.dtype)
    x0_mm = jnp.asarray(x0_mm, p.dtype)
    dl = length / prm.n_slices
    m = jnp.asarray(mass, p.dtype)
    tcut = jnp.asarray(prm.tcut, p.dtype)
    q = jnp.asarray(charge, p.dtype)
    pk = p
    for s in range(prm.n_slices):
        mean = MUC.corrected_dedx(eloss_jax._dedx(c, pk, tcut, m), c, pk, m, tab, idx, q, dev) * dl
        loss = eloss_jax._sample(jax.random.fold_in(kl, s), c, pk, dl, tcut, m, mean=mean)
        tk = jnp.maximum(jnp.sqrt(pk * pk + mass ** 2) - mass - loss, 0.0)
        pk = jnp.sqrt(tk * (tk + 2 * mass))
    stopped = active & (jnp.sqrt(pk * pk + mass ** 2) - mass < T_STOP)
    p_new = jnp.where(active, pk, p)
    if prm.msc:
        pm = jnp.sqrt(jnp.maximum(p * p_new, 1.0))
        beta = pm / jnp.sqrt(pm * pm + mass ** 2)
        xx = jnp.maximum(jnp.minimum(length, 1e6) / x0_mm, 1e-12)
        th0 = 13.6 / (beta * pm) * jnp.sqrt(xx) * (1 + 0.038 * jnp.log(xx / beta ** 2))
        g = jax.random.normal(km, (p.shape[0], 2), p.dtype) * th0[:, None]
        e1, e2 = MJ._orthonormal(u)
        un = u + g[:, :1] * e1 + g[:, 1:] * e2
        un = un / jnp.linalg.norm(un, axis=1, keepdims=True)
        u = jnp.where((active & ~stopped)[:, None], un, u)
    return p_new, u, stopped


def _layer(key, mat_c, x0_mm, p, u, length, active, prm, corrections=None, charge=None):
    """Energy loss in slices and one Highland kick for lanes crossing a layer of `length` mm (hepsimkernels
    msc_jax.thin_layer); returns (p, u, stopped). corrections, charge: the muon dE/dx corrections (thin_layer)."""
    if corrections is None:
        return MJ.thin_layer(key, mat_c, x0_mm, p, u, length, active, prm.n_slices, prm.tcut, prm.msc, eloss.MMU,
                             T_STOP)
    return MJ.thin_layer(key, mat_c, x0_mm, p, u, length, active, prm.n_slices, prm.tcut, prm.msc, eloss.MMU, T_STOP,
                         corrections=corrections, charge=charge)


_CACHE = {}


ITERATION_FACTOR = 2   # stepper iterations allowed per max_steps: room for the waits of a full layer bucket


def iteration_budget(prm):
    """Stepper iterations a run may take: the step cap is per particle (State.nstep), so a lane that waited still
    gets its max_steps steps."""
    return ITERATION_FACTOR * prm.max_steps


def layer_bucket(n, prm):
    """Lanes of the gathered layer bucket for a step over n lanes (n when the layer runs on every lane)."""
    if prm.layer_fraction <= 0:
        return n
    return min(n, max(int(prm.layer_floor), int(np.ceil(n * prm.layer_fraction))))


def make_stepper(fm, geom, prm, chunk=None):
    """Return a jitted function (key, State) -> (State, steps) that runs at most `chunk` steps (default max_steps).

    Lanes that are done keep their state; call repeatedly (with compaction, see transport_all) to finish. The field
    map is a traced argument (not a compile-time constant) and the jitted core is cached per (geom, prm, chunk) and
    x64 setting.
    """
    geometry.validate_foils(geom, prm.ds)
    ck = (id(geom), prm, chunk, bool(jax.config.jax_enable_x64), MUC.flag())   # dtype (jax.enable_x64), corrections
    if ck not in _CACHE:
        _CACHE[ck] = _build(geom, prm, chunk)
    core = _CACHE[ck]
    return lambda key, st: core(fm, key, st)


def _build(geom, prm, chunk):
    al = eloss_jax.consts(geometry.STOPPING_TARGET_AL)
    pe = eloss_jax.consts(geometry.IPA_PE)
    x0_al = eloss.radiation_length_mm(geometry.STOPPING_TARGET_AL)
    x0_pe = eloss.radiation_length_mm(geometry.IPA_PE)
    # muon dE/dx corrections (None when off): the table at the delta cut, material index 0 Al, 1 PE
    tab = MUC.table([geometry.STOPPING_TARGET_AL, geometry.IPA_PE], eloss.MMU, cut=prm.tcut)
    corr = None if tab is None else (tab, MUC.table_device(tab, jnp.float64 if jax.config.jax_enable_x64
                                                           else jnp.float32))
    fz = jnp.asarray(geom.foil_z)
    frin, frout, fht = jnp.asarray(geom.foil_rin), jnp.asarray(geom.foil_rout), jnp.asarray(geom.foil_ht)
    h = prm.ds
    nmax = chunk or iteration_budget(prm)

    def long_step(fm, st, alive, kq):
        """Per-lane step length: ds_long where nothing the step tests lies within it of the start, else ds."""
        L = prm.ds_long
        x0 = st.x
        z, r = x0[:, 2], jnp.hypot(x0[:, 0] - geom.axis_x, x0[:, 1])
        clear = jnp.all(jnp.abs(z[:, None] - fz[None, :]) > L, axis=1)
        clear &= (jnp.abs(r - geom.ipa_r) > L + geom.ipa_t) | (z < geom.ipa_z0 - L) | (z > geom.ipa_z1 + L)
        clear &= (jnp.abs(z - geom.tsda_z) > geom.tsda_hl + L) | (r < geom.tsda_rin - L) | (r > geom.tsda_rout + L)
        clear &= (z < geom.opa_z0 - L) | (z > geom.opa_z1 + L) | (r < geom.opa_rin - L)
        clear &= (z > prm.z_up + L) & (z < geom.ipa_z1 - L) & (r < prm.r_wall - L)
        bmag = jnp.linalg.norm(fieldmap.field(fm, x0), axis=1)
        turn = prm.ds_long_turn / jnp.maximum(jnp.abs(kq) * bmag, 1e-30)      # ds_long_turn x gyroradius
        to_decay = jnp.maximum(st.tau_max - st.tau, 0.0) * st.p * C_MM_NS / eloss.MMU if prm.decay else jnp.inf
        hl = jnp.minimum(jnp.minimum(L, turn), to_decay)
        return jnp.where(alive & clear & (hl > h), hl, h).astype(x0.dtype)

    def step(carry):
        fm, key, st, i = carry
        alive = st.fate == 0
        kq = K_LORENTZ * st.q / jnp.maximum(st.p, 1e-3)
        hs = long_step(fm, st, alive, kq) if prm.ds_long > h else jnp.full(st.p.shape, h, st.x.dtype)
        xn, un, _ = HJ.rk4(partial(fieldmap.field, fm), st.x, st.u, kq, hs)
        xn = jnp.where(alive[:, None], xn, st.x)
        un = jnp.where(alive[:, None], un, st.u)
        z0, z1 = st.x[:, 2], xn[:, 2]
        # foil crossing: first foil plane between z0 and z1 (spacing >> step, so at most one)
        crossed = ((fz[None, :] > z0[:, None]) & (fz[None, :] <= z1[:, None])) | \
                  ((fz[None, :] < z0[:, None]) & (fz[None, :] >= z1[:, None]))
        k = jnp.argmax(crossed, axis=1).astype(jnp.int32)
        anyc = alive & jnp.any(crossed, axis=1)
        frac = jnp.where(anyc, (fz[k] - z0) / jnp.where(z1 != z0, z1 - z0, 1.0), 0.0)
        xc = st.x + frac[:, None] * (xn - st.x)
        rc = jnp.hypot(xc[:, 0] - geom.axis_x, xc[:, 1])
        hit = anyc & (rc >= frin[k]) & (rc <= frout[k])
        uz = jnp.maximum(jnp.abs(un[:, 2]), 0.02)
        # IPA: radial crossing of r = ipa_r inside its z range (exclusive with a foil hit in the same step)
        r0 = jnp.hypot(st.x[:, 0] - geom.axis_x, st.x[:, 1])
        r1 = jnp.hypot(xn[:, 0] - geom.axis_x, xn[:, 1])
        zin = (z1 >= geom.ipa_z0) & (z1 <= geom.ipa_z1)
        ipa = alive & ~hit & zin & ((r0 - geom.ipa_r) * (r1 - geom.ipa_r) < 0)
        ur = jnp.abs(((xn[:, 0] - geom.axis_x) * un[:, 0] + xn[:, 1] * un[:, 1]) / jnp.maximum(r1, 1e-6))
        # one merged layer per step: per-lane material, X0 and path length
        mc = eloss_jax.MatConsts(*(jnp.where(ipa, b, a) for a, b in zip(al, pe)))
        x0 = jnp.where(ipa, x0_pe, x0_al)
        length = jnp.where(ipa, geom.ipa_t / jnp.maximum(ur, 0.02), 2 * fht[k] / uz)
        act = hit | ipa
        n = act.shape[0]
        kb = layer_bucket(n, prm)
        if kb >= n:
            lk = jax.vmap(jax.random.fold_in)(st.key, st.nstep)     # each particle's key for this step of its own
            p2, u2, stop_l = lax.cond(jnp.any(act),
                                      lambda: _layer_keyed(lk, mc, x0, st.p, un, length, act, prm, corr,
                                                           ipa.astype(jnp.int32), st.q),
                                      lambda: (st.p, un, jnp.zeros_like(act)))
            wait = jnp.zeros_like(act)
        else:
            # the bucket serves the crossing lanes from a rotating start, so no lane waits behind the same others
            sh = (i * 40503) % n
            i0 = jnp.nonzero(jnp.roll(act, -sh), size=kb, fill_value=n)[0]
            idx = jnp.where(i0 < n, (i0 + sh) % n, n)
            j = jnp.minimum(idx, n - 1)
            aj = act[j] & (idx < n)
            lk = jax.vmap(jax.random.fold_in)(st.key[j], st.nstep[j])
            pj, uj, sj = lax.cond(jnp.any(aj),
                                  lambda: _layer_keyed(lk, eloss_jax.MatConsts(*(a[j] for a in mc)), x0[j],
                                                       st.p[j], un[j], length[j], aj, prm, corr,
                                                       ipa[j].astype(jnp.int32), st.q[j]),
                                  lambda: (st.p[j], un[j], jnp.zeros_like(aj)))
            p2 = st.p.at[idx].set(pj, mode="drop")
            u2 = un.at[idx].set(uj, mode="drop")
            stop_l = jnp.zeros_like(act).at[idx].set(sj, mode="drop")
            wait = act & ~jnp.zeros_like(act).at[idx].set(True, mode="drop")
            # a waiting lane keeps its state and repeats this step (the same RK4 chord and crossing) next iteration
            alive = alive & ~wait
            hit, ipa = hit & ~wait, ipa & ~wait
            xn = jnp.where(wait[:, None], st.x, xn)
            u2 = jnp.where(wait[:, None], st.u, u2)
            z1 = jnp.where(wait, z0, z1)
            r1 = jnp.where(wait, r0, r1)
        # Thin-plane foil stops use the crossing fraction for both position and pre-step flight time.
        e = jnp.sqrt(st.p ** 2 + eloss.MMU ** 2)
        flight = hs * jnp.where(stop_l & hit, frac, 1.0)
        dt = jnp.where(alive, flight * e / (jnp.maximum(st.p, 1e-3) * C_MM_NS), 0.0)
        tau = st.tau + dt * eloss.MMU / e
        # fates, in priority order
        fate = st.fate
        fate = jnp.where(alive & stop_l & hit, jnp.int32(1), fate)
        fate = jnp.where((fate == 0) & alive & stop_l & ipa, 2, fate)
        in_tsda = (jnp.abs(z1 - geom.tsda_z) < geom.tsda_hl) & (r1 > geom.tsda_rin) & (r1 < geom.tsda_rout)
        fate = jnp.where((fate == 0) & alive & in_tsda, 3, fate)
        in_opa = (z1 > geom.opa_z0) & (z1 < geom.opa_z1) & (r1 > geom.opa_rin)
        fate = jnp.where((fate == 0) & alive & in_opa, 4, fate)
        if prm.decay:
            fate = jnp.where((fate == 0) & alive & (tau > st.tau_max), 5, fate)
        fate = jnp.where((fate == 0) & alive & (z1 > geom.ipa_z1), 6, fate)
        fate = jnp.where((fate == 0) & alive & (z1 < prm.z_up), 7, fate)
        fate = jnp.where((fate == 0) & alive & (r1 > prm.r_wall), 8, fate)
        xn = jnp.where((alive & (fate == 1))[:, None], xc, xn)
        foil = jnp.where(alive & (fate == 1), k, st.foil)
        nstep = st.nstep + alive.astype(jnp.int32)
        fate = jnp.where((fate == 0) & alive & (nstep >= prm.max_steps), 9, fate)   # the per-particle step cap
        st = State(xn, u2, p2, st.t + dt, tau, st.tau_max, st.q, fate, foil, st.nfoil + hit.astype(jnp.int32), st.key,
                   nstep)
        return fm, key, st, i + 1

    def cond(carry):
        _, _, st, i = carry
        return (i < nmax) & jnp.any(st.fate == 0)

    @jax.jit
    def run(fm, key, st):
        _, key, st, n = lax.while_loop(cond, step, (fm, key, st, jnp.int32(0)))
        return st, n

    return run


def transport_all(fm, geom, prm, key, st, chunk=200, min_bucket=256):
    """Run to completion in chunks of `chunk` steps, compacting live lanes between chunks (padded to powers of 2
    so only a few shapes compile). Returns the final State (numpy) and the total number of lane-steps executed."""
    for name, value in (("chunk", chunk), ("max_steps", prm.max_steps), ("min_bucket", min_bucket)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    final = {f: np.array(getattr(st, f)) for f in State._fields}
    idx = np.arange(len(final["p"]))
    cur = st
    done_steps, lane_steps, it = 0, 0, 0
    budget = iteration_budget(prm)
    while len(idx) and done_steps < budget:
        run = make_stepper(fm, geom, prm, chunk=min(chunk, budget - done_steps))
        cur, n = run(jax.random.fold_in(key, it), cur)
        n = int(n)
        lane_steps += n * len(idx)
        done_steps += n
        it += 1
        host = {f: np.asarray(getattr(cur, f)) for f in State._fields}
        real = idx >= 0
        for f in State._fields:
            final[f][idx[real]] = host[f][real]
        live = real & (host["fate"] == 0)
        idx = idx[live]
        if not len(idx):
            break
        m = max(min_bucket, 1 << int(np.ceil(np.log2(len(idx)))))
        pad = m - len(idx)
        sel = np.concatenate([np.flatnonzero(live), np.full(pad, np.flatnonzero(live)[0])])
        cur = State(*(jnp.asarray(host[f][sel]) for f in State._fields))
        cur = cur._replace(fate=cur.fate.at[len(idx):].set(9))       # padding lanes are inert
        idx = np.concatenate([idx, np.full(pad, -1)])
    final["fate"] = np.where(final["fate"] == 0, 9, final["fate"])
    return State(**final), lane_steps


def _alive(st):
    return st.fate == 0


def _inert(st, pad):
    return st._replace(fate=jnp.where(pad, 9, st.fate))


def transport_resident(fm, geom, prm, key, st, chunk=200, min_bucket=256, pool=None):
    """transport_all with the lanes resident on the device: hepsimkernels.device.lanes.run_resident runs the same
    jitted stepper in chunks of `chunk` steps and compacts the live lanes into power-of-two buckets of at least
    min_bucket on the device, so only the live count crosses to the host (no state round trip, no host compaction).
    Per-lane physics, the random numbers (each particle's own key and step count), the per-particle step cap and the
    lane-step count are those of transport_all. Runs in the caller's x64
    setting: under jax.enable_x64(False) the state, the map and the arithmetic are float32. Returns (final State,
    lane-steps run).

    pool: lanes in flight (default: every input at once). With a pool smaller than the inputs, finished lanes are
    refilled from the next inputs after each chunk, so the slow-lane tail is paid once per call rather than the
    whole bucket running until its slowest lane; each particle still has its own step cap. The iteration budget
    (iteration_budget) then bounds the call as a whole: as many chunks as the inputs would need at the full budget
    each, after which lanes still live end inert (fate 9). Without a pool every lane also ends after
    iteration_budget iterations of its bucket; with one a lane is bounded by its own step cap and the call's limit,
    so a particle that waits in the layer bucket for longer than its budget can end differently (rare: a wait needs
    more crossing lanes than the bucket holds, step after step)."""
    for name, value in (("chunk", chunk), ("max_steps", prm.max_steps), ("min_bucket", min_bucket)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    n = st.fate.shape[0]
    if pool is not None:
        if isinstance(pool, (bool, np.bool_)) or not isinstance(pool, (int, np.integer)) or pool <= 0:
            raise ValueError("pool must be a positive integer")
        pool = None if pool >= n else int(pool)
    budget = iteration_budget(prm)
    chunk = min(chunk, budget)
    full, rem = divmod(budget, chunk)
    step = make_stepper(fm, geom, prm, chunk=chunk)
    runs = []                                   # (steps run, lanes) per chunk, as device scalars until the end

    def run_chunk(k, s):
        out, n = step(k, s)
        runs.append((n, s.fate.shape[0]))
        return out

    if pool is not None:
        # while inputs remain, each of the pool's lanes either finishes its particle or advances it a full chunk in
        # every chunk; a particle has at most `per` chunks of budget: n (per + 1) / pool chunks, plus one budget for
        # the drain
        per = -(-budget // chunk)
        out, _ = lanes.run_resident(run_chunk, st, _alive, _inert, key, max_chunks=-(-n * (per + 1) // pool) + per + 1,
                                    min_bucket=min_bucket, pool=pool, strict=False)
        lane_steps = sum(int(k) * m for k, m in runs)
        return out._replace(fate=jnp.where(out.fate == 0, 9, out.fate)), lane_steps
    out, _ = lanes.run_resident(run_chunk, st, _alive, _inert, key, max_chunks=full, min_bucket=min_bucket,
                                strict=False)
    lane_steps = sum(int(n) * m for n, m in runs)
    live = np.flatnonzero(np.asarray(out.fate) == 0)
    if rem and len(live):        # the last partial chunk: the lanes still live, in a bucket as the host loop's
        m = bucket(len(live), min_bucket)
        idx = np.concatenate([live, np.full(m - len(live), live[0])])
        sub = State(*(a[idx] for a in out))
        sub = sub._replace(fate=sub.fate.at[len(live):].set(9))     # padding lanes are inert
        sub, n = make_stepper(fm, geom, prm, chunk=rem)(jax.random.fold_in(key, full), sub)
        lane_steps += int(n) * m
        out = State(*(a.at[live].set(b[:len(live)]) for a, b in zip(out, sub)))
    return out._replace(fate=jnp.where(out.fate == 0, 9, out.fate)), lane_steps


def initial_state(key, x, p3, t, q, prm, pid=None):
    """State from start positions (N,3) mm, momenta (N,3) MeV/c, times (N,) ns and charges (N,), in float64, or in
    float32 under jax.enable_x64(False). pid: particle ids (default 0..N-1) for the per-particle keys and the decay
    proper time, each drawn from the particle's id: a slice of the inputs with its ids gets the rows of the whole."""
    fdt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    x, p3 = np.asarray(x, np.float64), np.asarray(p3, np.float64)
    p = np.linalg.norm(p3, axis=1)
    n = len(p)
    pid = np.arange(n) if pid is None else np.asarray(pid)
    if n and (pid.min() < 0 or pid.max() >= 2**32):
        raise ValueError("particle ids must lie in [0, 2**32): the keys fold them in as uint32")
    if prm.decay:
        root = jax.random.fold_in(key, TAU_KEY_TAG)
        tau_max = jax.vmap(lambda i: jax.random.exponential(jax.random.fold_in(root, i), (), fdt))(
            jnp.asarray(pid, jnp.uint32)) * TAU_MU
    else:
        tau_max = jnp.full(n, jnp.inf, fdt)
    return State(jnp.asarray(x, fdt), jnp.asarray(p3 / p[:, None], fdt), jnp.asarray(p, fdt), jnp.asarray(t, fdt),
                 jnp.zeros(n, fdt), tau_max, jnp.asarray(q, fdt), jnp.zeros(n, jnp.int32),
                 jnp.full(n, -1, jnp.int32), jnp.zeros(n, jnp.int32),
                 lane_keys(key, pid), jnp.zeros(n, jnp.int32))
