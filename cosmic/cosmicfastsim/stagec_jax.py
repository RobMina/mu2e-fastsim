"""Stage C on the device (W10): cosmic muons from the stage-1 boundary carried through the DS region, with their hard
secondaries weighted as upstream's cosmic split makes them.

Lanes of muons (the stage-1 StepPointMC rows at the boundary: position, momentum, time, charge, weight) step through
the DS geometry (cosmicfastsim.dsgeometry.DeviceDSGeometry) in a field bank (beamfastsim.tsdevice.DeviceField, or
any object with evaluate(x) -> (B [n, 3] in T, covered [n])). Per step and lane:

* the chord: one RK4 step (tsdevice._rk4) of length h = min(step_mm, 0.1 of the bending radius, the sagitta cap
  sqrt(8 R chord_mm), the path to the decay, the path limit, the reach of the grid cell it starts in), shortened (at most SHRINK_ROUNDS rounds) until its
  material length is at most material_step_mm and its mean continuous loss at most loss_fraction of the kinetic
  energy (the reference's step_max and frac_max);
* the chord's path length per label (DeviceDSGeometry.columns); a label gives a material and a G4Region;
* continuous loss: weights.continuous_dedx per label (tabulated in ln T), its ionisation part fluctuated (`fluct`:
  Urban, hepsimkernels.eloss_jax) with the constants of the chord's longest material;
* multiple scattering (`msc`): cumulative Highland on the path's x/X0 (tsdevice._highland_var), one Gaussian
  deflection of the direction at the end of the chord, no lateral displacement;
* discrete interactions counted as Geant4 counts them: per process (muIoni, muBrems, muPairProd, muonNuclear) a
  remaining number of interaction lengths; the chord's Lambda = sum over labels of rate x length is taken off it, and
  when it is used up the process fires once on that chord, in a label drawn with probability rate x length, at a
  point of that label on the chord (rejection with locate_chord, LOCATE_TRIES tries), and the next length is drawn minus
  the rest of the chord's Lambda (a second interaction of one process on one chord moves to the next chord with
  material: the count is kept, its place moves);
* the secondaries: muIoni / muBrems / muPairProd through weights_jax.split_samples with the label's G4Region copies
  (``split``; one sample in ``analog``), muonNuclear through hepsimkernels.munuclear_jax at weight 1
  (photonuclear="library"); the muon loses the last sample's transfer (or eps) and keeps its direction, except after
  muonNuclear (the model's muon direction);
* decays: the proper time is drawn at the start (stream main / analog: exponential; mudif: within the decay window,
  stream weight 1 - exp(-window / tau)); the step ends at the decay, and the decay electron is copied per
  split.decay_copies in the mudif stream; main drops the event (keep False) when the muon decays inside the window.

Lanes that fire or decay are gathered into fixed buckets per (process, copy factor), `slots` lanes each; a lane that
does not fit waits for the next step with its state unchanged (counted in `waits`). A bucket no lane fills is skipped
(lax.cond), so a step pays for the samplers of the processes that fired only. The e+-/gamma rows go into a
fixed buffer (Emission) that `transport` drains between chunks of steps.

The forced scheme (W2) is not on the device: cosmicfastsim.weights.run_muon has it. Every function computes in the
dtype of the lanes' positions (`initial`: the device float, hepsimkernels.precision). Units: MeV, mm, ns, T.
"""
import copy
import time
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from hepsimkernels import eloss as EL
from hepsimkernels import eloss_jax as EJ
from hepsimkernels import munuclear as N
from hepsimkernels import munuclear_jax as NJ
from hepsimkernels import musecondaries_jax as SJ
from hepsimkernels import precision as dprec

from . import dsgeometry as DG
from . import split as SP
from . import weights as W
from . import weights_jax as WJ

K_HELIX = 0.299792458                # MeV/c per (T mm)
C_MM_NS = W.C_MM_NS
MMU = W.MMU
ME = W.ME
T_STOP = W.T_STOP
TAU_MU = SP.TAU_MU_NS

LIVE, STOPPED, DECAYED, EXITED, FIELD_MISSING, PATH_LIMIT = range(6)
FATES = ("live", "stopped", "decayed", "exited", "field_missing", "path_limit")
PROCESSES = SP.PROCESSES + (W.NUCLEAR, SP.DECAY)      # emission process codes 0..4
SHRINK_ROUNDS = 8
SKIP_EMPTY = True          # buckets no lane fills are skipped (lax.cond); read when a chunk is traced
LOCATE_TRIES = 8
NO_DECAY = 1e30
SCHEMES = ("split", "analog")
STREAMS = ("main", "mudif", "analog")
MSC = ("highland", "none")


class Settings(NamedTuple):
    step_mm: float = 50.0           # longest chord (vacuum); at most the geometry's reach
    chord_mm: float = 0.25          # sagitta cap (Geant4 deltaChord)
    material_step_mm: float = 10.0  # weights.run_muon step_max
    loss_fraction: float = 0.02     # weights.run_muon frac_max
    max_path_mm: float = 1.0e5
    max_steps: int = 20000
    scheme: str = "split"
    stream: str = "main"
    photonuclear: str = "library"
    pair_xs: str = "table"
    fluct: bool = True
    msc: str = "highland"
    decays: bool = True
    decay_window: float = SP.DECAY_WINDOW_NS
    cut: float = SP.SOFT_KILL_KE
    slots: int = 64                 # lanes per bucket (process, copy factor), and for muonNuclear and decays
    buffer: int = 1 << 16           # emission rows per chunk


class Lanes(NamedTuple):
    x: object        # [n, 3]
    u: object        # [n, 3] unit direction
    tkin: object     # [n]
    t: object        # [n] lab time
    tau: object      # [n] proper time since the boundary
    tau_d: object    # [n] proper time of the decay (NO_DECAY: none)
    charge: object   # [n] -1 (mu-) or +1 (mu+)
    weight: object   # [n] stage-1 weight
    nl: object       # [n, 4] remaining interaction lengths
    xx0: object      # [n] cumulative x / X0
    path: object     # [n]
    steps: object    # [n] int32
    fate: object     # [n] int32
    waits: object    # [n] int32: steps deferred (a bucket was full)
    keep: object     # [n] bool: False when the stream drops the event
    mu: object       # [n] int32 muon index


class Emission(NamedTuple):
    pdg: object      # [B] int32
    ke: object       # [B]
    dir: object      # [B, 3]
    pos: object      # [B, 3]
    t: object        # [B] lab time
    tau: object      # [B] muon proper time
    weight: object   # [B] muon weight x copy weight
    forced: object   # [B] bool: a copied secondary (starts a family)
    proc: object     # [B] int32 index into PROCESSES
    region: object   # [B] int32 index into Physics.regions
    mu: object       # [B] int32
    count: object    # () int32 rows written
    lost: object     # () int32 rows that did not fit


def empty_emission(size, dtype):
    z = jnp.zeros(size, dtype)
    i = jnp.zeros(size, jnp.int32)
    return Emission(i, z, jnp.zeros((size, 3), dtype), jnp.zeros((size, 3), dtype), z, z, z, jnp.zeros(size, bool), i,
                    i, i, jnp.int32(0), jnp.int32(0))


def _write(buf, mask, pdg, ke, d, pos, t, tau, w, forced, proc, region, mu):
    """Append the rows `mask` (flat [k] arrays; pos / d [k, 3]) to the buffer."""
    B = buf.ke.shape[0]
    m = mask.astype(jnp.int32)
    at = buf.count + jnp.cumsum(m) - 1
    idx = jnp.where(mask & (at < B), at, B)
    put = lambda a, v: a.at[idx].set(v.astype(a.dtype), mode="drop")
    tot = jnp.sum(m)
    room = jnp.maximum(B - buf.count, 0)
    return Emission(put(buf.pdg, pdg), put(buf.ke, ke), put(buf.dir, d), put(buf.pos, pos), put(buf.t, t),
                    put(buf.tau, tau), put(buf.weight, w), put(buf.forced, forced), put(buf.proc, proc),
                    put(buf.region, region), put(buf.mu, mu), jnp.minimum(buf.count + tot, B).astype(jnp.int32),
                    (buf.lost + jnp.maximum(tot - room, 0)).astype(jnp.int32))


class Physics:
    """Host-built tables of one geometry and Settings: materials (the labels' non-vacuum materials, sorted), per label
    material index / material flag / region index / copy factor / maxEnergy, the continuous-loss table, X0, and the
    secondary and muonNuclear tables. materials: name -> Material (default mu2efastsim.materials.get)."""

    def __init__(self, geom, s=Settings(), materials=None, nuc_lib=None):
        if s.scheme not in SCHEMES:
            raise ValueError(f"scheme {s.scheme!r}: the device has {SCHEMES} (forced: weights.run_muon)")
        if s.stream not in STREAMS or s.photonuclear not in W.PHOTONUCLEAR or s.pair_xs not in W.PAIR_XS \
                or s.msc not in MSC:
            raise ValueError(f"settings {s}")
        if materials is None:
            from mu2efastsim import materials as MF
            materials = MF.get
        names = sorted({m for m in geom.material if m != DG.VACUUM})
        if not names:
            raise ValueError("geometry has no material")
        self.material_names = names
        self.mats = [materials(n) for n in names]
        self.lab_on = np.array([m != DG.VACUUM for m in geom.material])
        self.lab_mat = np.array([names.index(m) if m != DG.VACUUM else 0 for m in geom.material], np.int32)
        self.regions, self.lab_reg = geom.regions()
        copies = SP.region_copies() if s.scheme == "split" else {}
        rule = [copies.get(r, SP.Copies()) for r in geom.region]
        self.lab_factor = np.array([c.factor for c in rule], np.int32)
        self.lab_maxe = np.array([c.max_energy for c in rule], float)
        self.factors = tuple(sorted({int(f) for f, on in zip(self.lab_factor, self.lab_on) if on}))
        self.cut = float(s.cut)
        self.library = s.photonuclear == "library"
        self.lnT = np.log(W._TK)
        self.cont = np.stack([W.continuous_dedx(m, W._TK, self.cut, not self.library) for m in self.mats])
        self.x0 = np.array([m.x0_mm if hasattr(m, "x0_mm") else EL.radiation_length_mm(m) for m in self.mats])
        self.consts = [EJ.consts(m) for m in self.mats]
        self.sec = SJ.table(self.mats, self.cut, pair_xs=s.pair_xs)
        self.nuc = NJ.table(self.mats, cut=self.cut, lib=N.library() if nuc_lib is None else nuc_lib) \
            if self.library else None
        dc = SP.decay_copies() if (s.stream == "mudif" and s.scheme == "split") else SP.Copies()
        self.decay_factor, self.decay_maxe = int(max(dc.factor, 1)), float(dc.max_energy)
        self.settings = s


def stream_weight(s):
    return SP.decay_stream_weight(s.decay_window) if s.stream == "mudif" and s.decays else 1.0


def initial(key, x, p3, t, charge, weight=None, s=Settings(), dtype=None):
    """Lanes of muons at x [n, 3] with momenta p3 [n, 3] (MeV/c), times t [n], charges [n] (-1 / +1)."""
    dt = dprec.FLOAT if dtype is None else dtype
    x, p3 = jnp.asarray(x, dt), jnp.asarray(p3, dt)
    n = x.shape[0]
    pm = jnp.linalg.norm(p3, axis=1)
    tkin = pm * pm / (jnp.sqrt(pm * pm + MMU * MMU) + MMU)
    kd, kn = jax.random.split(key)
    r = jax.random.uniform(kd, (n,), dtype=dt, minval=jnp.finfo(dt).tiny)
    if not s.decays:
        tau_d = jnp.full(n, NO_DECAY, dt)
    elif s.stream == "mudif":
        tau_d = -TAU_MU * jnp.log1p(-r * (-jnp.expm1(-s.decay_window / TAU_MU)))
    else:
        tau_d = -TAU_MU * jnp.log(r)
    nl = -jnp.log(jax.random.uniform(kn, (n, 4), dtype=dt, minval=jnp.finfo(dt).tiny))
    z = jnp.zeros(n, dt)
    w = jnp.ones(n, dt) if weight is None else jnp.asarray(weight, dt)
    zi = jnp.zeros(n, jnp.int32)
    return Lanes(x, p3 / pm[:, None], tkin, jnp.asarray(t, dt), z, tau_d, jnp.asarray(charge, dt), w, nl, z, z, zi,
                 zi, zi, jnp.ones(n, bool), jnp.arange(n, dtype=jnp.int32))


def _rk4(field, x, u, kq, h, b0):
    """One RK4 step (tsdevice._rk4): (end point, unit direction, field coverage)."""
    hh = h[:, None]

    def du(xx, uu):
        b, ok = field.evaluate(xx)
        return kq[:, None] * jnp.cross(uu, b.astype(x.dtype)), ok

    k1u = kq[:, None] * jnp.cross(u, b0)
    k2x = u + 0.5 * hh * k1u
    k2u, ok2 = du(x + 0.5 * hh * u, u + 0.5 * hh * k1u)
    k3x = u + 0.5 * hh * k2u
    k3u, ok3 = du(x + 0.5 * hh * k2x, u + 0.5 * hh * k2u)
    k4x = u + hh * k3u
    k4u, ok4 = du(x + hh * k3x, u + hh * k3u)
    xn = x + hh / 6 * (u + 2 * k2x + 2 * k3x + k4x)
    un = u + hh / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
    return xn, un / jnp.linalg.norm(un, axis=1, keepdims=True), ok2 & ok3 & ok4


def _highland_var(p, x_prev, x_new, mass):
    """tsdevice._highland_var: the variance of one projected angle added between cumulative x/X0 x_prev and x_new."""
    p = jnp.maximum(p, 1e-3)
    beta2 = p * p / (p * p + mass * mass)

    def g(x):
        x = jnp.maximum(x, 0.0)
        return jnp.where(x > 0, x * (1 + 0.038 * jnp.log(jnp.maximum(x, 1e-30) / beta2)) ** 2, 0.0)

    return (13.6 ** 2 / (beta2 * p * p)) * jnp.maximum(g(x_new) - g(x_prev), 0.0)


def _rank_fit(sel, slots):
    """sel [n] -> (fits [n]: among the first `slots` selected lanes)."""
    return sel & (jnp.cumsum(sel.astype(jnp.int32)) <= slots)


def _gather(mask, slots):
    n = mask.shape[0]
    idx = jnp.nonzero(mask, size=slots, fill_value=n)[0]
    return idx, jnp.minimum(idx, n - 1), idx < n


_OWN = ("cosmicfastsim", "beamfastsim", "mu2efastsim", "hepsimkernels", "__main__")


def hoist(obj):
    """(leaves, rebuild): the jax arrays reachable from obj through NamedTuples, tuples, lists, dicts and the
    attributes of this project's objects, and rebuild(iterator of leaves) -> a shallow copy of obj with them in
    place. A jitted function that takes the leaves as arguments, instead of closing over obj, keeps the tables out
    of the compiled program: XLA would otherwise hold them as constants (and fold casts of them into new ones)."""
    if isinstance(obj, jax.Array):
        return [obj], lambda it: next(it)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        parts = [hoist(v) for v in obj]
        return [x for p in parts for x in p[0]], lambda it: type(obj)(*[p[1](it) for p in parts])
    if isinstance(obj, (tuple, list)):
        parts = [hoist(v) for v in obj]
        return [x for p in parts for x in p[0]], lambda it: type(obj)(p[1](it) for p in parts)
    if isinstance(obj, dict):
        parts = {k: hoist(v) for k, v in obj.items()}
        return [x for p in parts.values() for x in p[0]], lambda it: {k: p[1](it) for k, p in parts.items()}
    if hasattr(obj, "__dict__") and not isinstance(obj, type) and type(obj).__module__.split(".")[0] in _OWN:
        parts = {k: hoist(v) for k, v in vars(obj).items()}
        if not any(p[0] for p in parts.values()):
            return [], lambda it: obj

        def rebuild(it):
            new = copy.copy(obj)
            for k, p in parts.items():
                object.__setattr__(new, k, p[1](it))          # frozen dataclasses (NucTable) included
            return new
        return [x for p in parts.values() for x in p[0]], rebuild
    return [], lambda it: obj


class Stepper:
    """One step of every lane, (key, Lanes, Emission) -> (Lanes, Emission), for a field, a DeviceDSGeometry and its
    Physics. box: (lo, hi) of the domain (default the geometry's pieces' box): a lane whose chord ends outside it
    exits."""

    def __init__(self, field, dgeom, phys, box=None):
        s = phys.settings
        if s.step_mm > dgeom.reach:
            raise ValueError(f"step_mm {s.step_mm} beyond the geometry's reach {dgeom.reach}")
        self.field, self.geom, self.phys, self.s = field, dgeom, phys, s
        g = dgeom.geom
        self.box = (g.lo.min(0), g.hi.max(0)) if box is None else (np.asarray(box[0], float), np.asarray(box[1], float))

    def step(self, key, st, buf):
        ph, s, geom, field = self.phys, self.s, self.geom, self.field
        dt = st.x.dtype
        M, L = len(ph.mats), len(ph.lab_on)
        on = jnp.asarray(ph.lab_on, dt)
        lab_mat = jnp.asarray(ph.lab_mat)
        lab_reg = jnp.asarray(ph.lab_reg, jnp.int32)
        lab_fac = jnp.asarray(ph.lab_factor)
        lab_maxe = jnp.asarray(ph.lab_maxe, dt)
        inv_x0 = jnp.asarray(1.0 / ph.x0, dt)[lab_mat] * on
        lnT, cont = jnp.asarray(ph.lnT, dt), jnp.asarray(ph.cont, dt)
        n = st.x.shape[0]
        ks = jax.random.split(key, 8)

        live = st.fate == LIVE
        T = st.tkin
        fate = jnp.where(live & (T <= T_STOP), STOPPED, st.fate)
        fate = jnp.where(live & (st.steps >= s.max_steps) & (fate == LIVE), PATH_LIMIT, fate)
        live = fate == LIVE
        Tl = jnp.where(live, T, 1e3)
        pm = jnp.sqrt(Tl * (Tl + 2 * MMU))
        E = Tl + MMU
        v = pm / E * C_MM_NS
        kq = K_HELIX * st.charge / pm
        b0, cov = field.evaluate(st.x)
        b0 = b0.astype(dt)
        fate = jnp.where(live & ~cov, FIELD_MISSING, fate)
        live = fate == LIVE
        R = pm / jnp.maximum(K_HELIX * jnp.linalg.norm(b0, axis=1), 1e-30)
        d_dec = (st.tau_d - st.tau) * pm * C_MM_NS / MMU
        h = jnp.minimum(jnp.minimum(s.step_mm, 0.1 * R), jnp.sqrt(8 * R * s.chord_mm))
        h = jnp.minimum(jnp.minimum(h, s.max_path_mm - st.path), d_dec)
        h = jnp.minimum(h, geom.reach_at(st.x).astype(dt))        # the chord stays within its grid cell's reach
        h = jnp.where(live, jnp.maximum(h, 0.0), 0.0)
        dec_lim = live & (h >= d_dec)

        # continuous loss per material at T (ln T table) and its label view
        lt = jnp.clip(jnp.log(Tl), lnT[0], lnT[-1])
        j = jnp.clip(jnp.searchsorted(lnT, lt) - 1, 0, lnT.shape[0] - 2)
        f = (lt - lnT[j]) / (lnT[j + 1] - lnT[j])
        dedx_m = (1 - f)[:, None] * cont[:, j].T + f[:, None] * cont[:, j + 1].T          # [n, M]
        dedx_l = dedx_m[:, lab_mat] * on                                                     # [n, L]

        def scale(cols):
            ml = jnp.sum(cols * on, axis=1)
            mean = jnp.sum(cols * dedx_l, axis=1)
            sc = jnp.minimum(1.0, s.material_step_mm / jnp.maximum(ml, 1e-30))
            return jnp.minimum(sc, s.loss_fraction * Tl / jnp.maximum(mean, 1e-30))

        xn, un, ok = _rk4(field, st.x, st.u, kq, h, b0)
        cols = geom.columns(st.x, xn)

        def cond(c):
            h_, xn_, un_, ok_, cols_, shr, it = c
            return (it < SHRINK_ROUNDS) & jnp.any(live & (scale(cols_) < 1))

        def body(c):
            h_, xn_, un_, ok_, cols_, shr, it = c
            sc = scale(cols_)
            ch = live & (sc < 1)
            fac = sc * (1 - 1e-6)
            h_ = jnp.where(ch, h_ * jnp.where(it >= 4, jnp.minimum(0.5, fac), fac), h_)
            x2, u2, o2 = _rk4(field, st.x, st.u, kq, h_, b0)
            pk = ch[:, None]
            return (h_, jnp.where(pk, x2, xn_), jnp.where(pk, u2, un_), jnp.where(ch, o2, ok_),
                    jnp.where(pk, geom.columns(st.x, x2), cols_), shr | ch, it + 1)

        h, xn, un, ok, cols, shrunk, _ = lax.while_loop(
            cond, body, (h, xn, un, ok, cols, jnp.zeros(n, bool), jnp.int32(0)))
        dec_here = dec_lim & ~shrunk & s.decays
        fate = jnp.where(live & ~ok, FIELD_MISSING, fate)
        live = fate == LIVE

        # discrete processes: Lambda per process on the chord, fires
        tk_rep = jnp.repeat(Tl, M)
        m_rep = jnp.tile(jnp.arange(M), n)
        r3 = SJ.rates(ph.sec, tk_rep, m_rep).reshape(n, M, 3)
        rn = NJ.rate_per_mm(ph.nuc, tk_rep, m_rep).reshape(n, M, 1) if ph.library else jnp.zeros((n, M, 1), dt)
        rate_l = jnp.concatenate([r3, rn], -1).astype(dt)[:, lab_mat, :] * on[None, :, None]   # [n, L, 4]
        contrib = rate_l * cols[..., None]
        lam = jnp.sum(contrib, axis=1)                                                     # [n, 4]
        fire = live[:, None] & (lam > 0) & (lam >= st.nl)
        cum = jnp.cumsum(contrib, axis=1) / jnp.where(lam > 0, lam, 1.0)[:, None, :]
        rl = jax.random.uniform(ks[0], (n, 4), dtype=dt)
        lab = jnp.minimum(jnp.sum(rl[:, None, :] > cum, axis=1), L - 1)                    # [n, 4]

        # buckets: (EM process, copy factor), muonNuclear, decays; a lane that does not fit in one waits
        buckets = []
        for p in range(3):
            fp = lab_fac[lab[:, p]]
            for g in ph.factors:
                buckets.append((p, g, fire[:, p] & (fp == g)))
        if ph.library:
            buckets.append((3, 1, fire[:, 3]))
        buckets.append((4, ph.decay_factor, live & dec_here))
        deferred = jnp.zeros(n, bool)
        for _, _, sel in buckets:
            deferred = deferred | (sel & ~_rank_fit(sel, s.slots))
        go = live & ~deferred

        # continuous loss, scattering, time
        ml = jnp.sum(cols * on, axis=1)
        mean = jnp.sum(cols * dedx_l, axis=1)
        if s.fluct:
            ion_m = jnp.stack([EJ._dedx(c, pm, ph.cut, MMU) for c in ph.consts], axis=1).astype(dt)
            ion = jnp.sum(cols * ion_m[:, lab_mat] * on, axis=1)
            dom = lab_mat[jnp.argmax(cols * on, axis=1)]
            fl = EJ.sample_loss(ks[1], EJ.stack_consts(ph.mats, dom), pm, jnp.maximum(ml, 1e-9), ph.cut,
                                mean=ion).astype(dt)
            dE = jnp.where(ml > 0, fl + (mean - ion), 0.0)
        else:
            dE = mean
        dx0 = jnp.sum(cols * inv_x0, axis=1)
        if s.msc == "highland":
            th = jnp.sqrt(_highland_var(pm, st.xx0, st.xx0 + dx0, MMU))
            g2 = jax.random.normal(ks[2], (n, 2), dtype=dt) * th[:, None]
            a = jnp.sqrt(jnp.sum(g2 * g2, -1))
            sa = jnp.where(a > 0, jnp.sin(a) / jnp.where(a > 0, a, 1.0), 1.0)
            un = SJ.rotate_uz(un, jnp.stack([g2[:, 0] * sa, g2[:, 1] * sa, jnp.cos(a)], -1))
        dtau = h * MMU / (pm * C_MM_NS)
        transfer = jnp.zeros(n, dt)
        mu_dir = un

        kb = jax.random.split(ks[3], len(buckets))
        for b, (p, g, sel) in enumerate(buckets):
            if p == 4:
                continue                         # decays after the loss, below
            use = sel & go

            def one(c, p=p, g=g, b=b, use=use):
                buf, transfer, mu_dir = c
                idx, jj, valid = _gather(use, s.slots)
                kpos, kdraw = jax.random.split(kb[b])
                lb = lab[jj, p]
                x0j, d01 = st.x[jj], xn[jj] - st.x[jj]
                fr = jax.random.uniform(kpos, (s.slots, LOCATE_TRIES), dtype=dt)
                pts = x0j[:, None, :] + fr[..., None] * d01[:, None, :]
                hit = geom.locate_chord(x0j, pts) == lb[:, None]
                first = jnp.argmax(hit, axis=1)
                fsel = jnp.take_along_axis(fr, first[:, None], 1)[:, 0]
                pos = x0j + fsel[:, None] * d01
                t_i = st.t[jj] + fsel * h[jj] / v[jj]
                tau_i = st.tau[jj] + fsel * dtau[jj]
                mat = lab_mat[lb]
                reg = lab_reg[lb]
                if p < 3:
                    d = WJ.split_samples(kdraw, ph.sec, p, Tl[jj], mat, st.u[jj], jnp.full(s.slots, g, jnp.int32),
                                         lab_maxe[lb], g)
                    keep = d["keep"] & valid[:, None, None]
                    k = keep.reshape(-1)
                    rep = lambda a: jnp.broadcast_to(a[:, None, None], keep.shape).reshape(-1)
                    rep3 = lambda a: jnp.broadcast_to(a[:, None, None, :], keep.shape + (3,)).reshape(-1, 3)
                    buf = _write(buf, k, d["pdg"].reshape(-1), d["ke"].reshape(-1), d["dir"].reshape(-1, 3), rep3(pos),
                                 rep(t_i), rep(tau_i), (d["weight"] * st.weight[jj][:, None, None]).reshape(-1),
                                 d["forced"].reshape(-1), jnp.full(k.shape, p, jnp.int32), rep(reg), rep(st.mu[jj]))
                    transfer = transfer.at[idx].add(jnp.where(valid, d["transfer"], 0.0).astype(dt), mode="drop")
                else:
                    nlane = NJ.sample(kdraw, ph.nuc, Tl[jj], st.u[jj], mat, plus=st.charge[jj] > 0)
                    m_out = jnp.where(nlane.pdg == 22, 0.0, ME)
                    ke = (nlane.energy - m_out).astype(dt)
                    keep = nlane.mask & (ke > ph.cut) & valid[:, None]
                    k = keep.reshape(-1)
                    Kn = keep.shape[1]
                    rep = lambda a: jnp.broadcast_to(a[:, None], keep.shape).reshape(-1)
                    pd = nlane.p / jnp.maximum(jnp.linalg.norm(nlane.p, axis=-1, keepdims=True), 1e-30)
                    buf = _write(buf, k, nlane.pdg.reshape(-1), ke.reshape(-1), pd.reshape(-1, 3).astype(dt),
                                 jnp.repeat(pos, Kn, axis=0), rep(t_i), rep(tau_i), rep(st.weight[jj]),
                                 jnp.zeros(k.shape, bool), jnp.full(k.shape, 3, jnp.int32), rep(reg), rep(st.mu[jj]))
                    transfer = transfer.at[idx].add(jnp.where(valid, nlane.eps, 0.0).astype(dt), mode="drop")
                    rot = jnp.where(valid[:, None], nlane.mu_dir.astype(dt), un[jj])
                    mu_dir = mu_dir.at[idx].set(rot, mode="drop")

                return buf, transfer, mu_dir
            # a bucket no lane fills is skipped: on a GPU its samplers' loops cost a fixed time per step
            c = (buf, transfer, mu_dir)
            buf, transfer, mu_dir = lax.cond(jnp.any(use), one, lambda c: c, c) if SKIP_EMPTY else one(c)

        T_new = jnp.maximum(Tl - dE - transfer, 0.0)

        # decays at the end of the step
        p, g, sel = buckets[-1]
        use = sel & go

        def decays(buf):
            idx, jj, valid = _gather(use, s.slots)
            pmu = jnp.sqrt(T_new[jj] * (T_new[jj] + 2 * MMU))[:, None] * mu_dir[jj]
            ke, plab = SJ.sample_decay(kb[-1], jnp.repeat(pmu, g, axis=0))
            ke = ke.reshape(s.slots, g, 1).astype(dt)
            keep, wc, forced = WJ.copy_rule(ke, jnp.full(s.slots, g, jnp.int32), jnp.full(s.slots, ph.decay_maxe, dt))
            keep = keep & valid[:, None, None]
            k = keep.reshape(-1)
            rep = lambda a: jnp.repeat(a, g, axis=0)
            pdg_e = jnp.where(st.charge[jj] < 0, 11, -11).astype(jnp.int32)
            dl = plab / jnp.maximum(jnp.linalg.norm(plab, axis=-1, keepdims=True), 1e-30)
            buf = _write(buf, k, rep(pdg_e), ke.reshape(-1), dl.astype(dt), rep(xn[jj]), rep(st.t[jj] + h[jj] / v[jj]),
                         rep(st.tau_d[jj]), (wc[..., 0] * st.weight[jj][:, None]).reshape(-1), forced.reshape(-1),
                         jnp.full(k.shape, 4, jnp.int32), rep(lab_reg[geom.locate(xn[jj])]), rep(st.mu[jj]))
            return buf
        buf = lax.cond(jnp.any(use), decays, lambda c: c, buf) if SKIP_EMPTY else decays(buf)

        # the new state (deferred lanes keep theirs)
        rn = -jnp.log(jax.random.uniform(ks[4], (n, 4), dtype=dt, minval=jnp.finfo(dt).tiny))
        nl = jnp.where(fire, rn - (lam - st.nl), st.nl - lam)
        nl = jnp.where(go[:, None], nl, st.nl)
        decayed = go & dec_here
        lo, hi = (jnp.asarray(a, dt) for a in self.box)
        out = jnp.any((xn < lo) | (xn > hi), axis=1)
        path = st.path + h
        nf = jnp.where(go & decayed, DECAYED, fate)
        nf = jnp.where(go & ~decayed & out, EXITED, nf)
        nf = jnp.where(go & (nf == LIVE) & (path >= s.max_path_mm), PATH_LIMIT, nf)
        keep = st.keep
        if s.stream == "main":
            keep = keep & ~(decayed & (st.tau_d < s.decay_window))
        if s.stream == "mudif":
            keep = keep & ~(go & (nf == LIVE) & (T_new <= T_STOP))
        pick = go[:, None]
        new = Lanes(jnp.where(pick, xn, st.x), jnp.where(pick, mu_dir, st.u), jnp.where(go, T_new, st.tkin),
                    jnp.where(go, st.t + h / v, st.t), jnp.where(go, jnp.where(decayed, st.tau_d, st.tau + dtau), st.tau),
                    st.tau_d, st.charge, st.weight, nl, jnp.where(go, st.xx0 + dx0, st.xx0), jnp.where(go, path, st.path),
                    st.steps + go.astype(jnp.int32), nf, st.waits + (live & deferred).astype(jnp.int32), keep, st.mu)
        return new, buf

    def chunk(self, steps):
        """Jitted (key, Lanes, Emission) -> (Lanes, Emission) over `steps` steps. The field's, geometry's and
        physics' arrays are passed as arguments (hoist), not compiled in; `.lower(key, st, buf)` lowers it. One per
        `steps` and Stepper, so later transports reuse its compilation (the tables are taken at the first call)."""
        cache = self.__dict__.setdefault("_chunks", {})
        if steps in cache:
            return cache[steps]
        leaves, rebuild = hoist((self.field, self.geom, self.phys))

        def run(key, st, buf, leaves):
            me = copy.copy(self)
            me.field, me.geom, me.phys = rebuild(iter(leaves))

            def body(i, c):
                return me.step(jax.random.fold_in(key, i), *c)
            return lax.fori_loop(0, steps, body, (st, buf))
        f = jax.jit(run)

        def call(key, st, buf):
            return f(key, st, buf, leaves)
        call.lower = lambda key, st, buf: f.lower(key, st, buf, leaves)
        cache[steps] = call
        return call


def _host(buf, regions):
    k = int(buf.count)
    a = lambda x: np.array(np.asarray(x)[:k])   # a copy: a view would keep the whole buffer alive per chunk
    return dict(pdg=a(buf.pdg), ke=a(buf.ke), dir=a(buf.dir), pos=a(buf.pos), t=a(buf.t), tau=a(buf.tau),
                weight=a(buf.weight), forced=a(buf.forced), process=np.array(PROCESSES, object)[a(buf.proc)],
                region=np.array(regions, object)[a(buf.region)], mu=a(buf.mu))


def transport(stepper, lanes, key, chunk=16, max_chunks=100000):
    """Step the lanes until none is live: (final Lanes as numpy dict, emissions dict of numpy arrays, info). A chunk
    whose rows do not fit in the buffer raises (raise Settings.buffer or lower `chunk`)."""
    run = stepper.chunk(chunk)
    dt = lanes.x.dtype
    parts = []
    st = lanes
    for c in range(max_chunks):
        buf = empty_emission(stepper.s.buffer, dt)
        st, buf = run(jax.random.fold_in(key, c), st, buf)
        if int(buf.lost):
            raise RuntimeError(f"emission buffer overflow: {int(buf.lost)} rows lost (buffer {stepper.s.buffer})")
        parts.append(_host(buf, stepper.phys.regions))
        if not bool(jnp.any(st.fate == LIVE)):
            break
    em = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    fin = {f: np.asarray(getattr(st, f)) for f in Lanes._fields}
    return fin, em, dict(chunks=c + 1, stream_weight=stream_weight(stepper.s),
                         fates={FATES[i]: int((fin["fate"] == i).sum()) for i in range(len(FATES))})


def _resized(stepper, slots):
    """The stepper with buckets of `slots` lanes (shares its tables; its own compiled chunks)."""
    cache = stepper.__dict__.setdefault("_resized", {})
    if slots == stepper.s.slots:
        return stepper
    if slots not in cache:
        new = copy.copy(stepper)
        new.s = stepper.s._replace(slots=slots)
        new.__dict__.pop("_chunks", None)
        new.__dict__.pop("_resized", None)
        cache[slots] = new
    return cache[slots]


def transport_stream(stepper, x, p3, t, charge, key_init, key, weight=None, lanes=1024, chunk=16, max_chunks=10**7,
                     shrink=None, progress=None, max_chunk=256, min_lanes=1):
    """Step the N muons x [N, 3], p3 [N, 3], t [N], charge [N] (weight [N] or None) through `lanes` device lanes:
    after every chunk each lane whose muon has finished takes the next muon of the queue, so the lanes stay busy
    while the longest muons run. Returns what transport returns, with the final state indexed by muon and the
    emissions' mu the muon's index; info adds refills and occupancy (the fraction of lane-steps that advanced a
    muon: steps / (chunks x chunk x lanes)).

    The first `lanes` muons start from initial(key_init, ...), so with lanes >= N this is transport(stepper,
    initial(key_init, x, p3, t, charge, weight), key) bit for bit; a refill after chunk c draws its decay times and
    interaction lengths from fold_in(key_init, c + 1), so the sample depends on `lanes` (not its distribution).

    shrink (an int >= 2, or None: off): once the queue is empty, every chunk costs the full lane count however few
    muons are still live, and the longest muons run for hundreds of steps. With shrink, whenever the live muons fit
    in 1/shrink of the lanes they are gathered into that many lanes (one compile per lane shape), so the drain costs
    in proportion to the muons left. The bucket size `slots` shrinks by the same factor (its cost per step does not
    depend on the lanes), and the chunk grows by it (up to max_chunk steps), so the few muons that run to
    max_steps do not pay the per-chunk overhead thousands of times. Lanes never shrink below min_lanes. It changes
    the random draws after the first shrink, not their distribution.
    progress: print a status line every `progress` chunks."""
    s = stepper.s
    x, p3, t, charge = (np.asarray(a) for a in (x, p3, t, charge))
    weight = None if weight is None else np.asarray(weight)
    n = len(x)
    if n == 0:
        raise ValueError("no muons")
    nl = min(int(lanes), n)
    dt = dprec.FLOAT

    def fresh(k, ids):
        sel = np.maximum(ids, 0)
        ln = initial(k, x[sel], p3[sel], t[sel], charge[sel], None if weight is None else weight[sel], s=s, dtype=dt)
        return ln._replace(mu=jnp.asarray(sel, jnp.int32))

    steps = chunk
    run = stepper.chunk(steps)
    t_start = time.perf_counter()
    held = np.arange(nl)                         # muon in each lane; -1: none
    st = fresh(key_init, held)
    nxt, refills, lane_steps, shapes = nl, 0, 0, [nl]
    fin = None
    parts = []
    for c in range(max_chunks):
        buf = empty_emission(s.buffer, st.x.dtype)
        st, buf = run(jax.random.fold_in(key, c), st, buf)
        lane_steps += steps * len(held)
        if int(buf.lost):
            raise RuntimeError(f"emission buffer overflow: {int(buf.lost)} rows lost (buffer {s.buffer})")
        parts.append(_host(buf, stepper.phys.regions))
        done = (np.asarray(st.fate) != LIVE) & (held >= 0)
        if progress and (c + 1) % progress == 0:
            print(f"chunk {c + 1} ({time.perf_counter() - t_start:.0f} s): queued {n - nxt}, live "
                  f"{int((held >= 0).sum()) - int(done.sum())} in {len(held)} lanes x {steps} steps", flush=True)
        if not done.any():
            continue
        host = {f: np.asarray(getattr(st, f)) for f in Lanes._fields}
        if fin is None:
            fin = {f: np.zeros((n,) + v.shape[1:], v.dtype) for f, v in host.items()}
        for f, v in host.items():
            fin[f][held[done]] = v[done]
        held[done] = -1
        k = min(int(done.sum()), n - nxt)
        if k:
            to = np.flatnonzero(done)[:k]
            ids = np.full(len(held), -1)
            ids[to] = np.arange(nxt, nxt + k)
            new = fresh(jax.random.fold_in(key_init, c + 1), ids)
            m = jnp.asarray(ids >= 0)
            st = Lanes(*[jnp.where(m.reshape((-1,) + (1,) * (a.ndim - 1)), b, a) for a, b in zip(st, new)])
            held[to] = ids[to]
            nxt += k
            refills += k
        if (held < 0).all():
            break
        live = held >= 0
        size = len(held)
        while shrink and nxt >= n and size // shrink >= max(int(live.sum()), min_lanes, 1):
            size //= shrink
        if size < len(held):                     # live lanes first, finished ones (frozen) as padding
            keep = np.r_[np.flatnonzero(live), np.flatnonzero(~live)][:size]
            j = jnp.asarray(keep)
            st = Lanes(*[a[j] for a in st])
            held = held[keep]
            shapes.append(size)
            steps = min(chunk * (nl // size), max(max_chunk, chunk))
            run = _resized(stepper, max(1, s.slots * size // nl)).chunk(steps)
    else:
        raise RuntimeError(f"{int((held >= 0).sum())} muons still live after {max_chunks} chunks")
    em = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return fin, em, dict(chunks=c + 1, stream_weight=stream_weight(s), refills=refills, lane_shapes=shapes,
                         occupancy=float(fin["steps"].sum()) / lane_steps,
                         fates={FATES[i]: int((fin["fate"] == i).sum()) for i in range(len(FATES))})
