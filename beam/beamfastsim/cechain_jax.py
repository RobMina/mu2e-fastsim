"""Conversion-electron chain on the device (JAX): one loop of vacuum helix steps and slab steps, lane compaction.

Same geometry, physics and step logic as beamfastsim.cechain.transport (the NumPy reference, `--backend numpy|jax`),
with the whole chain from the start state to the tracker entry plane in one jitted lax.while_loop:

- each iteration runs one slab step for the lanes inside a layer (mu2efastsim.eslab_jax.lane_step: foils, IPA, OPA
  and IPA end rings are layer types of one stacked table, so lanes in different materials share the kernel; at most
  slab_frac of the lanes per iteration, gathered), then one helix step of length h (field at the step midpoint, DS
  and TSd maps on the device) for the lanes in vacuum. The lanes whose step ends beyond a surface (cheap tests on
  the step end points) are gathered, at most cand_frac of the lanes, and their first crossing is solved there in
  vectorised form: one plane solve for the tracker plane, the next foil face or the TSdA face (a 10 mm step cannot
  reach two of them), one radius bisection for the IPA or OPA shell and one for the end rings. Lanes over either cap
  wait one iteration unchanged (the vacuum step is deterministic, so this changes nothing but the time);
- a lane that reaches a layer enters it in the next iteration (no waiting for the others, unlike the NumPy driver:
  the per-lane physics is the same, the random streams differ);
- every `chunk` iterations the live lanes are gathered into a power-of-two bucket (finished lanes are copied out);
- positron=True (opt-in) carries positrons: charge +1 and the eslab_jax positron layer tables (Bhabha deltas,
  positron bremsstrahlung, annihilation in flight), as cechain.transport(positron=True); compiled separately.

Statistically equivalent to the NumPy chain, not identical per seed. Computes in float64 or float32 (dtype); the
field maps and tables are cast to it. Mu2e frame, mm, ns, MeV.
"""
import time
import warnings
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from mu2efastsim import devloops
from mu2efastsim import eslab_jax as SJ

from . import cechain as C
from . import target_geometry_jax as TG
from . import fieldmap as FM
from . import geometry as G

ME = TG.ME
NCOUNT = TG.NCOUNT


layer_types = TG.layer_types
device_maps = TG.device_maps
_field = TG.field
_mom = TG.momentum
_beta = TG.beta
_dot = TG.dot
gather = TG.gather


_BUILT = {}
_PARAMS = {}
PAD = 64            # foil and foil-type arrays are padded to multiples of this: one compile serves those geometries
_SCALARS = ("ipa_r", "ipa_ro", "ipa_z0", "ipa_z1", "opa_z1", "opa_t", "ring_ri", "ztsda", "tsda_rin", "tsda_rout",
            "z_plane", "z_up", "r_wall", "z_ds", "r_ts", "coll5_z0", "coll5_z1", "coll5_rin", "ax", "opa_z0",
            "opa_dz", "opa_rin0", "opa_drin")


def _pad_types(lt, n_foil, m):
    """LaneTables with the foil-type block (the first n_foil types) padded to m types by copies of its last type
    (never selected), so the shell types sit at m, m + 1, ... for every geometry."""
    def p(a):
        if isinstance(a, float):
            return a
        a = np.asarray(a)
        return np.concatenate([a[:n_foil], np.repeat(a[n_foil - 1:n_foil], m - n_foil, axis=0), a[n_foil:]])
    return SJ.LaneTables(SJ.Tables(*(p(v) for v in lt.tab)), type(lt.mc)(*(p(v) for v in lt.mc)),
                         *(p(v) for v in (lt.length, lt.tcut, lt.kcut, lt.dsmax)))


def geometry_inputs(geom, dt, msc, positron=False):
    """The per-geometry inputs of the compiled chain: (static layout, device arrays). The layout (array sizes, shell
    type indices, ring presence, table grid) keys the compile; the arrays (foils, layer tables, surfaces) are
    arguments, cast to dt as the constants were."""
    key = (id(geom), np.dtype(dt).name, msc, bool(positron))
    if key in _PARAMS and _PARAMS[key][0] is geom:
        return _PARAMS[key][1:]
    b = geom.beam
    specs, Lf, t_ipa, t_opa, t_ring, counter = layer_types(geom)
    nlf = len(Lf)
    m = PAD * int(np.ceil(nlf / PAD))
    lt = _pad_types(SJ.lane_tables(specs, positron=bool(positron), msc=msc), nlf, m)
    counter = np.concatenate([counter[:nlf], np.zeros(m - nlf, np.int32), counter[nlf:]]).astype(np.int32)
    shift = m - nlf
    nfp = PAD * int(np.ceil(b.foil_z.size / PAD))
    g = TG.geometry_params(geom, dt, Lf, nf_pad=nfp)
    g.update(ipa_r=b.ipa_r, ipa_ro=b.ipa_r + b.ipa_t, ipa_z0=b.ipa_z0, ipa_z1=b.ipa_z1, opa_z1=b.opa_z1,
             opa_t=geom.opa_t, ring_ri=b.ipa_r - geom.ring_t, ztsda=float(b.tsda_z + b.tsda_hl), tsda_rin=b.tsda_rin,
             tsda_rout=b.tsda_rout, z_plane=geom.z_plane, z_up=geom.z_up, r_wall=geom.r_wall, z_ds=geom.z_ds,
             r_ts=geom.r_ts, coll5_z0=geom.coll5_z0, coll5_z1=geom.coll5_z1, coll5_rin=geom.coll5_rin)
    # a Python float acted as a weakly typed constant (cast to dt); a NumPy scalar (ipa_z0, ipa_z1: from the foil
    # arrays) as a float64 one, which promotes float32 operands: each keeps its kind, so the arithmetic is unchanged
    arrays = {k: jnp.asarray(g[k], np.float64 if isinstance(g[k], np.generic) else dt) for k in _SCALARS}
    arrays.update({k: jnp.asarray(g[k]) for k in ("ftype", "face_up", "face_dn", "frin", "frout")})
    arrays["opa_inv"] = jnp.asarray(np.asarray(1.0, dt) / np.asarray(g["opa_dz"], dt))   # as XLA folds 1 / constant
    arrays["nf"] = jnp.int32(g["nf"])
    arrays["zr"] = jnp.asarray([[float(z), float(z + 2 * geom.ring_hl)] for z in (b.ipa_z0, b.ipa_z1)], dt)
    arrays["counter"] = jnp.asarray(counter)
    arrays["lt_tab"] = tuple(None if isinstance(v, float) else jnp.asarray(v, dt) for v in lt.tab)
    arrays["lt_mc"] = tuple(jnp.asarray(v, dt) for v in lt.mc)
    arrays["lt_rows"] = tuple(jnp.asarray(v, dt) for v in (lt.length, lt.tcut, lt.kcut, lt.dsmax))
    floats = tuple(v if isinstance(v, float) else None for v in lt.tab)
    shapes = tuple((jax.tree_util.keystr(k), v.shape, str(v.dtype)) for k, v in
                   jax.tree_util.tree_leaves_with_path(arrays))
    layout = (m, t_ipa + shift, t_opa + shift, t_ring + shift if t_ring >= 0 else -1, floats, type(lt.mc), shapes)
    _PARAMS[key] = (geom, layout, arrays)
    return layout, arrays


def _lane_tables(layout, g):
    """LaneTables from the traced arrays of geometry_inputs and the static floats of the layout."""
    floats, mc_type = layout[4], layout[5]
    tab = SJ.Tables(*(f if f is not None else a for f, a in zip(floats, g["lt_tab"])))
    return SJ.LaneTables(tab, mc_type(*g["lt_mc"]), *g["lt_rows"])


def _run_options():
    """Compiler options of the transport loop. With device loops and concurrent graph regions both on in XLA_FLAGS
    (a process that set them itself instead of selecting a CE-chain workflow, devloops.select), the loop waits
    forever on its iteration count on a GPU, so it then compiles without command buffers (same results; the rest
    of the process keeps its flags). Otherwise no options."""
    if jax.default_backend() != "gpu" or not devloops.loops_with_concurrency():
        return None
    warnings.warn("cechain_jax: device loops and concurrent graph regions are both on (XLA_FLAGS); the transport "
                  "loop compiles without command buffers, since it hangs with both", RuntimeWarning, stacklevel=3)
    return {"xla_gpu_enable_command_buffer": ""}


def _build(layout, dt, h, s_max, msc, layer_field, shell_curvature, z_record, unroll, const_field, positron=False,
           envelope=None):
    """init and run of the chain for one layout (geometry_inputs) and policy; the geometry is an argument, so every
    geometry of the same layout shares the compiled functions. Both take env = (field maps, geometry arrays)."""
    key = (layout, np.dtype(dt).name, h, s_max, msc, layer_field, shell_curvature, z_record, unroll,
           None if const_field is None else tuple(np.asarray(const_field, float)), bool(positron), envelope)
    if key in _BUILT:
        return _BUILT[key]
    n_types, t_ipa, t_opa, t_ring = layout[:4]

    def make(g):
        return _kernels(g, _lane_tables(layout, g), n_types, t_ipa, t_opa, t_ring, dt, h, s_max, msc, layer_field,
                        shell_curvature, z_record, unroll, const_field, bool(positron), envelope)

    def init(env, x, u, T, t, k0, zl):
        maps, g = env
        return make(g)[0](maps, x, u, T, t, k0, zl)

    @partial(jax.jit, static_argnames=("m_cand", "m_slab"), compiler_options=_run_options())
    def run(env, key, st, n_it, m_cand, m_slab):
        maps, g = env
        step = make(g)[1]

        def cond(c):
            i, s = c
            return (i < n_it) & jnp.any(s["fate"] == C.LIVE)

        def body(c):
            i, s = c
            return i + 1, step(maps, key, s, m_cand, m_slab)
        return lax.while_loop(cond, body, (jnp.int32(0), st))

    out = (jax.jit(init), run)
    _BUILT[key] = out
    return out


def _kernels(gp, lt, n_types, t_ipa, t_opa, t_ring, dt, h, s_max, msc, layer_field, shell_curvature, z_record,
             unroll, const_field, positron=False, envelope=None):
    """(init, step) over the geometry numbers gp (traced) and layer tables lt. envelope: None or (radius, z low,
    z high) of a cylinder about the DS axis whose first exit is recorded (transport(envelope=))."""
    Ltype = jnp.asarray(lt.length, dt)
    counter_d = gp["counter"]
    q = 1.0 if positron else -1.0
    geometry = TG.kernels(gp, dt, n_types, charge=q, const_field=const_field,
                          layer_field=layer_field, shell_curvature=shell_curvature, unroll=unroll)
    ftype, face_up, face_dn = geometry.ftype, geometry.face_up, geometry.face_dn
    frin, frout, nf = geometry.frin, geometry.frout, geometry.nf
    eps = 1e-7 if np.dtype(dt) == np.float64 else 2e-3       # foil-face search offset (a few ulp of z in float32)
    ztsda = gp["ztsda"]
    zr = [(gp["zr"][i, 0], gp["zr"][i, 1]) for i in range(2)]
    cms = C.C_MM_NS

    def W(c, a, b_):
        return jnp.where(c, a, b_).astype(dt)

    radial, opa_rin, bisect, frames = geometry.radial, geometry.opa_rin, geometry.bisect, geometry.frames

    def inside_env(y):
        r_env, z_lo, z_hi = envelope
        return (radial(y) <= r_env) & (y[:, 2] >= z_lo) & (y[:, 2] <= z_hi)

    def record_envelope(st, new, x, u, p, Bm, T, s_ev, xn, vac, moved, m_cand):
        """First exit from the envelope: lanes that started inside and whose step ends outside get the state on the
        envelope surface (the nearer of the end-face plane and the radius, solved on the step's helix; side 0 the
        upstream face, 1 the downstream face, 2 the radius), at most m_cand of them per iteration (gathered). A
        lane found outside at the start of a vacuum step without a record (it left through a slab, or was not
        among the gathered ones) is recorded there, flagged late (side 3)."""
        r_env, z_lo, z_hi = envelope
        n = x.shape[0]
        pend = st["env_in"] & ~st["env_ok"]
        in0 = inside_env(x)
        late = pend & vac & ~in0
        cross = pend & moved & in0 & ~inside_env(xn)
        idx, ic, ok, _ = gather(cross, m_cand)
        g = lambda a: a[ic]
        xc, uc, pc, Bc = g(x), g(u), g(p), g(Bm)
        s_hi = jnp.where(ok, g(s_ev), 0.0)
        ze, re = g(xn)[:, 2], radial(g(xn))
        up = ze > z_hi
        selz = ok & (up | (ze < z_lo))
        zp = jnp.where(up, z_hi, z_lo).astype(dt)
        sz = SJ.to_plane(xc, uc, pc, q, Bc, zp, jnp.where(selz, s_hi, 0.0), unroll)
        sz = jnp.where(selz & jnp.isfinite(sz), sz, jnp.inf)
        selr = ok & (re > r_env)
        sr = bisect(xc, uc, pc, Bc, jnp.where(selr, s_hi, 0.0), lambda z: jnp.full_like(z, r_env))
        sr = jnp.where(selr, sr, jnp.inf)
        sx = jnp.minimum(sz, sr)
        found = jnp.isfinite(sx)
        sx = jnp.where(found, sx, s_hi)                     # no solution (rounding): the step end, flagged late
        side = jnp.where(~found, 3, jnp.where(sr < sz, 2, jnp.where(up, 1, 0))).astype(jnp.int32)
        xr, ur = SJ.helix(xc, uc, pc, q, Bc, sx)
        tr = g(st["t"]) + sx / (cms * jnp.maximum(_beta(g(T)), 1e-6))
        put = lambda old, v: old.at[jnp.where(ok, idx, n)].set(v, mode="drop")
        lk = late[:, None]
        new["env_x"] = put(jnp.where(lk, x, st["env_x"]), xr)
        new["env_u"] = put(jnp.where(lk, u, st["env_u"]), ur)
        new["env_T"] = put(jnp.where(late, T, st["env_T"]), g(T))
        new["env_t"] = put(jnp.where(late, st["t"], st["env_t"]), tr)
        new["env_side"] = put(jnp.where(late, 3, st["env_side"]), side)
        new["env_late"] = put(st["env_late"] | late, ~found)
        new["env_ok"] = put(st["env_ok"] | late, ok)
        return new

    def reset_slab(sl, enter, keep, T, d, ty):
        """Slab state: a fresh one (depth 0) for entering lanes, unchanged for lanes still inside, exited otherwise."""
        new = SJ.lane_state(T, d, jnp.zeros_like(T), Ltype[ty], positron=positron)
        out = {k: (v if k == "it" else jnp.where(enter.reshape((-1,) + (1,) * (v.ndim - 1)), new[k], v))
               for k, v in sl.items()}
        out["exited"] = jnp.where(enter, new["exited"], keep & sl["exited"] | ~keep)
        return out

    def init(maps, x, u, T, t, k0, zl):
        n = x.shape[0]
        born = k0 >= 0
        ty = jnp.where(born, ftype[jnp.clip(k0, 0, nf - 1)], 0)
        e1, e2, nn, entry, dloc, Bl = frames(maps, x, u, T, ty, k0)
        sl = SJ.lane_state(T, dloc, jnp.where(born, zl, 0.0), Ltype[ty], positron=positron)
        sl["exited"] = sl["exited"] | ~born
        st = dict(x=x, u=u, T=T, t=t, s=jnp.zeros(n, dt), fate=jnp.zeros(n, jnp.int32), inl=born, lty=ty,
                  e1=e1, e2=e2, en=nn, xent=entry, Tin=T, Bl=Bl, cnt=jnp.zeros((n, NCOUNT), jnp.int32), slab=sl,
                  nvac=jnp.zeros(n, jnp.int32), nslab=jnp.zeros(n, jnp.int32), nstall=jnp.zeros(n, jnp.int32))
        if z_record is not None:
            st.update(rec_ok=jnp.zeros(n, bool), rec_x=jnp.zeros((n, 3), dt), rec_u=jnp.zeros((n, 3), dt),
                      rec_T=jnp.zeros(n, dt), rec_t=jnp.zeros(n, dt))
        if envelope is not None:
            st.update(env_in=inside_env(x), env_ok=jnp.zeros(n, bool), env_late=jnp.zeros(n, bool),
                      env_side=jnp.full(n, -1, jnp.int32), env_x=jnp.zeros((n, 3), dt), env_u=jnp.zeros((n, 3), dt),
                      env_T=jnp.zeros(n, dt), env_t=jnp.zeros(n, dt))
        return st

    def crossings(x, u, p, Bm, h_, z0, z1, r0, r1, sel_p, sel_f, sel_t, face, kc, sel_i, sel_o, out_i, out_o,
                  sel_r, out_r):
        """First surface crossing in the step for candidate lanes: (path to it, kind) with kind 0 for none."""
        m = x.shape[0]
        zp = jnp.where(sel_p, gp["z_plane"], jnp.where(sel_f, face, ztsda)).astype(dt)
        anyz = sel_p | sel_f | sel_t
        sz = SJ.to_plane(x, u, p, q, Bm, zp, jnp.where(anyz, h_, 0.0), unroll)
        sz = jnp.where(anyz, sz, jnp.inf)
        rz = radial(SJ.helix(x, u, p, q, Bm, jnp.where(jnp.isfinite(sz), sz, 0.0))[0])
        s_ev, kind = h_, jnp.zeros(m, jnp.int32)

        def take(sel, sv, kd, s_ev, kind):
            better = sel & jnp.isfinite(sv) & (sv < s_ev)
            return jnp.where(better, sv, s_ev), jnp.where(better, kd, kind)
        s_ev, kind = take(sel_p, sz, 1, s_ev, kind)
        s_ev, kind = take(sel_f & ~sel_p & (rz >= frin[kc]) & (rz <= frout[kc]), sz, 2, s_ev, kind)
        ri, ro = gp["ipa_r"], gp["ipa_ro"]
        anys = sel_i | sel_o
        r_ipa = W(out_i, ri, ro)
        off_o = W(out_o, 0.0, gp["opa_t"])
        ss = bisect(x, u, p, Bm, jnp.where(anys, h_, 0.0), lambda z: W(sel_i, r_ipa, opa_rin(z) + off_o))
        zs = SJ.helix(x, u, p, q, Bm, ss)[0][:, 2]
        s_ev, kind = take(sel_i & (zs >= gp["ipa_z0"]) & (zs <= gp["ipa_z1"]), ss, 3, s_ev, kind)
        if t_ring >= 0:
            rri, rro = gp["ring_ri"], gp["ipa_r"]
            sr = bisect(x, u, p, Bm, jnp.where(sel_r, h_, 0.0), lambda z: W(out_r, rri, rro))
            zrr = SJ.helix(x, u, p, q, Bm, sr)[0][:, 2]
            okr = jnp.zeros(m, bool)
            for za, zb in zr:
                okr = okr | ((zrr >= za) & (zrr <= zb))
            s_ev, kind = take(sel_r & okr, sr, 8, s_ev, kind)
        s_ev, kind = take(sel_o & (zs >= gp["opa_z0"]) & (zs <= gp["opa_z1"]), ss, 4, s_ev, kind)
        s_ev, kind = take(sel_t & ~sel_p & ~sel_f & (rz >= gp["tsda_rin"]) & (rz <= gp["tsda_rout"]), sz, 5, s_ev, kind)
        return s_ev, kind

    def vacuum(maps, st, m_cand):
        """One helix step for live lanes in vacuum. Lanes whose step may cross a surface are solved in a gathered
        sub-batch of m_cand lanes (the others of them wait one iteration, unchanged); lanes that reach a layer get
        their slab frame. Returns the new state and the entering mask."""
        x, u, T = st["x"], st["u"], st["T"]
        vac = (st["fate"] == C.LIVE) & ~st["inl"]
        n = x.shape[0]
        p = _mom(T)
        B0 = _field(maps, const_field, x)
        Bm = _field(maps, const_field, SJ.helix(x, u, p, q, B0, jnp.full(n, 0.5 * h, dt))[0])
        hh = jnp.full(n, h, dt)
        xe = SJ.helix(x, u, p, q, Bm, hh)[0]
        z0, z1 = x[:, 2], xe[:, 2]
        zlo, zhi = jnp.minimum(z0, z1), jnp.maximum(z0, z1)
        r0, r1 = radial(x), radial(xe)
        sel_p = (z0 < gp["z_plane"]) & (z1 >= gp["z_plane"])
        up = z1 > z0
        k = jnp.where(up, jnp.searchsorted(face_up, z0 + eps, side="left", method="compare_all"),
                      jnp.searchsorted(face_dn, z0 - eps, side="right", method="compare_all") - 1)
        kc = jnp.clip(k, 0, nf - 1).astype(jnp.int32)
        face = jnp.where(up, face_up[kc], face_dn[kc])
        sel_f = (k >= 0) & (k < nf) & jnp.where(up, face <= z1, face >= z1)
        sel_t = (z0 > ztsda) & (z1 <= ztsda)
        ri, ro = gp["ipa_r"], gp["ipa_ro"]
        out_i, inn_i = (r0 < ri) & (r1 >= ri), (r0 > ro) & (r1 <= ro)
        sel_i = (out_i | inn_i) & (zhi >= gp["ipa_z0"]) & (zlo <= gp["ipa_z1"])
        rc0, rc1 = opa_rin(z0), opa_rin(z1)
        out_o = (r0 < rc0) & (r1 >= rc1)
        sel_o = (out_o | ((r0 > rc0 + gp["opa_t"]) & (r1 <= rc1 + gp["opa_t"]))) & (zhi >= gp["opa_z0"]) & \
            (zlo <= gp["opa_z1"]) & ~sel_i
        if t_ring >= 0:
            rri, rro = gp["ring_ri"], gp["ipa_r"]
            out_r = (r0 < rri) & (r1 >= rri)
            near = jnp.zeros(n, bool)
            for za, zb in zr:
                near = near | ((zhi >= za) & (zlo <= zb))
            sel_r = (out_r | ((r0 > rro) & (r1 <= rro))) & near
        else:
            out_r = sel_r = jnp.zeros(n, bool)
        cand = vac & (sel_p | sel_f | sel_t | sel_i | sel_o | sel_r)
        idx, ic, ok, chosen = gather(cand, m_cand)
        stall = cand & ~chosen
        g = lambda a: a[ic]
        s_c, k_c = crossings(g(x), g(u), g(p), g(Bm), g(hh), g(z0), g(z1), g(r0), g(r1), g(sel_p) & ok,
                             g(sel_f) & ok, g(sel_t) & ok, g(face), g(kc), g(sel_i) & ok, g(sel_o) & ok, g(out_i),
                             g(out_o), g(sel_r) & ok, g(out_r))
        s_ev = hh.at[idx].set(s_c, mode="drop")
        kind = jnp.zeros(n, jnp.int32).at[idx].set(k_c, mode="drop")
        free = (kind == 0) & ~stall
        kind = jnp.where(free & (z1 < gp["z_up"]), 6, kind)
        kind = jnp.where(free & (kind == 0) & ((r1 > gp["r_wall"]) | ((z1 < gp["z_ds"]) & (r1 > gp["r_ts"]))), 7, kind)
        kind = jnp.where(free & (kind == 0) & (z1 >= gp["coll5_z0"]) & (z1 <= gp["coll5_z1"]) &
                         (r1 > gp["coll5_rin"]), 5, kind)
        moved = vac & ~stall
        s_ev = jnp.where(moved, s_ev, 0.0)
        kind = jnp.where(vac, kind, 0)
        xn, un = SJ.helix(x, u, p, q, Bm, s_ev)
        xn = jnp.where(moved[:, None], xn, x)
        un = jnp.where(moved[:, None], un, u)
        new = dict(st)
        if z_record is not None:
            crec = moved & ~st["rec_ok"] & ((z0 - z_record) * (xn[:, 2] - z_record) <= 0) & (z0 != z_record)
            srec = SJ.to_plane(x, u, p, q, Bm, jnp.full(n, z_record, dt), jnp.where(crec, s_ev, 0.0), unroll)
            fin = crec & jnp.isfinite(srec)
            xr, ur = SJ.helix(x, u, p, q, Bm, jnp.where(fin, srec, 0.0))
            new["rec_ok"] = st["rec_ok"] | fin
            new["rec_x"] = jnp.where(fin[:, None], xr, st["rec_x"])
            new["rec_u"] = jnp.where(fin[:, None], ur, st["rec_u"])
            new["rec_T"] = jnp.where(fin, T, st["rec_T"])
            new["rec_t"] = jnp.where(fin, st["t"] + srec / (cms * jnp.maximum(_beta(T), 1e-6)), st["rec_t"])
        if envelope is not None:
            new = record_envelope(st, new, x, u, p, Bm, T, s_ev, xn, vac, moved, m_cand)
        new["x"], new["u"] = xn, un
        new["s"] = st["s"] + s_ev
        new["t"] = st["t"] + s_ev / (cms * jnp.maximum(_beta(T), 1e-6))
        new["nvac"] = st["nvac"] + moved
        new["nstall"] = st["nstall"] + stall
        fate = st["fate"]
        for kd, fv in ((1, C.PLANE), (5, C.ABSORBED), (6, C.UPSTREAM), (7, C.WALL)):
            fate = jnp.where(kind == kd, fv, fate)
        enter = (kind == 2) | (kind == 3) | (kind == 4) | (kind == 8)
        new["fate"] = jnp.where(moved & ~enter & (fate == C.LIVE) & (new["s"] > s_max), C.LOOPER, fate)
        # slab frames, entry points and fields of the entering lanes (all among the gathered candidates)
        ty = jnp.where(kind == 2, ftype[kc], jnp.where(kind == 3, t_ipa, jnp.where(kind == 4, t_opa, t_ring)))
        ty = ty.astype(jnp.int32)
        ent_c = g(enter) & ok
        e1, e2, nn, entry, dloc, Bl = frames(maps, xn[ic], un[ic], g(T), g(ty), g(kc))
        put = lambda old, v: old.at[jnp.where(ent_c, idx, n)].set(v, mode="drop")
        new.update(e1=put(st["e1"], e1), e2=put(st["e2"], e2), en=put(st["en"], nn), xent=put(st["xent"], entry),
                   Bl=put(st["Bl"], Bl), Tin=jnp.where(enter, T, st["Tin"]), lty=jnp.where(enter, ty, st["lty"]))
        dfull = put(jnp.zeros((n, 3), dt), dloc)
        return new, enter, dfull

    def step(maps, key, st, m_cand, m_slab):
        live = st["fate"] == C.LIVE
        # slab step for up to m_slab lanes inside a layer (gathered), then the exits back to the global frame
        sl = st["slab"]
        act = live & st["inl"]
        idx, ic, ok, chosen = gather(act, m_slab)
        sub = {k: (v if k == "it" else v[ic]) for k, v in sl.items()}
        sub["exited"] = sub["exited"] | ~ok
        sub = lax.cond(jnp.any(act), lambda s: SJ.lane_step(key, lt, st["lty"][ic], s, st["Bl"][ic], positron=positron, msc=msc,
                                                            unroll=unroll),
                       lambda s: {**s, "it": s["it"] + 1}, sub)
        sl = {k: (sub[k] if k == "it" else sl[k].at[idx].set(sub[k], mode="drop")) for k in sl}
        stepped = act & chosen
        done = stepped & (sl["stopped"] | sl["exited"])
        lp, dn = sl["x"], sl["d"]
        xg = st["xent"] + lp[:, :1] * st["e1"] + lp[:, 1:2] * st["e2"] + lp[:, 2:3] * st["en"]
        ug = dn[:, :1] * st["e1"] + dn[:, 1:2] * st["e2"] + dn[:, 2:3] * st["en"]
        ug = ug / jnp.linalg.norm(ug, axis=1, keepdims=True)
        T1 = sl["T"]
        stop = sl["stopped"] | (T1 <= 0)
        path = jnp.where(done, sl["path"], 0.0)
        bm = jnp.maximum(0.5 * (_beta(st["Tin"]) + _beta(T1)), 1e-6)
        st = dict(st, slab=sl, x=jnp.where(done[:, None], xg, st["x"]), u=jnp.where(done[:, None], ug, st["u"]),
                  T=jnp.where(done, T1, st["T"]), s=st["s"] + path, t=st["t"] + path / (cms * bm),
                  cnt=st["cnt"] + (done[:, None] & (jnp.arange(NCOUNT) == counter_d[st["lty"]][:, None])),
                  fate=jnp.where(done & stop, C.STOPPED, st["fate"]), inl=st["inl"] & ~done,
                  nslab=st["nslab"] + stepped)
        st, enter, dloc = vacuum(maps, st, m_cand)
        new = SJ.lane_state(st["T"], dloc, jnp.zeros_like(st["T"]), Ltype[st["lty"]], positron=positron)
        sl = st["slab"]
        sl = {k: (v if k == "it" else jnp.where(enter.reshape((-1,) + (1,) * (v.ndim - 1)), new[k], v))
              for k, v in sl.items()}
        sl["exited"] = jnp.where(enter, new["exited"], sl["exited"] | ~st["inl"])
        return dict(st, slab=sl, inl=st["inl"] | enter)

    return init, step


OUT_FIELDS = ("fate", "x", "u", "T", "t", "s", "cnt", "nvac", "nslab", "nstall")
REC_FIELDS = ("rec_ok", "rec_x", "rec_u", "rec_T", "rec_t")
ENV_FIELDS = ("env_ok", "env_late", "env_side", "env_x", "env_u", "env_T", "env_t")


@jax.jit
def _merge(st, new, mask):
    """Lanes in mask take the state `new` (refill); scalars (the slab iteration count) stay."""
    def m(a, b):
        return a if a.ndim == 0 else jnp.where(mask.reshape((-1,) + (1,) * (a.ndim - 1)), b, a)
    return jax.tree_util.tree_map(m, st, new)


@partial(jax.jit, donate_argnums=(0,))
def _copy_out(final, st, src, dst):
    """final[f][dst] = st[f][src] for every output field, at a power-of-two index count: padding entries carry an
    out-of-range dst and are dropped (one device call per launch, compiled per bucket size, not per count)."""
    return {f: final[f].at[dst].set(st[f][src], mode="drop") for f in final}


def transport(key, geom, field, x0, u0, p0, t0, h=10.0, s_max=30000.0, msc=True, layer_field=True, z_record=None,
              shell_curvature=True, dtype=np.float64, chunk=256, min_bucket=64, cand_frac=0.125, slab_frac=0.5,
              unroll=False, lanes=None, shrink=2, stats=None, device_out=False, positron=False, envelope=None):
    """cechain.transport on the device. key: jax.random key; field: a constant 3-vector [T] or a tuple of device
    FieldMaps (device_maps). chunk: iterations per launch; between launches finished lanes are copied out and, while
    starts remain, refilled with new starts (lanes: lane count, a power of two, default all starts at once); then
    the live lanes are compacted into power-of-two buckets of at least min_bucket lanes, once they fit in 1/shrink of
    the current bucket (each bucket size compiles once: on a GPU, where an iteration costs about the same at any
    lane count, a large shrink saves compiles). cand_frac, slab_frac: sizes
    of the gathered crossing and slab sub-batches as fractions of the bucket; unroll (opt-in): fixed-trip loops
    unrolled (fewer device launches per iteration on a GPU). Returns cechain.Result (NumPy, float64) with per-lane
    vacuum steps, slab steps and waits (nvac, nslab, nstall). stats (dict): filled with iterations, rounds and
    lane-iterations. device_out (opt-in): the per-lane outputs are gathered on the device and returned as device
    arrays (same values; the host reads only the lane fates between launches). positron (opt-in): carry positrons
    (charge +1, positron layer tables), as cechain.transport(positron=True). envelope (opt-in): (radius, z low,
    z high) [mm] of a cylinder about the DS axis, e.g. around the stopping target; each lane that starts inside it
    gets the state of its first exit (Result env_ok, env_x, env_u, env_T, env_t, env_side: 0 upstream face, 1
    downstream face, 2 radius, 3 late: found outside at a vacuum step's start, e.g. after leaving through a slab,
    with that state; env_late). Lanes that end inside (stopped) have env_ok False. Off by default: nothing else
    changes, with or without it (the record reads the step, it does not alter it)."""
    dt = np.dtype(dtype)
    if envelope is not None:
        envelope = tuple(float(v) for v in envelope)
        if len(envelope) != 3 or not envelope[0] > 0 or not envelope[1] < envelope[2]:
            raise ValueError(f"envelope must be (radius > 0, z low, z high > z low), not {envelope}")
    maps, const = (tuple(field), None) if isinstance(field, (tuple, list)) and field and \
        isinstance(field[0], FM.FieldMap) else ((), np.asarray(field, float))
    layout, garr = geometry_inputs(geom, dt, bool(msc), bool(positron))
    init, run = _build(layout, dt, float(h), float(s_max), bool(msc), bool(layer_field), bool(shell_curvature),
                       None if z_record is None else float(z_record), unroll, const, bool(positron), envelope)
    env = (maps, garr)
    b = geom.beam
    x = np.array(x0, float)
    u = np.array(u0, float)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    n = x.shape[0]
    T = np.sqrt(np.broadcast_to(np.asarray(p0, float), (n,)) ** 2 + ME ** 2) - ME
    t = np.array(np.broadcast_to(np.asarray(t0, float), (n,)), float)
    k0 = G.foil_index(b, x[:, 0], x[:, 1], x[:, 2], tol=1e-3).astype(np.int32)
    kc = np.clip(k0, 0, b.foil_z.size - 1)
    L = 2 * b.foil_ht[kc]
    zl = np.clip(np.where(u[:, 2] >= 0, x[:, 2] - (b.foil_z[kc] - b.foil_ht[kc]),
                          (b.foil_z[kc] + b.foil_ht[kc]) - x[:, 2]), 0.0, L)
    pow2 = lambda k: max(min_bucket, 1 << int(np.ceil(np.log2(max(k, 1)))))
    m = pow2(n if lanes is None else min(n, lanes))

    def block(slots, ids):
        """init state of m lanes: start ids in slots, copies of the first start elsewhere (inert after merging)."""
        j = np.full(m, ids[0])
        j[slots] = ids
        return init(env, jnp.asarray(x[j], dt), jnp.asarray(u[j], dt), jnp.asarray(T[j], dt), jnp.zeros(m, dt),
                    jnp.asarray(k0[j]), jnp.asarray(zl[j], dt))
    first = np.arange(min(n, m))
    st = block(first, first)
    st["fate"] = jnp.where(jnp.arange(m) >= first.size, C.LOOPER, st["fate"])   # padding lanes are inert
    idx = np.concatenate([first, np.full(m - first.size, -1)])
    nxt = first.size
    fields = OUT_FIELDS + (REC_FIELDS if z_record is not None else ()) + (ENV_FIELDS if envelope is not None else ())
    ints = ("fate", "cnt", "rec_ok", "nvac", "nslab", "nstall", "env_ok", "env_late", "env_side")
    if device_out:
        final = {f: jnp.zeros((n,) + tuple(st[f].shape[1:]), st[f].dtype) for f in fields}
    else:
        final = {f: np.zeros((n,) + tuple(st[f].shape[1:]), np.asarray(st[f]).dtype if f in ints else np.float64)
                 for f in fields}
    rounds = iters = lane_it = refills = 0
    timeline = []
    while True:
        nb = idx.size
        tr = time.time()
        i, st = run(env, jax.random.fold_in(key, rounds), st, jnp.int32(chunk),
                    max(1, min(nb, int(np.ceil(cand_frac * nb)))), max(1, min(nb, int(np.ceil(slab_frac * nb)))))
        i = int(i)
        timeline.append((nb, i, round(time.time() - tr, 3)))
        rounds += 1
        iters += i
        lane_it += i * nb
        live = np.asarray(st["fate"]) == C.LIVE
        fin = np.flatnonzero((idx >= 0) & ~live)
        if fin.size:
            if device_out:                                             # padded: no shape depends on fin.size
                kb = pow2(fin.size)
                src = np.zeros(kb, np.int32)
                src[:fin.size] = fin
                dst = np.full(kb, n, np.int32)
                dst[:fin.size] = idx[fin]
                final = _copy_out(final, {f: st[f] for f in fields}, jnp.asarray(src), jnp.asarray(dst))
            else:
                fd = jnp.asarray(fin)
                for f in fields:
                    final[f][idx[fin]] = np.asarray(st[f][fd])
            idx[fin] = -1
        if nxt < n:                                                    # refill free lanes with new starts
            free = np.flatnonzero(idx < 0)
            k = min(free.size, n - nxt)
            if k:
                ids = np.arange(nxt, nxt + k)
                mask = np.zeros(m, bool)
                mask[free[:k]] = True
                st = _merge(st, block(free[:k], ids), jnp.asarray(mask))
                idx[free[:k]] = ids
                nxt += k
                refills += 1
            continue
        keep = np.flatnonzero(live & (idx >= 0))
        if keep.size == 0:
            break
        mb = pow2(keep.size)
        if mb * shrink <= idx.size:
            sel = np.concatenate([keep, np.full(mb - keep.size, keep[0])])
            sd = jnp.asarray(sel)
            st = jax.tree_util.tree_map(lambda a: a[sd] if getattr(a, "ndim", 0) > 0 else a, st)
            st["fate"] = jnp.where(jnp.arange(mb) >= keep.size, C.LOOPER, st["fate"])   # no size-dependent scatter
            idx = np.concatenate([idx[keep], np.full(mb - keep.size, -1)])
            m = mb
    if stats is not None:
        stats.update(iterations=iters, rounds=rounds, refills=refills, lane_iterations=lane_it,
                     lanes=int(pow2(n if lanes is None else min(n, lanes))), timeline=timeline)
    c = final["cnt"]
    if device_out:
        t = jnp.asarray(t, final["t"].dtype)
    # the device accumulates the time since the start (small, so float32 rounding does not bias it); t0 added here
    res = dict(fate=final["fate"].astype(jnp.int32 if device_out else int), x=final["x"], u=final["u"], T=final["T"],
               t=t + final["t"],
               path=final["s"], nfoil=c[:, 0].astype(int), nipa=c[:, 1].astype(int), nopa=c[:, 2].astype(int),
               nring=c[:, 3].astype(int), nvac=final["nvac"].astype(int), nslab=final["nslab"].astype(int),
               nstall=final["nstall"].astype(int))
    if z_record is not None:
        res.update(rec_ok=final["rec_ok"], rec_x=final["rec_x"], rec_u=final["rec_u"], rec_T=final["rec_T"],
                   rec_t=(jnp if device_out else np).where(final["rec_ok"], t + final["rec_t"], 0.0))
    if envelope is not None:
        res.update(env_ok=final["env_ok"], env_late=final["env_late"], env_side=final["env_side"],
                   env_x=final["env_x"], env_u=final["env_u"], env_T=final["env_T"],
                   env_t=(jnp if device_out else np).where(final["env_ok"], t + final["env_t"], 0.0))
    return C.Result(**res)
