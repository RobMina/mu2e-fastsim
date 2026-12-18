"""Device (JAX) twin of the field-on tracker transport of electrons: fieldsteps.transport with the electron loss model.

Opt-in. trkfastsim.sim.fieldsteps (NumPy) stays the default and the reference. This module runs the same chord
transport on the device for electrons (fieldsteps.electron_loss, no single-scattering tail), from start states that are
already device arrays (e.g. the conversion-electron chain's tracker-entry states), and leaves the StrawGasSteps on the
device as fixed-shape per-track record buffers. Per chord, as fieldsteps.transport:

  * chord of the local helix, field at the helix midpoint, length min(chord_mm, sqrt(8 rho sagitta_mm));
  * straw gas crossings of the chord (candidate panels by z, then their 96 straws), the wall chord (outer cylinder
    minus gas), the wire and plating chords at the closest approach;
  * opt-in `complete_outer_wall` (Tracker): the wall material is the complete outer-minus-gas wall of every
    crossed straw, wall-only chords included (fieldsteps.transport(complete_outer_wall=True), fieldwall.WallIndex);
    the default keeps the gas-gated wall of the K_CHORD gas crossings;
  * the support column of the coaxial shells (exact z clipping, phi sectors by the same nsub-point sampling as
    world.CoaxialShells.column), only for chords that reach the smallest shell radius;
  * energy loss per material at the chord-start momentum: restricted Moller + Seltzer-Berger mean with Urban
    fluctuations (eloss_jax.sample_loss_electron), deltas above E_CUT (Poisson count, G4MollerBhabha transfer) and
    brem photons above E_CUT (free paths at the running energy, inverse-CDF photon energy), as fieldsteps.electron_loss;
  * Highland core kink at the chord end (cumulative x/X0, lever-arm moments), angle capped at 0.5 rad;
  * a gas crossing cut by a chord end continues on the next chord (one record per passage through a straw).

Rows follow fieldsteps._merge_rows: entry/exit points, summed gas path, mean of the entry and exit momentum vectors,
width, shape, ionisation type, time at the gas entry, the deposited eIon sampled once per passage (Moller mean below
the tracker delta cut, Urban fluctuations: fieldsteps.electron_gas_eion). Positions in the detector frame.

Statistically equivalent to the NumPy transport, not identical per seed (independent random streams). With the loss
and scattering switched off (`eloss=False, msc=False`) the crossings are deterministic and agree with NumPy run the
same way to rounding. dtype float64 (default) or float32: positions are kept in the detector frame (relative to
the tracker origin), so float32 resolves the straws to ~1e-4 mm. Fixed shapes: every cap is counted (overflow statistics must be 0):
  P_CAP candidate panels per chord, STRAW_WINDOW straws per candidate panel, K_CHORD crossings per chord, R_CAP
  records per track, the gathered support
  sub-batch (lanes beyond it wait one iteration unchanged), ND deltas and NB brem photons per material and chord.
"""
import time
from functools import partial
from typing import NamedTuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from mu2efastsim import ebrem, eioni, eloss, eloss_jax, materials
from mu2efastsim import eslab_jax as SJ
from hepsimkernels import ehelix_jax as HJ, field_jax as FJ, msc_jax as MJ, transport_jax as TJ

from trkfastsim import crossings
from trkfastsim.sim import fieldsteps as fs
from trkfastsim.sim import steps as st

jax.config.update("jax_enable_x64", True)

ME = eloss.ME
KB = 0.299792458                      # MeV/c per (T mm)
CMM = fs.C_MM_PER_NS
P_CAP = 4        # candidate panel boxes per chord (Run 1A: at most 3 overlap a 10 mm chord in z)
K_CHORD = 8      # gas crossings kept per chord
STRAW_WINDOW = 16   # straws tested per candidate panel and chord (the panel's straws sorted across the panel)
R_CAP = 256      # records (merged passages) per track
ND, NB = 4, 4    # deltas and brem photons per (track, material) and chord: thin straw materials
ND_SUP, NB_SUP = 24, 32   # the same for the support pieces (up to a chord of solid metal)
SUP_PAIRS = 4    # support (track, material) pairs per gathered lane, on average
SUP_FRAC = 0.125 # lanes per iteration that may take the support column (others wait one iteration)
PAIRS = 6        # (track, material) pairs with material per lane and chord, on average over the bucket
UNROLL = True    # unroll the samplers' fixed-trip loops inside the chord loop (a device loop trip costs a predicate
                 # read per trip on a GPU; unrolled, the chord compiles once into fewer, larger kernels)
MERGE_TOL_F32 = 0.02   # [mm] float32: continuation of a gas crossing on the next chord (path rounding ~5e-4 mm at 5 m)
LIVE, LEFT, STOPPED, CAPPED = -1, 0, 1, 2
POS_TABLES = ("dedx", "sig_d", "sig_b", "brem_x")   # per-material tables with a positron twin (p_*)
ROWS_BATCH = 8192   # tracks per batch of the step rows (_rows): bounds their temporary storage


class Cfg(NamedTuple):
    """Static configuration (hashable)."""
    chord_mm: float
    sagitta_mm: float
    max_path_mm: float
    r_in: float
    r_out: float
    f_metal: float
    rw: float
    rw_in: float
    m_sup: int
    nsub: int
    rflag: float
    zcap: tuple          # per shell group: z-intervals one chord can overlap
    smax: tuple          # per shell group: shells per z-interval
    grmin: tuple         # per shell group: inner and outer radius [mm]
    grmax: tuple
    eloss: bool
    msc: bool
    bnomc: float
    pstraw: float
    complete_wall: bool = False   # opt-in: the complete outer-minus-gas wall of every crossed straw (fieldwall)
    positron: bool = False        # opt-in (transport(positron=True)): charge +1 and the positron loss tables
    eloss_rounds: int = eloss_jax.K_POISSON   # Poisson rounds of the Urban loss sampler (eloss_jax K_POISSON); fewer: approximation
                                  # eloss_poisson_rounds (a count is capped at rounds)
    p_cap: int = P_CAP            # candidate panels per chord (more for chords longer than 10 mm)
    k_chord: int = K_CHORD        # gas crossings kept per chord (more for chords longer than 10 mm)
    material_every: int = 1       # opt-in (approximation tracker_material_steps): energy loss and scattering applied
                                  # once per this many chords, on the material lengths summed over them
    field_mode: str = "map"       # opt-in "uniform" (approximation tracker_field): the nominal field everywhere
    loss_f32: bool = False        # opt-in (approximation tracker_loss_dtype): float32 loss sampling in float64
    reach_r: float = 0.0          # opt-in (approximation tracker_reach): tracks whose entry helix stays inside this
                                  # radius [mm] (no straw within reach) are not transported


def _shell_groups(coax, mi, origin, chord_mm):
    """Per coaxial group (numpy): unique z-intervals sorted by z0 (detector frame), their running max z1 and the
    shells of each interval (phi0, dphi, full ring, material index), as steps_jax.DeviceInterior."""
    out = []
    zc = coax.c[2] - origin[2]
    for g in coax.groups:
        pairs = np.c_[g["z0"], g["z1"]]
        uz, inv = np.unique(pairs, axis=0, return_inverse=True)
        inv = inv.ravel()
        members = [np.flatnonzero(inv == q) for q in range(len(uz))]
        smax = max(len(m) for m in members)
        n = len(uz)
        P0, DP = np.zeros((n, smax)), np.full((n, smax), -1.0)
        FULL, MAT = np.zeros((n, smax), bool), np.zeros((n, smax), np.int32)
        for q, mem in enumerate(members):
            P0[q, :len(mem)] = g["p0"][mem]
            DP[q, :len(mem)] = g["dp"][mem]
            FULL[q, :len(mem)] = g["dp"][mem] >= 2 * np.pi - 1e-9
            MAT[q, :len(mem)] = [mi[str(m)] for m in g["mat"][mem]]
        # most intervals one chord (z extent <= chord_mm) overlaps, from a sweep over the interval edges
        edges = np.unique(np.r_[uz[:, 0], uz[:, 1]])
        zcap = 2
        for z in edges:
            zcap = max(zcap, int(((uz[:, 0] < z + chord_mm + 1.0) & (uz[:, 1] > z - chord_mm - 1.0)).sum()))
        out.append(dict(rmin=float(g["rmin"]), rmax=float(g["rmax"]), Z0=uz[:, 0] + zc, Z1=uz[:, 1] + zc,
                        ZRUN=np.maximum.accumulate(uz[:, 1]) + zc, P0=P0, DP=DP, FULL=FULL, MAT=MAT,
                        zcap=zcap, smax=smax))
    return out


def _material_tables(mats, dt, positron=False):
    """Per material on the eslab_jax ln T grid: continuous restricted loss (Moller, or Bhabha for positrons, +
    Seltzer-Berger below E_CUT), delta and brem cross sections above E_CUT, brem photon inverse CDF; MatConsts; 1/X0."""
    lnt, T = SJ._grid()
    cut = fs.E_CUT_MEV
    pos = bool(positron)
    dedx = np.stack([eioni.dedx_restricted(m, T, cut, pos) + ebrem.dedx_restricted(m, T, cut, pos) for m in mats])
    sig_d = np.stack([eioni.xsec_per_mm(m, T, cut, pos) for m in mats])
    sig_b = np.stack([ebrem.xsec_per_mm(m, T, cut, pos) for m in mats])
    brem_x = np.stack([SJ._brem_inverse_cdf(m, T, cut, pos) for m in mats])
    cs = [eloss_jax.consts(m) for m in mats]
    mc = eloss_jax.MatConsts(*(jnp.asarray(np.array([getattr(c, f) for c in cs]), dt)
                               for f in eloss_jax.MatConsts._fields))
    invx0 = np.array([1.0 / eloss.radiation_length_mm(m) for m in mats])
    return dict(lnt0=float(lnt[0]), dlnt=float(lnt[1] - lnt[0]), dedx=dedx, sig_d=sig_d, sig_b=sig_b,
                brem_x=brem_x, invx0=invx0), mc


def _panel_windows(geom, straws_of, origin):
    """Per panel: the across-panel direction v (perpendicular to the straws, in the panel), a reference point, the
    straws' offsets along v sorted (and their indices), and the margin that bounds how far a straw axis drifts in v
    over its length (alignment tilts). A chord can only cross a straw whose offset lies within the chord's own v
    extent widened by the straw's outer radius and that margin."""
    P, S = straws_of.shape
    vdir, ref, vals, idxs, margin = np.zeros((P, 3)), np.zeros((P, 3)), np.zeros((P, S)), np.zeros((P, S), np.int32), \
        np.zeros(P)
    for p in range(P):
        js = straws_of[p]
        a = geom.dir[js].mean(0)
        a /= np.linalg.norm(a)
        m = geom.mid[js] - origin
        c = m.mean(0)
        d = m - c
        d -= (d @ a)[:, None] * a
        _, _, vt = np.linalg.svd(d, full_matrices=False)
        v = vt[0] - (vt[0] @ a) * a
        v /= np.linalg.norm(v)
        off = d @ v
        o = np.argsort(off, kind="stable")
        vdir[p], ref[p], vals[p], idxs[p] = v, c, off[o], js[o]
        margin[p] = float(np.max(np.abs(geom.dir[js] @ v) * geom.halflen[js])) + 1e-3
    return dict(pv_dir=vdir, pv_ref=ref, pv_val=vals, pv_straw=idxs, pv_margin=margin)


class Tracker:
    """Device tables of the tracker for the field transport: straws and panels, the field grid, the envelope, the
    support shells and the material tables. Built once per geometry and process (host, a few seconds)."""

    THIN = (materials.MYLAR, materials.ALUMINIUM_6061, None, materials.TUNGSTEN, materials.GOLD)   # None: the gas

    def __init__(self, geom, field_grid, interior, envelope, origin, bnom, chord_mm=10.0, sagitta_mm=0.02,
                 max_path_mm=30000.0, wire=True, gas=None, dtype=np.float64, eloss_on=True, msc=True,
                 complete_outer_wall=False, eloss_rounds=eloss_jax.K_POISSON, material_every=1, field_mode="map",
                 loss_f32=False, reach_margin_mm=None):
        if not isinstance(eloss_rounds, (int, np.integer)) or eloss_rounds < 1:
            raise ValueError(f"eloss_rounds must be a positive integer, not {eloss_rounds!r}")
        if (isinstance(material_every, (bool, np.bool_)) or not isinstance(material_every, (int, np.integer))
                or material_every < 1 or 256 % int(material_every)):
            raise ValueError(f"material_every must be a positive divisor of 256, not {material_every!r}")
        if field_mode not in ("map", "uniform"):
            raise ValueError(f"field_mode must be 'map' or 'uniform', not {field_mode!r}")
        if loss_f32 and np.dtype(dtype) != np.float64:
            raise ValueError("loss_f32 applies to float64 transport only")
        if reach_margin_mm is not None and not reach_margin_mm >= 0:
            raise ValueError(f"reach_margin_mm must be None or >= 0, not {reach_margin_mm!r}")
        dt = np.dtype(dtype)
        self.dt = dt
        self.origin = np.asarray(origin, float)
        org = self.origin
        gas = st.STRAW_GAS if gas is None else gas
        self.gas = gas
        coax = interior.shells.coax if interior is not None else None
        if coax is not None and coax.other:
            raise NotImplementedError("device field transport: non-coaxial tubes in the tracker interior")
        if interior is not None and interior.shells.calo is not None:
            raise NotImplementedError("device field transport: calorimeter pieces in the tracker interior")
        sup_names = sorted({str(m) for g in coax.groups for m in g["mat"]}) if coax is not None else []
        self.sup_names = sup_names
        thin = [gas if m is None else m for m in self.THIN]
        mats = [materials.get(m) for m in sup_names] + thin
        self.mats = mats
        m_sup = len(sup_names)
        tabs, self.mc = _material_tables(mats, dt)
        ptabs, _ = _material_tables(mats, dt, positron=True)      # transport(positron=True): the p_* tables
        tabs.update({"p_" + k: ptabs[k] for k in POS_TABLES})
        # the deposited eIon in the gas: Moller (Bhabha) restricted below the tracker delta cut
        lnt, Tg = SJ._grid()
        self.tcut_gas = st.delta_cut_mev(gas)
        tabs["gas_dedx"] = eioni.dedx_restricted(gas, Tg, self.tcut_gas)
        tabs["p_gas_dedx"] = eioni.dedx_restricted(gas, Tg, self.tcut_gas, True)
        self.gas_mc = eloss_jax.consts(gas)
        groups = _shell_groups(coax, {m: i for i, m in enumerate(sup_names)}, org, chord_mm) if coax is not None else []
        lo, hi, straws_of = crossings.panel_index(geom)
        order = np.argsort(lo[:, 2], kind="stable")
        r_in = geom.radius
        r_out = geom.wall_rmax if geom.wall_rmax is not None else r_in + 0.015
        f_metal = min(max(geom.metal_t / max(r_out - r_in, 1e-9), 0.0), 1.0)
        rw, rw_in = (geom.wire_r, max(geom.wire_r - geom.wire_plate_t, 0.0)) if wire else (0.0, 0.0)
        lo_d, hi_d = lo - org, hi - org
        T = dict(smid=geom.mid - org, sdir=geom.dir, shalf=geom.halflen, plo=lo_d[order], phi=hi_d[order],
                 plo_z=lo_d[order, 2], pstraws=straws_of[order].astype(np.int32),
                 sid=np.asarray(geom.sid, np.int32), plane=np.asarray(geom.plane, np.int32),
                 panel=np.asarray(geom.panel, np.int32), straw=np.asarray(geom.straw, np.int32),
                 upanel=np.asarray(geom.upanel, np.int32))
        self.pwidth = float((hi[:, 2] - lo[:, 2]).max())
        # per panel (in plo_z order): straws sorted by their offset across the panel, for the straw window
        T.update(_panel_windows(geom, straws_of[order], org))
        flo, fd, fn, fB = field_grid
        T.update(flo=np.asarray(flo, float) - org, fd=np.asarray(fd, float), fB=np.asarray(fB, float))
        self.fn = tuple(int(v) for v in fn)
        env = envelope
        T.update(env_axis=np.asarray(env.axis, float) - org[:2])
        self.env = (float(env.r), float(env.z0 - org[2]), float(env.z1 - org[2]))
        T.update({k: v for k, v in tabs.items() if k not in ("lnt0", "dlnt")})
        self.lnt0, self.dlnt = tabs["lnt0"], tabs["dlnt"]
        if coax is not None:
            T.update(sc=coax.c - org, se1=coax.e1, se2=coax.e2, sax=coax.a)
        bnom = np.asarray(bnom, float)
        bmag = float(np.linalg.norm(bnom))
        T.update(bdir=bnom / bmag if bmag > 0 else np.array([0.0, 0.0, 1.0]))
        if field_mode == "uniform":                  # approximation tracker_field: the nominal field vector
            T.update(bnom=bnom)
        self.T = {k: (jnp.asarray(v, dt) if np.asarray(v).dtype.kind == "f" else jnp.asarray(v)) for k, v in T.items()}
        if loss_f32:                                 # approximation tracker_loss_dtype: float32 copies of the loss tables
            l32 = {k: jnp.asarray(tabs[k], np.float32) for k in POS_TABLES}
            l32.update({"p_" + k: jnp.asarray(ptabs[k], np.float32) for k in POS_TABLES})
            l32["mc"] = eloss_jax.MatConsts(*(jnp.asarray(f, np.float32) for f in self.mc))
            self.T["l32"] = l32
        reach_r = 0.0
        if reach_margin_mm is not None:              # approximation tracker_reach: innermost straw surface radius
            mxy, dxy = np.asarray(geom.mid, float)[:, :2] - org[:2], np.asarray(geom.dir, float)[:, :2]
            dn = np.maximum(np.linalg.norm(dxy, axis=1), 1e-12)
            along = np.clip(-(mxy * dxy).sum(1) / dn ** 2, -np.asarray(geom.halflen, float) / dn,
                            np.asarray(geom.halflen, float) / dn)
            near = mxy + dxy * along[:, None]
            reach_r = max(float(np.hypot(near[:, 0], near[:, 1]).min()) - r_out - float(reach_margin_mm), 0.0)
        self.reach_r = reach_r
        p_cap = P_CAP if chord_mm <= 10.0 else int(np.ceil(P_CAP * chord_mm / 10.0))
        k_chord = K_CHORD if chord_mm <= 10.0 else int(np.ceil(K_CHORD * chord_mm / 10.0))
        self.groups = [{k: (jnp.asarray(v, dt) if v.dtype.kind == "f" else jnp.asarray(v))
                        for k, v in g.items() if isinstance(v, np.ndarray)} for g in groups]
        rflag = min([g["rmin"] for g in groups] + [1e9]) - 1e-3
        self.cfg = Cfg(float(chord_mm), float(sagitta_mm), float(max_path_mm), float(r_in), float(r_out),
                       float(f_metal), float(rw), float(rw_in), m_sup, int(getattr(interior, "nsub", 8)),
                       float(rflag), tuple(g["zcap"] for g in groups), tuple(g["smax"] for g in groups),
                       tuple(g["rmin"] for g in groups), tuple(g["rmax"] for g in groups),
                       bool(eloss_on), bool(msc), float(bmag * fs.ehelix.K), float(bmag * fs.ehelix.K * geom.radius),
                       bool(complete_outer_wall), eloss_rounds=int(eloss_rounds), p_cap=p_cap, k_chord=k_chord,
                       material_every=int(material_every), field_mode=str(field_mode), loss_f32=bool(loss_f32),
                       reach_r=float(reach_r))

    @classmethod
    def from_gdml(cls, gdml, field_header, origin, **kw):
        """Tracker of a GDML (straws and the support selected as fieldsteps.interior) and one G4BL field map (the DS
        map), with the nominal field at `origin`."""
        from mu2efastsim import ehelix
        from trkfastsim import geometry
        geom = geometry.from_gdml(str(gdml))
        org = np.asarray(origin, float)
        env = fs.Envelope(geom, axis_xy=org[:2])
        support = fs.interior(str(gdml), geom, env, origin=org)
        grid = ehelix.read_g4bl(field_header)
        bnom = ehelix.field_at(ehelix.grid_field(*grid), org[None])[0]
        return cls(geom, grid, support, env, org, bnom, **kw)


# --------------------------------------------------------------------------- device pieces

def _field(T, fn, x):
    """ehelix.grid_field on the device (hepsimkernels.field_jax.grid_field): trilinear on the regular grid, zero
    outside (detector frame)."""
    return FJ.grid_field(FJ.GridMap(T["flo"], T["fd"], jnp.asarray(fn), T["fB"]), x)


def _leaving(T, env, x, u):
    rv = x[:, :2] - T["env_axis"]
    r = jnp.hypot(rv[:, 0], rv[:, 1])
    ur = (rv * u[:, :2]).sum(1)
    R, z0, z1 = env
    return ((r > R) & (ur > 0)) | ((x[:, 2] < z0) & (u[:, 2] < 0)) | ((x[:, 2] > z1) & (u[:, 2] > 0))


def _straws(T, cfg, pwidth, x, c, L):
    """Gas crossings of the chords (fieldsteps.ChordIndex.crossings + _straw_pieces): per lane the K_CHORD first by
    s_in: straw index, s_in, s_out (clipped to the chord), wall, wire and plating lengths; and the overflow counts."""
    n = x.shape[0]
    z0 = jnp.minimum(x[:, 2], x[:, 2] + c[:, 2] * L)
    z1 = jnp.maximum(x[:, 2], x[:, 2] + c[:, 2] * L)
    a = jnp.searchsorted(T["plo_z"], z0 - pwidth, side="left", method="compare_all")
    b = jnp.searchsorted(T["plo_z"], z1, side="right", method="compare_all")
    npan = T["plo_z"].shape[0]
    pi = a[:, None] + jnp.arange(cfg.p_cap)[None]
    pv = pi < b[:, None]
    pover = jnp.sum(b - a > cfg.p_cap)
    pi = jnp.minimum(pi, npan - 1)
    lo, hi = T["plo"][pi], T["phi"][pi]                              # [n, P, 3]
    inv = 1.0 / jnp.where(c == 0, jnp.finfo(c.dtype).tiny, c)
    t1 = (lo - x[:, None]) * inv[:, None]
    t2 = (hi - x[:, None]) * inv[:, None]
    tin = jnp.maximum(jnp.minimum(t1, t2).max(-1), 0.0)
    tout = jnp.minimum(jnp.maximum(t1, t2).min(-1), L[:, None])
    pv = pv & (tout >= tin)
    # straw window per candidate panel: the straws whose across-panel offset lies within the chord's extent widened
    # by the outer radius and the panel's tilt margin (a necessary condition for a crossing); the same crossing
    # arithmetic as testing all 96 straws then runs on these few
    vdir, ref = T["pv_dir"][pi], T["pv_ref"][pi]                     # [n, P, 3]
    xe = x + c * L[:, None]
    va = ((x[:, None] - ref) * vdir).sum(-1)
    vb = ((xe[:, None] - ref) * vdir).sum(-1)
    R = cfg.r_out + T["pv_margin"][pi]
    vals = T["pv_val"][pi]                                           # [n, P, 96]
    lo_i = jnp.sum(vals < (jnp.minimum(va, vb) - R)[..., None], -1)
    hi_i = jnp.sum(vals <= (jnp.maximum(va, vb) + R)[..., None], -1)
    cnt = hi_i - lo_i
    wover = jnp.sum(pv & (cnt > STRAW_WINDOW))
    k = lo_i[..., None] + jnp.arange(STRAW_WINDOW)
    js = jnp.take_along_axis(T["pv_straw"][pi], jnp.minimum(k, vals.shape[-1] - 1), -1)   # [n, P, W]
    js = js.reshape(n, -1)
    sv = (pv[..., None] & (jnp.arange(STRAW_WINDOW) < cnt[..., None])).reshape(n, -1)
    mid, ax, h = T["smid"][js], T["sdir"][js], T["shalf"][js]
    w = x[:, None] - mid
    dd = c[:, None]
    da = (dd * ax).sum(-1)
    wa = (w * ax).sum(-1)
    u = dd - da[..., None] * ax
    v = w - wa[..., None] * ax
    A = (u * u).sum(-1)
    B = 2 * (u * v).sum(-1)
    vv = (v * v).sum(-1)
    C = vv - cfg.r_in ** 2
    disc = B * B - 4 * A * C
    par = A <= 1e-15
    good = jnp.where(par, C <= 0, disc > 0)
    sq = jnp.sqrt(jnp.where(good & ~par, disc, 0.0))
    A_ = jnp.where(par, 1.0, A)
    s0 = jnp.where(par, -jnp.inf, (-B - sq) / (2 * A_))
    s1 = jnp.where(par, jnp.inf, (-B + sq) / (2 * A_))
    nz = jnp.abs(da) > 1e-12
    das = jnp.where(nz, da, 1.0)
    q0, q1 = (-h - wa) / das, (h - wa) / das
    zl = jnp.where(nz, jnp.minimum(q0, q1), -jnp.inf)
    zh = jnp.where(nz, jnp.maximum(q0, q1), jnp.inf)
    inside_len = nz | (jnp.abs(wa) <= h)
    s_in, s_out = jnp.maximum(jnp.maximum(s0, zl), 0.0), jnp.minimum(s1, zh)
    keep = sv & good & inside_len & (s_out > s_in) & (s_in < L[:, None])
    wall_all = None
    if cfg.complete_wall:
        # complete wall (fieldwall.WallIndex): outer cylinder minus gas, both clipped to the chord and the straw length,
        # summed over every candidate straw of the window, so wall-only chords count and K_CHORD does not truncate it
        Ao = jnp.where(par, 1.0, A)
        Co_all = vv - cfg.r_out ** 2
        disc_o = B * B - 4 * Ao * Co_all
        good_o = jnp.where(par, Co_all <= 0, disc_o > 0)
        sq_o = jnp.sqrt(jnp.where(good_o & ~par, disc_o, 0.0))
        oa0 = jnp.where(par, -jnp.inf, (-B - sq_o) / (2 * Ao))
        oa1 = jnp.where(par, jnp.inf, (-B + sq_o) / (2 * Ao))
        oa0 = jnp.maximum(jnp.maximum(oa0, zl), 0.0)
        oa1 = jnp.minimum(jnp.minimum(oa1, zh), L[:, None])
        outer = jnp.where(sv & good_o & inside_len, jnp.clip(oa1 - oa0, 0.0, None), 0.0)
        gas_c = jnp.where(sv & good & inside_len, jnp.clip(jnp.minimum(s_out, L[:, None]) - s_in, 0.0, None), 0.0)
        wall_all = jnp.sum(jnp.clip(outer - gas_c, 0.0, None), 1)
    nk = keep.sum(1)
    kover = jnp.sum(nk > cfg.k_chord)
    key = jnp.where(keep, s_in, jnp.inf)
    neg, top = lax.top_k(-key, cfg.k_chord)                              # the K_CHORD smallest s_in, sorted
    kv = jnp.isfinite(neg)
    g = lambda arr: jnp.take_along_axis(arr, top, axis=1)
    js, s_in, s_out = g(js), g(s_in), jnp.minimum(g(s_out), L[:, None])
    A, B, vv, zl, zh, sg = g(A), g(B), g(vv), g(zl), g(zh), g(jnp.ones_like(A))
    uv = 0.5 * B
    # wall: outer cylinder minus gas, both clipped to the chord and the straw length (_straw_pieces)
    A = jnp.maximum(A, 1e-30)
    Co = vv - cfg.r_out ** 2
    sqo = jnp.sqrt(jnp.clip(B * B - 4 * A * Co, 0.0, None))
    o0 = jnp.clip((-B - sqo) / (2 * A), 0.0, L[:, None])
    o1 = jnp.clip((-B + sqo) / (2 * A), 0.0, L[:, None])
    o0, o1 = jnp.maximum(o0, zl), jnp.minimum(o1, zh)
    gas = jnp.where(kv, s_out - s_in, 0.0)
    wall = jnp.where(kv, jnp.clip(jnp.clip(o1 - o0, 0.0, None) - gas, 0.0, None), 0.0)
    sb = jnp.clip(-uv / A, -1e30, 1e30)
    bb = jnp.sqrt(jnp.clip(vv - uv ** 2 / A, 0.0, None))
    ua = jnp.sqrt(A)
    own = kv & (sb >= 0) & (sb < L[:, None]) & (gas > 0)
    wire = jnp.where(own, 2 * jnp.sqrt(jnp.clip(cfg.rw_in ** 2 - bb ** 2, 0, None)) / ua, 0.0)
    plate = jnp.where(own, 2 * jnp.sqrt(jnp.clip(cfg.rw ** 2 - bb ** 2, 0, None)) / ua, 0.0) - wire
    del sg
    out = dict(js=js, s_in=jnp.where(kv, s_in, 0.0), s_out=jnp.where(kv, s_out, 0.0), v=kv, gas=gas, wall=wall,
               wire=wire, plate=plate)
    if wall_all is not None:
        out["wall_all"] = wall_all
    return out, pover + wover, kover


def _support(T, cfg, groups, x, c, L):
    """Coaxial-shell column of the chords (world.CoaxialShells.column): [n, m_sup] path length per support material.
    Exact z clipping, phi sectors by nsub-point sampling; and the count of z-interval windows over the cap."""
    n = x.shape[0]
    dt = x.dtype
    w = x - T["sc"]
    ox, oy, oz = w @ T["se1"], w @ T["se2"], w @ T["sax"]
    dx, dy, dz = c @ T["se1"], c @ T["se2"], c @ T["sax"]
    A = dx * dx + dy * dy
    Bq = 2 * (ox * dx + oy * dy)
    r2 = ox * ox + oy * oy
    kk = ((jnp.arange(cfg.nsub) + 0.5) / cfg.nsub).astype(dt)
    out = jnp.zeros((n, cfg.m_sup), dt)
    over = jnp.int32(0)
    par = A < 1e-15
    a_ = jnp.where(par, 1.0, A)
    nzz = jnp.abs(dz) > 1e-15
    dzs = jnp.where(nzz, dz, 1.0)

    def chord(r):
        Cq = r2 - r * r
        disc = Bq * Bq - 4 * A * Cq
        ok = jnp.where(par, Cq <= 0, disc > 0)
        sq = jnp.sqrt(jnp.where(ok & ~par, disc, 0.0))
        return (jnp.where(par, -jnp.inf, (-Bq - sq) / (2 * a_)), jnp.where(par, jnp.inf, (-Bq + sq) / (2 * a_)), ok)

    for gi, g in enumerate(groups):
        zcap, rmin, rmax = cfg.zcap[gi], cfg.grmin[gi], cfg.grmax[gi]
        a0, a1, aok = chord(rmax)
        lo, hi = jnp.maximum(a0, 0.0), jnp.minimum(a1, L)
        cand = aok & (hi > lo)
        if rmin > 0:
            b0, b1, bok = chord(rmin)
            b0c, b1c = jnp.where(bok, b0, hi), jnp.where(bok, b1, hi)
        else:
            b0c = b1c = hi
        s0 = jnp.stack([lo, jnp.maximum(lo, jnp.minimum(b1c, hi))], -1)      # [n, 2]
        s1 = jnp.stack([jnp.minimum(hi, jnp.maximum(b0c, lo)), hi], -1)
        live = cand[:, None] & (s1 > s0)
        za, zb = oz[:, None] + dz[:, None] * s0, oz[:, None] + dz[:, None] * s1
        zlo, zhi = jnp.minimum(za, zb), jnp.maximum(za, zb)
        j_hi = jnp.searchsorted(g["Z0"], zhi, side="left", method="compare_all") - 1
        j_lo = jnp.searchsorted(g["ZRUN"], zlo, side="right", method="compare_all")
        W = jnp.where(live, jnp.clip(j_hi - j_lo + 1, 0, None), 0)
        over = over + jnp.sum(W > zcap).astype(jnp.int32)
        j = j_lo[..., None] + jnp.arange(zcap)                                  # [n, 2, zcap]
        jv = jnp.arange(zcap) < W[..., None]
        j = jnp.clip(j, 0, g["Z0"].shape[0] - 1)
        z0, z1 = g["Z0"][j], g["Z1"][j]
        ov = jv & (z1 > zlo[..., None])
        t0 = jnp.where(nzz[:, None, None], (z0 - oz[:, None, None]) / dzs[:, None, None], -jnp.inf)
        t1 = jnp.where(nzz[:, None, None], (z1 - oz[:, None, None]) / dzs[:, None, None], jnp.inf)
        u0 = jnp.maximum(s0[..., None], jnp.minimum(t0, t1))
        u1 = jnp.minimum(s1[..., None], jnp.maximum(t0, t1))
        ln = jnp.where(ov, jnp.clip(u1 - u0, 0, None), 0.0)                    # [n, 2, zcap]
        sm = u0[..., None] + ln[..., None] * kk                                 # [n, 2, zcap, nsub]
        ph = jnp.arctan2(oy[:, None, None, None] + dy[:, None, None, None] * sm,
                         ox[:, None, None, None] + dx[:, None, None, None] * sm)
        p0, dp, full, mat = g["P0"][j], g["DP"][j], g["FULL"][j], g["MAT"][j]   # [n, 2, zcap, smax]
        ins = jnp.mod(ph[..., None, :] - p0[..., None], 2 * np.pi) <= dp[..., None]   # [n, 2, zcap, smax, nsub]
        sector = ~full & (ln[..., None] > 0)
        frac = jnp.where(sector, jnp.mean(ins, -1), 1.0)
        val = jnp.where(dp >= 0, ln[..., None] * frac, 0.0)                     # padded shells: dp = -1
        # per-material sums as a reduction, not a float scatter-add: on a GPU the scatter-add sums duplicate (row,
        # material) entries in a run-dependent order, which made the transport differ between identical runs
        hit = mat[..., None] == jnp.arange(cfg.m_sup, dtype=mat.dtype)          # [n, 2, zcap, smax, m_sup]
        out = out + jnp.sum(jnp.where(hit, val[..., None], 0.0), axis=(1, 2, 3))
    return out, over


def _interp(tab, lnt0, dlnt, T, col):
    """Linear interpolation in ln T of per-material tables tab [M, NT] at T [m], material col [m]."""
    f = jnp.clip((jnp.log(jnp.maximum(T, 1e-30)) - lnt0) / dlnt, 0.0, SJ.NT - 1.000001)
    i = f.astype(jnp.int32)
    w = f - i
    return tab[col, i] * (1 - w) + tab[col, i + 1] * w


def _electron_loss(key, Tb, mc, lnt0, dlnt, p, ln, col, nd=ND, nb=NB, positron=False, rounds=eloss_jax.K_POISSON):
    """fieldsteps.electron_loss for (track, material) pairs: p, ln [m] (ln 0: no loss), col [m] material index.
    Continuous (Urban), deltas and brem photons above E_CUT. Returns the loss [m] and the counts of delta and photon
    caps reached. positron: the p_* tables and Bhabha delta spectrum (annihilation in flight is not sampled).
    rounds: the Urban sampler's Poisson rounds (Cfg.eloss_rounds)."""
    if positron:
        Tb = dict(Tb, **{k: Tb["p_" + k] for k in POS_TABLES})
    dt = p.dtype
    cut = fs.E_CUT_MEV
    T = jnp.sqrt(p * p + ME * ME) - ME
    on = ln > 0
    lnz = jnp.where(on, ln, 0.0)
    k = jax.random.split(key, 6)
    mean = _interp(Tb["dedx"], lnt0, dlnt, T, col) * lnz
    mcp = eloss_jax.MatConsts(*(f[col] for f in mc))
    lost = eloss_jax.sample_loss_electron(k[0], mcp, T, lnz, cut, mean, K=rounds, unroll=UNROLL)
    lost = jnp.where(on, lost, 0.0)
    # deltas: Poisson count of transfers above E_CUT at the start energy
    dok = on & (T > 2 * cut)
    lam = jnp.where(dok, _interp(Tb["sig_d"], lnt0, dlnt, T, col) * lnz, 0.0)
    u = jax.random.uniform(k[1], ln.shape, dt)
    pmf = jnp.exp(-lam)
    cdf = pmf
    cnt = jnp.zeros(ln.shape, jnp.int32)
    for j in range(nd):
        above = u > cdf
        cnt = cnt + above
        pmf = pmf * lam / (j + 1)
        cdf = cdf + pmf
    dcap = jnp.sum(dok & (u > cdf))
    Td = jnp.where(dok, T, 4 * cut + 1.0)
    de = SJ._sample_delta(k[2], jnp.broadcast_to(Td, (nd,) + Td.shape), cut, bool(positron), dt,
                          SJ.REJECT_ROUNDS if UNROLL else False)                  # all nd at once
    lost = lost + jnp.sum(jnp.where(cnt[None] > jnp.arange(nd)[:, None], de, 0.0), 0)
    # brem photons along the length, the energy reduced after each one (ebrem.sample_along)
    bx = Tb["brem_x"]

    def brem(j, c):
        Tc, s, live, lost = c
        kj = jax.random.split(jax.random.fold_in(k[3], j), 4)
        sig = _interp(Tb["sig_b"], lnt0, dlnt, Tc, col)
        e = jax.random.exponential(kj[0], ln.shape, dt)
        s = s + jnp.where(sig > 0, e / jnp.where(sig > 0, sig, 1.0), jnp.inf)
        hit = live & (s < lnz)
        Tp = jnp.where(hit, Tc, 1.0)
        f = jnp.clip((jnp.log(Tp) - lnt0) / dlnt, 0.0, SJ.NT - 1.000001)
        j0 = f.astype(jnp.int32)
        jj = j0 + (jax.random.uniform(kj[1], ln.shape, dt) < f - j0)
        uc = jax.random.uniform(kj[2], ln.shape, dt)
        cc = (1.0 - (1.0 - uc) ** (1.0 / SJ.C_POWER)) * (SJ.NX - 1)
        ci = jnp.minimum(cc.astype(jnp.int32), SJ.NX - 2)
        xb = bx[col, jj, ci] * (1 - (cc - ci)) + bx[col, jj, ci + 1] * (cc - ci)
        kph = jnp.where(hit, cut * jnp.exp(xb * jnp.log(jnp.maximum(Tp, cut) / cut)), 0.0)
        kph = jnp.minimum(kph, Tp)
        return Tc - kph, s, hit & (Tc - kph > cut), lost + kph

    c0 = (T, jnp.zeros_like(T), on & (T > cut), lost)
    if nb <= 4:
        c = c0
        for j in range(nb):
            c = brem(j, c)
    else:
        c = lax.fori_loop(0, nb, brem, c0, unroll=8 if UNROLL else 1)
    Tc, s, live, lost = c
    bcap = jnp.sum(live)
    return jnp.minimum(lost, T), dcap, bcap


# --------------------------------------------------------------------------- the chord loop

def _state(x, u, p, t, active):
    n = x.shape[0]
    dt = x.dtype
    tk = jnp.sqrt(p * p + ME * ME) - ME
    return dict(x=x, u=u, p=p, tk=tk, t=t, path=jnp.zeros(n, dt), xcum=jnp.zeros(n, dt),
                chords=jnp.zeros(n, jnp.int32), status=jnp.where(active, LIVE, LEFT).astype(jnp.int32),
                nrec=jnp.zeros(n, jnp.int32), last_js=jnp.full(n, -1, jnp.int32), last_g=jnp.full(n, -1e30, dt))


def _records(n, dt):
    z = lambda *s: jnp.zeros((n, R_CAP) + s, dt)
    return dict(js=jnp.full((n, R_CAP), -1, jnp.int32), pos0=z(3), pos1=z(3), d0=z(3), d1=z(3), p0=z(), p1=z(),
                len=z(), t=z())


def _chord(tk_, s, rec, lane, key, it, apply=True):
    """One chord for every live lane of the state s (lanes `lane` index the record buffers rec).

    With cfg.material_every k > 1 (approximation tracker_material_steps) the chord's material lengths are summed into
    s["acc"]; only the chord with `apply` (the last of every k) samples the energy loss and the scattering, on the
    summed lengths at its start momentum. Lanes that ended earlier in the k chords get their pending loss then too
    (their scattering is dropped)."""
    tr_, cfg = tk_
    T, groups, env, fn, pwidth, lnt0, dlnt, mc = tr_
    n = s["x"].shape[0]
    dt = s["x"].dtype
    q = 1.0 if cfg.positron else -1.0
    act = s["status"] == LIVE
    x, u, p = s["x"], s["u"], s["p"]
    key = jax.random.fold_in(key, it)
    ks = jax.random.split(key, 4)
    uniform = cfg.field_mode == "uniform"
    B0 = jnp.broadcast_to(T["bnom"], x.shape) if uniform else _field(T, fn, x)
    bm0 = jnp.linalg.norm(B0, axis=1)
    rho = jnp.where(bm0 > 0, p / jnp.maximum(KB * bm0, 1e-30), jnp.inf)
    h = jnp.minimum(jnp.minimum(cfg.chord_mm, jnp.sqrt(8.0 * rho * cfg.sagitta_mm)), cfg.max_path_mm - s["path"])
    h = jnp.maximum(h, 1e-3)
    xm, _ = HJ.helix(x, u, p, q, B0, 0.5 * h)
    B = B0 if uniform else _field(T, fn, xm)
    xn, un = HJ.helix(x, u, p, q, B, h)
    cv = xn - x
    L = jnp.maximum(jnp.linalg.norm(cv, axis=1), 1e-12)
    c = cv / L[:, None]
    arc = h / L
    gb = p / ME
    beta = gb / jnp.sqrt(1 + gb * gb)
    # support only where the chord reaches the smallest shell radius (the radius is largest at a chord end)
    if groups:
        rv0 = x[:, :2] - T["sc"][:2]
        rv1 = xn[:, :2] - T["sc"][:2]
        rmax = jnp.maximum(jnp.hypot(rv0[:, 0], rv0[:, 1]), jnp.hypot(rv1[:, 0], rv1[:, 1]))
        need = act & (rmax >= cfg.rflag)
        cs = max(1, int(np.ceil(SUP_FRAC * n)))
        idx = jnp.nonzero(need, size=cs, fill_value=n)[0]
        got = jnp.zeros(n + 1, bool).at[idx].set(True)[:n]
        go = act & (~need | got)
        stall = jnp.sum(act & ~go)
        sl, zover = _support(T, cfg, groups, jnp.concatenate([x, x[:1]])[idx], jnp.concatenate([c, c[:1]])[idx],
                             jnp.concatenate([L, L[:1]])[idx])
        sup = jnp.zeros((n + 1, cfg.m_sup), dt).at[idx].set(sl)[:n]
    else:
        go, stall, zover = act, jnp.int32(0), jnp.int32(0)
        sup = jnp.zeros((n, 0), dt)
    sp, pover, kover = _straws(T, cfg, pwidth, x, c, L)
    v = sp["v"] & go[:, None]
    fm = cfg.f_metal
    if cfg.complete_wall:
        wall = jnp.where(go, sp["wall_all"], 0.0)
    else:
        wall = jnp.sum(jnp.where(v, sp["wall"], 0.0), 1)
    thin = jnp.stack([wall * (1 - fm), wall * fm, jnp.sum(jnp.where(v, sp["gas"], 0.0), 1),
                      jnp.sum(jnp.where(v, sp["wire"], 0.0), 1), jnp.sum(jnp.where(v, sp["plate"], 0.0), 1)], 1)
    ln_all = jnp.concatenate([sup, thin], 1) * go[:, None]                 # [n, M]: support, then the thin parts
    M = ln_all.shape[1]
    kev = cfg.material_every
    if kev > 1:                       # approximation tracker_material_steps: material summed over kev chords
        acc_new = s["acc"] + ln_all
        if apply:
            ln_all = acc_new
            pend = jnp.sum(acc_new, 1) > 0                                   # lanes with material to apply
            acc_new = jnp.zeros_like(acc_new)
    if cfg.eloss and apply:
        # (track, material) pairs with material, compacted: thin straw materials, then the support (larger caps)
        lost = jnp.zeros(n, dt)
        dcap = bcap = jnp.int64(0)
        ms = cfg.m_sup
        sup_cap = SUP_PAIRS * max(1, int(np.ceil(SUP_FRAC * n)))
        if kev > 1:                   # the support met in any of the kev chords
            sup_cap = min(sup_cap * kev, max(ms, 1) * n)
        for part, cap, off, nd, nb, kk in ((ln_all[:, ms:], PAIRS * n, ms, ND, NB, 0),
                                            (ln_all[:, :ms], sup_cap, 0, ND_SUP, NB_SUP, 1)):
            Mp = part.shape[1]
            if Mp == 0:
                continue
            flat = part.ravel()
            nz = jnp.sum(flat > 0)
            pidx = jnp.nonzero(flat > 0, size=cap, fill_value=n * Mp)[0]
            plane_ = pidx // Mp
            pcol = jnp.where(pidx < n * Mp, pidx % Mp, 0) + off
            pl = jnp.concatenate([flat, jnp.zeros(1, dt)])[pidx]
            pp = jnp.maximum(jnp.concatenate([p, p[:1]])[jnp.minimum(plane_, n)], 1.0)
            if cfg.loss_f32:          # approximation tracker_loss_dtype: the samplers in float32
                l32 = T["l32"]
                lp, dc, bc = _electron_loss(jax.random.fold_in(ks[0], kk), l32, l32["mc"], lnt0, dlnt,
                                            pp.astype(jnp.float32), pl.astype(jnp.float32), pcol, nd, nb,
                                            cfg.positron, cfg.eloss_rounds)
                lp = lp.astype(dt)
            else:
                lp, dc, bc = _electron_loss(jax.random.fold_in(ks[0], kk), T, mc, lnt0, dlnt, pp, pl, pcol, nd, nb,
                                            cfg.positron, cfg.eloss_rounds)
            # per-lane sum in a fixed order (pidx are distinct; the fill index n * Mp is dropped), not a float
            # scatter-add, whose order on a GPU changes from run to run
            lost = lost + jnp.zeros(n * Mp, dt).at[pidx].set(lp, mode="drop").reshape(n, Mp).sum(1)
            dcap = dcap + dc + (nz - jnp.minimum(nz, cap))
            bcap = bcap + bc
    else:
        lost, dcap, bcap = jnp.zeros(n, dt), jnp.int32(0), jnp.int32(0)
    tk_new = s["tk"] - lost
    dead = tk_new <= 0.5
    pn = jnp.sqrt(jnp.clip((jnp.maximum(tk_new, 0.0) + ME) ** 2 - ME * ME, 1e-6, None))
    if kev > 1 and not apply:
        pn = p
    if cfg.msc and apply:
        # Highland core kink at the chord end (the displacement is dropped, as fieldsteps: only the angle is needed)
        X = (ln_all * T["invx0"][None, :M]).sum(1)
        kk = (X > 0) & ~dead & go
        pm = 0.5 * (p + pn)
        V = TJ.highland_var_increment(jnp.maximum(pm, 1.0), s["xcum"], s["xcum"] + jnp.where(kk, X, 0.0), ME)
        z = jax.random.normal(ks[1], (n, 2), dt)
        dth = z * jnp.sqrt(V)[:, None]
        th = jnp.hypot(dth[:, 0], dth[:, 1])
        dth = jnp.where((th > 0.5)[:, None], dth * (0.5 / jnp.maximum(th, 1e-30))[:, None], dth)
        un = jnp.where(kk[:, None], MJ.kink_dir(un, dth), un)
        xcum = s["xcum"] + X
    else:
        xcum = s["xcum"]
    # records: gas passages, the first crossing of a chord continuing the track's last record
    g_in = s["path"][:, None] + sp["s_in"] * arc[:, None]
    g_out = s["path"][:, None] + sp["s_out"] * arc[:, None]
    tin = s["t"][:, None] + sp["s_in"] * arc[:, None] / (beta[:, None] * CMM)
    pos0 = x[:, None] + c[:, None] * sp["s_in"][..., None]
    pos1 = x[:, None] + c[:, None] * sp["s_out"][..., None]
    js = sp["js"]
    tol = fs.MERGE_TOL_MM if dt == jnp.float64 else MERGE_TOL_F32
    cont = v[:, 0] & (js[:, 0] == s["last_js"]) & (jnp.abs(g_in[:, 0] - s["last_g"]) < tol) & (s["nrec"] > 0)
    new = v & (~cont[:, None] | (jnp.arange(cfg.k_chord)[None] > 0))
    slot = s["nrec"][:, None] + jnp.cumsum(new, 1) - 1
    rover = jnp.sum(new & (slot >= R_CAP))
    slot = slot.astype(jnp.int32)
    R = R_CAP
    row = jnp.broadcast_to(lane[:, None], slot.shape)
    wslot = jnp.where(new & (slot < R), slot, R)                      # R: dropped (out of bounds)
    rec = dict(rec)
    rec["js"] = rec["js"].at[row, wslot].set(js, mode="drop")
    for f, val in (("pos0", pos0), ("pos1", pos1), ("d0", jnp.broadcast_to(c[:, None], pos0.shape)),
                   ("d1", jnp.broadcast_to(c[:, None], pos0.shape)), ("p0", jnp.broadcast_to(p[:, None], slot.shape)),
                   ("p1", jnp.broadcast_to(p[:, None], slot.shape)), ("len", sp["gas"]), ("t", tin)):
        rec[f] = rec[f].at[row, wslot].set(val, mode="drop")
    last = jnp.where(cont & (s["nrec"] - 1 < R), s["nrec"] - 1, R)
    # one target per lane: written as gather + add + set (the same sum; no float scatter-add in the kernel)
    rec["len"] = rec["len"].at[lane, last].set(rec["len"][lane, jnp.minimum(last, R - 1)] + sp["gas"][:, 0],
                                               mode="drop")
    rec["pos1"] = rec["pos1"].at[lane, last].set(pos1[:, 0], mode="drop")
    rec["d1"] = rec["d1"].at[lane, last].set(c, mode="drop")
    rec["p1"] = rec["p1"].at[lane, last].set(p, mode="drop")
    nv = v.sum(1)
    lastk = jnp.maximum(nv - 1, 0)
    has = nv > 0
    last_js = jnp.where(has, jnp.take_along_axis(js, lastk[:, None], 1)[:, 0], s["last_js"])
    last_g = jnp.where(has, jnp.take_along_axis(g_out, lastk[:, None], 1)[:, 0], s["last_g"])
    nrec = (s["nrec"] + new.sum(1)).astype(jnp.int32)
    # state update (lanes that wait keep their state)
    pmean = 0.5 * (p + pn)
    bmn = pmean / ME
    t = s["t"] + h / (bmn / jnp.sqrt(1 + bmn * bmn) * CMM)
    left = _leaving(T, env, xn, un)
    path = s["path"] + h
    capped = path >= cfg.max_path_mm - 1e-9
    status = jnp.where(dead, STOPPED, jnp.where(left, LEFT, jnp.where(capped, CAPPED, LIVE)))
    sel = lambda a, b: jnp.where(go.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
    ns = dict(x=sel(xn, x), u=sel(un, u), p=sel(pn, p), tk=sel(tk_new, s["tk"]), t=sel(t, s["t"]),
              path=sel(path, s["path"]), xcum=sel(xcum, s["xcum"]), chords=(s["chords"] + go).astype(jnp.int32),
              status=sel(status, s["status"]), nrec=sel(nrec, s["nrec"]), last_js=sel(last_js, s["last_js"]),
              last_g=sel(last_g, s["last_g"]))
    if kev > 1:
        ns["acc"] = acc_new
        if apply:                     # lanes that ended earlier in the kev chords: their pending loss
            off = pend & ~go
            ns["tk"] = jnp.where(off, tk_new, ns["tk"])
            ns["p"] = jnp.where(off, pn, ns["p"])
            ns["status"] = jnp.where(off & dead & (s["status"] == LIVE), STOPPED, ns["status"])
    stats = jnp.stack([pover, kover, rover, zover, dcap, bcap, stall]).astype(jnp.int64)
    return ns, rec, stats


NSTAT = ("panel_overflow", "chord_overflow", "record_overflow", "shell_overflow", "delta_cap", "brem_cap", "waits")
# delta_cap also counts (track, material) pairs beyond the PAIRS / SUP_PAIRS caps; panel_overflow also counts straw
# windows wider than STRAW_WINDOW


@partial(jax.jit, static_argnames=("cfg", "fn", "env", "pwidth", "lnt0", "dlnt", "n_it"), donate_argnames=("s", "rec"))
def _run(T, groups, mc, s, rec, lane, key, it0, cfg, fn, env, pwidth, lnt0, dlnt, n_it):
    tk_ = ((T, groups, env, fn, pwidth, lnt0, dlnt, mc), cfg)

    kev = cfg.material_every
    if kev == 1:
        def cond(c):
            i, s_, _, _ = c
            return (i < n_it) & jnp.any(s_["status"] == LIVE)

        def body(c):
            i, s_, rec_, stt = c
            s2, rec2, st2 = _chord(tk_, s_, rec_, lane, key, it0 + i)
            return i + 1, s2, rec2, stt + st2
    else:                             # approximation tracker_material_steps: kev chords per trip, material on the last
        def cond(c):
            i, s_, _, _ = c
            return (i < n_it // kev) & jnp.any(s_["status"] == LIVE)

        def body(c):
            i, s_, rec_, stt = c
            for j in range(kev):
                s_, rec_, st2 = _chord(tk_, s_, rec_, lane, key, it0 + i * kev + j, apply=j == kev - 1)
                stt = stt + st2
            return i + 1, s_, rec_, stt

    i, s, rec, stats = lax.while_loop(cond, body, (jnp.int32(0), s, rec, jnp.zeros(len(NSTAT), jnp.int64)))
    return i, s, rec, stats


def _rows_batch(T, gas_mc, rec, nrec, rows, key, cfg, lnt0, dlnt, tcut):
    """_rows for a batch of tracks (rec columns [b, R], nrec [b], their record rows `rows` [b])."""
    n, R = rec["len"].shape
    dt = rec["len"].dtype
    valid = (jnp.arange(R)[None] < nrec[:, None]) & (rec["len"] > 0)
    js = jnp.where(valid, rec["js"], 0)
    p0, p1, d0 = rec["p0"], rec["p1"], rec["d0"]
    pvec = 0.5 * (p0[..., None] * d0 + p1[..., None] * rec["d1"])
    pmag = jnp.linalg.norm(pvec, axis=-1)
    ln = jnp.where(valid, rec["len"], 0.0)
    T0 = jnp.sqrt(p0 * p0 + ME * ME) - ME
    gas_dedx = T["p_gas_dedx"] if cfg.positron else T["gas_dedx"]
    mean = jnp.interp(jnp.log(jnp.maximum(T0, 1e-30)), lnt0 + dlnt * jnp.arange(SJ.NT, dtype=dt), gas_dedx) * ln
    # one key per track (its record row): the draws of a track do not depend on the batch it is sampled in
    keys = jax.vmap(lambda r: jax.random.fold_in(key, r))(rows)
    eion = jax.vmap(lambda k, t0, l, m: eloss_jax.sample_loss_electron(k, gas_mc, t0, l, tcut, m,
                                                                      K=cfg.eloss_rounds))(
        keys, jnp.where(valid, T0, 1.0), jnp.where(valid, ln, 1.0), jnp.where(valid, mean, 0.0))
    eion = jnp.where(valid, eion, 0.0)
    bg = p0 / ME
    ke = T0
    shape = jnp.where(p0 < fs.CURL_RATIO * cfg.pstraw, fs.SHAPE_CURL,
                      jnp.where(p0 < fs.LINE_RATIO * cfg.pstraw, fs.SHAPE_ARC, fs.SHAPE_LINE))
    bdir = T["bdir"]
    if cfg.bnomc > 0:
        pperp = jnp.linalg.norm(jnp.cross(d0, bdir), axis=-1)
        bendrms = 0.5 * jnp.minimum(cfg.r_in, pmag * pperp / cfg.bnomc)
        sint = jnp.linalg.norm(jnp.cross(jnp.cross(jnp.broadcast_to(bdir, d0.shape), d0), T["sdir"][js]), axis=-1)
        sagrms = fs.SAG_PRMS * sint * ln * ln * cfg.bnomc * pperp / jnp.maximum(pmag, 1e-30)
        width = jnp.minimum(sagrms, bendrms)
    else:
        width = jnp.zeros_like(ln)
    ion = jnp.where((bg > st.MINION_BG) & (ke > st.MINION_KE), 0, 1)
    return dict(valid=valid, straw_index=js, sid=T["sid"][js], plane=T["plane"][js], panel=T["panel"][js],
                straw=T["straw"][js], upanel=T["upanel"][js], shape=shape.astype(jnp.int32),
                ion=ion.astype(jnp.int32), eion=eion, len=ln, width=width, t=rec["t"],
                x0=rec["pos0"][..., 0], y0=rec["pos0"][..., 1], z0=rec["pos0"][..., 2],
                x1=rec["pos1"][..., 0], y1=rec["pos1"][..., 1], z1=rec["pos1"][..., 2],
                px=pvec[..., 0], py=pvec[..., 1], pz=pvec[..., 2])


@partial(jax.jit, static_argnames=("cfg", "lnt0", "dlnt", "batch"))
def _rows(T, gas_mc, rec, nrec, key, cfg, lnt0, dlnt, tcut, batch=None):
    """Per record: the fieldsteps._merge_rows columns (device). Invalid slots have len 0 and valid False.

    The tracks are taken `batch` at a time (default ROWS_BATCH) and written into the output columns in place, so the
    temporary storage is that of one batch, not of every record slot at once. The last batch starts at n - batch
    (it overlaps the one before; those tracks are computed again to the same values). Each track's loss draws come
    from fold_in(key, its row), so the random numbers and the copied and integer columns do not depend on the batch
    size; the columns computed from floats (eion, width, px, py, pz) may differ in the last bits with it (compiler
    rounding)."""
    n = rec["len"].shape[0]
    b = min(int(batch or ROWS_BATCH), n)
    rows = jnp.arange(n, dtype=jnp.int32)
    part = lambda a, i: lax.dynamic_slice_in_dim(a, i, b, axis=0)
    one = lambda i: _rows_batch(T, gas_mc, {k: part(v, i) for k, v in rec.items()}, part(nrec, i), part(rows, i),
                                key, cfg, lnt0, dlnt, tcut)
    if b == n:
        return one(jnp.int32(0))
    shapes = jax.eval_shape(one, jnp.int32(0))
    out0 = {k: jnp.zeros((n,) + v.shape[1:], v.dtype) for k, v in shapes.items()}

    def body(j, out):
        i = jnp.minimum(j * b, n - b).astype(jnp.int32)
        return {k: lax.dynamic_update_slice_in_dim(out[k], v, i, axis=0) for k, v in one(i).items()}

    return lax.fori_loop(0, -(-n // b), body, out0)


class Result(NamedTuple):
    steps: dict      # per track and record slot [n, R_CAP] device arrays (fieldsteps sgsteps columns, `valid`)
    final: dict      # per track: x, y, z (Mu2e frame), px, py, pz, t, path, chords, status (0 left, 1 stopped, 2 cap)
    stats: dict      # cap counters (must be 0 except waits) and loop counts


def _reach(trk, x, u, pm, positron=False):
    """Largest radius from the envelope axis of the helix through x (detector frame) with direction u and momentum pm
    in the nominal field (approximation tracker_reach)."""
    b = trk.T["bdir"]
    bmag = trk.cfg.bnomc / fs.ehelix.K
    upar = (u * b).sum(1)
    uperp = u - upar[:, None] * b
    sperp = jnp.maximum(jnp.linalg.norm(uperp, axis=1), 1e-12)
    rho = pm * sperp / (KB * max(bmag, 1e-30))
    q = 1.0 if positron else -1.0
    cdir = q * jnp.cross(uperp, jnp.broadcast_to(b, uperp.shape)) / sperp[:, None]
    cxy = x[:, :2] + rho[:, None] * cdir[:, :2] - trk.T["env_axis"]
    return jnp.hypot(cxy[:, 0], cxy[:, 1]) + rho


def transport(trk, key, x, p, t, active=None, rounds_it=256, min_bucket=64, shrink=2, stats=None, max_chords=None,
              positron=False, rows=None, rows_batch=None):
    """Field-on StrawGasSteps of electrons on the device. x [n, 3] (Mu2e frame), p [n, 3] momentum [MeV/c], t [n] [ns]:
    device or host arrays; active [n] bool (default all): tracks to transport (the others get no steps, status 0).
    Between launches of `rounds_it` chords the live lanes are compacted into power-of-two buckets (host reads one
    lane count; the data stay on the device). max_chords (opt-in): stop after about that many chords (a whole number
    of launches); tracks still live then end with status CAPPED and keep their records. positron (opt-in): the
    tracks are positrons (charge +1, positron loss tables; compiled separately). rows (opt-in): rows of the record
    buffer, max(rows, n) (default n). The launch loop compiles per bucket size and buffer rows, so calls whose n
    varies with the data (the albedo returns) share the compiled loops of one buffer size, e.g. the main call's.
    Track i records into row i either way; the spare rows stay empty and are cut before the steps are made, so the
    result is the same. rows_batch: tracks per batch of the step rows (default ROWS_BATCH; for memory: the random
    numbers do not depend on it, the float-derived columns only to the last bits). Returns Result with device arrays."""
    dt = trk.dt
    x = jnp.asarray(x, dt) - jnp.asarray(trk.origin, dt)
    pv = jnp.asarray(p, dt)
    pm = jnp.linalg.norm(pv, axis=1)
    u = pv / pm[:, None]
    t = jnp.array(t, dt, copy=True)          # the loop state is donated: never alias the caller's arrays
    n = x.shape[0]
    active = jnp.ones(n, bool) if active is None else jnp.array(active, bool, copy=True)
    if int(rounds_it) % trk.cfg.material_every:
        raise ValueError(f"rounds_it {rounds_it} is not a multiple of material_every {trk.cfg.material_every}")
    s = _state(x, u, pm, t, active)
    # the envelope test at the start (tracks already leaving get no chord)
    s["status"] = jnp.where(active & _leaving(trk.T, trk.env, x, u), LEFT, s["status"])
    if trk.cfg.reach_r > 0:           # approximation tracker_reach: no straw within the entry helix's reach
        s["status"] = jnp.where(active & (_reach(trk, x, u, pm, positron) < trk.cfg.reach_r), LEFT, s["status"])
    if trk.cfg.material_every > 1:
        s["acc"] = jnp.zeros((n, len(trk.mats)), dt)
    nbuf = n if rows is None else max(int(rows), n)
    rec = _records(nbuf, dt)
    cfg = trk.cfg._replace(positron=bool(positron))
    kw = dict(cfg=cfg, fn=trk.fn, env=trk.env, pwidth=trk.pwidth, lnt0=trk.lnt0, dlnt=trk.dlnt)
    final = {k: jnp.array(s[k], copy=True) for k in ("x", "u", "p", "t", "path", "chords", "status")}
    lane = jnp.arange(n, dtype=jnp.int32)
    tot = np.zeros(len(NSTAT), np.int64)
    it = 0
    launches = 0
    nlive = int(jnp.sum(s["status"] == LIVE))
    bucket = n
    timeline = []
    while nlive:
        tl0 = time.perf_counter()
        i, s, rec, st_ = _run(trk.T, trk.groups, trk.mc, s, rec, lane, key, jnp.int32(it), n_it=int(rounds_it), **kw)
        launches += 1
        it += int(rounds_it)
        tot += np.asarray(st_)
        live = s["status"] == LIVE
        nlive = int(jnp.sum(live))
        timeline.append((bucket, round(time.perf_counter() - tl0, 3)))
        if max_chords is not None and it >= max_chords and nlive:     # chord budget: the live lanes end here
            s["status"] = jnp.where(live, CAPPED, s["status"])
            live = jnp.zeros_like(live)
            nlive = 0
        wl = jnp.where(~live & (lane < n), lane, n)                    # finished real lanes (n: dropped)
        for k in final:
            final[k] = final[k].at[wl].set(s[k], mode="drop")
        if nlive == 0:
            break
        mb = max(min_bucket, 1 << int(np.ceil(np.log2(nlive))))
        if mb * shrink <= bucket:
            idx = jnp.nonzero(live, size=mb, fill_value=0)[0]
            pad = jnp.arange(mb) >= nlive
            s = {k: v[idx] for k, v in s.items()}
            s["status"] = jnp.where(pad, LEFT, s["status"])           # padding lanes: copies, inert
            if "acc" in s:                                            # (no pending material either)
                s["acc"] = jnp.where(pad[:, None], 0.0, s["acc"])
            lane = jnp.where(pad, nbuf, lane[idx])                    # nbuf: their record writes are dropped
            bucket = mb
    # padding lanes write records to row nbuf (out of range: dropped by mode="drop"); finals were written for real lanes
    if nbuf > n:                                                       # the spare rows hold no records
        rec = {k: v[:n] for k, v in rec.items()}
    steps = _rows(trk.T, trk.gas_mc, rec, s_nrec_of(rec), jax.random.fold_in(key, 1 << 30), cfg, trk.lnt0, trk.dlnt,
                  trk.tcut_gas, batch=int(rows_batch or ROWS_BATCH))
    org = jnp.asarray(trk.origin, dt)
    fin = dict(x=final["x"][:, 0] + org[0], y=final["x"][:, 1] + org[1], z=final["x"][:, 2] + org[2],
               px=final["u"][:, 0] * final["p"], py=final["u"][:, 1] * final["p"], pz=final["u"][:, 2] * final["p"],
               t=final["t"], path=final["path"], chords=final["chords"], status=final["status"])
    out_stats = dict(zip(NSTAT, (int(v) for v in tot)), iterations=it, launches=launches, timeline=timeline)
    if stats is not None:
        stats.update(out_stats)
    return Result(steps, fin, out_stats)


def s_nrec_of(rec):
    """Records per track: the filled slots (js >= 0)."""
    return jnp.sum(rec["js"] >= 0, axis=1).astype(jnp.int32)


# --------------------------------------------------------------------------- host views (checks, writers)

STEP_COLS = ["nsgs", "sid", "plane", "panel", "straw", "upanel", "shape", "ion", "sp", "eion", "len", "width", "t",
             "x0", "y0", "z0", "x1", "y1", "z1", "px", "py", "pz"]


def to_frame(res, keys):
    """Host DataFrame of the steps in the fieldsteps sgsteps layout (KEY columns from `keys`, row i = track i), rows
    ordered by track and passage (as fieldsteps._merge_rows)."""
    import pandas as pd
    from mu2efastsim.tables import KEY
    s = {k: np.asarray(v) for k, v in res.steps.items()}
    tr, sl = np.nonzero(s["valid"])
    out = pd.DataFrame({k: keys[k].to_numpy()[tr] for k in KEY})
    out["nsgs"] = np.bincount(tr, minlength=len(keys))[tr]
    for k in ("sid", "plane", "panel", "straw", "upanel", "shape", "ion"):
        out[k] = s[k][tr, sl]
    out["sp"] = keys["sp"].to_numpy()[tr] if "sp" in keys else 1
    for k in ("eion", "len", "width", "t", "x0", "y0", "z0", "x1", "y1", "z1", "px", "py", "pz"):
        out[k] = s[k][tr, sl]
    return out[KEY + STEP_COLS].reset_index(drop=True)


def final_frame(res, keys):
    import pandas as pd
    from mu2efastsim.tables import KEY
    f = {k: np.asarray(v) for k, v in res.final.items()}
    out = pd.DataFrame({k: keys[k].to_numpy() for k in KEY})
    out["sp"] = keys["sp"].to_numpy() if "sp" in keys else 1
    for k in ("x", "y", "z", "px", "py", "pz", "t", "path", "chords", "status"):
        out[k] = f[k]
    return out
