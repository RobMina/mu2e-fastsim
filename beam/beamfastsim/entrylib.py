"""Stop -> tracker-entry transfer libraries (opt-in approximation W2-W4 ``ce_transport=library``), in two stages.

With ``tracker_rows=sampled`` the W2-W4 chain is the CE-chain transport (:mod:`beamfastsim.cechain_jax`, start state
in the stopping target to the tracker entry plane) plus table lookups, and the transport is nearly all of the time on
a CPU core. These libraries replace it by two donor draws (hep-simlib transfer libraries, kind ``transfer``):

- **Stage 1, target** (``beam.entrylib-target.<tag>``): the start state in the stopping target's own frame -> the
  first exit from the target envelope (a cylinder about the DS axis around the foils, cechain_jax ``envelope``), or
  no exit (stopped in a foil). Keys: species and foil (groups), depth in the foil, radius, cos(theta) about the axis,
  psi (azimuth of the transverse direction against the radial one) and the kinetic energy. It depends on the target
  (foils relative to the target centre) and on the field it sits in (flights between foils inside the envelope): its
  identity pins the foils, the field maps and the target placement, so :func:`load` refuses a moved target too.
- **Stage 2, downstream** (``beam.entrylib-ds.<tag>``): the envelope exit state -> the tracker entry plane (reached,
  or lost: absorbed, out through a wall, upstream), with everything after the first exit, loopers that come back
  through the target included. Keys: species and exit surface (groups), the surface coordinate (z on the side, r on
  the end faces), cos(theta), psi and the kinetic energy. It depends on the field maps, the absorbers and the plane:
  their identity (and the CE-chain settings of the training transport) is pinned in its manifest and :func:`load`
  refuses another layout; stage 2 is paired with the stage 1 it was built with, and :func:`load` checks the pair
  row by row (stage 1 points into stage 2 by row number).

The stop azimuth about the axis is not a key: every donor outcome is stored in the frame of its own entrance azimuth and
turned to the query's (the turn of hepsimlib.donors.symmetric_transfer). This assumes the target, absorbers and DS field
are symmetric about the axis; the validation tests it in azimuth sectors. Energy is carried as a difference (the
query's energy plus the donor's change), so a donor at a nearby energy serves a continuous spectrum; a query whose
energy would end at or below zero has stopped (no exit, no entry), as in the chain. Time is the donor's change
corrected for the query's start (:func:`_transit`): scaled by the speed ratio (donor's start over query's), plus the
axial offset of the two starts over the query's axial velocity when both go the same way along the axis (|u_z| above
:data:`UZ_MIN`). The stage-2 plane direction is the donor's with its sin(theta) scaled by the query's over the donor's
at the envelope exit (:func:`_pitch`: the field sets the ratio of the sines, and material loss scales the transverse and
total momentum alike), so a donor at another pitch serves the query's; stage 1 does the same for the exit direction
from the start's pitch. Multiple scattering adds to the angle and does not scale with the sine, so the ratio also
stretches (or shrinks) the donor's own scattering; the nearer the donor's pitch, the smaller this error. The stage-2
cos(theta) key is weighted
:data:`BACK_W` below zero: going upstream, whether the field gradient sends the track back to the plane is a sharp edge
in pitch, and the weight keeps upstream-going donors within it.

A draw: within the query's cell (group x energy bin, x surface-coordinate bin in stage 2), the K nearest donors in the
scaled keys among a window of the cell's donors around the query in cos(theta) (hepsimlib.donors.nearest_centered_jax),
one picked by a uniform. The level is set by the picked donor's distance, not the nearest one's. Level 0: the pick
is within ``max_distance``; level 1: the pick is farther (it is still one of the cell's K nearest, not a uniform
donor of the cell; when only some of the K are within ``max_distance``, the uniform decides between levels 0 and 1);
level 2: the cell is empty, a uniform donor of its coarse group; level 3 (no donor at all) has no exit.
:func:`domain_counts` counts the levels. A stage-2 query at level 1 keeps the picked donor's decision whether the
track reaches the plane, and where its stage-1 donor's own training path reaches it too (and the query's energy does
not run out on it), takes the entry state of that path (:func:`_entry_row`): a stage-2 donor picked beyond
``max_distance`` has an energy loss independent of the query's stage-1 loss, while along one training path the two
are correlated (thicker foil crossings lose more in both stages); a draw that drops the correlation gives too many
large total losses. A start outside
the target envelope is refused before any draw (OutOfDomain); a library for another target, layout, field or chain is
refused at load (:class:`LibraryMismatch`). Device draws run in chunks of :data:`CHUNK` queries, so their memory does
not grow with the call size.

    rec = record(geom, maps, x, u, p, t, positron=False, seed=..)  # host: training transport with the envelope record
    t1, t2 = build([rec, ...], geom, maps_identity)                  # host: both stages from the same records
    save_target(p1, t1, **provenance); save_ds(p2, t2, **provenance)
    dl = to_device(load(p1, p2, geom, maps_identity), dtype)
    out = sample(dl, key, x, u, T, t, positron=False)               # device: has_entry, x, u, T, t at the plane

Built from the default chain (reference R1): the library error comes on top of the chain's own, and the stock
references stay the judge. Mu2e frame, mm, ns, MeV.
"""
from pathlib import Path
from typing import NamedTuple

import numpy as np

from mu2efastsim.library import hashing as LH
from mu2efastsim.library import store as LS
from mu2efastsim.library.domain import DomainCounter, OutOfDomain


class LibraryMismatch(ValueError):
    """An entry library built for another target, layout, field or chain than the run's (refused at load)."""


SCHEMA = 5                      # 2: nearest donors beyond max_distance (level 1), start states for the time;
#                                 3: stage-2 cos(theta) key weighted BACK_W below zero;
#                                 4: stage 1 stores each record's own stage-2 row (ds_row), stage-2 level-1 draws
#                                    take the entry state of the stage-1 donor's own path;
#                                 5: the pitch transfer scales sin(theta), not the transverse momentum
TARGET = "beam.entrylib-target"
DS = "beam.entrylib-ds"
FALLBACK = "donor_level"        # 0 nearest within max_distance, 1 nearest beyond, 2 uniform in the coarse group, 3 none
MARGIN = 1.0                    # mm: envelope beyond the foils' outer radius and end faces
K = 8                           # nearest donors drawn among
MAX_DISTANCE = 0.06             # window half width in cos(theta), and the far threshold of the scaled distance
NT1, NT2, NS2 = 16, 16, 8       # energy bins (stage 1, stage 2) and surface-coordinate bins (stage 2), at most
# key scales: one scale step of a key counts as COS_SCALE in cos(theta) (the window key)
COS_SCALE = 0.02
KEYS1 = ("depth", "r", "cos", "psi", "T")
SCALES1 = (0.25, 5.0, COS_SCALE, 0.1, 0.5)
KEYS2 = ("s", "cos", "psi", "T")
SCALES2 = (5.0, COS_SCALE, 0.1, 0.5)
W1, W2 = KEYS1.index("cos"), KEYS2.index("cos")
PSI1, PSI2 = KEYS1.index("psi"), KEYS2.index("psi")
SIDES = 4                       # exit surface: 0 upstream face, 1 downstream face, 2 radius, 3 late (cechain_jax)
ME = 0.51099895
C_MM_NS = 299.792458
UZ_MIN = 0.2                    # axial time shift only when both starts go the same way with |u_z| above this
PERP_MIN = 0.05                 # pitch transfer only when both stage-start directions have sin(theta) above this
S_CAP = 0.999                   # cap of the transferred sin(theta) (never below the donor's own)
BACK_W = 10.0                   # stage-2 cos(theta) key weight below zero (the upstream magnetic mirror's edge)
CHAIN = dict(h=10.0, s_max=30000.0, msc=True, layer_field=True, shell_curvature=True)  # DeviceChain's CE chain
PERFORMANCE_KW = ("lanes", "unroll", "shrink", "chunk", "min_bucket", "cand_frac", "slab_frac")  # same physics
CHUNK = 16384                   # queries per device draw step (memory ~ CHUNK x window x keys)


NAMED = {}                      # shipped (target, downstream) pairs by name: none yet (registered once validated)


def resolve(spec):
    """(target path, downstream path) of DeviceChain(entry_library=): a pair of files or a shipped name."""
    if isinstance(spec, str):
        if spec not in NAMED:
            raise ValueError(f"entry_library {spec!r}: no shipped entry library of that name (shipped: "
                             f"{sorted(NAMED) or 'none yet'}); pass (target.npz, downstream.npz)")
        return NAMED[spec]
    target, ds = spec
    return Path(target), Path(ds)


def maps_identity(maps):
    """Identity of the field maps a library was built with: the sha256 of each map header and of its grid (the
    sibling .bin, when present), in order."""
    out = []
    for m in map(Path, maps):
        b = m.with_suffix(".bin")
        out.append([LH.file_sha256(m), LH.file_sha256(b) if m.suffix == ".header" and b.exists() else None])
    return LH.digest(out)


# ---- frames and keys (NumPy or jax.numpy through xp) -------------------------------------------------------------

def target_frame(geom, margin=MARGIN):
    """The target frame of a CE-chain geometry (cechain.CEGeometry): DS axis x, target centre z, the envelope
    (radius, z low, z high) and the foil arrays relative to the centre."""
    b = geom.beam
    lo, hi = float(np.min(b.foil_z - b.foil_ht)), float(np.max(b.foil_z + b.foil_ht))
    zc = 0.5 * (lo + hi)
    return dict(ax=float(b.axis_x), zc=zc, r_env=float(np.max(b.foil_rout)) + margin, z_lo=lo - margin,
                z_hi=hi + margin, foil_z=np.asarray(b.foil_z, float) - zc, foil_ht=np.asarray(b.foil_ht, float),
                foil_rin=np.asarray(b.foil_rin, float), foil_rout=np.asarray(b.foil_rout, float))


def envelope(frame):
    """cechain_jax.transport's envelope argument (radius, z low, z high) of a target frame."""
    return frame["r_env"], frame["z_lo"], frame["z_hi"]


def target_identity(frame, maps_identity):
    """Hash of what stage 1 depends on: the foils relative to the target centre, the envelope margin, and the field
    around the target (the field maps and the target placement in them)."""
    return LH.digest(dict(field=str(maps_identity), ax=round(frame["ax"], 6), zc=round(frame["zc"], 6),
                          foil_z=np.round(frame["foil_z"], 6).tolist(), foil_ht=np.round(frame["foil_ht"], 6).tolist(),
                          foil_rin=np.round(frame["foil_rin"], 6).tolist(),
                          foil_rout=np.round(frame["foil_rout"], 6).tolist(),
                          r_env=round(frame["r_env"], 6), half_length=round(frame["z_hi"] - frame["zc"], 6),
                          chain=CHAIN))


def layout_identity(geom, maps_identity):
    """Hash of what stage 2 depends on: the target placement and envelope, the absorbers, TSdA, walls and the
    tracker plane of the CE-chain geometry, the field maps (maps_identity: e.g. :func:`maps_identity`, or a tag) and
    the CE-chain settings of the training transport (:data:`CHAIN`)."""
    b, fr = geom.beam, target_frame(geom)
    nums = dict(ax=b.axis_x, zc=fr["zc"], r_env=fr["r_env"], z_lo=fr["z_lo"], z_hi=fr["z_hi"],
                tsda=(b.tsda_z, b.tsda_hl, b.tsda_rin, b.tsda_rout), ipa=(b.ipa_r, b.ipa_t, b.ipa_z0, b.ipa_z1),
                opa=(geom.opa_rin0, geom.opa_rin1, b.opa_z0, b.opa_z1, geom.opa_t), ring=(geom.ring_t, geom.ring_hl),
                plane=geom.z_plane, z_up=geom.z_up, r_wall=geom.r_wall, z_ds=geom.z_ds, r_ts=geom.r_ts,
                coll5=(geom.coll5_z0, geom.coll5_z1, geom.coll5_rin))
    nums = {k: np.round(np.asarray(v, float), 6).tolist() for k, v in nums.items()}
    return LH.digest(dict(geometry=nums, maps=str(maps_identity), chain=CHAIN))


def _polar(xp, frame, x, u):
    xl, yl = x[:, 0] - frame["ax"], x[:, 1]
    r = xp.hypot(xl, yl)
    phi = xp.arctan2(yl, xl)
    c, s = xp.cos(phi), xp.sin(phi)
    psi = xp.arctan2(-u[:, 0] * s + u[:, 1] * c, u[:, 0] * c + u[:, 1] * s)
    return r, phi, psi


def keys1(xp, frame, x, u, T):
    """Stage-1 keys of start states: (foil index, azimuth phi, keys [n, 5] in KEYS1 order)."""
    r, phi, psi = _polar(xp, frame, x, u)
    zl = x[:, 2] - frame["zc"]
    fz, ht = xp.asarray(frame["foil_z"]), xp.asarray(frame["foil_ht"])
    k = xp.argmin(xp.abs(zl[:, None] - fz[None, :]), axis=1)
    depth = xp.clip((zl - (fz[k] - ht[k])) / (2.0 * ht[k]), 0.0, 1.0)
    return k, phi, xp.stack([depth, r, u[:, 2], psi, T], axis=1)


def keys2(xp, frame, x, u, T, side):
    """Stage-2 keys of envelope exit states: (azimuth phi, keys [n, 4] in KEYS2 order); the surface coordinate is
    z - zc on the radius (sides 2, 3) and r on the end faces; cos(theta) is weighted :data:`BACK_W` below zero
    (going upstream, whether the gradient field reflects the track to the plane is a sharp edge in pitch, about
    0.02 wide in cos(theta), narrower than the unweighted donor window)."""
    r, phi, psi = _polar(xp, frame, x, u)
    s = xp.where(side >= 2, x[:, 2] - frame["zc"], r)
    c = u[:, 2]
    return phi, xp.stack([s, xp.where(c < 0, BACK_W * c, c), psi, T], axis=1)


def _refuse_outside(frame, x):
    bad = np.flatnonzero(~inside(frame, np.asarray(x)))
    if bad.size:
        raise OutOfDomain(TARGET, "start position (target envelope)", bad)


def _unit(xp, u):
    return u / xp.linalg.norm(u, axis=1)[:, None]


def inside(frame, x):
    """Start states inside the target envelope (host)."""
    x = np.asarray(x, float)
    return (np.hypot(x[:, 0] - frame["ax"], x[:, 1]) <= frame["r_env"]) & (x[:, 2] >= frame["z_lo"]) & \
        (x[:, 2] <= frame["z_hi"])


def _rotz(xp, v, a):
    c, s = xp.cos(a), xp.sin(a)
    return xp.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], axis=1)


def _kinetic(p):
    return np.sqrt(np.asarray(p, float) ** 2 + ME ** 2) - ME


def _beta(xp, T):
    T = xp.maximum(T, 0.0)
    return xp.maximum(xp.sqrt(T * (T + 2.0 * ME)) / (T + ME), 1e-6)


def _transit(xp, dt_donor, T_donor, z_donor, uz_donor, T, z, uz):
    """The donor's time change placed at the query's start: path length kept, so scaled by beta(donor start) /
    beta(query start), plus the axial offset of the starts (donor z minus query z) over the query's axial velocity
    when both go the same way along the axis with |u_z| > :data:`UZ_MIN` (going downstream, a query upstream of its
    donor takes longer; going upstream, to an upstream face or a magnetic mirror, it arrives earlier)."""
    bq = _beta(xp, T)
    fwd = (xp.abs(uz) > UZ_MIN) & (xp.abs(uz_donor) > UZ_MIN) & (uz * uz_donor > 0)
    shift = xp.where(fwd, (z_donor - z) / (C_MM_NS * bq * xp.where(fwd, uz, 1.0)), 0.0)
    return dt_donor * (_beta(xp, T_donor) / bq) + shift


def _pitch(xp, u1, uz, uz_donor):
    """The query's direction at the end of a stage from its donor's: the donor's sin(theta) at the end times the ratio
    of the query's to the donor's sin(theta) at the stage's start (stage 1: the start in the target; stage 2: the
    envelope exit). The field sets the ratio of the sines along a path (adiabatic invariant p_perp^2 / B), and energy
    loss in material scales the transverse and the total momentum alike, so the ratio needs no energies; scaling the
    transverse momentum instead inflates the sine of a low-energy query, whose relative loss is larger than its
    donor's. The transverse azimuth and the sign of u_z stay the donor's. Applied when both start directions have
    sin(theta) > :data:`PERP_MIN`; the transferred sine is capped at :data:`S_CAP` (or the donor's own, if larger), so
    no draw changes its outcome and an identical start changes nothing. Multiple scattering adds to the angle and does
    not scale with the sine: the ratio stretches the donor's scattering too, by more the farther its pitch is."""
    sq = xp.sqrt(xp.maximum(1.0 - uz * uz, 0.0))
    sd = xp.sqrt(xp.maximum(1.0 - uz_donor * uz_donor, 0.0))
    s1 = xp.hypot(u1[:, 0], u1[:, 1])
    ok = (sq > PERP_MIN) & (sd > PERP_MIN) & (s1 > 1e-6)
    s1d = xp.where(ok, s1, 1.0)
    s1q = xp.minimum(s1d * sq / xp.where(ok, sd, 1.0), xp.maximum(S_CAP, s1d))
    f = s1q / s1d
    c1 = xp.where(u1[:, 2] < 0, -1.0, 1.0) * xp.sqrt(xp.maximum(1.0 - s1q * s1q, 0.0))
    new = xp.stack([u1[:, 0] * f, u1[:, 1] * f, c1], axis=1)
    return xp.where(ok[:, None], new, u1)


# ---- training records (host) ---------------------------------------------------------------------------------------

def record(geom, maps, x, u, p, t, *, positron=False, seed=0, dtype=np.float64, **transport_kw):
    """One training transport of the default CE chain with the envelope record (cechain_jax.transport with
    :data:`CHAIN`, as DeviceChain), host arrays. transport_kw: performance settings only (:data:`PERFORMANCE_KW`);
    the physics settings are pinned in the libraries' identities. Returns a dict of the start, envelope and plane
    states per birth (NumPy)."""
    import jax
    from . import cechain as C, cechain_jax as CJ
    fr = target_frame(geom)
    x, u, p, t = (np.asarray(v, float) for v in (x, u, p, t))
    _refuse_outside(fr, x)
    other = sorted(set(transport_kw) - set(PERFORMANCE_KW))
    if other:
        raise ValueError(f"entrylib.record: {other} would change the CE-chain physics (pinned: {CHAIN})")
    kw = dict(CHAIN, unroll=True, shrink=2)
    kw.update(transport_kw)
    r = CJ.transport(jax.random.PRNGKey(seed), geom, maps, x, u, p, t, dtype=dtype, positron=bool(positron),
                     envelope=envelope(fr), **kw)
    return dict(species=np.full(len(x), int(bool(positron)), np.int8), x0=x, u0=u / np.linalg.norm(u, axis=1)[:, None],
                T0=_kinetic(p), t0=t, env_ok=np.asarray(r.env_ok, bool), env_late=np.asarray(r.env_late, bool),
                env_side=np.asarray(r.env_side, np.int8), env_x=np.asarray(r.env_x, float),
                env_u=np.asarray(r.env_u, float), env_T=np.asarray(r.env_T, float), env_t=np.asarray(r.env_t, float),
                has_entry=np.asarray(r.fate) == C.PLANE, x1=np.asarray(r.x, float), u1=np.asarray(r.u, float),
                T1=np.asarray(r.T, float), t1=np.asarray(r.t, float))


def save_record(path, rec):
    np.savez_compressed(path, **rec)


def load_record(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def concat(records):
    return {k: np.concatenate([r[k] for r in records]) for k in records[0]}


# ---- build (host) --------------------------------------------------------------------------------------------------

def _edges(v, nb):
    """At most nb quantile bins of v (unique edges, outer edges at -inf/+inf-like values of v's range)."""
    if len(v) == 0:
        return np.array([0.0, 1.0])
    q = np.unique(np.quantile(v, np.linspace(0.0, 1.0, nb + 1)))
    if q.size < 2:
        q = np.array([q[0] - 1.0, q[0] + 1.0])
    q[0], q[-1] = -1e30, 1e30
    return q


def _edges_n(v, nb):
    """Exactly nb quantile bins of v (repeated inner edges leave empty bins), for edges stacked in one array."""
    if len(v) == 0:
        return np.r_[-1e30, np.linspace(0.0, 1.0, nb - 1), 1e30] if nb > 1 else np.array([-1e30, 1e30])
    q = np.quantile(v, np.linspace(0.0, 1.0, nb + 1))
    q[0], q[-1] = -1e30, 1e30
    return q


def _bins(edges, v, xp=np):
    return xp.clip(xp.searchsorted(edges, v, side="right") - 1, 0, edges.shape[0] - 2)


def _scale(keys, scales):
    return keys * (COS_SCALE / np.asarray(scales, keys.dtype))


def _table(prefix, group, coarse, n_groups, n_coarse, skeys, window_key, outputs):
    """Arrays of one stage: donors sorted by (group, window key, row), per-group start/count and the window; the
    coarse groups' order/start/count for the fallback draw."""
    from hepsimlib import donors as HD
    order, start, count, ks, window = HD.window_table(group, skeys[:, window_key], n_groups, MAX_DISTANCE)
    corder = np.lexsort((np.arange(len(coarse)), coarse))
    ccount = np.bincount(coarse, minlength=n_coarse).astype(np.int64)
    cstart = np.r_[0, np.cumsum(ccount[:-1])].astype(np.int64)
    out = {f"{prefix}order": order.astype(np.int64), f"{prefix}start": start, f"{prefix}count": count,
           f"{prefix}skey": ks, f"{prefix}keys": skeys[order], f"{prefix}window": np.int64(window),
           f"{prefix}corder": corder.astype(np.int64), f"{prefix}cstart": cstart, f"{prefix}ccount": ccount}
    out.update({prefix + k: v for k, v in outputs.items()})
    return out


def build(records, geom, maps_identity, storage=np.float32):
    """Both stages from training records (:func:`record`, concatenated or a list). Returns (target arrays, ds
    arrays); floats stored as ``storage`` (float32: half the size, about 1e-4 mm and 1e-5 MeV of rounding)."""
    rec = concat(records) if isinstance(records, (list, tuple)) else records
    fr = target_frame(geom)
    st = np.dtype(storage)
    sp = rec["species"].astype(np.int64)
    nf = len(fr["foil_z"])
    # stage 1: every training start
    k, phi, kk = keys1(np, fr, rec["x0"], rec["u0"], rec["T0"])
    e1 = _edges(rec["T0"], NT1)
    nt1 = len(e1) - 1
    coarse1 = sp * nf + k
    group1 = coarse1 * nt1 + _bins(e1, rec["T0"])
    org = np.array([fr["ax"], 0.0, fr["zc"]])
    ok = rec["env_ok"]
    out1 = dict(exited=ok, side=np.where(ok, rec["env_side"], -1).astype(np.int8),
                x=np.where(ok[:, None], _rotz(np, rec["env_x"] - org, -phi), 0.0).astype(st),
                u=np.where(ok[:, None], _rotz(np, rec["env_u"], -phi), 0.0).astype(st),
                dT=np.where(ok, rec["env_T"] - rec["T0"], 0.0).astype(st),
                dt=np.where(ok, rec["env_t"] - rec["t0"], 0.0).astype(st),
                z0=(rec["x0"][:, 2] - fr["zc"]).astype(st), uz0=rec["u0"][:, 2].astype(st), T0=rec["T0"].astype(st),
                ds_row=np.where(ok, np.cumsum(ok) - 1, -1).astype(np.int64))   # stage-2 rows are the exits in order
    t1 = _table("", group1, coarse1, 2 * nf * nt1, 2 * nf, _scale(kk, SCALES1).astype(st), W1, out1)
    t1.update(schema=np.int64(SCHEMA), t_edges=e1, foil_z=fr["foil_z"], foil_ht=fr["foil_ht"],
              foil_rin=fr["foil_rin"], foil_rout=fr["foil_rout"], r_env=np.float64(fr["r_env"]),
              half_length=np.float64(fr["z_hi"] - fr["zc"]), scales=np.asarray(SCALES1, float),
              identity=np.array(target_identity(fr, maps_identity)))
    # stage 2: every exit
    j = np.flatnonzero(ok)
    side = rec["env_side"][j].astype(np.int64)
    phi2, k2 = keys2(np, fr, rec["env_x"][j], rec["env_u"][j], rec["env_T"][j], side)
    e2 = _edges(rec["env_T"][j], NT2)
    nt2 = len(e2) - 1
    face = side < 2
    s_edges = np.stack([_edges_n(k2[face, 0], NS2), _edges_n(k2[~face, 0], NS2)])
    ns2 = NS2
    sbin = np.where(face, _bins(s_edges[0], k2[:, 0]), _bins(s_edges[1], k2[:, 0]))
    coarse2 = sp[j] * SIDES + side
    group2 = (coarse2 * nt2 + _bins(e2, rec["env_T"][j])) * ns2 + sbin
    has = rec["has_entry"][j]
    out2 = dict(has_entry=has,
                x=np.where(has[:, None], _rotz(np, rec["x1"][j] - org, -phi2), 0.0).astype(st),
                u=np.where(has[:, None], _rotz(np, rec["u1"][j], -phi2), 0.0).astype(st),
                dT=np.where(has, rec["T1"][j] - rec["env_T"][j], 0.0).astype(st),
                dt=np.where(has, rec["t1"][j] - rec["env_t"][j], 0.0).astype(st),
                z0=(rec["env_x"][j, 2] - fr["zc"]).astype(st), uz0=rec["env_u"][j, 2].astype(st),
                T0=rec["env_T"][j].astype(st))
    t2 = _table("", group2, coarse2, 2 * SIDES * nt2 * ns2, 2 * SIDES, _scale(k2, SCALES2).astype(st), W2, out2)
    t2.update(schema=np.int64(SCHEMA), t_edges=e2, s_edges=s_edges, ax=np.float64(fr["ax"]), zc=np.float64(fr["zc"]),
              r_env=np.float64(fr["r_env"]), z_lo=np.float64(fr["z_lo"]), z_hi=np.float64(fr["z_hi"]),
              scales=np.asarray(SCALES2, float), identity=np.array(layout_identity(geom, maps_identity)),
              target_identity=np.array(target_identity(fr, maps_identity)))
    return t1, t2


# ---- manifests, save, load -----------------------------------------------------------------------------------------

def _fields(name, kind_text, axes_text, outputs, tab, **provenance):
    fields = dict(
        name=name, subsystem="beam", version=1, kind="transfer", description=kind_text,
        axes=[], outputs=outputs,
        dtype=dict(storage={"keys and outputs": str(tab["keys"].dtype), "edges": "float64", "indices": "int64"},
                   compute=["float32", "float64"],
                   notes="keys and outputs cast to the compute dtype on the device; indices int64 (JAX x64)"),
        rng=dict(host="numpy.random.Generator: two uniforms per row and stage (sample_numpy)",
                 device="jax.random key: two uniforms per row and stage (sample); the chain passes fold_in(key, 7)",
                 draws_per_row=4),
        domain=dict(coverage=axes_text + "; starts outside the target envelope are refused",
                    fallbacks=[dict(name=FALLBACK, levels={
                        "0": "the picked donor (one of the K nearest) within max_distance",
                        "1": "the picked donor (still one of the cell's K nearest) beyond max_distance (stage 2: the "
                             "entry state of the stage-1 donor's own path where it enters, the picked donor's "
                             "decision whether to enter)",
                        "2": "uniform in the coarse group (empty cell)", "3": "no donor: no exit"},
                                    description="the level is the picked donor's: a pick beyond max_distance "
                                    "is one of the cell's K nearest, not a uniform donor")]),
        assumptions=[dict(name="axial symmetry", description="target, absorbers and DS field symmetric about the DS "
                          "axis: the entrance azimuth is not a key, donors are turned to the query's", tested=False),
                     dict(name="energy shift", description="the query takes the donor's energy change, from a donor "
                          "within the energy bin and the key scales; an energy at or below zero has stopped",
                          tested=False),
                     dict(name="time transfer", description="the donor's time change scaled by the speed ratio of the "
                          "starts, plus the axial offset of the starts over the query's axial velocity when both go "
                          f"the same way along the axis (|u_z| > {UZ_MIN})", tested=False),
                     dict(name="pitch transfer", description="both stages: the donor's sin(theta) at the stage's end "
                          "scaled by the query's over the donor's at its start (the field sets the ratio of the sines; "
                          "material loss scales transverse and total momentum alike; both start sines above "
                          f"{PERP_MIN}, sine capped at {S_CAP}); multiple scattering does not scale with the sine, so "
                          "the ratio also stretches the donor's scattering, the more the farther its pitch",
                          tested=False),
                     dict(name="mirror edge in pitch", description="stage 2: cos(theta) weighted "
                          f"{BACK_W} below zero, so upstream-going queries take donors at their own pitch; whether "
                          "the track comes back to the plane is a sharp edge in it", tested=False),
                     dict(name="far stage-2 continuation", description="a stage-2 query whose picked donor is beyond "
                          "max_distance takes the entry state of its stage-1 donor's own training path where that "
                          "path enters (keeping the correlation of the two stages' energy losses); whether it enters "
                          "is the picked donor's", tested=False)],
        config_hash=LH.digest(dict(K=K, max_distance=MAX_DISTANCE, cos_scale=COS_SCALE, keys1=KEYS1, scales1=SCALES1,
                                   keys2=KEYS2, scales2=SCALES2, nt1=NT1, nt2=NT2, ns2=NS2, margin=MARGIN,
                                   draw="nearest_centered", uz_min=UZ_MIN, perp_min=PERP_MIN, s_cap=S_CAP,
                                   back_w=BACK_W, far2="own_path", pitch="sine_ratio",
                                   schema=SCHEMA)))
    reasons = dict(source="not given to save()", generator="not given to save()", release="not given to save()",
                   seeds="not given to save()", geometry="not given to save()", split="not given to save()")
    fields.update(provenance)
    if "validation" not in provenance:
        fields["validation"] = dict(status="not validated", record=None)
    unrecorded = dict(provenance.get("unrecorded", {}))
    for k, why in reasons.items():
        if fields.get(k) is None:
            fields[k] = None
            unrecorded.setdefault(k, why)
    fields["unrecorded"] = unrecorded
    return fields


def manifest_target(tab, **provenance):
    outputs = [dict(name="exited", unit="1", dtype="bool", description="left the target envelope (False: stopped)"),
               dict(name="x", unit="mm", dtype="float", description="exit position, target frame, donor azimuth 0"),
               dict(name="u", unit="1", dtype="float", description="exit direction, donor azimuth 0"),
               dict(name="dT", unit="MeV", dtype="float", description="exit minus start kinetic energy"),
               dict(name="dt", unit="ns", dtype="float", description="exit minus start time"),
               dict(name="side", unit="1", dtype="int8", description="exit surface 0-3 (cechain_jax envelope)"),
               dict(name="z0", unit="mm", dtype="float", description="start z minus the target centre (time transfer)"),
               dict(name="uz0", unit="1", dtype="float", description="start direction z (time transfer)"),
               dict(name="T0", unit="MeV", dtype="float", description="start kinetic energy (time transfer)"),
               dict(name="ds_row", unit="1", dtype="int64", description="the record's own row of the downstream "
                    "library (-1: no exit); far stage-2 draws continue it")]
    return _fields(TARGET, "Stopping target transfer: start state (species, foil, depth, r, cos(theta), psi, T) -> "
                   "first exit from the target envelope or none, drawn whole from the nearest training donors of the "
                   "default CE chain (opt-in approximation ce_transport=library, stage 1).",
                   "starts in the target foils; energies of the training spectra", outputs, tab, **provenance)


def manifest_ds(tab, **provenance):
    outputs = [dict(name="has_entry", unit="1", dtype="bool", description="reached the tracker entry plane"),
               dict(name="x", unit="mm", dtype="float", description="entry position, target frame, exit azimuth 0"),
               dict(name="u", unit="1", dtype="float", description="entry direction, exit azimuth 0"),
               dict(name="dT", unit="MeV", dtype="float", description="entry minus exit kinetic energy"),
               dict(name="dt", unit="ns", dtype="float", description="entry minus exit time"),
               dict(name="z0", unit="mm", dtype="float", description="exit z minus the target centre (time transfer)"),
               dict(name="uz0", unit="1", dtype="float", description="exit direction z (time transfer)"),
               dict(name="T0", unit="MeV", dtype="float", description="exit kinetic energy (time transfer)")]
    return _fields(DS, "Downstream transfer: target-envelope exit state (species, surface, surface coordinate, "
                   "cos(theta), psi, T) -> tracker entry plane state or lost, drawn whole from the nearest training "
                   "donors of the default CE chain (opt-in approximation ce_transport=library, stage 2); the "
                   "layout (target placement, absorbers, plane, field maps) is pinned by identity.",
                   "exits of the training starts", outputs, tab, **provenance)


def save_target(path, tab, **provenance):
    return LS.save(Path(path), tab, manifest_target(tab, **provenance))


def save_ds(path, tab, **provenance):
    return LS.save(Path(path), tab, manifest_ds(tab, **provenance))


def load(target_path, ds_path, geom, maps_identity):
    """Both stages (arrays, read-only), checked against the run's geometry and field maps: stage 1 against the
    target, stage 2 against the whole layout and against stage 1's target, and the two files against each other
    (:func:`_check_pair`: from one build). A mismatch is refused."""
    t1 = LS.load(Path(target_path), expect={"name": TARGET}).as_dict()
    t2 = LS.load(Path(ds_path), expect={"name": DS}).as_dict()
    for name, t, path in ((TARGET, t1, target_path), (DS, t2, ds_path)):
        if int(t["schema"]) != SCHEMA:
            raise LibraryMismatch(f"{path}: {name} schema {int(t['schema'])}, this code reads schema {SCHEMA}; "
                                  "rebuild the library from its training records")
    fr = target_frame(geom)
    want = target_identity(fr, maps_identity)
    if str(t1["identity"]) != want:
        raise LibraryMismatch(f"{TARGET}: built for another target, placement, field or chain "
                              f"({t1['identity']} != {want})")
    if str(t2["target_identity"]) != str(t1["identity"]):
        raise LibraryMismatch(f"{DS}: built with another target library than this {TARGET}")
    if str(t2["identity"]) != layout_identity(geom, maps_identity):
        raise LibraryMismatch(f"{DS}: built for another layout, field or chain ({t2['identity']})")
    _check_pair(t1, t2, target_path, ds_path)
    return dict(target=t1, ds=t2, frame=fr)


def _check_pair(t1, t2, target_path, ds_path):
    """Refuse a target and a downstream file from different builds (the identities match for every build of one
    layout): stage 1 points into stage 2 by row number (``ds_row``), so every exit of stage 1 must be the start of its
    stage-2 row, in energy (start plus change), exit z and exit direction z, within the storage rounding."""
    ex = np.asarray(t1["exited"], bool)
    n2 = len(t2["T0"])
    rows = np.asarray(t1["ds_row"])[ex]
    ok = int(ex.sum()) == n2 and np.array_equal(rows, np.arange(n2))
    if ok and n2:
        f = np.float64
        pairs = ((f(t1["T0"][ex]) + f(t1["dT"][ex]), f(t2["T0"]), 1e-4),
                 (f(t1["x"][ex, 2]), f(t2["z0"]), 1e-3), (f(t1["u"][ex, 2]), f(t2["uz0"]), 1e-5))
        ok = all(np.allclose(a, b, rtol=1e-5, atol=tol) for a, b, tol in pairs)
    if not ok:
        raise LibraryMismatch(f"{ds_path}: not the {DS} built with {target_path} (its rows are not the exits of "
                              f"this {TARGET}); load the pair from one build")


# ---- draws ---------------------------------------------------------------------------------------------------------

def _periodic(d, period):
    return d - period * np.round(d / period) if period else d


def _psi_period(scales, psi):
    return 2 * np.pi * COS_SCALE / scales[psi]


def _draw_numpy(t, group, coarse, kq, u, psi):
    """Host twin of the device draw (hepsimlib.donors.nearest_centered; tests and small checks)."""
    from hepsimlib import donors as HD
    per = _psi_period(t["scales"], psi)
    wk = W1 if kq.shape[1] == len(KEYS1) else W2
    keys = t["keys"]

    def metric(i, pos):
        d = keys[pos].astype(float) - kq[i]
        d[:, psi] = _periodic(d[:, psi], per)
        return np.sum(d * d, axis=1)
    start, count = t["start"][group], t["count"][group]
    row, d2 = HD.nearest_centered(t["skey"], t["order"], start, count, kq[:, wk], MAX_DISTANCE, int(t["window"]),
                                  metric, u[:, 0], k=K)
    level = np.where(count > 0, np.where(d2 <= MAX_DISTANCE ** 2, 0, 1), 3).astype(np.int8)
    for i in np.flatnonzero(count == 0):
        cs, cc = int(t["cstart"][coarse[i]]), int(t["ccount"][coarse[i]])
        if cc:
            row[i], level[i] = t["corder"][cs + min(int(u[i, 1] * cc), cc - 1)], 2
    return np.where(level < 3, row, -1), level


def _stage1_cells(xp, t1, fr, x, u, T, species, nf):
    k, phi, kk = keys1(xp, fr, x, u, T)
    e1 = xp.asarray(t1["t_edges"])
    nt1 = e1.shape[0] - 1
    coarse = species * nf + k
    group = coarse * nt1 + _bins(e1, T, xp)
    return group, coarse, phi, kk * (COS_SCALE / xp.asarray(t1["scales"], kk.dtype))


def _stage2_cells(xp, t2, fr, x, u, T, side, species):
    phi, kk = keys2(xp, fr, x, u, T, side)
    e2, se = xp.asarray(t2["t_edges"]), xp.asarray(t2["s_edges"])
    nt2, ns2 = e2.shape[0] - 1, se.shape[1] - 1
    sidec = xp.clip(side, 0, SIDES - 1)
    sbin = xp.where(sidec < 2, _bins(se[0], kk[:, 0], xp), _bins(se[1], kk[:, 0], xp))
    coarse = species * SIDES + sidec
    group = (coarse * nt2 + _bins(e2, T, xp)) * ns2 + sbin
    return group, coarse, phi, kk * (COS_SCALE / xp.asarray(t2["scales"], kk.dtype))


def _entry_row(xp, t1, t2, r1, r2, l2, Te):
    """The stage-2 row that gives the entry state: the drawn row ``r2``, or at level 1 (the picked stage-2 donor beyond
    max_distance) the stage-1 donor's own stage-2 row where that path reaches the plane and the query's energy
    ``Te`` plus its change stays above zero. Whether the query enters stays the drawn row's decision."""
    s = t1["ds_row"][r1]
    sc = xp.maximum(s, 0)
    own = (l2 == 1) & (s >= 0) & t2["has_entry"][sc] & (Te + t2["dT"][sc] > 0)
    return xp.where(own, sc, r2)


def sample_numpy(lib, rng, x, u, T, t, positron=False):
    """Host twin of :func:`sample` (float64; draws the same distribution, not the same numbers)."""
    return sample_numpy_uniforms(lib, rng.uniform(size=(len(x), 4)), x, u, T, t, positron)


def sample_numpy_uniforms(lib, us, x, u, T, t, positron=False):
    """:func:`sample_numpy` with the uniforms given (n, 4): with the same float64 uniforms it gives the device draw's
    donors (:func:`sample_uniforms`)."""
    t1, t2, fr = lib["target"], lib["ds"], lib["frame"]
    x, u, T, t = (np.asarray(v, float) for v in (x, u, T, t))
    u = _unit(np, u)
    us = np.asarray(us, float)
    _refuse_outside(fr, x)
    n = len(x)
    sp = np.full(n, int(bool(positron)))
    org = np.array([fr["ax"], 0.0, fr["zc"]])
    g, c, phi, kq = _stage1_cells(np, t1, fr, x, u, T, sp, len(fr["foil_z"]))
    r1, l1 = _draw_numpy(t1, g, c, kq, us[:, :2], PSI1)
    rr = np.maximum(r1, 0)
    xe = _rotz(np, t1["x"][rr].astype(float), phi) + org
    Te = T + t1["dT"][rr]
    ue = _pitch(np, _rotz(np, t1["u"][rr].astype(float), phi), u[:, 2], t1["uz0"][rr].astype(float))
    zq = x[:, 2] - fr["zc"]
    te = t + _transit(np, t1["dt"][rr].astype(float), t1["T0"][rr].astype(float), t1["z0"][rr].astype(float),
                      t1["uz0"][rr].astype(float), T, zq, u[:, 2])
    ex = (l1 < 3) & t1["exited"][rr] & (Te > 0)
    side = t1["side"][rr].astype(np.int64)
    Tq2 = np.maximum(Te, 0.0)
    g2, c2, phi2, kq2 = _stage2_cells(np, t2, fr, xe, ue, Tq2, side, sp)
    r2, l2 = _draw_numpy(t2, g2, c2, kq2, us[:, 2:], PSI2)
    rr2 = np.maximum(r2, 0)
    has = ex & (l2 < 3) & t2["has_entry"][rr2] & (Te + t2["dT"][rr2] > 0)
    rr2 = _entry_row(np, t1, t2, rr, rr2, l2, Te)
    T1 = Te + t2["dT"][rr2]
    t1_ = te + _transit(np, t2["dt"][rr2].astype(float), t2["T0"][rr2].astype(float), t2["z0"][rr2].astype(float),
                        t2["uz0"][rr2].astype(float), Tq2, xe[:, 2] - fr["zc"], ue[:, 2])
    u1 = _pitch(np, _rotz(np, t2["u"][rr2].astype(float), phi2), ue[:, 2], t2["uz0"][rr2].astype(float))
    return dict(has_entry=has, x=_rotz(np, t2["x"][rr2].astype(float), phi2) + org, u=u1, T=np.maximum(T1, 0.0),
                t=t1_, exited=ex, level1=l1, level2=np.where(ex, l2, -1))


class DeviceEntry(NamedTuple):
    target: dict                # device arrays of stage 1
    ds: dict                    # device arrays of stage 2
    frame: dict                 # target frame: ax, zc, r_env, z_lo, z_hi (floats), foil_z, foil_ht (device)
    static: tuple               # (window 1, window 2, bisection steps 1, 2, psi period 1, 2): compile constants


def to_device(lib, dtype=np.float64):
    """Device copy: float tables in dtype, indices int64 (needs jax_enable_x64, as the chain's response layer)."""
    import jax
    import jax.numpy as jnp
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("entrylib.to_device: needs jax_enable_x64 (int64 donor indices)")
    dt = np.dtype(dtype)

    def dev(t):
        out = {}
        for k, v in t.items():
            a = np.asarray(v)
            if a.dtype.kind in "US" or a.ndim == 0:
                continue
            out[k] = jnp.asarray(a, dt) if a.dtype.kind == "f" else jnp.asarray(a)
        return out
    t1, t2, fr = lib["target"], lib["ds"], lib["frame"]
    frame = {k: float(fr[k]) for k in ("ax", "zc", "r_env", "z_lo", "z_hi")}
    frame.update(foil_z=jnp.asarray(fr["foil_z"], dt), foil_ht=jnp.asarray(fr["foil_ht"], dt))
    it = lambda t: int(np.max(t["count"])).bit_length() + 1
    static = (int(t1["window"]), int(t2["window"]), it(t1), it(t2), float(_psi_period(t1["scales"], PSI1)),
              float(_psi_period(t2["scales"], PSI2)))
    return DeviceEntry(dev(t1), dev(t2), frame, static)


def _draw_jax(t, window, iters, period, group, coarse, kq, u, wk, psi):
    import jax.numpy as jnp
    from hepsimlib import donors as HD
    start, count = t["start"][group], t["count"][group]

    def metric(ci):
        d = t["keys"][ci] - kq[:, None, :]
        dp = d[..., psi]
        d = d.at[..., psi].set(dp - period * jnp.round(dp / period))
        return jnp.sum(d * d, axis=-1)
    row, d2 = HD.nearest_centered_jax(t["skey"], t["order"], start, count, kq[:, wk], MAX_DISTANCE, window, iters,
                                      metric, u[:, 0], k=K)
    cs, cc = t["cstart"][coarse], t["ccount"][coarse]
    last = t["order"].shape[0] - 1
    crs = t["corder"][jnp.clip(cs + jnp.minimum((u[:, 1] * cc).astype(jnp.int64), cc - 1), 0, last)]
    level = jnp.where(count > 0, jnp.where(d2 <= MAX_DISTANCE * MAX_DISTANCE, 0, 1),
                      jnp.where(cc > 0, 2, 3)).astype(jnp.int8)
    return jnp.where(level == 2, crs, row), level


def sample(dl, key, x, u, T, t, positron=False, chunk=None):
    """Device draw of the tracker-entry state of each start (x, u [n, 3], T kinetic energy, t; device or host
    arrays, computed in the library's device dtype). Returns dict has_entry, x, u, T, t (the plane state; not
    meaningful where has_entry is False), exited (left the target), level1, level2 (donor levels; level2 -1 without
    an exit). Starts outside the target envelope are refused before any draw (one host read). Directions need not be
    unit vectors. chunk: queries per draw step (default :data:`CHUNK`)."""
    import jax
    dt = dl.target["keys"].dtype
    return sample_uniforms(dl, jax.random.uniform(key, (len(x), 4), dt), x, u, T, t, positron, chunk)


def sample_uniforms(dl, us, x, u, T, t, positron=False, chunk=None):
    """:func:`sample` with the uniforms given (n, 4): stage 1 takes columns 0-1, stage 2 columns 2-3."""
    import jax.numpy as jnp
    fr = dl.frame
    dt = dl.target["keys"].dtype
    x, u, T, t, us = (jnp.asarray(v, dt) for v in (x, u, T, t, us))
    u = _unit(jnp, u)
    out = (jnp.hypot(x[:, 0] - fr["ax"], x[:, 1]) > fr["r_env"]) | (x[:, 2] < fr["z_lo"]) | (x[:, 2] > fr["z_hi"])
    bad = np.flatnonzero(np.asarray(out))
    if bad.size:
        raise OutOfDomain(TARGET, "start position (target envelope)", bad)
    return _sample_jit()(dl.target, dl.ds, dl.frame, us, x, u, T, t, static=dl.static, positron=bool(positron),
                         chunk=int(chunk or CHUNK))


def _sample_impl(t1, t2, fr, us, x, u, T, t, static, positron, chunk):
    """The draw of every query, in steps of ``chunk`` queries (lax.map; the last step padded with copies of the
    first query, which is inside the envelope), so the (queries x window x keys) gathers stay bounded."""
    import jax
    import jax.numpy as jnp
    n = x.shape[0]
    if n <= chunk:
        return _sample_rows(t1, t2, fr, us, x, u, T, t, static, positron)
    m = -(-n // chunk)
    pad = m * chunk - n

    def steps(a):
        a = jnp.concatenate([a, jnp.broadcast_to(a[:1], (pad,) + a.shape[1:])]) if pad else a
        return a.reshape((m, chunk) + a.shape[1:])
    out = jax.lax.map(lambda a: _sample_rows(t1, t2, fr, *a, static, positron), tuple(map(steps, (us, x, u, T, t))))
    return {k: v.reshape((m * chunk,) + v.shape[2:])[:n] for k, v in out.items()}


def _sample_rows(t1, t2, fr, us, x, u, T, t, static, positron):
    import jax.numpy as jnp
    w1, w2, it1, it2, per1, per2 = static
    n = x.shape[0]
    dt = x.dtype
    sp = jnp.full(n, int(positron), jnp.int64)
    org = jnp.asarray([fr["ax"], 0.0, fr["zc"]], dt)
    g, c, phi, kq = _stage1_cells(jnp, t1, fr, x, u, T, sp, fr["foil_z"].shape[0])
    r1, l1 = _draw_jax(t1, w1, it1, per1, g, c, kq, us[:, :2], W1, PSI1)
    xe = _rotz(jnp, t1["x"][r1], phi) + org
    Te = T + t1["dT"][r1]
    ue = _pitch(jnp, _rotz(jnp, t1["u"][r1], phi), u[:, 2], t1["uz0"][r1])
    te = t + _transit(jnp, t1["dt"][r1], t1["T0"][r1], t1["z0"][r1], t1["uz0"][r1], T, x[:, 2] - fr["zc"], u[:, 2])
    ex = (l1 < 3) & t1["exited"][r1] & (Te > 0)
    side = t1["side"][r1].astype(jnp.int64)
    Tq2 = jnp.maximum(Te, 0.0)
    g2, c2, phi2, kq2 = _stage2_cells(jnp, t2, fr, xe, ue, Tq2, side, sp)
    r2, l2 = _draw_jax(t2, w2, it2, per2, g2, c2, kq2, us[:, 2:], W2, PSI2)
    has = ex & (l2 < 3) & t2["has_entry"][r2] & (Te + t2["dT"][r2] > 0)
    r2 = _entry_row(jnp, t1, t2, r1, r2, l2, Te)
    T1 = Te + t2["dT"][r2]
    t1_ = te + _transit(jnp, t2["dt"][r2], t2["T0"][r2], t2["z0"][r2], t2["uz0"][r2], Tq2, xe[:, 2] - fr["zc"],
                        ue[:, 2])
    u1 = _pitch(jnp, _rotz(jnp, t2["u"][r2], phi2), ue[:, 2], t2["uz0"][r2])
    return dict(has_entry=has, x=_rotz(jnp, t2["x"][r2], phi2) + org, u=u1,
                T=jnp.maximum(T1, 0.0), t=t1_, exited=ex, level1=l1, level2=jnp.where(ex, l2, -1).astype(jnp.int8))


_JIT = []


def _sample_jit():
    """The jitted draw (tables are arguments, not constants; compiled per shape, dtype and static constants)."""
    if not _JIT:
        import jax
        _JIT.append(jax.jit(_sample_impl, static_argnames=("static", "positron", "chunk")))
    return _JIT[0]


def domain_counts(level1, level2, counter=None):
    """DomainCounter of a set of draws: the donor levels of each stage (host arrays from sample/sample_numpy)."""
    counter = counter or DomainCounter(TARGET)
    l1 = np.asarray(level1)
    l2 = np.asarray(level2)
    counter.add_lookups(int(l1.size))
    counter.add_levels(FALLBACK + "_target", l1)
    counter.add_levels(FALLBACK + "_ds", l2, mask=l2 >= 0)
    return counter
