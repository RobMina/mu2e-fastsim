"""The trigger track fit, Mu2eKinKal LoopHelixFit (Mu2e Offline v13_52_00, SimJob MDC2025bj) with KinKal v3.10.0
(v03_10_00) and the mu2e-trig-config v8_16_00 fit tables, on the device: the KalSeeds of TrigKSFDe, TrigAprKSF,
TrigAprUeKSF, TrigCalSeedFitDe and TrigMprKSFDe from their helix seeds, and KalSeedFilter on them.

Changes from the earlier reference (Offline v13_41_01, KinKal v3.9.0) that reach the trigger fit: the electron
radiative loss of KinKal #236 together with Offline #2168's ElectronBrehmsFraction, PiecewiseTrajectory::zTime with
LoopHelix::zTime's iteration (Offline #2204, KinKal v3.10.0), PiecewiseTrajectory::t0 with its fallback (KinKal
#231), LoopHelix's z reference (zref 0 for every piece of the fit: only the signed zero of the local z changes),
KKFit::createSeed clearing the ExtrapFailed / RangedOut flags, KalSeedFilter's configuration checks (Offline #2208),
and the per-straw strawHalfPropVelocity of Offline #2112.

One switch, the release (KINKAL_RELEASES; Fitter / settings kinkal_release, TRIGGER_KF_KINKAL in the chain), selects
every release-dependent rule together, so the modes cannot mix: "v3.10.0" (default) reproduces Offline v13_52_00
(SimJob MDC2025bj) with KinKal v3.10.0; "v3.9.0" reproduces Offline v13_41_01 with KinKal v3.9.0 (radiative loss and
its fraction 0.03, Mu2eKinKal::zTime's single step per piece, the front-piece t0 without fallback, no zref, the seed
flags kept, KalSeedFilter's v13_41_01 configuration handling), for replays made with that release. A menu whose
ElectronBrehmsFraction is not the release's raises. The per-straw strawHalfPropVelocity and StrawResponseMaker's
length checks are configuration (the same code in both releases) and follow the menu in either mode.

A port of the literal transcription tests/kinkal_reference.py (section numbers below are its sections), with the
stock arithmetic:

- float64 for every C++ double and float32 where stock stores a float, traced under `exact.strict` in both
  precisions of the chain; every product is rounded on its own (`exact.g`: XLA's CPU backend contracts a * b + c
  into a fused multiply-add, the stock build does not), every division keeps its quotient (`_dv`: XLA compiles a
  division by a constant or a broadcast value as a product with the reciprocal), SMatrix sums run forward and ROOT
  GenVector divides a vector as v * (1 / a);
- double libm: XLA's CPU sin, cos, atan2, log, pow, fmod and sqrt equal glibc's on every argument the reference fits
  produce (checked on 1.2 million arguments of production replays and on random ones); exp (TMath::Prob only) and acos
  (KKStrawMaterial's segment area) are XLA's, which differ from glibc's in the last bit for some arguments: the
  fit probability is stored as a float, so a one-ulp exp difference reaches the KalSeed only for a probability
  within one double ulp of a float rounding boundary; the segment area is needed only when the crossing's doca
  range is narrower than the straw ('range' path lengths), which the trigger configurations do not reach (flagged
  in `err`);
- float libm: cosf / sinf / atan2f are float32 jnp.cos / jnp.sin / jnp.arctan2 (XLA's CPU float trig equals glibc's),
  expf is mva.expf (glibc's algorithm); the BkgANN dense layers accumulate with fused multiply-adds as OpenBLAS sgemm
  does (a float product is exact in double, so the fma is the double sum rounded to float);
- the field is the BFieldManager of the Mau13 maps (bfgeom_no_tsu_ps_v01: DSMap, TSdMap, DSExtension, then WorldMap),
  trilinear in stock order; the inner maps only touch on planes, so BFCacheManager's last-map cache never matters;
- the straw axes (aligned straws, not the wires) come from a StrawHitTableDumper conditions dump (`kfgeom`, user
  supplied: no geometry table is shipped); the wires from the device conditions.

Structure: one fit per lane (a helix seed and the fit direction), lanes in chunks of B with a vmap inside a
fori_loop (as rhelix.py). In a lane, the straw hits, their crossings and the calo hit are vectorised; the effects
(measurements, materials, domain walls) are an id permutation kept in stock list order (std::list::sort is stable:
a stable argsort of the effect times every iteration), and the Kalman passes are while loops over the bounded part
of that list. FitState's lazy parameter <-> weight conversion is replicated (it decides which inversions happen).
Pieces of the fit trajectory, the domains and the effects have fixed capacities (`overflow` bits: 1 straw hits,
2 pieces, 4 domains). Stock behaviour the port flags instead of reproducing (`err` bits): 1 a field point on a map's
last grid plane (stock reads outside the map), 2 the 'range' straw path, 4 a non-terminating loop past its cap,
8 a drift-constrained or otherwise untranscribed hit state, 16 an exception outside the fit loop (stock would
throw from the module).
"""
from __future__ import annotations

import contextlib
import math
import os

import jax
import jax.numpy as jnp
import numpy as np

from mu2efastsim import fitmaterial as _fm, fitmaterial_jax as _fmj

from .exact import g as _g, m as _m, strict

F32, F64, I32, I64 = jnp.float32, jnp.float64, jnp.int32, jnp.int64
DBL_MAX = float(np.finfo(np.float64).max)
PI = math.pi
M_PI_2 = math.pi / 2.0
C_LIGHT = 2.99792458e+8 * 1000.0 / 1.e+9                # CLHEP::c_light, mm/ns
CBAR = C_LIGHT / 1000.0                                 # BFieldMap::cbar()
ZERO_FIELD = 1.0e-6
ELECTRON_MASS = float("0.510998910")
DETECTOR_ORIGIN = (-3904.0, 0.0, 10171.0)
INNER_MAPS = ("DSMap", "TSdMap", "DSExtension")
OUTER_MAPS = ("WorldMap",)
FIT_FLAG = {"HelixOK": 1 << 3, "KKLoopHelix": 1 << 21}
RAD, LAM, CX, CY, PHI0, T0 = range(6)
UNUSABLE, INACTIVE, LEFT, NULL, RIGHT = -3, -2, -1, 0, 1
ALGO = {"unknown": -1, "none": 0, "CAD": 1, "BkgANN": 3}
KKSH = {"TOT": 1 << 0, "AbsDrift": 1 << 1, "DriftDt": 1 << 2}
WHS_MASK = {"Inactive": 1 << 0, "Null": 1 << 1, "Drift": 1 << 2}
CONVERGED, UNCONVERGED, LOWNDOF, GAPDIV, PARDIV, CHIDIV, OUTSIDEMAP, FAILED, UNPHYSICAL, UNFIT = 0, 1, 2, 3, 4, 5, 6, 7, 8, -1
FWD, BWD = 1, -1
STRAW_LEVEL = 5
NH = 96                      # straw hits per fit (more: overflow bit 1)
ND = 160                     # field domains per fit (more: overflow bit 4; the reference reaches 146 on cosmics)
NP = NH + ND + 8             # fit-trajectory pieces (more: overflow bit 2)
NIT = 4                      # per-fit loop cap multiplier for the unbounded stock loops (err bit 4)
OVF_HITS, OVF_PIECES, OVF_DOMAINS = 1, 2, 4
ERR_LASTPLANE, ERR_RANGEPATH, ERR_LOOP, ERR_STATE, ERR_THROW = 1, 2, 4, 8, 16


# ------------------------------------------------------------------------------------------- reference releases
# The one release switch: every rule of the fit that differs between the two references is tied to a row, so no
# mode can mix them. "v3.10.0" (default): Offline v13_52_00 (SimJob MDC2025bj) with KinKal v3.10.0. "v3.9.0": Offline
# v13_41_01 with KinKal v3.9.0, for the replays made with that release.
#   erad, ebrehms     DetMaterial's electron radiative loss (hepsimkernels ERAD_MODELS) and the KinKalMaterial
#                     ElectronBrehmsFraction it is paired with (KinKal #236 + Offline #2168; the menu must hold it)
#   ztime             "iterate": PiecewiseTrajectory::zTime with LoopHelix::zTime's iteration (Offline #2204);
#                     "single": Mu2eKinKal::zTime, one step thint + (z - z(thint)) / vz per piece
#   t0                "reference_time": PiecewiseTrajectory::t0 of KinKal #231 (start rules, fallback);
#                     "front": KinKal v3.9.0's, from the front piece's t0, piece moves on t0(), no fallback
#   zref              LoopHelix's local z adds zref (0 in the fit: only the sign of a zero z changes)
#   clear_extrap_flags  KKFit::createSeed clears ExtrapFailed / RangedOut
#   kalseedfilter     "v13_52_00": minNStrawHits an unsigned, an unknown fitdirection throws (Offline #2208);
#                     "v13_41_01": minNStrawHits a double truncated into an unsigned, an unknown fitdirection cuts
#                     nothing (dzdt 0)
# The configuration-driven parts (strawHalfPropVelocity per straw, StrawResponseMaker's length checks) are the same
# in both releases' Offline and follow the menu.
KINKAL_RELEASES = {
    "v3.10.0": {"offline": "v13_52_00", "erad": "kinkal_v3_10", "ebrehms": 0.09277414, "ztime": "iterate",
                "t0": "reference_time", "zref": True, "clear_extrap_flags": True, "kalseedfilter": "v13_52_00"},
    "v3.9.0": {"offline": "v13_41_01", "erad": "legacy", "ebrehms": 0.03, "ztime": "single", "t0": "front",
               "zref": False, "clear_extrap_flags": False, "kalseedfilter": "v13_41_01"},
}
KINKAL_RELEASE = "v3.10.0"
RELEASE_ENV = "TRIGGER_KF_KINKAL"
_RULES = []                  # release rows of the traces in progress (release_rules)


def release_table(release):
    """The rule row of a KinKal release; ValueError naming the releases for an empty or unknown one."""
    if release not in KINKAL_RELEASES:
        raise ValueError(f"KinKal release must be one of {sorted(KINKAL_RELEASES)}, not {release!r}")
    return KINKAL_RELEASES[release]


def release_from_env(environ=None):
    """The release TRIGGER_KF_KINKAL selects (unset: KINKAL_RELEASE); ValueError for an empty or unknown value."""
    env = os.environ if environ is None else environ
    if RELEASE_ENV not in env:
        return KINKAL_RELEASE
    v = env[RELEASE_ENV]
    if v not in KINKAL_RELEASES:
        raise ValueError(f"{RELEASE_ENV}={v!r}: set it to one of {sorted(KINKAL_RELEASES)} or leave it unset "
                         f"(default {KINKAL_RELEASE})")
    return v


@contextlib.contextmanager
def release_rules(release):
    """Trace the fit with the rules of `release` (Fitter.traced does); outside, the rules are KINKAL_RELEASE's."""
    _RULES.append(release_table(release))
    try:
        yield
    finally:
        _RULES.pop()


def _rule(key):
    return (_RULES[-1] if _RULES else KINKAL_RELEASES[KINKAL_RELEASE])[key]


# ------------------------------------------------------------------------------------------------ arithmetic
def _dv(a, b):
    """a / b with its IEEE quotient, never a reciprocal product: the divisor is made per element by ORing its bits
    with a zero the compiler cannot see through (as rhelix._div), and the quotient is rounded on its own."""
    a = jnp.asarray(a)
    b = jnp.asarray(b, a.dtype) if not hasattr(b, "dtype") else jnp.asarray(b)
    dt = jnp.result_type(a.dtype, b.dtype)
    a, b = a.astype(dt), b.astype(dt)
    shp = jnp.broadcast_shapes(a.shape, b.shape)
    a, b = jnp.broadcast_to(a, shp), jnp.broadcast_to(b, shp)
    it = I64 if dt == F64 else I32
    z = jnp.minimum(jnp.abs(jax.lax.bitcast_convert_type(a, it) >> 1), 0)
    return _g(a / jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(b, it) | z, dt))


def _opaque(c, like):
    """The constant c as a per-element value the compiler cannot see through (bits ORed with an opaque zero)."""
    like = jnp.asarray(like, F64)
    z = jnp.minimum(jnp.abs(jax.lax.bitcast_convert_type(like, I64) >> 1), 0)
    cb = jnp.broadcast_to(jnp.asarray(c, F64), like.shape)
    return jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(cb, I64) | z, F64)


def _pow(a, b):
    """pow(a, b) as libm computes it: XLA rewrites a power with a constant operand (x^3 as products, 10^y via exp), so
    both operands are made opaque per element."""
    a, b = jnp.asarray(a, F64), jnp.asarray(b, F64)
    shp = jnp.broadcast_shapes(a.shape, b.shape)
    a, b = jnp.broadcast_to(a, shp), jnp.broadcast_to(b, shp)
    return _g(jnp.power(_opaque(a, b), _opaque(b, a)))


def _sqrt(x):
    return _g(jnp.sqrt(x))


def _f(x):
    """float(x) as C++ rounds it, subnormal floats included: XLA's CPU conversion flushes a double below FLT_MIN to
    zero, so that range is rounded by hand (|x| / 2^-149 to the nearest integer, ties to even, as the float's bits)."""
    x = jnp.asarray(x)
    y = x.astype(F32)
    if x.dtype != F64:
        return y
    a = jnp.abs(x)
    sub = (a < 2.0 ** -126) & (a > 0)
    m = jnp.round(jnp.where(sub, a, 0.0) * 2.0 ** 149).astype(I32)
    bits = m | jnp.where(x < 0, jnp.int32(-2 ** 31), jnp.int32(0))
    return jnp.where(sub, jax.lax.bitcast_convert_type(bits, F32), y)


def _d(x):
    return jnp.asarray(x).astype(F64)


def _fl(x):
    """A FHiCL value read as a float (fhicl::Atom<float>), held in a double."""
    return float(np.float32(float(x)))


def _copysign(a, b):
    return jnp.copysign(jnp.asarray(a, F64), b)


def _w(c, a, b):
    """where(c, a, b) over pytrees; c broadcasts along the leading axes."""
    c = jnp.asarray(c)

    def one(x, y):
        x, y = jnp.asarray(x), jnp.asarray(y)
        cc = c.reshape(c.shape + (1,) * (max(x.ndim, y.ndim) - c.ndim))
        return jnp.where(cc, x, y)

    return jax.tree.map(one, a, b)


def _fold(p, axis):
    """Forward sum along `axis` (SMatrix's meta_dot / meta_row_dot order): ((p0 + p1) + p2) + ..."""
    p = jnp.moveaxis(p, axis, 0)
    s = p[0]
    for i in range(1, p.shape[0]):
        s = p[i] + s
    return s


def dot3(a, b):
    p = _g(a * b)
    return (p[0] + p[1]) + p[2]


def cross3(a, b):
    return jnp.stack([_g(a[1] * b[2]) - _g(b[1] * a[2]), _g(a[2] * b[0]) - _g(b[2] * a[0]),
                      _g(a[0] * b[1]) - _g(b[0] * a[1])])


def mag(v):
    return _sqrt(dot3(v, v))


def rho(v):
    return _sqrt(_g(v[0] * v[0]) + _g(v[1] * v[1]))


def scale(v, s):
    return _g(v * s)


def divide(v, s):
    """DisplacementVector3D / scalar: v * (1 / a)."""
    return _g(v * _dv(1.0, s))


def unit(v):
    t = mag(v)
    return jnp.where(t == 0, v, divide(v, jnp.where(t == 0, 1.0, t)))


def rotate(m, v):
    """Rotation3D (9 components, row major) applied to v: row sums in column order."""
    M = m.reshape(3, 3)
    p = _g(M * v[None, :])
    return (p[:, 0] + p[:, 1]) + p[:, 2]


def rotation_axis_angle(axis, angle):
    u = unit(axis)
    uX, uY, uZ = u[0], u[1], u[2]
    s, c = jnp.sin(angle), jnp.cos(angle)
    o = 1.0 - c
    return jnp.stack([_m(o, uX, uX) + c, _m(o, uX, uY) - _g(s * uZ), _m(o, uX, uZ) + _g(s * uY),
                      _m(o, uY, uX) + _g(s * uZ), _m(o, uY, uY) + c, _m(o, uY, uZ) - _g(s * uX),
                      _m(o, uZ, uX) - _g(s * uY), _m(o, uZ, uY) + _g(s * uX), _m(o, uZ, uZ) + c])


def inverse_rot(m):
    return m[jnp.array([0, 3, 6, 1, 4, 7, 2, 5, 8])]


def matvec(M, v):
    return _fold(_g(M * v[None, :]), 1)


def vecmat(v, M):
    return _fold(_g(M * v[:, None]), 0)


def matmat(A, B):
    return _fold(_g(A[:, :, None] * B[None, :, :]), 1)


def sdot(a, b):
    return _fold(_g(a * b), 0)


def sim_vec(v, C):
    return sdot(v, matvec(C, v))


def sim_mat(Mx, S):
    """Similarity(M, S) = M S M^T: tmp = M * S, then the lower triangle of tmp * M^T, mirrored."""
    tmp = matmat(Mx, S)
    full = _fold(_g(tmp[:, None, :] * Mx[None, :, :]), 2)
    n = Mx.shape[0]
    lo = jnp.arange(n)[:, None] >= jnp.arange(n)[None, :]
    return jnp.where(lo, full, full.T)


def _cround(x):
    a = jnp.abs(x)
    r = jnp.floor(a)
    r = jnp.where(a - r >= 0.5, r + 1.0, r)
    return jnp.copysign(r, x)


# ----------------------------------------------------------------------------------------------- 2. the field
def _parse_header(path):
    import re
    grid = re.compile(r"^\s*grid\s+X0=([eE\d\-\+\.]+)\s+Y0=([eE\d\-\+\.]+)\s+Z0=([eE\d\-\+\.]+)\s+nX=([eE\d\-\+\.]+)"
                      r"\s+nY=([eE\d\-\+\.]+)\s+nZ=([eE\d\-\+\.]+)\s+dX=([eE\d\-\+\.]+)\s+dY=([eE\d\-\+\.]+)"
                      r"\s+dZ=([eE\d\-\+\.]+).*$")
    offs = re.compile(r"^\s*#\s+Origin\s+shift\s+for\s+Mu2e:\s+([eE\d\-\+\.]+)\s+([eE\d\-\+\.]+)\s+([eE\d\-\+\.]+).*$")
    flip = re.compile(r"^\s*extendY\s+flip=By.*$")
    X0 = None
    offset = (-3904.0, 0.0, 7929.0)
    flipy = False
    with open(path) as fh:
        for line in fh.read().split("\n")[:99]:
            m = grid.match(line)
            if m:
                g = m.groups()
                X0 = [float(g[0]), float(g[1]), float(g[2])]
                dim = [int(float(g[3])), int(float(g[4])), int(float(g[5]))]
                dX = [float(g[6]), float(g[7]), float(g[8])]
            m = offs.match(line)
            if m:
                offset = tuple(float(x) for x in m.groups())
            if flip.match(line):
                flipy = True
    if X0 is None:
        raise ValueError(f"{path}: no grid line")
    X0 = [X0[0] - offset[0], X0[1] - offset[1], X0[2] - offset[2]]
    return X0, dim, dX, flipy


def load_field(maps_dir, scale_factor=1.0):
    """The bfgeom_no_tsu_ps_v01 field: per map (inner maps in order, then the outer map) its grid and B [nx, ny, nz, 3]
    (float64, device arrays) and static box constants."""
    maps = []
    for name in INNER_MAPS + OUTER_MAPS:
        hdr = os.path.join(maps_dir, name + ".header")
        X0, dim, dX, flipy = _parse_header(hdr)
        nx, ny, nz = dim
        binf = hdr[: -len(".header")] + ".bin"
        npts = nx * ny * nz
        size = os.path.getsize(binf)
        raw = np.fromfile(binf, dtype=np.uint8)
        if np.frombuffer(raw[:4].tobytes(), "<u4")[0] != 0xDEADBEEF:
            raise ValueError(f"{binf}: endian marker")
        off = 4 if size == 4 + 24 * npts else (4 + 24 * npts if size == 4 + 48 * npts else None)
        if off is None:
            raise ValueError(f"{binf}: size {size} for {npts} points")
        B = np.frombuffer(raw[off:off + 24 * npts].tobytes(), "<f8").reshape(nx, ny, nz, 3).copy()
        box = dict(xmin=X0[0], ymin=X0[1], zmin=X0[2], dx=dX[0], dy=dX[1], dz=dX[2], nx=nx, ny=ny, nz=nz,
                   xmax=X0[0] + (nx - 1) * dX[0], ymax=X0[1] + (ny - 1) * dX[1], zmax=X0[2] + (nz - 1) * dX[2],
                   flipy=flipy, scale=float(scale_factor), inner=name in INNER_MAPS)
        maps.append((box, B))
    return maps


def _map_valid(bx, p):
    y = jnp.abs(p[1]) if bx["flipy"] else p[1]
    return ((p[0] >= bx["xmin"]) & (p[0] <= bx["xmax"]) & (y >= bx["ymin"]) & (y <= bx["ymax"]) &
            (p[2] >= bx["zmin"]) & (p[2] <= bx["zmax"]))


def _map_field(bx, B, p):
    """BFGridMap::interpolateTriLinear (then * scale) -> (B, err)."""
    px, py, pz = p[0], (jnp.abs(p[1]) if bx["flipy"] else p[1]), p[2]
    fi = jnp.floor(_dv(_g(px - bx["xmin"]), bx["dx"]))
    fj = jnp.floor(_dv(_g(py - bx["ymin"]), bx["dy"]))
    fk = jnp.floor(_dv(_g(pz - bx["zmin"]), bx["dz"]))
    ok = (fi >= 0) & (fi < bx["nx"]) & (fj >= 0) & (fj < bx["ny"]) & (fk >= 0) & (fk < bx["nz"])
    last = (fi + 1 >= bx["nx"]) | (fj + 1 >= bx["ny"]) | (fk + 1 >= bx["nz"])
    i = jnp.clip(fi, 0, bx["nx"] - 2).astype(I32)
    j = jnp.clip(fj, 0, bx["ny"] - 2).astype(I32)
    k = jnp.clip(fk, 0, bx["nz"] - 2).astype(I32)
    fx = _g(1.0 - _dv(_g(px - bx["xmin"]) - _g(i.astype(F64) * bx["dx"]), bx["dx"]))
    fy = _g(1.0 - _dv(_g(py - bx["ymin"]) - _g(j.astype(F64) * bx["dy"]), bx["dy"]))
    fz = _g(1.0 - _dv(_g(pz - bx["zmin"]) - _g(k.astype(F64) * bx["dz"]), bx["dz"]))
    c = [B[i, j, k], B[i + 1, j, k], B[i, j + 1, k], B[i + 1, j + 1, k],
         B[i, j, k + 1], B[i + 1, j, k + 1], B[i, j + 1, k + 1], B[i + 1, j + 1, k + 1]]
    gx, gy, gz = _g(1.0 - fx), _g(1.0 - fy), _g(1.0 - fz)
    w = [(fx, fy, fz), (gx, fy, fz), (fx, gy, fz), (gx, gy, fz), (fx, fy, gz), (gx, fy, gz), (fx, gy, gz), (gx, gy, gz)]
    out = _m(c[0], *w[0])
    for n in range(1, 8):
        out = out + _m(c[n], *w[n])
    if bx["flipy"]:
        out = out.at[1].set(jnp.where(p[1] < 0, -out[1], out[1]))
    out = _g(out * bx["scale"])
    return jnp.where(ok, out, 0.0), ok & last


def field_mu2e(maps, p):
    """BFieldManager::getBField at a Mu2e point -> (B, err): the first inner map that holds it, else the outer map."""
    res = jnp.zeros(3, F64)
    err = jnp.zeros((), bool)
    found = jnp.zeros((), bool)
    for bx, B in maps:
        v = _map_valid(bx, p) & ~found
        b, e = _map_field(bx, B, p)
        res = jnp.where(v, b, res)
        err = err | (v & e)
        found = found | v
    return res, err


def field_vect(maps, p):
    q = _g(jnp.stack([p[0] + DETECTOR_ORIGIN[0], p[1] + DETECTOR_ORIGIN[1], p[2] + DETECTOR_ORIGIN[2]]))
    return field_mu2e(maps, q)


def in_range(maps, p):
    q = _g(jnp.stack([p[0] + DETECTOR_ORIGIN[0], p[1] + DETECTOR_ORIGIN[1], p[2] + DETECTOR_ORIGIN[2]]))
    r = jnp.zeros((), bool)
    for bx, _ in maps:
        if bx["inner"]:
            r = r | ((q[0] > bx["xmin"]) & (q[0] < bx["xmax"]) & (q[1] > bx["ymin"]) & (q[1] < bx["ymax"]) &
                     (q[2] > bx["zmin"]) & (q[2] < bx["zmax"]))
    return r


def field_deriv(maps, p, v):
    """KKBField::fieldDeriv (dt = 0.1); the caller checks inRange."""
    s, e1 = field_vect(maps, p)
    e, e2 = field_vect(maps, p + scale(v, 0.1))
    return divide(e - s, 0.1), e1 | e2


# --------------------------------------------------------------------------------------------- 3. LoopHelix
# A piece: dict(pars [6], cov [6, 6], bnom [3], g2l [9], l2g [9], tr [2]); the lane constants K: mass, charge (float)
def transforms(bnom):
    ph = jnp.arctan2(bnom[1], bnom[0])
    th = jnp.arctan2(rho(bnom), bnom[2])
    g2l = rotation_axis_angle(jnp.stack([jnp.sin(ph), -jnp.cos(ph), jnp.zeros((), F64)]), th)
    return g2l, inverse_rot(g2l)


def piece(pars, cov, bnom, tr):
    g2l, l2g = transforms(bnom)
    return {"pars": pars, "cov": cov, "bnom": bnom, "g2l": g2l, "l2g": l2g, "tr": tr}


def reset_bnom(P, bnom):
    g2l, l2g = transforms(bnom)
    return {**P, "bnom": bnom, "g2l": g2l, "l2g": l2g}


def lh_Q(P, K):
    return _m(-CBAR, K["charge"], mag(P["bnom"]))


def lh_pbar2(P):
    r, l = P["pars"][RAD], P["pars"][LAM]
    return _g(r * r) + _g(l * l)


def lh_mbar(P, K):
    return jnp.abs(_dv(K["mass"], lh_Q(P, K)))


def lh_ebar2(P, K):
    mb = lh_mbar(P, K)
    return lh_pbar2(P) + _g(mb * mb)


def lh_ebar(P, K):
    return _sqrt(lh_ebar2(P, K))


def lh_sign(K):
    return jnp.copysign(1.0, K["charge"])


def lh_omega(P, K):
    return _dv(_g(-C_LIGHT * lh_sign(K)), lh_ebar(P, K))


def lh_momentum(P, K):
    return _g(K["mass"] * _dv(_sqrt(lh_pbar2(P)), lh_mbar(P, K)))


def lh_energy(P, K):
    return jnp.abs(_g(lh_ebar(P, K) * lh_Q(P, K)))


def lh_speed(P, K):
    return _g(C_LIGHT * _dv(_sqrt(lh_pbar2(P)), lh_ebar(P, K)))


def lh_dphi(P, K, t):
    return _g(lh_omega(P, K) * (t - P["pars"][T0]))


def lh_local_position(P, K, t):
    """LoopHelix::localPosition; the local z is df * lam, plus zref under the release rule "zref" (KinKal v3.10.0),
    zref 0 for every piece of the fit: an opaque zero, so that a -0.0 product becomes +0.0 as in stock (XLA folds
    x + 0.0 to x). KinKal v3.9.0 has no zref: the product as it is."""
    df = lh_dphi(P, K, t)
    pv = df + P["pars"][PHI0]
    r = P["pars"][RAD]
    z = _g(df * P["pars"][LAM])
    if _rule("zref"):
        z = z + _opaque(0.0, z)
    return jnp.stack([P["pars"][CX] + _g(r * jnp.sin(pv)), P["pars"][CY] - _g(r * jnp.cos(pv)), z])


def lh_reference_time(P, K):
    """LoopHelix::referenceTime (KinKal v3.10.0): t0 - zref / (lam * omega), zref 0."""
    return P["pars"][T0] - _dv(_opaque(0.0, P["pars"][T0]), _g(P["pars"][LAM] * lh_omega(P, K)))


def lh_local_direction(P, K, t, mdir="mom"):
    pv = lh_dphi(P, K, t) + P["pars"][PHI0]
    invpb = _dv(-lh_sign(K), _sqrt(lh_pbar2(P)))
    r, l = P["pars"][RAD], P["pars"][LAM]
    c, s = jnp.cos(pv), jnp.sin(pv)
    if mdir == "perp":
        return jnp.stack([_m(l, c, invpb), _m(l, s, invpb), _g(-r * invpb)])
    if mdir == "phi":
        return jnp.stack([-s, c, jnp.zeros((), F64)])
    return jnp.stack([_m(r, c, invpb), _m(r, s, invpb), _g(l * invpb)])


def lh_position3(P, K, t):
    return rotate(P["l2g"], lh_local_position(P, K, t))


def lh_direction(P, K, t, mdir="mom"):
    return rotate(P["l2g"], lh_local_direction(P, K, t, mdir))


def lh_momentum3(P, K, t):
    return scale(lh_direction(P, K, t), lh_momentum(P, K))


def lh_velocity(P, K, t):
    return scale(lh_direction(P, K, t), lh_speed(P, K))


def lh_local_momentum(P, K, t):
    return scale(lh_local_direction(P, K, t), lh_momentum(P, K))


def _trig(P, K, t):
    om = lh_omega(P, K)
    dt = t - P["pars"][T0]
    dphi_ = _g(om * dt)
    pv = dphi_ + P["pars"][PHI0]
    return om, dt, dphi_, jnp.sin(pv), jnp.cos(pv), _dv(1.0, lh_ebar2(P, K))


def lh_dXdPar(P, K, t):
    om, dt, dphi_, sphi, cphi, inve2 = _trig(P, K, t)
    rad, lam = P["pars"][RAD], P["pars"][LAM]
    T2 = jnp.stack([-sphi, cphi, jnp.zeros((), F64)])
    T3 = jnp.stack([cphi, sphi, jnp.zeros((), F64)])
    zd = jnp.array([0.0, 0.0, 1.0])
    mdir = _g(rad * T3) + _g(lam * zd)
    s_r = _m(rad, dphi_, inve2)
    s_l = _m(lam, dphi_, inve2)
    dX_dR = -T2 - _g(s_r * mdir)
    dX_dL = _g(dphi_ * zd) - _g(s_l * mdir)
    dX_dphi0 = _g(rad * T3)
    dX_dt0 = _g(-om * mdir)
    cols = jnp.stack([dX_dR, dX_dL, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0]), dX_dphi0, dX_dt0], axis=1)
    return matmat(P["l2g"].reshape(3, 3), cols)


def lh_dMdPar(P, K, t):
    om, dt, dphi_, sphi, cphi, inve2 = _trig(P, K, t)
    rad, lam = P["pars"][RAD], P["pars"][LAM]
    T2 = jnp.stack([-sphi, cphi, jnp.zeros((), F64)])
    T3 = jnp.stack([cphi, sphi, jnp.zeros((), F64)])
    zd = jnp.array([0.0, 0.0, 1.0])
    dM_dphi0 = _g(rad * T2)
    s_r = _m(rad, dphi_, inve2)
    s_l = _m(lam, dphi_, inve2)
    dM_dR = T3 - _g(s_r * dM_dphi0)
    dM_dL = zd - _g(s_l * dM_dphi0)
    dM_dt0 = _g(-om * dM_dphi0)
    z3 = jnp.zeros(3, F64)
    cols = jnp.stack([dM_dR, dM_dL, z3, z3, dM_dphi0, dM_dt0], axis=1)
    return matmat(P["l2g"].reshape(3, 3), _g(cols * lh_Q(P, K)))


def lh_dPardXLoc(P, K):
    om = lh_omega(P, K)
    lam = P["pars"][LAM]
    z = jnp.array([0.0, 0.0, 1.0])
    dphi0 = _dv(-z, lam)
    dt0 = _dv(-z, _g(om * lam))
    zr = jnp.zeros(3, F64)
    return jnp.stack([zr, zr, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0]), dphi0, dt0])


def lh_dPardMLoc(P, K, t):
    om, dt, dphi_, sphi, cphi, inve2 = _trig(P, K, t)
    rad, lam = P["pars"][RAD], P["pars"][LAM]
    T2 = jnp.stack([-sphi, cphi, jnp.zeros((), F64)])
    dR = jnp.stack([cphi, sphi, jnp.zeros((), F64)])
    dL = jnp.array([0.0, 0.0, 1.0])
    mdir = _g(rad * dR) + _g(lam * dL)
    dphi0 = _dv(T2, rad) + _g(_dv(dphi_, lam) * dL)
    dt0 = _g(-dt * (_g(inve2 * mdir) - _dv(dL, lam)))
    rows = jnp.stack([dR, dL, jnp.array([0.0, -1.0, 0.0]), jnp.array([1.0, 0.0, 0.0]), dphi0, dt0])
    q = _dv(1.0, lh_Q(P, K))
    return _g(rows * q)


def lh_dPardM(P, K, t):
    return matmat(lh_dPardMLoc(P, K, t), P["g2l"].reshape(3, 3))


def lh_dPardB(P, K, t, db):
    xvec = lh_local_position(P, K, t)
    mvec = lh_local_momentum(P, K, t)
    dbloc = rotate(P["g2l"], db)
    br = mag(P["bnom"])
    zhat = jnp.array([0.0, 0.0, 1.0])
    bloc = _g(zhat * br)
    nbr = mag(dbloc + bloc)
    dbf = _dv(br - nbr, nbr)
    rr = _g(P["pars"][RAD] * dbf)
    rl = _g(P["pars"][LAM] * dbf)
    rp = _dv(_dv(_g(xvec[2] * (br - nbr)), br), P["pars"][LAM])
    mphi = jnp.arctan2(mvec[1], mvec[0])
    rcx = _g(-jnp.sin(mphi) * rr)
    rcy = _g(jnp.cos(mphi) * rr)
    ret = jnp.stack([rr, rl, rcx, rcy, rp, jnp.zeros((), F64)])
    BxdB = divide(cross3(zhat, dbloc), br)
    dx = cross3(xvec, BxdB)
    dm = cross3(mvec, BxdB)
    dps = jnp.concatenate([lh_dPardXLoc(P, K), lh_dPardMLoc(P, K, t)], axis=1)
    return ret + matvec(dps, jnp.concatenate([dx, dm]))


def lh_set_bnom(P, K, t, newb):
    d = lh_dPardB(P, K, t, newb - P["bnom"])
    return reset_bnom({**P, "pars": P["pars"] + d}, newb)


def lh_from_state(pos4, mom3, K, bnom):
    """LoopHelix(VEC4 pos, MOM4 mom, charge, bnom): the helix through a particle state."""
    twopi = 2 * math.pi
    g2l, l2g = transforms(bnom)
    P = {"pars": jnp.zeros(6, F64), "cov": jnp.zeros((6, 6), F64), "bnom": bnom, "g2l": g2l, "l2g": l2g,
         "tr": jnp.zeros(2, F64)}
    lpos = rotate(g2l, pos4[:3])
    lmom = rotate(g2l, mom3)
    pt = _sqrt(_g(lmom[0] * lmom[0]) + _g(lmom[1] * lmom[1]))
    lmomphi = jnp.where((lmom[0] == 0.0) & (lmom[1] == 0.0), 0.0, jnp.arctan2(lmom[1], lmom[0]))
    invq = _dv(1.0, lh_Q(P, K))
    rad = _g(pt * invq)
    lam = _g(lmom[2] * invq)
    P = {**P, "pars": jnp.stack([rad, lam, 0.0 * rad, 0.0 * rad, 0.0 * rad, 0.0 * rad])}
    zbar = _dv(lpos[2], lam)
    t0 = pos4[3] - _dv(zbar, lh_omega(P, K))
    nwind = _cround(_dv(zbar - lmomphi, twopi))
    phi0 = lmomphi - zbar + _g(twopi * nwind)
    cx = lpos[0] - _g(lmom[1] * invq)
    cy = lpos[1] + _g(lmom[0] * invq)
    return {**P, "pars": jnp.stack([rad, lam, cx, cy, phi0, t0])}


def lh_state_estimate(P, K, t):
    dsdp = jnp.concatenate([lh_dXdPar(P, K, t), lh_dMdPar(P, K, t)], axis=0)
    st = jnp.concatenate([lh_position3(P, K, t), lh_momentum3(P, K, t)])
    return st, sim_mat(dsdp, P["cov"])


# -------------------------------------------------------------------------- 5. closest approach (SensorLine)
# A line: dict(start [3], end [3], dir [3], length, mtime, speed)
def sensor_line(mpos, endpos, mtime, speed):
    d = mpos - endpos
    return {"start": endpos, "end": mpos, "length": mag(d), "dir": unit(d), "mtime": jnp.asarray(mtime, F64),
            "speed": jnp.asarray(speed, F64)}


def line_position3(L, t):
    return L["end"] - scale(L["dir"], _g((L["mtime"] - t) * L["speed"]))


def line_time_of(L, dist):
    inv = jnp.where(jnp.abs(L["speed"]) < 1 / 299792458.0, 299792458.0, _dv(1.0, L["speed"]))
    return _g(dist * inv)


def line_mid_time(L):
    return L["mtime"] - line_time_of(L, _g(0.5 * L["length"]))


CA_FIELDS = ("status", "doca", "docavar", "tocavar", "lsign", "pdir", "sdir", "partCA", "sensCA", "dDdP", "dTdP")


def ca_init():
    """ClosestApproachData defaults (status 6: invalid)."""
    z3 = jnp.zeros(3, F64)
    return {"status": jnp.asarray(6, I32), "doca": jnp.asarray(-1.0, F64), "docavar": jnp.asarray(-1.0, F64),
            "tocavar": jnp.asarray(-1.0, F64), "lsign": jnp.asarray(0.0, F64), "pdir": z3, "sdir": z3,
            "partCA": jnp.zeros(4, F64), "sensCA": jnp.zeros(4, F64), "dDdP": jnp.zeros(6, F64),
            "dTdP": jnp.zeros(6, F64)}


def ca_usable(d):
    return d["status"] < 3


def find_tca(d, P, K, L, hint, prec):
    """ClosestApproach::findTCA (100 iterations at most) on the piece P and the line L -> the updated CA data."""
    def setp(d, t):
        return {**d, "partCA": jnp.concatenate([lh_position3(P, K, t), t[None]]), "pdir": lh_direction(P, K, t)}

    def sets(d, t):
        return {**d, "sensCA": jnp.concatenate([line_position3(L, t), t[None]]), "sdir": L["dir"]}

    d = sets(setp({**d, "status": jnp.asarray(1, I32)}, hint[0]), hint[1])
    pspeed = lh_speed(P, K)
    sspeed = L["speed"]

    def cond(c):
        d, dp, ds, n = c
        return ca_usable(d) & ((jnp.abs(dp) > prec) | (jnp.abs(ds) > prec)) & (n < 100)

    def body(c):
        d, dp, ds, n = c
        n = n + 1
        delta = d["sensCA"][:3] - d["partCA"][:3]
        ddot = dot3(d["sdir"], d["pdir"])
        denom = 1.0 - _g(ddot * ddot)
        par = denom < 1.0e-5
        nan = jnp.isnan(denom)
        pdd = dot3(delta, d["pdir"])
        sdd = dot3(delta, d["sdir"])
        dp2 = _dv(pdd - _g(sdd * ddot), _g(denom * pspeed))
        ds2 = _dv(_g(pdd * ddot) - sdd, _g(denom * sspeed))
        d2 = sets(setp(d, d["partCA"][3] + dp2), d["sensCA"][3] + ds2)
        stop = par | nan
        d2 = _w(stop, {**d, "status": jnp.where(par, 4, 5).astype(I32)}, d2)
        return d2, jnp.where(stop, dp, dp2), jnp.where(stop, ds, ds2), n

    big = jnp.asarray(DBL_MAX, F64)
    d, dp, ds, _ = jax.lax.while_loop(cond, body, (d, big, big, jnp.asarray(0, I32)))
    use = ca_usable(d)
    d = {**d, "status": jnp.where(use & (jnp.abs(dp) < prec) & (jnp.abs(ds) < prec), 0, d["status"]).astype(I32)}
    dvec = d["sensCA"][:3] - d["partCA"][:3]
    lsign = jnp.copysign(1.0, dot3(cross3(d["sdir"], d["pdir"]), dvec))
    doca = _g(mag(dvec) * lsign)
    dxdp = lh_dXdPar(P, K, d["partCA"][3])
    dvh = unit(dvec)
    dDdP = vecmat(_g(lsign * dvh), dxdp)
    dd = dot3(d["sdir"], d["pdir"])
    den = 1.0 - _g(dd * dd)
    pf = _dv(1.0, _g(pspeed * den))
    beta = scale(_g(d["sdir"] * dd) - d["pdir"], pf)
    sf = _dv(1.0, _g(sspeed * den))
    gam = scale(d["sdir"] - _g(d["pdir"] * dd), sf)
    dTdP = vecmat(beta - gam, dxdp)
    new = {**d, "lsign": lsign, "doca": doca, "dDdP": dDdP, "dTdP": dTdP, "docavar": sim_vec(dDdP, P["cov"]),
           "tocavar": sim_vec(dTdP, P["cov"])}
    return _w(use, new, d)


# piecewise trajectory: dict(pars [NP, 6], cov [NP, 6, 6], bnom [NP, 3], g2l, l2g [NP, 9], tr [NP, 2]), n
def pt_range(T):
    return jnp.stack([T["tr"][0, 0], T["tr"][T["n"] - 1, 1]])


def lower_bound(ends, n, t):
    """std::lower_bound over ends[:n] with the comparison end < t, step for step as libstdc++ performs it (halve the
    length, move past the middle where end < t): the first index with !(end < t) on ordered ends, the very index
    stock takes on any sequence. ceil(log2(capacity + 1)) steps cover n up to the capacity."""
    first = jnp.zeros((), I32)
    ln = jnp.asarray(n, I32)
    cap = ends.shape[0]
    for _ in range(int(cap).bit_length()):
        half = ln >> 1
        mid = first + half
        lt = (ln > 0) & (ends[jnp.minimum(mid, cap - 1)] < t)
        first = jnp.where(lt, mid + 1, first)
        ln = jnp.where(ln > 0, jnp.where(lt, ln - half - 1, half), 0)
    return first


def pt_nearest(T, t):
    """PiecewiseTrajectory::nearestIndex: 0 at or before the range, the last piece at or after it, else the binary
    search for the first piece ending at or after t (KinKal #227)."""
    r = pt_range(T)
    first = lower_bound(T["tr"][:, 1], T["n"], t)
    return jnp.where(t <= r[0], 0, jnp.where(t >= r[1], T["n"] - 1, first)).astype(I32)


def pt_piece(T, i):
    return {k: T[k][i] for k in ("pars", "cov", "bnom", "g2l", "l2g", "tr")}


def pt_position3(T, K, t):
    return lh_position3(pt_piece(T, pt_nearest(T, t)), K, t)


def pt_velocity(T, K, t):
    return lh_velocity(pt_piece(T, pt_nearest(T, t)), K, t)


def piecewise_ca(T, K, L, hint, prec, maxiter=10):
    """PiecewiseClosestApproach -> (CA data, its piece: the trajectory's piece at the last particle TOCA)."""
    pi = pt_nearest(T, hint[0])
    d = find_tca(ca_init(), pt_piece(T, pi), K, L, hint, prec)

    def cond(c):
        return c[3]

    def body(c):
        d, pi, n, _ = c
        old = pi
        pi = pt_nearest(T, d["partCA"][3])
        stop = (pi == old) | ~ca_usable(d)
        cap = ~stop & (n >= maxiter)
        dcap = {**d, "status": jnp.where(d["status"] == 0, 1, d["status"]).astype(I32)}
        dn = find_tca(d, pt_piece(T, pi), K, L, (d["partCA"][3], d["sensCA"][3]), prec)
        d2 = _w(stop, d, _w(cap, dcap, dn))
        return d2, pi, n + 1, ~(stop | cap)

    d, pi, _, _ = jax.lax.while_loop(cond, body, (d, pi, jnp.asarray(0, I32), jnp.asarray(True)))
    return d, pt_piece(T, pi)


# ------------------------------------------------------------------ 6. straw response and drift (host tables)
def _sq(x):
    return x * x


def build_drift(cfg, wireradius, strawradius, bz_origin):
    """StrawDriftMaker::fromFcl's tables (host, double arithmetic as stock)."""
    wirevoltage = float(cfg["wireVoltage"])
    dataEField = [float(x) * 100.0 for x in cfg["kVcm"]]
    dataVInst = [float(x) * 0.01 for x in cfg["cmus"]]
    logRadius = math.log(strawradius / wireradius)
    dataDistances = [wirevoltage / (e * logRadius) for e in dataEField]
    phiBins = int(cfg["phiBins"])
    Bz = np.float32(bz_origin)
    CC = np.float32(float(Bz) * logRadius / wirevoltage)
    deltaD = float(cfg["deltaDistance"])
    dist_d, speed_d, times_d = [], [], []
    deltaPhi = 3.14159265358979323846 / 2.0 / float(phiBins - 1)
    index = len(dataDistances) - 2
    tempD = tempT = max_time = 0.0
    times_d.extend([tempT] * phiBins)
    dist_d.append(tempD)
    speed_d.append(0.0)
    tempD += deltaD
    while tempD < strawradius:
        while dataDistances[index] < tempD:
            if index == 0:
                break
            index -= 1
        dist0, dist1 = dataDistances[index + 1], dataDistances[index]
        speed0, speed1 = dataVInst[index + 1], dataVInst[index]
        speed = speed0 + (speed1 - speed0) * (tempD - dist0) / (dist1 - dist0)
        dist_d.append(tempD)
        speed_d.append(speed)
        tempT += deltaD / speed
        vavg = tempD / tempT
        C = float(CC) * vavg * 1000000.0
        for p in range(phiBins):
            tempPhi = deltaPhi * p
            zetta = C * tempD * 0.001
            tempGamma = (1 + _sq(zetta) / 3.) / (1 + _sq(zetta * math.cos(tempPhi)) / 3.)
            times_d.append(tempT * tempGamma)
            if tempT * tempGamma > max_time:
                max_time = tempT * tempGamma
        tempD += deltaD
    speed_d[0] = speed_d[1]
    deltaT = float(cfg["deltaTime"])
    timeBins = int(math.ceil(max_time / deltaT))
    times_t = [deltaT * t for t in range(timeBins)]
    dist_t = [0.0] * (timeBins * phiBins)
    for pbin in range(phiBins):
        index = 0
        for tbin in range(1, timeBins):
            tempT = times_t[tbin]
            while index < len(dist_d) - 2:
                if tempT < times_d[index * phiBins + pbin]:
                    break
                index += 1
            dist_t[tbin * phiBins + pbin] = dist_d[index] + (tempT - times_d[index * phiBins + pbin]) / (
                times_d[(index + 1) * phiBins + pbin] - times_d[index * phiBins + pbin]) * deltaD
    return {"phiBins": phiBins, "deltaD": deltaD, "deltaT": deltaT, "deltaPhi": M_PI_2 / float(phiBins - 1),
            "dist_d": np.array(dist_d), "speed_d": np.array(speed_d), "times_d": np.array(times_d),
            "dist_t": np.array(dist_t), "times_t": np.array(times_t)}


NSTRAWS, NUSTRAWS = 96, 36 * 6 * 96          # StrawId::_nstraws, _nustraws


def straw_halfvp(cfg):
    """StrawResponseMaker's per-unique-straw mean half propagation velocity: None when strawHalfPropVelocity is empty
    (defaultHalfPropVelocity for every straw), else [NUSTRAWS] from a list of a multiple of 96 values (straw u takes
    value u % size, as Offline v13_52_00's 96 per-straw-number values) or of one value per unique straw."""
    v = [float(x) for x in (cfg.get("strawHalfPropVelocity") or [])]
    if not v:
        return None
    if len(v) % NSTRAWS == 0:
        return np.array([v[i % len(v)] for i in range(NUSTRAWS)], np.float64)
    if len(v) == NUSTRAWS:
        return np.array(v, np.float64)
    raise ValueError("StrawResponse calibration vector lengths incorrect (strawHalfPropVelocity)")


def unique_straw(sid):
    """StrawId::uniqueStraw: (plane * 6 + panel) * 96 + straw of the StrawId bits."""
    return ((sid >> 10) * 6 + ((sid >> 7) & 7)) * NSTRAWS + (sid & 0x7F)


def check_response_config(cfg):
    """StrawResponseMaker's configuration checks (Offline v13_52_00, as v13_41_01): the drift resolution vectors, then
    the per-energy-bin and TOT calibration vectors (eBins entries; totTBins x totEBins), raising as it throws."""
    n = {k: len(cfg[k]) for k in ("unsignedDriftRMS", "signedDriftRMS", "driftOffBins", "driftRMSBins",
                                  "llDriftTimeOffBins", "llDriftTimeRMSBins", "llDriftTimeOffset", "llDriftTimeRMS")}
    if (n["unsignedDriftRMS"] != n["signedDriftRMS"] or n["driftOffBins"] != 2 or n["driftRMSBins"] != 2
            or n["llDriftTimeOffBins"] != 2 or n["llDriftTimeRMSBins"] != 2 or n["llDriftTimeOffset"] < 2
            or n["llDriftTimeRMS"] < 2):
        raise ValueError("StrawResponse drift res vector lengths incorrect")
    ebins = float(cfg["eBins"])                         # fhicl::Atom<double>, compared with (int) size()
    bad = [k for k in ("eHalfPVScale", "tdCentralRes", "tdResSlope") if len(cfg[k]) != ebins]
    if len(cfg["totDriftTime"]) != int(cfg["totTBins"]) * int(cfg["totEBins"]):
        bad.append("totDriftTime")
    if bad:
        raise ValueError(f"StrawResponse calibration vector lengths incorrect ({', '.join(bad)})")


def build_response(cfg):
    if not cfg["useNonLinearDrift"]:
        raise ValueError("strawResponse outside the transcribed configuration")
    check_response_config(cfg)
    return {"edep": [float(cfg["eBinWidth"]) * i for i in range(int(cfg["eBins"]))],
            "halfvpscale": [float(x) for x in cfg["eHalfPVScale"]], "halfvp": float(cfg["defaultHalfPropVelocity"]),
            "halfvp_u": straw_halfvp(cfg),
            "driftOffBins": [float(x) for x in cfg["driftOffBins"]], "driftOffset": [float(x) for x in cfg["driftOffset"]],
            "driftRMSBins": [float(x) for x in cfg["driftRMSBins"]],
            "signedDriftRMS": [float(x) for x in cfg["signedDriftRMS"]],
            "unsignedDriftRMS": [float(x) for x in cfg["unsignedDriftRMS"]], "dRdTScale": float(cfg["dRdTScale"]),
            "ignorePhi": bool(cfg["driftIgnorePhi"])}


def _floor_i(x, lo, hi):
    """min(hi, max(lo, int(floor(x)))) for a finite floor."""
    return jnp.clip(jnp.floor(x), lo, hi).astype(I32)


def piece_line(xv, yv, x):
    imax = len(xv) - 2
    xbin = (xv[-1] - xv[0]) / (len(xv) - 1)
    ib = _floor_i(_dv(x - xv[0], xbin), 0, imax)
    X, Y = jnp.asarray(xv), jnp.asarray(yv)
    slope = _dv(Y[ib + 1] - Y[ib], xbin)
    return Y[ib] + _g((x - X[ib]) * slope)


def interpolate_calib(bins, yv, x, half=2):
    """StrawResponse::interpolateCalib -> (value, slope): gsl_fit_linear on the 2 * half + 1 bins around x."""
    maxi = len(yv) - 1
    xbin = (bins[1] - bins[0]) / len(yv)
    ib = _floor_i(_dv(x - bins[0], xbin), 0, maxi)
    imin = jnp.maximum(0, ib - half)
    imax = jnp.minimum(maxi, ib + half)
    Y = jnp.asarray(yv)
    xs, ys, on = [], [], []
    for j in range(2 * half + 1):
        jj = imin + j
        xs.append(bins[0] + _g(xbin * (jj.astype(F64) + 0.5)))
        ys.append(Y[jnp.minimum(jj, maxi)])
        on.append(jj <= imax)
    mx = my = jnp.zeros((), F64)
    for i in range(len(xs)):
        mx = jnp.where(on[i], mx + _dv(xs[i] - mx, i + 1.0), mx)
        my = jnp.where(on[i], my + _dv(ys[i] - my, i + 1.0), my)
    mdx2 = mdxdy = jnp.zeros((), F64)
    for i in range(len(xs)):
        dx, dy = xs[i] - mx, ys[i] - my
        mdx2 = jnp.where(on[i], mdx2 + _dv(_g(dx * dx) - mdx2, i + 1.0), mdx2)
        mdxdy = jnp.where(on[i], mdxdy + _dv(_g(dx * dy) - mdxdy, i + 1.0), mdxdy)
    b = _dv(mdxdy, mdx2)
    a = my - _g(mx * b)
    return a + _g(b * x), b


def fold_phi(phi):
    p = jnp.abs(jnp.fmod(phi, math.pi))
    return jnp.where(p > M_PI_2, math.pi - p, p)


def drift_t2d(D, time, phi):
    fphi = fold_phi(phi)
    P = D["phiBins"]
    q = _dv(fphi, D["deltaPhi"])
    pr0 = jnp.maximum(0, jnp.floor(q)).astype(I32)
    pr1 = jnp.minimum(P - 1, jnp.ceil(q)).astype(I32)
    ti = _floor_i(_dv(time, D["deltaT"]), 0, D["times_t"].shape[0] - 2)
    dt_, tt = D["dist_t"], D["times_t"]
    fr = _dv(time - tt[ti], D["deltaT"])
    lo0, lo1 = ti * P + pr0, (ti + 1) * P + pr0
    lower = dt_[lo0] + _g(fr * (dt_[lo1] - dt_[lo0]))
    up0, up1 = ti * P + pr1, (ti + 1) * P + pr1
    upper = dt_[up0] + _g(fr * (dt_[up1] - dt_[up0]))
    lowerPhi = _g(pr0.astype(F64) * D["deltaPhi"])
    return jnp.where(fphi == 0, lower, lower + _g(_dv(fphi - lowerPhi, D["deltaPhi"]) * (upper - lower)))


def drift_speed(D, dist):
    i = _floor_i(_dv(dist, D["deltaD"]), 0, D["dist_d"].shape[0] - 2)
    s = D["speed_d"]
    return s[i] + _g(_dv(dist - D["dist_d"][i], D["deltaD"]) * (s[i + 1] - s[i]))


def drift_info(R, D, dtime, phi):
    """StrawResponse::driftInfo -> (LorentzAngle, cDrift, rDrift, driftVelocity, signedDriftError,
    unsignedDriftError)."""
    if R["ignorePhi"]:
        phi = jnp.zeros_like(phi)
    c = drift_t2d(D, dtime, phi)
    dcorr, dslope = interpolate_calib(R["driftOffBins"], R["driftOffset"], c)
    r = c - dcorr
    v = _m(drift_speed(D, c), 1.0 - dslope, R["dRdTScale"])
    se, _ = interpolate_calib(R["driftRMSBins"], R["signedDriftRMS"], r)
    ue, _ = interpolate_calib(R["driftRMSBins"], R["unsignedDriftRMS"], r)
    return {"lang": phi, "cdrift": c, "rdrift": r, "dvel": v, "sderr": se, "uderr": ue}


def drift_info_null():
    z = jnp.zeros((), F64)
    return {"lang": z, "cdrift": z, "rdrift": z, "dvel": z, "sderr": z, "uderr": z}


def half_prop_v(R, kedep, sid):
    """StrawResponse::halfPropV(strawId, kedep): PieceLine(edep, eHalfPVScale) x the straw's mean half propagation
    velocity (per unique straw since Offline #2112's strawHalfPropVelocity, else the default)."""
    mean = R["halfvp"] if R["halfvp_u"] is None else jnp.asarray(R["halfvp_u"])[unique_straw(sid)]
    return _g(piece_line(R["edep"], R["halfvpscale"], kedep) * mean)


def lorentz_angle(d, bdir):
    tperp = d["partCA"][:3] - d["sensCA"][:3]
    raddir = cross3(d["sdir"], bdir)
    raddir = jnp.where(dot3(raddir, tperp) < 0.0, scale(raddir, -1.0), raddir)
    lang = jnp.arctan2(dot3(tperp, raddir), dot3(tperp, bdir))
    return jnp.where(lang > math.pi / 2.0, math.pi - lang, lang)


# ----------------------------------------------------------------------------------------- 7. straw material
def path_lengths(SM, doca, docavar, dirdot, nsig):
    """KKStrawMaterial::pathLengths -> (pcalc, wallpath, gaspath, wirepath, range-path flag)."""
    irad, orad = SM["irad"], SM["orad"]
    docarange = _g(nsig * _sqrt(jnp.maximum(0.0, docavar)))
    adoca = jnp.abs(doca)
    mindoca = jnp.maximum(0.0, jnp.minimum(adoca, irad) - docarange)
    imaxdoca = jnp.minimum(irad, adoca + docarange)
    omaxdoca = jnp.minimum(orad, adoca + docarange)
    avg = _g(2 * docarange) > irad

    def area(dc, r):
        th = _g(2 * jnp.arccos(_dv(dc, r)))
        return jnp.where(dc < r, _m(0.5, r, r, th - jnp.sin(th)), 0.0)

    agas = area(mindoca, irad) - area(imaxdoca, irad)
    gas = jnp.where(agas > 0.0, _dv(agas, imaxdoca - mindoca), 0.0)
    awall = area(mindoca, orad) - area(omaxdoca, orad) - agas
    wall = jnp.where(awall > 0.0, _dv(awall, omaxdoca - mindoca), 0.0)
    gas = jnp.where(avg, SM["avggas"], gas)
    wall = jnp.where(avg, SM["avgwall"], wall)
    afac = angle_factor(dirdot)
    return jnp.where(avg, 1, 0).astype(I32), _g(wall * afac), _g(gas * afac), jnp.zeros((), F64), ~avg


def angle_factor(dirdot):
    sin2 = jnp.maximum(1.0 - _g(dirdot * dirdot), 1.0 / 100.0)
    return _dv(1.0, _sqrt(sin2))


def transit_length(SM, doca, dirdot):
    d = jnp.minimum(jnp.abs(doca), SM["irad"])
    return _g(_g(2.0 * _sqrt(SM["orad"] * SM["orad"] - _g(d * d))) * angle_factor(dirdot))


# ------------------------------------------------------------------ 12. MatEnv / DetMaterial (hep-simkernels)
# The material database and DetMaterial's loss and scattering are hepsimkernels.fitmaterial(_jax); the fit runs them
# with the stock-exact arithmetic of this module through their `ops` hook. Mu2e keeps the list files (data/) and the
# KinKalMaterial FHiCL values (settings()).
_FM_OPS = _fmj.Ops(g=_g, m=_m, dv=_dv, pow=_pow, sqrt=_sqrt, log=jnp.log)
# The electron radiative loss is a pair: KinKal's DetMaterial form (hepsimkernels.fitmaterial ERAD_MODELS) and the
# bremsstrahlung fraction cut Offline configures for it (KinKalGeom prolog, KinKalMaterial.ElectronBrehmsFraction).
# KinKal v3.10.0 (#236) divides the mean loss by 3 and Offline v13_52_00 (#2168) raises the cut from 0.03 to
# 0.09277414 with it: Offline v13_52_00 runs (v3.10.0, 0.09277414), the v13_41_01 replays ran (v3.9.0, 0.03).
# settings() takes the release (KINKAL_RELEASES: erad, ebrehms) and raises on a menu with another fraction.


def erad_model(release, ebrehms):
    """The DetMaterial radiative-loss form of a KinKal release, after checking the configured fraction is its pair."""
    row = release_table(release)
    model, frac = row["erad"], row["ebrehms"]
    if ebrehms != frac:
        raise ValueError(f"KinKalMaterial.ElectronBrehmsFraction {ebrehms!r} with the radiative loss of KinKal "
                         f"{release} (which the reference runs with {frac!r}): not a reference pair")
    return model


def det_material(mp, cfg, release=KINKAL_RELEASE):
    """DetMaterial's constants (host) for the device energy loss and scattering; cfg: the KinKalMaterial values."""
    return _fm.det_material(mp, elossmode=cfg["elossmode"], solid=cfg["solid"], gas=cfg["gas"], ebrems=cfg["ebrehms"],
                            erad_model=erad_model(release, cfg["ebrehms"]))


def energy_loss(M, mom, pathlen, mass):
    """DetMaterial::energyLoss (ionization: Moyal mean or MPV, plus the electron's radiative loss)."""
    return _fmj.energy_loss(M, mom, pathlen, mass, _FM_OPS)


def energy_loss_var(M, mom, pathlen, mass):
    return _fmj.energy_loss_var(M, mom, pathlen, mass, _FM_OPS)


def scatter_angle_var(M, mom, pathlen, mass):
    return _fmj.scatter_angle_var(M, mom, pathlen, mass, _FM_OPS)


def radiation_fraction(M, pathlen):
    return _fmj.radiation_fraction(M, pathlen, _FM_OPS)


# ------------------------------------------------------------------- 9. inversions (Cholesky, Bunch-Kaufman)
def _chol_decompose6(m):
    """ROOT CholeskyDecomp<double, 6> -> (packed fL[21], ok)."""
    M = lambda i, j: m[i, j]
    d = [None] * 21
    ok = M(0, 0) > 0.0
    safe = lambda x: jnp.where(x > 0.0, x, 1.0)
    d[0] = _sqrt(_dv(1.0, safe(M(0, 0))))
    d[1] = _g(M(1, 0) * d[0])
    t = M(1, 1) - _g(d[1] * d[1])
    ok = ok & (t > 0.0)
    d[2] = _sqrt(_dv(1.0, safe(t)))
    d[3] = _g(M(2, 0) * d[0])
    d[4] = _g((M(2, 1) - _g(d[1] * d[3])) * d[2])
    t = M(2, 2) - (_g(d[3] * d[3]) + _g(d[4] * d[4]))
    ok = ok & (t > 0.0)
    d[5] = _sqrt(_dv(1.0, safe(t)))
    d[6] = _g(M(3, 0) * d[0])
    d[7] = _g((M(3, 1) - _g(d[1] * d[6])) * d[2])
    d[8] = _g((M(3, 2) - _g(d[3] * d[6]) - _g(d[4] * d[7])) * d[5])
    t = M(3, 3) - (_g(d[6] * d[6]) + _g(d[7] * d[7]) + _g(d[8] * d[8]))
    ok = ok & (t > 0.0)
    d[9] = _sqrt(_dv(1.0, safe(t)))
    d[10] = _g(M(4, 0) * d[0])
    d[11] = _g((M(4, 1) - _g(d[1] * d[10])) * d[2])
    d[12] = _g((M(4, 2) - _g(d[3] * d[10]) - _g(d[4] * d[11])) * d[5])
    d[13] = _g((M(4, 3) - _g(d[6] * d[10]) - _g(d[7] * d[11]) - _g(d[8] * d[12])) * d[9])
    t = M(4, 4) - (_g(d[10] * d[10]) + _g(d[11] * d[11]) + _g(d[12] * d[12]) + _g(d[13] * d[13]))
    ok = ok & (t > 0.0)
    d[14] = _sqrt(_dv(1.0, safe(t)))
    d[15] = _g(M(5, 0) * d[0])
    d[16] = _g((M(5, 1) - _g(d[1] * d[15])) * d[2])
    d[17] = _g((M(5, 2) - _g(d[3] * d[15]) - _g(d[4] * d[16])) * d[5])
    d[18] = _g((M(5, 3) - _g(d[6] * d[15]) - _g(d[7] * d[16]) - _g(d[8] * d[17])) * d[9])
    d[19] = _g((M(5, 4) - _g(d[10] * d[15]) - _g(d[11] * d[16]) - _g(d[12] * d[17]) - _g(d[13] * d[18])) * d[14])
    t = M(5, 5) - (_g(d[15] * d[15]) + _g(d[16] * d[16]) + _g(d[17] * d[17]) + _g(d[18] * d[18]) +
                   _g(d[19] * d[19]))
    ok = ok & (t > 0.0)
    d[20] = _sqrt(_dv(1.0, safe(t)))
    return d, ok


def _chol_invert6(s):
    m = _m
    li21 = m(-s[1], s[0], s[2])
    li32 = m(-s[4], s[2], s[5])
    li31 = m(m(s[1], s[4], s[2]) - s[3], s[0], s[5])
    li43 = m(-s[8], s[9], s[5])
    li42 = m(m(s[4], s[8], s[5]) - s[7], s[2], s[9])
    li41 = m(-m(s[1], s[4], s[8], s[2], s[5]) + m(s[1], s[7], s[2]) + m(s[3], s[8], s[5]) - s[6], s[0], s[9])
    li54 = m(-s[13], s[14], s[9])
    li53 = m(m(s[13], s[8], s[9]) - s[12], s[5], s[14])
    li52 = m(-m(s[4], s[8], s[13], s[5], s[9]) + m(s[4], s[12], s[5]) + m(s[7], s[13], s[9]) - s[11], s[2], s[14])
    li51 = m(m(s[1], s[4], s[8], s[13], s[2], s[5], s[9]) - m(s[13], s[8], s[3], s[9], s[5]) -
             m(s[12], s[4], s[1], s[2], s[5]) - m(s[13], s[7], s[1], s[9], s[2]) + m(s[11], s[1], s[2]) +
             m(s[12], s[3], s[5]) + m(s[13], s[6], s[9]) - s[10], s[0], s[14])
    li65 = m(-s[19], s[20], s[14])
    li64 = m(m(s[19], s[13], s[14]) - s[18], s[9], s[20])
    li63 = m(-m(s[8], s[13], s[19], s[9], s[14]) + m(s[8], s[18], s[9]) + m(s[12], s[19], s[14]) - s[17], s[5], s[20])
    li62 = m(m(s[4], s[8], s[13], s[19], s[5], s[9], s[14]) - m(s[18], s[8], s[4], s[9], s[5]) -
             m(s[19], s[12], s[4], s[14], s[5]) - m(s[19], s[13], s[7], s[14], s[9]) + m(s[17], s[4], s[5]) +
             m(s[18], s[7], s[9]) + m(s[19], s[11], s[14]) - s[16], s[2], s[20])
    li61 = m(-m(s[19], s[13], s[8], s[4], s[1], s[2], s[5], s[9], s[14]) + m(s[18], s[8], s[4], s[1], s[2], s[5], s[9]) +
             m(s[19], s[12], s[4], s[1], s[2], s[5], s[14]) + m(s[19], s[13], s[7], s[1], s[2], s[9], s[14]) +
             m(s[19], s[13], s[8], s[3], s[5], s[9], s[14]) - m(s[17], s[4], s[1], s[2], s[5]) -
             m(s[18], s[7], s[1], s[2], s[9]) - m(s[19], s[11], s[1], s[2], s[14]) - m(s[18], s[8], s[3], s[5], s[9]) -
             m(s[19], s[12], s[3], s[5], s[14]) - m(s[19], s[13], s[6], s[9], s[14]) + m(s[16], s[1], s[2]) +
             m(s[17], s[3], s[5]) + m(s[18], s[6], s[9]) + m(s[19], s[10], s[14]) - s[15], s[0], s[20])
    sq = lambda *xs: sum_fwd([m(x, x) if not isinstance(x, tuple) else m(*x) for x in xs])
    e = {}
    e[0, 0] = sq(li61, li51, li41, li31, li21, s[0])
    e[1, 0] = sq((li61, li62), (li51, li52), (li41, li42), (li31, li32), (li21, s[2]))
    e[1, 1] = sq(li62, li52, li42, li32, s[2])
    e[2, 0] = sq((li61, li63), (li51, li53), (li41, li43), (li31, s[5]))
    e[2, 1] = sq((li62, li63), (li52, li53), (li42, li43), (li32, s[5]))
    e[2, 2] = sq(li63, li53, li43, s[5])
    e[3, 0] = sq((li61, li64), (li51, li54), (li41, s[9]))
    e[3, 1] = sq((li62, li64), (li52, li54), (li42, s[9]))
    e[3, 2] = sq((li63, li64), (li53, li54), (li43, s[9]))
    e[3, 3] = sq(li64, li54, s[9])
    e[4, 0] = sq((li61, li65), (li51, s[14]))
    e[4, 1] = sq((li62, li65), (li52, s[14]))
    e[4, 2] = sq((li63, li65), (li53, s[14]))
    e[4, 3] = sq((li64, li65), (li54, s[14]))
    e[4, 4] = sq(li65, s[14])
    e[5, 0] = m(li61, s[20])
    e[5, 1] = m(li62, s[20])
    e[5, 2] = m(li63, s[20])
    e[5, 3] = m(li64, s[20])
    e[5, 4] = m(li65, s[20])
    e[5, 5] = m(s[20], s[20])
    rows = [[e[max(i, j), min(i, j)] for j in range(6)] for i in range(6)]
    return jnp.stack([jnp.stack(r) for r in rows])


def sum_fwd(xs):
    s = xs[0]
    for x in xs[1:]:
        s = s + x
    return s


def _bk_invert6(mat):
    """ROOT Inverter<6>::InvertBunchKaufman on the packed lower triangle -> (6x6 inverse, ok). The data-dependent
    pivoting runs on the packed array with dynamic indices; every loop has its static bound and a mask."""
    n = 6
    A = lambda i, j: (i * (i - 1)) // 2 + j - 1
    il = [(i, j) for i in range(n) for j in range(i + 1)]
    a = jnp.stack([mat[i, j] for i, j in il])
    piv = jnp.arange(1, n + 1, dtype=I32)
    ok = jnp.asarray(True)
    alpha = .6404

    def rd(a, k):
        return a[jnp.clip(k, 0, 20)]

    def wr(a, k, v, on):
        k = jnp.clip(k, 0, 20)
        return a.at[k].set(jnp.where(on, v, a[k]))

    def swap(a, k1, k2, on):
        v1, v2 = rd(a, k1), rd(a, k2)
        a = wr(a, k1, v2, on)
        return wr(a, k2, v1, on)

    j = jnp.asarray(1, I32)
    for _ in range(n):                                      # j advances by 1 or 2 per step while j < n
        live = j < n
        mjj = A(j, j)
        lam = jnp.zeros((), F64)
        pivrow = j + 1
        for i in range(2, n + 1):                           # i = j + 1 .. n
            on = live & (i >= j + 1)
            v = jnp.abs(rd(a, A(i, j)))
            better = on & (v > lam)
            lam = jnp.where(better, v, lam)
            pivrow = jnp.where(better, i, pivrow)
        zero = lam == 0
        ok = ok & ~(live & zero & (rd(a, mjj) == 0))
        # pivot choice
        amjj = jnp.abs(rd(a, mjj))
        c1 = amjj >= _g(lam * alpha)
        sigma = jnp.zeros((), F64)
        for k in range(1, n + 1):                           # k = j .. pivrow - 1, along row pivrow
            on = (k >= j) & (k < pivrow)
            v = jnp.abs(rd(a, A(pivrow, j) + (k - j)))
            sigma = jnp.where(on & (v > sigma), v, sigma)
        c2 = amjj >= _g(_g(alpha * lam) * _dv(lam, jnp.where(sigma == 0, 1.0, sigma)))
        c3 = jnp.abs(rd(a, A(pivrow, pivrow))) >= _g(alpha * sigma)
        s = jnp.where(zero | c1 | c2 | c3, 1, 2).astype(I32)
        pivrow = jnp.where(~zero & (c1 | c2), j, pivrow)
        one = live & (zero | (pivrow == j) | (s == 1))
        two = live & ~one
        # --- 1x1 pivot
        o1 = one & ~zero
        piv = piv.at[j - 1].set(jnp.where(o1, pivrow, piv[j - 1]))
        sw = o1 & (pivrow != j)
        for i in range(2, n + 1):                           # i = j + 1 .. pivrow - 1
            on = sw & (i >= j + 1) & (i < pivrow)
            a = swap(a, A(i, j), A(pivrow, j) + 1 + (i - j - 1), on)
        a = swap(a, mjj, A(pivrow, pivrow), sw)
        for i in range(2, n + 1):                           # i = pivrow + 1 .. n
            on = sw & (i >= pivrow + 1)
            ip = A(i, j)
            iq = ip + pivrow - j
            a = swap(a, iq, ip, on)
        ok = ok & ~(one & (rd(a, mjj) == 0))
        a = wr(a, mjj, _dv(1.0, jnp.where(rd(a, mjj) == 0, 1.0, rd(a, mjj))), one)
        t2 = rd(a, mjj)
        for i in range(2, n + 1):                           # i = j + 1 .. n
            oni = o1 & (i >= j + 1)
            t1 = _g(rd(a, A(i, j)) * t2)
            for k in range(2, n + 1):                       # k = j + 1 .. i
                onk = oni & (k >= j + 1) & (k <= i)
                ip = A(i, j) + 1 + (k - j - 1)
                a = wr(a, ip, rd(a, ip) - _g(t1 * rd(a, A(k, j))), onk)
        for i in range(2, n + 1):
            oni = o1 & (i >= j + 1)
            a = wr(a, A(i, j), _g(rd(a, A(i, j)) * t2), oni)
        # --- 2x2 pivot
        piv = piv.at[j - 1].set(jnp.where(two, -pivrow, piv[j - 1]))
        piv = piv.at[jnp.clip(j, 0, n - 1)].set(jnp.where(two, 0, piv[jnp.clip(j, 0, n - 1)]))
        sw2 = two & (j + 1 != pivrow)
        for i in range(2, n + 1):                           # i = j + 2 .. pivrow - 1
            on = sw2 & (i >= j + 2) & (i < pivrow)
            a = swap(a, A(i, j + 1), A(pivrow, j + 1) + 1 + (i - j - 2), on)
        a = swap(a, mjj + j + 1, A(pivrow, pivrow), sw2)
        a = swap(a, mjj + j, A(pivrow, j), sw2)
        for i in range(2, n + 1):                           # i = pivrow + 1 .. n
            on = sw2 & (i >= pivrow + 1)
            ip = A(i, j + 1)
            iq = ip + pivrow - (j + 1)
            a = swap(a, iq, ip, on)
        t2 = _g(rd(a, mjj) * rd(a, mjj + j + 1)) - _g(rd(a, mjj + j) * rd(a, mjj + j))
        t2 = _dv(1., jnp.where(two, t2, 1.0))
        t1 = rd(a, mjj)
        a = wr(a, mjj, _g(rd(a, mjj + j + 1) * t2), two)
        a = wr(a, mjj + j + 1, _g(t1 * t2), two)
        a = wr(a, mjj + j, _g(-rd(a, mjj + j) * t2), two)
        tw = two & (j < n - 1)
        for i in range(3, n + 1):                           # i = j + 2 .. n
            oni = tw & (i >= j + 2)
            ip = A(i, j)
            t1 = _g(rd(a, ip) * rd(a, mjj)) + _g(rd(a, ip + 1) * rd(a, mjj + j))
            t2b = _g(rd(a, ip) * rd(a, mjj + j)) + _g(rd(a, ip + 1) * rd(a, mjj + j + 1))
            for k in range(3, n + 1):                       # k = j + 2 .. i
                onk = oni & (k >= j + 2) & (k <= i)
                ipk = A(i, k)
                iq = A(k, j)
                a = wr(a, ipk, rd(a, ipk) - (_g(t1 * rd(a, iq)) + _g(t2b * rd(a, iq + 1))), onk)
        for i in range(3, n + 1):
            oni = tw & (i >= j + 2)
            ip = A(i, j)
            t1 = _g(rd(a, ip) * rd(a, mjj)) + _g(rd(a, ip + 1) * rd(a, mjj + j))
            a = wr(a, ip + 1, _g(rd(a, ip) * rd(a, mjj + j)) + _g(rd(a, ip + 1) * rd(a, mjj + j + 1)), oni)
            a = wr(a, ip, t1, oni)
        j = jnp.where(live, j + s, j)
    last = j == n
    mjj = A(n, n)
    ok = ok & ~(last & (a[mjj] == 0))
    a = a.at[mjj].set(jnp.where(last, _dv(1.0, jnp.where(a[mjj] == 0, 1.0, a[mjj])), a[mjj]))

    def column(a, jj, off, on):
        """x <- column jj - off below the diagonal; A(i, jj - off) = -sum; the dot for the diagonal update."""
        x = [None] * n
        for i in range(n):                                  # i < n - jj
            # ip runs A(jj + 1, jj) - off, then += 1 + jj + i
            ip = A(jj + 1, jj) - off + sum_index(jj, i)
            x[i] = jnp.where(i < n - jj, rd(a, ip), 0.0)
        for i in range(2, n + 1):                           # i = jj + 1 .. n
            oni = on & (i >= jj + 1)
            t2 = jnp.zeros((), F64)
            ip0 = A(i, jj) + 1
            for k in range(n):
                part1 = k <= i - jj - 1
                part2 = (k > i - jj - 1) & (k < n - jj)
                # first loop: ip = ip0 + k; second: ip continues from ip0 + (i - jj) + (i - 1), then += 1 + jj + k
                ipa = ip0 + k
                k1 = i - jj                                 # count of the first loop
                ipb = ip0 + k1 + (i - 1) + sum_from(jj, k1, k)
                t2 = jnp.where(part1, t2 + _g(rd(a, ipa) * x[k]), jnp.where(part2, t2 + _g(rd(a, ipb) * x[k]), t2))
            a = wr(a, A(i, jj) - off, -t2, oni)
        t2 = jnp.zeros((), F64)
        for k in range(n):
            ip = A(jj + 1, jj) - off + sum_index(jj, k)
            t2 = jnp.where(k < n - jj, t2 + _g(x[k] * rd(a, ip)), t2)
        return a, t2

    j = jnp.asarray(n, I32)
    for _ in range(n):
        live = j >= 1
        mjj = A(j, j)
        p1 = piv[jnp.clip(j - 1, 0, n - 1)] > 0
        inner = live & (j < n)
        a2, t2 = column(a, j, 0, inner)
        a = _w(inner, a2, a)
        a = wr(a, mjj, rd(a, mjj) - t2, inner)
        two = live & ~p1 & (j < n)
        t3 = jnp.zeros((), F64)
        for i in range(2, n + 1):                           # i = j + 1 .. n: ip = A(j + 1, j) - 1, += i
            on = i >= j + 1
            ip = A(j + 1, j) - 1 + sum_steps(j, i)
            t3 = jnp.where(on, t3 + _g(rd(a, ip) * rd(a, ip + 1)), t3)
        a = wr(a, mjj - 1, rd(a, mjj - 1) - t3, two)
        a3, t4 = column(a, j, 1, two)
        a = _w(two, a3, a)
        a = wr(a, mjj - j, rd(a, mjj - j) - t4, two)
        s = jnp.where(p1, 1, 2).astype(I32)
        pv = piv[jnp.clip(j - 1, 0, n - 1)]
        pivrow = jnp.where(pv == 0, -piv[jnp.clip(j - 2, 0, n - 1)], pv)
        for i in range(2, n + 1):                           # i = j + 1 .. pivrow - 1
            on = live & (i >= j + 1) & (i < pivrow)
            a = swap(a, A(i, j), A(pivrow, j) + 1 + (i - j - 1), on)
        a = swap(a, mjj, A(pivrow, pivrow), live)
        a = swap(a, mjj - 1, A(pivrow, j - 1), live & (s == 2))
        for i in range(2, n + 1):                           # i = pivrow + 1 .. n
            on = live & (i >= pivrow + 1)
            ip = A(i, j)
            iq = ip + pivrow - j
            a = swap(a, iq, ip, on)
        j = jnp.where(live, j - s, j)
    out = jnp.stack([jnp.stack([a[A(max(i, jj) + 1, min(i, jj) + 1)] for jj in range(n)]) for i in range(n)])
    return out, ok


def _bk_rolled(mat):
    """InvertBunchKaufman as _bk_invert6, on the lower triangle of a full 6x6 array with rolled loops: a row/column
    interchange of the packed storage is the symmetric swap on the trailing block, every update loop of the packed
    code touches each element once (elementwise), and the back substitution's dot products run in index order."""
    n = 6
    r = jnp.arange(n)[:, None]
    cc = jnp.arange(n)[None, :]
    lower = r >= cc
    alpha = .6404

    def sym(L):
        return jnp.where(lower, L, L.T)

    def bswap(L, a, b, lo):
        """symmetric swap of indices a, b on the block [lo, n) x [lo, n) (0-based)."""
        S = sym(L)
        pm = jnp.arange(n)
        pm = pm.at[a].set(b).at[b].set(a)
        Sp = S[pm][:, pm]
        return jnp.where((r >= lo) & (cc >= lo) & lower, Sp, L)

    def fwd_cond(c):
        return c[1] < n - 1

    def fwd(c):
        L, j, piv, ok = c                                    # j: 0-based column
        col = jnp.abs(L[:, j])
        below = jnp.arange(n) > j
        colm = jnp.where(below, col, -1.0)
        lam = jnp.maximum(jnp.max(colm), 0.0)
        # first strictly greater element from 0: argmax of the masked values (ties: the first)
        first = jnp.min(jnp.where(colm == jnp.max(colm), jnp.arange(n), n))          # argmax: the first maximum
        p = jnp.where(lam > 0, first, j + 1).astype(I32)
        zero = lam == 0
        ajj = L[j, j]
        c1 = jnp.abs(ajj) >= _g(lam * alpha)
        rowp = jnp.abs(L[p, :])
        sigma = jnp.max(jnp.where((jnp.arange(n) >= j) & (jnp.arange(n) < p), rowp, 0.0))
        c2 = jnp.abs(ajj) >= _g(_g(alpha * lam) * _dv(lam, jnp.where(sigma == 0, 1.0, sigma)))
        c3 = jnp.abs(L[p, p]) >= _g(alpha * sigma)
        s = jnp.where(zero | c1 | c2 | c3, 1, 2).astype(I32)
        p = jnp.where(~zero & (c1 | c2), j, p)
        one = zero | (p == j) | (s == 1)

        def piv1(L):
            Ls = jax.lax.cond(~zero & (p != j), lambda L: bswap(L, j, p, j), lambda L: L, L)
            d = Ls[j, j]
            okd = d != 0
            t2 = _dv(1.0, jnp.where(okd, d, 1.0))
            Ls = Ls.at[j, j].set(t2)
            colj = Ls[:, j]
            t1 = _g(colj * t2)
            upd = (r > j) & (cc > j) & lower & ~zero
            Ls = jnp.where(upd, Ls - _g(t1[:, None] * colj[None, :]), Ls)
            Ls = Ls.at[:, j].set(jnp.where(below & ~zero, _g(Ls[:, j] * t2), Ls[:, j]))
            pv = piv.at[j].set(jnp.where(zero, piv[j], p + 1))
            return Ls, pv, okd

        def piv2(L):
            Ls = jax.lax.cond(j + 1 != p, lambda L: bswap(L, j + 1, p, j), lambda L: L, L)
            pv = piv.at[j].set(-(p + 1)).at[j + 1].set(0)
            a0, a1, a2 = Ls[j, j], Ls[j + 1, j], Ls[j + 1, j + 1]
            t2 = _dv(1., _g(a0 * a2) - _g(a1 * a1))
            m0, m1, m2 = _g(a2 * t2), _g(-a1 * t2), _g(a0 * t2)
            Ls = Ls.at[j, j].set(m0).at[j + 1, j].set(m1).at[j + 1, j + 1].set(m2)
            cj, cj1 = Ls[:, j], Ls[:, j + 1]
            t1 = _g(cj * m0) + _g(cj1 * m1)
            t2v = _g(cj * m1) + _g(cj1 * m2)
            upd = (r >= j + 2) & (cc >= j + 2) & lower
            Ls = jnp.where(upd, Ls - (_g(t1[:, None] * cj[None, :]) + _g(t2v[:, None] * cj1[None, :])), Ls)
            rows = jnp.arange(n) >= j + 2
            Ls = Ls.at[:, j + 1].set(jnp.where(rows, t2v, Ls[:, j + 1])).at[:, j].set(jnp.where(rows, t1, Ls[:, j]))
            return Ls, pv, jnp.asarray(True)

        L2, pv, okp = jax.lax.cond(one, piv1, piv2, L)
        return L2, j + s, pv, ok & okp

    L0 = jnp.where(lower, mat, 0.0)
    L, j, piv, ok = jax.lax.while_loop(fwd_cond, fwd, (L0, jnp.asarray(0, I32), jnp.arange(1, n + 1, dtype=I32),
                                                       jnp.asarray(True)))
    last = j == n - 1
    d = L[n - 1, n - 1]
    ok = ok & ~(last & (d == 0))
    L = L.at[n - 1, n - 1].set(jnp.where(last, _dv(1.0, jnp.where(d == 0, 1.0, d)), d))

    def column(L, jj, c):
        """x = column c below row jj; L[i, c] = -sum_m sym[i, m] x_m (m > jj, in order) for i > jj; the dot."""
        x = jnp.where(jnp.arange(n) > jj, L[:, c], 0.0)
        S = sym(L)
        t = jnp.zeros(n, F64)
        for m in range(n):
            t = jnp.where(m > jj, t + _g(S[:, m] * x[m]), t)
        rows = jnp.arange(n) > jj
        L = L.at[:, c].set(jnp.where(rows, -t, L[:, c]))
        dt = jnp.zeros((), F64)
        for m in range(n):
            dt = jnp.where(m > jj, dt + _g(x[m] * L[m, c]), dt)
        return L, dt

    def bwd_cond(c):
        return c[1] >= 0

    def bwd(c):
        L, j = c
        p1 = piv[j] > 0
        inner = j < n - 1
        L2, dt = column(L, j, j)
        L = jnp.where(inner, L2.at[j, j].set(L2[j, j] - dt), L)

        def two(L):
            t3 = jnp.zeros((), F64)
            for i in range(n):
                t3 = jnp.where(i > j, t3 + _g(L[i, j - 1] * L[i, j]), t3)
            L = L.at[j, j - 1].set(L[j, j - 1] - t3)
            L3, dt2 = column(L, j, j - 1)
            return L3.at[j - 1, j - 1].set(L3[j - 1, j - 1] - dt2)

        L = jax.lax.cond(~p1 & inner, two, lambda L: L, L)
        s = jnp.where(p1, 1, 2).astype(I32)
        pv = piv[j]
        pr = jnp.where(pv == 0, -piv[jnp.maximum(j - 1, 0)], pv) - 1
        L = bswap(L, j, pr, jnp.where(s == 2, j - 1, j))
        return L, j - s

    L, _ = jax.lax.while_loop(bwd_cond, bwd, (L, jnp.asarray(n - 1, I32)))
    return sym(L), ok


def sum_index(jj, i):
    """sum over q < i of (1 + jj + q): the strides of `ip += 1 + jj + i`."""
    return i * (1 + jj) + (i * (i - 1)) // 2


def sum_from(jj, k1, k):
    """strides 1 + jj + q for q = k1 .. k - 1."""
    return sum_index(jj, k) - sum_index(jj, k1)


def sum_steps(j, i):
    """sum of q for q = j + 1 .. i - 1 (strides `ip += i` before reaching i)."""
    return (i * (i - 1)) // 2 - (j * (j + 1)) // 2


def invert(vec, mat):
    """KinKal FitData::invert: Cholesky, Bunch-Kaufman when that fails; vec = inv * vec -> (vec, inv, ok)."""
    d, cok = _chol_decompose6(mat)
    ic = _chol_invert6(d)
    ib, bok = _bk_invert6(mat)
    inv = jnp.where(cok, ic, ib)
    ok = cok | bok
    v = matvec(inv, vec)
    ok = ok & jnp.isfinite(inv[0, 0]) & jnp.isfinite(sdot(v, jnp.ones(6, F64)))
    return v, inv, ok


# ------------------------------------------------------------------- 11. TMath::Prob (Cephes igamc)
_kMACHEP = 1.11022302462515654042363166809e-16
_kMAXLOG = 709.782712893383973096206318587
_kBig = 4.503599627370496e15
_kBiginv = 2.22044604925031308085e-16
_LS2PI = 0.91893853320467274178
_A = [8.11614167470508450300E-4, -5.95061904284301438324E-4, 7.93650340457716943945E-4,
      -2.77777777730099687205E-3, 8.33333333333331927722E-2]
_B = [-1.37825152569120859100E3, -3.88016315134637840924E4, -3.31612992738871184744E5,
      -1.16237097492762307383E6, -1.72173700820839662146E6, -8.53555664245765465627E5]
_C = [-3.51815701436523470549E2, -1.70642106651881159223E4, -2.20528590553854454839E5,
      -1.13933444367982507207E6, -2.53252307177582951285E6, -2.01889141433532773231E6]


def _polevl(x, a, n):
    p = jnp.asarray(a[0], F64)
    for i in range(1, n + 1):
        p = _g(p * x) + a[i]
    return p


def _p1evl(x, a, n):
    p = x + a[0]
    for i in range(1, n):
        p = _g(p * x) + a[i]
    return p


def _lgam(x):
    """Cephes lgam for the half-integer arguments 0.5 * ndof (x > 0)."""
    def c1(c):
        z, p, u = c
        return u >= 3.0

    def b1(c):
        z, p, u = c
        p = p - 1.0
        u = x + p
        return _g(z * u), p, u

    def c2(c):
        z, p, u = c
        return (u < 2.0) & (u != 0)

    def b2(c):
        z, p, u = c
        z = _dv(z, u)
        p = p + 1.0
        return z, p, x + p

    one = jnp.ones_like(x)
    z, p, u = jax.lax.while_loop(c1, b1, (one, 0.0 * x, x))
    z, p, u = jax.lax.while_loop(c2, b2, (z, p, u))
    z = jnp.abs(z)
    p2 = p - 2.0
    xx = x + p2
    small = jnp.where(u == 2.0, jnp.log(z), jnp.log(z) + _dv(_g(xx * _polevl(xx, _B, 5)), _p1evl(xx, _C, 6)))
    q = _g((x - 0.5) * jnp.log(x)) - x + _LS2PI
    pp = _dv(1.0, _g(x * x))
    big = jnp.where(x > 1.0e8, q, jnp.where(x >= 1000.0, q + _dv(
        _g((_g(7.9365079365079365079365e-4 * pp) - 2.7777777777777777777778e-3) * pp) + 0.0833333333333333333333, x),
        q + _dv(_polevl(pp, _A, 4), x)))
    return jnp.where(x < 13.0, small, big)


def _igam_series(a, x):
    ax = _g(a * jnp.log(x)) - x - _lgam(a)
    axe = jnp.exp(ax)

    def cond(c):
        r, cc, ans, go = c
        return go

    def body(c):
        r, cc, ans, go = c
        r = r + 1.0
        cc = _g(cc * _dv(x, r))
        ans = ans + cc
        return r, cc, ans, _dv(cc, ans) > _kMACHEP

    _, _, ans, _ = jax.lax.while_loop(cond, body, (a, jnp.ones_like(a), jnp.ones_like(a), jnp.asarray(True)))
    return jnp.where(ax < -_kMAXLOG, 0.0, _dv(_g(ans * axe), a))


def _igamc_cf(a, x):
    ax = _g(a * jnp.log(x)) - x - _lgam(a)
    axe = jnp.exp(ax)
    y = 1.0 - a
    z = x + y + 1.0
    pkm2, qkm2 = jnp.ones_like(x), x
    pkm1, qkm1 = x + 1.0, _g(z * x)
    ans = _dv(pkm1, qkm1)

    def cond(c):
        return c[-1]

    def body(c):
        cc, y, z, pkm2, pkm1, qkm2, qkm1, ans, _ = c
        cc = cc + 1.0
        y = y + 1.0
        z = z + 2.0
        yc = _g(y * cc)
        pk = _g(pkm1 * z) - _g(pkm2 * yc)
        qk = _g(qkm1 * z) - _g(qkm2 * yc)
        nz = qk != 0
        r = _dv(pk, jnp.where(nz, qk, 1.0))
        t = jnp.where(nz, jnp.abs(_dv(ans - r, r)), 1.0)
        ans = jnp.where(nz, r, ans)
        pkm2, pkm1, qkm2, qkm1 = pkm1, pk, qkm1, qk
        bg = jnp.abs(pk) > _kBig
        pkm2 = jnp.where(bg, _g(pkm2 * _kBiginv), pkm2)
        pkm1 = jnp.where(bg, _g(pkm1 * _kBiginv), pkm1)
        qkm2 = jnp.where(bg, _g(qkm2 * _kBiginv), qkm2)
        qkm1 = jnp.where(bg, _g(qkm1 * _kBiginv), qkm1)
        return cc, y, z, pkm2, pkm1, qkm2, qkm1, ans, t > _kMACHEP

    out = jax.lax.while_loop(cond, body, (0.0 * x, y, z, pkm2, pkm1, qkm2, qkm1, ans, jnp.asarray(True)))
    return jnp.where(ax < -_kMAXLOG, 0.0, _g(out[7] * axe))


def tmath_prob(chi2, ndf):
    """TMath::Prob(chi2, ndf) = igamc(ndf / 2, chi2 / 2) for chi2 > 0 and ndf > 0 (the caller's case)."""
    a = _g(0.5 * ndf.astype(F64))
    x = _g(0.5 * (chi2 - 0.0))
    xs = jnp.where(x > 0, x, 1.0)
    as_ = jnp.where(a > 0, a, 1.0)
    use_series = (xs < 1.0) | (xs < as_)
    s = 1.0 - _igam_series(jnp.where(use_series, as_, 1.0), jnp.where(use_series, xs, 0.5))
    c = _igamc_cf(jnp.where(use_series, 1.0, as_), jnp.where(use_series, 2.0, xs))
    return jnp.where(use_series, s, c)


# ------------------------------------------------------------------------------ 14. BkgANN (TMVA SOFIE)
def load_bkg_ann(path):
    toks = open(path).read().split()
    t, i = {}, 0
    while i < len(toks):
        name, n = toks[i], int(toks[i + 1])
        t[name] = np.array([float(x) for x in toks[i + 2:i + 2 + n]], np.float32)
        i += 2 + n
    return [(t["tensor_densekernel0"].reshape(6, 12), t["tensor_densebias0"]),
            (t["tensor_dense1kernel0"].reshape(12, 12), t["tensor_dense1bias0"]),
            (t["tensor_dense2kernel0"].reshape(12, 12), t["tensor_dense2bias0"]),
            (t["tensor_dense3kernel0"].reshape(12, 1), t["tensor_dense3bias0"])]


def _f_in_d(x):
    """float(x) of a double x, held in a double: subnormal floats included (as _f), without a float32 value that the
    CPU's denormals-are-zero mode would read as 0 in the next operation."""
    a = jnp.abs(x)
    sub = (a < 2.0 ** -126) & (a > 0)
    m = jnp.round(jnp.where(sub, a, 0.0) * 2.0 ** 149)                 # ties to even, exact in double
    return jnp.where(sub, jnp.copysign(_g(m * 2.0 ** -149), x), x.astype(F32).astype(F64))


def bkg_ann(layers, x):
    """TrainBkg.hxx inference: x [6] float -> the float output, held in a double; OpenBLAS sgemm's fused
    multiply-adds in k order (exact: a float product fits a double), bias added in float, relu, sigmoid
    1 / (1 + expf(-x)). The float quotient is subnormal for -x in about (87.3, 88.7), and XLA's CPU float division
    flushes it to 0: the quotient is taken in double and rounded to float by hand (the double rounding is innocuous
    for a quotient: 53 >= 2 * 24 + 2 bits)."""
    from .mva import expf
    x = _f(x)
    for li, (w, b) in enumerate(layers):
        W, Bb = jnp.asarray(w), jnp.asarray(b)
        acc = jnp.zeros(W.shape[1], F32)
        for k in range(W.shape[0]):
            acc = _f(_g(_d(x[k]) * _d(W[k])) + _d(acc))
        x = acc + Bb
        if li < 3:
            x = jnp.where(x > 0, x, np.float32(0.0))
    return _f_in_d(_dv(1.0, _d(np.float32(1) + expf(-x[0]))))


# ----------------------------------------------------------------------------- settings (host, per fit label)
KKFIT = dict(tprec=_fl(1e-4), min_nsh=5, calo_dt=_fl(-0.41), calo_posres=_fl(9.0), calo_timeres=_fl(0.5),
             calo_speed=_fl(200.0), max_calo_doca=_fl(150.0), max_calo_dt=_fl(25.0), crystal_z=200.0)
MAXDVAR = 2.4 * 2.4 / 3.0                              # DriftInfo::maxdvar_
SHIFT_DRIFT = False


def _mask(names, table):
    m = 0
    for n in [x for x in names.split(":") if x]:
        m |= table[n]
    return m


def _fit_config(t):
    if bool(t["ProcessEnds"]) or "DomainMargin" in t or not bool(t["BFieldCorrection"]):
        raise ValueError("KinKal settings outside the transcribed trigger configuration")
    c = {"maxniter": int(t["MaxNIter"]), "dwt": _fl(t["Deweight"]), "convdchisq": _fl(t["ConvergenceDeltaChisq"]),
         "divdchisq": _fl(t["DivergenceDeltaChisq"]), "pdchisq": _fl(t["DivergenceDeltaParams"]),
         "divgap": _fl(t["DivergenceGap"]), "tol": _fl(t["BCorrTolerance"]), "mindtstep": float(t["MinDomainTimeStep"]),
         "minndof": int(t["MinNDOF"])}
    cad = list(t.get("CADSHUSettings", []))
    bkg = list(t.get("BkgANNSHUSettings", []))
    sxu = list(t["StrawXingUpdaterSettings"])
    metas = []
    ncad = nbkg = nsxu = 0
    for temp, names in t["MetaIterationSettings"]:
        m = {"temp": _fl(temp), "cad": None, "bkg": None}
        for name in [x for x in names.split(":") if x]:
            if name == "CADSHU":
                q = cad[ncad]
                ncad += 1
                m["cad"] = {"maxdoca": _fl(q[0]), "maxdvar": _fl(q[1]) * _fl(q[1]), "minrdrift": _fl(q[2]),
                            "maxrdrift": _fl(q[3]), "flag": _mask(q[4], KKSH), "allowed": _mask(q[5], WHS_MASK),
                            "freeze": _mask(q[6], WHS_MASK)}
            elif name == "BkgANNSHU":
                q = bkg[nbkg]
                nbkg += 1
                m["bkg"] = {"cut": _fl(q[1]), "freeze": _mask(q[2], WHS_MASK)}
            else:
                raise ValueError(f"updater {name} outside the transcribed trigger configuration")
        q = sxu[nsxu]
        m["sxu"] = (_fl(q[0]), _fl(q[1]), bool(q[2]))
        if m["sxu"][1] < 0:
            raise ValueError("invalid StrawXingUpdater")
        if len(sxu) > nsxu + 1:
            nsxu += 1
        metas.append(m)
    return c, metas


def settings(menu_cfg, fit_label, data_dir, bkg_path=None, kinkal_release=KINKAL_RELEASE):
    """Static settings of one LoopHelixFit instance (menu table `fit_label`); data_dir holds the MatEnv lists and
    TrainBkgTrigger.dat (trigger/device/data); kinkal_release: the reference release whose rules the fit uses
    (KINKAL_RELEASES: radiative loss, zTime, t0, zref, createSeed flags; the menu's ElectronBrehmsFraction must be
    that release's)."""
    release_table(kinkal_release)
    m = menu_cfg["physics"]["producers"][fit_label]
    if m.get("ExtrapolationSettings") is not None or m.get("STTransitSettings") is not None:
        raise ValueError("LoopHelixFit with ExtrapolationSettings / STTransitSettings is not transcribed")
    kf = m["KKFitSettings"]
    for key, name in (("tprec", "TPOCAPrecision"), ("calo_dt", "CaloTrackerTimeOffset"),
                      ("calo_posres", "CaloPositionResolution"), ("calo_timeres", "CaloTimeResolution"),
                      ("calo_speed", "CaloPropagationSpeed"), ("max_calo_doca", "MaxCaloClusterDOCA"),
                      ("max_calo_dt", "MaxCaloClusterDt")):
        if _fl(kf[name]) != KKFIT[key]:
            raise ValueError(f"KKFitSettings.{name} differs from the trigger value")
    if int(kf["MinNStrawHits"]) != KKFIT["min_nsh"] or kf["StrawHitClusterLevel"] != "none" or kf["AddHits"] \
            or kf["AddMaterial"] or not kf["MaterialCorrection"] or not kf["UseCaloCluster"] \
            or kf.get("AddCaloMaterial", False) or kf.get("SampleSurfaces"):
        raise ValueError("KKFitSettings outside the transcribed trigger configuration")
    fc, fm = _fit_config(m["FitSettings"])
    ec, em = _fit_config(m["ExtensionSettings"])
    if ec["tol"] != fc["tol"]:
        raise ValueError("extension with another BCorrTolerance (domain replacement) is not transcribed")
    rows = [(fc, x) for x in fm] + [(ec, x) for x in em]
    meta = {
        "temp": [x["temp"] for _, x in rows],
        "vscale": [(1.0 + x["temp"]) * (1.0 + x["temp"]) for _, x in rows],
        "dwt": [c["dwt"] / ((1.0 + x["temp"]) * (1.0 + x["temp"])) for c, x in rows],
        "cad_on": [x["cad"] is not None for _, x in rows], "bkg_on": [x["bkg"] is not None for _, x in rows],
        "sxu_maxdoca": [x["sxu"][0] for _, x in rows], "sxu_nsig": [x["sxu"][1] for _, x in rows],
        "sxu_scale": [x["sxu"][2] for _, x in rows]}
    for k in ("maxdoca", "maxdvar", "minrdrift", "maxrdrift", "flag", "allowed", "freeze"):
        meta["cad_" + k] = [(x["cad"] or {}).get(k, 0) for _, x in rows]
    meta["bkg_cut"] = [(x["bkg"] or {}).get("cut", 0.0) for _, x in rows]
    meta["bkg_freeze"] = [(x["bkg"] or {}).get("freeze", 0) for _, x in rows]
    for k in ("maxniter", "convdchisq", "divdchisq", "pdchisq", "divgap", "tol", "mindtstep", "minndof"):
        meta[k] = [c[k] for c, _ in rows]
    meta["conv0"] = [c["convdchisq"] + 1e-4 for c, _ in rows]
    dt = {k: (np.asarray(v, np.int32) if isinstance(v[0], (bool, int, np.integer)) and not isinstance(v[0], float)
              else np.asarray(v, np.float64)) for k, v in meta.items()}
    for k in ("cad_on", "bkg_on", "sxu_scale"):
        dt[k] = np.asarray(meta[k], bool)
    pro = menu_cfg["services"]["ProditionsService"]
    km = menu_cfg["services"]["GeometryService"]["KinKalMaterial"]
    cfgm = dict(elossmode=int(km["IonizationEnergyLossMode"]), solid=float(km["SolidScatteringFraction"]),
                gas=float(km["GasScatteringFraction"]), ebrehms=float(km["ElectronBrehmsFraction"]))
    db = _fm.MatEnv.from_dir(data_dir)
    mats = {k: det_material(db.material(km[n]), cfgm, kinkal_release) for k, n in (("wall", "strawWallMaterialName"),
                                                                ("gas", "strawGasMaterialName"),
                                                                ("wire", "strawWireMaterialName"))}
    return {"label": fit_label, "release": kinkal_release, "fdir": m["FitDirection"],
            "minp": float(np.float32(float(m["HelixMask"]["MinHelixMom"]))),
            "seed_err2": [float(np.float32(x) * np.float32(x)) for x in m["ModuleSettings"]["SeedErrors"]],
            "nfit": len(fm), "nmeta": len(rows), "meta": dt, "mats": mats,
            "bkg": load_bkg_ann(bkg_path or os.path.join(data_dir, "TrainBkgTrigger.dat")),
            "response": build_response(pro["strawResponse"]), "drift_cfg": pro["strawDrift"]}


def geometry(straw_props, bz_origin, S):
    """The per-instance tables that need the tracker StrawProperties (kfgeom) and Bz at the detector origin."""
    g = straw_props
    D = build_drift(S["drift_cfg"], g["wireRadius"], g["strawOuterRadius"], bz_origin)
    irad = g["strawInnerRadius"]
    SM = {"irad": irad, "orad": g["strawOuterRadius"], "avggas": 0.5 * math.pi * irad,
          "avgwall": math.pi * g["strawWallThickness"], "wrad": g["wireRadius"]}
    return D, SM


# ------------------------------------------------------------------------- 15. hits, crossings and the calo hit
def _resid0():
    return {"value": jnp.zeros((), F64), "mvar": jnp.asarray(-1.0, F64), "pvar": jnp.asarray(-1.0, F64),
            "dRdP": jnp.zeros(6, F64), "active": jnp.zeros((), bool)}


def resid_weight(r, params, vscale):
    """Residual::weight -> (wvec, wmat) (zeros when inactive)."""
    mvar = _g(r["mvar"] * vscale)
    rinv = _dv(1.0, mvar)
    tmp = _g(r["dRdP"] * rinv)
    i = jnp.arange(6)
    W = _g(tmp[jnp.maximum(i[:, None], i[None, :])] * r["dRdP"][jnp.minimum(i[:, None], i[None, :])])
    wv = matvec(W, params) + _dv(_g(r["dRdP"] * r["value"]), mvar)
    return jnp.where(r["active"], wv, 0.0), jnp.where(r["active"], W, 0.0)


def resid_eval(r, kpars, params_vec, params_mat):
    """ResidualHit::residual(params): (value, mvar = r.variance(), pvar, active) and the chisq contribution."""
    dp = params_vec - kpars
    u = r["value"] - sdot(dp, r["dRdP"])
    pvar = sim_vec(r["dRdP"], params_mat)
    act = r["active"] & ~(pvar < 0.0)
    pvar = jnp.where(pvar < 0.0, 0.0, pvar)
    mv = r["mvar"] + r["pvar"]
    chi = jnp.where(act, _dv(_g(u * u), mv + pvar), 0.0)
    return {"value": u, "mvar": mv, "pvar": pvar, "active": act}, chi


def _inv_or(vec, mat):
    """invert with the Bunch-Kaufman fallback only when Cholesky fails (a cond: one branch per call outside vmap)."""
    d, cok = _chol_decompose6(mat)
    ic = _chol_invert6(d)
    ib, bok = jax.lax.cond(cok, lambda m: (ic, jnp.asarray(True)), lambda m: _bk_rolled(m), mat)
    v = matvec(ib, vec)
    ok = (cok | bok) & jnp.isfinite(ib[0, 0]) & jnp.isfinite(sdot(v, jnp.ones(6, F64)))
    return v, ib, ok


def _inv_batch(vec, mat, on):
    """invert over a leading axis: Cholesky for all, Bunch-Kaufman for all only when one of them needs it."""
    d, cok = jax.vmap(_chol_decompose6)(mat)
    ic = jax.vmap(_chol_invert6)(d)
    need = jnp.any(~cok & on)
    ib, bok = jax.lax.cond(need, lambda m: jax.vmap(_bk_rolled)(m),
                           lambda m: (jnp.zeros_like(m), jnp.zeros(m.shape[0], bool)), mat)
    inv = jnp.where(cok[:, None, None], ic, ib)
    v = jax.vmap(matvec)(inv, vec)
    ok = (cok | bok) & jnp.isfinite(inv[:, 0, 0]) & jnp.isfinite(jax.vmap(lambda x: sdot(x, jnp.ones(6, F64)))(v))
    return v, inv, ok | ~on


def unbiased_params(cak, wvec, wmat, active):
    """KKStrawHit / KKCaloHit::unbiasedParameters over hits: (vec, mat, ok)."""
    v1, m1, ok1 = _inv_batch(cak["pars"], cak["cov"], active)
    v2, m2, ok2 = _inv_batch(v1 - wvec, m1 - wmat, active)
    a = active[:, None]
    return jnp.where(a, v2, cak["pars"]), jnp.where(a[..., None], m2, cak["cov"]), ok1 & ok2


def lh_z_time_single(P, K, zpos, thint):
    """Mu2eKinKal::zTime on one piece (Offline v13_41_01): thint + (zpos - z(thint)) / vz(thint), one step."""
    return thint + _dv(zpos - lh_position3(P, K, thint)[2], lh_velocity(P, K, thint)[2])


def lh_z_time(P, K, zpos, thint):
    """LoopHelix::zTime (KinKal v3.10.0): from the hint, t += dz / vz while |dz| >= 1e-6 mm and vz != 0, 10 steps at
    most."""
    def cond(c):
        return c[2]

    def body(c):
        t, it, _ = c
        dz = zpos - lh_position3(P, K, t)[2]
        vz = lh_velocity(P, K, t)[2]
        stop = (jnp.abs(dz) < 1e-6) | (vz == 0.0)
        t = jnp.where(stop, t, t + _dv(dz, jnp.where(vz == 0.0, 1.0, vz)))
        it = it + 1
        return t, it, ~stop & (it < 10)

    t, _, _ = jax.lax.while_loop(cond, body, (thint, jnp.asarray(0, I32), jnp.asarray(True)))
    return t


def z_time(T, K, zpos, thint):
    """The time the fit trajectory crosses zpos: the piece nearest the time steps it until the nearest piece stays the
    same, 100 tries at most. Release rule "ztime": "iterate", PiecewiseTrajectory::zTime (KinKal v3.10.0, which
    Offline #2204 calls in place of Mu2eKinKal::zTime) with LoopHelix::zTime's iteration; "single", Mu2eKinKal::zTime
    of Offline v13_41_01, one step per piece (lh_z_time_single)."""
    step = lh_z_time if _rule("ztime") == "iterate" else lh_z_time_single

    def zt(i, t):
        return step(pt_piece(T, i), K, zpos, t)

    def cond(c):
        return c[3]

    def body(c):
        t, zi, n, _ = c
        t = zt(zi, t)
        z2 = pt_nearest(T, t)
        n = n + 1
        return t, z2, n, (n < 100) & (z2 != zi)

    t, _, _, _ = jax.lax.while_loop(cond, body, (thint, pt_nearest(T, thint), jnp.asarray(0, I32), jnp.asarray(True)))
    return t


def _hint(d):
    return (d["partCA"][3], d["sensCA"][3])


def hit_update_reference(h, H, T, K):
    """KKStrawHit::updateReference for one hit: h the hit state, H its inputs."""
    L = H["wline"]
    mt = line_mid_time(L)
    use = ca_usable(h["ca"])
    hint = (jnp.where(use, h["ca"]["partCA"][3], mt - H["dtime"]), jnp.where(use, h["ca"]["sensCA"][3], mt))
    d1, P1 = piecewise_ca(T, K, L, hint, KKFIT["tprec"])
    bad1 = ~ca_usable(d1) | (jnp.abs(H["wmid"][2] - d1["partCA"][2]) > 100.0)

    def second(_):
        zt = z_time(T, K, H["wmid"][2], mt - H["dtime"])
        return piecewise_ca(T, K, L, (zt, mt), KKFIT["tprec"])

    d2, P2 = jax.lax.cond(bad1, second, lambda _: (d1, P1), None)
    bad2 = ~ca_usable(d2) | (jnp.abs(H["wmid"][2] - d2["partCA"][2]) > 100.0)
    st = jnp.where(bad1 & bad2, UNUSABLE, h["state"]).astype(I32)
    return {**h, "ca": d2, "cak": P2, "state": st}


def cadshu_state(w, d, dinfo, c):
    """CADSHU::wireHitState (c: the meta-iteration's settings, arrays)."""
    upd = (w["state"] > UNUSABLE) & (~w["frozen"] | (w["algo"] == ALGO["CAD"]))
    absdoca = jnp.abs(d["doca"])
    inwin = (dinfo["rdrift"] < c["maxrdrift"]) & (absdoca < c["maxdoca"]) & (d["docavar"] > 0.0) & (
        d["docavar"] < c["maxdvar"])
    drift = inwin & (dinfo["rdrift"] > c["minrdrift"]) & ((c["allowed"] & WHS_MASK["Drift"]) != 0)
    null = inwin & ~(dinfo["rdrift"] > c["minrdrift"]) & ((c["allowed"] & WHS_MASK["Null"]) != 0)
    inact = ~inwin & ((c["allowed"] & WHS_MASK["Inactive"]) != 0)
    new = jnp.where(drift, jnp.where(d["doca"] > 0.0, RIGHT, LEFT), jnp.where(null, NULL, jnp.where(inact, INACTIVE,
                                                                                                  w["state"])))
    updated = upd & (drift | null | inact)
    st = jnp.where(updated, new, w["state"]).astype(I32)
    return {**w, "state": st, "algo": jnp.where(updated, ALGO["CAD"], w["algo"]).astype(I32),
            "flag": jnp.where(updated, c["flag"], w["flag"]).astype(I32),
            "frozen": jnp.where(updated, _is_in(st, c["freeze"]), w["frozen"])}


def _is_in(state, mask):
    return jnp.where(state == INACTIVE, (mask & WHS_MASK["Inactive"]) != 0,
                     jnp.where((state == LEFT) | (state == RIGHT), (mask & WHS_MASK["Drift"]) != 0,
                               jnp.where(state == NULL, (mask & WHS_MASK["Null"]) != 0, False)))


def center_pos(H):
    wd, ux, uy = H["wdist"], H["udir"][0], H["udir"][1]
    p = H["pos"]
    return jnp.stack([p[0] - _g(wd * ux), p[1] - _g(wd * uy), p[2] - _g(wd * np.float32(0.0))])


def bkg_state(w, d, dinfo, H, c, layers):
    """BkgANNSHU::wireHitState."""
    upd = (w["state"] > UNUSABLE) & (~w["frozen"] | (w["algo"] == ALGO["BkgANN"]))
    endsign = _g(2.0 * (H["eend"].astype(F64) - 0.5))
    cpos = _d(center_pos(H))
    upos = _g(-endsign * dot3(d["sdir"], d["sensCA"][:3] - cpos))
    pars = jnp.stack([jnp.abs(d["doca"]), dinfo["cdrift"], _sqrt(jnp.maximum(0.0, d["docavar"])), _d(H["dtime"]),
                      jnp.abs(_d(H["wdist"]) - upos), rho(d["partCA"][:3])])
    out = bkg_ann(layers, pars)
    st = jnp.where(out < c["bkg_cut"], INACTIVE, jnp.where(w["state"] == INACTIVE, NULL, w["state"])).astype(I32)
    q = w["quality"].at[0].set(_d(out))
    new = {**w, "state": st, "algo": jnp.asarray(ALGO["BkgANN"], I32), "quality": q,
           "frozen": _is_in(st, c["bkg_freeze"])}
    return _w(upd, new, w)


def drift_of(R, D, d, cak):
    la = lorentz_angle(d, unit(cak["bnom"]))
    di = drift_info(R, D, d["sensCA"][3] - d["partCA"][3], la)
    return _w(ca_usable(d), di, drift_info_null())


def hit_update_whs(h, H, K, c, S, R, D, up_vec, up_mat):
    """KKStrawHit::updateWHS (CADSHU and BkgANNSHU of the meta-iteration) for one hit, given its unbiased
    parameters."""
    ut = {**h["cak"], "pars": up_vec, "cov": up_mat}
    d = find_tca(ca_init(), ut, K, H["wline"], _hint(h["ca"]), KKFIT["tprec"])
    use = ca_usable(d)
    dinfo = drift_of(R, D, d, ut)
    w = {k: h[k] for k in ("state", "algo", "frozen", "flag", "quality")}
    wc = cadshu_state(w, d, dinfo, {k[4:]: v for k, v in c.items() if k.startswith("cad_")})
    w = _w(c["cad_on"], wc, w)
    wb = bkg_state(w, d, dinfo, H, c, S["bkg"])
    w = _w(c["bkg_on"], wb, w)
    bad_state = use & ((w["state"] == LEFT) | (w["state"] == RIGHT))
    w_un = {**w, "algo": jnp.asarray(ALGO["unknown"], I32), "state": jnp.asarray(UNUSABLE, I32)}
    w = _w(use, w, w_un)
    return {**h, **w, "dvar": jnp.where(use, MAXDVAR, h["dvar"])}, bad_state


def hit_set_resids(h, H):
    """KKStrawHit::setResiduals + updateWeight's residual list: [TRES, DRES, LRES]."""
    act = h["state"] > INACTIVE
    tot = act & ((h["flag"] & KKSH["TOT"]) != 0)
    bad = act & ((h["flag"] & KKSH["AbsDrift"]) != 0)
    d = h["ca"]
    dt = (d["sensCA"][3] - d["partCA"][3]) - _d(H["dtime"])
    r0 = _resid0()
    rt = {"value": jnp.where(tot, dt, 0.0), "mvar": jnp.where(tot, _d(H["timevar"]), -1.0),
          "pvar": jnp.where(tot, 0.0, -1.0), "dRdP": jnp.where(tot, d["dTdP"], 0.0), "active": tot}
    rd = {"value": jnp.where(act, d["doca"], 0.0), "mvar": jnp.where(act, h["dvar"], -1.0),
          "pvar": jnp.where(act, 0.0, -1.0), "dRdP": jnp.where(act, d["dDdP"], 0.0), "active": act}
    R3 = jax.tree.map(lambda a, b, c: jnp.stack([a, b, c]), rt, rd, r0)
    return R3, bad


def hit_weight(R3, kpars, vscale):
    wv, wm = jnp.zeros(6, F64), jnp.zeros((6, 6), F64)
    for i in range(3):
        r = jax.tree.map(lambda a: a[i], R3)
        v, m = resid_weight(r, kpars, vscale)
        wv = jnp.where(r["active"], wv + v, wv)
        wm = jnp.where(r["active"], wm + m, wm)
    return wv, wm


def hit_chisq(R3, kpars, pv, pm):
    c = jnp.zeros((), F64)
    n = jnp.zeros((), I32)
    for i in range(3):
        r = jax.tree.map(lambda a: a[i], R3)
        e, chi = resid_eval(r, kpars, pv, pm)
        c = c + chi
        n = n + e["active"].astype(I32)
    return c, n


def calo_update_state(c, C, K, vscale):
    """KKCaloHit::updateState."""
    ax = C["axis"]
    d = c["ca"]
    ppos = d["partCA"][:3]
    tol = _g(1.0 * ax["length"])
    sdist = dot3(ppos - ax["start"], ax["dir"])
    edist = dot3(ppos - ax["end"], ax["dir"])
    retry = (sdist < -tol) | (edist > tol)

    def redo(_):
        sspeed = dot3(lh_velocity(c["cak"], K, d["partCA"][3]), ax["dir"])
        hint = (d["partCA"][3] - _dv(_g(0.5 * (sdist + edist)), sspeed), line_mid_time(ax))
        return find_tca(ca_init(), c["cak"], K, ax, hint, KKFIT["tprec"])

    d = jax.lax.cond(retry, redo, lambda _: d, None)
    use = ca_usable(d)
    speed = ax["speed"]
    s2 = _g(speed * speed)
    cost = dot3(d["pdir"], d["sdir"])
    cost2 = _g(cost * cost)
    sint2 = 1.0 - cost2
    big = _dv(_g(cost2 * C["wvar"]), _g(s2 * sint2))
    ldt = _dv(ax["length"], speed)
    invvar2 = jnp.maximum(_dv(_g(s2 * sint2), _g(cost2 * C["wvar"])), _dv(12.0, _g(ldt * ldt)))
    totvar = C["tvar"] + jnp.where(sint2 > 1e-2, big, _dv(1.0, invvar2))
    r = c["r"]
    rnew = {"value": jnp.where(use, d["sensCA"][3] - d["partCA"][3], r["value"]),
            "mvar": jnp.where(use, totvar, r["mvar"] + r["pvar"]), "pvar": jnp.zeros((), F64),
            "dRdP": jnp.where(use, d["dTdP"], r["dRdP"]), "active": use}
    wv, wm = resid_weight(rnew, c["cak"]["pars"], vscale)
    return {**c, "ca": d, "r": rnew, "wvec": wv, "wmat": wm}


def xing_update_state(x, K, SM, M3, first, c):
    """KKStrawXing::updateState (StrawXingUpdater of the meta-iteration) and parameterChange."""
    d = x["ca"]
    act = jnp.where(first & (c["sxu_maxdoca"] > 0.0), jnp.abs(d["doca"]) < c["sxu_maxdoca"], x["active_"])
    vs = jnp.where(first, jnp.where(c["sxu_scale"], c["vscale"], 1.0), x["varscale"])
    nsig = jnp.where(first, c["sxu_nsig"], x["nsig"])
    pc, wall, gas, wire, rng = path_lengths(SM, d["doca"], d["docavar"], dot3(d["pdir"], d["sdir"]), nsig)
    x = {**x, "active_": act, "varscale": vs, "nsig": nsig, "wall": wall, "gas": gas, "wire": wire, "pcalc": pc,
         "rangepath": rng}
    fv, fm = xing_param_change(x, K, M3)
    return {**x, "fvec": fv, "fmat": fm}


def xing_material(x, K, M3):
    P = x["cak"]
    E, mom, mass = lh_energy(P, K), lh_momentum(P, K), K["mass"]
    dE = dEV = sv = jnp.zeros((), F64)
    for nm, pl in (("wall", x["wall"]), ("gas", x["gas"]), ("wire", x["wire"])):
        M = M3[nm]
        on = pl > 0.0
        dE = jnp.where(on, dE + energy_loss(M, mom, pl, mass), dE)
        dEV = jnp.where(on, dEV + energy_loss_var(M, mom, pl, mass), dEV)
        sv = jnp.where(on, sv + scatter_angle_var(M, mom, pl, mass), sv)
    dmdE = _dv(E, mom)
    return _g(dE * dmdE), _m(dEV, dmdE, dmdE), _m(sv, mom, mom)


def xing_radfrac(x, M3):
    r = jnp.zeros((), F64)
    for nm, pl in (("wall", x["wall"]), ("gas", x["gas"]), ("wire", x["wire"])):
        r = jnp.where(pl > 0.0, r + radiation_fraction(M3[nm], pl), r)
    return r


def xing_time(x):
    return x["ca"]["partCA"][3] + x["toff"]


def xing_param_change(x, K, M3):
    dm, pvar, qvar = xing_material(x, K, M3)
    P = x["cak"]
    t = xing_time(x)
    md = lh_direction(P, K, t)
    dmom = _g(dm * md)
    z = jnp.zeros((), F64)
    mm = jnp.stack([jnp.stack([pvar, z, z]), jnp.stack([z, qvar, z]), jnp.stack([z, z, qvar])])
    dmd = jnp.stack([lh_direction(P, K, t, "mom"), lh_direction(P, K, t, "perp"), lh_direction(P, K, t, "phi")], axis=1)
    dmomvar = sim_mat(dmd, mm)
    dPdM = lh_dPardM(P, K, t)
    dp = matvec(dPdM, dmom)
    dmomvar = _g(dmomvar * x["varscale"])
    return dp, sim_mat(dPdM, dmomvar)


def xing_transit_time(x, K, SM):
    d = x["ca"]
    return _dv(transit_length(SM, d["doca"], dot3(d["pdir"], d["sdir"])), lh_speed(x["cak"], K))


def xing_update_reference(x, hca, T, K):
    ax = x["sline"]
    mt = line_mid_time(ax)
    own = ca_usable(x["ca"])
    hu = ca_usable(hca)
    t0 = jnp.where(own, x["ca"]["partCA"][3], jnp.where(hu, hca["partCA"][3], mt))
    t1 = jnp.where(own, x["ca"]["sensCA"][3], jnp.where(hu, hca["sensCA"][3], mt))
    d, P = piecewise_ca(T, K, ax, (t0, t1), KKFIT["tprec"])
    return {**x, "ca": d, "cak": P}


def calo_update_reference(c, C, T, K):
    mt = C["axis"]["mtime"]
    d, P = piecewise_ca(T, K, C["axis"], (mt, mt), KKFIT["tprec"])
    r = c["r"]
    return {**c, "ca": d, "cak": P, "r": {**r, "mvar": r["mvar"] + r["pvar"], "pvar": jnp.zeros((), F64),
                                          "active": ca_usable(d)}}


# --------------------------------------------------------------------------- 16. domains, effects, the Track fit
NE = 2 * NH + 1 + ND          # effect ids: straw hits [0, NH), the calo hit NH, crossings (NH, 2 NH], domain walls


def _eff_kind(eid):
    return jnp.where(eid < NH, 0, jnp.where(eid == NH, 1, jnp.where(eid <= 2 * NH, 2, 3))).astype(I32)


def range_in_tolerance(maps, P, K, tstart, tol):
    """BFieldMap::rangeInTolerance."""
    tpos = lh_position3(P, K, tstart)
    dp = _g(lh_momentum(P, K) * tol)
    vel = lh_velocity(P, K, tstart)
    dBdt, e = field_deriv(maps, tpos, vel)
    d2 = _m(mag(cross3(dBdt, vel)), CBAR, jnp.abs(K["charge"]))
    return jnp.where(d2 > 1e-10, _sqrt(_dv(dp, jnp.where(d2 > 1e-10, d2, 1.0))), P["tr"][1] - P["tr"][0]), e


def create_domain(maps, T, K, tstart, tend, forwards, rangemid, tol, mindt):
    """Track::createDomain -> (ok, (begin, end), bnom, err)."""
    k = pt_piece(T, pt_nearest(T, tstart))
    usable = in_range(maps, lh_position3(k, K, tstart))
    rit, e1 = range_in_tolerance(maps, k, K, tstart, tol)
    trange = jnp.maximum(rit, mindt)
    if forwards:
        tfar = jnp.minimum(tstart + trange, tend)
        okf = tfar > tstart
        b, e = tstart, tfar
    else:
        tfar = jnp.maximum(tstart - trange, tend)
        okf = tfar < tstart
        b, e = tfar, tstart
    if rangemid:
        tmid = _g(0.5 * (b + e))
    else:
        tmid = tstart + _g(0.5 * trange) if forwards else tstart - _g(0.5 * trange)
    bnom, e2 = field_vect(maps, lh_position3(k, K, tmid))
    zero = mag(bnom) < ZERO_FIELD
    ok = usable & okf
    err = jnp.where(ok & (e1 | e2), ERR_LASTPLANE, 0) | jnp.where(ok & zero, ERR_STATE, 0)
    return ok, b, e, bnom, err.astype(I32)


def _single(P):
    """A one-piece trajectory in the NP layout."""
    T = {k: jnp.zeros((NP,) + jnp.shape(P[k]), F64).at[0].set(P[k]) for k in ("pars", "cov", "bnom", "g2l", "l2g", "tr")}
    return {**T, "n": jnp.asarray(1, I32)}


def _set_piece(T, i, P):
    return {**T, **{k: T[k].at[i].set(P[k]) for k in ("pars", "cov", "bnom", "g2l", "l2g", "tr")}}


def pt_append(T, P):
    """ParticleTrajectory::append (allowremove false) -> (T, ok)."""
    n = T["n"]
    null = P["tr"][0] == P["tr"][1]
    r = pt_range(T)
    bad = null | (P["tr"][0] < r[0]) | (pt_nearest(T, P["tr"][0]) != n - 1)
    back = pt_piece(T, n - 1)
    bad = bad | (back["tr"][0] > P["tr"][0])
    tmax = jnp.maximum(P["tr"][1], back["tr"][1])
    T2 = _set_piece(T, n - 1, {**back, "tr": jnp.stack([back["tr"][0], P["tr"][0]])})
    T2 = _set_piece(T2, jnp.minimum(n, NP - 1), {**P, "tr": jnp.stack([P["tr"][0], tmax])})
    T2 = {**T2, "n": n + 1}
    return _w(bad, T, T2), ~bad, n >= NP


def pt_prepend(T, P):
    n = T["n"]
    null = P["tr"][0] == P["tr"][1]
    r = pt_range(T)
    bad = null | ((P["tr"][0] <= r[0]) & (P["tr"][1] >= r[1])) | (pt_nearest(T, P["tr"][1]) != 0)
    front = pt_piece(T, 0)
    bad = bad | (P["tr"][1] > front["tr"][1])
    tmin = jnp.minimum(P["tr"][0], front["tr"][0])
    sh = {k: jnp.concatenate([T[k][:1], T[k][:-1]]) for k in ("pars", "cov", "bnom", "g2l", "l2g", "tr")}
    T2 = {**T, **sh}
    T2 = _set_piece(T2, 1, {**front, "tr": jnp.stack([P["tr"][1], front["tr"][1]])})
    T2 = _set_piece(T2, 0, {**P, "tr": jnp.stack([tmin, P["tr"][1]])})
    T2 = {**T2, "n": n + 1}
    return _w(bad, T, T2), ~bad, n >= NP


def fs_new(v, m, isw):
    z6, z66 = jnp.zeros(6, F64), jnp.zeros((6, 6), F64)
    return {"pv": jnp.where(isw, z6, v), "pm": jnp.where(isw, z66, m), "wv": jnp.where(isw, v, z6),
            "wm": jnp.where(isw, m, z66), "hasP": ~isw, "hasW": isw}


def fs_pdata(fs):
    need = ~fs["hasP"] & fs["hasW"]
    v, m, ok = jax.lax.cond(need, lambda a: _inv_or(a[0], a[1]), lambda a: (fs["pv"], fs["pm"], jnp.asarray(True)),
                            (fs["wv"], fs["wm"]))
    return {**fs, "pv": v, "pm": m, "hasP": fs["hasP"] | need}, ok


def fs_wdata(fs):
    need = ~fs["hasW"] & fs["hasP"]
    v, m, ok = jax.lax.cond(need, lambda a: _inv_or(a[0], a[1]), lambda a: (fs["wv"], fs["wm"], jnp.asarray(True)),
                            (fs["pv"], fs["pm"]))
    return {**fs, "wv": v, "wm": m, "hasW": fs["hasW"] | need}, ok


def fs_append_params(fs, v, m, tdir):
    fs, ok = fs_pdata(fs)
    pv = fs["pv"] + v if tdir > 0 else fs["pv"] - v
    return {**fs, "pv": pv, "pm": fs["pm"] + m, "hasP": jnp.asarray(True), "hasW": jnp.asarray(False)}, ok


def fs_append_vec(fs, v, tdir):
    fs, ok = fs_pdata(fs)
    pv = fs["pv"] + v if tdir > 0 else fs["pv"] - v
    return {**fs, "pv": pv, "hasP": jnp.asarray(True), "hasW": jnp.asarray(False)}, ok


def fs_append_weights(fs, v, m):
    fs, ok = fs_wdata(fs)
    return {**fs, "wv": fs["wv"] + v, "wm": fs["wm"] + m, "hasW": jnp.asarray(True), "hasP": jnp.asarray(False)}, ok


def _dw_ref(dom, slot, T, K):
    """DomainWall::updateReference: dpfwd = (piece before the wall).dPardB(wall time, next.bnom - prev.bnom)."""
    pv, nx = dom["dw_prev"][slot], dom["dw_next"][slot]
    t = dom["e"][pv]
    ref = pt_piece(T, pt_nearest(T, t - 1e-5))
    return lh_dPardB(ref, K, t, dom["bnom"][nx] - dom["bnom"][pv])


def _eff_times(Z):
    th = Z["hs"]["ca"]["partCA"][:, 3]
    tc = Z["cs"]["ca"]["partCA"][3][None]
    tx = Z["xs"]["ca"]["partCA"][:, 3] + Z["xs"]["toff"]
    td = Z["dom"]["e"][Z["dom"]["dw_prev"]]
    return jnp.concatenate([th, tc, tx, td])


def _eff_active_meas(Z):
    """active measurements (straw hits, the calo hit); the other effects are False."""
    ah = Z["hs"]["state"] > INACTIVE
    ac = Z["cs"]["r"]["active"][None]
    return jnp.concatenate([ah, ac, jnp.zeros(NH + ND, bool)])


def _xing_active(Z):
    return Z["xs"]["active_"] | (Z["hs"]["state"] > INACTIVE)


def _bounds(Z):
    pos = jnp.arange(NE)
    eid = Z["perm"]
    am = _eff_active_meas(Z)[jnp.clip(eid, 0, NE - 1)] & (pos < Z["ne"])
    found = jnp.any(am)
    f0 = jnp.argmax(am).astype(I32)
    r0 = (NE - 1 - jnp.argmax(am[::-1])).astype(I32)
    return f0, r0, found


def _add_domain(Z, ok, b, e, bnom, tdir, K, maps):
    """Track::addDomain for a created domain (when ok) -> (Z, fail, overflow)."""
    dom, T = Z["dom"], Z["T"]
    nd = dom["nd"]
    slot = jnp.minimum(nd, ND - 1)
    ovf = ok & (nd >= ND)
    dom2 = {**dom, "b": dom["b"].at[slot].set(b), "e": dom["e"].at[slot].set(e), "bnom": dom["bnom"].at[slot].set(bnom),
            "nd": nd + 1}
    if tdir == FWD:
        prev, nxt = dom["last"], slot
        k = pt_piece(T, pt_nearest(T, dom["e"][prev]))
    else:
        prev, nxt = slot, dom["first"]
        k = pt_piece(T, pt_nearest(T, dom["b"][nxt]))
    dom2 = {**dom2, "dw_on": dom2["dw_on"].at[slot].set(True), "dw_prev": dom2["dw_prev"].at[slot].set(prev),
            "dw_next": dom2["dw_next"].at[slot].set(nxt)}
    t = dom2["e"][prev]
    dp = lh_dPardB(k, K, t, dom2["bnom"][nxt] - dom2["bnom"][prev])
    fs = fs_new(k["pars"], k["cov"], jnp.asarray(False))
    z6, z66 = jnp.zeros(6, F64), jnp.zeros((6, 6), F64)
    if tdir == FWD:
        fs, o1 = fs_wdata(fs)
        pw = (z6 + fs["wv"], z66 + fs["wm"])
        fs, o2 = fs_append_vec(fs, dp, FWD)
        fs, o3 = fs_wdata(fs)
        nw = (z6 + fs["wv"], z66 + fs["wm"])
        back = pt_piece(T, T["n"] - 1)
        bad = back["tr"][0] > t
        v, m, o4 = _inv_or(*nw)
        npc = reset_bnom({**back, "pars": v, "cov": m, "tr": jnp.stack([dom2["b"][nxt], jnp.maximum(pt_range(T)[1],
                                                                                                    dom2["e"][nxt])])},
                         dom2["bnom"][nxt])
        T2, o5, ov2 = pt_append(T, npc)
        perm = Z["perm"].at[jnp.minimum(Z["ne"], NE - 1)].set(2 * NH + 1 + slot)
        dom2 = {**dom2, "last": slot}
    else:
        fs, o1 = fs_wdata(fs)
        nw = (z6 + fs["wv"], z66 + fs["wm"])
        fs, o2 = fs_append_vec(fs, dp, BWD)
        fs, o3 = fs_wdata(fs)
        pw = (z6 + fs["wv"], z66 + fs["wm"])
        front = pt_piece(T, 0)
        bad = front["tr"][1] < t
        v, m, o4 = _inv_or(*pw)
        npc = reset_bnom({**front, "pars": v, "cov": m, "tr": jnp.stack([jnp.minimum(pt_range(T)[0], dom2["b"][prev]),
                                                                        dom2["e"][prev]])}, dom2["bnom"][prev])
        T2, o5, ov2 = pt_prepend(T, npc)
        perm = jnp.concatenate([jnp.asarray([2 * NH + 1], I32) + slot, Z["perm"][:-1]])
        dom2 = {**dom2, "first": slot}
    dom2 = {**dom2, "dpfwd": dom2["dpfwd"].at[slot].set(dp), "pwv": dom2["pwv"].at[slot].set(pw[0]),
            "pwm": dom2["pwm"].at[slot].set(pw[1]), "nwv": dom2["nwv"].at[slot].set(nw[0]),
            "nwm": dom2["nwm"].at[slot].set(nw[1])}
    fail = ok & (bad | ~(o1 & o2 & o3 & o4 & o5))
    Z2 = {**Z, "dom": dom2, "T": T2, "perm": perm.astype(I32), "ne": Z["ne"] + 1}
    return _w(ok, Z2, Z), fail, ovf | (ok & ov2)


def extend_domains(Z, fr0, fr1, c, K, maps):
    """Track::extendDomains -> (Z, ok, added, fail, err, ovf)."""
    dom = Z["dom"]
    d0, d1 = dom["b"][dom["first"]], dom["e"][dom["last"]]
    added = ~((d0 <= fr0) & (d1 >= fr1))

    def loop(Z, start, target, tdir):
        def cond(s):
            Z, t, ok, fail, err, ovf, n = s
            go = (t > target) if tdir == BWD else (t < target)
            return go & ok & ~fail & ~ovf & (n < ND)

        def body(s):
            Z, t, ok, fail, err, ovf, n = s
            tend = (target - DBL_MAX) if tdir == BWD else (target + DBL_MAX)
            okd, b, e, bnom, er = create_domain(maps, Z["T"], K, t, tend, tdir == FWD, True, c["tol"], c["mindtstep"])
            Z2, fl, ov = _add_domain(Z, okd, b, e, bnom, tdir, K, maps)
            return Z2, (b if tdir == BWD else e), ok & okd, fail | fl, err | er, ovf | ov, n + 1

        z = jnp.zeros((), bool)
        return jax.lax.while_loop(cond, body, (Z, start, jnp.asarray(True), z, jnp.asarray(0, I32), z,
                                               jnp.asarray(0, I32)))

    Zb, _, okb, flb, erb, ovb, nb = loop(Z, d0, fr0, BWD)
    useb = added & (d0 > fr0)
    Z1 = _w(useb, Zb, Z)
    okb, flb, erb, ovb = okb | ~useb, flb & useb, jnp.where(useb, erb, 0), ovb & useb
    Zf, _, okf, flf, erf, ovf_, nf = loop(Z1, d1, fr1, FWD)
    usef = added & (d1 < fr1) & okb & ~flb
    Z2 = _w(usef, Zf, Z1)
    okf, flf, erf, ovf_ = okf | ~usef, flf & usef, jnp.where(usef, erf, 0), ovf_ & usef
    cap = (useb & (nb >= ND)) | (usef & (nf >= ND))
    return Z2, okb & okf, added, flb | flf, (erb | erf).astype(I32), ovb | ovf_ | cap


def _meta(S, mi):
    return {k: jnp.asarray(v)[mi] for k, v in S["meta"].items()}


def update_states(Z, X, K, c, first, S, R, D, SM):
    """Every effect's updateState(mi, first) (independent of each other and of the list order)."""
    hs, H, xs = Z["hs"], X["H"], Z["xs"]
    valid = H["valid"]

    def whs(hs):
        act = valid & (hs["state"] > INACTIVE)
        upv, upm, ok = unbiased_params(hs["cak"], hs["wvec"], hs["wmat"], act)
        h2, bad = jax.vmap(lambda h, Hh, a, b: hit_update_whs(h, Hh, K, c, S, R, D, a, b))(hs, H, upv, upm)
        h2 = _w(valid, h2, hs)
        return h2, jnp.any(valid & ~ok), jnp.any(valid & bad)

    hs, fail, bad = jax.lax.cond(first, whs, lambda hs: (hs, jnp.asarray(False), jnp.asarray(False)), hs)
    R3, badres = jax.vmap(hit_set_resids)(hs, H)
    wv, wm = jax.vmap(lambda r, p: hit_weight(r, p, c["vscale"]))(R3, hs["cak"]["pars"])
    hs = {**hs, "R3": R3, "wvec": wv, "wmat": wm}
    cs = Z["cs"]
    cs = _w(X["C"]["valid"], calo_update_state(cs, X["C"], K, c["vscale"]), cs)
    x2 = jax.vmap(lambda x: xing_update_state(x, K, SM, S["mats"], first, c))(xs)
    xs = {**_w(valid, x2, xs), "nwv": jnp.zeros_like(xs["nwv"]), "nwm": jnp.zeros_like(xs["nwm"])}
    dom = {**Z["dom"], **{k: jnp.zeros_like(Z["dom"][k]) for k in ("pwv", "pwm", "nwv", "nwm")}}
    err = (jnp.where(bad | jnp.any(valid & badres), ERR_STATE, 0) |
           jnp.where(jnp.any(valid & xs["rangepath"]), ERR_RANGEPATH, 0))
    return {**Z, "hs": hs, "cs": cs, "xs": xs, "dom": dom, "err": Z["err"] | err.astype(I32)}, fail


def _sort(Z):
    t = _eff_times(Z)
    pos = jnp.arange(NE)
    eid = jnp.clip(Z["perm"], 0, NE - 1)
    on = pos < Z["ne"]
    kt = jnp.where(on, t[eid], jnp.inf)
    nanb = jnp.any(on & jnp.isnan(kt))
    o = jnp.argsort(kt, stable=True)
    return {**Z, "perm": Z["perm"][o], "err": Z["err"] | jnp.where(nanb, ERR_STATE, 0).astype(I32)}


def _step(carry, pos, Z, tdir):
    """One effect of a Kalman pass: chisq (forward), then process(state, tdir)."""
    fs, chi, ndof, nwv, nwm, dpw, dnw, ok = carry
    eid = Z["perm"][pos]
    kind = _eff_kind(eid)
    hs, xs, cs, dom = Z["hs"], Z["xs"], Z["cs"], Z["dom"]
    if tdir == FWD:
        fs, o0 = fs_pdata(fs)
        ok = ok & o0
        h = jnp.clip(eid, 0, NH - 1)
        r3 = jax.tree.map(lambda a: a[h], hs["R3"])
        ch, nh = hit_chisq(r3, hs["cak"]["pars"][h], fs["pv"], fs["pm"])
        e, cc = resid_eval(cs["r"], cs["cak"]["pars"], fs["pv"], fs["pm"])
        chi = chi + jnp.where(kind == 0, ch, jnp.where(kind == 1, cc, 0.0))
        ndof = ndof + jnp.where(kind == 0, nh, jnp.where(kind == 1, e["active"].astype(I32), 0))

    def straw(a):
        fs, nwv, nwm, dpw, dnw = a
        h = jnp.clip(eid, 0, NH - 1)
        act = hs["state"][h] > INACTIVE
        f2, o = jax.lax.cond(act, lambda f: fs_append_weights(f, hs["wvec"][h], hs["wmat"][h]),
                             lambda f: (f, jnp.asarray(True)), fs)
        return f2, nwv, nwm, dpw, dnw, o

    def calo(a):
        fs, nwv, nwm, dpw, dnw = a
        f2, o = jax.lax.cond(cs["r"]["active"], lambda f: fs_append_weights(f, cs["wvec"], cs["wmat"]),
                             lambda f: (f, jnp.asarray(True)), fs)
        return f2, nwv, nwm, dpw, dnw, o

    def mat(a):
        fs, nwv, nwm, dpw, dnw = a
        x = jnp.clip(eid - NH - 1, 0, NH - 1)
        act = xs["active_"][x] | (hs["state"][x] > INACTIVE)

        def go(a):
            fs, nwv, nwm = a
            if tdir == FWD:
                fs, o1 = fs_append_params(fs, xs["fvec"][x], xs["fmat"][x], FWD)
                fs, o2 = fs_wdata(fs)
                nwv, nwm = nwv.at[x].add(fs["wv"]), nwm.at[x].add(fs["wm"])
            else:
                fs, o1 = fs_wdata(fs)
                nwv, nwm = nwv.at[x].add(fs["wv"]), nwm.at[x].add(fs["wm"])
                fs, o2 = fs_append_params(fs, xs["fvec"][x], xs["fmat"][x], BWD)
            return fs, nwv, nwm, o1 & o2

        f2, nwv, nwm, o = jax.lax.cond(act, go, lambda a: a + (jnp.asarray(True),), (fs, nwv, nwm))
        return f2, nwv, nwm, dpw, dnw, o

    def dw(a):
        fs, nwv, nwm, dpw, dnw = a
        s = jnp.clip(eid - 2 * NH - 1, 0, ND - 1)
        (pwv, pwm), (dnv, dnm) = dpw, dnw
        if tdir == FWD:
            fs, o1 = fs_wdata(fs)
            pwv, pwm = pwv.at[s].add(fs["wv"]), pwm.at[s].add(fs["wm"])
            fs, o2 = fs_append_vec(fs, dom["dpfwd"][s], FWD)
            fs, o3 = fs_wdata(fs)
            dnv, dnm = dnv.at[s].add(fs["wv"]), dnm.at[s].add(fs["wm"])
        else:
            fs, o1 = fs_wdata(fs)
            dnv, dnm = dnv.at[s].add(fs["wv"]), dnm.at[s].add(fs["wm"])
            fs, o2 = fs_append_vec(fs, dom["dpfwd"][s], BWD)
            fs, o3 = fs_wdata(fs)
            pwv, pwm = pwv.at[s].add(fs["wv"]), pwm.at[s].add(fs["wm"])
        return fs, nwv, nwm, (pwv, pwm), (dnv, dnm), o1 & o2 & o3

    fs, nwv, nwm, dpw, dnw, o = jax.lax.switch(kind, [straw, calo, mat, dw], (fs, nwv, nwm, dpw, dnw))
    return fs, chi, ndof, nwv, nwm, dpw, dnw, ok & o


def _gaps(T, K):
    """ParticleTrajectory gaps: (largest, average) of the position jumps at the piece boundaries."""
    i = jnp.arange(1, NP)
    jt = T["tr"][1:, 0]
    pp = jax.vmap(lambda a, t: lh_position3(pt_piece(T, a), K, t))(i - 1, jt)
    pn = jax.vmap(lambda a, t: lh_position3(pt_piece(T, a), K, t))(i, jt)
    g = jax.vmap(mag)(pp - pn)
    on = i < T["n"]
    largest = jnp.max(jnp.where(on, g, 0.0))
    avg = jax.lax.fori_loop(0, T["n"] - 1, lambda k, s: s + g[k], jnp.zeros((), F64))
    avg = jnp.where(T["n"] > 1, _dv(avg, (T["n"] - 1).astype(F64)), avg)
    return largest, avg


def set_status(Zt, ptraj, chisq, ndof, it, prev, c, K):
    """Track::setStatus -> status."""
    fitT = Zt
    dps, bad, fail = [], jnp.zeros((), bool), jnp.zeros((), bool)
    for idx in (0, ptraj["n"] - 1):
        P = pt_piece(ptraj, idx)
        dg = jnp.diagonal(P["cov"])
        bad = bad | jnp.any((dg < 0.0) | jnp.isnan(dg))
        s = pt_piece(fitT, pt_nearest(fitT, _g(0.5 * (P["tr"][0] + P["tr"][1]))))
        dp = P["pars"] - s["pars"]
        wt, ok = _bk_rolled(s["cov"])
        fail = fail | ~ok
        dps.append(sim_vec(dp, wt))
    pern = jnp.where(ndof > 0, _dv(chisq, jnp.maximum(ndof, 1).astype(F64)), -1.0)
    pprev = jnp.where(prev[1] > 0, _dv(prev[0], jnp.maximum(prev[1], 1).astype(F64)), -1.0)
    dchisq = jnp.where(it > 0, pern - pprev, c["conv0"])
    _, avggap = _gaps(ptraj, K)
    st = jnp.where(avggap > c["divgap"], GAPDIV,
                   jnp.where((dps[0] > c["pdchisq"]) | (dps[1] > c["pdchisq"]), PARDIV,
                             jnp.where(dchisq > c["divdchisq"], CHIDIV,
                                       jnp.where(ndof < c["minndof"], LOWNDOF,
                                                 jnp.where(jnp.abs(dchisq) < c["convdchisq"], CONVERGED, UNCONVERGED)))))
    st = jnp.where(bad, FAILED, st)
    return st.astype(I32), fail & ~bad


def update_references(Z, X, ptraj, K, maps):
    """End of a usable iteration: domain fields from the new trajectory, then every effect's updateReference."""
    dom = Z["dom"]
    mids = _g(0.5 * (dom["b"] + dom["e"]))
    pos = jax.vmap(lambda t: pt_position3(ptraj, K, t))(mids)
    inr = jax.vmap(lambda p: in_range(maps, p))(pos)
    bf, e = jax.vmap(lambda p: field_vect(maps, p))(pos)
    son = jnp.arange(ND) < dom["nd"]
    dom = {**dom, "bnom": jnp.where((son & inr)[:, None], bf, dom["bnom"])}
    err = jnp.where(jnp.any(son & inr & e), ERR_LASTPLANE, 0)
    H = X["H"]
    hs_old = Z["hs"]
    hs = jax.vmap(lambda h, Hh: hit_update_reference(h, Hh, ptraj, K))(hs_old, H)
    hs = _w(H["valid"], hs, hs_old)
    cs = _w(X["C"]["valid"], calo_update_reference(Z["cs"], X["C"], ptraj, K), Z["cs"])
    # a crossing whose CA is unusable takes its hit's CA as hint: the updated one when the hit comes first in the list
    on = jnp.arange(NE) < Z["ne"]
    ipos = jnp.zeros(NE + 1, I32).at[jnp.where(on, jnp.clip(Z["perm"], 0, NE - 1), NE)].set(
        jnp.arange(NE, dtype=I32))[:NE]
    hfirst = ipos[:NH] < ipos[NH + 1:2 * NH + 1]
    hca = _w(hfirst, hs["ca"], hs_old["ca"])
    xs = jax.vmap(lambda x, hc: xing_update_reference(x, hc, ptraj, K))(Z["xs"], hca)
    xs = _w(H["valid"], xs, Z["xs"])
    Zd = {**Z, "dom": dom}
    dp = jax.vmap(lambda s: _dw_ref(Zd["dom"], s, ptraj, K))(jnp.arange(ND))
    dom = {**dom, "dpfwd": jnp.where(dom["dw_on"][:, None], dp, dom["dpfwd"])}
    return {**Z, "hs": hs, "cs": cs, "xs": xs, "dom": dom, "T": ptraj, "err": Z["err"] | err.astype(I32)}


def iterate(Z, X, K, c, it, prev, S, R, D, SM, maps):
    """Track::iterate -> (Z, status, chisq, ndof, fail, ovf)."""
    first = it == 0
    Z, fail0 = update_states(Z, X, K, c, first, S, R, D, SM)
    Z = _sort(Z)
    f0, r0, found = _bounds(Z)
    t = _eff_times(Z)
    fr0, fr1 = t[Z["perm"][f0]], t[Z["perm"][r0]]
    low = ~found | (fr1 - fr0 == 0)
    badr = found & ~low & (fr0 > fr1)
    go = ~low & ~badr & ~fail0

    def ext(Z):
        return extend_domains(Z, fr0, fr1, c, K, maps)

    z = jnp.zeros((), bool)
    Z, okx, added, failx, errx, ovx = jax.lax.cond(go, ext, lambda Z: (Z, jnp.asarray(True), z, z, jnp.asarray(0, I32),
                                                                    z), Z)
    Z = {**Z, "err": Z["err"] | errx}
    outside = go & ~okx
    go2 = go & okx & ~failx & ~ovx
    f0b, r0b, _ = _bounds(Z)
    f0, r0 = jnp.where(added, f0b, f0), jnp.where(added, r0b, r0)

    def kalman(Z):
        fw = pt_piece(Z["T"], pt_nearest(Z["T"], fr0))
        rv = pt_piece(Z["T"], pt_nearest(Z["T"], fr1))
        v0, m0, o0 = _inv_or(fw["pars"], _g(fw["cov"] * c["dwt"]))
        v1, m1, o1 = _inv_or(rv["pars"], _g(rv["cov"] * c["dwt"]))
        s0 = fs_new(0.0 + v0, 0.0 + m0, jnp.asarray(True))
        s1 = fs_new(0.0 + v1, 0.0 + m1, jnp.asarray(True))
        prior = (s0["wv"], s0["wm"])
        xs, dom = Z["xs"], Z["dom"]
        carry = (s0, jnp.zeros((), F64), jnp.asarray(-6, I32), xs["nwv"], xs["nwm"], (dom["pwv"], dom["pwm"]),
                 (dom["nwv"], dom["nwm"]), o0 & o1)
        carry = jax.lax.fori_loop(f0, r0 + 1, lambda p, cr: _step(cr, p, Z, FWD), carry)
        s0, chi, ndof, nwv, nwm, dpw, dnw, ok = carry
        lowndof = ndof < c["minndof"]

        def rest(_):
            carry = (s1, chi, ndof, nwv, nwm, dpw, dnw, ok)
            carry = jax.lax.fori_loop(0, r0 - f0 + 1, lambda q, cr: _step(cr, r0 - q, Z, BWD), carry)
            s1b, _, _, nwv2, nwm2, dpw2, dnw2, ok2 = carry
            s1c, o2 = fs_append_weights(s1b, *prior)
            s1d, o3 = fs_pdata(s1c)
            Z2 = {**Z, "xs": {**Z["xs"], "nwv": nwv2, "nwm": nwm2},
                  "dom": {**Z["dom"], "pwv": dpw2[0], "pwm": dpw2[1], "nwv": dnw2[0], "nwm": dnw2[1]}}
            # initTraj: the fit trajectory's front piece with the smoothed state, in the domain of fitrange[0]
            front = pt_piece(Z2["T"], 0)
            dmz = Z2["dom"]
            son = jnp.arange(ND) < dmz["nd"]
            inside = son & (dmz["b"] <= fr0) & (fr0 < dmz["e"])
            has = jnp.any(inside)
            sl = jnp.argmax(inside)
            front = {**front, "pars": s1d["pv"], "cov": s1d["pm"]}
            front = _w(has, reset_bnom(front, dmz["bnom"][sl]), front)
            front = {**front, "tr": jnp.stack([fr0, fr1])}
            ptraj = _single(front)

            def app(p, a):
                ptraj, ok, ovf = a
                eid = Z2["perm"][p]
                kind = _eff_kind(eid)

                def matapp(a):
                    ptraj, ok, ovf = a
                    x = jnp.clip(eid - NH - 1, 0, NH - 1)
                    xx = jax.tree.map(lambda v: v[x], Z2["xs"])
                    act = xx["active_"] | (Z2["hs"]["state"][x] > INACTIVE)

                    def go(a):
                        ptraj, ok, ovf = a
                        et = xing_time(xx)
                        back = pt_piece(ptraj, ptraj["n"] - 1)
                        bad = et < back["tr"][0]
                        v, m, o = _inv_or(xx["nwv"], xx["nwm"])
                        tr = jnp.stack([et, jnp.maximum(pt_range(ptraj)[1], et + xing_transit_time(xx, K, SM))])
                        P2, o2, ov = pt_append(ptraj, {**back, "pars": v, "cov": m, "tr": tr})
                        return P2, ok & o & o2 & ~bad, ovf | ov

                    return jax.lax.cond(act, go, lambda a: a, (ptraj, ok, ovf))

                def dwapp(a):
                    ptraj, ok, ovf = a
                    s = jnp.clip(eid - 2 * NH - 1, 0, ND - 1)
                    dmm = Z2["dom"]
                    tw = dmm["e"][dmm["dw_prev"][s]]
                    nx = dmm["dw_next"][s]
                    back = pt_piece(ptraj, ptraj["n"] - 1)
                    bad = back["tr"][0] > tw
                    v, m, o = _inv_or(dmm["nwv"][s], dmm["nwm"][s])
                    tr = jnp.stack([dmm["b"][nx], jnp.maximum(pt_range(ptraj)[1], dmm["e"][nx])])
                    npc = reset_bnom({**back, "pars": v, "cov": m, "tr": tr}, dmm["bnom"][nx])
                    P2, o2, ov = pt_append(ptraj, npc)
                    return P2, ok & o & o2 & ~bad, ovf | ov

                return jax.lax.switch(kind, [lambda a: a, lambda a: a, matapp, dwapp], (ptraj, ok, ovf))

            ptraj, ok3, ovf3 = jax.lax.fori_loop(f0, r0 + 1, app, (ptraj, ok2 & o2 & o3, jnp.zeros((), bool)))
            st, fl = set_status(Z2["T"], ptraj, chi, ndof, it, prev, c, K)
            return Z2, ptraj, st, ~ok3 | fl, ovf3

        def lowret(_):
            return Z, Z["T"], jnp.asarray(LOWNDOF, I32), ~ok, jnp.zeros((), bool)

        Z2, ptraj, st, fl, ov = jax.lax.cond(lowndof & ok, lowret, rest, None)
        st = jnp.where(~ok, FAILED, st)
        return Z2, ptraj, st.astype(I32), chi, ndof, fl | ~ok, ov

    def skip(Z):
        return Z, Z["T"], jnp.asarray(UNFIT, I32), jnp.zeros((), F64), jnp.asarray(-6, I32), z, z

    Z2, ptraj, st, chi, ndof, flk, ovk = jax.lax.cond(go2, kalman, skip, Z)
    st = jnp.where(low, LOWNDOF, jnp.where(outside, OUTSIDEMAP, st))
    fail = fail0 | badr | (go & failx) | flk
    st = jnp.where(fail, FAILED, st).astype(I32)
    usable = (st == CONVERGED) | (st == UNCONVERGED)
    Z3 = jax.lax.cond(usable, lambda a: update_references(a[0], X, a[1], K, maps), lambda a: a[0], (Z2, ptraj))
    return Z3, st, chi, ndof, fail, (jnp.where(ovx, OVF_DOMAINS, 0) | jnp.where(ovk, OVF_PIECES, 0)).astype(I32)


def _pt_t0(T, K):
    """PiecewiseTrajectory::t0, by the release rule "t0". "reference_time" (KinKal v3.10.0, #231): the
    self-consistent reference time, starting from the front piece (the back piece if the front one's precedes its
    range, the range middle if that one's follows the trajectory), 10 piece moves at most; if the final piece does not
    hold its reference time, the reference time of the first piece whose own is closest to its range. "front" (KinKal
    v3.9.0): from the front piece's t0, 10 moves at most on the pieces' t0, no fallback."""
    n, tr = T["n"], T["tr"]
    idx = jnp.arange(tr.shape[0])
    front = _rule("t0") == "front"
    if front:
        rt = T["pars"][:, T0]
        t0 = rt[0]
    else:
        rt = jax.vmap(lambda i: lh_reference_time(pt_piece(T, i), K))(idx)
        t0 = rt[0]
        t0 = jnp.where(t0 < tr[0, 0], rt[n - 1], t0)
        t0 = jnp.where(t0 > tr[n - 1, 1], _g(0.5 * (tr[0, 0] + tr[n - 1, 1])), t0)

    def cond(c):
        t, idx, old, k = c
        return (idx != old) & (k < 10)

    def body(c):
        t, idx, old, k = c
        t = rt[idx]
        return t, pt_nearest(T, t), idx, k + 1

    t0, ix, _, _ = jax.lax.while_loop(cond, body, (t0, pt_nearest(T, t0), jnp.asarray(-1, I32), jnp.asarray(0, I32)))
    if front:
        return t0
    inr = (t0 >= tr[ix, 0]) & (t0 < tr[ix, 1])
    d0, d1 = jnp.abs(rt - tr[:, 0]), jnp.abs(rt - tr[:, 1])
    dt = jnp.where((rt >= tr[:, 0]) & (rt < tr[:, 1]), 0.0, jnp.where(d1 < d0, d1, d0))     # TimeRange::minTimeTo
    dt = jnp.where((idx < n) & (dt < DBL_MAX), dt, jnp.inf)        # strict dt < mindt from DBL_MAX: NaN never wins
    j = jnp.argmin(dt)
    return jnp.where(~inr & (dt[j] < jnp.inf), rt[j], t0)


def good_fit(Z, X, K, seedP, maps, usable):
    """LoopHelixFit::goodFit."""
    T = Z["T"]
    r = pt_range(T)
    t0 = z_time(T, K, jnp.zeros((), F64), _g(0.5 * (r[0] + r[1])))
    seg = pt_piece(T, pt_nearest(T, t0))
    ok = (_g(jnp.copysign(1.0, seg["pars"][RAD]) * jnp.copysign(1.0, seedP["pars"][RAD])) > 0) & (
        _g(jnp.copysign(1.0, seg["pars"][LAM]) * jnp.copysign(1.0, seedP["pars"][LAM])) > 0)
    hp = jax.vmap(lambda t: pt_position3(T, K, t))(Z["hs"]["ca"]["partCA"][:, 3])
    indet = (jax.vmap(rho)(hp) < 900.0) & (jnp.abs(hp[:, 2]) < 1800)
    act = X["H"]["valid"] & (Z["hs"]["state"] > INACTIVE)
    ok = ok & ~jnp.any(act & ~indet)
    dt = _dv(r[1] - r[0], 100.0 - 1.0)
    pts = jax.vmap(lambda i: pt_position3(T, K, r[0] + _g(i.astype(F64) * dt)))(jnp.arange(100))
    ok = ok & jnp.all(jax.vmap(lambda p: in_range(maps, p))(pts))
    return usable & ok


def _seed(X, S, maps):
    """LoopHelixFit::goodHelix, the fit's field, charge and seed trajectory (makeSeedTraj)."""
    sd = X["seed"]
    rc, fc = _f(sd["rcent"]), _f(sd["fcent"])
    cxf, cyf = _g(rc * jnp.cos(fc)), _g(rc * jnp.sin(fc))
    zmid = jnp.where(sd["nhit"] > 0, _g(0.5 * (sd["zmin"] + sd["zmax"])), 0.0)
    r32, l32 = _f(sd["radius"]), _f(sd["lambda"])
    hp = jnp.sqrt(_g(r32 * r32) + _g(l32 * l32))
    bzu, e1 = field_vect(maps, jnp.stack([_d(cxf), _d(cyf), zmid]))
    good = ((sd["status"] & FIT_FLAG["HelixOK"]) == FIT_FLAG["HelixOK"]) & (r32 != 0) & (l32 != 0)
    good = good & ~(jnp.abs(_m(_d(hp), bzu[2], 3. / 10.)) < S["minp"])
    cen = jnp.stack([_d(cxf), _d(cyf), zmid])
    rr = rho(cen)
    ph = jnp.arctan2(cen[1], cen[0])
    cen = jnp.where(rr > 700.0, jnp.stack([_g(700.0 * jnp.cos(ph)), _g(700.0 * jnp.sin(ph)), zmid]), cen)
    bnom, e2 = field_vect(maps, cen)
    dzdt = 1.0 if S["fdir"] == "downstream" else -1.0
    q = jnp.copysign(-1.0, _m(-sd["helicity"].astype(F64), bnom[2], dzdt))
    fitpart = jnp.where(q * -1.0 >= 0, 11, -11).astype(I32)
    psign = jnp.copysign(1.0, _g(-q * bnom[2]))
    pars = jnp.stack([_g(_d(r32) * psign), _d(l32), _d(cxf), _d(cyf), _d(_f(sd["fz0"])) + _g(psign * M_PI_2),
                      _d(sd["t0"])])
    cov = jnp.diag(jnp.asarray(S["seed_err2"], F64))
    P = piece(pars, cov, bnom, jnp.stack([sd["tmin"], sd["tmax"]]))
    err = jnp.where(e1 | e2, ERR_LASTPLANE, 0).astype(I32)
    return good, P, {"mass": jnp.asarray(ELECTRON_MASS, F64), "charge": q}, fitpart, err


def _wire_end(H, end, axis):
    mid, d = (H["wmid"], H["wdir"]) if axis == "wire" else (H["smid"], H["sdir"])
    return jnp.where(end == 0, mid + scale(d, H["hlen"]), mid - scale(d, H["hlen"]))


def _hit_line(H, R):
    sprop = _g(2 * half_prop_v(R, _g(1000.0 * _d(H["edep"])), H["sid"]))
    return sensor_line(_wire_end(H, H["eend"], "wire"), _wire_end(H, 1 - H["eend"], "wire"), _d(H["etime"]), sprop)


def _init(X, S, R, D, SM, maps):
    """Construction up to the fit: straw hits and crossings on the seed, the calo hit, the Track constructor
    (detector range, domains, seed conversion, effects) -> (Z, K, seed piece, flags)."""
    H, C = X["H"], X["C"]
    good, seedP, K, fitpart, err = _seed(X, S, maps)
    T1 = _single(seedP)

    def mk(Hh):
        L = _hit_line(Hh, R)
        ht = _d(Hh["time"])
        hpos = line_position3(L, ht)
        ppos = lh_position3(seedP, K, ht)
        vz = lh_velocity(seedP, K, ht)[2]
        pt = jnp.where(vz != 0, ht + _dv(hpos[2] - ppos[2], jnp.where(vz != 0, vz, 1.0)), ht)
        d, P = piecewise_ca(T1, K, L, (pt, ht), KKFIT["tprec"])
        sl = sensor_line(_wire_end(Hh, 0, "straw"), _wire_end(Hh, 1, "straw"), d["partCA"][3], C_LIGHT)
        dx, Px = piecewise_ca(T1, K, sl, _hint(d), KKFIT["tprec"])
        toff = _dv(SM["wrad"], lh_speed(Px, K))
        return L, d, P, sl, dx, Px, toff

    L, d, P, sl, dx, Px, toff = jax.vmap(mk)(H)
    valid = H["valid"]
    st = jnp.where(ca_usable(d), NULL, UNUSABLE).astype(I32)
    ngood = jnp.sum(valid & (st > UNUSABLE))
    z6, z66 = jnp.zeros((NH, 6), F64), jnp.zeros((NH, 6, 6), F64)
    hs = {"ca": d, "cak": P, "state": st, "algo": jnp.zeros(NH, I32), "frozen": jnp.zeros(NH, bool),
          "flag": jnp.zeros(NH, I32), "quality": jnp.full((NH, 4), -1.0, F64), "dvar": jnp.zeros(NH, F64),
          "R3": jax.vmap(lambda _: jax.tree.map(lambda a, b, c: jnp.stack([a, b, c]), _resid0(), _resid0(), _resid0()))(
              jnp.arange(NH)), "wvec": z6, "wmat": z66}
    X = {**X, "H": {**H, "wline": L}}
    zf = jnp.zeros(NH, F64)
    xs = {"ca": dx, "cak": Px, "toff": toff, "active_": jnp.zeros(NH, bool), "varscale": jnp.ones(NH, F64),
          "nsig": jnp.full(NH, -1.0, F64), "wall": zf, "gas": zf, "wire": zf, "pcalc": jnp.zeros(NH, I32),
          "rangepath": jnp.zeros(NH, bool), "fvec": z6, "fmat": z66, "nwv": z6, "nwm": z66, "sline": sl}
    # the calo hit (makeCaloHit) on the seed
    ax = sensor_line(C["sipm"], C["ff"], C["mtime"], KKFIT["calo_speed"])
    pmid = line_position3(ax, line_mid_time(ax))
    zt = z_time(T1, K, pmid[2], pt_range(T1)[1])
    dc, Pc = piecewise_ca(T1, K, ax, (zt, ax["mtime"]), KKFIT["tprec"])
    dz = dc["sensCA"][2] - line_position3(ax, ax["mtime"])[2]
    cok = C["valid"] & ca_usable(dc) & (jnp.abs(dc["doca"]) < KKFIT["max_calo_doca"]) & (
        jnp.abs(dc["sensCA"][3] - dc["partCA"][3]) < KKFIT["max_calo_dt"]) & (
        dz > -ax["length"] - KKFIT["max_calo_doca"]) & (dz < KKFIT["max_calo_doca"])
    C = {**C, "valid": cok, "axis": ax, "tvar": KKFIT["calo_timeres"] * KKFIT["calo_timeres"],
         "wvar": KKFIT["calo_posres"] * KKFIT["calo_posres"]}
    X = {**X, "C": C}
    cs = {"ca": dc, "cak": Pc, "r": _resid0(), "wvec": jnp.zeros(6, F64), "wmat": jnp.zeros((6, 6), F64)}
    # seed range over the hits, the calo hit and the crossings
    big = jnp.asarray(DBL_MAX, F64)
    th, tx = d["partCA"][:, 3], dx["partCA"][:, 3] + toff
    tmin = jnp.minimum(jnp.min(jnp.where(valid, jnp.minimum(th, tx), big)), jnp.where(cok, dc["partCA"][3], big))
    tmax = jnp.maximum(jnp.max(jnp.where(valid, jnp.maximum(th, tx), -big)), jnp.where(cok, dc["partCA"][3], -big))
    seedP = {**seedP, "tr": jnp.stack([tmin, tmax])}
    # Track constructor: detector range of the active hits and crossings
    ah = valid & (st > INACTIVE)
    ax_ = valid & ah
    dmin = jnp.min(jnp.where(ah, th, big))
    dmax = jnp.max(jnp.where(ah, th, -big))
    dmin = jnp.minimum(dmin, jnp.min(jnp.where(ax_, tx, big)))
    dmax = jnp.maximum(dmax, jnp.max(jnp.where(ax_, tx, -big)))
    nodet = ~(dmax > dmin)
    mid = _g(0.5 * (dmin + dmax))
    sp = lh_position3(seedP, K, mid)
    nonfin = ~jnp.isfinite(lh_momentum(seedP, K)) | ~jnp.all(jnp.isfinite(sp))
    # createDomains on the seed, then the fit trajectory (convertSeed)
    c0 = _meta(S, 0)
    Ts = _single(seedP)
    use0 = in_range(maps, lh_position3(seedP, K, dmin))
    rit, e3 = range_in_tolerance(maps, seedP, K, dmin, c0["tol"])
    trange = jnp.maximum(rit, c0["mindtstep"])
    zND = jnp.zeros(ND, F64)
    dom = {"b": zND, "e": zND, "bnom": jnp.zeros((ND, 3), F64), "nd": jnp.asarray(0, I32), "first": jnp.asarray(0, I32),
           "last": jnp.asarray(0, I32), "dw_on": jnp.zeros(ND, bool), "dw_prev": jnp.zeros(ND, I32),
           "dw_next": jnp.zeros(ND, I32), "dpfwd": jnp.zeros((ND, 6), F64), "pwv": jnp.zeros((ND, 6), F64),
           "pwm": jnp.zeros((ND, 6, 6), F64), "nwv": jnp.zeros((ND, 6), F64), "nwm": jnp.zeros((ND, 6, 6), F64)}

    def dcond(c):
        dom, t, ok, er, go = c
        return go & ok & (dom["nd"] < ND)

    def dbody(c):
        dom, t, ok, er, go = c
        okd, b, e, bnom, e4 = create_domain(maps, Ts, K, t, big, True, False, c0["tol"], c0["mindtstep"])
        i = dom["nd"]
        dom2 = {**dom, "b": dom["b"].at[i].set(b), "e": dom["e"].at[i].set(e), "bnom": dom["bnom"].at[i].set(bnom),
                "nd": i + 1}
        dom2 = _w(okd, dom2, dom)
        tr = e - b
        return dom2, e, ok & okd, er | e4, e < dmax + _g(0.5 * tr)

    dom, _, dok, e5, dgo = jax.lax.while_loop(dcond, dbody, (dom, dmin - _g(0.5 * trange), use0, jnp.asarray(0, I32),
                                                              jnp.asarray(True)))
    ovd = dok & dgo & (dom["nd"] >= ND)
    nd = dom["nd"]
    son = jnp.arange(ND) < nd
    dom = {**dom, "last": jnp.maximum(nd - 1, 0).astype(I32), "dw_on": son & (jnp.arange(ND) > 0),
           "dw_prev": jnp.maximum(jnp.arange(ND) - 1, 0).astype(I32), "dw_next": jnp.arange(ND, dtype=I32)}
    mids = _g(0.5 * (dom["b"] + dom["e"]))
    spos = jax.vmap(lambda t: lh_position3(seedP, K, t))(mids)
    sinr = jax.vmap(lambda p: in_range(maps, p))(spos)
    sbf, e6 = jax.vmap(lambda p: field_vect(maps, p))(spos)
    conv_ok = jnp.all(sinr | ~son)
    pcs = jax.vmap(lambda t, b: lh_set_bnom(seedP, K, t, b))(mids, sbf)
    pcs = {**pcs, "tr": jnp.stack([dom["b"], dom["e"]], axis=1)}
    T = {k: jnp.zeros((NP,) + pcs[k].shape[1:], F64).at[:ND].set(pcs[k]) for k in ("pars", "cov", "bnom", "g2l", "l2g",
                                                                                     "tr")}
    T = {**T, "n": nd}
    # createEffects: straw hits, the calo hit, crossings (each updates its reference on the fit trajectory), walls
    Z = {"hs": hs, "xs": xs, "cs": cs, "dom": dom, "T": T, "err": err | e3 | e5 | jnp.where(jnp.any(son & sinr & e6),
                                                                                           ERR_LASTPLANE, 0)}
    hs2 = jax.vmap(lambda h, Hh: hit_update_reference(h, Hh, T, K))(hs, X["H"])
    hs2 = _w(valid, hs2, hs)
    cs2 = _w(cok, calo_update_reference(cs, C, T, K), cs)
    xs2 = jax.vmap(lambda x, hc: xing_update_reference(x, hc, T, K))(xs, hs2["ca"])
    xs2 = _w(valid, xs2, xs)
    dpf = jax.vmap(lambda s: _dw_ref(dom, s, T, K))(jnp.arange(ND))
    dom = {**dom, "dpfwd": jnp.where(dom["dw_on"][:, None], dpf, 0.0)}
    ids = jnp.concatenate([jnp.where(valid, jnp.arange(NH), -1), jnp.where(cok, NH, -1)[None],
                           jnp.where(valid, NH + 1 + jnp.arange(NH), -1),
                           jnp.where(dom["dw_on"], 2 * NH + 1 + jnp.arange(ND), -1)]).astype(I32)
    keep = ids >= 0
    order = jnp.argsort(~keep, stable=True)
    perm = ids[order]
    Z = {**Z, "hs": hs2, "cs": cs2, "xs": xs2, "dom": dom, "perm": perm, "ne": jnp.sum(keep).astype(I32)}
    start = good & (ngood >= KKFIT["min_nsh"]) & ~nodet & ~nonfin & dok & conv_ok & ~ovd
    throw = good & (ngood >= KKFIT["min_nsh"]) & ~nodet & nonfin
    Z = {**Z, "err": Z["err"] | jnp.where(throw, 0, 0).astype(I32)}
    return Z, X, K, seedP, fitpart, start, ovd


def fit_one(X, S, R, D, SM, maps):
    """One lane: LoopHelixFit::fitTrack + createSeed -> (KalSeed arrays, ok, overflow, err)."""
    with jax.named_scope("kk_init"):
        Z, X, K, seedP, fitpart, start, ovd = _init(X, S, R, D, SM, maps)
    nfit, nall = S["nfit"], S["nmeta"]

    def cond(c):
        return ~c["done"]

    def body(c):
        Z, mi, it = c["Z"], c["mi"], c["it"]
        cfg = _meta(S, mi)
        Z, st, chi, ndof, fail, ovf = iterate(Z, X, K, cfg, it, c["prev"], S, R, D, SM, maps)
        usable = (st == CONVERGED) | (st == UNCONVERGED)
        more = (st == UNCONVERGED) & (it < cfg["maxniter"])
        nmi = jnp.where(more, mi, mi + 1)
        nit = jnp.where(more, it + 1, 0)
        boundary = usable & ~more & (nmi == nfit) & (nall > nfit)
        endall = usable & ~more & (nmi >= nall)

        def ext(Z):
            g = good_fit(Z, X, K, seedP, maps, jnp.asarray(True))
            ce = _meta(S, nfit)
            r = pt_range(Z["T"])
            Z2, ok, _, fl, er, ov = extend_domains(Z, r[0], r[1], ce, K, maps)
            Z2 = {**Z2, "err": Z2["err"] | er}
            return _w(g, Z2, Z), g, g & ok & ~fl, ov & g

        z = jnp.zeros((), bool)
        Z, gb, okb, ovb = jax.lax.cond(boundary, ext, lambda Z: (Z, jnp.asarray(True), jnp.asarray(True), z), Z)
        done = ~usable | fail | (ovf != 0) | endall | (boundary & ~okb) | (c["n"] >= NIT * 16)
        res = usable & ~fail & (ovf == 0) & ~(boundary & ~okb)
        return {"Z": Z, "mi": nmi.astype(I32), "it": nit.astype(I32), "done": done, "ok": res, "st": st,
                "chi": chi, "ndof": ndof, "prev": (chi, ndof),
                "ovf": (c["ovf"] | ovf | jnp.where(ovb, OVF_DOMAINS, 0)).astype(I32),
                "loopcap": c["n"] + 1 >= NIT * 16, "n": c["n"] + 1}

    c0 = {"Z": Z, "mi": jnp.asarray(0, I32), "it": jnp.asarray(0, I32), "done": ~start, "ok": jnp.asarray(False),
          "st": jnp.asarray(UNFIT, I32), "chi": jnp.zeros((), F64), "ndof": jnp.asarray(-6, I32),
          "prev": (jnp.zeros((), F64), jnp.asarray(-6, I32)), "ovf": jnp.where(ovd, OVF_DOMAINS, 0).astype(I32),
          "loopcap": jnp.asarray(False),
          "n": jnp.asarray(0, I32)}
    c = jax.lax.while_loop(cond, body, c0)
    Z = c["Z"]
    ok = start & c["ok"] & good_fit(Z, X, K, seedP, maps, c["ok"])
    out = create_seed(Z, X, K, S, R, D, SM, c["st"], c["chi"], c["ndof"], fitpart)
    ovf = c["ovf"] | jnp.where(X["nh"] > NH, OVF_HITS, 0)
    err = Z["err"] | jnp.where(c["loopcap"], ERR_LOOP, 0)
    return out, ok, ovf.astype(I32), err.astype(I32)


# ---------------------------------------------------------------------------------- 17. KKFit::createSeed
def _fdot(a, b):
    return (_g(a[0] * b[0]) + _g(a[1] * b[1])) + _g(a[2] * b[2])


def _fcross(a, b):
    return jnp.stack([_g(a[1] * b[2]) - _g(b[1] * a[2]), _g(a[2] * b[0]) - _g(b[2] * a[0]),
                      _g(a[0] * b[1]) - _g(b[0] * a[1])])


def _wire_phi(ppoca, mid, d):
    """atan2f of the perpendicular offset around a line WRT z, signed radially outwards (float)."""
    zdir = jnp.array([0.0, 0.0, 1.0], F32)
    delta = ppoca - mid
    dw = _fdot(delta, d)
    cperp = delta - _g(dw * d)
    raddir = _fcross(d, zdir)
    raddir = jnp.where(_fdot(raddir, mid) < 0.0, _g(np.float32(-1.0) * raddir), raddir)
    return jnp.arctan2(_fdot(cperp, raddir), _fdot(cperp, zdir)), cperp


SEED_BITS = {"kalmanOK": 1 << 5, "seedOK": 1 << 4, "FitOK": 1 << 15, "kalmanConverged": 1 << 12, "MatCorr": 1 << 13,
             "BFCorr": 1 << 14, "ExtrapFailed": 1 << 28, "RangedOut": 1 << 29}


def create_seed(Z, X, K, S, R, D, SM, st, chi, ndof, fitpart):
    """KKFit::createSeed (SaveTrajectory T0) for the final fit -> the KalSeed fields (kalart.decode_kalseeds layout)."""
    H, C, T = X["H"], X["C"], Z["T"]
    usable = (st == CONVERGED) | (st == UNCONVERGED)
    fl = X["seed"]["status"].astype(I64) | FIT_FLAG["KKLoopHelix"]
    ok3 = SEED_BITS["kalmanOK"] | SEED_BITS["seedOK"] | SEED_BITS["FitOK"]
    fl = jnp.where(usable, fl | ok3, fl & ~ok3)
    fl = jnp.where(st == CONVERGED, fl | SEED_BITS["kalmanConverged"], fl)
    fl = fl | SEED_BITS["MatCorr"] | SEED_BITS["BFCorr"]
    if _rule("clear_extrap_flags"):        # Offline v13_52_00: the fit's own flags (no extrapolation here)
        fl = fl & ~(SEED_BITS["ExtrapFailed"] | SEED_BITS["RangedOut"])
    t0v = _pt_t0(T, K)
    t0p = pt_piece(T, pt_nearest(T, t0v))
    maxgap, avggap = _gaps(T, K)
    prob = jnp.where((ndof > 0) & (chi > 0.0), tmath_prob(jnp.where(chi > 0, chi, 1.0), jnp.maximum(ndof, 1)), -1.0)
    ks = {"particle": fitpart, "status": fl, "chisq": _f(chi), "ndof": ndof, "fitcon": _f(prob), "maxgap": _f(maxgap),
          "avggap": _f(avggap)}
    hs = Z["hs"]
    act = hs["state"] > INACTIVE
    upv, upm, _ = unbiased_params(hs["cak"], hs["wvec"], hs["wmat"], H["valid"] & act)

    def one(h, Hh, uv, um):
        ut = {**h["cak"], "pars": uv, "cov": um}
        u = find_tca(ca_init(), ut, K, Hh["wline"], _hint(h["ca"]), KKFIT["tprec"])
        r = h["ca"]
        ures = [resid_eval(jax.tree.map(lambda a: a[i], h["R3"]), h["cak"]["pars"], uv, um)[0] for i in range(3)]
        dinfo = drift_of(R, D, r, h["cak"])
        endsign = _g(2.0 * (Hh["eend"].astype(F64) - 0.5))
        a = h["state"] > INACTIVE
        flag = Hh["flag"].astype(I64) | (1 << 22) | jnp.where(a, 1 << 16, 0)
        kf = (h["flag"].astype(I64) | jnp.where(ures[1]["active"], 1 << 21, 0) | jnp.where(ures[0]["active"], 1 << 22, 0)
              | jnp.where(ures[2]["active"], 1 << 23, 0))
        cpos = _d(center_pos(Hh))
        rupos = _g(-endsign * dot3(r["sdir"], r["sensCA"][:3] - cpos))
        uupos = _g(-endsign * dot3(u["sdir"], u["sensCA"][:3] - cpos))
        ppoca = _f(u["partCA"][:3])
        uwphi, _ = _wire_phi(ppoca, _f(Hh["wmid"]), _f(Hh["wdir"]))
        usphi, cperp = _wire_phi(ppoca, _f(Hh["smid"]), _f(Hh["sdir"]))
        es32 = _f(endsign)
        v = {"index": Hh["index"].astype(I64), "sid": Hh["sid"].astype(I64), "eend": Hh["eend"].astype(I64),
             "flag": flag, "kkshflag": kf, "ambig": h["state"].astype(I64), "algo": h["algo"].astype(I64),
             "frozen": h["frozen"].astype(I64), "bkgqual": _f(h["quality"][0]), "signqual": _f(h["quality"][1]),
             "driftqual": _f(h["quality"][2]), "chi2qual": _f(h["quality"][3]), "ptoca": _f(r["partCA"][3]),
             "stoca": _f(r["sensCA"][3]), "rdoca": _f(r["doca"]) * es32, "rdocavar": _f(r["docavar"]),
             "rdt": _f(r["sensCA"][3] - r["partCA"][3]), "rtocavar": _f(r["tocavar"]), "udoca": _f(u["doca"]) * es32,
             "udocavar": _f(u["docavar"]), "udt": _f(u["sensCA"][3] - u["partCA"][3]), "utocavar": _f(u["tocavar"]),
             "rupos": _f(rupos), "uupos": _f(uupos), "rdrift": _f(dinfo["rdrift"]), "cdrift": _f(dinfo["cdrift"]),
             "sderr": _f(dinfo["sderr"]), "uderr": _f(dinfo["uderr"]), "dvel": _f(dinfo["dvel"]),
             "lang": _f(dinfo["lang"]), "ustrawdist": jnp.sqrt(_fdot(cperp, cperp)), "ustrawphi": usphi,
             "uwirephi": uwphi, "wdot": _f(dot3(u["pdir"], Hh["wdir"])), "upoca": ppoca}
        for nm, rr in (("ut", ures[0]), ("ud", ures[1]), ("ul", ures[2])):
            v[nm + "resid"], v[nm + "residmvar"], v[nm + "residpvar"] = _f(rr["value"]), _f(rr["mvar"]), _f(rr["pvar"])
        for i, nm in enumerate(("rt", "rd", "rl")):
            v[nm + "resid"] = _f(h["R3"]["value"][i])
            v[nm + "residmvar"] = _f(h["R3"]["mvar"][i])
            v[nm + "residpvar"] = _f(h["R3"]["pvar"][i])
        return v

    ks["hits"] = jax.vmap(one)(hs, H, upv, upm)
    ks["hitmask"] = H["valid"]
    # the calo hit
    cs = Z["cs"]
    ca = cs["ca"]
    clen = _f(C["bfz"] - ca["sensCA"][2])
    trklen = _f(_dv(_d(clen), lh_direction(cs["cak"], K, ca["partCA"][3])[2]))
    cact = cs["r"]["active"]
    uv, um, _ = unbiased_params(jax.tree.map(lambda a: a[None], cs["cak"]), cs["wvec"][None], cs["wmat"][None], cact[None])
    ut = {**cs["cak"], "pars": uv[0], "cov": um[0]}
    uc = find_tca(ca_init(), ut, K, C["axis"], _hint(ca), KKFIT["tprec"])
    tres, _ = resid_eval(cs["r"], cs["cak"]["pars"], uv[0], um[0])
    ks["chit"] = {"present": C["valid"], "cluster": C["icl"], "flag": jnp.where(cact, (1 << 16) | (1 << 17), 0).astype(I64), "cdepth": clen,
                  "trkdepth": trklen, "rdoca": _f(ca["doca"]), "rptoca": _f(ca["partCA"][3]),
                  "rtocavar": _f(ca["tocavar"]), "rdt": _f(ca["sensCA"][3] - ca["partCA"][3]), "udoca": _f(uc["doca"]),
                  "uptoca": _f(uc["partCA"][3]), "utocavar": _f(uc["tocavar"]),
                  "udt": _f(uc["sensCA"][3] - uc["partCA"][3]), "tresid": _f(tres["value"]),
                  "tresidmvar": _f(tres["mvar"]), "tresidpvar": _f(tres["pvar"]), "cpos": _f(ca["sensCA"][:3]),
                  "tmom": _f(lh_momentum3(cs["cak"], K, ca["partCA"][3]))}
    # the straw crossings
    xs = Z["xs"]

    def xone(x, Hh, hstate):
        d = x["ca"]
        hact = hstate > INACTIVE
        f2 = (jnp.where(Hh["dead"], 1 << 4, 0) | jnp.where(x["active_"] | hact, 1, 0) | 2 | jnp.where(hact, 4, 0)
              | jnp.where((hstate == LEFT) | (hstate == RIGHT), 8, 0))
        dm, _, _ = xing_material(x, K, S["mats"])
        pc, wall, gas, wire, _ = path_lengths(SM, d["doca"], d["docavar"], dot3(d["pdir"], d["sdir"]), x["nsig"])
        phi_, _ = _wire_phi(_f(d["partCA"][:3]), _f(d["sensCA"][:3]), _f(d["sdir"]))
        return {"sid": Hh["sid"].astype(I64), "flag": f2.astype(I64), "pcalc": pc.astype(I64), "poca": _f(d["sensCA"][:3]),
                "doca": _f(d["doca"]), "docavar": _f(d["docavar"]), "toca": _f(d["partCA"][3]),
                "dirdot": _f(dot3(d["pdir"], d["sdir"])), "gaspath": _f(gas), "wallpath": _f(wall), "wirepath": _f(wire),
                "radlen": _f(xing_radfrac(x, S["mats"])), "dmom": _f(dm), "phi": phi_}

    ks["straws"] = jax.vmap(xone)(xs, H, hs["state"])
    st6, cov = lh_state_estimate(t0p, K, t0v)
    il = np.array([(i, j) for i in range(6) for j in range(i + 1)])
    ks["segments"] = {"tmin": t0p["tr"][0], "tmax": t0p["tr"][1], "bnom": t0p["bnom"], "state": st6, "time": t0v,
                      "mass": K["mass"], "charge": K["charge"], "cov": cov[il[:, 0], il[:, 1]]}
    return ks


# ------------------------------------------------------------------------------------- inputs and the driver
def load_straw_geometry(path, tree="kfgeom"):
    """The aligned straw axes and StrawProperties of a StrawHitTableDumper conditions dump: (axes {sid: (smid, sdir)},
    props)."""
    import uproot
    a = uproot.open(path)[f"{tree}/conditions"].arrays(library="np")
    g = {k: np.asarray(v[0]) for k, v in a.items()}
    axes = {}
    for i, sid in enumerate(g["sid"].astype(np.int64)):
        axes[int(sid)] = ((float(g["smidx"][i]), float(g["smidy"][i]), float(g["smidz"][i])),
                          (float(g["sdirx"][i]), float(g["sdiry"][i]), float(g["sdirz"][i])))
    props = {k: float(g[k]) for k in ("strawOuterRadius", "strawInnerRadius", "strawWallThickness", "wireRadius")}
    return {"axes": axes, "props": props}


def straw_table(cond, geom):
    """Per StrawId (index = sid): wire mid / direction and half length (device conditions), straw mid / direction
    (kfgeom), dead flag."""
    from trkfastsim.reco.hitreco import unique_straw
    n = 1 << 16
    t = {k: np.zeros((n, 3)) for k in ("wmid", "wdir", "smid", "sdir")}
    t["hlen"] = np.zeros(n)
    t["dead"] = np.zeros(n, bool)
    st = cond["straw"]
    for sid, (sm, sd) in geom["axes"].items():
        u = int(unique_straw(np.array([sid], np.int64))[0])
        t["wmid"][sid] = (float(st["midx"][u]), float(st["midy"][u]), float(st["midz"][u]))
        t["wdir"][sid] = (float(st["dirx"][u]), float(st["diry"][u]), float(st["dirz"][u]))
        t["smid"][sid], t["sdir"][sid] = sm, sd
        t["hlen"][sid] = float(st["hlen"][u])
        t["dead"][sid] = bool(st["dead"][u])
    return t


def back_face_z(calo, disk):
    """mu2eToTracker(backFaceCenter).z of a calo disk."""
    oz = float(calo["origin"][disk][2])
    bf = (oz + float(calo["disp"])) + 2.0 * (KKFIT["crystal_z"] / 2.0)
    return (oz + (bf - oz)) - DETECTOR_ORIGIN[2]


def straw_hit_indices(hits):
    if len(hits["time"]) and int(hits["mask_level"][0]) == STRAW_LEVEL:
        return list(range(len(hits["time"])))
    out = []
    for k in range(len(hits["time"])):
        out.extend(int(x) for x in hits["pind"][k][: int(hits["ncombo"][k])])
    return out


def host_lane(ev, seedcol, h, straws, calo):
    """One lane from a dumped event (stored TrigMakeSH hits `sh`, the helix seed h, the calo clusters `cc`)."""
    hits = h["hits"]
    idx = straw_hit_indices(hits)
    sh = ev["sh"]
    n = len(idx)
    ii = np.array(idx[:NH] + [0] * (NH - min(n, NH)), np.int64)
    valid = np.arange(NH) < min(n, NH)
    if n and np.any(sh["mask_level"][np.array(idx)] != STRAW_LEVEL):
        raise ValueError("KKFit: ComboHit error")
    sid = sh["sid"][ii].astype(np.int64)
    eend = sh["eend"][ii].astype(np.int32)
    H = {"valid": valid, "sid": sid, "index": ii, "eend": eend,
         "etime": np.asarray(sh["etime"])[ii, eend].astype(np.float32), "edep": sh["edep"][ii].astype(np.float32),
         "time": sh["time"][ii].astype(np.float32), "dtime": sh["dtime"][ii].astype(np.float32),
         "timevar": sh["timevar"][ii].astype(np.float32), "wdist": sh["wdist"][ii].astype(np.float32),
         "udir": np.asarray(sh["udir"])[ii, :2].astype(np.float32), "pos": np.asarray(sh["pos"])[ii, :3].astype(np.float32),
         "flag": sh["flag"][ii].astype(np.int64)}
    for k in ("wmid", "wdir", "smid", "sdir", "hlen", "dead"):
        H[k] = straws[k][sid]
    z = np.asarray(hits["pos"])[:, 2].astype(np.float64) if len(hits["time"]) else np.zeros(0)
    t = np.asarray(hits["time"]).astype(np.float64)
    seed = {"radius": np.float32(h["radius"]), "lambda": np.float32(h["lambda"]), "fz0": np.float32(h["fz0"]),
            "rcent": np.float32(h["rcent"]), "fcent": np.float32(h["fcent"]), "t0": np.float64(h["t0"]),
            "helicity": np.int32(h["helicity"]), "status": np.int64(h["status"]), "nhit": np.int32(len(t)),
            "zmin": z.min() if len(z) else 0.0, "zmax": z.max() if len(z) else 0.0,
            "tmin": t.min() if len(t) else 0.0, "tmax": t.max() if len(t) else 0.0}
    pid, key = h["tc"]
    icl = int(ev["tc"][seedcol][key]["calo"]) if key >= 0 else -1
    cc = ev["cc"]
    C = {"valid": np.bool_(icl >= 0), "icl": np.int32(icl), "sipm": np.zeros(3), "ff": np.zeros(3),
         "mtime": np.float64(0.0), "bfz": np.float64(0.0)}
    if icl >= 0:
        d = int(cc["disk"][icl])
        org = calo["origin"][d]
        l = (float(cc["cog_x"][icl]) + 0.0, float(cc["cog_y"][icl]) + 0.0, float(cc["cog_z"][icl]) + float(calo["disp"]))
        g = (float(org[0]) + l[0], float(org[1]) + l[1], float(org[2]) + l[2])
        ff = (g[0] - DETECTOR_ORIGIN[0], g[1] - DETECTOR_ORIGIN[1], g[2] - DETECTOR_ORIGIN[2])
        C.update(sipm=np.array([ff[0] + 0.0, ff[1] + 0.0, ff[2] + KKFIT["crystal_z"]]), ff=np.array(ff),
                 mtime=np.float64(float(np.float32(cc["time"][icl])) + KKFIT["calo_dt"]), bfz=np.float64(back_face_z(calo, d)))
    return {"seed": seed, "H": H, "C": C, "nh": np.int32(n)}


def stack_lanes(lanes):
    return jax.tree.map(lambda *a: np.stack(a), *lanes)


def _u32(a):
    """A float64 host array as uint32 bit pairs (passes through a float32-mode jit unchanged)."""
    a = np.ascontiguousarray(np.asarray(a, np.float64))
    return a.view(np.uint32).reshape(a.shape + (2,))


def _f64(u):
    return jax.lax.bitcast_convert_type(u, F64)


class Fitter:
    """The device LoopHelixFit of one instance. Fitter(menu_cfg, label, tabs) with tabs = Fitter.tables(...) (shared
    by the instances). kinkal_release selects the reference the fit reproduces (KINKAL_RELEASES, all its rules
    together): "v3.10.0" (default), Offline v13_52_00 (SimJob MDC2025bj) with KinKal v3.10.0; "v3.9.0", Offline
    v13_41_01 with KinKal v3.9.0 (its radiative loss, zTime, t0, zref and seed flags), for menus of the replays made
    with that release. fit(lanes) on host lanes,
    or traced(lanes, args) inside a jitted caller (args = self.args(), device arrays to pass as jit arguments) ->
    (KalSeed arrays, ok, overflow, err) per lane. The float64 tables travel as uint32 bit pairs, so the fit is the
    same in either precision of the chain."""

    @staticmethod
    def tables(menu_cfg, maps_dir, kfgeom_path, cond, calo_geo, bz_origin):
        geom = load_straw_geometry(kfgeom_path)
        return {"maps": load_field(maps_dir), "geom": geom, "straws": straw_table(cond, geom), "calo": calo_geo,
                "bz0": bz_origin}

    def __init__(self, menu_cfg, label, tabs, data_dir=None, kinkal_release=KINKAL_RELEASE):
        data_dir = data_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        self.label = label
        self.S = settings(menu_cfg, label, data_dir, kinkal_release=kinkal_release)
        self.D, self.SM = geometry(tabs["geom"]["props"], tabs["bz0"], self.S)
        self.R = self.S["response"]
        self.boxes = [b for b, _ in tabs["maps"]]
        self.tabs = tabs
        self._args = None
        self._fn = jax.jit(self._host_run)

    def args(self):
        if self._args is None:
            st = self.tabs["straws"]
            calo = self.tabs["calo"]
            self._args = {"B": [jnp.asarray(_u32(B)) for _, B in self.tabs["maps"]],
                          "D": {k: jnp.asarray(_u32(v)) for k, v in self.D.items() if isinstance(v, np.ndarray)},
                          "straws": {**{k: jnp.asarray(_u32(st[k])) for k in ("wmid", "wdir", "smid", "sdir", "hlen")},
                                     "dead": jnp.asarray(st["dead"])},
                          "calo": {"origin": jnp.asarray(_u32(np.asarray(calo["origin"], np.float64))),
                                   "bfz": jnp.asarray(_u32(np.array([back_face_z(calo, 0), back_face_z(calo, 1)]))),
                                   "disp": jnp.asarray(_u32(np.array([float(calo["disp"])])))}}
            if self.R["halfvp_u"] is not None:
                self._args["halfvp_u"] = jnp.asarray(_u32(self.R["halfvp_u"]))
        return self._args

    def _tables(self, args):
        maps = list(zip(self.boxes, [_f64(b) for b in args["B"]]))
        D = {**{k: v for k, v in self.D.items() if not isinstance(v, np.ndarray)},
             **{k: _f64(v) for k, v in args["D"].items()}}
        return maps, D

    def traced(self, lanes, args, n=None):
        """The fits of lanes [N] (the first n when given, else all) inside a caller's trace."""
        N = jax.tree.leaves(lanes)[0].shape[0]
        with strict(lanes["H"]["sid"]), release_rules(self.S["release"]):
            maps, D = self._tables(args)
            R = self.R if self.R["halfvp_u"] is None else {**self.R, "halfvp_u": _f64(args["halfvp_u"])}
            one = lambda X: fit_one(X, self.S, R, D, self.SM, maps)
            spec = jax.eval_shape(one, jax.tree.map(lambda a: a[0], lanes))
            buf = jax.tree.map(lambda s: jnp.zeros((N,) + s.shape, s.dtype), spec)

            def body(i, buf):
                r = one(jax.tree.map(lambda a: a[i], lanes))
                return jax.tree.map(lambda b, a: b.at[i].set(a), buf, r)

            return jax.lax.fori_loop(0, N if n is None else n, body, buf)

    def _host_run(self, lanes, args):
        return self.traced(lanes, args)

    def fit(self, lanes):
        with jax.enable_x64(True):
            return self._fn(jax.tree.map(jnp.asarray, lanes), self.args())


def device_lanes(sh, ph, sd, cl, args, L):
    """Lanes from the device stages, for the helix seeds sd [E, K] (ok, hits [E, K, Lh]: the seed's panel hits in
    order, -1 padded; radius, lambda, fz0, rcent, fcent, t0, helicity, status, calo: the time cluster's calo cluster or
    -1), the straw hits sh [E, Hs] (with eend, dtime: hits.sh_settings(..., kalfit)), the panel hits ph [E, Hp] (time,
    z, pind [E, Hp, 8], ncombo) and the calo clusters cl [E, C] (disk, cog_x, cog_y, time), L lanes at most ->
    (lanes [L], their (event, seed) and count, overflow: more seeds than L). Under exact.strict."""
    E, KS = sd["ok"].shape
    st = {k: _f64(v) for k, v in args["straws"].items() if k != "dead"}
    st["dead"] = args["straws"]["dead"]
    origin, bfz = _f64(args["calo"]["origin"]), _f64(args["calo"]["bfz"])
    okf = sd["ok"].reshape(-1)
    n = jnp.sum(okf).astype(I32)
    src = jnp.nonzero(okf, size=L, fill_value=0)[0].astype(I32)
    ev, sk = src // KS, src % KS
    MAXC = ph["pind"].shape[-1]

    def one(e, k):
        hl = sd["hits"][e, k]
        pv = hl >= 0
        pi = jnp.where(pv, hl, 0)
        pind = ph["pind"][e, pi]                                   # [Lh, MAXC]
        on = (pv[:, None] & (pind >= 0)).reshape(-1)
        idx = pind.reshape(-1)
        pos = jnp.cumsum(on) - 1
        nh = jnp.sum(on).astype(I32)
        slot = jnp.where(on & (pos < NH), pos, NH)
        ii = jnp.zeros(NH + 1, I32).at[slot].set(jnp.where(on, idx, 0).astype(I32))[:NH]
        valid = jnp.arange(NH) < jnp.minimum(nh, NH)
        g = lambda a: a[e][ii]
        sid = g(sh["sid"]).astype(I64)
        eend = g(sh["eend"]).astype(I32)
        H = {"valid": valid, "sid": sid, "index": ii.astype(I64), "eend": eend,
             "etime": jnp.where(eend == 1, g(sh["et1"]), g(sh["et0"])).astype(F32), "edep": g(sh["edep"]).astype(F32),
             "time": g(sh["time"]).astype(F32), "dtime": g(sh["dtime"]).astype(F32),
             "timevar": g(sh["timevar"]).astype(F32), "wdist": g(sh["wdist"]).astype(F32),
             "udir": jnp.stack([g(sh["udx"]), g(sh["udy"])], -1).astype(F32),
             "pos": jnp.stack([g(sh["x"]), g(sh["y"]), g(sh["z"])], -1).astype(F32), "flag": g(sh["flag"]).astype(I64)}
        for key in ("wmid", "wdir", "smid", "sdir", "hlen", "dead"):
            H[key] = st[key][sid]
        pt = jnp.where(pv, _d(ph["time"][e, pi]), jnp.inf)
        pz = jnp.where(pv, _d(ph["z"][e, pi]), jnp.inf)
        npv = jnp.sum(pv)
        seed = {"radius": _f(sd["radius"][e, k]), "lambda": _f(sd["lambda"][e, k]), "fz0": _f(sd["fz0"][e, k]),
                "rcent": _f(sd["rcent"][e, k]), "fcent": _f(sd["fcent"][e, k]), "t0": _d(sd["t0"][e, k]),
                "helicity": sd["helicity"][e, k].astype(I32), "status": sd["status"][e, k].astype(I64),
                "nhit": npv.astype(I32),
                "zmin": jnp.where(npv > 0, jnp.min(pz), 0.0), "zmax": jnp.where(npv > 0, jnp.max(jnp.where(pv, pz, -jnp.inf)), 0.0),
                "tmin": jnp.where(npv > 0, jnp.min(pt), 0.0), "tmax": jnp.where(npv > 0, jnp.max(jnp.where(pv, pt, -jnp.inf)), 0.0)}
        icl = sd["calo"][e, k].astype(I32)
        c = jnp.maximum(icl, 0)
        d = cl["disk"][e, c].astype(I32)
        org = origin[jnp.clip(d, 0, 1)]
        l = jnp.stack([_g(_d(cl["cog_x"][e, c]) + 0.0), _g(_d(cl["cog_y"][e, c]) + 0.0), _g(0.0 + _f64(args["calo"]["disp"])[0])])
        gp = _g(org + l)
        ff = _g(gp - jnp.asarray(DETECTOR_ORIGIN))
        sipm = _g(ff + jnp.array([0.0, 0.0, KKFIT["crystal_z"]]))
        C = {"valid": icl >= 0, "icl": icl, "sipm": sipm, "ff": ff,
             "mtime": _g(_d(_f(cl["time"][e, c])) + KKFIT["calo_dt"]), "bfz": bfz[jnp.clip(d, 0, 1)]}
        return {"seed": seed, "H": H, "C": C, "nh": nh}

    lanes = jax.vmap(one)(ev, sk)
    return lanes, (ev, sk), n, n > L


# ------------------------------------------------------------------------------------------ KalSeedFilter
SHF_ACTIVE = 1 << 16                                  # StrawHitFlag::active
TFF_SEEDOK = SEED_BITS["seedOK"]                      # TrkFitFlag::seedOK (KalSeedFilter's default seedFitFlag)


def filter_settings(m, kinkal_release=KINKAL_RELEASE):
    """KalSeedFilter settings (trigger menus: no momSurface, no stereo / plane counts, the default seedFitFlag), with
    the configuration handling of the release's Offline (KINKAL_RELEASES "kalseedfilter"): v13_52_00 (Offline #2208)
    reads minNStrawHits as an unsigned and throws on an unknown fitdirection; v13_41_01 reads minNStrawHits as a
    double stored into an unsigned (truncated) and gives an unknown fitdirection dzdt 0 (no direction cut)."""
    old = release_table(kinkal_release)["kalseedfilter"] == "v13_41_01"
    if m.get("momSurface") or m.get("noFilter") or [f for f in m.get("seedFitFlag", ["SeedOK"]) if f != "SeedOK"]:
        raise ValueError("KalSeedFilter outside the transcribed trigger configuration")
    cuts = []

    def unsigned(x):
        v = float(x)
        if old:                         # fhicl::Atom<double> into unsigned _minnhits (negative: undefined, refused)
            if not (v >= 0 and v < 2.0 ** 32):
                raise ValueError(f"KalSeedFilter minNStrawHits {x!r} does not convert to an unsigned")
            return int(v)
        if not (v >= 0 and v == int(v)):  # fhicl::Atom<unsigned> minNStrawHits (Offline #2208)
            raise ValueError(f"KalSeedFilter minNStrawHits {x!r} is not an unsigned integer")
        return int(v)

    for c in m["KalSeedCuts"]:
        fdir = str(c["fitdirection"]).lower() if "fitdirection" in c else None   # fitDirectionFromName: any case
        if fdir is not None and fdir not in ("downstream", "upstream"):
            if not old:
                raise ValueError(f"KalSeedFilter: unknown fitdirection {c['fitdirection']!r}")     # Offline #2208
            fdir = "unknown"
        if int(c.get("minNStereo", 0)) or int(c.get("minNPlanes", 0)) or [f for f in c.get("seedFitFlag", ["SeedOK"])
                                                                          if f != "SeedOK"]:
            raise ValueError("KalSeedCuts outside the transcribed trigger configuration")
        cuts.append({"cc": bool(c["requireCaloCluster"]), "part": c.get("fitparticle"),
                     "dzdt": {"downstream": 1.0, "upstream": -1.0, "unknown": 0.0}[fdir] if fdir is not None else None,
                     "minfitcons": float(c["minFitCons"]), "minnhits": unsigned(c["minNStrawHits"]),
                     "minmom": float(c["minMomentum"]), "maxmom": float(c["maxMomentum"]),
                     "mintdip": float(c["minTanDip"]), "maxtdip": float(c["maxTanDip"]),
                     "maxchi2dof": float(c["maxChi2DOF"]), "maxmomerr": float(c["maxMomErr"]),
                     "mind0": float(c["minD0"]), "maxd0": float(c["maxD0"])})
    return {"collections": [t.split(":")[0] for t in m["kalSeedCollections"]], "cuts": cuts,
            "minntrks": int(m.get("minNTrks", 1))}


def kalseed_quantities(ks):
    """Per KalSeed (leading lane axis): the t0 segment's momentum, tan(dip), d0 and momentum error, the active hit
    count, as KalSeedFilter::checkKalSeed computes them."""
    sg = ks["segments"]

    def one(state, cov, bnom, charge, mass):
        pos, mom = state[:3], state[3:]
        theta = jnp.arctan2(rho(mom), mom[2])
        td = _dv(1.0, jnp.tan(theta))
        p = mag(mom)
        K = {"mass": mass, "charge": charge}
        lh = lh_from_state(jnp.concatenate([pos, jnp.zeros(1, F64)]), mom, K, bnom)
        cxy = lh["pars"][CX:CY + 1]
        mad = jnp.abs(_sqrt(_g(cxy[0] * cxy[0]) + _g(cxy[1] * cxy[1])) - jnp.abs(lh["pars"][RAD]))
        d0 = jnp.copysign(mad, cross3(pos, mom)[2])
        u = unit(mom)
        dm = jnp.concatenate([jnp.zeros(3, F64), u])
        il = np.array([(i, j) for i in range(6) for j in range(i + 1)])
        C = jnp.zeros((6, 6), F64).at[il[:, 0], il[:, 1]].set(cov).at[il[:, 1], il[:, 0]].set(cov)
        merr = _sqrt(sim_vec(dm, C))
        return {"p": p, "td": td, "d0": d0, "momerr": merr, "pz": mom[2]}

    q = jax.vmap(one)(sg["state"], sg["cov"], sg["bnom"], sg["charge"], sg["mass"])
    q["nactive"] = jnp.sum(((ks["hits"]["flag"] & SHF_ACTIVE) != 0) & ks["hitmask"], axis=-1)
    return q


def kalseed_pass(ks, ok, q, fc):
    """KalSeedFilter::checkKalSeed for every lane: does a KalSeed pass any cut set (KalSeedCuts in order)?"""
    base = ok & ((ks["status"] & TFF_SEEDOK) == TFF_SEEDOK)
    chi2dof = ks["chisq"] / ks["ndof"].astype(F32)
    any_ = jnp.zeros_like(base)
    for c in fc["cuts"]:
        p = base
        if c["part"] is not None:
            p = p & (ks["particle"] == int(c["part"]))
        if c["dzdt"] is not None:
            p = p & ~(_g(q["pz"] * c["dzdt"]) < 0)
        if c["cc"]:
            p = p & ks["chit"]["present"]
        p = p & (q["nactive"] >= c["minnhits"]) & (q["p"] > c["minmom"]) & (q["p"] < c["maxmom"]) & (
            q["momerr"] < c["maxmomerr"]) & (_d(chi2dof) < c["maxchi2dof"]) & (_d(ks["fitcon"]) > c["minfitcons"]) & (
            q["td"] > c["mintdip"]) & (q["td"] < c["maxtdip"]) & (q["d0"] > c["mind0"]) & (q["d0"] < c["maxd0"])
        any_ = any_ | p
    return any_
