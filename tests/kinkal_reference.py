"""A literal transcription of the stock trigger track fit, Mu2eKinKal `LoopHelixFit` (Mu2e Offline v13_52_00, SimJob
MDC2025bj, Apache License 2.0) with KinKal v3.10.0 (v03_10_00, Apache License 2.0) and the mu2e-trig-config v8_16_00
fit tables, as the reference for a device port and for the comparison with the stored stock KalSeeds. Moved from
Offline v13_41_01 / KinKal v3.9.0: DetMaterial's radiative loss with its ElectronBrehmsFraction (KinKal #236 +
Offline #2168), PiecewiseTrajectory::zTime and LoopHelix::zTime (Offline #2204), PiecewiseTrajectory::t0 (KinKal
#231), LoopHelix's zref (0 in the fit), the per-straw strawHalfPropVelocity (Offline #2112) and createSeed's
ExtrapFailed / RangedOut clears (Offline #2084). FitContext(..., kinkal_release="v3.9.0") reproduces Offline v13_41_01
with KinKal v3.9.0 instead: every release-dependent rule (KINKAL_RELEASES: radiative loss, zTime, t0, zref, seed
flags) switches together, for the replays made with that release.
Work in progress: the pieces are transcribed in the order the fit uses them, and each is validated before the next
(see the per-section notes).

Typing follows the C++: Python floats (IEEE double, no fused multiply-add: the stock build does not contract) for
every C++ double, numpy float32 scalars (`f`) for every C++ float, rounded exactly where stock stores a float; float
libm calls (cosf, sinf of RobustHelix) are the platform libm's (cal_helix_reference). Every expression keeps the
C++ evaluation order (left to right for + and *, as written), ROOT GenVector's arithmetic (DisplacementVector3D
v / a is v * (1 / a); Rotation3D applied as row sums in column order) and CLHEP's.

Sections (all transcribed; status as of 2026-11-29):
1-4. GenVector helpers, the field (VALIDATED: B at the detector origin = stock BFieldManager bit for bit), LoopHelix,
   LoopHelixFit's seed (goodHelix, charge, makeSeedTraj; VALIDATED against the stored fit particle / Assns);
5-8. SMatrix sums, ClosestApproach / PiecewiseClosestApproach, SensorLine, straws, StrawResponse + StrawDrift + GSL
   linear fit (VALIDATED at stored float inputs), KKStrawMaterial (VALIDATED), WireHitState + CADSHU;
9-11. ROOT CholeskyDecomp<6>, FitData / Weights / FitState, Residual, TMath::Prob (Cephes igamc);
12. MatEnv from the shipped material lists (ElmPropObj, MtrPropObj, DetMaterial);
13-14. LoopHelix derivatives and B changes, piecewise trajectory, zTime, the BkgANN SOFIE net;
15-16. KKStrawHit, KKCaloHit, KKStrawXing / ElementXing, Measurement / Material / DomainWall, KinKal Track;
17. LoopHelixFit driver (makeStrawHits, makeCaloHit, goodFit, extension) and KKFit::createSeed;
18. SMatrix Bunch-Kaufman inversion.
The aligned STRAW axes (not the wires: alignment displaces them by up to 0.8 mm) come from a StrawHitTableDumper
conditions dump that writes them (load_straw_geometry).
"""
from __future__ import annotations

import contextlib
import math
import os
import re
from dataclasses import dataclass, field as dfield

import numpy as np

f = np.float32
import collections as _collections
TRACE = _collections.Counter()      # counts of rare code paths taken (diagnostics only)
PI = math.pi
M_PI_2 = math.pi / 2.0                                  # <cmath> M_PI_2 (the nearest double, as Python's pi / 2)
C_LIGHT = 2.99792458e+8 * 1000.0 / 1.e+9                # CLHEP::c_light = 2.99792458e+8 * m/s, mm/ns
CBAR = C_LIGHT / 1000.0                                 # KinKal BFieldMap::cbar()
ZERO_FIELD = 1.0e-6                                     # BFieldMap::zeroField()
ELECTRON_MASS = float("0.510998910")                    # GlobalConstantsService ParticleList.txt, e- (PDG 11)
PDG_CHARGE = {11: -1, -11: 1, 13: -1, -13: 1}
DETECTOR_ORIGIN = (-3904.0, 0.0, 10171.0)               # DetectorSystem: (-mu2e.solenoidOffset, 0, mu2e.detectorSystemZ0)
INNER_MAPS = ("DSMap", "TSdMap", "DSExtension")         # bfgeom_no_tsu_ps_v01.txt bfield.innerMaps (Mau13), in order
OUTER_MAPS = ("WorldMap",)                              # bfield.outerMaps
FIT_FLAG = {"HelixOK": 1 << 3, "KKLoopHelix": 1 << 21, "AmbFitDir": 1 << 26}   # TrkFitFlag bit_type
DBL_MAX = float(np.finfo(np.float64).max)
# The reference releases: every rule that differs between them is a column of one row, so no fit can mix them.
# "v3.10.0": Offline v13_52_00 (SimJob MDC2025bj) with KinKal v3.10.0; "v3.9.0": Offline v13_41_01 with KinKal
# v3.9.0. erad / ebrehms: DetMaterial's radiative loss (KinKal #236) and the ElectronBrehmsFraction it runs with
# (Offline #2168); ztime: "iterate" (PiecewiseTrajectory::zTime + LoopHelix::zTime, Offline #2204) or "single"
# (Mu2eKinKal::zTime); t0: "reference_time" (KinKal #231) or "front" (v3.9.0); zref: LoopHelix's local z adds zref;
# clear_extrap_flags: createSeed clears ExtrapFailed / RangedOut; kalseedfilter: the KalSeedFilter config handling.
# The device port (trigger/device/kinkal.py) holds the same table.
KINKAL_RELEASES = {
    "v3.10.0": {"offline": "v13_52_00", "erad": "kinkal_v3_10", "ebrehms": 0.09277414, "ztime": "iterate",
                "t0": "reference_time", "zref": True, "clear_extrap_flags": True, "kalseedfilter": "v13_52_00"},
    "v3.9.0": {"offline": "v13_41_01", "erad": "legacy", "ebrehms": 0.03, "ztime": "single", "t0": "front",
               "zref": False, "clear_extrap_flags": False, "kalseedfilter": "v13_41_01"},
}
KINKAL_RELEASE = "v3.10.0"
_RULES = []                  # release rows of the fits in progress (release_rules)


def release_table(release):
    if release not in KINKAL_RELEASES:
        raise ValueError(f"KinKal release must be one of {sorted(KINKAL_RELEASES)}, not {release!r}")
    return KINKAL_RELEASES[release]


@contextlib.contextmanager
def release_rules(release):
    """Run with the rules of `release` (fit_helix does, with its FitContext's); outside, KINKAL_RELEASE's."""
    _RULES.append(release_table(release))
    try:
        yield
    finally:
        _RULES.pop()


def _rule(key):
    return (_RULES[-1] if _RULES else KINKAL_RELEASES[KINKAL_RELEASE])[key]
NSTRAWS, NUSTRAWS = 96, 36 * 6 * 96                     # StrawId::_nstraws, _nustraws


# ---------------------------------------------------------------------------------------------- 1. GenVector
def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(v, s):
    """DisplacementVector3D * scalar (Cartesian3D::Scale)."""
    return (v[0] * s, v[1] * s, v[2] * s)


def divide(v, s):
    """DisplacementVector3D / scalar: ROOT scales by the reciprocal (operator/= is Scale(1/a))."""
    r = 1 / s
    return (v[0] * r, v[1] * r, v[2] * r)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    """DisplacementVector3D::Cross: (y*v.z - v.y*z, z*v.x - v.z*x, x*v.y - v.x*y)."""
    return (a[1] * b[2] - b[1] * a[2], a[2] * b[0] - b[2] * a[0], a[0] * b[1] - b[0] * a[1])


def mag2(v):
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2]


def mag(v):
    return math.sqrt(mag2(v))


def rho(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1])


def phi(v):
    return math.atan2(v[1], v[0])


def theta(v):
    """Cartesian3D::Theta: atan2(Rho(), Z())."""
    return math.atan2(rho(v), v[2])


def unit(v):
    """DisplacementVector3D::Unit: v / R() (0 stays 0)."""
    t = mag(v)
    return v if t == 0 else divide(v, t)


def rotation_axis_angle(axis, angle):
    """Rotation3D(AxisAngle(axis, angle)): AxisAngle keeps axis.unit(); gv_detail::convert(AxisAngle, Rotation3D).
    Returns the 9 components (xx, xy, xz, yx, ..., zz)."""
    uX, uY, uZ = unit(axis)
    sinDelta = math.sin(angle)
    cosDelta = math.cos(angle)
    oneMinusCosDelta = 1.0 - cosDelta
    return (oneMinusCosDelta * uX * uX + cosDelta,
            oneMinusCosDelta * uX * uY - sinDelta * uZ,
            oneMinusCosDelta * uX * uZ + sinDelta * uY,
            oneMinusCosDelta * uY * uX + sinDelta * uZ,
            oneMinusCosDelta * uY * uY + cosDelta,
            oneMinusCosDelta * uY * uZ - sinDelta * uX,
            oneMinusCosDelta * uZ * uX - sinDelta * uY,
            oneMinusCosDelta * uZ * uY + sinDelta * uX,
            oneMinusCosDelta * uZ * uZ + cosDelta)


def inverse(m):
    """Rotation3D::Inverse (Invert swaps the off-diagonal pairs)."""
    return (m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8])


def rotate(m, v):
    """Rotation3D::operator()(DisplacementVector3D)."""
    x, y, z = v
    return (m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z)


# ------------------------------------------------------------------------------------------------- 2. field
_GRID = re.compile(r"^\s*grid\s+X0=([eE\d\-\+\.]+)\s+Y0=([eE\d\-\+\.]+)\s+Z0=([eE\d\-\+\.]+)\s+nX=([eE\d\-\+\.]+)"
                   r"\s+nY=([eE\d\-\+\.]+)\s+nZ=([eE\d\-\+\.]+)\s+dX=([eE\d\-\+\.]+)\s+dY=([eE\d\-\+\.]+)"
                   r"\s+dZ=([eE\d\-\+\.]+).*$")
_OFFSET = re.compile(r"^\s*#\s+Origin\s+shift\s+for\s+Mu2e:\s+([eE\d\-\+\.]+)\s+([eE\d\-\+\.]+)\s+([eE\d\-\+\.]+).*$")
_EXTENDY = re.compile(r"^\s*extendY\s+flip=By.*$")


class GridMap:
    """BFGridMap of a G4BL map (header + binary), as BFieldManagerMaker::loadG4BL builds it."""

    def __init__(self, header, scale_factor=1.0):
        X0 = dim = dX = None
        offset = (-3904.0, 0.0, 7929.0)                 # parseG4BLHeader's default (only without an offset line)
        self.flipy = False
        with open(header) as fh:
            for line in fh.read().split("\n")[:99]:
                m = _GRID.match(line)
                if m:
                    g = m.groups()
                    X0 = [float(g[0]), float(g[1]), float(g[2])]
                    dim = [int(float(g[3])), int(float(g[4])), int(float(g[5]))]  # fillGrid: stoi of the text
                    dX = [float(g[6]), float(g[7]), float(g[8])]
                m = _OFFSET.match(line)
                if m:
                    offset = tuple(float(x) for x in m.groups())
                if _EXTENDY.match(line):
                    self.flipy = True
        if X0 is None:
            raise ValueError(f"{header}: no grid line")
        X0 = [X0[0] - offset[0], X0[1] - offset[1], X0[2] - offset[2]]
        self.key = os.path.basename(header)
        self.nx, self.ny, self.nz = dim
        self.xmin, self.ymin, self.zmin = X0
        self.dx, self.dy, self.dz = dX
        self.xmax = self.xmin + (self.nx - 1) * self.dx      # BFMap(xmin, xmin + (nx - 1) * dx, ...)
        self.ymax = self.ymin + (self.ny - 1) * self.dy
        self.zmax = self.zmin + (self.nz - 1) * self.dz
        self.scale = scale_factor
        binf = header[: -len(".header")] + ".bin"
        npts = self.nx * self.ny * self.nz
        size = os.path.getsize(binf)
        raw = np.fromfile(binf, dtype=np.uint8)
        if np.frombuffer(raw[:4].tobytes(), "<u4")[0] != 0xDEADBEEF:
            raise ValueError(f"{binf}: endian marker")
        if size == 4 + 24 * npts:
            off = 4
        elif size == 4 + 48 * npts:                          # old format: grid coordinates first, skipped
            off = 4 + 24 * npts
        else:
            raise ValueError(f"{binf}: size {size} for {npts} points")
        self.B = np.frombuffer(raw[off:off + 24 * npts].tobytes(), "<f8").reshape(self.nx, self.ny, self.nz, 3)

    def is_valid(self, p):
        """BFGridMap::isValid: inclusive box (|y| with extendY)."""
        if p[0] < self.xmin or p[0] > self.xmax:
            return False
        if self.flipy:
            if abs(p[1]) < self.ymin or abs(p[1]) > self.ymax:
                return False
        elif p[1] < self.ymin or p[1] > self.ymax:
            return False
        if p[2] < self.zmin or p[2] > self.zmax:
            return False
        return True

    def _c(self, i, j, k):
        b = self.B[i, j, k]
        return float(b[0]), float(b[1]), float(b[2])

    def field(self, p):
        """getBFieldWithStatus -> interpolateTriLinear, then result *= scale. Returns (ok, B)."""
        px, py, pz = p
        if self.flipy:
            py = abs(p[1])
        i = int(math.floor((px - self.xmin) / self.dx))
        j = int(math.floor((py - self.ymin) / self.dy))
        k = int(math.floor((pz - self.zmin) / self.dz))
        if i < 0 or i >= self.nx or j < 0 or j >= self.ny or k < 0 or k >= self.nz:
            return False, (0.0, 0.0, 0.0)
        if i + 1 >= self.nx or j + 1 >= self.ny or k + 1 >= self.nz:
            # stock reads past the grid's last plane here (Container3D::operator() has no range check)
            raise ValueError("point on the last grid plane: stock reads outside the map")
        fx = 1.0 - (px - self.xmin - i * self.dx) / self.dx
        fy = 1.0 - (py - self.ymin - j * self.dy) / self.dy
        fz = 1.0 - (pz - self.zmin - k * self.dz) / self.dz
        c = [self._c(i, j, k), self._c(i + 1, j, k), self._c(i, j + 1, k), self._c(i + 1, j + 1, k),
             self._c(i, j, k + 1), self._c(i + 1, j, k + 1), self._c(i, j + 1, k + 1), self._c(i + 1, j + 1, k + 1)]
        out = []
        for a in range(3):
            out.append(c[0][a] * fx * fy * fz + c[1][a] * (1.0 - fx) * fy * fz +
                       c[2][a] * fx * (1.0 - fy) * fz + c[3][a] * (1.0 - fx) * (1.0 - fy) * fz +
                       c[4][a] * fx * fy * (1.0 - fz) + c[5][a] * (1.0 - fx) * fy * (1.0 - fz) +
                       c[6][a] * fx * (1.0 - fy) * (1.0 - fz) +
                       c[7][a] * (1.0 - fx) * (1.0 - fy) * (1.0 - fz))
        bx, by, bz = out
        if self.flipy and p[1] < 0:
            by = -by
        return True, (bx * self.scale, by * self.scale, bz * self.scale)


class FieldManager:
    """BFieldManager + BFCacheManager: inner maps first (the last inner map used is tried first, then the inner list
    in order), else the outer maps in order; zero field outside every map."""

    def __init__(self, inner, outer):
        self.inner, self.outer = list(inner), list(outer)
        self.last_inner = None                     # innerForLastInner (None: we were not in an inner map last time)

    def find_map(self, x):
        if self.last_inner is not None:
            if self.last_inner.is_valid(x):
                return self.last_inner
        for m in self.inner:                       # every cache element's inner list is the default inner list
            if m.is_valid(x):
                self.last_inner = m
                return m
        self.last_inner = None
        for m in self.outer:
            if m.is_valid(x):
                return m
        return None

    def field(self, x):
        m = self.find_map(x)
        if m is None:
            return False, (0.0, 0.0, 0.0)
        _, b = m.field(x)
        return True, b


def load_field(maps_dir, scale_factor=1.0):
    """The bfgeom_no_tsu_ps_v01 field (Mau13 maps in `maps_dir`: <name>.header + <name>.bin)."""
    mk = lambda n: GridMap(os.path.join(maps_dir, n + ".header"), scale_factor)
    return FieldManager([mk(n) for n in INNER_MAPS], [mk(n) for n in OUTER_MAPS])


class KKBField:
    """Mu2eKinKal KKBField: positions in the detector (tracker) frame, moved to Mu2e with DetectorSystem::toMu2e."""

    def __init__(self, manager, origin=DETECTOR_ORIGIN, min_usable_field=0.0):
        self.mgr, self.origin, self.minfield = manager, origin, min_usable_field

    def to_mu2e(self, p):
        return (p[0] + self.origin[0], p[1] + self.origin[1], p[2] + self.origin[2])

    def fieldVect(self, p):
        ok, b = self.mgr.field(self.to_mu2e(p))
        return b if ok else (0.0, 0.0, 0.0)

    def inRange(self, p):
        q = self.to_mu2e(p)
        ret = False
        for m in self.mgr.inner:
            ret |= (q[0] > m.xmin and q[0] < m.xmax and q[1] > m.ymin and q[1] < m.ymax and q[2] > m.zmin
                    and q[2] < m.zmax)
        return ret

    def fieldDeriv(self, p, v):
        dt = 0.1
        if not self.inRange(p):
            raise RuntimeError("Position out of range")
        start = self.fieldVect(p)
        end = self.fieldVect(add(p, scale(v, dt)))
        return divide(sub(end, start), dt)

    def fieldGrad(self, p):
        """3x3 numpy matrix with columns dB/dx, dB/dy, dB/dz."""
        cols = [self.fieldDeriv(p, e) for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]
        return np.array(cols, np.float64).T


# --------------------------------------------------------------------------------------------- 3. LoopHelix
def _cround(x):
    """C round(): half away from zero (Python's round is half to even)."""
    a = abs(x)
    r = math.floor(a)
    if a - r >= 0.5:
        r += 1.0
    return math.copysign(r, x)


RAD, LAM, CX, CY, PHI0, T0 = range(6)


@dataclass
class LoopHelix:
    """KinKal::LoopHelix: pars (rad, lam, cx, cy, phi0, t0), cov (6x6), mass, charge, bnom, range (tmin, tmax)."""
    pars: list
    cov: np.ndarray
    mass: float
    charge: int
    bnom: tuple
    trange: tuple = (0.0, 0.0)
    g2l: tuple = dfield(default=None)
    l2g: tuple = dfield(default=None)

    def __post_init__(self):
        self.pars = [float(x) for x in self.pars]
        self.cov = [[float(x) for x in r] for r in (self.cov.tolist() if hasattr(self.cov, "tolist") else self.cov)]
        self.trange = tuple(self.trange)
        self.bnom = tuple(self.bnom)
        self.setTransforms()

    def setTransforms(self):
        b = self.bnom
        self.g2l = rotation_axis_angle((math.sin(phi(b)), -math.cos(phi(b)), 0.0), theta(b))
        self.l2g = inverse(self.g2l)

    # inline accessors (LoopHelix.hh)
    def rad(self): return self.pars[RAD]
    def lam(self): return self.pars[LAM]
    def cx(self): return self.pars[CX]
    def cy(self): return self.pars[CY]
    def phi0(self): return self.pars[PHI0]
    def t0(self): return self.pars[T0]
    def sign(self): return math.copysign(1.0, self.charge)
    def parameterSign(self): return math.copysign(1.0, self.rad())
    def helicity(self): return math.copysign(1.0, self.lam())
    def pbar2(self): return self.rad() * self.rad() + self.lam() * self.lam()
    def pbar(self): return math.sqrt(self.pbar2())
    def Q(self): return -CBAR * self.charge * mag(self.bnom)
    def mbar(self): return abs(self.mass / self.Q())

    def ebar2(self):
        mb = self.mbar()
        return self.pbar2() + mb * mb

    def ebar(self): return math.sqrt(self.ebar2())
    def omega(self): return -C_LIGHT * self.sign() / self.ebar()
    def beta(self): return self.pbar() / self.ebar()
    def gamma(self): return self.ebar() / self.mbar()
    def betaGamma(self): return self.pbar() / self.mbar()
    def momentum(self, t=0.0): return self.mass * self.betaGamma()
    def energy(self, t=0.0): return abs(self.ebar() * self.Q())
    def speed(self, t=0.0): return C_LIGHT * self.beta()
    def dphi(self, t): return self.omega() * (t - self.t0())
    def phi(self, t): return self.dphi(t) + self.phi0()

    zref = 0.0      # KinKal v3.10.0 zref_: the local z of t0 / phi0, 0 for every piece of the fit (LocalReference is
                    # extrapolation-only)

    def localPosition(self, t):
        """LoopHelix::localPosition: the local z is df * lam, + zref under the release rule "zref" (v3.10.0)."""
        df = self.dphi(t)
        phival = df + self.phi0()
        z = df * self.lam()
        if _rule("zref"):
            z = z + self.zref
        return (self.cx() + self.rad() * math.sin(phival), self.cy() - self.rad() * math.cos(phival), z)

    def referenceTime(self):
        """LoopHelix::referenceTime: t0 - zref / (lam * omega) (IEEE division: 0 / 0 is NaN as in C++)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.t0() - float(np.float64(self.zref) / np.float64(self.lam() * self.omega()))

    def zTime(self, zpos, thint):
        """LoopHelix::zTime (KinKal v3.10.0): t += dz / vz from the hint while |dz| >= 1e-6 mm and vz != 0, 10 steps
        at most."""
        ztime = thint
        for _ in range(10):
            dz = zpos - self.position3(ztime)[2]
            if abs(dz) < 1e-6:
                break
            vz = self.velocity(ztime)[2]
            if vz == 0.0:
                break
            ztime += dz / vz
        return ztime

    def zTimeSingle(self, zpos, thint):
        """Mu2eKinKal::zTime on one trajectory (Offline v13_41_01): one step from the hint."""
        zhint = self.position3(thint)[2]
        vz = self.velocity(thint)[2]
        return thint + (zpos - zhint) / vz

    def localDirection(self, t, mdir="mom"):
        phival = self.phi(t)
        invpb = -self.sign() / self.pbar()
        if mdir == "perp":
            return (self.lam() * math.cos(phival) * invpb, self.lam() * math.sin(phival) * invpb, -self.rad() * invpb)
        if mdir == "phi":
            return (-math.sin(phival), math.cos(phival), 0.0)
        return (self.rad() * math.cos(phival) * invpb, self.rad() * math.sin(phival) * invpb, self.lam() * invpb)

    def position3(self, t):
        return rotate(self.l2g, self.localPosition(t))

    def direction(self, t, mdir="mom"):
        return rotate(self.l2g, self.localDirection(t, mdir))

    def momentum3(self, t):
        return scale(self.direction(t), self.momentum())

    def velocity(self, t):
        return scale(self.direction(t), self.speed(t))

    def localMomentum(self, t):
        return scale(self.localDirection(t), self.momentum())

    @classmethod
    def from_state(cls, pos4, mom3, mass, charge, bnom, trange=(0.0, 0.0)):
        """LoopHelix(VEC4 gpos, MOM4 gmom, charge, bnom, range): the helix through a particle state (as
        KalSegment::loopHelix rebuilds the stored segment). The Lorentz vectors are rotated by their spatial part
        (Rotation3D on a LorentzVector keeps the 4th component); mass_ = gmom.M()."""
        twopi = 2 * math.pi
        h = cls([0.0] * 6, np.zeros((6, 6)), mass, charge, tuple(bnom), tuple(trange))
        lpos = rotate(h.g2l, pos4[:3])
        lt = pos4[3]
        lmom = rotate(h.g2l, mom3)
        pt = math.sqrt(lmom[0] * lmom[0] + lmom[1] * lmom[1])
        lmomphi = 0.0 if (lmom[0] == 0.0 and lmom[1] == 0.0) else math.atan2(lmom[1], lmom[0])
        invq = 1.0 / h.Q()
        h.pars[RAD] = pt * invq
        h.pars[LAM] = lmom[2] * invq
        zbar = lpos[2] / h.lam()
        h.pars[T0] = lt - zbar / h.omega()
        nwind = _cround((zbar - lmomphi) / twopi)
        h.pars[PHI0] = lmomphi - zbar + twopi * nwind
        h.pars[CX] = lpos[0] - lmom[1] * invq
        h.pars[CY] = lpos[1] + lmom[0] * invq
        return h


# ------------------------------------------------------------------------------------------------- 4. seed
def helix_center(h):
    """RobustHelix::centerx() / centery(): float _rcent * cosf(_fcent) (sinf)."""
    from cal_helix_reference import cosf, sinf
    return f(f(h["rcent"]) * cosf(f(h["fcent"]))), f(f(h["rcent"]) * sinf(f(h["fcent"])))


def helix_momentum(h):
    """RobustHelix::momentum(): sqrt of a float (std::sqrt(float) -> sqrtf, correctly rounded)."""
    r, l = f(h["radius"]), f(h["lambda"])
    return f(np.sqrt(f(r * r + l * l)))


def z_mid(hits):
    """Mu2eKinKal::zMid: 0.5 * (zmin + zmax) of the float hit z, in double."""
    z = hits["pos"][:, 2]
    if len(z) == 0:
        return 0.0
    zmin, zmax = float(np.finfo(np.float64).max), float(np.finfo(np.float64).min)
    for v in z:
        zmin = min(zmin, float(v))
        zmax = max(zmax, float(v))
    return 0.5 * (zmin + zmax)


def time_bounds(hits):
    """Mu2eKinKal::timeBounds: (min, max) of correctedTime() (the float _time) in double."""
    t = hits["time"]
    if len(t) == 0:
        return (0.0, 0.0)
    return (float(np.min(t.astype(np.float64))), float(np.max(t.astype(np.float64))))


def straw_hit_indices(hits, straw_level=5):
    """ComboHitCollection::fillStrawHitIndices(shiv, uniquestraw) for a helix seed's hits whose parent is the straw-hit
    collection: each hit's _pind[0 : ncombo] in hit order (the hits are panel level, their parent straw level)."""
    if len(hits["time"]) and int(hits["mask_level"][0]) == straw_level:
        return list(range(len(hits["time"])))
    out = []
    for k in range(len(hits["time"])):
        out.extend(int(x) for x in hits["pind"][k][: int(hits["ncombo"][k])])
    return out


def good_helix(h, kkbf, seed_flags=FIT_FLAG["HelixOK"], min_helix_mom=-1.0):
    """LoopHelixFit::goodHelix: all the seed flags, a non-degenerate helix, and the HelixMask momentum cut
    |p_helix(float) * Bz * 0.3| >= MinHelixMom (float), with Bz at the (unclamped) helix centre."""
    if (h["status"] & seed_flags) != seed_flags:
        return False
    if float(f(h["radius"])) == 0.0 or float(f(h["lambda"])) == 0.0:
        return False
    cxf, cyf = helix_center(h)
    bz = kkbf.fieldVect((float(cxf), float(cyf), z_mid(h["hits"])))[2]
    b_to_p = 3. / 10.
    if abs(float(helix_momentum(h)) * bz * b_to_p) < float(f(min_helix_mom)):
        return False
    return True


def choose_helix_dirs(h, kkbf, fdir, seed_flags=FIT_FLAG["HelixOK"], min_helix_mom=-1.0):
    """LoopHelixFit::chooseHelixDir without SlopeSigThreshold (not set in the trigger): [fdir] for a good helix."""
    if not good_helix(h, kkbf, seed_flags, min_helix_mom):
        return []
    return ["downstream", "upstream"] if fdir == "unknown" else [fdir]


def seed_charge(h, bz, dzdt, pdg_charge):
    """fitTrack: copysign(PDGcharge, (-1) * helicity * bz * dzdt), as int."""
    return int(math.copysign(float(pdg_charge), (-1) * h["helicity"] * bz * dzdt))


def make_seed_traj(h, trange, bnom, charge, seed_errors, mass):
    """LoopHelixFit::makeSeedTraj: the LoopHelix of a helix seed (seed covariance diagonal of SeedErrors^2)."""
    cxf, cyf = helix_center(h)
    psign = math.copysign(1.0, -charge * bnom[2])
    pars = [0.0] * 6
    pars[RAD] = float(f(h["radius"])) * psign
    pars[LAM] = float(f(h["lambda"]))
    pars[CX] = float(cxf)
    pars[CY] = float(cyf)
    pars[PHI0] = float(f(h["fz0"])) + psign * M_PI_2
    pars[T0] = float(h["t0"])
    cov = np.zeros((6, 6))
    for i, e in enumerate(seed_errors):
        cov[i, i] = float(f(e) * f(e)) if isinstance(e, np.float32) else float(e) * float(e)   # float * float
    traj = LoopHelix(pars, cov, mass, charge, tuple(bnom), tuple(trange))
    return traj


def seed_for_fit(h, kkbf, fdir, fpart=11, seed_errors=(5, 5, 5, 5, 0.02, 5)):
    """The first steps of LoopHelixFit::fitTrack for one helix seed and fit direction ('downstream' / 'upstream'):
    the field at the helix centre (rho clamped to 700 mm), the charge, the fit particle and the seed trajectory."""
    cxf, cyf = helix_center(h)
    zcent = z_mid(h["hits"])
    center = (float(cxf), float(cyf), zcent)
    rhomax = 700.0
    if rho(center) > rhomax:
        ph = phi(center)
        center = (rhomax * math.cos(ph), rhomax * math.sin(ph), center[2])
    bnom = kkbf.fieldVect(center)
    bz = bnom[2]
    dzdt = 1.0 if fdir == "downstream" else -1.0
    pdgq = PDG_CHARGE[fpart]
    charge = seed_charge(h, bz, dzdt, pdgq)
    fitpart = fpart if charge * pdgq >= 0 else -fpart
    trange = time_bounds(h["hits"])
    traj = make_seed_traj(h, trange, bnom, charge, seed_errors, ELECTRON_MASS if abs(fpart) == 11 else None)
    return {"bnom": bnom, "charge": charge, "fitpart": fitpart, "trange": trange, "traj": traj}


# ------------------------------------------------------------------------------- 5. SMatrix, closest approach
def smat_vec(m, v):
    """SMatrix * SVector: (M v)_i = sum_j M(i, j) v_j, summed forward (SMatrix's meta_row_dot recursion adds
    lhs(I) * rhs(I) + (sum over the lower indices), i.e. left to right)."""
    out = []
    for row in m:
        s = row[0] * v[0]
        for j in range(1, len(v)):
            s = row[j] * v[j] + s
        out.append(s)
    return out


def vec_smat(v, m):
    """SVector * SMatrix: (v M)_j = sum_i v_i M(i, j), forward (meta_col_dot)."""
    out = []
    for j in range(len(m[0])):
        s = m[0][j] * v[0]
        for i in range(1, len(v)):
            s = m[i][j] * v[i] + s
        out.append(s)
    return out


def smat_mat(a, b):
    """SMatrix * SMatrix: (A B)_ij = sum_k A_ik B_kj, forward (meta_matrix_dot)."""
    n, m, p = len(a), len(b), len(b[0])
    return [[_fsum([a[i][k] * b[k][j] for k in range(m)]) for j in range(p)] for i in range(n)]


def _fsum(terms):
    s = terms[0]
    for t in terms[1:]:
        s = t + s
    return s


def sdot(a, b):
    """ROOT::Math::Dot of SVectors: forward sum (meta_dot)."""
    return _fsum([a[i] * b[i] for i in range(len(a))])


def similarity_vec(v, cov):
    """ROOT::Math::Similarity(SVector v, SMatrix A) = Dot(v, A * v)."""
    return sdot(v, smat_vec(cov, v))


def _sq(x):
    """C++ pow(x, 2) / pow(x, 2.0): GCC folds it into x * x (exact, so done without -ffast-math); libm's pow is
    not correctly rounded in every case, so the product is what the stock binary computes."""
    return x * x


def rot_matrix(r):
    """Rotation3D::GetRotationMatrix -> RMAT rows."""
    return [[r[0], r[1], r[2]], [r[3], r[4], r[5]], [r[6], r[7], r[8]]]


def _lh_dXdPar(h, time):
    """LoopHelix::dXdPar: 3x6 (global) position derivatives WRT the parameters."""
    omval = h.omega()
    dt = time - h.t0()
    dphi_ = omval * dt
    phival = dphi_ + h.phi0()
    sphi, cphi = math.sin(phival), math.cos(phival)
    inve2 = 1.0 / h.ebar2()
    T2 = (-sphi, cphi, 0.0)
    T3 = (cphi, sphi, 0.0)
    zdir = (0.0, 0.0, 1.0)
    rad, lam = h.rad(), h.lam()
    mdir = [rad * T3[i] + lam * zdir[i] for i in range(3)]
    s_r = rad * dphi_ * inve2
    s_l = lam * dphi_ * inve2
    dX_dR = [-T2[i] - s_r * mdir[i] for i in range(3)]
    dX_dL = [dphi_ * zdir[i] - s_l * mdir[i] for i in range(3)]
    dX_dphi0 = [rad * T3[i] for i in range(3)]
    dX_dt0 = [-omval * mdir[i] for i in range(3)]
    cols = [dX_dR, dX_dL, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], dX_dphi0, dX_dt0]
    dXdP = [[cols[j][i] for j in range(6)] for i in range(3)]
    return smat_mat(rot_matrix(h.l2g), dXdP)


def _lh_dMdPar(h, time):
    omval = h.omega()
    dt = time - h.t0()
    dphi_ = omval * dt
    phival = dphi_ + h.phi0()
    sphi, cphi = math.sin(phival), math.cos(phival)
    inve2 = 1.0 / h.ebar2()
    T2 = (-sphi, cphi, 0.0)
    T3 = (cphi, sphi, 0.0)
    zdir = (0.0, 0.0, 1.0)
    rad, lam = h.rad(), h.lam()
    dM_dphi0 = [rad * T2[i] for i in range(3)]
    s_r = rad * dphi_ * inve2
    s_l = lam * dphi_ * inve2
    dM_dR = [T3[i] - s_r * dM_dphi0[i] for i in range(3)]
    dM_dL = [zdir[i] - s_l * dM_dphi0[i] for i in range(3)]
    dM_dt0 = [-omval * dM_dphi0[i] for i in range(3)]
    zero = [0.0, 0.0, 0.0]
    cols = [dM_dR, dM_dL, zero, zero, dM_dphi0, dM_dt0]
    q = h.Q()
    dMdP = [[cols[j][i] * q for j in range(6)] for i in range(3)]
    return smat_mat(rot_matrix(h.l2g), dMdP)


LoopHelix.dXdPar = _lh_dXdPar
LoopHelix.dMdPar = _lh_dMdPar
LoopHelix.position4 = lambda self, t: self.position3(t) + (t,)


class SensorLine:
    """KinKal::SensorLine(mpos, endpos, mtime, speed): lineseg_(endpos, mpos), ConstantDistanceToTime(speed)."""

    def __init__(self, mpos, endpos, mtime, speed):
        self.mtime, self.sp = float(mtime), float(speed)
        self.start, self.end = tuple(endpos), tuple(mpos)       # LineSegment(start = endpos, end = mpos)
        d = sub(self.end, self.start)
        self.length = mag(d)
        self.dir = unit(d)                                     # Ray(end - start, start): dir_ = dir.Unit()

    def distance(self, dt):                                    # ConstantDistanceToTime::distance
        return dt * self.sp

    def time_of(self, distance):                               # ConstantDistanceToTime::time
        inv = 299792458.0 if abs(self.sp) < 1 / 299792458.0 else 1 / self.sp
        return distance * inv

    def speed(self, t=0.0):
        return self.sp

    def position3(self, t):
        return sub(self.end, scale(self.dir, self.distance(self.mtime - t)))   # end_ - dist * direction()

    def position4(self, t):
        return self.position3(t) + (t,)

    def direction(self, t=0.0):
        return self.dir

    def middle(self):
        return scale(add(self.start, self.end), 0.5)

    def timeAtMidpoint(self):
        return self.mtime - self.time_of(0.5 * self.length)


@dataclass
class CAData:
    """ClosestApproachData (status: 0 converged, 1 unconverged, 2 oscillating, 3 diverged, 4 parallel, 5 failed,
    6 invalid)."""
    status: int = 6
    doca: float = -1.0
    docavar: float = -1.0
    tocavar: float = -1.0
    lsign: float = 0.0
    pdir: tuple = (0.0, 0.0, 0.0)
    sdir: tuple = (0.0, 0.0, 0.0)
    partCA: tuple = (0.0, 0.0, 0.0, 0.0)
    sensCA: tuple = (0.0, 0.0, 0.0, 0.0)

    def usable(self): return self.status < 3
    def particleToca(self): return self.partCA[3]
    def sensorToca(self): return self.sensCA[3]
    def deltaT(self): return self.sensCA[3] - self.partCA[3]
    def delta(self): return tuple(self.sensCA[i] - self.partCA[i] for i in range(4))


class ClosestApproach:
    """KinKal::ClosestApproach<KTRAJ, SensorLine>::findTCA (maxiter 100), with dDdP, dTdP, docavar, tocavar."""

    def __init__(self, ktraj, straj, hint, precision, solve=True):
        self.k, self.s, self.prec = ktraj, straj, float(precision)
        self.d = CAData()
        self.dDdP = [0.0] * 6
        self.dTdP = [0.0] * 6
        if solve:
            self.findTCA(hint)

    def _setP(self, t):
        self.d.partCA = self.k.position4(t)
        self.d.pdir = self.k.direction(t)

    def _setS(self, t):
        self.d.sensCA = self.s.position4(t)
        self.d.sdir = self.s.direction(t)

    def findTCA(self, hint):
        d = self.d
        d.status = 1
        self._setP(hint[0])
        self._setS(hint[1])
        niter = 0
        pspeed = self.k.speed(d.particleToca())
        sspeed = self.s.speed(d.sensorToca())
        dptoca = dstoca = float(np.finfo(np.float64).max)
        while d.usable() and (abs(dptoca) > self.prec or abs(dstoca) > self.prec):
            if not niter < 100:
                break
            niter += 1
            delta = sub(d.sensCA[:3], d.partCA[:3])
            ddot = dot(d.sdir, d.pdir)
            denom = 1.0 - ddot * ddot
            if denom < 1.0e-5:
                TRACE["ca_parallel"] += 1
                d.status = 4
                break
            if math.isnan(denom):
                d.status = 5
                break
            pdd = dot(delta, d.pdir)
            sdd = dot(delta, d.sdir)
            dptoca = (pdd - sdd * ddot) / (denom * pspeed)
            dstoca = (pdd * ddot - sdd) / (denom * sspeed)
            self._setP(d.particleToca() + dptoca)
            self._setS(d.sensorToca() + dstoca)
        if d.usable():
            if abs(dptoca) < self.prec and abs(dstoca) < self.prec:
                d.status = 0
            dvec = d.delta()[:3]
            pdir = d.pdir
            d.lsign = math.copysign(1.0, dot(cross(d.sdir, pdir), dvec))
            d.doca = mag(dvec) * d.lsign
            dxdp = self.k.dXdPar(d.particleToca())
            dvh = unit(dvec)
            self.dDdP = vec_smat([d.lsign * x for x in dvh], dxdp)
            dd = dot(d.sdir, d.pdir)
            denom = 1.0 - dd * dd
            pfactor = 1.0 / (pspeed * denom)
            beta = scale(sub(scale(d.sdir, dd), d.pdir), pfactor)          # pfactor * (sdir * dd - pdir)
            sfactor = 1.0 / (sspeed * denom)
            gamma = scale(sub(d.sdir, scale(d.pdir, dd)), sfactor)
            self.dTdP = vec_smat([beta[i] - gamma[i] for i in range(3)], dxdp)
            cov = self.k.cov
            d.docavar = similarity_vec(self.dDdP, cov)
            d.tocavar = similarity_vec(self.dTdP, cov)


class PTraj:
    """KinKal::ParticleTrajectory / PiecewiseTrajectory: time-ordered contiguous LoopHelix pieces."""

    def __init__(self, pieces):
        self.pieces = list(pieces)

    def range(self):
        return (self.pieces[0].trange[0], self.pieces[-1].trange[1])

    def nearestIndex(self, t):
        if not self.pieces:
            raise ValueError("Empty PiecewiseTrajectory!")
        r = self.range()
        if t <= r[0]:
            return 0
        if t >= r[1]:
            return len(self.pieces) - 1
        i = lower_bound([p.trange[1] for p in self.pieces], t)       # first piece with !(end < t)
        if i == len(self.pieces):
            raise ValueError("Failed PTraj range search")
        return i

    def nearestPiece(self, t):
        return self.pieces[self.nearestIndex(t)]

    def position3(self, t): return self.nearestPiece(t).position3(t)
    def velocity(self, t): return self.nearestPiece(t).velocity(t)
    def speed(self, t): return self.nearestPiece(t).speed(t)
    def direction(self, t): return self.nearestPiece(t).direction(t)

    def t0(self):
        """PiecewiseTrajectory::t0 by the release rule "t0": KinKal v3.10.0's (#231) or v3.9.0's (t0_v3_9)."""
        if not self.pieces:
            raise ValueError("Empty PiecewiseTrajectory!")
        if _rule("t0") == "front":
            return self.t0_v3_9()
        t0 = self.pieces[0].referenceTime()
        if t0 < self.pieces[0].trange[0]:
            t0 = self.pieces[-1].referenceTime()
        if t0 > self.pieces[-1].trange[1]:
            r = self.range()
            t0 = 0.5 * (r[0] + r[1])                                 # TimeRange::mid
        index = self.nearestIndex(t0)
        oldindex, niter = -1, 0
        while index != oldindex and niter < 10:
            niter += 1
            t0 = self.pieces[index].referenceTime()
            oldindex = index
            index = self.nearestIndex(t0)
        p = self.pieces[index]
        if not (t0 >= p.trange[0] and t0 < p.trange[1]):              # TimeRange::inRange
            mindt = DBL_MAX
            for piece in self.pieces:
                rt = piece.referenceTime()
                b, e = piece.trange
                dt = 0.0 if (rt >= b and rt < e) else min(abs(rt - b), abs(rt - e))   # TimeRange::minTimeTo
                if dt < mindt:
                    mindt = dt
                    t0 = rt
        return t0

    def t0_v3_9(self):
        """PiecewiseTrajectory::t0 (KinKal v3.9.0): from the front piece's t0, 10 moves at most, no fallback."""
        t0 = self.pieces[0].t0()
        index = self.nearestIndex(t0)
        oldindex, niter = -1, 0
        while index != oldindex and niter < 10:
            niter += 1
            t0 = self.pieces[index].t0()
            oldindex = index
            index = self.nearestIndex(t0)
        return t0


def lower_bound(ends, t):
    """std::lower_bound(ends, t) with the comparison end < t, as libstdc++ performs it (__lower_bound)."""
    first, ln = 0, len(ends)
    while ln > 0:
        half = ln >> 1
        mid = first + half
        if ends[mid] < t:
            first = mid + 1
            ln = ln - half - 1
        else:
            ln = half
    return first


def piecewise_ca(ptraj, straj, hint, precision, maxiter=10):
    """KinKal::PiecewiseClosestApproach."""
    pindex = ptraj.nearestIndex(hint[0])
    ca = ClosestApproach(ptraj.pieces[pindex], straj, hint, precision)
    if maxiter == 0:
        return ca
    niter = 0
    while True:
        oldindex = pindex
        pindex = ptraj.nearestIndex(ca.d.particleToca())
        ca.k = ptraj.pieces[pindex]
        if pindex == oldindex or not ca.d.usable():
            break
        if niter >= maxiter:
            TRACE["pca_maxiter"] += 1
            niter += 1
            if ca.d.status == 0:
                ca.d.status = 1
            break
        niter += 1
        TRACE["pca_piece_move"] += 1
        ca.findTCA((ca.d.particleToca(), ca.d.sensorToca()))
    return ca


# --------------------------------------------------------------------- 6. straws, straw response, drift
@dataclass
class Straw:
    """TrackerGeom Straw: wire (_wmid, _wdir), straw (_smid, _sdir), float _hlen (doubles in CLHEP)."""
    sid: int
    wmid: tuple
    wdir: tuple
    smid: tuple
    sdir: tuple
    hlen: float

    def wireEnd(self, end):                       # cal = 0: _wmid + _hlen * _wdir; hv = 1: _wmid - _hlen * _wdir
        return add(self.wmid, scale(self.wdir, self.hlen)) if end == 0 else sub(self.wmid, scale(self.wdir, self.hlen))

    def strawEnd(self, end):
        return add(self.smid, scale(self.sdir, self.hlen)) if end == 0 else sub(self.smid, scale(self.sdir, self.hlen))


def unique_straw(sid):
    """StrawId::uniqueStraw: uniquePanel() * 96 + straw(), uniquePanel = plane * 6 + panel."""
    return (((sid & 0xFC00) >> 10) * 6 + ((sid & 0x380) >> 7)) * NSTRAWS + (sid & 0x7F)


def piece_line(xvals, yvals, xval):
    """StrawResponse::PieceLine."""
    imax = len(xvals) - 2
    xbin = (xvals[-1] - xvals[0]) / (len(xvals) - 1)
    ibin = min(imax, max(0, int(math.floor((xval - xvals[0]) / xbin))))
    yval = yvals[ibin]
    slope = (yvals[ibin + 1] - yvals[ibin]) / xbin
    yval += (xval - xvals[ibin]) * slope
    return yval


def gsl_fit_linear(x, y):
    """GSL gsl_fit_linear (fit/linear.c): (c0, c1)."""
    n = len(x)
    m_x = m_y = m_dx2 = m_dxdy = 0.0
    for i in range(n):
        m_x += (x[i] - m_x) / (i + 1.0)
        m_y += (y[i] - m_y) / (i + 1.0)
    for i in range(n):
        dx = x[i] - m_x
        dy = y[i] - m_y
        m_dx2 += (dx * dx - m_dx2) / (i + 1.0)
        m_dxdy += (dx * dy - m_dxdy) / (i + 1.0)
    b = m_dxdy / m_dx2
    a = m_y - m_x * b
    return a, b


def interpolate_calib(bins, yvals, xval, halfrange):
    """StrawResponse::interpolateCalib -> (value, slope)."""
    maxindex = len(yvals) - 1
    xbin = (bins[1] - bins[0]) / len(yvals)
    ibin = min(maxindex, max(0, int(math.floor((xval - bins[0]) / xbin))))
    imin = max(0, ibin - halfrange)
    imax = min(maxindex, ibin + halfrange)
    xfit = [bins[0] + xbin * (j + 0.5) for j in range(imin, imax + 1)]
    yfit = [yvals[j] for j in range(imin, imax + 1)]
    c0, c1 = gsl_fit_linear(xfit, yfit)
    return c0 + c1 * xval, c1


class StrawDrift:
    """TrackerConditions StrawDrift, built as StrawDriftMaker::fromFcl (the drift tables integrated from the
    strawDrift FHiCL, the tracker wire and straw radii, and Bz at the detector origin as a float)."""

    def __init__(self, cfg, wireradius, strawradius, bz_origin):
        wirevoltage = float(cfg["wireVoltage"])
        dataEField = [float(x) * 100.0 for x in cfg["kVcm"]]
        dataVInst = [float(x) * 0.01 for x in cfg["cmus"]]
        logRadius = math.log(strawradius / wireradius)
        dataDistances = [wirevoltage / (e * logRadius) for e in dataEField]
        phiBins = int(cfg["phiBins"])
        Bz = f(bz_origin)
        CC = f(float(Bz) * logRadius / wirevoltage)                # float CC = Bz*logRadius/wirevoltage
        deltaD = float(cfg["deltaDistance"])
        dist_d, speed_d, times_d = [], [], []
        deltaPhi = 3.14159265358979323846 / 2.0 / float(phiBins - 1)     # TMath::Pi()/2.0/double(phiBins-1)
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
        self.CC = float(CC) * 1000.0
        self.phiBins, self.deltaD, self.deltaT = phiBins, deltaD, deltaT
        self.deltaPhi = M_PI_2 / float(phiBins - 1)            # StrawDrift: _deltaPhi(M_PI_2/(_phiBins-1))
        self.dist_d, self.speed_d, self.times_d, self.dist_t, self.times_t = dist_d, speed_d, times_d, dist_t, times_t

    def foldPhi(self, phi):
        phi = abs(math.fmod(phi, math.pi))
        if phi > M_PI_2:
            phi = math.pi - phi
        return phi

    def phiRange(self, phi):
        return (max(0, int(math.floor(phi / self.deltaPhi))), min(self.phiBins - 1, int(math.ceil(phi / self.deltaPhi))))

    def timeIndex(self, t):
        return min(len(self.times_t) - 2, max(0, int(math.floor(t / self.deltaT))))

    def distIndex(self, d):
        return min(len(self.dist_d) - 2, max(0, int(math.floor(d / self.deltaD))))

    def GetInstantSpeedFromD(self, dist):
        i = min(len(self.dist_d) - 2, max(0, int(math.floor(dist / self.deltaD))))
        return self.speed_d[i] + (dist - self.dist_d[i]) / self.deltaD * (self.speed_d[i + 1] - self.speed_d[i])

    def T2D(self, time, phi, nonnegative):
        if time < 0 and nonnegative:
            return 0.0
        fphi = self.foldPhi(phi)
        pr = self.phiRange(fphi)
        ti = self.timeIndex(time)
        P = self.phiBins
        lo0, lo1 = ti * P + pr[0], (ti + 1) * P + pr[0]
        lowerDist = self.dist_t[lo0] + (time - self.times_t[ti]) / self.deltaT * (self.dist_t[lo1] - self.dist_t[lo0])
        if fphi == 0:
            return lowerDist
        up0, up1 = ti * P + pr[1], (ti + 1) * P + pr[1]
        upperDist = self.dist_t[up0] + (time - self.times_t[ti]) / self.deltaT * (self.dist_t[up1] - self.dist_t[up0])
        lowerPhi = pr[0] * self.deltaPhi
        return lowerDist + (fphi - lowerPhi) / self.deltaPhi * (upperDist - lowerDist)

    def D2T(self, distance, phi):
        fphi = float(f(self.foldPhi(phi)))                     # float fphi = foldPhi(phi)
        pr = self.phiRange(fphi)
        di = self.distIndex(distance)
        P = self.phiBins
        t = self.times_d
        frac = (distance - self.dist_d[di]) / self.deltaD
        lowerTime = t[di * P + pr[0]] + frac * (t[(di + 1) * P + pr[0]] - t[di * P + pr[0]])
        upperTime = t[di * P + pr[1]] + frac * (t[(di + 1) * P + pr[1]] - t[di * P + pr[1]])
        if phi == 0:
            return lowerTime
        lowerPhi = pr[0] * self.deltaPhi
        return lowerTime + (fphi - lowerPhi) / self.deltaPhi * (upperTime - lowerTime)


@dataclass
class DriftInfo:
    LorentzAngle: float = 0.0
    cDrift: float = 0.0
    rDrift: float = 0.0
    driftVelocity: float = 0.0
    signedDriftError: float = 0.0
    unsignedDriftError: float = 0.0
    MAXDVAR = 2.4 * 2.4 / 3.0                              # DriftInfo::maxdvar_

    def driftHitVar(self):
        return self.signedDriftError * self.signedDriftError

    def nullHitVar(self):
        rdrift = max(0.0, self.rDrift)
        return rdrift * rdrift + self.unsignedDriftError * self.unsignedDriftError


class StrawResponse:
    """The parts of TrackerConditions StrawResponse the fit uses, from the strawResponse FHiCL (useDb false):
    halfPropV (eHalfPVScale x the straw's mean half propagation velocity, strawHalfPropVelocity or the default),
    driftInfo."""

    def __init__(self, cfg, drift):
        # StrawResponseMaker's checks (Offline v13_52_00, as v13_41_01)
        if (len(cfg["unsignedDriftRMS"]) != len(cfg["signedDriftRMS"]) or len(cfg["driftOffBins"]) != 2
                or len(cfg["driftRMSBins"]) != 2 or len(cfg["llDriftTimeOffBins"]) != 2
                or len(cfg["llDriftTimeRMSBins"]) != 2 or len(cfg["llDriftTimeOffset"]) < 2
                or len(cfg["llDriftTimeRMS"]) < 2):
            raise ValueError("StrawResponse drift res vector lengths incorrect")
        if (len(cfg["eHalfPVScale"]) != float(cfg["eBins"]) or len(cfg["tdCentralRes"]) != float(cfg["eBins"])
                or len(cfg["tdResSlope"]) != float(cfg["eBins"])
                or len(cfg["totDriftTime"]) != int(cfg["totTBins"]) * int(cfg["totEBins"])):
            raise ValueError("StrawResponse calibration vector lengths incorrect")
        self.edep = [float(cfg["eBinWidth"]) * i for i in range(int(cfg["eBins"]))]
        self.halfvpscale = [float(x) for x in cfg["eHalfPVScale"]]
        # StrawResponseMaker: the mean half propagation velocity per unique straw
        v = [float(x) for x in (cfg.get("strawHalfPropVelocity") or [])]
        if not v:
            self.strawHalfvp = [float(cfg["defaultHalfPropVelocity"])] * NUSTRAWS
        elif len(v) % NSTRAWS == 0:
            self.strawHalfvp = [v[i % len(v)] for i in range(NUSTRAWS)]
        elif len(v) == NUSTRAWS:
            self.strawHalfvp = list(v)
        else:
            raise ValueError("StrawResponse calibration vector lengths incorrect")
        self.driftOffBins = [float(x) for x in cfg["driftOffBins"]]
        self.driftOffset = [float(x) for x in cfg["driftOffset"]]
        self.driftRMSBins = [float(x) for x in cfg["driftRMSBins"]]
        self.signedDriftRMS = [float(x) for x in cfg["signedDriftRMS"]]
        self.unsignedDriftRMS = [float(x) for x in cfg["unsignedDriftRMS"]]
        self.dRdTScale = float(cfg["dRdTScale"])
        self.ignorePhi = bool(cfg["driftIgnorePhi"])
        if not cfg["useNonLinearDrift"]:
            raise NotImplementedError("linear drift")
        self.drift = drift

    def halfPropV(self, sid, kedep):
        mean_prop_v = self.strawHalfvp[unique_straw(sid)]
        return piece_line(self.edep, self.halfvpscale, kedep) * mean_prop_v

    def driftInfo(self, sid, dtime, phi):
        if self.ignorePhi:
            phi = 0.0
        d = DriftInfo(LorentzAngle=phi)
        d.cDrift = self.drift.T2D(dtime, phi, False)
        dcorr, dcorrslope = interpolate_calib(self.driftOffBins, self.driftOffset, d.cDrift, 2)
        d.rDrift = d.cDrift - dcorr
        d.driftVelocity = self.drift.GetInstantSpeedFromD(d.cDrift) * (1.0 - dcorrslope) * self.dRdTScale
        d.signedDriftError, _ = interpolate_calib(self.driftRMSBins, self.signedDriftRMS, d.rDrift, 2)
        d.unsignedDriftError, _ = interpolate_calib(self.driftRMSBins, self.unsignedDriftRMS, d.rDrift, 2)
        return d


def hit_line(ch, k, straw, sresp):
    """Mu2eKinKal::hitLine for straw hit k of a ComboHit column dict: wire ends early -> late, ComboHit::time() (the
    early end's TDC time _etime[_eend], not correctedTime()), 2 * halfPropV(1000 * edep)."""
    eend = int(ch["eend"][k])
    sprop = 2 * sresp.halfPropV(straw.sid, 1000.0 * float(ch["edep"][k]))
    vp0 = straw.wireEnd(eend)
    vp1 = straw.wireEnd(1 - eend)
    return SensorLine(vp0, vp1, float(ch["etime"][k][eend]), sprop)


def straw_line(straw, time):
    """Mu2eKinKal::strawLine: straw ends cal -> hv, speed c_light."""
    return SensorLine(straw.strawEnd(0), straw.strawEnd(1), time, C_LIGHT)


def lorentz_angle(d, bdir):
    """Mu2eKinKal::LorentzAngle, folded into [0, pi/2]."""
    ppoca, spoca, sdir = d.partCA[:3], d.sensCA[:3], d.sdir
    tperp = sub(ppoca, spoca)
    raddir = cross(sdir, bdir)
    if dot(raddir, tperp) < 0.0:
        raddir = scale(raddir, -1.0)
    lang = math.atan2(dot(tperp, raddir), dot(tperp, bdir))
    return math.pi - lang if lang > math.pi / 2.0 else lang


# ---------------------------------------------------------------------------------- 7. straw material
STRAW_OUTER_RADIUS = 2.5235                       # tracker_v7.txt tracker.strawOuterRadius (mm)
STRAW_WALL_THICKNESS = 0.015                      # tracker.strawWallThickness
WIRE_RADIUS = 0.0125                              # tracker.wireRadius


class KKStrawMaterial:
    """KinKalGeom KKStrawMaterial: the straw wall / gas / wire path lengths of a crossing (materials: section 8)."""
    RANGE, AVERAGE, UNKNOWN = 0, 1, 2             # PathCalc {range, average, unknown}

    def __init__(self, orad=STRAW_OUTER_RADIUS, wall=STRAW_WALL_THICKNESS, wrad=WIRE_RADIUS, irad=None):
        self.irad = orad - wall if irad is None else irad      # strawprops._strawInnerRadius = outer - wall
        self.orad = orad
        self.avggaspath = 0.5 * math.pi * self.irad
        self.avgwallpath = math.pi * wall
        self.wrad = wrad

    @staticmethod
    def angleFactor(dirdot):
        maxfac2 = 100.0
        minsin2 = 1.0 / maxfac2
        sin2 = max(1.0 - dirdot * dirdot, minsin2)
        return 1.0 / math.sqrt(sin2)

    @staticmethod
    def segmentArea(doca, r):
        if doca < r:
            theta = 2 * math.acos(doca / r)
            return 0.5 * r * r * (theta - math.sin(theta))
        return 0.0

    def pathLengths(self, doca, docavar, dirdot, nsig):
        """-> (pcalc, wallpath, gaspath, wirepath)."""
        wallpath = gaspath = wirepath = 0.0
        docarange = nsig * math.sqrt(max(0.0, docavar))
        adoca = abs(doca)
        mindoca = max(0.0, min(adoca, self.irad) - docarange)
        imaxdoca = min(self.irad, adoca + docarange)
        omaxdoca = min(self.orad, adoca + docarange)
        if 2 * docarange > self.irad:
            TRACE["path_average"] += 1
            gaspath, wallpath, ret = self.avggaspath, self.avgwallpath, self.AVERAGE
        else:
            agas = self.segmentArea(mindoca, self.irad) - self.segmentArea(imaxdoca, self.irad)
            if agas > 0.0:
                gaspath = agas / (imaxdoca - mindoca)
            awall = self.segmentArea(mindoca, self.orad) - self.segmentArea(omaxdoca, self.orad) - agas
            if awall > 0.0:
                wallpath = awall / (omaxdoca - mindoca)
            ret = self.RANGE
        afac = self.angleFactor(dirdot)
        return ret, wallpath * afac, gaspath * afac, wirepath

    def transitLength(self, doca, dirdot):
        d = min(abs(doca), self.irad)
        tlen = 2.0 * math.sqrt(self.orad * self.orad - d * d)
        return tlen * self.angleFactor(dirdot)


# ------------------------------------------------------------------- 8. hit states and updaters (not validated)
UNUSABLE, INACTIVE, LEFT, NULL, RIGHT = -3, -2, -1, 0, 1        # WireHitState::State
ALGO = {"unknown": -1, "none": 0, "CAD": 1, "DriftANN": 2, "BkgANN": 3, "PanelDiag": 9, "Chi2": 10}
KKSH = {"TOT": 1 << 0, "AbsDrift": 1 << 1, "DriftDt": 1 << 2}   # KKSHFlag bits used here (see KKSHFlag.hh)
WHS_MASK = {"Inactive": 1 << 0, "Null": 1 << 1, "Drift": 1 << 2}


def _mask(names, table):
    m = 0
    for n in [x for x in names.split(":") if x]:
        m |= table[n]
    return m


@dataclass
class WireHitState:
    state: int = NULL
    algo: int = 0
    frozen: bool = False
    flag: int = 0
    quality: list = dfield(default_factory=lambda: [-1.0, -1.0, -1.0, -1.0])

    def active(self): return self.state > INACTIVE
    def usable(self): return self.state > UNUSABLE
    def driftConstraint(self): return self.state in (LEFT, RIGHT)
    def updateable(self, algo): return self.usable() and ((not self.frozen) or self.algo == algo)
    def constrainTOT(self): return bool(self.flag & KKSH["TOT"])
    def constrainDriftDt(self): return bool(self.flag & KKSH["DriftDt"])
    def constrainAbsDriftDt(self): return bool(self.flag & KKSH["AbsDrift"])
    def lrSign(self): return -1.0 if self.state == LEFT else (1.0 if self.state == RIGHT else 0.0)

    def isIn(self, mask):
        if self.state == INACTIVE:
            return bool(mask & WHS_MASK["Inactive"])
        if self.state in (LEFT, RIGHT):
            return bool(mask & WHS_MASK["Drift"])
        if self.state == NULL:
            return bool(mask & WHS_MASK["Null"])
        return False


class CADSHU:
    """Mu2eKinKal CADSHU (config tuple: maxdoca, maxdocaerr, minrdrift, maxrdrift, flag, allowed, freeze, diag)."""

    def __init__(self, cfg):
        self.maxdoca = _fl(cfg[0])                         # CADSHU::Config is tuple<float, float, float, float, ...>
        maxdocaerr = _fl(cfg[1])
        self.maxdvar = maxdocaerr * maxdocaerr
        self.minrdrift, self.maxrdrift = _fl(cfg[2]), _fl(cfg[3])
        self.flag = _mask(cfg[4], KKSH)
        self.allowed = _mask(cfg[5], WHS_MASK)
        self.freeze = _mask(cfg[6], WHS_MASK)

    def wireHitState(self, inp, ca, dinfo):
        w = WireHitState(inp.state, inp.algo, inp.frozen, inp.flag, list(inp.quality))
        updated = False
        if inp.updateable(ALGO["CAD"]):
            absdoca = abs(ca.doca)
            if dinfo.rDrift < self.maxrdrift and absdoca < self.maxdoca and ca.docavar > 0.0 and ca.docavar < self.maxdvar:
                if dinfo.rDrift > self.minrdrift:
                    if self.allowed & WHS_MASK["Drift"]:
                        w.state = RIGHT if ca.doca > 0.0 else LEFT
                        updated = True
                elif self.allowed & WHS_MASK["Null"]:
                    w.state = NULL
                    updated = True
            elif self.allowed & WHS_MASK["Inactive"]:
                w.state = INACTIVE
                updated = True
            if updated:
                w.algo = ALGO["CAD"]
                w.flag = self.flag
                w.frozen = w.isIn(self.freeze)
        return w


# ------------------------------------------------------------------- 9. SMatrix Cholesky (ROOT CholeskyDecomp)
def chol_decompose6(m):
    """CholeskyDecomp<double, 6>: ROOT SMatrix _decomposer<F, 6> (generated from CholeskyDecomp.h, ROOT 6.36/6.38);
    the packed L^-1 diagonal form fL[21], or None when the matrix is not positive definite."""
    dst = [0.0] * 21
    if m[0][0] <= 0.0:
        return None
    dst[0] = math.sqrt(1.0 / m[0][0])
    dst[1] = m[1][0] * dst[0]
    dst[2] = m[1][1] - dst[1] * dst[1]
    if dst[2] <= 0.0:
        return None
    dst[2] = math.sqrt(1.0 / dst[2])
    dst[3] = m[2][0] * dst[0]
    dst[4] = (m[2][1] - dst[1] * dst[3]) * dst[2]
    dst[5] = m[2][2] - (dst[3] * dst[3] + dst[4] * dst[4])
    if dst[5] <= 0.0:
        return None
    dst[5] = math.sqrt(1.0 / dst[5])
    dst[6] = m[3][0] * dst[0]
    dst[7] = (m[3][1] - dst[1] * dst[6]) * dst[2]
    dst[8] = (m[3][2] - dst[3] * dst[6] - dst[4] * dst[7]) * dst[5]
    dst[9] = m[3][3] - (dst[6] * dst[6] + dst[7] * dst[7] + dst[8] * dst[8])
    if dst[9] <= 0.0:
        return None
    dst[9] = math.sqrt(1.0 / dst[9])
    dst[10] = m[4][0] * dst[0]
    dst[11] = (m[4][1] - dst[1] * dst[10]) * dst[2]
    dst[12] = (m[4][2] - dst[3] * dst[10] - dst[4] * dst[11]) * dst[5]
    dst[13] = (m[4][3] - dst[6] * dst[10] - dst[7] * dst[11] - dst[8] * dst[12]) * dst[9]
    dst[14] = m[4][4] - (dst[10] * dst[10] + dst[11] * dst[11] + dst[12] * dst[12] + dst[13] * dst[13])
    if dst[14] <= 0.0:
        return None
    dst[14] = math.sqrt(1.0 / dst[14])
    dst[15] = m[5][0] * dst[0]
    dst[16] = (m[5][1] - dst[1] * dst[15]) * dst[2]
    dst[17] = (m[5][2] - dst[3] * dst[15] - dst[4] * dst[16]) * dst[5]
    dst[18] = (m[5][3] - dst[6] * dst[15] - dst[7] * dst[16] - dst[8] * dst[17]) * dst[9]
    dst[19] = (m[5][4] - dst[10] * dst[15] - dst[11] * dst[16] - dst[12] * dst[17] - dst[13] * dst[18]) * dst[14]
    dst[20] = m[5][5] - (dst[15] * dst[15] + dst[16] * dst[16] + dst[17] * dst[17] + dst[18] * dst[18] + dst[19] * dst[19])
    if dst[20] <= 0.0:
        return None
    dst[20] = math.sqrt(1.0 / dst[20])
    return dst


def chol_invert6(src):
    """ROOT SMatrix _inverter<F, 6>: the symmetric inverse (6x6 lists) from chol_decompose6."""
    d = [[0.0] * 6 for _ in range(6)]
    li21 = -src[1] * src[0] * src[2]
    li32 = -src[4] * src[2] * src[5]
    li31 = (src[1] * src[4] * src[2] - src[3]) * src[0] * src[5]
    li43 = -src[8] * src[9] * src[5]
    li42 = (src[4] * src[8] * src[5] - src[7]) * src[2] * src[9]
    li41 = (-src[1] * src[4] * src[8] * src[2] * src[5] + src[1] * src[7] * src[2] + src[3] * src[8] * src[5] - src[6]) * src[0] * src[9]
    li54 = -src[13] * src[14] * src[9]
    li53 = (src[13] * src[8] * src[9] - src[12]) * src[5] * src[14]
    li52 = (-src[4] * src[8] * src[13] * src[5] * src[9] + src[4] * src[12] * src[5] + src[7] * src[13] * src[9] - src[11]) * src[2] * src[14]
    li51 = (src[1] * src[4] * src[8] * src[13] * src[2] * src[5] * src[9] - src[13] * src[8] * src[3] * src[9] * src[5] - src[12] * src[4] * src[1] * src[2] * src[5] - src[13] * src[7] * src[1] * src[9] * src[2] + src[11] * src[1] * src[2] + src[12] * src[3] * src[5] + src[13] * src[6] * src[9] - src[10]) * src[0] * src[14]
    li65 = -src[19] * src[20] * src[14]
    li64 = (src[19] * src[13] * src[14] - src[18]) * src[9] * src[20]
    li63 = (-src[8] * src[13] * src[19] * src[9] * src[14] + src[8] * src[18] * src[9] + src[12] * src[19] * src[14] - src[17]) * src[5] * src[20]
    li62 = (src[4] * src[8] * src[13] * src[19] * src[5] * src[9] * src[14] - src[18] * src[8] * src[4] * src[9] * src[5] - src[19] * src[12] * src[4] * src[14] * src[5] - src[19] * src[13] * src[7] * src[14] * src[9] + src[17] * src[4] * src[5] + src[18] * src[7] * src[9] + src[19] * src[11] * src[14] - src[16]) * src[2] * src[20]
    li61 = (-src[19] * src[13] * src[8] * src[4] * src[1] * src[2] * src[5] * src[9] * src[14] + src[18] * src[8] * src[4] * src[1] * src[2] * src[5] * src[9] + src[19] * src[12] * src[4] * src[1] * src[2] * src[5] * src[14] + src[19] * src[13] * src[7] * src[1] * src[2] * src[9] * src[14] + src[19] * src[13] * src[8] * src[3] * src[5] * src[9] * src[14] - src[17] * src[4] * src[1] * src[2] * src[5] - src[18] * src[7] * src[1] * src[2] * src[9] - src[19] * src[11] * src[1] * src[2] * src[14] - src[18] * src[8] * src[3] * src[5] * src[9] - src[19] * src[12] * src[3] * src[5] * src[14] - src[19] * src[13] * src[6] * src[9] * src[14] + src[16] * src[1] * src[2] + src[17] * src[3] * src[5] + src[18] * src[6] * src[9] + src[19] * src[10] * src[14] - src[15]) * src[0] * src[20]
    d[0][0] = d[0][0] = li61 * li61 + li51 * li51 + li41 * li41 + li31 * li31 + li21 * li21 + src[0] * src[0]
    d[1][0] = d[0][1] = li61 * li62 + li51 * li52 + li41 * li42 + li31 * li32 + li21 * src[2]
    d[1][1] = d[1][1] = li62 * li62 + li52 * li52 + li42 * li42 + li32 * li32 + src[2] * src[2]
    d[2][0] = d[0][2] = li61 * li63 + li51 * li53 + li41 * li43 + li31 * src[5]
    d[2][1] = d[1][2] = li62 * li63 + li52 * li53 + li42 * li43 + li32 * src[5]
    d[2][2] = d[2][2] = li63 * li63 + li53 * li53 + li43 * li43 + src[5] * src[5]
    d[3][0] = d[0][3] = li61 * li64 + li51 * li54 + li41 * src[9]
    d[3][1] = d[1][3] = li62 * li64 + li52 * li54 + li42 * src[9]
    d[3][2] = d[2][3] = li63 * li64 + li53 * li54 + li43 * src[9]
    d[3][3] = d[3][3] = li64 * li64 + li54 * li54 + src[9] * src[9]
    d[4][0] = d[0][4] = li61 * li65 + li51 * src[14]
    d[4][1] = d[1][4] = li62 * li65 + li52 * src[14]
    d[4][2] = d[2][4] = li63 * li65 + li53 * src[14]
    d[4][3] = d[3][4] = li64 * li65 + li54 * src[14]
    d[4][4] = d[4][4] = li65 * li65 + src[14] * src[14]
    d[5][0] = d[0][5] = li61 * src[20]
    d[5][1] = d[1][5] = li62 * src[20]
    d[5][2] = d[2][5] = li63 * src[20]
    d[5][3] = d[3][5] = li64 * src[20]
    d[5][4] = d[4][5] = li65 * src[20]
    d[5][5] = d[5][5] = src[20] * src[20]
    return d


# ------------------------------------------------------- 10. symmetric matrices, fit data, residuals, weights
def zeros6():
    return [[0.0] * 6 for _ in range(6)]


def sym_add(a, b):
    return [[a[i][j] + b[i][j] for j in range(6)] for i in range(6)]


def sym_sub(a, b):
    return [[a[i][j] - b[i][j] for j in range(6)] for i in range(6)]


def sym_scale(a, s):
    return [[a[i][j] * s for j in range(6)] for i in range(6)]


def similarity_mat(m, s):
    """ROOT Similarity(SMatrix M (n x k), SMatrix<Sym> S): tmp = M * S, then the lower triangle of tmp * M^T
    (AssignSym), mirrored. Sums forward."""
    tmp = smat_mat(m, s)
    n, k = len(m), len(m[0])
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            v = _fsum([tmp[i][q] * m[j][q] for q in range(k)])
            out[i][j] = out[j][i] = v
    return out


class InversionFailure(NotImplementedError):
    pass


def fitdata_invert(vec, mat):
    """KinKal FitData::invert: InvertChol (ROOT CholeskyDecomp<6>), Bunch-Kaufman when that fails, then
    vec = mat * vec and the finiteness check."""
    d = chol_decompose6(mat)
    if d is not None:
        inv = chol_invert6(d)
    else:
        TRACE["bunch_kaufman"] += 1
        inv = bunch_kaufman_invert(mat)
        if inv is None:
            raise RuntimeError("Inversion failure")
    v = smat_vec(inv, vec)
    if not math.isfinite(inv[0][0]) or not math.isfinite(sdot(v, [1.0] * 6)):
        raise RuntimeError("Inversion failure")
    return v, inv


class FD:
    """KinKal Parameters / Weights (FitData: vec, symmetric mat)."""
    __slots__ = ("vec", "mat")

    def __init__(self, vec=None, mat=None):
        self.vec = list(vec) if vec is not None else [0.0] * 6
        self.mat = [list(r) for r in mat] if mat is not None else zeros6()

    def copy(self):
        return FD(self.vec, self.mat)

    def inverted(self):
        v, m = fitdata_invert(self.vec, self.mat)
        return FD(v, m)

    def iadd(self, o):
        self.vec = [self.vec[i] + o.vec[i] for i in range(6)]
        self.mat = sym_add(self.mat, o.mat)
        return self

    def isub(self, o):
        self.vec = [self.vec[i] - o.vec[i] for i in range(6)]
        self.mat = sym_sub(self.mat, o.mat)
        return self


class FitState:
    """KinKal FitState with its lazy parameter <-> weight conversion."""

    def __init__(self, pdata=None, wdata=None):
        self.p = pdata.copy() if pdata is not None else FD()
        self.w = wdata.copy() if wdata is not None else FD()
        self.hasP, self.hasW = pdata is not None, wdata is not None

    def pData(self):
        if not self.hasP and self.hasW:
            self.p = self.w.inverted()
            self.hasP = True
        return self.p

    def wData(self):
        if not self.hasW and self.hasP:
            self.w = self.p.inverted()
            self.hasW = True
        return self.w

    def append_params(self, pd, tdir):
        p = self.pData()
        if tdir > 0:
            p.vec = [p.vec[i] + pd.vec[i] for i in range(6)]
        else:
            p.vec = [p.vec[i] - pd.vec[i] for i in range(6)]
        p.mat = sym_add(p.mat, pd.mat)
        self.hasP, self.hasW = True, False

    def append_vec(self, v, tdir):
        p = self.pData()
        if tdir > 0:
            p.vec = [p.vec[i] + v[i] for i in range(6)]
        else:
            p.vec = [p.vec[i] - v[i] for i in range(6)]
        self.hasP, self.hasW = True, False

    def append_weights(self, wd):
        self.wData().iadd(wd)
        self.hasW, self.hasP = True, False


@dataclass
class Residual:
    value: float = 0.0
    mvar: float = -1.0
    pvar: float = -1.0
    dRdP: list = dfield(default_factory=lambda: [0.0] * 6)
    active: bool = False

    def variance(self): return self.mvar + self.pvar
    def chisq(self): return (self.value * self.value) / self.variance() if self.active else 0.0
    def nDOF(self): return 1 if self.active else 0

    def weight(self, params, varscale=1.0):
        """Residual::weight: wmat = Similarity(dRdP (6x1), 1/mvar), wvec = wmat * params + dRdP * value / mvar."""
        if not self.active:
            return FD()
        mvar = self.mvar * varscale
        rinv = 1.0 / mvar
        tmp = [self.dRdP[i] * rinv for i in range(6)]
        wmat = zeros6()
        for i in range(6):
            for j in range(i + 1):
                wmat[i][j] = wmat[j][i] = tmp[i] * self.dRdP[j]
        mv = smat_vec(wmat, params)
        wvec = [mv[i] + (self.dRdP[i] * self.value) / mvar for i in range(6)]
        return FD(wvec, wmat)


class Chisq:
    def __init__(self, chisq=0.0, ndof=0):
        self.chisq, self.ndof = chisq, ndof

    def iadd(self, o):
        self.chisq += o.chisq
        self.ndof += o.ndof

    def perNDOF(self):
        return self.chisq / self.ndof if self.ndof > 0 else -1.0

    def probability(self):
        return tmath_prob(self.chisq, self.ndof) if (self.ndof > 0 and self.chisq > 0.0) else -1.0


# ------------------------------------------------------------- 11. TMath::Prob (ROOT 6.38 mathcore, Cephes)
_kMACHEP = 1.11022302462515654042363166809e-16
_kMAXLOG = 709.782712893383973096206318587
_kBig = 4.503599627370496e15
_kBiginv = 2.22044604925031308085e-16
_kMAXLGM = 2.556348e305
_LS2PI = 0.91893853320467274178
_A = [8.11614167470508450300E-4, -5.95061904284301438324E-4, 7.93650340457716943945E-4,
      -2.77777777730099687205E-3, 8.33333333333331927722E-2]
_B = [-1.37825152569120859100E3, -3.88016315134637840924E4, -3.31612992738871184744E5,
      -1.16237097492762307383E6, -1.72173700820839662146E6, -8.53555664245765465627E5]
_C = [-3.51815701436523470549E2, -1.70642106651881159223E4, -2.20528590553854454839E5,
      -1.13933444367982507207E6, -2.53252307177582951285E6, -2.01889141433532773231E6]


def _polevl(x, a, n):
    pom = a[0]
    for i in range(1, n + 1):
        pom = pom * x + a[i]
    return pom


def _p1evl(x, a, n):
    pom = x + a[0]
    for i in range(1, n):
        pom = pom * x + a[i]
    return pom


def _lgam(x):
    if x >= math.inf:
        return math.inf
    if x < -34.0:
        raise NotImplementedError("lgam(x < -34)")
    if x < 13.0:
        z, p, u = 1.0, 0.0, x
        while u >= 3.0:
            p -= 1.0
            u = x + p
            z *= u
        while u < 2.0:
            if u == 0:
                return math.inf
            z /= u
            p += 1.0
            u = x + p
        if z < 0.0:
            z = -z
        if u == 2.0:
            return math.log(z)
        p -= 2.0
        x = x + p
        p = x * _polevl(x, _B, 5) / _p1evl(x, _C, 6)
        return math.log(z) + p
    if x > _kMAXLGM:
        return math.inf
    q = (x - 0.5) * math.log(x) - x + _LS2PI
    if x > 1.0e8:
        return q
    p = 1.0 / (x * x)
    if x >= 1000.0:
        q += ((7.9365079365079365079365e-4 * p - 2.7777777777777777777778e-3) * p + 0.0833333333333333333333) / x
    else:
        q += _polevl(p, _A, 4) / x
    return q


def _igam(a, x):
    if a <= 0:
        return 1.0
    if x <= 0:
        return 0.0
    if x > 1.0 and x > a:
        return 1.0 - _igamc(a, x)
    ax = a * math.log(x) - x - _lgam(a)
    if ax < -_kMAXLOG:
        return 0.0
    ax = math.exp(ax)
    r, c, ans = a, 1.0, 1.0
    while True:
        r += 1.0
        c *= x / r
        ans += c
        if not c / ans > _kMACHEP:
            break
    return ans * ax / a


def _igamc(a, x):
    if a <= 0:
        return 0.0
    if x <= 0:
        return 1.0
    if x < 1.0 or x < a:
        return 1.0 - _igam(a, x)
    ax = a * math.log(x) - x - _lgam(a)
    if ax < -_kMAXLOG:
        return 0.0
    ax = math.exp(ax)
    y = 1.0 - a
    z = x + y + 1.0
    c = 0.0
    pkm2, qkm2 = 1.0, x
    pkm1, qkm1 = x + 1.0, z * x
    ans = pkm1 / qkm1
    while True:
        c += 1.0
        y += 1.0
        z += 2.0
        yc = y * c
        pk = pkm1 * z - pkm2 * yc
        qk = qkm1 * z - qkm2 * yc
        if qk:
            r = pk / qk
            t = abs((ans - r) / r)
            ans = r
        else:
            t = 1.0
        pkm2, pkm1, qkm2, qkm1 = pkm1, pk, qkm1, qk
        if abs(pk) > _kBig:
            pkm2 *= _kBiginv
            pkm1 *= _kBiginv
            qkm2 *= _kBiginv
            qkm1 *= _kBiginv
        if not t > _kMACHEP:
            break
    return ans * ax


def tmath_prob(chi2, ndf):
    """TMath::Prob -> ROOT::Math::chisquared_cdf_c(x, r) = inc_gamma_c(0.5 * r, 0.5 * x) (Cephes igamc)."""
    if ndf <= 0:
        return 0.0
    if chi2 <= 0:
        return 0.0 if chi2 < 0 else 1.0
    return _igamc(0.5 * ndf, 0.5 * (chi2 - 0.0))


# --------------------------------------------------------------------------- 12. MatEnv (KinKal material DB)
class _U:
    """CLHEP units / constants as KinKal's SystemOfUnits.h / PhysicalConstants.h define them (same operations)."""
    pi = 3.14159265358979323846
    twopi = 2 * pi
    millimeter = 1.
    centimeter = 10. * millimeter
    cm3 = centimeter * centimeter * centimeter
    meter = 1000. * millimeter
    m = meter
    m2 = meter * meter
    nanosecond = 1.
    second = 1.e+9 * nanosecond
    s = second
    eplus = 1.
    e_SI = 1.602176487e-19
    coulomb = eplus / e_SI
    megaelectronvolt = 1.
    electronvolt = 1.e-6 * megaelectronvolt
    kiloelectronvolt = 1.e-3 * megaelectronvolt
    joule = electronvolt / e_SI
    MeV, eV, keV = megaelectronvolt, electronvolt, kiloelectronvolt
    kilogram = joule * second * second / (meter * meter)
    gram = 1.e-3 * kilogram
    milligram = 1.e-3 * gram
    g, mg = gram, milligram
    ampere = coulomb / second
    megavolt = megaelectronvolt / eplus
    volt = 1.e-6 * megavolt
    weber = volt * second
    henry = weber / ampere
    newton = joule / meter
    hep_pascal = newton / m2
    atmosphere = 101325 * hep_pascal
    kelvin = 1.
    mole = 1.
    Avogadro = 6.02214179e+23 / mole
    c_light = 2.99792458e+8 * m / s
    c_squared = c_light * c_light
    h_Planck = 6.62606896e-34 * joule * s
    hbar_Planck = h_Planck / twopi
    hbarc = hbar_Planck * c_light
    hbarc_squared = hbarc * hbarc
    e_squared = eplus * eplus
    electron_mass_c2 = 0.510998910 * MeV
    proton_mass_c2 = 938.272013 * MeV
    mu0 = 4 * pi * 1.e-7 * henry / m
    epsilon0 = 1. / (c_squared * mu0)
    elm_coupling = e_squared / (4 * pi * epsilon0)
    fine_structure_const = elm_coupling / hbarc
    classic_electr_radius = elm_coupling / electron_mass_c2
    alpha_rcl2 = fine_structure_const * classic_electr_radius * classic_electr_radius
    twopi_mc2_rcl2 = twopi * electron_mass_c2 * classic_electr_radius * classic_electr_radius
    STP_Temperature = 273.15 * kelvin
    STP_Pressure = 1. * atmosphere
    universe_mean_density = 1.e-25 * g / cm3


class ElmProp:
    """MatEnv ElmPropObj from an element (Z int, A double)."""

    def __init__(self, name, z, a):
        U = _U
        self.name, self.Z, self.A = name, float(z), float(a)
        k1, k2, k3, k4 = 0.0083, 0.20206, 0.0020, 0.0369
        az2 = (U.fine_structure_const * self.Z) * (U.fine_structure_const * self.Z)
        az4 = az2 * az2
        self.coulomb = (k1 * az4 + k2 + 1. / (1. + az2)) * az2 - (k3 * az4 + k4) * az4
        Lrad_light = [5.31, 4.79, 4.74, 4.71]
        Lprad_light = [6.144, 5.621, 5.805, 5.924]
        logZ3 = math.log(self.Z) / 3.
        iz = int(_cround(self.Z)) - 1
        if iz <= 3:
            Lrad, Lprad = Lrad_light[iz], Lprad_light[iz]
        else:
            Lrad, Lprad = math.log(184.15) - logZ3, math.log(1194.) - 2 * logZ3
        self.radTsai = 4 * U.alpha_rcl2 * self.Z * (self.Z * (Lrad - self.coulomb) + Lprad)
        Z3 = math.pow(self.Z, 1. / 3.)
        self.meanExciEnergy = 16. * math.pow(self.Z, 0.9) * U.eV
        self.tau0 = 0.1 * Z3 * U.MeV / U.proton_mass_c2
        self.taul = 2. * U.MeV / U.proton_mass_c2
        rate = self.meanExciEnergy / U.electron_mass_c2
        rate2 = rate * rate
        self.shell = [(1.10289e5 + 5.14781e8 * rate) * rate2, (7.93805e3 - 2.22565e7 * rate) * rate2,
                      (-9.92256e1 + 2.10823e5 * rate) * rate2]


def _read_tagged(path, tag):
    with open(path) as fh:
        lines = fh.read().split("\n")
    for i, line in enumerate(lines):
        if tag in line:
            return lines[i + 1:]
    raise ValueError(f"{tag} not found in {path}")


def _stod(t):
    return float(t)


class MaterialDB:
    """MatEnv MatDBInfo / RecoMatFactory over ElementsList.data and MaterialsList.data (the stream extraction of
    MatElementList / MatMaterialList, comment lines skipped as they skip them)."""

    def __init__(self, data_dir, elossmode=1, scatterfrac_solid=9.99999e-1, scatterfrac_gas=9.999999e-1,
                 ebrehmsfrac=None, release=KINKAL_RELEASE):
        """release: the KinKal whose DetMaterial radiative loss is used; ebrehmsfrac (default: that release's
        ElectronBrehmsFraction) must be its pair (KINKAL_RELEASES)."""
        row = release_table(release)
        if ebrehmsfrac is None:
            ebrehmsfrac = row["ebrehms"]
        if ebrehmsfrac != row["ebrehms"]:
            raise ValueError(f"ElectronBrehmsFraction {ebrehmsfrac!r} with the radiative loss of KinKal {release}: not "
                             f"a reference pair")
        self.cfg = dict(elossmode=elossmode, solid=scatterfrac_solid, gas=scatterfrac_gas, ebrehms=ebrehmsfrac,
                        release=release)
        self.elements = {}
        toks = " ".join(_read_tagged(os.path.join(data_dir, "ElementsList.data"), "Elements_list")).split()
        i = 0
        while i < len(toks):
            name, sym, z, a, niso = toks[i], toks[i + 1], int(toks[i + 2]), float(toks[i + 3]), int(toks[i + 4])
            i += 5 + 2 * niso
            self.elements[name] = (z, a)
        self.materials = {}
        lines = _read_tagged(os.path.join(data_dir, "MaterialsList.data"), "Materials_list")
        # stream semantics: a token containing '#' skips the rest of its line
        toks = []
        for line in lines:
            parts = line.split()
            if parts and "#" in parts[0]:
                continue
            toks.append(parts)
        for parts in toks:
            if not parts:
                continue
            name, dens, zeff, aeff, nc = parts[0], float(parts[1]), float(parts[2]), float(parts[3]), int(parts[4])
            k = 5
            comps = []
            for _ in range(abs(nc)):
                comps.append((float(parts[k]), parts[k + 1], int(parts[k + 2])))
                k += 3
            radlen, intlen, refidx, temp, press, state = (float(parts[k]), float(parts[k + 1]), float(parts[k + 2]),
                                                          float(parts[k + 3]), float(parts[k + 4]), parts[k + 5])
            tcut, emode = None, -1
            for t in parts[k + 6:]:
                try:
                    tcut = float(t)
                except ValueError:
                    emode = {"mpv": 0, "moyalmean": 1, "bethemean": 2}[t.lower()]
            self.materials[name] = dict(density=dens, zeff=zeff, aeff=aeff, ncomp=nc, comps=comps, radlen=radlen,
                                        intlen=intlen, temp=temp, press=press, state=state, elossmode=emode)
        self._elm, self._mtr, self._det = {}, {}, {}

    def elm(self, name):
        if name not in self._elm:
            z, a = self.elements[name]
            self._elm[name] = ElmProp(name, z, a)
        return self._elm[name]

    def mtr(self, name):
        if name not in self._mtr:
            self._mtr[name] = MtrProp(self, name)
        return self._mtr[name]

    def det(self, name):
        if name not in self._det:
            self._det[name] = DetMaterial(name, self.mtr(name), self.cfg)
        return self._det[name]


class MtrProp:
    """MatEnv MtrPropObj: element mass fractions, derived quantities (ComputeDerivedQuantities)."""

    def __init__(self, db, name):
        U = _U
        m = db.materials[name]
        self.name = name
        self.density = m["density"]
        self.radLength, self.intLength = m["radlen"], m["intlen"]
        self.elossMode = m["elossmode"]
        self.temp = m["temp"] + U.STP_Temperature
        self.pressure = m["press"] * U.atmosphere
        self.state = m["state"]
        if self.density * U.g / U.cm3 < U.universe_mean_density:
            self.density = U.universe_mean_density / (U.g / U.cm3)
        nc = m["ncomp"]
        if nc == 0:
            raise NotImplementedError("material without components")
        self.maxn = abs(nc)
        self.elements, self.fractions, self.atoms = [], [], None
        self.ncomp = 0
        if self.state == "undefined":
            raise NotImplementedError("undefined state")
        for (w, cname, iflg) in m["comps"]:
            if iflg == 0:
                if nc > 0:
                    self._add_element(db.elm(cname), w)
                else:
                    self._add_atoms(db.elm(cname), int(w))
            else:
                self._add_material(db.mtr(cname), w)

    def _add_element(self, e, frac):
        if e in self.elements:
            k = self.elements.index(e)
            self.fractions[k] += frac
        else:
            self.elements.append(e)
            self.fractions.append(frac)
        self.ncomp += 1
        if self.ncomp == self.maxn:
            self._derive()

    def _add_material(self, mat, frac):
        for e, f2 in zip(mat.elements, mat.fractions):
            if e in self.elements:
                k = self.elements.index(e)
                self.fractions[k] += frac * f2
            else:
                self.elements.append(e)
                self.fractions.append(frac * f2)
        self.ncomp += 1
        if self.ncomp == self.maxn:
            self._derive()

    def _add_atoms(self, e, n):
        if self.atoms is None:
            self.atoms = []
        self.elements.append(e)
        self.atoms.append(n)
        self.ncomp += 1
        if len(self.elements) == self.maxn:
            Amol = 0.
            for k, el in enumerate(self.elements):
                Amol += self.atoms[k] * el.A
            self.fractions = [self.atoms[k] * el.A / Amol for k, el in enumerate(self.elements)]
            self._derive()

    def _derive(self):
        U = _U
        density = self.density * U.g / U.cm3
        self.nAtoms = []
        self.totAtoms = 0.
        self.totElect = 0.
        for k, el in enumerate(self.elements):
            Ai = el.A * (U.g / U.mole)
            n = U.Avogadro * density * self.fractions[k] / Ai
            self.nAtoms.append(n)
            self.totAtoms += n
            self.totElect += n * el.Z
        self.dEdxFactor = U.twopi_mc2_rcl2 * self.totElect
        self.dEdxFactor = 10 * self.dEdxFactor / self.density
        if self.radLength < 0:
            radinv = 0.0
            for k, el in enumerate(self.elements):
                radinv += self.nAtoms[k] * el.radTsai
            self.radLength = (float(np.finfo(np.float64).max) if radinv <= 0.0 else 1. / radinv)
            self.radLength *= self.density / 10.
        # ComputeIonisationParam
        self.taul = self.elements[0].taul
        lme = 0.
        for k, el in enumerate(self.elements):
            lme += self.nAtoms[k] * el.Z * math.log(el.meanExciEnergy)
        lme /= self.totElect
        self.meanExciEnergy = math.exp(lme)
        self.shell = []
        for j in range(3):
            v = 0.
            for k, el in enumerate(self.elements):
                v += self.nAtoms[k] * el.shell[j]
            v /= self.totElect
            self.shell.append(v)
        Cd2 = 4 * U.pi * U.hbarc_squared * U.classic_electr_radius
        twoln10 = 2. * math.log(10.)
        self.cdensity = 1. + math.log(self.meanExciEnergy * self.meanExciEnergy / (Cd2 * self.totElect))
        if self.state in ("solid", "liquid"):
            ClimiS, X0valS, X1valS = [3.681, 5.215], [1.0, 1.5], [2.0, 3.0]
            icase = 0 if self.meanExciEnergy < 100. * U.keV else 1
            self.x0 = 0.2 if self.cdensity < ClimiS[icase] else 0.326 * self.cdensity - X0valS[icase]
            self.x1 = X1valS[icase]
            self.mdens = 3.0
            if len(self.elements) == 1 and self.getZ() == 1:
                self.x0, self.x1, self.mdens = 0.425, 2.0, 5.949
        if self.state == "gas":
            ClimiG = [10., 10.5, 11., 11.5, 12.25, 13.804]
            X0valG = [1.6, 1.7, 1.8, 1.9, 2.0, 2.0]
            X1valG = [4.0, 4.0, 4.0, 4.0, 4.0, 5.0]
            icase = 5
            self.x0, self.x1, self.mdens = 0.326 * self.cdensity - 2.5, 5.0, 3.
            while icase > 0 and self.cdensity < ClimiG[icase]:
                icase -= 1
            self.x0, self.x1 = X0valG[icase], X1valG[icase]
            if len(self.elements) == 1 and self.getZ() in (1., 2.):
                raise NotImplementedError("H / He gas")
            DensitySTP = self.density * U.STP_Pressure * self.temp / (self.pressure * U.STP_Temperature)
            ParCorr = math.log(self.density / DensitySTP)
            self.cdensity -= ParCorr
            self.x0 -= ParCorr / twoln10
            self.x1 -= ParCorr / twoln10
        Xa = self.cdensity / twoln10
        self.adens = twoln10 * (Xa - self.x0) / math.pow((self.x1 - self.x0), self.mdens)

    def getZ(self):
        if len(self.elements) > 1:
            z = 0.0
            for k, el in enumerate(self.elements):
                z += self.nAtoms[k] / self.totAtoms * el.Z
            return z
        return self.elements[0].Z

    def getA(self):
        if len(self.elements) > 1:
            a = 0.0
            for k, el in enumerate(self.elements):
                a += self.nAtoms[k] / self.totAtoms * el.A
            return a
        return self.elements[0].A


E_MASS = 5.10998910E-01                      # DetMaterial::e_mass_


class DetMaterial:
    """MatEnv DetMaterial: ionization (Moyal mean / MPV / Bethe mean) and radiative energy loss, their variances,
    multiple scattering (DetMaterial::scatterAngleVar) and radiation fraction."""
    _dgev = 0.153536e2
    _alpha = 1.0 / 137.036

    def __init__(self, name, mp, cfg):
        cm = 10.0
        self.name = name
        self.elossmode = mp.elossMode if mp.elossMode >= 0 else cfg["elossmode"]
        self.za = mp.getZ() / mp.getA()
        self.zeff, self.aeff = mp.getZ(), mp.getA()
        self.radthick = mp.radLength / cm / cm
        self.eexc = mp.meanExciEnergy
        self.x0, self.x1, self.delta0 = mp.x0, mp.x1, mp.dEdxFactor
        self.afactor, self.mpower, self.bigc = mp.adens, mp.mdens, mp.cdensity
        self.density = mp.density / cm / cm / cm
        self.taul = mp.taul
        self.shell = mp.shell
        self.invx0 = self.density / self.radthick
        self.chic2 = 1.57e1 * self.zeff * (self.zeff + 1) / self.aeff
        self.chia2_1 = 2.007e-5 * math.pow(self.zeff, 2.0 / 3.0)
        self.chia2_2 = 3.34 * _sq(self.zeff * self._alpha)
        self.scatterfrac = cfg["gas"] if (mp.state == "gas" and mp.density < 0.01) else cfg["solid"]
        ymax = cfg["ebrehms"]
        if KINKAL_RELEASES[cfg["release"]]["erad"] == "kinkal_v3_10":         # KinKal #236
            self.erad = (self.density / self.radthick) * (4.0 * ymax / 3.0 - 2.0 * _sq(ymax) / 3.0 +
                                                          math.pow(ymax, 3) / 3.0)
        else:
            self.erad = (self.density / self.radthick) * (4.0 * ymax - 2.0 * _sq(ymax) + math.pow(ymax, 3))
        self.eradvar = _sq(self.density / self.radthick) * (
            2.0 * _sq(ymax) / 3.0 - 4.0 * math.pow(ymax, 3) / 9.0 + math.pow(ymax, 4) / 4.0)

    @staticmethod
    def beta(mom, mass):
        return mom / math.sqrt(_sq(mom) + _sq(mass))

    @staticmethod
    def gamma(mom, mass):
        return math.sqrt(_sq(mom) + _sq(mass)) / mass

    def eloss_xi(self, beta, pathlen):
        return self._dgev * self.za * self.density * abs(pathlen) / _sq(beta)

    def densityCorrection(self, bg2):
        twoln10 = 2.0 * math.log(10.)
        x = math.log(bg2) / twoln10
        if x < self.x0:
            return self.delta0 * math.pow(10.0, 2 * (x - self.x0)) if self.delta0 > 0 else 0.
        delta = twoln10 * x - self.bigc
        if x < self.x1:
            delta += self.afactor * math.pow((self.x1 - x), self.mpower)
        return delta

    def shellCorrection(self, bg2, tau):
        bg2lim, taulim = 0.0169, 8.4146e-3
        sh, x = 0.0, 1.0
        if bg2 > bg2lim:
            for k in range(3):
                x *= bg2
                sh += self.shell[k] / x
        else:
            for k in range(2):
                x *= bg2lim
                sh += self.shell[k] / x
            sh *= math.log(tau / self.taul) / math.log(taulim / self.taul)
        return sh

    def mpv(self, mom, pathlen, mass):
        pathlen = abs(pathlen)
        beta = self.beta(mom, mass)
        gamma = self.gamma(mom, mass)
        j = 0.200
        tau = gamma - 1
        beta2 = beta * beta
        gamma2 = gamma * gamma
        bg2 = beta2 * gamma2
        xi = self.eloss_xi(beta, pathlen)
        deltap = math.log(2. * E_MASS * bg2 / self.eexc) + math.log(xi / self.eexc)
        deltap -= beta2
        deltap += j
        delta = self.densityCorrection(bg2)
        sh = self.shellCorrection(bg2, tau)
        deltap -= delta + sh
        deltap *= -xi
        return deltap

    def ionizationEnergyLoss(self, mom, pathlen, mass):
        if not mom > 0.0:
            return 0.0
        beta = self.beta(mom, mass)
        xi = self.eloss_xi(beta, pathlen)
        deltap = self.mpv(mom, pathlen, mass)
        if self.elossmode == 1:
            moyalmeanfactor = 0.57721566490153286 + math.log(2)    # + M_LN2
            return -1.0 * (abs(deltap) + xi * moyalmeanfactor)
        if self.elossmode == 2:
            raise NotImplementedError("bethemean")
        return deltap

    def ionizationEnergyLossVar(self, mom, pathlen, mass):
        """(Moyal RMS)^2: RMS = (M_PI / M_SQRT2) * xi."""
        if not mom > 0.0:
            return 0.0
        pisqrt2 = math.pi / math.sqrt(2.0)
        elrms = pisqrt2 * self.eloss_xi(self.beta(mom, mass), abs(pathlen))
        return elrms * elrms

    def energyLossVar(self, mom, pathlen, mass):
        r = self.ionizationEnergyLossVar(mom, pathlen, mass)
        if abs(mass - E_MASS) < 1e-3:
            r += _sq(mom * pathlen) * self.eradvar
        return r

    def energyLoss(self, mom, pathlen, mass):
        r = self.ionizationEnergyLoss(mom, pathlen, mass)
        if abs(mass - E_MASS) < 1e-3:
            r += -mom * pathlen * self.erad
        return r

    def radiationFraction(self, pathlen):
        return self.density * pathlen / self.radthick

    def scatterAngleVar(self, mom, pathlen, mass):
        if not mom > 0.0:
            return 1.0
        beta = self.beta(mom, mass)
        invmom2 = 1.0 / _sq(mom)
        invb2 = 1.0 / _sq(beta)
        path = abs(pathlen) * self.density
        chic2 = self.chic2 * path * invb2 * invmom2
        chia2 = self.chia2_1 * (1.0 + self.chia2_2 * invb2) * invmom2
        omega = chic2 / chia2
        vfactor = 0.5 / (1 - self.scatterfrac)
        v = vfactor * omega
        sig2factor = 1.0 / (1 + self.scatterfrac * self.scatterfrac)
        sig2 = sig2factor * chic2 * ((1 + v) * math.log(1 + v) / v - 1)
        return max(0.0, sig2)


# ------------------------------------------------------------------ 13. LoopHelix derivatives, B changes, states
def _lh_copy(self, pars=None, cov=None):
    h = LoopHelix.__new__(LoopHelix)
    h.pars = list(self.pars) if pars is None else list(pars)
    h.cov = [list(r) for r in self.cov] if cov is None else [list(r) for r in cov]
    h.mass, h.charge, h.bnom, h.trange, h.g2l, h.l2g = self.mass, self.charge, self.bnom, self.trange, self.g2l, self.l2g
    return h


def _lh_dPardXLoc(self, time):
    omval = self.omega()
    lam = self.lam()
    z = (0.0, 0.0, 1.0)
    dphi0 = [-z[i] / lam for i in range(3)]
    dt0 = [-z[i] / (omval * lam) for i in range(3)]
    return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], dphi0, dt0]


def _lh_dPardMLoc(self, time):
    omval = self.omega()
    dt = time - self.t0()
    dphi_ = omval * dt
    phival = dphi_ + self.phi0()
    sphi, cphi = math.sin(phival), math.cos(phival)
    inve2 = 1.0 / self.ebar2()
    rad, lam = self.rad(), self.lam()
    T2 = (-sphi, cphi, 0.0)
    dR = (cphi, sphi, 0.0)
    dL = (0.0, 0.0, 1.0)
    mdir = [rad * dR[i] + lam * dL[i] for i in range(3)]
    dphi0 = [T2[i] / rad + (dphi_ / lam) * dL[i] for i in range(3)]
    dt0 = [-dt * (inve2 * mdir[i] - dL[i] / lam) for i in range(3)]
    rows = [list(dR), list(dL), [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], dphi0, dt0]
    q = 1.0 / self.Q()
    return [[x * q for x in r] for r in rows]


def _lh_dPardM(self, time):
    return smat_mat(self.dPardMLoc(time), rot_matrix(self.g2l))


def _lh_dPardB(self, time, db):
    xvec = self.localPosition(time)
    mvec = self.localMomentum(time)
    dbloc = rotate(self.g2l, db)
    br = mag(self.bnom)
    zhat = (0.0, 0.0, 1.0)
    bloc = scale(zhat, br)
    newbloc = add(dbloc, bloc)
    nbr = mag(newbloc)
    ret = [0.0] * 6
    dbf = (br - nbr) / nbr
    ret[RAD] = self.rad() * dbf
    ret[LAM] = self.lam() * dbf
    ret[PHI0] = xvec[2] * (br - nbr) / br / self.lam()
    ret[T0] = 0.0
    mphi = math.atan2(mvec[1], mvec[0])
    ret[CX] = -math.sin(mphi) * ret[RAD]
    ret[CY] = math.cos(mphi) * ret[RAD]
    BxdB = divide(cross(zhat, dbloc), br)
    dx = cross(xvec, BxdB)
    dm = cross(mvec, BxdB)
    dpdx, dpdm = self.dPardXLoc(time), self.dPardMLoc(time)
    dps = [dpdx[i] + dpdm[i] for i in range(6)]
    add_ = smat_vec(dps, list(dx) + list(dm))
    return [ret[i] + add_[i] for i in range(6)]


def _lh_setBNom(self, time, newbnom):
    db = sub(newbnom, self.bnom)
    d = self.dPardB(time, db)
    self.pars = [self.pars[i] + d[i] for i in range(6)]
    self.resetBNom(newbnom)


def _lh_resetBNom(self, newbnom):
    self.bnom = tuple(newbnom)
    self.setTransforms()


def _lh_stateEstimate(self, time):
    dsdp = self.dXdPar(time) + self.dMdPar(time)
    return {"state": list(self.position3(time)) + list(self.momentum3(time)), "time": time, "mass": self.mass,
            "charge": self.charge, "cov": similarity_mat(dsdp, self.cov)}


LoopHelix.copy = _lh_copy
LoopHelix.dPardXLoc = _lh_dPardXLoc
LoopHelix.dPardMLoc = _lh_dPardMLoc
LoopHelix.dPardM = _lh_dPardM
LoopHelix.dPardB = _lh_dPardB
LoopHelix.setBNom = _lh_setBNom
LoopHelix.resetBNom = _lh_resetBNom
LoopHelix.stateEstimate = _lh_stateEstimate


def helix_with_bnom(other, bnom, tref):
    """LoopHelix(LoopHelix const& other, VEC3 const& bnom, double tref): copy, then setBNom."""
    h = other.copy()
    h.setBNom(tref, bnom)
    return h


def _pt_copy(self):
    return PTraj([p.copy() for p in self.pieces])


def _pt_front(self): return self.pieces[0]
def _pt_back(self): return self.pieces[-1]


def _pt_append(self, newpiece):
    """ParticleTrajectory::append (mass / charge check, allowremove false)."""
    if newpiece.trange[0] == newpiece.trange[1]:
        raise ValueError("PiecewiseTrajectory::append; Can't append null range traj")
    if self.pieces and not (abs(newpiece.mass - self.pieces[0].mass) <= 1e-6 and newpiece.charge == self.pieces[0].charge):
        raise ValueError("Invalid particle parameters")
    if not self.pieces:
        self.pieces.append(newpiece)
        return
    if newpiece.trange[0] < self.range()[0]:
        raise ValueError("PiecewiseTrajectory::append; range overlap")
    ip = self.nearestIndex(newpiece.trange[0])
    if ip != len(self.pieces) - 1:
        raise ValueError("PiecewiseTrajectory::append; range error")
    back = self.pieces[-1]
    tmax = max(newpiece.trange[1], back.trange[1])
    back.trange = _trange(back.trange[0], newpiece.trange[0])
    newpiece.trange = _trange(newpiece.trange[0], tmax)
    self.pieces.append(newpiece)


def _pt_prepend(self, newpiece):
    if newpiece.trange[0] == newpiece.trange[1]:
        raise ValueError("PiecewiseTrajectory::prepend; Can't prepend null range traj")
    if self.pieces and not (abs(newpiece.mass - self.pieces[0].mass) <= 1e-6 and newpiece.charge == self.pieces[0].charge):
        raise ValueError("Invalid particle parameters")
    r = self.range()
    if newpiece.trange[0] <= r[0] and newpiece.trange[1] >= r[1]:
        raise ValueError("PiecewiseTrajectory::prepend; range overlap")
    ip = self.nearestIndex(newpiece.trange[1])
    if ip != 0:
        raise ValueError("PiecewiseTrajectory::prepend; range error")
    front = self.pieces[0]
    tmin = min(newpiece.trange[0], front.trange[0])
    front.trange = _trange(newpiece.trange[1], front.trange[1])
    newpiece.trange = _trange(tmin, newpiece.trange[1])
    self.pieces.insert(0, newpiece)


def _trange(b, e):
    if b > e:
        raise ValueError("Invalid Time Range")
    return (b, e)


def _extend(r, time, forwards):
    """TimeRange::extend."""
    if forwards:
        return (r[0], time) if time > r[0] else r
    return (time, r[1]) if time < r[1] else r


def _pt_setRange(self, tr, trim=False):
    if trim:
        raise NotImplementedError("setRange with trim")
    if tr[0] > self.pieces[0].trange[1] or tr[1] < self.pieces[-1].trange[0]:
        raise ValueError("PiecewiseTrajectory::setRange; Invalid Range")
    self.pieces[0].trange = _extend(self.pieces[0].trange, tr[0], False)
    self.pieces[-1].trange = _extend(self.pieces[-1].trange, tr[1], True)


def _pt_gaps(self):
    largest = average = 0.0
    for i in range(1, len(self.pieces)):
        jt = self.pieces[i].trange[0]
        g = mag(sub(self.pieces[i - 1].position3(jt), self.pieces[i].position3(jt)))
        average += g
        if g > largest:
            largest = g
    if len(self.pieces) > 1:
        average /= (len(self.pieces) - 1)
    return largest, average


PTraj.copy = _pt_copy
PTraj.front = _pt_front
PTraj.back = _pt_back
PTraj.append = _pt_append
PTraj.prepend = _pt_prepend
PTraj.setRange = _pt_setRange
PTraj.gaps = _pt_gaps
PTraj.stateEstimate = lambda self, t: self.nearestPiece(t).stateEstimate(t)


def z_time(ptraj, zpos, thint):
    """The time the trajectory crosses zpos, at most 100 piece moves, by the release rule "ztime": "iterate",
    PiecewiseTrajectory::zTime (KinKal v3.10.0; Offline #2204 calls it in place of Mu2eKinKal::zTime), each piece's
    LoopHelix::zTime; "single", Mu2eKinKal::zTime of Offline v13_41_01, one step per piece."""
    single = _rule("ztime") == "single"
    ztime = thint
    zi = ptraj.nearestIndex(ztime)
    ntries = 0
    while True:
        old = zi
        k = ptraj.pieces[zi]
        ztime = k.zTimeSingle(zpos, ztime) if single else k.zTime(zpos, ztime)
        zi = ptraj.nearestIndex(ztime)
        ntries += 1
        if not (ntries < 100 and zi != old):
            break
    return ztime


# ------------------------------------------------------------------------------ 14. BkgANN (TMVA SOFIE)
class BkgANN:
    """Mu2eKinKal TrainBkg.hxx (TMVA SOFIE): 6 -> 12 relu -> 12 relu -> 12 relu -> 1 sigmoid, float, with OpenBLAS
    sgemm for the dense layers (row 0 of the 32-row batch): acc = sum_k x_k w_kn in k order (fused multiply-adds when
    `fma`, the OpenBLAS Haswell+ kernels), then acc + bias. The stored KalSeed _bkgqual is the check."""

    def __init__(self, path, fma=True):
        toks = open(path).read().split()
        t, i = {}, 0
        while i < len(toks):
            name, n = toks[i], int(toks[i + 1])
            t[name] = np.array([float(x) for x in toks[i + 2:i + 2 + n]], np.float32)   # f >> float (strtof)
            i += 2 + n
        self.layers = [(t["tensor_densekernel0"].reshape(6, 12), t["tensor_densebias0"]),
                       (t["tensor_dense1kernel0"].reshape(12, 12), t["tensor_dense1bias0"]),
                       (t["tensor_dense2kernel0"].reshape(12, 12), t["tensor_dense2bias0"]),
                       (t["tensor_dense3kernel0"].reshape(12, 1), t["tensor_dense3bias0"])]
        self.fma = fma

    def _dense(self, x, w, b):
        out = []
        for n in range(w.shape[1]):
            acc = f(0.0)
            for k in range(w.shape[0]):
                if self.fma:
                    acc = f(math.fma(float(x[k]), float(w[k, n]), float(acc)))
                else:
                    acc = f(acc + f(x[k] * w[k, n]))
            out.append(f(acc + b[n]))
        return out

    def infer(self, pars):
        x = [f(v) for v in pars]
        for li, (w, b) in enumerate(self.layers):
            x = self._dense(x, w, b)
            if li < 3:
                x = [v if v > 0 else f(0.0) for v in x]
        from time_cluster_reference import expf
        return f(f(1) / f(f(1) + f(expf(np.float32(-x[0])))))


# ------------------------------------------------------------------- 15. meta-iterations, hits, crossings
class MetaIter:
    """KinKal MetaIterConfig with the Mu2e updaters (makeConfig): temperature, CADSHU / BkgANNSHU, StrawXingUpdater."""

    def __init__(self, temp, cadshu=None, bkg=None, sxu=None):
        self.temp, self.cadshu, self.bkg, self.sxu = float(temp), cadshu, bkg, sxu

    def varianceScale(self):
        return (1.0 + self.temp) * (1.0 + self.temp)


class FitConfig:
    """KinKal Config from a Mu2eKinKal KinKalConfig table (FitSettings / ExtensionSettings)."""

    def __init__(self, t, bkg_path=None, fma=True):
        # KKFitSettings declares these fhicl::Atom<float>: the FHiCL values are rounded to float
        self.maxniter = int(t["MaxNIter"])
        self.dwt = _fl(t["Deweight"])
        self.convdchisq = _fl(t["ConvergenceDeltaChisq"])
        self.divdchisq = _fl(t["DivergenceDeltaChisq"])
        self.pdchisq = _fl(t["DivergenceDeltaParams"])
        self.divgap = _fl(t["DivergenceGap"])
        self.bfcorr = bool(t["BFieldCorrection"])
        self.ends = bool(t["ProcessEnds"])
        self.tol = _fl(t["BCorrTolerance"])
        self.mindtstep = float(t["MinDomainTimeStep"])
        self.minndof = int(t["MinNDOF"])
        if self.ends or "DomainMargin" in t:
            raise NotImplementedError("ProcessEnds / DomainMargin")
        cad = list(t.get("CADSHUSettings", []))
        bkg = list(t.get("BkgANNSHUSettings", []))
        sxu = list(t["StrawXingUpdaterSettings"])
        self.schedule = []
        ncad = nbkg = nsxu = 0
        for temp, names in t["MetaIterationSettings"]:
            mi = MetaIter(_fl(temp))                       # fhicl::Tuple<float, std::string>
            for name in [x for x in names.split(":") if x]:
                if name == "CADSHU":
                    mi.cadshu = CADSHU(cad[ncad])
                    ncad += 1
                elif name == "BkgANNSHU":
                    c = bkg[nbkg]
                    mi.bkg = (BkgANN(bkg_path, fma), _fl(c[1]), _mask(c[2], WHS_MASK))
                    nbkg += 1
                else:
                    raise NotImplementedError(name)
            c = sxu[nsxu]
            mi.sxu = (_fl(c[0]), _fl(c[1]), bool(c[2]))  # Tuple<float, float, bool, int>
            if len(sxu) > nsxu + 1:
                nsxu += 1
            self.schedule.append(mi)


def _ca_hint(ca):
    return (ca.d.particleToca(), ca.d.sensorToca())


def bkg_ann_state(inp, ca_d, dinfo, ch, k, bkg):
    """BkgANNSHU::wireHitState."""
    ann, cut, freeze = bkg
    w = WireHitState(inp.state, inp.algo, inp.frozen, inp.flag, list(inp.quality))
    if not inp.updateable(ALGO["BkgANN"]):
        return w
    endsign = 2.0 * (float(ch["eend"][k]) - 0.5)
    cpos = center_pos(ch, k)
    sp = ca_d.sensCA[:3]
    upos = -endsign * dot(ca_d.sdir, (sp[0] - float(cpos[0]), sp[1] - float(cpos[1]), sp[2] - float(cpos[2])))
    pars = [abs(ca_d.doca), dinfo.cDrift, math.sqrt(max(0.0, ca_d.docavar)), float(ch["dtime"][k]),
            abs(float(ch["wdist"][k]) - upos), rho(ca_d.partCA[:3])]
    out = ann.infer(pars)
    w.quality[0] = float(out)
    w.algo = ALGO["BkgANN"]
    if out < cut:
        w.state = INACTIVE
    elif w.state == INACTIVE:
        w.state = NULL
    w.frozen = w.isIn(freeze)
    return w


def center_pos(ch, k):
    """ComboHit::centerPos(): _pos - _wdist * uDir() in float."""
    wd = f(ch["wdist"][k])
    ux, uy = f(ch["udir"][k][0]), f(ch["udir"][k][1])
    p = ch["pos"][k]
    return (f(f(p[0]) - f(wd * ux)), f(f(p[1]) - f(wd * uy)), f(f(p[2]) - f(wd * f(0.0))))


class StrawHit:
    """Mu2eKinKal KKStrawHit (+ KinKal ResidualHit / Hit)."""
    TRES, DRES, LRES = 0, 1, 2

    def __init__(self, bfield, pca, ch, k, straw, index, sresp):
        self.bf, self.ch, self.k, self.straw, self.index, self.sresp = bfield, ch, k, straw, index, sresp
        self.whs = WireHitState(NULL, ALGO["none"])
        if not pca.d.usable():
            self.whs.state = UNUSABLE
        self.ca = pca
        self.dVar = 0.0
        self.dDdT = 0.0
        self.resids = [Residual(), Residual(), Residual()]
        self.weight = FD()

    def time(self): return self.ca.d.particleToca()
    def active(self): return self.whs.active()            # KKStrawHit overrides ResidualHit::active (nDOF > 0)
    def nDOF(self): return sum(r.nDOF() for r in self.resids)
    def refParams(self): return FD(self.ca.k.pars, self.ca.k.cov)

    def updateReference(self, ptraj, mi):
        wire = self.ca.s
        mtime = wire.timeAtMidpoint()
        dt = float(self.ch["dtime"][self.k])
        hint = _ca_hint(self.ca) if self.ca.d.usable() else (mtime - dt, mtime)
        pca = piecewise_ca(ptraj, wire, hint, self.ca.prec, 10)
        dz = self.straw.wmid[2] - pca.d.partCA[2]
        if (not pca.d.usable()) or abs(dz) > 100.0:
            TRACE["hit_second_pca"] += 1
            hint = (z_time(ptraj, self.straw.wmid[2], mtime - dt), mtime)
            pca = piecewise_ca(ptraj, wire, hint, self.ca.prec, 10)
            dz = self.straw.wmid[2] - pca.d.partCA[2]
            if (not pca.d.usable()) or abs(dz) > 100.0:
                self.whs.state = UNUSABLE
        self.ca = pca

    def unbiasedParameters(self):
        if self.active():
            wt = self.refParams().inverted()
            wt.isub(self.weight)
            return wt.inverted()
        return self.refParams()

    def unbiasedCA(self):
        up = self.unbiasedParameters()
        ut = self.ca.k.copy(up.vec, up.mat)
        return ClosestApproach(ut, self.ca.s, _ca_hint(self.ca), self.ca.prec)

    def fillDriftInfo(self, ca):
        if not ca.d.usable():
            return DriftInfo()
        la = lorentz_angle(ca.d, unit(ca.k.bnom))
        return self.sresp.driftInfo(self.straw.sid, ca.d.deltaT(), la)

    def updateWHS(self, mi):
        ca = self.unbiasedCA()
        if ca.d.usable():
            dinfo = self.fillDriftInfo(ca)
            if mi.cadshu is not None:
                self.whs = mi.cadshu.wireHitState(self.whs, ca.d, dinfo)
            if mi.bkg is not None:
                self.whs = bkg_ann_state(self.whs, ca.d, dinfo, self.ch, self.k, mi.bkg)
            if self.whs.driftConstraint():
                raise NotImplementedError("drift-constrained hits")
            self.dVar = DriftInfo.MAXDVAR             # not nullDriftVar (NullDriftVar flag not set)
        else:
            self.whs.algo = ALGO["unknown"]
            self.whs.state = UNUSABLE

    def setResiduals(self):
        self.resids = [Residual(), Residual(), Residual()]
        w = self.whs
        if w.active():
            if w.constrainTOT():
                tvar = float(self.ch["timevar"][self.k])
                dt = self.ca.d.deltaT() - float(self.ch["dtime"][self.k])
                self.resids[self.TRES] = Residual(dt, tvar, 0.0, list(self.ca.dTdP), True)
            if w.driftConstraint() or w.constrainAbsDriftDt():
                raise NotImplementedError("drift residuals")
            self.resids[self.DRES] = Residual(self.ca.d.doca, self.dVar, 0.0, list(self.ca.dDdP), True)

    def updateState(self, mi, first):
        if first:
            self.updateWHS(mi)
        self.setResiduals()
        self.updateWeight(mi)

    def updateWeight(self, mi):
        self.weight = FD()
        rp = self.ca.k.pars
        for r in self.resids:
            if r.active:
                self.weight.iadd(r.weight(rp, mi.varianceScale()))

    def residual(self, params, ires):
        """ResidualHit::residual(params, ires)."""
        r = self.resids[ires]
        dp = [params.vec[i] - self.ca.k.pars[i] for i in range(6)]
        u = r.value - sdot(dp, r.dRdP)
        pvar = similarity_vec(r.dRdP, params.mat)
        act = r.active
        if pvar < 0.0:
            act, pvar = False, 0.0
        return Residual(u, r.variance(), pvar, r.dRdP, act)

    def chisq(self, params):
        c, n = 0.0, 0
        for i in range(3):
            r = self.residual(params, i)
            c += r.chisq()
            n += r.nDOF()
        return Chisq(c, n)


class CaloHit:
    """Mu2eKinKal KKCaloHit."""

    def __init__(self, cluster_index, pca, tvar, wvar):
        self.cluster, self.ca, self.tvar, self.wvar = cluster_index, pca, tvar, wvar
        self.r = Residual()
        self.weight = FD()

    def time(self): return self.ca.d.particleToca()
    def active(self): return self.r.nDOF() > 0
    def refParams(self): return FD(self.ca.k.pars, self.ca.k.cov)

    def updateReference(self, ptraj, mi):
        mtime = self.ca.s.mtime
        self.ca = piecewise_ca(ptraj, self.ca.s, (mtime, mtime), self.ca.prec, 10)
        self.r = Residual(self.r.value, self.r.variance(), 0.0, self.r.dRdP, self.ca.d.usable())

    def updateState(self, mi, first):
        ppos = self.ca.d.partCA[:3]
        ax = self.ca.s
        tol = 1.0 * ax.length
        sdist = dot(sub(ppos, ax.start), ax.dir)
        edist = dot(sub(ppos, ax.end), ax.dir)
        if sdist < -tol or edist > tol:
            TRACE["calo_axis_retry"] += 1
            sspeed = dot(self.ca.k.velocity(self.ca.d.particleToca()), ax.dir)
            hint = (self.ca.d.particleToca() - 0.5 * (sdist + edist) / sspeed, ax.timeAtMidpoint())
            self.ca = ClosestApproach(self.ca.k, ax, hint, self.ca.prec)
        if self.ca.d.usable():
            totvar = self.tvar
            speed = ax.speed(self.ca.d.sensorToca())
            s2 = speed * speed
            cost = dot(self.ca.d.pdir, self.ca.d.sdir)
            cost2 = cost * cost
            sint2 = 1.0 - cost2
            if sint2 > 1e-2:
                totvar += cost2 * self.wvar / (s2 * sint2)
            else:
                ldt = ax.length / speed
                invvar2 = max(s2 * sint2 / (cost2 * self.wvar), 12 / (ldt * ldt))
                totvar += 1.0 / invvar2
            self.r = Residual(self.ca.d.deltaT(), totvar, 0.0, list(self.ca.dTdP), True)
        else:
            self.r = Residual(self.r.value, self.r.variance(), 0.0, self.r.dRdP, False)
        self.weight = FD()
        if self.r.active:
            self.weight.iadd(self.r.weight(self.ca.k.pars, mi.varianceScale()))

    def unbiasedParameters(self):
        if self.active():
            wt = self.refParams().inverted()
            wt.isub(self.weight)
            return wt.inverted()
        return self.refParams()

    def unbiasedCA(self):
        up = self.unbiasedParameters()
        ut = self.ca.k.copy(up.vec, up.mat)
        return ClosestApproach(ut, self.ca.s, _ca_hint(self.ca), self.ca.prec)

    def residual(self, params, ires=0):
        r = self.r
        dp = [params.vec[i] - self.ca.k.pars[i] for i in range(6)]
        u = r.value - sdot(dp, r.dRdP)
        pvar = similarity_vec(r.dRdP, params.mat)
        act = r.active
        if pvar < 0.0:
            act, pvar = False, 0.0
        return Residual(u, r.variance(), pvar, r.dRdP, act)

    def chisq(self, params):
        r = self.residual(params)
        return Chisq(r.chisq(), r.nDOF())


class StrawXing:
    """Mu2eKinKal KKStrawXing (+ KinKal ElementXing) with KKStrawMaterial and the MatEnv straw materials."""

    def __init__(self, hit, ca, smat, mats, straw, active=False):
        self.hit, self.ca, self.smat, self.mats, self.straw = hit, ca, smat, mats, straw
        self.toff = smat.wrad / ca.k.speed(ca.d.particleToca())
        self.active_, self.varscale = active, 1.0
        self.sxu = (0.0, -1.0, False)
        self.mx = []
        self.fparams = FD()

    def time(self): return self.ca.d.particleToca() + self.toff
    def active(self): return self.active_ or (self.hit is not None and self.hit.whs.active())

    def updateReference(self, ptraj, mi):
        ax = self.ca.s
        hint = (ax.timeAtMidpoint(), ax.timeAtMidpoint())
        if self.ca.d.usable():
            hint = _ca_hint(self.ca)
        elif self.hit is not None and self.hit.ca.d.usable():
            TRACE["xing_hint_from_hit"] += 1
            hint = _ca_hint(self.hit.ca)
        self.ca = piecewise_ca(ptraj, ax, hint, self.ca.prec, 10)

    def findXings(self):
        d = self.ca.d
        _, wall, gas, wire = self.smat.pathLengths(d.doca, d.docavar, dot(d.pdir, d.sdir), self.sxu[1])
        mx = []
        if wall > 0.0:
            mx.append((self.mats["wall"], wall))
        if gas > 0.0:
            mx.append((self.mats["gas"], gas))
        if wire > 0.0:
            mx.append((self.mats["wire"], wire))
            TRACE["wire_path"] += 1
        return mx

    def updateState(self, mi, first):
        self.mx = []
        if first:
            self.sxu = mi.sxu
            if self.sxu[1] < 0:
                raise RuntimeError("invalid updater")
            if self.sxu[0] > 0.0:
                self.active_ = abs(self.ca.d.doca) < self.sxu[0]
            self.varscale = mi.varianceScale() if self.sxu[2] else 1.0
        self.mx = self.findXings()
        self.fparams = self.parameterChange(self.varscale)

    def transitTime(self):
        d = self.ca.d
        return self.smat.transitLength(d.doca, dot(d.pdir, d.sdir)) / self.ca.k.speed(d.particleToca())

    def materialEffects(self):
        rt = self.ca.k
        E, mom, mass = rt.energy(), rt.momentum(), rt.mass
        dE = dEVar = scatvar = 0.0
        for m, plen in self.mx:
            dE += m.energyLoss(mom, plen, mass)
            dEVar += m.energyLossVar(mom, plen, mass)
            scatvar += m.scatterAngleVar(mom, plen, mass)
        dmdE = E / mom
        return dE * dmdE, dEVar * dmdE * dmdE, scatvar * mom * mom

    def radiationFraction(self):
        r = 0.0
        for m, plen in self.mx:
            r += m.radiationFraction(plen)
        return r

    def parameterChange(self, varscale):
        dm, pvar, qvar = self.materialEffects()
        rt, t = self.ca.k, self.time()
        md = rt.direction(t)
        dmom = [dm * md[0], dm * md[1], dm * md[2]]
        mm = [[pvar, 0.0, 0.0], [0.0, qvar, 0.0], [0.0, 0.0, qvar]]
        cols = [rt.direction(t, "mom"), rt.direction(t, "perp"), rt.direction(t, "phi")]   # MomBasis momdir, perpdir, phidir
        dmd = [[cols[j][i] for j in range(3)] for i in range(3)]
        dmomvar = similarity_mat(dmd, mm)
        dPdM = rt.dPardM(t)
        dp = smat_vec(dPdM, dmom)
        dmomvar = [[x * varscale for x in r] for r in dmomvar]
        return FD(dp, similarity_mat(dPdM, dmomvar))


# --------------------------------------------------------------------------- 16. effects and the Track fit
FWD, BWD = 1, -1
CONVERGED, UNCONVERGED, LOWNDOF, GAPDIV, PARDIV, CHIDIV, OUTSIDEMAP, FAILED, UNPHYSICAL, UNFIT = 0, 1, 2, 3, 4, 5, 6, 7, 8, -1


class Domain:
    def __init__(self, b, e, bnom):
        self.range = _trange(b, e)
        self.bnom = tuple(bnom)

    def begin(self): return self.range[0]
    def end(self): return self.range[1]
    def mid(self): return 0.5 * (self.range[0] + self.range[1])


class Meas:
    kind = "meas"

    def __init__(self, hit, ptraj, mi):
        self.hit = hit
        hit.updateReference(ptraj, mi)

    def time(self): return self.hit.time()
    def active(self): return self.hit.active()

    def process(self, st, tdir):
        if self.active():
            st.append_weights(self.hit.weight)

    def updateState(self, mi, first): self.hit.updateState(mi, first)
    def updateReference(self, ptraj, mi): self.hit.updateReference(ptraj, mi)
    def append(self, ptraj, tdir): pass
    def chisq(self, pdata): return self.hit.chisq(pdata)


class Mat:
    kind = "mat"

    def __init__(self, xing, ptraj, mi):
        self.x = xing
        self.nextwt = FD()
        xing.updateReference(ptraj, mi)

    def time(self): return self.x.time()
    def active(self): return self.x.active()

    def process(self, st, tdir):
        if self.x.active():
            if tdir == FWD:
                st.append_params(self.x.fparams, tdir)
                self.nextwt.iadd(st.wData())
            else:
                self.nextwt.iadd(st.wData())
                st.append_params(self.x.fparams, tdir)

    def updateState(self, mi, first):
        self.x.updateState(mi, first)
        self.nextwt = FD()

    def updateReference(self, ptraj, mi): self.x.updateReference(ptraj, mi)
    def chisq(self, pdata): return Chisq()

    def append(self, ptraj, tdir):
        if not self.x.active():
            return
        if tdir != FWD:
            raise NotImplementedError("backwards material append")
        et = self.time()
        if et < ptraj.back().trange[0]:
            raise ValueError("New piece overlaps existing")
        np_ = ptraj.back().copy()
        np_.trange = _trange(et, max(ptraj.range()[1], et + self.x.transitTime()))
        pd = self.nextwt.inverted()
        np_.pars, np_.cov = pd.vec, pd.mat
        ptraj.append(np_)


class DW:
    kind = "dw"

    def __init__(self, prev, nxt, ptraj):
        self.prev, self.next = prev, nxt
        self.prevwt, self.nextwt = FD(), FD()
        self.updateReference(ptraj, None)

    def time(self): return self.prev.end()
    def active(self): return True

    def process(self, st, tdir):
        if tdir == FWD:
            self.prevwt.iadd(st.wData())
            st.append_vec(self.dpfwd, tdir)
            self.nextwt.iadd(st.wData())
        else:
            self.nextwt.iadd(st.wData())
            st.append_vec(self.dpfwd, tdir)
            self.prevwt.iadd(st.wData())

    def updateState(self, mi, first):
        self.prevwt, self.nextwt = FD(), FD()

    def updateReference(self, ptraj, mi):
        ref = ptraj.nearestPiece(self.time() - 1e-5)
        db = sub(self.next.bnom, self.prev.bnom)
        self.dpfwd = ref.dPardB(self.time(), db)

    def chisq(self, pdata): return Chisq()

    def append(self, ptraj, tdir):
        if tdir == FWD:
            if ptraj.back().trange[0] > self.time():
                raise ValueError("DomainWall: Can't append piece")
            np_ = ptraj.back().copy()
            np_.trange = _trange(self.next.begin(), max(ptraj.range()[1], self.next.end()))
            pd = self.nextwt.inverted()
            np_.pars, np_.cov = pd.vec, pd.mat
            np_.resetBNom(self.next.bnom)
            ptraj.append(np_)
        else:
            if ptraj.front().trange[1] < self.time():
                raise ValueError("DomainWall: Can't append piece")
            np_ = ptraj.front().copy()
            np_.trange = _trange(min(ptraj.range()[0], self.prev.begin()), self.prev.end())
            pd = self.prevwt.inverted()
            np_.pars, np_.cov = pd.vec, pd.mat
            np_.resetBNom(self.prev.bnom)
            ptraj.prepend(np_)


class Status:
    def __init__(self, miter, it=0, st=UNFIT, comment=""):
        self.miter, self.iter, self.status, self.comment = miter, it, st, comment
        self.chisq = Chisq(0.0, -6)

    def usable(self): return UNFIT < self.status < LOWNDOF
    def needsFit(self): return self.status in (UNFIT, UNCONVERGED)


def range_in_tolerance(bf, k, tstart, tol):
    """BFieldMap::rangeInTolerance."""
    tpos = k.position3(tstart)
    dp = k.momentum(tstart) * tol
    vel = k.velocity(tstart)
    dBdt = bf.fieldDeriv(tpos, vel)
    d2pdt2 = mag(cross(dBdt, vel)) * CBAR * abs(float(k.charge))
    if d2pdt2 > 1e-10:
        return math.sqrt(dp / d2pdt2)
    return k.trange[1] - k.trange[0]


class Track:
    """KinKal Track<LoopHelix> (with Mu2eKinKal KKTrack's hit ordering: straw hits, calo hits; straw crossings),
    for the configuration of the trigger fits (BFieldCorrection on, unconfined domains, no end processing)."""

    def __init__(self, cfg, bf, seed, hits, xings):
        self.configs = [cfg]
        self.bf = bf
        self.history = [Status(0, 0, UNFIT, "Construction")]
        self.fittraj = None
        self.effects, self.hits, self.xings, self.domains = [], [], [], []
        detr = self.detectorRange(hits, xings, True)
        if detr is None:
            self.history.append(Status(0, 0, LOWNDOF, "No active hits or material crossings"))
            return
        sp = seed.position3(0.5 * (detr[0] + detr[1]))
        if not math.isfinite(seed.momentum()) or not all(math.isfinite(x) for x in sp):
            self.history.append(Status(0, 0, FAILED, "Non-finite seed trajectory"))
            return
        doms = []
        if not self.convertSeed(seed, detr, doms):
            return
        if self.status().needsFit():
            self.createEffects(hits, xings, doms)
            self.fit()

    def config(self): return self.configs[-1]
    def status(self): return self.history[-1]

    @staticmethod
    def detectorRange(hits, xings, active):
        tmin, tmax = float(np.finfo(np.float64).max), -float(np.finfo(np.float64).max)
        for h in hits:
            if (not active) or h.active():
                tmin, tmax = min(tmin, h.time()), max(tmax, h.time())
        for x in xings:
            if (not active) or x.active():
                tmin, tmax = min(tmin, x.time()), max(tmax, x.time())
        if tmax < tmin:
            return None
        if tmax == tmin:
            return None                                  # TimeRange(t, t) is null
        return (tmin, tmax)

    def usableField(self, pos):
        if not self.bf.inRange(pos):
            return None
        return self.bf.fieldVect(pos)

    def createDomain(self, ptraj, tstart, tend, forwards=True, rangemid=False):
        cfg = self.config()
        k = ptraj.nearestPiece(tstart)
        if self.usableField(k.position3(tstart)) is None:
            return None
        trange = max(range_in_tolerance(self.bf, k, tstart, cfg.tol), cfg.mindtstep)
        tfar = min(tstart + trange, tend) if forwards else max(tstart - trange, tend)
        if not (tfar > tstart if forwards else tfar < tstart):
            return None
        dr = (tstart, tfar) if forwards else (tfar, tstart)
        tmid = 0.5 * (dr[0] + dr[1]) if rangemid else (tstart + 0.5 * trange if forwards else tstart - 0.5 * trange)
        midpos = k.position3(tmid)
        mf = self.usableField(midpos)
        bnom = mf if mf is not None else self.bf.fieldVect(midpos)
        if mag(bnom) < ZERO_FIELD:
            raise NotImplementedError("zero-field domain")
        return Domain(dr[0], dr[1], bnom)

    def createDomains(self, ptraj, rng, doms):
        cfg = self.config()
        k0 = ptraj.nearestPiece(rng[0])
        if self.usableField(k0.position3(rng[0])) is None:
            return False
        trange = max(range_in_tolerance(self.bf, k0, rng[0], cfg.tol), cfg.mindtstep)
        tstart = rng[0] - 0.5 * trange
        while True:
            d = self.createDomain(ptraj, tstart, float(np.finfo(np.float64).max))
            if d is None:
                return False
            trange = d.range[1] - d.range[0]
            doms.append(d)
            tstart = d.end()
            if not tstart < rng[1] + 0.5 * trange:
                break
        return True

    def convertSeed(self, seed, rng, doms):
        if not self.config().bfcorr:
            raise NotImplementedError("fits without BField correction")
        if not self.createDomains(PTraj([seed]), rng, doms):
            self.history.append(Status(0, 0, OUTSIDEMAP, "Domain initialization error"))
            return False
        self.fittraj = PTraj([])
        for d in doms:
            bf = self.usableField(seed.position3(d.mid()))
            if bf is None:
                self.history.append(Status(0, 0, OUTSIDEMAP, "Seed conversion: unusable field at domain"))
                return False
            np_ = helix_with_bnom(seed, bf, d.mid())
            np_.trange = d.range
            self.fittraj.append(np_)
        return True

    def createEffects(self, hits, xings, doms):
        mi = self.config().schedule[0]
        for h in hits:
            self.effects.append(Meas(h, self.fittraj, mi))
        for x in xings:
            self.effects.append(Mat(x, self.fittraj, mi))
        for a, b in zip(doms[:-1], doms[1:]):
            if abs(a.end() - b.begin()) > 1e-10:
                raise ValueError("Invalid domains")
            self.effects.append(DW(a, b, self.fittraj))
        self.hits += list(hits)
        self.xings += list(xings)
        self.domains = sorted(self.domains + list(doms), key=lambda d: d.begin())

    def fit(self):
        for mi in self.config().schedule:
            nmeta = self.status().miter + 1
            niter = 0
            while True:
                self.history.append(Status(nmeta, niter))
                niter += 1
                try:
                    self.iterate(mi)
                except (RuntimeError, ValueError, ZeroDivisionError) as ex:
                    if isinstance(ex, NotImplementedError):
                        raise
                    self.status().status = FAILED
                    self.status().comment = str(ex)
                if not (self.status().needsFit() and self.status().iter < self.config().maxniter):
                    break
            if not self.status().usable():
                break

    def setBounds(self):
        f0 = None
        for i, e in enumerate(self.effects):
            if e.kind == "meas" and e.active():
                f0 = i
                break
        if f0 is None:
            return None
        for i in range(len(self.effects) - 1, -1, -1):
            e = self.effects[i]
            if e.kind == "meas" and e.active():
                return f0, i
        return None

    def extendDomains(self, fitrange):
        added = False
        if not self.domains:
            return False, added
        dr = (self.domains[0].begin(), self.domains[-1].end())
        if not (dr[0] <= fitrange[0] and dr[1] >= fitrange[1]):
            added = True
            if dr[0] > fitrange[0]:
                t = dr[0]
                while t > fitrange[0]:
                    d = self.createDomain(self.fittraj, t, fitrange[0] - float(np.finfo(np.float64).max), False, True)
                    if d is None:
                        return False, added
                    self.addDomain(d, BWD)
                    t = d.begin()
            if dr[1] < fitrange[1]:
                t = dr[1]
                while t < fitrange[1]:
                    d = self.createDomain(self.fittraj, t, fitrange[1] + float(np.finfo(np.float64).max), True, True)
                    if d is None:
                        return False, added
                    self.addDomain(d, FWD)
                    t = d.end()
        return True, added

    def addDomain(self, d, tdir):
        if tdir == FWD:
            prev = self.domains[-1]
            k = self.fittraj.nearestPiece(prev.end())
            dw = DW(prev, d, PTraj([k]))
            self.effects.append(dw)
            st = FitState(pdata=FD(k.pars, k.cov))
            dw.process(st, FWD)
            dw.append(self.fittraj, FWD)
            self.domains.append(d)
        else:
            nxt = self.domains[0]
            k = self.fittraj.nearestPiece(nxt.begin())
            dw = DW(d, nxt, PTraj([k]))
            self.effects.insert(0, dw)
            st = FitState(pdata=FD(k.pars, k.cov))
            dw.process(st, BWD)
            dw.append(self.fittraj, BWD)
            self.domains.insert(0, d)

    def initFitState(self, fitrange, dwt):
        fw = self.fittraj.nearestPiece(fitrange[0])
        rv = self.fittraj.nearestPiece(fitrange[1])
        s0 = FitState(wdata=FD(fw.pars, sym_scale(fw.cov, dwt)).inverted())
        s1 = FitState(wdata=FD(rv.pars, sym_scale(rv.cov, dwt)).inverted())
        # FitState::append(Weights) onto the empty default weights: 0 + w
        s0.w = FD().iadd(s0.w)
        s1.w = FD().iadd(s1.w)
        return [s0, s1]

    def iterate(self, mi):
        st = self.status()
        first = st.iter == 0
        for e in self.effects:
            e.updateState(mi, first)
        self.effects = sorted(self.effects, key=lambda e: e.time())       # std::list::sort: stable
        b = self.setBounds()
        if b is None:
            st.status = LOWNDOF
            return
        f0, r0 = b
        fitrange = (self.effects[f0].time(), self.effects[r0].time())
        if fitrange[1] - fitrange[0] == 0:
            st.status = LOWNDOF
            return
        if fitrange[0] > fitrange[1]:
            raise ValueError("Invalid Time Range")
        if self.config().bfcorr:
            ok, added = self.extendDomains(fitrange)
            if not ok:
                st.status = OUTSIDEMAP
                st.comment = "Domain extension: unusable field"
                return
            if added:
                TRACE["domains_added"] += 1
                b = self.setBounds()
                f0, r0 = b
        states = self.initFitState(fitrange, self.config().dwt / mi.varianceScale())
        prior = states[0].wData().copy()
        for i in range(f0, r0 + 1):
            e = self.effects[i]
            st.chisq.iadd(e.chisq(states[0].pData()))
            e.process(states[0], FWD)
        if st.chisq.ndof < self.config().minndof:
            st.status = LOWNDOF
            return
        for i in range(r0, f0 - 1, -1):
            self.effects[i].process(states[1], BWD)
        states[1].append_weights(prior)
        ptraj = self.initTraj(states[1], fitrange)
        for i in range(f0, r0 + 1):
            self.effects[i].append(ptraj, FWD)
        self.setStatus(ptraj)
        if st.usable():
            for d in self.domains:
                bf = self.usableField(ptraj.position3(d.mid()))
                if bf is not None:
                    d.bnom = tuple(bf)
            for e in self.effects:
                e.updateReference(ptraj, mi)
            self.fittraj = ptraj

    def initTraj(self, state, fitrange):
        front = self.fittraj.front().copy()
        pd = state.pData()
        front.pars, front.cov = list(pd.vec), [list(r) for r in pd.mat]
        for d in self.domains:
            if d.range[0] <= fitrange[0] < d.range[1]:
                front.resetBNom(d.bnom)
                break
        front.trange = fitrange
        return PTraj([front])

    def setStatus(self, ptraj):
        st = self.status()
        cfg = self.config()
        dps = []
        for piece, ref in ((ptraj.front(), None), (ptraj.back(), None)):
            if any(piece.cov[i][i] < 0.0 or math.isnan(piece.cov[i][i]) for i in range(6)):
                st.status = FAILED
                return
            s = self.fittraj.nearestPiece(0.5 * (piece.trange[0] + piece.trange[1]))
            dp = [piece.pars[i] - s.pars[i] for i in range(6)]
            wt = bunch_kaufman_invert(s.cov)               # DMAT::Invert()
            if wt is None:
                raise RuntimeError("Reference covariance uninvertible")
            dps.append(similarity_vec(dp, wt))
        dchisq = cfg.convdchisq + 1e-4
        if st.iter > 0:
            dchisq = st.chisq.perNDOF() - self.history[-2].chisq.perNDOF()
        maxgap, avggap = ptraj.gaps()
        if avggap > cfg.divgap:
            st.status = GAPDIV
        elif dps[0] > cfg.pdchisq or dps[1] > cfg.pdchisq:
            st.status = PARDIV
        elif dchisq > cfg.divdchisq:
            st.status = CHIDIV
        elif st.chisq.ndof < cfg.minndof:
            st.status = LOWNDOF
        elif abs(dchisq) < cfg.convdchisq:
            st.status = CONVERGED
        else:
            st.status = UNCONVERGED

    def extend(self, cfg):
        """Track::extend with no new hits or crossings (AddHits / AddMaterial false)."""
        if not self.status().usable():
            return
        old = self.config()
        self.configs.append(cfg)
        exr = self.fittraj.range()
        if cfg.bfcorr:
            if not old.bfcorr or old.tol != cfg.tol:
                raise NotImplementedError("domain replacement on extension")
            try:
                ok, _ = self.extendDomains(exr)
            except (RuntimeError, ValueError):
                ok = False
            if not ok:
                s = Status(0)
                s.status, s.comment = OUTSIDEMAP, "Extension error"
                self.history.append(s)
                return
        self.fit()


# ------------------------------------------------------------------ 17. LoopHelixFit driver and createSeed
def _fl(x):
    """A FHiCL value read through fhicl::Atom<float> / Sequence<float> / Tuple<float...> (rounded to float), held
    in a double."""
    return float(np.float32(float(x)))


# KKFitSettings values (all fhicl::Atom<float>, so rounded to float; read from the menu by FitContext)
KKFIT = dict(tprec=_fl(1e-4), min_nsh=5, calo_dt=_fl(-0.41), calo_posres=_fl(9.0), calo_timeres=_fl(0.5),
             calo_speed=_fl(200.0), max_calo_doca=_fl(150.0), max_calo_dt=_fl(25.0), crystal_z=200.0)
STRAW_LEVEL = 5                                   # StrawIdMask::uniquestraw


def load_straw_geometry(path, tree="kfgeom"):
    """The aligned STRAW axes and the tracker StrawProperties from a StrawHitTableDumper conditions dump (TFile
    directory `tree`, `conditions` tree: per straw sid, smidx/y/z, sdirx/y/z (Straw::_smid / _sdir of the aligned
    tracker), and the scalars strawOuterRadius, strawInnerRadius, strawWallThickness, wireRadius). The wire inputs
    keep coming from the device conditions (`run.conditions`)."""
    import uproot
    a = uproot.open(path)[f"{tree}/conditions"].arrays(library="np")
    g = {k: np.asarray(v[0]) for k, v in a.items()}
    axes = {}
    for i, sid in enumerate(g["sid"].astype(np.int64)):
        axes[int(sid)] = ((float(g["smidx"][i]), float(g["smidy"][i]), float(g["smidz"][i])),
                          (float(g["sdirx"][i]), float(g["sdiry"][i]), float(g["sdirz"][i])))
    props = {k: float(g[k]) for k in ("strawOuterRadius", "strawInnerRadius", "strawWallThickness", "wireRadius")}
    return {"axes": axes, "props": props}


class FitContext:
    """Everything a LoopHelixFit instance reads: the menu table, the field, the straw response and drift, the aligned
    straws (wire mid / dir and half length from the device conditions `cond`; the straw axes and StrawProperties
    from `straw_geom` = load_straw_geometry(...)), the straw materials, the BkgANN weights and the calorimeter
    geometry (trigger/device/calogeom.build())."""

    def __init__(self, menu_cfg, fit_label, kkbf, cond, straw_geom, data_dir, bkg_path, calo_geo, fma=True,
                 kinkal_release=KINKAL_RELEASE):
        self.release = kinkal_release
        release_table(kinkal_release)
        pro = menu_cfg["services"]["ProditionsService"]
        from trigger.device.bfield import BZ0
        g = straw_geom["props"]
        self.sresp = StrawResponse(pro["strawResponse"], StrawDrift(pro["strawDrift"], g["wireRadius"],
                                                                     g["strawOuterRadius"], BZ0))
        m = menu_cfg["physics"]["producers"][fit_label]
        if m.get("ExtrapolationSettings") is not None or m.get("STTransitSettings") is not None:
            raise NotImplementedError("LoopHelixFit with ExtrapolationSettings / STTransitSettings")
        self.mod = m
        self.fitcfg = FitConfig(m["FitSettings"], bkg_path, fma)
        self.extcfg = FitConfig(m["ExtensionSettings"], bkg_path, fma)
        self.fdir = m["FitDirection"]
        self.minp = float(m["HelixMask"]["MinHelixMom"])
        self.seed_errors = [f(x) for x in m["ModuleSettings"]["SeedErrors"]]     # fhicl::Sequence<float>
        kf = m["KKFitSettings"]
        for key, name in (("tprec", "TPOCAPrecision"), ("calo_dt", "CaloTrackerTimeOffset"),
                          ("calo_posres", "CaloPositionResolution"), ("calo_timeres", "CaloTimeResolution"),
                          ("calo_speed", "CaloPropagationSpeed"), ("max_calo_doca", "MaxCaloClusterDOCA"),
                          ("max_calo_dt", "MaxCaloClusterDt")):
            if _fl(kf[name]) != KKFIT[key]:
                raise NotImplementedError(f"KKFitSettings.{name} differs from the trigger value")
        if int(kf["MinNStrawHits"]) != KKFIT["min_nsh"] or kf["StrawHitClusterLevel"] != "none" or kf["AddHits"] \
                or kf["AddMaterial"] or not kf["MaterialCorrection"] or not kf["UseCaloCluster"] \
                or kf.get("AddCaloMaterial", False) or kf.get("SampleSurfaces"):
            raise NotImplementedError("KKFitSettings outside the transcribed trigger configuration")
        self.kkbf = kkbf
        self.cond = cond
        km = menu_cfg["services"]["GeometryService"]["KinKalMaterial"]
        db = MaterialDB(data_dir, int(km["IonizationEnergyLossMode"]), float(km["SolidScatteringFraction"]),
                        float(km["GasScatteringFraction"]), float(km["ElectronBrehmsFraction"]), kinkal_release)
        self.mats = {"wall": db.det(km["strawWallMaterialName"]), "gas": db.det(km["strawGasMaterialName"]),
                     "wire": db.det(km["strawWireMaterialName"])}
        pr = straw_geom["props"]
        self.smat = KKStrawMaterial(pr["strawOuterRadius"], pr["strawWallThickness"], pr["wireRadius"],
                                    pr["strawInnerRadius"])
        self.wire_radius, self.straw_radius = pr["wireRadius"], pr["strawOuterRadius"]
        self.calo = calo_geo
        self._straws = {}
        self.straw_axes = straw_geom["axes"]

    def straw(self, sid):
        if sid not in self._straws:
            from trkfastsim.reco.hitreco import unique_straw
            u = int(unique_straw(np.array([sid], np.int64))[0])
            st = self.cond["straw"]
            wm = (float(st["midx"][u]), float(st["midy"][u]), float(st["midz"][u]))
            wd = (float(st["dirx"][u]), float(st["diry"][u]), float(st["dirz"][u]))
            sm, sd = self.straw_axes[sid]
            self._straws[sid] = Straw(sid, wm, wd, tuple(sm), tuple(sd), float(st["hlen"][u]))
            self._straws[sid].dead = bool(st["dead"][u])
        return self._straws[sid]

    def calo_axis(self, cc, i):
        d = int(cc["disk"][i])
        org = self.calo["origin"][d]
        disp = float(self.calo["disp"])
        l = (float(cc["cog_x"][i]) + 0.0, float(cc["cog_y"][i]) + 0.0, float(cc["cog_z"][i]) + disp)
        g = (float(org[0]) + l[0], float(org[1]) + l[1], float(org[2]) + l[2])
        ff = sub(g, DETECTOR_ORIGIN)
        sipm = add(ff, (0.0, 0.0, KKFIT["crystal_z"]))
        return SensorLine(sipm, ff, float(f(cc["time"][i])) + KKFIT["calo_dt"], KKFIT["calo_speed"])

    def back_face_z(self, disk):
        """mu2eToTracker(backFaceCenter).z: origin + (((origin + o2c) + 2 * crystalHalfZLength) - origin)."""
        oz = float(self.calo["origin"][disk][2])
        bf = (oz + float(self.calo["disp"])) + 2.0 * (KKFIT["crystal_z"] / 2.0)
        return (oz + (bf - oz)) - DETECTOR_ORIGIN[2]


def helix_calo_cluster(ev, seedcol, h):
    """HelixSeed::caloCluster(): the merger's TimeCluster's calo cluster (index into CaloClusterFast, -1 for none)."""
    pid, key = h["tc"]
    if key < 0:
        return -1
    return int(ev["tc"][seedcol][key]["calo"])


def make_straw_hits(ctx, ev, ptraj, shidx):
    sh = ev["sh"]
    hits, xings, ngood = [], [], 0
    for idx in shidx:
        if int(sh["mask_level"][idx]) != STRAW_LEVEL:
            raise ValueError("KKFit: ComboHit error")
        straw = ctx.straw(int(sh["sid"][idx]))
        wline = hit_line(sh, idx, straw, ctx.sresp)
        htime = float(sh["time"][idx])
        hpos = wline.position3(htime)
        ppos = ptraj.position3(htime)
        vel = ptraj.velocity(htime)
        ptime = htime
        if vel[2] != 0:
            ptime += (hpos[2] - ppos[2]) / vel[2]
        pca = piecewise_ca(ptraj, wline, (ptime, htime), KKFIT["tprec"], 10)
        hit = StrawHit(ctx.kkbf, pca, sh, idx, straw, idx, ctx.sresp)
        hits.append(hit)
        sline = straw_line(straw, pca.d.particleToca())
        spca = piecewise_ca(ptraj, sline, _ca_hint(pca), KKFIT["tprec"], 10)
        xings.append(StrawXing(hit, spca, ctx.smat, ctx.mats, straw))
        if hit.whs.usable():
            ngood += 1
    return hits, xings, ngood >= KKFIT["min_nsh"]


def make_calo_hit(ctx, ev, icl, ptraj):
    cc = ev["cc"]
    ax = ctx.calo_axis(cc, icl)
    pmid = ax.position3(ax.timeAtMidpoint())
    zt = z_time(ptraj, pmid[2], ptraj.range()[1])
    pca = piecewise_ca(ptraj, ax, (zt, ax.mtime), KKFIT["tprec"], 10)
    if pca.d.usable() and abs(pca.d.doca) < KKFIT["max_calo_doca"] and abs(pca.d.deltaT()) < KKFIT["max_calo_dt"]:
        dz = pca.d.sensCA[2] - ax.position3(ax.mtime)[2]
        if dz > -ax.length - KKFIT["max_calo_doca"] and dz < KKFIT["max_calo_doca"]:
            return CaloHit(icl, pca, KKFIT["calo_timeres"] * KKFIT["calo_timeres"],
                           KKFIT["calo_posres"] * KKFIT["calo_posres"])
    return None


def in_detector(p):
    return rho(p) < 900.0 and abs(p[2]) < 1800


def good_fit(trk, strawhits, seed, kkbf):
    st = trk.status()
    if not st.usable():
        return False
    ft = trk.fittraj
    r = ft.range()
    t0 = z_time(ft, 0.0, 0.5 * (r[0] + r[1]))
    seg = ft.nearestPiece(t0)
    if not (seg.parameterSign() * seed.parameterSign() > 0 and seg.helicity() * seed.helicity() > 0):
        return False
    for h in strawhits:
        if h.active() and not in_detector(ft.position3(h.time())):
            return False
    dt = (r[1] - r[0]) / (100 - 1)
    for it in range(100):
        if not kkbf.inRange(ft.position3(r[0] + it * dt)):
            return False
    return True


def fit_helix(ctx, ev, seedcol, h, fdir=None):
    """LoopHelixFit::fitTrack + createSeed for one helix seed, with the rules of ctx.release: the KalSeed
    (kalart.decode_kalseeds layout, plus 'track') or None when stock writes none. Raises NotImplementedError for paths
    not transcribed."""
    with release_rules(ctx.release):
        return _fit_helix(ctx, ev, seedcol, h, fdir)


def _fit_helix(ctx, ev, seedcol, h, fdir=None):
    fdir = fdir or ctx.fdir
    sd = seed_for_fit(h, ctx.kkbf, fdir, 11, ctx.seed_errors)
    seed = sd["traj"]
    pseed = PTraj([seed.copy()])
    shidx = straw_hit_indices(h["hits"], STRAW_LEVEL)
    hits, xings, ok = make_straw_hits(ctx, ev, pseed, shidx)
    if not ok:
        return None
    calohits = []
    icl = helix_calo_cluster(ev, seedcol, h)
    if icl >= 0:
        ch = make_calo_hit(ctx, ev, icl, pseed)
        if ch is not None:
            calohits.append(ch)
    tmin, tmax = float(np.finfo(np.float64).max), -float(np.finfo(np.float64).max)
    for x in hits + calohits + xings:
        tmin, tmax = min(tmin, x.time()), max(tmax, x.time())
    seed.trange = _trange(tmin, tmax)
    trk = Track(ctx.fitcfg, ctx.kkbf, seed, hits + calohits, xings)
    trk.strawhits, trk.calohits = hits, calohits
    good = good_fit(trk, hits, seed, ctx.kkbf)
    if good and ctx.extcfg.schedule:
        trk.extend(ctx.extcfg)
        good = good_fit(trk, hits, seed, ctx.kkbf)
    if trk.fittraj is None or not good:
        return None
    flags = int(h["status"]) | FIT_FLAG["KKLoopHelix"]
    return create_seed(ctx, ev, trk, flags, sd["fitpart"])


def _fv(v):
    return tuple(f(x) for x in v)


def _fdot(a, b):
    return f(f(f(a[0] * b[0]) + f(a[1] * b[1])) + f(a[2] * b[2]))


def _fsub(a, b):
    return tuple(f(a[i] - b[i]) for i in range(3))


def _fscale(v, s):
    return tuple(f(s * v[i]) for i in range(3))


def _fcross(a, b):
    return (f(f(a[1] * b[2]) - f(b[1] * a[2])), f(f(a[2] * b[0]) - f(b[2] * a[0])), f(f(a[0] * b[1]) - f(b[0] * a[1])))


def _wire_phi(ppoca, mid, d):
    """atan2f of the perpendicular offset around a line WRT z, signed radially outwards (TrkStrawHitSeed / TrkStraw)."""
    from cal_helix_reference import atan2f
    zdir = (f(0.0), f(0.0), f(1.0))
    delta = _fsub(ppoca, mid)
    dw = _fdot(delta, d)
    cperp = _fsub(delta, _fscale(d, dw))
    raddir = _fcross(d, zdir)
    if _fdot(raddir, mid) < 0.0:
        raddir = _fscale(raddir, f(-1.0))
    return atan2f(_fdot(cperp, raddir), _fdot(cperp, zdir)), cperp


def create_seed(ctx, ev, trk, seedflag, fitpart):
    """KKFit::createSeed (SaveTrajectory T0, no hit calibrations, no intersections)."""
    st = trk.status()
    fl = seedflag
    bits = {"kalmanOK": 1 << 5, "seedOK": 1 << 4, "FitOK": 1 << 15, "kalmanConverged": 1 << 12, "MatCorr": 1 << 13,
            "BFCorr": 1 << 14}
    if st.usable():
        fl |= bits["kalmanOK"] | bits["seedOK"] | bits["FitOK"]
    else:
        fl &= ~(bits["kalmanOK"] | bits["seedOK"] | bits["FitOK"])
    if st.status == CONVERGED:
        fl |= bits["kalmanConverged"]
    fl |= bits["MatCorr"] | bits["BFCorr"]
    if _rule("clear_extrap_flags"):         # Offline v13_52_00: clear ExtrapFailed, RangedOut (no extrapolation here)
        fl &= ~((1 << 28) | (1 << 29))
    ft = trk.fittraj
    t0val = ft.t0()
    t0piece = ft.nearestPiece(t0val)
    maxgap, avggap = ft.gaps()
    ks = {"particle": fitpart, "status": fl, "chisq": f(st.chisq.chisq), "ndof": st.chisq.ndof,
          "fitcon": f(st.chisq.probability()), "maxgap": f(maxgap), "avggap": f(avggap), "dtol": f(0.0)}
    sh = ev["sh"]
    H = {k: [] for k in ("index", "sid", "eend", "flag", "kkshflag", "ambig", "algo", "frozen", "bkgqual", "signqual",
                         "driftqual", "chi2qual", "ptoca", "stoca", "rdoca", "rdocavar", "rdt", "rtocavar", "udoca",
                         "udocavar", "udt", "utocavar", "rupos", "uupos", "rdrift", "cdrift", "sderr", "uderr", "dvel",
                         "lang", "utresid", "utresidmvar", "utresidpvar", "udresid", "udresidmvar", "udresidpvar",
                         "ulresid", "ulresidmvar", "ulresidpvar", "rtresid", "rtresidmvar", "rtresidpvar", "rdresid",
                         "rdresidmvar", "rdresidpvar", "rlresid", "rlresidmvar", "rlresidpvar", "ustrawdist",
                         "ustrawphi", "uwirephi", "wdot", "upoca")}
    for hit in trk.strawhits:
        k = hit.k
        r = hit.ca.d
        uca = hit.unbiasedCA()
        u = uca.d
        up = hit.unbiasedParameters()
        ures = [hit.residual(up, i) for i in range(3)]
        rres = hit.resids
        dinfo = hit.fillDriftInfo(hit.ca)
        w = hit.whs
        endsign = 2.0 * (float(sh["eend"][k]) - 0.5)
        flag = int(sh["flag"][k]) | (1 << 22) | ((1 << 16) if w.active() else 0)
        kf = w.flag | ((1 << 21) if ures[1].active else 0) | ((1 << 22) if ures[0].active else 0) | (
            (1 << 23) if ures[2].active else 0)
        cpos = center_pos(sh, k)
        rupos = -endsign * dot(r.sdir, sub(r.sensCA[:3], tuple(float(x) for x in cpos)))
        uupos = -endsign * dot(u.sdir, sub(u.sensCA[:3], tuple(float(x) for x in cpos)))
        ppoca = _fv(u.partCA[:3])
        uwirephi, _ = _wire_phi(ppoca, _fv(hit.straw.wmid), _fv(hit.straw.wdir))
        ustrawphi, cperp = _wire_phi(ppoca, _fv(hit.straw.smid), _fv(hit.straw.sdir))
        vals = dict(index=hit.index, sid=int(sh["sid"][k]), eend=int(sh["eend"][k]), flag=flag, kkshflag=kf,
                    ambig=w.state, algo=w.algo, frozen=int(w.frozen), bkgqual=w.quality[0], signqual=w.quality[1],
                    driftqual=w.quality[2], chi2qual=w.quality[3], ptoca=r.particleToca(), stoca=r.sensorToca(),
                    rdoca=f(r.doca) * endsign, rdocavar=r.docavar, rdt=r.deltaT(), rtocavar=r.tocavar,
                    udoca=f(u.doca) * endsign, udocavar=u.docavar, udt=u.deltaT(), utocavar=u.tocavar,
                    rupos=rupos, uupos=uupos, rdrift=dinfo.rDrift, cdrift=dinfo.cDrift,
                    sderr=dinfo.signedDriftError, uderr=dinfo.unsignedDriftError, dvel=dinfo.driftVelocity,
                    lang=dinfo.LorentzAngle, ustrawdist=np.sqrt(_fdot(cperp, cperp)), ustrawphi=ustrawphi,
                    uwirephi=uwirephi, wdot=dot(u.pdir, hit.straw.wdir), upoca=np.array(ppoca, np.float32))
        for nm, rr in (("ut", ures[0]), ("ud", ures[1]), ("ul", ures[2]), ("rt", rres[0]), ("rd", rres[1]),
                       ("rl", rres[2])):
            vals[nm + "resid"], vals[nm + "residmvar"], vals[nm + "residpvar"] = rr.value, rr.mvar, rr.pvar
        for key in H:
            H[key].append(vals[key])
    ks["hits"] = {k: (np.array(v) if k == "upoca" else np.array(v, np.int64 if k in (
        "index", "sid", "eend", "flag", "kkshflag", "ambig", "algo", "frozen") else np.float32)) for k, v in H.items()}
    chit = {"cluster": -1}
    if trk.calohits:
        c = trk.calohits[0]
        ca = c.ca.d
        disk = int(ev["cc"]["disk"][c.cluster])
        clen = f(ctx.back_face_z(disk) - ca.sensCA[2])
        trklen = f(float(clen) / c.ca.k.direction(ca.particleToca())[2])
        uca = c.unbiasedCA().d
        tres = c.residual(c.unbiasedParameters())
        chit = {"cluster": c.cluster, "flag": ((1 << 16) | (1 << 17)) if c.active() else 0, "cdepth": clen,
                "trkdepth": trklen, "rdoca": f(ca.doca), "rptoca": f(ca.partCA[3]), "rtocavar": f(ca.tocavar),
                "rdt": f(ca.deltaT()), "udoca": f(uca.doca), "uptoca": f(uca.partCA[3]), "utocavar": f(uca.tocavar),
                "udt": f(uca.deltaT()), "tresid": f(tres.value), "tresidmvar": f(tres.mvar), "tresidpvar": f(tres.pvar),
                "cpos": np.array(_fv(ca.sensCA[:3]), np.float32),
                "tmom": np.array(_fv(c.ca.k.momentum3(ca.particleToca())), np.float32)}
    ks["chit"] = chit
    S = {k: [] for k in ("sid", "flag", "pcalc", "poca", "doca", "docavar", "toca", "dirdot", "gaspath", "wallpath",
                         "wirepath", "radlen", "dmom", "phi")}
    for x in trk.xings:
        d = x.ca.d
        fl2 = (1 << 4) if x.straw.dead else 0
        if x.active():
            fl2 |= 1
        if x.hit is not None:
            fl2 |= 2
            if x.hit.whs.active():
                fl2 |= 4
            if x.hit.whs.driftConstraint():
                fl2 |= 8
        dm, _, _ = x.materialEffects()
        pc, wall, gas, wire = x.smat.pathLengths(d.doca, d.docavar, dot(d.pdir, d.sdir), x.sxu[1])
        phi_, _ = _wire_phi(_fv(d.partCA[:3]), _fv(d.sensCA[:3]), _fv(d.sdir))
        for key, v in (("sid", x.straw.sid), ("flag", fl2), ("pcalc", pc), ("poca", _fv(d.sensCA[:3])), ("doca", d.doca),
                       ("docavar", d.docavar), ("toca", d.particleToca()), ("dirdot", dot(d.pdir, d.sdir)),
                       ("gaspath", gas), ("wallpath", wall), ("wirepath", wire), ("radlen", x.radiationFraction()),
                       ("dmom", dm), ("phi", phi_)):
            S[key].append(v)
    ks["straws"] = {k: (np.array(v, np.float32) if k == "poca" else np.array(v, np.int64 if k in (
        "sid", "flag", "pcalc") else np.float32)) for k, v in S.items()}
    se = t0piece.stateEstimate(t0val)
    cov21 = [se["cov"][i][j] for i in range(6) for j in range(i + 1)]
    ks["segments"] = [{"tmin": t0piece.trange[0], "tmax": t0piece.trange[1], "bnom": np.array(t0piece.bnom),
                       "state": np.array(se["state"]), "time": t0val, "mass": t0piece.mass, "charge": t0piece.charge,
                       "cov": np.array(cov21), "dflt": 0.0}]
    ks["track"] = trk
    return ks


# ------------------------------------------------------- 18. SMatrix Bunch-Kaufman inversion (MatrixInversion.icc)
def bunch_kaufman_invert(m):
    """ROOT Inverter<idim>::InvertBunchKaufman on a MatRepSym (lower triangle packed row-wise, 1-based (i, j) at
    i*(i-1)/2 + j-1), pointer arithmetic transcribed as indices. Returns the 6x6 inverse or None (ifail)."""
    nrow = len(m)
    a = [m[i][j] for i in range(nrow) for j in range(i + 1)]
    x = [0.0] * nrow
    piv = [i + 1 for i in range(nrow)]
    alpha = .6404
    A = lambda i, j: i * (i - 1) // 2 + j - 1
    j = 1
    s = 1
    while j < nrow:
        mjj = A(j, j)
        lam = 0.0
        pivrow = j + 1
        ip = A(j + 1, j)
        i = j + 1
        while i <= nrow:
            if abs(a[ip]) > lam:
                lam = abs(a[ip])
                pivrow = i
            ip += i
            i += 1
        if lam == 0:
            if a[mjj] == 0:
                return None
            s = 1
            a[mjj] = 1.0 / a[mjj]
        else:
            if abs(a[mjj]) >= lam * alpha:
                s, pivrow = 1, j
            else:
                sigma = 0.0
                ip = A(pivrow, j)
                for k in range(j, pivrow):
                    if abs(a[ip]) > sigma:
                        sigma = abs(a[ip])
                    ip += 1
                if abs(a[mjj]) >= alpha * lam * (lam / sigma):
                    s, pivrow = 1, j
                elif abs(a[A(pivrow, pivrow)]) >= alpha * sigma:
                    s = 1
                else:
                    s = 2
            if pivrow == j or s == 1:
                piv[j - 1] = pivrow
                if pivrow != j:
                    ip = A(pivrow, j) + 1
                    for i in range(j + 1, pivrow):
                        t1 = a[A(i, j)]
                        a[A(i, j)] = a[ip]
                        a[ip] = t1
                        ip += 1
                    t1 = a[mjj]
                    a[mjj] = a[A(pivrow, pivrow)]
                    a[A(pivrow, pivrow)] = t1
                    ip = A(pivrow + 1, j)
                    iq = ip + pivrow - j
                    i = pivrow + 1
                    while i <= nrow:
                        t1 = a[iq]
                        a[iq] = a[ip]
                        a[ip] = t1
                        ip += i
                        iq += i
                        i += 1
                if a[mjj] == 0:
                    return None
                a[mjj] = 1.0 / a[mjj]
                t2 = a[mjj]
                for i in range(j + 1, nrow + 1):
                    t1 = a[A(i, j)] * t2
                    ip = A(i, j) + 1
                    for k in range(j + 1, i + 1):
                        a[ip] -= t1 * a[A(k, j)]
                        ip += 1
                ip = A(j + 1, j)
                i = j + 1
                while i <= nrow:
                    a[ip] *= t2
                    ip += i
                    i += 1
            else:
                piv[j - 1] = -pivrow
                piv[j] = 0
                if j + 1 != pivrow:
                    ip = A(pivrow, j + 1) + 1
                    for i in range(j + 2, pivrow):
                        t1 = a[A(i, j + 1)]
                        a[A(i, j + 1)] = a[ip]
                        a[ip] = t1
                        ip += 1
                    t1 = a[mjj + j + 1]
                    a[mjj + j + 1] = a[A(pivrow, pivrow)]
                    a[A(pivrow, pivrow)] = t1
                    t1 = a[mjj + j]
                    a[mjj + j] = a[A(pivrow, j)]
                    a[A(pivrow, j)] = t1
                    ip = A(pivrow + 1, j + 1)
                    iq = ip + pivrow - (j + 1)
                    i = pivrow + 1
                    while i <= nrow:
                        t1 = a[iq]
                        a[iq] = a[ip]
                        a[ip] = t1
                        ip += i
                        iq += i
                        i += 1
                t2 = a[mjj] * a[mjj + j + 1] - a[mjj + j] * a[mjj + j]
                t2 = 1. / t2
                t1 = a[mjj]
                a[mjj] = a[mjj + j + 1] * t2
                a[mjj + j + 1] = t1 * t2
                a[mjj + j] = -a[mjj + j] * t2
                if j < nrow - 1:
                    for i in range(j + 2, nrow + 1):
                        ip = A(i, j)
                        t1 = a[ip] * a[mjj] + a[ip + 1] * a[mjj + j]
                        t2 = a[ip] * a[mjj + j] + a[ip + 1] * a[mjj + j + 1]
                        for k in range(j + 2, i + 1):
                            ipk = A(i, k)
                            iq = A(k, j)
                            a[ipk] -= t1 * a[iq] + t2 * a[iq + 1]
                    for i in range(j + 2, nrow + 1):
                        ip = A(i, j)
                        t1 = a[ip] * a[mjj] + a[ip + 1] * a[mjj + j]
                        a[ip + 1] = a[ip] * a[mjj + j] + a[ip + 1] * a[mjj + j + 1]
                        a[ip] = t1
        j += s
    if j == nrow:
        mjj = A(j, j)
        if a[mjj] == 0:
            return None
        a[mjj] = 1.0 / a[mjj]

    def column(jj, off):
        """x <- column jj-off below the diagonal; A(i, jj-off) = -sum; returns the dot for the diagonal update."""
        ip = A(jj + 1, jj) - off
        i = 0
        while i < nrow - jj:
            x[i] = a[ip]
            ip += 1 + jj + i
            i += 1
        for i in range(jj + 1, nrow + 1):
            t2 = 0.0
            ip = A(i, jj) + 1
            k = 0
            while k <= i - jj - 1:
                t2 += a[ip] * x[k]
                ip += 1
                k += 1
            ip += i - 1
            while k < nrow - jj:
                t2 += a[ip] * x[k]
                ip += 1 + jj + k
                k += 1
            a[A(i, jj) - off] = -t2
        t2 = 0.0
        ip = A(jj + 1, jj) - off
        k = 0
        while k < nrow - jj:
            t2 += x[k] * a[ip]
            ip += 1 + jj + k
            k += 1
        return t2

    j = nrow
    while j >= 1:
        mjj = A(j, j)
        if piv[j - 1] > 0:
            s = 1
            if j < nrow:
                a[mjj] -= column(j, 0)
        else:
            s = 2
            if j < nrow:
                a[mjj] -= column(j, 0)
                t2 = 0.0
                ip = A(j + 1, j) - 1
                i = j + 1
                while i <= nrow:
                    t2 += a[ip] * a[ip + 1]
                    ip += i
                    i += 1
                a[mjj - 1] -= t2
                a[mjj - j] -= column(j, 1)
        pivrow = -piv[j - 2] if piv[j - 1] == 0 else piv[j - 1]
        ip = A(pivrow, j) + 1
        for i in range(j + 1, pivrow):
            t1 = a[A(i, j)]
            a[A(i, j)] = a[ip]
            a[ip] = t1
            ip += 1
        t1 = a[mjj]
        a[mjj] = a[A(pivrow, pivrow)]
        a[A(pivrow, pivrow)] = t1
        if s == 2:
            t1 = a[mjj - 1]
            a[mjj - 1] = a[A(pivrow, j - 1)]
            a[A(pivrow, j - 1)] = t1
        ip = A(pivrow + 1, j)
        iq = ip + pivrow - j
        i = pivrow + 1
        while i <= nrow:
            t1 = a[iq]
            a[iq] = a[ip]
            a[ip] = t1
            ip += i
            iq += i
            i += 1
        j -= s
    out = [[0.0] * nrow for _ in range(nrow)]
    for i in range(1, nrow + 1):
        for jj in range(1, i + 1):
            out[i - 1][jj - 1] = out[jj - 1][i - 1] = a[A(i, jj)]
    return out
