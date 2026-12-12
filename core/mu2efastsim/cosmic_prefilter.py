"""Cosmic pre-filter: decide, before Geant4, which CRY primaries can reach a detector (g4fastsim plan step P6).

The stock extracted cosmic chain spends most of its Geant4 time on cosmics that never reach a detector: the
`PrimaryFilter` (Offline `DetectorStepFilter`: trk OR calo OR CRV steps) rejects about 95 % of the generated events
after they have been tracked through the hall and the overburden. This module predicts, from the CRY GenParticles
alone, whether an event is worth simulating, with straight-line transport and a mean-range check through the GDML
world. Everything is a parameter (decision D6): the loss of accepted events and the Geant4 time saved are measured as
functions of them (`cosmic_prefilter_scan`), and the operating point is chosen per campaign.

Decision for one primary (an event is simulated when any of its primaries is kept):

* **Envelopes.** Each detector term (`trk`, `calo`, `crv`, the three terms of `PrimaryFilter`) is a list of
  envelopes read from the job's own GDML by placed-volume name (`envelopes_from_gdml`; `EXTRACTED_SELECTION` for the
  extracted geometry: `TrackerMother`, `CaloDisk_<n>`, `CRSmother_CRV_<sector>`). A tube or polycone placed along a
  principal axis becomes a solid cylinder (rmin ignored); anything else becomes the global axis-aligned box of its
  whole subtree.
* **Geometry (margin).** For every primary and envelope, `required_margin` gives the smallest margin m (mm) for which
  the forward straight line meets the envelope grown by m (a box grown by m on every face, a cylinder by m in radius
  and half-length); m < 0 means the line passes at least |m| inside. It is exact for boxes (pairwise slab bounds) and
  a convex one-dimensional minimisation for cylinders, so a margin scan is a threshold on one number per term.
* **Range (muons).** For a muon whose line meets a term's envelope grown by the margin, the material column from the
  generator point to the entry point (`world.PieceSet.column`, plus air for the rest of the path) is converted to a
  concrete-equivalent length (each material scaled by its mean dE/dx relative to CONCRETE_MARS at `P_REF`), and the
  kinetic energy left at the entry is read from a CSDA range table of the full mean dE/dx (`eloss.dedx_restricted`
  without cut). The muon passes when that energy is at least `min_muon_ke_mev` (None: no range check). No energy-loss
  fluctuations, multiple scattering, radiative losses or decays: the margin and the energy threshold are the knobs that
  absorb them, and the scan measures what they miss.
* **Non-muons** (gamma, e+-, n, p, pi+-): `nonmuon="always"` keeps every event with a non-muon primary;
  `"threshold"` keeps a non-muon whose kinetic energy is at least `nonmuon_min_ke_mev` and, when `nonmuon_margin_mm`
  is set, whose line also meets an envelope grown by that margin.

Precision: `dtype=np.float32` or `np.float64` sets the floating type of the geometry and the range arithmetic (the
range table itself is built in float64 and read with linear interpolation). Inputs are cast to it.
"""
from dataclasses import asdict, dataclass, field
import re
import warnings
import xml.etree.ElementTree as ET

import numpy as np

from hepsimkernels import reach
from hepsimkernels.device import shapes

from . import eloss, materials
from . import world as world_mod

TERMS = ("trk", "calo", "crv")
EXTRACTED_SELECTION = {"trk": (r"TrackerMother",), "calo": (r"CaloDisk_\d+",), "crv": (r"CRSmother_CRV_\w+",)}
SUBSEGMENT_MM = 2000.0           # longest piece of a path handed to world.PieceSet.column (see Prefilter.column_eq)
DEVICE_SEGMENTS = 1 << 18          # device_features: most sub-segments per world_jax.column_grid call (memory bound)
T_MAX = reach.T_MAX              # mm: longest straight path considered (the CRY world box is ~2.4e5 mm wide)
P_REF = 500.0                    # MeV/c: momentum at which each material's dE/dx is scaled to concrete
REF_MATERIAL = materials.CONCRETE_MARS
TK_TABLE_MIN = reach.TK_TABLE_MIN   # MeV: range table start (range linear to zero below, Bethe is not valid there)
TK_TABLE_MAX = reach.TK_TABLE_MAX
CYL_ITERATIONS = reach.CYL_ITERATIONS   # ternary-search steps of the cylinder margin (T_MAX * (2/3)**64 ~ 5e-6 mm)
CYL_EXACT_UP_TO = 1.0e4          # mm: cylinder margins are exact up to here; beyond, the bounding-box margin (a lower
                                 # bound) is kept, so margins above this value are not supported for cylinders
MUON = 13
NONMUON_POLICIES = ("always", "threshold")
MASS = {11: 0.51099895, 13: eloss.MMU, 22: 0.0, 211: 139.57039, 321: 493.677, 2112: 939.56542, 2212: 938.27209}


# ----------------------------------------------------------------------------------------------- envelopes
@dataclass(frozen=True)
class Envelope:
    """One detector envelope in the global frame. axis = -1: the box [lo, hi]; axis 0/1/2: a solid cylinder along
    that global axis (center, radius, half-length), with lo/hi its bounding box."""
    name: str
    term: str
    lo: tuple
    hi: tuple
    axis: int = -1
    center: tuple = (0.0, 0.0, 0.0)
    radius: float = 0.0
    half: float = 0.0

    def __post_init__(self):
        if self.axis not in (-1, 0, 1, 2):
            raise ValueError("axis must be -1 (box) or 0, 1, 2 (cylinder)")
        if np.shape(self.lo) != (3,) or np.shape(self.hi) != (3,) or np.any(np.asarray(self.lo) > self.hi):
            raise ValueError(f"envelope {self.name}: invalid bounds")
        if self.axis >= 0 and not (self.radius > 0 and self.half > 0):
            raise ValueError(f"envelope {self.name}: cylinder needs radius > 0 and half > 0")

    @classmethod
    def box(cls, name, term, lo, hi):
        return cls(name, term, tuple(map(float, lo)), tuple(map(float, hi)))

    @classmethod
    def cylinder(cls, name, term, center, axis, radius, half):
        c = np.asarray(center, float)
        h = np.full(3, float(radius))
        h[axis] = float(half)
        return cls(name, term, tuple(c - h), tuple(c + h), int(axis), tuple(c), float(radius), float(half))


_strip = world_mod._strip        # GDML name without its 0x pointer suffix (hep-simkernels world)


def _mm(solid):
    unit = solid.get("lunit", "mm")
    if unit != "mm":
        raise ValueError(f"solid {solid.get('name')}: lunit {unit!r} (only mm is supported)")


def _tube_frame(solid):
    """(rmax, zmin, zmax) of a tube or polycone in its own frame, else None."""
    if solid.tag == "tube":
        _mm(solid)
        z = float(solid.get("z"))
        return float(solid.get("rmax")), -0.5 * z, 0.5 * z
    if solid.tag == "polycone":
        _mm(solid)
        planes = solid.findall("zplane")
        if not planes:
            return None
        zs = [float(p.get("z")) for p in planes]
        return max(float(p.get("rmax")) for p in planes), min(zs), max(zs)
    return None


def _corners(solid, solids, R, t):
    """Global corners of a solid's bounding box (box, xtru and booleans through world._pieces_of; tube, polycone)."""
    tube = _tube_frame(solid)
    if tube is not None:
        r, z0, z1 = tube
        loc = np.array([[x, y, z] for x in (-r, r) for y in (-r, r) for z in (z0, z1)])
        return loc @ R.T + t
    if solid.tag in ("box", "xtru"):
        _mm(solid)
    pieces = world_mod._pieces_of(solid, solids, R, t, "")
    if not pieces:
        warnings.warn(f"solid {solid.get('name')} ({solid.tag}) unsupported; left out of the envelope bounding box")
        return np.empty((0, 3))
    return np.vstack([np.vstack([q[2], q[3]]) for q in pieces])


def envelopes_from_gdml(gdml_path, selection=EXTRACTED_SELECTION):
    """Envelopes of the placed volumes whose names (pointer suffix stripped) fully match a pattern of `selection`
    ({term: (regex, ...)}). A matched volume is not descended into. A tube or polycone whose axis is a global
    principal axis becomes a cylinder; any other volume becomes the bounding box of its own solid and of every solid
    below it. Raises if a term matches nothing."""
    root = ET.parse(gdml_path).getroot()
    vols = {v.get("name"): v for v in root.find("structure").findall("volume")}
    solids = {s.get("name"): s for s in root.find("solids")}
    pats = [(term, re.compile(p)) for term, ps in selection.items() for p in ps]
    out = []

    def solid_of(lv):
        return solids[vols[lv].find("solidref").get("ref")]

    def subtree_corners(lv, R, t, acc):
        for pv in vols[lv].findall("physvol"):
            child = pv.find("volumeref").get("ref")
            R2, t2 = _placement(pv, R, t)
            acc.append(_corners(solid_of(child), solids, R2, t2))
            subtree_corners(child, R2, t2, acc)

    def envelope(name, term, lv, R, t):
        s = solid_of(lv)
        tube = _tube_frame(s)
        if tube is not None:
            ax = R[:, 2]
            a = int(np.argmax(np.abs(ax)))
            if abs(abs(ax[a]) - 1.0) < 1e-9:
                r, z0, z1 = tube
                return Envelope.cylinder(name, term, R @ np.array([0.0, 0.0, 0.5 * (z0 + z1)]) + t, a, r,
                                         0.5 * (z1 - z0))
        acc = [_corners(s, solids, R, t)]
        subtree_corners(lv, R, t, acc)
        pts = np.vstack(acc)
        if not len(pts):
            raise ValueError(f"envelope {name}: no supported solid in its subtree")
        return Envelope.box(name, term, pts.min(0), pts.max(0))

    def walk(lv, R, t):
        for pv in vols[lv].findall("physvol"):
            child = pv.find("volumeref").get("ref")
            R2, t2 = _placement(pv, R, t)
            name = _strip(child)
            term = next((tm for tm, p in pats if p.fullmatch(name)), None)
            if term is not None:
                out.append(envelope(name, term, child, R2, t2))
            else:
                walk(child, R2, t2)

    walk(root.find("setup/world").get("ref"), np.eye(3), np.zeros(3))
    missing = [t for t in selection if not any(e.term == t for e in out)]
    if missing:
        raise ValueError(f"no envelope matched for term(s) {missing}")
    return out


def _placement(pv, R, t):
    p = pv.find("position")
    if p is not None and p.get("unit", "mm") != "mm":
        raise ValueError("only mm positions are supported")
    pos = np.array([float(p.get(a, 0)) for a in "xyz"]) if p is not None else np.zeros(3)
    return R @ world_mod._rot(pv.find("rotation")), R @ pos + t


def _pow2(n, least):
    """Smallest power of two >= max(n, least) (device shapes from a few buckets): hep-simkernels device.shapes.bucket,
    max(least, shapes.pow2(n)) in exact integer arithmetic, which is that power of two because every `least` used here
    is a power of two."""
    return shapes.bucket(n, least)


# ----------------------------------------------------------------------------------------------- geometry
# The margin and entry primitives live in hep-simkernels (hepsimkernels.reach, device twin reach_jax); the Envelope
# wrappers below only unpack an envelope into their arguments.
_box_bounds = reach.box_bounds
box_required_margin = reach.box_required_margin
box_entry = reach.box_entry


def cylinder_required_margin(o, d, env, t_max=T_MAX):
    """Smallest m with which the segment meets the cylinder grown by m (radius + m, half-length + m):
    reach.cylinder_required_margin of the envelope."""
    return reach.cylinder_required_margin(o, d, env.center, env.axis, env.radius, env.half, t_max)


def cylinder_entry(o, d, env, m, t_max=T_MAX):
    """Entry parameter t >= 0 into the cylinder grown by m (inf when it misses): reach.cylinder_entry. A margin that
    makes the radius or the half length negative leaves nothing to enter (inf); the copy this replaced could report
    an entry there. Margins >= 0 are unchanged."""
    return reach.cylinder_entry(o, d, env.center, env.axis, env.radius, env.half, m, t_max)


def required_margin(o, d, env, t_max=T_MAX):
    if env.axis < 0:
        return box_required_margin(o, d, env.lo, env.hi, t_max)
    # the cylinder grown by m lies inside its bounding box grown by m, so the box margin is a lower bound: lines
    # farther than CYL_EXACT_UP_TO from the box keep it
    m = box_required_margin(o, d, env.lo, env.hi, t_max)
    near = m <= CYL_EXACT_UP_TO
    if near.any():
        m[near] = cylinder_required_margin(o[near], d[near], env, t_max)
    return m


def entry(o, d, env, m, t_max=T_MAX):
    if env.axis < 0:
        return box_entry(o, d, env.lo, env.hi, m, t_max)
    return cylinder_entry(o, d, env, m, t_max)


# ----------------------------------------------------------------------------------------------- range
class RangeTable(reach.RangeTable):
    """hepsimkernels.reach.RangeTable in REF_MATERIAL at P_REF, scaling with the Mu2e material registry
    (mu2efastsim.materials): the CSDA range of a muon from the full mean dE/dx and the concrete-equivalent length of
    a material column. A material without constants whose GDML density is exactly 0 scales by 0 (the copy this
    replaced counted it as concrete); Geant4 GDML writes vacuum with a small positive density."""

    def __init__(self, ref=REF_MATERIAL, p_ref=P_REF, n=reach.TABLE_POINTS, densities=None):
        super().__init__(ref, p_ref, n, densities, materials.BY_NAME)

    def scales_quiet(self, names):
        """(scales(names), the names scale() would add to `unknown`) without recording anything: the device path
        packs every world material up front and records the unknown ones only once it computes a column, as
        features() does."""
        saved, unknown = dict(self._scale), set(self.unknown)
        try:
            out = self.scales(names)
            new = self.unknown - unknown
        finally:
            self._scale, self.unknown = saved, unknown
        return out, new


def gdml_densities(gdml_path):
    """{material name (pointer suffix stripped): density in g/cm3} of a GDML file."""
    out = {}
    for m in ET.parse(gdml_path).getroot().find("materials").findall("material"):
        dd = m.find("D")
        if dd is not None and dd.get("unit", "g/cm3") == "g/cm3":
            out[_strip(m.get("name"))] = float(dd.get("value"))
    return out


# ----------------------------------------------------------------------------------------------- decision
@dataclass(frozen=True)
class Params:
    """Pre-filter parameters (D6). See the module docstring for their meaning."""
    margin_mm: float = 500.0
    min_muon_ke_mev: float | None = 0.0
    nonmuon: str = "always"
    nonmuon_min_ke_mev: float = 0.0
    nonmuon_margin_mm: float | None = None
    terms: tuple = TERMS

    def __post_init__(self):
        if self.nonmuon not in NONMUON_POLICIES:
            raise ValueError(f"nonmuon must be one of {NONMUON_POLICIES}")
        if not self.terms or any(t not in TERMS for t in self.terms):
            raise ValueError(f"terms must be a non-empty subset of {TERMS}")
        for m in (self.margin_mm, self.nonmuon_margin_mm):
            if m is not None and not (np.isfinite(m) and m <= CYL_EXACT_UP_TO):
                raise ValueError(f"margins must be finite and at most {CYL_EXACT_UP_TO} mm")
        if self.min_muon_ke_mev is not None and not self.min_muon_ke_mev >= 0:
            raise ValueError("min_muon_ke_mev must be >= 0 or None")
        if not self.nonmuon_min_ke_mev >= 0:
            raise ValueError("nonmuon_min_ke_mev must be >= 0")

    def record(self):
        """Provenance entry (JSON-serialisable): what an output's metadata carries."""
        d = asdict(self)
        d["terms"] = list(self.terms)
        return d


def kinetic_energy(pdg, e):
    a = np.abs(np.asarray(pdg))
    m = np.zeros(len(a))
    known = np.zeros(len(a), bool)
    for code, mass in MASS.items():
        sel = a == code
        m[sel], known[sel] = mass, True
    if not known.all():
        raise ValueError(f"unknown CRY particle code(s): {sorted(set(a[~known].tolist()))}")
    return np.asarray(e, float) - m


@dataclass
class Features:
    """Per-primary quantities from which any parameter set is decided without new geometry.

    margin_star [N, 3]: required margin per term (TERMS order; +inf for a term without envelopes);
    tk_env [N, 3, M]: muon kinetic energy at the entry of each term's envelope grown by margins[k] (NaN where the line
    misses at that margin or the primary is not a muon; -1 when it ranges out before)."""
    event: np.ndarray
    pdg: np.ndarray
    tk: np.ndarray
    margin_star: np.ndarray
    margins: np.ndarray
    tk_env: np.ndarray
    dtype: str
    unknown_materials: list = field(default_factory=list)

    def save(self, path):
        np.savez_compressed(path, event=self.event, pdg=self.pdg, tk=self.tk, margin_star=self.margin_star,
                            margins=self.margins, tk_env=self.tk_env, dtype=np.array(self.dtype),
                            unknown_materials=np.array(self.unknown_materials, dtype=str))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(z["event"], z["pdg"], z["tk"], z["margin_star"], z["margins"], z["tk_env"], str(z["dtype"]),
                   [str(x) for x in z["unknown_materials"]])

    @classmethod
    def concat(cls, parts):
        if not parts:
            raise ValueError("no features to concatenate")
        m0 = parts[0].margins
        if any(not np.array_equal(p.margins, m0) or p.dtype != parts[0].dtype for p in parts):
            raise ValueError("features with different margin grids or dtypes")
        cat = lambda k: np.concatenate([getattr(p, k) for p in parts])   # noqa: E731
        unknown = sorted({u for p in parts for u in p.unknown_materials})
        return cls(cat("event"), cat("pdg"), cat("tk"), cat("margin_star"), m0, cat("tk_env"), parts[0].dtype, unknown)


class Prefilter:
    """The decision of the module docstring for one geometry: envelopes (`envelopes_from_gdml`) and, for the range
    check, the world's convex pieces (`world.load(gdml)`; None: no material, only air)."""

    def __init__(self, envelopes, world_pieces=None, dtype=np.float64, t_max=T_MAX):
        self.envelopes = list(envelopes)
        if not self.envelopes:
            raise ValueError("no envelopes")
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise ValueError("dtype must be float32 or float64")
        self.t_max = t_max
        self.world = None
        if world_pieces is not None and len(world_pieces):
            ps = world_pieces if isinstance(world_pieces, world_mod.PieceSet) else world_mod.PieceSet(world_pieces)
            self.world = ps.build_grid() if getattr(ps, "grid", None) is None else ps
        self.range = RangeTable()

    @classmethod
    def from_gdml(cls, gdml_path, selection=EXTRACTED_SELECTION, dtype=np.float64, material=True):
        envs = envelopes_from_gdml(gdml_path, selection)
        pf = cls(envs, world_mod.load(gdml_path) if material else None, dtype)
        pf.range.densities.update(gdml_densities(gdml_path))
        return pf

    def _cast(self, primaries, dtype=None):
        dtype = self.dtype if dtype is None else np.dtype(dtype)
        o = np.column_stack([primaries["x"], primaries["y"], primaries["z"]]).astype(dtype)
        p = np.column_stack([primaries["px"], primaries["py"], primaries["pz"]]).astype(np.float64)
        pn = np.linalg.norm(p, axis=1)
        if np.any(pn <= 0):
            raise ValueError("primary with zero momentum")
        return o, (p / pn[:, None]).astype(dtype)

    def margin_star(self, o, d):
        out = np.full((len(o), len(TERMS)), np.inf, self.dtype)
        for env in self.envelopes:
            k = TERMS.index(env.term)
            out[:, k] = np.minimum(out[:, k], required_margin(o, d, env, self.t_max))
        return out

    def term_entry(self, o, d, term, m):
        t = np.full(len(o), np.inf, self.dtype)
        for env in self.envelopes:
            if env.term == term:
                t = np.minimum(t, entry(o, d, env, m, self.t_max))
        return t

    def column_eq(self, o, d, t):
        """Concrete-equivalent length [mm] of the path o -> o + t d (material pieces + air for the rest)."""
        t = np.asarray(t, float)
        solid = np.zeros(len(o))
        eq = np.zeros(len(o))
        if self.world is not None and len(o):
            # sub-segments of at most SUBSEGMENT_MM: the PieceSet grid search visits every cell of a segment's x-z
            # bounding box, which grows with the square of a long slanted path; path lengths are additive
            o64, d64 = np.asarray(o, float), np.asarray(d, float)
            n = np.maximum(np.ceil(t / SUBSEGMENT_MM).astype(np.int64), 1)
            row = np.repeat(np.arange(len(o)), n)
            k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            start = k * SUBSEGMENT_MM
            seg = np.clip(t[row] - start, 0, SUBSEGMENT_MM)
            for name, length in self.world.column(o64[row] + start[:, None] * d64[row], d64[row], seg).items():
                per = np.bincount(row, weights=length, minlength=len(o))
                solid += per
                eq += self.range.scale(name) * per
        air = np.clip(t - solid, 0, None)
        return (eq + self.range.scale(materials.AIR.name) * air).astype(self.dtype)

    def features(self, primaries, margins):
        """Features of every primary (a mapping of equal-length columns: event, pdg, x, y, z, px, py, pz, e) for the
        given margin grid. The range is computed only for muons whose line meets a term at the largest margin."""
        margins = np.asarray(sorted(set(float(m) for m in margins)), self.dtype)
        o, d = self._cast(primaries)
        pdg = np.asarray(primaries["pdg"], np.int32)
        tk = kinetic_energy(pdg, primaries["e"]).astype(self.dtype)
        ms = self.margin_star(o, d)
        tk_env = np.full((len(o), len(TERMS), len(margins)), np.nan, self.dtype)
        mu = np.abs(pdg) == MUON
        for k, term in enumerate(TERMS):
            for j, m in enumerate(margins):
                sel = np.flatnonzero(mu & (ms[:, k] <= m))
                if not len(sel):
                    continue
                t = self.term_entry(o[sel], d[sel], term, m)
                ok = np.isfinite(t)
                sel, t = sel[ok], t[ok]
                eq = self.column_eq(o[sel], d[sel], t)
                tk_env[sel, k, j] = self.range.ke_after(tk[sel].astype(float), eq.astype(float)).astype(self.dtype)
        return Features(np.asarray(primaries["event"], np.int64), pdg, tk, ms, margins, tk_env, self.dtype.name,
                        sorted(self.range.unknown))

    def device_features(self, primaries, margins, batch=1 << 13):
        """features() on the device (hepsimkernels.reach_jax and world_jax), computed in the device float
        (mu2efastsim.precision; the Features carry its dtype): margins and entries of every envelope at once, the
        material column through world_jax.column_grid in sub-segments of SUBSEGMENT_MM, the concrete-equivalent
        length and the energy left. Same Features layout and NaN convention. The cylinder ternary search and the
        column follow the NumPy reference to rounding, so decisions agree except for margins or energies within
        rounding of a threshold.

        The host only batches and launches: the tables go to the device once, each batch of `batch` primaries once,
        and per batch one read of the per-(term, margin) counts and longest paths sizes the column calls, and one
        read returns the results. Only the primaries that need a column are gathered for it, in power-of-two row and
        sub-segment counts (few compiled shapes; `batch` is rounded up to a power of two), and at most DEVICE_SEGMENTS
        sub-segments go through one column_grid call: memory per call is [DEVICE_SEGMENTS, world materials] plus
        [batch, envelopes, ...] for the margins. The primaries go to the device float from float64 (not through the
        Prefilter dtype). Once a column is computed, every unregistered world material is listed in `unknown` (the
        whole world is packed)."""
        from hepsimkernels import precision as dprec, reach_jax as RJ
        import jax
        import jax.numpy as jnp
        fdt = np.dtype(dprec.FLOAT)
        if self.t_max > DEVICE_SEGMENTS * SUBSEGMENT_MM:
            raise ValueError(f"device_features: t_max above {DEVICE_SEGMENTS * SUBSEGMENT_MM} mm (memory bound)")
        batch = _pow2(int(batch), 1)
        margins = np.asarray(sorted(set(float(m) for m in margins)), fdt)
        o_all, d_all = self._cast(primaries, fdt)
        pdg = np.asarray(primaries["pdg"], np.int32)
        tk_all = kinetic_energy(pdg, primaries["e"]).astype(fdt)
        dev = self._device_tables()
        n_all, nterm, nm = len(o_all), len(TERMS), len(margins)
        ms_out = np.empty((n_all, nterm), fdt)
        tk_out = np.full((n_all, nterm, nm), np.nan, fdt)
        mj = jnp.asarray(margins)
        column = False
        for b0 in range(0, n_all, batch):
            n = min(batch, n_all - b0)
            size = min(batch, _pow2(n, 1024))                                   # few shapes: few compiles
            pad = lambda x: np.concatenate([x, np.repeat(x[-1:], size - n, 0)])  # noqa: E731
            o = jnp.asarray(pad(o_all[b0:b0 + n]), fdt)
            d = jnp.asarray(pad(d_all[b0:b0 + n]), fdt)
            tk = jnp.asarray(pad(tk_all[b0:b0 + n]), fdt)
            mu = jnp.asarray(pad(np.abs(pdg[b0:b0 + n]) == MUON) & (np.arange(size) < n))
            ms = self._device_margins(RJ, dev, o, d)                                       # [size, T]
            t = (jnp.stack([self._device_entries(RJ, dev, o, d, float(m)) for m in margins], -1) if nm else
                 jnp.zeros((size, nterm, 0), fdt))                                         # [size, T, M]
            need = mu[:, None, None] & (ms[:, :, None] <= mj) & jnp.isfinite(t)
            t = jnp.where(need, t, 0.0)
            count, tmax = jax.device_get((need.sum(0), t.max(0)))                       # sizes of the column calls
            ke = jnp.full((size, nterm, nm), jnp.nan, fdt)
            for k in range(nterm):
                for j in range(nm):
                    if not count[k, j]:
                        continue
                    column = True
                    idx = jnp.nonzero(need[:, k, j], size=min(size, _pow2(int(count[k, j]), 256)), fill_value=size)[0]
                    row = jnp.minimum(idx, size - 1)
                    tt = jnp.where(idx < size, t[row, k, j], 0.0)
                    eq = self._device_column_eq(RJ, dev, o[row], d[row], tt, float(tmax[k, j]))
                    ke = ke.at[idx, k, j].set(RJ.ke_after(tk[row], eq, dev["tk"], dev["r"]), mode="drop")
            ms_h, ke_h = jax.device_get((ms, ke))
            ms_out[b0:b0 + n] = ms_h[:n]
            tk_out[b0:b0 + n] = ke_h[:n]
        if column and self.world is not None:
            self.range.unknown |= dev["unknown"]
        return Features(np.asarray(primaries["event"], np.int64), pdg, tk_all, ms_out, margins, tk_out, fdt.name,
                        sorted(self.range.unknown))

    def _device_tables(self):
        """Packed envelopes, world and range table for device_features, on the device in the device float (built
        once per Prefilter). Cylinders keep their envelope's bounding box (as required_margin)."""
        if getattr(self, "_dev", None) is not None:
            return self._dev
        import jax
        import jax.numpy as jnp
        from hepsimkernels import precision as dprec, reach_jax as RJ, world_jax as WJ
        put = lambda x: jax.tree_util.tree_map(jnp.asarray, dprec.dev(x))  # noqa: E731
        boxes = [e for e in self.envelopes if e.axis < 0]
        cyls = [e for e in self.envelopes if e.axis >= 0]
        dev = {"box_term": np.array([TERMS.index(e.term) for e in boxes], np.int64),
               "cyl_term": np.array([TERMS.index(e.term) for e in cyls], np.int64),
               "boxes": put(RJ.pack_boxes([e.lo for e in boxes], [e.hi for e in boxes])) if boxes else None,
               "cyls": None,
               "tk": put(self.range.tk), "r": put(self.range.r), "air": self.range.scale(materials.AIR.name),
               "unknown": set()}
        if cyls:
            c = RJ.pack_cylinders([e.center for e in cyls], [e.axis for e in cyls], [e.radius for e in cyls],
                                  [e.half for e in cyls])
            lo = np.array([e.lo for e in cyls], float)
            hi = np.array([e.hi for e in cyls], float)
            dev["cyls"] = put(c[:5] + (lo, hi))
        if self.world is not None:
            data, names = WJ.pack(self.world)
            lo, hi = data[2], data[3]
            dev["world"] = put(data)
            dev["grid"] = put(WJ.pack_grid(lo, hi, lo.min(0), hi.max(0), SUBSEGMENT_MM))
            dev["names"] = names
            scales, dev["unknown"] = self.range.scales_quiet(names)
            dev["scales"] = put(scales)
        self._dev = dev
        return dev

    def _device_margins(self, RJ, dev, o, d):
        import jax.numpy as jnp
        cols, terms = [], []
        if dev["boxes"] is not None:
            cols.append(RJ.box_required_margin(o, d, *dev["boxes"], self.t_max))
            terms.append(dev["box_term"])
        if dev["cyls"] is not None:
            c = dev["cyls"]
            cols.append(RJ.cylinder_required_margin_bounded(o, d, *c[:5], c[5], c[6], CYL_EXACT_UP_TO, self.t_max))
            terms.append(dev["cyl_term"])
        return RJ.group_min(jnp.concatenate(cols, 1), np.concatenate(terms), len(TERMS))

    def _device_entries(self, RJ, dev, o, d, m):
        import jax.numpy as jnp
        cols, terms = [], []
        if dev["boxes"] is not None:
            cols.append(RJ.box_entry(o, d, *dev["boxes"], m, self.t_max))
            terms.append(dev["box_term"])
        if dev["cyls"] is not None:
            cols.append(RJ.cylinder_entry(o, d, *dev["cyls"][:5], m, self.t_max))
            terms.append(dev["cyl_term"])
        return RJ.group_min(jnp.concatenate(cols, 1), np.concatenate(terms), len(TERMS))

    def _device_column_eq(self, RJ, dev, o, d, t, tmax):
        """Concrete-equivalent length [rows] of o -> o + t d on the device (rows a power of two, t <= tmax): a
        power-of-two number of sub-segments of SUBSEGMENT_MM through the world grid (as column_eq; empty ones add
        nothing), at most DEVICE_SEGMENTS per column_grid call, per-material sums, air for the rest."""
        import jax.numpy as jnp
        from hepsimkernels import precision as dprec, world_jax as WJ
        fdt = np.dtype(dprec.FLOAT)
        if self.world is None:
            return RJ.equivalent_length(jnp.zeros((len(o), 0), fdt), jnp.zeros(0, fdt), t, dev["air"])
        nsub = _pow2(int(np.ceil(tmax / SUBSEGMENT_MM)), 1)
        chunk = max(min(len(o), DEVICE_SEGMENTS // nsub), 1)          # both powers of two: chunk divides len(o)
        start = (jnp.arange(nsub, dtype=fdt) * SUBSEGMENT_MM)[None, :]                       # [1, K]
        lengths = []
        for r0 in range(0, len(o), chunk):
            oc, dc, tc = o[r0:r0 + chunk], d[r0:r0 + chunk], t[r0:r0 + chunk]
            seg = jnp.clip(tc[:, None] - start, 0, SUBSEGMENT_MM).reshape(-1)
            oo = (oc[:, None, :] + start[..., None] * dc[:, None, :]).reshape(-1, 3)
            per = WJ.column_grid(oo, jnp.repeat(dc, nsub, 0), seg, *dev["world"], *dev["grid"], len(dev["names"]),
                                 SUBSEGMENT_MM)
            lengths.append(per.reshape(len(oc), nsub, -1).sum(1))
        lengths = lengths[0] if len(lengths) == 1 else jnp.concatenate(lengths)
        return RJ.equivalent_length(lengths, dev["scales"], t, dev["air"])

    def decide(self, primaries, params):
        """(keep per primary, unique events, keep per event) for one parameter set."""
        f = self.features(primaries, [params.margin_mm] + ([params.nonmuon_margin_mm]
                                                           if params.nonmuon_margin_mm is not None else []))
        keep = decide_primaries(f, params)
        ev, kev = event_keep(f.event, keep)
        return keep, ev, kev


def decide_primaries(f, params):
    """Keep flag of every primary of a Features for one parameter set (the margin must be in the features' grid)."""
    j = np.flatnonzero(np.isclose(f.margins, params.margin_mm, rtol=0, atol=1e-6))
    if not len(j):
        raise ValueError(f"margin {params.margin_mm} not in the features' grid {f.margins.tolist()}")
    j = int(j[0])
    terms = [TERMS.index(t) for t in params.terms]
    mu = np.abs(f.pdg) == MUON
    geo = f.margin_star[:, terms] <= params.margin_mm
    if params.min_muon_ke_mev is None:
        reached = geo
    else:
        te = f.tk_env[:, terms, j]
        reached = geo & (np.nan_to_num(te, nan=-np.inf) >= params.min_muon_ke_mev)
    keep_mu = mu & reached.any(1)
    if params.nonmuon == "always":
        keep_nm = ~mu
    else:
        keep_nm = ~mu & (f.tk >= params.nonmuon_min_ke_mev)
        if params.nonmuon_margin_mm is not None:
            keep_nm &= (f.margin_star[:, terms] <= params.nonmuon_margin_mm).any(1)
    return keep_mu | keep_nm


def event_keep(event, keep):
    """(unique event keys, any(keep) per event)."""
    ev, inv = np.unique(np.asarray(event), return_inverse=True)
    out = np.zeros(len(ev), bool)
    np.logical_or.at(out, inv, np.asarray(keep, bool))
    return ev, out
