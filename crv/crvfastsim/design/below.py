"""Material between a muon's MSC-plane state and the CRV bars, for the design figures of merit.

The design muon sample (sample.py) carries every muon through the world above the MSC plane; below it the design path
used to draw straight lines to the bars with no material outside the CRV modules. This module holds that material: the
non-CRV world below the plane inside the CRV's box (+ margin), from the same GDML loader as the stock chain
(transport.load_below: box and xtru pieces, booleans as their first constituent) with the CRV's own volumes (CRS*: bars,
layers, absorbers, aluminium sheets, FEBs, mothers) removed, since the design model supplies the CRV stack. Optionally
the tube and polycone shells too (the DS region), which the stock below-plane world does not have. Materials without
fastsim constants are built from their GDML <material> block (density, mean excitation energy, element fractions;
gdml_material), not as CONCRETE_MARS as the stock loader does (borated polyethylene shielding is 0.95 g/cm3, not 2.35);
concrete only for a block that cannot be built.

The material does not depend on the design, so everything here is per muon and can be cached.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, replace

import numpy as np

from mu2efastsim import eloss, materials
from mu2efastsim import world as world_mod

CRV_PREFIX = ("CRS",)
# tube volumes the shell model leaves out (with their daughters): the straws and wires (thousands of thin tubes, tracker
# fastsim's own) and the calorimeter mother (boxes and boolean solids the shell model cannot hold; its crystals and
# plates come from the box pieces, as in tracker fastsim's INTERIOR_SKIP)
TUBE_SKIP = ("TrackerStraw", "TrackerWire", "CalorimeterMother")
AFFECT = ("material", "all")
REPLICAS = 16   # default replicas per affected muon (config, --below-replicas)
_GDML_MATS = {}


def _gdml_blocks(path):
    """{name: (density g/cm3, I eV, {ref: mass fraction})} of the GDML's <material> blocks (names and refs without the
    0x pointer suffix); cached per path."""
    if path in _GDML_MATS:
        return _GDML_MATS[path]
    text = open(path).read()
    out = {}
    for m in re.finditer(r'<material\s+name="([^"]+)"[^>]*>(.*?)</material>', text, re.S):
        name, body = re.sub(r"0x[0-9a-f]+$", "", m.group(1)), m.group(2)
        d = re.search(r'<D\s[^>]*value="([^"]+)"', body)
        i = re.search(r'<MEE\s[^>]*value="([^"]+)"', body)
        fr = {re.sub(r"0x[0-9a-f]+$", "", r): float(n)
              for n, r in re.findall(r'<fraction\s+n="([^"]+)"\s+ref="([^"]+)"', body)}
        if d and i and fr:
            out[name] = (float(d.group(1)), float(i.group(1)), fr)
    _GDML_MATS[path] = out
    return out


def gdml_material(path, name):
    """materials.Material for a GDML material without fastsim constants: density, mean excitation energy and element
    mass fractions from its <material> block (fractions of other materials expanded); None when it cannot be built."""
    blocks = _gdml_blocks(path)

    def comp(nm, depth=0):
        if nm in materials.ELEMENTS:
            return {nm: 1.0}
        if nm not in blocks or depth > 5:
            return None
        out = {}
        for r, f in blocks[nm][2].items():
            c = comp(r, depth + 1)
            if c is None:
                return None
            for e, x in c.items():
                out[e] = out.get(e, 0.0) + f * x
        return out

    if name not in blocks:
        return None
    c = comp(name)
    if not c:
        return None
    tot = sum(c.values())
    try:
        return materials.Material(name, blocks[name][0], blocks[name][1], {e: x / tot for e, x in c.items()})
    except Exception:
        return None


def resolve_materials(gdml, names):
    """{name: Material} for world material names: the fastsim registry, else the GDML block (gdml_material), else
    CONCRETE_MARS; and the names that fell back to concrete."""
    out, conc = {}, []
    for m in names:
        v = materials.BY_NAME.get(m) or gdml_material(gdml, m)
        if v is None:
            v = materials.CONCRETE_MARS
            conc.append(m)
        out[m] = v
    return out, sorted(conc)


def _range_table(mat):
    """(T [MeV], CSDA range [mm]) of a muon in `mat`: the stock range table (hep-simkernels transport.range_table,
    Bethe from 15 MeV/c with the residual range below it), with the muon dE/dx corrections (charge-blind) only when
    muon_corrections is on, as the stock absorber range-out (crvfastsim.transport._range)."""
    from mu2efastsim import muon_corrections as MUC, transport as core_tr
    if not MUC.flag():
        return core_tr.range_table(mat)
    MUC.require(core_tr.range_table, "the design range tables")
    return core_tr.range_table(mat, corrections=True)


_WORLDS = []          # recent BelowWorlds by below_world's key: the GDML walk takes seconds (most recent last)
_TRANSPORTS = []      # recent device StepTransports by (world, box, step, batch): see device_transport
_REUSE_KEEP = 4       # entries kept in each


def _recent(cache, key, make):
    """The cached value of key (moved to the end), or make() stored under it (the oldest entry dropped past
    _REUSE_KEEP)."""
    for i, (k, v) in enumerate(cache):
        if k == key:
            cache.append(cache.pop(i))
            return v
    v = make()
    cache.append((key, v))
    del cache[:-_REUSE_KEEP]
    return v


def below_world(gdml_path, lo, hi, y_plane, tubes=False, cell=250.0, tube_skip=()):
    """BelowWorld(...), the same object again for the same arguments and an unchanged GDML file (path, inode, size,
    modification and status-change times): a BelowWorld is read-only once built, so a caller building replicas or a
    world path more than once in a process walks the GDML once."""
    st = os.stat(gdml_path)
    key = (os.path.abspath(gdml_path), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
           tuple(np.asarray(lo, float).tolist()), tuple(np.asarray(hi, float).tolist()), float(y_plane), bool(tubes),
           float(cell), tuple(tube_skip))
    return _recent(_WORLDS, key, lambda: BelowWorld(gdml_path, lo, hi, y_plane, tubes=tubes, cell=cell,
                                                    tube_skip=tube_skip))


class BelowWorld:
    """Non-CRV material below y_plane inside [lo, hi] (global mm) of one GDML world."""

    def __init__(self, gdml_path, lo, hi, y_plane, tubes=False, cell=250.0, tube_skip=()):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        names = []
        pieces = world_mod.load(gdml_path, y_min=lo[1], names=names)
        keep = [q for q, nm in zip(pieces, names) if not nm.startswith(CRV_PREFIX) and q[0] != "G4_POLYSTYRENE"
                and q[2][1] < y_plane and (q[3] > lo).all() and (q[2] < hi).all()]
        self.n_pieces = len(keep)
        self.pieces = world_mod.PieceSet(keep).build_grid(cell) if keep else None
        self.tubes = []
        if tubes:
            tn = []
            box_hi = hi.copy()
            box_hi[1] = min(box_hi[1], y_plane)
            tb = world_mod.load_tubes(gdml_path, bbox=(lo, box_hi), skip_names=tuple(tube_skip), names=tn)
            self.tubes = [t for t, nm in zip(tb, tn) if not nm.split("/")[-1].startswith(CRV_PREFIX)
                          and t[0] != "G4_POLYSTYRENE"]
        mats = set(self.pieces.mats if self.pieces is not None else []) | {t[0] for t in self.tubes}
        self.mats = sorted(mats)
        self.material, self.substituted = resolve_materials(gdml_path, self.mats)   # substituted: as concrete
        self.from_gdml = sorted(m for m in self.mats if m not in materials.BY_NAME and m not in self.substituted)
        self.x0 = {m: eloss.radiation_length_mm(v) for m, v in self.material.items()}
        self._range = {}

    def column(self, o, d, t, moments=False):
        """Path length per material of the segments o + s d, s in [0, t]: dict mat -> [n] (moments: (L, int s,
        int s^2))."""
        o, d = np.asarray(o, float), np.asarray(d, float)
        t = np.asarray(t, float) * np.ones(len(o))
        out = {}

        def add(c):
            for m, v in c.items():
                if m not in out:
                    out[m] = v
                elif moments:
                    out[m] = tuple(a + b for a, b in zip(out[m], v))
                else:
                    out[m] = out[m] + v

        if self.pieces is not None and len(o):
            add(self.pieces.column(o, d, t, moments=moments))
        if self.tubes and len(o):
            add(world_mod.column_tubes(self.tubes, o, d, t, moments=moments))
        return out

    def range_mm(self, m, p):
        """CSDA range [mm] in material m of a muon of momentum p [MeV/c]."""
        from mu2efastsim import muon_corrections as MUC
        k = (m, bool(MUC.flag()))   # the table follows the switch (_range_table)
        if k not in self._range:
            self._range[k] = _range_table(self.material[m])
        tg, rg = self._range[k]
        p = np.asarray(p, np.float64)
        return np.interp(np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU, tg, rg)

    def range_fraction(self, col, p):
        """Sum over materials of path / CSDA range at |p|: the muon (mean loss) ranges out where this reaches 1."""
        f = np.zeros(len(np.asarray(p)))
        for m, v in col.items():
            L = v[0] if isinstance(v, tuple) else v
            f += L / self.range_mm(m, p)
        return f

    def xx0(self, col):
        f = 0.0
        for m, v in col.items():
            f = f + (v[0] if isinstance(v, tuple) else v) / self.x0[m]
        return f

    def highland_sigma(self, col, p, t):
        """Plane-projected Highland angle and lateral displacement [mm] at path t from the material before it
        (moments column); p the |p| the scattering is evaluated at."""
        from mu2efastsim.transport import highland_var_increment
        X = self.xx0(col)
        lev2 = np.zeros(len(np.asarray(p)))
        for m, (L, m1, m2) in col.items():
            lev2 += (t * t * L - 2 * t * m1 + m2) / self.x0[m]
        var = highland_var_increment(p, 0.0, X)
        return np.sqrt(var), np.sqrt(var * np.where(X > 0, lev2 / np.maximum(X, 1e-30), 0.0))


# ---------------------------------------------------------------------------------------------------------------------
# replicas: the muon carried through the below-plane material, independent of the design

def exit_t(o, d, lo, hi):
    """Path parameter where each line leaves the box [lo, hi] (0 when it starts outside going away)."""
    from mu2efastsim import transport as core_tr
    return core_tr.box_exit(o, d, lo, hi)


def transport_replicas(rng, bw, o, d, p, lo, hi, step=500.0, max_iter=400):
    """Material-only transport of tracks (one row per replica) from o along d with |p| p to the box [lo, hi]: per step
    of at most `step` mm, straggled loss per material (stock slab_loss, materials in name order), range-out, and
    Highland scattering of the step's material at its x/X0 centroid (angle plus the displacement spread about the
    centroid, cumulative x/X0 for the log term), as transport.scattered_crossings treats the gap between two bars.
    Air gives the mean loss at the starting |p| and no scattering. The NumPy reference of hep-simkernels
    (transport.step_transport) on the BelowWorld's column; the device backend is device_transport.

    Returns segments (replica [s], start [s, 3], direction [s, 3], length [s], |p| at start [s], path offset [s]) in
    order per replica, and per replica: path length travelled, |p| at the end, stopped (ranged out inside the box)."""
    from mu2efastsim import muon_corrections as MUC, transport as core_tr
    return core_tr.step_transport(rng, lambda o_, d_, t_: bw.column(o_, d_, t_, moments=True), bw.material, o, d, p,
                                  lo, hi, step=step, max_iter=max_iter, corrections=MUC.flag())


# ---------------------------------------------------------------------------------------------------------------------
# device backend: hep-simkernels transport_jax.StepTransport on the BelowWorld's pieces

BACKENDS = ("auto", "numpy", "jax")
# Replicas per device batch. The batch sets memory and speed; it changes the replicas by float rounding only (each
# replica draws from its own stream). On one CPU core a cosmic chain's below stage was 1.4-1.5x faster at 2048 than at
# 8192, with 40-50 % less process memory.
DEVICE_BATCH = 8192       # on an accelerator
DEVICE_BATCH_CPU = 2048   # on JAX's CPU backend (backend "jax" there: "auto" picks numpy on a CPU)


def device_batch():
    """The default device batch of the replica transport: DEVICE_BATCH_CPU on JAX's CPU backend, else DEVICE_BATCH."""
    import jax
    return DEVICE_BATCH_CPU if jax.default_backend() == "cpu" else DEVICE_BATCH


def replica_backend(backend, tubes=False):
    """The replica-build backend: "auto" is "jax" when JAX has an accelerator and the world has no tube / polycone
    shells (they have no device column yet), else "numpy"; others as given."""
    if backend not in BACKENDS:
        raise ValueError(f"below backend {backend!r}: expected one of {BACKENDS}")
    if backend == "auto":
        if tubes:
            return "numpy"
        from . import veto as V
        if not V.jax_available():
            return "numpy"
        import jax
        return "jax" if jax.default_backend() != "cpu" else "numpy"
    return backend


def device_transport(bw, lo, hi, step=500.0, batch_size=None, reuse=True):
    """hep-simkernels StepTransport of a BelowWorld's pieces to the box [lo, hi], drawing slab slices with this
    package's fast Urban sampler (eloss_transport_jax). The tube / polycone shells have no device column: fails closed.
    The same instance again for the same world object and arguments: its compiled programs are then reused, where a
    fresh instance compiles them again or reads them back from the persistent compile cache (seconds each). reuse
    False: a fresh instance, not kept (a world built for one call, such as a CutWorld). batch_size None: device_batch().
    The batch changes memory and speed, and the replicas only by float rounding (float32 more than float64)."""
    if bw.tubes:
        raise NotImplementedError("below backend jax: the tube / polycone shells (BelowConfig.tubes) have no device "
                                  "column yet; use backend numpy")
    if batch_size is None:
        batch_size = device_batch()
    from mu2efastsim import muon_corrections as MUC, transport_jax as HT
    from .. import eloss_transport_jax as sampling
    def make():
        return HT.StepTransport(bw.pieces, bw.material, lo, hi, step=step, batch_size=batch_size,
                                sampler=sampling.sample_loss, corrections=MUC.flag())
    if not reuse:
        return make()
    key = (id(bw), tuple(np.asarray(lo, float).tolist()), tuple(np.asarray(hi, float).tolist()), float(step),
           int(batch_size), bool(MUC.flag()))
    # the entry holds the world, so its id is not reused while the entry lives
    return _recent(_TRANSPORTS, key, lambda: (bw, make()))[1]


def device_replicas(st, o, d, p, idx, R, seed, lo, hi):
    """R replicas of each muon idx (indices into o, d, p) through a device StepTransport st. Replica r of muon m draws
    from its own stream (track id m R + r), so neither blocks nor the order change a replica (another device batch
    changes it by float rounding only: the transport's arithmetic depends on the batch shape); the
    replicas run in order of their predicted step count (the straight line to the box exit), so the lanes of a batch
    finish together instead of waiting for its slowest. Returns StepTransport.run's segments with the replica index
    (position in idx) R + r, in replica order and, per replica, along its path."""
    idx = np.asarray(idx, np.int64)
    if len(idx) and (int(idx.max()) + 1) * R > 2 ** 32:
        raise ValueError("device replicas: muon index x replicas exceeds the 32-bit track ids")
    ro, rd, rp = np.repeat(o[idx], R, 0), np.repeat(d[idx], R, 0), np.repeat(p[idx], R)
    ids = (idx[:, None] * R + np.arange(R)).ravel()
    order = np.lexsort((ids, np.ceil(exit_t(ro, rd, lo, hi) / st.step)))
    seg, _, _, _ = st.run(ro[order], rd[order], rp[order], seed, ids=ids[order])
    rep_ = order[seg[0]]
    s = np.argsort(rep_, kind="stable")             # each replica's segments stay in path order
    return (rep_[s],) + tuple(x[s] for x in seg[1:])


def device_affected(st, origin, direction, p, lo, hi, f_min, sy_min):
    """affected() on the device: the straight line's material to the box exit (StepTransport.line_material)."""
    t = exit_t(origin, direction, lo, hi)
    f, _, sy = st.line_material(origin, direction, p, t)
    return (f >= f_min) | (sy >= sy_min)


# ---------------------------------------------------------------------------------------------------------------------
# per-muon replicas (design-independent, cached) and the track view the design scoring runs on

@dataclass(frozen=True)
class BelowConfig:
    """The below-plane material in the design figures of merit (FomConfig.below; None = no material below the plane).

    mode "range" (default): the material along each muon's straight line (world_path: 500 mm chunks, each material at
    its centroid) joins the designed stack in the range-out chain (stack_reach): CSDA loss, the stop point straggled,
    the CE-like region reached with a probability; no scattering. mode "replicas": muons whose straight line meets
    enough material before leaving the CRV's bar box (grown by crv_pad_mm; CSDA range fraction >= f_min or Highland
    displacement >= sy_min_mm there) are carried through it in `replicas` material-only transports with straggled
    loss and Highland scattering (transport_replicas); R times the lines, for studies of the scattering."""
    gdml: str
    mode: str = "range"
    replicas: int = 16
    seed: int = 20261206
    margin_mm: float = 2000.0    # material box: the CRV bars' box grown by this (transport.load_below)
    crv_pad_mm: float = 1000.0   # affected test and transport end: the bars' box grown by this
    step_mm: float = 500.0
    f_min: float = 0.02
    sy_min_mm: float = 2.0
    tubes: bool = False          # also the tube / polycone shells (the DS region); the stock chain has none
    tube_skip: tuple = TUBE_SKIP  # tube volumes dropped with their daughters (tracker straws, calorimeter)
    affect: str = "material"     # replicas for: "material" (affected(): enough material met) or "all" muons
    backend: str = "auto"        # replica build: "jax" (device), "numpy" (host reference), "auto" (jax on a GPU)


def config(gdml, replicas=REPLICAS, backend="auto"):
    """BelowConfig for a GDML path (None when empty): mode "replicas" with `replicas` > 0 (the default: the below-plane
    scattering model), mode "range" (straight lines, no scattering) with 0. The GDML is identified by its content in the
    cache key, not by its path."""
    if not gdml:
        return None
    if replicas > 0:
        return BelowConfig(gdml=os.path.abspath(gdml), mode="replicas", replicas=int(replicas), backend=backend)
    return BelowConfig(gdml=os.path.abspath(gdml))


def _sorted(a):
    a = np.asarray(a)
    return len(a) < 2 or bool((a[1:] >= a[:-1]).all())


@dataclass
class Replicas:
    """Material-only replicas of the affected muons of a sample (positions `aff` in the sample, R each): segments
    (replica [s], start [s, 3], direction [s, 3], length [s], |p| at start [s], path offset [s]), replica r belonging to
    affected muon r // R."""
    n: int
    R: int
    aff: np.ndarray
    seg_rep: np.ndarray
    start: np.ndarray
    direction: np.ndarray
    length: np.ndarray
    p: np.ndarray
    offset: np.ndarray

    def subset(self, sel):
        """The replicas of the sample positions `sel` (as muons[sel]), renumbered."""
        sel = np.asarray(sel)
        if sel.dtype == bool:
            sel = np.flatnonzero(sel)
        where = np.full(self.n, -1, np.int64)
        where[sel] = np.arange(len(sel))
        k = np.flatnonzero(where[self.aff] >= 0)                  # affected muons kept, in aff order
        order = np.argsort(where[self.aff[k]], kind="stable")
        k = k[order]
        new_aff = where[self.aff[k]]
        rep_old = (k[:, None] * self.R + np.arange(self.R)).ravel()
        rmap = np.full(len(self.aff) * self.R, -1, np.int64)
        rmap[rep_old] = np.arange(len(rep_old))
        s = np.flatnonzero(rmap[self.seg_rep] >= 0)
        sr = rmap[self.seg_rep[s]]
        o = np.lexsort((np.arange(len(s)), sr))                    # stable by new replica, segment order kept
        s, sr = s[o], sr[o]
        return Replicas(len(sel), self.R, new_aff, sr, self.start[s], self.direction[s], self.length[s], self.p[s],
                        self.offset[s])

    def block(self, a, b):
        """subset(range(a, b)) without a pass over every segment: affected muons and segments are in order (as
        build_replicas and subset leave them), so the block's are a contiguous run."""
        if getattr(self, "_ordered", None) is None:     # checked once per instance, not per block
            self._ordered = _sorted(self.aff) and _sorted(self.seg_rep)
        if not self._ordered:
            return self.subset(np.arange(a, b))
        k0, k1 = np.searchsorted(self.aff, [a, b])
        s0, s1 = np.searchsorted(self.seg_rep, [k0 * self.R, k1 * self.R])
        s = slice(s0, s1)
        return Replicas(b - a, self.R, self.aff[k0:k1] - a, self.seg_rep[s] - k0 * self.R, self.start[s],
                        self.direction[s], self.length[s], self.p[s], self.offset[s])

    def save(self, path):
        np.savez(path, n=self.n, R=self.R, aff=self.aff, seg_rep=self.seg_rep, start=self.start,
                 direction=self.direction, length=self.length, p=self.p, offset=self.offset)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(int(z["n"]), int(z["R"]), z["aff"], z["seg_rep"], z["start"], z["direction"], z["length"], z["p"],
                   z["offset"])


def bars_box(dg, pad=0.0):
    """Global axis-aligned box of the design's bars, grown by pad."""
    he = np.einsum("bk,bkj->bj", dg.halflen, np.abs(dg.axes[dg.sector]))
    return (dg.center - he).min(0) - pad, (dg.center + he).max(0) + pad


def sector_boxes(dg, pad=0.0):
    """(sector, centre, local half lengths) of one box per sector around its bars (sector frame), grown by pad."""
    secs, cens, hls = [], [], []
    for s in np.unique(dg.sector):
        b = np.flatnonzero(dg.sector == s)
        A = dg.axes[s]
        loc = dg.center[b] @ A.T
        lo, hi = (loc - dg.halflen[b]).min(0) - pad, (loc + dg.halflen[b]).max(0) + pad
        secs.append(int(s)), cens.append(((lo + hi) / 2) @ A), hls.append((hi - lo) / 2)
    return np.asarray(secs, np.int64), np.asarray(cens, float), np.asarray(hls, float)


# ---------------------------------------------------------------------------------------------------------------------
# mode "range": the world material along the straight line, as range-out elements (design-independent, cached)

@dataclass
class WorldPath:
    """World material along each muon's straight line from its origin: elements (muon, entry path t, length,
    material index into mats), sorted by muon then t. A material within one step sits at its centroid."""
    n: int
    mats: tuple
    muon: np.ndarray
    t: np.ndarray
    L: np.ndarray
    mat: np.ndarray
    defs: str = "[]"        # JSON [[name, density, I, {element: fraction}], ...] of mats (as resolve_materials)

    def materials(self):
        """materials.Material of each of mats."""
        d = {x[0]: x for x in json.loads(self.defs)}
        return [materials.Material(m, d[m][1], d[m][2], d[m][3]) if m in d else
                materials.BY_NAME.get(m, materials.CONCRETE_MARS) for m in self.mats]

    def subset(self, sel):
        sel = np.asarray(sel)
        if sel.dtype == bool:
            sel = np.flatnonzero(sel)
        where = np.full(self.n, -1, np.int64)
        where[sel] = np.arange(len(sel))
        k = np.flatnonzero(where[self.muon] >= 0)
        nm = where[self.muon[k]]
        o = np.lexsort((self.t[k], nm))
        k = k[o]
        return WorldPath(len(sel), self.mats, nm[o], self.t[k], self.L[k], self.mat[k], self.defs)

    def block(self, a, b):
        """subset(range(a, b)): elements are sorted by muon, so the block's are a contiguous run."""
        if getattr(self, "_ordered", None) is None:
            self._ordered = _sorted(self.muon)
        if not self._ordered:
            return self.subset(np.arange(a, b))
        e0, e1 = np.searchsorted(self.muon, [a, b])
        e = slice(e0, e1)
        return WorldPath(b - a, self.mats, self.muon[e] - a, self.t[e], self.L[e], self.mat[e], self.defs)

    def save(self, path):
        np.savez(path, n=self.n, mats=np.array(self.mats), muon=self.muon, t=self.t, L=self.L, mat=self.mat,
                 defs=np.array(self.defs))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(int(z["n"]), tuple(str(x) for x in z["mats"]), z["muon"], z["t"], z["L"], z["mat"], str(z["defs"]))


def _t_end(dg, o, d, pad):
    """Path length to where the straight line no longer matters: past its last stock sector box (grown by pad) and its
    entry into the CE-like region."""
    from . import fom as F
    from . import veto as V
    sec, cen, hl = sector_boxes(dg, pad)
    rows = V._paths(dg.axes, sec, cen, hl, o, d)
    t_sec = np.zeros(len(o))
    if len(rows):
        np.maximum.at(t_sec, rows[:, 0].astype(np.int64), rows[:, 3])
    tp = F.proxy_entry_t(o, d)
    return np.maximum(t_sec, np.where(np.isfinite(tp), tp + 100.0, 0.0))


def world_key(muons, cfg, dg):
    h = hashlib.sha256(b"below-world-v2")
    for k in ("origin", "direction", "p"):
        a = np.ascontiguousarray(np.asarray(muons[k], np.float64))
        h.update(f"{k}{a.shape}".encode())
        h.update(a.tobytes())
    h.update(repr((cfg.margin_mm, cfg.crv_pad_mm, cfg.step_mm, cfg.tubes) +
                  ((cfg.tube_skip,) if cfg.tubes else ())).encode())
    with open(cfg.gdml, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    h.update(np.ascontiguousarray(bars_box(dg)).tobytes())
    for src in (os.path.abspath(__file__), materials.__file__):     # the Mu2e material definitions shape the world too
        with open(src, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:32]


def build_world(muons, cfg, dg, cache_dir=None, log=None, chunk=50_000):
    """WorldPath of the muons (mode "range"): the GDML world below the plane inside the bars' box (+ margin_mm), CRV
    volumes excluded, along each straight line to _t_end, in steps of step_mm; with cache_dir loaded from / saved to
    world_<key>.npz there."""
    path = os.path.join(cache_dir, f"world_{world_key(muons, cfg, dg)}.npz") if cache_dir else None
    if path and os.path.exists(path):
        return WorldPath.load(path)
    o = np.asarray(muons["origin"], np.float64)
    d = np.asarray(muons["direction"], np.float64)
    n = len(o)
    blo, bhi = bars_box(dg, cfg.margin_mm)
    y_plane = float(o[:, 1].max()) + 1.0 if n else 0.0
    bw = below_world(cfg.gdml, blo, bhi, y_plane, tubes=cfg.tubes, tube_skip=cfg.tube_skip)
    mats = tuple(bw.mats)
    mid = {m: i for i, m in enumerate(mats)}
    t_end = np.minimum(_t_end(dg, o, d, cfg.crv_pad_mm), exit_t(o, d, blo, bhi))
    out = []
    for a in range(0, n, chunk):
        sl = np.arange(a, min(a + chunk, n))
        s0 = 0.0
        act = sl[t_end[sl] > 0]
        while len(act):
            L = np.minimum(cfg.step_mm, t_end[act] - s0)
            col = bw.column(o[act] + d[act] * s0, d[act], L, moments=True)
            for m, (ln, m1, _) in col.items():
                q = np.flatnonzero(ln > 1e-6)
                if len(q):
                    out.append((act[q], s0 + m1[q] / ln[q] - ln[q] / 2, ln[q], np.full(len(q), mid[m], np.int16)))
            s0 += cfg.step_mm
            act = act[t_end[act] > s0]
        if log:
            log(f"world: {min(a + chunk, n)} of {n} muons")
    if out:
        mu_, t_, L_, m_ = (np.concatenate([r[j] for r in out]) for j in range(4))
    else:
        mu_, t_, L_, m_ = np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0, np.int16)
    od = np.lexsort((t_, mu_))
    defs = json.dumps([[m, v.rho, v.I_eV, dict(v.fractions)] for m, v in bw.material.items()
                       if m not in materials.BY_NAME and m not in bw.substituted])
    wp = WorldPath(n, mats, mu_[od].astype(np.int64), t_[od].astype(np.float32), L_[od].astype(np.float32), m_[od],
                   defs)
    if log:
        log(f"world: {len(wp.L)} elements, {len(np.unique(wp.muon))} muons with material, materials {mats}; from the "
            f"GDML {bw.from_gdml}; as concrete {bw.substituted}")
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        wp.save(tmp)
        os.replace(tmp, path)
    return wp


def affected(bw, origin, direction, p, lo, hi, f_min, sy_min, chunk=100_000):
    """Muons whose straight line meets enough material before leaving [lo, hi] (BelowConfig)."""
    out = np.zeros(len(p), bool)
    for a in range(0, len(p), chunk):
        sl = slice(a, a + chunk)
        o, d, pp = origin[sl], direction[sl], p[sl]
        t = exit_t(o, d, lo, hi)
        col = bw.column(o, d, t, moments=True)
        if not col:
            continue
        f = bw.range_fraction(col, pp)
        _, sy = bw.highland_sigma(col, pp, t)
        out[sl] = (f >= f_min) | (sy >= sy_min)
    return out


def replicas_key(muons, cfg, dg):
    """Cache key of a replica set. It holds neither the device batch nor the platform: replica sets that differ only
    by them agree to float rounding and share a key."""
    h = hashlib.sha256(b"below-replicas-v1")
    backend = replica_backend(cfg.backend, cfg.tubes)
    if backend != "jax" and len(muons["p"]) > BUILD_BLOCK:   # numpy: blocks after the first draw from their own
        h.update(f"build-block{BUILD_BLOCK}".encode())        # streams (device replicas do not depend on blocks)
    for k in ("origin", "direction", "p"):
        a = np.ascontiguousarray(np.asarray(muons[k], np.float64))
        h.update(f"{k}{a.shape}".encode())
        h.update(a.tobytes())
    h.update(repr(replace(cfg, gdml="", backend=backend)).encode())   # the GDML by its content, below
    with open(cfg.gdml, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    h.update(np.ascontiguousarray(bars_box(dg)).tobytes())
    # every source the replicas depend on: this module, the crv transport shim, the Mu2e materials and all of hep-simkernels (the
    # transport, world column, energy loss, radiative loss and materials live there; a pin bump changes the key)
    import hepsimkernels
    from .. import transport as crv_tr
    hsk = os.path.dirname(os.path.abspath(hepsimkernels.__file__))
    srcs = [os.path.abspath(__file__), crv_tr.__file__, materials.__file__]   # + the Mu2e material definitions
    srcs += sorted(os.path.join(r, f) for r, _, fs in os.walk(hsk) for f in fs if f.endswith(".py"))
    if backend == "jax":
        import jax
        from mu2efastsim import precision as dprec
        from .. import eloss_transport_jax as sampling
        srcs.append(sampling.__file__)
        h.update(f"jax {jax.__version__} {dprec.NAME} matmul {dprec.MATMUL} track-keys-v1".encode())
    for src in srcs:
        with open(src, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:32]


BUILD_BLOCK = 50_000   # affected muons transported together (numpy backend: block i > 0 rng seeded (seed, i); the
                       # device backend's replicas do not depend on blocks); a sample with fewer gets one call


def build_replicas(muons, cfg, dg, cache_dir=None, log=None):
    """Replicas of the muons that the below-plane material affects (BelowConfig), for design geometry dg's CRV box
    (the stock box: designs stay near it); with cache_dir loaded from / saved to below_<key>.npz there."""
    path = os.path.join(cache_dir, f"below_{replicas_key(muons, cfg, dg)}.npz") if cache_dir else None
    if path and os.path.exists(path):
        return Replicas.load(path)
    o = np.asarray(muons["origin"], np.float64)
    d = np.asarray(muons["direction"], np.float64)
    p = np.asarray(muons["p"], np.float64)
    blo, bhi = bars_box(dg, cfg.margin_mm)
    y_plane = float(o[:, 1].max()) + 1.0 if len(o) else 0.0
    bw = below_world(cfg.gdml, blo, bhi, y_plane, tubes=cfg.tubes, tube_skip=cfg.tube_skip)
    lo, hi = bars_box(dg, cfg.crv_pad_mm)
    if cfg.affect not in AFFECT:
        raise ValueError(f"below affect {cfg.affect!r}: expected one of {AFFECT}")
    backend = replica_backend(cfg.backend, cfg.tubes)
    st = device_transport(bw, lo, hi, cfg.step_mm) if backend == "jax" else None
    if cfg.affect == "all":
        aff = np.arange(len(p))
    elif st is not None:
        aff = np.flatnonzero(device_affected(st, o, d, p, lo, hi, cfg.f_min, cfg.sy_min_mm))
    else:
        aff = np.flatnonzero(affected(bw, o, d, p, lo, hi, cfg.f_min, cfg.sy_min_mm))
    if log:
        log(f"below: {len(aff)} of {len(p)} muons affected ({bw.n_pieces} pieces, materials {bw.mats}; "
            f"backend {backend})")
    R = int(cfg.replicas)
    parts = []
    for i, a in enumerate(range(0, len(aff), BUILD_BLOCK)):   # blocks bound the transport's memory
        ka = aff[a:a + BUILD_BLOCK]
        if st is not None:
            seg = device_replicas(st, o, d, p, ka, R, cfg.seed, lo, hi)
        else:
            ro, rd, rp = np.repeat(o[ka], R, 0), np.repeat(d[ka], R, 0), np.repeat(p[ka], R)
            rng = np.random.default_rng(cfg.seed if i == 0 else [cfg.seed, i])
            seg, _, _, _ = transport_replicas(rng, bw, ro, rd, rp, lo, hi, step=cfg.step_mm)
        parts.append((seg[0] + a * R,) + tuple(seg[1:]))
        if log and len(aff) > BUILD_BLOCK:
            log(f"below: replicas of {min(a + BUILD_BLOCK, len(aff))} of {len(aff)} affected muons")
    seg = tuple(np.concatenate([q[j] for q in parts]) for j in range(6)) if parts else \
        (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0))
    rep = Replicas(len(p), R, aff, *seg)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        rep.save(tmp)
        os.replace(tmp, path)
    return rep


@dataclass
class TrackView:
    """Lines the design scoring crosses with the bars: segment s runs on origin[s] + t direction[s] for t in
    [t0[s], t1[s]) (t = path length from the muon's plane state: the virtual origin keeps the path for timing and
    loss order), belongs to replica rep[s]; replica r to muon rep_muon[r] with weight rep_w[r]."""
    origin: np.ndarray
    direction: np.ndarray
    p: np.ndarray
    t0: np.ndarray
    t1: np.ndarray
    rep: np.ndarray
    rep_muon: np.ndarray
    rep_w: np.ndarray
    n: int
    straight: bool
    rep_proxy: np.ndarray = None   # replica r's muon line enters the CE-like region (replicas only)
    world: object = None           # WorldPath on the straight lines (segment = muon; mode "range")

    @property
    def n_rep(self):
        return len(self.rep_muon)


def track_view(muons):
    """Straight lines (no muons['below']) or, for the affected muons, their replica segments (their straight line
    gets weight 0 and no segment). A block of a sample with replicas (muons["replica_view"], fom.sub_muons) is the
    replica view even when none of its muons is affected: its lines are then unbounded segments, as they are in the
    whole sample's view, so crossings_reach takes the same path for them in any block."""
    o = np.asarray(muons["origin"])
    d = np.asarray(muons["direction"])
    p = np.asarray(muons["p"], np.float64)
    n = len(p)
    rp = muons.get("below")
    if rp is None or not (len(rp.aff) or muons.get("replica_view")):
        z = np.arange(n)
        return TrackView(o, d, p, np.zeros(n), np.full(n, np.inf), z, z, np.ones(n), n, True,
                         world=muons.get("world"))
    base = np.ones(n, bool)
    base[rp.aff] = False
    b = np.flatnonzero(base)
    nr = len(rp.aff) * rp.R
    st = np.asarray(rp.start, o.dtype)
    sd = np.asarray(rp.direction, d.dtype)
    from . import fom as F
    origin = np.concatenate([o[b], st - sd * rp.offset[:, None].astype(o.dtype)])
    direction = np.concatenate([d[b], sd])
    rep_muon = np.r_[np.arange(n), np.repeat(rp.aff, rp.R)]
    return TrackView(origin, direction, np.r_[p[b], rp.p], np.r_[np.zeros(len(b)), rp.offset],
                     np.r_[np.full(len(b), np.inf), rp.offset + rp.length], np.r_[b, n + rp.seg_rep], rep_muon,
                     np.r_[base.astype(float), np.full(nr, 1.0 / rp.R)], n, False,
                     F.proxy_hits(o, d)[rep_muon])


CROSSINGS_BACKENDS = ("auto", "numpy", "jax", "device")


def resolve_backend(backend, straight):
    """The backend of crossings and stack_reach called one at a time: "auto" is "jax" on a view with replica segments
    (several times faster there) when JAX is installed, else "numpy" (straight lines: no gain); "device" (the
    crossings and the stack in one device call, crossings_reach) is "jax" here; "numpy" and "jax" as given."""
    if backend not in CROSSINGS_BACKENDS:
        raise ValueError(f"backend {backend!r}: expected one of {CROSSINGS_BACKENDS}")
    if backend == "auto":
        from . import veto as V
        return "jax" if not straight and V.jax_available() else "numpy"
    return "jax" if backend == "device" else backend


def crossings_reach(dg, tv, dtype, model="range_out", stack=True, backend="auto"):
    """(idx, pos, Reach): crossings, then stack_reach on them. backend "device", and "auto" where it applies (a view
    with replica segments, model range_out with the stack, JAX installed): both in one device call per block
    (stack_jax.crossings_reach: the same rows and values to rounding, no host loop over sectors or path ranks);
    otherwise the two calls with resolve_backend's choice."""
    from . import veto as V
    if backend not in CROSSINGS_BACKENDS:
        raise ValueError(f"backend {backend!r}: expected one of {CROSSINGS_BACKENDS}")
    if backend in ("auto", "device") and not tv.straight and tv.world is None and model == "range_out" and stack \
            and V.jax_available():
        from . import stack_jax as SX
        return SX.crossings_reach(dg, tv, dtype)
    idx, pos = crossings(dg, tv, dtype, backend)
    return idx, pos, stack_reach(dg, tv, idx, pos, model, stack, backend, dtype)


def crossings(dg, tv, dtype, backend="auto"):
    """veto.sector_crossings on the view's lines, rows outside their segment's window dropped. backend "jax": the
    slab, window and compaction on the device (segments_jax.sector_crossings; the same rows); "auto": jax on a view
    with replica segments (several times faster there), numpy on straight lines (no gain)."""
    from . import veto as V
    backend = resolve_backend(backend, tv.straight)
    if backend == "jax":
        from . import segments_jax as SJ
        idx, pos = SJ.sector_crossings(dg, tv.origin, tv.direction, None if tv.straight else tv.t0,
                                       None if tv.straight else tv.t1, dtype)
    else:
        idx, pos = V.sector_crossings(dg, tv.origin, tv.direction, dtype)
    if tv.straight or not len(idx):
        return idx, pos
    t = _row_t(dg, tv, idx, pos)
    s = idx[:, 0]
    ok = (t >= tv.t0[s]) & (t < tv.t1[s])
    return idx[ok], pos[ok]


def _row_t(dg, tv, idx, pos):
    cw = dg.center[idx[:, 1]] + np.einsum("mi,mij->mj", np.asarray(pos[:, :3], np.float64),
                                          dg.axes[dg.sector[idx[:, 1]]])
    return np.einsum("mi,mi->m", cw - np.asarray(tv.origin, np.float64)[idx[:, 0]],
                     np.asarray(tv.direction, np.float64)[idx[:, 0]])


# ---------------------------------------------------------------------------------------------------------------------
# the designed stack in path order (stock range_out): bars, absorbers and the modules' aluminium sheets, the kinetic
# energy carried through the CSDA range tables, the stop point straggled by RANGE_STRAGGLE as weighted sub-tracks

SHEET_STRONGBACK_MM = 12.7    # Offline crs.strongBackThickness: on the layer-0 face (CosmicRayShieldMaker)
SHEET_THIN_MM = 3.175         # Offline crs.aluminumSheetThickness: on the last layer's face
REACH_EPS = 1e-3              # reach probabilities within this of 0 or 1 count as certain
STACK_MODELS = ("range_out", "mean")
_SHEETS = {}


def module_sheets(dg):
    """(sector [k], centre [k, 3] Mu2e, local half lengths [k, 3]) of the aluminium sheets of every module of a sector
    with absorbers: the strongback on the layer-0 face and the thin sheet on the last layer's face, each over its
    layer's extent (Offline CosmicRayShieldMaker), from the design's bars (stock, placed and swapped modules alike)."""
    hit = _SHEETS.get(id(dg))
    if hit is not None and hit[0] is dg:
        return hit[1]
    secs, cens, hls = [], [], []
    for s in np.unique(dg.abs_sector):
        A = dg.axes[s]
        b = np.flatnonzero(dg.sector == s)
        if not len(b):
            continue
        loc = dg.center[b] @ A.T
        blo, bhi = loc - dg.halflen[b], loc + dg.halflen[b]
        for m in np.unique(dg.module[b]):
            q = np.flatnonzero(dg.module[b] == m)
            lay = dg.layer[b[q]]
            if lay.max() == lay.min():
                continue
            for lyr, th, sgn in ((lay.min(), SHEET_STRONGBACK_MM, -1.0), (lay.max(), SHEET_THIN_MM, 1.0)):
                r = q[lay == lyr]
                lo, hi = blo[r].min(0), bhi[r].max(0)
                c, h = (lo + hi) / 2, (hi - lo) / 2
                c[0] = lo[0] - th / 2 if sgn < 0 else hi[0] + th / 2
                h[0] = th / 2
                secs.append(int(s))
                cens.append(c @ A)
                hls.append(h)
    out = (np.asarray(secs, np.int64), np.asarray(cens, float).reshape(-1, 3), np.asarray(hls, float).reshape(-1, 3))
    if len(_SHEETS) > 64:
        _SHEETS.clear()
    _SHEETS[id(dg)] = (dg, out)
    return out


@dataclass
class Reach:
    """The crossings a design scores after the stack: rows `uniq` of the crossing table that some sub-track reaches,
    with their local in/out (the stopping bar's cut at the mean stop) and |p| at the middle of the traversed path;
    the expanded rows (`rows` into uniq, `rep` the sub-track) and per sub-track its muon, weight and whether it stops
    before the CE-like region, and its track-view row (sub_rep: the line or replica it is an alternative of). identity:
    one sub-track per muon with weight 1 (rep = muon)."""
    uniq: np.ndarray
    pos: np.ndarray
    p: np.ndarray
    rows: np.ndarray
    rep: np.ndarray
    rep_muon: np.ndarray
    rep_w: np.ndarray
    stopped: np.ndarray
    n: int
    identity: bool
    sub_rep: np.ndarray = None

    @property
    def n_rep(self):
        return len(self.rep_muon)


def _tables(mats):
    return [_range_table(m) for m in mats]


_RANGE_CODE_OFFSET = 1e15   # per-material offset of _RangeTables' inverse search (stack_jax reproduces it)


class _RangeTables:
    """CSDA range R(T) and its inverse for several materials at once (code per value); the stock tables share their
    T grid (transport._range_loss)."""

    def __init__(self, tabs):
        self.tg = tabs[0][0]
        for tg, _ in tabs:
            if len(tg) != len(self.tg) or not np.allclose(tg, self.tg):
                raise ValueError("range tables on different T grids")
        # monotone (Bethe below ~1 MeV is not: the lowest bins of a table may not rise), so R and T(R) invert
        self.rg = np.maximum.accumulate(np.stack([rg for _, rg in tabs]), axis=1)
        self.G = len(self.tg)
        self.off = _RANGE_CODE_OFFSET * np.arange(len(tabs))
        self.flat = (self.rg + self.off[:, None]).ravel()

    def range(self, T, c):
        T = np.clip(np.asarray(T, np.float64), 0.0, self.tg[-1])
        j = np.clip(np.searchsorted(self.tg, T) - 1, 0, self.G - 2)
        f = (T - self.tg[j]) / (self.tg[j + 1] - self.tg[j])
        return self.rg[c, j] + f * (self.rg[c, j + 1] - self.rg[c, j])

    def energy(self, R, c):
        R = np.clip(np.asarray(R, np.float64), 0.0, self.rg[c, -1])
        k = np.searchsorted(self.flat, R + self.off[c]) - 1
        j = np.clip(k - c * self.G, 0, self.G - 2)
        r0, r1 = self.rg[c, j], self.rg[c, j + 1]
        f = np.where(r1 > r0, (R - r0) / np.where(r1 > r0, r1 - r0, 1.0), 0.0)
        return self.tg[j] + f * (self.tg[j + 1] - self.tg[j])


def _phi(z):
    """Standard normal CDF (Abramowitz-Stegun 7.1.26 erf, |error| < 1.5e-7)."""
    z = np.asarray(z, np.float64)
    x = np.abs(z) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
        * np.exp(-x * x)
    return 0.5 * (1.0 + np.sign(z) * y)


def stack_reach(dg, tv, idx, pos, model="range_out", stack=True, backend="numpy", dtype=np.float64):
    """The designed stack on the view's lines (Reach). model "range_out" (stock range_out): the bars (polystyrene),
    absorbers (the design's material) and module sheets (G4_Al, module_sheets) in path order; the kinetic energy at
    each from the CSDA range tables (transport._range_loss: T(R(T) - L)), the stop point straggled by RANGE_STRAGGLE
    of the stack material path to it, so a layer near the stop is reached with a probability: the muon becomes weighted
    sub-tracks, one per reachable layer set. "mean": veto.stack_range (mean loss at the entry |p|, no sheets; straight
    lines only). A sub-track stops when it does not reach the CE-like region (its muon's line enters it) or, when the
    line misses that region, when it stops in the stack; replicas also stop where the world stopped them. stack False:
    no stack material (the world's stops only). backend: the absorber and sheet crossings, "numpy" (veto._paths) or
    "jax" (segments_jax.box_paths: candidates on the device in `dtype`, the same rows in each segment's window), or
    "auto" as for the bar crossings (resolve_backend)."""
    from . import fom as F
    from . import veto as V
    from .. import transport as TR
    if model not in STACK_MODELS:
        raise ValueError(f"stack model must be one of {STACK_MODELS}")
    paths_jax = resolve_backend(backend, tv.straight) == "jax"   # checked here: every model and stack setting
    n_seg = len(tv.p)
    n_rep = tv.n_rep
    m_rows = len(idx)
    if model == "mean":
        if not tv.straight or tv.world is not None:
            raise ValueError("stack model 'mean' takes straight lines without below-plane material "
                             "(no FomConfig.below)")
        if stack:
            keep, stopped = V.stack_range(dg, tv.origin, tv.direction, tv.p, idx, pos,
                                          F.proxy_entry_t(tv.origin, tv.direction))
        else:
            keep, stopped = np.ones(m_rows, bool), np.zeros(n_rep, bool)
        u = np.flatnonzero(keep)
        return Reach(u, pos[u], np.asarray(tv.p, np.float64)[idx[u, 0]], np.arange(len(u)), idx[u, 0].astype(np.int64),
                     np.arange(n_rep), np.ones(n_rep), stopped, tv.n, True, np.arange(n_rep))
    origin = np.asarray(tv.origin, np.float64)
    direction = np.asarray(tv.direction, np.float64)
    ke_seg = np.sqrt(np.asarray(tv.p, np.float64) ** 2 + eloss.MMU ** 2) - eloss.MMU
    # elements: bars (crossing rows), absorbers, sheets; inside their segment's window
    t_bar = _row_t(dg, tv, idx, pos) if m_rows else np.zeros(0)
    L_bar = np.linalg.norm(np.asarray(pos[:, 3:] - pos[:, :3], np.float64), axis=1) if m_rows else np.zeros(0)
    parts = [(idx[:, 0].astype(np.int64), t_bar, L_bar, np.zeros(m_rows, np.int64), np.arange(m_rows))]
    if stack:
        ssec, scen, shl = module_sheets(dg)
        for code, (bs, bc, bh) in ((1, (dg.abs_sector, dg.abs_center, dg.abs_halflen)), (2, (ssec, scen, shl))):
            if not len(bs):
                continue
            if paths_jax:
                from . import segments_jax as SJ
                ab = SJ.box_paths(dg.axes, bs, bc, bh, origin, direction, tv.t0, tv.t1, dtype)
            else:
                ab = V._paths(dg.axes, bs, bc, bh, origin, direction)
            sa = ab[:, 0].astype(np.int64)
            ok = (ab[:, 2] >= tv.t0[sa]) & (ab[:, 2] < tv.t1[sa]) & (ab[:, 3] > ab[:, 2])
            ab, sa = ab[ok], sa[ok]
            parts.append((sa, ab[:, 2], ab[:, 3] - ab[:, 2], np.full(len(sa), code), np.full(len(sa), -1)))
    wmats = ()
    if tv.world is not None and len(tv.world.L):         # the world on the straight lines: elements of codes 3..
        wp = tv.world
        wmats = wp.mats
        parts.append((wp.muon, wp.t.astype(np.float64), wp.L.astype(np.float64), 3 + wp.mat.astype(np.int64),
                      np.full(len(wp.L), -1)))
    seg, t, L, code, brow = (np.concatenate([p_[j] for p_ in parts]) for j in range(5))
    world_el = code >= 3
    rep = tv.rep[seg] if len(seg) else np.zeros(0, np.int64)
    order = np.lexsort((t, rep))
    seg, t, L, code, brow, rep = seg[order], t[order], L[order], code[order], brow[order], rep[order]
    ne = len(seg)
    first = np.r_[True, rep[1:] != rep[:-1]] if ne else np.zeros(0, bool)
    gstart = np.flatnonzero(first)
    rank = np.arange(ne) - np.repeat(gstart, np.diff(np.r_[gstart, ne])) if ne else np.zeros(0, np.int64)
    Lc = np.where(world_el, L, L if stack else 0.0)     # stack False: the bars are crossed, nothing is lost there
    mlist = [materials.POLYSTYRENE, materials.get(dg.absorber_material), materials.get("G4_Al")] + \
        (tv.world.materials() if wmats else [])
    tabs = _tables(mlist)
    rho = np.array([m.rho for m in mlist])[code] if ne else np.zeros(0)   # g/cm3: straggling on the areal density
    Rtab = _RangeTables(tabs)
    # the mean CSDA chain per sub-track: kinetic energy at each element, material path to it, the mean stop
    cum = np.zeros(n_rep)                      # stack loss so far
    mcum = np.zeros(n_rep)                     # stack material path so far
    m_in = np.zeros(ne)
    R_in = np.zeros(ne)
    m_stop = np.full(n_rep, np.inf)
    T_last = np.full(n_rep, np.nan)
    c_last = np.zeros(n_rep, np.int64)
    for k in range(int(rank.max()) + 1 if ne else 0):
        sel = np.flatnonzero(rank == k)
        r_ = rep[sel]
        cs = code[sel]
        T_in = np.maximum(ke_seg[seg[sel]] - cum[r_], 0.0)
        R = Rtab.range(T_in, cs)
        ro = R - Lc[sel]
        T_out = np.where(ro > 0, Rtab.energy(np.maximum(ro, 0.0), cs), 0.0)
        m_in[sel] = mcum[r_]
        R_in[sel] = R
        new_stop = np.isinf(m_stop[r_]) & (R <= Lc[sel]) & (Lc[sel] > 0)
        m_stop[r_[new_stop]] = mcum[r_[new_stop]] + R[new_stop] * rho[sel][new_stop] / 10.0
        cum[r_] += T_in - T_out
        mcum[r_] += Lc[sel] * rho[sel] / 10.0
        T_last[r_] = T_out
        c_last[r_] = code[sel]
    go = np.flatnonzero(np.isinf(m_stop) & np.isfinite(T_last))   # through: the residual range in its last material
    if len(go):
        m_stop[go] = mcum[go] + Rtab.range(T_last[go], c_last[go]) * np.array([m.rho for m in mlist])[c_last[go]] / 10.0
    sig = TR.RANGE_STRAGGLE * np.where(np.isfinite(m_stop), m_stop, 0.0)

    def p_reach(r, m):
        z = (m_stop[r] - m) / np.where(sig[r] > 0, sig[r], 1.0)
        return np.where(np.isinf(m_stop[r]), 1.0, np.where(sig[r] > 0, _phi(z), (m < m_stop[r]).astype(float)))

    # bars: reach probability, |p| at the middle of the traversed path, the stopping bar cut at the (straggled) stop
    isb = brow >= 0
    bi = np.flatnonzero(isb)
    rb = rep[bi]
    P_b = p_reach(rb, m_in[bi])
    post = m_in[bi] >= np.where(np.isfinite(m_stop[rb]), m_stop[rb], np.inf)        # beyond the mean stop
    r_virt = np.maximum((m_stop[rb] + sig[rb] - m_in[bi]) * 10.0 / materials.POLYSTYRENE.rho, 0.5)   # g/cm2 -> mm
    Rb = np.where(post, r_virt, R_in[bi])
    Leff = np.minimum(L[bi], Rb)
    tg0, rg0 = tabs[0]
    p_mid = np.sqrt(np.interp(np.maximum(Rb - Leff / 2, 0.0), rg0, tg0) ** 2 + 2 * eloss.MMU *
                    np.interp(np.maximum(Rb - Leff / 2, 0.0), rg0, tg0))
    frac = np.where(L[bi] > 0, Leff / np.where(L[bi] > 0, L[bi], 1.0), 1.0)
    if not stack:
        p_mid, frac = np.asarray(tv.p, np.float64)[seg[bi]], np.ones(len(bi))
    # gate: the CE-like region (its muon's line enters it) or, for lines that miss it, the end of the stack
    tp = F.proxy_entry_t(origin, direction)
    inwin = np.isfinite(tp) & (tp >= tv.t0) & (tp < tv.t1)
    t_px = np.full(n_rep, np.inf)
    s_in = np.flatnonzero(inwin)
    if len(s_in):
        o2 = np.lexsort((tp[s_in], tv.rep[s_in]))
        s_in = s_in[o2]
        f2 = np.r_[True, tv.rep[s_in][1:] != tv.rep[s_in][:-1]]
        t_px[tv.rep[s_in][f2]] = tp[s_in][f2]
    if tv.straight:
        rep_proxy = np.isfinite(t_px)
    else:
        rep_proxy = tv.rep_proxy
    m_gate = mcum.copy()                                # lines that miss the region: the end of the stack
    if ne:
        w = t < t_px[rep]
        m_px = np.bincount(rep[w], weights=Lc[w] * rho[w] / 10.0, minlength=n_rep)
        m_gate = np.where(rep_proxy, m_px, m_gate)
    allr = np.arange(n_rep)
    P_g = np.where(rep_proxy, np.where(np.isfinite(t_px), p_reach(allr, m_gate), 0.0),   # not on any segment: stopped
                   np.where(mcum > 0, p_reach(allr, m_gate), 1.0))
    return _sub_tracks(tv, rb, m_in[bi], P_b, brow[bi], frac, p_mid, P_g, m_gate, pos)


def _sub_tracks(tv, rb, m_in_b, P_b, brow_b, frac, p_mid, P_g, m_gate, pos):
    """stack_reach's sub-tracks from the reach of its bars (per bar element in path order: replica rb, material path
    m_in_b, reach probability P_b, crossing row brow_b, kept fraction frac, |p| p_mid) and of its gate (per replica:
    P_g at material path m_gate): the Reach."""
    n_rep = tv.n_rep
    # uncertain events (bars, gate) grouped by material coordinate, in order, per sub-track
    unc_b = (P_b > REACH_EPS) & (P_b < 1 - REACH_EPS)
    unc_g = (P_g > REACH_EPS) & (P_g < 1 - REACH_EPS)
    ev_r = np.r_[rb[unc_b], np.flatnonzero(unc_g)]
    ev_m = np.r_[m_in_b[unc_b], m_gate[unc_g]]
    ev_P = np.r_[P_b[unc_b], P_g[unc_g]]
    oe = np.lexsort((ev_m, ev_r))
    ev_r, ev_m, ev_P = ev_r[oe], ev_m[oe], ev_P[oe]
    newg = np.r_[True, (ev_r[1:] != ev_r[:-1]) | (ev_m[1:] != ev_m[:-1])] if len(ev_r) else np.zeros(0, bool)
    gid = np.cumsum(newg) - 1                            # global group id
    g_r, g_P = ev_r[newg], ev_P[newg]
    g_first = np.r_[True, g_r[1:] != g_r[:-1]] if len(g_r) else np.zeros(0, bool)
    g_s = np.flatnonzero(g_first)
    g_j = np.arange(len(g_r)) - np.repeat(g_s, np.diff(np.r_[g_s, len(g_r)])) + 1 \
        if len(g_r) else np.zeros(0, np.int64)       # 1-based position of the group within its sub-track
    K = np.bincount(g_r, minlength=n_rep) if len(g_r) else np.zeros(n_rep, np.int64)
    nsub = K + 1
    base = np.r_[0, np.cumsum(nsub)[:-1]]
    # weights: P_k - P_{k+1} with P_0 = 1, P_{K+1} = 0
    Pext = np.ones(int(nsub.sum()) + n_rep)
    pbase = base + np.arange(n_rep)                      # Pext offset of sub-track r: P_0 .. P_{K+1}
    Pext[pbase + K + 1] = 0.0
    if len(g_r):
        Pext[pbase[g_r] + g_j] = g_P
    wsub = Pext[np.repeat(pbase, nsub) + _within(nsub)] - Pext[np.repeat(pbase, nsub) + _within(nsub) + 1]
    sub_muon = np.repeat(tv.rep_muon, nsub)
    sub_w = np.repeat(tv.rep_w, nsub) * np.clip(wsub, 0.0, 1.0)
    # gate per sub-track: certain, or uncertain group j: reached by sub-tracks k >= j
    k_sub = _within(nsub)
    reach_g = np.repeat(P_g >= 1 - REACH_EPS, nsub)
    if unc_g.any():
        is_gate_ev = np.r_[np.zeros(int(unc_b.sum()), bool), np.ones(int(unc_g.sum()), bool)][oe]
        gj_ev = g_j[gid]
        gate_j = np.zeros(n_rep, np.int64)
        gate_j[ev_r[is_gate_ev]] = gj_ev[is_gate_ev]
        rr = np.repeat(np.arange(n_rep), nsub)
        reach_g = np.where(np.repeat(unc_g, nsub), k_sub >= gate_j[rr], reach_g)
    stopped = ~reach_g
    # rows: certain bars in every sub-track of theirs, uncertain bars of group j in sub-tracks k >= j
    keep_b = P_b > REACH_EPS
    start = np.zeros(len(rb), np.int64)
    if unc_b.any():
        is_bar_ev = np.r_[np.ones(int(unc_b.sum()), bool), np.zeros(int(unc_g.sum()), bool)][oe]
        jb = np.zeros(len(rb), np.int64)
        src = np.r_[np.flatnonzero(unc_b), np.full(int(unc_g.sum()), -1)][oe]
        jb[src[is_bar_ev]] = g_j[gid][is_bar_ev]
        start = np.where(unc_b, jb, 0)
    kb = np.flatnonzero(keep_b)
    cnt = nsub[rb[kb]] - start[kb]
    rows_b = np.repeat(kb, cnt)
    k_e = np.repeat(start[kb], cnt) + _within(cnt)
    rep_e = base[rb[rows_b]] + k_e
    # unique reached rows, in crossing-table order
    uniq = brow_b[kb]                                   # crossing rows of the kept bars
    pos_u = np.array(pos[uniq], np.float64)
    fr = frac[kb]
    pos_u[:, 3:] = pos_u[:, :3] + (pos_u[:, 3:] - pos_u[:, :3]) * fr[:, None]
    o_u = np.argsort(uniq, kind="stable")
    inv = np.empty(len(o_u), np.int64)
    inv[o_u] = np.arange(len(o_u))
    rows = inv[np.searchsorted(kb, rows_b)]
    identity = bool(tv.straight and (nsub == 1).all())
    return Reach(uniq[o_u], pos_u[o_u].astype(pos.dtype), p_mid[kb][o_u], rows, rep_e.astype(np.int64), sub_muon,
                 sub_w, stopped, tv.n, identity, np.repeat(np.arange(n_rep), nsub))


def _within(counts):
    """0 .. c-1 for each count c, concatenated."""
    counts = np.asarray(counts, np.int64)
    tot = int(counts.sum())
    return np.arange(tot) - np.repeat(np.cumsum(counts) - counts, counts)


def sub_track_keys(muons, reach):
    """uint64 key per sub-track of the Reach: its muon's veto.track_keys (from the muon's own state) and the ordinal of
    its line or replica among the muon's (sub_rep), so the time-window samples of a muon depend neither on the sample it
    is scored in nor on the design: the stack splits a line into weighted alternatives (sub-tracks), which share their
    line's samples. Without sub_rep: the ordinal among the muon's sub-tracks."""
    from . import veto as V
    km = V.track_keys(muons["origin"], muons["direction"], muons["p"])
    rm = np.asarray(reach.rep_muon, np.int64)
    if not len(rm):
        return np.zeros(0, np.uint64)
    line = np.arange(len(rm)) if reach.sub_rep is None else np.asarray(reach.sub_rep, np.int64)
    o = np.lexsort((line, rm))
    rs, ls = rm[o], line[o]
    new_m = np.r_[True, rs[1:] != rs[:-1]]
    new_l = new_m | np.r_[True, ls[1:] != ls[:-1]]
    rank = np.cumsum(new_l) - 1                       # distinct lines so far
    ordinal = np.empty(len(rm), np.uint64)
    ordinal[o] = (rank - np.maximum.accumulate(np.where(new_m, rank, 0))).astype(np.uint64)
    return V._mix(km[rm] ^ V._mix(ordinal))


def per_muon(reach, pm_sub):
    """(P_miss [n], live weight [n]) of the muons from their sub-tracks: P_miss averaged over the live sub-tracks
    (all of them when none is live), live weight = the weighted share of live sub-tracks."""
    if reach.identity:
        return pm_sub, (~reach.stopped).astype(np.float64)
    live = ~reach.stopped
    w = reach.rep_w
    lw = np.bincount(reach.rep_muon, weights=w * live, minlength=reach.n)
    num = np.bincount(reach.rep_muon, weights=w * live * pm_sub, minlength=reach.n)
    num_all = np.bincount(reach.rep_muon, weights=w * pm_sub, minlength=reach.n)
    den_all = np.bincount(reach.rep_muon, weights=w, minlength=reach.n)
    pm = np.where(lw > 1e-12, num / np.where(lw > 1e-12, lw, 1.0), num_all / np.where(den_all > 0, den_all, 1.0))
    return pm, np.clip(lw, 0.0, 1.0)
