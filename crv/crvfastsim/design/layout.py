"""Design layouts that can be placed in a detector envelope: the counters text of a design and its geometry.

module.build re-tiles every sector with ceil(stock extent / design pitch) modules, which overshoots into the next
sector; it is the default of fom.evaluate and is unchanged. A placed design (placement.py) instead uses this layout,
the rules of the G1 option-B stock references (user 2026-11-20/21), with every constant read from the counters file:

  tiling    per sector, the even counter count per module (within +-``max_counter_delta`` of stock) and module count
            that cover the stock extent along the gap direction most closely without exceeding it, chosen together
            with the end-strip filler (below); ties go to the count closest to stock;
  close-up  sectors that follow each other along a common gap direction in the stock geometry (same plane and
            directions, one starting where the other's stock extent ends: T1..T5, R1..R6, ...) are closed up: each
            starts where its predecessor's design modules (and filler) end, so the uncovered end strip of every
            sector (stock extent minus cover, < one filler pitch, the same in every layer) does not open a crack
            through the stack at the boundary; the strips add up at the chain's last end (``close_up``);
  fillers   each end strip that holds a module of >= 2 design counters gets a one-module sector ``<parent>F`` after
            the parent's last module (largest even count that fits; Offline's layer box assumes an even count): the
            parent's directions, length, SiPM sides, joint stagger and cuts, no FEB boxes; appended after the stock
            sectors, so the stock sector indices are unchanged;
  offset    crs.layerOffset = min(offset_stock x w / w_stock, offset_stock x (N_stock - 1) / (N - 1)): the stock
            fraction of a counter width, never more total stagger than stock; Design.layer_offset sets it instead;
            Design.layer_shifts sets a per-layer pattern instead (written as crs.layerShifts; crs.layerOffset keeps
            the reference value);
  re-tile   with Design.layer_offset or layer_shifts (``offset_retile``): layer j of a chain of staggered sectors
            (the sectors of one wall with a non-zero offset direction: T1..T5, R1..R6, L1..L3) moves by u_j =
            s_j - j x reference (s_j its shift from layer 0: j x offset, or layer_shifts[j]) along the offset
            direction, so at each free end of the chain some layers would leave a strip the reference covered.
            Every layer must still cover at least its reference extent (offset_plan): the chain moves along its gap
            direction and its high end module gets 2 m more counters (no new module joint), the length
            max u - min u ((N - 1) |offset - reference| for a scalar offset) rounded up to a counter pair; the rest
            of that pair (the slack) sticks out at the low end (fraction ``offset_anchor``) and at the high end. The
            layers that stick out may need the facing sectors (U, D1..D4) to move: placement.py solves it, gaps.py
            checks the result. Where the low end has no room (``offset_clip``, set by placement.py's offset_ends "clip"
            / "notch"), the chain moves that many mm further toward its high end: its layers stop short of their
            reference low edge by up to that much; it keeps the same extension (its high end follows the end wall the
            other chains push) and the slack goes to the high end;
  segments  off by default (``split``): every sector keeps its stock counter length, as nominal Run 2, and
            Design.max_length is ignored by the layout. With split=True a sector longer than Design.max_length is
            split along its length; segments read at both ends need
            their counter motherboards at the joint, so they are ``segment_gap`` apart (default 2 x (CMBOffset +
            CMBHalfThickness) + 2 mm = 42 mm on Run 2) and the sector grows by the gaps;
  stagger   in a segmented sector, layer j's joints move by j x ``stagger_mm`` along the length (offsetDirection
            gets a length component; CosmicRayShieldMaker and module.build both add layerOffset x offsetDirection
            per layer), the overhang going to the free end (stagger_anchor);
  FEBs      FEB width and two-FEB spacing scaled so the FEBs of neighbouring design modules do not touch;
            ``no_feb`` sectors drop their FEB boxes;
  shifts    per sector, firstCounter -= shift x layerDirection (a positive shift moves the stack against its layer
            direction); ``moves`` add a world translation [dx, dy, dz] after the shift. Both are what placement.py
            solves for.
The same counters text drives this fast model and the stock geometry of a reference (gen_geom-style overlays), so
the bars are the same in both. Triangular designs (Design.profile "triangle", module.py) tile with their own module
pitch ((counters + 1) x width / 2 plus the module gap, around 2 x the stock counter count); their counters text has
the stock (rectangular) counter keys, so it describes the module boxes, not the prisms.

offline_counters_text is the counters text a Geant4 reference builds the same bars from: counters_text with the
design's own counter keys and tiling, Offline filler names, and for prisms the keys of the Offline CRV prism geometry
(crs.counterProfile, crs.prismInterlock, crs.prismFiberFromBase; RobMina/Offline branch crv-prism-geometry).
"""
from __future__ import annotations

import dataclasses
import json
import math
import re
from dataclasses import dataclass, field

import numpy as np

from .. import geometry as G
from . import module as M

FILLER = "F"                    # filler sector name suffix: <parent>F
OFFLINE_FILLER = "s90"          # Offline filler name <parent>s90: KinKalGeomMaker maps <sector>s<k> to the parent
STOCK_FIBER_RATIO = 26.0 / 51.34    # stock fiber separation over counter width


@dataclass(frozen=True)
class LayoutConfig:
    """The layout rules of a placed design (module docstring). Defaults: the G1 option-B v3 references."""
    segment_gap: float | None = None   # mm between length segments; None = 2 x (CMBOffset + CMBHalfThickness) + 2
    stagger_mm: float = 0.0            # joint stagger per layer [mm] in segmented sectors
    fillers: bool = True               # end-strip filler sectors
    max_counter_delta: int = 6         # counters per module within +- this of stock
    feb_margin: float = 2.0            # mm between the FEBs of neighbouring modules
    split: bool = False                # split sectors longer than Design.max_length into length segments (joints
                                       # the nominal geometry does not have); False = stock counter lengths
    close_up: bool = True              # close up stock-adjacent sectors (module docstring); False = each sector at
                                       # its stock firstCounter, leaving its end strip open at the boundary
    offset_retile: bool = True         # Design.layer_offset: keep every layer's reference extent at the chain ends
                                       # (module docstring, offset_plan); False = the sectors at their stock positions
    offset_anchor: float = 0.0         # fraction of the re-tiling slack that sticks out at the low end of a chain
    offset_clip: tuple = ()            # ((first sector of a chain, mm), ...): the chain moves this much further
                                       # toward its high end (its low end has no room; module docstring)

    def __post_init__(self):
        if self.segment_gap is not None and not self.segment_gap >= 0:
            raise ValueError("segment_gap must be >= 0")
        if not self.stagger_mm >= 0:
            raise ValueError("stagger_mm must be >= 0")
        if not 0.0 <= self.offset_anchor <= 1.0:
            raise ValueError("offset_anchor must be in [0, 1]")
        if any(not (isinstance(k, str) and float(v) >= 0.0) for k, v in self.offset_clip):
            raise ValueError("offset_clip: (sector, mm >= 0) pairs")


@dataclass
class Placement:
    """Per-sector shifts along -layerDirection [mm], world moves [mm], sectors without FEB boxes."""
    shifts: dict = field(default_factory=dict)
    moves: dict = field(default_factory=dict)
    no_feb: tuple = ()

    def as_dict(self):
        return dict(shifts={k: float(v) for k, v in self.shifts.items()},
                    moves={k: [float(x) for x in v] for k, v in self.moves.items()}, no_feb=list(self.no_feb))


def read_text(counters):
    """Counters text from a path (Offline-relative or absolute) or the text itself."""
    return counters if "crs.sectorNames" in counters else open(G.find_counters(counters)).read()


def segment_gap(c, cfg=LayoutConfig()):
    if cfg.segment_gap is not None:
        return float(cfg.segment_gap)
    return 2.0 * (float(c.get("crs.CMBOffset", 0.0)) + float(c.get("crs.CMBHalfThickness", 0.0))) + 2.0


def layer_offset(c, design):
    """crs.layerOffset of a design on the stock counters c (module docstring): Design.layer_offset, else the rule
    (also for Design.layer_shifts, whose reference it is)."""
    if design.layer_offset is not None:
        return round(float(design.layer_offset), 3)
    off0, w0, n0 = float(c["crs.layerOffset"]), float(c["crs.scintillatorBarWidth"]), int(c["crs.nLayers"])
    w = design.width or w0
    n = design.n_layers or n0
    return round(min(off0 * w / w0, off0 * (n0 - 1) / max(n - 1, 1)), 3)


def module_pitch(c, ncnt, w, profile="rect"):
    gs, gl, gm = float(c["crs.gapSmall"]), float(c["crs.gapLarge"]), float(c["crs.gapBetweenModules"])
    if isinstance(profile, tuple):                     # interlocked prisms (module.layout_profile)
        return ncnt * w / 2.0 + M.interlock_shift(w, profile[1], gm)
    if profile == "triangle":
        return M.counter_offsets(ncnt, w, gs, gl, profile)[1] + gm
    return ncnt * w + (ncnt // 2 - 1) * gl + (ncnt // 2) * gs + gm


def stock_extent(c, name):
    """The stock sector's extent along its gap direction (nModules x stock pitch, CosmicRayShieldMaker)."""
    return int(c[f"crs.nModules{name}"]) * module_pitch(c, int(c[f"crs.nCountersPerModule{name}"]),
                                                         float(c["crs.scintillatorBarWidth"]))


def module_tail(c, w, profile="rect"):
    """Cover beyond n x module_pitch of a sector's modules: interlocked prisms end with the last module's outer half
    prism and the module gap (w / 2 - shift + gap); 0 otherwise (the pitch holds each module's whole footprint)."""
    if not isinstance(profile, tuple):
        return 0.0
    gm = float(c["crs.gapBetweenModules"])
    return w / 2.0 - M.interlock_shift(w, profile[1], gm) + gm


def filler_counters(c, strip, w, profile="rect"):
    """Largest even counter count of a one-module filler that fits a strip (0 if none)."""
    kf = 0
    for kk in range(2, 64 if profile == "rect" else 128, 2):
        if module_pitch(c, kk, w, profile) <= strip + 1e-6:
            kf = kk
    return kf


def tiling(c, name, w, joint, delta=6, profile="rect"):
    """(counters per module, modules, covered / stock extent): the closest cover of the stock extent without
    overshoot; joint: maximise the main modules plus the end-strip filler together. Prisms (profile "triangle"):
    counts around twice stock, within +- 2 delta."""
    ext = stock_extent(c, name)
    n_s = M.default_counters(int(c[f"crs.nCountersPerModule{name}"]), profile)
    if profile != "rect":
        delta = 2 * delta
    tail = module_tail(c, w, profile)
    best = None
    for k in range(max(2, n_s - delta), n_s + delta + 1, 2):
        n = int(math.floor((ext - tail) / module_pitch(c, k, w, profile) + 1e-6))
        if n < 1:
            continue
        cov = n * module_pitch(c, k, w, profile) + tail
        if joint:
            kf = filler_counters(c, ext - cov, w, profile)
            cov += module_pitch(c, kf, w, profile) if kf else 0.0
        key = (round(cov, 3), -abs(k - n_s))
        if best is None or key > best[0]:
            best = (key, k, n, cov / ext)
    if best is None:
        raise ValueError(f"{name}: no module of the design fits the stock sector extent")
    return best[1], best[2], best[3]


def sector_chains(c, tol=5.0):
    """{sector: its predecessor} for stock sectors that follow each other along a common gap direction: same
    gapDirection, layerDirection and offsetDirection, firstCounter offset along the gap direction by the
    predecessor's stock extent (within tol mm) and not laterally."""
    names = list(c["crs.sectorNames"])
    vec = lambda k: np.asarray(c[k], float)                          # noqa: E731
    prev = {}
    for b in names:
        for a in names:
            if a == b or any(not np.allclose(vec(f"crs.{d}{a}"), vec(f"crs.{d}{b}"))
                             for d in ("gapDirection", "layerDirection", "offsetDirection")):
                continue
            g = vec(f"crs.gapDirection{a}")
            g = g / np.linalg.norm(g)
            dv = vec(f"crs.firstCounter{b}") - vec(f"crs.firstCounter{a}")
            along = float(dv @ g)
            if abs(along - stock_extent(c, a)) < tol and np.linalg.norm(dv - along * g) < tol:
                prev[b] = a
    return prev


def end_strip(c, name, w, cfg=LayoutConfig(), profile="rect"):
    """The uncovered end strip of a sector [mm]: stock extent minus the design modules and the filler."""
    k, n, _ = tiling(c, name, w, cfg.fillers, cfg.max_counter_delta, profile)
    cov = n * module_pitch(c, k, w, profile) + module_tail(c, w, profile)
    if cfg.fillers:
        kf = filler_counters(c, stock_extent(c, name) - cov, w, profile)
        cov += module_pitch(c, kf, w, profile) if kf >= 2 else 0.0
    return stock_extent(c, name) - cov


def close_up_offsets(c, w, cfg=LayoutConfig(), profile="rect"):
    """{sector: mm} the sector moves against its gap direction to start where its chain predecessor ends.
    Interlocked prisms: where the predecessor's next module would start (its tail left out), so the prism pattern
    continues across the sector boundary as across a module boundary."""
    prev = sector_chains(c)
    out = {}
    tail = module_tail(c, w, profile)

    def off(nm):
        if nm not in out:
            p = prev.get(nm)
            out[nm] = 0.0 if p is None else off(p) + end_strip(c, p, w, cfg, profile) + tail
        return out[nm]
    for nm in c["crs.sectorNames"]:
        off(nm)
    return {k: v for k, v in out.items() if v > 1e-9}


def layer_shifts(c, design):
    """Per-layer shifts along the offset direction of a design on the stock counters c (mm, layer 0 at 0, one entry
    per layer of the design): Design.layer_shifts, else j x layer_offset."""
    n = int(design.n_layers or (len(design.layer_shifts) if design.layer_shifts else c["crs.nLayers"]))
    return M.shifts_of(design, layer_offset(c, design), n)


def mean_step(shifts):
    """The mean layer-to-layer step of a shift pattern, (s_last - s_0) / (N - 1): the scalar offset of a uniform one."""
    s = np.asarray(shifts, float)
    return float((s[-1] - s[0]) / (len(s) - 1)) if len(s) > 1 else 0.0


def wall_groups(c, tol=1.0, singletons=False):
    """Stock sectors grouped by wall: the same layer and gap directions and layer 0 in the same plane (within tol mm
    along the layer direction): [[names]] in counters-file order; walls of one sector only with singletons."""
    walls = {}
    for nm in c["crs.sectorNames"]:
        n = np.asarray(c[f"crs.layerDirection{nm}"], float)
        g = np.asarray(c[f"crs.gapDirection{nm}"], float)
        key = (tuple(np.round(n, 6)), tuple(np.round(g, 6)),
               round(float(np.asarray(c[f"crs.firstCounter{nm}"], float) @ n) / tol))
        walls.setdefault(key, []).append(nm)
    return [v for v in walls.values() if singletons or len(v) > 1]


def offset_chains(c, tol=1.0):
    """The chains of staggered sectors: per wall (same layer, gap and offset directions, layer 0 in the same plane
    within tol mm), the stock sectors whose offset direction has a component along the gap direction, ordered by
    their start along it. [(sector names, unit gap direction, offset component along it)]."""
    names = list(c["crs.sectorNames"])
    vec = lambda k: np.asarray(c[k], float)                          # noqa: E731
    walls = {}
    for nm in names:
        g = vec(f"crs.gapDirection{nm}")
        g = g / np.linalg.norm(g)
        sig = float(vec(f"crs.offsetDirection{nm}") @ g)
        if abs(sig) < 1e-9:
            continue
        n = vec(f"crs.layerDirection{nm}")
        key = (tuple(np.round(n, 6)), tuple(np.round(g, 6)), tuple(np.round(vec(f"crs.offsetDirection{nm}"), 6)),
               round(float(vec(f"crs.firstCounter{nm}") @ n) / tol))
        walls.setdefault(key, []).append(nm)
    out = []
    for key, secs in walls.items():
        g = np.asarray(key[1], float)
        secs = sorted(secs, key=lambda nm: float(vec(f"crs.firstCounter{nm}") @ g))
        out.append((secs, g, float(vec(f"crs.offsetDirection{secs[0]}") @ g)))
    return out


def offset_plan(c, design, cfg=LayoutConfig()):
    """The re-tiling of every staggered chain for Design.layer_offset or layer_shifts (module docstring), on the
    stock counters c:
    per chain {sectors, end (the sector whose last module grows), extra_counters, shift (mm along the gap
    direction, every sector of the chain), slack, per-layer shift u_j, low / high protrusion, clip and the largest
    shortfall of a layer at the low end}. Empty without either knob, with offset_retile off or at the reference
    pattern."""
    if not M.has_offset(design) or not cfg.offset_retile:
        return []
    import dataclasses as _dc
    base = _dc.replace(design, layer_offset=None, layer_shifts=None)
    d_sh = layer_shifts(c, design) - np.arange(len(layer_shifts(c, design))) * layer_offset(c, base)
    if np.all(np.abs(d_sh) < 1e-9):
        return []
    w0 = float(c["crs.scintillatorBarWidth"])
    if design.profile != "rect" or (design.width is not None and abs(design.width - w0) > 1e-9):
        raise NotImplementedError("offset re-tiling keeps the stock module tiling: rectangular counters of the stock "
                                  "width only")
    quantum = 2 * w0 + float(c["crs.gapLarge"]) + float(c["crs.gapSmall"])   # a counter pair in a module
    n_glob = int(c["crs.nLayers"])
    plans = []
    clips = {k: float(v) for k, v in cfg.offset_clip}
    for secs, g, sig in offset_chains(c):
        nl = max(int(design.n_layers or c.get(f"crs.nLayers{nm}", n_glob)) for nm in secs)
        if design.layer_shifts is None:                                  # a scalar offset: j x its step, every chain
            d_j = np.arange(nl) * (layer_offset(c, design) - layer_offset(c, base))
        elif len(d_sh) != nl:
            raise ValueError(f"layer_shifts has {len(d_sh)} entries for the {nl} layers of {secs[0]}")
        else:
            d_j = d_sh
        u = d_j * sig                                                    # layer j's move along g
        need = float(u.max() - u.min())                                  # (N - 1) |offset - reference| if uniform
        clip = clips.get(secs[0], 0.0)
        need_len = need                  # also when clipped: the high end tracks the other chains at the end wall
        extra = 2 * int(math.ceil(need_len / quantum - 1e-9))
        length = extra / 2 * quantum
        slack = length - need_len
        shift = -float(u.max()) + clip - (cfg.offset_anchor * slack if clip == 0.0 else 0.0)
        ends = {nm: float(np.asarray(c[f"crs.firstCounter{nm}"], float) @ g) + stock_extent(c, nm) for nm in secs}
        end = max(secs, key=lambda nm: ends[nm])
        plans.append(dict(sectors=list(secs), end=end, extra_counters=extra, extension_mm=round(length, 4),
                          shift_mm=round(shift, 4), slack_mm=round(slack, 4), layer_shift_mm=[round(float(x), 4)
                                                                                                 for x in u],
                          protrude_low_mm=round(float(-(shift + u.min())), 4),
                          protrude_high_mm=round(float(shift + length + u.max()), 4), n_layers=nl,
                          clip_mm=round(clip, 4), low_short_mm=round(max(0.0, float((u + shift).max())), 4),
                          gap_direction=[float(x) for x in g]))
    return plans


def _length_axis(c, name):
    ldir = np.asarray(c[f"crs.layerDirection{name}"], float)
    gdir = np.asarray(c[f"crs.gapDirection{name}"], float)
    ell = np.zeros(3)
    ell[[d for d in range(3) if ldir[d] == 0 and gdir[d] == 0][0]] = 1.0
    return ell


def sector_boxes(dg, skins=None):
    """{sector: (lo, hi)} world box of a sector's bars and absorbers; skins (strongback, cover) [mm] grow it on the
    -layerDirection and + faces."""
    out = {}
    for s, nm in enumerate(dg.sector_names):
        A = dg.axes[s]
        b = np.flatnonzero(dg.sector == s)
        hw = np.abs(dg.halflen[b] @ A)
        lo, hi = (dg.center[b] - hw).min(0), (dg.center[b] + hw).max(0)
        a = np.flatnonzero(dg.abs_sector == s)
        if len(a):
            ha = np.abs(dg.abs_halflen[a] @ A)
            lo, hi = np.minimum(lo, (dg.abs_center[a] - ha).min(0)), np.maximum(hi, (dg.abs_center[a] + ha).max(0))
        if skins is not None:
            s_in, s_out = skins
            n = A[0]
            lo = lo + np.minimum(n, 0) * s_out - np.maximum(n, 0) * s_in
            hi = hi + np.maximum(n, 0) * s_out - np.minimum(n, 0) * s_in
        out[nm] = (lo, hi)
    return out


def stagger_anchor(nm, boxes0, ell, total, margin=50.0):
    """Fraction of a staggered stack's overhang moved to the -length end: 0.5 centres it when both ends are free,
    else the end facing another stock sector (lateral overlap, within total + margin) keeps its stock position."""
    a = int(np.argmax(np.abs(ell)))
    lat = [i for i in range(3) if i != a]
    lo, hi = boxes0[nm]
    free_p, free_m = 1e9, 1e9
    for other, (olo, ohi) in boxes0.items():
        if other == nm or not all(min(hi[i], ohi[i]) - max(lo[i], olo[i]) > -margin for i in lat):
            continue
        if olo[a] >= hi[a] - 1.0:
            free_p = min(free_p, olo[a] - hi[a])
        if ohi[a] <= lo[a] + 1.0:
            free_m = min(free_m, lo[a] - ohi[a])
    if free_p >= total / 2 + margin and free_m >= total / 2 + margin:
        return 0.5
    return 0.0 if free_p >= free_m else 1.0


def feb_scale(c, w, cfg=LayoutConfig(), profile="rect"):
    """Factor (<= 1) on the FEB width and two-FEB spacing so the FEBs of neighbouring design modules do not touch
    (1 for a counters file without FEBs)."""
    if "crs.FEBHalfLengths" not in c:
        return 1.0
    hl = np.atleast_1d(c["crs.FEBHalfLengths"]).astype(float)
    feb_w, feb_sep = 2 * hl[1], float(c["crs.FEBDistanceBetween2FEBsW"])
    f = 1.0
    for nm in c["crs.sectorNames"]:
        n_side = max(int(c.get(f"crs.FEBBoxesAtSide0{nm}", 0)), int(c.get(f"crs.FEBBoxesAtSide1{nm}", 0)))
        if n_side == 0:
            continue
        k, _, _ = tiling(c, nm, w, cfg.fillers, cfg.max_counter_delta, profile)
        foot = feb_sep + feb_w if n_side == 2 else feb_w
        f = min(f, (module_pitch(c, k, w, profile) - cfg.feb_margin) / foot)
    return round(f, 4)


class _Text:
    """Edits one declaration at a time in a SimpleConfig text."""

    def __init__(self, text):
        self.text = text

    def set(self, key, value, kind):
        if kind == "vec":
            pat = r"(vector<double>\s+%s\s*=\s*)\{[^}]*\}" % re.escape(key)
            rep = "{" + ", ".join(f"{float(x):.10g}" for x in value) + "}"
        else:
            pat = r"((?:double|int)\s+%s\s*=\s*)[-0-9.eE+]+" % re.escape(key)
            rep = f"{float(value):.10g}" if kind == "dbl" else str(int(value))
        self.text, n = re.subn(pat, lambda m: m.group(1) + rep, self.text)
        if n != 1:
            raise KeyError(f"{key} not found once in the counters text")

    def get(self, key):
        return G.parse_simpleconfig(self.text)[key]


def counters_text(design, placement=None, base=M.RUN2_COUNTERS, cfg=LayoutConfig()):
    """The counters text of a placed design (module docstring): stock text with layerOffset, shifts and moves,
    lengthened segmented sectors, joint stagger, FEB scaling, no_feb sectors and filler sectors."""
    placement = placement or Placement()
    base_text = read_text(base)
    c = G.parse_simpleconfig(base_text)
    names = list(c["crs.sectorNames"])
    bad = sorted(set(placement.shifts) | set(placement.moves) | set(placement.no_feb))
    bad = [b for b in bad if b not in names]
    if bad:
        raise KeyError(f"placement names unknown sectors {bad}")
    t = _Text(base_text)
    w = design.width or float(c["crs.scintillatorBarWidth"])
    off = layer_offset(c, design)
    t.set("crs.layerOffset", off, "dbl")
    shifts = None
    if design.layer_shifts is not None:                  # the per-layer pattern (CosmicRayShieldMaker needs to read it)
        shifts = [round(float(x), 4) for x in design.layer_shifts]
        t.text = _set_decl(t.text, "vector<double>", "crs.layerShifts", "{" + ", ".join(f"{x:.10g}" for x in shifts)
                           + "}")
    for sec, s in placement.shifts.items():
        ldir = np.asarray(c[f"crs.layerDirection{sec}"], float)
        t.set(f"crs.firstCounter{sec}", np.asarray(t.get(f"crs.firstCounter{sec}"), float) - float(s) * ldir, "vec")
    for sec, v in placement.moves.items():
        t.set(f"crs.firstCounter{sec}", np.asarray(t.get(f"crs.firstCounter{sec}"), float) + np.asarray(v, float),
              "vec")
    prof = M.layout_profile(design, float(c["crs.scintillatorBarThickness"]))
    closed = close_up_offsets(c, w, cfg, prof) if cfg.close_up else {}
    for sec, dz in closed.items():
        g = np.asarray(c[f"crs.gapDirection{sec}"], float)
        t.set(f"crs.firstCounter{sec}", np.asarray(t.get(f"crs.firstCounter{sec}"), float) - dz * g / np.linalg.norm(g),
              "vec")
    plans = offset_plan(c, design, cfg)
    for pl in plans:                                     # re-tiling: the chain moves along its gap direction
        g = np.asarray(pl["gap_direction"], float)
        for sec in pl["sectors"]:
            t.set(f"crs.firstCounter{sec}", np.asarray(t.get(f"crs.firstCounter{sec}"), float) + pl["shift_mm"] * g,
                  "vec")
    gap = segment_gap(c, cfg)
    mx = float(design.max_length or 0.0) if cfg.split else 0.0
    lengthened = {}
    if mx > 0:
        for nm in names:
            L = float(c[f"crs.scintillatorBarLength{nm}"])
            n = max(1, math.ceil(L / mx - 1e-9))
            if n > 1:
                L2 = L + (n - 1) * gap
                t.set(f"crs.scintillatorBarLength{nm}", L2, "dbl")
                lengthened[nm] = L2
    staggered = {}
    if cfg.stagger_mm > 0 and lengthened and design.layer_shifts is not None:
        raise NotImplementedError("a joint stagger rides on offsetDirection: not with Design.layer_shifts")
    if cfg.stagger_mm > 0 and lengthened and not off > 0:
        raise ValueError("a joint stagger needs crs.layerOffset > 0: it is a length component of offsetDirection")
    if cfg.stagger_mm > 0 and lengthened:
        nl = int(design.n_layers or c["crs.nLayers"])
        boxes0 = sector_boxes(M.build(M.Design(), base_text))
        for nm in lengthened:
            ell = _length_axis(c, nm)
            odir = np.asarray(c[f"crs.offsetDirection{nm}"], float) + (cfg.stagger_mm / off) * ell
            t.set(f"crs.offsetDirection{nm}", odir, "vec")
            frac = stagger_anchor(nm, boxes0, ell, (nl - 1) * cfg.stagger_mm)
            fc = np.asarray(t.get(f"crs.firstCounter{nm}"), float) - frac * (nl - 1) * cfg.stagger_mm * ell
            t.set(f"crs.firstCounter{nm}", fc, "vec")
            staggered[nm] = frac
    f = feb_scale(c, w, cfg, prof)
    if "crs.FEBHalfLengths" in c:
        hl = list(np.atleast_1d(c["crs.FEBHalfLengths"]).astype(float))
        t.set("crs.FEBHalfLengths", [hl[0], hl[1] * f, hl[2]], "vec")
        t.set("crs.FEBDistanceBetween2FEBsW", float(c["crs.FEBDistanceBetween2FEBsW"]) * f, "dbl")
    for sec in placement.no_feb:
        t.set(f"crs.FEBBoxesAtSide0{sec}", 0, "int")
        t.set(f"crs.FEBBoxesAtSide1{sec}", 0, "int")
    fillers = {}
    if cfg.fillers:
        for nm in names:
            k, n, _ = tiling(c, nm, w, True, cfg.max_counter_delta, prof)
            kf = filler_counters(c, stock_extent(c, nm) - n * module_pitch(c, k, w, prof) - module_tail(c, w, prof), w,
                                 prof)
            if kf >= 2:
                fillers[nm + FILLER] = (kf, nm, n * module_pitch(c, k, w, prof))
    for pl in plans:                                     # re-tiling: the chain's last module grows
        nm, extra = pl["end"], pl["extra_counters"]
        if not extra:
            continue
        if nm + FILLER in fillers:                       # an end-strip filler is the last module: it grows
            kf, par, sh = fillers[nm + FILLER]
            fillers[nm + FILLER] = (kf + extra, par, sh)
            continue
        n = int(c[f"crs.nModules{nm}"])
        k = int(c[f"crs.nCountersPerModule{nm}"])
        if n > 1:
            t.set(f"crs.nModules{nm}", n - 1, "int")
            fillers[nm + FILLER] = (k + extra, nm, (n - 1) * module_pitch(c, k, w, prof))
        else:
            t.set(f"crs.nCountersPerModule{nm}", k + extra, "int")
    text = t.text
    if cfg.fillers:
        text += "\nbool crs.layoutJointTiling = true;\n"
    if fillers:
        text = _write_fillers(text, names, fillers)
    meta = dict(layer_offset=off, layer_shifts=shifts, segment_gap=gap,
                close_up={k: round(v, 3) for k, v in closed.items()},
                lengthened=lengthened, stagger_mm=cfg.stagger_mm,
                stagger_anchor=staggered, feb_scale=f, fillers={k: v[0] for k, v in fillers.items()},
                offset_retile=plans,
                **placement.as_dict())
    return f"// crvfastsim.design.layout: {json.dumps(meta)}\n" + text


def _set_decl(text, typ, key, value):
    """Replace a declaration (any type) of key, or append it."""
    line = f"{typ} {key} = {value};"
    text, n = re.subn(r"(?m)^[ \t]*[\w<> ]+?\s+%s\s*=[^;]*;" % re.escape(key), lambda m: line, text)
    if n > 1:
        raise KeyError(f"{key} declared {n} times in the counters text")
    return text if n else text + f"\n{line}\n"


def offline_counters_text(design, placement=None, base=M.RUN2_COUNTERS, cfg=LayoutConfig(), name=None,
                          fiber_from_base=None, fiber_separation=None):
    """The counters text Offline builds a placed design from (module docstring): counters_text with
      - the design's thickness, width, nLayers (global and per sector), gapBetweenLayers (its absorber, as
        module.build) and absorberMaterialName;
      - per stock sector the counters per module and modules of ``tiling`` (fillers keep their one module);
      - fillers renamed <parent>s90 (OFFLINE_FILLER), same order;
      - prisms (profile "triangle"): crs.counterProfile "prism", crs.prismInterlock and, if given, crs.prismFiberFromBase
        (the fiber axis above the base the counter's lookup tables were made with; Offline's default is the centroid,
        thickness / 3); rectangles: crs.fiberSeparation (default the stock ratio of the width);
      - name: crs.name (Offline reads the CRVOrdinal channel map <name>.txt).
    Offline then makes the bars of build(design, counters_text(...)) in the same order (sector, module, layer,
    counter). Not an input of build (its tiling is applied already); no tilted designs or split sectors (Offline has
    neither)."""
    if design.tilt_deg != 0.0:
        raise ValueError("Offline has no tilted CRV modules")
    text = counters_text(design, placement, base, cfg)
    head, body = text.split("\n", 1)
    if json.loads(head.split(":", 1)[1])["lengthened"]:
        raise NotImplementedError("split sectors (length segments) have no Offline counters text")
    c = G.parse_simpleconfig(body)
    names = list(c["crs.sectorNames"])
    stock = [n for n in names if not (n.endswith(FILLER) and n[:-len(FILLER)] in names)]
    t_s, w_s = float(c["crs.scintillatorBarThickness"]), float(c["crs.scintillatorBarWidth"])
    t, w = design.thickness or t_s, design.width or w_s
    prof = M.layout_profile(design, t_s)
    joint = bool(c.get("crs.layoutJointTiling", False))
    tx = _Text(body)
    tx.set("crs.scintillatorBarThickness", t, "dbl")
    tx.set("crs.scintillatorBarWidth", w, "dbl")
    n_glob = int(c["crs.nLayers"])
    nls = {nm: int(design.n_layers or c.get(f"crs.nLayers{nm}", n_glob)) for nm in names}
    if design.n_layers:
        tx.set("crs.nLayers", design.n_layers, "int")
        for nm in names:
            if f"crs.nLayers{nm}" in c:
                tx.set(f"crs.nLayers{nm}", design.n_layers, "int")
    gaps_stock = list(np.atleast_1d(c["crs.gapBetweenLayers"]).astype(float))
    a = design.absorber if design.absorber is not None else (gaps_stock[0] if gaps_stock else 0.0)
    gaps = [gaps_stock[j] if design.absorber is None and j < len(gaps_stock) else a
            for j in range(max(nls.values()) - 1)]
    tx.set("crs.gapBetweenLayers", gaps, "vec")
    for nm in stock:
        k, n, _ = tiling(c, nm, w, joint, cfg.max_counter_delta, prof)
        tx.set(f"crs.nCountersPerModule{nm}", k, "int")
        tx.set(f"crs.nModules{nm}", n, "int")
    out = tx.text
    if design.absorber_material:
        out = _set_decl(out, "string", "crs.absorberMaterialName", f'"{design.absorber_material}"')
    if design.profile == "triangle":
        out = _set_decl(out, "string", "crs.counterProfile", '"prism"')
        out = _set_decl(out, "bool", "crs.prismInterlock", "true" if design.interlock else "false")
        if fiber_from_base is not None:
            if not 0.0 < fiber_from_base < t:
                raise ValueError("fiber_from_base must lie inside the prism height")
            out = _set_decl(out, "double", "crs.prismFiberFromBase", f"{float(fiber_from_base):.10g}")
    elif "crs.fiberSeparation" in c or fiber_separation is not None:
        sep = fiber_separation if fiber_separation is not None else (
            float(c["crs.fiberSeparation"]) if w == w_s else round(STOCK_FIBER_RATIO * w, 3))
        out = _set_decl(out, "double", "crs.fiberSeparation", f"{float(sep):.10g}")
    if name:
        out = _set_decl(out, "string", "crs.name", f'"{name}"')
    for f in names:
        if f not in stock:
            off = f[:-len(FILLER)] + OFFLINE_FILLER
            out = re.sub(r"(crs\.[A-Za-z0-9]+?)%s(\s*=)" % re.escape(f), lambda m: m.group(1) + off + m.group(2), out)
            out = out.replace(f'"{f}"', f'"{off}"')
    meta = dict(offline=True, name=name, profile=design.profile, interlock=design.interlock,
                fiber_from_base=fiber_from_base, fillers={f[:-len(FILLER)] + OFFLINE_FILLER: f for f in names
                                                          if f not in stock})
    return f"{head}\n// crvfastsim.design.layout offline: {json.dumps(meta)}\n{out}"


def _write_fillers(text, names, fillers):
    """Append the filler sectors: every per-sector key of the parent under the filler's name, with nModules 1, its
    counter count, firstCounter moved along gapDirection, no FEB boxes and the parent as preceding sector."""
    cur = G.parse_simpleconfig(text)
    stems = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\S+(?:\s*<\s*\w+\s*>)?)\s+crs\.(\w+?)\s*=", line)
        if not m:
            continue
        key = m.group(2)
        for nm in sorted(names, key=len, reverse=True):
            if key.endswith(nm) and len(key) > len(nm):
                stems.setdefault(key[:-len(nm)], set()).add(nm)
                break
    stems = {k for k, v in stems.items() if len(v) >= len(names) // 2}
    add = ["", "// crvfastsim.design.layout filler sectors: one module in the end strip of the parent's tiling"]
    for f, (kf, par, shift) in fillers.items():
        for st in sorted(stems):
            key = f"crs.{st}{par}"
            if key not in cur:
                continue
            v = cur[key]
            if st == "nModules":
                v = 1
            elif st == "nCountersPerModule":
                v = kf
            elif st == "firstCounter":
                v = list(np.asarray(v, float) + shift * np.asarray(cur[f"crs.gapDirection{par}"], float))
            elif st.startswith("FEBBoxesAtSide"):
                v = 0
            elif st == "precedingSectorFor":
                v = names.index(par)
            nk = f"crs.{st}{f}"
            if isinstance(v, bool):
                add.append(f"bool {nk} = {'true' if v else 'false'};")
            elif isinstance(v, (list, tuple, np.ndarray)):
                add.append(f"vector<double> {nk} = {{" + ", ".join(f"{x:.10g}" for x in v) + "};")
            elif isinstance(v, str):
                add.append(f'string {nk} = "{v}";')
            elif isinstance(v, int) or st in ("nModules", "nCountersPerModule", "nLayers", "sectorType",
                                              "FEBBoxesAtSide0", "FEBBoxesAtSide1", "precedingSectorFor"):
                add.append(f"int {nk} = {int(v)};")
            else:
                add.append(f"double {nk} = {float(v):.10g};")
    allnames = names + list(fillers)
    text, n1 = re.subn(r"(vector<string>\s+crs\.sectorNames\s*=\s*)\{[^}]*\}",
                       lambda m: m.group(1) + "{" + ", ".join(f'"{x}"' for x in allnames) + "}", text)
    text, n2 = re.subn(r"(int\s+crs\.nSectors\s*=\s*)\d+", lambda m: m.group(1) + str(len(allnames)), text)
    if n1 != 1:
        raise KeyError("crs.sectorNames not found once in the counters text")
    if n2 == 0:
        text += f"\nint crs.nSectors = {len(allnames)};\n"
    return text + "\n".join(add) + "\n"


def parent_of(name, stock_names):
    """The stock sector a (possibly filler) sector belongs to."""
    return name[:-len(FILLER)] if name.endswith(FILLER) and name[:-len(FILLER)] in stock_names else name


def build(design, text, sector_yields=None, cfg=LayoutConfig()):
    """DesignGeometry of a design on a layout counters text (counters_text): module.build with the no-overshoot
    tiling per stock sector and one module per filler sector. sector_yields: {stock sector: yield}; fillers take
    their parent's. With cfg.split False (default) the design's max_length is ignored: stock counter lengths."""
    if not cfg.split:
        design = dataclasses.replace(design, max_length=0.0)
    c = G.parse_simpleconfig(text)
    names = list(c["crs.sectorNames"])
    stock = [n for n in names if not (n.endswith(FILLER) and n[:-len(FILLER)] in names)]
    if sector_yields is not None:
        sector_yields = {n: sector_yields[parent_of(n, stock)] for n in names}
    w = design.width or float(c["crs.scintillatorBarWidth"])
    joint = bool(c.get("crs.layoutJointTiling", False))
    tile = {nm: ((int(c[f"crs.nCountersPerModule{nm}"]), 1, 1.0) if nm not in stock else
                 tiling(c, nm, w, joint, cfg.max_counter_delta,
                        M.layout_profile(design, float(c["crs.scintillatorBarThickness"])))) for nm in names}
    builds = {k: M.build(dataclasses.replace(design, counters_per_module=k, segment_gap=segment_gap(c, cfg)), text,
                         sector_yields) for k in sorted({v[0] for v in tile.values()})}
    first = builds[next(iter(builds))]
    keys = ("sector", "module", "layer", "counter", "segment", "center", "halflen")
    parts = {k: [] for k in keys + (("orient",) if first.orient is not None else ())}
    aparts = {k: [] for k in ("abs_sector", "abs_center", "abs_halflen")}
    axes, nl, fib, fib0, pitch = [], [], [], [], []
    for s, nm in enumerate(names):
        k, nkeep, _ = tile[nm]
        dg = builds[k]
        b = (dg.sector == s) & (dg.module < nkeep)
        for key in parts:
            parts[key].append(getattr(dg, key)[b])
        a = np.flatnonzero(dg.abs_sector == s)                # absorbers: appended module by module
        if len(a):
            per = len(a) // (int(dg.module[dg.sector == s].max()) + 1)
            a = a[:nkeep * per]
        for key in aparts:
            aparts[key].append(getattr(dg, key)[a])
        axes.append(dg.axes[s]); nl.append(dg.n_layers[s]); fib.append(dg.fiber_diameter[s])
        fib0.append(dg.stock_fiber[s]); pitch.append(dg.module_pitch[s])
    cat = {k: np.concatenate(v) for k, v in {**parts, **aparts}.items()}
    return dataclasses.replace(first, axes=np.array(axes), n_layers=np.array(nl), fiber_diameter=np.array(fib),
                               stock_fiber=np.array(fib0), module_pitch=np.array(pitch), design=design, **cat)
