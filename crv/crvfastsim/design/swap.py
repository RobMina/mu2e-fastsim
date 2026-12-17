"""Swap selected modules of the stock CRV for more granular modules of the same envelope (crvfastsim.design, W9).

The stock design (module.build of Design()) keeps every module except the swapped ones. Each swapped module (sector
S, module index m) is emptied and refilled inside its stock envelope: the same length and position along the counter
axis, the same span along the gap direction (the stock counters of one layer), the same stack thickness along the
layer direction (stock: 4 x 19.80 mm counters and 3 x 9.525 mm aluminium, 107.775 mm), and the same layer-offset
direction. A replacement (``Replacement``) sets what goes inside:

- ``n_layers`` N and the stack: "uniform" (N counters of thickness t, equal aluminium gaps (H - N t) / (N - 1); by
  default t keeps the stock total of scintillator, N t = 4 x 19.80), or "split" (each stock layer becomes N / 4
  counters with no absorber between them and the stock aluminium between the groups: 8 layers of 9.90 mm);
- the counters of a layer: rectangles of width derived to fill the stock span with ``counters`` per layer (stock gap
  pattern; or of a given ``width``, as many as fit, centred), or triangular prisms of base ``width`` and height t
  (module.py, profile "triangle", interleaved apex up / apex down every width / 2), as many as fit (centred);
  ``flip`` starts every other layer apex-down;
- the layer offset along the stock offset direction: by default every layer keeps the footprint of the stock layer
  it replaces, so the module tiles with its stock neighbours layer by layer as the stock module does (split stack:
  both halves of a stock layer at that layer's offset; uniform stack: 0 to 3 x 42 mm in N - 1 equal steps, 42 mm per
  layer for N = 4); ``layer_offset`` sets a uniform step instead;
- the coincidence rule: k of N (``coincidence_layers``; default N minus the stock spare layers) and ``pe_threshold``;
- the optics: rectangles read the parent sector's stock table scaled to the counter (optics "scaled", the campaign
  default) or the counter's own table ("native"); prisms read their own table ("native", the cross-section must be
  the table's) or a reference prism table mapped affinely onto the design prism ("scaled": the light is carried by
  the true path, the capture by the perimeter ratio, as the rectangular scaling does).

Each swapped module becomes its own pseudo-sector ``<S>.m<m>`` (sector axes, SiPM response, cuts, lookup-table length
and reflector of S). Its coincidences are searched together with its parent's sector type when it is rectangular
with the parent's layer count (the stock finder matches layers by index). Otherwise (``mixed``, switchable):
"alone" searches it on its own with its own k of N, so a track that crosses it and a stock neighbour needs k layers
in one of them; "slots" maps its layers onto the parent's layer slots (layer j of N to slot floor(j N0 / N), the PE
of a slot's layers added, as the stock finder adds the hits of one layer) and searches it with the parent's sector
type and k; "either" (default) takes the smaller P_miss of the two per muon, an upper bound on P_miss when both
searches run (P(miss both) <= min). An identity swap (``Replacement()``,
the stock module itself) rebuilds the stock bars exactly; its only difference from the stock evaluation is that
grouping (measured by ``evaluate(..., Replacement())``).

Speed: a muon whose line does not cross a swapped module's envelope crosses exactly the same counters and absorbers
as in the stock design, so its P_miss, stack range and highest sector are the stock ones. ``evaluate`` scores the
stock design once (``Nominal``, reusable across points) and re-scores only the muons that cross a swapped envelope;
``full=True`` re-scores every muon (equal results, tested). This is exact, not an approximation. ``nominal`` can
keep the stock scores in a cache directory (``cache_dir``), keyed by the muon arrays, the stock tables, the context,
the configuration, the dtype and the source of the scoring modules, so a campaign scores the stock design once.

Figures of merit (as fom.evaluate, on the swapped CRV): inefficiency and its paired change against stock (with the
standard error of the per-muon difference), the deadtime rate ratio (deadtime.py terms per pseudo-sector, the
identity swap as the reference: ratio 1 at the stock modules), cost proxy terms of the whole CRV over Run 2 and of
the swapped modules over the stock modules they replace, channels, and the light-yield margin of the swapped
modules (their aged minimum over the parent sector's stock counter at the end of Mu2e, fom.FomConfig aging_c1 /
aging_ref; ``ly_ratio`` at equal aging).

``rank`` attributes the stock inefficiency to modules: per module the upper bound of what a perfect module would
gain, U_m = sum of P_miss over muons crossing its envelope / N (with error), the number of such muons, their
P_miss sum, the muons that cross fewer than k of its layers (gap and edge crossings) and their P_miss, and a greedy
order of modules by the gain a set of perfect modules would give.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import pickle
import time
from dataclasses import dataclass

import numpy as np

from mu2efastsim import eloss, materials
from .. import geometry as G
from . import deadtime as DT
from . import fom as F
from . import module as M
from . import optics as O
from . import below as BL
from . import veto as V

STACKS = ("uniform", "split")
OPTICS = ("scaled", "native")
MIXED = ("either", "alone", "slots")
SEP = ".m"


@dataclass(frozen=True)
class Replacement:
    """What fills a swapped module's stock envelope (module docstring). None = the stock value."""
    n_layers: int = 4
    stack: str = "uniform"
    thickness: float | None = None           # counter (prism height) [mm]; None: scint_share x stack / N
    scint_share: float | None = None         # uniform stack: N t / stack thickness; None: the stock share (0.735)
    counters: int | None = None              # counters per layer; None: stock (rect) / as many prisms as fit
    width: float | None = None               # prism base [mm]; rectangles: None fills the span with ``counters``
    profile: str = "rect"
    coincidence_layers: int | None = None    # k of N; None: N minus the stock spare layers of the parent sector
    pe_threshold: float | None = None        # PE per layer and end; None: the parent sector's
    fiber_diameter: float | None = None      # mm, scaled rectangular optics only; None: the parent's stock fiber
    layer_offset: float | None = None        # mm per layer along the stock offset direction; None: stock footprints
    flip: bool = False                       # prisms: every other layer starts apex-down
    optics: str = "scaled"                   # "scaled" or "native" (module docstring)

    def __post_init__(self):
        if not 1 <= self.n_layers <= 16:
            raise ValueError("n_layers must be 1..16")
        if self.stack not in STACKS:
            raise ValueError(f"stack must be one of {STACKS}")
        if self.profile not in M.PROFILES:
            raise ValueError(f"profile must be one of {M.PROFILES}")
        if self.optics not in OPTICS:
            raise ValueError(f"optics must be one of {OPTICS}")
        for k in ("thickness", "width", "fiber_diameter", "pe_threshold"):
            v = getattr(self, k)
            if v is not None and not (v > 0 and math.isfinite(v)):
                raise ValueError(f"{k} must be finite and > 0")
        if self.scint_share is not None and not 0.0 < self.scint_share <= 1.0:
            raise ValueError("scint_share must be in (0, 1]")
        if self.scint_share is not None and (self.thickness is not None or self.stack != "uniform"):
            raise ValueError("scint_share is for the uniform stack without a thickness")
        if self.layer_offset is not None and not (self.layer_offset >= 0 and math.isfinite(self.layer_offset)):
            raise ValueError("layer_offset must be finite and >= 0")
        if self.counters is not None and self.counters < 1:
            raise ValueError("counters must be >= 1")
        if self.coincidence_layers is not None and not 1 <= self.coincidence_layers <= self.n_layers:
            raise ValueError("coincidence_layers must be 1..n_layers")
        if self.profile == "triangle":
            if self.width is None:
                raise ValueError("triangular replacements need the prism base width")
            if self.fiber_diameter is not None:
                raise ValueError("prisms read their own (or a reference prism) table: fiber_diameter is not a knob")
        else:
            if self.flip:
                raise ValueError("flip is for prisms")
        if self.optics == "native" and self.fiber_diameter is not None:
            raise ValueError("native tables hold their own fiber: fiber_diameter is for scaled optics")

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in dataclasses.fields(cls)}
        bad = sorted(set(d) - names)
        if bad:
            raise KeyError(f"unknown replacement keys {bad}; known: {sorted(names)}")
        return cls(**d)

    def as_dict(self):
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Envelope:
    """A stock module in its sector-local frame (thickness n, gap g, length l): layer 0's low edge along g, the
    signed layer offset per layer along g, the span of one layer's counters, the stack's low face and thickness."""
    sector: int
    module: int
    n_low: float
    height: float
    g_low: float
    off_step: float
    span: float
    l_center: float
    l_half: float
    n_layers: int
    thickness: float
    width: float
    counters: int
    gaps: tuple


@dataclass
class Swapped:
    """A swapped design: its geometry (stock sectors first, then one pseudo-sector per swapped module) and per
    pseudo-sector the parent, envelope, replacement and derived counter geometry."""
    dg: M.DesignGeometry
    pseudo: dict           # name -> dict(parent, sector index, envelope, rep, t, w, counters, gaps, offset)
    removed_bars: np.ndarray
    removed_abs: np.ndarray


def _cfg(counters):
    return G.parse_simpleconfig(counters if "crs.sectorNames" in counters else open(G.find_counters(counters)).read())


def module_name(sector, module):
    return f"{sector}{SEP}{int(module)}"


def parse_modules(text):
    """'T4.m6,R2.m3' -> [("T4", 6), ("R2", 3)] (order kept, duplicates refused)."""
    out = []
    for w in [x.strip() for x in (text or "").split(",") if x.strip()]:
        s, sep, m = w.rpartition(SEP)
        if not sep or not s or not m.isdigit():
            raise ValueError(f"module {w!r}: expected <sector>{SEP}<index>")
        out.append((s, int(m)))
    if len(set(out)) != len(out):
        raise ValueError("modules must be unique")
    return out


def envelopes(dg0):
    """Envelope of every stock module {(sector name, module): Envelope} (stock designs only: one segment)."""
    out = {}
    for s, name in enumerate(dg0.sector_names):
        A = dg0.axes[s]
        bs = np.flatnonzero(dg0.sector == s)
        if not len(bs) or dg0.segment[bs].max() > 0:
            continue
        for m in np.unique(dg0.module[bs]):
            b = bs[dg0.module[bs] == m]
            loc, h, lay = dg0.center[b] @ A.T, dg0.halflen[b], dg0.layer[b]
            nl = int(lay.max()) + 1
            glo = np.array([(loc[lay == j, 1] - h[lay == j, 1]).min() for j in range(nl)])
            ghi = np.array([(loc[lay == j, 1] + h[lay == j, 1]).max() for j in range(nl)])
            nlo = np.array([(loc[lay == j, 0] - h[lay == j, 0]).min() for j in range(nl)])
            nhi = np.array([(loc[lay == j, 0] + h[lay == j, 0]).max() for j in range(nl)])
            if np.ptp(loc[:, 2]) > 1e-6 or np.ptp(h[:, 2]) > 1e-6:
                raise ValueError(f"{name} module {m}: counters of unequal length position")
            out[(name, int(m))] = Envelope(
                s, int(m), float(nlo[0]), float(nhi[-1] - nlo[0]), float(glo[0]),
                float((glo[-1] - glo[0]) / (nl - 1)) if nl > 1 else 0.0, float(ghi[0] - glo[0]), float(loc[0, 2]),
                float(h[0, 2]), nl, float(2 * h[0, 0]), float(2 * h[0, 1]), int((lay == 0).sum()),
                tuple(float(nlo[j + 1] - nhi[j]) for j in range(nl - 1)))
    return out


def stack(rep, env):
    """(counter thickness, [(gap mm, absorber?)] between consecutive layers) of a replacement in an envelope."""
    N, H = rep.n_layers, env.height
    scint0 = env.n_layers * env.thickness
    if rep.stack == "split":
        if N % env.n_layers:
            raise ValueError(f"stack 'split' needs n_layers a multiple of the stock {env.n_layers}")
        m = N // env.n_layers
        t = rep.thickness or env.thickness / m
        g_in = (env.thickness - m * t) / (m - 1) if m > 1 else 0.0
        if g_in < -1e-9:
            raise ValueError(f"split counters of {t} mm do not fit the stock layer of {env.thickness} mm")
        gaps = []
        for j in range(N - 1):
            gaps.append((env.gaps[j // m], True) if (j + 1) % m == 0 else (max(g_in, 0.0), False))
        return t, gaps
    t = rep.thickness or (rep.scint_share * H if rep.scint_share is not None else scint0) / N
    if N == 1:
        if t > H + 1e-9:
            raise ValueError(f"a {t} mm counter does not fit the {H:.3f} mm stack")
        return t, []
    a = (H - N * t) / (N - 1)
    if a < -1e-9:
        raise ValueError(f"{N} counters of {t} mm do not fit the {H:.3f} mm stack")
    return t, [(max(a, 0.0), True)] * (N - 1)


def layer_shifts(rep, env):
    """Shift of each replacement layer along the stock offset direction [mm, >= 0] (module docstring): the stock
    footprints (split: the stock layer's; uniform: 0 .. (N0 - 1) x step in N - 1 equal steps) or j x layer_offset."""
    n, n0, step = rep.n_layers, env.n_layers, abs(env.off_step)
    if rep.layer_offset is not None:
        return [j * float(rep.layer_offset) for j in range(n)]
    if rep.stack == "split":
        m = n // n0
        return [(j // m) * step for j in range(n)]
    return [j * step * (n0 - 1) / max(n - 1, 1) for j in range(n)]


def counters_of(rep, env, c):
    """(counters per layer, counter width, low edges along g of the counters' boxes, layer span) of a replacement."""
    gs, gl = float(c["crs.gapSmall"]), float(c["crs.gapLarge"])
    if rep.profile == "triangle":
        w = float(rep.width)
        n = rep.counters or int(math.floor(2.0 * env.span / w - 1.0 + 1e-9))
        if n < 2:
            raise ValueError(f"prisms of base {w} mm do not fit the {env.span:.2f} mm module span")
        cg, span = M.counter_offsets(n, w, gs, gl, "triangle")
        if span > env.span + 1e-6:
            raise ValueError(f"{n} prisms of base {w} mm span {span:.2f} mm, more than the module's {env.span:.2f}")
        return n, w, cg + (env.span - span) / 2.0, span
    if rep.width is not None:                     # counters of a given width, as many as fit (or ``counters``), centred
        w = float(rep.width)
        n = rep.counters or max((m for m in range(1, 1000)
                                 if M.counter_offsets(m, w, gs, gl, "rect")[1] <= env.span + 1e-6), default=0)
        if n < 1:
            raise ValueError(f"counters of width {w} mm do not fit the {env.span:.2f} mm module span")
        cg, span = M.counter_offsets(n, w, gs, gl, "rect")
        if span > env.span + 1e-6:
            raise ValueError(f"{n} counters of width {w} mm span {span:.2f} mm, more than the module's "
                             f"{env.span:.2f}")
        return n, w, cg + (env.span - span) / 2.0, span
    n = rep.counters or env.counters
    gsum = M.counter_offsets(n, 1.0, gs, gl, "rect")[1] - n
    w = (env.span - gsum) / n
    if w <= 1.0:
        raise ValueError(f"{n} counters do not fit the {env.span:.2f} mm module span")
    cg, span = M.counter_offsets(n, w, gs, gl, "rect")
    return n, w, cg, span


def build(swaps, dg0, counters=M.RUN2_COUNTERS):
    """Swapped design: swaps {(sector, module): Replacement} on the stock geometry dg0 (module.build of Design())."""
    c = _cfg(counters)
    env = envelopes(dg0)
    names = list(dg0.sector_names)
    keep = np.ones(dg0.nbars, bool)
    keep_abs = np.ones(len(dg0.abs_sector), bool)
    new = {k: [] for k in ("sector", "module", "layer", "counter", "segment", "center", "halflen", "orient")}
    anew = {k: [] for k in ("sector", "center", "halflen")}
    pseudo, axes, nl_out, fib, fib0, pitch = {}, [], [], [], [], []
    tri_any = dg0.orient is not None
    for (sec, mod), rep in sorted(swaps.items(), key=lambda kv: (names.index(kv[0][0]), kv[0][1])):
        if (sec, mod) not in env:
            raise KeyError(f"no stock module {module_name(sec, mod)}")
        e = env[(sec, mod)]
        s = e.sector
        if bool(c.get(f"crs.countersOnly{sec}", False)):
            raise ValueError(f"{sec} has no absorbers (countersOnly): not swappable")
        A = dg0.axes[s]
        keep[(dg0.sector == s) & (dg0.module == mod)] = False
        # stock absorbers of this module: centre inside the module's footprint along g and its stack along n
        ab = np.flatnonzero(dg0.abs_sector == s)
        if len(ab):
            al = dg0.abs_center[ab] @ A.T
            lo_g = min(e.g_low, e.g_low + (e.n_layers - 1) * e.off_step)
            hi_g = max(e.g_low, e.g_low + (e.n_layers - 1) * e.off_step) + e.span
            inside = (al[:, 1] > lo_g) & (al[:, 1] < hi_g) & (al[:, 0] > e.n_low) & (al[:, 0] < e.n_low + e.height)
            keep_abs[ab[inside]] = False
        t, gaps = stack(rep, e)
        n, w, cg, span = counters_of(rep, e, c)
        shifts = layer_shifts(rep, e)
        sign = math.copysign(1.0, e.off_step) if e.off_step != 0 else 0.0
        if sign == 0.0:
            shifts = [0.0] * rep.n_layers
        off = round(shifts[-1] / max(rep.n_layers - 1, 1), 3)
        tri = rep.profile == "triangle"
        tri_any |= tri
        si = len(names) + len(pseudo)
        nm = module_name(sec, mod)
        npos = e.n_low
        ic = np.arange(n)
        o_base = np.where(ic % 2 == 0, 1, -1) if tri else np.zeros(n, np.int64)
        for j in range(rep.n_layers):
            g0 = e.g_low + sign * shifts[j]
            loc = np.stack([np.full(n, npos + t / 2), g0 + cg + w / 2, np.full(n, e.l_center)], 1)
            new["center"].append(loc @ A)
            new["halflen"].append(np.tile([t / 2, w / 2, e.l_half], (n, 1)))
            new["sector"].append(np.full(n, si))
            new["module"].append(np.zeros(n, np.int64))
            new["layer"].append(np.full(n, j))
            new["counter"].append(ic)
            new["segment"].append(np.zeros(n, np.int64))
            new["orient"].append(-o_base if (tri and rep.flip and j % 2) else o_base)
            if j < rep.n_layers - 1:
                gap, is_abs = gaps[j]
                if is_abs and gap > 0:
                    aloc = np.array([npos + t + gap / 2, g0 + cg[0] + span / 2, e.l_center])
                    anew["sector"].append(si)
                    anew["center"].append(aloc @ A)
                    anew["halflen"].append(np.array([gap / 2, span / 2, e.l_half]))
                npos += t + gap
        pseudo[nm] = dict(parent=sec, index=si, module=mod, envelope=e, rep=rep, t=t, w=w, counters=n,
                          gaps=gaps, layer_offset=off, layer_shifts=[round(x, 3) for x in shifts], span=span)
        axes.append(A)
        nl_out.append(rep.n_layers)
        fib0.append(float(dg0.stock_fiber[s]))
        fib.append(float(rep.fiber_diameter or dg0.stock_fiber[s]))
        pitch.append(float(dg0.module_pitch[s]))
    kb, ka = np.flatnonzero(keep), np.flatnonzero(keep_abs)
    o0 = dg0.orient if dg0.orient is not None else np.zeros(dg0.nbars, np.int64)

    def cat(old, key, dt=None):
        parts = [old] + new[key]
        return np.concatenate(parts).astype(dt) if dt else np.concatenate(parts)

    na = len(anew["sector"])
    dg = M.DesignGeometry(
        names + list(pseudo), np.concatenate([dg0.axes, np.asarray(axes).reshape(-1, 3, 3)]),
        cat(dg0.sector[kb], "sector", np.int64), cat(dg0.module[kb], "module", np.int64),
        cat(dg0.layer[kb], "layer", np.int64), cat(dg0.counter[kb], "counter", np.int64),
        cat(dg0.segment[kb], "segment", np.int64), cat(dg0.center[kb], "center", float),
        cat(dg0.halflen[kb], "halflen", float),
        np.r_[dg0.abs_sector[ka], np.asarray(anew["sector"], np.int64)].astype(np.int64),
        np.concatenate([dg0.abs_center[ka], np.asarray(anew["center"], float).reshape(na, 3)]),
        np.concatenate([dg0.abs_halflen[ka], np.asarray(anew["halflen"], float).reshape(na, 3)]),
        dg0.absorber_material, np.r_[dg0.n_layers, nl_out].astype(np.int64), np.r_[dg0.fiber_diameter, fib],
        np.r_[dg0.stock_fiber, fib0], np.r_[dg0.module_pitch, pitch], dg0.design,
        cat(o0[kb], "orient", np.int64) if tri_any else None)
    return Swapped(dg, pseudo, np.flatnonzero(~keep), np.flatnonzero(~keep_abs))


# ---------------------------------------------------------------------------------------------------------- scoring

def context(ctx, sw):
    """ctx with every pseudo-sector given its parent's response and cuts (shared table caches)."""
    if not sw.pseudo:
        return ctx
    return dataclasses.replace(ctx, sectors={**ctx.sectors, **{n: ctx.sectors[p["parent"]] for n, p in sw.pseudo.items()}},
                               cuts={**ctx.cuts, **{n: ctx.cuts[p["parent"]] for n, p in sw.pseudo.items()}})


def groups(sw, base):
    """Coincidence groups of a swapped design: the base pairs (e.g. fom.sector_type_groups), plus each rectangular
    pseudo-sector with its parent's layer count in its parent's group (the parent alone when base does not list it,
    as veto.group_index labels an unlisted sector by its name); others alone."""
    g = dict(base)
    extra = tuple((n, g.get(p["parent"], p["parent"])) for n, p in sw.pseudo.items()
                  if p["rep"].profile == "rect" and p["rep"].n_layers == p["envelope"].n_layers)
    return tuple(base) + extra


def _mode(sw, name):
    """Optics of a sector: 'scaled' (stock tables scaled), 'native', or 'tri_scaled' (reference prism table)."""
    p = sw.pseudo.get(name)
    if p is None:
        return "scaled"
    if p["rep"].profile == "triangle":
        return "native" if p["rep"].optics == "native" else "tri_scaled"
    return p["rep"].optics


def prism_perimeter(t, w):
    return w + 2.0 * math.hypot(w / 2.0, t)


def _tri_scaled_map(pos_in, pos_out, halflen, ref, cfg, dtype):
    """Design-prism chords on a reference prism table ref=(t, w): the chord ends mapped affinely onto the reference
    prism (a, b), its half lengths href, and the per-row factor f (light back to the true path, times
    (P_ref / P_design)^alpha_g) in dtype."""
    hl = np.asarray(halflen, np.float64)
    sx, sy = ref[0] / (2 * hl[:, 0]), ref[1] / (2 * hl[:, 1])
    k = np.stack([sx, sy, np.ones(len(sx))], 1).astype(dtype)
    a, b = np.asarray(pos_in, dtype) * k, np.asarray(pos_out, dtype) * k
    href = np.stack([np.full(len(hl), ref[0] / 2), np.full(len(hl), ref[1] / 2), hl[:, 2]], 1)
    l_true = np.linalg.norm(np.asarray(pos_out, np.float64) - np.asarray(pos_in, np.float64), axis=1)
    l_ref = np.linalg.norm(np.asarray(b, np.float64) - np.asarray(a, np.float64), axis=1)
    geo = (prism_perimeter(*ref) / prism_perimeter(2 * hl[0, 0], 2 * hl[0, 1])) ** cfg.alpha_g
    f = (np.where(l_ref > 0, l_true / np.where(l_ref > 0, l_ref, 1.0), 0.0) * geo).astype(dtype)
    return a, b, href, f


def _tri_scaled_pe(pos_in, pos_out, halflen, p_mu, tab, ref, sc, d_stock, sides, orient, cfg, dtype, times,
                   n_samples=O.N_SAMPLES):
    """Expected PE of design prisms read on a reference prism table ref=(t, w): the chord mapped affinely onto the
    reference prism, the light scaled back to the true path, times (P_ref / P_design)^alpha_g."""
    a, b, href, f = _tri_scaled_map(pos_in, pos_out, halflen, ref, cfg, dtype)
    o = O.expected_pe_native(a, b, href, p_mu, tab, sc.yield_per_mev, d_stock, sides, orient, cfg, dtype, times=times,
                             n_samples=n_samples)
    pe = o if times is None else o[0]
    pe = pe * f[:, None]
    return pe if times is None else (pe, o[1], o[2])


def sector_pe(sw, ctx, idx, pos, p, cfg, dtype, times=None, ref_prism=None, n_samples=O.N_SAMPLES, backend="numpy"):
    """fom.sector_pe with each sector's own optics (_mode). n_samples: points along each chord (1 for the point
    deposits of the deadtime design MC). backend: optics.light_backend ("jax": every sector's rows in one device
    call, equal up to float rounding)."""
    batch = O.LightBatch() if O.light_backend(backend) == "jax" else None
    dg = sw.dg
    pe = np.zeros((len(idx), 2), dtype)
    tm, tv = np.zeros((len(idx), 2)), np.zeros((len(idx), 2))
    sec = dg.sector[idx[:, 1]]
    for s, name in enumerate(dg.sector_names):
        r = np.flatnonzero(sec == s)
        if not len(r):
            continue
        sc = ctx.sectors[name]
        mode = _mode(sw, name)
        sides = M.readout_sides(sc.reflector)
        hl = dg.halflen[idx[r, 1]]
        orient = dg.orient[idx[r, 1]] if dg.orient is not None else np.zeros(len(r), np.int64)
        if batch is not None:
            if mode == "scaled":
                batch.scaled(r, pos[r, :3], pos[r, 3:], hl, p[idx[r, 0]], ctx.table_for(name), sc.yield_per_mev,
                             dg.fiber_diameter[s], dg.stock_fiber[s], sides, cfg)
            elif mode == "native":
                batch.native(r, pos[r, :3], pos[r, 3:], hl, p[idx[r, 0]], ctx.table_for(name, True), sc.yield_per_mev,
                             dg.stock_fiber[s], sides, orient, cfg)
            else:
                if ref_prism is None:
                    raise ValueError("scaled prisms need ref_prism (thickness, width) of the native table set")
                a, b, href, f = _tri_scaled_map(pos[r, :3], pos[r, 3:], hl, ref_prism, cfg, dtype)
                batch.native(r, a, b, href, p[idx[r, 0]], ctx.table_for(name, True), sc.yield_per_mev,
                             dg.stock_fiber[s], sides, orient, cfg, post=f)
            continue
        if mode == "scaled":
            o = O.expected_pe(pos[r, :3], pos[r, 3:], hl, p[idx[r, 0]], ctx.table_for(name), sc.yield_per_mev,
                              dg.fiber_diameter[s], dg.stock_fiber[s], sides, cfg, dtype, times=times,
                              n_samples=n_samples)
        elif mode == "native":
            o = O.expected_pe_native(pos[r, :3], pos[r, 3:], hl, p[idx[r, 0]], ctx.table_for(name, True),
                                     sc.yield_per_mev, dg.stock_fiber[s], sides, orient, cfg, dtype, times=times,
                                     n_samples=n_samples)
        else:
            if ref_prism is None:
                raise ValueError("scaled prisms need ref_prism (thickness, width) of the native table set")
            o = _tri_scaled_pe(pos[r, :3], pos[r, 3:], hl, p[idx[r, 0]], ctx.table_for(name, True), ref_prism, sc,
                               dg.stock_fiber[s], sides, orient, cfg, dtype, times, n_samples)
        if times is None:
            pe[r] = o
        else:
            pe[r], tm[r], tv[r] = o
    if batch is not None:
        return batch.run(len(idx), dtype, times, n_samples)
    return pe if times is None else (pe, tm, tv)


def light_yield(sw, ctx, cfg, ref_prism=None):
    """fom.light_yield per sector with each sector's own optics: (minimum better-end PE along the counter, PE per
    MeV at the counter centre)."""
    dg = sw.dg
    out_min, out_mev = [], []
    dedx = float(eloss.dedx_restricted(materials.POLYSTYRENE, np.array([1000.0]), np.inf)[0])
    for s, name in enumerate(dg.sector_names):
        b = np.flatnonzero(dg.sector == s)
        if not len(b):                     # every module of the sector swapped
            out_min.append(float("nan"))
            out_mev.append(float("nan"))
            continue
        h = dg.halflen[b[np.argmax(dg.halflen[b, 2])]]
        sc = ctx.sectors[name]
        sides = M.readout_sides(sc.reflector)
        mode = _mode(sw, name)
        tri = dg.orient is not None and bool(dg.orient[b[0]] != 0)
        if mode == "scaled":
            prof = O.light_yield_profile(h, ctx.table_for(name), sc.yield_per_mev, dg.fiber_diameter[s],
                                         dg.stock_fiber[s], sides, cfg)
        elif mode == "native":
            prof = O.light_yield_profile_native(h, ctx.table_for(name, True), sc.yield_per_mev, dg.stock_fiber[s],
                                                sides, tri, cfg)
        else:
            href = np.array([ref_prism[0] / 2, ref_prism[1] / 2, h[2]])
            geo = (prism_perimeter(*ref_prism) / prism_perimeter(2 * h[0], 2 * h[1])) ** cfg.alpha_g
            prof = O.light_yield_profile_native(href, ctx.table_for(name, True), sc.yield_per_mev, dg.stock_fiber[s],
                                                sides, True, cfg) * (2 * h[0] / ref_prism[0]) * geo
        out_min.append(float(prof.min()))
        out_mev.append(float(prof[len(prof) // 2] / (dedx * 2 * h[0])))
    return np.array(out_min), np.array(out_mev)


def rules(sw, ctx):
    """Per sector of a swapped design: (stock required layers, PE threshold, k) arrays."""
    names = sw.dg.sector_names
    req = {n: int(ctx.cuts[n].coincidence_layers) for n in names}
    thr = np.array([ctx.cuts[n].pe_threshold for n in names], np.float64)
    k = np.array([V.required_layers(int(sw.dg.n_layers[s]), req[n]) for s, n in enumerate(names)], np.int64)
    for n, p in sw.pseudo.items():
        i = p["index"]
        if p["rep"].pe_threshold is not None:
            thr[i] = p["rep"].pe_threshold
        if p["rep"].coincidence_layers is not None:
            k[i] = p["rep"].coincidence_layers
    return req, thr, k


@dataclass
class Scored:
    """Per-muon results of one geometry on a muon sample: P_miss, stopped in the stack, highest crossed sector name
    (or '' when uncovered), and the crossings (idx [m, 2] track, bar; layer)."""
    pm: np.ndarray
    stopped: np.ndarray
    top: np.ndarray
    idx: np.ndarray
    names: list
    lw: object = None      # live weight per muon (below-plane material replicas: the live share); None = ~stopped


def slot_view(sw, base):
    """The "slots" search of the pseudo-sectors not grouped with their parent (module docstring): (geometry with
    their layers mapped onto the parent's layer slots and the parent's layer count, groups with them in the
    parent's group, {pseudo index: parent index}); None when there are none."""
    g, joined = dict(base), {n_ for n_, _ in groups(sw, base)}
    names = list(sw.dg.sector_names)
    todo = {p["index"]: names.index(p["parent"]) for n_, p in sw.pseudo.items() if n_ not in joined}
    if not todo:
        return None
    layer, nl = sw.dg.layer.copy(), sw.dg.n_layers.copy()
    for si, pi in todo.items():
        b = sw.dg.sector == si
        layer[b] = (layer[b] * int(nl[pi])) // int(nl[si])
        nl[si] = nl[pi]
    extra = tuple((names[si], g.get(names[pi], names[pi])) for si, pi in todo.items())
    return dataclasses.replace(sw.dg, layer=layer, n_layers=nl), tuple(groups(sw, base)) + extra, todo


def score(sw, muons, ctx, cfg, dtype=np.float64, ref_prism=None, mixed="either"):
    """P_miss per muon of a swapped (or stock: Swapped with no pseudo-sectors) design, as fom._score computes it, in
    blocks of cfg.block_muons muons; ``mixed``: the search of pseudo-sectors not grouped with their parent (module
    docstring)."""
    if mixed not in MIXED:
        raise ValueError(f"mixed must be one of {MIXED}")
    parts = []
    for b in F.muon_blocks(len(muons["p"]), cfg.block_muons):
        sc = _score_block(sw, F.sub_muons(muons, b), ctx, cfg, dtype, ref_prism, mixed)
        if len(sc.idx):
            sc.idx[:, 0] += b.start
        parts.append(sc)
    if len(parts) == 1:
        return parts[0]
    lw = None
    if any(sc.lw is not None for sc in parts):  # one block with replicas: live weights for all (as one call gives)
        lw = np.concatenate([sc.lw if sc.lw is not None else (~sc.stopped).astype(float) for sc in parts])
    return Scored(np.concatenate([sc.pm for sc in parts]), np.concatenate([sc.stopped for sc in parts]),
                  np.concatenate([sc.top for sc in parts]), np.concatenate([sc.idx for sc in parts]),
                  parts[0].names, lw)


def _score_block(sw, muons, ctx, cfg, dtype, ref_prism, mixed):
    """score on one block of muons."""
    dg = sw.dg
    ctx = context(ctx, sw)
    grp = groups(sw, cfg.coincidence_groups)
    parent = {n_: p["parent"] for n_, p in sw.pseudo.items()}   # slope windows: a pseudo-sector takes its parent's
    o1 = dataclasses.replace(cfg.optics, aging=cfg.optics.aging * cfg.aging_o1)
    tv = BL.track_view(muons)                # straight lines, or the below-plane replicas of the affected muons
    idx, pos = BL.crossings(dg, tv, dtype, cfg.crossings_backend)
    rc = BL.stack_reach(dg, tv, idx, pos, cfg.stack_model, cfg.stack_range,
                         cfg.crossings_backend, dtype)   # the stack: rows reached, sub-tracks
    idx_u = idx[rc.uniq]
    lines = muons if tv.straight else dict(origin=tv.origin, direction=tv.direction)
    pe_idx = np.stack([np.arange(len(idx_u)), idx_u[:, 1]], 1)    # light per reached row at its own |p|
    tw = cfg.time_window
    if tw is None:
        pe = sector_pe(sw, ctx, pe_idx, rc.pos, rc.p, o1, dtype, ref_prism=ref_prism,
                       backend=cfg.light_backend)[rc.rows]
    else:
        pe, tm, tvar = sector_pe(sw, ctx, pe_idx, rc.pos, rc.p, o1, dtype, times=tw.stat, ref_prism=ref_prism,
                                 backend=cfg.light_backend)
        pe, tm, tvar = pe[rc.rows], tm[rc.rows], tvar[rc.rows]
    idx, pos = idx_u[rc.rows], rc.pos[rc.rows]
    n, trow, stopped = rc.n_rep, rc.rep, rc.stopped
    tkey = BL.sub_track_keys(muons, rc)[trow] if tw is not None else None   # batch-independent time samples
    names = dg.sector_names
    _, thr, k = rules(sw, ctx)
    pm, _ = V.p_miss(n, trow, dg.sector[idx[:, 1]], dg.layer[idx[:, 1]], pe, dg.n_layers, thr, k,
                     F._finder_cfg(dg, ctx, idx[:, 1], cfg, parent) if cfg.finder_cuts else None,
                     V.group_index(names, grp),
                     None if tw is None else F.timing_config(dg, ctx.cuts, idx, pos, lines, tm, tvar, grp, tw,
                                                             cfg.prism_finder_positions, tkey, cfg.time_window_backend),
                     backend=cfg.p_miss_backend)
    sv = slot_view(sw, cfg.coincidence_groups) if mixed != "alone" else None
    if sv is not None:
        dg2, grp2, todo = sv
        k2 = k.copy()
        for si, pi in todo.items():          # the sector finder's rule: the parent's k of its layer slots
            k2[si] = k[pi]
        pm2, _ = V.p_miss(n, trow, dg2.sector[idx[:, 1]], dg2.layer[idx[:, 1]], pe, dg2.n_layers, thr, k2,
                          F._finder_cfg(dg2, ctx, idx[:, 1], cfg, parent) if cfg.finder_cuts else None,
                          V.group_index(names, grp2),
                          None if tw is None else F.timing_config(dg2, ctx.cuts, idx, pos, lines, tm, tvar, grp2, tw,
                                                                  cfg.prism_finder_positions, tkey, cfg.time_window_backend),
                          backend=cfg.p_miss_backend)
        pm = pm2 if mixed == "slots" else np.minimum(pm, pm2)
    lw = None
    if not rc.identity:                       # sub-tracks -> muons: P_miss over the live ones, live weight
        pm, lw = BL.per_muon(rc, pm)
        stopped = lw < 0.5
        idx = np.stack([rc.rep_muon[trow], idx[:, 1]], 1) if len(idx) else idx
        n = rc.n
    top = np.full(n, -1)
    if len(idx):
        cy = dg.center[idx[:, 1], 1]
        order = np.lexsort((cy, idx[:, 0]))
        last = np.r_[idx[order[1:], 0] != idx[order[:-1], 0], True]
        top[idx[order[last], 0]] = dg.sector[idx[order[last], 1]]
    tn = np.array(list(names) + [""], dtype=object)[np.where(top >= 0, top, len(names))]
    return Scored(pm, stopped, tn, idx, list(names), lw)


@dataclass
class Nominal:
    """The stock design scored once on a muon sample (reused by every swap of the same sample and FomConfig)."""
    dg0: M.DesignGeometry
    scored: Scored
    n: int


def _file_digest(path, h):
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)


def nominal_key(muons, ctx, cfg, dtype):
    """Content key of the stock scores: muon arrays, stock tables, context, configuration, dtype, scoring source."""
    from ..response import lookup
    h = hashlib.sha256(b"swap-nominal-v1")
    for k in ("origin", "direction", "p"):
        a = np.ascontiguousarray(muons[k])
        h.update(f"{k}{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    rp = muons.get("below")
    if rp is not None:                        # below-plane replicas (FomConfig.below): their segments
        for k in ("aff", "seg_rep", "start", "direction", "length", "p", "offset"):
            h.update(np.ascontiguousarray(getattr(rp, k)).tobytes())
    wp = muons.get("world")
    if wp is not None:                        # below-plane material on the straight lines (FomConfig.below "range")
        h.update(repr(wp.mats).encode())
        for k in ("muon", "t", "L", "mat"):
            h.update(np.ascontiguousarray(getattr(wp, k)).tobytes())
    h.update(repr((np.dtype(dtype).name, ctx.counters, sorted(ctx.sectors.items()), sorted(ctx.cuts.items()),
                   cfg)).encode())
    d = ctx.lookup_dir or lookup.lookup_dir()
    for t in sorted({s.table for s in ctx.sectors.values()}):
        f = os.path.join(d, "LookupTable_" + t)
        h.update(t.encode())
        if os.path.exists(f):
            _file_digest(f, h)
        elif ctx.tables.get(t) is not None:       # a table given in memory (tests)
            h.update(pickle.dumps(ctx.tables[t]))
    here = os.path.dirname(os.path.abspath(__file__))
    h.update(repr(("jax", V.jax_available())).encode())     # what the "auto" backends resolve to
    h.update(repr(("light", O.light_backend(cfg.light_backend))).encode())
    for m in ("swap.py", "fom.py", "veto.py", "optics.py", "module.py", "layout.py", "below.py", "segments_jax.py",
              "timewindow_jax.py", "pmiss_jax.py"):
        if os.path.exists(os.path.join(here, m)):
            _file_digest(os.path.join(here, m), h)
    _file_digest(O._O.__file__, h)                          # the optics model itself (scintfibrefastsim)
    twin = os.path.join(os.path.dirname(O._O.__file__), "optics_jax.py")
    if os.path.exists(twin):                                # and its device twin (FomConfig.light_backend)
        _file_digest(twin, h)
    from hepsimkernels import convex, crossings                # veto's prism clipping, box hits and paths
    mods = [convex, crossings]
    dev_pm = V.p_miss_backend(cfg.p_miss_backend) == "jax"
    dev_tw = cfg.time_window_backend == "jax" or (cfg.time_window_backend == "auto" and V.jax_available())
    if dev_pm or dev_tw:                                       # the device window kernel (pmiss_jax, timewindow_jax)
        from hepsimkernels import coincidence_jax
        from hepsimkernels.device import rng
        mods += [coincidence_jax, rng]
    if dev_pm:                                                 # and the device p_miss's finder search and bookkeeping
        from hepsimkernels import combos, combos_jax
        from hepsimkernels.device import compact, keysort, sums
        mods += [combos, combos_jax, compact, keysort, sums]
    for m in mods:
        _file_digest(m.__file__, h)
    return h.hexdigest()[:32]


def nominal(muons, ctx=None, cfg=F.FomConfig(), dtype=np.float64, cache_dir=None):
    """The stock design scored on ``muons``; with ``cache_dir``, loaded from / saved to nominal_<key>.npz there."""
    ctx = ctx or F.Context()
    yields = {nm: s.yield_per_mev for nm, s in ctx.sectors.items()}
    dg0 = M.build(M.Design(), ctx.counters, yields)
    F.attach_below(muons, cfg, dg0, cache_dir)
    path = os.path.join(cache_dir, f"nominal_{nominal_key(muons, ctx, cfg, dtype)}.npz") if cache_dir else None
    if path and os.path.exists(path):
        z = np.load(path)
        sc = Scored(z["pm"], z["stopped"], z["top"].astype(object), z["idx"], [str(x) for x in z["names"]],
                    z["lw"] if "lw" in z.files else None)
        return Nominal(dg0, sc, len(muons["p"]))
    sw0 = Swapped(dg0, {}, np.zeros(0, np.int64), np.zeros(0, np.int64))
    sc = score(sw0, muons, ctx, cfg, dtype)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, pm=sc.pm, stopped=sc.stopped, top=np.asarray(sc.top, str), idx=sc.idx,
                 names=np.asarray(sc.names, str), **({} if sc.lw is None else dict(lw=sc.lw)))
        os.replace(tmp, path)
    return Nominal(dg0, sc, len(muons["p"]))


def envelope_boxes(dg, keys, env, pad=1.0, extra=None):
    """Sector-local boxes (sector index [k], Mu2e centre [k, 3], local half lengths [k, 3]) of module envelopes:
    the stock module's stack and footprint (all layers' counters and absorbers), grown to hold the bars of
    ``extra`` {key: (sector-local lo [3], hi [3])} (a replacement), plus ``pad`` mm."""
    sec, cen, hl = [], [], []
    for key in keys:
        e = env[key]
        A = dg.axes[e.sector]
        g = [e.g_low + j * e.off_step for j in range(e.n_layers)]
        lo = np.array([e.n_low, min(g), e.l_center - e.l_half])
        hi = np.array([e.n_low + e.height, max(g) + e.span, e.l_center + e.l_half])
        if extra and key in extra:
            lo, hi = np.minimum(lo, extra[key][0]), np.maximum(hi, extra[key][1])
        lo, hi = lo - pad, hi + pad
        sec.append(e.sector)
        cen.append(((lo + hi) / 2) @ A)
        hl.append((hi - lo) / 2)
    return np.asarray(sec, np.int64), np.asarray(cen, float).reshape(-1, 3), np.asarray(hl, float).reshape(-1, 3)


def _rep_extent(sw, name):
    p = sw.pseudo[name]
    dg = sw.dg
    A = dg.axes[p["index"]]
    b = np.flatnonzero(dg.sector == p["index"])
    loc = dg.center[b] @ A.T
    return (loc - dg.halflen[b]).min(0), (loc + dg.halflen[b]).max(0)


def crossing_rows(dg, sec, cen, hl, muons):
    """(track, box) rows of muon lines through boxes (veto._paths)."""
    rows = V._paths(dg.axes, sec, cen, hl, np.asarray(muons["origin"], np.float64),
                    np.asarray(muons["direction"], np.float64))
    return rows[:, 0].astype(np.int64), rows[:, 1].astype(np.int64)


_sub = F.sub_muons


def cost_subset(dg, bars, absb, refl, density):
    """module.cost_terms over a subset of bars and absorber slabs."""
    nside = np.array([len(M.readout_sides(refl[n])) for n in dg.sector_names])
    tri = dg.triangle[bars]
    vol = float((np.prod(2 * dg.halflen[bars], axis=1) * np.where(tri, 0.5, 1.0)).sum()) * 1e-9
    nfib = np.where(tri, 1, 2)
    channels = int((nfib * nside[dg.sector[bars]]).sum())
    fiber = float((nfib * 2 * dg.halflen[bars, 2] * 1e-3 * dg.fiber_diameter[dg.sector[bars]] ** 2).sum())
    absmass = float(np.prod(2 * dg.abs_halflen[absb], axis=1).sum()) * 1e-9 * density if len(absb) else 0.0
    return dict(scint_m3=vol, channels=channels, absorber_t=absmass, fiber_m_mm2=fiber)


def evaluate(swaps, muons, ctx=None, cfg=F.FomConfig(), dtype=np.float64, nom=None, full=False, ref_prism=None,
             mixed="either"):
    """Figures of merit of a swap (module docstring). swaps: {(sector, module): Replacement}; nom: a Nominal of the
    same muons, ctx and cfg (made when None); full: re-score every muon instead of the affected ones only; mixed:
    the search of swapped modules not grouped with their parent ("either", "alone", "slots")."""
    t0 = time.perf_counter()
    ctx = ctx or F.Context()
    if cfg.placement is not None:
        raise ValueError("a module swap keeps every stock envelope: no placement")
    nom = nom or nominal(muons, ctx, cfg, dtype)
    if nom.n != len(muons["p"]):
        raise ValueError("nominal was scored on another muon sample")
    t_nom = time.perf_counter() - t0
    dg0 = nom.dg0
    F.attach_below(muons, cfg, dg0)
    sw = build(swaps, dg0, ctx.counters)
    names = sw.dg.sector_names
    env = envelopes(dg0)
    keys = sorted(swaps, key=lambda k: (list(dg0.sector_names).index(k[0]), k[1]))
    ext = {k: _rep_extent(sw, module_name(*k)) for k in keys}
    n = len(muons["p"])
    if full:
        aff = np.arange(n)
    else:
        trk, _ = crossing_rows(dg0, *envelope_boxes(dg0, keys, env, extra=ext), muons)
        aff = np.unique(trk)
        if muons.get("below") is not None:    # replicas may scatter into an envelope the straight line misses
            aff = np.union1d(aff, muons["below"].aff)
    s1 = score(sw, _sub(muons, aff), ctx, cfg, dtype, ref_prism, mixed)
    s0 = nom.scored
    pm, stopped, top = s0.pm.copy(), s0.stopped.copy(), s0.top.copy()
    pm[aff], stopped[aff], top[aff] = s1.pm, s1.stopped, s1.top
    if s0.lw is None and s1.lw is None:
        live, live0 = ~stopped, ~s0.stopped
        nl, nl0 = max(int(live.sum()), 1), max(int(live0.sum()), 1)
        both = live & live0
        diff = np.where(both, pm, 0.0) - np.where(both, s0.pm, 0.0)
        ineff, ineff0 = float(pm[live].mean()), float(s0.pm[live0].mean())
        per = {nm: float(pm[(top == nm) & live].sum() / nl) for nm in names}
        ineff_err = float(pm[live].std(ddof=1) / math.sqrt(nl)) if nl > 1 else float("nan")
        ineff_cov = float(pm[live & (top != "")].sum() / nl)
        unc = float((top[live] == "").mean()) if live.any() else float("nan")
        stop_frac = float(stopped.mean())
    else:                                     # below-plane replicas: live weights
        lw0 = s0.lw if s0.lw is not None else (~s0.stopped).astype(float)
        lw = lw0.copy()
        lw[aff] = s1.lw if s1.lw is not None else (~s1.stopped).astype(float)
        nl, nl0 = max(float(lw.sum()), 1e-300), max(float(lw0.sum()), 1e-300)
        diff = lw * lw0 * (pm - s0.pm)
        ineff, ineff0 = float((lw * pm).sum() / nl), float((lw0 * s0.pm).sum() / nl0)
        per = {nm: float((lw * pm)[top == nm].sum() / nl) for nm in names}
        ineff_err = float(math.sqrt(float((lw * (pm - ineff) ** 2).sum())) / nl)
        ineff_cov = float((lw * pm)[top != ""].sum() / nl)
        unc = float(lw[top == ""].sum() / nl)
        stop_frac = float(1.0 - lw.mean())
    # light yield, deadtime, cost
    ctx2 = context(ctx, sw)
    c1 = dataclasses.replace(cfg.optics, aging=cfg.optics.aging * cfg.aging_c1)
    c0 = dataclasses.replace(cfg.optics, aging=cfg.optics.aging * cfg.aging_ref, table_mode="scaled")
    ly, _ = light_yield(sw, ctx2, c1, ref_prism)
    ly_new, ly_mev = light_yield(sw, ctx2, cfg.optics, ref_prism)
    sw_id = build({k: Replacement() for k in keys}, dg0, ctx.counters)
    sw0 = Swapped(dg0, {}, np.zeros(0, np.int64), np.zeros(0, np.int64))
    ly0_aged, _ = light_yield(sw0, ctx, c0)
    ly0, _ = light_yield(sw0, ctx, dataclasses.replace(cfg.optics, table_mode="scaled"))
    _, ly0_mev = light_yield(sw_id, ctx2, dataclasses.replace(cfg.optics, table_mode="scaled"))
    pidx = [p["index"] for p in sw.pseudo.values()]
    parent_idx = [list(names).index(p["parent"]) for p in sw.pseudo.values()]
    ly_margin = float(np.min(ly[pidx] / ly0_aged[parent_idx])) if pidx else float("nan")
    ly_ratio = float(np.min(ly_new[pidx] / ly0[parent_idx])) if pidx else float("nan")
    req, thr, k = rules(sw, ctx2)
    _, thr_id, k_id = rules(sw_id, ctx2)
    thr0 = np.array([ctx2.cuts[nm].pe_threshold for nm in names])
    terms = DT.sector_terms(sw.dg, ctx2.cuts, ly_mev, req, thr / thr0)
    terms0 = DT.sector_terms(sw_id.dg, ctx2.cuts, ly0_mev, req)
    k_of, k_id_of = dict(zip(names, k)), dict(zip(names, k_id))   # by name: sector_terms skips emptied sectors
    for t_ in terms:
        t_["k"] = int(k_of[t_["name"]])
    for t_ in terms0:
        t_["k"] = int(k_id_of[t_["name"]])
    dt = DT.evaluate(terms, terms0, cfg.deadtime, None)
    refl = {nm: ctx2.sectors[nm].reflector for nm in names}
    dens = materials.get(dg0.absorber_material).rho
    ct, ct0 = M.cost_terms(sw.dg, refl, dens), M.cost_terms(dg0, refl, dens)
    rel = {k_: (ct[k_] / ct0[k_] if ct0[k_] else 1.0) for k_ in ct}
    pb = np.flatnonzero(np.isin(sw.dg.sector, pidx))
    pa = np.flatnonzero(np.isin(sw.dg.abs_sector, pidx))
    refl0 = {nm: ctx.sectors[nm].reflector for nm in dg0.sector_names}
    cm = cost_subset(sw.dg, pb, pa, refl, dens)
    cm0 = cost_subset(dg0, sw.removed_bars, sw.removed_abs, refl0, dens)
    mrel = {k_: (cm[k_] / cm0[k_] if cm0[k_] else (1.0 if cm[k_] == 0 else float("inf"))) for k_ in cm}
    return dict(
        inefficiency=ineff, inefficiency_err=ineff_err,
        inefficiency_stock=ineff0, delta_inefficiency=float(diff.sum() / nl0),
        delta_inefficiency_err=float(diff.std(ddof=1) * math.sqrt(n) / nl0) if n > 1 else float("nan"),
        gain=float(1.0 - ineff / ineff0) if ineff0 > 0 else float("nan"),
        inefficiency_covered=ineff_cov, uncovered_fraction=unc,
        inefficiency_sector=per, n_muons=n, n_affected=int(len(aff)), stopped_fraction=stop_frac,
        deadtime_rate_ratio=dt["rate_ratio"], ly_margin=ly_margin, ly_ratio=ly_ratio,
        ly_min={nm: float(ly[p["index"]]) for nm, p in sw.pseudo.items()},
        cost=F.cost_of(rel, cfg.cost_weights), cost_terms=ct, cost_rel=rel,
        module_cost=F.cost_of(mrel, cfg.cost_weights), module_cost_rel=mrel, module_cost_terms=cm,
        channels_added=int(ct["channels"] - ct0["channels"]), n_bars=int(sw.dg.nbars),
        modules=[module_name(*k_) for k_ in keys],
        replacement={module_name(*k_): dict(swaps[k_].as_dict(), thickness_mm=sw.pseudo[module_name(*k_)]["t"],
                                            width_mm=sw.pseudo[module_name(*k_)]["w"],
                                            counters_per_layer=sw.pseudo[module_name(*k_)]["counters"],
                                            gaps_mm=[g for g, _ in sw.pseudo[module_name(*k_)]["gaps"]],
                                            layer_offset_mm=sw.pseudo[module_name(*k_)]["layer_offset"],
                                            optics_mode=_mode(sw, module_name(*k_)))
                     for k_ in keys},
        coincidence={nm: f"{int(k[p['index']])} of {int(sw.dg.n_layers[p['index']])}, {thr[p['index']]:g} PE"
                     for nm, p in sw.pseudo.items()},
        grouped_with_parent=sorted(n_ for n_, _ in groups(sw, cfg.coincidence_groups) if n_ in sw.pseudo),
        mixed=mixed, slot_searched=sorted(sw.dg.sector_names[i] for i in
                                          (slot_view(sw, cfg.coincidence_groups) or ((), (), {}))[2])
        if mixed != "alone" else [],
        table_substitutions=dict(ctx.substitutions), native_table_substitutions=dict(ctx.native_substitutions),
        dtype=np.dtype(dtype).name, wall_nominal_s=t_nom, wall_s=time.perf_counter() - t0)


def rank(muons, ctx=None, cfg=F.FomConfig(), dtype=np.float64, nom=None, top_n=20):
    """Attribution of the stock inefficiency to modules (module docstring): list of per-module dicts sorted by the
    perfect-module gain, and the greedy set curve [(module, cumulative gain, error)]."""
    ctx = ctx or F.Context()
    nom = nom or nominal(muons, ctx, cfg, dtype)
    dg0, s0 = nom.dg0, nom.scored
    env = envelopes(dg0)
    keys = sorted(env, key=lambda k: (list(dg0.sector_names).index(k[0]), k[1]))
    trk, box = crossing_rows(dg0, *envelope_boxes(dg0, keys, env, pad=0.0), muons)
    live = ~s0.stopped
    nl = max(int(live.sum()), 1)
    pmL = np.where(live, s0.pm, 0.0)
    ok = live[trk]
    trk, box = trk[ok], box[ok]
    # layers of each module a muon's line crosses (its counters, stock crossings)
    idx = s0.idx
    bmod = dg0.module[idx[:, 1]]
    bsec = dg0.sector[idx[:, 1]]
    nsec = len(dg0.sector_names)
    nmod = int(dg0.module.max()) + 1
    lut = np.full(nsec * nmod, -1, np.int64)
    for i, k_ in enumerate(keys):
        lut[list(dg0.sector_names).index(k_[0]) * nmod + k_[1]] = i
    kb = lut[bsec * nmod + bmod]
    trip = np.unique(np.stack([idx[:, 0], kb, dg0.layer[idx[:, 1]]], 1)[kb >= 0], axis=0)
    pair, nlay = np.unique(trip[:, 0] * len(keys) + trip[:, 1], return_counts=True)
    req = {n: int(ctx.cuts[n].coincidence_layers) for n in dg0.sector_names}
    q = trk * len(keys) + box
    pos_ = np.searchsorted(pair, q)
    hit = (pos_ < len(pair)) & (pair[np.minimum(pos_, len(pair) - 1)] == q)
    nh_all = np.where(hit, nlay[np.minimum(pos_, len(pair) - 1)], 0)
    out = []
    for i, key in enumerate(keys):
        r = box == i
        t = trk[r]
        pmt = pmL[t]
        e = env[key]
        kreq = int(V.required_layers(e.n_layers, req[key[0]]))
        gap = nh_all[r] < kreq
        out.append(dict(module=module_name(*key), sector=key[0], index=key[1], n_cross=int(len(t)),
                        pmiss_sum=float(pmt.sum()), gain=float(pmt.sum() / nl),
                        gain_err=float(math.sqrt(float((pmt ** 2).sum())) / nl),
                        n_gap_edge=int(gap.sum()), pmiss_gap_edge=float(pmt[gap].sum()),
                        share=float(pmt.sum() / max(float(pmL.sum()), 1e-300))))
    out.sort(key=lambda d: -d["gain"])
    # greedy set of perfect modules
    tracks = {i: np.unique(trk[box == i]) for i in range(len(keys))}
    covered = np.zeros(nom.n, bool)
    chosen, curve = [], []
    order = [keys.index((d["sector"], d["index"])) for d in out[:max(top_n * 3, top_n)]]
    for _ in range(min(top_n, len(order))):
        best, bg = None, -1.0
        for i in order:
            if i in chosen:
                continue
            ti = tracks[i]
            g = float(pmL[ti][~covered[ti]].sum())
            if g > bg:
                best, bg = i, g
        chosen.append(best)
        covered[tracks[best]] = True
        curve.append(dict(module=module_name(*keys[best]), gain=float(pmL[covered].sum() / nl),
                          gain_err=float(math.sqrt(float((pmL[covered] ** 2).sum())) / nl)))
    ineff0 = float(s0.pm[live].mean())
    return dict(inefficiency=ineff0, inefficiency_err=float(s0.pm[live].std(ddof=1) / math.sqrt(nl)),
                n_live=nl, n_muons=nom.n, modules=out, greedy=curve, n_modules=len(keys))


# ---------------------------------------------------------------------------------------------------------- CLI

def _common(p):
    p.add_argument("--muons", required=True, help="muon sample .npz (origin, direction, p)")
    p.add_argument("--lookup-dir", required=True, help="the stock Run 2 lookup tables")
    p.add_argument("--native-lookup-dir", default="", help="the replacement counters' own (or reference prism) tables")
    p.add_argument("--ref-prism", default="", help="T,W: thickness and base [mm] of the native prism tables, for "
                                                   "prisms of another section read on them (optics scaled)")
    p.add_argument("--dtype", required=True, choices=("float32", "float64"))
    p.add_argument("--pe-scale", type=float, default=0.847)
    p.add_argument("--coinc-groups", default="sector_type", choices=("", "sector_type"))
    p.add_argument("--time-window", default="stock", choices=("", "stock", "offline_mc"))
    p.add_argument("--max-muons", type=int, default=0)
    p.add_argument("--nominal-cache", default="", help="directory of cached stock scores (swap.nominal)")
    p.add_argument("--rect-finder", default="any", choices=V.RECT_FINDER,
                   help="rectangles: Offline's search over hit combinations (any) or the most-lit counter per layer")
    p.add_argument("--mixed", default="either", choices=MIXED,
                   help="search of swapped modules not grouped with their parent (module docstring)")
    p.add_argument("--below-gdml", default="", help="model the material between the MSC plane and the bars "
                   "(FomConfig.below) from this GDML; empty = straight lines below the plane")
    p.add_argument("--below-replicas", type=int, default=BL.REPLICAS,
                   help="with --below-gdml: R > 0 = R scattered replica tracks per affected muon (mode replicas, the "
                   "default); 0 = the material on the straight lines as range-out, no scattering (mode range)")
    p.add_argument("--below-backend", default="auto", choices=BL.BACKENDS,
                   help="with --below-replicas > 0: build the replicas on the device (jax), on the host (numpy, the "
                   "reference), or auto (jax when JAX has a GPU)")
    p.add_argument("--out", required=True)


def _setup(a):
    from . import knobs as K
    ctx = F.Context(lookup_dir=a.lookup_dir, native_lookup_dir=a.native_lookup_dir or None)
    cfg = F.FomConfig(optics=O.OpticsConfig(pe_scale=a.pe_scale),
                      coincidence_groups=K.coincidence_groups(a.coinc_groups, ctx.counters),
                      time_window=K.time_window(a.time_window, []), rect_finder=a.rect_finder,
                      below=BL.config(a.below_gdml, a.below_replicas, a.below_backend))
    z = np.load(a.muons)
    n = len(z["p"]) if a.max_muons <= 0 else min(a.max_muons, len(z["p"]))
    muons = dict(origin=z["origin"][:n], direction=z["direction"][:n], p=z["p"][:n])
    ref = tuple(float(x) for x in a.ref_prism.split(",")) if a.ref_prism else None
    return ctx, cfg, muons, (np.float64 if a.dtype == "float64" else np.float32), ref


def main(argv=None):
    """python -m crvfastsim.design.swap rank | evaluate | curve (module docstring)."""
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="python -m crvfastsim.design.swap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("rank", help="attribute the stock inefficiency to modules (perfect-module bound, greedy set)")
    _common(pr)
    pr.add_argument("--top", type=int, default=20)
    pe = sub.add_parser("evaluate", help="figures of merit of one swap")
    _common(pe)
    pe.add_argument("--modules", required=True, help="S.m<i>,... (swap.parse_modules)")
    pe.add_argument("--rep", required=True, help="Replacement as JSON, or a list of them (one per module)")
    pe.add_argument("--full", action="store_true", help="re-score every muon (check of the affected-subset method)")
    pc = sub.add_parser("curve", help="one replacement swapped into the first 1..N modules of an order")
    _common(pc)
    pc.add_argument("--modules", required=True, help="the order (e.g. rank's greedy order), S.m<i>,...")
    pc.add_argument("--reps", required=True, help="JSON {label: Replacement dict}")
    pc.add_argument("--max-n", type=int, default=15)
    a = ap.parse_args(argv)
    ctx, cfg, muons, dtype, ref = _setup(a)
    t0 = time.perf_counter()
    nom = nominal(muons, ctx, cfg, dtype, cache_dir=a.nominal_cache or None)
    head = dict(cmd=a.cmd, muons=a.muons, dtype=np.dtype(dtype).name, n_muons=len(muons["p"]), mixed=a.mixed,
                fom=dataclasses.asdict(cfg), wall_nominal_s=time.perf_counter() - t0)
    if a.cmd == "rank":
        out = dict(head, **rank(muons, ctx, cfg, dtype, nom=nom, top_n=a.top))
    elif a.cmd == "evaluate":
        mods = parse_modules(a.modules)
        rj = json.loads(a.rep)
        reps = [Replacement.from_dict(x) for x in (rj if isinstance(rj, list) else [rj] * len(mods))]
        out = dict(head, **evaluate(dict(zip(mods, reps)), muons, ctx, cfg, dtype, nom=nom, full=a.full,
                                    ref_prism=ref, mixed=a.mixed))
    else:
        mods = parse_modules(a.modules)[:a.max_n]
        rows = []
        for label, d in json.loads(a.reps).items():
            rep = Replacement.from_dict(d)
            for k in range(1, len(mods) + 1):
                r = evaluate({m: rep for m in mods[:k]}, muons, ctx, cfg, dtype, nom=nom, ref_prism=ref,
                             mixed=a.mixed)
                rows.append(dict(label=label, n_swapped=k, **{x: r[x] for x in (
                    "inefficiency", "inefficiency_err", "delta_inefficiency", "delta_inefficiency_err", "gain",
                    "deadtime_rate_ratio", "cost", "module_cost", "channels_added", "ly_margin", "ly_ratio",
                    "n_affected", "wall_s")}))
                print(json.dumps(rows[-1]), flush=True)
        out = dict(head, curve=rows)
    out["wall_s"] = time.perf_counter() - t0
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
