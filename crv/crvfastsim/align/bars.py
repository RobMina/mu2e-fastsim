"""The CRV bar geometry as a JAX function of alignment parameters: ``bars(theta)``.

``geometry.from_offline_config`` builds the bars of an Offline counters file on the host (NumPy), so moving a module
means editing the file and rebuilding. Here the same placement is a traced function of :class:`AlignParams`, so an
alignment or calibration fit can differentiate through it:

* ``sector_offset`` [S, 3] and ``common_offset`` [3] (mm, Mu2e frame): added to ``crs.firstCounter<sector>`` (the
  common offset to every sector; a common height is its y);
* ``module_offset`` [S, M, 3] (mm): per-module translations, as ``crs.moduleOffsets<sector>`` of the Offline
  crv-module-alignment geometry (``geometry.module_offsets``);
* ``gap`` [S, M - 1] (mm): change of the gap between module m and m + 1 of a sector; it moves modules m + 1 ... along
  the sector's ``gapDirection``, i.e. a cumulative module offset;
* ``gap_small``, ``gap_large`` [S] (mm): change of ``crs.gapSmall`` / ``crs.gapLarge`` (the counter pitch inside a
  module) for one sector; a common pitch change is the same delta on both;
* ``layer_offset`` [S] (mm): change of ``crs.layerOffset`` (the layer stagger) for one sector;
* ``module_rotation`` [S, M, 3] (mrad): a rotation of each module about its centre (the mean of its bar centres after
  the translations), the rotation vector (wx, wy, wz) about the Mu2e axes, R = exp([w]x). To first order it is any
  small-angle convention (e.g. Rz Ry Rx); it stays orthonormal, so the bars stay boxes.

S is the number of sectors and M the largest number of modules of a sector (entries past a sector's modules are
unused). Every field is a delta from the counters file the :class:`BarLayout` was read from; ``AlignParams.zeros``
is that file's geometry.

Two forms of the result:

* :func:`centres` (float64): the absolute bar centres in the operation order of ``geometry.from_offline_config``.
  Without rotations it equals, bit for bit, the ``CRVGeometry`` rebuilt from the counters file edited as
  :func:`edited_text` edits it (per-sector pitch and stagger: each sector's rows from its own edited copy, since the
  file's gap and offset keys are global). A rotation adds ``(R - I) (c - pivot)``, exactly zero at zero angle. Bit equality holds op by
  op (eager, as the host helpers call it): under ``jax.jit`` XLA may fuse a multiply and an add into one rounding.
* :func:`bars` (float32 or float64): the displacement of every bar centre from the file's geometry, its axes and half
  lengths, computed from the deltas (the placement is linear in every translation parameter), so float32 keeps
  sub-micron precision; the chords (``align.chords``) take line positions relative to the nominal centres.

Prism sectors are refused (their placement has no gap or stagger parameters here).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .. import geometry as G

MRAD = 1e-3


class AlignParams(NamedTuple):
    """Alignment deltas from the counters file (a JAX pytree; module docstring)."""
    sector_offset: object       # [S, 3] mm
    common_offset: object       # [3] mm
    module_offset: object       # [S, M, 3] mm
    module_rotation: object     # [S, M, 3] mrad
    gap: object                 # [S, M - 1] mm
    gap_small: object           # [S] mm
    gap_large: object           # [S] mm
    layer_offset: object        # [S] mm

    @staticmethod
    def zeros(layout, dtype=np.float64):
        S, M = layout.n_sectors, layout.n_modules_max
        z = lambda *s: np.zeros(s, dtype)                                  # noqa: E731
        return AlignParams(z(S, 3), z(3), z(S, M, 3), z(S, M, 3), z(S, max(M - 1, 1)), z(S), z(S), z(S))

    def astype(self, dtype):
        import jax.numpy as jnp
        return AlignParams(*(jnp.asarray(v, dtype) for v in self))


class Bars(NamedTuple):
    """Bars of a geometry (``bars``): ``delta`` [n, 3] centre minus the file's centre (mm), ``axes`` [n, 3, 3] (row k
    the Mu2e-frame unit vector of the bar's local axis k: thickness, width, length), ``half`` [n, 3] half lengths along
    them (mm)."""
    delta: object
    axes: object
    half: object


@dataclass(frozen=True, eq=False)
class BarLayout:
    """The static structure of a counters file's bars (host, NumPy): the nominal ``CRVGeometry`` and the placement
    inputs of each bar. Build with :func:`layout`."""
    config: dict                 # parsed counters file
    geom: G.CRVGeometry          # nominal bars (from_config of config)
    first: np.ndarray            # [S, 3] crs.firstCounter<sector>
    layer_dir: np.ndarray        # [S, 3]
    gap_dir: np.ndarray          # [S, 3]
    off_dir: np.ndarray          # [S, 3]
    counters_only: np.ndarray    # [S] bool
    n_counters: np.ndarray       # [S]
    n_modules: np.ndarray        # [S]
    module_offset: np.ndarray    # [S, M, 3] crs.moduleOffsets<sector> of the file (zeros where absent)
    thick: float
    width: float
    gap_small: float
    gap_large: float
    gap_modules: float
    gaps_layers: np.ndarray      # [L - 1]
    layer_offset: float
    n_layers: int
    half_local: np.ndarray       # [n, 3] (thickness, width, length) / 2
    pivot0: np.ndarray           # [n, 3] nominal module centre of each bar's module
    module_id: np.ndarray        # [n] sector * M + module

    @property
    def n_sectors(self):
        return len(self.first)

    @property
    def n_modules_max(self):
        return int(self.n_modules.max())

    @property
    def nbars(self):
        return self.geom.nbars


def _x64():
    """jax.numpy with 64-bit types enabled (the float64 centres and the host helpers need them; importing this module
    does not import JAX, so the no-JAX test lanes can)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    return jnp


def layout(path_or_config) -> BarLayout:
    """:class:`BarLayout` of a counters file (path) or of its parsed declarations (dict)."""
    c = (path_or_config if isinstance(path_or_config, dict)
         else G.parse_simpleconfig(open(G.find_counters(path_or_config)).read()))
    names = c["crs.sectorNames"]
    for n in names:
        if c.get(f"crs.counterProfile{n}", c.get("crs.counterProfile", "rectangle")) == "prism":
            raise NotImplementedError(f"sector {n}: prism profiles have no alignment layout")
    geom = G.from_config(c)
    vec = lambda key: np.array([np.asarray(c[f"crs.{key}{n}"], float) for n in names])    # noqa: E731
    nmod = np.array([int(c[f"crs.nModules{n}"]) for n in names])
    M = int(nmod.max())
    moff = np.zeros((len(names), M, 3))
    for i, n in enumerate(names):
        moff[i, :nmod[i]] = G.module_offsets(c, n, nmod[i])
    thick, width = c["crs.scintillatorBarThickness"], c["crs.scintillatorBarWidth"]
    half = np.c_[np.full(geom.nbars, thick / 2), np.full(geom.nbars, width / 2),
                 np.array([c[f"crs.scintillatorBarLength{names[s]}"] / 2 for s in geom.sector])]
    mid = geom.sector * M + geom.module
    pivot = np.zeros((len(names) * M, 3))
    np.add.at(pivot, mid, geom.center)
    cnt = np.bincount(mid, minlength=len(pivot))
    pivot /= np.maximum(cnt, 1)[:, None]
    return BarLayout(c, geom, vec("firstCounter"), vec("layerDirection"), vec("gapDirection"), vec("offsetDirection"),
                     np.array([bool(c.get(f"crs.countersOnly{n}", False)) for n in names]),
                     np.array([int(c[f"crs.nCountersPerModule{n}"]) for n in names]), nmod, moff, thick, width,
                     c["crs.gapSmall"], c["crs.gapLarge"], c["crs.gapBetweenModules"],
                     np.asarray(c["crs.gapBetweenLayers"], float), c["crs.layerOffset"], int(c["crs.nLayers"]), half,
                     pivot[mid], mid)


# ---------------------------------------------------------------------------------------------------------------------
# Rotations

def rotation_minus_identity(w):
    """R - I for rotation vectors ``w`` [..., 3] (rad), R = exp([w]x) (Rodrigues), exactly zero at w = 0 and smooth
    there (series below |w|^2 = 1e-4)."""
    import jax.numpy as jnp
    zero = jnp.zeros_like(w[..., 0])
    K = jnp.stack([jnp.stack([zero, -w[..., 2], w[..., 1]], -1),
                   jnp.stack([w[..., 2], zero, -w[..., 0]], -1),
                   jnp.stack([-w[..., 1], w[..., 0], zero], -1)], -2)
    t2 = jnp.sum(w * w, -1)
    small = t2 < 1e-4
    t2s = jnp.where(small, 1.0, t2)
    t = jnp.sqrt(t2s)
    a = jnp.where(small, 1.0 - t2 / 6.0 + t2 * t2 / 120.0, jnp.sin(t) / t)                 # sin t / t
    b = jnp.where(small, 0.5 - t2 / 24.0 + t2 * t2 / 720.0, (1.0 - jnp.cos(t)) / t2s)      # (1 - cos t) / t^2
    eye = jnp.eye(3, dtype=w.dtype)
    K2 = w[..., :, None] * w[..., None, :] - t2[..., None, None] * eye                    # [w]x^2 = w w^T - |w|^2 I
    return a[..., None, None] * K + b[..., None, None] * K2


def _cumgap(gap, M):
    """[S, M] cumulative gap change before each module (explicit left-to-right sums, as the host reference)."""
    import jax.numpy as jnp
    cols = [jnp.zeros_like(gap[:, 0])]
    for m in range(1, M):
        cols.append(cols[-1] + gap[:, m - 1])
    return jnp.stack(cols, 1)


def module_translation(L, theta):
    """[S, M, 3] per-module translations of ``theta`` beyond the file's: module_offset + cumulative gap x gapDirection
    (the value an edited ``crs.moduleOffsets<sector>`` adds to the file's own)."""
    import jax.numpy as jnp
    gd = jnp.asarray(L.gap_dir, theta.module_offset.dtype)
    return theta.module_offset + _cumgap(theta.gap, L.n_modules_max)[:, :, None] * gd[:, None, :]


def centres(L: BarLayout, theta: AlignParams):
    """(centre [n, 3], axes [n, 3, 3]) in float64: the absolute bar centres in ``geometry.from_offline_config``'s
    operation order, then each module rotated about its centre. Bit for bit the CRVGeometry of the edited file
    (:func:`edited_text`) when the rotations are zero."""
    jnp = _x64()
    f64 = jnp.float64
    th = theta.astype(f64)
    g = L.geom
    sec, mod, lay, cnt = g.sector, g.module, g.layer, g.counter
    S, M = L.n_sectors, L.n_modules_max
    ld, gd, od = (jnp.asarray(x, f64) for x in (L.layer_dir, L.gap_dir, L.off_dir))
    first = jnp.asarray(L.first, f64) + (th.sector_offset + th.common_offset[None, :])
    offset = L.layer_offset + th.layer_offset                                          # [S]
    lo = [jnp.zeros((S, 3), f64)]
    for j in range(1, L.n_layers):
        v = lo[-1] + L.thick * ld
        v = jnp.where(jnp.asarray(L.counters_only)[:, None], v, v + L.gaps_layers[j - 1] * ld)
        lo.append(v + offset[:, None] * od)
    layer_off = jnp.stack(lo, 1)                                                         # [S, L, 3]
    v_small = (L.width + (L.gap_small + th.gap_small))[:, None] * gd
    v_large = (L.width + (L.gap_large + th.gap_large))[:, None] * gd
    v_mod = (L.width + L.gap_modules) * gd
    moff = jnp.asarray(L.module_offset, f64) + module_translation(L, th)              # [S, M, 3]
    ncnt = L.n_counters[sec]
    im = jnp.asarray(mod, f64)[:, None]
    pos = first[sec] + layer_off[sec, lay]
    pos = pos + im * (jnp.asarray(ncnt // 2 - 1, f64)[:, None] * v_large[sec]
                      + jnp.asarray(ncnt // 2, f64)[:, None] * v_small[sec]) + im * v_mod[sec]
    pos = pos + moff[sec, mod]
    pos = pos + jnp.asarray(cnt // 2, f64)[:, None] * v_large[sec] + jnp.asarray((cnt + 1) // 2, f64)[:, None] * v_small[sec]
    return _rotate(L, th, pos)


def _rotate(L, th, pos):
    """(centre, axes) after the module rotations of ``th`` about each module's centre (mean of its bar centres)."""
    import jax
    import jax.numpy as jnp
    mid = jnp.asarray(L.module_id)
    S, M = L.n_sectors, L.n_modules_max
    n_m = jnp.asarray(np.maximum(np.bincount(L.module_id, minlength=S * M), 1), pos.dtype)
    pivot = jax.ops.segment_sum(pos, mid, num_segments=S * M) / n_m[:, None]
    A = rotation_minus_identity(MRAD * th.module_rotation).reshape(S * M, 3, 3)[mid]    # [n, 3, 3]
    centre = pos + _apply(A, pos - pivot[mid])
    return centre, _axes(L, A, pos.dtype)


def _apply(A, x):
    """A @ x per row, elementwise (no dot: GPU float32 matmuls may run in TF32)."""
    import jax.numpy as jnp
    return jnp.sum(A * x[..., None, :], -1)


def _axes(L, A, dtype):
    """[n, 3, 3] rows: the world unit vectors of the local (thickness, width, length) axes, (I + A) e_{l2w[k]}."""
    import jax.numpy as jnp
    l2w = L.geom.local_to_world
    e = jnp.asarray(np.eye(3)[l2w], dtype)                                               # [n, 3 local, 3 world]
    return e + jnp.sum(A[:, None, :, :] * e[:, :, None, :], -1)                          # (A e_k) per row k


def bars(L: BarLayout, theta: AlignParams, dtype=None) -> Bars:
    """:class:`Bars` of ``theta`` in ``dtype`` (default: theta's): displacements from the file's centres, axes, half
    lengths (module docstring)."""
    import jax
    jnp = _x64()
    dt = jnp.dtype(dtype) if dtype is not None else jnp.result_type(*jax.tree_util.tree_leaves(theta))
    th = theta.astype(dt)
    g = L.geom
    sec, mod, lay, cnt = g.sector, g.module, g.layer, g.counter
    S, M = L.n_sectors, L.n_modules_max
    gd, od = jnp.asarray(L.gap_dir, dt), jnp.asarray(L.off_dir, dt)
    ncnt = L.n_counters[sec]
    d_first = th.sector_offset + th.common_offset[None, :]                              # [S, 3]
    d_layer = jnp.asarray(lay, dt)[:, None] * th.layer_offset[sec][:, None] * od[sec]    # every layer step adds it
    d_vs = th.gap_small[:, None] * gd                                                     # [S, 3]
    d_vl = th.gap_large[:, None] * gd
    k_l = jnp.asarray(mod * (ncnt // 2 - 1) + cnt // 2, dt)[:, None]
    k_s = jnp.asarray(mod * (ncnt // 2) + (cnt + 1) // 2, dt)[:, None]
    dpos = d_first[sec] + d_layer + k_l * d_vl[sec] + k_s * d_vs[sec] + module_translation(L, th)[sec, mod]
    mid = jnp.asarray(L.module_id)
    n_m = jnp.asarray(np.maximum(np.bincount(L.module_id, minlength=S * M), 1), dt)
    dpivot = jax.ops.segment_sum(dpos, mid, num_segments=S * M) / n_m[:, None]
    A = rotation_minus_identity(MRAD * th.module_rotation).reshape(S * M, 3, 3)[mid]
    rel = jnp.asarray(g.center - L.pivot0, dt) + (dpos - dpivot[mid])
    delta = dpos + _apply(A, rel)
    return Bars(delta, _axes(L, A, dt), jnp.asarray(L.half_local, dt))


def max_displacement(L: BarLayout, b: Bars):
    """[n] a bound on the largest displacement of any point of each bar from its place in the file's geometry:
    |delta| + sum_k half_k |axis_k - axis_k(file)| (for the candidate margin of ``align.chords``)."""
    import jax.numpy as jnp
    e = jnp.asarray(np.eye(3)[L.geom.local_to_world], b.axes.dtype)
    turn = jnp.sqrt(jnp.sum((b.axes - e) ** 2, -1))                                      # [n, 3]
    return jnp.sqrt(jnp.sum(b.delta ** 2, -1)) + jnp.sum(b.half * turn, -1)


# ---------------------------------------------------------------------------------------------------------------------
# Host helpers: the equivalent counters-file edit, and the moved CRVGeometry

def _value_list(v):
    return "{" + ", ".join(repr(float(x)) for x in np.ravel(v)) + "}"


def edits(L: BarLayout, theta: AlignParams, sector=None) -> dict:
    """{key: (declared type, value text)}: the counters-file declarations that give ``theta``'s translations.
    firstCounter += the sector and common offsets; moduleOffsets += the module translations (with the cumulative
    gaps); for ``sector`` (an index; required when a sector's pitch or stagger delta is nonzero) gapSmall, gapLarge and
    layerOffset set to that sector's values (these keys are global, so each sector's bars come from its own copy).
    Rotations have no counters-file form and are refused. Values are formed in float64 exactly as :func:`centres` forms
    them and written in repr, so they parse back to the same numbers."""
    jnp = _x64()
    th = AlignParams(*(jnp.asarray(v, jnp.float64) for v in theta))
    if np.any(np.asarray(th.module_rotation) != 0):
        raise ValueError("module rotations have no counters-file form")
    names = L.config["crs.sectorNames"]
    first = np.asarray(jnp.asarray(L.first) + (th.sector_offset + th.common_offset[None, :]))
    moff = np.asarray(jnp.asarray(L.module_offset) + module_translation(L, th))
    out = {}
    for i, n in enumerate(names):
        out[f"crs.firstCounter{n}"] = ("vector<double>", _value_list(first[i]))
        if np.any(moff[i, :L.n_modules[i]] != 0) or f"crs.moduleOffsets{n}" in L.config:
            out[f"crs.moduleOffsets{n}"] = ("vector<double>", _value_list(moff[i, :L.n_modules[i]]))
    per_sector = [k for k in ("gap_small", "gap_large", "layer_offset") if np.any(np.asarray(getattr(th, k)) != 0)]
    if per_sector:
        if sector is None:
            raise ValueError(f"per-sector deltas {per_sector}: give the sector whose copy to edit")
        for key, base, d in (("crs.gapSmall", L.gap_small, th.gap_small), ("crs.gapLarge", L.gap_large, th.gap_large),
                             ("crs.layerOffset", L.layer_offset, th.layer_offset)):
            out[key] = ("double", repr(float(base + np.asarray(d)[sector])))
    return out


def set_decl(text, typ, key, value):
    """Replace the declaration (any type) of ``key`` in counters text, or append it."""
    line = f"{typ} {key} = {value};"
    text, n = re.subn(r"(?m)^[ \t]*[\w<> ]+?\s+%s\s*=[^;]*;" % re.escape(key), lambda m: line, text)
    if n > 1:
        raise KeyError(f"{key} declared {n} times in the counters text")
    return text if n else text + f"\n{line}\n"


def edited_text(text: str, L: BarLayout, theta: AlignParams, sector=None) -> str:
    """Counters text ``text`` (the file ``L`` was read from) with :func:`edits` applied."""
    for key, (typ, value) in edits(L, theta, sector).items():
        text = set_decl(text, typ, key, value)
    return text


def moved_geometry(L: BarLayout, theta: AlignParams) -> G.CRVGeometry:
    """The CRVGeometry (host, float64) of ``theta``: the sampled chain in a moved geometry. Centres from
    :func:`centres` (bit for bit the edited counters file's without rotations). With module rotations the geometry
    carries the rotated bar axes (``CRVGeometry.axes``, row k the world vector of local axis k), which the crossings
    and the bar-frame step coordinates use; ``halflen`` keeps the bars' own half lengths on their file axes. Without
    rotations ``axes`` is None (an axis-aligned geometry, as from the counters file)."""
    _x64()
    import jax
    with jax.default_device(jax.devices("cpu")[0]):
        c, axes = centres(L, theta)
    rotated = bool(np.any(np.asarray(theta.module_rotation) != 0))
    g = L.geom
    return G.CRVGeometry(list(g.sector_names), g.sector.copy(), g.module.copy(), g.layer.copy(), g.counter.copy(),
                         np.asarray(c, np.float64), g.halflen.copy(), g.local_to_world.copy(),
                         None if g.orient is None else g.orient.copy(),
                         np.asarray(axes, np.float64) if rotated else None)
