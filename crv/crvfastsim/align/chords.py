"""Chords of measured lines through the moved CRV bars (the Mu2e layer of ``hepsimkernels.boxchord_jax``).

Per line and candidate bar: the exact chord of the line through the bar of geometry ``theta`` (``align.bars``), its
entry and exit points in the bar frame (thickness, width, length), the chord length, the position along the bar and
the distances to both readout ends, and the entry and exit times of a muon on the line. The generic algebra (slab
chords through oriented boxes, candidates within a margin) is ``hepsimkernels.boxchord_jax``; this module supplies the
CRV bars, the candidate margin and the precision handling.

Candidates. :func:`plan` chooses, once and on the host, the bars each line may cross: those whose bounding box,
widened by ``margin`` mm, the line crosses in the file's geometry. Every geometry whose bars, and line offsets that
move the lines, together move by at most the margin (:func:`covers` checks it) is then traced over that fixed set, so
the chord functions have
static shapes and no discrete choice depends on ``theta``. A candidate the line does not cross has zero length and
zero derivatives.

Precision. A :class:`LinePlan` holds the line points relative to each candidate's nominal centre (float64 on the host),
so the device computes in float32 or float64 with sub-micron precision. Optional traced offsets ``dp`` [L, 3] and
``du`` [L, 3] move the lines (profiled line parameters, track-response draws); line positions are then
``p + dp + lam (u + du)``.

Times. A muon moves along +u at beta c and is at the line point ``p`` at time ``t0``: the entry (smaller ``lam``) is the
earlier end.

Kinks (as ``boxchord_jax``): a chord's length and end points are piecewise linear in theta and in the line; they kink
where the line passes an edge of the bar or switches the face it enters or leaves by, and the length goes to zero at
grazing incidence. A line that leaves a bar through an end face (along the length) has a readout distance of zero on
that side.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import bars as B

C_MM_NS = 299.792458


class LinePlan(NamedTuple):
    """The fixed structure of a set of lines (host, NumPy): ``cand`` [L, K] candidate bars (0 where not valid),
    ``valid`` [L, K], ``rel`` [L, K, 3] line point minus the candidate's nominal centre (float64), ``u`` [L, 3] line
    directions, ``margin`` (mm) the displacement the plan covers."""
    cand: np.ndarray
    valid: np.ndarray
    rel: np.ndarray
    u: np.ndarray
    margin: float


class Chords(NamedTuple):
    """Per (line, candidate) [L, K]: ``length`` (mm), ``hit``, ``local_in`` / ``local_out`` [L, K, 3] entry and exit
    points in the bar frame (thickness, width, length; mm), ``lam_in`` / ``lam_out`` line parameters, ``face_in`` /
    ``face_out`` (2 k + side, ``boxchord_jax``), ``along`` the chord midpoint along the bar (mm from the bar centre),
    ``dist_minus`` / ``dist_plus`` its distances to the bar ends at -half_length and +half_length (the readout ends of
    SiPMs 0, 2 and 1, 3 in the table frame of ``response.photons``)."""
    length: object
    hit: object
    local_in: object
    local_out: object
    lam_in: object
    lam_out: object
    face_in: object
    face_out: object
    along: object
    dist_minus: object
    dist_plus: object


def plan(L: B.BarLayout, p, u, margin=10.0, capacity=48, chunk=4096) -> LinePlan:
    """:class:`LinePlan` of lines through points ``p`` [L, 3] with directions ``u`` [L, 3] (Mu2e frame, mm): the bars
    whose bounding box in the file's geometry, widened by ``margin``, each line crosses, at most ``capacity`` per line
    (raises if a line has more: the capacity is a resource limit, never a cut)."""
    import jax
    import jax.numpy as jnp
    from hepsimkernels import boxchord_jax as BC
    p, u = np.asarray(p, np.float64), np.asarray(u, np.float64)
    g = L.geom
    e = np.eye(3)[g.local_to_world]
    lo, hi = BC.aabb(jnp.asarray(g.center), jnp.asarray(e), jnp.asarray(L.half_local), float(margin))
    fn = jax.jit(lambda a, b: BC.candidates(a, b, lo, hi, capacity))
    cand, valid = [], []
    for i in range(0, len(p), chunk):
        c = fn(jnp.asarray(p[i:i + chunk]), jnp.asarray(u[i:i + chunk]))
        if bool(np.any(np.asarray(c.overflow))):
            n = int(np.asarray(c.count).max())
            raise ValueError(f"a line has {n} candidate bars, above the capacity {capacity}: raise it")
        cand.append(np.asarray(c.box))
        valid.append(np.asarray(c.valid))
    cand = np.concatenate(cand) if cand else np.zeros((0, min(capacity, g.nbars)), np.int64)
    valid = np.concatenate(valid) if valid else np.zeros(cand.shape, bool)
    rel = p[:, None, :] - g.center[cand]
    return LinePlan(cand, valid, rel, u, float(margin))


def covers(L: B.BarLayout, pl: LinePlan, b: B.Bars, dp=None, du=None, pad=0.0) -> bool:
    """Whether the candidate set is complete in geometry ``b`` with the lines moved by ``dp``, ``du`` (optional, as in
    :func:`chords`): the largest bar displacement plus the largest line displacement where any bar lies (``|dp| +
    |du|`` times the distance from the line point to the farthest corner of any bar) is at most the plan's margin less
    ``pad`` (a response whose chords run through bars grown by ``pad``, as the soft membership's). Conservative: a
    sufficient condition."""
    move = float(np.max(np.asarray(B.max_displacement(L, b)), initial=0.0))
    if dp is not None or du is not None:
        g = L.geom
        mid = g.center.mean(0)
        p = pl.rel[:, 0] + g.center[pl.cand[:, 0]]                       # the line points (rel holds p - centre)
        extent = np.max(np.linalg.norm(g.center - mid, axis=-1) + np.linalg.norm(L.half_local, axis=-1))
        reach = np.linalg.norm(p - mid, axis=-1) + extent                # [L], >= distance to any bar corner
        line = np.zeros(len(pl.u))
        if dp is not None:
            line = line + np.linalg.norm(np.broadcast_to(np.asarray(dp, np.float64), (len(pl.u), 3)), axis=-1)
        if du is not None:
            line = line + np.linalg.norm(np.broadcast_to(np.asarray(du, np.float64), (len(pl.u), 3)), axis=-1) * reach
        move += float(np.max(line, initial=0.0))
    return move + pad <= pl.margin


def chords(pl: LinePlan, b: B.Bars, dp=None, du=None) -> Chords:
    """:class:`Chords` of the plan's lines (moved by ``dp``, ``du`` if given) through the bars ``b`` (``bars.bars``),
    in ``b``'s dtype. JAX; trace ``b`` (or the theta behind it), ``dp`` and ``du``."""
    import jax.numpy as jnp
    from hepsimkernels import boxchord_jax as BC
    dt = b.delta.dtype
    o = jnp.asarray(pl.rel, dt)
    u = jnp.asarray(pl.u, dt)
    if dp is not None:
        o = o + jnp.asarray(dp, dt)[:, None, :]
    if du is not None:
        u = u + jnp.asarray(du, dt)
    cand = jnp.asarray(pl.cand)
    half = b.half[cand]
    c = BC.box_chords(o, u[:, None, :], b.delta[cand], b.axes[cand], half)
    valid = jnp.asarray(pl.valid)
    hit = c.hit & valid
    z = lambda x: jnp.where(hit.reshape(hit.shape + (1,) * (x.ndim - hit.ndim)), x, 0)   # noqa: E731
    local_in, local_out = z(c.local_in), z(c.local_out)
    along = jnp.where(hit, 0.5 * (local_in[..., 2] + local_out[..., 2]), 0.0)
    hl = half[..., 2]
    return Chords(z(c.length), hit, local_in, local_out, z(c.lam_in), z(c.lam_out),
                  jnp.where(hit, c.face_in, -1), jnp.where(hit, c.face_out, -1), along,
                  jnp.where(hit, hl + along, 0.0), jnp.where(hit, hl - along, 0.0))


def times(pl: LinePlan, ch: Chords, t0, beta, du=None):
    """(t_in, t_out) [L, K] of a muon at the line point at time ``t0`` [L] moving along +u at ``beta`` [L] x c. Times
    are returned relative to ``t0`` when it is None."""
    import jax.numpy as jnp
    dt = ch.length.dtype
    u = jnp.asarray(pl.u, dt) if du is None else jnp.asarray(pl.u, dt) + jnp.asarray(du, dt)
    speed = jnp.asarray(beta, dt) * C_MM_NS / jnp.sqrt(jnp.sum(u * u, -1))           # line parameter per ns
    base = 0.0 if t0 is None else jnp.asarray(t0)[:, None]
    return base + ch.lam_in / speed[:, None], base + ch.lam_out / speed[:, None]


def world_points(L: B.BarLayout, pl: LinePlan, ch: Chords):
    """Host (NumPy, float64): entry and exit points [L, K, 3] in the Mu2e frame (line point + lam u, nominal-centre
    relative positions added back)."""
    g = L.geom
    rel = pl.rel + np.asarray(ch.lam_in, np.float64)[..., None] * pl.u[:, None, :]
    rel_out = pl.rel + np.asarray(ch.lam_out, np.float64)[..., None] * pl.u[:, None, :]
    c = g.center[pl.cand]
    return c + rel, c + rel_out
