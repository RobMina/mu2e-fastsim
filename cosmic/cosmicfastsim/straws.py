"""Tracker straws for stage C: exact coaxial cylinders, not convex pieces.

The tracker has 20,736 straws, each a gas tube with coaxial daughters (the Mylar wall with its metal layers, the
tungsten wire with its plating). As n-gon pieces they would be ~1e6 pieces; here a straw is its axis segment (centre,
direction, half length) and the layer radii, read from the GDML, and a chord's path per layer is exact (cylinder
intersections clipped to the straw's length).

Straws are grouped by their mother placement (a panel): the straws of a panel are parallel, so each has a constant
coordinate u across the panel (along `udir`, perpendicular to the axis), and a chord can only touch the straws with
u within its own u range +- the outer radius. Per panel the straws are sorted by u, and the device looks at a window
of K straws from the first that can touch (K: the most straws in any u range of reach + 2 r, so a chord no longer
than reach is complete).

* `Straws.from_gdml(gdml, root)`: the placements of the logical volumes named `root` (no pointer suffix, no copy
  index), their layers (`layers`) and panels; `locate_layer(x)` and `layer_columns(x0, x1)` (NumPy, every panel);
* `DeviceStraws(straws, origin, cell, shape, reach)`: the JAX twin with the panels that can be reached per cell of a
  uniform grid (the level-0 grid of DeviceDSGeometry), in the dtype of the positions.

In float32 a chord that grazes a straw (near the tangent of a layer) moves its path in that layer by about
sqrt(2 r ulp(x)): ~0.03 mm at 500 mm from the origin, ~0.1 mm at the tracker's 1e4 mm; float64 is exact.

Units: mm.
"""
from dataclasses import dataclass
import re
import xml.etree.ElementTree as ET

import numpy as np

from hepsimkernels import world as WD

STRAW_ROOT = "TrackerStrawGas"
_COPY = re.compile(r"(_[0-9]+)+$")


def _leaf(name):
    return _COPY.sub("", WD._strip(name))


def layers(lv, vols, solids):
    """(keys, radii) of a straw: the logical volume `lv` (a full tube) and its coaxial full-tube daughters of the same
    length, at any depth, as layers inside out: keys[i] 'volume|material' fills radii[i] < r < radii[i + 1]
    (radii[0] = 0; the deepest volume at a radius wins, as Geant4 navigates)."""
    tubes = []

    def walk(name, depth):
        v = vols[name]
        s = solids[v.find("solidref").get("ref")]
        if s.tag != "tube" or float(s.get("deltaphi", 360)) * (np.pi / 180 if s.get("aunit", "deg") == "deg"
                                                                 else 1.0) < 2 * np.pi - 1e-9:
            raise ValueError(f"straw volume {name}: {s.tag} is not a full tube")
        tubes.append((depth, float(s.get("rmin", 0)), float(s.get("rmax")), float(s.get("z")),
                      f"{_leaf(name)}|{WD._strip(v.find('materialref').get('ref'))}"))
        for pv in v.findall("physvol"):
            q, r = pv.find("position"), pv.find("rotation")
            off = 0.0 if q is None else max(abs(float(q.get(a, 0))) for a in "xyz")
            rot = 0.0 if r is None else max(abs(float(r.get(a, 0))) for a in "xyz")
            if off > 1e-9 or rot > 1e-9:
                raise ValueError(f"straw daughter of {name} is not coaxial")
            walk(pv.find("volumeref").get("ref"), depth + 1)

    walk(lv, 0)
    if any(abs(t[3] - tubes[0][3]) > 1e-6 for t in tubes) or tubes[0][1] != 0:
        raise ValueError(f"straw {lv}: daughters of another length, or a hollow outer tube")
    edges = np.unique([0.0] + [t[1] for t in tubes] + [t[2] for t in tubes])
    keys, radii = [], [0.0]
    for a, b in zip(edges[:-1], edges[1:]):
        m = 0.5 * (a + b)
        k = max((t for t in tubes if t[1] < m < t[2]), key=lambda t: t[0])[4]
        if keys and keys[-1] == k:
            radii[-1] = b
        else:
            keys.append(k)
            radii.append(b)
    return keys, np.array(radii)


def chord_layers(x0, x1, c, a, h, radii, xp=np):
    """[..., Ly] path length per layer along chords x0 -> x1 [..., 3] through straws of centre c [..., 3], unit axis
    a [..., 3], half length h [...] and layer radii [Ly + 1] (broadcast)."""
    d = x1 - x0
    L = xp.sqrt(xp.sum(d * d, -1))
    w = x0 - c
    ad, aw = xp.sum(d * a, -1), xp.sum(w * a, -1)
    dp, wp = d - ad[..., None] * a, w - aw[..., None] * a
    A, B, C0 = xp.sum(dp * dp, -1), xp.sum(wp * dp, -1), xp.sum(wp * wp, -1)
    # along the axis: aw + t ad in [-h, h]
    par_ax = xp.abs(ad) <= 1e-12 * xp.maximum(L, 1e-30)
    ads = xp.where(par_ax, 1.0, ad)
    ta, tb = (-h - aw) / ads, (h - aw) / ads
    lo = xp.where(par_ax, xp.where(xp.abs(aw) <= h, 0.0, 1.0), xp.maximum(xp.minimum(ta, tb), 0.0))
    hi = xp.where(par_ax, xp.where(xp.abs(aw) <= h, 1.0, 0.0), xp.minimum(xp.maximum(ta, tb), 1.0))
    par = A <= 1e-24 * xp.maximum(L * L, 1e-30)                 # chord along the axis: inside one radius or not
    As = xp.where(par, 1.0, A)
    tc = -B / As
    R2 = radii[1:] ** 2
    D = B[..., None] ** 2 - A[..., None] * (C0[..., None] - R2)
    hw = xp.sqrt(xp.maximum(D, 0.0)) / As[..., None]
    s0 = xp.maximum(lo[..., None], tc[..., None] - hw)
    s1 = xp.minimum(hi[..., None], tc[..., None] + hw)
    inside = xp.where(par[..., None], C0[..., None] < R2, D > 0)
    s0 = xp.where(par[..., None], lo[..., None], s0)
    s1 = xp.where(par[..., None], hi[..., None], s1)
    cum = xp.where(inside, xp.maximum(s1 - s0, 0.0), 0.0) * L[..., None]          # [..., Ly] within radius j + 1
    prev = xp.concatenate([xp.zeros_like(cum[..., :1]), cum[..., :-1]], -1)
    return xp.maximum(cum - prev, 0.0)


@dataclass
class Straws:
    """Straws by panel, padded: centre [P, S, 3], half [P, S] (0: padding), u [P, S] sorted (inf: padding),
    axis / udir [P, 3], count [P]; keys [Ly] and radii [Ly + 1] of the layers (one design)."""
    keys: list
    radii: np.ndarray
    centre: np.ndarray
    half: np.ndarray
    u: np.ndarray
    axis: np.ndarray
    udir: np.ndarray
    count: np.ndarray

    @classmethod
    def from_gdml(cls, gdml_path, root=STRAW_ROOT, mothers=None, bbox=None):
        """The placements of logical volumes named `root` (inside `mothers` when given, with centre in bbox), grouped
        by their mother placement."""
        groot = ET.parse(gdml_path).getroot()
        vols = {v.get("name"): v for v in groot.find("structure").findall("volume")}
        solids = {x.get("name"): x for x in groot.find("solids")}
        want = None if mothers is None else ({mothers} if isinstance(mothers, str) else set(mothers))
        found, design = {}, {}
        counter = [0]

        def walk(lv, R, t, inside, pid):
            for pv in vols[lv].findall("physvol"):
                child = pv.find("volumeref").get("ref")
                n = _leaf(child)
                q = pv.find("position")
                pos = np.array([float(q.get(k, 0)) for k in "xyz"]) if q is not None else np.zeros(3)
                R2, t2 = R @ WD._rot(pv.find("rotation")), R @ pos + t
                ins = inside or (want is not None and n in want)
                if n == root:
                    if ins and (bbox is None or (np.all(t2 >= bbox[0]) and np.all(t2 <= bbox[1]))):
                        if child not in design:
                            design[child] = layers(child, vols, solids)
                        hz = 0.5 * float(solids[vols[child].find("solidref").get("ref")].get("z"))
                        found.setdefault(pid, []).append((t2, R2[:, 2], hz, child))
                    continue
                counter[0] += 1
                walk(child, R2, t2, ins, counter[0])

        walk(groot.find("setup/world").get("ref"), np.eye(3), np.zeros(3), want is None, 0)
        if not found:
            raise ValueError(f"no {root} placements in {gdml_path}")
        keys, radii = next(iter(design.values()))
        for k2, r2 in design.values():
            if k2 != keys or r2.shape != radii.shape or np.max(np.abs(r2 - radii)) > 1e-9:
                raise ValueError("straws of more than one layer design")
        P, S = len(found), max(len(v) for v in found.values())
        centre, half = np.zeros((P, S, 3)), np.zeros((P, S))
        u, axis, udir = np.full((P, S), np.inf), np.zeros((P, 3)), np.zeros((P, 3))
        count = np.zeros(P, np.int64)
        for i, rows in enumerate(found.values()):
            c = np.array([r[0] for r in rows])
            ax = np.array([r[1] for r in rows])
            a = ax[0] / np.linalg.norm(ax[0])
            if np.any(np.abs(ax @ a) < 1 - 1e-9):
                raise ValueError("straws of one panel are not parallel")
            e = c - c.mean(0)
            e = e - np.outer(e @ a, a)
            if len(c) > 1 and np.linalg.norm(e) > 0:
                ud = np.linalg.svd(e, full_matrices=False)[2][0]
            else:
                ud = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
            ud = ud - (ud @ a) * a
            ud /= np.linalg.norm(ud)
            uu = c @ ud
            o = np.argsort(uu, kind="stable")
            m = len(rows)
            centre[i, :m], half[i, :m], u[i, :m] = c[o], np.array([r[2] for r in rows])[o], uu[o]
            centre[i, m:] = c[o][-1]
            axis[i], udir[i], count[i] = a, ud, m
        return cls(keys, radii, centre, half, u, axis, udir, count)

    @property
    def n_straws(self):
        return int(self.count.sum())

    @property
    def rmax(self):
        return float(self.radii[-1])

    def box(self):
        """(lo, hi) [P, 3] of each panel's straws (outer radius included)."""
        ok = self.half > 0
        ends = [self.centre + s * self.half[..., None] * self.axis[:, None] for s in (-1, 1)]
        lo = np.where(ok[..., None], np.minimum(*ends), np.inf).min(1) - self.rmax
        hi = np.where(ok[..., None], np.maximum(*ends), -np.inf).max(1) + self.rmax
        return lo, hi

    def window(self, width):
        """The most straws of one panel with u in a range of `width`."""
        k = 1
        for p in range(len(self.count)):
            uu = self.u[p, :self.count[p]]
            k = max(k, int((np.searchsorted(uu, uu + width, side="right") - np.arange(uu.size)).max()))
        return k

    def locate_layer(self, x):
        """[n] layer + 1 of each point x [n, 3] in a straw (0: in none)."""
        x = np.atleast_2d(np.asarray(x, float))
        out = np.zeros(len(x), np.int64)
        lo, hi = self.box()
        for p in range(len(self.count)):
            rows = np.flatnonzero(np.all((x >= lo[p]) & (x <= hi[p]), 1))
            if rows.size == 0:
                continue
            m = self.count[p]
            w = x[rows, None] - self.centre[p, None, :m]
            s = w @ self.axis[p]
            rho = np.linalg.norm(w - s[..., None] * self.axis[p], axis=-1)
            ins = (np.abs(s) <= self.half[p, :m]) & (rho < self.rmax)
            hit = ins.any(1)
            j = np.argmax(ins, 1)
            lay = np.searchsorted(self.radii, rho[np.arange(rows.size), j], side="right")
            out[rows[hit]] = lay[hit]
        return out

    def layer_columns(self, x0, x1):
        """[n, Ly] path per layer along the chords x0 -> x1 [n, 3] (every straw of every panel the chord's box
        meets)."""
        x0, x1 = np.atleast_2d(np.asarray(x0, float)), np.atleast_2d(np.asarray(x1, float))
        out = np.zeros((len(x0), len(self.keys)))
        lo, hi = self.box()
        blo, bhi = np.minimum(x0, x1), np.maximum(x0, x1)
        for p in range(len(self.count)):
            rows = np.flatnonzero(np.all((bhi >= lo[p]) & (blo <= hi[p]), 1))
            if rows.size == 0:
                continue
            m = self.count[p]
            out[rows] += chord_layers(x0[rows, None], x1[rows, None], self.centre[p, None, :m], self.axis[p],
                                      self.half[p, None, :m], self.radii).sum(1)
        return out


def panel_candidates(st, origin, cell, shape, reach):
    """[ncell, Pc] panels (-1: padding) per cell of the grid (origin, cell, shape) whose straws a chord of at most
    `reach` from a point of the cell can touch: the cell's cube grown by reach meets a straw's box in the panel frame
    (axis, udir, normal; a separating-axis test on those three axes)."""
    shape = np.asarray(shape)
    origin = np.asarray(origin, float)
    H = 0.5 * cell + reach
    lo, hi = st.box()
    per_cell = {}
    for p in range(len(st.count)):
        a = np.floor((lo[p] - H - origin) / cell).astype(int).clip(0, shape - 1)
        b = np.floor((hi[p] + H - origin) / cell).astype(int).clip(0, shape - 1)
        ijk = np.stack(np.meshgrid(*[np.arange(a[q], b[q] + 1) for q in range(3)], indexing="ij"), -1).reshape(-1, 3)
        cen = origin + (ijk + 0.5) * cell
        ax, ud = st.axis[p], st.udir[p]
        m = st.count[p]
        c = st.centre[p, :m]
        ok = np.ones((len(cen), m), bool)
        r = np.full(m, st.rmax)
        for e, ext in ((ax, st.half[p, :m] + st.rmax), (ud, r), (np.cross(ax, ud), r)):
            ok &= np.abs(cen @ e[:, None] - (c @ e)[None]) <= ext[None] + H * np.abs(e).sum() + 1e-6
        for f in np.ravel_multi_index(tuple(ijk[ok.any(1)].T), tuple(shape)):
            per_cell.setdefault(int(f), []).append(p)
    Pc = max([len(v) for v in per_cell.values()] + [1])
    cand = np.full((int(np.prod(shape)), Pc), -1, np.int64)
    for f, ps in per_cell.items():
        cand[f, :len(ps)] = ps
    return cand


class DeviceStraws:
    """JAX twin of Straws: per cell of the grid (origin, cell, shape) the panels a chord of at most `reach` from the
    cell can touch (padded to the most, Pc), and per panel a window of K straws by u. `locate_layer(x)`,
    `layer_columns(x0, x1)` compute in the dtype of x."""

    def __init__(self, straws, origin, cell, shape, reach, dtype=None):
        import jax.numpy as jnp
        st = straws
        self.straws, self.reach = st, float(reach)
        dt = jnp.float64 if dtype is None else dtype
        shape = np.asarray(shape)
        cand = panel_candidates(st, origin, cell, shape, reach)
        Pc = cand.shape[1]
        self.Pc, self.K = Pc, st.window(reach + 2 * st.rmax)
        self.origin = jnp.asarray(origin, dt)
        self.cell, self.shape = float(cell), jnp.asarray(shape)
        self.cand = jnp.asarray(cand)
        self.centre = jnp.asarray(st.centre, dt)
        self.half = jnp.asarray(st.half, dt)
        self.u = jnp.asarray(np.where(np.isfinite(st.u), st.u, 1e30), dt)
        self.axis = jnp.asarray(st.axis, dt)
        self.udir = jnp.asarray(st.udir, dt)
        self.count = jnp.asarray(st.count)
        self.radii = jnp.asarray(st.radii, dt)
        self.rmax = st.rmax
        self.n_layers = len(st.keys)

    def _panels(self, x):
        """Candidate panels [n, Pc] of x's cell and their validity."""
        import jax.numpy as jnp
        ijk = jnp.floor((x - self.origin.astype(x.dtype)) / self.cell).astype(jnp.int32)
        ok = jnp.all((ijk >= 0) & (ijk < self.shape), axis=-1)
        ijk = jnp.clip(ijk, 0, self.shape - 1)
        pan = self.cand[(ijk[..., 0] * self.shape[1] + ijk[..., 1]) * self.shape[2] + ijk[..., 2]]
        return jnp.maximum(pan, 0), ok[:, None] & (pan >= 0)

    def _window(self, pan, pv, umin):
        """Straw indices [n, Pc, K] of the panels pan [n, Pc] from the first with u >= umin [n, Pc], and validity."""
        import jax.numpy as jnp
        start = jnp.sum(self.u.astype(umin.dtype)[pan] < umin[..., None], -1)
        k = start[..., None] + jnp.arange(self.K)
        valid = pv[..., None] & (k < self.count[pan][..., None])
        return jnp.minimum(k, self.u.shape[1] - 1), valid

    def layer_columns(self, x0, x1):
        """[n, Ly] path per layer along the chords x0 -> x1 [n, 3], no longer than reach (candidates of x0's cell)."""
        import jax.numpy as jnp
        dt = x0.dtype
        pan, pv = self._panels(x0)
        ud = self.udir.astype(dt)[pan]
        u0, u1 = jnp.einsum("npj,nj->np", ud, x0), jnp.einsum("npj,nj->np", ud, x1)
        k, valid = self._window(pan, pv, jnp.minimum(u0, u1) - self.rmax)
        c = self.centre.astype(dt)[pan[..., None], k]                      # [n, Pc, K, 3]
        h = jnp.where(valid, self.half.astype(dt)[pan[..., None], k], 0.0)
        a = self.axis.astype(dt)[pan][:, :, None, :]
        lay = chord_layers(x0[:, None, None], x1[:, None, None], c, a, h, self.radii.astype(dt), jnp)
        return jnp.sum(jnp.where(valid[..., None], lay, 0.0), axis=(1, 2))

    def locate_layer(self, x):
        """[n] layer + 1 of each point x [n, 3] in a straw (0: in none)."""
        import jax.numpy as jnp
        dt = x.dtype
        pan, pv = self._panels(x)
        ux = jnp.einsum("npj,nj->np", self.udir.astype(dt)[pan], x)
        k, valid = self._window(pan, pv, ux - self.rmax)
        w = x[:, None, None] - self.centre.astype(dt)[pan[..., None], k]
        a = self.axis.astype(dt)[pan][:, :, None, :]
        s = jnp.sum(w * a, -1)
        rho = jnp.sqrt(jnp.sum((w - s[..., None] * a) ** 2, -1))
        ins = valid & (jnp.abs(s) <= self.half.astype(dt)[pan[..., None], k]) & (rho < self.rmax)
        lay = jnp.searchsorted(self.radii.astype(dt), rho, side="right", method="compare_all")   # no loop
        return jnp.max(jnp.where(ins, lay, 0), axis=(1, 2))
