"""The below-plane world of a design that cuts the fixed shielding back (placement offset_ends "notch").

below.py's world (BelowWorld) and its replicas do not depend on the design. A notch design is the exception: its
placement cuts fixed shielding volumes back (envelope.cut_back) so a chain's low end has room, and a muon must not
scatter in shielding the design has removed. Placed.notch_cuts names each cut: (volume, depth mm, axis, sign, face),
the remaining volume being sign * x[axis] <= face (envelope.cut_faces on the stock envelope). The envelope's volume
names are Mu2eG4's (ExtShieldUpstreamBox_<i>, ExtShieldDownstreamBox_<i>), the names world.load gives the GDML's
pieces, so every piece of the volume is intersected with the same half-space (one more plane: exact for the convex
pieces, the triangulated extrusions included).

The replicas of a cut world start from the design-independent ones (below.build_replicas, cached): only the affected
muons whose transport can see the removed material are carried again, through the cut world, on their own random
stream; every other muon keeps its replicas, which no transport step could change (the material of every step along
their paths is the same in both worlds), so the result has the distribution of a full build in the cut world. A muon
"can see" the removed material when its straight line to the transport box exit (the affected test) or any of its
replica segments, extended by one transport step (the straight column a step looks up runs past a kink or a stop by
at most one step), meets it.

This module is separate from below.py so that below.py's cache keys (which hash its source) and every cache built
without cuts stay valid; the cut replicas have their own key: the base key, the cuts and this module.
"""
from __future__ import annotations

import hashlib
import os
import re

import numpy as np

from mu2efastsim import eloss, materials
from mu2efastsim import world as world_mod

from . import below as BL

LINE_PAD_MM = 200.0          # muons carried again: straight line within this of the removed material (deterministic)
TOUCH_PAD_MM = 1.0           # the removed region grown by this in the check of the kept replicas (rounding at faces)
NOTCH_STREAM = 0x4E4F5443    # random stream of the replicas carried again ("NOTC"), with the seed and the block
_EPS = 1e-9


def canonical(cuts):
    """The cuts as a sorted tuple of (volume, depth, axis, sign, face) with the lengths rounded to 1 um (the cache
    key and equality)."""
    out = []
    for c in cuts:
        if len(c) != 5:
            raise ValueError(f"below cut {c!r}: expected (volume, depth mm, axis, sign, face mm)")
        vol, depth, axis, sign, face = c
        if int(axis) not in (0, 1, 2) or int(sign) not in (-1, 1):
            raise ValueError(f"below cut {c!r}: axis 0..2 and sign +-1 expected")
        out.append((str(vol), round(float(depth), 6), int(axis), int(sign), round(float(face), 6)))
    return tuple(sorted(out))


def gdml_volume(volume):
    """The placed-volume name world.load gives a piece of an envelope volume: the same (envelope.py takes Mu2eG4's)."""
    return volume


def _has_volume(gdml_path, name):
    with open(gdml_path) as f:
        text = f.read()
    return re.search(r'<volume\s+name="%s(0x[0-9a-f]+)?"' % re.escape(name), text) is not None


def cut_pieces(pieces, names, cuts):
    """(kept, removed) of world.load pieces (material, planes [k, 4] n.x <= d, lo, hi) under the cuts, each a list of
    (index of the piece it comes from, piece): every piece of a cut volume intersected with sign * x[axis] <= face
    (kept; left out when nothing is left) and with its complement (removed: what the design took away). Raises when a
    volume has no piece here."""
    byname = {}
    for c in canonical(cuts):
        byname.setdefault(gdml_volume(c[0]), []).append(c)
    missing = sorted(set(byname) - set(names))
    if missing:
        raise ValueError(f"below cuts: no pieces of {missing} in the world")
    kept, removed = [], []
    for i, (q, nm) in enumerate(zip(pieces, names)):
        if nm not in byname:
            kept.append((i, q))
            continue
        mat, P, lo, hi = q[0], np.asarray(q[1], float), np.array(q[2], float), np.array(q[3], float)
        alive = True
        for _, _, axis, sign, face in byname[nm]:
            e = np.zeros(3)
            e[axis] = sign
            # removed part: the piece as it is so far, on the far side of the face
            rlo, rhi = lo.copy(), hi.copy()
            if sign > 0:
                rlo[axis] = max(rlo[axis], face)
            else:
                rhi[axis] = min(rhi[axis], -face)
            if alive and rhi[axis] > rlo[axis] + _EPS:
                removed.append((i, (mat, np.vstack([P, [*(-e), -face]]), rlo, rhi)))
            # kept part
            P = np.vstack([P, [*e, face]])
            if sign > 0:
                hi[axis] = min(hi[axis], face)
            else:
                lo[axis] = max(lo[axis], -face)
            alive = alive and hi[axis] > lo[axis] + _EPS
        if alive:
            kept.append((i, (mat, P, lo, hi)))
    return kept, removed


class CutWorld(BL.BelowWorld):
    """BelowWorld with fixed volumes cut back (canonical cuts); `removed` holds what the cuts took away (a
    world.PieceSet with a grid, None when the cuts remove nothing inside the box)."""

    def __init__(self, gdml_path, lo, hi, y_plane, cuts, tubes=False, cell=250.0, tube_skip=()):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.cuts = canonical(cuts)
        names = []
        pieces = world_mod.load(gdml_path, names=names)
        wanted = {gdml_volume(c[0]) for c in self.cuts}
        absent_gdml = sorted(nm for nm in wanted - set(names) if not _has_volume(gdml_path, nm))
        if absent_gdml:
            raise ValueError(f"below cuts: the GDML has no volume {absent_gdml}")
        unbuilt = sorted(wanted - set(names))
        if unbuilt:                               # in the GDML, but no box / xtru piece world.load can build
            raise ValueError(f"below cuts: no pieces of {unbuilt} (solids world.load does not build); not cut")
        low = [q[3][1] < lo[1] for q in pieces]   # as world.load's y_min: entirely below the box
        pieces = [q for q, b in zip(pieces, low) if not b]
        names = [nm for nm, b in zip(names, low) if not b]
        live = [c for c in self.cuts if gdml_volume(c[0]) in set(names)]   # the rest lie below the box
        # BelowWorld's selection on the uncut pieces: the cut world is that world less what the cuts remove
        base = [not nm.startswith(BL.CRV_PREFIX) and q[0] != "G4_POLYSTYRENE" and q[2][1] < y_plane
                and (q[3] > lo).all() and (q[2] < hi).all() for q, nm in zip(pieces, names)]
        kept, gone = cut_pieces(pieces, names, live)
        keep = [q for i, q in kept if base[i]]
        gone = [q for i, q in gone if base[i]]
        self.n_pieces = len(keep)
        self.pieces = world_mod.PieceSet(keep).build_grid(cell) if keep else None
        self.removed = world_mod.PieceSet(gone).build_grid(cell) if gone else None
        self.n_removed = len(gone)
        self.tubes = []
        if tubes:
            tn = []
            box_hi = hi.copy()
            box_hi[1] = min(box_hi[1], y_plane)
            tb = world_mod.load_tubes(gdml_path, bbox=(lo, box_hi), skip_names=tuple(tube_skip), names=tn)
            self.tubes = [t for t, nm in zip(tb, tn) if not nm.split("/")[-1].startswith(BL.CRV_PREFIX)
                          and t[0] != "G4_POLYSTYRENE"]
        mats = set(self.pieces.mats if self.pieces is not None else []) | {t[0] for t in self.tubes}
        self.mats = sorted(mats)
        self.material, self.substituted = BL.resolve_materials(gdml_path, self.mats)
        self.from_gdml = sorted(m for m in self.mats if m not in materials.BY_NAME and m not in self.substituted)
        self.x0 = {m: eloss.radiation_length_mm(v) for m, v in self.material.items()}
        self._range = {}


def _grown(ps, pad):
    """A copy of a world.PieceSet with every piece grown by pad (planes moved out, boxes grown)."""
    out = world_mod.PieceSet.__new__(world_mod.PieceSet)
    out.mats, out.mat = ps.mats, ps.mat
    out.lo, out.hi = ps.lo - pad, ps.hi + pad
    P = ps.P.copy()
    real = P[:, :, 3] < 1e29                                   # padding planes stay as they are
    P[:, :, 3] = np.where(real, P[:, :, 3] + pad, P[:, :, 3])
    out.P = P
    return out.build_grid(getattr(ps, "cell", 250.0))


def _meets(ps, o, d, t, chunk=100_000):
    """Lines o + s d, s in [0, t], that cross the pieces of ps."""
    out = np.zeros(len(o), bool)
    for a in range(0, len(o), chunk):
        sl = slice(a, a + chunk)
        col = ps.column(o[sl], d[sl], np.asarray(t, float)[sl])
        for v in col.values():
            out[sl] |= v > 0
    return out


def touched(world, rep, origin, direction, lo, hi, step):
    """(near, by_scatter): affected muons (sample positions, sorted) of the base replicas `rep` to carry again.
    near: the straight line to the exit of [lo, hi], extended by `step`, passes within LINE_PAD_MM of the material the
    cuts removed: a selection that does not depend on the replicas' random draws, so carrying them again is exact.
    by_scatter: the other affected muons whose replicas nevertheless see it (a segment extended by `step` meets it,
    grown by TOUCH_PAD_MM): their replicas cannot be kept; carried again unconditioned they bias the result by about
    their rate, which is reported (none expected with LINE_PAD_MM well above the scattering displacement)."""
    z = np.zeros(0, np.int64)
    if world.removed is None or not len(rep.aff):
        return z, z
    o, d = origin[rep.aff], direction[rep.aff]
    near = _meets(_grown(world.removed, LINE_PAD_MM), o, d, BL.exit_t(o, d, lo, hi) + step)
    hit = np.zeros(len(rep.aff), bool)
    if len(rep.seg_rep):
        sh = _meets(_grown(world.removed, TOUCH_PAD_MM), np.asarray(rep.start, float),
                    np.asarray(rep.direction, float), np.asarray(rep.length, float) + step)
        hit[np.unique(rep.seg_rep[sh] // rep.R)] = True
    return rep.aff[near], rep.aff[hit & ~near]


def merge(base, drop, new):
    """Replicas: base without the muons `drop`, with `new` (Replicas of the same sample, R) in their place; affected
    muons and segments in order, as build_replicas leaves them."""
    if new.R != base.R or new.n != base.n:
        raise ValueError("below cuts: replicas of different samples")
    R = base.R
    bm = base.aff[base.seg_rep // R]
    bk = ~np.isin(bm, drop)
    nm = new.aff[new.seg_rep // R] if len(new.seg_rep) else np.zeros(0, np.int64)
    aff = np.union1d(base.aff[~np.isin(base.aff, drop)], new.aff).astype(np.int64)
    mu = np.r_[bm[bk], nm]
    rr = np.r_[base.seg_rep[bk] % R, new.seg_rep % R]
    order = np.lexsort((np.arange(len(mu)), rr, mu))           # by muon, replica, then segment order
    seg_rep = (np.searchsorted(aff, mu) * R + rr)[order]

    def cat(a, b):
        return np.concatenate([np.asarray(a)[bk], np.asarray(b)])[order]
    return BL.Replicas(base.n, R, aff, seg_rep.astype(np.int64), cat(base.start, new.start),
                       cat(base.direction, new.direction), cat(base.length, new.length), cat(base.p, new.p),
                       cat(base.offset, new.offset))


def base_digest(rep):
    """sha256 of the replicas the touched test reads (affected muons and segments): a delta is merged only into the
    replicas it was computed against."""
    h = hashlib.sha256(f"{rep.n} {rep.R}".encode())
    for a in (rep.aff, rep.seg_rep, rep.start, rep.direction, rep.length):
        a = np.ascontiguousarray(np.asarray(a))
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def cut_key(base_key, cuts, base=None):
    h = hashlib.sha256(b"below-cuts-v2")
    h.update(base_key.encode())
    if base is not None:
        h.update(base_digest(base).encode())
    h.update(repr(canonical(cuts)).encode())
    h.update(repr((LINE_PAD_MM, TOUCH_PAD_MM, NOTCH_STREAM, BL.BUILD_BLOCK)).encode())
    with open(os.path.abspath(__file__), "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:32]


def build_cut_replicas(muons, cfg, dg, cuts, cache_dir=None, log=None, base=None):
    """Replicas of the muons in the below-plane world with the cuts applied (mode "replicas"): the design-independent
    replicas (`base`, else below.build_replicas with the same cache), the muons the cuts can change carried again
    through the cut world (CutWorld; affected test in it, their own random stream); with cache_dir the delta (the
    touched muons and their new replicas, merged into the base on load) loaded from / saved to below_cut_<key>.npz
    there. Returns (Replicas, info dict). No cuts: the base replicas."""
    cuts = canonical(cuts)
    if cfg.mode != "replicas":
        raise NotImplementedError(f"below cuts in mode {cfg.mode!r}: only mode 'replicas' cuts the world")
    if base is None:
        base = BL.build_replicas(muons, cfg, dg, cache_dir, log)
    if not cuts:
        return base, dict(cuts=[], touched=0, recomputed=0, dropped=0, by_scatter=0)
    path = None
    if cache_dir:
        path = os.path.join(cache_dir, f"below_cut_{cut_key(BL.replicas_key(muons, cfg, dg), cuts, base)}.npz")
    o = np.asarray(muons["origin"], np.float64)
    d = np.asarray(muons["direction"], np.float64)
    p = np.asarray(muons["p"], np.float64)
    blo, bhi = BL.bars_box(dg, cfg.margin_mm)
    y_plane = float(o[:, 1].max()) + 1.0 if len(o) else 0.0
    lo, hi = BL.bars_box(dg, cfg.crv_pad_mm)
    if path and os.path.exists(path):                 # the delta: the touched muons and their new replicas
        z = np.load(path)
        tm = z["touched"]
        new = BL.Replicas(len(p), int(z["R"]), z["aff"], z["seg_rep"], z["start"], z["direction"], z["length"],
                          z["p"], z["offset"])
        return merge(base, tm, new), _info(cuts, tm, new.aff, int(z["by_scatter"]))
    bw = CutWorld(cfg.gdml, blo, bhi, y_plane, cuts, tubes=cfg.tubes, tube_skip=cfg.tube_skip)
    near, scat = touched(bw, base, o, d, lo, hi, cfg.step_mm)
    tm = np.union1d(near, scat).astype(np.int64)
    backend = BL.replica_backend(cfg.backend, cfg.tubes)
    st = BL.device_transport(bw, lo, hi, cfg.step_mm) if backend == "jax" and bw.pieces is not None and len(tm) \
        else None
    if not len(tm) or cfg.affect == "all":
        aff = tm
    elif st is not None:
        aff = tm[BL.device_affected(st, o[tm], d[tm], p[tm], lo, hi, cfg.f_min, cfg.sy_min_mm)]
    else:
        aff = tm[BL.affected(bw, o[tm], d[tm], p[tm], lo, hi, cfg.f_min, cfg.sy_min_mm)]
    R = int(base.R)
    parts, used = [], 0
    for i, a in enumerate(range(0, len(aff), BL.BUILD_BLOCK)):
        ka = aff[a:a + BL.BUILD_BLOCK]
        ro, rd, rp = np.repeat(o[ka], R, 0), np.repeat(d[ka], R, 0), np.repeat(p[ka], R)
        if st is not None:
            seg, _, _, _ = st.run(ro, rd, rp, cfg.seed ^ NOTCH_STREAM, first_batch=used)
            used += st.n_batches(len(rp))
        else:
            rng = np.random.default_rng([cfg.seed, NOTCH_STREAM, i])
            seg, _, _, _ = BL.transport_replicas(rng, bw, ro, rd, rp, lo, hi, step=cfg.step_mm)
        parts.append((seg[0] + a * R,) + tuple(seg[1:]))
    seg = tuple(np.concatenate([q[j] for q in parts]) for j in range(6)) if parts else \
        (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0))
    new = BL.Replicas(len(p), R, aff.astype(np.int64), *seg)
    rep = merge(base, tm, new)
    info = _info(cuts, tm, aff, len(scat))
    if log:
        log(f"below cuts {[c[0] for c in cuts]}: {bw.n_removed} pieces cut, {len(tm)} of {len(base.aff)} affected "
            f"muons near the removed material ({len(scat)} only by scattering), {len(aff)} carried again, "
            f"{len(tm) - len(aff)} now unaffected")
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, touched=tm, by_scatter=len(scat), R=R, aff=new.aff, seg_rep=new.seg_rep, start=new.start, direction=new.direction,
                 length=new.length, p=new.p, offset=new.offset)
        os.replace(tmp, path)
    return rep, info


def _info(cuts, tm, aff, by_scatter=0):
    return dict(cuts=[list(c) for c in cuts], touched=int(len(tm)), recomputed=int(len(aff)),
                dropped=int(len(tm) - len(aff)), by_scatter=int(by_scatter))
