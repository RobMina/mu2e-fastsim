"""Helix seeds on the device, one per time cluster, with the HelixFilter quantities defined as the stock finder does.

The fit is not a port of RobustHelixFinder's search (triplets, median circle fit, phi-z histograms); it is a compact
fit chosen for the device:
- circle: weighted algebraic fit, then geometric Gauss-Newton steps, with hit selection as RobustHelixFinder's final
  XY pass: at most one hit per plane face, the one with the smallest radial pull, pull <= MaxRPull,
  |dr| <= MaxRadiusDiff, radial error from the wire and transverse resolutions;
- phi-z: a scan of signed lambda (|lambda| from fitFZMinLambda up to fitFZMaxLambda in fitFZStepLambda, or in LSTEP
  times it: approximation helix_lstep) maximising the
  phase coherence of phi - z/lambda, 2-pi unwrapping, a weighted line fit, then RobustHelixFinder's final ZPhi pass:
  per face the hit with the smallest chisq (wire and transverse residuals to the helix at the hit z, including the
  Central{Radial,Perp}Resolution terms), chisq <= MaxChisquared.
Helix quantities then follow HelixFilter / HelixTool: momentum = 0.3 sqrt(R^2 + lambda^2), pT = 0.3 R,
d0 = rcent - R, chi2dXY and chi2dZPhi as the per-face means, nStrawHits over the selected hits, nLoops from the
first and last selected z, and the hit ratio against the faces the helix crosses inside the tracker envelope.
Both helicities are fitted and the better one (more straw hits, then lower chi2dZPhi) is kept.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from .indexing import nonzero1

F32, F64 = jnp.float32, jnp.float64
LSTEP = 1                     # helix_lstep (approx.py): the phi-z scan steps lambda by LSTEP x fitFZStepLambda
NFACES = 72                   # StrawId::_ntotalfaces
TRACKER_RIN, TRACKER_ROUT = 377.0, 810.0   # inner tracker envelope (tracker_v7 / detailed support model)
MM2MEV = 0.3                  # HelixFilter's mm -> MeV/c (1 T)
BIG = 1e9


def settings(m):
    f = m["HelixFitter"]
    return {"maxrpull": float(m["MaxRPull"]), "maxdr": float(m["MaxRadiusDiff"]), "maxchisq": float(m["MaxChisquared"]),
            "cradres": float(m["CentralRadialResolution"]), "cperpres": float(m["CentralPerpResolution"]),
            "minnsh": int(m["MinNStrawHits"]), "lmin": float(f["fitFZMinLambda"]), "lmax": float(f["fitFZMaxLambda"]),
            "lstep": float(f["fitFZStepLambda"]), "minR": float(f["minR"]), "maxR": float(f["maxR"]),
            "minCR": float(f["minCenterR"]), "maxCR": float(f["maxCenterR"]),
            "minabsl": float(f["minAbsLambda"]), "maxabsl": float(f["maxAbsLambda"]),
            "helicities": tuple(int(h) for h in m["Helicities"])}


# Nominal tracker of the stock geometry file (geom_run1_a.txt -> tracker_v7.txt, Offline v13_39, unchanged to
# v13_52_00 (SimJob MDC2025bj)): the parameters TrackerMaker places the straws with along z.
TRACKER_GEOM = {"nstations": 18, "planeSpacing": 174.0, "planeHalfSeparation": 27.992, "supportHalfThickness": 2.767,
                "manifoldHalfLengthZ": 8.4454, "strawOuterRadius": 2.5235, "strawGap": 1.203, "layerZPattern": 1,
                "panelZPattern": 1, "spacingPattern": 1}
ALIGNED_TOLERANCE = 5.0      # mm: largest |nominal - aligned| face z accepted (catches a geometry that is not the dump's)
# ... and the ones it places them with in x, y (TrackerMaker::makeLayer; rotationPattern 6: the as-built panel
# rotations of doc 888v13, per (plane % 4, panel), in degrees)
TRACKER_STRAWS = {"rInnermostWire": 380.0, "manifoldHalfLength0": 3.125, "manifoldsPerEnd": 48, "strawsPerManifold": 1,
                  "innermostLayer": 0, "innerSupportRadius": 700.0, "strawOuterRadius": 2.5235, "strawGap": 1.203,
                  "rotationPattern": 6,
                  "panelBaseRotations": (105., 195., 225., 315., 345., 435., 255., 165., 135., 405., 375., 285.,
                                         255., 165., 135., 405., 375., 285., 105., 195., 225., 315., 345., 435.)}


def expected_faces(nmax):
    """HelixTool's `float expected_faces(1e-6); ... ++expected_faces;` after k faces, k = 0..nmax (float32). The hit
    ratio is then `int nStrawHits / expected_faces` in float, which HelixFilter compares with its double cut."""
    t = [np.float32(1e-6)]
    for _ in range(nmax):
        t.append(np.float32(t[-1] + np.float32(1)))
    return np.asarray(t, np.float32)


def nominal_straw_z(geom, plane, panel, layer):
    """z of a straw midpoint in the nominal tracker, as TrackerMaker::makeStraws / makeLayer compute it."""
    g = geom
    if g["spacingPattern"] != 1:
        raise ValueError("nominal tracker: spacingPattern 1 only")
    R, gap = g["strawOuterRadius"], g["strawGap"]
    rspacing = 2 * R + gap
    lhs = 0.25 * math.sqrt(3.0) * rspacing                              # _layerHalfSpacing
    mzx = g["manifoldHalfLengthZ"] - R - (2 - 1) * lhs                  # _manifoldZEdgeExcessSpace (2 layers)
    z0 = -(float(g["nstations"] - 1) / 2.0 * g["planeSpacing"])         # -findFirstPlaneZ0()
    station, k = plane // 2, plane % 2
    dz = station * g["planeSpacing"] + (g["planeHalfSeparation"] if k else -g["planeHalfSeparation"])
    factor = layer if g["layerZPattern"] == 0 else 2 - layer - 1
    zoff = g["supportHalfThickness"] + mzx + R + factor * 2. * lhs
    side = -1.0 if panel % 2 == 0 else 1.0                              # _panelZSide: -1, +1, -1, ...
    if g["panelZPattern"] == 1:
        side *= -1.0 if plane % 4 in (0, 3) else 1.0
    return zoff * side + (z0 + dz)


# --- HelixTool::hitRatio with the TrackerStatus (Offline v13_52_00 (SimJob MDC2025bj), Mu2e/Offline#2035) -------------
#
# HelixFilter with useTrackerStatus (every HelixFilter of mu2e-trig-config v8_16_00) gives HelixTool a StrawNoSignal
# (TrackerStatus noSignal || suppress): each face crossing then adds the fraction of live straws at the crossing
# (liveFraction: 0, 1/2 or 1) instead of 1. The live table is a host input: by default the conditions' `dead`
# flags (StrawHitTableDumper: noSignal || suppress of the job's TrackerStatus), else `tracker_live`,
# `live_from_config`, `read_status_tables`; with every straw live the weights are all 1 and the ratio is the nominal
# one. The straw geometry is the nominal tracker's (`nominal_straws`), as HelixTool's GeomHandle<Tracker>.

NPLANES, NPANELS, NSTRAWS = 36, 6, 96
STRAW_STATUS = {"Absent": 0, "NoWire": 1, "NoHV": 2, "NoLV": 3, "NoGas": 4, "LowGasGain": 5, "NoHVPreamp": 6,
                "NoCalPreamp": 7, "NoADC": 8, "NoTDC": 9, "Disabled": 10, "Sparking": 11, "Noise": 12, "Pickup": 13,
                "Suppress": 14}                                       # StrawStatusDetail::bitNames
_LEGAL = sum(1 << b for b in STRAW_STATUS.values())
NO_SIGNAL = sum(1 << STRAW_STATUS[k] for k in ("Absent", "NoWire", "NoHV", "NoLV", "NoGas", "LowGasGain",
                                                 "NoHVPreamp", "NoCalPreamp", "Disabled"))    # TrackerStatus::noSignal
SUPPRESS = 1 << STRAW_STATUS["Suppress"]                              # TrackerStatus::suppress
# DbTables TrkElementStatus: table -> (StrawIdMask, allowed status)
STATUS_TABLES = {"TrkPlaneStatus": ("plane", "Absent"),
                 "TrkPanelStatus": ("uniquepanel", "Absent:NoHV:NoGas:NoLV:LowGasGain"),
                 "TrkStrawStatusLong": ("uniquestraw", "Absent:NoWire:NoHV:NoHVPreamp:NoCalPreamp:NoADC:NoTDC"),
                 "TrkStrawStatusShort": ("uniquestraw", "Sparking:Suppress:Noise:Pickup:Disabled")}


def status_mask(text):
    """BitMap<StrawStatusDetail>(name): names split at blanks, commas and colons, else a 0x hex mask."""
    import re
    mask = 0
    for tok in re.findall(r"[^\s,:]+", str(text)):
        if tok not in STRAW_STATUS:
            c = "".join(str(text).split())
            if c[:2] in ("0x", "0X"):
                v = int(c, 16)
                if v != 0 and (v & ~_LEGAL) == 0:
                    return v
            raise ValueError(f"StrawStatus invalid mask name : {text}")
        mask |= 1 << STRAW_STATUS[tok]
    return mask


def _straw_id(text):
    """StrawId(string): plane[_panel[_straw]], non-negative integers."""
    v = [f.strip() for f in str(text).split("_")]
    if not 1 <= len(v) <= 3 or any(not f.isdigit() for f in v):
        raise ValueError(f"strawIdFromString: {text!r}")
    v = [int(f) for f in v] + [0] * (3 - len(v))
    if v[0] >= NPLANES or v[1] >= NPANELS or v[2] >= NSTRAWS:
        raise ValueError(f"invalid StrawId {text!r}")
    return v


def _mask_level(text):
    """StrawIdMask(string): the prefix comparisons of the stock constructor, in its order."""
    for lvl in ("none", "tracker", "station", "plane", "panel", "uniquepanel", "straw", "uniquestraw"):
        if str(text).startswith(lvl):
            return lvl
    raise ValueError(f"strawIdMask: unsupported value {text!r}")


def tracker_live(rows):
    """TrackerStatus::addStatus over rows (StrawId string, StrawIdMask level, StrawStatus string or int mask), merged
    per straw as _fullstatus -> live [36 * 6 * 96] (unique straw order): not (noSignal or suppress)."""
    st = np.zeros((NPLANES, NPANELS, NSTRAWS), np.uint32)
    for sid, level, status in rows:
        pl, pn, sw = _straw_id(sid)
        s = int(status) if isinstance(status, (int, np.integer)) else status_mask(status)
        lvl = _mask_level(level)
        if lvl == "uniquestraw":
            st[pl, pn, sw] |= s
        elif lvl == "uniquepanel":
            st[pl, pn, :] |= s
        elif lvl == "plane":
            st[pl] |= s
        elif lvl == "station":
            st[2 * (pl // 2):2 * (pl // 2) + 2] |= s
        elif lvl in ("tracker", "none"):        # StrawIdMask none and tracker: mask 0, every straw matches
            st |= s
        elif lvl == "straw":
            st[:, :, sw] |= s
        elif lvl == "panel":
            st[:, pn, :] |= s
    return ((st & (NO_SIGNAL | SUPPRESS)) == 0).reshape(-1)


def read_status_tables(text):
    """The TrackerStatus DB tables in the DbTables text format (`TABLE TrkPlaneStatus [iovs]`, then `strawid,
    strawstatus` rows; TrkPanelStatus, TrkStrawStatusLong, TrkStrawStatusShort likewise) -> rows for `tracker_live`.
    Rows are split by CSV rules (quoted fields), the quotes and blanks around a field are removed, and only the first
    two columns are read (TrkElementStatus::addRow reads columns[0] and [1]). A status a table does not allow raises,
    as addRow does."""
    import csv
    rows, table = [], None
    for line in str(text).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("TABLE"):
            table = line.split()[1]
            if table not in STATUS_TABLES:
                raise ValueError(f"not a tracker status table: {table}")
            continue
        if table is None:
            raise ValueError("status row before any TABLE line")
        cols = [c.strip().strip('"').strip() for c in next(csv.reader([line], skipinitialspace=True))]
        if len(cols) < 2:
            raise ValueError(f"{table}: a row needs strawid and strawstatus: {line!r}")
        sid, status = cols[0], cols[1]
        level, allowed = STATUS_TABLES[table]
        s = status_mask(status)
        if s & ~status_mask(allowed):
            raise ValueError(f"{table}: illegal status {status}")
        rows.append((sid, level, s))
    return rows


def live_from_config(cfg, tables=None):
    """The live table of a job configuration's ProditionsService.trackerStatus: its fcl Status rows (useDb false),
    or the run's DB tables `tables` (read_status_tables rows; required with useDb true, which the host cannot query).
    None when no straw is dead (the nominal hit ratio)."""
    ts = cfg["services"]["ProditionsService"]["trackerStatus"]
    if ts.get("Settings", {}).get("useDb", False):
        if tables is None:
            raise ValueError("trackerStatus useDb true: give the run's TrkPlaneStatus, TrkPanelStatus, "
                             "TrkStrawStatusLong and TrkStrawStatusShort tables (read_status_tables)")
        rows = tables
    else:
        rows = [tuple(r) for r in ts.get("Status", [])]
    live = tracker_live(rows)
    return None if live.all() else live


def nominal_straws(geom=TRACKER_STRAWS):
    """The nominal tracker's straws in x, y as TrackerMaker::makeLayer places them (the GeomHandle<Tracker> that
    HelixTool reads), unique straw order [216, 96] in double: midpoint = HepRotationZ(phi) * (xstraw, 0, z), i.e.
    (xstraw * cos(phi), xstraw * sin(phi)) with CLHEP's sin / cos of the unreduced angle; direction =
    (RZ * (0, +-1, 0)).unit(), +1 for the upstream-facing panels ((panel + plane + plane / 2) odd); half length the
    float of sqrt(innerSupportRadius^2 - xstraw^2) (Straw::_hlen is a float)."""
    g = geom
    if g["rotationPattern"] != 6 or g["strawsPerManifold"] != 1:
        raise ValueError("nominal straws: rotationPattern 6 and strawsPerManifold 1 only")
    R, gap = g["strawOuterRadius"], g["strawGap"]
    lhs = 0.25 * (2 * R + gap)                                          # _layerHalfShift
    xs = np.zeros(NSTRAWS)
    for s in range(NSTRAWS):
        ilay, iman = s % 2, s // 2                                     # listraw = ilay + 2 * (manifold, straw)
        xA = g["rInnermostWire"] + 2. * g["manifoldHalfLength0"] * iman
        x = xA + (2 * 0) * R + 0 * gap                                 # istr = 0 (one straw per manifold)
        xs[s] = x if ilay % 2 == g["innermostLayer"] else x + 2.0 * lhs
    degree = 3.14159265358979323846 / 180.0                            # CLHEP::degree
    out = {k: np.zeros((NPLANES * NPANELS, NSTRAWS)) for k in ("midx", "midy", "dirx", "diry", "hlen")}
    for pl in range(NPLANES):
        for pn in range(NPANELS):
            phi = g["panelBaseRotations"][pn + (pl % 4) * NPANELS] * degree      # TrackerMaker::panelRotation
            c, s = math.cos(phi), math.sin(phi)
            sign = 1.0 if (pn + pl + pl // 2) % 2 else -1.0
            ux, uy = 0.0 * c - sign * s, 0.0 * s + sign * c          # HepRotationZ * (0, sign, 0)
            k = 1.0 / math.sqrt(ux * ux + uy * uy + 0.0 * 0.0)          # Hep3Vector::unit
            up = pl * NPANELS + pn
            out["midx"][up] = xs * c - 0.0 * s
            out["midy"][up] = xs * s + 0.0 * c
            out["dirx"][up], out["diry"][up] = ux * k, uy * k
            out["hlen"][up] = np.sqrt(g["innerSupportRadius"] * g["innerSupportRadius"] - xs * xs).astype(np.float32)
    return out


def live_geometry(cond, live, geom=TRACKER_STRAWS, tol=1e-6):
    """Host: the inputs of HelixTool::liveFraction per face crossing (plane, face; the face_z order) for the straw
    live table `live` [36 * 6 * 96] (unique straw order). HelixTool reads the nominal tracker (GeomHandle<Tracker>),
    so the straws are `nominal_straws(geom)` (checked against straw 0 of each panel in
    data/tracker_nominal_panels.json to `tol`); the conditions `cond` (the aligned straws, optional) only have to be
    within ALIGNED_TOLERANCE of them, as for face_z. Per face the candidate panels face, face + 2, face + 4 with their
    outward direction (float, as stock computes it) and every straw's float strawRho along it."""
    import json
    from pathlib import Path
    g = nominal_straws(geom)
    pan = np.asarray(json.loads((Path(__file__).parent / "data" / "tracker_nominal_panels.json").read_text())["panels"],
                     np.float64)
    dev = max(np.max(np.abs(g["midx"][:, 0] - pan[:, 0])), np.max(np.abs(g["midy"][:, 0] - pan[:, 1])),
              np.max(np.abs(g["dirx"][:, 0] - pan[:, 4])), np.max(np.abs(g["diry"][:, 0] - pan[:, 5])))
    if dev > tol:
        raise ValueError(f"the nominal straws differ from data/tracker_nominal_panels.json by {dev:.3g}: "
                         "the geometry parameters are not the stock tracker's")
    if cond is not None:
        st = cond["straw"]
        al = max(np.max(np.abs(np.asarray(st[k], np.float64).reshape(NPLANES * NPANELS, NSTRAWS) - g[k]))
                 for k in ("midx", "midy"))
        if al > ALIGNED_TOLERANCE:
            raise ValueError(f"the conditions' straws differ from the nominal tracker by up to {al:.3f} mm: "
                             "the tracker geometry is not the dump's")
    f32 = np.float32
    k = np.arange(NPLANES * 2)
    up = (k // 2)[:, None] * NPANELS + (k % 2)[:, None] + 2 * np.arange(3)[None, :]      # [72, 3]
    mx0, my0, dx0, dy0 = (g[n][up, 0] for n in ("midx", "midy", "dirx", "diry"))
    along = f32(mx0 * dx0 + my0 * dy0)
    px = f32(mx0 - np.float64(along) * dx0)
    py = f32(my0 - np.float64(along) * dy0)
    norm = np.sqrt(f32(px * px) + f32(py * py)).astype(f32)
    ok = ~(norm <= 0.)
    nrm = np.where(ok, norm, f32(1))
    nx, ny = (px / nrm).astype(f32), (py / nrm).astype(f32)
    rho = f32(g["midx"][up] * np.float64(nx)[..., None] + g["midy"][up] * np.float64(ny)[..., None])   # [72, 3, 96]
    lv = np.asarray(live, bool).reshape(NPLANES * NPANELS, NSTRAWS)[up]
    return {"ok": ok, "nx": nx, "ny": ny, "rho": rho, "mx": g["midx"][up], "my": g["midy"][up],
            "dx": g["dirx"][up], "dy": g["diry"][up], "hl": g["hlen"][up], "live": lv}


class Faces(np.ndarray):
    """The face z of the hit ratio (`face_z`), carrying `live`: the live_geometry of the TrackerStatus (None: every
    straw live). Every hit-ratio site reads it from the `fz` it is given."""
    live = None

    def __array_finalize__(self, obj):
        self.live = getattr(obj, "live", None)


def faces(z, live=None):
    """face_z values with their live geometry (live_geometry), for the hit-ratio sites."""
    f = np.asarray(z, np.float64).view(Faces)
    f.live = live
    return f


def _face_weights(X, Y, G):
    """HelixTool::liveFraction at the crossings X, Y [..., 72] (float32, face order); call it inside exact.strict."""
    from .exact import m as _m
    F, NS = NPLANES * 2, NSTRAWS
    X, Y = jnp.asarray(X, F32), jnp.asarray(Y, F32)
    ok, nx, ny = jnp.asarray(G["ok"]), jnp.asarray(G["nx"]), jnp.asarray(G["ny"])
    rc = _m(X[..., None], nx) + _m(Y[..., None], ny)                  # float rho = X*px + Y*py   [..., 72, 3]
    have = jnp.zeros(X.shape, bool)
    best = jnp.zeros(X.shape, jnp.int32)
    brho = jnp.zeros(X.shape, F32)
    for c in range(3):                                                 # best == nullptr || rho > bestRho
        take = ok[:, c] & (~have | (rc[..., c] > brho))
        best = jnp.where(take, jnp.int32(c), best)
        brho = jnp.where(take, rc[..., c], brho)
        have = have | ok[:, c]
    base = (jnp.arange(F, dtype=jnp.int32) * 3 + best) * NS           # [..., 72] row of the chosen panel
    flat = {k: jnp.asarray(G[k]).reshape(-1) for k in ("rho", "mx", "my", "dx", "dy", "hl", "live")}
    at = lambda k, s: flat[k][base + s]
    rho0, rhomax = at("rho", 0), at("rho", NS - 1)
    outside = (brho < rho0) | (brho > rhomax)
    v = ((brho - rho0) / (rhomax - rho0)) * np.float32(NS - 1)
    t = jnp.trunc(v)
    lr = jnp.where(jnp.abs(v - t) >= 0.5, t + jnp.sign(v), t)          # std::lround (float)
    lr = jnp.where(jnp.isfinite(lr), lr, 0.0)
    sest = jnp.where(rhomax > rho0, lr, 0.0).astype(jnp.int32)
    sest = jnp.clip(sest, 0, NS - 1)
    ax = _m(_d64(X) - at("mx", sest), at("dx", sest)) + _m(_d64(Y) - at("my", sest), at("dy", sest))
    beyond = jnp.abs(ax) > at("hl", sest)
    nlive = jnp.zeros(X.shape, F32)
    for layer in (0, 1):
        found = jnp.zeros(X.shape, bool)
        dmin = jnp.zeros(X.shape, F32)
        lv = jnp.zeros(X.shape, bool)
        for j in range(-2, 3):
            s = sest + j
            inr = (s >= 0) & (s <= NS - 1) & ((s & 1) == layer)
            sc = jnp.clip(s, 0, NS - 1)
            d = jnp.abs(at("rho", sc) - brho)
            take = inr & (~found | (d < dmin))
            dmin = jnp.where(take, d, dmin)
            lv = jnp.where(take, at("live", sc), lv)
            found = found | inr
        nlive = nlive + jnp.where(found & lv, np.float32(1), np.float32(0))
    w = nlive / np.float32(2)
    return jnp.where(~have | outside | beyond, np.float32(1), w)


def _d64(x):
    return jnp.asarray(x).astype(F64)


def hit_ratio(nsh, X, Y, inside, fz):
    """HelixTool::hitRatio: nsh [...] straw hits over expected_faces, the faces [..., 72] whose crossing X, Y (float32)
    is inside the tracker envelope; with fz.live (Faces), each weighted by liveFraction and summed in face order in
    float, as `expected_faces += liveFraction(...)`. Returns (nominal ratio, live ratio or None)."""
    nom = jnp.asarray(nsh).astype(F32) / jnp.asarray(expected_faces(inside.shape[-1]))[jnp.sum(inside, axis=-1)]
    G = getattr(fz, "live", None)
    if G is None:
        return nom, None
    from .exact import strict
    with strict(jnp.asarray(nsh).astype(jnp.int32)):               # the product guard's zero from an input
        w = jnp.where(inside, _face_weights(X, Y, G), np.float32(0))
        ws = jnp.moveaxis(w, -1, 0)
        e, _ = jax.lax.scan(lambda c, a: (c + a, None), jnp.full(ws.shape[1:], np.float32(1e-6), F32), ws)
        live = jnp.asarray(nsh).astype(F32) / e
    return nom, live


def face_z(cond, geom=TRACKER_GEOM):
    """z of the two faces per plane that HelixTool counts for the hit ratio: `float z = (straw 0 z + straw 1 z) / 2.`
    of panels 0 and 1, on the nominal tracker (HelixFilter's GeomHandle<Tracker>, not the aligned one the hits are
    made with). Checked against the aligned straw midpoints of the conditions."""
    mz = np.asarray(cond["straw"]["midz"], np.float64)
    planes = len(mz) // (6 * 96)
    us = lambda pl, pn, st: (pl * 6 + pn) * 96 + st
    nom = np.array([[np.float32((nominal_straw_z(geom, p, f, 0) + nominal_straw_z(geom, p, f, 1)) / 2.) for f in (0, 1)]
                    for p in range(planes)]).ravel()
    aligned = np.array([[0.5 * (mz[us(p, f, 0)] + mz[us(p, f, 1)]) for f in (0, 1)] for p in range(planes)]).ravel()
    if np.max(np.abs(nom - aligned)) > ALIGNED_TOLERANCE:
        raise ValueError(f"nominal face z differs from the aligned straws by up to {np.max(np.abs(nom - aligned)):.3f} mm: "
                         "the tracker geometry is not the dump's")
    return nom.astype(np.float64)


def _div(a, b):
    """a / b, IEEE (as rhelix._div, mpr._div): XLA may compile a division by a broadcast scalar or a constant as a
    product with the reciprocal, an ulp off whenever the reciprocal is inexact, and whether it does depends on the
    lowering (batch shape, fusion, CPU), so the same fit could round differently in two batch layouts. The divisor is
    made per element by ORing its bits with a zero the compiler cannot see through (min(|bits(a) >> 1|, 0))."""
    dt = jnp.result_type(a, b)                     # as a / b (a Python scalar stays weakly typed)
    a, b = jnp.broadcast_arrays(jnp.asarray(a, dt), jnp.asarray(b, dt))
    it = jnp.int64 if dt == jnp.float64 else jnp.int32
    z = jnp.minimum(jnp.abs(jax.lax.bitcast_convert_type(a, it) >> 1), 0)
    return a / jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(b, it) | z, dt)


def _solve3(m, r):
    """m x = r for one 3 x 3 system: Gaussian elimination with partial pivoting (the first largest pivot, as getrf),
    then back substitution, in plain elementwise ops. jnp.linalg.solve calls the GPU solver libraries (LU and
    triangular solves), which a CUDA graph cannot hold: each call split the batch's command buffer, and the helix
    stage's conditional ran on the host, waiting for the device."""
    for k in range(2):
        piv = k + jnp.argmax(jnp.abs(m[k:, k]))
        perm = jnp.arange(3).at[k].set(piv).at[piv].set(k)
        m, r = m[perm], r[perm]
        lk = _div(m[k + 1:, k], m[k, k])
        m = m.at[k + 1:].add(-lk[:, None] * m[k][None, :])
        r = r.at[k + 1:].add(-lk * r[k])
    x2 = _div(r[2], m[2, 2])
    x1 = _div(r[1] - m[1, 2] * x2, m[1, 1])
    x0 = _div(r[0] - m[0, 1] * x1 - m[0, 2] * x2, m[0, 0])
    return jnp.stack([x0, x1, x2])


def _mtm_reduce(dtype):
    """True when the circle fits build their normal equations with _mtm (reductions) instead of the matmuls: a CPU
    backend at trace time and a float32 traced dtype (the float32 chain, and the float64 chain under x64=paths,
    which traces the stages with x64 off). Measured on one CPU core, same job, 0 differing decisions: float32 +3 %
    exact / +4 % with the opt-in stack. With x64=all (float64 arithmetic) the one measurement was -1.4 %, so float64
    keeps the matmuls; other backends keep them too (not measured there). Where this is False the code is main's."""
    return jax.default_backend() == "cpu" and jnp.dtype(dtype) == jnp.float32


def _mtm(L, R, r):
    """The 3 x 3 product M[i, j] = sum_h L[i][h] R[j][h] and v[i] = sum_h L[i][h] r[h] (L, R: three [H] columns each;
    L^T R and L^T r of the [H, 3] matrices) as nine plus three reductions: the same terms as the matmuls, summed and
    contracted in another order, fused into one pass over the hits; cheaper than the vmapped [3, H] x [H, 3]
    dot_generals on a CPU core in float32."""
    M = jnp.stack([jnp.stack([jnp.sum(a * b) for b in R]) for a in L])
    return M, jnp.stack([jnp.sum(a * r) for a in L])


def _circle_lsq(x, y, w):
    """Weighted algebraic circle fit x^2+y^2 = 2a x + 2b y + c."""
    if _mtm_reduce(x.dtype):
        sw = jnp.sqrt(w)
        A = [2 * x * sw, 2 * y * sw, jnp.ones_like(x) * sw]            # the columns of A (rows scaled by sqrt(w))
        ata, atb = _mtm(A, A, (x * x + y * y) * sw)                    # A^T A, A^T b
        sol = _solve3(ata + 1e-9 * jnp.eye(3), atb)
    else:
        A = jnp.stack([2 * x, 2 * y, jnp.ones_like(x)], -1) * jnp.sqrt(w)[:, None]
        b = (x * x + y * y) * jnp.sqrt(w)
        ata = A.T @ A + 1e-9 * jnp.eye(3)
        sol = _solve3(ata, A.T @ b)
    a, bb, c = sol
    return a, bb, jnp.sqrt(jnp.maximum(c + a * a + bb * bb, 1.0))


def _face_best(score, ok, uf):
    """Per face, the hit with the smallest score among ok hits: mask [H]."""
    H = score.shape[0]
    s = jnp.where(ok, score, BIG)
    best = jnp.full(NFACES, BIG).at[uf].min(s)
    cand = ok & (s == best[uf])
    # first hit in collection order among ties
    first = jnp.full(NFACES, H).at[jnp.where(cand, uf, NFACES - 1)].min(jnp.where(cand, jnp.arange(H), H))
    return cand & (jnp.arange(H) == first[uf])


SCAN_WIDTHS = (16, 32, NFACES)   # gathered pairs: lambda-scan slots, the narrowest holding every pair's XY-selected hits
PAIR_TIERS = (1, 2, 4)           # helices_multi_pairs: pair capacities K x t tried in turn before the full path


def _circle(hit, m0, s):
    """The XY part of the fit: circle and its hit selection. It does not depend on the helicity (one call serves both)."""
    x, y = hit["x"].astype(F64), hit["y"].astype(F64)
    ux, uy = hit["udx"].astype(F64), hit["udy"].astype(F64)
    werr2, terr2 = hit["uvar"].astype(F64), hit["vvar"].astype(F64)
    uf, nsh = hit["uface"], hit["nsh"].astype(F64)
    w0 = jnp.where(m0, nsh, 0.0)
    cx, cy, R = _circle_lsq(x, y, w0)

    def xy_select(cx, cy, R):
        dx, dy = x - cx, y - cy
        rr = jnp.sqrt(dx * dx + dy * dy)
        cdx, cdy = dx / rr, dy / rr
        rwdot = ux * cdx + uy * cdy
        dr = rr - R
        rres = jnp.sqrt(werr2 * rwdot ** 2 + terr2 * (1 - rwdot ** 2))
        pull = jnp.abs(dr / rres)
        ok = m0 & (jnp.abs(dr) <= s["maxdr"]) & (pull <= s["maxrpull"])
        sel = _face_best(pull, ok, uf)
        return sel, pull, rres

    def gn(carry, _):
        cx, cy, R = carry
        sel, _, rres = xy_select(cx, cy, R)
        dx, dy = x - cx, y - cy
        rr = jnp.sqrt(dx * dx + dy * dy)
        r = rr - R
        wt = jnp.where(sel, 1.0 / rres ** 2, 0.0)
        if _mtm_reduce(x.dtype):
            J = [-dx / rr, -dy / rr, -jnp.ones_like(rr)]               # the columns of the Jacobian
            jtwj, jtwr = _mtm([j * wt for j in J], J, r)               # (J^T W) J, (J^T W) r
            step = _solve3(jtwj + 1e-6 * jnp.eye(3), -jtwr)
        else:
            J = jnp.stack([-dx / rr, -dy / rr, -jnp.ones_like(rr)], -1)
            JtW = J.T * wt
            step = _solve3(JtW @ J + 1e-6 * jnp.eye(3), -(JtW @ r))
        good = jnp.sum(sel) >= 3
        new = (cx + step[0], cy + step[1], R + step[2])
        return tuple(jnp.where(good, n, o) for n, o in zip(new, (cx, cy, R))), None

    (cx, cy, R), _ = jax.lax.scan(gn, (cx, cy, R), None, length=8, unroll=True)
    selxy, pull, _ = xy_select(cx, cy, R)
    nxy = jnp.sum(selxy)
    chi2xy = _div(jnp.sum(jnp.where(selxy, pull ** 2, 0.0)), jnp.maximum(nxy, 1e-10))
    return cx, cy, R, selxy, nxy, chi2xy


def _coherence(wz, ph0):
    """The lambda scan's phase coherence |sum_h wz exp(i ph0)| over the last axis, with the cos and sin sums it is made
    of, in real arithmetic. exp(i x) is cos x + i sin x and the complex form's extra products by a real weight are
    exact zeros, so the sums are the real and imaginary parts of the complex sum and the magnitude is the same complex
    abs; equal up to the order of the sums and the cos/sin lowering (an ulp on some backends). No complex products: on
    a CPU the [cluster, lambda, hit] complex product was the helix stage's largest fusion."""
    csum = jnp.sum(wz * jnp.cos(ph0), axis=-1)
    ssum = jnp.sum(wz * jnp.sin(ph0), axis=-1)
    return jnp.abs(jax.lax.complex(csum, ssum)), csum, ssum


def _lstep():
    """LSTEP, checked: 1 (stock), 2 or 4 (approximation helix_lstep)."""
    if LSTEP not in (1, 2, 4):
        raise ValueError(f"helix.LSTEP must be 1, 2 or 4 (approximation helix_lstep), not {LSTEP!r}")
    return LSTEP


def _phiz(hit, s, lam_sign, fz, circle, width=None, fzf=None):
    """The phi-z part of the fit for one helicity (sign of lambda), from the circle of _circle. With `width`, the lambda
    scan sums over the XY-selected hits only, gathered in collection order into `width` slots (width >= their count:
    the caller's choice); the other hits carry weight 0, so the sums and the fit are the same. fzf: the Faces of fz
    (its live geometry weights the hit ratio, `hit_ratio`)."""
    cx, cy, R, selxy, nxy, chi2xy = circle
    x, y, z = hit["x"].astype(F64), hit["y"].astype(F64), hit["z"].astype(F64)
    ux, uy = hit["udx"].astype(F64), hit["udy"].astype(F64)
    werr2, terr2 = hit["uvar"].astype(F64), hit["vvar"].astype(F64)
    uf, nsh = hit["uface"], hit["nsh"].astype(F64)

    # phi-z: signed-lambda scan of phase coherence, then unwrapped weighted line fit
    phi = jnp.arctan2(y - cy, x - cx)
    step = s["lstep"] * _lstep()                 # LSTEP > 1 (helix_lstep): a coarser scan, refined by the line fit
    lams = lam_sign * jnp.arange(s["lmin"], s["lmax"] + 0.5 * step, step)
    if width is None or width >= x.shape[0]:
        wz, phs, zs = jnp.where(selxy, nsh, 0.0), phi, z
    else:
        slot = nonzero1(selxy, width)                    # jnp.nonzero(selxy, size=width, fill_value=0)[0]
        wz, phs, zs = jnp.where(jnp.arange(width) < nxy, nsh[slot], 0.0), phi[slot], z[slot]
    ph0 = phs[None, :] - _div(zs[None, :], lams[:, None])
    coh, csum, ssum = _coherence(wz[None, :], ph0)
    k = jnp.argmax(coh)
    lam = lams[k]
    fz0 = jnp.arctan2(ssum[k], csum[k])           # the angle of row k's phase sum
    tx, ty = _div(-(y - cy), jnp.maximum(R, 1.0)), _div(x - cx, jnp.maximum(R, 1.0))  # tangent (unit)
    pdot = ux * tx + uy * ty
    sphi2 = _div(werr2 * pdot ** 2 + terr2 * (1 - pdot ** 2), jnp.maximum(R, 1.0) ** 2)

    def line(carry, _):
        fz0, invl = carry
        n = jnp.round(_div(fz0 + z * invl - phi, 2 * jnp.pi))
        pu = phi + 2 * jnp.pi * n
        wt = jnp.where(selxy, 1.0 / sphi2, 0.0)
        S = jnp.sum(wt)
        # the line about the weighted mean z: with z uncentred the normal equations lose a factor 1 + mean^2 / var
        # (a cluster far from z = 0: up to 1e-5 relative in a float32 lambda, and a few ulp of sum rounding, as two
        # batch shapes may give, grow by that factor); centred, lambda rounds relative to its value
        zc = _div(jnp.sum(wt * z), jnp.where(S > 0, S, 1.0))
        dz = z - zc
        Sz, Szz = jnp.sum(wt * dz), jnp.sum(wt * dz * dz)
        Sp, Szp = jnp.sum(wt * pu), jnp.sum(wt * dz * pu)
        det = S * Szz - Sz * Sz
        ok = (nxy >= 3) & (det > 0)
        invl_new = _div(S * Szp - Sz * Sp, jnp.where(ok, det, 1.0))
        fz_new = _div(Sp - invl_new * Sz, jnp.where(ok, S, 1.0)) - invl_new * zc      # the phase at z = 0
        return (jnp.where(ok, fz_new, fz0), jnp.where(ok, invl_new, invl)), None

    (fz0, invl), _ = jax.lax.scan(line, (fz0, 1.0 / lam), None, length=3, unroll=True)
    lam = 1.0 / invl

    # final ZPhi pass (RobustHelixFinder): per face the best non-outlier hit by chisq
    ph = fz0 + z * invl
    hx, hy = cx + R * jnp.cos(ph), cy + R * jnp.sin(ph)
    dhx, dhy = x - hx, y - hy
    wtx, wty = -uy, ux
    dtrans, dwire = jnp.abs(dhx * wtx + dhy * wty), jnp.abs(dhx * ux + dhy * uy)
    dx, dy = x - cx, y - cy
    rr = jnp.sqrt(dx * dx + dy * dy)
    cdx, cdy = dx / rr, dy / rr
    cpx, cpy = -cdy, cdx
    wres2 = werr2 + (s["cradres"] * (cdx * ux + cdy * uy)) ** 2 + (s["cperpres"] * (cpx * ux + cpy * uy)) ** 2
    wtres2 = terr2 + (s["cradres"] * (cdx * wtx + cdy * wty)) ** 2 + (s["cperpres"] * (cpx * wtx + cpy * wty)) ** 2
    chisq = dwire ** 2 / wres2 + dtrans ** 2 / wtres2
    sel = _face_best(chisq, selxy & (chisq <= s["maxchisq"]), uf)
    nf = jnp.sum(sel)
    chi2zphi = _div(jnp.sum(jnp.where(sel, chisq, 0.0)), jnp.maximum(nf, 1e-10))
    nstraw = jnp.sum(jnp.where(sel, nsh, 0.0))
    zsel_min, zsel_max = jnp.min(jnp.where(sel, z, BIG)), jnp.max(jnp.where(sel, z, -BIG))
    nloops = jnp.abs(_div(zsel_max - zsel_min, lam * 2 * jnp.pi))
    rcent = jnp.hypot(cx, cy)
    # expected faces (HelixTool::hitRatio)
    phf = fz0 + fz * invl
    fxh, fyh = cx + R * jnp.cos(phf), cy + R * jnp.sin(phf)
    rf = jnp.hypot(fxh, fyh)
    inside = (rf >= TRACKER_RIN) & (rf <= TRACKER_ROUT)
    hr, hrl = hit_ratio(nstraw.astype(jnp.int32), fxh.astype(F32), fyh.astype(F32), inside, fzf)
    hitratio = hr.astype(nstraw.dtype)
    ok = (nstraw >= s["minnsh"]) & (R >= s["minR"]) & (R <= s["maxR"]) & (rcent >= s["minCR"]) & (rcent <= s["maxCR"]) & \
        (jnp.abs(lam) >= s["minabsl"]) & (jnp.abs(lam) <= s["maxabsl"]) & jnp.isfinite(lam) & jnp.isfinite(R)
    return {"ok": ok, "helicity": jnp.sign(lam), "R": R, "rcent": rcent, "fcent": jnp.arctan2(cy, cx), "lambda": lam,
            "p": MM2MEV * jnp.sqrt(R * R + lam * lam), "pt": MM2MEV * R, "d0": rcent - R, "chi2xy": chi2xy,
            "chi2zphi": chi2zphi, "nsh": nstraw, "nloops": nloops, "hitratio": hitratio,
            "tandip": _div(jnp.abs(lam), R), **({} if hrl is None else {"hitratio_live": hrl.astype(nstraw.dtype)})}


def _helix_hits(ph, bkg_mask):
    sel_bits = 1 << 10                                     # HitSelectionBits: TimeDivision
    usable = ph["valid"] & ((ph["flag"] & sel_bits) == sel_bits) & ((ph["flag"] & bkg_mask) == 0)
    hit = {k: ph[k] for k in ("x", "y", "z", "udx", "udy", "uvar", "vvar")}
    hit["uface"] = ph["plane"] * 2 + ph["face"]
    hit["nsh"] = ph["ncombo"]
    return hit, usable


def _best_helicity(s, fz, width=None):
    fzj = jnp.asarray(fz)

    def best_helicity(h, circle, valid):
        fits = [_phiz(h, s, float(hel), fzj, circle, width, fz) for hel in s["helicities"]]
        best = fits[0]
        for f in fits[1:]:
            better = f["ok"] & (~best["ok"] | (f["nsh"] > best["nsh"]) |
                                ((f["nsh"] == best["nsh"]) & (f["chi2zphi"] < best["chi2zphi"])))
            best = {k: jnp.where(better, f[k], best[k]) for k in best}
        best["ok"] = best["ok"] & valid
        return best
    return best_helicity


def _per_cluster(s, fz):
    finish = _best_helicity(s, fz)

    def per_cluster(h, use, mem, valid):
        return finish(h, _circle(h, use & mem & valid, s), valid)
    return per_cluster


def helices(ph, tc, s, fz, bkg_mask=0):
    """Panel hits [E, H] + clusters [E, NTC] -> best-helicity helix per cluster [E, NTC]."""
    hit, usable = _helix_hits(ph, bkg_mask)
    per_event = jax.vmap(_per_cluster(s, fz), in_axes=(None, None, 0, 0))
    return jax.vmap(per_event)(hit, usable, tc["members"], tc["valid"])


def helices_multi(ph, tcs, s, fz, bkg_mask=0):
    """helices of several cluster sets with the same helix settings (stock TrigHelixFinder on TrigTimeClusterFinder and
    TrigHelixFinderUe on TrigTimeClusterFinderUe), in one batched call: the same fit per cluster."""
    mem = jnp.stack([tc["members"] for tc in tcs])
    val = jnp.stack([tc["valid"] for tc in tcs])
    out = jax.vmap(lambda m, v: helices(ph, {"members": m, "valid": v}, s, fz, bkg_mask))(mem, val)
    return [{k: v[i] for k, v in out.items()} for i in range(len(tcs))]


def helices_multi_pairs(ph, tcs, s, fz, K, bkg_mask=0):
    """helices_multi on the valid (cluster set, event, slot) clusters only, gathered to the smallest capacity K x t
    (t in PAIR_TIERS) that holds them; when a batch has more valid clusters than the largest, the batched full path
    runs instead (one branch runs per batch). The same fit per cluster, with the lambda scan on the XY-selected hits
    (_scan_widths); clusters that are not valid get ok False and zero quantities (helices gives them ok False too;
    every consumer reads helices through `ok`)."""
    mem = jnp.stack([tc["members"] for tc in tcs])
    val = jnp.stack([tc["valid"] for tc in tcs])
    P, E, C = val.shape
    H = ph["x"].shape[1]
    hit, usable = _helix_hits(ph, bkg_mask)

    def full():
        return jax.vmap(lambda m, v: helices(ph, {"members": m, "valid": v}, s, fz, bkg_mask))(mem, val)

    def pairs(k):
        flat = jnp.nonzero(val.reshape(-1), size=k, fill_value=P * E * C)[0]
        use = flat < P * E * C
        f = jnp.minimum(flat, P * E * C - 1)
        p, e, c = f // (E * C), (f // C) % E, f % C
        h = {q: v[e] for q, v in hit.items()}
        valid = val[p, e, c] & use
        circle = jax.vmap(lambda hh, m0: _circle(hh, m0, s))(h, usable[e] & mem[p, e, c] & valid[:, None])
        best = _scan_widths(h, circle, valid, s, fz, H)
        dst = jnp.where(use, flat, P * E * C)
        out = {q: jnp.zeros(P * E * C + 1, v.dtype).at[dst].set(v)[:P * E * C].reshape(P, E, C) for q, v in best.items()}
        out["ok"] = out["ok"] & val
        return out

    ks = sorted({min(K * t, P * E * C) for t in PAIR_TIERS})
    branch = jnp.sum(jnp.asarray(ks, jnp.int32) < jnp.sum(val).astype(jnp.int32)).astype(jnp.int32)
    out = jax.lax.switch(branch, [(lambda k=k: pairs(k)) for k in ks] + [full])
    return [{q: v[i] for q, v in out.items()} for i in range(P)]


def _scan_widths(h, circle, valid, s, fz, H):
    """_best_helicity on gathered pairs (h, circle, valid: one row per pair), the lambda scan on `width` slots: the
    narrowest of SCAN_WIDTHS holding every pair's XY-selected hits (at most one per face, so NFACES always holds
    them), every hit when H is not wider. One width runs per call (lax.switch on the pairs' largest count)."""
    widths = [w for w in SCAN_WIDTHS if w < H] + [None]   # None: every hit (as helices)
    branches = [lambda a, w=w: jax.vmap(_best_helicity(s, fz, w))(*a) for w in widths]
    edges = jnp.array([w for w in widths if w is not None], jnp.int32)
    branch = jnp.searchsorted(edges, jnp.max(circle[4]).astype(jnp.int32), side="left")
    return jax.lax.switch(branch, branches, (h, circle, valid))


def helices_pairs(ph, tc, s, fz, K, bkg_mask=0):
    """helices on the first K valid (event, cluster) pairs of tc only (K >= their count: the caller reads it), the
    same fit per cluster, scattered back to [E, NTC]. Clusters that are not valid get ok False and zero quantities
    (helices gives them ok False too; every consumer reads helices through `ok`)."""
    hit, usable = _helix_hits(ph, bkg_mask)
    E, C = tc["valid"].shape
    flat = jnp.nonzero(tc["valid"].reshape(-1), size=K, fill_value=E * C)[0]
    use = flat < E * C
    e, c = jnp.minimum(flat // C, E - 1), flat % C
    h = {k: v[e] for k, v in hit.items()}
    valid = tc["valid"][e, c] & use
    circle = jax.vmap(lambda hh, m0: _circle(hh, m0, s))(h, usable[e] & tc["members"][e, c] & valid[:, None])
    best = _scan_widths(h, circle, valid, s, fz, hit["x"].shape[1])
    dst = jnp.where(use, flat, E * C)
    out = {k: jnp.zeros(E * C + 1, v.dtype).at[dst].set(v)[:E * C].reshape(E, C) for k, v in best.items()}
    out["ok"] = out["ok"] & tc["valid"]
    return out
