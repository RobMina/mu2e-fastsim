"""CRV bar geometry for the fast simulation, built from Offline's own geometry inputs.

Two independent sources, compared by the V0 check (crvfastsim v0check):
  * `from_offline_config`: re-implements GeometryService/src/CosmicRayShieldMaker.cc (makeCRVBars, makeSingleSector)
    on the Offline `crv_counters_*.txt` parameters, so a module move is a parameter edit;
  * `from_gdml`: global bar placements read from a Geant4 GDML export of the same world.
Bar index order is CosmicRayShieldMaker's creation order: sector -> module -> layer -> counter.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from mu2efastsim.world import _strip as _strip_ptr   # GDML name without its 0x pointer suffix

CVMFS_OFFLINE = "/cvmfs/mu2e.opensciencegrid.org/Musings/Offline"
OFFLINE_TAG = "v13_39_00"     # the geometry text files
# the CRVResponse single-PE templates: singlePEWaveform_v4 (the default, Offline v13_52_00, SimJob MDC2025bj) first
# appears in v13_52_00; v3 (the v13_41_00 model) is the same file in both releases
TEMPLATE_TAG = "v13_52_00"
OFFLINE_ROOTS = tuple(r for r in (os.environ.get("CRVFS_OFFLINE_ROOT"), f"{CVMFS_OFFLINE}/{OFFLINE_TAG}",
                                   f"{CVMFS_OFFLINE}/{TEMPLATE_TAG}") if r)
# the first pinned release with geom_common_extracted_v06.txt (Offline 792c73b9e; the same file as SimJob MDC2025bb's
# v13_43_00); its v04 include chain and CRV counters file are those of OFFLINE_TAG except geom_run1_a_stickman.txt
EXTRACTED_V06_TAG = "v13_52_00"


def find_counters(path, tag=None):
    """Resolve an Offline-relative counters file (e.g. 'Offline/Mu2eG4/geom/crv_counters_extracted_v04.txt').

    Absolute or existing paths are returned as is; otherwise MU2E_SEARCH_PATH, then an optional local Offline tree
    ($CRVFS_OFFLINE_ROOT) and the pinned CVMFS Offline releases (OFFLINE_TAG, then TEMPLATE_TAG for the templates
    first released there) are searched. tag: read the file at that Offline release only (its CVMFS musing, else the
    public fetch at that tag), for files of one consistent release (read_offline_config).
    """
    if os.path.exists(path):
        return path
    rel = path[len("Offline/"):] if path.startswith("Offline/") else path
    roots = ([p for p in os.environ.get("MU2E_SEARCH_PATH", "").split(":") if p] + list(OFFLINE_ROOTS) if tag is None
             else [f"{CVMFS_OFFLINE}/{tag}"])
    for r in roots:
        for cand in (os.path.join(r, path), os.path.join(r, "Offline", rel)):
            if os.path.exists(cand):
                return cand
    got = _fetch_public(rel, tag)
    if got:
        return got
    raise FileNotFoundError(f"counters file {path} not found under MU2E_SEARCH_PATH or {OFFLINE_ROOTS}"
                            if tag is None else f"Offline file {path} not found at {tag}")


_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+)"[^\n]*$', re.M)


def read_offline_config(path, tag=None):
    """SimpleConfig parameters of an Offline geometry text file with its #includes expanded in place (later definitions
    win, as in SimpleConfig). Every file is resolved with find_counters(..., tag), so tag pins one Offline release."""
    def expand(p, seen):
        f = find_counters(p, tag)
        key = os.path.realpath(f)
        if key in seen:
            raise ValueError(f"#include cycle at {p}")
        text = re.sub(r"//[^\n]*", "", open(f).read())
        return _INCLUDE.sub(lambda m: expand(m.group(1), seen | {key}) + "\n", text)
    return parse_simpleconfig(expand(path, frozenset()))


def _public_tag(rel):
    """The Offline release a public text file is fetched at: TEMPLATE_TAG for the CRVResponse single-PE templates,
    OFFLINE_TAG for the Mu2eG4/geom text files; None for anything else."""
    if rel.startswith("Mu2eG4/geom/") and rel.endswith(".txt"):
        return OFFLINE_TAG
    if rel.startswith("CRVResponse/data/singlePEWaveform_") and rel.endswith(".txt"):
        return TEMPLATE_TAG
    return None


_REPO = {}   # the CVMFS Stratum-1 client of this process (one catalog download for a whole #include chain), or None


def _stratum1():
    from mu2efastsim import cvmfsget
    if cvmfsget.Repo not in _REPO:
        try:
            _REPO[cvmfsget.Repo] = cvmfsget.Repo("mu2e.opensciencegrid.org")
        except Exception:   # noqa: BLE001  (unreachable: GitHub only, not retried per file)
            _REPO[cvmfsget.Repo] = None
    return _REPO[cvmfsget.Repo]


def _fetch_public(rel, tag=None):
    """Sites without a CVMFS mount (UVA, Polaris jobs: the image holds only the extracted counters file): fetch a public
    Offline geometry text file (at OFFLINE_TAG) or single-PE template (at TEMPLATE_TAG) into $CRVFS_OFFLINE_CACHE
    (default ~/.cache/crvfastsim/offline), from the CVMFS Stratum-1 over HTTP (mu2efastsim.cvmfsget, the route the jobs
    already use for the tables), else from GitHub; None for other files or if both fetches fail."""
    tag = _public_tag(rel) if tag is None or _public_tag(rel) is None else tag
    if tag is None or os.environ.get("CRVFS_NO_FETCH"):
        return None
    root = os.environ.get("CRVFS_OFFLINE_CACHE", os.path.expanduser("~/.cache/crvfastsim/offline"))
    dest = os.path.join(root, tag, "Offline", rel)
    if os.path.exists(dest):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # a private name, then an atomic rename: a concurrent reader (another test worker) never sees a partial file
    tmp = f"{dest}.{os.getpid()}"
    repo = _stratum1()
    if repo is not None:
        try:
            repo.fetch(f"/Musings/Offline/{tag}/Offline/{rel}", tmp)
            os.replace(tmp, dest)
            return dest
        except Exception:   # noqa: BLE001  (any failure: try GitHub)
            pass
    import urllib.request
    url = f"https://raw.githubusercontent.com/Mu2e/Offline/{tag}/{rel}"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
    except OSError:
        return None
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)
    return dest


_DECL = re.compile(r"^\s*(string|int|double|bool|vector<\s*(?:string|int|double)\s*>)\s+([\w.]+)\s*=\s*(.*?);", re.S)


def parse_simpleconfig(text: str) -> dict:
    """Parse Mu2e SimpleConfig declarations (no #include handling: the counters file is self-contained)."""
    text = re.sub(r"//[^\n]*", "", text)
    out = {}
    for stmt in text.split(";"):
        m = _DECL.match(stmt + ";")
        if not m:
            continue
        typ, key, val = m.group(1), m.group(2), m.group(3).strip()
        if typ.startswith("vector"):
            items = [v.strip().strip('"') for v in val.strip("{}").split(",") if v.strip()]
            out[key] = [_number(v) for v in items] if "string" not in typ else items
        elif typ == "string":
            out[key] = val.strip('"')
        elif typ == "bool":
            out[key] = val.lower() == "true"
        else:
            out[key] = _number(val)
    return out


_LEADING_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _number(text):
    """A SimpleConfig number: like its stream read, the leading number of the token (Offline's DetectorSolenoid_v04.txt
    has 'TrkPPhi0 = 204.96.;', read as 204.96)."""
    try:
        return float(text)
    except ValueError:
        m = _LEADING_NUMBER.match(text.strip())
        if not m:
            raise
        return float(m.group(0))


@dataclass
class CRVGeometry:
    sector_names: list
    sector: np.ndarray      # [nbars] int
    module: np.ndarray
    layer: np.ndarray
    counter: np.ndarray
    center: np.ndarray      # [nbars, 3] Mu2e coordinates, mm
    halflen: np.ndarray     # [nbars, 3] half lengths along Mu2e x, y, z, mm
    local_to_world: np.ndarray  # [nbars, 3]: Mu2e axis of (thickness, width, length)
    orient: np.ndarray | None = None  # [nbars] prisms: +1 apex along layerDirection, -1 against it; None: no prisms
    # [nbars, 3, 3] rotated bars (align.bars.moved_geometry with module rotations): row k the Mu2e-frame unit vector of
    # local axis k (thickness, width, length); None: every bar on its file axes (local_to_world). halflen keeps the
    # bars' own half lengths on those file axes either way (local half lengths: half_local)
    axes: np.ndarray | None = None

    @property
    def nbars(self) -> int:
        return len(self.sector)

    def bar_index(self, sector, module, layer, counter):
        m = (self.sector == sector) & (self.module == module) & (self.layer == layer) & (self.counter == counter)
        return int(np.flatnonzero(m)[0])


def half_local(geom) -> np.ndarray:
    """[nbars, 3] half lengths along each bar's own (thickness, width, length) axes."""
    return np.take_along_axis(np.asarray(geom.halflen), np.asarray(geom.local_to_world), 1)


def bar_frames(geom) -> np.ndarray:
    """[nbars, 3, 3] row k the Mu2e-frame unit vector of each bar's local axis k (thickness, width, length): the
    rotated axes of a geometry with ``axes``, else the file axes (rows of the identity picked by local_to_world)."""
    axes = getattr(geom, "axes", None)
    return np.eye(3)[np.asarray(geom.local_to_world)] if axes is None else np.asarray(axes)


def rotated_bars(geom) -> np.ndarray:
    """[nbars] bool: bars whose axes differ from their file axes (all False without ``axes``)."""
    axes = getattr(geom, "axes", None)
    if axes is None:
        return np.zeros(len(geom.center), bool)
    return np.any(np.asarray(axes) != np.eye(3)[np.asarray(geom.local_to_world)], axis=(1, 2))


def bounds(geom):
    """(lo, hi) [nbars, 3]: the Mu2e-axis-aligned box of every bar, center -/+ halflen (bit for bit, the box of an
    unrotated bar), and for rotated bars the box that encloses the rotated bar."""
    c, h = np.asarray(geom.center), np.asarray(geom.halflen)
    if getattr(geom, "axes", None) is None:
        return c - h, c + h
    rot = rotated_bars(geom)
    ext = h.copy()
    if rot.any():
        ext[rot] = np.einsum("nk,nkj->nj", half_local(geom)[rot], np.abs(np.asarray(geom.axes)[rot]))
    return c - ext, c + ext


def to_local(geom, bar, points):
    """[n, 3] points (Mu2e frame, mm) in the frame of bar ``bar`` [n]: (thickness, width, length) from its centre."""
    bar = np.asarray(bar, np.int64)
    d = np.asarray(points, float) - np.asarray(geom.center)[bar]
    if getattr(geom, "axes", None) is None:
        return np.take_along_axis(d, np.asarray(geom.local_to_world)[bar], 1)
    return np.sum(np.asarray(geom.axes)[bar] * d[:, None, :], -1)


def from_local(geom, bar, local):
    """Inverse of :func:`to_local`: [n, 3] Mu2e-frame points of bar-frame coordinates ``local``."""
    bar = np.asarray(bar, np.int64)
    return np.asarray(geom.center)[bar] + np.sum(bar_frames(geom)[bar] * np.asarray(local, float)[:, :, None], 1)


def module_offsets(c: dict, name: str, nmod: int) -> np.ndarray:
    """[nmod, 3] per-module translations of sector ``name`` (mm, Mu2e frame): the optional ``crs.moduleOffsets<name>``
    (x, y, z per module) of the Offline crv-module-alignment geometry, added to every counter of the module after the
    module pitch and before the counter pitch (CosmicRayShieldMaker::makeSingleSector); zeros when absent."""
    v = c.get(f"crs.moduleOffsets{name}")
    if v is None:
        return np.zeros((nmod, 3))
    if len(v) != 3 * nmod:
        raise ValueError(f"crs.moduleOffsets{name}: {len(v)} values for {nmod} modules (3 per module)")
    return np.asarray(v, float).reshape(nmod, 3)


def from_offline_config(path: str) -> CRVGeometry:
    """Bars of an Offline counters file. Prism sectors (crs.counterProfile[<sector>] "prism", the Offline CRV prism
    geometry): halflen is the bounding box, counters every width / 2, modules at counters x width / 2 + gap x L /
    thickness (L the slanted face) with crs.prismInterlock, else (counters + 1) x width / 2 + gap; orient +1 for even
    module-local counters. Per-module translations ``crs.moduleOffsets<sector>`` (:func:`module_offsets`) are applied
    when present."""
    return from_config(parse_simpleconfig(open(path).read()))


def from_config(c: dict) -> CRVGeometry:
    """Bars of parsed counters-file declarations (:func:`parse_simpleconfig`); see :func:`from_offline_config`."""
    interlock = bool(c.get("crs.prismInterlock", False))
    orient = []
    names = c["crs.sectorNames"]
    n_layers = int(c["crs.nLayers"])
    thick, width = c["crs.scintillatorBarThickness"], c["crs.scintillatorBarWidth"]
    gap_small, gap_large, gap_mod = c["crs.gapSmall"], c["crs.gapLarge"], c["crs.gapBetweenModules"]
    gaps_layers = c["crs.gapBetweenLayers"]
    offset = c["crs.layerOffset"]
    rows = {k: [] for k in ("sector", "module", "layer", "counter", "center", "halflen", "l2w")}
    for isec, name in enumerate(names):
        layer_dir = np.array(c[f"crs.layerDirection{name}"])
        gap_dir = np.array(c[f"crs.gapDirection{name}"])
        off_dir = np.array(c[f"crs.offsetDirection{name}"])
        counters_only = bool(c.get(f"crs.countersOnly{name}", False))
        length = c[f"crs.scintillatorBarLength{name}"]
        nmod, ncnt = int(c[f"crs.nModules{name}"]), int(c[f"crs.nCountersPerModule{name}"])
        first = np.array(c[f"crs.firstCounter{name}"])
        mod_off = module_offsets(c, name, nmod)
        dl = dw = dt = 0
        for d in range(3):
            if gap_dir[d] == 0 and layer_dir[d] == 0:
                dl = d
            if gap_dir[d] != 0:
                dw = d
            if layer_dir[d] != 0:
                dt = d
        half = np.zeros(3)
        half[dl], half[dt], half[dw] = length / 2, thick / 2, width / 2
        layer_off = [np.zeros(3)]
        for j in range(1, n_layers):
            v = layer_off[-1] + thick * layer_dir
            if not counters_only:
                v = v + gaps_layers[j - 1] * layer_dir
            layer_off.append(v + offset * off_dir)
        v_small = (width + gap_small) * gap_dir
        v_large = (width + gap_large) * gap_dir
        v_mod = (width + gap_mod) * gap_dir
        prism = c.get(f"crs.counterProfile{name}", c.get("crs.counterProfile", "rectangle")) == "prism"
        if prism:
            if interlock and ncnt % 2:
                raise ValueError(f"{name}: interlocked prism modules need an even number of counters")
            v_cnt = 0.5 * width * gap_dir
            pitch = (ncnt * 0.5 * width + gap_mod * np.hypot(0.5 * width, thick) / thick if interlock
                     else (ncnt + 1) * 0.5 * width + gap_mod)
            v_pmod = pitch * gap_dir
        for im in range(nmod):
            for il in range(n_layers):
                for ic in range(ncnt):
                    pos = first + layer_off[il]
                    if prism:
                        pos = pos + im * v_pmod + mod_off[im] + ic * v_cnt
                    else:
                        pos = pos + im * ((ncnt // 2 - 1) * v_large + (ncnt // 2) * v_small) + im * v_mod
                        pos = pos + mod_off[im]
                        pos = pos + (ic // 2) * v_large + ((ic + 1) // 2) * v_small
                    orient.append((1 if ic % 2 == 0 else -1) if prism else 0)
                    for k, v in (("sector", isec), ("module", im), ("layer", il), ("counter", ic),
                                 ("center", pos), ("halflen", half), ("l2w", (dt, dw, dl))):
                        rows[k].append(v)
    return CRVGeometry(names, *(np.array(rows[k]) for k in ("sector", "module", "layer", "counter")),
                       np.array(rows["center"], float), np.array(rows["halflen"], float), np.array(rows["l2w"], int),
                       np.array(orient, np.int64) if any(orient) else None)


_BAR = re.compile(r"^CRSScintillatorBar_(\d+)_(\d+)_(\d+)_(\d+)(?:0x[0-9a-f]+)?$")


def gdml_global_placements(path: str):
    """Walk a GDML file from the world volume; yield (physvol name, logical volume name, global position [mm]).

    Only translations are composed: the Mu2e CRV and the extracted building have no rotated placements on the path to
    a bar (checked: any rotation on that path raises).
    """
    root = ET.parse(path).getroot()
    structure = root.find("structure")
    vols = {v.get("name"): v for v in structure.findall("volume")}
    world = root.find("setup/world").get("ref")
    defines = {p.get("name"): p for p in root.findall("define/position")}

    def pos_of(pv):
        p = pv.find("position")
        if p is None:
            pr = pv.find("positionref")
            p = defines.get(pr.get("ref")) if pr is not None else None
        if p is None:
            return np.zeros(3)
        scale = {"mm": 1.0, "cm": 10.0, "m": 1000.0}[p.get("unit", "mm")]
        return scale * np.array([float(p.get(a, 0)) for a in "xyz"])

    def has_rotation(pv):
        r = pv.find("rotation")
        return pv.find("rotationref") is not None or (r is not None and any(float(r.get(a, 0)) for a in "xyz"))

    stack = [(world, np.zeros(3), False)]
    while stack:
        lv, origin, rotated = stack.pop()
        for pv in vols[lv].findall("physvol"):
            child = pv.find("volumeref").get("ref")
            gpos = origin + pos_of(pv)
            rot = rotated or has_rotation(pv)
            yield _strip_ptr(pv.get("name")), child, gpos, rot
            if child in vols:
                stack.append((child, gpos, rot))


def gdml_box_halflengths(path: str) -> dict:
    root = ET.parse(path).getroot()
    out = {}
    for b in root.findall("solids/box"):
        scale = {"mm": 1.0, "cm": 10.0, "m": 1000.0}[b.get("lunit", "mm")]
        out[b.get("name")] = 0.5 * scale * np.array([float(b.get(a)) for a in ("x", "y", "z")])
    return out


def from_gdml(path: str, sector_names: list) -> tuple[CRVGeometry, int]:
    """Bars from a GDML export, in Geant4 world coordinates. Returns (geometry, number of rotated bars)."""
    root = ET.parse(path).getroot()
    lv_solid = {v.get("name"): v.find("solidref").get("ref") for v in root.find("structure").findall("volume")}
    boxes = gdml_box_halflengths(path)
    rows = []
    nrot = 0
    for name, lv, gpos, rot in gdml_global_placements(path):
        m = _BAR.match(name)
        if not m:
            continue
        nrot += int(rot)
        s, mo, la, co = map(int, m.groups())
        rows.append((s, mo, la, co, gpos, boxes[lv_solid[lv]]))
    rows.sort(key=lambda r: r[:4])
    a = list(zip(*rows))
    half = np.array(a[5])
    l2w = np.stack([np.argmin(half, 1), np.zeros(len(half), int), np.argmax(half, 1)], 1)
    l2w[:, 1] = 3 - l2w[:, 0] - l2w[:, 2]
    return CRVGeometry(sector_names, *(np.array(x) for x in a[:4]), np.array(a[4]), half, l2w), nrot


def parse_g4_printout(log_path: str) -> dict:
    """constructCRV.cc verbosity-5 lines: 'CRSScintillatorBar_s_m_l_c (x,y,z)' in Mu2e coordinates, ~6 digits."""
    pat = re.compile(r"^CRSScintillatorBar_(\d+)_(\d+)_(\d+)_(\d+) \(([^,]+),([^,]+),([^)]+)\)")
    out = {}
    for line in open(log_path):
        m = pat.match(line)
        if m:
            out[tuple(map(int, m.groups()[:4]))] = np.array([float(v) for v in m.groups()[4:]])
    return out
