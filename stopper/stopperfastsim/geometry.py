"""Free-standing cosmic-muon stopper upstream of the tracker: a layered stack at any pose, as convex pieces.

A stack is rows of layers in its own frame (u along the length, v across the rows, w through the layers, right-handed,
origin at the stack centre): every row holds the same layers along w; each layer is a box of one material with its
own thickness, length (along u) and height (along v, centred in the row). Air layers are spacing only (no piece: the
transports take air outside their pieces). The pose places the centre in the Mu2e frame and turns the stack:

* tilt about x: 90 deg = upright (w along +z, the beam direction; v up), 0 deg = flat (w up);
  w = (0, cos t, sin t), v = (0, sin t, -cos t), u = +x;
* then yaw about y (turns the length axis out of x).

`Stack.pieces()` gives hepsimkernels.world pieces (material name, planes [6, 4] with n . x <= c inside, lo, hi), so
world.PieceSet(...).column and transport.step_transport see the stack as any other world. `locate` finds the piece
holding each point (the stop point of a muon), `local` takes points and directions to the stack frame.

A stopper is described by a spec (a dict, e.g. from a JSON file; `stack_from_spec`, `load_spec`): its rows and layers,
or the `crv_module` builder (a stock-like CRV module of a given size). Specific stopper designs are inputs, not part of
this package. Placement helpers set the downstream face a given distance upstream of the tracker (`in_front_of`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace

import numpy as np

AIR = "G4_AIR"
SCINT = "G4_POLYSTYRENE"
AL = "G4_Al"
AL6061 = "Al6061"


@dataclass(frozen=True)
class Layer:
    material: str             # materials registry name; AIR = spacing only
    thickness: float          # mm along w
    length: float             # mm along u
    height: float             # mm along v (centred in the row)
    role: str = ""            # "counter", "plate", "absorber", ... (for the tag and the per-material tallies)


@dataclass(frozen=True)
class Pose:
    centre: tuple = (0.0, 0.0, 0.0)   # Mu2e frame [mm]
    tilt_deg: float = 90.0
    yaw_deg: float = 0.0


@dataclass(frozen=True)
class Stack:
    layers: tuple                     # Layer per position along w, from -w (upstream when upright) to +w
    rows: int = 1
    row_pitch: float = 0.0            # mm along v between row centres (>= the tallest layer)
    pose: Pose = field(default_factory=Pose)
    name: str = ""

    def __post_init__(self):
        if self.rows < 1 or not self.layers:
            raise ValueError("a stack needs at least one row and one layer")
        if any(l.thickness <= 0 or l.length <= 0 or l.height <= 0 for l in self.layers):
            raise ValueError("layer sizes must be positive")
        if self.rows > 1 and self.row_pitch < max(l.height for l in self.layers) - 1e-9:
            raise ValueError("row_pitch below the tallest layer: rows would overlap")

    # --- frame ---------------------------------------------------------------------------------------------------
    @property
    def axes(self):
        """(u, v, w) unit vectors [3, 3] in the Mu2e frame (rows of the matrix)."""
        t, y = math.radians(self.pose.tilt_deg), math.radians(self.pose.yaw_deg)
        u = np.array([1.0, 0.0, 0.0])
        v = np.array([0.0, math.sin(t), -math.cos(t)])
        w = np.array([0.0, math.cos(t), math.sin(t)])
        ry = np.array([[math.cos(y), 0.0, math.sin(y)], [0.0, 1.0, 0.0], [-math.sin(y), 0.0, math.cos(y)]])
        return np.stack([ry @ u, ry @ v, ry @ w])

    @property
    def thickness(self):
        return float(sum(l.thickness for l in self.layers))

    @property
    def height(self):
        return float((self.rows - 1) * self.row_pitch + max(l.height for l in self.layers))

    @property
    def length(self):
        return float(max(l.length for l in self.layers))

    def local(self, x, d=None):
        """Points x [n, 3] (and directions d) in the stack frame (u, v, w)."""
        A = self.axes
        xl = (np.asarray(x, float) - np.asarray(self.pose.centre, float)) @ A.T
        return xl if d is None else (xl, np.asarray(d, float) @ A.T)

    def to_global(self, xl):
        return np.asarray(xl, float) @ self.axes + np.asarray(self.pose.centre, float)

    # --- boxes ---------------------------------------------------------------------------------------------------
    def boxes(self):
        """Local boxes of the material layers: (lo [P, 3], hi [P, 3], material [P], row [P], layer index [P], role [P])."""
        lo, hi, mat, row, lay, role = [], [], [], [], [], []
        w0 = -0.5 * self.thickness
        v0 = -0.5 * (self.rows - 1) * self.row_pitch
        for j, l in enumerate(self.layers):
            w1 = w0 + l.thickness
            if l.material != AIR:
                for r in range(self.rows):
                    vc = v0 + r * self.row_pitch
                    lo.append((-0.5 * l.length, vc - 0.5 * l.height, w0))
                    hi.append((0.5 * l.length, vc + 0.5 * l.height, w1))
                    mat.append(l.material)
                    row.append(r)
                    lay.append(j)
                    role.append(l.role)
            w0 = w1
        return (np.array(lo, float).reshape(-1, 3), np.array(hi, float).reshape(-1, 3), np.array(mat, object),
                np.array(row, int), np.array(lay, int), np.array(role, object))

    def envelope(self):
        """Local bounding box of the whole stack (lo, hi)."""
        h = np.array([0.5 * self.length, 0.5 * self.height, 0.5 * self.thickness])
        return -h, h

    def global_bbox(self, pad=0.0):
        """Axis-aligned Mu2e-frame box holding the stack (its eight corners), padded."""
        lo, hi = self.envelope()
        c = np.array([[a, b, e] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for e in (lo[2], hi[2])])
        g = self.to_global(c)
        return g.min(0) - pad, g.max(0) + pad

    def pieces(self):
        """hepsimkernels.world pieces: (material, planes [6, 4] as n . x <= c, global lo, global hi) per box."""
        A = self.axes
        c0 = np.asarray(self.pose.centre, float)
        out = []
        lo, hi, mat, *_ = self.boxes()
        for a, b, m in zip(lo, hi, mat):
            planes = []
            for k in range(3):
                n = A[k]
                planes.append((*n, float(n @ c0 + b[k])))          # u_k . (x - c0) <= hi_k
                planes.append((*(-n), float(-(n @ c0) - a[k])))    # -u_k . (x - c0) <= -lo_k
            corners = np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
            g = self.to_global(corners)
            out.append((m, np.array(planes, float), g.min(0), g.max(0)))
        return out

    def locate(self, x, tol=1e-6):
        """Index into boxes() of the box holding each point x [n, 3] (-1 outside every material box); a point on a
        shared face goes to the first box."""
        xl = self.local(x)
        lo, hi, *_ = self.boxes()
        inside = ((xl[:, None, :] >= lo[None] - tol) & (xl[:, None, :] <= hi[None] + tol)).all(-1)
        idx = np.argmax(inside, axis=1)
        return np.where(inside.any(1), idx, -1)

    def material_mass_kg(self, densities):
        """Mass [kg] per material from densities {name: g/cm3}."""
        lo, hi, mat, *_ = self.boxes()
        vol = np.prod(hi - lo, axis=1) * 1e-3          # cm3
        out = {}
        for v, m in zip(vol, mat):
            out[m] = out.get(m, 0.0) + v * densities[m] * 1e-3
        return out

    def with_pose(self, **kw):
        return replace(self, pose=replace(self.pose, **kw))


# --- builders --------------------------------------------------------------------------------------------------------

# Stock CRV counter layers (Offline crv_counters_v10): 19.80 mm bars, Al absorbers of 9.525 mm between bar layers, a
# 12.7 mm Al strong back on one face and a 3.175 mm Al sheet on the other.
BAR_T = 19.8
CRV_ABSORBER, CRV_SHEET, CRV_BACK = 9.525, 3.175, 12.7


def crv_module(length, height, pose=Pose(), n_layers=4):
    """A stock-like CRV module, `length` x `height` mm: strong back (at -w, upstream when upright), n_layers bar layers
    with absorbers between them, sheet."""
    ls = [Layer(AL, CRV_BACK, length, height, "strongback")]
    for j in range(n_layers):
        ls.append(Layer(SCINT, BAR_T, length, height, f"bar{j + 1}"))
        if j < n_layers - 1:
            ls.append(Layer(AL, CRV_ABSORBER, length, height, "absorber"))
    ls.append(Layer(AL, CRV_SHEET, length, height, "sheet"))
    return Stack(tuple(ls), rows=1, pose=pose, name="crv_module")


def stack_from_spec(spec, pose=None):
    """A Stack from a spec dict:

      {"name": str, "rows": int, "row_pitch": mm,
       "layers": [{"material": str, "thickness": mm, "length": mm, "height": mm, "role": str}, ...]}

    (layers from -w to +w; material "G4_AIR" is spacing only), or {"name": str, "builder": "crv_module", "length": mm,
    "height": mm, "n_layers": int}. An optional "pose" ({"centre", "tilt_deg", "yaw_deg"}) is used unless `pose` is
    given. Other keys (e.g. "gap_mm" for the command line, notes) are ignored here."""
    if pose is None:
        pose = Pose(**{k: (tuple(v) if k == "centre" else float(v)) for k, v in spec.get("pose", {}).items()})
    if spec.get("builder") == "crv_module":
        s = crv_module(float(spec["length"]), float(spec["height"]), pose, int(spec.get("n_layers", 4)))
        return replace(s, name=spec.get("name", s.name))
    if "builder" in spec:
        raise ValueError(f"unknown stopper builder {spec['builder']!r}")
    layers = tuple(Layer(l["material"], float(l["thickness"]), float(l["length"]), float(l["height"]),
                         l.get("role", "")) for l in spec["layers"])
    return Stack(layers, rows=int(spec.get("rows", 1)), row_pitch=float(spec.get("row_pitch", 0.0)), pose=pose,
                 name=spec.get("name", ""))


def load_spec(path):
    """A stopper spec from a JSON file (see stack_from_spec)."""
    with open(path) as f:
        return json.load(f)


def in_front_of(stack, z_face, gap, y=0.0, x=0.0):
    """The stack at its pose's tilt and yaw with its most downstream point `gap` mm upstream of the plane z = z_face
    (e.g. the tracker's first straw plane), centred at (x, y)."""
    s = stack.with_pose(centre=(x, y, 0.0))
    lo, hi = s.global_bbox()
    return s.with_pose(centre=(x, y, z_face - gap - hi[2]))
