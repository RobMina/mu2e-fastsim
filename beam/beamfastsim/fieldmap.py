"""G4BL-format Mu2e field maps (BFieldMaps/<set>/<Map>.header + .bin) and a batched trilinear lookup in JAX.

Binary layout (Offline BFieldManagerMaker::readG4BLBinary): 4-byte 0xDEADBEEF marker, then Hep3Vector doubles
(Bx, By, Bz in T) for every grid point, index ix*ny*nz + iy*nz + iz. Interpolation as BFGridMap::interpolateTriLinear;
points outside the grid get B = 0. The map type and the lookup are hepsimkernels.field_jax (GridMap, grid_field); the
Mu2e part kept here is the reader with the opt-in per-map scale of mu2efastsim.bfield_scale (applied in float64,
before the cast).
"""
import os
import re

import numpy as np

from hepsimkernels import field_jax as FJ
from mu2efastsim import bfield_scale

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

MARKER = 0xDEADBEEF

FieldMap = FJ.GridMap      # (lo, d, n, B): hepsimkernels.field_jax.GridMap


def read_header(path):
    with open(path) as f:
        text = f.read()
    g = dict((k, float(v)) for k, v in re.findall(r'(\w+)=([-\d.eE+]+)', text.split("grid", 1)[1].split("\n")[0]))
    lo = np.array([g["X0"], g["Y0"], g["Z0"]])
    d = np.array([g["dX"], g["dY"], g["dZ"]])
    n = np.array([int(g["nX"]), int(g["nY"]), int(g["nZ"])])
    return lo, d, n


def load(header_path, dtype=np.float64):
    """FieldMap from a .header and its sibling .bin (numpy arrays; move to device with to_device)."""
    lo, d, n = read_header(header_path)
    binf = header_path[: -len(".header")] + ".bin"
    npts = int(np.prod(n))
    size = os.path.getsize(binf)
    if size != 4 + 24 * npts:
        raise ValueError(f"{binf}: size {size} is not marker + {npts} Hep3Vectors (old format with coordinates?)")
    marker = np.fromfile(binf, dtype=np.uint32, count=1)[0]
    if marker != MARKER:
        raise ValueError(f"{binf}: endian marker {marker:#x}")
    B = np.fromfile(binf, dtype=np.float64, offset=4).reshape(n[0], n[1], n[2], 3)
    f = bfield_scale.factor(header_path)      # opt-in per-map scale (MU2EFS_BFIELD_MAPSCALE); 1.0 when unset
    if f != 1.0:
        B = B * f                             # in float64, before the cast, as Offline scales the double field
    return FieldMap(lo, d, n, B.astype(dtype))


def to_device(fm):
    return FieldMap(jnp.asarray(fm.lo), jnp.asarray(fm.d), jnp.asarray(fm.n), jnp.asarray(fm.B))


field = FJ.grid_field      # B [T] at positions (N, 3) [mm], zero outside the grid (Offline interpolateTriLinear)
