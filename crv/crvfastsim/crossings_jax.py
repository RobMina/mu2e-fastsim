"""Bounded, device-resident ray/box crossings, ordered by entry distance per track: hepsimkernels.crossings_jax.topk
(the code moved there) with the CRV field name `bar` for the box index.

No dense crossing array is copied to the host. The caller checks overflow before
publishing tables; capacity is a resource limit, never a physics cut.
"""
from typing import NamedTuple

import mu2efastsim  # noqa: F401  (first: it sets the MU2EFS_ settings prefix of hepsimkernels)
from hepsimkernels.crossings_jax import slab, topk  # noqa: F401  (slab: re-exported for callers)


class Crossings(NamedTuple):
    bar: object
    entry: object
    exit: object
    valid: object
    overflow: object


def crossings(origin, direction, lo, hi, capacity=64, active=None):
    """Padded [track, capacity] crossings; ties retain ascending bar order."""
    return Crossings(*topk(origin, direction, lo, hi, capacity=capacity, active=active))
