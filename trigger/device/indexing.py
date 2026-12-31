"""Index helpers of the device trigger with no dependency beyond JAX (time clusters)."""
from __future__ import annotations

import jax
import jax.numpy as jnp


def nonzero1(mask, size, fill_value=0):
    """jnp.nonzero(mask, size=size, fill_value=fill_value)[0] for a 1-D boolean mask, without its bincount (a scatter-add;
    on a CPU under vmap its batched index arrays show up as copy time in the W8 profile): entry s is the first position
    whose running count of True reaches s + 1, i.e. the index of the (s+1)-th True, from a binary search of the running
    count (size x log2(n) compares, no [size, n] intermediate; the running count itself is n long, as in jnp.nonzero);
    the same integers (and dtype) as jnp.nonzero, fill_value past the last True. The search is unrolled (the variant
    timed; scan and scan_unrolled share one implementation and give the same integers). On a CPU backend only (at
    trace time; the search is not measured on a GPU) and for a non-empty 1-D boolean mask with an integer fill_value;
    otherwise jnp.nonzero itself."""
    n = mask.shape[0]
    if (jax.default_backend() != "cpu" or mask.ndim != 1 or n == 0 or mask.dtype != jnp.bool_
            or not isinstance(fill_value, int) or isinstance(fill_value, bool)):
        return jnp.nonzero(mask, size=size, fill_value=fill_value)[0]
    c = jnp.cumsum(mask)                                                  # nonzero's own running count (same dtype)
    s = jnp.arange(size, dtype=c.dtype)
    first = jnp.searchsorted(c, s + 1, side="left", method="scan_unrolled").astype(c.dtype)
    return jnp.where(s >= c[-1], jnp.asarray(fill_value, c.dtype), first)
