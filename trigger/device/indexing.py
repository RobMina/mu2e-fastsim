"""Index helpers of the device trigger with no dependency beyond JAX (helix, time clusters)."""
from __future__ import annotations

import jax
import jax.numpy as jnp


def nonzero1(mask, size, fill_value=0):
    """jnp.nonzero(mask, size=size, fill_value=fill_value)[0] for a 1-D boolean mask, without its bincount (a scatter-add;
    on a CPU under vmap its batched index arrays show up as copy time in the W8 profile): entry s is the number of
    positions whose running count of True is <= s, i.e. the index of the (s+1)-th True, from one integer compare-and-sum
    [size, n]; the same integers (and dtype) as jnp.nonzero, fill_value past the last True. On a CPU backend only (at
    trace time); elsewhere jnp.nonzero itself (the compare-and-sum is not measured on a GPU)."""
    if jax.default_backend() != "cpu":
        return jnp.nonzero(mask, size=size, fill_value=fill_value)[0]
    c = jnp.cumsum(mask)                                                  # nonzero's own running count (same dtype)
    s = jnp.arange(size, dtype=c.dtype)
    first = jnp.sum(c[None, :] <= s[:, None], axis=1, dtype=c.dtype) % mask.shape[0]
    return jnp.where(s >= c[-1], jnp.asarray(fill_value, c.dtype), first)
