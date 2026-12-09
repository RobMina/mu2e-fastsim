"""The window search of veto.time_window_factor on the JAX device (time window backend "jax").

The host keeps everything that sets the numbers: candidates, screening, the keyed random samples and the sampled hit
times ts [groups, samples, candidates] (float64, NaN for an empty slot). The device runs the part that dominates the
numpy path, per side and time sample:
  1. the layers in the window of every anchor candidate (bitwise OR over the candidates within anchor + window);
  2. every hit pattern (2^N) that holds the anchor's layer and at least k layers of that window;
  3. q = sum over patterns of P(pattern) [pattern passes], summed in pattern order (lax.fori_loop).
Steps 1 and 2 are integer and comparison logic on the same float64 times, so they equal numpy's exactly; step 3 sums in
a fixed order per group, so a group's q does not depend on the batch (a subset rescore reproduces the full one), and
differs from numpy's einsum only by float rounding (~1e-16 relative). Shapes are padded to powers of two (few
compiles).
"""
from __future__ import annotations

from functools import partial

import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

ELEMENTS = 1 << 24     # [groups, samples, candidates, patterns] elements per device call


def pad_k(k):
    """Candidate slots padded to a power of two (at least 2)."""
    return 1 << max(1, int(np.ceil(np.log2(max(int(k), 2)))))


def chunk_groups(n_samples, n_patterns, k_pad):
    """Groups per device call: a power of two with [groups, samples, k_pad, patterns] within ELEMENTS."""
    g = max(1, ELEMENTS // max(1, int(n_samples) * int(n_patterns) * int(k_pad)))
    return 1 << int(np.floor(np.log2(g)))


@partial(jax.jit, static_argnames=("nmax",))
def _window_q(ts, lay, valid, W, k, pb, nmax):
    P = 1 << nmax
    B = jnp.arange(P, dtype=jnp.int32)
    lbit = jnp.left_shift(jnp.int32(1), lay)                                         # [G, K]
    a = ts[:, :, :, None]                                                            # anchor
    j = ts[:, :, None, :]
    inw = (j >= a) & (j <= a + W[:, None, None, None])                               # [G, S, K, K]
    mem = jnp.where(inw, lbit[:, None, None, :], 0)
    mem = jax.lax.reduce(mem, jnp.int32(0), jax.lax.bitwise_or, (3,))               # [G, S, K] layers in window
    cnt = jax.lax.population_count(B[None, None, None, :] & mem[..., None])          # [G, S, K, P]
    holds = ((B[None, None, :] >> lay[:, :, None]) & 1).astype(bool)                 # [G, K, P] pattern has anchor
    ok = (valid[:, None, :, None] & holds[:, None] & (cnt >= k[:, None, None, None])).any(2)   # [G, S, P]

    def add(p, acc):
        return acc + pb[:, p, None] * ok[:, :, p]
    return jax.lax.fori_loop(0, P, add, jnp.zeros(ok.shape[:2], jnp.float64))


def window_q(ts, lay, valid, W, k, pb, nmax, k_pad, chunk):
    """q [c, S] (float64): P(a k-layer coincidence within the window) per group and time sample, from ts [c, S, K]
    (NaN: empty slot), lay [c, K], valid [c, K], W [c] ns, k [c], pb [c, 2^nmax] (P of each hit pattern)."""
    c, S, K = ts.shape
    if K > k_pad:
        raise ValueError(f"time window jax: {K} candidate slots > padding {k_pad}")
    out = np.empty((c, S))
    for a in range(0, c, chunk):
        n = min(chunk, c - a)
        t_ = np.full((chunk, S, k_pad), np.nan)
        t_[:n, :, :K] = ts[a:a + n]
        l_ = np.zeros((chunk, k_pad), np.int32)
        l_[:n, :K] = lay[a:a + n]
        v_ = np.zeros((chunk, k_pad), bool)
        v_[:n, :K] = valid[a:a + n]
        w_ = np.zeros(chunk)
        w_[:n] = W[a:a + n]
        kk = np.full(chunk, 1 << 30, np.int32)
        kk[:n] = np.minimum(np.asarray(k[a:a + n], np.int64), 1 << 30)
        p_ = np.zeros((chunk, pb.shape[1]))
        p_[:n] = pb[a:a + n]
        q = _window_q(jnp.asarray(t_), jnp.asarray(l_), jnp.asarray(v_), jnp.asarray(w_), jnp.asarray(kk),
                      jnp.asarray(p_), int(nmax))
        out[a:a + n] = np.asarray(q)[:n]
    return out
