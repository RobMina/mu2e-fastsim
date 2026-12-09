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


def _pow2(n, lo=1):
    """Smallest power of two >= max(n, lo) (elementwise)."""
    n = np.maximum(np.asarray(n, np.int64), lo)
    return np.left_shift(1, np.ceil(np.log2(n)).astype(np.int64))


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


def window_q(ts, lay, valid, W, k, pb, nmax):
    """q [c, S] (float64): P(a k-layer coincidence within the window) per group and time sample, from ts [c, S, K]
    (NaN: empty slot), lay [c, K], valid [c, K] (a group's candidates in its first slots), W [c] ns, k [c],
    pb [c, 2^nmax] (P of each hit pattern). Groups are bucketed by their own candidate count (padded to a power of two),
    so a few crowded groups do not widen the rest; each bucket runs in device calls of a power-of-two group count."""
    c, S, K = ts.shape
    out = np.empty((c, S))
    if not c:
        return out
    P = 1 << int(nmax)
    kb = _pow2(valid.sum(1), 2)
    kk = np.minimum(np.asarray(k, np.int64), 1 << 30).astype(np.int32)
    for b in np.unique(kb):
        rows = np.flatnonzero(kb == b)
        b = int(b)
        kc = min(b, K)
        ch = chunk_groups(S, P, b)
        for a in range(0, len(rows), ch):
            r = rows[a:a + ch]
            n = len(r)
            m = min(ch, int(_pow2(n)))
            t_ = np.full((m, S, b), np.nan)
            t_[:n, :, :kc] = ts[r, :, :kc]
            l_ = np.zeros((m, b), np.int32)
            l_[:n, :kc] = lay[r, :kc]
            v_ = np.zeros((m, b), bool)
            v_[:n, :kc] = valid[r, :kc]
            w_ = np.zeros(m)
            w_[:n] = W[r]
            k_ = np.full(m, 1 << 30, np.int32)
            k_[:n] = kk[r]
            p_ = np.zeros((m, P))
            p_[:n] = pb[r]
            q = _window_q(jnp.asarray(t_), jnp.asarray(l_), jnp.asarray(v_), jnp.asarray(w_), jnp.asarray(k_),
                          jnp.asarray(p_), int(nmax))
            out[r] = np.asarray(q)[:n]
    return out
