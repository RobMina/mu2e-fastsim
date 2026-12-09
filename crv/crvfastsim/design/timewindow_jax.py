"""The window search of veto.time_window_factor on the JAX device (time window backend "jax").

The host keeps the candidates, the screening, the FEB weights and the hit patterns' probabilities. With track keys
(the scoring's path) the device draws each group's keyed samples (veto._keyed_normal / _keyed_uniform: splitmix64 on
uint64, Box-Muller) for its own candidate slots only and forms the hit times (window_q_keyed); without keys the host
draws them and passes the times (window_q). Then, per side and time sample:
  1. the layers in the window of every anchor candidate (bitwise OR over the candidates within anchor + window);
  2. every hit pattern (2^N) that holds the anchor's layer and at least k layers of that window;
  3. q = sum over patterns of P(pattern) [pattern passes], summed in pattern order (lax.fori_loop).
Steps 1 and 2 are integer and comparison logic on float64 times; step 3 sums in a fixed order per group. A group's q
does not depend on the batch (a subset rescore reproduces the full one). It differs from numpy's only by float
rounding: of the pattern sum (~1e-16 relative), and with device draws of log / cos / sqrt in the samples (an ulp),
which moves a sampled time across a window edge only with probability ~1e-16. Groups are bucketed by their own
candidate count and padded to powers of two (few compiles).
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
    """Groups per device call: a power of two with [groups, samples, k_pad, max(k_pad, patterns)] within ELEMENTS."""
    g = max(1, ELEMENTS // max(1, int(n_samples) * max(int(n_patterns), int(k_pad)) * int(k_pad)))
    return 1 << int(np.floor(np.log2(g)))


_GOLD, _MIX1, _MIX2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def _mix(x):
    """splitmix64 finaliser on uint64 (veto._mix; uint64 arithmetic wraps)."""
    x = x + _GOLD
    x = (x ^ (x >> np.uint64(30))) * _MIX1
    x = (x ^ (x >> np.uint64(27))) * _MIX2
    return x ^ (x >> np.uint64(31))


def _uniform(kk, stream, ctr):
    """veto._keyed_uniform: kk [G] uint64, ctr [...] uint64 counters -> [G, ...] in (0, 1)."""
    base = _mix(kk ^ _mix(jnp.asarray(np.uint64(stream))))
    h = _mix(base.reshape((-1,) + (1,) * ctr.ndim) ^ _mix(ctr)[None])
    return ((h >> jnp.uint64(11)).astype(jnp.float64) + 0.5) * 2.0 ** -53


def _normal(kk, stream, ctr):
    """veto._keyed_normal: Box-Muller on the uniform streams 2 stream and 2 stream + 1."""
    u1, u2 = _uniform(kk, 2 * stream, ctr), _uniform(kk, 2 * stream + 1, ctr)
    return jnp.sqrt(-2.0 * jnp.log(u1)) * jnp.cos(2.0 * jnp.pi * u2)


@partial(jax.jit, static_argnames=("side", "nmax", "n_samples", "use_phase"))
def _window_q_keyed(kk, T, Sd, A, phase, lay, valid, W, k, pb, side, nmax, n_samples, use_phase):
    b, kf = T.shape[1], A.shape[2]
    s_ = jnp.arange(n_samples, dtype=jnp.uint64)
    j_ = jnp.arange(b, dtype=jnp.uint64)
    ctr = (s_[:, None] << jnp.uint64(40)) | (jnp.uint64(side) << jnp.uint64(20)) | j_[None, :]   # (S, 2, Kmax) index
    z = _normal(kk, 1, ctr)                                                          # [G, S, b], stream 1
    ts = T[:, None, :] + Sd[:, None, :] * z
    if use_phase:
        f_ = jnp.arange(kf, dtype=jnp.uint64)
        U = _uniform(kk, 0, (s_[:, None] << jnp.uint64(20)) | f_[None, :]) * phase  # [G, S, KF]
        ts = ts + jnp.einsum("gsf,gkf->gsk", U, A, precision=jax.lax.Precision.HIGHEST)
    ts = jnp.where(valid[:, None, :], ts, jnp.nan)
    return _q(ts, lay, valid, W, k, pb, nmax)


@partial(jax.jit, static_argnames=("nmax",))
def _window_q(ts, lay, valid, W, k, pb, nmax):
    return _q(ts, lay, valid, W, k, pb, nmax)


def _q(ts, lay, valid, W, k, pb, nmax):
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


def window_q_keyed(kk, side, T, Sd, A, phase, lay, valid, W, k, pb, nmax, n_samples):
    """q [c, S] as window_q, with the keyed samples drawn on the device: kk [c] uint64 (the group keys mixed with the
    seed, as veto.time_window_factor), T, Sd [c, K] the candidates' mean time and sd on this side, A [c, K, KF] their
    FEB weights (used when phase > 0)."""
    c, K = T.shape
    S = int(n_samples)
    out = np.empty((c, S))
    if not c:
        return out
    P = 1 << int(nmax)
    use_phase = bool(phase > 0)
    kf = int(_pow2(A.shape[2])) if use_phase else 1
    kb = _pow2(valid.sum(1), 2)
    kk_ = np.minimum(np.asarray(k, np.int64), 1 << 30).astype(np.int32)
    kk = np.asarray(kk, np.uint64)
    for b in np.unique(kb):
        rows = np.flatnonzero(kb == b)
        b = int(b)
        kc = min(b, K)
        ch = chunk_groups(S, P, b)
        for a in range(0, len(rows), ch):
            r = rows[a:a + ch]
            n = len(r)
            m = min(ch, int(_pow2(n)))
            key = np.zeros(m, np.uint64)
            key[:n] = kk[r]
            t_ = np.zeros((m, b))
            t_[:n, :kc] = T[r, :kc]
            s_ = np.zeros((m, b))
            s_[:n, :kc] = Sd[r, :kc]
            a_ = np.zeros((m, b, kf))
            if use_phase:
                a_[:n, :kc, :A.shape[2]] = A[r, :kc]
            l_ = np.zeros((m, b), np.int32)
            l_[:n, :kc] = lay[r, :kc]
            v_ = np.zeros((m, b), bool)
            v_[:n, :kc] = valid[r, :kc]
            w_ = np.zeros(m)
            w_[:n] = W[r]
            k_ = np.full(m, 1 << 30, np.int32)
            k_[:n] = kk_[r]
            p_ = np.zeros((m, P))
            p_[:n] = pb[r]
            q = _window_q_keyed(jnp.asarray(key), jnp.asarray(t_), jnp.asarray(s_), jnp.asarray(a_), float(phase),
                                jnp.asarray(l_), jnp.asarray(v_), jnp.asarray(w_), jnp.asarray(k_), jnp.asarray(p_),
                                int(side), int(nmax), S, use_phase)
            out[r] = np.asarray(q)[:n]
    return out
