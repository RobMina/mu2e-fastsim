"""Explicit-key JAX ionisation clusters, with the distributions of :mod:`digi`.

Only shape selection, padding, compaction and minion electron expansion run on the
host. Device kernels use bounded step batches and power-of-two cluster buckets.
Random streams are folded by the step's identity (step_ids: its event and its rank among that event's steps) and the
cluster ordinal, so an event's draws do not depend on the other events of the batch; resource batch changes preserve
those keys. Arithmetic need not be bitwise across devices.
Minion residual energy is exhausted by an uncapped, masked JAX while loop.

JAX is optional until a public function is called; this backend enables float64 (x64); the sampling kernels follow
the tracker device float (trkfastsim.devfloat), the standalone gain and wire helpers stay float64.
An allocation exceeding MAX_CLUSTER_BUCKET raises OverflowError, never truncates a
physics tail. Callers may raise that resource limit explicitly before retrying.
"""
from functools import partial

import numpy as np

from hepsimkernels.device.rng import poisson_chunks as _poisson_chunks, poisson_stable as _poisson_stable

try:
    import jax
    import jax.numpy as jnp
    from jax import lax, random
except ImportError:
    jax = None
else:
    jax.config.update("jax_enable_x64", True)
    from trkfastsim import devfloat as df
    df.register(__name__)

__all__ = ["make_clusters", "cluster_gain", "wire_coordinates"]
# BATCH_SIZE (4096 on a GPU backend, else 128) is resolved on first use, not at import, so importing this module does
# not create a JAX backend; setting it on the module overrides it.


def __getattr__(name):
    if name != "BATCH_SIZE":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = 4096 if jax is not None and jax.default_backend() == "gpu" else 128
    globals()[name] = value
    return value


def _batch_size():
    g = globals()
    return g["BATCH_SIZE"] if "BATCH_SIZE" in g else __getattr__("BATCH_SIZE")


MAX_SAMPLE_LANES = 262144
MAX_CLUSTER_BUCKET = 4096
MAX_DRIFT_CLUSTERS = 4_000_000
# minion electron fill: loop bodies per device-loop iteration (> 1: the loop predicate is read back 1/N as often; the
# extra bodies past a lane's end are identity, so outputs are unchanged) and the searchsorted method of the truncated
# draw ("scan": a device loop per call; "compare_all": one comparison pass, the same indices)
MINION_UNROLL = 1
SEARCH_METHOD = "scan"


def _require_jax():
    if jax is None:
        raise ImportError("JAX is required for the JAX digitisation backend")


def _jit(fun=None, **kwargs):
    if fun is None:
        return partial(_jit, **kwargs)
    return df.jit(fun, **kwargs) if jax is not None else fun


def _jit64(fun):
    return jax.jit(fun) if jax is not None else fun


def _fold(keys, tag):
    return jax.vmap(lambda k: random.fold_in(k, tag))(keys)


def _step_keys(key, idx):
    """One key per step from its 64-bit identity (step_ids: rank in the low word, event in the high word)."""
    lo = idx.astype(jnp.uint32)
    hi = (idx.astype(jnp.uint64) >> 32).astype(jnp.uint32)
    keys = jax.vmap(lambda i: random.fold_in(key, i))(lo)
    return jax.vmap(random.fold_in)(keys, hi)


def step_ids(ev, valid=None):
    """Each step's random-stream identity: event << 32 | the step's rank among the valid steps of its event, in row
    order (0 on invalid rows). The draws keyed by it depend on the event and the event's own steps only: not on the
    other events of the batch, on padding rows, or on where the event's steps sit in the batch. NumPy in, NumPy out
    (host); otherwise jax.numpy."""
    if isinstance(ev, np.ndarray) and (valid is None or isinstance(valid, np.ndarray)):
        ev = ev.astype(np.int64)
        valid = np.ones(len(ev), bool) if valid is None else np.asarray(valid, bool)
        key = np.where(valid, ev, np.iinfo(np.int64).max)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        rank = np.empty(len(ev), np.int64)
        rank[order] = np.arange(len(ev)) - np.searchsorted(ks, ks, side="left")
        ids = (np.maximum(ev, 0).astype(np.uint64) << np.uint64(32)) | rank.astype(np.uint64)
        return np.where(valid, ids, np.uint64(0))
    ev = jnp.asarray(ev).astype(jnp.int64)
    n = ev.shape[0]
    valid = jnp.ones(n, bool) if valid is None else jnp.asarray(valid, bool)
    key = jnp.where(valid, ev, jnp.iinfo(jnp.int64).max)
    order = jnp.argsort(key, stable=True)
    ks = key[order]
    rank = jnp.zeros(n, jnp.int64).at[order].set(jnp.arange(n, dtype=jnp.int64) - jnp.searchsorted(ks, ks, side="left"))
    ids = (jnp.maximum(ev, 0).astype(jnp.uint64) << jnp.uint64(32)) | rank.astype(jnp.uint64)
    return jnp.where(valid, ids, jnp.uint64(0))


def cluster_rank(step, valid=None):
    """Each cluster's ordinal among the valid clusters of its step. A step's clusters are contiguous in every
    make_clusters order (singles, then each multi step's slots in order, minion slots repeated), so the ordinal is the
    position in its run of equal `step` over the valid clusters. NumPy in, NumPy out; otherwise jax.numpy."""
    if isinstance(step, np.ndarray) and (valid is None or isinstance(valid, np.ndarray)):
        valid = np.ones(len(step), bool) if valid is None else np.asarray(valid, bool)
        out = np.zeros(len(step), np.int64)
        cstep = step[valid]
        if len(cstep):
            i = np.arange(len(cstep))
            new = np.r_[True, cstep[1:] != cstep[:-1]]
            out[valid] = i - np.maximum.accumulate(np.where(new, i, 0))
        return out
    step = jnp.asarray(step)
    n = step.shape[0]
    valid = jnp.ones(n, bool) if valid is None else jnp.asarray(valid, bool)
    pos = jnp.cumsum(valid.astype(jnp.int64)) - 1
    cstep = jnp.full(n, -1, jnp.int64).at[jnp.where(valid, pos, n)].set(step.astype(jnp.int64), mode="drop")
    i = jnp.arange(n, dtype=jnp.int64)
    new = jnp.concatenate([jnp.ones(1, bool), cstep[1:] != cstep[:-1]])
    crank = i - lax.cummax(jnp.where(new, i, 0), axis=0)
    return jnp.where(valid, crank[jnp.clip(pos, 0, n - 1)], 0)


def _uniform(keys):
    return jax.vmap(lambda k: df.draw(random.uniform, k, ()))(keys)


# Poisson counts with one key per lane, from hepsimkernels' backend-stable sampler: jax.random.poisson's algorithms
# (Knuth's below a mean of 10, transformed rejection from 10) with its keys and float32 uniforms, every decision in
# float64 and an exact log-factorial for lgamma, so a count is the same on the CPU and on a GPU (jax.random.poisson
# decides in float32 through lgamma, whose backends differ by up to ~1e5 ulps: about 4 in 1e6 of its counts differ).
# Under vmap both algorithms run on every lane, each while loop until the slowest lane of the call is done. A lane's
# draw depends only on its key and mean (a vmapped while loop stops updating a lane at that lane's own end), so
# POISSON_SPLIT sorts the lanes by mean and runs them in chunks of POISSON_CHUNK lanes, each chunk with only the
# algorithm(s) its lanes use: the same draws, bit for bit, in less work where the lanes run one after another (CPU).
# None: on with the CPU backend; True / False force it (read when a kernel is traced: set it before the first call).
POISSON_SPLIT = None
POISSON_CHUNK = 2048


def _poisson_split_on():
    on = POISSON_SPLIT if POISSON_SPLIT is not None else jax.default_backend() == "cpu"
    return bool(on)


def _poisson(keys, mean):
    if df.DRAW64:
        mean = mean.astype(np.float64)
    if mean.ndim != 1 or mean.shape[0] == 0 or not _poisson_split_on():
        flat = keys.reshape((-1,) + keys.shape[mean.ndim:])
        return _poisson_stable(flat, mean.reshape(-1)).reshape(mean.shape)
    return _poisson_chunks(keys, mean, POISSON_CHUNK, stable=True)


@_jit
def _counts(key, idx, eion, length, single, minion, mean_free_path, eaverage, e1, maxnclu):
    keys = _step_keys(key, idx)
    nc = jnp.maximum(_poisson(_fold(keys, 0), length / mean_free_path), 1)
    nc = jnp.where(minion, nc, jnp.minimum(nc, maxnclu))
    nc = jnp.minimum(nc, jnp.floor(eion / e1).astype(jnp.int64))
    ne = jnp.maximum(_poisson(_fold(keys, 1), jnp.where(single, eion / eaverage, 0.0)), 1)
    return nc, ne


def _trunc_ne(keys, probabilities, energies, emax, method="scan"):
    """Exact inverse CDF of the reference's strictly energy-truncated draw.

    At emax == E1 the reference's fallback still returns one electron; preserving
    that convention also makes exactly integral energy budgets terminate.
    """
    kmax = jnp.searchsorted(energies, emax, side="left", method=method)
    u = _uniform(keys) * probabilities[jnp.maximum(kmax, 1) - 1]
    return jnp.searchsorted(probabilities, u, side="right", method=method) + 1


def _repeat(body, n):
    """`body` applied n times per loop iteration."""
    def run(state):
        for _ in range(n):
            state = body(state)
        return state
    return run


@_jit(static_argnames=("capacity", "unroll", "method"))
def _minion_clusters(keys, energies, probabilities, etot, nc, capacity, unroll=1, method="scan"):
    """Padded [batch, capacity] electron counts and final residual energies.

    nc == 0 denotes an inactive lane. Both the ordered initial fills and residual
    ionisations run in lock step, but every lane owns an independent key stream.
    No residual iteration limit or energy-tail approximation is used.
    """
    rows = jnp.arange(nc.size)
    ne = jnp.zeros((nc.size, capacity), jnp.int64)
    initial_keys = _fold(keys, 4)

    def fill_condition(state):
        i, _, _ = state
        return jnp.any(nc > i)

    def fill(state):
        i, ne, esum = state
        active = nc > i
        emax = etot - esum - (nc - i - 1) * energies[0]
        ie = _trunc_ne(_fold(initial_keys, i), probabilities, energies, emax, method)
        ne = ne.at[rows, i].set(jnp.where(active, ie, 0))
        esum += jnp.where(active, energies[jnp.minimum(ie, energies.size) - 1], 0.0)
        return i + 1, ne, esum

    _, ne, esum = lax.while_loop(fill_condition, _repeat(fill, unroll), (jnp.int64(0), ne, jnp.zeros_like(etot)))
    residual = jnp.where(nc > 0, etot - esum, 0.0)

    def residual_condition(state):
        _, _, res = state
        return jnp.any((nc > 0) & (res >= energies[0]))

    def residual_fill(state):
        keys, ne, res = state
        parts = jax.vmap(lambda k: random.split(k, 3))(keys)
        active = (nc > 0) & (res >= energies[0])
        ie = _trunc_ne(parts[:, 1], probabilities, energies, res, method)
        cl = jnp.floor(_uniform(parts[:, 2]) * jnp.maximum(nc, 1)).astype(jnp.int64)
        cl = jnp.minimum(cl, jnp.maximum(nc - 1, 0))
        ne = ne.at[rows, cl].add(jnp.where(active, ie, 0))
        res -= jnp.where(active, energies[jnp.minimum(ie, energies.size) - 1], 0.0)
        return parts[:, 0], ne, res

    _, ne, residual = lax.while_loop(residual_condition, _repeat(residual_fill, unroll), (_fold(keys, 5), ne, residual))
    return ne, residual


@_jit(static_argnames=("capacity", "unroll", "method"))
def _sample(key, idx, eion, nc, minion, p0, p1, sdir, width, eaverage, energies, probabilities, capacity, unroll=1,
            method="scan"):
    keys = _step_keys(key, idx)
    slots = jnp.arange(capacity, dtype=jnp.uint32)
    slot_keys = jax.vmap(lambda k: jax.vmap(lambda i: random.fold_in(k, i))(slots))(_fold(keys, 2))
    u = jax.vmap(_uniform)(slot_keys)
    path = p1 - p0
    q1 = jnp.cross(path, sdir)
    n1 = jnp.linalg.norm(q1, axis=1)
    q1 /= jnp.where(n1 > 0, n1, 1.0)[:, None]
    q2 = jnp.cross(path, q1)
    n2 = jnp.linalg.norm(q2, axis=1)
    q2 /= jnp.where(n2 > 0, n2, 1.0)[:, None]
    radial_keys = jax.vmap(lambda ks: _fold(ks, 0))(slot_keys)
    normals = jax.vmap(jax.vmap(lambda k: df.draw(random.normal, k, (2,))))(radial_keys)
    pos = p0[:, None, :] + u[:, :, None] * path[:, None, :]
    pos += width[:, None, None] * (q1[:, None, :] * normals[:, :, :1] + q2[:, None, :] * normals[:, :, 1:])
    electron_keys = jax.vmap(lambda ks: _fold(ks, 1))(slot_keys)
    means = jnp.broadcast_to(jnp.where(minion, 0.0, eion / (jnp.maximum(nc, 1).astype(eion.dtype) * eaverage))[:, None],
                             nc.shape + (capacity,))
    # one flat call (an outer vmap would turn the split's per-chunk branches back into selects): the same per-lane draws
    flat_keys = electron_keys.reshape((-1,) + electron_keys.shape[means.ndim:])
    ne = jnp.maximum(_poisson(flat_keys, means.reshape(-1)).reshape(means.shape), 1)
    mine, _ = _minion_clusters(keys, energies, probabilities, eion, jnp.where(minion, nc, 0), capacity, unroll, method)
    ne = jnp.where(minion[:, None], mine, ne)
    return pos, ne


@_jit
def _sample_flat(key, step, slot, eion, nc, minion, p0, p1, sdir, width, eaverage, ids):
    """_sample's positions and non-minion electron counts for flat (step, slot) pairs: the same per-slot keys and
    arithmetic, without the [steps, capacity] padding. Per-step inputs are indexed by `step`, the keys by ids[step]
    (step_ids, required); minion counts come from _minion_clusters on those steps."""
    keys = _fold(_step_keys(key, ids[step]), 2)
    slot_keys = jax.vmap(random.fold_in)(keys, slot.astype(jnp.uint32))
    u = _uniform(slot_keys)
    path = p1 - p0
    q1 = jnp.cross(path, sdir)
    n1 = jnp.linalg.norm(q1, axis=1)
    q1 /= jnp.where(n1 > 0, n1, 1.0)[:, None]
    q2 = jnp.cross(path, q1)
    n2 = jnp.linalg.norm(q2, axis=1)
    q2 /= jnp.where(n2 > 0, n2, 1.0)[:, None]
    normals = jax.vmap(lambda k: df.draw(random.normal, k, (2,)))(_fold(slot_keys, 0))
    pos = p0[step] + u[:, None] * path[step]
    pos += width[step][:, None] * (q1[step] * normals[:, :1] + q2[step] * normals[:, 1:])
    means = jnp.where(minion, 0.0, eion / (jnp.maximum(nc, 1).astype(eion.dtype) * eaverage))[step]
    ne = jnp.maximum(_poisson(_fold(slot_keys, 1), means), 1)
    return pos, ne


def _sample_batch(capacity):
    return max(1, min(_batch_size(), MAX_SAMPLE_LANES // capacity))


def _pad(a, batch=None):
    """Zero-pad the leading dimension to the fixed device lane count."""
    batch = _batch_size() if batch is None else batch
    return np.pad(a, ((0, batch - len(a)),) + ((0, 0),) * (a.ndim - 1))


def make_clusters(key, c, st, idx, ids=None):
    """Return NumPy (step_indices[int64], positions[float64,n,3], ne[int64]).

    The draws of step idx[i] are keyed by ids[idx[i]] (default step_ids(st["ev"]), or one event without "ev": every
    row of st is a step).

    Like digi.make_clusters, single clusters come first, then multi-cluster steps
    in idx order. Minion multi-clusters expand into one entry per drift electron;
    their positions repeat exactly. Geometry is indexed using st['_us'], not sid.
    Supply a JAX PRNG key, not a NumPy Generator. No key is implicitly consumed or
    returned: split keys at the caller when independent stages/calls are wanted.
    """
    _require_jax()
    idx = np.asarray(idx, dtype=np.int64)
    if ids is None:                                   # every row of st is a step; no "ev" column: one event
        ids = step_ids(np.asarray(st["ev"]) if "ev" in st else np.zeros(len(st.get("eion", ())), np.int64))
    ids = np.asarray(ids, np.uint64)
    if idx.ndim != 1:
        raise ValueError("idx must be one-dimensional")
    if not idx.size:
        return np.empty(0, np.int64), np.empty((0, 3), np.float64), np.empty(0, np.int64)
    if np.any(idx < 0) or np.any(idx >= len(st["eion"])):
        raise IndexError("idx must contain original nonnegative step indices")
    eion = np.asarray(st["eion"][idx], np.float64)
    length = np.asarray(st["len"][idx], np.float64)
    energies, probabilities = np.asarray(c.EIonize, np.float64), np.asarray(c.intNProb, np.float64)
    if (not np.isfinite(eion).all() or not np.isfinite(length).all()
            or np.any(eion < 0) or np.any(length < 0)):
        raise ValueError("step energy and length must be finite and nonnegative")
    if (energies.ndim != 1 or not energies.size or not np.isfinite(energies).all()
            or energies[0] <= 0 or np.any(np.diff(energies) <= 0)
            or probabilities.ndim != 1 or len(probabilities) < len(energies)
            or not np.isfinite(probabilities).all() or probabilities[0] <= 0
            or np.any(np.diff(probabilities) < 0)
            or not np.isfinite(c.meanFreePath) or c.meanFreePath <= 0
            or not np.isfinite(c.EAverage) or c.EAverage <= 0):
        raise ValueError("invalid ionisation conditions")
    if (np.any(eion / energies[0] >= 2 ** 52) or np.any(eion / c.EAverage >= 2 ** 52)
            or np.any(length / c.meanFreePath >= 2 ** 52)):
        raise OverflowError("step exceeds safe float64/integer sampling range")
    single = (st["shape"][idx] == 3) | (length < c.meanFreePath)
    minion = st["ion"][idx] == 0
    p0 = np.stack([st[k][idx] for k in ("x0", "y0", "z0")], axis=1).astype(np.float64)
    p1 = np.stack([st[k][idx] for k in ("x1", "y1", "z1")], axis=1).astype(np.float64)
    nc, single_ne = np.empty(len(idx), np.int64), np.empty(len(idx), np.int64)
    for start in range(0, len(idx), _batch_size()):
        sl = slice(start, start + _batch_size())
        counts, electrons = _counts(key, _pad(ids[idx[sl]]), _pad(eion[sl]), _pad(length[sl]),
                                    _pad(single[sl]), _pad(minion[sl]), c.meanFreePath,
                                    c.EAverage, energies[0], c.maxnclu)
        n = len(idx[sl])
        nc[sl], single_ne[sl] = np.asarray(counts)[:n], np.asarray(electrons)[:n]
    multi = np.flatnonzero(~single & (nc > 0))
    out_s, out_p, out_n = [idx[single]], [p0[single]], [single_ne[single]]
    if multi.size:
        if nc[multi].max() > MAX_CLUSTER_BUCKET:
            raise OverflowError(f"cluster count {nc[multi].max()} exceeds MAX_CLUSTER_BUCKET={MAX_CLUSTER_BUCKET}")
        capacities = 2 ** np.ceil(np.log2(nc[multi])).astype(np.int64)
        pieces_s, pieces_p, pieces_n = [], [], []
        for capacity in np.unique(capacities):
            group = multi[capacities == capacity]
            batch = _sample_batch(int(capacity))
            for start in range(0, len(group), batch):
                m = group[start:start + batch]
                sdir = np.asarray(c.straw_dir[st["_us"][idx[m]]], np.float64) if c.randrad else np.zeros((len(m), 3))
                width = np.asarray(st["width"][idx[m]], np.float64) if c.randrad else np.zeros(len(m))
                # float32: positions relative to the step's straw middle on the device, absolute again on the host
                ref = np.asarray(c.straw_mid, np.float64)[st["_us"][idx[m]]] if df.SINGLE else 0.0
                pos, ne = _sample(key, _pad(ids[idx[m]], batch), _pad(eion[m], batch), _pad(nc[m], batch), _pad(minion[m], batch),
                                  _pad(p0[m] - ref, batch), _pad(p1[m] - ref, batch), _pad(sdir, batch), _pad(width, batch),
                                  c.EAverage, energies, probabilities, int(capacity), MINION_UNROLL, SEARCH_METHOD)
                keep = np.arange(capacity)[None, :] < nc[m, None]
                pieces_s.append(np.broadcast_to(m[:, None], keep.shape)[keep])
                pos = df.host(pos)[:len(m)]
                pieces_p.append((pos + ref[:, None, :] if df.SINGLE else pos)[keep])
                pieces_n.append(np.asarray(ne)[:len(m)][keep])
        local = np.concatenate(pieces_s)
        order = np.argsort(local, kind="stable")
        local, pos, ne = local[order], np.concatenate(pieces_p)[order], np.concatenate(pieces_n)[order]
        isminion = minion[local]
        repeats = np.where(isminion, ne, 1)
        if int(repeats.sum()) + int(single.sum()) > MAX_DRIFT_CLUSTERS:
            raise OverflowError(f"electron expansion exceeds MAX_DRIFT_CLUSTERS={MAX_DRIFT_CLUSTERS}")
        out_s.append(np.repeat(idx[local], repeats))
        out_p.append(np.repeat(pos, repeats, axis=0))
        out_n.append(np.repeat(np.where(isminion, 1, ne), repeats))
    return np.concatenate(out_s), np.concatenate(out_p), np.concatenate(out_n)


@_jit64
def _gain(key, ne, a, ngauss, slope, gas_gain):
    kg, kn = random.split(key)
    shape = jnp.where(ne == 1, a, ne * (a + 1) - 1).astype(jnp.float64)
    gamma = random.gamma(kg, shape, dtype=jnp.float64) / shape
    normal = 1.0 + random.normal(kn, ne.shape, dtype=jnp.float64) * slope / jnp.sqrt(ne)
    return gas_gain * jnp.where(ne < ngauss, gamma, normal)


def cluster_gain(key, c, ne):
    """NumPy float64 gains: exact Polya/gamma or Gaussian, with no tail clipping.

    Unlike make_clusters, this standalone stage keys an entire input array; callers
    wanting per-step chunk invariance should keep the same gain-array partition.
    """
    _require_jax()
    ne = np.asarray(ne, np.int64)
    if ne.ndim != 1 or np.any(ne < 1):
        raise ValueError("ne must be a one-dimensional array of positive counts")
    return np.asarray(_gain(key, ne, c.polyaA, c.nGainGauss, c.gainRMSSlope, c.gasGain))


@_jit64
def _wire(pos, smid, sdir, wmid, wdir, radius):
    d = pos - smid
    cp = d - jnp.sum(d * sdir, axis=1)[:, None] * sdir
    rho = jnp.linalg.norm(cp, axis=1)
    pos = jnp.where((rho > radius)[:, None], pos - cp / jnp.where(rho > 0, rho, 1)[:, None] * (rho - radius)[:, None], pos)
    d = pos - wmid
    dw = jnp.sum(d * wdir, axis=1)
    cp = d - dw[:, None] * wdir
    pdir = jnp.cross(wdir, jnp.array([0.0, 0.0, 1.0], wdir.dtype))
    pdir *= jnp.where(jnp.sum(pdir * wmid, axis=1) < 0, -1.0, 1.0)[:, None]
    phi = jnp.arctan2(jnp.sum(cp * pdir, axis=1), cp[:, 2])
    return jnp.linalg.norm(cp, axis=1), dw, phi


def wire_coordinates(c, us, pos):
    """NumPy float64 (rho, along-wire z, phi), after straw-radius truncation."""
    _require_jax()
    us, pos = np.asarray(us, np.int64), np.asarray(pos, np.float64)
    return tuple(np.asarray(a) for a in _wire(pos, c.straw_mid[us], c.straw_dir[us],
                                             c.wire_mid[us], c.wire_dir[us], c.strawInnerRadius))
