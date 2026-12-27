"""Random streams keyed on stable ids (common random numbers across geometries).

The chain's NumPy stages draw from one generator, vectorised over rows (crossings, steps, SiPMs): row i's draws come
after those of every earlier row, so adding or removing one row (a bar crossed in one geometry and not in another)
changes the draws of every later row. Here each row draws from a stream of its own, keyed on ids that do not depend on
the geometry (run, subrun, event, muon key, bar, SiPM channel) and on the draw site (energy loss in a bar, photon
numbers, SiPM pixels, ...): the stream of (site, key) is ``numpy.random.default_rng([seed, crc32(site), *key])``,
made on first use and continued by later draws of the same (site, key) (sub-steps of one crossing, materials of one
gap). A row present in two runs with the same inputs then gets the same draws in both; with slightly different inputs
(a chord moved by a fraction of a millimetre) its draws follow the same stream, so the two outcomes are correlated.

Each row is one call of the vectorised sampler on a one-row slice, so the law of every draw is the sampler's own (the
same distribution as the shared stream), at a Python call per row and site.
"""
from __future__ import annotations

import zlib

import numpy as np


def site_code(site: str) -> int:
    """Stable 32-bit code of a draw site name (CRC-32)."""
    return zlib.crc32(site.encode())


class KeyedStreams:
    """Streams per (site, key) of one seed; keys are sequences of integers in [0, 2**32). Streams continue across
    calls: give every run (geometry) a fresh object (or :meth:`clear` it), or the second run continues the first's
    streams instead of repeating them."""

    def __init__(self, seed):
        seed = int(seed)
        if not 0 <= seed < 2 ** 32:
            raise ValueError("keyed streams need a seed in [0, 2**32)")
        self.seed = seed
        self._gens = {}

    def generator(self, site, key):
        """The generator of (site, key), made on first use."""
        k = (site, tuple(int(v) for v in np.ravel(key)))
        g = self._gens.get(k)
        if g is None:
            if any(v < 0 or v >= 2 ** 32 for v in k[1]):   # one 32-bit word per key component: no aliasing
                raise ValueError(f"keyed streams need keys in [0, 2**32), got {k[1]}")
            g = self._gens[k] = np.random.default_rng([self.seed, site_code(site), *k[1]])
        return g

    def rows(self, site, keys):
        """:class:`KeyedRows` of a site for rows with keys ``keys`` [n, k]."""
        return KeyedRows(self, site, keys)

    def clear(self):
        """Forget the generators made so far (a later draw of a key restarts its stream)."""
        self._gens.clear()


class KeyedRows:
    """The streams of one site for a fixed table of row keys."""

    def __init__(self, streams, site, keys):
        self.streams, self.site = streams, site
        keys = np.asarray(keys, np.int64)
        self.keys = keys[:, None] if keys.ndim == 1 else keys      # [n, k]; n = 0 is fine (no row draws)

    def generator(self, row):
        return self.streams.generator(self.site, self.keys[int(row)])

    def call(self, sel, fn, *args, **kw):
        """fn(generator, *args, **kw) per selected row (``sel`` [m], indices into the key table), on one-row slices of
        the arguments that are arrays of length m (other arguments passed as they are); the m results concatenated."""
        sel = np.asarray(sel, np.int64).ravel()
        m = len(sel)
        if m == 0:
            return np.asarray(fn(np.random.default_rng(0), *args, **kw))
        outs = []
        for j, r in enumerate(sel):
            a = [x[j:j + 1] if isinstance(x, np.ndarray) and x.ndim >= 1 and len(x) == m else x for x in args]
            outs.append(np.asarray(fn(self.generator(r), *a, **kw)))
        return np.concatenate(outs)


def draw(rng, rows, sel, fn, *args, **kw):
    """fn(rng, *args, **kw), vectorised on the shared generator ``rng`` when ``rows`` is None (the call as it always
    was); with keyed rows (:class:`KeyedRows`), one call per selected row on that row's stream."""
    if rows is None:
        return fn(rng, *args, **kw)
    return rows.call(sel, fn, *args, **kw)


def normals(rng, like):
    """len(like) standard normals (a sampler for :func:`draw`)."""
    return rng.standard_normal(len(like))
