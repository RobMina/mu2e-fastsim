"""Fail-closed audits of retained setup data, not of per-event output: hepsimlib.library.hashing (fingerprint).

``content_fingerprint`` and ``freeze_arrays`` are the library's (same digest as before the move). The only Mu2e
setting is the default worker count, read from CRVFS_CONTEXT_HASH_WORKERS (default 4). See the library module for
what is fingerprinted: host values by content, JAX arrays by identity and placement (valid in their process only).
"""
import os

from hepsimlib.library.hashing import content_fingerprint as _content_fingerprint
from hepsimlib.library.hashing import freeze_arrays

__all__ = ["freeze_arrays", "content_fingerprint"]


def content_fingerprint(value, *, workers=None):
    """hepsimlib.library.fingerprint.content_fingerprint with ``workers`` defaulting to CRVFS_CONTEXT_HASH_WORKERS."""
    workers = int(os.environ.get("CRVFS_CONTEXT_HASH_WORKERS", "4")) if workers is None else workers
    return _content_fingerprint(value, workers=workers)
