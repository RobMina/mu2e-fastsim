"""Fractions with Jeffreys intervals (the analyses quote Jeffreys per sector because misses are few).

The implementation is hepsimbench.stats (jeffreys, fraction); this module keeps the veto package's import path."""
from __future__ import annotations

from hepsimbench.stats import fraction, jeffreys  # noqa: F401

__all__ = ["fraction", "jeffreys"]
