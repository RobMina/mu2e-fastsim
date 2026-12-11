"""Strictly audited capture geometry and primary traversal diagnostics, never a physics bank.

The diagnostics are hep-simlib's (hepsimlib.capture.inventory), ported from this module; here they run on Mu2eG4
captures with the Mu2eG4 audit (capture.audit).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hepsimlib.capture import inventory as _generic
from hepsimlib.capture.inventory import GEOMETRY, TRANSFORMS, inventory, volume_names  # noqa: F401

from . import capture


def report(tables, expected_events):
    """Audit first, then retain every primary entrance and step, including approach/zero deposit."""
    return _generic.report(tables, expected_events, audit=capture.audit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--directory", default="dump")
    parser.add_argument("--expected-events", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = report(capture.read(args.input, args.directory), args.expected_events)
    result["input"] = str(args.input)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
