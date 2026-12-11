"""Neighbour-partition check: one recorded component beside an unrecorded touching neighbour; diagnostic only.

The check is hep-simlib's (hepsimlib.capture.partition), ported from this module; here it runs after the Mu2eG4
energy accounting (capture_accounting.report, which audits with the Mu2eG4 checks).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hepsimlib.capture import partition as _generic
from hepsimlib.capture.partition import FACES, _component  # noqa: F401
from hepsimlib.capture.tables import require

from . import capture, capture_accounting


def report(tables, links, expected_events, *, neighbour="NeighbourEnvelope", face="+x", atol=1e-7):
    """Accounting plus partition: nothing recorded in the neighbour, and every crossing into it on the shared face."""
    return _generic.report(tables, links, expected_events, neighbour=neighbour, face=face, atol=atol,
                           accounting=capture_accounting.report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--directory", default="dump")
    parser.add_argument("--expected-events", type=int, required=True)
    parser.add_argument("--neighbour", default="NeighbourEnvelope")
    parser.add_argument("--face", default="+x")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require(not args.output.exists(), "output already exists; refusing to clobber")
    tables = capture.read(args.input, args.directory)
    links = capture.read_links(args.input, args.directory)
    result = report(tables, links, args.expected_events, neighbour=args.neighbour, face=args.face)
    result["input"] = str(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
