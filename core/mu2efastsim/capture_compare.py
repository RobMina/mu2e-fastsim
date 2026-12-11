"""Small-sample capture distribution diagnostics, never a geometry-equivalence certificate.

The diagnostics are hep-simlib's (hepsimlib.capture.compare), ported from this module; here they run on Mu2eG4
captures with the Mu2eG4 audit (capture.audit) and the fields only newer Mu2eG4 dumps write (capture.OPTIONAL_FIELDS).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hepsimlib.capture import compare as _generic
from hepsimlib.capture.compare import INCIDENT, compare_links, observables  # noqa: F401
from hepsimlib.capture.tables import require

from . import capture


def compare(reference, candidate, expected_events):
    """Audit both fixed-state fixtures first; report differences without a pass/fail physics decision."""
    return _generic.compare(reference, candidate, expected_events, audit=capture.audit)


def compare_exact(reference, candidate, expected_events):
    """Audit and compare every stored capture field by identity, excluding timing values only.

    String fields compare by value whatever their storage width; process-name fields compare by process class.
    """
    return _generic.compare_exact(reference, candidate, expected_events, audit=capture.audit,
                                  optional_fields=capture.OPTIONAL_FIELDS, names=capture.TABLES,
                                  process_classes=capture.PROCESS_CLASSES)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--expected-events", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exact", action="store_true", help="compare all capture fields exactly, except event timings; process names by class")
    args = parser.parse_args(argv)
    for path in (args.reference, args.candidate):
        require(args.output.resolve() != path.resolve() and
                not (args.output.exists() and path.exists() and args.output.samefile(path)),
                "output must differ from both input paths")
    comparison = compare_exact if args.exact else compare
    result = comparison(capture.read(args.reference), capture.read(args.candidate), args.expected_events)
    if args.exact:
        result.update(compare_links(capture.read_links(args.reference), capture.read_links(args.candidate)))
    result.update(reference=str(args.reference), candidate=str(args.candidate))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
