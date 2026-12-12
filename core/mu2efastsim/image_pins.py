"""Check that the installed git-pinned packages match a requirements file (job-side guard of the kit task bodies).

Jobs run the repository code from a snapshot on PYTHONPATH, but import the experiment-neutral packages (hep-simkernels,
hep-simlib, hep-simbench, scint-fibre-fastsim, cryjax, hep-endpoints) from the runtime's site-packages: the project
image, or a venv. When the snapshot's ``core/ci/requirements.txt`` pins a newer commit than the runtime carries, the job
used to fail later with an ImportError or an AttributeError, after its inputs were staged. The kit bodies run this file
first, by path, so a stale runtime stops at once with the package, the installed commit and the pinned one.

    python core/mu2efastsim/image_pins.py core/ci/requirements.txt     # exit 0 = match, 4 = stale or missing

Standard library only, and run by path (not ``-m``), so it works however stale the runtime is: importing the
``mu2efastsim`` package would import hep-simkernels first. It sees the same sys.path as the job's imports (site-packages,
user site, PYTHONPATH). Only ``name @ git+URL@<commit>`` lines are checked. A package
installed without git provenance (an editable or local install) is reported and passes: the guard catches a runtime
built from other pins, not a development install.
"""
from __future__ import annotations

import json
import re
import sys
from importlib import metadata

EXIT_STALE = 4
_PIN = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*@\s*git\+\S+?@([0-9a-fA-F]{7,40})\s*(?:#.*)?$")


def git_pins(text: str) -> dict:
    """{distribution name: pinned commit} of the ``name @ git+URL@commit`` lines of a requirements file."""
    pins = {}
    for line in text.splitlines():
        m = _PIN.match(line)
        if m:
            pins[m.group(1)] = m.group(2).lower()
    return pins


def installed_commit(name: str):
    """(installed, commit or None) for one distribution: the commit from its PEP 610 direct_url.json, if any."""
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return False, None
    try:
        info = json.loads(dist.read_text("direct_url.json") or "{}")
    except ValueError:
        info = {}
    commit = info.get("vcs_info", {}).get("commit_id")
    return True, commit.lower() if commit else None


def compare(pins: dict, lookup=installed_commit) -> tuple:
    """(problems, notes): problems = missing packages and commits that differ from the pin; notes = packages that are
    installed without git provenance (not checked)."""
    problems, notes = [], []
    for name, want in sorted(pins.items()):
        present, have = lookup(name)
        if not present:
            problems.append(f"{name}: not installed (pinned {want[:12]})")
        elif have is None:
            notes.append(f"{name}: installed without git provenance, not checked (pinned {want[:12]})")
        elif not (have.startswith(want) or want.startswith(have)):
            problems.append(f"{name}: runtime has {have[:12]}, the code pins {want[:12]}")
    return problems, notes


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: image_pins.py REQUIREMENTS", file=sys.stderr)
        return 2
    with open(argv[0]) as f:
        pins = git_pins(f.read())
    problems, notes = compare(pins)
    for n in notes:
        print(f"image pins: {n}")
    if problems:
        print("image pins: the runtime does not match the code's pinned packages (" + argv[0] + "):")
        for p in problems:
            print(f"  {p}")
        print("image pins: refresh the image from these pins (container/README.md) or run an older code snapshot")
        return EXIT_STALE
    print(f"image pins: {len(pins)} git pins match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
