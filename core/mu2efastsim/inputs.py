"""Explicit, checksum-pinned input inventory, verification and opt-in local/HTTPS fetch: hep-simlib's
hepsimlib.library.inputs (pinned in pyproject.toml), re-exported under this name. Every function, check, message and
exit code is as before the extraction.

    python3 -m mu2efastsim.inputs inventory --spec SPEC.json --out RELEASE.json
    python3 -m mu2efastsim.inputs check-inputs --manifest RELEASE.json --root "$M2FS_INPUTS"
    python3 -m mu2efastsim.inputs fetch-inputs --manifest RELEASE.json --root "$M2FS_INPUTS" (--source-dir SRC |
                                               --base-url URL) [--execute]
"""
from . import library as _library  # noqa: F401  (installs the Mu2e profile, as the hashing import did before)
from hepsimlib.library.inputs import *  # noqa: F401,F403
from hepsimlib.library.inputs import main as _main

PROG = "python3 -m mu2efastsim.inputs"
DESCRIPTION = "Explicit, checksum-pinned input inventory, verification and opt-in local/HTTPS fetch."   # as before


def main(argv=None):
    return _main(argv, prog=PROG, description=DESCRIPTION)


if __name__ == "__main__":
    raise SystemExit(main())
