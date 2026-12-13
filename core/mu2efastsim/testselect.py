"""Select the test files a change can affect, from the static import graph of one or more repositories: hep-simlib's
hepsimlib.testing.select (pinned in pyproject.toml) under its Mu2e command name. Every rule, option and output is as
before the extraction.

    python -m mu2efastsim.testselect [--repo DIR] [--base REF] [--also DIR[:REF] ...] [--run [--isolate]] [-- PYTEST_ARGS]

Changed files are those between the merge base of ``--base`` (default ``origin/main``) and the working tree,
tracked or untracked. A test file is selected when it changed, or when it imports (directly or through other
modules, including imports inside functions) a changed module. ``--also`` adds a sibling repository whose own
changes count too (for example ``--also ../core`` from the CRV repository, so a core change selects the CRV tests
that use it); every repository given is scanned to resolve imports.

Conservative rules: a changed package data file (``crvfastsim/configs/x.json``) counts as a change of its package;
a changed ``conftest.py`` selects the tests in its directory; ``pyproject.toml``, ``setup.cfg`` or ``pytest.ini``
selects every test. Documentation and non-Python files outside packages select nothing. Imports made from strings
(``importlib``, entry points) are invisible: use ``--all`` when a change is about registration or plugins.

``--run`` runs the selection with pytest in the repository root (PYTHONPATH as the caller set it). ``--isolate``
runs one pytest process per test file, which bounds peak memory to the heaviest file instead of the whole suite.
"""
import sys

from hepsimlib.testing.select import *  # noqa: F401,F403
from hepsimlib.testing.select import _git, _run  # noqa: F401
from hepsimlib.testing.select import main as _main

PROG = "python -m mu2efastsim.testselect"


def main(argv=None):
    return _main(argv, prog=PROG, description=__doc__.split("\n\n")[0])


if __name__ == "__main__":
    sys.exit(main())
