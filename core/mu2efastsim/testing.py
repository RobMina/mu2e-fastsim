"""Shared pytest hooks for the fastsim repositories (core, crv, tracker, umbrella).

Each repository's ``tests/conftest.py`` imports these hooks, so one test process stays bounded in memory:

- After every test module, JAX's compilation caches are cleared and garbage is collected. A suite otherwise keeps
  every compiled XLA program and its buffers for the rest of the process, which is how a full run grows to several GB.
- ``@pytest.mark.slow`` marks statistical validations with large samples (GB-scale or tens of seconds), JAX
  duplicates of a contract another per-PR test already checks, and campaign checks. They are skipped unless
  ``--runslow`` is given (or selected explicitly with ``-m slow``); the scheduled CI run passes ``--runslow``.
- ``@pytest.mark.pr_params("id", ...)`` on a parametrized test keeps only the listed parameter ids per PR; the other
  ids are marked slow, so every case still runs with ``--runslow``.
- ``@pytest.mark.weekly`` marks validations too long for the nightly run (tens of minutes on a CI runner). They are
  skipped unless ``--runweekly`` is given (or selected with ``-m weekly``); ``--runslow`` does not select them. The
  weekly scheduled CI run passes ``--runweekly -m weekly``.

Tiers: per PR (no option), nightly (``--runslow``: per-PR + slow), weekly (``--runweekly -m weekly``).
- ``jax_enable_x64`` is set back after every test (``_JaxX64Guard``), so no test depends on the order the tests run in.
- ``XLA_PYTHON_CLIENT_PREALLOCATE`` defaults to false, so a test run on a GPU host does not reserve most of the card.
- ``MU2EFS_DEVICE_FLOAT`` defaults to float64: the suites check exact device-versus-NumPy parity, which holds in float64
  only. The float32 production default has its own tests (float32 subprocesses); ``MU2EFS_DEVICE_FLOAT=float32`` runs a
  whole suite in float32 mode.

The hooks and the checker are hep-simlib's (hepsimlib.testing.pytest_plugin, hepsimlib.testing.sitepaths); this module
sets the Mu2e environment defaults before them and holds the Mu2e user-name hashes and path prefixes.

Selecting the tests a change affects is ``python -m mu2efastsim.testselect`` (see that module).

``check_site_paths`` is the site-path and user-name scan every repository's ``tests/test_no_site_paths.py`` runs.
"""
import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MU2EFS_DEVICE_FLOAT", "float64")
if "mu2efastsim.precision" in sys.modules and sys.modules["mu2efastsim.precision"].NAME != os.environ["MU2EFS_DEVICE_FLOAT"]:
    raise RuntimeError("mu2efastsim.precision was imported before the test hooks; import mu2efastsim.testing first")


import pytest  # noqa: E402
from hepsimlib.testing import sitepaths as _sp  # noqa: E402  (after the environment defaults above)
from hepsimlib.testing.pytest_plugin import (pytest_addoption, pytest_collection_modifyitems,  # noqa: E402,F401
                                             release_jax_caches as _release_jax_caches)
from hepsimlib.testing.pytest_plugin import pytest_configure as _hepsimlib_configure  # noqa: E402

_X64_GUARD = "mu2efastsim-jax-x64-guard"


class _JaxX64Guard:
    """Plugin with one autouse fixture: after every test, ``jax_enable_x64`` is set back to its value before the test.

    Many tests switch x64 for their precision parameter (``jax.config.update("jax_enable_x64", ...)``) without
    switching it back, so a later test in the same process would run with that setting: the result then depended on
    which tests ran before it in the process (the file order, the shard, the pytest-xdist worker). With the guard every
    test starts from the setting the higher-scoped fixtures and module imports left. Nothing is done when JAX was not
    imported before the test, so the no-JAX jobs are unaffected.
    """

    @pytest.fixture(autouse=True)
    def _restore_jax_x64(self):
        jax = sys.modules.get("jax")
        before = bool(jax.config.jax_enable_x64) if jax is not None else None
        yield
        if before is not None and bool(jax.config.jax_enable_x64) != before:
            jax.config.update("jax_enable_x64", before)


def pytest_configure(config):
    """hep-simlib's hook (markers) and the x64 guard above (registered once per session)."""
    _hepsimlib_configure(config)
    if not config.pluginmanager.has_plugin(_X64_GUARD):
        config.pluginmanager.register(_JaxX64Guard(), _X64_GUARD)


# ---------------------------------------------------------------------------------------------------------------------
# Site-path checker shared by every repository's tests/test_no_site_paths.py.
#
# No user name and no site, user or storage path may be written into a repository: site paths come from configuration
# (mu2efastsim.site, the umbrella's site.env.example). Allowed: /cvmfs, system paths (/usr, /bin, /dev, /proc, /etc),
# a bare /tmp, mktemp templates (/tmp/name.XXXXXX), relative and home-relative paths, hidden tool state such as
# ~/.mu2efastsim, placeholders such as /path/to, and a bare quoted top-level prefix ("/pnfs/") that names no location,
# so code can keep refusing storage-namespace paths.

# User names, matched as whole alphanumeric tokens (case-insensitive) by SHA-256, so the names never appear here.
USER_NAME_SHA256 = frozenset({"4baf0263de48597ccb579ba119bb6d2f8fea4bba418326f375a4853462ab82fa",
                              "05436ea5391c8a9c46f09d1200e8669806543032d865c86649dfacc9293603f4"})


class UserNames(_sp.UserNames):
    """search() like a compiled pattern: the first token whose SHA-256 is in ``hashes`` (default: the names above)."""

    def __init__(self, hashes=USER_NAME_SHA256):
        super().__init__(hashes)


_PREFIXES = ("exp", "pnfs", "scratch", "sfs", "lus", "eagle", "grand", "flare", "home", "nashome", "Users", "project",
             "projects", "gpfs", "lustre", "wclustre", "global", "data1", "work")
# start of a path: right after file:// or not after a word, a dot, ~, }, $ or / (so ${VAR:-/exp/x} is still caught)
SITE_PATH = _sp.site_path_pattern(_PREFIXES)
TMP_DIR, HOME_DIR = _sp.TMP_DIR, _sp.HOME_DIR
SITE_PATTERNS = (UserNames(USER_NAME_SHA256), SITE_PATH, TMP_DIR, HOME_DIR)
_ignored = _sp.ignored_by


def _site_path_hit(line, patterns=SITE_PATTERNS):
    return _sp.site_path_hit(line, patterns)


def check_site_paths(root, skip_top=(), skip_files=()):
    """List "file:line: match in text" for every user name or site path in the repository at ``root``
    (hepsimlib.testing.sitepaths with the patterns above).

    ``skip_top``: top-level directories to leave out (e.g. nested repositories). This module and
    ``skip_files`` are not scanned. Binary files are skipped.
    """
    return _sp.check_site_paths(root, SITE_PATTERNS, skip_top=skip_top, skip_files=(__file__, *skip_files))


def site_path_self_test():
    """Assert that the checker's patterns catch site paths and leave public locations alone."""
    names = UserNames({hashlib.sha256(b"alice").hexdigest()})
    assert names.search("user ALICE here") and names.search("/data/alice/x") and names.search("nts.alice.tv2")
    assert not names.search("malice")
    patterns = (names, SITE_PATH, TMP_DIR, HOME_DIR)
    for s in ("/exp/mu2e/data/x", "cd /pnfs/mu2e", "'/scratch/abc'", "/lus/eagle/projects/x", "x=/home/u",
              "/Users/someone", "/project/area", "file:///pnfs/x", "/sfs/qumulo", "/nashome/u/x", "cd ~/mu2e/x",
              "out=/tmp/my_run", "Path('/tmp/thread-h')", "mkdir /tmp/$USER/x", "D=${M2FS_DATA:-/exp/mu2e/data/x}",
              'startswith("/pnfs/mu2e")', "sed 's|^/pnfs/mu2e|'"):
        assert _site_path_hit(s, patterns), s
    for s in ("/cvmfs/mu2e.opensciencegrid.org", "/usr/bin/env", "/path/to/scratch", "terminal", "determinant",
              "$HOME/exp/x", "${SCRATCH}/scratch/y", "relative/exp/z", "https://example.org/projects/x", "/tmp",
              "mktemp -d /tmp/offline-probe.XXXXXXXX", "/tmp|/tmp/*|/local|/localscratch", "/dev/shm/x",
              "~/.mu2efastsim/kit", 'startswith("/pnfs/")'):
        assert not _site_path_hit(s, patterns), s
    assert _ignored(Path("/r/site.env"), Path("/r"), ["site.env"], False)
    assert _ignored(Path("/r/a/plots"), Path("/r"), ["plots/"], True) and not _ignored(Path("/r/plots"), Path("/r"), ["plots/"], False)
    assert _ignored(Path("/r/x/y.root"), Path("/r"), ["*.root"], False) and not _ignored(Path("/r/x/y.py"), Path("/r"), ["*.root"], False)
