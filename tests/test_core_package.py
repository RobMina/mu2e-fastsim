"""core/pyproject.toml: the wheel holds every file of the mu2efastsim package. setuptools packs the .py modules of the
packages it finds; any other file goes in only when [tool.setuptools.package-data] declares it."""
import subprocess
import tomllib
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1] / "core"
PROJECT = tomllib.loads((CORE / "pyproject.toml").read_text())
PACKAGE_DATA = PROJECT["tool"]["setuptools"].get("package-data", {})


def test_package_data_exists():
    for package, globs in PACKAGE_DATA.items():
        for pattern in globs:
            assert list((CORE / package.replace(".", "/")).glob(pattern)), (package, pattern)


def _declared():
    """The files package-data puts in the wheel, relative to core/: each glob from its package's directory, as
    setuptools reads it (the key "*" names every package)."""
    packages = [p.parent for p in (CORE / "mu2efastsim").rglob("__init__.py")]
    out = set()
    for package, globs in PACKAGE_DATA.items():
        for d in packages if package == "*" else [CORE / package.replace(".", "/")]:
            out |= {p.relative_to(CORE) for g in globs for p in d.glob(g) if p.is_file()}
    return out


def test_every_non_python_file_is_package_data():
    try:   # the tracked files only: a stray file in a working copy is not in a release
        listed = subprocess.run(["git", "ls-files", "mu2efastsim"], cwd=CORE, capture_output=True, text=True,
                                check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    declared = _declared()
    assert not [f for f in listed if not f.endswith(".py") and Path(f) not in declared]
