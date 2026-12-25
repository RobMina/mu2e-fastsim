"""core/pyproject.toml: the wheel holds every file of the mu2efastsim package. setuptools packs the .py modules of the
packages it finds; any other file goes in only when [tool.setuptools.package-data] declares it."""
import fnmatch
import tomllib
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "core"
PROJECT = tomllib.loads((CORE / "pyproject.toml").read_text())
PACKAGE_DATA = PROJECT["tool"]["setuptools"].get("package-data", {})


def test_package_data_exists():
    for package, globs in PACKAGE_DATA.items():
        for pattern in globs:
            assert list((CORE / package.replace(".", "/")).glob(pattern)), (package, pattern)


def _declared(path):
    """Whether package-data declares the file at path (relative to core/): a glob of its own package, or of a parent
    package with the subdirectories in the pattern."""
    parts = path.parts
    for i in range(1, len(parts)):
        package, rest = ".".join(parts[:i]), "/".join(parts[i:])
        if any(fnmatch.fnmatch(rest, g) for g in PACKAGE_DATA.get(package, [])):
            return True
    return False


def test_every_non_python_file_is_package_data():
    files = [p.relative_to(CORE) for p in (CORE / "mu2efastsim").rglob("*")
             if p.is_file() and p.suffix not in (".py", ".pyc") and "__pycache__" not in p.parts]
    assert not [str(p) for p in files if not _declared(p)]
