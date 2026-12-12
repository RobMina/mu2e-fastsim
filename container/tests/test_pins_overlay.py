"""The pins overlay (refresh_pins.sh + pins-overlay.def): script syntax, placeholders and the third-party pin gate."""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SCRIPT = HERE / "refresh_pins.sh"
DEF = HERE / "pins-overlay.def"
REQ = HERE.parent / "core" / "ci" / "requirements.txt"


def test_script_is_valid_bash():
    r = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_script_fills_every_placeholder_of_the_definition():
    filled = set(re.findall(r'-e "s#@([A-Z_]+)@#', SCRIPT.read_text()))
    assert filled == set(re.findall(r"@([A-Z_]+)@", DEF.read_text())) == {"BASE", "STAGE"}


def test_definition_reinstalls_the_git_pins_and_tests_them():
    text = DEF.read_text()
    assert text.startswith("Bootstrap: localimage\nFrom: @BASE@\n")
    assert "--no-deps --force-reinstall -r" in text and "core/ci/requirements.txt" in text and "pip check" in text
    # a heredoc terminator must start its line
    assert "\nEOF\n" in text
    # %test runs under /bin/sh without -e: without set -e only the last command's status counts
    test = text.split("%test\n", 1)[1]
    assert re.search(r"^\s*set -e\s*$", test, flags=re.M)
    assert test.rstrip().endswith("EOF") and "raise SystemExit" in test
    assert "cry_tables.load()" in test


def test_version_keeps_the_variant_line_of_an_overlay_base():
    # the base may itself be an overlay (commit / pins overlay on / variant): take the variant line by name
    assert "grep -m1 '^variant '" in SCRIPT.read_text() and "sed -n 2p" not in SCRIPT.read_text()


def test_script_resolves_the_callers_paths_before_cd():
    text = SCRIPT.read_text()
    assert text.index('BASE=$(realpath') < text.index('cd "$(dirname "$0")/.."')
    assert text.index('OUT=$(realpath') < text.index('cd "$(dirname "$0")/.."')


def _functions():
    """The script's shell functions (third_party, same_third_party), without running the script."""
    lines = SCRIPT.read_text().splitlines()
    out, keep = [], False
    for line in lines:
        if line.startswith(("third_party()", "same_third_party()")):
            keep = True
        if keep:
            out.append(line)
            if line.startswith("}") or (line.startswith("third_party()") and line.rstrip().endswith("}")):
                keep = False
    return "\n".join(out)


def _third_party(tmp_path, text):
    f = tmp_path / "req.txt"
    f.write_text(text)
    return subprocess.run(["bash", "-c", _functions() + '\nthird_party "$1"', "x", str(f)], capture_output=True,
                          text=True, check=True).stdout


def _gate(tmp_path, base, new):
    a, b = tmp_path / "base.txt", tmp_path / "new.txt"
    a.write_text(base)
    b.write_text(new)
    return subprocess.run(["bash", "-c", _functions() + '\nsame_third_party "$1" "$2"', "x", str(a), str(b)],
                          capture_output=True, text=True)


def test_third_party_gate_ignores_git_pins_and_comments(tmp_path):
    base = REQ.read_text()
    moved = re.sub(r"(hep-simkernels @ git\+\S+@)[0-9a-f]{40}", r"\g<1>" + "f" * 40, base)
    assert moved != base
    assert _third_party(tmp_path, base) == _third_party(tmp_path, moved + "\n# a new comment\n")
    assert "numpy" in _third_party(tmp_path, base) and "git+" not in _third_party(tmp_path, base)


def test_third_party_gate_sees_a_changed_version(tmp_path):
    base = REQ.read_text()
    changed = re.sub(r"^numpy==\S+", "numpy==0.0.1", base, flags=re.M)
    assert changed != base
    assert _third_party(tmp_path, base) != _third_party(tmp_path, changed)


def test_gate_exits_3_on_a_third_party_change_and_0_on_a_pin_move(tmp_path):
    base = REQ.read_text()
    changed = re.sub(r"^numpy==\S+", "numpy==0.0.1", base, flags=re.M)
    moved = re.sub(r"(hep-simlib @ git\+\S+@)[0-9a-f]{40}", r"\g<1>" + "e" * 40, base)
    r = _gate(tmp_path, base, changed)
    assert r.returncode == 3 and "run container/build.sh" in r.stdout
    assert _gate(tmp_path, base, moved).returncode == 0
