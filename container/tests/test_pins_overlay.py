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


def _third_party(tmp_path, text):
    fn = next(line for line in SCRIPT.read_text().splitlines() if line.startswith("third_party()"))
    f = tmp_path / "req.txt"
    f.write_text(text)
    return subprocess.run(["bash", "-c", f'{fn}\nthird_party "$1"', "x", str(f)], capture_output=True,
                          text=True, check=True).stdout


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
