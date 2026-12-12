"""The job-side pin guard (mu2efastsim/image_pins.py, kit.PIN_GUARD): parsing, comparison and the shell line itself."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mu2efastsim import image_pins as P
from mu2efastsim.endpoints import kit as K

CORE = Path(__file__).resolve().parents[1]
REQ = CORE / "ci" / "requirements.txt"
GUARD = CORE / "mu2efastsim" / "image_pins.py"
SHA = "0123456789abcdef0123456789abcdef01234567"


def test_parses_the_git_pins_of_the_ci_requirements():
    pins = P.git_pins(REQ.read_text())
    assert {"hep-simkernels", "hep-simlib", "hep-simbench", "scint-fibre-fastsim", "cryjax", "hep-endpoints"} <= set(pins)
    assert all(len(c) == 40 for c in pins.values())


def test_parse_skips_plain_and_comment_lines():
    text = f"numpy==2.0\n# x @ git+https://h/x.git@{SHA}\nfoo @ git+https://h/foo.git@{SHA}  # note\n"
    assert P.git_pins(text) == {"foo": SHA}


@pytest.mark.parametrize("have,problem", [((True, SHA), False), ((True, "f" * 40), True), ((False, None), True)])
def test_compare_flags_mismatch_and_missing(have, problem):
    problems, notes = P.compare({"foo": SHA}, lookup=lambda name: have)
    assert bool(problems) is problem and not notes


def test_compare_notes_installs_without_git_provenance():
    problems, notes = P.compare({"foo": SHA}, lookup=lambda name: (True, None))
    assert not problems and len(notes) == 1


def test_main_matches_this_environment():
    # CI installs core/ci/requirements.txt, so its pins are what is installed; a development install passes as unchecked
    r = subprocess.run([sys.executable, str(GUARD), str(REQ)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def _run_guard(root):
    script = 'A() { local c=$1; shift; [ "$c" = python ] && c="$PY"; "$c" "$@"; }\nA ' + K.PIN_GUARD + "echo after\n"
    return subprocess.run(["bash", "-c", script], cwd=root, capture_output=True, text=True,
                          env={**os.environ, "PY": sys.executable})


def test_guard_line_stops_a_stale_runtime_with_exit_4(tmp_path):
    (tmp_path / "core" / "mu2efastsim").mkdir(parents=True)
    (tmp_path / "core" / "ci").mkdir()
    shutil.copy(GUARD, tmp_path / "core" / "mu2efastsim" / "image_pins.py")
    (tmp_path / "core" / "ci" / "requirements.txt").write_text(f"no-such-dist-for-pins @ git+https://h/x.git@{SHA}\n")
    r = _run_guard(tmp_path)
    assert r.returncode == 4 and "after" not in r.stdout and "no-such-dist-for-pins: not installed" in r.stdout


def test_guard_line_is_skipped_by_code_that_predates_it(tmp_path):
    r = _run_guard(tmp_path)
    assert r.returncode == 0 and "after" in r.stdout


class _Endpoint:
    name = "stub"


def test_every_common_body_runs_the_guard_before_the_gpu_check(tmp_path):
    assert K._COMMON.index("A " + K.PIN_GUARD) < K._COMMON.index("JAX not on the GPU")
    kit = K.FastsimKit(endpoint=_Endpoint(), state_dir=tmp_path, sif="/images/test.sif")
    body, _ = kit.render({"task": "reco_bench", "events": 10, "seed": 1})
    assert K.PIN_GUARD in body
