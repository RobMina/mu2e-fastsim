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


@pytest.mark.parametrize("have,problem,note", [((True, SHA), False, False), ((True, "f" * 40), True, False),
                                               ((False, None), False, True), ((True, None), False, True)])
def test_compare_fails_only_a_different_commit(have, problem, note):
    # not installed / no git provenance: noted, not failed (a job that imports it fails on the import, naming it)
    problems, notes = P.compare({"foo": SHA}, lookup=lambda name: have)
    assert bool(problems) is problem and bool(notes) is note


def test_compare_checks_hep_endpoints_jobs_import_it():
    # jobs import hep-endpoints (mu2efastsim.cvmfsget, beamfastsim.ptgt_queue): no package is kit host only
    assert P.KIT_HOST_ONLY == frozenset()
    problems, notes = P.compare({"hep-endpoints": SHA}, lookup=lambda name: (True, "f" * 40))
    assert problems == [f"hep-endpoints: runtime has {'f' * 12}, the code pins {SHA[:12]}"] and not notes


def test_compare_still_skips_packages_given_in_skip():
    problems, notes = P.compare({"foo": SHA}, lookup=lambda name: (True, "f" * 40), skip=frozenset({"foo"}))
    assert not problems and not notes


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
    # hep-simkernels is installed from its git pin (CI, the image): pin it to a commit it does not have
    if P.installed_commit("hep-simkernels")[1] is None:
        pytest.skip("hep-simkernels is not installed from a git pin here")
    (tmp_path / "core" / "ci" / "requirements.txt").write_text(f"hep-simkernels @ git+https://h/x.git@{SHA}\n")
    r = _run_guard(tmp_path)
    assert r.returncode == 4 and "after" not in r.stdout
    assert "hep-simkernels: runtime has" in r.stdout and "image pin check failed" in r.stdout


def test_main_returns_4_on_a_different_commit(tmp_path, monkeypatch):
    req = tmp_path / "req.txt"
    req.write_text(f"foo @ git+https://h/foo.git@{SHA}\nhep-endpoints @ git+https://h/e.git@{SHA}\n")
    monkeypatch.setattr(P, "installed_commit", lambda name: (True, "f" * 40))
    assert P.main([str(req)]) == P.EXIT_STALE
    monkeypatch.setattr(P, "installed_commit", lambda name: (True, SHA))
    assert P.main([str(req)]) == 0
    # a stale hep-endpoints alone stops the job too
    monkeypatch.setattr(P, "installed_commit", lambda name: (True, SHA if name == "foo" else "f" * 40))
    assert P.main([str(req)]) == P.EXIT_STALE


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
