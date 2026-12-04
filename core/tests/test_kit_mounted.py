"""Mounted bodies (EAF): the code pin of the shared checkout, its record in the results metadata, and describe's routes
of delegate-only tasks (a task lists eaf only where it has a mounted body)."""
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from mu2efastsim.endpoints import kit as kitmod
from mu2efastsim.endpoints.kit import FastsimKit


def _git(d, *a):
    subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True)


def _pin(code, out):
    return subprocess.run(["bash", "-c", kitmod._CODE_PIN], env={"M2FS_CODE": str(code), "M2FS_OUT": str(out),
                                                                "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)


def test_code_pin_records_a_clean_checkout_and_refuses_a_dirty_one(tmp_path):
    code, out = tmp_path / "code", tmp_path / "out"
    code.mkdir(), out.mkdir()
    assert _pin(code, out).returncode == 2                                    # not a git tree
    _git(code, "init", "-q")
    (code / "a.py").write_text("x = 1\n")
    _git(code, "add", "a.py")
    _git(code, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-qm", "first")
    r = _pin(code, out)
    assert r.returncode == 0, r.stderr
    rec = dict(line.split(" ", 1) for line in (out / "code.txt").read_text().splitlines())
    assert len(rec["commit"]) == 40 and rec["subject"] == "first"
    (code / "untracked.txt").write_text("ignored\n")                         # untracked files do not dirty the tree
    assert _pin(code, out).returncode == 0
    (code / "a.py").write_text("x = 2\n")
    r = _pin(code, out)
    assert r.returncode == 2 and "uncommitted" in r.stdout


class _EP:
    name, fnal_data = "fake_eaf", "/path/to/fnal/crv_fastsim"

    def __init__(self, files):
        self.files = files

    def status(self, handle):
        return SimpleNamespace(state="completed", job_id="j1", site_state="done", message="")

    def fetch(self, handle, dest):
        out = Path(dest) / handle / "out"
        out.mkdir(parents=True, exist_ok=True)
        for name, text in self.files.items():
            (out / name).write_text(text)
        return [out / n for n in self.files]


def test_results_carry_the_code_pin(tmp_path):
    files = {"metrics.json": json.dumps({"stops_per_pot": 7e-4}), "code.txt": "commit " + "a" * 40 + "\nsubject s t\n"}
    kit = FastsimKit(endpoint=_EP(files), state_dir=tmp_path / "kit", sif="/x.sif")
    r = kit._results("h1")
    assert r["metadata"]["code"] == {"commit": "a" * 40, "subject": "s t"} and r["metrics"] == {"stops_per_pot": 7e-4}
    kit2 = FastsimKit(endpoint=_EP({"metrics.json": "{}"}), state_dir=tmp_path / "kit2", sif="/x.sif")
    assert "code" not in kit2._results("h2")["metadata"]


def test_describe_lists_eaf_only_for_mounted_delegate_only_tasks():
    tasks = FastsimKit.describe()["tasks"]
    for name in kitmod.DELEGATED_ONLY:
        routes = tasks[name]["endpoints"]
        assert ("eaf" in routes) == (name in kitmod.MOUNTED_BODIES), (name, routes)
    if "ptgt_stickman6d" in tasks:
        assert tasks["ptgt_stickman6d"]["endpoints"] == ["uva", "eaf"]
