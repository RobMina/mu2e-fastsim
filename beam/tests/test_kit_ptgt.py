"""fastsimkit task ptgt_point: registration, parameters, the rendered CPU / GPU job and the Slurm-over-SSH round trip
against the fake site of test_kit_uva (nothing streamed)."""
import re
import subprocess

import pytest

from mu2efastsim.endpoints import kit as kitmod
from mu2efastsim.endpoints.kit import FastsimKit
from mu2efastsim.endpoints.slurm_ssh import SlurmSSHEndpoint

from beamfastsim import kit_task, kit_uva
from test_kit_uva import SITE, Site, _artifacts  # noqa: F401  (autouse: code snapshot and image mocked)

if "ptgt_point" not in kitmod.TASKS:          # kit.py imported before beam/ was on the path
    kit_task.register(kitmod.TASKS, kitmod.Task, kitmod.Resources, kitmod.FNAL_TASKS)
    kit_task.register_delegate(kitmod.DELEGATES)
    kitmod.DELEGATED_ONLY.add("ptgt_point")
    kitmod.DELEGATED_ONLY.add("ptgt_stickman")
    kitmod.DELEGATED_ONLY.add("ptgt_stickman6d")
    kitmod.MOUNTED_BODIES.update(("ptgt_point", "ptgt_stickman", "ptgt_stickman6d"))

P = {"task": "ptgt_point", "Tlength": 160.0, "R_up": 3.1495, "R_mid": 3.1495, "R_dn": 3.1495, "pot": 2000.0,
     "seed": 1.0, "dtype": "float32", "platform": "cpu"}


@pytest.fixture(autouse=True)
def _site(monkeypatch):
    for name, value in {**SITE, "FASTSIMKIT_PTGT_DATA": "/path/to/ptgt_data"}.items():
        monkeypatch.setenv(name, value)


def make(tmp_path):
    site = Site()
    ep = SlurmSSHEndpoint(runner=site, state_dir=tmp_path / "jobs", workdir="/path/to/slurm/kit")
    kit = FastsimKit(endpoint=ep, state_dir=tmp_path / "kit", sif="/x/m.sif")
    kit._delegates["ptgt_point"] = kit_uva.PtgtPointStream(kit, code="/path/to/slurm/beam", background=False)
    return site, ep, kit


def test_registered_with_a_mounted_body_and_a_uva_delegate():
    t = kitmod.TASKS["ptgt_point"]
    assert t.params == kit_task.PTGT_PARAMS and "stops_per_pot" in t.metrics and "ptgt_point" in kitmod.DELEGATED_ONLY
    assert {"peak_heat_Gy_per_pot", "peak_heat_Gy_per_pot_err", "target_edep_MeV_per_pot"} <= set(t.metrics)
    assert "beamfastsim.ptgt_point --rod" in t.body and kitmod.DELEGATES["ptgt_point"] is kit_task._UVAPtgtDelegate
    assert t.resources_for({**kit_task.PTGT_DEFAULTS, "platform": "gpu"}).gpus == 1


def test_validate_defaults_and_bounds():
    v = kit_uva.validate({k: P[k] for k in ("Tlength", "R_up", "R_mid", "R_dn")}, "ptgt_point")
    assert v == {"Tlength": 160.0, "R_up": 3.1495, "R_mid": 3.1495, "R_dn": 3.1495, **kit_task.PTGT_DEFAULTS}
    assert kit_uva.validate(P, "ptgt_point")["pot"] == 2000
    for bad in ({**P, "pot": 10}, {**P, "pot": 1500.5}, {**P, "platform": "tpu"}, {**P, "dtype": "float16"},
                {**P, "R_up": 0.0}, {**P, "Tlength": 5000.0}, {**P, "geom": "nominal"}):
        with pytest.raises(ValueError):
            kit_uva.validate(bad, "ptgt_point")


def test_sizing_by_platform_and_pot():
    cpu = kit_task.ptgt_resources({"pot": 100_000, "platform": "cpu"}, kitmod.Resources)
    gpu = kit_task.ptgt_resources({"pot": 100_000, "platform": "gpu"}, kitmod.Resources)
    assert cpu.gpus == 0 and cpu.cores == kit_task.PTGT_CPU_CORES and cpu.minutes % 5 == 0
    assert gpu.gpus == 1 and gpu.gpu_type == "a100" and gpu.minutes < cpu.minutes
    big = kit_task.ptgt_resources({"pot": 10 ** 8, "platform": "cpu"}, kitmod.Resources)
    assert big.minutes == kit_task.PTGT_MAX_MINUTES


def test_cpu_body_submit_and_results(tmp_path):
    site, ep, kit = make(tmp_path)
    assert kit.check("p1", P, [], [])["ok"]
    assert kit.submit("p1", P, [], []) == {"handle": "p1"}
    body = site.body
    assert "-m beamfastsim.ptgt_point --rod 160.0 3.1495 3.1495 3.1495 --pot 2000 --seed 1 --dtype float32" in body
    assert "--platform cpu" in body and "JAX_PLATFORMS=cpu" in body and "apptainer exec --nv" not in body
    assert "gpu:" not in body and "nvidia-smi" not in body
    assert "--extra-map GA05/PSMap" in body and '--ps-map "$L/pub/maps/GA05/PSMap.header"' in body
    assert all(f"{h}  {n}" in body for n, h in kit_task.PTGT_DATA_SHA256.items()) and "/path/to/ptgt_data" in body
    assert "--file Offline/Mu2eG4/geom/bfgeom_v01.txt" in body and "/path/to/slurm/ptgt_cache" in body
    r = subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    j = ep.state.get("p1").job_id
    site.state[j] = "RUNNING"
    assert kit.status("p1")["state"] == "working"
    site.state[j] = "COMPLETED"
    assert "stop_frac" in kit.results("p1")["metrics"]      # the fake site's metrics file comes back
    with pytest.raises(ValueError, match="different params"):
        kit.submit("p1", {**P, "Tlength": 170.0}, [], [])


def test_gpu_body(tmp_path):
    site, ep, kit = make(tmp_path)
    assert kit.submit("p2", {**P, "platform": "gpu", "dtype": "float64"}, [], []) == {"handle": "p2"}
    body = site.body
    assert "apptainer exec --nv" in body and "JAX_PLATFORMS=cuda" in body and "gpu:a100:1" in body
    assert "--platform gpu" in body and "JAX not on the GPU" in body
    r = subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()


def test_refuses_a_geometry_file_and_a_missing_data_directory(tmp_path, monkeypatch):
    _, _, kit = make(tmp_path)
    d = kit._delegates["ptgt_point"]
    with pytest.raises(ValueError, match="no geometry"):
        d.render(kit_uva.validate(P, "ptgt_point"), geometry={"name": "g"})
    monkeypatch.delenv("FASTSIMKIT_PTGT_DATA")
    assert not kit.check("p3", P, [], [])["ok"]


def test_queue_mode_gpu_body_is_a_cpu_client(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTSIMKIT_PTGT_QUEUE", "/path/to/ptgt_queue")
    monkeypatch.setenv("FASTSIMKIT_PTGT_QUEUE_MINUTES", "90")
    site, ep, kit = make(tmp_path)
    assert kit.submit("q1", {**P, "platform": "gpu"}, [], []) == {"handle": "q1"}
    body = site.body
    assert '-m beamfastsim.ptgt_point --queue "$Q"' in body and "/path/to/ptgt_queue" in body
    assert "--platform gpu" in body and "--wait-s 5280" in body and "--data-sha256" in body
    assert all(h in body for h in kit_task.PTGT_DATA_SHA256.values())
    assert "apptainer exec --nv" not in body and "gpu:a100" not in body and "JAX_PLATFORMS=cpu" in body
    assert "cleanup.txt" in body
    r = subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    res = kit._delegates["ptgt_point"].resources(kit_uva.validate({**P, "platform": "gpu"}, "ptgt_point"))
    assert (res.gpus, res.cores, res.minutes) == (0, 1, 90)
    # CPU points ignore the queue
    assert kit._delegates["ptgt_point"].queue(kit_uva.validate(P, "ptgt_point")) is None


S = {"task": "ptgt_stickman", "r0": 3.0, "r1": 3.5, "r2": 2.5, "length": 230.0, "a0": 1.2, "a2": 0.9, "pot": 2000.0,
     "seed": 1.0, "dtype": "float32", "platform": "cpu"}


def test_stickman_task_direct_and_queue_bodies(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTSIMKIT_PTGT_STICKMAN_DATA", "/path/to/stickman_data")
    site, ep, kit = make(tmp_path)
    kit._delegates["ptgt_stickman"] = kit_uva.PtgtStickmanStream(kit, code="/path/to/slurm/beam", background=False)
    t = kitmod.TASKS["ptgt_stickman"]
    assert t.params == kit_task.PTGT_STICKMAN_PARAMS and "peak_plate_dose_Gy_per_pot" in t.metrics
    assert "ptgt_stickman" in kitmod.DELEGATED_ONLY and kitmod.DELEGATES["ptgt_stickman"] is kit_task._UVAPtgtStickmanDelegate
    with pytest.raises(ValueError):
        kit_uva.validate({**S, "a0": 5.0}, "ptgt_stickman")
    assert kit.submit("s1", S, [], []) == {"handle": "s1"}
    body = site.body
    assert "-m beamfastsim.ptgt_point --stickman 3.0 3.5 2.5 230.0 1.2 0.9 --stickman-geom \"$D\"/stickman.txt" in body
    assert '--ps-map "$L/pub/maps/PSMap.header"' in body and "GA05" not in body.split("ptgt_point", 1)[1]
    assert all(f"{h}  {n}" in body for n, h in kit_task.PTGT_STICKMAN_DATA_SHA256.items()) and "/path/to/stickman_data" in body
    r = subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    monkeypatch.setenv("FASTSIMKIT_PTGT_STICKMAN_QUEUE", "/path/to/stickman_queue")
    monkeypatch.setenv("FASTSIMKIT_PTGT_QUEUE", "/path/to/rod_queue")
    assert kit.submit("s2", {**S, "platform": "gpu"}, [], []) == {"handle": "s2"}
    body = site.body
    assert "/path/to/stickman_queue" in body and "/path/to/rod_queue" not in body
    assert "--stickman 3.0 3.5 2.5 230.0 1.2 0.9 --pot 2000" in body and "--stickman-geom" not in body
    assert all(h in body for h in kit_task.PTGT_STICKMAN_DATA_SHA256.values())
    r = subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()


S6 = {"task": "ptgt_stickman6d", "r0": 3.0, "r1": 3.5, "r2": 2.5, "t0": 7.0, "t1": 7.5, "t2": 8.0, "pot": 2000.0,
      "seed": 1.0, "dtype": "float32", "platform": "cpu"}


def test_stickman6d_task_uses_the_stickman_data_and_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTSIMKIT_PTGT_STICKMAN_DATA", "/path/to/stickman_data")
    site, ep, kit = make(tmp_path)
    kit._delegates["ptgt_stickman6d"] = kit_uva.PtgtStickman6dStream(kit, code="/path/to/slurm/beam", background=False)
    t = kitmod.TASKS["ptgt_stickman6d"]
    assert t.params == kit_task.PTGT_STICKMAN6D_PARAMS and t.metrics == kit_task.PTGT_STICKMAN_METRICS
    assert "ptgt_stickman6d" in kitmod.DELEGATED_ONLY
    assert kitmod.DELEGATES["ptgt_stickman6d"] is kit_task._UVAPtgtStickman6dDelegate
    with pytest.raises(ValueError):
        kit_uva.validate({**S6, "t1": 30.0}, "ptgt_stickman6d")
    assert kit.submit("t1", S6, [], []) == {"handle": "t1"}
    body = site.body
    assert "-m beamfastsim.ptgt_point --stickman-t 3.0 3.5 2.5 7.0 7.5 8.0 --stickman-geom \"$D\"/stickman.txt" in body
    assert all(f"{h}  {n}" in body for n, h in kit_task.PTGT_STICKMAN_DATA_SHA256.items()) and "/path/to/stickman_data" in body
    r = subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    monkeypatch.setenv("FASTSIMKIT_PTGT_STICKMAN_QUEUE", "/path/to/stickman_queue")
    assert kit.submit("t2", {**S6, "platform": "gpu"}, [], []) == {"handle": "t2"}
    body = site.body
    assert "/path/to/stickman_queue" in body and "--stickman-t 3.0 3.5 2.5 7.0 7.5 8.0 --pot 2000" in body


def _eaf(tmp_path):
    from mu2efastsim.endpoints.eaf import EAFEndpoint
    ep = EAFEndpoint(workdir=str(tmp_path / "work"), state_dir=tmp_path / "ejobs", hub_client=object(),
                     shared_prefix=str(tmp_path), fnal_data="/path/to/fnal/crv_fastsim", code="/path/to/code",
                     venv="/path/to/venv")
    return FastsimKit(endpoint=ep, state_dir=tmp_path / "ekit")


@pytest.mark.parametrize("params, design, data, psmap", [
    (P, "--rod 160 3.1495 3.1495 3.1495", "ptgt_rod_v4c", "GA05/PSMap.header"),
    (S, '--stickman 3 3.5 2.5 230 1.2 0.9 --stickman-geom "$D/stickman.txt"', "ptgt_stickman_b112", "/PSMap.header"),
    (S6, '--stickman-t 3 3.5 2.5 7 7.5 8 --stickman-geom "$D/stickman.txt"', "ptgt_stickman_b112", "/PSMap.header")])
def test_eaf_renders_the_mounted_body(tmp_path, params, design, data, psmap):
    kit = _eaf(tmp_path)
    body, res = kit.render({**params, "platform": "gpu", "pot": 1000000.0})
    assert f"-m beamfastsim.ptgt_point {design} --pot 1000000 " in body and psmap in body
    assert f"D=/path/to/fnal/crv_fastsim/../beam_fastsim/{data}" in body and "apptainer" not in body
    sums = kit_task.PTGT_DATA_SHA256 if params["task"] == "ptgt_point" else kit_task.PTGT_STICKMAN_DATA_SHA256
    assert all(f"{h}  {n}" in body for n, h in sums.items()) and "sha256sum -c" in body
    assert kitmod._CODE_PIN in body and "M2FS_VENV=/path/to/venv" in body and "/ptgt_cache" in body
    assert not re.search(r"@[A-Za-z_0-9]+@", body)
    assert (res.gpus, res.minutes) == (1, 65)                     # 1.5 x (25 min + 1M POT x 1 ms), in 5-minute steps
    r = subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    assert kit.check(params["task"] + "_c", params, [], [])["ok"]


def test_slurm_without_delegate_still_refuses_the_plain_render(tmp_path):
    site, ep, kit = make(tmp_path)
    with pytest.raises(ValueError, match="delegate or on an endpoint that mounts FNAL storage"):
        kit.render(P)
