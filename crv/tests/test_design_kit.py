"""fastsimkit task crv_design (crvfastsim.design.kit_task / kit_uva): registration, parameter domain, the rendered CPU
job body (tables to tmpfs, pinned sample, no GPU) and the results contract, on a fake Slurm site. No Mu2e inputs."""
import dataclasses
import hashlib
import io
import json
import math
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mu2efastsim.endpoints import kit as kitmod                          # noqa: E402
from mu2efastsim.endpoints.kit import FastsimKit                         # noqa: E402
from mu2efastsim.endpoints.slurm_ssh import SlurmSSHEndpoint              # noqa: E402

from crvfastsim import runconfig as RC                                   # noqa: E402
from crvfastsim.design import kit_task as KT                             # noqa: E402
from crvfastsim.design import kit_uva as KU                              # noqa: E402
from crvfastsim.design import module as M                                # noqa: E402

if "crv_design" not in kitmod.TASKS:          # kit.py imported before crv/ was on the path
    KT.register(kitmod.TASKS, kitmod.Task, kitmod.Resources, delegates=kitmod.DELEGATES)
    kitmod.TABLE_TASKS.add("crv_design")
    kitmod.DELEGATED_ONLY.add("crv_design")
    kitmod.MOUNTED_BODIES.add("crv_design")

SITE = {"FASTSIMKIT_SLURM_HOST": "slurm-host.example", "FASTSIMKIT_SLURM_ACCOUNT": "test_account",
        "FASTSIMKIT_SCRATCH": "/path/to/slurm"}
SHA = "ab" * 32


@pytest.fixture(autouse=True)
def _site(monkeypatch):
    for name, value in SITE.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(KU, "prepare_code", lambda ep, base, ref: {"path": base + "/snap", "ref": ref})
    monkeypatch.setattr(KU, "resolve_image", lambda ep, sif: {"path": sif, "sha256": "cd" * 32, "size": 1,
                                                               "policy": "test"})
    monkeypatch.setattr(KU, "runtime_prefix", lambda m: "printf '%s\\n' " + shlex.quote(json.dumps(m, sort_keys=True))
                        + ' > "$M2FS_OUT/artifact-manifest.json"\n')


class Site:
    """Fake ssh runner: sbatch, squeue/sacct, the sample fingerprint and the result tar."""

    def __init__(self, cleanup=True, per_path=False):
        self.next_id, self.state, self.dirs, self.manifests, self.cleanup = 8000, {}, {}, {}, cleanup
        self.per_path = per_path                # each fingerprinted path gets its own sha (pin_of)
        self.body = ""

    def __call__(self, cmd, stdin, timeout):
        s = cmd[-1]
        out = b""
        if "sbatch --parsable" in s:
            self.next_id += 1
            j = str(self.next_id)
            self.state[j] = "PENDING"
            self.dirs[j] = s.split("cd ")[1].split(" &&")[0].strip("'")
            self.body = stdin.decode()
            line = next(ln for ln in self.body.splitlines() if "artifact-manifest.json" in ln)
            self.manifests[self.dirs[j]] = json.loads(shlex.split(line)[2])
            out = f"{j}\n".encode()
        elif s.startswith("python3 -c"):
            out = json.dumps({"md5": "ef" * 16, "sha256": pin_of(s) if self.per_path else SHA, "size": 123}).encode()
        elif s.startswith("squeue"):
            j = s.split("-j ")[1].split()[0]
            out = f"{self.state[j]}|None\n".encode() if self.state[j] in ("PENDING", "RUNNING") else b""
        elif s.startswith("sacct"):
            j = s.split("-j ")[1].split()[0]
            out = f"{self.state[j]}|0:0\n".encode()
        elif "tar -cf" in s:
            d = s.split("cd ")[1].split(" &&")[0].strip("'")
            files = {"out/metrics.json": json.dumps({"inefficiency": 2.3e-3, "cost": 1.0}).encode(),
                     "out/artifact-manifest.json": json.dumps(self.manifests[d]).encode(), "slurm.out": b"ok\n"}
            if self.cleanup:
                files["out/cleanup.txt"] = b"deleted\n"
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as t:
                for name, data in files.items():
                    ti = tarfile.TarInfo(name)
                    ti.size = len(data)
                    t.addfile(ti, io.BytesIO(data))
            out = buf.getvalue()
        return subprocess.CompletedProcess(cmd, 0, out, b"")


def pin_of(command):
    """The fake site's per-path sha256: a digest of the fingerprint command, which names the path."""
    return hashlib.sha256(command.encode()).hexdigest()


def make(tmp_path, cleanup=True, per_path=False):
    site = Site(cleanup, per_path)
    ep = SlurmSSHEndpoint(runner=site, state_dir=tmp_path / "jobs", workdir="/path/to/slurm/kit")
    kit = FastsimKit(endpoint=ep, state_dir=tmp_path / "kit", sif="/x/m.sif")
    return site, ep, kit


P = {"task": "crv_design", "n_layers": 5.0, "absorber": 20.0, "tilt_deg": 10.0, "coincidence_layers": 3.0}


def test_static_names_match_the_package():
    assert KT.ABSORBER_MATERIALS == M.ABSORBER_MATERIALS
    fields = {f.name for f in dataclasses.fields(M.Design)}
    assert (set(KT.KNOBS) - set(KT.SHIFT_KNOBS)) | {"absorber_material", "layer_shifts"} <= fields
    assert set(KT.TABLES) == {f"LookupTable_{s.table}" for s in RC.RUN2_SECTORS.values()}
    assert "crv_design" in kitmod.TASKS and "crv_design" in kitmod.DELEGATES and "crv_design" in kitmod.TABLE_TASKS
    assert kitmod.TASKS["crv_design"].resources.gpus == 0 and "crv_design" in kitmod.DELEGATED_ONLY


def test_cost_weight_words_and_domain():
    from crvfastsim.design import fom as F
    assert set(KT.COST_WEIGHTS.values()) == set(F.COST_TERMS)
    assert KT.cost_weights([f"{k}=" for k in KT.COST_WEIGHTS]) == ()
    w = KT.cost_weights(["cost_w_scint=0.153", "cost_w_channels=0.514", "cost_w_absorber=0.145", "cost_w_fiber=0.188"])
    assert dict(w) == {"scint_m3": 0.153, "channels": 0.514, "absorber_t": 0.145, "fiber_m_mm2": 0.188}
    for bad in (["cost_w_scint=1"], ["cost_w_other=1"]):
        with pytest.raises(ValueError):
            KT.cost_weights(bad)
    pw = {"cost_w_scint": 0.153, "cost_w_channels": 0.514, "cost_w_absorber": 0.145, "cost_w_fiber": 0.188}
    assert KU.validate({**P, **pw})["cost_w_channels"] == 0.514
    for bad in ({**P, "cost_w_scint": 1.0}, {**P, **pw, "cost_w_fiber": -0.1}):
        with pytest.raises(ValueError):
            KU.validate(bad)


def test_coinc_groups_param():
    from crvfastsim.design import fom as F
    assert KT.coincidence_groups("", M.RUN2_COUNTERS) == ()
    g = KT.coincidence_groups("sector_type", M.RUN2_COUNTERS)
    assert g == F.sector_type_groups(M.RUN2_COUNTERS) and len({t for _, t in g}) < len(g)   # sectors share types
    assert KU.validate(P)["coinc_groups"] == "" and KU.validate({**P, "coinc_groups": "sector_type"})["coinc_groups"]
    with pytest.raises(ValueError):
        KU.validate({**P, "coinc_groups": "filler"})
    with pytest.raises(ValueError):
        KT.coincidence_groups("filler", M.RUN2_COUNTERS)


def test_time_window_params():
    from crvfastsim.design import veto as V
    assert KT.time_window("", ["window_side=", "window_top="]) is None
    tw = KT.time_window("stock", ["window_side=15.0", "window_top="])
    assert isinstance(tw, V.TimeWindowConfig) and tw.type_windows == (("R", 15.0), ("L", 15.0)) and not tw.windows
    assert KT.time_window("stock", ["window_side=None", "window_top=None"]).type_windows == ()
    assert tw.feb_phase_ns == 0.0 and tw.offset_sd == 0.0                 # the data have no MC timing terms
    mc = KT.time_window("offline_mc", ["window_side=15.0", "window_top="])
    assert (mc.feb_phase_ns, mc.offset_sd) == (12.5, 0.95) and mc.type_windows == tw.type_windows
    for mode, pairs in (("", ["window_side=15"]), ("wide", []), ("stock", ["window_side=0"]),
                        ("stock", ["window_x=3"])):
        with pytest.raises(ValueError):
            KT.time_window(mode, pairs)
    assert "--time-window @p_time_window@" in KT.BODY and "--windows window_side=@p_window_side@ window_top=" in KT.BODY
    assert KU.validate(P)["time_window"] == "" and KU.validate({**P, "time_window": "stock",
                                                              "window_side": 15.0})["window_side"] == 15.0
    for bad in ({"time_window": "wide"}, {"window_top": 25.0}, {"time_window": "stock", "window_side": 0.0}):
        with pytest.raises(ValueError):
            KU.validate({**P, **bad})


def test_plain_render_refuses_the_delegated_task(tmp_path):
    _, _, kit = make(tmp_path)
    with pytest.raises(ValueError, match="delegate"):
        kit.render(P)


def test_design_words():
    assert KT.design_dict(["n_layers=5.0", "thickness=", "absorber_material=MildSteel", "tilt_deg=12.5"]) == \
        {"n_layers": 5, "absorber_material": "MildSteel", "tilt_deg": 12.5}
    with pytest.raises(ValueError):
        KT.design_dict(["layers=4"])


def test_parameter_domain():
    p = KU.validate(P)
    assert p["n_layers"] == 5 and p["thickness"] == "" and p["dtype"] == "float64" and p["pe_scale"] == 0.847
    for bad in ({**P, "n_layers": 0.0}, {**P, "n_layers": 4.5}, {**P, "tilt_deg": 85.0}, {**P, "dtype": "float16"},
                {**P, "absorber_material": "Wood"}, {**P, "coincidence_layers": 6.0}, {**P, "sample": "other"},
                {**P, "colour": 1.0}, {**P, "spare_layers": 1.0}, {k: v for k, v in {**P, "spare_layers": 5.0}.items()
                                                                   if k != "coincidence_layers"}):
        with pytest.raises(ValueError):
            KU.validate(bad)


def test_submit_renders_a_cpu_job_and_results_need_the_cleanup(tmp_path):
    site, ep, kit = make(tmp_path)
    assert kit.check("d1", P, [], [])["ok"]
    assert kit.submit("d1", P, [], []) == {"handle": "d1"}
    body = site.body
    assert subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True).returncode == 0
    assert "--nv" not in body and "nvidia-smi" not in body and "JAX_PLATFORMS=cpu" in body
    assert f'echo "{SHA}  $MU" | sha256sum -c -' in body and "/path/to/slurm/crv_design_data/run2_ce_proxy_v1.npz" in body
    assert all(t in body for t in KT.TABLES) and "cleanup.txt" in body
    assert "n_layers=5 " in body and "thickness=''" in body and "--dtype float64" in body
    assert "--table-mode scaled" in body and "NAT=" not in body and '-B "$NAT"' not in body
    assert "--cost-weights cost_w_scint=''" in body                        # empty = equal weights
    assert "/path/to/slurm/crv_design_code_kit/snap" in body
    j = ep.state.get("d1").job_id
    assert kit.status("d1")["state"] == "working"
    site.state[j] = "COMPLETED"
    r = kit.results("d1")
    assert r["metrics"]["inefficiency"] == pytest.approx(2.3e-3) and r["metadata"]["artifact_binding"] == "verified"
    assert kit.submit("d1", P, [], []) == {"handle": "d1"}                 # idempotent
    with pytest.raises(ValueError):
        kit.submit("d1", {**P, "n_layers": 6.0}, [], [])                    # same name, other params


def test_results_refused_without_cleanup_record(tmp_path):
    site, ep, kit = make(tmp_path, cleanup=False)
    kit.submit("d2", P, [], [])
    site.state[ep.state.get("d2").job_id] = "COMPLETED"
    with pytest.raises(ValueError, match="cleanup"):
        kit.results("d2")


TRI = {"task": "crv_design", "n_layers": 6.0, "spare_layers": 1.0, "thickness": 30.0, "width": 42.38,
       "fiber_diameter": 1.548, "absorber": 9.79, "max_length": 5984.0, "profile": "triangle", "interlock": 1.0,
       "table_mode": "native", "place_policy": "first", "coinc_groups": "sector_type"}


def test_native_sets():
    assert set(KT.TABLE_MODES) == {"native"} and all(c["profile"] in KT.PROFILES for c in KT.NATIVE_SETS.values())
    assert KT.native_set(KU.validate(TRI)) == "tri_t30p00_w42p38_f1p5_h12p75"
    assert KT.native_set(KU.validate({**TRI, "thickness": 20.0, "width": 40.0})) == "tri_t20p00_w40p00_f1p5_h8p50"
    for bad in ({"thickness": ""}, {"fiber_diameter": 1.4}, {"profile": "rect", "width": 40.0}):   # no set for these
        with pytest.raises(ValueError):
            KT.native_set({**TRI, **bad})
    for bad in ({"table_mode": "scaled"}, {"interlock": 2.0}, {"profile": "rect"}, {"interlock": 1.0, "tilt_deg": 5.0}):
        with pytest.raises(ValueError):
            KU.validate({**TRI, **bad})


RECT = {"task": "crv_design", "n_layers": 6.0, "spare_layers": 1.0, "thickness": 30.0, "width": 42.38176960069378,
        "fiber_diameter": 1.5476644391794123, "absorber": 9.787286247705008, "max_length": 5984.115381891362,
        "table_mode": "native", "place_policy": "first", "coinc_groups": "sector_type"}


def test_native_sets_rectangles():
    """The rectangle sets match their design's unrounded campaign knobs (within tol), and only their own profile."""
    assert KT.native_set(KU.validate(RECT)) == "t30p00_w42p38_f1p5_s21p46"
    assert KT.native_set(KU.validate({**RECT, "profile": "rect"})) == "t30p00_w42p38_f1p5_s21p46"
    for bad in ({"width": 42.40}, {"fiber_diameter": 1.56}, {"thickness": 29.98}):
        with pytest.raises(ValueError, match="no native table set"):
            KT.native_set({**RECT, **bad})
    with pytest.raises(ValueError, match="no native table set"):            # design B: no Run 2-length set
        KT.native_set({**RECT, "width": 44.92, "fiber_diameter": 1.672})
    for name, c in KT.NATIVE_SETS.items():
        assert KT.native_set({**c, "profile": c["profile"]}) == name          # every set finds itself
        if c["profile"] == "triangle":
            assert c.get("tol", KT.NATIVE_TOL) == KT.NATIVE_TOL                  # prisms stay exact


def test_rect_native_submit_pins_its_tables(tmp_path):
    site, ep, kit = make(tmp_path)
    assert kit.check("r1", RECT, [], [])["ok"]
    kit.submit("r1", RECT, [], [])
    body = site.body
    nat = "/path/to/slurm/crv_design_data/tables/t30p00_w42p38_f1p5_s21p46"
    assert f"NAT={nat}" in body and '--table-mode native --native-lookup-dir "${NAT:-}"' in body
    assert all(f'echo "{SHA}  $NAT/{t}" | sha256sum -c -' in body for t in KT.TABLES)


def test_triangle_submit_pins_the_native_tables(tmp_path):
    site, ep, kit = make(tmp_path)
    assert kit.check("t1", TRI, [], [])["ok"]
    kit.submit("t1", TRI, [], [])
    body = site.body
    assert subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True).returncode == 0
    nat = "/path/to/slurm/crv_design_data/tables/tri_t30p00_w42p38_f1p5_h12p75"
    assert f"NAT={nat}" in body and '-B "$NAT"' in body
    assert all(f'echo "{SHA}  $NAT/{t}" | sha256sum -c -' in body for t in KT.TABLES)
    assert body.index(f'$NAT/{KT.TABLES[0]}') < body.index("kit_task run")            # checked before use
    assert '--table-mode native --native-lookup-dir "${NAT:-}"' in body
    assert "profile=triangle" in body and "interlock=1" in body
    rec = json.loads((kit.out_root.parent / "crv_design" / "t1.json").read_text())
    files = rec["manifest"]["inputs"]["files"]
    assert [f["src"] for f in files[1:]] == [f"tables/tri_t30p00_w42p38_f1p5_h12p75/{t}" for t in KT.TABLES]
    assert rec["resources"]["mem_gb"] == KT.RESOURCES_TRIANGLE["mem_gb"] == 18


def _eaf(tmp_path):
    from mu2efastsim.endpoints.eaf import EAFEndpoint
    ep = EAFEndpoint(workdir=str(tmp_path / "work"), state_dir=tmp_path / "ejobs", hub_client=object(),
                     shared_prefix=str(tmp_path), fnal_data="/path/to/fnal/crv_fastsim", code="/path/to/code",
                     venv="/path/to/venv")
    return FastsimKit(endpoint=ep, state_dir=tmp_path / "ekit")


def test_eaf_renders_the_mounted_body(tmp_path):
    kit = _eaf(tmp_path)
    body, res = kit.render({**P, "sample": "run2_ce_entry_dev60m_v1"})
    assert (res.cores, res.mem_gb, res.gpus) == (2, 8, 0) and "apptainer" not in body
    assert kitmod._CODE_PIN in body and 'cleanup.txt' in body and "trap 'rm -rf" in body      # G1: pin + tables trap
    assert "/DataFiles/CRVConditions/v6_0/$f" in body and " ".join(KT.TABLES) in body
    assert ("run2_ce_entry_dev60m_v1) MU=/path/to/fnal/crv_fastsim/crv_design/run2_ce_entry_dev60m_v1.npz; "
            f"SHA={KT.SAMPLE_SHA256['run2_ce_entry_dev60m_v1']};;") in body
    assert 'echo "$SHA  $MU" | sha256sum -c -' in body and "case run2_ce_entry_dev60m_v1 in" in body
    assert "-m crvfastsim.design.kit_task run" in body and "export JAX_PLATFORMS=cpu" in body
    assert not re.search(r"@[A-Za-z_0-9]+@", body)
    assert set(KT.SAMPLE_SHA256) == set(KT.SAMPLES) and all(len(h) == 64 for h in KT.SAMPLE_SHA256.values())
    r = subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    assert kit.check("c1", P, [], [])["ok"]


def test_eaf_refuses_what_the_slurm_route_refuses(tmp_path):
    kit = _eaf(tmp_path)
    for bad in ({**P, "profile": "triangle"}, TRI, {**P, "sample": "nope"}, {**P, "spare_layers": 1.0},
                {**P, "place_remedies": "thin:thinU:Outer CRV-U:10"}):
        with pytest.raises(ValueError):
            kit.render(bad)
        assert not kit.check("c2", bad, [], [])["ok"]


SWAP = {"task": "crv_design", "swap_modules": "T4.m6,T4.m7,R2.m3", "n_swap": 2.0, "rep_n_layers": 8.0,
        "rep_stack": "split", "rep_spare_layers": 2.0, "sample": "run2_ce_entry_dev60m_v1",
        "coinc_groups": "sector_type", "time_window": "stock"}
SWAP_TRI = {**SWAP, "rep_n_layers": 4.0, "rep_stack": "", "rep_spare_layers": 1.0, "rep_profile": "triangle",
            "rep_optics": "native", "rep_table_set": "tri_t20p00_w40p00_f1p5_h8p50", "rep_flip": 1.0}


def test_swap_params():
    from crvfastsim.design import swap as S
    assert set(KT.SWAP_METRICS) <= set(KT.METRICS) and set(KT.SWAP) <= set(KT.PARAMS)
    p = KU.validate(SWAP)
    assert p["n_swap"] == 2 and p["rep_stack"] == "split"
    words = [f"{k}={'' if p[k] == '' else p[k]}" for k in KT.SWAP]
    sw = KT.swap_dict(words)
    rep = S.Replacement.from_dict(KT.replacement_dict(sw))
    assert rep == S.Replacement(n_layers=8, stack="split", coincidence_layers=6)
    tri = KT.replacement_dict(KT.swap_dict([f"{k}={v}" for k, v in KU.validate(SWAP_TRI).items() if k in KT.SWAP]))
    assert S.Replacement.from_dict(tri) == S.Replacement(profile="triangle", optics="native", thickness=20.0,
                                                        width=40.0, flip=True, coincidence_layers=3)
    assert KT.swap_dict(["swap_modules=", "rep_n_layers=8"]) == {}
    q = KU.validate({**SWAP, "swap_rect_finder": "most_lit", "swap_mixed": "alone"})
    sq = KT.swap_dict([f"{k}={q[k]}" for k in KT.SWAP])
    assert sq["swap_rect_finder"] == "most_lit" and sq["swap_mixed"] == "alone"
    assert "rect_finder" not in KT.replacement_dict(sq) and "mixed" not in KT.replacement_dict(sq)
    for bad in ({"swap_modules": "T4m6"}, {"swap_modules": "T4.m6,T4.m6"}, {"n_swap": 4.0}, {"n_layers": 6.0},
                {"place_policy": "first"}, {"rep_coincidence_layers": 5.0}, {"rep_stack": "pairs"},
                {"rep_profile": "triangle"}, {"rep_optics": "native"}, {"rep_table_set": "nope"},
                {"rep_thickness": 9.0, "rep_scint_share": 0.7}, {"table_mode": "native"},
                {"swap_rect_finder": "all"}, {"swap_mixed": "both"}):
        with pytest.raises(ValueError):
            KU.validate({**SWAP, **bad})
    with pytest.raises(ValueError):
        KU.validate({"task": "crv_design", "rep_n_layers": 8.0})              # rep_* without swap_modules


def test_swap_submit(tmp_path):
    site, ep, kit = make(tmp_path)
    assert kit.check("s1", SWAP, [], [])["ok"]
    kit.submit("s1", SWAP, [], [])
    body = site.body
    assert subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True).returncode == 0
    assert "swap_modules=T4.m6,T4.m7,R2.m3" in body and "n_swap=2 " in body and "rep_stack=split" in body
    assert "--table-mode scaled" in body and "NAT=" not in body
    assert 'NC="$(dirname "$(readlink -f "${M2FS_JOB_DIR:-$(dirname "$M2FS_OUT")}")")/crv_nominal_cache"' in body
    assert "CRVFS_NOMINAL_CACHE=$NC" in body
    rec = json.loads((kit.out_root.parent / "crv_design" / "s1.json").read_text())
    assert rec["resources"]["mem_gb"] == KT.RESOURCES_SWAP["mem_gb"]
    site, ep, kit = make(tmp_path / "t")
    kit.submit("s2", SWAP_TRI, [], [])
    nat = "/path/to/slurm/crv_design_data/tables/tri_t20p00_w40p00_f1p5_h8p50"
    assert f"NAT={nat}" in site.body and '--table-mode native --native-lookup-dir "${NAT:-}"' in site.body
    rec = json.loads((kit.out_root.parent / "crv_design" / "s2.json").read_text())
    assert [f["src"] for f in rec["manifest"]["inputs"]["files"][1:]] == \
        [f"tables/tri_t20p00_w40p00_f1p5_h8p50/{t}" for t in KT.TABLES]
    assert rec["resources"]["mem_gb"] == KT.RESOURCES_TRIANGLE["mem_gb"]
    with pytest.raises(ValueError):
        KT.mounted_resources(SWAP_TRI, kitmod.Resources)


def test_below_param(tmp_path):
    """below names the endpoint-resident GDML of the material below the MSC plane: pinned, bound, cached with the
    nominal scores, passed as --below-gdml; empty leaves the body without it; the mounted route refuses it."""
    assert KU.validate({**SWAP})["below"] == ""
    with pytest.raises(ValueError):
        KU.validate({**SWAP, "below": "run1"})
    site, ep, kit = make(tmp_path)
    kit.submit("b1", {**SWAP, "below": "run2_v10", "max_muons": 20000}, [], [])
    body = site.body
    assert subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True).returncode == 0
    assert "BELOW_GDML=/path/to/slurm/crv_design_data/geometry/mu2e_run2_v10.gdml" in body
    assert '$BELOW_GDML" | sha256sum -c -' in body and "CRVFS_BELOW_CACHE=$NC" in body
    assert '-B "$(dirname "$BELOW_GDML")"' in body and '--below-gdml "${BELOW_GDML:-}"' in body
    assert "--below-replicas 16" in body                                   # replicas by default (below_replicas)
    rec = json.loads((kit.out_root.parent / "crv_design" / "b1.json").read_text())
    assert [f["src"] for f in rec["manifest"]["inputs"]["files"]][-1] == KT.BELOW_GDML["run2_v10"]
    site, ep, kit = make(tmp_path / "d")
    kit.submit("b2", {**P, "below": "run2_v10"}, [], [])          # a design point: the world cache needs NC too
    assert "CRVFS_BELOW_CACHE=$NC" in site.body and "crv_nominal_cache" in site.body
    site, ep, kit = make(tmp_path / "n")
    kit.submit("b3", SWAP, [], [])
    assert "BELOW_GDML=" not in site.body and "CRVFS_BELOW_CACHE" not in site.body
    with pytest.raises(ValueError):
        KT.mounted_resources({**SWAP, "below": "run2_v10"}, dict)


def test_below_replicas_resources():
    """below_replicas points get the replica memory and time measured with block scoring (memory nearly flat in the
    muons) for their muons, at any sample size; below_replicas 0 keeps the base request."""
    from crvfastsim.design import fom as F
    assert KT.BELOW_BLOCK == F.BLOCK_MUONS
    base = KU.CrvDesignJob.resources(KU.validate({**P}))
    assert KU.CrvDesignJob.resources(KU.validate({**P, "below": "run2_v10", "below_replicas": 0})) == base
    dev = {**P, "below": "run2_v10", "sample": "run2_ce_entry_dev10m_v1"}
    for n, gb, minutes in ((30000, 6.7, 10.6), (120000, 8.8, 50.5)):            # measured cold jobs
        r = KU.CrvDesignJob.resources(KU.validate({**dev, "max_muons": n}))
        assert r.mem_gb == math.ceil(1.5 * (1.5 + 0.9 * 5 + 0.025 * n / 1000))
        assert r.mem_gb >= 1.5 * gb and r.minutes >= 1.5 * minutes
    r = KU.CrvDesignJob.resources(KU.validate({**P, "below": "run2_v10"}))          # proxy sample, 18,287 muons
    assert r.minutes == max(base.minutes, math.ceil(1.5 * 50 * 18287 / 60000 + 5)) and r.minutes > 1.5 * 14.7
    s = KU.CrvDesignJob.resources(KU.validate({**SWAP, "below": "run2_v10", "max_muons": 20000}))
    assert s.mem_gb >= 1.5 * 6.5 and s.minutes >= 1.5 * 15.0                    # measured swap
    assert s.mem_gb == max(KT.RESOURCES_SWAP["mem_gb"], math.ceil(1.5 * (1.5 + 4.5 + 2.5 * 0.025 * 20 + 0.5)))
    assert s.minutes == math.ceil(1.5 * 2 * 50 * 20000 / 60000 + 5)
    full = KU.CrvDesignJob.resources(KU.validate({**SWAP, "below": "run2_v10"}))  # 885k muons: no cap
    assert full.mem_gb == math.ceil(1.5 * (1.5 + 4.5 + 2.5 * 0.025 * 885.295 + 0.5))
    assert full.minutes == math.ceil(1.5 * 2 * 50 * 885295 / 60000 + 5)
    t = KU.CrvDesignJob.resources(KU.validate({**TRI, "below": "run2_v10", "sample": "run2_ce_entry_dev10m_v1",
                                               "max_muons": 30000}))
    assert t.mem_gb >= math.ceil(1.5 * (1.5 + 9.0 + 0.75)) and t.minutes == math.ceil(1.5 * 2 * 50 * 30000 / 60000 + 5)


def test_sample_tables_agree():
    """Every sample has a file, a checksum and a muon count."""
    assert set(KT.SAMPLES) == set(KT.SAMPLE_MUONS) == set(KT.SAMPLE_SHA256)


def test_uva_resources_by_profile_placement_and_window():
    base = dict(KT.DEFAULTS)
    assert KU.CrvDesignJob.resources(base).mem_gb == KT.RESOURCES["mem_gb"] == 8
    assert KU.CrvDesignJob.resources({**base, "place_policy": "first"}).mem_gb == KT.RESOURCES_PLACED["mem_gb"] == 20
    assert KU.CrvDesignJob.resources({**base, "time_window": "stock"}).mem_gb == 20
    assert KU.CrvDesignJob.resources({**base, "time_window": "stock"}).minutes == 60
    assert KU.CrvDesignJob.resources({**base, "profile": "triangle", "place_policy": "first"}).mem_gb == 18


def test_deadtime_calibration_params():
    assert KU.validate(P)["deadtime_calibration"] == "" and KU.validate(P)["deadtime_rung"] == "qualB"
    assert KU.validate({**P, "deadtime_calibration": "stock_v1", "deadtime_rung": "standard"})["deadtime_rung"] == "standard"
    for bad in ({"deadtime_calibration": "nope"}, {"deadtime_calibration": "stock_v1", "deadtime_rung": "nope"}):
        with pytest.raises(ValueError):
            KU.validate({**P, **bad})
    assert set(KT.DEADTIME_METRICS) <= set(KT.METRICS)


def test_deadtime_calibration_submit_pins_the_file(tmp_path):
    site, ep, kit = make(tmp_path)
    q = {**P, "deadtime_calibration": "stock_v1"}
    assert kit.check("dc1", q, [], [])["ok"]
    kit.submit("dc1", q, [], [])
    body = site.body
    assert subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True).returncode == 0
    dtc = "/path/to/slurm/crv_design_data/" + KT.DEADTIME_CALIBRATIONS["stock_v1"]
    assert f"DTC={dtc}" in body and '-B "$DTC"' in body
    assert f'echo "{SHA}  $DTC" | sha256sum -c -' in body
    assert body.index("$DTC\" | sha256sum") < body.index("kit_task run")              # checked before use
    assert '--deadtime-calibration "${DTC:-}" --deadtime-rung qualB' in body
    rec = json.loads((kit.out_root.parent / "crv_design" / "dc1.json").read_text())
    assert rec["manifest"]["inputs"]["files"][-1]["src"] == KT.DEADTIME_CALIBRATIONS["stock_v1"]
    kit.submit("dc0", P, [], [])                                  # none: no file, DTC emptied, never inherited
    assert "DTC=''\n" in site.body and "DTC=/" not in site.body and '-B "$DTC"' not in site.body
    assert site.body.index("DTC=''") < site.body.index('--deadtime-calibration "${DTC:-}"')
    assert subprocess.run(["bash", "-n"], input=site.body.encode(), capture_output=True).returncode == 0


def test_native_tables_and_calibration_pin_each_file(tmp_path):
    site, ep, kit = make(tmp_path, per_path=True)
    q = {**RECT, "deadtime_calibration": "stock_v1"}
    assert kit.check("nd1", q, [], [])["ok"]
    kit.submit("nd1", q, [], [])
    body = site.body
    assert subprocess.run(["bash", "-n"], input=body.encode(), capture_output=True).returncode == 0
    data = "/path/to/slurm/crv_design_data"
    nat = f"{data}/tables/t30p00_w42p38_f1p5_s21p46"
    dtc = f"{data}/" + KT.DEADTIME_CALIBRATIONS["stock_v1"]
    pins = {"$MU": pin_of(KU.fingerprint_command(f"{data}/{KT.SAMPLES[RECT.get('sample', 'run2_ce_proxy_v1')]}")),
            "$DTC": pin_of(KU.fingerprint_command(dtc)),
            **{f"$NAT/{t}": pin_of(KU.fingerprint_command(f"{nat}/{t}")) for t in KT.TABLES}}
    assert len(set(pins.values())) == len(pins)                               # every file its own sha
    for where, h in pins.items():
        assert f'echo "{h}  {where}" | sha256sum -c -' in body, where
    rec = json.loads((kit.out_root.parent / "crv_design" / "nd1.json").read_text())
    srcs = [f["src"] for f in rec["manifest"]["inputs"]["files"]]
    assert srcs[1:1 + len(KT.TABLES)] == [f"tables/t30p00_w42p38_f1p5_s21p46/{t}" for t in KT.TABLES]
    assert srcs[-1] == KT.DEADTIME_CALIBRATIONS["stock_v1"] and len(srcs) == 2 + len(KT.TABLES)


def test_mounted_body_never_reads_a_calibration():
    body = KT.mounted_body("", "@tables@")
    assert "--deadtime-calibration '' --deadtime-rung @p_deadtime_rung@" in body and "DTC" not in body


def test_deadtime_rungs_match_the_calibration_scan():
    import inspect

    from crvfastsim.deadtime import api, scan
    assert KT.DEADTIME_RUNGS == inspect.signature(scan.calibration).parameters["rungs"].default
    assert KT.DEFAULTS["deadtime_rung"] == api.RUNG_DEFAULT


def test_deadtime_metrics_are_conditional_on_a_calibration():
    from types import SimpleNamespace

    from mu2efastsim.endpoints import capabilities as C, chainpoint
    # the UVA delegate's route: crv_design runs where the endpoint has a shell (or mounted FNAL data); a stream-only
    # endpoint has no crv_design route and every metric would be unavailable
    ep = SimpleNamespace(name="uva", _sh=lambda *a, **k: pytest.fail("remote I/O"))
    plain = C.resolve("crv_design", KU.validate(P), ep, kitmod.TASKS, chainpoint)
    assert plain["route"]["supported"] and plain["route"]["name"] == "shell"
    cal = C.resolve("crv_design", KU.validate({**P, "deadtime_calibration": "stock_v1"}), ep, kitmod.TASKS, chainpoint)
    for name in KT.DEADTIME_METRICS:
        assert plain["metrics"][name]["availability"] == "unavailable"
        assert cal["metrics"][name]["availability"] == "conditional"
    with pytest.raises(ValueError, match="unavailable"):
        C.require_metrics(["deadtime"], plain)


@pytest.mark.parametrize("with_cal", [False, True])
def test_run_passes_the_calibration_and_records_it(tmp_path, monkeypatch, with_cal):
    np = pytest.importorskip("numpy")
    from crvfastsim.deadtime import api
    from crvfastsim.design import fom
    seen = {}

    class Ctx:
        cuts, counters = {}, None

        def __init__(self, **kw):
            pass

    def evaluate(design, muons, ctx, cfg, cal, dtype):
        seen["cal"] = cal
        r = dict(inefficiency=1e-4, inefficiency_err=1e-5, inefficiency_covered=1e-4, uncovered_fraction=0.0,
                 stopped_fraction=0.0, deadtime_rate_ratio=0.5, ly_margin=1.1, cost=1.0, n_muons=len(muons["p"]),
                 n_bars=5, wall_s=1.0, cost_rel=dict(scint_m3=1.0, channels=1.0, absorber_t=1.0, fiber_m_mm2=1.0),
                 table_substitutions=[])
        if cal is not None:
            r.update(deadtime=0.02, k_source={"R1": "measured", "T1": "extrapolated"})
        return r

    monkeypatch.setattr(fom, "Context", Ctx)
    monkeypatch.setattr(fom, "evaluate", evaluate)
    monkeypatch.setattr(api, "load_calibration", lambda path, rung: {"rung": "standard", "src": path})
    mu = tmp_path / "mu.npz"
    np.savez(mu, origin=np.zeros((3, 3)), direction=np.tile([0.0, -1.0, 0.0], (3, 1)), p=np.full(3, 1000.0))
    out = tmp_path / "out"
    out.mkdir()
    argv = ["--out", str(out), "--muons", str(mu), "--lookup-dir", str(tmp_path), "--dtype", "float64",
            "--pe-scale", "0.847", "--kappa", "1", "--f-acc", "0.5", "--beta", "1", "--aging-c1", "0.7",
            "--aging-ref", "0.86"]
    if with_cal:
        argv += ["--deadtime-calibration", str(tmp_path / "cal.json"), "--deadtime-rung", "standard"]
    assert KT.run(argv) == 0
    ev = json.loads((out / "eval.json").read_text())
    m = json.loads((out / "metrics.json").read_text())
    if with_cal:
        assert seen["cal"] == {"rung": "standard", "src": str(tmp_path / "cal.json")}
        assert ev["config"]["deadtime_calibration"] == "cal.json" and ev["config"]["deadtime_rung"] == "standard"
        assert m["deadtime"] == pytest.approx(0.02) and m["deadtime_n_extrapolated"] == 1.0
    else:
        assert seen["cal"] is None and "deadtime" not in m
        assert "deadtime_calibration" not in ev["config"] and "deadtime_rung" not in ev["config"]


def test_deadtime_metrics_only_with_a_calibration():
    r = dict(inefficiency=1e-4, inefficiency_err=1e-5, inefficiency_covered=1e-4, uncovered_fraction=0.0,
             stopped_fraction=0.0, deadtime_rate_ratio=0.5, ly_margin=1.1, cost=1.0, n_muons=10, n_bars=5, wall_s=1.0,
             cost_rel=dict(scint_m3=1.0, channels=1.0, absorber_t=1.0, fiber_m_mm2=1.0))
    assert "deadtime" not in KT.metrics_of(r)
    m = KT.metrics_of({**r, "deadtime": 0.1, "k_source": {"U": "measured", "R1": "extrapolated", "T1": "extrapolated"}})
    assert m["deadtime"] == pytest.approx(0.1) and m["deadtime_n_extrapolated"] == 2.0


def test_eaf_refuses_a_deadtime_calibration(tmp_path):
    kit = _eaf(tmp_path)
    with pytest.raises(ValueError, match="deadtime_calibration"):
        kit.render({**P, "deadtime_calibration": "stock_v1"})


def test_deadtime_calibration_refused_with_a_module_swap():
    with pytest.raises(ValueError, match="module swap"):
        KU.validate({"task": "crv_design", "swap_modules": "T1.m0", "deadtime_calibration": "stock_v1"})


def test_crv_design_is_the_in_tree_kit_plugin():
    """The kit registers crv_design through endpoints.plugins (the in-tree plugin), with its three kit flags."""
    from mu2efastsim.endpoints import kit, plugins
    plugins.by_task.cache_clear()
    assert plugins.for_task("crv_design") is KT
    assert "crv_design" in kit.TASKS
    assert {"crv_design"} <= kit.TABLE_TASKS & kit.DELEGATED_ONLY & kit.MOUNTED_BODIES


def test_the_knob_parsers_live_in_design_knobs():
    """fom and swap read the knob parsers from design.knobs (no kit import); the kit re-exports the same objects."""
    from crvfastsim.design import knobs
    for name in ("COINC_GROUPS", "TIME_WINDOWS", "WINDOW_SECTORS", "coincidence_groups", "time_window",
                 "slope_windows"):
        assert getattr(KT, name) is getattr(knobs, name)
    assert knobs.slope_windows("T3=-6:6, R1=-2:3") == (("T3", -6.0, 6.0), ("R1", -2.0, 3.0))
