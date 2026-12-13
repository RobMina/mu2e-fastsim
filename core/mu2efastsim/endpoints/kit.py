"""fastsimkit: the Mu2eBO evaluator-contract kit for the fast chain on a compute endpoint.

Contract (Mu2eBO core/contract.py): submit(name, params, files, inputs) -> {"handle": name};
status(handle) -> {"state", "message", "poll_ms", "progress"}; results(handle) -> {"metrics", "files", "metadata"};
check, describe, cancel. One BO point = one job: the kit renders a job body from a task template and the point's
params, submits it through an endpoint (``mu2efastsim.endpoints``), and on completion fetches ``out/`` and reads
``out/metrics.json`` (a flat {name: number} map written by the task). Tasks are templates in TASKS; a task names its
resources, the params it accepts and the metrics it returns.

Run as an MCP stdio server (``python -m mu2efastsim.endpoints.kit``) for a kits.toml entry, or use FastsimKit directly.
Environment: FASTSIMKIT_ENDPOINT (default uva; eaf; fermigrid, the FNAL grid through jobsub_lite: endpoints.jobsub), FASTSIMKIT_STATE_DIR (local job records and fetched outputs),
FASTSIMKIT_MAX_SU_PER_JOB (default 500), FASTSIMKIT_GPU_TYPE (uva: the endpoint's gpu_type, "auto" by default,
"none" for each task's own card, or a type such as 1g.24gb or a100; see endpoints.slurm_ssh), FASTSIMKIT_SIF (image path on the site; default
<FASTSIMKIT_SCRATCH>/mu2efastsim.sif, needed only by image-based endpoints). Endpoint settings: see
mu2efastsim.site and each endpoint module.
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any, Dict, Tuple

from hependpoints import kit as _kit

from . import Resources, get
from mu2efastsim import site
from .parameters import schema, validate as validate_parameters
from . import capabilities, geometry as geometry_artifacts, plugins

VERSION = "1"
POLL_MS = _kit.POLL_MS

# A task: params, metrics, resources, body (bash; @sif@ and @p_<param>@ are substituted, shell-quoted; writes
# $M2FS_OUT/metrics.json), defaults, sizer (the request for one call's validated params, when it depends on them:
# beam_edep_cpu's electrons) and check (the task's own checks of validated params, e.g. crv_design's triangle refusal;
# its delegates run them too, so a mounted body refuses the same points). hependpoints.kit.Task.
Task = _kit.Task
_arg = _kit.arg                       # a param as a command-line word (200000.0 -> 200000)
admit_resources = _kit.admit_resources   # an endpoint's pure resource policy, as a ValueError refusal


# Job-side guard, first command in the runtime (run from the code root): the installed git-pinned packages must match the
# code's core/ci/requirements.txt (mu2efastsim/image_pins.py), else exit 4 with the stale packages, before any input is
# staged. Run by path (no package import), on the same sys.path as the job's imports; skipped when the code predates it.
# Being the first command in the container, it also stops a runtime that does not start (missing image, failed bind).
PIN_GUARD = ('python -c "import os, runpy, sys; p = \'core/mu2efastsim/image_pins.py\'; '
             'sys.argv = [p, \'core/ci/requirements.txt\']; os.path.exists(p) and runpy.run_path(p, run_name=\'__main__\')"'
             ' || { echo "image pin check failed: stale pins (above) or the runtime did not start"; exit 4; }\n')

_COMMON = """module load apptainer >/dev/null 2>&1
M2FS_OUT=$(readlink -f "$M2FS_OUT")   # the scratch area may be a symlink (UVA): bind the real path
@runtime_a@echo "host $(hostname) job ${SLURM_JOB_ID:-none} out $M2FS_OUT"; nvidia-smi -L
A """ + PIN_GUARD + """A python -c "import jax, sys; print(jax.devices()); sys.exit(jax.default_backend() != 'gpu')" || { echo "JAX not on the GPU"; exit 5; }
"""

# Copy-compute-delete (E9): the CRVConditions tables are Mu2e-internal. They are fetched per job from the CVMFS
# Stratum-1 into node tmpfs (mode 700), used through CRVFS_LOOKUP_DIR and deleted by an EXIT trap; the deletion is
# recorded in out/cleanup.txt (the kit refuses results without it). Never on shared or scratch storage.
_TABLES = """L=${TMPDIR:-/tmp}/crvfs_kit_j${SLURM_JOB_ID:-0}_$$; mkdir -p "$L"; chmod 700 "$L"
trap 'rm -rf "$L"; echo "$(date -Is) $(hostname) deleted $L" >> "$M2FS_OUT/cleanup.txt"' EXIT
trap 'exit 143' TERM INT
for d in ${TMPDIR:-/tmp}/crvfs_*_j*; do [ -d "$d" ] && [ "$d" != "$L" ] && [ -O "$d" ] || continue; j=${d##*_j}; j=${j%%_*}; squeue -h -j "$j" -o %i 2>/dev/null | grep -q . || rm -rf "$d"; done
@runtime_t@
for f in @tables@; do
  T python -m mu2efastsim.cvmfsget mu2e.opensciencegrid.org /DataFiles/CRVConditions/v6_0/$f "$L/$f" >/dev/null || { echo "fetch $f failed"; exit 3; }
done
ls -la "$L"
"""

# A mounted body (EAF) runs the shared code checkout $M2FS_CODE in place of a code snapshot: the job refuses a checkout
# with uncommitted changes and records its commit in out/code.txt, which `results` returns as metadata["code"], so a
# board row traces to the code it ran.
_CODE_PIN = """git -C "$M2FS_CODE" rev-parse HEAD > /dev/null 2>&1 || { echo "code checkout $M2FS_CODE is not a git tree"; exit 2; }
[ -z "$(git -C "$M2FS_CODE" status --porcelain --untracked-files=no)" ] || { echo "code checkout $M2FS_CODE has uncommitted changes"; exit 2; }
git -C "$M2FS_CODE" log -1 --format="commit %H%nsubject %s" > "$M2FS_OUT/code.txt"
"""

# json -> metrics.json helper run inside the image: flattens chosen keys of the task's JSON outputs
_METRICS = """A python - "$M2FS_OUT" <<'EOF'
import json, os, sys
o = sys.argv[1]; m = {}
def load(p):
    p = os.path.join(o, p)
    return json.load(open(p)) if os.path.exists(p) else None
@metrics_py@
json.dump({k: float(v) for k, v in m.items()}, open(os.path.join(o, "metrics.json"), "w"))
EOF
"""

TASKS: Dict[str, Task] = {
    # synthetic CRV reco chain throughput: a smoke task for the endpoint (no Mu2e-internal input)
    "reco_bench": Task(
        params=("events", "seed"), metrics=("events_per_s", "first_call_s", "events"),
        resources=Resources(cores=8, mem_gb=48, gpus=1, gpu_type="a100", minutes=30),
        body=_COMMON + """A python -m crvfastsim reco-bench synthetic --stage chain --max-events @p_events@ --length 12 \\
  --batch 65536 --repeat 3 --seed @p_seed@ --outdir "$M2FS_OUT/bench" > "$M2FS_OUT/bench.txt" 2>&1 || exit 6
A python - "$M2FS_OUT" <<'EOF'
import glob, json, sys
j = json.load(open(sorted(glob.glob(sys.argv[1] + "/bench/*.json"))[-1]))
def find(d, k):
    if isinstance(d, dict):
        if k in d and isinstance(d[k], (int, float)): return d[k]
        for v in d.values():
            r = find(v, k)
            if r is not None: return r
    return None
m = {k: float(find(j, k)) for k in ("events_per_s", "first_call_s", "events") if find(j, k) is not None}
json.dump(m, open(sys.argv[1] + "/metrics.json", "w"))
EOF
"""),
    # CRV response throughput with the REAL v6_0 lookup table and photon map (copy-compute-delete)
    "response_bench": Task(
        params=("rows", "sipms", "seed"),
        metrics=("photon_rows_per_s", "photons_per_row", "sipms_per_s", "charges_per_photon"),
        resources=Resources(cores=8, mem_gb=64, gpus=1, gpu_type="a100", minutes=30),
        body=_COMMON + _TABLES.replace("@tables@", "LookupTable_3200_0 photonMap.root") + """B="python -m crvfastsim.response.bench --repeat 3"
T $B --table 3200_0 --rows @p_rows@ --numpy-rows 0 --seed @p_seed@ --outdir "$M2FS_OUT/ph" > "$M2FS_OUT/ph.txt" 2>&1 || exit 6
T $B --stage sipm --photon-map "$L/photonMap.root" --sipms @p_sipms@ --numpy-sipms 0 --seed @p_seed@ --outdir "$M2FS_OUT/si" > "$M2FS_OUT/si.txt" 2>&1 || exit 6
""" + _METRICS.replace("@metrics_py@", """ph, si = load("ph/photon_bench.json"), load("si/sipm_bench.json")
m.update(photon_rows_per_s=ph["jax_rows_per_s"], photons_per_row=ph["jax_photons_per_row"],
         sipms_per_s=si["jax_sipms_per_s"], charges_per_photon=si["jax_charges_per_photon"])""")),
    # V4: JAX photon and SiPM response vs the numpy ports on synthetic muon CrvSteps, real tables; pass flags per
    # check and the largest |relative PE deviation| over the four sector groups
    "v4_response": Task(
        params=("events", "seed"),
        metrics=("v4_photons_pass", "v4_sipm_pass", "v4_photons_max_abs_pe_rel", "v4_sipm_max_abs_pe_rel",
                 "v4_photons_jax_s", "v4_sipm_jax_s"),
        resources=Resources(cores=16, mem_gb=96, gpus=1, gpu_type="a100", minutes=45),
        body=_COMMON + _TABLES.replace("@tables@", "LookupTable_6000_0 LookupTable_2370_1 LookupTable_3200_0 photonMap.root")
        + """T python -m crvfastsim.response.synthsteps --events @p_events@ --seed @p_seed@ --out "$L/steps.root" > "$M2FS_OUT/steps.txt" 2>&1 || exit 6
T python -m crvfastsim v4photons "$L/steps.root" --jax --no-stock --seed @p_seed@ --outdir "$M2FS_OUT/v4ph" > "$M2FS_OUT/v4ph.txt" 2>&1
T python -m crvfastsim v4sipm "$L/steps.root" --jax --no-stock --seed @p_seed@ --outdir "$M2FS_OUT/v4si" > "$M2FS_OUT/v4si.txt" 2>&1
""" + _METRICS.replace("@metrics_py@", """for key, f in (("v4_photons", "v4ph/v4photons_stats.json"), ("v4_sipm", "v4si/v4sipm_stats.json")):
    j = load(f)
    if j is None:
        m[key + "_pass"] = 0.0
        continue
    m[key + "_pass"] = 1.0 if j.get("pass") else 0.0
    m[key + "_max_abs_pe_rel"] = max(abs(g["pe_per_sipm_rel"]) for g in j["groups"].values())
    m[key + "_jax_s"] = j.get("time_s_fast", 0.0)""")),
}

# default runtime: the project image under Apptainer (Slurm sites); an endpoint with a runtime() method supplies its own
# A/T definitions instead (EAF: a venv on shared FNAL storage, since EAF starts its own images)
APPTAINER_RUNTIME = {"a": 'A() { apptainer exec --nv --cleanenv --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} -B "$M2FS_OUT" --pwd /opt/mu2e-fastsim @sif@ "$@"; }\n',
                     "t": 'T() { apptainer exec --nv --cleanenv --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0},CRVFS_LOOKUP_DIR=$L -B "$L" -B "$M2FS_OUT" --pwd /opt/mu2e-fastsim @sif@ "$@"; }'}

# Tasks on Mu2e-internal inputs read in place (G4 gen shards, the tier-1b asset set, CRVCalib/CRVPhoton CSVs under
# @fnal_data@): only on an endpoint that mounts that storage (EAF; `endpoint.fnal_data`). Elsewhere the kit refuses them
# at check and submit: those inputs may not be copied off site except copy-compute-delete, which these tasks do not do.
# Tier 1b: the default asset set strict_v5 (roots library + topology/v3 template sidecars; chainpoint.TIER1B_SETS).
_FNAL_INPUTS = """D=@fnal_data@
G=$D/geometry; T1B=$D/tier1b_strict_v5; GDML=$G/mu2e_extracted_v04.gdml
CAL=$G/crvcalib_sim_best_v1_5_run1400.csv; DEVF=$G/crvphoton_sim_best_v1_5_run1400.csv
for f in "$T1B/library.root" "$T1B/topology.npz" "$T1B/topology.npz.json" \\
  "$T1B/templates_v3.npz" "$T1B/templates_v3.npz.json" "$CAL" "$DEVF" "$GDML"; do [ -r "$f" ] || { echo "missing $f"; exit 3; }; done
"""

TASKS.update({
    # the whole fast chain on real CRY gen shards (runchain: transport -> tier 1b -> photons -> SiPM -> waveforms ->
    # pulses -> coincidences), JAX on the GPU; clusters per generated event per sector type vs the stock chain's
    "chain": Task(
        params=("shards", "max_events", "seed"),
        metrics=("events_with_steps_per_s", "ms_per_event_with_steps", "generated_events", "events_with_steps",
                 "clusters_per_generated_EX", "clusters_per_generated_T1", "clusters_per_generated_T2",
                 "clusters_per_generated_M", "max_abs_cluster_rate_rel"),
        resources=Resources(cores=8, mem_gb=32, gpus=1, gpu_type="a100", minutes=60),
        body=_COMMON + _TABLES.replace("@tables@", "LookupTable_6000_0 LookupTable_2370_1 LookupTable_3200_0 photonMap.root")
        + _FNAL_INPUTS + """GEN=(); REF=()
N=@p_shards@; [ "$N" -ge 1 ] && [ "$N" -le 10 ] || { echo "shards must be 1..10 (held-out G4 shards 11-20)"; exit 2; }
for i in $(seq 11 $((10 + N))); do   # stock chain (G4 + digi + reco) on the same shards: the V2 reference tables
  GEN+=("$D/g4ref_v1_tables/gen.001400_000000$i.root"); r="$D/v2_fastC_v1/ref.001400_000000$i.root"
  [ -r "$r" ] && REF+=("$r"); done
T python -m crvfastsim runchain "${GEN[@]}" --tier1b strict_v5 --tier1b-dir "$T1B" --calib "$CAL" --deviation "$DEVF" --gdml "$GDML" --jax \
  --max-events @p_max_events@ --seed @p_seed@ ${REF:+--compare "${REF[@]}"} --outdir "$M2FS_OUT/chain" > "$M2FS_OUT/chain.txt" 2>&1 || exit 6
""" + _METRICS.replace("@metrics_py@", """j = load("chain/runchain_stats.json")
T = j["timers"]; nev = max(T.get("events_with_steps", 1), 1)
work = sum(v for k, v in T.items() if k.endswith("_s") and k != "setup_s")
m.update(events_with_steps_per_s=nev / max(work, 1e-9), ms_per_event_with_steps=1e3 * work / nev,
         generated_events=j["generated_events"], events_with_steps=nev)
for k, v in j.get("clusters_per_generated", {}).items():
    m["clusters_per_generated_" + k] = v
ref = j.get("clusters_per_generated_ref")
if ref:
    m["max_abs_cluster_rate_rel"] = max(abs(j["clusters_per_generated"].get(k, 0.0) / v - 1) for k, v in ref.items() if v)""")),
    # regression set on the endpoint (veto plan E-P6): unit tests, V4 photons and SiPM (JAX and fused device), the
    # reco reproducibility check (R5/P6: same seed bit-identical, CPU vs GPU statistical) and the chain on one shard;
    # regression_pass = 1 only if every part passes
    "regression": Task(
        params=("events", "seed"),
        metrics=("pytest_failed", "v4_photons_pass", "v4_sipm_jax_pass", "v4_sipm_device_pass", "repro_bit_identical",
                 "repro_cpu_gpu_statistical", "chain_ok", "regression_pass"),
        resources=Resources(cores=8, mem_gb=32, gpus=1, gpu_type="a100", minutes=90),
        body=_COMMON + _TABLES.replace("@tables@", "LookupTable_6000_0 LookupTable_2370_1 LookupTable_3200_0 photonMap.root")
        + _FNAL_INPUTS + """T python -m pytest -q -p no:cacheprovider crv/tests core/tests > "$M2FS_OUT/pytest.txt" 2>&1
T python -m crvfastsim.response.synthsteps --events @p_events@ --seed @p_seed@ --out "$L/steps.root" > "$M2FS_OUT/steps.txt" 2>&1 || exit 6
T python -m crvfastsim v4photons "$L/steps.root" --jax --no-stock --seed @p_seed@ --outdir "$M2FS_OUT/v4ph" > "$M2FS_OUT/v4ph.txt" 2>&1
T python -m crvfastsim v4sipm "$L/steps.root" --jax --no-stock --seed @p_seed@ --outdir "$M2FS_OUT/v4si_jax" > "$M2FS_OUT/v4si_jax.txt" 2>&1
T python -m crvfastsim v4sipm "$D/g4ref_v1_tables/crvsteps.001400_00000012.root" --device --no-stock --seed @p_seed@ \
  --calib "$CAL" --deviation "$DEVF" --outdir "$M2FS_OUT/v4si_dev" > "$M2FS_OUT/v4si_dev.txt" 2>&1
A python -m crvfastsim reco-repro synthetic --max-events 5000 --outdir "$M2FS_OUT/repro_gpu" > "$M2FS_OUT/repro_gpu.txt" 2>&1
RX=$(ls "$M2FS_OUT"/repro_gpu/repro_*.npz 2>/dev/null | head -1)
JAX_PLATFORMS=cpu A python -m crvfastsim reco-repro synthetic --max-events 5000 --outdir "$M2FS_OUT/repro_cpu" ${RX:+--against "$RX"} > "$M2FS_OUT/repro_cpu.txt" 2>&1
T python -m crvfastsim runchain "$D/g4ref_v1_tables/gen.001400_00000011.root" --tier1b strict_v5 --tier1b-dir "$T1B" --calib "$CAL" --deviation "$DEVF" --gdml "$GDML" \
  --jax --max-events 10000 --seed @p_seed@ --outdir "$M2FS_OUT/chain" > "$M2FS_OUT/chain.txt" 2>&1
find "$M2FS_OUT" -name '*.npz' -delete
""" + _METRICS.replace("@metrics_py@", """import re
txt = open(os.path.join(o, "pytest.txt")).read() if os.path.exists(os.path.join(o, "pytest.txt")) else ""
fm = re.search(r"(\\d+) failed", txt); pm = re.search(r"(\\d+) passed", txt)
m["pytest_failed"] = float(fm.group(1)) if fm else (0.0 if pm else 1.0)
for key, f in (("v4_photons_pass", "v4ph/v4photons_stats.json"), ("v4_sipm_jax_pass", "v4si_jax/v4sipm_stats.json"),
               ("v4_sipm_device_pass", "v4si_dev/v4sipm_stats.json")):
    j = load(f); m[key] = 1.0 if j and j.get("pass") else 0.0
g, c = load("repro_gpu/repro_stats.json"), load("repro_cpu/repro_stats.json")
m["repro_bit_identical"] = 1.0 if g and g.get("pass_bit_identical") else 0.0
m["repro_cpu_gpu_statistical"] = 1.0 if c and ((c.get("against") or {}).get("comparison") or {}).get("pass_statistical") else 0.0
ch = load("chain/runchain_stats.json")
m["chain_ok"] = 1.0 if ch and ch.get("clusters_per_generated") else 0.0
m["regression_pass"] = float(m["pytest_failed"] == 0 and all(m[k] == 1.0 for k in (
    "v4_photons_pass", "v4_sipm_jax_pass", "v4_sipm_device_pass", "repro_bit_identical", "repro_cpu_gpu_statistical", "chain_ok")))""")),
})

# Tier C4 of the veto optimisation (crvfastsim.veto): a veto rule applied to a cached selection of cosmic tracks and
# coincidences (inefficiency; made by crvfastsim.veto.cosmic_ana under @fnal_data@/veto_ve1) and, if the selection has
# a deadtime sample, to the selected signal tracks of CE + beam frames (deadtime, methods S and F of
# crvfastsim.veto.deadtime; @fnal_data@/deadtime_run1a). CPU only, seconds per point. Gates < 0 mean off.
# gate_mode: 0 = an out-of-gate coincidence removes the event (mu2e_cosmic_ana), 1 = it only cannot veto (58017).
_VETO_C4 = r"""D=@fnal_data@
case @p_selection@ in
  run1a_dev) SEL=$D/veto_ve1/run1a_dev_sel.parquet; DT=$D/deadtime_run1a/ce_mix1bb_dev_sel.parquet;;
  *) echo "unknown selection @p_selection@"; exit 2;;
esac
[ -r "$SEL" ] || { echo "missing $SEL"; exit 3; }
G() { awk -v g="$1" 'BEGIN { if (g + 0 < 0) print "null"; else print g }'; }
GM=$(awk -v g=@p_gate_mode@ 'BEGIN { print (g + 0 >= 0.5) ? "coinc" : "event" }')
printf '{"name": "kit", "dt_lo": %s, "dt_hi": %s, "min_pe": %s, "min_layers": %s, "gate_start_lo": %s, "gate_end_hi": %s, "gate_mode": "%s"}\n' \
  @p_dt_lo@ @p_dt_hi@ @p_min_pe@ @p_min_layers@ "$(G @p_gate_start_lo@)" "$(G @p_gate_end_hi@)" "$GM" > "$M2FS_OUT/card.json"
cat "$M2FS_OUT/card.json"
( cd "$M2FS_CODE" && PYTHONPATH="$M2FS_CODE/crv:$M2FS_CODE/core" "$M2FS_VENV/bin/python" -m crvfastsim.veto "$SEL" \
  --card "$M2FS_OUT/card.json" --pmin @p_pmin@ --pmax @p_pmax@ --outdir "$M2FS_OUT/veto" ) > "$M2FS_OUT/veto.txt" 2>&1 \
  || { cat "$M2FS_OUT/veto.txt"; exit 6; }
tail -1 "$M2FS_OUT/veto.txt"
if [ -r "$DT" ]; then
  ( cd "$M2FS_CODE" && PYTHONPATH="$M2FS_CODE/crv:$M2FS_CODE/core" "$M2FS_VENV/bin/python" -m crvfastsim.veto.deadtime "$DT" \
    --card "$M2FS_OUT/card.json" --pmin @p_pmin@ --pmax @p_pmax@ --outdir "$M2FS_OUT/deadtime" ) > "$M2FS_OUT/deadtime.txt" 2>&1 \
    || { cat "$M2FS_OUT/deadtime.txt"; exit 7; }
  tail -3 "$M2FS_OUT/deadtime.txt"
fi
"$M2FS_VENV/bin/python" - "$M2FS_OUT" <<'PY'
import json, os, sys
o = sys.argv[1]; j = json.load(open(os.path.join(o, "veto", "veto_stats.json"))); v = j["vetoed"]
m = {"vetoed_frac": v["frac"], "inefficiency": 1.0 - v["frac"], "vetoed_lo": v["lo"], "vetoed_hi": v["hi"],
     "vetoed": v["k"], "selected": j["selected"], "passing_gate": j["passing_gate"]}
dp = os.path.join(o, "deadtime", "deadtime_stats.json")
if os.path.exists(dp):
    d = json.load(open(dp))
    m.update({"deadtime": d["F"]["frac"], "deadtime_err": d["F"]["err"], "deadtime_full": d["S"]["frac"],
              "deadtime_full_lo": d["S"]["lo"], "deadtime_full_hi": d["S"]["hi"], "deadtime_selected": d["selected"]})
else:
    m.update({k: float("nan") for k in ("deadtime", "deadtime_err", "deadtime_full", "deadtime_full_lo",
                                        "deadtime_full_hi", "deadtime_selected")})
json.dump({k: float(x) for k, x in m.items()}, open(os.path.join(o, "metrics.json"), "w"))
PY
"""
TASKS["veto_c4"] = Task(
    params=("selection", "dt_lo", "dt_hi", "min_pe", "min_layers", "gate_start_lo", "gate_end_hi", "gate_mode", "pmin",
            "pmax"),
    metrics=("inefficiency", "vetoed_frac", "vetoed_lo", "vetoed_hi", "vetoed", "selected", "passing_gate",
             "deadtime", "deadtime_err", "deadtime_full", "deadtime_full_lo", "deadtime_full_hi", "deadtime_selected"),
    resources=Resources(cores=2, mem_gb=8, gpus=0, gpu_type="", minutes=15),
    body='@runtime_a@' + _VETO_C4, defaults={"gate_mode": 0})

FNAL_TASKS = {"chain", "regression", "veto_c4"}

# Delegated tasks: a task whose job needs more than a rendered body on some endpoints (inputs streamed into the running
# job) names a factory here; DELEGATES[task](kit) returns a handler with check/submit/status/results/cancel, used when
# its `applies(endpoint)` is true (otherwise the task renders as a plain body, e.g. on EAF).
DELEGATES: Dict[str, Any] = {}

# Beam stage (umbrella beam/, package beamfastsim): task beam_point, stopping-target metrics for one target geometry.
# Registered when the umbrella's beam/ is on PYTHONPATH; FNAL endpoints only (reads the MuBeamCat-derived table in place).
try:
    from beamfastsim import kit_task as _beam_task
except ImportError:
    _beam_task = None
if _beam_task is not None:
    _beam_task.register(TASKS, Task, Resources, FNAL_TASKS, mounted=dict(code_pin=_CODE_PIN))
    if hasattr(_beam_task, "register_delegate"):
        _beam_task.register_delegate(DELEGATES)

TABLE_TASKS = {"response_bench", "v4_response", "chain", "regression"}   # stage Mu2e-internal tables: cleanup record required
DELEGATED_ONLY: set = set()   # tasks whose job body only their endpoint delegate renders (plain render refuses them)
# DELEGATED_ONLY tasks whose Task.body is a real body for an endpoint that mounts FNAL storage (EAF): rendered there,
# refused elsewhere without a delegate
MOUNTED_BODIES: set = set()
for _t in ("ptgt_point", "ptgt_stickman", "ptgt_stickman6d"):   # beam: the UVA delegate, or the mounted body on EAF
    if _t in TASKS:
        DELEGATED_ONLY.add(_t)
        MOUNTED_BODIES.add(_t)

# CRV response tuning (crv package, crvfastsim.kit_task): task crv_response, one point of every chain.KNOBS knob scored
# against the KPP data reference. Registered when crvfastsim is importable: inputs read in place on FNAL endpoints (EAF),
# streamed into the job on Slurm-over-SSH endpoints (UVA; delegate crvfastsim.kit_uva).
try:
    from crvfastsim import kit_task as _crv_task
except ImportError:
    _crv_task = None
if _crv_task is not None:
    _crv_task.register(TASKS, Task, Resources, FNAL_TASKS, TABLE_TASKS, common=_COMMON, tables=_TABLES,
                       delegates=DELEGATES)


# Optional fixed primary-only tracker pipeline; registration does not deploy the endpoint.
try:
    from trkfastsim import kit_task as _tracker_task
except ImportError:
    _tracker_task = None
if _tracker_task is not None:
    _tracker_task.register(TASKS, Task, Resources, FNAL_TASKS)
    _tracker_task.register_delegate(DELEGATES)
    TABLE_TASKS.add("tracker_point")  # scratch EventNtuple cleanup is mandatory

# Task plugins (endpoints.plugins): tasks from packages outside mu2efastsim, found through the entry-point group
# mu2efastsim.kit_tasks. crv_design (W9: CRV module design points, one CPU job per point, Run 2 lookup tables fetched
# per job into tmpfs) is one, from mu2e-crv-design (crvdesign.kit.task): a Slurm delegate (code snapshots, sample
# fingerprint) or the mounted body on EAF (shared checkouts pinned by _CODE_PIN, sample sha256 pinned in the task).
_PLUGIN_SETS = {"tables": TABLE_TASKS, "delegated_only": DELEGATED_ONLY, "mounted_body": MOUNTED_BODIES}
for _plugin in plugins.modules():
    _plugin.register(TASKS, Task, Resources, delegates=DELEGATES, mounted=dict(code_pin=_CODE_PIN, tables=_TABLES))
    for _task, _flags in getattr(_plugin, "KIT_FLAGS", {}).items():
        for _flag in _flags:
            _PLUGIN_SETS[_flag].add(_task)


class FastsimKit(_kit.Kit):
    """The Mu2e evaluator kit: hependpoints.kit.Kit with the fast-chain task tables, the chain_point fan-out, the
    endpoint delegates, the beam-target geometry handoff and the Mu2e refusals."""
    label = "fastsimkit"
    poll_ms = POLL_MS
    resources_type = Resources
    handoff = geometry_artifacts.HANDOFF
    handoff_placeholder = "@geometry_setup@"
    handoff_suffix = 'GEOM="$M2FS_GEOMETRY"\n'
    placeholders = ("@p_", "@sif@", "@tables@", "@metrics_py@", "@runtime_", "@fnal_data@")
    target_fields = ("host", "account", "partition", "workdir", "fnal_data")

    def __init__(self, endpoint=None, state_dir: str | Path | None = None, sif: str | None = None):
        self._sif = sif
        self._cp = None
        super().__init__(endpoint, state_dir or os.environ.get("FASTSIMKIT_STATE_DIR", "~/.mu2efastsim/kit"))

    @property
    def tasks(self):
        return TASKS

    @property
    def delegates(self):
        return DELEGATES

    def make_endpoint(self, root):
        name = os.environ.get("FASTSIMKIT_ENDPOINT", "uva")
        kw = {}
        gpu_type = os.environ.get("FASTSIMKIT_GPU_TYPE")
        if gpu_type and name in ("uva", "slurm_ssh"):     # auto (default), none (each task's own card), or a type name
            kw["gpu_type"] = None if gpu_type == "none" else gpu_type
        return get(name, state_dir=root / "jobs",
                   max_su_per_job=float(os.environ.get("FASTSIMKIT_MAX_SU_PER_JOB", "500")), **kw)

    @property
    def chain_point(self):
        """The fan-out task (chainpoint.py): one point = N one-GPU jobs with inputs streamed in; built on first use."""
        if self._cp is None:
            from .chainpoint import ChainPoint
            self._cp = ChainPoint(self)
        return self._cp

    def _is_cp(self, params=None, handle=None) -> bool:
        if params is not None:
            return params.get("task") == "chain_point"
        return self._task_of(handle) == "chain_point"

    def _admit_params(self, params):
        if self._is_cp(params):
            handler = self.chain_point
            from .chainpoint import validate
            return {"task": "chain_point", **validate(params)}, handler
        return super()._admit_params(params)

    def _handler(self, handle):
        if self._is_cp(handle=handle):
            return self.chain_point
        return self._delegate(handle=handle)

    def schema(self, task, names):
        return schema(task, names)

    def validate_parameters(self, task, params, names, defaults):
        return validate_parameters(task, params, names, defaults)

    @property
    def sif(self) -> str:
        """The project image: the constructor argument, $FASTSIMKIT_SIF or <FASTSIMKIT_SCRATCH>/mu2efastsim.sif."""
        return self._sif or site.setting("FASTSIMKIT_SIF") or site.scratch() + "/mu2efastsim.sif"

    @sif.setter
    def sif(self, value):
        self._sif = value

    def render(self, params: Dict[str, Any], geometry=None) -> Tuple[str, Resources]:
        """The library's render, under the ``geometry=`` keyword that Mu2e callers pass (the library names it
        ``handoff``)."""
        return super().render(params, geometry)

    def refuse_render(self, params):
        fnal = getattr(self.ep, "fnal_data", None)
        if params["task"] in DELEGATED_ONLY and not (fnal and params["task"] in MOUNTED_BODIES):
            raise ValueError(f"fastsimkit: task {params['task']!r} runs only through its endpoint delegate"
                             + (" or on an endpoint that mounts FNAL storage (eaf)" if params["task"] in MOUNTED_BODIES
                                else "") + f"; {getattr(self.ep, 'name', '?')!r} has none")
        if any(params.get(k, 1.0) != 1.0 for k in ("ds_bscale", "tsd_bscale")):
            raise ValueError(f"fastsimkit: {params['task']}: field-map scales (ds_bscale, tsd_bscale) run on the "
                             f"streaming route (UVA) only; {getattr(self.ep, 'name', '?')!r} renders none")
        if params["task"] in FNAL_TASKS and not fnal:
            raise ValueError(f"fastsimkit: task {params['task']!r} reads Mu2e-internal inputs in place and needs an "
                             f"endpoint that mounts FNAL storage (eaf); {getattr(self.ep, 'name', '?')!r} does not")

    def template(self, task, params):
        rt = self.ep.runtime() if hasattr(self.ep, "runtime") else APPTAINER_RUNTIME
        return task.body.replace("@runtime_a@", rt["a"]).replace("@runtime_t@", rt["t"])

    def substitutions(self, task, params, body):
        fnal = getattr(self.ep, "fnal_data", None)
        subs = {**({"sif": shlex.quote(self.sif)} if "@sif@" in body else {}),
                **super().substitutions(task, params, body)}
        if fnal:
            subs["fnal_data"] = shlex.quote(fnal)
        return subs

    def capabilities(self, task, params):
        from . import chainpoint
        return capabilities.resolve(task, params, self.ep, TASKS, chainpoint)

    def require_metrics(self, requested, cap):
        return capabilities.require_metrics(requested, cap)

    def contract_results(self, metrics, requested, cap):
        return capabilities.contract_results(metrics, requested, cap)

    def check_output(self, handle, out):
        if self._task_of(handle) in TABLE_TASKS and not (out / "cleanup.txt").exists():
            raise ValueError(f"fastsimkit: {handle!r} staged Mu2e-internal tables but wrote no cleanup record")

    def check_metrics(self, handle, metrics, out):
        if self._task_of(handle) == "tracker_point":
            _tracker_task.validate_metrics(metrics)
            if not (out / "provenance.json").is_file():
                raise ValueError("fastsimkit: tracker_point wrote no provenance.json")

    @staticmethod
    def describe() -> Dict[str, Any]:
        from . import chainpoint
        params = sorted({"task", *[p for t in TASKS.values() for p in t.params], *chainpoint.PARAMS})
        metrics = sorted({m for t in TASKS.values() for m in t.metrics} | set(chainpoint.METRICS))
        tasks = {}
        for name, task in TASKS.items():
            routes = ["eaf"] if name in FNAL_TASKS else ["eaf", "uva"]
            if name in DELEGATES:
                routes = ["eaf", "uva", *getattr(DELEGATES[name], "routes", ())]
            if name in DELEGATED_ONLY:     # its delegate's routes, plus eaf only where a mounted body exists
                routes = [*getattr(DELEGATES.get(name), "routes", ("uva",))] + (["eaf"] if name in MOUNTED_BODIES else [])
            tasks[name] = {"params": {k: v.describe() for k, v in schema(name, task.params).items()},
                           "defaults": dict(task.defaults), "required": sorted(set(task.params) - set(task.defaults)),
                           "endpoints": routes, "file_kinds": [], "inputs_supported": False,
                           "validation_scope": "admission only; not physics certification"}
        chain_roles = {"shards": "execution", "files_per_job": "fidelity", "shard_offset": "fidelity",
                       "max_events": "fidelity", "seed": "stochastic_stream", "wall_minutes": "execution",
                       "gen_set": "scenario", "run_config": "scenario", "chain_flags": "numerical",
                       "tier1b": "scenario", "gen_events": "fidelity"}
        tasks["chain_point"] = {
            "params": {k: {"type": "integer", "minimum": lo, "maximum": hi,
                           "unit": "min" if k == "wall_minutes" else "1", "role": chain_roles[k]}
                       for k, (lo, hi) in chainpoint.LIMITS.items()},
            "defaults": dict(chainpoint.OPTIONAL),
            "required": sorted(set(chainpoint.PARAMS) - set(chainpoint.OPTIONAL)),
            "endpoints": ["uva"], "file_kinds": [], "inputs_supported": False,
            "validation_scope": "admission only; not physics certification"}
        for name, extra in capabilities.describe_tasks(TASKS, chainpoint).items():
            tasks[name].update(extra)
            if name in geometry_artifacts.GEOMETRY_TASKS:
                tasks[name].update(inputs_supported=True, geometry_contract={
                    "format": geometry_artifacts.FORMAT, "schema_version": 1,
                    "base_include": geometry_artifacts.BASE, "max_bytes": geometry_artifacts.MAX_BYTES,
                    "geom_parameter": "required without FileRef; mutually exclusive with FileRef"})
        metrics = sorted(set(metrics) | {m for spec in tasks.values() for m in spec["metrics"]})
        return {"params": params, "metrics": metrics, "accepts_lists": False,
                "parameter_schema_version": 1, "capabilities_schema_version": 1,
                "requested_metrics_supported": True, "tasks": tasks}


def make_server(kit: FastsimKit):
    """The kit as an MCP server (hependpoints.kit.make_server; needs the optional mcp package)."""
    return _kit.make_server(kit, name="fastsimkit", version=VERSION)


def main() -> int:
    make_server(FastsimKit()).run("stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
