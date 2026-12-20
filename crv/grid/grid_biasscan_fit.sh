#!/bin/bash
# Grid worker of the bias-scan fits (objective.biasscan_fit): stage 1 over every reduced shard in INDIR (one dtype per
# job, DTYPE float32|float64), then stage 2 with the run biases fitted, gauged on NOMINAL (CSV run,bias_dac).
# Image and code from dCache (sha256-checked), run with the cvmfs apptainer nested in the jobsub container (sandbox
# fallback where the worker has no /dev/fuse), as the fastsim FermiGrid route. Outputs to OUTDIR:
#   stage1_<DTYPE>.npz, stage2free_<DTYPE>.json, logs/fit_<DTYPE>_<job>.tgz.
set -o pipefail
: "${OUTDIR:?}" "${INDIR:?}" "${IMAGE_PNFS:?}" "${IMAGE_SHA:?}" "${CODE_PNFS:?}" "${CODE_SHA:?}" "${NOMINAL_PNFS:?}"
: "${NOMINAL_SHA:?}" "${DTYPE:?}"
echo "host $(hostname) job ${JOBSUBJOBID:-none} DTYPE=$DTYPE $(date -u +%FT%TZ)"
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh >/dev/null 2>&1
setup ifdhc >/dev/null 2>&1 || true
which ifdh >/dev/null 2>&1 || { echo "no ifdh"; exit 2; }
W=${_CONDOR_SCRATCH_DIR:-$PWD}/bsfit; mkdir -p "$W/in" "$W/code" "$W/out" && cd "$W" || exit 3
APPT=/cvmfs/oasis.opensciencegrid.org/mis/apptainer/current/bin/apptainer
[ -x "$APPT" ] || { echo "no apptainer at $APPT"; exit 2; }
finish() {
  rc=$?; echo "rc $rc $(date -u +%FT%TZ)" >> out/rc.txt
  tar -czf "logs_fit_$DTYPE.tgz" -C out --exclude='*.npz' . 2>/dev/null
  ifdh cp "logs_fit_$DTYPE.tgz" "$OUTDIR/logs/fit_${DTYPE}_${JOBSUBJOBID:-$$}.tgz" >/dev/null 2>&1 || echo "log copy-out failed"
  rm -rf "$W/in" "$W/code" "$W/img" "$W/img.sif" "$W/apptmp"; exit $rc; }
trap finish EXIT
t0=$SECONDS
ifdh cp "$IMAGE_PNFS" img.sif >/dev/null || { echo "image copy failed"; exit 3; }
ifdh cp "$CODE_PNFS" code.tgz >/dev/null || { echo "code copy failed"; exit 3; }
ifdh cp "$NOMINAL_PNFS" in/nominal.csv >/dev/null || { echo "nominal copy failed"; exit 3; }
printf '%s  img.sif\n%s  code.tgz\n%s  in/nominal.csv\n' "$IMAGE_SHA" "$CODE_SHA" "$NOMINAL_SHA" | sha256sum -c - \
  || { echo "staged file differs from its pin"; exit 5; }
n=0
for f in $(ifdh ls "$INDIR" | grep '/red_[0-9].*\.npz$'); do
  ifdh cp "$f" "in/$(basename "$f")" >/dev/null || { echo "copy failed: $f"; exit 6; }; n=$((n + 1))
done
echo "$n reduced shards"; [ "$n" -gt 0 ] || exit 6
tar -xzf code.tgz -C code && rm -f code.tgz || { echo "unpack failed"; exit 3; }
CHECK="import jax, hepsimlib.fit.batched; print('nested apptainer ok', jax.__version__)"
IMG="$W/img.sif"; MODE_IMG=sif
if ! "$APPT" exec --cleanenv "$IMG" python3 -c "import jax"; then
  echo "SIF mount failed: building a sandbox"
  export APPTAINER_TMPDIR="$W/apptmp"; mkdir -p "$APPTAINER_TMPDIR"
  "$APPT" build --sandbox "$W/img" "$IMG" > out/sandbox.log 2>&1 || { tail -5 out/sandbox.log; exit 4; }
  rm -f "$IMG"; rm -rf "$APPTAINER_TMPDIR"; IMG="$W/img"; MODE_IMG=sandbox
fi
C=$W/code
ENVS="PYTHONPATH=$C/mu2e-fastsim/crv:$C/mu2e-fastsim/core:$C/hep-simlib:$C/scint-fibre-fastsim:$C/hep-simkernels:$C/hep-simbench"
ENVS="$ENVS,PYTHONDONTWRITEBYTECODE=1,JAX_PLATFORMS=cpu,MPLCONFIGDIR=/tmp,OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1"
ENVS="$ENVS,MKL_NUM_THREADS=1,XLA_PYTHON_CLIENT_PREALLOCATE=false"
B=("$APPT" exec --cleanenv --env "$ENVS" --env "XLA_FLAGS=--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
   -B /cvmfs -B "$W" --pwd "$W" "$IMG")
"${B[@]}" python3 -c "$CHECK" || { echo "image check failed"; exit 4; }
echo "{\"stage_in_s\": $((SECONDS - t0)), \"image_mode\": \"$MODE_IMG\", \"shards\": $n}" | tee out/grid.json
TV=(); [ -x /usr/bin/time ] && TV=(/usr/bin/time -v -o "out/time_stage1.txt")
M=crvfastsim.objective.biasscan_fit
"${TV[@]}" "${B[@]}" python3 -m $M stage1 "out/stage1_$DTYPE.npz" in/red_*.npz --dtype "$DTYPE" 2>&1 | tee out/stage1.log
[ "${PIPESTATUS[0]}" -eq 0 ] && [ -s "out/stage1_$DTYPE.npz" ] || exit 7
"${B[@]}" python3 -m $M stage2free "out/stage2free_$DTYPE.json" "out/stage1_$DTYPE.npz" --nominal in/nominal.csv --all-fitted --chi2-max 1e9 \
  2>&1 | tee out/stage2.log
ifdh cp "out/stage1_$DTYPE.npz" "$OUTDIR/stage1_$DTYPE.npz" || { echo "copy-out failed"; exit 8; }
[ -s "out/stage2free_$DTYPE.json" ] && ifdh cp "out/stage2free_$DTYPE.json" "$OUTDIR/stage2free_$DTYPE.json"
grep -hE "Maximum resident|Elapsed \(wall" out/time_*.txt 2>/dev/null
echo "done $(date -u +%FT%TZ)"
