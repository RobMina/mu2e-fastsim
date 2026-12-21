#!/bin/bash
# Grid worker of the CRV SiPM bias scan: one job = one shard (a range of events of one lowth_crv raw file).
#   line SHARD0+PROCESS+1 of the shard list: <shard id> <xrootd url> <events to skip> <events>
# Runs biasscan_dump.fcl (Musings DataJob 1.15.0 from CVMFS) on the shard, streaming the raw file with xrootd, then
# the reducer (crvfastsim/objective/biasscan.py, Mu2e pyenv ana) on the ntuple. Copies to OUTDIR:
#   red_<id>.npz (per-channel spectra), calib_<id>.txt (the stock CrvCalibration table of the shard),
#   nts_<id>.root (only with KEEP_NTUPLE=1) and logs/logs_<id>_<job>.tgz (always).
# The shard list and the code tarball (biasscan.py + biasscan_dump.fcl) come from dCache, sha256-checked. Skips a shard
# whose red_<id>.npz exists. No timeout around the payload: --expected-lifetime and +FERMIHTC_AutoRelease own it.
set -o pipefail
: "${OUTDIR:?}" "${SHARDS_PNFS:?}" "${SHARDS_SHA:?}" "${CODE_PNFS:?}" "${CODE_SHA:?}" "${PROCESS:?}"
SHARD0=${SHARD0:-0}; RELEASE=${RELEASE:-DataJob 1.15.0}
echo "host $(hostname) job ${JOBSUBJOBID:-none} PROCESS=$PROCESS SHARD0=$SHARD0 $(date -u +%FT%TZ)"
W=${_CONDOR_SCRATCH_DIR:-$PWD}/bs; mkdir -p "$W/out" && cd "$W" || exit 3
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh >/dev/null 2>&1
setup ifdhc >/dev/null 2>&1 || true
which ifdh >/dev/null 2>&1 || { echo "no ifdh"; exit 2; }
grep -m1 "model name" /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//' | tee out/cpu.txt
ifdh cp "$SHARDS_PNFS" shards.txt >/dev/null || { echo "shard list copy failed"; exit 3; }
ifdh cp "$CODE_PNFS" code.tgz >/dev/null || { echo "code copy failed"; exit 3; }
printf '%s  shards.txt\n%s  code.tgz\n' "$SHARDS_SHA" "$CODE_SHA" | sha256sum -c - || { echo "staged file differs from its pin"; exit 5; }
mkdir -p code && tar -xzf code.tgz -C code || { echo "unpack failed"; exit 3; }
read -r ID URL SKIP NEV < <(grep -v '^#' shards.txt | sed -n "$((SHARD0 + PROCESS + 1))p")
[ -n "$NEV" ] || { echo "no shard line $((SHARD0 + PROCESS + 1))"; exit 4; }
echo "shard $ID: $URL skip $SKIP events $NEV"
if ifdh ls "$OUTDIR/red_$ID.npz" >/dev/null 2>&1; then echo "SKIP: red_$ID.npz exists"; exit 0; fi
finish() {  # logs to dCache on any exit
  rc=$?; echo "rc $rc $(date -u +%FT%TZ)" >> out/rc.txt
  tar -czf "logs_$ID.tgz" -C out . 2>/dev/null
  ifdh cp "logs_$ID.tgz" "$OUTDIR/logs/logs_${ID}_${JOBSUBJOBID:-$$}.tgz" >/dev/null 2>&1 || echo "log copy-out failed"
  rm -f nts.biasscan.root; exit $rc; }
trap finish EXIT
TVD=(); TVR=(); [ -x /usr/bin/time ] && { TVD=(/usr/bin/time -v -o out/time_dump.txt); TVR=(/usr/bin/time -v -o out/time_reduce.txt); }

t0=$SECONDS
(
  # shellcheck disable=SC2086
  muse setup $RELEASE >/dev/null 2>&1 || { echo "muse setup $RELEASE failed"; exit 2; }
  export FHICL_FILE_PATH="$W/code:$FHICL_FILE_PATH"
  # the unpacker prints a full raw-buffer hex dump (~70 kB) per corrupt event on stdout: lines cut to 300 characters
  "${TVD[@]}" mu2e -c biasscan_dump.fcl -s "$URL" --nskip "$SKIP" -n "$NEV" 2>&1 | cut -c1-300 > out/dump.log
  exit "${PIPESTATUS[0]}"
) ; rc=$?
t_dump=$((SECONDS - t0)); echo "dump rc $rc seconds $t_dump"
grep -E "TrigReport Events total|TimeReport CPU" out/dump.log
[ "$rc" -eq 0 ] && [ -s nts.biasscan.root ] || { tail -40 out/dump.log; exit 6; }
ls -l nts.biasscan.root calibration.txt

t1=$SECONDS
(
  pyenv ana >/dev/null 2>&1 || { echo "pyenv ana failed"; exit 2; }
  META="{\"shard\": \"$ID\", \"url\": \"$URL\", \"skip\": $SKIP, \"nevents_requested\": $NEV, \"job\": \"${JOBSUBJOBID:-}\"}"
  "${TVR[@]}" python3 code/biasscan.py reduce nts.biasscan.root "out/red_$ID.npz" --meta "$META"
) 2>&1 | tee out/reduce.log; rc=${PIPESTATUS[0]}
t_red=$((SECONDS - t1)); echo "reduce rc $rc seconds $t_red"
[ "$rc" -eq 0 ] && [ -s "out/red_$ID.npz" ] || exit 7       # includes the reducer's exit 3 on out-of-range channels
echo "{\"dump_s\": $t_dump, \"reduce_s\": $t_red, \"events\": $NEV}" | tee out/grid.json

cp calibration.txt "out/calib_$ID.txt" 2>/dev/null || echo "no calibration table"
# copy under a temporary name and rename, so an interrupted copy never leaves a truncated red_<id>.npz that the
# skip-if-exists check would then keep
ifdh rm "$OUTDIR/tmp_red_$ID.npz" >/dev/null 2>&1
ifdh cp "out/red_$ID.npz" "$OUTDIR/tmp_red_$ID.npz" || { echo "copy-out failed"; exit 8; }
ifdh mv "$OUTDIR/tmp_red_$ID.npz" "$OUTDIR/red_$ID.npz" || { echo "rename after copy-out failed"; exit 8; }
[ -s "out/calib_$ID.txt" ] && { ifdh cp "out/calib_$ID.txt" "$OUTDIR/calib_$ID.txt" || echo "calib copy-out failed"; }
if [ "${KEEP_NTUPLE:-0}" = 1 ]; then ifdh cp nts.biasscan.root "$OUTDIR/nts_$ID.root" || echo "ntuple copy-out failed"; fi
rm -f "out/red_$ID.npz"
grep -hE "Maximum resident|Elapsed \(wall" out/time_*.txt 2>/dev/null
echo "done $(date -u +%FT%TZ)"
