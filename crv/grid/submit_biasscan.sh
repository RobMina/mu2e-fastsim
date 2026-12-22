#!/bin/bash
# CRV SiPM bias scan on FermiGrid (worker grid_biasscan.sh). Run from a data-area directory on the submit host with
# site.env sourced (CRVFS_PNFS, CRVFS_DCACHE) and a valid grid token.
#   submit_biasscan.sh manifest                    metacat: did, run, events of every file of biasscan_runs.txt; stops
#                                                  when a file is only on tape (prestage first, or ALLOW_NEARLINE=1)
#   submit_biasscan.sh test|campaign               dry run: shard list, staged paths, the exact jobsub_submit command
#   submit_biasscan.sh test|campaign --submit      stage what is missing (ifdh cp, read back), then submit
#   submit_biasscan.sh fit [--submit]               two fit jobs (float64, float32) over the campaign outputs; needs
#       FASTSIM_CPU_SIF (image), FIT_CODE (tgz of mu2e-fastsim core+crv, hep-simlib and the fastsim deps, as the
#       FermiGrid route ships them) and NOMINAL (CSV run,bias_dac: the step list that fixes the bias gauge)
#       FIT_LIFE (default 2h) is a hard lifetime per fit job: no auto-release, so the job count x FIT_LIFE bounds the cost
#       FIT_NGROUPS (default 1) splits stage 1 by run into that many jobs per dtype; FIT_TEST_RUNS="r1 r2" submits one
#       group of those runs; FIT_DTYPES (default "float64 float32"); FIT_ARGS extra stage-1 options (e.g. --no-tail)
# test = the first TEST_EVENTS events of each TEST_RUNS file (ntuples kept); campaign = every file of the manifest in
# shards of SHARD_EVENTS events (one job per shard). Outputs in $CRVFS_PNFS/biasscan_<TAG>/: red_*.npz, calib_*.txt,
# logs/; merge with `python biasscan.py merge`.
set -o pipefail
STEP=${1:?manifest|test|campaign}; GO=${2:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); CRV=$(cd "$HERE/.." && pwd)
TAG=${TAG:-v1}; SHARD_EVENTS=${SHARD_EVENTS:-60000}; TEST_EVENTS=${TEST_EVENTS:-20000}
TEST_RUNS=${TEST_RUNS:-"124291 124685"}; RUNS=${RUNS:-$HERE/biasscan_runs.txt}
DATASET=mu2e:raw.mu2e.lowth_crv.kpp_crv.art
MEM=${MEM:-2500MB}; DISK=${DISK:-6GB}; LIFE=${LIFE:-3h}
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh >/dev/null 2>&1 || true
muse setup ops >/dev/null 2>&1 || true
set -u   # after the Mu2e setup, which does not survive set -u
PNFS=${CRVFS_PNFS:?source site.env}/biasscan_$TAG; DCACHE=${CRVFS_DCACHE:?source site.env}
STAGE=$PNFS/stage; OUTDIR=$PNFS/out; TOKEN_DIR=${PNFS#"$DCACHE"}
MANIFEST=$PWD/biasscan_manifest_$TAG.txt

if [ "$STEP" = manifest ]; then
  runs=$(grep -v '^#' "$RUNS" | awk 'NF {print $1}' | sort -u | tr '\n' ' ')
  metacat query -j -m rs.first_run,rse.nevent "files from $DATASET" > manifest.json || { echo "metacat query failed"; exit 1; }
  python3 - "$runs" manifest.json > "$MANIFEST.tmp" <<'EOF' || exit 1
import json, sys
want = set(int(r) for r in sys.argv[1].split())
rows = []
for f in json.load(open(sys.argv[2])):
    m = f["metadata"]
    if m["rs.first_run"] in want:
        rows.append((m["rs.first_run"], f["namespace"] + ":" + f["name"], m["rse.nevent"]))
missing = want - {r[0] for r in rows}
if missing:
    sys.stderr.write(f"no file for runs {sorted(missing)}\n")
for run, did, nev in sorted(rows):
    print(did, run, nev)
EOF
  awk '{print $1}' "$MANIFEST.tmp" | mdh print-url -s root -l tape - > urls.tmp || { echo "mdh print-url failed"; exit 1; }
  paste -d' ' "$MANIFEST.tmp" urls.tmp > "$MANIFEST" && rm -f "$MANIFEST.tmp" urls.tmp manifest.json
  awk '{n++; e+=$3} END {print n " files, " e " events"}' "$MANIFEST"
  # the workers stream the tape-backed files with xrootd: a file that is only on tape (NEARLINE) blocks every shard
  # on a recall and overruns the lifetime, so refuse such a manifest unless ALLOW_NEARLINE=1 (prestage first:
  # mdh prestage-files -v $DATASET, or per file)
  mdh query-dcache -o -v "$DATASET" > dcache.tmp || { echo "mdh query-dcache failed"; exit 1; }
  awk 'NR == FNR {d = $1; sub(/^[^:]*:/, "", d); want[d] = 1; next}
       /NEARLINE/ && !/ONLINE/ {for (i = 1; i <= NF; i++) {f = $i; sub(/^[^:]*:/, "", f); if (f in want) print f}}' \
      "$MANIFEST" dcache.tmp | sort -u > nearline.txt
  rm -f dcache.tmp
  if [ -s nearline.txt ]; then
    echo "$(wc -l < nearline.txt) manifest files are only on tape (list: $PWD/nearline.txt)"
    if [ "${ALLOW_NEARLINE:-0}" != 1 ]; then rm -f "$MANIFEST"; echo "STOP: prestage them (or ALLOW_NEARLINE=1)"; exit 1; fi
  else
    echo "every manifest file is online"; rm -f nearline.txt
  fi
  echo "manifest: $MANIFEST"
  exit 0
fi

stage() {  # stage <key> <file>: content-addressed copy to dCache (read back); sets SHA[key], PN[key]
  local k=$1 f=$2 have=no
  SHA[$k]=$(sha256sum "$f" | cut -d' ' -f1); PN[$k]=$STAGE/$k/${SHA[$k]:0:16}/$(basename "$f")
  ifdh ls "${PN[$k]}" >/dev/null 2>&1 && have=yes
  printf '%-7s %s  %s  staged=%s\n' "$k" "${SHA[$k]:0:16}" "${PN[$k]}" "$have"
  if [ "$have" = no ] && [ "$GO" = --submit ]; then
    ifdh mkdir_p "$(dirname "${PN[$k]}")" >/dev/null 2>&1
    ifdh cp "$f" "${PN[$k]}" || { echo "STOP: staging $k failed"; exit 1; }
    ifdh cp "${PN[$k]}" readback.tmp && echo "${SHA[$k]}  readback.tmp" | sha256sum -c - >/dev/null \
      || { rm -f readback.tmp; echo "STOP: staged $k does not read back"; exit 1; }
    rm -f readback.tmp; echo "  staged and verified"
  fi
}
if [ "$STEP" = fit ]; then
  declare -A SHA PN
  stage image "${FASTSIM_CPU_SIF:?set FASTSIM_CPU_SIF}"; stage fitcode "${FIT_CODE:?set FIT_CODE}"
  stage nominal "${NOMINAL:?set NOMINAL}"
  CMD=(jobsub_submit -N 1 -G mu2e --role=Analysis --resource-provides=usage_model=DEDICATED,OPPORTUNISTIC
       --cpu=1 --memory="${FIT_MEM:-8000MB}" --disk=8GB --expected-lifetime="${FIT_LIFE:-2h}"
       --need-storage-modify="$TOKEN_DIR" -e OUTDIR="$OUTDIR" -e INDIR="$OUTDIR"
       -e IMAGE_PNFS="${PN[image]}" -e IMAGE_SHA="${SHA[image]}" -e CODE_PNFS="${PN[fitcode]}" -e CODE_SHA="${SHA[fitcode]}"
       -e NOMINAL_PNFS="${PN[nominal]}" -e NOMINAL_SHA="${SHA[nominal]}")
  # FIT_NGROUPS > 1 splits stage 1 by run (round-robin over the run list, so every group spans the scan) into one
  # job per group and dtype; FIT_TEST_RUNS (space-separated) instead submits one group of just those runs.
  NG=${FIT_NGROUPS:-1}; GROUPS_SPEC=""
  if [ -n "${FIT_TEST_RUNS:-}" ]; then
    NG=1; GROUPS_SPEC=$(echo "$FIT_TEST_RUNS" | tr ' ' ',')
  elif [ "$NG" -gt 1 ]; then
    GROUPS_SPEC=$(grep -E '^[0-9]' "$RUNS" | awk -v n="$NG" '{g[(NR-1)%n]=g[(NR-1)%n] (g[(NR-1)%n]==""?"":",") $1}
      END{for(i=0;i<n;i++) printf "%s%s", (i?":":""), g[i]}')
  fi
  GENV=(); [ -n "$GROUPS_SPEC" ] && GENV=(-e FIT_GROUPS="$GROUPS_SPEC")
  [ -n "${FIT_ARGS:-}" ] && GENV+=(-e FIT_ARGS="$FIT_ARGS")
  echo "fit: $NG group(s) x dtypes ${FIT_DTYPES:-float64 float32}, lifetime ${FIT_LIFE:-2h} each${GROUPS_SPEC:+, groups $GROUPS_SPEC}"
  for dt in ${FIT_DTYPES:-float64 float32}; do
    J=("${CMD[@]}"); J[2]=$NG                                   # -N <groups>
    printf '%q ' "${J[@]}" "${GENV[@]}" -e DTYPE=$dt "file://$HERE/grid_biasscan_fit.sh"; echo
    [ "$GO" = --submit ] && "${J[@]}" "${GENV[@]}" -e DTYPE=$dt "file://$HERE/grid_biasscan_fit.sh" 2>&1 \
      | tee -a "$PWD/submit_biasscan_${TAG}_fit.log"
  done
  [ "$GO" = --submit ] || echo "(dry run: nothing staged or submitted)"
  exit 0
fi
[ -s "$MANIFEST" ] || { echo "no manifest: run '$0 manifest' first"; exit 1; }
SHARDS=$PWD/biasscan_shards_${TAG}_$STEP.txt
case $STEP in
  test)
    : > "$SHARDS"
    for r in $TEST_RUNS; do
      awk -v r="$r" -v n="$TEST_EVENTS" '$2 == r {split($1, a, "."); s=a[5]; m=($3 < n ? $3 : n); print "test_" s, $4, 0, m}' \
        "$MANIFEST" >> "$SHARDS"
    done
    EXTRA=(-e KEEP_NTUPLE=1) ;;
  campaign)
    awk -v se="$SHARD_EVENTS" '{split($1, a, "."); s=a[5]; for (k = 0; k * se < $3; k++) {
      m = $3 - k * se; if (m > se) m = se; printf "%s_%03d %s %d %d\n", s, k, $4, k * se, m } }' "$MANIFEST" > "$SHARDS"
    EXTRA=() ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
NJOBS=$(grep -vc '^#' "$SHARDS"); NEV=$(awk '{e+=$4} END {print e}' "$SHARDS")
echo "$STEP: $NJOBS shards, $NEV events ($SHARDS)"

T=$(mktemp -d "$PWD/code.XXXX"); cp "$CRV/crvfastsim/objective/biasscan.py" "$HERE/fcl/biasscan_dump.fcl" "$T/"
CODE=$PWD/biasscan_code_$TAG.tgz
tar --sort=name --mtime=2026-12-19 --owner=0 --group=0 -czf "$CODE" -C "$T" . && rm -rf "$T"
declare -A SRC=([code]=$CODE [shards]=$SHARDS) SHA PN
for k in code shards; do
  SHA[$k]=$(sha256sum "${SRC[$k]}" | cut -d' ' -f1)
  PN[$k]=$STAGE/$k/${SHA[$k]:0:16}/$(basename "${SRC[$k]}")
  have=no; ifdh ls "${PN[$k]}" >/dev/null 2>&1 && have=yes
  printf '%-7s %s  %s  staged=%s\n' "$k" "${SHA[$k]:0:16}" "${PN[$k]}" "$have"
  if [ "$have" = no ] && [ "$GO" = --submit ]; then
    ifdh mkdir_p "$(dirname "${PN[$k]}")" >/dev/null 2>&1
    ifdh cp "${SRC[$k]}" "${PN[$k]}" || { echo "STOP: staging $k failed"; exit 1; }
    ifdh cp "${PN[$k]}" readback.tmp && echo "${SHA[$k]}  readback.tmp" | sha256sum -c - >/dev/null \
      || { rm -f readback.tmp; echo "STOP: staged $k does not read back"; exit 1; }
    rm -f readback.tmp; echo "  staged and verified"
  fi
done
[ "$GO" = --submit ] && { ifdh mkdir_p "$OUTDIR/logs" >/dev/null 2>&1 || true; }

CMD=(jobsub_submit -N "$NJOBS" -G mu2e --role=Analysis --resource-provides=usage_model=DEDICATED,OPPORTUNISTIC
     --lines='+FERMIHTC_AutoRelease=True' --cpu=1 --memory="$MEM" --disk="$DISK" --expected-lifetime="$LIFE"
     --need-storage-modify="$TOKEN_DIR"
     -e OUTDIR="$OUTDIR" -e SHARDS_PNFS="${PN[shards]}" -e SHARDS_SHA="${SHA[shards]}"
     -e CODE_PNFS="${PN[code]}" -e CODE_SHA="${SHA[code]}" -e SHARD0=0 "${EXTRA[@]}" "file://$HERE/grid_biasscan.sh")
printf '%q ' "${CMD[@]}"; echo
if [ "$GO" = --submit ]; then
  "${CMD[@]}" 2>&1 | tee -a "$PWD/submit_biasscan_${TAG}_$STEP.log"
else
  echo "(dry run: nothing staged or submitted)"
fi
