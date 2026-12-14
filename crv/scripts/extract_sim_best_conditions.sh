#!/bin/bash
# The fast chain's CRV conditions CSVs (--calib / --deviation) for a Sim_best version at one run, made the way the
# Sim_best v1_5 run-1400 pair was: CRVPhoton from the database (dbTool, the table's own CSV) and the calib CSV from the
# crvdump/calib tree of a one-event stock job (CRVCalib, CRVStatus and CRVOrdinal as the job resolves them; the
# database CSV of CRVSiPM cannot be parsed). One GPVM core, a few minutes.
# usage: extract_sim_best_conditions.sh OUTDIR VERSION [REF_VERSION]
#   writes OUTDIR/{print_run_<V>.txt, crvphoton_sim_best_<V>_run<RUN>.csv, crvcalib_sim_best_<V>_run<RUN>.csv,
#   calibdump_<V>.root, *.log} for VERSION and REF_VERSION; with REF_DIR also the closure of REF_VERSION against the
#   CSVs already in REF_DIR, and diff_<VERSION>_vs_<REF_VERSION>_{calib,photon}.json.
# env: CRVVAL_AREA (built area with CrvFastSim), CRVFS_CODE/CRVFS_PNFS/CRVFS_OWNER (site.env), RUNSUB (1400:101),
#      DTS (input of the one-event job; default the first g4ref_v1 dts shard), REF_DIR (dir with the reference CSVs).
# Exits 4 if VERSION has no IOV for a table the job needs (the art job fails at the database lookup), 5 if a dbTool
# listing or the CSV / diff / closure step failed (including a DTS from another run than RUN: the CSVs are named for RUN).
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh >/dev/null 2>&1 || true
AREA=${CRVVAL_AREA:?set CRVVAL_AREA to your built validation area}
cd "$AREA" && muse setup >/dev/null 2>&1 || true
set -u
[ "$MUSE_WORK_DIR" = "$AREA" ] || { echo "wrong MUSE_WORK_DIR=$MUSE_WORK_DIR"; exit 2; }
OUT=${1:?outdir}; V=${2:?version}; REF=${3:-}
RUNSUB=${RUNSUB:-1400:101}; RUN=${RUNSUB%%:*}
DTS=${DTS:-${CRVFS_PNFS:?source site.env}/g4ref_v1/dts.${CRVFS_OWNER:?source site.env}.CosmicCRYExtractedRef.v0.001400_00000001.art}
TOOLS=${CRVFS_CODE:?source site.env}/scripts/conditions_csv_tools.py
mkdir -p "$OUT" && cd "$OUT"
fail=0
echo "$(date -Is) $(hostname) area $AREA backing $(readlink "$AREA/backing") stub ${MUSE_STUB:-?} run $RUNSUB input $DTS" >> provenance.txt
command -v dbTool >> provenance.txt || { echo "no dbTool after muse setup"; exit 2; }
for ver in $V $REF; do
  dbTool print-run --purpose Sim_best --version "$ver" --run "$RUNSUB" > "print_run_$ver.txt" 2>&1
  rc=$?; echo "print-run $ver rc=$rc"; [ $rc -eq 0 ] || fail=1
  dbTool print-run --purpose Sim_best --version "$ver" --run "$RUNSUB" --table CRVPhoton --content \
    > "crvphoton_content_$ver.txt" 2>&1
  rc=$?; echo "CRVPhoton $ver rc=$rc"; [ $rc -eq 0 ] || fail=1
  printf '#include "CrvFastSim/fcl/dump_crvreco_from_dts.fcl"\nservices.DbService.purpose : Sim_best\nservices.DbService.version : %s\n' \
    "$ver" > "calibdump_$ver.fcl"
  FHICL_FILE_PATH="$OUT:$FHICL_FILE_PATH" mu2e -c "calibdump_$ver.fcl" -s "$DTS" -n 1 -T "calibdump_$ver.root" \
    > "calibdump_$ver.log" 2>&1
  rc=$?
  echo "calib dump $ver rc=$rc"
  if [ $rc -ne 0 ]; then
    grep -h -i -m5 "DBENGINE\|IOV\|Exception\|tid" "calibdump_$ver.log"
    [ "$ver" = "$V" ] && exit 4
  fi
done
grep -h -E "CRV(SiPM|Time|BadChan|Photon)" print_run_*.txt
# numpy/uproot part in the analysis Python: a clean environment, since the muse setup above
# would otherwise shadow the pyenv ana interpreter and its packages
env -i HOME="$HOME" USER="$USER" LOGNAME="${LOGNAME:-$USER}" PATH=/usr/bin:/bin bash -c "source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh >/dev/null 2>&1; pyenv ana >/dev/null 2>&1; set -e
  for ver in $V $REF; do
    [ -s calibdump_\$ver.root ] || continue
    python3 '$TOOLS' from-dump calibdump_\$ver.root crvcalib_sim_best_\${ver}_run$RUN.csv --run $RUN
    python3 '$TOOLS' photon-csv crvphoton_content_\$ver.txt crvphoton_sim_best_\${ver}_run$RUN.csv
  done
  if [ -n '$REF' ]; then
    for k in calib photon; do
      python3 '$TOOLS' diff crv\${k}_sim_best_${V}_run$RUN.csv crv\${k}_sim_best_${REF}_run$RUN.csv --json diff_${V}_vs_${REF}_\$k.json
      if [ -n '${REF_DIR:-}' ]; then
        python3 '$TOOLS' diff crv\${k}_sim_best_${REF}_run$RUN.csv '${REF_DIR:-}'/crv\${k}_sim_best_${REF}_run$RUN.csv \
          --json closure_${REF}_\$k.json
      fi
    done
  fi"
rc=$?
echo "rc=$rc outputs in $OUT"
[ $rc -eq 0 ] || { echo "the CSV / diff / closure step failed (a dump from another run than $RUN fails here)"; exit 5; }
[ $fail -eq 0 ] || { echo "a dbTool listing failed"; exit 5; }
