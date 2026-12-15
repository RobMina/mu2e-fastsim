#!/bin/bash
# Arm A1 (fast steps -> stock digi + reco -> stock histograms) on G4 reference shards, on the gen stream, serially on
# one GPVM. usage: run_faststeps_g4ref.sh FIRST LAST TABLEDIR [TAG] [PREFIX]
#   TABLEDIR: dir under $CRVFS_DATA holding <PREFIX>.<subrun>.root step tables (default PREFIX fast1b: tier 1a + 1b; its
#   library/sampler version is recorded in logs/provenance.txt); TAG names the output arm (default a1_<TABLEDIR>).
#   Reference on the same events: G4's own steps injected (arm a0g), TABLEDIR holding the valhist.g4table output,
#   PREFIX g4all.
# Optional env as run_stock_g4ref.sh: G4REF (g4ref_v1), G4REF_DS (CosmicCRYExtractedRef.v0), VALTAG (G4REF, or G4REF_db<DB_VERSION>),
# STEP (1), DB_VERSION (empty: the fcl's Sim_best v1_5), WALL_BUDGET (seconds, 0: none). A rerun resumes only with the
# same settings (logs/settings.txt).
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh >/dev/null 2>&1 || true
AREA=${CRVVAL_AREA:?set CRVVAL_AREA to your built validation area}
cd "$AREA" && muse setup >/dev/null 2>&1 || true
set -u
[ "$MUSE_WORK_DIR" = "$AREA" ] || { echo "wrong MUSE_WORK_DIR=$MUSE_WORK_DIR"; exit 2; }
A=${1:?first}; B=${2:?last}; TD=${3:?table dir}; TAG=${4:-a1_$TD}; PFX=${5:-fast1b}
G4REF=${G4REF:-g4ref_v1}; G4REF_DS=${G4REF_DS:-CosmicCRYExtractedRef.v0}; STEP=${STEP:-1}; DB_VERSION=${DB_VERSION:-}; WALL_BUDGET=${WALL_BUDGET:-0}
VALTAG=${VALTAG:-$G4REF${DB_VERSION:+_db$DB_VERSION}}   # an explicit DB version never resumes a default-DB set
case $WALL_BUDGET in ""|*[!0-9]*) echo "WALL_BUDGET must be whole seconds, got '$WALL_BUDGET'"; exit 2 ;; esac
O=${CRVFS_DATA:?source site.env}/valhist/$VALTAG/$TAG
mkdir -p "$O/logs" && cd "$O"
STAMP="input $G4REF/$G4REF_DS step $STEP db ${DB_VERSION:-fcl default} tables $TD prefix $PFX"
if [ -s logs/settings.txt ]; then
  [ "$(cat logs/settings.txt)" = "$STAMP" ] || { echo "$O was made with '$(cat logs/settings.txt)', not '$STAMP':"\
    "set VALTAG to a new output set"; exit 2; }
else echo "$STAMP" > logs/settings.txt; fi
echo "tables $CRVFS_DATA/$TD; area $AREA backing $(readlink "$AREA/backing") stub ${MUSE_STUB:-?}; input $G4REF/$G4REF_DS;" \
     "shards $A..$B step $STEP; db ${DB_VERSION:-fcl default}; $(date -Is) $(hostname)" >> logs/provenance.txt
ls "$CRVFS_DATA/$TD"/*.json "$CRVFS_DATA/$TD"/*.txt 2>/dev/null >> logs/provenance.txt
DBL=""; [ -n "$DB_VERSION" ] && DBL=$(printf 'services.DbService.purpose : Sim_best\nservices.DbService.version : %s' "$DB_VERSION")
t0=$SECONDS; last=0
for k in $(seq "$A" "$STEP" "$B"); do
  S=$(printf "001400_%08d" "$k")
  [ -s "valhist.$S.root" ] && continue
  if [ "$WALL_BUDGET" -gt 0 ] && [ $((SECONDS - t0 + last * 6 / 5)) -ge "$WALL_BUDGET" ]; then
    echo "wall budget ${WALL_BUDGET}s: $S would not end inside it, rerun to resume"; exit 3
  fi
  ts=$SECONDS
  TAB=$CRVFS_DATA/$TD/$PFX.$S.root
  [ -s "$TAB" ] || { echo "$S missing $TAB"; continue; }
  printf '#include "CrvFastSim/fcl/valhist_faststeps.fcl"\nphysics.producers.fastCrvSteps.tableFile : "%s"\n%s\n' \
    "$TAB" "$DBL" > "logs/$S.fcl"
  GEN=$CRVFS_PNFS/$G4REF/gen.$CRVFS_OWNER.$G4REF_DS.$S.art
  FHICL_FILE_PATH="$O/logs:$FHICL_FILE_PATH" mu2e -c "$S.fcl" -s "$GEN" -T "valhist.$S.root" > "logs/$S.log" 2>&1
  rc=$?
  [ $rc -eq 0 ] || rm -f "valhist.$S.root"
  last=$((SECONDS - ts))
  echo "$S rc=$rc $(grep -h 'Events total' "logs/$S.log") $(grep -h 'TimeReport CPU' "logs/$S.log")"
done
