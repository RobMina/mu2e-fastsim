#!/bin/bash
# Arms A0 (seed 20261023) and A0' (floor, other seed) of the stock-equivalent validation on G4 reference shards, serially
# on one GPVM. usage: run_stock_g4ref.sh FIRST LAST [ARM a0|a0p] [DUMP 0|1]   needs site.env; area $CRVVAL_AREA.
# DUMP=1 also writes the stock products as tables (crvdump/ in the same file) for the round trip and fast reco.
# Optional env (the defaults reproduce the g4ref_v1 references):
#   G4REF       input set under $CRVFS_PNFS (g4ref_v1)        G4REF_DS  its dataset description (CosmicCRYExtractedRef.v0)
#   VALTAG      output set under $CRVFS_DATA/valhist (G4REF, or G4REF_db<DB_VERSION>)   STEP      shard stride (1; 2 = every other shard)
#   DB_VERSION  DbService Sim_best version appended to the job (empty: the fcl's own, v1_5)
#   WALL_BUDGET seconds: no shard starts unless elapsed + 1.2 x the last shard fits (0: none); rerun the
#               same command to resume (only with the same settings: logs/settings.txt)
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh >/dev/null 2>&1 || true
AREA=${CRVVAL_AREA:?set CRVVAL_AREA to your built validation area}
cd "$AREA" && muse setup >/dev/null 2>&1 || true
set -u
[ "$MUSE_WORK_DIR" = "$AREA" ] || { echo "wrong MUSE_WORK_DIR=$MUSE_WORK_DIR"; exit 2; }
A=${1:?first}; B=${2:?last}; ARM=${3:-a0}; DUMP=${4:-0}
G4REF=${G4REF:-g4ref_v1}; G4REF_DS=${G4REF_DS:-CosmicCRYExtractedRef.v0}; STEP=${STEP:-1}; DB_VERSION=${DB_VERSION:-}; WALL_BUDGET=${WALL_BUDGET:-0}
VALTAG=${VALTAG:-$G4REF${DB_VERSION:+_db$DB_VERSION}}   # an explicit DB version never resumes a default-DB set
case $WALL_BUDGET in ""|*[!0-9]*) echo "WALL_BUDGET must be whole seconds, got '$WALL_BUDGET'"; exit 2 ;; esac
case $ARM in a0) SEED=20261023 ;; a0p) SEED=20261123 ;; *) echo "unknown arm $ARM"; exit 2 ;; esac
O=${CRVFS_DATA:?source site.env}/valhist/$VALTAG/$ARM; [ "$DUMP" = 1 ] && O=${O}_dump
mkdir -p "$O/logs" && cd "$O"
STAMP="input $G4REF/$G4REF_DS step $STEP db ${DB_VERSION:-fcl default} arm $ARM dump $DUMP seed $SEED"
if [ -s logs/settings.txt ]; then
  [ "$(cat logs/settings.txt)" = "$STAMP" ] || { echo "$O was made with '$(cat logs/settings.txt)', not '$STAMP':"\
    "set VALTAG to a new output set"; exit 2; }
else echo "$STAMP" > logs/settings.txt; fi
printf '#include "CrvFastSim/fcl/valhist_stock.fcl"\nservices.SeedService.baseSeed : %s\n' "$SEED" > "logs/job.fcl"
[ "$DUMP" = 1 ] && echo 'physics.ValPath : [ Validation, crvDigiDQM, crvRecoDQM, dqmCrv, crvdump ]' >> logs/job.fcl
[ -n "$DB_VERSION" ] && printf 'services.DbService.purpose : Sim_best\nservices.DbService.version : %s\n' "$DB_VERSION" >> logs/job.fcl
echo "$(date -Is) $(hostname) area $AREA backing $(readlink "$AREA/backing") stub ${MUSE_STUB:-?} input $G4REF/$G4REF_DS" \
     "shards $A..$B step $STEP arm $ARM dump $DUMP seed $SEED db ${DB_VERSION:-fcl default}" >> logs/provenance.txt
t0=$SECONDS; last=0
for k in $(seq "$A" "$STEP" "$B"); do
  S=$(printf "001400_%08d" "$k")
  [ -s "valhist.$S.root" ] && continue
  if [ "$WALL_BUDGET" -gt 0 ] && [ $((SECONDS - t0 + last * 6 / 5)) -ge "$WALL_BUDGET" ]; then
    echo "wall budget ${WALL_BUDGET}s: $S would not end inside it, rerun to resume"; exit 3
  fi
  ts=$SECONDS
  DTS=$CRVFS_PNFS/$G4REF/dts.$CRVFS_OWNER.$G4REF_DS.$S.art
  FHICL_FILE_PATH="$O/logs:$FHICL_FILE_PATH" mu2e -c job.fcl -s "$DTS" -T "valhist.$S.root" > "logs/$S.log" 2>&1
  rc=$?
  [ $rc -eq 0 ] || rm -f "valhist.$S.root"      # a failed shard leaves no output, so a rerun retries it
  last=$((SECONDS - ts))
  echo "$S rc=$rc $(grep -h 'Events total' "logs/$S.log") $(grep -h 'TimeReport CPU' "logs/$S.log")"
done
