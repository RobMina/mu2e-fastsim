#!/bin/bash
# Path A on one shard: gen-stream art file + fast trk (and CRV) tables -> stock extracted digitisation (needs a BUILT area; no build here).
# usage: [RECO_GEOMETRY=extracted_v06] run_patha.sh <gen.art> <fasttrk.root> [fastcrv.root|""] [out.art] [base fcl, default digi_from_fasttable.fcl]
# RECO_GEOMETRY: digitisation geometry epilog TrkFastSim/fcl/geom_reco_<name>.fcl (unset: the base fcl's own, extracted v04);
# the simulation geometry is the fast tables' own (trkfastsim steps --geometry), chosen independently.
source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh >/dev/null 2>&1 || true
cd "${TRKFS_CODE:?source site.env}/art" && muse setup >/dev/null 2>&1 || true
set -u
[ "$MUSE_WORK_DIR" = "$TRKFS_CODE/art" ] || { echo "wrong MUSE_WORK_DIR=$MUSE_WORK_DIR"; exit 2; }
GEN=${1:?gen.art}; TRK=${2:?fasttrk.root}; CRV=${3:-}; OUT=${4:-dig.fast.art}; BASE=${5:-digi_from_fasttable.fcl}
for f in "$GEN" "$TRK" ${CRV:+"$CRV"}; do [ -s "$f" ] || { echo "missing $f"; exit 2; }; done
W=$(mktemp -d)
printf '#include "TrkFastSim/fcl/%s"\nphysics.producers.compressDetStepMCs.trkTableFile : "%s"\nphysics.producers.compressDetStepMCs.crvTableFile : "%s"\n' \
  "$BASE" "$TRK" "$CRV" > "$W/patha.fcl"
[ -z "${RECO_GEOMETRY:-}" ] || printf '#include "TrkFastSim/fcl/geom_reco_%s.fcl"\n' "$RECO_GEOMETRY" >> "$W/patha.fcl"
FHICL_FILE_PATH="$W:$FHICL_FILE_PATH" mu2e -c "$W/patha.fcl" -s "$GEN" -o "$OUT"
echo "rc=$? fcl=$W/patha.fcl"
