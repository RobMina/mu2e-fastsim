#!/bin/bash
# The art round trip of the fast cosmic chain on one core (needs a BUILT cosmic/art area; no build here):
#   official CosmicSignal dts --dump_cosmic_dts.fcl--> tables --artout split (synthetic families)--> art tables
#   --tables_to_dts.fcl--> dts (FamilySplit weights, CosmicLivetime) --stock digitize--> dig --stock reco--> mcs
#   --stock EventNtuple--> nts --artout check--> every ntuple event's FamilySplit weight and every subrun's livetime.
# The digitization, reconstruction and ntuple configurations are those of the official MDC2025be CosmicSignalOnSpill
# sample (its cnf tarballs), unchanged: SimJob MDC2025be, digitize/OnSpill_run2.fcl, recoMC/OnSpill.fcl +
# reco/run2_epilog.fcl, Sim_best v1_5; AnalysisMDC2025 v02_04_00 EventNtuple/fcl/from_mcs-primary.fcl.
# usage: [HEPSIMKERNELS=<hep-simkernels checkout>] run_roundtrip.sh <dts.art> <work dir> [source events, default 200]
# (HEPSIMKERNELS: where the Python env has no hep-simkernels installed; core/pyproject.toml pins its commit)
set -u   # off inside the setup subshells: setupmu2e-art.sh and muse read unset variables
AREA=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$AREA/../.." && pwd)
DTS=${1:?official dts file}; W=${2:?work dir}; N=${3:-200}
NTUPLE_MUSING=${NTUPLE_MUSING:-"AnalysisMDC2025 v02_04_00"}
mkdir -p "$W" && cd "$W" || exit 2
SETUP=/cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh
area() { set +u; source $SETUP >/dev/null 2>&1; cd "$AREA" && muse setup >/dev/null 2>&1; cd "$W"; }
py() { set +u; source $SETUP >/dev/null 2>&1; pyenv ana >/dev/null 2>&1; PYTHONPATH="$REPO/cosmic:$REPO/core${HEPSIMKERNELS:+:$HEPSIMKERNELS}" python3 "$@"; }
stage() { echo "== $1 $(date +%T)"; }

stage dump
( area; mu2e -c CosmicFastSim/fcl/dump_cosmic_dts.fcl -s "$DTS" -n "$N" > dump.log 2>&1 ) || { tail -30 dump.log; exit 1; }
stage split
( py -m cosmicfastsim.artout split cosmic_dump.root --out cosmic_tables.root ) > split.json || exit 1
cat split.json
stage inject
cat > inject.fcl <<EOF
#include "CosmicFastSim/fcl/tables_to_dts.fcl"
source.fileNames : [ "$W/cosmic_tables.root" ]
physics.producers.compressDetStepMCs.trkTableFile : "$W/cosmic_tables.root"
outputs.PrimaryOutput.fileName : "dts.owner.CosmicFastSignal.roundtrip.sequencer.art"
EOF
( area; mu2e -c inject.fcl > inject.log 2>&1 ) || { tail -30 inject.log; exit 1; }
stage digitize
cat > digi.fcl <<EOF
#include "Production/JobConfig/digitize/OnSpill_run2.fcl"
services.DbService.purpose: "Sim_best"
services.DbService.version: "v1_5"
outputs.Output.fileName: "dig.owner.CosmicFastSignalOnSpill.roundtrip.sequencer.art"
EOF
( area; mu2e -c digi.fcl -s dts.owner.CosmicFastSignal.roundtrip.sequencer.art > digi.log 2>&1 ) || { tail -30 digi.log; exit 1; }
stage reco
cat > reco.fcl <<EOF
#include "Production/JobConfig/recoMC/OnSpill.fcl"
outputs.LoopHelixOutput.fileName: "mcs.owner.CosmicFastSignalOnSpill.roundtrip.sequencer.art"
services.DbService.purpose: "Sim_best"
services.DbService.version: "v1_5"
#include "Production/JobConfig/reco/run2_epilog.fcl"
EOF
( area; mu2e -c reco.fcl -s dig.owner.CosmicFastSignalOnSpill.roundtrip.sequencer.art > reco.log 2>&1 ) || { tail -30 reco.log; exit 1; }
stage ntuple
cat > nts.fcl <<EOF
#include "EventNtuple/fcl/from_mcs-primary.fcl"
services.TFileService.fileName: "nts.owner.CosmicFastSignalOnSpill.roundtrip.sequencer.root"
EOF
( set +u; source $SETUP >/dev/null 2>&1; muse setup $NTUPLE_MUSING >/dev/null 2>&1;
  mu2e -c nts.fcl -s mcs.owner.CosmicFastSignalOnSpill.roundtrip.sequencer.art > nts.log 2>&1 ) || { tail -30 nts.log; exit 1; }
stage check
( py -m cosmicfastsim.artout check cosmic_tables.root nts.owner.CosmicFastSignalOnSpill.roundtrip.sequencer.root ) > check.json
rc=$?
cat check.json
grep -h -E "FamilyTableSource:|TrigReport Events total" inject.log digi.log reco.log nts.log
echo "rc=$rc work=$W"
exit $rc
