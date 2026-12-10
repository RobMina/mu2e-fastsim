#!/bin/bash
# Make cosmic/art a muse work area for the art end of the fast cosmic chain (no muse commands: the user builds).
# It holds CosmicFastSim (FamilyTableSource) and a copy of the two tracker modules it needs (StrawGasStepsFromTable,
# StrawGasStepTableDumper) from tracker/art/TrkFastSim: muse's SConscript walk skips symlinked packages, so the copy is
# a real directory, refreshed here and ignored by git. Backing: the SimJob of the reference sample (MDC2025be).
set -e
AREA=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$AREA/../.." && pwd)
BACKING=${COSMIC_ART_BACKING:-/cvmfs/mu2e.opensciencegrid.org/Musings/SimJob/MDC2025be}
ln -sfn "$BACKING" "$AREA/backing"
mkdir -p "$AREA/TrkFastSim/src"
cp "$REPO/tracker/art/TrkFastSim/.muse" "$AREA/TrkFastSim/.muse"
cp "$REPO/tracker/art/TrkFastSim/src/SConscript" \
   "$REPO/tracker/art/TrkFastSim/src/StrawGasStepsFromTable_module.cc" \
   "$REPO/tracker/art/TrkFastSim/src/StrawGasStepTableDumper_module.cc" "$AREA/TrkFastSim/src/"
ls -la "$AREA" "$AREA/TrkFastSim/src"
echo "backing -> $(readlink "$AREA/backing")"
echo "next (user, on the build host):"
echo "  cd $AREA && source /cvmfs/mu2e.opensciencegrid.org/setupmu2e-art.sh && muse setup && muse build -j 32 && find build -name '*.o' -o -name '*.os' | xargs rm -f"
