#!/bin/bash
# Geant4 stage of the W11 capture response: build g4mucap in the hep-simlib Geant4 11.3.2 image (incrementally, every call) and
# run it on BASE.geo / BASE.prim (written by `stopperfastsim capture-gun --out-base BASE`).
#   sbatch -A <account> -p standard -c 1 --mem 4G -t 1:00:00 -o <log> run_g4.sbatch WORK SRC G4_SIF BASE SEED [PHYSICS] [STEPS]
# WORK: build folder; SRC: this folder (stopper/g4/mucap); STEPS 1 adds BASE_steps.csv (full steps, default 0);
# outputs BASE_events.csv, BASE_deposits.csv, BASE.json,
# BASE.src (sha256 of mucap.cc, CMakeLists.txt and the image path), BASE.g4mucap (the binary that ran).
set -euo pipefail
W=$(readlink -f "${1:?work}"); S=$(readlink -f "${2:?source}"); G4=${3:?geant4 image}; B=$(readlink -f "${4:?base}")
SEED=${5:?seed}; PHYS=${6:-ShieldingM}; STEPS=${7:-0}
module load apptainer
mkdir -p "$W"
echo "node $(hostname) base $B seed $SEED physics $PHYS steps $STEPS"; date
rm -f "$B.json" "$B.src" "$B.g4mucap" "$B"_events.csv "$B"_deposits.csv "$B"_steps.csv
(
  flock 9
  # under the lock: hash the source and the Geant4 image path, (re)build incrementally, and keep this job's own copy
  # of the binary with its hash, so the hash names the code that runs even if the source or WORK changes later
  { cat "$S/mucap.cc" "$S/CMakeLists.txt"; echo "$(readlink -f "$G4")"; } | sha256sum | cut -c1-64 > "$B.src.tmp"
  apptainer exec --cleanenv -B "$W" -B "$S" "$G4" bash -c "cmake -S '$S' -B '$W/build' -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/conda > '$W/build.log' 2>&1 && cmake --build '$W/build' -j 1 >> '$W/build.log' 2>&1" \
    || { tail -40 "$W/build.log"; exit 1; }
  cp "$W/build/g4mucap" "$B.g4mucap"
) 9>"$W/.build.lock"
/usr/bin/time -f "TIME %e s %M kB" apptainer exec --cleanenv -B "$(dirname "$B")" "$G4" "$B.g4mucap" \
  geometry="$B.geo" primaries="$B.prim" out="$B" physics="$PHYS" seed="$SEED" steps="$STEPS" > "$B.log" 2>&1 || { tail -30 "$B.log"; exit 1; }
mv "$B.src.tmp" "$B.src"     # read by capture-library: written only after a successful run
tail -1 "$B.log"; cat "$B.json"; date
