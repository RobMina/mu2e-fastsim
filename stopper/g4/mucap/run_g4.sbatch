#!/bin/bash
# Geant4 stage of the W11 capture response: build g4mucap in the hep-simlib Geant4 11.3.2 image (once per WORK) and
# run it on BASE.geo / BASE.prim (written by `stopperfastsim capture-gun --out-base BASE`).
#   sbatch -A <account> -p standard -c 1 --mem 4G -t 1:00:00 -o <log> run_g4.sbatch WORK SRC G4_SIF BASE SEED [PHYSICS]
# WORK: build folder; SRC: this folder (stopper/g4/mucap); outputs BASE_events.csv, BASE_deposits.csv, BASE.json,
# BASE.src (sha256 of mucap.cc + CMakeLists.txt).
set -euo pipefail
W=$(readlink -f "${1:?work}"); S=$(readlink -f "${2:?source}"); G4=${3:?geant4 image}; B=$(readlink -f "${4:?base}")
SEED=${5:?seed}; PHYS=${6:-ShieldingM}
module load apptainer
mkdir -p "$W"
echo "node $(hostname) base $B seed $SEED physics $PHYS"; date
(
  flock 9
  # always (re)build: incremental, so a changed mucap.cc never runs as a stale binary
  apptainer exec --cleanenv -B "$W" -B "$S" "$G4" bash -c "cmake -S '$S' -B '$W/build' -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/conda > '$W/build.log' 2>&1 && cmake --build '$W/build' -j 1 >> '$W/build.log' 2>&1" \
    || { tail -40 "$W/build.log"; exit 1; }
) 9>"$W/.build.lock"
rm -f "$B.json" "$B.src" "$B"_events.csv "$B"_deposits.csv
/usr/bin/time -f "TIME %e s %M kB" apptainer exec --cleanenv -B "$W" -B "$(dirname "$B")" "$G4" "$W/build/g4mucap" \
  geometry="$B.geo" primaries="$B.prim" out="$B" physics="$PHYS" seed="$SEED" > "$B.log" 2>&1 || { tail -30 "$B.log"; exit 1; }
cat "$S/mucap.cc" "$S/CMakeLists.txt" | sha256sum | cut -c1-64 > "$B.src"   # read by capture-library (same source)
tail -1 "$B.log"; cat "$B.json"; date
