#!/bin/bash
# Refresh an existing mu2e-fastsim image to this checkout's pins without a full rebuild: the repository snapshot (as in
# build.sh: a `git archive` of HEAD) and the git-pinned packages of core/ci/requirements.txt are replaced, everything
# else (Python, JAX and the CUDA wheels, third-party packages, data) is the base's. Minutes instead of a full build: no
# CUDA wheel download, only the squashfs repack. Writes a new image; the base is never modified.
# usage: container/refresh_pins.sh BASE.sif OUT.sif
# Refuses (exit 3) when the third-party lines of core/ci/requirements.txt differ from the base's: run build.sh then.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=$(realpath "${1:?usage: refresh_pins.sh BASE.sif OUT.sif}")
OUT=$(realpath -m "${2:?usage: refresh_pins.sh BASE.sif OUT.sif}")
[ "$BASE" != "$OUT" ] || { echo "refresh_pins: write a new image, not over the base"; exit 2; }
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$(mktemp -d "${TMPDIR:-/tmp}/apptainer_tmp.XXXXXX")}; mkdir -p "$APPTAINER_TMPDIR"
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$APPTAINER_TMPDIR/cache}
STAGE=$(mktemp -d "$APPTAINER_TMPDIR/stage.XXXX"); trap 'rm -rf "$STAGE" "$STAGE.def" "$STAGE.base_req"' EXIT
git archive HEAD | tar -x -C "$STAGE"
# third-party lines only: no comments, no blank lines, no git pins
third_party() { grep -v -E '^[[:space:]]*(#|$)' "$1" | grep -v 'git+' | sed 's/[[:space:]]*#.*//' | sort; }
apptainer exec --cleanenv "$BASE" cat /opt/mu2e-fastsim/core/ci/requirements.txt > "$STAGE.base_req"
if ! diff <(third_party "$STAGE.base_req") <(third_party "$STAGE/core/ci/requirements.txt"); then
  echo "refresh_pins: third-party pins differ from the base image's (above): run container/build.sh"; exit 3
fi
{ git log -1 --format="mu2e-fastsim %H"
  echo "pins overlay on: $(apptainer exec --cleanenv "$BASE" head -1 /opt/mu2e-fastsim/VERSION)"
  apptainer exec --cleanenv "$BASE" sed -n 2p /opt/mu2e-fastsim/VERSION; } > "$STAGE/VERSION"
cat "$STAGE/VERSION"
sed -e "s#@BASE@#$BASE#" -e "s#@STAGE@#$STAGE#" container/pins-overlay.def > "$STAGE.def"
# mksquashfs defaults to 25 % of the node's RAM and all node CPUs, not the job's: cap both (as build.sh)
apptainer build --fakeroot --force --mksquashfs-args "-mem ${SQUASHFS_MEM:-4G} -processors ${SQUASHFS_PROCS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}" "$OUT" "$STAGE.def"
ls -la "$OUT"; apptainer test "$OUT"
