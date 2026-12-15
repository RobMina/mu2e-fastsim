#!/bin/bash
# CI tier of one suite of the tests workflow. Writes run=true|false, args, float=float64|float32 (MU2EFS_DEVICE_FLOAT)
# and tier=pr|slow|weekly, with a -f32 suffix in float32 (the JAX compilation cache key and the shard weights of
# .github/ci_shard.py), to $GITHUB_OUTPUT.
#   weekly schedule (WEEKLY_CRON) or a manual run with weekly: the core suite runs only the @pytest.mark.weekly
#     validations (--runweekly -m weekly); every other job skips (no other suite has weekly tests, and pytest would
#     exit 5 with none selected);
#   nightly schedule, manual run with runslow: run with --runslow;
#   nightly float32 schedule (F32_CRON): the per-PR tier with MU2EFS_DEVICE_FLOAT=float32 (the device code's production
#     precision; the other tiers run float64, where device-versus-NumPy parity is exact); a manual run with
#     device_float=float32 runs its tier in float32;
#   push: run the per-PR tier;
#   pull_request: run only if a changed path matches DEPS (or .github/), with --runslow if one matches a line of
#     <DIR>/ci/runslow_paths.txt (extended regular expressions starting with ^, relative to the suite directory).
# NOJAX=true marks the no-JAX twins, which never run the weekly tier or the float32 lane (no device code runs there).
set -eo pipefail
WEEKLY_CRON="11 3 * * 0"
F32_CRON="41 7 * * *"
run=true; args=""; weekly=false; float=float64
case "${EVENT:-}" in
  schedule)
    if [ "${SCHEDULE:-}" = "$WEEKLY_CRON" ]; then weekly=true
    elif [ "${SCHEDULE:-}" = "$F32_CRON" ]; then float=float32
    else args=--runslow; fi ;;
  workflow_dispatch)
    [ "${DISPATCH_FLOAT:-float64}" = float32 ] && float=float32
    if [ "${DISPATCH_WEEKLY:-false}" = true ]; then weekly=true
    elif [ "${DISPATCH_RUNSLOW:-true}" = true ]; then args=--runslow; fi ;;
  pull_request)
    if [ -n "${BASE_SHA:-}" ]; then
      changed=$(git diff --name-only "$BASE_SHA"...HEAD)
      list="${DIR:-.}/ci/runslow_paths.txt"
      if ! printf '%s\n' "$changed" | grep -E -q "${DEPS:-.}|^\.github/"; then
        run=false
        echo "no change under this suite or its dependencies (${DEPS}): skipping"
      elif [ -f "$list" ]; then
        prefix=""; [ "${DIR:-.}" = . ] || prefix="${DIR}/"
        slow=$(grep -v -E '^\s*(#|$)' "$list" | sed "s#^\^#^${prefix}#" | paste -sd'|' -)
        if [ -n "$slow" ] && printf '%s\n' "$changed" | grep -E -q "$slow"; then
          args=--runslow
          echo "changed files match $list: running the slow tier too"
        fi
      fi
    fi ;;
esac
if [ "$weekly" = true ]; then
  if [ "${SUITE:-}" = core ] && [ "${NOJAX:-false}" != true ]; then
    args="--runweekly -m weekly"
  else
    run=false
    echo "weekly tier: only the core suite has weekly validations: skipping"
  fi
fi
if [ "$float" = float32 ] && [ "${NOJAX:-false}" = true ]; then
  run=false
  echo "float32 lane: no device code runs without JAX: skipping"
fi
tier=pr
case "$args" in *--runweekly*) tier=weekly ;; *--runslow*) tier=slow ;; esac
[ "$float" = float32 ] && tier="$tier-f32"
echo "run=$run args=${args:-per-PR} float=$float tier=$tier"
{ echo "run=$run"; echo "args=$args"; echo "float=$float"; echo "tier=$tier"; } >> "${GITHUB_OUTPUT:-/dev/null}"
