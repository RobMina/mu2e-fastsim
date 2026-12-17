#!/bin/bash
# Keep one JAX compilation cache per suite, tier and runner processor model. The suites share the repository's 10 GB
# cache budget and every run on main saves a new per-commit key, so without pruning GitHub evicts the least recently
# used entries, which are the nightly's slow-tier caches. After a save on main this deletes the older caches of the
# same suite, tier and processor (any requirements hash; keys jax2-<suite>-<tier>-<cpu>-<hash>-<sha>, <cpu> read from
# KEEP_KEY); on other runs it only lists what it would delete. Caches of earlier key formats (jax-<suite>-<month>-...,
# jax2 without <cpu>) are never restored and age out of the budget first.
#   usage: jax_cache_prune.sh SUITE TIER KEEP_KEY delete|list
set -eo pipefail
suite=$1; tier=$2; keep=$3; mode=$4
cpu=$(printf '%s' "$keep" | sed -E -n "s/^jax2-${suite}-${tier}-([0-9a-f]{8})-[0-9a-f]{64}-[0-9a-f]{40}\$/\1/p")
if [ -z "$cpu" ]; then echo "cache key $keep: no processor field, nothing pruned"; exit 0; fi
re="^jax2-${suite}-${tier}-${cpu}-[0-9a-f]{64}-[0-9a-f]{40}\$"
# only caches created before KEEP_KEY, so a run never deletes the cache of a newer commit saved meanwhile
# main's caches only: a manual run's cache in a branch's scope stays for the next manual run there
all=$(gh cache list -R "$GITHUB_REPOSITORY" --ref refs/heads/main --key "jax2-${suite}-${tier}-${cpu}-" --limit 200 \
      --json key,createdAt \
      --jq '.[]|"\(.createdAt) \(.key)"')
since=$(printf '%s\n' "$all" | awk -v k="$keep" '$2 == k {print $1}')
if [ -z "$since" ]; then echo "cache $keep not found: nothing pruned"; exit 0; fi
old=$(printf '%s\n' "$all" | awk -v s="$since" '$1 < s {print $2}' | grep -E "$re" || true)
if [ -z "$old" ]; then echo "no older ${suite}/${tier}/${cpu} caches"; exit 0; fi
while read -r k; do
  if [ "$mode" = delete ]; then gh cache delete -R "$GITHUB_REPOSITORY" "$k" && echo "deleted $k"
  else echo "would delete $k"; fi
done <<< "$old"
