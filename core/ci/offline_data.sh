#!/bin/sh
# usage: offline_data.sh DEST [offline_ref]: the public Offline files the fast chain reads, laid out for MU2E_SEARCH_PATH.
set -e
D=${1:?usage: offline_data.sh DEST [offline_ref]}; REF=${2:-v13_39_00}
U=https://raw.githubusercontent.com/Mu2e/Offline/$REF
# raw.githubusercontent.com answers 503 for minutes at a time: retry every 15 s until 5 min have passed (5xx, timeouts,
# refused connections; at most 60 s per attempt), into a temporary name so an interrupted download never leaves a
# partial file that looks done
get() {
  curl -fsSL --connect-timeout 20 --max-time 60 --retry 20 --retry-delay 15 --retry-max-time 300 --retry-connrefused \
    -o "$1.part" "$2" && mv "$1.part" "$1"
}
for f in CRVResponse/data/singlePEWaveform_v3.txt Mu2eG4/geom/crv_counters_extracted_v04.txt \
         Mu2eG4/geom/crv_counters_v10.txt Mu2eG4/geom/ExtShieldUpstream_v07.txt \
         Mu2eG4/geom/ExtShieldDownstream_v06.txt Mu2eG4/geom/mu2eHall_v03.txt; do
  mkdir -p "$D/Offline/$(dirname "$f")"
  [ -s "$D/Offline/$f" ] || get "$D/Offline/$f" "$U/$f"
done
# the default 1PE template (Offline v13_52_00, SimJob MDC2025bj) first appears in v13_52_00: fetched from there
# (TEMPLATE_REF) whatever offline_ref the geometry files come from; v3 above is the same file in both tags
f=CRVResponse/data/singlePEWaveform_v4.txt
[ -s "$D/Offline/$f" ] || get "$D/Offline/$f" \
  "https://raw.githubusercontent.com/Mu2e/Offline/${TEMPLATE_REF:-v13_52_00}/$f"
# the whole Mu2eG4/geom tree at GEOM_REF (default v13_52_00, crvfastsim.geometry.EXTRACTED_V06_TAG): the extracted v04 and
# v06 #include chains (several hundred files) that read_offline_config(..., tag) expands, laid out as the public-fetch
# cache ($CRVFS_OFFLINE_CACHE/<tag>/Offline/...), so the tests read them locally instead of one fetch per file
G=${GEOM_REF:-v13_52_00}
if [ ! -s "$D/cache/$G/Offline/Mu2eG4/geom/geom_common_extracted_v06.txt" ]; then
  T=$(mktemp -d)
  n=0
  until git clone -q --depth 1 --branch "$G" --filter=blob:none --sparse https://github.com/Mu2e/Offline.git "$T/Offline" &&
        git -C "$T/Offline" sparse-checkout set --no-cone /Mu2eG4/geom/; do
    n=$((n + 1)); [ "$n" -lt 5 ] || exit 1; rm -rf "$T/Offline"; sleep 15
  done
  mkdir -p "$D/cache/$G/Offline/Mu2eG4"
  rm -rf "$D/cache/$G/Offline/Mu2eG4/geom"
  mv "$T/Offline/Mu2eG4/geom" "$D/cache/$G/Offline/Mu2eG4/geom"
  rm -rf "$T"
fi
