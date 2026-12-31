# valhist: stock-equivalent validation and DQM histograms for the CRV fastsim/fastreco

Histograms come from the stock Offline
`Validation` module (CRV classes), the CRVDQM `DqmCrvDigi`/`DqmCrvReco` clients (configuration `extracted`, binning v3)
and the legacy `DqmCrv`, run unchanged in the `crvval` muse area (binning: see below).

| file | role |
|---|---|
| `setup_crvval_area.sh` | make the area: Offline main CI backing build + Mu2e/DQM (PR #48 branch) + a copy of `art/CrvFastSim`; no muse command (the user builds) |
| `run_stock_g4ref.sh` | arms A0 / A0' (floor, other digitisation seed) on `g4ref_v1` shards, one GPVM, serially; env `G4REF`, `G4REF_DS`, `VALTAG`, `STEP` select another reference set and output tag, `DB_VERSION` the Sim_best version, `WALL_BUDGET` stops before a shard that would start late (rerun to resume) |
| `run_faststeps_g4ref.sh` | arm A1 (fast step tables via `CrvStepsFromTable`, gen stream) or A0g (G4 steps injected the same way: `TABLEDIR valhist/g4ref_v1/g4all_tables`, prefix `g4all`); the same env as `run_stock_g4ref.sh` |
| `g4table.py` | G4 CrvStep tables retyped to the fast-table column types (all steps kept) for A0g |
| `crvfastsim/validation/compare.py` (alias `valhist.compare`) | `merge` shard files (flow kept; `--alias` to line up product directories) and `compare` two arms: chi2/ndf, KS, totals, mean shift, pulls, under/overflow fractions; floor-calibrated flags; `report.tsv`, `summary.json`, overlay PDF |
| `../art/CrvFastSim/fcl/valhist_stock.fcl` | stock CRV digitisation + reco + the three histogram sets on a G4 dts file |
| `../art/CrvFastSim/fcl/valhist_faststeps.fcl` | the same with `CrvStepsFromTable` steps, on the gen stream |
| `fasttables.py` | fast chain -> CrvRecoTableDumper-layout tables: `digis` (A2), `reco` on stock digis (A3), `chain` (A4 on G4 steps, E2E on fast steps); numpy pulse fit (chi2, LE, height, beta) and coincidence finder |
| `run_fasttables.sh` | `fasttables.py` over `g4ref_v1` shards |
| `../art/CrvFastSim/src/Crv{Digis,RecoPulses,CoincidenceClusters}FromTable` | art producers reading those tables (and stock dumps, for the round trip) into the stock collections |
| `../art/CrvFastSim/fcl/valhist_{fromtable,digisfromtable}.fcl`, `run_fromtable.sh` | table arms: all three products from the table, or digis only + stock reco |
| `run_compare_g4ref.sh` | merge each arm's shards and compare every arm with its reference (dts arms vs A0, gen-stream arms vs A0g), floor = A0' vs A0 |
| `deck_rule.py` | the validation deck's flag rule on ValCrvStep refills (`stephist` accumulators): clustering-factor variance for t/t2/lt, exact clustered variance for posx and y/z, Poisson otherwise; threshold max(2, 3 x floor); reproduces the deck's published fast-steps vs Geant4 statistics from its merged histograms (`read_valcrvstep`) |
| `tier1b_floor.py` | seed floor of the tier-1b step histograms: the NumPy sampler with two seeds on the same transport tables, in the summary layout `deck_rule` reads (`device_tier1b --floor-seed` adds the same arm to the device audit) |
| `deficit.py`, `oneside.py` | where a digi/pulse count difference between two arms sits: per sector group, SiPM charge, pulse PE and time; events with activity in one arm only, by CRY primary class |

Arms on `g4ref_v1` (outputs `$CRVFS_DATA/valhist/g4ref_v1/<arm>/`): `a0` stock reference, `a0p` floor (other digi seed),
`a0_dump` = `a0` + tables, `rt` round trip (stock tables -> *FromTable), `a0g` G4 steps injected on the gen stream,
`a1_<tables>` fast steps + stock digi/reco, `a2` fast digis + stock reco, `a3` stock digis + fast reco, `a4` fast
digis + fast reco on G4 steps, `e2e_<tables>` fast steps + fast digis + fast reco (gen stream).

Run from the umbrella with `PYTHONPATH=crv:core`: `python3 -m crvfastsim.validation.compare ...`, `python3 -m valhist.g4table ...`.

Outputs: `$CRVFS_DATA/valhist/<input>/<arm>/valhist.<subrun>.root` (Mu2e-internal: never committed).

Binning: the CRVDQM clients book what the area's Offline books. Offline v13_52_00 (SimJob MDC2025bj) books
`CRVRecoDQM` binning v4 (v3 plus the 55 `crvCoincidenceDt_extracted_<A>_<B>` sector-pair histograms) and `CRVDigiDQM`
v3. Arms made in one area book the same set; between a v3-area arm and a v4-area arm `compare` uses the common
histograms only, so the coincidence-dt pairs enter a comparison only when both arms come from a v4 area.

Conditions: `../scripts/extract_sim_best_conditions.sh` makes the `--calib` / `--deviation` CSVs of a Sim_best version
(CRVPhoton from dbTool, the calib CSV from the `crvdump/calib` tree of a one-event stock job) and diffs them against
another version (`../scripts/conditions_csv_tools.py`).

## Thread B coverage and fresh pilots

`compare merge` keeps flow bins, ROOT statistics, titles, histogram class and (when every source has it) Sumw2;
`compare compare` reports under/overflow per arm and lists histograms with every entry outside the booked range
(status `all_flow`, e.g. Validation step `posy`/`posz` and cluster `Y`/`Z` on the extracted CRV). Files merged
before this change have lost flow and Sumw2: use original shard files for coverage claims on them. `python3 -m crvfastsim.validation.coverage REF CAND --outdir NEW` inventories the union, compares TH1/2/3 including flow,
separates normalization/shape descriptively, and reports missing/unsupported objects and variance gaps explicitly.
Profiles and general derived-map statistics are not silently treated as counts. `--count-key` is only for exact
paths whose fill semantics have been checked against source. See `docs/valhist-coverage.md`.

`run_pilot.sh NEW_OUT FASTC LIBRARY GEN_ART SEED` reuses retained transport in a frozen, already-built stock area;
`crvfastsim/validation/pilot.py` records hashes and certifies the complete event population from highest-cycle output trees.
`audit_pilot.sh` compares original pilot/reference shards. `crvfastsim/validation/paired_rates.py` estimates conditional event-paired
rate errors when both inputs retain all event rows; it rejects mismatched or duplicate event populations.
Each arm may be a glob of dump files. On a filtered reference (the PrimaryFilter CRV term) pass `--gen-muon TABLES`
(the CrvStep tables' `dump/gen`): both arms keep only the events with a CRY muon, and the muon-less events, which
the filter kept only because a non-muon shower reached the CRV (tier 1b samples that shower unconditionally), are
reported apart.
The executed shard-11 result and remaining gates are in `docs/valhist-dqm-pilot.md` (branch `park/tier1b-library`). No blanket DQM pass is implied.

## Historical campaign paths

The shell drivers in this directory reproduce recorded campaigns. Every site path
and owner name comes from configuration (`site.env.example`); a missing variable
stops the driver. They may write under `CRVFS_DATA` and must not be pointed at a
read-only input release. Use the umbrella `setup/README.md` for collaborator first runs; explicitly
set `CRVVAL_AREA` for art drivers and obtain authorised inputs separately.
