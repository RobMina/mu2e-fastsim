# cosmic/art: the fast cosmic chain's kept events into art

The device keeps cosmic events in the form of the upstream split stage 2 (Mu2e/Production `JobConfig/cosmic`,
`FamilySplitSource` of Mu2e/Offline). This area turns those events, written as tables by
`cosmicfastsim.artout.write_art_tables`, into an art dts file. Stock Offline digitization, trigger, reconstruction
and EventNtuple then run on it unchanged.

## Tables (one ROOT file per stream, TTrees in `dump/`)

| tree | columns | |
|---|---|---|
| `families` | `run, subrun, ev, weight` (float64, can be negative), optional `n, j` | one row per output event; `ev = n * 4000 + j`, `j = 0` the stripped event at `1 - sum(family weights)` |
| `livetime` | `run, subrun, livetime_s`, optional `primaries, area, low_e, high_e, flux_constant, gen_count` | one row per subrun; every subrun is written, also one without events |
| `particles`, `gen` | as `StrawGasStepTableDumper` | SimParticles (copied whole into every event of a source event) and GenParticles |
| `sgsteps`, `crvsteps`, `calosteps`, `surfsteps`, `trajpts` | as `StrawGasStepTableDumper` (`writeCosmicTables`) | the steps of each output event |

Every step and particle table carries `ev` (the output event number), and `run, subrun` where `ev` is not unique.
Each stream (`main`, `mudif`) is its own dataset with its own `CosmicLivetime`.

## The art products (process `CosmicS2`)

| product | label:instance | from |
|---|---|---|
| `EventWeight` | `FamilySplit` | `FamilyTableSource` (source), `families.weight` |
| SubRun `CosmicLivetime` | `CosmicResampler:mixed` | `FamilyTableSource`, `livetime` |
| SubRun `GenEventCount` | `genCounter` | `FamilyTableSource`, `livetime.gen_count` if given |
| `SimParticleCollection`, `GenParticleCollection`, `StrawGasStepCollection`, `CrvStepCollection`, `CaloShowerStepCollection`, `SurfaceStepCollection`, `MCTrajectoryCollection`, `StepPointMCCollection` "virtualdetector" | `compressDetStepMCs` | `StrawGasStepsFromTable` (`eventColumn: "ev"`, `makeGenParticles`, `useProcessCodes`) |
| `PrimaryParticle` | `FindMCPrimary` | stock `CommonMC.FindMCPrimary` (CosmicCRY, CosmicCORSIKA) |

The labels and instances are those of the official split dts, so the stock digitization reads it with its default
tags. The official dts has more products. These are not written: the virtual-detector steps (an empty collection),
`StatusG4` "g4run", the `CosmicResampler` event products (EventIDs, crvStage1 StepPointMCs, the event-level
`CosmicLivetime`) and `PrescaleFilterFraction`. The stock MDC2025be digitization, reconstruction and EventNtuple do
not read them. `SimParticle::weight` is not set: the release in use predates it, and the weight is the `EventWeight`.

## Build and run

- `setup_area.sh`: makes a muse work area here (backing release, and a copy of the two TrkFastSim modules) and prints
  the build command. The user runs the build.
- `CosmicFastSim/fcl/tables_to_dts.fcl`: tables -> dts.
- `CosmicFastSim/fcl/dump_cosmic_dts.fcl`: an official dts -> tables (`StrawGasStepTableDumper`,
  `writeCosmicTables: true`).
- `run_roundtrip.sh <dts.art> <work dir> [events]`: the round trip on one core. It dumps an official dts, splits its
  events into synthetic families (`python -m cosmicfastsim.artout split`), writes the dts with `tables_to_dts.fcl`,
  runs the stock digitization, reconstruction and EventNtuple of the official CosmicSignalOnSpill sample, and checks
  every ntuple event's `evtwt` FamilySplit and every subrun's `cosmicLivetime` against the tables
  (`python -m cosmicfastsim.artout check`).

The fast sample is compared with a reference through the analysis-mcp cosmic scorer itself:
`python -m cosmicfastsim.validate --fast ... --reference ... --analysis-mcp <checkout>`. This package does not
reimplement the scorer.
