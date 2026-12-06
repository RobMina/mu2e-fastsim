# CRV deadtime from mixed beam background (`crvfastsim.deadtime`)

Opt-in package that computes the CRV deadtime the way the stock Run 2 study does, from an EventNtuple of
conversion-electron events with beam background mixed in (one microbunch per event). Nothing else in `crvfastsim`
imports it.

## Definition

Deadtime is the fraction of selected signal events that the CRV vetoes: an event is vetoed when any CRV coincidence
passes the rung's coincidence cuts and its time lies in the veto window relative to the track time at the tracker
entrance.

- **Selection** (`ladder.Selection`): one reconstructed downstream e- per event with trkqual > 0.2, >= 20 active hits,
  |d0| < 100 mm, 450 < max radius < 650 mm, 0.557735 < tan(dip) < 1, entrance t0 in 640-1650 ns with t0 error
  < 0.9 ns, true electron, and a fired high-momentum signal trigger. Every cut is a field and can be switched off.
- **Veto rule** (`ladder.VetoRule`): window on t_track - t_coincidence (default 0-150 ns), the coincidence time field
  (`time`, `tstart`, `tend`), an optional cut on the coincidence start time, quality cuts (total PE, PE per hit,
  duration, number of hits) applied to the coincidence ("drop") or to the event ("event"), a PE threshold on the
  k-th highest layer (per side or summed), and per-sector total-PE thresholds.
- **Rungs** (`ladder.RUNGS`): `standard` (no cuts), `start1680` (coincidence start < 1680 ns), `qualB` (+ quality
  set B: PE > 180, PE/hit > 18, duration < 69 ns, >= 5 hits), `sector_pe` (+ the per-sector PE thresholds).

`ladder.deadtime` returns the total with its binomial error, the per-sector fractions (an event counts once in every
sector that has a vetoing coincidence) and coincidences per event; `ladder.ladder` runs every rung. float32 and
float64 give identical vetoes on the test samples.

## Inputs

- `nts.skim(paths)` reads the EventNtuple branches the ladder needs (event info, track fit and entrance segment,
  trigger bits, CRV coincidence sub-branches) into flat numpy arrays; `nts.save` / `nts.load` keep them as npz.
  `python -m crvfastsim.deadtime.nts OUT.npz FILES...` skims files.
- `sectors.SectorMap(counters_file).annotate(coinc)` adds the sector of each coincidence (the ntuple has only its
  sector type and PE-weighted position, in the detector frame) and the stock k of that sector.

## Design API

`crvfastsim.deadtime.api.evaluate(design, ctx, calibration, rung="qualB")` returns the deadtime of a design point
without a muon sample: `deadtime`, `deadtime_sector`, `deadtime_group` (by `crs.sectorType`), `k_source`,
`rate_ratio` and the rung. `calibration` is a schema-2 block (`design.md`), a JSON path, or the output of
`python -m crvfastsim.deadtime.scan OUT.json SKIMS... --counters FILE`, which holds one block per rung. Placed
layouts go through `design.fom.evaluate(..., calibration=...)`, which gives the same deadtime keys.

## Fast chain (`fastmc`)

`python -m crvfastsim.deadtime.fastmc --pools MANIFEST.json --tracks TTRK.npz --bunches N --out OUT.json` produces
the ladder from pool CRV steps instead of a stock ntuple:

1. `load_pool`: one `CrvStepTableDumper` file of a pool (`crv/steps`, `crv/particles`) and the `EventLister` census of
   the same job (empty events included), giving steps per pool event and each step's particle pdg.
2. `draw`: per microbunch, the proton intensity (truncated lognormal, beam-primary weighted), a Poisson number of
   donor events per stream (mean = intensity x the stream's SimEfficiencies2 chain, x 1000 for MuStopPileup), and
   the donors' steps. Pool step times already carry the proton-pulse offsets.
3. `event_timing`: the event-window bunch times of `EventWindowMarkerProducer` (MC: -200 ns plus a clock phase that
   steps by -5 ns per bunch; reconstructed: MC + N(0, 0.5 ns); 68 or 67 ticks).
4. `respond`: `onspill.run` (photons, SiPM, waveforms, digis, pulses, coincidence finder) with run configuration
   `run2_v09`, then a cluster table with the EventNtuple quantities the ladder uses (time, start, end, PE, hits,
   PE per layer and per layer and side).
5. `deadtime_ladder`: each microbunch is paired with `tracks_per_bunch` track times drawn from the stock selected
   tracks (`TTRK.npz`, from the stock skims); `err_bunch` is the error with the bunch as the independent unit.

Stock configuration reproduced (the reference sample's lineage):

| Piece | Stock | Fast |
|---|---|---|
| Geometry of the steps and the response | crv_counters_v09 (Offline v10_41_00) | `run2_v09` |
| Photon yields, scale | CRVResponse prolog_v11: 28573 / 30442 / 39794 / 23811, x 0.91 | same |
| SiPM, waveform, digitiser, pulse reco | prolog_v11 / CRVReco prolog_v12 (v13_00_04) | same values (fastsim defaults) |
| Coincidence cuts | CRVReco prolog_v12 sectorConfig, usePulseOverlaps false | `RUN2_CUTS` (identical) |
| Thermal noise | 0.1 MHz per SiPM | same (`--no-thermal` turns it off) |
| Intensity | ProtonBunchIntensityLogNormal: mean 3.93e7, SDF 0.6, cut 2.36e8 | same |
| Donor rates | SimEfficiencies2 of MDC2020_best v1_3, MuStopPileup prescale 1000 | same values |
| Donor order | sequential from a random skip over ~50 files per stream | `randomReplace` over the loaded pool (`--pool-mode sequential` available) |
| Conditions | MDC2020_best CRV calibration, status, photon-yield deviations, time offsets | nominal (all channels live, no deviations, no offsets) |

Approximations (`fastmc.Approximations`): donor reuse mode, nominal conditions, thermal noise, and the independent
pairing of a microbunch with stock track times (exact when the coincidences of a microbunch do not depend on its
conversion electron, which holds: the electron does not reach the CRV). The pool statistics, not the response,
limit the precision: see the pool note in the status below.

Precision: `MU2EFS_DEVICE_FLOAT=float32|float64` sets the device float of the response; the report's `precision`
records it. Coincidence finder: groups that overflow the largest JAX tier are redone by the NumPy finder for that
microbunch and sector type only (`fallback_pairs`; the finder is independent per sector type), with the vectorised
PE filter and combination check (same result as the loop reference).

## Status

The ladder reproduction on the full stock sample, the per-sector and per-k calibration it produces for
`design.deadtime` (schema 2, `design.md`), and the fast reproduction from pool steps are in progress; numbers from
them are validation results.
