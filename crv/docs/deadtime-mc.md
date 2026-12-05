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

## Status

The ladder reproduction on the full stock sample, the per-sector and per-k calibration it produces for
`design.deadtime` (schema 2, `design.md`), and the fast reproduction from pool steps are in progress; numbers from
them are validation results.
