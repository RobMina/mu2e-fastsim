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
   `run2_v09_mdc2025bj` (default; `--rc run2_v09` gives the MDC2020 reference below), then a cluster table with
   the EventNtuple quantities the ladder uses (time, start, end, PE, hits, PE per layer and per layer and side).
5. `deadtime_ladder`: each microbunch is paired with `tracks_per_bunch` track times drawn from the stock selected
   tracks (`TTRK.npz`, from the stock skims); `err_bunch` is the error with the bunch as the independent unit.

Stock configuration reproduced by the default, `run2_v09_mdc2025bj`: crv_counters_v09 as SimJob MDC2025bj digitises
it (Offline v13_52_00, Production `JobConfig/common/MDC2020.fcl` with CRVResponse and CRVReco `epilog_MDC2020_v01`).
Tables and reflectors as `run2_v09`; yields 28610 / 30482 / 39794 / 23841 (C1, C2 zero) x 0.84; the epilog's
sectorConfig (the values of `RUN2_CUTS` below);
every other CRV setting at the v13_52_00 defaults (singlePEWaveform_v4, ringing subtraction, reflected-pulse cut, NaN
step end time taken as the start time, truncated SiPM pixel ids). Intensity, donor rates, donor order and conditions as
in the table.

Only the CRV response and reconstruction follow MDC2025bj. The mixing law stays the MDC2020 one of the table:
SimEfficiencies2 of MDC2020_best v1_3 on the MDC2020p pools and PBISim SDF 0.6. It does not use the MDC2025 Run 1A
pool efficiencies or the later SDF 0.8.

The MDC2020 reference sample's lineage, reproduced by `run2_v09`:

| Piece | Stock | Fast |
|---|---|---|
| Geometry of the steps and the response | crv_counters_v09 (Offline v10_41_00) | `run2_v09` |
| Photon yields, scale | CRVResponse prolog_v11: 28573 / 30442 / 39794 / 23811, x 0.91 | same |
| SiPM, waveform, digitiser, pulse reco | prolog_v11 / CRVReco prolog_v12 (v13_00_04) | same values (the v13_41_00 model, `offline_model`) |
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

## Resident route (`mixing.deadtime_resident`)

`python -m mixing.deadtime_resident --pools MANIFEST.json --tracks TTRK.npz --bunches N --out OUT.json` runs the fast
chain with the response on the device. It lives in `mixing` because it uses `mixing.device_crv`, and `crvfastsim`
does not import `mixing`.

It keeps fastmc's host steps unchanged: pools, intensity and donor draws, event timing (same random draws for the
same seed and `--batch`), the coincidence table, the track pairing and the ladder. Step 4 (`respond`) changes:

- **Response.** Groups of 4 microbunches go through `device_crv`'s charges, digis and pulses. Each group is padded
  to a row tier with explicit capacities (`mixing/deadtime_capacities/<rc>.json`). An overflow sends the group to
  the next tier, or grows the top tier's buffers (a per-block charge buffer to 1.15 times its demand, keeping the
  per-block path); it never reaches the outputs. `route_stats.demand` records each tier's largest charge-buffer
  demand, per block too.
- **Finder.** The host coincidence finder (`coinc_jax`, with the reflected-pulse flags where the finder model
  ignores reflected pulses) builds fastmc's coincidence table from the pulses.
- **Device finder (opt-in, exact).** `--finder device` runs `device_crv`'s coincidence finder (`find_dense`, the
  same finder model, with `cluster_fields` "on" for the ladder's member columns) inside each tier's program; only
  the clusters come back. Its hit buffer is in `coinc_tiers` rows (`DEVICE_COINC_TIERS` unless the capacity file
  gives them), and its overflow flags grow those buffers in place. Same pulses, same coincidence table to rounding,
  except `bar` (the first member's bar, which the ladder does not read), which is -1. `finder_s` is then 0.

The response draws come from JAX keys, not `onspill.run`'s NumPy generator: the same model on another random stream.
Kernel A uses the size-stable binomial (`binomial="stable"`) with per-block charge buffers. Those buffers give the
same pulses as the shared ones of the same tier and are faster; `--binomial jax` selects the other stream of the same
law. The tier's shared `photons`, `thermal` and cross-talk candidate (`ct1`-`ct3`) widths set each hit's position in
the SiPM stage's input and its length, on which its draws depend, so a group that runs on another tier (for example
after a change of the capacity file) gets another stream of the same law.

`--step-gate host` (opt-in; default `device`) drops on the host, before packing, the steps that `device_crv`'s step
gate rejects (outside the readout window), and keeps any step with a malformed payload or bar index so the device
still flags it. The dropped steps raise no photon on the device either, so the model is the same; the remaining steps
take other rows, so it is another stream of the same law. Groups then need fewer rows; `route_stats.steps_dropped`
counts the dropped steps.

Each row tier is one compiled program, compiled before its first group. `--compile-cache DIR` keeps the executables
in JAX's persistent compilation cache (`crvfastsim.compile_cache`). A later run with the same tiers, capacities,
device precision, device, JAX/jaxlib version and XLA flags reads them instead of compiling, and gets the same outputs
as the run that wrote them. The report gives the cache settings (`compile_cache`), and `route_stats.compile_log`
gives each program's preparation and compile times and whether the executable came from the cache.

`route_stats.profile` splits the device-side time of the groups into its stages:
- `pack_s`: padding the group's steps on the host;
- `put_s`: the copy to the device;
- `run_s`: the compiled program;
- `get_s`: the copy of the pulse buffers and flags back;
- `gather_s`: keeping the live pulses.

It also counts the bytes each way (`put_bytes`, `get_bytes`) and the device runs, promotions and regrowths included.
`groups_by_tier` counts the groups that finished on each tier. `device_s` is `put_s + run_s + get_s`; the host
finder's time is `finder_s`. The rest of the warm response time (keys, tier choice, the coincidence table) is outside
these counters.

## Per-design MC (`designmc`, `fastmc --designs`)

A design that keeps the stock envelope (the steps were simulated in the stock counters) gets its deadtime from the
same pool steps: `--design FIELDS` (one design, next to the full chain or alone with `--design-only`) or
`--designs FILE.json` (`{name: module.Design fields or "nominal"}`: every design on the same bunches and the same
response draws, so ratios between designs carry little statistical noise). Per batch, `designmc.respond`:

1. `rebin`: the steps re-assigned to the design's counters. A step longer than `split_mm` (default 5 mm) is cut into
   `m = 4` pieces; shorter ones (99 % of pool steps) keep one piece at their midpoint. A step without a post-step
   time takes its pre-step time. Coverage (energy kept / energy deposited) goes in the report.
2. `deposit_pe`: expected PE and mean photon arrival delay at each read-out end from the design optics
   (`fom.sector_pe` at one point per deposit, normalised by the reference chord's dE/dx).
3. `make_pulses`: arrivals at one end closer than `merge_ns` join one pulse; the end's PE is shared binomially by its
   two SiPMs (`sipm = side + 2 x fiber`); each SiPM's count is Poisson; SiPM pulses below `zs_pe` (5.5 PE: the
   27.5 mV zero-suppression threshold over the 4.99 mV single-PE peak) are dropped; times fold into the bunch,
   gate to the digitisation window and shift by `t_offset`.
4. `find`: the stock coincidence finder (JAX tiers with the NumPy fallback) with the design's k and PE threshold.
   The finder has four layer slots per module: `respond` refuses a design with more than four layers.

`DesignResponse` holds the switches: `split_mm` (0: every step in `m` pieces), `cluster_mm` / `cluster_xy_mm` /
`cluster_ns` (deposit clustering before the optics, off by default), `zs_pe`, `sipms_per_end`, `pe_scale`,
`t_offset`. Measured on three mixed microbunches (nominal design, exact = every step in four pieces):

| Setting | Deposits | Expected PE (total) | PE per channel above 5.5 PE, 1-99 % | Host time |
|---|---|---|---|---|
| exact | 2.55 M | 1 | 1 | 1 |
| `split_mm = 5` | 0.65 M | +0.7 % | 0.93-1.27 (median 1.000) | 1/14 |
| `split_mm = 5`, clusters 10 x 2 mm, 2 ns | 0.53 M | +0.9 % | 0.90-1.32 | 1/14 |

Clustering is off by default: it saves little once short steps keep one piece, and averaging positions across a
counter moves light where the response has mm-scale structure near the fibres.

### Module swaps (`{"swap": ...}` in `--designs`)

A design entry `{"swap": {"modules": "R5.m0,E1.m0,...", "n_swap": n, "rep": {swap.Replacement fields}, "mixed":
"either", "ref_prism": [t, w]}}` scores a module swap (`design.swap`, `design.md` "Module swaps"): the stock CRV with
the first `n_swap` listed modules refilled inside their envelope. The chain is the one above on the swapped
geometry, with three swap pieces:

- optics: `swap.sector_pe` (scaled or native rectangles; native or reference-scaled prisms, `ref_prism` and
  `--native-lookup-dir`);
- cuts: each swapped module's own k and PE threshold (`swap.rules`);
- searches (`designmc.swap_searches`): a module grouped with its parent (rectangles with the parent's layer count)
  joins the parent's sector type. Any other is searched `alone` (its own sector type 1000+, its own k and
  threshold), on its parent's layer `slots` (`swap.slot_view`: layer j of N on slot floor(j N0 / N), the parent's
  type and k), or `either` (default): both searches, their coincidences united, since a bunch is vetoed when either
  fires (the swap figures of merit take the smaller P_miss of the two for the same reason). The slots search keeps
  only clusters with a hit in a slot-mapped module; `coinc_per_bunch` counts the clusters of both searches, so a
  coincidence on a module searched alone that the slots search also finds counts twice there (the report flags it,
  `coinc_counts_both_searches`); the ladder counts vetoed events and is not affected.
- more than 4 layers (layers split in depth): the stock finder combines at most 4 layers. A design sector with more
  gets the same rule over its own layers (`reco.coinc`: k of N, every slope pair within maxSlopeDifference; for 2-4
  layers exactly the stock checks), as the swap figures of merit search it. NumPy finder only (`--design-finder
  numpy`, the default); the JAX twin refuses such a design.

A swapped module's counters are numbered apart from its neighbours', so the finder's adjacent-counter PE sum does
not cross the module boundary (an approximation at the module edges).

Validity is per swapped module, in the report's `module_coverage`: `volume_inside`, the share of its new counters'
volume inside stock scintillator, and `energy`, the share of the stock deposits in its old counters that land in its
new ones. `in_scope` is `volume_inside` at least 0.98 for every swapped module and the global `coverage` at least
0.98 (`fastmc.SWAP_COVERAGE_MIN`). The pool steps hold scintillator deposits only: scintillator added where stock
had aluminium or air (more or thicker layers, prisms reaching into the absorber) holds none, and the aluminium's
secondaries are the stock ones, so those designs need new transport; the global `coverage` does not see them.
`energy` below 1 with `volume_inside` 1 is the design's own new gaps (narrower counters): their deposits are
dropped as in a segment gap, which is the design, so it is reported (`module_energy_min`) and does not set
`in_scope`. Below 0.90 (`fastmc.SWAP_ENERGY_INDICATIVE`) the design removes enough scintillator that the stock
showers no longer match it (as for fewer layers): the report sets `indicative`. Narrower rectangles, split layers and
prisms inside the stock layers are in scope.

## Analytic models (`models`)

`python -m crvfastsim.deadtime.models --runs RUNS.json --out SCORES.json` scores cheap deadtime models against the
per-design MC. Each model is calibrated per sector on the nominal design's MC (schema 1, so a change of k is carried
by the model, never read from a measurement): method F with `f_acc = 0.5`, pure k-of-N accidentals (`f_acc = 1`),
penetrating showers only (`f_acc = 0`), rate scaling by scintillator volume, and method F with `f_acc` fitted to the
other designs (leave-one-out). Scores on ratios to nominal: bias, spread, Spearman rank correlation and mean pull.
The models use the run configuration the reports record (they must all agree; `--rc`, if given, must match).

## Status

The ladder reproduction on the full stock sample, the per-sector and per-k calibration it produces for
`design.deadtime` (schema 2, `design.md`), and the fast reproduction from pool steps are in progress; numbers from
them are validation results.
