# Capacities of the resident CRV deadtime route

`mixing.deadtime_resident` runs the CRV response of the deadtime chain (`crvfastsim.deadtime.fastmc`'s mixed
microbunches) through `mixing.device_crv` in groups of `u` microbunches. A file here, named after its run
configuration, gives:

- `u`: microbunches per device group;
- `tiers`: padded step rows of a group mapped to the `device_crv` capacities of that tier. A group runs on the
  smallest tier that holds its steps.

| File | Run configuration | u | Tiers (step rows) |
|---|---|---|---|
| `run2_v09_mdc2025bj.json` | `run2_v09_mdc2025bj` (Offline v13_52_00 response, MDC2020 mixing law) | 4 | 720,896 and 1,310,720 |

## How `run2_v09_mdc2025bj.json` was made

- **Tiers.** The 60 % quantile and the maximum of the step rows per 4-microbunch group over 300 microbunches,
  rounded up to 65,536 rows.
- **Shared buffers.**
  - A discovery pass grew every flagged buffer from per-microbunch starting sizes.
  - Buffers with a demand counter then took 1.15 times the largest demand per group; the others stayed as grown.
  - Each tier scales the step-driven buffers to its rows, with a further 1.25 on the lower tier.
- **Per-block charge buffers** (`photon_blocks`, `substep_blocks`, one entry per charge block). 1.15 times each
  block's demand over the 300 microbunches, capped at the shared buffer. The top tier takes, block by block, at least
  the lower tier's width, so a group promoted for a per-block overflow fits there.
- **Both dtypes.** The file holds, key by key, the larger of the float64 and float32 sizes. With these sizes the
  300 microbunches ran without a promotion or a regrowth in both dtypes.
- **`binomial`** is `"stable"`. Kernel A's draws do not depend on the buffer sizes, so the per-block buffers give
  the same pulses as the shared buffers: 0 differing pulses over the 300 microbunches in both dtypes.

## Overflows

- Every buffer has an overflow flag, and an overflow never reaches the outputs.
- A saturated pulse plateau longer than the fit window stops the run: the full chain refits those waveforms on the
  host, which this route does not do.
- A group that overflows runs again on the next tier.
- On the top tier, the flagged buffers grow (up to 8 times per group) and the tier recompiles. A per-block charge
  buffer that overflows grows to 1.15 times the failed run's demand for that block, at most the shared buffer (which
  doubles when a block needs more), so the tier keeps the faster per-block path; with the stable sampler the pulses
  do not depend on the buffer sizes.
- A group with more steps than the top tier gets a new tier of 1.25 times its rows, with its step-driven buffers
  (including the SiPM cross-talk candidates) scaled from the top one.
- The run report counts the promotions, regrowths and new tiers (`route_stats`), the promotions and regrowths per overflow flag (`promoted_by`, `regrown_by`), gives each tier's capacities at the end of the run (`tier_capacities`): a run that regrew a buffer shows the size to put in this file. `route_stats.demand` gives, per tier, the largest demand of each charge buffer and of each block over the groups that ran on it, those that overflowed it included (the arrival demand only where the substeps fit): the input of a refit.
