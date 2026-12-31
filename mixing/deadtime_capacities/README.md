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
- **Per-block charge buffers** (`photon_blocks`, `substep_blocks`, one entry per charge block).
  - First fit: 1.15 times each block's demand over the 300 microbunches, capped at the shared buffer. The top tier
    takes, block by block, at least the lower tier's width, so a group promoted for a per-block overflow fits there.
  - Refit from a run of the route with the first fit: each block takes the larger of its width and 1.15 times the
    largest demand recorded on its tier (`route_stats.demand`, groups that overflowed included), with the same cap
    and the same top-tier rule. Of the 40 blocks, the refit raised 16 photon and 16 substep widths on the lower tier
    and 11 and 4 on the top tier, adding under 0.5 % to the summed widths. The shared buffers did not change.
- **Both dtypes.** The file holds, key by key, the larger of the float64 and float32 sizes. With the refit sizes the
  300 microbunches ran with one promotion (crv_photons) and no regrowth in each dtype; the first fit had 3 or 4
  promotions and 2 or 3 regrowths.
- **`binomial`** is `"stable"`. Kernel A's draws do not depend on the buffer sizes, so the per-block buffers give
  the same pulses as the shared buffers of the same tier: 0 differing pulses over the 300 microbunches in both
  dtypes.
- **Tiers and random streams.** In the SiPM stage's input each block's photons are padded back to the tier's shared
  `photons` width, and the thermal photons and the cross-talk candidates (`ct1`-`ct3`) follow them; the stage's
  draws depend on each hit's position in that input and on its length. A group that runs on another tier, or after
  its tier's shared `photons`, `thermal` or `ct1`-`ct3` buffer grew, therefore gets another random stream of the
  same law. A change of this file that moves a group between tiers changes that group's outputs: the
  refit moved 1 or 2 of the 75 groups (382 against 377 coincidences over the 300 microbunches in float64, 376
  against 372 in float32). A run with the same file, seed and inputs gives the same outputs.

## Overflows

- Every buffer has an overflow flag, and an overflow never reaches the outputs.
- A saturated pulse plateau longer than the fit window stops the run: the full chain refits those waveforms on the
  host, which this route does not do.
- A group that overflows runs again on the next tier.
- On the top tier, the flagged buffers grow (up to 8 times per group) and the tier recompiles. A per-block charge
  buffer that overflows grows to 1.15 times the failed run's demand for that block, at most the shared buffer (which
  doubles when a block needs more), so the tier keeps the faster per-block path. A grown per-block width does not
  change the pulses; a grown shared `photons`, `thermal` or `ct1`-`ct3` buffer does (another stream of the same law,
  see above).
- Each regrowth recompiles. `--block-headroom F` (opt-in) grows every block of the overflowing buffer to F times the
  largest demand recorded for it, at most the shared buffer (which grows as without it), so tails met one block at a
  time cost fewer regrowths; while the regrown tier is the top one the pulses are the same. `--save-capacities PATH`
  writes this file's tiers as the run left them after each batch (and when a batch stops on an overflow), for the
  next run to start from; tiers the run added are saved only with `--save-new-tiers`, since a tier without blocks
  above the old top turns its block overflows into promotions. A run from a saved file is another stream wherever a
  shared buffer grew, and with `--save-new-tiers` also where a saved tier stands in for one a fresh run would size or
  a block overflow becomes a promotion.
- With the compact SiPM input (`"sipm_input": "compact"`, `device_crv`; no shipped file sets it), `sipm_inputs`
  doubles on `crv_sipm_inputs` and scales with a new tier's rows.
- A group with more steps than the top tier gets a new tier of 1.25 times its rows, with its step-driven buffers
  (including the SiPM cross-talk candidates) scaled from the top one.
- The run report counts the promotions, regrowths and new tiers (`route_stats`), the promotions and regrowths per overflow flag (`promoted_by`, `regrown_by`), gives each tier's capacities at the end of the run (`tier_capacities`): a run that regrew a buffer shows the size to put in this file. `route_stats.demand` gives, per tier, the largest demand of each charge buffer and of each block over the groups that ran on it, those that overflowed it included (the arrival demand only where the substeps fit): the input of a refit.
