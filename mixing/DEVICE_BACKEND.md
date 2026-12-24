# Device-resident execution backend

`device_backend.Backend` implements resident source sampling, joint overlay and a
compiled response-kernel interface. `device_physics:model` now connects **physical
tracker digitisation and onspill CRV response through coincidences**, with all
intermediate packing on device. The original synthetic arithmetic model remains
available for infrastructure tests. Existing staged consumers and shared tracker/CRV
kernels are unchanged; `stream_backend.Backend` is still the default. Tracker track
reconstruction is not implemented here.

See [DEVICE_TRACKER.md](DEVICE_TRACKER.md) and [DEVICE_CRV.md](DEVICE_CRV.md) for
physical scope, explicit capacities and implementation-regression tests. Production
physics closure, dense-memory qualification and sustained large-job throughput are not
established by the small integrations.

## Execution boundary

Setup validates five complete frame pools and constructs flat CSR columns once,
then uploads pools, assets, seeds and donor state to one explicitly selected JAX
device. Host source snapshots also remain resident. Each batch uploads only three
scalars (ordinal, batch index, event count). One JIT entry point performs:

1. Beam-weighted truncated lognormal intensity and four conditional Poisson draws.
2. Sequential wrapping donors, inclusive initial skips once, persistent cursors.
3. Joint truth/tracker/CRV overlay, stable source order and lossless particle,
   parent and generator reference remapping.
4. The supplied array-only response kernel, with separate tracker/CRV RNG domains.

Intermediate arrays remain device arrays. Nested host callbacks are rejected from
the traced program; implicit transfers are disallowed during dispatch. There is
one explicit terminal `jax.device_get` call for output, sampling receipt and errors
(not necessarily one hardware DMA operation). Host code only compacts final output,
serializes sampling/ROOT files and validates persisted entries. Setup, Python batch
control, scalar dispatch, synchronization and filesystem I/O are not on the GPU.
XLA implementation-internal scheduling is not certified by this Python-level test.

`JAX_ENABLE_X64=1` is required. Full original uint64 identities, including values
above 2**63, are distinct from contiguous realization ordinals. RNG uses JAX keys
with both halves of uint64 seed and batch index folded in; it is not NumPy/stock
byte replay. Changing batch shape changes the realization. Finite source reuse
still does not supply new independent physics events.

## Bounded buffers and failure behavior

Sizes measured for the Run 1A mixed configuration are in [capacities/](capacities/README.md).

A JSON capacity file explicitly sets `max_donors` per event per stream and `rows`
for every collection. The optional `response` object is required by the physical
factory and contains separate `tracker` and `crv` capacity dictionaries. The compiled graph uses fixed shapes and masks, including
for a partial final batch. Donor, collection, aggregate-row and response overflow
flags reject the entire batch before its ROOT/sampling output or cursor commit.
There is no accepted truncation and no NumPy fallback. A failed run has no successful
summary. Retrying a write failure needs a fresh output directory; existing output
files are never overwritten by the backend.

`response.output.tracker_rows` (optional) bounds the tracker digi rows downloaded per batch. The tracker table is
padded to `straws x pairs_per_straw` rows (2.2 M at batch 256, about 7 % of them digis) and sorts its digis first,
so the device hands the host only the leading `tracker_rows` rows: the same files, and for a batch of 256 a terminal
transfer of about 90 MB instead of 350 MB (the tracker part 30 MB instead of 290 MB). A batch with a digi past them is rejected
(`response/output/tracker_rows`, demand and capacity named); the demand is in the batch usage for
`mixing.device_capacity`. Without the key the full padded table is downloaded, as before.

The shapes bound expanded arrays, not total memory: resident host/device pools,
receipts, JAX executables and workspaces also cost memory. Capacities have not been
qualified for dense production pileup. Choose them explicitly, not from this tiny test.

## Response factory contract

`--backend mixing.device_backend:Backend` selects its own `Source` automatically.
`--device-kernel module:factory` is mandatory; no physical kernel is silently chosen.
Use `mixing.device_physics:model` with the existing manifest/timing/conditions/optical
assets for physical processing. This factory validates full-ID timing at setup,
gathers it by device signal indices, and joins CRV PDGs by remapped particle identity
on device. It emits the familiar tracker d_sid/d_tdc0/1/d_tot0/1/d_pmp/d_flags/d_nadc/
d_adc schema, not an incompatible flattened TDC-pair branch.
The factory is `factory(args, source, layout)` and returns an object with:

- `kind`: `synthetic` or `physics`; synthetic requires `--synthetic`.
- `support`: implemented stage names. The arithmetic fixture advertises only
  `synthetic_tracker` and `synthetic_crv`; the physical factory advertises
  `tracker_digis` and `crv_reco`. Neither supplies `track_reco`.
- `metadata`: honest model provenance and `scope`.
- `assets`: a numeric-array pytree, uploaded once.
- `apply(batch, assets, crv_key, tracker_key) -> (output, error_flags)`: pure JAX,
  no callbacks, host compaction or data-dependent Python control flow.

Batch carries fixed-size `keys`, `event_mask`, `ordinal`, `size`, and per-collection
`columns`, `event`, `mask`. Invalid lanes must not contribute. Output has `tracker`,
`digis`, `pulses`, `clusters` tables, each with `mask` and dense `ev`, plus `timing`
(mc_pbtime/reco_pbtime/event_length). Tracker columns become jagged `d_*` branches;
ADCs are flattened per event. CRV digis use a fixed ADC width. Error flags are checked
before writing. Additional track-reconstruction event tables are not implemented
in this adapter; requesting `track_reco` is rejected.

## Occupancy output (opt-in)

`--device-output occupancy --occupancy-geometry GEOMETRY.json` (default `root`) keeps the
analysis output on the device too. Inside the same compiled batch, `device_occupancy.reduce`
turns the masked detector tables into dense per-event arrays: straw digis per tracker plane
(36), reconstructed CRV pulses per sector (bar map with the `counts.py --geometry` contract),
and CRV digi and coincidence-cluster counts. The terminal transfer then carries only these
arrays, the event identities, the error flags and a compact sampling receipt: per-donor
arrays are dropped because sequential donors follow from the per-stream counts and the
initial cursor. Each batch writes `sampling.{json,npz}` and `occupancy.npz`; no detector
digis, ADC samples or pulses are persisted, and `fast.root` is not written. The run's census
check verifies identities and realization ordinals from `occupancy.npz`.

`python3 -m mixing.device_occupancy RUN --stock counts.npz --selection TEXT --out NEW.npz`
pairs the measured batches of a finished run with saved stock counts by full event ID
(`counts.align`). Run exactly one pool population of measured events, so that each signal ID
appears once. `mixing.device_bench` wraps the same backend as entry points for the shared
warm-rate timer (`mu2efastsim.bench`). Tests: `test_mixing_device_occupancy.py`, and in
`test_mixing_device_physics.py` the same stream with both outputs must give identical counts.

## Pipelined output (bench default)

Serially, each batch is dispatched, waited for, downloaded, checked and written before the next one is dispatched,
so the host transfer and the ROOT write sit between device steps. `--device-pipeline` (stream benchmark; off by
default there) or `"device_pipeline"` (bench configuration; **on by default**, `false` for the serial loop) uses `Backend.dispatch(request)` and `Backend.collect(handle, dir)`:
- batch k is downloaded, checked and written on one worker thread while the main thread dispatches batch k + 1.
  A GPU execution holds its calling thread (XLA reads while-loop predicates back), so the overlap needs the thread;
- the source and the device state advance at dispatch, so the batches, keys and outputs are those of the serial
  loop;
- a rejected batch still raises, in `collect`, and stops the run;
- two batches' outputs are on the device at once.

`--device-pipeline-writers W` (stream benchmark; default 1) or `"device_pipeline_writers": W` (bench configuration;
**default 3**)
collects up to W batches at once, each on its own worker thread: batch k + W is dispatched once batch k is written.
Each batch writes its own files, so the files are those of one writer; ledger rows stay in dispatch order. The ROOT
compression (zlib) runs outside the Python lock, so writers overlap the write, which with full digis takes longer than
the device step once that is under about 0.35 s per batch of 256. W + 1 batches' outputs are on the device at once.

Per-batch metrics then report `wait_transfer_and_write_s` instead of separate device and transfer times.

`"device_pipeline_processes": P` (bench configuration; default 0) writes each collected batch in one of P spawned
writer processes (`mixing.device_writer`) instead of the collecting thread, so the host share (compaction, receipt,
ROOT serialization) leaves the dispatching interpreter. The batch's host arrays go to the writer in one shared-memory
block, each batch's device-to-host copy starts at dispatch, the valid rows are taken by slicing when they come first,
and a batch with every row valid is not copied again. The files are those of the serial loop. With the device step
under about 30 ms per batch (the premixed pool with the signal library at batch 1,024), full-digi ROOT output needs
P = 6-7 and 8 host cores to keep up; with fewer the run is host-bound. Each writer thread waits on one process, so at
most W processes work at once: P needs `device_pipeline_writers` W >= P (refused otherwise), and it needs
`device_pipeline` (refused without). The pool lives as long as the backend (its processes exit with the interpreter);
a writer that dies fails its batch and every later one, which stops the run as a rejected batch does. Shared memory
holds up to W batches' host arrays at once (about 0.1 GB per batch of 1,024 events with full-digi output), so
`/dev/shm` needs that much room.

The tracker ADC samples, most of the full-digi bytes, cross from the device as uint16 and are written as uint32
(`d_adc` keeps its type and values): the tracker clips them to [0, maxADC] (12 bits), and a valid row outside the
uint16 range rejects the batch (`response/output/tracker_adc_range`; occupancy output, which takes no ADC to the host,
skips the check). Other ADC dtypes (the synthetic model's int16) are written as they come. The writer checks finiteness on float columns
only and skips the by-event reorder when the tracker rows already come by event (they do). The files are unchanged.
Measured on one 80 GB A100 (8 cores, batch 1,024 with the premixed pool and the signal library, lz4, 6-7 writer
processes; decoded arrays identical): float64 10,100-10,600 events/s before, 11,700-13,100 after (six runs on
three nodes); float32 10,600-11,000 before, 11,500-12,300 after.

## Device-side loops (core `MU2EFS_DEVICE_LOOPS`, on for this workflow)

The batch step runs many short device loops (tracker electronics crossings and saturation, CRV SiPM and pulse
fits). By default XLA runs each `lax.while_loop` and `lax.cond` from the host, one predicate read-back per
iteration. Core `devloops.py` makes XLA run them inside its GPU command buffers. It is chosen per workflow
(`MU2EFS_DEVICE_LOOPS=auto`, the default: on for W6, selected by `Backend` and by the bench's `--workflow mixing` / `W6`; `MU2EFS_DEVICE_LOOPS=0` or the bench's
`--device-loops off` turns it off, before JAX starts, so it is an environment or command-line setting, not a
configuration key).
It changes the launches, not the computation: over full development and held-out passes at batch 256 the output
files are identical with and without it (CRV float32 and float64, float32 tracker; exact and reuse capacity files).
On one batch of 256 (A100) the device step falls from 0.45 to 0.42 s (CRV float32) and from 0.49 to 0.46 s (CRV
float64). The precision provenance records the setting.

## Concurrent graph regions (core `MU2EFS_GRAPH_CONCURRENCY`, on for this workflow)

A batch step is tens of thousands of GPU kernels, most of them a few microseconds long (loop bodies, small
reductions), and XLA records each command buffer as one chain of them. Core `devloops.py` also appends
`--xla_gpu_graph_enable_concurrent_region=true` (chosen per workflow like device loops: on for W6 and the CE
chain, off for the workflows where it is not measured faster; `MU2EFS_GRAPH_CONCURRENCY=0` or the bench's `--graph-concurrency off` turns it off, before
JAX starts): kernels that do not depend on each other become parallel branches of the graph and share the GPU. XLA
keeps its own dependencies, so the results are the same: over full development and held-out passes at batch 256 the
output files are identical with and without it (CRV float32 and float64, float32 tracker; exact and reuse capacity
files).

Rate with it (A100, batch 256, 2,560 events, fresh inputs, full output, two writers; two runs each, alternating on
one node):

| capacity file | CRV float32 (ev/s) | float64 (ev/s) |
|---|---|---|
| exact | 640 / 642 -> 689 / 690 (x1.07) | 615 / 618 -> 662 / 662 (x1.07) |
| reuse | 998 / 1012 -> 1026 / 1041 (x1.03) | 885 / 866 -> 933 / 940 (x1.07) |

The device step of the reuse file falls from 0.208 to 0.195 s (CRV float32); its rate is then held back by the
writers (0.33 s of transfer and write per batch each): with three writers it is 1,111 / 1,126 ev/s against 1,056 /
1,034 with two, on the same node.

## Output compression (ZSTD 1 in the bench by default)

`stream_benchmark` writes ROOT output with uproot's default compression (ZLIB level 1) and adds the benchmark tree in
a second open of the file. `--output-compression zstd1|lz4|none` (stream benchmark) or `"output_compression"` (bench
configuration; **default `zstd1`**, `null` for ZLIB 1) writes every tree in one open with that compression: the
decoded trees and branches are the same, but the file bytes differ.
On one real batch of 256 mixed events with full digis, the write takes 0.25 s with ZLIB 1 (5.4 MB), 0.10 s with
ZSTD 1 (4.9 MB), 0.08 s with LZ4 (7.1 MB) and 0.05 s uncompressed (15.8 MB).

Bench rate, A100, batch 256, 2,560 events, fresh inputs, two writers, concurrent graph regions on; ZLIB 1 against
ZSTD 1 (and ZSTD 1 against LZ4), two runs each, alternating on one node:

| capacity file | CRV float32 (ev/s) | float64 (ev/s) |
|---|---|---|
| exact | 709 / 718 -> 755 / 754 (x1.06) | 660 / 659 -> 693 / 692 (x1.05) |
| reuse | 1018 / 1012 -> 1197 / 1200 (x1.18) | 932 / 936 -> 1060 / 1057 (x1.13) |
| reuse, LZ4 against ZSTD 1 | 1228 / 1235 -> 1245 / 1245 (x1.01) | 1063 / 1063 -> 1075 / 1072 (x1.01) |

LZ4 is barely faster and its files are larger, so the bench uses ZSTD 1.

## Premixed background pool (approximation, off by default)

`mixing.device_premix`, enabled by a `premix` block in the response capacities; the opt-in file
`capacities/run1a_mix1bb_batch256_premix.json` is the batch-256 default with `tracker_reuse` replaced by it. It is
refused together with `tracker_reuse`, with CRV `thermal_counters: "all"`, with a stream subset and with
`events_per_shift` below the batch size. Without the block nothing changes: same keys, shapes, outputs and receipt
version 2. Its sizes are the measured maxima times 1.3-1.6 (`crv_compute` stays a first estimate: no touched FEB
was seen); its fidelity against stock is below.

- **Setup** (`device_premix.build`): for each distinct signal `mc_pbtime`, P background events (`events_per_shift`,
  raised to the first value coprime with every shift's signal count, so a (signal, pool) pair repeats only after P
  signal passes) are drawn by the usual sampler with no primary (`sample_overlay(primary=False)`), with donor cursors
  and an RNG domain of their own (`premix_seed`, default `tracker_seed`). Each is digitised at its shift: the exact
  tracker with the digital dead time off and the TDC window widened by ten ROC-jitter sigmas, and the CRV adapter
  with `reco_pbtime` 0. Per pool event the pool keeps a 72-byte donor descriptor (intensity, four counts, the first
  donor of each stream), the per-panel unit ROC jitter, the tracker digis (CSR by pool event, in output order, with
  analog times and the dead-time clock) and the CRV digis, pulses and coincidence clusters. `premix_table` saves it
  (`mixing.device_premix_table`, keyed like the reuse table, opt-in tracker electronics levels included, plus the
  CRV adapter, all four donor pools and the sampling law; bench configuration `premix_table`, stream benchmark `--premix-table`);
  `python3 -m mixing.device_premix_table build CONFIG OUT --shifts ...` makes it once.
- **Per batch:** `select` gives each signal event the next pool event of its shift (per-shift cursors in the backend
  state); the overlay is replayed from the descriptors (`sample_overlay(given=...)`: no draws, the donor cursors do
  not move), so the truth join and the receipt describe the background actually used.
  - Tracker: the touched straws (a primary step, or any step on a read-all straw) go through a resident tracker with
    the `compute` capacities, over the primary and pool-donor steps on them, with the batch key. Every other straw
    takes the pool event's digis: TDC moved by the event's ROC jitter less the pool event's (`event_jitter`), then
    the event's window and digital dead time, then the merge into the tracker's output order.
  - CRV: every FEB with a channel on a counter that has a primary step is recomputed whole, over all steps on its
    counters, by the CRV adapter with the `crv_compute` capacities, so each FEB keeps one phase. Every other channel
    takes the pool event's digis and pulses (pulse times plus the pool's `reco_pbtime` less the event's). The pulses
    are re-sorted and `idx` rebuilt. The recompute is skipped on the device when no FEB of the batch is touched.
    Coincidences: `"recompute"` (default) runs the full adapter's finder over the merged pulses.
    `"copy_if_untouched"` copies, in a batch with no touched FEB, each event's pool coincidences (absolute times plus
    the pool's `reco_pbtime` less the event's, rows in the finder's order) and runs the finder otherwise. The finder
    uses time differences only, so the copy equals the recompute to rounding. It needs a pool with its
    coincidences (every pool built with a CRV adapter that makes clusters has them). Gain over `"recompute"` at batch
    256 (one 80 GB A100, same job): +12 % events/s in float32, +1.5 % in float64.
- **Receipt** version 3 adds `pool_shift`, `pool_index` and `donor_start` per event; intensity and multiplicities
  are the pool event's, and the stream selections carry no `initial_cursor` / `next_cursor` (the replay neither reads
  nor moves the donor cursors). The compact receipt keeps them (the donors follow from `donor_start` and the counts).
- **Overflow flags** (each rejects the batch): `response/tracker/premix/{touched_straws,copy_rows}`,
  `response/tracker/premix/compute/<flag>`, `response/crv/premix/crv_copy/{digis,pulses}`,
  `response/crv/premix/crv_compute/<flag>`, the usual coincidence flags and, with `"copy_if_untouched"`,
  `response/crv/premix/crv_copy/clusters`.
- **Fidelity cost.** Each background is used N / (shifts x P) times over N events: x20 at 10^6 events with
  P = 10,000 and five shifts, x4 with P = 50,000. The background-driven variance of sums grows by about that factor,
  and the high-intensity tail is sampled only P times per shift. Touched straws and FEBs take fresh draws, so one
  pool event gives different digis there on different signal events. Fresh-input bench passes share the pool, so the
  pool seed is part of the realization.
- **Before sizing**, measure the touched demand on the default path: `premix_census: true` in a bench configuration
  (or `python3 -m mixing.device_premix census CONFIG OUT.npz`) writes per signal frame the primary straws, primary
  read-all straws and touched FEBs, and per donor frame the read-all straws.
- **Device memory**: about 34 KB per pool event (tracker digis about 30 KB), 1.7 GB for 5 x 10,000 events. The
  pool's integer tracker columns are stored narrow (event and straw ids and TDCs as int32, TOT as int16, ADC samples
  as int16; range-checked, cast back on every read, so exact); the analog times and dead-time clocks keep their
  floats, so the copied digis' window and dead time are exact. The build itself peaks far higher: a batch-2,048 build
  did not fit in 80 GB.
- **Signal library** (`"signal": "library"`, opt-in, an approximation; default `"compute"`). At setup each signal
  frame's primary is digitised alone, once, with the exact tracker as the pool is (digital dead time off, window
  widened by the ROC-jitter margin, at the frame's own `mc_pbtime` and length; RNG domain of its own). Per batch the
  event's library digis and its pool event's digis are merged: each takes the event's ROC jitter in place of its
  own, then the event's window and the digital dead time run over the union of both sources on each straw. No
  tracker digitisation is left per batch. Cost: a straw hit by both the primary and the background keeps the earlier
  of the two digis (dead time) instead of the digi of the summed waveform, and a signal frame's digis are made once and
  repeat on every event that draws the frame (only the ROC jitter is new): about N / 2,741 times over N events with the
  Run 1A signal pool (365 at 10^6), where the `"compute"` level digitises the primary afresh each time; the held-out
  check used each frame once, so it does not measure this. The union's dead time keeps up to 2 x `pairs_per_straw`
  digis on a straw (the pool's and the library's), which the exact tracker cannot give. `readall`, `touched_straws`
  and `compute` are still validated but unused with the library. `library_rows` is the library digis
  copied per batch (overflow flag `response/tracker/premix/library_rows`); the library holds about 31 digis per
  signal frame. Measured on one 80 GB A100 (same job; three warm passes, median), at batch 512 +8 % events/s in
  float32 and +10 % in float64 over the premixed pool alone, and at batch 1,024 with 6-7 writer processes and 8
  cores 10,100-11,800 events/s with full-digi ROOT output (lz4) in both dtypes, about 1,000-1,160 times one stock
  core (98.2 ms per event). Fidelity on the held-out subrun (2,720 events, three pileup realizations, chi2/ndf
  against stock; floor = stock reseeded): digi totals within the floor (ratio 0.986-1.005); ADC peak index 19-44
  (floor 7-11), ADC sample shape 144-242 (floor 128-151), TDC1-TDC0 76-156 (floor 75-89) in one or more
  realizations.
- **On one CPU core** (Xeon Gold 6248, `device_platform: "cpu"`, serial loop, XLA single-threaded,
  `run1a_mix1bb_batch256_premix_library.json`, the pool built once on a GPU and loaded with `premix_table`, lz4
  output counted): 240 events/s in float32 and 225 in float64, about 23 and 22 times one stock core and 36-39
  times the default chain on the same core; peak memory about 17 GB. Setup is about 10 minutes, most of it the
  signal library build (7-8 minutes on that core). The held-out check above, repeated on the CPU with a pool
  per realization, gives the same picture: digi totals 0.991-1.017 (floor 0.992-1.018, all within 0.1 sigma of
  it), planes, TDC0 and TOT within the floor; ADC peak index 12-43 and TDC1-TDC0 64-154 as on the GPU; ADC sample
  shape 148-277 (one realization above the GPU's 242; the pool draws its events a batch at a time, so the batch-256
  pools are other background realizations than the GPU check's batch-1,024 ones, and the two ranges compare
  realizations, not devices). On one core the remaining batch time was then mostly sorts: the CRV truth join over the
  replayed particles (about 43 %; see the truth join in touched batches below) and the merge of pool and library
  digis (about 19 %).
- **Lean replay** (exact, always on with the premixed pool). The overlay replay gathers no rows nobody reads: gen
  never, the particles only where the CRV truth join runs, the tracker steps never with the signal library (its digis
  come from the pool and the library). Row counts, capacity flags and the sampling receipt are as before
  (`device_source.sample_overlay(defer=...)`, `materialize`). XLA already dropped the gathers nothing read; what this
  changes is where the particle gather runs (with the truth join below).
- **Truth join in touched batches** (`"truth_join": "touched"`, exact; default `"always"`). The CRV steps' particle
  join, which only the touched-FEB recompute reads, runs inside it: a batch with no touched FEB skips the join (and
  the particle gather). The donors' steps were joined at the pool build; a primary's particles are then checked
  (`truth_pdg`) only in batches whose primary reaches the CRV. The same outputs; faster on one CPU core, where the
  join is the largest sort, and set in `run1a_mix1bb_batch256_premix_library.json`; on a GPU the conditional costs
  more than the join (measured 13 % slower), so the GPU files keep `"always"`.
- **Saved signal library** (`premix_library`, stream benchmark `--premix-library`, exact): the library is loaded from
  the path if it exists, else built and saved there (`mixing.device_premix_table.obtain_library`), keyed by the seed,
  the signal pool by content, the signal frames' `mc_pbtime` and length, the tracker conditions and float, and the
  build's tracker capacities and batch size, and any opt-in tracker electronics level. Loading skips the build (7-8
  minutes on one CPU core, about a minute on a GPU). A library built on one device loads on another and then holds the
  builder's digis (bit-identical to a local build on the same platform and JAX build), as a saved pool does.

## Reproducible synthetic integration

From the umbrella with JAX/uproot/awkward dependencies installed:

```bash
JAX_ENABLE_X64=1 python3 -m mixing.device_synthetic --platform gpu --out NEW_PATH
```

For CPU development use `--platform cpu` explicitly; GPU selection never silently
falls back. The fixture creates five sparse pools including empty events, parents,
reused donors and IDs above 2**63. Synthetic response is channel-wise energy summing,
random arithmetic, masked ADCs and fake pulses/clusters—not detector physics.
The runner writes four warm-up events, then 13 measured realizations in batches
4/4/4/1 and rereads every finished census and ordinal. Its numerical rate is only a
fixture measurement and must not enter production comparisons or slides.

## Validation completed 2026-11-06

- Local actual-JAX tests compare every valid overlaid column and event assignment
  against the existing independent host overlay using the device-selected donors.
- Coverage includes repeat-output equality, continuation, all-empty events, partial
  tails, >2**53 ordinals, signed/unsigned sparse keys/channels, rejected capacities,
  no state commit on failure, nested callback rejection and physical-stage refusal.
- An additional test loads real tiny ROOT sources through the default device source
  factory and runs the complete persistent runner. No GPU mock is used in these tests;
  their execution device is CPU.
- GPU arithmetic integration: **exit 0**, NVIDIA RTX A6000, two host CPUs,
  16 GiB request. Real CUDA graph execution, four warm-up plus 13 measured
  entries, all finished outputs verified. Whole subprocess 17.036 s.

Physical response was subsequently ported; the arithmetic test alone does not
validate that port. Reconstruction, physical closure, representative dense memory
behavior and production-scale throughput remain **not validated**.

## Physical-kernel integration

`mixing.device_integration` runs the physical adapters on artificial joint sources,
with an existing onspill tracker conditions NPZ and the stock CRV single-PE template.
CRV geometry/calibration/optical probabilities are explicitly synthetic; tracker
steps are placed using the loaded geometry. It is not a detector-accuracy sample.

```bash
JAX_ENABLE_X64=1 python3 -m mixing.device_integration --platform gpu --out NEW_PATH \
  --tracker-conditions SAVED_CONDITIONS.npz --template singlePEWaveform_v3.txt
```

Default: two warm-up events, five measured (2/2/1), all completed ROOT censuses
verified, all four detector outputs required nonempty across the run. An extra
same-device physical tracker check compares against the old staged driver outside
the measured interval. `integration_check.json` is written only if this succeeds.
The fixture's numerical rate is not a production throughput result.

Physical integration result (2026-11-06): **exit 0**, RTX A6000 (49,140 MiB),
two CPUs/32 GiB requested. Seven persisted events including warm-up:
**9 tracker digis, 95 CRV digis, 95 pulses, 6 clusters**. Same-device tracker
reference: five events/three digis, all integer columns exact, maximum analog-time
difference **0**. Whole subprocess 241.710 s includes compilation, all outputs
and the extra staged comparison. No production-rate interpretation is attached.

An initial GPU attempt stopped during compilation when the transfer guard caught
captured tracker condition arrays being downloaded, before output. Explicit operand
lifting fixed that without relaxing the guard. The malformed-PDG guard and its regression
tests postdate the successful GPU snapshot; valid integration PDGs are unchanged.
No shared detector kernels or shared tracker files were edited by the device port. The separate
CRV onspill dependency supplies the opt-in timing, waveform gate and thermal hooks.
