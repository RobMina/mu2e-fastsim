# CRV module design points (`crvfastsim.design`, workflow W9)

Opt-in package that scores a parametric CRV module design on the sector layout of a stock counters file (Run 2:
`crv_counters_v10`), for design optimisation (e.g. a Mu2eBO study). Nothing else in `crvfastsim` imports it, and no
default of the cosmic chain changes.

```bash
python -m crvfastsim.design muons GEN.root ... --out muons.npz            # CE-like proxy muons from CRY gen tables
python -m crvfastsim.design geometry --design '{"tilt_deg": 15}'           # build and summarise a design
python -m crvfastsim.design gaps --design '{"layer_offset": 30}' --placed --tie-walls   # gap census vs stock offset
python -m crvfastsim.design evaluate --design design.json --muons muons.npz --dtype float64 \
    [--lookup-dir DIR] [--calibration deadtime.json] [--kappa K] --out metrics.json
python -m crvfastsim.design closure --muons muons.npz --dtype float64 --lookup-dir DIR \
    --photon-map DIR/photonMap.root --mode mean|sampled --out closure.json    # optics model vs the full chain
python -m crvfastsim.design stockcmp STOCK.root ... --dtype float64 [--design D] [--gen GEN.root ...] \
    [--geometry-check] --out stockcmp.json                                    # paired comparison with stock
```

`--compile-cache DIR` (before the subcommand; `evaluate`, and `muons` in its device modes, `--device-cry` or `--world
--transport jax`: the subcommands that compile device kernels; any other is an error) turns on JAX's persistent
compilation cache (`crvfastsim.compile_cache`, from `hepsimkernels.device.compile_cache`): a later run on the same
device model and JAX/jaxlib version reads the compiled kernels instead of compiling them, with the same outputs.
`--compile-cache-by-device` keeps one subdirectory per device model and version, so a cache shipped with a job holds one
card type's executables (another model reads nothing from it). With the option the output JSON (for `muons`, its stdout
summary) gets a `compile_cache` record: the cache settings (the cache directory's absolute path among them), whether the
run started cold (an empty directory) or warm, and the run's cache lookups, hits, misses, writes and compile seconds (a
cache read included). A cache from the job environment (`JAX_COMPILATION_CACHE_DIR`) is used too, with JAX's own
thresholds (kernels that compile in under a second are not cached unless `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS` is
set), but its record goes to stderr only, so outputs are unchanged.

The optimiser's kit task `crv_design` (one design point per job), the paired scan driver and the tiling figure live in
[mu2e-crv-design](https://github.com/RobMina/mu2e-crv-design) (`crvdesign.kit.task`, `crvdesign.scan`, `crvdesign.plotting.tiling`), which registers the
task with fastsimkit through the `mu2efastsim.kit_tasks` entry point. "Kit" below means that task.

## Design knobs (`module.Design`)

| Key | Meaning | Default |
|---|---|---|
| `n_layers` | scintillator layers per module | stock (4) |
| `thickness`, `width` | counter cross-section [mm] | stock (19.80, 51.34) |
| `max_length` | longest counter [mm]; longer sectors are split into equal segments (`segment_gap` between them), each with its own SiPMs | 0 = stock lengths |
| `absorber`, `absorber_material` | passive absorber in every gap between layers [mm]; `G4_Al`, `MildSteel`, `G4_Pb`, `G4_POLYETHYLENE` | stock (9.525 mm Al) |
| `tilt_deg` | rotation of each module about its counter length axis, i.e. the angle between the module normal and the stock normal | 0 |
| `fiber_diameter` | WLS fiber [mm] | stock fiber of each sector |
| `counters_per_module` | counters per layer and module | stock (16) |
| `coincidence_layers` | k of the k-of-N layer rule (at most the layer count of every sector) | stock: N minus the stock spare layers (3 of 4, 4 of 4 where stock asks for all four) |
| `spare_layers` | instead of `coincidence_layers`: k = N - spare_layers in every sector (follows per-sector layer counts) | unset |
| `pe_threshold` | PE per layer and read-out end for a hit, every sector | stock threshold of each sector (8 PE in Run 2) |
| `layer_offset` | across-bar offset of one layer from the next [mm] (below) | stock `crs.layerOffset` (42 mm), scaled with `width`, `n_layers` |
| `layer_shifts` | per-layer offset pattern instead: shift of layer j from layer 0 along the offset direction [mm], first entry 0 (below) | `j x layer_offset` |
| `profile` | counter cross-section: `rect`, or `triangle` (interleaved prisms, below; needs `table_mode` native) | `rect` |

The default `Design()` reproduces the stock bars exactly (`module.to_crv_geometry` against
`geometry.from_offline_config`, tested). Modules are re-tiled to cover the stock sector extent. Tilted modules are
louvers: the pitch is the projected module width plus the module gap, so every line along the stock normal meets a
module; at small tilts the pitch grows until neighbours do not overlap. In sector-local coordinates every bar is an
axis-aligned box, so crossings use the core slab method.

Tilt needs no change to Offline and no per-layout table: the response of a counter is read on the muon state in
the counter's local frame (entry and exit point, path), so a tilted module is the same local problem as an untilted
one seen by a rigidly rotated muon (tested). This is the same rule as the component libraries of the fast chain:
bin on the entrance state in the component's frame, never on a global detector configuration.

### Triangular counters (`profile="triangle"`)

Isosceles prisms, base `width` along the gap direction, height `thickness` along the layer direction, one fiber at
the centroid, alternately apex up and apex down every width / 2 with no gap, so a layer is a solid slab of
scintillator and a track crosses about two prisms in each layer. A module holds twice the stock counter count by
default (the stock module width and channel count: one fiber per prism against two per rectangle); the placed
layout tiles with the prism module pitch ((counters + 1) x width / 2 plus the module gap). Bars keep their bounding
boxes for the slab crossings, the placement and the FEB boxes; `veto.clip_prisms` clips each chord to the prism.

The layer response is the existing same-plus-adjacent sum: the two prisms a track crosses in a layer are neighbouring
counters, and the finder adds the PE of a counter and its neighbours, so the layer PE per end is their sum (no
per-counter threshold, which would lose the light split between the two prisms). The finder's slope test uses one
position per layer: for prisms (no stock finder exists) it is the PE-weighted mean of the crossed prisms' centres
(`FomConfig.prism_finder_positions="weighted"`, as prism detectors reconstruct it); the stock most-lit-counter rule
(`"most_lit"`) jumps between the several prisms an inclined track crosses and fails the slope cut far more often. For
rectangles the default is that stock rule; `FomConfig.rect_finder="any"` searches as `CrvCoincidenceFinder` does:
every subset of at least k layers and every combination of one crossed counter per layer (those reaching the PE
threshold on one end, plus the most-lit) for one that passes the slope tests. Narrow counters need it: a shallow
track crosses three or four 25 mm counters per layer and the most-lit one jumps between them (module swaps use it).
`interlock=True` continues the prism pattern across module, filler and closed-up sector boundaries. Cost: a prism has half its box's
scintillator, one fiber and one channel per read-out end. Deadtime: the prism volume and half-base area enter the
singles and correlated terms; the model is not calibrated for prisms (nor in k). Offline has no triangular counter:
the placed counters text describes the module boxes only.

## Figures of merit (`fom.evaluate`)

| Metric | Definition |
|---|---|
| `inefficiency` (+ `_err`) | mean over the muon sample of P_miss = prod over sectors (1 - P_coinc); P_coinc = P(at least k of N layers have a read-out end with at least the sector's PE threshold), Poisson about the expected PE (same-plus-adjacent counter sum), k = N - (4 - stock required layers); muons that cross no counter count as missed (`uncovered_fraction`); per sector, each muon is assigned to its highest crossed sector |
| `deadtime_rate_ratio`, `deadtime` | rate model (below); `deadtime` only with a calibration file |
| `coincidence` | per sector, the rule used: "k of N, threshold PE" |
| `ly_margin` | min over sectors of the design's minimum light yield along its longest counter (better end, normal incidence, aged by `aging_c1`) over the nominal design's (aged by `aging_ref`) |
| `cost`, `cost_rel`, `cost_terms` | scintillator volume [m^3], channels, absorber mass [t], fiber length x diameter^2 [m mm^2], each over the nominal design; `cost` is their mean |
| `inefficiency_pe` | with `FomConfig.extra_pe_thresholds`: the inefficiency, its error and per-sector split at each listed threshold (one value in every sector), on the same crossings and expected PE; the other metrics stay at the design's thresholds |
| `inefficiency_pe["<thr>|<arm>"]` | with `FomConfig.finder_arms`: each threshold ("design" or the value) with a finder variant on the same crossings: `corrected` subtracts the design's per-layer departure from the stock uniform offset (`fom.finder_x_correction`, along offsetDirection projected on the finder's x axis) before the slope tests: a diagnostic, not a better finder (it removes the shift for muons that hit the same counter index in every layer but biases the interior crossings, whose hit counters already follow the track; for uniform offsets below 42 mm it scores worse than the stock finder); `off` drops the slope and cluster-PE cuts (k-of-N only, a lower bound); `nospread` drops only the slope-difference cut; `slope:SEC=MIN:MAX[,...]` replaces those stock sectors' slope windows on top of `FomConfig.slope_windows` (as the kit's `slope_windows`, fillers included); `line` / `stock` select the slope test (line slope test below; default `FomConfig.finder_slope_test`); words combine with `+` (`corrected+slope:T3=-6:6`, `slope:T3=-6:6+nospread`, `line+slope:T3=-6:6`; `off` stands alone; `corrected` and `nospread` only with the stock test; `fom.parse_finder_arm`) |
| `p_miss` | with `FomConfig.keep_p_miss`: P_miss per muon (float32, NaN for muons that stop) per threshold label, for paired comparisons (not JSON) |

**Paired scans (`crvdesign.scan`).** Every point of a list is scored in one job with the kit job's set-up, at the design thresholds and at `--pe-thresholds`; each point gets the paired difference
mean(P_miss - P_miss_ref) and its standard error against each reference point (`--refs`). The points share the muons,
so the paired error is much smaller than the combined error of two separate points (`compare`), which is an upper
bound. Use it to measure how wide a minimum is: scan a family of designs along one parameter and compare neighbours.

**Finder slope cuts and layer offsets.** The stock slope test (`FomConfig.finder_slope_test="stock"`,
`veto._combination_ok`) follows Offline's `CrvCoincidenceFinder` (filterHits, checkCoincidence, checkCombination).
It searches each read-out side on its own. Its hits are the crossed counters whose end has at least half the layer's
expected PE threshold, the layer's most-lit end always counting, at their counter centres: an approximation of
Offline's per-pulse threshold (about 3.5 PE per SiPM) plus same-or-adjacent-counter sum, fixed per crossing instead
of Poisson per event. `FomConfig.finder_hit_frac` switches it (default: the time window's
`TimeWindowConfig.candidate_min_frac`, 0.5, the same candidates the time-window model uses; 0 = every end with light). It tries every combination of one hit in each of k layers, any k of the N
layers, and passes if the slopes dx/dy between consecutive chosen layers are inside the per-sector window (T1/T2
[-5, 2], T3 [-4, 3], R1 [-2, 5], L1 [-5, 3], E [0, 3], others +-6) and their spread is at most 3 (if fewer than k
layers have light, all of them are used). The windows were tuned with the stock 42 mm offset.
Counter centres quantize the measured slopes: per layer pair whose shifts differ by ds, the deviations are
ds / 29.325 mm or (ds - w) / 29.325 mm, and a layer pattern gives the pairs different quantization (V at 42 mm:
+1.43, 0, -1.43 at the extremes, a spread of 2.86 of the allowed 3). A muon that crosses one counter per layer has one
slope per pair, so a window or spread edge can cut it at some offsets. A steep muon crosses two or three counters per
layer, and the combination search usually finds neighbouring counters whose slopes follow the track.
Before this search the model tested only the most-lit counter of each layer, dropping only the first or the last
layer. That missed steep muons that Offline's finder keeps: on the stock Geant4 + Offline cross-check of the layer
offset scan (uniform 15 mm and a zigzag), it missed 9 events that Offline caught, and the search catches all 9. Offset
and pattern scans scored with the earlier test (its T3 step at 14.4 mm and its zigzag losses) need rescoring.

**Line slope test** (`FomConfig.finder_slope_test="line"`, kit `--finder-slope-test line`, arm word `line`;
`veto._line_ok`). The slope cut fixed for designs whose layers do not step uniformly: the hits pass if one straight
line crosses every hit counter (its centre +- half width along the finder's x, +- half thickness along y, from the
geometry the finder already reads) with a slope inside the sector's window. It replaces the consecutive-slope window
and the spread test, keeps the per-sector windows, and does not depend on the layer pattern: a straight muon's hit
counters always admit its own line, so only its slope is tested; hits that no straight line crosses fail (stricter
than the spread limit of 3, which allows ~44 mm kinks between layers). It tests the most-lit counter of each layer and
may drop the first or the last layer for k of N (the stock test searches every combination).
`stock` (the default) keeps Offline's test. The accidental-coincidence rate of the line test is not in the deadtime
model. Score offset studies with the line test next to `off` (geometry only) and the stock finder.

The muon sample (`muons`) is the CRY muons whose line passes through a cylinder about the detector-solenoid axis
from the stopping target to the tracker end (`fom.PROXY`), a geometric stand-in for the CE-like selection. With
`--world GDML` (`sample.py`) the muons are first carried through the world material above the CRV (the fast stage-C
transport: straggled loss, Highland scattering to the MSC plane) and start on that plane with their momentum there;
muons that range out above it are dropped. Inside the CRV each muon's kinetic energy is carried through the designed
counters, the absorbers and the two aluminium sheets of every module (12.7 mm strongback on the layer-0 face, 3.175 mm
sheet on the last layer's face, as Offline's CosmicRayShieldMaker; `below.module_sheets`) in path order with the
stock CSDA range tables (`transport._range_loss`, as the stock range_out): the light of a counter uses |p| at the
middle of its path, a muon stops where its range runs out (the stopping counter's path is cut there), and the stop
point is straggled by `RANGE_STRAGGLE` (3.3 % of the range, in g/cm2): a layer near the stop is reached with a
probability, so the muon becomes a few weighted sub-tracks, one per layer set it may reach (`below.stack_reach`). A
muon that stops before the CE-like region is left out of the inefficiency (it cannot reach the tracker); its live
weight is the share of its sub-tracks that get there (`stopped_fraction` = 1 - mean live weight).
`FomConfig(stack_model="mean")` keeps the earlier model (`veto.stack_range`: the mean Bethe loss at the entry |p|, no
sheets, no straggling).

By default nothing lies between the MSC plane and the bars: the concrete shielding, the detector solenoid, the
calorimeter and the floor are not on the lines. `FomConfig.below` (`--below-gdml GDML` on `kit_task run` and `swap`)
adds that material as the stock tier-1 chain sees it (`transport.load_below`): the GDML world below the plane inside
the CRV bars' box plus a margin, CRV volumes excluded; materials without fastsim constants are built from their GDML
`<material>` block (density, mean excitation energy, element fractions) instead of the stock loader's concrete. It does not depend on
the design, so it is built once per sample and cached (`$CRVFS_BELOW_CACHE` or the nominal cache dir). Two modes:
- `replicas` (default, `--below-replicas R`, R = 16): muons whose line meets enough material get R material-only
  transports with straggled loss and Highland scattering at each step's x/X0 centroid (`below.transport_replicas`, as
  `transport.scattered_crossings` treats a gap); every design scores the replicas as extra lines, and a muon's P_miss
  is the mean over its live replicas. Scattering moves lines onto counters they missed and, more often in Run 2, off
  counters at sector edges. Toggles (`BelowConfig`): `affect` "material" (default: lines whose straight path loses at
  least `f_min` of their range or scatters by at least `sy_min_mm`) or "all"; `tubes` (default off) adds the tube and
  polycone shells of the DS region (`tube_skip` drops the straws, wires and calorimeter) at about 14 times the replica
  build cost, with no significant change in the coincidence; `step_mm` 500 (250 changes nothing significant).
- `range` (`--below-replicas 0`): the material along each straight line in 500 mm steps, each material at its
  centroid (`below.build_world`), joins the stack in the same range-out chain: a muon that stops in the concrete
  between two sectors fires only the sectors before it, and one that stops before the CE-like region is not counted.
  No scattering.
`FomConfig.crossings_backend` "jax" finds the bar crossings of the lines and replica segments on the JAX device
(`segments_jax`: slab and time window per sector on the device, exact rows rebuilt on the host); it gives the same
rows as "numpy" (`veto.sector_crossings`) in float32 and float64. "device" (`stack_jax`) runs those crossings, the
absorber and module-sheet crossings, the stack's range-out chain and each bar's reach probability in one device call
per block (`below.crossings_reach`; hep-simkernels `framed_jax`, `rangeout_jax`): the same rows, values to rounding,
no host loop over sectors or path ranks. The default "auto" uses device for replicas (range_out with the stack) when
JAX is installed, jax for replica crossings otherwise, and numpy for straight lines (no gain). `FomConfig.time_window_backend` "jax" (the default "auto" when JAX is installed; numpy without it) runs the finder's time window
(`veto.time_window_factor`) on the device (`timewindow_jax`): each group's keyed time samples (the same splitmix64
draws as the host) for its own candidate slots, the window search and the hit-pattern sum, groups bucketed by their
candidate count. It equals "numpy" up to float rounding (in practice the same P_miss) and does not depend on the
batch; about 2x faster on straight lines and 4x on replicas (one CPU core). Replica scoring is then shared between
the crossings, the stack, the light and the time window.
`FomConfig.p_miss_backend` "jax" (the default "auto" when JAX is installed and the finder options allow it) runs all of
`veto.p_miss` on the device in one call per block (`pmiss_jax`): the (track, sector or group) groups, the k-of-N
Poisson rule, the finder's slope search (`hepsimkernels.combos_jax`, the same decisions as the host) and cluster-PE
cut, and the time window (candidates, slots, FEB slots, screening, the keyed samples and the window search,
`hepsimkernels.coincidence_jax`). Per-cell sums and the per-track product follow NumPy's order
(`hepsimkernels.device.sums.add_at_ordered`; sums over the same cells share one call). Rows and tracks are padded
in quarter-octave steps (at most 25 % above the 1024 floor; the result does not depend on it). P_miss stays float64 in both chain dtypes and is within 1e-12 of
"numpy" per track: the Poisson tails, the Poisson-binomial recurrence and the device draws differ by float rounding
only. The diagnostic finder options `finder_slope_test` "line" and `rect_finder` "most_lit", and a time window
without track keys, stay on the host; so does a block with more than 1024 window candidates of one group on one
side ("auto"). With the device p_miss, `time_window_backend` has no effect (it selects the host p_miss's window).
`FomConfig.light_backend` "jax" (the default "auto" when JAX is installed; numpy without it) computes the expected PE
and the arrival-time moments of every reached row (`sector_pe`, also `swap.sector_pe` with its per-sector optics) in
one device call over all sectors' tables (`scintfibrefastsim.response.optics_jax`, with the Mu2e constants bound in
`optics.LightBatch`). It equals "numpy" up to float rounding (the same points, tables and sums in NumPy's order; the
device may fuse a multiply and an add).
`rank` keeps the boolean live flag (live weight >= 0.5).
Kit param `below` (UVA route): empty = no material; `run2_v10` = the stock Run 2 GDML at
`<crv_design data>/geometry/mu2e_run2_v10.gdml` (the kit's `BELOW_GDML`), sha256-pinned at submit like the sample;
kit param `below_replicas` (default 16; 0 = mode range) sets the replicas, and the job caches them (or the world
path) beside the nominal cache, so a campaign builds them once. Scoring runs in blocks of `FomConfig.block_muons`
muons (default 5,000; 0 = all at once): crossings, stack, light and P_miss of one block at a time, joined per muon.
Every per-muon value depends on the muon alone (its own time-sample keys, stack weights and replicas), so the result is
the one-call result exactly, and memory no longer grows with the sample beyond the stored replicas and per-muon results
(about 15 MB per 1,000 muons of replica segments at R = 16; 25 MB per 1,000 muons measured in all). The replica build likewise transports 50,000 affected muons at a time (`below.BUILD_BLOCK`;
on the NumPy backend block i > 0 draws from the stream (seed, i), so a sample of one block keeps its replicas and cache
key; on the device backend each replica draws from its own stream, keyed by muon index x R + replica, so blocks do not
change it (device batches only by float rounding), and the replicas run sorted by their straight line's step count to the box exit, so
the lanes of a device batch finish together: in a 2M-event bench about 1.5x (float32) to 1.7x (float64) faster on an
A100). The device batch is 8192 replicas on an accelerator and 2048 on JAX's CPU backend (`below.device_batch`): on one
CPU core the smaller batch built a cosmic sample's replicas about 1.5x faster with half the process memory; another
batch changes the replicas by float rounding only. A replica
point's request comes from measured kit jobs (the kit's `below_resources`: about 1.5 GB + 0.9 GB per 1,000 muons of a
block + 25 MB per 1,000 muons of the sample, and up to 50 ms per muon cold, with 1.5x headroom; prisms twice the block
term and time; a swap +0.5 GB, 1.5x the per-muon term for its copy of the rescored muons' replicas, and twice the
time). The time still grows with the muons.
The P_coinc of a sector also carries the finder's slope window and minimum cluster PE (`veto.finder_factor`). The slope
windows are Offline's per sector (`prolog_v11`, set for the stock 42 mm layer offset; T3 is -4 to 3 where T4/T5
are -6 to 6). `FomConfig.slope_windows` (kit param `slope_windows`, e.g. `T3=-6:6`) replaces a stock sector's window,
its placed fillers included; empty keeps the stock windows. The finder's slope uses counter centres, so with another
layer offset a muon's apparent slope moves by whole counter pitches plus the offset: a window tuned for 42 mm can cut
steep muons at other offsets. A wider window also passes more accidental coincidences, which the deadtime model
(counter rates) does not include.

### Device sample (`device_sample.py`, `entry_jax.py`)

`muons --device-cry run2 --events N --world mu2e_run2_v10.gdml --transport jax` makes the sample without gen tables:
CRY on the device with the stock Run 2 CosmicCRY preset (`CosmicConfig.run2`, core `docs/device-cry.md`), the
preselected muons through the overburden with the stage-C device world transport of the extracted chain
(`DeviceTransport.world` and its band-weighted Highland scattering to the MSC plane), then the Run 2 proxy. Only the
proxy is Run 2-specific. Materials without loss constants above the plane (`G4_C`, `Scintillator` in Run 2; `G4_Fe`
until hep-simkernels registered it at 36df6b08) are transported as concrete, the host `world_loss` rule; the sample
provenance lists them, and `merge` refuses shards whose lists differ. `--transport jax` on gen
tables runs the same transport on stock CRY; `entrycmp` compares samples per generated CRY event; `subset` takes the
first chunks of a device sample. Large samples are built as independent shards, each with its own `--seed` and
`--run` (the run is column 0 of `event_key`, so keys of different shards never collide), then joined with
`merge`: arrays concatenated, `n_*` counts and `live_seconds` summed, and every shard's path, sha256, seed, run and
provenance kept. Each build records its overburden (GDML and counters sha256) and code versions (cryjax, mu2efastsim,
crvfastsim, hep-simkernels: version and git commit). `merge` refuses shards that repeat a seed or a run, hold more
than one run, are themselves merged, or differ in preset, chunk, transport or transport batch, concrete substitution,
overburden, code versions, CRY config or sampling tables, proxy, states, y_plane, device float or the set of `n_*`
counts; `subset` refuses merged samples. `entrycmp` reports the rate ratio per CRY event and, for device samples, per
live second.

Checks (UVA, 2026-11-23): on the 1M stock Run 2 gen tables the device transport keeps 14,984 (float64) / 14,977
(float32) muons against the host's 14,968, every CRV-entry spectrum (p, generated p, cos zenith, azimuth, x, z at the
plane) within chi2 p >= 0.85. Device CRY + device transport, 60M CRY events (A40, 23 / 19 min float64 / float32):
885,295 / 883,432 muons, per event 0.986 +- 0.008 / 0.984 +- 0.008 of the host sample (its 15k muons set the error),
spectra within chi2 p >= 0.06; float32 / float64 0.998 +- 0.0015. Kit samples `run2_ce_entry_dev10m_v1` (first 10M
events, 147,863 muons) and `run2_ce_entry_dev60m_v1` (885,295) are the float64 builds.

Ten times larger (UVA, 2026-12-11): 10 shards of 60M CRY events (seeds 2026121100+k, runs 1500+k; one A40 each,
22-26 / 18-19 min per shard in float64 / float32) merged to 600M events: 8,854,462 / 8,858,313 muons in 7,100 s of
live time. Against the 60M sample of the same float, per event and per live second: 1.0002 +- 0.0011 (float64) /
1.0027 +- 0.0011 (float32; that 60M float32 sample sits 0.998 +- 0.0015 below its float64 twin);
spectra chi2 p >= 0.06 / >= 0.02. float32 / float64 at 600M: 1.0004 +- 0.0005, spectra p >= 0.03 (cos zenith;
KS p 0.09). The float32 run needs cryjax with float64 bin lookups (RobMina/cryjax#7): on the old pin one
float32 batch of the 600M stream stopped on an undefined PDF row. Kit sample `run2_ce_entry_dev600m_v1` is the
float64 build. Scoring a design on it costs about ten times the 60M sample.

Against stock Geant4 + CRV reco on a thick-absorber Run 2 sample (25.4 mm Al per gap, 1M CRY events), over CE-like
events whose stock muon reached the detector region: stock 0.115 % (14 of 12,176) against the model's 0.177 %, a
difference of -0.06 +- 0.05 %, consistent in momentum bins. With generated lines instead of CRV-entry states the
model was 8 times too low (muons that lose most of their energy above the CRV).

### Optics model (`optics.py`)

Expected PE per counter end for a chord: scintillation photons (yield x `photon_yield_scale` x Bethe mean loss x
path, spread along the chord) times the arrival probability of a stock lookup table read at the scaled point
(thickness and width scaled by the ratio of scintillator cores, length by the distance to the read-out end, the last
bin extended with the table's own attenuation length beyond its length), times a capture factor
(d / d_stock)^alpha_d x (P_table / P_core)^alpha_g (alpha_d from the stock 1.8 / 1.4 mm fiber yields; P the core
perimeter), times PE per arrival of the SiPM model and a calibration scale `pe_scale` fitted to the full chain at
the nominal design. A sector whose stock table is not in the lookup directory uses the closest available table of
the same reflector kind (`table_substitutions`). Cherenkov light and visible-energy fluctuations are not modelled.

`OpticsConfig(table_mode="native")` with `Context(native_lookup_dir=...)` reads the design counters' own tables
(`crvfastsim.lookupgen`, made for their cross-section and fiber, docs/lookupgen.md) at the local point itself: no
scaling, no capture factor; the sector yield is taken back to the 1.4 mm fiber the tables are normalised to, and
`native_model_scale` (default 1 / 1.164, released over generated light on the stock counter) puts the generator's
optical model on the released-table scale that `photon_yield_scale` and `pe_scale` were set with. The nominal design
keeps the stock tables (scaled mode). Missing lengths are substituted as above (`native_table_substitutions`; the
kit refuses only stock substitutions). Native mode is the only one that reads triangular counters (table frame: x
from the centroid towards the apex, |y|, one fiber); their light-yield profile is the layer crossing midway between
neighbouring fibers (half the height in each prism, the two summed), where the rectangle's is the width centre,
between its two fibers.

### Deadtime model (`deadtime.py`)

No beam-induced CRV simulation exists in the fast chain. Two rate components per sector carry a calibrated nominal
deadtime to a design: accidental k-of-N coincidences of counter singles (singles scale with counter volume, light
yield^beta and the intensity scenario kappa) and correlated multi-layer showers (scale with sector area, kappa and the
absorber transmission for 1 MeV photons). A higher PE threshold lowers the singles rate like a lower light yield
(the same exponent beta); a different k changes the accidental combinatorics. Deadtime = 1 - exp(-veto window x total rate). The calibration file
(`{"source": ..., "deadtime": {sector: fraction}}` or `{"total": fraction}`) holds the stock nominal deadtime; it is
an input, not part of this repository.

Calibration schema 2 holds the measured stock deadtime per sector at several k (from the stock ladder,
`crvfastsim.deadtime`, see `deadtime-mc.md`):

```json
{"source": "...", "rung": "standard",
 "sector": {"U": {"k": {"2": 0.10, "3": 0.095, "4": 0.094}, "f_acc": 0.5}, "...": {}}}
```

A design with the stock layer count takes the measured value at its own k directly (`k_source` "measured"; only
volume, light-yield, area and absorber terms then scale); a new layer count is carried from the stock k by the
accidental combinatorics (`k_source` "extrapolated"). With a calibration the result also has `deadtime_group`: the
sector-type groups R, L, T, E, U, D, C (`crs.sectorType` 1-7 of the counters file, `deadtime.type_groups`; placed
filler and segment sectors carry their parent's type), each the Poisson union of its sectors. Layouts without
`crs.sectorType` fall back to the sector name's leading letter.

## Placement in the detector envelope (`layout.py`, `envelope.py`, `placement.py`)

By default `fom.evaluate` re-tiles every sector on its stock position (`module.build`) and ignores everything around
the CRV. With `FomConfig(placement=PlacementConfig(...))` (kit: `place_policy`) the optimisation loop places each
design itself, then scores the placed geometry:

1. **Layout** (`layout.py`, the rules of the G1 option-B references, every constant from the counters file): the
   no-overshoot tiling per sector (counters per module within 6 of stock) with one-module end-strip *filler*
   sectors `<parent>F`, the scaled `layerOffset`, length segments `segment_gap` apart (2 x (CMBOffset +
   CMBHalfThickness) + 2 mm) with the joints staggered by `stagger_mm` per layer, FEB boxes scaled to the module
   pitch. Fillers take their parent's response, cuts, coincidence group and deadtime terms.
2. **Envelope** (`envelope.py`): ExtShieldUpstream boxes and ExtShieldDownstream extruded blocks built as Offline's
   makers build them (half-lengths, tolerances, orientation codes; blocks split into convex prisms, holes and notches
   solid), the floor (`yOfFloorSurface.below.mu2eOrigin`) and the counters file's support structures. The borated
   polyethylene boxes (ExtShieldUpstream types 15-19 on Run 2) are the movable sheets. Not modelled: the hall
   services (pipes, trays).
3. **Placement** (`placement.py`): each sector (with its segments and filler) is the union of its Geant4 mother
   parts and moves along its layer direction by `-shift`; it treats the envelope, the sectors that face it along its
   layer direction in the stock geometry and the sheets it does not push as hard, and takes the shift that needs the
   least sheet displacement, then the smallest |shift|. Sheets are pushed away from the CRV by the sectors on their
   stock CRV side (never toward it), grow away from the CRV when thicker, must clear the envelope and each other by
   `sheet_clearance` (1 mm) and the other sectors by `clearance` (3 mm), or the stock gap if smaller; a sector that
   reaches a sheet only through its re-layout cuts the sheet's end back by up to `max_trim`. Sectors whose FEB boxes
   hit anything drop them. The joint stagger is the largest candidate that places.
4. **Remedies**, when the base placement does not fit: a move of named sectors (e.g. `move:topmove:T1,T2,T3:0,0,1:50`,
   the top sectors downstream by up to 50 mm) or a thinner sheet (`thin:thinU:Outer CRV-U:10`, down to 10 mm). Each
   takes the smallest amount that places. Policy `each` scores the base placement, or every remedy on its own when
   the base does not place, so the effect of each remedy on inefficiency, deadtime and cost is in
   `placement_variants`; the result is the feasible variant with the lowest inefficiency. Policy `first` stops at
   the first that places.

`eval.json` records the chosen placement (`placement`: shifts, moves, FEB-less sectors, stagger, every sheet's move,
thickness and trims, remaining violations, the `shield_overlay` lines for a stock reference) and every variant;
`crv_counters_placed.txt` is the placed counters text a stock reference is built from. A variant that thins or trims a
sheet sets `deadtime_shield_uncalibrated`: the deadtime model is calibrated on the stock shielding and has no shield
term, so such a deadtime is not a prediction until a shield-thickness study calibrates it. `placement.check` tests a
given (e.g. hand-made) placement against the envelope without solving.

**Default rules since 2026-11-24** (the first placed scores and the G1 Geant4 references used the old v3 rules,
reproduced by `LayoutConfig(split=True, close_up=False)` with `PlacementConfig(tie_chains=False)`):
- stock counter lengths: `Design.max_length` no longer splits sectors (`LayoutConfig.split`), so a placed design has no
  length joints the nominal geometry does not have;
- close-up: sectors that follow each other in stock (T1..T5, R1-R2, L1-L2, E1-E2; `layout.sector_chains`) start where
  their predecessor's modules end, so the no-overshoot end strips do not open cracks through the stack at the
  boundaries (they collect at the chain's last end);
- tied chains: such sectors share one shift, so the top plane has no step.

`crvdesign.plotting.tiling` (mu2e-crv-design) draws the top sectors seen from above (layers a vertical track crosses, module
outlines, zooms on the sector boundaries) for the nominal geometry or a design, placed or on stock positions.
**Coincidence grouping** (kit: `coinc_groups`). Empty (the default) searches every sector alone. `sector_type` is
Offline's CrvCoincidenceFinder grouping (`fom.sector_type_groups`): sectors of one `crs.sectorType` are searched
together, each hit with its own sector's cuts, and placed fillers join their parent's group. Scoring the design loop
on placed geometry means `place_policy` and `coinc_groups=sector_type` together. (The G1 crvd04 Geant4 references
were built on the v3 layout rules, before the default rules above, so they do not validate the default layout.)

### Layer offset (`Design.layer_offset`, `gaps.py`)

Offline builds every module of a staggered sector (T, R, L on Run 2) as nested parallelograms: layer j sits
`j x layerOffset` along `offsetDirection`, and the module pitch does not depend on the offset, so the gaps between
modules within a layer are the stock gaps at any offset. What changes is the footprint: every module, and therefore
every sector, grows by `(nLayers - 1) x |layerOffset - stock|` along the layers. On stock positions (no placement)
the stack ends move against their neighbours and the end cracks widen.

With a placement, `layout.py` re-tiles every chain of staggered sectors (`layout.offset_chains`: T1..T5, R1..R6,
L1..L3) so that each layer still covers its stock extent at both chain ends (`offset_plan`):
- the chain gets `extra` counters per layer, a whole number of counter pairs (2 x width + gapLarge + gapSmall, the
  quantum of a module's counter count), at least `(nLayers - 1) x |delta offset|`; the sector at the chain's high end
  takes them in its last module (a one-module filler `<sector>F` with the extra counters replaces it), so no new
  joint appears;
- every sector of the chain shifts along the gap direction so that no layer falls short of its stock extent; the
  slack of the pair quantum goes to the low end (`LayoutConfig.offset_anchor`, 0 to 1) and to the high end.
  `PlacementConfig.offset_anchors` lists the candidates; the feasible one with the smallest sector moves wins.

Only rectangular counters at the stock width are re-tiled (other designs raise `NotImplementedError` with an offset
set). The sectors the chains end on (U, D, E) may move along their own layer direction as the placement needs;
`PlacementConfig.tie_walls` (kit: `place_tie_walls`) moves the sectors of one wall (D1..D4) together.

**Gap census** (`gaps.compare`, CLI `python -m crvfastsim.design gaps`): the placed geometry against the same design
at the stock offset (`gaps.reference`). Per wall (sectors with the same layer and gap directions and layer 0 in one
plane) and layer it unions the bars across the counter length bands and reports
- *uncovered*: the reference covers where the design does not;
- *new joint* / *wider joint*: a hole wider than `gapLarge` that the reference does not have, or has narrower;
- *wider glue gap*: a gap up to `gapLarge` wider than the reference's;
- *overlap*, *plane step* (a sector's layer 0 off its wall's plane);
- *wider crack*: per layer, the distance between two walls that are within 300 mm of each other in the reference
  (the corners: T and R against U and D, E against U, ...) grows.

`ok` is true when there are none. Layer ends that face no other wall (free ends, e.g. a sector edge against the
shielding) are reported (`free_ends`, out and back per end) but not checked. `fom.evaluate` adds `gap_census` to the
result whenever `layer_offset` is set (kit metrics `gap_census_ok`, `gap_census_n_violations`,
`offset_extension_counters`, `layer_offset_mm`).

**Chain ends without room** (`PlacementConfig.offset_ends`, kit `place_offset_ends`). Above the stock offset the
chains grow toward their low-end caps. On Run 2 the top layer of L1 sits 2.9 mm from the downstream external
shielding, and T1 / R1 reach U from about 53 mm. Three modes:
- `strict` (default): every layer keeps at least its reference extent; the facing sectors move, or nothing places.
  On Run 2 this re-tiles 0 to 42 mm with a clean census.
- `clip`: the sectors a chain's low end faces (U) stay in place; a chain whose low end overlaps anything moves toward
  its high end by the overlap (`LayoutConfig.offset_clip`): its layers stop short of their reference low edge there,
  it keeps the same extension, and the end wall at its high end (D) moves for it. Repeated until nothing overlaps.
- `clip_shield`: as `clip`, but only overlaps with the fixed shielding clip a chain; sectors in the way (U) move
  as in `strict` (per-layer patterns, below).
- `notch`: as `clip` for overlaps with sectors, but an overlap with the fixed shielding cuts that shielding volume back
  by the overlap instead (`envelope.cut_back` on its face toward the chain). The pieces and depths are in
  `placement.offset_ends`, and `shield_modified` flags the deadtime as uncalibrated (no shielding term).
  `Placed.notch_cuts` holds each cut as a half-space (volume, depth, axis, sign, face; `envelope.cut_faces` on the
  stock envelope). With below-plane replicas the variant is scored in the world with the same volumes cut
  (`below_cuts`: every GDML piece of the volume, under the same Mu2eG4 name, intersected with the half-space). Only
  the affected muons whose straight line to the transport box exit (extended by one step) passes within 500 mm of the
  removed material are carried again, through the cut world, on their own random stream. That selection does not
  depend on the replicas' random draws, so redoing those muons is exact. Every other muon keeps its replicas, since no
  step of theirs looks up the removed material. Any of them whose replicas still reach it (a segment extended by one
  step) is carried again too; that would bias the result by about their rate, which is reported (`by_scatter`) and
  is expected to be 0. The cut replicas are cached
  as a delta (the touched muons and their new replicas) in `below_cut_<key>.npz` next to the design-independent
  ones (key: theirs, the cuts and `below_cuts.py`). `below.py`
  does not depend on the cuts, so its keys and caches stay as they are. Mode `range` with notch cuts is refused: its
  straight-line world is not cut.

Below the stock offset the three modes give the same placement. On Run 2, `clip` and `notch` place every offset to
60 mm: at 45 and 50 mm the census stays clean (L1 clipped, or the shielding cut back, by 3 x (offset - 42) mm); above
about 53 mm the stack end, slanted by 3 x offset across its four layers, no longer fits against the flat U with every
per-layer crack at its stock width, so T1 / R1 are clipped at U and the census reports the wider cracks at U and D.

### Per-layer offset patterns (`Design.layer_shifts`)

`layer_shifts = (0, s1, s2, s3)` places layer j at `s_j` along the offset direction instead of `j x layer_offset`;
the uniform offset `o` is `(0, o, 2o, 3o)` and gives the same bars. Every module of a sector keeps the same pattern
and the module pitch, so within each layer the modules are still separated by the stock gaps whatever the pattern:
modules nest into each other along their shaped edges. A parallelogram (uniform offset) nests as parallelograms, a
V `(0, o, o, 0)` or inverted V `(0, -o, -o, 0)` as chevrons, a zigzag `(0, o, 0, o)` as a sawtooth. The absorber
between layers j and j + 1 follows layer j, as in Offline.

What changes is the same as for the uniform offset: the module footprint is `max s - min s` wider than one layer,
and at the free ends of a chain layer j moves by `u_j = s_j - j x reference` (times the sign of the offset direction
along the gap direction). `offset_plan` re-tiles the chains with `max u - min u` of extra length, rounded up to a
counter pair, and the census, `offset_ends` and the placement treat a pattern exactly as a scalar offset.
Which layers stick out at a chain end depends on the pattern: at the low end layer j sticks out `max u - u_j`
beyond its reference edge. On Run 2 the stack ends of T and R meet the flat U with per-layer cracks of about 162, 120,
78 and 36 mm (layers 0 to 3), so a pattern meets U with no wider crack only if each layer's protrusion fits inside
that wedge (less the clearance): the V `(0, o, o, 0)` sticks out `(126, 84 + o, 42 + o, 0)` and fits up to about
30 mm; above that U moves upstream and every crack at U widens by as much. The inverted V `(0, -o, -o, 0)` sticks out
`(126, 42, 0, 0)` and fits at 42 mm. At L1's low end the downstream shielding leaves no room for most patterns:
`offset_ends="clip_shield"` stops the chain short there only (a free end, not censused; `offset_clip_max_mm`) and
lets U move as in `strict`, where `clip` and `notch` hold U.

Kit params `layer_shift_1`, `layer_shift_2`, `layer_shift_3` (all three or none, 4-layer designs, not with
`layer_offset`) set the pattern; the metrics add `layer_shift_span_mm` (`max s - min s`), and `layer_offset_mm` is the
mean step `s3 / 3`. A counters text carries the pattern as `vector<double> crs.layerShifts` (one entry per layer;
`crs.layerOffset` keeps the reference). Offline's `CosmicRayShieldMaker` reads only `crs.layerOffset`: a stock
geometry of a pattern needs it to read `crs.layerShifts` as well (`layerOffsets[j] += (s_j - s_{j-1}) x
offsetDirection`); an Offline that does not would silently build the reference, so check its bar positions against
`module.build` before using it.
## Module swaps (`swap.py`)

A swap keeps the stock CRV and replaces chosen modules (`<sector>.m<index>`, module index along the gap direction) by
modules of the same envelope: the stock module's length and position, its counters' span along the gap direction, its
stack thickness (4 x 19.80 mm counters and 3 x 9.525 mm aluminium, 107.775 mm) and its layer-offset direction.
`swap.Replacement` sets what goes inside: N layers in a uniform stack (counter thickness from `thickness` or
`scint_share`, aluminium gaps filling the rest) or the `split` stack (each stock layer as N / 4 counters, stock
aluminium between the groups), rectangles of the width that fills the span with `counters` per layer (or of a given
`width`, as many as fit, centred), or prisms of a given base (`profile="triangle"`, as many as fit, `flip` alternates
the pattern from layer to layer), the k-of-N rule and PE threshold, and the optics (`scaled`: the parent sector's
stock table scaled to the counter, or, for prisms, a reference prism table mapped affinely onto the design prism;
`native`: the counter's own table). Every layer keeps the footprint of the stock layer it replaces (split stack: both
halves at that layer's offset; uniform stack: from stock layer 0's to stock layer 3's offset in equal steps), so the
module tiles with its stock neighbours layer by layer as the stock module does; `layer_offset` sets a uniform step
instead. Each swapped module is a pseudo-sector with its parent's response, cuts and table length; it joins its
parent's coincidence group when it is rectangular with the stock layer count. Other modules (`mixed`): `alone`
searches them on their own with their own k of N, `slots` maps their layers onto the parent's layer slots (layer j
of N to slot floor(4 j / N), the PE of a slot's layers added) and searches them with the sector type and its k, and
`either` (default) takes the smaller P_miss of the two per muon, an upper bound on P_miss when the finder runs both
searches. `Replacement()` rebuilds the stock module bit for bit (tested), and with sector-type groups its figures
equal the stock ones exactly.

Only muons whose line crosses a swapped envelope can change, so `swap.evaluate` scores the stock design once
(`swap.nominal`) and re-scores only those (exact; `full=True` re-scores every muon and gives the same numbers,
tested). The stock scores can be cached on disk (`swap.nominal(cache_dir=...)`, CLI `--nominal-cache`, kit jobs
`CRVFS_NOMINAL_CACHE`, set by the UVA kit to a directory beside the job outputs), keyed by the content of the muon
arrays, the stock tables, the context, the configuration, the dtype and the scoring source, so the points of a
campaign score the stock design once (about 12 minutes on two cores for 885k muons). Outputs: the inefficiency and its paired change against stock, the deadtime rate ratio (per pseudo-sector,
relative to the identity swap), the cost proxy of the whole CRV and of the swapped modules over the stock ones,
channels added, and the light-yield margin of the swapped modules over their parent's stock counter. `swap.rank`
attributes the stock inefficiency to modules: per module, the gain a perfect module would bring (the P_miss of the
muons crossing its envelope), the gap and edge crossings (fewer than k of its layers crossed), and a greedy order.

```bash
python -m crvfastsim.design.swap rank --muons M.npz --lookup-dir L --dtype float64 --out rank.json
python -m crvfastsim.design.swap evaluate --muons M.npz --lookup-dir L --dtype float64 \
    --modules T4.m6,T4.m7 --rep '{"n_layers": 8, "stack": "split", "coincidence_layers": 6}' --out swap.json
python -m crvfastsim.design.swap curve ... --modules <order> --reps '{"split8": {...}}' --max-n 15 --out curve.json
```

Kit: `crv_design` with `swap_modules` (the order), `n_swap` and `rep_*` (the kit task's docstring); prisms name their
endpoint-resident table set (`rep_table_set`).

## Comparison with stock (`stockcmp.py`)

Input: the TFileService files of a stock job that ran the CrvStepTableDumper (`dump/`) and the CrvRecoTableDumper
(`crvdump/`) on every event, in the geometry of the design being checked. Paired over events, per sector: stock PE
(reconstructed pulses) over the model's expected PE, per layer and read-out end; the fraction of (event, layer) rows
with an end at or above threshold against the model's mean probability; the fraction of events with a stock
coincidence cluster against the mean P_coinc. `--geometry-check` places every stock CrvStep in the design bar of the
same index (1.0 = the stock geometry is the design's). `--gen` (dumps of every generated event) adds the paired
CE-proxy inefficiency; events the stock job dropped for having no CRV steps count as stock misses.
`by_chord` (per sector and overall) bins the layer rows by the model's total chord in the layer (adjacent counters
summed): short chords are the corner crossings next to module joints and counter edges that small layer offsets rely
on. The closure (`closure.py`) has the same breakdown against the full photon + SiPM chain; with `--mode sampled` its
full arm carries the energy-loss fluctuations of thin crossings that the model's Poisson mean leaves out.

Reference numbers (stock Offline, Run 2 conditions, 3 GeV muons on a top module, 33,334 per angle): stock/model PE
0.847 +- 0.001 at 0, 15 and 30 degrees from the counter normal, while the PE itself grows by 16 %. The tilt
dependence of the model therefore agrees with stock to 0.2 %, and `--pe-scale 0.847` calibrates the absolute scale.
Every layer was hit at 15 and 30 degrees in both arms; at normal incidence the model misses 0.2 % more layers
(counter edges).

## Approximations (W9)

All fixed (no switch yet); the table in [`../../docs/approximations.md`](../../docs/approximations.md) lists each
with what stock does instead. In short: primary-muon straight lines (no secondaries, scattering or energy loss in the
CRV), scaled optics instead of new lookup tables, expected PE with Poisson statistics instead of the full response,
the k-of-N rule without the finder's time, slope and distance cuts, a geometric CE-like proxy, and a calibrated rate
model for the deadtime.

## Precision

Every array path takes `dtype` (`--dtype float32|float64`, required on the command line); means and the Poisson
probabilities are accumulated in float64.
