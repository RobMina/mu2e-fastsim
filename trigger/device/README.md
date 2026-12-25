# Tracker trigger paths on the device

Opt-in JAX evaluation of the tracker trigger paths (tpr, apr, mpr and cst families, plus the prescale, digi-count
and lumi-stream paths) of the production menu, from StrawDigis to per-path decisions, on a GPU or CPU. Nothing in the stock replay (`trigger/replay.py`, `compare.py`) changes.

| Stage | Stock module | Device | Agreement with stock on stock digis |
|---|---|---|---|
| straw hits | `StrawHitReco` (TrigMakeSH, FitType 5) | port with the stock arithmetic (`hits.straw_hits`) | bit for bit |
| panel hits | `CombineStrawHits` (TrigMakePH) | port with the stock arithmetic (`hits.panel_hits`) | bit for bit |
| background flags | `DeltaFinder` (TrigFlagPH) | port with the stock arithmetic and orders (`deltafinder.py`); opt-in (off: no hit flagged) | bit for bit; see [Background flags](#background-flags-deltafinder) |
| time clusters | `TimeClusterFinder` | port with the stock arithmetic (`timecluster.py`; transcription `tests/time_cluster_reference.py`), incl. the TMVA hit MLPs and, given the calo clusters and ClusterCaloMVA, the calo seeds | equal to stock in every event; the calo seeds with `Chain(tc_calo=True)` (off: no calo seed); see [tpr time clusters](#time-clusters-of-the-tpr-paths-timeclusterfinder) |
| time clusters (apr) | `TZClusterFinder` (TrigTZClusterFinder) | port with the stock arithmetic (`tzcluster.py`); opt-in (off: the TimeClusterFinder port with TZ's `clusterThresh`) | on: equal to stock in every event; off: approximation; see [apr time clusters](#time-clusters-of-the-apr-paths-tzclusterfinder) |
| helices | `RobustHelixFinder` (tpr), `AgnosticHelixFinder` (apr) | compact fit with the stock per-face hit selection and chi2 definitions (`helix.py`); the hit ratio over `HelixTool`'s nominal face z, with its straw live fraction given a TrackerStatus table (see [Hit ratio](#hit-ratio-and-trackerstatus)) | approximation |
| helices (tpr) | `RobustHelixFinder` + `MergeHelices` (TrigHelixFinder(Ue), TrigHelixMergerDe / Ue) | port with the stock arithmetic (`rhelix.py`); opt-in (`Chain(tpr_helix=True)`, off: the compact fit) | on: equal to stock given the stock time clusters; see [tpr helices](#helices-of-the-tpr-paths-robusthelixfinder) |
| helices (apr) | `AgnosticHelixFinder` (TrigAprHelixFinder) + `MergeHelices` | port with the stock arithmetic (`aprhelix.py`); opt-in with `tz=True` (`apr_helix=True`) | default options: equal to stock given its inputs; Run 1A options (Offline #2038): equal to the transcription, the stock comparison is pending; see [apr helices](#helices-of-the-apr-paths-agnostichelixfinder) |
| helix cuts | `HelixFilter` | same cuts, incl. the D0-phi prescale counter on the host; a cut it does not apply is an error | exact given the helix |
| track fit + cuts | `KalSeedFit` + `KalSeedFilter` | response layer: the filter's cuts on helix quantities and a pass probability per path and process from development shards (shipped, `data/`) | statistical |
| track fit + cuts (kalfit) | `LoopHelixFit` (TrigKSFDe, TrigAprKSF, TrigAprUeKSF, TrigCalSeedFitDe, TrigMprKSFDe) + `KalSeedFilter` | port with the stock arithmetic (`kinkal.py`; transcription `tests/kinkal_reference.py`); opt-in (`Chain(kalfit=True)`) on the paths whose helices come from an exact port | the KalSeeds equal to stock given their inputs; see [track fits](#track-fits-loophelixfit-and-kalseedfilter) |
| prescale | `PrescaleEvent` | event number modulo the factor; a mode the module does not configure rejects (`apr_proton`) | exact |
| straw-digi count | `DigiFilter` (`minBias_SDCount`) | straw digis of the event | exact |
| lumi stream | `LumiStreamFilter` | event counter per subrun on the host, in event order | exact |
| off-spill hits, time clusters (`cst_TimeCluster`) | off-spill `StrawHitReco` / `CombineStrawHits`, `SimpleTimeCluster` | the hit ports with the off-spill settings, `simpletc.py` (Offline v13_52_00 (SimJob MDC2025bj): clusters share no hit, `minNGoodStrawHits`) | exact on the held-out shards (v13_41 port and replays); the v13_52_00 comparison is pending |
| multi-helix finder (`mpr_*`) | `RobustMultiHelixFinder` + `MergeHelices` | port with the stock arithmetic (`mpr.py`); opt-in | see [Multi-helix paths](#multi-helix-paths-mpr) |
| cpr helices | `CalHelixFinder` + `MergeHelices` (on the `CalTimePeakFinder` peaks) | port with the stock arithmetic (`calhelix.py`); with the cpr paths (opt-in) | see [Calorimeter-seeded helices](#calorimeter-seeded-helices-cpr) |
| calo hits, clusters | `CaloHitMakerFast`, `CaloClusterFast` | port with the stock arithmetic and orders (`calo.py`), from CaloDigis | bit for bit; see [Calorimeter paths](#calorimeter-paths) |
| calo filters | `CaloClusterCounterFilter`, `CaloLikelihood`, `CaloNNEval` + `FilterEcalNNTrigger`, `CaloCosmicCalib`, `DigiFilter` (calo digis) | ports (`calo.py`, `calopaths.py`) | exact on the development and held-out files |

Not evaluated on the device: `cst_CosmicTrackSeed` (`LineFinder` + `CosmicSeedFilter`), paths with
`MultiHelixFilter` or `minNHelices > 1`. `apr_TC_calo` needs the TZClusterFinder port (`Chain(tz=True)`); without it the
path is always false. The apr helices are exact with `Chain(tz=True, apr_helix=True)`; without it they are the
compact approximation, which a menu with the Run 1A finder options refuses (an error; see
[apr helices](#helices-of-the-apr-paths-agnostichelixfinder)). The tpr paths are exact up to the HelixFilter with
`Chain(tc_calo=True, tpr_helix=True)` (and
`deltafinder=True`).

A filter setting the device does not reproduce, or a filter key it does not know (the filter configurations of Offline
v13_52_00, SimJob MDC2025bj), is an error, not a silent pass (`paths.check`): the chain skips the path when it plans
it, before any of its stages is set up, and records the reason in `skipped`. This covers the HelixFilter eDepAvg, mass
and slope-significance cuts in a configured cut set (Offline #2055 / #2057), `requireCaloCluster` or another
`helixFitFlag` there, the TimeClusterFilter plane cuts, a KalSeedFilter `fitdirection` other than `downstream` /
`upstream` (Offline #2208), and the KalSeedFilter settings the response layer cannot apply on the paths it serves
(`minNTrks` other than 1, a cut set without `fitdirection` or `fitparticle`, `requireCaloCluster`). The framework keys
(`module_type`, and `module_label`, which `config_dumper -P` writes in every module table of a replay menu) are
accepted by every check (`menu.FRAMEWORK_KEYS`). A filter module the device does not evaluate in a path
(`MultiHelixFilter`, `StrawHitFilter`, `RandomEventPrescale` of Offline #2210), or a second `PrescaleEvent`, makes the
path unsupported; a path of a `PrescaleEvent` alone (`minBias_unbiased`) is evaluated.

### Background flags (DeltaFinder)

`deltafinder.py` ports DeltaFinder (Offline v13_41_01, CalPatRec: `DeltaFinderAlg`, `DeltaSeed`, `DeltaCandidate`,
`ProtonCandidate`), the menu's `TrigFlagPH`. It sets `Background` (StrawHitFlag bit 6) on the panel hits of delta
electrons, sets `EnergySelection` on every hit and clears it on the hits of proton candidates; every hit is written,
so only the flags change. It is off by default and runs with `Chain(deltafinder=True)`, `decide --deltafinder` or
`TRIGGER_DEVICE_DELTAFINDER=1` (bench); with it off, no hit carries `Background` (as before). With it on, the stages
that read the flags see them: `CalTimePeakFinder` (cpr, `BkgSelBits`) and the helix fits (`HitBackgroundBits`).
`TimeClusterFinder` runs with `TestFlag: false` and reads no flag, so the tpr time clusters do not change, nor do the
apr ones unless the TZClusterFinder port is on (`tz=True`, which needs the flags).

The port follows the stock containers and orders: hits time-ordered by the radix sort's key (the early-end time,
`ComboHit::time()`, which the panel hits now carry as `etime`), the per-face time bins with the out-of-range reads of
an OnSpill job, seeds in creation order per station, the delta-candidate vector, the proton candidates sorted with
libstdc++'s `std::sort`; float members in float32, double members and promotions in float64, products not fused
(`exact.py`). With the menu's `printErrors: 0`, `MergeDeltaCandidate` keeps the first candidate's seed in a station
both candidates hold only when it prints the error, so the merged candidate's seed replaces it there and is counted
again; the port does the same (`settings` refuses other `printErrors` values). DeltaFinder reads the nominal tracker (`GeomHandle<Tracker>`), not the aligned one the hits are made with:
the straw-0/1 positions of each panel are shipped in `data/tracker_nominal_panels.json`. An event where stock reads
outside its arrays, or a table overflows, gets error bits (`TrigFlagPH:err` in the aux arrays; none on the
production files). `tests/deltafinder_reference.py` is a literal transcription; the unit test requires the port to
match it bit for bit.

On the production CE files (Offline v13_41, OnSpill, all secondaries; development 14,052 events, held-out 13,992),
the TrigFlagPH flags from the stored StrawDigis equal the stock ones on every hit of every event, in both precisions
(stock flags `Background` on about 1,500 hits per 1,000 events, in 8 % of them). On the stock TrigMakePH hits of the
cosmic replays of [Calorimeter paths](#calorimeter-paths) (24,836 events, 1,504,376 hits) the port and the transcription
equal the stored stock TrigFlagPH flags on every hit, in both precisions, with no error bits; before the merge rule
above, 9 cosmic events differed by 1-7 hits. With the port on:

| time-cluster stage, events discordant with stock (dev / held-out) | off | on |
|---|---|---|
| cpr (`CalTimePeakFinder` peak counts and `TimeClusterFilter`, 11 paths) | 8 (De paths), 44 (`cpr_HlxUe_40`) on file 1 | 0 / 0 |
| tpr (`TimeClusterFinder`, before the exact port) | 57-205 / 67-173 per path | unchanged |
| apr (`TZClusterFinder`, device: `TimeClusterFinder`) | 124 / 132 | unchanged |

The tpr discordance came from the calo-seeded time clusters (`UseCaloCluster: true`), which the device did not make,
and from the approximate cluster arithmetic; with the exact port and `tc_calo=True` it is 0 (see
[tpr time clusters](#time-clusters-of-the-tpr-paths-timeclusterfinder)). The apr one comes from the time-clustering approximation; with `tz=True` it is 0 (see
[apr time clusters](#time-clusters-of-the-apr-paths-tzclusterfinder)). The port costs about 0.15-0.2 s per
event on four CPU cores (compiles included); its GPU rate is not measured.

### Multi-helix paths (mpr)

The mpr paths are off by default: they run with `Chain(mpr=True)`, `decide --mpr` or `TRIGGER_DEVICE_MPR=1` (bench), and
are otherwise listed as skipped. With them off, no other path changes.

`mpr.py` ports `RobustMultiHelixFinder` (Compton flagging, triplet circle search with the per-panel stub selection,
the dz/dphi scan and fits, the z-phi and z-t filters, the chi2 circle refit with hit removal, duplicate removal) and
`MergeHelices` (overlap, hit-count and chi2 rules; the merged seed's `LsqSums4` circle and z-phi chi2) of Offline
v13_52_00 (SimJob MDC2025bj; menu mu2e-trig-config v8_16_00). Since v13_41_01 the finder changed in three places, all
ported:

- #2129: the fourth circle point is `x3 - x2` (no longer the first panel's point), the stub selection keeps one hit
  per panel (the closest, in walk order) and the stub chi2 is their sum;
- #2200: the stored hits carry their helix azimuth (`phi + 2 pi nloop`, the loop count from the helix's `fz0` and
  `lambda`), so `MergeHelices`' chi2dZPhi is no longer 0 and the `maxChi2PhiZ` cut of `mpr_TrkDe_80m70p_D0200`
  acts;
- #2207: the Compton `dphi` wraps at pi, and the search loop of a time cluster stops when the best helix used no
  hit. The port runs the searches of a batch in a `while_loop` that ends when every cluster has stopped; at each
  iteration only the clusters still searching are gathered (`K` slots, the full batch when more are live), so the
  skipped searches do not run and the results equal the vmapped walk bit for bit. The helix cuts read the
`HelixTool` quantities of the merged seeds. The port follows the stock arithmetic, so that the discrete choices of the
finder come out as in stock:

- hit order: each time cluster's hits in the stock `TimeCluster` order (assigned hits in index order, recovered hits in
  the order they are added; `timecluster.py` carries this order key when an mpr path is on), and the per-panel sort with
  the libstdc++ `std::sort` (introsort, not stable above 16 hits);
- float32 values with the double-precision steps of the C++ (`1.0 - c2`, `1.0/res2`, the loop counts, the Compton
  binning, `polyAtan2`'s `+ M_PI`, `HelixTool`'s loop count, `LsqSums4`), and the float `cos` / `sin` where stock calls
  them;
- no fused multiply-add: XLA contracts `a*b + c` on CPU and no flag turns that off, so each product passes through a
  bitwise guard that the compiler cannot fold;
- the time cluster's calo cluster (with the calo clusters of `Chain(tc_calo=True)`): above `CaloClusterMinE` it
  adds `CaloClusterWeight` to the circle's and the helix's straw-hit counts and to init_dzdp's, and a point to the
  z-phi and z-t fits, as stock does; the merged seeds carry fz0, their hits, t0 (the z-t fit intercept, as
  HelixSeed::_t0) and their cluster for the track fit.
- `MergeHelices` with `UseCalo` (the stock default): of two overlapping seeds, the one whose time cluster has a calo
  cluster wins before the hit counts (time clusters can share hits through TimeClusterFinder's hit recovery).

These hold in both precisions; `float32` / `float64` change only the inputs. `tests/mpr_reference.py` is a literal
transcription of `findHelicesInTC` with these semantics, and the unit test requires the port to match it bit for bit.
Each time cluster's hits are gathered into 64 slots, and the finder runs on all the clusters of a batch at once; a
cluster with more hits runs alone with 128 or 256 slots (`CLUSTER_TIERS`), so it sees all its hits as in stock
(`<path>:overflow` counts clusters with more than 256 hits, which keep their first 256). Where the sort reaches
its depth limit, the port heap sorts the range as libstdc++ does (`<path>:fallback` counts these events). The seed fit
and its cuts use the response layer: one scalar KalSeed factor from the development shards (`ks` = stock KS/HS over
device KS/HS = 0.9909), in both shipped response files.

Device on stock digis, against the stock replay (development: 19,543 events; held-out: 19,627):

| | stock | float32 | float64 |
|---|---|---|---|
| development: time-cluster / helix filter passes | 17,949 / 17,452 | 17,949 / 17,452 | 17,949 / 17,452 |
| held-out: time-cluster / helix filter passes | 18,056 / 17,562 | 18,056 / 17,562 | 18,056 / 17,562 |
| held-out path acceptance, paired difference | 0.8831 | -0.33 +- 0.10 pp | -0.16 +- 0.10 pp |

The validation below is on the v13_41 port; the v13_52_00 port is pending its rerun. The panel hits are those of
stock (bit for bit) and the hit ratio uses `HelixTool`'s nominal face z, so the finder sees stock's inputs. All helix quantities agree with the stock printout in about 98.6 % of the events with a time
cluster (both precisions give the same helices); the hit ratio differs in 0.7 % of the helices. Clusters with more
than 64 hits (28 development and 19 held-out events) and 2 development events with the sort fallback account for part
of the rest. Adding the mpr paths changes no decision of the other paths. The port is not tuned for speed: a decide
job with the mpr paths on takes 0.6-1.5 s per event on four CPU cores (the other paths together take about 3 ms), and
its GPU rate is not measured.

### Calorimeter-seeded helices (cpr)

With `Chain(cpr=True)` the cpr paths run the calo stage, `CalTimePeakFinder` (`cpr.py`) and then `calhelix.py`: the
port of `CalHelixFinder` (with `CalHelixFinderAlg`) per (event, time peak), both helicities, and `MergeHelices` per
event over the finder's seeds in time-peak order, as in Offline v13_52_00 (SimJob MDC2025bj) with mu2e-trig-config
v8_16_00. Since v13_41_01: the seed t0 uses the sine of the dip angle times the fit direction's sign (#2115);
`cleanUpWeightedCircleFit` starts its minimum at `FLT_MAX` (#2118), so the circle cleanup removes hits it used to
keep; the menu sets `fitdirection: upstream` on `TrigCalHelixFinderUe` (trig-config #189), and `calhelix.settings`
reads it (`downstream` or `upstream`, anything else raises). `HelixFilter` reads the merged seeds through `HelixTool` (non-outlier
hits, the nominal face z), with MergeHelices' recomputed chi2dXY / chi2dZPhi. The port equals the literal
transcriptions `tests/cal_helix_reference.py` and `tests/merge_helices_reference.py` bit for bit, as the mpr port does
(float32 values, the double steps in float64, no fused multiply-add, chained divisions kept as written, libstdc++
`std::sort` for the face-ordered hits, the walk order of every face/panel/hit loop for the sums), including the stock
state that crosses calls (the triplet search's shared slope, the rescue trials' add/remove rounding and counters).

Geometry inputs (`calhelix.geometry`): face z and panel azimuths from the nominal tracker (`data/tracker_nominal_panels.json`,
shared with the DeltaFinder port), the calorimeter offset, disk origins and tracker centre as Offline builds them, and
the field z at the tracker origin, `bfield.BZ0` = 1.0117056584464001 T (the stock BFieldManager on the replay geometry,
geom_run1_a with bfgeom_no_tsu_ps_v01, printed at full double precision; the BFieldTest module's 10 decimals are not
enough for a bit-exact seed t0). The port keeps stock's two precisions for it: CalHelixFinderAlg::bz() is a
float (the radius window from minP / maxP), CalHelixFinder's `_bz0` a double (`mm2MeV = 0.3 * _bz0`, which sets the
momentum, beta and the seed t0). A peak keeps at most `CHF_HITS` selected hits (more: `:hxoverflow`); stock behaviour the port
flags instead of reproducing (a findDfDz throw, a non-terminating phi-z cleanup) is in `:hxerr`. The calo-cluster
slots of the peaks are fixed (`CPR_CLUSTERS`, more: `:overflow`). `strawart.py` reads the stored StrawDigis, path
status and HelixSeeds of the stock files; `cpr.calo_batch` adds the event's CaloDigis to a block (with `digi_slots`,
one digi axis per file, so fewer shapes compile).

`KalSeedFilter` (CalSeedFit) is the response layer, as for the tpr and mpr paths: its cuts on the merged seeds'
helix quantities, times a pass factor per path from the development files (both shipped responses, draw keys 600+).

The validation below is on the v13_41 port and the stored v13_41 seeds; the v13_52_00 port is pending its rerun
(the t0 of every seed and some refined circles change).

Validation on the production CE files (Offline v13_41, OnSpill), with `deltafinder=True`; development files 1-5
(14,052 events) and held-out files 6-10 (13,992), the split and the rule (time-cluster and helix stages equal to stock,
every path within 2 % / 2 sigma) declared before the held-out read:

| | development | held-out |
|---|---|---|
| TimeClusterFilter and HelixFilter stages, 11 paths: events that differ from stock | 0 | 0 |
| `cpr_HlxDe_50`, `cpr_HlxUe_40`: discordant events | 0 | 0 |
| 9 `cpr_TrkDe_*` paths (response factors from development): paired difference | factors 0.992-0.997 | -0.16 to +0.13 pp, within 1.9 sigma |

Both precisions; re-run with the measured field, every count above unchanged. Against the stored stock HelixSeeds
(500 events of each of the 10 files plus events 500-999 of files 1 and 6, 6,000 events), the reference finder and
merger and the float64 port reproduce every seed bit for bit, the 7 RobustHelix floats, the helicity and the double
t0: De 3,312, Ue 2,260 seeds; the float32 port gives stock's t0 rounded to float. With the field's 10-decimal print
(1.0117056584) the double t0 is one bit off in 9 % of the seeds; at 1 T every t0 differs (up to 2e-5 ns). In events
where every time peak has fewer straw hits than the paths' TimeClusterFilter minimum, stock never runs the finder
(the filter stops the path first), so no seeds are stored; the decisions do not depend on it.


### Hit ratio and TrackerStatus

`HelixFilter`'s hit ratio is the helix's straw-hit count over the expected faces. Since Offline #2035 (in v13_52_00,
SimJob MDC2025bj) `HelixTool` counts each face crossing with its live fraction: the panel the helix crosses, the
nearest straw of each layer around the crossing, and the share of them with signal in `TrackerStatus` (none of
Absent, NoWire, NoHV, NoLV, NoGas, LowGasGain, NoHVPreamp, NoCalPreamp, Disabled; not suppressed). The filters
(`paths._check_helix`) apply the hit-ratio cut last and skip it when `minHitRatio <= 0`.

`helix.hit_ratio` is the port (transcription `tests/helix_tool_reference.py`), used by `helix.py`, `mpr.py` and
`calhelix.py` (and so the tpr and apr ports, which merge through it). The live table is an input, a boolean per
straw (20,736, unique straw order). By default `Chain` takes it from the conditions it already loads: the dumper's
`dead` flag is stock's own predicate (`TrackerStatus::noSignal || suppress` of the job's TrackerStatus), so the
default follows the replayed job without a DB query. `Chain(tracker_live=...)` overrides it, e.g. with
`helix.live_from_config` (the `Status` rows of `ProditionsService.trackerStatus`: StrawId, mask level, status names or
bits; a `none` mask, like `tracker`, applies to every straw) or `helix.read_status_tables` (the DB tables as text:
TrkPlaneStatus, TrkPanelStatus, TrkStrawStatusLong, TrkStrawStatusShort; quoted fields and extra columns are
accepted, the first two columns are read). With every straw live every live fraction is 1 and the ratio is the
nominal one, bit for bit. As `HelixTool` reads the nominal tracker (`GeomHandle<Tracker>`), `helix.live_geometry`
takes the straws from `helix.nominal_straws` (TrackerMaker's placement with the tracker_v7 parameters, checked against
the shipped nominal panels); aligned conditions are accepted within the face-z tolerance (5 mm). With a dead straw,
the seeds carry `hitratio_live`, and the paths read it when the path's settings have `useTrackerStatus` (every
HelixFilter of v8_16_00).

### Time clusters of the tpr paths (TimeClusterFinder)

`timecluster.py` ports `TimeClusterFinder` (Offline v13_41_01, TrkPatRec, with TrkReco `TrkTimeCalculator` and
Mu2eUtilities `MVATools`), the menu's `TrigTimeClusterFinder` and `TrigTimeClusterFinderUe` (they differ only in
`AveragePitch`). With `Chain(tc_calo=True)` (the one-call path; the calo clusters of the calo stage, so the event's
CaloDigis go in the batch as for cpr) the producers that set `UseCaloCluster` get their calo seeds, with the
`ClusterCaloMVA` net (`TimeClusterCalo.weights.xml`, by default next to the `ClusterMVA` file; or
`tc_calo_mva_path`); without it no calo seed is made. The steps follow the stock module:

- calo seeds first, in cluster order (energy above `CaloClusterMinE`; t0 the calo time corrected to the tracker with
  `CaloShowermaxZ`, t0err `CaloTimeErr`); they blank `PeakWidth` bins around their time bin before the peak search;
- the TH1F time spectrum of the TOF-corrected hit times (ROOT's bin arithmetic, float contents), the bins at or above
  `Ymin` in the order libstdc++'s `std::sort` leaves them (ties included), greedy peaks;
- each hit to the closest cluster within `DtMax` + t0err;
- per cluster: boost's weighted P² median (the order-dependent estimate, the calo cog after the hits) for the
  starting time and position, the azimuth prefilter (`polyAtan2`, `Angles::deltaPhi`), boost's weighted mean and lazy
  variance, the MLP refinement and recovery (`MVATools::evalMVA`'s sums in order, glibc's `expf`), `MinNHits`. A calo
  cluster keeps its t0 and uses `ClusterCaloMVA`.

Float where stock computes in float, double where it promotes (TrkT0's t0 and t0err are doubles; the chain returns
them in its precision), no fused multiply-add. `tests/time_cluster_reference.py` is the literal transcription; the
port equals it in both precisions. Fixed capacities, flagged in `<path>:tcoverflow` (bits in `timecluster.py`): 64
spectrum bins at or above `Ymin`, 16 peak clusters per event, the calo clusters' slots (`CPR_CLUSTERS`).

Against the stored stock time clusters (1,500 CE and 1,500 cosmic events, stock panel hits and calo clusters as
input; cluster count and per cluster the hits in order, t0, t0err, position, straw count and calo cluster): the
transcription and the port (both precisions) equal stock in every event (CE De 1,096 clusters (847 calo-seeded), Ue
1,397 (296); cosmic De 2,378 (516), Ue 2,395 (568)).

In the chain, `Chain(tc_calo=True, tpr_helix=True, deltafinder=True)` on the v13_41 stock replays (production menu,
`UseCaloCluster: true`; CE files 1-5 development, 6-10 held-out; cosmic file 1 development, 2-3 held-out), both
precisions:

| | CE development (1-5) | CE held-out (6-10) | cosmic development (1) | cosmic held-out (2-3) |
|---|---|---|---|---|
| events | 14,052 | 13,992 | 8,269 | 16,567 |
| events whose device time clusters differ from stock (De / Ue finder) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| time clusters (calo-seeded), De / Ue | 10,369 (7,973) / 12,985 (2,606) | 10,426 (8,028) / 13,158 (2,687) | 13,125 (2,861) / 13,100 (3,166) | 26,349 (5,634) / 26,082 (6,285) |
| tpr TimeClusterFilter stage, events that differ from stock (7 paths) | 0 | 0 | 0 | 0 |
| tpr HelixFilter stage, events that differ from stock (6 paths) | 0 | 0 | 0 | 0 |
| events with `tcoverflow` / `rhoverflow` | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 2 |

The flagged `rhoverflow` events do not change a decision. `tpr_HlxDe_30p_IPAPhi`'s final decision differs in 0 / 3 /
0 / 42 events, all in files after the first: the D0-phi prescale counter restarts per file on the device and runs
over the art job in stock (see [tpr helices](#helices-of-the-tpr-paths-robusthelixfinder)). Its call sequence now
equals stock's in every event (the TimeClusterFilter stage does), the case where the counter carried over the files
gives stock's final decision. A decide job takes 0.23-0.27 s per CE event and 0.76-1.01 s per cosmic event on four CPU
cores, compiles included (the time clusters alone: 0.8 ms per CE event and 4.4 ms per cosmic event, both finders);
the GPU rate is not measured. The KalSeedFilter stage stays the response layer.

### Helices of the tpr paths (RobustHelixFinder)

With `Chain(tpr_helix=True)` (which needs `deltafinder=True`; the one-call path only) the tpr paths take their helices
from `rhelix.py`, the port of TrkPatRec `RobustHelixFinder` (with TrkReco `RobustHelixFit`) at Offline v13_52_00
(SimJob MDC2025bj), the menu's `TrigHelixFinder` and `TrigHelixFinderUe`, and of `MergeHelices` (`TrigHelixMergerDe`
/ `Ue`). Per time cluster it follows the stock module: the face-ordered hits (libstdc++ `std::sort` by unique face,
then unique panel), the hit prefilter (boost P² medians), the median circle fit over hit triplets (unique faces,
MedianCalculator's weighted medians), the phi-z init and fit (a low-lambda pair skipped, not ending the scan),
both helicities, the hit clean-up, `updateT0` (boost's weighted mean and variance, the calo cluster's time first) and
`pickBestHelix`. Float where stock computes in float, double where it promotes, no fused multiply-add, and the float64
divisions by a scalar made elementwise (XLA compiles them as reciprocal products, 1 ulp off).
`tests/robust_helix_reference.py` is the literal transcription; the port equals it in both precisions.
`MergeHelices` keeps a seed whose time cluster has a calorimeter cluster over an overlapping one without (`UseCalo`).

Since v13_41_01 three RobustHelixFinder / RobustHelixFit rules changed (Offline#2128, #2135; the upstream PR reports
about a quarter of the TPR helices changing): the hits of a face are contiguous (v13_41_01 sorted by panel alone, so
a face's index range also covered the other face of its plane), the median fit compares global faces (v13_41_01 the
face within a station) and fitFZ skips a pair below `fitFZMinLambda` instead of ending the scan over its partners.
The comparisons below are of the v13_41_01 port against v13_41 stock; the v13_52_00 port against v13_52_00 stock
replays is pending.

Fixed capacities, flagged in `<path>:rhoverflow` (bits in `rhelix.py`): 96 selected hits per time cluster, 16 seeds
per event.

Against the stored v13_41 stock seeds (1,500 CE and 1,500 cosmic events, stock time clusters as input; every field
and hit list equal): the v13_41_01 transcription equals stock on every finder seed (CE De 1,051, Ue 1,282; cosmic
De 1,147, Ue 1,225), the port equals the transcription in both precisions, and the merged seeds equal stock (CE 1,039 / 1,032,
cosmic 1,083 / 1,106).

With the exact time clusters (`tc_calo=True`) the tpr HelixFilter stage equals stock in every event of the
production replays ([tpr time clusters](#time-clusters-of-the-tpr-paths-timeclusterfinder)). Before that port the
device time clusters had no calo seeds and an approximate hit membership, and the chain was compared with stock
replays of the v13_41 menu with
`UseCaloCluster: false` on both tpr finders (CE files 1-5 development, 6-10 held-out; cosmic file 1 development, 2-3
held-out), and the rule (the tpr HelixFilter stage equal to stock in every event whose device time clusters equal
the stored stock ones, hit lists in order; the other events counted) declared before the held-out read, both
precisions:

| | CE development (1-5) | CE held-out (6-10) | cosmic development (1) | cosmic held-out (2-3) |
|---|---|---|---|---|
| events | 14,052 | 13,992 | 8,269 | 16,567 |
| tpr HelixFilter stage (6 paths), events with equal time clusters that differ from stock | 0 | 0 | 0 | 0 |
| events whose device time clusters differ, De / Ue finder | 86 / 218 | 100 / 230 | 1,760 / 1,704-1,705 | 3,644 / 3,452 |
| tpr TimeClusterFilter stage, events that differ from stock (per path) | 0 | 0-2 | 66-96 | 123-193 |
| events with `rhoverflow` | 0 | 0 | 2 | 2 |

`tpr_HlxDe_30p_IPAPhi` is left out of the HelixFilter-stage row: its HelixFilter applies the D0-phi prescale on the
host, after the stage the chain reports, so only its final decision can be compared. Stock's prescale counter counts every
HelixFilter call over the art job, and the replays ran one job over all files of a sample, while `run.py` and
`bench.py` restart the counter for each file (equal to stock only for one-file jobs). With the counter carried across
the files and fed with stock's call sequence, the final decision equals stock in every event with equal time clusters,
both precisions: 0 of 28,044 CE events differ, and the 18 cosmic events that differ (7 / 5 / 6 in files 1-3) all have
differing time clusters. Fed with the device's own call sequence, the TimeClusterFilter-stage differences shift the
counter in the cosmic files: 168 events differ, 135 of them with equal time clusters (CE: 0).

With the stock time clusters as input the finder reproduces the stock seeds, so the differences in that table are
those of the earlier time clusters. A decide
job with `tpr_helix=True` (and DeltaFinder) takes 0.13-0.30 s per CE event and 0.40-0.57 s per cosmic event on four
CPU cores, compiles included (the finder alone: 14-17 ms per CE event and 60-92 ms per cosmic event per finder
instance); the GPU rate is not measured. The KalSeedFilter stage stays the response layer, whose tpr factors were
measured with the compact helices.

### Time clusters of the apr paths (TZClusterFinder)

With `Chain(tz=True)` (which needs `deltafinder=True` and the event's CaloDigis in the batch, as for cpr) the apr
paths take their time clusters from `tzcluster.py`, the port of CalPatRec `TZClusterFinder` at Offline v13_52_00
(SimJob MDC2025bj), the menu's `TrigTZClusterFinder`. It reads the TrigFlagPH panel hits (it skips energy-selected hits flagged Noisy, Dead or
Background) and the `CaloClusterFast` clusters of the calo stage. The stages run in the stock order: per-plane hit
lists in descending time, chunks, combined chunks, recovered hits (LsqSums2 line fits, in float64), combined lines,
proton counting, then the calo step, which attaches matching calo clusters (a second match copies the chunk) and
recovers clusters around unmatched ones. The port equals the literal transcription `tests/tz_cluster_reference.py`
(float32 where stock computes in float, libstdc++ `std::sort` with its ties, no fused multiply-add). Its v13_41_01
form equalled the stored v13_41 stock TimeClusters, hit list in order, t0, nsh and calo cluster, in every event
checked (1,500 CE and 1,500 cosmic events, from the stored TrigFlagPH flags); the check against v13_52_00 stock is
pending. `strawart.decode_time_clusters` reads the stored TimeClusters.

`TimeClusterFilter` reads `nStrawHits` and, with `requireCaloCluster`, the cluster's calo cluster (`apr_TC_calo`:
minimum 15 straw hits, with a calo cluster). The other apr paths' time-cluster stage is the same filter without the
calo requirement, so with `tz=True` it is exact too; their helix and track stages stay the approximation and the
response layer.

Fixed capacities are flagged instead of reproduced (aux array `<path>:tzoverflow`): 64 chunks from the chunk step,
16 chunks appended by the calo step, 16 output clusters (the production files reach 29, 3 and 8).

Since Offline#2116 (in v13_52_00) the calo recovery starts from a fully reset chunk record: a recovered cluster is an
electron cluster (energy selection 1) whenever it has `clusterThresh` straw hits. Before, it kept the energy selection
of the last chunk stored before it, possibly in an earlier event, which the port carried across events and flagged
(`tzindet`) where unknown; that state and the flag are gone, and events are independent. Recovered clusters that
v13_41_01 counted as proton clusters are now electron clusters, so the apr time-cluster stage can differ from the
v13_41 replays below in events with such a recovery.

Validation of the v13_41_01 port on the v13_41 menu replays of [Calorimeter paths](#calorimeter-paths) (CE files 1-5
development, 6-10 held-out; cosmic file 1 development, 2-3 held-out), the rule (the apr time-cluster stage equal to
stock in every event, no discordant `apr_TC_calo` event) declared before the held-out read, both precisions (the
v13_52_00 port: the comparison with v13_52_00 stock replays is pending):

| | CE development | CE held-out | cosmic development | cosmic held-out |
|---|---|---|---|---|
| events | 14,052 | 13,992 | 8,269 | 16,567 |
| apr time-cluster stage (14 paths): events that differ from stock | 0 | 0 | 0 | 0 |
| `apr_TC_calo` passes, stock / device | 7,676 / 7,676 | 7,709 / 7,709 | 3,790 / 3,790 | 7,558 / 7,558 |
| `apr_TC_calo` discordant events | 0 | 0 | 0 | 0 |
| flagged events (`tzoverflow`, and the v13_41_01 port's `tzindet`) | 0 | 0 | 0 | 0 |

A decide job with `tz=True` (and the cpr calo stage) takes 0.07-0.24 s per CE event and
0.3-0.9 s per cosmic event on four CPU cores, compiles included; the GPU rate is not measured.

The apr response factors (`data/response_ce_dio.json`, `data/response_rpc.json`) were measured with the approximate
time clusters (`tz=False`); with `tz=True` they have not been measured again.

### Helices of the apr paths (AgnosticHelixFinder)

With `Chain(tz=True, apr_helix=True)` (`apr_helix` needs `tz`) the apr paths take their helices from `aprhelix.py`,
the port of `AgnosticHelixFinder` (Offline v13_52_00, SimJob MDC2025bj, CalPatRec; the menu's `TrigAprHelixFinder`,
on the TZ electron clusters), followed by `MergeHelices` (`TrigAprHelixMerger`); `HelixFilter` reads the merged seeds through `HelixTool`
as for the cpr paths. Per time cluster the port runs the stock search: the hits laid out as `tcHitsFill` leaves them
(the stopping target at z = FLT_MAX, the calorimeter cluster, then the cluster's hits sorted by z with libstdc++'s
`std::sort`, its heap-sort fallback included), the triplet loops with their break / continue rules, the seed circle
(`LsqSums4`), the phi-z lines, the 2-pi resolution, the line refinement, the final seed, the hit recovery and the save
cuts, with the stock state that crosses triplets and helices (segment, seed, averaging flags; `inHelix` also for
seeds dropped by the energy cut) and the stock arithmetic (float where stock computes in float, double for the
`LsqSums` sums and the double promotions, no fused multiply-add). `tests/agnostic_helix_reference.py` is the literal
transcription; the port equals it in both precisions. Constants from the geometry: the field at the detector origin,
1.0117056584 T (the stock field map; it enters the transverse-momentum and momentum windows), and the calorimeter
offset (diskCaseZLength + BPPipeZOffset + BPHoleZLength + FEEZLength) / 2 = 159 mm. `MergeHelices` keeps a seed whose
time cluster has a calorimeter cluster over an overlapping one without (`UseCalo`), as stock does.

Fixed capacities, flagged in `<path>:ahoverflow` (bits in `aprhelix.py`): 192 hits per time cluster, 16 accepted
phi-z lines per triplet, 4 saved seeds per time cluster, 8 seeds per event. The proton finder
(`TrigAprProtonHelixFinder`) is not ported; the proton paths (`apr_proton`, since mu2e-trig-config v8_13_00
`apr_proton_p150` / `p250` / `p335`) are skipped.

**Run 1A options (Offline #2038).** The finder's options of Offline v13_42_00 are ported in both the transcription and
the port, both precisions: `maxHelixCandidates` (keep up to K candidate helices of a search, the hit state of each,
and save the one with the most straw hits, then the lowest circle + phi-z chi2/dof), `acceptHelixStrawHits` (save a
candidate with that many straw hits at once), `targetRefitSigma` (refit a candidate whose |d0| exceeds it with the
stopping-target constraint, `targetRefitPhiWindow`, and the phi-z scan over `targetRefitDphiDzBins` slopes; the refit
replaces the candidate when it keeps the hit and viability cuts and at least its straw hits) and `minAliasGap` (the
2-pi alias test after the hit recovery). Their defaults (1, 0, 0, 0.5, 100, 0) reproduce the earlier finder; the
mu2e-trig-config v8_16_00 Run 1A menu (`run1a.fcl`) sets `maxHelixCandidates` 3, `acceptHelixStrawHits` 20 and
`targetRefitSigma` 100 (with `maxSeedLineGap` 600, `maxNHitsRatio` 3, `minNHelixStrawHits` 8, `minNHelixComboHits`
6, `minSeedCircleHits` 5, `minFinalSeedHits` 5, `segMultiplier` 2, `maxSegmentChi2` 4, `maxPhiZResidual` 3). A
finder key the port does not know, or a setting it does not reproduce, is an error. The approximate apr helices
(`apr_helix=False`) do not model these options, so a menu whose apr helix finder sets them is an error when the chain
plans its paths: run the exact finder, `Chain(apr_helix=True, tz=True, deltafinder=True)` (`aprhelix.run1a_options`
names the options found and the entry-point options that select the exact finder: `run.py decide --apr-helix --tz --deltafinder`, the bench's `TRIGGER_DEVICE_APR_HELIX=1 TRIGGER_DEVICE_TZ=1 TRIGGER_DEVICE_DELTAFINDER=1`, `centuple trigger --exact-apr`). Response rows for the approximate helices under Run 1A are not provided.

With K > 1 the finder carries K copies of the per-hit state per time cluster; the diagnostics count the helices the
alias test changed (`nalias`), the candidate selections (`nfin`) and the target refits taken (`nrefit`). The stock
comparisons below were made with the default options (the v13_41 menus); the Run 1A options are checked against the
transcription only, the alias shift on constructed time clusters whose phi-z windings after a z gap are one turn off.

**Scenario.** fastsim's default scenario follows Offline's default, Run 1A (the Run 1A settings of mu2e-trig-config
v8_16_00, `core/conditions/run1a.fcl`); Run 2 stays selectable through the documented scenario configuration of
mu2e-trig-config (`core/conditions/run2.fcl`). The device reads whichever menu the replay carries.

Against the stored stock seeds (1,500 CE and 1,500 cosmic events, stock TZ clusters as input; every field and hit
list equal): the transcription equals stock on 969 / 969 (CE) and 804 / 804 (cosmic) finder seeds, the port equals
the transcription in both precisions, and the merged seeds equal stock (969 / 969, 768 / 768).

In the chain, on the v13_41 menu replays of [Calorimeter paths](#calorimeter-paths), the split and the rule (the apr
HelixFilter stage equal to stock in every event) declared before the held-out read, both precisions:

| | CE development (1-5) | CE held-out (6-10) | cosmic development (1) | cosmic held-out (2-3) |
|---|---|---|---|---|
| events | 14,052 | 13,992 | 8,269 | 16,567 |
| apr HelixFilter stage (12 paths): events that differ from stock | 0 | 0 | 0 | 1 |
| events with `ahoverflow` | 0 | 0 | 2 | 5 |

The flagged cosmic events have a TZ cluster with more than 192 hits (196-253; 6 events) or more than 8 seeds in the event (7 clusters of 32 hits; 1 event); none of them changes a decision.

The held-out event that differs (cosmic file 3) is not a finder difference: the DeltaFinder port flags 3 of its hits
`Background` differently from stock, the TZ cluster then has one more hit, and the finder makes no seed in it, where
stock makes two. With the stock flags the finder reproduces the stock seeds of that event. A decide job with
`apr_helix=True` (and the TZ and calo stages) takes 0.10-0.27 s per CE event and 0.46-0.98 s per cosmic event on four
CPU cores (the finder alone: 2-4 ms per CE event, 0.35-0.4 s per cosmic event); the GPU rate is not measured. The
KalSeedFilter stage stays the response layer, whose apr factors were measured with the approximate clusters and
helices.

### Track fits (LoopHelixFit) and KalSeedFilter

`kinkal.py` ports Mu2eKinKal's `LoopHelixFit` (Offline v13_52_00 (SimJob MDC2025bj), KinKal v3.10.0, the
mu2e-trig-config v8_16_00 fit tables) as `tests/kinkal_reference.py` transcribes it: the seed from the helix
(goodHelix, charge, field at the helix centre), straw hits, straw crossings and the calo hit, the field domains
(BFieldMap::rangeInTolerance with the Mau13 maps), the Kalman passes over the effect list (measurements, materials,
domain walls) with FitState's lazy parameter / weight conversions, Cholesky with the Bunch-Kaufman fallback, CADSHU
and BkgANNSHU (the SOFIE net with OpenBLAS's fused multiply-adds; its output is kept when subnormal, which XLA's CPU
float division would flush to 0), the StrawXingUpdater, MatEnv's energy loss and scattering (hep-simkernels
`fitmaterial`/`fitmaterial_jax`, run with this module's stock-exact arithmetic through their `ops` hook), the
meta-iterations and the extension, goodFit, and KKFit::createSeed's KalSeed (every stored field). Stock doubles are
float64 and stock floats float32 in either precision of the chain, the seeds' TrkT0 t0 included (in float32 the helix
finders also return it as 32-bit words, `t0_bits`, which the fit lanes read); products are rounded on their own and
divisions keep their quotients (XLA's fused multiply-adds and reciprocal rewrites are blocked, see the module
docstring). XLA's CPU double sin, cos, atan2, log, pow, fmod and sqrt equal glibc's on the fits' arguments; exp (the
fit probability, stored as a float) and acos (the straw 'range' path length, which the trigger settings do not reach:
`err` bit 2) are XLA's.

`Chain(kalfit=True, kf_geometry=..., kf_maps=...)` (`decide --kalfit --kf-geometry --kf-maps`, or
`TRIGGER_DEVICE_KALFIT=1` with `TRIGGER_KF_GEOM` / `TRIGGER_KF_MAPS` in the bench) fits the KalSeeds of the paths
whose helix seeds come from an exact port (tpr with `tpr_helix`, apr with `apr_helix`, cpr, mpr) on the device and
applies their `KalSeedFilter` (all 25 instances of the production menu: no momSurface, stereo or plane cuts, the
default SeedOK flag; `minNTrks` 1 or 2) to those KalSeeds. These paths then run without response draws. Inputs the
user supplies, nothing shipped: the aligned straw axes (a StrawHitTableDumper conditions dump with the straw mid
points and directions: alignment displaces the straws by up to 0.8 mm from the wires) and the field-map directory
(DSMap, TSdMap, DSExtension, WorldMap .header / .bin). The straw hits then also carry `eend` and `dtime`, and the panel
hits their member indices (`pind`); the defaults are unchanged.

A fit lane is one helix seed; lanes run one after the other inside the device call (a fit's control flow does not
vectorise across seeds). Capacities with `overflow` bits per path (`:kfoverflow`): 96 straw hits per fit (the replays reach 91),
160 field domains (146) and 264 trajectory pieces (155). `err` bits (`:kferr`) flag stock behaviour the port does not reproduce (a field point
on a map's last grid plane, the 'range' path, a loop past its cap, an untranscribed hit state). The HelixSeed status
word (copied into the KalSeed's) is the finders' constant word of a saved seed, and for RobustHelixFinder that word
plus the circle / phi-z / helix convergence bits of its fit (`rhelix.py` returns them).

Changes from the earlier reference (Offline v13_41_01, KinKal v3.9.0) that reach the trigger fit: the electron
radiative loss of KinKal #236 with the ElectronBrehmsFraction of Offline
[#2168](https://github.com/Mu2e/Offline/pull/2168) (0.03 -> 0.09277414; a menu with another release's fraction
raises); `PiecewiseTrajectory::zTime` with `LoopHelix::zTime`'s iteration for the straw-hit and calo hints and goodFit
(Offline [#2204](https://github.com/Mu2e/Offline/pull/2204)); `PiecewiseTrajectory::t0` with its fallback (KinKal
#231; the KalSeed t0 segment); the LoopHelix z reference (0 in the fit: only the sign of a zero local z changes);
KKFit::createSeed clearing ExtrapFailed / RangedOut ([#2084](https://github.com/Mu2e/Offline/pull/2084));
KalSeedFilter's unsigned minNStrawHits and fitdirection check ([#2208](https://github.com/Mu2e/Offline/pull/2208));
the per-straw `strawHalfPropVelocity` of Offline [#2112](https://github.com/Mu2e/Offline/pull/2112) (the hit lines'
propagation speed). The piece search is libstdc++'s `std::lower_bound` bisection (KinKal #227) instead of a scan of
all 264 slots. Not used by the trigger fit: extrapolation, the gradient covariance transport, calorimeter material
(`AddCaloMaterial`, `ToCaloMaterial` [#2223](https://github.com/Mu2e/Offline/pull/2223): extrapolation only),
TrackUpdaters and MaterialScale (default 1).

One switch selects the reference the fit reproduces, with every release-dependent rule together
(`kinkal.KINKAL_RELEASES`; `Fitter(..., kinkal_release=...)`, `TRIGGER_KF_KINKAL` in the chain, where an empty or
unknown value raises): `v3.10.0` (the default) is Offline v13_52_00 (SimJob MDC2025bj) with KinKal v3.10.0, all the
changes above; `v3.9.0` is Offline v13_41_01 with KinKal v3.9.0, for replays made with that release: the earlier
radiative loss with ElectronBrehmsFraction 0.03, Mu2eKinKal::zTime's single step per piece, the front-piece t0 without
fallback, no zref, the seed's ExtrapFailed / RangedOut bits kept, and KalSeedFilter's v13_41_01 configuration handling
(minNStrawHits a truncated double, an unknown fitdirection cuts nothing). The per-straw `strawHalfPropVelocity` and
StrawResponseMaker's length checks (drift resolution vectors, eBins and TOT tables) are configuration, the same code
in both releases: they follow the menu in either mode. The switch covers the fit and KalSeedFilter only: the other
chain stages (hit reconstruction, time clusters, helix finders, calorimeter) keep their own settings, the v13_52_00
ports by default, so `TRIGGER_KF_KINKAL=v3.9.0` alone does not make a chain replay a v13_41_01 trigger.

Validation against stock (Offline v13_41_01 replays of the production menu, both precisions, before the move to
v13_52_00; the comparison with Offline v13_52_00 (SimJob MDC2025bj) replays, with the current default conditions
(Sim_best v2_0, which includes #2112), is pending; the v3.9.0 mode against the v13_41_01 replays is pending too): the
transcription equals the stored stock KalSeeds of all five instances, every field, on 10 CE and 3 cosmic files; the
port equals the transcription lane by lane. In the chain, tpr, apr and cpr give stock's KalSeeds and decisions on CE
files 1-10 (18,490 TrigKSFDe, 18,167 + 17,658 TrigAprKSF / TrigAprUeKSF, 15,020 TrigCalSeedFitDe KalSeeds, 0
discordant events) and on cosmic samples, and the other paths are bit-identical with `kalfit` off. mpr is not yet
validated: with the calo cluster, 3,712 of 3,758 KalSeeds on CE files 1-2 equal stock, before the `UseCalo` merge fix;
the fit itself is exact on every mpr seed that equals stock's. Post-compile CPU rate of a chain with `kalfit` (4
cores, CE): 0.11-0.18 s per event for tpr, apr and cpr; compile takes 10-23 minutes per chain.

### Calorimeter paths

`calo.py` ports `CaloHitMakerFast` and `CaloClusterFast` (Offline v13_52_00, SimJob MDC2025bj: CaloDigi times in ticks,
`CalCalib` from the configuration) and the calo filters; `calopaths.py` reads the paths from the menu
(`PrescaleEvent`, the calo stage, the filter); `calorun.py` decides them on stock art files and compares them with the decisions and clusters stored
there. The geometry is built as Offline builds it (`calogeom.py`, from Offline's crystal file in `data/`). The port keeps
the stock orders where they decide a result:

- digis in (SiPM id, t0) order, hits per crystal in pulse creation order, float pulse averaging;
- the cluster seeds sorted with libstdc++'s `std::sort` on stock's comparator itself (times within 1 ps compare by
  crystal id, so it is not a strict weak order), the seed window found with stock's iterator scan as
  [Offline#2121](https://github.com/Mu2e/Offline/pull/2121) left it: used hits flagged in their own vector, and the
  backward scan testing the hit before the window start, so it reaches the first hit (v13_41 had a used-hit sentinel
  that also marked the hit whose index equals the number of selected hits, and a scan that never reached the first
  hit);
- clusters grown breadth first in stock's neighbour order (first ring, then second), members sorted by energy with
  `std::sort`, every sum in the stock order;
- `CaloLikelihood` as [Offline#2123](https://github.com/Mu2e/Offline/pull/2123) left it: template bins from
  `TAxis::FindFixBin` (1-based, 1e-17 outside bins 1..N, fixed and variable bins), the radial slices projected over
  x bins `FindFixBin(start)` .. `max(that, FindFixBin(start + step) - 1)` and normalised only when their area is
  positive, the energy term from the cluster energy in the radial slices, the radial term counted once, and every
  template checked for presence and class (v13_41 had 0-based bins, an energy term that was always 0 and the radial
  term twice);
- `CaloNNEval`'s MLP with sequential float sums, `ClusterUtils`' moments.

The validation below is that of the v13_41_01 port against v13_41 stock. The v13_52_00 scan keeps hits that v13_41
lost (stock's PR reports more CE events with a fast cluster of at least 80 MeV), and the v13_52_00 likelihood
changes the `calo_photon` decisions, so clusters and the calo path decisions change; the port is to be validated
again against v13_52_00 (MDC2025bj) replays.

On the production CE files (Offline v13_41, OnSpill; development 14,052 events, held-out 13,992), the device clusters
equal the stored stock clusters in every field and the 11 paths have no discordant event, in both precisions.
`calo_cosmic` and the two prescaled digi-count paths do not fire on these files. They are validated against the
v13_41 menu replayed in stock on other digis, with the device deciding the same files:
- **cosmic digis** (`CosmicSignalOnSpill`, MDC2025be, 3 files, 24,836 events; their digitiser and calo trigger modules
  are those of v13_41, except `CaloClusterFast`, which the replay runs in its v13_41 form): one development file, two
  held-out. Clusters equal in every event and no discordant event on the 11 paths, in both precisions; `calo_cosmic`
  passes 739 / 1,469 events (development / held-out), `minBias_CDCount` 14 / 44, `calo_N0Source` 2,668 / 5,536.
  `CaloCosmicCalib` calls `abs` on floats: the float overload is the one stock takes (the int one would change 30
  development and 44 held-out decisions).
- **the CE files with the two prescales lowered** (`CaloN0SourcePS` 3, `MinBiasCDCountPS` 1), development 1-5 and
  held-out 6-10: no discordant event; `calo_N0Source` passes 4,693 / 4,670 events, `minBias_CDCount` none (every CE
  event has fewer than its 200 calo digis).

**Inputs from the calorimeter fast simulation.** The stage reads CaloDigis as the `CaloDigiMaker` writes them
(SiPM id, `t0` in 5 ns ticks, waveform, peak position). It does not read the clusters of the calofastsim device chain
(`calofastsim.device_chain`): those come from the offline reconstruction (template fit, `CaloClusterMaker`), which the
trigger does not run. To run on simulated events, the stage takes the chain's digis:
- only the chain's `"waveform"` digi response makes digis; the default `"parametric"` response draws hits and makes
  none;
- the chain's digis carry `t0` in ticks (as `CaloDigiMaker` at v13_52_00), but the device chain's digi dictionary
  has no peak position (the host `digi.extract_digis` has it), which the stage needs.

The per-entrant shower library (`calofastsim.showers.entrants`) replaces the chain's shower draw; digitisation and
everything after it stay the same. When it becomes the device default, the calo stage does not change, but its
inputs do: the library adds the inner-edge entrants (its inner-edge face), so the clusters near the inner radius, and
with them the calo path rates, are validated again against stock on the chain's output.

## Use

The response layer is chosen per process with `--response` (bench: `TRIGGER_DEVICE_RESPONSE`; `beamfastsim.centuple
trigger --response`): the named responses of `response.py`, shipped in `data/`, or a response JSON file.

| `--response` | file | binned rows | built from |
|---|---|---|---|
| `ce` (default), `dio` | `data/response_ce_dio.json` | the 12 `apr_(Trk\|Hlx)` paths | CE + DIO development shards |
| `rpc` | `data/response_rpc.json` | the 19 `(tpr\|apr)_(Trk\|Hlx)` paths | RPC development shards |
| `none` | - | no response layer (probability 1) | - |

Paths without a binned row keep the scalar hs/ks factors from CE development shards (`response`) in both files.
`ce` is the default of `decide` and the bench. `beamfastsim.centuple trigger` defaults to `none`: its `assemble` step
applies the on-spill trigger table (trigcal) by default, which replaces the response layer; pass `--response ce` for
decisions used without the table.
Development runs (inputs of `response`, `response-binned` and trigcal) use `--response none`; `response` and
`response-binned` refuse a decide output with a response layer.

**Stale rows.** Every shipped row names the menu it was measured with (`measured_with`): `data/response_menu_v13_41.json`
holds the module tables of the rows' paths in the stock replays of the Offline v13_41 production digis. The chain
compares that record with the path in the menu it runs (`response.stale`): a module of another label, or any setting
that differs (filter cuts, finder, hit and fit settings; not collection tags, labels or diagnostics), is reported. It
still applies the row, warns, and lists the paths in `response_stale` (also in the decide output); paths disabled by
their prescale are not reported. Known changes are noted in the rows (`stale`): `apr_Hlx_30` (now its own AprHlx30
time-cluster and helix filters, it ran the apr_Hlx_50 ones), `apr_TrkDe_75_D0200` (its own helix filter) and
`apr_TrkUe_80m70p` (helicity cuts swapped: 70 MeV/c positive, 80 negative), mu2e-trig-config #198; `apr_proton` (split
into `apr_proton_p150` / `p250` / `p335`, #191; not on the device). A Run 1A menu (finder options of Offline #2038,
time-cluster straw-hit minima of 10 instead of 15) is reported for every apr path. A row built by `response-binned`
drops the record.

Re-measurement is pending (phase 2), from stock replays of mu2e-trig-config v8_16_00 at the Run 1A default conditions
(MDC2025bj, Sim_best v2_0), and Run 2 rows for the Run 2 scenario: `apr_Hlx_30`, `apr_TrkDe_75_D0200`,
`apr_TrkUe_80m70p`, and every other row `response_stale` reports for the menu in use (under Run 1A, every apr row).
Until then the shipped rows are applied with the warning.

```bash
# development shards: device decisions, then the response layer from the stock replay of the same shards
python3 -m trigger.device.run decide --dump dev/*/trgdump.root --menu replay.fcl --tc-mva TimeCluster.weights.xml \
    --response none --logs dev/*/replay.log --prepared PREPARED --output dev.json
python3 -m trigger.device.run response --logs dev/*/replay.log --device dev.json --menu replay.fcl --output response.json
# held-out shards: paired per-path comparison with the stock replay
python3 -m trigger.device.run decide --dump hold/*/trgdump.root --menu replay.fcl --tc-mva TimeCluster.weights.xml \
    --response response.json --logs hold/*/replay.log --prepared PREPARED --output hold.json --check-hits
```

Binned response for the apr paths with a helix stage (AgnosticHelixFinder is not ported, and one scalar factor
from CE does not carry to other samples): decide with `--response none` on the development shards of each sample, then

```bash
python3 -m trigger.device.run response-binned --device ce_dev.json dio_dev.json \
    --logs-sets "ce_dev/*/replay.log" "dio_dev/*/replay.log" --prepared PREPARED --base response.json \
    --output response_binned.json
```

Each `apr_(Trk|Hlx)` path (`--paths`) gets one pass probability, binned in the straw hits of the event's best time
cluster (`--edges`) and the momentum of the best device helix (`--edges-p`); it replaces that path's hs/ks factors.
Every other path keeps its row from `--base`, so its decisions are unchanged. This is how `data/response_ce_dio.json`
was built (the `ce` and `dio` response). Held-out shards, device on stock digis, paired per event with the stock replay
(device - stock):

| | DIO float32 | DIO float64 | CE float32 | CE float64 | CE, scalar response (float32 / float64) |
|---|---|---|---|---|---|
| apr_TrkDe/TrkUe (11 paths) | -0.73..+0.94 pp | -0.76..+0.05 pp | -0.86..+0.48 pp | -1.00..+0.42 pp | -0.09..+0.84 / +0.30..+1.04 pp |
| apr_Hlx (2) | -0.22..-0.10 pp | -0.08..+0.09 pp | -0.68..-0.62 pp | -0.81..-0.69 pp | +0.04..+0.16 / -0.09..+0.11 pp |

On DIO the scalar response was +3.5..+7 pp. On CE the binned response is no better than the scalar one: it moves single
apr paths by up to 1.9 pp and apr_Hlx to -0.7 pp, and on OnSpill CE (stock digis) its apr paths are -1.13..+0.15 pp,
worse than the scalar response there. The scalar-only file is not shipped; build it with `response` and pass it as a
file to compare.

**Per-process response (RPC).** The response from CE shards does not carry over to RPC events. In RPC events the stock
helix and seed-fit stages lose 9–19 % of the events whose device helix passes, against 2–3 % in CE events, at
the same helix momentum, hit count and time-cluster time, and at the helix stage for e- and e+ alike. The cause is not yet
found (not the DeltaFinder flags, not MergeHelices). Build an RPC response from RPC development shards instead, with
every tpr/apr track and helix path binned and momentum rows for the RPC spectrum (`--response rpc`, built as below,
for both precisions); use it only when simulating RPC:

```bash
python3 -m trigger.device.run response-binned --device rpc_dev.json --logs-sets "rpc_dev/*/replay.log" \
    --prepared PREPARED --paths "^(tpr|apr)_(Trk|Hlx)" --edges 0 15 20 25 30 35 40 50 60 80 1000 \
    --edges-p 0 70 80 90 100 110 1e6 --min-count 100 --base response.json --output response_rpc.json
```

Validation on Run 1A production RPC files (5 development, 5 held-out with 31,177 events; stock digis, paired with
the stock replay): within 2 % or 2 sigma on 17/19 tested paths in float64 and 18/19 in float32, against 4/19 and 3/19
with the CE response (misses: `apr_Hlx_30` -4 %, and in float64 `tpr_TrkDe_50_D0200` +3 %). On fast e- e+ pair digis
per generated capture (250,000 captures, the stock files' count), the tpr and apr track paths are 0.98–1.00 of the
stock replay in float64 and 0.96–0.99 in float32 (±0.027), against 1.04–1.30 with the CE response; `apr_Hlx_*`
0.94–0.96. The union over paths stays about 5 % low under either response: on the device the apr paths use the tpr helix
fit, so they fire on the same events as tpr; in stock they partly fire on others.

Inputs: `trgdump.root` from `StrawHitTableDumper` (tracker package) run in the replay job on the trigger's own
collections (`StrawHitTag: TrigMakeSH`, `PanelHitTag: TrigMakePH`, tree `trigph` (`--tree` or `TRIGGER_DEVICE_TREE` for another name)), which also gives the stock hits for
`--check-hits`; `replay.fcl`, `manifest.json` and `inventory.json` from `trigger/replay.py`; the `TimeCluster.weights.xml`
MLP from Offline `TrkPatRec/data`. Timing: `trigger/device/bench.py` with `mu2efastsim.bench`.

Device digis (`trkfastsim.digi.digi_jax.digitize` output: flat `ev`, `sid`, `tdc`, `tot`, `pmp`, ordered by event and
StrawId) go to `Chain.decide` through `digis.blocks`, which packs them into the dense event blocks without a
per-event loop; events without digis keep their place.

`--precision float32` (bench: `TRIGGER_DEVICE_PRECISION=float32`) runs the device arrays in 32-bit, except the stock
double-precision steps of the hit reconstruction and of the mpr finder: those trace in float64 in both precisions
(`exact.py`), so the hits are the same in both. The default `float64` keeps the stock types throughout.
JAX's x64 flag is process-wide, so a process runs one precision. float32 also sets the process-wide
`jax_default_matmul_precision` to `highest`, so the helix matmuls do not run on TF32 tensor cores. The time-cluster MVA
is float32 in both precisions, as stock, and asks for `precision="highest"` itself.

In float64, approximation `x64` paths (`Chain(x64="paths")`, one-call path without kalfit; `decide --approx x64=paths`;
the bench's `TRIGGER_DEVICE_X64=paths` with `--approx x64=paths`, which must agree) traces the chain
as the float32 chain and makes the response layer's float64 draws in 32-bit arithmetic: each draw `u < f` is compared
as its threefry words against `ceil(f 2^52)` (`paths.draw_words`, `paths.below64`), and the binned response's edges
are rounded up to float32 (`paths.edges_up32`), so the time-cluster bins and the draws are the float64 chain's. The
float stage results are float32 values, and the helix cuts and the binned response's momentum axis read them, so the
decisions equal the default (`all`) float64 chain's only as measured: on the development dumps all of them do. The
level runs the one-call path (as `--kalfit` does), and a process keeps one x64 mode.

### Batching and CPU settings

`trigger/device/bench.py` batches events by digi count (`TRIGGER_DEVICE_ORDER=hits`, the default; `input` keeps the
dumps' order in each batch): every block pads its hit axis only to its own largest event, and the per-event results
are put back in event order before the prescale counter, so the decisions are the same bit for bit. The hit-axis
floor is `TRIGGER_DEVICE_HMIN` (default 64, as `hits.pack_events`).

`run.py decide` batches the same way (`--order hits`, the default; `--order input` keeps the dumps' order).

On a CPU backend (one core per process, as a grid slot) `run.py decide` uses tiered blocks (`run.tiered_batches`,
hit-axis floor 32, `--hit-budget` padded hits per block, default 2^18) with the one-call path by default
(`run.CPU_BATCHING`, `run.decide_layout`), with `--kalfit` and `--approx x64=paths` too; the compact path stays
available as an opt-in: `decide --compact` (fixed blocks of `--batch`, default 16), or fixed blocks asked for by
`--blocks fixed`, an explicit `--batch` or `--order input` (compact on unless `--no-compact`). Tiered blocks need a
power-of-two `--hmin`. In float64 the compact path can exhaust
the process's memory-map count while it compiles (about 120 executables, each mapped into memory; `vm.max_map_count` is
commonly 65,530), and float32 comes within 2 % of that count; tiered blocks compile one executable per hit tier. On a
GPU `decide` keeps fixed blocks of 512 with the one-call path (`--blocks tiered` asks for tiered blocks there). The
bench's default blocks are tiered on every backend (`TRIGGER_DEVICE_BLOCKS`, see `bench.py`), which
run the one-call path, so on a CPU the bench uses batch 16 and the compact path only without tiered blocks:
`TRIGGER_DEVICE_BLOCKS=fixed`, `TRIGGER_DEVICE_ORDER=input` or `TRIGGER_DEVICE_COMPACT=1` (one CPU core, float32:
tiered one-call 713.1 events/s against fixed compact 388.6, the same decisions on 3 x 13,000 events;
`TRIGGER_DEVICE_BATCH`, `TRIGGER_DEVICE_HMIN` and `TRIGGER_DEVICE_COMPACT=0|1` override the bench's
values). The compact path
refines time clusters and fits helices only on the occupied (event, cluster) pairs (about a quarter of the
`NTC` slots), in per-producer device calls with a host read of the counts between them; pair capacities are 1/4, 1/2 or
all of the batch's cluster slots, and the bench compiles them all in its first pass (setup), so later passes compile
nothing. Same per-cluster computation and the same decisions as the one-call path; on a GPU keep the one-call path
(the host reads would stall the device).

In the compact path's helix fits the XY circle is fitted once per cluster for both helicities, and the lambda coherence
scan (98 lambdas) sums over the XY-selected hits only. Those are at most one per face (72), and the other hits carry
zero weight. The scan runs at the narrowest of 16, 32 or 72 slots that holds the launch's largest selected-hit count,
or over every hit when the hit axis is narrower. The helix outputs are bit-identical to the full scan's in float32 and
float64. One Xeon Gold 6248 core, 6,000 events per pass, same node:

| | float32 (events/s) | float64 (events/s) |
|---|---|---|
| scan over every hit | 781 / 782 | 464 / 458 |
| selected hits only | 838 / 832 (x1.07 / x1.06) | 592 / 595 (x1.28 / x1.30) |

(The second number of each pair is from the run with the two trees on swapped cores.) The three scan widths add
30-55 s of compile at setup. Process memory at these settings is 3.9 GB (float32) / 4.9 GB (float64).

### One-call path on a GPU

The one-call path (the GPU default) keeps the number of sequential loop iterations per batch low. With device loops
off, each iteration is a host round trip; W8 runs with device loops on (`mu2efastsim.devloops`), which keeps the loops
on the GPU, and the fewer iterations still help there:

- Panel hits combine over the run position of the hits in their panel, not hit by hit.
- Time-cluster recovery jumps straight to the next hit that passes the time and phi window, and evaluates the hit MVA
  there.
- The peak scan stops at the last candidate.
- Producers that differ only in pitch (`TrigTimeClusterFinder`, `TrigTimeClusterFinderUe`), and helix finders with the
  same settings, run in one batched call.
- The helix scans are unrolled.
- Cluster refinement and helix fits run only on the gathered (producer, event, slot) pairs with a candidate or a valid
  cluster (pairs, the default; `TRIGGER_DEVICE_PAIRS=0` or `decide --no-pairs` keeps the full batched path). A batch
  with more pairs than one per event and producer takes the full batched path in the same call.

All of these give the same decisions bit for bit. Warm rate on an NVIDIA A100-SXM4-80GB, 13,000 fresh events per pass,
batch 1024, median of 3 runs interleaved in one job:

| | float32 (events/s) | float64 (events/s) |
|---|---|---|
| before these changes | 8,731 | 8,019 |
| fewer loop iterations | 23,179 | 20,553 |
| plus pairs (default) | 29,185 | 27,852 |

Setup with a warm compile cache is 13 s (float32) / 14 s (float64) with pairs, and 9 s / 8 s without.

The results of a batch are then stacked on the device into a few arrays (`Chain.decide_packed`), so they reach the
host in 4 copies instead of about 170, and W8 turns device loops on. Second job, same settings, its own control:

| | float32 (events/s) | float64 (events/s) |
|---|---|---|
| before these changes | 8,740 | 7,994 |
| fewer loop iterations and pairs, device loops on | 31,241 | 28,948 |
| plus packed results, device loops off | 39,594 | 35,383 |
| plus packed results, device loops on (default) | 44,148 | 39,137 |

Device loops on and off give the same decisions on the GPU, bit for bit, and the same as the CPU: 39,000 events x 21
paths in each dtype.

The exact TimeClusterFinder port runs each gathered cluster's loops (P^2 median, MVA refinement, recovery) with its
own iteration counts. On a CPU the gathered clusters run one after the other (side by side with the approximation
tc_loops=once, whose prefilter, refinement and recovery are one pass each); on a GPU they run side by side, in one
vmapped step (`timecluster.LANES` / `_lanes`; one after the other there is a sequential scan of K steps of small
kernels, K the pair capacity: 2 x batch for the two TimeClusterFinder producers). Same job, NVIDIA A100-SXM4-80GB, 13,000 fresh events per pass, batch 1024, median of 3 runs:

| time-cluster lanes on the GPU | float32 (events/s) | float64 (events/s) |
|---|---|---|
| one after the other | 557 | 592 |
| side by side (default) | 23,419 | 20,207 |

The decisions are the same bit for bit as with one cluster at a time (39,000 events x 25 paths in each dtype, on the
GPU).

Three more changes cut the time-cluster stage further on a GPU, again with the same decisions bit for bit:

- The P^2 median update and the cluster-mean sum run `timecluster.UNROLL` steps per loop iteration (4 on a GPU, 1 on a
  CPU), steps past the end masked.
- Refinement looks for the worst member over chunks of `REFINE_CAP` member rows, not over every hit of the event.
- The pair capacity has tiers (`PAIR_TIERS`, 1, 2 and 4 times the base capacity): a batch runs at the smallest tier
  that holds its candidates, and only a batch with more candidates than the largest tier takes the full batched path.
  One branch runs per batch (`lax.switch`).

One job, NVIDIA A100-SXM4-80GB, 13,000 fresh events per pass, batch 1024, median of 3 runs interleaved:

| time-cluster loops on the GPU | float32 (events/s) | float64 (events/s) |
|---|---|---|
| one cluster at a time | 559 | 606 |
| side by side | 22,968 | 20,424 |
| plus unrolled loops, refinement chunks and capacity tiers (default) | 32,393 | 27,132 |

The time-cluster stage alone goes from 31 to 20.5 microseconds per event in both dtypes. The tiers add compiled
branches: setup with a warm compile cache is 58 s, against 32 s before.

The decisions match main bit for bit: 39,000 events x 25 paths in each dtype, on the GPU.

### Helices on the GPU

The batched helix stage (`helices_multi_pairs`) works like the time clusters: the pair capacity has tiers
(`helix.PAIR_TIERS`, 1, 2 and 4 times the base capacity), and a batch runs at the smallest tier that holds its valid
clusters. The lambda scan of every capacity runs on the narrowest of `SCAN_WIDTHS` that holds the batch's largest
count of XY-selected hits per pair, as `helices_pairs` already did. Before, any batch with more valid clusters than the
base capacity took the full path: about 30 % of the blocks of 1024 events in a profile on the GPU.

One job, NVIDIA A100-SXM4-80GB, 13,000 fresh events per pass, batch 1024, median of 3 runs interleaved:

| helices on the GPU | float32 (events/s) | float64 (events/s) |
|---|---|---|
| one pair capacity | 31,503 | 27,376 |
| capacity tiers and scan widths | 35,543 | 37,098 |
| plus the fit's 3 x 3 solves in plain operations (default) | 39,065 | 36,585 |

The circle and Gauss-Newton fits solve their 3 x 3 systems with partial-pivot elimination written in plain operations
(`helix._solve3`), not `jnp.linalg.solve`. A library solve is a cuSolver/cuBLAS call that a CUDA graph cannot hold: it
split the stage's command buffers and ran the helix branch selection on the host, waiting for the device each block.
In one traced pass on the GPU the command buffers dropped from 98 to 21. `_solve3` agrees with numpy's pivoted solve
to 1e-9 relative in float64 (2e-3 in float32 on well-conditioned systems); the float64 rate is within the run-to-run
spread of the row above (33,900-37,500).

The decisions and every packed output array match main bit for bit: 39,000 events x 25 paths in each dtype, on the
GPU. A narrower scan sums fewer slots, so a single fit can round differently from the full scan (float32: 1e-7
relative, in the unit test). The tiers and widths add compiled branches: setup with a warm compile cache is 70 s,
against 57 s before.

`Chain.decide` and `decide_packed` move a batch to the device with one `jax.device_put` of its arrays; `jnp.asarray`
per array ran a small copy program each (about 13 per block). Same decisions bit for bit. Another job, same settings:

| | float32 (events/s) | float64 (events/s) |
|---|---|---|
| main before the helix tiers | 31,627 | 26,534 |
| helix tiers, plain 3 x 3 solves and one device_put per batch (default) | 44,032 | 40,053 |

At this rate the GPU is busy about a fifth of the wall time: the host's per-block cost (command-buffer update and
graph launch, about 12 ms per block of 1024 events) is the limit.

## Data provenance (track fit)

`data/ElementsList.data`, `data/IsotopesList.data` and `data/MaterialsList.data` are Mu2e Offline v13_41_01's
`TrackerConditions/data` material lists (Apache License 2.0), unchanged: the material database that KinKal's MatEnv
reads for the trigger track fit (GeometryService KinKalMaterial). `data/TrainBkgTrigger.dat` is Offline v13_41_01's
`Mu2eKinKal/data/TrainBkgTrigger.dat` (Apache License 2.0), unchanged: the weights of the BkgANNSHU hit classifier
of the trigger fits' last extension meta-iteration. All four are read by the LoopHelixFit transcription
(`tests/kinkal_reference.py`) and its device port (`kinkal.py`).
