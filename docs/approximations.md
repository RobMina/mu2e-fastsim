# Approximations

Each workflow replaces some stock stages with a model: a condensed transport, a library, a response layer. This page
lists them per workflow, with the switch that selects a level where one exists. Each entry also gives the
stock-equivalent alternative. Some approximations have no switch yet. Those are listed as "no switch" and cannot be
selected.

## Selecting levels

Every chain command and the shared timer take the same three options:

```bash
--approx-preset default|fast|fidelity      # all approximations at once
--approx NAME=LEVEL                        # one approximation, after the preset (repeatable)
--approximations FILE                      # a config with an approximations section (JSON, or YAML with PyYAML)
```

A config section names one workflow's levels, or several workflows keyed by name. With `--approx-preset`, the
preset on the command line wins over the file. `--approx` is applied last.

```yaml
approximations:
  W5: {preset: fidelity, pulse_fit: short_window}
  W2: {calo_albedo: none}
```

The presets:

| preset | each approximation at |
|---|---|
| `default` | its default level: what the chain does without these options |
| `fast` | its fastest level |
| `fidelity` | the level closest to stock that the code has; an approximation with no such level stays at its default and is listed under `no_fidelity_path` |

### What the levels do and do not change

- **Defaults.** A default level sets no option, so a run without the options passes exactly the arguments it did
  before. The test suites check that the default levels set nothing.
- **Levels map to existing options.** Each other level sets options the chain already has, for example
  `runchain --below-msc` or `cetracker --complete-outer-wall`.
- **Conflicts are refused.** An option given explicitly with a different value is refused. The exception is a level
  declared to refine an option the run chose (`replaces`, for example one table name to another). Such a level needs
  that option given and never turns an output on by itself.
- **Missing levels are refused.** A level an approximation does not have is refused, and so is an approximation that
  has no switch. Nothing is invented where no path exists.
- **Bench entry points.** The shared timer (`python3 -m mu2efastsim.bench`) finds the declarations in
  `<package>.approximations` from the entry point's package and `--workflow`, and adds the levels' arguments to
  `--kwargs`.
  - An entry point that does not take a level's argument refuses that level. For example, the W1 bench entry runs
    only the condensed chain.
- **Precision is separate.** Device precision (float32 or float64) is not a level here. The chains keep their own
  precision options.

## Provenance

Every run records an `approximations` entry (schema 1):

- `workflow`, `preset` and `overrides`.
- `levels`: what ran.
- `selected`: what was asked for. It differs from `levels` where the run's other options decided otherwise, for
  example no albedo on the NumPy tracker, or the full-length pulse fit without `--jax`. The reason is under
  `effective`.
- `non_default`.
- `no_fidelity_path` and `no_stock_path`.
- `fixed`: the approximations with no switch.

Where each workflow writes it:

| workflow | written to |
|---|---|
| W1 | `beamfastsim.tsdevice`: the NPZ `meta` |
| W2-W4 | `beamfastsim.cetracker`: `handoff.json` |
| W5 | `crvfastsim runchain`: `runchain_stats.json`, the `--emit` file and the `--save-reco` NPZ. `runchain-merge` refuses shards with different levels. `crvfastsim.analyses.runchain_bench`: its report |
| W6 | `mixing.stream_benchmark`: `configuration.json` |
| W7 | the timer report only (the device chain has no command) |
| W8 | `trigger.device.run decide`: the decide JSON |
| W9 | `crvfastsim.design evaluate`: the metrics JSON (`approximations`) |
| W10 | not yet: the chain has no command; `cosmicfastsim.weights.run_muon(scheme=)` takes the level |
| W11 | not yet: no switchable approximation (stages S0-S5 and S6 have fixed ones only) |

Every workflow also writes the entry to the timer report.

To print the record a selection would write:

```bash
python3 -m mu2efastsim.approximations crvfastsim --record W5 --approx-preset fidelity
```

## The table

The table is generated from the declarations; a test keeps it in sync. To regenerate it:

```bash
python3 -m mu2efastsim.approximations beamfastsim crvfastsim crvfastsim.design calofastsim mixing trigger cosmicfastsim stopperfastsim
```

The alternative column says what gives the stock result. For an approximation with no switch, it gives the stock
behaviour and any stock-art route outside the chain's levels:

| alternative | meaning |
|---|---|
| exact port | a level of the chain runs the ported stock algorithm |
| stock art | stock products read from art or EventNtuple replace the approximated stage, through a different input of the chain or a stock job |
| none | the package has no stock-equivalent path yet |

<!-- table: python3 -m mu2efastsim.approximations -->
| workflow | approximation | levels (default first) | fast | fidelity | stock alternative | switch |
|---|---|---|---|---|---|---|
| W1 | `ts_transport`: TS stage: condensed device transport (RK4 in the field bank, ionisation with Urban fluctuations, cumulative Highland scattering, step caps), or the DS stage started from the reference's stock Geant4 DS-entrance states | condensed, stock_ds_entrance | condensed | stock_ds_entrance | stock art: stock DS-entrance states of the reference (art ReadVirtualDetector) feed the DS stage | tsdevice --arm (CLI only; the bench entry runs the fast chain, its TS stage as ts_transport_library sets) |
| W1 | `ds_step`: DS stage step length: 10 mm on a CPU device and 5 mm otherwise in beamfastsim run/point (B3, DS entrance to stops) and in the W1 chain with the library TS (ts_transport_library; default, platform; the W1 chain with the transported TS, the cesob, edepana and centuple beam stages and targets with a foil gap below 10 mm keep 5 mm at this level), 5 mm (fine) or 10 mm (coarse) where set | platform, fine, coarse | coarse | fine | none: Geant4 steps the DS by its own field-propagation limits; the 5 mm step is the closer model. On 105,350 stock DS-entrance muons the 10 mm step passes every declared check against the 5 mm step in both dtypes (stop fraction, foil profile, stop radius, time quantiles, upstream losses) | beamfastsim run/point --ds; tsdevice --ds; bench_chain(ds=) (tsdevice and tslib); transport.Params.ds, transport.b3_ds_step |
| W1 | `ts_vacuum_step`: TS stage step length in vacuum: a long step where its chord crosses no material, stays inside the envelope and does not reach the DS plane, up to 20 mm, capped at a 0.25 mm sagitta and 0.1 rad of turning (default, long), the same without the turning cap (sagitta), or the fixed step everywhere (fixed) | long, sagitta, fixed | sagitta | fixed | none: Geant4 steps at most 20 mm in the TS vacua (bfieldMaxStep), each step in chords of at most 0.01 mm sagitta (deltaChord) at relative error 1e-5; the 0.25 mm sagitta cap of the long and sagitta levels is 25x looser, and the fixed 2.5 mm step is the closer, slower model | tsdevice --vacuum-step, --vacuum-turn-cap; bench_chain(vacuum_step=, vacuum_turn_cap=) (tsdevice only); Settings.vacuum_step_mm, Settings.vacuum_turn_cap |
| W1 | `ts_material_step`: TS stage step length in material: a step is shortened until it holds at most 0.25 mm of material (default, fine) or at most 1 mm (coarse); at both levels a step also loses at most 5 % of the kinetic energy | fine, coarse | coarse | fine | none: Geant4 limits steps in matter by its energy-loss step function and its multiple-scattering step limit; the 0.25 mm cap (the NumPy TS transport's) is the closer model. The coarse level is not validated against it yet (collimator-edge transmission, range-out depth) | tsdevice --material-step; bench_chain(material_step=) (tsdevice only); Settings.material_step_mm |
| W1 | `ts_eloss_dtype`: TS stage energy-loss sampling precision in a float64 chain: the chain's dtype (default, chain), or float32 for the sampler's draws, its mean loss and its Gauss, Gamma and Urban branches, with the ionisation sum, the transport and the DS stage kept in float64 (level float32); a float32 chain samples in float32 at both levels | chain, float32 | float32 | chain | none: Geant4 samples the ionisation fluctuations in double precision; the chain level of a float64 chain is the closer model | tsdevice --eloss-dtype (or TSDEV_ELOSS_DTYPE); bench_chain(eloss_dtype=) (tsdevice only; the bench refuses TSDEV_ELOSS_DTYPE); make_ts_chunk(eloss_dtype=) |
| W1 | `ds_long_step`: DS stage step length in vacuum: up to 20 mm where no foil plane, the IPA wall, the TSdA and OPA regions or an exit surface lies within one step of the start (so none is stepped over), capped at 0.25 rad of gyration and at the flight left before the sampled decay, in beamfastsim run/point (B3) on a CPU device, the DS step everywhere otherwise (default, platform; the W1 chain's DS stage and the cesob, edepana and centuple beam stages keep the DS step at this level), the DS step (short) or the long vacuum step (long) where set | platform, short, long | long | short | none: Geant4 steps the DS vacuum by its own field-propagation limits; both levels are the fastsim's RK4, the long level with up to 4x longer chords in vacuum only. On stock DS-entrance muons the long step passes every declared check against the short one in both dtypes (stop fraction, foil profile, stop radius, time quantiles, upstream losses), alone and with the 10 mm DS step | tsdevice --ds-long; bench_chain(ds_long=) (tsdevice and tslib); beamfastsim run/point --ds-long; transport.Params.ds_long, ds_long_turn, transport.b3_ds_long |
| W1 | `ts_transport_library`: TS stage, TS entrance to the DS entrance plane: drawn from a transfer library of the condensed transport's training transports on a CPU device with the default TS settings, the condensed device transport otherwise (default, platform), the transport everywhere (transport) or the library everywhere (library). The library (beamfastsim.tslib): nearest donors in cos(theta), entrance x, y, u_x, u_y and |p| within the query's fine cell (species, |p| bin and equal-population bins of x, y, u_x, u_y; its species and |p| bin when sparse), among at most a capped window of candidates centred on its cos(theta), no azimuth fold; the donor's |p| change, its transit scaled by the entrance speed ratio, its exit sin(theta) scaled by the query's over the donor's at the entrance, its exit position; a fresh muon lifetime at the DS entrance; the DS stage unchanged. The shipped library is a release asset named in beamfastsim/data/tslib_registry.json (downloaded on first use); TSLIB_PATH names another | platform, transport, library | platform | transport | none: Geant4 transport through the TS; the condensed transport is the closer model (the library is built from it). Held out against the transport on TS entrances (both dtypes, with the 10 mm DS step): counts, DS-entrance p, pT, t, x, the foil profile and the stop-time quantiles agree; the DS-entrance y of entering muons is low by 1.3-1.7 mm (about 3 mm at the lowest |p|) against a 48 mm spread (beam/docs/tslib.md) | tsdevice --ts-library; bench_chain(ts_library=) (tsdevice); bench entry tslib:bench_chain with --prepare tslib:bench_prepare (level library only); tslib.run_chain_library |
| W1 | `pion_nuclear_interactions` (no switch) | always on | - | no level | not modelled: pions reaching the DS are counted, not transported | - |
| W1 | `highland_gaussian_scattering` (no switch) | always on | - | no level | Gaussian Highland, no single-scattering tails (stock: Geant4 Urban MSC) | - |
| W1 | `stopped_pion_and_capture_products` (no switch) | always on | - | no level | stopped-pion daughters, muon capture and decay electrons not produced | - |
| W1 | `ds_layer_physics` (no switch) | always on | - | no level | thin-plane foils with per-layer Highland and restricted loss (stock: Geant4 in the foil geometry) | - |
| W10 | `secondary_weights`: weights of the muons' hard secondaries (muIoni, muBrems, muPairProd above the secondary cut): split (W1, upstream's Mu2eG4ProcessCopier copies per G4Region with its maxEnergy rule and the two decay streams), forced (W2, one forced interaction per process and region crossing at weight the integral of the rate, the analog secondaries there dropped), or analog (every interaction once) | split, forced, analog | forced | split | none: Production's split stage 2 (S2ResamplerSplitMain / MuDIF + FamilySplitSource); stock S2Resampler is the analog level | cosmicfastsim.weights.run_muon(scheme=) |
| W10 | `photonuclear`: muon photonuclear interactions (muonNuclear): library (discrete at Geant4's rate, the muon losing eps, their e+-/gamma above the cut from the pooled Geant4 11.3.2 ShieldingM library of hepsimkernels.munuclear) or mean_loss (their whole loss continuous at its mean, no secondaries) | library, mean_loss | mean_loss | library | none: G4MuonNuclearProcess (G4MuonVDNuclearModel, G4KokoulinMuonNuclearXS; Bertini / FTFP hadronic vertex) | cosmicfastsim.weights.run_muon(photonuclear=) |
| W10 | `pair_xs`: muPairProd rate: table (Geant4's lambda table, below the model's cross section between 0.85 and 1.2 GeV) or model (G4MuPairProductionModel's cross section) | table, model | table | table | none: G4MuPairProduction with its lambda table (the table level) | cosmicfastsim.weights.run_muon(pair_xs=) |
| W10 | `stagec_msc`: stage-C muon multiple scattering: cumulative Highland on the path's x/X0, one Gaussian deflection per chord, no lateral displacement (highland), or none | highland, none | highland | highland | none: G4MuMultipleScattering (WentzelVI) with G4CoulombScattering; Highland is the closer level here | cosmicfastsim.stagec_jax.Settings(msc=) |
| W10 | `stagec_loss_fluct`: stage-C muon continuous loss: the ionisation part fluctuated (Urban, with the constants of the chord's longest material) or at its mean | urban, mean | mean | urban | none: G4UniversalFluctuation (Urban) per step and material | cosmicfastsim.stagec_jax.Settings(fluct=) |
| W10 | `photonuclear_not_split` (no switch) | always on | - | no level | muonNuclear secondaries are made once at weight 1 in every scheme, as upstream's copier splits only muIoni, muBrems, muPairProd and Decay | - |
| W10 | `muon_secondaries_below_cut` (no switch) | always on | - | no level | muon secondaries below the 80 MeV soft-kill energy are not made, also in the calorimeter region where stock keeps them | - |
| W10 | `stagec_interaction_place` (no switch) | always on | - | no level | stage C fires each process at most once per chord, in a label drawn with probability rate x length and at a point of that label on the straight chord; a second interaction of a process on one chord moves to the next chord with material (the count is kept; stock: Geant4's step limit by the interaction length) | - |
| W10 | `stagec_no_em_recoil` (no switch) | always on | - | no level | stage C keeps the muon direction after muIoni, muBrems and muPairProd (only the energy transfer), as the reference weights.run_muon | - |
| W10 | `stagec_forced_on_host` (no switch) | always on | - | no level | the forced scheme (W2) runs in weights.run_muon only; the device has split and analog | - |
| W10 | `stagec_round_solids` (no switch) | always on | - | no level | stage-C geometry: round solids as equal-area n-gons (dsgeometry chord_tol or ngon), cone, polyhedra, torus and sphere solids not yet built (listed by the dsgeometry summary) | - |
| W11 | `stopper_air_above` (no switch) | always on | - | no level | between the stage-C plane above the straws and the stopper the muon crosses air only (mean loss): tracker or support material a shallow muon meets before the stopper is not counted, and a stopper reaching above that plane is refused | - |
| W11 | `stopper_layers` (no switch) | always on | - | no level | the stopper is the boxes of its spec, one uniform material per layer: wraps, fasteners, spacers and supports not listed in the spec are air | - |
| W11 | `stopper_range_out` (no switch) | always on | - | no level | muon range-out in the stopper: hepsimkernels.transport.step_transport (straggled slab loss, CSDA range with range straggling near the end, Highland kinks per step); the stop point is placed at the straggled range past the material's mean entry in the step, and one that falls in an air gap moves back along the track to the box it left (at most 5 mm; the rest are counted as stopped_air and dropped) | - |
| W11 | `muon_at_rest` (no switch) | always on | - | no level | hepsimkernels.mustop as Geant4 11.3.2 (G4MuonDecayChannel; G4MuonMinusCapture with G4MuonMinusBoundDecay, G4EmCaptureCascade's K level and G4ElementSelector): no cascade X-rays or Auger electrons, no neutrinos, no nuclear-capture products (S6's capture_products_library adds their module pulse); nuclear mass A u in the bound-decay rate | - |
| W11 | `stop_time` (no switch) | always on | - | no level | the stop time is the generated time plus the flight time to the stage-C plane integrated over the world bands, plus the path from the plane to the stop at the muon's speed at the plane (the slow last centimetres, under a nanosecond, are not resolved) | - |
| W11 | `electron_deltas_local` (no switch) | always on | - | no level | S3a: Moller and Bhabha deltas above the cut are not transported: each one's energy is deposited in the stopper piece (or the air) where it is made | - |
| W11 | `electron_photons_listed` (no switch) | always on | - | no level | S3a: bremsstrahlung and annihilation photons are listed (energy, position, direction), not transported: no Compton or pair deposits in the stopper | - |
| W11 | `photons_uncollided_to_calo` (no switch) | always on | - | no level | S5: S3a photons of at least 1 MeV go straight to their first disk entry if they leave the stopper's padded box and cross the air uncollided (conversion + Compton, gammasec option 0; photoelectric and Rayleigh not counted); one that interacts is dropped with its scattered photon and pair, the tracker and its supports are not in the way, and its time is the decay time plus the straight distance to where it was made at c | - |
| W11 | `stop_tag_deposit` (no switch) | always on | - | no level | S6: the energy a muon leaves in a counter is its mean restricted loss (delta rays above 1 MeV leave the counter) over its path at the |p| where it entered, at most its kinetic energy there, and all of it in the box where it stops: no Landau fluctuations, no deltas from neighbouring boxes | - |
| W11 | `stop_tag_energy_threshold` (no switch) | always on | - | no level | S6: a counter is lit when that deposit reaches the rule's threshold in MeV: no light yield, attenuation along the bar, photo-statistics or electronics, and the counter's time is the muon's arrival at it | - |
| W11 | `capture_products_library` (no switch) | always on | - | no level | S6 (capture-rescore): a mu- nuclear capture lights the module with the probability Geant4 (stopper/g4/mucap, ShieldingM, the stack alone in air, every capture product transported) gives for captures in the stop's layer, at the capture time plus the offset of a pulsing Geant4 capture drawn in that layer; a counter lights when its deposits (raw by default, Birks-quenched with capture-library --energy edep_q) collected over the rule's window reach the rule's threshold, at that crossing time; no dependence on the stop's place within the layer beyond the gun's population average, and no pulse from products later than g4mucap's tmax_ns (default 25 us of global time after the stop) | - |
| W11 | `electron_air_to_envelope` (no switch) | always on | - | no level | S3b: from the stopper to the tracker envelope the decay electron goes straight through air only, with the fluctuated electron loss of trkfastsim fieldsteps.electron_loss and no scattering: frames, supports and other material outside the envelope are not counted | - |
| W11 | `electron_tracker_field_off` (no switch) | always on | - | no level | S3b: in the tracker envelope the electron is carried by trkfastsim fieldsteps.transport with no field (straw gas, walls, wires, optional interior shells; electron loss and a Highland kink per 20 mm chord) | - |
| W11 | `electron_secondaries_dropped` (no switch) | always on | - | no level | S3b: deltas and photons the electron makes after it leaves the stopper are not transported: their energy leaves the track | - |
| W11 | `electron_flight_time` (no switch) | always on | - | no level | S3b: the electron's time at the envelope is the stop time plus the decay time plus its path in the stopper and the air at its speed where it leaves the stopper | - |
| W11 | `tracker_window_shift` (no switch) | always on | - | no level | S4: each event's clock is moved so the readout window starts where the configured trigger time puts it (t - t_ref + offset); the digitiser's off-spill window, noise and dead time are those of the conditions given, and steps outside the window are counted, not moved | - |
| W11 | `tracker_line_fit` (no switch) | always on | - | no level | S4: the electron's track is the stock-matched off-spill line chain (SimpleTimeCluster, LineFinder, F2 KinematicLine at a fixed 2 GeV/c, no material): scattering of the 10-50 MeV electron is not modelled in the fit, and the fit's time runs downward along the line as for a cosmic (S7 takes the time at the stopper back from the hits) | - |
| W11 | `calo_entry_straight_air` (no switch) | always on | - | no level | S5: from the tracker envelope to the first calorimeter disk entry (front face or inner edge, the library's own envelope) the electron goes straight through air with the fluctuated electron loss and no scattering: tracker supports, cables and calorimeter front plates outside the envelope are not counted | - |
| W11 | `calo_library_cosmic_entrants` (no switch) | always on | - | no level | S5: the decay electron's shower is drawn from the W7 per-entrant library (conversion-electron donors, energies not rescaled): a 10-50 MeV entrant takes the energy of a donor in its cell; calo_entry.coverage measures that mismatch | - |
| W11 | `calo_window_placement` (no switch) | always on | - | no level | S5: W7's chain has the on-spill readout window, so each stop's calorimeter entrants are moved together to put the first at 700 ns in it, run as one calo event with no reco bunch-time smear, and the clusters moved back onto the event's clock: entrants more than 600 ns after their stop's first are dropped (counted), and different stops of one event do not share a waveform (no pile-up between them) | - |
| W11 | `stopper_preselect_pad` (no switch) | always on | - | no level | S1: only muons whose straight line from the vertex passes within the pre-selection pad (default 3000 mm, --pad) of the stopper's bounding box are carried through the world; a muon scattered in from farther is lost. Measured on the W11 study stoppers against a 4000 mm pad (each stop's pre_pad_mm): 3000 mm loses 0.12 % of the stops (95 % upper limit at most 0.42 % per stopper), where 2000 mm loses 0.8 % and 1000 mm 6.9 %; 3000 mm costs about 1.2x the S0-S2 job time of 1000 mm | - |
| W2-W4 | `ce_transport`: CE chain, start state to the tracker entry plane: transported (default: cechain_jax, eslab foils, absorbers and field maps), or drawn from two transfer libraries of the default chain's training transports (beamfastsim.entrylib: start -> target-envelope exit -> tracker plane, nearest donors in target-local keys, entrance azimuth folded by the axial symmetry, sin(theta) scaled by the query's over the donor's at each stage's start, far stage-2 draws continuing the stage-1 donor's own path); everything after the plane unchanged. No library is shipped yet: the level takes DeviceChain(entry_library=(target.npz, downstream.npz)) | transported, library | transported | transported | none: Geant4 transport through the target, absorbers and DS; the transported chain is the closer model (the libraries are built from it) | DeviceChain(entry_library=); bench entry cetracker:bench_run with chain kwargs (not the cetracker CLI) |
| W2-W4 | `calo_albedo`: tracker returns from the calorimeter (backscatter): sampled from a Geant4-built library, or none; the NumPy tracker has no albedo | library, none | none | library | none: Geant4 transport through the calorimeter; no stock path in the chain (the library is built from it) | cetracker --albedo (device tracker); DeviceChain(albedo=) |
| W2-W4 | `straw_wall`: straw wall material: counted only on chords that cross the gas (default), or the complete outer-minus-gas wall with wall-only chords | gas_chords, complete | gas_chords | complete | none: Geant4 straw walls; the complete wall is the closer model | cetracker --complete-outer-wall; DeviceChain(complete_outer_wall=) |
| W2-W4 | `tracker_rows`: the response layer's StrawGasStep rows per track (nrow): from the tracker and albedo transport (default), or drawn from a library of the default chain's rows per (|p|, tan dip, r_max) cell of the entry helix, without the tracker transport (track observables only: no steps, digis or delta rays) | transported, sampled | transported | transported | none: Geant4 tracker steps; the transported rows are the closer model (the library is built from them) | DeviceChain(nrow_library=); bench entries cetracker:bench_run (CE stops) and bench_run_starts (W3/W4 generator files), not the cetracker CLI, which writes steps |
| W2-W4 | `tracker_hits`: tracker digis and the response layer's rows per track: from the tracker transport, albedo and digitiser (default), or drawn whole from the nearest training track of the default chain (trkfastsim.digi.hitlib: (|p|, tan dip) cell, helix metric, the tracker's rotational symmetry and the entry-time difference move the donor's digis; no tracker steps). No library is shipped yet: the level takes DeviceChain(hit_library=path) | transported, library | transported | transported | none: Geant4 tracker steps and the stock digitiser; the transported digis are the closer model (the library is built from them) | DeviceChain(hit_library=); bench entry cetracker:bench_run with chain kwargs (not the cetracker CLI) |
| W2-W4 | `eloss_poisson_rounds`: device tracker: Poisson rounds of the Urban energy-loss sampler: 32 (default; about 1e-10 per sample) or 16 (the first 16 rounds draw the same; a count is capped at 16, about 3.7e-3 per Poisson count, three per sample, at the largest mean, 8): 3-12 % less W2-W4 time on a CPU core | rounds32, rounds16 | rounds16 | rounds32 | none: Geant4 G4UniversalFluctuation's Poisson draws (no fixed cap); 32 rounds is the closer model | cetracker --eloss-rounds (device tracker); DeviceChain(eloss_rounds=) |
| W2-W4 | `lane_floor`: device CE-chain, tracker and albedo transports: the floor of the lane buckets their live lanes are compacted into, 64 (default) or 8; the draws are positional in the bucket, so 8 is a new random stream of the same model (the same distributions, other events), with fewer padded lanes: about 1.1-1.8x on a CPU core for W2-W4 | floor64, floor8 | floor8 | floor64 | none: Geant4 transports each track alone (no lanes); both floors are the same model | cetracker --lane-floor (device tracker); DeviceChain(lane_floor=) |
| W2-W4 | `rpc_legs`: W4 RPC internal-conversion events: both leptons of the pair through the chain (default: the positron leg with charge +1 and positron physics, its straw steps merged into the event before digitisation), or the electron only; DIO and CE births have no positron and are not affected. Without digis the positron leg changes no track observable or tracker-entry state, and the bench entry runs the electron only (exact) | pair, electron | pair | pair | none: Geant4 transports both leptons of the pair; the pair is the closer model (the electron alone gives about half the triggered RPC yield) | bench entry cetracker:bench_run_starts(rpc_legs=); run(positrons=) / DeviceChain.transport_pair (the cetracker CLI writes the electron only) |
| W2-W4 | `primary_only_steps` (no switch) | always on | - | no level | no delta rays, conversions or other secondaries in the tracker besides the albedo (DeviceChain(deltas=) takes a Geant4 delta-ray library .npz, opt-in; no level until the library ships); stock StrawGasSteps from the production reco are the stock-art path | - |
| W2-W4 | `reco_response` (no switch) | always on | - | no level | no track fit: efficiency and residuals drawn from stock LoopHelix tables (default: measured on the full Geant4 events, with the empirical joint draw; CE-only tables by name, DeviceChain(response="ceonly")); stock art: the injector (fasttrk_field.root) through StrawGasStepsFromTable, stock digis and LoopHelix | - |
| W2-W4 | `target_slab_physics` (no switch) | always on | - | no level | flat slabs, constant field per layer, shell curvature as an axial field, no secondaries (stock: Geant4 in the target geometry) | - |
| W2-W4 | `rpc_internal_conversion_only` (no switch) | always on | - | no level | W4: internal conversion pairs only; no external RPC (stock: external RPC, the photon transported and converted in material, both leptons) | - |
| W5 | `muon_eloss`: stage-C muon energy loss: the run configuration's model (range-out with sub-stepped bars where range_out is set) or one bar loss at the entry momentum | run_config, entry_momentum | run_config | run_config | stock art: Geant4 CrvSteps from art through runchain --steps-input (response and reco only) | runchain --legacy-transport |
| W5 | `below_msc`: run configurations with a below-plane world (Run 1A, 1B, 2): straight lines below the MSC plane, or multiple scattering bar to bar (NumPy transport) | straight, scattered | straight | scattered | stock art: Geant4 CrvSteps from art through runchain --steps-input (response and reco only) | runchain --below-msc |
| W5 | `pulse_fit`: with --jax: 12-sample, 3-round device pulse fit, flagged waveforms refit at full length; full_length runs the NumPy response, which fits every waveform at full length | short_window, full_length | short_window | full_length | exact port: full-length pulse fit port (reco.pulsefit.reconstruct_full; stock Minuit oracle reco.stockfit) | runchain --jax (absent: NumPy response, full-length fit) |
| W5 | `photon_float`: with --jax in a float64 chain: the photon kernels (substep positions and times, arrival and delay draws, arrival times) in the device float, or in float32 with the times widened back; float32 is a new random stream of the same model (other photons) with float32 rounding of the arrival times (about 1e-7 relative, 8 ps at 100 us); in a float32 chain both levels are the same | device, float32 | device | device | exact port: the device photon kernels in the chain's float (scint-fibre-fastsim arrivals_jax; float64 chain: every photon in float64) | runchain --photon-float float32 (with --jax; not --fused-response) |
| W5 | `photon_substeps`: with --jax: photon kernel A per 0.1 mm substep, or per group of 4 or 10 substeps taken as one at the group centre with the group's photon numbers (row totals kept); the emission points along a step are quantised to 0.4 or 1 mm (table bins, scintillator and fibre membership, emission time): a new random stream with about 4 or 10 times fewer kernel-A substeps. The default, auto, is group4 when the device float is float64 (the W5 float64 default, decision 2026-12-27: validity 12/12) and per substep otherwise | auto, substep, group4, group10 | auto | substep | exact port: the device photon kernels per 0.1 mm substep (scint-fibre-fastsim arrivals_jax), as the stock photon stage | runchain --photon-stride 1, 4 or 10 (with --jax; not --fused-response) |
| W5 | `straight_line_transport` (no switch) | always on | - | no level | Geant4 transport; the stock-equivalent input is Geant4 CrvSteps from art through runchain --steps-input (response and reco only) | - |
| W5 | `secondaries_library` (no switch) | always on | - | no level | Geant4 secondaries; the stock-equivalent input is Geant4 CrvSteps from art through runchain --steps-input (response and reco only) | - |
| W6 | `trk_volt_window`: tracker electronics: the threshold searches and the 8-time peak search sum the voltage of every earlier cluster (exact), or only of the K latest before the earliest query (older pulses' tails dropped; lattice sums for TOT, ADC and saturation stay exact; a call whose clusters do not fit runs exactly). 64 gave identical digis on the test piles; 32 moved a two-chord pile's crossing by 212 TDC counts in float32 | exact, 64, 32 | exact | exact | none: the exact electronics digitiser (no TRKFASTSIM_APPROX); stock: StrawDigiMC (Offline TrackerMC) | environment TRKFASTSIM_APPROX (trkfastsim.digi.digi_jax); not applied by the W6 commands |
| W6 | `trk_sat_rebin`: tracker electronics: the saturation response sampled at the table's step (exact) or F times more coarsely | exact, 2 | exact | exact | none: the exact electronics digitiser (no TRKFASTSIM_APPROX); stock: StrawDigiMC (Offline TrackerMC) | environment TRKFASTSIM_APPROX (trkfastsim.digi.digi_jax); not applied by the W6 commands |
| W6 | `trk_table_float`: tracker electronics: response tables stored in float32 in both device floats (exact) or at half precision (products and sums unchanged; the voltage sums then run in XLA) | exact, float16, bfloat16 | exact | exact | none: the exact electronics digitiser (no TRKFASTSIM_APPROX); stock: StrawDigiMC (Offline TrackerMC) | environment TRKFASTSIM_APPROX (trkfastsim.digi.digi_jax); not applied by the W6 commands |
| W6 | `trk_fine_tol`: tracker electronics: the threshold crossing's regula falsi stops at 0.020 ns (exact) or at a coarser tolerance (crossings move by up to about the tolerance) | exact, 0.1 | exact | exact | none: the exact electronics digitiser (no TRKFASTSIM_APPROX); stock: StrawDigiMC (Offline TrackerMC) | environment TRKFASTSIM_APPROX (trkfastsim.digi.digi_jax); not applied by the W6 commands |
| W6 | `trk_fine_iters`: tracker electronics: at most 10 regula falsi passes for the threshold crossing (exact) or fewer | exact, 3 | exact | exact | none: the exact electronics digitiser (no TRKFASTSIM_APPROX); stock: StrawDigiMC (Offline TrackerMC) | environment TRKFASTSIM_APPROX (trkfastsim.digi.digi_jax); not applied by the W6 commands |
| W6 | `pulse_kernel`: tracker electronics voltage sums: XLA (default) or the hepsimkernels.device.pulses Triton kernel over the run's own lanes, laid out once per launch (GPU only; the same terms, summed in another order: rounding) | xla, pallas | xla | xla | none: the exact electronics digitiser (no TRKFASTSIM_APPROX); stock: StrawDigiMC (Offline TrackerMC) | environment MU2EFS_PULSE_KERNEL (trkfastsim.digi.digi_jax); not applied by the W6 commands |
| W6 | `crv_pulse_model`: CRV reco pulses: the least-squares Gumbel fit of each pulse (fit) or the Gumbel through its largest window sample and its two neighbours (closed_form, crvfastsim.reco.pulsefit_jax); tracker unchanged | fit, closed_form | fit | fit | none: the pulse fit (level fit); stock: CrvRecoPulsesFinder (Offline CRVReco) | capacity file response.crv.pulse_model (--device-capacities); not applied by the W6 commands |
| W6 | `reuse_streams`: tracker donor-frame digi reuse: the streams whose frames are digitised once at setup and reused (default: MuStopPileup and MuBeamFlash, the W6 default file), NeutralsFlash added (neutrals), or EleBeamFlash added as well (all: only the primary's straws and straws with two or more sources digitised per batch; the small EleBeamFlash pool repeats its setup draws) | default, neutrals, all | default | default | none: the default file's reuse (run1a_mix1bb_batch256_exact.json: no reuse); stock: native art mixing (fcl/four_stream_response.fcl) | capacity file response.tracker_reuse.streams (--device-capacities); not applied by the W6 commands |
| W6 | `premix_pool`: background per signal event: drawn and digitised with the event (off), or one of P background events per time shift drawn and digitised once at setup, with only the straws and CRV FEBs the primary touches digitised per batch (premix) | off, premix | off | off | none: a fresh background per event (level off); stock: native art mixing (fcl/four_stream_response.fcl) | capacity file response.premix (mixing.device_premix) (--device-capacities); not applied by the W6 commands |
| W6 | `premix_coincidences`: premixed pool, CRV coincidences of a batch with no FEB the primaries touch: the finder run over the merged pulses (recompute) or each event's pool coincidences copied, times moved (copy_if_untouched; the finder uses time differences only, so equal to rounding; +12 % events/s in float32, +1.5 % in float64 at batch 256) | recompute, copy_if_untouched | recompute | recompute | none: the coincidence finder on every batch (level recompute); stock: CrvCoincidenceFinder (Offline) | capacity file response.premix.coincidences (--device-capacities); not applied by the W6 commands |
| W6 | `premix_signal`: premixed pool, the signal primary's tracker digis: the touched straws digitised per batch with the pool event's steps (compute), or each signal frame's primary digitised alone once at setup and merged with the pool event's digis per batch (library: ROC jitter swapped, window and digital dead time over the union; a straw both hit keeps the earlier digi instead of the summed waveform, and each signal frame's digis repeat on every event that draws it); the level's file also copies coincidences (premix_coincidences copy_if_untouched) at batch 512 | compute, library | compute | compute | none: the touched straws digitised per batch (level compute); stock: native art mixing (fcl/four_stream_response.fcl) | capacity file response.premix.signal and library_rows (--device-capacities); not applied by the W6 commands |
| W6 | `finite_donor_pools` (no switch) | always on | - | no level | donor frames read in order and reused when the pool wraps; native art mixing (fcl/four_stream_response.fcl) | - |
| W6 | `independent_sampler_draws` (no switch) | always on | - | no level | one shared intensity and four conditional Poissons from the JAX RNG, no event replay; stock seeded replay: fcl/four_stream_fast_inputs.fcl | - |
| W6 | `tracker_crv_only` (no switch) | always on | - | no level | calorimeter and trigger not mixed; native art mixing (fcl/four_stream_response.fcl) | - |
| W7 | `digi_response`: crystal hits: drawn per (event, crystal) from a table of the full chain's outcome (hit, energy ratio, time offset) per bin of the main deposit's visible energy, without digis (calofastsim.param_response, default), or photoelectrons, waveforms, digis and the template fit | parametric, waveform | parametric | waveform | none: stock CaloDigiMaker and CaloRecoDigiMaker; the waveform response is the closer model (the table is built from it) | device_chain.make_chain / make_steps_chain(digi_response=) |
| W7 | `entry_features_float`: nearest rule: the entry features (energy, cosine, position key, azimuth, radius) and the entry distances in float64 (default), or in the library dtype (a float32 chain without float64 casts: rounding moves the nearest donor only near ties and the cell only near bin edges); in a float64 chain both levels are the same | float64, library | float64 | float64 | none: the Mu2eG4 host's nearest-donor selection in double precision; float64 is the closer model | entrant_chain.pack_entrants(feature_float=); bench_entrants / w7_arm --feature-float |
| W7 | `entry_distance`: nearest rule: the largest entry distance of a nearest donor, 20 mm (default) or 15 or 10 mm: a shorter key window to search; entrants with no donor that near take the cell rule's draw (far="cell") | mm20, mm15, mm10 | mm20 | mm20 | none: the 20 mm nearest-donor rule of the per-entrant library (W7's default) is the closer model | entrant_chain.pack_entrants(max_entry_distance=); bench_entrants / w7_arm --max-entry-distance |
| W7 | `shower_library` (no switch) | always on | - | no level | per-entrant library (calofastsim.entrant_chain): each particle's first crossing into a disk envelope through the front face or inner edge draws the library entry nearest in entry point, counting its 180-degree image, within its (species, face, disk, energy, cosine) bins; with none within 20 mm (about 4 % of CE entrants), one of the 8 entries nearest in entry radius (front) or depth (inner edge) within its cell; stock CaloShowerSteps through device_chain.make_steps_chain / steps_batch (exact on stock steps) | - |
| W7 | `crystal_placement` (no switch) | always on | - | no level | the donor pattern turned about the disk axis to the entry azimuth (about 0 or 180 degrees from the donor's own, a symmetry of the crystal lattice, for nearest draws) and moved onto the crystal grid at the entry; stock CaloShowerSteps through device_chain.make_steps_chain / steps_batch (exact on stock steps) | - |
| W7 | `entry_faces_front_inner` (no switch) | always on | - | no level | only front and inner-edge entrants get a response (back and outer-edge crossings are not in the library); stock CaloShowerSteps through device_chain.make_steps_chain / steps_batch (exact on stock steps) | - |
| W7 | `template_fit_single_pass` (no switch) | always on | - | no level | Newton template fit without the second pass for chi2/ndf > 1 (stock: TMinuit with the refit) | - |
| W8 | `tc_median`: time clusters: the median that seeds the prefilter, boost's weighted P^2 estimate as stock (p2) or the exact lower weighted median of the members by a sort (exact); clusterMean then sets t0 and position, so clusters differ only where the prefilter keeps other hits: the same decisions on the development dumps at about 15 % less W8 time on a CPU core | p2, exact | exact | p2 | exact port: TimeClusterFinder's boost weighted_p_square_quantile (the p2 level is its transcription) | trigger.device.timecluster.MEDIAN; bench step(tc_median=); run decide --approx tc_median=exact |
| W8 | `mva`: time clusters: the MVA of TimeClusterFinder's refinement and recovery as stock (MVATools::evalMVA's sequential float sums, glibc's expf) or as matmuls with float32 sums and jnp.exp: fast (float32 inputs), tf32 (TF32 inputs where the GPU has them), bf16 (bfloat16 inputs); on the development dumps fast and tf32 change no decision and bf16 about 110 of 975,000 | stock, fast, tf32, bf16 | fast | stock | exact port: MVATools::evalMVA (the stock level is its transcription) | trigger.device.mva.LEVEL; bench step(mva=); run decide --approx mva=fast |
| W8 | `strict_float`: time clusters and helices: the double steps that timecluster.py and helix.py take in their own F64 (time-cluster bin centres, the time-of-flight denominator, the initial t0 error, the calo cluster z, the compact helix fit) in float64 in either precision of the chain (f64) or in float32 (f32); the time clusters' running t0 / t0err updates stay float64; on the development dumps no decision changes in the float32 chain and about 400 of 975,000 in the float64 chain | f64, f32 | f32 | f64 | exact port: TimeClusterFinder's double arithmetic and the compact helix fit in double (the f64 level) | trigger.device.timecluster.F64 and helix.F64; bench step(strict_float=); run decide --approx strict_float=f32 |
| W8 | `tc_slots`: time clusters: candidate bins x peak slots per event, 64x16 (stock capacity), 32x12 (above the development dumps' largest event, 25 candidates and 10 peaks) or 16x8 (below it; overflow flagged) | 64x16, 32x12, 16x8 | 32x12 | 64x16 | exact port: TimeClusterFinder (no fixed capacity; 64x16 holds every event seen) | trigger.device.timecluster.NCAND / NPEAK; bench step(tc_slots=); run decide --approx tc_slots=32x12 |
| W8 | `tc_loops`: time clusters: the prefilter, refinement and recovery loops, one hit removed or added per iteration with the cluster updated in between (stock), every offending hit at once per iteration until none is left (bulk), or one bulk iteration each (once) | stock, bulk, once | once | stock | exact port: TimeClusterFinder::refineCluster / recoverHits (the stock level) | trigger.device.timecluster.LOOPS; bench step(tc_loops=); run decide --approx tc_loops=bulk |
| W8 | `tc_sums`: time clusters: clusterMean's weighted sums of the members' times and positions as float sums in hit order (stock) or as one reduction each (tree; the rounding of the sums changes) | stock, tree | tree | stock | exact port: TimeClusterFinder::clusterMean (the stock level) | trigger.device.timecluster.SUMS; bench step(tc_sums=) |
| W8 | `helix_lstep`: helices: the phi-z lambda scan of the compact helix fit (the exact-port finders keep their own) in steps of fitFZStepLambda (stock) or of twice (x2) or four times (x4) it, half or a quarter of the scan rows; the line fit after the scan refines lambda, but the grid is coarser in 1/lambda by the step over lambda^2, so small-|lambda| helices are the ones at risk (a best row off the coherence peak, a wrong unwrap) | stock, x2, x4 | stock | stock | exact port: the scan in fitFZStepLambda (the stock level) | trigger.device.helix.LSTEP; bench step(helix_lstep=); run decide --approx helix_lstep=x2 |
| W8 | `early_reject`: events with fewer StrawDigis than a bound get every path false without the chain: off (stock), exact (the smallest time-cluster MinNHits: no such event has a time cluster, the same decisions; tpr / apr menus only) or a digi count above it (16 to 128: events that would pass are lost) | off, exact, 16, 24, 32, 48, 64, 96, 128 | off | off | exact port: every event through the trigger paths (off) | trigger.device.approx.EARLY_REJECT (bench only); bench step(early_reject=) |
| W8 | `x64`: float64 chain: x64 on in every stage (all) or the chain traced as the float32 chain with the response draws as the float64 chain's in 32-bit arithmetic (paths; float64 one-call path only): the stages' float results are float32 values and the helix cuts read them, so equal decisions are measured, not guaranteed: the same decisions on the development dumps (0 of 975,000) at the float32 chain's rate | all, paths | all | all | exact port: the float64 chain with x64 on in every stage (the all level) | trigger.device.approx.X64 (Chain x64=); bench step(x64=) with TRIGGER_DEVICE_X64; run decide --approx x64=paths |
| W8 | `compact_helix_fit` (no switch) | always on | - | no level | compact device helix fit in place of RobustHelixFinder/AgnosticHelixFinder; stock trigger replay on the same digis (trigger/replay.py --straw-digi-tag, trigger/hybrid pairing) | - |
| W8 | `kalseed_response` (no switch) | always on | - | no level | KalSeedFilter as cuts plus a per-path pass probability, per process (decide --response ce, dio, rpc, none or a file; default ce): the shipped binned response, rows in time-cluster hits and helix momentum (CE/DIO: the apr helix paths; RPC: every tpr/apr track and helix path), scalar factors from CE for the other paths; none: probability 1; stock trigger replay on the same digis (trigger/replay.py --straw-digi-tag, trigger/hybrid pairing) | - |
| W8 | `tracker_path_subset` (no switch) | always on | - | no level | 20 single-helix tracker paths of 52 on the device; the replay runs all 52 | - |
| W8 | `no_delta_finder` (no switch) | always on | - | no level | TrigFlagPH (DeltaFinder) off by default: no hit carries Background and EnergySelection stays as TrigMakePH sets it; decide --deltafinder runs the port (flags equal to stock); stock trigger replay on the same digis (trigger/replay.py --straw-digi-tag, trigger/hybrid pairing) | - |
| W9 | `primary_muon_lines` (no switch) | always on | - | no level | Geant4 transport of CRY muons with secondaries (here: primary muons only, carried to the CRV plane through the world by the fast stage-C transport when the sample has CRV-entry states, then straight lines with the stock range-out loss in the designed stack (bars, absorbers, module sheets; straggled stop point), by default with no material between the MSC plane and the bars (FomConfig.below / --below-gdml: the stock below-plane material on the lines, or as scattered replicas); no scattering inside the CRV, no secondaries) | - |
| W9 | `scaled_optics` (no switch) | always on | - | no level | photon lookup tables made by the stock optical simulation for each counter cross-section, fiber and length (here: the nearest stock table, scaled; fiber via the stock yield ratio) | - |
| W9 | `expected_pe_poisson` (no switch) | always on | - | no level | stock photons, SiPM, waveforms and pulse reco on Geant4 steps (here: expected PE per counter end, Poisson, no visible-energy fluctuations, calibrated at nominal) | - |
| W9 | `coincidence_rule` (no switch) | always on | - | no level | stock CrvCoincidenceFinder with time, slope and distance cuts (here: k-of-N layers, same-plus-adjacent PE threshold, the slope window and spread over every k-layer combination of the crossed counters lit to half the PE threshold, per read-out side (FomConfig.rect_finder 'any', the default; 'most_lit': the most-lit counter per layer), and the minimum cluster PE; no time or distance cuts) | - |
| W9 | `ce_like_proxy` (no switch) | always on | - | no level | CE-like track selection on full Geant4 + reco cosmics (here: lines through a cylinder about the DS axis) | - |
| W9 | `deadtime_rate_model` (no switch) | always on | - | no level | stock CRV response and reco on beam-background frames in the design geometry (here: accidental and correlated rates calibrated at the nominal design) | - |
| W9 | `swap_scaled_prisms` (no switch) | always on | - | no level | the lookup table of each prism section from the stock optical simulation (here, in a module swap with prism optics 'scaled': a reference prism table read at the affinely mapped point, the light carried by the true path and the perimeter ratio; optics 'native' reads the section's own table) | - |
| W9 | `swap_coincidence_groups` (no switch) | always on | - | no level | a coincidence finder for the swapped modules (here: rectangular modules with the stock layer count join their sector type, as the stock finder does; others, by default, the better of a search alone with their own k of N and a search with their sector type over the parent's layer slots, an upper bound on P_miss when both run; swap --mixed alone or slots for either search only) | - |
<!-- end table -->

## Notes per workflow

- **W1.** `ts_transport=stock_ds_entrance` runs the DS stage from the reference's stock DS-entrance states. This is
  `tsdevice --arm stock-ds`. `ts_vacuum_step=long` (the default) lets a lane take a step of up to 20 mm where the
  chord crosses no material, stays inside the envelope and does not reach the DS plane, capped at 0.1 rad of turning
  and a 0.25 mm sagitta (25 times Mu2e stock's Geant4 deltaChord, 0.01 mm); elsewhere the 2.5 mm step is unchanged.
  `sagitta` (the `fast` preset) drops the turning cap, and `fixed` (the earlier default, the `fidelity` preset) takes
  the 2.5 mm step everywhere. Against the fixed step (20 independent draws of both Run 1A cohorts, about 50,400 inputs
  each), `long` gives stops 1.006 +- 0.006 (float64) and 0.988 +- 0.006 (float32) with 2.7x fewer TS steps; both
  dtypes give 0.98-0.99 of stock's re-seeded stop expectation (+- 0.015), as `fixed` does, and pass the W1 stock shape
  criterion (foil, stop time, stop radius, DS-entrance momentum).
  In a field-integration comparison against a tight reference, `long` stays within 0.003 mm (90th percentile) over
  3 m of TS track; `sagitta` takes 15 % fewer steps, but for the slowest muons (R 10-30 mm) its 90th-percentile
  error over 10 m is 18 mm, against 0.06 mm for `long`.
  `ds_step=platform` (the default) takes a 10 mm DS step in `beamfastsim run/point` (B3, DS entrance to stops) on
  a CPU device and 5 mm elsewhere, and so does the W1 chain with the library TS; the W1 chain with the transported
  TS, the `cesob`, `edepana` and `centuple` beam stages and
  stopping targets with a foil gap below 10 mm keep 5 mm at this level (`fine` and `coarse` set 5 or 10 mm where
  they are passed). On 105,350 stock DS-entrance muons the 10 mm step passes every declared check against 5 mm
  in both dtypes (stop fraction, foil profile, stop radius, time quantiles, upstream losses) and runs B3 1.5-1.7x
  faster on one CPU core.
  `ds_long_step=platform` (the default) takes the long vacuum step (up to 20 mm) in `beamfastsim run/point` on a
  CPU device and none elsewhere; the W1 chain's DS stage and the `cesob`, `edepana` and `centuple` beam stages keep
  it off at this level (`short` and `long` set it off or on where they are passed). On the same 105,350 muons the long step alone and together with the 10 mm DS step pass every
  declared check against the 5 mm step without it, in both dtypes. Together (the CPU default) B3 runs 1.9-2.1x
  faster on one CPU core than with the 5 mm step alone.
  The other step sizes and caps are numeric settings (`tsdevice --step`, `Settings`), not approximation levels.
  `ts_transport_library=platform` (the default) draws the TS stage from a transfer library of the condensed
  transport (`beamfastsim.tslib`) on a CPU device when the TS settings are the defaults, and transports it
  elsewhere; `transport` and `library` set either everywhere. The library is built by
  `python -m beamfastsim.tslib build` and pinned to the TS geometry, field maps and TS `Settings` of its training
  chain (at the default level the CLI then transports the TS and records why; level `library` refuses). The
  production-target design points pin `transport`. The shipped one is a release asset named in `beamfastsim/data/tslib_registry.json`,
  downloaded into the cache on first use; `TSLIB_PATH` names another. With the library TS on a CPU, the W1 chain's
  DS stage takes the 10 mm step (`ds_step=platform`). This CPU default (library TS, 10 mm DS step) runs the W1 chain
  about 290x (float32) and 275x (float64) faster than stock Geant4 on one CPU core. Held out against the transported
  TS on 25,334 TS entrances x 8 seeds, in both dtypes, the counts, the DS-entrance p, pT, t and x, the foil profile
  and the stop-time quantiles agree. The DS-entrance y of entering muons is low by 1.3-1.7 mm, about 3 mm in the
  lowest-|p| fifth, against a 48 mm spread of y: a known systematic of the shipped library (`beam/docs/tslib.md`).
- **W2-W4.** One declaration serves the stops (W2), DIO (W3) and RPC (W4) births of `cetracker`.
  - `rpc_legs=pair` (the default) transports both leptons of an RPC internal-conversion pair: the positron leg runs
    with charge +1 and positron physics, and its straw steps join the event before digitisation. `electron` keeps the
    electron only. On the 10 production RPC files (62,642 events), the device trigger on fast pair digis passes
    0.949 (float64) and 0.972 (float32) of what it passes on stock digis; the electron alone gives 0.451. Per
    generated capture (250,000 pairs) the ratio is 0.987 / 0.975 +- 0.023. The generator-file bench entry
    (`cetracker:bench_prepare_starts`, `bench_run_starts`) runs pairs for an RPC file; DIO and CE births have no
    positron. The `cetracker` CLI writes the electron's injector table and records `electron` for an RPC file.
    Without digis (the track-observable and tracker-entry boundary) the positron leg changes no track observable or
    tracker-entry state, only the merged straw steps and the dts-filter row count `nrow_dts`, so
    `bench_run_starts(digis=False)` runs the electron only at either level: an exact speed setting. It is exact by
    construction: the response reads only the electron's entry state and rows, and the electron leg draws from its own
    random streams, before and apart from the positron leg. A real-chain run on production RPC births confirmed
    bit-identical observables and entry states without digis, in both dtypes.
  - The albedo levels act on the device tracker; the NumPy tracker has none.
  - `straw_wall=complete` is the existing opt-in complete outer wall.
  - `tracker_rows=sampled` (opt-in, by name only) draws each track's rows (`nrow`, read by the response layer only
    through its bin) from a library of the default chain's rows per (|p|, tan dip, r_max) cell of the entry helix
    (`trkfastsim.recoresp.nrow`), so the tracker and albedo are not transported. It serves the observables boundary
    only: no steps, digis or delta rays (DeviceChain refuses deltas with it, and a call with digis). Against the
    transported rows on the same births and keys (100,000 each of CE, DIO and RPC electrons, both dtypes), the fit,
    quality and CE-selected efficiencies agree within their paired errors (CE selection: CE -0.2 / +0.2 +- 0.17 %,
    DIO -0.1 / +0.1 +- 0.22 %, RPC -0.8 / -0.5 +- 0.5 %, float64 / float32), and so do the observable shapes.
  - The response layer is not a level. Its default tables are measured on the full Geant4 events and draw residuals
    and quality jointly from reference tracks (pools); the CE-only tables (`DeviceChain(response="ceonly")`) remain
    available by name.
  - `DeviceChain(deltas=)` appends Geant4 delta-ray straw steps from a library. It becomes a level once the library
    ships with the package; until then the primary-only steps are listed without a switch.
  - The stock route for the response layer and the primary-only steps is the stock reconstruction of the injector
    file. It is a separate job, not a level.
- **W5.**
  - `pulse_fit=full_length` runs the NumPy response, which fits every waveform at full length. It cannot be combined
    with `--jax`, and the runchain timer, which always runs on JAX, refuses it.
  - `below_msc` matters only for run configurations with a below-plane world.
  - The stock-art input for the transport and the secondaries is Geant4 CrvSteps through `--steps-input`.
  - `photon_float=float32` and `photon_substeps=group4|group10` need `--jax` and the two-stage or resident
    response; runchain refuses them with `--fused-response` or without `--jax`. Neither is part of any preset.
    `photon_substeps` needs a scint-fibre-fastsim with the arrivals_jax substep stride.
  - `photon_substeps` defaults to `auto`: group4 on the JAX two-stage or resident path when the device float is
    float64 (the W5 float64 default, decided 2026-12-27: validity 12/12 against stock, ×1.52 on one CPU core), and
    every substep in float32 or off that path (also with `photon_float=float32`: that pairing scored 12/12 too). The
    run record names the resolved level under `resolved`; `--approx photon_substeps=substep` (or `--photon-stride 1`)
    keeps every substep in float64. The level is runchain's: other entry points (vr4, r3, the veto chain,
    response.bench) keep every substep.
- **W6.** The W6 levels are record-only: the W6 commands record the selected level, and the switch itself is set
  where it lives (the `TRKFASTSIM_APPROX` and `MU2EFS_PULSE_KERNEL` environment variables, or the capacity file). The
  stock alternative is the native art mixers.
- **W6 opt-in electronics and CRV pulse levels** (all off by default). Measured on one 80 GB A100 against the W6
  default (three warm passes of 12,800 events, median; two default runs bracket each wave and differ by up to 11 %
  in float32, so a gain below that is not resolved):
  - `trk_table_float` float16 or bfloat16: +16 % events/s in float32, none in float64. Held-out fidelity (subrun
    1194, float32, against stock): every distribution within the stock reseeding floor.
  - `trk_volt_window`, `trk_sat_rebin`, `trk_fine_tol`, `trk_fine_iters`: no gain resolved in either dtype (the
    electronics are not the W6 bottleneck). Their fidelity was measured on the unit test piles only: `volt_window`
    64 gives identical digis there, 32 moves one crossing by 212 TDC counts, and 16 or less moves crossings by
    200-650 counts.
  - `pulse_kernel` pallas: 15 % slower in float32 and 18 % in float64; not a W6 route.
  - `crv_pulse_model` closed_form: +12 % events/s in float32 (at the edge of the 11 % run-to-run spread) and +17 % in
    float64. The tracker output is identical.
    CRV cost, paired on the same digis over the held-out subrun (2,720 events): pulses +2.0 % (+28 % in the 2-5 PE
    bin), PE ratio median 0.992 (68 % in [0.93, 1.04]), pulse time difference 68 % in [-1.0, +0.5] ns, and 2
    (float32) and 1 (float64) events of 2,720 that lose a coincidence.
  - On the premixed-pool route none of these adds a resolved gain.
- **W6 reuse of every donor stream (opt-in file, `reuse_streams` all).** `run1a_mix1bb_batch256_allreuse.json` adds
  EleBeamFlash to the Neutrals file's reused streams. Gain against the default: +20 % events/s in float32 and +11 %
  in float64. Fidelity cost (held-out subrun 1194): the EleBeamFlash pool is small, so its frames repeat their setup
  draws; TOT0/TOT1 chi2/ndf against stock 18.6/16.7 (float32) and 27.6/28.1 (float64), ADC sample shape 217/230,
  against the stock reseeding floor of 9-21 (TOT) and 128-151 (ADC sample).
- **W6 device approximations set by the capacity file.** The default Run 1A file
  (`mixing/capacities/run1a_mix1bb_batch256.json`) has two: donor-frame digi reuse for the tracker (`tracker_reuse`,
  [mixing/DEVICE_TRACKER.md](../mixing/DEVICE_TRACKER.md)) and CRV thermal noise only on counters with steps
  (`thermal_counters: "hit"`, [mixing/DEVICE_CRV.md](../mixing/DEVICE_CRV.md)). `run1a_mix1bb_batch256_exact.json` is
  the same file without either. The run records the capacity file it used.
- **W6 Neutrals reuse (opt-in file).** `run1a_mix1bb_batch256_neutrals.json` is the default with NeutralsFlash added
  to the reused tracker streams; the default file does not reuse NeutralsFlash. Gain on one 80 GB A100 (same job,
  median of 3): +12.6 % events/s in float32, +9.9 % in float64. Fidelity cost (held-out subrun 1194, three pileup
  realizations per dtype, against stock and the exact file): digi totals within 0.03 % of the default; float64 TOT0
  and TOT1 further from stock than the default and the exact runs in all three realizations (TOT1 chi2/ndf 1.5-2.2,
  default 1.1-1.8, exact at most 1.35); in one realization the ADC peak index per TDC phase (float32) and TDC1-TDC0
  (float64) are outside the exact runs' range. See [mixing/capacities/README.md](../mixing/capacities/README.md).
- **W6 shared reuse table** (`reuse_table`, `mixing.device_reuse_table`; approved for W6 production by the user,
  2026-11-16). The reuse setup is made once and loaded by every job, so each donor frame repeats its setup draws over
  the whole production instead of within one job. Fidelity cost at 10^6 events (a MuStopPileup frame drawn about 377
  times): variance of digi-count and occupancy sums x1.0007 (0.07 % effective-statistics loss), of ADC-peak sums at
  most x1.029; occupancy unchanged at 10^5 events (per-plane chi2/36 0.01-0.02 against the no-reuse file, seed floor
  0.5-0.7). Setup on one CPU core: 24,405 s computed, 189 s loaded. Without `reuse_table` each job computes its own
  table, as before.
- **W6 premixed background pool (opt-in file).** `run1a_mix1bb_batch256_premix.json` is the default
  file with `tracker_reuse` replaced by a `premix` block (`mixing.device_premix`, saved pool `premix_table`,
  `mixing.device_premix_table`): P background events per time shift are drawn and digitised once at setup, and each
  signal event takes one of them; only the straws and CRV FEBs the primary touches are digitised per batch. Fidelity
  cost: each background repeats N / (shifts x P) times over N events (x20 at 10^6 events with P = 10,000 and five
  shifts, x4 with P = 50,000), which inflates the background-driven variance of sums by about that factor. Its sizes
  are measured maxima times 1.3-1.6. Gain on one 80 GB A100 against the default: about x1.85 events/s in float32 and
  x2.0 in float64 at batch 256. Fidelity cost (held-out subrun 1194, three pileup realizations, both dtypes): digi
  ratio, planes, TDC and TOT within the stock reseeding floor; TDC1-TDC0 and ADC peak above it in one realization
  and ADC sample shape in another. `premix_coincidences` copy_if_untouched copies the pool's coincidences when no FEB is touched (equal to
  rounding; +12 % events/s in float32, +1.5 % in float64 at batch 256). `premix_signal` library (`run1a_mix1bb_batch512_premix_library.json`,
  `run1a_mix1bb_batch1024_premix_library.json`; `run1a_mix1bb_batch256_premix_library.json` for one CPU core) also takes the primary's digis from a setup library; with writer
  processes (`device_pipeline_processes`) it is the fastest W6 configuration, at about 1,000-1,160 times one stock
  core in both dtypes, at an ADC-shape cost (ADC peak index chi2/ndf 19-44 against a floor of 7-11); each signal frame's digis also repeat
  on every event that draws the frame (about 365 times at 10^6 events), a cost the held-out check does not measure. See
  [mixing/DEVICE_BACKEND.md](../mixing/DEVICE_BACKEND.md).
- **W7.** `digi_response` defaults to `parametric`, an approximation: each (event, crystal) hit is drawn from a
  table of the full chain's outcome per bin of visible energy (`calofastsim.param_response`, shipped table v2)
  instead of photoelectrons, waveforms, digis and the template fit: steps -> hits + clusters, no digis.
  `digi_response="waveform"` (the `fidelity` preset) runs the full response and makes digis. The table keys each
  crystal on its main deposit: the energy and energy-weighted time of the steps within 6 ns of the crystal's
  energy-weighted median step time.
  - **Speed** (one A100-SXM4-80GB, stock CaloShowerSteps of CE events -> clusters, fresh inputs, medians of 3):
    parametric 1,705,635 ev/s (float32) and 1,665,452 ev/s (float64) in batches of 65,536 events, against the
    waveform response's 22,075 and 19,159 ev/s (batches of 4,096): 77x and 87x faster; 2,624x and 2,562x the stock
    calorimeter digi + reco stage (650 ev/s per grid slot).
  - **Fidelity cost against stock** (held-out CE files, 14,218 events, the same steps and timing, against the stock
    calorimeter reco; float32 and float64 give the same numbers, the table's draws have fixed dtypes): energy shape
    chi2 65/46 (waveform response 43/45) and leading-cluster energy -0.16 +- 0.03 MeV (paired, about 0.2 %);
    everything else agrees: leading-cluster peak ratio 0.9989 +- 0.0018, width +0.05 +- 0.14 MeV, yield above
    10 MeV 0.9996 +- 0.0006, clusters above 10 MeV per event chi2 4/4, x / y / radius chi2 28/51, 43/49, 11/13.
  - The first table (`digi_response="v1"`) used all the deposits of a crystal: a late deposit moved the crystal's
    time, the drawn hit fell outside the 2 ns cluster window, and about 1 % of events got an extra single-crystal
    cluster above 10 MeV (chi2 153/4). The table cannot carry the second hit of a cell (deposits more than
    `time4merge` apart) or hits without a deposit (noise alone). The stock alternative of the other approximations
    is stock steps through `make_steps_chain`.
- **W7 shower source.** The default is the per-entrant library (`calofastsim.entrant_chain`, `entrant_chain.W7_DEFAULT`;
  library content hash `406bd7b4...`, the one the Mu2eG4 P2 model loads) with the Mu2eG4 host's nearest-donor rule:
  every front and inner-edge entrant of an event draws the library entry nearest in entry point (counting its
  180-degree image) within its species, face, disk, energy and cosine bins, so a donor is turned by about 0 or 180
  degrees and moved a few mm; entrants with no donor within 20 mm (about 4 %) use the cell rule (8 nearest entries
  in entry radius or depth). Crystal placement, no edge rule. Alternatives: `selection="cell"` (the default from
  2026-11-20 until the switch) and the front-only library at one disk-front entry per event (`device_chain.make_chain`).
  Validation arm: `python3 -m calofastsim.w7_arm`.
  - **Nearest-rule levels and the exact window tiers.** `entry_features_float=library` computes the entry
    features and distances in the library dtype, and `entry_distance=mm15|mm10` searches a shorter key window. Both
    are opt-in and not in any preset. `pack_entrants(window_tiers=)` is not an approximation: it gives the same
    donors (hepsimlib `nearest_in_window_tiered_jax`; refused without it), so it is an option rather than a level.
    W7 runs it by default (`W7_DEFAULT`, plan `W7_WINDOW_TIERS` = ((0.4, 0.25), (0.3, 0.75)): the same clusters, 1.22x
    float32 and 1.11x float64 on one CPU core); `w7_arm --window-tiers off` or `window_tiers="off"` uses the full window.
  - **Gain** (held-out CE files never opened for the calorimeter, 13,941 events, 11,893 with a primary disk-front
    entry; stock and reseeded-floor arms on the same events): validity 1.000 in both populations and both dtypes for
    both rules, but the cluster radius at 380-460 mm (innermost crystal ring) misses with the cell rule (chi2/ndf
    6.1 / 11.0, flagged) and passes with the nearest rule (1.36 / 1.88); radius chi2/ndf 2.37 -> 1.24 (front
    population) and 3.60 -> 1.43 (all events). On the W7 development files: validity 0.750 -> 1.000.
  - **Against the front-only library** (held-out files without failed transport, 11,387 events): the per-entrant
    library gives every event a response (cluster yield 0.873 -> 0.997).
  - **Speed** (one A100-SXM4-80GB, 163,840 events, batches of 65,536, medians of 3): 1.34 M (float32) and 1.15 M
    ev/s (float64), 0.86x and 0.88x the cell rule (1.56 M, 1.30 M) and about 0.8x and 0.7x the stock-steps entry
    (1.67 M, 1.58 M on an earlier job); 2,065x and 1,767x the stock calorimeter digi + reco stage (650 ev/s per grid
    slot). Clusters bitwise identical run twice and after a fresh compile, both dtypes.
  - **Caveat:** on a second look at already-used held-out files the nearest rule flagged the cluster count per event
    on the front population (chi2/ndf 7.22, threshold 3.08); not seen on the development files or the fresh split.

- **W8.** Every level's alternative is the port's own stock level; the stock trigger itself runs in the replay on
  the same digis (trigger/replay.py). `early_reject` is applied by the bench, not by the chain, and needs tiered
  blocks.
  - `tc_sums` tree changes no decision on the development dumps (0 of 975,000 path decisions in either precision)
    and its gain on one A100 is inside the run-to-run spread (x1.00-1.07). Its sums round by the reduction's shape,
    so a cluster's t0 error can differ slightly between the pair and full paths and between block sizes.
  - `helix_lstep` x2 / x4 scans lambda in 2 / 4 x fitFZStepLambda (49 / 25 rows per helicity in place of 98 on
    the shipped menu, up to 990 in place of 1000). The line fit after the scan refines lambda from the best row, but
    the grid is coarser in 1/lambda by the step over lambda^2: with ~2.8 m of hits the coherence peak is ~2e-3 /mm
    wide, so small-|lambda| helices (below roughly 70 mm at x2, 130 mm at x4, against menus' minAbsLambda of 40-50)
    are the ones whose best row can sit off the peak or unwrap wrongly. On 13,000 development-dump events (325,000
    path decisions) x2 and x4 change 70 and 71 decisions against the same stack without them, in either precision,
    and add about 5 % and 10 % to the rate on one CPU core.
  - `early_reject` exact is refused on the replay menu (its cst, digi, lumi and disabled path families can pass
    events with no time cluster). On the development dumps 95.6 % of events have a valid time cluster, so a bound
    could skip at most 4.4 % of the events: at most x1.05, and the numeric levels lose passing events.
  - `x64` paths (float64 chain; `Chain(x64="paths")`, run decide `--approx x64=paths`, the bench's
    `TRIGGER_DEVICE_X64=paths` together with `--approx x64=paths`): the chain is traced as the float32 chain and the
    response layer draws as the float64 chain does, in 32-bit arithmetic. Its float stage results are float32 values
    (helix outputs about 1e-4 relative) and the helix cuts read them, so equal decisions are measured, not
    guaranteed: on the development dumps its decisions and its integer and boolean stage results equal the default
    float64 chain's (0 of 975,000). On one A100 it
    runs the float64 chain at the float32 chain's rate: x1.13 alone and x2.0 with tc_median exact, mva tf32,
    tc_slots 32x12 and tc_loops once, against the default float64 chain.
- **W10.** `secondary_weights` changes no expectation: `split` reproduces upstream's split stage 2 (copies per G4Region, the maxEnergy rule, the main and decay streams, one family per copied secondary), `forced` forces one interaction per process and region crossing at weight the integral of the rate (the analog secondaries there dropped), and `analog` makes every interaction once. They differ in variance per muon and in the number of family events (cosmic/tests/test_weights.py checks the expectations and that `forced` has the lowest variance). `photonuclear` (default `library`, as stock) makes muonNuclear discrete with its e+-/gamma from the Geant4 library; `mean_loss` drops those secondaries. Its fidelity cost, from `python3 -m cosmicfastsim.bench_photonuclear` (Al, Cu, Pb, 1-300 GeV): muonNuclear makes 0.1-1.1 % of the muon's e+-/gamma above the 80 MeV cut and 0.07-1.4 % of those in the CE window (95-110 MeV), the largest share at 1 GeV, where the pair rate is smallest. Its gain in the NumPy reference is none (1 m of Al: 1.86 s per muon at either level); the device gain is measured with the stage-C transport. `pair_xs` (default `table`, as stock) uses Geant4's muPairProd lambda table, which lies below the model's cross section between 0.85 and 1.2 GeV (0.63 of it at 0.99 GeV) and within 1.1 % above. `photonuclear_not_split` follows upstream's copier; `muon_secondaries_below_cut` becomes a switch when the soft secondaries in the calorimeter region are added. Stage C on the device (`cosmicfastsim.stagec_jax`) carries the muons through the DS region with the split and analog schemes and agrees with the reference on a copper slab (secondaries per process and muon, their spectra, the muon's loss; cosmic/tests/test_stagec_jax.py). Its `stagec_msc` and `stagec_loss_fluct` levels have no measured gain and cost yet: they are measured on the Run 1A geometry once its tracker straws, unsupported solids and materials are in (`python3 -m cosmicfastsim.dsgeometry` lists them).
