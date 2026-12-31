"""W1 (TS entrance -> stopped muons) and W2-W4 (stops or DIO/RPC electrons -> tracker steps, digis, observables):
the approximations of the beam chains and their switches.

Read by ``python3 -m beamfastsim.tsdevice`` (W1), ``python3 -m beamfastsim.cetracker`` (W2-W4) and
``python3 -m mu2efastsim.bench`` with their bench entry points (--approx-preset, --approx NAME=LEVEL,
--approximations FILE); the scheme is mu2efastsim.approximations. Every level drives an existing option; the default
levels set nothing. The record goes into the tsdevice NPZ ``meta``, the cetracker ``handoff.json`` and the bench report.
"""
from mu2efastsim.approximations import NONE, STOCK_ART, Approximation, Workflow

W1 = Workflow(
    "W1", "muon beam: TS entrance to stopped muons",
    (
        Approximation(
            "ts_transport", "TS stage: condensed device transport (RK4 in the field bank, ionisation with Urban "
            "fluctuations, cumulative Highland scattering, step caps), or the DS stage started from the reference's "
            "stock Geant4 DS-entrance states",
            levels=("condensed", "stock_ds_entrance"), default="condensed",
            sets={"stock_ds_entrance": {"arm": "stock-ds"}}, fidelity="stock_ds_entrance", alternative=STOCK_ART,
            stock="stock DS-entrance states of the reference (art ReadVirtualDetector) feed the DS stage",
            switch="tsdevice --arm (CLI only; the bench entry runs the fast chain, its TS stage as "
                   "ts_transport_library sets)"),
        Approximation(
            "ds_step", "DS stage step length: 10 mm on a CPU device and 5 mm otherwise in beamfastsim run/point "
            "(B3, DS entrance to stops) and in the W1 chain with the library TS (ts_transport_library; default, "
            "platform; the W1 chain with the transported TS, the cesob, edepana and centuple beam stages and targets "
            "with a foil gap below 10 mm keep 5 mm at this level), 5 mm (fine) or 10 mm (coarse) where set",
            levels=("platform", "fine", "coarse"), default="platform",
            sets={"fine": {"ds": 5.0}, "coarse": {"ds": 10.0}}, fast="coarse", fidelity="fine", alternative=NONE,
            stock="Geant4 steps the DS by its own field-propagation limits; the 5 mm step is the closer model. On "
                  "105,350 stock DS-entrance muons the 10 mm step passes every declared check against the 5 mm "
                  "step in both dtypes (stop fraction, foil profile, stop radius, time quantiles, upstream losses)",
            switch="beamfastsim run/point --ds; tsdevice --ds; bench_chain(ds=) (tsdevice and tslib); "
                   "transport.Params.ds, transport.b3_ds_step"),
        Approximation(
            "ts_vacuum_step", "TS stage step length in vacuum: a long step where its chord crosses no material, "
            "stays inside the envelope and does not reach the DS plane, up to 20 mm, capped at a 0.25 mm sagitta and "
            "0.1 rad of turning (default, long), the same without the turning cap (sagitta), or the fixed step "
            "everywhere (fixed)",
            levels=("long", "sagitta", "fixed"), default="long",
            sets={"sagitta": {"vacuum_turn_cap": 0.0}, "fixed": {"vacuum_step": 0.0}}, fast="sagitta",
            fidelity="fixed", alternative=NONE,
            stock="Geant4 steps at most 20 mm in the TS vacua (bfieldMaxStep), each step in chords of at most 0.01 mm "
                  "sagitta (deltaChord) at relative error 1e-5; the 0.25 mm sagitta cap of the long and sagitta "
                  "levels is 25x looser, and the fixed 2.5 mm step is the closer, slower model",
            switch="tsdevice --vacuum-step, --vacuum-turn-cap; bench_chain(vacuum_step=, vacuum_turn_cap=) "
                   "(tsdevice only); Settings.vacuum_step_mm, Settings.vacuum_turn_cap"),
        Approximation(
            "ts_material_step", "TS stage step length in material: a step is shortened until it holds at most 0.25 mm "
            "of material (default, fine) or at most 1 mm (coarse); at both levels a step also loses at most 5 % of "
            "the kinetic energy",
            levels=("fine", "coarse"), default="fine", sets={"coarse": {"material_step": 1.0}}, fast="coarse",
            fidelity="fine", alternative=NONE,
            stock="Geant4 limits steps in matter by its energy-loss step function and its multiple-scattering step "
                  "limit; the 0.25 mm cap (the NumPy TS transport's) is the closer model. The coarse level is not "
                  "validated against it yet (collimator-edge transmission, range-out depth)",
            switch="tsdevice --material-step; bench_chain(material_step=) (tsdevice only); "
                   "Settings.material_step_mm"),
        Approximation(
            "ts_eloss_dtype", "TS stage energy-loss sampling precision in a float64 chain: the chain's dtype "
            "(default, chain), or float32 for the sampler's draws, its mean loss and its Gauss, Gamma and Urban "
            "branches, with the ionisation sum, the transport and the DS stage kept in float64 (level float32); a "
            "float32 chain samples in float32 at both levels",
            levels=("chain", "float32"), default="chain", sets={"float32": {"eloss_dtype": "float32"}},
            fast="float32", fidelity="chain", alternative=NONE,
            stock="Geant4 samples the ionisation fluctuations in double precision; the chain level of a float64 "
                  "chain is the closer model",
            switch="tsdevice --eloss-dtype (or TSDEV_ELOSS_DTYPE); bench_chain(eloss_dtype=) (tsdevice only; the "
                   "bench refuses TSDEV_ELOSS_DTYPE); make_ts_chunk(eloss_dtype=)"),
        Approximation(
            "ds_long_step", "DS stage step length in vacuum: up to 20 mm where no foil plane, the IPA wall, the TSdA "
            "and OPA regions or an exit surface lies within one step of the start (so none is stepped over), capped at "
            "0.25 rad of gyration and at the flight left before the sampled decay, in beamfastsim run/point (B3) on a "
            "CPU device, the DS step everywhere otherwise (default, platform; the W1 chain's DS stage and the cesob, "
            "edepana and centuple beam stages keep the DS step at this level), the DS step (short) or the long vacuum "
            "step (long) where set",
            levels=("platform", "short", "long"), default="platform",
            sets={"short": {"ds_long": 0.0}, "long": {"ds_long": 20.0}}, fast="long", fidelity="short",
            alternative=NONE,
            stock="Geant4 steps the DS vacuum by its own field-propagation limits; both levels are the fastsim's RK4, "
                  "the long level with up to 4x longer chords in vacuum only. On stock DS-entrance muons the long "
                  "step passes every declared check against the short one in both dtypes (stop fraction, foil "
                  "profile, stop radius, time quantiles, upstream losses), alone and with the 10 mm DS step",
            switch="tsdevice --ds-long; bench_chain(ds_long=) (tsdevice and tslib); beamfastsim run/point --ds-long; "
                   "transport.Params.ds_long, ds_long_turn, transport.b3_ds_long"),
        Approximation(
            "ts_transport_library", "TS stage, TS entrance to the DS entrance plane: drawn from a transfer library of "
            "the condensed transport's training transports on a CPU device with the default TS settings, the "
            "condensed device transport otherwise (default, platform), the transport everywhere (transport) or the "
            "library everywhere (library). The library (beamfastsim.tslib): nearest donors in cos(theta), entrance "
            "x, y, u_x, u_y and |p| within the query's fine cell (species, |p| bin and equal-population bins of x, "
            "y, u_x, u_y; its species and |p| bin when sparse), among at most a capped window of candidates centred "
            "on its cos(theta), no azimuth fold; the donor's |p| change, its transit scaled by the entrance speed "
            "ratio, its exit sin(theta) scaled by the query's over the donor's at the entrance, its exit position; a "
            "fresh muon lifetime at the DS entrance; the DS stage unchanged. The shipped library is a release asset "
            "named in beamfastsim/data/tslib_registry.json (downloaded on first use); TSLIB_PATH names another",
            levels=("platform", "transport", "library"), default="platform",
            sets={"transport": {"ts_library": "transport"}, "library": {"ts_library": "library"}},
            fidelity="transport", alternative=NONE,
            stock="Geant4 transport through the TS; the condensed transport is the closer model (the library is "
                  "built from it). Held out against the transport on TS entrances (both dtypes, with the 10 mm DS "
                  "step): counts, DS-entrance p, pT, t, x, the foil profile and the stop-time quantiles agree; the "
                  "DS-entrance y of entering muons is low by 1.3-1.7 mm (about 3 mm at the lowest |p|) against a "
                  "48 mm spread (beam/docs/tslib.md)",
            switch="tsdevice --ts-library; bench_chain(ts_library=) (tsdevice); bench entry tslib:bench_chain with "
                   "--prepare tslib:bench_prepare (level library only); tslib.run_chain_library"),
    ),
    fixed={
        "pion_nuclear_interactions": "not modelled: pions reaching the DS are counted, not transported",
        "highland_gaussian_scattering": "Gaussian Highland, no single-scattering tails (stock: Geant4 Urban MSC)",
        "stopped_pion_and_capture_products": "stopped-pion daughters, muon capture and decay electrons not produced",
        "ds_layer_physics": "thin-plane foils with per-layer Highland and restricted loss (stock: Geant4 in the "
                            "foil geometry)",
    },
)

_TRACKER = (
    Approximation(
        "ce_transport", "CE chain, start state to the tracker entry plane: transported (default: cechain_jax, eslab "
        "foils, absorbers and field maps), or drawn from two transfer libraries of the default chain's training "
        "transports (beamfastsim.entrylib: start -> target-envelope exit -> tracker plane, nearest donors in "
        "target-local keys, entrance azimuth folded by the axial symmetry, sin(theta) scaled by the query's over the "
        "donor's at each stage's start, far stage-2 draws continuing the stage-1 donor's own path); everything after "
        "the plane unchanged. "
        "No library is shipped yet: the level takes DeviceChain(entry_library=(target.npz, downstream.npz))",
        levels=("transported", "library"), default="transported", sets={"library": {"entry_library": "default"}},
        fidelity="transported", alternative=NONE,
        stock="Geant4 transport through the target, absorbers and DS; the transported chain is the closer model (the "
              "libraries are built from it)",
        switch="DeviceChain(entry_library=); bench entry cetracker:bench_run with chain kwargs (not the cetracker "
               "CLI)"),
    Approximation(
        "calo_albedo", "tracker returns from the calorimeter (backscatter): sampled from a Geant4-built library, or "
        "none; the NumPy tracker has no albedo",
        levels=("library", "none"), default="library", sets={"none": {"albedo": None}}, cli={"none": {"albedo": "none"}},
        fast="none", fidelity="library", alternative=NONE,
        stock="Geant4 transport through the calorimeter; no stock path in the chain (the library is built from it)",
        switch="cetracker --albedo (device tracker); DeviceChain(albedo=)"),
    Approximation(
        "straw_wall", "straw wall material: counted only on chords that cross the gas (default), or the complete "
        "outer-minus-gas wall with wall-only chords",
        levels=("gas_chords", "complete"), default="gas_chords", sets={"complete": {"complete_outer_wall": True}},
        fidelity="complete", alternative=NONE, stock="Geant4 straw walls; the complete wall is the closer model",
        switch="cetracker --complete-outer-wall; DeviceChain(complete_outer_wall=)"),
    Approximation(
        "tracker_rows", "the response layer's StrawGasStep rows per track (nrow): from the tracker and albedo "
        "transport (default), or drawn from a library of the default chain's rows per (|p|, tan dip, r_max) cell of "
        "the entry helix, without the tracker transport (track observables only: no steps, digis or delta rays)",
        levels=("transported", "sampled"), default="transported", sets={"sampled": {"nrow_library": "default"}},
        fidelity="transported", alternative=NONE,
        stock="Geant4 tracker steps; the transported rows are the closer model (the library is built from them)",
        switch="DeviceChain(nrow_library=); bench entries cetracker:bench_run (CE stops) and bench_run_starts (W3/W4 "
               "generator files), not the cetracker CLI, which writes steps"),
    Approximation(
        "tracker_hits", "tracker digis and the response layer's rows per track: from the tracker transport, albedo "
        "and digitiser (default), or drawn whole from the nearest training track of the default chain "
        "(trkfastsim.digi.hitlib: (|p|, tan dip) cell, helix metric, the tracker's rotational symmetry and the "
        "entry-time difference move the donor's digis; no tracker steps). No library is shipped yet: the level "
        "takes DeviceChain(hit_library=path)",
        levels=("transported", "library"), default="transported", sets={"library": {"hit_library": "default"}},
        fidelity="transported", alternative=NONE,
        stock="Geant4 tracker steps and the stock digitiser; the transported digis are the closer model (the library "
              "is built from them)",
        switch="DeviceChain(hit_library=); bench entry cetracker:bench_run with chain kwargs (not the cetracker CLI)"),
    Approximation(
        "eloss_poisson_rounds", "device tracker: Poisson rounds of the Urban energy-loss sampler: 32 (default; "
        "about 1e-10 per sample) or 16 (the first 16 rounds draw the same; a count is capped at 16, about 3.7e-3 "
        "per Poisson count, three per sample, at the largest mean, 8): 3-12 % less W2-W4 time on a CPU core",
        levels=("rounds32", "rounds16"), default="rounds32", sets={"rounds16": {"eloss_rounds": 16}},
        fast="rounds16", fidelity="rounds32", alternative=NONE,
        stock="Geant4 G4UniversalFluctuation's Poisson draws (no fixed cap); 32 rounds is the closer model",
        switch="cetracker --eloss-rounds (device tracker); DeviceChain(eloss_rounds=)"),
    Approximation(
        "lane_floor", "device CE-chain, tracker and albedo transports: the floor of the lane buckets their live lanes "
        "are compacted into, 64 (default) or 8; the draws are positional in the bucket, so 8 is a new random stream "
        "of the same model (the same distributions, other events), with fewer padded lanes: about 1.1-1.8x on a "
        "CPU core for W2-W4",
        levels=("floor64", "floor8"), default="floor64", sets={"floor8": {"lane_floor": 8}},
        fast="floor8", fidelity="floor64", alternative=NONE,
        stock="Geant4 transports each track alone (no lanes); both floors are the same model",
        switch="cetracker --lane-floor (device tracker); DeviceChain(lane_floor=)"),
)
_TRACKER_FIXED = {
    "primary_only_steps": "no delta rays, conversions or other secondaries in the tracker besides the albedo "
                          "(DeviceChain(deltas=) takes a Geant4 delta-ray library .npz, opt-in; no level until the "
                          "library ships); stock StrawGasSteps from the production reco are the stock-art path",
    "reco_response": "no track fit: efficiency and residuals drawn from stock LoopHelix tables (default: measured on "
                     "the full Geant4 events, with the empirical joint draw; CE-only tables by name, "
                     "DeviceChain(response=\"ceonly\")); stock art: the injector (fasttrk_field.root) through "
                     "StrawGasStepsFromTable, stock digis and LoopHelix",
    "target_slab_physics": "flat slabs, constant field per layer, shell curvature as an axial field, no "
                           "secondaries (stock: Geant4 in the target geometry)",
}

_RPC_LEGS = Approximation(
    "rpc_legs", "W4 RPC internal-conversion events: both leptons of the pair through the chain (default: the "
    "positron leg with charge +1 and positron physics, its straw steps merged into the event before digitisation), "
    "or the electron only; DIO and CE births have no positron and are not affected. Without digis the positron leg "
    "changes no track observable or tracker-entry state, and the bench entry runs the electron only (exact)",
    levels=("pair", "electron"), default="pair", sets={"electron": {"rpc_legs": "electron"}}, fidelity="pair",
    alternative=NONE,
    stock="Geant4 transports both leptons of the pair; the pair is the closer model (the electron alone gives about "
          "half the triggered RPC yield)",
    switch="bench entry cetracker:bench_run_starts(rpc_legs=); run(positrons=) / DeviceChain.transport_pair (the "
           "cetracker CLI writes the electron only)")

W2 = Workflow("W2-W4", "stops or DIO/RPC electrons to tracker steps, digis and observables", _TRACKER + (_RPC_LEGS,),
              fixed={**_TRACKER_FIXED,
                     "rpc_internal_conversion_only": "W4: internal conversion pairs only; no external RPC (stock: "
                                                     "external RPC, the photon transported and converted in "
                                                     "material, both leptons)"},
              aliases=("W2", "W3", "W4"))

WORKFLOWS = {"W1": W1, "W2-W4": W2}
