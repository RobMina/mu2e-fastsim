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
            switch="tsdevice --arm (CLI only; the bench entry runs the condensed chain)"),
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
            switch="tsdevice --vacuum-step, --vacuum-turn-cap; bench_chain(vacuum_step=, vacuum_turn_cap=); "
                   "Settings.vacuum_step_mm, Settings.vacuum_turn_cap"),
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
        "target-local keys, entrance azimuth folded by the axial symmetry); everything after the plane unchanged. "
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
        switch="DeviceChain(nrow_library=); bench entry cetracker:bench_run (not the cetracker CLI, which writes steps)"),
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
    Approximation(
        "tracker_chord", "device tracker chord length: min(chord cap, sqrt(8 rho sagitta)): 10 mm and 0.02 mm "
        "(default), or the 20 mm cap of stock's field steps with a 0.05 or 0.1 mm sagitta (fewer, longer chords)",
        levels=("s002_c10", "s005_c20", "s01_c20"), default="s002_c10",
        sets={"s005_c20": {"tracker_sagitta_mm": 0.05, "chord_mm": 20.0},
              "s01_c20": {"tracker_sagitta_mm": 0.1, "chord_mm": 20.0}},
        fast="s01_c20", fidelity="s002_c10", alternative=NONE,
        stock="Geant4 steps of at most 20 mm in the tracker field (bfieldMaxStep), in chords of at most 0.01 mm "
              "sagitta (deltaChord); the 0.02 mm default is the closer model",
        switch="DeviceChain(chord_mm=, tracker_sagitta_mm=)"),
    Approximation(
        "tracker_material_steps", "device tracker: energy loss and Highland scattering sampled on every chord "
        "(default), or once per 2 or 4 chords on the material lengths summed over them, at the momentum of the last "
        "chord's start (the loss of a track that leaves in between is applied, its scattering dropped)",
        levels=("every1", "every2", "every4"), default="every1",
        sets={"every2": {"tracker_material_every": 2}, "every4": {"tracker_material_every": 4}},
        fast="every4", fidelity="every1", alternative=NONE,
        stock="Geant4 samples the loss and scattering on every step, limited by the straw boundaries; every chord is "
              "the closer model",
        switch="DeviceChain(tracker_material_every=)"),
    Approximation(
        "tracker_msc", "device tracker multiple scattering: a Highland core kink at each chord end (default) or none",
        levels=("highland", "none"), default="highland", sets={"none": {"tracker_msc": False}},
        fast="none", fidelity="highland", alternative=NONE,
        stock="Geant4 Urban multiple scattering in the straws and support; Highland is the closer model",
        switch="DeviceChain(tracker_msc=)"),
    Approximation(
        "tracker_field", "device tracker field: the DS field map, trilinear at each chord start and midpoint "
        "(default), or the nominal field vector at the tracker origin everywhere",
        levels=("map", "uniform"), default="map", sets={"uniform": {"tracker_field": "uniform"}},
        fast="uniform", fidelity="map", alternative=NONE,
        stock="Geant4 in the DS field map; the map is the closer model",
        switch="DeviceChain(tracker_field=)"),
    Approximation(
        "tracker_loss_dtype", "device tracker in float64: the energy-loss samplers (Urban, deltas, brem) in the "
        "transport's float (default) or in float32 with float32 tables (no effect on a float32 transport)",
        levels=("transport", "float32"), default="transport", sets={"float32": {"tracker_loss_f32": True}},
        fast="float32", fidelity="transport", alternative=NONE,
        stock="Geant4 samples in double precision; the transport float is the closer model",
        switch="DeviceChain(tracker_loss_f32=)"),
    Approximation(
        "tracker_reach", "device tracker: every track that enters is transported (default), or tracks whose entry "
        "helix in the nominal field stays more than 5 mm inside the innermost straw are not transported (no straw "
        "steps; such a track makes no hits and passes no track cut)",
        levels=("all", "reach"), default="all", sets={"reach": {"tracker_reach_margin_mm": 5.0}},
        fast="reach", fidelity="all", alternative=NONE,
        stock="Geant4 transports every track through the tracker; all is the closer model",
        switch="DeviceChain(tracker_reach_margin_mm=)"),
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
