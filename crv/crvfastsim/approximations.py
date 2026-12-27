"""W5 (CRY cosmics -> CRV coincidences): the approximations of the runchain and their switches.

Read by ``python -m crvfastsim runchain`` and ``python3 -m crvfastsim.analyses.runchain_bench`` (--approx-preset,
--approx NAME=LEVEL, --approximations FILE); the scheme is mu2efastsim.approximations. Every level drives an existing
runchain option (a keyword of runchain.run and the runchain option of the same name); the default levels set
nothing. The record goes into runchain_stats.json, the --emit file, the --save-reco NPZ and the bench report.
"""
from mu2efastsim.approximations import PORT, STOCK_ART, Approximation, Workflow

STEPS_INPUT = "Geant4 CrvSteps from art through runchain --steps-input (response and reco only)"

WORKFLOW = Workflow(
    "W5", "cosmics to CRV veto",
    (
        Approximation(
            "muon_eloss", "stage-C muon energy loss: the run configuration's model (range-out with sub-stepped bars "
            "where range_out is set) or one bar loss at the entry momentum",
            levels=("run_config", "entry_momentum"), default="run_config",
            sets={"entry_momentum": {"legacy_transport": True}},
            fidelity="run_config", alternative=STOCK_ART, stock=STEPS_INPUT, switch="runchain --legacy-transport"),
        Approximation(
            "below_msc", "run configurations with a below-plane world (Run 1A, 1B, 2): straight lines below the MSC "
            "plane, or multiple scattering bar to bar (NumPy transport)",
            levels=("straight", "scattered"), default="straight", sets={"scattered": {"below_msc": True}},
            fidelity="scattered", alternative=STOCK_ART, stock=STEPS_INPUT, switch="runchain --below-msc"),
        Approximation(
            "pulse_fit", "with --jax: 12-sample, 3-round device pulse fit, flagged waveforms refit at full length; "
            "full_length runs the NumPy response, which fits every waveform at full length",
            levels=("short_window", "full_length"), default="short_window", sets={"full_length": {"jax": False}},
            fidelity="full_length", alternative=PORT,
            stock="full-length pulse fit port (reco.pulsefit.reconstruct_full; stock Minuit oracle reco.stockfit)",
            switch="runchain --jax (absent: NumPy response, full-length fit)"),
        Approximation(
            "photon_float", "with --jax in a float64 chain: the photon kernels (substep positions and times, arrival "
            "and delay draws, arrival times) in the device float, or in float32 with the times widened back; float32 "
            "is a new random stream of the same model (other photons) with float32 rounding of the arrival times "
            "(about 1e-7 relative, 8 ps at 100 us); in a float32 chain both levels are the same",
            levels=("device", "float32"), default="device", sets={"float32": {"photon_float": "float32"}},
            fidelity="device", alternative=PORT,
            stock="the device photon kernels in the chain's float (scint-fibre-fastsim arrivals_jax; float64 chain: "
                  "every photon in float64)",
            switch="runchain --photon-float float32 (with --jax; not --fused-response)"),
        Approximation(
            "photon_substeps",
            "with --jax: photon kernel A per 0.1 mm substep, or per group of 4 or 10 substeps taken as one at the "
            "group centre with the group's photon numbers (row totals kept); the emission points along a step are "
            "quantised to 0.4 or 1 mm (table bins, scintillator and fibre membership, emission time): a new random "
            "stream with about 4 or 10 times fewer kernel-A substeps. The default, auto, is group4 when the device "
            "float is float64 (the W5 float64 default, decision 2026-12-27: validity 12/12) and per substep otherwise",
            levels=("auto", "substep", "group4", "group10"), default="auto",
            sets={"substep": {"photon_stride": 1}, "group4": {"photon_stride": 4}, "group10": {"photon_stride": 10}},
            fidelity="substep", alternative=PORT,
            stock="the device photon kernels per 0.1 mm substep (scint-fibre-fastsim arrivals_jax), as the stock "
                  "photon stage",
            switch="runchain --photon-stride 1, 4 or 10 (with --jax; not --fused-response)"),
    ),
    fixed={
        "straight_line_transport": "Geant4 transport; the stock-equivalent input is " + STEPS_INPUT,
        "secondaries_library": "Geant4 secondaries; the stock-equivalent input is " + STEPS_INPUT,
    },
)
