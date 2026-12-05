"""W10 (cosmic muons -> weighted secondaries -> fake-CE candidates in the full detector): the approximations of the
cosmic chain and their switches; the scheme is mu2efastsim.approximations.

``secondary_weights`` is not an approximation of the physics: the three levels give the same expectation of every
quantity the secondaries carry (cosmicfastsim.weights). It is declared here because it changes the variance per muon
and the number of family events to reconstruct, which is what the fast / fidelity presets trade.
"""
from mu2efastsim.approximations import NONE, Approximation, Workflow

W10 = Workflow(
    "W10", "cosmic muons: hard secondaries in the DS region, weighted, to fake-CE candidates",
    (
        Approximation(
            "secondary_weights", "weights of the muons' hard secondaries (muIoni, muBrems, muPairProd above the "
            "secondary cut): split (W1, upstream's Mu2eG4ProcessCopier copies per G4Region with its maxEnergy rule "
            "and the two decay streams), forced (W2, one forced interaction per process and region crossing at weight "
            "the integral of the rate, the analog secondaries there dropped), or analog (every interaction once)",
            levels=("split", "forced", "analog"), default="split",
            sets={"forced": {"scheme": "forced"}, "analog": {"scheme": "analog"}},
            fast="forced", fidelity="split", alternative=NONE,
            stock="Production's split stage 2 (S2ResamplerSplitMain / MuDIF + FamilySplitSource); stock "
                  "S2Resampler is the analog level",
            switch="cosmicfastsim.weights.run_muon(scheme=)"),
        Approximation(
            "photonuclear", "muon photonuclear interactions (muonNuclear): library (discrete at Geant4's rate, the "
            "muon losing eps, their e+-/gamma above the cut from the pooled Geant4 11.3.2 ShieldingM library of "
            "hepsimkernels.munuclear) or mean_loss (their whole loss continuous at its mean, no secondaries)",
            levels=("library", "mean_loss"), default="library",
            sets={"mean_loss": {"photonuclear": "mean_loss"}},
            fast="mean_loss", fidelity="library", alternative=NONE,
            stock="G4MuonNuclearProcess (G4MuonVDNuclearModel, G4KokoulinMuonNuclearXS; Bertini / FTFP hadronic "
                  "vertex)",
            switch="cosmicfastsim.weights.run_muon(photonuclear=)"),
        Approximation(
            "pair_xs", "muPairProd rate: table (Geant4's lambda table, below the model's cross section between 0.85 "
            "and 1.2 GeV) or model (G4MuPairProductionModel's cross section)",
            levels=("table", "model"), default="table",
            sets={"model": {"pair_xs": "model"}},
            fidelity="table", alternative=NONE,
            stock="G4MuPairProduction with its lambda table (the table level)",
            switch="cosmicfastsim.weights.run_muon(pair_xs=)"),
        Approximation(
            "stagec_msc", "stage-C muon multiple scattering: cumulative Highland on the path's x/X0, one Gaussian "
            "deflection per chord, no lateral displacement (highland), or none",
            levels=("highland", "none"), default="highland", sets={"none": {"msc": "none"}},
            fidelity="highland", alternative=NONE,
            stock="G4MuMultipleScattering (WentzelVI) with G4CoulombScattering; Highland is the closer level here",
            switch="cosmicfastsim.stagec_jax.Settings(msc=)"),
        Approximation(
            "stagec_loss_fluct", "stage-C muon continuous loss: the ionisation part fluctuated (Urban, with the "
            "constants of the chord's longest material) or at its mean",
            levels=("urban", "mean"), default="urban", sets={"mean": {"fluct": False}},
            fast="mean", fidelity="urban", alternative=NONE,
            stock="G4UniversalFluctuation (Urban) per step and material",
            switch="cosmicfastsim.stagec_jax.Settings(fluct=)"),
    ),
    fixed={
        "photonuclear_not_split": "muonNuclear secondaries are made once at weight 1 in every scheme, as upstream's "
                                  "copier splits only muIoni, muBrems, muPairProd and Decay",
        "muon_secondaries_below_cut": "muon secondaries below the 80 MeV soft-kill energy are not made, also in the "
                                      "calorimeter region where stock keeps them",
        "stagec_interaction_place": "stage C fires each process at most once per chord, in a label drawn with "
                                    "probability rate x length and at a point of that label on the straight chord; a "
                                    "second interaction of a process on one chord moves to the next chord with "
                                    "material (the count is kept; stock: Geant4's step limit by the interaction length)",
        "stagec_no_em_recoil": "stage C keeps the muon direction after muIoni, muBrems and muPairProd (only the "
                               "energy transfer), as the reference weights.run_muon",
        "stagec_forced_on_host": "the forced scheme (W2) runs in weights.run_muon only; the device has split and "
                                 "analog",
        "stagec_round_solids": "stage-C geometry: round solids as equal-area n-gons (dsgeometry chord_tol or ngon), "
                               "cone, polyhedra, torus and sphere solids not yet built (listed by the dsgeometry summary)",
    },
)

WORKFLOWS = {"W10": W10}
