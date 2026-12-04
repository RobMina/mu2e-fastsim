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
    ),
    fixed={
        "photonuclear_secondaries": "muon photonuclear interactions change the muon at their mean loss and make no "
                                    "secondaries (stock: G4MuonVDNuclearModel final states)",
        "muon_secondaries_below_cut": "muon secondaries below the 80 MeV soft-kill energy are not made, also in the "
                                      "calorimeter region where stock keeps them",
    },
)

WORKFLOWS = {"W10": W10}
