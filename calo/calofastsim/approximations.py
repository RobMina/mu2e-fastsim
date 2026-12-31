"""W7 (calorimeter): the approximations of the device chain (calofastsim.device_chain, calofastsim.entrant_chain).

Three have a level switch: ``digi_response`` (make_chain / make_steps_chain / make_entrant_chain ``digi_response=``),
and the nearest rule's ``entry_features_float`` and ``entry_distance`` (entrant_chain.pack_entrants ``feature_float=``
and ``max_entry_distance=``; the bench entry bench_entrants and w7_arm take them).
The default shower source is the per-entrant library with the nearest-donor rule (calofastsim.entrant_chain,
entrant_chain.W7_DEFAULT); the cell rule and the front-only library (device_chain.make_chain) remain available. The device chain has no command line; the
stock-equivalent input is stock steps through device_chain.make_steps_chain (digis exact, hits bit-exact, clusters
identical on stock steps), a different entry point rather than a level. The library settings (placement "crystal" or
"geometric", key_neighbors, d_edge) choose between library approximations, none of them stock, so they are not levels
here. Read by ``python3 -m mu2efastsim.bench`` for calofastsim entry points; the record goes into the bench report.
"""
from mu2efastsim.approximations import NONE, Approximation, Workflow

STEPS = "stock CaloShowerSteps through device_chain.make_steps_chain / steps_batch (exact on stock steps)"

WORKFLOW = Workflow(
    "W7", "calorimeter",
    (
        Approximation(
            "digi_response", "crystal hits: drawn per (event, crystal) from a table of the full chain's outcome (hit, "
            "energy ratio, time offset) per bin of the main deposit's visible energy, without digis "
            "(calofastsim.param_response, default), or photoelectrons, waveforms, digis and the template fit",
            levels=("waveform", "parametric"), default="parametric", sets={"waveform": {"digi_response": "waveform"}},
            fast="parametric", fidelity="waveform", alternative=NONE,
            stock="stock CaloDigiMaker and CaloRecoDigiMaker; the waveform response is the closer model (the table is "
                  "built from it)",
            switch="device_chain.make_chain / make_steps_chain(digi_response=)"),
        Approximation(
            "entry_features_float",
            "nearest rule: the entry features (energy, cosine, position key, azimuth, radius) and the entry "
            "distances in float64 (default), or in the library dtype (a float32 chain without float64 casts: "
            "rounding moves the nearest donor only near ties and the cell only near bin edges); in a float64 chain "
            "both levels are the same",
            levels=("float64", "library"), default="float64", sets={"library": {"feature_float": "library"}},
            fidelity="float64", alternative=NONE,
            stock="the Mu2eG4 host's nearest-donor selection in double precision; float64 is the closer model",
            switch="entrant_chain.pack_entrants(feature_float=); bench_entrants / w7_arm --feature-float"),
        Approximation(
            "entry_distance",
            "nearest rule: the largest entry distance of a nearest donor, 20 mm (default) or 15 or 10 mm: a shorter "
            "key window to search; entrants with no donor that near take the cell rule's draw (far=\"cell\")",
            levels=("mm20", "mm15", "mm10"), default="mm20",
            sets={"mm15": {"max_entry_distance": 15.0}, "mm10": {"max_entry_distance": 10.0}},
            fidelity="mm20", alternative=NONE,
            stock="the 20 mm nearest-donor rule of the per-entrant library (W7's default) is the closer model",
            switch="entrant_chain.pack_entrants(max_entry_distance=); bench_entrants / w7_arm --max-entry-distance"),
    ),
    fixed={
        "shower_library": "per-entrant library (calofastsim.entrant_chain): each particle's first crossing into a "
                          "disk envelope through the front face or inner edge draws the library entry nearest in "
                          "entry point, counting its 180-degree image, within its (species, face, disk, energy, "
                          "cosine) bins; with none within 20 mm (about 4 % of CE entrants), one of the 8 entries "
                          "nearest in entry radius (front) or depth (inner edge) within its cell; " + STEPS,
        "crystal_placement": "the donor pattern turned about the disk axis to the entry azimuth (about 0 or 180 "
                             "degrees from the donor's own, a symmetry of the crystal lattice, for nearest draws) and "
                             "moved onto the crystal grid at the entry; " + STEPS,
        "entry_faces_front_inner": "only front and inner-edge entrants get a response (back and outer-edge "
                                   "crossings are not in the library); " + STEPS,
        "template_fit_single_pass": "Newton template fit without the second pass for chi2/ndf > 1 (stock: TMinuit "
                                    "with the refit)",
    },
)
