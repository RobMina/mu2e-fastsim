"""W8 (device digis -> trigger decisions): the approximations of the device trigger.

tc_median has a switch (trigger.device.timecluster.MEDIAN); the others are listed with their stock alternative, the
stock replay (trigger/replay.py with the fast digis, paired by trigger/hybrid), which runs the stock trigger instead
of the device one. Read by
``python3 -m trigger.device.run decide`` (--approx-preset, --approx, --approximations) and by
``python3 -m mu2efastsim.bench trigger.device.bench:step`` (keyword tc_median); the record goes into the
decide JSON and the bench report. The device precision (--precision) is not an approximation level here.
"""
from mu2efastsim.approximations import NONE, Approximation, Workflow

REPLAY = "stock trigger replay on the same digis (trigger/replay.py --straw-digi-tag, trigger/hybrid pairing)"

WORKFLOW = Workflow(
    "W8", "trigger paths",
    (
        Approximation(
            "tc_median", "time clusters: t0 and position from boost's weighted P^2 median estimate, as stock (p2), "
            "or from the exact lower weighted median of the members by a sort (exact): the same decisions on the "
            "development dumps at about 15 % less W8 time on a CPU core; cluster t0 and position differ from stock's "
            "at the P^2 estimate's error",
            levels=("p2", "exact"), default="p2", sets={"exact": {"tc_median": "exact"}}, fast="exact",
            fidelity="p2", alternative=NONE,
            stock="TimeClusterFinder's boost weighted_p_square_quantile (the p2 level is its transcription)",
            switch="trigger.device.timecluster.MEDIAN; bench step(tc_median=); TRIGGER_DEVICE_TC_MEDIAN; "
                   "run decide --approx tc_median=exact"),
    ),
    fixed={
        "compact_helix_fit": "compact device helix fit in place of RobustHelixFinder/AgnosticHelixFinder; " + REPLAY,
        "kalseed_response": "KalSeedFilter as cuts plus a per-path pass probability, per process (decide --response "
                            "ce, dio, rpc, none or a file; default ce): the shipped binned response, rows in time-cluster hits "
                            "and helix momentum (CE/DIO: the apr helix paths; RPC: every tpr/apr track and helix path), "
                            "scalar factors from CE for the other paths; none: probability 1; " + REPLAY,
        "tracker_path_subset": "20 single-helix tracker paths of 52 on the device; the replay runs all 52",
        "no_delta_finder": "TrigFlagPH (DeltaFinder) off by default: no hit carries Background and "
                           "EnergySelection stays as TrigMakePH sets it; decide --deltafinder runs the "
                           "port (flags equal to stock); " + REPLAY,
    },
)
