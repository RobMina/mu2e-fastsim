"""W8 (device digis -> trigger decisions): the approximations of the device trigger.

tc_median, mva, strict_float, tc_slots, tc_loops, tc_sums, helix_lstep, early_reject and x64 have switches (trigger/device/approx.py); the others are listed with their stock alternative, the
stock replay (trigger/replay.py with the fast digis, paired by trigger/hybrid), which runs the stock trigger instead
of the device one. Read by
``python3 -m trigger.device.run decide`` (--approx-preset, --approx, --approximations) and by
``python3 -m mu2efastsim.bench trigger.device.bench:step`` (keywords tc_median, mva, strict_float, tc_slots, tc_loops, tc_sums,
helix_lstep, early_reject, x64;
trigger/device/approx.py sets them before the chain compiles); the record goes into the
decide JSON and the bench report. The device precision (--precision) is not an approximation level here.
"""
from mu2efastsim.approximations import PORT, Approximation, Workflow

REPLAY = "stock trigger replay on the same digis (trigger/replay.py --straw-digi-tag, trigger/hybrid pairing)"

WORKFLOW = Workflow(
    "W8", "trigger paths",
    (
        Approximation(
            "tc_median", "time clusters: the median that seeds the prefilter, boost's weighted P^2 estimate as "
            "stock (p2) or the exact lower weighted median of the members by a sort (exact); clusterMean then sets "
            "t0 and position, so clusters differ only where the prefilter keeps other hits: the same decisions on "
            "the development dumps at about 15 % less W8 time on a CPU core",
            levels=("p2", "exact"), default="p2", sets={"exact": {"tc_median": "exact"}}, fast="exact",
            fidelity="p2", alternative=PORT,
            stock="TimeClusterFinder's boost weighted_p_square_quantile (the p2 level is its transcription)",
            switch="trigger.device.timecluster.MEDIAN; bench step(tc_median=); "
                   "run decide --approx tc_median=exact"),
        Approximation(
            "mva", "time clusters: the MVA of TimeClusterFinder's refinement and recovery as stock (MVATools::evalMVA's "
            "sequential float sums, glibc's expf) or as matmuls with float32 sums and jnp.exp: fast (float32 inputs), "
            "tf32 (TF32 inputs where the GPU has them), bf16 (bfloat16 inputs); on the development dumps fast and tf32 "
            "change no decision and bf16 about 110 of 975,000",
            levels=("stock", "fast", "tf32", "bf16"), default="stock",
            sets={"fast": {"mva": "fast"}, "tf32": {"mva": "tf32"}, "bf16": {"mva": "bf16"}}, fast="fast",
            fidelity="stock", alternative=PORT, stock="MVATools::evalMVA (the stock level is its transcription)",
            switch="trigger.device.mva.LEVEL; bench step(mva=); run decide --approx mva=fast"),
        Approximation(
            "strict_float", "time clusters and helices: the double steps that timecluster.py and helix.py take in "
            "their own F64 (time-cluster bin centres, the time-of-flight denominator, the initial t0 error, the calo "
            "cluster z, the compact helix fit) in float64 in either precision of the chain (f64) or in float32 (f32); "
            "the time clusters' running t0 / t0err updates stay float64; on the development dumps no decision changes "
            "in the float32 chain and about 400 of 975,000 in the float64 chain",
            levels=("f64", "f32"), default="f64", sets={"f32": {"strict_float": "f32"}}, fast="f32", fidelity="f64",
            alternative=PORT, stock="TimeClusterFinder's double arithmetic and the compact helix fit in double (the "
                                    "f64 level)",
            switch="trigger.device.timecluster.F64 and helix.F64; bench step(strict_float=); "
                   "run decide --approx strict_float=f32"),
        Approximation(
            "tc_slots", "time clusters: candidate bins x peak slots per event, 64x16 (stock capacity), 32x12 (above the "
            "development dumps' largest event, 25 candidates and 10 peaks) or 16x8 (below it; overflow flagged)",
            levels=("64x16", "32x12", "16x8"), default="64x16",
            sets={"32x12": {"tc_slots": "32x12"}, "16x8": {"tc_slots": "16x8"}}, fast="32x12", fidelity="64x16",
            alternative=PORT, stock="TimeClusterFinder (no fixed capacity; 64x16 holds every event seen)",
            switch="trigger.device.timecluster.NCAND / NPEAK; bench step(tc_slots=); "
                   "run decide --approx tc_slots=32x12"),
        Approximation(
            "tc_loops", "time clusters: the prefilter, refinement and recovery loops, one hit removed or added per "
            "iteration with the cluster updated in between (stock), every offending hit at once per iteration until "
            "none is left (bulk), or one bulk iteration each (once)",
            levels=("stock", "bulk", "once"), default="stock",
            sets={"bulk": {"tc_loops": "bulk"}, "once": {"tc_loops": "once"}}, fast="once", fidelity="stock",
            alternative=PORT, stock="TimeClusterFinder::refineCluster / recoverHits (the stock level)",
            switch="trigger.device.timecluster.LOOPS; bench step(tc_loops=); run decide --approx tc_loops=bulk"),
        Approximation(
            "tc_sums", "time clusters: clusterMean's weighted sums of the members' times and positions as float sums "
            "in hit order (stock) or as one reduction each (tree; the rounding of the sums changes)",
            levels=("stock", "tree"), default="stock", sets={"tree": {"tc_sums": "tree"}}, fast="tree",
            fidelity="stock", alternative=PORT, stock="TimeClusterFinder::clusterMean (the stock level)",
            switch="trigger.device.timecluster.SUMS; bench step(tc_sums=)"),
        Approximation(
            "helix_lstep", "helices: the phi-z lambda scan of the compact helix fit (the exact-port finders keep "
            "their own) in steps of fitFZStepLambda (stock) or of twice (x2) or four times (x4) it, half or a quarter "
            "of the scan rows; the line fit after the scan refines lambda, but the grid is coarser in 1/lambda by the "
            "step over lambda^2, so small-|lambda| helices are the ones at risk (a best row off the coherence peak, a "
            "wrong unwrap)",
            levels=("stock", "x2", "x4"), default="stock", sets={v: {"helix_lstep": v} for v in ("x2", "x4")},
            fast=None, fidelity="stock", alternative=PORT, stock="the scan in fitFZStepLambda (the stock level)",
            switch="trigger.device.helix.LSTEP; bench step(helix_lstep=); run decide --approx helix_lstep=x2"),
        Approximation(
            "early_reject", "events with fewer StrawDigis than a bound get every path false without the chain: off "
            "(stock), exact (the smallest time-cluster MinNHits: no such event has a time cluster, the same "
            "decisions; tpr / apr menus only) or a digi count above it (16 to 128: events that would pass are lost)",
            levels=("off", "exact", "16", "24", "32", "48", "64", "96", "128"), default="off",
            sets={v: {"early_reject": v} for v in ("exact", "16", "24", "32", "48", "64", "96", "128")},
            fast=None, fidelity="off", alternative=PORT, stock="every event through the trigger paths (off)",
            switch="trigger.device.approx.EARLY_REJECT (bench only); bench step(early_reject=)"),
        Approximation(
            "x64", "float64 chain: x64 on in every stage (all) or the chain traced as the float32 chain with the "
            "response draws as the float64 chain's in 32-bit arithmetic (paths; float64 one-call path only): the "
            "stages' float results are float32 values and the helix cuts read them, so equal decisions are measured, "
            "not guaranteed: the same decisions on the development dumps (0 of 975,000) at the float32 chain's rate",
            levels=("all", "paths"), default="all", sets={"paths": {"x64": "paths"}}, fast=None, fidelity="all",
            alternative=PORT, stock="the float64 chain with x64 on in every stage (the all level)",
            switch="trigger.device.approx.X64 (Chain x64=); bench step(x64=) with TRIGGER_DEVICE_X64; "
                   "run decide --approx x64=paths"),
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
    aliases=("trigger",),
)
