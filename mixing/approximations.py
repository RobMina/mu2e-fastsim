"""W6 (pileup mixing): the approximations of the device mixer.

The fixed ones have no switch (the sampler and the donor source are under active development): each is listed with
its stock alternative, the native art mixers (mixing/fcl/four_stream_response.fcl). Read by
``python3 -m mixing.stream_benchmark`` (--approx-preset, --approx, --approximations) and by
``python3 -m mu2efastsim.bench mixing.device_bench:run_pass``; the record goes into configuration.json and the bench
report.

The switchable ones are record-only: the W6 commands do not apply levels. Each is turned on where its switch lives,
the tracker electronics ones by the TRKFASTSIM_APPROX environment variable (trkfastsim.digi.digi_jax, read at each
kernel call), the pulse kernel by MU2EFS_PULSE_KERNEL, the others by the capacity file (``--device-capacities``; the
run records the file it used). Selecting a level only changes the record, so set the matching switch with it. Every
default is the code's behaviour without the switch, and no preset selects a non-default level.
"""
from mu2efastsim.approximations import NONE, Approximation, Workflow

NATIVE = "native art mixing (fcl/four_stream_response.fcl)"
EXACT_DIGI = "the exact electronics digitiser (no TRKFASTSIM_APPROX); stock: StrawDigiMC (Offline TrackerMC)"
APPROX_SWITCH = "environment TRKFASTSIM_APPROX (trkfastsim.digi.digi_jax); not applied by the W6 commands"
FILE_SWITCH = "capacity file {} (--device-capacities); not applied by the W6 commands"
CAPACITIES = "mixing/capacities/"


def _electronics(name, description, levels, values):
    """A TRKFASTSIM_APPROX approximation; levels[0] is the exact default, values the setting of each other level."""
    return Approximation(
        "trk_" + name, description, levels=levels, default=levels[0],
        sets={level: {"TRKFASTSIM_APPROX": f"{name}={value}"} for level, value in zip(levels[1:], values)},
        fidelity=levels[0], alternative=NONE, stock=EXACT_DIGI, switch=APPROX_SWITCH)


WORKFLOW = Workflow(
    "W6", "pileup mixing",
    (
        _electronics("volt_window", "tracker electronics: the threshold searches and the 8-time peak search sum the "
                     "voltage of every earlier cluster (exact), or only of the K latest before the earliest query "
                     "(older pulses' tails dropped; lattice sums for TOT, ADC and saturation stay exact; a call whose "
                     "clusters do not fit runs exactly). 64 gave identical digis on the test piles; 32 moved a "
                     "two-chord pile's crossing by 212 TDC counts in float32",
                     ("exact", "64", "32"), (64, 32)),
        _electronics("sat_rebin", "tracker electronics: the saturation response sampled at the table's step (exact) "
                     "or F times more coarsely", ("exact", "2"), (2,)),
        _electronics("table_float", "tracker electronics: response tables stored in float32 in both device floats "
                     "(exact) or at half precision (products and sums unchanged; the voltage sums then run in XLA)",
                     ("exact", "float16", "bfloat16"),
                     ("float16", "bfloat16")),
        _electronics("fine_tol", "tracker electronics: the threshold crossing's regula falsi stops at 0.020 ns "
                     "(exact) or at a coarser tolerance (crossings move by up to about the tolerance)",
                     ("exact", "0.1"), (0.1,)),
        _electronics("fine_iters", "tracker electronics: at most 10 regula falsi passes for the threshold crossing "
                     "(exact) or fewer", ("exact", "3"), (3,)),
        Approximation(
            "pulse_kernel", "tracker electronics voltage sums: XLA (default) or the hepsimkernels.device.pulses "
            "Triton kernel over the run's own lanes, laid out once per launch (GPU only; the same terms, summed in "
            "another order: rounding)",
            levels=("xla", "pallas"), default="xla", sets={"pallas": {"MU2EFS_PULSE_KERNEL": "pallas"}},
            fidelity="xla", alternative=NONE, stock=EXACT_DIGI,
            switch="environment MU2EFS_PULSE_KERNEL (trkfastsim.digi.digi_jax); not applied by the W6 commands"),
        Approximation(
            "crv_pulse_model", "CRV reco pulses: the least-squares Gumbel fit of each pulse (fit) or the Gumbel "
            "through its largest window sample and its two neighbours (closed_form, crvfastsim.reco.pulsefit_jax); "
            "tracker unchanged",
            levels=("fit", "closed_form"), default="fit",
            sets={"closed_form": {"crv.pulse_model": "closed_form"}},
            fidelity="fit", alternative=NONE,
            stock="the pulse fit (level fit); stock: CrvRecoPulsesFinder (Offline CRVReco)",
            switch=FILE_SWITCH.format("response.crv.pulse_model")),
        Approximation(
            "reuse_streams", "tracker donor-frame digi reuse: the streams whose frames are digitised once at setup "
            "and reused (default: MuStopPileup and MuBeamFlash, the W6 default file), NeutralsFlash added "
            "(neutrals), or EleBeamFlash added as well (all: only the primary's straws and straws with two or more "
            "sources digitised per batch; the small EleBeamFlash pool repeats its setup draws)",
            levels=("default", "neutrals", "all"), default="default",
            sets={"neutrals": {"device_capacities": CAPACITIES + "run1a_mix1bb_batch256_neutrals.json"},
                  "all": {"device_capacities": CAPACITIES + "run1a_mix1bb_batch256_allreuse.json"}},
            fidelity="default", alternative=NONE,
            stock="the default file's reuse (run1a_mix1bb_batch256_exact.json: no reuse); stock: " + NATIVE,
            switch=FILE_SWITCH.format("response.tracker_reuse.streams")),
        Approximation(
            "premix_pool", "background per signal event: drawn and digitised with the event (off), or one of P "
            "background events per time shift drawn and digitised once at setup, with only the straws and CRV FEBs "
            "the primary touches digitised per batch (premix)",
            levels=("off", "premix"), default="off",
            sets={"premix": {"device_capacities": CAPACITIES + "run1a_mix1bb_batch256_premix.json"}},
            fidelity="off", alternative=NONE,
            stock="a fresh background per event (level off); stock: " + NATIVE,
            switch=FILE_SWITCH.format("response.premix (mixing.device_premix)")),
        Approximation(
            "premix_coincidences", "premixed pool, CRV coincidences of a batch with no FEB the primaries touch: the "
            "finder run over the merged pulses (recompute) or each event's pool coincidences copied, times moved "
            "(copy_if_untouched; the finder uses time differences only, so equal to rounding; +12 % events/s in "
            "float32, +1.5 % in float64 at batch 256)",
            levels=("recompute", "copy_if_untouched"), default="recompute",
            sets={"copy_if_untouched": {"premix.coincidences": "copy_if_untouched"}},
            fidelity="recompute", alternative=NONE,
            stock="the coincidence finder on every batch (level recompute); stock: CrvCoincidenceFinder (Offline)",
            switch=FILE_SWITCH.format("response.premix.coincidences")),
        Approximation(
            "premix_signal", "premixed pool, the signal primary's tracker digis: the touched straws digitised per "
            "batch with the pool event's steps (compute), or each signal frame's primary digitised alone once at "
            "setup and merged with the pool event's digis per batch (library: ROC jitter swapped, window and "
            "digital dead time over the union; a straw both hit keeps the earlier digi instead of the summed "
            "waveform, and each signal frame's digis repeat on every event that draws it); the level's file also "
            "copies coincidences (premix_coincidences copy_if_untouched) at batch 512",
            levels=("compute", "library"), default="compute",
            sets={"library": {"device_capacities": CAPACITIES + "run1a_mix1bb_batch512_premix_library.json"}},
            fidelity="compute", alternative=NONE,
            stock="the touched straws digitised per batch (level compute); stock: " + NATIVE,
            switch=FILE_SWITCH.format("response.premix.signal and library_rows")),
    ),
    fixed={
        "finite_donor_pools": "donor frames read in order and reused when the pool wraps; " + NATIVE,
        "independent_sampler_draws": "one shared intensity and four conditional Poissons from the JAX RNG, no event "
                                     "replay; stock seeded replay: fcl/four_stream_fast_inputs.fcl",
        "tracker_crv_only": "calorimeter and trigger not mixed; " + NATIVE,
    },
)
