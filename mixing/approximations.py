"""W6 (pileup mixing): the approximations of the device mixer.

The fixed ones have no switch (the sampler and the donor source are under active development): each is listed with
its stock alternative, the native art mixers (mixing/fcl/four_stream_response.fcl). Read by
``python3 -m mixing.stream_benchmark`` (--approx-preset, --approx, --approximations) and by
``python3 -m mu2efastsim.bench mixing.device_bench:run_pass``; the record goes into configuration.json and the bench
report.

``premix_pool`` (mixing.device_premix) is record-only: the W6 commands do not apply levels. The capacity file turns it
on (a ``response.premix`` block, as in capacities/run1a_mix1bb_batch256_premix.json) and the run records the file it
used; selecting the level only changes the record, so give the matching capacity file with it. For that reason no
preset selects it (``fast`` stays at off).
"""
from mu2efastsim.approximations import NONE, Approximation, Workflow

NATIVE = "native art mixing (fcl/four_stream_response.fcl)"

WORKFLOW = Workflow(
    "W6", "pileup mixing",
    (
        Approximation(
            "premix_pool", "background per signal event: drawn and digitised with the event (off), or one of P "
            "background events per time shift drawn and digitised once at setup, with only the straws and CRV FEBs "
            "the primary touches digitised per batch (premix); record-only, the capacity file applies it",
            levels=("off", "premix"), default="off",
            sets={"premix": {"device_capacities": "mixing/capacities/run1a_mix1bb_batch256_premix.json"}},
            fidelity="off", alternative=NONE,
            stock="a fresh background per event (level off); stock: " + NATIVE,
            switch="capacity file response.premix block (mixing.device_premix); not applied by the W6 commands"),
    ),
    fixed={
        "finite_donor_pools": "donor frames read in order and reused when the pool wraps; " + NATIVE,
        "independent_sampler_draws": "one shared intensity and four conditional Poissons from the JAX RNG, no event "
                                     "replay; stock seeded replay: fcl/four_stream_fast_inputs.fcl",
        "tracker_crv_only": "calorimeter and trigger not mixed; " + NATIVE,
    },
)
