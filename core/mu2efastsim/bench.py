"""mu2efastsim.bench: the warm-rate timer of hep-simbench (hepsimbench.bench) with Mu2e's per-workflow GPU launch
settings (mu2efastsim.devloops) as an extension. Every name, option and report field is as before the extraction.

    python3 -m mu2efastsim.bench MODULE:FUNC --events N [--prepare MODULE:FUNC] [--kwargs JSON] [--dtype float32]
                                 [--workflow W2] [--boundary "stops -> reco CE track"] [--output-included]
                                 [--fresh-inputs [--seed S]] [--passes 3] [--out bench.json]
                                 [--device-loops auto|on|off] [--graph-concurrency auto|on|off]
                                 [--approx-preset default|fast|fidelity] [--approx NAME=LEVEL ...]
                                 [--approximations FILE]

See hepsimbench.bench for what is measured and reported; this module adds --device-loops and --graph-concurrency
(hepsimbench.bench.DeviceLoops over mu2efastsim.devloops, chosen before the entry point creates a backend) and the
report's device_loops and graph_concurrency fields.
"""
from hepsimbench.bench import *  # noqa: F401,F403
from hepsimbench.bench import DeviceLoops
from hepsimbench.bench import main as _main

PROG = "python3 -m mu2efastsim.bench"


class DevLoops(DeviceLoops):
    """XLA device-side loops and concurrent graph regions per workflow (mu2efastsim.devloops)."""

    def __init__(self):
        super().__init__("mu2efastsim.devloops")


def main(argv=None):
    return _main(argv, prog=PROG, extensions=(DevLoops(),))


if __name__ == "__main__":
    raise SystemExit(main())
