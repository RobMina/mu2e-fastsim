"""mu2efastsim.devloops: hep-simkernels' hepsimkernels.devloops (the code moved there; this name stays for every
existing import) with Mu2e's per-workflow table registered. GPU command-buffer settings chosen per workflow:
device-side loops (MU2EFS_DEVICE_LOOPS) and concurrent graph regions (MU2EFS_GRAPH_CONCURRENCY), each auto
(default), 1 or 0.

Device loops. XLA records most GPU kernels of a compiled program into command buffers (CUDA graphs), but by default it
runs a `lax.while_loop` or `lax.cond` from the host: after each iteration the predicate is copied to the host, which
then launches the next iteration. With device loops on, `--xla_gpu_enable_command_buffer=+CONDITIONAL,+WHILE` is
appended to XLA_FLAGS: XLA keeps its default command-buffer types and also records loops and conditionals, which then
run on the device (CUDA conditional nodes). The calorimeter device chain compiles its chains without command buffers
(a per-jit XLA option; its clustering gave wrong clusters with device loops on A100 GPUs).

Concurrent graph regions. By default XLA records the kernels of a command buffer as a chain, one after another. With
them on, `--xla_gpu_graph_enable_concurrent_region=true` is appended: kernels that do not depend on each other become
parallel branches of the CUDA graph, so many small kernels share the GPU.

Both change how kernels are launched, not what they compute (outputs compared per jitted call against command buffers
off and the CPU for W1, W2, W5, W6, W7, W8, both dtypes; W6 output files identical with and without concurrency). Both
have no effect on CPU backends. Which is faster depends on the workflow, so in auto each follows WORKFLOWS, built from
same-job A100-80 rates (warm events/s over 2 warm passes, cold compile cache):

    workflow   loops on / off, f64 | f32               loops   concurrency
    W1         624 / 608 | 869 / 844 (+3 %)              on      on (loops on, 1.01M fresh inputs / pass, pool
                                                                 262,144, current tsdevice: concurrency on / off
                                                                 14,196 / 11,294 | 21,924 / 16,853, +26..+30 %;
                                                                 stops and every output bit-identical)
    W2         76 / 101 | 35 / 42 (5,000 / pass);        off     on (loops off, 200k / pass with digis,
               200k / pass: 1,865 / 2,087 | 2,036 / 2,424        same build and GPU, compiles excluded:
                                                                 concurrency on / off 2,750 / 2,560 |
                                                                 3,844 / 3,438, +7..+12 %)
    W3, W4     W2's CE chain                             off     on
    W5 plain   2,810 / 2,989 | 2,762 / 2,823 (-2..-6 %)   off     off
    W5 refit   3,119 / 3,132 | 3,040 / 3,045 (~0)        off     off  (same "W5" entry)
    W6         279 / 260 | 295 / 272 (+7..+8 %)          on      on (x1.03-1.07, output files identical)
    W7         3,551 / 3,557 | 5,459 / 5,460 (0)         off     off
    W8         39,137 / 35,383 | 44,148 / 39,594 (+11 %)  on      off  (the trigger with fewer loop iterations and
               packed results; decisions on / off identical, 819,000 per dtype; 13,000 / pass; before them,
               7,013 / 7,848 | 7,509 / 8,600, -11..-13 %)

Concurrency is on only where it is measured faster and its outputs were checked (W1, W6, and the CE chain W2-W4 with
its loops off). A workflow not in the table, and a process that names none, gets both off. The CE chain (W2, W3, W4: the
transport while loop in cechain_jax.run) hangs on A100 GPUs with device loops and concurrency both on, in both
dtypes, while either alone completes: for those workflows the combination cannot be selected (CE_CHAIN): when device
loops are on, by any override, concurrency is turned off with a warning.

Overrides, per setting: select's `loops` / `concurrency` argument (an entry point's --device-loops /
--graph-concurrency on|off), then MU2EFS_DEVICE_LOOPS / MU2EFS_GRAPH_CONCURRENCY = 1 or 0, then the table. A value
the user put in XLA_FLAGS for either flag is left alone (except the CE-chain combination above).

XLA reads XLA_FLAGS when JAX creates its first backend. `apply()` runs when the `mu2efastsim` package is imported (as
for determinism.py): it appends a flag only when its setting is forced on (1). A workflow entry point then calls
`select(workflow)` before it creates a JAX backend (mu2efastsim.bench does, from --workflow or a forced option;
without either the entry point's own select decides; beamfastsim.cetracker for W2; beamfastsim.tsdevice for W1;
mixing.device_backend for W6). The first select of a process decides; a later
one changes a setting only with an explicit argument. A select after a JAX backend exists cannot change anything: it
is recorded as `late`, with a warning when it would have. `state()` and `concurrency_state()` (recorded by
`precision.provenance()` and the bench report) give the setting, the workflow, what decided it (workflow, setting,
flag, or user when a user XLA_FLAGS value stands) and the flag value XLA sees. The tokens added here are listed in
HEPSIMKERNELS_DEVLOOPS_OWN, which child processes inherit with XLA_FLAGS: a child records them as flag_source
"inherited" and can reselect them for its own workflow (they are not the user's). Standard library only.

This module registers WORKFLOWS below and the CE chain (W2-W4) as hepsimkernels.devloops.EXCLUSIVE, then aliases
itself to that module (one state per process); CE_CHAIN is the set of those workflows.
"""

import sys

import hepsimkernels.devloops as _module

# auto mode, per workflow: (device loops, concurrent graph regions); measured numbers in the docstring above.
# Unlisted workflows and None: both off.
WORKFLOWS = {
    "W1": (True, True),
    "W2": (False, True),
    "W3": (False, True),
    "W4": (False, True),
    "W5": (False, False),
    "W6": (True, True),
    "mixing": (True, True),
    "W7": (False, False),
    "W8": (True, False),
}
# workflows that run the CE chain, which hangs with device loops and concurrency both on (a fixed set: EXCLUSIVE is
# registered from it below)
CE_CHAIN = {"W2", "W3", "W4"}

_module.register(WORKFLOWS, {w: "the CE chain" for w in sorted(CE_CHAIN)})
_module.CE_CHAIN = CE_CHAIN
sys.modules[__name__] = _module
