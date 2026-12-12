# mu2e-fastsim-core

Detector-independent core of the Mu2e Geant4-free fast simulation: muon energy loss and fluctuations matched to
Geant4 11.3.2, materials, the passive world from a GDML export, straight-line crossings, multiple scattering and slab
transport, the flat-table interchange format, statistics, the CRY cosmic generator backends, the compute-endpoint
adapters with the Mu2eBO kit (`fastsimkit`), and the site configuration and test tooling of every package.

The `core/` package of [`mu2e-fastsim`](https://github.com/RobMina/mu2e-fastsim), beside `crv/` and `tracker/`; work
from a clone of that repository. Code only: no Mu2e-internal conditions, tables, data or results.

## Status

| Part | State |
|---|---|
| muon energy loss, Urban fluctuations, Birks, deltas (`eloss`) | reference implementation; validated through CRV V1 and tracker T-V1 against Geant4 |
| JAX twin of the loss sampler (`eloss_jax`) | validated against NumPy; used by the beam stage |
| world, crossings, scattering, slab transport | validated through the CRV and tracker comparisons |
| CRY backends (`cry_native`, `cry_device`) | opt-in; device generator consistent with stock CRY (accepted rate 0.9998 +- 0.0016) |
| endpoints and `fastsimkit` | UVA (Slurm), Fermilab EAF, ALCF Polaris (IRI) and Aurora (PBS) job paths; admission and recovery unit-tested |
| electrons (`ebrem`, `eioni`, `emsc`, `eannihil`, `eslab`, `eslab_jax`) | validated in slabs against Geant4 option 4: brem, ionisation, multiple scattering and e+ annihilation (loss chi2/ndf 0.6-1.4 in the slab cases; 1 X0 W stopped 18.28 vs 18.41 %, reflected 0.336 vs 0.347 +- 0.013 %); thin-layer exit angles at 105 MeV differ (Geant4 WentzelVI stepping); field stepping (`ehelix`, `eslab(field=)`) checked against analytic helices and RK4; device stepper `eslab_jax` matches the NumPy model, with opt-in start depth, field and lane compaction (13x on 1 X0 W); `lane_tables` / `lane_step` run the slab step inside a caller's device loop with a layer type per lane (e.g. the conversion-electron chain) |
| device precision (`precision`) | float32 by default in the CRV device kernels (`MU2EFS_DEVICE_FLOAT`; float64 one variable away); beam, tracker and host code stay float64 |
| response and interaction libraries (`library`) | shared core of every subsystem library: manifest, hashing, checked loader, registry and release assets, axes and binning, out-of-domain accounting, validation records and the common fidelity/performance vocabulary ([`docs/libraries.md`](docs/libraries.md)); the tracker row pools (`tracker.nrow.run1a`) are on it |
| GPU determinism (`determinism`) | XLA autotuning off by default (`MU2EFS_DEVICE_DETERMINISTIC`), so device output repeats run to run on one GPU kind; recorded in the precision provenance |
| Device-side loops (`devloops`) | per workflow by default (`MU2EFS_DEVICE_LOOPS=auto`; `1`/`0` or an entry point's `--device-loops on/off` force it): XLA runs loops and conditionals inside GPU command buffers instead of from the host; on where measured faster (W1, W6), off elsewhere (W2-W5, W7, W8, unlisted); recorded in the precision provenance and the bench report |
| Concurrent graph regions (`devloops`) | per workflow by default (`MU2EFS_GRAPH_CONCURRENCY=auto`; `1`/`0` or the bench's `--graph-concurrency on/off` force it): independent kernels of a command buffer run as parallel graph branches; same results; on where measured faster with outputs checked (W6, and the CE chain W2-W4 with its device loops off), off elsewhere; never together with device loops for the CE chain (it hangs); recorded in the precision provenance and the bench report |

Details: [`docs/validation.md`](docs/validation.md), [`docs/limitations.md`](docs/limitations.md).

## Geometry-portable interaction libraries (experimental)

The opt-in [`component_response`](docs/component-response.md) prototype replays complete local interactions in
rigidly placed finite components: correlated deposits, particle ancestry and first-boundary exits. It includes
field-free vacuum handoff tests for translated/rotated components, not a trained physics bank or production
navigator. Existing nominal-detector shower templates cannot be assumed portable merely because primary transport
accepts a new geometry. No current simulation default uses this prototype.
The opt-in [`saved G4 exporter`](art/README.md) recovers retained trajectories, raw step states and ancestry from
existing art files without rerunning simulation; extraction does not imply complete boundary-response coverage.

## Quickstart

```bash
git clone https://github.com/RobMina/mu2e-fastsim.git && cd mu2e-fastsim
export PYTHONPATH=$PWD/core
python3 -m pytest -q -p no:cacheprovider core/tests       # no inputs needed; JAX tests skip without JAX
```

```python
import numpy as np
from mu2efastsim import eloss, materials
loss = eloss.sample_loss(np.random.default_rng(1), materials.POLYSTYRENE, p_MeV, length_mm, tcut_MeV)
```

More: [`docs/running.md`](docs/running.md) (install, input verification, the kit and its tasks, endpoint scripts).

## Map

| Path | Content |
|---|---|
| `mu2efastsim/eloss.py`, `eloss_jax.py`, `materials.py`, `transport.py` | energy loss, fluctuations, materials, multiple scattering and slab loss |
| `mu2efastsim/ebrem.py`, `eioni.py`, `emsc.py`, `eannihil.py`, `eslab.py`, `eslab_g4.py`, `data/` | electrons and positrons: bremsstrahlung (Seltzer-Berger tables), ionisation, multiple scattering, annihilation, slab crossing, Geant4 comparison (`eslab_g4`: the Mu2eG4 readback reader over `hepsimkernels.slabcompare`) |
| `mu2efastsim/eslab_jax.py` | device (JAX) twin of the slab stepper: tables from the NumPy models, fixed-shape lanes, follows the input float |
| `mu2efastsim/ehelix.py` | charged-track stepping in a magnetic field: exact helix, RK4, path to a plane, G4BL field-map lookup, vacuum propagation |
| `mu2efastsim/world.py`, `worldcensus.py`, `crossings.py` | GDML world, its census (`hepsimkernels.worldcensus`), ray-box crossings (NumPy or JAX) |
| `mu2efastsim/tables.py`, `match.py`, `stats.py`, `plots.py` | table I/O in the art dumper layout, key joins, statistics, plots |
| `mu2efastsim/cry_*.py`, `cosmic_cry.py`, `native/cry/` | CRY 1.7 native adapter and container recipe, device sampler, validation |
| `mu2efastsim/endpoints/` | Mu2e configuration of the [hep-endpoints](https://github.com/RobMina/hep-endpoints) adapters (Slurm over ssh with automatic GPU type: MIG slice for one-GPU jobs up to 32 GB; EAF; kit host only) and the Mu2eBO kit |
| `mu2efastsim/precision.py` | device float of the JAX kernels (`MU2EFS_DEVICE_FLOAT`), scoped to registered modules and `precision.jit` kernels |
| `mu2efastsim/determinism.py` | GPU run-to-run determinism: appends `--xla_gpu_autotune_level=0` to `XLA_FLAGS` when the package is imported (`MU2EFS_DEVICE_DETERMINISTIC=0` turns it off) |
| `mu2efastsim/devloops.py` | GPU command-buffer settings per workflow: device-side loops (`--xla_gpu_enable_command_buffer=+CONDITIONAL,+WHILE`) and concurrent graph regions (`--xla_gpu_graph_enable_concurrent_region=true`); at import only forced values (`=1`) are appended; `select(workflow, loops, concurrency)` (from `mu2efastsim.bench --workflow`, `beamfastsim.cetracker` W2, `beamfastsim.tsdevice` W1, `mixing.device_backend` W6) sets both from `WORKFLOWS` (measured rates in the module docstring) before the first JAX backend; `CE_CHAIN` (W2-W4) never gets both on |
| `mu2efastsim/site.py`, `inputs.py` | site configuration from the environment; input manifest check and fetch (hep-simlib's `hepsimlib.library.inputs` under the Mu2e command name) |
| `mu2efastsim/testing.py`, `testselect.py`, `ci/` | shared pytest hooks, the site-path checker, test selection (hep-simlib's `hepsimlib.testing.select` under the Mu2e command name), CI pins and helpers |
| `uva/`, `aurora/`, `iri/`, `eaf/` | endpoint job scripts (UVA Slurm, ALCF Aurora, ALCF Polaris IRI, Fermilab EAF) |
| `tests/` | pytest suite |

Docs: [`architecture.md`](docs/architecture.md), [`running.md`](docs/running.md), [`validation.md`](docs/validation.md),
[`limitations.md`](docs/limitations.md), [`gpu_port.md`](docs/gpu_port.md) (JAX loss sampler),
[`native-cry.md`](docs/native-cry.md), [`device-cry.md`](docs/device-cry.md), and the endpoint contracts
[`endpoint-admission.md`](docs/endpoint-admission.md), [`slurm-recovery.md`](docs/slurm-recovery.md),
[`artifact-bindings.md`](docs/artifact-bindings.md), [`geometry-capabilities.md`](docs/geometry-capabilities.md),
[`tracker-point.md`](docs/tracker-point.md); the warm-rate timer [`bench.md`](docs/bench.md).

## Site configuration

No site, user or storage path is built into the package. Every path, host and account comes from the environment
(`mu2efastsim/site.py`; the template is the umbrella's
[`site.env.example`](https://github.com/RobMina/mu2e-fastsim/blob/main/site.env.example)). Code that needs an unset
variable raises `mu2efastsim.site.SiteConfigError` naming it; shell scripts stop with `${VAR:?...}`.
`mu2efastsim.testing.check_site_paths`, run by every repository's `tests/test_no_site_paths.py`, keeps user names and
site paths out of the repository.

## Tests and CI

CI (the repository's `.github/workflows/tests.yml`, suite `core`) runs the suite on every pull request that touches
core, crv or beam, twice: with the pinned packages of `ci/requirements.txt` (CPU JAX) and without JAX, where JAX tests
must skip. Rules: the repository's `CONTRIBUTING.md`.

## Studies kept off main

| Branch | Contents |
|---|---|
| `park/endpoint-esnet` | ESnet IRI v2 jobs and scripts, Globus helper, Polaris hello/env probes |
| `park/beam-loss-studies` | `eloss_split_jax` (slab-split loss study for the beam stage) |

## License

Apache-2.0 (`LICENSE`, `NOTICE`).
