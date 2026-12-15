# mu2e-fastsim container (R4)

Two variants of one Apptainer definition (`VARIANT=gpu|cpu container/build.sh`): Python 3.13, JAX 0.11.2 (the same
JAX as the Polaris venv); `gpu` with the pip CUDA 12 wheels minus the ones no kernel loads (NCCL, NVSHMEM: `TRIM`,
override with `TRIM=""`; cuDNN and cuFFT stay, the JAX CUDA plugin will not start without them), `cpu` without CUDA (FermiGrid,
local, CI, CPU endpoints); the CI test environment at its pins (`core/ci/requirements.txt`: NumPy, SciPy, pandas,
awkward, uproot, Matplotlib, pyarrow, PyYAML, pytest, hep-endpoints) and git, so every test suite runs in the image;
the three packages installed from git-tracked sources, and the public Offline files the code reads
(`singlePEWaveform_v3.txt`, `crv_counters_extracted_v04.txt`, Offline v13_39_00; the default template
`singlePEWaveform_v4.txt`, Offline v13_52_00, SimJob MDC2025bj) under `/opt/offline_data`
(`MU2E_SEARCH_PATH`), and the public CRY 1.7 sea-level table `cosmics_0.data` that device CRY reads (`runchain --jax`
without gen tables) under `/opt/cry/data`, with the CRY licence and the additional LLNL/DOE notice under
`/opt/cry/share/licenses` (`fetch_cry_data.sh`: the source archive, the table and the notice are SHA256-pinned; nothing
is compiled; 3.3 MB). No CVMFS. No Mu2e-internal data: inputs and outputs are bind-mounted at run time.

```bash
container/build.sh /path/to/mu2efastsim.sif          # on a machine with apptainer + user namespaces (Mu2e GPVM)
apptainer exec --cleanenv mu2efastsim.sif python -m pytest -q /opt/mu2e-fastsim/crv/tests
apptainer exec --nv mu2efastsim.sif crvfastsim reco-bench synthetic --stage chain --max-events 200000   # GPU node
```

- `build.sh` exports the repository with `git archive` at the checked-out commit (recorded in
  `/opt/mu2e-fastsim/VERSION`), so nothing untracked (site.env, work areas, build outputs, data) can enter the image.
- `fetch_offline_data.sh <dest>` is also usable on its own on a site without CVMFS.
- Polaris compute nodes: `module use /soft/spack/base/0.8.1/install/modulefiles/Core; module load apptainer`
  (1.3.2; the 1.4.1 module under spack-pe-base 0.10.x does not put apptainer on PATH). `core/iri/scripts/sif_check.sh`
  builds the variants on the node (~2 min each, fakeroot works), times a cold start and runs the GPU tests and the
  chain bench inside each image.
- Size: the untrimmed GPU image is 3.5 GB (5.6 GB unpacked, 4.8 GB of it CUDA wheels; cuDNN alone 1.2 GB). R4 asks for
  "the fast-sim image + < 0.5 GB": the reco adds ~1 MB of code and data to the shared JAX/CUDA stack.

`build.sh` caps `mksquashfs` (the step that packs the `.sif`) at `SQUASHFS_MEM` (default 4G) and
`SQUASHFS_PROCS` (default the job's CPUs). Its own defaults follow the node's RAM and CPU count, not the job's: on a
376 GB UVA node it sized its caches at ~96 GB and was killed inside a 32 GB job.

## Refreshing the pins without a full build

Jobs that run a code snapshot from `PYTHONPATH` import the experiment-neutral packages (hep-simkernels, hep-simlib,
hep-simbench, scint-fibre-fastsim, cryjax, hep-endpoints) from the image, so the image goes stale when
`core/ci/requirements.txt` moves those pins, not when the repository code moves. `refresh_pins.sh` rebuilds only that
layer on top of an existing image (`pins-overlay.def`): the repository snapshot and the git-pinned packages are replaced
and reinstalled without dependencies; Python, JAX and the CUDA wheels, the third-party packages and the data stay the
base's. No CUDA wheel download, so the time is mostly the squashfs repack.

```bash
container/refresh_pins.sh /path/to/mu2efastsim.sif /path/to/mu2efastsim-<commit>.sif   # new image; base untouched
```

- It refuses (exit 3) when the third-party lines of `core/ci/requirements.txt` differ from the base image's, and the
  build fails when a new pin needs a dependency the base lacks (`pip check`, ignoring the wheels `build.sh` trims): run
  `build.sh` in both cases.
- `%test` checks every installed git-pinned package against its pin; `/opt/mu2e-fastsim/VERSION` names the commit, the
  base image's commit and the variant.
- Build one image per variant: the overlay keeps its base's variant (a CPU base gives a CPU image).
