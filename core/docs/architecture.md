# Core: architecture

`mu2e-fastsim-core` (package `mu2efastsim`) holds everything the detector stages share: the physics primitives, the
passive world, table I/O and statistics, the CRY generator backends, the compute-endpoint adapters and the Mu2eBO kit,
and the test tooling of every package. The detector stages import it; they never copy it.

```
                 ┌──────────────── mu2efastsim (this repository) ────────────────┐
 physics         │ eloss (G4 MuBetheBloch, Urban fluctuations, Birks, deltas)     │
                 │ eloss_jax (JAX twin)   materials   transport (MSC, slab loss)  │
 world           │ world (GDML -> convex pieces)   crossings (ray-box, NumPy/JAX) │
 data            │ tables (dumper layout, (run, subrun, event) keys)  match  stats │
 generators      │ cry_native (CRY 1.7 C++ via ctypes)  cry_device (JAX)  cosmic_cry│
 compute         │ endpoints: slurm_ssh, eaf, kit (fastsimkit), parameters, ...    │
 site, tests     │ site (environment-only paths)  inputs (manifest check/fetch)   │
                 │ testing (pytest hooks, site-path checker)  testselect          │
                 └────────────────────────────────────────────────────────────────┘
        ▲                         ▲                          ▲
   crv (stage 1)            tracker (stage 2)          beam (umbrella beam/)
```

## Component-local interaction replay (opt-in)

`component_response` provides an experimental detector-independent entrance/interaction/exit interface:
proper rigid frames, complete correlated local trials, receiving-volume mapping and identity-preserving first-exit
handoff. Its small box navigator is explicitly field-free vacuum-only; material/field navigation remains with callers.
No trained bank or production chain uses it yet. See [component-response.md](component-response.md) for support limits,
record semantics and the staged path from synthetic tests to geometry-variation validation.

## Who owns what

| Area | Modules | Used by |
|---|---|---|
| energy loss and scattering | `eloss`, `eloss_jax`, `materials`, `transport` | CRV and tracker transport, beam (`eloss_jax`) |
| world and crossings | `world`, `worldcensus`, `crossings` | CRV and tracker stage-C transport |
| detector-independent geometry kernels | `geometry/` (`annulus_jax`, explicitly imported JAX backend) | finite-material transport callers; detector navigation remains stage-owned |
| tables and comparisons | `tables`, `match`, `stats`, `plots` | every fast-vs-stock comparison |
| CRY cosmic generator | `cry_native`, `cry_device`, `cosmic_cry`, `cry_tables`, `cry_validate`, `cry_receipts` | CRV `runchain --gen native|device` (opt-in) |
| public files over HTTP | `cvmfsget` (Mu2e wrapper of `hependpoints.cvmfs`) | geometry and conditions on hosts without a CVMFS mount |
| endpoints and the kit | `endpoints/` (`slurm_ssh`, `eaf`, `submission`, `artifacts`, `snapshots`, `staging`: Mu2e configuration (`mu2e_config`) of the hep-endpoints adapters; `kit`, `capabilities`, `parameters`, `plugins`, `geometry`: the Mu2e tasks on the hep-endpoints kit base; `chainpoint`) and the job scripts `uva/`, `aurora/`, `iri/`, `eaf/` | Mu2eBO (`fastsimkit`), the throughput campaigns; kit host only (needs hep-endpoints) |
| site configuration | `site`, `inputs` | every command that needs a path, host or account |
| tests | `testing`, `testselect`, `ci/` | the test suites and CI of every package |

Some CRV-specific kit task code still lives in `endpoints/`; it is being moved to the CRV repository.

A kit task can come from a package outside this repository: `endpoints/plugins.py` finds task plugins through the
entry-point group `mu2efastsim.kit_tasks` (`crv_design`: `crvdesign.kit.task` in mu2e-crv-design); `IN_TREE` lists plugins kept in this repository (none today).
A plugin registers its tasks and supplies their parameter schema, endpoint routes and conditional metrics, so the kit,
`parameters` and `capabilities` hold no task-specific code for it; an entry point replaces the in-tree plugin of the
same task.

## Design rules

- NumPy is the reference implementation; JAX twins are opt-in and validated statistically against it (same law,
  not the same random stream). Device precision is float64.
- No site, user or storage path in the code: `mu2efastsim.site` reads the environment and raises `SiteConfigError`
  naming a missing variable; `testing.check_site_paths` keeps the repository clean.
- Inputs are Mu2e-internal and never committed; `inputs` verifies a release against a checksum manifest.
- One Mu2eBO point = one job; tasks that read Fermilab-resident inputs in place run only on EAF, other tasks stream
  them into node memory and delete them at exit, and the kit refuses results without the deletion record.

## Geometry and transport contracts

`geometry/` owns detector-independent kernels; importing its namespace does not
load JAX. Detector stages own layout parameters, frame transforms, identity and
vacuum/material handoffs. The restricted `geometry.annulus_jax` solver supports
straight and axial-field annular queries, not arbitrary-field navigation.
Unsupported/unresolved results are explicit failures (`supported=False`, NaN),
never clear paths (infinity); callers must resolve them before committing physics.

Both state-only `eslab_jax.lane_step` and `lane_step_photons` expose paired
keyword-only boundary/safety callbacks on the same transport path. The state-only
specialization does not construct photon records; absent hooks preserve slab
behavior and RNG semantics. Hooks and recording choices specialize JAX tracing;
callbacks must be deterministic and cover the complete material volume on every
actual leg. `electron_slab` remains unchanged. See [geometry-kernels.md](geometry-kernels.md)
and [photon-records.md](photon-records.md) for supported domains and contracts.
Component tests do not establish integrated detector or Geant4 physics agreement.
