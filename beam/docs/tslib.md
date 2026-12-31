# TS transfer library: the W1 CPU default

`beamfastsim.tslib` replaces the TS stage of the W1 chain (TS entrance to the DS entrance plane) with one draw from a
transfer library of the condensed transport's own training transports. It is the default TS stage on a CPU device
(approximation `ts_transport_library=platform`), with the 10 mm DS step (`ds_step=platform`). On a GPU the TS stage
stays transported. See the module docstring for the keys, cells and transfers, and `docs/approximations.md` for the
levels.

## The shipped library

| | |
|---|---|
| name, version | `beam.tslib-ts`, 1 (release asset under the tag `lib-beam.tslib-ts-v1`) |
| registry | `beamfastsim/data/tslib_registry.json`: file, sha256, content hash, URL |
| donors | 20,000,000: 8 records files of 2,500,000 jittered starts each (frac 0.2), 4 from each of the two development lineage sets, transported by the fast TS in float64 with the default TS `Settings` |
| build | `p_weight` 2, `p_tail` 1e-4, 16 log-spaced \|p\| bins, NF 4 fine bins, candidate window 1024, stored in float32 |
| size | 1.27 GB; downloaded on first use into `$MU2EFS_TSLIB_CACHE`, else `$MU2EFS_LIBRARY_CACHE`, else `~/.cache/mu2efastsim/libraries/tslib`, and checked by sha256 and content hash on every load |
| identity | the TS GDML, field maps and TS `Settings` (`tslib.ts_identity`), also in the registry entry, so a run with another TS identity never downloads it |

`TSLIB_PATH` names another library file (a development library) in place of the shipped one, for the default level
and for `ts_transport_library=library`. The tsdevice CLI records the library's content hash in its output `meta`.

At the default level, the tsdevice CLI transports the TS instead, and records why, when the library cannot serve the
run: another TS identity (geometry, field, TS settings), inputs outside its domain (species, |p| > 0, the training
entrance plane), or no library file (no network, no cache). Level `library` refuses such a run instead. The
production-target design points (`ptgt_point`, the kit's PTGT tasks) pin the transported TS, so CPU and GPU points
stay comparable. With the library TS on a CPU, the DS step is 10 mm unless the target has a foil gap below 10 mm
(`transport.b3_ds_step`). On a CPU the `fast` preset transports the TS (its TS levels are not the library's
training settings), so the default is the faster CPU configuration.

## Fidelity

The reference is the transported TS with the same DS stage (exact chain), not stock Geant4. The test inputs were
25,334 held-out TS entrances, disjoint from the training lineages, each run with 8 seeds in each arm. Criteria were
declared before the held-out read:

- **Counts** of DS-entering muons, stops and mu- stops: Poisson agreement, |L - E| <= 2 sqrt(L + E).
- **DS-entrance shapes** of entering muons in p, pT, t, x and y, and the stopping-foil profile: two-sample chi2 in 20
  pooled-quantile bins, p >= 0.01.
- **Stop-time quantiles** within 2 sigma.

| | float32 | float64 |
|---|---|---|
| counts, foil profile, stop-time quantiles | pass | pass |
| DS-entrance p, pT, t, x | pass | pass |
| DS-entrance y, declared test (p >= 0.01) | pass (p 0.067) | **fail (p 0.0069)** |
| DS-entrance y, input-level bootstrap (below) | pass (p 0.36) | pass (p 0.12) |

### Known systematic: DS-entrance y

The DS-entrance y of entering muons is low by 1.3-1.7 mm on average, against a 48 mm spread of y. The shift sits in
the lowest-|p| fifth of the entering muons, at about 3 mm. It is not a tail or an edge effect, and it does not come
from the donor level. The training transports agree with exact transports of the same starts (a paired check:
y difference 0.3 +- 0.4 mm), so the shift arises in the donor draw, the transfer of a donor's outcome to the query. That is still under
investigation. Use the transported TS (`--approx ts_transport_library=transport`) where a millimetre in the
DS-entrance y matters.

### Disclosed change to the shape test (after the declared test failed)

The declared two-sample chi2 treats the 8 seeds of each input as independent samples. They are not: every seed
reuses the same 25,334 inputs, so the bins are correlated across seeds. On the exact chain, the bin-count variance is
about 1.4 times the Poisson variance in x and y. The declared test therefore overstates the significance.

After the float64 y test failed, the test was recalibrated. The corrected statistic is sum d^2 / var_boot over the
same bins. Its variance var_boot comes from an input-level (cluster) bootstrap: inputs are resampled with
replacement, all seeds of an input together, paired across the two arms. Two exact-chain halves pass both the
declared and the bootstrap test. Because the recalibration came after the read, the library's status in the
project vocabulary (`core/docs/libraries.md`, section 6) is **tested, not closed**. It is not statistically
equivalent.

p-values of the DS-entrance shapes, library against the transported TS:

| observable | float32, declared | float32, bootstrap | float64, declared | float64, bootstrap |
|---|---|---|---|---|
| p | 0.335 | 0.45 | 0.230 | 0.35 |
| pT | 0.0133 | 0.090 | 0.092 | 0.34 |
| t | 0.489 | 0.50 | 0.632 | 0.72 |
| x | 0.437 | 0.81 | 0.025 | 0.23 |
| y | 0.067 | 0.36 | **0.0069** | 0.12 |

## Speed

On one CPU core, the W1 chain (TS entrance to stops) runs 292x (float32) and 275x (float64) faster than stock Geant4
at the same boundary with this default.
On a GPU the default stays the transported TS.
