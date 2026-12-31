# g4mucap: Geant4 capture response for W11

Geant4 11.3.2 reference for the module pulse after a mu- nuclear capture in the stopper (`stopperfastsim.capture`).
mu- start at rest at stop points drawn from tagged stops; the physics list (default `ShieldingM`) decides bound decay
or nuclear capture; after a capture every product is transported (tracks killed after `tmax_ns`, neutrinos at birth)
and every energy deposit in the counter boxes is written with its time and the bar coordinate.

1. `python -m stopperfastsim capture-gun --plan P --name STACK --stops TAGGED.parquet --n G4_Al=N1 --n G4_POLYSTYRENE=N2 --seed S --task K --out-base BASE`
2. `run_g4.sbatch WORK stopper/g4/mucap G4_SIF BASE SEED` (builds `g4mucap` in WORK/build incrementally on every call; writes BASE.src, the source hash `capture-library` checks)
3. `python -m stopperfastsim capture-library --plan P --name STACK --runs BASE... --held BASE... --out lib.npz --summary lib.json`
4. `python -m stopperfastsim capture-rescore --pulses 'PULSES*.parquet' --stops TAGGED.parquet --library lib.npz --out-dir OUT --summary OUT.json`

The geometry is the stack's boxes in its own frame (axis-aligned; Geant4's y is the bar coordinate v), alone in air.
The library holds, per layer, the captures, those that lit a counter of the tag rule (raw deposit >= the threshold
within the rule's window, bars of `bar_width_mm`), and the pulse times after the capture.

**Stock CRV readout (P3 step C).** Instead of the energy cut, the module pulse can come from the stock Offline CRV
chain as ported in crvfastsim (photons from LookupTable_1045_1, SiPM charges, waveforms, reco pulses, coincidences;
the stopper's 1045 mm bars read out as one stock R3 module; `stopperfastsim.stockreadout`):

- Geant4: `run_g4.sbatch WORK stopper/g4/mucap G4_SIF BASE SEED ShieldingM 1` also writes BASE_steps.csv (full steps).
- `capture-library ... --energy stock --stock-readout LOOKUP_DIR [--stock-pulse pulse|coinc] [--offline-model M]`
  builds the library from the stock module pulse (first reco pulse, or first coincidence cluster) of those steps.
- `pulses ... --stock-readout LOOKUP_DIR` reads the decay electrons' counter steps out the same way: `pulse` and
  `pulse_delay_ns` are the stock reading, the energy-cut ones are kept as `ecut_pulse` and `ecut_pulse_delay_ns`.

LOOKUP_DIR holds LookupTable_1045_1 and photonMap.root (CRVConditions v6_0); the single-PE waveform templates are found
as crvfastsim finds them (`CRVFS_OFFLINE_ROOT`, `MU2E_SEARCH_PATH` or cvmfs).
