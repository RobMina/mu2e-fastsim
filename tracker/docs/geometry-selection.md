# Geometry selection: extracted v04 and v06

`trkfastsim.geometry.GEOMETRIES` names the extracted geometries the fast chain can simulate. Each entry pins its GDML
export (under `$M2FS_DATA`), the Offline geometry file it was dumped from, and the DetectorSystem origin of that file,
`(-mu2e.solenoidOffset, 0, mu2e.detectorSystemZ0)` (`geometry.detector_origin`; the tests read the public Offline file
and check the pinned value against it).

| name | Offline geometry | GDML | DetectorSystem origin [mm] |
|---|---|---|---|
| `extracted_v04` (default) | `geom_common_extracted_v04.txt` | `crv_fastsim/geometry/mu2e_extracted_v04.gdml` | (-3904, 0, 24171) |
| `extracted_v06` | `geom_common_extracted_v06.txt` (includes v04) | `crv_fastsim/geometry/mu2e_extracted_v06.gdml` | (-3904, 0, 22935) |

v06 is the v04 KPP setup with the detector train at its combined-run position: the tracker, and with it the
DetectorSystem, 1236 mm upstream; the calorimeter and the MBS moved; the fake DS3 volume extended. The CRV is v04's. In
the detector frame the straws are where they were in v04 (`tracker.z0 = mu2e.detectorSystemZ0` in both), so the
digitiser straw table is the same; in the Mu2e frame the tracker moves relative to the CRV, the hall and the cosmic
primaries.

## Simulation geometry

`StrawGeometry.origin` is the DetectorSystem origin of the geometry the straws came from. `geometry.from_gdml` sets it
from the GDML file name (a registered export), or from an explicit `origin=` (a name or three coordinates); an
unregistered file keeps the v04 origin, as before. Every step the fast chain writes is in that origin's detector frame
(NumPy and JAX step generators, the library paste, the field-on transport, the digitiser straw table).

    python3 -m trkfastsim steps GEN.root --geometry extracted_v06 --outdir DIR      # GDML and origin of v06
    python3 -m trkfastsim steps GEN.root --gdml /path/mu2e_extracted_v06.gdml ...   # the same, by file name

`--geometry` is on every subcommand that reads the GDML (`steps`, `v0check`, `buildlib`, the validation checks,
`digi-cond`). Given with `--gdml`, the file must be that geometry's export (its name), since the origin follows the name.

## Reconstruction geometry

The stock digitisation, reco and ntuple jobs that read the fast tables take their geometry from their fcl
(`services.GeometryService.inputFile`; extracted v04 in `art/TrkFastSim/fcl`). `art/TrkFastSim/fcl/geom_reco_<name>.fcl`
sets another one; `art/run_patha.sh` and `grid/grid_tv2.sh` append it with `RECO_GEOMETRY=<name>`. So a v06 simulation
can be reconstructed with v04 (the fastsim counterpart of the stock "MDC2025bb reconstructed with v04" move) and the
other way round, independently of `steps --geometry`. The fast digitiser takes the geometry of its conditions file
(`digi-cond --geometry`).

## Exporting the v06 GDML

The v06 export uses the recipe of the v04 one (`crv/geometry/fcl/dump_geometry.fcl`: the stock `ExtractedCRY.fcl`
world, wide world margins, CRV bar printout) with the geometry of Offline's `Mu2eG4/fcl/gdmldump_extracted_v06.fcl`. The
exports differ by the geometry file and by the Offline release that writes them: v04 comes from MDC2025ay (v13_39_00),
and v06 needs an Offline that has the v06 file (v13_43_00 or later, SimJob MDC2025bb):

    SIMJOB=MDC2025bb crv/geometry/dump_all.sh extracted_v06     # -> $CRVFS_DATA/geometry/mu2e_extracted_v06.gdml

Copy (or link) it to `$M2FS_DATA/crv_fastsim/geometry/` next to the v04 export. T-V0 on it (`v0check --geometry
extracted_v06` against v06 stock steps) also checks that the GDML tracker centre (`StrawGeometry.tracker_centre`, the
mean plane centre) is the pinned origin.

## Not covered

- The tracker alignment tables (`TrkAlign*Sim` vs reco) are separate inputs (`geometry.apply_alignment`, digitiser
  `--align`); this page is about the nominal geometry.
- The kit task (`tracker_point`) and the endpoint scenarios stay on `extracted_v04`.
