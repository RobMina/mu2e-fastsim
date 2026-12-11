"""cosmicfastsim -- the cosmic-induced fake conversion-electron background in the full Mu2e detector, on the device.

    split        the upstream cosmic split (Production CosmicSplit, Offline Mu2eG4ProcessCopier, FamilySplitSource)
    weights      weighted muon secondaries: the analog, split (W1) and forced (W2) schemes and their families (NumPy;
                 the Mu2e layer of hepsimkernels.variance_reduction)
    weights_jax  the device pieces of the schemes for the transport's lanes (hepsimkernels.variance_reduction_jax)
    dsgeometry   the DS region from the GDML export: material and G4Region by position, path per volume
    stagec_jax   stage C on the device: muons from the stage-1 boundary through the DS region, weighted secondaries
    approximations  the workflow's approximations and their switches

Importing it imports mu2efastsim first, so the kernels read the MU2EFS_ settings and the Mu2e materials.
"""
import mu2efastsim as _mu2efastsim  # noqa: F401
