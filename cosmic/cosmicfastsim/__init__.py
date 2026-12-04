"""cosmicfastsim -- the cosmic-induced fake conversion-electron background in the full Mu2e detector, on the device.

    split        the upstream cosmic split (Production CosmicSplit, Offline Mu2eG4ProcessCopier, FamilySplitSource)
    weights      weighted muon secondaries: the analog, split (W1) and forced (W2) schemes and their families (NumPy)
    weights_jax  the device pieces of the schemes for the transport's lanes
    approximations  the workflow's approximations and their switches

Importing it imports mu2efastsim first, so the kernels read the MU2EFS_ settings and the Mu2e materials.
"""
import mu2efastsim as _mu2efastsim  # noqa: F401
