"""mu2efastsim.decays: hep-simkernels' hepsimkernels.decays (decay kinematics; moved there from beamfastsim, imported
under this name so the MU2EFS_ settings are installed first)."""
import sys

import hepsimkernels.decays as _module
sys.modules[__name__] = _module
