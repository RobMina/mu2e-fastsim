"""mu2efastsim.decays_jax: hep-simkernels' hepsimkernels.decays_jax (decay kinematics; moved there from beamfastsim, imported
under this name so the MU2EFS_ settings are installed first)."""
import sys

import hepsimkernels.decays_jax as _module
sys.modules[__name__] = _module
