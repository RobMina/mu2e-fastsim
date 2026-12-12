"""mu2efastsim.geometry.annulus_exit_jax: hep-simkernels' hepsimkernels.geometry.annulus_exit_jax (foil_exit moved there from
beamfastsim.flash_exit; this name stays for Mu2e code)."""
import sys

import hepsimkernels.geometry.annulus_exit_jax as _module
sys.modules[__name__] = _module
