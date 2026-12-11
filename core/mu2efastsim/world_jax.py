"""mu2efastsim.world_jax: hep-simkernels' hepsimkernels.world_jax (generic device kernels live there; this name follows the other
re-exported modules)."""
import sys

import hepsimkernels.world_jax as _module
sys.modules[__name__] = _module
