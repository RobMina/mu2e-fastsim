"""mu2efastsim.transport_jax: hep-simkernels' hepsimkernels.transport_jax (generic device kernels live there; this name follows the other
re-exported modules)."""
import sys

import hepsimkernels.transport_jax as _module
sys.modules[__name__] = _module
