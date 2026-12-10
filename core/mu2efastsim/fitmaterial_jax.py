"""mu2efastsim.fitmaterial_jax: hep-simkernels' hepsimkernels.fitmaterial_jax (the code moved there from trigger/device/kinkal.py; this name
imports it under the MU2EFS_ settings prefix)."""
import sys

import hepsimkernels.fitmaterial_jax as _module
sys.modules[__name__] = _module
