"""mu2efastsim.fitmaterial: hep-simkernels' hepsimkernels.fitmaterial (the code moved there from trigger/device/kinkal.py; this name
imports it under the MU2EFS_ settings prefix)."""
import sys

import hepsimkernels.fitmaterial as _module
sys.modules[__name__] = _module
