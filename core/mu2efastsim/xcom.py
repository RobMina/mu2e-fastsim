"""mu2efastsim.xcom: hep-simkernels' hepsimkernels.xcom (moved from beamfastsim; this name keeps Mu2e code on the core
package, which installs the MU2EFS settings prefix and the Mu2e materials before the kernels load)."""
import sys

import hepsimkernels.xcom as _module
sys.modules[__name__] = _module
