"""mu2efastsim.xcom_jax: hep-simkernels' hepsimkernels.xcom_jax (moved from beamfastsim; this name keeps Mu2e code on the core
package, which installs the MU2EFS settings prefix and the Mu2e materials before the kernels load)."""
import sys

import hepsimkernels.xcom_jax as _module
sys.modules[__name__] = _module
