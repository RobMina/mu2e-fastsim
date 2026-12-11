"""crvfastsim.tier1b_csr_jax: hep-simkernels' hepsimkernels.device.csr (the code moved there; this name stays for every
existing import): complete donor histories expanded in fixed device blocks, without per-history caps."""
import sys

import hepsimkernels.device.csr as _module
sys.modules[__name__] = _module
