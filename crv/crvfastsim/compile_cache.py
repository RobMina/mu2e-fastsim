"""crvfastsim.compile_cache: hep-simkernels' hepsimkernels.device.compile_cache (the code moved there; this name stays
for every existing import): the opt-in JAX persistent compilation cache of the CRV chain drivers (runchain,
veto.primary_chain, --compile-cache DIR). Outputs are unchanged; only the first job of a campaign pays the compile."""
import sys

import hepsimkernels.device.compile_cache as _module
sys.modules[__name__] = _module
