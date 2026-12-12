"""mu2efastsim.worldcensus: hep-simkernels' hepsimkernels.worldcensus (the code moved there; this name stays for every
existing import and ``python3 -m mu2efastsim.worldcensus GDML``)."""
import sys

import hepsimkernels.worldcensus as _module

if __name__ == "__main__":
    import runpy
    runpy.run_module("hepsimkernels.worldcensus", run_name="__main__", alter_sys=True)
    raise SystemExit(0)
sys.modules[__name__] = _module
