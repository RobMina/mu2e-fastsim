"""mu2efastsim.match: hep-simbench's hepsimbench.match (joins on multi-column integer keys, KS; the code moved there;
this name stays for every existing import)."""
import sys

import hepsimbench.match as _module

sys.modules[__name__] = _module
