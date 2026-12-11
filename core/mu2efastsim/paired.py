"""mu2efastsim.paired: hep-simbench's hepsimbench.paired (paired fast-vs-stock statistics: ratio of sums with
event- or shard-clustered errors, paired histograms, jackknife, bootstrap; the code lives there, this name is the
core re-export the detector and workflow packages import)."""
import sys

import hepsimbench.paired as _module

sys.modules[__name__] = _module
