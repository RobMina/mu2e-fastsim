"""Device pieces of the weighting schemes (cosmicfastsim.weights), for the stage-C transport's lane loop: an alias
of hepsimkernels.variance_reduction_jax (draw, copy_rule, split_samples, Reservoir / reservoir_update /
reservoir_emit / reservoir_flush, stripped_weights)."""
import sys

from hepsimkernels import variance_reduction_jax as _VJ

sys.modules[__name__] = _VJ
