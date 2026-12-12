"""Bounded, device-resident bremsstrahlung source records for a slab crossing: hep-simkernels'
hepsimkernels.photon_source_jax (slab_source, validate_complete; the code moved there, this name stays for every
existing import).

This source diagnostic transports only the supplied charged primaries. It does not
transport photons, delta rays or annihilation photons, attenuate the source, or
implement target-region geometry. Records are births, never an exit photon flux.
The explicit capacity and transport-cap flags must be checked before using records.
"""
from mu2efastsim.photon_source_jax import slab_source, validate_complete  # noqa: F401  (hepsimkernels.photon_source_jax)
