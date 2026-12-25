"""Execution twin of mu2efastsim.eloss_jax for opt-in device transport: hep-simkernels' round-batched Urban sampler.

hepsimkernels.eloss_jax.sample_loss_rounds has the same Urban/Gauss/Gamma physics, split(key, 9) layout, fold_in round
streams, K=32 Poisson cap and ten-round Gamma fallback as eloss_jax.sample_loss; only the scheduling changes (random
rounds batched, the PMF/CDF recurrence unrolled, Gamma rounds in parallel, a scalar condition skipping the Gamma work).
The ion sum is a parallel reduction, so results are paired with core to rtol 2e-12, atol 2e-13 MeV in float64, not
bit for bit; bitwise replay within this implementation holds. The code moved to the library; this module keeps the
names its callers use and computes in the device float (MU2EFS_DEVICE_FLOAT), as before.
"""
import jax.numpy as jnp

from hepsimkernels import eloss_jax as _lib
from mu2efastsim import eloss_jax as ej
from mu2efastsim.eloss import MMU
from mu2efastsim import precision as dprec

MatConsts = ej.MatConsts
consts = ej.consts
stack_consts = ej.stack_consts
kinematics = ej.kinematics
dedx_restricted = ej.dedx_restricted
K_POISSON = ej.K_POISSON
GAMMA_ROUNDS = ej.GAMMA_ROUNDS
_round_keys = _lib._round_keys
_gamma_parallel = _lib._gamma_parallel
_poisson_cdfs = _lib._poisson_cdfs
_poisson_ion = _lib._poisson_ion


def sample_loss(key, mat, p, length, tcut, mass=MMU, K=K_POISSON, mean=None, corrections=False, charge=None):
    """Sampled restricted energy loss [MeV] over `length` [mm] (arrays broadcast to p's shape), G4 Urban model, in
    the device float. key: jax.random key; mat: Material or MatConsts. jit-able (close over a Material, or pass
    MatConsts as arrays). mean: optional mean loss [MeV] replacing dE/dx(p) * length (the fluctuation width still uses
    p, length, tcut). corrections, charge: the muon dE/dx corrections of the mean (eloss_jax.sample_loss_rounds;
    True with a Material, a mucorr_jax plan with MatConsts)."""
    if corrections is False or corrections is None:
        return _lib.sample_loss_rounds(key, mat, jnp.asarray(p, dprec.FLOAT), length, tcut, mass, K=K, mean=mean)
    return _lib.sample_loss_rounds(key, mat, jnp.asarray(p, dprec.FLOAT), length, tcut, mass, K=K, mean=mean,
                                   corrections=corrections, charge=charge)
