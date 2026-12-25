"""Opt-in NumPy pion/muon physics; momenta MeV/c, masses MeV/c², lengths mm, times ns.

No transport driver or geometry lives here: use mu2efastsim.ehelix for magnetic
stepping and mu2efastsim.materials for material constants. The caller owns decay
ordering, charge/PDG bookkeeping, proper-time integration and finite-energy step
limits. No pion nuclear interactions, capture, radiative losses or spin tracking
are modelled. Mass-substituted core muon ionisation is only an approximation for
spin-zero pions (the spin-zero corrections are missing).
"""
import numpy as np

from mu2efastsim import decays, eloss, muon_corrections as MUC, transport

MPI = 139.57039
MMU = eloss.MMU
TAU_PI_NS = 26.033
TAU_MU_NS = 2196.9811
C_MM_NS = 299.792458
TK_STOP_MEV = 0.2
_TCUT_MEV = 1e9
_MASSES = {211: MPI, -211: MPI, 13: MMU, -13: MMU}
_LIFETIMES = {211: TAU_PI_NS, -211: TAU_PI_NS, 13: TAU_MU_NS, -13: TAU_MU_NS}

__all__ = ["MPI", "MMU", "TAU_PI_NS", "TAU_MU_NS", "C_MM_NS", "TK_STOP_MEV",
           "mass_mev", "lifetime_ns", "sample_proper_lifetime", "decay_pions", "material_step"]


def mass_mev(pdg):
    """Invariant masses for scalar/array PDG IDs of charged pions and muons; other species raise ValueError
    (hepsimkernels.decays.mass_mev on this module's table).

    PDG +211 is pi+, -211 pi-, +13 mu-, -13 mu+. Charge signs must not be
    inferred uniformly from sign(pdg); daughter IDs are the driver's job.
    """
    return decays.mass_mev(pdg, _MASSES)


def lifetime_ns(pdg):
    """Mean vacuum proper lifetimes [ns], same for both charges; shape follows pdg."""
    return decays.lifetime_ns(pdg, _LIFETIMES)


def sample_proper_lifetime(rng, pdg):
    """Independent exponential proper lifetimes [ns], shape follows scalar/array pdg
    (hepsimkernels.decays.sample_proper_lifetime).

    Draw once per particle and integrate d(proper time) = mass * ds / (p*c)
    along its flight. At fixed momentum, lab time = gamma * proper time and
    decay distance = (p/mass) * c * proper time. At rest, lab and proper time
    coincide; this sampler does not implement muon capture or decay daughters.
    """
    return decays.sample_proper_lifetime(rng, pdg, _LIFETIMES)


def decay_pions(rng, pvec):
    """Return (muon_pvec, neutrino_pvec), each (N, 3), from pi+- -> mu+- nu
    (hepsimkernels.decays.two_body_massless with MPI, MMU).

    Isotropic two-body emission in the pion rest frame with exact MPI/MMU and
    a massless neutrino; no muon polarisation is tracked. The Lorentz boost is
    nonsingular for a pion at rest. The driver maps +211 -> (-13, +14) and
    -211 -> (+13, -14); these are mu+/nu_mu and mu-/anti-nu_mu respectively.
    Input pvec is not modified; an empty batch is supported.
    """
    return decays.two_body_massless(rng, pvec, MPI, MMU)


def material_step(rng, mat, pvec, pdg, length_mm, thickness_x0_before=0):
    """One thin material step -> (pvec_after, fraction_travelled, stopped): hepsimkernels.transport.material_step with
    this module's masses (mass_mev(pdg)), TK_STOP_MEV and the 1e9 MeV delta cut.

    mat is a positive-density core Material; pvec has shape (N, 3). pdg,
    length_mm and accumulated thickness_x0_before are scalar or (N,). Outputs
    have shapes (N, 3), (N,), (N,); stopped is boolean. Inputs are not mutated.

    Core restricted dE/dx and Urban fluctuations use per-lane masses with a
    1e9 MeV delta cut (effectively unrestricted here). An unphysical sampled
    loss >= kinetic energy is replaced by the mean, as in core slab_loss.
    The loss rate is frozen at entry: the CALLER must limit expected loss to
    a small fraction (e.g. 5%) of kinetic energy and check step convergence.
    This is not a thick-slab/range integrator, especially near a Bragg peak.

    Tracks at/below 0.2 MeV stop immediately with fraction zero. A step that
    reaches this threshold stops at fraction (T - 0.2)/loss, linearly estimated
    with the frozen rate; remaining kinetic energy is discarded, not tracked.
    Stops return zero momentum. Zero-length moving tracks remain unchanged.

    Survivors get a normalized Gaussian transverse-direction kick using core
    cumulative Highland variance at ENTRY momentum (small-angle model, no
    displacement or Rutherford tails). Add length_mm * fraction / X0 to the
    thickness history externally; X0 = eloss.radiation_length_mm(mat). These
    approximations do not describe pion nuclear interactions or capture.
    Muons (|pdg| 13) take the G4MuBetheBlochModel corrections with their charge (muon_corrections.ON); pions keep
    the plain Bethe loss.
    """
    if not MUC.flag():
        return transport.material_step(rng, mat, pvec, mass_mev(pdg), length_mm, thickness_x0_before,
                                       tk_stop=TK_STOP_MEV, tcut=_TCUT_MEV)
    pdg = np.asarray(pdg)
    return transport.material_step(rng, mat, pvec, mass_mev(pdg), length_mm, thickness_x0_before,
                                   tk_stop=TK_STOP_MEV, tcut=_TCUT_MEV, corrections=np.abs(pdg) == 13,
                                   charge=-np.sign(pdg).astype(float))
