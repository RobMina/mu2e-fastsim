"""Opt-in G4MuBetheBlochModel corrections to the muon ionisation loss in the Mu2e muon chains (off by default).

Geant4 11.3.2's muIoni (G4MuBetheBlochModel above 0.2 MeV) adds the shell correction, the Barkas, Bloch and Mott terms
and Kokoulin's radiative correction to the Bethe loss (hep-simkernels mucorr, validated against G4EmCalculator in
hep-simkernels validation/g4mudedx). With ON (or MU2EFS_MUON_CORRECTIONS=1 in the environment) two chains apply them:

- the beam chain (TS and DS transport): muons only, each with its own charge. Pions keep the plain Bethe loss, since
  Geant4 uses G4BetheBlochModel for them.
- the CRV cosmic chain (air, absorbers, bars, delta rays; world slabs and range-out tables where the installed
  hep-simkernels supports them): charge-blind, the mean of mu+ and mu-, since its transport does not carry the
  charge. That leaves out the charge-odd Barkas and Mott terms, at most 0.12 % of the dE/dx in polystyrene and air
  above 10 MeV.

The TS device step takes the corrections from a per-material table on a log-momentum grid (table, corrected_dedx),
made once when the chain builds from the host float64 bracket: one gather and a linear interpolation per lane instead
of the full shell/Barkas/Bloch/Kokoulin evaluation in every step. The dE/dx that only sets step and slice sizes stays
plain. ON is read when a chain builds its kernels. Off (the
default), every chain makes the same calls as before this module existed.
"""
import inspect
import os
from typing import NamedTuple

import numpy as np

ON = os.environ.get("MU2EFS_MUON_CORRECTIONS", "0") == "1"


def flag():
    """corrections= for calls on a Material: True when ON, else False (the hep-simkernels default)."""
    return bool(ON)


def plan(mat):
    """corrections= for calls on one material's MatConsts: its plan when ON, else None (off)."""
    if not ON:
        return None
    from hepsimkernels import mucorr_jax   # JAX only when on (host-only installs import this module too)
    return mucorr_jax.plan(mat)


def stacked(mats):
    """The plans of mats on a material axis (mucorr_jax.stack) for per-lane materials when ON, else None (off)."""
    if not ON:
        return None
    from hepsimkernels import mucorr_jax
    return mucorr_jax.stack([mucorr_jax.plan(m) for m in mats])


def supports(fn, name="corrections"):
    """True when the hep-simkernels function fn takes the keyword name."""
    return name in inspect.signature(fn).parameters


def require(fn, what, name="corrections"):
    """Fail closed when ON and fn (a hep-simkernels function) cannot apply the corrections: raises NotImplementedError
    naming what, rather than leaving that part of the chain uncorrected."""
    if ON and not supports(fn, name):
        raise NotImplementedError(f"muon dE/dx corrections in {what} need a hep-simkernels whose "
                                  f"{fn.__module__}.{fn.__name__} takes {name}=; run with the corrections off")


def kw(value=True):
    """Keywords for a hep-simkernels call: {} when off or value is None / False (the call as before), else
    {"corrections": value} (True for a Material, a mucorr_jax plan for MatConsts)."""
    if not ON or value is None or value is False:
        return {}
    return {"corrections": value}


# Tabulated corrections for per-lane materials in a stepping loop (the TS device step). The bracket (corrections in
# units of the Bethe bracket, hep-simkernels mucorr.bracket) at a fixed delta cut is a smooth function of ln p for a
# given material and mass, so a uniform ln p grid with linear interpolation reproduces it closely at the cost of one
# gather per lane, where the analytic form unrolls every shell and Barkas term of the largest material.
# The grid is fine enough that the kinks of the bracket (the eta nodes of each shell term's interpolation table, the
# Barkas table) cost at most ~1e-5 of the dE/dx: a slope change of the bracket in ln p across one grid step (3e-4)
# moves the interpolated value by at most a quarter of step x change.
TABLE_P_MIN = 5.0       # MeV/c; below, the first node (muons stop at T = 0.2 MeV, p = 6.5 MeV/c)
TABLE_P_MAX = 1.0e5     # MeV/c; above, the last node
TABLE_NODES = 32768


class Table(NamedTuple):
    """Corrections of several materials on a uniform ln p grid: even[m, i] the charge-even part (shell, Bloch,
    Kokoulin), odd[m, i] the part per unit charge (Barkas, Mott), at p_i = exp(lnp0 + i * dlnp). NumPy float64."""
    lnp0: float
    dlnp: float
    even: np.ndarray
    odd: np.ndarray


def table(mats, mass, cut=1e9, p_min=TABLE_P_MIN, p_max=TABLE_P_MAX, nodes=TABLE_NODES):
    """The Table of mats (in material-index order) for particles of mass [MeV] at the delta cut cut [MeV] when ON,
    else None (off). Host float64, from hepsimkernels.mucorr.bracket."""
    if not ON:
        return None
    from hepsimkernels import mucorr
    lnp = np.linspace(np.log(p_min), np.log(p_max), nodes)
    p = np.exp(lnp)
    even, odd = [], []
    for m in mats:
        pl = mucorr.plan(m)
        e = mucorr.bracket(pl, p, cut, None, mass)
        even.append(e)
        odd.append(mucorr.bracket(pl, p, cut, 1.0, mass) - e)
    return Table(float(lnp[0]), float(lnp[1] - lnp[0]), np.array(even), np.array(odd))


def table_bracket(tab, idx, p, charge, even=None, odd=None):
    """The bracket of each lane (material index idx, |p| [MeV/c], charge in units of e) by linear interpolation in
    ln p, in the dtype of p. even, odd: tab.even and tab.odd already on the device in that dtype (else made here)."""
    import jax.numpy as jnp
    dt = p.dtype
    even = jnp.asarray(tab.even, dt) if even is None else even
    odd = jnp.asarray(tab.odd, dt) if odd is None else odd
    n = tab.even.shape[1]
    u = jnp.clip((jnp.log(jnp.maximum(p, TABLE_P_MIN)) - tab.lnp0) / tab.dlnp, 0.0, n - 1.0)
    j = jnp.minimum(jnp.floor(u).astype(jnp.int32), n - 2)
    f = u - j.astype(dt)
    e0, o0 = even[idx, j], odd[idx, j]
    return e0 + f * (even[idx, j + 1] - e0) + jnp.asarray(charge, dt) * (o0 + f * (odd[idx, j + 1] - o0))


def corrected_dedx(plain, c, p, mass, tab, idx, charge, even=None, odd=None):
    """The corrected restricted dE/dx from the plain one of the same lanes (eloss_jax._dedx(c, p, tcut, mass) at the
    cut tab was made for): plain + 2 pi mc^2 r_e^2 n_e / beta^2 x bracket, clipped at zero, as eloss_jax._dedx with
    corrections adds the bracket inside its clip. Lanes whose plain Bethe bracket is not positive (plain = 0, below the
    Bethe model's range) stay at zero."""
    import jax.numpy as jnp
    from hepsimkernels import eloss_jax as EJ
    _, beta2, _, _, _ = EJ.kinematics(p, mass)
    add = EJ.TWOPI_MC2_RCL2 * c.ne / beta2 * table_bracket(tab, idx, p, charge, even, odd)
    return jnp.where(plain > 0, jnp.maximum(plain + add, 0.0), 0.0)
