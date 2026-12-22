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

The TS device step and the DS foil/IPA layers take the corrections from a per-material table on a log-momentum grid
(table, corrected_dedx; the DS one at its delta cut), made once when the chain builds from the host float64 bracket:
one gather and a linear interpolation per lane instead of the full shell/Barkas/Bloch/Kokoulin evaluation in every
step. The dE/dx that only sets step and slice sizes stays
plain. ON is read when a chain builds its kernels. Off (the
default), every chain makes the same calls as before this module existed.
"""
import inspect
import os
from typing import NamedTuple

import numpy as np

ON = os.environ.get("MU2EFS_MUON_CORRECTIONS", "0") == "1"


def flag():
    """corrections= for calls on a Material: True when ON, else False. Pass it explicitly to hep-simkernels'
    step_transport and StepTransport, whose own default is on (transport.CORRECTIONS)."""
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
# units of the Bethe bracket, hep-simkernels mucorr.bracket) at a fixed delta cut is a function of ln p for a given
# material and mass, continuous except where Kokoulin's radiative term switches on (kinetic energy RAD_LIMIT_T, as
# Geant4), so a uniform ln p grid with that threshold on a node and linear interpolation reproduces it closely at the
# cost of a few gathers per lane, where the analytic form unrolls every shell and Barkas term of the largest material.
# The grid is fine enough that the kinks of the bracket (the eta nodes of each shell term's interpolation table, the
# Barkas table) cost at most ~1e-5 of the dE/dx: a slope change of the bracket in ln p across one grid step (3e-4)
# moves the interpolated value by at most a quarter of step x change.
TABLE_P_MIN = 5.0       # MeV/c; below, the first node (muons stop at T = 0.2 MeV, p = 6.5 MeV/c)
TABLE_P_MAX = 1.0e5     # MeV/c; about the last node (the grid stretches to put the threshold on a node)
TABLE_NODES = 32768


class Table(NamedTuple):
    """Corrections of several materials on a uniform ln p grid p_i = exp(lnp0 + i * dlnp). Cell i (p_i to p_i+1) of
    material m interpolates the charge-even part (shell, Bloch, Kokoulin) from even_lo[m, i] to even_hi[m, i], its
    limits at the cell's two ends (they differ from the neighbouring cells' only at the Kokoulin threshold node), and
    the part per unit charge (Barkas, Mott; continuous) from odd[m, i] to odd[m, i + 1]. NumPy float64."""
    lnp0: float
    dlnp: float
    even_lo: np.ndarray
    even_hi: np.ndarray
    odd: np.ndarray


def table(mats, mass, cut=1e9, p_min=TABLE_P_MIN, p_max=TABLE_P_MAX, nodes=TABLE_NODES):
    """The Table of mats (in material-index order) for particles of mass [MeV] at the delta cut cut [MeV] when ON,
    else None (off). Host float64, from hepsimkernels.mucorr.bracket."""
    if not ON:
        return None
    from hepsimkernels import mucorr
    lnp0 = float(np.log(p_min))
    dlnp = (np.log(p_max) - lnp0) / (nodes - 1)
    p_th = float(np.sqrt(mucorr.RAD_LIMIT_T * (mucorr.RAD_LIMIT_T + 2 * mass)))   # Kokoulin's switch-on
    k = int(round((np.log(p_th) - lnp0) / dlnp))
    step = cut > mucorr.RAD_LIMIT_CUT and 0 < k < nodes - 1
    if step:
        dlnp = (np.log(p_th) - lnp0) / k
    p = np.exp(lnp0 + dlnp * np.arange(nodes))
    lo, hi, odd = [], [], []
    for m in mats:
        pl = mucorr.plan(m)
        e = mucorr.bracket(pl, p, cut, None, mass)
        odd.append(mucorr.bracket(pl, p, cut, 1.0, mass) - e)
        l, h = e[:-1].copy(), e[1:].copy()
        if step:   # node k is the threshold: the cell above starts from the limit from above, the cell below ends at it
            l[k] = mucorr.bracket(pl, np.array([p_th * (1 + 1e-9)]), cut, None, mass)[0]
            h[k - 1] = mucorr.bracket(pl, np.array([p_th * (1 - 1e-9)]), cut, None, mass)[0]
        lo.append(l)
        hi.append(h)
    return Table(lnp0, float(dlnp), np.array(lo), np.array(hi), np.array(odd))


def table_device(tab, dt):
    """(even_lo, even_hi, odd) of tab as device arrays of dtype dt."""
    import jax.numpy as jnp
    return tuple(jnp.asarray(a, dt) for a in (tab.even_lo, tab.even_hi, tab.odd))


def table_bracket(tab, idx, p, charge, dev=None):
    """The bracket of each lane (material index idx, |p| [MeV/c], charge in units of e) by linear interpolation in
    ln p, in the dtype of p. dev: table_device(tab, p.dtype), when already made."""
    import jax.numpy as jnp
    dt = p.dtype
    lo, hi, odd = table_device(tab, dt) if dev is None else dev
    n = tab.odd.shape[1]
    u = jnp.clip((jnp.log(jnp.maximum(p, TABLE_P_MIN)) - tab.lnp0) / tab.dlnp, 0.0, n - 1.0)
    j = jnp.minimum(jnp.floor(u).astype(jnp.int32), n - 2)
    f = u - j.astype(dt)
    e0, o0 = lo[idx, j], odd[idx, j]
    return e0 + f * (hi[idx, j] - e0) + jnp.asarray(charge, dt) * (o0 + f * (odd[idx, j + 1] - o0))


def corrected_dedx(plain, c, p, mass, tab, idx, charge, dev=None):
    """The corrected restricted dE/dx from the plain one of the same lanes (eloss_jax._dedx(c, p, tcut, mass) at the
    cut tab was made for): plain + 2 pi mc^2 r_e^2 n_e / beta^2 x bracket, clipped at zero, as eloss_jax._dedx with
    corrections adds the bracket inside its clip. Lanes whose plain Bethe bracket is not positive (plain = 0, below the
    Bethe model's range) stay at zero. dev: table_device(tab, p.dtype), when already made."""
    import jax.numpy as jnp
    from hepsimkernels import eloss_jax as EJ
    _, beta2, _, _, _ = EJ.kinematics(p, mass)
    add = EJ.TWOPI_MC2_RCL2 * c.ne / beta2 * table_bracket(tab, idx, p, charge, dev)
    return jnp.where(plain > 0, jnp.maximum(plain + add, 0.0), 0.0)
