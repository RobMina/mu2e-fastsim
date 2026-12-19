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

The dE/dx that only sets step and slice sizes stays plain. ON is read when a chain builds its kernels. Off (the
default), every chain makes the same calls as before this module existed.
"""
import inspect
import os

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
