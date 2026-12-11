"""Weighted muon secondaries of the cosmic fake-CE chain: the reference (NumPy, float64, one muon at a time).

The schemes live in hepsimkernels.variance_reduction (with every choice an argument); this module is their Mu2e
layer: the upstream cosmic split's regions and copies, cut, decay window and family stride (cosmicfastsim.split) as
defaults of `run_muon`, `families` and `stage1_copies`, and the library's names re-exported for the chain.

A muon is carried along a path of straight segments (material, G4Region, length); its hard interactions above the
secondary cut (muIoni deltas, muBrems photons, muPairProd pairs; hepsimkernels.musecondaries, Geant4 11.3.2) and its
decay in flight make the secondaries the chain transports further. Three schemes give the same expectation of every
quantity carried by the secondaries; they differ in variance and in how many family events they write:

* ``analog``: every interaction made once, at weight 1; decays analog.
* ``split`` (W1, upstream's Mu2eG4ProcessCopier and FamilySplitSource): an interaction in a G4Region with copies N is
  sampled N times; each secondary is kept at 1/N, except one above the region's maxEnergy, kept only from the last
  sample at weight 1; the muon continues with the last sample. Decays follow the two upstream streams: ``main`` drops
  the events whose muon decays in flight before the window; ``mudif`` forces the decay within the window (stream
  weight 1 - exp(-window / tau)) and copies it N_decay times (same maxEnergy rule).
* ``forced`` (W2): in each crossing of a forced region, one interaction per process is forced at weight
  Lambda = integral of the rate along the crossing (the expected number of interactions), at a point drawn from the
  rate along it (weighted reservoir over the steps, uniform within the step); the analog interactions there still
  change the muon (their loss and direction) but their secondaries are dropped. Decays as in ``split`` (the stream
  rules, with ``decay_copies`` copies).

Every copied (split) or forced secondary starts a family: itself and its descendants, written with the rest of the
event at the secondary's weight; the stripped event is written at 1 - the sum of the event's family weights
(FamilySplitSource; two families never share an event). `families` builds that table.

The muon's continuous loss is the restricted ionisation below the cut (hepsimkernels.eloss) plus the mean radiative
loss below the cut (brems and pairs); with ``fluct`` the ionisation part is fluctuated (Urban). Photonuclear
interactions (`photonuclear`): ``library`` (default, as stock: G4MuonNuclearProcess) makes them discrete at Geant4's
rate (hepsimkernels.munuclear), the muon losing eps, with their e+-/gamma above the cut from the Geant4 library, at
weight 1 in every scheme (upstream's copier splits only muIoni, muBrems, muPairProd and Decay); ``mean_loss`` adds
the whole photonuclear loss to the continuous loss and makes no secondaries. `pair_xs` picks the muPairProd rate:
Geant4's lambda table (``table``, default, as stock) or the model's cross section (``model``). The muon's direction is not deflected (no
multiple scattering, no recoil): this reference checks the schemes, the transport adds the rest.
Units: MeV, mm, ns.
"""

from hepsimkernels import eloss as E  # noqa: F401  (weights.E: the eloss kernels, as before)
from hepsimkernels import variance_reduction as V
from hepsimkernels.variance_reduction import (C_MM_NS, ME, MMU, NUCLEAR, PAIR_XS, PHOTONUCLEAR, SCHEMES,  # noqa: F401
                                              T_STOP, Path, Result, continuous_dedx, copies_of, draw, nuclear,
                                              rates)

from . import split as SP

PROC_NAMES = SP.PROCESSES
# the chain's stream names; the library calls the upstream mudif stream (decay forced within the window) forced_decay
STREAMS = ("analog", "main", "mudif")
_LIBRARY_STREAM = {"analog": "analog", "main": "main", "mudif": "forced_decay"}
_TK = V.TK                        # nodes of the radiative-loss table (stagec_jax tabulates continuous_dedx on them)
_rad_restricted = V.rad_restricted


def run_muon(rng, mats, path, tkin0, charge=-1, scheme="split", stream="main", cut=SP.SOFT_KILL_KE, copies=None,
             forced_regions=None, decay_window=SP.DECAY_WINDOW_NS, decay_copies=None, step_max=10.0,
             frac_max=0.02, fluct=False, decays=True, photonuclear="library", nuc_lib=None, pair_xs="table"):
    """variance_reduction.run_muon with the upstream cosmic split as defaults. copies: {region: split.Copies} for
    ``split`` (default split.region_copies()); forced_regions: the regions where ``forced`` forces (default: the keys
    of copies); decay_copies: split.Copies of the decay stream (default split.decay_copies() for split, Copies() for
    forced); photonuclear, pair_xs: the switches of the module docstring (nuc_lib: a munuclear library, default
    munuclear.library())."""
    if stream not in _LIBRARY_STREAM:
        raise ValueError(f"stream {stream!r} must be one of {STREAMS}")
    copies = SP.region_copies() if copies is None else copies
    if decay_copies is None:
        decay_copies = SP.decay_copies() if scheme == "split" else SP.Copies()
    return V.run_muon(rng, mats, path, tkin0, cut=cut, charge=charge, scheme=scheme, stream=_LIBRARY_STREAM[stream],
                      copies=copies, forced_regions=forced_regions, decay_window=decay_window,
                      decay_copies=decay_copies, tau_mu=SP.TAU_MU_NS, step_max=step_max, frac_max=frac_max,
                      fluct=fluct, decays=decays, photonuclear=photonuclear, nuc_lib=nuc_lib, pair_xs=pair_xs)


def families(results, scheme, stream="main", run=1, subrun=0, first_event=1):
    """FamilySplitSource on the per-muon results (variance_reduction.families at the upstream stride split.STRIDE):
    (events, rows); event numbers n * STRIDE + j. The events carry the chain's stream name (main or mudif)."""
    return V.families(results, scheme, stream, stride=SP.STRIDE, run=run, subrun=subrun, first_event=first_event)


def stage1_copies(pdg, p, rng=None):
    """StepPointMCCopier on one event's stage-1 steps (pdg [k], momentum magnitude p [k] MeV/c): (copies [k],
    weight [k]): e+-, gamma with STAGE1_MIN_P < p <= STAGE1_MAX_P enter STAGE1_COPIES times at 1/STAGE1_COPIES unless
    the event has more than STAGE1_MAX_COPIED of them; the rest once at 1 (variance_reduction.momentum_copies)."""
    return V.momentum_copies(pdg, p, pdgs=SP.STAGE1_PDG, p_min=SP.STAGE1_MIN_P, p_max=SP.STAGE1_MAX_P,
                             copies=SP.STAGE1_COPIES, max_copied=SP.STAGE1_MAX_COPIED)
