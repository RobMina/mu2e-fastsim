"""The upstream cosmic split (Production JobConfig/cosmic/prolog.fcl, CosmicSplit; Offline Mu2eG4ProcessCopier,
StepPointMCCopier, FamilySplitSource), as data for the device.

Mu2eG4 physics.processCopies makes each muIoni / muBrems / muPairProd interaction of a muon in the listed G4Regions N
times; all N samples are kept, every secondary at 1/N of its parent's weight, except that a secondary above the entry's
maxEnergy is kept only from the last sample, at the undivided weight; the muon continues with the last sample's final
state. The decay stream (S2ResamplerSplitMuDIF) adds every muon decay in flight, everywhere, x10, and forces each
stage-2 muon to decay within CosmicSplitDecayWindow proper time (FamilySplitSource then weights that stream by
1 - exp(-window / tau) and drops, in the main stream, the events whose primary muon decays in flight before the window).
Stage-1 e+-, gammas of 80 MeV/c - 10 GeV/c enter 14 times at 1/14 (an event with more than 30 of them is not copied).
FamilySplitSource writes each forced particle (a weight below its parent's by an integer factor) and its descendants
with the rest of the event, at that particle's weight, and the stripped event at 1 - the sum, as event n * 4000 + j.
"""
from dataclasses import dataclass

PROCESSES = ("muIoni", "muBrems", "muPairProd")
DECAY = "Decay"


@dataclass(frozen=True)
class Copies:
    """One processCopies entry: factor N (1: made once) and maxEnergy [MeV] (0: no limit)."""
    factor: int = 1
    max_energy: float = 0.0


SPLIT_FACTOR = 100                # CosmicSplitFactor: DS2Vacuum
TRACKER_FACTOR = 10               # CosmicSplitTrackerFactor: TrackerMother
WALL_FACTOR = 10                  # CosmicSplitWallFactor
MAX_ENERGY_DS2 = 5000.0           # CosmicSplitMaxEnergy [MeV]
MAX_ENERGY_ELSEWHERE = 50000.0    # CosmicSplitMaxEnergyElsewhere [MeV]
WALL_REGIONS = ("DSInnerCryoShell", "DSCryoVacuumRegion", "DSOuterCryoShell", "TS5DownstreamEndwall", "Coll53",
                "Coll52", "TS5InnerCryoShell", "TS5DownstreamEndwall2")
DECAY_WINDOW_NS = 50.0            # CosmicSplitDecayWindow (proper time)
DECAY_COPIES = 10                 # CosmicSplitDecayCopies
TAU_MU_NS = 2196.98               # the muon lifetime in Geant4 (FamilySplitRules)

STAGE1_MIN_P = 80.0               # stage1Copier minMomentum [MeV/c]
STAGE1_MAX_P = 10000.0            # maxMomentum: written once above
STAGE1_COPIES = 14
STAGE1_MAX_COPIED = 30            # maxCopied
STAGE1_PDG = (11, -11, 22)

SOFT_KILL_KE = 80.0               # CosmicSplitSoftKill: gamma, e+-, n below this kinetic energy [MeV]
STRIDE = 4000                     # FamilySplitSource stride: event n * STRIDE + j


def region_copies():
    """{G4Region name: Copies} of the main stream, the same for the three processes."""
    out = {"DS2Vacuum": Copies(SPLIT_FACTOR, MAX_ENERGY_DS2), "TrackerMother": Copies(TRACKER_FACTOR,
                                                                                       MAX_ENERGY_ELSEWHERE)}
    out.update({r: Copies(WALL_FACTOR, MAX_ENERGY_ELSEWHERE) for r in WALL_REGIONS})
    return out


def decay_copies():
    """The decay stream's Decay entry (everywhere)."""
    return Copies(DECAY_COPIES, MAX_ENERGY_ELSEWHERE)


def decay_stream_weight(window=DECAY_WINDOW_NS, tau=TAU_MU_NS):
    """FamilySplitRules baseWeight of the forced-decay stream: 1 - exp(-window / tau)."""
    import math
    return -math.expm1(-window / tau)
