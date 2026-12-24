"""W11 stage S3 (first part): the decay electron out of the stopper, field off.

Every stop with a decay electron (S2: e+ from mu+, e- from the mu- bound decay) starts at the stop point with its
energy and direction and is stepped through the stopper's pieces with hepsimkernels.estep (option-4 slab steps of at
most `max_step` along the track: Urban-fluctuated loss, Seltzer-Berger photons and Moller / Bhabha deltas above the
cuts, multiple scattering, e+ annihilation; air between the layers with the fluctuated loss of eslab) until it stops or
leaves the stopper's bounding box padded by `pad`. Returned per electron: the state where it leaves the stopper (or
stopped), the energy left in each scintillator role of the stopper (the tag and the later PE response use it), in its
aluminium and in each other material, and in air, and its bremsstrahlung and annihilation photons (not transported
here).

Not here: the tracker, the calorimeter and the material between (S4, S5); the deltas' own transport (each delta's
energy is deposited in the piece, or the air, where it is made).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hepsimkernels import estep
from mu2efastsim import materials

MAX_STEP_MM = 5.0
PAD_MM = 5.0
TCUT_MEV = KCUT_MEV = 0.1      # delta and photon production thresholds in the stopper (option-4-like slab default)
ALUMINIUM = ("G4_Al", "Al6061")
SCINTILLATORS = ("G4_POLYSTYRENE", "G4_PLASTIC_SC_VINYLTOLUENE")   # name prefixes: energy split by the piece's role


def _column(material, role):
    """Output column of the energy left in a piece: scintillator by role, aluminium together, others by material."""
    if material.startswith(SCINTILLATORS):
        return f"edep_{role or 'scint'}"
    return "edep_al" if material in ALUMINIUM else f"edep_{material.lower()}"


class ElectronWorld:
    """The stopper's pieces for estep (same piece order as geometry.Stack.boxes)."""

    def __init__(self, stack):
        self.stack = stack
        self.world = estep.PieceWorld(stack.pieces())
        self.mats = {m: materials.get(m) for m in self.world.mats}
        *_, self.box_role = stack.boxes()


def leave_stopper(decays, ew, rng, max_step=MAX_STEP_MM, pad=PAD_MM, tcut=TCUT_MEV, kcut=KCUT_MEV, segments=False):
    """S3a for the rows of `decays` (S2 output) with a decay electron. Returns (electrons DataFrame, photons DataFrame,
    result of estep.transport).

    electrons: index of the stop row (`stop`), pdg, T0, the exit (or stop) position, direction and T, stopped, escaped,
    path, energy left in the stopper's scintillator per role (edep_<role>, edep_scint for an unnamed role), in all its
    aluminium (edep_al) and in each other material (edep_<material>), and in air (air), the deltas' energy included
    where they were made. photons: stop row, kind (brems or annihilation, whose two photons carry the pair's 2 m_e as
    well), energy, position, direction."""
    e = np.flatnonzero(decays.e_pdg.to_numpy() != 0)
    if not len(e):
        return pd.DataFrame(), pd.DataFrame(), None
    x = decays[["x", "y", "z"]].to_numpy()[e]
    u = decays[["ex", "ey", "ez"]].to_numpy()[e]
    T0 = decays.e_T.to_numpy()[e]
    positron = decays.e_pdg.to_numpy()[e] < 0
    lo, hi = ew.stack.global_bbox(pad)
    r = estep.transport(rng, ew.world, ew.mats, x, u, T0, tcut, kcut, lo, hi, positron=positron, max_step=max_step,
                        segments=segments)
    out = pd.DataFrame({"stop": e, "pdg": decays.e_pdg.to_numpy()[e], "T0": T0})
    out[["x", "y", "z"]] = r.position
    out[["ux", "uy", "uz"]] = r.direction
    out["T"], out["stopped"], out["escaped"], out["path"] = r.T, r.stopped, r.escaped, r.path
    n = len(e)
    cols = {}
    for piece, dep in r.edep.items():
        c = _column(ew.world.mats[ew.world.mat[piece]], ew.box_role[piece])
        cols[c] = cols.get(c, np.zeros(n)) + dep
    air = np.asarray(r.air, float).copy()
    if len(r.deltas.track):                       # deltas are not transported: their energy stays where they are made
        where = ew.world.locate(r.deltas.position)
        np.add.at(air, r.deltas.track[where < 0], r.deltas.energy[where < 0])
        for piece in np.unique(where[where >= 0]):
            k = where == piece
            c = _column(ew.world.mats[ew.world.mat[piece]], ew.box_role[piece])
            cols.setdefault(c, np.zeros(n))
            np.add.at(cols[c], r.deltas.track[k], r.deltas.energy[k])
    for c, dep in sorted(cols.items()):
        out[c] = dep
    out["air"] = air
    parts = []
    for ph, kind in ((r.photons, "brems"), (r.annihilation, "annihilation")):
        d = pd.DataFrame({"stop": e[ph.track], "kind": kind, "energy": ph.energy})
        d[["x", "y", "z"]] = ph.position
        d[["ux", "uy", "uz"]] = ph.direction
        parts.append(d)
    return out, pd.concat(parts, ignore_index=True), r
