"""W11 stage S3b: the decay electron from the stopper to and through the tracker, field off.

From S3a's exit state (position, direction, kinetic energy where the electron leaves the stopper's padded box) the
electron goes straight through air to the tracker envelope (trkfastsim.sim.fieldsteps.Envelope: a padded cylinder
about the tracker axis around the straws), with the fluctuated electron loss of fieldsteps.electron_loss over that
length (eioni + ebrem: continuous loss with Urban fluctuations, deltas and photons above E_CUT sampled; their energy
leaves the track) and no scattering in the air. From the envelope on, trkfastsim.sim.fieldsteps.transport carries it
with no field: straw gas crossings (StrawGasSteps rows for the digitiser), straw walls, sense wires, the gas and,
when `interior` is given, the TrackerInterior support shells, with the same electron loss and a Highland kink per
chord, until it leaves the envelope, stops or reaches the path cap. Its state where it leaves the envelope goes on to
the calorimeter (S5).

Not here: the material between the stopper and the envelope other than air (frames or supports outside the
envelope), the transport of the photons and deltas the electron makes (their energy leaves the track), and
scattering in air (150 mm of air is 0.05 % of a radiation length).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mu2efastsim import eloss, materials
from mu2efastsim.tables import KEY

C_MM_NS = 299.792458
T_MIN_MEV = 0.1             # an electron with less kinetic energy at the envelope is dropped (it stops in the air)
SP_DECAY_ELECTRON = 1000    # SimParticle id of the decay electron: SP_DECAY_ELECTRON + the muon's mukey
NUDGE_MM = 1e-6


def cylinder_entry(o, u, axis_xy, r, z0, z1):
    """Distance along u from o to the first point inside the closed cylinder {|xy - axis| <= r, z0 <= z <= z1}
    (0 for points inside; inf for lines that miss it or point away)."""
    o, u = np.asarray(o, float), np.asarray(u, float)
    q = o[:, :2] - np.asarray(axis_xy, float)
    inside = (np.einsum("ij,ij->i", q, q) <= r * r) & (o[:, 2] >= z0) & (o[:, 2] <= z1)
    best = np.full(len(o), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for zc in (z0, z1):                                       # the end disks
            t = (zc - o[:, 2]) / u[:, 2]
            p = q + u[:, :2] * t[:, None]
            ok = (t >= 0) & (np.einsum("ij,ij->i", p, p) <= r * r * (1 + 1e-12))
            best = np.where(ok & (t < best), t, best)
        a = np.einsum("ij,ij->i", u[:, :2], u[:, :2])           # the side: |q + t u_xy| = r
        b = 2 * np.einsum("ij,ij->i", q, u[:, :2])
        c = np.einsum("ij,ij->i", q, q) - r * r
        disc = b * b - 4 * a * c
        sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
        for t in ((-b - sq) / (2 * a), (-b + sq) / (2 * a)):
            z = o[:, 2] + u[:, 2] * t
            ok = np.isfinite(t) & (t >= 0) & (z >= z0) & (z <= z1)
            best = np.where(ok & (t < best), t, best)
    return np.where(inside, 0.0, best)


def start_states(electrons, decays, envelope, rng, loss=None):
    """The electrons of S3a that left the stopper, carried through air to the tracker envelope. Returns (start
    DataFrame in fieldsteps.transport's layout plus `stop` (row of decays) and `T_env`, missed count). Time: the stop
    time + the decay time + the path in the stopper and in air at the electron's speed (beta from its energy when it
    leaves the stopper; > 0.99 above 4 MeV)."""
    if loss is None:
        from trkfastsim.sim.fieldsteps import electron_loss as loss
    cols = KEY + ["sp", "pdg", "x", "y", "z", "px", "py", "pz", "t", "stop", "T_env"]
    if not len(electrons):
        return pd.DataFrame(columns=cols), 0
    e = electrons[electrons.escaped.to_numpy().astype(bool) & ~electrons.stopped.to_numpy().astype(bool)]
    o = e[["x", "y", "z"]].to_numpy()
    u = e[["ux", "uy", "uz"]].to_numpy()
    u = u / np.linalg.norm(u, axis=1)[:, None]
    d = cylinder_entry(o, u, envelope.axis, envelope.r, envelope.z0, envelope.z1)
    hit = np.isfinite(d)
    missed = int((~hit).sum())
    e, o, u, d = e[hit], o[hit], u[hit], d[hit]
    T = e["T"].to_numpy()
    p = np.sqrt(T * (T + 2 * eloss.ME))
    T_env = T - loss(rng, materials.AIR, p, d)
    live = T_env > T_MIN_MEV
    e, o, u, d, T, T_env = e[live], o[live], u[live], d[live], T[live], T_env[live]
    stop = e["stop"].to_numpy()
    dec = decays.iloc[stop]
    beta = np.sqrt(T * (T + 2 * eloss.ME)) / (T + eloss.ME)
    p_env = np.sqrt(T_env * (T_env + 2 * eloss.ME))
    start = dec[KEY].reset_index(drop=True)
    start["sp"] = SP_DECAY_ELECTRON + dec["mukey"].to_numpy()
    start["pdg"] = e["pdg"].to_numpy().astype(int)
    start[["x", "y", "z"]] = o + u * (d + NUDGE_MM)[:, None]
    start[["px", "py", "pz"]] = u * p_env[:, None]
    start["t"] = (dec["t"].to_numpy() + dec["decay_dt"].to_numpy()
                  + (e["path"].to_numpy() + d) / (beta * C_MM_NS))
    start["stop"] = stop
    start["T_env"] = T_env
    return start[cols], missed


def through_tracker(start, geom, rng, envelope, interior=None, chord_mm=20.0, **kw):
    """fieldsteps.transport with no field and the electron loss: (StrawGasSteps rows, final state per electron with
    `stop`). kw go to fieldsteps.transport (e.g. max_path_mm, wire, tail)."""
    from trkfastsim.sim import fieldsteps as fs
    if not len(start):
        return pd.DataFrame(), pd.DataFrame()
    steps, final = fs.transport(rng, start.drop(columns=["stop", "T_env"]), geom, None, interior, chord_mm=chord_mm,
                                envelope=envelope, loss=fs.electron_loss, **kw)
    final = final.copy()
    final["stop"] = start["stop"].to_numpy()
    final["pdg"] = start["pdg"].to_numpy()
    return steps, final
