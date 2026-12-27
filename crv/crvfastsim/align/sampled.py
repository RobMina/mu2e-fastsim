"""The sampled CRV chain in a moved geometry: pseudo-data made by moving bars the way an alignment fit models them.

A moved geometry is ``bars.moved_geometry(L, theta)`` for :class:`bars.AlignParams` ``theta`` (sector, common and
module translations, gaps, pitch and stagger, module rotations); :func:`moved` returns it, optionally as a copy of a
nominal geometry object that carries run-configuration attributes. The chain reads it as follows:

* **Transport** (``transport.transport(..., reference=nominal)``): the bars crossed and the chords are those of the
  moved geometry (rotated bars through ``crossings.oriented``); the MSC plane, the world bands and the muons traced
  through the world come from the nominal geometry, so the muons reach the plane at the same points with the same
  momenta whatever the move.
* **Steps -> photons** (``photons.step_inputs``): the bar-frame coordinates (thickness, width, length) of each step,
  along the bar's rotated axes where it is rotated; the readout distances follow from them.
* **Secondaries** (tier 1b, runchain ``--align``): the library places descendants on the nominal bars, so the muon steps
  are moved into the nominal bar frames (:func:`to_frame`), sampled there, and every step is moved back with its bar.
* **Reco**: the coincidence finder reads the bar centres of the geometry it is given: the nominal one by default (the
  reconstruction does not know the move, as with data), the moved one on request.
* **Passive material** (absorber sheets, the world below the plane) stays at its nominal place: a move changes the
  bars only.

Common random numbers (``keyed=True``, the default here): the draws above the MSC plane come from one generator in the
same order in every geometry; every draw below it (energy loss and deltas per crossing, photon numbers and arrivals per
step, SiPM pixels per channel) comes from a stream keyed on stable ids (``crvfastsim.keyed``): (run, subrun, event,
muon key, bar) per crossing, (run, subrun, event, particle key, bar, occurrence) per step, (run, subrun, event, SiPM
channel) per SiPM. A bar crossed in two geometries with the same chord gets the same photons and charges;
with a moved chord its draws follow the same streams. The keyed chain stops at the SiPM charges (the input of the
expected-mode response) and has no tier 1b (muon steps only); ``keyed=False`` runs the chain's own two-stage response
(``chain.charges``, one generator) on the same steps.

Usage::

    L = bars.layout(counters)
    theta = load_params("theta.json", L)                       # or AlignParams.zeros(L)._replace(...)
    out = run(gen, L, theta, cond, cfg, tables, pmap, seed=7)  # cfg: chain.ChainConfig
    out["charges"], out["slots"]                               # per charge; per (event, channel)
"""
from __future__ import annotations

import copy
import json
import os

import numpy as np

from .. import chain, geometry as G, readout, transport as TR
from ..keyed import KeyedStreams
from ..response import photons as PH, sipm as SI
from . import bars as B

FIELDS = B.AlignParams._fields
ABOVE_PLANE_STREAM = 0     # default_rng([seed, ABOVE_PLANE_STREAM]): the draws above the MSC plane


# ---------------------------------------------------------------------------------------------------------------------
# Parameters and geometry

def params_from_dict(values, L: B.BarLayout) -> B.AlignParams:
    """:class:`bars.AlignParams` (float64) from {field: array-like}; fields left out are zero. Shapes are checked
    against the layout (``AlignParams.zeros``)."""
    unknown = sorted(set(values) - set(FIELDS))
    if unknown:
        raise KeyError(f"unknown alignment fields {unknown}; known: {list(FIELDS)}")
    z = B.AlignParams.zeros(L)
    out = []
    for f, v0 in zip(FIELDS, z):
        if f not in values:
            out.append(v0)
            continue
        v = np.asarray(values[f], np.float64)
        if v.shape != v0.shape:
            raise ValueError(f"alignment field {f}: shape {v.shape}, the layout needs {v0.shape}")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"alignment field {f}: values must be finite")
        out.append(v)
    return B.AlignParams(*out)


def load_params(path, L: B.BarLayout) -> B.AlignParams:
    """Alignment parameters from a JSON object ({field: nested lists}) or an .npz (one array per field)."""
    path = os.fspath(path)
    if path.endswith(".npz"):
        with np.load(path) as z:
            return params_from_dict({k: z[k] for k in z.files}, L)
    with open(path) as f:
        return params_from_dict(json.load(f), L)


def save_params(path, theta: B.AlignParams):
    """Write ``theta`` as JSON (default) or .npz (by the extension); :func:`load_params` reads either."""
    path = os.fspath(path)
    if path.endswith(".npz"):
        np.savez(path, **{f: np.asarray(v, np.float64) for f, v in zip(FIELDS, theta)})
        return
    with open(path, "w") as f:
        json.dump({k: np.asarray(v, np.float64).tolist() for k, v in zip(FIELDS, theta)}, f)


def moved(L: B.BarLayout, theta: B.AlignParams, like=None) -> G.CRVGeometry:
    """The moved geometry of ``theta`` (``bars.moved_geometry``). ``like``: a nominal geometry of the same counters
    file (e.g. ``RunConfig.geometry()``, which carries the tier-1b library groups); its copy is returned with the moved
    centres and axes, so attributes the chain reads stay."""
    g = B.moved_geometry(L, theta)
    if like is None:
        return g
    if like.nbars != g.nbars or not np.array_equal(np.asarray(like.center), L.geom.center):
        raise ValueError("like: not the geometry of the layout's counters file")
    out = copy.copy(like)
    out.center, out.axes = g.center, g.axes
    return out


def moved_bars(a, b) -> np.ndarray:
    """[nbars] bool: bars whose centre or axes differ between geometries ``a`` and ``b``."""
    return (np.any(np.asarray(a.center) != np.asarray(b.center), 1)
            | np.any(G.bar_frames(a) != G.bar_frames(b), axis=(1, 2)))


POINT_COLUMNS = (("x0", "y0", "z0"), ("x1", "y1", "z1"))
MOMENTUM_COLUMNS = ("px0", "py0", "pz0")


def to_frame(steps, src, dst):
    """Steps with the points (x0..z1) and momenta (px0, py0, pz0) of each step carried rigidly with its bar from
    geometry ``src`` to ``dst``: the bar-frame coordinates are kept, so every response quantity of the step is the
    same in both. Rows of bars at the same place in both geometries are left as they are (bit for bit)."""
    if not len(steps):
        return steps
    bar = steps.bar.to_numpy().astype(np.int64)
    r = np.flatnonzero(moved_bars(src, dst)[bar])
    if not len(r):
        return steps
    out = steps.copy()
    b = bar[r]
    for cols in POINT_COLUMNS:
        j = out.columns.get_indexer(list(cols))
        P = out.iloc[r, j].to_numpy(np.float64)
        out.iloc[r, j] = G.from_local(dst, b, G.to_local(src, b, P))
    if all(c in out.columns for c in MOMENTUM_COLUMNS):
        j = out.columns.get_indexer(list(MOMENTUM_COLUMNS))
        p = out.iloc[r, j].to_numpy(np.float64)
        loc = np.sum(G.bar_frames(src)[b] * p[:, None, :], -1)
        out.iloc[r, j] = np.sum(G.bar_frames(dst)[b] * loc[:, :, None], 1)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Keyed response

def step_keys(steps) -> np.ndarray:
    """[n, 6] stable ids per step: run, subrun, event, particle key (sp; 1 without it), bar, and the step's rank by
    start time among the steps of that particle in that bar (0 for a muon's single step)."""
    n = len(steps)
    sp = steps.sp.to_numpy() if "sp" in steps.columns else np.ones(n)
    base = np.c_[steps.run.to_numpy().astype(np.int64), steps.subrun.to_numpy().astype(np.int64),
                 steps.event.to_numpy().astype(np.int64), np.asarray(sp).astype(np.int64),
                 steps.bar.to_numpy().astype(np.int64)]
    if not n:
        return np.zeros((0, 6), np.int64)
    t0 = steps.t0.to_numpy(np.float64)
    order = np.lexsort((t0,) + tuple(base[:, k] for k in range(4, -1, -1)))
    sb = base[order]
    new = np.r_[True, np.any(sb[1:] != sb[:-1], axis=1)]
    first = np.flatnonzero(new)
    rank = np.arange(n) - first[np.cumsum(new) - 1]
    occ = np.empty(n, np.int64)
    occ[order] = rank
    return np.c_[base, occ]


def _sorted_rows(keys):
    """Row order by key (lexicographic over the key columns)."""
    return np.lexsort(tuple(keys[:, k] for k in range(keys.shape[1] - 1, -1, -1)))


def photons(steps, pdg, geom, cfg, tables, deviation, streams: KeyedStreams):
    """photons.make_photons with every step on its own stream (site "photons", key :func:`step_keys`): (step index,
    channel, arrival time), steps in key order. Same law as the shared-generator call, one call per step."""
    keys = step_keys(steps)
    pdg = np.asarray(pdg)
    parts = []
    for i in _sorted_rows(keys):
        s, c, t = PH.make_photons(steps.iloc[i:i + 1], pdg[i:i + 1], geom, cfg, tables, deviation,
                                  streams.generator("photons", keys[i]))
        parts.append((np.full(len(s), i, np.int64), np.asarray(c, np.int64), np.asarray(t, np.float64)))
    if not parts:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(3))


def sipm_key(label, run=0) -> tuple:
    """Stream key of a SiPM label (event key x CHAN_MULT + channel, chain.event_key): (run, subrun, event, channel)."""
    ek, ch = divmod(int(label), chain.CHAN_MULT)
    return int(run), ek >> 20, ek & ((1 << 20) - 1), ch


def sipm(label, time, photon, pmap, scfg, streams: KeyedStreams, t_end=1e5, run=None):
    """sipm.simulate per SiPM label on its own stream (site "sipm", key :func:`sipm_key` of the label and its run;
    ``run`` [P] per photon, default 0), the label's photons in time order (ties in input order): dict chan, time,
    charge, pe, photon, labels in increasing order."""
    label, time, photon = (np.asarray(a) for a in (label, time, photon))
    run = np.zeros(len(label), np.int64) if run is None else np.asarray(run, np.int64)
    order = np.lexsort((time, label))
    label, time, photon, run = label[order], time[order], photon[order], run[order]
    u, start = np.unique(label, return_index=True)
    stop = np.r_[start[1:], len(label)]
    out = []
    for lab, a, b in zip(u, start, stop):
        out.append(SI.simulate(label[a:b], time[a:b], photon[a:b], pmap, scfg,
                               streams.generator("sipm", sipm_key(lab, run[a])), t_end=t_end))
    keys = ("chan", "time", "charge", "pe", "photon")
    if not out:
        return {"chan": np.zeros(0, np.int64), "time": np.zeros(0), "charge": np.zeros(0), "pe": np.zeros(0),
                "photon": np.zeros(0, np.int64)}
    return {k: np.concatenate([np.asarray(q[k]) for q in out]) for k in keys}


def step_pdg(steps, parts):
    """pdg per step from the particle table (as chain.charges)."""
    from .. import tables
    return steps.merge(parts[tables.KEY + ["key", "pdg"]].rename(columns={"key": "sp"}), on=tables.KEY + ["sp"],
                       how="left").pdg.fillna(0).to_numpy()


def charges(steps, parts, geom, cond, cfg, tables, pmap, streams: KeyedStreams, pdg=None):
    """chain.charges's two-stage NumPy response (photons, the SiPM-status mask, SiPM charges) on keyed streams: dict
    chan (label), time, charge, pe, photon (step row). cfg: chain.ChainConfig (response, sipm, window)."""
    from ..response.contract import validate_sipm, validate_window
    validate_sipm(cfg.sipm)
    validate_window(cfg.window, fused=False)
    status = readout.effective_status(cond)
    if pdg is None:
        pdg = step_pdg(steps, parts)
    s, c, t = photons(steps, pdg, geom, cfg.response, tables, cond.deviation, streams)
    keep = (status[c] & 0b101) == 0
    s, c, t = s[keep], c[keep], t[keep]
    if len(c) and int(c.max()) >= chain.CHAN_MULT:
        raise ValueError(f"channel {int(c.max())} >= CHAN_MULT {chain.CHAN_MULT}")
    label = chain.event_key(steps)[s] * chain.CHAN_MULT + c
    return sipm(label, t, s, pmap, cfg.sipm, streams, t_end=cfg.window[1], run=steps.run.to_numpy()[s])


def slots(Q):
    """Per (event key, channel) with charges: dict event, channel, pe (summed), charges (count), time (earliest)."""
    lab = np.asarray(Q["chan"], np.int64)
    u, inv = np.unique(lab, return_inverse=True)
    inv = inv.ravel()
    tmin = np.full(len(u), np.inf)
    np.minimum.at(tmin, inv, np.asarray(Q["time"], np.float64))
    return {"event": u // chain.CHAN_MULT, "channel": u % chain.CHAN_MULT,
            "pe": np.bincount(inv, np.asarray(Q["pe"], np.float64), minlength=len(u)),
            "charges": np.bincount(inv, minlength=len(u)), "time": tmin}


# ---------------------------------------------------------------------------------------------------------------------
# Driver

def run(gen, L: B.BarLayout, theta: B.AlignParams, cond, cfg, tables, pmap, seed=1, *, nominal=None, keyed=True,
        stage="C", world=None, absorbers=None, tagger_bar=None, bar_cut=None, range_out=False, air_loss=True,
        absorber_straggling=True, all_muons=True, below=None):
    """The sampled chain (transport -> steps -> photons -> SiPM charges) of the generated events ``gen`` in the moved
    geometry of ``theta``: dict geometry, steps, particles, charges (per charge: chan = SiPM label, time, charge, pe,
    photon = step row), slots (:func:`slots`).

    nominal: the geometry of the world side (default the layout's, ``L.geom``); it must be the layout's counters file.
    keyed (default True): common random numbers across geometries (module docstring): the draws above the MSC plane
    from default_rng([seed, ABOVE_PLANE_STREAM]), every later draw from KeyedStreams(seed) (a fresh one per call).
    False: the transport and ``chain.charges`` draw from one generator, default_rng([seed, 1]), as the chain does.
    stage, world, absorbers, tagger_bar, bar_cut, range_out, air_loss, absorber_straggling, all_muons, below:
    transport.transport's. cfg: chain.ChainConfig; cond: chain.Conditions; tables: {name: LookupTable} (or device
    tables with cfg.jax and keyed=False); pmap: the SiPM photon map."""
    nominal = L.geom if nominal is None else nominal
    geom = moved(L, theta, like=nominal if nominal is not L.geom else None)
    kw = dict(stage=stage, world=world, absorbers=absorbers, tagger_bar=tagger_bar, bar_cut=bar_cut,
              range_out=range_out, air_loss=air_loss, absorber_straggling=absorber_straggling, all_muons=all_muons,
              below=below, reference=nominal)
    if keyed:
        streams = KeyedStreams(seed)
        rng = np.random.default_rng([int(seed), ABOVE_PLANE_STREAM])
        st, pa = TR.transport(gen, geom, rng, keyed=streams, **kw)
        Q = charges(st, pa, geom, cond, cfg, tables, pmap, streams)
    else:
        rng = np.random.default_rng([int(seed), 1])
        st, pa = TR.transport(gen, geom, rng, **kw)
        Q = chain.charges(st, pa, geom, cond, cfg, rng, tabs=tables, pmap=pmap)
    return {"geometry": geom, "steps": st, "particles": pa, "charges": Q, "slots": slots(Q)}
