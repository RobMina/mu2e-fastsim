"""Expected-mode CRV response (``mode="expected"``): the mean of the sampled chain (photons -> SiPM) as a deterministic
function of the calibration parameters, differentiable with JAX, beside the sampled chain (which is unchanged).

Reference models: the current default fastsim. **Optics**: the released CRVConditions v6_0 lookup tables
(``lookup.PIN_SET``; the January 2019 Offline standalone model tuned to test-beam data, ``lookupgen.mu2e.library``
"v6"), not the July 2021 CRVStandalone optics ("current"). **SiPM**: the pixel model of ``sipm.py`` (photon map, firing
curve, recovery, 4-neighbour cross-talk; thermal noise and traps off). **Detection**: Poisson, P(N >= threshold) about
the expected PE, as the design path (``design/veto.py``); no excess-noise term.

Per (event, SiPM) slot, for parameters :class:`ExpectedParams`:

1. **Arrivals** (``scintfibrefastsim.response.expected_jax``): the exact mean of the sampled photon stage
   (``photons.iter_rows`` + the substep kernels): per row (step, simulated SiPM, mirrored as ``iter_rows`` mirrors),
   photon numbers Y x edep and the Cerenkov yields with the sampled chain's per-substep rounding, arrival probability
   prob x (deviation x variation scale + 1) x photon-yield scale x exp(-mu z), mu = (1 / r_atten - 1) / L_table, delay
   +inv_v (1 / r_speed - 1) per mm to the SiPM end (``photons`` module docstring). Table reads through
   ``hepsimlib.expected.TableResponse``: ``interpolation="linear"`` (multilinear between bin centres, the expected-mode
   default: gradients in positions exist) or ``"nearest"`` (the sampled chain's bins: exactly its mean).
2. **SiPM** (``scintfibrefastsim.backends.sipm_expected_jax``): the expected charge in PE from the expected arrival-time
   histogram (scintillation light's time shape, scaled to all light) with saturation, recovery and cross-talk.
3. **Calibration**: PE = charge x gain[channel]; time = mean arrival time + t0[channel].
4. **Detection**: P(PE >= threshold) for N ~ Poisson(PE) (``hepsimlib.likelihood.detection``), integer thresholds.

Not in expected mode (frozen, discrete; later phases): waveforms, pulse finding, coincidences. The mean arrival time is
not the reconstructed pulse time: calibration fits carry per-channel offsets and a walk term.

Usage::

    rows = build_rows(steps, pdg, geom, cfg, tables, event=...)          # host, once per input
    resp = ExpectedResponse(rows, tables, pmap, sipm_cfg, dtype="float64")
    out = resp(params_from_config(cfg, sipm_cfg, geom, deviation))      # jitted; params traced (no recompile)
    jax.jacfwd(lambda p: resp(p)["pe"])(params)                           # gradients
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import photons as PH

DEFAULT_GRID_NS = 128     # expected-arrival histogram per slot for the SiPM recovery (1 ns bins)
GRID_MARGIN_NS = 2.0


class ExpectedParams(NamedTuple):
    """Calibration parameters of the expected response (a JAX pytree: every field may be traced).

    Light: ``photon_yield_scale`` (photonYieldScaleFactor), ``variation_scale`` (photonYieldVariationScale),
    ``yield_per_mev`` [n_sectors], ``deviation`` [n_channels] (CRVPhoton deviation, before the SiPM),
    ``atten_ratio`` / ``speed_ratio`` [n_bars] (light propagation relative to the tables).
    SiPM: ``overvoltage`` [V], ``time_constant`` [ns], ``p1``, ``p2`` [V], ``cross_talk``.
    Calibration after the SiPM: ``gain`` [n_channels] (PE scale), ``t0`` [n_channels] [ns]."""
    photon_yield_scale: object
    variation_scale: object
    yield_per_mev: object
    deviation: object
    atten_ratio: object
    speed_ratio: object
    overvoltage: object
    time_constant: object
    p1: object
    p2: object
    cross_talk: object
    gain: object
    t0: object


def params_from_config(cfg, scfg, geom, deviation, gain=None, t0=None):
    """:class:`ExpectedParams` (NumPy float64) of a ResponseConfig, a SiPMConfig and a deviation array."""
    nch = 4 * geom.nbars
    return ExpectedParams(
        np.float64(cfg.photon_yield_scale), np.float64(cfg.photon_yield_variation_scale),
        np.array([cfg.sectors[n].yield_per_mev for n in geom.sector_names], np.float64),
        np.asarray(deviation, np.float64), PH.bar_ratios(cfg.atten_ratio, geom), PH.bar_ratios(cfg.speed_ratio, geom),
        np.float64(scfg.overvoltage), np.float64(scfg.time_constant), np.float64(scfg.p1), np.float64(scfg.p2),
        np.float64(scfg.cross_talk), np.ones(nch) if gain is None else np.asarray(gain, np.float64),
        np.zeros(nch) if t0 is None else np.asarray(t0, np.float64))


class ExpectedRows(NamedTuple):
    """Host inputs of the expected response (fixed per input set). ``tables``: {table name: row dict}; ``slots``
    [n_slots, 2] (event, channel); ``t_ref`` [n_slots] the earliest step time of the slot minus a margin (the time
    origin of its arrival histogram); ``propagation``: {table name: (inv_v [ns/mm], L_att [mm])}."""
    tables: dict
    slots: np.ndarray
    t_ref: np.ndarray
    propagation: dict


def build_rows(steps, pdg, geom, cfg, tables, event=None):
    """Rows per (step, simulated SiPM) as ``photons.iter_rows`` builds them, without the photon-number draws: segment
    ends and times before the speed shift (applied on the device from the parameters), the yield inputs (sector,
    deposit, Cerenkov means) and a slot per (event, channel). ``event`` [n_steps] (default: all one event)."""
    from scintfibrefastsim.response.arrivals import cerenkov_per_mm
    bar = steps.bar.to_numpy().astype(np.int64)
    ev = np.zeros(len(bar), np.int64) if event is None else np.asarray(event, np.int64)
    s_loc, e_loc, beta, charge, _ = PH.step_inputs(steps, pdg, geom)
    edep, length = steps.edep.to_numpy(), steps.len.to_numpy()
    t0, t1 = steps.t0.to_numpy(), steps.t1.to_numpy()
    names = list(geom.sector_names)
    sec = geom.sector[bar]
    good = np.isfinite(t0) & np.isfinite(t1)
    out, prop = {}, {}
    keys = []
    for tname in sorted({cfg.sectors[n].table for n in names}):
        L = tables[tname]
        for refl in sorted({cfg.sectors[n].reflector for n in names if cfg.sectors[n].table == tname}):
            sids = [i for i, n in enumerate(names) if cfg.sectors[n].table == tname and cfg.sectors[n].reflector == refl]
            m = np.isin(sec, sids) & good
            if not m.any():
                continue
            if abs(refl) != L.reflector:
                raise ValueError(f"reflector {refl} does not match lookup table {tname} ({L.reflector})")
            idx = np.flatnonzero(m)
            sl, el = s_loc[m].copy(), e_loc[m].copy()
            if refl < 0:
                sl[:, 2], el[:, 2] = -sl[:, 2], -el[:, 2]
            parts = []
            for s in ((0, 1, 2, 3) if refl == 0 else (0, 2)):
                a, b = sl.copy(), el.copy()
                if s in (1, 3):
                    a[:, 2], b[:, 2] = -a[:, 2], -b[:, 2]
                if s in (2, 3):
                    a[:, 1], b[:, 1] = -a[:, 1], -b[:, 1]
                d = b - a
                dl = np.linalg.norm(d, axis=1)
                theta = np.where(dl > 0, np.arccos(np.clip(d[:, 2] / np.where(dl > 0, dl, 1.0), -1, 1)), 0.0)
                chan = bar[idx] * 4 + (s + 1 if refl < 0 else s)
                parts.append(dict(s=a, d=d, t0=t0[idx], t1=t1[idx], beta=beta[idx], theta=theta,
                                  nsub=np.maximum((dl / PH.PRECISION_MM).astype(np.int64), 1), bar=bar[idx],
                                  sector=sec[idx], ch_dev=bar[idx] * 4 + s, chan=chan, event=ev[idx], step=idx,
                                  edep=edep[idx],
                                  ck_s=cerenkov_per_mm(beta[idx], charge[idx], L.ck_scint) * length[idx],
                                  ck_f=cerenkov_per_mm(beta[idx], charge[idx], L.ck_fiber) * length[idx]))
            rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            key = f"{tname}/{refl}"
            out[key] = rows
            prop[key] = (tname, *PH.table_propagation(L))
            keys.append(np.c_[rows["event"], rows["chan"]])
    if not out:
        raise ValueError("no steps in a simulated sector")
    allk = np.concatenate(keys)
    slots, inv = np.unique(allk, axis=0, return_inverse=True)
    inv = inv.ravel()
    tmin = np.full(len(slots), np.inf)
    off = 0
    for key, rows in out.items():
        n = len(rows["chan"])
        rows["slot"] = inv[off:off + n]
        np.minimum.at(tmin, rows["slot"], np.minimum(rows["t0"], rows["t1"]))
        off += n
    return ExpectedRows(out, slots, tmin - GRID_MARGIN_NS, prop)


class ExpectedResponse:
    """The expected response of fixed rows as a jitted function of :class:`ExpectedParams`.

    ``tables``: {name: lookup.LookupTable}; ``pmap``: the SiPM photon map; ``sipm_cfg``: SiPMConfig (grid, dead pixels,
    pixel-id rule; its numeric parameters come from the params); ``dtype`` float32 or float64; ``interpolation``
    "linear" (default) or "nearest"; ``n_classes`` SiPM pixel classes; ``grid_ns`` histogram length (1 ns bins);
    ``thresholds`` [n_slots] integer PE thresholds for the detection probability (optional)."""

    def __init__(self, rows, tables, pmap, sipm_cfg, *, dtype="float64", interpolation="linear", n_classes=32,
                 grid_ns=DEFAULT_GRID_NS, thresholds=None, chunk=1 << 12):
        import jax
        import jax.numpy as jnp
        from scintfibrefastsim.backends import sipm_expected_jax as SE
        from scintfibrefastsim.response import expected_jax as EJ
        self.dtype = np.dtype(dtype)
        self.rows = rows
        self.n_slots = len(rows.slots)
        self.interpolation = interpolation
        self.ets = {k: EJ.ExpectedTable(tables[tname], self.dtype) for k, (tname, *_) in rows.propagation.items()}
        self.classes = SE.pixel_classes(pmap, sipm_cfg, n_classes)
        self.SB = {k: EJ.capacity(r["nsub"], chunk) for k, r in rows.tables.items()}
        self.chunk = chunk
        self.edges = np.arange(grid_ns + 1, dtype=np.float64)
        self.slot_chan = rows.slots[:, 1]
        self.thresholds = None if thresholds is None else np.asarray(thresholds)
        fixed = {k: {c: jnp.asarray(r[c]) for c in ("s", "d", "t0", "t1", "beta", "theta", "nsub", "slot", "bar",
                                                    "sector", "ch_dev", "edep", "ck_s", "ck_f")}
                 for k, r in rows.tables.items()}
        self._fixed = fixed
        self._fn = jax.jit(self._evaluate)

    def _evaluate(self, params, fixed, t_ref):
        import jax.numpy as jnp
        from hepsimlib.likelihood.detection import p_detect
        from scintfibrefastsim.backends import sipm_expected_jax as SE
        from scintfibrefastsim.response import expected_jax as EJ
        dt = self.dtype
        p = ExpectedParams(*(jnp.asarray(v, dt) for v in params))
        S = self.n_slots
        counts = jnp.zeros(S, dt)
        tsum = jnp.zeros(S, dt)
        hist = jnp.zeros((S, len(self.edges) - 1), dt)
        scint = jnp.zeros(S, dt)
        clamped = jnp.zeros((), jnp.int32)
        t_ref = jnp.asarray(t_ref)          # float64: the kernels take times relative to it before the dtype cast
        for key, r in fixed.items():
            _, inv_v, att = self.rows.propagation[key]
            rows = dict(s=r["s"], d=r["d"], t0=r["t0"], t1=r["t1"], beta=r["beta"], theta=r["theta"],
                        nsub=r["nsub"], slot=r["slot"],
                        dev=(p.deviation[r["ch_dev"]] * p.variation_scale + 1.0) * p.photon_yield_scale,
                        mu=(1.0 / p.atten_ratio[r["bar"]] - 1.0) / att,
                        kdel=inv_v * (1.0 / p.speed_ratio[r["bar"]] - 1.0),
                        avg=jnp.stack([p.yield_per_mev[r["sector"]] * r["edep"], r["ck_s"], r["ck_f"]], 1))
            o = EJ.expected_arrivals(self.ets[key], rows, S, t_ref=t_ref, grid=(t_ref, jnp.asarray(self.edges, dt)),
                                     interpolation=self.interpolation, chunk=self.chunk, SB=self.SB[key],
                                     hist_sources=("scint",), boundary=False)   # fixed rows: no position derivative
            counts, tsum, hist = counts + o["counts"], tsum + o["tsum"], hist + o["hist"]
            scint = scint + o["source_counts"][0]
            clamped = clamped + o["clamped"].astype(jnp.int32)
        # time shape of the scintillation light, scaled to all light; the rest of it falls outside the grid
        h = hist * jnp.where(scint > 0, counts / jnp.where(scint > 0, scint, 1.0), 0.0)[:, None]
        outside = jnp.maximum(counts - h.sum(1), 0.0)
        q = SE.q_crosstalk_of(p.cross_talk, p.overvoltage, p.p1, p.p2)
        sipm = SE.expected_charge(h, 1.0, self.classes, p.overvoltage, p.time_constant, p.p1, p.p2, q,
                                  outside=outside, dtype=dt)
        ch = jnp.asarray(self.slot_chan)
        pe = sipm["charge"] * p.gain[ch]
        mean_time = t_ref + jnp.where(counts > 0, tsum / jnp.where(counts > 0, counts, 1.0), 0.0).astype(t_ref.dtype)
        out = dict(arrivals=counts, charge=sipm["charge"], pe=pe, time=mean_time + p.t0[ch], clamped=clamped,
                   saturation=jnp.where(sipm["linear"] > 0, sipm["charge"] / jnp.where(sipm["linear"] > 0,
                                                                                    sipm["linear"], 1.0), 1.0))
        if self.thresholds is not None:
            out["p_detect"] = p_detect(pe, self.thresholds)
        return out

    def __call__(self, params):
        """Expected response per slot (dict of device arrays): ``arrivals`` expected photons at the SiPM, ``charge``
        expected SiPM charge [PE], ``pe`` = charge x gain, ``time`` mean arrival time + t0 [ns], ``saturation``
        charge / linear response, ``clamped`` the number of substeps whose arrival probability exceeds one (the sampled
        chain clamps it at one, the expectation does not: nonzero means the two differ there), and ``p_detect`` with
        thresholds."""
        return self._fn(tuple(params), self._fixed, self.rows.t_ref)
