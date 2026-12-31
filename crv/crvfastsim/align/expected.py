"""Expected CRV response on traced chords.

``response.expected`` evaluates the mean of the sampled photon and SiPM chain on host-built rows: ``photons.step_inputs``
turns world steps into bar-frame segments on the host, so the geometry is a constant there. Here the segments are the
chords of measured lines through the bars of a geometry ``theta`` (``align.bars``, ``align.chords``), built inside JAX,
so the expected PE, detection probability and mean time per SiPM are differentiable in ``theta``, in the response
parameters (:class:`response.expected.ExpectedParams`) and in line offsets, together.

Per (line, candidate bar, SiPM) slot, the rows are those ``response.expected.build_rows`` makes for one step along the
chord: the sides of the sector's table and reflector, the bar-frame entry and exit flipped into each SiPM's table
frame, the fibre-Cerenkov angle from the segment direction, times at the ends (a muon on the line at beta c), the mean
deposit ``dE/dx x length`` times the sector yield and the Cerenkov yields per mm times the length. The arrival
probabilities are read from the tables with ``interpolation="linear"`` (multilinear between bin centres: gradients in
the positions; the default) or ``"nearest"`` (the sampled chain's bins: its exact mean, no position gradients). The
derivative in the segment ends includes the boundary term of the scintillator and fibre regions
(``scintfibrefastsim.response.expected_jax``, ``boundary=True``). The value is then the sampled chain's substep sum, a
step function of the chord: a substep counts in full or not at all as a region boundary (a strip face, a fibre hole)
crosses its midpoint, while the derivative is the continuous model's. ``boundary="fractional"`` counts each substep by
the fraction of its interval inside the region instead: the value is continuous and its derivative is the same, which
a fit that tests its steps on the value needs (the damped Newton steps of ``hepsimlib.fit.blockfit`` are all rejected
where a jump and the derivative disagree). It differs from the substep sum by at most half a substep's light per
crossing. Continuous is not smooth: a chord that grazes a fibre hole or a rounded corner gains or loses light like the
square root of its depth, a wall of unbounded slope that damped Newton steps stop at. ``boundary="soft"`` weighs each
substep by a smooth membership over ``soft_width`` (default ``expected_jax.SOFT_WIDTH_MM``) instead, a model with the
boundaries blurred over a few widths whose values and derivatives are smooth; its chords run through each bar grown by
``SOFT_PAD`` widths, so that the rows hold the whole soft edge.

Substeps. The sampled chain splits a step into ``max(int(length / photons.PRECISION_MM), 1)`` substeps, an integer
that cannot follow ``theta``. Here the number per row is frozen when the response is built: ``nsub="nominal"`` (the
default) applies the sampled chain's rule to the chord at ``freeze`` (default the file's geometry; pass the geometry
being evaluated to reproduce the sampled chain there exactly), an integer gives every row that many. The substep
capacity of the kernel follows from the frozen counts, so every ``theta`` and every parameter value run the same
compiled function. With frozen counts the expected value at a moved geometry differs from the sampled chain's mean
there only by where the substep midpoints fall (a quadrature difference, and the per-substep rounding of the photon
number); the tests measure it.

SiPM. ``sipm="full"`` (the default) runs the expected SiPM model of ``response.expected`` on each slot's arrival-time
histogram: pixel recovery and saturation, cross-talk. It is a scan over the time grid whose reverse-mode residuals
cost of order 50 MB per slot, too much for gradients of thousands of lines. ``sipm="linear"`` takes the linear
(low-occupancy) response instead, ``charge = F_lin x arrivals`` (cross-talk cascades, every pixel recovered), times a
per-slot factor that :meth:`ChordResponse.freeze_sipm` sets to the full model's ``charge / linear`` at one point
(default 1): exact there, the factor's change with ``theta`` left out elsewhere (the tests measure it).

Not modelled here (as ``response.expected``): waveforms, pulse finding and coincidences; the energy deposit is the
mean (no Landau width); the line's own scattering inside the CRV.

Usage::

    L = bars.layout(counters); pl = chords.plan(L, p, u, margin=10.0)
    resp = ChordResponse(L, pl, cfg, scfg, tables, pmap, t0=t0, beta=beta, dedx=dedx)
    out = resp(theta, params)              # jitted; theta, params (and dp, du) traced, no recompile
    out["pe"]  # [L, K, 4] expected PE per (line, candidate, SiPM)
"""
from __future__ import annotations

import numpy as np

from ..response import expected as EXP
from ..response import photons as PH
from . import bars as B
from . import chords as C

GRID_MARGIN_NS = EXP.GRID_MARGIN_NS
SOFT_PAD = 10.0                         # boundary="soft": the chords' bars grown by this many soft widths


def _sides(refl):
    """(side, channel within the bar) of the simulated SiPMs of a reflector setting (``build_rows``)."""
    return [(s, s + 1 if refl < 0 else s) for s in ((0, 1, 2, 3) if refl == 0 else (0, 2))]


class ChordResponse:
    """Expected response of a :class:`chords.LinePlan` as a jitted function of (theta, params, dp, du).

    ``L``: :class:`bars.BarLayout`; ``pl``: the plan; ``cfg``, ``scfg``, ``tables``, ``pmap``: ResponseConfig,
    SiPMConfig, {name: LookupTable}, SiPM photon map (as ``response.expected.ExpectedResponse``); ``t0`` [L] the time
    of each line at its plan point (ns), ``beta`` [L] the muon speed, ``dedx`` [L] its mean energy loss in the
    scintillator (MeV/mm, e.g. ``design.optics.dedx_polystyrene``), ``charge`` [L] (default 1); ``dtype``;
    ``interpolation``; ``nsub`` "nominal" or an int and ``freeze`` (AlignParams, default zeros): the frozen substep
    counts (module docstring); ``thresholds`` [L, K, 4] integer PE thresholds for ``p_detect`` (optional);
    ``boundary``: the position-derivative boundary terms, True (default), False or "fractional", or "soft" with
    ``soft_width`` (module docstring: the fits' choice); ``sipm``: "full" or "linear" (module
    docstring, :meth:`freeze_sipm`)."""

    def __init__(self, L, pl, cfg, scfg, tables, pmap, *, t0, beta, dedx, charge=None, dtype="float64",
                 interpolation="linear", nsub="nominal", freeze=None, grid_ns=EXP.DEFAULT_GRID_NS, n_classes=32,
                 chunk=1 << 12, thresholds=None, boundary=True, sipm="full", soft_width=None):
        import jax
        import jax.numpy as jnp
        from scintfibrefastsim.backends import sipm_expected_jax as SE
        from scintfibrefastsim.response import expected_jax as EJ
        from scintfibrefastsim.response.arrivals import cerenkov_per_mm
        self.L, self.pl, self.cfg, self.scfg, self.tables = L, pl, cfg, scfg, tables
        self.dtype = np.dtype(dtype)
        self.interpolation = interpolation
        if boundary not in (True, False, "fractional", "soft"):
            raise ValueError(f"boundary must be True, False, 'fractional' or 'soft', not {boundary!r}")
        self.boundary = boundary if boundary in ("fractional", "soft") else bool(boundary)
        self.soft_width = float(EJ.SOFT_WIDTH_MM if soft_width is None else soft_width)
        if boundary == "soft" and not self.soft_width > 0:
            raise ValueError("soft_width must be positive")
        # soft: chords through each bar grown by SOFT_PAD widths, so that the rows hold the whole soft edge (its weight
        # where they are cut is the logistic's tail there, 5e-5)
        self.pad = SOFT_PAD * self.soft_width if boundary == "soft" else 0.0
        if self.pad >= pl.margin:
            raise ValueError(f"the plan's margin ({pl.margin} mm) must exceed the soft padding ({self.pad} mm: "
                             f"{SOFT_PAD} soft widths)")
        if sipm not in ("full", "linear"):
            raise ValueError(f"sipm must be 'full' or 'linear', not {sipm!r}")
        self.sipm = sipm
        self.chunk = chunk
        self.grid_ns = int(grid_ns)
        self.classes = SE.pixel_classes(pmap, scfg, n_classes)
        nl, K = pl.cand.shape
        self.shape = (nl, K, 4)
        self.n_slots = nl * K * 4
        g = L.geom
        names = list(g.sector_names)
        t0 = np.asarray(t0, np.float64)
        beta = np.asarray(beta, np.float64)
        dedx = np.asarray(dedx, np.float64)
        charge = np.ones(nl) if charge is None else np.asarray(charge, np.float64)
        # frozen geometry: substep counts and the time origin of each slot. A candidate the line misses there (it may
        # cross the bar in a moved geometry) takes its time origin from its chord through the bar widened by the plan's
        # margin, so that its light starts inside the time grid, and its substep count from the chord of a line with its
        # direction through the bar's centre, the longest chord it can have
        th_f = B.AlignParams.zeros(L) if freeze is None else freeze
        b_f = B.bars(L, th_f, jnp.float64)
        b_f = b_f._replace(half=b_f.half + self.pad)
        ch_f = C.chords(pl, b_f)
        ch_w = C.chords(pl, b_f._replace(half=b_f.half + pl.margin))
        hit_f = np.asarray(ch_f.hit)
        ax_f = np.asarray(b_f.axes, np.float64)[pl.cand]
        u_loc = np.abs(np.einsum("lkij,lj->lki", ax_f, np.asarray(pl.u, np.float64)))
        with np.errstate(divide="ignore"):
            len_c = np.min(np.where(u_loc > 0, 2.0 * np.asarray(b_f.half, np.float64)[pl.cand] / u_loc, np.inf), -1)
        len_f = np.where(hit_f, np.asarray(ch_f.length, np.float64), len_c)
        tin_f, _ = C.times(pl, ch_f, None, beta)
        tin_w, _ = C.times(pl, ch_w, None, beta)
        t_pair = t0[:, None] + np.where(hit_f, np.asarray(tin_f, np.float64), np.asarray(tin_w, np.float64))
        self.t_ref = np.repeat((t_pair - GRID_MARGIN_NS).reshape(-1), 4)                   # [slots], float64
        if nsub == "nominal":
            nsub_pair = np.maximum((len_f / PH.PRECISION_MM).astype(np.int64), 1)
        else:
            nsub_pair = np.full(len_f.shape, int(nsub), np.int64)
        # rows per table key (table name / reflector), one per (valid pair, simulated SiPM)
        bar = pl.cand
        sec = g.sector[bar]
        line = np.broadcast_to(np.arange(nl)[:, None], bar.shape)
        self.rows, self.prop, self.ets, self.SB = {}, {}, {}, {}
        for tname in sorted({cfg.sectors[n].table for n in names}):
            T = tables[tname]
            for refl in sorted({cfg.sectors[n].reflector for n in names if cfg.sectors[n].table == tname}):
                sids = [i for i, n in enumerate(names) if cfg.sectors[n].table == tname and cfg.sectors[n].reflector == refl]
                m = np.isin(sec, sids) & pl.valid
                if not m.any():
                    continue
                if abs(refl) != T.reflector:
                    raise ValueError(f"reflector {refl} does not match lookup table {tname} ({T.reflector})")
                pair = np.flatnonzero(m.reshape(-1))
                parts = []
                for s, ch in _sides(refl):
                    flip_l = (refl < 0) ^ (s in (1, 3))
                    flip_w = s in (2, 3)
                    b_ = bar.reshape(-1)[pair]
                    ln = line.reshape(-1)[pair]
                    parts.append(dict(pair=pair, bar=b_, sector=sec.reshape(-1)[pair], ch_dev=b_ * 4 + s,
                                      slot=pair * 4 + ch, line=ln,
                                      sign=np.tile([1.0, -1.0 if flip_w else 1.0, -1.0 if flip_l else 1.0],
                                                   (len(pair), 1)),
                                      nsub=nsub_pair.reshape(-1)[pair], beta=beta[ln],
                                      cks=cerenkov_per_mm(beta[ln], charge[ln], T.ck_scint),
                                      ckf=cerenkov_per_mm(beta[ln], charge[ln], T.ck_fiber),
                                      dedx=dedx[ln]))
                rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                key = f"{tname}/{refl}"
                self.rows[key] = rows
                self.prop[key] = (tname, *PH.table_propagation(T))
                self.ets[key] = EJ.ExpectedTable(T, self.dtype)
                self.SB[key] = EJ.capacity(rows["nsub"], chunk)
        if not self.rows:
            raise ValueError("no valid candidate in a simulated sector")
        self.thresholds = None if thresholds is None else np.asarray(thresholds).reshape(-1)
        self.t_line = np.repeat(t0[:, None], K, 1).reshape(-1)                             # [pairs]
        self.beta = beta
        self._fixed = {k: {c: jnp.asarray(v) for c, v in r.items()} for k, r in self.rows.items()}
        self.sipm_ratio = np.ones(self.n_slots)                                           # host, float64
        self._fn = jax.jit(self._evaluate)
        self._hist = jax.jit(lambda *a: self._evaluate(*a, hist_only=True))

    def freeze_sipm(self, theta, params, dp=None, du=None, chunk_slots=4096):
        """Set the per-slot factor of ``sipm="linear"`` to the full SiPM model's ``charge / linear`` at
        ``(theta, params, dp, du)``, evaluated without gradients in chunks of ``chunk_slots`` slots (memory of order
        ``chunk_slots x n_classes x lags`` per chunk). Returns the factor [L, K, 4] (1 where no light arrives)."""
        from scintfibrefastsim.backends import sipm_expected_jax as SE
        import jax.numpy as jnp
        t_rel = self.t_line - self.t_ref[::4]
        h, outside, counts, p = self._hist(theta, tuple(params), dp, du, self._fixed, t_rel, jnp.ones(self.n_slots))
        dt = self.dtype
        q = SE.q_crosstalk_of(p.cross_talk, p.overvoltage, p.p1, p.p2)
        lin = float(SE.linear_charge_per_photon(self.classes, p.overvoltage, p.p1, p.p2, q, dt))
        charge = np.zeros(self.n_slots)
        for a in range(0, self.n_slots, chunk_slots):
            b = min(a + chunk_slots, self.n_slots)
            o = SE.expected_charge(h[a:b], 1.0, self.classes, p.overvoltage, p.time_constant, p.p1, p.p2, q,
                                   outside=outside[a:b], dtype=dt)
            charge[a:b] = np.asarray(o["charge"], np.float64)
        linear = lin * np.asarray(counts, np.float64)
        self.sipm_ratio = np.where(linear > 0, charge / np.where(linear > 0, linear, 1.0), 1.0)
        return self.sipm_ratio.reshape(self.shape)

    def _evaluate(self, theta, params, dp, du, fixed, t_rel, ratio, hist_only=False):
        import jax.numpy as jnp
        from hepsimlib.likelihood.detection import p_detect
        from scintfibrefastsim.backends import sipm_expected_jax as SE
        from scintfibrefastsim.response import expected_jax as EJ
        dt = self.dtype
        p = EXP.ExpectedParams(*(jnp.asarray(v, dt) for v in params))
        b = B.bars(self.L, theta, dt)
        if self.pad:
            b = b._replace(half=b.half + jnp.asarray(self.pad, dt))
        ch = C.chords(self.pl, b, dp, du)
        tin, tout = C.times(self.pl, ch, None, self.beta, du)
        P = ch.length.size
        loc_in, loc_out = ch.local_in.reshape(P, 3), ch.local_out.reshape(P, 3)
        length = ch.length.reshape(P)
        # times relative to each slot's t_ref (float64 offsets on the host, the chord's own times in dtype)
        t_in = jnp.asarray(t_rel, dt) + tin.reshape(P)
        t_out = jnp.asarray(t_rel, dt) + tout.reshape(P)
        S = self.n_slots
        counts = jnp.zeros(S, dt)
        tsum = jnp.zeros(S, dt)
        hist = jnp.zeros((S, self.grid_ns), dt)
        scint = jnp.zeros(S, dt)
        clamped = jnp.zeros((), jnp.int32)
        zeros = jnp.zeros(S, jnp.float64)
        edges = jnp.asarray(np.arange(self.grid_ns + 1, dtype=np.float64), dt)
        for key, r in fixed.items():
            _, inv_v, att = self.prop[key]
            pr = r["pair"]
            sg = r["sign"].astype(dt)
            a = loc_in[pr] * sg
            d = loc_out[pr] * sg - a
            dxy = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
            pos = dxy > 0
            none = ~pos & (d[:, 2] == 0)                    # a missed chord: d = 0 (arctan2(0, 0) has a NaN tangent)
            theta_f = jnp.where(none, 0.0, jnp.arctan2(jnp.where(pos, jnp.sqrt(jnp.where(pos, dxy, 1.0)), 0.0),
                                                       jnp.where(none, 1.0, d[:, 2])))
            ln = length[pr]
            rows = dict(s=a, d=d, t0=t_in[pr], t1=t_out[pr], beta=r["beta"].astype(dt), theta=theta_f,
                        nsub=r["nsub"], slot=r["slot"],
                        dev=(p.deviation[r["ch_dev"]] * p.variation_scale + 1.0) * p.photon_yield_scale,
                        mu=(1.0 / p.atten_ratio[r["bar"]] - 1.0) / att,
                        kdel=inv_v * (1.0 / p.speed_ratio[r["bar"]] - 1.0),
                        avg=jnp.stack([p.yield_per_mev[r["sector"]] * r["dedx"].astype(dt) * ln,
                                       r["cks"].astype(dt) * ln, r["ckf"].astype(dt) * ln], 1))
            o = EJ.expected_arrivals(self.ets[key], rows, S, t_ref=zeros, grid=(zeros, edges),
                                     interpolation=self.interpolation, chunk=self.chunk, SB=self.SB[key],
                                     hist_sources=("scint",), boundary=self.boundary, soft_width=self.soft_width)
            counts, tsum, hist = counts + o["counts"], tsum + o["tsum"], hist + o["hist"]
            scint = scint + o["source_counts"][0]
            clamped = clamped + o["clamped"].astype(jnp.int32)
        h = hist * jnp.where(scint > 0, counts / jnp.where(scint > 0, scint, 1.0), 0.0)[:, None]
        outside = jnp.maximum(counts - h.sum(1), 0.0)
        if hist_only:
            return h, outside, counts, p
        q = SE.q_crosstalk_of(p.cross_talk, p.overvoltage, p.p1, p.p2)
        if self.sipm == "full":
            charge = SE.expected_charge(h, 1.0, self.classes, p.overvoltage, p.time_constant, p.p1, p.p2, q,
                                        outside=outside, dtype=dt)["charge"]
        else:
            lin = SE.linear_charge_per_photon(self.classes, p.overvoltage, p.p1, p.p2, q, dt)
            charge = lin * counts * jnp.asarray(ratio, dt)
        chan = jnp.asarray(np.repeat(self.pl.cand.reshape(-1), 4) * 4 + np.tile(np.arange(4), self.pl.cand.size))
        pe = charge * p.gain[chan]
        mt = jnp.where(counts > 0, tsum / jnp.where(counts > 0, counts, 1.0), 0.0)
        out = dict(arrivals=counts, charge=charge, pe=pe, time_rel=mt + p.t0[chan], clamped=clamped,
                   length=ch.length, hit=ch.hit)
        if self.thresholds is not None:
            out["p_detect"] = p_detect(pe, self.thresholds)
        return out

    def __call__(self, theta, params, dp=None, du=None, check=True):
        """Expected response per (line, candidate, SiPM) [L, K, 4]: ``arrivals`` expected photons at the SiPM,
        ``charge`` expected SiPM charge, ``pe`` = charge x gain, ``time`` mean arrival time + t0 [ns] (float64, host
        time origin added back), ``p_detect`` with thresholds; ``length``, ``hit`` [L, K] the chords (with
        ``boundary="soft"``, through the bars grown by ``pad``: a line up to ``pad`` outside a bar counts as a hit);
        ``clamped`` (as ``response.expected``). In slots of channels a reflector sector does not simulate, arrivals,
        charge and pe are zero (time is the slot's time origin plus t0). ``check``: raise unless the plan's
        candidates cover ``theta``, ``dp``, ``du`` (:func:`chords.covers`); :meth:`traced` does not check, so a fit
        checks its steps itself."""
        if check:
            import jax.numpy as jnp
            if not C.covers(self.L, self.pl, B.bars(self.L, theta, jnp.float64), dp, du, self.pad):
                raise ValueError("the geometry or line offsets move further than the plan's margin: re-plan with a "
                                 "larger margin")
        t_rel = self.t_line - self.t_ref[::4]                                     # [pairs] line t0 - t_ref
        o = self._fn(theta, tuple(params), dp, du, self._fixed, t_rel, self.sipm_ratio)
        out = {k: (v.reshape(self.shape) if getattr(v, "ndim", 0) == 1 and v.shape[0] == self.n_slots else v)
               for k, v in o.items() if k != "time_rel"}
        out["time"] = (np.asarray(o["time_rel"], np.float64) + self.t_ref).reshape(self.shape)
        return out

    def traced(self, theta, params, dp=None, du=None):
        """The jitted response without host post-processing (for jax.grad / jax.jacfwd): the dict of [slots] arrays,
        ``time_rel`` the mean time relative to each slot's ``t_ref``."""
        t_rel = self.t_line - self.t_ref[::4]
        return self._fn(theta, tuple(params), dp, du, self._fixed, t_rel, self.sipm_ratio)
