"""Per-SiPM hit-pattern likelihood of measured lines through a moved CRV geometry, with every line's offsets profiled.

Each line of a :class:`chords.LinePlan` has, per (candidate bar, SiPM) slot, an observation: **seen**, a selected pulse
inside the line's time gate with charge ``q`` (PE), or **silent**. The likelihood of the pattern is a function of the
geometry ``theta`` (:class:`bars.AlignParams`), the response (:class:`response.expected.ExpectedParams`, with per-sector
light-yield and threshold nuisances) and four offsets per line, through the expected PE of each slot
(:class:`expected.ChordResponse`):

    m       = log E[PE]                                                    (floored at ``pe_floor``)
    v       = sigma_0^2 + excess exp(-m),   log q ~ Normal(m - v / 2, sqrt(v))  (the log-normal mean match; ``jensen``)
    seen    with probability Phi((log q - log threshold[sector] - tau[sector]) / w)  (w = ``threshold_width``;
            w = 0: the hard cut, allowed only when no threshold floats: a floated hard threshold has no interior optimum)
    + a passing background pulse in the gate with probability ``p_bkg`` (log-normal ``bkg_mu_logq``, ``bkg_log_sigma_q``)

per slot ``hepsimlib.likelihood.censored.censored_charge_nll`` (the charge-only form of the censored crossing likelihood
of ``objective.ex_expected`` and K2's rows). Time is used only to gate the pulses (:func:`observe`), not fitted.

Approximations, for data: the slots are independent given the line, so the energy-deposit fluctuation the SiPMs of one
bar share is left out (it widens the seen-charge spread and correlates the silent slots of a layer); a signal and a
background pulse in one slot count as the signal, while :func:`observe` keeps the larger pulse; the selection below is
"any live slot seen" per layer, which the reconstruction's coincidence (adjacency, timing, its own threshold) only
approximates. The soft threshold stands for the reconstruction's pulse-height threshold seen in charge: the
reconstruction's own cut must lie well below the model's turn-on, since :func:`observe` applies no charge cut.

**Selection.** A line enters the sample because its event had a coincidence: at least ``k`` of the layers of each
required sector fired. The likelihood is conditional on it: the NLL of a line gets ``+ log P(selection)``, with a
layer firing when any of its live slots is seen (``1 - prod P(silent)``) and the k-of-n probability from
``hepsimlib.likelihood.coincidence`` (layers independent given the line).

**Lines.** The plan's lines are the measured lines. Each line moves by four nuisances ``nu`` in a frame transverse to its
direction (:func:`line_frame`): two offsets of its plan point (mm) and two direction changes (mrad) about that point
(the plan's directions must be unit vectors). They are profiled
per line: the objective is a sum over lines, each line's term depends on the shared parameters and its own four
offsets, so the fit is block-arrow (``hepsimlib.fit.blockfit``: exact Hessian blocks from Hessian-vector products, Schur
elimination). An optional Gaussian prior on the offsets (``prior_sigma``: one width for both point offsets, one for both
direction changes, since the transverse frame has no physical orientation) keeps directions the CRV does not measure
finite.

The candidate bars of each line are fixed by the plan: every step must stay inside its margin
(:func:`chords.covers`); :meth:`PatternLikelihood.fit` checks the result and raises if it does not.

**Response for fits.** The damped Newton steps test themselves on the NLL against a quadratic model, so the response
must be smooth: build it with ``boundary="soft"`` and substeps shorter than its width (the default ``nsub="nominal"``,
0.1 mm, with the default 0.15 mm width). The substep sum (``boundary=True``) jumps where a strip face or fibre hole
crosses a substep midpoint; the fractional sum is continuous but loses light like the square root of the depth where a
line grazes a fibre hole or a rounded corner, an unbounded slope that a silent slot pushes its line onto and the fit
stops at (fits from different starts then end in different points). Also ``sipm="linear"`` with
:meth:`expected.ChordResponse.freeze_sipm` (derivatives through the full SiPM scan do not fit in memory; re-freeze at
the result with ``fit(refreeze=1)``). The fit's matrix is the generalized Gauss-Newton one
(:meth:`PatternLikelihood.objective`): the response is differentiated once, the likelihood of its PE exactly twice.

Usage::

    resp = expected.ChordResponse(L, pl, cfg, scfg, tables, pmap, t0=t0, beta=beta, dedx=dedx,
                                  boundary="soft", sipm="linear")
    resp.freeze_sipm(theta0, params0)
    obs = observe(resp, line_event, pulses, t_expected=resp(theta0, params0)["time"], window=(-20.0, 30.0))
    glob = Globals(L, params0, align=[("gap", (0, 0)), ("gap", (0, 1))], yield_sectors=[0], threshold_sectors=[0])
    lik = PatternLikelihood(resp, obs, ChargeModel(np.log(thresholds), threshold_width=0.15), glob,
                            coincidence={"EX": 3})
    res = lik.fit(np.zeros(glob.size), refreeze=1)   # hepsimlib.fit.blockfit.BlockFitResult; res.cov: shared
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..response import expected as EXP
from . import bars as B
from . import chords as C

MRAD = 1e-3
N_LINE = 4                       # line offsets: two transverse point offsets (mm), two direction changes (mrad)
FIT_TOL = 1e-3                   # PatternLikelihood.fit: the Newton decrement (NLL units) at convergence
_YIELD = EXP.ExpectedParams._fields.index("yield_per_mev")


class Observations(NamedTuple):
    """Per (line, candidate, SiPM) slot [L, K, 4]: ``seen`` (a selected in-gate pulse), ``logq`` its log PE (0 where
    silent) and ``live`` (the slots the likelihood reads: a valid candidate, a simulated SiPM, a live channel)."""
    seen: np.ndarray
    logq: np.ndarray
    live: np.ndarray


class ChargeModel(NamedTuple):
    """The per-slot charge model (module docstring). ``log_threshold`` [n_sectors] the log PE threshold of each
    sector; ``threshold_width`` the width of the turn-on in log charge (0: hard cut); ``p_bkg`` a scalar or [L, K, 4]
    probability in [0, 1) of a passing background pulse in the gate per slot. With ``p_bkg = 0`` a seen slot of a bar
    the line misses (no light, ``pe`` at ``pe_floor``) costs a large constant with no gradient back towards the bar:
    start a fit within the soft padding of the seen bars, or give ``p_bkg > 0``."""
    log_threshold: object
    sigma0: float = 0.1
    excess: float = 1.0
    jensen: bool = True
    p_bkg: object = 0.0
    bkg_mu_logq: float = 0.0
    bkg_log_sigma_q: float = 0.0
    pe_floor: float = 1e-6
    threshold_width: float = 0.0


def simulated_slots(resp) -> np.ndarray:
    """[L, K, 4] bool: the slots the response simulates (a valid candidate and a SiPM its sector reads out)."""
    sim = np.zeros(resp.n_slots, bool)
    for r in resp.rows.values():
        sim[r["slot"]] = True
    return sim.reshape(resp.shape)


def observe(resp, line_event, pulses, t_expected, window, *, live_channels=None, recentre=None) -> Observations:
    """Observations of the plan's lines from reconstructed pulses.

    ``line_event`` [L] the event of each line; ``pulses`` a mapping with arrays ``event``, ``bar``, ``sipm`` (0-3,
    the SiPM of the bar), ``pe`` and ``time`` (ns); ``t_expected`` [L, K, 4] the expected time per slot (for example
    ``resp(theta0, params0)["time"]``); ``window`` (lo, hi): a pulse is in the gate when ``lo <= time - t_expected
    <= hi``. A slot is seen when it has an in-gate pulse; its charge is the largest in-gate pulse's. Pulses in bars
    that are not a line's candidates are not read. ``live_channels`` [4 n_bars] bool (default all live).
    ``recentre`` (ns, optional): first shift each line's gate by the median of ``time - t_expected`` over its pulses
    on live slots within ``recentre`` of the expectation (lines whose time is known only roughly, e.g. from a cluster
    time). A bar that is a candidate of two lines of one event cannot tell their pulses apart: its slots are not live
    for either line."""
    pl, L = resp.pl, resp.L
    nl, K = pl.cand.shape
    nb = L.geom.nbars
    line_event = np.asarray(line_event, np.int64)
    if line_event.shape != (nl,):
        raise ValueError("line_event must have one entry per line")
    key = (line_event[:, None] * nb + pl.cand).astype(np.int64)            # [L, K]
    uk, nk = np.unique(key[pl.valid], return_counts=True)
    shared = pl.valid & np.isin(key, uk[nk > 1])                           # [L, K] a bar two lines of one event cross
    use = pl.valid & ~shared
    live = simulated_slots(resp) & use[:, :, None]
    if live_channels is not None:
        chan = pl.cand[:, :, None] * 4 + np.arange(4)
        live = live & np.asarray(live_channels, bool)[chan]
    sipm_all = np.asarray(pulses["sipm"], np.int64)
    if sipm_all.size and (sipm_all.min() < 0 or sipm_all.max() > 3):
        raise ValueError("pulses['sipm'] must be the SiPM of the bar, 0-3")
    if np.shape(t_expected) != tuple(resp.shape):
        raise ValueError(f"t_expected must be {tuple(resp.shape)}")
    kv = key[use]
    if kv.size == 0:
        return Observations(np.zeros(resp.shape, bool), np.zeros(resp.shape), live)
    order = np.argsort(kv)
    ks = kv[order]
    flat = np.flatnonzero(use.reshape(-1))[order]                          # slot pairs in key order
    ev = np.asarray(pulses["event"], np.int64)
    pk = ev * nb + np.asarray(pulses["bar"], np.int64)
    i = np.searchsorted(ks, pk)
    hit = (i < ks.size) & (ks[np.minimum(i, ks.size - 1)] == pk)
    pair = flat[np.minimum(i, ks.size - 1)][hit]
    sipm = sipm_all[hit]
    pe = np.asarray(pulses["pe"], np.float64)[hit]
    t = np.asarray(pulses["time"], np.float64)[hit]
    slot = pair * 4 + sipm
    on = live.reshape(-1)[slot]
    dt = t - np.asarray(t_expected, np.float64).reshape(-1)[slot]
    if recentre is not None:
        line = pair // K
        near = (np.abs(dt) <= recentre) & on & (pe > 0)
        ln, d = line[near], dt[near]
        order = np.lexsort((d, ln))
        ln, d = ln[order], d[order]
        first = np.searchsorted(ln, np.arange(nl))
        count = np.bincount(ln, minlength=nl)
        lo = first + np.maximum(count - 1, 0) // 2
        hi = first + count // 2
        shift = np.where(count > 0, 0.5 * (d[np.minimum(lo, d.size - 1)] + d[np.minimum(hi, d.size - 1)])
                         if d.size else 0.0, 0.0)
        dt = dt - shift[line]
    gate = (dt >= window[0]) & (dt <= window[1]) & (pe > 0)
    best = np.full(nl * K * 4, -np.inf)
    np.maximum.at(best, slot[gate], np.log(pe[gate]))
    seen = np.isfinite(best).reshape(nl, K, 4)
    return Observations(seen & live, np.where(seen & live, best.reshape(nl, K, 4), 0.0), live)


class Globals:
    """The shared parameters of a fit and how they enter: ``align`` a sequence of (AlignParams field, index) whose
    values are added to ``theta0`` (mm or mrad); ``yield_sectors`` sector indices whose ``yield_per_mev`` is scaled by
    ``exp(g)``; ``threshold_sectors`` sector indices whose log threshold is shifted by ``g`` (``tau``). The vector is
    ``[align..., log yield..., tau...]``; :attr:`names` names its entries."""

    def __init__(self, L, params0, theta0=None, align=(), yield_sectors=(), threshold_sectors=()):
        self.L = L
        self.params0 = EXP.ExpectedParams(*(np.asarray(v, np.float64) for v in params0))
        self.theta0 = B.AlignParams.zeros(L) if theta0 is None else B.AlignParams(*(np.asarray(v, np.float64)
                                                                                    for v in theta0))
        fields = B.AlignParams._fields
        self.align = [(fields.index(f), tuple(int(x) for x in np.atleast_1d(i))) for f, i in align]
        for f, i in self.align:
            self._check(fields[f], i)
        self.yield_sectors = [int(s) for s in yield_sectors]
        self.threshold_sectors = [int(s) for s in threshold_sectors]
        for s in self.yield_sectors + self.threshold_sectors:
            if not 0 <= s < L.n_sectors:
                raise ValueError(f"sector {s} out of range (0-{L.n_sectors - 1})")
        names = L.geom.sector_names
        self.names = ([f"{fields[f]}[{','.join(map(str, i))}]" for f, i in self.align]
                      + [f"log_yield[{names[s]}]" for s in self.yield_sectors]
                      + [f"tau[{names[s]}]" for s in self.threshold_sectors])

    def _check(self, field, i):
        """One entry per axis of the field, inside the field and inside the sector's own modules (JAX drops
        out-of-range updates silently, and a short index would move a whole row)."""
        shape = np.shape(getattr(self.theta0, field))
        if len(i) != len(shape) or any(not 0 <= x < n for x, n in zip(i, shape)):
            raise ValueError(f"{field}{list(i)}: needs one index per axis of {list(shape)}, inside it")
        if field in ("module_offset", "module_rotation", "gap"):
            nm = int(self.L.n_modules[i[0]]) - (1 if field == "gap" else 0)
            if i[1] >= nm:
                raise ValueError(f"{field}{list(i)}: sector {i[0]} has {nm} {'gaps' if field == 'gap' else 'modules'}")

    @property
    def size(self):
        return len(self.names)

    def split(self, g):
        """(AlignParams, ExpectedParams, tau [n_sectors]) in ``g``'s dtype (JAX)."""
        import jax.numpy as jnp
        dt = g.dtype
        th = [jnp.asarray(v, dt) for v in self.theta0]
        k = 0
        for f, i in self.align:
            th[f] = th[f].at[i].add(g[k])
            k += 1
        p = [jnp.asarray(v, dt) for v in self.params0]
        for s in self.yield_sectors:
            p[_YIELD] = p[_YIELD].at[s].multiply(jnp.exp(g[k]))
            k += 1
        tau = jnp.zeros(self.L.n_sectors, dt)
        for s in self.threshold_sectors:
            tau = tau.at[s].add(g[k])
            k += 1
        return B.AlignParams(*th), EXP.ExpectedParams(*p), tau


def line_frame(u) -> np.ndarray:
    """[L, 2, 3] orthonormal directions transverse to each line direction ``u`` [L, 3] (float64)."""
    u = np.asarray(u, np.float64)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    ref = np.eye(3)[np.argmin(np.abs(u), axis=1)]
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(u, e1)
    return np.stack([e1, e2], axis=1)


def line_offsets(frame, nu):
    """(dp [L, 3] mm, du [L, 3]) of the line offsets ``nu`` [L, 4]: point offsets nu[:, 0:2] (mm) and direction
    changes nu[:, 2:4] (mrad) along the frame's two transverse directions (JAX or NumPy)."""
    xp = np if isinstance(nu, np.ndarray) else __import__("jax.numpy", fromlist=["x"])
    fr = xp.asarray(frame, nu.dtype)
    dp = nu[:, 0:1] * fr[:, 0] + nu[:, 1:2] * fr[:, 1]
    du = (nu[:, 2:3] * fr[:, 0] + nu[:, 3:4] * fr[:, 1]) * MRAD
    return dp, du


class Coincidence:
    """The k-of-n layer selection of each required sector, per line: ``required`` {sector name: k}. Layer groups are
    built from the plan's candidates and the live slots; a line without ``k`` layers that can fire in a required sector
    is refused (it could not have been selected): the caller drops such lines first, including lines whose only bars
    in a required layer are shared with another line of the event (``observe`` marks those slots not live)."""

    def __init__(self, L, pl, live, required):
        g = L.geom
        names = list(g.sector_names)
        sec = g.sector[pl.cand]                                            # [L, K]
        lay = g.layer[pl.cand]
        self.groups = []
        for name, k in required.items():
            s = names.index(name)
            layers = np.unique(g.layer[g.sector == s])
            M = np.stack([(sec == s)[:, :, None] & (lay == l)[:, :, None] & live for l in layers], -1)
            M = M.reshape(M.shape[0], -1, len(layers))                     # [L, K * 4, n_layers]
            reach = M.any(1).sum(1)
            if np.any(reach < k):
                bad = np.flatnonzero(reach < k)
                raise ValueError(f"{bad.size} line(s) reach fewer than {k} layers of {name} (first: {bad[:5].tolist()})")
            self.groups.append((name, int(k), M.astype(np.float64)))

    def log_p(self, log_silent):
        """log P(selection) [L] from the per-slot log P(silent) [L, K, 4] (JAX)."""
        import jax.numpy as jnp
        from hepsimlib.likelihood.coincidence import p_at_least_k
        x = log_silent.reshape(log_silent.shape[0], -1)
        out = jnp.zeros(x.shape[0], x.dtype)
        for _, k, M in self.groups:
            miss = jnp.sum(jnp.asarray(M, x.dtype) * x[:, :, None], axis=1)  # [L, n_layers] log P(layer silent)
            p_fire = -jnp.expm1(miss)
            pk = p_at_least_k(p_fire, np.full(x.shape[0], k))
            out = out + jnp.log(jnp.maximum(pk, jnp.finfo(x.dtype).tiny))
        return out


class PatternLikelihood:
    """The per-line NLL of :class:`Observations` under a :class:`expected.ChordResponse` (module docstring).

    ``glob``: :class:`Globals`; ``model``: :class:`ChargeModel`; ``coincidence``: {sector name: k} or None (no
    selection term); ``prior_sigma`` [4] Gaussian prior widths of the line offsets (mm, mm, mrad, mrad; None or inf:
    none). The dtype is the response's."""

    def __init__(self, resp, obs, model, glob, *, coincidence=None, prior_sigma=None):
        self.resp, self.obs, self.model, self.glob = resp, obs, model, glob
        self.dtype = resp.dtype
        pl, L = resp.pl, resp.L
        un = np.linalg.norm(np.asarray(pl.u, np.float64), axis=1)
        if np.any(np.abs(un - 1) > 1e-9):
            raise ValueError("the plan's line directions must be unit vectors (the direction offsets are in mrad)")
        if glob.threshold_sectors and not model.threshold_width > 0:
            raise ValueError("a floated threshold needs a soft turn-on (ChargeModel.threshold_width > 0)")
        pb = np.asarray(model.p_bkg, np.float64)
        if np.any(pb < 0) or np.any(pb >= 1):
            raise ValueError("ChargeModel.p_bkg must lie in [0, 1)")
        self.frame = line_frame(pl.u)
        self.sector = L.geom.sector[pl.cand][:, :, None] * np.ones((1, 1, 4), np.int64)   # [L, K, 4]
        self.coinc = None if not coincidence else Coincidence(L, pl, obs.live, coincidence)
        if prior_sigma is None:
            self.prior_w = None
        else:
            s = np.asarray(prior_sigma, np.float64)
            if s.shape != (N_LINE,) or np.any(s <= 0) or s[0] != s[1] or s[2] != s[3]:
                raise ValueError("prior_sigma: 4 positive widths, equal in pairs (point, point, direction, direction); "
                                 "hold an offset with fit_blocks' fixed_blocks instead of a zero width")
            self.prior_w = np.where(np.isfinite(s), 1.0 / np.where(np.isfinite(s), s, 1.0) ** 2, 0.0)
        self.n_lines = pl.cand.shape[0]

    def line_pe(self, g, nu):
        """Expected PE per slot [L, K, 4] (JAX, traced in ``g`` and ``nu``): the response, the inner map of the
        Gauss-Newton fit."""
        theta, params, _ = self.glob.split(g)
        dp, du = line_offsets(self.frame, nu)
        return self.resp.traced(theta, params, dp, du)["pe"].reshape(self.resp.shape)

    def slot_terms(self, g, nu, pe=None):
        """(NLL per slot [L, K, 4] of the observations, log P(silent) per slot), zero on slots that are not live;
        ``pe`` [L, K, 4] defaults to :meth:`line_pe`."""
        import jax.numpy as jnp
        from hepsimlib.likelihood.censored import censored_charge_nll
        md = self.model
        _, _, tau = self.glob.split(g)
        if pe is None:
            pe = self.line_pe(g, nu)
        dt = pe.dtype
        floor = jnp.asarray(md.pe_floor, dt)
        m = jnp.log(jnp.where(pe > floor, pe, floor))
        v = md.sigma0 ** 2 + md.excess * jnp.exp(-m)
        mu_q = m - 0.5 * v if md.jensen else m
        lsq = 0.5 * jnp.log(v)
        lthr = jnp.asarray(np.asarray(md.log_threshold, np.float64)[self.sector], dt) + tau[self.sector]
        kw = dict(p_bkg=jnp.asarray(md.p_bkg, dt), bkg_mu_logq=jnp.asarray(md.bkg_mu_logq, dt),
                  bkg_log_sigma_q=jnp.asarray(md.bkg_log_sigma_q, dt),
                  threshold_width=jnp.asarray(md.threshold_width, dt))
        live = jnp.asarray(self.obs.live)
        nll = censored_charge_nll(mu_q, lsq, lthr, self.obs.seen, jnp.asarray(self.obs.logq, dt), **kw)
        log_silent = -censored_charge_nll(mu_q, lsq, lthr, np.zeros(self.obs.seen.shape, bool), None, **kw)
        return jnp.where(live, nll, 0.0), jnp.where(live, log_silent, 0.0)

    def line_nll(self, g, nu, pe=None):
        """NLL per line [L] (JAX, traced in ``g`` [glob.size] and ``nu`` [L, 4], the response's dtype); ``pe`` as
        :meth:`slot_terms`."""
        import jax.numpy as jnp
        nll, log_silent = self.slot_terms(g, nu, pe)
        out = jnp.sum(nll.reshape(nll.shape[0], -1), axis=1)
        if self.coinc is not None:
            out = out + self.coinc.log_p(log_silent)
        if self.prior_w is not None:
            out = out + 0.5 * jnp.sum(jnp.asarray(self.prior_w, nu.dtype) * nu * nu, axis=1)
        return out

    def objective(self, hessian="gauss-newton"):
        """(terms, value) for ``hepsimlib.fit.blockfit.fit_blocks`` over the shared parameters and the line blocks.

        ``hessian="gauss-newton"`` (default): ``gauss_newton_objective`` with the response (:meth:`line_pe`) as the
        inner map, differentiated once in forward mode, and the charge, coincidence and prior terms as the outer
        NLL, differentiated exactly. The response's own second derivatives are not the model's: its tables are
        multilinear (no curvature between knots, none of the kinks), and with ``boundary=True`` or ``"fractional"``
        its strip-face, hole and fibre crossings enter through ``stop_gradient`` boundary terms whose first
        derivatives only are exact (``"soft"``, the fits' choice, has none). ``"exact"``:
        ``jax_objective``, the traced Hessian of the whole NLL (for tests on smooth toys). The compiled functions
        hold the response's frozen SiPM factor as a constant: build them again after ``freeze_sipm``."""
        from hepsimlib.fit.blockfit import gauss_newton_objective, jax_objective
        if hessian == "exact":
            return jax_objective(self.line_nll, dtype=self.dtype)
        if hessian != "gauss-newton":
            raise ValueError("hessian must be 'gauss-newton' or 'exact'")
        return gauss_newton_objective(self.line_pe, lambda pe, g, nu: self.line_nll(g, nu, pe), dtype=self.dtype)

    def covers(self, g, nu):
        """True when the plan's candidates cover the geometry and line offsets of ``(g, nu)`` (:func:`chords.covers`)."""
        import jax.numpy as jnp
        theta, _, _ = self.glob.split(jnp.asarray(g, jnp.float64))
        dp, du = line_offsets(self.frame, np.asarray(nu, np.float64))
        return C.covers(self.resp.L, self.resp.pl, B.bars(self.resp.L, theta, jnp.float64), dp, du, self.resp.pad)

    def fit(self, g0, nu0=None, hessian="gauss-newton", refreeze=0, **kw):
        """``hepsimlib.fit.blockfit.fit_blocks`` from ``g0`` [glob.size] and ``nu0`` [L, 4] (default zeros) with the
        matrix of :meth:`objective`; keyword arguments go to it (``value_noise`` defaults to 1e-3 for a float32
        response; ``tol``, the Newton decrement at convergence, to ``FIT_TOL``: a decrement of 1e-3 leaves each
        parameter within about 0.05 sigma of the optimum, while a smaller one is often below what a step can verify,
        the NLL summing thousands of substep terms). Raises when the result leaves the plan's margin (re-plan with a
        larger one). The fits need a smooth response, ``boundary="soft"`` with substeps shorter than the soft width
        (module docstring).

        ``refreeze`` (a frozen ``sipm="linear"`` response): that many more passes, each re-freezing the SiPM factor
        at the last result (:meth:`expected.ChordResponse.freeze_sipm`) and fitting again from it, so that the
        model near the optimum is the full SiPM model (the factor is frozen per slot, and slots whose light changes
        by tens of percent move it by up to a few percent; after one re-freeze the second pass moves the optimum
        little, and the linear PE there stays within about 1e-3 of the full model's)."""
        import jax.numpy as jnp
        from hepsimlib.fit.blockfit import fit_blocks
        if refreeze and getattr(self.resp, "sipm", None) != "linear":
            raise ValueError("refreeze needs a sipm='linear' response")
        nu0 = np.zeros((self.n_lines, N_LINE)) if nu0 is None else np.asarray(nu0, np.float64)
        kw.setdefault("value_noise", 1e-3 if np.dtype(self.dtype) == np.float32 else 0.0)
        kw.setdefault("tol", FIT_TOL)
        g = np.asarray(g0, np.float64)
        for k in range(int(refreeze) + 1):
            if k:
                theta, params, _ = self.glob.split(jnp.asarray(res.theta, self.dtype))
                dp, du = line_offsets(self.frame, jnp.asarray(res.nu, self.dtype))
                self.resp.freeze_sipm(theta, params, dp, du)
                g, nu0 = res.theta, res.nu
            # built per pass: the compiled objective holds the response's frozen factor as a constant
            terms, value = self.objective(hessian)
            res = fit_blocks(terms, value, g, nu0, **kw)
            if not self.covers(res.theta, res.nu):
                raise ValueError("the fitted geometry or line offsets leave the plan's margin: re-plan with a larger "
                                 "margin")
        return res


def simulate(lik, g, nu, rng):
    """Observations drawn from the likelihood's own model at ``(g, nu)`` (seen with the turn-on probability, the charge of
    a seen slot from the signal or the background, as the model says), with the live slots of ``lik.obs``: toy data
    for closure tests of the likelihood itself. The coincidence selection is not applied (see :func:`selected`)."""
    import jax.numpy as jnp
    from scipy import stats
    md = lik.model
    theta, params, tau = lik.glob.split(jnp.asarray(g, lik.dtype))
    dp, du = line_offsets(lik.frame, jnp.asarray(nu, lik.dtype))
    pe = np.asarray(lik.resp.traced(theta, params, dp, du)["pe"], np.float64).reshape(lik.resp.shape)
    m = np.log(np.maximum(pe, md.pe_floor))
    v = md.sigma0 ** 2 + md.excess * np.exp(-m)
    mu_q = m - 0.5 * v if md.jensen else m
    sq = np.sqrt(v)
    lthr = np.asarray(md.log_threshold, np.float64)[lik.sector] + np.asarray(tau, np.float64)[lik.sector]
    w = float(md.threshold_width)
    lq_sig = rng.normal(mu_q, sq)
    sig = lq_sig + w * rng.normal(size=pe.shape) >= lthr                  # passes the (soft) threshold
    pb = np.broadcast_to(np.asarray(md.p_bkg, np.float64), pe.shape)
    bkg = ~sig & (rng.random(pe.shape) < pb)
    # a passing background pulse: s = x + w eps ~ N(mu_b, sb^2 + w^2) truncated at the threshold (drawn from the upper
    # tail with isf, exact far out), then x given s
    mb, sb = float(md.bkg_mu_logq), float(np.exp(md.bkg_log_sigma_q))
    st = np.hypot(sb, w)
    s_b = mb + st * stats.norm.isf(rng.uniform(size=pe.shape) * stats.norm.sf((lthr - mb) / st))
    c = sb * sb / (st * st)
    lq_bkg = mb + c * (s_b - mb) + (sb * w / st) * rng.normal(size=pe.shape)
    seen = (sig | bkg) & lik.obs.live
    logq = np.where(sig, lq_sig, np.where(bkg, lq_bkg, 0.0))
    return Observations(seen, np.where(seen, logq, 0.0), lik.obs.live.copy())


def selected(obs, coinc):
    """[L] bool: the lines whose observations pass the k-of-n layer selection of :class:`Coincidence` ``coinc``."""
    x = obs.seen.reshape(obs.seen.shape[0], -1).astype(np.float64)
    ok = np.ones(x.shape[0], bool)
    for _, k, M in coinc.groups:
        fired = np.einsum("lsn,ls->ln", M, x) > 0
        ok &= fired.sum(1) >= k
    return ok
