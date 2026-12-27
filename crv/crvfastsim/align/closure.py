"""Fits of CRV alignment parameters from measured lines and their pulses, and the closure harness around them.

**Fit** (:func:`fit_lines`): straight lines in the Mu2e frame (one per event) and the pulses of their events go
through the plan of candidate bars (``align.chords``), the expected response on the traced chords
(``align.expected.ChordResponse``), the observations per SiPM slot and the hit-pattern likelihood with the lines
profiled (``align.pattern``). What is fitted is a :class:`FitSpec`: alignment entries (``AlignParams`` field, sector,
index), per-sector light-yield and threshold nuisances, the charge model, the coincidence selection, the line prior,
the time gate, the plan's margin and capacity, the substep rule and the dtype. Lines that reach no bar, and lines the
selection cannot have accepted (fewer layers in reach than required, or an observed pattern that fails it), are
dropped before the fit and counted. The result is a JSON-ready dict.

**Closure harness.**
- :func:`replica_of`: a stable replica number per event id (a hash, not array order), so that two samples of the same
  events (a nominal and a moved geometry run with common random numbers) split into the same replicas, and the paired
  difference cancels the statistical fluctuation of the sample.
- :func:`paired_response`: per parameter, the mean of ``fit(moved) - fit(nominal)`` over paired replicas divided by
  the injected value, with its standard error.
- :func:`summarize`: bias, its error, pull mean and pull standard deviation over the converged replicas, against a
  truth.
- :func:`width_bias`: the bias of the soft-membership model (``boundary="soft"``, the fits' default) from the same
  replicas fitted at two soft widths (it grows like the width squared).
- :func:`forecast`: the information of the shared parameters at a point with the lines profiled: the block Hessians
  averaged over toy observations drawn from the model (``pattern.simulate``; with a selection, each toy line redrawn
  until it passes, and the selection term in the likelihood, as in the fit), then profiled once. An Asimov-style
  Fisher forecast of the errors before any run, and the weak directions of the information.

Inputs on disk: a lines NPZ (``event`` [n], ``p`` [n, 3] a point of each line, ``u`` [n, 3] its direction, optional
``t0``, ``beta``, ``dedx``), a pulses NPZ (``event``, ``bar``, ``sipm`` 0-3, ``pe``, ``time``), a spec JSON and a counters
file. :func:`lines_from_crvline` converts ``objective.crvline`` fits (detector frame) to the lines NPZ.

CLI::

    python -m crvfastsim.align.closure fit SPEC LINES PULSES COUNTERS OUT [--replica i --n-replicas n] [--dtype f]
    python -m crvfastsim.align.closure fit ... --soft-width w2                 # the same replicas at a second width
    python -m crvfastsim.align.closure summarize OUT RESULT... [--truth JSON] [--nominal RESULT...]
    python -m crvfastsim.align.closure summarize OUT RESULT... --width-pair RESULT_AT_W2...
    python -m crvfastsim.align.closure forecast SPEC LINES COUNTERS OUT [--toys n] [--dtype f]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import bars as B
from . import chords as C
from . import pattern as PT

ALIGN_GLOBAL = ("common_offset",)                    # AlignParams fields without a sector index


@dataclass
class FitSpec:
    """What a fit fits and how (module docstring). ``align``: entries ``[field, sector, *index]`` (``[field,
    *index]`` for ``common_offset``), e.g. ``["gap", "EX", 0]``; ``yield_sectors`` / ``threshold_sectors``: sector
    names; ``threshold_pe``: {sector: threshold in PE} for every sector; ``threshold_width``: the threshold's turn-on
    width in log charge (> 0 when a threshold floats); ``coincidence``: {sector: k} (empty: no selection term);
    ``prior_sigma``: line-offset prior (mm, mm, mrad, mrad; null for none); ``window``: the time gate (ns) around the
    expected slot time after re-centring each line on its pulses within ``recentre`` ns (null: no re-centring);
    ``sipm``: the SiPM model of the response, "frozen" (the linear response times the full model's per-slot factor at
    nominal, ``ChordResponse.freeze_sipm``; the default), "linear" (no factor) or "full" (the recovery scan: exact,
    but its gradients cost ~50 MB per slot); ``boundary``: the response's substep membership, "soft" (the default:
    smooth, over ``soft_width`` mm, default ``expected_jax.SOFT_WIDTH_MM``, with ``nsub`` substeps shorter than that:
    what the fit's damped steps need; ``expected`` module docstring), "fractional" (continuous, but with unbounded
    slopes where a line grazes a fibre hole or a rounded corner, at which fits can stall), true (the sampled chain's
    substep sum, which jumps where a face or hole crosses a substep midpoint) or false; ``hessian``: the fit's
    matrix, "gauss-newton" (the default: the response differentiated once, ``PatternLikelihood.objective``) or
    "exact"; ``refreeze``: with ``sipm="frozen"``, that many more passes re-freezing the factor at the result and
    fitting again (``PatternLikelihood.fit``)."""
    align: list
    yield_sectors: list = field(default_factory=list)
    threshold_sectors: list = field(default_factory=list)
    threshold_pe: dict = field(default_factory=dict)
    threshold_width: float = 0.15
    sigma0: float = 0.1
    excess: float = 1.0
    jensen: bool = True
    p_bkg: float = 1e-3
    bkg_pe: float = 2.0
    bkg_sigma_log: float = 0.5
    coincidence: dict = field(default_factory=dict)
    prior_sigma: list = None
    window: list = field(default_factory=lambda: [-20.0, 40.0])
    recentre: float = 200.0
    margin: float = 15.0
    capacity: int = 32
    nsub: object = "nominal"
    interpolation: str = "linear"
    dtype: str = "float64"
    value_noise: float = None
    p_mu: float = 3000.0
    sipm: str = "frozen"
    boundary: object = "soft"
    soft_width: float = None
    hessian: str = "gauss-newton"
    refreeze: int = 1

    @classmethod
    def from_json(cls, path_or_dict):
        d = path_or_dict
        if not isinstance(d, dict):
            with open(d) as stream:
                d = json.load(stream)
        return cls(**d)

    def to_json(self):
        return asdict(self)

    def align_entries(self, L):
        """[(field, index tuple)] of :class:`pattern.Globals` from the named entries."""
        names = list(L.geom.sector_names)
        out = []
        for e in self.align:
            f = e[0]
            if f in ALIGN_GLOBAL:
                out.append((f, tuple(int(i) for i in e[1:])))
            else:
                out.append((f, (names.index(e[1]), *(int(i) for i in e[2:]))))
        return out


@dataclass
class Inputs:
    """The response inputs of a fit: ResponseConfig, SiPMConfig, {name: LookupTable}, the SiPM photon map and the
    nominal :class:`response.expected.ExpectedParams`."""
    cfg: object
    scfg: object
    tables: dict
    pmap: object
    params0: object

    @classmethod
    def nominal(cls, geom, config=None):
        """The configured response (``response_config``: ``config`` a JSON path, or the nominal one)."""
        from .. import response_config
        from ..response import expected as EXP
        from ..response import photons as PH
        from ..response import sipm
        chain = response_config.build(response_config.parse(config))
        params0 = EXP.params_from_config(chain.response, chain.sipm, geom, np.zeros(4 * geom.nbars))
        return cls(chain.response, chain.sipm, PH.load_tables(chain.response), sipm.photon_map(), params0)


def load_lines(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def load_pulses(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in ("event", "bar", "sipm", "pe", "time")}


def lines_from_crvline(out, detector_z0_mm, *, event=None, ok=None):
    """Lines NPZ content (Mu2e frame) from ``objective.crvline`` fits (detector frame, ``x(y) = x0 + sx (y - Y_REF)``,
    ``z(y) = z0 + sz (y - Y_REF)``): points at ``y = Y_REF``, downward unit directions, ``t0`` the event's EX cluster
    time (``feat["t_EX"]``; 0 where it is missing: the fit's ``recentre`` must then cover the event time); ``event``
    the event ids (default the fit's event index); ``ok`` (default ``okz & okx``) the events with both projections
    fitted. The lines are fitted from nominal bar centres: with a line prior the alignment is pulled towards nominal
    by that prior."""
    from ..objective import crvline as CL
    from ..objective import k2_forecast as K2
    ok = np.asarray(out["okz"] & out["okx"], bool) if ok is None else np.asarray(ok, bool)
    ev = np.arange(out["nev"]) if event is None else np.asarray(event)
    x0, z0 = np.asarray(out["x0"], float)[ok], np.asarray(out["z0"], float)[ok]
    sx, sz = np.asarray(out["sx"], float)[ok], np.asarray(out["sz"], float)[ok]
    p = np.stack([x0 + K2.DET_X_OFFSET, np.full(x0.size, CL.Y_REF), z0 + detector_z0_mm], 1)
    u = -np.stack([sx, np.ones_like(sx), sz], 1)
    t_ex = np.asarray(out.get("feat", {}).get("t_EX", np.zeros(len(ok))), float)[ok]
    return dict(event=ev[ok], p=p, u=u / np.linalg.norm(u, axis=1, keepdims=True),
                t0=np.where(np.isfinite(t_ex), t_ex, 0.0))


def _beta_dedx(n, p_mu):
    from ..design.optics import dedx_polystyrene
    from ..response import photons as PH
    mass = PH.particle_props(np.array([13]))[0][0]
    beta = PH.beta_of(np.full(n, p_mu), np.full(n, p_mu), np.full(n, mass))
    return beta, np.full(n, dedx_polystyrene(p_mu))


def _reach_ok(L, pl, required):
    g = L.geom
    names = list(g.sector_names)
    ok = np.ones(pl.cand.shape[0], bool)
    for name, k in required.items():
        s = names.index(name)
        sec, lay = g.sector[pl.cand], g.layer[pl.cand]
        layers = np.unique(g.layer[g.sector == s])
        n = sum((pl.valid & (sec == s) & (lay == l)).any(1) for l in layers)
        ok &= n >= k
    return ok


def _observed_ok(L, pl, seen, required):
    """[L] bool: the lines whose seen slots fire at least ``k`` layers of each required sector (also implies that
    many live layers, so :class:`pattern.Coincidence` accepts them)."""
    g = L.geom
    names = list(g.sector_names)
    ok = np.ones(pl.cand.shape[0], bool)
    any_seen = seen.any(-1)                                                # [L, K]
    for name, k in required.items():
        s = names.index(name)
        sec, lay = g.sector[pl.cand], g.layer[pl.cand]
        n = sum((any_seen & (sec == s) & (lay == l)).any(1) for l in np.unique(g.layer[g.sector == s]))
        ok &= n >= k
    return ok


def build(spec, L, lines, pulses, inputs, *, dtype=None, observed_selection=True):
    """(PatternLikelihood, info) for ``lines`` (dict of the lines NPZ) and ``pulses``. ``info``: the counts of lines
    given, dropped by reach (no bar, or fewer layers than the selection needs) and by the observed selection, and
    fitted. ``observed_selection=False`` keeps lines whose pulses fail the selection (a forecast, which has none)."""
    from . import expected as AE
    dtype = spec.dtype if dtype is None else dtype
    if spec.sipm not in ("frozen", "full", "linear"):
        raise ValueError(f"sipm must be 'frozen', 'linear' or 'full', not {spec.sipm!r}")
    ev = np.asarray(lines["event"])
    if np.unique(ev).size != ev.size:
        raise ValueError("one line per event: the observations and the selection are per event")
    keep = np.arange(len(lines["event"]))
    info = dict(n_lines=int(keep.size), dropped_reach=0, dropped_selection=0)
    pl = C.plan(L, np.asarray(lines["p"]), np.asarray(lines["u"]), margin=spec.margin, capacity=spec.capacity)
    ok = pl.valid.any(1)
    if spec.coincidence:
        ok &= _reach_ok(L, pl, spec.coincidence)
    info["dropped_reach"] = int((~ok).sum())
    keep = keep[ok]
    if keep.size == 0:
        raise ValueError("no line reaches the bars the spec needs")
    for attempt in range(2):                    # a second pass only when the observed selection drops lines
        sub = {k: np.asarray(v)[keep] for k, v in lines.items()}
        n = keep.size
        pl = C.plan(L, sub["p"], sub["u"], margin=spec.margin, capacity=spec.capacity)
        beta, dedx = _beta_dedx(n, spec.p_mu)
        resp = AE.ChordResponse(L, pl, inputs.cfg, inputs.scfg, inputs.tables, inputs.pmap,
                                t0=sub.get("t0", np.zeros(n)), beta=sub.get("beta", beta), dedx=sub.get("dedx", dedx),
                                dtype=dtype, interpolation=spec.interpolation, nsub=spec.nsub,
                                sipm="full" if spec.sipm == "full" else "linear", boundary=spec.boundary,
                                soft_width=spec.soft_width)
        if spec.sipm == "frozen":
            resp.freeze_sipm(B.AlignParams.zeros(L), inputs.params0)
        t_exp = resp(B.AlignParams.zeros(L), inputs.params0)["time"]
        obs = PT.observe(resp, sub["event"], pulses, t_exp, spec.window, recentre=spec.recentre)
        if attempt == 0 and spec.coincidence and observed_selection:
            # dropping lines can only make shared bars live again (more seen slots), so the kept lines still pass
            ok = _observed_ok(L, pl, obs.seen, spec.coincidence)
            info["dropped_selection"] = int((~ok).sum())
            if not ok.any():
                raise ValueError("no line's pulses pass the selection (check the time gate and the pulses' times)")
            if not ok.all():
                keep = keep[ok]
                continue
        break
    names = list(L.geom.sector_names)
    glob = PT.Globals(L, inputs.params0, align=spec.align_entries(L),
                      yield_sectors=[names.index(s) for s in spec.yield_sectors],
                      threshold_sectors=[names.index(s) for s in spec.threshold_sectors])
    missing = [n for n in names if n not in spec.threshold_pe]
    if missing:
        raise ValueError(f"threshold_pe has no entry for sector(s) {missing}")
    thr = np.array([np.log(spec.threshold_pe[n]) for n in names])
    model = PT.ChargeModel(thr, spec.sigma0, spec.excess, spec.jensen, spec.p_bkg, np.log(spec.bkg_pe),
                           np.log(spec.bkg_sigma_log), threshold_width=spec.threshold_width)
    lik = PT.PatternLikelihood(resp, obs, model, glob, coincidence=spec.coincidence or None,
                               prior_sigma=spec.prior_sigma)
    info.update(n_fit=int(keep.size), n_seen=int(obs.seen.sum()), n_live=int(obs.live.sum()), lines=keep)
    if observed_selection and info["n_seen"] == 0:
        raise ValueError("no slot is seen: check the time gate, t0 and the pulses' times")
    return lik, info


def result_dict(lik, res, info, seconds):
    cov = res.cov
    err = np.sqrt(np.diag(cov)) if cov is not None else np.full(res.theta.size, np.nan)
    return dict(names=lik.glob.names, theta=res.theta.tolist(), errors=err.tolist(),
                cov=None if cov is None else cov.tolist(), nll=res.nll, converged=bool(res.converged),
                message=res.message, iterations=int(res.iterations), rejected_steps=int(res.rejected_steps),
                dtype=np.dtype(lik.dtype).name, seconds=seconds, boundary=lik.resp.boundary,
                soft_width=lik.resp.soft_width if lik.resp.boundary == "soft" else None,
                **{k: v for k, v in info.items() if k != "lines"})


def fit_lines(spec, L, lines, pulses, inputs, *, g0=None, dtype=None):
    """Fit ``spec`` to the lines and pulses (module docstring); the JSON-ready result."""
    t = time.perf_counter()
    lik, info = build(spec, L, lines, pulses, inputs, dtype=dtype)
    vn = spec.value_noise
    if vn is None:
        vn = 1e-3 if np.dtype(lik.dtype) == np.float32 else 0.0
    res = lik.fit(np.zeros(lik.glob.size) if g0 is None else np.asarray(g0, float), value_noise=vn,
                  hessian=spec.hessian, refreeze=spec.refreeze if spec.sipm == "frozen" else 0)
    return result_dict(lik, res, info, time.perf_counter() - t)


def replica_of(event, n_replicas, seed=0):
    """Stable replica number [n] in 0..n_replicas-1 of each event id (splitmix64 of ``event ^ seed``)."""
    with np.errstate(over="ignore"):
        x = (np.asarray(event, np.uint64) ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF)) + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(n_replicas)).astype(np.int64)


def select_replica(lines, replica, n_replicas, seed=0):
    if not (n_replicas >= 1 and 0 <= replica < n_replicas):
        raise ValueError(f"replica {replica} of {n_replicas}")
    m = replica_of(lines["event"], n_replicas, seed) == replica
    return {k: np.asarray(v)[m] for k, v in lines.items()}


def _names(results):
    names = results[0]["names"]
    for r in results[1:]:
        if r["names"] != names:
            raise ValueError(f"results with different parameters: {names} and {r['names']}")
    return names


def _values(names, d, what):
    d = d or {}
    unknown = sorted(set(d) - set(names))
    if unknown:
        raise ValueError(f"{what} names {unknown} are not parameters of the fit ({names})")
    return np.array([d.get(k, 0.0) for k in names], float)


def _usable(r):
    return bool(r.get("converged", True)) and np.all(np.isfinite(np.asarray(r.get("errors", r["theta"]), float)))


def summarize(results, truth=None):
    """Per parameter over replica results (dicts of :func:`fit_lines`; those not converged or without errors are
    left out and counted): mean, its error, and with ``truth`` (dict name -> value, missing names 0, unknown names an
    error) the bias and its error, the pull mean and the pull standard deviation."""
    names = _names(results)
    use = [r for r in results if _usable(r)]
    if not use:
        raise ValueError("no converged result with finite errors")
    th = np.array([r["theta"] for r in use], float)
    er = np.array([r["errors"] for r in use], float)
    n = th.shape[0]
    out = dict(names=names, n=n, n_given=len(results), n_left_out=len(results) - n,
               mean=th.mean(0).tolist(), sem=(th.std(0, ddof=1) / np.sqrt(n)).tolist() if n > 1 else None,
               mean_error=er.mean(0).tolist())
    if truth is not None:
        t = _values(names, truth, "truth")
        pull = (th - t) / er
        out.update(truth=t.tolist(), bias=(th.mean(0) - t).tolist(),
                   bias_over_sigma=((th.mean(0) - t) / er.mean(0)).tolist(),
                   pull_mean=pull.mean(0).tolist(), pull_std=pull.std(0, ddof=1).tolist() if n > 1 else None)
    return out


def _replica_key(r):
    if r.get("replica") is None:
        raise ValueError("paired results need their replica (fit with --replica and --n-replicas)")
    return (r.get("seed", 0), r.get("n_replicas"), r["replica"])


def paired_response(moved, nominal, injected):
    """Per parameter: the mean of ``fit(moved) - fit(nominal)`` over the replicas both have (paired on ``(seed,
    n_replicas, replica)``; pairs with a result not converged are left out and counted) divided by ``injected``
    (dict name -> value; parameters with no injection report the mean shift; unknown names an error), with standard
    errors."""
    names = _names(list(moved) + list(nominal))
    nm = {_replica_key(r): r for r in nominal}
    mv = {_replica_key(r): r for r in moved}
    if len(nm) != len(nominal) or len(mv) != len(moved):
        raise ValueError("a replica appears twice")
    keys = sorted(set(mv) & set(nm))
    pairs = [(mv[k], nm[k]) for k in keys if _usable(mv[k]) and _usable(nm[k])]
    if not pairs:
        raise ValueError("no paired replicas")
    d = np.array([a["theta"] for a, _ in pairs], float) - np.array([b["theta"] for _, b in pairs], float)
    n = d.shape[0]
    inj = _values(names, injected, "injected")
    mean = d.mean(0)
    sem = d.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(mean.shape, np.nan)
    scale = np.where(inj != 0, inj, 1.0)
    return dict(names=names, n=n, n_unpaired=len(set(mv) ^ set(nm)), n_left_out=len(keys) - n,
                injected=inj.tolist(), shift=mean.tolist(), shift_sem=sem.tolist(),
                response=np.where(inj != 0, mean / scale, np.nan).tolist(),
                response_sem=np.where(inj != 0, sem / np.abs(scale), np.nan).tolist())


def width_bias(at_w, at_w2):
    """The soft-membership bias of fits at width ``w`` (``at_w``) from the same replicas fitted at a second width
    ``w2`` (``at_w2``; paired on their replica, as :func:`paired_response`). The soft model blurs a curved boundary by
    about ``w^2 / radius`` (``align.expected``), so a fit's bias from it grows like ``w^2``: with the paired shift
    ``D = fit(w2) - fit(w)``, the bias at ``w`` is ``D w^2 / (w2^2 - w^2)`` (``D / 3`` for ``w2 = 2 w``), relative to
    the hard-edged model the sample was made with. Per parameter: the shift, the bias and their standard errors, and
    the bias over the mean fit error at ``w`` of the paired replicas. The ``w^2`` scaling is assumed: fit with substeps
    well under both widths (a quadrature error of the soft edge does not scale so), or check it with a third width.
    The pairs must share the dtype and the fitted line count."""
    widths = []
    for rs in (at_w, at_w2):
        ws = {r.get("soft_width") for r in rs}
        if len(ws) != 1 or None in ws:
            raise ValueError("each set needs one soft width (results of boundary='soft' fits), not "
                             f"{sorted(map(str, ws))}")
        widths.append(float(ws.pop()))
    w, w2 = widths
    if w == w2:
        raise ValueError(f"the two sets have the same soft width {w}")
    pr = paired_response(at_w2, at_w, {})
    names = pr["names"]
    nw = {_replica_key(r): r for r in at_w}
    n2 = {_replica_key(r): r for r in at_w2}
    keys = [k for k in sorted(set(nw) & set(n2)) if _usable(nw[k]) and _usable(n2[k])]
    for k in keys:
        for f_ in ("dtype", "n_fit"):
            if nw[k].get(f_) != n2[k].get(f_):
                raise ValueError(f"replica {k}: the two widths' fits differ in {f_} ({nw[k].get(f_)} and "
                                 f"{n2[k].get(f_)})")
    err = np.array([nw[k]["errors"] for k in keys], float).mean(0)
    f = w * w / (w2 * w2 - w * w)
    bias, sem = np.array(pr["shift"]) * f, np.array(pr["shift_sem"]) * abs(f)
    return dict(names=names, n=pr["n"], n_unpaired=pr["n_unpaired"], n_left_out=pr["n_left_out"], soft_width=w,
                soft_width_2=w2, shift=pr["shift"], shift_sem=pr["shift_sem"], bias=bias.tolist(),
                bias_sem=sem.tolist(), bias_over_sigma=(bias / err).tolist())


def _selected_toy(lik, g, nu, rng, max_rounds=200):
    """Toy observations of every line, each line redrawn until its pattern passes the likelihood's selection."""
    obs = PT.simulate(lik, g, nu, rng)
    if lik.coinc is None:
        return obs
    seen, logq = obs.seen.copy(), obs.logq.copy()
    todo = ~PT.selected(obs, lik.coinc)
    for _ in range(max_rounds):
        if not todo.any():
            return PT.Observations(seen, logq, obs.live)
        o = PT.simulate(lik, g, nu, rng)
        take = todo & PT.selected(o, lik.coinc)
        seen[take], logq[take] = o.seen[take], o.logq[take]
        todo &= ~take
    raise ValueError(f"{int(todo.sum())} line(s) did not pass the selection in {max_rounds} draws")


def forecast(lik, g, nu=None, *, n_toys=10, seed=0):
    """Information of the shared parameters at ``(g, nu)`` with the lines profiled: the fit's Gauss-Newton block
    matrices (selection term and prior included; their average over toys is the Fisher information, the dropped
    curvature of the response having zero mean) averaged over ``n_toys`` toy observations drawn from the model (each
    line redrawn until it passes the selection), then profiled once. Dict with ``info``, ``cov``, ``errors`` and the
    weak directions."""
    from hepsimlib.fit import fisher
    from hepsimlib.fit.blockfit import gauss_newton_terms
    if n_toys < 1:
        raise ValueError("n_toys must be at least 1")
    g = np.asarray(g, float)
    nu = np.zeros((lik.n_lines, PT.N_LINE)) if nu is None else np.asarray(nu, float)
    rng = np.random.default_rng(seed)
    H_tt = H_tn = H_nn = 0.0
    for _ in range(n_toys):
        obs = _selected_toy(lik, g, nu, rng)
        toy = PT.PatternLikelihood(lik.resp, obs, lik.model, lik.glob)
        toy.coinc, toy.prior_w = lik.coinc, lik.prior_w        # the fit's selection term and prior (same live slots)
        bt = gauss_newton_terms(toy.line_pe, lambda pe, g_, nu_, t=toy: t.line_nll(g_, nu_, pe), g, nu,
                                dtype=lik.dtype)
        H_tt, H_tn, H_nn = H_tt + bt.H_tt / n_toys, H_tn + bt.H_tn / n_toys, H_nn + bt.H_nn / n_toys
    S, _ = fisher.profile_blocks(H_tt, H_tn, H_nn)
    cov = fisher.covariance(S)
    w = fisher.weak_directions(S, lik.glob.names)
    return dict(names=lik.glob.names, info=np.asarray(S).tolist(), cov=np.asarray(cov).tolist(),
                errors=fisher.errors(cov).tolist(), weak=w if isinstance(w, (dict, list)) else str(w),
                n_toys=n_toys, dtype=np.dtype(lik.dtype).name)


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


_EMPTY = dict(event=np.zeros(0, np.int64), bar=np.zeros(0, np.int64), sipm=np.zeros(0, np.int64), pe=np.zeros(0),
              time=np.zeros(0))


def _read(path):
    with open(path) as stream:
        return json.load(stream)


def _write(path, obj):
    with open(path, "w") as stream:
        json.dump(_jsonable(obj), stream, indent=2)
        stream.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit a spec to lines and pulses")
    for a in ("spec", "lines", "pulses", "counters", "out"):
        f.add_argument(a)
    f.add_argument("--config", help="response configuration JSON (default: the nominal one)")
    f.add_argument("--replica", type=int)
    f.add_argument("--n-replicas", type=int)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--dtype", choices=("float64", "float32"))
    f.add_argument("--soft-width", type=float, help="the spec's soft_width, overridden (e.g. a width-bias refit)")
    s = sub.add_parser("summarize", help="bias and pulls over replica results, or a paired response")
    s.add_argument("out")
    s.add_argument("results", nargs="+")
    s.add_argument("--truth", help="JSON {name: value}")
    s.add_argument("--nominal", nargs="+", help="paired nominal results (paired on their replica): the response")
    s.add_argument("--width-pair", nargs="+", help="the same replicas fitted at a second soft width: the soft bias")
    c = sub.add_parser("forecast", help="toy-averaged information of the spec at nominal")
    for a in ("spec", "lines", "counters", "out"):
        c.add_argument(a)
    c.add_argument("--config")
    c.add_argument("--toys", type=int, default=10)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--dtype", choices=("float64", "float32"))
    args = ap.parse_args(argv)
    if args.cmd == "fit" and (args.replica is None) != (args.n_replicas is None):
        ap.error("--replica and --n-replicas go together")
    if args.cmd == "summarize" and args.width_pair and args.truth:
        ap.error("--width-pair takes no --truth (the bias is from the two widths)")
    if args.cmd == "summarize":
        res = [_read(p) for p in args.results]
        truth = _read(args.truth) if args.truth else None
        if args.nominal and args.width_pair:
            ap.error("--nominal and --width-pair are separate summaries")
        if args.width_pair:
            _write(args.out, width_bias(res, [_read(p) for p in args.width_pair]))
        elif args.nominal:
            nom = [_read(p) for p in args.nominal]
            _write(args.out, paired_response(res, nom, truth or {}))
        else:
            _write(args.out, summarize(res, truth))
        return 0
    import jax
    jax.config.update("jax_enable_x64", True)
    from .. import geometry
    spec = FitSpec.from_json(args.spec)
    L = B.layout(geometry.find_counters(args.counters))
    inputs = Inputs.nominal(L.geom, args.config)
    lines = load_lines(args.lines)
    if args.cmd == "fit":
        if args.replica is not None:
            lines = select_replica(lines, args.replica, args.n_replicas, args.seed)
        if args.dtype:
            spec.dtype = args.dtype
        if args.soft_width is not None:
            if spec.boundary != "soft":
                ap.error(f"--soft-width needs a spec with boundary 'soft', not {spec.boundary!r}")
            spec.soft_width = args.soft_width
        out = fit_lines(spec, L, lines, load_pulses(args.pulses), inputs)
        out.update(spec=spec.to_json(), replica=args.replica, n_replicas=args.n_replicas, seed=args.seed)
        _write(args.out, out)
        return 0
    # forecast: toy observations need only the live slots; no pulses are read (the reach drop applies)
    if args.dtype:
        spec.dtype = args.dtype
    lik, info = build(spec, L, lines, _EMPTY, inputs, observed_selection=False)
    out = forecast(lik, np.zeros(lik.glob.size), n_toys=args.toys, seed=args.seed)
    out.update(spec=spec.to_json(), n_lines=info["n_lines"], n_fit=info["n_fit"],
               dropped_reach=info["dropped_reach"])
    _write(args.out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
