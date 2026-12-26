"""Fits of CRV alignment parameters from measured lines and their pulses, and the closure harness around them.

**Fit** (:func:`fit_lines`): straight lines in the Mu2e frame (one per event) and the pulses of their events go
through the plan of candidate bars (``align.chords``), the expected response on the traced chords
(``align.expected.ChordResponse``), the observations per SiPM slot and the hit-pattern likelihood with the lines
profiled (``align.pattern``). What is fitted is a :class:`FitSpec`: alignment entries (``AlignParams`` field, sector,
index), per-sector light-yield and threshold nuisances, the charge model, the coincidence selection, the line prior,
the time gate, the plan's margin and capacity, the substep rule and the dtype. Lines the selection cannot have
accepted (fewer layers in reach than required, or an observed pattern that fails it) are dropped before the fit and
counted. The result is a JSON-ready dict.

**Closure harness.**
- :func:`replica_of`: a stable replica number per event id (a hash, not array order), so that two samples of the same
  events (a nominal and a moved geometry run with common random numbers) split into the same replicas, and the paired
  difference cancels the statistical fluctuation of the sample.
- :func:`paired_response`: per parameter, the mean of ``fit(moved) - fit(nominal)`` over paired replicas divided by
  the injected value, with its standard error.
- :func:`summarize`: bias, its error, pull mean and pull standard deviation over replicas, against a truth.
- :func:`forecast`: the information of the shared parameters at a point (lines profiled), averaged over toy
  observations drawn from the model (``pattern.simulate``): an Asimov-style Fisher forecast of the errors before any
  run, and the weak directions of the information.

Inputs on disk: a lines NPZ (``event`` [n], ``p`` [n, 3] a point of each line, ``u`` [n, 3] its direction, optional
``t0``, ``beta``, ``dedx``), a pulses NPZ (``event``, ``bar``, ``sipm`` 0-3, ``pe``, ``time``), a spec JSON and a counters
file. :func:`lines_from_crvline` converts ``objective.crvline`` fits (detector frame) to the lines NPZ.

CLI::

    python -m crvfastsim.align.closure fit SPEC LINES PULSES COUNTERS OUT [--replica i --n-replicas n] [--dtype f]
    python -m crvfastsim.align.closure summarize OUT RESULT... [--truth JSON] [--nominal RESULT...]
    python -m crvfastsim.align.closure forecast SPEC LINES COUNTERS OUT [--toys n]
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
    """What a fit fits and how (module docstring). ``align``: entries ``[field, sector, *index]`` (``[field, *index]``
    for ``common_offset``), e.g. ``["gap", "EX", 0]``; ``yield_sectors`` / ``threshold_sectors``: sector names;
    ``threshold_pe``: {sector: threshold in PE}; ``coincidence``: {sector: k} (empty: no selection term);
    ``prior_sigma``: line-offset prior (mm, mm, mrad, mrad; null for none); ``window``: the time gate (ns) around the
    expected slot time after re-centring each line on its pulses within ``recentre`` ns (null: no re-centring)."""
    align: list
    yield_sectors: list = field(default_factory=list)
    threshold_sectors: list = field(default_factory=list)
    threshold_pe: dict = field(default_factory=dict)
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
    ``z(y) = z0 + sz (y - Y_REF)``): points at ``y = Y_REF``, downward unit directions; ``event`` the event ids
    (default the fit's event index); ``ok`` (default ``okz & okx``) the events with both projections fitted."""
    from ..objective import crvline as CL
    from ..objective import k2_forecast as K2
    ok = np.asarray(out["okz"] & out["okx"], bool) if ok is None else np.asarray(ok, bool)
    ev = np.arange(out["nev"]) if event is None else np.asarray(event)
    x0, z0 = np.asarray(out["x0"], float)[ok], np.asarray(out["z0"], float)[ok]
    sx, sz = np.asarray(out["sx"], float)[ok], np.asarray(out["sz"], float)[ok]
    p = np.stack([x0 + K2.DET_X_OFFSET, np.full(x0.size, CL.Y_REF), z0 + detector_z0_mm], 1)
    u = -np.stack([sx, np.ones_like(sx), sz], 1)
    return dict(event=ev[ok], p=p, u=u / np.linalg.norm(u, axis=1, keepdims=True), t0=np.zeros(x0.size))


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


def build(spec, L, lines, pulses, inputs, *, dtype=None):
    """(PatternLikelihood, info) for ``lines`` (dict of the lines NPZ) and ``pulses``. ``info``: the counts of lines
    given, dropped by reach and by the observed selection, and fitted."""
    from . import expected as AE
    dtype = spec.dtype if dtype is None else dtype
    keep = np.arange(len(lines["event"]))
    info = dict(n_lines=int(keep.size), dropped_reach=0, dropped_selection=0)
    if spec.coincidence:
        pl = C.plan(L, np.asarray(lines["p"])[keep], np.asarray(lines["u"])[keep], margin=spec.margin,
                    capacity=spec.capacity)
        ok = _reach_ok(L, pl, spec.coincidence)
        info["dropped_reach"] = int((~ok).sum())
        keep = keep[ok]
    for attempt in range(2):                    # a second pass only when the observed selection drops lines
        sub = {k: np.asarray(v)[keep] for k, v in lines.items()}
        n = keep.size
        pl = C.plan(L, sub["p"], sub["u"], margin=spec.margin, capacity=spec.capacity)
        beta, dedx = _beta_dedx(n, spec.p_mu)
        resp = AE.ChordResponse(L, pl, inputs.cfg, inputs.scfg, inputs.tables, inputs.pmap,
                                t0=sub.get("t0", np.zeros(n)), beta=sub.get("beta", beta), dedx=sub.get("dedx", dedx),
                                dtype=dtype, interpolation=spec.interpolation, nsub=spec.nsub)
        t_exp = resp(B.AlignParams.zeros(L), inputs.params0)["time"]
        obs = PT.observe(resp, sub["event"], pulses, t_exp, spec.window, recentre=spec.recentre)
        if attempt == 0 and spec.coincidence:
            ok = PT.selected(obs, PT.Coincidence(L, pl, obs.live, spec.coincidence))
            info["dropped_selection"] = int((~ok).sum())
            if not ok.all():
                keep = keep[ok]
                continue
        break
    names = list(L.geom.sector_names)
    glob = PT.Globals(L, inputs.params0, align=spec.align_entries(L),
                      yield_sectors=[names.index(s) for s in spec.yield_sectors],
                      threshold_sectors=[names.index(s) for s in spec.threshold_sectors])
    thr = np.array([np.log(spec.threshold_pe.get(n, 5.0)) for n in names])
    model = PT.ChargeModel(thr, spec.sigma0, spec.excess, spec.jensen, spec.p_bkg, np.log(spec.bkg_pe),
                           np.log(spec.bkg_sigma_log))
    lik = PT.PatternLikelihood(resp, obs, model, glob, coincidence=spec.coincidence or None,
                               prior_sigma=spec.prior_sigma)
    info.update(n_fit=int(keep.size), n_seen=int(obs.seen.sum()), n_live=int(obs.live.sum()), lines=keep)
    return lik, info


def result_dict(lik, res, info, seconds):
    cov = res.cov
    err = np.sqrt(np.diag(cov)) if cov is not None else np.full(res.theta.size, np.nan)
    return dict(names=lik.glob.names, theta=res.theta.tolist(), errors=err.tolist(),
                cov=None if cov is None else cov.tolist(), nll=res.nll, converged=bool(res.converged),
                message=res.message, iterations=int(res.iterations), rejected_steps=int(res.rejected_steps),
                dtype=np.dtype(lik.dtype).name, seconds=seconds,
                **{k: v for k, v in info.items() if k != "lines"})


def fit_lines(spec, L, lines, pulses, inputs, *, g0=None, dtype=None):
    """Fit ``spec`` to the lines and pulses (module docstring); the JSON-ready result."""
    t = time.perf_counter()
    lik, info = build(spec, L, lines, pulses, inputs, dtype=dtype)
    vn = spec.value_noise
    if vn is None:
        vn = 1e-3 if np.dtype(lik.dtype) == np.float32 else 0.0
    res = lik.fit(np.zeros(lik.glob.size) if g0 is None else np.asarray(g0, float), value_noise=vn)
    return result_dict(lik, res, info, time.perf_counter() - t)


def replica_of(event, n_replicas, seed=0):
    """Stable replica number [n] in 0..n_replicas-1 of each event id (splitmix64 of ``event ^ seed``)."""
    x = (np.asarray(event, np.uint64) ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF)) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(n_replicas)).astype(np.int64)


def select_replica(lines, replica, n_replicas, seed=0):
    m = replica_of(lines["event"], n_replicas, seed) == replica
    return {k: np.asarray(v)[m] for k, v in lines.items()}


def summarize(results, truth=None):
    """Per parameter over replica results (dicts of :func:`fit_lines`): mean, its error, and with ``truth`` (dict
    name -> value, missing names 0) the bias and its error, the pull mean and the pull standard deviation."""
    names = results[0]["names"]
    th = np.array([r["theta"] for r in results], float)
    er = np.array([r["errors"] for r in results], float)
    n = th.shape[0]
    out = dict(names=names, n=n, converged=int(sum(r["converged"] for r in results)),
               mean=th.mean(0).tolist(), sem=(th.std(0, ddof=1) / np.sqrt(n)).tolist() if n > 1 else None,
               mean_error=er.mean(0).tolist())
    if truth is not None:
        t = np.array([truth.get(k, 0.0) for k in names], float)
        pull = (th - t) / er
        out.update(truth=t.tolist(), bias=(th.mean(0) - t).tolist(),
                   bias_over_sigma=((th.mean(0) - t) / er.mean(0)).tolist(),
                   pull_mean=pull.mean(0).tolist(), pull_std=pull.std(0, ddof=1).tolist() if n > 1 else None)
    return out


def paired_response(moved, nominal, injected):
    """Per parameter: the mean of ``fit(moved) - fit(nominal)`` over paired replicas (equal-length lists of results,
    the same replica in the same position) divided by ``injected`` (dict name -> value; parameters with no injection
    report the mean shift), with standard errors."""
    names = moved[0]["names"]
    d = np.array([m["theta"] for m in moved], float) - np.array([n["theta"] for n in nominal], float)
    n = d.shape[0]
    inj = np.array([injected.get(k, 0.0) for k in names], float)
    mean = d.mean(0)
    sem = d.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(mean.shape, np.nan)
    scale = np.where(inj != 0, inj, 1.0)
    return dict(names=names, n=n, injected=inj.tolist(), shift=mean.tolist(), shift_sem=sem.tolist(),
                response=np.where(inj != 0, mean / scale, np.nan).tolist(),
                response_sem=np.where(inj != 0, sem / np.abs(scale), np.nan).tolist())


def forecast(lik, g, nu=None, *, n_toys=10, seed=0):
    """Information of the shared parameters at ``(g, nu)`` with the lines profiled, averaged over ``n_toys`` toy
    observations from the model; dict with ``info``, ``cov``, ``errors`` and the weak directions."""
    from hepsimlib.fit import fisher
    from hepsimlib.fit.blockfit import block_terms
    nu = np.zeros((lik.n_lines, PT.N_LINE)) if nu is None else np.asarray(nu, float)
    rng = np.random.default_rng(seed)
    S = 0.0
    for _ in range(n_toys):
        obs = PT.simulate(lik, g, nu, rng)
        toy = PT.PatternLikelihood(lik.resp, obs, lik.model, lik.glob, coincidence=None,
                                   prior_sigma=None if lik.prior_w is None else
                                   np.where(lik.prior_w > 0, 1 / np.sqrt(np.where(lik.prior_w > 0, lik.prior_w, 1)),
                                            np.inf))
        bt = block_terms(toy.line_nll, g, nu, dtype=lik.dtype)
        s, _ = fisher.profile_blocks(bt.H_tt, bt.H_tn, bt.H_nn)
        S = S + s / n_toys
    cov = fisher.covariance(S)
    w = fisher.weak_directions(S, lik.glob.names)
    return dict(names=lik.glob.names, info=np.asarray(S).tolist(), cov=np.asarray(cov).tolist(),
                errors=fisher.errors(cov).tolist(), weak=w if isinstance(w, (dict, list)) else str(w),
                n_toys=n_toys)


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
    s = sub.add_parser("summarize", help="bias and pulls over replica results, or a paired response")
    s.add_argument("out")
    s.add_argument("results", nargs="+")
    s.add_argument("--truth", help="JSON {name: value}")
    s.add_argument("--nominal", nargs="+", help="paired nominal results (same order): the injection response")
    c = sub.add_parser("forecast", help="toy-averaged information of the spec at nominal")
    for a in ("spec", "lines", "counters", "out"):
        c.add_argument(a)
    c.add_argument("--config")
    c.add_argument("--toys", type=int, default=10)
    c.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "summarize":
        res = [json.load(open(p)) for p in args.results]
        truth = json.load(open(args.truth)) if args.truth else None
        if args.nominal:
            nom = [json.load(open(p)) for p in args.nominal]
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
        out = fit_lines(spec, L, lines, load_pulses(args.pulses), inputs, dtype=args.dtype)
        out.update(spec=spec.to_json(), replica=args.replica, n_replicas=args.n_replicas, seed=args.seed)
        _write(args.out, out)
        return 0
    # forecast: toy observations need only the live slots; no pulses are read
    n = len(lines["event"])
    empty = dict(event=np.zeros(0, np.int64), bar=np.zeros(0, np.int64), sipm=np.zeros(0, np.int64),
                 pe=np.zeros(0), time=np.zeros(0))
    spec_nc = FitSpec(**{**spec.to_json(), "coincidence": {}})
    lik, info = build(spec_nc, L, lines, empty, inputs)
    out = forecast(lik, np.zeros(lik.glob.size), n_toys=args.toys, seed=args.seed)
    out.update(spec=spec.to_json(), n_lines=n)
    _write(args.out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
