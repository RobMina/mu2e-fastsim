"""Scratch diagnostics for the failing K2 slow tests (k2-dbg-scratch branch only; run by the dispatch workflow)."""
import sys
import time

import numpy as np

np.set_printoptions(linewidth=200, precision=5, suppress=False)
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
from crvfastsim.objective import k2_fit as F  # noqa: E402
from crvfastsim.objective import k2_forecast as K  # noqa: E402
from crvfastsim.objective import k2_marginal as M  # noqa: E402
import test_k2_marginal as T  # noqa: E402

NOM = K.Nominal()
t0_ = time.time()


def say(*a):
    print(f"[{time.time() - t0_:7.1f}s]", *a, flush=True)


def grad32():
    geom, lines, mg = T._closure_inputs(n=40)
    mp, layout, xt = T._problem_at(geom, lines, mg, lambda lay: F.truth_vector(lay, NOM, T.TRUTH, 0.1, 0.5,
                                                                                np.random.default_rng(2)))
    x = xt + np.random.default_rng(3).normal(0, 0.01, layout.n)
    rows = mp.rows
    pr = F.predictors(rows, layout, x)
    v64, _ = F.row_nll(rows, pr, NOM, "float64")
    v32, _ = F.row_nll(rows, pr, NOM, "float32")
    bad = ~np.isfinite(v32)
    say(f"rows {len(v32)}; non-finite float32 {bad.sum()} (seen {np.sum(bad & rows.seen)}); "
        f"non-finite float64 {np.sum(~np.isfinite(v64))}")
    say(f"float32 nan {np.isnan(v32).sum()}, +inf {np.isposinf(v32).sum()}, -inf {np.isneginf(v32).sum()}")
    for i in np.flatnonzero(bad)[:12]:
        say(f"row {i}: seen {rows.seen[i]} v64 {v64[i]:.6g} v32 {v32[i]} mu_q {pr['mu_q'][i]:.4g} "
            f"mu_t {pr['mu_t'][i]:.4g} lsq {pr['lsq'][i]:.4g} lst {pr['lst'][i]:.4g} lthr {pr['lthr'][i]:.4g} "
            f"logq {rows.logq[i]:.4g} tobs {rows.tobs[i]:.4g} lo {rows.lo[i]:.4g} hi {rows.hi[i]:.4g} "
            f"walk {pr['walk'][i]:.4g} lthr0 {rows.lthr0[i]:.4g}")
    ok = np.isfinite(v32)
    d = np.abs(v32 - v64)[ok]
    say(f"finite rows |v32 - v64|: max {d.max():.3g}, median {np.median(d):.3g}")
    f, g, _ = M.evaluate(mp, layout, x, NOM, dtype="float32", prior=T._prior())
    say(f"evaluate float32: nll {f}, gradient {'None' if g is None else 'ok'}")
    big = np.argsort(-np.abs(v32 - v64))[:5]
    for i in big:
        say(f"row {i}: seen {rows.seen[i]} v64 {v64[i]:.6g} v32 {v32[i]:.6g} mu_q {pr['mu_q'][i]:.4g} lsq {pr['lsq'][i]:.4g} "
            f"lthr {pr['lthr'][i]:.4g} logq {rows.logq[i]:.4g}")
    for dt in ("float32", "float64"):
        for sm in (False, True):
            try:
                T.test_marginal_gradient_matches_finite_differences(dt, sm)
                say(f"gradient test {dt} smooth={sm}: passed")
            except AssertionError as err:
                say(f"gradient test {dt} smooth={sm}: FAILED {err}")


def exactlen():
    from test_expected_mode import _config, _geometry as _ex_geometry, _table
    from test_k2_forecast import _lines as _ex_lines
    from crvfastsim.response import sipm
    geom, cfg, L = _ex_geometry(6), _config(), _table()
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    lines = _ex_lines(geom, 12, seed=21, slope=0.6)
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    mg = M.Marginal(sigma_mm=5.0, h_max_mm=2.0, strip_points=3, reach_mm=0.0)
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    pj, dj, tj = M._job_points(p, d, t0, nodes, jobs)
    idx = np.random.default_rng(0).permutation(len(pj))[:96]
    theta = np.zeros(F.G)
    theta[F.GI["EX.az"]] = 0.25
    out = []
    for ref in (F.Reference(), F.Reference(theta)):
        fw = F.Forward(geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, ref)
        out.append(fw.jobs(pj[idx], dj[idx], tj[idx], jobs["bar"][idx], along=jobs["along"][idx], chunk_steps=128,
                           exact_length=True))
    r0, r1 = out
    k0, k1 = r0["job"] * 4 * geom.nbars + r0["channel"], r1["job"] * 4 * geom.nbars + r1["channel"]
    common, i0, i1 = np.intersect1d(k0, k1, return_indices=True)
    mod = K.body_of_bar(geom)[r0["channel"][i0] // 4]
    dgeo = F.row_geometry(theta, mod)
    w0, w1 = r0["w"][i0], r0["w"][i0] + np.einsum("nk,nk->n", r0["aw"][i0], dgeo)
    f0, _ = F.clip_fraction(w0, r0["r"][i0], r0["hw"][i0])
    f1, _ = F.clip_fraction(w1, r0["r"][i0], r0["hw"][i0])
    ok = (f0 > 0.05) & (f1 > 0.05) & (r0["r"][i0] >= F.R_MIN_MM)
    clip = r0["kq"][i0] * (np.log(f1) - np.log(f0))
    a0, a1 = (F.chord_span(w, r0["r"][i0], r0["hw"][i0], r0["sd"][i0]) for w in (w0, w1))
    ds = np.stack([a1[0] - a0[0], a1[1] - a0[1]], 1)
    sterm = np.sum(r0["bq"][i0] * ds, 1)
    dq = np.einsum("nk,nk->n", r0["Dq"][i0][:, :F.NGR], dgeo)
    q_lin = r0["q"][i0] + dq + clip + sterm
    err = np.abs(q_lin - r1["q"][i1])
    terr = np.abs(r0["t"][i0] + np.einsum("nk,nk->n", r0["Dt"][i0][:, :F.NGR], dgeo) + np.sum(r0["bt"][i0] * ds, 1)
                  - r1["t"][i1])
    say(f"ok {ok.sum()}, q err max {err[ok].max():.4g}, t err max {terr[ok].max():.4g}")
    for j in np.argsort(-np.where(ok, err, -1))[:8]:
        say(f"err {err[j]:.4g} q0 {r0['q'][i0][j]:.5g} q1 {r1['q'][i1][j]:.5g} dq {dq[j]:.4g} clip {clip[j]:.4g} "
            f"sterm {sterm[j]:.4g} ds {ds[j]} bq {r0['bq'][i0][j]} sd {r0['sd'][i0][j]} w {w0[j]:.4g} r {r0['r'][i0][j]:.4g} "
            f"f0 {f0[j]:.4g} f1 {f1[j]:.4g} s0 {a0[0][j]:.3g},{a0[1][j]:.3g} s1 {a1[0][j]:.3g},{a1[1][j]:.3g}")


def _truth(lay):
    return F.truth_vector(lay, NOM, T.TRUTH, 0.1, 0.5, np.random.default_rng(2))


def _obs_seen(mp):
    n_obs = int(mp.obs.max()) + 1
    s = np.zeros(n_obs, bool)
    s[mp.obs] = mp.rows.seen
    ol = np.full(n_obs, -1)
    ol[mp.obs] = mp.line
    return s, ol


def _brute_nll(mp, layout, x):
    """Every (line, x node, z node) entry without pruning, by explicit loops over the nodes."""
    nd, la = mp.nodes, -np.log(mp.mg.p_accidental)
    seen_o, _ = _obs_seen(mp)
    R, E, DB, LW, EL = [], [], [], [], []
    e = 0
    for ln in range(mp.n_lines):
        ax = [np.flatnonzero((nd.line == ln) & (nd.axis == a)) for a in (0, 1)]
        ax = [a if len(a) else np.array([-1]) for a in ax]
        for i in ax[0]:
            for j in ax[1]:
                LW.append((nd.logw[i] if i >= 0 else 0.0) + (nd.logw[j] if j >= 0 else 0.0))
                EL.append(ln)
                for me, other in ((i, j), (j, i)):
                    if me < 0:
                        continue
                    rr = np.flatnonzero(mp.node == me)
                    R += list(rr)
                    E += [e] * len(rr)
                    DB += [nd.delta[other] if other >= 0 else 0.0] * len(rr)
                e += 1
    R, E, DB, LW, EL = map(np.asarray, (R, E, DB, LW, EL))
    pp = M._pair_problem(mp, R, DB)
    v, _ = F.row_nll(pp, F.predictors(pp, layout, x), NOM, "float64")
    v = M._mix(v, None, pp.seen, la)[0]
    base = np.where(pp.seen, la, 0.0)
    Tt = LW - np.bincount(E, v - base, e)
    from scipy.special import logsumexp
    tot = float(np.sum(mp.n_seen) * la)
    for ln in range(mp.n_lines):
        tot -= logsumexp(Tt[EL == ln])
    return tot, len(R), e


def _p_seen(mp, layout, x):
    """Per observation the model's P(seen) without accidentals: sum over the line's nodes of the weighted P(seen) of
    the observation's row there, the other axis' offset weighted likewise."""
    nd = mp.nodes
    n_obs = int(mp.obs.max()) + 1
    R, DB, W = [], [], []
    for r in range(len(mp.node)):
        i = mp.node[r]
        oth = np.flatnonzero((nd.line == nd.line[i]) & (nd.axis == 1 - nd.axis[i]))
        if len(oth):
            R += [r] * len(oth)
            DB += list(nd.delta[oth])
            W += list(np.exp(nd.logw[i] + nd.logw[oth]))
        else:
            R.append(r)
            DB.append(0.0)
            W.append(np.exp(nd.logw[i]))
    R, DB, W = map(np.asarray, (R, DB, W))
    pp = M._pair_problem(mp, R, DB)
    pp = pp._replace(seen=np.zeros(len(R), bool))
    v, _ = F.row_nll(pp, F.predictors(pp, layout, x), NOM, "float64")
    P = np.zeros(n_obs)
    np.add.at(P, mp.obs[R], W * (1 - np.exp(-v)))
    return P


def brute():
    import dataclasses
    names_of = lambda lay: np.array(lay.names())                                     # noqa: E731
    # 1. score at the truth on the closure-size problem (node-sampled pseudo-data, the model's own sampler)
    geom, lines, mg = T._closure_inputs()
    mp, layout, xt = T._problem_at(geom, lines, mg, _truth)
    nm = names_of(layout)
    for seed in (1, 2):
        if seed > 1:
            mp, layout, xt = T._problem_at(geom, lines, mg, _truth, seed=seed)
        f, g, H = M.evaluate(mp, layout, xt, NOM, info=True)
        dg = np.diag(H)
        z = g / np.sqrt(np.maximum(dg, 1e-300))
        o = np.argsort(-np.abs(z))[:12]
        say(f"seed {seed}: rows {len(mp.node)}, NLL {f:.3f}; |score z| > 4: {np.sum(np.abs(z) > 4)} of {len(z)}")
        say("   " + "; ".join(f"{nm[k]} z {z[k]:.3g} (H {dg[k]:.3g})" for k in o))
        k = F.GI["excess_noise"]
        for dx in (-0.2, 0.2, 0.5, 1.0, 2.0):
            x = xt.copy()
            x[k] += dx
            say(f"   excess_noise {x[k]:.3g}: NLL - NLL(truth) {M.evaluate(mp, layout, x, NOM)[0] - f:.4g}")
    # 2. the sampler's seen rate against the model's P(seen)
    geom, lines, mg = T._closure_inputs(n=30)
    mp, layout, xt = T._problem_at(geom, lines, mg, _truth)
    P = _p_seen(mp, layout, xt)
    N = 400
    cnt = np.zeros(len(P))
    rng = np.random.default_rng(11)
    for _ in range(N):
        cnt += M.sample(mp, layout, xt, NOM, rng)[0][:len(P)]
    fr = cnt / N
    z = (fr - P) / np.sqrt(np.maximum(P * (1 - P), 1e-4) / N)
    say(f"sampler: obs {len(P)}, max |z| {np.max(np.abs(z)):.3g}, mean z {np.mean(z):.3g}; "
        f"sum P {P.sum():.2f}, sum freq {fr.sum():.2f}")
    for k in np.argsort(-np.abs(z))[:8]:
        say(f"   obs {k}: freq {fr[k]:.4f} P {P[k]:.4f} z {z[k]:.3g}")
    # 3. evaluate against the brute sum (no pruning) on a few lines
    geom, lines, mg = T._closure_inputs(n=8)
    mg = dataclasses.replace(mg, log_cut=700.0)
    mp, layout, xt = T._problem_at(geom, lines, mg, _truth)
    for x in (xt, xt + np.random.default_rng(3).normal(0, 0.02, layout.n)):
        fe = M.evaluate(mp, layout, x, NOM)[0]
        fb, npair, ne = _brute_nll(mp, layout, x)
        say(f"evaluate {fe:.6f} brute {fb:.6f} diff {fe - fb:.3g} (pairs {npair}, entries {ne})")


def fjac():
    """Forward rows at a reference and at the reference moved by one geometry parameter: the actual q, t change
    against the row jacobian's prediction (non-exact rows, as the forward closure's fit uses)."""
    import test_k2_fit as TF
    from test_expected_mode import _config, _geometry, _table
    from crvfastsim.response import sipm
    from test_k2_forecast import _lines
    geom, cfg, L = _geometry(8), _config(), _table()
    pmap = TF._smooth_pmap()
    lines = _lines(geom, 200, seed=41)
    th0 = np.zeros(F.G)
    th0[F.GI["EX.az"]], th0[F.GI["EX.wy"]] = 0.15, 0.2
    args = (lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM)
    kw = dict(detector_z0_mm=0.0, chunk_steps=64, log=lambda *_: None)
    l0 = F.linearize(*args, F.Reference(th0), **kw)
    for name, dl in (("e_z", 0.02), ("e_z", 0.005), ("e_x", 0.02), ("EX.wy", 0.05), ("EX.az", 0.05),
                     ("EX0.dwidth", 0.05)):
        th = th0.copy()
        th[F.GI[name]] += dl
        l1 = F.linearize(*args, F.Reference(th), **kw)
        k, i0, i1 = np.intersect1d(l0.key, l1.key, return_indices=True)
        dgeo = F.row_geometry(th - th0, l0.module[i0])
        Dq, Dt = F.as_local(l0.Dq[i0], l0.module[i0]), F.as_local(l0.Dt[i0], l0.module[i0])
        pq = np.einsum("nk,nk->n", Dq[:, :F.NGR], dgeo)
        pt = np.einsum("nk,nk->n", Dt[:, :F.NGR], dgeo)
        aq, at = l1.q[i1] - l0.q[i0], l1.t[i1] - l0.t[i0]
        sq = float(np.dot(aq, pq) / max(np.dot(pq, pq), 1e-300))
        st = float(np.dot(at, pt) / max(np.dot(pt, pt), 1e-300))
        say(f"{name} +{dl}: rows {len(k)} (lost {len(l0.key) - len(k)}, new {len(l1.key) - len(k)}); "
            f"q: rms actual {np.sqrt(np.mean(aq**2)):.4g} rms pred {np.sqrt(np.mean(pq**2)):.4g} slope {sq:.3g} "
            f"rms resid {np.sqrt(np.mean((aq - pq)**2)):.4g} max {np.max(np.abs(aq - pq)):.4g}; "
            f"t: rms actual {np.sqrt(np.mean(at**2)):.4g} pred {np.sqrt(np.mean(pt**2)):.4g} slope {st:.3g} "
            f"resid {np.sqrt(np.mean((at - pt)**2)):.4g}")
        o = np.argsort(-np.abs(aq - pq))[:4]
        for m in o:
            say(f"     row {k[m]}: dq actual {aq[m]:.4g} pred {pq[m]:.4g}; dt actual {at[m]:.4g} pred {pt[m]:.4g}")


def unit():
    import test_k2_fit as TF
    for tau in (0.2, -0.15):
        TF.test_detection_information_of_unlit_rows_is_small(tau)
        TF.test_detection_information_matches_quadrature(tau)
    say("unit ok")


class _Stop(Exception):
    pass


def mdiverge():
    import sys as _s
    which = _s.argv[2] if len(_s.argv) > 2 else "continuous"
    geom, lines, mg = T._closure_inputs()
    orig = M.evaluate
    state = {"first": None}

    def ev(mp, layout, x, nom, **kw):
        out = orig(mp, layout, x, nom, **kw)
        f = out[0]
        if state["first"] is None and np.isfinite(f):
            state["first"] = f
            state["x0"] = np.array(x)
        if np.isfinite(f) and state["first"] is not None and f < state["first"] - 300:
            nm = np.array(layout.names())
            x0 = state["x0"]
            d = np.asarray(x) - x0
            o = np.argsort(-np.abs(d))[:15]
            say(f"NLL {f:.2f} (start {state['first']:.2f}); largest moves from the start:")
            for k in o:
                say(f"   {nm[k]:22s} {x0[k]: .5g} -> {x[k]: .5g}")
            rows = mp.rows
            pr = F.predictors(rows, layout, x)
            v, _ = F.row_nll(rows, pr, nom, "float64")
            pr0 = F.predictors(rows, layout, x0)
            v0, _ = F.row_nll(rows, pr0, nom, "float64")
            dv = v - v0
            say(f"rows {len(v)}: sum dv {dv.sum():.1f}; seen rows sum dv {dv[rows.seen].sum():.1f}; "
                f"unseen {dv[~rows.seen].sum():.1f}; min v {v.min():.3g}")
            for i in np.argsort(dv)[:10]:
                say(f"   row {i} seen {rows.seen[i]} v {v[i]:.4g} (start {v0[i]:.4g}) mu_q {pr['mu_q'][i]:.4g} "
                    f"lsq {pr['lsq'][i]:.4g} m {pr['m'][i]:.4g} mu_t {pr['mu_t'][i]:.4g} lst {pr['lst'][i]:.4g} "
                    f"lthr {pr['lthr'][i]:.4g} logq {rows.logq[i]:.4g} tobs {rows.tobs[i]:.4g} "
                    f"lo {rows.lo[i]:.4g} hi {rows.hi[i]:.4g} start mu_q {pr0['mu_q'][i]:.4g} lsq {pr0['lsq'][i]:.4g}")
            raise _Stop()
        return out

    M.evaluate = ev
    kw = dict(sampling=which)
    try:
        M.closure(lines, geom, None, None, None, None, NOM, mg, detector_z0_mm=0.0, truth_overrides=T.TRUTH,
                  seed=7, dtype="float64", prior=T._prior(), forward=T._fake_forward(geom), log=say, **kw)
        say("closure finished without the drop")
    except _Stop:
        pass


def exactlen2():
    T.test_forward_exact_length_predicts_a_geometry_move()
    say("exact-length test passes")


def fclose2():
    import test_k2_fit as TF
    TF.test_closure_through_the_forward("float64")
    say("forward closure passes")


def fclose3s():
    """fclose3 with the truth rotation at 0.03 (inside the forward's linear range)."""
    fclose3(az=0.03)


def fclose3(az=0.15):
    """The forward closure with its log: exact NLL at each reference (first scoring line of a pass), the moves per
    outer pass of the geometry and response parameters, and their errors."""
    import test_k2_fit as TF
    from test_expected_mode import _config, _geometry, _table
    from crvfastsim.response import sipm
    from test_k2_forecast import _lines
    geom, cfg, L = _geometry(8), _config(), _table()
    pmap = TF._smooth_pmap()
    lines = _lines(geom, 200, seed=41)
    prior = TF._geometry_prior(0.3, slope=2e-3)
    truth = {"EX0.log_atten": 0.05, "EX0.log_speed": -0.03, "EX.az": az, "EX.wy": 0.2,
             "log_sigma_log_pe": np.log(0.27), "walk": 0.7, "EX.log_threshold": 0.04}
    xs = []
    orig = F.scoring

    def scoring(prob, layout, x, *a, **k):
        r = orig(prob, layout, x, *a, **k)
        xs.append((np.asarray(x).copy(), np.asarray(r["x"]).copy(), np.sqrt(np.abs(np.diag(r["cov"])))))
        return r
    F.scoring = scoring
    c = F.closure(lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, detector_z0_mm=0.0,
                  truth_overrides=truth, seed=5, dtype="float64", chunk_steps=64, prior=prior,
                  log=lambda m: say(m) if ("outer" in m or "scoring 0" in m or "scoring 1:" in m
                                            or "lost" in m or "failed" in m) else None)
    F.scoring = orig
    names = list(c["fit"].get("names", [])) or None
    tr = c["truth"]
    for n in ("EX0.log_atten", "EX.wy", "EX.az", "e_z", "e_x", "EX0.dwidth"):
        i = F.GI[n] if n in F.GI else None
        if i is None:
            continue
        say(n + " truth %.4g: " % tr[i] + "  ".join("%.4g->%.4g (s %.3g)" % (a[i], b[i], s[i]) for a, b, s in xs))
    say("converged", c["fit"]["converged"], "shifts", np.round(c["fit"]["shifts"], 3).tolist())


def exactsym():
    """The exact-length test's move (EX.az) at +-size: max |q_lin - q| one-sided and of the symmetric half-difference
    (q(+) - q(-)) / 2 (curvature cancels), by row class."""
    from test_expected_mode import _config, _geometry as _ex_geometry, _table
    from test_k2_forecast import _lines as _ex_lines
    from test_k2_fit import _smooth_pmap
    from crvfastsim.response import sipm
    geom, cfg, L = _ex_geometry(6), _config(), _table()
    pmap = _smooth_pmap()
    lines = _ex_lines(geom, 12, seed=21, slope=0.6)
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    mg = M.Marginal(sigma_mm=5.0, h_max_mm=2.0, strip_points=3, reach_mm=0.0)
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    pj, dj, tj = M._job_points(p, d, t0, nodes, jobs)
    idx = np.random.default_rng(0).permutation(len(pj))[:96]
    structure = {}

    def run(theta):
        fw = F.Forward(geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, F.Reference(theta), structure=structure)
        return fw.jobs(pj[idx], dj[idx], tj[idx], jobs["bar"][idx], along=jobs["along"][idx], chunk_steps=128,
                       exact_length=True)
    r0 = run(np.zeros(F.G))
    k0 = r0["job"] * 4 * geom.nbars + r0["channel"]
    mod = K.body_of_bar(geom)[r0["channel"] // 4]
    for size in (0.25, 0.1, 0.04):
        pred, act, okm = [], [], []
        for sgn in (1.0, -1.0):
            theta = np.zeros(F.G)
            theta[F.GI["EX.az"]] = sgn * size
            r1 = run(theta)
            k1 = r1["job"] * 4 * geom.nbars + r1["channel"]
            pos = {k: i for i, k in enumerate(k1)}
            have = np.array([k in pos for k in k0])
            i1 = np.array([pos.get(k, 0) for k in k0])
            dgeo = F.row_geometry(theta, mod)
            w0 = r0["w"]
            w1 = w0 + np.einsum("nk,nk->n", r0["aw"], dgeo)
            f0, _ = F.clip_fraction(w0, r0["r"], r0["hw"])
            f1, _ = F.clip_fraction(w1, r0["r"], r0["hw"])
            ok = have & (f0 > 0.05) & (f1 > 0.05) & (r0["r"] >= F.R_MIN_MM)
            clip = r0["kq"] * (np.log(np.maximum(f1, 1e-300)) - np.log(f0))
            a0, a1 = (F.chord_span(w, r0["r"], r0["hw"], r0["sd"])[:2] for w in (w0, w1))
            ds = np.stack([a1[0] - a0[0], a1[1] - a0[1]], 1)
            ql = r0["q"] + np.einsum("nk,nk->n", r0["Dq"][:, :F.NGR], dgeo) + clip + np.sum(r0["bq"] * ds, 1)
            pred.append(ql)
            act.append(np.where(have, r1["q"][i1], np.nan))
            okm.append(ok & ((f0 >= 1) & (f1 >= 1)))
            okm.append(ok)
        un = okm[0] & okm[2]
        al = okm[1] & okm[3]
        cl = al & ~un
        e1 = np.abs(pred[0] - act[0])
        es = np.abs(0.5 * (pred[0] - pred[1]) - 0.5 * (act[0] - act[1]))
        say(f"EX.az +-{size:g}: one-sided max err unclipped {np.nanmax(e1[un]):.3g} clipped {np.nanmax(e1[cl]):.3g}; "
            f"symmetric unclipped {np.nanmax(es[un]):.3g} clipped {np.nanmax(es[cl]):.3g} (rows {un.sum()} / {cl.sum()}; "
            f"clipped with |clip| > 0.02 at +: n/a)")
        for j in np.argsort(-np.where(al, es, 0))[:3]:
            say(f"    row {j}: sym err {es[j]:.3g} one-sided {e1[j]:.3g} w {r0['w'][j]:.4g} r {r0['r'][j]:.3g}")


def mpytest():
    import pytest
    rc = pytest.main(["-q", "-x", "--durations=0", "-p", "no:cacheprovider", "tests/test_k2_marginal.py",
                      "-k", "marginal_closure or float32_agrees_with_float64"])
    say("pytest rc", rc)
    if rc:
        raise SystemExit(rc)


def unit2():
    import test_k2_fit as TF
    for dt in ("float64", "float32"):
        TF.test_seen_row_far_below_threshold_is_bounded(dt)
    for tau in (0.2, -0.15):
        TF.test_detection_information_of_unlit_rows_is_small(tau)
        TF.test_detection_information_matches_quadrature(tau)
    say("unit ok")


def louis():
    geom = T._geometry()
    lines = T._lines(14, seed=5)
    idxn = ("EX.az", "T1.ax", "EX0.log_atten", "log_sigma_log_pe", "walk", "EX.log_threshold")
    no_az = {k: v for k, v in T.TRUTH.items() if k != "EX.az"}
    for label, kw, tr in (("default", {}, T.TRUTH), ("truth without EX.az", {}, no_az),
                          ("sigma 0.05 mm", dict(sigma_mm=0.05, h_max_mm=0.02), T.TRUTH)):
        kw = dict(dict(sigma_mm=5.0, h_max_mm=2.0, strip_points=2), **kw)
        mg = M.Marginal(**kw)
        mp, layout, xt = T._problem_at(geom, lines, mg, lambda lay: F.truth_vector(lay, NOM, tr, 0.1, 0.5,
                                                                                    np.random.default_rng(2)))
        say(f"{label}: rows {len(mp.rows.q)}, face rows (f < 1) {int(np.sum(F.clip_fraction(mp.rows.w, mp.rows.r, mp.rows.hw)[0] < 1))}")
        rng = np.random.default_rng(6)
        S, H, A = [], [], []
        for k in range(160):
            seen, logq, t, _ = M.sample(mp, layout, xt, NOM, rng)
            o = mp.obs
            m = mp._replace(rows=mp.rows._replace(seen=seen[o], logq=logq[o], tobs=t[o]))
            info = k < 40
            f, g, Hk = M.evaluate(m, layout, xt, NOM, info=info, louis=True)
            S.append(g)
            if info:
                H.append(Hk)
                A.append(M.evaluate(m, layout, xt, NOM, info=True, louis=False)[2])
        S, H, A = np.array(S), np.mean(H, 0), np.mean(A, 0)
        idx = [F.GI[n] for n in idxn]
        emp = np.var(S[:, idx], 0, ddof=1)
        mean = np.mean(S[:, idx], 0)
        say(f"{label}: emp/louis {np.round(emp / np.diag(H)[idx], 3)}; emp/avg-info {np.round(emp / np.diag(A)[idx], 3)};"
            f" mean score/sd {np.round(mean / np.sqrt(emp / len(S)), 2)}")
        say(f"   louis diag {np.diag(H)[idx]}; avg-info diag {np.diag(A)[idx]}; emp {emp}")


def mclose():
    import sys as _s
    which = _s.argv[2] if len(_s.argv) > 2 else "nodes"
    geom, lines, mg = T._closure_inputs()
    kw = dict(sampling="continuous")
    if which == "nodes":
        kw = dict(sampling="nodes")
    elif which == "fine":
        import dataclasses
        mg = dataclasses.replace(mg, strip_points=12)
    say(f"marginal closure float64, {which}: {mg}")
    try:
        c = M.closure(lines, geom, None, None, None, None, NOM, mg, detector_z0_mm=0.0, truth_overrides=T.TRUTH,
                      seed=7, dtype="float64", prior=T._prior(), forward=T._fake_forward(geom), log=say, **kw)
        _report(c)
    except Exception as err:                                                             # noqa: BLE001
        import traceback
        traceback.print_exc()
        say(f"closure raised {err!r}")


def _report(c):
    res = c["fit"]
    names = np.array(F.Layout(np.zeros(0, int)).names())
    x, xt = np.asarray(res["x"])[:F.P], np.asarray(c["truth"])[:F.P]
    d = x - xt
    o = np.argsort(-np.abs(d))[:15]
    say("converged", res["converged"], "shifts", res["shifts"], "names", res.get("shift_names"))
    say("lost", res.get("lost_information"), "info_error", res.get("info_error"))
    for i in o:
        say(f"   {names[i]:22s} fit {x[i]: .5g} truth {xt[i]: .5g}")
    say("pulls", c.get("pulls"))
    lay = c.get("layout")
    if lay is not None:
        x = np.asarray(res["x"])
        e = x[F.P:F.P + lay.nc]
        o2 = np.argsort(e)[:5]
        say("lowest e[c]", [(int(lay.channels[k]), round(float(e[k]), 3)) for k in o2])
        H = np.asarray(res["H"])
        nm = np.array(lay.names())
        dg = np.diag(H)
        o3 = np.argsort(-np.abs(dg))[:6]
        say("largest information diagonal", [(nm[k], float(f"{dg[k]:.3g}")) for k in o3])


def fclose():
    import test_k2_fit as TF
    from test_expected_mode import _config, _geometry, _table
    from crvfastsim.response import sipm
    from test_k2_forecast import _lines
    geom, cfg, L = _geometry(8), _config(), _table()
    pmap = TF._smooth_pmap()
    lines = _lines(geom, 200, seed=41)
    prior = TF._geometry_prior(0.3, slope=2e-3)
    truth = {"EX0.log_atten": 0.05, "EX0.log_speed": -0.03, "EX.az": az, "EX.wy": 0.2,
             "log_sigma_log_pe": np.log(0.27), "walk": 0.7, "EX.log_threshold": 0.04}
    c = F.closure(lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, detector_z0_mm=0.0,
                  truth_overrides=truth, seed=5, dtype="float64", chunk_steps=64, prior=prior, log=say)
    _report(c)
    say("pulls_e", c["pulls_e"], "pulls_o", c["pulls_o"])



def neargrid():
    """Near-end 2D brute force: (96, 64) against (48, 32), float64; err as _assert_information_close."""
    import numpy as np
    import test_k2_smear as T

    def err(La, Lb):
        d = np.sqrt(np.maximum(np.einsum("kii->ki", La), np.einsum("kii->ki", Lb)).clip(0, None))
        scale = d[:, :, None] * d[:, None, :] + 1e-12 * max(d.max() ** 2, 1e-300)
        return float((np.abs(La - Lb) / scale).max())
    orig = T._compare_with_brute
    geom = T._geometry(T.NBARS)
    got = {}
    for grid in ((96, 64), (48, 32)):
        rec = []
        T._assert_information_close = lambda La, Lb, tol, rec=rec: rec.append((La, Lb))
        T._compare_with_brute = lambda *a, grid=grid: orig(*a[:7], *grid, a[9])
        T._BRUTE.clear()
        t0 = time.time()
        T.test_near_end_product_one_line(geom, "float64")
        for se in (0.0, 0.5):
            T.test_near_end_rows_equal_the_2d_brute_force_average(geom, "float64", se)
        got[grid] = rec
        print("grid", grid, "time", round(time.time() - t0), "s; err(evaluate, brute) one-line/se0/se0.5:",
              [err(La, Lb) for La, Lb in rec], flush=True)
    print("err(brute 48x32, brute 96x64) one-line/se0/se0.5:",
          [err(a[1], b[1]) for a, b in zip(got[(48, 32)], got[(96, 64)])], flush=True)


def mtrace():
    """Marginal closure (as marginal_closures, float64): time every M.evaluate, and print the parameters and the
    information diagonal when scoring holds a parameter, and at each outer pass."""
    import sys as _s
    import cProfile
    import pstats
    which = _s.argv[2] if len(_s.argv) > 2 else "continuous"
    geom, lines, mg = T._closure_inputs()
    orig = M.evaluate
    st = {"n": 0, "x": None, "layout": None, "t": {}, "H": None}
    prof = cProfile.Profile()

    def ev(mp, layout, x, nom, **kw):
        t0 = time.time()
        prof.enable()
        out = orig(mp, layout, x, nom, **kw)
        prof.disable()
        dt = time.time() - t0
        key = (bool(kw.get("info", True)), bool(kw.get("louis", False)))
        n, tot = st["t"].get(key, (0, 0.0))
        st["t"][key] = (n + 1, tot + dt)
        st["n"] += 1
        st["x"], st["layout"] = np.array(x), layout
        if out[2] is not None:
            st["H"] = np.asarray(out[2])
        if st["n"] % 10 == 0:
            say(f"evaluate calls {st['n']}: (info, louis) -> (n, s) {st['t']}")
        return out

    def show(tag):
        x, lay = st["x"], st["layout"]
        if x is None:
            return
        nm = np.array(lay.names())
        g = [i for i, n in enumerate(nm) if not (n.startswith("e[") or n.startswith("o["))]
        H = st["H"]
        say(f"--- {tag}: globals")
        for i in g:
            hd = "" if H is None else f"  I_ii {H[i, i]:.3g}"
            say(f"   {nm[i]:22s} {x[i]: .5g}{hd}")

    def log(msg):
        say(msg)
        if "lost their information" in msg or msg.startswith("outer"):
            show(msg[:60])

    M.evaluate = ev
    try:
        c = M.closure(lines, geom, None, None, None, None, NOM, mg, detector_z0_mm=0.0, truth_overrides=T.TRUTH,
                      seed=7, dtype="float64", prior=T._prior(), forward=T._fake_forward(geom), log=log,
                      sampling=which)
        _report(c)
    except Exception as err:                                                             # noqa: BLE001
        import traceback
        traceback.print_exc()
        say(f"closure raised {err!r}")
    finally:
        say(f"evaluate totals {st['t']}")
        pstats.Stats(prof).sort_stats("cumulative").print_stats(30)


def exactlen3():
    """The exact-length geometry test at three move sizes: max |q_lin - q| by row class; scaling ~ move: first-order
    error, ~ move^2: nonlinearity."""
    from test_expected_mode import _config, _geometry as _ex_geometry, _table
    from test_k2_forecast import _lines as _ex_lines
    from test_k2_fit import _smooth_pmap
    from crvfastsim.response import sipm
    geom, cfg, L = _ex_geometry(6), _config(), _table()
    pmap = _smooth_pmap()
    lines = _ex_lines(geom, 12, seed=21, slope=0.6)
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    mg = M.Marginal(sigma_mm=5.0, h_max_mm=2.0, strip_points=3, reach_mm=0.0)
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    pj, dj, tj = M._job_points(p, d, t0, nodes, jobs)
    idx = np.random.default_rng(0).permutation(len(pj))[:96]
    for name, sizes in (("EX.az", (0.25, 0.1, 0.04)), ("e_z", (2e-3, 8e-4, 3.2e-4))):
      for share in (True, False):
        structure = {} if share else None
        fw0 = F.Forward(geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, F.Reference(), structure=structure)
        r0 = fw0.jobs(pj[idx], dj[idx], tj[idx], jobs["bar"][idx], along=jobs["along"][idx], chunk_steps=128,
                      exact_length=True)
        for size in sizes:
            theta = np.zeros(F.G)
            theta[F.GI[name]] = size
            fw = F.Forward(geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, F.Reference(theta),
                           structure=structure)
            r1 = fw.jobs(pj[idx], dj[idx], tj[idx], jobs["bar"][idx], along=jobs["along"][idx], chunk_steps=128,
                         exact_length=True)
            k0, k1 = r0["job"] * 4 * geom.nbars + r0["channel"], r1["job"] * 4 * geom.nbars + r1["channel"]
            common, i0, i1 = np.intersect1d(k0, k1, return_indices=True)
            mod = K.body_of_bar(geom)[r0["channel"][i0] // 4]
            dgeo = F.row_geometry(theta, mod)
            w0 = r0["w"][i0]
            w1 = w0 + np.einsum("nk,nk->n", r0["aw"][i0], dgeo)
            f0, _ = F.clip_fraction(w0, r0["r"][i0], r0["hw"][i0])
            f1, _ = F.clip_fraction(w1, r0["r"][i0], r0["hw"][i0])
            ok = (f0 > 0.05) & (f1 > 0.05) & (r0["r"][i0] >= F.R_MIN_MM)
            clip = r0["kq"][i0] * (np.log(f1) - np.log(f0))
            a0, a1 = (F.chord_span(w, r0["r"][i0], r0["hw"][i0], r0["sd"][i0])[:2] for w in (w0, w1))
            ds = np.stack([a1[0] - a0[0], a1[1] - a0[1]], 1)
            lin = np.einsum("nk,nk->n", r0["Dq"][i0][:, :F.NGR], dgeo)
            q_lin = r0["q"][i0] + lin + clip + np.sum(r0["bq"][i0] * ds, 1)
            e = np.abs(q_lin - r1["q"][i1])
            dq = np.abs(r1["q"][i1] - r0["q"][i0])
            un = ok & (f0 >= 1) & (f1 >= 1)
            cl = ok & ~un
            say(f"{name} {size:g} share={share}: rows {len(i0)} (lost {len(k0) - len(i0)}, new {len(k1) - len(i1)}); "
                f"unclipped {un.sum()} max err {e[un].max() if un.any() else 0:.3g} (max |dq| {dq[un].max() if un.any() else 0:.3g}); "
                f"clipped {cl.sum()} max err {e[cl].max() if cl.any() else 0:.3g} (max |dq| {dq[cl].max() if cl.any() else 0:.3g})")
            for j in np.argsort(-np.where(ok, e, 0))[:4]:
                say(f"    row {j}: err {e[j]:.3g} dq {r1['q'][i1][j] - r0['q'][i0][j]:.4g} lin {lin[j]:.4g} clip {clip[j]:.4g} "
                    f"slide {np.sum(r0['bq'][i0][j] * ds[j]):.4g} f0 {f0[j]:.4g} f1 {f1[j]:.4g} r {r0['r'][i0][j]:.3g} "
                    f"w {w0[j]:.4g} hw {r0['hw'][i0][j]:.4g} ch {r0['channel'][i0][j]} job {r0['job'][i0][j]}")


def fjac2():
    """fjac with one shared row structure and the exact-length prediction (clip fraction + clipped-end slide), as the
    fit's predictors use them."""
    import test_k2_fit as TF
    from test_expected_mode import _config, _geometry, _table
    from crvfastsim.response import sipm
    from test_k2_forecast import _lines
    geom, cfg, L = _geometry(8), _config(), _table()
    pmap = TF._smooth_pmap()
    lines = _lines(geom, 200, seed=41)
    th0 = np.zeros(F.G)
    th0[F.GI["EX.az"]], th0[F.GI["EX.wy"]] = 0.15, 0.2
    args = (lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM)
    structure = {}
    kw = dict(detector_z0_mm=0.0, chunk_steps=64, log=lambda *_: None, structure=structure)
    l0 = F.linearize(*args, F.Reference(th0), **kw)
    for name, dl in (("e_z", 0.02), ("e_z", 0.005), ("e_z", 0.00125), ("e_x", 0.02), ("EX.wy", 0.05),
                     ("EX.az", 0.05), ("EX0.dwidth", 0.05)):
        th = th0.copy()
        th[F.GI[name]] += dl
        l1 = F.linearize(*args, F.Reference(th), **kw)
        k, i0, i1 = np.intersect1d(l0.key, l1.key, return_indices=True)
        mod = l0.module[i0]
        dgeo = F.row_geometry(th - th0, mod)
        Dq = F.as_local(l0.Dq[i0], mod)
        ex = {kk: np.asarray(l0.exact[kk])[i0] for kk in F.EXACT_KEYS}
        aw = F.as_local(ex["aw"], mod, 0)
        w0, w1 = ex["w"], ex["w"] + np.einsum("nk,nk->n", aw, dgeo)
        f0, _ = F.clip_fraction(w0, ex["r"], ex["hw"])
        f1, _ = F.clip_fraction(w1, ex["r"], ex["hw"])
        a0, a1 = (F.chord_span(w, ex["r"], ex["hw"], ex["sd"])[:2] for w in (w0, w1))
        lin = np.einsum("nk,nk->n", Dq[:, :F.NGR], dgeo)
        clip = ex["kq"] * (np.log(f1) - np.log(f0))
        slide = ex["bq"][:, 0] * (a1[0] - a0[0]) + ex["bq"][:, 1] * (a1[1] - a0[1])
        pq = lin + clip + slide
        aq = l1.q[i1] - l0.q[i0]
        r = aq - pq
        sq = float(np.dot(aq, pq) / max(np.dot(pq, pq), 1e-300))
        say(f"{name} +{dl}: rows {len(k)} (lost {len(l0.key) - len(k)}, new {len(l1.key) - len(k)}); rms actual "
            f"{np.sqrt(np.mean(aq**2)):.4g} pred {np.sqrt(np.mean(pq**2)):.4g} slope {sq:.4g} rms resid "
            f"{np.sqrt(np.mean(r**2)):.4g} max {np.max(np.abs(r)):.4g}; clipped rows {np.sum((f0 < 1) | (f1 < 1))}")
        for m in np.argsort(-np.abs(r))[:4]:
            say(f"     row {k[m]}: dq {aq[m]:.4g} lin {lin[m]:.4g} clip {clip[m]:.4g} slide {slide[m]:.4g} f0 "
                f"{f0[m]:.4g} f1 {f1[m]:.4g} r {ex['r'][m]:.3g} w {w0[m]:.4g} hw {ex['hw'][m]:.4g}")


def mfix():
    """The marginal-closure fixture (float64, slope prior 2e-3) logged; argv[2]: "avg" scoring with the averaged
    information (51b8ffbb), "louis" with the Louis step metric."""
    which = sys.argv[2] if len(sys.argv) > 2 else "louis"
    if which == "avg":
        M.step_evaluate = lambda *a, info=False, **k: M.evaluate(*a, info=info, **k)
    geom, lines, mg = T._closure_inputs()
    t0 = time.time()
    try:
        prior = T._prior(slope=2e-3)
    except TypeError:                     # 51b8ffbb's test file: no slope prior
        prior = T._prior()
    c = M.closure(lines, geom, None, None, None, None, NOM, mg, detector_z0_mm=0.0, truth_overrides=T.TRUTH,
                  seed=7, dtype="float64", prior=prior, forward=T._fake_forward(geom), log=say)
    res = c["fit"]
    say(which, "converged", res["converged"], "n_outer", res["n_outer"], "halvings", res.get("halvings"),
        "shifts", np.round(res["shifts"], 3).tolist(), "time %.0f s" % (time.time() - t0))
    say("pulls", {k: round(float(v), 2) for k, v in c["pulls"].items()})
    say("pulls_e", c["pulls_e"], "pulls_o", c["pulls_o"])


def mtime():
    """Time of one marginal evaluate (no information, information, Louis) on the closure fixture's problem, with
    cProfile of the information pass (argv[2] "old": 51b8ffbb's code, checked out by the workflow)."""
    import cProfile
    import pstats
    geom, lines, mg = T._closure_inputs()
    t = time.time()
    mp, layout, xt = T._problem_at(geom, lines, mg, lambda lay: F.truth_vector(lay, NOM, T.TRUTH, 0.1, 0.5,
                                                                               np.random.default_rng(2)))
    say("problem %.1f s, rows %d, layout n %d" % (time.time() - t, len(mp.rows.q), layout.n),
        "exact-span terms" if getattr(mp.rows, "bq", None) is not None else "no span terms")
    prior = T._prior()
    for info, louis in ((False, False), (False, False), (True, False), (True, False), (True, True)):
        t = time.time()
        M.evaluate(mp, layout, xt, NOM, prior=prior, info=info, louis=louis)
        say("evaluate info=%s louis=%s: %.1f s" % (info, louis, time.time() - t))
    pr = cProfile.Profile()
    pr.enable()
    M.evaluate(mp, layout, xt, NOM, prior=prior, info=True, louis=True)
    pr.disable()
    pstats.Stats(pr).sort_stats("cumulative").print_stats(30)


def msize():
    """The marginal closure on a smaller fixture: argv[2:] = n_lines h_max_mm strip_points [dtype]; time, node rows,
    convergence, pulls (the test's checks)."""
    n, hmax, strip = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    dtype = sys.argv[5] if len(sys.argv) > 5 else "float64"
    geom = T._geometry()
    lines = T._lines(n, seed=0)
    mg = M.Marginal(sigma_mm=6.0, h_max_mm=hmax, strip_points=strip, reach_mm=5.0)
    t0 = time.time()
    c = M.closure(lines, geom, None, None, None, None, NOM, mg, detector_z0_mm=0.0, truth_overrides=T.TRUTH,
                  seed=7, dtype=dtype, prior=T._prior(slope=2e-3), forward=T._fake_forward(geom),
                  log=lambda m: say(f"[{time.time() - t0:7.1f}s] {m}") if ("outer" in m or "marginal:" in m or "lost" in m
                                                                     or "scoring" in m) else None)
    res = c["fit"]
    say("held", res.get("held_fixed", [])[:3], "...", len(res.get("held_fixed", [])), "lost", res.get("lost_information"))
    for nm in ("EX.log_threshold", "T1.log_threshold"):
        i = F.GI[nm]
        say(nm, "truth", c["truth"][i], "fit", res["x"][i], "sigma", np.sqrt(max(res["cov"][i, i], 0)),
            "pull", c["pulls"].get(nm))
    say(f"n {n} h_max {hmax} strip {strip} {dtype}: converged {res['converged']} n_outer {res['n_outer']} halvings "
        f"{res.get('halvings')} shifts {np.round(res['shifts'], 3).tolist()} time {time.time() - t0:.0f} s")
    say("max |pull|", max(abs(float(v)) for v in c["pulls"].values()), "pulls_e", c["pulls_e"], "pulls_o", c["pulls_o"])
    w = np.linalg.eigvalsh(res["cov"])
    say("cov eig min / max", w.min(), w.max())


def mcons():
    """Consistency of the marginal's linearisation with re-linearisation (the closure's outer loop): per parameter,
    the gradient of the problem built at x's own reference vs the central difference of the exact NLL
    f(x) = evaluate(build(ref = x), x), and the same with the node plan held at the first reference."""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    geom, lines, mg = T._closure_inputs(n=n)
    fac = T._fake_forward(geom)
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    quiet = lambda *_: None  # noqa: E731
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    pj, dj, tj = M._job_points(p, d, t0, nodes, jobs)
    r = fac(F.Reference())(pj, dj, tj, jobs["bar"], jobs["along"])
    obs = M.pseudo_observations(r, jobs, nodes, geom, NOM)
    ch = np.unique(obs.key % (4 * geom.nbars))
    layout = F.Layout(ch, geom.sector[ch // 4])
    mp0 = M.assemble(r, jobs, nodes, obs, layout, geom, F.Reference(), mg, len(p), log=quiet)
    xt = F.truth_vector(layout, NOM, T.TRUTH, 0.1, 0.5, np.random.default_rng(2))
    seen, logq, t, _ = M.sample(mp0, layout, xt, NOM, np.random.default_rng(1))
    pad = len(obs.key) - len(seen)
    obs = obs._replace(seen=np.r_[seen, np.zeros(pad, bool)], logq=np.r_[logq, np.full(pad, np.nan)],
                       t=np.r_[t, np.full(pad, np.nan)])
    prior = T._prior(slope=2e-3)

    def prob(x, fixed_plan=False):
        ref = F.Reference.of(x)
        if not fixed_plan:
            return M.build(lines, obs, layout, geom, None, None, None, None, NOM, ref, mg, detector_z0_mm=0.0,
                           forward=fac(ref), log=quiet)
        rr = fac(ref)(pj, dj, tj, jobs["bar"], jobs["along"])
        return M.assemble(rr, jobs, nodes, obs, layout, geom, ref, mg, len(p), log=quiet)

    for fixed in (False, True):
        x0 = xt.copy()
        g = M.evaluate(prob(x0, fixed), layout, x0, NOM, prior=prior)[1]
        for name, h in (("T1.ax", 0.05), ("T1.ax", 0.01), ("EX.az", 0.02), ("T1.wy", 0.05), ("EX.wy", 0.05),
                        ("T10.log_atten", 0.01), ("EX0.log_speed", 0.01), ("e_z", 2e-4), ("T10.dwidth", 0.05)):
            i = F.GI[name]
            xp, xm = x0.copy(), x0.copy()
            xp[i] += h
            xm[i] -= h
            fp = M.evaluate(prob(xp, fixed), layout, xp, NOM, prior=prior)[0]
            fm = M.evaluate(prob(xm, fixed), layout, xm, NOM, prior=prior)[0]
            # the linearised problem at x0, evaluated at the same points
            p0 = prob(x0, fixed)
            lp = M.evaluate(p0, layout, xp, NOM, prior=prior)[0]
            lm = M.evaluate(p0, layout, xm, NOM, prior=prior)[0]
            say(f"plan {'fixed' if fixed else 'moved'} {name:14s} h {h:g}: g_lin {g[i]: .4f}  FD exact "
                f"{(fp - fm) / (2 * h): .4f}  FD lin {(lp - lm) / (2 * h): .4f}  exact-lin at +h {fp - lp: .4f} "
                f"at -h {fm - lm: .4f}")


def mrows():
    """Per node row: the linearised prediction (``predictors`` of the rows at x0's reference, at x1) against the rows
    rebuilt at x1 (node plan fixed), for a geometry move; worst rows and rows present at one reference only."""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    geom, lines, mg = T._closure_inputs(n=n)
    fac = T._fake_forward(geom)
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    quiet = lambda *_: None  # noqa: E731
    nodes, jobs = M.plan(p, d, geom, mg, NOM.margin_mm)
    pj, dj, tj = M._job_points(p, d, t0, nodes, jobs)
    r = fac(F.Reference())(pj, dj, tj, jobs["bar"], jobs["along"])
    obs = M.pseudo_observations(r, jobs, nodes, geom, NOM)
    ch = np.unique(obs.key % (4 * geom.nbars))
    layout = F.Layout(ch, geom.sector[ch // 4])
    xt = F.truth_vector(layout, NOM, T.TRUTH, 0.1, 0.5, np.random.default_rng(2))
    nch = 4 * geom.nbars

    def rows_at(x):
        rr = fac(F.Reference.of(x))(pj, dj, tj, jobs["bar"], jobs["along"])
        mp = M.assemble(rr, jobs, nodes, obs, layout, geom, F.Reference.of(x), mg, len(p), log=quiet)
        key = (mp.node.astype(np.int64) * nch + layout.channels[mp.rows.ci]).astype(np.int64)
        return mp, key
    mp0, k0 = rows_at(xt)
    for name, h in (("EX.az", 0.02), ("EX.az", 0.005), ("EX.wy", 0.05), ("e_z", 2e-4), ("T1.ax", 0.05)):
        x1 = xt.copy()
        x1[F.GI[name]] += h
        mp1, k1 = rows_at(x1)
        pl = F.predictors(mp0.rows, layout, x1)
        pe = F.predictors(mp1.rows, layout, x1)
        common, i0, i1 = np.intersect1d(k0, k1, return_indices=True)
        eq = pl["m"][i0] - pe["m"][i1]
        et = pl["mu_t"][i0] - pe["mu_t"][i1]
        dq = pe["m"][i1] - F.predictors(mp0.rows, layout, xt)["m"][i0]
        only0, only1 = np.setdiff1d(k0, k1), np.setdiff1d(k1, k0)
        say(f"{name} +{h:g}: rows {len(k0)} / {len(k1)}, common {len(common)} (keys unique: {len(np.unique(k0)) == len(k0)}),"
            f" only at x0 {len(only0)}, only at x1 {len(only1)}; |dq| max {np.max(np.abs(dq)):.3g}; q err max "
            f"{np.max(np.abs(eq)):.3g} rows > 1e-3: {int(np.sum(np.abs(eq) > 1e-3))}; t err max {np.max(np.abs(et)):.3g}")
        R0 = mp0.rows
        for j in np.argsort(-np.abs(eq))[:5]:
            a = i0[j]
            f0 = F.clip_fraction(R0.w[a], R0.r[a], R0.hw[a])[0]
            say(f"    err {eq[j]: .4g} dq {dq[j]: .4g} w {R0.w[a]:.4g} r {R0.r[a]:.3g} hw {R0.hw[a]:.4g} f0 {f0:.3g} "
                f"q0 {R0.q[a]:.3f} seen {bool(R0.seen[a])}")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
