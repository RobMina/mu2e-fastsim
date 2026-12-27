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
    T.test_forward_exact_length_predicts_a_geometry_move()
    say("exact-length test passed")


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
    prior = TF._geometry_prior(0.3)
    truth = {"EX0.log_atten": 0.05, "EX0.log_speed": -0.03, "EX.az": 0.15, "EX.wy": 0.2,
             "log_sigma_log_pe": np.log(0.27), "walk": 0.7, "EX.log_threshold": 0.04}
    c = F.closure(lines, geom, cfg, sipm.MU2E_CRV_SIPM, {"synth": L}, pmap, NOM, detector_z0_mm=0.0,
                  truth_overrides=truth, seed=5, dtype="float64", chunk_steps=64, prior=prior, log=say)
    _report(c)
    say("pulls_e", c["pulls_e"], "pulls_o", c["pulls_o"])


if __name__ == "__main__":
    globals()[sys.argv[1]]()
