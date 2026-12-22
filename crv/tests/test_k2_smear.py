"""Track-position smearing of the K2 cosmic rows (objective.k2_smear) on the synthetic EX layer of test_expected_mode.

Fast tests drive ``k2_smear.evaluate`` with the exact chord inputs of ``k2_forecast.chord_inputs`` and a synthetic,
separable response (the chord's inside fraction across and along the bar times an attenuation): the smeared values
equal the Gaussian convolution computed on a fine grid, the geometry Jacobian equals central differences of the
smeared rows (the exact hit probability included), the crossing probability and its transverse derivative equal the
analytic ones of a box (erf edges), and the hurdle row information equals a brute-force one. The slow tests use the
traced expected forward (``ChordForward``) in float64 and float32: Jacobian = central differences of the smeared rows,
and a smeared ``cosmic_partial`` (symmetric, positive semi-definite, float32 close to float64, less transverse
information at a coarser resolution)."""
import numpy as np
import pytest
from scipy.stats import norm

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from crvfastsim.objective import k2_forecast as K  # noqa: E402
from crvfastsim.objective import k2_smear as SM  # noqa: E402
from test_expected_mode import HALF_LENGTH, _geometry  # noqa: E402

NBARS = 8
HALF_T, HALF_W = 9.64, 25.42
BETA = 1000.0 / np.hypot(1000.0, 105.658)
LAMBDA, SPEED, R0 = 3000.0, 160.0, 40.0
COLS = ("EX.ax", "EX.ay", "EX.az", "EX.wx", "EX.wy", "EX.wz", "e_x", "e_z", "EX0.dthick", "EX0.dwidth", "EX0.dlength",
        "EX1.dwidth")


def _lines(geom, n, seed=3, slope=0.2, end_frac=0.3):
    """Lines through the layer (detector frame at y = 0, detector z0 = 0); a fraction near the bar ends."""
    rng = np.random.default_rng(seed)
    bar = rng.integers(0, geom.nbars, n)
    c = geom.center[bar]
    x = rng.uniform(-0.8, 0.8, n) * HALF_LENGTH
    m = rng.random(n) < end_frac
    x[m] = np.sign(rng.normal(size=m.sum())) * HALF_LENGTH * rng.uniform(0.93, 1.04, m.sum())
    z = c[:, 2] + rng.uniform(-30, 30, n)
    sx, sz = rng.normal(0, slope, n), rng.normal(0, slope, n)
    y = c[:, 1]
    return dict(x0=x - sx * y - K.DET_X_OFFSET, z0=z - sz * y, t0=rng.uniform(50, 150, n), sx=sx, sz=sz)


def _overlap(a, b, H):
    """Fraction of the segment [a, b] inside [-H, H] (an indicator for a point)."""
    lo, hi = jnp.minimum(a, b), jnp.maximum(a, b)
    L = hi - lo
    inside = jnp.clip(jnp.minimum(hi, H) - jnp.maximum(lo, H * -1.0), 0.0, None)
    pt = jnp.where(jnp.abs(0.5 * (a + b)) < H, 1.0, 0.0)
    return jnp.where(L > 1e-9, inside / jnp.where(L > 1e-9, L, 1.0), pt)


def _synthetic_response(loc, HL):
    """(log PE, mean time) [4] per SiPM of a chord (synthetic, separable): R0 x inside fraction across x inside
    fraction along x exp(-distance to the SiPM end / LAMBDA); time = mean chord time + distance / SPEED. SiPMs 0, 1
    read the -HL end, 2, 3 the +HL end."""
    fw = _overlap(loc[1], loc[4], HALF_W)
    fl = _overlap(loc[2], loc[5], HL)
    lm = 0.5 * (loc[2] + loc[5])
    dist = jnp.array([HL + lm, HL + lm, HL - lm, HL - lm])
    pe = R0 * fw * fl * jnp.exp(-dist / LAMBDA) * jnp.array([1.0, 0.9, 1.1, 1.0])
    q = jnp.log(jnp.maximum(pe, 1e-300))
    t = 0.5 * (loc[6] + loc[7]) + dist / SPEED
    return jnp.stack([q, t], 1)                                            # [4, 2]


def _synthetic_forward(geom):
    f = jax.jit(jax.vmap(lambda l_: _synthetic_response(l_, HALF_LENGTH)))
    jf = jax.jit(jax.vmap(jax.jacfwd(lambda l_: _synthetic_response(l_, HALF_LENGTH))))

    def forward(bars, loc):
        v = np.asarray(f(jnp.asarray(loc)))
        J = np.asarray(jf(jnp.asarray(loc)))                               # [n, 4, 2, 9]
        J = np.concatenate([J, np.zeros(J.shape[:3] + (2,))], -1)
        have = np.isfinite(v[..., 0]) & (v[..., 0] > np.log(1e-300) + 1)
        return v[..., 0], v[..., 1], J, have
    return forward


def _context(geom, lines, dtype="float64"):
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    cs = K.sector_centres(geom)
    centre_s = np.stack([cs.get(n, np.zeros(3)) for n in K.TOP_SECTORS])
    l2w = geom.local_to_world
    body = K.body_of_bar(geom)
    chord = jax.jit(lambda th, *a: K.chord_inputs(th, *a))
    chord_jac = jax.jit(jax.jacfwd(lambda th, *a: K.chord_inputs(th, *a)))
    dt = jnp.dtype(dtype)

    def chord_fn(th, line, bars):
        args = (jnp.asarray(p[line], dt), jnp.asarray(d[line], dt), jnp.asarray(t0[line], dt),
                jnp.zeros(len(line), np.int64), jnp.asarray(body[bars]), jnp.asarray(geom.center[bars], dt),
                jnp.asarray(l2w[bars]), jnp.asarray(geom.halflen[bars, l2w[bars, 0]], dt), jnp.asarray(centre_s, dt),
                BETA)
        thj = jnp.asarray(th, dt)
        return np.asarray(chord(thj, *args), np.float64), np.asarray(chord_jac(thj, *args), np.float64)
    return p, d, chord_fn


def _align(a, b):
    """Indices of the rows (line, bar, SiPM) common to two row sets (a row can cross the coverage cut in a step)."""
    ka = (a["line"] * 10 ** 6 + a["bar"]) * 4 + a["sipm"]
    kb = (b["line"] * 10 ** 6 + b["bar"]) * 4 + b["sipm"]
    _, ia, ib = np.intersect1d(ka, kb, return_indices=True)
    return ia, ib


def _fd_rows(r, ru, rd, key, h):
    """Central difference of ``key`` on the rows common to r, ru, rd; returns (indices into r, fd)."""
    i0, iu = _align(r, ru)
    j0, jd = _align({k: r[k][i0] for k in ("line", "bar", "sipm")}, rd)
    return i0[j0], (ru[key][iu[j0]] - rd[key][jd]) / (2 * h)


ROW_KEYS = ("line", "bar", "sipm", "q", "t", "v", "vt", "Dq", "Dt", "Dv", "Dvt", "coverage", "logP", "DlogP", "miss",
            "cell_mass", "Dcell_mass")
NODE_KEYS = ("node_w", "node_dw", "node_q", "node_dq", "node_t", "node_dt")


def _rows(pl, th, chord_fn, forward, sm):
    out = [SM.evaluate(pl, g0, g1, th, chord_fn, forward, sm) for g0, g1 in SM.chunks(pl, 4096)]
    r = {k: np.concatenate([o[k] for o in out]) for k in ROW_KEYS + NODE_KEYS}
    off = np.cumsum([0] + [len(o["q"]) for o in out[:-1]])
    r["node_row"] = np.concatenate([o["node_row"] + c for o, c in zip(out, off)])
    return r


def _hit(r, t_lo, t_hi, nom=None):
    """Exact hit probability of the rows (k2_forecast._hit_probability) for a frozen time window per row; log pi and
    its geometry derivative."""
    nom = nom or K.Nominal()
    hp = K._hit_probability(nom, r["node_row"], r["node_q"], r["node_dq"], r["node_t"], r["node_dt"], r["node_w"],
                            r["node_dw"], len(r["q"]), 0.0, np.log(nom.threshold_pe), t_lo, t_hi)
    logpi = r["logP"] + np.log(hp["hit"]) - np.log(r["cell_mass"])
    dlogpi = r["DlogP"] + hp["d_hit"] / hp["hit"][:, None] - r["Dcell_mass"] / r["cell_mass"][:, None]
    return logpi, dlogpi


@pytest.fixture(scope="module")
def synth():
    geom = _geometry(NBARS)
    return geom, _synthetic_forward(geom)


@pytest.mark.parametrize("sigma", [24.0, 76.0])
def test_smeared_values_equal_the_gaussian_convolution(synth, sigma):
    geom, fwd = synth
    lines = _lines(geom, 40)
    p, d, chord_fn = _context(geom, lines)
    sm = SM.Smear(sigma)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    r = _rows(pl, np.zeros(K.N_GEO), chord_fn, fwd, sm)
    assert len(r["q"]) > 200 and np.all(np.isfinite(r["Dq"]))
    # reference: the synthetic response is separable, R = F(w) G(l), so E[R] = E_w[F] E_l[G] and T = E_l[G t] / E_l[G],
    # each a 1D Gaussian integral done adaptively with the kinks of the overlap fractions as break points
    from scipy.integrate import quad
    loc, _ = chord_fn(np.zeros(K.N_GEO), r["line"], r["bar"])

    def frac(a, b, H):
        lo, hi = min(a, b), max(a, b)
        if hi - lo > 1e-9:
            return max(min(hi, H) - max(lo, -H), 0.0) / (hi - lo)
        return float(abs(0.5 * (a + b)) < H)

    def gauss(f, X, kinks):
        lo, hi = X - 8 * sigma, X + 8 * sigma
        pts = [k for k in kinks if lo < k < hi]
        return quad(lambda u: f(u) * norm.pdf(u, X, sigma), lo, hi, points=pts or None, limit=200,
                    epsabs=0.0, epsrel=1e-10)[0]

    ref_q, ref_t = np.zeros(len(r["q"])), np.zeros(len(r["q"]))
    cj = np.array([1.0, 0.9, 1.1, 1.0])
    for n, (lc, j) in enumerate(zip(loc, r["sipm"])):
        Xw, ew = 0.5 * (lc[1] + lc[4]), 0.5 * (lc[1] - lc[4])
        Xl, el = 0.5 * (lc[2] + lc[5]), 0.5 * (lc[2] - lc[5])
        sg = -1.0 if j < 2 else 1.0                                   # dist = HL - sg l
        EF = gauss(lambda u: frac(u + ew, u - ew, HALF_W), Xw, [sw * HALF_W + se * ew for sw in (-1, 1)
                                                               for se in (-1, 1)])
        Gf = lambda u: R0 * cj[j] * frac(u + el, u - el, HALF_LENGTH) * np.exp(-(HALF_LENGTH - sg * u) / LAMBDA)  # noqa
        kl = [sw * HALF_LENGTH + se * el for sw in (-1, 1) for se in (-1, 1)]
        EG = gauss(Gf, Xl, kl)
        EGt = gauss(lambda u: Gf(u) * (HALF_LENGTH - sg * u) / SPEED, Xl, kl)
        ref_q[n] = np.log(max(EF * EG, 1e-300))
        ref_t[n] = 0.5 * (lc[6] + lc[7]) + EGt / max(EG, 1e-300)
    big = r["coverage"] > 1e-2
    assert big.sum() > 100
    # quadrature error: midpoint cells of 2 HW / 8 (exact Gaussian masses, the response at the cell centre); along the
    # bar away from the ends the line's own position is kept (exp(sigma^2 / 2 lambda^2) - 1 < 1e-3)
    # q is the mean given a crossing; times the crossing probability it is the mean over all offsets
    np.testing.assert_allclose(np.exp(r["logP"]) + r["miss"], 1.0, atol=1e-12)
    # the cells with light carry the same conditional mean; all cells together the crossing probability
    nr = r["node_row"]
    sw = np.bincount(nr, r["node_w"], minlength=len(r["q"]))
    swe = np.bincount(nr, r["node_w"] * np.exp(r["node_q"]), minlength=len(r["q"]))
    np.testing.assert_allclose(np.log(swe / sw), r["q"], rtol=0, atol=1e-10)
    assert np.all(sw <= r["cell_mass"] * (1 + 1e-12))
    np.testing.assert_allclose(r["cell_mass"], r["coverage"], rtol=1e-3, atol=1e-6)
    dq = np.abs(r["q"] + r["logP"] - ref_q)[big]
    assert dq.max() < 5e-2 and np.median(dq) < 5e-3, (dq.max(), np.median(dq))
    np.testing.assert_allclose(r["t"][big], ref_t[big], atol=2e-2)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("sigma", [24.0, 76.0])
def test_smeared_jacobian_matches_finite_differences(synth, dtype, sigma):
    geom, fwd = synth
    lines = _lines(geom, 16, seed=5)
    p, d, chord_fn = _context(geom, lines, dtype)
    sm = SM.Smear(sigma)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    th0 = np.zeros(K.N_GEO)
    th0[K.geometry_names().index("EX.wx")] = 0.3
    r = _rows(pl, th0, chord_fn, fwd, sm)
    h = 1e-3 if dtype == "float64" else 0.05
    names = K.geometry_names()
    cols = [names.index(c) for c in COLS]
    W = K.Nominal().window_ns
    r["logpi"], r["Dlogpi"] = _hit(r, r["t"] - W, r["t"] + W)

    def frozen(rr):
        # the selection window stays that of the base rows (the forecast's selection is frozen)
        i0, ii = _align(r, rr)
        lo, hi = np.zeros(len(rr["q"])), np.full(len(rr["q"]), 1e9)
        lo[ii], hi[ii] = r["t"][i0] - W, r["t"][i0] + W
        rr["logpi"], rr["Dlogpi"] = _hit(rr, lo, hi)
        return rr
    for c in COLS:
        j = names.index(c)
        tu, td = th0.copy(), th0.copy()
        tu[j] += h
        td[j] -= h
        ru, rd = frozen(_rows(pl, tu, chord_fn, fwd, sm)), frozen(_rows(pl, td, chord_fn, fwd, sm))
        for k, dk in (("q", "Dq"), ("t", "Dt"), ("v", "Dv"), ("vt", "Dvt"), ("logP", "DlogP"), ("logpi", "Dlogpi")):
            i, fd = _fd_rows(r, ru, rd, k, h)
            assert len(i) > 0.98 * len(r["q"])
            jac = r[dk][i, j]
            # a column whose derivative is near zero (the time in a width move) is held to the largest of all columns
            scale = max(np.abs(fd).max(), np.abs(jac).max(), 1e-3 * np.abs(r[dk][:, cols]).max(), 1e-12)
            # float32 chord inputs (positions ~1e3 mm) resolve ~1e-4 mm: the step and tolerance follow
            tol = 1e-4 if dtype == "float64" else 3e-2
            ok = np.abs(jac - fd) <= tol * scale + (1e-6 if dtype == "float64" else 1e-3) * np.abs(fd)
            # the synthetic overlap has kinks where a cell edge crosses a face: allow a few rows there
            assert ok.mean() > 0.98, (c, k, np.abs(jac - fd).max(), scale)


def test_transverse_derivative_is_the_gaussian_edge(synth):
    """Vertical lines, attenuation aside: the line crosses a bar with probability P = Phi((HW - X) / s) -
    Phi((-HW - X) / s), moving the bar by dwidth moves X by minus it, and the response given a crossing does not depend
    on where (so its log mean has no width derivative and no spread)."""
    geom, fwd = synth
    s = 30.0
    lines = _lines(geom, 24, seed=7, slope=0.0, end_frac=0.0)
    p, d, chord_fn = _context(geom, lines)
    sm = SM.Smear(s, across_cells=32)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    r = _rows(pl, np.zeros(K.N_GEO), chord_fn, fwd, sm)
    loc, _ = chord_fn(np.zeros(K.N_GEO), r["line"], r["bar"])
    X = loc[:, 1]
    S = norm.cdf((HALF_W - X) / s) - norm.cdf((-HALF_W - X) / s)
    miss = norm.cdf((-HALF_W - X) / s) + norm.sf((HALF_W - X) / s)
    dS_dX = (-norm.pdf((HALF_W - X) / s) + norm.pdf((-HALF_W - X) / s)) / s
    big = S > 1e-2
    # along the bar the line stays > n_sigma sigma from an end: P_along = 1 - Phi(-n_sigma)-sized tails
    np.testing.assert_allclose(np.exp(r["logP"]), S, rtol=1e-4)
    np.testing.assert_allclose(r["miss"], miss, rtol=1e-3, atol=1e-6)
    body = K.body_of_bar(geom)[r["bar"]]
    for mi in np.unique(body[big]):
        j = K.geometry_names().index(f"{K.TOP_MODULES[mi]}.dwidth")
        m = big & (body == mi)
        np.testing.assert_allclose(r["DlogP"][m, j], -dS_dX[m] / S[m], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(r["Dq"][m, j], 0.0, atol=1e-9)
    np.testing.assert_allclose(r["v"][big], 0.0, atol=1e-12)
    np.testing.assert_allclose(r["Dv"][big], 0.0, atol=1e-9)


def _brute_hurdle_information(pred, sel, pi, n=240):
    """Hurdle information in (mu_logq, mu_t, log_sigma_q, log_sigma_t, walk, log pi) by brute force: a row is silent
    with probability 1 - pi and seen with probability pi with the censored seen density f truncated to the selected
    region (f / int f), on a Gauss-Legendre grid; scores from central differences of the log likelihood."""
    mq, mt, lsq, lst, walk, ref = pred
    lthr, lo, hi = sel
    x, w = np.polynomial.legendre.leggauss(n)
    uq0, uq1 = lthr, mq + 12 * np.exp(lsq)
    U = 0.5 * (uq1 - uq0) * (x + 1) + uq0
    Wu = 0.5 * (uq1 - uq0) * w
    T_ = 0.5 * (hi - lo) * (x + 1) + lo
    Wt = 0.5 * (hi - lo) * w
    LQ, TT = np.meshgrid(U, T_, indexing="ij")
    W2 = Wu[:, None] * Wt[None, :]

    def logf(th):
        mq_, mt_, lsq_, lst_, wk = th[:5]
        sq, st = np.exp(lsq_), np.exp(lst_)
        z = (LQ - mq_) / sq
        rr = (TT - mt_ + wk * (LQ - ref)) / st
        f = -0.5 * (z * z + rr * rr) - lsq_ - lst_ - np.log(2 * np.pi)
        return th[5] + f - np.log(np.sum(W2 * np.exp(f)))

    def logq(th):
        return np.log(1 - np.exp(th[5]))

    th0 = np.array([mq, mt, lsq, lst, walk, np.log(pi)])
    h = 1e-5
    ss, sm_ = [], []
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        ss.append((logf(th0 + e) - logf(th0 - e)) / (2 * h))
        sm_.append((logq(th0 + e) - logq(th0 - e)) / (2 * h))
    ss, sm_ = np.array(ss), np.array(sm_)
    I = np.einsum("ab,iab,jab->ij", W2 * np.exp(logf(th0)), ss, ss)
    I += np.exp(logq(th0)) * np.outer(sm_, sm_)
    return I


@pytest.mark.parametrize("pi", [0.01, 0.3, 0.9, 0.999])
def test_hurdle_information_matches_brute_force(pi):
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection
    pred = (np.log(12.0), 40.0, np.log(0.45), np.log(1.8), 0.6, np.log(40.0))
    sel = (np.log(5.0), 34.0, 48.0)
    I = K._hurdle_information(CrossingPrediction(*(np.array([v]) for v in pred)),
                              Selection(*(np.array([v]) for v in sel)), np.array([np.log(pi)]), np.array([1 - pi]))[0]
    ref = _brute_hurdle_information(pred, sel, pi)
    idx = [0, 1, 2, 3, 4, 6]                                             # the threshold keeps its own convention
    Ih = I[np.ix_(idx, idx)]
    np.testing.assert_allclose(Ih, Ih.T, rtol=1e-12)
    np.testing.assert_allclose(Ih, ref, rtol=2e-3, atol=2e-5 * np.abs(ref).max())


def _predictions(n, seed=4):
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection
    rng = np.random.default_rng(seed)
    pred = CrossingPrediction(rng.uniform(0.5, 4.5, n), rng.uniform(30, 50, n), np.log(rng.uniform(0.2, 0.8, n)),
                              np.log(rng.uniform(1.0, 3.0, n)), rng.uniform(0.0, 1.0, n), np.log(40.0))
    sel = Selection(np.full(n, np.log(5.0)), np.full(n, 30.0), np.full(n, 52.0))
    return pred, sel


def test_hurdle_information_limits():
    from hepsimlib.likelihood.censored import censored_information
    n = 50
    pred, sel = _predictions(n)
    # seen with the censored selection probability itself (a response that does not depend on the offset): chained
    # with d log pi = d log p this is the censored information, threshold included
    m, g = K._miss_gradient(pred, sel)
    I = K._hurdle_information(pred, sel, np.log1p(-m), m)
    J = np.zeros((n, 7, 6))
    J[:, :6, :6] = np.eye(6)
    J[:, 6, :] = -g / (1 - m)[:, None]
    Ic = censored_information(pred, sel)
    np.testing.assert_allclose(np.einsum("nki,nkl,nlj->nij", J, I, J), Ic, rtol=1e-8, atol=1e-11 * np.abs(Ic).max())
    # the outcome alone on log pi, and positive semi-definite for any pi
    pi = np.random.default_rng(5).uniform(1e-3, 0.999, n)
    Ip = K._hurdle_information(pred, sel, np.log(pi), 1 - pi)
    np.testing.assert_allclose(Ip[:, 6, 6], pi / (1 - pi), rtol=1e-12)
    np.testing.assert_allclose(Ip[:, 6, :6], 0.0, atol=0)
    ev = np.linalg.eigvalsh(Ip)
    assert ev.min() > -1e-10 * ev.max()


def test_hit_probability_and_its_derivatives():
    """sum_k w_k P_hit(R_k) per row against hepsimlib's selection probability, and its derivatives against central
    differences in a cell-response direction and in every nuisance of the row model."""
    from dataclasses import replace
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection, p_selected
    rng = np.random.default_rng(8)
    nrow, N, G = 7, 60, 3
    row = np.sort(rng.integers(0, nrow, N))
    row[:nrow] = np.arange(nrow)
    nq, nt = rng.uniform(0.5, 4.0, N), rng.uniform(35, 47, N)
    ndq, ndt, ndw = rng.normal(size=(N, G)), rng.normal(size=(N, G)), rng.normal(0, 0.01, (N, G))
    nw = rng.uniform(0.01, 0.2, N)
    lo, hi = np.full(nrow, 31.0), rng.uniform(45, 52, nrow)
    nom = K.Nominal()
    thr = np.log(nom.threshold_pe)

    def hit(nom_=nom, dm0=0.0, thr_=thr, dnq=0.0, dnt=0.0, dnw=0.0):
        return K._hit_probability(nom_, row, nq + dnq, ndq, nt + dnt, ndt, nw + dnw, ndw, nrow, dm0, thr_, lo, hi)

    hp = hit()
    m = nq
    mu_q, lsq, *_ = K._row_predictors(m, nom, 0.0)
    ps = p_selected(CrossingPrediction(mu_q, nt, lsq, np.log(nom.sigma_time_ns), nom.walk_ns_per_log_pe,
                                       nom.log_pe_ref), Selection(thr, lo[row], hi[row]))
    np.testing.assert_allclose(hp["hit"], np.bincount(row, nw * ps, minlength=nrow), rtol=1e-12)
    np.testing.assert_allclose(hp["hit"] + hp["miss"], np.bincount(row, nw, minlength=nrow), rtol=1e-12)
    h = 1e-5

    def fd(**kw):
        up = {k: v[0] for k, v in kw.items()}
        dn = {k: v[1] for k, v in kw.items()}
        return (hit(**up)["hit"] - hit(**dn)["hit"]) / (2 * h)
    for j in range(G):
        num = fd(dnq=(h * ndq[:, j], -h * ndq[:, j]), dnt=(h * ndt[:, j], -h * ndt[:, j]),
                 dnw=(h * ndw[:, j], -h * ndw[:, j]))
        np.testing.assert_allclose(hp["d_hit"][:, j], num, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(hp["e"], fd(dm0=(h, -h)), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(hp["o"], fd(dnt=(h, -h)), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(hp["log_threshold"], fd(thr_=(thr + h, thr - h)), rtol=1e-6, atol=1e-10)
    for name, field, log in (("log_sigma_log_pe", "sigma_log_pe", True), ("excess_noise", "excess_noise", False),
                             ("log_sigma_time", "sigma_time_ns", True), ("walk", "walk_ns_per_log_pe", False)):
        x0 = getattr(nom, field)
        up = replace(nom, **{field: x0 * np.exp(h) if log else x0 + h})
        dn = replace(nom, **{field: x0 * np.exp(-h) if log else x0 - h})
        np.testing.assert_allclose(hp[name], fd(nom_=(up, dn)), rtol=1e-6, atol=1e-10, err_msg=name)


def test_cells_follow_sigma():
    # no cell wider than sigma / 2, so the midpoint rule on the Gaussian weights stays accurate at small sigma (the fixed
    # 2 HW / across_cells grid alone misses the coverage by ~25 % at sigma = 2 mm); at the forecast's sigmas (>= 24 mm)
    # the cells are those of the fixed grid
    from math import erf, sqrt
    HW = 25.0
    for sigma in (2.0, 6.0, 24.0, 76.0):
        sm = SM.Smear(sigma)
        for r in (0.5, 6.5):
            c, h = SM.across_cells(HW, r, sm)
            assert h.max() <= 0.5 * sigma + 1e-9 and abs(h.sum() - 2 * (HW + r)) < 1e-9
            for X in (0.0, 0.5 * HW, HW):
                quad = np.sum(h * np.exp(-0.5 * ((c - X) / sigma) ** 2)) / (sqrt(2 * np.pi) * sigma)
                exact = 0.5 * (erf((HW + r - X) / (sqrt(2) * sigma)) - erf((-HW - r - X) / (sqrt(2) * sigma)))
                assert abs(quad - exact) < 3e-2 * exact, (sigma, r, X, quad, exact)
            if sigma >= 24:
                br = np.unique(np.array([-HW - r, -abs(HW - r), abs(HW - r), HW + r]))
                c0, h0 = SM._cells(br, 2 * HW / sm.across_cells, (0, len(br) - 2), sm.max_ramp_cells)
                np.testing.assert_array_equal(c, c0)
                np.testing.assert_array_equal(h, h0)


def test_plan_reaches_neighbouring_bars(synth):
    geom, _ = synth
    lines = _lines(geom, 30, seed=2)
    p, d, _ = _context(geom, lines)
    for s, lo in ((24.0, 3), (76.0, 6)):
        pl = SM.plan(p, d, geom, SM.Smear(s), ["EX"])["EX"]
        per_group = np.bincount(pl["pair_grp"])
        assert np.median(per_group) >= lo
        # one group per (line, layer class): the synthetic layer has one class
        assert len(pl["line"]) == len(np.unique(pl["line"]))
        assert np.all(np.bincount(pl["node_grp"]) >= SM.Smear(s).across_cells)


# ---------------------------------------------------------------------------------------------------------------------
# The traced expected forward

@pytest.fixture(scope="module")
def setup():
    from crvfastsim.response import sipm
    from test_expected_mode import _config, _table
    geom, cfg, L = _geometry(NBARS), _config(), _table()
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    return dict(geom=geom, cfg=cfg, tables={"synth": L}, pmap=pmap, scfg=sipm.MU2E_CRV_SIPM)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_traced_smeared_jacobian_matches_finite_differences(setup, dtype):
    from crvfastsim.design.optics import dedx_polystyrene
    s = setup
    geom = s["geom"]
    jax.config.update("jax_enable_x64", True)
    lines = _lines(geom, 2, seed=13, end_frac=0.0)
    p, d, t0 = K.lines_to_mu2e(lines, 0.0)
    cs = K.sector_centres(geom)
    centre_s = np.stack([cs.get(n, np.zeros(3)) for n in K.TOP_SECTORS])
    fwd = K.ChordForward(geom, s["cfg"], s["scfg"], s["tables"], s["pmap"], dtype=dtype)
    chord_fn, forward_fn = K.smear_functions(p, d, t0, geom, centre_s, BETA, fwd, 1000.0,
                                             float(dedx_polystyrene(1000.0)), 64, keep_structure=True)
    sm = SM.Smear(24.0)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    th0 = np.zeros(K.N_GEO)
    rows = lambda th: _rows(pl, th, chord_fn, forward_fn, sm)  # noqa: E731
    r = rows(th0)
    assert len(r["q"]) > 10 and np.all(np.isfinite(r["Dq"]))
    names = K.geometry_names()
    h = 1e-3 if dtype == "float64" else 0.05
    # translations only: they move the Gaussian weights and the times, never a substep across a boundary. A rotation
    # or slope scale turns the node chords, whose pointwise derivative (with the boundary term of the substep mask,
    # scint-fibre-fastsim#32, or without it) is that of the continuous model, which a small step of the substep sum
    # does not resolve; the synthetic tests above cover them on a continuous response
    cols = ["EX.az", "EX.ax", "EX.ay", "EX0.dwidth", "EX0.dthick"]
    for c in cols:
        j = names.index(c)
        tu, td = th0.copy(), th0.copy()
        tu[j] += h
        td[j] -= h
        ru, rd = rows(tu), rows(td)
        for k, dk in (("q", "Dq"), ("t", "Dt"), ("v", "Dv"), ("logP", "DlogP")):
            i, fd = _fd_rows(r, ru, rd, k, h)
            jac = r[dk][i, j]
            scale = max(np.abs(fd).max(), np.abs(jac).max(), 1e-3 * np.abs(r[dk]).max(), 1e-12)
            tol = 2e-3 if dtype == "float64" else 5e-2
            ok = np.abs(jac - fd) <= tol * scale
            assert ok.mean() > 0.97, (c, k, np.abs(jac - fd).max(), scale)


@pytest.mark.slow
def test_smeared_cosmic_partial(setup):
    s = setup
    nom = K.Nominal()
    lines = _lines(s["geom"], 12, seed=21, end_frac=0.0)
    out = {}
    for dt in ("float64", "float32"):
        for sig in (24.0, 76.0):
            if dt == "float32" and sig == 76.0:
                continue
            out[dt, sig] = K.cosmic_partial(lines, s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], nom,
                                            detector_z0_mm=0.0, dtype=dt, chunk_steps=128, smear=SM.Smear(sig),
                                            log=lambda *_: None)
    pt = out["float64", 24.0]
    H = pt["H_gg"]
    np.testing.assert_allclose(H, H.T, rtol=1e-10, atol=1e-10 * np.abs(H).max())
    ev = np.linalg.eigvalsh(H)
    assert ev.min() > -1e-8 * ev.max()
    assert pt["smear"]["sigma_mm"] == 24.0 and pt["smear"]["row_model"] == "hurdle" and pt["n_chords"] > 0
    gi = {n: i for i, n in enumerate(pt["names"])}
    for name in ("EX.az", "EX0.dwidth", "EX0.log_atten", "walk"):
        assert H[gi[name], gi[name]] > 0, name
    # a coarser resolution carries less transverse information on the sector
    assert out["float64", 76.0]["H_gg"][gi["EX.az"], gi["EX.az"]] < H[gi["EX.az"], gi["EX.az"]]
    d64, d32 = np.diag(H), np.diag(out["float32", 24.0]["H_gg"])
    ok = d64 > 1e-6 * d64.max()
    np.testing.assert_allclose(d32[ok], d64[ok], rtol=3e-2)
