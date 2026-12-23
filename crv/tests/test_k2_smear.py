"""Track-position smearing of the K2 cosmic rows (objective.k2_smear) on the synthetic EX layer of test_expected_mode.

Fast tests drive ``k2_smear.evaluate`` with the exact chord inputs of ``k2_forecast.chord_inputs`` and a synthetic,
separable response (the chord's inside fraction across and along the bar times an attenuation): the smeared values
equal the Gaussian convolution computed on a fine grid, the geometry Jacobian equals central differences of the
smeared rows, the crossing probability and its transverse derivative equal the analytic ones of a box (erf edges), and
the pair information (one crossing outcome per (line, bar), its SiPM rows censored given it) equals a brute-force sum
over the pair's outcomes and is not inflated by the number of rows. The slow tests use the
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
            "cell_mass")


def _rows(pl, th, chord_fn, forward, sm):
    out = [SM.evaluate(pl, g0, g1, th, chord_fn, forward, sm) for g0, g1 in SM.chunks(pl, 4096)]
    r = {k: np.concatenate([o[k] for o in out]) for k in ROW_KEYS}
    off = np.cumsum([0] + [o["n_pairs"] for o in out[:-1]])
    r["pair"] = np.concatenate([o["pair"] + c for o, c in zip(out, off)])
    return r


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

    n_ = len(r["q"])
    ref_q, ref_t, ref_v, ref_vt = np.zeros(n_), np.zeros(n_), np.zeros(n_), np.zeros(n_)
    cj = np.array([1.0, 0.9, 1.1, 1.0])
    for n, (lc, j) in enumerate(zip(loc, r["sipm"])):
        Xw, ew = 0.5 * (lc[1] + lc[4]), 0.5 * (lc[1] - lc[4])
        Xl, el = 0.5 * (lc[2] + lc[5]), 0.5 * (lc[2] - lc[5])
        sg = -1.0 if j < 2 else 1.0                                   # dist = HL - sg l
        kw = [sw * HALF_W + se * ew for sw in (-1, 1) for se in (-1, 1)]
        EF = gauss(lambda u: frac(u + ew, u - ew, HALF_W), Xw, kw)
        EF2 = gauss(lambda u: frac(u + ew, u - ew, HALF_W) ** 2, Xw, kw)
        Gf = lambda u: R0 * cj[j] * frac(u + el, u - el, HALF_LENGTH) * np.exp(-(HALF_LENGTH - sg * u) / LAMBDA)  # noqa
        kl = [sw * HALF_LENGTH + se * el for sw in (-1, 1) for se in (-1, 1)]
        EG = gauss(Gf, Xl, kl)
        EG2 = gauss(lambda u: Gf(u) ** 2, Xl, kl)
        EGt = gauss(lambda u: Gf(u) * (HALF_LENGTH - sg * u) / SPEED, Xl, kl)
        EGt2 = gauss(lambda u: Gf(u) * ((HALF_LENGTH - sg * u) / SPEED) ** 2, Xl, kl)
        ref_q[n] = np.log(max(EF * EG, 1e-300))
        ref_t[n] = 0.5 * (lc[6] + lc[7]) + EGt / max(EG, 1e-300)
        # given a crossing (across and along independent): log(1 + relative variance) = log(P E[R^2] / E[R]^2) adds
        # over the two axes; the time spread is along the bar only
        Pw = norm.cdf((HALF_W + abs(ew) - Xw) / sigma) - norm.cdf((-HALF_W - abs(ew) - Xw) / sigma)
        Pl = norm.cdf((HALF_LENGTH + abs(el) - Xl) / sigma) - norm.cdf((-HALF_LENGTH - abs(el) - Xl) / sigma)
        ref_v[n] = np.log(max(Pw * EF2, 1e-300) / max(EF, 1e-300) ** 2) \
            + np.log(max(Pl * EG2, 1e-300) / max(EG, 1e-300) ** 2)
        ref_vt[n] = EGt2 / max(EG, 1e-300) - (EGt / max(EG, 1e-300)) ** 2
    big = r["coverage"] > 1e-2
    assert big.sum() > 100
    # quadrature error: midpoint cells of 2 HW / 8 (exact Gaussian masses, the response at the cell centre); along the
    # bar away from the ends the line's own position is kept (exp(sigma^2 / 2 lambda^2) - 1 < 1e-3)
    # q is the mean given a crossing; times the crossing probability it is the mean over all offsets
    # the cells cover the crossing interval (along the bar with a tail cell past the window): their masses sum to the
    # crossing probability at the plan's geometry; pairs away from the ends leave out only P_along < 1 - Phi(-n_sigma)
    np.testing.assert_allclose(r["cell_mass"], r["coverage"], rtol=1e-4, atol=1e-12)
    # the rows of a pair share its crossing probability
    for k in ("logP", "miss"):
        first = np.zeros(r["pair"].max() + 1, np.int64)
        first[r["pair"]] = np.arange(len(r["pair"]))
        np.testing.assert_array_equal(r[k], r[k][first][r["pair"]])
    dq = np.abs(r["q"] + r["logP"] - ref_q)[big]
    assert dq.max() < 5e-2 and np.median(dq) < 5e-3, (dq.max(), np.median(dq))
    np.testing.assert_allclose(r["t"][big], ref_t[big], atol=2e-2)
    # the spreads given a crossing; away from the ends the along offset enters through the slopes (s^2 / lambda^2 in v
    # here); on the partly-inside segments each cell adds its own spread (ramp_spread), so the midpoint error left is
    # that of the Gaussian weight within a cell
    dv = np.abs(r["v"] - ref_v)[big]
    assert dv.max() < 5e-2 and np.median(dv) < 5e-3, (dv.max(), np.median(dv))
    assert np.corrcoef(r["v"][big], ref_v[big])[0, 1] > 0.99
    # midpoint cells of sigma / 2 along: each misses its own spread, h^2 / 12 = sigma^2 / 48 of the variance
    np.testing.assert_allclose(r["vt"][big], ref_vt[big], atol=5e-2 * max(ref_vt[big].max(), 1e-3))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("sigma", [24.0, 76.0])
def test_smeared_jacobian_matches_finite_differences(synth, dtype, sigma):
    geom, fwd = synth
    lines = _lines(geom, 16, seed=5)
    p, d, chord_fn = _context(geom, lines, dtype)
    # the reference is always the float64 central difference: float32 chord inputs (positions ~1e3 mm) resolve
    # ~1e-4 mm, so a float32 difference of a small column (a rotation) is noise of order 1e-4 |d/dX| / h
    chord64 = chord_fn if dtype == "float64" else _context(geom, lines)[2]
    sm = SM.Smear(sigma)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    th0 = np.zeros(K.N_GEO)
    th0[K.geometry_names().index("EX.wx")] = 0.3
    r = _rows(pl, th0, chord_fn, fwd, sm)
    r64 = r if dtype == "float64" else _rows(pl, th0, chord64, fwd, sm)
    h = 1e-3
    names = K.geometry_names()
    cols = [names.index(c) for c in COLS]
    for c in COLS:
        j = names.index(c)
        tu, td = th0.copy(), th0.copy()
        tu[j] += h
        td[j] -= h
        ru, rd = _rows(pl, tu, chord64, fwd, sm), _rows(pl, td, chord64, fwd, sm)
        for k, dk in (("q", "Dq"), ("t", "Dt"), ("v", "Dv"), ("vt", "Dvt"), ("logP", "DlogP")):
            i64, fd = _fd_rows(r64, ru, rd, k, h)
            i, ifd = _align(r, {kk: r64[kk][i64] for kk in ("line", "bar", "sipm")})
            fd = fd[ifd]
            assert len(i) > 0.98 * len(r["q"])
            jac = r[dk][i, j]
            # a column whose derivative is near zero (the time in a width move) is held to the largest of all columns
            scale = max(np.abs(fd).max(), np.abs(jac).max(), 1e-3 * np.abs(r[dk][:, cols]).max(), 1e-12)
            # float32: the Jacobian of rows at chord inputs rounded to ~1e-4 mm, in float32 arithmetic
            tol = 1e-4 if dtype == "float64" else 3e-2
            ok = np.abs(jac - fd) <= tol * scale + (1e-6 if dtype == "float64" else 1e-3) * np.abs(fd)
            # the synthetic overlap has kinks where a cell edge crosses a face: allow a few rows there
            assert ok.mean() > 0.98, (c, k, np.abs(jac - fd).max(), scale)


@pytest.mark.parametrize("slope", [0.0, 0.3])
def test_transverse_derivative_is_the_gaussian_edge(synth, slope):
    """Attenuation aside: the line crosses a bar with probability P = Phi((HW + r - X) / s) - Phi((-HW - r - X) / s)
    (r the chord's half extent across), and moving the bar by dwidth moves X by minus it. For vertical lines (r = 0)
    the response given a crossing does not depend on where (its log mean has no width derivative and no spread)."""
    geom, fwd = synth
    s = 30.0
    lines = _lines(geom, 24, seed=7, slope=slope, end_frac=0.0)
    p, d, chord_fn = _context(geom, lines)
    sm = SM.Smear(s, across_cells=32)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    r = _rows(pl, np.zeros(K.N_GEO), chord_fn, fwd, sm)
    loc, _ = chord_fn(np.zeros(K.N_GEO), r["line"], r["bar"])
    X = 0.5 * (loc[:, 1] + loc[:, 4])
    rr = np.abs(0.5 * (loc[:, 1] - loc[:, 4]))
    if slope == 0:
        assert rr.max() < 1e-9
    else:
        assert np.median(rr) > 1.0
    zb, za = (HALF_W + rr - X) / s, (-HALF_W - rr - X) / s
    S = norm.cdf(zb) - norm.cdf(za)
    miss = norm.cdf(za) + norm.sf(zb)
    dS_dX = (-norm.pdf(zb) + norm.pdf(za)) / s
    big = S > 1e-2
    # along the bar the line stays > n_sigma sigma from an end: P_along = 1 - Phi(-n_sigma)-sized tails
    np.testing.assert_allclose(np.exp(r["logP"]), S, rtol=1e-4)
    np.testing.assert_allclose(r["miss"], miss, rtol=1e-3, atol=1e-6)
    body = K.body_of_bar(geom)[r["bar"]]
    for mi in np.unique(body[big]):
        j = K.geometry_names().index(f"{K.TOP_MODULES[mi]}.dwidth")
        m = big & (body == mi)
        np.testing.assert_allclose(r["DlogP"][m, j], -dS_dX[m] / S[m], rtol=1e-6, atol=1e-9)
        if slope == 0:
            np.testing.assert_allclose(r["Dq"][m, j], 0.0, atol=1e-9)
    if slope == 0:
        np.testing.assert_allclose(r["v"][big], 0.0, atol=1e-12)
        np.testing.assert_allclose(r["Dv"][big], 0.0, atol=1e-9)


def _row_grid(pred, sel, n=240):
    """Gauss-Legendre grid over a row's selected region (log PE above the threshold, time in the window) and the
    censored seen density log f(theta) on it, theta = (mu_logq, mu_t, log_sigma_q, log_sigma_t, walk)."""
    mq, mt, lsq, lst, walk, ref = pred
    lthr, lo, hi = sel
    x, w = np.polynomial.legendre.leggauss(n)
    uq0, uq1 = lthr, max(mq, lthr) + 12 * np.exp(lsq)
    U = 0.5 * (uq1 - uq0) * (x + 1) + uq0
    Wu = 0.5 * (uq1 - uq0) * w
    T_ = 0.5 * (hi - lo) * (x + 1) + lo
    Wt = 0.5 * (hi - lo) * w
    LQ, TT = np.meshgrid(U, T_, indexing="ij")
    W2 = Wu[:, None] * Wt[None, :]

    def logf(th):
        mq_, mt_, lsq_, lst_, wk = th
        sq, st = np.exp(lsq_), np.exp(lst_)
        z = (LQ - mq_) / sq
        rr = (TT - mt_ + wk * (LQ - ref)) / st
        return -0.5 * (z * z + rr * rr) - lsq_ - lst_ - np.log(2 * np.pi)
    return W2, logf, np.array([mq, mt, lsq, lst, walk])


def _brute_pair_information(preds, sel, P, h=1e-5):
    """Pair information in (theta_1, ..., theta_K, log P) by brute force from the likelihood's definition: the line
    crosses with probability P, and given a crossing row k is seen with the density f_k on its selected region
    (independently), missed with m_k = 1 - int f_k. Every outcome pattern: a non-empty seen set S has likelihood
    P prod_{k not in S} m_k prod_{k in S} f_k(y_k); its information is summed with the grid moments of the scores of
    the seen rows (int f, int f u, int f u u^T, u = grad log f by central differences); the silent pair has likelihood
    1 - P + P prod_k m_k, its score by central differences too."""
    from itertools import combinations
    K_ = len(preds)
    D = 5 * K_ + 1
    grids = [_row_grid(p_, sel) for p_ in preds]
    p, mu, C, dlm = [], [], [], []
    for k, (W2, logf, th0) in enumerate(grids):
        f0 = np.exp(logf(th0))
        u = np.zeros((D,) + f0.shape)
        dm = np.zeros(D)
        for a in range(5):
            e = np.zeros(5)
            e[a] = h
            u[5 * k + a] = (logf(th0 + e) - logf(th0 - e)) / (2 * h)
            pu, pd = np.sum(W2 * np.exp(logf(th0 + e))), np.sum(W2 * np.exp(logf(th0 - e)))
            dm[5 * k + a] = (np.log1p(-pu) - np.log1p(-pd)) / (2 * h)
        p.append(np.sum(W2 * f0))
        mu.append(np.einsum("ab,iab->i", W2 * f0, u))
        C.append(np.einsum("ab,iab,jab->ij", W2 * f0, u, u))
        dlm.append(dm)
    m = 1 - np.array(p)
    eP = np.zeros(D)
    eP[-1] = 1.0
    I = np.zeros((D, D))
    for size in range(1, K_ + 1):
        for S in combinations(range(K_), size):
            out = [k for k in range(K_) if k not in S]
            c = eP + sum((dlm[k] for k in out), np.zeros(D))
            pref = P * np.prod(m[out]) if out else P

            def prod_p(excl):
                return np.prod([p[k] for k in S if k not in excl])
            blk = prod_p(()) * np.outer(c, c)
            for k in S:
                blk += prod_p((k,)) * (np.outer(c, mu[k]) + np.outer(mu[k], c) + C[k])
                for j in S:
                    if j != k:
                        blk += prod_p((k, j)) * np.outer(mu[k], mu[j])
            I += pref * blk

    def logL0(th):
        ms = []
        for k, (W2, logf, _) in enumerate(grids):
            ms.append(1 - np.sum(W2 * np.exp(logf(th[5 * k:5 * k + 5]))))
        return np.log(1 - np.exp(th[-1]) + np.exp(th[-1]) * np.prod(ms))
    th = np.concatenate([g[2] for g in grids] + [[np.log(P)]])
    s0 = np.zeros(D)
    for a in range(D):
        e = np.zeros(D)
        e[a] = h
        s0[a] = (logL0(th + e) - logL0(th - e)) / (2 * h)
    I += np.exp(logL0(th)) * np.outer(s0, s0)
    return I


def _predictions(n, seed=4):
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection
    rng = np.random.default_rng(seed)
    pred = CrossingPrediction(rng.uniform(0.5, 4.5, n), rng.uniform(30, 50, n), np.log(rng.uniform(0.2, 0.8, n)),
                              np.log(rng.uniform(1.0, 3.0, n)), rng.uniform(0.0, 1.0, n), np.log(40.0))
    sel = Selection(np.full(n, np.log(5.0)), np.full(n, 30.0), np.full(n, 52.0))
    return pred, sel


def _pair_inputs(preds, sel):
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection
    n = len(preds)
    pred = CrossingPrediction(*(np.array([pp[i] for pp in preds]) for i in range(6)))
    sl = Selection(*(np.full(n, v) for v in sel))
    A, m, g = K._seen_information(pred, sl)
    return A, m, g


def _pack(A, m, g, slots, K_=4):
    """One pair with the given rows in ``slots`` (the other slots absent: never seen)."""
    A4, m4, g4 = np.zeros((1, K_, 6, 6)), np.ones((1, K_)), np.zeros((1, K_, 6))
    A4[0, slots], m4[0, slots], g4[0, slots] = A, m, g
    return A4, m4, g4


PAIR_ROWS = [(np.log(12.0), 40.0, np.log(0.45), np.log(1.8), 0.6, np.log(40.0)),
             (np.log(7.0), 42.0, np.log(0.5), np.log(2.0), 0.4, np.log(40.0)),
             (np.log(5.5), 38.0, np.log(0.6), np.log(1.6), 0.8, np.log(40.0)),
             (np.log(20.0), 41.0, np.log(0.4), np.log(2.2), 0.5, np.log(40.0))]


@pytest.mark.parametrize("P", [0.01, 0.4, 0.999])
@pytest.mark.parametrize("slots", [(0,), (0, 2), (0, 1, 3), (0, 1, 2, 3)])
def test_pair_information_matches_brute_force(P, slots):
    """Every block of the pair information (rows' predictors and log P, the threshold aside: it keeps the
    detection-only convention) against the outcome-pattern sum; absent slots carry nothing."""
    sel = (np.log(5.0), 34.0, 48.0)
    preds = [PAIR_ROWS[k] for k in slots]
    A, m, g = _pair_inputs(preds, sel)
    I = K._pair_hurdle_information(*_pack(A, m, g, list(slots)), np.array([P]), np.array([1 - P]))[0]
    np.testing.assert_allclose(I, I.T, rtol=1e-12)
    idx = [6 * k + a for k in slots for a in range(5)] + [24]
    others = [i for i in range(25) if i not in idx and i % 6 != 5]
    np.testing.assert_allclose(I[np.ix_(others, range(25))], 0.0, atol=0)
    ref = _brute_pair_information(preds, sel, P)
    np.testing.assert_allclose(I[np.ix_(idx, idx)], ref, rtol=2e-3, atol=2e-5 * np.abs(ref).max())


def test_pair_information_not_inflated_by_rows():
    """The crossing is one outcome however many SiPMs read the bar. Its information on log P is that of the outcome
    with the silent pair merged: P (1 - M) / (1 - P + P M) with M = prod_k m_k, the same as one row with miss
    probability M, never above P / (1 - P) (the crossing observed), and equal to it for signals always seen; rows
    counted as independent outcomes would give K times that."""
    sel = (np.log(5.0), 34.0, 48.0)
    wide = (np.log(5.0), 10.0, 70.0)                     # > 15 sigma_t either side of the bright rows' mean time
    rng = np.random.default_rng(11)
    for P in (0.02, 0.3, 0.8, 0.99):
        I1 = None
        for K_ in (1, 2, 3, 4):
            # bright rows: always seen given a crossing
            bright = [(np.log(400.0), 41.0, np.log(0.4), np.log(1.8), 0.5, np.log(40.0))] * K_
            A, m, g = _pair_inputs(bright, wide)
            assert m.max() < 1e-12
            I = K._pair_hurdle_information(*_pack(A, m, g, list(range(K_))), np.array([P]), np.array([1 - P]))[0]
            np.testing.assert_allclose(I[24, 24], P / (1 - P), rtol=1e-9)
            # the log P information after profiling the rows' predictors (Schur complement) is not above it either
            keep = [6 * k + a for k in range(K_) for a in range(5)]
            Hb = I[np.ix_(keep, keep)]
            prof = I[24, 24] - I[24, keep] @ np.linalg.pinv(Hb, rcond=1e-12) @ I[keep, 24]
            assert prof <= P / (1 - P) * (1 + 1e-9)
            I1 = I[24, 24] if I1 is None else I1
            np.testing.assert_allclose(I[24, 24], I1, rtol=1e-12)
            # faint rows: equal to one row whose miss probability is the product
            faint = [(np.log(rng.uniform(3, 9)), 41.0, np.log(0.5), np.log(1.8), 0.5, np.log(40.0)) for _ in range(K_)]
            A, m, g = _pair_inputs(faint, sel)
            I = K._pair_hurdle_information(*_pack(A, m, g, list(range(K_))), np.array([P]), np.array([1 - P]))[0]
            M = np.prod(m)
            Is = K._pair_hurdle_information(np.zeros((1, 1, 6, 6)), np.array([[M]]), np.zeros((1, 1, 6)),
                                            np.array([P]), np.array([1 - P]))[0]
            np.testing.assert_allclose(I[24, 24], Is[6, 6], rtol=1e-12)
            np.testing.assert_allclose(I[24, 24], P * (1 - M) / (1 - P + P * M), rtol=1e-12)
            assert I[24, 24] <= P / (1 - P) * (1 + 1e-12)


def test_pair_information_limits():
    from hepsimlib.likelihood.censored import censored_information
    n = 40
    pred, sel = _predictions(4 * n)
    A, m, g = K._seen_information(pred, sel)
    Ic = censored_information(pred, sel)
    np.testing.assert_allclose(A + g[:, :, None] * g[:, None, :] / m[:, None, None], Ic, rtol=1e-8,
                               atol=1e-11 * np.abs(Ic).max())
    A4, m4, g4 = A.reshape(n, 4, 6, 6), m.reshape(n, 4), g.reshape(n, 4, 6)
    # P = 1: the rows are the independent censored rows
    I = K._pair_hurdle_information(A4, m4, g4, np.ones(n), np.zeros(n))
    blk = I[:, :24, :24].reshape(n, 4, 6, 4, 6)
    for k in range(4):
        np.testing.assert_allclose(blk[:, k, :, k], Ic.reshape(n, 4, 6, 6)[:, k], rtol=1e-8,
                                   atol=1e-11 * np.abs(Ic).max())
        for j in range(4):
            if j != k:
                np.testing.assert_allclose(blk[:, k, :, j], 0.0, atol=1e-14 * np.abs(Ic).max())
    # positive semi-definite for any P, and symmetric
    for P in (1e-3, 0.3, 0.97, 1 - 1e-9):
        Ip = K._pair_hurdle_information(A4, m4, g4, np.full(n, P), np.full(n, 1 - P))
        np.testing.assert_allclose(Ip, np.swapaxes(Ip, 1, 2), rtol=0, atol=0)
        ev = np.linalg.eigvalsh(Ip)
        assert np.all(ev.min(1) > -1e-9 * ev.max(1)), P


def _pair_rows(n_pairs, rows_per_pair, nP, G, seed=9, bright=False):
    """Synthetic smeared rows grouped in pairs (bar = pair, channel = 4 bar + SiPM slot): per-pair log P, miss and
    DlogP, per-row censored predictions and Jacobians (no B_bd)."""
    from hepsimlib.likelihood.censored import CrossingPrediction, Selection
    rng = np.random.default_rng(seed)
    pair, sipm = [], []
    for q in range(n_pairs):
        k = rows_per_pair if rows_per_pair else rng.integers(1, 5)
        pair += [q] * k
        sipm += sorted(rng.choice(4, k, replace=False))
    pair, sipm = np.array(pair), np.array(sipm)
    n = len(pair)
    Pp = rng.uniform(0.02, 0.98, n_pairs)
    DlP = rng.normal(size=(n_pairs, G))
    if bright:
        pred = CrossingPrediction(np.full(n, np.log(400.0)), np.full(n, 41.0), np.full(n, np.log(0.4)),
                                  np.full(n, np.log(1.8)), np.full(n, 0.5), np.log(40.0))
        sel = Selection(np.full(n, np.log(5.0)), np.full(n, 10.0), np.full(n, 70.0))
    else:
        pred, sel = _predictions(n, seed)
    return dict(pair=pair, sipm=sipm, ch=4 * pair + sipm, logP=np.log(Pp)[pair], miss=(1 - Pp)[pair],
                DlogP=DlP[pair], pred=pred, sel=sel, Jg=rng.normal(size=(n, 6, nP)),
                Jb=np.concatenate([rng.normal(size=(n, 6, 2)), np.zeros((n, 6, 1))], 2), w=np.ones(n))


def _blocks(r, Jg=None):
    return K.pair_blocks(r["pair"], r["sipm"], r["ch"], r["logP"], r["miss"], r["DlogP"], r["pred"], r["sel"],
                         r["Jg"] if Jg is None else Jg, r["Jb"], r["w"])


def test_pair_blocks_equal_the_dense_assembly():
    """The accumulation of smeared pairs (k2_forecast.pair_blocks, used by cosmic_partial) equals J^T I J with each
    pair's dense Jacobian over the globals and its channels' (e, o, B_bd), I from _pair_hurdle_information."""
    nP, G = 7, 3
    r = _pair_rows(9, 0, nP, G)
    blk = _blocks(r)
    chans = np.unique(r["ch"])
    ci = {c: i for i, c in enumerate(chans)}
    Dn = nP + 3 * len(chans)
    H = np.zeros((Dn, Dn))
    A, m, g = K._seen_information(r["pred"], r["sel"])
    for q in np.unique(r["pair"]):
        rows = np.flatnonzero(r["pair"] == q)
        A4, m4, g4 = np.zeros((1, 4, 6, 6)), np.ones((1, 4)), np.zeros((1, 4, 6))
        A4[0, r["sipm"][rows]], m4[0, r["sipm"][rows]], g4[0, r["sipm"][rows]] = A[rows], m[rows], g[rows]
        P = np.exp(r["logP"][rows[0]])
        I = K._pair_hurdle_information(A4, m4, g4, np.array([P]), np.array([r["miss"][rows[0]]]))[0]
        J = np.zeros((25, Dn))
        for i in rows:
            k = r["sipm"][i]
            J[6 * k:6 * k + 6, :nP] = r["Jg"][i]
            c0 = nP + 3 * ci[r["ch"][i]]
            J[6 * k:6 * k + 6, c0:c0 + 3] = r["Jb"][i]
        J[24, :G] = r["DlogP"][rows[0]]
        H += J.T @ I @ J
    tol = dict(rtol=1e-10, atol=1e-10 * np.abs(H).max())
    np.testing.assert_allclose(blk["H_gg"], H[:nP, :nP], **tol)
    np.testing.assert_array_equal(blk["channels"], chans)
    for c, gb, bb in zip(blk["channels"], blk["H_gb"], blk["H_bb"]):
        c0 = nP + 3 * ci[c]
        np.testing.assert_allclose(gb, H[:nP, c0:c0 + 3], **tol)
        np.testing.assert_allclose(bb, H[c0:c0 + 3, c0:c0 + 3], **tol)
    # every coupling of two channels is listed once (c1 < c2), and only channels of one bar couple
    seen = set()
    for (a, b), B in zip(blk["cc_channels"], blk["H_cc"]):
        assert a < b and a // 4 == b // 4
        seen.add((a, b))
        np.testing.assert_allclose(B, H[nP + 3 * ci[a]:nP + 3 * ci[a] + 2, nP + 3 * ci[b]:nP + 3 * ci[b] + 2], **tol)
    for a in chans:
        for b in chans:
            if a < b and (a, b) not in seen:
                np.testing.assert_allclose(H[nP + 3 * ci[a]:nP + 3 * ci[a] + 3, nP + 3 * ci[b]:nP + 3 * ci[b] + 3], 0.0,
                                           atol=0)
    assert len(seen) > 0
    with pytest.raises(ValueError, match="one slot"):
        K.pair_blocks(np.array([0, 0]), np.array([1, 1]), np.array([1, 1]), *([None] * 8))


@pytest.mark.parametrize("rows_per_pair", [1, 2, 3, 4])
def test_pair_blocks_count_the_crossing_once(rows_per_pair):
    """Rows always seen given a crossing and a response that does not depend on the geometry: the geometry information
    of the accumulated pairs is that of the crossing outcomes alone, sum_pairs P / (1 - P) DlogP DlogP^T, the same for
    1 to 4 SiPM rows per bar."""
    nP, G = 5, 3
    r = _pair_rows(12, rows_per_pair, nP, G, seed=17, bright=True)
    blk = _blocks(r, Jg=np.zeros_like(r["Jg"]))
    first = np.unique(r["pair"], return_index=True)[1]
    P = np.exp(r["logP"][first])
    ref = np.einsum("q,qa,qb->ab", P / (1 - P), r["DlogP"][first], r["DlogP"][first])
    np.testing.assert_allclose(blk["H_gg"][:G, :G], ref, rtol=1e-9)
    np.testing.assert_allclose(blk["H_gg"][G:], 0.0, atol=0)


def test_ramp_spread_is_the_cell_second_moment():
    """On a segment where the chord is partly inside (inside length linear in u, zero at the shifted face) a cell's
    mean of PE^2 over a uniform position equals PE_c^2 (1 + kap); kap is zero on the fully inside segment and its
    derivative in the half extent equals a central difference."""
    H, sm = 25.42, SM.Smear(24.0)
    for E in (1.9, -6.0, 31.0):                          # r < H, negative extent, r > H (the chord wider than the bar)
        r = abs(E)
        u, h = SM.across_cells(H, r, sm)
        ok = np.ones((1, len(u)), bool)
        kap, dkap = SM.ramp_spread(u[None], h[None], ok, np.array([H]), np.array([E]), np.array([[1.0]]))

        def inside(x):
            return np.clip(np.minimum(x + r, H) - np.maximum(x - r, -H), 0.0, None)
        for c, w, k in zip(u, h, kap[0]):
            x = c + w * (np.arange(4000) + 0.5) / 4000 - 0.5 * w
            f = inside(x)
            if abs(c) <= abs(H - r):
                assert k == 0.0
                continue
            np.testing.assert_allclose(np.mean(f ** 2), inside(c) ** 2 * (1 + k), rtol=1e-6)
        e = 1e-6
        kp = SM.ramp_spread(u[None], h[None], ok, np.array([H]), np.array([E + e]), np.array([[1.0]]))[0]
        km = SM.ramp_spread(u[None], h[None], ok, np.array([H]), np.array([E - e]), np.array([[1.0]]))[0]
        np.testing.assert_allclose(dkap[0, :, 0], (kp - km)[0] / (2 * e), rtol=1e-5, atol=1e-9)


def test_cells_follow_sigma():
    # no cell wider than sigma / 2, so the midpoint rule on the Gaussian weights stays accurate at small sigma (the fixed
    # 2 HW / across_cells grid alone misses the coverage by ~25 % at sigma = 2 mm); at sigmas of tens of mm the cells are
    # those of the fixed grid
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
    assert pt["smear"]["sigma_mm"] == 24.0 and pt["smear"]["row_model"] == "pair_hurdle" and pt["n_chords"] > 0
    # the SiPMs of a bar share its crossing: their channels' (e, o) couple, and the dense information with those
    # couplings (globals, then e and o per channel) is symmetric and positive semi-definite
    cc, Hcc = pt["cc_channels"], pt["H_cc"]
    assert len(cc) > 0 and np.all(cc[:, 0] < cc[:, 1]) and np.all(cc[:, 0] // 4 == cc[:, 1] // 4)
    chans = pt["channels"]
    nP, nC = H.shape[0], len(chans)
    Hd = np.zeros((nP + 2 * nC, nP + 2 * nC))
    Hd[:nP, :nP] = H
    eo = lambda c, a: nP + a * nC + np.searchsorted(chans, c)  # noqa: E731
    for i_, c in enumerate(chans):
        for a in range(2):
            Hd[:nP, eo(c, a)] = Hd[eo(c, a), :nP] = pt["H_gb"][i_, :, a]
            for b in range(2):
                Hd[eo(c, a), eo(c, b)] = pt["H_bb"][i_, a, b]
    for (c1, c2), B in zip(cc, Hcc):
        for a in range(2):
            for b in range(2):
                Hd[eo(c1, a), eo(c2, b)] += B[a, b]
                Hd[eo(c2, b), eo(c1, a)] += B[a, b]
    evd = np.linalg.eigvalsh(Hd)
    assert evd.min() > -1e-8 * evd.max()
    comb = K.combine([pt], nom)
    np.testing.assert_allclose(comb["S"], comb["S"].T, rtol=1e-10, atol=1e-10 * np.abs(comb["S"]).max())
    gi = {n: i for i, n in enumerate(pt["names"])}
    for name in ("EX.az", "EX0.dwidth", "EX0.log_atten", "walk"):
        assert H[gi[name], gi[name]] > 0, name
    # a coarser resolution carries less transverse information on the sector
    assert out["float64", 76.0]["H_gg"][gi["EX.az"], gi["EX.az"]] < H[gi["EX.az"], gi["EX.az"]]
    d64, d32 = np.diag(H), np.diag(out["float32", 24.0]["H_gg"])
    ok = d64 > 1e-6 * d64.max()
    np.testing.assert_allclose(d32[ok], d64[ok], rtol=3e-2)
