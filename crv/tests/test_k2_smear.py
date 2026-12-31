"""Per-line offset profile of the K2 cosmic rows (objective.k2_smear; k2_forecast.smeared_local_information,
smeared_maps and LineProfile) on the synthetic EX layer of test_expected_mode.

Fast tests drive ``k2_smear.evaluate`` with the exact chord inputs of ``k2_forecast.chord_inputs`` and a synthetic,
separable response (the chord's inside fraction across and along the bar times an attenuation): the pair masses are
the analytic crossing probabilities; the offset-averaged information of every (line, bar, SiPM) equals a brute-force
average over a fine offset grid of the exact rows (1D across the bar away from the ends, 2D near an end; with edge
smoothing the brute force uses the response of Gaussian-smeared faces), with float64 and float32 chord inputs and
forward; and after the per-line profile no line carries more than 1 / sigma^2 on a translation across the bars, in
float64 and float32. ``LineProfile`` equals the dense Schur complement. Strip groups (``edge_model`` "mixture",
``k2_forecast.smeared_mixture_information``): a group of one point converges to its rows' information; on the synthetic
layer every group is one strip of one pair, its points held at their place there carry no shift of the chord, and the
group no information on the offset across its strip, in float64 and float32; the mixture is below the weighted sum
of its points' rows and well below it on the threshold; groups accumulate (globals, channels, cross-channel couplings,
profile) as their dense information with the offset profiled. The slow tests use the traced expected forward
(``ChordForward``): a smeared ``cosmic_partial`` in float64 and float32 (symmetric, positive semi-definite with the
cross-channel couplings, bounded by n_lines / sigma^2 on a translation across the bars, less transverse information at
a coarser resolution), and at a 1 mm resolution on lines through the bar centres the information of the exact path on
the parameters that do not move the line."""
import numpy as np
import pytest
from scipy.stats import norm

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from jax.scipy.special import ndtr  # noqa: E402

from crvfastsim.objective import k2_forecast as K  # noqa: E402
from crvfastsim.objective import k2_smear as SM  # noqa: E402
from test_expected_mode import HALF_LENGTH, _geometry  # noqa: E402

NBARS = 8
HALF_T, HALF_W = 9.64, 25.42
BETA = 1000.0 / np.hypot(1000.0, 105.658)
LAMBDA, SPEED, R0 = 3000.0, 160.0, 40.0
NOM = K.Nominal()
LOG_THR = float(np.log(NOM.threshold_pe))
TH0 = np.zeros(K.N_GEO)


def _lines(geom, n, seed=3, slope=0.2, end_frac=0.3, x_frac=0.8, z_spread=30.0, min_slope=0.0):
    """Lines through the layer (detector frame at y = 0, detector z0 = 0); a fraction near the bar ends. ``min_slope``
    keeps the chords' extent across the bars away from zero."""
    rng = np.random.default_rng(seed)
    bar = rng.integers(0, geom.nbars, n)
    c = geom.center[bar]
    x = rng.uniform(-x_frac, x_frac, n) * HALF_LENGTH
    m = rng.random(n) < end_frac
    x[m] = np.sign(rng.normal(size=m.sum())) * HALF_LENGTH * rng.uniform(0.93, 1.04, m.sum())
    z = c[:, 2] + rng.uniform(-z_spread, z_spread, n)
    sx, sz = rng.normal(0, slope, n), rng.normal(0, slope, n)
    sz = np.where(np.abs(sz) < min_slope, np.copysign(min_slope, sz), sz)
    y = c[:, 1]
    return dict(x0=x - sx * y - K.DET_X_OFFSET, z0=z - sz * y, t0=rng.uniform(50, 150, n), sx=sx, sz=sz)


def _first(lines, n):
    """The first ``n`` lines (a cheaper case of the same set: the wide plans of sigma = 76 mm)."""
    return _pick(lines, np.arange(n))


def _pick(lines, idx):
    """The lines ``idx`` of a set (a cheaper case that keeps the set's lines near and beyond the bar ends)."""
    return {k: np.asarray(v)[idx] for k, v in lines.items()}


def _S(z, se):
    a = z / se
    return z * ndtr(a) + se * jnp.exp(-0.5 * a * a) / np.sqrt(2 * np.pi)


def _overlap(a, b, H, se=0.0):
    """Fraction of the segment [a, b] inside [-H, H] (an indicator for a point); ``se`` > 0: each face smeared by an
    independent Gaussian of that width (as ``k2_smear.soft_overlap``)."""
    lo, hi = jnp.minimum(a, b), jnp.maximum(a, b)
    L = hi - lo
    if se > 0:
        inside = _S(hi + H, se) - _S(hi - H, se) - _S(lo + H, se) + _S(lo - H, se)
        m = 0.5 * (a + b)
        pt = ndtr((H - m) / se) - ndtr((-H - m) / se)
    else:
        inside = jnp.clip(jnp.minimum(hi, H) - jnp.maximum(lo, -H), 0.0, None)
        pt = jnp.where(jnp.abs(0.5 * (a + b)) < H, 1.0, 0.0)
    return jnp.where(L > 1e-9, inside / jnp.where(L > 1e-9, L, 1.0), pt)


def _synthetic_response(loc, HL, se=0.0):
    """(log PE, mean time) [4] per SiPM of a chord (synthetic, separable): R0 x inside fraction across x inside
    fraction along x exp(-distance to the SiPM end / LAMBDA); time = mean chord time + distance / SPEED. SiPMs 0, 1
    read the -HL end, 2, 3 the +HL end."""
    dt = loc.dtype
    fw = _overlap(loc[1], loc[4], HALF_W, se)
    fl = _overlap(loc[2], loc[5], HL, se)
    lm = 0.5 * (loc[2] + loc[5])
    dist = jnp.stack([HL + lm, HL + lm, HL - lm, HL - lm])
    pe = R0 * fw * fl * jnp.exp(-dist / LAMBDA) * jnp.asarray([1.0, 0.9, 1.1, 1.0], dt)
    q = jnp.log(jnp.maximum(pe, jnp.finfo(dt).tiny))
    t = 0.5 * (loc[6] + loc[7]) + dist / SPEED
    return jnp.stack([q, t], 1)                                            # [4, 2]


def _synthetic_forward(se=0.0, dtype="float64", chunk=1 << 15):
    """``forward(bar, loc)`` of ``k2_smear.evaluate`` for the synthetic response, evaluated in ``dtype``."""
    dt = jnp.dtype(dtype)
    resp = lambda l_: _synthetic_response(l_, HALF_LENGTH, se)  # noqa: E731
    f = jax.jit(jax.vmap(resp))
    jf = jax.jit(jax.vmap(jax.jacfwd(resp)))

    def forward(bars, loc):
        loc = np.asarray(loc, np.float64)
        n = len(loc)
        v, J = np.zeros((n, 4, 2)), np.zeros((n, 4, 2, 9))
        for i in range(0, n, chunk):
            x = loc[i:i + chunk]
            m = len(x)
            mp = max(256, 1 << int(np.ceil(np.log2(m))))                 # padded shapes: few compiles
            xj = jnp.asarray(np.concatenate([x, np.repeat(x[:1], mp - m, 0)]), dt)
            v[i:i + m] = np.asarray(f(xj), np.float64)[:m]
            J[i:i + m] = np.asarray(jf(xj), np.float64)[:m]
        J = np.concatenate([J, np.zeros(J.shape[:3] + (2,))], -1)
        have = np.isfinite(v[..., 0])                    # as ChordForward: a chord without light floors at log tiny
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


PAIR_KEYS = ("line", "bar", "J", "dcol", "mass", "X", "E")
ROW_KEYS = ("sipm", "w", "q", "t", "Jq", "Jt", "xl")


def _rows(pl, th, chord_fn, forward, sm, max_nodes=4096):
    """``evaluate`` over all groups of a plan, the calls' pairs and rows concatenated (rows stay sorted by key);
    ``near`` per pair."""
    out = [SM.evaluate(pl, g0, g1, th, chord_fn, forward, sm, log_threshold=LOG_THR)
           for g0, g1 in SM.chunks(pl, max_nodes)]
    r = {k: np.concatenate([o[k] for o in out]) for k in PAIR_KEYS + ROW_KEYS}
    off = np.cumsum([0] + [o["n_pairs"] for o in out[:-1]])
    r["pair"] = np.concatenate([o["pair"] + c for o, c in zip(out, off)])
    r["near"] = pl["near"][pl["pair_grp"]]
    return r


def _local(r):
    return K.smeared_local_information(r, NOM, np.zeros(len(r["q"])))


@pytest.fixture(scope="module")
def geom():
    return _geometry(NBARS)


# ---------------------------------------------------------------------------------------------------------------------
# Cells and points

def test_cells_follow_sigma():
    # no cell wider than sigma / 2, so the midpoint rule on the Gaussian weights stays accurate at small sigma; at
    # sigmas of tens of mm the cells are those of the fixed grid
    from math import erf, sqrt
    HW = 25.0
    for sigma in (2.0, 6.0, 24.0, 76.0):
        for se in (0.0, 0.5):
            sm = SM.Smear(sigma, edge_sigma_mm=se)
            for r in (0.5, 6.5):
                c, h = SM.across_cells(HW, r, sm)
                assert h.max() <= 0.5 * sigma + 1e-9 and abs(h.sum() - 2 * (HW + r)) < 1e-9
                for X in (0.0, 0.5 * HW, HW):
                    quad = np.sum(h * np.exp(-0.5 * ((c - X) / sigma) ** 2)) / (sqrt(2 * np.pi) * sigma)
                    exact = 0.5 * (erf((HW + r - X) / (sqrt(2) * sigma)) - erf((-HW - r - X) / (sqrt(2) * sigma)))
                    assert abs(quad - exact) < 3e-2 * exact, (sigma, r, X, quad, exact)
                if sigma >= 24:
                    c0, h0 = SM._cells(SM._segments(HW, r, 4 * se), 2 * HW / sm.across_cells, (0, 2),
                                       sm.max_ramp_cells)
                    np.testing.assert_array_equal(c, c0)
                    np.testing.assert_array_equal(h, h0)
                # within a window (the bars in reach) the cells still cover the crossing interval, with tail cells
                # beyond each side of the window, one per segment piece there (none straddles a segment break); the
                # end cells carry the edge flags
                lo, hi = 0.3 * HW - 4 * sigma, 0.3 * HW + 4 * sigma
                cw, hw_ = SM.across_cells(HW, r, sm, lo, hi)
                assert abs(hw_.sum() - 2 * (HW + r)) < 1e-9
                tail = (cw + 0.5 * hw_ <= lo + 1e-9) | (cw - 0.5 * hw_ >= hi - 1e-9)
                assert tail.sum() <= 6
                br = SM._segments(HW, r, 4 * se)
                a_, b_ = cw - 0.5 * hw_, cw + 0.5 * hw_
                assert not np.any(tail[:, None] & (a_[:, None] < br[None, 1:3] - 1e-9)
                                  & (b_[:, None] > br[None, 1:3] + 1e-9))
                fl = SM._edge_flags(cw, hw_, HW, r)
                assert np.sum(fl & 1) == 1 and np.sum((fl & 2) > 0) == 1
                assert fl[np.argmin(cw)] & 1 and fl[np.argmax(cw)] & 2


def test_segments_widen_inwards_with_the_edge_smoothing():
    HW, r = 25.0, 3.0
    for se in (0.0, 0.5):
        np.testing.assert_allclose(SM._segments(HW, r, 4 * se), [-HW - r, -(HW - r - 4 * se), HW - r - 4 * se, HW + r])
    # strips that would overlap stop at the centre
    np.testing.assert_allclose(SM._segments(2.0, 1.5, 4.0), [-3.5, 0.0, 0.0, 3.5])
    assert SM.Smear(24.0).edge_sigma_mm == 0.5
    with pytest.raises(ValueError):
        SM.Smear(24.0, edge_sigma_mm=-1.0)


@pytest.mark.parametrize("se", [0.0, 0.5])
def test_soft_overlap_is_the_edge_average(se):
    x = np.linspace(-3.0, 9.0, 121)
    two_r = 4.0
    o, dSx, dSy = SM.soft_overlap(x, two_r, se)
    if se == 0:
        np.testing.assert_allclose(o, np.clip(x, 0, two_r), atol=1e-15)
    else:
        e = np.linspace(-10 * se, 10 * se, 20001)
        we = norm.pdf(e, 0, se) * (e[1] - e[0])
        ref = (np.maximum(x[:, None] + e, 0) - np.maximum(x[:, None] - two_r + e, 0)) @ we
        np.testing.assert_allclose(o, ref, atol=1e-6)
        h = 1e-6
        op, _, _ = SM.soft_overlap(x + h, two_r, se)
        om, _, _ = SM.soft_overlap(x - h, two_r, se)
        np.testing.assert_allclose(dSx - dSy, (op - om) / (2 * h), atol=1e-6)


@pytest.mark.parametrize("se", [0.0, 0.5])
def test_ramp_points_cover_the_cells(se):
    sm = SM.Smear(24.0, edge_sigma_mm=se)
    two_r = np.array([4.0, 4.0, 4.0, 0.5, 4.0])
    xc = np.array([0.5, 1.5, 3.5, 0.25, 2.0])
    h = np.array([1.0, 1.0, 1.0, 0.5, 1.0])
    touch = xc - 0.5 * h <= 1e-9
    q = np.log(R0 * np.clip(xc, 0, two_r) / two_r)
    x, dx = SM.ramp_points(xc, h, two_r, touch, q, q - 0.2, sm, LOG_THR)
    assert x.shape == (len(xc), SM.ramp_panels(sm) * sm.ramp_points) and np.all(dx >= 0)
    lo = np.where(touch, -4 * se if se > 0 else 0.0, xc - 0.5 * h)
    assert np.all(x >= lo[:, None] - 1e-12) and np.all(x <= (xc + 0.5 * h)[:, None] + 1e-12)
    span = dx.sum(1)
    np.testing.assert_allclose(span[~touch], h[~touch], rtol=1e-9)
    # a touching cell: from -4 edge sigmas, or (exact edges) from 10 e-folds of PE below the threshold crossing
    np.testing.assert_allclose(span[touch], (xc + 0.5 * h - lo)[touch], rtol=1e-3 if se == 0 else 1e-9)
    # points below the brightest SiPM's threshold crossing (the information peaks there)
    x_thr = np.clip(xc, 0, two_r) * np.exp(LOG_THR - q)
    assert np.all((x < x_thr[:, None]).any(1)[touch])
    if se > 0:
        # the smoothed saturation's start (2 r - 4 se = 2 inside the last cell, [1.5, 2.5]) is a panel break
        brk = two_r[-1] - 4 * se
        assert ((x[-1] < brk) & (dx[-1] > 0)).any() and ((x[-1] > brk) & (dx[-1] > 0)).any()


def test_plan_reaches_neighbouring_bars(geom):
    lines = _lines(geom, 30, seed=2)
    p, d, _ = _context(geom, lines)
    for s, lo in ((24.0, 3), (76.0, 6)):
        pl = SM.plan(p, d, geom, SM.Smear(s), ["EX"])["EX"]
        per_group = np.bincount(pl["pair_grp"])
        assert np.median(per_group) >= lo
        # one group per (line, layer class): the synthetic layer has one class
        assert len(pl["line"]) == len(np.unique(pl["line"]))
        assert np.all(np.bincount(pl["node_grp"]) >= SM.Smear(s).across_cells)


@pytest.mark.parametrize("se", [0.0, 0.5])
@pytest.mark.parametrize("sigma", [24.0, 76.0])
def test_pair_mass_is_the_crossing_probability(geom, se, sigma):
    lines = _lines(geom, 30, seed=2, end_frac=0.4)
    p, d, chord_fn = _context(geom, lines)
    sm = SM.Smear(sigma, edge_sigma_mm=se)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    r = _rows(pl, TH0, chord_fn, _synthetic_forward(), sm)
    near = r["near"]
    assert near.any() and (~near).any()

    def prob(X, r_, H):
        return norm.cdf((H + r_ - X) / sigma) - norm.cdf((-H - r_ - X) / sigma)
    Pw = prob(r["X"][:, 0], np.abs(r["E"][:, 0]), HALF_W)
    Pl = prob(r["X"][:, 1], np.abs(r["E"][:, 1]), HALF_LENGTH)
    np.testing.assert_allclose(r["mass"], np.where(near, Pw * Pl, Pw), rtol=1e-9, atol=1e-13)
    # far pairs leave out only the along tails beyond n_sigma
    assert np.all(Pl[~near] > 1 - 2 * norm.sf(sm.n_sigma))
    # rows only for pairs above min_weight; with exact edges every point of the synthetic response has light, so the
    # weights of a (pair, SiPM) sum to the pair's mass (the ramp points less the sliver below their floor)
    assert np.all(r["mass"][r["pair"]] >= sm.min_weight)
    if se == 0:
        key = 4 * r["pair"] + r["sipm"]
        uk, inv = np.unique(key, return_inverse=True)
        np.testing.assert_allclose(np.bincount(inv, r["w"]), r["mass"][uk // 4], rtol=1e-4)


# ---------------------------------------------------------------------------------------------------------------------
# Offset-averaged information against a brute-force average

def _gl_panels(a, b, n, toward, d_min, n_gl):
    """Gauss-Legendre nodes and weights on ``n`` panels over [a, b], geometric towards a (``toward`` -1) or b (+1) from
    a first panel of ``d_min``, or uniform (0). No node sits on a panel edge, so a kink or jump of the integrand at a
    piece's end (the exact edges) costs nothing."""
    L = b - a
    if L <= 0:
        return np.zeros(0), np.zeros(0)
    if toward == 0:
        e = np.linspace(0.0, L, n + 1)
    else:
        e = np.r_[0.0, np.geomspace(min(d_min, 0.5 * L / n), L, n)]
        if toward > 0:
            e = L - e[::-1]
    gx, gw = np.polynomial.legendre.leggauss(n_gl)
    lo_, hi_ = a + e[:-1], a + e[1:]
    x = 0.5 * (lo_ + hi_)[:, None] + 0.5 * (hi_ - lo_)[:, None] * gx[None]
    return x.ravel(), (0.5 * (hi_ - lo_)[:, None] * gw[None]).ravel()


def _grid(H, r, se, lo, hi, n_log, n_mid):
    """Nodes u and measure du over [lo, hi] of the crossing interval of a chord of half extent r through faces at +-H
    with edges smoothed by ``se``. On each partly-inside strip, in the distance x past the shifted face: Gauss-Legendre
    panels graded towards the face (x = 0, where the PE vanishes and the edge information grows like 1 / x^2 down to
    the threshold) and towards the saturation at 2 min(r, H) (exact edges: a jump of the edge derivative), from -4 se
    up to 2 min(r, H) + 4 se; ``n_log`` points per graded piece. Uniform Gauss-Legendre panels in between (``n_mid``
    points)."""
    xk = 2.0 * min(r, H)                                     # the overlap saturates at 2 min(r, H)
    xb = min(xk + 4.0 * se, H + r)                           # (strips meet)
    n, g = max(2, n_log // 8), 8
    if se > 0:
        d_min = 1e-3 * se
        pieces = [(-4.0 * se, 0.0, 1), (0.0, 0.5 * xk, -1), (0.5 * xk, xk, 1), (xk, xb, -1)]
    else:
        d_min = 1e-7 * xk
        pieces = [(0.0, 0.5 * xk, -1), (0.5 * xk, xk, 1)]
    xs = [_gl_panels(a, b, n, t, d_min, g) for a, b, t in pieces]
    x = np.concatenate([v[0] for v in xs])
    dx = np.concatenate([v[1] for v in xs])
    parts = [(x - H - r, dx), (H + r - x, dx)]
    a, b = max(-H - r + xb, lo), min(H + r - xb, hi)
    if b > a:
        parts.append(_gl_panels(a, b, max(1, n_mid // 4), 0, 0.0, 4))
    u = np.concatenate([pc[0] for pc in parts])
    du = np.concatenate([pc[1] for pc in parts])
    keep = (u >= lo) & (u <= hi)
    return u[keep], du[keep]


def _brute_information(lc, sigma, se, along, fwd, n_log, n_mid, chunk=1 << 15):
    """Information per SiPM [4, K_LOC, K_LOC] of one (line, bar) pair with chord inputs ``lc`` [9], averaged by brute
    force over the line's offset: the exact rows (``fwd``) on the fine Gauss-Legendre grid of ``_grid`` across the bar
    (and along it for ``along``), Gaussian weights. Also which SiPMs had rows."""
    axes = (0, 1) if along else (0,)
    grids = []
    for ax in axes:
        X, E = 0.5 * (lc[1 + ax] + lc[4 + ax]), 0.5 * (lc[1 + ax] - lc[4 + ax])
        H = HALF_W if ax == 0 else HALF_LENGTH
        u, du = _grid(H, abs(E), se, X - 8 * sigma, X + 8 * sigma, n_log, n_mid)
        grids.append((u, du * norm.pdf(u, X, sigma), E))
    if along:
        (uw, ww, Ew), (ul, wl, El) = grids
        uw_, ul_ = np.repeat(uw, len(ul)), np.tile(ul, len(uw))
        w_ = np.outer(ww, wl).ravel()
    else:
        (uw_, w_, Ew), = grids
    Lam, seen = np.zeros((4, K.K_LOC, K.K_LOC)), np.zeros(4, bool)
    for i in range(0, len(w_), chunk):
        sl = slice(i, i + chunk)
        L = np.repeat(lc[None], len(w_[sl]), 0)
        L[:, 1], L[:, 4] = uw_[sl] + Ew, uw_[sl] - Ew
        if along:
            L[:, 2], L[:, 5] = ul_[sl] + El, ul_[sl] - El
        q, t, J, hv = fwd(np.zeros(len(L), np.int64), L)
        ip, isp = np.nonzero(hv & (q > SM.Q_FLOOR) & (w_[sl] > 0)[:, None])
        if not len(ip):
            continue
        order = np.argsort(isp, kind="stable")
        ip, isp = ip[order], isp[order]
        rows = dict(pair=np.zeros(len(ip), np.int64), sipm=isp, w=w_[sl][ip], q=q[ip, isp], t=t[ip, isp],
                    Jq=J[ip, isp, 0], Jt=J[ip, isp, 1])
        keys, lam = _local(rows)
        Lam[keys] += lam
        seen[keys] = True
    return Lam, seen


def _assert_information_close(La, Lb, tol):
    """|La - Lb| <= tol sqrt(d_i d_j) (d the larger diagonal of the two) entry by entry, per (pair, SiPM)."""
    d = np.sqrt(np.maximum(np.einsum("kii->ki", La), np.einsum("kii->ki", Lb)).clip(0, None))
    scale = d[:, :, None] * d[:, None, :] + 1e-12 * max(d.max() ** 2, 1e-300)
    err = np.abs(La - Lb) / scale
    assert err.max() < tol, (err.max(), np.unravel_index(err.argmax(), err.shape))


_BRUTE = {}


def _compare_with_brute(geom, lines, sigma, se, dtype, select, along, n_log, n_mid, tol):
    """``evaluate`` (chord inputs and forward in ``dtype``) against the float64 brute-force average on the pairs
    ``select(r, keys)``; the brute force of a pair is computed once for both dtypes."""
    p, d, chord_fn = _context(geom, lines, dtype)
    _, _, chord64 = _context(geom, lines)
    sm = SM.Smear(sigma, edge_sigma_mm=se)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    r = _rows(pl, TH0, chord_fn, _synthetic_forward(dtype=dtype), sm)
    keys, Lam = _local(r)
    pairs = select(r, keys)
    assert len(pairs) > 0
    soft = _synthetic_forward(se)
    loc64, _ = chord64(TH0, r["line"][pairs], r["bar"][pairs])
    La, Lb = [], []
    for pq, lc in zip(pairs, loc64):
        ck = (id(lines), sigma, se, along, int(r["line"][pq]), int(r["bar"][pq]))
        if ck not in _BRUTE:
            _BRUTE[ck] = _brute_information(lc, sigma, se, along, soft, n_log, n_mid)
        Lb_, seen = _BRUTE[ck]
        mine = keys // 4 == pq
        np.testing.assert_array_equal(np.flatnonzero(seen), keys[mine] % 4)
        La.append(Lam[mine])
        Lb.append(Lb_[seen])
    _assert_information_close(np.concatenate(La), np.concatenate(Lb), tol)


FAR_LINES = {}
# the 2D brute force near a bar end (points per graded piece, uniform points per axis): its product grid of ~1e5
# offsets is the cost of the near-end tests (96, 64 gave ~7e5 and the same answer to the tolerance)
NEAR_GRID = (48, 32)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("se", [0.0, 0.5])
@pytest.mark.parametrize("sigma", [3.0, 24.0, pytest.param(76.0, marks=pytest.mark.slow)])
def test_far_rows_equal_the_brute_force_offset_average(geom, dtype, se, sigma):
    """Away from the bar ends the rows keep the line's along-bar position: the offset average is a 1D average across
    the bar of the exact rows at every offset (a bar the moved line misses gives no row), the partly-inside strips
    included (there the edge information grows like 1 / x^2 down to the threshold). At sigma = 3 mm the window
    clips the bar: the windowed cells and their tail cells."""
    if "l" not in FAR_LINES:
        FAR_LINES["l"] = _lines(geom, 10, seed=5, slope=0.25, end_frac=0.0, x_frac=0.5, min_slope=0.05)

    def select(r, keys):
        assert not r["near"].any()
        return np.unique(keys // 4)
    lines = FAR_LINES["l"] if sigma < 50 else FAR_LINES.setdefault("l76", _first(FAR_LINES["l"], 4))
    _compare_with_brute(geom, lines, sigma, se, dtype, select, False, 320, 200, 1e-2)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_rows_without_light_are_dropped(geom, dtype):
    """A chord with no light (the forward floors log PE at log tiny of its dtype and still flags the row, as
    ChordForward does) gives no row: in float64 its exp(-log PE) would overflow the censored row's variance."""
    lines = _lines(geom, 10, seed=5, slope=0.25, end_frac=0.5, x_frac=0.5, min_slope=0.05)
    p, d, chord_fn = _context(geom, lines, dtype)
    sm = SM.Smear(3.0, edge_sigma_mm=0.5)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    base = _synthetic_forward(dtype=dtype)
    dark = float(np.log(np.finfo(dtype).tiny))                # the forward's own floor

    def forward(bars, loc):
        q, t, J, hv = base(bars, loc)
        q = q.copy()
        q[::2] = dark                                       # every other chord without light, still flagged
        return q, t, J, hv
    r = _rows(pl, TH0, chord_fn, forward, sm)
    assert r["near"].any() and (~r["near"]).any()
    assert len(r["q"]) > 0 and np.all(r["q"] > SM.Q_FLOOR)
    _, Lam = _local(r)
    assert np.all(np.isfinite(Lam))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("se", [0.0, 0.5])
def test_chord_wider_than_the_bar(geom, dtype, se):
    """A steep line whose chord is wider than the bar (r > HW): on a strip the overlap saturates at 2 HW, when the
    outer end reaches the far face, and both soft terms follow the outer end."""
    if "l" not in WIDE_LINES:
        c = geom.center[[2, 5]]
        y = c[:, 1]
        sx, sz = np.array([0.1, -0.05]), np.array([3.0, -2.8])
        x = np.array([-200.0, 300.0])
        z = c[:, 2] + np.array([4.0, -10.0])
        WIDE_LINES["l"] = dict(x0=x - sx * y - K.DET_X_OFFSET, z0=z - sz * y, t0=np.array([80.0, 120.0]), sx=sx, sz=sz)

    def select(r, keys):
        pairs = np.unique(keys // 4)
        assert not r["near"].any() and np.all(np.abs(r["E"][pairs, 0]) > HALF_W)
        return pairs
    _compare_with_brute(geom, WIDE_LINES["l"], 24.0, se, dtype, select, False, 320, 200, 1e-2)


WIDE_LINES = {}
NEAR_LINES = {}
NEAR_ONE = {}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_near_end_product_one_line(geom, dtype):
    """The per-PR check of the near-end product grid (B x A points less the star; the full near-end comparison runs
    in the slow tier): one line ending just inside bar 3, 0.5 mm edges, against the 2D brute-force average."""
    if "l" not in NEAR_ONE:
        c = geom.center[3]
        y = c[1]
        sx, sz = np.array([0.25]), np.array([0.2])
        NEAR_ONE["l"] = dict(x0=HALF_LENGTH - 10.0 - sx * y - K.DET_X_OFFSET, z0=c[2] + 5.0 - sz * y,
                             t0=np.array([90.0]), sx=sx, sz=sz)

    def select(r, keys):
        pairs = np.unique(keys // 4)
        pairs = pairs[r["bar"][pairs] == 3]
        assert len(pairs) == 1 and r["near"][pairs].all()
        return pairs
    _compare_with_brute(geom, NEAR_ONE["l"], 24.0, 0.5, dtype, select, True, *NEAR_GRID, 2e-2)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("se", [0.0, 0.5])
def test_near_end_rows_equal_the_2d_brute_force_average(geom, dtype, se):
    """Near a bar end the grid is the product of the across and along cells (the separable response): its average
    equals a 2D brute-force average over the offset, for a line ending just inside the bar and one just outside."""
    sigma = 24.0
    if "l" not in NEAR_LINES:
        c = geom.center[3]
        y = c[1]
        xs = np.array([HALF_LENGTH - 10.0, HALF_LENGTH + 5.0])
        sx, sz = np.array([0.25, -0.2]), np.array([0.2, 0.3])
        z = c[2] + np.array([5.0, -8.0])
        NEAR_LINES["l"] = dict(x0=xs - sx * y - K.DET_X_OFFSET, z0=z - sz * y, t0=np.array([90.0, 110.0]), sx=sx,
                               sz=sz)

    def select(r, keys):
        pairs = np.unique(keys // 4)
        pairs = pairs[r["bar"][pairs] == 3]
        assert len(pairs) == 2 and r["near"][pairs].all()
        return pairs
    _compare_with_brute(geom, NEAR_LINES["l"], sigma, se, dtype, select, True, *NEAR_GRID, 2e-2)


# ---------------------------------------------------------------------------------------------------------------------
# The per-line profile

@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("sigma", [24.0, pytest.param(76.0, marks=pytest.mark.slow)])
def test_profiled_line_carries_at_most_the_prior_on_a_translation(geom, dtype, sigma):
    """A translation of the sector across the bars (EX.az) or of a module across its bars (dwidth) moves the line by
    minus it in the bar frame, exactly as the offset does with the opposite sign: once the offset is profiled with its
    prior, a line carries J / (1 + sigma^2 J) <= 1 / sigma^2 on it, however much edge information its rows have."""
    if sigma < 50:
        # 8 of 12 lines, with the three near the bar ends (one beyond: |x| = 1029, 977, 946 mm)
        lines = _pick(_lines(geom, 12, seed=11, slope=0.25, end_frac=0.3, min_slope=0.05), [0, 1, 2, 3, 4, 5, 8, 11])
    else:
        lines = _lines(geom, 4, seed=11, slope=0.25, end_frac=0.3, min_slope=0.05)  # one beyond an end, |x| = 1003 mm
    p, d, chord_fn = _context(geom, lines, dtype)
    sm = SM.Smear(sigma)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    r = _rows(pl, TH0, chord_fn, _synthetic_forward(dtype=dtype), sm)
    keys, Lam = _local(r)
    names = K.global_names([])
    gi = {n: i for i, n in enumerate(names)}
    P = len(names)
    module_of_bar = K.body_of_bar(geom)
    Jg, Jb, Jd, line, ch = K.smeared_maps(r, keys, "EX", gi, P, module_of_bar)
    mod = module_of_bar[ch // 4]
    m0 = int(mod[0])
    mod_name = f"{K.TOP_MODULES[m0]}.dwidth"
    np.testing.assert_allclose(Jg[:, :, gi["EX.az"]], -Jd[:, :, 1], atol=1e-6)
    np.testing.assert_allclose(Jg[mod == m0][:, :, gi[mod_name]], -Jd[mod == m0][:, :, 1], atol=1e-6)
    inv_s2 = 1.0 / sigma ** 2
    n_over = 0
    for name in ("EX.az", mod_name):
        j = gi[name]
        for li in np.unique(line):
            m = line == li
            if name == mod_name and np.any(mod[m] != m0):
                continue
            raw = np.einsum("nk,nkl,nl->", Jg[m, :, j], Lam[m], Jg[m, :, j])
            pr = K.LineProfile(len(p), P, sigma)
            pr.add(line[m], ch[m], Jg[m], Jb[m], Jd[m], Lam[m])
            prof = raw + pr.profile()["H_gg"][j, j]
            assert -1e-9 * raw <= prof <= inv_s2 * (1 + 1e-6), (name, li, raw, prof, inv_s2)
            n_over += raw > inv_s2
    # the bound bites: unprofiled, the edges of many lines carry more than the prior
    assert n_over > 0


def test_line_profile_is_the_dense_schur_complement():
    rng = np.random.default_rng(17)
    P, sigma, Kl, n = 5, 3.0, 6, 60
    line_ch = {0: [4, 5, 9], 1: [9, 12], 2: [13]}          # (4, 12), (5, 13), ... never share a line
    line = rng.integers(0, 3, n)
    ch = np.array([rng.choice(line_ch[li]) for li in line])
    Jg = rng.normal(size=(n, Kl, P))
    Jb = rng.normal(size=(n, Kl, 3))
    Jb[:, :, 2] = 0.0
    Jd = rng.normal(size=(n, Kl, 2))
    A = rng.normal(size=(n, Kl, Kl))
    I = np.einsum("nij,nkj->nik", A, A) / Kl
    w = rng.random(n)
    pr = K.LineProfile(3, P, sigma)
    pr.add(line, ch, Jg, Jb, Jd, I, w)
    c = pr.profile()
    chans = np.unique(ch)
    nc = len(chans)
    N = P + 3 * nc + 2 * 3
    H = np.zeros((N, N))
    for i in range(n):
        Jf = np.zeros((Kl, N))
        Jf[:, :P] = Jg[i]
        ci = np.searchsorted(chans, ch[i])
        Jf[:, P + 3 * ci:P + 3 * ci + 3] = Jb[i]
        Jf[:, P + 3 * nc + 2 * line[i]:P + 3 * nc + 2 * line[i] + 2] = Jd[i]
        H += w[i] * Jf.T @ I[i] @ Jf
    X, D = slice(0, P + 3 * nc), slice(P + 3 * nc, N)
    corr = -H[X, D] @ np.linalg.inv(H[D, D] + np.eye(6) / sigma ** 2) @ H[D, X]
    tol = dict(rtol=1e-9, atol=1e-12 * np.abs(corr).max())
    np.testing.assert_allclose(c["H_gg"], corr[:P, :P], **tol)
    np.testing.assert_array_equal(c["channels"], chans)
    blk = lambda ci, k=3: slice(P + 3 * ci, P + 3 * ci + k)  # noqa: E731
    for k, cc in enumerate(c["channels"]):
        ci = np.searchsorted(chans, cc)
        np.testing.assert_allclose(c["H_gb"][k], corr[:P, blk(ci)], **tol)
        np.testing.assert_allclose(c["H_bb"][k], corr[blk(ci), blk(ci)], **tol)
    got = {tuple(k): v for k, v in zip(c["cc_channels"].tolist(), c["H_cc"])}
    assert all(a < b for a, b in got)
    for i1 in range(nc):
        for i2 in range(i1 + 1, nc):
            ref = corr[blk(i1, 2), blk(i2, 2)]
            key = (int(chans[i1]), int(chans[i2]))
            if key in got:
                np.testing.assert_allclose(got[key], ref, **tol)
            else:
                np.testing.assert_allclose(ref, 0.0, atol=tol["atol"])
    assert (4, 5) in got and (9, 12) in got and (4, 12) not in got
    # cosmic bias offsets would couple the B_bd of a line's channels: refused
    Jb2 = Jb.copy()
    Jb2[:, :, 2] = 1.0
    pr2 = K.LineProfile(3, P, sigma)
    pr2.add(line, ch, Jg, Jb2, Jd, I, w)
    with pytest.raises(RuntimeError):
        pr2.profile()


# ---------------------------------------------------------------------------------------------------------------------
# Strip groups: the information of the offset mixture over a partly-inside strip

def _layout(keys, Lam, group_of_key, n_groups):
    """Per-(pair, SiPM) rows' information [k, K_LOC, K_LOC] summed into strip-group columns (``MIX_COLS``): the SiPMs
    of a point are independent given the point, so their (e, o) do not couple."""
    S = K.MIX_SHARED
    out = np.zeros((n_groups, K.MIX_COLS, K.MIX_COLS))
    for k, L, g in zip(keys, Lam, group_of_key):
        e = slice(S + 2 * (k % 4), S + 2 * (k % 4) + 2)
        out[g, :S, :S] += L[:S, :S]
        out[g, :S, e] += L[:S, S:]
        out[g, e, :S] += L[S:, :S]
        out[g, e, e] += L[S:, S:]
    return out


def _strip_rows(geom, lines, sigma, se, dtype, **kw):
    """``evaluate`` over every group of the EX plan in one call (strip group ids are per call)."""
    p, d, chord_fn = _context(geom, lines, dtype)
    sm = SM.Smear(sigma, edge_sigma_mm=se, **kw)
    pl = SM.plan(p, d, geom, sm, ["EX"])["EX"]
    r = SM.evaluate(pl, 0, len(pl["line"]), TH0, chord_fn, _synthetic_forward(dtype=dtype), sm,
                    log_threshold=LOG_THR)
    return r, sm


def test_one_point_mixture_is_the_row_information():
    """A strip group of one point is that point's rows: the Monte Carlo information of the mixture (every score
    exact) converges to the censored rows' expected information, SiPMs with and without light, T1 reflector
    column included."""
    rng = np.random.default_rng(31)
    rows = []
    for g, sipms in enumerate(([0, 1, 2, 3], [0, 2], [1], [0, 1, 3])):
        for s in sipms:
            # log PE where both outcomes have at least a few per cent (the threshold score's tails stay mild)
            rows.append(dict(pair=g, sipm=s, w=0.1 + 0.2 * g, q=LOG_THR + rng.uniform(-0.3, 0.6),
                             t=rng.uniform(40, 60), Jq=rng.normal(size=11), Jt=rng.normal(size=11), xl=0.0, pt=g,
                             mix=g, iout0=-1, iout1=-1))
    r = {k: np.array([x[k] for x in rows]) for k in rows[0]}
    refl = rng.uniform(0, 0.3, len(r["q"]))
    sm = SM.Smear(24.0, mix_draws=80000)
    pair, present, Lmix = K.smeared_mixture_information(r, NOM, refl, sm, np.random.default_rng(1))
    np.testing.assert_array_equal(pair, np.arange(4))
    np.testing.assert_array_equal(present, [[1, 1, 1, 1], [1, 0, 1, 0], [0, 1, 0, 0], [1, 1, 0, 1]])
    keys, Lrow = K.smeared_local_information(r, NOM, refl)
    _assert_information_close(Lmix, _layout(keys, Lrow, keys // 4, 4), 6e-2)       # about 5 Monte Carlo sigmas


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("se", [0.0, 0.5])
@pytest.mark.parametrize("sigma", [3.0, 24.0])
def test_strip_groups_hold_the_outer_face(geom, dtype, se, sigma):
    """Every strip group is one strip of one (line, bar) pair; held at their place on it, its points' Jacobians have
    no shift of the chord along the strip's axis, and neither has the group's information: it carries nothing on the
    offset across the strip (or along it, at a bar end), so no line's strips read a translation."""
    lines = _lines(geom, 8, seed=41, slope=0.25, end_frac=0.4, min_slope=0.05)
    r, sm = _strip_rows(geom, lines, sigma, se, dtype, mix_draws=64)
    on = r["mix"] >= 0
    assert on.any() and (~on).any()
    for g in np.unique(r["mix"][on])[:50]:
        m = r["mix"] == g
        assert len(np.unique(r["pair"][m])) == 1
        assert np.all((r["iout0"][m] >= 0) | (r["iout1"][m] >= 0))
    Jq, Jt = K.strip_projected(r)
    for ax, key in ((0, "iout0"), (1, "iout1")):
        m = r[key] >= 0
        for G, G0 in ((Jq, r["Jq"]), (Jt, r["Jt"])):
            np.testing.assert_allclose(G[m, 1 + ax] + G[m, 4 + ax], 0.0, atol=1e-9 * np.abs(G0).max())
    assert (r["iout1"] >= 0).any() or sigma < 10          # the near-end lines reach an end strip at 24 mm
    pair, present, Lmix = K.smeared_mixture_information(r, NOM, np.zeros(len(r["q"])), sm, np.random.default_rng(2))
    assert np.all(np.isfinite(Lmix))
    ev = np.linalg.eigvalsh(Lmix)
    assert np.all(ev.min(1) >= -1e-9 * np.maximum(ev.max(1), 1e-300))
    ug = np.unique(r["mix"][on])                       # groups with rows (ids of groups without light are skipped)
    for ax, key in ((0, "iout0"), (1, "iout1")):
        g_ax = np.searchsorted(ug, np.unique(r["mix"][on & (r[key] >= 0)]))
        if not len(g_ax):
            continue
        shift = np.zeros(K.MIX_COLS)
        shift[[1 + ax, 4 + ax]] = 1.0
        scale = np.sqrt(np.einsum("gii->g", Lmix[g_ax]))
        np.testing.assert_allclose(Lmix[g_ax] @ shift, 0.0, atol=1e-9 * max(scale.max(), 1e-300))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("se", [0.0, 0.5])
def test_mixture_is_below_the_average(geom, dtype, se):
    """The information of a mixture is at most the mixture of the informations (with the points' Jacobians held on
    the strip): per strip group the Monte Carlo mixture is below the weighted sum of its points' rows, up to its
    noise, and well below it on the response parameters read on the ramp (the threshold)."""
    lines = _lines(geom, 6, seed=43, slope=0.25, end_frac=0.0, x_frac=0.5, min_slope=0.05)
    r, sm = _strip_rows(geom, lines, 24.0, se, dtype, mix_draws=12000)
    # a few groups, each with points on both sides of the threshold crossing
    ug = np.unique(r["mix"][r["mix"] >= 0])
    pick = [g for g in ug if np.ptp(r["q"][r["mix"] == g]) > 2.0][:6]
    assert len(pick) >= 3
    sel = np.flatnonzero(np.isin(r["mix"], pick))
    Jq, Jt = K.strip_projected({k: r[k][sel] for k in ("Jq", "Jt", "iout0", "iout1")})
    # each point of a group as a pair of its own: the weighted sum of the points' rows
    pts, ppt = np.unique(np.c_[r["mix"][sel], r["pt"][sel]], axis=0, return_inverse=True)
    ppt = ppt.ravel()
    o = np.lexsort((r["sipm"][sel], ppt))
    rows = dict(pair=ppt[o], sipm=r["sipm"][sel][o], w=r["w"][sel][o], q=r["q"][sel][o], t=r["t"][sel][o],
                Jq=Jq[o], Jt=Jt[o])
    keys, Lrow = K.smeared_local_information(rows, NOM, np.zeros(len(o)))
    groups, gk = np.unique(pts[:, 0], return_inverse=True)
    avg = _layout(keys, Lrow, gk.ravel()[keys // 4], len(groups))
    sub = {k: (v[sel] if k in K.ROW_FIELDS else v) for k, v in r.items()}
    pair, present, Lmix = K.smeared_mixture_information(sub, NOM, np.zeros(len(sel)), sm, np.random.default_rng(3))
    assert len(Lmix) == len(groups)
    n_below = 0
    for A, M in zip(avg, Lmix):
        d = np.diag(A)
        ok = d > 1e-9 * d.max()
        Dm = 1.0 / np.sqrt(d[ok])
        gap = (A - M)[np.ix_(ok, ok)] * Dm[:, None] * Dm[None]
        assert np.linalg.eigvalsh(0.5 * (gap + gap.T)).min() > -0.15
        j = 15                                                       # log threshold
        n_below += bool(ok[j] and M[j, j] < 0.5 * A[j, j])
    assert n_below > 0


def test_strip_groups_accumulate_as_the_dense_information():
    """``add_strip_groups`` and the profile give the dense information of the groups (globals, (e, o) per channel,
    the offset per line) with the offset profiled under its prior: globals, channel blocks and the cross-channel
    couplings of one bar's SiPMs and of one line's bars."""
    rng = np.random.default_rng(19)
    P, sigma, S, n = 5, 3.0, K.MIX_SHARED, 12
    line = rng.integers(0, 3, n)
    bar = np.array([rng.choice([1, 2]) if li == 0 else rng.choice([3, 5]) if li == 1 else 7 for li in line])
    chs = 4 * bar[:, None] + np.arange(4)[None]
    present = rng.random((n, 4)) < 0.7
    present[:, 0] = True
    Jg = rng.normal(size=(n, S, P))
    Jd = rng.normal(size=(n, S, 2))
    A = rng.normal(size=(n, K.MIX_COLS, K.MIX_COLS))
    for s in range(4):
        A[~present[:, s], :, S + 2 * s:S + 2 * s + 2] = 0.0
    Lam = np.einsum("gij,gkj->gik", A, A) / K.MIX_COLS
    acc = dict(H_gg=np.zeros((P, P)), H_gb={}, H_bb={}, cc=([], []))
    pr = K.LineProfile(3, P, sigma)
    K.add_strip_groups(acc, pr, line, chs, present, Jg, Jd, Lam)
    c = pr.profile()
    chans = np.array(sorted(acc["H_gb"]))
    np.testing.assert_array_equal(chans, np.unique(chs[present]))
    nc = len(chans)
    N = P + 2 * nc + 2 * 3
    H = np.zeros((N, N))
    for g in range(n):
        Jf = np.zeros((K.MIX_COLS, N))
        Jf[:S, :P] = Jg[g]
        Jf[:S, P + 2 * nc + 2 * line[g]:P + 2 * nc + 2 * line[g] + 2] = Jd[g]
        for s in np.flatnonzero(present[g]):
            ci = np.searchsorted(chans, chs[g, s])
            Jf[S + 2 * s:S + 2 * s + 2, P + 2 * ci:P + 2 * ci + 2] = np.eye(2)
        H += Jf.T @ Lam[g] @ Jf
    X, D = slice(0, P + 2 * nc), slice(P + 2 * nc, N)
    ref = H[X, X] - H[X, D] @ np.linalg.inv(H[D, D] + np.eye(6) / sigma ** 2) @ H[D, X]
    tol = dict(rtol=1e-9, atol=1e-12 * np.abs(ref).max())
    np.testing.assert_allclose(acc["H_gg"] + c["H_gg"], ref[:P, :P], **tol)
    blk = lambda ci: slice(P + 2 * ci, P + 2 * ci + 2)  # noqa: E731
    pc = {int(ch): i for i, ch in enumerate(c["channels"])}
    for ci, ch in enumerate(chans.tolist()):
        gb, bb = acc["H_gb"][ch].copy(), acc["H_bb"][ch].copy()
        if ch in pc:
            gb += c["H_gb"][pc[ch]]
            bb += c["H_bb"][pc[ch]]
        assert np.all(gb[:, 2] == 0) and np.all(bb[2] == 0)
        np.testing.assert_allclose(gb[:, :2], ref[:P, blk(ci)], **tol)
        np.testing.assert_allclose(bb[:2, :2], ref[blk(ci), blk(ci)], **tol)
    ck, cH = K.merge_cc((c["cc_channels"], c["H_cc"]), acc["cc"])
    got = {tuple(k): v for k, v in zip(ck.tolist(), cH)}
    assert all(a < b for a, b in got)
    for i1 in range(nc):
        for i2 in range(i1 + 1, nc):
            key = (int(chans[i1]), int(chans[i2]))
            want = ref[blk(i1), blk(i2)]
            if key in got:
                np.testing.assert_allclose(got[key], want, **tol)
            else:
                np.testing.assert_allclose(want, 0.0, atol=tol["atol"])
    assert any(a // 4 == b // 4 for a, b in got)         # SiPMs of one bar couple


# ---------------------------------------------------------------------------------------------------------------------
# The traced expected forward

@pytest.fixture(scope="module")
def setup():
    from crvfastsim.response import sipm
    from test_expected_mode import _config, _table
    geom, cfg, L = _geometry(NBARS), _config(), _table()
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    return dict(geom=geom, cfg=cfg, tables={"synth": L}, pmap=pmap, scfg=sipm.MU2E_CRV_SIPM)


def _partial(s, lines, dtype, smear):
    return K.cosmic_partial(lines, s["geom"], s["cfg"], s["scfg"], s["tables"], s["pmap"], NOM, detector_z0_mm=0.0,
                            dtype=dtype, chunk_steps=128, smear=smear, log=lambda *_: None)


@pytest.mark.slow
def test_smeared_cosmic_partial(setup):
    s = setup
    lines = _first(_lines(s["geom"], 12, seed=21, end_frac=0.2), 6)  # one line beyond a bar end, |x| = 1010 mm
    # the float32 comparison takes the averaged strips: the strip groups' Monte Carlo would compare two random streams
    out = {(dt, sig, em): _partial(s, lines, dt, SM.Smear(sig, edge_model=em))
           for dt, sig, em in (("float64", 24.0, "mixture"), ("float64", 76.0, "mixture"), ("float64", 24.0, "average"),
                               ("float32", 24.0, "average"))}
    pt = out["float64", 24.0, "mixture"]
    H = pt["H_gg"]
    np.testing.assert_allclose(H, H.T, rtol=1e-10, atol=1e-10 * np.abs(H).max())
    ev = np.linalg.eigvalsh(H)
    assert ev.min() > -1e-8 * ev.max()
    assert pt["smear"]["sigma_mm"] == 24.0 and pt["smear"]["edge_sigma_mm"] == 0.5
    assert pt["smear"]["row_model"] == "line_profile+strip_mixture" and pt["n_chords"] > 0
    # the channels a line crosses share its offset: after the profile their (e, o) couple, and the dense information
    # with those couplings (globals, then e and o per channel) is symmetric and positive semi-definite
    cc, Hcc = pt["cc_channels"], pt["H_cc"]
    assert len(cc) > 0 and np.all(cc[:, 0] < cc[:, 1])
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
    comb = K.combine([pt], NOM)
    np.testing.assert_allclose(comb["S"], comb["S"].T, rtol=1e-10, atol=1e-10 * np.abs(comb["S"]).max())
    gi = {n: i for i, n in enumerate(pt["names"])}
    for name in ("EX.az", "EX0.dwidth", "EX0.log_atten", "walk"):
        assert H[gi[name], gi[name]] > 0, name
    # no line carries more than 1 / sigma^2 on a translation across the bars (all synthetic bars are in EX0)
    assert np.all(K.body_of_bar(s["geom"]) == 0)
    for (dt, sig, _), o in out.items():
        for name in ("EX.az", "EX0.dwidth"):
            assert o["H_gg"][gi[name], gi[name]] <= o["n_lines"] / sig ** 2 * (1 + 1e-6), (dt, sig, name)
    # a coarser resolution carries less transverse information on the sector
    assert out["float64", 76.0, "mixture"]["H_gg"][gi["EX.az"], gi["EX.az"]] < H[gi["EX.az"], gi["EX.az"]]
    d64, d32 = np.diag(out["float64", 24.0, "average"]["H_gg"]), np.diag(out["float32", 24.0, "average"]["H_gg"])
    ok = d64 > 1e-6 * d64.max()
    np.testing.assert_allclose(d32[ok], d64[ok], rtol=3e-2)


@pytest.mark.slow
def test_small_sigma_matches_the_exact_rows(setup):
    """At 1 mm on lines through the bar centres (> 4 sigma from every edge and end) the smeared rows are the exact
    rows of nearby chords: the information on the parameters that do not move the line is that of the exact path."""
    s = setup
    lines = _lines(s["geom"], 6, seed=23, slope=0.1, end_frac=0.0, z_spread=8.0)
    ex = _partial(s, lines, "float64", None)
    sm = _partial(s, lines, "float64", SM.Smear(1.0))
    assert ex["n_crossings"] == sm["n_crossings"] == 6
    gi = {n: i for i, n in enumerate(ex["names"])}
    for name in ("log_sigma_log_pe", "excess_noise", "log_sigma_time", "walk", "EX0.log_atten", "EX0.log_speed"):
        j = gi[name]
        np.testing.assert_allclose(sm["H_gg"][j, j], ex["H_gg"][j, j], rtol=5e-2, err_msg=name)
    # these chords are all far above the threshold: its information is zero in both (about 1e-35), not a ratio
    j, top = gi["EX.log_threshold"], np.abs(np.diag(ex["H_gg"])).max()
    assert sm["H_gg"][j, j] < 1e-12 * top and ex["H_gg"][j, j] < 1e-12 * top

