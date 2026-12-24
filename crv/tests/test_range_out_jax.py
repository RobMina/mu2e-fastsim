"""New-default device transport: exact CSDA knots and uncapped delta/substep contracts."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as j
from crvfastsim import range_out_jax as R, transport as T, transport_jax as J
from mu2efastsim import eloss as E, materials as M
from test_transport_jax import gen, geom


U32 = 2.0 ** -24   # float32 unit roundoff


def _float32_range_loss_bound(mat, p, length, g=None, u=U32):
    """First-order bound [MeV] per element on |range_loss in float32 - the float64 reference|, T(R(tin) f - L) with
    the knots (tg, rg), tin = sqrt(p^2 + m^2) - m and the straggle factor f = max(1 + c g, 0). Error terms, each a
    rounding of size u: tin from the float32 p (p^2, + m^2, sqrt, - m, and the rounded p and m): 5u E, E the total
    energy. Each interpolation y(x) on float32 knots: the rounded knot values (u |y|), the rounded knot abscissae (u
    |x| times the local slope), the fraction, product and sum (3u |y|; the knot differences are exact), plus the
    input error times the slope. f: c, g and their product rounded (3u |c g| R(tin)) and two roundings (1 + c g, the product). The
    subtraction of L (rounded) and the final tin - T. Slopes are the float64 table's dT/dR, the largest of the
    interval and its two neighbours."""
    tg, rg = (np.asarray(a, np.float64) for a in R.core_tr.range_table(mat))
    slope = np.diff(tg) / np.diff(rg)

    def local(knots, x):
        k = np.clip(np.searchsorted(knots, x, "right") - 1, 0, len(slope) - 1)
        return np.maximum.reduce([slope[np.clip(k + i, 0, len(slope) - 1)] for i in (-1, 0, 1)])

    e = np.sqrt(p * p + E.MMU ** 2)
    tin = e - E.MMU
    dtin = 5 * u * e
    r0 = np.interp(tin, tg, rg)
    dr = (dtin + u * tin) / local(tg, tin) + 4 * u * r0
    if g is not None:
        f = np.maximum(1 + T.RANGE_STRAGGLE * g, 0.)
        dr = f * dr + 3 * u * abs(T.RANGE_STRAGGLE * g) * r0 + 2 * u * r0 * f
        r0 = r0 * f
    rout = r0 - length
    dr = dr + u * length + u * np.abs(rout)
    rp = np.maximum(rout, 0.)
    tout = np.interp(rp, rg, tg)
    s = local(rg, rp)
    dtout = np.where((rout > 0) | (np.abs(rout) <= dr), s * (dr + u * rp) + 4 * u * tout, 0.)
    return dtin + dtout + u * np.abs(tin - tout)


def test_csda_interpolation_matches_reference():
    """Device range_loss in the knots' dtype (the device float, as in the transport kernels) against the float64
    NumPy reference: rtol 2e-12, atol 2e-10 MeV in float64; the error-term bound _float32_range_loss_bound in
    float32."""
    mat = M.BY_NAME["G4_Al"]
    knots = R.table(mat)
    dt = knots[0].dtype
    p = np.geomspace(1, 1e5, 128)
    length = np.geomspace(.01, 10000, 128)
    normal = np.linspace(-3, 3, 128)
    for g in (None, normal):
        ref = T._range_loss(mat, p, length, g)
        got = jax.jit(R.range_loss)(j.asarray(p, dt), j.asarray(length, dt), knots, None if g is None else j.asarray(g, dt))
        assert got.dtype == dt
        if dt == np.float64:
            np.testing.assert_allclose(got, ref, rtol=2e-12, atol=2e-10)
        else:
            got = np.asarray(got, np.float64)
            bound = _float32_range_loss_bound(mat, p, length, g)
            over = np.flatnonzero(~(np.abs(got - ref) <= bound))
            assert not len(over), (over[:5], got[over[:5]], ref[over[:5]], bound[over[:5]])


@pytest.mark.slow   # statistical (6 standard errors)
@pytest.mark.parametrize("p,cut", [(40., .0872), (3000., .0872), (3000., .001)])
def test_uncapped_delta_energy_law(p, cut):
    n = 20000
    pp, ll = np.full(n, p), np.full(n, 10.)
    idx, values = E.sample_deltas(np.random.default_rng(981), M.POLYSTYRENE, pp, ll, cut)
    ref = np.bincount(idx, weights=values, minlength=n)
    got = np.asarray(jax.jit(R.delta_sum)(jax.random.key(751), j.asarray(pp), j.asarray(ll), j.full(n, cut)))
    se = np.sqrt(ref.var() / n + got.var() / n)
    assert abs(ref.mean() - got.mean()) < 6 * se
    assert np.isfinite(got).all() and (got >= 0).all()
    np.testing.assert_allclose(R.delta_rate(j.asarray(pp[:5]), cut), E.delta_rate_per_mm(M.POLYSTYRENE, pp[:5], cut), rtol=2e-14)


def test_substeps_stop_ledger_and_padding():
    p = j.asarray([30., 50., 1000., 50.])
    length = j.asarray([20., 20., 20., 0.])
    keys = tuple(jax.random.split(jax.random.key(17), 3))
    dep, delta, path, stopped = jax.jit(R.bar_loss)(keys, p, length, j.full(4, .0872))
    tin = j.sqrt(p * p + E.MMU**2) - E.MMU
    assert np.isfinite(dep).all() and np.isfinite(delta).all()
    assert bool(stopped[0]) and 0 < float(path[0]) < 20.
    np.testing.assert_allclose((dep + delta)[stopped], tin[stopped], rtol=2e-12, atol=1e-12)
    assert not bool(stopped[2])
    assert float(dep[3]) == float(delta[3]) == 0.


class _F32:
    """First-order float32 error shadow of the device bar kernel (range_out_jax.make_kernel and bar_loss with the
    fixed losses of test_fixed_loss_draws_match_numpy_bar_loop), run in float64: every quantity is a pair (v, e), v the
    float64 value of the same arithmetic and e a bound on |float32 result - v|. Each float32 operation adds its own
    rounding u |v| to its operands' propagated bounds; Python constants are rounded once (u |c|); the momenta, path
    lengths and crossings of this geometry are integers in mm and MeV/c, exact in float32. dE/dx (eloss_jax._dedx in
    float32) is taken as DEDX_ULPS roundings of its value (kinematics about 8, the log argument and its log about 6,
    the other Bethe terms, the prefactor and 1/beta^2 about 6) plus its momentum slope times the momentum's bound and
    its cut slope times the cut's own rounding (the device holds the bar cuts in float32; the shadow's values use the
    float64 cuts of the reference).
    The kernel's scalar division length / SUBSTEP_N is taken as a product with the rounded reciprocal (2u), as XLA
    compiles it. Comparisons use v; the discontinuous one (the substep switch, mean loss > SUBSTEP_FRACTION T) is
    checked to be resolved (|lhs - rhs| above both bounds) on every lane with a path, the others are continuous in their
    operands."""

    U = 2.0 ** -24
    DEDX_ULPS = 20

    @classmethod
    def c(cls, x):
        return np.asarray(x, float), cls.U * np.abs(np.asarray(x, float))

    @classmethod
    def r(cls, v, e):
        return v, e + cls.U * np.abs(v)

    @classmethod
    def add(cls, a, b):
        return cls.r(a[0] + b[0], a[1] + b[1])

    @classmethod
    def sub(cls, a, b):
        return cls.r(a[0] - b[0], a[1] + b[1])

    @classmethod
    def mul(cls, a, b):
        return cls.r(a[0] * b[0], np.abs(a[0]) * b[1] + np.abs(b[0]) * a[1])

    @classmethod
    def div(cls, a, b):
        return cls.r(a[0] / b[0], a[1] / np.abs(b[0]) + np.abs(a[0]) * b[1] / b[0] ** 2)

    @classmethod
    def sqrt(cls, a):
        """An argument within e of x moves the root by at most the larger of sqrt(x) - sqrt(max(x - e, 0)) and
        sqrt(x + e) - sqrt(x) (no first-order slope: x can be 0, a ranged-out muon)."""
        x = np.maximum(a[0], 0.)
        v = np.sqrt(x)
        return cls.r(v, np.maximum(v - np.sqrt(np.maximum(x - a[1], 0.)), np.sqrt(x + a[1]) - v))

    @staticmethod
    def maximum(a, lo):
        """max(x, lo): exactly lo while x stays below it within its bound, else x's bound."""
        return np.maximum(a[0], lo), np.where(a[0] + a[1] <= lo, 0., a[1])

    @staticmethod
    def minimum(a, b):
        """min(a, b): the selected operand's bound when the order is resolved (the operands differ by more than their
        bounds), else the larger bound."""
        e = np.where(a[0] + a[1] < b[0] - b[1], a[1], np.where(b[0] + b[1] < a[0] - a[1], b[1], np.maximum(a[1], b[1])))
        return np.minimum(a[0], b[0]), e

    @staticmethod
    def where(m, a, b):
        return np.where(m, a[0], b[0]), np.where(m, a[1], b[1])

    @classmethod
    def dedx(cls, mat, p, cut):
        v = E.dedx_restricted(mat, p[0], cut)
        h = 1e-4 * p[0]
        slope = (E.dedx_restricted(mat, p[0] + h, cut) - E.dedx_restricted(mat, p[0] - h, cut)) / (2 * h)
        hc = 1e-4 * cut
        cut_slope = (E.dedx_restricted(mat, p[0], cut + hc) - E.dedx_restricted(mat, p[0], cut - hc)) / (2 * hc)
        return v, np.abs(slope) * p[1] + np.abs(cut_slope) * cls.U * cut + cls.DEDX_ULPS * cls.U * v

    @classmethod
    def p_after(cls, p, loss):
        m, m2 = cls.c(E.MMU), cls.c(E.MMU ** 2)
        tk = cls.sub(cls.sub(cls.sqrt(cls.add(cls.mul(p, p), m2)), m), loss)
        x = cls.add(cls.maximum(tk, 0.), m)
        return cls.sqrt(cls.maximum(cls.sub(cls.mul(x, x), m2), 0.))

    @classmethod
    def bar_loss(cls, p, length, cut):
        zero = (np.zeros_like(p[0]), np.zeros_like(p[0]))
        m, m2 = cls.c(E.MMU), cls.c(E.MMU ** 2)
        tin = cls.sub(cls.sqrt(cls.add(cls.mul(p, p), m2)), m)
        fifth = cls.c(.2)
        dep = cls.mul(cls.dedx(M.POLYSTYRENE, p, cut), length)
        dk = cls.mul(fifth, length)
        stops = dep[0] + dk[0] >= tin[0]
        mean = cls.mul(cls.dedx(M.POLYSTYRENE, p, 1e9), length)
        lim = cls.mul(cls.c(T.SUBSTEP_FRACTION), tin)
        near = mean[0] > lim[0]
        ok = (length[0] == 0) | (np.abs(mean[0] - lim[0]) > mean[1] + lim[1])   # no path: mean 0 < lim exactly
        assert ok.all(), ("substep switch not resolved in float32", p[0][~ok], mean[0][~ok], lim[0][~ok],
                          mean[1][~ok], lim[1][~ok])
        ds = cls.mul(length, cls.c(1 / T.SUBSTEP_N))
        total, deposited, plen, done = zero, zero, length, np.zeros(p[0].shape, bool)
        for k in range(T.SUBSTEP_N):
            go = near & ~done
            pc = cls.maximum(cls.p_after(p, total), 1.)
            step = cls.where(go, ds, zero)
            dl = cls.mul(cls.dedx(M.POLYSTYRENE, pc, cut), step)
            kd = cls.add(dl, cls.mul(fifth, step))
            rest = cls.sub(tin, total)
            out = go & (kd[0] >= rest[0])
            frac = cls.where(out, cls.div(rest, cls.where(kd[0] > 0, kd, (np.ones_like(kd[0]), 0. * kd[1]))),
                             (np.ones_like(kd[0]), 0. * kd[1]))
            total = cls.add(total, cls.where(go, cls.minimum(kd, rest), zero))
            deposited = cls.add(deposited, cls.where(go, cls.mul(dl, frac), zero))
            plen = cls.where(out, cls.mul(cls.add((np.full_like(frac[0], k), 0. * frac[1]), frac), ds), plen)
            done = done | out
        dep, dk = cls.where(near, deposited, dep), cls.where(near, cls.sub(total, deposited), dk)
        stops = np.where(near, done, stops)
        length = cls.where(near & done, plen, length)
        ordinary = stops & ~(near & done)
        share = cls.div(dep, cls.maximum(cls.add(dep, dk), 1e-300))
        dep = cls.where(ordinary, cls.mul(tin, share), dep)
        dk = cls.where(ordinary, cls.mul(tin, cls.sub(cls.c(1.), share)), dk)
        stop_path = cls.div(tin, cls.dedx(M.POLYSTYRENE, p, 1e9))
        length = cls.where(ordinary, cls.minimum(length, stop_path), length)
        return dep, dk, length, stops

    @classmethod
    def kernel(cls, p, ti, path, cut):
        """(pin, path, kinetic loss, visible energy, keep) [track, crossing] of vertical tracks crossing every bar."""
        p = (np.asarray(p, float), np.zeros(len(p)))
        air_dedx = cls.dedx(M.AIR, p, 1e9)
        carried = (np.zeros(len(p[0])), np.zeros(len(p[0])))
        live = np.ones(len(p[0]), bool)
        out = []
        for k in range(len(ti)):
            air = cls.mul(air_dedx, (np.full(len(p[0]), ti[k]), np.zeros(len(p[0]))))
            ph = cls.p_after(p, cls.add(air, carried))
            go = live & (ph[0] > 1.)
            length = (np.where(go, path[k], 0.), np.zeros(len(p[0])))
            dep, dk, ln, stop = cls.bar_loss(cls.maximum(ph, 1.), length, cut[k])
            zero = (np.zeros(len(p[0])), np.zeros(len(p[0])))
            dep, dk = cls.where(go, dep, zero), cls.where(go, dk, zero)
            carried = cls.add(cls.add(carried, dep), dk)
            live = live & (ph[0] > 1.) & ~stop
            kb = cls.c(M.POLYSTYRENE.birks_mm_per_MeV)
            vis = cls.div(dep, cls.add(cls.c(1.), cls.mul(kb, cls.div(dep, cls.where(ln[0] > 0, ln, cls.c(1.))))))
            out.append((ph, ln, cls.add(dep, dk), vis, go & (dep[0] > 0)))
        return out


def test_fixed_loss_draws_match_numpy_bar_loop(monkeypatch):
    g = geom(8)
    generated = gen(12)
    p = np.array([10., 20., 30., 40., 50., 60., 70., 80., 120., 500., 3000., 10000.])
    generated["py"] = -p
    monkeypatch.setattr(T, "world_loss", lambda rng, o, d, p, world, edges:
                        (p, np.zeros(len(p)), np.ones(len(p), bool), None, None))
    monkeypatch.setattr(T, "msc_to_plane", lambda rng, o, d, p, *args, **kw: (o, d, np.zeros(len(p))))
    def fixed_loss(rng, mat, p, length, cut):
        return E.dedx_restricted(mat, p, cut) * length
    monkeypatch.setattr(E, "sample_loss", fixed_loss)
    monkeypatch.setattr(E, "sample_deltas", lambda rng, mat, p, length, cut: (np.arange(len(p)), .2 * length))
    monkeypatch.setattr(R.sampling, "sample_loss", lambda key, mat, p, length, cut: R.ej.dedx_restricted(mat, p, cut) * length)
    monkeypatch.setattr(R, "delta_sum", lambda key, p, length, cut: .2 * length)
    ref = T.transport(generated, g, np.random.default_rng(18), stage="C", world=[], range_out=True)[0]
    dev = J.DeviceTransport(g, [], stage="C", range_out=True, batch_size=12)
    o = generated[["x", "y", "z"]].to_numpy()
    d = np.tile([0., -1., 0.], (len(p), 1))
    b, ti, to, pin, path, kinetic, vis, keep, over = jax.device_get(dev.bar_kernel(
        jax.random.key(18), j.asarray(o), j.asarray(d), j.asarray(p), j.zeros(len(p)), j.ones(len(p), bool)))
    assert not over
    it, rank = np.nonzero(keep)
    np.testing.assert_array_equal(ref.event, it)
    np.testing.assert_array_equal(ref.bar, b[keep])
    columns = (("len", path[keep], ref["len"]), ("edep", vis[keep], ref["edep"]),
               ("p1", J.p_after(pin[keep], kinetic[keep]), ref["p1"]), ("pin", pin[keep], -ref.py0))
    if pin.dtype == np.float64:
        for name, actual, expected in columns:
            np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-10, err_msg=name)
    else:
        # float32: the float64 tolerance plus the error shadow's bound of the same kernel arithmetic in float32 (_F32)
        lo, hi = (np.asarray(a) for a in (dev.lo, dev.hi))
        ti = np.maximum((hi[:, 1] - o[0, 1]) / -1., 0.)
        order = np.argsort(ti, kind="stable")
        cuts = np.array(sorted(M.POLYSTYRENE.cuts_e_MeV.values()), float)   # the float64 cut each float32 one rounds
        cut = cuts[np.argmin(np.abs(np.asarray(dev.cut, float)[:, None] - cuts), axis=1)]
        sh = _F32.kernel(p, ti[order], (hi[:, 1] - lo[:, 1])[order], cut[order])
        pick = lambda q, i=1: np.stack([s[q][i] for s in sh], 1)[keep]
        np.testing.assert_array_equal(np.stack([s[4] for s in sh], 1), keep)
        p1 = _F32.p_after(*((pick(q, 0), pick(q)) for q in (0, 2)))
        shadow = (pick(1, 0), pick(3, 0), p1[0], pick(0, 0))
        for (name, actual, expected), value, bound in zip(columns, shadow, (pick(1), pick(3), p1[1], pick(0))):
            # the shadow's float64 values are the kernel's arithmetic: they must match the reference
            np.testing.assert_allclose(value, expected, rtol=2e-11, atol=2e-10, err_msg=f"shadow {name}")
            actual = np.asarray(actual, np.float64)
            tol = bound + 2e-11 * np.abs(expected) + 2e-10
            over = np.flatnonzero(~(np.abs(actual - expected) <= tol))
            assert not len(over), (name, over, actual[over], np.asarray(expected)[over], tol[over])


@pytest.mark.slow
def test_stage_c_range_schema_and_repeat():
    g = geom()
    a = gen(9, p=80.)
    dev = J.DeviceTransport(g, [], stage="C", range_out=True, batch_size=16)
    one = J.transport(a, g, np.random.default_rng(33), stage="C", prepared=dev)
    two = J.transport(a, g, np.random.default_rng(33), stage="C", prepared=dev)
    import pandas as pd
    for x, y in zip(one, two):
        pd.testing.assert_frame_equal(x, y)
    assert (one[0].edep >= 0).all() and (one[0].p1 >= 0).all()
    with pytest.raises(ValueError, match="match"):
        J.transport(a, g, np.random.default_rng(33), stage="C", prepared=dev, range_out=False)
    with pytest.raises(ValueError, match="stage C"):
        J.DeviceTransport(g, stage="A", range_out=True)


# the crv range-out kernel as it was before it moved to hep-simkernels (frozen reference for the swap)
_FROZEN = """
import json, sys
import numpy as np, jax, jax.numpy as j
from crvfastsim import range_out_jax as R, transport as T
from mu2efastsim import eloss as E, materials as M, precision as dprec

dprec.register(__name__)   # as range_out_jax: its creators follow MU2EFS_DEVICE_FLOAT (the old table was built there)

def old_table(mat):
    return tuple(j.asarray(a) for a in T.range_table(mat))

def old_range_loss(p, length, knots, normal=None):
    tin = j.sqrt(p * p + E.MMU ** 2) - E.MMU
    tg, rg = knots
    r0 = j.interp(tin, tg, rg)
    if normal is not None:
        r0 *= j.maximum(1 + T.RANGE_STRAGGLE * normal, 0.)
    rout = r0 - length
    return tin - j.where(rout > 0, j.interp(rout, rg, tg), 0.)

mat = M.BY_NAME["G4_Al"]
new, old = R.table(mat), old_table(mat)
assert all(a.dtype == b.dtype and np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(new, old))
dt = new[0].dtype
p = j.asarray(np.geomspace(1, 1e5, 257), dt)
length = j.asarray(np.geomspace(.01, 10000, 257), dt)
normal = j.asarray(np.linspace(-3, 3, 257), dt)
for g in (None, normal):
    a = np.asarray(jax.jit(R.range_loss)(p, length, new, g))
    b = np.asarray(jax.jit(old_range_loss)(p, length, old, g))
    assert a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8)), g is None
print(dprec.FLOAT.name, dt)
"""


@pytest.mark.parametrize("device_float", ["float64", "float32"])
def test_range_out_matches_the_former_crv_kernel(device_float):
    """table / range_loss (now hep-simkernels transport.range_table / transport_jax.range_loss) give the former crv
    knots and losses bit for bit, with and without straggling, in each device float (fresh process per setting)."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMKERNELS_ENV_PREFIX"}
    env["MU2EFS_DEVICE_FLOAT"] = device_float
    env["MU2EFS_MUON_CORRECTIONS"] = "0"   # the former kernel had no corrections
    root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(q for q in (root, os.environ.get("PYTHONPATH", "")) if q)
    r = subprocess.run([sys.executable, "-c", _FROZEN], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[0] == device_float
