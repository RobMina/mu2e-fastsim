"""trigger.device.hits against the scalar StrawResponse / createComboHit transcription of the tracker tests
(tracker/tests/strawresponse_reference.py, cases in tracker/tests/strawhit_cases.py), in both tracker-conditions
scenarios of Offline v13_52_00 (SimJob MDC2025bj: Run 1A default, Run 2 by its epilog) and both chain precisions: the
float32 chain eagerly with the global x64 flag off, the float64 chain jitted. Here because the device port is a
workflow package, which the tracker suite does not import."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tracker" / "tests"))

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import strawresponse_reference as REF  # noqa: E402
from strawhit_cases import WIDE, _bits_equal, _cases, _cfg, _tables, check_hits, edge_cuts, hit_case, \
    reference_hits  # noqa: E402
from trigger.device import exact, hits  # noqa: E402
from trkfastsim.reco import hitreco  # noqa: E402

PRECISIONS = ["float32", "float64"]
SCENARIOS = ["run1a", "run2"]


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_device_hits_match_reference(scenario, precision):
    """trigger.device.hits' halfPropV, wpRes and TOT binning (stock-exact: float64 steps in either chain precision,
    products not fused, quotients IEEE) equal the transcription bit for bit."""
    a, want = _cases(scenario)
    t = _tables(scenario)
    c = {k: np.asarray(t[k], np.float64) for k in ("halfvpscale", "centres", "resslope")}
    c.update(halfvp=np.asarray(t["straw"]["halfvp"], np.float64), ebin=np.float64(t["ebin"]),
             central=np.float64(t["central"]))
    tb = tuple(t["tot_bins"])
    us = hitreco.unique_straw(a["sid"])
    # the ComboHit energy and TOT are float: kedep = 1000 * double(energy); the wpRes |wdist| here float32-exact
    en, tot = a["en"].astype(np.float32), a["tot"].astype(np.float32)
    e_hpv = np.float32(a["kedep"] / 1000.0)
    kedep_hpv = 1000.0 * e_hpv.astype(np.float64)
    e_w = np.float32(a["kw"] / 1000.0)
    kedep_w = 1000.0 * e_w.astype(np.float64)
    wl = a["wl"].astype(np.float32)
    ref = REF.StrawResponse(_cfg(scenario))
    want_hpv = np.array([ref.halfPropV(int(s), float(k)) for s, k in zip(a["sid"], kedep_hpv)])
    want_w = np.array([ref.wpRes(float(k), float(w)) for k, w in zip(kedep_w, wl.astype(np.float64))])

    def run(e1, u, e2, w, tt, ee):
        with exact.strict(u):
            cj = {k: jnp.asarray(v) for k, v in c.items()}
            d = lambda x: jnp.asarray(x).astype(jnp.float64)
            return (hits.half_prop_v(cj, 1000.0 * d(e1), jnp.asarray(u)), hits.wp_res(cj, 1000.0 * d(e2), d(w)),
                    hits.tot_index(tb, d(tt), d(ee)))

    with jax.enable_x64(precision == "float64"):
        f = jax.jit(run) if precision == "float64" else run
        hpv, wres, i = f(e_hpv, us, e_w, wl, tot, en)
        hpv, wres, i = np.asarray(hpv), np.asarray(wres), np.asarray(i)
    assert hpv.dtype == np.float64 and wres.dtype == np.float64
    _bits_equal(hpv, want_hpv, "halfPropV")
    _bits_equal(wres, want_w, "wpRes")
    _bits_equal(t["totdtime"][i], want["dtime"], "TOTdriftTime")
    _bits_equal(t["totderror"][i], want["tres"], "TOTdriftTimeError")


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_device_wpres_quotients_are_ieee(scenario, precision):
    """PieceLine's divisions by the bin width are IEEE quotients, not XLA's reciprocal products (exact for the Run 1A
    0.5 keV bins, an ulp off for the Run 2 0.1 keV bins in about a third of the cases). Dense kedep over the table
    and beyond, wlen 1500 mm, where (wlen - centralWirePos) * slope carries a slope ulp into wpRes."""
    t = _tables(scenario)
    c = {k: np.asarray(t[k], np.float64) for k in ("halfvpscale", "centres", "resslope")}
    c.update(ebin=np.float64(t["ebin"]), central=np.float64(t["central"]))
    ref = REF.StrawResponse(_cfg(scenario))
    rng = np.random.default_rng(11)
    top = ref.edep[-1] * 1.2
    kedep = np.concatenate([1000.0 * np.float32(rng.uniform(0.0, top, 4096) / 1000.0).astype(np.float64),
                            np.asarray(ref.edep, np.float64)])
    wl = np.full(kedep.shape, 1500.0)
    want_s = np.array([ref.PieceLine(ref.edep, ref.resslope, float(k)) for k in kedep])
    want_w = np.array([ref.wpRes(float(k), 1500.0) for k in kedep])

    def run(k, w, u):
        with exact.strict(u):
            cj = {kk: jnp.asarray(v) for kk, v in c.items()}
            k, w = jnp.asarray(k).astype(jnp.float64), jnp.asarray(w).astype(jnp.float64)
            return hits._piece(hits._egrid(cj), cj["resslope"], k), hits.wp_res(cj, k, w)

    with jax.enable_x64(precision == "float64"):
        f = jax.jit(run) if precision == "float64" else run
        s, w = (np.asarray(v) for v in f(kedep, wl, np.zeros(2, np.int64)))
    _bits_equal(s, want_s, "PieceLine(resslope)")
    _bits_equal(w, want_w, "wpRes")


def _device_hits(cond, d, pmp, cuts, precision, reflag=None, const=False):
    """hits.straw_hits on the digis (one event per pbt, spill on) under cuts; with reflag, the hits are then re-flagged
    under those cuts (hits.reflag_straw_hits). Rows of the valid hits, in digi order. const: jitted in either precision
    with the conditions closed over (compile-time constants), as the chain jits its decision function."""
    c, tb = hits.device_conditions(cond)
    mod = lambda k: {"MinimumTime": k["minT"], "MaximumTime": k["maxT"], "MinimumEnergy": k["minE"],
                     "MaximumEnergy": k["maxE"], "MinimumRadius": k["minR"], "MaximumRadius": k["maxR"], "FitType": 5}
    s = {**hits.sh_settings(mod(cuts)), "kalfit": True}
    s2 = None if reflag is None else hits.sh_settings(mod(reflag))
    nev = len(d["pbt"])
    sel = [np.flatnonzero(d["ev"] == e) for e in range(nev)]
    p = hits.pack_events({"sid": [d["sid"][i].astype(np.int64) for i in sel], "tdc0": [d["tdc0"][i] for i in sel],
                          "tdc1": [d["tdc1"][i] for i in sel], "tot0": [d["tot0"][i] for i in sel],
                          "tot1": [d["tot1"][i] for i in sel], "pmp": [pmp[i] for i in sel], "pbt": d["pbt"],
                          "spill": np.ones(nev, np.int64)})

    def run(p, c):
        h = hits.straw_hits(p, c, s, tb)
        return h if s2 is None else hits.reflag_straw_hits(h, s2)

    with jax.enable_x64(precision == "float64"):
        if const:
            out = jax.jit(lambda p: run(p, c))(p)
        else:
            out = jax.jit(run)(p, c) if precision == "float64" else run(p, c)
        out = {k: np.asarray(v) for k, v in out.items()}
    valid = out["valid"]
    return {k: v[valid] for k, v in out.items() if v.shape == valid.shape}      # event order = digi order


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_device_straw_hits_follow_the_stock_float_steps(scenario, precision):
    """Full device straw hits against REF.combo_hit, bit for bit, as the tracker test of the numpy and JAX ports
    (tracker/tests/test_strawresponse.py::test_straw_hits_follow_the_stock_float_steps): calibrateTimes' terms in its
    order, the bunch time subtracted in double, the float subtractions, the position sums, Rho in float, the selection
    bits; the pinned digis (one-offset calibrateTimes, float pbt, float dt) and the time cuts on two hits whose float
    time equals the cut while the double time is outside."""
    cond, d, pmp = hit_case(scenario)
    first = _device_hits(cond, d, pmp, WIDE, precision)
    cuts, i, j = edge_cuts(reference_hits(scenario, cond, d, np.asarray(first["edep"], np.float32)))
    got = _device_hits(cond, d, pmp, cuts, precision)
    want = check_hits(scenario, cond, d, got, cuts, ports_ptime=False)
    assert not want["timesel"][i] and not want["timesel"][j]


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_device_straw_hits_jitted_with_conditions_as_constants(scenario, precision):
    """The production path: the straw hits jitted with the conditions closed over (where XLA could turn a division by
    a constant into a reciprocal product), with x64 off for float32 as in the chain. The same stock float steps as
    test_device_straw_hits_follow_the_stock_float_steps, and bit for bit the hits of the unjitted path."""
    cond, d, pmp = hit_case(scenario)
    first = _device_hits(cond, d, pmp, WIDE, precision, const=True)
    cuts, i, j = edge_cuts(reference_hits(scenario, cond, d, np.asarray(first["edep"], np.float32)))
    got = _device_hits(cond, d, pmp, cuts, precision, const=True)
    want = check_hits(scenario, cond, d, got, cuts, ports_ptime=False)
    assert not want["timesel"][i] and not want["timesel"][j]
    plain = _device_hits(cond, d, pmp, cuts, precision)
    assert set(got) == set(plain)
    for k in got:
        assert got[k].dtype == plain[k].dtype and np.array_equal(got[k].view(np.uint8), plain[k].view(np.uint8)), k


@pytest.mark.parametrize("precision", PRECISIONS)
def test_pbt_reaches_the_jit_as_its_double(precision):
    """The double pbt crosses the jit boundary as its two uint32 words (hits.pbt_words): with x64 off a float64
    argument is rounded to float32, which moved float(t - pbtOffset) by an ulp; the words rebuild the double, so
    float(float t - double pbt) is stock's in both chain precisions."""
    rng = np.random.default_rng(3)
    pbt = np.concatenate([rng.uniform(-50.0, 50.0, 256), [0.0, -0.0, 1.0 / 3.0]])
    t = rng.uniform(-100.0, 1700.0, pbt.size).astype(np.float32)
    want = (t.astype(np.float64) - pbt).astype(np.float32)
    hi, lo = hits.pbt_words(pbt)
    assert hi.dtype == lo.dtype == np.uint32

    def run(p, tt):
        with exact.strict(p["pbt_hi"].astype(jnp.int32)):
            v = hits._pbt(p)
            u = jax.lax.bitcast_convert_type(v, jnp.uint64)
            return ((jnp.asarray(tt).astype(jnp.float64) - v).astype(jnp.float32),
                    (u >> 32).astype(jnp.uint32), (u & 0xFFFFFFFF).astype(jnp.uint32))
    with jax.enable_x64(precision == "float64"):
        diff, h2, l2 = (np.asarray(x) for x in jax.jit(run)({"pbt_hi": hi, "pbt_lo": lo}, t))
        plain = np.asarray(jax.jit(lambda b, tt: tt - b)(pbt, t))       # the column as a jit argument
    assert np.array_equal(h2, hi) and np.array_equal(l2, lo)
    _bits_equal(diff, want, "float(t - pbt)")
    if precision == "float32":                         # the rounding the words avoid
        assert np.any(plain.astype(np.float32) != want)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_device_reflag_rho_is_float(precision):
    """hits.reflag_straw_hits computes Rho as XYZVectorF::Rho (float, products unfused), so its radius bit equals the
    one straw_hits sets under the same cuts; the radius cuts sit on hits whose float Rho is the cut while
    hypot(x, y) is on the other side, where a hypot Rho would flag them differently."""
    cond, d, pmp = hit_case("run1a")
    first = _device_hits(cond, d, pmp, WIDE, precision)
    want = reference_hits("run1a", cond, d, np.asarray(first["edep"], np.float32))
    x, y, rho = want["x"], want["y"], want["rho"]
    hyp = np.hypot(x, y)                                              # float32 hypot of the float position
    lo = np.flatnonzero((hyp < rho) & (rho > 310) & (rho < 790))      # hypot below the float Rho: minR = Rho keeps it
    hi = np.flatnonzero((hyp > rho) & (rho > 310) & (rho < 790))
    assert lo.size and hi.size
    a, b = lo[np.argmin(rho[lo])], hi[np.argmax(rho[hi])]
    assert rho[a] < rho[b]
    cuts = dict(WIDE, minR=float(rho[a]), maxR=float(rho[b]))
    direct = _device_hits(cond, d, pmp, cuts, precision)
    again = _device_hits(cond, d, pmp, WIDE, precision, reflag=cuts)
    bit = lambda h: ((np.asarray(h["flag"]) >> hitreco.FLAG["radsel"]) & 1) == 1
    expect = (rho >= np.float32(cuts["minR"])) & (rho <= np.float32(cuts["maxR"]))
    by_hypot = (hyp >= np.float32(cuts["minR"])) & (hyp <= np.float32(cuts["maxR"]))
    assert np.array_equal(bit(direct), expect) and np.array_equal(bit(again), expect)
    assert expect[a] and expect[b] and not by_hypot[a] and not by_hypot[b]
