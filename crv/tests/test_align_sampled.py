"""align.sampled: the sampled CRV chain in a moved geometry (pseudo-data for alignment fits).

Synthetic counters file, lookup table and conditions (no Mu2e assets). Checked: the moved geometry carries module
rotations and the crossings of rotated bars match a bar-frame reference; a zero move is today's chain bit for bit;
the MSC plane and the world side follow the nominal geometry; module, gap and sector moves move the crossings as the
geometry says; keyed streams pair nominal and moved runs (identical draws for an unchanged chord, correlated ones for a
moved chord) and agree statistically with the shared stream; the expected response on rows of the moved (rotated)
geometry is the mean of the sampled photons (NumPy keyed and the JAX twin in the device float); the device transport
keeps the world side of the reference; tier 1b sees the nominal bar frames; parameter files and the runchain flag.
"""
import copy
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from crvfastsim import chain, crossings as X, geometry as G, host_workers, keyed as K, tier1b  # noqa: E402
from crvfastsim import transport as TR  # noqa: E402
from crvfastsim.align import bars as B, sampled as AS  # noqa: E402
from crvfastsim.response import lookup, photons as PH  # noqa: E402

HALF_LENGTH, ATT_MM, SPEED = 1000.0, 3000.0, 160.0

# Two sectors of 2000 mm bars: A with bars along x stacked in y, modules along z; B (below A) with bars along z stacked
# in y, modules along x. Vertical lines at x in [-4700, -4320] cross A (z < 22035) and B (z in 21400 .. 23400).
COUNTERS = """
vector<string> crs.sectorNames = {"A", "B"};
int    crs.nLayers = 2;
double crs.scintillatorBarThickness = 19.8;
double crs.scintillatorBarWidth = 51.3;
double crs.layerOffset = 42;
double crs.gapLarge = 0.2;
double crs.gapSmall = 0.05;
double crs.gapBetweenModules = 4.433;
vector<double> crs.gapBetweenLayers = {9.525};
double crs.scintillatorBarLengthA = 2000;
double crs.scintillatorBarLengthB = 2000;
int crs.nModulesA = 3;
int crs.nModulesB = 2;
int crs.nCountersPerModuleA = 4;
int crs.nCountersPerModuleB = 4;
vector<double> crs.firstCounterA = {-3904.00, 4387, 21439.55};
vector<double> crs.firstCounterB = {-4702.77, 4237, 22400.25};
vector<double> crs.layerDirectionA = {0, 1, 0};
vector<double> crs.layerDirectionB = {0, 1, 0};
vector<double> crs.gapDirectionA = {0, 0, 1};
vector<double> crs.gapDirectionB = {1, 0, 0};
vector<double> crs.offsetDirectionA = {0, 0, -1};
vector<double> crs.offsetDirectionB = {1, 0, 0};
"""
A, B_ = 0, 1     # sector indices


def _table(seed=0):
    """A synthetic lookup table (exponential attenuation, a delay growing with the distance to the SiPM end)."""
    rng = np.random.default_rng(seed)
    edges = {"x": np.linspace(0, 10, 3), "y": np.linspace(-26, 26, 9), "z": np.linspace(-HALF_LENGTH, HALF_LENGTH, 21),
             "beta": np.linspace(0.4, 1, 4), "theta": np.linspace(0, np.pi, 5), "phi": np.linspace(0, np.pi, 4),
             "r": np.linspace(0, 0.7, 4)}
    zc = 0.5 * (edges["z"][1:] + edges["z"][:-1])
    D, E = 40, 3

    def tab(shape, p0, zax):
        n = int(np.prod(shape))
        z = np.broadcast_to(zc.reshape([-1 if i == zax else 1 for i in range(len(shape))]), shape).ravel()
        d = z + HALF_LENGTH
        prob = p0 * np.exp(-d / ATT_MM) * rng.uniform(0.8, 1.2, n)
        j = np.arange(D)
        centre = 4.0 + d / SPEED
        w = np.rint(40 * np.exp(-0.5 * ((j[None, :] - centre[:, None]) / 2.5) ** 2)).astype(np.uint8)
        w[:, 0] = np.maximum(w[:, 0], 1)
        e = rng.integers(0, 40, (n, E)).astype(np.uint8)
        return lookup.Table(prob.astype(np.float32), w, w.sum(1, dtype=np.int32), e, e.sum(1, dtype=np.int32))

    nx, ny, nz = 2, 8, 20
    T = {"scint": tab((nx, ny, nz), 0.004, 2), "ckscint": tab((nx, ny, nz, 3), 0.004, 2),
         "ckfiber": tab((3, 4, 3, 3, nz), 0.02, 4)}
    return lookup.LookupTable("LookupTable_synth", (6, 0), 0, 9.64, 25.42, HALF_LENGTH, 26.0, 2.0, 1.0, 0.7, 1.75,
                              0.126, 0.0, np.array([[0.5, 0], [1, 20.0]]), np.array([[0.5, 0], [1, 20.0]]), edges, T)


RCFG = PH.ResponseConfig(sectors={"A": PH.SectorConfig("synth", 0, 39794.0), "B": PH.SectorConfig("synth", 0, 28610.0)},
                         photon_yield_scale=0.5, atten_ratio={"A": 0.9}, speed_ratio={"A": 1.1})
# the chain tests: a fifth of the light (the keyed SiPM stage runs one call per SiPM, its cost grows with the photons)
CFG = chain.ChainConfig(response=replace(RCFG, photon_yield_scale=0.1))
# 200 mm of concrete between the generation height and the MSC plane: stage C scatters there
WORLD = [("CONCRETE_MARS", np.array([[1, 0, 0, 50000.], [-1, 0, 0, 50000.], [0, 1, 0, 5200.], [0, -1, 0, -5000.],
                                     [0, 0, 1, 1e6], [0, 0, -1, 1e6]], float),
          np.array([-50000., 5000., -1e6]), np.array([50000., 5200., 1e6]))]


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    p = tmp_path_factory.mktemp("align_sampled") / "counters.txt"
    p.write_text(COUNTERS)
    L = B.layout(str(p))
    n = 4 * L.nbars
    z = np.zeros(n)
    dev = np.random.default_rng(5).normal(0, 0.05, n)
    cond = chain.Conditions(z + 100, z + 400, z + 11, z, np.zeros(n, np.int64), np.zeros(n, np.int64),
                            np.zeros(n, np.int64), dev)
    pmap = np.random.default_rng(2).random((40, 40)) ** 4
    return dict(L=L, cond=cond, tables={"synth": _table()}, pmap=pmap)


def _gen(n, seed=1, spread=0.02, z=(21460.0, 23300.0), p=3000.0, x=(-4700.0, -4320.0)):
    """Downward muons through (x, 4500, z), generated at y = 6000."""
    rng = np.random.default_rng(seed)
    P = np.c_[rng.uniform(*x, n), np.full(n, 4500.0), rng.uniform(*z, n)]
    u = np.c_[rng.normal(0, spread, n), -np.ones(n), rng.normal(0, spread, n)]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    o = P - u * (1500.0 / -u[:, 1])[:, None]
    return pd.DataFrame(dict(run=np.ones(n, np.int64), subrun=np.full(n, 3, np.int64), event=np.arange(1, n + 1),
                             idx=np.zeros(n, np.int64), pdg=np.where(rng.random(n) < 0.55, -13, 13),
                             x=o[:, 0], y=o[:, 1], z=o[:, 2], px=p * u[:, 0], py=p * u[:, 1], pz=p * u[:, 2],
                             t=np.zeros(n)))


def _theta(L, **fields):
    z = B.AlignParams.zeros(L)
    return z._replace(**{k: np.asarray(v, np.float64) for k, v in fields.items()})


def _module(L, s, m, v):
    a = np.zeros((L.n_sectors, L.n_modules_max, 3))
    a[s, m] = v
    return a


def _transport(gen, geom, seed, **kw):
    return TR.transport(gen, geom, np.random.default_rng(seed), stage="C", world=WORLD, **kw)


def _module_bars(L, s, m):
    return np.flatnonzero((L.geom.sector == s) & (L.geom.module == m))


def _through(steps, geom, tol=1e-6):
    """[n] bool: steps that enter through the top face of their (unrotated) bar and leave through its bottom face."""
    b = steps.bar.to_numpy().astype(np.int64)
    top = geom.center[b, 1] + geom.halflen[b, 1]
    bot = geom.center[b, 1] - geom.halflen[b, 1]
    return (np.abs(steps.y0.to_numpy() - top) < tol) & (np.abs(steps.y1.to_numpy() - bot) < tol)


# ---------------------------------------------------------------------------------------------------------------------
# Geometry and crossings

def test_moved_geometry_carries_rotations(case):
    L = case["L"]
    zero = B.moved_geometry(L, B.AlignParams.zeros(L))
    assert zero.axes is None
    np.testing.assert_array_equal(zero.center, L.geom.center)
    th = _theta(L, module_rotation=_module(L, A, 1, [0.5, 1.0, 3.0]), module_offset=_module(L, B_, 0, [1, 2, 3]))
    g = B.moved_geometry(L, th)
    c, axes = (np.asarray(x) for x in B.centres(L, th))
    np.testing.assert_array_equal(g.center, c)
    np.testing.assert_array_equal(g.axes, axes)
    np.testing.assert_array_equal(g.halflen, L.geom.halflen)
    rot = G.rotated_bars(g)
    np.testing.assert_array_equal(np.flatnonzero(rot), _module_bars(L, A, 1))
    lo, hi = G.bounds(g)
    lo0, hi0 = G.bounds(L.geom)
    np.testing.assert_array_equal(lo[~rot], (g.center - g.halflen)[~rot])     # unrotated: the box, bit for bit
    assert np.all(hi[rot] - lo[rot] > hi0[rot] - lo0[rot])                     # rotated: an enclosing, larger box
    # bar frames round trip
    pts = np.random.default_rng(3).normal(0, 50, (L.nbars, 3)) + g.center
    bars = np.arange(L.nbars)
    np.testing.assert_allclose(G.from_local(g, bars, G.to_local(g, bars, pts)), pts, rtol=0, atol=1e-9)


def test_rotated_crossings_match_a_bar_frame_reference(case):
    L = case["L"]
    th = _theta(L, module_rotation=_module(L, A, 1, [2.0, -1.0, 4.0]) + _module(L, B_, 1, [0.0, 3.0, -2.0]))
    g = B.moved_geometry(L, th)
    rng = np.random.default_rng(7)
    n = 400
    o = np.c_[rng.uniform(-4800, -3000, n), np.full(n, 4600.0), rng.uniform(21400, 22800, n)]
    d = np.c_[rng.normal(0, 0.4, n), -np.ones(n), rng.normal(0, 0.4, n)]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    x = X.crossings(o, d, g, backend="numpy")
    # reference: every (line, bar) pair in each bar's frame with the inverse of the frame matrix
    h = G.half_local(g)
    want = []
    for b in range(L.nbars):
        F = G.bar_frames(g)[b]
        ol = np.linalg.solve(F.T, (o - g.center[b]).T).T
        dl = np.linalg.solve(F.T, d.T).T
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-h[b] - ol) / dl, (h[b] - ol) / dl
        t_in = np.maximum(np.nanmax(np.minimum(t1, t2), 1), 0.0)
        t_out = np.nanmin(np.maximum(t1, t2), 1)
        for i in np.flatnonzero(t_out > t_in):
            want.append((i, b, t_in[i], t_out[i]))
    want = np.array(sorted(want))
    np.testing.assert_array_equal(x[:, :2].astype(np.int64), want[:, :2].astype(np.int64))
    np.testing.assert_allclose(x[:, 2:4], want[:, 2:], rtol=0, atol=1e-9)
    np.testing.assert_allclose(x[:, 4], x[:, 3] - x[:, 2], rtol=0, atol=0)
    # bars of unrotated modules: the rows of the geometry without the rotations, bit for bit
    x0 = X.crossings(o, d, L.geom, backend="numpy")
    keep = ~G.rotated_bars(g)
    np.testing.assert_array_equal(x[keep[x[:, 1].astype(np.int64)]], x0[keep[x0[:, 1].astype(np.int64)]])
    # the two-level (per-module) path gives the same rows
    np.testing.assert_array_equal(X.crossings(o, d, g, backend="numpy", per_module_above=1), x)


def test_moved_modules_gaps_and_sectors_move_the_crossings(case):
    L = case["L"]
    th = _theta(L, gap=np.array([[2.0, 0.0], [0.0, 0.0]])[:, :L.n_modules_max - 1],
                sector_offset=np.array([[0.0, 0.0, 0.0], [3.0, -1.0, 0.0]]),
                module_offset=_module(L, A, 2, [0.0, -1.5, 0.0]))
    g = B.moved_geometry(L, th)
    shift = g.center - L.geom.center
    a0 = _module_bars(L, A, 0)
    np.testing.assert_array_equal(shift[a0], 0.0)
    np.testing.assert_allclose(shift[_module_bars(L, A, 1)], [[0, 0, 2.0]] * 8, atol=1e-9)
    np.testing.assert_allclose(shift[_module_bars(L, A, 2)], [[0, -1.5, 2.0]] * 8, atol=1e-9)
    np.testing.assert_allclose(shift[L.geom.sector == B_], [[3.0, -1.0, 0.0]] * 16, atol=1e-9)
    # a vertical line through each bar (300 mm from its centre along the bar, 10 mm across): the moved bar's entry and
    # exit points are the nominal ones shifted with the bar
    along = np.eye(3)[L.geom.local_to_world[:, 2]] * 300.0
    across = np.eye(3)[L.geom.local_to_world[:, 1]] * 10.0
    down = np.tile([0.0, -1.0, 0.0], (L.nbars, 1))
    for geom, c in ((L.geom, L.geom.center), (g, g.center)):
        o = c + along + across
        o[:, 1] = 4600.0
        rows = X.crossings(o, down, geom, backend="numpy")
        mine = rows[rows[:, 0] == rows[:, 1]]                     # line i through bar i
        assert len(mine) == L.nbars
        if geom is L.geom:
            o_n, t_n = o, mine
        else:
            o_m, t_m = o, mine
    entry_n, exit_n = o_n + down * t_n[:, 2:3], o_n + down * t_n[:, 3:4]
    entry_m, exit_m = o_m + down * t_m[:, 2:3], o_m + down * t_m[:, 3:4]
    np.testing.assert_allclose(entry_m - entry_n, shift, rtol=0, atol=1e-9)
    np.testing.assert_allclose(exit_m - exit_n, shift, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(t_m[a0], t_n[a0])                # unmoved bars: the same rows


# ---------------------------------------------------------------------------------------------------------------------
# Zero move, world side

def test_zero_move_is_todays_chain_bit_for_bit(case):
    L = case["L"]
    gen = _gen(120)
    zero = B.moved_geometry(L, B.AlignParams.zeros(L))
    a, pa = _transport(gen, L.geom, 4)
    b, pb = _transport(gen, zero, 4, reference=L.geom)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    pd.testing.assert_frame_equal(pa, pb, check_exact=True)
    assert len(a) > 200
    # the driver without keyed streams is the chain's transport and two-stage response on one generator
    out = AS.run(gen, L, B.AlignParams.zeros(L), case["cond"], CFG, case["tables"], case["pmap"], seed=9, keyed=False,
                 world=WORLD)
    rng = np.random.default_rng([9, 1])
    st, pa = TR.transport(gen, L.geom, rng, stage="C", world=WORLD)
    Q = chain.charges(st, pa, L.geom, case["cond"], CFG, rng, tabs=case["tables"], pmap=case["pmap"])
    pd.testing.assert_frame_equal(out["steps"], st, check_exact=True)
    assert set(out["charges"]) == set(Q)
    for k in Q:
        np.testing.assert_array_equal(out["charges"][k], Q[k])
    assert len(Q["pe"]) > 100
    # keyed streams: the same keyed run twice is the same run; to_frame between equal geometries changes nothing
    few = gen.iloc[:40].reset_index(drop=True)
    k1 = AS.run(few, L, B.AlignParams.zeros(L), case["cond"], CFG, case["tables"], case["pmap"], seed=9, world=WORLD)
    k2 = AS.run(few, L, B.AlignParams.zeros(L), case["cond"], CFG, case["tables"], case["pmap"], seed=9, world=WORLD,
                nominal=copy.copy(L.geom))                   # a run-configuration copy of the nominal geometry
    pd.testing.assert_frame_equal(k1["steps"], k2["steps"], check_exact=True)
    for k in k1["charges"]:
        np.testing.assert_array_equal(k1["charges"][k], k2["charges"][k])
    assert AS.to_frame(st, L.geom, zero) is st


def test_msc_plane_and_world_side_follow_the_reference(case, monkeypatch):
    L = case["L"]
    gen = _gen(300, seed=2)
    th = _theta(L, sector_offset=np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]))    # sector A (the top) up 2 mm
    g = B.moved_geometry(L, th)
    assert TR.msc_plane(g) != TR.msc_plane(L.geom)
    planes = []
    real = TR.msc_to_plane
    monkeypatch.setattr(TR, "msc_to_plane", lambda rng, o, d, p, y, *a, **k: planes.append(y) or real(rng, o, d, p, y,
                                                                                                      *a, **k))
    keyed = lambda: K.KeyedStreams(11)                                                       # noqa: E731
    nom, _ = _transport(gen, L.geom, 5, keyed=keyed())
    ref, _ = _transport(gen, g, 5, keyed=keyed(), reference=L.geom)
    own, _ = _transport(gen, g, 5, keyed=keyed())
    assert planes == [TR.msc_plane(L.geom)] * 2 + [TR.msc_plane(g)]
    # muons that cross no bar of sector A: their sector-B steps are the nominal ones, bit for bit, with the nominal
    # world side; with the moved geometry's own (higher) plane they are not
    hit_a = lambda s: set(s.event[s.bar.isin(np.flatnonzero(L.geom.sector == A))])             # noqa: E731
    clean = sorted(set(nom.event) - hit_a(nom) - hit_a(ref) - hit_a(own))
    assert len(clean) > 50
    sel = lambda s: s[s.event.isin(clean)].reset_index(drop=True)                             # noqa: E731
    pd.testing.assert_frame_equal(sel(ref), sel(nom), check_exact=True)
    assert not np.array_equal(sel(own)[["x0", "z0"]].to_numpy(), sel(nom)[["x0", "z0"]].to_numpy())
    # and sector A's steps (lifted above the reference plane: the lines are extended back above it) sit 2 mm higher
    in_a = lambda s, geom: s[s.bar.isin(np.flatnonzero(L.geom.sector == A)) & _through(s, geom)]   # noqa: E731
    a_n, a_r = (in_a(s, geom).set_index(["event", "bar"]) for s, geom in ((nom, L.geom), (ref, g)))
    both = a_n.index.intersection(a_r.index)
    assert len(both) > 100
    dy = a_r.loc[both, "y0"].to_numpy() - a_n.loc[both, "y0"].to_numpy()
    np.testing.assert_allclose(dy, 2.0, rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------------------------------------------------
# Common random numbers

def _slot_table(out):
    s = out["slots"]
    return pd.DataFrame({"label": s["event"] * chain.CHAN_MULT + s["channel"], "bar": s["channel"] // 4,
                         "pe": s["pe"], "time": s["time"]}).set_index("label")


def test_common_random_numbers_pair_nominal_and_moved(case):
    L = case["L"]
    gen = _gen(110, seed=3, z=(21460.0, 22030.0))
    # module A1 1.5 mm down (along the bar thickness: a chord moves along the bar by 1.5 mm times its slope, a few
    # hundredths of a mm), module A2 turned 1 mrad about y (the chords move by up to 1 mm across the bars)
    th = _theta(L, module_offset=_module(L, A, 1, [0.0, -1.5, 0.0]), module_rotation=_module(L, A, 2, [0.0, 1.0, 0.0]))
    args = (case["cond"], CFG, case["tables"], case["pmap"])
    nom = AS.run(gen, L, B.AlignParams.zeros(L), *args, seed=21, world=WORLD)
    mov = AS.run(gen, L, th, *args, seed=21, world=WORLD)
    ind = AS.run(gen, L, B.AlignParams.zeros(L), *args, seed=22, world=WORLD)
    a1, a2 = _module_bars(L, A, 1), _module_bars(L, A, 2)
    moved = np.r_[a1, a2]
    sn, sm = nom["steps"], mov["steps"]
    # muons that cross no moved bar in either run: every step and charge identical
    touched = set(sn.event[sn.bar.isin(moved)]) | set(sm.event[sm.bar.isin(moved)])
    clean = sorted(set(sn.event) - touched)
    assert len(clean) > 20
    sel = lambda s: s[s.event.isin(clean)].reset_index(drop=True)                             # noqa: E731
    pd.testing.assert_frame_equal(sel(sm), sel(sn), check_exact=True)
    tn, tm, ti = _slot_table(nom), _slot_table(mov), _slot_table(ind)
    ev = lambda t: (t.index // chain.CHAN_MULT) & ((1 << 20) - 1)                              # noqa: E731
    cn, cm = tn[np.isin(ev(tn), clean)], tm[np.isin(ev(tm), clean)]
    pd.testing.assert_frame_equal(cm, cn, check_exact=True)
    # module A1: muons whose A1 crossings go top face -> bottom face in both runs over the same bars (and that cross no
    # bar of A2): the same chords 1.5 mm lower, entered later; the same deposits (up to the air loss of 1.5 mm); the
    # same draws for the photons and charges (most channels identical: the chords move along the bars a little)
    gm = mov["geometry"]

    def a1_steps(s, geom):
        s1 = s[s.bar.isin(a1)]
        bad = set(s1.event[~_through(s1, geom)]) | set(s.event[s.bar.isin(a2)])
        return s1[~s1.event.isin(bad)]

    kn, km = a1_steps(sn, L.geom), a1_steps(sm, gm)
    bars_of = lambda s: s.groupby("event").bar.apply(frozenset)                               # noqa: E731
    bn, bm = bars_of(kn), bars_of(km)
    good = [e for e in bn.index.intersection(bm.index) if bn[e] == bm[e]]
    assert len(good) > 20
    kn, km = (s[s.event.isin(good)].set_index(["event", "bar"]).sort_index() for s in (kn, km))
    assert kn.index.equals(km.index)
    np.testing.assert_allclose(km.y0 - kn.y0, -1.5, rtol=0, atol=1e-9)
    np.testing.assert_allclose(km.y1 - kn.y1, -1.5, rtol=0, atol=1e-9)
    np.testing.assert_allclose(km.len, kn.len, rtol=1e-9)
    np.testing.assert_allclose(km.edep, kn.edep, rtol=1e-6)
    dt = (km.t0 - kn.t0).to_numpy()
    assert np.all(dt > 0)
    lab = tn.index[np.isin(tn.bar, a1) & np.isin(ev(tn), good)].intersection(tm.index).intersection(ti.index)
    assert len(lab) > 40
    same = np.isclose(tm.loc[lab, "pe"], tn.loc[lab, "pe"], rtol=1e-6, atol=0)
    assert same.mean() > 0.75, same.mean()
    np.testing.assert_allclose(np.median(np.abs(tm.loc[lab, "pe"] - tn.loc[lab, "pe"])), 0.0, atol=1e-6)
    assert np.median(np.abs(ti.loc[lab, "pe"] - tn.loc[lab, "pe"])) > 0
    # module A2 (turned): its channels pair; the paired PE differences are far narrower than independent ones (median
    # absolute difference: robust to the few chords that move across a bar edge)
    lab2 = tn.index[np.isin(tn.bar, a2)].intersection(tm.index).intersection(ti.index)
    assert len(lab2) > 40
    paired = np.abs(tm.loc[lab2, "pe"] - tn.loc[lab2, "pe"]).to_numpy()
    indep = np.abs(ti.loc[lab2, "pe"] - tn.loc[lab2, "pe"]).to_numpy()
    assert np.median(paired) < 0.2 * np.median(indep), (np.median(paired), np.median(indep))


@pytest.mark.slow   # ~30 s of keyed per-row calls (nightly tier)
def test_keyed_streams_agree_with_the_shared_stream(case):
    """The keyed chain draws from the same laws as the shared generator: deposits and SiPM PE agree in mean."""
    L = case["L"]
    gen = _gen(200, seed=4, z=(21460.0, 22030.0))
    args = (case["cond"], CFG, case["tables"], case["pmap"])
    zero = B.AlignParams.zeros(L)
    kd = AS.run(gen, L, zero, *args, seed=31, world=WORLD)
    sd = AS.run(gen, L, zero, *args, seed=32, world=WORLD, keyed=False)
    for name, a, b in (("edep", kd["steps"].edep.to_numpy(), sd["steps"].edep.to_numpy()),
                       ("pe", kd["slots"]["pe"], sd["slots"]["pe"]),
                       ("time", kd["slots"]["time"], sd["slots"]["time"])):
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        assert abs(a.mean() - b.mean()) < 5 * se, (name, a.mean(), b.mean(), se)
        for q in (0.25, 0.5, 0.75):
            assert abs(np.quantile(a, q) - np.quantile(b, q)) < 0.1 * np.quantile(b, q) + 1e-9, (name, q)
    assert abs(len(kd["slots"]["pe"]) / len(sd["slots"]["pe"]) - 1) < 0.08


def test_keyed_streams_reuse_and_vectorised_fallback():
    s = K.KeyedStreams(3)
    assert s.generator("a", (1, 2)) is s.generator("a", [1, 2])
    x = s.generator("a", (1, 2)).random(4)
    y = K.KeyedStreams(3).generator("b", (1, 2)).random(4)
    assert not np.array_equal(x, y)
    rows = s.rows("c", [[1, 0], [2, 0], [3, 0]])
    got = rows.call([2, 0], lambda g, v, scale: g.normal(v, scale), np.array([10.0, 20.0]), 1.0)
    want = [np.random.default_rng([3, K.site_code("c"), 3, 0]).normal(10.0, 1.0),
            np.random.default_rng([3, K.site_code("c"), 1, 0]).normal(20.0, 1.0)]
    np.testing.assert_array_equal(got, want)
    g = np.random.default_rng(5)
    np.testing.assert_array_equal(K.draw(g, None, None, K.normals, np.zeros(3)),
                                  np.random.default_rng(5).standard_normal(3))
    with pytest.raises(ValueError):
        s.generator("a", (-1,))
    with pytest.raises(ValueError):
        s.generator("a", (2 ** 32,))
    assert AS.sipm_key(((3 << 20) | 17) * chain.CHAN_MULT + 5, 2) == (2, 3, 17, 5)
    # no row: no draw
    empty = s.rows("d", np.zeros((0, 5), np.int64))
    assert len(empty.call([], lambda g, v: g.normal(v), np.zeros(0))) == 0


def test_keyed_chain_without_crossings(case):
    L = case["L"]
    gen = _gen(5, seed=12, spread=0.0, x=(-5900.0, -5800.0))     # near the CRV (traced to the plane), no bar crossed
    out = AS.run(gen, L, B.AlignParams.zeros(L), case["cond"], CFG, case["tables"], case["pmap"], seed=3, world=WORLD)
    assert len(out["steps"]) == 0 and len(out["charges"]["chan"]) == 0 and len(out["slots"]["pe"]) == 0


# ---------------------------------------------------------------------------------------------------------------------
# Expected = sampled in a rotated geometry

def _rotated_steps(case, n=6, seed=6):
    L = case["L"]
    th = _theta(L, module_rotation=_module(L, A, 1, [1.0, -2.0, 3.0]), module_offset=_module(L, A, 1, [0, 0, 1.0]))
    g = B.moved_geometry(L, th)
    rng = np.random.default_rng(seed)
    a1 = _module_bars(L, A, 1)
    c = g.center[a1[rng.integers(0, len(a1), n)]]
    P = c + np.c_[rng.uniform(-700, 700, n), np.zeros(n), rng.uniform(-15, 15, n)]
    u = np.c_[rng.normal(0, 0.1, n), -np.ones(n), rng.normal(0, 0.1, n)]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    o = P - u * (100.0 / -u[:, 1])[:, None]
    gen = pd.DataFrame(dict(run=1, subrun=1, event=np.arange(1, n + 1), idx=0, pdg=13, x=o[:, 0], y=o[:, 1],
                            z=o[:, 2], px=2000 * u[:, 0], py=2000 * u[:, 1], pz=2000 * u[:, 2], t=np.zeros(n)))
    st, pa = TR.transport(gen, g, np.random.default_rng(seed), stage="A")
    st = st[st.bar.isin(a1)].reset_index(drop=True)
    assert len(st) >= n
    return g, st, np.full(len(st), 13)


def _expected_arrivals(case, g, st, pdg):
    pytest.importorskip("hepsimlib.expected")
    from crvfastsim.response import expected as EXP
    rows = EXP.build_rows(st, pdg, g, RCFG, case["tables"], event=np.arange(len(st)))
    resp = EXP.ExpectedResponse(rows, case["tables"], case["pmap"], replace(CFG.sipm), interpolation="nearest")
    out = resp(EXP.params_from_config(RCFG, CFG.sipm, g, case["cond"].deviation))
    assert int(out["clamped"]) == 0
    return rows.slots, np.asarray(out["arrivals"])


def _pulls(slots, exp, counts):
    reps = len(counts)
    mu = counts.mean(0)
    err = np.sqrt(np.maximum(counts.var(0, ddof=1), exp) / reps)
    keep = exp > 1
    assert keep.sum() >= 0.8 * len(exp)
    return (exp - mu)[keep] / err[keep]


def test_expected_equals_sampled_in_a_rotated_geometry(case):
    g, st, pdg = _rotated_steps(case)
    slots, exp = _expected_arrivals(case, g, st, pdg)
    key = slots[:, 0] * 10_000 + slots[:, 1]
    reps = 100
    counts = np.zeros((reps, len(slots)))
    for r in range(reps):
        s, c, _ = AS.photons(st, pdg, g, RCFG, case["tables"], case["cond"].deviation, K.KeyedStreams(1000 + r))
        k = np.searchsorted(key, s * 10_000 + c)
        assert np.array_equal(key[k], s * 10_000 + c)
        counts[r] = np.bincount(k, minlength=len(slots))
    pull = _pulls(slots, exp, counts)
    assert np.max(np.abs(pull)) < 5, pull
    # the steps carried rigidly into the unrotated geometry (to_frame) give the same response
    s0, e0 = _expected_arrivals(case, B.moved_geometry(case["L"], B.AlignParams.zeros(case["L"])),
                                AS.to_frame(st, g, case["L"].geom), pdg)
    np.testing.assert_allclose(e0, exp, rtol=1e-9)         # carried with the bar: the same response


def test_jax_photons_in_a_rotated_geometry(case):
    """The JAX photon twin (device float of the lane) on the rotated geometry: its mean is the expected response."""
    from crvfastsim.response import photons_jax as PJ
    g, st, pdg = _rotated_steps(case, seed=8)
    slots, exp = _expected_arrivals(case, g, st, pdg)
    key = slots[:, 0] * 10_000 + slots[:, 1]
    dt = {"synth": PJ.DeviceTable(case["tables"]["synth"])}
    reps = 100
    counts = np.zeros((reps, len(slots)))
    for r in range(reps):
        s, c, _ = PJ.make_photons(st, pdg, g, RCFG, dt, case["cond"].deviation, np.random.default_rng(r),
                                  jax.random.PRNGKey(r))
        k = np.searchsorted(key, s * 10_000 + c)
        counts[r] = np.bincount(k, minlength=len(slots))
    pull = _pulls(slots, exp, counts)
    assert np.max(np.abs(pull)) < 5, pull


# ---------------------------------------------------------------------------------------------------------------------
# Device transport, runchain plumbing, parameters

def test_device_transport_keeps_the_reference_world_side(case):
    from crvfastsim import transport_jax as TJ
    L = case["L"]
    th = _theta(L, module_offset=_module(L, A, 1, [0.0, -1.5, 0.0]),
                sector_offset=np.array([[0.0, -2.0, 0.0], [0.0, 0.0, 0.0]]))
    g = B.moved_geometry(L, th)
    with pytest.raises(NotImplementedError):
        TJ.DeviceTransport(B.moved_geometry(L, _theta(L, module_rotation=_module(L, A, 0, [0, 1.0, 0]))), [])
    lifted = B.moved_geometry(L, _theta(L, sector_offset=np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])))
    with pytest.raises(NotImplementedError):
        TJ.DeviceTransport(lifted, [], stage="C", reference=L.geom)
    far = B.moved_geometry(L, _theta(L, sector_offset=np.array([[0.0, 0.0, 0.0], [0.0, -2 * TJ.ALIGN_BOX_MARGIN, 0.0]])))
    with pytest.raises(ValueError, match="reference box"):
        TJ.DeviceTransport(far, [], stage="C", reference=L.geom)
    dn = TJ.DeviceTransport(L.geom, [], stage="C", batch_size=64, capacity=16)
    dm = TJ.DeviceTransport(g, [], stage="C", batch_size=64, capacity=16, reference=L.geom)
    assert dm.y == dn.y == TR.msc_plane(L.geom) != TR.msc_plane(g)
    gen = _gen(100, seed=9)
    sn, _ = TJ.transport(gen, L.geom, np.random.default_rng(3), stage="C", prepared=dn)
    sm, _ = TJ.transport(gen, g, np.random.default_rng(3), stage="C", prepared=dm, reference=L.geom)
    with pytest.raises(ValueError, match="reference"):
        TJ.transport(gen, g, np.random.default_rng(3), stage="C", prepared=dm, reference=g)
    a = np.flatnonzero(L.geom.sector == A)
    clean = sorted(set(sn.event) - set(sn.event[sn.bar.isin(a)]) - set(sm.event[sm.bar.isin(a)]))
    assert len(clean) > 20
    sel = lambda s: s[s.event.isin(clean)].reset_index(drop=True)                             # noqa: E731
    pd.testing.assert_frame_equal(sel(sm), sel(sn), check_exact=True)
    a1 = _module_bars(L, A, 1)
    kn, km = (s[s.bar.isin(a1) & _through(s, geom, 5e-3)].set_index(["event", "bar"])
              for s, geom in ((sn, L.geom), (sm, g)))
    both = kn.index.intersection(km.index)
    assert len(both) > 10
    np.testing.assert_allclose(km.loc[both, "y0"] - kn.loc[both, "y0"], -3.5, rtol=0, atol=5e-3)


def test_host_stage_gives_tier1b_the_nominal_bar_frames(case, monkeypatch):
    L = case["L"]
    th = _theta(L, module_offset=_module(L, A, 1, [0.4, -1.5, 0.7]), module_rotation=_module(L, A, 2, [0.0, 2.0, 0.0]))
    g = AS.moved(L, th, like=L.geom)
    seen = {}

    def fake_tier1b(st, pa, gen, lib, geom, rng, **opt):
        seen["steps"], seen["geom"] = st.copy(), geom
        return st, pa, {}

    monkeypatch.setattr(tier1b, "sample", fake_tier1b)
    ctx = dict(geom=L.geom, world=WORLD, ab=None, tagger=None, bar_cut=None, below=None, range_out=False,
               below_msc=False, lib=None, tier1b_options={})
    gen = _gen(150, seed=10, z=(21460.0, 22030.0))
    out, _ = host_workers.numpy_host_stage(gen, np.random.default_rng(4), dict(ctx, moved=g), {})
    assert seen["geom"] is L.geom
    direct, _ = _transport(gen, g, 4, reference=L.geom)
    pd.testing.assert_frame_equal(out[direct.columns], direct, check_exact=False, rtol=0, atol=1e-9)
    moved = AS.moved_bars(L.geom, g)
    bar = direct.bar.to_numpy()
    assert moved[bar].sum() > 50 and (~moved[bar]).sum() > 50
    for e in "01":
        cols = [f"{c}{e}" for c in "xyz"]
        np.testing.assert_allclose(G.to_local(L.geom, bar, seen["steps"][cols].to_numpy()),
                                   G.to_local(g, bar, direct[cols].to_numpy()), rtol=0, atol=1e-9)
    unmoved = ~moved[bar]
    pd.testing.assert_frame_equal(seen["steps"][unmoved].reset_index(drop=True),
                                  direct[unmoved].reset_index(drop=True), check_exact=True)
    pn = np.linalg.norm(seen["steps"][["px0", "py0", "pz0"]].to_numpy(), axis=1)
    np.testing.assert_allclose(pn, np.linalg.norm(direct[["px0", "py0", "pz0"]].to_numpy(), axis=1), rtol=1e-12)
    # without a move the host stage is the one it always was
    plain, _ = host_workers.numpy_host_stage(gen, np.random.default_rng(4), ctx, {})
    zero, _ = host_workers.numpy_host_stage(gen, np.random.default_rng(4),
                                            dict(ctx, moved=AS.moved(L, B.AlignParams.zeros(L), like=L.geom)), {})
    pd.testing.assert_frame_equal(zero, plain, check_exact=True)


def test_parameter_files_and_the_runchain_flag(case, tmp_path):
    from crvfastsim import cli
    from crvfastsim.analyses import runchain
    L = case["L"]
    th = _theta(L, module_rotation=_module(L, A, 1, [0, 1.0, 0]), gap=np.ones((2, L.n_modules_max - 1)),
                common_offset=[0.0, 0.5, 0.0])
    for name in ("theta.json", "theta.npz"):
        AS.save_params(tmp_path / name, th)
        back = AS.load_params(tmp_path / name, L)
        for a, b in zip(back, th):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    (tmp_path / "part.json").write_text(json.dumps({"common_offset": [0, 0, 2.5]}))
    part = AS.load_params(tmp_path / "part.json", L)
    np.testing.assert_array_equal(part.common_offset, [0, 0, 2.5])
    np.testing.assert_array_equal(part.module_offset, 0.0)
    with pytest.raises(KeyError):
        AS.params_from_dict({"tilt": [1.0]}, L)
    with pytest.raises(ValueError):
        AS.params_from_dict({"common_offset": [1.0, 2.0]}, L)
    ccfg = L.config
    moved, rec = runchain._aligned_geometry(str(tmp_path / "theta.json"), L.geom, ccfg)
    assert rec["rotated"] and rec["moved_bars"] > 0 and rec["source"] == "theta.json"
    np.testing.assert_array_equal(moved.center, B.moved_geometry(L, th).center)
    zero, rec0 = runchain._aligned_geometry(B.AlignParams.zeros(L), L.geom, ccfg)
    assert rec0["moved_bars"] == 0 and zero.axes is None
    np.testing.assert_array_equal(zero.center, L.geom.center)
    assert runchain._aligned_geometry(None, L.geom, ccfg) == (None, None)
    args = cli.build_parser().parse_args(["runchain", "native", "--align", "t.json", "--align-reco", "moved"])
    assert args.align == "t.json" and args.align_reco == "moved"
    assert cli.build_parser().parse_args(["runchain", "native"]).align_reco == "nominal"
    with pytest.raises(ValueError, match="align"):
        runchain.run(["x.root"], str(tmp_path), align="t.json", steps_input=True)
