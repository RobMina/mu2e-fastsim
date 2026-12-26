"""W11 S1-S2 without the GDML: range-out in the stopper's pieces against the CSDA range, stops assigned to the box
that holds them, decay or capture in the stop's material, pre-selection; with $M2FS_DATA, a short S0-S2 run."""
import os

import numpy as np
import pandas as pd
import pytest

from hepsimkernels import mustop
from hepsimkernels import transport as htr
from mu2efastsim import eloss, materials
from stopperfastsim import geometry as G
from stopperfastsim import stops as S

import _stopper_toy as T  # noqa: E402


def _p_for_range(mat, r_mm):
    lo, hi = 10.0, 5000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(htr.csda_range(mat, np.array([mid]))[0]) < r_mm else (lo, mid)
    return 0.5 * (lo + hi)


def test_range_out_in_one_thick_layer():
    """Muons along w into 1 m of aluminium stop at the CSDA range (path), spread by range straggling and scattering."""
    s = G.Stack((G.Layer(G.AL, 1000.0, 2000.0, 2000.0, "block"),), pose=G.Pose(centre=(0.0, 0.0, 0.0)))
    sw = S.StopperWorld(s)
    mat = materials.get(G.AL)
    R = 400.0
    n = 4000
    p = np.full(n, _p_for_range(mat, R))
    o = np.tile([0.0, 0.0, -500.0 - 0.5], (n, 1))                 # 0.5 mm inside the 1 mm-padded box, along +w
    d = np.tile([0.0, 0.0, 1.0], (n, 1))
    idx, pos, box, dist, n_air = S.range_out(sw, o, d, p, np.random.default_rng(1), step_mm=2.0)
    assert len(idx) == n and n_air == 0 and np.all(box == 0)
    path = dist - 0.5                                              # path inside the material (the pad is air)
    assert abs(path.mean() / R - 1) < 0.02
    assert 0.02 < path.std() / R < 0.08
    depth = pos[:, 2] + 500.0
    assert np.all(depth <= path + 1e-6) and depth.mean() > 0.9 * R  # scattering shortens the depth, not much


def test_spec_stack_stops_land_in_material_boxes():
    """Low-momentum muons down the plate column of a layered stack stop in the top plate rows; every stop lies in a
    box (at most 1 % left in an air gap)."""
    s = T.toy(G.Pose(centre=(0.0, 0.0, 0.0)))
    sw = S.StopperWorld(s)
    n = 3000
    top = 0.5 * s.height + 0.5
    o = s.to_global(np.tile([0.0, top, T.PLATE_W], (n, 1)))
    d = np.tile(-s.axes[1], (n, 1))
    p = np.full(n, _p_for_range(materials.get(G.AL6061), 60.0))
    idx, pos, box, dist, n_air = S.range_out(sw, o, d, p, np.random.default_rng(2), step_mm=2.0)
    assert len(idx) + n_air == n and n_air <= 0.01 * n
    assert np.all(s.locate(pos) == box)
    assert (sw.box_role[box] == "plate").mean() > 0.9
    assert np.all(sw.box_row[box][sw.box_role[box] == "plate"] >= s.rows - 2)   # rows count up from -v


@pytest.mark.parametrize("tilt,yaw", [(90, 0), (30, 25)])
def test_range_out_finishes_for_grazing_slow_muons(tilt, yaw):
    """The step cap (the box diagonal over the step, + 50) holds for the longest paths: slow muons started at one end
    of the stack, skimming along its length through an air gap, so they graze the counter and plate faces and scatter
    in them. range_out counts a track still inside the box at the cap as unfinished; every track must range out or
    leave the box before it."""
    s = T.toy(G.Pose(centre=(-3904.0, 0.0, 22400.0), tilt_deg=tilt, yaw_deg=yaw))
    sw = S.StopperWorld(s)
    rng = np.random.default_rng(6)
    n = 2000
    w_gap = -0.5 * s.thickness + T.COUNTER_T + 0.5 * T.GAP_T            # middle of the upstream air gap
    xl = np.column_stack([np.full(n, -0.5 * s.length + 1.0), rng.uniform(-0.45, 0.45, n) * s.height,
                          np.full(n, w_gap)])
    dl = np.column_stack([np.ones(n), rng.normal(0, 0.02, n), rng.normal(0, 0.02, n)])
    dl /= np.linalg.norm(dl, axis=1)[:, None]
    p = np.exp(rng.uniform(np.log(40.0), np.log(400.0), n))           # ranges from millimetres to beyond the stack
    counts = {}
    idx, pos, box, dist, n_air = S.range_out(sw, s.to_global(xl), dl @ s.axes, p, rng, step_mm=S.STEP_MM,
                                             counts=counts)
    lo, hi = s.global_bbox(1.0)
    assert counts["unfinished"] == 0
    assert len(idx) + n_air > 0.1 * n                                  # the slow ones range out in the layers
    assert np.all(dist <= (np.ceil(np.linalg.norm(hi - lo) / S.STEP_MM) + 50) * S.STEP_MM)


def test_range_out_drops_and_counts_unfinished_tracks(monkeypatch):
    """With the step cap cut to 3 steps, fast muons along the stack's length are still inside the box when it runs
    out: they are counted as unfinished and are not stops (no error); slow ones that range out within 3 steps still
    stop. The segments of every track come back for box_crossings."""
    s = T.toy(G.Pose(centre=(0.0, 0.0, 0.0)))
    sw = S.StopperWorld(s)
    real = S.htr.step_transport
    monkeypatch.setattr(S.htr, "step_transport", lambda *a, **kw: real(*a, **dict(kw, max_iter=3)))
    n = 40
    w_plate = T.PLATE_W
    o = s.to_global(np.tile([-0.5 * s.length + 1.0, 0.0, w_plate], (n, 1)))
    d = np.tile(s.axes[0], (n, 1))
    p = np.where(np.arange(n) < n // 2, 2000.0, _p_for_range(materials.get(G.AL6061), 2.0))
    counts = {}
    idx, pos, box, dist, n_air, segs, travelled, unf = S.range_out(sw, o, d, p, np.random.default_rng(3),
                                                                    step_mm=2.0, return_segments=True, counts=counts)
    assert counts["unfinished"] == n // 2 and unf.tolist() == [True] * (n // 2) + [False] * (n - n // 2)
    assert set(idx) == set(range(n // 2, n)) and n_air == 0
    assert len(travelled) == n and set(np.asarray(segs[0], int)) == set(range(n))


def test_range_out_with_no_tracks():
    sw = S.StopperWorld(T.toy())
    idx, pos, box, dist, n_air = S.range_out(sw, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0),
                                             np.random.default_rng(0))
    assert len(idx) == len(pos) == len(box) == len(dist) == 0 and n_air == 0


def test_stop_points_keys_charge_and_stop_time(monkeypatch):
    """S1 with the world transport stubbed: muons fall from a plane 300 mm above the stack down the plate column.
    Each stop keeps its own muon (mukey), the pdg sets the charge, and the stop time is t0 + the world flight time
    (or, without it, the path at the plane's speed) + the path below the plane at the plane's speed."""
    s = T.toy(G.Pose(centre=(0.0, 0.0, 0.0)))
    n = 400
    i = np.arange(n)
    y_plane = 0.5 * s.height + 300.0
    p0 = _p_for_range(materials.get(G.AL6061), 60.0)
    gen = pd.DataFrame({"run": 1400, "subrun": 1, "event": i // 2 + 1, "idx": i % 2,
                        "pdg": np.where(i % 3 == 0, -13, 13), "x": 0.0, "y": y_plane + 5000.0, "z": T.PLATE_W,
                        "px": 0.0, "py": -p0, "pz": 0.0, "t": 10.0 + i})
    L_world, t_world = 5000.0, np.where(i % 2 == 0, 40.0, np.nan)

    def to_plane(sub, geom, rng, world, **kw):
        assert kw.get("history")
        k = len(sub)
        to_plane.last_history = {"t_world": t_world[(sub.t.to_numpy() - 10.0).astype(int)]}
        return (sub.copy(), np.tile([0.0, y_plane, T.PLATE_W], (k, 1)), np.tile([0.0, -1.0, 0.0], (k, 1)),
                np.full(k, p0), np.full(k, L_world), np.ones(k, bool))

    monkeypatch.setattr(S.trk_steps, "to_plane", to_plane)
    monkeypatch.setattr(S.trk_steps, "plane_y", lambda geom: y_plane)
    monkeypatch.setattr(S, "straw_box", lambda geom: (np.full(3, -1e9), np.full(3, 1e9)))
    real_range_out, seen = S.range_out, {}

    def range_out(*a, **kw):                                          # the real one, keeping its path per stop
        r = real_range_out(*a, **kw)
        seen["dist"] = r[3]
        return r

    monkeypatch.setattr(S, "range_out", range_out)
    stops, counts = S.stop_points(gen, s, None, None, np.random.default_rng(4))
    assert counts["muons"] == counts["preselected"] == counts["alive"] == counts["entered"] == n
    assert len(stops) >= 0.95 * n and (S.StopperWorld(s).box_role[stops.box] == "plate").mean() > 0.9
    assert np.all((stops.pdg.to_numpy() < 0) == (stops.charge.to_numpy() > 0)) and set(stops.charge) == {-1, 1}
    mu = (stops.t0.to_numpy() - 10.0).astype(int)                     # the muon each stop came from
    np.testing.assert_array_equal(stops.mukey, mu % 2 + 1)
    np.testing.assert_array_equal(stops.pdg, np.where(mu % 3 == 0, -13, 13))
    beta = stops.p_plane.to_numpy() / np.hypot(stops.p_plane.to_numpy(), eloss.MMU)
    above = np.where(mu % 2 == 0, 40.0, L_world / (beta * S.C_MM_NS))
    tin = 300.0 - 1.0                                                 # plane -> the 1 mm-padded stack top
    np.testing.assert_allclose(stops.t.to_numpy() - stops.t0.to_numpy(),
                               above + (tin + seen["dist"]) / (beta * S.C_MM_NS), rtol=1e-9, atol=1e-6)
    np.testing.assert_array_equal(stops.pre_pad_mm, 0.0)               # every generated line goes through the box


def test_pre_pad_mm_is_each_stops_own_muons_for_its_own_stopper(monkeypatch):
    """Two stoppers 5000 mm apart in z, one shared S1: each muon's generated line passes 0-450 mm beside one of them
    in x and the stubbed world carries it onto that stopper. Each stop's pre_pad_mm is its own muon's distance from
    its own stopper, not another row's or the other stopper's."""
    sa, sb = T.toy(G.Pose(centre=(0.0, 0.0, 0.0))), T.toy(G.Pose(centre=(0.0, 0.0, 5000.0)))
    n = 400
    i = np.arange(n)
    y_plane = 0.5 * sa.height + 300.0
    p0 = _p_for_range(materials.get(G.AL6061), 60.0)
    off = 150.0 * ((i // 2) % 4)                                   # all four offsets at each stopper
    off[i % 10 == 9] = 3000.0                                       # and muons no stopper pre-selects, so the S1
    zc = np.where(i % 2 == 0, 0.0, 5000.0) + T.PLATE_W              # subset is not all the muons
    gen = pd.DataFrame({"run": 1400, "subrun": 1, "event": i // 2 + 1, "idx": i % 2, "pdg": 13,
                        "x": sa.global_bbox(0.0)[1][0] + off, "y": y_plane + 5000.0, "z": zc,
                        "px": 0.0, "py": -p0, "pz": 0.0, "t": 10.0 + i})
    far = int((off > 1000).sum())

    def to_plane(sub, geom, rng, world, **kw):
        k = len(sub)
        j = (sub.t.to_numpy() - 10.0).astype(int)
        to_plane.last_history = {"t_world": np.full(k, np.nan)}
        return (sub.copy(), np.c_[np.zeros(k), np.full(k, y_plane), zc[j]], np.tile([0.0, -1.0, 0.0], (k, 1)),
                np.full(k, p0), np.full(k, 5000.0), np.ones(k, bool))

    monkeypatch.setattr(S.trk_steps, "to_plane", to_plane)
    monkeypatch.setattr(S.trk_steps, "plane_y", lambda geom: y_plane)
    monkeypatch.setattr(S, "straw_box", lambda geom: (np.full(3, -1e9), np.full(3, 1e9)))
    ps = S.to_plane_states(gen, [sa, sb], None, None, np.random.default_rng(4), pad=1000.0)
    assert far and len(ps["mu"]) == n - far                         # the far muons are left out of S1
    assert ps["preselected"] == [int(((i % 2 == k) & (off < 1000)).sum()) for k in (0, 1)]
    for k, stack in enumerate((sa, sb)):
        stops, _ = S.stops_in(ps, k, stack, np.random.default_rng(5 + k))
        mu = (stops.t0.to_numpy() - 10.0).astype(int)               # the muon each stop came from
        assert len(stops) > 0.35 * n and (mu % 2 == k).all() and len(set(off[mu])) == 4 and (off[mu] < 1000).all()
        assert (stops.pre_pad_mm.to_numpy() >= off[mu]).all()
        np.testing.assert_allclose(stops.pre_pad_mm, off[mu], atol=0.11)   # line_pad: within tol above


def test_run_batch_numbers_events_from_first_event(monkeypatch):
    calls = []

    class Source:
        def generate(self, count, *, run=1400, subrun=1, first_event=1):
            calls.append((count, first_event))
            return pd.DataFrame(), None, {"live_seconds": 1.0}

    monkeypatch.setattr(S, "stop_points", lambda *a, **k: (pd.DataFrame(), {"muons": 0}))
    S.run_batch(Source(), None, None, None, None, 5, first_event=11)
    S.run_batch(Source(), None, None, None, None, 5)
    assert calls == [(5, 11), (5, 1)]


def test_at_rest_by_material_and_charge():
    rng = np.random.default_rng(3)
    n = 60_000
    mats = np.where(np.arange(n) % 2 == 0, G.AL6061, G.SCINT)
    charge = np.where(rng.random(n) < 0.56, 1, -1)
    st = pd.DataFrame({"material": mats, "charge": charge})
    out = S.at_rest(st, rng)
    plus = charge > 0
    assert np.all(out.e_pdg.to_numpy()[plus] == -11) and np.all(out.cap_Z.to_numpy()[plus] == 0)
    al_minus = (~plus) & (mats == G.AL6061)
    f = (out.e_pdg.to_numpy()[al_minus] == 11).mean()
    lc, ld = mustop.capture_rate(13, 27), mustop.bound_decay_rate(13, 27)
    assert abs(f - float(ld / (lc + ld))) < 0.02                  # Al6061: 98 % Al by mass
    c_minus = (~plus) & (mats == G.SCINT)
    assert (out.e_pdg.to_numpy()[c_minus] == 11).mean() > 0.9
    assert set(np.unique(out.cap_Z.to_numpy()[c_minus])) <= {1, 6}
    e = out.e_pdg.to_numpy() != 0
    assert np.all(out.e_T.to_numpy()[e] > 0) and np.all(out.e_T.to_numpy()[e] < 60)
    np.testing.assert_allclose(np.linalg.norm(out[["ex", "ey", "ez"]].to_numpy()[e], axis=1), 1, rtol=1e-9)


def test_preselect_and_ray_box():
    s = T.toy(G.Pose(centre=(-3904.0, 0.0, 22400.0)))
    c = np.array(s.pose.centre)
    mu = pd.DataFrame({"x": [c[0], c[0] + 8000.0, c[0]], "y": [5000.0, 5000.0, 5000.0], "z": [c[2], c[2], c[2]],
                       "px": [0.0, 0.0, 0.0], "py": [-1000.0, -1000.0, 1000.0], "pz": [0.0, 0.0, 0.0]})
    np.testing.assert_array_equal(S.preselect(mu, s, pad=100.0), [True, False, False])
    t0, t1 = S.ray_box(np.array([[0.0, 5.0, 0.0]]), np.array([[0.0, -1.0, 0.0]]), np.array([-1.0, -1, -1]),
                       np.array([1.0, 1, 1]))
    assert t0[0] == pytest.approx(4.0) and t1[0] == pytest.approx(6.0)


def test_line_pad_is_the_smallest_pad_preselect_keeps():
    """Vertical lines: through the box (0), 500 mm beside it in x (500), upward (inf); an oblique line crossing the
    box's top plane 300 mm beyond its edge in x (171.4); preselect at that pad keeps each and 1 mm less drops it."""
    s = T.toy(G.Pose(centre=(-3904.0, 0.0, 22400.0)))
    lo, hi = s.global_bbox(0.0)
    c = 0.5 * (lo + hi)
    u = np.array([0.6, -0.8, 0.0])                       # oblique, through (hi_x + 300, hi_y) moving +x and down
    o4 = np.array([hi[0] + 300.0, hi[1], c[2]]) - 4000.0 * u
    mu = pd.DataFrame({"x": [c[0], hi[0] + 500.0, c[0], o4[0]], "y": [5000.0, 5000.0, 5000.0, o4[1]],
                       "z": [c[2], c[2], c[2], c[2]], "px": [0.0, 0.0, 0.0, 600.0],
                       "py": [-1000.0, -1000.0, 1000.0, -800.0], "pz": [0.0, 0.0, 0.0, 0.0]})
    pad = S.line_pad(mu, s)
    assert pad[0] == 0.0 and pad[1] == pytest.approx(500.0, abs=0.1) and np.isinf(pad[2])
    # the widened box's top (y = hi + pad) meets the line at x = hi + 300 - 0.75 pad: inside when pad >= 300 / 1.75
    assert pad[3] == pytest.approx(300.0 / 1.75, abs=0.1)
    for k in (0, 1, 3):
        assert S.preselect(mu.iloc[[k]], s, pad=pad[k] + 0.2)[0]
        if pad[k] > 1.0:
            assert not S.preselect(mu.iloc[[k]], s, pad=pad[k] - 1.0)[0]


GDML = os.path.join(os.environ.get("M2FS_DATA", ""), "crv_fastsim/geometry/mu2e_extracted_v04.gdml")


@pytest.mark.skipif(not os.path.isfile(GDML), reason="needs the extracted v04 GDML ($M2FS_DATA)")
def test_s0_s2_smoke_cosmicmu():
    """The EcoMug single-muon source (--gen cosmicmu) through S0-S2: same contract as CRY, one muon per event, a positive
    live time; it refuses a zero kinetic-energy cut."""
    from trkfastsim import crossings, geometry as tg
    from trkfastsim.sim import steps as trk_steps
    geom = tg.from_gdml(GDML)
    z_face = float(crossings.panel_boxes(geom)[0][:, 2].min())
    stack = G.in_front_of(T.toy(), z_face, T.SPEC["gap_mm"], y=0.0, x=-3904.0)
    world = trk_steps.load_world(GDML, geom)
    with pytest.raises(ValueError):
        S.cosmic_source(GDML, 5, 0.0, gen="cosmicmu")
    with pytest.raises(ValueError):
        S.cosmic_source(GDML, 5, gen="nope")
    with S.cosmic_source(GDML, 5, 39.8, gen="cosmicmu") as src:
        stops, counts = S.run_batch(src, stack, geom, world, np.random.default_rng(5), 20_000)
    assert counts["muons"] == 20_000 and counts["live_seconds"] > 0
    assert counts["preselected"] >= counts["alive"] >= counts["entered"] >= counts["stopped"]
    if len(stops):
        assert set(stops.material) <= {G.AL6061, G.SCINT}
        assert set(stops.mukey) == {1}


@pytest.mark.skipif(not os.path.isfile(GDML), reason="needs the extracted v04 GDML ($M2FS_DATA)")
def test_s0_s2_smoke():
    from trkfastsim import crossings, geometry as tg
    from trkfastsim.sim import steps as trk_steps
    geom = tg.from_gdml(GDML)
    z_face = float(crossings.panel_boxes(geom)[0][:, 2].min())
    stack = G.in_front_of(T.toy(), z_face, T.SPEC["gap_mm"], y=0.0, x=-3904.0)
    world = trk_steps.load_world(GDML, geom)
    with S.cosmic_source(GDML, 5) as src:
        stops, counts = S.run_batch(src, stack, geom, world, np.random.default_rng(5), 20_000)
    assert counts["muons"] > 0 and counts["live_seconds"] > 0
    assert counts["preselected"] >= counts["alive"] >= counts["entered"] >= counts["stopped"]
    if len(stops):
        assert set(stops.material) <= {G.AL6061, G.SCINT}
        assert np.all(stack.locate(stops[["x", "y", "z"]].to_numpy()) == stops.box.to_numpy())


def test_plane_margin_widens_to_hold_the_stopper_and_refuses_one_below_the_straws():
    s = T.toy()                                             # centred at the origin, upright: |x| <= 750, |y| <= 250
    lo, hi = s.global_bbox(1.0)
    default = S.trk_steps.FOOTPRINT_MARGIN + 1000.0
    assert S.plane_margin(s, (lo - 10.0, hi + 10.0), 1000.0) == default
    far = (np.array([5000.0, lo[1] - 10.0, -100.0]), np.array([6000.0, hi[1], 100.0]))
    assert S.plane_margin(s, far, 0.0) == pytest.approx(max(S.trk_steps.FOOTPRINT_MARGIN, 5000.0 - lo[0] + 1.0))
    with pytest.raises(ValueError, match="below the straws"):
        S.plane_margin(s, (np.array([-1e4, lo[1] + 10.0, -1e4]), np.array([1e4, 1e4, 1e4])), 1000.0)


def test_the_declared_pad_is_the_default():
    """The stopper_preselect_pad approximation names the pad the code uses by default."""
    from stopperfastsim.approximations import W11
    assert S.PAD_MM == 3000.0 and f"(default {S.PAD_MM:.0f} mm, --pad)" in W11.fixed["stopper_preselect_pad"]
