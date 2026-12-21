"""W11 S1-S2 without the GDML: range-out in the stopper's pieces against the CSDA range, stops assigned to the box
that holds them, decay or capture in the stop's material, pre-selection; with $M2FS_DATA, a short S0-S2 run."""
import os

import numpy as np
import pandas as pd
import pytest

from hepsimkernels import mustop
from hepsimkernels import transport as htr
from mu2efastsim import materials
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
    o = np.tile([0.0, 0.0, -500.0 - 0.5], (n, 1))                 # on the bounding box face (1 mm pad), along +w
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


GDML = os.path.join(os.environ.get("M2FS_DATA", ""), "crv_fastsim/geometry/mu2e_extracted_v04.gdml")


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
