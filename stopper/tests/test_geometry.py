"""The stopper stack: sizes and masses from a spec (a made-up stack) and of a CRV module, the frame at any tilt and yaw, the pieces'
planes, point location, and placement in front of a plane."""
import numpy as np
import pytest

from mu2efastsim import materials
from stopperfastsim import geometry as G

import _stopper_toy as T  # noqa: E402


def test_spec_stack_sizes_and_masses():
    s = T.toy()
    lo, hi, mat, row, lay, role = s.boxes()
    assert len(mat) == T.ROWS * 3 and set(row) == set(range(T.ROWS))        # air layers are spacing only
    assert s.thickness == pytest.approx(2 * T.COUNTER_T + 2 * T.GAP_T + T.PLATE_T)
    assert s.height == pytest.approx(T.ROWS * T.HEIGHT) and s.length == pytest.approx(T.LENGTH)
    dens = {m: materials.get(m).rho for m in set(mat)}
    mass = s.material_mass_kg(dens)
    assert mass[G.AL6061] == pytest.approx(T.ROWS * T.PLATE_T * T.LENGTH * T.HEIGHT * dens[G.AL6061] * 1e-6, rel=1e-9)
    assert (role == "plate").sum() == T.ROWS and (mat == G.SCINT).sum() == 2 * T.ROWS


def test_spec_pose_and_errors(tmp_path):
    import json
    spec = dict(T.SPEC, pose={"centre": [1.0, 2.0, 3.0], "tilt_deg": 30.0})
    path = tmp_path / "s.json"
    path.write_text(json.dumps(spec))
    s = G.stack_from_spec(G.load_spec(path))
    assert s.pose.centre == (1.0, 2.0, 3.0) and s.pose.tilt_deg == 30.0 and s.name == "toy"
    assert G.stack_from_spec(spec, G.Pose()).pose.tilt_deg == 90.0       # an explicit pose wins
    with pytest.raises(ValueError):
        G.stack_from_spec({"builder": "nope"})
    with pytest.raises(ValueError):
        G.stack_from_spec(dict(T.SPEC, row_pitch=50.0))                  # rows would overlap


def test_crv_module_stack():
    s = G.stack_from_spec({"name": "m", "builder": "crv_module", "length": 1200.0, "height": 600.0})
    assert s.thickness == pytest.approx(12.7 + 4 * 19.8 + 3 * 9.525 + 3.175) and s.name == "m"
    assert [l.material for l in s.layers][:3] == [G.AL, G.SCINT, G.AL]
    mass = s.material_mass_kg({G.AL: 2.699, G.SCINT: 1.06})
    assert mass[G.AL] == pytest.approx(44.45 * 1200 * 600 * 2.699e-6, rel=1e-9)


@pytest.mark.parametrize("tilt,yaw", [(90, 0), (0, 0), (30, 0), (60, 25), (75, -40)])
def test_frame_is_orthonormal_and_right_handed(tilt, yaw):
    A = T.toy(G.Pose(tilt_deg=tilt, yaw_deg=yaw)).axes
    np.testing.assert_allclose(A @ A.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.cross(A[0], A[1]), A[2], atol=1e-12)


def test_tilt_convention():
    up = T.toy(G.Pose(tilt_deg=90)).axes
    np.testing.assert_allclose(up[2], [0, 0, 1], atol=1e-12)          # upright: layers along the beam
    np.testing.assert_allclose(up[1], [0, 1, 0], atol=1e-12)
    flat = T.toy(G.Pose(tilt_deg=0)).axes
    np.testing.assert_allclose(flat[2], [0, 1, 0], atol=1e-12)        # flat: layers horizontal


@pytest.mark.parametrize("tilt,yaw", [(90, 0), (35, 20)])
def test_pieces_planes_and_locate(tilt, yaw):
    s = T.toy(G.Pose(centre=(-3904.0, 10.0, 22000.0), tilt_deg=tilt, yaw_deg=yaw))
    lo, hi, mat, *_ = s.boxes()
    pcs = s.pieces()
    centres = s.to_global(0.5 * (lo + hi))
    for i, (m, P, glo, ghi) in enumerate(pcs):
        assert m == mat[i]
        assert np.all(P[:, :3] @ centres[i] <= P[:, 3] + 1e-9)
        assert np.all(centres[i] >= glo - 1e-9) and np.all(centres[i] <= ghi + 1e-9)
        out = s.to_global(np.array([0.5 * (lo[i] + hi[i]) + np.array([0, 0, hi[i, 2] - lo[i, 2]])]))[0]
        assert np.any(P[:, :3] @ out > P[:, 3])                        # one thickness further along w: outside
    np.testing.assert_array_equal(s.locate(centres), np.arange(len(mat)))
    gap = s.to_global(np.array([[0.0, 0.0, -0.5 * s.thickness + T.COUNTER_T + 0.5 * T.GAP_T]]))   # middle of the upstream air gap
    assert s.locate(gap)[0] == -1


@pytest.mark.parametrize("tilt", [90, 30, 0])
def test_in_front_of(tilt):
    s = G.in_front_of(T.toy(G.Pose(tilt_deg=tilt)), 22600.0, 200.0, y=0.0, x=-3904.0)
    lo, hi = s.global_bbox()
    assert hi[2] == pytest.approx(22600.0 - 200.0)
    assert s.pose.centre[0] == -3904.0 and s.pose.centre[1] == 0.0
