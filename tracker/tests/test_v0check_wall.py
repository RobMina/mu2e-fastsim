"""T-V0 wall allowance (v0check.end_check): a secondary's step point in the straw wall band passes and is counted, a
primary-muon point there fails, and any point beyond the wall's outer radius or the half length fails. Synthetic
distances in float32 and float64; the radii are the extracted straw's (inner 2.5085 mm, wall + 15 um)."""
import numpy as np
import pandas as pd
import pytest

from trkfastsim.validation import v0check as V

R, WALL = 2.5085, 2.5235
HALF = 400.0


@pytest.fixture(params=[np.float32, np.float64], ids=["float32", "float64"])
def dt(request):
    return request.param


def check(r, z, prim, dt):
    r, z = np.asarray(r, dt), np.asarray(z, dt)
    return V.end_check(r, z, np.full(len(r), HALF, dt), R, WALL, np.asarray(prim, bool))


def test_inside_gas_passes(dt):
    out = check([0.1, 1.0, R, R + 0.0005], [0.0, 10.0, HALF - 1.0, HALF], [True, False, True, False], dt)
    assert out["ok"] and out["wall_band_steps"] == 0 and out["beyond_wall_steps"] == 0
    assert out["frac_r_gt_radius_plus_1um"] == 0.0


def test_secondary_in_wall_band_passes_and_is_counted(dt):
    # three exit points on the wall's outer surface and one 1.2 um past the inner radius, all secondaries
    out = check([1.0, R + 0.0012, WALL, WALL, WALL + 0.0005], [0.0] * 5, [True, False, False, False, False], dt)
    assert out["ok"]
    assert out["wall_band_steps"] == 4 and out["wall_band_primary_muon_steps"] == 0
    assert out["beyond_wall_steps"] == 0
    assert out["frac_r_gt_radius_plus_1um"] == pytest.approx(4 / 5)


def test_primary_muon_in_wall_band_fails(dt):
    out = check([1.0, R + 0.005], [0.0, 0.0], [False, True], dt)
    assert not out["ok"] and out["wall_band_primary_muon_steps"] == 1


def test_beyond_wall_fails_for_any_particle(dt):
    out = check([1.0, WALL + 0.002], [0.0, 0.0], [False, False], dt)
    assert not out["ok"] and out["beyond_wall_steps"] == 1 and out["wall_band_steps"] == 0


def test_beyond_half_length_fails(dt):
    out = check([1.0, 1.0], [0.0, HALF + 0.002], [False, False], dt)
    assert not out["ok"] and out["frac_beyond_halflen_plus_1um"] == pytest.approx(0.5)


def test_float32_and_float64_agree():
    rng = np.random.default_rng(7)
    r = np.concatenate([rng.uniform(0, R, 1000), [R + 0.0012, WALL, WALL + 0.0005]])
    z = rng.uniform(0, HALF - 1.0, len(r))
    prim = np.zeros(len(r), bool)
    prim[:10] = True
    a = check(r, z, prim, np.float32)
    b = check(r, z, prim, np.float64)
    for k in ("ok", "wall_band_steps", "wall_band_primary_muon_steps", "beyond_wall_steps"):
        assert a[k] == b[k]
    assert a["r_max_mm"] == pytest.approx(b["r_max_mm"], abs=1e-6)


def test_strict_mask_primary_muons_and_unmatched_steps():
    # the left merge of steps with particles: NaN pdg / ismcprim where the particle row is missing
    s = pd.DataFrame({"pdg": [13.0, -13.0, 11.0, 13.0, np.nan], "ismcprim": [1.0, 1.0, 0.0, 0.0, np.nan]})
    strict, unmatched = V.strict_mask(s)
    assert strict.tolist() == [True, True, False, False, True]
    assert unmatched.tolist() == [False, False, False, False, True]


def test_unmatched_step_in_wall_band_fails(dt):
    s = pd.DataFrame({"pdg": [11.0, np.nan], "ismcprim": [0.0, np.nan]})
    strict, _ = V.strict_mask(s)
    assert check([WALL, 1.0], [0.0, 0.0], strict, dt)["ok"]          # the secondary in the wall passes
    assert not check([1.0, WALL], [0.0, 0.0], strict, dt)["ok"]      # the unmatched step there fails
