"""Stock wrapper geometry, cuts, rejected-shower carry and event-clock contracts."""
import numpy as np
import pytest

from mu2efastsim.cosmic_cry import CosmicConfig, CosmicSource, highest_intersection, project
from mu2efastsim.cry_native import CryBatch, _Particle


def cfg():
    return CosmicConfig((0, 20, 0), (-10, -10, -10), (10, 10, 10),
                        (-100, -15, -100), (100, 15, 100), "fixture", max_shower_mev=1000)


def batch(ke=(100, 200), showers=(0, 1), pdg=(13, -13), clock=(1, 2)):
    out = np.zeros(len(ke), dtype=np.dtype(_Particle))
    out["ke"], out["shower"], out["pdg"] = ke, showers, pdg
    out["w"] = -1
    out["t"] = np.asarray(clock)[out["shower"]]
    return CryBatch(out, np.asarray(clock, float), 0)


# A target reaching below the world floor, as the extracted preset's does (target floor -5000 mm, world floor
# -3530 mm), at small scale: world y >= -15, target y >= -60, CRY plane at y = 20. Detector (x, y) start and direction
# per line: straight down (enters the world's top at y = 15); from x = -300 with slope -0.2 (below the world floor by
# x = -100, it meets no world face, then crosses the target's x = -10 face at y = -38); from x = -200 with the same
# slope (enters the world's x = -100 face at y = 0, crosses the target below the world floor at y = -18).
BELOW = CosmicConfig((0, 20, 0), (-10, -60, -10), (10, 10, 10), (-100, -15, -100), (100, 15, 100), "fixture",
                     max_shower_mev=1000)
_SLOPE = (1 / np.hypot(1, 0.2), -0.2 / np.hypot(1, 0.2))
_DOWN, _OUT, _SIDE = (0.0, (0.0, -1.0)), (-300.0, _SLOPE), (-200.0, _SLOPE)
BELOW_LINES = [(0, _DOWN), (0, _OUT), (0, _SIDE), (1, _OUT), (2, _DOWN)]     # shower 1: only the outside line


def below_batch():
    """BELOW_LINES as a host CryBatch: CRY y = detector x (m), CRY (v, w) = detector (x, y) direction, z = 0."""
    out = np.zeros(len(BELOW_LINES), dtype=np.dtype(_Particle))
    out["shower"] = [s for s, _ in BELOW_LINES]
    out["pdg"], out["ke"] = 13, 100.0
    out["y"] = [x / 1000 for _, (x, _) in BELOW_LINES]
    out["v"], out["w"] = np.array([d for _, (_, d) in BELOW_LINES]).T
    clocks = np.array([1.0, 2.0, 3.0])
    out["t"] = clocks[out["shower"]]
    return CryBatch(out, clocks, 0)


def test_five_faces_lines_and_parallel():
    pos = np.array([[0, 20, 0], [0, -20, 0], [20, 0, 0], [20, -20, 0], [0, 0, 0]])
    direction = np.array([[0, -1, 0], [0, -1, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 0]])
    hit, mask = highest_intersection(pos, direction, (-10, -10, -10), (10, 10, 10))
    assert mask.tolist() == [True, True, True, False, False]
    np.testing.assert_array_equal(hit[:3], [[0, 10, 0], [0, 10, 0], [-10, 0, 0]])


def test_map_cuts_total_energy_and_world_projection():
    b = batch((49, 50, 100), (0, 0, 1), (13, 22, -13))
    rows, sums = project(b, cfg())
    assert rows.pdg.tolist() == [22, -13]
    np.testing.assert_allclose(sums, [50, 205.658367])
    np.testing.assert_allclose(rows.y, 15)
    np.testing.assert_allclose(rows.py, -np.sqrt(rows.e**2 - np.array([0, 105.658367])**2))
    np.testing.assert_array_equal(rows.t, [0, 0])


class Source:
    def __init__(self, batches):
        self.batches = iter(batches)
    def next_showers(self, count):
        return next(self.batches)
    def close(self):
        pass


def test_overenergy_carry_through_empty_terminal_and_clock():
    b1 = batch((1200,), (0,), (13,), (1,))
    b2 = batch((100,), (1,), (22,), (2, 3))
    with CosmicSource(cfg(), raw_batch=1, source=Source([b1, b2])) as source:
        gen, sr, receipt = source.generate(2)
    assert gen.event.tolist() == [1, 2]
    assert gen.pdg.tolist() == [13, 22]
    assert sr.livetime.iloc[0] == 3
    assert receipt["overenergy_raw_showers_drawn"] == 1
    assert receipt["accumulated_particle_rows"] == 1


def test_shared_event_time_and_buffering():
    b = batch((100, 200, 100), (0, 0, 1), (13, -13, 22))
    with CosmicSource(cfg(), source=Source([b])) as source:
        first, sr1, r1 = source.generate(1)
        second, sr2, r2 = source.generate(1, first_event=2)
    assert r1["event_range"] == {"run": 1400, "subrun": 1, "first_event": 1, "last_event": 1}
    assert r2["event_range"] == {"run": 1400, "subrun": 1, "first_event": 2, "last_event": 2}
    assert first.idx.tolist() == [0, 1]
    assert first.t.iloc[0] == first.t.iloc[1]
    assert second.event.tolist() == [2]
    assert sr1.livetime.iloc[0] == sr2.livetime.iloc[0] == 1


def test_accepted_events_invariant_to_raw_batch_boundaries():
    b = batch((1200, 100, 200, 100), (0, 1, 1, 2), (13, -13, 22, 22), (1, 2, 3))
    left = batch((1200,), (0,), (13,), (1,))
    right = batch((100, 200, 100), (0, 0, 1), (-13, 22, 22), (2, 3))
    with CosmicSource(cfg(), source=Source([b])) as a, CosmicSource(cfg(), source=Source([left, right])) as s:
        ga, sa, _ = a.generate(2)
        gs, ss, _ = s.generate(2)
    import pandas as pd
    pd.testing.assert_frame_equal(ga, gs)
    pd.testing.assert_frame_equal(sa, ss)


def test_extracted_factory_rejects_unknown_gdml(tmp_path):
    path = tmp_path / "different.gdml"
    path.write_text("<gdml/>")
    with pytest.raises(ValueError, match="signature"):
        CosmicConfig.extracted(path)


def test_bad_config():
    with pytest.raises(ValueError):
        CosmicConfig((0, 0, 0), (1, 1, 1), (0, 0, 0), (-1, -1, -1), (1, 1, 1), "bad")


GDML = """<gdml><solids><box lunit="mm" name="W" x="2000" y="1000" z="4000"/>
<box lunit="mm" name="H" x="100" y="300" z="100"/></solids>
<structure><volume name="HV"><solidref ref="H"/></volume>
<volume name="WV"><solidref ref="W"/><physvol name="HallAir0x1"><volumeref ref="HV"/>
<position name="p" unit="mm" x="5" y="50" z="0"/></physvol></volume></structure>
<setup><world ref="WV"/></setup></gdml>"""


def test_world_box_of_presets(tmp_path, monkeypatch):
    import hashlib
    import mu2efastsim.cosmic_cry as CC
    path = tmp_path / "w.gdml"
    path.write_text(GDML)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    got, lo, hi = CC._world_box(path, digest, "fixture")
    assert got == digest
    np.testing.assert_array_equal(lo, [-999, -99, -1999])
    np.testing.assert_array_equal(hi, [999, 199, 1999])
    for name, sha in (("run2", "RUN2_V10_GDML_SHA256"), ("extracted", "EXTRACTED_V04_GDML_SHA256")):
        with pytest.raises(ValueError, match="signature"):
            CC.PRESETS[name](path)
        monkeypatch.setattr(CC, sha, digest)
    run2 = CosmicConfig.run2(path)
    assert run2.reference_mm == (-3904.0, 20000.0, 10171.0) and run2.max_shower_mev == 1e8
    assert run2.target_min_mm == (-10000.0, -5000.0, -5000.0) and run2.target_max_mm == (3000.0, 5000.0, 21000.0)
    assert run2.world_min_mm == (-999, -99, -1999) and run2.geometry_sha256 == digest
    ext = CosmicConfig.extracted(path)
    assert ext.max_shower_mev == 200000.0 and ext.world_max_mm == run2.world_max_mm


def test_target_below_world_floor_drops_lines_outside_the_world():
    """Lines that cross the target only below the world floor meet no world face: dropped and counted (stock
    CosmicCRY aborts), the rest of the shower kept; shower 1 is left empty and makes no event, its clock still
    counts."""
    rows, sums, outside = project(below_batch(), BELOW, outside=True)
    assert outside == 2 and rows.shower.tolist() == [0, 0, 2]
    np.testing.assert_allclose(rows[["x", "y"]].to_numpy(), [[0, 15], [-100, 0], [0, 15]], atol=1e-9)
    np.testing.assert_allclose(sums, [3 * 205.658367, 205.658367, 205.658367])
    with CosmicSource(BELOW, raw_batch=3, source=Source([below_batch()])) as source:
        gen, sr, receipt = source.generate(2)
    assert gen.event.tolist() == [1, 1, 2] and receipt["outside_world_dropped"] == 2
    assert sr.livetime.iloc[0] == 3
