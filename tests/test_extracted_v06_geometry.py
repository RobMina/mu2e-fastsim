"""F0, extracted v04 -> v06 across the tracker and CRV packages: the tracker's pinned DetectorSystem origins equal the
ones the Offline geometry files define (read at one pinned Offline release, every #include expanded; skipped when the
public files cannot be found or fetched), v06 moves the tracker with the DetectorSystem, and both fast chains name the
same GDML exports and Offline geometry files for each extracted geometry."""
import os

import numpy as np
import pytest

from crvfastsim import geometry as geo, runconfig
from trkfastsim import geometry as G


def _config(path):
    try:
        return geo.read_offline_config(path, tag=geo.EXTRACTED_V06_TAG)
    except FileNotFoundError as e:
        if os.environ.get("CI"):   # CI lays the pinned tree out first (core/ci/offline_data.sh): a miss is a failure
            raise
        pytest.skip(str(e))


@pytest.mark.parametrize("name", ["extracted_v04", "extracted_v06"])
def test_pinned_origin_equals_the_offline_geometry(name):
    g = G.select(name)
    assert np.array_equal(G.detector_origin(_config(g.geom_text)), g.origin_array)


def test_v06_moves_the_tracker_with_the_detector_system():
    c4, c6 = _config(G.select("extracted_v04").geom_text), _config(G.select("extracted_v06").geom_text)
    assert c4["mu2e.detectorSystemZ0"] - c6["mu2e.detectorSystemZ0"] == 1236.0
    assert c6["tracker.z0"] == c6["mu2e.detectorSystemZ0"] == 22935.0   # the tracker centre at the detector origin
    assert c4["mu2e.solenoidOffset"] == c6["mu2e.solenoidOffset"] == 3904.0


@pytest.mark.parametrize("name", runconfig.EXTRACTED)
def test_tracker_and_crv_name_the_same_exports(name):
    t, c = G.select(name), runconfig.get(name)
    assert os.path.basename(t.gdml) == os.path.basename(c.gdml) == f"mu2e_{name}.gdml"
    assert t.geom_text == c.geom_text
    assert sorted(G.GEOMETRIES) == sorted(runconfig.EXTRACTED)
