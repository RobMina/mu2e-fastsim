"""extracted_v06 (F0): the extracted CRV in the v06 world. The Offline v06 geometry includes v04 and moves only the
detector train, so the CRV (counters, bars), response, cuts and tier-1b library are v04's and only the GDML world
differs. The Offline-text tests read the public geometry files at one pinned release (skipped when unreachable, except
on CI, which lays them out first)."""
import dataclasses
import os

import numpy as np
import pytest

from crvfastsim import geometry as geo, runconfig, tier1b_assets

V04, V06 = runconfig.get("extracted_v04"), runconfig.get("extracted_v06")


def test_v06_differs_from_v04_only_in_the_world():
    assert runconfig.EXTRACTED == ("extracted_v04", "extracted_v06") and runconfig.DEFAULT == "extracted_v04"
    assert V06.gdml == "geometry/mu2e_extracted_v06.gdml"
    assert V06.geom_text == "Offline/Mu2eG4/geom/geom_common_extracted_v06.txt"
    world = {"name", "gdml", "geom_text"}
    a, b = dataclasses.asdict(V04), dataclasses.asdict(V06)
    assert {k for k in a if a[k] != b[k]} == world
    assert V06.counters == V04.counters == "Offline/Mu2eG4/geom/crv_counters_extracted_v04.txt"
    assert V06.response_preset() == V04.response_preset() and V06.pixel_id() == V04.pixel_id()


def test_is_extracted():
    assert runconfig.is_extracted(None) and runconfig.is_extracted("extracted_v06") and runconfig.is_extracted(V04)
    assert not runconfig.is_extracted("run2_v10") and not runconfig.is_extracted(runconfig.get("run1a_v01"))


def test_tier1b_default_set_serves_both_extracted_worlds():
    for name in runconfig.EXTRACTED:
        assert tier1b_assets.default_for(name) == tier1b_assets.DEFAULT == "strict_v5"
        spec = tier1b_assets.resolve(run_config=name, directory="/x")
        assert spec.name == "strict_v5" and spec.library == "/x/library.root"
    assert tier1b_assets.default_for("run2_v10") is None
    assert tier1b_assets.EXTRACTED_CONFIGS == runconfig.EXTRACTED
    from crvfastsim.analyses import tier1b as T1B   # tier1b-build keeps the extracted (not per-primary) identity
    assert not T1B.named("extracted_v04") and not T1B.named("extracted_v06") and not T1B.named(None)
    assert T1B.named("run2_v10")


def test_v1compare_groups_are_the_extracted_ones():
    from crvfastsim.validation import v1compare as V
    V.set_groups("extracted_v06")
    assert V.GROUPS == V.EXTRACTED_GROUPS
    V.set_groups(None)


def _config(path):
    try:
        return geo.read_offline_config(path, tag=geo.EXTRACTED_V06_TAG)
    except FileNotFoundError as e:
        if os.environ.get("CI"):   # CI lays the pinned tree out first (core/ci/offline_data.sh): a miss is a failure
            raise
        pytest.skip(str(e))


def test_offline_v06_keeps_every_crv_parameter_of_v04():
    """The CRV counters are unchanged between v04 and v06: every crs.* parameter of the full v06 configuration (all
    #includes expanded) equals v04's, and v06 overrides nothing outside the detector train it moves."""
    c4, c6 = _config(V04.geom_text), _config(V06.geom_text)
    crs4 = {k: v for k, v in c4.items() if k.startswith("crs.")}
    crs6 = {k: v for k, v in c6.items() if k.startswith("crs.")}
    assert len(crs4) > 100 and crs4 == crs6
    changed = {k for k in set(c4) | set(c6) if c4.get(k) != c6.get(k)}
    assert changed and all(k.split(".")[0] in ("tracker", "calorimeter", "mbs", "garage", "mu2e") for k in changed), \
        sorted(changed)
    assert {k for k in changed if k.startswith("mu2e.")} == {"mu2e.detectorSystemZ0"}


def test_offline_v06_bars_equal_v04_bars():
    """The bars CosmicRayShieldMaker builds from the v06 configuration's crs.* parameters equal v04's, bar by bar, and
    those of the counters file itself."""
    g4, g6 = (geo.from_config({k: v for k, v in _config(r.geom_text).items() if k.startswith("crs.")}) for r in (V04, V06))
    assert g4.nbars == g6.nbars == 576 and g4.sector_names == g6.sector_names
    for f in ("sector", "module", "layer", "counter", "center", "halflen", "local_to_world"):
        assert np.array_equal(getattr(g4, f), getattr(g6, f)), f
    ref = geo.from_offline_config(geo.find_counters(V04.counters, geo.EXTRACTED_V06_TAG))
    assert np.array_equal(ref.center, g6.center) and np.array_equal(ref.halflen, g6.halflen)
