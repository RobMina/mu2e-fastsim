"""run2_v09_mdc2025bj: crv_counters_v09 as SimJob MDC2025bj digitises it (Offline v13_52_00, Production
JobConfig/common/MDC2020.fcl with CRVResponse / CRVReco epilog_MDC2020_v01), and the deadtime chain's default."""
import dataclasses
import inspect
import json

import pytest

from crvfastsim import runconfig
from crvfastsim.deadtime import fastmc, models

SECTORS = ["R1", "R2", "R3", "R4", "R5", "R6", "L1", "L2", "L3", "T1", "T2", "T3", "T4", "T5", "E1", "E2", "U",
           "D1", "D2", "D3", "D4", "C1", "C2", "C3", "C4"]
# CRVResponse/fcl/epilog_MDC2020_v01.fcl (Offline v13_52_00): lookupTableFileNames, reflectors, scintillationYields
TABLES = ["4550_0", "4550_0", "1045_1", "3040_0", "4550_0", "3200_0", "4550_0", "4550_0", "3200_0", "6000_1", "6000_1",
          "6000_0", "6000_0", "6000_0", "5000_1", "5000_1", "6900_1", "5700_0", "2370_1", "2370_1", "5700_0", "900_1",
          "900_1", "2100_1", "1550_1"]
REFLECTORS = [0, 0, -1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, -1, -1, 1, 0, 1, -1, 0, 1, -1, -1, -1]
YIELDS = [28610, 28610, 30482, 28610, 28610, 28610, 28610, 28610, 28610, 30482, 30482, 39794, 39794, 30482, 23841,
          23841, 23841, 28610, 28610, 28610, 28610, 0, 0, 28610, 28610]
# CRVReco/fcl/epilog_MDC2020_v01.fcl sectorConfig, in sector order: PEthreshold, maxTimeDifferenceAdjacentPulses,
# maxTimeDifference, minSlope, maxSlope, maxSlopeDifference, coincidenceLayers, minClusterPEs,
# initialClusterMaxDistance, finalClusterMaxDistance
CUTS = [(12, 10, 10, -2, 5, 3, 3, 200, 250, 0), *[(8, 10, 10, -6, 6, 3, 3, 0, 250, 0)] * 5,
        (12, 10, 10, -5, 3, 3, 3, 100, 250, 0), (8, 10, 10, -6, 6, 3, 3, 0, 250, 0), (8, 10, 10, -6, 6, 3, 3, 0, 250, 0),
        (15, 10, 20, -5, 2, 3, 4, 60, 250, 0), (15, 10, 20, -5, 2, 3, 3, 60, 250, 0), (8, 20, 20, -4, 3, 3, 3, 0, 250, 0),
        (8, 20, 20, -6, 6, 3, 3, 0, 250, 0), (8, 20, 20, -6, 6, 3, 3, 0, 250, 0), (20, 10, 20, 0, 3, 3, 4, 200, 100, 0),
        (20, 10, 20, 0, 3, 3, 4, 200, 100, 0), (8, 10, 30, -2, 0.01, 3, 4, 60, 100, 0),
        *[(8, 10, 20, -6, 6, 3, 4, 0, 150, 0)] * 4, *[(8, 10, 10, -6, 6, 3, 3, 0, 150, 0)] * 4]


def test_sectors_yields_and_scale_are_the_epilog():
    rc = runconfig.get("run2_v09_mdc2025bj")
    assert list(rc.sectors) == SECTORS
    for n, t, r, y in zip(SECTORS, TABLES, REFLECTORS, YIELDS):
        s = rc.sectors[n]
        assert (s.table, s.reflector, s.yield_per_mev) == (t, r, y), n
    assert rc.photon_yield_scale == 0.84
    assert rc.counters == runconfig.get("run2_v09").counters


def test_cuts_are_the_epilog():
    rc = runconfig.get("run2_v09_mdc2025bj")
    assert list(rc.cuts) == SECTORS and len(CUTS) == len(SECTORS)
    for n, want in zip(SECTORS, CUTS):
        assert tuple(float(x) for x in dataclasses.astuple(rc.cuts[n])) == tuple(float(x) for x in want), n


def test_offline_model_and_deadtime_default():
    rc = runconfig.get("run2_v09_mdc2025bj")
    assert rc.offline_model == "v13_52_00" and rc.pixel_id() == "truncate"
    assert rc.window == runconfig.get("run2_v09").window
    assert runconfig.get("run2_v09").offline_model == "v13_41_00"          # the MDC2020 reference stays as it was
    assert inspect.signature(fastmc.setup).parameters["rc_name"].default == "run2_v09_mdc2025bj"
    assert fastmc._parser().get_default("rc") == "run2_v09_mdc2025bj"


def test_models_take_the_reports_run_configuration(tmp_path):
    """models.py scores against the configuration the fastmc reports were made with and refuses a mismatch."""
    rep = tmp_path / "nominal.json"
    rep.write_text(json.dumps({"rc": "run2_v09_mdc2025bj"}))
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps({"nominal": {"report": str(rep)}}))
    with pytest.raises(SystemExit, match="differ"):
        models.main(["--runs", str(runs), "--out", str(tmp_path / "out.json"), "--rc", "run2_v09"])
    old = tmp_path / "old.json"
    old.write_text(json.dumps({}))                                     # a report from before the field: run2_v09
    runs.write_text(json.dumps({"nominal": {"report": str(rep)}, "d1": {"report": str(old)}}))
    with pytest.raises(SystemExit, match="differ"):
        models.main(["--runs", str(runs), "--out", str(tmp_path / "out.json")])
