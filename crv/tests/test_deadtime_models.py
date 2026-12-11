"""Analytic deadtime models (deadtime.models): every model reproduces its nominal calibration, the models move the
way their physics says, and the scores (bias, spread, Spearman, pull) are what they claim."""
import dataclasses
import math

import numpy as np
import pytest

from crvfastsim.deadtime import models as DM
from crvfastsim.design import module as M

from test_deadtime_designmc import COUNTERS, _ctx  # noqa: F401  (synthetic two-sector layout + tables)


@pytest.fixture
def counters(tmp_path):
    p = tmp_path / "crv_counters_test.txt"
    p.write_text(COUNTERS)
    return str(p)


CAL = DM.calibration_from({"A": 0.02, "B": 0.01})


def _total(cal):
    return 1.0 - math.prod(1.0 - v for v in cal["deadtime"].values())


@pytest.mark.parametrize("model", ["F", "kofN", "depth", "rate"])
def test_nominal_reproduces_calibration(counters, model):
    ctx = _ctx(counters)
    got = DM.predict(M.Design(), ctx, CAL, model)
    assert got == pytest.approx(_total(CAL), rel=1e-9)


def test_models_respond_as_their_physics_says(counters):
    """A higher k cuts the k-of-N accidentals and leaves penetrating showers and pure rate scaling alone."""
    ctx = _ctx(counters)
    k3 = M.Design(coincidence_layers=4)   # stock k is 3 here
    nom = _total(CAL)
    assert DM.predict(k3, ctx, CAL, "kofN") < 0.2 * nom
    assert DM.predict(k3, ctx, CAL, "depth") == pytest.approx(nom, rel=1e-9)
    assert DM.predict(k3, ctx, CAL, "rate") == pytest.approx(nom, rel=1e-9)
    f = DM.predict(k3, ctx, CAL, "F")
    assert DM.predict(k3, ctx, CAL, "kofN") < f < nom


def test_spearman():
    assert DM.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert DM.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert DM.spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)


def test_score_bias_spread_and_pull():
    mc = {"nominal": 0.10, "a": 0.05, "b": 0.20}
    err = {"nominal": 0.0, "a": 0.005, "b": 0.01}
    pred = {"nominal": 0.10, "a": 0.055, "b": 0.18}         # +10 % and -10 %
    s = DM.score(pred, mc, err)
    assert s["n"] == 2 and s["bias"] == pytest.approx(0.0, abs=1e-12)
    assert s["spread"] == pytest.approx(np.std([0.1, -0.1], ddof=1))
    assert s["spearman"] == pytest.approx(1.0)
    assert s["pull"] == pytest.approx(np.mean([0.05 / 0.05, -0.2 / 0.1]))


@pytest.mark.parametrize("model", ["F", "kofN", "depth", "rate"])
def test_sector_without_light_yield(counters, model):
    """A stock sector with zero light yield (run2_v09's inner cryo sectors) and zero calibrated deadtime: every model
    still predicts, and that sector contributes nothing."""
    ctx = _ctx(counters)
    ctx.sectors["B"] = dataclasses.replace(ctx.sectors["B"], yield_per_mev=0.0)
    cal = DM.calibration_from({"A": 0.02, "B": 0.0})
    got = DM.predict(M.Design(), ctx, cal, model)
    assert got == pytest.approx(0.02, rel=1e-9)
    assert DM.predict(M.Design(coincidence_layers=2), ctx, cal, model) >= 0.0


def test_score_uses_each_sides_nominal():
    """A model whose nominal is off by a constant factor (e.g. sectors combined as independent) scores as exact."""
    mc = {"nominal": 0.10, "a": 0.05, "b": 0.20}
    err = {"nominal": 0.001, "a": 0.005, "b": 0.01}
    pred = {n: 1.18 * v for n, v in mc.items()}
    s = DM.score(pred, mc, err)
    assert s["bias"] == pytest.approx(0.0, abs=1e-12) and s["spread"] == pytest.approx(0.0, abs=1e-12)
