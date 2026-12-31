"""P3 step C: counter steps for a stock CRV readout (stopperfastsim.readout)."""
import numpy as np
import pandas as pd
import pytest

from mu2efastsim import eloss
from stopperfastsim import geometry as G
from stopperfastsim import readout as RO
from stopperfastsim import stops as S
from stopperfastsim import tag as TG

import _stopper_toy as T  # noqa: E402


def _decays(stack, n, rng, role="plate"):
    from hepsimkernels import mustop
    lo, hi, mat, row, lay, roles = stack.boxes()
    plates = np.flatnonzero(roles == role)
    b = plates[rng.integers(0, len(plates), n)]
    _, T_e, d = mustop.mu_plus_decay(rng, n)
    dec = pd.DataFrame({"e_pdg": np.full(n, -11), "e_T": T_e})
    dec[["x", "y", "z"]] = stack.to_global(lo[b] + rng.random((n, 3)) * (hi[b] - lo[b]))
    dec[["ex", "ey", "ez"]] = d
    return dec


@pytest.mark.parametrize("bar_width", [None, 30.0])
def test_electron_steps_sum_to_the_counter_deposits(bar_width):
    """Real S3a transport of decay positrons born in the toy's plates: per (stop, counter) the steps' energy equals
    tag.electron_counter_deposits, so the stock readout sees exactly the energy the energy-cut pulse saw."""
    pytest.importorskip("hepsimkernels.estep")
    from stopperfastsim import electrons as EL
    rng = np.random.default_rng(31)
    stack = T.toy(G.Pose(centre=(-3904.0, 0.0, 22400.0)))
    sw, ew = S.StopperWorld(stack), EL.ElectronWorld(stack)
    dec = _decays(stack, 300, rng)
    out, _, res = EL.leave_stopper(dec, ew, rng, segments=True)
    rule = TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=None, bar_width_mm=bar_width)
    dep = TG.electron_counter_deposits(sw, rule, res, out["stop"].to_numpy(), locate=ew.world.locate)
    st = RO.electron_steps(sw, rule, res, out["stop"].to_numpy(), out["pdg"].to_numpy(), locate=ew.world.locate)
    assert list(st.columns) == RO.STEP_COLS and len(st)
    nb = TG._max_bars(sw, rule)
    st["cid"] = st["box"].to_numpy() * nb + st["bar"].to_numpy()
    got = st.groupby(["stop", "cid"])["edep"].sum()
    want = dep.set_index(["stop", "cid"])["edep"]
    pd.testing.assert_series_equal(got.sort_index(), want.sort_index(), check_names=False, rtol=1e-9, atol=1e-9)
    assert set(np.unique(st["pdg"])) <= {-11, 11}
    assert (st["t1"] >= st["t0"]).all() and (st["t0"] >= 0).all()
    assert (st["len"] >= 0).all() and np.all(st["box"].map(lambda b: sw.box_role[b] in ("up", "down")))
    seg = st[st["len"] > 0]                                    # segments lose momentum along the step
    p0 = np.sqrt(seg.px0 ** 2 + seg.py0 ** 2 + seg.pz0 ** 2)
    assert (p0 >= seg.p1 - 1e-9).all() and (p0 > 0).all()


def test_electron_step_times_follow_the_path():
    """One track of three 10 mm segments at T = 50 MeV (beta ~ 1): start times 0, ~1/30, ~2/30 ns; the last segment
    ends at the transport's final T."""
    stack = T.toy(G.Pose(centre=(0.0, 0.0, 0.0)))
    sw = S.StopperWorld(stack)
    lo, hi, *_ = stack.boxes()
    rule = TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=None)
    up = int(np.flatnonzero(sw.box_role == "up")[0])
    c = 0.5 * (lo[up] + hi[up])
    pts = stack.to_global(np.array([c + [-15.0, 0, 0], c + [-5.0, 0, 0], c + [5.0, 0, 0], c + [15.0, 0, 0]]))
    from types import SimpleNamespace
    none = SimpleNamespace(track=np.zeros(0, np.int64), energy=np.zeros(0), position=np.zeros((0, 3)))
    res = SimpleNamespace(segments=(np.array([0, 0, 0]), pts[:3], pts[1:], np.array([50.0, 49.0, 48.0])),
                          T=np.array([47.0]), edep={up: np.array([3.0])}, deltas=none, photons=none,
                          annihilation=none)
    st = RO.electron_steps(sw, rule, res, np.array([5]), np.array([11])).sort_values("t0")
    beta = np.sqrt(50.0 * (50.0 + 2 * eloss.ME)) / (50.0 + eloss.ME)
    np.testing.assert_allclose(st["t0"].iloc[1], 10.0 / (beta * RO.C_MM_PER_NS), rtol=1e-6)
    np.testing.assert_allclose(st["edep"].sum(), 3.0)
    np.testing.assert_allclose(st["p1"].iloc[-1], np.sqrt(47.0 * (47.0 + 2 * eloss.ME)))
    assert (st["stop"] == 5).all() and (st["pdg"] == 11).all()


def test_g4_steps_keep_captures_in_counters_relative_to_the_capture(tmp_path):
    stack = T.toy(G.Pose(centre=(0.0, 0.0, 0.0)))
    sw = S.StopperWorld(stack)
    lo, hi, *_ = stack.boxes()
    rule = TG.TagRule(roles=("up", "down"), threshold_mev=0.5, veto=None, bar_width_mm=30.0)
    up = int(np.flatnonzero(sw.box_role == "up")[0])
    plate = int(np.flatnonzero(sw.box_role == "plate")[0])
    y = lo[up][1] + 45.0                                       # bar 1 of 30 mm bars
    rows = [dict(event=0, box=up, x0=0, y0=y, z0=0, x1=0, y1=y, z1=1, t0=105.0, t1=105.1, px=0, py=0, pz=5, p1=4,
                 len=1, edep=0.3, edep_q=0.2, pdg=2212),
            dict(event=1, box=up, x0=0, y0=y, z0=0, x1=0, y1=y, z1=1, t0=7.0, t1=7.1, px=0, py=0, pz=5, p1=4,
                 len=1, edep=0.9, edep_q=0.9, pdg=11)]
    p = tmp_path / "s1_steps.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    ev = pd.DataFrame({"event": [0, 1], "kind": [1, 0], "t_cap": [100.0, 5.0]})
    st = RO.g4_steps(p, sw, rule, ev)
    assert len(st) == 1 and st["stop"].iloc[0] == 0 and st["bar"].iloc[0] == 1
    np.testing.assert_allclose(st[["t0", "t1", "edep", "edep_q"]].iloc[0], [5.0, 5.1, 0.3, 0.2])
    rows[0]["box"] = plate
    pd.DataFrame(rows).to_csv(p, index=False)
    with pytest.raises(ValueError, match="outside the rule's counter boxes"):
        RO.g4_steps(p, sw, rule, ev)
