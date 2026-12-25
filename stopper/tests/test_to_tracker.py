"""W11 S3b: the decay electron from the stopper to the tracker envelope (ray against the envelope cylinder, air loss,
start states), and with $M2FS_DATA through the extracted tracker with no field."""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mu2efastsim import eloss
from stopperfastsim import to_tracker as TT

ENV = SimpleNamespace(axis=np.array([-3904.0, 0.0]), r=800.0, z0=10000.0, z1=13000.0)


def test_cylinder_entry_through_the_end_side_or_from_inside():
    o = np.array([[-3904.0, 0.0, 9000.0],      # on the axis, 1 m upstream, along +z: the upstream disk at 1000
                  [-3904.0, 0.0, 9000.0],      # pointing away
                  [-3904.0, 2000.0, 11000.0],  # above, straight down: the side at 1200
                  [-3904.0, 900.0, 9000.0],    # outside the radius, along +z: misses
                  [-3904.0, 100.0, 11000.0],   # inside
                  [-3904.0, 2000.0, 9000.0]])  # 45 deg down: enters the end disk? at t=1000*sqrt2 y=1000 > r -> side
    s = np.sqrt(0.5)
    u = np.array([[0, 0, 1], [0, 0, -1], [0, -1, 0], [0, 0, 1], [1, 0, 0], [0, -s, s]], float)
    d = TT.cylinder_entry(o, u, ENV.axis, ENV.r, ENV.z0, ENV.z1)
    assert d[0] == pytest.approx(1000.0) and np.isinf(d[1]) and d[2] == pytest.approx(1200.0)
    assert np.isinf(d[3]) and d[4] == 0.0
    assert d[5] == pytest.approx(1200.0 / s)                 # y = 800 at t = 1200 sqrt(2), z = 10200: on the side
    p = o[5] + u[5] * d[5]
    assert np.hypot(p[0] + 3904.0, p[1]) == pytest.approx(800.0) and ENV.z0 <= p[2] <= ENV.z1


def _decays_and_electrons():
    decays = pd.DataFrame({"run": 1400, "subrun": 1, "event": [1, 2, 3, 4], "mukey": [1, 1, 2, 1],
                           "t": [100.0, 200.0, 300.0, 400.0], "decay_dt": [1000.0, 2000.0, 500.0, 50.0]})
    el = pd.DataFrame({"stop": [0, 1, 2, 3], "pdg": [-11, 11, -11, -11], "T": [40.0, 30.0, 20.0, 0.05],
                       "x": -3904.0, "y": 0.0, "z": 9900.0, "ux": [0, 0, 0, 0.0], "uy": [0, 0, 1, 0.0],
                       "uz": [1, 1, 0, 1.0], "path": [10.0, 20.0, 5.0, 1.0],
                       "escaped": [True, True, True, True], "stopped": [False, False, False, False]})
    el.loc[1, ["escaped", "stopped"]] = [False, True]           # stopped in the stopper: not carried on
    return decays, el


def test_start_states_carry_escaped_electrons_to_the_envelope():
    decays, el = _decays_and_electrons()
    start, missed = TT.start_states(el, decays, ENV, np.random.default_rng(1), loss=lambda rng, m, p, L: 0.01 * L)
    # electron 0: along +z, 100 mm of air (loss 1 MeV); 1 stopped; 2 goes up and misses; 3 drops below T_MIN in air
    assert missed == 1 and list(start.stop) == [0]
    r = start.iloc[0]
    assert r.z == pytest.approx(ENV.z0, abs=1e-5) and r.T_env == pytest.approx(39.0)
    assert np.hypot(r.px, np.hypot(r.py, r.pz)) == pytest.approx(np.sqrt(39.0 * (39.0 + 2 * eloss.ME)))
    beta = np.sqrt(40.0 * (40.0 + 2 * eloss.ME)) / (40.0 + eloss.ME)
    assert r.t == pytest.approx(100.0 + 1000.0 + (10.0 + 100.0) / (beta * TT.C_MM_NS))
    assert (r.sp, r.pdg, r.event) == (TT.SP_DECAY_ELECTRON + 1, -11, 1)


def test_no_electrons():
    start, missed = TT.start_states(pd.DataFrame(), pd.DataFrame(), ENV, np.random.default_rng(0))
    assert len(start) == 0 and missed == 0


@pytest.mark.skipif(not os.environ.get("M2FS_DATA"), reason="needs $M2FS_DATA (extracted v04 GDML)")
def test_through_the_extracted_tracker_field_off():
    """40 MeV e+ along the tracker axis from upstream: straw-gas steps in many planes, energy lost on the way, the
    track leaves the envelope downstream."""
    from trkfastsim import geometry as tg
    from trkfastsim.sim import fieldsteps as fs
    from trkfastsim.sim import run as trk_run
    geom = tg.from_gdml(trk_run.default_gdml())
    env = fs.Envelope(geom)
    n = 50
    rng = np.random.default_rng(2)
    x0 = np.c_[np.full(n, env.axis[0] + 400.0), np.full(n, env.axis[1]), np.full(n, env.z0 - 100.0)]
    el = pd.DataFrame({"stop": np.arange(n), "pdg": -11, "T": 40.0, "path": 0.0, "escaped": True, "stopped": False})
    el[["x", "y", "z"]] = x0
    el[["ux", "uy", "uz"]] = [0.0, 0.0, 1.0]
    decays = pd.DataFrame({"run": 1400, "subrun": 1, "event": np.arange(1, n + 1), "mukey": 1, "t": 0.0,
                           "decay_dt": 0.0})
    start, missed = TT.start_states(el, decays, env, rng)
    steps, final = TT.through_tracker(start, geom, rng, env)
    assert missed == 0 and len(start) == n and len(final) == n
    assert steps.groupby(["event"]).size().median() > 20
    pf = np.sqrt(final.px ** 2 + final.py ** 2 + final.pz ** 2)
    assert np.all(pf < start.pz.to_numpy() + 1e-9) and np.median(pf) > 30.0
    assert (final.status == 0).mean() > 0.9 and np.all(final.stop.to_numpy() == start.stop.to_numpy())
