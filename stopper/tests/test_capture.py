"""W11 capture response (stopperfastsim.capture): Geant4 inputs in the stack frame, the windowed counter pulse per
capture, the library and its held-out test, and the capture pulses added to `pulses` rows."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from stopperfastsim import capture as CP
from stopperfastsim import geometry as G
from stopperfastsim import stops as S
from stopperfastsim import tag as TG

RULE = TG.TagRule(roles=("bar1", "bar2", "bar3", "bar4"), threshold_mev=1.0, window_ns=20.0, bar_width_mm=50.0)


def _module(tilt=90.0):
    return G.crv_module(1000.0, 400.0, pose=G.Pose(centre=(100.0, -3000.0, 50.0), tilt_deg=tilt))


def _layer(stack, role):
    return next(j for j, l in enumerate(stack.layers) if l.role == role)


def _stops(stack, n=200, seed=3):
    """Tagged mu- stops spread over the stack's material layers (global positions), as tagged stops carry them."""
    rng = np.random.default_rng(seed)
    lo, hi, mat, _, lay, _ = stack.boxes()
    b = rng.integers(0, len(lo), n)
    xl = lo[b] + rng.random((n, 3)) * (hi[b] - lo[b])
    x = stack.to_global(xl)
    return pd.DataFrame({"x": x[:, 0], "y": x[:, 1], "z": x[:, 2], "layer": lay[b], "material": mat[b],
                         "charge": np.where(rng.random(n) < 0.8, -1, 1), "tagged": rng.random(n) < 0.9})


def test_geometry_is_the_stack_in_its_own_frame_with_the_counters_scored():
    s = _module()
    lines = CP.geometry_text(s, RULE).splitlines()
    boxes = [l.split() for l in lines if l.startswith("box ")]
    lo, hi, mat, _, _, role = s.boxes()
    assert len(boxes) == len(lo)
    for b, a, z, m, r in zip(boxes, lo, hi, mat, role):
        assert b[1] == m
        np.testing.assert_allclose([float(v) for v in b[2:5]], 0.5 * (a + z), atol=1e-6)
        np.testing.assert_allclose([float(v) for v in b[5:8]], 0.5 * (z - a), atol=1e-6)
        assert int(b[8]) == int(r in RULE.roles)
    world = [l.split() for l in lines if l.startswith("world ")]
    assert len(world) == 1 and world[0][1] == "G4_AIR"
    half = np.array([float(v) for v in world[0][2:5]])
    assert np.all(half >= np.maximum(np.abs(lo), np.abs(hi)).max(0))
    assert any(l.startswith("birks G4_POLYSTYRENE ") for l in lines)


def test_primaries_are_the_stops_in_the_stack_frame():
    s = _module()
    st = _stops(s)
    gun = CP.draw_gun(st, {"G4_Al": 30, "G4_POLYSTYRENE": 20}, np.random.default_rng(1))
    assert len(gun) == 50 and set(gun["material"]) == {"G4_Al", "G4_POLYSTYRENE"}
    src = st.loc[gun["src_row"]]
    assert (src["charge"].to_numpy() < 0).all() and src["tagged"].to_numpy().all()
    rows = [l.split() for l in CP.primaries_text(s, gun).splitlines()]
    assert all(r[0] == "13" and r[-1] == "0" for r in rows)
    xl = np.array([[float(v) for v in r[1:4]] for r in rows])
    np.testing.assert_allclose(s.to_global(xl), gun[["x", "y", "z"]].to_numpy(), atol=1e-5)
    assert (s.locate(gun[["x", "y", "z"]].to_numpy()) >= 0).all()


def test_gun_rows_are_positions_whatever_the_index():
    s = _module()
    st = _stops(s)
    shuffled = st.set_index(np.arange(len(st))[::-1] + 1000)
    a = CP.draw_gun(st, {"G4_Al": 20}, np.random.default_rng(4))
    b = CP.draw_gun(shuffled, {"G4_Al": 20}, np.random.default_rng(4))
    assert a["src_row"].tolist() == b["src_row"].tolist() and a["src_row"].max() < len(st)
    np.testing.assert_allclose(b[["x", "y", "z"]].to_numpy(), st.iloc[b["src_row"]][["x", "y", "z"]].to_numpy())


def test_gun_needs_stops_of_each_material():
    s = _module()
    with pytest.raises(ValueError, match="no tagged mu- stops in G4_Fe"):
        CP.draw_gun(_stops(s), {"G4_Fe": 5}, np.random.default_rng(1))


def test_first_crossing_is_the_threshold_crossing_in_a_sliding_window():
    t = np.array([0.0, 5.0, 30.0, 45.0])
    assert CP._first_crossing(t, np.array([0.6, 0.6, 0.1, 0.1]), 1.0, 20.0) == (5.0, pytest.approx(1.2))
    tp, s = CP._first_crossing(t, np.array([0.6, 0.1, 0.6, 0.6]), 1.0, 20.0)
    assert tp == 45.0 and s == pytest.approx(1.2)
    assert CP._first_crossing(np.array([3.0]), np.array([1.5]), 1.0, 20.0) == (3.0, pytest.approx(1.5))
    tp, s = CP._first_crossing(t, np.array([0.6, 0.1, 0.6, 0.1]), 1.0, 20.0)
    assert np.isnan(tp) and s == pytest.approx(0.7)


def _g4(stack):
    """Fake g4mucap output: event 0 a capture with 0.6 + 0.6 MeV in one bar within 20 ns (the counter reaches the
    threshold 10 ns after the capture), event 1 a capture with 0.6 MeV in each of two neighbouring bars (no pulse), event 2 a decay (its
    deposits are ignored), event 3 a capture with 0.6 MeV twice 50 ns apart (no pulse), event 4 a capture with 2 MeV
    at the stop, before the capture (the cascade's: not counted), and 0.3 MeV after it (no pulse)."""
    sw = S.StopperWorld(stack)
    b1 = int(np.flatnonzero(sw.box_role == "bar1")[0])
    ab = int(np.flatnonzero(sw.box_role == "absorber")[0])
    lay = sw.box_layer
    ev = pd.DataFrame({"event": [0, 1, 2, 3, 4], "kind": [1, 1, 0, 1, 1], "t_cap": [500.0, 100.0, 50.0, 10.0, 800.0],
                       "src_row": [7, 8, 9, 10, 11], "layer": [lay[ab], lay[ab], lay[ab], lay[b1], lay[ab]],
                       "material": ["G4_Al", "G4_Al", "G4_Al", "G4_POLYSTYRENE", "G4_Al"]})
    dep = pd.DataFrame({"event": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], "box": b1,
                        "y": [10.0, 20.0, 10.0, 60.0, 10.0, 20.0, 10.0, 12.0, 10.0, 10.0],
                        "t": [503.0, 510.0, 101.0, 102.0, 51.0, 52.0, 11.0, 61.0, 0.1, 801.0],
                        "edep": [0.6, 0.6, 0.6, 0.6, 5.0, 5.0, 0.6, 0.6, 2.0, 0.3],
                        "edep_q": [0.4, 0.4, 0.6, 0.6, 5.0, 5.0, 0.6, 0.6, 2.0, 0.3], "pdg": 2212})
    return sw, ev, dep


def test_capture_pulses_per_counter_in_the_window():
    sw, ev, dep = _g4(_module())
    c = CP.capture_pulses(ev, dep, sw, RULE).set_index("event")
    assert sorted(c.index) == [0, 1, 3, 4]
    assert c["pulse"].to_dict() == {0: True, 1: False, 3: False, 4: False}
    assert c.loc[4, "pulse_edep"] == pytest.approx(0.3)
    assert c.loc[0, "offset_ns"] == pytest.approx(10.0) and np.isnan(c.loc[1, "offset_ns"])
    assert c.loc[0, "pulse_edep"] == pytest.approx(1.2) and c.loc[1, "pulse_edep"] == pytest.approx(0.6)
    q = CP.capture_pulses(ev, dep, sw, RULE, energy="edep_q").set_index("event")
    assert not q.loc[0, "pulse"]                       # quenched: 0.8 MeV


def test_library_counts_save_load_and_heldout(tmp_path):
    sw, ev, dep = _g4(_module())
    c = CP.capture_pulses(ev, dep, sw, RULE)
    n_layers = len(sw.stack.layers)
    lib = CP.build_library(c, n_layers, meta=dict(note="toy"))
    ab = int(ev.loc[0, "layer"])
    assert lib["n_capture"][ab] == 3 and lib["n_pulse"][ab] == 1 and lib["n_capture"].sum() == 4
    np.testing.assert_allclose(lib["offsets_ns"], [10.0])
    assert lib["offset_layer"].tolist() == [ab] and lib["offset_edep"] == pytest.approx([1.2])
    with pytest.raises(ValueError, match="ends in .npz"):
        CP.save(lib, tmp_path / "lib")
    with pytest.raises(ValueError, match="not before the capture"):
        CP.build_library(c.assign(offset_ns=np.where(c["pulse"], -5.0, np.nan)), n_layers)
    sha = CP.save(lib, tmp_path / "lib.npz")
    back = CP.load(tmp_path / "lib.npz")
    assert len(sha) == 64 and back["meta"] == {"note": "toy"}
    np.testing.assert_array_equal(back["n_pulse"], lib["n_pulse"])
    p = CP.p_pulse(back)
    assert p[ab] == pytest.approx(1 / 3) and np.isnan(p[_layer(sw.stack, "sheet")])
    big = pd.DataFrame({"layer": ab, "pulse": np.r_[np.ones(50, bool), np.zeros(50, bool)], "offset_ns": 1.0,
                        "pulse_edep": 1.5})
    same = CP.heldout_test(CP.build_library(big, n_layers), big)
    assert same["ndf"] == 1 and same["rows"][0]["z"] == 0.0
    other = big.assign(pulse=np.r_[np.ones(90, bool), np.zeros(10, bool)])
    diff = CP.heldout_test(CP.build_library(big, n_layers), other)
    assert diff["rows"][0]["z"] < -5
    assert CP.heldout_test(CP.build_library(big, n_layers), other.iloc[:10], min_n=20)["ndf"] == 0
    with pytest.raises(ValueError, match="min_n"):
        CP.heldout_test(CP.build_library(big, n_layers), big, min_n=0)


def _rows(stops, n=4000, seed=5):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, len(stops), n)
    charge = stops["charge"].to_numpy()[src]
    cap = (charge < 0) & (rng.random(n) < 0.6)
    pulse = ~cap & (rng.random(n) < 0.85)
    t = rng.uniform(0, 10, n)
    dt = rng.exponential(870.0, n)
    t_tag = t + rng.uniform(0, 1, n)
    return pd.DataFrame({"src_row": src, "material": stops["material"].to_numpy()[src], "charge": charge,
                         "e_pdg": np.where(cap, 0, 11), "pulse": pulse, "pulse_edep": np.where(pulse, 2.0, 0.0),
                         "t": t, "decay_dt": dt, "tagged": True, "t_tag": t_tag,
                         "pulse_delay_ns": np.where(pulse, t + dt - t_tag, np.nan)})


def _lib(stack, p_al):
    """P(pulse) p_al in Al layers, 0.1 in the others; offsets 2 or 4 ns (deposit 1.5 MeV) in Al layers, 7 ns (deposit
    3 MeV) in the others."""
    n = len(stack.layers)
    nc = np.full(n, 1000)
    al = np.array([l.material == "G4_Al" for l in stack.layers])
    k = np.where(al, int(1000 * p_al), 100)
    lay = np.concatenate([[j, j] if al[j] else [j] for j in range(n)])
    off = np.concatenate([[2.0, 4.0] if al[j] else [7.0] for j in range(n)])
    return dict(version=CP.LIB_VERSION, n_capture=nc, n_pulse=k, offsets_ns=off, offset_layer=lay,
                offset_edep=np.where(al[lay], 1.5, 3.0), meta={})


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_apply_adds_capture_pulses_only_to_captures(dtype):
    s = _module()
    st = _stops(s)
    rows = _rows(st)
    out = CP.apply(rows, st, _lib(s, 1.0), np.random.default_rng(2), dtype=dtype)
    cap = (rows["charge"] < 0).to_numpy() & (rows["e_pdg"] == 0).to_numpy()
    pd.testing.assert_frame_equal(out.loc[~cap, rows.columns].reset_index(drop=True),
                                  rows.loc[~cap].reset_index(drop=True))
    lay = st["layer"].to_numpy()[rows["src_row"].to_numpy()]
    al = np.array([s.layers[j].material == "G4_Al" for j in lay])
    assert out.loc[cap & al, "capture_pulse"].all()                  # P = 1 in Al
    frac = out.loc[cap & ~al, "capture_pulse"].mean()                 # P = 0.1 in the bars
    assert abs(frac - 0.1) < 4 * np.sqrt(0.1 * 0.9 / (cap & ~al).sum())
    k = out["capture_pulse"].to_numpy()
    off = (out["pulse_delay_ns"] - (out["t"] + out["decay_dt"] - out["t_tag"])).round(9)
    assert set(off[k & cap & al]) == {2.0, 4.0} and set(off[k & cap & ~al]) == {7.0}   # offsets drawn per layer
    assert set(out.loc[k & al, "pulse_edep"]) == {1.5} and set(out.loc[k & ~al, "pulse_edep"]) == {3.0}
    assert out.loc[k, "pulse"].all()


def test_apply_float32_and_float64_agree_in_distribution():
    s = _module()
    st = _stops(s, n=400)
    rows = _rows(st, n=40000)
    lib = _lib(s, 0.3)
    f = {d: CP.apply(rows, st, lib, np.random.default_rng(7), dtype=d)["capture_pulse"].to_numpy() for d in
         ("float64", "float32")}
    n = len(rows)
    a, b = f["float64"].mean(), f["float32"].mean()
    assert abs(a - b) < 2 * np.sqrt(a * (1 - a) / n + b * (1 - b) / n) * 2.5


def test_apply_refuses_rescored_rows_and_other_stops():
    s = _module()
    st = _stops(s)
    rows = _rows(st)
    once = CP.apply(rows, st, _lib(s, 0.5), np.random.default_rng(1))
    with pytest.raises(ValueError, match="already have capture pulses"):
        CP.apply(once, st, _lib(s, 0.5), np.random.default_rng(1))
    other = st.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="material differs"):
        CP.apply(rows, other, _lib(s, 0.5), np.random.default_rng(1))
    with pytest.raises(ValueError, match="outside the stops"):
        CP.apply(rows, st.iloc[:5], _lib(s, 0.5), np.random.default_rng(1))


def test_apply_refuses_a_library_without_the_stops_layer():
    s = _module()
    st = _stops(s)
    lib = _lib(s, 0.5)
    al = int(st.loc[(st["charge"] < 0) & (st["material"] == "G4_Al"), "layer"].iloc[0])
    lib["n_capture"][al] = 0
    rows = _rows(st)
    with pytest.raises(ValueError, match="no captures in layers"):
        CP.apply(rows, st, lib, np.random.default_rng(1))


def test_read_g4_joins_the_gun_and_checks_the_event_count(tmp_path):
    s = _module()
    gun = CP.draw_gun(_stops(s), {"G4_Al": 3}, np.random.default_rng(1))
    base = str(tmp_path / "run")
    CP.write_g4_inputs(s, RULE, gun, base)
    pd.DataFrame({"event": [0, 1, 2], "kind": [1, 0, 1], "t_cap": [1.0, 2.0, 3.0], "x": 0.0, "y": 0.0, "z": 0.0,
                  "Z": 12, "A": 27, "n_n": 1, "n_gamma": 0, "n_p": 0, "n_d": 0, "n_t": 0, "n_he3": 0,
                  "n_alpha": 0}).to_csv(base + "_events.csv", index=False)
    pd.DataFrame(columns=["event", "box", "y", "t", "edep", "edep_q", "pdg"]).to_csv(base + "_deposits.csv",
                                                                                     index=False)
    json.dump({"geant4": "toy", "kinds": {"decay": 1, "capture": 2, "other": 0}}, open(base + ".json", "w"))
    ev, dep, meta = CP.read_g4(base)
    assert ev["src_row"].tolist() == gun["src_row"].tolist() and meta["geant4"] == "toy"
    pd.read_csv(base + "_events.csv").iloc[:2].to_csv(base + "_events.csv", index=False)
    with pytest.raises(ValueError, match="3 gun rows but 2"):
        CP.read_g4(base)


def test_apply_refuses_a_library_of_other_layers():
    s = _module()
    st = _stops(s)
    lib = _lib(s, 0.5)
    lib["meta"] = dict(layer_materials=[l.material for l in s.layers])
    CP.apply(_rows(st), st, lib, np.random.default_rng(1))                 # matching layers: fine
    lib["meta"] = dict(layer_materials=["G4_POLYSTYRENE" if l.material == "G4_Al" else "G4_Al" for l in s.layers])
    with pytest.raises(ValueError, match="not the stops' layers"):
        CP.apply(_rows(st), st, lib, np.random.default_rng(1))
    lib["meta"] = dict(layer_materials=[l.material for l in s.layers][:2])   # library shorter than the stack
    with pytest.raises(ValueError, match="not the stops' layers"):
        CP.apply(_rows(st), st, lib, np.random.default_rng(1))


def test_apply_untagged_capture_pulse_has_no_delay():
    s = _module()
    st = _stops(s)
    rows = _rows(st).assign(tagged=False)
    out = CP.apply(rows, st, _lib(s, 1.0), np.random.default_rng(3))
    k = out["capture_pulse"].to_numpy()
    assert k.any() and out.loc[k, "pulse_delay_ns"].isna().all()


def _run(base, stack, gun_seed=1, task=1, g4_seed=7, physics="ShieldingM", tmax=25000.0, src="abc"):
    gun = CP.draw_gun(_stops(stack), {"G4_Al": 2}, np.random.default_rng(1))
    CP.write_g4_inputs(stack, RULE, gun, base)
    json.dump(dict(seed=gun_seed, task=task), open(base + "_gun.json", "w"))
    json.dump(dict(config=dict(physics=physics, tmax_ns=tmax, seed=g4_seed)), open(base + ".json", "w"))
    open(base + ".src", "w").write(src + "\n")


def test_check_runs_refuses_runs_that_cannot_be_pooled(tmp_path):
    s = _module()
    geo = CP.geometry_text(s, RULE)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    _run(a, s)
    _run(b, s, task=2, g4_seed=8)
    assert CP.check_runs([a], [b], geo) == ("ShieldingM", 25000.0, "abc")
    with pytest.raises(ValueError, match="given twice"):
        CP.check_runs([a, b], [a], geo)
    _run(b, s)                                                            # same seeds as a
    with pytest.raises(ValueError, match="identical events"):
        CP.check_runs([a], [b], geo)
    for kw in (dict(physics="FTFP_BERT"), dict(tmax=1000.0), dict(src="def")):
        _run(b, s, task=2, g4_seed=8, **kw)
        with pytest.raises(ValueError, match="differ"):
            CP.check_runs([a], [b], geo)
    _run(b, s, task=2, g4_seed=8)
    os.remove(b + ".src")                                                  # unhashed run (stale-binary risk)
    with pytest.raises(ValueError, match="source hash"):
        CP.check_runs([a], [b], geo)
    _run(b, s, task=2, g4_seed=8)
    json.dump(dict(config=dict(seed=8)), open(b + ".json", "w"))          # no physics / tmax_ns recorded
    with pytest.raises(ValueError, match="no Geant4 physics"):
        CP.check_runs([a], [b], geo)
    _run(b, s, task=2, g4_seed=8)
    open(b + ".geo", "a").write("birks G4_Al 0.1\n")
    with pytest.raises(ValueError, match="not the geometry"):
        CP.check_runs([a], [b], geo)
