"""beamfastsim.ptgt_point: the design cache key, cache reuse, the point's metrics and the chain arguments (no JAX run)."""
import argparse
import json

import numpy as np
import pytest

from beamfastsim import ptgt_point as PP
from beamfastsim import stage

ROD = (160.0, 3.1495, 3.1495, 3.1495)


def _key(**kw):
    a = dict(rod=ROD, pot=1000, seed=1, dtype="float64", bank_hash="b" * 64, slab_hash="s" * 64, map_sha="m" * 64)
    a.update(kw)
    return PP.design_key(**a)


def test_design_key_is_stable_and_sees_every_input():
    k = _key()
    assert k == _key() and k == _key(rod=(160.0000001, 3.1495, 3.1495, 3.1495))      # rounded to 1e-6 mm
    for change in (dict(rod=(161.0, 3.1495, 3.1495, 3.1495)), dict(pot=2000), dict(seed=2), dict(dtype="float32"),
                   dict(bank_hash="c" * 64), dict(slab_hash="t" * 64), dict(map_sha="n" * 64),
                   dict(slabs=PP.SLABS[:2])):
        assert _key(**change) != k


def _args(tmp_path, platform="cpu", pool=None):
    return argparse.Namespace(rod=list(ROD), pot=1000, seed=3, dtype="float32", platform=platform, pool=pool,
                              bank="bank.npz", slab_bank="slab.npz", ps_map="ga05/PSMap.header", cache=str(tmp_path / "c"),
                              gdml="ts.gdml", field_config="cfg.txt", offline_root="off", maps="maps", ds_geom="ds.txt",
                              ds_offline_root=None, ds_map="DSMap.header")


def test_chain_argv_carries_the_validated_ps_configuration(tmp_path):
    argv = PP.chain_argv(_args(tmp_path), tmp_path / "r.npz")
    assert argv.count("--slab") == len(PP.SLABS) and "--slab-bank" in argv
    assert argv[argv.index("--pool") + 1] == str(PP.POOL["cpu"]) and argv[argv.index("--dtype") + 1] == "float32"
    assert argv[argv.index("--rod") + 1:argv.index("--rod") + 5] == [str(v) for v in ROD]
    assert argv[argv.index("--z-plane") + 1] == str(PP.ENVELOPE["z_plane"])
    gpu = PP.chain_argv(_args(tmp_path, "gpu"), tmp_path / "r.npz")
    assert gpu[gpu.index("--pool") + 1] == str(PP.POOL["gpu"])
    ts = PP.tsdevice_argv(_args(tmp_path), "ref.npz", "o.npz")
    assert ts[ts.index("--ds-offline-root") + 1] == "off" and ts[ts.index("--seed") + 1] == str(PP.TS_SEED)
    assert "--pool" not in ts                                   # CPU: tsdevice's default pool
    assert ts[ts.index("--approx") + 1] == "ts_transport_library=transport"    # transported TS on every platform
    tsg = PP.tsdevice_argv(_args(tmp_path, platform="gpu"), "ref.npz", "o.npz")
    assert tsg[tsg.index("--pool") + 1] == str(PP.TS_POOL["gpu"])     # GPU: fixed, design-independent shapes


def _write_reference(path, pdg, pot):
    np.savez(path, pdg=np.asarray(pdg), parent_shard_event_counts=np.array([pot]))


def test_states_runs_the_chain_once_per_design(tmp_path):
    calls = []

    def chain(argv):
        calls.append(argv)
        _write_reference(argv[argv.index("--out") + 1], [13, -211], 1000)

    a = _args(tmp_path)
    ref, cached, _ = PP.states(a, "k1", chain)
    assert not cached and ref.exists() and json.loads((ref.parent / "key.json").read_text())["key"] == "k1"
    ref2, cached2, dt2 = PP.states(a, "k1", chain)
    assert cached2 and ref2 == ref and dt2 == 0.0 and len(calls) == 1
    PP.states(a, "k2", chain)
    assert len(calls) == 2 and not list((tmp_path / "c").glob(".*"))      # no temporary directory left


def test_metrics_stops_and_yields(tmp_path):
    _write_reference(tmp_path / "r.npz", [13, -211, 211, -13, 13], 1000)
    np.savez(tmp_path / "t.npz", ds_fate=np.array([1, 0, 1, 2, 1]), pdg_ds=np.array([13, -211, 211, -13, 13]))
    m = PP.metrics(tmp_path / "r.npz", tmp_path / "t.npz", cached=False, chain_s=2.0, ts_s=1.0)
    assert m["stops"] == 3 and m["stops_per_pot"] == pytest.approx(3e-3)
    assert m["stops_per_pot_err"] == pytest.approx(3 ** 0.5 / 1000) and m["mu_minus_stops_per_pot"] == pytest.approx(2e-3)
    assert m["ts_mu_minus_pi_minus_per_pot"] == pytest.approx(3e-3) and m["ts_mu_pi_per_pot"] == pytest.approx(5e-3)
    assert m["ts_entrances"] == 5 and m["cached"] == 0.0 and all(isinstance(v, float) for v in m.values())


def test_stage_map_sets():
    assert stage.map_path("DSMap") == (f"{stage.MAPS}/DSMap", "DSMap")
    assert stage.map_path("GA05/PSMap") == ("/DataFiles/BFieldMaps/GA05/PSMap", "GA05/PSMap")
    for bad in ("../x", "GA05/../PSMap", "a/b/c", "", "PS Map"):
        with pytest.raises(ValueError):
            stage.map_path(bad)


def test_metrics_carry_the_target_heat(tmp_path):
    heat = dict(peak_Gy_per_pot=2.5e-9, peak_Gy_err=1e-11, total_MeV_per_pot=850.0)
    np.savez(tmp_path / "r.npz", pdg=np.array([13, -211]), parent_shard_event_counts=np.array([1000]),
             build_meta=np.array([json.dumps(dict(heat=heat))]))
    np.savez(tmp_path / "t.npz", ds_fate=np.array([1, 0]), pdg_ds=np.array([13, -211]))
    m = PP.metrics(tmp_path / "r.npz", tmp_path / "t.npz", cached=True, chain_s=0.0, ts_s=1.0)
    assert m["peak_heat_Gy_per_pot"] == pytest.approx(2.5e-9) and m["peak_heat_Gy_per_pot_err"] == pytest.approx(1e-11)
    assert m["target_edep_MeV_per_pot"] == pytest.approx(850.0) and all(isinstance(v, float) for v in m.values())


GEOM = """int targetPS_numberOfPlates = 5;
double targetPS_supportRingLength = 8.1;
double targetPS_spacerHalfLength = 1.5;
"""
STK = (3.0, 2.5, 3.5, 70.0, 1.2, 0.8)      # r0 r1 r2 length a0 a2 (5 plates)


def _stickman_args(tmp_path, design=STK):
    g = tmp_path / "stickman.txt"
    g.write_text(GEOM)
    a = _args(tmp_path)
    a.rod, a.stickman, a.stickman_geom = None, list(design), str(g)
    return a


def test_stickman_key_argv_and_exact_length(tmp_path):
    a = _stickman_args(tmp_path)
    k = _key(rod=None, stickman=STK, geom_sha="g" * 64)
    assert k != _key() and k == _key(rod=None, stickman=STK, geom_sha="g" * 64)
    assert k != _key(rod=None, stickman=STK[:3] + (71.0,) + STK[4:], geom_sha="g" * 64)
    assert k != _key(rod=None, stickman=STK, geom_sha="h" * 64)
    argv = PP.chain_argv(a, tmp_path / "r.npz")
    assert "--rod" not in argv and argv[argv.index("--stickman") + 1] == a.stickman_geom
    assert argv[argv.index("--material") + 1] == PP.STICKMAN_MATERIAL
    six = [float(v) for v in argv[argv.index("--stickman-6d") + 1:argv.index("--stickman-6d") + 7]]
    r_ctrl, t_ctrl, r, th, lug, length = PP.stickman_plates(a)
    assert six == pytest.approx(list(r_ctrl) + list(t_ctrl)) and r_ctrl == pytest.approx(STK[:3])
    assert length == pytest.approx(70.0) and t_ctrl[0] / t_ctrl[2] == pytest.approx(1.2 / 0.8)
    rec = PP.design_record(a)
    assert rec["stickman"] == list(STK) and rec["length_mm"] == pytest.approx(70.0)


STK_T = (3.0, 2.5, 3.5, 6.0, 7.0, 8.0)     # r0 r1 r2 t0 t1 t2 (Mu2eBO prodtarget6d knobs, 5 plates)


def test_stickman_t_form_passes_the_control_points_and_keys_apart(tmp_path):
    a = _stickman_args(tmp_path, STK_T)
    a.stickman_form = "t"
    k = _key(rod=None, stickman=STK_T, geom_sha="g" * 64, stickman_form="t")
    assert k != _key(rod=None, stickman=STK_T, geom_sha="g" * 64)          # the same numbers in the length form
    assert _key(rod=None, stickman=STK, geom_sha="g" * 64) == _key(rod=None, stickman=STK, geom_sha="g" * 64,
                                                                 stickman_form="length")
    argv = PP.chain_argv(a, tmp_path / "r.npz")
    six = [float(v) for v in argv[argv.index("--stickman-6d") + 1:argv.index("--stickman-6d") + 7]]
    assert six == list(STK_T)
    r_ctrl, t_ctrl, r, th, lug, length = PP.stickman_plates(a)
    assert th[0] == pytest.approx(6.0) and th[-1] == pytest.approx(8.0) and lug[0] == th[0] and lug[-1] == th[-1]
    assert lug[1:-1] == pytest.approx(th[1:-1] + 0.75)
    assert length == pytest.approx(2 * (8.1 + 3.0) + lug.sum())            # rings + spacers + pitches, no length bound
    rec = PP.design_record(a)
    assert rec["stickman_form"] == "t" and rec["t_ctrl"] == list(STK_T[3:]) and rec["length_mm"] == pytest.approx(length)
    a.stickman = [3.0, 2.5, 3.5, 3.0, 0.2, 3.0]                              # a profile below 0.5 mm in the middle
    with pytest.raises(ValueError, match="thinner"):
        PP.stickman_plates(a)


def test_main_takes_one_design_and_queues_the_t_form_as_stickman6d(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        PP.main(["--rod", "160", "3", "3", "3", "--stickman-t", *map(str, STK_T), "--pot", "10", "--out", str(tmp_path)])
    from beamfastsim import ptgt_queue
    seen = {}
    monkeypatch.setattr(ptgt_queue, "submit_and_wait", lambda q, req, out, wait_s=None: seen.update(req) or {})
    PP.main(["--stickman-t", *map(str, STK_T), "--pot", "10", "--queue", str(tmp_path / "q"), "--out", str(tmp_path)])
    assert seen["family"] == "stickman6d" and seen["stickman"] == list(STK_T)


def test_metrics_stickman_plate_dose_and_ts5_muons(tmp_path):
    a = _stickman_args(tmp_path)
    plates = PP.stickman_plates(a)
    r, th = plates[2], plates[3]
    mev = np.array([1.0, 10.0, 20.0, 40.0, 30.0, 25.0, 2.0])               # end, 5 plates, end (MeV/POT)
    mass = np.full(7, 2.0)
    heat = dict(peak_Gy_per_pot=1e-9, peak_Gy_err=1e-11, total_MeV_per_pot=float(mev.sum()),
                slice_MeV_per_g_per_pot=(mev / mass).tolist(), mass_g=mass.tolist())
    np.savez(tmp_path / "r.npz", pdg=np.array([13, -211, 13]), parent_shard_event_counts=np.array([1000]),
             build_meta=np.array([json.dumps(dict(heat=heat))]))
    np.savez(tmp_path / "t.npz", ds_fate=np.array([1, 0, 0]), pdg_ds=np.array([13, -211, 13]),
             ts_fate=np.array([1, 1, 4]), ts_pdg=np.array([13, -13, 13]))
    m = PP.metrics(tmp_path / "r.npz", tmp_path / "t.npz", cached=False, chain_s=1.0, ts_s=1.0, plates=plates)
    from beamfastsim import ptgt_device
    dose = mev[1:6] / (np.pi * r ** 2 * th * PP.STICKMAN_RHO * 1e-3) * ptgt_device.MEV_PER_G_TO_GY
    assert m["peak_plate"] == float(np.argmax(dose)) and m["peak_plate_dose_Gy_per_pot"] == pytest.approx(dose.max())
    assert m["peak_plate_dose_board_Gy_per_pot"] == pytest.approx(PP.DOSE_CAL[0] * dose.max() ** PP.DOSE_CAL[1])
    assert m["ts5_mu_pm_per_pot"] == pytest.approx(2e-3) and m["length_mm"] == pytest.approx(70.0)
    assert all(isinstance(v, float) for v in m.values())
