"""Device trigger pieces on synthetic inputs: menu parsing, the TMVA MLP, panel combining, the helix fit."""
from pathlib import Path
import os
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trigger.device import menu  # noqa: E402

MENU = """
process_name: "R"
physics: {
  producers: {
    TC: { module_type: "TimeClusterFinder" AveragePitch: 6e-1 }
    HF: { module_type: "RobustHelixFinder" }
  }
  filters: {
    PS: { module_type: "PrescaleEvent" eventModeConfig: [ { eventMode: "OnSpill" prescale: -1 }, { eventMode: "OffSpill" prescale: 1 } ] }
    TCF: { module_type: "TimeClusterFilter" timeClusterCollection: "TC" minNStrawHits: 15 }
    HSF: { module_type: "HelixFilter" posHelicitySelection: { configured: true minMomentum: 70 } negHelicitySelection: { configured: false } }
    CAL: { module_type: "CaloClusterFilter" }
  }
  tpr_X: [ "PS", "TC", "TCF", "HF", "HSF" ]
  calo_Y: [ "PS", "CAL" ]
  trigger_paths: [ "100:tpr_X", "400:calo_Y" ]
}
# a comment
physics.filters.TCF.minNStrawHits: 12
"""


def test_parse_and_paths():
    cfg = menu.parse_fcl(MENU)
    assert cfg["physics"]["filters"]["TCF"]["minNStrawHits"] == 12          # dotted override wins
    assert cfg["physics"]["filters"]["HSF"]["posHelicitySelection"]["minMomentum"] == 70
    dp = menu.device_paths(cfg)
    assert list(dp) == ["tpr_X"]
    assert dp["tpr_X"]["family"] == "tpr" and [r for r, _, _ in dp["tpr_X"]["filters"]] == ["tc", "hs"]
    assert menu.prescales(cfg, "tpr_X", "OnSpill") == -1 and menu.prescales(cfg, "tpr_X", "OffSpill") == 1


XML = """<MethodSetup Method="MLP::MLP"><GeneralInfo><Info name="TMVA Release" value="4.2.1 [262657]"/></GeneralInfo>
<Options><Option name="NeuronType" modified="No">sigmoid</Option><Option name="VarTransform" modified="Yes">N</Option></Options>
<Variables NVar="2"><Variable VarIndex="0" Min="0" Max="2"/><Variable VarIndex="1" Min="-1" Max="1"/></Variables>
<Weights><Layout NLayers="3">
<Layer Index="0" NNeurons="3"><Neuron NSynapses="2">0.5 -1.0</Neuron><Neuron NSynapses="2">2.0 0.25</Neuron><Neuron NSynapses="2">0.1 0.2</Neuron></Layer>
<Layer Index="1" NNeurons="3"><Neuron NSynapses="1">1.5</Neuron><Neuron NSynapses="1">-0.7</Neuron><Neuron NSynapses="1">0.3</Neuron></Layer>
<Layer Index="2" NNeurons="1"><Neuron NSynapses="0"/></Layer></Layout></Weights></MethodSetup>"""


def test_mlp_matches_numpy(tmp_path):
    pytest.importorskip("jax")
    from trigger.device import mva
    p = tmp_path / "w.xml"
    p.write_text(XML)
    net = mva.load(p)
    x = np.array([[0.3, 0.1], [1.9, -0.8]], np.float32)
    xn = (x - [0, -1]) * [1.0, 1.0] - 1.0
    w0 = np.array([[0.5, -1.0], [2.0, 0.25], [0.1, 0.2]])
    w1 = np.array([[1.5], [-0.7], [0.3]])
    h = 1 / (1 + np.exp(-(np.c_[xn, np.ones(2)] @ w0)))
    ref = 1 / (1 + np.exp(-(np.c_[h, np.ones(2)] @ w1)[:, 0]))
    np.testing.assert_allclose(np.asarray(mva.evaluate(net, x)), ref, rtol=1e-6)
    import jax
    assert "HIGHEST" in jax.jit(lambda v: mva.evaluate(net, v)).lower(x).as_text()   # float32 matmuls, no TF32


def test_panel_combine_greedy():
    pytest.importorskip("jax")
    pytest.importorskip("trkfastsim")
    import jax.numpy as jnp
    from trigger.device import hits
    sid = np.array([[10, 11, 200, 0]])                 # straws 10, 11 of panel 0; straw 72 of panel 1; padding
    flag = np.full((1, 4), (1 << 3), np.uint32)        # TimeSelection
    h = {"valid": np.array([[True, True, True, False]]), "spill": np.array([0]), "sid": sid,
         "upanel": (sid >> 10) * 6 + ((sid & 0x380) >> 7), "straw": sid & 0x7F, "flag": flag,
         "time": np.array([[100.0, 110.0, 105.0, 0]], np.float32), "et0": np.zeros((1, 4), np.float32),
         "et1": np.zeros((1, 4), np.float32), "edep": np.full((1, 4), 1e-3, np.float32),
         "wdist": np.array([[5.0, 9.0, 0.0, 0]], np.float32), "uvar": np.full((1, 4), 900.0, np.float32),
         "vvar": np.full((1, 4), 2.0, np.float32), "timevar": np.full((1, 4), 4.0, np.float32),
         "x": np.full((1, 4), 400.0, np.float32), "y": np.zeros((1, 4), np.float32), "z": np.zeros((1, 4), np.float32),
         "udx": np.ones((1, 4), np.float32), "udy": np.zeros((1, 4), np.float32)}
    s = {"maxdt": 45.0, "maxds": 3, "maxwdchi": 5.0, "uerr": 10.0, "checkWres": True, "minN": 1, "maxN": 8,
         "minT": 0.0, "maxT": 1e5, "minTOff": 0.0, "maxTOff": 1e5, "minE": 1e-4, "maxE": 5e-3, "minR": 380.0,
         "maxR": 700.0, "sel": 1 << 3, "mask": 1 << 23}
    out = hits.panel_hits({k: jnp.asarray(v) for k, v in h.items()}, s)
    assert np.asarray(out["valid"]).tolist() == [[True, True, False, False]]
    assert np.asarray(out["ncombo"])[0, :2].tolist() == [2, 1]
    assert np.asarray(out["time"])[0, 0] == pytest.approx(105.0)




def _stock_combine(h, s, e):
    """CombineStrawHits::combine + combineHits of event e in numpy, in the stock C++ types and order (float members,
    double sums, the float XYZVectorF centre): the reference of the device panel combine."""
    f, d = np.float32, np.float64
    n = int(h["valid"][e].sum())
    col = {k: np.asarray(h[k][e][:n]) for k in h if k not in ("valid", "spill")}
    fl = col["flag"].astype(np.int64)
    good = ((fl & s["sel"]) == s["sel"]) & ((fl & s["mask"]) == 0) & ((fl & (1 << 23)) == 0)
    used, out = np.zeros(n, bool), []
    for i in range(n):
        if used[i]:
            continue
        used[i] = True
        if not good[i]:
            continue
        mem = [i]
        for j in range(i + 1, n):
            if used[j]:
                continue
            if col["upanel"][j] != col["upanel"][i]:
                break
            if abs(int(col["straw"][j]) - int(col["straw"][i])) > s["maxds"] or not good[j]:
                continue
            if abs(f(col["time"][i]) - f(col["time"][j])) > f(s["maxdt"]):
                continue
            wderr = np.sqrt(f(col["uvar"][i]) + f(col["uvar"][j]))
            if abs(f(col["wdist"][i]) - f(col["wdist"][j])) / wderr > f(s["maxwdchi"]):
                continue
            if len(mem) < 8:
                mem.append(j)
                used[j] = True
        c = {k: col[k][i] for k in ("time", "edep", "wdist", "uvar", "vvar", "timevar", "x", "y", "z")}
        if len(mem) > 1:
            eacc = ctacc = twtsum = wacc = wacc2 = wwtsum = vacc = d(0)
            mx = my = mz = f(0)
            for j in mem:
                wd = f(col["wdist"][j])
                eacc += d(col["edep"][j]); vacc += d(col["vvar"][j])
                twt = 1.0 / d(col["timevar"][j]); twtsum += twt; ctacc += d(col["time"][j]) * twt
                wwt = 1.0 / d(col["uvar"][j]); wwtsum += wwt; wacc += d(wd) * wwt; wacc2 += d(f(wd * wd)) * wwt
                mx = f(mx + f(col["x"][j] - f(wd * col["udx"][j])))
                my = f(my + f(col["y"][j] - f(wd * col["udy"][j])))
                mz = f(mz + f(col["z"][j]))
            nsh = d(len(mem))
            inv = f(1) / f(nsh)
            c["edep"], c["time"], c["timevar"] = f(eacc / nsh), f(ctacc / twtsum), f(1.0 / twtsum)
            c["wdist"] = wdist = f(wacc / wwtsum)
            c["x"] = f(f(mx * inv) + f(wdist * col["udx"][i]))
            c["y"] = f(f(my * inv) + f(wdist * col["udy"][i]))
            c["z"] = f(mz * inv)
            uvar0 = f(f(s["uerr"]) * f(s["uerr"]))
            uvar = f(1.0 / wwtsum + d(uvar0))
            wvar = max(uvar0, f(f(f(wacc2 / wwtsum) - f(wdist * wdist)) / f(d(len(mem) - 1) ** 2)))
            c["uvar"] = max(uvar, wvar) if s["checkWres"] else uvar
            c["vvar"] = f(vacc / nsh)
        out.append((len(mem), c))
    return out


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_take_in_and_take_fields_equal_take_along_axis(precision):
    """hits.take_in / take_fields (the in-bounds gathers of the panel combine and the simple time clusters): the same
    values as jnp.take_along_axis per field for in-bounds indices, for float, integer and boolean fields of mixed
    dtypes, index arrays [E, H] and [E, H, K], under jit; take_in lowers with no select / clamp around the gather."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import hits
    x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        ft = jnp.float64 if precision == "float64" else jnp.float32
        rng = np.random.default_rng(3)
        E, H, K = 5, 37, 8
        arrs = {"a": jnp.asarray(rng.normal(size=(E, H)), ft), "b": jnp.asarray(rng.normal(size=(E, H)), jnp.float32),
                "n": jnp.asarray(rng.integers(-9, 9, (E, H)), jnp.int32), "v": jnp.asarray(rng.random((E, H)) < 0.5),
                "s": jnp.asarray(rng.integers(0, 1 << 20, (E, H)))}
        for shape in ((E, H), (E, H, K), (E, 3)):
            idx = jnp.asarray(rng.integers(0, H, shape), jnp.int32)
            got = jax.jit(hits.take_fields)(arrs, idx)
            assert set(got) == set(arrs)
            for k, v in arrs.items():
                want = jnp.take_along_axis(v.reshape(E, H, *([1] * (len(shape) - 2))), idx, axis=1) \
                    if len(shape) > 2 else jnp.take_along_axis(v, idx, axis=1)
                assert got[k].shape == shape and got[k].dtype == v.dtype, (k, shape)
                assert np.asarray(got[k]).tobytes() == np.asarray(want).tobytes(), (k, shape)
            if len(shape) == 2:
                for k, v in arrs.items():
                    a, b = jax.jit(hits.take_in)(v, idx), jnp.take_along_axis(v, idx, axis=1)
                    assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), k
        hlo = jax.jit(hits.take_in).lower(arrs["a"], idx[:, :3]).as_text()
        assert "gather" in hlo and "select" not in hlo and "clamp" not in hlo
        k3 = jnp.asarray(rng.integers(0, H, (E, H, K)), jnp.int32)          # the stacked [E, H x K, 1] path
        hlo = jax.jit(hits.take_fields).lower({k: arrs[k] for k in ("a", "b")}, k3).as_text()
        assert "gather" in hlo and "select" not in hlo and "clamp" not in hlo
    finally:
        jax.config.update("jax_enable_x64", x64)


def _group_take_along_axis(h, s):
    """hits._group as it was before take_stacked (one jnp.take_along_axis per field per iteration): the reference."""
    import jax
    import jax.numpy as jnp
    from trigger.device import hits
    E, H = h["valid"].shape
    valid = h["valid"]
    good = hits._good(h, s)
    jpos = jnp.broadcast_to(jnp.arange(H)[None, :], (E, H))
    up = h["upanel"]
    cont = jnp.concatenate([jnp.zeros((E, 1), bool), (up[:, 1:] == up[:, :-1]) & valid[:, 1:] & valid[:, :-1]], axis=1)
    newrun = valid & ~cont
    rs = jax.lax.cummax(jnp.where(newrun, jpos, 0), axis=1)
    pos = jnp.where(valid, jpos - rs, -1)
    nrun = jnp.max(pos) + 1
    rid = jnp.cumsum(newrun, axis=1)

    def body(state):
        i, used, owner = state
        sidx = rs + i
        sc = jnp.minimum(sidx, H - 1)
        g = lambda a: jnp.take_along_axis(a, sc, axis=1)
        in_run = (sidx < H) & g(valid) & (g(rid) == rid)
        gseed = in_run & ~g(used) & g(good)
        seed = valid & (pos == i) & ~used
        ok = valid & (pos > i) & ~used & good & gseed
        ok &= jnp.abs(h["straw"] - g(h["straw"])) <= s["maxds"]
        ok &= jnp.abs(g(h["time"]) - h["time"]) <= hits._f32(s["maxdt"])
        ok &= (jnp.abs(g(h["wdist"]) - h["wdist"]) / jnp.sqrt(g(h["uvar"]) + h["uvar"])) <= hits._f32(s["maxwdchi"])
        cs = jnp.cumsum(ok, axis=1)
        before = jnp.take_along_axis(cs - ok, rs, axis=1)
        take = ok & (cs - before <= hits.MAXNCOMBO - 1)
        used = used | seed | take
        owner = jnp.where(take, sidx, owner)
        owner = jnp.where(seed & good, jpos, owner)
        return i + 1, used, owner

    return jax.lax.while_loop(lambda st: st[0] < nrun, body, (jnp.zeros((), nrun.dtype), jnp.zeros((E, H), bool),
                                                               jnp.full((E, H), -1, jnp.int64)))[2]


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_group_take_stacked_equals_the_per_field_gathers(precision):
    """hits._group (the CombineStrawHits greedy loop) with its loop-invariant seed fields gathered by take_stacked
    (one gather per dtype per iteration): the same owner per hit as the per-field take_along_axis loop, on panels
    with long runs, hits that fail the selection or are padding, under jit; stack_fields once, take_stacked by two
    index arrays, equals take_along_axis per field."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import hits
    x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        ft = jnp.float64 if precision == "float64" else jnp.float32
        rng = np.random.default_rng(11)
        E, H = 8, 64
        valid = np.zeros((E, H), bool)
        sid = np.zeros((E, H), np.int64)
        for e in range(E):
            n = int(rng.integers(8, H))
            panel = np.sort(rng.integers(0, 4, n)) + 6 * int(rng.integers(0, 30))      # few panels: long runs
            valid[e, :n] = True
            sid[e, :n] = ((panel // 6) << 10) | ((panel % 6) << 7) | rng.integers(0, 12, n)
        sel = (1 << 1) | (1 << 2) | (1 << 3)
        flag = np.where(valid, np.where(rng.random((E, H)) < 0.85, sel, 1 << 1), 0).astype(np.uint32)
        h = {"valid": jnp.asarray(valid), "flag": jnp.asarray(flag),
             "upanel": jnp.asarray((sid >> 10) * 6 + ((sid & 0x380) >> 7)), "straw": jnp.asarray(sid & 0x7F),
             "time": jnp.asarray(900 + rng.normal(0, 20, (E, H)), ft),
             "wdist": jnp.asarray(rng.uniform(-400, 400, (E, H)), ft),
             "uvar": jnp.asarray(rng.uniform(900, 4000, (E, H)), ft)}
        s = {"maxdt": 45.0, "maxds": 3, "maxwdchi": 5.0, "sel": sel, "mask": 0}
        got = np.asarray(jax.jit(lambda hh: hits._group(hh, s))(h))
        want = np.asarray(jax.jit(lambda hh: _group_take_along_axis(hh, s))(h))
        np.testing.assert_array_equal(got, want)
        own = got[valid]
        assert (own >= 0).sum() > 0 and (np.bincount(own[own >= 0]) > 1).sum() > 10    # multi-hit combos formed
        arrs = {k: h[k] for k in ("valid", "straw", "time", "wdist", "uvar")}
        st = hits.stack_fields(arrs)
        for idx in (jnp.asarray(rng.integers(0, H, (E, H)), jnp.int32), jnp.asarray(rng.integers(0, H, (E, 5)))):
            g = jax.jit(lambda i: hits.take_stacked(st, i))(idx)              # names stay static
            for k, v in arrs.items():
                assert np.asarray(g[k]).tobytes() == np.asarray(jnp.take_along_axis(v, idx, axis=1)).tobytes(), k
    finally:
        jax.config.update("jax_enable_x64", x64)


def test_panel_combine_matches_the_stock_arithmetic():
    """Random panels with multi-hit combos: the device ComboHits equal the stock C++ arithmetic bit for bit."""
    pytest.importorskip("jax")
    pytest.importorskip("trkfastsim")
    import jax.numpy as jnp
    from trigger.device import hits
    rng = np.random.default_rng(7)
    E, H = 6, 64
    h = {k: np.zeros((E, H), np.float32) for k in ("time", "edep", "wdist", "uvar", "vvar", "timevar", "x", "y", "z",
                                                  "udx", "udy", "et0", "et1")}
    h["valid"], h["sid"] = np.zeros((E, H), bool), np.zeros((E, H), np.int64)
    for e in range(E):
        n = int(rng.integers(20, H))
        panel = np.sort(rng.integers(0, 6, n)) + 6 * int(rng.integers(0, 30))   # hits sorted by panel, as stock
        straw = rng.integers(0, 96, n)
        h["valid"][e, :n] = True
        h["sid"][e, :n] = ((panel // 6) << 10) | ((panel % 6) << 7) | straw
        ang = (panel * 0.7).astype(np.float64)
        h["udx"][e, :n], h["udy"][e, :n] = np.cos(ang), np.sin(ang)
        h["time"][e, :n] = 900 + rng.normal(0, 15, n)
        h["wdist"][e, :n] = rng.uniform(-400, 400, n)
        h["uvar"][e, :n] = rng.uniform(900, 4000, n)
        h["timevar"][e, :n] = rng.uniform(4, 40, n)
        h["edep"][e, :n] = rng.uniform(5e-4, 3e-3, n)
        h["vvar"][e, :n] = np.float32(2.1226842)
        r = rng.uniform(400, 650, n)
        h["x"][e, :n], h["y"][e, :n], h["z"][e, :n] = r * np.cos(ang + 1), r * np.sin(ang + 1), rng.uniform(-1500, 1500, n)
    h["upanel"], h["straw"] = (h["sid"] >> 10) * 6 + ((h["sid"] & 0x380) >> 7), h["sid"] & 0x7F
    h["flag"] = np.where(h["valid"], (1 << 1) | (1 << 2) | (1 << 3) | (1 << 10), 0).astype(np.uint32)
    h["spill"] = np.zeros(E, np.int64)
    s = {"maxdt": 45.0, "maxds": 3, "maxwdchi": 5.0, "uerr": 10.0, "checkWres": True, "minN": 1, "maxN": 8,
         "minT": 0.0, "maxT": 1e5, "minTOff": 0.0, "maxTOff": 1e5, "minE": 1e-4, "maxE": 5e-3, "minR": 380.0,
         "maxR": 700.0, "sel": (1 << 1) | (1 << 2) | (1 << 3), "mask": 0}
    out = {k: np.asarray(v) for k, v in hits.panel_hits({k: jnp.asarray(v) for k, v in h.items()}, s).items()}
    multi = 0
    for e in range(E):
        ref = _stock_combine(h, s, e)
        assert int(out["valid"][e].sum()) == len(ref)
        for i, (nc, c) in enumerate(ref):
            assert int(out["ncombo"][e, i]) == nc
            multi += nc > 1
            for k, v in c.items():
                assert out[k][e, i].tobytes() == np.float32(v).tobytes(), (e, i, k, out[k][e, i], v)
    assert multi > 20


def test_hit_ratio_uses_the_stock_float_face_count():
    """HelixTool counts the expected faces in float from 1e-6 and divides the int straw-hit count by it in float; at an
    exact ratio (16 of 40 faces, 12 of 30) the result is the float 0.4, which passes HelixFilter's double cut 0.4. A
    double count (1e-6 + 40) would give 0.39999999 and fail it."""
    pytest.importorskip("jax")
    from trigger.device.helix import expected_faces
    t = expected_faces(72)
    assert t.dtype == np.float32 and t.size == 73 and abs(float(t[40]) - 40.0) < 1e-5
    for nsh, n in ((16, 40), (12, 30), (14, 35)):
        r = np.float32(nsh) / t[n]
        assert r == np.float32(0.4) and float(r) >= 0.4
    assert 16 / (1e-6 + 40) < 0.4


def test_nominal_face_z():
    """HelixTool's face z on the nominal tracker (TrackerMaker): 36 planes, two faces each, the pattern repeating every
    two stations (348 mm); a geometry that is not the conditions' is refused."""
    pytest.importorskip("jax")
    from trigger.device import helix
    g = helix.TRACKER_GEOM
    z = np.array([[helix.nominal_straw_z(g, p, f, l) for f in (0, 1) for l in (0, 1)] for p in range(36)])
    assert z[0, 0] == pytest.approx(-1493.0733, abs=1e-3)
    np.testing.assert_allclose(z[4:] - z[:-4], 2 * 174.0, atol=1e-9)    # the panel z pattern repeats every 2 stations
    mid = np.zeros(36 * 6 * 96)
    for p in range(36):
        for f in (0, 1):
            mid[(p * 6 + f) * 96 + 0], mid[(p * 6 + f) * 96 + 1] = z[p, 2 * f], z[p, 2 * f + 1]
    fz = helix.face_z({"straw": {"midz": mid}})
    assert fz.shape == (72,) and fz[0] == np.float32((z[0, 0] + z[0, 1]) / 2.)
    with pytest.raises(ValueError):
        helix.face_z({"straw": {"midz": mid + 10.0}})


STATUS_TABLES = """
# Offline TrackerConditions/data/TrackerStatusTest.txt layout
TABLE TrkPlaneStatus
35_0_0, Absent
TABLE TrkPanelStatus
10_2_0, Absent
15_4_0, NoHV
34_1_0, NoGas:NoHV:NoLV
7_5_0, LowGasGain
TABLE TrkStrawStatusLong
21_4_11, Absent
19_1_88, NoWire
TABLE TrkStrawStatusShort
21_4_1, Noise:Sparking
3_0_39, Suppress:Pickup
14_4_66, 0x400
"""


def test_tracker_status_live_table():
    """TrackerStatus from its DB text tables and from fcl Status rows -> live straws (not noSignal, not suppress):
    a plane, panels, single straws; Noise / Sparking / Pickup straws stay live; 0x400 (Disabled) is dead;
    a status a table does not allow, and an unknown name, are refused."""
    pytest.importorskip("jax")
    from trigger.device import helix
    live = helix.tracker_live(helix.read_status_tables(STATUS_TABLES)).reshape(36, 6, 96)
    dead = {(p, q, s) for p, q, s in zip(*np.nonzero(~live))}
    want = {(35, q, s) for q in range(6) for s in range(96)} | {(p, q, s) for p, q in ((10, 2), (15, 4), (34, 1),
                                                                                      (7, 5)) for s in range(96)}
    want |= {(21, 4, 11), (19, 1, 88), (3, 0, 39), (14, 4, 66)}
    assert dead == want
    rows = [("0_0_95", "straw", "Suppress:Noise:Pickup"), ("4_0_0", "station", "Absent"), ("2_3_0", "panel", "NoHV"),
            ("1_1_1", "uniquestraw", "Noise")]
    live = helix.tracker_live(rows).reshape(36, 6, 96)
    assert not live[:, :, 95].any() and not live[4:6].any() and not live[:, 3, :].any() and live[1, 1, 1]
    assert live.sum() == 36 * 6 * 96 - 36 * 6 - 2 * 6 * 96 - 36 * 96 + (2 * 6 + 36 + 2 * 96 - 2)
    cfg = {"services": {"ProditionsService": {"trackerStatus": {"Settings": {"useDb": False}, "Status": []}}}}
    assert helix.live_from_config(cfg) is None
    cfg["services"]["ProditionsService"]["trackerStatus"]["Settings"]["useDb"] = True
    with pytest.raises(ValueError):
        helix.live_from_config(cfg)
    with pytest.raises(ValueError):
        helix.read_status_tables("TABLE TrkPlaneStatus\n3_0_0, NoHV\n")
    with pytest.raises(ValueError):
        helix.status_mask("Dead")
    # StrawIdMask "none" has mask 0, as "tracker": TrackerStatus::addStatus applies the row to every straw
    for lvl in ("none", "tracker"):
        assert not helix.tracker_live([("0_0_0", lvl, "NoHV")]).any()
        assert helix.tracker_live([("0_0_0", lvl, "Noise")]).all()
    # DB text with quoted fields and extra columns: the first two columns, unquoted
    quoted = ('TABLE TrkPanelStatus 1000:0-1000:999\n"10_2_0", "Absent", 7\n'
              'TABLE TrkStrawStatusLong\n"21_4_11","NoWire:NoHV",x,y\n')
    assert helix.read_status_tables(quoted) == [("10_2_0", "uniquepanel", 1), ("21_4_11", "uniquestraw", 6)]


def _aligned_conditions(rng, shift):
    """cond["straw"] as the conditions dump carries it (the aligned tracker): the nominal straws moved by up to
    `shift` mm."""
    from trigger.device import helix
    g = helix.nominal_straws()
    st = {k: (g[k] + (rng.uniform(-shift, shift, g[k].shape) if k in ("midx", "midy") else 0.0)).ravel()
          for k in ("midx", "midy", "dirx", "diry", "hlen")}
    return {"straw": st}


def test_nominal_straws_as_tracker_maker():
    """helix.nominal_straws (TrackerMaker::makeLayer, tracker_v7): straw 0 of every panel on the shipped nominal
    panels, the in-layer straw spacing 2 * strawOuterRadius + strawGap (TrackerMaker::makePanel's check), the two
    layers half a spacing apart, unit directions shared by a panel, and the float half lengths to the inner support
    ring; live_geometry takes these, not the conditions' (aligned) straws, which only have to be near them."""
    pytest.importorskip("jax")
    import json
    from trigger.device import helix
    g = helix.nominal_straws()
    pan = np.asarray(json.loads((ROOT / "trigger" / "device" / "data" / "tracker_nominal_panels.json").read_text())
                     ["panels"], np.float64)
    for k, c in (("midx", 0), ("midy", 1), ("dirx", 4), ("diry", 5)):
        np.testing.assert_allclose(g[k][:, 0], pan[:, c], rtol=0, atol=1e-9)
    sp = 2 * 2.5235 + 1.203
    d2 = np.hypot(g["midx"][:, 2:] - g["midx"][:, :-2], g["midy"][:, 2:] - g["midy"][:, :-2])
    np.testing.assert_allclose(d2, sp, rtol=0, atol=1e-9)
    d1 = np.hypot(g["midx"][:, 1::2] - g["midx"][:, 0::2], g["midy"][:, 1::2] - g["midy"][:, 0::2])
    np.testing.assert_allclose(d1, sp / 2, rtol=0, atol=1e-9)
    assert np.all(g["dirx"] == g["dirx"][:, :1]) and np.all(g["diry"] == g["diry"][:, :1])
    np.testing.assert_allclose(np.hypot(g["dirx"], g["diry"]), 1.0, rtol=0, atol=1e-15)
    assert g["hlen"][0, 0] == np.float32(np.sqrt(700.0 ** 2 - 380.0 ** 2))
    assert np.all(g["hlen"] == g["hlen"].astype(np.float32))
    rng = np.random.default_rng(5)
    live = rng.random(216 * 96) < 0.9
    ref = helix.live_geometry(None, live)
    got = helix.live_geometry(_aligned_conditions(rng, 1.0), live)
    for k in ref:
        assert np.array_equal(np.asarray(got[k]), np.asarray(ref[k])), k
    with pytest.raises(ValueError):
        helix.live_geometry(_aligned_conditions(rng, 2 * helix.ALIGNED_TOLERANCE), live)


@pytest.mark.parametrize("x64", [False, True])
def test_hit_ratio_live_fraction_matches_helix_tool(x64):
    """helix.hit_ratio with a TrackerStatus live table against the literal HelixTool transcription
    (tests/helix_tool_reference.py, Offline#2035): per crossing liveFraction (the panel facing the crossing, the
    nearest straw of each layer around the estimated straw, weight 1 off the straws or past their ends) and the float
    face count in face order, bit for bit; dead panels, single dead straws and a dead plane; with every straw live the
    ratio is the nominal one. float32 and float64 chain inputs."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    sys.path.insert(0, str(ROOT / "tests"))
    import helix_tool_reference as HT
    from trigger.device import helix
    rng = np.random.default_rng(71)
    cond, geo = _aligned_conditions(rng, 0.5), helix.nominal_straws()
    live = np.ones((216, 96), bool)
    live[rng.choice(216, 25, replace=False)] = False                   # dead panels
    live[rng.integers(0, 216, 300), rng.integers(0, 96, 300)] = False  # dead straws
    live[12 * 6:13 * 6] = False                                        # a dead plane
    G = helix.live_geometry(cond, live.ravel())
    fz = helix.faces(np.linspace(-1500, 1500, 72), G)
    n = 64
    r = rng.uniform(300, 850, (n, 72))
    a = rng.uniform(-np.pi, np.pi, (n, 72))
    X, Y = (r * np.cos(a)).astype(np.float32), (r * np.sin(a)).astype(np.float32)
    inside = (r >= 380) & (r <= 800) & (rng.random((n, 72)) < 0.9)
    nsh = rng.integers(5, 60, n).astype(np.int32)
    with jax.enable_x64(x64):
        dt = jnp.float64 if x64 else jnp.float32
        fn = jax.jit(lambda nn, x, y, i: helix.hit_ratio(nn, x.astype(jnp.float32), y.astype(jnp.float32), i, fz))
        nom, liv = jax.device_get(fn(jnp.asarray(nsh), jnp.asarray(X, dt), jnp.asarray(Y, dt), jnp.asarray(inside)))
        nom2, none = jax.device_get(jax.jit(lambda nn, x, y, i: helix.hit_ratio(nn, x, y, i, np.asarray(fz)))(
            jnp.asarray(nsh), jnp.asarray(X), jnp.asarray(Y), jnp.asarray(inside)))
    assert none is None and np.array_equal(nom.view(np.uint32), nom2.view(np.uint32))
    lowered = 0
    for e in range(n):
        cr = [(X[e, k], Y[e, k], bool(inside[e, k])) for k in range(72)]
        want = HT.hit_ratio(nsh[e], cr, geo, live)
        assert np.float32(liv[e]).view(np.uint32) == want.view(np.uint32), (e, liv[e], want)
        assert np.float32(nom[e]).view(np.uint32) == HT.hit_ratio(nsh[e], cr).view(np.uint32), e
        lowered += want > HT.hit_ratio(nsh[e], cr)
    assert lowered > n // 2
    with jax.enable_x64(x64):
        allive = helix.faces(np.linspace(-1500, 1500, 72), helix.live_geometry(cond, np.ones(216 * 96, bool)))
        _, liv1 = jax.device_get(jax.jit(lambda nn, x, y, i: helix.hit_ratio(nn, x, y, i, allive))(
            jnp.asarray(nsh), jnp.asarray(X), jnp.asarray(Y), jnp.asarray(inside)))
    assert np.array_equal(liv1.view(np.uint32), nom.view(np.uint32))


def test_helix_pass_rejects_the_unconfigured_helicity():
    """HelixFilter: a helix of a helicity whose selection is not configured fails (it matches no cut set)."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import paths
    h = {"ok": jnp.array([[True, True, True]]), "helicity": jnp.array([[1.0, -1.0, 0.0]]),
         "nsh": jnp.array([[20.0, 20.0, 20.0]]), "pt": jnp.full((1, 3), 60.0), "chi2xy": jnp.ones((1, 3)),
         "chi2zphi": jnp.ones((1, 3)), "d0": jnp.zeros((1, 3)), "lambda": jnp.array([[200.0, -200.0, 0.0]]),
         "nloops": jnp.full((1, 3), 2.0), "p": jnp.full((1, 3), 90.0), "hitratio": jnp.ones((1, 3))}
    pos_only = {"posHelicitySelection": {"configured": True, "minMomentum": 70}, "negHelicitySelection": {"configured": False}}
    assert np.asarray(paths.helix_pass(h, pos_only)).tolist() == [[True, False, False]]
    both = {"posHelicitySelection": {"configured": True, "minMomentum": 95},
            "negHelicitySelection": {"configured": True, "minMomentum": 70}}
    assert np.asarray(paths.helix_pass(h, both)).tolist() == [[False, True, False]]
    assert np.asarray(paths.helix_pass(h, {"posHelicitySelection": {"configured": False},
                                           "negHelicitySelection": {"configured": False}})).tolist() == [[False] * 3]


def test_helix_pass_hit_ratio_with_tracker_status():
    """HelixFilter (Offline#2035): with useTrackerStatus the cut reads the live-straw hit ratio (`hitratio_live`, which
    the finders give when the chain has dead straws), without it the nominal one; minHitRatio <= 0 applies no cut."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import paths
    h = {"ok": jnp.array([[True, True]]), "helicity": jnp.array([[1.0, 1.0]]), "nsh": jnp.full((1, 2), 20.0),
         "pt": jnp.full((1, 2), 60.0), "chi2xy": jnp.ones((1, 2)), "chi2zphi": jnp.ones((1, 2)), "d0": jnp.zeros((1, 2)),
         "lambda": jnp.full((1, 2), 200.0), "nloops": jnp.full((1, 2), 2.0), "p": jnp.full((1, 2), 90.0),
         "hitratio": jnp.array([[0.3, 0.5]]), "hitratio_live": jnp.array([[0.45, jnp.nan]])}
    sel = {"configured": True, "minHitRatio": 0.4}
    cfg = {"posHelicitySelection": sel, "negHelicitySelection": {"configured": False}}
    assert np.asarray(paths.helix_pass(h, cfg)).tolist() == [[False, True]]
    assert np.asarray(paths.helix_pass(h, {**cfg, "useTrackerStatus": True})).tolist() == [[True, False]]
    nocut = {**cfg, "posHelicitySelection": {**sel, "minHitRatio": 0.0}, "useTrackerStatus": True}
    assert np.asarray(paths.helix_pass(h, nocut)).tolist() == [[True, True]]          # NaN ratio: no cut applied


def test_helix_fit_recovers_parameters():
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import helix
    R, lam, cx, cy, fz0 = 250.0, 180.0, 120.0, -60.0, 0.4
    z = np.linspace(-1400, 1400, 40)
    ph = fz0 + z / lam
    x, y = cx + R * np.cos(ph), cy + R * np.sin(ph)
    n = len(z)
    hit = {"x": jnp.asarray(x), "y": jnp.asarray(y), "z": jnp.asarray(z), "udx": jnp.ones(n), "udy": jnp.zeros(n),
           "uvar": jnp.full(n, 900.0), "vvar": jnp.full(n, 2.0), "uface": jnp.arange(n), "nsh": jnp.ones(n, int)}
    s = {"maxrpull": 5.0, "maxdr": 100.0, "maxchisq": 25.0, "cradres": 20.0, "cperpres": 12.0, "minnsh": 10,
         "lmin": 30.0, "lmax": 1000.0, "lstep": 10.0, "minR": 100.0, "maxR": 600.0, "minCR": 100.0, "maxCR": 700.0,
         "minabsl": 10.0, "maxabsl": 700.0, "helicities": (-1, 1)}
    f = helix._phiz(hit, s, 1.0, jnp.asarray(z), helix._circle(hit, jnp.ones(n, bool), s))
    assert bool(f["ok"]) and float(f["helicity"]) == 1.0
    assert float(f["R"]) == pytest.approx(R, abs=1e-3) and float(f["lambda"]) == pytest.approx(lam, rel=1e-4)
    assert float(f["d0"]) == pytest.approx(np.hypot(cx, cy) - R, abs=1e-3)
    assert float(f["nsh"]) == n and float(f["chi2xy"]) < 1e-6


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_helix_lstep_coarser_scan_recovers_the_stock_fit(precision, monkeypatch):
    """Approximation helix_lstep (helix.LSTEP): the phi-z scan in 2 or 4 x fitFZStepLambda has half or a quarter of the
    rows. On clean helices of both helicities whose nearest stock row is off the x2 and x4 grids (so the coarse levels
    start the line fit from another row), the line fit gives the stock level's helix: the line fit reads its start only
    through the 2-pi unwrap integers, so with the same unwrap the same selected hits, lambda and chi2dZPhi to a few ulp
    (the same sums), under jit, in either precision."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import approx, helix
    monkeypatch.setattr(helix, "LSTEP", helix.LSTEP)
    x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        ft = jnp.float64 if precision == "float64" else jnp.float32
        ulp = 64 * float(np.finfo(np.float64 if precision == "float64" else np.float32).eps)
        s = {"maxrpull": 5.0, "maxdr": 100.0, "maxchisq": 25.0, "cradres": 20.0, "cperpres": 12.0, "minnsh": 10,
             "lmin": 30.0, "lmax": 1000.0, "lstep": 10.0, "minR": 100.0, "maxR": 600.0, "minCR": 100.0,
             "maxCR": 700.0, "minabsl": 10.0, "maxabsl": 700.0, "helicities": (-1, 1)}
        assert len(np.arange(30.0, 1000.0 + 5.0, 10.0)) == 98
        # centres at 134, 125 and 150 mm (inside minCR..maxCR, so the stock fit passes its selection); |lambda| 183,
        # 362, 497: nearest stock rows 180, 360, 500 (odd row index), which the x2 / x4 grids skip
        for R, lam, cx, cy, fz0 in ((250.0, 183.0, 120.0, -60.0, 0.4), (300.0, -362.0, -110.0, 60.0, -1.2),
                                    (220.0, 497.0, 90.0, 120.0, 2.5)):
            assert round((abs(lam) - 30.0) / 10.0) % 2 == 1
            z = np.linspace(-1400, 1400, 40)
            ph = fz0 + z / lam
            n = len(z)
            hit = {"x": jnp.asarray(cx + R * np.cos(ph), ft), "y": jnp.asarray(cy + R * np.sin(ph), ft),
                   "z": jnp.asarray(z, ft), "udx": jnp.ones(n, ft), "udy": jnp.zeros(n, ft),
                   "uvar": jnp.full(n, 900.0, ft), "vvar": jnp.full(n, 2.0, ft), "uface": jnp.arange(n),
                   "nsh": jnp.ones(n, int)}
            got = {}
            for level in ("stock", "x2", "x4"):
                approx.apply(helix_lstep=level)       # read when _phiz is traced: a new jit per level
                fit = jax.jit(lambda h: helix._phiz(h, s, float(np.sign(lam)), h["z"],
                                                    helix._circle(h, jnp.ones(n, bool), s)))
                got[level] = jax.device_get(fit(hit))
                assert helix.LSTEP == approx.LSTEPS[level]
            ref = got["stock"]
            assert bool(ref["ok"]), {k: float(v) for k, v in ref.items() if np.ndim(v) == 0}
            assert float(ref["lambda"]) == pytest.approx(lam, rel=1e-4)
            for level in ("x2", "x4"):
                f = got[level]
                assert bool(f["ok"]) and float(f["nsh"]) == float(ref["nsh"]) == n, (level, lam)
                assert float(f["lambda"]) == pytest.approx(float(ref["lambda"]), rel=ulp, abs=0), (level, lam)
                assert abs(float(f["chi2zphi"]) - float(ref["chi2zphi"])) <= ulp * (1 + float(ref["chi2zphi"])), (
                    level, lam)
                assert np.asarray(f["lambda"]).dtype == np.dtype(ft)
    finally:
        jax.config.update("jax_enable_x64", x64)
        approx.apply(helix_lstep="stock")


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_helix_lambda_coherence_matches_the_complex_form(precision):
    """helix._coherence (the lambda scan in real arithmetic) against the complex form it replaces,
    |sum wz exp(i ph0)| and the angle of the sum: the same best lambda row for every cluster and the same phase to
    rounding, under jit and vmap, with zero-weight (unselected or padded) hits and an all-zero row."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import helix
    x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        ft = jnp.float64 if precision == "float64" else jnp.float32
        rng = np.random.default_rng(11)
        B, L, H = 32, 98, 72
        phs = rng.uniform(-np.pi, np.pi, (B, H))
        zs = rng.uniform(-1600, 1600, (B, H))
        lam = rng.uniform(150, 400, B)
        tight = rng.random(B) < 0.5                    # half the clusters on a helix, the other half random phases
        phs = np.where(tight[:, None], (0.3 + zs / lam[:, None] + rng.normal(0, 0.05, (B, H))) % (2 * np.pi) - np.pi,
                       phs)
        wz = np.where(rng.random((B, H)) < 0.3, 0.0, rng.integers(1, 3, (B, H)))
        wz[0] = 0.0                                    # no selected hit
        lams = np.arange(30.0, 1000.0, 10.0)[:L]
        ph0 = (phs[:, None, :] - zs[:, None, :] / lams[None, :, None]).astype(ft)
        wz = jnp.asarray(wz, ft)

        def real(w, p):
            coh, c, s = helix._coherence(w[None, :], p)
            k = jnp.argmax(coh)
            return k, jnp.arctan2(s[k], c[k]), coh

        def cplx(w, p):
            coh = jnp.abs(jnp.sum(w[None, :] * jnp.exp(1j * p), axis=1))
            k = jnp.argmax(coh)
            return k, jnp.angle(jnp.sum(w * jnp.exp(1j * p[k]))), coh

        kr, fr, cr = (np.asarray(a) for a in jax.jit(jax.vmap(real))(wz, ph0))
        kc, fc, cc = (np.asarray(a) for a in jax.jit(jax.vmap(cplx))(wz, ph0))
        tol = 64 * np.finfo(ft).eps
        bound = tol * (np.asarray(wz).sum(axis=1)[:, None] + 1)    # rounding of a sum of weighted unit terms
        worst = np.max(np.abs(cr - cc) / bound)
        assert worst <= 1.0, f"coherence differs by up to {worst:.3g} x the rounding bound"
        # the best row: the same, or (two rounding orders at a near-tie) another row of the same coherence to rounding
        b = np.arange(B)
        assert np.all((kr == kc) | (np.abs(cr[b, kr] - cr[b, kc]) <= tol * (np.asarray(wz).sum(axis=1) + 1)))
        assert np.mean(kr == kc) > 0.9
        same = kr == kc
        np.testing.assert_allclose(fr[same], fc[same], rtol=0, atol=tol)
        assert kr[0] == 0 and fr[0] == 0.0               # an all-zero row: the first lambda, phase 0
        k1, f1, _ = jax.jit(real)(wz[5], ph0[5])         # one cluster alone, as the per-cluster call sees it
        assert int(k1) == int(kr[5]) and float(f1) == pytest.approx(float(fr[5]), abs=tol)
        assert np.asarray(fr).dtype == np.dtype(ft)
    finally:
        jax.config.update("jax_enable_x64", x64)


def test_helix_solve3_matches_a_pivoted_solve_and_keeps_the_fit_free_of_solver_calls():
    """helix._solve3 (the fit's 3 x 3 systems in plain ops) agrees with numpy's pivoted LU solve, also where the
    first column needs a row swap, and the circle fit traces to no LU or triangular-solve call (library calls a CUDA
    graph cannot hold)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import helix
    rng = np.random.default_rng(5)
    ms = [rng.normal(0, 1, (3, 3)) + 3 * np.eye(3) for _ in range(20)]
    ms += [np.array([[1e-6, 2.0, 1.0], [3.0, 1.0, 2.0], [1.0, 4.0, 5.0]]),       # row swaps at both steps
           np.array([[2.0, 1.0, 0.0], [4.0, 1.0, 1.0], [1.0, 3.0, 1e-3]])]
    # the fit's normal equations: large and small entries side by side (algebraic circle fit, Gauss-Newton)
    x, y = rng.uniform(-600, 600, 30), rng.uniform(-600, 600, 30)
    A = np.stack([2 * x, 2 * y, np.ones_like(x)], -1)
    ms.append(A.T @ A + 1e-9 * np.eye(3))
    for x64, rtol in ((True, 1e-9), (False, 2e-3)):
        with jax.enable_x64(x64):
            for m in (ms if x64 else ms[:-1]):           # float32: not the ill-conditioned normal equations
                r = rng.normal(0, 1, 3)
                got = np.asarray(jax.jit(helix._solve3)(jnp.asarray(m), jnp.asarray(r)))
                ref = np.linalg.solve(m, r)
                np.testing.assert_allclose(got, ref, rtol=rtol, atol=rtol * 1e-3 * np.abs(ref).max())
    hit = {k: jnp.zeros(8) for k in ("x", "y", "udx", "udy", "uvar", "vvar")}
    hit.update(uface=jnp.arange(8), nsh=jnp.ones(8, int))
    s = {"maxrpull": 5.0, "maxdr": 100.0}
    solver = {"lu", "triangular_solve", "custom_linear_solve", "cholesky", "lu_pivots_to_permutation"}

    def walk(jx, prims):
        for eq in jx.eqns:
            prims.add(eq.primitive.name)
            for v in eq.params.values():
                for sub in (v if isinstance(v, (list, tuple)) else [v]):
                    if hasattr(sub, "jaxpr"):
                        walk(sub.jaxpr if hasattr(sub.jaxpr, "eqns") else sub.jaxpr.jaxpr, prims)
                    elif hasattr(sub, "eqns"):
                        walk(sub, prims)
        return prims
    # the walk sees a library solve (so a renamed or wrapped solver primitive fails here, not silently below)
    assert walk(jax.make_jaxpr(jnp.linalg.solve)(jnp.eye(3), jnp.ones(3)).jaxpr, set()) & solver
    assert not walk(jax.make_jaxpr(lambda h, m: helix._circle(h, m, s))(hit, jnp.ones(8, bool)).jaxpr, set()) & solver


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_helix_mtm_matches_the_matmuls_and_reduces_only_in_float32_on_a_cpu(precision, monkeypatch):
    """helix._mtm (the circle fits' normal equations as reductions): L^T R and L^T r of the matmuls to the rounding
    of a sum, with zero-weight rows, under jit and vmap. The circle fit (_circle: algebraic fit and Gauss-Newton
    steps) uses it, and traces to no dot_general, only in float32 on a CPU; in float64, and with the backend reported
    as another one, it keeps main's matmuls (its dot_general)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import helix
    x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        ft = jnp.float64 if precision == "float64" else jnp.float32
        eps = float(np.finfo(np.float64 if precision == "float64" else np.float32).eps)
        rng = np.random.default_rng(13)
        B, H = 16, 72
        dx, dy = rng.uniform(-600, 600, (B, H)), rng.uniform(-600, 600, (B, H))
        rr = np.hypot(dx, dy)
        wt = np.where(rng.random((B, H)) < 0.4, 0.0, rng.uniform(1e-4, 1e-2, (B, H)))
        r = rng.normal(0, 2, (B, H))
        J = [jnp.asarray(-dx / rr, ft), jnp.asarray(-dy / rr, ft), -jnp.ones((B, H), ft)]
        wtj, rj = jnp.asarray(wt, ft), jnp.asarray(r, ft)

        def ours(j0, j1, j2, w, rv):
            return helix._mtm([j0 * w, j1 * w, j2 * w], [j0, j1, j2], rv)

        def mm(j0, j1, j2, w, rv):
            Jm = jnp.stack([j0, j1, j2], -1)
            JtW = Jm.T * w
            return JtW @ Jm, JtW @ rv

        M, v = (np.asarray(a) for a in jax.jit(jax.vmap(ours))(*J, wtj, rj))
        Mr, vr = (np.asarray(a) for a in jax.jit(jax.vmap(mm))(*J, wtj, rj))
        assert M.dtype == np.dtype(ft) and M.shape == (B, 3, 3) and v.shape == (B, 3)
        Jn = np.stack([np.asarray(a, np.float64) for a in J], -1)                    # [B, H, 3]
        wn, rn = np.asarray(wtj, np.float64), np.asarray(rj, np.float64)
        # rounding bound of a sum of H products: H eps sum |terms| (each side), against a float64 reference
        bM = 4 * H * eps * np.einsum("bha,bh,bhc->bac", np.abs(Jn), wn, np.abs(Jn)) + 1e-300
        bv = 4 * H * eps * np.einsum("bha,bh,bh->ba", np.abs(Jn), wn, np.abs(rn)) + 1e-300
        ref_M = np.einsum("bha,bh,bhc->bac", Jn, wn, Jn)
        ref_v = np.einsum("bha,bh,bh->ba", Jn, wn, rn)
        assert np.all(np.abs(M - ref_M) <= bM) and np.all(np.abs(Mr - ref_M) <= bM)
        assert np.all(np.abs(v - ref_v) <= bv) and np.all(np.abs(vr - ref_v) <= bv)
        reduce = precision == "float32" and jax.default_backend() == "cpu"
        assert helix._mtm_reduce(ft) == reduce
        hit = {k: jnp.asarray(rng.uniform(-500, 500, 24), ft) for k in ("x", "y")}
        hit.update({k: jnp.ones(24, ft) for k in ("udx", "uvar", "vvar")}, udy=jnp.zeros(24, ft),
                   uface=jnp.arange(24), nsh=jnp.ones(24, int))
        s = {"maxrpull": 5.0, "maxdr": 100.0}

        def circle_hlo():
            return jax.jit(lambda h, m: helix._circle(h, m, s)).lower(hit, jnp.ones(24, bool)).as_text()
        assert ("dot_general" in circle_hlo()) == (not reduce)
        monkeypatch.setattr(jax, "default_backend", lambda: "gpu")      # another backend keeps the matmuls
        assert not helix._mtm_reduce(ft) and "dot_general" in circle_hlo()
    finally:
        jax.config.update("jax_enable_x64", x64)


F32_SCRIPT = r'''
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import jax
from trigger.device import helix
jax.config.update("jax_enable_x64", False)          # what Chain(precision="float32") does
import jax.numpy as jnp
R, lam, cx, cy, fz0 = 250.0, 180.0, 120.0, -60.0, 0.4
z = np.linspace(-1400, 1400, 40); ph = fz0 + z / lam
x, y = cx + R * np.cos(ph), cy + R * np.sin(ph); n = len(z)
hit = {"x": jnp.asarray(x), "y": jnp.asarray(y), "z": jnp.asarray(z), "udx": jnp.ones(n), "udy": jnp.zeros(n),
       "uvar": jnp.full(n, 900.0), "vvar": jnp.full(n, 2.0), "uface": jnp.arange(n), "nsh": jnp.ones(n, int)}
s = {"maxrpull": 5.0, "maxdr": 100.0, "maxchisq": 25.0, "cradres": 20.0, "cperpres": 12.0, "minnsh": 10,
     "lmin": 30.0, "lmax": 1000.0, "lstep": 10.0, "minR": 100.0, "maxR": 600.0, "minCR": 100.0, "maxCR": 700.0,
     "minabsl": 10.0, "maxabsl": 700.0, "helicities": (-1, 1)}
f = helix._phiz(hit, s, 1.0, jnp.asarray(z), helix._circle(hit, jnp.ones(n, bool), s))
assert f["R"].dtype == jnp.float32
assert bool(f["ok"]) and abs(float(f["R"]) - R) < 0.05 and abs(float(f["lambda"]) / lam - 1) < 1e-3, f
assert float(f["nsh"]) == n
print("ok")
'''


def test_helix_fit_float32_subprocess():
    """float32 mode flips JAX's process-wide x64 flag, so it runs in its own interpreter."""
    pytest.importorskip("jax")
    import subprocess
    r = subprocess.run([sys.executable, "-c", F32_SCRIPT, str(ROOT)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


def test_digi_blocks_pack_flat_digis():
    pytest.importorskip("jax")
    pytest.importorskip("trkfastsim")
    from trigger.device import digis
    dg = {"ev": np.array([0, 0, 2, 2, 2]), "sid": np.array([5, 9, 1, 1, 300]),
          "tdc": np.arange(10).reshape(5, 2), "tot": np.arange(10, 20).reshape(5, 2), "pmp": np.arange(5) * 1.0}
    out = list(digis.blocks(dg, nev=4, size=3, events=[10, 11, 12, 13], nh=4))
    assert [(lo, n) for lo, n, _ in out] == [(0, 3), (3, 1)]
    b = out[0][2]
    assert b["valid"].sum(axis=1).tolist() == [2, 0, 3]
    assert b["sid"][2, :3].tolist() == [1, 1, 300] and b["tdc1"][0, :2].tolist() == [1, 3]
    assert b["event"].tolist() == [10, 11, 12] and out[1][2]["valid_event"].tolist() == [True, False, False]
    with pytest.raises(ValueError):
        list(digis.blocks({**dg, "sid": np.array([9, 5, 1, 1, 300])}, nev=4, size=3))


def test_binned_rows_added_to_scalar_base():
    import re
    from trigger.device import response
    edges, edges_p = [0.0, 20.0, 40.0, 1000.0], [0.0, 98.0, 1e6]
    one = np.array([[50, 100], [10, 5], [180, 200]], float)          # middle bin sparse: merges into the first
    two = np.stack([one, np.zeros((3, 2))])                          # second momentum row empty: hits-only fallback
    acc = {"apr_TrkDe_80m70p": {"1d": one, "2d": two, "helix": True}}
    base = {"apr_TrkDe_80m70p": {"hs": 0.9, "ks": 0.95}, "tpr_TrkDe_80m70p": {"ks": 0.97}}
    out = response.binned_rows(acc, edges, edges_p, 50, base)
    assert out["tpr_TrkDe_80m70p"] == {"ks": 0.97}                   # other paths keep their scalar factors
    assert base["apr_TrkDe_80m70p"] == {"hs": 0.9, "ks": 0.95}      # base not modified
    row = out["apr_TrkDe_80m70p"]
    assert row["hs"] == 0.9 and row["final"]["edges"] == [0.0, 40.0, 1000.0]
    assert row["final"]["edges_p"] == edges_p
    np.testing.assert_allclose(row["final"]["f"], [[60 / 105, 0.9], [60 / 105, 0.9]])
    sel = re.compile(response.APR_HELIX_PATHS)
    assert [p for p in ("apr_TrkDe_70", "apr_Hlx_30", "apr_TrkUe_80m70p", "apr_TC", "tpr_TrkDe_80m70p")
            if sel.search(p)] == ["apr_TrkDe_70", "apr_Hlx_30", "apr_TrkUe_80m70p"]


def test_named_responses_resolve_and_the_shipped_files_validate(tmp_path):
    import re
    from trigger.device import response
    assert response.path("ce") == response.path("dio") == response.DATA / "response_ce_dio.json"
    assert response.path("rpc") == response.DATA / "response_rpc.json"
    assert response.path("none") is None and response.load("none") == {} and response.load(None) == {}
    assert response.DEFAULT == "ce" and set(response.NAMES) == {"ce", "dio", "rpc", "none"}
    ce, rpc = response.load("ce"), response.load("rpc")
    binned = {n: sorted(p for p, r in d.items() if "final" in r) for n, d in (("ce", ce), ("rpc", rpc))}
    assert binned["ce"] == sorted(p for p in ce if re.search(response.APR_HELIX_PATHS, p)) and len(binned["ce"]) == 12
    assert binned["rpc"] == sorted(p for p in rpc if re.search(r"^(tpr|apr)_(Trk|Hlx)", p)) and len(binned["rpc"]) == 19
    # both files share the scalar rows (from CE development shards) of the paths they do not bin
    assert all(ce[p] == rpc[p] for p in ce if p not in binned["rpc"]) and set(ce) == set(rpc)
    f = tmp_path / "r.json"
    f.write_text('{"tpr_X": {"ks": 0.9}}')
    assert response.load(str(f)) == {"tpr_X": {"ks": 0.9}}
    with pytest.raises(FileNotFoundError, match="named responses"):
        response.load(str(tmp_path / "missing.json"))


def test_response_validate_rejects_malformed_rows():
    from trigger.device import response
    good = {"final": {"edges": [0, 20, 1000], "edges_p": [0, 90, 1e6], "f": [[0.5, 1.0], [0.9, 0.8]]}}
    assert response.validate({"a": good}) == {"a": good}
    bad = [{"ks": 1.2},
           {"final": {"edges": [0, 20, 1000], "f": [0.5]}},                                   # wrong length
           {"final": {"edges": [0, 20, 1000], "edges_p": [0, 90, 1e6], "f": [0.5, 1.0]}},     # rows missing
           {"final": {"edges": [0, 1000, 20], "f": [0.5, 1.0]}},                              # edges not increasing
           {"final": {"edges": [0, 20, 1000], "f": [0.5, 1.5]}}]                              # above 1
    for row in bad:
        with pytest.raises(ValueError):
            response.validate({"a": row})


def test_response_defaults_per_process(monkeypatch):
    """The generic tools default to the CE/DIO response, rpc and none by name; centuple trigger defaults to none,
    because assemble applies the on-spill trigger table by default, which replaces the response layer."""
    monkeypatch.syspath_prepend(str(ROOT / "beam"))
    from beamfastsim.centuple import __main__ as cm
    seen = []
    monkeypatch.setattr(cm, "cmd_trigger", lambda a: seen.append(a.response))
    base = ["trigger", "--digis", "d.npz", "--out", "o", "--menu", "m.fcl", "--conditions", "c.root", "--tc-mva", "t.xml"]
    cm.main(base)
    cm.main(base + ["--response", "ce"])
    assert seen == ["none", "ce"]
    pytest.importorskip("jax")
    pytest.importorskip("trkfastsim")
    from trigger.device import bench, run
    monkeypatch.setattr(run, "cmd_decide", lambda a: seen.append(a.response))
    run.main(["decide", "--dump", "a.root", "--menu", "m.fcl", "--tc-mva", "t.xml", "--output", "o.json"])
    run.main(["decide", "--dump", "a.root", "--menu", "m.fcl", "--tc-mva", "t.xml", "--output", "o.json",
              "--response", "rpc"])
    assert seen[2:] == ["ce", "rpc"]
    monkeypatch.delenv("TRIGGER_DEVICE_RESPONSE", raising=False)
    assert bench._response() == "ce"
    monkeypatch.setenv("TRIGGER_DEVICE_RESPONSE", "rpc")
    assert bench._response() == "rpc"


def test_development_runs_refuse_a_response_layer(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("trkfastsim")
    from trigger.device import run
    f = tmp_path / "dev.json"
    f.write_text('{"response": {"tpr_X": {"ks": 0.9}}, "response_spec": "ce", "stages": {}}')
    with pytest.raises(SystemExit, match="--response none"):
        run._dev_run(f)
    f.write_text('{"response": {}, "response_spec": "none", "stages": {}}')
    assert run._dev_run(f)["stages"] == {}


def _synthetic_panel_hits(E=6, H=48, seed=5):
    """Events with 0-3 helix-like hit groups at different times, padded to H; per-event panel-hit columns."""
    rng = np.random.default_rng(seed)
    cols = {k: np.zeros((E, H), np.float32) for k in ("time", "x", "y", "z", "uvar", "vvar", "wdist", "udx", "udy")}
    valid = np.zeros((E, H), bool)
    plane, face = np.zeros((E, H), np.int64), np.zeros((E, H), np.int64)
    for e in range(E):
        i = 0
        for g in range(e % 4):
            n = int(rng.integers(12, 20))
            R, lam, cx, cy, t0 = rng.uniform(200, 300), rng.uniform(150, 250), *rng.uniform(-100, 100, 2), 600 + 300 * g
            z = np.sort(rng.uniform(-1500, 1500, n))
            ph_ = rng.uniform(0, 6) + z / lam
            sl = slice(i, i + n)
            cols["x"][e, sl], cols["y"][e, sl], cols["z"][e, sl] = cx + R * np.cos(ph_), cy + R * np.sin(ph_), z
            cols["time"][e, sl] = t0 + z / (0.6 * 299.792458) + rng.normal(0, 5, n)
            plane[e, sl] = np.arange(n) % 36
            face[e, sl] = np.arange(n) % 2
            valid[e, sl] = True
            i += n
        noise = slice(i, min(H, i + 5))
        cols["time"][e, noise] = rng.uniform(500, 1700, noise.stop - noise.start)
        cols["x"][e, noise], cols["y"][e, noise] = rng.uniform(-600, 600, (2, noise.stop - noise.start))
        valid[e, noise] = True
    cols["uvar"][:] = 900.0
    cols["vvar"][:] = 2.0
    cols["udx"][:] = 1.0
    cols["wdist"][:] = 3.0
    return dict(cols, valid=valid, plane=plane, face=face, ncombo=valid.astype(np.int64),
                flag=np.where(valid, 1 << 10, 0).astype(np.uint32))


def _assert_helix_close(got, ref, key, hs, rtol):
    """One helix quantity of the device fit where the two paths sum over different slot layouts (the gathered pairs),
    so a reduction may round differently: floats agree to rtol, counts and flags are equal. The divisions are IEEE
    (helix._div), so only the reduction order differs, and the phi-z line is fitted about its weighted mean z, so
    lambda (and p, nloops, tandip) round relative to their values. A difference of nearly equal terms rounds relative
    to its terms, not to its value: chi2xy and chi2zphi are means of terms bounded by maxrpull^2 and maxchisq (on the
    noise-free synthetic hits they cancel to 1e-11 - 1e-7), d0 = rcent - R is bounded by R; their atol is rtol times
    that bound."""
    if not np.issubdtype(got.dtype, np.floating):
        np.testing.assert_array_equal(got, ref, err_msg=key)
        return
    scale = {"chi2xy": hs["maxrpull"] ** 2, "chi2zphi": hs["maxchisq"]}.get(key, 0.0)
    if key == "d0":
        scale = hs["maxR"]
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=rtol * scale, err_msg=key)


def test_compact_clusters_and_helices_match_the_one_call_path():
    """chain compact path: time-cluster refinement and helices on the occupied (event, cluster) pairs only give the
    same clusters and helices (bit for bit where a consumer reads them) as the vmapped one-call path."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    from trigger.device import chain, helix, timecluster
    rng = np.random.default_rng(2)
    net = {"act": "sigmoid", "norm": False, "offset": np.zeros(7, np.float32), "scale": np.ones(7, np.float32),
           "layers": [rng.normal(0, 0.3, (8, 4)).astype(np.float32), rng.normal(0, 0.3, (5, 1)).astype(np.float32)]}
    s = {"tmin": 400.0, "tmax": 1800.0, "tbin": 10.0, "ymin": 3.0, "npeak": 1, "maxdt": 30.0, "minnhits": 5,
         "maxdphi": 2.0, "minkeep": 0.1, "minadd": 0.9, "pitch": 0.6, "prefilter": True, "refine": True,
         "recover": True}
    hs = {"maxrpull": 5.0, "maxdr": 100.0, "maxchisq": 25.0, "cradres": 20.0, "cperpres": 12.0, "minnsh": 5,
          "lmin": 30.0, "lmax": 1000.0, "lstep": 10.0, "minR": 100.0, "maxR": 600.0, "minCR": 0.0, "maxCR": 700.0,
          "minabsl": 10.0, "maxabsl": 700.0, "helicities": (-1, 1)}
    fz = np.linspace(-1500, 1500, 72)
    ph = {k: jnp.asarray(v) for k, v in _synthetic_panel_hits().items()}
    full = jax.jit(lambda p: timecluster.time_clusters(p, s, net))(ph)
    cand = jax.jit(lambda p: timecluster.candidates(p, s))(ph)
    k = chain.pair_bucket(int(jnp.sum(cand[2])), cand[2].size)
    comp = jax.jit(lambda c: timecluster.refine_pairs(*c, s, net, k))(cand)
    v = np.asarray(full["valid"])
    assert v.any() and not v.all()
    np.testing.assert_array_equal(np.asarray(comp["valid"]), v)
    for key in ("nsh", "t0", "t0err"):
        np.testing.assert_array_equal(np.asarray(comp[key])[v], np.asarray(full[key])[v])
    np.testing.assert_array_equal(np.asarray(comp["members"]), np.asarray(full["members"]))
    hf = jax.jit(lambda p, tc: helix.helices(p, tc, hs, fz))(ph, full)
    kv = chain.pair_bucket(int(v.sum()), v.size)
    hc = jax.jit(lambda p, tc: helix.helices_pairs(p, tc, hs, fz, kv))(ph, comp)
    ok = np.asarray(hf["ok"])
    np.testing.assert_array_equal(np.asarray(hc["ok"]), ok)
    for key in hf:
        # the device helix fit (a compact fit, not a stock port) sums with plain reductions, which another batch shape
        # (here the gathered pairs) may round differently (float32 sums: 1e-7 relative); counts and flags are equal
        _assert_helix_close(np.asarray(hc[key])[ok], np.asarray(hf[key])[ok], key, hs, 1e-6)
    assert [chain.pair_bucket(n, 64) for n in (0, 16, 17, 32, 33, 64)] == [16, 16, 32, 32, 64, 64]


def test_time_cluster_order_key_leaves_the_clusters_unchanged():
    """timecluster with s["order"] (the TimeCluster hit order the mpr finder reads) gives the same clusters as without
    it, in the full, compact and pairs paths; the key is the hit index for the peak-assigned hits, above every index
    for the recovered ones (in the order they were added), and ORDER_NONE for non-members."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    from trigger.device import chain, timecluster
    rng = np.random.default_rng(2)
    net = {"act": "sigmoid", "norm": False, "offset": np.zeros(7, np.float32), "scale": np.ones(7, np.float32),
           "layers": [rng.normal(0, 0.3, (8, 4)).astype(np.float32), rng.normal(0, 0.3, (5, 1)).astype(np.float32)]}
    s = {"tmin": 400.0, "tmax": 1800.0, "tbin": 10.0, "ymin": 3.0, "npeak": 1, "maxdt": 30.0, "minnhits": 5,
         "maxdphi": 2.0, "minkeep": 0.1, "minadd": 0.9, "pitch": 0.6, "prefilter": True, "refine": True,
         "recover": True}
    so = {**s, "order": True}
    ph = {k: jnp.asarray(v) for k, v in _synthetic_panel_hits().items()}
    H = ph["x"].shape[1]
    ref = jax.jit(lambda p: timecluster.time_clusters(p, s, net))(ph)
    full = jax.jit(lambda p: timecluster.time_clusters(p, so, net))(ph)
    cand = jax.jit(lambda p: timecluster.candidates(p, so))(ph)
    k = chain.pair_bucket(int(jnp.sum(cand[2])), cand[2].size)
    comp = jax.jit(lambda c: timecluster.refine_pairs(*c, so, net, k))(cand)
    pairs = jax.jit(lambda p: timecluster.time_clusters_multi_pairs(p, [so], net, K=ph["x"].shape[0] * 8))(ph)[0]
    assert "order" not in ref
    v = np.asarray(ref["valid"])
    for got in (full, comp, pairs):
        for key in ("valid", "members"):
            np.testing.assert_array_equal(np.asarray(got[key]), np.asarray(ref[key]))
        for key in ("nsh", "t0", "t0err"):                      # read only where valid
            np.testing.assert_array_equal(np.asarray(got[key])[v], np.asarray(ref[key])[v])
        np.testing.assert_array_equal(np.asarray(got["order"]), np.asarray(full["order"]))
    mem, key = np.asarray(full["members"]), np.asarray(full["order"])
    assert ((key < timecluster.ORDER_NONE) == mem).all()
    idx = np.broadcast_to(np.arange(H), key.shape)
    assert mem.any() and ((key == idx) | (key >= H) | ~mem).all()
    rec = key[mem & (key >= H)]
    assert len(np.unique(rec)) == len(rec)                       # recovered hits: distinct keys in add order


def test_pair_paths_match_the_batched_multi_path():
    """chain pairs path (the default): cluster refinement and helix fits on the gathered (producer, event, slot) pairs
    give the same clusters as the batched multi path, bit for bit where a consumer reads them, and the same helices as
    the per-set fit (flags and counts equal, quantities to rounding: the pairs' lambda scan sums fewer slots), at each
    pair capacity tier and when the pairs do not fit (then the full batched path runs in the same call, bit for bit).
    The batched helices_multi (pairs off) fuses differently: its helix quantities agree with the per-set fit to
    rounding (float64: 1 ulp in the momentum)."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    from trigger.device import helix, timecluster
    rng = np.random.default_rng(3)
    net = {"act": "sigmoid", "norm": False, "offset": np.zeros(7, np.float32), "scale": np.ones(7, np.float32),
           "layers": [rng.normal(0, 0.3, (8, 4)).astype(np.float32), rng.normal(0, 0.3, (5, 1)).astype(np.float32)]}
    s = {"tmin": 400.0, "tmax": 1800.0, "tbin": 10.0, "ymin": 3.0, "npeak": 1, "maxdt": 30.0, "minnhits": 5,
         "maxdphi": 2.0, "minkeep": 0.1, "minadd": 0.9, "pitch": 0.6, "prefilter": True, "refine": True,
         "recover": True}
    ss = [s, {**s, "pitch": -0.63}]
    hs = {"maxrpull": 5.0, "maxdr": 100.0, "maxchisq": 25.0, "cradres": 20.0, "cperpres": 12.0, "minnsh": 5,
          "lmin": 30.0, "lmax": 1000.0, "lstep": 10.0, "minR": 100.0, "maxR": 600.0, "minCR": 0.0, "maxCR": 700.0,
          "minabsl": 10.0, "maxabsl": 700.0, "helicities": (-1, 1)}
    fz = np.linspace(-1500, 1500, 72)
    ph = {k: jnp.asarray(v) for k, v in _synthetic_panel_hits().items()}
    ref = jax.jit(lambda p: timecluster.time_clusters_multi(p, ss, net))(ph)
    E, C = ref[0]["valid"].shape
    assert sum(int(np.asarray(r["valid"]).sum()) for r in ref) > 1
    href = [jax.jit(lambda p, t: helix.helices(p, t, hs, fz))(ph, r) for r in ref]      # per-set fit
    hmulti = jax.jit(lambda p, t: helix.helices_multi(p, t, hs, fz))(ph, ref)
    for r, m in zip(href, hmulti):
        ok = np.asarray(r["ok"])
        np.testing.assert_array_equal(np.asarray(m["ok"]), ok)
        for key in r:
            np.testing.assert_allclose(np.asarray(m[key])[ok], np.asarray(r[key])[ok], rtol=1e-12, atol=0)
    nv = sum(int(np.asarray(r["valid"]).sum()) for r in ref)
    # helix capacity tiers K x (1, 2, 4): every pair (clipped), 2K, 4K, a capacity equal to the count, the full branch
    seen = set()
    for K, tK in ((len(ss) * E * C, len(ss) * E * C), (-(-nv // 2), 1), (-(-nv // 4), 1), (nv, 1), (1, 1)):
        got = jax.jit(lambda p: timecluster.time_clusters_multi_pairs(p, ss, net, tK))(ph)  # pairs; then the full branch
        for r, g in zip(ref, got):
            v = np.asarray(r["valid"])
            assert v.any()
            np.testing.assert_array_equal(np.asarray(g["valid"]), v)
            for key in ("nsh", "t0", "t0err", "members"):
                np.testing.assert_array_equal(np.asarray(g[key])[v], np.asarray(r[key])[v])
        ks = sorted({min(K * t, len(ss) * E * C) for t in helix.PAIR_TIERS})
        hbranch = sum(k < nv for k in ks)                        # branch len(ks) is the full path
        seen.add("full" if hbranch == len(ks) else hbranch)
        hgot = jax.jit(lambda p, t: helix.helices_multi_pairs(p, t, hs, fz, K))(ph, got)
        for r, g in zip(href, hgot):
            ok = np.asarray(r["ok"])
            np.testing.assert_array_equal(np.asarray(g["ok"]), ok)
            for key in r:
                # the gathered pairs scan lambda on the XY-selected hits only (as helices_pairs): the same fit,
                # its sums over fewer slots may round differently (float32: 1e-7 relative); counts and flags are equal.
                # Not tighter in float64: residual sums near zero (1e-12 here) cancel, so they round relative to their
                # terms (5e-8 relative seen in float64)
                a_, b_ = np.asarray(g[key])[ok], np.asarray(r[key])[ok]
                if hbranch < len(ks):
                    _assert_helix_close(a_, b_, key, hs, 1e-6)
                else:
                    np.testing.assert_array_equal(a_, b_)
    assert seen == {0, 1, 2, "full"} or (nv <= 4 and seen >= {0, 1})


def _group_reference(h, s, maxn=8):
    """The stock CombineStrawHits loop (TestFlag on), one event at a time, hit by hit: owner seed per hit."""
    E, H = h["valid"].shape
    owner = np.full((E, H), -1)
    dead = 1 << 23
    for e in range(E):
        n = int(h["valid"][e].sum())
        good = [((h["flag"][e, i] & s["sel"]) == s["sel"]) and not (h["flag"][e, i] & (s["mask"] | dead)) for i in range(n)]
        used = [False] * n
        for i in range(n):
            if used[i]:
                continue
            used[i] = True
            if not good[i]:
                continue
            owner[e, i], k = i, 1
            for j in range(i + 1, n):
                if used[j]:
                    continue
                if h["upanel"][e, j] != h["upanel"][e, i]:
                    break
                if abs(int(h["straw"][e, j]) - int(h["straw"][e, i])) > s["maxds"] or not good[j]:
                    continue
                if abs(h["time"][e, i] - h["time"][e, j]) > s["maxdt"]:
                    continue
                if abs(h["wdist"][e, i] - h["wdist"][e, j]) / np.sqrt(h["uvar"][e, i] + h["uvar"][e, j]) > s["maxwdchi"]:
                    continue
                if k >= maxn:
                    continue
                used[j], owner[e, j], k = True, i, k + 1
    return owner


def test_panel_group_matches_per_hit_loop():
    pytest.importorskip("jax")
    pytest.importorskip("trkfastsim")
    import jax.numpy as jnp
    from trigger.device import hits
    rng = np.random.default_rng(7)
    E, H = 12, 32
    n = rng.integers(0, H + 1, E)
    valid = np.arange(H)[None, :] < n[:, None]
    panel = np.sort(rng.integers(0, 4, (E, H)), axis=1)                     # few panels: long runs
    straw = rng.integers(0, 12, (E, H))
    sid = np.where(valid, (panel << 7) | straw, 0)
    order = np.argsort(np.where(valid, sid, 1 << 20), axis=1, kind="stable")
    sid = np.take_along_axis(sid, order, axis=1)
    flag = np.where(rng.random((E, H)) < 0.9, 1 << 3, 0).astype(np.uint32)
    h = {"valid": valid, "upanel": (sid >> 10) * 6 + ((sid & 0x380) >> 7), "straw": sid & 0x7F, "flag": flag,
         "time": rng.normal(100, 30, (E, H)).astype(np.float32), "wdist": rng.normal(0, 80, (E, H)).astype(np.float32),
         "uvar": np.full((E, H), 900.0, np.float32)}
    s = {"sel": 1 << 3, "mask": 0, "maxds": 3, "maxdt": 45.0, "maxwdchi": 5.0}
    got = np.asarray(hits._group({k: jnp.asarray(v) for k, v in h.items()}, s))
    np.testing.assert_array_equal(np.where(valid, got, -1), _group_reference(h, s))


def test_packed_results_unpack_to_the_same_arrays():
    """chain.pack / unpack: decisions and stage arrays of mixed dtypes and shapes, stacked on the device under jit,
    come back on the host as the same dicts, bit for bit; and the KalSeedFilter draw at pass probability 1 is
    skipped because a uniform draw in [0, 1) is always below 1."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    from trigger.device import chain, paths
    rng = np.random.default_rng(4)
    E, C = 16, 4
    out = {f"p{i}": jnp.asarray(rng.random(E) < 0.5) for i in range(3)}
    aux = {"p0:tc": jnp.asarray(rng.random(E) < 0.5), "p0:tcnsh": jnp.asarray(rng.integers(0, 50, E)),
           "p0:help": jnp.asarray(rng.normal(100, 5, E)), "p0:hsmask": jnp.asarray(rng.random((E, C)) < 0.5),
           "p0:fcent": jnp.asarray(rng.normal(0, 1, (E, C))), "p1:fcent": jnp.asarray(rng.normal(0, 1, (E, C)))}
    layout = chain.pack_layout(out, aux)
    assert len(layout) == 5                      # bool, int, float [E]; bool, float [E, C]
    arrs = jax.device_get(jax.jit(lambda o, a: chain.pack(o, a, layout))(out, aux))
    o2, a2 = chain.unpack(arrs, layout)
    assert sorted(o2) == sorted(out) and sorted(a2) == sorted(aux)
    for src, got in ((out, o2), (aux, a2)):
        for k, v in src.items():
            assert got[k].dtype == v.dtype
            np.testing.assert_array_equal(got[k], np.asarray(v))
    ev = jnp.arange(200_000)
    assert float(jnp.max(paths.draw(ev, 7))) < 1.0


def _stc_reference(times, nsh, tstep, twin, minnsh, minngood=1, diag=None):
    """The stock SimpleTimeCluster::findClusters walk of Offline v13_52_00 (SimJob MDC2025bj) at the trigger settings
    (useTimeStep, no time window in the walk, TestFlag false, no non-noise bits: every hit is non-noise), one event:
    the nStrawHits of every cluster it writes. diag["v13_41_extra"] counts the clusters v13_41_01's walk added at the
    last hit of a run (it restarted there, Offline#2211)."""
    order = sorted(range(len(times)), key=lambda i: (times[i], i))
    t = [float(times[i]) for i in order]
    n = [int(nsh[i]) for i in order]
    out, nxt = [], 0
    start = 0
    while start < len(t):
        start_time = t[start]
        count = nonnoise = n[start]
        end = start
        while end + 1 < len(t):
            tt = t[end + 1]
            if tt - t[end] > tstep:
                break
            if tt < start_time:
                break
            end += 1
            count += n[end]
            nonnoise += n[end]
        nxt = end + 1
        if diag is not None and end > start and n[end] >= minnsh:
            diag["v13_41_extra"] = diag.get("v13_41_extra", 0) + 1
        if not (t[end] - start_time > twin) and count >= minnsh and nonnoise >= minngood:
            out.append(count)
        start = nxt
    return sorted(out)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("minngood", [1, 6])
def test_simple_time_clusters_match_the_stock_walk(minngood, x64):
    """simpletc.clusters: the same clusters (by straw-hit count) as the v13_52_00 stock walk: no hit shared between
    clusters (v13_41_01's second cluster at the last hit of a run is gone, Offline#2211), minNGoodStrawHits, and the
    runs dropped for their time span; float32 and float64 chain inputs."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import simpletc
    rng = np.random.default_rng(11)
    E, H = 40, 48
    nv = rng.integers(0, H + 1, E)
    valid = np.arange(H)[None, :] < nv[:, None]
    # clumps of hits 0-15 ns apart, clumps 0-60 ns apart: runs of many sizes and spans around the 100 ns window
    t = np.cumsum(np.where(rng.random((E, H)) < 0.25, rng.uniform(15, 60, (E, H)), rng.uniform(0, 15, (E, H))), axis=1)
    perm = np.argsort(rng.random((E, H)), axis=1)                  # hits in arbitrary (not time) order
    t = np.take_along_axis(np.where(valid, t + 500, 0.0), perm, axis=1).astype(np.float32)
    valid = np.take_along_axis(valid, perm, axis=1)
    ncombo = rng.integers(1, 9, (E, H))
    s = simpletc.settings({"TestFlag": False, "useTimeStep": True, "useTimeWindow": False, "TimeStep": 20,
                           "TimeWindow": 100, "minNStrawHits": 2, "minNGoodStrawHits": minngood, "minNPanels": 1})
    with jax.enable_x64(x64):
        got = simpletc.clusters({"valid": jnp.asarray(valid), "time": jnp.asarray(t, jnp.float64 if x64 else jnp.float32),
                                 "ncombo": jnp.asarray(ncombo)}, s)
        gv, gn = np.asarray(got["valid"]), np.asarray(got["nsh"])
    assert gv.shape == (E, H)
    tested, diag = 0, {}
    for e in range(E):
        m = valid[e]
        ref = _stc_reference(t[e][m], ncombo[e][m], 20.0, 100.0, 2, minngood, diag)
        assert sorted(gn[e][gv[e]].tolist()) == ref, e
        tested += len(ref)
    assert tested > 100 and diag.get("v13_41_extra", 0) > 0, (tested, diag)
    # float32 times near 0: the double gap 20.01f - 0.01f = 20.0000002 > TimeStep ends the run (stock); in float32 it
    # rounds to 20.0 and would join the runs
    tz = np.array([[0.01, 0.01, 20.01, 20.01]], np.float32)
    assert float(tz[0, 2] - tz[0, 0]) == 20.0 and float(tz[0, 2]) - float(tz[0, 0]) > 20.0
    with jax.enable_x64(x64):
        got = simpletc.clusters({"valid": jnp.ones((1, 4), bool), "time": jnp.asarray(tz),
                                 "ncombo": jnp.ones((1, 4), jnp.int32)}, s if minngood == 1 else {**s, "minngood": 1})
        assert got["nsh"].dtype == jnp.int32
        assert sorted(np.asarray(got["nsh"])[np.asarray(got["valid"])].tolist()) == [2, 2]
    with pytest.raises(ValueError):
        simpletc.settings({"TestFlag": True, "useTimeStep": True, "TimeStep": 20, "TimeWindow": 100, "minNStrawHits": 2})


def _lumi_reference(reached, run, subrun, freq, first):
    out, count, first_flag, prev = [], 0, True, None
    for r, ru, su in zip(reached, run, subrun):
        if prev is not None and (ru, su) != prev:      # endSubRun: the counter and the first-event flag restart
            count, first_flag = 0, True
        prev = (ru, su)
        if not r:
            out.append(False)
            continue
        count += 1
        ret = freq > 0 and count % freq == 0
        if ret:
            count = 0
        ret = ret or (first and first_flag)
        first_flag = False
        out.append(ret)
    return out


def test_prescale_digi_and_lumi_filters():
    """PrescaleEvent (event number modulo the factor of the event's mode), DigiFilter on the straw digi count, and the
    host LumiStreamFilter counter against a per-event reference of the stock filter."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import paths
    ev = np.arange(1, 4001)
    spill = np.where(ev % 7 == 0, 1, 0)
    got = np.asarray(paths.prescale_pass(jnp.asarray(ev), jnp.asarray(spill), {"OffSpill": 10, "OnSpill": -1}))
    np.testing.assert_array_equal(got, (spill == 0) & (ev % 10 == 0))
    assert not np.asarray(paths.prescale_pass(jnp.asarray(ev), jnp.asarray(spill), {"OnSpill": 1}))[spill == 0].any()
    nsd = np.arange(0, 30)
    cfg = {"useStrawDigi": True, "useCaloDigi": False, "minNStrawDigi": 8, "maxNStrawDigi": 20}
    np.testing.assert_array_equal(np.asarray(paths.digi_pass(jnp.asarray(nsd), cfg)), (nsd >= 8) & (nsd <= 20))
    rng = np.random.default_rng(5)
    reached = rng.random(3000) < 0.8
    subrun = np.repeat([3, 4, 9, 4], [700, 1300, 2, 998])
    run = np.full(3000, 1430)
    for freq, first in ((7, True), (10000, True), (5, False), (0, True)):
        np.testing.assert_array_equal(paths.lumi_stream(reached, run, subrun, {"eventFreq": freq, "passFirst": first}),
                                      _lumi_reference(reached, run, subrun, freq, first))


def test_offspill_panel_hits_reuse_or_recombine():
    """hits.panel_hits_other: the CombineStrawHits result under other settings, whether the combos are reused (no hit
    changes whether it is combined) or recombined (the on-spill time window differs), bit for bit against a full
    combine of the re-flagged straw hits."""
    pytest.importorskip("jax")
    pytest.importorskip("trkfastsim")
    import jax
    import jax.numpy as jnp
    from trigger.device import hits
    rng = np.random.default_rng(13)
    E, H = 16, 32
    n = rng.integers(0, H + 1, E)
    valid = np.arange(H)[None, :] < n[:, None]
    panel = np.sort(rng.integers(0, 4, (E, H)), axis=1)
    sid = np.where(valid, (panel << 7) | rng.integers(0, 12, (E, H)), 0)
    sid = np.take_along_axis(sid, np.argsort(np.where(valid, sid, 1 << 20), axis=1, kind="stable"), axis=1)
    f32 = lambda a: np.asarray(a, np.float32)
    tdiv = np.where(rng.random((E, H)) < 0.8, 1 << hits.FLAG["tdiv"], 0)
    base = {"valid": valid, "spill": np.zeros(E, np.int64), "sid": sid, "upanel": (sid >> 10) * 6 + ((sid & 0x380) >> 7),
            "straw": sid & 0x7F, "time": f32(rng.uniform(0, 2000, (E, H))), "edep": f32(rng.uniform(0, 0.008, (E, H))),
            "wdist": f32(rng.normal(0, 80, (E, H))), "uvar": f32(np.full((E, H), 900.0)), "vvar": f32(np.full((E, H), 2.0)),
            "timevar": f32(rng.uniform(4, 30, (E, H))), "x": f32(rng.uniform(-800, 800, (E, H))),
            "y": f32(rng.uniform(-800, 800, (E, H))), "z": f32(rng.uniform(-1500, 1500, (E, H))),
            "udx": f32(np.full((E, H), 0.6)), "udy": f32(np.full((E, H), 0.8)), "flag": np.where(valid, tdiv, 0).astype(np.uint32)}
    win = {"minTOff": 0.0, "maxTOff": 100000.0, "fittype": 5}
    s_sh = {"minT": 400.0, "maxT": 1710.0, "minE": 0.0001, "maxE": 0.005, "minR": 350.0, "maxR": 750.0, **win}
    s_sh2 = {"minT": 0.0, "maxT": 100000.0, "minE": 0.0, "maxE": 1.0, "minR": 0.0, "maxR": 800.0, **win}
    cuts = {"maxdt": 45.0, "maxds": 3, "maxwdchi": 5.0, "uerr": 10.0, "checkWres": True, "minN": 1, "maxN": 8,
            "sel": 1 << hits.FLAG["timesel"], "mask": 1 << hits.FLAG["dead"], "minTOff": 0.0, "maxTOff": 100000.0}
    s_ph = {**cuts, "minT": 410.0, "maxT": 1700.0, "minE": 0.0001, "maxE": 0.005, "minR": 380.0, "maxR": 700.0}
    s_ph2 = {**cuts, "minT": 0.0, "maxT": 100000.0, "minE": 0.0, "maxE": 1.0, "minR": 0.0, "maxR": 800.0}
    for spill in (0, 1):                         # off-spill: the combos are reused; on-spill: recombined
        b = {k: jnp.asarray(v) for k, v in {**base, "spill": np.full(E, spill, np.int64)}.items()}
        sh = hits.reflag_straw_hits(b, s_sh)
        sh2 = hits.reflag_straw_hits(b, s_sh2)
        ph = hits.panel_hits(sh, s_ph)
        got = jax.jit(lambda a, p, c: hits.panel_hits_other(a, p, s_ph, c, s_ph2))(sh, ph, sh2)
        ref = hits.panel_hits(sh2, s_ph2)
        same = bool(jnp.all(hits._good(sh, s_ph) == hits._good(sh2, s_ph2)))
        assert same == (spill == 0)
        v = np.asarray(ref["valid"])
        np.testing.assert_array_equal(np.asarray(got["valid"]), v)
        for k in ref:
            np.testing.assert_array_equal(np.asarray(got[k])[v], np.asarray(ref[k])[v], err_msg=f"spill {spill} {k}")



MPR_CFG = {"CaloClusterMinE": 30, "CaloClusterWeight": 5, "ClusteringMinBin": 30, "ClusteringPhiBin": 0.1,
           "DPDZStep": 25, "FitCircleStrategy": "ChiSquared", "Helicities": [-1, 1], "MaxChi2Hit": 50,
           "MaxDPDZSlope": 350, "MaxDPhiHelFit": 0.7, "MaxDPhiHelInit": 1, "MaxDTHelFit": 25, "MaxRadCircle": 350,
           "MinDPDZSlope": 150, "MinDRCircle": 40, "MinDXY2Circle": 1600, "MinDZTrk": 1500, "MinRadCircle": 150,
           "MinStrawHits": 10, "NMaxTrkIter": 3, "TargetCon": False, "TargetRadius": 150, "maxEDepAvg": 2.5e-3}


def _mpr_cluster(rng, L, helices, order="tc"):
    """Synthetic time cluster: hits on `helices` (cx, cy, R, lambda, fz0) at the plane faces, plus noise, in a
    TimeCluster-like order: by panel with some hits moved to the end (recovered hits), or random."""
    zf = np.linspace(-1500, 1500, 72)
    rows = []
    for cx, cy, R, lam, fz0 in helices:
        for z in zf:
            if rng.random() < 0.35:
                continue
            ph = fz0 + z / lam
            rows.append((cx + R * np.cos(ph) + rng.normal(0, 2), cy + R * np.sin(ph) + rng.normal(0, 2), z,
                         600 + z / 250 + rng.normal(0, 3)))
    for _ in range(rng.integers(0, 6)):
        rows.append((rng.uniform(-600, 600), rng.uniform(-600, 600), rng.choice(zf), rng.uniform(500, 1600)))
    rows = rows[:L]
    n = len(rows)
    x, y, z, t = (np.array([r[k] for r in rows], np.float32) for k in range(4))
    plane = np.searchsorted(zf, z) // 2
    panel = ((np.arctan2(y, x) + np.pi) / (np.pi / 3)).astype(int) % 6
    upanel = plane * 6 + panel
    if order == "random":
        o = rng.permutation(n)
    else:
        o = np.lexsort((np.arange(n), upanel))
        tail = rng.random(n) < 0.2
        o = np.concatenate([o[~tail[o]], o[tail[o]]])
    pad = lambda a, v: np.concatenate([a[o], np.full(L - n, v, a.dtype)])
    ang = rng.uniform(0, np.pi, n)
    h = {"x": pad(x, 0), "y": pad(y, 0), "z": pad(z, 0), "time": pad(t, 0),
         "nsh": pad(rng.integers(1, 4, n).astype(np.int32), 0), "uvar": pad(rng.uniform(100, 900, n).astype(np.float32), 1),
         "vvar": pad(rng.uniform(2, 30, n).astype(np.float32), 1), "udx": pad(np.cos(ang).astype(np.float32), 1),
         "udy": pad(np.sin(ang).astype(np.float32), 0), "edep": pad(rng.uniform(5e-4, 2e-3, n).astype(np.float32), 0),
         "upanel": pad(upanel.astype(np.int32), 1 << 20)}
    return h, np.arange(L) < n


def test_mpr_stock_sort_matches_libstdcxx():
    """mpr._stock_sort (the device std::sort) gives the selected slots in the order of the reference's libstdc++
    introsort transcription (itself checked against GCC 14), below and above the 16-element threshold."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    sys_path = str(Path(__file__).parent)
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    import mpr_reference as ref
    from trigger.device import mpr
    rng = np.random.default_rng(5)
    L, N = 64, 400
    keys = rng.integers(0, rng.integers(2, 40, N)[:, None], (N, L)).astype(np.int32)
    sel = rng.random((N, L)) < rng.uniform(0.1, 1.0, N)[:, None]
    perm, n, fb = jax.jit(jax.vmap(mpr._stock_sort))(jnp.asarray(keys), jnp.asarray(sel))
    perm, n, fb = map(np.asarray, (perm, n, fb))
    assert not fb.any()
    for k in range(N):
        want = ref.std_sort([int(i) for i in np.flatnonzero(sel[k])], lambda i, j: keys[k, i] < keys[k, j])
        assert int(n[k]) == len(want) and perm[k, :n[k]].tolist() == want, k
    assert (np.sum(sel, axis=1) > 16).sum() > 100


@pytest.mark.parametrize("x64", [False, True])
def test_mpr_stock_sort_heap_fallback_matches_libstdcxx(x64):
    """mpr._stock_sort past the introsort depth limit: McIlroy's adversary keys, tie-heavy keys and the TimeCluster
    pattern (panel-sorted hits with a recovered hit appended, which drives median-of-three introsort to its depth
    limit: cosmic event 1430|9332|367704 sorts so in each finder iteration) make libstdc++ heap sort a range; the
    device order equals the transcription's slot for slot, and `heap` says when a range was heap sorted."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    sys_path = str(Path(__file__).parent)
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    import mpr_reference as ref
    from test_trigger_device_aprhelix import _antiqsort
    from trigger.device import mpr
    rng = np.random.default_rng(29)
    L = 128
    cases = []
    for n in (40, 64, 100, 128):
        key = np.full(L, 1 << 20, np.int32)
        key[:n] = np.asarray(_antiqsort(n), np.int32)
        sel = np.arange(L) < n
        cases.append((key, sel))
    for n in (20, 57, 90, 120):
        key = rng.integers(0, 6, L).astype(np.int32)
        sel = np.zeros(L, bool)
        sel[rng.choice(L, n, replace=False)] = True
        cases.append((key, sel))
    for n in (40, 61, 84, 127):                   # TimeCluster order: by panel (2-4 hits each), a recovered hit last
        run = np.sort(rng.choice(np.arange(5, 216), n - 1)).astype(np.int32)
        key = np.full(L, 1 << 20, np.int32)
        key[:n] = np.concatenate([run, [rng.integers(0, 5)]])
        cases.append((key, np.arange(L) < n))
    with jax.enable_x64(x64):
        fn = jax.jit(mpr._stock_sort)
        heaps = 0
        for key, sel in cases:
            d = {}
            want = ref.std_sort([int(i) for i in np.flatnonzero(sel)], lambda a, b: key[a] < key[b], d)
            perm, n, heap = jax.device_get(fn(jnp.asarray(key), jnp.asarray(sel)))
            assert int(n) == len(want) and [int(i) for i in perm[:len(want)]] == want
            assert bool(heap) == (d.get("heap_sort", 0) > 0)
            heaps += int(bool(heap))
    assert heaps >= 2, heaps


def test_mpr_cluster_matches_the_stock_walk():
    """mpr._cluster (the RobustMultiHelixFinder port on one time cluster) against the literal transcription of the
    stock findHelicesInTC: per track iteration, kept or not, helicity, straw hits and hit set equal, and the circle
    and slope parameters bit for bit (the port keeps the stock float / double steps and fuses no multiply-add)."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    sys_path = str(Path(__file__).parent)
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    import mpr_reference as ref
    from trigger.device import mpr
    s = mpr.settings(MPR_CFG)
    rng = np.random.default_rng(21)
    L = 48
    cases = []
    for c in range(12):
        hel = 1 if c % 2 else -1
        hx = [(rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(200, 320), hel * rng.uniform(170, 300),
               rng.uniform(0, 6))]
        if c % 4 == 3:                                                  # a second track in the cluster
            hx.append((rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(200, 320), -hel * 220.0, 1.0))
        cases.append(_mpr_cluster(rng, L, hx, order="random" if c % 3 == 0 else "tc"))
    hs = {k: jnp.asarray(np.stack([c[0][k] for c in cases])) for k in cases[0][0]}
    ms = jnp.asarray(np.stack([c[1] for c in cases]))

    def one(h, m):
        with mpr.strict(h["upanel"]):
            return mpr._cluster(h, m, s)
    got = jax.tree.map(np.asarray, jax.jit(jax.vmap(one))(hs, ms))
    assert not got["fallback"].any()
    kept = 0
    for c, (h, m) in enumerate(cases):
        want = ref.find_helices_in_tc(h, list(np.flatnonzero(m)), s)
        want += [None] * (s["niter"] - len(want))
        for it, w in enumerate(want):
            assert bool(got["ok"][c, it]) == (w is not None), (c, it)
            if w is None:
                continue
            kept += 1
            assert int(got["hel"][c, it]) == w["hel"] and int(got["nsh"][c, it]) == w["nsh"], (c, it)
            assert sorted(np.flatnonzero(got["mask"][c, it]).tolist()) == w["hits"], (c, it)
            for k in ("x", "y", "r", "fa", "fb"):
                g, r = np.float32(got[{"x": "cx", "y": "cy"}.get(k, k)][c, it]), np.float32(w[k])
                assert g == r, f"{c} {it} {k}: {g!r} != {r!r}"
    assert kept >= 6


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.pr_params("True")
def test_mpr_large_clusters_see_all_their_hits(monkeypatch, x64):
    """mpr._clusters routes each time cluster by its hit count: up to the first of CLUSTER_TIERS batched, larger ones
    one at a time in the smallest tier that holds them, so a cluster larger than the batched slots still matches the
    stock walk on all its hits (stock has no limit); one past the last tier keeps its first hits and is counted in
    overflow. Small tiers here (16, 32, 48) stand for (64, 128, 256); float32 and float64 chain inputs."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    sys_path = str(Path(__file__).parent)
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    import mpr_reference as ref
    from trigger.device import mpr
    monkeypatch.setattr(mpr, "CLUSTER_TIERS", (16, 32, 48))
    s = mpr.settings(MPR_CFG)
    rng = np.random.default_rng(53)
    sizes = [(14, 45), (30, 60), (40, 12)]                              # per event: its two clusters' hit counts
    E, C, H = len(sizes), 2, 112
    keys = ("x", "y", "z", "time", "nsh", "uvar", "vvar", "udx", "udy", "edep", "upanel")
    h = {k: np.zeros((E, H), np.float32 if k not in ("nsh", "upanel") else np.int32) for k in keys}
    h["upanel"][:] = 1 << 20
    mem = np.zeros((E, C, H), bool)
    order = np.zeros((E, C, H), np.int64)
    want = {}
    for e, sz in enumerate(sizes):
        at = 0
        for c, n in enumerate(sz):
            hel = 1 if (e + c) % 2 else -1
            while True:                                             # two tracks for the larger clusters
                hs = [(rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(200, 320),
                       sg * hel * rng.uniform(170, 300), rng.uniform(0, 6)) for sg in ((1, -1) if n > 36 else (1,))]
                hx, m = _mpr_cluster(rng, n, hs)
                if m.all():
                    break
            for k in keys:
                h[k][e, at:at + n] = hx[k]
            mem[e, c, at:at + n] = True
            order[e, c, at:at + n] = np.arange(n) * 3 + 7               # the TimeCluster order: slot order
            local = {k: h[k][e] for k in keys}
            want[e, c] = ref.find_helices_in_tc(local, list(range(at, at + min(n, 48))), s)
            at += n
    dt = jnp.float64 if x64 else jnp.float32

    def fn(h, mem, order):
        hh = {k: (v.astype(mpr.F32) if k not in ("nsh", "upanel") else v.astype(jnp.int32)) for k, v in h.items()}
        with mpr.strict(hh["upanel"]):
            cc = jax.tree.map(lambda a: jnp.broadcast_to(jnp.asarray(a), (E, C)), mpr.NO_CC)
            return mpr._clusters(hh, mem, order, cc, s)
    with jax.enable_x64(x64):
        hin = {k: jnp.asarray(v, dt if v.dtype == np.float32 else jnp.int32) for k, v in h.items()}
        per, idx, ovf, fb = jax.tree.map(np.asarray, jax.jit(fn)(hin, jnp.asarray(mem), jnp.asarray(order)))
    assert idx.shape[-1] == 48 and not fb.any()
    assert ovf.tolist() == [0, 1, 0]
    kept = 0
    for (e, c), w in want.items():
        w = w + [None] * (s["niter"] - len(w))
        for it, r in enumerate(w):
            assert bool(per["ok"][e, c, it]) == (r is not None), (e, c, it)
            if r is None:
                continue
            kept += 1
            got = sorted(idx[e, c][np.flatnonzero(per["mask"][e, c, it])].tolist())
            assert int(per["hel"][e, c, it]) == r["hel"] and int(per["nsh"][e, c, it]) == r["nsh"], (e, c, it)
            assert got == r["hits"], (e, c, it)
            for k in ("x", "y", "r", "fa", "fb", "fbt"):
                g, q = np.float32(per[{"x": "cx", "y": "cy"}.get(k, k)][e, c, it]), np.float32(r[k])
                assert g == q, f"{e} {c} {it} {k}: {g!r} != {q!r}"
    assert kept >= 4


def test_mpr_cluster_with_calo_cluster_matches_the_stock_walk():
    """As test_mpr_cluster_matches_the_stock_walk, with the time cluster's calo cluster in the finder where stock uses
    it (energyDep > CaloClusterMinE: the circle's and helix's straw-hit counts with CaloClusterWeight, init_dzdp's
    count, the z-phi and z-t fits): calo clusters on the helix at the calorimeter z, off it, and below the energy cut."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    sys_path = str(Path(__file__).parent)
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    import mpr_reference as ref
    from trigger.device import mpr
    s = mpr.settings(MPR_CFG)
    rng = np.random.default_rng(37)
    L = 48
    cases, ccs = [], []
    for c in range(16):
        hel = 1 if c % 2 else -1
        cx, cy, R, lam, fz0 = (rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(200, 320),
                               hel * rng.uniform(170, 300), rng.uniform(0, 6))
        cases.append(_mpr_cluster(rng, L, [(cx, cy, R, lam, fz0)], order="random" if c % 3 == 0 else "tc"))
        zc = 1780.0 + rng.normal(0, 30)                          # the calorimeter front face, tracker frame
        ph = fz0 + zc / lam + (0.0 if c % 4 else rng.uniform(0.5, 2.0))   # every 4th off the helix in phi
        tx, ty = cx + R * np.cos(ph) + rng.normal(0, 5), cy + R * np.sin(ph) + rng.normal(0, 5)
        ccs.append({"on": bool(c % 8 != 5), "cogx": float(tx) + 1e-3, "cogy": float(ty) - 1e-3, "tx": float(tx),
                    "ty": float(ty), "tz": float(zc), "time": np.float32(600 + zc / 250 + rng.normal(0, 1))})
    hs = {k: jnp.asarray(np.stack([c[0][k] for c in cases])) for k in cases[0][0]}
    ms = jnp.asarray(np.stack([c[1] for c in cases]))
    cs = {k: jnp.asarray(np.array([c[k] for c in ccs])) for k in ccs[0]}
    cs["time"] = cs["time"].astype(jnp.float32)

    def one(h, m, cc):
        with mpr.strict(h["upanel"]):
            return mpr._cluster(h, m, s, cc)
    got = jax.tree.map(np.asarray, jax.jit(jax.vmap(one))(hs, ms, cs))
    kept = with_calo = 0
    for c, (h, m) in enumerate(cases):
        want = ref.find_helices_in_tc(h, list(np.flatnonzero(m)), s, ccs[c])
        want += [None] * (s["niter"] - len(want))
        for it, w in enumerate(want):
            assert bool(got["ok"][c, it]) == (w is not None), (c, it)
            if w is None:
                continue
            kept += 1
            with_calo += ccs[c]["on"]
            assert int(got["hel"][c, it]) == w["hel"] and int(got["nsh"][c, it]) == w["nsh"], (c, it)
            assert sorted(np.flatnonzero(got["mask"][c, it]).tolist()) == w["hits"], (c, it)
            for k in ("x", "y", "r", "fa", "fb", "fbt"):
                g, r = np.float32(got[{"x": "cx", "y": "cy"}.get(k, k)][c, it]), np.float32(w[k])
                assert g == r, f"{c} {it} {k}: {g!r} != {r!r}"
    assert kept >= 8 and with_calo >= 5


def test_mpr_merge_with_calo_clusters_matches_merge_helices():
    """mpr._merge against the MergeHelices list-erase loop: overlapping seeds from time clusters with and without a
    calo cluster (UseCalo: the seed with one wins before the straw-hit counts and chi-squared), UseCalo false, and no
    calo information (every seed without one)."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    sys_path = str(Path(__file__).parent)
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    import mpr_reference as ref
    from trigger.device import mpr
    rng = np.random.default_rng(41)
    H, n = 48, 10
    checked = calo_decided = 0
    for t in range(60):
        nsh = rng.integers(1, 3, H)
        base = rng.random(H) < 0.6
        masks = np.stack([base ^ (rng.random(H) < rng.uniform(0.0, 0.4)) for _ in range(n)])
        chi = rng.uniform(0, 20, n).astype(np.float32)
        hc = rng.random(n) < 0.4
        ok = rng.random(n) < 0.85
        for usecalo, hcin in ((True, hc), (False, hc), (True, None)):
            ms = {**mpr.merge_settings({"deltanh": int(rng.integers(2, 8))}), "usecalo": usecalo}
            got = jax.jit(lambda m, c, o, hh: mpr._merge({"nsh": jnp.asarray(nsh)}, o, m, c, ms, hh))(
                jnp.asarray(masks), jnp.asarray(chi), jnp.asarray(ok), None if hcin is None else jnp.asarray(hcin))
            want = ref.merge_helices(nsh, masks, chi, np.zeros(n, bool) if hcin is None else hcin, ok, ms)
            assert np.flatnonzero(np.asarray(got)).tolist() == sorted(want), (t, usecalo, hcin is None)
            checked += 1
        nocalo = ref.merge_helices(nsh, masks, chi, hc, ok, {**ms, "usecalo": False})
        calo_decided += sorted(nocalo) != sorted(ref.merge_helices(nsh, masks, chi, hc, ok, {**ms, "usecalo": True}))
    assert checked == 180 and calo_decided >= 5


def _mpr_inputs(h, x64):
    import jax.numpy as jnp
    dt = jnp.float64 if x64 else jnp.float32
    return {k: jnp.asarray(v, dt if np.asarray(v).dtype == np.float32 else jnp.int32) for k, v in h.items()}


def _mpr_f32(h):
    from trigger.device import mpr
    import jax.numpy as jnp
    return {k: (v.astype(mpr.F32) if k not in ("nsh", "upanel") else v.astype(jnp.int32)) for k, v in h.items()}


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.pr_params("True")
def test_mpr_iterations_stop_as_stock_and_gather_bit_equal(x64):
    """findHelicesInTC's loop stops when fewer than MinStrawHits straw hits are left and, since Offline#2207, when
    the best helix of an iteration used no hit; the searches after the stop do not run. mpr._iterations (each
    iteration on the clusters still searching, gathered K at a time, or all in one call) equals mpr._cluster (one
    cluster, a while loop) field for field, bit for bit, for K below, at and above the live count; the kept helices
    equal the stock walk's (tests/mpr_reference.py). float32 and float64 chain inputs."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    sys.path.insert(0, str(Path(__file__).parent))
    import mpr_reference as ref
    from trigger.device import mpr
    s = mpr.settings(MPR_CFG)
    rng = np.random.default_rng(83)
    L = 48
    cases = []
    for c in range(14):
        hel = 1 if c % 2 else -1
        hx = [(rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(200, 320), hel * rng.uniform(170, 300),
               rng.uniform(0, 6))]
        if c % 3 == 0:                                                  # a second track in the cluster
            hx.append((rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(200, 320), -hel * 220.0, 1.0))
        h, m = _mpr_cluster(rng, L, hx)
        if c % 5 == 4:                  # scattered hits: the best helix uses no hit, the loop stops after one search
            k = int(m.sum())
            h["x"][:k] = rng.uniform(-700, 700, k).astype(np.float32)
            h["y"][:k] = rng.uniform(-700, 700, k).astype(np.float32)
        if c == 7:                      # fewer straw hits than MinStrawHits: no search at all
            m = m & (np.cumsum(m) <= 3)
        cases.append((h, m))
    N = len(cases)
    hs = {k: np.stack([c[0][k] for c in cases]) for k in cases[0][0]}
    ms = np.stack([c[1] for c in cases])
    with jax.enable_x64(x64):
        hin = _mpr_inputs(hs, x64)

        def one(h, m):
            with mpr.strict(h["upanel"]):
                return mpr._cluster(_mpr_f32(h), m, s)

        def gathered(h, m, K):
            with mpr.strict(h["upanel"]):
                cc = jax.tree.map(lambda a: jnp.broadcast_to(jnp.asarray(a), (N,)), mpr.NO_CC)
                return mpr._iterations(_mpr_f32(h), m, cc, jnp.ones(N, bool), s, K)
        want = jax.device_get(jax.jit(jax.vmap(one))(hin, jnp.asarray(ms)))
        for K in (1, 3, N):
            got = jax.device_get(jax.jit(lambda h, m: gathered(h, m, K))(hin, jnp.asarray(ms)))
            for k in want:
                assert np.asarray(got[k]).tobytes() == np.asarray(want[k]).tobytes(), (K, k)
    kept = stopped = 0
    for c, (h, m) in enumerate(cases):
        w = ref.find_helices_in_tc(h, list(np.flatnonzero(m)), s)
        stopped += len(w) < s["niter"]
        w += [None] * (s["niter"] - len(w))
        for it, r in enumerate(w):
            assert bool(want["ok"][c, it]) == (r is not None), (c, it)
            if r is not None:
                kept += 1
                assert sorted(np.flatnonzero(want["mask"][c, it]).tolist()) == r["hits"], (c, it)
    assert kept >= 6 and stopped >= 3


@pytest.mark.parametrize("x64", [False, True])
def test_mpr_compton_flags_wrap_at_pi(x64):
    """flagCompton (Offline#2207): the azimuth difference to the peak is wrapped at pi, so a Compton blob across
    phi = 0 is flagged on both sides (before, the hits just below 2 pi were not); the device flags equal the
    transcription's."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    sys.path.insert(0, str(Path(__file__).parent))
    import mpr_reference as ref
    from trigger.device import mpr
    s = mpr.settings(MPR_CFG)
    rng = np.random.default_rng(97)
    L = 64
    for t in range(6):
        nb = 24
        phi = np.concatenate([np.linspace(-0.06, 0.06, nb) + rng.uniform(-0.01, 0.01),
                              rng.uniform(0.5, 5.8, L - nb - 8)])
        r = rng.uniform(400, 650, phi.size)
        h = {"x": np.zeros(L, np.float32), "y": np.zeros(L, np.float32), "nsh": np.zeros(L, np.int32)}
        h["x"][:phi.size], h["y"][:phi.size] = (r * np.cos(phi)).astype(np.float32), (r * np.sin(phi)).astype(np.float32)
        h["nsh"][:phi.size] = np.where(np.arange(phi.size) < nb, 2, 1)
        proc = np.arange(L) < phi.size
        want = ref.flag_compton(h, list(np.flatnonzero(proc)), s)
        with jax.enable_x64(x64):
            hin = _mpr_inputs(h, x64)

            def fn(h, p):
                with mpr.strict(h["nsh"]):
                    return mpr._compton({k: (v.astype(mpr.F32) if k != "nsh" else v) for k, v in h.items()}, p, s)
            got = np.asarray(jax.jit(fn)(hin, jnp.asarray(proc)))
        assert set(np.flatnonzero(got).tolist()) == want, t
        blob = np.arange(phi.size) < nb
        g = got[:phi.size]
        assert g[blob & (phi < 0)].any() and g[blob & (phi > 0)].any(), t      # both sides of phi = 0


@pytest.mark.parametrize("x64", [False, True])
def test_mpr_merge_chi2_zphi_from_the_stored_hit_azimuths(x64):
    """RobustMultiHelixFinder stores each seed hit's azimuth about the helix, on the loop circleAzimuth(z) predicts
    (Offline#2200); MergeHelices' findchisq then fits (z, helixPhi), so chi2dZPhi is no longer 0. mpr._helix_phi and
    mpr._merge_chi2 equal the transcriptions (mpr_reference.helix_phi, merge_helices_reference.findchisq) bit for
    bit."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    sys.path.insert(0, str(Path(__file__).parent))
    import merge_helices_reference as MR
    import mpr_reference as ref
    from trigger.device import mpr
    ms = mpr.merge_settings({})
    rng = np.random.default_rng(101)
    n, L = 12, 40
    hs = {k: np.zeros((n, L), np.float32) for k in ("x", "y", "z", "uvar", "vvar", "udx", "udy")}
    valid = np.zeros((n, L), bool)
    par = {k: np.zeros(n, np.float32) for k in ("cx", "cy", "r", "fa", "fb")}
    for i in range(n):
        cx, cy, R = rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(200, 320)
        lam, fz0 = (1 if i % 2 else -1) * rng.uniform(170, 300), rng.uniform(-3, 3)
        h, m = _mpr_cluster(rng, L, [(cx, cy, R, lam, fz0)])
        k = int(m.sum())
        o = np.argsort(h["z"][:k], kind="stable")
        for key in hs:
            hs[key][i, :k] = h[key][:k][o]
        valid[i, :k] = True
        par["cx"][i], par["cy"][i], par["r"][i] = cx + rng.normal(0, 2), cy + rng.normal(0, 2), R + rng.normal(0, 2)
        par["fa"][i] = lam * (1 + rng.normal(0, 0.01))
        par["fb"][i] = np.float32(-fz0 * par["fa"][i])
    with jax.enable_x64(x64):
        dt = jnp.float64 if x64 else jnp.float32

        def fn(hs, valid, par):
            with mpr.strict(valid.astype(jnp.int32)):
                hh = {k: v.astype(mpr.F32) for k, v in hs.items()}
                rh = mpr._robust({k: v.astype(mpr.F32) for k, v in par.items()})
                cxy, czp = mpr._merge_chi2({**hh, "valid": valid}, rh, ms)
                return cxy, czp, mpr._helix_phi(hh, rh), rh
        cxy, czp, hphi, rh = jax.device_get(jax.jit(fn)({k: jnp.asarray(v, dt) for k, v in hs.items()},
                                                        jnp.asarray(valid), {k: jnp.asarray(v, dt) for k, v in par.items()}))
    u = lambda v: np.float32(v).view(np.uint32)
    nonzero = 0
    for i in range(n):
        idx = list(np.flatnonzero(valid[i]))
        hits = [{k: hs[k][i, j] for k in hs} for j in range(L)]
        hp = ref.helix_phi({k: hs[k][i] for k in hs}, idx, rh["rcent"][i], rh["fcent"][i], rh["lambda"][i],
                           rh["fz0"][i])
        assert [u(a) for a in hp] == [u(b) for b in hphi[i, :len(idx)]], i
        seed = {"rcent": rh["rcent"][i], "fcent": rh["fcent"][i], "radius": rh["R"][i], "hits": idx,
                "hit_copies": [{"hphi": p, "flag": 0} for p in hp]}
        wxy, wzp = MR.findchisq(seed, hits, {"scaleXY": 1.1, "scaleZPhi": 0.75}, 0)
        assert u(cxy[i]) == u(wxy) and u(czp[i]) == u(wzp), (i, cxy[i], wxy, czp[i], wzp)
        nonzero += czp[i] > 0
    assert nonzero == n


def _nominal_fz():
    """HelixTool's face z on the nominal tracker (helix.face_z without the conditions check)."""
    from trigger.device import helix
    g = helix.TRACKER_GEOM
    return np.array([[np.float32((helix.nominal_straw_z(g, p, f, 0) + helix.nominal_straw_z(g, p, f, 1)) / 2.)
                      for f in (0, 1)] for p in range(36)]).ravel().astype(np.float64)


def _live_ratio_flips_the_filter(nom, dead):
    """Merged seeds without and with dead straws (helix.faces with a live_geometry): the same seeds and nominal
    `hitratio`, `hitratio_live` only with dead straws and never below the nominal ratio, and a HelixFilter cut between
    the two that the seed fails on the nominal ratio and passes with useTrackerStatus. Returns (seeds, raised)."""
    import jax.numpy as jnp
    from trigger.device import paths
    assert "hitratio_live" not in nom and "hitratio_live" in dead
    for k in ("ok", "hitratio", "nsh", "R", "lambda"):
        assert np.array_equal(np.asarray(nom[k]), np.asarray(dead[k])), k
    ok = np.asarray(dead["ok"], bool)
    hr, hl = np.asarray(dead["hitratio"], np.float32), np.asarray(dead["hitratio_live"], np.float32)
    assert np.all(hl[ok] >= hr[ok])
    up = np.argwhere(ok & (hl > hr))
    assert len(up) > 0, (int(ok.sum()), hr[ok], hl[ok])
    e, j = up[0]
    sel = {"configured": True, "minHitRatio": float((np.float64(hr[e, j]) + np.float64(hl[e, j])) / 2)}
    cfg = {"posHelicitySelection": sel, "negHelicitySelection": sel}
    keys = ("ok", "helicity", "nsh", "pt", "chi2xy", "chi2zphi", "d0", "lambda", "nloops", "p", "hitratio",
            "hitratio_live")
    h = {k: jnp.asarray(np.asarray(dead[k])) for k in keys}
    a = np.asarray(paths.helix_pass(h, cfg))
    b = np.asarray(paths.helix_pass(h, {**cfg, "useTrackerStatus": True}))
    assert not a[e, j] and b[e, j]
    return int(ok.sum()), len(up)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.pr_params("True")
def test_mpr_dead_straws_change_the_live_hit_ratio_and_the_filter(x64):
    """Offline#2035 end to end on the mpr seeds: dead planes (every straw of planes 8-27) through helix.faces /
    live_geometry give mpr.helices a `hitratio_live` above the nominal ratio where the helix crosses them, with the
    seeds and the nominal ratio unchanged, and a HelixFilter decision that useTrackerStatus flips; float32 and float64
    chain inputs."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import helix, mpr
    s, ms = mpr.settings(MPR_CFG), mpr.merge_settings({})
    rng = np.random.default_rng(83)
    E, L = 6, 48
    rows = []
    for e in range(E):
        hel = 1 if e % 2 else -1
        rows.append(_mpr_cluster(rng, L, [(rng.uniform(-150, 150), rng.uniform(-150, 150), rng.uniform(220, 320),
                                           hel * rng.uniform(170, 300), rng.uniform(0, 6))]))
    keys = ("x", "y", "z", "time", "uvar", "vvar", "udx", "udy", "edep")
    valid = np.stack([m for _, m in rows])
    up = np.stack([np.where(m, h["upanel"], 0) for h, m in rows]).astype(np.int64)
    dt = jnp.float64 if x64 else jnp.float32
    live = np.ones((36, 6, 96), bool)
    live[8:28] = False
    fz = _nominal_fz()
    fzl = helix.faces(fz, helix.live_geometry(None, live.ravel()))
    with jax.enable_x64(x64):
        ph = {k: jnp.asarray(np.stack([h[k] for h, _ in rows]), dt) for k in keys}
        ph.update(sid=jnp.asarray(((up // 6) << 10) | ((up % 6) << 7)), ncombo=jnp.asarray(np.stack(
            [h["nsh"] for h, _ in rows])), valid=jnp.asarray(valid))
        tc = {"valid": jnp.ones((E, 1), bool), "members": jnp.asarray(valid[:, None, :]),
              "order": jnp.asarray(np.broadcast_to(np.arange(L), (E, 1, L)).copy())}
        nom = jax.device_get(jax.jit(lambda p, t: mpr.helices(p, t, s, ms, fz))(ph, tc))
        dead = jax.device_get(jax.jit(lambda p, t: mpr.helices(p, t, s, ms, fzl))(ph, tc))
    seeds, raised = _live_ratio_flips_the_filter(nom, dead)
    assert seeds >= 3 and raised >= 2, (seeds, raised)


def test_mpr_divisions_by_a_scalar_are_ieee():
    """mpr._div divides by a broadcast scalar and by a constant as the C++ IEEE division does, in float32 and
    float64 (XLA compiles the plain division as a reciprocal product, an ulp off in about a third of the cases):
    the z-phi line's (z - fb) / fa, the loop count's / 6.283185 and the Compton bin's / ClusteringPhiBin."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    from trigger.device import mpr
    rng = np.random.default_rng(3)
    z = rng.uniform(-1600, 1600, 4096).astype(np.float32)
    fa = np.float32(187.3)
    phi = rng.uniform(0, 6.28318, 4096).astype(np.float32)

    w = z / np.float32(100.0)                                   # loop-count arguments, a few loops

    def fn(z, fa, phi, w):
        with mpr.strict(jnp.zeros(2, jnp.int32)):
            return (mpr._div(z, fa), mpr._div(z.astype(jnp.float64), 6.283185), mpr._div(phi, np.float32(0.1)),
                    mpr._loops(w))
    q, r, b, nl = jax.device_get(jax.jit(fn)(z, fa, phi, w))
    assert np.array_equal(q, z / fa)
    assert np.array_equal(r, z.astype(np.float64) / 6.283185)
    assert np.array_equal(b, phi / np.float32(0.1))
    x = w.astype(np.float64) / 6.283185
    assert np.array_equal(nl, np.where(np.abs(x - np.trunc(x)) >= 0.5, np.trunc(x) + np.sign(x), np.trunc(x)))


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_helix_divisions_by_a_scalar_are_ieee(precision):
    """helix._div (the device helix fit's divisions by a per-cluster scalar or a constant: the tangent and phi error
    by R, z by the scanned lambdas, the phase by 2 pi, the 3 x 3 elimination by its pivot) equals the IEEE quotient
    under jit and vmap, so the fit rounds the same in every batch layout (XLA may compile the plain division as a
    reciprocal product, an ulp off whenever the reciprocal is inexact). float64: the int64 bit-cast branch, x64 on."""
    pytest.importorskip("jax")
    import jax
    from trigger.device import helix
    ft = np.float32 if precision == "float32" else np.float64
    rng = np.random.default_rng(4)
    z = rng.uniform(-1600, 1600, (8, 64)).astype(ft)
    R = rng.uniform(150, 350, 8).astype(ft)
    lams = np.arange(30.0, 1000.0, 10.0, dtype=ft)
    with jax.enable_x64(precision == "float64"):
        by_r, by_lam, by_2pi = jax.device_get(jax.jit(jax.vmap(
            lambda zz, r: (helix._div(zz, r), helix._div(zz[None, :], lams[:, None]),
                           helix._div(zz, 2 * np.pi))))(z, R))
    assert by_r.dtype == ft and by_lam.dtype == ft
    assert np.array_equal(by_r, z / R[:, None])
    assert np.array_equal(by_lam, z[:, None, :] / lams[None, :, None])
    assert np.array_equal(by_2pi, z / ft(2 * np.pi))



def _hel(n=1):
    import jax.numpy as jnp
    return {"ok": jnp.ones((1, n), bool), "helicity": jnp.ones((1, n)), "nsh": jnp.full((1, n), 20.0),
            "pt": jnp.full((1, n), 60.0), "chi2xy": jnp.ones((1, n)), "chi2zphi": jnp.ones((1, n)),
            "d0": jnp.zeros((1, n)), "lambda": jnp.full((1, n), 200.0), "tandip": jnp.full((1, n), 0.8),
            "nloops": jnp.full((1, n), 2.0), "p": jnp.full((1, n), 90.0), "hitratio": jnp.ones((1, n))}


def test_filter_settings_not_on_the_device_are_errors():
    """A filter key the device does not know, or a setting it does not reproduce, raises (it is not ignored): the
    HelixFilter eDepAvg / mass / slope-significance cuts in a configured set, the TimeClusterFilter plane cuts, and
    a KalSeedFilter fitdirection stock does not know (Offline #2208). The framework keys (module_type, module_label)
    are not filter settings."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import paths
    h = _hel()
    neg = {"configured": False}
    assert np.asarray(paths.helix_pass(h, {"posHelicitySelection": {"configured": True, "minMomentum": 70},
                                           "negHelicitySelection": neg})).tolist() == [[True]]
    # an unconfigured set's cuts are not read by stock: a known unsupported key there is accepted
    assert np.asarray(paths.helix_pass(h, {"posHelicitySelection": {"configured": True},
                                           "negHelicitySelection": {"configured": False, "maxEDepAvg": 3.0}})).tolist() == [[True]]
    for cut in ({"maxEDepAvg": 3.0}, {"minMass": 0.1}, {"slopeSigMin": 2.0}, {"requireCaloCluster": True},
                {"helixFitFlag": ["HelixOK", "HelixConverged"]}):
        with pytest.raises(ValueError, match="does not apply"):
            paths.helix_pass(h, {"posHelicitySelection": {"configured": True, **cut}, "negHelicitySelection": neg})
    with pytest.raises(ValueError, match="unknown configuration keys minMomentumm"):
        paths.helix_pass(h, {"posHelicitySelection": {"configured": True, "minMomentumm": 70},
                             "negHelicitySelection": neg})
    with pytest.raises(ValueError, match="unknown configuration keys"):
        paths.check("hs", {"posHelicitySelection": {"configured": False}, "negHelicitySelection": neg, "maxNHelices": 2})
    paths.check("hs", {"module_type": "HelixFilter", "module_label": "HSF", "helixSeedCollection": "H",
                       "posHelicitySelection": neg, "negHelicitySelection": neg, "useTrackerStatus": True,
                       "minNHelices": 1})
    tc = {"valid": jnp.ones((1, 2), bool), "nsh": jnp.array([[10, 20]])}
    assert np.asarray(paths.tc_pass(tc, {"minNStrawHits": 15, "module_label": "TCF"})).tolist() == [True]
    for cfg in ({"minNStrawHits": 15, "minNPlanes": 4}, {"minNStrawHits": 15, "minPlaneSpan": 2},
                {"minNStrawHits": 15, "noFilter": True}, {"minNStrawHits": 15, "minNStrawHit": 3}):
        with pytest.raises(ValueError):
            paths.tc_pass(tc, cfg)
    cut = {"fitparticle": 11, "fitdirection": "downstream", "minMomentum": 70, "maxMomentum": 200, "minTanDip": 0.5,
           "maxTanDip": 1.5, "minD0": -200, "maxD0": 200, "minNStrawHits": 15}
    ev = jnp.arange(1, 2)
    ks = {"module_type": "KalSeedFilter", "module_label": "KSF", "KalSeedCuts": [cut]}
    assert np.asarray(paths.kalseed_pass(h, ks, 0.0, 1.0, ev, 3)).tolist() == [True]
    with pytest.raises(ValueError, match="unknown fitdirection"):
        paths.check("ks", {"KalSeedCuts": [{**cut, "fitdirection": "Downstream"}]})
    with pytest.raises(ValueError, match="unknown configuration keys"):
        paths.check("ks", {"KalSeedCuts": [{**cut, "maxMomErrr": 1.0}]})
    # settings neither KalSeedFilter of the device applies: planning errors (paths.check)
    for bad in ({"momSurface": "TT_Front"}, {"noFilter": True}, {"KalSeedCuts": [{**cut, "minNStereo": 2}]},
                {"KalSeedCuts": [{**cut, "seedFitFlag": ["SeedOK", "KalmanOK"]}]}):
        with pytest.raises(ValueError, match="does not apply"):
            paths.check("ks", {"KalSeedCuts": [cut], **bad})
    # settings only the response layer cannot apply (the kalfit port does): check_ks_response, at planning too
    nodir = {k: v for k, v in cut.items() if k != "fitdirection"}
    for bad in ({"minNTrks": 2}, {"KalSeedCuts": [nodir]}, {"KalSeedCuts": [{**cut, "requireCaloCluster": True}]}):
        paths.check("ks", {"KalSeedCuts": [cut], **bad})
        with pytest.raises(ValueError, match="response layer does not apply"):
            paths.check_ks_response({"KalSeedCuts": [cut], **bad})
    with pytest.raises(ValueError, match="without fitdirection"):
        paths.kalseed_pass(h, {"KalSeedCuts": [nodir]}, 0.0, 1.0, ev, 3)


OTHER_MENU = """
physics: {
  producers: { TC: { module_type: "TimeClusterFinder" } }
  filters: {
    PS: { module_type: "PrescaleEvent" eventModeConfig: [ { eventMode: "OnSpill" prescale: 1 } ] }
    PS2: { module_type: "PrescaleEvent" eventModeConfig: [ { eventMode: "OnSpill" prescale: 2 } ] }
    RPS: { module_type: "RandomEventPrescale" }
    TCF: { module_type: "TimeClusterFilter" timeClusterCollection: "TC" minNStrawHits: 15 }
  }
  minBias_U: [ "PS" ]
  random_R: [ "PS", "RPS" ]
  tpr_A: [ "PS", "TC", "TCF" ]
  tpr_B: [ "PS", "TC", "TCF", "RPS" ]
  tpr_C: [ "PS", "TC", "TCF", "PS2" ]
  trigger_paths: [ "1:minBias_U", "2:random_R", "3:tpr_A", "4:tpr_B", "5:tpr_C" ]
}
"""


def test_menu_filters_the_device_does_not_evaluate_are_unsupported():
    """A prescale-only path is its own family; a filter module the device does not evaluate (Offline #2210
    RandomEventPrescale) or a second PrescaleEvent makes a path unsupported instead of being dropped."""
    cfg = menu.parse_fcl(OTHER_MENU)
    op = menu.other_paths(cfg)
    assert op["minBias_U"]["family"] == "prescale" and op["random_R"]["family"] is None
    dp = menu.device_paths(cfg)
    assert dp["tpr_A"]["unsupported"] == []
    assert dp["tpr_B"]["unsupported"] == ["RandomEventPrescale"]
    assert dp["tpr_C"]["unsupported"] == ["PrescaleEvent"]


def _replay_menu(rec, names, edit=None):
    """A replay-style menu of the menu record's paths, as `config_dumper -P` writes it (module_label and module_type
    in every module table), with a PrescaleEvent first in every path; edit(label, table) may change a table."""
    import copy
    prod, filt = {}, {}
    for lbl, t in rec["modules"].items():
        t = {**copy.deepcopy(t), "module_label": lbl}
        if edit is not None:
            edit(lbl, t)
        (filt if t["module_type"].endswith("Filter") else prod)[lbl] = t
    phys = {"producers": prod, "filters": filt, "trigger_paths": []}
    for i, name in enumerate(names):
        ps = name + "PS"
        filt[ps] = {"module_type": "PrescaleEvent", "module_label": ps,
                    "eventModeConfig": [{"eventMode": "OnSpill", "prescale": 1},
                                        {"eventMode": "OffSpill", "prescale": 1}]}
        phys[name] = [ps, *rec["paths"][name]]
        phys["trigger_paths"].append(f"{100 + i}:{name}")
    return {"physics": phys}


TPR_ROWS = ["tpr_HlxDe_30p_IPA", "tpr_HlxDe_30p_IPAPhi", "tpr_HlxDe_70m50p", "tpr_HlxUe_50m30p", "tpr_TrkDe_50_D0200",
            "tpr_TrkDe_80m70p", "tpr_TrkDe_80m70p_D0200"]
APR_ROWS = ["apr_Hlx_30", "apr_Hlx_50", "apr_TrkDe_50_D0200", "apr_TrkDe_70", "apr_TrkDe_70_D0200", "apr_TrkDe_75",
            "apr_TrkDe_75_D0200", "apr_TrkDe_75m70p", "apr_TrkDe_75m70p_D0200", "apr_TrkDe_80m70p",
            "apr_TrkDe_80m70p_D0200", "apr_TrkUe_80m70p"]


def test_replay_menus_keep_their_tracker_paths():
    """config_dumper -P writes module_label in every module table: every device check accepts the framework keys.
    On the menu the shipped response rows were measured with (data/response_menu_v13_41.json, the trigger menu of
    the Offline v13_41 production digis) as a replay menu, every filter and apr finder check passes and no path is
    unsupported; the two-track apr paths (minNHelices 2, minNTrks 2) are the only KalSeedFilters the response layer
    cannot apply."""
    pytest.importorskip("jax")
    from trigger.device import aprhelix, paths, response
    rec = response.measured_menu(response.MEASURED_MENU)
    names = sorted(rec["paths"])
    assert len(names) == 32 and set(TPR_ROWS + APR_ROWS) <= set(names)
    cfg = _replay_menu(rec, names)
    mods = {**cfg["physics"]["producers"], **cfg["physics"]["filters"]}
    dp = menu.device_paths(cfg)
    assert sorted(dp) == names
    two = {"apr_TwoTrkDe_50", "apr_TwoTrkDe_80m70p_D0200"}
    for name in names:
        assert dp[name]["unsupported"] == [], name
        assert dp[name]["min_helices"] == (2 if name in two else 1), name
        for role, lbl, fc in dp[name]["filters"]:
            assert fc["module_label"] == lbl
            paths.check(role, fc)
            if role == "ks" and name not in two:
                paths.check_ks_response(fc)
    s = aprhelix.settings(mods["TrigAprHelixFinder"])
    assert (s["maxcand"], s["accept"], s["tgtsig"]) == (1, 0, 0)          # the v13_41 menu: the #2038 defaults
    aprhelix.merge_settings(mods["TrigAprHelixMerger"])


# conditions placeholder for chain planning: no dead straws (the constructor reads only the TrackerStatus `dead` column
# itself; the loaders are stubbed by _stub_chain_inputs)
_NO_DEAD = {"straw": {"dead": np.zeros(36 * 6 * 96, np.int8)}}


def _stub_chain_inputs(monkeypatch, chain):
    """Chain planning without a conditions dump or MVA file: the loaders the constructor calls return placeholders."""
    monkeypatch.setattr(chain.hits, "device_conditions", lambda cond: ({}, ()))
    monkeypatch.setattr(chain.helix, "face_z", lambda cond: np.zeros(72, np.float32))
    monkeypatch.setattr(chain.mva, "load", lambda path: None)


def test_run1a_menu_needs_the_exact_apr_finder(monkeypatch):
    """A menu whose apr helix finder sets the Run 1A options of Offline #2038 is an error with the approximate apr
    helices (apr_helix off), raised when the chain plans the paths; it names the exact-finder option. Without the
    apr paths, or with the v13_41 finder table, the chain plans."""
    pytest.importorskip("jax")
    from trigger.device import chain, response
    _stub_chain_inputs(monkeypatch, chain)
    rec = response.measured_menu(response.MEASURED_MENU)
    names = sorted(rec["paths"])

    def run1a(lbl, t):
        if lbl == "TrigAprHelixFinder":
            t.update(maxHelixCandidates=3, acceptHelixStrawHits=20, targetRefitSigma=100.)
    cfg = _replay_menu(rec, names, run1a)
    with pytest.raises(ValueError, match=r"apr_helix=True.*") as e:
        chain.Chain(cfg, _NO_DEAD, "w.xml")
    assert "maxHelixCandidates 3" in str(e.value) and "TrigAprHelixFinder" in str(e.value)
    for one in ({"acceptHelixStrawHits": 20}, {"minAliasGap": 150.}, {"targetRefitSigma": 100.}):
        with pytest.raises(ValueError, match="approximate apr helix finder"):
            chain.Chain(_replay_menu(rec, ["apr_TrkDe_80m70p"],
                                     lambda lbl, t: t.update(one) if lbl == "TrigAprHelixFinder" else None),
                        _NO_DEAD, "w.xml")
    tpr = [n for n in names if n.startswith("tpr_")]
    assert set(chain.Chain(_replay_menu(rec, tpr, run1a), _NO_DEAD, "w.xml").plan) == set(tpr)
    defaults = {"maxHelixCandidates": 1, "acceptHelixStrawHits": 0, "minAliasGap": 0., "targetRefitSigma": 0.}
    ch = chain.Chain(_replay_menu(rec, ["apr_TrkDe_80m70p"],
                                  lambda lbl, t: t.update(defaults) if lbl == "TrigAprHelixFinder" else None),
                     _NO_DEAD, "w.xml")
    assert "apr_TrkDe_80m70p" in ch.plan


def test_planning_skips_a_path_before_its_stages(monkeypatch):
    """A path whose filter fails a check is skipped before its stages are set up, and a path skipped after its
    layout (a KalSeedFilter the response layer cannot apply) leaves no stage behind: the mpr finder of the only mpr
    path is not run. The other row paths of the replay menu are planned or skipped for their own reasons."""
    pytest.importorskip("jax")
    from trigger.device import chain, response
    _stub_chain_inputs(monkeypatch, chain)
    rec = response.measured_menu(response.MEASURED_MENU)
    names = sorted(rec["paths"])
    mp = "mpr_TrkDe_80m70p_D0200"
    ch = chain.Chain(_replay_menu(rec, names), _NO_DEAD, "w.xml", mpr=True)
    assert set(TPR_ROWS + APR_ROWS + [mp]) <= set(ch.plan) and set(ch.mprs) == {"TrigRobustMultiHelixFinder"}
    assert sorted(n for n in names if n not in ch.plan) == sorted(
        [n for n in names if n.startswith("cpr_")] + ["apr_TwoTrkDe_50", "apr_TwoTrkDe_80m70p_D0200", "apr_proton"])
    assert all("opt-in" in ch.skipped[n][0] for n in names if n.startswith("cpr_"))
    assert "proton" in ch.skipped["apr_proton"][0]
    assert ch.response_stale == {}

    def unknown(lbl, t):                                   # an unknown key: skipped before the layout
        if lbl == "MprTrkDe80m70pD0200HSFilter":
            t["maxNHelicez"] = 1
    ch = chain.Chain(_replay_menu(rec, names, unknown), _NO_DEAD, "w.xml", mpr=True)
    assert mp not in ch.plan and "maxNHelicez" in ch.skipped[mp][0] and ch.mprs == {}

    def two_tracks(lbl, t):                                # the response layer: skipped after the layout
        if lbl == "MprTrkDe80m70pD0200KSFilter":
            t["minNTrks"] = 2
    ch = chain.Chain(_replay_menu(rec, names, two_tracks), _NO_DEAD, "w.xml", mpr=True)
    assert mp not in ch.plan and "minNTrks" in ch.skipped[mp][0] and ch.mprs == {}
    assert set(TPR_ROWS + APR_ROWS) <= set(ch.plan)


def test_stale_response_rows_are_reported():
    """The shipped rows name the menu they were measured with; `stale` reports a path whose modules or settings
    differ from it: the mu2e-trig-config v8_15_00 changes (#198) and Run 1A finder and filter settings, not the
    measured menu itself. A re-measured row drops the record."""
    from trigger.device import response
    ce, rpc = response.load("ce"), response.load("rpc")
    rec = response.measured_menu(response.MEASURED_MENU)
    assert all(r.get("measured_with") == response.MEASURED_MENU for d in (ce, rpc) for r in d.values())
    mods = dict(rec["modules"])
    for name in rec["paths"]:
        assert response.stale(name, ce[name], rec["paths"][name], mods) is None, name
    # #198: apr_Hlx_30 runs the AprHlx30 filters, apr_TrkUe_80m70p swaps its helicity cuts
    hlx30 = [{"AprHlx50TCFilter": "AprHlx30TCFilter", "AprHlx50HSFilter": "AprHlx30HSFilter"}.get(l, l)
             for l in rec["paths"]["apr_Hlx_30"]]
    m30 = {**mods, "AprHlx30TCFilter": mods["AprHlx50TCFilter"], "AprHlx30HSFilter": mods["AprHlx50HSFilter"]}
    why = response.stale("apr_Hlx_30", ce["apr_Hlx_30"], hlx30, m30)
    assert "TimeClusterFilter AprHlx30TCFilter (measured with AprHlx50TCFilter)" in why and "v8_15_00" in why
    hs = mods["AprTrkUe80m70pHSFilter"]
    swap = {**hs, "posHelicitySelection": {**hs["posHelicitySelection"], "minMomentum": 70},
            "negHelicitySelection": {**hs["negHelicitySelection"], "minMomentum": 80}}
    why = response.stale("apr_TrkUe_80m70p", rpc["apr_TrkUe_80m70p"], rec["paths"]["apr_TrkUe_80m70p"],
                         {**mods, "AprTrkUe80m70pHSFilter": swap})
    assert "AprTrkUe80m70pHSFilter.posHelicitySelection.minMomentum 70 (measured with 80)" in why
    # Run 1A: the finder options of Offline #2038 and the time-cluster straw-hit minimum
    ahf = {**mods["TrigAprHelixFinder"], "maxHelixCandidates": 3, "acceptHelixStrawHits": 20}
    tcf = {**mods["AprTrkDe80m70pTCFilter"], "minNStrawHits": 10}
    why = response.stale("apr_TrkDe_80m70p", ce["apr_TrkDe_80m70p"], rec["paths"]["apr_TrkDe_80m70p"],
                         {**mods, "TrigAprHelixFinder": ahf, "AprTrkDe80m70pTCFilter": tcf})
    assert "TrigAprHelixFinder.maxHelixCandidates 3 (measured with not set)" in why
    assert "AprTrkDe80m70pTCFilter.minNStrawHits 10 (measured with 15)" in why
    # tags, labels and diagnostics are not settings
    tagged = {**mods["TrigAprHelixFinder"], "diagLevel": 3, "chCollLabel": "OtherPH", "module_label": "X"}
    assert response.stale("apr_TrkDe_80m70p", ce["apr_TrkDe_80m70p"], rec["paths"]["apr_TrkDe_80m70p"],
                          {**mods, "TrigAprHelixFinder": tagged}) is None
    assert response.stale("apr_X", {"ks": 0.9}, [], {}) is None                    # no record: current
    acc = {"apr_Hlx_30": {"1d": np.array([[50, 100], [180, 200]], float), "helix": True}}
    out = response.binned_rows(acc, [0.0, 20.0, 1000.0], [0.0, 1e6], 10, {"apr_Hlx_30": ce["apr_Hlx_30"]})
    assert "measured_with" not in out["apr_Hlx_30"] and "stale" not in out["apr_Hlx_30"]


REPLAY_MENU = os.environ.get("TRIGGER_DEVICE_MENU")          # replay.fcl of trigger/replay.py
REPLAY_DUMP = os.environ.get("TRIGGER_DEVICE_DUMP")          # its trgdump.root (StrawHitTableDumper)
REPLAY_TREE = os.environ.get("TRIGGER_DEVICE_TREE", "trigph")  # the dump's tree (as bench.py and run decide --tree)
REPLAY_MVA = os.environ.get("TRIGGER_TC_MVA")                # TimeCluster.weights.xml
RUN2_TRACKER = TPR_ROWS + APR_ROWS + ["apr_TC", "apr_TC_calo", "cst_TimeCluster"]


@pytest.mark.skipif(not (REPLAY_MENU and REPLAY_DUMP and REPLAY_MVA),
                    reason="TRIGGER_DEVICE_MENU / TRIGGER_DEVICE_DUMP / TRIGGER_TC_MVA")
def test_replay_menu_plans_its_tracker_paths_and_decides_with_skipped_paths():
    """A real replay menu (module_label in every table): no tracker path is skipped by a filter check and the
    tracker paths are planned; with a path of the only mpr finder and of the only Ue tpr merger skipped by an
    unknown key, the chain (mpr, tpr_helix, deltafinder) decides a batch without their stages."""
    pytest.importorskip("jax")
    pytest.importorskip("trkfastsim")
    from trigger.device import aprhelix, chain, run
    cfg = menu.parse_fcl(Path(REPLAY_MENU).read_text())
    cond = run.conditions(REPLAY_DUMP, REPLAY_TREE)
    ahf = {**cfg["physics"]["producers"], **cfg["physics"]["filters"]}.get("TrigAprHelixFinder", {})
    if aprhelix.run1a_options(ahf):              # a Run 1A menu: the approximate apr helices are an error
        with pytest.raises(ValueError, match="apr_helix=True"):
            chain.Chain(cfg, cond, REPLAY_MVA)
        names = [e.split(":", 1)[-1] for e in cfg["physics"]["trigger_paths"]]
        cfg["physics"]["trigger_paths"] = [e for e, n in zip(cfg["physics"]["trigger_paths"], names)
                                           if not n.startswith("apr_")]
    ch = chain.Chain(cfg, cond, REPLAY_MVA)
    by_check = {n: r for n, r in ch.skipped.items()
                if any(x.split(": ", 1)[-1].startswith(("device ", "KalSeedFilter: ")) for x in r)}
    assert by_check == {}, by_check
    present = [n for n in RUN2_TRACKER if any(e.split(":", 1)[-1] == n for e in cfg["physics"]["trigger_paths"])]
    assert present and all(n in ch.plan for n in present), {n: ch.skipped.get(n) for n in present}
    filt = cfg["physics"]["filters"]
    skip = {"mpr_TrkDe_80m70p_D0200": "MprTrkDe80m70pD0200HSFilter", "tpr_HlxUe_50m30p": "TprHlxUe50m30pHSFilter"}
    for lbl in skip.values():
        filt[lbl]["maxNHelicez"] = 1
    ch = chain.Chain(cfg, cond, REPLAY_MVA, mpr=True, deltafinder=True, tpr_helix=True)
    for name in skip:
        assert name not in ch.plan and "maxNHelicez" in ch.skipped[name][0]
    assert ch.mprs == {} and all(p.get("rhf") in ch.rhfs for p in ch.plan.values() if p.get("rhf"))
    keys, ev, _ = run.load_dump(REPLAY_DUMP, REPLAY_TREE)
    _, n, b = next(run.batches(keys, ev, 16, 64))
    out, aux, diag = ch.decide(b)
    assert set(out) == set(ch.plan) and not set(skip) & set(out)


def test_batch_to_device_matches_asarray():
    """Chain._to_device (one device_put per batch) gives the arrays, dtypes and values of jnp.asarray per array, in
    both dtype modes."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import chain
    b = {"valid": np.array([[True, False]]), "sid": np.array([[5, 9]], np.uint32), "tdc1": np.array([[1, 2]], np.int64),
         "pmp": np.array([[0.5, 1.25]]), "event": np.array([7], np.int32), "w": np.array([[1.5]], np.float32)}
    for x64 in (True, False):
        with jax.enable_x64(x64):
            got = chain.Chain._to_device(b)
            for k, v in b.items():
                ref = jnp.asarray(v)
                assert got[k].dtype == ref.dtype and got[k].shape == ref.shape, k
                assert got[k].sharding == ref.sharding and got[k].committed == ref.committed, k   # same jit cache key
                np.testing.assert_array_equal(np.asarray(got[k]), np.asarray(ref))


@pytest.mark.skipif(not (REPLAY_MENU and REPLAY_DUMP and REPLAY_MVA),
                    reason="TRIGGER_DEVICE_MENU / TRIGGER_DEVICE_DUMP / TRIGGER_TC_MVA")
def test_float64_chain_with_x64_in_the_paths_only_gives_the_same_decisions():
    """Chain(precision="float64", x64="paths"): the chain traced as the float32 chain, the response layer deciding as
    the float64 chain in 32-bit arithmetic; every path's decision and every boolean and integer result equal the
    float64 chain's on the dump's first blocks; the float results are the float32 stages' values (helix momentum
    and centre: almost all within 1e-3 relative); x64="paths" is refused in float32 and with the compact path."""
    jax = pytest.importorskip("jax")
    pytest.importorskip("trkfastsim")
    from trigger.device import chain, run
    cfg = menu.parse_fcl(Path(REPLAY_MENU).read_text())
    cond = run.conditions(REPLAY_DUMP, REPLAY_TREE)
    keys, ev, _ = run.load_dump(REPLAY_DUMP, REPLAY_TREE)
    blocks = [b for _, (_, _, b) in zip(range(3), run.sorted_batches(keys, ev, 256, hmin=64))]
    for bad in ({"precision": "float32", "x64": "paths"}, {"x64": "paths", "compact": True}, {"x64": "some"}):
        with pytest.raises(ValueError, match="x64"):
            chain.Chain(cfg, cond, REPLAY_MVA, **bad)
    res = {}
    for mode in ("all", "paths"):
        ch = chain.Chain(cfg, cond, REPLAY_MVA, precision="float64", x64=mode)
        res[mode] = [jax.device_get(ch.decide(b)[:2]) for b in blocks]
    jax.config.update("jax_enable_x64", False)
    npass = 0
    for (o1, a1), (o2, a2) in zip(res["all"], res["paths"]):
        assert set(o1) == set(o2) and set(a1) == set(a2)
        for k in o1:
            np.testing.assert_array_equal(np.asarray(o2[k]), np.asarray(o1[k]), err_msg=k)
            npass += int(np.asarray(o1[k]).sum())
        for k in a1:
            x, y = np.asarray(a1[k]), np.asarray(a2[k])
            assert x.shape == y.shape, k
            if x.dtype == np.float64:
                assert y.dtype == np.float32, k
                close = np.isclose(y.astype(x.dtype), x, rtol=1e-3, atol=1e-6)
                assert close.mean() >= 0.995, (k, close.mean())
            else:
                np.testing.assert_array_equal(y.astype(x.dtype), x, err_msg=k)
    assert npass > 0                                   # some path passes in the compared blocks


def test_float64_draws_in_32_bit_arithmetic():
    """paths.draw_words / thresholds64 / below64 (Chain x64="paths"): the words give draw's float64 values bit for
    bit, and u < f agrees with the float64 comparison, also for f at, just above and just below a drawn value, at 0
    and 1, and outside [0, 1]; edges_up32 rounds a float64 edge up to float32 so that searchsorted agrees."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import paths
    paths.check_draw_words()
    ev = np.arange(0, 40000, 7, dtype=np.int32)
    words = {}
    for x64 in (False, True):
        with jax.enable_x64(x64):
            words[x64] = [np.asarray(w) for w in jax.jit(paths.draw_words, static_argnums=1)(jnp.asarray(ev), 1234)]
            if x64:
                u = np.asarray(jax.jit(paths.draw, static_argnums=1)(jnp.asarray(ev), 1234))
    for a, b in zip(words[False], words[True]):
        np.testing.assert_array_equal(a, b)
    hi, lo = (w.astype(np.uint64) for w in words[False])
    assert u.dtype == np.float64
    np.testing.assert_array_equal(np.ldexp(((hi << np.uint64(32)) | lo) >> np.uint64(12), -52), u)
    fs = np.concatenate([u[:50], np.nextafter(u[:50], 2.0), np.nextafter(u[:50], -1.0), [0.0, 1.0, -0.5, 1.5, 0.3]])
    for f in fs:
        t = paths.thresholds64(f)
        got = np.asarray(paths.below64(jnp.asarray(words[False][0]), jnp.asarray(words[False][1]), *t))
        np.testing.assert_array_equal(got, u < f, err_msg=repr(f))
    th, tl = paths.thresholds64(fs)                       # a table, indexed as the binned response does
    idx = np.arange(len(ev)) % len(fs)
    got = np.asarray(paths.below64(jnp.asarray(words[False][0]), jnp.asarray(words[False][1]), th[idx], tl[idx]))
    np.testing.assert_array_equal(got, u < fs[idx])
    e = np.array([0.0, 0.1, 1.0 / 3.0, 7.5, 16.0, 1e8 + 1.0])
    e32 = np.asarray(paths.edges_up32(e))
    assert e32.dtype == np.float32 and np.all(e32.astype(np.float64) >= e)
    x = np.concatenate([e32, np.nextafter(e32, np.float32(-np.inf)), np.float32([0.05, 0.2, 20.0])]).astype(np.float32)
    np.testing.assert_array_equal(np.searchsorted(e32, x, side="right"), np.searchsorted(e, x.astype(np.float64),
                                                                                         side="right"))