"""W11 S2-S7 at recorded stops (chain.py) and the `tagged` / `golden` commands: the stop sampling and new event keys,
the readout reference and the gun view, the chain's per-decay table with the stages stubbed, the batching of
run_decays, the `tagged` merge over job folders, and (given the extracted GDML, the tracker conditions and the W7
library on the cluster) the whole chain on the made-up toy stopper in front of the extracted tracker in both dtypes."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mu2efastsim.tables import KEY
from stopperfastsim import __main__ as M
from stopperfastsim import chain as CH
from stopperfastsim import geometry as G
from stopperfastsim import golden as GD

import _stopper_toy as T  # noqa: E402


def _stops(n=6):
    """Tagged stops of three source events per subrun: alternating charge, every third untagged."""
    i = np.arange(n)
    return pd.DataFrame({"run": 1400, "subrun": 4000 + i // 3, "event": 10 + i, "mukey": 1,
                         "pdg": np.where(i % 2, 13, -13), "charge": np.where(i % 2, -1, 1),
                         "x": i * 1.0, "y": 0.0, "z": 0.0, "box": i, "material": "G4_Al", "row": 0, "layer": 2,
                         "role": "plate", "t": 1000.0 + i, "tagged": i % 3 != 2,
                         "t_tag": np.where(i % 3 != 2, 990.0 + i, np.nan)})


def test_each_takes_the_rows_once_with_new_keys_and_the_source_kept():
    st = _stops()
    p = CH.sample_stops(st, "each", np.random.default_rng(1), n=4, first=1, chunk=7)
    assert p[KEY].values.tolist() == [[CH.GUN_RUN, 7, e] for e in (2, 3, 4, 5)]     # numbered from first + 1
    assert p.src_row.tolist() == [1, 2, 3, 4]
    assert p[CH.SRC].values.tolist() == st.loc[1:4, KEY].values.tolist()
    assert p.tagged.tolist() == [True, False, True, True] and p.t.tolist() == st.t[1:5].tolist()
    assert len(CH.sample_stops(st, "each", np.random.default_rng(1))) == len(st)
    with pytest.raises(ValueError):
        CH.sample_stops(st, "each", np.random.default_rng(1), first=-1)
    with pytest.raises(ValueError, match="no decays"):
        CH.sample_stops(st, "each", np.random.default_rng(1), first=len(st))
    with pytest.raises(ValueError, match="no decays"):
        CH.sample_stops(st, "gun", np.random.default_rng(1), n=0, charge=1)
    na = st.assign(tagged=pd.array([True, None, False, True, None, True], dtype="boolean"))
    assert CH.sample_stops(na, "each", np.random.default_rng(1)).tagged.tolist() == [True, False, False, True,
                                                                                     False, True]


def test_gun_draws_one_charge_with_replacement():
    st = _stops()
    p = CH.sample_stops(st, "gun", np.random.default_rng(2), n=500, charge=-1)
    assert len(p) == 500 and (p.charge == -1).all() and set(p.src_row) == {1, 3, 5}
    assert p.event.is_unique and (p.mukey == 1).all()
    with pytest.raises(ValueError):
        CH.sample_stops(st, "gun", np.random.default_rng(2), n=5)                 # no charge
    with pytest.raises(ValueError):
        CH.sample_stops(st.drop(columns="t_tag"), "each", np.random.default_rng(2))
    with pytest.raises(ValueError):
        CH.sample_stops(st, "beam", np.random.default_rng(2))


def test_readout_on_the_tag_else_the_stop_and_the_gun_view():
    p = CH.sample_stops(_stops(), "each", np.random.default_rng(1))
    r = CH.readout_ref(p)
    assert r.t_ref.tolist() == [990.0, 991.0, 1002.0, 993.0, 994.0, 1005.0]
    g = CH.gun_view(p)
    assert g.tagged.all() and (g.t_tag == p.t).all()


def _decays(p, rng):
    d = p.copy()
    d["decay_dt"] = 2000.0
    d["e_pdg"] = np.where(d.charge > 0, -11, 11)
    d["e_T"] = 30.0
    d[["ex", "ey", "ez"]] = [0.0, 0.0, 1.0]
    d["cap_Z"], d["cap_A"] = 0, 0
    return d


def _stub_chain(monkeypatch, decays, after_ns=2000.0, keep_entrants=False):
    """A Chain on the toy whose stages are stubs: every decay electron escapes, reaches the envelope, leaves
    event % 3 + 1 straw steps (one digi each), event % 2 + 1 time clusters and one good line through the stopper
    `after_ns` after its stop, and one 30 MeV cluster then (event clock). The counts differ by event, so a
    misaligned join shows."""
    from stopperfastsim import calo_entry as CE
    from stopperfastsim import electrons as EL
    from stopperfastsim import to_tracker as TT
    from stopperfastsim import tracker_reco as TR
    stack = T.toy(G.Pose(centre=(0.0, 0.0, 0.0)))
    t_line = dict(zip(decays.event, decays.t.to_numpy() + after_ns))
    t_ref = CH.readout_ref(decays).set_index("event").t_ref

    def leave(dec, ew, rng):
        el = pd.DataFrame({"stop": np.arange(len(dec)), "escaped": True, "stopped": False, "T": 25.0,
                           "edep_up": 0.5, "edep_al": 1.0})
        return el, pd.DataFrame(), None

    def through(start, geom, rng, env, interior):
        st = start[KEY].loc[start.index.repeat(start.event.to_numpy() % 3 + 1)].reset_index(drop=True)
        st["t"] = 0.0
        return st, start[KEY].assign(status=0, stop=start.stop)

    def reco(steps, ev, dc, rc, drift, rng, stages=None):
        e = np.asarray(ev)[:, 2]
        stages["clusters"] = {"ev": np.repeat(np.arange(len(ev)), e % 2 + 1)}
        return {"n": len(ev)}, {"ev": np.repeat(np.arange(len(ev)), e % 3 + 1)}, {}

    def frame(tb, ev):
        return pd.DataFrame(ev, columns=KEY).assign(a0=0.0, b0=0.0, a1=0.0, b1=0.0, t0=0.0, goodfit=True)

    def at_stopper(tracks, stack, pad_mm=GD.PAD_MM, origin=None):      # on the S4 clock: + offset - t_ref
        ev = tracks.event.to_numpy()
        return np.ones(len(ev), bool), np.array([t_line[e] + 650.0 - t_ref[e] for e in ev])

    monkeypatch.setattr(EL, "leave_stopper", leave)
    monkeypatch.setattr(TT, "start_states", lambda el, dec, env, rng: (dec[KEY].assign(stop=np.arange(len(dec)),
                                                                                         T_env=24.0), 0))
    monkeypatch.setattr(TT, "through_tracker", through)
    monkeypatch.setattr(TR, "reconstruct", reco)
    monkeypatch.setattr(TR, "track_frame", frame)
    monkeypatch.setattr(GD, "line_at_stopper", at_stopper)
    monkeypatch.setattr(CE, "entrants_from_tracker", lambda final, geo, rng: (final, 0))
    monkeypatch.setattr(CE, "clusters", lambda ent, cc, key: (
        ent[KEY].assign(stop=0, disk=0, e_mev=30.0, t=[t_line[e] for e in ent.event], x=0.0, y=0.0),
        {"entrants": len(ent)}))
    dc = SimpleNamespace(onspill=False, digitizationStart=450.0, eventWindowLength=100000.0)
    env = SimpleNamespace(axis=(0.0, 0.0), r=1.0, z0=0.0, z1=1.0)
    return CH.Chain(stack, None, dc, None, None, calo_geo=object(), calo_chain=object(), envelope=env,
                    keep_entrants=keep_entrants)


def test_chain_rows_per_decay_with_the_golden_and_the_gun_cuts(monkeypatch):
    """Line and cluster 2000 ns after the stop (about 2010 ns after t_tag): golden for the tagged stops, the gun cuts
    for every stop; the per-event counts land on their decay. With the line 150 ns after the stop it is in the gun
    window [0, 20 us] but not in the golden one [200 ns, 20 us]."""
    p = CH.sample_stops(_stops(), "each", np.random.default_rng(1))
    d = _decays(p, None)
    ch = _stub_chain(monkeypatch, d)
    assert ch.offset == 650.0 and ch.window == (200.0, 20000.0) and ch.gun_window == (0.0, 20000.0)
    rows, c = ch.run(d, np.random.default_rng(3), None)
    assert len(rows) == len(d) and rows.event.tolist() == d.event.tolist()
    assert rows.e_escaped.all() and rows.at_envelope.all()
    assert rows.straw_steps.tolist() == (rows.event % 3 + 1).tolist() == rows.digis.tolist()
    assert rows.time_clusters.tolist() == (rows.event % 2 + 1).tolist()
    assert all(rows[c].dtype == np.int64 for c in ("straw_steps", "digis", "time_clusters", "lines", "good_lines"))
    assert (rows.good_lines == 1).all() and (rows.calo_e_max == 30.0).all()
    assert rows.edep_up.tolist() == [0.5] * 6 and rows.edep_al.tolist() == [1.0] * 6
    assert rows.golden.astype("boolean").fillna(False).tolist() == p.tagged.tolist()
    assert rows.gun_golden.astype(bool).all()
    assert c["counts"]["golden"] == 4 and c["counts"]["gun_golden"] == 6 and c["counts"]["decays"] == 6
    assert set(c["seconds"]) == {"s3a", "s3b", "s4", "s5", "s7"}
    early, _ = _stub_chain(monkeypatch, d, after_ns=150.0).run(d, np.random.default_rng(3), None)
    assert not early.golden.astype("boolean").fillna(False).any() and early.gun_golden.astype(bool).all()


def test_saved_entrants_redo_the_calo_cut_without_the_tracker(monkeypatch):
    """keep_entrants returns the S5 input with the rows; redo_calo with the same clusters gives the same G5 and golden,
    with no cluster none, with a cluster under 10 MeV none, and with the cluster 150 ns after the stop the gun G5 but
    not the golden one. G1-G4 stay the saved ones."""
    jax = pytest.importorskip("jax")
    from stopperfastsim import stops as S
    p = CH.sample_stops(_stops(), "each", np.random.default_rng(1))
    d = _decays(p, None)
    ch = _stub_chain(monkeypatch, d, keep_entrants=True)
    monkeypatch.setattr(S, "at_rest", lambda q, rng: _decays(q, None))
    rows, tot = CH.run_decays(ch, p, np.random.default_rng(3), jax.random.PRNGKey(0), batch=4)
    ent = tot["entrants"]
    assert len(ent) == len(rows) and sorted(ent.event) == sorted(rows.event)
    t_ev = dict(zip(rows.event, rows.t))
    cl = ent[KEY].assign(e_mev=30.0, t=[t_ev[e] + 2000.0 for e in ent.event])
    same, n = CH.redo_calo(rows, cl, ch.window, ch.gun_window)
    for c in ("g5_calo", "golden", "calo", "gun_g5_calo", "gun_golden", "gun_calo", "calo_e_max"):
        assert same[c].astype(object).tolist() == rows[c].astype(object).tolist(), c
        assert same[c].dtype == rows[c].dtype, c
    assert n == {"golden": 4, "gun_golden": 6}
    none, n = CH.redo_calo(rows, cl.iloc[:0], ch.window, ch.gun_window)
    assert n == {"golden": 0, "gun_golden": 0} and (none.calo_e_max == 0.0).all()
    assert none.g4_pointing.astype(bool).tolist() == rows.g4_pointing.astype(bool).tolist()
    _, n = CH.redo_calo(rows, cl.assign(e_mev=9.0), ch.window, ch.gun_window)
    assert n == {"golden": 0, "gun_golden": 0}
    early, n = CH.redo_calo(rows, cl.assign(t=cl.t - 1850.0), ch.window, ch.gun_window)
    assert n == {"golden": 0, "gun_golden": 6} and not CH._bool(early.golden).any()
    with pytest.raises(ValueError, match="clusters"):
        CH.redo_calo(rows, None, ch.window, ch.gun_window)
    with pytest.raises(ValueError, match="keep_entrants"):
        CH.Chain(ch.stack, None, ch.dc, None, None, envelope=ch.envelope, keep_entrants=True)


def test_golden_calo_lifts_the_w7_library_guard(monkeypatch):
    """golden-calo builds its chain with any_library=True; the golden run keeps W7's hash guard."""
    import argparse
    from calofastsim import w7_arm
    from calofastsim.showers import entrants as EN
    from stopperfastsim import calo_entry as CE
    seen = []
    monkeypatch.setattr(EN, "load", lambda path: ({}, {}))
    monkeypatch.setattr(w7_arm, "response", lambda path, dtype: None)
    monkeypatch.setattr(CE, "disk_geometry", lambda lib: "geo")
    monkeypatch.setattr(CE, "make_calo_chain", lambda lib, resp, dtype, any_library=False: seen.append(any_library))
    a = argparse.Namespace(calo_library="lib.npz", calo_inputs="cal", dtype="float64")
    M._calo(a)
    M._calo(a, any_library=True)
    assert seen == [False, True]


def test_golden_calo_guards(monkeypatch, tmp_path):
    monkeypatch.delenv("HEPSIMK_DEVICE_FLOAT", raising=False)
    summ = tmp_path / "g.json"
    src = {"dtype": "float32", "chunk": 1, "first": 0, "window_ns": [200.0, 20000.0],
           "gun_window_ns": [0.0, 20000.0], "calo": True, "entrants": str(tmp_path / "e.parquet"), "decays": 3}
    summ.write_text(json.dumps(src))
    argv = ["golden-calo", "--rows", str(tmp_path / "r.parquet"), "--entrants", str(tmp_path / "e.parquet"),
            "--golden-summary", str(summ), "--calo-library", "l", "--calo-inputs", "i", "--out", "o",
            "--summary", "s"]
    with pytest.raises(SystemExit, match="same dtype"):
        M.main(argv + ["--dtype", "float64"])
    summ.write_text(json.dumps(dict(src, entrants="/elsewhere/e.parquet")))
    with pytest.raises(SystemExit, match="not the golden run"):
        M.main(argv + ["--dtype", "float32"])
    summ.write_text(json.dumps(src))
    pd.DataFrame({"run": [1, 1], "subrun": 1, "event": [1, 2]}).to_parquet(tmp_path / "r.parquet")
    with pytest.raises(SystemExit, match="2 rows"):
        M.main(argv + ["--dtype", "float32"])
    with pytest.raises(SystemExit, match="save-entrants"):
        M.main(["golden", "--plan", "p", "--name", "n", "--stops", "s", "--mode", "each", "--digi-cond", "d",
                "--reco-cond", "r", "--drift-source", "f", "--save-entrants", "e", "--out", "o", "--summary", "s"])


def test_run_decays_batches_throw_s2_and_split_the_key(monkeypatch):
    jax = pytest.importorskip("jax")
    from stopperfastsim import stops as S
    seen = []

    class Fake:
        def run(self, d, rng, key):
            seen.append((len(d), np.asarray(key).tobytes()))
            r = d[KEY + ["decay_dt"]]
            if len(seen) == 1:                                   # a piece only the first batch's electrons touched
                r = r.assign(edep_al=1.0)
            return r, {"counts": {"decays": len(d), "golden": None}, "seconds": {"s3a": 1.0}}

    monkeypatch.setattr(S, "at_rest", lambda p, rng: p.assign(decay_dt=rng.exponential(2000.0, len(p))))
    p = CH.sample_stops(_stops(), "gun", np.random.default_rng(4), n=11, charge=1)
    rows, tot = CH.run_decays(Fake(), p, np.random.default_rng(5), jax.random.PRNGKey(0), batch=4)
    assert [n for n, _ in seen] == [4, 4, 3] and len({k for _, k in seen}) == 3
    assert len(rows) == 11 and rows.event.is_unique
    assert tot["counts"]["decays"] == 11 and tot["seconds"]["s3a"] == 3.0 and "s2" in tot["seconds"]
    assert rows.edep_al.tolist() == [1.0] * 4 + [0.0] * 7 and tot["counts"]["golden"] is None


def test_tagged_merges_the_jobs_with_the_rule(tmp_path):
    """Two job folders of one stack: their stops tagged per job by the rule file, live time and events summed."""
    spec = tmp_path / "toy.json"
    spec.write_text(json.dumps(T.SPEC))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"stacks": [{"name": "toy", "spec": "toy.json"}]}))
    rule = tmp_path / "rule.json"
    rule.write_text(json.dumps({"roles": ["up", "down"], "threshold_mev": 0.5, "veto": None}))
    up = 0
    for j, sub in ((1, 4001), (2, 4002)):
        d = tmp_path / "out" / f"j{j:03d}"
        d.mkdir(parents=True)
        st = pd.DataFrame({"run": 1, "subrun": sub, "event": [1, 2], "mukey": 1, "pdg": [-13, 13], "charge": [1, -1],
                           "x": 0.0, "y": 0.0, "z": 0.0, "box": T.ROWS + 2, "material": "G4_Al", "row": 2,
                           "layer": 2, "role": "plate", "t": 100.0})
        en = st[KEY + ["mukey"]].assign(stop_box=T.ROWS + 2)
        cr = pd.DataFrame({"run": 1, "subrun": sub, "event": [1, 1, 2], "mukey": 1, "box": [up + 2, up + 1, up + 2],
                           "t_ns": [90.0, 91.0, 90.0], "path_mm": 20.0, "p_mev": 1000.0, "v_mm": 0.0,
                           "s_in_mm": 0.0, "u_mm": 0.0, "w_mm": 0.0})
        st.to_parquet(d / "toy_stops.parquet")
        en.to_parquet(d / "toy_entered.parquet")
        cr.to_parquet(d / "toy_crossings.parquet")
        (d / "toy.json").write_text(json.dumps({"events": 100, "live_seconds": 21600.0}))
    out, summ = tmp_path / "tagged.parquet", tmp_path / "tagged.json"
    M.main(["tagged", "--plan", str(plan), "--name", "toy", "--root", str(tmp_path / "out"), "--tag-rule", str(rule),
            "--out", str(out), "--summary", str(summ)])
    st = pd.read_parquet(out)
    s = json.loads(summ.read_text())
    assert len(st) == 4 and st.tagged.tolist() == [True, False, True, False]
    assert st.t_tag[0] == 90.0 and np.isnan(st.t_tag[1])
    assert (s["jobs"], s["events"], s["live_seconds"], s["stops"], s["tagged"]) == (2, 200, 43200.0, 4, 2)
    assert s["stops_per_day"] == pytest.approx(8.0) and s["tag_rule"]["roles"] == ["up", "down"]
    with pytest.raises(SystemExit):
        M.main(["tagged", "--plan", str(plan), "--name", "toy", "--root", str(tmp_path / "out"), "--out", str(out),
                "--summary", str(summ)])                                     # the toy spec has no tag block


def test_golden_refuses_a_dtype_other_than_the_kernels(monkeypatch, tmp_path):
    monkeypatch.setenv("HEPSIMK_DEVICE_FLOAT", "float32")
    with pytest.raises(SystemExit, match="HEPSIMK_DEVICE_FLOAT"):
        M.main(["golden", "--plan", "p", "--name", "n", "--stops", "s", "--mode", "each", "--digi-cond", "d",
                "--reco-cond", "r", "--drift-source", "f", "--dtype", "float64", "--out", "o", "--summary", "s"])
    monkeypatch.delenv("HEPSIMK_DEVICE_FLOAT")
    with pytest.raises(SystemExit, match="calo"):
        M.main(["golden", "--plan", "p", "--name", "n", "--stops", "s", "--mode", "each", "--digi-cond", "d",
                "--reco-cond", "r", "--drift-source", "f", "--calo-library", "l", "--out", "o", "--summary", "s"])


W11_INPUTS = ("M2FS_DATA", "M2FS_W7_LIBRARY", "M2FS_CAL1_INPUTS", "M2FS_W11_DIGI_COND", "M2FS_W11_RECO_COND",
              "M2FS_W11_DRIFT")


@pytest.mark.skipif(not all(os.environ.get(k) for k in W11_INPUTS),
                    reason="needs the extracted GDML, the W7 library and the tracker and calo conditions ($" +
                           ", $".join(W11_INPUTS) + ")")
def test_whole_chain_on_the_toy_in_front_of_the_extracted_tracker(tmp_path):
    """The `golden` command end to end: mu+ gun at stops in the toy's plates 120 mm upstream of the extracted
    tracker, in the dtype of the kernels ($HEPSIMK_DEVICE_FLOAT). Electrons leave the stopper and reach the tracker,
    lines are fit, the cuts are cumulative, the gun fractions are at least the golden ones, and every step of a
    golden candidate is inside the digitised window. The positrons reach the calorimeter but W7's library has no e+
    donors (module docstring), so their entrants are unsupported and give no clusters."""
    pytest.importorskip("jax")
    from trkfastsim import geometry as tg
    from trkfastsim.sim import run as trk_run
    dtype = os.environ.get("HEPSIMK_DEVICE_FLOAT", "float64")
    spec = tmp_path / "toy.json"
    spec.write_text(json.dumps(T.SPEC))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"stacks": [{"name": "toy", "spec": "toy.json", "tilt_deg": 90.0}]}))
    geom = tg.from_gdml(trk_run.default_gdml())
    e = M.load_plan(str(plan))[0]
    stack, _ = M.stack_for(e["spec"], e["gap"], e["pose"], e["y"], e["x"], geom)
    lo, hi, mat, row, lay, role = stack.boxes()
    rng = np.random.default_rng(9)
    n = 400
    b = rng.choice(np.flatnonzero(role == "plate"), n)
    xl = lo[b] + rng.random((n, 3)) * (hi[b] - lo[b])
    pos = stack.to_global(xl)
    st = pd.DataFrame({"run": 1, "subrun": 4001, "event": np.arange(1, n + 1), "mukey": 1, "pdg": -13, "charge": 1,
                       "box": b, "material": mat[b], "row": row[b], "layer": lay[b], "role": role[b],
                       "t": 5000.0, "tagged": True, "t_tag": 4990.0})
    st[["x", "y", "z"]] = pos
    st.to_parquet(tmp_path / "stops.parquet")
    out, summ = tmp_path / "golden.parquet", tmp_path / "golden.json"
    M.main(["golden", "--plan", str(plan), "--name", "toy", "--stops", str(tmp_path / "stops.parquet"),
            "--mode", "gun", "--charge", "1", "--decays", "1000", "--batch", "500", "--seed", "3",
            "--digi-cond", os.environ["M2FS_W11_DIGI_COND"], "--reco-cond", os.environ["M2FS_W11_RECO_COND"],
            "--drift-source", os.environ["M2FS_W11_DRIFT"], "--calo-library", os.environ["M2FS_W7_LIBRARY"],
            "--calo-inputs", os.environ["M2FS_CAL1_INPUTS"], "--dtype", dtype, "--out", str(out),
            "--summary", str(summ), "--save-entrants", str(tmp_path / "entrants.parquet")])
    r = pd.read_parquet(out)
    s = json.loads(summ.read_text())
    c = s["counts"]
    print(f"{dtype}: {c}, seconds {s['seconds']}")
    assert len(r) == 1000 and r.event.is_unique and s["offset_ns"] == 650.0
    assert r.e_escaped.mean() > 0.3 and r.at_envelope.sum() > 50 and (r.good_lines > 0).sum() > 10
    for pre in ("", "gun_"):
        cuts = [pre + k for k in GD.CUTS]
        v = r[cuts].astype("boolean").fillna(False).to_numpy()
        assert (v[:, 1:] <= v[:, :-1]).all()
    assert r.gun_g4_pointing.sum() >= r.g4_pointing.sum() and r.gun_g4_pointing.sum() > 0
    assert c["calo_entrants"] > 0 and c["calo_late"] == 0
    # W7's library has no e+ donors: every positron entrant is unsupported, so no cluster and no gun golden. This
    # states the S5 gap; it changes when a decay-electron e+- library is added. The stopper's photons (pdg 22, Chain
    # photons="uncollided") may draw W7's gamma donors (shower secondaries), so every draw is a photon's.
    ent = pd.read_parquet(tmp_path / "entrants.parquet")
    assert len(ent) == c["calo_entrants"] and set(ent.event) <= set(r.event)
    from calofastsim.showers import entrants as EN
    from stopperfastsim import calo_entry as CE
    pos = ent.pdg.to_numpy() == -11
    cov = CE.coverage(EN.load(os.environ["M2FS_W7_LIBRARY"])[0], ent[pos])
    assert pos.sum() > 0 and (cov.n_cell == 0).all() and cov.E_nearest.isna().all()
    assert set(ent.pdg) <= {-11, 22} and (ent.pdg == 22).sum() == c["photon_entrants"]
    assert c["calo_unsupported"] >= pos.sum() and c["calo_draws"] + c["calo_unsupported"] == c["calo_entrants"]
    assert 0 < c["photon_entrants"] and c["calo_draws"] <= c["photon_entrants"]
    # no golden: the gamma donors W7 has are low-energy shower secondaries (no 10 MeV cluster from a photon alone)
    assert c["gun_golden"] == 0
    assert c["photons"] >= c["photon_above_e_min"] == c["photon_interacted"] + c["photon_missed"] + c["photon_entrants"]
    assert s["photons"] == "uncollided"
    assert c["steps_outside_window"] <= 0.01 * c["straw_steps"]
    # golden-calo on the saved entrants with the same library: the same entrants and G1-G4, no positron cluster
    redo, rsum = tmp_path / "redo.parquet", tmp_path / "redo.json"
    M.main(["golden-calo", "--rows", str(out), "--entrants", str(tmp_path / "entrants.parquet"),
            "--golden-summary", str(summ), "--calo-library", os.environ["M2FS_W7_LIBRARY"],
            "--calo-inputs", os.environ["M2FS_CAL1_INPUTS"], "--dtype", dtype, "--out", str(redo),
            "--summary", str(rsum)])
    rr = pd.read_parquet(redo)
    rc = json.loads(rsum.read_text())["counts"]
    assert rr.event.tolist() == r.event.tolist() and str(rr.golden.dtype) == "boolean"
    assert rc["calo_entrants"] == c["calo_entrants"] and rc["calo_unsupported"] == c["calo_unsupported"]
    assert rc["golden"] == 0 and rc["gun_golden"] == 0
    assert rc["s5_entrants_moved"] == 0 and rc["s5_entrants_dropped"] == 0      # saved under the current S5 rule
    # the positron entrants alone through the same chain: not one draw (the gap the electron-only run stated)
    ent[pos].to_parquet(tmp_path / "positrons.parquet")
    (tmp_path / "pos_src.json").write_text(json.dumps(dict(s, entrants=str(tmp_path / "positrons.parquet"))))
    M.main(["golden-calo", "--rows", str(out), "--entrants", str(tmp_path / "positrons.parquet"),
            "--golden-summary", str(tmp_path / "pos_src.json"), "--calo-library", os.environ["M2FS_W7_LIBRARY"],
            "--calo-inputs", os.environ["M2FS_CAL1_INPUTS"], "--dtype", dtype, "--out", str(tmp_path / "pos.parquet"),
            "--summary", str(tmp_path / "pos.json")])
    pc = json.loads((tmp_path / "pos.json").read_text())["counts"]
    assert pc["calo_entrants"] == pos.sum() and pc["calo_draws"] == 0 and pc["calo_unsupported"] == pos.sum()
    # the same with the disks moved 1 m downstream, clusters and entrants written out
    shifted, ssum = tmp_path / "shift.parquet", tmp_path / "shift.json"
    M.main(["golden-calo", "--rows", str(out), "--entrants", str(tmp_path / "entrants.parquet"),
            "--golden-summary", str(summ), "--calo-library", os.environ["M2FS_W7_LIBRARY"],
            "--calo-inputs", os.environ["M2FS_CAL1_INPUTS"], "--dtype", dtype, "--out", str(shifted),
            "--summary", str(ssum), "--calo-shift-z", "1000", "--clusters-out", str(tmp_path / "cl.parquet"),
            "--entrants-out", str(tmp_path / "ent_shift.parquet")])
    sj = json.loads(ssum.read_text())
    sc = sj["counts"]
    assert sj["calo_shift_z_mm"] == 1000.0
    assert sc["s5_shift_moved"] + sc["s5_shift_dropped"] == c["calo_entrants"] and sc["s5_shift_dropped"] > 0
    es = pd.read_parquet(tmp_path / "ent_shift.parquet")
    assert len(es) == sc["s5_shift_moved"] == sc["calo_entrants"] and set(es.stop) <= set(ent.stop)
    assert list(pd.read_parquet(tmp_path / "cl.parquet").columns) == KEY + ["stop", "disk", "e_mev", "t", "x", "y"]


def test_golden_calo_refuses_disks_moved_upstream(monkeypatch, tmp_path):
    """The command line refuses a negative --calo-shift-z before reading anything (move_disks would too)."""
    monkeypatch.delenv("HEPSIMK_DEVICE_FLOAT", raising=False)
    with pytest.raises(SystemExit, match="downstream"):
        M.main(["golden-calo", "--rows", "r", "--entrants", "e", "--golden-summary", str(tmp_path / "none.json"),
                "--calo-library", "l", "--calo-inputs", "c", "--out", "o", "--summary", "s",
                "--calo-shift-z", "-5"])
    from stopperfastsim import calo_entry as CE
    with pytest.raises(ValueError, match="downstream"):
        CE.move_disks(pd.DataFrame({"disk": [0]}), SimpleNamespace(ids=np.array([0])), -5.0,
                      np.random.default_rng(0))


def test_pulses_refuses_an_empty_batch():
    with pytest.raises(SystemExit, match="at least 1"):
        M.main(["pulses", "--plan", "p", "--name", "n", "--stops", "s", "--batch", "0", "--out", "o",
                "--summary", "j"])


@pytest.mark.skipif(not os.environ.get("M2FS_DATA"), reason="needs the extracted GDML ($M2FS_DATA)")
def test_pulses_command_on_the_toy(tmp_path):
    """The `pulses` command end to end: mu+ and mu- stops in the toy's plates, one untagged; each tagged stop thrown
    three times. One row per decay at a tagged stop, unique keys, a pulse where a counter has >= threshold, the delay
    the decay time after the tag; mu- captures in aluminium give no pulse."""
    pytest.importorskip("hepsimkernels.estep")
    from trkfastsim import geometry as tg
    from trkfastsim.sim import run as trk_run
    spec = tmp_path / "toy.json"
    spec.write_text(json.dumps(T.SPEC))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"stacks": [{"name": "toy", "spec": "toy.json", "tilt_deg": 90.0}]}))
    rule = tmp_path / "rule.json"
    rule.write_text(json.dumps({"roles": ["up", "down"], "threshold_mev": 1.0, "veto": None, "bar_width_mm": 50.0}))
    e = M.load_plan(str(plan))[0]
    stack, _ = M.stack_for(e["spec"], e["gap"], e["pose"], e["y"], e["x"], tg.from_gdml(trk_run.default_gdml()))
    lo, hi, mat, row, lay, role = stack.boxes()
    rng = np.random.default_rng(5)
    n = 300
    b = rng.choice(np.flatnonzero(role == "plate"), n)
    q = np.where(np.arange(n) % 2, 1, -1)
    st = pd.DataFrame({"run": 1, "subrun": 4001, "event": np.arange(1, n + 1), "mukey": 1, "pdg": -13 * q,
                       "charge": q, "box": b, "material": mat[b], "row": row[b], "layer": lay[b], "role": role[b],
                       "t": 5000.0, "tagged": np.arange(n) != 0, "t_tag": np.where(np.arange(n) != 0, 4990.0, np.nan)})
    st[["x", "y", "z"]] = stack.to_global(lo[b] + rng.random((n, 3)) * (hi[b] - lo[b]))
    st.to_parquet(tmp_path / "stops.parquet")
    M.main(["pulses", "--plan", str(plan), "--name", "toy", "--stops", str(tmp_path / "stops.parquet"),
            "--tag-rule", str(rule), "--repeat", "3", "--chunk", "2", "--batch", "200",
            "--out", str(tmp_path / "p.parquet"), "--summary", str(tmp_path / "p.json")])
    r = pd.read_parquet(tmp_path / "p.parquet")
    s = json.loads((tmp_path / "p.json").read_text())
    assert len(r) == 3 * (n - 1) == s["counts"]["decays"] and not r.duplicated(KEY).any()
    assert sorted(set(r.subrun)) == [2000, 2001, 2002] and r.src_row.min() == 1
    assert r.pulse.sum() == s["counts"]["pulses"] and 0.05 < r.pulse.mean() < 1.0      # sanity band only
    p = r[r.pulse]
    np.testing.assert_allclose(p.pulse_delay_ns, p.t + p.decay_dt - p.t_tag)
    assert (p.pulse_edep >= 1.0).all() and r[~r.pulse].pulse_delay_ns.isna().all()
    assert not r[(r.e_pdg == 0)].pulse.any() and (r.e_pdg == 0).sum() > 0             # captures: no pulse


def test_chain_carries_the_stopper_photons_into_the_stop_calo_event(monkeypatch):
    """S3a's photons go to calo_entry.photon_entrants with the chain's mode and threshold; their entrants join the
    electrons' (kept entrants hold both) and the counts carry the photon numbers; photons=None calls nothing; a mode
    outside the three is refused."""
    from stopperfastsim import calo_entry as CE
    from stopperfastsim import electrons as EL
    p = CH.sample_stops(_stops(), "each", np.random.default_rng(1))
    d = _decays(p, None)
    ch = _stub_chain(monkeypatch, d, keep_entrants=True)
    leave = EL.leave_stopper

    def leave_ph(dec, ew, rng):
        el, _, r = leave(dec, ew, rng)
        return el, pd.DataFrame({"stop": [0, 2], "energy": [20.0, 5.0]}), r

    seen = {}

    def ph_ent(photons, dec, ew, geo, rng, e_min, attenuate, pad):
        seen.update(n=len(photons), e_min=e_min, attenuate=attenuate, pad=pad)
        out = dec[KEY].iloc[photons.stop].reset_index(drop=True).assign(stop=photons.stop.to_numpy(), pdg=22)
        return out, dict(photons=len(photons), above_e_min=len(photons), interacted=0, missed=0)

    monkeypatch.setattr(EL, "leave_stopper", leave_ph)
    monkeypatch.setattr(CE, "photon_entrants", ph_ent)
    rows, c = ch.run(d, np.random.default_rng(3), None)
    assert seen == dict(n=2, e_min=CE.PHOTON_E_MIN_MEV, attenuate=True, pad=EL.PAD_MM)
    with pytest.raises(ValueError, match="photon_e_min"):
        CH.Chain(ch.stack, None, ch.dc, None, None, envelope=ch.envelope, photon_e_min=0.0)
    assert c["counts"]["photons"] == 2 and c["counts"]["photon_entrants"] == 2
    assert (c["entrants"].pdg == 22).sum() == 2 and len(c["entrants"]) == len(d) + 2
    seen.clear()
    ch.photons = None
    rows, c = ch.run(d, np.random.default_rng(3), None)
    assert not seen and "photons" not in c["counts"] and len(c["entrants"]) == len(d)
    with pytest.raises(ValueError, match="photons"):
        CH.Chain(ch.stack, None, ch.dc, None, None, envelope=ch.envelope, photons="some")
