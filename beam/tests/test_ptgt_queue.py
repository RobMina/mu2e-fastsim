"""beamfastsim.ptgt_queue: the Mu2e wrapper over hependpoints.dirqueue (submit, claim, finish, orphans, the worker
through dirqueue.serve), the data pin, and one batch split back into per-design numbers from a shared tsdevice output
(fake chain and tsdevice; no JAX run)."""
import argparse
import json
import threading
import time

import numpy as np
import pytest
from hependpoints import dirqueue

from beamfastsim import ptgt_point as PP
from beamfastsim import ptgt_queue as Q


def _req(q, **kw):
    r = dict(rod=[160.0, 3.0, 3.0, 3.0], pot=1000, seed=1, dtype="float32", platform="gpu", data_sha256=None, **kw)
    return r


def test_submit_waits_for_the_worker_and_copies_its_result(tmp_path):
    q, out = tmp_path / "q", tmp_path / "out"

    def fake_worker():
        while True:
            got = Q.take(q, batch=4, gather_s=0.0)
            if got:
                for r in got:
                    Q.finish(q, r, metrics={"stops_per_pot": 1e-3}, point={"id": r["id"]})
                return
            time.sleep(0.05)
    t = threading.Thread(target=fake_worker)
    t.start()
    m = Q.submit_and_wait(q, _req(q), out, wait_s=10, poll_s=0.05)
    t.join()
    assert m == {"stops_per_pot": 1e-3} and json.loads((out / "point.json").read_text())["id"]
    assert not list((q / "req").iterdir()) and not list((q / "run").iterdir())


def test_worker_error_and_timeout_reach_the_client(tmp_path):
    q = tmp_path / "q"
    threading.Thread(target=lambda: (time.sleep(0.2), [Q.finish(q, r, error="boom") for r in Q.take(q, 1, 0.0)])).start()
    with pytest.raises(RuntimeError, match="^ptgt_queue worker: boom"):
        Q.submit_and_wait(q, _req(q), tmp_path / "o1", wait_s=10, poll_s=0.05)
    with pytest.raises(TimeoutError, match="^ptgt_queue: no result for .* after 0 s"):
        Q.submit_and_wait(q, _req(q), tmp_path / "o2", wait_s=0.2, poll_s=0.05)


def test_take_waits_for_a_full_batch_or_the_gather_time_and_orphans_requeue(tmp_path):
    q = tmp_path / "q"
    for sub in ("req", "run", "done"):
        (q / sub).mkdir(parents=True)
    now = time.time()
    for i in range(3):
        (q / "req" / f"r{i}.json").write_text(json.dumps(dict(_req(q), id=f"r{i}", submitted=now - 10 + i)))
    assert Q.take(q, batch=5, gather_s=60, now=now) == []            # not full, oldest waited 10 s < 60 s
    got = Q.take(q, batch=2, gather_s=60, now=now)                     # full batch: the two oldest
    assert [r["id"] for r in got] == ["r0", "r1"] and len(list((q / "run").iterdir())) == 2
    # claims without a worker: left alone for the claim grace (one being recorded right now), then requeued
    assert Q.requeue_orphans(q) == 0 and len(list((q / "run").iterdir())) == 2
    assert Q.requeue_orphans(q, now=time.time() + 2 * dirqueue.CLAIM_GRACE_S) == 2
    assert len(list((q / "req").iterdir())) == 3
    assert [r["id"] for r in Q.take(q, batch=5, gather_s=5, now=now)] == ["r0", "r1", "r2"]


def test_orphans_of_a_live_worker_stay_and_finished_claims_are_released(tmp_path):
    q = tmp_path / "q"
    for sub in ("req", "run", "done"):
        (q / sub).mkdir(parents=True)
    now = time.time()
    for i in range(3):
        (q / "req" / f"r{i}.json").write_text(json.dumps(dict(_req(q), id=f"r{i}", submitted=now - 10 + i)))
    lock = dirqueue.lock_worker(q, "w1")
    try:
        got = Q.take(q, batch=3, gather_s=0, now=now, worker="w1")
        Q.finish(q, got[0], metrics={"stops": 1.0}, point={})
        (q / "run" / "r0.json").write_text(json.dumps(dict(got[0], worker="w1")))   # a claim its worker kept
        assert Q.requeue_orphans(q) == 0                                            # w1 holds its lock
        assert sorted(p.name for p in (q / "run").iterdir()) == ["r1.json", "r2.json"]
    finally:
        lock.close()
    assert Q.requeue_orphans(q) == 2 and sorted(p.name for p in (q / "req").iterdir()) == ["r1.json", "r2.json"]


def test_finish_writes_point_then_metrics_the_completion_marker(tmp_path):
    assert Q.OUTPUTS == ("point.json", "metrics.json")
    q = tmp_path / "q"
    Q.finish(q, dict(id="r0"), metrics={"stops": 2.0}, point={"key": "k"})
    d = q / "done" / "r0"
    assert json.loads((d / "metrics.json").read_text()) == {"stops": 2.0}
    assert json.loads((d / "point.json").read_text()) == {"key": "k"}
    assert (d / "point.json").stat().st_mtime_ns <= (d / "metrics.json").stat().st_mtime_ns
    Q.finish(q, dict(id="r1"), error="chain: boom")
    assert (q / "done" / "r1" / "error.txt").read_text() == "chain: boom"
    assert not (q / "done" / "r1" / "metrics.json").exists()


def _worker_queue(tmp_path, n):
    q = tmp_path / "q"
    for sub in ("req", "run", "done"):
        (q / sub).mkdir(parents=True)
    for i in range(n):
        (q / "req" / f"r{i}.json").write_text(json.dumps(dict(_req(q), id=f"r{i}", submitted=time.time() - 100 + i)))
    return q


def test_worker_serves_through_dirqueue_with_its_lock_and_the_mu2e_batch(tmp_path, monkeypatch):
    q = _worker_queue(tmp_path, 3)
    seen = []

    def fake_run_batch(queue, reqs, base, run_chain, run_ts, data_sha):
        assert base == "BASE" and run_chain == "CHAIN" and run_ts == "TS" and data_sha == {}
        locks = list((queue / "workers").glob("*.lock"))
        assert len(locks) == 1 and dirqueue.worker_alive(queue, locks[0].stem)
        for r in reqs:
            seen.append(r["id"])
            assert json.loads((queue / "run" / f"{r['id']}.json").read_text())["worker"] == locks[0].stem
            Q.finish(queue, r, metrics={"stops": 1.0}, point={"id": r["id"]})
        return 0.1
    monkeypatch.setattr(Q, "run_batch", fake_run_batch)
    logs = []
    n = Q.worker(q, "BASE", batch=2, gather_s=0.0, idle_s=0.2, run_chain="CHAIN", run_ts="TS", poll_s=0.02,
                 log=logs.append)
    assert n == 3 and seen == ["r0", "r1", "r2"] and any("idle" in s for s in logs)
    assert all((q / "done" / f"r{i}" / "metrics.json").exists() for i in range(3))
    assert not list((q / "run").iterdir()) and not list((q / "workers").iterdir())


def test_worker_errors_requests_a_batch_left_unfinished_or_raised_on(tmp_path, monkeypatch):
    q = _worker_queue(tmp_path, 2)
    monkeypatch.setattr(Q, "run_batch", lambda queue, reqs, *a: 0.1)          # finishes nothing
    assert Q.worker(q, None, batch=2, gather_s=0.0, idle_s=0.1, poll_s=0.02, log=lambda s: None) == 2
    assert "did not finish" in (q / "done" / "r0" / "error.txt").read_text()
    q = _worker_queue(tmp_path / "b", 1)

    def boom(queue, reqs, *a):
        raise ValueError("bad bank")
    monkeypatch.setattr(Q, "run_batch", boom)
    with pytest.raises(ValueError):
        Q.worker(q, None, batch=1, gather_s=0.0, idle_s=0.1, poll_s=0.02, log=lambda s: None)
    assert "ValueError: bad bank" in (q / "done" / "r0" / "error.txt").read_text()


def test_check_data():
    r = dict(data_sha256={"bank.npz": "a" * 64, "ts.gdml": "b" * 64})
    assert Q.check_data(r, {"bank.npz": "a" * 64, "ts.gdml": "b" * 64}) is None
    assert "bank.npz" in Q.check_data(r, {"bank.npz": "c" * 64, "ts.gdml": "b" * 64})
    assert Q.check_data(dict(data_sha256=None), {}) is None


def _reference(path, n, pot):
    np.savez(path, pdg=np.where(np.arange(n) % 2, 13, -211), parent_shard_event_counts=np.array([pot]),
             build_meta=np.array([json.dumps({"heat": {"peak_Gy_per_pot": 2e-9, "peak_Gy_err": 1e-11,
                                                         "total_MeV_per_pot": 900.0}})]))


def test_run_batch_splits_one_tsdevice_pass_into_per_design_numbers(tmp_path, monkeypatch):
    q = tmp_path / "q"
    for sub in ("req", "run", "done"):
        (q / sub).mkdir(parents=True)
    monkeypatch.setattr(Q, "hashes", lambda base: ("b" * 64, "s" * 64, "m" * 64))
    sizes = {160.0: 40, 200.0: 60}

    def run_chain(argv):
        rod = float(argv[argv.index("--rod") + 1])
        _reference(argv[argv.index("--out") + 1], sizes[rod], int(argv[argv.index("--pot") + 1]))

    def run_ts(argv):
        i = argv.index("--reference")
        refs = argv[i + 1:argv.index("--gdml")]
        batch = np.concatenate([np.full(len(np.load(r)["pdg"]), k) for k, r in enumerate(refs)])
        fate = np.zeros(len(batch), int)
        fate[np.flatnonzero(batch == 0)[:4]] = 1                     # design 0: 4 stops
        fate[np.flatnonzero(batch == 1)[:9]] = 1                     # design 1: 9 stops
        np.savez(argv[argv.index("--out") + 1], batch=batch, ds_fate=fate, pdg_ds=np.full(len(batch), 13))
        assert argv[argv.index("--pool") + 1] == str(PP.TS_POOL["gpu"])

    base = argparse.Namespace(platform="gpu", pool=None, bank="bank.npz", slab_bank="slab.npz", ps_map="PSMap.header",
                              cache=str(tmp_path / "cache"), gdml="ts.gdml", field_config="cfg", offline_root="off",
                              maps="maps", ds_geom="ds.txt", ds_offline_root=None, ds_map="DSMap.header")
    reqs = []
    for i, rod in enumerate((160.0, 200.0)):
        r = dict(_req(q), id=f"r{i}", rod=[rod, 3.0, 3.0, 3.0], pot=1000)
        (q / "run" / f"r{i}.json").write_text(json.dumps(r))
        reqs.append(r)
    bad = dict(_req(q), id="r2", data_sha256={"bank.npz": "x" * 64})
    Q.run_batch(q, reqs + [bad], base, run_chain, run_ts, {"bank.npz": "y" * 64})
    m0 = json.loads((q / "done" / "r0" / "metrics.json").read_text())
    m1 = json.loads((q / "done" / "r1" / "metrics.json").read_text())
    assert (m0["stops"], m1["stops"]) == (4.0, 9.0) and m0["stops_per_pot"] == pytest.approx(4e-3)
    assert m0["ts_entrances"] == 40 and m1["ts_entrances"] == 60 and m0["batch_size"] == 2.0
    assert m0["peak_heat_Gy_per_pot"] == pytest.approx(2e-9) and m0["cached"] == 0.0
    p1 = json.loads((q / "done" / "r1" / "point.json").read_text())
    assert p1["queue"]["batch"] == 1 and p1["queue"]["members"] == ["r0", "r1"]
    assert "bank.npz" in (q / "done" / "r2" / "error.txt").read_text()
    assert not list((q / "run").iterdir())
    # the second evaluation of a design reuses its cached chain output
    Q.run_batch(q, [dict(reqs[0], id="r3")], base, run_chain, run_ts, {})
    assert json.loads((q / "done" / "r3" / "metrics.json").read_text())["cached"] == 1.0


def test_run_batch_serves_one_family_and_scores_stickman_plates(tmp_path, monkeypatch):
    q = tmp_path / "q"
    for sub in ("req", "run", "done"):
        (q / sub).mkdir(parents=True)
    monkeypatch.setattr(Q, "hashes", lambda base: ("b" * 64, "s" * 64, "m" * 64))
    geom = tmp_path / "stickman.txt"
    geom.write_text("int targetPS_numberOfPlates = 5;\ndouble targetPS_supportRingLength = 8.1;\n"
                    "double targetPS_spacerHalfLength = 1.5;\n")
    seen = []

    def run_chain(argv):
        seen.append(argv)
        assert "--stickman-6d" in argv and argv[argv.index("--material") + 1] == "Inconel718"
        out = argv[argv.index("--out") + 1]
        mev, mass = np.arange(1.0, 8.0), np.full(7, 2.0)
        heat = dict(peak_Gy_per_pot=1e-9, peak_Gy_err=1e-11, total_MeV_per_pot=float(mev.sum()),
                    slice_MeV_per_g_per_pot=(mev / mass).tolist(), mass_g=mass.tolist())
        np.savez(out, pdg=np.full(30, 13), parent_shard_event_counts=np.array([1000]),
                 build_meta=np.array([json.dumps(dict(heat=heat))]))

    def run_ts(argv):
        i = argv.index("--reference")
        refs = argv[i + 1:argv.index("--gdml")]
        batch = np.concatenate([np.full(len(np.load(r)["pdg"]), k) for k, r in enumerate(refs)])
        np.savez(argv[argv.index("--out") + 1], batch=batch, ds_fate=np.ones(len(batch), int),
                 pdg_ds=np.full(len(batch), 13), ts_fate=np.ones(len(batch), int), ts_pdg=np.full(len(batch), -13))

    base = argparse.Namespace(platform="gpu", pool=None, bank="bank.npz", slab_bank="slab.npz", ps_map="PSMap.header",
                              cache=str(tmp_path / "cache"), gdml="ts.gdml", field_config="cfg", offline_root="off",
                              maps="maps", ds_geom="ds.txt", ds_offline_root=None, ds_map="DSMap.header",
                              family="stickman", stickman_geom=str(geom))
    good = dict(_req(q), id="s0", family="stickman", stickman=[3.0, 3.0, 3.0, 70.0, 1.0, 1.0], pot=1000)
    rod = dict(_req(q), id="s1", rod=[160.0, 3.0, 3.0, 3.0], pot=1000)
    for r in (good, rod):
        (q / "run" / f"{r['id']}.json").write_text(json.dumps(r))
    Q.run_batch(q, [good, rod], base, run_chain, run_ts, {})
    m = json.loads((q / "done" / "s0" / "metrics.json").read_text())
    assert m["stops"] == 30.0 and m["length_mm"] == pytest.approx(70.0) and m["ts5_mu_pm_per_pot"] == pytest.approx(0.03)
    assert "peak_plate_dose_Gy_per_pot" in m and len(seen) == 1
    p = json.loads((q / "done" / "s0" / "point.json").read_text())
    assert p["stickman"] == good["stickman"] and "rod" not in p
    assert "family rod" in (q / "done" / "s1" / "error.txt").read_text()
    # the t form (Mu2eBO prodtarget6d knobs): served by the same worker, its own cache key, recorded as such
    six = dict(_req(q), id="s2", family="stickman6d", stickman=[3.0, 3.0, 3.0, 6.0, 7.0, 8.0], pot=1000)
    (q / "run" / "s2.json").write_text(json.dumps(six))
    Q.run_batch(q, [six], base, run_chain, run_ts, {})
    assert len(seen) == 2 and seen[1][seen[1].index("--stickman-6d") + 4:seen[1].index("--stickman-6d") + 7] == \
        ["6.0", "7.0", "8.0"]
    p = json.loads((q / "done" / "s2" / "point.json").read_text())
    assert p["stickman_form"] == "t" and p["t_ctrl"] == [6.0, 7.0, 8.0] and p["key"] != \
        json.loads((q / "done" / "s0" / "point.json").read_text())["key"]
