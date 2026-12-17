"""runchain --save-gen / native --save-reco and the source-compare analysis on synthetic shards (no detector assets)."""
import json

import numpy as np
import pandas as pd
import pytest

from test_e2e_bench import pipeline  # noqa: F401  (fixture)

from crvfastsim.analyses import runchain
from crvfastsim.analyses import sourcecompare as SC
from crvfastsim.cli import build_parser

COLS = ["run", "subrun", "event", "idx", "pdg", "genid", "x", "y", "z", "px", "py", "pz", "e", "t"]


def frame(rows, subrun):
    """rows: (event, pdg, px, py, pz) at the origin of a 10 m box top."""
    out = pd.DataFrame([dict(run=1400, subrun=subrun, event=e, idx=i, pdg=pdg, genid=5, x=0.0, y=5000.0, z=0.0,
                             px=px, py=py, pz=pz, e=float(np.sqrt(px * px + py * py + pz * pz)), t=0.0)
                        for i, (e, pdg, px, py, pz) in enumerate(rows)], columns=COLS)
    for c in ("run", "subrun", "event", "idx", "pdg", "genid"):
        out[c] = out[c].astype(np.int32)
    return out


def test_save_gen_admission():
    with pytest.raises(ValueError, match="save-gen"):
        runchain.run(["gen.root"], "unused", save_gen="g.npz")
    a = build_parser().parse_args(["runchain", "native", "--gen", "cosmicmu", "--gen-events", "3",
                                   "--save-gen", "g.npz", "--save-reco", "r.npz"])
    assert a.save_gen == "g.npz" and a.save_reco == "r.npz"
    a = build_parser().parse_args(["source-compare", "a=x", "b=y", "--gdml", "w.gdml", "--pair", "a", "b:mu1",
                                   "--plot", "g=b,b:mu1,a"])
    assert a.pair == [["a", "b:mu1"]] and a.plot == ["g=b,b:mu1,a"] and a.trk_margin == 0.0


def test_native_save_gen_and_reco(pipeline, monkeypatch, tmp_path):  # noqa: F811
    from mu2efastsim import cosmic_cry

    class Source:
        def __init__(self, config, seed):
            self.seed = seed

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def generate(self, count, subrun, first_event=1):
            rows = [(first_event + k, 13, 0.0, -1000.0, 0.0) for k in range(count)]
            return frame(rows, subrun), None, {"generator": "fixture", "seed": self.seed, "accepted_events": count,
                                               "live_seconds": 0.5, "event_range": {"run": 1400, "subrun": subrun,
                                               "first_event": first_event, "last_event": first_event + count - 1}}

    monkeypatch.setattr(cosmic_cry.CosmicConfig, "extracted", lambda _: None)
    monkeypatch.setattr(cosmic_cry, "CosmicSource", Source)
    monkeypatch.setattr(runchain, "_sector_maps", lambda geom, ccfg, names: {
        "bar_sector": np.zeros(2, np.int64), "bar_sectortype": np.full(2, 99, np.int64),
        "sector_names": np.asarray(["EX"]), "sector_type": np.asarray([99]), "type_names": np.str_('{"99": "EX"}')})
    g, r = tmp_path / "s.gen.npz", tmp_path / "s.reco.npz"
    runchain.run(["native"], str(tmp_path / "o"), gen="native", gen_events=3, gen_chunk=2, gen_seed=7, gen_subrun=2,
                 save_gen=str(g), save_reco=str(r), library=pipeline["library"], calib="nominal",
                 gdml=pipeline["gdml"])
    G, R = np.load(g), np.load(r)
    assert G["ev"].tolist() == [(2 << 20) | e for e in (1, 2, 3)]
    assert G["pdg"].tolist() == [13, 13, 13] and float(G["live_seconds"]) == 1.0 == float(R["live_seconds"])
    assert int(G["accepted_events"]) == 3 == int(R["n_events"])
    assert json.loads(str(G["receipt"]))["seed"] == 7
    assert R["bar_sectortype"].tolist() == [99, 99] and json.loads(str(R["type_names"])) == {"99": "EX"}
    assert len(R["cl_event"]) == 2 and len(R["p_ev"]) == 2      # one cluster and one pulse per chunk (fixture)
    assert set(R["cl_event"].tolist()) <= set(G["ev"].tolist()) and set(R["p_ev"].tolist()) <= set(G["ev"].tolist())
    assert str(R["device_float"]) in ("float32", "float64") and set(json.loads(str(R["tier1b"]))) == {
        "set", "options", "library_sha256"}


def write_arm(d, seed, rows, clusters, pulses, live, subrun=1, run_config="extracted_v04", device_float="float64"):
    """One shard: rows (event, pdg, px, py, pz); clusters [(event, type)]; pulses [(event, bar)]."""
    d.mkdir(parents=True, exist_ok=True)
    gen = frame(rows, subrun)
    n = len(set(e for e, *_ in rows))
    runchain._save_gen(d / f"s{seed}.gen.npz", [gen], {"generator": f"gen{d.name}", "seed": seed,
                                                       "accepted_events": n, "live_seconds": live})
    key = lambda e: (subrun << 20) | e   # noqa: E731
    out = [{"cl_event": np.array([key(e) for e, _ in clusters], np.int64),
            "cl_type": np.array([t for _, t in clusters], np.int64),
            "pulses": {"ev": np.array([key(e) for e, _ in pulses], np.int64),
                       "bar": np.array([b for _, b in pulses], np.int64)}}]
    runchain._save_reco(d / f"s{seed}.reco.npz", out, n, run_config, extra={
        "bar_sector": np.array([0, 1]), "bar_sectortype": np.array([2, 3]), "sector_names": np.asarray(["T1", "T2"]),
        "sector_type": np.array([2, 3]), "type_names": np.str_('{"2": "T1", "3": "T2"}'),
        "live_seconds": np.float64(live), "device_float": np.str_(device_float)})


def test_source_compare_synthetic(monkeypatch, tmp_path):
    from mu2efastsim.cosmic_prefilter import Envelope
    down, slant = (0.0, -1000.0, 0.0), (600.0, -800.0, 0.0)
    cry = [(1, 13, *down), (2, 13, *down), (2, 22, *down), (3, -13, *down), (3, 13, *slant), (4, 11, *down)]
    write_arm(tmp_path / "cry", 1, cry, clusters=[(1, 2), (1, 2), (3, 3)], pulses=[(1, 0), (1, 0), (3, 1)], live=2.0)
    mu = [(1, 13, *down), (2, -13, *slant), (3, 13, *down), (4, 13, *down)]
    write_arm(tmp_path / "mu", 1, mu, clusters=[(1, 2), (3, 2)], pulses=[(1, 0), (3, 0)], live=1.0)
    write_arm(tmp_path / "mu", 2, [(1, 13, *down)], clusters=[], pulses=[], live=1.0, subrun=1)   # same subrun, 2nd shard
    crv = Envelope.box("CRSmother_CRV_T1", "crv", (-100, 0, -100), (100, 100, 100))    # straight down only
    trk = Envelope.box("TrackerMother", "trk", (2000, 0, -500), (4000, 2000, 500))       # the slanted line only
    monkeypatch.setattr(SC, "envelopes", lambda gdml: ([crv], trk))
    res = SC.run([f"cry={tmp_path / 'cry'}", f"mu={tmp_path / 'mu'}"], str(tmp_path / "out"), gdml="fake.gdml",
                 pair=[["mu", "cry"], ["mu", "cry:mu1"]], plot=["g=cry,cry:mu1,mu"])
    c = res["arms"]["cry"]["classes"]
    assert [c[k]["events"] for k in SC.CLASSES] == [1, 1, 1, 1]          # mu1, mu1x, muN, mu0
    assert res["arms"]["mu"]["classes"]["mu1"]["events"] == 5 and res["arms"]["mu"]["live_seconds"] == 2.0
    s = res["summaries"]
    assert s["cry"]["counts"]["muons"] == 4 and s["cry:mu1"]["counts"]["muons"] == 1
    assert s["cry"]["counts"]["muons_crossing_CRSmother_CRV_T1"] == 3
    assert s["cry"]["counts"]["clusters_T1"] == 2 and s["cry"]["counts"]["events_with_clusters_T1"] == 1
    assert s["cry"]["counts"]["one_muon_events_tagged_T1"] == 1                  # event 1 (the muN event 3 is not)
    assert s["cry"]["counts"]["tracklike_muons"] == 1 and s["cry"]["counts"]["tracklike_tagged_muons"] == 1
    assert s["mu"]["counts"]["tracklike_tagged_muons"] == 0
    assert s["cry"]["spectra"]["mult_clusters_T1"].tolist() == [0, 1, 0, 0, 0]
    assert s["cry"]["spectra"]["mult_pulses_T1"].tolist()[:2] == [0, 1]
    r = res["pairs"][0]["result"]["rates"]["muons"]
    # cry muons per event 1, 1, 2: variance 1 + 1 + 4 (the two-muon event counts once, squared); mu: 5 single muons
    assert s["cry"]["variances"]["muons"] == 6 and s["mu"]["variances"]["muons"] == 5
    assert r["ratio"] == pytest.approx((5 / 2.0) / (4 / 2.0)) and r["err"] == pytest.approx(
        r["ratio"] * np.sqrt(5 / 5 ** 2 + 6 / 4 ** 2))
    assert s["cry"]["variances"]["clusters_T1"] == 4 and s["cry"]["variances"]["pulses_T1"] == 4   # event 1: 2 each
    assert res["pairs"][1]["result"]["rates"]["muons"]["ratio"] == pytest.approx(2.5 / 0.5)
    out = tmp_path / "out"
    assert (out / "summary.md").exists() and json.loads((out / "source_compare.json").read_text())["pairs"]
    assert sorted(p.name for p in out.glob("g_*.png")) == sorted(f"g_{k}.png" for k in (
        "muons", "crossing", "tagged", "multiplicity", "tracklike", "rates"))


def test_source_compare_refuses_inconsistent_shards(monkeypatch, tmp_path):
    from mu2efastsim.cosmic_prefilter import Envelope
    down = (0.0, -1000.0, 0.0)
    write_arm(tmp_path / "a", 1, [(1, 13, *down)], [], [], 1.0)
    write_arm(tmp_path / "a", 1, [(1, 13, *down)], [], [], 1.0, subrun=2)        # overwrites s1: fine, one shard
    write_arm(tmp_path / "b", 1, [(1, 13, *down)], [], [], 1.0)
    write_arm(tmp_path / "b", 2, [(1, 13, *down)], [], [], 1.0)
    np.savez(tmp_path / "b" / "s2.gen.npz", **dict(np.load(tmp_path / "b" / "s2.gen.npz"),
                                                    receipt=np.str_(json.dumps({"seed": 1, "generator": "genb"}))))
    env = (Envelope.box("CRSmother_CRV_T1", "crv", (-1, 0, -1), (1, 1, 1)),
           Envelope.box("TrackerMother", "trk", (5, 5, 5), (6, 6, 6)))
    monkeypatch.setattr(SC, "envelopes", lambda gdml: ([env[0]], env[1]))
    assert SC.run([f"a={tmp_path / 'a'}"], str(tmp_path / "o"), gdml="g")["arms"]["a"]["accepted"] == 1
    with pytest.raises(ValueError, match="repeat a seed"):
        SC.run([f"b={tmp_path / 'b'}"], str(tmp_path / "o"), gdml="g")
    write_arm(tmp_path / "c", 1, [(1, 13, *down)], [(9, 2)], [], 1.0)             # a cluster in an event with no rows
    with pytest.raises(ValueError, match="without generated rows"):
        SC.run([f"c={tmp_path / 'c'}"], str(tmp_path / "o"), gdml="g")
    write_arm(tmp_path / "d", 1, [(1, 13, *down)], [], [], 1.0)
    write_arm(tmp_path / "d", 2, [(1, 13, *down)], [], [], 1.0, device_float="float32")    # one arm, two floats
    with pytest.raises(ValueError, match="device_float differ from the arm's first shard"):
        SC.run([f"d={tmp_path / 'd'}"], str(tmp_path / "o"), gdml="g")
    write_arm(tmp_path / "e", 1, [(1, 13, *down)], [], [], 1.0, run_config="other")
    with pytest.raises(ValueError, match="run_config differ from arm a: the arms must share the world"):
        SC.run([f"a={tmp_path / 'a'}", f"e={tmp_path / 'e'}"], str(tmp_path / "o"), gdml="g")


def test_variances_and_chi2():
    h, w2 = SC._hist(np.array([0.5, 0.5, 0.5, 0.5, 2.5]), np.array([0.0, 1.0, 2.0]), np.array([0, 0, 0, 1, 2]))
    assert h.tolist() == [0, 4, 0, 1] and w2.tolist() == [0, 9 + 1, 0, 1]     # event 0: three entries in one bin
    assert SC._ratio(4, 10, 1.0, 4, 4, 1.0) == (1.0, pytest.approx(np.sqrt(10 / 16 + 4 / 16)))
    h, hr = np.array([100.0, 50.0, 5.0]), np.array([80.0, 50.0, 40.0])
    rate = SC._chi2(h, h, 1.0, hr, hr, 2.0)                          # bin 3 has < 10 entries in h: left out
    assert rate["ndf"] == 2 and rate["chi2"] == pytest.approx((100 - 40) ** 2 / 120 + (50 - 25) ** 2 / 62.5)
    shape = SC._chi2(h, h, 1.0, hr, hr, 2.0, shape=True)
    a, b = h[:2] / 155, hr[:2] / 170
    var = h[:2] / 155 ** 2 + hr[:2] / 170 ** 2
    assert shape["ndf"] == 1 and shape["chi2"] == pytest.approx(np.sum((a - b) ** 2 / var))
    assert SC._chi2(h, 4 * h, 1.0, hr, hr, 2.0)["chi2"] < rate["chi2"]   # multi-entry events widen the errors
    assert SC._chi2(np.array([20.0, 1.0]), np.array([20.0, 1.0]), 1.0, np.array([20.0, 1.0]),
                    np.array([20.0, 1.0]), 1.0, shape=True) is None   # one usable bin: no shape degree of freedom
