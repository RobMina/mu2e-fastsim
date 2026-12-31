"""W11 S5: straight lines from the tracker envelope to the first calo disk entry (front face or inner edge) in a
toy two-disk library geometry, the library coverage report, the extracted-frame shift of the disks, and the clusters
step (each stop's entrants placed in W7's window and moved back), with a stub chain and, given the W7 library and
calorimeter conditions ($M2FS_W7_LIBRARY, $M2FS_CAL1_INPUTS), with W7's chain."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from calofastsim.showers import entrants as E
from stopperfastsim import calo_entry as CE

DZ, FRONT_LOCAL, INNER_R, OUTER_R = 700.0, -110.0, 340.0, 700.0


def _library(entries=None):
    g = {"disk_disk": np.array([0, 1]), "disk_size_x": np.full(2, INNER_R), "disk_size_y": np.full(2, OUTER_R),
         "vd_id": np.array([73, 75, 77, 79]), "vd_position_z": np.array([FRONT_LOCAL, DZ + FRONT_LOCAL, 0.0, DZ])}
    for k, axis in enumerate("xyz"):
        g["disk_origin_" + axis] = np.array([0.0, DZ]) if axis == "z" else np.zeros(2)
        for coord in "xyz":
            g["disk_axis_" + axis + "_" + coord] = np.full(2, float(axis == coord))
    lib = {"geometry_" + k: v for k, v in g.items()}
    b = E.Binning()
    lib.update(bins_energy=np.array(b.energy), bins_cosine=np.array(b.cosine),
               bins_front_radius=np.array(b.front_radius), bins_inner_depth=np.array(b.inner_depth))
    if entries is not None:
        lib.update(entries)
    return lib


def _final(rows):
    f = pd.DataFrame(rows, columns=["x", "y", "z", "px", "py", "pz", "t", "status"])
    f["run"], f["subrun"], f["event"] = 1400, 1, np.arange(1, len(f) + 1)
    f["stop"], f["pdg"] = np.arange(len(f)), -11
    return f


def test_disk_geometry_from_the_library():
    g = CE.disk_geometry(_library(), shift="nominal")
    assert g.ids.tolist() == [0, 1] and g.front.tolist() == [FRONT_LOCAL, FRONT_LOCAL]
    assert g.inner.tolist() == [INNER_R] * 2 and g.outer.tolist() == [OUTER_R] * 2 and g.depth == (-200.0, 200.0)
    np.testing.assert_allclose(g.origin[1], [0, 0, DZ])


def test_entries_front_inner_edge_second_disk_and_misses():
    g = CE.disk_geometry(_library(), shift="nominal")
    s = np.sqrt(1 - 0.05 ** 2)
    f = _final([(400.0, 0.0, -1000.0, 0.0, 0.0, 30.0, 50.0, 0),       # front of disk 0, 890 mm on
                (0.0, 0.0, -100.0, 30.0 * s, 0.0, 30.0 * 0.05, 0.0, 0),  # in the hole, outward: inner edge of disk 0
                (800.0, 0.0, -1000.0, 0.0, 0.0, 30.0, 0.0, 0),        # beyond the outer radius: misses
                (0.0, 500.0, 200.0, 0.0, 0.0, 30.0, 0.0, 0),          # behind disk 0: front of disk 1
                (400.0, 0.0, -1000.0, 0.0, 0.0, 30.0, 0.0, 1),        # stopped in the tracker: not carried
                # crosses the inner radius at z -133, upstream of the front plane (Offline's inner-edge VD spans the
                # disk only): no inner-edge entry; at the front plane it is beyond the outer radius: misses
                (0.0, 0.0, -150.0, 30.0 * s, 0.0, 30.0 * 0.05, 0.0, 0)])
    ent, missed = CE.entrants_from_tracker(f, g, np.random.default_rng(0), loss=lambda rng, m, p, L: 1e-3 * L)
    assert missed == 2 and ent.stop.tolist() == [0, 1, 3]
    assert ent.face.tolist() == [E.FRONT, E.INNER, E.FRONT] and ent.disk.tolist() == [0, 0, 1]
    a = ent.iloc[0]
    T0 = np.hypot(30.0, CE.ME) - CE.ME
    assert (a.lx, a.ly, a.lz) == pytest.approx((400.0, 0.0, FRONT_LOCAL))
    assert a.T_entry == pytest.approx(T0 - 0.89)
    assert np.hypot(a.lpx, np.hypot(a.lpy, a.lpz)) == pytest.approx(np.sqrt(a.T_entry * (a.T_entry + 2 * CE.ME)))
    beta = np.sqrt(T0 * (T0 + 2 * CE.ME)) / (T0 + CE.ME)
    assert a.time == pytest.approx(50.0 + 890.0 / (beta * CE.C_MM_NS))
    b = ent.iloc[1]
    assert np.hypot(b.lx, b.ly) == pytest.approx(INNER_R) and b.lz == pytest.approx(-100.0 + 340.0 * 0.05 / s)
    assert ent.iloc[2].lz == pytest.approx(FRONT_LOCAL) and ent.iloc[2].ly == pytest.approx(500.0)
    q = CE.as_entrants(ent, [0, 1, 1])
    assert q["local_position"].shape == (3, 3) and q["event"].tolist() == [0, 1, 1]


def test_no_final_states():
    ent, missed = CE.entrants_from_tracker(pd.DataFrame(), CE.disk_geometry(_library(), shift="nominal"),
                                         np.random.default_rng(0))
    assert len(ent) == 0 and missed == 0


def test_coverage_counts_the_cell_and_the_nearest_donor():
    """Two e+ front donors on disk 0 (20 and 90 MeV, along the axis at radius 400): a 30 MeV e+ query at radius 400
    shares the 20 MeV donor's cell; an e- query has no donors of its species."""
    pos = np.array([[400.0, 0.0, FRONT_LOCAL]] * 2)
    pz = np.sqrt(np.array([20.0, 90.0]) ** 2 - CE.ME ** 2)
    mom = np.column_stack([np.zeros(2), np.zeros(2), pz])
    face = np.full(2, E.FRONT)
    energy, cosine, key, _ = E.entry_features(face, pos, mom, np.array([-11, -11]))
    cell, out = E.cells(face, energy, cosine, key, E.Binning())
    lib = _library({"entry_species": E.species_code(np.array([-11, -11])), "entry_face": face,
                    "entry_disk": np.zeros(2, np.int64), "entry_cell": cell, "entry_energy": energy})
    p30 = np.sqrt(30.0 ** 2 - CE.ME ** 2)
    ent = pd.DataFrame({"pdg": [-11, 11], "face": E.FRONT, "disk": 0, "time": 0.0, "lx": 400.0, "ly": 0.0,
                        "lz": FRONT_LOCAL, "lpx": 0.0, "lpy": 0.0, "lpz": p30})
    c = CE.coverage(lib, ent)
    assert c.n_cell.tolist() == [1, 0] and c.E_query.tolist() == pytest.approx([30.0, 30.0])
    assert c.E_nearest[0] == pytest.approx(20.0) and np.isnan(c.E_nearest[1])
    assert c.E_cell_mean[0] == pytest.approx(20.0) and np.isnan(c.E_cell_mean[1])
    assert not c.outside_bins.any()


def test_disk_geometry_moves_the_disks_to_the_extracted_detector():
    """The library is in the nominal frame; W11's detector is 14000 mm downstream (the default shift)."""
    np.testing.assert_allclose(CE.extracted_shift(), [0.0, 0.0, 14000.0])
    nominal, ext = CE.disk_geometry(_library(), shift="nominal"), CE.disk_geometry(_library())
    np.testing.assert_allclose(ext.origin - nominal.origin, [[0.0, 0.0, 14000.0]] * 2)
    assert ext.front.tolist() == nominal.front.tolist()
    np.testing.assert_allclose(CE.disk_geometry(_library(), shift=(1.0, 2.0, 3.0)).origin[1], [1.0, 2.0, DZ + 3.0])
    with pytest.raises(ValueError):
        CE.disk_geometry(_library(), shift="garage")
    f = _final([(400.0, 0.0, 14000.0 - 1000.0, 0.0, 0.0, 30.0, 0.0, 0)])     # in front of the extracted disk 0
    ent, missed = CE.entrants_from_tracker(f, ext, np.random.default_rng(0), loss=lambda rng, m, p, L: 0.0 * L)
    assert missed == 0 and ent.disk.tolist() == [0] and ent.lz.tolist() == pytest.approx([FRONT_LOCAL])
    ent, missed = CE.entrants_from_tracker(f, nominal, np.random.default_rng(0), loss=lambda rng, m, p, L: 0.0 * L)
    assert missed == 1


def _entrants(rows):
    """Entrant rows (event, stop, time, T): e- on the front of disk 0 at radius 400, along the axis."""
    e = pd.DataFrame(rows, columns=["event", "stop", "time", "T"])
    e["run"], e["subrun"], e["pdg"], e["disk"], e["face"] = 1400, 1, 11, 0, E.FRONT
    e["lx"], e["ly"], e["lz"], e["lpx"], e["lpy"] = 400.0, 0.0, FRONT_LOCAL, 0.0, 0.0
    e["lpz"] = np.sqrt(e["T"] * (e["T"] + 2 * CE.ME))
    e["T_entry"] = e["T"]
    return e


def _echo_run(seen):
    """A stand-in for entrant_chain.run: one cluster per calo event with an entrant, energy the sum of its entrants'
    momenta, time its earliest entrant's (window clock) + 5 ns; records the window-clock times it was given."""
    def run(chain, q, t, key):
        B = len(t["pbtime"])
        v = np.asarray(q["valid"])
        ev, tm = np.asarray(q["event"])[v], np.asarray(q["time"])[v]
        seen.append((ev.copy(), tm.copy(), {k: np.asarray(a) for k, a in t.items()}))
        p = np.linalg.norm(np.asarray(q["local_momentum"])[v], axis=1)
        cl = {k: np.zeros((B, 1)) for k in ("energy", "time", "x", "y", "z", "size", "disk", "split")}
        cl["valid"] = np.zeros((B, 1), bool)
        for e in np.unique(ev):
            cl["valid"][e, 0] = True
            cl["energy"][e, 0] = p[ev == e].sum()
            cl["time"][e, 0] = tm[ev == e].min() + 5.0
            cl["x"][e, 0] = 400.0
        return {"clusters": cl, "overflow": {"steps": 0}, "stats": {"draws": int(v.sum()), "unsupported": 0}}
    return run


def test_clusters_place_each_stop_in_the_window_and_move_back():
    jax = pytest.importorskip("jax")
    # event 1: stops 0 and 1 (30 us apart: two calo events), stop 0 with a photon-like second entrant 20 ns later
    # and one 2 us later (late: dropped); event 2: stop 0; event 3: stop 5
    e = _entrants([(1, 0, 30000.0, 40.0), (1, 0, 30020.0, 2.0), (1, 0, 32000.0, 1.0), (1, 1, 60000.0, 30.0),
                   (2, 0, 1500.0, 20.0), (3, 5, 99000.0, 50.0)])
    seen = []
    cc = CE.CaloChain(chain=None, batch=2, n_entrants=8, library_hash="", settings={})
    cl, n = CE.clusters(e, cc, jax.random.PRNGKey(0), run=_echo_run(seen))
    assert n["calo_events"] == 4 and n["late"] == 1 and n["entrants"] == 5 and n["batches"] == 2
    assert n["draws"] == 5 and n["steps"] == 0
    assert [len(s[0]) for s in seen] == [3, 2]                 # 2 calo events per batch: (1,0) + (1,1), then the rest
    for ev, tm, t in seen:
        first = {k: tm[ev == k].min() for k in np.unique(ev)}
        assert list(first.values()) == pytest.approx([CE.PLACE_NS] * len(first))
        assert t["onspill"].all() and (t["pbtime"] == 0).all()
    assert seen[0][1].tolist() == pytest.approx([CE.PLACE_NS, CE.PLACE_NS + 20.0, CE.PLACE_NS])
    got = cl.sort_values(["event", "stop"]).reset_index(drop=True)
    assert got[["event", "stop"]].values.tolist() == [[1, 0], [1, 1], [2, 0], [3, 5]]
    assert got.t.tolist() == pytest.approx([30005.0, 60005.0, 1505.0, 99005.0])
    p = lambda T: np.sqrt(T * (T + 2 * CE.ME))                  # noqa: E731
    assert got.e_mev.tolist() == pytest.approx([p(40.0) + p(2.0), p(30.0), p(20.0), p(50.0)])
    assert (got.run == 1400).all() and got.x.tolist() == pytest.approx([400.0] * 4)


def test_clusters_batches_close_on_the_entrant_capacity():
    """With room for 4 calo events but 3 entrants, the entrant count closes the batches: stops of 2, 2 and 1
    entrants go as [2] and [2, 1], and every cluster comes back on its own stop's clock."""
    jax = pytest.importorskip("jax")
    e = _entrants([(1, 0, 5000.0, 30.0), (1, 0, 5010.0, 3.0), (2, 0, 9000.0, 20.0), (2, 0, 9004.0, 4.0),
                   (3, 0, 100.0, 40.0)])
    seen = []
    cc = CE.CaloChain(chain=None, batch=4, n_entrants=3, library_hash="", settings={})
    cl, n = CE.clusters(e, cc, jax.random.PRNGKey(0), run=_echo_run(seen))
    assert n["batches"] == 2 and [len(s[0]) for s in seen] == [2, 3]
    assert [sorted(set(s[0].tolist())) for s in seen] == [[0], [0, 1]]
    got = cl.sort_values("event").reset_index(drop=True)
    assert got.event.tolist() == [1, 2, 3] and got.t.tolist() == pytest.approx([5005.0, 9005.0, 105.0])


def test_make_calo_chain_takes_off_the_bunch_time_smear_and_sizes_as_w7(monkeypatch):
    """The chain gets the response with no reco bunch-time smear (the caller's is left as it was) and W7's per-event
    capacities with 2 entrants per calo event."""
    pytest.importorskip("jax")
    from dataclasses import dataclass
    from calofastsim import entrant_chain as ec

    @dataclass
    class Resp:
        pbt_reco_sigma: float
    got = {}
    monkeypatch.setattr(ec, "pack_entrants", lambda library, dtype=None, **kw: "lib")
    monkeypatch.setattr(ec, "make_entrant_chain",
                        lambda lib, resp, caps, digi_response=None: got.update(resp=resp, caps=caps) or "chain")
    r = Resp(0.5)
    cc = CE.make_calo_chain({"a": np.zeros(2)}, r, batch=8, any_library=True)
    assert got["resp"].pbt_reco_sigma == 0.0 and r.pbt_reco_sigma == 0.5
    assert cc.chain == "chain" and cc.batch == 8 and cc.n_entrants == 16 and got["caps"].events == 8


def test_kept_entrants_stay_clear_of_the_readout_end():
    """The latest kept entrant (PLACE_NS + SPAN_NS) lands before the readout-end survival curve starts (its first
    edge before the window end, digitization_end - pbtime - marker), with 50 ns left for the shower."""
    from calofastsim import param_response
    from calofastsim.readout import ReadoutConfig
    end = ReadoutConfig().digitization_end - CE.W7_TIMING["pbtime"] - CE.W7_TIMING["marker"]
    assert CE.PLACE_NS + CE.SPAN_NS + 50.0 < end + param_response.V_EDGES[0]
    assert CE.PLACE_NS > ReadoutConfig().digitization_start - CE.W7_TIMING["marker"] + 50.0


def test_clusters_of_no_entrants_and_a_stop_too_big_for_the_batch():
    jax = pytest.importorskip("jax")
    cc = CE.CaloChain(chain=None, batch=2, n_entrants=2, library_hash="", settings={})
    cl, n = CE.clusters(_entrants([]), cc, jax.random.PRNGKey(0), run=_echo_run([]))
    assert len(cl) == 0 and n["calo_events"] == 0
    with pytest.raises(ValueError):
        CE.clusters(_entrants([(1, 0, 100.0, 30.0)] * 3), cc, jax.random.PRNGKey(0), run=_echo_run([]))


@pytest.mark.skipif(not (os.environ.get("M2FS_W7_LIBRARY") and os.environ.get("M2FS_CAL1_INPUTS")),
                    reason="needs the W7 library ($M2FS_W7_LIBRARY) and calorimeter conditions ($M2FS_CAL1_INPUTS)")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_w7_chain_puts_the_clusters_back_on_the_event_clock(dtype):
    """W7's chain on decay-electron-like entrants (40 and 30 MeV e- on the front of disk 0, 400 mm out, along the
    axis) at off-spill times 30 us apart in one event, and one in another event at 90 us: one cluster each above
    10 MeV, its time within 25 ns after its entrant's on the event's clock."""
    jax = pytest.importorskip("jax")
    from calofastsim.showers import entrants as EN
    from calofastsim.w7_arm import response
    library, _ = EN.load(os.environ["M2FS_W7_LIBRARY"])
    front = CE.disk_geometry(library).front[0]
    cc = CE.make_calo_chain(library, response(os.environ["M2FS_CAL1_INPUTS"], dtype), batch=8, dtype=dtype)
    e = _entrants([(1, 0, 30000.0, 40.0), (1, 1, 60000.0, 30.0), (2, 0, 90000.0, 40.0)])
    e["lz"] = front
    cl, n = CE.clusters(e, cc, jax.random.PRNGKey(3))
    assert n["late"] == 0 and n["unsupported"] == 0 and n["draws"] == 3 and n.get("steps", 0) == 0
    big = cl[cl.e_mev > 10.0].sort_values(["event", "stop"])
    assert big[["event", "stop"]].values.tolist() == [[1, 0], [1, 1], [2, 0]]
    dt = big.t.to_numpy() - np.array([30000.0, 60000.0, 90000.0])
    print(f"{dtype}: cluster - entrant time {dt}, energies {big.e_mev.tolist()}")
    assert ((dt > -5.0) & (dt < 25.0)).all()


def test_inner_edge_ends_at_the_back_virtual_detector():
    """With back VDs (74/76) in the library, the inner edge spans the front to the back plane (Offline's inner-edge VD
    spans the disk only): an outward line crossing the inner radius behind the back plane is no inner-edge entry."""
    lib = _library()
    lib["geometry_vd_id"] = np.append(lib["geometry_vd_id"], [74, 76])
    lib["geometry_vd_position_z"] = np.append(lib["geometry_vd_position_z"], [-FRONT_LOCAL, DZ - FRONT_LOCAL])
    g = CE.disk_geometry(lib, shift="nominal")
    assert g.back.tolist() == [-FRONT_LOCAL] * 2
    assert CE.inner_edge_range(g, 0) == (FRONT_LOCAL, -FRONT_LOCAL)
    assert CE.inner_edge_range(CE.disk_geometry(_library(), shift="nominal"), 0) == (FRONT_LOCAL, 200.0)
    s = np.sqrt(1 - 0.05 ** 2)
    f = _final([(0.0, 0.0, 50.0, 30.0 * s, 0.0, 30.0 * 0.05, 0.0, 0),     # crosses at z 67: inner edge
                (0.0, 0.0, 150.0, 30.0 * s, 0.0, 30.0 * 0.05, 0.0, 0)])    # crosses at z 167, behind the back plane
    ent, missed = CE.entrants_from_tracker(f, g, np.random.default_rng(0), loss=lambda rng, m, p, L: 0.0 * L)
    assert ent.stop.tolist() == [0] and ent.face.tolist() == [E.INNER] and missed == 1


def test_reclassify_saved_entrants_under_the_current_inner_edge_rule():
    """Entrants saved before the inner edge ended at the front plane: an inner-edge entry still inside the range is
    kept as saved; one upstream of the front plane moves to the line's next entry (here the front face) or, when the
    line has none, is dropped."""
    g = CE.disk_geometry(_library(), shift="nominal")
    s = np.sqrt(1 - 0.05 ** 2)
    rows = [(0, E.INNER, 0.0, (INNER_R, 0.0, 0.0), (20.0 * s, 0.0, 20.0 * 0.05)),        # inside the range: kept
            (1, E.INNER, 5.0, (INNER_R, 0.0, -120.0), (18.0, 0.0, 24.0)),                  # 10 mm upstream: front
            (2, E.INNER, 7.0, (INNER_R, 0.0, -133.0), (30.0 * s, 0.0, 30.0 * 0.05)),       # beyond the outer radius
            (3, E.FRONT, 9.0, (500.0, 0.0, FRONT_LOCAL), (0.0, 0.0, 30.0))]                # front face: kept
    ent = pd.DataFrame({"run": 1400, "subrun": 1, "event": [r[0] + 1 for r in rows], "stop": [r[0] for r in rows],
                        "pdg": -11, "disk": 0, "face": [r[1] for r in rows], "time": [r[2] for r in rows]})
    ent[["lx", "ly", "lz"]] = [r[3] for r in rows]
    ent[["lpx", "lpy", "lpz"]] = [r[4] for r in rows]
    ent["T_entry"] = np.hypot(np.linalg.norm(ent[["lpx", "lpy", "lpz"]].to_numpy(), axis=1), CE.ME) - CE.ME
    out, n = CE.reclassify(ent, g, np.random.default_rng(0), loss=lambda rng, m, p, L: 0.0 * L)
    assert n == dict(kept=2, moved=1, dropped=1) and out.stop.tolist() == [0, 1, 3]
    pd.testing.assert_frame_equal(out[out.stop != 1].reset_index(drop=True), ent.iloc[[0, 3]][out.columns].reset_index(drop=True))
    m = out[out.stop == 1].iloc[0]
    assert m.face == E.FRONT and m.disk == 0
    np.testing.assert_allclose([m.lx, m.ly, m.lz], [INNER_R + 7.5, 0.0, FRONT_LOCAL], atol=1e-2)
    np.testing.assert_allclose([m.lpx, m.lpy, m.lpz], [18.0, 0.0, 24.0], rtol=1e-12)
    assert m.T_entry == pytest.approx(ent.T_entry[1]) and m.time > 5.0
    same, n0 = CE.reclassify(ent.iloc[[0, 3]], g, np.random.default_rng(0))
    assert n0 == dict(kept=2, moved=0, dropped=0)
    pd.testing.assert_frame_equal(same, ent.iloc[[0, 3]][out.columns].reset_index(drop=True))


def _turned_library():
    """The toy library with disk 1 turned by 90 degrees about its axis and moved 30 mm in x, and back VDs."""
    lib = _library()
    lib["geometry_disk_origin_x"] = np.array([0.0, 30.0])
    lib["geometry_disk_axis_x_x"], lib["geometry_disk_axis_x_y"] = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    lib["geometry_disk_axis_y_x"], lib["geometry_disk_axis_y_y"] = np.array([0.0, -1.0]), np.array([1.0, 0.0])
    lib["geometry_vd_id"] = np.append(lib["geometry_vd_id"], [74, 76])
    lib["geometry_vd_position_z"] = np.append(lib["geometry_vd_position_z"], [-FRONT_LOCAL, DZ - FRONT_LOCAL])
    return lib


def test_reclassify_equals_s5_under_the_current_rule(monkeypatch):
    """Entrants saved under the old rule (inner edge anywhere in the depth bins) and reclassified are the entrants
    S5 gives under the current rule, row for row (no loss): random lines, a turned and moved second disk, back VDs."""
    g = CE.disk_geometry(_turned_library(), shift="nominal")
    rng = np.random.default_rng(12)
    n = 4000
    r = INNER_R * np.sqrt(rng.random(n)) * 0.95
    a = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(-400.0, DZ + 150.0, n)
    c = rng.uniform(-0.3, 0.6, n)                              # axial share: forward, sideways and backward lines
    b = rng.uniform(0, 2 * np.pi, n)
    d = np.column_stack([np.sqrt(1 - c ** 2) * np.cos(b), np.sqrt(1 - c ** 2) * np.sin(b), c]) * 30.0
    f = _final([(r[i] * np.cos(a[i]), r[i] * np.sin(a[i]), z[i], *d[i], 10.0, 0) for i in range(n)])
    no_loss = lambda rng, m, p, L: 0.0 * L
    with monkeypatch.context() as mp:
        mp.setattr(CE, "inner_edge_range", lambda geo, k: geo.depth)          # the rule before the fix
        old, _ = CE.entrants_from_tracker(f, g, np.random.default_rng(0), loss=no_loss)
    new, _ = CE.entrants_from_tracker(f, g, np.random.default_rng(0), loss=no_loss)
    rec, counts = CE.reclassify(old, g, np.random.default_rng(1), loss=no_loss)
    assert counts["moved"] > 20 and counts["dropped"] > 20 and counts["kept"] > 1000
    assert set(new.disk) == {0, 1} and (new.disk == 1).sum() > 100
    assert rec.stop.tolist() == new.stop.tolist()
    for col in ("disk", "face", "pdg", "run", "subrun", "event"):
        np.testing.assert_array_equal(rec[col].to_numpy(), new[col].to_numpy())
    np.testing.assert_allclose(rec[["lx", "ly", "lz"]].to_numpy(), new[["lx", "ly", "lz"]].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(rec[["lpx", "lpy", "lpz"]].to_numpy(), new[["lpx", "lpy", "lpz"]].to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(rec.time.to_numpy(), new.time.to_numpy(), atol=1e-5)
    np.testing.assert_allclose(rec.T_entry.to_numpy(), new.T_entry.to_numpy(), rtol=1e-12)


def test_check_same_geometry():
    a = CE.disk_geometry(_library(), shift="nominal")
    CE.check_same_geometry(a, CE.disk_geometry(_library(), shift="nominal"))
    moved = _library()
    moved["geometry_disk_origin_x"] = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="origin"):
        CE.check_same_geometry(a, CE.disk_geometry(moved, shift="nominal"))
    with pytest.raises(ValueError, match="back"):
        CE.check_same_geometry(a, CE.disk_geometry(_turned_library(), shift="nominal"))


def _random_finals(n, seed):
    """Straight lines from upstream of disk 0's front plane, forward and slightly sideways (as from the tracker)."""
    rng = np.random.default_rng(seed)
    r = 600.0 * np.sqrt(rng.random(n))
    a = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(-900.0, -200.0, n)
    c = rng.uniform(0.75, 1.0, n)
    b = rng.uniform(0, 2 * np.pi, n)
    d = np.column_stack([np.sqrt(1 - c ** 2) * np.cos(b), np.sqrt(1 - c ** 2) * np.sin(b), c]) * 30.0
    return _final([(r[i] * np.cos(a[i]), r[i] * np.sin(a[i]), z[i], *d[i], 10.0, 0) for i in range(n)])


@pytest.mark.parametrize("dz", [0.0, 300.0, 1000.0])
def test_move_disks_equals_s5_on_the_moved_disks_for_every_saved_line(dz):
    """Lines that entered the toy disks, saved and moved dz downstream, enter the moved disks where S5 run on the
    moved geometry puts them (no loss): same disk, face, point, momentum and time, row for row; dz 0 is the
    identity. Lines that entered only the moved disks are not in the saved entrants (the documented gap)."""
    g = CE.disk_geometry(_turned_library(), shift="nominal")
    f = _random_finals(4000, 31)
    no_loss = lambda rng, m, p, L: 0.0 * L
    saved, _ = CE.entrants_from_tracker(f, g, np.random.default_rng(0), loss=no_loss)
    moved, new, n = CE.move_disks(saved, g, dz, np.random.default_rng(1), loss=no_loss)
    np.testing.assert_allclose(new.origin, g.origin + [0.0, 0.0, dz])
    direct, _ = CE.entrants_from_tracker(f, new, np.random.default_rng(0), loss=no_loss)
    direct = direct[direct.stop.isin(saved.stop)].reset_index(drop=True)
    assert n["moved"] == len(moved) and n["moved"] + n["dropped"] == len(saved)
    assert moved.stop.tolist() == direct.stop.tolist() and len(moved) > 300
    for col in ("disk", "face", "pdg", "run", "subrun", "event"):
        np.testing.assert_array_equal(moved[col].to_numpy(), direct[col].to_numpy())
    np.testing.assert_allclose(moved[["lx", "ly", "lz"]].to_numpy(), direct[["lx", "ly", "lz"]].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(moved[["lpx", "lpy", "lpz"]].to_numpy(), direct[["lpx", "lpy", "lpz"]].to_numpy(),
                               rtol=1e-9)
    np.testing.assert_allclose(moved.time.to_numpy(), direct.time.to_numpy(), atol=1e-6)
    if dz == 0.0:
        pd.testing.assert_frame_equal(moved, saved[moved.columns], check_exact=False, atol=1e-6)
    else:
        assert n["dropped"] > 0                                  # outward lines miss the moved disks


def test_move_disks_air_loss_and_guards():
    """The loss is drawn back over the way to the restart plane and forward to the new entry: with a linear loss the
    new energy is the saved one less the loss over the extra path. dz < 0 is refused."""
    g = CE.disk_geometry(_library(), shift="nominal")
    k = 1e-3                                                     # MeV per mm
    lin = lambda rng, m, p, L: k * L
    f = _final([(400.0, 0.0, -1000.0, 0.0, 0.0, 30.0, 0.0, 0),                         # disk 0 front
                (300.0 - 890.0 * 80.0 / 700.0, 0.0, -1000.0, 80.0 * 30.0 / 700.0, 0.0, 30.0, 0.0, 0)])  # hole: disk 1
    saved, _ = CE.entrants_from_tracker(f, g, np.random.default_rng(0), loss=lin)
    assert saved.disk.tolist() == [0, 1]
    moved, _, n = CE.move_disks(saved, g, 1000.0, np.random.default_rng(1), loss=lin)
    assert n == dict(moved=2, dropped=0) and moved.disk.tolist() == [0, 0] and (moved.face == E.FRONT).all()
    assert moved.T_entry[0] == pytest.approx(saved.T_entry[0] - k * 1000.0)
    u = f[["px", "py", "pz"]].to_numpy()[1] / np.linalg.norm(f[["px", "py", "pz"]].to_numpy()[1])
    assert moved.T_entry[1] == pytest.approx(saved.T_entry[1] - k * (1000.0 - 700.0) / u[2], rel=1e-9)
    assert (moved.time > saved.time).all()
    with pytest.raises(ValueError, match="downstream"):
        CE.move_disks(saved, g, -1.0, np.random.default_rng(1))
    none, _, n0 = CE.move_disks(saved.iloc[:0], g, 1000.0, np.random.default_rng(1))
    assert len(none) == 0 and n0 == dict(moved=0, dropped=0)


def _entry_z(ent, g):
    k = np.searchsorted(g.ids, ent["disk"].to_numpy())
    return (g.origin[k] + np.einsum("nij,nj->ni", g.rot[k], ent[["lx", "ly", "lz"]].to_numpy(float)))[:, 2]


def test_move_disks_draws_the_loss_over_the_extra_path_only():
    """With a fluctuating loss (exponential draws): dz 0 gives back the saved energies (to the T -> p -> T rounding); moved downstream, an
    entrant further along its line than its saved entry never gains energy and one nearer never loses (the saved
    path is not drawn again). A line turned to go upstream is dropped. A restart plane upstream of where lines may
    start (start_z_max past z0) is refused."""
    g = CE.disk_geometry(_turned_library(), shift="nominal")
    f = _random_finals(3000, 37)
    expo = lambda rng, m, p, L: rng.exponential(2e-3 * np.asarray(L, float))
    saved, _ = CE.entrants_from_tracker(f, g, np.random.default_rng(0), loss=expo)
    same, _, n0 = CE.move_disks(saved, g, 0.0, np.random.default_rng(1), loss=expo)
    assert n0["dropped"] == 0
    np.testing.assert_allclose(same.T_entry.to_numpy(), saved.T_entry.to_numpy(), rtol=1e-12)  # T -> p -> T
    moved, new, n = CE.move_disks(saved, g, 1000.0, np.random.default_rng(1), loss=expo)
    old = saved.set_index("stop").loc[moved.stop]
    z_new, z_old = _entry_z(moved, new), _entry_z(old.reset_index(), g)
    T_new, T_old = moved.T_entry.to_numpy(), old.T_entry.to_numpy()
    further = z_new >= z_old
    assert further.sum() > 300 and (T_new[further] <= T_old[further]).all()
    assert (T_new[~further] >= T_old[~further]).all()
    back = saved.copy()
    k = np.searchsorted(g.ids, back.disk.to_numpy()[:1])[0]
    p = g.rot[k] @ back[["lpx", "lpy", "lpz"]].to_numpy(float)[0]
    back.loc[0, ["lpx", "lpy", "lpz"]] = g.rot[k].T @ (p * [1.0, 1.0, -1.0])
    bm, _, nb = CE.move_disks(back, g, 1000.0, np.random.default_rng(1), loss=expo)
    assert back.stop[0] not in set(bm.stop) and nb["moved"] + nb["dropped"] == len(back)
    z0 = min(float((g.origin[j] + g.rot[j][:, 2] * g.front[j])[2]) for j in range(len(g.ids)))
    CE.move_disks(saved, g, 1000.0, np.random.default_rng(1), loss=expo, start_z_max=z0 - 1.0)
    with pytest.raises(ValueError, match="past the disks"):
        CE.move_disks(saved, g, 1000.0, np.random.default_rng(1), loss=expo, start_z_max=z0 + 1.0)


def test_calo_settings_record_the_resolved_levels():
    """S5's recorded settings are W7_DEFAULT with each named level resolved: no "default" left for window_tiers
    (the plan the chain runs with, or None), and the dtype and digitiser response as given."""
    from calofastsim import entrant_chain as ec
    s = CE.calo_settings("float32", "parametric")
    assert s["dtype"] == "float32" and s["digi_response"] == "parametric"
    assert {k: v for k, v in s.items() if k not in ("dtype", "digi_response", "window_tiers")} == \
        {k: v for k, v in ec.W7_DEFAULT.items() if k != "window_tiers"}
    assert "default" not in [v for v in s.values() if isinstance(v, str)]
    if "window_tiers" in ec.W7_DEFAULT:
        want = ec.resolve_window_tiers(ec.W7_DEFAULT["window_tiers"], ec.W7_DEFAULT["selection"],
                                       ec.W7_DEFAULT["nearest_k"])
        assert s["window_tiers"] == (None if want is None else [list(t) for t in want])
        json.dumps(s)


# --- S3a photons to the disks (photon_entrants) ---------------------------------------------------------------------

def _photon_stack():
    from stopperfastsim import electrons as EL
    from stopperfastsim import geometry as G
    import _stopper_toy as T
    return EL.ElectronWorld(T.toy(G.Pose(centre=(0.0, 0.0, -2000.0))))       # upright: w along +z


def test_photon_paths_through_the_toy_pieces():
    """From the plate's mid-plane along +w: half the plate (aluminium), the air gap, the counter, the pad to the
    box; along u inside the plate: half its length; in a gap along u: air only."""
    pytest.importorskip("hepsimkernels.estep")
    import _stopper_toy as T
    from stopperfastsim import geometry as G
    ew = _photon_stack()
    lo, hi = ew.stack.global_bbox(5.0)
    col = {m: k for k, m in enumerate(ew.world.mats)}
    al, sc = col[G.AL6061], col[G.SCINT]
    gap_w = -0.5 * (2 * T.COUNTER_T + 2 * T.GAP_T + T.PLATE_T) + T.COUNTER_T + 0.5 * T.GAP_T
    x = ew.stack.to_global(np.array([[400.0, 0.0, T.PLATE_W], [400.0, 0.0, T.PLATE_W], [0.0, 0.0, T.PLATE_W],
                                     [0.0, 0.0, gap_w]]))
    u = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    L, air = CE.photon_paths(ew.world, x, u, lo, hi)
    for i in (0, 1):
        assert L[i, al] == pytest.approx(0.5 * T.PLATE_T, abs=1e-5) and L[i, sc] == pytest.approx(T.COUNTER_T, abs=1e-5)
        assert air[i] == pytest.approx(T.GAP_T + 5.0, abs=1e-5)
    assert L[2, al] == pytest.approx(0.5 * T.LENGTH, abs=1e-5) and L[2, sc] == 0.0 and air[2] == pytest.approx(5.0, abs=1e-5)
    assert L[3].sum() == 0.0 and air[3] == pytest.approx(0.5 * T.LENGTH + 5.0, abs=1e-5)


def _photons(ew, n, energy, w=None):
    import _stopper_toy as T
    w = T.PLATE_W if w is None else w
    ph = pd.DataFrame({"stop": np.arange(n) % 3, "kind": "brems", "energy": energy})
    ph[["x", "y", "z"]] = ew.stack.to_global(np.tile([400.0, 0.0, w], (n, 1)))
    ph[["ux", "uy", "uz"]] = [0.0, 0.0, 1.0]
    dec = pd.DataFrame({"run": 7011, "subrun": 1, "event": [1, 2, 3], "t": [10.0, 20.0, 30.0],
                        "decay_dt": [100.0, 200.0, 300.0]})
    dec[["x", "y", "z"]] = ew.stack.to_global(np.tile([400.0, 0.0, w - 3.0], (3, 1)))
    return ph, dec


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_photon_entrants_survive_uncollided_and_enter_the_front_face(dtype):
    """20 MeV photons from the plate's mid-plane along +z: the uncollided share exp(-sum mu L) over the plate, the
    counter and the air (5 sigma), each at the disk-0 front face with T = E, |p| = E, pdg 22 and the time of a
    photon made 3 mm after the decay at c; attenuate False keeps every one but the air's; below e_min none."""
    pytest.importorskip("hepsimkernels.gammasec")
    from mu2efastsim import materials
    ew = _photon_stack()
    g = CE.disk_geometry(_library(), shift="nominal")
    n, eg = 20000, np.dtype(dtype).type(20.0)
    ph, dec = _photons(ew, n, eg)
    ent, c = CE.photon_entrants(ph, dec, ew, g, np.random.default_rng(5))
    lo, hi = ew.stack.global_bbox(5.0)
    L, air = CE.photon_paths(ew.world, ph[["x", "y", "z"]].to_numpy(float)[:1], np.array([[0.0, 0.0, 1.0]]), lo, hi)
    mu = sum(CE.photon_rate_per_mm(ew.mats[m], 20.0) * L[0, k] for k, m in enumerate(ew.world.mats))
    mu += CE.photon_rate_per_mm(materials.AIR, 20.0) * (1890.0 - L[0].sum())      # air in the box and beyond
    p = np.exp(-mu)
    assert 0.6 < p < 0.99 and c["photons"] == c["above_e_min"] == n
    assert abs(len(ent) / n - p) < 5 * np.sqrt(p * (1 - p) / n)
    assert c["interacted"] + c["missed"] + len(ent) == n
    assert (ent.pdg == 22).all() and (ent.face == E.FRONT).all() and (ent.disk == 0).all()
    np.testing.assert_allclose(ent.T_entry, 20.0, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(ent[["lpx", "lpy", "lpz"]].to_numpy(float), axis=1), 20.0, rtol=1e-12)
    np.testing.assert_allclose(ent[["lx", "lz"]].to_numpy(float), np.tile([400.0, FRONT_LOCAL], (len(ent), 1)))
    t0 = dec.t.to_numpy() + dec.decay_dt.to_numpy()
    np.testing.assert_allclose(ent.time, t0[ent.stop] + (3.0 + 1890.0) / CE.C_MM_NS, rtol=1e-12)
    assert ent.event.tolist() == dec.event.to_numpy()[ent.stop].tolist()
    every, c2 = CE.photon_entrants(ph, dec, ew, g, np.random.default_rng(5), attenuate=False)
    assert c2["interacted"] == 0 and len(every) > len(ent) and len(every) / n > 0.99
    none, c3 = CE.photon_entrants(ph.assign(energy=0.5), dec, ew, g, np.random.default_rng(5))
    assert len(none) == 0 and c3["above_e_min"] == 0 and c3["photons"] == n


def test_photon_rows_leave_the_electron_draws_alone(monkeypatch):
    """entrants_from_tracker with photons added: the electrons' entrants (a drawn loss) are those of the electron-only
    call; a photon has no loss, beta 1 and survives the air with exp(-mu L) (a stub rate of 1e-3 / mm over 890 mm)."""
    g = CE.disk_geometry(_library(), shift="nominal")
    expo = lambda rng, m, p, L: rng.exponential(2e-3 * np.asarray(L, float))
    el = _final([(400.0, 0.0, -1000.0, 0.0, 0.0, 30.0, 50.0, 0)] * 50)
    gam = _final([(400.0, 0.0, -1000.0, 0.0, 0.0, 30.0, 50.0, 0)] * 20000).assign(pdg=22)
    a, _ = CE.entrants_from_tracker(el, g, np.random.default_rng(4), loss=expo)
    monkeypatch.setattr(CE, "photon_rate_per_mm", lambda mat, eg: np.full(np.shape(eg), 1e-3))
    b, missed = CE.entrants_from_tracker(pd.concat([el, gam], ignore_index=True), g, np.random.default_rng(4),
                                         loss=expo)
    pd.testing.assert_frame_equal(b[b.pdg != 22].reset_index(drop=True), a.reset_index(drop=True))
    ph = b[b.pdg == 22]
    p = np.exp(-0.89)
    assert abs(len(ph) / 20000 - p) < 5 * np.sqrt(p * (1 - p) / 20000) and missed == 20000 - len(ph)
    np.testing.assert_allclose(ph.T_entry, 30.0, rtol=1e-12)
    np.testing.assert_allclose(ph.time, 50.0 + 890.0 / CE.C_MM_NS, rtol=1e-12)
    monkeypatch.setattr(CE, "photon_rate_per_mm", lambda mat, eg: np.zeros(np.shape(eg)))
    moved, _, n = CE.move_disks(ph.head(50), g, 0.0, np.random.default_rng(1), loss=expo)
    assert n["dropped"] == 0
    np.testing.assert_allclose(moved.T_entry, 30.0, rtol=1e-12)
    np.testing.assert_allclose(moved.time, ph.head(50).time, rtol=1e-12)
