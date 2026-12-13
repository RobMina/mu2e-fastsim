"""Unit tests: hand-off from the conversion-electron chain to the field-on tracker starts (beamfastsim.cetracker)."""
import numpy as np
import pandas as pd
import pytest

from beamfastsim import cechain as C
from beamfastsim import cetracker as H
from beamfastsim import geometry as G

AXIS = -3904.0


def _geom():
    """One foil upstream of the starts, IPA beyond the plane and OPA at large radius: vacuum between start and plane."""
    beam = G.BeamGeometry(AXIS, np.array([5000.0]), np.full(1, 21.5), np.full(1, 75.0), np.full(1, 0.0528), 4204.6,
                          25.4, 235.0, 525.0, 300.0, 0.5, 9000.0, 9001.0, 900.0, 4280.0, 8530.0)
    return C.CEGeometry(beam, 900.0, 900.0, 1.0, z_plane=8539.9)


def _starts(n, rng):
    """CE forward and backward (backward ones are lost upstream), large event numbers."""
    ct = np.where(rng.uniform(size=n) < 0.8, rng.uniform(0.5, 0.8, n), -0.8)
    ph = rng.uniform(0, 2 * np.pi, n)
    st = np.sqrt(1 - ct ** 2)
    pv = C.P_CE_AL * np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=1)
    r = rng.uniform(0.0, 20.0, n)
    a = rng.uniform(0, 2 * np.pi, n)
    z = np.full(n, 5800.0)
    return pd.DataFrame({"run": np.uint64(1430), "subrun": np.uint64(7), "event": np.arange(n, dtype=np.uint64) + 2**33,
                         "pdg": 11, "x": AXIS + r * np.cos(a), "y": r * np.sin(a), "z": z, "px": pv[:, 0],
                         "py": pv[:, 1], "pz": pv[:, 2], "t": rng.exponential(864.0, n)})


def test_handoff_states_of_1000_ce_equal_the_cechain_plane_states():
    rng = np.random.default_rng(11)
    g = _starts(1000, rng)
    x =g[["x", "y", "z"]].to_numpy()
    pv = g[["px", "py", "pz"]].to_numpy()
    p = np.linalg.norm(pv, axis=1)
    res = C.transport(np.random.default_rng(3), _geom(), [0.0, 0.0, 1.0], x, pv / p[:, None], p, g.t.to_numpy())
    ent = H.handoff(g, res)
    ok = res.fate == C.PLANE
    assert 0 < ok.sum() < len(g)                                  # both outcomes occur in the sample
    assert len(ent) == ok.sum()
    pd.testing.assert_frame_equal(ent[H.KEY], g.loc[ok, H.KEY].reset_index(drop=True))
    assert ent[H.KEY].dtypes.eq(np.uint64).all()
    np.testing.assert_array_equal(ent[["x", "y", "z"]].to_numpy(), res.x[ok])
    np.testing.assert_allclose(ent.z, 8539.9, atol=1e-6)
    pe = ent[["px", "py", "pz"]].to_numpy()
    pmag = np.sqrt(res.T[ok] * (res.T[ok] + 2 * C.eioni.ME))
    np.testing.assert_allclose(np.linalg.norm(pe, axis=1), pmag, rtol=1e-12)
    np.testing.assert_allclose(pe / pmag[:, None], res.u[ok] / np.linalg.norm(res.u[ok], axis=1)[:, None],
                               rtol=0, atol=1e-12)
    np.testing.assert_array_equal(ent.t.to_numpy(), res.t[ok])
    assert (ent.pdg == 11).all() and (ent.sp == 1).all()
    assert (ent.pz > 0).all()                                     # crossing the entry plane downstream


def test_cli_help_has_no_gas_selector(capsys):
    with pytest.raises(SystemExit) as error:
        H.main(["--help"])
    assert error.value.code == 0
    assert "--gas-state" not in capsys.readouterr().out


@pytest.mark.parametrize("state", ["solid", "gas"])
def test_tracker_steps_rejects_a_gas_selector(state):
    with pytest.raises(TypeError, match="unexpected keyword argument 'gas_state'"):
        H.tracker_steps(None, "tracker.gdml", ["DS.header"], gas_state=state)


@pytest.mark.parametrize("state", ["solid", "gas"])
def test_cli_rejects_a_gas_selector(state, capsys, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        H.main(["starts.root", "--outdir", str(out), "--gdml", "tracker.gdml", "--maps", "DS.header",
                "--offline-root", "offline", "--gas-state", state])
    assert error.value.code == 2
    assert f"unrecognized arguments: --gas-state {state}" in capsys.readouterr().err
    assert not out.exists()


def test_handoff_refuses_a_result_of_another_length():
    rng = np.random.default_rng(12)
    g = _starts(10, rng)
    res = C.Result(*(np.zeros(9) if f in ("fate", "T", "t", "path") else np.zeros((9, 3))
                     for f in C.Result._fields[:9]))
    with pytest.raises(ValueError):
        H.handoff(g, res)


def test_starts_take_the_primary_electron_birth_when_gen_has_no_electron(tmp_path):
    from mu2efastsim import tables
    gen = pd.DataFrame({"run": [1, 1], "subrun": [0, 0], "event": [5, 6], "pdg": [13, 13], "x": [0.0, 0.0],
                        "y": [0.0, 0.0], "z": [0.0, 0.0], "px": [0.0, 0.0], "py": [0.0, 0.0], "pz": [0.0, 0.0],
                        "t": [0.0, 0.0]})
    part = pd.DataFrame({"run": [1, 1, 1], "subrun": [0, 0, 0], "event": [6, 5, 5], "key": [1, 1, 2],
                         "pdg": [11, 11, 22], "isprim": [1, 1, 0], "ismcprim": [1, 1, 0],
                         "sx": [1.0, 2.0, 3.0], "sy": [0.0, 0.0, 0.0], "sz": [5800.0, 5822.0, 5822.0],
                         "spx": [0.0, 0.0, 1.0], "spy": [0.0, 0.0, 0.0], "spz": [104.97, 104.97, 1.0],
                         "st": [100.0, 200.0, 210.0]})
    f = tmp_path / "t.root"
    tables.write(str(f), {"gen": gen, "particles": part}, as_ttree=True)
    s = H.starts([str(f)])
    assert list(s.event) == [5, 6]
    assert list(s.x) == [2.0, 1.0] and list(s.t) == [200.0, 100.0]


def test_starts_fall_back_per_event(tmp_path):
    """An event with a generated electron keeps it; only the event without one takes its SimParticle birth."""
    from mu2efastsim import tables
    gen = pd.DataFrame({"run": [1, 1], "subrun": [0, 0], "event": [5, 6], "pdg": [11, 13], "x": [7.0, 0.0],
                        "y": [0.0, 0.0], "z": [5800.0, 0.0], "px": [0.0, 0.0], "py": [0.0, 0.0], "pz": [104.97, 0.0],
                        "t": [50.0, 0.0]})
    part = pd.DataFrame({"run": [1, 1], "subrun": [0, 0], "event": [6, 5], "key": [2, 2], "pdg": [11, 11],
                         "isprim": [0, 0], "ismcprim": [1, 1], "sx": [1.0, 9.0], "sy": [0.0, 0.0],
                         "sz": [5822.0, 5822.0], "spx": [0.0, 0.0], "spy": [0.0, 0.0], "spz": [104.97, 104.97],
                         "st": [100.0, 999.0]})
    f = tmp_path / "t.root"
    tables.write(str(f), {"gen": gen, "particles": part}, as_ttree=True)
    s = H.starts([str(f)])
    assert list(s.event) == [5, 6]
    assert list(s.x) == [7.0, 1.0] and list(s.t) == [50.0, 100.0]


def test_births_from_stops_follow_the_ceendpoint_generator():
    rng = np.random.default_rng(31)
    n = 20000
    stops = {"x": np.full(5, AXIS + 30.0), "y": np.zeros(5), "z": np.linspace(5800, 5900, 5), "t": np.full(5, 300.0)}
    keys = pd.DataFrame({"run": np.uint64(1430), "subrun": np.uint64(9), "event": np.arange(n, dtype=np.uint64)})
    g = H.births_from_stops(rng, stops, keys)
    assert list(g.event) == list(keys.event) and (g.pdg == 11).all()
    p = np.sqrt(g.px ** 2 + g.py ** 2 + g.pz ** 2)
    np.testing.assert_allclose(p, C.P_CE_AL, rtol=1e-12)
    assert abs((g.pz / p).mean()) < 0.02 and abs((g.pz / p).var() - 1 / 3) < 0.01      # isotropic
    assert set(np.round(g.z, 6)) <= set(np.round(stops["z"], 6))
    assert (g.t > 300.0).all() and abs((g.t - 300.0).mean() - C.TAU_MU_AL) < 0.03 * C.TAU_MU_AL


def _gen_file(n_per, shards, pdg=None):
    """Generator rows in the cechain reference format, in shard order (as diospec starts writes them)."""
    rng = np.random.default_rng(5)
    n = n_per * len(shards)
    d = {k: rng.normal(size=n) for k in ("x", "y", "z", "px", "py", "pz")}
    d["time"] = rng.uniform(500.0, 1500.0, n)
    if shards != [None]:
        d["shard"] = np.repeat(shards, n_per)
    if pdg is not None:
        d["pdg"] = np.full(n, pdg, np.int32)
    return d


def test_births_from_starts_keep_rows_and_number_events_per_shard():
    src = _gen_file(3, [50, 51, 52])
    g = H.births_from_starts(src)
    assert len(g) == 9 and (g.pdg == 11).all() and (g.run == 0).all()
    assert list(g.subrun) == [50] * 3 + [51] * 3 + [52] * 3
    assert list(g.event) == [1, 2, 3] * 3
    np.testing.assert_array_equal(g.px, src["px"])
    np.testing.assert_array_equal(g.t, src["time"])
    assert not g.duplicated(H.KEY).any()
    h = H.births_from_starts(src, shards=(51, 52))
    assert list(h.subrun) == [51] * 3 + [52] * 3 and list(h.event) == [1, 2, 3] * 2
    np.testing.assert_array_equal(h.x, src["x"][3:])


def test_births_from_starts_take_rpc_electrons_without_shards():
    src = _gen_file(4, [None], pdg=11)
    g = H.births_from_starts(src)
    assert list(g.subrun) == [0] * 4 and list(g.event) == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="other than electrons"):
        H.births_from_starts(_gen_file(4, [None], pdg=-11))
    with pytest.raises(ValueError, match="shard column"):
        H.births_from_starts(src, shards=(0, 1))
    bad = dict(src)
    del bad["time"]
    with pytest.raises(ValueError, match="'time'"):
        H.births_from_starts(bad)


def test_births_from_starts_number_interleaved_shards_in_row_order():
    src = _gen_file(1, [2, 3, 2, 3, 2])
    g = H.births_from_starts(src)
    assert list(g.subrun) == [2, 3, 2, 3, 2] and list(g.event) == [1, 1, 2, 2, 3]
    np.testing.assert_array_equal(g.x, src["x"])
    h = H.births_from_starts(src, shards=(3, 3))
    assert list(h.event) == [1, 2] and list(h.x) == list(src["x"][[1, 3]])


def _pair_file(n, shards=None):
    """An RPC generator file: electron rows plus positron_p / positron_u (rpcstudy starts / rpcspec layout)."""
    rng = np.random.default_rng(9)
    d = {k: rng.normal(size=n) for k in ("x", "y", "z", "px", "py", "pz")}
    d["time"] = rng.uniform(500.0, 1500.0, n)
    d["pdg"] = np.full(n, 11, np.int32)
    u = rng.normal(size=(n, 3))
    d["positron_u"] = u / np.linalg.norm(u, axis=1)[:, None]
    d["positron_p"] = rng.uniform(10.0, 90.0, n)
    if shards is not None:
        d["shard"] = np.asarray(shards)
    return d


def test_positron_births_pair_the_electron_rows_of_an_rpc_file():
    src = _pair_file(6, shards=[4, 4, 5, 5, 5, 6])
    assert H.has_pairs(src) and not H.has_pairs(_gen_file(3, [None]))
    g, gp = H.births_from_starts(src), H.positron_births_from_starts(src)
    assert (gp.pdg == -11).all() and (g.pdg == 11).all()
    for k in H.KEY + ["x", "y", "z", "t"]:
        np.testing.assert_array_equal(gp[k], g[k])
    for j, k in enumerate(("px", "py", "pz")):
        np.testing.assert_array_equal(gp[k], src["positron_p"] * src["positron_u"][:, j])
    h = H.positron_births_from_starts(src, shards=(5, 5))
    assert list(h.event) == [1, 2, 3] and list(h.x) == list(src["x"][2:5])
    with pytest.raises(ValueError, match="positron columns"):
        H.positron_births_from_starts(_gen_file(3, [None]))


def test_bench_prepare_starts_takes_consecutive_rows_and_both_legs(tmp_path, monkeypatch):
    src = _pair_file(10)
    np.savez(tmp_path / "rpc.npz", **src)
    monkeypatch.setenv("CETRACKER_STARTS", str(tmp_path / "rpc.npz"))
    g, gp, n, seed = H.bench_prepare_starts(4)
    assert (n, seed) == (4, None) and list(g.event) == [1, 2, 3, 4] and len(gp) == 4
    np.testing.assert_array_equal(gp.px, src["positron_p"][:4] * src["positron_u"][:4, 0])
    g, gp, n, seed = H.bench_prepare_starts(4, seed=2)          # rows 8, 9, 0, 1
    assert seed == 2 and list(g.event) == [9, 10, 1, 2] and list(gp.event) == [9, 10, 1, 2]
    np.savez(tmp_path / "dio.npz", **_gen_file(5, [None]))
    monkeypatch.setenv("CETRACKER_STARTS", str(tmp_path / "dio.npz"))
    g, gp, n, seed = H.bench_prepare_starts(3)
    assert gp is None and len(g) == 3


def test_run_takes_a_births_frame_as_births_not_as_a_stop_table(monkeypatch):
    """A births DataFrame (births_from_starts) has x, y, z, t columns too: run() must not draw CE births from it."""
    seen = {}

    class Chain:
        def __init__(self, **kw):
            pass

        def births(self, stops, n, seed):
            raise AssertionError("a births frame was read as a stop table")

        def __call__(self, births, seed, digis=True, event_timing=None, positrons=None):
            seen.update(births=births, positrons=positrons)
            return {}
    monkeypatch.setattr(H, "DeviceChain", Chain)
    monkeypatch.setattr(H, "_CHAIN", {})
    src = _pair_file(3)
    g, gp = H.births_from_starts(src), H.positron_births_from_starts(src)
    H.run(g, 1, positrons=gp)
    assert seen["births"] is g and seen["positrons"] is gp


def test_rpc_pmin_select_keeps_events_by_the_electron_and_maps_their_positrons():
    src = _pair_file(8)
    g = H.births_from_starts(src)
    pe = np.linalg.norm(g[["px", "py", "pz"]].to_numpy(), axis=1)
    cut = float(np.median(pe))
    src["positron_p"] = np.where(np.arange(8) % 2, 2 * cut, cut / 2)   # every other positron below the cut
    gp = H.positron_births_from_starts(src)
    pp = np.linalg.norm(gp[["px", "py", "pz"]].to_numpy(), axis=1)
    kept, kp, rows, prow = H.rpc_pmin_select(g, gp, cut)
    assert list(rows) == list(np.flatnonzero(pe >= cut)) and list(kept.event) == list(g.event[rows])
    both = np.flatnonzero((pe >= cut) & (pp >= cut))
    assert 0 < len(both) < len(rows) and list(kp.event) == list(gp.event[both])
    assert list(kept.event[prow]) == list(kp.event)              # each positron points at its own event
    kept, kp, rows, prow = H.rpc_pmin_select(g, None, cut)
    assert kp is None and prow is None and len(kept) == len(rows)
    with pytest.raises(ValueError, match="positron births"):
        H.rpc_pmin_select(g, gp.iloc[:2], cut)


def test_run_with_rpc_pmin_runs_the_kept_events_and_reports_their_rows(monkeypatch):
    seen = {}

    class Chain:
        def __init__(self, **kw):
            pass

        def __call__(self, births, seed, digis=True, event_timing=None, positrons=None, positron_rows=None):
            seen.update(births=births, positrons=positrons, positron_rows=positron_rows, event_timing=event_timing)
            return {"nrow": np.zeros(len(births))}
    monkeypatch.setattr(H, "DeviceChain", Chain)
    monkeypatch.setattr(H, "_CHAIN", {})
    src = _pair_file(6)
    g, gp = H.births_from_starts(src), H.positron_births_from_starts(src)
    pe = np.linalg.norm(g[["px", "py", "pz"]].to_numpy(), axis=1)
    cut = float(np.median(pe))
    timing = {"pbtime": np.arange(6.0)}
    res = H.run(g, 1, positrons=gp, rpc_pmin=cut, event_timing=timing)
    rows = np.flatnonzero(pe >= cut)
    assert list(res["rows"]) == list(rows) and res["generated"] == 6 and len(res["nrow"]) == len(rows)
    kept, kp, _, prow = H.rpc_pmin_select(g, gp, cut)
    assert list(seen["births"].event) == list(g.event[rows])
    assert list(seen["positrons"].event) == list(kp.event) and list(seen["positron_rows"]) == list(prow)
    assert list(seen["event_timing"]["pbtime"]) == list(rows.astype(float))
    seen.clear()
    res = H.run(g, 1, rpc_pmin=1e9)                               # nothing kept: no chain call
    assert seen == {} and res["generated"] == 6 and len(res["rows"]) == 0
    H.run(g, 1, positrons=gp)                                     # default: every event, 1:1 pairs
    assert seen["births"] is g and seen["positron_rows"] is None
    with pytest.raises(ValueError, match="DataFrames"):
        H.run((np.zeros((1, 3)), np.ones((1, 3)), np.ones(1), np.zeros(1)), 1, rpc_pmin=60.0)


def test_bench_run_starts_runs_pairs_unless_rpc_legs_electron(monkeypatch):
    seen = []

    def fake_run(births, seed, *, digis=True, positrons=None, **kw):
        seen.append((seed, positrons, dict(kw, digis=digis) if not digis else kw))
        return {"track": None, "nrow": np.zeros(len(births)), "tracker": None}
    monkeypatch.setattr(H, "run", fake_run)
    g, gp = H.births_from_starts(_pair_file(3)), H.positron_births_from_starts(_pair_file(3))
    H.bench_run_starts((g, gp, 3, 5), seed=1, offline_root="o")
    assert seen[-1][0] == 5 and seen[-1][1] is gp and seen[-1][2] == {"offline_root": "o"}
    H.bench_run_starts((g, gp, 3, None), seed=1, rpc_legs="electron")
    assert seen[-1][0] == 1 and seen[-1][1] is None
    H.bench_run_starts((g, None, 3, None))                        # DIO: no positron leg
    assert seen[-1][1] is None
    H.bench_run_starts((g, gp, 3, None), digis=False)             # no digis: the electron only, exact
    assert seen[-1][1] is None and seen[-1][2] == {"digis": False}
    H.bench_run_starts((g, gp, 3, None), digis=False, rpc_pmin=60.0)
    assert seen[-1][1] is None and seen[-1][2] == {"rpc_pmin": 60.0, "digis": False}
    H.bench_run_starts((g, None, 3, None), rpc_pmin=60.0)       # DIO file: rpc_pmin does not apply
    assert seen[-1][2] == {}
    H.bench_run_starts((g, gp, 3, None), rpc_legs="electron", rpc_pmin=60.0)
    assert seen[-1][1] is None and seen[-1][2] == {"rpc_pmin": 60.0}
    with pytest.raises(ValueError, match="rpc_legs"):
        H.bench_run_starts((g, gp, 3, None), rpc_legs="positron")


def test_run_batches_cuts_births_and_positrons_at_the_same_rows(monkeypatch):
    seen = []

    def fake_run(births, seed, *, positrons=None, **kw):
        seen.append((list(births.event), None if positrons is None else list(positrons.event), seed, kw))
        return {"n": len(births)}
    monkeypatch.setattr(H, "run", fake_run)
    src = _pair_file(7)
    g, gp = H.births_from_starts(src), H.positron_births_from_starts(src)
    out = list(H.run_batches(g, 5, positrons=gp, batch=3, dtype="float32", offline_root="o"))
    assert [a for a, _ in out] == [0, 3, 6] and [r["n"] for _, r in out] == [3, 3, 1]
    assert [e for e, _, _, _ in seen] == [[1, 2, 3], [4, 5, 6], [7]]
    assert [p for _, p, _, _ in seen] == [e for e, _, _, _ in seen]
    assert all(kw == {"dtype": "float32", "offline_root": "o"} for *_, kw in seen)
    seeds = [s for _, _, s, _ in seen]
    assert len(set(seeds)) == 3                                   # each call its own draws
    again = []
    monkeypatch.setattr(H, "run", lambda b, s, **kw: again.append(s) or {})
    list(H.run_batches(g, 5, batch=3))
    assert again == seeds                                         # reproducible from the seed
    list(H.run_batches(g, 6, batch=3))
    assert again[3:] != seeds


def test_run_batches_default_size_follows_the_dtype(monkeypatch):
    sizes = []
    monkeypatch.setattr(H, "run", lambda b, s, **kw: sizes.append(len(b)) or {})
    monkeypatch.setattr(H, "BIRTHS_PER_CALL", {"float32": 4, "float64": 2})
    g = H.births_from_starts(_gen_file(5, [None]))
    list(H.run_batches(g, 1, dtype="float32"))
    assert sizes == [4, 1]
    sizes.clear()
    list(H.run_batches(g, 1))                                     # DeviceChain's default dtype: float64
    assert sizes == [2, 2, 1]
    sizes.clear()
    list(H.run_batches(g, 1, dtype=np.float32))
    assert sizes == [4, 1]
    assert set(H.BIRTHS_PER_CALL) == {"float32", "float64"}


def test_run_batches_rejects_unpaired_positrons_and_empty_calls(monkeypatch):
    monkeypatch.setattr(H, "run", lambda *a, **k: {})
    src = _pair_file(4)
    g, gp = H.births_from_starts(src), H.positron_births_from_starts(src)
    with pytest.raises(ValueError, match="positron births"):
        list(H.run_batches(g, 1, positrons=gp.iloc[:3]))
    with pytest.raises(ValueError, match="positive"):
        list(H.run_batches(g, 1, batch=0))


@pytest.mark.parametrize("args", [["t.root", "--starts", "s.npz"], ["--stops", "x.npz", "--starts", "s.npz"],
                                  [], ["t.root", "--shards", "0", "1"]])
def test_cli_starts_argument_rules(args, capsys, tmp_path):
    with pytest.raises(SystemExit):
        H.main(args + ["--outdir", str(tmp_path), "--gdml", "g", "--maps", "m", "--offline-root", "o"])


def test_resident_chunks_equal_the_padded_slices_of_the_flat_steps():
    """DeviceChain._digitize_resident's jitted flat steps and event chunks: the rows a per-chunk slice of the flat
    valid steps gives, ev shifted by the chunk's first event, zero beyond (digi_resident's padding), at fixed sizes."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    rng = np.random.default_rng(3)
    nev, slots = 9, 6
    valid = rng.uniform(size=(nev, slots)) < 0.5
    valid[4] = False                                              # an event without steps
    s = {k: rng.normal(size=(nev, slots)) for k in H.DIGI_COLS}
    s["shape"] = rng.integers(0, 3, (nev, slots)).astype(np.int32)
    s["ion"] = rng.integers(0, 2, (nev, slots)).astype(np.int32)
    for k, hi in (("plane", 36), ("panel", 6), ("straw", 96)):
        s[k] = rng.integers(0, hi, (nev, slots)).astype(np.int32)
    s["valid"] = valid
    tr, sl = np.nonzero(valid)
    ref = {k: s[k][tr, sl] for k in H.DIGI_COLS}
    ref["sid"] = ((s["plane"][tr, sl].astype(np.int64) << 10) | (s["panel"][tr, sl].astype(np.int64) << 7)
                  | s["straw"][tr, sl])
    ref["ev"] = tr.astype(np.int64)
    nv = len(tr)
    flat, chunk = H._resident_steps()
    st = flat({k: jnp.asarray(v) for k, v in s.items()}, 64)
    for k, v in ref.items():
        got = np.asarray(st[k])
        assert got.dtype == np.asarray(jnp.asarray(v)).dtype, k
        assert np.array_equal(got[:nv], v) and not got[nv:].any(), k
    start = np.concatenate([[0], np.cumsum(valid.sum(1))])
    for e0, ne in ((0, 3), (3, 2), (5, 4), (4, 1)):
        a, b = int(start[e0]), int(start[e0 + ne])
        sub = chunk(st, jnp.int64(a), jnp.int64(b - a), jnp.int64(e0), 32)
        for k, v in ref.items():
            want = (v[a:b] - e0) if k == "ev" else v[a:b]
            got = np.asarray(sub[k])
            assert got.shape == (32,) and np.array_equal(got[:b - a], want) and not got[b - a:].any(), (k, e0)


def test_bench_prepare_with_a_seed_draws_that_seeds_births(tmp_path, monkeypatch):
    """bench --fresh-inputs: bench_prepare(n, seed=s) draws the births run() would draw for seed s; without a seed it
    returns the stops as before."""
    rng = np.random.default_rng(4)
    stops = {"x": rng.normal(-3904, 20, 500), "y": rng.normal(0, 20, 500), "z": rng.uniform(5400, 6300, 500),
             "t": rng.exponential(300, 500)}
    np.savez(tmp_path / "stops.npz", **stops)
    monkeypatch.setenv("CETRACKER_STOPS", str(tmp_path / "stops.npz"))
    s, n = H.bench_prepare(64)
    assert n == 64 and set(s) == {"x", "y", "z", "t"} and np.array_equal(s["z"], stops["z"])
    births, n, seed = H.bench_prepare(64, seed=7)
    assert (n, seed) == (64, 7)
    for a, b in zip(births, H.DeviceChain.births(stops, 64, 7)):
        assert np.array_equal(a, b)
    other = H.bench_prepare(64, seed=8)[0]
    assert not np.array_equal(births[0], other[0])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_dts_rows_count_the_rows_primaryfilter_counts(dtype):
    """dts_rows: valid rows with |p| > 50 MeV/c and ionizing energy > 1 eV (the dts PrimaryFilter's step test)."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    p = np.array([[104.0, 60.0, 50.0, 49.9, 104.0, 104.0],
                  [30.0, 104.0, 104.0, 104.0, 104.0, 104.0]])
    eion = np.array([[1e-3, 1e-3, 1e-3, 1e-3, 0.0, 1e-3],
                     [1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3]])
    valid = np.array([[True, True, True, True, True, False],
                      [True, True, True, False, False, False]])
    u = np.array([0.6, 0.0, 0.8])                                  # unit direction: |p| is the momentum
    s = {"px": p * u[0], "py": p * u[1], "pz": p * u[2], "eion": eion, "valid": valid}
    s = {k: jnp.asarray(v if k == "valid" else v.astype(dtype)) for k, v in s.items()}
    got = np.asarray(H.dts_rows(s))
    # row 0: 104 and 60 pass; exactly 50 and 49.9 fail; no ionization fails; invalid fails. row 1: two of 104
    assert got.tolist() == [2, 2]


def test_dts_keep_takes_the_tracker_rows_or_the_calorimeter():
    nrow = np.array([0, 11, 12, 40, 0, 0])
    calo = np.array([0.0, 44.9, 0.0, 0.0, 45.0, np.nan])
    assert H.dts_keep(nrow).tolist() == [False, False, True, True, False, False]
    assert H.dts_keep(nrow, calo).tolist() == [False, False, True, True, True, False]
    assert (H.DTS_MIN_P, H.DTS_MIN_STEPS, H.DTS_MIN_CALO) == (50.0, 12, 45.0)
