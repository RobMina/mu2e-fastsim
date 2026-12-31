"""W1 and W2-W4 approximation levels reach the chains' code paths (beamfastsim.approximations)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mu2efastsim import approximations as A
from beamfastsim import approximations as BA
from beamfastsim import cetracker as H


class Reached(Exception):
    pass


def test_declarations_load_by_workflow_and_alias():
    assert A.load("beamfastsim", "W1") is BA.W1
    for name in ("W2", "W3", "W4", "W2-W4"):
        assert A.load("beamfastsim", name) is BA.W2
    with pytest.raises(ValueError, match="name one"):
        A.load("beamfastsim")


def test_w2_levels_are_device_chain_keywords():
    """Every level's argument is a DeviceChain keyword, except rpc_legs, which the bench entries take themselves."""
    import inspect
    params = inspect.signature(H.DeviceChain.__init__).parameters
    entry = set(inspect.signature(H.bench_run_starts).parameters) & set(inspect.signature(H.bench_run).parameters)
    for a in BA.W2.approximations:
        for level in a.levels:
            for key in a.sets.get(level, {}):
                assert key in params or (key == "rpc_legs" and key in entry), (a.name, key)


def test_rpc_legs_defaults_to_pairs_and_electron_reaches_the_bench_entries():
    a = BA.W2.get("rpc_legs")
    assert a.default == "pair" and a.fidelity == "pair" and a.fast is None
    assert "rpc_internal_electron_only" not in BA.W2.fixed and "rpc_internal_conversion_only" in BA.W2.fixed
    for preset in A.PRESETS:
        assert "rpc_legs" not in BA.W2.select(preset).arguments()
    assert BA.W2.select(overrides={"rpc_legs": "electron"}).arguments() == {"rpc_legs": "electron"}


def test_cetracker_cli_records_electron_for_an_rpc_pair_file(monkeypatch, tmp_path):
    """The CLI writes the electron's injector table: for an RPC pair file its record says rpc_legs electron."""
    rng = np.random.default_rng(2)
    n = 4
    src = {k: rng.normal(size=n) for k in ("x", "y", "z", "px", "py", "pz")}
    u = rng.normal(size=(n, 3))
    src.update(time=rng.uniform(500.0, 900.0, n), pdg=np.full(n, 11, np.int32), positron_p=rng.uniform(20, 80, n),
               positron_u=u / np.linalg.norm(u, axis=1)[:, None])
    np.savez(tmp_path / "rpc.npz", **src)
    seen = {}
    monkeypatch.setattr(H.cechain, "from_offline", lambda geom, root: None)

    def chain(*args, **kw):
        raise Reached
    monkeypatch.setattr(H, "DeviceChain", chain)
    real = A.Selection.set_effective

    def spy(self, name, level, reason):
        seen[name] = level
        return real(self, name, level, reason)
    monkeypatch.setattr(A.Selection, "set_effective", spy)
    argv = ["--starts", str(tmp_path / "rpc.npz"), "--outdir", str(tmp_path / "o"), "--gdml", "g", "--maps", "m",
            "--offline-root", "o", "--backend", "device", "--tracker", "device"]
    with pytest.raises(Reached):
        H.main(argv)
    assert seen.get("rpc_legs") == "electron"
    seen.clear()
    with pytest.raises(Reached):
        H.main(argv + ["--approx", "rpc_legs=electron"])
    assert "rpc_legs" not in seen


def _cetracker_main(monkeypatch, tmp_path, extra):
    """cetracker main up to the DeviceChain construction; returns its keywords and the parsed approximations."""
    seen = {}
    g = pd.DataFrame({"run": [1], "subrun": [1], "event": [1]})
    monkeypatch.setattr(H.tables, "expand", lambda paths: list(paths))
    monkeypatch.setattr(H, "starts", lambda paths: g)
    monkeypatch.setattr(H.cechain, "from_offline", lambda geom, root: None)

    def chain(*args, **kw):
        seen.update(kw)
        raise Reached
    monkeypatch.setattr(H, "DeviceChain", chain)
    argv = ["t.root", "--outdir", str(tmp_path), "--gdml", "g", "--maps", "m", "--offline-root", "o",
            "--backend", "device", "--tracker", "device", *extra]
    with pytest.raises(Reached):
        H.main(argv)
    return seen


def test_cetracker_default_passes_todays_arguments(monkeypatch, tmp_path):
    kw = _cetracker_main(monkeypatch, tmp_path, [])
    assert kw["albedo"] == "default" and kw["complete_outer_wall"] is False and kw["eloss_rounds"] == 32
    assert kw["lane_floor"] is None


def test_cetracker_eloss_rounds(monkeypatch, tmp_path):
    """eloss_poisson_rounds: the fast preset, --approx and --eloss-rounds 16 give the device tracker 16 rounds; the
    flag (recorded as the effective level, like --complete-outer-wall) is refused outside (16, 32) and with the NumPy
    tracker, where a preset's level is dropped (the NumPy tracker's counts have no fixed rounds) instead of
    refused."""
    assert _cetracker_main(monkeypatch, tmp_path, ["--approx-preset", "fast"])["eloss_rounds"] == 16
    assert _cetracker_main(monkeypatch, tmp_path, ["--approx", "eloss_poisson_rounds=rounds16"])["eloss_rounds"] == 16
    assert _cetracker_main(monkeypatch, tmp_path, ["--eloss-rounds", "16"])["eloss_rounds"] == 16
    for extra in (["--eloss-rounds", "24"], ["--tracker", "numpy", "--eloss-rounds", "16"]):
        with pytest.raises(SystemExit):
            _cetracker_main(monkeypatch, tmp_path, extra)

    reached = []

    def numpy_cechain(*args, **kw):
        reached.append(True)
        raise Reached
    monkeypatch.setattr(H, "run_cechain", numpy_cechain)
    assert _cetracker_main(monkeypatch, tmp_path, ["--tracker", "numpy", "--approx-preset", "fast"]) == {}
    assert reached


def test_cetracker_lane_floor(monkeypatch, tmp_path):
    """lane_floor: the fast preset, --approx and --lane-floor 8 give the device chain lane_floor 8 (64, the default,
    passes None: each transport keeps its own floor); the flag is refused outside (8, 64) and with the NumPy tracker,
    where a preset's level is dropped instead of refused."""
    assert _cetracker_main(monkeypatch, tmp_path, ["--approx-preset", "fast"])["lane_floor"] == 8
    assert _cetracker_main(monkeypatch, tmp_path, ["--approx", "lane_floor=floor8"])["lane_floor"] == 8
    assert _cetracker_main(monkeypatch, tmp_path, ["--lane-floor", "8"])["lane_floor"] == 8
    assert _cetracker_main(monkeypatch, tmp_path, ["--lane-floor", "64"])["lane_floor"] is None
    for extra in (["--lane-floor", "16"], ["--tracker", "numpy", "--lane-floor", "8"]):
        with pytest.raises(SystemExit):
            _cetracker_main(monkeypatch, tmp_path, extra)
    reached = []

    def numpy_cechain(*args, **kw):
        reached.append(True)
        raise Reached
    monkeypatch.setattr(H, "run_cechain", numpy_cechain)
    assert _cetracker_main(monkeypatch, tmp_path, ["--tracker", "numpy", "--approx", "lane_floor=floor8"]) == {}
    assert reached


def test_device_chain_refuses_a_lane_floor_that_is_not_a_power_of_two():
    for bad in (0, 3, 12, 8.0, True, np.bool_(True), "8"):
        with pytest.raises(ValueError, match="lane_floor"):
            H.DeviceChain("o", ["m"], "g", lane_floor=bad)


def test_device_chain_lane_floor_reaches_the_ce_and_tracker_transports(monkeypatch):
    """The default passes no min_bucket (each transport's own floor: bit-identical to the chain without the option);
    lane_floor=8 passes min_bucket=8 to the CE-chain and tracker transports."""
    jnp = pytest.importorskip("jax.numpy")
    from types import SimpleNamespace
    FJ = pytest.importorskip("trkfastsim.sim.fieldsteps_jax")  # the beam-only suite has no tracker package
    from beamfastsim import cechain_jax
    calls = []

    def ce(*args, **kw):
        calls.append(("ce", kw.get("min_bucket", "default")))
        n = len(args[4])
        return SimpleNamespace(fate=jnp.full(n, H.cechain.PLANE), T=jnp.full(n, 100.0), u=jnp.ones((n, 3)),
                               x=jnp.zeros((n, 3)), t=jnp.zeros(n))

    def trk(*args, **kw):
        calls.append(("trk", kw.get("min_bucket", "default")))
        return SimpleNamespace(steps={"valid": jnp.ones((len(args[2]), 2), bool)})
    monkeypatch.setattr(cechain_jax, "transport", ce)
    monkeypatch.setattr(FJ, "transport", trk)
    monkeypatch.setattr(H, "dts_rows", lambda steps: None)
    births = tuple(np.ones((3, 3)) if i < 2 else np.ones(3) for i in range(4))
    for floor, want in ((None, "default"), (8, 8)):
        ch = object.__new__(H.DeviceChain)
        ch.__dict__.update(cg=None, maps=None, dt=np.dtype("float64"), lanes=None, ce_unroll=True, ce_shrink=2,
                           nrow=None, trk=None, alb=None, dl=None, _mb={} if floor is None else {"min_bucket": floor})
        calls.clear()
        ch.transport(births, 1)
        assert calls == [("ce", want), ("trk", want)]


@pytest.mark.parametrize("positron", [False, True])
def test_device_chain_lane_floor_reaches_the_albedo_transports(monkeypatch, positron):
    """Both albedo return transports (the electron's, and the positron's own returns) get min_bucket with
    lane_floor=8 and none by default."""
    jnp = pytest.importorskip("jax.numpy")
    from collections import namedtuple
    from types import SimpleNamespace
    import jax
    FJ = pytest.importorskip("trkfastsim.sim.fieldsteps_jax")  # the beam-only suite has no tracker package
    AL = pytest.importorskip("trkfastsim.sim.albedo")
    n = 4
    Res = namedtuple("Res", "steps final")
    calls = []

    def trk_transport(*args, **kw):
        calls.append(kw.get("min_bucket", "default"))
        m = len(args[2])
        return Res(steps={"valid": jnp.ones((m, 2), bool)}, final={"status": jnp.zeros(m, jnp.int32)})
    monkeypatch.setattr(FJ, "transport", trk_transport)
    monkeypatch.setattr(AL, "merge_records", lambda steps, *a: (steps, 0))
    alb = SimpleNamespace(
        g_count=jnp.ones(1, jnp.int32),
        pick=lambda key, x, u, p, t, ex, bz: (jnp.zeros(n, jnp.int32), jnp.zeros(n), jnp.zeros(n)),
        returns=lambda g, phi, te, idx, sz: dict(x=jnp.zeros((sz, 3)), p=jnp.ones((sz, 3)), t=jnp.zeros(sz),
                                                 valid=jnp.arange(sz) < n, isce=jnp.arange(sz) % 2 == 0,
                                                 track=jnp.arange(sz) % n))
    final = {k: jnp.ones(n) for k in ("x", "y", "px", "py", "pz", "t")}
    final.update(z=jnp.full(n, AL.VD_Z), status=jnp.full(n, FJ.LEFT))
    trk = Res(steps={"valid": jnp.ones((n, 2), bool)}, final=final)
    for floor, want in ((None, "default"), (8, 8)):
        ch = object.__new__(H.DeviceChain)
        ch.__dict__.update(alb=alb, alb_bz=1.0, alb_max_chords=None, trk=None,
                           _mb={} if floor is None else {"min_bucket": floor})
        calls.clear()
        ch._albedo(trk, jax.random.PRNGKey(0), positron=positron)
        assert calls == [want] * (2 if positron else 1)


def test_cetracker_fast_preset_turns_the_albedo_off(monkeypatch, tmp_path):
    kw = _cetracker_main(monkeypatch, tmp_path, ["--approx-preset", "fast"])
    assert kw["albedo"] is None and kw["complete_outer_wall"] is False


def test_cetracker_fidelity_preset_takes_the_complete_wall(monkeypatch, tmp_path):
    kw = _cetracker_main(monkeypatch, tmp_path, ["--approx-preset", "fidelity"])
    assert kw["albedo"] == "default" and kw["complete_outer_wall"] is True
    kw = _cetracker_main(monkeypatch, tmp_path, ["--approx", "straw_wall=complete", "--approx", "calo_albedo=none"])
    assert kw["albedo"] is None and kw["complete_outer_wall"] is True


def test_tracker_levels_leave_the_response_tables_alone():
    for preset in A.PRESETS:
        assert BA.W2.select(preset).apply_kwargs({"response": "default"})["response"] == "default"


def test_cetracker_refuses_an_option_against_the_level(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _cetracker_main(monkeypatch, tmp_path, ["--albedo", "lib.npz", "--approx", "calo_albedo=none"])
    with pytest.raises(SystemExit):
        _cetracker_main(monkeypatch, tmp_path, ["--approx", "primary_only_steps=off"])


def test_bench_run_forwards_levels_to_the_device_chain(monkeypatch):
    seen = {}

    def chain(**kw):
        seen.update(kw)
        raise Reached
    monkeypatch.setattr(H, "DeviceChain", chain)
    monkeypatch.setattr(H, "_CHAIN", {})
    kw = BA.W2.select("fast").apply_kwargs({"offline_root": "o"})
    with pytest.raises(Reached):
        H.bench_run(({"x": np.zeros(1)}, 1), **kw)
    assert seen == {"offline_root": "o", "albedo": None, "eloss_rounds": 16, "lane_floor": 8}
    seen.clear()
    monkeypatch.setattr(H, "_CHAIN", {})
    kw = BA.W2.select("fidelity").apply_kwargs({"offline_root": "o", "response": "default"})
    with pytest.raises(Reached):
        H.bench_run(({"x": np.zeros(1)}, 1), **kw)
    assert seen == {"offline_root": "o", "response": "default", "complete_outer_wall": True}


def test_tracker_rows_sampled_reaches_the_device_chain(monkeypatch):
    seen = {}

    def chain(**kw):
        seen.update(kw)
        raise Reached
    monkeypatch.setattr(H, "DeviceChain", chain)
    monkeypatch.setattr(H, "_CHAIN", {})
    kw = BA.W2.select(overrides={"tracker_rows": "sampled"}).apply_kwargs({"offline_root": "o", "response": "default"})
    with pytest.raises(Reached):
        H.bench_run(({"x": np.zeros(1)}, 1), **kw)
    assert seen == {"offline_root": "o", "response": "default", "nrow_library": "default"}
    assert "nrow_library" not in BA.W2.select("fast").apply_kwargs({})
    assert "nrow_library" not in BA.W2.select("fidelity").apply_kwargs({"response": "default"})


def test_sampled_rows_refuse_digis_and_deltas():
    for kw in ({"deltas": "default"}, {"response": None}):
        with pytest.raises(ValueError, match="nrow_library"):
            H.DeviceChain("o", ["m"], "g", **{"response": "default", "nrow_library": "default", **kw})
    ch = object.__new__(H.DeviceChain)
    ch.cond, ch.nrow = object(), object()
    with pytest.raises(ValueError, match="digis=False"):
        ch(None, 1, digis=True)


def test_tsdevice_stock_ds_entrance_reaches_the_ds_only_arm(monkeypatch, tmp_path):
    pytest.importorskip("jax")
    from beamfastsim import tsdevice as dev
    n = 2
    ref = dict(id=np.arange(n), shard=np.zeros(n), pdg=np.full(n, 13), batch=np.zeros(n), x=np.zeros((n, 3)),
               p=np.ones((n, 3)), t=np.zeros(n), stock_x=np.zeros((n, 3)), stock_p=np.ones((n, 3)),
               stock_t=np.zeros(n), stock_pdg=np.full(n, 13), stock_reached=np.ones(n, bool))
    called = []
    monkeypatch.setattr(dev, "_on_cpu", lambda: False)     # the transported TS (the CPU default draws a library)
    monkeypatch.setattr(dev, "load_chain", lambda *a, **k: object())
    monkeypatch.setattr(dev, "load_references", lambda refs, limit: ref)

    def ds_only(*a, **k):
        called.append("ds_only")
        raise Reached

    def full(*a, **k):
        called.append("full")
        raise Reached
    monkeypatch.setattr(dev, "run_ds_only", ds_only)
    monkeypatch.setattr(dev, "run_chain", full)
    base = ["--reference", "r", "--gdml", "g", "--field-config", "f", "--offline-root", "o", "--maps", "m",
            "--ds-geom", "d", "--ds-map", "dm", "--out", str(tmp_path / "o.npz")]
    for extra, arm in (([], "full"), (["--approx-preset", "fidelity"], "ds_only"),
                       (["--approx", "ts_transport=stock_ds_entrance"], "ds_only")):
        with pytest.raises(Reached):
            dev.main(base + extra)
        assert called[-1] == arm
    with pytest.raises(SystemExit):
        dev.main(base + ["--arm", "saved-ts", "--approx-preset", "fidelity"])
    with pytest.raises(SystemExit):
        dev.main(base + ["--approx", "pion_nuclear_interactions=on"])


def test_tsdevice_vacuum_step_level_reaches_the_settings(monkeypatch, tmp_path):
    pytest.importorskip("jax")
    from beamfastsim import tsdevice as dev
    n = 2
    ref = dict(id=np.arange(n), shard=np.zeros(n), pdg=np.full(n, 13), batch=np.zeros(n), x=np.zeros((n, 3)),
               p=np.ones((n, 3)), t=np.zeros(n))
    seen, ds_seen = [], []

    def load_chain(*a, **k):
        st = a[7] if len(a) > 7 else k["settings"]
        seen.append((st.vacuum_step_mm, st.vacuum_turn_cap))
        ds_seen.append(k["ds_prm"].ds)
        raise Reached
    monkeypatch.setattr(dev, "_on_cpu", lambda: False)     # the transported TS (the CPU default draws a library)
    monkeypatch.setattr(dev, "load_chain", load_chain)
    monkeypatch.setattr(dev, "load_references", lambda refs, limit: ref)
    base = ["--reference", "r", "--gdml", "g", "--field-config", "f", "--offline-root", "o", "--maps", "m",
            "--ds-geom", "d", "--ds-map", "dm", "--out", str(tmp_path / "o.npz")]
    for extra in ([], ["--approx", "ts_vacuum_step=long"], ["--approx", "ts_vacuum_step=sagitta"],
                  ["--approx", "ts_vacuum_step=fixed"], ["--approx-preset", "fast"], ["--approx-preset", "fidelity"]):
        with pytest.raises(Reached):
            dev.main(base + extra)
    assert seen == [(20.0, 0.1), (20.0, 0.1), (20.0, 0.0), (0.0, 0.1), (20.0, 0.0), (0.0, 0.1)]
    assert ds_seen == [5.0, 5.0, 5.0, 5.0, 10.0, 5.0]     # ds_step: the transported W1 chain keeps 5 mm by default
    assert BA.W1.select("fast").apply_kwargs({}) == {"vacuum_turn_cap": 0.0, "material_step": 1.0,
                                                     "eloss_dtype": "float32", "ds": 10.0, "ds_long": 20.0}
    assert BA.W1.select("fidelity").apply_kwargs({}) == {"arm": "stock-ds", "vacuum_step": 0.0, "ds": 5.0,
                                                         "ds_long": 0.0, "ts_library": "transport"}
    assert BA.W1.select("default").apply_kwargs({}) == {}


def test_ts_material_step_and_eloss_dtype_levels_reach_the_chain(monkeypatch, tmp_path):
    """ts_material_step and ts_eloss_dtype: each level reaches the chain the tsdevice CLI builds (the material cap in
    Settings, the sampling dtype as load_chain's eloss_dtype), the record says the level that ran (a float32 chain
    samples in float32 at either level, so it records chain; TSDEV_ELOSS_DTYPE=float32 records float32), and both
    are keywords of the tsdevice bench entry but not of the library entry (tslib.bench_chain refuses TS levels)."""
    pytest.importorskip("jax")
    import inspect
    from beamfastsim import tsdevice as dev, tslib
    n = 2
    ref = dict(id=np.arange(n), shard=np.zeros(n), pdg=np.full(n, 13), batch=np.zeros(n), x=np.zeros((n, 3)),
               p=np.ones((n, 3)), t=np.zeros(n))
    seen, records = [], []

    def load_chain(*a, **k):
        st = a[7] if len(a) > 7 else k["settings"]
        seen.append((st.material_step_mm, k["eloss_dtype"]))
        raise Reached

    from_args = A.from_args

    def recording(*a, **k):
        sel = from_args(*a, **k)
        records.append(sel)
        return sel
    monkeypatch.setattr(dev, "_on_cpu", lambda: False)     # the transported TS (the CPU default draws a library)
    monkeypatch.setattr(dev, "load_chain", load_chain)
    monkeypatch.setattr(dev, "load_references", lambda refs, limit: ref)
    monkeypatch.setattr(A, "from_args", recording)
    base = ["--reference", "r", "--gdml", "g", "--field-config", "f", "--offline-root", "o", "--maps", "m",
            "--ds-geom", "d", "--ds-map", "dm", "--out", str(tmp_path / "o.npz")]
    runs = [([], "default"), (["--approx", "ts_material_step=coarse"], "default"),
            (["--approx", "ts_eloss_dtype=float32"], "default"), (["--approx-preset", "fast"], "default"),
            (["--approx-preset", "fidelity"], "default"), (["--material-step", "0.5"], "default"),
            (["--approx", "ts_eloss_dtype=float32", "--dtype", "float32"], "default"), ([], "float32")]
    for extra, env in runs:
        monkeypatch.setattr(dev, "ELOSS_DTYPE", env)
        with pytest.raises(Reached):
            dev.main(base + extra)
    assert seen == [(0.25, "default"), (1.0, "default"), (0.25, "float32"), (1.0, "float32"), (0.25, "default"),
                    (0.5, "default"), (0.25, "float32"), (0.25, "float32")]
    levels = [(r.effective_levels()["ts_material_step"], r.effective_levels()["ts_eloss_dtype"]) for r in records]
    assert levels == [("fine", "chain"), ("coarse", "chain"), ("fine", "float32"), ("coarse", "float32"),
                      ("fine", "chain"), ("coarse", "chain"), ("fine", "chain"), ("fine", "float32")]
    with pytest.raises(SystemExit):        # an explicit option that contradicts the selected level is refused
        dev.main(base + ["--approx", "ts_material_step=coarse", "--material-step", "0.5"])
    with pytest.raises(SystemExit):        # a cap of 0 would leave every material step unconverged
        dev.main(base + ["--material-step", "0"])
    for name, key in (("ts_material_step", "material_step"), ("ts_eloss_dtype", "eloss_dtype")):
        a = BA.W1.get(name)
        assert a.default == a.fidelity and a.fast != a.default and a.default not in a.sets
        assert key in inspect.signature(dev.bench_chain).parameters
        assert key not in inspect.signature(tslib.bench_chain).parameters
    assert BA.W1.get("ts_material_step").sets == {"coarse": {"material_step": 1.0}}
    assert BA.W1.get("ts_eloss_dtype").sets == {"float32": {"eloss_dtype": "float32"}}
    assert dev.Settings().material_step_mm == 0.25


def test_tsdevice_bench_reads_the_eloss_dtype_only_from_its_keyword(monkeypatch):
    """The tsdevice bench entries refuse TSDEV_ELOSS_DTYPE (the bench record states the level only from
    bench_chain(eloss_dtype=)); in a float32 chain both ts_eloss_dtype levels share one chain."""
    pytest.importorskip("jax")
    from beamfastsim import tsdevice as dev
    monkeypatch.setattr(dev, "ELOSS_DTYPE", "float32")
    with pytest.raises(ValueError, match="TSDEV_ELOSS_DTYPE"):
        dev.bench_prepare(4)
    with pytest.raises(ValueError, match="TSDEV_ELOSS_DTYPE"):
        dev.bench_chain((None, (None,) * 4), eloss_dtype="float32")
    monkeypatch.setattr(dev, "ELOSS_DTYPE", "default")
    built = []
    monkeypatch.setattr(dev, "_BENCH_RESIDENT", {})
    monkeypatch.setattr(dev, "load_references", lambda refs, limit=None: {})
    monkeypatch.setattr(dev, "load_chain", lambda *a, **k: built.append(k["eloss_dtype"]) or len(built))
    for name in ("TSDEV_REFERENCE", "TSDEV_GDML", "TSDEV_FIELD_CONFIG", "TSDEV_OFFLINE_ROOT", "TSDEV_MAPS",
                 "TSDEV_DS_GEOM", "TSDEV_DS_OFFLINE_ROOT", "TSDEV_DS_MAP"):
        monkeypatch.setenv(name, "x")
    for dtype, chains in (("float32", ["default"]), ("float64", ["default", "float32"])):
        built.clear()
        monkeypatch.setenv("TSDEV_DTYPE", dtype)
        assert dev._bench_resident()[1] == 1
        assert dev._bench_resident(eloss_dtype="default")[1] == 1
        assert dev._bench_resident(eloss_dtype="float32")[1] == len(chains)
        assert built == chains
    # bench_chain builds no chain for the default level, named or not: it runs on the prepared one
    monkeypatch.setattr(dev, "_bench_resident", lambda *a, **k: pytest.fail("rebuilt the chain"))
    monkeypatch.setattr(dev, "run_chain", lambda chain, *a: (chain, chain))
    for kw in ({}, {"eloss_dtype": None}, {"eloss_dtype": "default"}, {"material_step": 0.25}):
        with pytest.raises(AttributeError):          # the stub chain has no fates: the call reached run_chain
            dev.bench_chain(("prepared", (1, 2, 3, 4)), ts_library="transport", **kw)
    # tslib's prepare (the library replaces the TS stage) does not refuse TSDEV_ELOSS_DTYPE
    from beamfastsim import tslib
    monkeypatch.setattr(dev, "ELOSS_DTYPE", "float32")
    monkeypatch.setattr(dev, "_bench_prepare", lambda n, seed=None: ("chain", "data"))
    monkeypatch.setattr(tslib, "_bench_library", lambda dtype: "library")
    with pytest.raises(AttributeError):                  # "chain" has no dtype: reached past the prepare
        tslib.bench_prepare(4)


def test_records_are_json_and_list_the_fixed_approximations():
    for w in (BA.W1, BA.W2):
        for preset in A.PRESETS:
            r = w.select(preset).record()
            json.dumps(r)
            assert r["fixed"] == sorted(w.fixed)
    assert BA.W2.select("fidelity").record()["no_stock_path"] == ["calo_albedo", "ce_transport", "eloss_poisson_rounds", "lane_floor",
                                                              "rpc_legs",
                                                              "straw_wall", "tracker_hits", "tracker_rows"]


def test_fidelity_preset_without_a_response_sets_only_the_wall():
    assert BA.W2.select("fidelity").apply_kwargs({}) == {"complete_outer_wall": True}


def test_ds_step_levels_reach_the_w1_bench_entry_and_the_b3_commands():
    """ds_step: every level's argument is a keyword of the W1 bench entry (tsdevice.bench_chain) and an option of
    tsdevice and beamfastsim run/point; the default level (platform) takes 10 mm on a CPU device, 5 mm elsewhere, in
    run/point only."""
    pytest.importorskip("jax")
    import inspect
    from beamfastsim import transport, tsdevice as dev
    a = BA.W1.get("ds_step")
    assert a.default == "platform" and a.sets == {"fine": {"ds": 5.0}, "coarse": {"ds": 10.0}}
    from beamfastsim import tslib
    assert "ds" in inspect.signature(dev.bench_chain).parameters
    assert "ds" in inspect.signature(tslib.bench_chain).parameters
    assert transport.b3_ds_step("cpu") == 10.0 and transport.b3_ds_step("gpu") == 5.0
    assert transport.b3_ds_step("cuda") == 5.0 and transport.Params().ds == 5.0


def test_ds_long_step_levels_reach_the_w1_bench_entry_and_the_b3_commands():
    """ds_long_step: every level's argument is a keyword of the W1 bench entry (tsdevice.bench_chain); the default
    level (platform) takes the 20 mm vacuum step on a CPU device and none elsewhere, in run/point only (the W1 chain
    and transport.Params keep it off)."""
    pytest.importorskip("jax")
    import inspect
    from beamfastsim import transport, tsdevice as dev
    a = BA.W1.get("ds_long_step")
    assert a.default == "platform" and a.sets == {"short": {"ds_long": 0.0}, "long": {"ds_long": 20.0}}
    assert "ds_long" in inspect.signature(dev.bench_chain).parameters
    assert transport.b3_ds_long("cpu") == 20.0 and transport.b3_ds_long("gpu") == 0.0
    assert transport.b3_ds_long("cuda") == 0.0 and transport.Params().ds_long == 0.0


def test_downstream_workflows_keep_the_5_mm_ds_step():
    """The cesob, edepana and centuple beam stages call beamfastsim point in-process with --ds 5 --ds-long 0 (the step
    they were validated with), so the platform levels of ds_step and ds_long_step change B3 alone (read from the
    sources: centuple needs the tracker)."""
    import importlib.util
    import re
    root = Path(importlib.util.find_spec("beamfastsim").origin).parent
    for rel in ("cesob.py", "edepana.py", "centuple/__main__.py"):
        src = (root / rel).read_text()
        body = src[src.index("def cmd_point(a):"):]
        body = body[:body.index("beam_main(argv)")]
        assert re.search(r'"--ds", "5"', body) and re.search(r'"--ds-long", "0"', body), rel
