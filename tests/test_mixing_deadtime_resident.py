"""mixing.deadtime_resident on the tiny CRV setup of test_mixing_device_crv, in the device float of
MU2EFS_DEVICE_FLOAT: the route's pulses against Adapter.apply with the same keys, tier promotion, per-block
buffer growth, tier scaling, the shipped capacity file and the coincidence table."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mu2efastsim.testing")
pytest.importorskip("crvfastsim")

from mixing import deadtime_resident as R  # noqa: E402
from mixing import device_crv as D  # noqa: E402
from test_mixing_device_crv import capacity, setup, template, x64  # noqa: E402,F401

# room for 4 microbunches of 2 steps each (the device tests' capacity() holds 2 events of 4 rows at most)
ROOMY = dict(substeps=128, photons=1024, thermal=128, ct1=256, ct2=128, ct3=64, pixel_short=16, pixel_long_streams=16,
             pixel_long_hits=64, charge_clusters=64, digis=64, reco_waveforms=64, coinc_hits=32, coinc_combinations=8)


def env_of(setup):
    geom, cond, cfg, counters, tabs, pmap = setup
    return None, geom, counters, cond, cfg, tabs, pmap


def mixed(n=6, per=2, seed=0):
    """Steps of n microbunches, per steps each, sorted by event as fastmc.draw gives them, and their timing."""
    rng = np.random.default_rng(seed)
    ev = np.repeat(np.arange(n), per)
    k = len(ev)
    bar = rng.integers(0, 4, k)
    steps = {name: np.zeros(k) for name in D.STEP_FLOATS}
    t0 = 300. + rng.uniform(0., 400., k)
    steps.update(event=ev, bar=bar, pdg=np.full(k, 13, np.int64), t0=t0, t1=t0 + 1., x0=bar * 30.,
                 x1=bar * 30. + .1, pz0=np.full(k, 1000.), p1=np.full(k, 1000.), len=np.full(k, .1),
                 edep=np.full(k, .5))
    timing = SimpleNamespace(mc_pbtime=np.zeros(n), reco_pbtime=np.full(n, 10.), event_length=np.full(n, 1675.))
    return steps, timing


def group_inputs(steps, timing, b0, u, rows):
    """Device inputs of microbunches [b0, b0 + u), built here independently of the route: the steps of those
    microbunches padded to rows (events relative to b0), the timing padded to u (padded microbunches masked)."""
    sel = (steps["event"] >= b0) & (steps["event"] < b0 + u)
    k = int(sel.sum())
    pad = lambda v, dtype: np.concatenate([np.asarray(v[sel], dtype), np.zeros(rows - k, dtype)])  # noqa: E731
    cols = {c: pad(steps[c], float) for c in (*D.STEP_FLOATS, "t0", "t1")}
    cols.update(bar=pad(steps["bar"], np.int64), pdg=pad(steps["pdg"], np.int64))
    live = np.arange(b0, b0 + u) < len(timing.mc_pbtime)
    take = lambda v, fill: np.where(live, np.asarray(v, float)[np.minimum(np.arange(b0, b0 + u),  # noqa: E731
                                                                          len(v) - 1)], fill)
    tm = dict(mc_pbtime=take(timing.mc_pbtime, 0.), reco_pbtime=take(timing.reco_pbtime, 0.),
              event_length=take(timing.event_length, float(np.max(timing.event_length))), event_mask=live)
    return dict(columns=cols, mask=np.arange(rows) < k, event=pad(steps["event"] - b0, np.int64)), tm


def apply_pulses(route, steps, timing, seed, rows, caps):
    """The pulses of every group from Adapter.apply (its own key split and stage order) at the given capacities."""
    _, geom, counters, cond, cfg, tabs, pmap = route.env
    m = D.prepare(geom, cond, cfg, counters, dict(caps), tabs, pmap)
    fn = jax.jit(m.apply)
    n, u = len(timing.mc_pbtime), route.u
    parts = []
    for b0 in range(0, n, u):
        col, tm = group_inputs(steps, timing, b0, u, rows)
        tables, err = jax.device_get(fn(col, tm, m.assets, jax.random.fold_in(jax.random.key(seed), b0)))
        assert not any(bool(v) for v in err.values()), {k: bool(v) for k, v in err.items() if bool(v)}
        p = tables["pulses"]
        keep = np.asarray(p["mask"])
        parts.append({c: (np.asarray(v)[keep] + b0 if c == "ev" else np.asarray(v)[keep])
                      for c, v in p.items() if c != "mask"})
    return {c: np.concatenate([q[c] for q in parts]) for c in parts[0]}


def assert_same(got, ref):
    assert got.keys() == ref.keys()
    for c in ref:
        np.testing.assert_array_equal(got[c], ref[c], err_msg=c)


def test_route_pulses_equal_adapter_apply(setup):
    """Every group's pulses equal Adapter.apply's with fold_in(key(seed), first microbunch); the last group is
    padded to u microbunches."""
    caps = capacity(**ROOMY)
    route = R.Route(env_of(setup), {16: caps}, u=4)
    steps, timing = mixed()
    P = route.pulses(steps, timing, seed=7)
    assert route.stats["groups"] == 2 and route.stats["promoted"] == route.stats["regrown"] == 0
    log = route.stats["compile_log"]
    assert [e["rows"] for e in log] == [16] and route.stats["compiles"] == 1
    assert route.stats["cache_hits"] == sum(e["cache_hit"] for e in log)
    assert all(e["prepare_s"] >= 0 and e["compile_s"] > 0 for e in log)
    prof = route.stats["profile"]
    assert prof["runs"] == 2 and route.stats["groups_by_tier"] == {16: 2}
    assert set(route.stats["demand"][16]) == {"substeps", "photons", "thermal"}   # no blocks: shared demand only
    assert 0 < route.stats["demand"][16]["substeps"] <= caps["substeps"]
    assert prof["put_bytes"] > 0 and prof["get_bytes"] > 0
    assert min(prof[k] for k in ("pack_s", "put_s", "run_s", "get_s", "gather_s")) >= 0
    assert route.stats["device_s"] == pytest.approx(prof["put_s"] + prof["run_s"] + prof["get_s"], rel=1e-9)
    assert len(P["ev"]) > 0 and set(np.unique(P["ev"])) <= set(range(6))
    assert_same(P, apply_pulses(route, steps, timing, 7, 16, caps))


def test_pipeline_gives_the_serial_outputs(setup):
    """pipeline: the next group is packed and dispatched ahead; its output is used when no tier changed since (every
    group ahead on a roomy tier, and through promotions, which change no tier), and dispatched again when one did (a
    regrowth): the pulses of the serial loop in each case."""
    caps = capacity(**ROOMY)
    steps, timing = mixed(n=12)
    serial = R.Route(env_of(setup), {16: caps}, u=4).pulses(steps, timing, seed=7)
    piped = R.Route(env_of(setup), {16: caps}, u=4, pipeline=True)
    assert_same(piped.pulses(steps, timing, seed=7), serial)
    assert piped.stats["groups"] == 3 and piped.stats["speculated"] == piped.stats["speculation_used"] == 2
    promote = {8: {**caps, "substeps": 1}, 16: caps}                      # every group overflows tier 8
    piped = R.Route(env_of(setup), promote, u=4, pipeline=True)
    assert_same(piped.pulses(steps, timing, seed=7), serial)
    assert piped.stats["promoted"] == 3 and piped.stats["speculation_used"] == 2
    nblocks = len(D.prepare(*[setup[i] for i in (0, 1, 2, 3)], dict(caps), setup[4], setup[5]).blocks)
    blocks = {16: {**caps, "photon_blocks": [1] * nblocks}}               # the first group regrows the tier
    ref = R.Route(env_of(setup), blocks, u=4).pulses(steps, timing, seed=7)
    piped = R.Route(env_of(setup), blocks, u=4, pipeline=True)
    assert_same(piped.pulses(steps, timing, seed=7), ref)
    assert piped.stats["regrown"] >= 1 and piped.stats["speculation_used"] < piped.stats["speculated"]


def test_overflow_promotes_to_the_next_tier(setup):
    """A group that overflows its tier runs again on the next one, with that tier's pulses."""
    caps = capacity(**ROOMY)
    steps, timing = mixed()
    route = R.Route(env_of(setup), {8: {**caps, "substeps": 1}, 16: caps}, u=4)   # every group overflows
    P = route.pulses(steps, timing, seed=7)
    assert route.stats["promoted"] == 2 and route.stats["regrown"] == 0
    assert route.stats["promoted_by"]["crv_substeps"] == 2 and route.stats["regrown_by"] == {}
    assert route.stats["profile"]["runs"] == 4 and route.stats["groups_by_tier"] == {16: 2}
    assert_same(P, R.Route(env_of(setup), {16: caps}, u=4).pulses(steps, timing, seed=7))


def test_block_buffer_overflow_grows_the_blocks(setup):
    """On the top tier a per-block arrival buffer that overflows grows to BLOCK_MARGIN x its demand and stays a
    per-block buffer (same pulses as the shared buffer, the per-block arrival buffers being exact)."""
    caps = capacity(**ROOMY)
    nblocks = len(D.prepare(*[setup[i] for i in (0, 1, 2, 3)], dict(caps), setup[4], setup[5]).blocks)
    steps, timing = mixed()
    route = R.Route(env_of(setup), {16: {**caps, "photon_blocks": [1] * nblocks}}, u=4)
    P = route.pulses(steps, timing, seed=7)
    grown = route.tiers[16]["photon_blocks"]
    assert route.stats["regrown"] >= 1 and route.stats["regrown_by"] == {"crv_photons": route.stats["regrown"]}
    assert len(grown) == nblocks and max(grown) > 1 and route.tiers[16]["photons"] == caps["photons"]
    demand = route.stats["demand"][16]["photons_blocks"]    # the largest demand per block of the groups that fit
    assert len(demand) == nblocks and all(d <= w <= max(1, int(np.ceil(R.BLOCK_MARGIN * d)))
                                          for d, w in zip(demand, grown))
    k = route.stats["regrown"]                               # a rerun and a compile per regrowth
    assert route.stats["promoted_by"] == {} and route.stats["compiles"] == 1 + k
    assert [e["rows"] for e in route.stats["compile_log"]] == [16] * (1 + k)
    assert route.stats["profile"]["runs"] == 2 + k and route.stats["groups_by_tier"] == {16: 2}
    assert_same(P, R.Route(env_of(setup), {16: caps}, u=4).pulses(steps, timing, seed=7))


def test_grow_and_new_tiers_without_compiling(setup):
    caps = capacity(**ROOMY, binomial="stable")
    route = R.Route(env_of(setup), {16: {**caps, "photon_blocks": [3, 4], "substep_blocks": [5, 6]}}, u=4)
    assert route.tier_for(9) == 16 and route.stats["new_tiers"] == 0
    rows = route.tier_for(17)
    assert rows == R.ROWS_QUANTUM and list(route.tiers) == [16, rows] and route.stats["new_tiers"] == 1
    new = route.tiers[rows]
    assert "photon_blocks" not in new and "substep_blocks" not in new
    assert set(R.SCALE_ROWS) - set(caps) == {"sipm_inputs"}       # sipm_inputs: only with sipm_input "compact"
    for name in R.SCALE_ROWS:
        if name in caps:
            assert new[name] == -(-caps[name] * rows // 16)
    assert "sipm_inputs" not in new and new["thermal"] == caps["thermal"] and new["binomial"] == "stable"
    route.grow(16, ["crv_substeps", "crv_digis"])                  # no demand: every substep block doubles
    assert route.tiers[16]["substep_blocks"] == [10, 12] and route.tiers[16]["photon_blocks"] == [3, 4]
    assert route.tiers[16]["digis"] == 2 * caps["digis"] and route.tiers[16]["substeps"] == caps["substeps"]
    route.grow(16, ["crv_photons"], {"photons_blocks": np.array([2, 9])})   # only the block over its buffer grows
    assert route.tiers[16]["photon_blocks"] == [3, int(np.ceil(R.BLOCK_MARGIN * 9))]
    big = caps["substeps"] + 5                                     # a block over the shared buffer: it doubles
    route.grow(16, ["crv_substeps"], {"substeps_blocks": np.array([1, big])})
    assert route.tiers[16]["substeps"] == 2 * caps["substeps"]
    assert route.tiers[16]["substep_blocks"] == [10, min(int(np.ceil(R.BLOCK_MARGIN * big)), 2 * caps["substeps"])]
    near = 2 * caps["substeps"] - 6         # within the shared buffer, 1.15 x over it: capped, the shared stays
    route.grow(16, ["crv_substeps"], {"substeps_blocks": np.array([1, near])})
    assert route.tiers[16]["substeps"] == 2 * caps["substeps"]
    assert route.tiers[16]["substep_blocks"] == [10, 2 * caps["substeps"]]
    assert route.stats["regrown_by"] == {"crv_substeps": 3, "crv_digis": 1, "crv_photons": 1}
    assert route.stats["regrown"] == 4
    route.grow(16, ["crv_photons"], {"photons_blocks": np.array([1, 1])})    # demand explains nothing: doubles
    assert route.tiers[16]["photon_blocks"] == [6, 2 * int(np.ceil(R.BLOCK_MARGIN * 9))]
    with pytest.raises(RuntimeError, match="fatal"):
        route.grow(16, ["crv_nonfinite"])
    with pytest.raises(RuntimeError, match="no capacity"):
        route.grow(16, ["crv_coinc_hits"])
    with pytest.raises(ValueError, match="sorted by event"):
        steps, timing = mixed()
        route.pulses({k: v[::-1] for k, v in steps.items()}, timing, seed=1)


def test_block_headroom_grows_every_block_without_compiling(setup):
    """block_headroom > 1: a per-block overflow also grows every other block of that buffer to headroom x its
    largest recorded demand (capped at the shared buffer); 1 (the default) grows only the block over its buffer."""
    caps = capacity(**ROOMY, binomial="stable")
    tier = {**caps, "photon_blocks": [3, 4, 5]}
    seen = np.array([4, 2, 5])                           # block 0 over its buffer, the others within
    for headroom, want in ((1.0, [int(np.ceil(R.BLOCK_MARGIN * 4)), 4, 5]), (1.5, [6, 4, 8])):
        route = R.Route(env_of(setup), {16: tier}, u=4, block_headroom=headroom)
        route._record_demand(16, {"photons_blocks": seen}, ["crv_photons"])
        route.grow(16, ["crv_photons"], {"photons_blocks": seen})
        assert route.tiers[16]["photon_blocks"] == want and route.tiers[16]["photons"] == caps["photons"]
    route = R.Route(env_of(setup), {16: tier}, u=4, block_headroom=1e6)        # capped at the shared buffer
    route._record_demand(16, {"photons_blocks": seen}, ["crv_photons"])
    route.grow(16, ["crv_photons"], {"photons_blocks": seen})
    assert route.tiers[16]["photon_blocks"] == [caps["photons"]] * 3 and route.tiers[16]["photons"] == caps["photons"]
    for bad in (0.5, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="block_headroom"):
            R.Route(env_of(setup), {16: tier}, u=4, block_headroom=bad)


@pytest.mark.parametrize("blocks, binomial", [("photon_blocks", "jax"), ("substep_blocks", "stable")])
def test_block_headroom_keeps_the_pulses(setup, blocks, binomial):
    """Per-block buffers grown with headroom on the top tier give the shared buffers' pulses (arrival blocks with
    either sampler, substep blocks with the stable one), in no more regrowths than the default growth."""
    caps = capacity(**ROOMY, binomial=binomial)
    nblocks = len(D.prepare(*[setup[i] for i in (0, 1, 2, 3)], dict(caps), setup[4], setup[5]).blocks)
    steps, timing = mixed()
    tight = {**caps, blocks: [1] * nblocks}
    plain = R.Route(env_of(setup), {16: tight}, u=4)
    roomy = R.Route(env_of(setup), {16: tight}, u=4, block_headroom=2.0)
    P = roomy.pulses(steps, timing, seed=7)
    plain.pulses(steps, timing, seed=7)
    assert 1 <= roomy.stats["regrown"] <= plain.stats["regrown"]
    assert roomy.stats["compiles"] == 1 + roomy.stats["regrown"]
    assert_same(P, R.Route(env_of(setup), {16: caps}, u=4).pulses(steps, timing, seed=7))


def test_saved_capacities_reload_as_the_route_left_them(setup, tmp_path):
    """save_capacities writes the capacity file's tiers as grown, as a file load_capacities reads back; the tiers
    the run added only with new_tiers. No temporary file is left behind."""
    caps = capacity(**ROOMY, binomial="stable")
    route = R.Route(env_of(setup), {16: {**caps, "photon_blocks": [3, 4], "substep_blocks": [5, 6]}}, u=4)
    new = route.tier_for(17)                                       # a tier the run adds
    route.grow(16, ["crv_photons"], {"photons_blocks": np.array([2, 9])})
    path = tmp_path / "caps" / "run.json"
    route.save_capacities(path, "rc_test")
    rc, u, tiers = R.load_capacities(path)
    assert rc == "rc_test" and u == 4 and tiers == {16: route.tiers[16]}
    assert tiers[16]["photon_blocks"] == [3, int(np.ceil(R.BLOCK_MARGIN * 9))]
    again = R.Route(env_of(setup), tiers, u)
    assert again.tiers == tiers and again.tier_for(9) == 16 and again.stats["new_tiers"] == 0
    route.save_capacities(path, "rc_test", new_tiers=True)
    rc, u, tiers = R.load_capacities(path)
    assert tiers == route.tiers and sorted(tiers) == [16, new]
    assert sorted(q.name for q in path.parent.iterdir()) == ["run.json"]
    a = R._parser().parse_args(["--pools", "p.json", "--tracks", "t.npz", "--out", "o.json"])
    assert a.block_headroom == 1.0 and a.save_capacities is None and not a.save_new_tiers
    a = R._parser().parse_args(["--pools", "p.json", "--tracks", "t.npz", "--out", "o.json", "--block-headroom",
                                "1.5", "--save-capacities", str(path), "--save-new-tiers"])
    assert a.block_headroom == 1.5 and a.save_capacities == path and a.save_new_tiers
    umask = os.umask(0)
    os.umask(umask)
    assert path.stat().st_mode & 0o777 == 0o666 & ~umask           # not mkstemp's owner-only mode
    for bad in ("0.5", "inf", "nan"):
        with pytest.raises(SystemExit):
            R._parser().parse_args(["--pools", "p.json", "--tracks", "t.npz", "--out", "o.json",
                                    "--block-headroom", bad])
    with pytest.raises(SystemExit):                                 # before anything is loaded
        R.main(["--pools", "p.json", "--tracks", "t.npz", "--out", "o.json", "--save-new-tiers"])
    assert issubclass(R.RouteOverflow, RuntimeError)
    assert R.Route.from_file(env_of(setup), path, block_headroom=1.5).block_headroom == 1.5


def test_shipped_capacity_file():
    path = R.capacity_file()
    rc, u, tiers = R.load_capacities(path)
    assert rc == R.DEFAULT_RC and u == 4 and list(tiers) == sorted(tiers) and len(tiers) >= 2
    nblocks = {len(c["photon_blocks"]) for c in tiers.values()} | {len(c["substep_blocks"]) for c in tiers.values()}
    assert len(nblocks) == 1
    for rows, c in tiers.items():
        assert rows % R.ROWS_QUANTUM == 0 and c["binomial"] == "stable"
        assert all(1 <= b <= c["photons"] for b in c["photon_blocks"])
        assert all(1 <= b <= c["substeps"] for b in c["substep_blocks"])
        assert all(isinstance(b, int) for b in (*c["photon_blocks"], *c["substep_blocks"]))
    _, _, jaxs = R.load_capacities(path, binomial="jax")
    assert all(c["binomial"] == "jax" and "substep_blocks" not in c and "photon_blocks" in c for c in jaxs.values())
    a = R._parser().parse_args(["--pools", "p.json", "--tracks", "t.npz", "--out", "o.json"])
    assert a.rc == R.DEFAULT_RC and a.binomial is None and a.capacities is None
    with pytest.raises(ValueError, match="is for run configuration"):
        R.Route.from_file((SimpleNamespace(name="run2_v09"),) + (None,) * 6, path)


def test_clusters_match_the_numpy_finder(setup):
    """The host finder's clusters, as fastmc's coincidence table, against coinc.find_event per event: two events
    with a four-layer coincidence each (the pulses of test_mixing_device_crv's packing test), a stray pulse, and an
    empty input."""
    from crvfastsim.deadtime import fastmc as FM
    from crvfastsim.reco import coinc as CO
    route = R.Route(env_of(setup), {16: capacity(**ROOMY)}, u=4)
    P = dict(ev=np.array([0] * 4 + [1] * 5), bar=np.array([0, 1, 2, 3, 0, 1, 2, 3, 0]), sipm=np.array([0] * 8 + [1]),
             seq=np.zeros(9, np.int64), idx=np.array([0, 1, 2, 3, 0, 1, 2, 3, 4]),
             time=np.array([300., 302., 304., 306., 700., 702., 704., 706., 701.]), pe=np.full(9, 12.),
             reflected=np.zeros(9, bool))
    table = route.clusters(P)
    empty = FM.coinc_table([], setup[0])
    assert table.keys() == empty.keys() and all(len(v) == len(table["ev"]) for v in table.values())
    geometry = CO.sector_geom(setup[0], setup[3])
    fcfg = setup[2].finder if setup[2].finder is not None else CO.FinderConfig()
    expected = []
    for ev in (0, 1):
        sel = P["ev"] == ev
        expected.extend((ev, c) for c in CO.find_event({k: v[sel] for k, v in P.items() if k != "ev"}, geometry,
                                                       setup[1].status, fcfg))
    assert len(table["ev"]) == len(expected) == 2
    for row, (ev, cluster) in enumerate(expected):
        assert table["ev"][row] == ev
        np.testing.assert_allclose(table["pe"][row], cluster["pe"], rtol=2e-6)
        np.testing.assert_allclose(table["time"][row], cluster["avgtime"], rtol=2e-6)
        assert table["nlayers"][row] == 4 and table["nhits"][row] >= 4
    none = route.clusters({c: v[:0] for c, v in P.items()})
    assert none.keys() == empty.keys() and len(none["ev"]) == 0


def test_cache_hit_events_are_counted():
    before = R._cache_hits[0]
    R._on_event("/jax/some_other_event")
    R._on_event(R.CACHE_HIT_EVENT, some_tag=1)
    assert R._cache_hits[0] == before + 1


def test_compile_cache_flag_turns_the_cache_on_before_anything_runs(monkeypatch, tmp_path):
    from crvfastsim import compile_cache
    from crvfastsim.deadtime import fastmc as FM
    calls = []
    monkeypatch.setattr(compile_cache, "enable", lambda d: calls.append(("enable", d)) or str(d))

    def stop(path):
        calls.append(("pools", path))
        raise RuntimeError("stop here")
    monkeypatch.setattr(FM, "_pools_from_manifest", stop)
    args = ["--pools", str(tmp_path / "p.json"), "--tracks", str(tmp_path / "t.npz"), "--out", str(tmp_path / "o")]
    with pytest.raises(RuntimeError, match="stop here"):
        R.main([*args, "--compile-cache", str(tmp_path / "cache")])
    assert calls == [("enable", str(tmp_path / "cache")), ("pools", tmp_path / "p.json")]
    calls.clear()
    with pytest.raises(RuntimeError, match="stop here"):
        R.main(args)
    assert calls == [("pools", tmp_path / "p.json")]


AOT_PROBE = """
import json, sys
import jax, jax.numpy as jnp
from crvfastsim import compile_cache
from mixing import deadtime_resident as R
compile_cache.enable(sys.argv[1])
jax.monitoring.register_event_listener(R._on_event)
x = jnp.arange(19.0)
before = R._cache_hits[0]
jax.jit(lambda v: jnp.cos(v) * 2.0 + v.sum()).lower(x).compile()
print(json.dumps(R._cache_hits[0] - before))
"""


def test_an_ahead_of_time_compile_reads_the_persistent_cache(tmp_path):
    """The route's AOT compile (lower().compile()) goes through the persistent cache: a second process reads the
    first one's executable, and JAX reports the hit with the event the route counts (a guard against a renamed event
    in a later JAX)."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(R.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])}
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    run = lambda: json.loads(subprocess.run(  # noqa: E731
        [sys.executable, "-c", AOT_PROBE, str(tmp_path / "cache")], check=True, capture_output=True, text=True,
        env=env, cwd=root).stdout.strip().splitlines()[-1])
    first, second = run(), run()
    assert first == 0 and second >= 1 and any((tmp_path / "cache").iterdir())


def test_host_step_gate_drops_out_of_window_steps(setup):
    """step_gate "host" drops the steps device_crv's step gate rejects before packing: the same pulses as the device
    gate on the steps without them (those take the same rows), the dropped ones counted; steps that are all inside
    the window give the device gate's pulses unchanged."""
    caps = capacity(**ROOMY)
    steps, timing = mixed()
    k = len(steps["event"])
    P0 = R.Route(env_of(setup), {16: caps}, u=4).pulses(steps, timing, seed=7)
    host = R.Route(env_of(setup), {16: caps}, u=4, step_gate="host")
    assert_same(host.pulses(steps, timing, seed=7), P0)
    assert host.stats["steps_dropped"] == 0
    # out-of-window copies (before 100 ns and after 1500 ns), interleaved per event
    late = {c: np.asarray(v).copy() for c, v in steps.items()}
    late["t0"] = np.full(k, 1550.)
    late["t1"] = np.full(k, 1551.)
    early = {c: np.asarray(v).copy() for c, v in steps.items()}
    early["t0"] = np.full(k, 20.)
    early["t1"] = np.full(k, 21.)
    order = np.argsort(np.concatenate([steps["event"]] * 3), kind="stable")
    mixed3 = {c: np.concatenate([np.asarray(early[c]), np.asarray(steps[c]), np.asarray(late[c])])[order]
              for c in steps}
    assert not R.Route(env_of(setup), {16: caps}, u=4, step_gate="host").gate(early, timing).any()
    assert not R.Route(env_of(setup), {16: caps}, u=4, step_gate="host").gate(late, timing).any()
    route = R.Route(env_of(setup), {16: caps}, u=4, step_gate="host")
    assert_same(route.pulses(mixed3, timing, seed=7), P0)
    assert route.stats["steps_dropped"] == 2 * k


@pytest.mark.parametrize("nan_end_time", ["skip", "start"])
def test_host_step_gate_equals_the_device_gate(setup, nan_end_time):
    """Route.gate is device_crv's step gate (both NaN end-time rules) or a malformed payload or bar, on times at and
    around the window edges, the kept band before it, straddling steps, wrapped times and non-zero mc_pbtime."""
    geom, cond, cfg, counters, tabs, pmap = setup
    lo, hi = cfg.window
    rng = np.random.default_rng(3)
    n, k = 5, 4000
    edges = np.array([lo - 100, lo, hi, D.PERIOD, 0.])
    near = edges[rng.integers(0, len(edges), k)] + rng.choice([-1e-9, 0., 1e-9, -.5, .5, -30., 30.], k)
    t0 = np.where(rng.random(k) < .6, near, rng.uniform(-2 * D.PERIOD, 3 * D.PERIOD, k))
    t1 = t0 + np.where(rng.random(k) < .5, rng.uniform(0., 200., k), rng.uniform(-D.PERIOD, D.PERIOD, k))
    t1[rng.random(k) < .05] = np.nan
    t0[rng.random(k) < .02] = np.nan
    t1[rng.random(k) < .01] = np.inf
    ev = np.sort(rng.integers(0, n, k))
    steps = {name: np.ones(k) for name in D.STEP_FLOATS}
    steps.update(event=ev, bar=rng.integers(0, geom.nbars, k), pdg=np.full(k, 13, np.int64), t0=t0, t1=t1,
                 edep=np.full(k, .5), p1=np.full(k, 1000.), len=np.full(k, .1))
    steps["bar"][rng.random(k) < .01] = geom.nbars
    steps["bar"][rng.random(k) < .01] = -1
    steps["edep"][rng.random(k) < .01] = -1.
    steps["x0"][rng.random(k) < .01] = np.nan
    timing = SimpleNamespace(mc_pbtime=np.array([0., 37.5, -12.25, D.PERIOD - 1., -D.PERIOD + 3.]),
                             reco_pbtime=np.zeros(n), event_length=np.full(n, 1675.))
    gated = SimpleNamespace(window=cfg.window, response=SimpleNamespace(nan_end_time=nan_end_time))
    route = R.Route((None, geom, counters, cond, gated, tabs, pmap), {16: capacity(**ROOMY)}, u=4, step_gate="host")
    t1d = np.where(np.isnan(t1), t0, t1) if nan_end_time == "start" else t1
    keep = np.asarray(D._step_gate(jax.numpy.asarray(t0), jax.numpy.asarray(t1d),
                                   jax.numpy.asarray(timing.mc_pbtime[ev]), lo, hi))
    bad = np.isinf(t0) | np.isinf(t1) | (steps["bar"] < 0) | (steps["bar"] >= geom.nbars) | (steps["edep"] < 0)
    for name in D.STEP_FLOATS:
        bad |= ~np.isfinite(steps[name])
    got = route.gate(steps, timing)
    assert keep.any() and (~keep & ~bad).any() and (bad & ~keep).any()
    np.testing.assert_array_equal(got, keep | bad)


def test_host_step_gate_keeps_malformed_steps_for_the_device(setup):
    """A malformed step outside the window is not dropped: the device flags it (crv_input is fatal)."""
    caps = capacity(**ROOMY)
    steps, timing = mixed()
    bad = {c: np.asarray(v).copy() for c, v in steps.items()}
    bad["t0"][0], bad["t1"][0], bad["edep"][0] = 20., 21., -1.
    route = R.Route(env_of(setup), {16: caps}, u=4, step_gate="host")
    assert route.gate(bad, timing)[0]
    with pytest.raises(RuntimeError, match="crv_input"):
        route.pulses(bad, timing, seed=7)
    bar = {c: np.asarray(v).copy() for c, v in steps.items()}         # a bar index out of range, outside the window
    bar["t0"][0], bar["t1"][0], bar["bar"][0] = 20., 21., -1
    assert route.gate(bar, timing)[0]
    with pytest.raises(RuntimeError, match="crv_input"):
        route.pulses(bar, timing, seed=7)
    with pytest.raises(ValueError, match="step_gate"):
        R.Route(env_of(setup), {16: caps}, u=4, step_gate="both")


def test_compact_sipm_input_grows_and_scales(setup):
    """sipm_inputs grows on crv_sipm_inputs and scales with a new tier's rows; tiers without it are unchanged."""
    caps = {**capacity(**ROOMY), "sipm_input": "compact", "sipm_inputs": 64}
    route = R.Route(env_of(setup), {16: caps}, u=4)
    route.grow(16, ["crv_sipm_inputs"])
    assert route.tiers[16]["sipm_inputs"] == 128 and route.stats["regrown_by"] == {"crv_sipm_inputs": 1}
    rows = route.tier_for(40)
    assert route.tiers[rows]["sipm_inputs"] == int(np.ceil(128 * rows / 16))
    plain = R.Route(env_of(setup), {16: capacity(**ROOMY)}, u=4)
    rows = plain.tier_for(40)                                      # tier_for replaces the tiers dict
    assert "sipm_inputs" not in plain.tiers[rows]


# ------------------------------------------------------------------------------------------------ device finder
def coincident(n=6, seed=1):
    """Steps of n microbunches that each cross the four bars within a few ns (a four-layer coincidence each in the
    tiny setup), sorted by event, and their timing."""
    rng = np.random.default_rng(seed)
    ev = np.repeat(np.arange(n), 4)
    k = len(ev)
    bar = np.tile(np.arange(4), n)
    steps = {name: np.zeros(k) for name in D.STEP_FLOATS}
    t0 = 400. + 150. * ev + rng.uniform(0., 2., k)
    steps.update(event=ev, bar=bar, pdg=np.full(k, 13, np.int64), t0=t0, t1=t0 + .1, x0=bar * 30.,
                 x1=bar * 30. + .1, pz0=np.full(k, 1000.), p1=np.full(k, 1000.), len=np.full(k, 2.),
                 edep=np.full(k, 3.))
    timing = SimpleNamespace(mc_pbtime=np.zeros(n), reco_pbtime=np.full(n, 10.), event_length=np.full(n, 1675.))
    return steps, timing


def sorted_table(t):
    o = np.lexsort((np.asarray(t["time"]), np.asarray(t["stype"]), np.asarray(t["ev"])))
    return {k: np.asarray(v)[o] for k, v in t.items()}


def test_device_finder_options_without_compiling(setup):
    caps = capacity(**ROOMY)
    host = R.Route(env_of(setup), {16: caps}, u=4)
    dev = R.Route(env_of(setup), {16: caps}, u=4, finder="device")
    assert host.finder == "host" and "cluster_fields" not in host._caps(16) and "coinc_tiers" not in host._caps(16)
    assert dev._caps(16)["cluster_fields"] == "on" and dev._caps(16)["coinc_tiers"] == R.DEVICE_COINC_TIERS
    assert "coinc_tiers" not in dev.tiers[16]                       # the tier keeps the file's capacities
    own = R.Route(env_of(setup), {16: {**caps, "coinc_tiers": [[2, 64]]}}, u=4, finder="device")
    assert own._caps(16)["coinc_tiers"] == [[2, 64]]
    with pytest.raises(ValueError, match="finder"):
        R.Route(env_of(setup), {16: caps}, u=4, finder="gpu")
    with pytest.raises(RuntimeError, match="finder"):
        dev.pulses(*mixed(), seed=7)
    with pytest.raises(RuntimeError, match="finder"):
        host.device_coinc(*mixed(), seed=7)
    # the finder's flags grow its buffers: the widest hit row, every tier's events (at most u), the combinations
    dev.grow(16, ["crv_coinc_hits"])
    assert dev.tiers[16]["coinc_tiers"][-1] == [1, 8192, 16, 512]
    assert dev.tiers[16]["coinc_tiers"][0] == [4, 512, 12, 64]
    dev.grow(16, ["crv_coinc_tier_events", "crv_coinc_combinations"])
    assert [t[0] for t in dev.tiers[16]["coinc_tiers"]] == [4, 4, 2, 2]
    assert dev.tiers[16]["coinc_combinations"] == 2 * caps["coinc_combinations"]
    assert dev.stats["regrown_by"] == {"crv_coinc_hits": 1, "crv_coinc_tier_events": 1, "crv_coinc_combinations": 1}
    # the default hit tiers widen from the file's coinc_hits; a file's wider event rows are kept; K stops at its cap
    assert R.device_coinc_tiers({"coinc_hits": 600}) == [[2, 1024, 16, 128], [1, 2048, 16, 256], [1, 4096, 16, 512]]
    assert R.device_coinc_tiers({"coinc_hits": 5000}) == [[1, 10000, 16, 512]]
    wide = R.Route(env_of(setup), {16: {**caps, "coinc_tiers": [[8, 64]], "coinc_combinations": 64}}, u=4,
                   finder="device")
    wide.grow(16, ["crv_coinc_tier_events", "crv_coinc_combinations"])
    assert wide.tiers[16]["coinc_tiers"] == [[8, 64]] and wide.tiers[16]["coinc_combinations"] == 128
    with pytest.raises(RuntimeError, match="host finder"):
        wide.grow(16, ["crv_coinc_combinations"])
    empty = R.coinc_from_device(None, setup[0])
    assert set(empty) == {"ev", "stype", "time", "tstart", "tend", "pe", "nhits", "nlayers", "pe_layer", "pe_side",
                          "pos", "bar"} and len(empty["ev"]) == 0


def test_device_finder_slots_grow_to_the_demand():
    """crv_coinc_combinations with the finder's demand: coinc_combinations grows to the main buffer's (and plain
    tiers') slots, a cluster-slot tier to its slots and CLUSTER_MARGIN x its clusters; tiers within their demand are
    unchanged; past a cap the group stops naming the host finder."""
    caps = {"coinc_hits": 128, "coinc_combinations": 64,
            "coinc_tiers": [[4, 512, 12, 64], [2, 1024], [1, 2048, 16, 256]]}
    usage = {"coinc_slots": 40, "coinc_tier_1_slots": 20, "coinc_tier_1_clusters": 70, "coinc_tier_2_slots": 90,
             "coinc_tier_3_slots": 9, "coinc_tier_3_clusters": 100}
    grown = json.loads(json.dumps(caps))
    R.grow_slots(grown, usage)
    assert grown["coinc_combinations"] == 90                     # the plain tier's demand, above the main buffer's
    assert grown["coinc_tiers"] == [[4, 512, 20, 88], [2, 1024], [1, 2048, 16, 256]]
    within = json.loads(json.dumps(caps))
    R.grow_slots(within, {**usage, "coinc_tier_2_slots": 10, "coinc_tier_1_clusters": 10})
    assert within["coinc_combinations"] == 64 and within["coinc_tiers"][0] == [4, 512, 20, 64]
    for over in ({"coinc_tier_1_slots": R.CLUSTER_SLOTS_K_MAX + 1}, {"coinc_tier_3_clusters": R.CLUSTER_SLOTS_MAX + 1},
                 {"coinc_slots": R.COINC_COMBINATIONS_MAX + 1}):
        with pytest.raises(RuntimeError, match="host finder"):
            R.grow_slots(json.loads(json.dumps(caps)), {**usage, **over})
    assert R.DEVICE_COINC_TIERS[-1][2] <= R.CLUSTER_SLOTS_K_MAX


def test_window_tiers_grow_to_the_demand(setup):
    """finder "windows": the route's hit tiers are DEVICE_COINC_WINDOW_TIERS ([events, hits, windows]); a window
    tier grows to its rows' window demand, tiers within it are unchanged, past WINDOWS_MAX the group stops naming the
    host finder."""
    caps = capacity(**ROOMY)
    win = R.Route(env_of(setup), {16: caps}, u=4, finder="windows")
    assert win._caps(16)["cluster_fields"] == "on" and win._caps(16)["coinc_tiers"] == R.DEVICE_COINC_WINDOW_TIERS
    assert R.device_coinc_tiers({"coinc_hits": 600}, windows=True) == [[2, 1024, 8], [1, 2048, 8], [1, 4096, 8]]
    assert R.device_coinc_tiers({"coinc_hits": 5000}, windows=True) == [[1, 10000, 8]]
    with pytest.raises(RuntimeError, match="finder"):
        win.pulses(*mixed(), seed=7)
    tiers = {"coinc_combinations": 8, "coinc_tiers": [[4, 512, 8], [2, 1024, 8], [1, 2048, 8]]}
    grown = json.loads(json.dumps(tiers))
    R.grow_slots(grown, {"coinc_slots": 3, "coinc_tier_1_slots": 5, "coinc_tier_2_slots": 13,
                         "coinc_tier_3_slots": 8, "coinc_tier_2_clusters": 0})
    assert grown == {"coinc_combinations": 8, "coinc_tiers": [[4, 512, 8], [2, 1024, 13], [1, 2048, 8]]}
    with pytest.raises(RuntimeError, match="host finder"):
        R.grow_slots(json.loads(json.dumps(tiers)), {"coinc_tier_3_slots": R.WINDOWS_MAX + 1})
    assert R.DEVICE_COINC_WINDOW_TIERS[-1][2] <= R.WINDOWS_MAX
    # the route's own regrowth keeps the window tiers (a file without coinc_tiers): the windows grow to the demand
    assert "coinc_tiers" not in win.tiers[16]
    win.grow(16, ["crv_coinc_combinations"], {"coinc_tier_1_slots": 12, "coinc_tier_2_slots": 3})
    assert win.tiers[16]["coinc_tiers"] == [[4, 512, 12], *R.DEVICE_COINC_WINDOW_TIERS[1:]]
    assert win.tiers[16]["coinc_combinations"] == caps["coinc_combinations"]


def test_block_rows_grow_to_the_demand(setup):
    """finder "blocks": the route's hit tiers are DEVICE_COINC_BLOCK_TIERS with coinc_rows "blocks"; a tier's rows
    grow to BLOCK_ROW_MARGIN x the rows its blocks needed (not bounded by u), a block wider than the widest tier adds
    a one-row tier of its width (the narrower tiers keep theirs), and the windows grow as the window tiers'."""
    caps = capacity(**ROOMY)
    blk = R.Route(env_of(setup), {16: caps}, u=4, finder="blocks")
    assert blk._caps(16)["coinc_rows"] == "blocks" and blk._caps(16)["coinc_tiers"] == R.DEVICE_COINC_BLOCK_TIERS
    assert "coinc_rows" not in R.Route(env_of(setup), {16: caps}, u=4, finder="windows")._caps(16)
    assert R.device_coinc_tiers({"coinc_hits": 300}, blocks=True) == R.DEVICE_COINC_BLOCK_TIERS[1:]
    with pytest.raises(RuntimeError, match="finder"):
        blk.pulses(*mixed(), seed=7)
    tiers = {"coinc_tiers": [[32, 256, 8], [8, 512, 8], [2, 1024, 8]]}
    rows = json.loads(json.dumps(tiers))
    R.grow_tier_events(rows, 4, {"coinc_tier_1_events": 40, "coinc_tier_2_events": 3, "coinc_tier_3_events": 2},
                       blocks=True)
    assert rows["coinc_tiers"] == [[50, 256, 8], [8, 512, 8], [2, 1024, 8]]
    blind = json.loads(json.dumps(tiers))
    R.grow_tier_events(blind, 4, blocks=True)
    assert [t[0] for t in blind["coinc_tiers"]] == [64, 16, 4]
    wide = json.loads(json.dumps(tiers))
    R.grow_hits(wide, {"coinc_max_hits": 1500}, blocks=True)
    assert wide["coinc_tiers"] == [*tiers["coinc_tiers"], [1, 1536, 8]]
    R.grow_hits(wide, blocks=True)
    assert wide["coinc_tiers"][-1] == [1, 3072, 8] and len(wide["coinc_tiers"]) == 5
    blk.grow(16, ["crv_coinc_tier_events", "crv_coinc_combinations"],
             {"coinc_tier_1_events": 33, "coinc_tier_2_slots": 12})
    assert blk.tiers[16]["coinc_tiers"] == [[42, 256, 8], [8, 512, 12], *R.DEVICE_COINC_BLOCK_TIERS[2:]]


def test_blocks_finder_equals_the_host_finder(setup):
    """finder "blocks": every microbunch's hits above coinc_hits are split into link-blocks, and the blocks of the
    group's microbunches share the rows of one tier; the host finder's coincidence table (to rounding; bar is not
    carried), with no host finder time."""
    caps = {**capacity(**ROOMY), "coinc_hits": 2, "coinc_tiers": [[4, 32, 8]]}
    steps, timing = coincident()
    host = R.Route(env_of(setup), {16: caps}, u=4)
    dev = R.Route(env_of(setup), {16: caps}, u=4, finder="blocks")
    a, b = sorted_table(R.respond(steps, timing, host, 7)), sorted_table(R.respond(steps, timing, dev, 7))
    assert len(a["ev"]) > 0 and a.keys() == b.keys() and dev.stats["finder_s"] == 0.0
    assert (b["bar"] == -1).all()
    for name in ("ev", "stype", "nhits", "nlayers"):
        np.testing.assert_array_equal(b[name], a[name], err_msg=name)
    for name in ("time", "tstart", "tend", "pe", "pe_layer", "pe_side", "pos"):
        np.testing.assert_allclose(b[name], a[name], rtol=1e-5, atol=1e-3, err_msg=name)


def test_device_finder_rows_grow_to_the_demand():
    """crv_coinc_hits and crv_coinc_tier_events with the finder's demand: the widest row grows to the widest event
    (rounded up to HIT_ROW_STEP), only the tiers whose events outnumbered their rows grow (to that count, at most u);
    without a demand they double as before."""
    caps = {"coinc_tiers": [[1, 512], [1, 1024], [1, 4096]]}
    wide = json.loads(json.dumps(caps))
    R.grow_hits(wide, {"coinc_max_hits": 4100})
    assert wide["coinc_tiers"][-1] == [1, 4096 + R.HIT_ROW_STEP]
    R.grow_hits(wide)
    assert wide["coinc_tiers"][-1] == [1, 2 * (4096 + R.HIT_ROW_STEP)]
    busy = json.loads(json.dumps(caps))
    R.grow_tier_events(busy, 4, {"coinc_tier_1_events": 1, "coinc_tier_2_events": 3, "coinc_tier_3_events": 0})
    assert busy["coinc_tiers"] == [[1, 512], [3, 1024], [1, 4096]]
    R.grow_tier_events(busy, 4, {"coinc_tier_1_events": 0, "coinc_tier_2_events": 9, "coinc_tier_3_events": 0})
    assert busy["coinc_tiers"][1] == [4, 1024]                     # at most u
    blind = json.loads(json.dumps(caps))
    R.grow_tier_events(blind, 4)
    assert blind["coinc_tiers"] == [[2, 512], [2, 1024], [2, 4096]]


@pytest.mark.parametrize("finder_caps", [{"coinc_tiers": [[2, 64]]},
                                         {"coinc_hits": 2, "coinc_tiers": [[4, 64, 8, 16]]},
                                         {"coinc_hits": 2, "coinc_tiers": [[4, 64, 8]]}],
                         ids=["side_slots", "cluster_slots", "windows"])
def test_device_finder_equals_the_host_finder(setup, finder_caps):
    """finder "device": the same pulses through the device finder give the host finder's coincidence table (to
    rounding; bar is not carried), and the response has no host finder time; with the events in a tier row whose
    combinations are slotted per first-stage cluster, or enumerated over time windows, too."""
    caps = {**capacity(**ROOMY), **finder_caps}
    steps, timing = coincident()
    host = R.Route(env_of(setup), {16: caps}, u=4)
    dev = R.Route(env_of(setup), {16: caps}, u=4, finder="device")
    a, b = sorted_table(R.respond(steps, timing, host, 7)), sorted_table(R.respond(steps, timing, dev, 7))
    assert len(a["ev"]) > 0 and a.keys() == b.keys() and dev.stats["finder_s"] == 0.0
    assert (b["bar"] == -1).all()
    for name in ("ev", "stype", "nhits", "nlayers"):
        np.testing.assert_array_equal(b[name], a[name], err_msg=name)
    for name in ("time", "tstart", "tend", "pe", "pe_layer", "pe_side", "pos"):
        np.testing.assert_allclose(b[name], a[name], rtol=1e-5, atol=1e-3, err_msg=name)


@pytest.mark.slow   # a compile per regrowth
def test_device_finder_flags_grow_in_place(setup):
    """A device finder overflow grows the tier's finder buffers where it is (no promotion: more rows would not help)
    and gives the roomy tier's table."""
    roomy = {**capacity(**ROOMY), "coinc_tiers": [[2, 64]]}
    steps, timing = coincident()
    first = R.Route(env_of(setup), {16: roomy}, u=4, finder="device")
    ref = R.respond(steps, timing, first, 7)
    # the roomy tier after any charge-buffer growth of its own run: below, only the finder buffers can overflow (a
    # charge-buffer overflow is row-driven and would rightly promote the group to the 32-row tier)
    tight = {**first.tiers[16], "coinc_hits": 1, "coinc_tiers": [[1, 2]]}
    route = R.Route(env_of(setup), {16: tight, 32: tight}, u=4, finder="device")
    got = R.respond(steps, timing, route, 7)
    stats = {k: route.stats[k] for k in ("promoted_by", "regrown_by", "groups_by_tier")}
    assert route.stats["promoted"] == 0 and route.stats["regrown"] >= 1, stats
    assert set(route.stats["regrown_by"]) <= set(R.COINC_FLAGS) and set(route.stats["groups_by_tier"]) == {16}, stats
    a, b = sorted_table(ref), sorted_table(got)
    for name in a:
        np.testing.assert_allclose(b[name], a[name], rtol=1e-5, atol=1e-3, err_msg=name)


@pytest.mark.parametrize("flag", [["--device-mix"], ["--surrogate-u", "8"]])
def test_surrogate_options_need_the_surrogate(flag, tmp_path):
    args = ["--pools", str(tmp_path / "p.json"), "--tracks", str(tmp_path / "t.npz"), "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        R.main([*args, *flag])
