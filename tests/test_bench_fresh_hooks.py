"""Seed-aware prepare hooks of the shared timer (--fresh-inputs): W6 mixing and W8 trigger bench entry points."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

jax = pytest.importorskip("jax")


# ---------------------------------------------------------------- W6: mixing.device_bench

@pytest.fixture
def mixing_config(tmp_path, monkeypatch):
    from mixing import device_backend, device_bench

    class FakeSource:
        made = []

        def __init__(self, manifest, seed, max_selected_rows):
            self.population, self.seed = 100, seed
            FakeSource.made.append(self)

    class FakeBackend:
        made = []

        def __init__(self, args, source):
            self.jax, self.device, self.args = jax, jax.devices("cpu")[0], args
            self.pools, self.state, self.assets = "pools", "state", "assets"
            self._seeds = np.array([args.sampling_seed, args.seed, args.tracker_seed], np.uint64)
            FakeBackend.made.append(self)

    monkeypatch.setattr(device_backend, "Source", FakeSource)
    monkeypatch.setattr(device_backend, "Backend", FakeBackend)
    monkeypatch.setattr(device_bench, "_SHARED", {})
    values = {name: str(tmp_path / name) for name in device_bench.PATHS}
    values.update(out=str(tmp_path / "run"), batch_events=10, max_selected_rows=5)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    return device_bench, path, FakeSource, FakeBackend


def test_mixing_bench_pipelines_by_default(mixing_config):
    bench, path, _, _ = mixing_config
    assert bench.configuration(path).device_pipeline is True
    assert bench.configuration(path).device_pipeline_writers == 3
    assert bench.configuration(path).output_compression == "zstd1"
    assert bench.configuration(path).sampling_receipt == "compact"
    values = json.loads(path.read_text())
    path.write_text(json.dumps({**values, "output_compression": None}))
    assert bench.configuration(path).output_compression is None     # null keeps uproot's ZLIB 1
    path.write_text(json.dumps(values))
    values = json.loads(path.read_text())
    path.write_text(json.dumps({**values, "device_pipeline": False}))
    assert bench.configuration(path).device_pipeline is False


def test_mixing_fixed_prepare_unchanged(mixing_config):
    bench, path, source, backend = mixing_config
    prepared = bench.prepare(20, path)
    assert prepared.shared is None and prepared.args.out.name == "run" and prepared.args.out.is_dir()
    assert prepared.ensure_backend() is backend.made[0]
    with pytest.raises(FileExistsError):
        bench.prepare(20, path)                       # an existing output directory is still refused


def test_mixing_seeded_prepares_share_pools_and_backend(mixing_config):
    bench, path, source, backend = mixing_config
    first, second = bench.prepare(20, path, seed=1), bench.prepare(20, path, seed=2)
    assert len(source.made) == 1 and first.source is second.source is source.made[0]
    assert first.args.out.name == "seed_1" and second.args.out.name == "seed_2"
    assert first.args.out.is_dir() and second.args.out.is_dir() and first.args.out.parent.name == "run"
    b1 = first.ensure_backend()
    assert list(np.asarray(b1._seeds)) == [20261107, 20261107, 20261106]
    b2 = second.ensure_backend()
    assert b1 is b2 is backend.made[0] and len(backend.made) == 1
    assert list(np.asarray(b2._seeds)) == [20261108, 20261108, 20261107]
    assert b2._arguments[3] is b2._seeds
    with pytest.raises(FileExistsError):
        bench.prepare(20, path, seed=1)               # one output directory per seed
    with pytest.raises(ValueError):
        bench.prepare(20, path, seed=-1)


# ---------------------------------------------------------------- W8: trigger.device.bench

@pytest.fixture
def trigger_dumps(monkeypatch, tmp_path):
    from trigger.device import bench, chain as chainmod, menu, run
    sizes = {"a.root": 5, "b.root": 7}
    reads, chains = [], []

    def load_dump(path, tree):
        reads.append(path)
        start = 0 if path == "a.root" else 100
        keys = [(1, 0, start + i) for i in range(sizes[path])]
        return keys, {"sid": [np.arange(1)] * sizes[path], "pbt": np.arange(sizes[path]) + start}, {}

    monkeypatch.setattr(run, "load_dump", load_dump)
    monkeypatch.setattr(run, "conditions", lambda path, tree: "cond")
    monkeypatch.setattr(run, "batches", lambda keys, ev, size, *a, **kw: [(None, len(keys), {"events": [k[2] for k in keys],
                                                                                             "pbt": list(ev["pbt"])})])
    monkeypatch.setattr(menu, "parse_fcl", lambda text: "cfg")
    monkeypatch.setattr(chainmod, "Chain", lambda *a, **kw: chains.append(a) or "chain")
    (tmp_path / "menu.fcl").write_text("")
    monkeypatch.setenv("TRIGGER_DEVICE_DUMPS", "a.root,b.root")
    monkeypatch.setenv("TRIGGER_DEVICE_MENU", str(tmp_path / "menu.fcl"))
    monkeypatch.setenv("TRIGGER_DEVICE_MVA", "mva.xml")
    monkeypatch.setenv("TRIGGER_DEVICE_ORDER", "input")          # the stub batches carry no row indices
    monkeypatch.setattr(bench, "_CHAINS", {})
    monkeypatch.setattr(bench, "_DUMPS", {})
    return bench, reads, chains


def events_of(blocks):
    return [e for file_blocks in blocks for _, b, _ in file_blocks for e in b["events"]]


def test_trigger_fixed_load_takes_the_first_events(trigger_dumps):
    bench, reads, chains = trigger_dumps
    ch, blocks = bench.load(7)
    assert ch == "chain" and events_of(blocks) == [0, 1, 2, 3, 4, 100, 101]


def test_trigger_seeded_slices_are_disjoint_and_built_once(trigger_dumps):
    bench, reads, chains = trigger_dumps
    slices = [events_of(bench.load(4, seed=s)[1]) for s in (0, 1, 2)]
    assert slices == [[0, 1, 2, 3], [4, 100, 101, 102], [103, 104, 105, 106]]
    assert [b for s in slices for b in s] == sorted(set(b for s in slices for b in s))
    assert len(chains) == 1 and sorted(reads) == ["a.root", "b.root"]
    _, blocks = bench.load(4, seed=1)
    assert [nb for file_blocks in blocks for nb, _, _ in file_blocks] == [1, 3]   # per-file blocks kept


def test_trigger_tiered_load_pools_the_files_of_a_seeded_slice(trigger_dumps, monkeypatch):
    """TRIGGER_DEVICE_BLOCKS=tiered (hit order): load pools the slice's events of every file into one Pass that
    records each file's event count; tiered with the input order is refused."""
    bench, reads, chains = trigger_dumps
    from trigger.device import run
    monkeypatch.setenv("TRIGGER_DEVICE_ORDER", "hits")
    monkeypatch.setenv("TRIGGER_DEVICE_BLOCKS", "tiered")
    seen = []

    def tiered_batches(keys, ev, **kw):
        seen.append(kw)
        yield np.arange(len(keys)), len(keys), {"events": [k[2] for k in keys]}
    monkeypatch.setattr(run, "tiered_batches", tiered_batches)
    _, blocks = bench.load(4, seed=1)
    assert len(blocks) == 1 and blocks[0].files == (1, 3) and events_of(blocks) == [4, 100, 101, 102]
    assert seen[-1]["emin"] == 128 and seen[-1]["emax"] == 8192 and seen[-1]["budget"] == 1 << 18
    monkeypatch.setenv("TRIGGER_DEVICE_ORDER", "input")
    with pytest.raises(ValueError, match="needs TRIGGER_DEVICE_ORDER=hits"):
        bench.load(4)
    monkeypatch.setenv("TRIGGER_DEVICE_ORDER", "hits")

    class Compact(str):
        compact = True
    from trigger.device import chain as chainmod
    monkeypatch.setattr(bench, "_CHAINS", {})
    monkeypatch.setattr(chainmod, "Chain", lambda *a, **kw: Compact("chain"))
    with pytest.raises(ValueError, match="compact path"):
        bench.load(4)


def test_trigger_seeded_load_errors_when_the_dumps_run_out(trigger_dumps):
    bench, reads, chains = trigger_dumps
    with pytest.raises(ValueError, match="too few events for seed 2"):
        bench.load(5, seed=2)                         # events [10, 15) of 12
    with pytest.raises(ValueError, match="too few events for seed 3"):
        bench.load(4, seed=3)                         # starts past the end
    with pytest.raises(ValueError):
        bench.load(4, seed=-1)


def test_trigger_hit_order_gives_the_input_order_results(monkeypatch):
    """TRIGGER_DEVICE_ORDER=hits: events batched by digi count, every per-event result back in event order (the
    prescale counter of finish runs in event order), the same as the input-order blocks."""
    from trigger.device import bench, run
    rng = np.random.default_rng(3)
    n = 23
    sizes = rng.integers(1, 300, n)
    keys = [(1, 0, 1000 + i) for i in range(n)]
    ev = {k: [rng.integers(0, 50, m) for m in sizes] for k in run.DIG}
    ev["pbt"], ev["spill"] = np.zeros(n), np.zeros(n, np.int64)

    class Fake:
        def decide(self, b):                                       # a per-event result: its digi count and event
            nh = b["valid"].sum(axis=1)
            return {"p": np.where(b["valid_event"], nh * 100000 + b["event"], -1)}, {"a:tc": b["event"] % 3 == 0}, {}

        def decide_packed(self, b):                                # the chain's packed interface: (key, arrays)
            d, a, _ = self.decide(b)
            return b["valid"].shape, (d, a)

        def unpack(self, key, arrays):
            return arrays

        def finish(self, dec, aux, n_events):
            return {"p": dec["p"][:n_events], "count": np.cumsum(aux["a:tc"][:n_events])}

    out = {}
    for order in ("input", "hits"):
        monkeypatch.setenv("TRIGGER_DEVICE_ORDER", order)
        blocks = [[(nb, b, rows if order == "hits" else None) for rows, nb, b in
                   (run.sorted_batches(keys, ev, 8, hmin=16) if order == "hits" else run.batches(keys, ev, 8, 16))]]
        out[order] = bench.step((Fake(), blocks))[0]
        if order == "hits":   # sorted blocks pad the hit axis to their own largest event only
            assert [b["valid"].shape[1] for _, b, _ in blocks[0]] == sorted(b["valid"].shape[1] for _, b, _ in blocks[0])
    np.testing.assert_array_equal(out["input"]["p"], sizes * 100000 + 1000 + np.arange(n))
    for k in out["input"]:
        np.testing.assert_array_equal(out["hits"][k], out["input"][k])


def test_trigger_chain_compact_default_follows_the_blocks(monkeypatch, tmp_path):
    """The bench chain's compact path: off with tiered blocks (the default on every backend), on a CPU only with fixed
    blocks (TRIGGER_DEVICE_BLOCKS=fixed, the input order, or TRIGGER_DEVICE_COMPACT=1); never on a GPU by default."""
    from trigger.device import bench, chain as chainmod, menu, response, run
    seen = []
    monkeypatch.setattr(menu, "parse_fcl", lambda text: "cfg")
    monkeypatch.setattr(run, "conditions", lambda path, tree: "cond")
    monkeypatch.setattr(response, "load", lambda spec: None)
    monkeypatch.setattr(chainmod, "Chain", lambda *a, **kw: seen.append(kw["compact"]) or "chain")
    (tmp_path / "menu.fcl").write_text("")
    monkeypatch.setenv("TRIGGER_DEVICE_MENU", str(tmp_path / "menu.fcl"))
    monkeypatch.setenv("TRIGGER_DEVICE_MVA", "mva.xml")
    for k in ("TRIGGER_DEVICE_BLOCKS", "TRIGGER_DEVICE_ORDER", "TRIGGER_DEVICE_COMPACT", "TRIGGER_DEVICE_KALFIT",
              "TRIGGER_DEVICE_X64"):
        monkeypatch.delenv(k, raising=False)

    def compact(cpu, **env):
        monkeypatch.setattr(run, "on_cpu", lambda: cpu)
        for k, v in env.items():
            monkeypatch.setenv(f"TRIGGER_DEVICE_{k}", v)
        monkeypatch.setattr(bench, "_CHAINS", {})
        bench._chain(["d.root"], "tree")
        for k in env:
            monkeypatch.delenv(f"TRIGGER_DEVICE_{k}")
        return seen[-1]

    assert compact(True) is False                                # CPU default: tiered blocks, one-call path
    assert compact(True, BLOCKS="fixed") is True
    assert compact(True, ORDER="input") is True                  # no tiered blocks without the hit order
    assert compact(True, COMPACT="1") is True
    assert compact(False) is False                               # GPU default: tiered, one-call path
    assert compact(False, BLOCKS="fixed") is False               # the compact path is a CPU default only
    assert compact(False, COMPACT="1") is True                   # asked for on a GPU: fixed blocks, compact path
    assert compact(True, COMPACT="1", KALFIT="1") is False       # kalfit runs the one-call path (tiered blocks)


def test_trigger_tiered_batches_cover_every_event_within_the_budget():
    """run.tiered_batches: every event once, in digi-count order; each block of hit axis H (the largest tier of its
    events, or of the events that shrank it at a tier boundary) holds tier_events(H) events (a power of two, emin to emax, E x H within the hit budget unless it is already
    emin), full but the last, so its shapes are tiered_shapes'; each event's hits packed as in its own block."""
    from trigger.device import run
    rng = np.random.default_rng(11)
    sizes = np.concatenate([rng.integers(0, 60, 900), rng.integers(60, 700, 40)])
    rng.shuffle(sizes)
    ev = {k: [rng.integers(1, 50, m) for m in sizes] for k in run.DIG}
    ev["pbt"], ev["spill"] = np.zeros(len(sizes)), np.zeros(len(sizes), np.int64)
    keys = [(1, 0, i) for i in range(len(sizes))]
    got = list(run.tiered_batches(keys, ev, budget=1 << 14, hmin=16, emin=8, emax=512))
    rows = np.concatenate([r for r, _, _ in got])
    assert all(nb == b["valid"].shape[0] for _, nb, b in got[:-1])  # every block full but the last
    assert sorted(rows.tolist()) == list(range(len(sizes))) and [sizes[i] for i in rows] == sorted(sizes)
    assert len(got) < len(sizes) / 64                              # a few wide blocks
    for r, nb, b in got:
        E, H = b["valid"].shape
        assert nb == len(r) <= E and E & (E - 1) == 0 and 8 <= E <= 512 and H & (H - 1) == 0 and H >= 16
        assert E * H <= 1 << 14 or E == 8
        assert E == run.tier_events(H, 1 << 14, 8, 512) and max(max(16, 1 << (max(int(sizes[i]), 1) - 1).bit_length())
                                                                for i in r) <= H      # a boundary block: a larger tier's
        assert b["event"][:nb].tolist() == r.tolist() and not b["valid_event"][nb:].any()
        assert b["valid"].sum(axis=1)[:nb].tolist() == [sizes[i] for i in r]
        for j, i in enumerate(r[:5]):
            np.testing.assert_array_equal(b["sid"][j, :sizes[i]], ev["sid"][i])
    shapes = {b["valid"].shape for _, _, b in got}
    assert shapes <= set(run.tiered_shapes(max(sizes), budget=1 << 14, hmin=16, emin=8, emax=512))
    assert run.tiered_shapes(700, budget=1 << 14, hmin=16, emin=8, emax=512) == [
        (512, 16), (512, 32), (256, 64), (128, 128), (64, 256), (32, 512), (16, 1024)]
    for bad in ({"emin": 0}, {"emin": 6}, {"emax": 6000}, {"emin": 64, "emax": 32}, {"budget": 0}, {"hmin": 48}):
        with pytest.raises(ValueError):
            next(run.tiered_batches(keys, ev, **{"budget": 1 << 14, "hmin": 16, "emin": 8, "emax": 512, **bad}))


def test_trigger_tiered_pass_gives_the_per_file_results(monkeypatch):
    """TRIGGER_DEVICE_BLOCKS=tiered: one pass's events of all files in tiered blocks; every file's results (per-event
    values and its own prescale-counter sequence) equal the per-file fixed blocks'."""
    from trigger.device import bench, run
    monkeypatch.setattr(bench, "_WARM", set())
    monkeypatch.setattr(bench, "_STEPPED", [False])
    rng = np.random.default_rng(5)
    files = []
    for f, n in enumerate((370, 50, 610)):
        sizes = np.concatenate([rng.integers(1, 40, n - 3), rng.integers(100, 400, 3)])
        keys = [(1, f, 1000 * f + i) for i in range(n)]
        ev = {k: [rng.integers(0, 50, m) for m in sizes] for k in run.DIG}
        ev["pbt"], ev["spill"] = np.zeros(n), np.zeros(n, np.int64)
        files.append((keys, ev, sizes))

    class Fake:
        def decide_packed(self, b):
            nh = b["valid"].sum(axis=1)
            return b["valid"].shape, [np.where(b["valid_event"], nh * 100000 + b["event"], -1), b["event"] % 3 == 0]

        def unpack(self, key, arrays):
            return {"p": arrays[0]}, {"a:tc": arrays[1]}

        def finish(self, dec, aux, n_events):
            return {"p": dec["p"][:n_events], "count": np.cumsum(aux["a:tc"][:n_events])}

    fixed = [[(nb, b, rows) for rows, nb, b in run.sorted_batches(k, e, 8, hmin=16)] for k, e, _ in files]
    ref = bench.step((Fake(), fixed))
    monkeypatch.setenv("TRIGGER_DEVICE_HITBUDGET", str(1 << 14))
    monkeypatch.setenv("TRIGGER_DEVICE_EMAX", "256")
    tiered = bench._tiered([(k, e) for k, e, _ in files], 16)
    assert tiered.files == (370, 50, 610) and len(tiered) < sum(len(f) for f in fixed)
    shapes = [b["valid"].shape for _, b, _ in tiered]
    assert all(E <= 256 and (E * H <= 1 << 14 or E == 128) for E, H in shapes), shapes
    assert len({E for E, _ in shapes}) > 1                         # the budget narrowed the blocks of the large events
    got = bench.step((Fake(), [tiered]))
    assert len(got) == 3
    for (keys, _, sizes), r, g in zip(files, ref, got):
        np.testing.assert_array_equal(r["p"], sizes * 100000 + np.array([k[2] for k in keys]))
        for k in r:
            np.testing.assert_array_equal(g[k], r[k])
    assert set(shapes) <= set(tiered.shapes) and len(tiered.shapes) == 7     # hit tiers 16 .. 1024

    class Warm(Fake):                                              # the first pass compiles the tiers it lacks
        compact = False
        seen = []

        def decide_packed(self, b):
            assert not b["valid_event"].any() and all(v.shape[0] == b["valid"].shape[0] for v in b.values())
            self.seen.append(b["valid"].shape)
            return Fake.decide_packed(self, b)
    bench._WARM.clear()
    w = Warm()
    bench._warmup(w, [tiered])
    assert sorted(w.seen) == sorted(set(tiered.shapes) - set(shapes))
    bench._warmup(w, [tiered])
    assert len(w.seen) == len(set(tiered.shapes) - set(shapes))   # once per chain and shape
    monkeypatch.delenv("TRIGGER_DEVICE_BLOCKS", raising=False)
    monkeypatch.delenv("TRIGGER_DEVICE_COMPACT", raising=False)
    monkeypatch.delenv("TRIGGER_DEVICE_KALFIT", raising=False)
    monkeypatch.delenv("TRIGGER_DEVICE_X64", raising=False)
    for cpu in (True, False):                                    # default: tiered on every backend
        monkeypatch.setattr(run, "on_cpu", lambda cpu=cpu: cpu)
        assert bench._blocks() == "tiered"
    monkeypatch.setenv("TRIGGER_DEVICE_COMPACT", "1")            # the compact path asked for: fixed blocks
    assert bench._blocks() == "fixed"
    for k, v in (("KALFIT", "1"), ("X64", "paths")):             # ... unless the one-call path is forced
        monkeypatch.setenv(f"TRIGGER_DEVICE_{k}", v)
        assert bench._blocks() == "tiered"
        monkeypatch.delenv(f"TRIGGER_DEVICE_{k}")
    monkeypatch.setenv("TRIGGER_DEVICE_COMPACT", "0")
    assert bench._blocks() == "tiered"
    monkeypatch.delenv("TRIGGER_DEVICE_COMPACT")
    monkeypatch.setenv("TRIGGER_DEVICE_BLOCKS", "bogus")
    with pytest.raises(ValueError):
        bench._blocks()


def test_trigger_early_reject_and_block_fetch(monkeypatch):
    """Approximation early_reject: events with fewer StrawDigis than the bound get every result zero (decisions
    false), the tiered blocks whose events are all below it are not run, the others give the same results;
    reject_bound: exact = the smallest time-cluster MinNHits, a digi count at least that, refused for other path
    families. TRIGGER_DEVICE_FETCH=block gives the same results as all."""
    from trigger.device import approx, bench, run, timecluster
    monkeypatch.setattr(bench, "_WARM", set())
    monkeypatch.setattr(bench, "_STEPPED", [False])
    monkeypatch.setattr(bench, "_warmup", lambda ch, blocks: None)
    rng = np.random.default_rng(9)
    files = []
    for f, n in enumerate((300, 80)):
        sizes = np.concatenate([rng.integers(1, 30, n - 40), rng.integers(30, 300, 40)])
        keys = [(1, f, 1000 * f + i) for i in range(n)]
        ev = {k: [rng.integers(0, 50, m) for m in sizes] for k in run.DIG}
        ev["pbt"], ev["spill"] = np.zeros(n), np.zeros(n, np.int64)
        files.append((keys, ev, sizes))

    class Fake:
        plan = {"tpr_a": {"family": "tpr", "tc": "TC1"}, "apr_b": {"family": "apr", "tc": "TC2"},
                "apr_off": {"family": "disabled"}}
        mods = {"TC1": {"MinNHits": 12}, "TC2": {"MinNHits": 9}}
        tc_calo, tz_s, cpr_tp, mprs, stc, lumi = False, {}, {}, {}, {}, False
        runs = []

        def _tc_labels(self):
            return ["TC1", "TC2"]

        def decide_packed(self, b):
            self.runs.append(b["valid"].shape)
            nh = b["valid"].sum(axis=1)
            return b["valid"].shape, [np.where(b["valid_event"], nh * 100000 + b["event"], -1), b["event"] % 3 == 0]

        def unpack(self, key, arrays):
            return {"p": arrays[0]}, {"a:tc": arrays[1]}

        def finish(self, dec, aux, n_events):
            return {"p": dec["p"][:n_events], "count": np.cumsum(aux["a:tc"][:n_events])}

    monkeypatch.setattr(timecluster, "settings", lambda m: {"minnhits": m["MinNHits"]})
    monkeypatch.setenv("TRIGGER_DEVICE_HITBUDGET", str(1 << 12))
    monkeypatch.setenv("TRIGGER_DEVICE_EMAX", "128")
    tiered = bench._tiered([(k, e) for k, e, _ in files], 16)
    assert [len(c) for c in tiered.counts] == [nb for nb, _, _ in tiered]
    ch = Fake()
    assert bench.reject_bound(ch) == 0
    ref = bench.step((ch, [tiered]))
    nref = len(ch.runs)
    monkeypatch.setattr(approx, "EARLY_REJECT", "off")
    for level, bound in (("exact", 9), ("16", 16), ("64", 64)):
        ch.runs.clear()
        got = bench.step((ch, [tiered]), early_reject=level)      # a bench-only level: it may change between steps
        assert approx.EARLY_REJECT == level and bench.reject_bound(ch) == bound
        skipped = sum(int(c.max()) < bound for c in tiered.counts[:-1])
        assert len(ch.runs) == nref - skipped and (level == "exact" or skipped > 0), (level, skipped)
        for (keys, _, sizes), r, g in zip(files, ref, got):
            low = sizes < bound
            np.testing.assert_array_equal(g["p"], np.where(low, 0, r["p"]))
            tc = np.array([k[2] % 3 == 0 for k in keys]) & ~low
            np.testing.assert_array_equal(g["count"], np.cumsum(tc))
    with pytest.raises(ValueError, match="tiered"):
        bench.step((ch, [[(nb, b, rows) for rows, nb, b in run.sorted_batches(*files[0][:2], 8, hmin=16)]]),
                   early_reject="exact")
    other = Fake()
    other.plan = {**Fake.plan, "cst_c": {"family": "cst"}}
    with pytest.raises(ValueError, match="tpr / apr"):
        bench.reject_bound(other)
    monkeypatch.setenv("TRIGGER_DEVICE_FETCH", "block")
    blk = bench.step((ch, [tiered]))                             # early_reject back to off
    assert approx.EARLY_REJECT == "off"
    for r, g in zip(ref, blk):
        for k in r:
            np.testing.assert_array_equal(g[k], r[k])
    monkeypatch.setenv("TRIGGER_DEVICE_FETCH", "some")
    with pytest.raises(ValueError, match="FETCH"):
        bench.step((ch, [tiered]))


def test_trigger_sorted_batches_cover_every_event_once(monkeypatch):
    from trigger.device import run
    sizes = [5, 0, 70, 3, 3, 129, 1]
    ev = {k: [np.arange(m) for m in sizes] for k in run.DIG}
    ev["pbt"], ev["spill"] = np.zeros(len(sizes)), np.zeros(len(sizes), np.int64)
    keys = [(1, 0, i) for i in range(len(sizes))]
    got = list(run.sorted_batches(keys, ev, 3, hmin=4))
    rows = np.concatenate([r for r, _, _ in got])
    assert all(nb == b["valid"].shape[0] for _, nb, b in got[:-1])  # every block full but the last
    assert sorted(rows.tolist()) == list(range(len(sizes))) and [sizes[i] for i in rows] == sorted(sizes)
    for r, nb, b in got:
        assert nb == len(r) and b["event"][:nb].tolist() == r.tolist()
        assert b["valid"].sum(axis=1)[:nb].tolist() == [sizes[i] for i in r]
    parts = [{"x": np.asarray(r) * 10} for r, _, _ in got]
    np.testing.assert_array_equal(run.unsort([r for r, _, _ in got], parts)["x"], np.arange(len(sizes)) * 10)
    from trigger.device import bench
    monkeypatch.setenv("TRIGGER_DEVICE_ORDER", "bogus")
    with pytest.raises(ValueError):
        bench._order()


def test_hooks_take_a_seed_keyword():
    timer = pytest.importorskip("mu2efastsim.bench")
    from mixing import device_bench
    from trigger.device import bench
    if hasattr(timer, "accepts_seed"):
        assert timer.accepts_seed(device_bench.prepare) and timer.accepts_seed(bench.load)


@pytest.mark.parametrize("writers", [1, 3])
def test_mixing_bench_pipeline_writers(tmp_path, writers):
    """device_pipeline_writers W: up to W batches collected at once, every batch collected once in its own directory,
    the summed metrics unchanged."""
    import threading
    import time
    from mixing import device_bench

    class Source:
        def __init__(self):
            self.index = 0

        def next_batch(self, size):
            self.index += 1
            return SimpleNamespace(count=size, batch_index=self.index)

    class Backend:
        def __init__(self):
            self.active = self.peak = 0
            self.lock, self.collected = threading.Lock(), []

        def dispatch(self, request):
            return request

        def collect(self, request, directory):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            time.sleep(0.05)
            with self.lock:
                self.active -= 1
                self.collected.append((request.batch_index, directory.name))
            return {"events": request.count, "wait_transfer_and_write_s": 0.05, "capacity_usage": {"x": request.batch_index}}

        def sync(self):
            pass

    args = SimpleNamespace(batch_events=10, device_pipeline=True, device_pipeline_writers=writers, out=tmp_path)
    prepared = SimpleNamespace(args=args, source=Source(), events=55, passes=0)
    backend = Backend()
    summary = device_bench._run_pipelined(prepared, backend, tmp_path)
    assert summary["events"] == 55 and summary["batches"] == 6 and summary["capacity_usage_max"] == {"x": 6}
    assert sorted(backend.collected) == [(i, f"batch_{i:08d}") for i in range(1, 7)]
    assert backend.peak == writers
    with pytest.raises(ValueError, match="positive integer"):
        device_bench._run_pipelined(SimpleNamespace(**{**vars(prepared), "args": SimpleNamespace(**{**vars(args), "device_pipeline_writers": 0})}),
                                    backend, tmp_path / "x")


def _decide_main(monkeypatch, tmp_path, extra, cpu):
    """trigger.device.run decide on a fake chain and dump: returns the output JSON and the chain's settings."""
    from trigger.device import chain as chainmod, menu, run
    rng = np.random.default_rng(5)
    n = 37
    sizes = rng.integers(0, 260, n)
    keys = [(1, 0, 500 + i) for i in range(n)]
    ev = {k: [rng.integers(0, 50, m) for m in sizes] for k in run.DIG}
    ev["pbt"], ev["spill"] = np.zeros(n), np.zeros(n, np.int64)
    fields = ("sid", "flag", "time", "edep", "x", "y", "z", "wdist", "uvar", "ncombo", "vvar")
    stock = {p + k: [np.arange(m) for m in sizes] for p in ("s_", "p_") for k in fields}
    seen = {}

    class Fake:
        plan, skipped, response_stale, precision = {}, {}, {}, "float64"

        def __init__(self, *a, compact=False, debug=False, **k):
            seen.update(compact=compact, debug=debug)

        def decide(self, b):                    # per-event results from the event's own digis only
            nh = b["valid"].sum(axis=1)
            seen.setdefault("shapes", []).append(b["valid"].shape)
            idx = np.where(b["valid"], np.cumsum(b["valid"], axis=1) - 1, -1)   # the stub stock's values
            hits = {"valid": b["valid"], **{k: idx for k in fields}}
            return ({"P": (nh + b["event"]) % 3 == 0}, {"a:tc": nh % 2 == 1},
                    {"sh": hits, "ph": hits} if seen["debug"] else {})

        def decide_packed(self, b):             # the chain's packed interface: (key, arrays)
            d, a, _ = self.decide(b)
            return b["valid"].shape, (d, a)

        def unpack(self, key, arrays):
            return arrays

        def finish(self, dec, aux, n_events):  # an event-order counter, as the prescale counter
            return {"P": dec["P"][:n_events], "Q": np.cumsum(aux["a:tc"][:n_events]) % 2 == 0}

    monkeypatch.setattr(run, "load_dump", lambda path, tree: (keys, ev, stock))
    monkeypatch.setattr(run, "conditions", lambda path, tree: None)
    monkeypatch.setattr(menu, "parse_fcl", lambda text: {})
    monkeypatch.setattr(chainmod, "Chain", Fake)
    monkeypatch.setattr(run, "on_cpu", lambda: cpu)
    m = tmp_path / "menu.fcl"
    m.write_text("")
    out = tmp_path / f"out_{len(list(tmp_path.iterdir()))}.json"
    run.main(["decide", "--dump", "d.root", "--menu", str(m), "--tc-mva", "w.xml", "--output", str(out), *extra])
    return json.loads(out.read_text()), seen


def test_trigger_decide_hit_order_and_backend_defaults_give_the_same_decisions(monkeypatch, tmp_path):
    ref, s = _decide_main(monkeypatch, tmp_path, ["--order", "input", "--batch", "512", "--hmin", "64",
                                                  "--no-compact", "--check-hits"], cpu=False)
    assert s["compact"] is False and ref["batching"] == {"order": "input", "blocks": "fixed", "batch": 512, "hmin": 64,
                                                         "compact": False, "pairs": True}
    assert ref["hits"]["straw"]["events_same_count"] == 37 and ref["hits"]["straw"]["exact"]["sid"][0] > 0
    gpu, s = _decide_main(monkeypatch, tmp_path, ["--check-hits"], cpu=False)
    assert s["compact"] is False and gpu["batching"] == {"order": "hits", "blocks": "fixed", "batch": 512, "hmin": 64,
                                                         "compact": False, "pairs": True}
    cpu, s = _decide_main(monkeypatch, tmp_path, ["--check-hits"], cpu=True)     # CPU default: tiered, one-call
    assert s["compact"] is False and cpu["batching"] == {"order": "hits", "blocks": "tiered", "hit_budget": 1 << 18,
                                                         "hmin": 32, "compact": False, "pairs": True}
    assert all(e >= 128 for e, _ in s["shapes"])
    cpc, s = _decide_main(monkeypatch, tmp_path, ["--check-hits", "--compact"], cpu=True)   # the compact path, asked for
    assert s["compact"] is True and cpc["batching"] == {"order": "hits", "blocks": "fixed", "batch": 16, "hmin": 32,
                                                        "compact": True, "pairs": True}
    assert len(s["shapes"]) == 3 and {e for e, _ in s["shapes"]} == {16}
    for other in (gpu, cpu, cpc):
        assert other["decisions"] == ref["decisions"] and other["hits"] == ref["hits"]
    _, s = _decide_main(monkeypatch, tmp_path, ["--no-compact", "--batch", "8"], cpu=True)
    assert s["compact"] is False and {e for e, _ in s["shapes"]} == {8}


def test_trigger_bench_cpu_defaults(monkeypatch):
    from trigger.device import bench, run
    for var in ("TRIGGER_DEVICE_BATCH", "TRIGGER_DEVICE_HMIN", "TRIGGER_DEVICE_COMPACT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(run, "on_cpu", lambda: True)
    assert bench._cpu() == {"batch": 16, "hmin": 32, "compact": True, "blocks": "tiered"}   # bench: blocks unused
    monkeypatch.setattr(run, "on_cpu", lambda: False)
    assert bench._cpu() == {}


def test_trigger_x64_level_is_recorded_and_must_match_the_chain(monkeypatch, capsys):
    """Approximation x64: approx.X64 set by its level; the bench refuses a step whose x64 level differs from the mode
    the chain was built with (TRIGGER_DEVICE_X64), either way round, so the report records the level the chain runs;
    run decide passes the level to the chain on the one-call path and refuses it in float32, with --kalfit or with
    --compact."""
    pytest.importorskip("jax")
    from trigger.device import approx, bench, chain as chainmod, helix, mva, run, timecluster as TC
    for mod, names in ((TC, ("MEDIAN", "F64", "NCAND", "NPEAK", "NTC", "LOOPS", "SUMS")), (helix, ("F64",)),
                       (mva, ("LEVEL",)), (approx, ("EARLY_REJECT",))):
        for name in names:                           # the levels the steps and decide set: restored afterwards
            monkeypatch.setattr(mod, name, getattr(mod, name))
    monkeypatch.setattr(approx, "X64", "all")
    monkeypatch.setattr(bench, "_WARM", set())
    monkeypatch.setattr(bench, "_STEPPED", [False])
    monkeypatch.setattr(bench, "_warmup", lambda ch, blocks: None)
    with pytest.raises(ValueError):
        approx.check({"x64": "half"})
    approx.apply(x64="paths")
    assert approx.X64 == "paths" and approx.current()["x64"] == "paths"
    approx.apply(x64="all")

    class Built:
        def __init__(self, mode):
            self.x64 = mode
    with pytest.raises(ValueError, match="TRIGGER_DEVICE_X64=paths"):
        bench.step((Built("all"), []), x64="paths")        # the level without the variable
    monkeypatch.setattr(approx, "X64", "all")
    with pytest.raises(ValueError, match="x64=all"):
        bench.step((Built("paths"), []))                  # the variable without the level
    monkeypatch.setattr(approx, "X64", "all")
    assert bench.step((Built("paths"), []), x64="paths") == []
    monkeypatch.setattr(approx, "X64", "all")
    monkeypatch.setattr(bench, "_STEPPED", [False])
    assert bench.step((Built("all"), [])) == []

    seen = {}

    class Stop(Exception):
        pass

    def fake(*a, **k):
        seen.update(k)
        raise Stop
    monkeypatch.setattr(chainmod, "Chain", fake)
    monkeypatch.setattr(run.menu, "parse_fcl", lambda text: {})
    monkeypatch.setattr(run, "conditions", lambda *a: None)
    monkeypatch.setattr(run, "load_response", lambda r: None)
    monkeypatch.setattr(run, "Path", lambda p: type("P", (), {"read_text": lambda self: ""})())
    monkeypatch.setattr(run, "on_cpu", lambda: True)
    argv = ["decide", "--dump", "d.root", "--menu", "m", "--tc-mva", "t", "--output", "o.json"]
    with pytest.raises(Stop):
        run.main(argv + ["--approx", "x64=paths"])
    assert seen["x64"] == "paths" and seen["compact"] is False
    capsys.readouterr()
    for bad in (["--precision", "float32"], ["--kalfit"], ["--compact"]):
        with pytest.raises(SystemExit):
            run.main(argv + ["--approx", "x64=paths"] + bad)
        assert "x64=paths is a float64 option" in capsys.readouterr().err, bad
    seen.clear()
    with pytest.raises(Stop):
        run.main(argv)
    assert seen["x64"] == "all" and seen["compact"] is False     # CPU default: tiered blocks, one-call path
    seen.clear()
    with pytest.raises(Stop):
        run.main(argv + ["--compact"])
    assert seen["x64"] == "all" and seen["compact"] is True      # the compact path, asked for


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_trigger_decide_cpu_default_is_tiered_one_call(monkeypatch, tmp_path, precision):
    """run decide on a CPU: tiered blocks with the one-call path by default (the compact path compiles about 120
    executables and can exhaust the process's memory-map count in float64); --compact or --blocks fixed asks for fixed
    blocks with the compact path, as does the input order; a GPU keeps fixed blocks of 512 unless --blocks tiered; an
    inconsistent layout is refused before the chain is built. Every layout gives the same per-event decisions, in
    event order (the prescale counter), and the result records the layout and the precision."""
    pytest.importorskip("jax")
    from trigger.device import approx, chain as chainmod, helix, mva, run, timecluster as TC
    for mod, names in ((TC, ("MEDIAN", "F64", "NCAND", "NPEAK", "NTC", "LOOPS", "SUMS")), (helix, ("F64",)),
                       (mva, ("LEVEL",)), (approx, ("EARLY_REJECT", "X64"))):
        for name in names:                           # the levels decide sets (its defaults): restored afterwards
            monkeypatch.setattr(mod, name, getattr(mod, name))
    monkeypatch.setattr(approx, "X64", "all")
    rng = np.random.default_rng(5)
    n = 300
    sizes = rng.integers(1, 200, n)
    keys = [(1, 0, 1000 + i) for i in range(n)]
    ev = {k: [rng.integers(0, 50, m) for m in sizes] for k in run.DIG}
    ev["pbt"], ev["spill"] = np.zeros(n), np.zeros(n, np.int64)
    seen = []

    class Fake:
        plan, skipped, response_stale = ["p"], [], False

        def __init__(self, *a, **kw):
            self.precision = kw["precision"]
            seen.append({"compact": kw["compact"], "shapes": []})

        def decide_packed(self, b):                  # a per-event result: its digi count and event number
            seen[-1]["shapes"].append(tuple(b["valid"].shape))
            nh = np.asarray(b["valid"]).sum(axis=1)
            return None, ({"p": (nh + np.asarray(b["event"])) % 3 == 0}, {})

        def unpack(self, key, arrays):
            return arrays

        def finish(self, dec, aux, n_events):
            return {"p": dec["p"][:n_events]}

    monkeypatch.setattr(chainmod, "Chain", Fake)
    monkeypatch.setattr(run.menu, "parse_fcl", lambda text: {})
    monkeypatch.setattr(run, "conditions", lambda *a: None)
    monkeypatch.setattr(run, "load_response", lambda r: None)
    monkeypatch.setattr(run, "load_dump", lambda path, tree="trigph": (keys, ev, {}))
    menu_f = tmp_path / "menu.fcl"
    menu_f.write_text("")

    def decide(cpu, *extra):
        monkeypatch.setattr(run, "on_cpu", lambda: cpu)
        out = tmp_path / f"out{len(seen)}.json"
        run.main(["decide", "--dump", "d.root", "--menu", str(menu_f), "--tc-mva", "t", "--output", str(out),
                  "--precision", precision, *extra])
        r = json.loads(out.read_text())
        assert r["precision"] == precision and r["events"] == n
        return r["batching"], r["decisions"], seen[-1]

    bt, dt, st = decide(True)
    assert bt["blocks"] == "tiered" and bt["compact"] is False and st["compact"] is False
    assert bt["hmin"] == 32 and bt["hit_budget"] == 1 << 18
    assert all(E >= 128 for E, _ in st["shapes"]) and sum(1 for v in dt.values() if v) > 0
    bf, df, sf = decide(True, "--compact")
    assert bf["blocks"] == "fixed" and bf["compact"] is True and sf["compact"] is True
    assert all(E == 16 for E, _ in sf["shapes"])
    layouts = {"--blocks fixed": (True, ("--blocks", "fixed"), "fixed", True),
               "--order input": (True, ("--order", "input"), "fixed", True),
               "--no-compact": (True, ("--no-compact",), "tiered", False),
               "--batch 64": (True, ("--batch", "64"), "fixed", True),      # an explicit batch: fixed blocks
               "--kalfit": (True, ("--kalfit",), "tiered", False),           # kalfit: the one-call path, tiered
               "--hmin 48 --blocks fixed": (True, ("--hmin", "48", "--blocks", "fixed"), "fixed", True),
               "gpu": (False, (), "fixed", False),
               "gpu --blocks tiered": (False, ("--blocks", "tiered"), "tiered", False)}
    for name, (cpu, extra, blocks, compact) in layouts.items():
        b, d, sx = decide(cpu, *extra)
        assert (b["blocks"], b["compact"], sx["compact"]) == (blocks, compact, compact), name
        assert d == dt, name                         # the same per-event decisions in every layout
    assert all(E == 512 for E, _ in seen[-2]["shapes"])     # the GPU default: fixed blocks of 512
    monkeypatch.setattr(approx, "X64", "all")
    for bad in (["--blocks", "tiered", "--order", "input"], ["--blocks", "tiered", "--compact"],
                ["--kalfit", "--blocks", "tiered", "--compact"], ["--blocks", "tiered", "--batch", "64"],
                ["--hmin", "48"], ["--hit-budget", "0"]):
        built = len(seen)
        with pytest.raises(SystemExit):
            decide(True, *bad)
        assert len(seen) == built, bad               # refused before the chain is built
