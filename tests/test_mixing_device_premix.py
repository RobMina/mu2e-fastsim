"""Premixed background pool (mixing.device_premix, an approximation, off by default): capacities and refusals, the
per-shift pool choice, the overlay replayed from the donor descriptors, the touched straws and FEBs digitised as the
exact adapters do, the copied pool digis, the backend with and without it, and the saved pool.

Float64 here (the suites' default); test_float32_premix_in_subprocess reruns this file with the float32 tracker and
CRV device floats (MU2EFS_DEVICE_FLOAT=float32, TRKFASTSIM_DEVICE_FLOAT=core)."""
import json
import os
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("mu2efastsim.testing")

from mixing import device_premix as PM, device_premix_table as PT  # noqa: E402

try:     # tracker fixtures (a tracker checkout with its public conditions fixture)
    from test_mixing_device_reuse import CAPS, conditions, helpers  # noqa: F401,E402
except pytest.skip.Exception:
    CAPS = {"clusters_per_step": 64, "drift_clusters": 1024, "straws": 8, "clusters_per_end": 512,
            "pairs_per_straw": 8, "electronics_batch": 2}

    @pytest.fixture
    def helpers():
        pytest.skip("tracker package required")

    @pytest.fixture
    def conditions():
        pytest.skip("tracker package required")

try:     # CRV fixtures (crvfastsim and the public single-PE template)
    from test_mixing_device_crv import adapter as crv_adapter, capacity as crv_capacity, inputs as crv_inputs  # noqa: E402
    from test_mixing_device_crv import setup, template  # noqa: F401,E402
except pytest.skip.Exception:
    crv_adapter = crv_capacity = crv_inputs = None

    @pytest.fixture
    def setup():
        pytest.skip("CRV package and template required")

FLOAT32 = os.environ.get("MU2EFS_DEVICE_FLOAT") == "float32"
PREMIX = {"events_per_shift": 2, "copy_rows": 16, "touched_straws": 8, "crv_copy": {"digis": 64, "pulses": 256},
          "compute": CAPS, "event_jitter": False}


@pytest.fixture(autouse=True, scope="module")
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


# ---------------------------------------------------------------------------------------------------------------
# capacities, refusals, pool size and shifts (host only)


def test_capacities_validated():
    caps = PM.PremixCapacities(**PREMIX)
    assert caps.build_tracker == "exact" and caps.readall == "compute" and caps.coincidences == "recompute"
    assert caps.crv_compute == {} and caps.event_jitter is False
    for name, bad in (("events_per_shift", 0), ("copy_rows", 2.0), ("touched_straws", -1)):
        with pytest.raises(ValueError, match=name):
            PM.PremixCapacities(**{**PREMIX, name: bad})
    with pytest.raises(ValueError, match="crv_copy"):
        PM.PremixCapacities(**{**PREMIX, "crv_copy": {"digis": 4}})
    with pytest.raises(ValueError, match="crv_compute"):
        PM.PremixCapacities(**PREMIX, crv_compute={"pulse_rounds": 2})
    with pytest.raises(ValueError, match="crv_compute"):
        PM.PremixCapacities(**PREMIX, crv_compute={"photons": 0})
    assert caps.truth_join == "always" and PM.PremixCapacities(**PREMIX, truth_join="touched").truth_join == "touched"
    for name, bad in (("build_tracker", "reuse"), ("readall", "copy"), ("coincidences", "copy"),
                      ("truth_join", "never")):
        with pytest.raises(ValueError, match=name):
            PM.PremixCapacities(**PREMIX, **{name: bad})
    with pytest.raises(ValueError, match="event_jitter"):
        PM.PremixCapacities(**{**PREMIX, "event_jitter": 1})
    with pytest.raises(ValueError, match="streams"):
        PM.PremixCapacities(**PREMIX, streams=["MuStopPileup", "MuBeamFlash"])
    from mixing.sampling import STREAMS
    assert PM.PremixCapacities(**PREMIX, streams=list(STREAMS)).events_per_shift == 2


def test_refusals():
    response = {"tracker": CAPS, "crv": {"thermal_counters": "hit"}, "premix": PREMIX}
    assert PM.check_response(response, 2).copy_rows == 16
    with pytest.raises(ValueError, match="tracker_reuse"):
        PM.check_response({**response, "tracker_reuse": {}}, 2)
    with pytest.raises(ValueError, match="thermal_counters"):
        PM.check_response({**response, "crv": {}}, 2)
    with pytest.raises(ValueError, match="thermal_counters"):
        PM.check_response({**response, "crv": {"thermal_counters": "all"}}, 2)
    with pytest.raises(ValueError, match="batch size"):
        PM.check_response(response, 4)


def test_pool_size_coprime_and_shifts():
    assert PM.pool_size(10, [3, 7]) == 10
    assert PM.pool_size(10, [5, 3]) == 11          # 10 shares 5, 11 is prime
    assert PM.pool_size(10, [2, 0]) == 11          # a shift without signal events does not count
    assert PM.pool_size(12, [6, 35]) == 13
    with pytest.raises(ValueError, match="batch size"):
        PM.pool_size(4, [1], batch_events=8)
    shifts, counts = PM.event_shifts([-2., -9., -2., -9., -2.], extra=[-4.])
    np.testing.assert_array_equal(shifts, [-9., -4., -2.])
    np.testing.assert_array_equal(counts, [2, 0, 3])
    np.testing.assert_array_equal(PM.shift_index([-2., -9. + 1e-9, -2.], shifts), [2, 0, 2])
    with pytest.raises(ValueError, match="no shift"):
        PM.shift_index([-7.], shifts)


def test_select_cursors_per_shift():
    """Each event takes the next pool event of its shift; the cursors advance per shift, modulo P."""
    import jax.numpy as jnp
    P, b = 3, 4
    shift_index = np.array([0, 1, 0, 0, 1])                 # five signal frames
    n = 2 * P
    assets = {"shift_index": shift_index, "intensity": np.arange(n) + 100, "counts": np.arange(4 * n).reshape(n, 4),
              "start": np.arange(4 * n).reshape(n, 4) + 1000}
    pools = {"sizes": np.array([5, 7, 3, 6, 4])}
    fn = jax.jit(partial(PM.select, batch_events=b, events_per_shift=P, shifts=2))
    cursors = np.zeros(2, np.int64)
    seen = {0: 0, 1: 0}
    for ordinal, size in ((0, 4), (4, 4), (8, 3)):
        given, cursors, receipt = jax.device_get(fn(assets, cursors, pools, jnp.uint64(ordinal), jnp.int64(size)))
        for i in range(b):
            if i >= size:
                assert receipt["pool_shift"][i] == -1 and receipt["pool_index"][i] == -1
                continue
            s = shift_index[(ordinal + i) % 5]
            local = seen[s] % P
            seen[s] += 1
            g = s * P + local
            assert (receipt["pool_shift"][i], receipt["pool_index"][i], given["pool"][i]) == (s, local, g)
            assert given["intensity"][i] == 100 + g
            np.testing.assert_array_equal(given["start"][i], assets["start"][g])
        np.testing.assert_array_equal(cursors, [seen[0] % P, seen[1] % P])


# ---------------------------------------------------------------------------------------------------------------
# overlay replay and the backend (synthetic pools)


def _fake_pools():
    from mixing import device_synthetic as fake
    from mixing.device_source import Layout, pack_source
    src = fake.source(max_selected_rows=4096)
    layout = Layout(4, 16, dict.fromkeys(src.signal.collections, 1024), 4096)
    pools, law = pack_source(src, layout)
    return src, layout, pools, law


def test_overlay_replay_equals_the_drawn_overlay():
    """sample_overlay(given=descriptors of a drawn batch): the same rows, events, keys and donors, no cursor move;
    the CRV rows carry occurrence and the receipt donor_start. The default call has neither."""
    import jax.numpy as jnp
    from mixing.device_source import sample_overlay
    from mixing.sampling import STREAMS
    src, layout, pools, law = _fake_pools()
    dev = jax.device_put(pools)
    state = {"first": np.array(True), "cursors": np.zeros(4, np.int64)}
    drawn = jax.jit(lambda s, o, n: sample_overlay(dev, s, jax.random.PRNGKey(19), o, n, layout=layout, law=law))
    batch, receipt, after, errors = jax.device_get(drawn(state, jnp.uint64(0), jnp.int64(3)))
    assert not any(errors.values())
    assert "occurrence" not in batch["collections"]["crv"] and "donor_start" not in receipt
    counts = receipt["multiplicities"]
    initial = np.array([receipt["selections"][name]["initial_cursor"] for name in STREAMS])
    start = (initial[None, :] + np.cumsum(counts, axis=0) - counts) % pools["sizes"][None, 1:]
    given = {"intensity": receipt["intensity"], "counts": counts, "start": start}
    replay = jax.jit(lambda s, o, n, g: sample_overlay(dev, s, jax.random.PRNGKey(5), o, n, layout=layout, law=law,
                                                       given=g))
    again, receipt2, after2, errors2 = jax.device_get(replay(state, jnp.uint64(0), jnp.int64(3), given))
    assert not any(errors2.values())
    for name, collection in batch["collections"].items():
        other = again["collections"][name]
        for field in ("mask", "event"):
            np.testing.assert_array_equal(collection[field], other[field], err_msg=f"{name} {field}")
        for field, values in collection["columns"].items():
            np.testing.assert_array_equal(values, other["columns"][field], err_msg=f"{name}.{field}")
    np.testing.assert_array_equal(batch["collections"]["tracker"]["occurrence"],
                                  again["collections"]["tracker"]["occurrence"])
    crv = again["collections"]["crv"]
    assert np.any(crv["occurrence"][crv["mask"]] == -1)          # the primary's CRV rows are tagged -1
    np.testing.assert_array_equal(batch["keys"], again["keys"])
    np.testing.assert_array_equal(receipt["intensity"], receipt2["intensity"])
    for name in STREAMS:
        np.testing.assert_array_equal(receipt["selections"][name]["donors"], receipt2["selections"][name]["donors"])
    np.testing.assert_array_equal(receipt2["donor_start"][:3], start[:3])
    assert np.all(receipt2["donor_start"][3:] == -1)
    assert bool(after2["first"]) and np.array_equal(after2["cursors"], state["cursors"])
    assert not bool(after["first"])
    # primary=False (the pool build): no primary rows, the donor rows of the same draws
    build = jax.jit(lambda s, o, n: sample_overlay(dev, s, jax.random.PRNGKey(19), o, n, layout=layout, law=law,
                                                   primary=False))
    pool, receipt3, _, _ = jax.device_get(build(state, jnp.uint64(0), jnp.int64(3)))
    trk = pool["collections"]["tracker"]
    assert np.all(trk["occurrence"][trk["mask"]] >= 0)
    slots = receipt["signal_indices"][:3]
    for name, collection in pools["collections"].items():
        primary = int(np.sum(collection["offsets"][slots + 1] - collection["offsets"][slots]))
        assert receipt3["actual_rows"][name] == receipt["actual_rows"][name] - primary, name


def test_deferred_collections_gather_the_same_rows():
    """sample_overlay(defer=...): the deferred collections hold no rows until materialize gathers them, the same rows
    as without defer (keys added to the entry since are kept); the receipt and the flags do not change."""
    import jax.numpy as jnp
    from mixing.device_source import materialize, sample_overlay
    src, layout, pools, law = _fake_pools()
    dev = jax.device_put(pools)
    state = {"first": np.array(True), "cursors": np.zeros(4, np.int64)}
    given = {"intensity": np.array([3, 5, 2, 0]), "counts": np.array([[1, 0, 2, 1], [0, 1, 1, 0], [2, 0, 0, 1],
                                                                        [0, 0, 0, 0]]),
             "start": np.zeros((4, 4), np.int64)}
    deferred = ("gen", "particles", "tracker")

    def run(defer):
        def fn(s, o, n, g):
            batch, receipt, after, errors = sample_overlay(dev, s, jax.random.PRNGKey(5), o, n, layout=layout,
                                                           law=law, given=g, defer=defer)
            if defer:
                assert all(set(batch["collections"][name]) == {"deferred"} for name in defer)
                batch["collections"]["tracker"]["premix"] = jnp.arange(4)
                batch = {**batch, "collections": {name: materialize(c) for name, c in batch["collections"].items()}}
            return batch, receipt, after, errors
        return jax.device_get(jax.jit(fn)(state, jnp.uint64(1), jnp.int64(3), given))
    plain, lazy = run(()), run(deferred)
    np.testing.assert_array_equal(lazy[0]["collections"]["tracker"].pop("premix"), np.arange(4))
    for a, b in zip(jax.tree_util.tree_leaves_with_path(plain), jax.tree_util.tree_leaves_with_path(lazy)):
        assert a[0] == b[0]
        np.testing.assert_array_equal(np.asarray(a[1]), np.asarray(b[1]), err_msg=jax.tree_util.keystr(a[0]))
    assert int(plain[1]["actual_rows"]["particles"]) > 0
    with pytest.raises(ValueError, match="defer"):
        sample_overlay(dev, state, jax.random.PRNGKey(5), jnp.uint64(0), jnp.int64(3), layout=layout, law=law,
                       given=given, defer=("hits",))


def test_premix_defers_unread_collections():
    """The premix hook defers gen and particles, and the tracker rows with the signal library."""
    def hook(caps):
        pool = {"events_per_shift": np.int64(2), "shifts": np.array([0.]), "length": np.float64(1700.),
                "intensity": np.zeros(2, np.int64), "counts": np.zeros((2, 4), np.int64),
                "start": np.zeros((2, 4), np.int64)}
        tracker = crv = SimpleNamespace()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(PM, "prepare_tracker", lambda *a, **k: tracker)
            mp.setattr(PM, "prepare_crv", lambda *a, **k: crv)
            return PM.prepare(None, caps, 2, pool, None, np.zeros(1, np.int64)).backend
    assert hook(PREMIX).defer == ("gen", "particles")
    library = hook(LIBRARY)
    assert library.defer == ("gen", "particles", "tracker") and library.metadata["truth_join"] == "always"
    assert hook({**PREMIX, "truth_join": "touched"}).metadata["truth_join"] == "touched"


def overlay_digest(pools, layout, law):
    """sha256 over every output array of two default sample_overlay calls (a job's first batch, then a partial one
    from its state), by tree path, dtype, shape and bytes."""
    import hashlib
    import jax.numpy as jnp
    from mixing.device_source import sample_overlay
    dev = jax.device_put(pools)
    fn = jax.jit(lambda s, k, o, n: sample_overlay(dev, s, k, o, n, layout=layout, law=law))
    first = jax.device_get(fn({"first": np.array(True), "cursors": np.zeros(4, np.int64)}, jax.random.PRNGKey(1),
                              jnp.uint64(0), jnp.int64(4)))
    second = jax.device_get(fn(first[2], jax.random.PRNGKey(2), jnp.uint64(4), jnp.int64(3)))
    h = hashlib.sha256()
    for path, leaf in sorted((jax.tree_util.keystr(p), np.asarray(v))
                             for p, v in jax.tree_util.tree_leaves_with_path((first, second))):
        h.update(f"{path}|{leaf.dtype}|{leaf.shape}|".encode())
        h.update(np.ascontiguousarray(leaf).tobytes())
    return h.hexdigest()


# overlay_digest of the synthetic pools with the sample_overlay of main before the premix hooks (given, primary),
# per JAX version and device float (MU2EFS_DEVICE_FLOAT)
DEFAULT_OVERLAY_DIGESTS = {("0.11.2", "float64"): "1ebfdf6a5fb13b5daefe99a5f2be87757558116d3eb9b0ed2b7731746d9496ef",
                           ("0.11.2", "float32"): "1ebfdf6a5fb13b5daefe99a5f2be87757558116d3eb9b0ed2b7731746d9496ef"}


def test_default_overlay_matches_main():
    """The premix hooks leave the default overlay as it was: its outputs hash to those of the sample_overlay before
    them (recorded per JAX version; another version skips)."""
    expected = DEFAULT_OVERLAY_DIGESTS.get((jax.__version__, "float32" if FLOAT32 else "float64"))
    if expected is None:
        pytest.skip(f"no recorded default-overlay digest for JAX {jax.__version__}")
    _, layout, pools, law = _fake_pools()
    assert overlay_digest(pools, layout, law) == expected


P_SYNTH, SHIFTS_SYNTH = 5, np.array([0, 1, 0, 1, 0])     # signal frames 0..4: shifts; gcd(3, 5) = gcd(2, 5) = 1


def synthetic_premix_model(args, source, layout):
    """The synthetic integration model with a premix hook over hand-made pool descriptors (backend test only)."""
    from mixing import device_synthetic as fake
    model = fake.model(args, source, layout)
    n = 2 * P_SYNTH
    rng = np.random.default_rng(3)
    sizes = np.array([7, 3, 6, 4])
    model.assets = {**model.assets, "premix": {
        "shift_index": SHIFTS_SYNTH, "intensity": rng.integers(1, 50, n).astype(np.int64),
        "counts": rng.integers(0, 3, (n, 4)).astype(np.int64),
        "start": (rng.integers(0, 1000, (n, 4)) % sizes).astype(np.int64)}}
    model.premix = SimpleNamespace(select=partial(PM.select, batch_events=layout.batch_events,
                                                  events_per_shift=P_SYNTH, shifts=2),
                                   shifts=2, metadata={"approximation": "premixed background pool (test)",
                                                       "events_per_shift": P_SYNTH})
    return model


def _synthetic_args(tmp_path, kernel):
    capacity = tmp_path / "capacity.json"
    capacity.write_text(json.dumps({"max_donors": 16, "rows": dict.fromkeys(("particles", "gen", "tracker", "crv"),
                                                                           1024)}))
    return SimpleNamespace(out=tmp_path / "out", frames_manifest=None, device_platform="cpu", device_kernel=kernel,
                           device_capacities=capacity, synthetic=True, backend="mixing.device_backend:Backend",
                           events=13, batch_events=4, max_selected_rows=4096, chunk=4, warmup_batches=1, seed=17,
                           tracker_seed=19, sampling_seed=23, require_stage=[])


def _receipts(out):
    rows = [json.loads(line) for line in (out / "batches.jsonl").read_text().splitlines()]
    for row in rows:
        folder = out / row["directory"]
        receipt = json.loads((folder / "sampling.json").read_text())
        with np.load(folder / "sampling.npz") as arrays:
            yield row, receipt, {k: arrays[k] for k in arrays.files}


def test_backend_without_premix_keeps_receipt_version_2(tmp_path):
    from mixing import device_backend as device, device_synthetic as fake
    from mixing.stream_benchmark import run
    args = _synthetic_args(tmp_path, "mixing.device_synthetic:model")
    run(args, fake.source, device.Backend)
    for _, receipt, _ in _receipts(args.out):
        assert receipt["version"] == 2
        assert not set(PM.RECEIPT_FIELDS) & set(receipt)


def test_backend_with_premix_replays_the_pool_events(tmp_path):
    """Receipt version 3: each event's pool shift and index follow the per-shift cursors over every batch (warmup
    included) from a start drawn from the sampling key on the first batch; its intensity, multiplicities and donors
    are the pool event's descriptor."""
    from mixing import device_backend as device, device_synthetic as fake
    from mixing.sampling import STREAMS
    from mixing.stream_benchmark import run
    args = _synthetic_args(tmp_path, "test_mixing_device_premix:synthetic_premix_model")
    run(args, fake.source, device.Backend)
    model = synthetic_premix_model(args, fake.source(max_selected_rows=4096), SimpleNamespace(batch_events=4))
    table = model.assets["premix"]
    sizes = np.array([7, 3, 6, 4])
    base = {}
    for row, receipt, arrays in _receipts(args.out):
        assert receipt["version"] == 3
        get = lambda field: arrays[receipt[field]["npz_key"]]      # noqa: E731
        for i in range(row["events"]):
            o = row["ordinal_start"] + i
            s = SHIFTS_SYNTH[o % 5]
            before = sum(SHIFTS_SYNTH[k % 5] == s for k in range(o))
            base.setdefault(s, (int(get("pool_index")[i]) - before) % P_SYNTH)
            local = (base[s] + before) % P_SYNTH
            g = s * P_SYNTH + local
            assert (get("pool_shift")[i], get("pool_index")[i]) == (s, local)
            assert get("intensity")[i] == table["intensity"][g]
            np.testing.assert_array_equal(get("multiplicities")[i], table["counts"][g])
            np.testing.assert_array_equal(get("donor_start")[i], table["start"][g])
            for k, name in enumerate(STREAMS):
                donors = arrays[receipt["selections"][name]["donors"]["npz_key"]][i]
                expected = (table["start"][g, k] + np.arange(table["counts"][g, k])) % sizes[k]
                np.testing.assert_array_equal(donors[:table["counts"][g, k]], expected)
    # another sampling seed starts the shifts' cursors elsewhere (P_SYNTH starts per shift: a repeat of both is rare)
    other = SimpleNamespace(**{**vars(args), "out": tmp_path / "out2", "sampling_seed": 29})
    run(other, fake.source, device.Backend)
    first = lambda out: next(_receipts(out))                            # noqa: E731
    (_, r1, a1), (_, r2, a2) = first(args.out), first(other.out)
    assert not np.array_equal(a1[r1["pool_index"]["npz_key"]], a2[r2["pool_index"]["npz_key"]])


def test_overflow_detail_maps_premix_flags():
    from mixing.device_backend import _overflow_detail
    caps = {"max_donors": 4, "rows": {}, "response": {"crv": {"photons": 100, "digis": 50},
                                                      "premix": {"copy_rows": 10, "crv_copy": {"digis": 5},
                                                                 "crv_compute": {"photons": 7},
                                                                 "compute": {"straws": 8}}}}
    usage = {"response/tracker/premix/copy_rows": 12, "response/crv/premix/crv_copy/digis": 5,
             "response/crv/premix/crv_compute/photons": 9, "response/crv/premix/crv_compute/digis": 60,
             "response/tracker/premix/compute/straws": 8}
    assert _overflow_detail("response/tracker/premix/copy_rows", usage, caps).endswith("(demand >= 12, capacity 10)")
    assert _overflow_detail("response/crv/premix/crv_copy/digis", usage, caps).endswith("(demand >= 5, capacity 5)")
    assert _overflow_detail("response/crv/premix/crv_compute/crv_photons", usage, caps).endswith("capacity 7)")
    assert _overflow_detail("response/crv/premix/crv_compute/crv_digis", usage, caps).endswith("capacity 50)")
    assert _overflow_detail("response/tracker/premix/compute/straws", usage, caps).endswith("capacity 8)")
    # flags of the default path are unchanged
    assert _overflow_detail("response/crv/crv_photons", {"response/crv/photons": 3}, caps) == \
        "response/crv/crv_photons (demand = 3, capacity 100)"


# ---------------------------------------------------------------------------------------------------------------
# tracker: touched straws computed, the rest copied from the pool


def _collection(rows, events, occurrence, capacity=8):
    pad = capacity - len(rows)
    columns = {k: np.r_[np.array([r[k] for r in rows]), np.zeros(pad, np.asarray(rows[0][k]).dtype)] for k in rows[0]}
    return {"columns": columns, "mask": np.arange(capacity) < len(rows),
            "event": np.r_[events, np.zeros(pad, np.int64)].astype(np.int64),
            "occurrence": np.r_[occurrence, np.full(pad, -1)].astype(np.int64)}


def _tracker_pool(c, pool_events, shift=-5., seed=11):
    """A two-event pool from explicit donor steps, made as build does (exact tracker, dead time off, window widened
    by the jitter margin), with its jitter draws."""
    from mixing.device_reuse import jitter_table, widened, without_digital_dead_time
    from mixing.device_tracker import prepare
    rows, ev = [], []
    for e, steps in enumerate(pool_events):
        rows += steps
        ev += [e] * len(steps)
    n = len(pool_events)
    margin = PM.jitter_margin(c)
    model = prepare(without_digital_dead_time(widened(c, margin)), CAPS, n)
    times = {"mc_pbtime": np.full(n, shift), "event_length": np.full(n, 1700. + margin), "event_mask": np.ones(n, bool)}
    key = jax.random.key(seed)
    out, errors = jax.device_get(jax.jit(model.apply)(_collection(rows, ev, [0] * len(rows)), times, model.assets,
                                                      key))
    assert not any(np.any(v) for v in errors.values()), errors
    jitter = np.asarray(jax.device_get(jax.jit(lambda k: jitter_table(k, n))(key)))
    part = {"g0": 0, "n": n, "intensity": np.zeros(n, np.int64), "counts": np.zeros((n, 4), np.int64),
            "start": np.zeros((n, 4), np.int64), "jitter": jitter[:n], "tracker": PM.tracker_part(c, out, n)}
    return PM.assemble([part], shifts=[shift], events_per_shift=n, length=1700., margin=margin,
                       pairs=CAPS["pairs_per_straw"])


def _pool_rows(pool):
    ev = np.repeat(np.arange(len(pool["intensity"])), np.diff(pool["trk_offsets"]))
    return {"ev": ev, **{name: pool["trk_" + name] for name in ("sid", "tdc", "tot", "adc", "pmp")}}


def _run_tracker(model, collection, times, seed=3):
    out, errors, usage = jax.device_get(jax.jit(model.apply_with_usage)(collection, times, model.assets,
                                                                        jax.random.key(seed)))
    m = np.asarray(out["mask"])
    return {name: np.asarray(v)[m] for name, v in out.items() if name != "mask"}, errors, usage


def _frames(c, helpers):
    """Unique straws 520, 1000, 300 and 523 are ordinary straws; 92 (plane 0, straw 92) is a read-all straw."""
    return {"P": helpers._step(c, 520, t=700.), "A": helpers._step(c, 1000, t=650.),
            "B": helpers._step(c, 520, t=900.), "C": helpers._step(c, 300, t=500.),
            "D": helpers._step(c, 523, t=800., eion=.04, ion=1), "R": helpers._step(c, 92, t=500.)}


def _readall(c, us, helpers):
    sid = int(helpers.DG.unique_straw_to_sid(us))
    return (sid & 127) >= c.allStraw and (sid >> 10) in list(c.allPlanes)


TIMES = {"event_length": np.array([1700., 1700.]), "mc_pbtime": np.array([-5., -5.]), "event_mask": np.ones(2, bool)}


def test_empty_primary_gives_the_pool_event(conditions, helpers):
    """No primary step: nothing is digitised per batch and each event's digis are its pool event's (jitter swap off),
    in the tracker's output order."""
    c = conditions
    f = _frames(c, helpers)
    pool = _tracker_pool(c, [[f["A"], f["B"]], [f["C"], f["D"]]])
    model = PM.prepare_tracker(c, PREMIX, 2, pool)
    collection = {**_collection([f["A"], f["B"], f["C"], f["D"]], [0, 0, 1, 1], [1, 2, 3, 4]),
                  "premix": np.array([0, 1])}
    out, errors, usage = _run_tracker(model, collection, TIMES)
    assert not any(np.any(v) for v in errors.values()), errors
    expected = _pool_rows(pool)
    assert len(expected["sid"]) > 0 and usage["premix/touched_straws"] == 0
    assert usage["premix/copy_rows"] == len(expected["sid"])
    for name in ("ev", "sid", "tdc", "tot", "adc", "pmp"):
        np.testing.assert_array_equal(out[name], expected[name], err_msg=name)
    # the second event takes the first pool event instead: its digis, under the second event's index
    swapped, _, _ = _run_tracker(model, {**collection, "premix": np.array([0, 0])}, TIMES)
    first = expected["ev"] == 0
    np.testing.assert_array_equal(swapped["sid"][swapped["ev"] == 1], expected["sid"][first])
    np.testing.assert_array_equal(swapped["tdc"][swapped["ev"] == 1], expected["tdc"][first])


def test_touched_straws_equal_the_exact_tracker(conditions, helpers):
    """Event 0: primary P and pool donor B on one straw (touched: computed over both steps), donor A on another
    (copied from the pool); event 1: donors C and D (copied). The touched straw's digis equal the exact tracker's on
    the same steps with the same key; the copied ones are the pool's."""
    from mixing.device_tracker import prepare
    c = conditions
    f = _frames(c, helpers)
    pool = _tracker_pool(c, [[f["A"], f["B"]], [f["C"], f["D"]]])
    model = PM.prepare_tracker(c, PREMIX, 2, pool)
    collection = {**_collection([f["P"], f["A"], f["B"], f["C"], f["D"]], [0, 0, 0, 1, 1], [-1, 1, 2, 3, 4]),
                  "premix": np.array([0, 1])}
    out, errors, usage = _run_tracker(model, collection, TIMES)
    assert not any(np.any(v) for v in errors.values()), errors
    assert usage["premix/touched_straws"] == 1
    exact, exact_errors, _ = _run_tracker(prepare(c, CAPS, 2), collection, TIMES)
    assert not any(np.any(v) for v in exact_errors.values())
    sid = {us: helpers.DG.unique_straw_to_sid(us) for us in (520, 1000, 300, 523)}
    a, b = (exact["ev"] == 0) & (exact["sid"] == sid[520]), (out["ev"] == 0) & (out["sid"] == sid[520])
    assert a.sum() > 0 and a.sum() == b.sum()
    for name in ("adc", "tdc", "tot", "pmp"):
        np.testing.assert_array_equal(exact[name][a], out[name][b], err_msg=f"touched {name}")
    expected = _pool_rows(pool)
    for ev, us in ((0, 1000), (1, 300), (1, 523)):
        rows = (expected["ev"] == ev) & (expected["sid"] == sid[us])
        got = (out["ev"] == ev) & (out["sid"] == sid[us])
        assert rows.sum() > 0 and rows.sum() == got.sum(), (us, rows.sum(), got.sum())
        for name in ("adc", "tdc", "tot", "pmp"):
            np.testing.assert_array_equal(expected[name][rows], out[name][got], err_msg=f"copied {us} {name}")
    # the pool's digis of B's straw are replaced, not added
    assert ((out["ev"] == 0) & (out["sid"] == sid[520])).sum() == a.sum()
    # output order: event, straw, analog time
    order = np.lexsort((out["t_analog"][:, 0], out["sid"], out["ev"]))
    np.testing.assert_array_equal(order, np.arange(len(order)))


def test_readall_straws_are_computed(conditions, helpers):
    """A pool-donor step on a read-all straw (readall "compute"): the straw is digitised per batch, as the exact
    tracker does with the same key on that step; the event's other straws are copied."""
    from mixing.device_tracker import prepare
    c = conditions
    assert _readall(c, 92, helpers) and not _readall(c, 523, helpers)
    f = _frames(c, helpers)
    pool = _tracker_pool(c, [[f["A"]], [f["R"], f["D"]]])
    model = PM.prepare_tracker(c, PREMIX, 2, pool)
    collection = {**_collection([f["A"], f["R"], f["D"]], [0, 1, 1], [1, 3, 4]), "premix": np.array([0, 1])}
    out, errors, usage = _run_tracker(model, collection, TIMES)
    assert not any(np.any(v) for v in errors.values()), errors
    assert usage["premix/touched_straws"] == 1
    # the exact tracker on the step premix digitises (the others masked, as premix's compute call): the charge draws
    # follow the flat cluster blocks, so donor A of event 0 ahead of R would give R other (equally distributed) draws
    only_r = {**collection, "mask": collection["mask"] & (np.arange(collection["mask"].size) == 1)}
    exact, _, _ = _run_tracker(prepare(c, CAPS, 2), only_r, TIMES)
    expected = _pool_rows(pool)
    for us, reference in ((92, exact), (523, expected), (1000, expected)):
        sid = helpers.DG.unique_straw_to_sid(us)
        a, b = reference["sid"] == sid, out["sid"] == sid
        assert a.sum() > 0 and a.sum() == b.sum(), us
        for name in ("adc", "tdc", "tot", "pmp"):
            np.testing.assert_array_equal(reference[name][a], out[name][b], err_msg=f"{us} {name}")


def test_event_jitter_swap(conditions, helpers):
    """event_jitter: a copied TDC moves by the event's ROC jitter of its panel less the pool event's."""
    from mixing.device_reuse import jitter_table
    c = conditions
    f = _frames(c, helpers)
    pool = _tracker_pool(c, [[f["A"]], [f["C"], f["D"]]])
    model = PM.prepare_tracker(c, {**PREMIX, "event_jitter": True}, 2, pool)
    collection = {**_collection([f["A"], f["C"], f["D"]], [0, 1, 1], [1, 3, 4]), "premix": np.array([0, 1])}
    out, errors, _ = _run_tracker(model, collection, TIMES, seed=3)
    assert not any(np.any(v) for v in errors.values()), errors
    jt = np.asarray(jax.device_get(jax.jit(lambda k: jitter_table(k, 2))(jax.random.key(3))))
    expected = _pool_rows(pool)
    panel = (expected["sid"] >> 10) * 6 + ((expected["sid"] >> 7) & 7)
    moved = (jt[expected["ev"], panel] - pool["jitter"][expected["ev"], panel]) * c.eventWindowMarkerROCJitter
    tdc = expected["tdc"] + np.round(moved / c.TDCLSB).astype(np.int64)[:, None]
    np.testing.assert_array_equal(out["sid"], expected["sid"])
    np.testing.assert_array_equal(out["tdc"], tdc)
    np.testing.assert_array_equal(out["adc"], expected["adc"])


def test_signal_library_capacities():
    caps = PM.PremixCapacities(**PREMIX, signal="library", library_rows=4)
    assert caps.signal == "library" and caps.library_rows == 4
    assert PM.PremixCapacities(**PREMIX).signal == "compute"
    with pytest.raises(ValueError, match="library_rows"):
        PM.PremixCapacities(**PREMIX, signal="library")
    with pytest.raises(ValueError, match="library_rows"):
        PM.PremixCapacities(**PREMIX, library_rows=4)
    with pytest.raises(ValueError, match="signal"):
        PM.PremixCapacities(**PREMIX, signal="lookup", library_rows=4)


LIBRARY = {**PREMIX, "signal": "library", "library_rows": 16}


def _sorted_rows(rows):
    order = np.lexsort((rows["t_analog"][:, 0], rows["sid"], rows["ev"]))
    return {name: np.asarray(value)[order] for name, value in rows.items()}


def test_signal_library_takes_pool_and_library_digis(conditions, helpers):
    """signal "library", no shared straw: each event's digis are its pool event's and its signal frame's library
    digis (jitter swap off), in the tracker's output order; nothing is digitised per batch."""
    c = conditions
    f = _frames(c, helpers)
    pool = _tracker_pool(c, [[f["A"]], [f["C"], f["D"]]])
    library = _tracker_pool(c, [[f["P"]], [f["B"]]], seed=29)
    with pytest.raises(ValueError, match="library"):
        PM.prepare_tracker(c, LIBRARY, 2, pool)
    model = PM.prepare_tracker(c, LIBRARY, 2, pool, library)
    collection = {**_collection([f["P"], f["A"], f["C"], f["D"]], [0, 0, 1, 1], [-1, 1, 3, 4]),
                  "premix": np.array([0, 1]), "signal": np.array([0, 1])}
    out, errors, usage = _run_tracker(model, collection, TIMES)
    assert not any(np.any(v) for v in errors.values()), errors
    p, q = _pool_rows(pool), _pool_rows(library)
    assert usage["premix/copy_rows"] == len(p["sid"]) and usage["premix/library_rows"] == len(q["sid"]) > 0
    p["t_analog"], q["t_analog"] = pool["trk_t_analog"], library["trk_t_analog"]
    expected = _sorted_rows({name: np.concatenate([p[name], q[name]]) for name in p})
    for name in ("ev", "sid", "tdc", "tot", "adc", "pmp"):
        np.testing.assert_array_equal(out[name], expected[name], err_msg=name)
    order = np.lexsort((out["t_analog"][:, 0], out["sid"], out["ev"]))
    np.testing.assert_array_equal(order, np.arange(len(order)))
    # another signal frame: event 0 takes frame 1's library digis
    other, _, _ = _run_tracker(model, {**collection, "signal": np.array([1, 1])}, TIMES)
    ev0 = other["sid"][other["ev"] == 0]
    assert set(ev0) == set(p["sid"][p["ev"] == 0]) | set(q["sid"][q["ev"] == 1])


def test_signal_library_reads_no_tracker_rows(conditions, helpers):
    """With the signal library the tracker rows reach the tracker deferred (only their shapes are read): the same
    digis as from the rows."""
    c = conditions
    f = _frames(c, helpers)
    pool = _tracker_pool(c, [[f["A"]], [f["C"], f["D"]]])
    library = _tracker_pool(c, [[f["P"]], [f["B"]]], seed=29)
    model = PM.prepare_tracker(c, LIBRARY, 2, pool, library)
    rows = _collection([f["P"], f["A"], f["C"], f["D"]], [0, 0, 1, 1], [-1, 1, 3, 4])
    tags = {"premix": np.array([0, 1]), "signal": np.array([0, 1])}
    plain, _, _ = _run_tracker(model, {**rows, **tags}, TIMES)

    def run(rows, tags, times, assets, key):
        return model.apply_with_usage({"deferred": lambda: rows, **tags}, times, assets, key)
    out, errors, _ = jax.device_get(jax.jit(run)(rows, tags, TIMES, model.assets, jax.random.key(3)))
    assert not any(np.any(v) for v in errors.values())
    m = np.asarray(out["mask"])
    for name, value in plain.items():
        np.testing.assert_array_equal(np.asarray(out[name])[m], value, err_msg=name)


def test_signal_library_dead_time_over_the_union(conditions, helpers):
    """A straw with a library digi and a pool digi: the digital dead time runs over both in time order (the earlier
    digi blocks a later one inside the dead time), as for two digis of one source."""
    c = conditions
    f = _frames(c, helpers)
    pool = _tracker_pool(c, [[f["B"]], [f["C"]]])
    library = _tracker_pool(c, [[f["P"]], [f["A"]]], seed=29)
    model = PM.prepare_tracker(c, LIBRARY, 2, pool, library)
    collection = {**_collection([f["P"], f["B"], f["A"], f["C"]], [0, 0, 1, 1], [-1, 1, -1, 3]),
                  "premix": np.array([0, 1]), "signal": np.array([0, 1])}
    out, errors, _ = _run_tracker(model, collection, TIMES)
    assert not any(np.any(v) for v in errors.values()), errors
    sid = helpers.DG.unique_straw_to_sid(520)
    clocks = sorted([(float(t), "pool") for t, s, e in zip(pool["trk_dtime"], pool["trk_sid"], _pool_rows(pool)["ev"])
                     if s == sid and e == 0] +
                    [(float(t), "library") for t, s, e in zip(library["trk_dtime"], library["trk_sid"],
                                                              _pool_rows(library)["ev"]) if s == sid and e == 0])
    assert {source for _, source in clocks} == {"pool", "library"}
    kept, ready = 0, -9e9
    for t, _ in clocks:
        if t >= ready:
            kept, ready = kept + 1, t + c.deadTimeDigital
    assert ((out["ev"] == 0) & (out["sid"] == sid)).sum() == kept


def test_copy_capacity_overflow_is_flagged(conditions, helpers):
    c = conditions
    f = _frames(c, helpers)
    pool = _tracker_pool(c, [[f["A"], f["B"]], [f["C"], f["D"]]])
    model = PM.prepare_tracker(c, {**PREMIX, "copy_rows": 1}, 2, pool)
    collection = {**_collection([f["A"], f["B"], f["C"], f["D"]], [0, 0, 1, 1], [1, 2, 3, 4]),
                  "premix": np.array([0, 1])}
    _, errors, usage = _run_tracker(model, collection, TIMES)
    assert errors["premix/copy_rows"] and usage["premix/copy_rows"] > 1


# ---------------------------------------------------------------------------------------------------------------
# CRV: touched FEBs recomputed, the rest copied from the pool


def _empty_tracker_part():
    return {"ev": np.zeros(0, np.int64), "sid": np.zeros(0, np.int64), "tdc": np.zeros((0, 2), np.int64),
            "tot": np.zeros((0, 2), np.int64), "adc": np.zeros((0, 15), np.int16), "pmp": np.zeros(0),
            "t_analog": np.zeros((0, 2)), "dtime": np.zeros(0)}


def _crv_pool(model, collection, timing, key):
    n = timing["event_mask"].size
    tables, errors = jax.device_get(jax.jit(model.apply)(collection, {**timing, "reco_pbtime": np.zeros(n)},
                                                         model.assets, key))
    assert not any(np.any(v) for v in errors.values()), errors
    part = {"g0": 0, "n": n, "intensity": np.zeros(n, np.int64), "counts": np.zeros((n, 4), np.int64),
            "start": np.zeros((n, 4), np.int64), "jitter": np.zeros((n, 216)), "tracker": _empty_tracker_part(),
            "crv": PM.crv_part(tables, n)}
    return PM.assemble([part], shifts=[0.], events_per_shift=n, length=1700., margin=0., pairs=1)


def _valid(table, names=None):
    m = np.asarray(table["mask"])
    return {name: np.asarray(v)[m] for name, v in table.items() if name != "mask" and (names is None or name in names)}


def _crv_run(model, collection, timing, key):
    tables, errors, usage = jax.device_get(jax.jit(model.apply_with_usage)(collection, timing, model.assets, key))
    assert not any(np.any(v) for v in errors.values()), errors
    return tables, usage


def _hit(**changes):
    return crv_capacity(thermal_counters="hit", **changes)


def test_crv_all_febs_touched_equals_the_exact_adapter(setup):
    """One FEB for every channel and a primary step: the whole event is recomputed with the batch key, so with
    crv_compute empty the digis, pulses and clusters are the exact adapter's."""
    full = crv_adapter(setup, capacities=_hit())
    collection, timing = crv_inputs()
    donors = {**collection, "mask": collection["mask"] & (np.arange(4) > 0)}
    pool = _crv_pool(full, donors, timing, jax.random.key(7))
    model = PM.prepare_crv(full, PREMIX, 2, pool)
    tagged = {**collection, "occurrence": np.array([-1, 1, 2, 3]), "premix": np.array([0, 1])}
    tables, _ = _crv_run(model, tagged, timing, jax.random.key(19))
    exact, errors, _ = jax.device_get(jax.jit(full.apply_with_usage)(collection, timing, full.assets,
                                                                     jax.random.key(19)))
    assert not any(np.any(v) for v in errors.values())
    assert np.asarray(exact["digis"]["mask"]).sum() > 0 and np.asarray(exact["clusters"]["mask"]).sum() > 0
    for name in ("digis", "pulses", "clusters"):
        a, b = _valid(exact[name]), _valid(tables[name])
        assert set(a) == set(b), name
        for field in a:
            np.testing.assert_array_equal(a[field], b[field], err_msg=f"{name}.{field}")


def test_crv_untouched_febs_copied_touched_recomputed(setup):
    """One FEB per counter: the primary's counter (bar 0) is recomputed over its steps with the batch key; the other
    counters take the pool event's digis, and its pulses with the event's reco_pbtime."""
    cond = replace(setup[1], feb=np.arange(16) // 4)
    full = crv_adapter(setup, capacities=_hit(), cond=cond)
    assert full.nfeb == 4
    collection, timing = crv_inputs()
    donors = {**collection, "mask": collection["mask"] & (np.arange(4) > 0)}
    pool = _crv_pool(full, donors, timing, jax.random.key(7))
    model = PM.prepare_crv(full, PREMIX, 2, pool)
    tagged = {**collection, "occurrence": np.array([-1, 1, 2, 3]), "premix": np.array([0, 1])}
    tables, usage = _crv_run(model, tagged, timing, jax.random.key(19))
    digis, pulses = _valid(tables["digis"]), _valid(tables["pulses"])
    pool_digis = {name: pool["crv_digi_" + name] for name in PM.DIGI_FIELDS}
    assert len(pool_digis["bar"]) > 0 and set(np.unique(pool_digis["bar"])) <= {1, 2, 3}
    assert usage["premix/crv_copy/digis"] == len(pool_digis["bar"])
    copied = digis["bar"] > 0
    for name in PM.DIGI_FIELDS:
        np.testing.assert_array_equal(digis[name][copied], pool_digis[name], err_msg=name)
    primary_only = {**collection, "mask": collection["mask"] & (np.arange(4) == 0)}
    alone, _ = jax.device_get(jax.jit(full.apply)(primary_only, timing, full.assets, jax.random.key(19)))
    expected = _valid(alone["digis"])
    assert len(expected["bar"]) > 0 and np.all(expected["bar"] == 0)
    for name in PM.DIGI_FIELDS:
        np.testing.assert_array_equal(digis[name][~copied], expected[name], err_msg=f"recomputed {name}")
    pool_pulses = {name: pool["crv_pulse_" + name] for name in PM.PULSE_FIELDS}
    moved = pulses["bar"] > 0
    np.testing.assert_array_equal(pulses["seq"][moved], pool_pulses["seq"])
    np.testing.assert_array_equal(pulses["pe"][moved], pool_pulses["pe"])
    np.testing.assert_allclose(pulses["time"][moved], pool_pulses["time"] - timing["reco_pbtime"][0],
                               atol=1e-3 if FLOAT32 else 1e-9)
    # idx: the rank of each pulse in its event, in (counter, SiPM) order
    np.testing.assert_array_equal(pulses["idx"], np.arange(len(pulses["idx"])))
    np.testing.assert_array_equal(np.diff(pulses["bar"] * 4 + pulses["sipm"]) >= 0, True)


def test_crv_empty_primary_gives_the_pool_event(setup):
    """No primary step: the digis are the pool event's; pulses and coincidences equal the exact adapter's on the same
    steps and key at the event's reco_pbtime, to rounding (the pool's pulse times carry reco_pbtime 0)."""
    full = crv_adapter(setup, capacities=_hit())
    collection, timing = crv_inputs()
    pool = _crv_pool(full, collection, timing, jax.random.key(7))
    model = PM.prepare_crv(full, PREMIX, 2, pool)
    tagged = {**collection, "occurrence": np.array([0, 1, 2, 3]), "premix": np.array([0, 1])}
    tables, usage = _crv_run(model, tagged, timing, jax.random.key(23))
    assert usage["premix/crv_copy/digis"] == len(pool["crv_digi_bar"]) > 0
    exact, _ = jax.device_get(jax.jit(full.apply)(collection, timing, full.assets, jax.random.key(7)))
    a, b = _valid(exact["digis"]), _valid(tables["digis"])
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    tol = dict(atol=1e-3, rtol=1e-6) if FLOAT32 else dict(atol=1e-9, rtol=1e-12)
    for name in ("pulses", "clusters"):
        a, b = _valid(exact[name]), _valid(tables[name])
        assert set(a) == set(b) and len(a["ev"]) == len(b["ev"]) > 0, name
        for field in a:
            if np.asarray(a[field]).dtype.kind == "f":
                np.testing.assert_allclose(a[field], b[field], err_msg=f"{name}.{field}", **tol)
            else:
                np.testing.assert_array_equal(a[field], b[field], err_msg=f"{name}.{field}")


def test_crv_pool_reflected_column_must_match(setup):
    full = crv_adapter(setup, capacities=_hit())
    collection, timing = crv_inputs()
    pool = _crv_pool(full, collection, timing, jax.random.key(7))
    pool["crv_pulse_reflected"] = np.zeros(len(pool["crv_pulse_bar"]), bool)
    if not getattr(full.fcfg, "ignore_reflected_pulses", False):
        with pytest.raises(ValueError, match="reflected"):
            PM.prepare_crv(full, PREMIX, 2, pool)


def _assert_tables_close(a, b, names=("digis", "pulses", "clusters")):
    tol = dict(atol=1e-3, rtol=1e-6) if FLOAT32 else dict(atol=1e-9, rtol=1e-12)
    for name in names:
        x, y = _valid(a[name]), _valid(b[name])
        assert set(x) == set(y) and len(x["ev"]) == len(y["ev"]), name
        for field in x:
            if np.asarray(x[field]).dtype.kind == "f":
                np.testing.assert_allclose(x[field], y[field], err_msg=f"{name}.{field}", **tol)
            else:
                np.testing.assert_array_equal(x[field], y[field], err_msg=f"{name}.{field}")


def test_crv_copied_coincidences_equal_the_recomputed(setup):
    """coincidences "copy_if_untouched", no primary step: each event's clusters are its pool event's, with the event's
    reco_pbtime, equal to the finder over the merged pulses to rounding, in the same row order."""
    full = crv_adapter(setup, capacities=_hit())
    collection, timing = crv_inputs()
    pool = _crv_pool(full, collection, timing, jax.random.key(7))
    assert pool["crv_cluster_offsets"][-1] > 0
    tagged = {**collection, "occurrence": np.array([0, 1, 2, 3]), "premix": np.array([0, 1])}
    recomputed, _ = _crv_run(PM.prepare_crv(full, PREMIX, 2, pool), tagged, timing, jax.random.key(23))
    model = PM.prepare_crv(full, {**PREMIX, "coincidences": "copy_if_untouched"}, 2, pool)
    copied, usage = _crv_run(model, tagged, timing, jax.random.key(23))
    assert usage["premix/crv_copy/clusters"] == pool["crv_cluster_offsets"][-1]
    assert np.asarray(copied["clusters"]["mask"]).sum() > 0
    _assert_tables_close(recomputed, copied)


def test_crv_copied_coincidences_recomputed_when_a_feb_is_touched(setup):
    """A primary step: the batch takes the finder, as "recompute" does (the same outputs, bit for bit)."""
    full = crv_adapter(setup, capacities=_hit())
    collection, timing = crv_inputs()
    donors = {**collection, "mask": collection["mask"] & (np.arange(4) > 0)}
    pool = _crv_pool(full, donors, timing, jax.random.key(7))
    tagged = {**collection, "occurrence": np.array([-1, 1, 2, 3]), "premix": np.array([0, 1])}
    a, _ = _crv_run(PM.prepare_crv(full, PREMIX, 2, pool), tagged, timing, jax.random.key(19))
    model = PM.prepare_crv(full, {**PREMIX, "coincidences": "copy_if_untouched"}, 2, pool)
    b, usage = _crv_run(model, tagged, timing, jax.random.key(19))
    assert usage["premix/crv_copy/clusters"] == 0 and np.asarray(a["clusters"]["mask"]).sum() > 0
    for name in ("digis", "pulses", "clusters"):
        x, y = _valid(a[name]), _valid(b[name])
        for field in x:
            np.testing.assert_array_equal(x[field], y[field], err_msg=f"{name}.{field}")


def test_crv_copied_coincidences_need_a_pool_with_them(setup):
    full = crv_adapter(setup, capacities=_hit())
    collection, timing = crv_inputs()
    pool = _crv_pool(full, collection, timing, jax.random.key(7))
    old = {name: value for name, value in pool.items() if not name.startswith("crv_cluster_")}
    PM.prepare_crv(full, PREMIX, 2, old)
    with pytest.raises(ValueError, match="rebuild"):
        PM.prepare_crv(full, {**PREMIX, "coincidences": "copy_if_untouched"}, 2, old)


PDGS = np.array([13, -13, 11, 2212])


def _with_particles(collection):
    """The CRV steps without their PDG column, with particle pointers `sp`, and the batch's particles (one per step,
    each its own PDG, PDGS in turn, so a join that takes another particle's row shows): the inputs of the truth join
    (device_physics._crv_pdg)."""
    n = len(collection["mask"])
    columns = {name: value for name, value in collection["columns"].items() if name != "pdg"}
    crv = {**collection, "columns": {**columns, "sp": np.arange(n, dtype=np.int64)}}
    particles = {"columns": {"key": np.arange(n, dtype=np.int64), "pdg": np.resize(PDGS, n).astype(np.int64)},
                 "mask": np.ones(n, bool), "event": np.asarray(collection["event"], np.int64)}
    return crv, particles


@pytest.mark.parametrize("touched", [True, False])
def test_crv_truth_join_touched_equals_always(setup, touched):
    """truth_join "touched": the join inside the recompute gives the tables of the join before the adapter, bit for
    bit, in a batch with a touched FEB and in one without; its flag is returned as truth_pdg (set by a step with no
    particle where the recompute runs; not checked where nothing reads the PDG)."""
    from mixing.device_physics import _crv_pdg
    full = crv_adapter(setup, capacities=_hit())
    collection, timing = crv_inputs()
    donors = {**collection, "mask": collection["mask"] & (np.arange(4) > 0)}
    pool = _crv_pool(full, donors, timing, jax.random.key(7))
    occurrence = np.array([-1, 1, 2, 3]) if touched else np.array([0, 1, 2, 3])
    crv, particles = _with_particles({**collection, "occurrence": occurrence, "premix": np.array([0, 1])})
    join = jax.jit(lambda c, q: _crv_pdg({"crv": c, "particles": q}))
    joined, error = jax.device_get(join(crv, particles))
    assert not error and np.array_equal(joined["columns"]["pdg"], np.resize(PDGS, len(crv["mask"])))
    caps = {**PREMIX, "coincidences": "copy_if_untouched"}
    always = PM.prepare_crv(full, caps, 2, pool)
    late = PM.prepare_crv(full, {**caps, "truth_join": "touched"}, 2, pool)
    assert late.joins_truth and not always.joins_truth
    key = jax.random.key(19)
    a, ea, ua = jax.device_get(jax.jit(always.apply_with_usage)(joined, timing, always.assets, key))
    def late_run(steps, particles, timing, assets, key):    # the particles deferred, as the premix replay hands them
        return late.apply_with_usage({**steps, "particles": {"deferred": lambda: particles}}, timing, assets, key)
    run = jax.jit(late_run)
    b, eb, ub = jax.device_get(run(crv, particles, timing, late.assets, key))
    assert not any(np.any(v) for v in ea.values()) and not any(np.any(v) for v in eb.values()), (ea, eb)
    assert set(eb) == set(ea) | {"truth_pdg"} and set(ub) == set(ua)
    assert np.asarray(a["digis"]["mask"]).sum() > 0
    for name in ("digis", "pulses", "clusters"):
        assert set(a[name]) == set(b[name]), name
        for field in a[name]:
            np.testing.assert_array_equal(a[name][field], b[name][field], err_msg=f"{name}.{field}")
    lost = {**particles, "mask": particles["mask"] & (np.arange(4) != 1)}     # step 1's particle missing
    assert bool(jax.device_get(join(crv, lost))[1])
    _, eb, _ = jax.device_get(run(crv, lost, timing, late.assets, key))
    assert bool(eb["truth_pdg"]) == touched


def test_combine_takes_the_truth_flag_from_a_late_join():
    """device_physics.combine with a CRV adapter that joins the truth itself (`joins_truth`): no join before it, the
    batch's particles handed over as they are (a deferred entry stays deferred), its truth_pdg flag the batch's."""
    import jax.numpy as jnp
    from mixing.device_physics import combine
    seen = {}

    def tracker_apply(collection, timing, assets, key):
        rows = {"ev": jnp.zeros(2, jnp.int64), "mask": jnp.zeros(2, bool), "sid": jnp.zeros(2, jnp.int64),
                "pmp": jnp.zeros(2), "adc": jnp.zeros((2, 15), jnp.int64), "tdc": jnp.zeros((2, 2), jnp.int64),
                "tot": jnp.zeros((2, 2), jnp.int64)}
        return rows, {}, {}

    def crv_apply(collection, timing, assets, key):
        seen["particles"] = collection["particles"]
        return {"digis": {"mask": jnp.zeros(1, bool)}}, {"truth_pdg": jnp.array(True), "x": jnp.array(False)}, {}
    tracker = SimpleNamespace(apply_with_usage=tracker_apply, assets={}, metadata={})
    crv = SimpleNamespace(apply_with_usage=crv_apply, assets={}, metadata={}, joins_truth=True)
    model = combine(tracker, crv, {name: np.zeros(2) for name in ("mc_pbtime", "reco_pbtime", "event_length")})
    deferred = {"deferred": lambda: pytest.fail("the particles were gathered")}
    batch = {"signal_indices": jnp.arange(2), "event_mask": jnp.ones(2, bool),
             "collections": {"tracker": {}, "crv": {"mask": jnp.ones(1, bool)}, "particles": deferred}}
    _, errors = model.apply(batch, {"timing": model.assets["timing"], "tracker": {}, "crv": {}}, None, None)
    assert seen["particles"] is deferred
    assert bool(errors["truth_pdg"]) and "crv/truth_pdg" not in errors and not bool(errors["crv/x"])


# ---------------------------------------------------------------------------------------------------------------
# saved pool


def _pool_dict(shifts=(-9., -2.), P=5):
    rng = np.random.default_rng(1)
    n = len(shifts) * P
    rows = rng.integers(0, 4, n)
    offsets = np.r_[0, np.cumsum(rows)]
    m = int(offsets[-1])
    return {"shifts": np.asarray(shifts, np.float64), "events_per_shift": np.int64(P), "length": np.float64(1700.),
            "margin": np.float64(8.), "pairs": np.int64(8), "reco_pbtime": np.float64(0.),
            "intensity": rng.integers(1, 50, n), "counts": rng.integers(0, 4, (n, 4)),
            "start": rng.integers(0, 100, (n, 4)), "jitter": rng.normal(size=(n, 216)), "trk_offsets": offsets,
            "trk_sid": rng.integers(0, 36000, m), "trk_tdc": rng.integers(0, 2000, (m, 2)),
            "trk_tot": rng.integers(0, 16, (m, 2)), "trk_adc": rng.integers(0, 1000, (m, 15)).astype(np.int16),
            "trk_pmp": rng.integers(0, 10, m), "trk_t_analog": rng.normal(size=(m, 2)), "trk_dtime": rng.normal(size=m),
            "crv_digi_offsets": np.zeros(n + 1, np.int64), "crv_digi_bar": np.zeros(0, np.int64),
            "crv_pulse_offsets": np.zeros(n + 1, np.int64), "crv_pulse_time": np.zeros(0)}


KEY = {"version": PT.VERSION, "premix_seed": 3, "tracker_float": "float64", "crv_float": "float64",
       "pools": "a" * 64, "conditions": "b" * 64, "crv": "c" * 64, "setup": "d" * 64}


def test_saved_pool_round_trip(tmp_path):
    pool = _pool_dict()
    path = tmp_path / "pool.npz"
    PT.save(path, pool, KEY)
    loaded = PT.load(path, KEY, shifts=[-9., -2.], counts=[3, 2], length=1700., batch_events=4)
    assert set(loaded) == set(pool)
    for name, value in pool.items():
        np.testing.assert_array_equal(np.asarray(loaded[name]), np.asarray(value), err_msg=name)
        assert np.asarray(loaded[name]).dtype == np.asarray(value).dtype, name
    assert int(loaded["events_per_shift"]) == 5 and float(loaded["length"]) == 1700.
    # a job with a subset of the shifts, or an extra shift with no signal events, loads it
    PT.load(path, KEY, shifts=[-2., -4.], counts=[3, 0], length=1690., batch_events=5)


def test_saved_pool_refuses_another_job(tmp_path):
    path = tmp_path / "pool.npz"
    PT.save(path, _pool_dict(), KEY)
    for name, value in (("premix_seed", 4), ("pools", "e" * 64), ("crv", "f" * 64), ("version", 0),
                        ("tracker_float", "float32"), ("crv_float", "float32"), ("setup", "0" * 64)):
        with pytest.raises(ValueError, match=name):
            PT.load(path, {**KEY, name: value})
    with pytest.raises(ValueError, match="no pool at shifts"):
        PT.load(path, KEY, shifts=[-9., -7.], counts=[1, 1])
    with pytest.raises(ValueError, match="events up to"):
        PT.load(path, KEY, length=1710.)
    with pytest.raises(ValueError, match="shares a factor"):
        PT.load(path, KEY, shifts=[-9., -2.], counts=[10, 3])
    with pytest.raises(ValueError, match="batch size"):
        PT.load(path, KEY, batch_events=8)


def _library_dict(frames=3):
    rng = np.random.default_rng(2)
    offsets = np.r_[0, np.cumsum(rng.integers(0, 3, frames))]
    m = int(offsets[-1])
    return {"trk_offsets": offsets, "jitter": rng.normal(size=(frames, 216)), "trk_sid": rng.integers(0, 36000, m),
            "trk_tdc": rng.integers(0, 2000, (m, 2)), "trk_tot": rng.integers(0, 16, (m, 2)),
            "trk_adc": rng.integers(0, 1000, (m, 15)).astype(np.int16), "trk_pmp": rng.integers(0, 10, m),
            "trk_t_analog": rng.normal(size=(m, 2)), "trk_dtime": rng.normal(size=m)}


def test_saved_signal_library_round_trip(tmp_path, monkeypatch):
    """obtain_library: built and saved on the first call, loaded (the same arrays, no build) on the next; a key
    difference, or a library for another number of signal frames, is refused."""
    built = []
    library = _library_dict()
    monkeypatch.setattr(PM, "build_library", lambda *a, **k: built.append(a) or library)
    key = {"version": PT.LIBRARY_VERSION, "premix_seed": 3}
    monkeypatch.setattr(PT, "library_key", lambda *a: dict(key))
    data = {"sizes": np.array([3, 1, 1, 1, 1])}
    path = tmp_path / "library.npz"
    first = PT.obtain_library(path, None, {}, data, None, None, {}, 3)
    assert first is library and len(built) == 1 and path.exists()
    again = PT.obtain_library(path, None, {}, data, None, None, {}, 3)
    assert len(built) == 1 and set(again) == set(library)
    for name, value in library.items():
        np.testing.assert_array_equal(again[name], value, err_msg=name)
        assert again[name].dtype == value.dtype, name
    with pytest.raises(ValueError, match="one entry per signal frame"):
        PT.obtain_library(path, None, {}, {"sizes": np.array([4, 1, 1, 1, 1])}, None, None, {}, 3)
    key["premix_seed"] = 4
    with pytest.raises(ValueError, match="premix_seed"):
        PT.obtain_library(path, None, {}, data, None, None, {}, 4)
    assert PT.obtain_library(None, None, {}, data, None, None, {}, 3) is library and len(built) == 2


def test_saved_library_refusals_and_build_info(tmp_path, monkeypatch):
    """A library with a missing array, offsets that do not cover its digis, or arrays of another length is refused; so
    is a file that is not a saved npz or has no key. A file built on another JAX backend loads with a warning."""
    key = {"version": PT.LIBRARY_VERSION, "premix_seed": 3}
    monkeypatch.setattr(PT, "library_key", lambda *a: dict(key))
    monkeypatch.setattr(PM, "build_library", lambda *a, **k: pytest.fail("a saved library must not be rebuilt"))
    data = {"sizes": np.array([3, 1, 1, 1, 1])}
    library = _library_dict()
    path = tmp_path / "library.npz"
    for broken, match in (({k: v for k, v in library.items() if k != "trk_pmp"}, "lacks"),
                          ({**library, "trk_offsets": library["trk_offsets"] + 1}, "offsets"),
                          ({**library, "trk_tdc": library["trk_tdc"][:-1]}, "another length"),
                          ({**library, "jitter": library["jitter"][:-1]}, "another length")):
        PT.save(path, broken, key)
        with pytest.raises(ValueError, match=match):
            PT.obtain_library(path, None, {}, data, None, None, {}, 3)
    path.write_bytes(b"not a zip file")
    with pytest.raises(ValueError, match="cannot be read"):
        PT.obtain_library(path, None, {}, data, None, None, {}, 3)
    np.savez(path, **library)
    with pytest.raises(ValueError, match="no key"):
        PT.obtain_library(path, None, {}, data, None, None, {}, 3)
    assert not list(tmp_path.glob("*.tmp*"))                  # the temporary files were renamed into place
    PT.save(path, library, key)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                        # the same backend and versions: no warning
        PT.obtain_library(path, None, {}, data, None, None, {}, 3)
    real = PT.build_info()
    assert "backend" in real
    monkeypatch.setattr(PT, "build_info", lambda: {**real, "backend": "elsewhere"})
    with pytest.warns(UserWarning, match="built with backend"):
        PT.obtain_library(path, None, {}, data, None, None, {}, 3)


def test_invalid_pdg_rows():
    """The pools' particle rows whose PDG the truth join flags: what decides whether truth_join "touched" is kept."""
    def rows(pdg):
        return PM.invalid_pdg_rows({"collections": {"particles": {"columns": {"pdg": np.asarray(pdg)}}}})
    assert rows([13, -13, 0]) == 0 and rows(np.array([13., 11.])) == 0
    assert rows([13., np.nan, 2.5, np.inf, 2.**63]) == 4
    assert rows(np.array([1, 2**63], np.uint64)) == 1
    assert PM.invalid_pdg_rows({"collections": {}}) == 0


def test_signal_library_key_covers_what_the_build_reads(conditions):
    """library_key changes with the seed, a signal-pool row, the signal timing, the tracker capacities and the batch
    size; not with a donor-pool row."""
    from mixing.device_source import Layout
    data = {"ids": np.arange(6, dtype=np.uint64), "starts": np.array([0, 2, 3, 4, 5]),
            "sizes": np.array([2, 1, 1, 1, 1]),
            "collections": {"tracker": {"offsets": np.arange(7), "columns": {"t": np.arange(7, dtype=np.float64)}}}}
    layout = Layout(2, 4, {"tracker": 8}, 64)
    timing = {"mc_pbtime": np.array([-5., -5.]), "event_length": np.array([1700., 1700.])}
    base = PT.library_key(conditions, {"tracker": CAPS}, data, layout, timing, 3)

    def row(index):
        columns = {"t": data["collections"]["tracker"]["columns"]["t"].copy()}
        columns["t"][index] += 1
        return {**data, "collections": {"tracker": {"offsets": np.arange(7), "columns": columns}}}
    assert PT.library_key(conditions, {"tracker": CAPS}, row(4), layout, timing, 3) == base   # a donor row
    for other in (PT.library_key(conditions, {"tracker": CAPS}, data, layout, timing, 4),
                  PT.library_key(conditions, {"tracker": CAPS}, row(1), layout, timing, 3),
                  PT.library_key(conditions, {"tracker": CAPS}, data, layout,
                                 {**timing, "mc_pbtime": np.array([-5., -4.])}, 3),
                  PT.library_key(conditions, {"tracker": {**CAPS, "straws": 9}}, data, layout, timing, 3),
                  PT.library_key(conditions, {"tracker": CAPS}, data, Layout(1, 4, {"tracker": 8}, 64), timing, 3)):
        assert other != base
    from trkfastsim.digi import digi_jax       # an opt-in electronics level is keyed; the exact electronics add nothing
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(digi_jax, "electronics_key", lambda *a: ())
        assert PT.library_key(conditions, {"tracker": CAPS}, data, layout, timing, 3) == base
        mp.setattr(digi_jax, "electronics_key", lambda *a: (("volt_window", 8),))
        assert PT.library_key(conditions, {"tracker": CAPS}, data, layout, timing, 3) != base


def test_pools_digest_covers_the_donor_pools_only():
    ids = np.arange(6, dtype=np.uint64)
    data = {"ids": ids, "starts": np.array([0, 2, 3, 4, 5]), "sizes": np.array([2, 1, 1, 1, 1]),
            "collections": {"tracker": {"offsets": np.arange(7), "columns": {"t": np.arange(7, dtype=np.float64)}},
                            "crv": {"offsets": np.arange(7), "columns": {"bar": np.arange(7)}}}}
    base = PT.pools_digest(data)

    def changed(collection, row):
        other = {**data, "collections": {name: {"offsets": c["offsets"], "columns": {k: v.copy() for k, v in
                                                                                    c["columns"].items()}}
                                         for name, c in data["collections"].items()}}
        column = next(iter(other["collections"][collection]["columns"]))
        other["collections"][collection]["columns"][column][row] += 1
        return PT.pools_digest(other)
    assert changed("tracker", 0) == base         # a signal-pool row
    assert changed("tracker", 3) != base         # a donor row
    assert changed("crv", 5) != base


def test_crv_digest_covers_every_adapter_option(setup):
    """The CRV part of the saved pool's key covers every field of the adapter (an option added later included), by
    value rather than by repr."""
    full = crv_adapter(setup, capacities=_hit())
    base = PT.crv_digest(full)
    assert PT.crv_digest(replace(full)) == base
    assert PT.crv_digest(replace(full, pulse_model="closed_form")) != base
    assert PT.crv_digest(replace(full, thermal_mode="all")) != base
    assert PT.crv_digest(replace(full, capacities={**full.capacities, "digis": full.capacities["digis"] + 1})) != base


# ---------------------------------------------------------------------------------------------------------------
# census (default path, host only)


def test_census_counts_primary_straws_and_touched_febs():
    sid = np.array([5, 5, 7, (1 << 10) | 95, 3, 95, 95])           # rows of frames 0,0,0,1 | donors 2,3,3
    data = {"starts": np.array([0, 2, 3, 3, 3]), "sizes": np.array([2, 1, 0, 0, 0]), "ids": np.arange(3),
            "collections": {"tracker": {"offsets": np.array([0, 3, 4, 7]), "columns": {"sid": sid}},
                            "crv": {"offsets": np.array([0, 2, 2, 3]), "columns": {"bar": np.array([0, 1, 2])}}}}
    c = SimpleNamespace(allPlanes=[0, 1], allStraw=90)
    feb_index = np.array([0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 2, 2])     # bars 0-2, four channels each
    result = PM.census(data, feb_index, c, donor_pools=(1,))
    np.testing.assert_array_equal(result["primary_straws"], [2, 1])
    np.testing.assert_array_equal(result["primary_readall_straws"], [0, 1])
    np.testing.assert_array_equal(result["touched_febs"], [2, 0])
    np.testing.assert_array_equal(result["donor_readall_straws"], [1])
    summary = PM.summarize(result)
    assert summary["primary_straws"]["q1.0"] == 2.0


# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(FLOAT32, reason="already the float32 run")
def test_float32_premix_in_subprocess(request):
    """This file again in a process whose tracker and CRV device floats are float32."""
    import subprocess
    here = Path(__file__).resolve().parent
    env = {**os.environ, "TRKFASTSIM_DEVICE_FLOAT": "core", "MU2EFS_DEVICE_FLOAT": "float32", "JAX_ENABLE_X64": "1"}
    runslow = ["--runslow"] if request.config.getoption("--runslow", False) else []
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *runslow,
                             str(Path(__file__).resolve())], env=env, cwd=here.parent, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-3000:]
    assert " passed" in result.stdout or " skipped" in result.stdout
