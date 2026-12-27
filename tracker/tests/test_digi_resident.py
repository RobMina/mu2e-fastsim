"""digi_resident: the device-resident packing gives exactly digi_jax's digis for the same steps and key, in the tracker
device float of the process (float64 default; float32 in a subprocess below)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from trkfastsim import devfloat as df  # noqa: E402
from trkfastsim.digi import digi_jax as DJ, digi_resident as DR  # noqa: E402
from trkfastsim.digi import digicond as DC  # noqa: E402
from test_digi import cond, _step, _steps  # noqa: E402,F401



def _random_steps(c, rng, nev=6, per_event=40, nstraws=30):
    """Several events, repeated straws (several passages per straw), minion and plain ionisation, early and late times."""
    rows, ev = [], []
    straws = rng.choice(np.arange(500, 900), size=nstraws, replace=False)
    for e in range(nev):
        for _ in range(per_event):
            us = int(rng.choice(straws))
            rows.append(_step(c, us, b=float(rng.uniform(-2.3, 2.3)), zpos=float(rng.uniform(-300, 300)),
                              t=float(rng.uniform(300, 1650)), eion=float(rng.uniform(2e-4, 6e-3)),
                              ion=int(rng.uniform() < 0.8)))
            ev.append(e)
    st = _steps(rows, ev)
    st["ion"] = 1 - st["ion"]          # mostly minion (ion == 0), as fast electrons
    return st


def _same(a, b):
    assert set(a) == set(b)
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        assert x.shape == y.shape and x.dtype == y.dtype, k
        assert np.array_equal(x, y, equal_nan=True), k


def test_offspill_digis_equal_digi_jax(cond):
    c = cond
    st = _random_steps(c, np.random.default_rng(1))
    key = jax.random.key(5)
    a = DJ.digitize(st, 6, c, key)
    b = DR.digitize({k: jax.numpy.asarray(v) for k, v in st.items()}, 6, c, key)
    assert len(a["ev"]) > 20
    _same(a, b)



def _event_rows(d, e):
    m = np.asarray(d["ev"]) == e
    return {k: np.asarray(v)[m] for k, v in d.items()}


@pytest.mark.parametrize("path", ["digi_jax", "resident"])
def test_an_event_s_digis_do_not_depend_on_the_other_events(cond, path):
    """Every draw is keyed by the event and the step's rank among the event's own steps: an extra step in event 2 and
    event 0's steps in another row order leave the digis of every other event bit for bit, only their step row
    indices moved to the new rows."""
    c = cond
    st = _random_steps(c, np.random.default_rng(3))
    ev = st["ev"]
    rows = np.arange(len(ev))
    e0, e2 = rows[ev == 0], rows[ev == 2]
    order = np.r_[e0[::-1], rows[(ev > 0) & (ev < 2)], e2[:len(e2) // 2], len(ev), e2[len(e2) // 2:], rows[ev > 2]]
    extra = {k: v[e2[:1]] for k, v in st.items()}
    extra["t"] = extra["t"] + 7.0
    moved = {k: np.concatenate([v, extra[k]])[order] for k, v in st.items()}
    pos = np.empty(len(order), np.int64)
    pos[order] = np.arange(len(order))           # old row -> new row
    key = jax.random.key(5)
    if path == "digi_jax":
        a, b = DJ.digitize(st, 6, c, key), DJ.digitize(moved, 6, c, key)
    else:
        a = DR.digitize({k: jax.numpy.asarray(v) for k, v in st.items()}, 6, c, key)
        b = DR.digitize({k: jax.numpy.asarray(v) for k, v in moved.items()}, 6, c, key)
    for e in (1, 3, 4, 5):
        x, y = _event_rows(a, e), _event_rows(b, e)
        assert len(x["ev"]) > 0, e
        step = x.pop("step")
        x["step"] = np.where(step >= 0, pos[np.clip(step, 0, None)], step)
        _same(x, y)


def _digitize(path, st, nev, c, key, **kw):
    if path == "digi_jax":
        return DJ.digitize(st, nev, c, key, **kw)
    return DR.digitize({k: jax.numpy.asarray(v) for k, v in st.items()}, nev, c, key, **kw)


def _chunked(path, st, c, key, chunks):
    """Each chunk (first event e0, count n) on its own, one key, event_offset=e0; outputs back in global events and
    rows."""
    rows, outs = np.arange(len(st["ev"])), []
    for e0, n in chunks:
        m = (st["ev"] >= e0) & (st["ev"] < e0 + n)
        sub = {k: v[m] for k, v in st.items()}
        sub["ev"] = sub["ev"] - e0
        d = {k: np.asarray(v) for k, v in _digitize(path, sub, n, c, key, event_offset=e0).items()}
        d["ev"] = d["ev"] + e0
        d["step"] = np.where(d["step"] >= 0, rows[m][np.clip(d["step"], 0, None)], d["step"])
        outs.append(d)
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


@pytest.mark.parametrize("path", ["digi_jax", "resident"])
def test_chunks_with_event_offsets_give_the_digis_of_one_call(cond, path):
    """event_offset keys every event-indexed draw (step_ids, panel jitter, electronics) by the global event: events
    split into uneven chunks, each digitised with the same key and its first event as the offset, get the digis of
    one call over all of them, event by event."""
    c = cond
    st = _random_steps(c, np.random.default_rng(3))
    key = jax.random.key(5)
    one = {k: np.asarray(v) for k, v in _digitize(path, st, 6, c, key).items()}
    split = _chunked(path, st, c, key, [(0, 2), (2, 3), (5, 1)])
    assert len(split["ev"]) == len(one["ev"])
    for e in range(6):
        x, y = _event_rows(one, e), _event_rows(split, e)
        assert len(x["ev"]) > 0, e
        _same(x, y)


@pytest.mark.parametrize("path", ["digi_jax", "resident", "resident_jitter_loop"])
def test_an_event_offset_across_a_jitter_block_gives_the_global_events_digis(cond, path, monkeypatch):
    """Events 126..131 (event_offset=126, chunk-local ev 0..5) straddle the first two panel-jitter blocks
    (JITTER_BATCH = 128): their digis are those of the same steps as events 126..131 of one 132-event call."""
    if path == "resident_jitter_loop":
        monkeypatch.setattr(DR, "JITTER_VMAP", False)
        path = "resident"
    c = cond
    off = DJ.JITTER_BATCH - 2
    st = _random_steps(c, np.random.default_rng(4))
    key = jax.random.key(9)
    a = {k: np.asarray(v) for k, v in _digitize(path, st, 6, c, key, event_offset=off).items()}
    wide = dict(st, ev=st["ev"] + off)
    b = {k: np.asarray(v) for k, v in _digitize(path, wide, off + 6, c, key).items()}
    b["ev"] = b["ev"] - off
    assert len(a["ev"]) > 20 and len(np.unique(a["ev"])) == 6
    for e in range(6):
        _same(_event_rows(a, e), _event_rows(b, e))


@pytest.mark.parametrize("path", ["digi_jax", "resident"])
@pytest.mark.parametrize("bad", [-1, 1.5, 2**32])
def test_event_offset_is_checked(cond, path, bad):
    st = _random_steps(cond, np.random.default_rng(1), nev=2, per_event=4)
    with pytest.raises(ValueError, match="event_offset"):
        _digitize(path, st, 2, cond, jax.random.key(1), event_offset=bad)


def test_padded_steps_and_padded_output_give_the_same_digis(cond):
    """nstep= (steps already in the pad_steps layout) and padded=True (power-of-two output plus count) change only
    where the arrays are cut, not the digis."""
    c = cond
    st = {k: jax.numpy.asarray(v) for k, v in _random_steps(c, np.random.default_rng(1)).items()}
    key = jax.random.key(5)
    a = DR.digitize(st, 6, c, key)
    n = len(st["ev"])
    sp = DR.pad_steps(st, n)
    assert sp["ev"].shape[0] == DR._b(n) and not np.asarray(sp["t"][n:]).any()
    out, cnt = DR.digitize(sp, 6, c, key, nstep=n, padded=True)
    assert cnt == len(a["ev"]) and out["ev"].shape[0] == DR._b(cnt)
    _same(a, {k: np.asarray(v)[:cnt] for k, v in out.items()})
    with pytest.raises(ValueError):
        DR.digitize(st, 6, c, key, nstep=n)          # not padded


@pytest.mark.slow
def test_batches_without_host_reads_equal_the_per_batch_loop(cond, monkeypatch):
    """ASYNC_BATCHES (offset and flags on the device, one host read) gives the per-batch loop's digis and stats."""
    c = cond
    st = {k: jax.numpy.asarray(v) for k, v in _random_steps(c, np.random.default_rng(1)).items()}
    key = jax.random.key(5)
    sa, sb = {}, {}
    a = DR.digitize(st, 6, c, key, stats=sa)
    monkeypatch.setattr(DR, "ASYNC_BATCHES", False)
    b = DR.digitize(st, 6, c, key, stats=sb)
    _same(a, b)
    assert sa == sb and sa["jax_buckets"] > 1


def test_a_failed_batch_falls_back_to_the_per_batch_loop(cond, monkeypatch):
    """A batch whose threshold search fails at pair_cap 4 sends the call to the per-batch loop (which retries it at a
    larger pair_cap): the same digis as that loop."""
    c = cond
    st = {k: jax.numpy.asarray(v) for k, v in _random_steps(c, np.random.default_rng(1)).items()}
    key = jax.random.key(5)
    orig = DJ._electronics_kernel

    def failing(c_, cap, pair_cap, batch):
        k = orig(c_, cap, pair_cap, batch)
        if pair_cap != 4 or 2 * cap <= 4:
            return k

        def run(*a, **kw):
            r = dict(k(*a, **kw))
            r["failed"] = jax.numpy.asarray(True)
            return r
        return run
    monkeypatch.setattr(DJ, "_electronics_kernel", failing)
    n0 = DR.FALLBACKS[0]
    a = DR.digitize(st, 6, c, key)
    assert DR.FALLBACKS[0] == n0 + 1
    monkeypatch.setattr(DR, "ASYNC_BATCHES", False)
    _same(a, DR.digitize(st, 6, c, key))


def test_short_last_batches_and_padded_batch_rows_give_the_same_digis(cond, monkeypatch):
    """Few sampling lanes and many straws: the cluster sampling runs several sub-batches with a short last one (all at
    one size), and the waveform buckets hold several batches whose rows are padded to a power of two. The same digis
    as digi_jax, and _pack_at sees only power-of-two batch-row counts. The waveform batch sizes are pinned to the CPU
    sizes on every backend: with the GPU sizes (batches of up to 2,048 straws and 262,144 cluster lanes) each bucket of
    this small sample fits in one batch, and the multi-batch padding this test is about never happens."""
    c = cond
    # the CPU sizes on purpose (not _BACKEND_SIZES[...][1] lookups): the test is about this batching regime
    monkeypatch.setattr(DJ, "BATCH", 32, raising=False)
    monkeypatch.setattr(DJ, "WAVEFORM_CLUSTER_LANES", 2048, raising=False)
    st = _random_steps(c, np.random.default_rng(2), nev=4, per_event=150, nstraws=300)
    key = jax.random.key(7)
    a = DJ.digitize(st, 4, c, key)
    monkeypatch.setattr(DR, "SAMPLE_LANES", 64 * 16, raising=False)    # 16 lanes per sub-batch of the first class
    rows = []
    orig = DR._pack_at

    def spy(whichs, *args, **kw):
        rows.append(int(whichs.shape[0]))
        return orig(whichs, *args, **kw)
    monkeypatch.setattr(DR, "_pack_at", spy)
    try:
        b = DR.digitize({k: jax.numpy.asarray(v) for k, v in st.items()}, 4, c, key)
    finally:
        # this test's kernel shapes are its own: free them, since every compiled executable holds memory maps and the
        # module's later tests compile many more (a process has about 65k maps)
        jax.clear_caches()
    assert len(a["ev"]) > 100
    _same(a, b)
    assert max(rows) > 2 and all(r & (r - 1) == 0 for r in rows), rows


LEVERS = {"flat": {"entries_per_straw": 4},
          "flat_rows": {"entries_per_straw": 4, "saturation_rows": "auto"},
          "pool": {"entries_per_straw": 4, "saturation_pool": True},
          "pool_tiles": {"entries_per_straw": 4, "saturation_rows": "auto", "saturation_pool": True,
                         "saturation_tiles": "bounded"}}


@pytest.mark.slow
def test_electronics_levers_give_the_same_digis(cond):
    """The flat digitisation, saturation rows, the bucket saturation pool and bounded tiles: digi_jax's digis bit for
    bit, with saturated ends present; the demand counter is the largest pairs per straw slot of a launch."""
    c = cond
    st = _random_steps(c, np.random.default_rng(1))
    st["eion"] = st["eion"] * np.where(np.arange(len(st["eion"])) % 7 == 0, 30.0, 1.0)   # some ends saturate, every row below MAX_ROW_CLUSTERS
    st = {k: jax.numpy.asarray(v) for k, v in st.items()}
    key = jax.random.key(5)
    s0 = {}
    a = DR.digitize(st, 6, c, key, stats=s0)
    assert s0["saturated_ends"] > 0 and len(a["ev"]) > 20
    for name, opts in LEVERS.items():
        s = {}
        _same(a, DR.digitize(st, 6, c, key, stats=s, electronics=opts))
        assert s["saturated_ends"] == s0["saturated_ends"] and 0 < s["entries_per_straw_milli_max"] <= 4000, name
        assert s.get("electronics_entry_fallbacks", 0) == 0, name


def test_too_few_flat_entries_fall_back_to_the_pair_loop(cond):
    """A launch needing more flat entries than its capacity is never truncated: the chunk runs the pair loop (the same
    digis), with a warning and the fallback counted."""
    c = cond
    st = {k: jax.numpy.asarray(v) for k, v in _random_steps(c, np.random.default_rng(1)).items()}
    key = jax.random.key(5)
    a = DR.digitize(st, 6, c, key)
    n0, s = DR.ENTRY_FALLBACKS[0], {}
    with pytest.warns(RuntimeWarning, match="flat digitisation"):
        b = DR.digitize(st, 6, c, key, stats=s, electronics={"entries_per_straw": 0.001})
    _same(a, b)
    assert DR.ENTRY_FALLBACKS[0] == n0 + 1 and s["electronics_entry_fallbacks"] == 1


def test_electronics_options_are_validated():
    assert DR.electronics_options(None) is None
    for bad in ({"saturation_pool": True}, {"entries_per_straw": 5}, {"entries_per_straw": 1, "x": 1},
                {"entries_per_straw": 1, "saturation_tiles": "bounded"}, {"entries_per_straw": 1, "saturation_rows": 2}):
        with pytest.raises(ValueError):
            DR.electronics_options(bad)


@pytest.mark.slow   # second full compile of both digitisers; per PR the off-spill case checks the same packing
def test_onspill_digis_with_ghosts_equal_digi_jax(cond):
    c = DC.Conditions(cond.s, cond.a)
    c.s.update(onspill=True, eventWindowLength=1695.)
    rng = np.random.default_rng(2)
    st = _random_steps(c, rng)
    st["t"] = st["t"] + rng.choice([0.0, 1695.0, -10.0, 1690.0], size=len(st["t"]))   # ghosts at both ends
    timing = {"pbtime": rng.uniform(0, 20, 6), "event_length": np.full(6, 1695.)}
    key = jax.random.key(6)
    a = DJ.digitize(st, 6, c, key, event_timing=timing)
    b = DR.digitize({k: jax.numpy.asarray(v) for k, v in st.items()}, 6, c, key, event_timing=timing)
    assert len(a["ev"]) > 20
    _same(a, b)


@pytest.mark.slow
def test_bounded_key_sorts_give_the_stable_argsort_digis(cond, monkeypatch):
    """The cluster, straw-instance and ghost-table orders come from hepsimkernels.device.keysort.stable_order (bounded
    integer keys): on spill, with ghosts at both ends, the digis equal those of jnp.argsort(stable=True) bit for bit."""
    c = DC.Conditions(cond.s, cond.a)
    c.s.update(onspill=True, eventWindowLength=1695.)
    rng = np.random.default_rng(3)
    st = _random_steps(c, rng)
    st["t"] = st["t"] + rng.choice([0.0, 1695.0, -10.0, 1690.0], size=len(st["t"]))
    st = {k: jax.numpy.asarray(v) for k, v in st.items()}
    timing = {"pbtime": rng.uniform(0, 20, 6), "event_length": np.full(6, 1695.)}
    key = jax.random.key(7)
    jax.clear_caches()
    a = DR.digitize(st, 6, c, key, event_timing=timing)
    assert len(a["ev"]) > 20
    monkeypatch.setattr(DR, "stable_order", lambda k, bound: jax.numpy.argsort(k, stable=True))
    jax.clear_caches()                  # the jitted steps read stable_order when traced
    b = DR.digitize(st, 6, c, key, event_timing=timing)
    _same(a, b)


def test_no_steps_in_the_window_gives_the_empty_layout(cond):
    c = cond
    st = _steps([_step(c, 520, eion=0.0)])
    b = DR.digitize({k: jax.numpy.asarray(v) for k, v in st.items()}, 1, c, jax.random.key(1))
    a = DJ._empty(c)
    for k in a:
        assert np.asarray(b[k]).shape == a[k].shape


@pytest.mark.skipif(df.SINGLE, reason="runs this module in a float32 subprocess")
@pytest.mark.slow
def test_float32_digis_equal_digi_jax(tmp_path):
    """Following the core float32 (TRKFASTSIM_DEVICE_FLOAT=core): the device-made relative positions and times give
    digi_jax's float32 digis bit for bit, off spill, padded, with the per-batch loop and with the electronics levers;
    chunks with event offsets give one call's digis."""
    tests = Path(__file__).resolve().parent
    env = dict(os.environ, MU2EFS_DEVICE_FLOAT="float32", TRKFASTSIM_DEVICE_FLOAT="core", JAX_PLATFORMS="cpu",
               PYTHONPATH=os.pathsep.join([str(tests), str(tests.parent), os.environ.get("PYTHONPATH", "")]))
    env.pop("TRKFASTSIM_DRAW64", None)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(Path(__file__).resolve()),
                        "-k", "offspill or padded or without_host_reads or levers or other_events or chunks_with "
                        "or offset_across", "--runslow"],   # two are slow
                       cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "12 passed" in r.stdout, r.stdout[-2000:]   # with the short-last-batch / padded-rows and event_offset tests


@pytest.mark.slow
def test_fewer_device_calls_give_the_same_digis(cond, monkeypatch):
    """Charge blocks per call, sampling lanes per class call, vectorised jitter and fused electronics launches group
    the same draws into fewer device calls: every grouping gives the one-call-per-block digis bit for bit."""
    c = cond
    st = _random_steps(c, np.random.default_rng(1))
    st["eion"] = st["eion"] * np.where(np.arange(len(st["eion"])) % 7 == 0, 30.0, 1.0)
    st = {k: jax.numpy.asarray(v) for k, v in st.items()}
    key = jax.random.key(5)
    opts = LEVERS["pool_tiles"]          # the saturation pool: fused launches apply
    old = dict(CHARGE_BLOCKS_PER_CALL=1, SAMPLE_LANES=128, JITTER_VMAP=False, FUSED_LAUNCHES=False)
    for name, value in old.items():
        monkeypatch.setattr(DR, name, value, raising=False)
    a = DR.digitize(st, 6, c, key, electronics=opts)
    assert len(a["ev"]) > 20
    for change in ({"CHARGE_BLOCKS_PER_CALL": 4}, {"SAMPLE_LANES": 1024}, {"JITTER_VMAP": True},
                   {"FUSED_LAUNCHES": True},
                   {"CHARGE_BLOCKS_PER_CALL": 4, "SAMPLE_LANES": 1024, "JITTER_VMAP": True, "FUSED_LAUNCHES": True}):
        for name, value in {**old, **change}.items():
            monkeypatch.setattr(DR, name, value, raising=False)
        _same(a, DR.digitize(st, 6, c, key, electronics=opts))
