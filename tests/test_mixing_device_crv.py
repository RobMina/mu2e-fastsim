"""Actual-JAX contracts for resident physical CRV kernels and device stage packing."""
from dataclasses import replace
import gc
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
# Match the shared suites' float64 parity mode before importing device kernels.
pytest.importorskip("mu2efastsim.testing")
pytest.importorskip("crvfastsim")
import jax.numpy as jnp

from mixing import device_crv as D
from crvfastsim import chain as CH
from crvfastsim.geometry import find_counters
from crvfastsim.response import lookup, photons as PH, sipm as SI, sipm_jax as SJ
from crvfastsim.reco import waveform as WF, pulsefit as PF, coinc as CO


@pytest.fixture(autouse=True, scope="module")
def x64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.fixture
def fresh_jax():
    """Release the compiled programs of the earlier tests (JAX's in-memory caches and this file's jitted methods,
    which keep their models alive) before a test that compiles many large ones: a mitigation (cause unconfirmed,
    suspected compile load) for the per-PR tier of this file aborting in one process inside the XLA CPU compiler
    at these tests on a 4-core, 16 GB node (not on the GitHub runners). The tests' results do not depend on these
    caches."""
    _JITTED.clear()
    jax.clear_caches()
    gc.collect()


@pytest.fixture(scope="module")
def template():
    # Resolve the actual public Offline template; tests must never fetch assets.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CRVFS_NO_FETCH", "1")
        try:
            return Path(find_counters(WF.WaveformConfig().single_pe_file))
        except FileNotFoundError:
            pytest.skip("public singlePEWaveform_v4.txt (Offline v13_52_00) unavailable; set MU2E_SEARCH_PATH")


def tiny_lookup():
    edges = dict(x=np.array([0., 10.]), y=np.array([-25., 25.]), z=np.array([-100., -33., 33., 100.]),
                 beta=np.array([0., 1.]), theta=np.array([0., np.pi]), phi=np.array([0., np.pi]), r=np.array([0., 1.]))
    delay = np.zeros((3, 8), np.uint8)
    delay[np.arange(3), [2, 3, 4]] = 1
    def table():
        return lookup.Table(np.array([.8, .6, .4], np.float32), delay, delay.sum(1),
                            np.ones((3, 1), np.uint8), np.ones(3, np.int64))
    return lookup.LookupTable("LookupTable_tiny", (6, 0), 0, 10., 25., 100., 10., 1., 1., .5, 1., .126, 0.,
                              np.array([[1., 0.]]), np.array([[1., 0.]]), edges,
                              {name: table() for name in lookup.TABLES})


def capacity(**changes):
    # waveform_samples=144: with the v4 template (Offline v13_52_00) the end cap counts from the last charge (last
    # charge + undershoot start + 16 periods, after 3 lead periods), so the clusters of these inputs need about 132
    # samples; 144 leaves one zero-suppressed digi (12 samples) of margin, and an overflow fails the tests through
    # crv_waveform_samples rather than truncating a waveform.
    values = dict(substeps=32, photons=128, thermal=64, ct1=64, ct2=32, ct3=16, pixel_short=8,
                  pixel_long_streams=8, pixel_long_hits=32, charge_clusters=32, charges_per_cluster=128,
                  waveform_samples=144, digis=32, reco_waveforms=32, reco_samples=48, pulse_rounds=4,
                  coinc_hits=16, coinc_combinations=4)
    return {**values, **changes}


@pytest.fixture(scope="module")
def setup(template):
    geom = SimpleNamespace(nbars=4, sector_names=["EX"], sector=np.zeros(4, np.int64),
                           module=np.zeros(4, np.int64), layer=np.arange(4, dtype=np.int64),
                           counter=np.zeros(4, np.int64), center=np.array([[30. * i, 0., 0.] for i in range(4)]),
                           local_to_world=np.tile(np.arange(3), (4, 1)), halflen=np.tile([10., 25., 100.], (4, 1)))
    counters = {"crs.sectorNames": ["EX"], "crs.sipmsAtSide0EX": True, "crs.sipmsAtSide1EX": True,
                "crs.sectorTypeEX": 1, "crs.precedingSectorForEX": -1,
                "crs.nCountersPerModuleEX": 1, "crs.nModulesEX": 1}
    z = np.zeros(16)
    cond = CH.Conditions(z + 100, z + 400, z + 11, z + 7, z.astype(int), z.astype(int), z.astype(int), z)
    cfg = CH.ChainConfig(response=PH.ResponseConfig(sectors={"EX": PH.SectorConfig("tiny", 0, 100.)}),
                         sipm=replace(SI.MU2E_CRV_SIPM, thermal_rate=1e-4), window=(200., 1500.), noise=False,
                         waveform=replace(WF.WaveformConfig(), single_pe_file=str(template)))
    return geom, cond, cfg, counters, {"tiny": tiny_lookup()}, np.ones((40, 40))


def adapter(setup, capacities=None, cfg=None, cond=None):
    geom, conditions, config, counters, tables, pmap = setup
    return D.prepare(geom, cond if cond is not None else conditions, cfg if cfg is not None else config,
                     counters, capacity() if capacities is None else capacities, tables, pmap)


def inputs(events=2, rows=4, active=True):
    values = {name: np.zeros(rows) for name in D.STEP_FLOATS}
    values.update(bar=np.arange(rows, dtype=np.int64) % 4, pdg=np.full(rows, 13, np.int64),
                  t0=np.full(rows, 300.), t1=np.full(rows, 301.),
                  x0=(np.arange(rows) % 4) * 30., x1=(np.arange(rows) % 4) * 30. + .1,
                  pz0=np.full(rows, 1000.), p1=np.full(rows, 1000.), len=np.full(rows, .1), edep=np.full(rows, .5))
    collection = dict(columns=values, mask=np.full(rows, active), event=np.zeros(rows, np.int64))
    timing = dict(mc_pbtime=np.zeros(events), reco_pbtime=np.full(events, 10.),
                  event_length=np.full(events, 1675.), event_mask=np.ones(events, bool))
    return collection, timing


def host(x):
    return jax.device_get(x)


# One jitted callable per bound method (model.apply etc.): a bound method is a new object on every attribute access,
# so jax.jit(model.apply) alone would trace and compile the same program again on every call.
_JITTED = {}


@pytest.fixture(autouse=True, scope="module")
def _drop_jitted():
    yield
    _JITTED.clear()


def jitted(fn):
    owner = getattr(fn, "__self__", None)
    if owner is None:
        return jax.jit(fn)
    key = (id(owner), fn.__func__)
    if key not in _JITTED:
        _JITTED[key] = owner, jax.jit(fn)
    return _JITTED[key][1]


def run(fn, *args):
    resident = jax.device_put(args)
    compiled = jitted(fn)
    with jax.transfer_guard("disallow"):
        out = compiled(*resident)
        jax.block_until_ready(out)
    return host(out)


def test_stock_stepgate_unwrapped_and_period():
    a = np.array([99., 100., 1500., 1501., 1600., 1600., 1690., -5., 1795., 99., np.nan])
    b = np.array([99., 100., 1500., 1501., 50., 100., 1805., 110., 1795., 100., 300.])
    result = run(D._step_gate, a, b, np.zeros(len(a)))
    np.testing.assert_array_equal(np.flatnonzero(result), [1, 2, 5, 6, 7, 8, 9])
    np.testing.assert_array_equal(run(D._fold, np.array([-1695., -1., 1695., 1700.])), [0., 1694., 0., 5.])


@pytest.mark.slow   # row parity per PR: reflector row geometry test
def test_row_port_preserves_original_endpoints(setup):
    model = adapter(setup)
    collection, _ = inputs(rows=1)
    c = collection["columns"]
    c["t0"][:] = 1690.
    c["t1"][:] = 1805.
    fn = lambda columns, assets, key: model._rows(columns, columns["bar"], jnp.ones(1, bool), assets, model.blocks[0], key)
    rows, channels = run(fn, c, model.assets, jax.random.key(3))
    np.testing.assert_array_equal(rows["t0"], [1690.])
    np.testing.assert_array_equal(rows["t1"], [1805.])
    np.testing.assert_array_equal(channels, [0])
    np.testing.assert_allclose(rows["s"], [[0, 0, 0]])
    np.testing.assert_allclose(rows["d"], [[.1, 0, 0]])


def test_thermal_all_physical_empty_events_and_partial_mask(setup):
    cond = replace(setup[1], status=np.array([0, 1, 2, 4] * 4))
    model = adapter(setup, capacity(thermal=4096), cond=cond)
    _, timing = inputs(events=512, active=False)
    timing["event_mask"][-32:] = False
    dark, overflow = run(model._thermal, timing, model.assets, jax.random.key(21))
    assert not overflow
    valid = dark["mask"]
    assert valid.sum() > 500
    ch = dark["chan"][valid] % CH.CHAN_MULT
    assert set(ch) == set(range(0, 16, 2))
    assert dark["chan"][valid].max() // CH.CHAN_MULT < 480
    assert np.all((dark["time"][valid] >= 100) & (dark["time"][valid] < 1500))
    assert np.unique(dark["pixel"][valid]).size > 300
    mean = 480 * 8 * 1400e-4 / model.cfg.sipm.p_fire(model.cfg.sipm.overvoltage)
    assert abs(valid.sum() - mean) < 5 * np.sqrt(mean)


def test_real_physical_chain_resident_repeatable_and_tail(setup):
    model = adapter(setup)
    collection, timing = inputs()
    timing["event_mask"][1] = False
    args = collection, timing, model.assets, jax.random.key(19)
    out, errors = run(model.apply, *args)
    assert not any(errors.values()), errors
    assert out["digis"]["mask"].sum() > 0
    assert out["pulses"]["mask"].sum() > 0
    assert out["clusters"]["mask"].sum() > 0
    for table in out.values():
        assert np.all(table["ev"][table["mask"]] == 0)
    repeated = run(model.apply, *args)
    for a, b in zip(jax.tree_util.tree_leaves((out, errors)), jax.tree_util.tree_leaves(repeated)):
        np.testing.assert_array_equal(a, b)
    text = str(jax.make_jaxpr(model.apply)(*jax.device_put(args)))
    assert "callback" not in text


def test_waveform_device_packing_matches_reference(setup):
    model = adapter(setup, cfg=replace(setup[2], feb_phase_width=0.))
    _, timing = inputs(events=2)
    times = np.array([187.5] * 10 + [300.] * 10 + [1490.] * 10 + [310.] * 10)
    labels = np.array([0] * 30 + [CH.CHAN_MULT] * 10)
    q = dict(chan=labels, time=times, charge=np.full(40, model.wcfg.single_pe_reference_charge), mask=np.ones(40, bool))
    actual, errors = run(model.digis, q, timing, model.assets, jax.random.key(5))
    assert not any(errors.values()), errors
    expected = WF.synthesize(labels, times, q["charge"], lambda ch: np.zeros(len(ch)), model.wcfg,
                             window=(200., 1500.), rng=None)
    mask = actual["mask"]
    np.testing.assert_array_equal(actual["starttdc"][mask], expected["starttdc"])
    np.testing.assert_array_equal(actual["adc"][mask], expected["adc"])
    np.testing.assert_array_equal(actual["ev"][mask], expected["chan"] // CH.CHAN_MULT)


def test_contiguous_digis_reco_and_independent_bunch_correction(setup):
    model = adapter(setup, cfg=replace(setup[2], pulse_reco=replace(PF.RecoConfig(), use_time_offset_db=False)))
    _, timing = inputs(events=2)
    sample = np.arange(24) * 12.5
    adc = np.rint(100 + PF.gumbel(sample, 400., 125., 19.)).astype(np.int16)
    d = dict(mask=np.array([True, True, False]), ev=np.array([0, 0, 1]), bar=np.zeros(3, int), sipm=np.zeros(3, int),
             starttdc=np.array([20, 32, 20]), adc=np.stack([adc[:12], adc[12:], np.full(12, 100)]))
    p, errors = run(model.pulses, d, timing, model.assets)
    assert not any(errors.values()), errors
    assert p["mask"].sum() == 1
    changed = {**timing, "reco_pbtime": timing["reco_pbtime"] + 71., "mc_pbtime": timing["mc_pbtime"] + 999.}
    other, _ = run(model.pulses, d, changed, model.assets)
    np.testing.assert_allclose(other["time"][other["mask"]], p["time"][p["mask"]] - 71.)
    np.testing.assert_array_equal(other["pe"][other["mask"]], p["pe"][p["mask"]])


@pytest.mark.slow   # full-apply compile; stage capacity flags per PR
def test_capacities_reject_without_output_or_fallback(setup):
    model = adapter(setup, capacity(substeps=1, photons=1, thermal=1))
    collection, timing = inputs()
    out, errors = run(model.apply, collection, timing, model.assets, jax.random.key(9))
    assert errors["crv_substeps"] or errors["crv_photons"] or errors["crv_thermal"]
    assert all(not table["mask"].any() for table in out.values())


def test_unsupported_configuration_and_numeric_assets(setup):
    for cfg in (replace(setup[2], fused_response=True), replace(setup[2], background=object()),
                replace(setup[2], sipm=replace(setup[2].sipm, trap0_prob=.1))):
        with pytest.raises((ValueError, NotImplementedError)):
            adapter(setup, cfg=cfg)
    with pytest.raises(ValueError, match="capacities"):
        adapter(setup, {"photons": 12})
    model = adapter(setup)
    assert all(x.dtype.kind in "biuf" and not x.flags.writeable for x in jax.tree_util.tree_leaves(model.assets))


def test_coincidence_packing_matches_independent_numpy(setup):
    model = adapter(setup)
    _, timing = inputs(events=3)
    pulses = dict(mask=np.array([True] * 9 + [False]), ev=np.array([0] * 4 + [1] * 5 + [2]),
                  bar=np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 0]), sipm=np.array([0] * 8 + [1, 0]),
                  seq=np.zeros(10, int), idx=np.array([0, 1, 2, 3, 0, 1, 2, 3, 4, 0]),
                  time=np.array([300., 302., 304., 306., 700., 702., 704., 706., 701., 0.]),
                  pe=np.full(10, 12.), reflected=np.zeros(10, bool))
    out, errors = run(model.clusters, pulses, timing, model.assets)
    assert not any(errors.values())
    geometry = CO.sector_geom(setup[0], setup[3])
    expected = []
    for ev in (0, 1):
        selected = pulses["mask"] & (pulses["ev"] == ev)
        p = {k: v[selected] for k, v in pulses.items() if k not in ("mask", "ev")}
        expected.extend((ev, c) for c in CO.find_event(p, geometry, setup[1].status, model.fcfg))
    valid = np.flatnonzero(out["mask"])
    assert len(valid) == len(expected) == 2
    for row, (ev, cluster) in zip(valid, expected):
        assert out["ev"][row] == ev
        np.testing.assert_allclose(out["pe"][row], cluster["pe"], rtol=2e-6)
        np.testing.assert_allclose(out["time"][row], cluster["avgtime"], rtol=2e-6)
        np.testing.assert_allclose([out[k][row] for k in ("x", "y", "z")], cluster["pos"], atol=2e-5)
    small = adapter(setup, capacity(coinc_hits=2, coinc_combinations=1))
    _, errors = run(small.clusters, pulses, timing, small.assets)
    assert errors["crv_coinc_hits"]
    wide = adapter(setup, capacity(coinc_hits=48))   # a larger hit buffer: the same clusters, nothing else
    out_wide, errors = run(wide.clusters, pulses, timing, wide.assets)
    assert not any(errors.values())
    keep, keep_wide = np.flatnonzero(out["mask"]), np.flatnonzero(out_wide["mask"])
    for name in ("ev", "sectortype", "pe", "time", "poscalc", "x", "y", "z"):
        np.testing.assert_array_equal(np.asarray(out[name])[keep], np.asarray(out_wide[name])[keep_wide], err_msg=name)


def _pulses_per_event(events):
    """Pulses on the four bars (both SiPMs) per event: hits[e] pulses in event e, 4 ns apart, 12 PE each."""
    ev, bar, sipm, idx, time = [], [], [], [], []
    for e, n in enumerate(events):
        for j in range(n):
            ev.append(e); bar.append(j % 4); sipm.append((j // 4) % 2); idx.append(j); time.append(300. + 400. * e + 2. * j)
    n = len(ev) + 1     # one dead entry
    return dict(mask=np.r_[np.ones(len(ev), bool), False], ev=np.r_[ev, 0], bar=np.r_[bar, 0], sipm=np.r_[sipm, 0],
                seq=np.zeros(n, int), idx=np.r_[idx, 0], time=np.r_[time, 0.], pe=np.full(n, 12.),
                reflected=np.zeros(n, bool))


@pytest.mark.parametrize("tiers", [None, [[2, 6], [2, 8]]])
def test_coincidence_drops_reflected_pulses(setup, tiers):
    """ignoreReflectedPulses (Offline v13_52_00, SimJob MDC2025bj): flagged pulses are not hits, in the single hit
    buffer and in coinc_tiers rows; the clusters are those of coinc.find_event on the same flags."""
    events = [5, 7, 6]
    _, timing = inputs(events=len(events))
    pulses = _pulses_per_event(events)
    pulses["reflected"][[4, 9, 16]] = True                 # the bar-0 side-1 pulse of each event
    caps = capacity(**({"coinc_hits": 16} if tiers is None else {"coinc_hits": 4, "coinc_tiers": tiers}))
    total = {}
    for ignore in (True, False):
        cfg = replace(setup[2], finder=replace(setup[2].finder or CO.FinderConfig(), ignore_reflected_pulses=ignore))
        model = adapter(setup, caps, cfg=cfg)
        out, errors = run(model.clusters, pulses, timing, model.assets)
        assert not any(errors.values()), errors
        geometry = CO.sector_geom(setup[0], setup[3])
        expected = []
        for ev in range(len(events)):
            selected = pulses["mask"] & (pulses["ev"] == ev)
            p = {k: v[selected] for k, v in pulses.items() if k not in ("mask", "ev")}
            expected.extend((ev, c) for c in CO.find_event(p, geometry, setup[1].status, model.fcfg))
        keep = np.flatnonzero(out["mask"])
        assert len(keep) == len(expected) > 0
        for row, (ev, c) in zip(keep, expected):
            assert out["ev"][row] == ev
            np.testing.assert_allclose(out["pe"][row], c["pe"], rtol=2e-6)
        total[ignore] = float(np.asarray(out["pe"])[keep].sum())
    assert total[True] < total[False]


def test_coincidence_tiers_equal_one_wide_buffer(setup):
    """coinc_tiers: events with more hits than coinc_hits take a wider row of a tier; the clusters are those of one
    buffer wide enough for every event (same events, order and values to rounding), and both overflows are flagged."""
    events = [3, 7, 0, 5, 2, 8]
    _, timing = inputs(events=len(events))
    pulses = _pulses_per_event(events)
    wide = adapter(setup, capacity(coinc_hits=16))
    tiered = adapter(setup, capacity(coinc_hits=4, coinc_tiers=[[2, 6], [2, 8]]))
    assert tiered.metadata["coinc_tiers"] == [[2, 6], [2, 8]]
    a, ea = run(wide.clusters, pulses, timing, wide.assets)
    b, eb = run(tiered.clusters, pulses, timing, tiered.assets)
    assert not any(ea.values()) and not any(eb.values()), (ea, eb)
    ka, kb = np.flatnonzero(a["mask"]), np.flatnonzero(b["mask"])
    assert len(ka) == len(kb) and len(ka) > 0
    for name in ("ev", "sectortype", "poscalc"):
        np.testing.assert_array_equal(np.asarray(a[name])[ka], np.asarray(b[name])[kb], err_msg=name)
    for name in ("pe", "time", "x", "y", "z"):
        np.testing.assert_allclose(np.asarray(a[name])[ka], np.asarray(b[name])[kb], rtol=1e-6, atol=1e-6, err_msg=name)
    assert set(np.asarray(b["ev"])[kb]) >= {1, 3, 5}     # events in tiers 1 and 2 have clusters
    _, errors = run(tiered.clusters, _pulses_per_event([7, 7, 7]), inputs(events=3)[1], tiered.assets)
    assert errors["crv_coinc_tier_events"] and not errors["crv_coinc_hits"]     # three events for two rows
    _, errors = run(tiered.clusters, _pulses_per_event([9]), inputs(events=1)[1], tiered.assets)
    assert errors["crv_coinc_hits"]                                               # more hits than the widest tier
    for bad in ([[2, 4]], [[2, 8], [2, 6]], [[0, 8]], [8]):
        with pytest.raises(ValueError, match="coinc_tiers"):
            adapter(setup, capacity(coinc_hits=4, coinc_tiers=bad))


def test_coincidence_cluster_slot_tiers_equal_side_slots(setup):
    """coinc_tiers [events, hits, slots, cluster_slots]: the tier rows slot their combinations per first-stage cluster
    (find_dense cluster_slots), giving the clusters of the per-(side, layer) tiers exactly; with such a tier,
    clusters(report=True) gives the slots and clusters each row needs, and a tier below them flags
    crv_coinc_combinations. Tiers without cluster slots report no slot demand (the default usage is unchanged)."""
    events = [3, 7, 0, 5, 2, 8]
    _, timing = inputs(events=len(events))
    pulses = _pulses_per_event(events)
    pulses["time"][sum(events[:5]) + 4:sum(events)] += 200.    # event 5: SiPM-1 pulses 200 ns later, a second cluster
    side = adapter(setup, capacity(coinc_hits=4, coinc_tiers=[[2, 6], [2, 8]]))
    clus = adapter(setup, capacity(coinc_hits=4, coinc_tiers=[[2, 6, 8, 8], [2, 8, 8, 8]]))
    assert clus.metadata["coinc_tiers"] == [[2, 6, 8, 8], [2, 8, 8, 8]]
    reported = lambda model: (lambda p, t, a: model.clusters(p, t, a, report=True))   # noqa: E731
    a, ea = run(reported(side), pulses, timing, side.assets)
    b, eb = run(reported(clus), pulses, timing, clus.assets)
    assert not any(ea.values()) and not any(eb.values()), (ea, eb)
    ua, ub = a.pop("usage"), b.pop("usage")
    assert a.keys() == b.keys() and int(np.asarray(a["mask"]).sum()) > 0
    for name in a:
        np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]), err_msg=name)
    assert not {"coinc_slots", "coinc_tier_1_slots", "coinc_tier_1_clusters"} & set(ua)
    need = {k: int(np.asarray(ub[k])) for k in ("coinc_slots", "coinc_tier_1_slots", "coinc_tier_1_clusters",
                                                 "coinc_tier_2_slots", "coinc_tier_2_clusters")}
    assert need["coinc_tier_2_slots"] >= 1 and need["coinc_tier_2_clusters"] >= 1, need
    k2, c2 = need["coinc_tier_2_slots"], need["coinc_tier_2_clusters"]
    # one cluster slot below the demand overflows (event 5's two clusters); these pulses have one hit per (cluster,
    # layer), so the slot bound is checked at its demand only (test_demand_gives_the_overflow covers slots - 1)
    assert c2 >= 2, need
    short = adapter(setup, capacity(coinc_hits=4, coinc_tiers=[[2, 6, 8, 8], [2, 8, 8, c2 - 1]]))
    _, errors = run(short.clusters, pulses, timing, short.assets)
    assert errors["crv_coinc_combinations"]
    exact = adapter(setup, capacity(coinc_hits=4, coinc_tiers=[[2, 6, 8, 8], [2, 8, k2, c2]]))
    c, errors = run(exact.clusters, pulses, timing, exact.assets)
    assert not any(errors.values()), errors
    np.testing.assert_array_equal(np.asarray(c["pe"]), np.asarray(a["pe"]))
    for bad in ([[2, 6, 0]], [[2, 6, 0, 8]], [[2, 6, 8, 0]], [[2, 6, 8, 8, 1]]):
        with pytest.raises(ValueError, match="coinc_tiers"):
            adapter(setup, capacity(coinc_hits=4, coinc_tiers=bad))


def test_coincidence_window_tiers_equal_side_slots(setup):
    """coinc_tiers [events, hits, windows]: the tier rows enumerate their combinations over time windows (find_dense
    windows), giving the clusters of the per-(side, layer) tiers exactly; clusters(report=True) gives the windows each
    tier's rows need (coinc_tier_<k>_slots) and no clusters; at that demand the clusters are unchanged."""
    events = [3, 7, 0, 5, 2, 8]
    _, timing = inputs(events=len(events))
    pulses = _pulses_per_event(events)
    pulses["time"][sum(events[:5]) + 4:sum(events)] += 200.    # event 5: SiPM-1 pulses 200 ns later, a second cluster
    side = adapter(setup, capacity(coinc_hits=4, coinc_tiers=[[2, 6], [2, 8]]))
    win = adapter(setup, capacity(coinc_hits=4, coinc_tiers=[[2, 6, 8], [2, 8, 8]]))
    assert win.metadata["coinc_tiers"] == [[2, 6, 8], [2, 8, 8]]
    reported = lambda model: (lambda p, t, a: model.clusters(p, t, a, report=True))   # noqa: E731
    a, ea = run(reported(side), pulses, timing, side.assets)
    b, eb = run(reported(win), pulses, timing, win.assets)
    assert not any(ea.values()) and not any(eb.values()), (ea, eb)
    ua, ub = a.pop("usage"), b.pop("usage")
    assert a.keys() == b.keys() and int(np.asarray(a["mask"]).sum()) > 0
    for name in a:
        np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]), err_msg=name)
    need = {k: int(np.asarray(ub[k])) for k in ("coinc_tier_1_slots", "coinc_tier_2_slots", "coinc_tier_1_clusters",
                                                 "coinc_tier_2_clusters")}
    assert need["coinc_tier_2_slots"] >= 1 and need["coinc_tier_1_clusters"] == need["coinc_tier_2_clusters"] == 0
    exact = adapter(setup, capacity(coinc_hits=4, coinc_tiers=[[2, 6, max(need["coinc_tier_1_slots"], 1)],
                                                               [2, 8, need["coinc_tier_2_slots"]]]))
    c, errors = run(exact.clusters, pulses, timing, exact.assets)
    assert not any(errors.values()), errors
    for name in a:
        np.testing.assert_array_equal(np.asarray(c[name]), np.asarray(a[name]), err_msg=name)


def _pulses_in_blocks(blocks):
    """Pulses per event in blocks (blocks[e]: the hits of each block of event e): a block's pulses on the four bars
    (both SiPMs), 2 ns apart, 12 PE each; the blocks of an event 100 ns apart, beyond every link of the finder."""
    ev, bar, sipm, idx, time = [], [], [], [], []
    for e, sizes in enumerate(blocks):
        i = 0
        for b, n in enumerate(sizes):
            for j in range(n):
                ev.append(e); bar.append(j % 4); sipm.append((j // 4) % 2); idx.append(i)    # noqa: E702
                time.append(300. + 100. * b + 2. * j)
                i += 1
    n = len(ev) + 1     # one dead entry
    return dict(mask=np.r_[np.ones(len(ev), bool), False], ev=np.r_[ev, 0], bar=np.r_[bar, 0], sipm=np.r_[sipm, 0],
                seq=np.zeros(n, int), idx=np.r_[idx, 0], time=np.r_[time, 0.], pe=np.full(n, 12.),
                reflected=np.zeros(n, bool))


# Events 1, 3 and 5 (14, 13 and 16 hits) are wider than any row of the block tiers [[6, 6, 8], [2, 8, 8]]. Their
# blocks of at most 6 hits fill the 6-hit rows next-fit in block order: [5], [3] (5 + 3 > 6), [6], [3, 3], [2],
# [5 (event 3), 1 (event 5)]; the 7 and 8 of event 5 take the two 8-hit rows. Events 0 and 4 stay in the
# [batch, coinc_hits] buffer.
BLOCKS = [[3], [5, 3, 6], [], [3, 3, 2, 5], [2], [7, 1, 8]]


@pytest.mark.parametrize("centred", [False, True])
def test_coincidence_block_rows_equal_event_rows(setup, monkeypatch, centred):
    """coinc_rows "blocks": the events above coinc_hits are split into their link-blocks and packed into the window
    tiers' rows (several blocks, of one event or of two, per row; a block that does not fit a row's remaining slots
    starts the next row, whole): the clusters, member columns and order of event rows wide enough for every event, and
    the NumPy finder's clusters. centred: the reduced-precision centring (each block on its first hit) in this
    process's device float. clusters(report=True) gives the rows each tier's blocks need and the largest block; rows
    short of that need flag crv_coinc_tier_events, a block wider than the widest tier flags crv_coinc_hits; the option
    needs window tiers."""
    monkeypatch.setattr(D.dprec, "SINGLE", centred)
    _, timing = inputs(events=len(BLOCKS))
    pulses = _pulses_in_blocks(BLOCKS)
    caps = lambda **c: capacity(coinc_hits=4, cluster_fields="on", **c)                   # noqa: E731
    wide = adapter(setup, caps(coinc_tiers=[[3, 18, 8]]))
    packed = adapter(setup, caps(coinc_tiers=[[6, 6, 8], [2, 8, 8]], coinc_rows="blocks"))
    assert packed.metadata["coinc_rows"] == "blocks" and "coinc_rows" not in wide.metadata
    reported = lambda model: (lambda p, t, a: model.clusters(p, t, a, report=True))   # noqa: E731
    a, ea = run(reported(wide), pulses, timing, wide.assets)
    b, eb = run(reported(packed), pulses, timing, packed.assets)
    assert not any(ea.values()) and not any(eb.values()), (ea, eb)
    a.pop("usage")
    need = {k: int(np.asarray(v)) for k, v in b.pop("usage").items()
            if k in ("coinc_max_hits", "coinc_tier_1_events", "coinc_tier_2_events")}
    assert need == {"coinc_max_hits": 8, "coinc_tier_1_events": 6, "coinc_tier_2_events": 2}, need
    ka, kb = np.flatnonzero(a["mask"]), np.flatnonzero(b["mask"])
    assert len(ka) == len(kb) and set(np.asarray(b["ev"])[kb]) >= {1, 3, 5}
    for name in ("ev", "sectortype", "poscalc", "nhits"):
        np.testing.assert_array_equal(np.asarray(b[name])[kb], np.asarray(a[name])[ka], err_msg=name)
    for name in ("pe", "time", "x", "y", "z", "tstart", "tend", "pe_layer", "pe_side"):
        np.testing.assert_allclose(np.asarray(b[name])[kb], np.asarray(a[name])[ka], rtol=1e-5, atol=1e-5,
                                   err_msg=name)
    geometry = CO.sector_geom(setup[0], setup[3])
    expected = []
    for ev in range(len(BLOCKS)):
        selected = pulses["mask"] & (pulses["ev"] == ev)
        p = {k: v[selected] for k, v in pulses.items() if k not in ("mask", "ev")}
        expected.extend((ev, c) for c in CO.find_event(p, geometry, setup[1].status, packed.fcfg))
    expected.sort(key=lambda r: (r[0], r[1]["avgtime"]))
    order = kb[np.lexsort((np.asarray(b["time"])[kb], np.asarray(b["ev"])[kb]))]
    assert len(order) == len(expected)
    for row, (ev, c), r in zip(order, expected, _member_reference(pulses, expected)):
        assert b["ev"][row] == ev and b["nhits"][row] == r["nhits"]
        np.testing.assert_allclose([b["pe"][row], b["time"][row], b["tstart"][row], b["tend"][row]],
                                   [c["pe"], c["avgtime"], r["tstart"], r["tend"]], rtol=1e-5)
    short = adapter(setup, caps(coinc_tiers=[[5, 6, 8], [2, 8, 8]], coinc_rows="blocks"))
    out, errors = run(reported(short), pulses, timing, short.assets)
    assert errors["crv_coinc_tier_events"] and not errors["crv_coinc_hits"]
    assert int(np.asarray(out["usage"]["coinc_tier_1_events"])) == 6
    out, errors = run(reported(packed), _pulses_in_blocks([[9, 3]]), inputs(events=1)[1], packed.assets)
    assert errors["crv_coinc_hits"] and int(np.asarray(out["usage"]["coinc_max_hits"])) == 9
    for rows, tiers in (("blocks", [[2, 6]]), ("blocks", [[2, 6, 8, 8]]), ("blocks", None), ("rows", [[2, 6, 8]])):
        with pytest.raises(ValueError, match="coinc_rows"):
            adapter(setup, capacity(coinc_hits=4, coinc_rows=rows, **({"coinc_tiers": tiers} if tiers else {})))


FIELDS = ("tstart", "tend", "nhits", "pe_layer", "pe_side")


def test_cluster_fields_off_by_default_and_unchanged(setup):
    """cluster_fields is opt-in: off, the clusters carry no extra columns; on, the shared columns are unchanged."""
    _, timing = inputs(events=3)
    pulses = _pulses_per_event([5, 8, 3])
    off, on = adapter(setup), adapter(setup, capacity(cluster_fields="on"))
    assert "cluster_fields" not in off.metadata and on.metadata["cluster_fields"] == "on"
    a, ea = run(off.clusters, pulses, timing, off.assets)
    b, eb = run(on.clusters, pulses, timing, on.assets)
    assert not any(ea.values()) and not any(eb.values())
    assert not set(FIELDS) & set(a) and set(FIELDS) <= set(b)
    for name in a:
        np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]), err_msg=name)
    with pytest.raises(ValueError, match="cluster_fields"):
        adapter(setup, capacity(cluster_fields="yes"))


def _member_reference(pulses, clusters_np):
    """tstart, tend, nhits, pe_layer, pe_side of NumPy find_event clusters from their member pulses, as
    deadtime.fastmc.coinc_table builds them (layer = bar here, side = sipm % 2, the pulses' own PE)."""
    rows = []
    for ev, c in clusters_np:
        sel = np.flatnonzero(pulses["mask"] & (pulses["ev"] == ev))
        by_idx = {int(pulses["idx"][i]): i for i in sel}
        mem = np.array([by_idx[int(i)] for i in c["pulses"]])
        lay, side, pe = pulses["bar"][mem], pulses["sipm"][mem] % 2, pulses["pe"][mem]
        pl, ps = np.zeros(4), np.zeros(8)
        np.add.at(pl, lay, pe)
        np.add.at(ps, lay * 2 + side, pe)
        rows.append(dict(tstart=c["start"], tend=c["end"], nhits=len(mem), pe_layer=pl, pe_side=ps))
    return rows


@pytest.mark.parametrize("tiers,compensated", [(None, False), ([[2, 6], [2, 8]], False), (None, True)])
def test_cluster_fields_match_numpy_members(setup, tiers, compensated):
    """The member columns of every resident cluster equal those built from the NumPy finder's member pulses, in the
    single hit buffer and in coinc_tiers rows. compensated: the SiPM 2 channels carry a compensation status bit, so
    the finder doubles the SiPM 0 pulses' PE in the cluster PE; the member columns keep the pulses' own PE."""
    events = [3, 7, 0, 5, 2, 8]
    _, timing = inputs(events=len(events))
    pulses = _pulses_per_event(events)
    pulses["pe"] = np.where(pulses["mask"], 10. + np.arange(len(pulses["pe"])) % 5, 0.)    # distinct PE per pulse
    caps = capacity(cluster_fields="on", **({"coinc_hits": 16} if tiers is None else
                                            {"coinc_hits": 4, "coinc_tiers": tiers}))
    cond = setup[1]
    if compensated:
        status = np.zeros_like(cond.status)
        status[np.arange(4) * 4 + 2] = 1 << _compensated_bit(setup)
        cond = replace(cond, status=status)
    model = adapter(setup, caps, cond=cond)
    out, errors = run(model.clusters, pulses, timing, model.assets)
    assert not any(errors.values()), errors
    geometry = CO.sector_geom(setup[0], setup[3])
    expected = []
    for ev in range(len(events)):
        selected = pulses["mask"] & (pulses["ev"] == ev)
        p = {k: v[selected] for k, v in pulses.items() if k not in ("mask", "ev")}
        expected.extend((ev, c) for c in CO.find_event(p, geometry, cond.status, model.fcfg))
    ref = _member_reference(pulses, expected)
    keep = np.flatnonzero(out["mask"])
    assert len(keep) == len(ref) > 0
    assert sum(r["nhits"] for r in ref) > len(ref)          # clusters with several members
    for row, (ev, _), r in zip(keep, expected, ref):
        assert out["ev"][row] == ev
        assert out["nhits"][row] == r["nhits"]
        for name in ("tstart", "tend", "pe_layer", "pe_side"):
            np.testing.assert_allclose(np.asarray(out[name])[row], r[name], rtol=2e-6, atol=1e-5, err_msg=name)
    if compensated:      # the cluster PE is compensated, the member columns are not
        assert np.any(np.asarray(out["pe"])[keep] > np.asarray(out["pe_layer"])[keep].sum(1) + 1.)


def _compensated_bit(setup):
    """The first status bit the finder compensates for (FinderConfig.compensate_status_bits)."""
    cfg = setup[2].finder if setup[2].finder is not None else CO.FinderConfig()
    return int(cfg.compensate_status_bits[0])


@pytest.mark.slow   # its own full-apply compile (thermal_rate=0)
def test_empty_and_malformed_live_lanes(setup):
    cfg = replace(setup[2], sipm=replace(setup[2].sipm, thermal_rate=0.))
    model = adapter(setup, cfg=cfg)
    collection, timing = inputs(active=False)
    collection["columns"]["t0"][:] = np.inf
    collection["columns"]["x0"][:] = np.nan
    out, errors = run(model.apply, collection, timing, model.assets, jax.random.key(81))
    assert not any(errors.values()), errors
    assert all(not table["mask"].any() for table in out.values())
    collection["mask"][0] = True
    out, errors = run(model.apply, collection, timing, model.assets, jax.random.key(81))
    assert errors["crv_input"]
    assert all(not table["mask"].any() for table in out.values())
    collection, timing = inputs()
    collection["columns"]["t0"][:] = np.nan
    out, errors = run(model.apply, collection, timing, model.assets, jax.random.key(81))
    assert not any(errors.values()), errors
    assert all(not table["mask"].any() for table in out.values())


@pytest.mark.slow   # crvfastsim SiPM kernel, tested in the crv suite
def test_shared_optical_dark_pixel_recovery():
    cum = np.ones(1)
    dead = np.zeros(SJ.NP2, bool)
    def simulate(key):
        return SJ.device_sipm(jnp.array([0, 0, 1]), jnp.array([300., 300., 300.]), jnp.ones(3, bool), key,
                             cum, 1, dead, 0., 3., 13.3, 1., .001, 1., 3, 1, 1, 1, 6, 8, 1, 8, 40, 40,
                             pixel_override=jnp.array([50, 50, 50]))
    result = run(simulate, jax.random.key(32))
    np.testing.assert_array_equal(result["fired"][:3], [True, False, True])
    assert not result["overflow"]


@pytest.mark.slow   # charges compile; fold arithmetic per PR: stepgate test
def test_fold_only_after_physical_optics_and_eventlength_independence(setup):
    model = adapter(setup, cfg=replace(setup[2], sipm=replace(setup[2].sipm, thermal_rate=0.)))
    collection, timing = inputs()
    collection["columns"]["t0"][:] = 1690.
    collection["columns"]["t1"][:] = 1805.
    q, errors = run(model.charges, collection, timing, model.assets, jax.random.key(77))
    assert not any(errors.values())
    assert q["mask"].any()
    assert np.all(q["time"][q["mask"]] < 100.)
    timing["event_length"][:] = 1700.
    q2, errors2 = run(model.charges, collection, timing, model.assets, jax.random.key(77))
    for name in q:
        np.testing.assert_array_equal(q[name], q2[name])
    assert not any(errors2.values())


def test_real_v6_optics_asset_resident_smoke(setup):
    asset_dir = os.environ.get("CRVFS_LOOKUP_DIR")
    if not asset_dir:
        pytest.skip("optional physical v6 smoke requires explicit CRVFS_LOOKUP_DIR")
    directory = Path(asset_dir)
    if not all((directory / name).is_file() for name in ("LookupTable_6000_0", "photonMap.root")):
        pytest.skip("physical v6 lookup table and photonMap.root unavailable in CRVFS_LOOKUP_DIR")
    geom, cond, cfg, counters, _, _ = setup
    response = PH.ResponseConfig(sectors={"EX": PH.SectorConfig("6000_0", 0, 39794.)})
    cfg = replace(cfg, response=response, sipm=replace(cfg.sipm, thermal_rate=0.))
    model = D.prepare(geom, cond, cfg, counters, capacity(photons=256),
                      {"6000_0": lookup.load("6000_0", str(directory))}, SI.photon_map(str(directory / "photonMap.root")))
    collection, timing = inputs(rows=1)
    collection["columns"]["edep"][:] = 2.
    q, errors = run(model.charges, collection, timing, model.assets, jax.random.key(231))
    assert not any(errors.values()), errors
    assert q["mask"].sum() > 0
    assert np.all(q["charge"][q["mask"]] > 0)
    assert np.all(np.isfinite(q["time"][q["mask"]]))


def test_reflector_row_geometry_matches_host_optics(setup):
    import pandas as pd
    geom, cond, cfg, counters, tables, pmap = setup
    table = replace(tables["tiny"], reflector=1)
    cfg = replace(cfg, response=replace(cfg.response, sectors={"EX": PH.SectorConfig("tiny", -1, 100.)},
                                       speed_ratio={"EX": .9}, atten_ratio={"EX": 1.1}))
    model = D.prepare(geom, cond, cfg, counters, capacity(), {"tiny": table}, pmap)
    collection, _ = inputs(rows=1)
    columns = collection["columns"]
    columns["y0"][:] = 3.
    columns["y1"][:] = 4.
    columns["z0"][:] = 7.
    columns["z1"][:] = 8.
    frame = pd.DataFrame(columns)
    reference = list(PH.iter_rows(frame, columns["pdg"], geom, cfg.response, {"tiny": table},
                                  cond.deviation, np.random.default_rng(5)))
    assert len(reference) == len(model.blocks) == 2
    for block, (_, expected) in zip(model.blocks, reference):
        fn = lambda c, a, k: model._rows(c, c["bar"], jnp.ones(1, bool), a, block, k)
        actual, channel = run(fn, columns, model.assets, jax.random.key(8))
        for name in ("s", "d", "t0", "t1", "beta", "theta", "dev", "mu", "nsub"):
            np.testing.assert_allclose(actual[name], expected[name], rtol=2e-6, atol=1e-7)
        np.testing.assert_array_equal(channel, expected["chan"])


def test_each_waveform_and_reco_capacity_is_fatal(setup):
    cfg = replace(setup[2], feb_phase_width=0.)
    model = adapter(setup, capacity(charge_clusters=1, charges_per_cluster=1, waveform_samples=12, digis=1,
                                     reco_waveforms=1, reco_samples=12, pulse_rounds=1), cfg=cfg)
    _, timing = inputs(events=1)
    # the first cluster must be synthesised: CrvWaveformsGenerator counts charges (count x template maximum and, from
    # Offline v13_52_00, MaxChargesWithinTimeWindow against minVoltage), so it gets enough charges within a few ns
    tmax = float(np.max(np.asarray(model.assets["template"])))
    n0 = int(np.ceil(model.wcfg.min_voltage / tmax)) + 2
    q = dict(mask=np.ones(n0 + 1, bool), chan=np.r_[np.zeros(n0, int), 4], time=np.r_[300. + .5 * np.arange(n0), 300.],
             charge=np.full(n0 + 1, 100 * model.wcfg.single_pe_reference_charge))
    _, errors = run(model.digis, q, timing, model.assets, jax.random.key(4))
    assert errors["crv_charge_clusters"]
    assert errors["crv_cluster_charges"]
    assert errors["crv_waveform_samples"]
    sample = np.arange(24) * 12.5
    adc = np.rint(100 + PF.gumbel(sample, 400., 75., 19.)).astype(np.int16)
    d = dict(mask=np.ones(3, bool), ev=np.zeros(3, int), bar=np.array([0, 0, 1]), sipm=np.zeros(3, int),
             starttdc=np.array([20, 32, 20]), adc=np.stack([adc[:12], adc[12:], adc[:12]]))
    _, errors = run(model.pulses, d, timing, model.assets)
    assert errors["crv_reco_waveforms"]
    assert errors["crv_reco_samples"]
    assert errors["crv_pulse_rounds"]


@pytest.mark.slow   # dark counts per PR: thermal all-physical test
def test_thermal_physical_readout_not_optical_reflector(setup):
    geom, cond, cfg, counters, tabs, pmap = setup
    counters = {**counters, "crs.sipmsAtSide1EX": False}
    cfg = replace(cfg, sipm=replace(cfg.sipm, thermal_rate=.001))
    model = D.prepare(geom, cond, cfg, counters, capacity(thermal=512), tabs, pmap)
    _, timing = inputs(events=8, active=False)
    dark, overflow = run(model._thermal, timing, model.assets, jax.random.key(717))
    assert not overflow
    assert dark["mask"].any()
    assert np.all(dark["chan"][dark["mask"]] % 2 == 0)


@pytest.mark.slow   # charges compile; dark counts per PR: thermal all-physical test
def test_all_empty_events_still_have_physical_dark_charges(setup):
    model = adapter(setup, capacity(thermal=128))
    collection, timing = inputs(events=4, active=False)
    q, errors = run(model.charges, collection, timing, model.assets, jax.random.key(22))
    assert not any(errors.values())
    assert q["mask"].any()
    assert np.all(q["photon"][q["mask"]] == -1)
    assert np.all((q["time"][q["mask"]] >= 100) & (q["time"][q["mask"]] < 1500))
    assert set(q["chan"][q["mask"]] // CH.CHAN_MULT) == {0, 1, 2, 3}


def _reference_charges(model, rng=None):
    times = np.array([187.5] * 10 + [300.] * 10 + [1490.] * 10 + [310.] * 10)
    labels = np.array([0] * 30 + [CH.CHAN_MULT] * 10)
    charge = np.full(40, model.wcfg.single_pe_reference_charge)
    if rng is not None:
        times = times + rng.random(40) * 6
        charge = charge * (1 + rng.random(40))
    return dict(chan=labels, time=times, charge=charge, mask=np.ones(40, bool))


@pytest.mark.slow   # scatter = dense per PR: the no-charge-capacity scatter test
@pytest.mark.parametrize("noise", [False, True])
def test_scatter_waveform_matches_dense_digis(setup, noise):
    """Opt-in scatter synthesis: same digis as the dense kernel (with and without noise, two events)."""
    cfg = replace(setup[2], feb_phase_width=0., noise=noise)
    dense = adapter(setup, cfg=cfg)
    scatter = adapter(setup, {**capacity(), "waveform": "scatter"}, cfg=cfg)
    assert dense.waveform == "dense" and scatter.waveform == "scatter"
    assert scatter.metadata["waveform"] == "scatter"
    _, timing = inputs(events=2)
    for q in (_reference_charges(dense), _reference_charges(dense, np.random.default_rng(11))):
        a, ea = run(dense.digis, q, timing, dense.assets, jax.random.key(5))
        b, eb = run(scatter.digis, q, timing, scatter.assets, jax.random.key(5))
        assert not any(ea.values()) and not any(eb.values()), (ea, eb)
        assert a["mask"].sum() > 0
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)


def test_scatter_waveform_needs_no_charge_capacity_and_validates_option(setup):
    cfg = replace(setup[2], feb_phase_width=0.)
    dense = adapter(setup, cfg=cfg)
    small = adapter(setup, {**capacity(charges_per_cluster=1), "waveform": "scatter"}, cfg=cfg)
    _, timing = inputs(events=2)
    q = _reference_charges(dense)
    a, _ = run(dense.digis, q, timing, dense.assets, jax.random.key(4))
    b, errors = run(small.digis, q, timing, small.assets, jax.random.key(4))
    assert not any(errors.values()), errors
    assert b["mask"].sum() > 0
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    with pytest.raises(ValueError, match="waveform"):
        adapter(setup, {**capacity(), "waveform": "sparse"})


def test_thermal_counters_hit_only_on_counters_with_steps(setup):
    """thermal_counters="hit" draws thermal noise only on the SiPMs of counters with an in-window step; the default
    draws it on every live SiPM."""
    collection, timing = inputs()
    stepped = {(0, int(b)) for b in collection["columns"]["bar"]}
    geom, cond, cfg, counters, tables, pmap = setup
    noisy = replace(cfg, sipm=replace(cfg.sipm, thermal_rate=1e-2))   # many dark counts per SiPM, both modes
    found = {}
    for mode in ("all", "hit"):
        model = adapter(setup, capacity(thermal=16384, ct1=4096, ct2=1024, ct3=256, thermal_counters=mode), cfg=noisy)
        fn = lambda c, t, a, k, model=model: model.charges(c, t, a, k)
        q, errors = run(fn, collection, timing, model.assets, jax.random.key(29))
        assert not any(errors.values()), [k for k, v in errors.items() if v]
        thermal = q["mask"] & (q["photon"] < 0)
        chan = q["chan"][thermal]
        found[mode] = {(int(c // CH.CHAN_MULT), int(c % CH.CHAN_MULT) // 4) for c in chan}
    assert found["hit"] and found["hit"] <= stepped
    assert found["all"] - stepped
    with pytest.raises(ValueError, match="thermal_counters"):
        adapter(setup, capacity(thermal_counters="some"))


@pytest.mark.parametrize("waveform", ["scatter", "dense"])
def test_exact_restructure_defaults_match_the_full_scans(setup, waveform):
    """digi_starts="rows" and pulse_scan="bounded" (the defaults) give the same kept digis, pulses and clusters as the
    full scans ("dense"), with either waveform synthesis.

    photons 256: the float32 draws (MU2EFS_DEVICE_FLOAT=float32) need more than the helper's 128."""
    collection, timing = inputs()
    timing["event_mask"][1] = False
    outs = {}
    for name, options in (("full", {"digi_starts": "dense", "pulse_scan": "dense"}), ("default", {}),
                          ("explicit", {"digi_starts": "rows", "pulse_scan": "bounded"})):
        model = adapter(setup, capacity(waveform=waveform, photons=256, **options))
        assert (model.digi_mode, model.pulse_mode) == (("dense", "dense") if name == "full" else ("rows", "bounded"))
        out, errors = run(model.apply, collection, timing, model.assets, jax.random.key(23))
        assert not any(errors.values()), [k for k, v in errors.items() if v]
        outs[name] = out
    for other in ("default", "explicit"):
        for table, cols in outs["full"].items():
            mask = cols["mask"]
            assert mask.sum() > 0, table
            np.testing.assert_array_equal(outs[other][table]["mask"], mask, err_msg=table)
            for col, value in cols.items():
                np.testing.assert_array_equal(outs[other][table][col][mask], value[mask], err_msg=f"{table}/{col}")
    with pytest.raises(ValueError, match="digi_starts"):
        adapter(setup, capacity(digi_starts="sparse"))


def test_coincidence_slot_tiers_default(monkeypatch):
    """COINC_K_TIERS None: the slot-count tiers on the CPU backend and in the float64 CRV on a GPU; the single slot
    count in float32 on a GPU; () off everywhere, an explicit tuple everywhere."""
    from crvfastsim.reco import coinc_jax as CJ
    from mu2efastsim import precision as dprec
    monkeypatch.setattr(D, "COINC_K_TIERS", None)
    for backend, single, expected in (("cpu", True, CJ.K_TIERS), ("cpu", False, CJ.K_TIERS),
                                      ("gpu", False, CJ.K_TIERS), ("gpu", True, None)):
        monkeypatch.setattr(D.jax, "default_backend", lambda backend=backend: backend)
        monkeypatch.setattr(D.dprec, "SINGLE", single)
        assert D._coinc_k_tiers() == expected, (backend, single)
    monkeypatch.setattr(D, "COINC_K_TIERS", ())
    assert D._coinc_k_tiers() is None
    monkeypatch.setattr(D, "COINC_K_TIERS", (8, 16))
    assert D._coinc_k_tiers() == (8, 16)
    assert dprec is D.dprec


def _charges_report(model):
    def charges(collection, timing, assets, key):
        return model.charges(collection, timing, assets, key, report=True, block_usage=True)
    return charges


def test_photon_blocks_match_shared_buffers(setup):
    """photon_blocks: per-block arrival buffers sized to the demand give the same charges (every fired charge, in
    order) and the same digis, pulses and clusters as the shared buffer; the shared buffer stays the default."""
    cap = capacity(photons=256)   # float32 draws of these inputs need more than 128 arrival slots
    dense = adapter(setup, cap)
    assert dense.photon_blocks == () and "photon_blocks" not in dense.metadata
    collection, timing = inputs()   # the default rows fit the default buffers (more rows overflow the crosstalk ones)
    key = jax.random.key(23)
    kq = jax.random.split(key)[0]   # the key apply() gives the charges stage: the demand below is apply()'s too
    args = collection, timing, dense.assets, key
    q0, e0 = run(_charges_report(dense), collection, timing, dense.assets, kq)
    assert not any(e0.values()), e0
    sub, arr = np.asarray(q0["usage"]["substeps_blocks"]), np.asarray(q0["usage"]["photons_blocks"])
    assert sub.shape == arr.shape == (len(dense.blocks),) and arr.sum() > 0
    assert sub.max() == q0["usage"]["substeps"] and arr.max() == q0["usage"]["photons"]
    blocks = [max(int(a), 1) for a in arr]        # exactly the demand: the tightest fit
    assert any(b < cap["photons"] for b in blocks)
    tight = adapter(setup, {**cap, "photon_blocks": blocks})
    assert tight.metadata["photon_blocks"] == blocks
    q1, e1 = run(_charges_report(tight), collection, timing, tight.assets, kq)
    assert not any(e1.values()), e1
    n = int(q0["mask"].sum())
    assert n > 0 and int(q1["mask"].sum()) == n
    for name in ("chan", "time", "charge", "pe", "photon"):
        np.testing.assert_array_equal(q1[name][:n], q0[name][:n], err_msg=name)
    out0, err0 = run(dense.apply, *args)
    out1, err1 = run(tight.apply, *(collection, timing, tight.assets, key))
    assert not any(bool(v) for v in err0.values()) and not any(bool(v) for v in err1.values()), (err0, err1)
    for a, b in zip(jax.tree_util.tree_leaves(out0), jax.tree_util.tree_leaves(out1)):
        np.testing.assert_array_equal(a, b)


def test_photon_blocks_flag_overflow_and_validate(setup):
    collection, timing = inputs()
    cap = capacity(photons=256)
    dense = adapter(setup, cap)
    nblocks = len(dense.blocks)
    kq = jax.random.split(jax.random.key(23))[0]
    _, errors = run(dense.charges, collection, timing, dense.assets, kq)
    assert not errors["crv_photons"]                # the shared buffer fits: the flag below comes from photon_blocks
    small = adapter(setup, {**cap, "photon_blocks": [1] * nblocks})
    _, errors = run(small.charges, collection, timing, small.assets, kq)
    assert errors["crv_photons"] and not errors["crv_substeps"]
    for bad in ([1] * (nblocks + 1), [cap["photons"] + 1] * nblocks, [0] * nblocks, [1.0] * nblocks, [[1, 1]] * nblocks,
                []):
        with pytest.raises(ValueError, match="photon_blocks"):
            adapter(setup, {**cap, "photon_blocks": bad})


def test_binomial_option_default_and_validation(setup):
    """binomial "jax" is the default and changes nothing (no metadata entry, the same outputs); substep_blocks needs
    binomial "stable"."""
    cap = capacity(photons=256)
    dense, explicit = adapter(setup, cap), adapter(setup, {**cap, "binomial": "jax"})
    assert dense.binomial == explicit.binomial == "jax" and "binomial" not in dense.metadata
    collection, timing = inputs()
    key = jax.random.key(23)
    out0, err0 = run(dense.apply, collection, timing, dense.assets, key)
    out1, err1 = run(explicit.apply, collection, timing, explicit.assets, key)
    assert "binomial" not in explicit.metadata and explicit.metadata == dense.metadata
    assert not any(bool(v) for v in err0.values()) and not any(bool(v) for v in err1.values()), (err0, err1)
    for a, b in zip(jax.tree_util.tree_leaves(out0), jax.tree_util.tree_leaves(out1)):
        np.testing.assert_array_equal(a, b)
    nblocks = len(dense.blocks)
    with pytest.raises(ValueError, match="binomial"):
        adapter(setup, {**cap, "binomial": "numpy"})
    with pytest.raises(ValueError, match="substep_blocks needs binomial 'stable'"):
        adapter(setup, {**cap, "substep_blocks": [1] * nblocks})
    for bad in ([1] * (nblocks + 1), [cap["substeps"] + 1] * nblocks, [0] * nblocks, [1.0] * nblocks, []):
        with pytest.raises(ValueError, match="substep_blocks"):
            adapter(setup, {**cap, "binomial": "stable", "substep_blocks": bad})


def test_pulse_model_option_default_and_validation(setup):
    """pulse_model "fit" is the default and changes nothing (no metadata entry, the same outputs); "closed_form" is
    recorded in the metadata, leaves the digis unchanged and changes the reco pulses; other names are refused.

    photons 256: the float32 draws (MU2EFS_DEVICE_FLOAT=float32) need more than the helper's 128."""
    cap = capacity(photons=256)
    dense, explicit = adapter(setup, cap), adapter(setup, {**cap, "pulse_model": "fit"})
    closed = adapter(setup, {**cap, "pulse_model": "closed_form"})
    assert dense.pulse_model == explicit.pulse_model == "fit" and "pulse_model" not in dense.metadata
    assert explicit.metadata == dense.metadata
    assert closed.pulse_model == "closed_form" and closed.metadata["pulse_model"] == "closed_form"
    collection, timing = inputs()
    key = jax.random.key(23)
    outs = []
    for i, model in enumerate((dense, explicit, closed)):
        out, err = run(model.apply, collection, timing, model.assets, key)
        assert not any(bool(v) for v in err.values()), (i, model.pulse_model, [name for name, v in err.items() if v])
        outs.append(out)
    for a, b in zip(jax.tree_util.tree_leaves(outs[0]), jax.tree_util.tree_leaves(outs[1])):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(jax.tree_util.tree_leaves(outs[0]["digis"]), jax.tree_util.tree_leaves(outs[2]["digis"])):
        np.testing.assert_array_equal(a, b)
    assert outs[0]["pulses"]["mask"].sum() > 0
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(outs[0]["pulses"]),
                                                        jax.tree_util.tree_leaves(outs[2]["pulses"])))
    with pytest.raises(ValueError, match="pulse_model"):
        adapter(setup, {**cap, "pulse_model": "gauss"})


def test_sipm_model_expected_option(setup):
    """sipm_model "pixel" is the default and changes nothing (no metadata entry, the same outputs); "expected" (an
    approximation) is recorded in the metadata, gives each fired hit charge capacitance x overvoltage x PE with PE >= 1
    and no SiPM overflow, runs the whole chain, and keeps the total PE of the pixel model within its statistics (no
    saturation at these occupancies); other names are refused.

    photons 512: the helper's 128 overflows on some of the keys drawn here, in both dtypes."""
    cap = capacity(photons=512)
    dense, explicit = adapter(setup, cap), adapter(setup, {**cap, "sipm_model": "pixel"})
    approx = adapter(setup, {**cap, "sipm_model": "expected"})
    assert dense.sipm_model == explicit.sipm_model == "pixel" and "sipm_model" not in dense.metadata
    assert explicit.metadata == dense.metadata and "sipm_live" not in dense.assets
    assert approx.metadata["sipm_model"] == "expected"
    live = np.asarray(approx.assets["sipm_live"])
    assert live.shape == (2,) and np.all((live > 0.5) & (live <= 1))
    collection, timing = inputs()
    key = jax.random.key(29)
    outs = []
    for model in (dense, explicit, approx):
        out, err = run(model.apply, collection, timing, model.assets, key)
        assert not any(bool(v) for v in err.values()), err
        outs.append(out)
    for a, b in zip(jax.tree_util.tree_leaves(outs[0]), jax.tree_util.tree_leaves(outs[1])):
        np.testing.assert_array_equal(a, b)
    assert outs[2]["digis"]["mask"].sum() > 0 and outs[2]["pulses"]["mask"].sum() > 0
    s = setup[2].sipm
    totals = [0.0, 0.0]
    for i, model in enumerate((dense, approx)):
        for seed in range(8):   # one program per model: the key is an argument
            q, err = run(model.charges, collection, timing, model.assets, jax.random.key(31 + seed))
            assert not any(bool(v) for v in err.values()), err
            m = q["mask"]
            totals[i] += float(q["pe"][m].sum())
            if model is approx:
                assert np.all(q["pe"][m] >= 1)
                np.testing.assert_allclose(q["charge"][m], s.capacitance * s.overvoltage * q["pe"][m], rtol=1e-5)
    assert totals[0] > 50, totals
    assert abs(totals[1] / totals[0] - 1) < 0.3, totals
    with pytest.raises(ValueError, match="sipm_model"):
        adapter(setup, {**cap, "sipm_model": "mean"})


def test_substep_blocks_flag_overflow(setup):
    """substep_blocks one below a block's demand flags crv_substeps (the shared buffer does not)."""
    cap = capacity(photons=256, binomial="stable")
    dense = adapter(setup, cap)
    collection, timing = inputs()
    kq = jax.random.split(jax.random.key(23))[0]
    q0, e0 = run(_charges_report(dense), collection, timing, dense.assets, kq)
    assert not any(e0.values()), e0
    demand = [int(s) for s in np.asarray(q0["usage"]["substeps_blocks"])]
    assert max(demand) >= 2
    short = adapter(setup, {**cap, "substep_blocks": [max(d - 1, 1) for d in demand]})
    _, errors = run(short.charges, collection, timing, short.assets, kq)
    assert errors["crv_substeps"]


def test_stable_binomial_substep_blocks_match_shared_buffers(setup, fresh_jax):
    """binomial "stable": per-block substep and arrival buffers sized to the demand give the same charges, digis,
    pulses and clusters as the shared buffers (the stable draws do not depend on the buffer size); the stable stream
    differs from the default one."""
    cap = {**capacity(photons=256), "binomial": "stable"}
    dense = adapter(setup, cap)
    assert dense.metadata["binomial"] == "stable"
    collection, timing = inputs()
    key = jax.random.key(23)
    kq = jax.random.split(key)[0]   # the key apply() gives the charges stage
    q0, e0 = run(_charges_report(dense), collection, timing, dense.assets, kq)
    assert not any(e0.values()), e0
    sub, arr = np.asarray(q0["usage"]["substeps_blocks"]), np.asarray(q0["usage"]["photons_blocks"])
    sblocks, pblocks = [max(int(s), 1) for s in sub], [max(int(a), 1) for a in arr]
    assert any(b < cap["substeps"] for b in sblocks) and any(b < cap["photons"] for b in pblocks)
    tight = adapter(setup, {**cap, "substep_blocks": sblocks, "photon_blocks": pblocks})
    assert tight.metadata["substep_blocks"] == sblocks
    q1, e1 = run(_charges_report(tight), collection, timing, tight.assets, kq)
    assert not any(e1.values()), e1
    n = int(q0["mask"].sum())
    assert n > 0 and int(q1["mask"].sum()) == n
    for name in ("chan", "time", "charge", "pe", "photon"):
        np.testing.assert_array_equal(q1[name][:n], q0[name][:n], err_msg=name)
    out0, err0 = run(dense.apply, collection, timing, dense.assets, key)
    out1, err1 = run(tight.apply, collection, timing, tight.assets, key)
    assert not any(bool(v) for v in err0.values()) and not any(bool(v) for v in err1.values()), (err0, err1)
    for a, b in zip(jax.tree_util.tree_leaves(out0), jax.tree_util.tree_leaves(out1)):
        np.testing.assert_array_equal(a, b)
    default = adapter(setup, capacity(photons=256))
    qd, ed = run(_charges_report(default), collection, timing, default.assets, kq)
    assert not any(ed.values()), ed
    nd = int(qd["mask"].sum())
    # every fired charge carries the same per-PE value: the streams differ in what was drawn (times, photons)
    assert nd != n or not all(np.array_equal(np.asarray(qd[name][:n]), np.asarray(q0[name][:n]))
                              for name in ("time", "photon"))


def test_sipm_input_compact_validation_and_default(setup):
    """sipm_input "padded" is the default (no metadata entry); "compact" needs the capacity sipm_inputs, which the
    padded input refuses."""
    cap = capacity(photons=256)
    dense = adapter(setup, cap)
    assert dense.sipm_input == "padded" and "sipm_input" not in dense.metadata and "sipm_inputs" not in dense.metadata
    compact = adapter(setup, {**cap, "sipm_input": "compact", "sipm_inputs": 512})
    assert compact.metadata["sipm_input"] == "compact" and compact.metadata["sipm_inputs"] == 512
    with pytest.raises(ValueError, match="sipm_input"):
        adapter(setup, {**cap, "sipm_input": "dense"})
    for bad in (None, 0, -1, 1.0, "512"):
        extra = {} if bad is None else {"sipm_inputs": bad}
        with pytest.raises(ValueError, match="sipm_inputs"):
            adapter(setup, {**cap, "sipm_input": "compact", **extra})
    with pytest.raises(ValueError, match="sipm_inputs is only used"):
        adapter(setup, {**cap, "sipm_inputs": 512})


def test_sipm_input_compact_does_not_depend_on_capacities(setup, fresh_jax):
    """sipm_input "compact": the charges, digis, pulses and clusters do not depend on the shared photons, thermal,
    cross-talk and pixel-table capacities, on photon_blocks, on substeps (binomial "stable") or on sipm_inputs (any
    sizes that hold the call). A higher thermal rate and cross-talk probability make sure thermal and cross-talk hits
    are there to be moved. Control: the same two sizes change the padded input's outputs."""
    geom, cond, cfg, counters, tables, pmap = setup
    cfg = replace(cfg, sipm=replace(cfg.sipm, thermal_rate=1e-3, cross_talk=0.2))
    # cross-talk candidate and pixel-stream buffers sized for cross_talk 0.2 on 1024 SiPM inputs (an overflow fails)
    base = {**capacity(photons=256, thermal=256, ct1=1024, ct2=512, ct3=256, pixel_short=16, pixel_long_streams=16,
                       pixel_long_hits=64), "binomial": "stable",
            "sipm_input": "compact", "sipm_inputs": 1024}
    small = adapter(setup, base, cfg=cfg)
    collection, timing = inputs()
    key = jax.random.key(23)
    kq = jax.random.split(key)[0]
    q0, e0 = run(_charges_report(small), collection, timing, small.assets, kq)
    assert not any(e0.values()), e0
    used = int(q0["usage"]["sipm_inputs"])
    assert 0 < used <= 1024
    n = int(q0["mask"].sum())
    assert n > 0 and np.any(np.asarray(q0["photon"])[:n] == -1)        # fired thermal hits
    _, ect = run(adapter(setup, {**base, "ct1": 1}, cfg=cfg).charges, collection, timing, small.assets, kq)
    assert ect["crv_sipm_candidates"]                                   # cross-talk candidates are there
    blocks = [max(int(a), 1) for a in np.asarray(q0["usage"]["photons_blocks"])]
    larger = {"photons": 512, "thermal": 512, "ct1": 2048, "ct2": 1024, "ct3": 512, "pixel_short": 32,
              "pixel_long_streams": 32, "pixel_long_hits": 128, "substeps": 2 * base["substeps"]}
    big = adapter(setup, {**base, **larger, "sipm_inputs": 2048}, cfg=cfg)
    tight = adapter(setup, {**base, "photon_blocks": blocks, "sipm_inputs": used}, cfg=cfg)
    for other in (big, tight):
        q1, e1 = run(_charges_report(other), collection, timing, other.assets, kq)
        assert not any(e1.values()), e1
        assert int(q1["mask"].sum()) == n and int(q1["usage"]["sipm_inputs"]) == used
        for name in ("chan", "time", "charge", "pe", "photon"):
            np.testing.assert_array_equal(q1[name][:n], q0[name][:n], err_msg=name)
    out0, err0 = run(small.apply, collection, timing, small.assets, key)
    assert not any(bool(v) for v in err0.values()), err0
    for other in (big, tight):
        out1, err1 = run(other.apply, collection, timing, other.assets, key)
        assert not any(bool(v) for v in err1.values()), err1
        for a, b in zip(jax.tree_util.tree_leaves(out0), jax.tree_util.tree_leaves(out1)):
            np.testing.assert_array_equal(a, b)
    padded = {k: v for k, v in base.items() if k not in ("sipm_input", "sipm_inputs")}
    outs = []
    for caps in (padded, {**padded, **larger}):
        model = adapter(setup, caps, cfg=cfg)
        q, err = run(model.charges, collection, timing, model.assets, kq)
        assert not any(bool(v) for v in err.values()), err
        outs.append(q)
    a, b = outs
    n0, n1 = int(np.asarray(a["mask"]).sum()), int(np.asarray(b["mask"]).sum())
    assert n0 != n1 or any(not np.array_equal(np.asarray(a[c])[:n0], np.asarray(b[c])[:n0])
                           for c in ("chan", "time", "charge"))


def test_sipm_input_compact_flags_overflow(setup):
    """One slot fewer than the live hits flags crv_sipm_inputs; the padded input has no such flag."""
    cap = {**capacity(photons=256), "sipm_input": "compact", "sipm_inputs": 512}
    model = adapter(setup, cap)
    collection, timing = inputs()
    kq = jax.random.split(jax.random.key(23))[0]
    q, errors = run(_charges_report(model), collection, timing, model.assets, kq)
    assert not errors["crv_sipm_inputs"]
    used = int(q["usage"]["sipm_inputs"])
    short = adapter(setup, {**cap, "sipm_inputs": used - 1})
    _, errors = run(short.charges, collection, timing, short.assets, kq)
    assert errors["crv_sipm_inputs"]
    padded = adapter(setup, capacity(photons=256))
    _, errors = run(padded.charges, collection, timing, padded.assets, kq)
    assert "crv_sipm_inputs" not in errors


def test_sipm_input_compact_same_law_as_padded(setup):
    """The compact input is another stream of the same law. Under one key both inputs get the same photons (only the
    SiPM draws differ), so the test is paired per key: the fired charges, their summed PE, the fired thermal hits and
    the mean PE per fired charge agree within statistics of the per-key differences."""
    cap = capacity(photons=256)
    padded, compact = adapter(setup, cap), adapter(setup, {**cap, "sipm_input": "compact", "sipm_inputs": 512})
    collection, timing = inputs()
    stats = {}
    for name, model in (("padded", padded), ("compact", compact)):
        rows = []
        for seed in range(24):
            q, e = run(model.charges, collection, timing, model.assets, jax.random.key(1000 + seed))
            assert not any(e.values()), e
            m = np.asarray(q["mask"])
            pe = np.asarray(q["pe"])[m]
            rows.append((m.sum(), pe.sum(), (np.asarray(q["photon"])[m] == -1).sum(), pe.mean() if m.any() else 0.))
        stats[name] = np.array(rows, float)
    assert stats["padded"][:, 0].min() > 0
    d = stats["compact"] - stats["padded"]
    for i, what in enumerate(("fired", "pe", "thermal", "pe per fired")):
        err = d[:, i].std(ddof=1) / np.sqrt(len(d))
        assert abs(d[:, i].mean()) < 4 * err + 1e-9, (what, d[:, i].mean(), err)


def test_sipm_input_compact_empty_batch(setup):
    """An all-empty batch under the compact input: no flag, and only thermal hits (photon -1) can fire."""
    model = adapter(setup, {**capacity(photons=256), "sipm_input": "compact", "sipm_inputs": 512})
    collection, timing = inputs(active=False)
    q, errors = run(_charges_report(model), collection, timing, model.assets, jax.random.key(5))
    assert not any(errors.values()), errors
    m = np.asarray(q["mask"])
    assert np.all(np.asarray(q["photon"])[m] == -1)
    assert int(q["usage"]["sipm_inputs"]) <= model.capacities["thermal"]
