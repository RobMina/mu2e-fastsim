"""Traced response arrays of the device chains (device_chain.TRACED_RESPONSE): the chain is compiled once and takes
other response values (``arrays=``) without recompiling, the default call equals the explicit one and the response
as compile-time constants bit for bit, and the cluster energies have a gradient with respect to adc2mev."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from calofastsim import device_chain as dc  # noqa: E402
from calofastsim.readout import PropagationTable, ReadoutConfig  # noqa: E402
from test_device_chain import _geom, _grid, _pulse, _sim, _timing  # noqa: E402

CAPS = dc.Caps(events=8, steps=128, photoelectrons=1 << 18, rows=128, digis=128, digi_length=64, hits=128,
               event_hits=32, rounds=6)
KEY = jax.random.PRNGKey(4)


def _setup(ro=ReadoutConfig(), pbt_reco_sigma=0.5):
    """A response with a travel-time table, a noise waveform and nonzero LRU slopes, and six events of steps in a few
    neighbouring crystals each (as test_device_chain's steps-chain tests), on the device."""
    pos, disk = _grid()
    rng = np.random.default_rng(3)
    sim = _sim(len(disk))
    sim["lru"] = rng.uniform(-0.1, 0.1, len(disk)).astype(np.float32)
    table = PropagationTable(np.array([[0.5, 1.0]], np.float32), np.array([0.5, 1.5], np.float32), np.float32(400.0))
    noise = np.random.default_rng(2).normal(12.0, 1.0, 20000)
    resp = dc.pack_response(sim, _pulse(), noise, table, _geom(pos, disk), ro_cfg=ro, pbt_reco_sigma=pbt_reco_sigma)
    n_ev, per = 6, 12
    ev = np.repeat(np.arange(n_ev), per)
    seedc = rng.integers(0, len(disk), n_ev)
    near = np.argsort(np.linalg.norm(pos[None, :, :] - pos[seedc][:, None, :], axis=2), axis=1)[:, :5]
    steps = {"event": ev, "crystal": near[ev, rng.integers(0, 5, ev.size)],
             "energy_g4": rng.uniform(0.5, 25, ev.size).astype(np.float32),
             "energy_birks": rng.uniform(0.5, 25, ev.size).astype(np.float32),
             "time": rng.uniform(600, 1400, n_ev)[ev] + rng.uniform(0, 1.5, ev.size),
             "z_local": rng.uniform(5, 195, ev.size).astype(np.float32)}
    t = dc.entries_batch({k: np.zeros((0, 3) if k in ("position", "direction") else 0) for k in
                          ("energy", "cosine", "radius", "disk", "time", "position", "direction")},
                         _timing(n_ev), np.zeros(0, int), CAPS.events)[1]
    dev = lambda d: {k: jnp.asarray(v) for k, v in d.items()}  # noqa: E731
    return resp, dev(dc.steps_batch(steps, CAPS.steps)), dev(t)


def _host(out):
    return jax.tree_util.tree_map(np.asarray, out)


def test_traced_response_equals_compile_time_constants():
    """Everything random on (photon statistics, travel time, noise, bunch-time smear), waveform response: the chain
    with the response arrays as arguments gives the same clusters, hits and counts, bit for bit, as the same stages
    jitted with the response closed over (compile-time constants, the chain before the arrays were traced), and the
    default call equals the call with ``resp.arrays`` passed explicitly."""
    resp, steps, t = _setup()
    chain = dc.make_steps_chain(resp, CAPS, digi_response="waveform", shape=True)

    def constants(steps, t, key):          # make_steps_chain's waveform path with ``resp`` closed over
        k_pe, k_digi, k_pbt = jax.random.split(key, 3)
        steps = dict(steps, event=steps["event"].astype(jnp.int64), crystal=steps["crystal"].astype(jnp.int64))
        n = steps["event"].shape[0]
        ok = steps["crystal"] >= 0
        st = dict(row=jnp.arange(n), time=steps["time"], energy_g4=steps["energy_g4"],
                  energy_birks=steps["energy_birks"], valid=ok)
        ev, sipm, pe_t, w, pe_ok, _ = dc.photoelectrons(resp, {"event": steps["event"]}, t, st, steps["crystal"],
                                                        steps["z_local"], ok, k_pe, CAPS.photoelectrons)
        dg, _ = dc.digitise(resp, t, ev, sipm, pe_t, w, pe_ok, k_digi, CAPS)
        hits, _, _ = dc.fit_and_hits(resp, t, dg, dc._smeared_pbt(resp, t, k_pbt), CAPS)
        cl, _ = dc.clusters(resp, hits, CAPS.events, CAPS, True)
        return cl, hits, jnp.sum(jnp.where(pe_ok, w, 0.0)), jnp.sum(dg["ok"])

    ref_cl, ref_hits, ref_pe, ref_digis = _host(jax.jit(constants, compiler_options=dc.COMPILER_OPTIONS)(steps, t, KEY))
    out = _host(chain(steps, t, KEY))
    explicit = _host(chain(steps, t, KEY, arrays={k: resp.arrays[k] for k in dc.TRACED_RESPONSE}))
    assert chain.jitted._cache_size() == 1
    assert out["clusters"]["valid"].sum() > 0 and out["stats"]["digis"] > 0
    for k, v in ref_cl.items():
        np.testing.assert_array_equal(out["clusters"][k], v, err_msg=k)
    for k in ("e", "event", "ok"):
        np.testing.assert_array_equal(out["hits"][k], ref_hits[k], err_msg=k)
    assert out["stats"]["photoelectrons"] == ref_pe and out["stats"]["digis"] == ref_digis
    for a, b in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(explicit)):
        np.testing.assert_array_equal(a, b)


def test_other_response_values_reuse_the_compiled_chain():
    """Deterministic photoelectron counts: yields x 1.1 and adc2mev x 0.9 (one given as a float64 NumPy array, cast to
    the packed float32) run on the one compiled program; more photoelectrons with the larger yields, and with the
    smaller adc2mev the same digis and every hit energy scaled by 0.9."""
    resp, steps, t = _setup(ReadoutConfig(pe_stat=False, travel=False), pbt_reco_sigma=0.0)
    chain = dc.make_steps_chain(resp, CAPS, digi_response="waveform", shape=True)
    base = _host(chain(steps, t, KEY))
    assert chain.jitted._cache_size() == 1
    more = _host(chain(steps, t, KEY, arrays={"yields": np.asarray(resp.arrays["yields"], np.float64) * 1.1}))
    less = _host(chain(steps, t, KEY, arrays={"adc2mev": resp.arrays["adc2mev"] * 0.9}))
    both = _host(chain(steps, t, KEY, arrays={"yields": resp.arrays["yields"] * 1.1,
                                              "adc2mev": resp.arrays["adc2mev"] * 0.9}))
    assert chain.jitted._cache_size() == 1          # no new compilation for other values
    pe0 = base["stats"]["photoelectrons"]
    assert pe0 > 0 and 1.05 < more["stats"]["photoelectrons"] / pe0 < 1.15
    assert both["stats"]["photoelectrons"] == more["stats"]["photoelectrons"]
    assert less["stats"]["digis"] == base["stats"]["digis"] and less["stats"]["hits"] == base["stats"]["hits"]
    ok = base["hits"]["ok"]
    assert ok.sum() > 0
    np.testing.assert_array_equal(less["hits"]["ok"], ok)
    np.testing.assert_allclose(less["hits"]["e"][ok], 0.9 * base["hits"]["e"][ok], rtol=2e-6)
    e0 = base["clusters"]["energy"][base["clusters"]["valid"]].sum()
    assert less["clusters"]["energy"][less["clusters"]["valid"]].sum() < e0


def test_arrays_refuses_static_and_misshapen_entries():
    """Static entries (dz, disk, neighbors), unknown names and other shapes are refused before anything compiles."""
    resp, steps, t = _setup()
    chain = dc.make_steps_chain(resp, CAPS, digi_response="waveform")
    for bad in ({"dz": 2.0}, {"neighbors": resp.arrays["neighbors"]}, {"yield": resp.arrays["yields"]}):
        with pytest.raises(ValueError, match="not traced response arrays"):
            chain(steps, t, KEY, arrays=bad)
    with pytest.raises(ValueError, match="shape"):
        chain(steps, t, KEY, arrays={"yields": np.ones(3)})
    assert chain.jitted._cache_size() == 0
    assert set(dc.response_arrays(resp)) == set(dc.TRACED_RESPONSE)
    assert not {"dz", "disk", "neighbors"} & set(dc.TRACED_RESPONSE)


def test_cluster_energy_gradient_with_respect_to_adc2mev():
    """jax.grad of the summed cluster energy of the waveform chain with respect to adc2mev: finite, nonzero only on
    SiPMs that have reconstructed digis, and (the energies are homogeneous of degree one in adc2mev: hit energies are
    weighted means of amplitude x adc2mev with weights 1 / (amplitude error x adc2mev)^2) its contraction with adc2mev
    equals the summed energy. The photoelectron counts and digis are integers: no gradient reaches the yields."""
    resp, steps, t = _setup(ReadoutConfig(pe_stat=False, travel=False), pbt_reco_sigma=0.0)
    chain = dc.make_steps_chain(resp, CAPS, digi_response="waveform")
    a0 = resp.arrays["adc2mev"]
    full = dc.response_arrays(resp)

    def energy(cl):
        return jnp.sum(jnp.where(cl["valid"], cl["energy"], 0.0))

    def total(a):            # the chain's function before its jit, differentiated under one top-level jit
        return energy(chain.fun(dict(full, adc2mev=a), steps, t, KEY, None)["clusters"])

    value, g = jax.jit(jax.value_and_grad(total), compiler_options=dc.COMPILER_OPTIONS)(a0)
    value, g = float(value), np.asarray(g)
    assert value > 0 and np.all(np.isfinite(g)) and np.any(g > 0)
    plain = float(energy(chain(steps, t, KEY)["clusters"]))
    np.testing.assert_allclose(value, plain, rtol=1e-12)   # the gradient's forward pass: the plain call
    np.testing.assert_allclose(float(np.dot(np.asarray(a0), g)), value, rtol=1e-5)
    digi_sipms = np.unique(np.asarray(steps["crystal"])[np.asarray(steps["crystal"]) >= 0])
    assert set(np.flatnonzero(g) // 2) <= set(digi_sipms.tolist())


def test_parametric_chain_takes_only_the_arrays_it_reads():
    """The parametric hit response (the default) reads lru, position and front_face only: the waveform-response keys
    (yields, ADC scales, noise, pulse, travel table) are refused instead of ignored, before anything compiles, and an
    LRU replacement runs on the one compiled program and changes the hit energies."""
    resp, steps, t = _setup()
    chain = dc.make_steps_chain(resp, CAPS, shape=True)
    for bad in ({"adc2mev": resp.arrays["adc2mev"]}, {"yields": resp.arrays["yields"]},
                {"lru": resp.arrays["lru"], "noise": resp.arrays["noise"]}):
        with pytest.raises(ValueError, match="not read by this chain"):
            chain(steps, t, KEY, arrays=bad)
    assert chain.jitted._cache_size() == 0
    assert set(dc.PARAMETRIC_RESPONSE) < set(dc.TRACED_RESPONSE)
    base = _host(chain(steps, t, KEY))
    same = _host(chain(steps, t, KEY, arrays={"lru": resp.arrays["lru"]}))
    flat = _host(chain(steps, t, KEY, arrays={"lru": np.zeros_like(resp.arrays["lru"])}))
    assert chain.jitted._cache_size() == 1
    ok = base["hits"]["ok"]
    assert ok.sum() > 0
    np.testing.assert_array_equal(same["hits"]["e"], base["hits"]["e"])
    assert not np.allclose(flat["hits"]["e"][ok], base["hits"]["e"][ok])
