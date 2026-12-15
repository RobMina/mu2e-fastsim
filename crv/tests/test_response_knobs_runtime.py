"""The CRV sampled device response's physics knobs are runtime data, not compile-time constants.

photon_yield_scale (and the per-channel deviation) enter the host-built rows as ``dev``, the attenuation and speed
ratios as ``mu`` and the ``t0`` / ``t1`` rows, and the SiPM overvoltage, time constant, p1, p2, capacitance and
cross-talk are traced arguments of the SiPM kernel. Sweeping them on a fixed input reuses every compiled kernel of
device.response and resident.charges, as long as the static capacities they size (the photon and arrival buckets of
the expected counts, the SiPM cross-talk candidate buffers of q_crosstalk) stay the same, which the tiny input here
guarantees (asserted below). Synthetic tables and steps of test_resident_response (no Mu2e-internal assets)."""
from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from crvfastsim import chain, readout  # noqa: E402
from crvfastsim.response import device, photons_jax, resident, sipm_jax  # noqa: E402
from test_resident_response import SEED, setup as _resident_setup  # noqa: E402

PMAP = np.ones((40, 40))


def _setup():
    """One event of one step per bar with a quarter of test_resident_response's deposit: a few hundred photons, so
    every photon, arrival and SiPM buffer sits at its floor bucket for all the knob values below."""
    geom, cfg, tabs, steps, pdg, cond = _resident_setup(events=1)
    steps = steps.assign(edep=0.001)
    return geom, cfg, tabs, steps, pdg, cond


def _configs(cfg, geom):
    names = list(geom.sector_names)
    light = replace(cfg, response=replace(cfg.response, photon_yield_scale=0.5,
                                          atten_ratio={n: 0.9 for n in names}))
    speed = replace(cfg, response=replace(cfg.response, speed_ratio={n: 0.8 for n in names}))
    sipm = replace(cfg, sipm=replace(cfg.sipm, overvoltage=3.3, time_constant=15.0, p1=0.62, p2=2.8,
                                     capacitance=9.5e-14, cross_talk=0.038))
    # the cross-talk candidate buffers are capacities sized from q_crosstalk: the same at the floor photon bucket
    for n in (1, sipm_jax.MIN_BUCKET):
        assert sipm_jax.device_buckets(n, sipm.sipm)[:3] == sipm_jax.device_buckets(n, cfg.sipm)[:3]
    return {"base": cfg, "light": light, "speed": speed, "sipm": sipm}


def _sizes(kernels):
    return {name: getattr(f, "jitted", f)._cache_size() for name, f in kernels.items()}


def _device_run(geom, cfg, tabs, steps, pdg, cond):
    rng, key = np.random.default_rng(SEED), jax.random.PRNGKey(SEED)
    r = device.response(steps, pdg, geom, cfg.response, cfg.sipm, tabs, cond.deviation,
                        readout.effective_status(cond), chain.event_key(steps), rng, key, PMAP)
    return device.to_host(r)


def _resident_run(geom, cfg, tabs, steps, pdg, cond):
    rng, key = np.random.default_rng(SEED), jax.random.PRNGKey(SEED)
    return resident.charges(steps, pdg, geom, cond, cfg, rng, key, tabs, PMAP, readout.effective_status(cond),
                            chain.event_key(steps), chain.CHAN_MULT, {})


def _check_follows_knobs(out, cfgs):
    """Each knob moves the output its way: fewer photoelectrons with a smaller photon_yield_scale, later hits with a
    slower signal speed (the extra delay grows with the distance to the SiPM end), and charge / PE = capacitance x
    overvoltage."""
    base = out["base"]
    assert len(base["time"]) > 20
    assert out["light"]["pe"].sum() < 0.85 * base["pe"].sum()
    assert out["speed"]["time"].mean() > base["time"].mean()
    for name in ("base", "sipm"):
        s = cfgs[name].sipm
        q = out[name]
        ok = q["pe"] > 0
        np.testing.assert_allclose(q["charge"][ok] / q["pe"][ok], s.capacitance * s.overvoltage, rtol=1e-5)


@pytest.mark.parametrize("path", ["device", "resident"])
def test_response_knobs_reuse_the_compiled_kernels(path):
    """device.response (the sampled device chain) and resident.charges, run with the base knobs and then with other
    photon-yield scale, attenuation and speed ratios and SiPM parameters: no kernel compiles again after the first
    run, and the outputs follow the knobs."""
    lib_photons, lib_sipm = photons_jax._lib, sipm_jax._lib
    if path == "device":
        run = _device_run
        kernels = {"photons_device": lib_photons.photons_device, "mask_label": device._mask_label,
                   "compact_slots": device._compact_slots, "take_root": device._take_root,
                   "device_sipm": lib_sipm.device_sipm}
    else:
        run = _resident_run
        kernels = {"kernel_a": lib_photons.kernel_a, "kernel_b": lib_photons.kernel_b,
                   "take_rows": resident._take_rows, "place": resident._place, "label_sort": resident._label_sort,
                   "chunk_inputs": resident._chunk_inputs, "fired": resident._fired,
                   "device_sipm": lib_sipm.device_sipm}
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        geom, cfg, tabs, steps, pdg, cond = _setup()
        cfgs = _configs(cfg, geom)
        out = {"base": run(geom, cfg, tabs, steps, pdg, cond)}
        first = _sizes(kernels)
        assert first["device_sipm"] > 0
        for name in ("light", "speed", "sipm"):
            out[name] = run(geom, cfgs[name], tabs, steps, pdg, cond)
        assert _sizes(kernels) == first, "a response knob was compiled in"
    _check_follows_knobs(out, cfgs)
