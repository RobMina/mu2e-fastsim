"""SiPM bind into scint-fibre-fastsim with a public synthetic photon map (no Mu2e inputs)."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np

from crvfastsim.response import sipm
from scintfibrefastsim.backends import Arrival, Mu2eSiPMBackend, uniform_photon_map


def test_bind_real_simulate_with_uniform_map():
    pmap = uniform_photon_map(40)
    cfg = dataclasses.replace(sipm.MU2E_CRV_SIPM, pixel_id="truncate", thermal_rate=0.0, trap0_prob=0.0,
                              trap1_prob=0.0)
    backend = Mu2eSiPMBackend(simulate=sipm.simulate, photon_map=pmap, config=cfg)
    assert backend.bound
    arrivals = [Arrival(time_ns=float(i), channel=i % 4, energy_eV=2.5) for i in range(50)]
    out = backend.detect(arrivals, seed=3)
    assert out["backend"] == "mu2e_sipm"
    assert out["n_charges"] > 0
    assert out["n_pe"] > 0
    assert np.asarray(out["pe"]).sum() == out["n_pe"]


def test_moved_binders_bind_this_module_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        backend = sipm.bind_crvfastsim_sipm_synthetic()
        explicit = sipm.bind_crvfastsim_sipm(photon_map=uniform_photon_map(40))
    assert backend.bound and backend._simulate is sipm.simulate
    assert backend._config == dataclasses.replace(sipm.MU2E_CRV_SIPM, pixel_id="truncate", thermal_rate=0.0,
                                                  trap0_prob=0.0, trap1_prob=0.0)
    assert explicit._config == sipm.MU2E_CRV_SIPM and explicit._config is not sipm.MU2E_CRV_SIPM
    arrivals = [Arrival(time_ns=float(i), channel=i % 4, energy_eV=2.5) for i in range(50)]
    assert backend.detect(arrivals, seed=3)["n_charges"] > 0
