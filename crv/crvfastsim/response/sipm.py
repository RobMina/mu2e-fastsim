"""SiPM charges from photon arrivals: a port of Offline CRVResponse MakeCrvSiPMCharges + CrvSiPMChargeGenerator.

The pixel model lives in scint-fibre-fastsim (scintfibrefastsim.backends.sipm_pixel, its NumPy reference; the JAX twin
is sipm_pixel_jax); this module keeps the Mu2e layer: the photonMap.root loader with its asset pin and provenance, the
41 x 41 pixel grid of the 40 x 40 Mu2e SiPM (NPIX), and the names the CRV chain imports.

Stock model, per SiPM (an event queue in time order):
  * each photon lands on a pixel drawn from the fibre photon map (TH2F 40 x 40, GetRandom2 for a point, then a pixel
    id: SiPMConfig.pixel_id "truncate" = static_cast<int>, the map's own [i, i+1) bins, Offline v13_40_00 and later
    (7e72638); "lrint" = rounding, half a pixel off the bins so a pixel id can be 40, Offline v13_39_00 and earlier);
    pixels in the inactive 4 x 4 centre are dead; photons after the window end are dropped;
  * a pixel fires with probability p1 (1 - exp(-v / p2)), where v = Vov (1 - exp(-(t - t_last) / tau)) recovers after
    its previous discharge (v = Vov if never fired); a firing gives charge C v, i.e. v / Vov PE;
  * each firing schedules cross-talk at the same time on each existing 4-neighbour with probability
    (1 - (1 - P_ct)^(1/4)) / P_fire(Vov); trap afterpulses (probabilities 0 here) and thermal noise
    (ThermalRate, 0 in the production extracted digitisation: digitize/NoField.fcl) are also ported.
The run configurations set SiPMConfig.pixel_id to the release of their stock reference (runconfig).

The stock values are scint-fibre-fastsim's named preset presets.MU2E_CRV_SIPM (MU2E_CRV_SIPM here); configurations
start from it with dataclasses.replace. The crvfastsim binders of scintfibrefastsim's Mu2eSiPMBackend
(bind_crvfastsim_sipm, bind_crvfastsim_sipm_synthetic) live here.
"""
import dataclasses

import numpy as np

from scintfibrefastsim import presets
from scintfibrefastsim.backends import sipm_pixel as _lib
from scintfibrefastsim.backends.mu2e_sipm import Mu2eSiPMBackend, uniform_photon_map
from scintfibrefastsim.backends.sipm_pixel import PIXEL_IDS, SiPMConfig, draw_pixels  # noqa: F401  (re-exported)

MU2E_CRV_SIPM = presets.MU2E_CRV_SIPM   # the stock Offline values (a shared preset: copy with dataclasses.replace)

NPIX = 41  # pixel ids 0..40 (lrint of a coordinate in [0, 40] can give 40; truncation gives 0..39)
assert _lib.npix_of(MU2E_CRV_SIPM) == NPIX


def check_grid(cfg, who="sipm"):
    """The CRV chain (dead masks, thermal and override pixel ids) encodes pixels on the fixed NPIX-wide grid, and the
    library sizes its grid from the config (npix_of): refuse a config whose grid is not that one."""
    for n in (cfg.n_pixels_x, cfg.n_pixels_y):
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 1 <= n < NPIX:
            raise ValueError(f"{who}: pixel dimensions must be integers in 1..{NPIX - 1}")
    if _lib.npix_of(cfg) != NPIX:
        raise ValueError(f"{who}: pixel dimensions must have max(n_pixels_x, n_pixels_y) == {NPIX - 1} "
                         f"(the Mu2e {NPIX}-wide pixel grid)")


def load_photon_map(path=None, pin=None):
    """(photon map [40, 40] indexed [x, y], provenance): the bin contents of photonMap.root. pin ({content_hash}, the
    run configuration's asset pin): refuse a map whose content differs; without one the load is recorded unpinned."""
    import os
    import uproot
    from mu2efastsim.library import provenance as LP
    from mu2efastsim.library.hashing import content_hash
    from mu2efastsim.library.store import LibraryError
    from . import lookup
    path = path or os.path.join(lookup.lookup_dir(), "photonMap.root")
    if pin is None:
        pin = lookup.active_pin("photonMap.root")
    with uproot.open(path) as f:
        pmap = f["photonMap"].to_numpy()[0].astype(float)
    h = content_hash({"photon_map": pmap})
    rec = dict(name="crv.sipm.photon_map", file=os.path.basename(path), size=os.path.getsize(path), content_hash=h,
               status="unpinned", pin_set=None)
    if pin is not None:
        if pin.get("content_hash") != h:
            raise LibraryError(path, [f"content hash {h[:16]}... differs from the pinned "
                                      f"{str(pin.get('content_hash'))[:16]}... of {pin.get('set', lookup.PIN_SET)}"])
        rec.update(status="pinned", pin_set=pin.get("set", lookup.PIN_SET))
    LP.record(rec)
    return pmap, rec


def photon_map(path=None, pin=None):
    """The fibre photon map as a [40, 40] array indexed [x, y] (bin contents of photonMap.root); see load_photon_map."""
    return load_photon_map(path, pin)[0]


def _neighbours(x, y, cfg):
    """[n, 4] neighbour pixel ids and validity (stock FindCrossTalkPixelIds bounds)."""
    return _lib.neighbours(x, y, cfg)


def simulate(chan, time, photon, pmap, cfg, rng, t_end=1e5, t_start=0.0, thermal_chans=None, chunk=20000):
    """SiPM charges for photon arrivals (scintfibrefastsim.backends.sipm_pixel.simulate).

    chan [P] SiPM channel per photon, time [P] ns, photon [P] an id carried to the charges (e.g. the step index).
    thermal_chans: channels that get thermal noise (all simulated SiPMs in the stock module); ignored if the rate is 0.
    Returns dict of arrays per charge: chan, time, charge (C), pe, photon (-1 for dark noise).
    """
    check_grid(cfg)
    return _lib.simulate(chan, time, photon, pmap, cfg, rng, t_end=t_end, t_start=t_start,
                         thermal_chans=thermal_chans, chunk=chunk)


def bind_crvfastsim_sipm(*, sipm_module=None, photon_map=None, config=None, **kwargs):
    """A scintfibrefastsim Mu2eSiPMBackend over this module's simulate (moved here from
    scintfibrefastsim.backends.mu2e_sipm). sipm_module: another module with simulate and photon_map (default this one);
    photon_map defaults to its photon_map() (needs $CRVFS_LOOKUP_DIR / Mu2e inputs; uniform_photon_map() for a public
    synthetic one); config defaults to a copy of the module's MU2E_CRV_SIPM, else its SiPMConfig()."""
    if sipm_module is None:
        sim, pmap_of, preset = simulate, globals()["photon_map"], MU2E_CRV_SIPM
    else:
        sim, pmap_of = sipm_module.simulate, sipm_module.photon_map
        preset = getattr(sipm_module, "MU2E_CRV_SIPM", None)
    if config is None:
        config = dataclasses.replace(preset) if preset is not None else sipm_module.SiPMConfig()
    if photon_map is None:
        photon_map = pmap_of()
    return Mu2eSiPMBackend(simulate=sim, photon_map=photon_map, config=config, **kwargs)


def bind_crvfastsim_sipm_synthetic(*, sipm_module=None, n=40, **kwargs):
    """bind_crvfastsim_sipm with a uniform public photon map (no CRVFS_LOOKUP_DIR); config defaults to MU2E_CRV_SIPM
    with truncated pixel ids and no thermal noise or traps."""
    cfg = kwargs.pop("config", None)
    if cfg is None:
        cfg = dataclasses.replace(MU2E_CRV_SIPM, pixel_id="truncate", thermal_rate=0.0, trap0_prob=0.0, trap1_prob=0.0)
    return bind_crvfastsim_sipm(sipm_module=sipm_module, photon_map=uniform_photon_map(n), config=cfg, **kwargs)
