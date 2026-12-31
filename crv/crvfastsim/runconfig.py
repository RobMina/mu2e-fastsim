"""Named CRV run configurations: the counters file, GDML world, response, coincidence cuts and digitisation window of one
stock Offline configuration, so every stage of the fast chain (transport, tier 1b, photons, SiPM, reco) takes one name.

    rc = runconfig.get("run2_v10");  geom = rc.geometry();  cfg = rc.chain_config(jax=True)

Sources (Offline v13_39_00):
  extracted_v04  crv_counters_extracted_v04, CRVResponse epilog_extracted_v05 (Production digitize/Extracted.fcl),
                 CRVReco epilog_extracted_v04 (data operating point), offspill window 0..100 us.
  extracted_v06  extracted_v04 in the v06 world (Offline v13_52_00 geom_common_extracted_v06, which includes v04 and
                 does not override the CRV: the same counters file, bars, response, cuts and window). Only the GDML
                 world differs: the detector train (tracker, calorimeter, MBS) at its combined-run position, the
                 tracker 1236 mm upstream. EXTRACTED lists both; every stage treats them alike except for the world.
  run1a_v01      crv_counters_run1a_v01 (T1 17 + T2 3 modules on the hatch blocks), CRVResponse/CRVReco
                 epilog_run1a_v01 (Production digitize/epilog.fcl), on-spill digitisation window 200..1500 ns.
  run1b_v01      Run 1A's CRV (geom_run1_b_v01 includes geom_run1_a and does not override the CRV); own world (relocated
                 tracker, field off).
  run2_v10       crv_counters_v10 (23 sectors), CRVResponse/CRVReco prolog_v12 (per-sector tables, yields, cuts).
  run2_v09       the MDC2020 stock digitisation: crv_counters_v09 (25 sectors), CRVResponse prolog_v11 (v10_41_00),
                 the run2_v10 cuts (CRVReco prolog_v12 of v13_00_04).
  run2_v09_mdc2025bj
                 crv_counters_v09 under the Offline v13_52_00 model (SimJob MDC2025bj, Production JobConfig/common/
                 MDC2020.fcl): CRVResponse / CRVReco epilog_MDC2020_v01; the deadtime chain's default on recorded steps.
Tier 1b: the library was built on extracted v04 G4 (EX/T1/T2/taggers); extracted_v06 has the same bars, so it takes
the same library. The library's non-muon showers keep the library's bar indices (absolute extracted bar positions): they
do not follow a CRV module moved away from the counters file (crvfastsim.align, the fastsim geometry scan F1/F2), which
bounds what a moved-geometry run can say about shower-dominated observables. Other configurations map every sector to the
library group of the same counter kind (lib_group); the non-muon showers keep absolute extracted bar positions, so they
are off outside extracted_v04 (showers=False; ~15 % of the CRV visible energy, mostly events of their own).
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field

import numpy as np

from .reco import coinc as C
from .response import photons as PH

OFFLINE_MODELS = ("v13_52_00", "v13_41_00")   # stock CRV models (RunConfig.offline_model), the default first
# SiPM photon-map point -> pixel id of each model: static_cast<int> since Offline v13_40_00 (7e72638)
PIXEL_ID_MODELS = {"v13_52_00": "truncate", "v13_41_00": "truncate"}

GEOM_DIR = "geometry"        # under $CRVFS_DATA: the GDML world exports (geometry/README.md)
ONSPILL_WINDOW = (200.0, 1500.0)
OFFSPILL_WINDOW = (0.0, 1e5)


def _cuts(pe, dt_adj, dt, smin, smax, sdiff, layers, min_pe, d0, d1=0.0):
    return C.SectorCuts(pe, dt_adj, dt, smin, smax, sdiff, layers, min_pe, d0, d1)


# CRVReco prolog_v12 sectorConfig (Run 2), in sector order
RUN2_CUTS = {
    "R1": _cuts(12, 10, 10, -2, 5, 3, 3, 200, 250), "R2": _cuts(8, 10, 10, -6, 6, 3, 3, 0, 250),
    "R3": _cuts(8, 10, 10, -6, 6, 3, 3, 0, 250), "R4": _cuts(8, 10, 10, -6, 6, 3, 3, 0, 250),
    "R5": _cuts(8, 10, 10, -6, 6, 3, 3, 0, 250), "R6": _cuts(8, 10, 10, -6, 6, 3, 3, 0, 250),
    "L1": _cuts(12, 10, 10, -5, 3, 3, 3, 100, 250), "L2": _cuts(8, 10, 10, -6, 6, 3, 3, 0, 250),
    "L3": _cuts(8, 10, 10, -6, 6, 3, 3, 0, 250),
    "T1": _cuts(15, 10, 20, -5, 2, 3, 4, 60, 250), "T2": _cuts(15, 10, 20, -5, 2, 3, 3, 60, 250),
    "T3": _cuts(8, 20, 20, -4, 3, 3, 3, 0, 250), "T4": _cuts(8, 20, 20, -6, 6, 3, 3, 0, 250),
    "T5": _cuts(8, 20, 20, -6, 6, 3, 3, 0, 250),
    "E1": _cuts(20, 10, 20, 0, 3, 3, 4, 200, 100), "E2": _cuts(20, 10, 20, 0, 3, 3, 4, 200, 100),
    "U": _cuts(8, 10, 30, -2, 0.01, 3, 4, 60, 100),
    "D1": _cuts(8, 10, 20, -6, 6, 3, 4, 0, 150), "D2": _cuts(8, 10, 20, -6, 6, 3, 4, 0, 150),
    "D3": _cuts(8, 10, 20, -6, 6, 3, 4, 0, 150), "D4": _cuts(8, 10, 20, -6, 6, 3, 4, 0, 150),
    "C1": _cuts(8, 10, 10, -6, 6, 3, 3, 0, 150), "C2": _cuts(8, 10, 10, -6, 6, 3, 3, 0, 150),
}
# CRVResponse prolog_v12 CrvPhotons: (table, reflector, scintillation yield) per sector
_R2 = dict(zip(
    ["R1", "R2", "R3", "R4", "R5", "R6", "L1", "L2", "L3", "T1", "T2", "T3", "T4", "T5", "E1", "E2", "U",
     "D1", "D2", "D3", "D4", "C1", "C2"],
    zip(["4550_0", "4550_0", "1045_1", "3040_0", "4550_0", "3200_0", "4550_0", "4550_0", "3200_0", "6000_1", "6000_1",
         "6000_0", "6000_0", "6000_0", "5000_1", "5000_1", "6900_1", "5700_0", "2370_1", "2370_1", "5700_0", "2100_1",
         "1550_1"],
        [0, 0, -1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, -1, -1, 1, 0, 1, -1, 0, -1, -1],
        [28610, 28610, 30482, 28610, 28610, 28610, 28610, 28610, 28610, 30482, 30482, 39794, 39794, 30482, 23841,
         23841, 23841, 28610, 28610, 28610, 28610, 28610, 28610])))
RUN2_SECTORS = {n: PH.SectorConfig(t, r, float(y)) for n, (t, r, y) in _R2.items()}

RUN1A_SECTORS = {"T1": PH.SectorConfig("6000_0", 0, 39794.0), "T2": PH.SectorConfig("6000_0", 0, 30482.0)}
RUN1A_CUTS = {n: _cuts(8, 20, 20, -6, 6, 3, 3, 0, 250) for n in ("T1", "T2")}


@dataclass(frozen=True)
class RunConfig:
    name: str
    counters: str                     # Offline-relative counters file
    gdml: str                         # GDML world export, relative to $CRVFS_DATA
    sectors: dict                     # sector -> photons.SectorConfig
    photon_yield_scale: float
    cuts: dict                        # sector -> coinc.SectorCuts
    ignore_secondary_pulses: bool
    window: tuple                     # digitisation window [ns]
    lib_group: dict = field(default_factory=dict)   # sector -> tier-1b library group (EX, T1, T2, M); {} = census
    tagger_sectors: tuple = ()        # sectors with the tagger delta cut (no CRSmother region cut in the reference)
    showers: bool = True              # tier-1b non-muon showers (absolute extracted bar positions)
    delta_cut_mev: float = 0.0        # delta production threshold in every non-tagger bar [MeV]; 0 = extracted (87.2 keV,
                                      # the 0.1 mm CRSmother region cut). Run 1A / Run 2 cosmic jobs: 1 mm everywhere,
                                      # lowest muon-made delta in the bars 0.361 MeV (G4 test 9112, 19,491 deltas)
    below_world: bool = False         # trace the world material between the MSC plane and every bar (side sectors)
    below_margin: float = 2000.0      # mm: below_world material is read inside the CRV box grown by this; Run 2: the
                                      # hall dirt and walls that shield the side walls from near-horizontal muons
    below_msc: bool = False           # with below_world: multiple scattering below the plane, bar to bar
                                      # (transport.scattered_crossings; opt-in, worse V1 than straight lines)
    range_out: bool = False           # stage C: muon kinetic energy near the end of its range (transport range_out:
                                      # delta kinetic loss, sub-stepped bar range-out, absorber range table); the
                                      # extracted_v04 default since 2026-10-30, --legacy-transport turns it off
    geom_text: str = ""               # Offline geometry file of the world the GDML was made from
    add_opposite_side_pulses: bool = True
    feb_phase_key: str = "roc_feb"    # chain.FEB_PHASE_KEYS: "feb" shares each FEB number's clock phase across ROCs
                                      # as the stock CrvWaveformsGenerator does (every release)
    conditions: str = ""              # Offline CRVConditions text set of the stock job ({calib,status,photonyield}_<set>.txt);
                                      # set: runchain refuses --calib nominal (it counts the status-ignored channels as live)
    sipm_pixel_id: str | None = None  # SiPM photon-map point -> pixel id of the stock reference release (sipm.PIXEL_IDS):
                                      # "truncate" from Offline v13_40_00 (7e72638), "lrint" up to v13_39_00; None =
                                      # the offline_model's (PIXEL_ID_MODELS); a v13_52_00 config cannot set another
    asset_pins: str = ""              # pinned optical asset set (response.lookup.PIN_SET: lookup tables and photon map by
                                      # content hash, configs/assets_<set>.json); "" = not pinned (loads are recorded
                                      # as unpinned)
    offline_model: str = "v13_52_00"  # stock CRV model (OFFLINE_MODELS): "v13_52_00" = Offline v13_52_00 (SimJob
                                      # MDC2025bj: singlePEWaveform_v4, ringing subtraction, reflected-pulse cut,
                                      # NaN step end time -> start time); "v13_41_00" = the earlier model (v3 template,
                                      # none of these), the stock reference of the Run 1A and MDC2020 validations

    def __post_init__(self):
        if self.offline_model not in OFFLINE_MODELS:
            raise ValueError(f"run config {self.name}: offline_model must be one of {OFFLINE_MODELS}")
        if self.offline_model == "v13_52_00" and self.sipm_pixel_id not in (None, PIXEL_ID_MODELS["v13_52_00"]):
            raise ValueError(f"run config {self.name}: Offline v13_52_00 truncates SiPM pixel ids")

    def response_preset(self):
        """The shipped response preset (response_config.PRESETS) of this configuration's stock model: response_v2 for
        Offline v13_52_00 (SimJob MDC2025bj), response_v1 for v13_41_00. reco-r3 takes it with --offline-model."""
        from . import response_config as RC
        return RC.PRESETS[self.offline_model]

    def pixel_id(self):
        """The SiPM pixel-id rule of this configuration (its own, else its offline_model's)."""
        return self.sipm_pixel_id or PIXEL_ID_MODELS[self.offline_model]

    def counters_path(self):
        from . import geometry
        return geometry.find_counters(self.counters)

    def geometry(self):
        """CRVGeometry with the tier-1b sector -> library group map attached (geom.lib_group, read by tier1b)."""
        from . import geometry
        g = geometry.from_offline_config(self.counters_path())
        if self.lib_group:
            g.lib_group = self.group_of_sector(g)
        return g

    def counters_cfg(self):
        from . import geometry
        return geometry.parse_simpleconfig(open(self.counters_path()).read())

    def gdml_path(self, data=None):
        data = data or os.environ.get("CRVFS_DATA")
        if not data:
            raise SystemExit(f"run config {self.name}: pass --gdml or set CRVFS_DATA (source site.env)")
        return os.path.join(data, self.gdml)

    def response(self):
        return dataclasses.replace(PH.ResponseConfig(), sectors=dict(self.sectors),
                                   photon_yield_scale=self.photon_yield_scale,
                                   nan_end_time=PH.NAN_END_TIME_MODELS[self.offline_model])

    def finder(self):
        return dataclasses.replace(C.FINDER_MODELS[self.offline_model], cuts=dict(self.cuts),
                                   ignore_secondary_pulses=self.ignore_secondary_pulses,
                                   add_opposite_side_pulses=self.add_opposite_side_pulses)

    def asset_pin_map(self):
        """{asset name: pin} of the configuration's pinned asset set, or None when it has none."""
        if not self.asset_pins:
            return None
        from .response import lookup
        return {k: dict(v, set=self.asset_pins) for k, v in lookup.pins(self.asset_pins).items()}

    def lookup_tables(self, response=None, directory=None):
        """{table: LookupTable} of the response's sectors (default: this configuration's), checked against the pinned
        asset set (a mismatch or a table outside the set is refused) when the configuration has one."""
        from .response import lookup
        with lookup.pinned(self.asset_pin_map()):
            response = response or self.response()
            return PH.load_tables(response) if directory is None else PH.load_tables(response, directory)

    def photon_map(self, path=None):
        """The SiPM photon map, checked against the pinned asset set when the configuration has one."""
        from .response import lookup
        from .response import sipm as SI
        with lookup.pinned(self.asset_pin_map()):
            return SI.photon_map() if path is None else SI.photon_map(path)

    def sipm(self):
        from .response import sipm as SI
        return dataclasses.replace(SI.MU2E_CRV_SIPM, pixel_id=self.pixel_id())

    def chain_config(self, **kw):
        """ChainConfig of this run configuration; the waveform and pulse-reco settings of offline_model (left None,
        i.e. the defaults, for the default model)."""
        from . import chain
        from .reco import pulsefit, waveform
        kw.setdefault("feb_phase_key", self.feb_phase_key)
        if self.offline_model != OFFLINE_MODELS[0]:
            kw.setdefault("waveform", waveform.WAVEFORM_MODELS[self.offline_model])
            kw.setdefault("pulse_reco", pulsefit.RECO_MODELS[self.offline_model])
        return chain.ChainConfig(response=self.response(), finder=self.finder(), sipm=self.sipm(), window=self.window,
                                 **kw)

    def bar_cut(self, geom):
        """[nbars] delta production threshold [MeV] for the transport, or None for the extracted default."""
        if not self.delta_cut_mev:
            return None
        from mu2efastsim import materials
        return np.where(self.tagger_bar(geom), materials.POLYSTYRENE.cuts_e_MeV["tagger"], self.delta_cut_mev)

    def tagger_bar(self, geom):
        """[nbars] bool: bars with the tagger (10 mm) delta production cut."""
        names = np.array(geom.sector_names, dtype=object)
        return np.isin(names[geom.sector], list(self.tagger_sectors))

    def group_of_sector(self, geom):
        """[nsectors] library group name per sector."""
        return np.array([self.lib_group.get(n, n) for n in geom.sector_names], dtype=object)


EXTRACTED_V04 = RunConfig(
    "extracted_v04", "Offline/Mu2eG4/geom/crv_counters_extracted_v04.txt", f"{GEOM_DIR}/mu2e_extracted_v04.gdml",
    dict(PH.EXTRACTED_V05), 0.94, dict(C.EXTRACTED_V04), True, OFFSPILL_WINDOW,
    tagger_sectors=tuple(f"M{i}" for i in range(1, 9)), range_out=True,
    geom_text="Offline/Mu2eG4/geom/geom_common_extracted_v04.txt", asset_pins="crvconditions_v6_0")

# every non-tagger sector of Run 1A / Run 2 is a CRV module with 0.1 mm-cut-like descendants: library group EX (6 m
# CRV-T bars); the library cut (87.2 keV) is the transport cut, so restricted loss + library deltas add up
RUN1A_V01 = RunConfig(
    "run1a_v01", "Offline/Mu2eG4/geom/crv_counters_run1a_v01.txt", f"{GEOM_DIR}/mu2e_run1a_v01.gdml",
    RUN1A_SECTORS, 0.90, RUN1A_CUTS, False, ONSPILL_WINDOW, lib_group={"T1": "EX", "T2": "EX"}, showers=False,
    delta_cut_mev=0.361, below_world=True,
    geom_text="Offline/Mu2eG4/geom/geom_run1_a.txt", conditions="run1a_v01", sipm_pixel_id="truncate",
    feb_phase_key="feb", asset_pins="crvconditions_v6_0", offline_model="v13_41_00")
# the Run 1A stock reference is Offline v13_41_00 (CRV1/W5 V-series): its SiPM pixel ids are truncated (7e72638); with
# lrint the fast SiPM saturated less, +0.25 % cluster PE on the same Geant4 steps, rising to +1 % above 200 PE per SiPM
# Run 1B: the CRV and everything above it (building, hatch blocks) are Run 1A's; the relocated tracker and DS2 are inside
# the CRV and never seen by the transport, so the Run 1A GDML serves (the stock cosmic job does not build the Run 1B
# world: "Failed to retrieve ... MECOStyleProtonAbsorber", the PA is disabled in geom_run1_b_v01)
RUN1B_V01 = dataclasses.replace(RUN1A_V01, name="run1b_v01", geom_text="Offline/Mu2eG4/geom/geom_run1_b_v01.txt")
RUN2_V10 = RunConfig(
    "run2_v10", "Offline/Mu2eG4/geom/crv_counters_v10.txt", f"{GEOM_DIR}/mu2e_run2_v10.gdml",
    RUN2_SECTORS, 0.84, RUN2_CUTS, False, ONSPILL_WINDOW, lib_group={n: "EX" for n in RUN2_SECTORS}, showers=False,
    delta_cut_mev=0.361, below_world=True, below_margin=20000.0,
    geom_text="Offline/Mu2eG4/geom/geom_run2.txt")   # asset_pins: the Run 2 per-sector tables are not in the pinned set yet

# Run 2 as the MDC2020 stock samples were digitised (MDC2020aw, Offline v10_41_00): crv_counters_v09 (25 sectors: the
# CRV-Cryo-Inner modules C1, C2 stay in the geometry with scintillation yield 0; C3, C4 are v10's C1, C2), CRVResponse
# prolog_v11 yields (28573 / 30442 / 39794 / 23811) and photonYieldScaleFactor 0.91. Reconstruction (MDC2020bf, Offline
# v13_00_04, CRVReco prolog_v12, usePulseOverlaps false) has v10's cuts; C3, C4 take v10's C1, C2 cuts.
_R2V09 = dict(zip(
    ["R1", "R2", "R3", "R4", "R5", "R6", "L1", "L2", "L3", "T1", "T2", "T3", "T4", "T5", "E1", "E2", "U",
     "D1", "D2", "D3", "D4", "C1", "C2", "C3", "C4"],
    zip(["4550_0", "4550_0", "1045_1", "3040_0", "4550_0", "3200_0", "4550_0", "4550_0", "3200_0", "6000_1", "6000_1",
         "6000_0", "6000_0", "6000_0", "5000_1", "5000_1", "6900_1", "5700_0", "2370_1", "2370_1", "5700_0", "900_1",
         "900_1", "2100_1", "1550_1"],
        [0, 0, -1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, -1, -1, 1, 0, 1, -1, 0, 1, -1, -1, -1],
        [28573, 28573, 30442, 28573, 28573, 28573, 28573, 28573, 28573, 30442, 30442, 39794, 39794, 30442, 23811,
         23811, 23811, 28573, 28573, 28573, 28573, 0, 0, 28573, 28573])))
RUN2_V09_SECTORS = {n: PH.SectorConfig(t, r, float(y)) for n, (t, r, y) in _R2V09.items()}
RUN2_V09_CUTS = {**RUN2_CUTS, "C3": RUN2_CUTS["C1"], "C4": RUN2_CUTS["C2"]}
RUN2_V09 = RunConfig(
    "run2_v09", "Offline/Mu2eG4/geom/crv_counters_v09.txt", f"{GEOM_DIR}/mu2e_run2_v10.gdml",
    RUN2_V09_SECTORS, 0.91, RUN2_V09_CUTS, False, ONSPILL_WINDOW, lib_group={n: "EX" for n in RUN2_V09_SECTORS},
    showers=False, delta_cut_mev=0.361, below_world=True, below_margin=20000.0,
    geom_text="Offline/Mu2eG4/geom/geom_2021_PhaseI_v03.txt", feb_phase_key="feb", sipm_pixel_id="lrint",
    offline_model="v13_41_00")   # gdml: no v09 export; the
    # deadtime chain starts from recorded steps and never transports

# crv_counters_v09 as SimJob MDC2025bj digitises it (Offline v13_52_00, Production JobConfig/common/MDC2020.fcl, which
# includes CRVResponse and CRVReco epilog_MDC2020_v01 after the job's prologs): run2_v09's tables and reflectors, the
# yields of CRVResponse epilog_MDC2020_v01 (28610 / 30482 / 39794 / 23841; C1, C2 stay at 0) with
# photonYieldScaleFactor 0.84, the sectorConfig of CRVReco epilog_MDC2020_v01 (run2_v09's cuts: C1-C4 all take C1's), and every other CRV setting at the
# v13_52_00 defaults (singlePEWaveform_v4, ringing subtraction, reflected-pulse cut, truncated SiPM pixel ids)
_R2V09_BJ_YIELDS = {**{n: 28610 for n in _R2V09}, "R3": 30482, "T1": 30482, "T2": 30482, "T3": 39794, "T4": 39794,
                    "T5": 30482, "E1": 23841, "E2": 23841, "U": 23841, "C1": 0, "C2": 0}
RUN2_V09_MDC2025BJ = dataclasses.replace(
    RUN2_V09, name="run2_v09_mdc2025bj",
    sectors={n: PH.SectorConfig(t, r, float(_R2V09_BJ_YIELDS[n])) for n, (t, r, _) in _R2V09.items()},
    photon_yield_scale=0.84, sipm_pixel_id=None, offline_model="v13_52_00")

EXTRACTED_V06 = dataclasses.replace(
    EXTRACTED_V04, name="extracted_v06", gdml=f"{GEOM_DIR}/mu2e_extracted_v06.gdml",
    geom_text="Offline/Mu2eG4/geom/geom_common_extracted_v06.txt")

REGISTRY = {rc.name: rc for rc in (EXTRACTED_V04, EXTRACTED_V06, RUN1A_V01, RUN1B_V01, RUN2_V10, RUN2_V09,
                                   RUN2_V09_MDC2025BJ)}
DEFAULT = "extracted_v04"
EXTRACTED = ("extracted_v04", "extracted_v06")   # the extracted (KPP) configurations: one CRV, worlds differ


def is_extracted(rc):
    """True for an extracted configuration (a RunConfig, its name, or None = the default)."""
    name = DEFAULT if rc is None else getattr(rc, "name", rc)
    return name in EXTRACTED


def get(name=None, window=None):
    """Run configuration by name (None = extracted_v04); window: "offspill" / "onspill" / (t0, t1) overrides it."""
    rc = REGISTRY[name or DEFAULT]
    if window is not None:
        w = {"offspill": OFFSPILL_WINDOW, "onspill": ONSPILL_WINDOW}.get(window, window)
        rc = dataclasses.replace(rc, window=tuple(float(x) for x in w))
    return rc


def names():
    return sorted(REGISTRY)


def nominal_conditions(geom, pedestal=100.0, pulsearea=394.6, pulseheight=11.4):
    """chain.Conditions for a configuration without a dumped conditions table: the CRVCalib nominal constants of the
    extracted Sim_best table (pedestal 100, area 394.6, height 11.4; no time offsets), every channel live, no photon-
    yield deviations, and FEBs as consecutive 64-channel blocks (CRVId::nChanPerFEB; 24 FEBs per ROC). The FEB map only
    groups channels for the per-(event, FEB) TDC0 phase; the stock channel map differs in which channels share a FEB."""
    from . import chain
    n = 4 * geom.nbars
    ch = np.arange(n)
    feb = ch // 64
    return chain.Conditions(np.full(n, pedestal), np.full(n, pulsearea), np.full(n, pulseheight), np.zeros(n),
                            np.zeros(n, np.int64), (feb // 24).astype(np.int64), (feb % 24).astype(np.int64), np.zeros(n))


def sector_type_names(geom, counters_cfg):
    """{sectorType: name} from the counters file: the sector names of each type joined (Run 2: 1 R1-R6, 3 T1-T5, ...)."""
    out = {}
    for n in geom.sector_names:
        out.setdefault(int(counters_cfg[f"crs.sectorType{n}"]), []).append(n)
    return {t: (v[0] if len(v) == 1 else f"{v[0]}-{v[-1]}") for t, v in out.items()}
