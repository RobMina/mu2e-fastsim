"""Dependency-free parameter admission for the kit and its streaming delegates.

These are structural/physical input domains, not commissioned physics envelopes.
Numbers must be JSON numbers; whole-valued floats remain compatible with Mu2eBO.
Empty strings retain the CRV task's existing omitted-knob convention.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Parameter:
    type: str
    unit: str = "1"
    role: str = "execution"
    minimum: float | int | None = None
    maximum: float | int | None = None
    exclusive_minimum: bool = False
    choices: tuple = ()
    allow_empty: bool = False

    def parse(self, task: str, name: str, value: Any):
        prefix = f"fastsimkit: {task} {name}"
        if self.allow_empty and isinstance(value, str) and value == "":
            return ""
        if self.type in ("integer", "number"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{prefix} must be a finite {self.type}, got {value!r}")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{prefix} must be finite, got {value!r}")
            if self.type == "integer" and isinstance(value, float) and not value.is_integer():
                raise ValueError(f"{prefix} must be a whole number, got {value!r}")
            if self.minimum is not None and (value < self.minimum or
                                             (self.exclusive_minimum and value == self.minimum)):
                op = ">" if self.exclusive_minimum else ">="
                raise ValueError(f"{prefix} must be {op} {self.minimum}, got {value!r}")
            if self.maximum is not None and value > self.maximum:
                raise ValueError(f"{prefix} must be <= {self.maximum}, got {value!r}")
            if self.type == "integer":
                value = int(value)
            else:
                try:
                    value = float(value)
                except OverflowError:
                    raise ValueError(f"{prefix} must be representable as a finite number") from None
        elif self.type == "crv_response_config":
            from crvfastsim import response_config
            if not isinstance(value, (str, dict)):
                raise ValueError(f"{prefix} must be a JSON object or inline JSON string")
            if isinstance(value, str) and value and not value.lstrip().startswith('{'):
                raise ValueError(f"{prefix} must be inline JSON, not a kit-host file path")
            return response_config.canonical(response_config.parse(value, kit=True))
        elif not isinstance(value, str):
            raise ValueError(f"{prefix} must be a string, got {value!r}")
        if self.choices and value not in self.choices:
            raise ValueError(f"{prefix} must be one of {list(self.choices)}, got {value!r}")
        if self.type == "geometry":
            if not re.fullmatch(r"[A-Za-z0-9_./-]+", value) or ".." in value.split("/"):
                raise ValueError(f"{prefix} must be a plain geometry name or path")
            if value.startswith("/"):
                from mu2efastsim import site
                root = site.geometry_prefix()
                if not root:
                    raise ValueError(f"{prefix} absolute path needs FASTSIMKIT_GEOMETRY_PREFIX (the FNAL storage "
                                     "prefix geometry files may live under); it is not set")
                if not value.startswith(root.rstrip("/") + "/"):
                    raise ValueError(f"{prefix} path must be on FNAL storage ({root.rstrip('/')}/...)")
            elif value != "nominal" and ("/" in value or not value.endswith(".txt") or value.startswith("-")):
                raise ValueError(f"{prefix} must be nominal or a .txt file name under beam/geom")
        return value

    def describe(self):
        result = asdict(self)
        result["choices"] = list(self.choices)
        return result


def integer(minimum=0, maximum=None, *, unit="count", role="fidelity"):
    return Parameter("integer", unit, role, minimum, maximum)


def number(minimum=None, maximum=None, *, unit="1", role="analysis", positive=False, optional=False):
    return Parameter("number", unit, role, minimum, maximum, positive, allow_empty=optional)


def enum(*choices, role="scenario"):
    return Parameter("string", role=role, choices=choices)


def schema(task: str, names) -> dict[str, Parameter]:
    seed = integer(0, 2 ** 31 - 1, role="stochastic_stream")
    if task in ("reco_bench", "v4_response"):
        specs = {"events": integer(1), "seed": seed}
    elif task == "response_bench":
        specs = {"rows": integer(1), "sipms": integer(1), "seed": seed}
    elif task == "chain":
        specs = {"shards": integer(1, 10), "max_events": integer(), "seed": seed}
    elif task == "regression":
        specs = {"events": integer(1), "seed": seed}
    elif task == "tracker_point":
        specs = {"sample": enum("extracted_v04_primary_v1"),
                 "shard": integer(1, 20, role="input_replica"), "seed": seed}
    elif task == "beam_point":
        specs = {"geom": Parameter("geometry", role="physics_design"), "muons": integer(1, 10 ** 7),
                 "seed": seed, "repeat": integer(0, 5, role="timing_repeat")}
    elif task == "beam_sob":
        specs = {"geom": Parameter("geometry", role="physics_design"), "muons": integer(0, 10 ** 7),
                 "electrons": integer(1000, 10 ** 7), "seed": seed}
    elif task in ("beam_edep", "beam_edep_cpu", "beam_centuple"):
        specs = {"geom": Parameter("geometry", role="physics_design"), "muons": integer(0, 10 ** 7),
                 "electrons": integer(1000, 10 ** 7), "seed": seed, "dtype": enum("float64", "float32", role="fidelity")}
    elif task == "ptgt_point":
        def length(lo, hi):
            return Parameter("number", "mm", "physics_design", lo, hi)
        specs = {"Tlength": length(20, 1000), "R_up": length(0.2, 50), "R_mid": length(0.2, 50),
                 "R_dn": length(0.2, 50), "pot": integer(1000, 10 ** 8), "seed": seed,
                 "dtype": enum("float64", "float32", role="fidelity"), "platform": enum("cpu", "gpu", role="execution")}
    elif task == "ptgt_stickman":
        def radius(lo, hi):
            return Parameter("number", "mm", "physics_design", lo, hi)
        specs = {"r0": radius(1.0, 10.0), "r1": radius(1.0, 10.0), "r2": radius(1.0, 10.0),
                 "length": Parameter("number", "mm", "physics_design", 100, 400),
                 "a0": Parameter("number", "1", "physics_design", 0.3, 2.0),
                 "a2": Parameter("number", "1", "physics_design", 0.3, 2.0), "pot": integer(1000, 10 ** 8), "seed": seed,
                 "dtype": enum("float64", "float32", role="fidelity"), "platform": enum("cpu", "gpu", role="execution")}
    elif task == "ptgt_stickman6d":
        def mm(lo, hi):
            return Parameter("number", "mm", "physics_design", lo, hi)
        specs = {"r0": mm(1.0, 10.0), "r1": mm(1.0, 10.0), "r2": mm(1.0, 10.0),
                 "t0": mm(0.5, 20.0), "t1": mm(0.5, 20.0), "t2": mm(0.5, 20.0), "pot": integer(1000, 10 ** 8),
                 "seed": seed, "dtype": enum("float64", "float32", role="fidelity"),
                 "platform": enum("cpu", "gpu", role="execution")}
    elif task == "veto_c4":
        specs = {"selection": enum("run1a_dev"), "dt_lo": number(unit="ns"), "dt_hi": number(unit="ns"),
                 "min_pe": number(0, unit="PE"), "min_layers": integer(0, 4, role="analysis"),
                 "gate_start_lo": number(unit="ns"), "gate_end_hi": number(unit="ns"),
                 "gate_mode": Parameter("integer", role="analysis", choices=(0, 1)),
                 "pmin": number(0, unit="MeV/c"), "pmax": number(0, unit="MeV/c")}
    elif task == "crv_response":
        specs = {"period": enum("P4", "P3", "raw"), "tables": enum("vr5", "all", role="fidelity"),
                 "events": integer(), "background": Parameter("integer", role="scenario", choices=(0, 1)),
                 "seed": seed}
        if "response_config" in names:
            specs["response_config"] = Parameter("crv_response_config", role="fixed_configuration")
        for key in names:
            if key in specs:
                continue
            if key.startswith(("speed_", "atten_")) or key in ("time_constant", "pe_stretch"):
                specs[key] = number(0, positive=True, optional=True, role="calibration",
                                    unit="ns" if key == "time_constant" else "1")
            elif key.startswith("yield_"):
                specs[key] = number(0, optional=True, role="calibration", unit="photons/MeV")
            elif key in ("cross_talk", "min_voltage", "wf_noise", "background_scale", "photon_yield_scale"):
                specs[key] = number(0, 1 if key == "cross_talk" else None, optional=True, role="calibration",
                                    unit="V" if key in ("min_voltage", "wf_noise") else "1")
    elif task == "crv_design":
        from crvfastsim.design.kit_task import (ABSORBER_MATERIALS, BELOW_GDML, COINC_GROUPS, DEADTIME_CALIBRATIONS,
                                                    DEADTIME_RUNGS, NATIVE_SETS, OFFSET_ENDS, PLACE_POLICIES, PROFILES,
                                                    SAMPLES, TABLE_MODES, TIME_WINDOWS, WINDOW_SECTORS)

        def knob(kind, lo, hi, unit):   # empty = the stock value of each sector
            return Parameter(kind, unit, "physics_design", lo, hi, allow_empty=True)
        specs = {"n_layers": knob("integer", 1, 12, "count"), "counters_per_module": knob("integer", 2, 64, "count"),
                 "coincidence_layers": knob("integer", 1, 12, "count"),
                 "spare_layers": knob("integer", 0, 11, "count"), "thickness": knob("number", 2, 100, "mm"),
                 "width": knob("number", 2, 200, "mm"), "max_length": knob("number", 0, 10000, "mm"),
                 "absorber": knob("number", 0, 200, "mm"), "tilt_deg": knob("number", 0, 79.9, "deg"),
                 "fiber_diameter": knob("number", 0.2, 5, "mm"), "pe_threshold": knob("number", 0.5, 100, "PE"),
                 # mm across the bars from one layer to the next (empty = crs.layerOffset; re-tiled when placed)
                 "layer_offset": knob("number", 0, 500, "mm"),
                 # per-layer pattern instead: shift of layer j from layer 0 along the offset direction (all three or
                 # none; 4-layer designs; V (0, o, o, 0), zigzag (0, o, 0, o), ...; not with layer_offset)
                 **{f"layer_shift_{j}": knob("number", -500, 500, "mm") for j in (1, 2, 3)},
                 "absorber_material": Parameter("string", role="physics_design", choices=ABSORBER_MATERIALS,
                                                allow_empty=True),
                 # counter cross-section (empty = rectangular; "triangle" needs table_mode native, kit_uva.validate)
                 "profile": Parameter("string", role="physics_design", choices=PROFILES, allow_empty=True),
                 # interlocked prism modules (triangle, no tilt; empty = 0)
                 "interlock": Parameter("integer", "1", "physics_design", 0, 1, allow_empty=True),
                 # lookup tables (empty = scaled stock tables; native = the design's own endpoint-resident tables)
                 "table_mode": Parameter("string", role="fidelity", choices=TABLE_MODES, allow_empty=True),
                 "sample": enum(*SAMPLES, role="fidelity"), "dtype": enum("float64", "float32", role="fidelity"),
                 "pe_scale": number(0, role="calibration", positive=True), "kappa": number(0, role="scenario"),
                 "f_acc": number(0, 1, role="calibration"), "beta": number(0, role="calibration"),
                 "aging_c1": number(0, 1, role="scenario", positive=True),
                 "aging_ref": number(0, 1, role="calibration", positive=True), "max_muons": integer(0),
                 # cost-proxy weights per term (empty = the plain mean of the four terms; set all or none)
                 **{k: Parameter("number", "1", "scenario", 0, None, allow_empty=True)
                    for k in ("cost_w_scint", "cost_w_channels", "cost_w_absorber", "cost_w_fiber")},
                 # detector-envelope placement (crvfastsim.design.placement; empty policy = none)
                 "place_policy": Parameter("string", role="scenario", choices=PLACE_POLICIES, allow_empty=True),
                 "place_stagger_max": number(0, 500, unit="mm", role="scenario"),
                 "place_clearance": number(0, 50, unit="mm", role="scenario"),
                 "place_max_trim": number(0, 2000, unit="mm", role="scenario"),
                 "place_max_shift": number(0, 2000, unit="mm", role="scenario", positive=True),
                 "place_tie_walls": integer(0, 1, role="scenario"),
                 # layer_offset re-tiling where a chain's low end has no room (empty = strict)
                 "place_offset_ends": Parameter("string", role="scenario", choices=OFFSET_ENDS, allow_empty=True),
                 "place_remedies": Parameter("string", role="scenario", allow_empty=True),
                 # coincidence grouping of the finder model (empty = every sector alone; sector_type = Offline's)
                 "coinc_groups": Parameter("string", role="scenario", choices=COINC_GROUPS, allow_empty=True),
                 # the finder's coincidence time window (empty = none; stock = each sector's maxTimeDifference;
                 # offline_mc = stock with Offline MC's per-FEB phase and DB offsets, for Offline comparisons) and
                 # the side / top sectors' windows (empty = stock 10 / 20 ns)
                 "time_window": Parameter("string", role="scenario", choices=TIME_WINDOWS, allow_empty=True),
                 **{k: Parameter("number", "ns", "scenario", 0, 1000, exclusive_minimum=True, allow_empty=True)
                    for k in WINDOW_SECTORS},
                 # the finder's slope windows replacing the stock ones per sector, "T3=-6:6,..." (empty = stock)
                 "slope_windows": Parameter("string", role="scenario", allow_empty=True),
                 # the material between the MSC plane and the bars (empty = none, straight lines; a name = its
                 # endpoint-resident GDML, kit_task.BELOW_GDML; UVA route only)
                 "below": Parameter("string", role="fidelity", choices=tuple(BELOW_GDML), allow_empty=True),
                 # with below: scattered replica tracks per affected muon (0 = the material on the straight lines)
                 "below_replicas": integer(0, 64),
                 # module swap (crvfastsim.design.swap; empty swap_modules = none): modules, how many, replacement
                 "swap_modules": Parameter("string", role="physics_design", allow_empty=True),
                 "n_swap": knob("integer", 1, 200, "count"), "rep_n_layers": knob("integer", 1, 16, "count"),
                 "rep_counters": knob("integer", 1, 200, "count"),
                 "rep_coincidence_layers": knob("integer", 1, 16, "count"),
                 "rep_spare_layers": knob("integer", 0, 15, "count"), "rep_flip": knob("integer", 0, 1, "1"),
                 "rep_thickness": knob("number", 2, 110, "mm"), "rep_scint_share": knob("number", 0.01, 1, "1"),
                 "rep_width": knob("number", 2, 200, "mm"), "rep_pe_threshold": knob("number", 0.5, 100, "PE"),
                 "rep_fiber_diameter": knob("number", 0.2, 5, "mm"),
                 "rep_stack": Parameter("string", role="physics_design", choices=("uniform", "split"),
                                        allow_empty=True),
                 "rep_profile": Parameter("string", role="physics_design", choices=PROFILES, allow_empty=True),
                 "rep_optics": Parameter("string", role="fidelity", choices=("scaled", "native"), allow_empty=True),
                 "rep_table_set": Parameter("string", role="fidelity", choices=tuple(NATIVE_SETS), allow_empty=True),
                 "swap_rect_finder": Parameter("string", role="fidelity", choices=("any", "most_lit"),
                                               allow_empty=True),
                 "swap_mixed": Parameter("string", role="fidelity", choices=("either", "alone", "slots"),
                                         allow_empty=True),
                 # the stock deadtime ladder's per-sector, per-k calibration (endpoint-resident; empty = the rate
                 # model alone) and its rung
                 "deadtime_calibration": Parameter("string", role="calibration", choices=tuple(DEADTIME_CALIBRATIONS),
                                                   allow_empty=True),
                 "deadtime_rung": Parameter("string", role="calibration", choices=DEADTIME_RUNGS)}
    else:
        raise ValueError(f"fastsimkit: task {task!r} has no parameter schema")
    if task in SCALED_TASKS:
        for key in FIELD_SCALES:
            if key in names:
                specs[key] = number(0.5, 1.5, role="scenario")
    if set(specs) != set(names):
        raise ValueError(f"fastsimkit: parameter schema does not match task {task!r}")
    return specs


# Opt-in field-map scales (mu2efastsim.bfield_scale: ds_bscale -> DSMap and DSExtension, tsd_bscale -> TSdMap) on
# the beam tasks. A factor of exactly 1 is dropped from the validated parameters, so an unscaled request, its records
# and its bindings are the same as before the parameters existed.
FIELD_SCALES = ("ds_bscale", "tsd_bscale")
SCALED_TASKS = ("beam_point", "beam_sob", "beam_edep", "beam_edep_cpu")


def validate(task: str, params: dict, names, defaults=None) -> dict:
    """Fill defaults and enforce the same task domain before either endpoint dispatch."""
    if not isinstance(params, dict) or any(not isinstance(k, str) for k in params):
        raise ValueError("fastsimkit: params must be an object with string keys")
    defaults = defaults or {}
    extra = sorted(set(params) - set(names) - {"task"})
    missing = sorted(set(names) - set(params) - set(defaults))
    if extra or missing:
        raise ValueError(f"fastsimkit: task {task!r} takes {list(names)}; extra {extra}, missing {missing}")
    if "task" in params and params["task"] != task:
        raise ValueError(f"fastsimkit: expected task {task!r}")
    specs = schema(task, names)
    out = {key: specs[key].parse(task, key, params.get(key, defaults.get(key))) for key in names}
    for key in FIELD_SCALES:
        if out.get(key) == 1.0:
            del out[key]
    if task == "veto_c4":
        for lo, hi in (("dt_lo", "dt_hi"), ("pmin", "pmax")):
            if out[lo] >= out[hi]:
                raise ValueError(f"fastsimkit: {task} requires {lo} < {hi}")
        if out["gate_start_lo"] >= 0 and out["gate_end_hi"] >= 0 and out["gate_start_lo"] >= out["gate_end_hi"]:
            raise ValueError("fastsimkit: veto_c4 requires enabled gate_start_lo < gate_end_hi")
    if task == "crv_response":
        if out["tables"] == "all" and out["events"] == 0:
            raise ValueError("fastsimkit: crv_response events must be > 0 with tables=all")
        if "response_config" in out:
            from crvfastsim import response_config
            from crvfastsim.kit_task import KNOB_PARAMS
            response_config.apply_knobs(response_config.parse(out["response_config"], kit=True),
                                        {k: out[k] for k in KNOB_PARAMS})
    return out
