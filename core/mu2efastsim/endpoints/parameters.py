"""Dependency-free parameter admission for the kit and its streaming delegates: the Mu2e task schemas on
hependpoints.parameters (Parameter, integer/number/enum, validate).

These are structural/physical input domains, not commissioned physics envelopes.
Numbers must be JSON numbers; whole-valued floats remain compatible with Mu2eBO.
Empty strings retain the CRV task's existing omitted-knob convention.
"""
from __future__ import annotations

from functools import partial
import re
from typing import Any

from hependpoints import parameters as _hep

from . import plugins

LABEL = "fastsimkit"


class Parameter(_hep.Parameter):
    """hependpoints.parameters.Parameter with the kit's prefix and two Mu2e types: ``crv_response_config`` (inline
    JSON, canonicalized by crvfastsim.response_config) and ``geometry`` (a beam/geom name or an FNAL-storage path)."""
    LABEL = LABEL

    def parse(self, task: str, name: str, value: Any):
        prefix = f"{LABEL}: {task} {name}"
        if self.allow_empty and isinstance(value, str) and value == "":
            return ""
        if self.type == "crv_response_config":
            from crvfastsim import response_config
            if not isinstance(value, (str, dict)):
                raise ValueError(f"{prefix} must be a JSON object or inline JSON string")
            if isinstance(value, str) and value and not value.lstrip().startswith('{'):
                raise ValueError(f"{prefix} must be inline JSON, not a kit-host file path")
            return response_config.canonical(response_config.parse(value, kit=True))
        value = super().parse(task, name, value)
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


integer = partial(_hep.integer, cls=Parameter)
number = partial(_hep.number, cls=Parameter)
enum = partial(_hep.enum, cls=Parameter)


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
    elif plugins.for_task(task) is not None:     # a kit task plugin's own schema (endpoints.plugins)
        specs = plugins.for_task(task).parameter_schema(task, names)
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
    out = _hep.validate(task, params, names, defaults, schema=schema, label=LABEL)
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
