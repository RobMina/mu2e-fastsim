"""Bounded rendered beam-target FileRefs; not a general SimpleConfig or GDML loader.

The handoff mechanics (sha-pinned bounded read on the kit host, binding, job staging, consumption proof) are
hependpoints.handoff's; this module configures them for the Offline SimpleConfig target overlay (``HANDOFF``) and keeps
the content validator (``validate_text``) and the old function names.
"""
from __future__ import annotations

import math
import re

from hependpoints.handoff import Handoff

BASE = "Offline/Mu2eG4/geom/geom_common.txt"
FORMAT = "offline_simpleconfig"
MAX_BYTES = 256 * 1024
SCALARS = {"stoppingTarget.deltaZ", "stoppingTarget.z0InMu2e", "stoppingTarget.holeRadius",
           "protonabsorber.distFromTargetEnd"}
VECTORS = {"stoppingTarget.radii", "stoppingTarget.halfThicknesses", "stoppingTarget.zVars",
           "stoppingTarget.holeRadii"}
# Absorber switches an overlay may only turn off (beamfastsim then does not build that absorber).
ABSORBER_OFF = {"hasTSdA"}
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
DECLARATION = re.compile(r"\s*(double|bool|vector<\s*double\s*>)\s+([A-Za-z][A-Za-z0-9_.]*)\s*=\s*([^;]+);", re.S)
HEX = re.compile(r"[0-9a-f]{64}")


GEOMETRY_TASKS = ("beam_point", "beam_sob", "beam_edep", "beam_edep_cpu", "beam_centuple")   # tasks that take one target-geometry FileRef


def validate_text(data):
    """Only one approved base include followed by finite numeric target overrides is admitted."""
    if not isinstance(data, bytes) or not data or len(data) > MAX_BYTES:
        raise ValueError("fastsimkit: geometry must be nonempty and at most 256 KiB")
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("fastsimkit: geometry must be ASCII") from exc
    if any(ord(c) < 32 and c not in "\t\r\n" for c in text):
        raise ValueError("fastsimkit: geometry contains control characters")
    clean = re.sub(r"//[^\r\n]*", "", text).strip()
    include = re.match(r'\A#include\s+"' + re.escape(BASE) + r'"[ \t]*(?:\r?\n|$)', clean)
    if include is None:
        raise ValueError(f"fastsimkit: geometry must start with exactly one #include of {BASE}")
    pos, keys = include.end(), set()
    while clean[pos:].strip():
        match = DECLARATION.match(clean, pos)
        if match is None:
            raise ValueError("fastsimkit: unsupported geometry syntax or additional include")
        typ, key, raw = match.groups()
        if typ == "bool":
            if key not in ABSORBER_OFF or key in keys or raw.strip() != "false":
                raise ValueError(f"fastsimkit: only an absorber switch set to false may be a bool ({key!r})")
            keys.add(key)
            pos = match.end()
            continue
        is_vector = typ.startswith("vector")
        if key not in (VECTORS if is_vector else SCALARS) or key in keys:
            raise ValueError(f"fastsimkit: unsupported, mistyped or duplicate target geometry key {key!r}")
        raw = raw.strip()
        if is_vector:
            if not (raw.startswith("{") and raw.endswith("}")):
                raise ValueError(f"fastsimkit: {key} must be a numeric vector")
            values = raw[1:-1].split(",")
        else:
            values = [raw]
        if any(not re.fullmatch(NUMBER, v.strip()) or not math.isfinite(float(v)) for v in values):
            raise ValueError(f"fastsimkit: {key} requires finite numeric literals")
        numbers = [float(v) for v in values]
        if key in {"stoppingTarget.radii", "stoppingTarget.halfThicknesses", "stoppingTarget.deltaZ"} and min(numbers) <= 0:
            raise ValueError(f"fastsimkit: {key} must be positive")
        if key in {"stoppingTarget.holeRadius", "stoppingTarget.holeRadii"} and min(numbers) < 0:
            raise ValueError(f"fastsimkit: {key} must be nonnegative")
        keys.add(key)
        pos = match.end()
    if {"stoppingTarget.holeRadius", "stoppingTarget.holeRadii"} <= keys:
        raise ValueError("fastsimkit: scalar holeRadius is shadowed by holeRadii")
    return text, sorted(keys)


HANDOFF = Handoff(
    format=FORMAT, label="fastsimkit", noun="geometry", name="geom", kind="geom", key="geometry",
    param="geom", param_value="nominal", schema_version=1, max_bytes=MAX_BYTES,
    validate=lambda data: validate_text(data), tasks=GEOMETRY_TASKS,
    out_var="M2FS_OUT", path_var="M2FS_GEOMETRY", file_name="geometry.txt", proof_name="geometry-artifact.json",
    refused_roots=("pnfs",), refused_label="dCache (pnfs)",
    extra={"base_include": BASE, "coverage": "render-only; base/include dependencies remain site-resolved"},
    messages={"tasks": "files and inputs support only {tasks} target {noun}"})


def reference(files, inputs, params):
    """Validate the descriptor without reading it; retries can reuse the bound bytes."""
    return HANDOFF.reference(files, inputs, params)


def local_path(uri):
    return HANDOFF.local_path(uri)


def identity(artifact):
    return HANDOFF.identity(artifact)


def resolve(ref, saved=None):
    return HANDOFF.resolve(ref, saved=saved)


def validate_artifact(artifact):
    HANDOFF.validate_artifact(artifact)


def stage_shell(artifact):
    """Retain numeric candidate parameters with the job, never an arbitrary input-file payload."""
    return HANDOFF.stage_shell(artifact)


def verify_result(out, artifact):
    return HANDOFF.verify_result(out, artifact)
