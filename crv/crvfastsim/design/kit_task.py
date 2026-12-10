"""fastsimkit task `crv_design`: one CRV module design point (crvfastsim.design, W9) on one CPU node.

One point = `python -m crvfastsim.design.kit_task run`: the design applied to every Run 2 sector, the figures of
merit on a pinned CE-proxy muon sample, metrics.json for Mu2eBO. No GPU. The Run 2 lookup tables (the 12 v6_0 tables
of RUN2_SECTORS, about 0.3 GB) are Mu2e-internal: fetched per job from the CVMFS Stratum-1 into node tmpfs and
deleted by the EXIT trap (out/cleanup.txt, required by `results`). The muon sample is an endpoint-resident file
pinned by sha256 in the submission manifest and checked by the job before use (delegate: crvfastsim.design.kit_uva).

Params (Mu2eBO sends numbers as floats; empty = the stock value of each sector)
  design knobs  n_layers, thickness, width, max_length, absorber, tilt_deg, fiber_diameter, counters_per_module,
                coincidence_layers or spare_layers (k = N - spare in every sector), pe_threshold, layer_offset
                (module.Design; layer_offset: mm across the bars from one layer to the next, re-tiled by layout.py
                when placed, with the gap census of gaps.py against the stock offset)
  layer_shift_1, layer_shift_2, layer_shift_3  a per-layer offset pattern instead of layer_offset (all three or none):
                the shift of layers 1-3 from layer 0 along the offset direction, mm (module.Design.layer_shifts
                (0, s1, s2, s3); 4 layers; re-tiled and censused like layer_offset)
  absorber_material  G4_Al, MildSteel, G4_Pb, G4_POLYETHYLENE or empty (stock); one mode spec per material
  profile       empty or "rect" (rectangular counters); "triangle" (interleaved prisms, module.py) needs
                table_mode native
  interlock     empty or 0, or 1: interlocked prism modules (module.Design.interlock; triangle, no tilt)
  table_mode    empty = the stock v6_0 tables scaled to the counter (optics.OpticsConfig "scaled"); "native": the
                counters' own tables, an endpoint-resident set of NATIVE_SETS chosen by the counter (profile,
                thickness, width, fiber_diameter, which must be given and match one set), every file sha256-pinned
                at submit and checked by the job; the stock tables are still staged (the Run 2 reference)
  sample        the muon sample name (SAMPLES)
  dtype         float64 or float32
  pe_scale      optics calibration (0.847: stock Offline, Run 2 conditions; docs/design.md)
  kappa, f_acc, beta  deadtime model (deadtime.DeadtimeConfig)
  aging_c1, aging_ref light-yield constraint (fom.FomConfig)
  cost_w_scint, cost_w_channels, cost_w_absorber, cost_w_fiber  cost-proxy weights (fom.FomConfig.cost_weights);
                all empty = the plain mean of the four terms; set all four or none
  max_muons     0 = the whole sample
  place_policy  empty = no placement (module.build on the stock sector positions, as before); "first" or "each":
                lay the design out and place it in the detector envelope (design.placement), scoring every placed
                variant ("each": the base placement, or every remedy alone when it does not place)
  place_stagger_max, place_clearance, place_max_trim, place_max_shift  placement ranges [mm] (PlacementConfig);
                the joint stagger is the largest of place_stagger_max, then 10 mm steps down to 0, that places (a
                study may vary place_stagger_max as a knob; placement_stagger_mm reports the stagger used)
  place_tie_walls  1: the sectors of one wall (D1..D4) move together in the placement (PlacementConfig.tie_walls)
  place_offset_ends  layer_offset re-tiling where a chain's low end has no room (PlacementConfig.offset_ends): empty
                or "strict" (nothing gives), "clip" (the chain stops short at that end), "notch" (the fixed
                shielding is cut back; sectors in the way still clip) or "clip_shield" (clip only against the
                fixed shielding; sectors in the way move as in strict)
  place_remedies  ';'-separated remedies, move:<name>:<S1>,<S2>:<dx>,<dy>,<dz>:<max_mm> (move sectors),
                thin:<name>:<sheet>|<sheet>:<min_mm> (thin borated-poly sheets; sheet = G4 name, type<k> or label
                text) or movethin:<name>:<S1>,<S2>:<dx>,<dy>,<dz>:<max_mm>:<sheet>|<sheet>:<min_mm> (both)
  coinc_groups  empty = every sector searched alone for coincidences (as before); "sector_type": Offline's
                CrvCoincidenceFinder grouping, every sector searched with the others of its crs.sectorType, each hit
                with its own sector's cuts (fom.sector_type_groups; placed fillers join their parent's group)
  time_window   empty = no coincidence time window (as before); "stock": the finder's time window on the layer
                pulse times (veto.TimeWindowConfig, calibrated defaults), each sector's maxTimeDifference
  window_side, window_top  ns, with time_window stock: the window of the side (R, L) or top (T) sectors and their
                placed fillers; empty = the stock 10 / 20 ns
  slope_windows  empty = Offline's stock finder slope windows (as before); "T3=-6:6,R1=-5:5": the named stock
                sectors' slope window (minSlope:maxSlope) replaced, their placed fillers included (fom.FomConfig)
Metrics: METRICS (inefficiency and its error, deadtime_rate_ratio, ly_margin, cost and its four terms, ...); with a
placement also PLACEMENT_METRICS (feasible, largest shift, sheet move and thinnest sheet, shield modified, remedy,
joint stagger); with layer_offset or layer_shift_* also CENSUS_METRICS (the offset (the mean step of a pattern), the
span of the per-layer shifts, gap census ok and its violations, counters added by the re-tiling).
"""
from __future__ import annotations

import re

# static names only: the kit process imports this module without numpy
INT_KNOBS = ("n_layers", "counters_per_module", "coincidence_layers", "spare_layers")
SHIFT_KNOBS = ("layer_shift_1", "layer_shift_2", "layer_shift_3")   # -> module.Design.layer_shifts (0, s1, s2, s3)
FLOAT_KNOBS = ("thickness", "width", "max_length", "absorber", "tilt_deg", "fiber_diameter", "pe_threshold",
               "layer_offset") + SHIFT_KNOBS
KNOBS = INT_KNOBS + FLOAT_KNOBS
ABSORBER_MATERIALS = ("G4_Al", "MildSteel", "G4_Pb", "G4_POLYETHYLENE")   # = module.ABSORBER_MATERIALS (tested)
COST_WEIGHTS = {"cost_w_scint": "scint_m3", "cost_w_channels": "channels", "cost_w_absorber": "absorber_t",
                "cost_w_fiber": "fiber_m_mm2"}   # param -> fom.COST_TERMS key
PLACE = ("place_policy", "place_stagger_max", "place_clearance", "place_max_trim", "place_max_shift", "place_tie_walls",
         "place_offset_ends", "place_remedies")
OFFSET_ENDS = ("strict", "clip", "notch", "clip_shield")   # = placement.OFFSET_ENDS (tested)
PLACE_POLICIES = ("first", "each")       # = placement.POLICIES (tested)
COINC_GROUPS = ("sector_type",)          # coinc_groups values (empty = every sector alone)
TIME_WINDOWS = ("stock", "offline_mc")  # time_window values (empty = no time window; offline_mc adds the MC terms)
WINDOW_SECTORS = {"window_side": ("R", "L"), "window_top": ("T",)}   # param -> stock sector-name initials
DESIGN_STRINGS = ("absorber_material", "profile")   # string-valued module.Design keys
PROFILES = ("rect", "triangle")                    # = module.PROFILES (tested)
TABLE_MODES = ("native",)                          # table_mode values (empty = scaled stock tables)
# endpoint-resident table sets (table_mode native) under <crv_design data>/tables/<name>/, the TABLES names of the
# Run 2 lengths, generated by crvfastsim.lookupgen for the counter below (fiber_x: the fibre's offset from the
# prism's centroid towards its apex, mm; the table's provenance records it). tol (mm, default NATIVE_TOL): how far a
# point's thickness, width and fiber_diameter may be from the set's. The rectangle set was generated at its design's
# knobs rounded to 0.01 mm (design A of the stock checks), so it serves that point's unrounded campaign knobs too.
NATIVE_TOL = 1e-6
NATIVE_SETS = {
    "tri_t30p00_w42p38_f1p5_h12p75": dict(profile="triangle", thickness=30.0, width=42.38, fiber_diameter=1.548,
                                          fiber_x=2.75),
    "tri_t20p00_w40p00_f1p5_h8p50": dict(profile="triangle", thickness=20.0, width=40.0, fiber_diameter=1.548,
                                         fiber_x=1.833333),
    "t30p00_w42p38_f1p5_s21p46": dict(profile="rect", thickness=30.0, width=42.38, fiber_diameter=1.548, tol=0.01),
}
FIXED = (("absorber_material", "profile", "interlock", "table_mode",
         "sample", "dtype", "pe_scale", "kappa", "f_acc", "beta", "aging_c1", "aging_ref",
         "max_muons") + tuple(COST_WEIGHTS) + PLACE + ("coinc_groups", "time_window") + tuple(WINDOW_SECTORS)
         + ("slope_windows",))
PARAMS = KNOBS + FIXED
DEFAULTS = {**{k: "" for k in KNOBS}, "absorber_material": "", "profile": "", "interlock": "",
            "table_mode": "",
            "sample": "run2_ce_proxy_v1", "dtype": "float64",
            "pe_scale": 0.847, "kappa": 1.0, "f_acc": 0.5, "beta": 1.0, "aging_c1": 0.94 ** 5, "aging_ref": 0.86,
            "max_muons": 0, **{k: "" for k in COST_WEIGHTS}, "place_policy": "", "place_stagger_max": 60.0,
            "place_clearance": 3.0, "place_max_trim": 120.0, "place_max_shift": 500.0, "place_tie_walls": 0,
            "place_offset_ends": "", "place_remedies": "",
            "coinc_groups": "", "time_window": "", **{k: "" for k in WINDOW_SECTORS}, "slope_windows": ""}
# file names under the endpoint's crv_design data dir: generated lines (v1) or CRV-entry states (design.sample);
# dev10m/dev60m: device CRY Run 2 + device overburden (design.device_sample, float64), 10M / 60M CRY events
SAMPLES = {"run2_ce_proxy_v1": "run2_ce_proxy_v1.npz", "run2_ce_entry_v1": "run2_ce_entry_v1.npz",
           "run2_ce_entry_dev10m_v1": "run2_ce_entry_dev10m_v1.npz", "run2_ce_entry_dev60m_v1": "run2_ce_entry_dev60m_v1.npz"}
# sha256 of each sample file, for the mounted (EAF) route, which has no endpoint shell to fingerprint it at submit:
# the job checks its file against this pin (the Slurm route pins the fingerprint it takes at submit instead)
SAMPLE_SHA256 = {"run2_ce_proxy_v1": "d89093f32a1b0b9104d8d5c2c6718f975bf90f97fb1be65761e5d74b1cd10868",
                 "run2_ce_entry_v1": "3f7239d0cc8383650bd622fdee1fb8f3b9d14bead2ccd6675c6a23d4438a4230",
                 "run2_ce_entry_dev10m_v1": "3c3768134278f7503b9f7f664bbc77f3876fed2f94e7fc6d366277095741e6a0",
                 "run2_ce_entry_dev60m_v1": "493bd882ba96d876c279f0aa8dfbed2f001e26d10e5262548324aeea664c4fe7"}
METRICS = ("inefficiency", "inefficiency_err", "inefficiency_covered", "uncovered_fraction", "stopped_fraction",
           "deadtime_rate_ratio",
           "ly_margin", "cost", "cost_scint", "cost_channels", "cost_absorber", "cost_fiber", "n_muons", "n_bars",
           "wall_s")
PLACEMENT_METRICS = ("placement_feasible", "placement_shift_max_abs_mm", "placement_sheet_move_max_mm",
                     "placement_sheet_min_thickness_mm", "placement_shield_modified", "placement_remedy_mm",
                     "placement_n_variants", "placement_stagger_mm")
CENSUS_METRICS = ("layer_offset_mm", "layer_shift_span_mm", "gap_census_ok", "gap_census_n_violations",
                  "offset_extension_counters", "offset_clip_max_mm", "offset_notch_max_mm")
METRICS = METRICS + PLACEMENT_METRICS + CENSUS_METRICS
TABLES = tuple(f"LookupTable_{t}" for t in ("1045_1", "1550_1", "2100_1", "2370_1", "3040_0", "3200_0", "4550_0",
                                             "5000_1", "5700_0", "6000_0", "6000_1", "6900_1"))
RESOURCES = dict(cores=2, mem_gb=8, gpus=0, gpu_type="", minutes=30)
# prisms carry twice the counters: float64 scoring of the 885k-muon sample peaked at 13.5 GB (G1, 2026-12-01)
RESOURCES_TRIANGLE = dict(RESOURCES, mem_gb=18)
# placed or time-windowed rectangles on the 885k-muon sample: R3 placed scoring (no window) peaked at 10.5 GB and the
# kit's 8 GB ran out of memory with the time window (G1, 2026-12-05)
RESOURCES_PLACED = dict(RESOURCES, mem_gb=16)

BODY = ('MU=@sample_path@\n'
        'echo "@sample_sha256@  $MU" | sha256sum -c - > /dev/null || { echo "sample $MU does not match its pin"; exit 3; }\n'
        'T python -m crvfastsim.design.kit_task run --out "$M2FS_OUT" --muons "$MU" --lookup-dir "$L" '
        + " ".join(f"--{k.replace('_', '-')} @p_{k}@" for k in ("dtype", "pe_scale", "kappa", "f_acc", "beta",
                                                               "aging_c1", "aging_ref", "max_muons"))
        + " --design " + " ".join(f"{k}=@p_{k}@" for k in KNOBS + DESIGN_STRINGS + ("interlock",))
        + " --cost-weights " + " ".join(f"{k}=@p_{k}@" for k in COST_WEIGHTS)
        + " " + " ".join(f"--{k.replace('_', '-')} @p_{k}@" for k in PLACE + ("coinc_groups", "time_window"))
        + " --windows " + " ".join(f"{k}=@p_{k}@" for k in WINDOW_SECTORS)
        + " --slope-windows @p_slope_windows@"
        + ' --table-mode @table_mode@ --native-lookup-dir "${NAT:-}"'
        + ' > "$M2FS_OUT/point.txt" 2>&1 || { tail -20 "$M2FS_OUT/point.txt"; exit 6; }\n'
        'tail -c 400 "$M2FS_OUT/point.txt"\n')


def native_set(p):
    """The NATIVE_SETS name matching a point's counter (validated params: profile, thickness, width,
    fiber_diameter); raises ValueError when they are not all given or no set matches."""
    want = {"profile": p.get("profile") or "rect"}
    for k in ("thickness", "width", "fiber_diameter"):
        if p.get(k, "") == "":
            raise ValueError(f"crv_design: table_mode native needs {k} (the counter of a NATIVE_SETS entry)")
        want[k] = float(p[k])
    for name, c in NATIVE_SETS.items():
        tol = c.get("tol", NATIVE_TOL)
        if c["profile"] == want["profile"] and all(abs(c[k] - want[k]) <= tol for k in ("thickness", "width",
                                                                                      "fiber_diameter")):
            return name
    raise ValueError(f"crv_design: no native table set for {want}; sets: {sorted(NATIVE_SETS)}")


def design_dict(pairs):
    """module.Design keys from KEY=VALUE words (empty value = stock, omitted)."""
    out = {}
    for w in pairs:
        k, _, v = w.partition("=")
        if k not in KNOBS + DESIGN_STRINGS + ("interlock",):
            raise ValueError(f"crv_design: unknown design key {k!r}")
        if v == "":
            continue
        if k == "interlock":                   # run CLI only (the kit refuses triangles)
            out[k] = bool(int(float(v)))
            continue
        out[k] = v if k in DESIGN_STRINGS else (int(float(v)) if k in INT_KNOBS else float(v))
    shifts = [out.pop(k) for k in SHIFT_KNOBS if k in out]
    if shifts and len(shifts) != len(SHIFT_KNOBS):
        raise ValueError(f"crv_design: set all of {SHIFT_KNOBS} or none")
    if shifts:
        out["layer_shifts"] = (0.0, *shifts)
    return out


def cost_weights(pairs):
    """fom.FomConfig.cost_weights from KEY=VALUE words over COST_WEIGHTS: () when every value is empty (equal
    weights), all four when every value is set; a partial set raises."""
    vals = {}
    for w in pairs:
        k, _, v = w.partition("=")
        if k not in COST_WEIGHTS:
            raise ValueError(f"crv_design: unknown cost weight {k!r}")
        vals[k] = v
    given = {k: v for k, v in vals.items() if v != ""}
    if not given:
        return ()
    if set(given) != set(COST_WEIGHTS):
        raise ValueError(f"crv_design: set all of {tuple(COST_WEIGHTS)} or none, got {tuple(given)}")
    return tuple((COST_WEIGHTS[k], float(given[k])) for k in COST_WEIGHTS)


_NUM, _SHEET = r"[-+0-9.eE]+", r"[\w][\w .-]*(\|[\w][\w .-]*)*"
_MOVE = rf"[\w]+(,[\w]+)*:{_NUM},{_NUM},{_NUM}:{_NUM}"
_REMEDY = re.compile(rf"^(move:[\w.-]+:{_MOVE}|thin:[\w.-]+:{_SHEET}:{_NUM}|movethin:[\w.-]+:{_MOVE}:{_SHEET}:{_NUM})$")


def remedy_words(text):
    """The place_remedies items (placement.parse_remedies syntax), checked without numpy; raises ValueError."""
    items = [x.strip() for x in (text or "").split(";") if x.strip()]
    for it in items:
        if not _REMEDY.match(it):
            raise ValueError(f"crv_design: remedy {it!r}: expected move:name:S1,S2:dx,dy,dz:max, "
                             "thin:name:sheet|sheet:min_mm or movethin:name:S1,S2:dx,dy,dz:max:sheet|sheet:min_mm")
    names = [it.split(":")[1] for it in items]
    if len(set(names)) != len(names):
        raise ValueError("crv_design: remedy names must be unique")
    return items


def metrics_of(r):
    m = {k: r[k] for k in ("inefficiency", "inefficiency_err", "inefficiency_covered", "uncovered_fraction", "stopped_fraction",
                           "deadtime_rate_ratio", "ly_margin", "cost", "n_muons", "n_bars", "wall_s")}
    m.update(cost_scint=r["cost_rel"]["scint_m3"], cost_channels=r["cost_rel"]["channels"],
             cost_absorber=r["cost_rel"]["absorber_t"], cost_fiber=r["cost_rel"]["fiber_m_mm2"])
    if "placement" in r:                       # only with a placement: the default metrics are unchanged
        pl = r["placement"]
        m.update(placement_feasible=pl["feasible"], placement_shift_max_abs_mm=pl["shift_max_abs_mm"],
                 placement_sheet_move_max_mm=pl["sheet_move_max_mm"],
                 placement_sheet_min_thickness_mm=pl["sheet_min_thickness_mm"],
                 placement_shield_modified=pl["shield_modified"],
                 placement_remedy_mm=(pl["remedy"] or {}).get("amount_mm", 0.0),
                 placement_n_variants=len(r["placement_variants"]), placement_stagger_mm=pl["stagger_mm"])
    if "gap_census" in r:                      # only with Design.layer_offset
        gc = r["gap_census"]
        m.update(layer_offset_mm=gc["layer_offset_mm"],
                 layer_shift_span_mm=max(gc["layer_shifts_mm"]) - min(gc["layer_shifts_mm"]), gap_census_ok=gc["ok"],
                 gap_census_n_violations=gc["n_violations"], offset_extension_counters=gc["extension_counters"],
                 offset_clip_max_mm=gc["clip_max_mm"], offset_notch_max_mm=gc["notch_max_mm"])
    return {k: float(v) for k, v in m.items()}


def placement_config(policy, stagger_max, clearance, max_trim, max_shift, remedies, tie_walls=0, offset_ends=""):
    """fom.FomConfig.placement from the place_* params; None when policy is empty."""
    if not policy:
        return None
    from . import placement as P
    top = float(stagger_max)
    stag = tuple(sorted({top - 10.0 * i for i in range(int(top // 10.0) + 1)} | {0.0}, reverse=True)) if top > 0 \
        else (0.0,)
    return P.PlacementConfig(stagger_mm=stag, clearance=float(clearance), max_trim=float(max_trim),
                             max_shift=float(max_shift), remedies=P.parse_remedies(remedies), policy=policy,
                             tie_walls=bool(int(float(tie_walls or 0))), offset_ends=offset_ends or "strict")


def coincidence_groups(mode, counters):
    """fom.FomConfig.coincidence_groups from the coinc_groups param: () when empty, Offline's sector-type grouping
    of the counters file for "sector_type"."""
    if not mode:
        return ()
    if mode not in COINC_GROUPS:
        raise ValueError(f"crv_design: coinc_groups {mode!r}: expected one of {COINC_GROUPS} or empty")
    from . import fom
    return fom.sector_type_groups(counters)


def time_window(mode, pairs):
    """fom.FomConfig.time_window from the time_window and window_* params: None when empty; "stock" with each
    sector's max_dt, the window_* values (ns, "k=v" pairs, empty = stock) replacing it in the sectors whose stock
    parent starts with the param's initials (veto.TimeWindowConfig.type_windows); "offline_mc" the same plus the
    timing terms only Offline's MC has (veto.OFFLINE_MC: per-FEB digitisation phase, DB offsets), to compare with
    Offline references."""
    vals = {}
    for kv in pairs:
        k, _, v = kv.partition("=")
        if k not in WINDOW_SECTORS:
            raise ValueError(f"crv_design: unknown window param {k!r}")
        if v not in ("", "None"):
            vals[k] = float(v)
            if not vals[k] > 0:
                raise ValueError(f"crv_design: {k} must be > 0 ns, got {v}")
    if not mode:
        if vals:
            raise ValueError(f"crv_design: {sorted(vals)} need a time_window")
        return None
    if mode not in TIME_WINDOWS:
        raise ValueError(f"crv_design: time_window {mode!r}: expected one of {TIME_WINDOWS} or empty")
    from . import veto as V
    extra = V.OFFLINE_MC if mode == "offline_mc" else {}
    return V.TimeWindowConfig(type_windows=tuple((init, vals[k]) for k, inits in WINDOW_SECTORS.items() if k in vals
                                                 for init in inits), **extra)


_SLOPE = re.compile(r"^([A-Z][A-Za-z0-9]*)=([-+]?\d+(?:\.\d*)?):([-+]?\d+(?:\.\d*)?)$")


def slope_windows(text):
    """fom.FomConfig.slope_windows from the slope_windows param, checked without numpy: () when empty; else
    "SECTOR=MIN:MAX" items, comma-separated (e.g. "T3=-6:6"), each replacing that stock sector's finder slope window
    (Offline's minSlope / maxSlope, dz per layer step over the layer pitch). Raises ValueError."""
    out = []
    for it in (x.strip() for x in (text or "").split(",")):
        if not it:
            continue
        m = _SLOPE.match(it)
        if not m or not float(m.group(2)) < float(m.group(3)):
            raise ValueError(f"crv_design: slope window {it!r}: expected SECTOR=MIN:MAX with MIN < MAX, e.g. T3=-6:6")
        out.append((m.group(1), float(m.group(2)), float(m.group(3))))
    names = [n for n, _, _ in out]
    if len(set(names)) != len(names):
        raise ValueError("crv_design: slope_windows names each sector once")
    return tuple(out)


def parser(prog="python -m crvfastsim.design.kit_task run"):
    """The job-side arguments (run; scan.py adds its own)."""
    import argparse
    p = argparse.ArgumentParser(prog=prog)
    p.add_argument("--out", required=True)
    p.add_argument("--muons", required=True)
    p.add_argument("--lookup-dir", required=True)
    p.add_argument("--dtype", required=True, choices=("float32", "float64"))
    for k in ("pe_scale", "kappa", "f_acc", "beta", "aging_c1", "aging_ref"):
        p.add_argument("--" + k.replace("_", "-"), type=float, required=True)
    p.add_argument("--max-muons", type=int, default=0)
    p.add_argument("--design", nargs="*", default=[])
    p.add_argument("--cost-weights", nargs="*", default=[])
    p.add_argument("--place-policy", default="", choices=("",) + PLACE_POLICIES)
    for k in ("place_stagger_max", "place_clearance", "place_max_trim", "place_max_shift"):
        p.add_argument("--" + k.replace("_", "-"), type=float, default=DEFAULTS[k])
    p.add_argument("--place-tie-walls", type=float, default=DEFAULTS["place_tie_walls"])
    p.add_argument("--place-offset-ends", default="", choices=("",) + OFFSET_ENDS)
    p.add_argument("--place-remedies", default="")
    p.add_argument("--coinc-groups", default="", choices=("",) + COINC_GROUPS)
    p.add_argument("--time-window", default="", choices=("",) + TIME_WINDOWS)
    p.add_argument("--windows", nargs="*", default=[])
    p.add_argument("--slope-windows", default="",
                   help="finder slope windows replacing the stock ones, SECTOR=MIN:MAX,...")
    p.add_argument("--table-mode", default="scaled", choices=("scaled", "native"),
                   help="optics: stock tables scaled to the counter, or the counters' own tables (--native-lookup-dir)")
    p.add_argument("--native-lookup-dir", default="", help="the design counters' own tables (table mode native)")
    p.add_argument("--prism-finder-positions", default="weighted", choices=("weighted", "most_lit"),
                   help="triangular prisms: the finder's layer position (PE-weighted mean, or the stock most-lit counter)")
    p.add_argument("--finder-slope-test", default="stock", choices=("stock", "line"),
                   help="the finder's slope test: stock (Offline's consecutive-slope window and spread cuts) or line "
                        "(one straight line through every hit counter, its slope in the window; FomConfig)")
    p.add_argument("--no-finder-cuts", action="store_true",
                   help="diagnostic: k-of-N and threshold only (FomConfig.finder_cuts False)")
    p.add_argument("--native-model-scale", type=float, default=None,
                   help="native tables: optical-model scale (default optics.V6_OVER_CURRENT)")
    return p


def setup(a):
    """(ctx, cfg, muons) of parsed job arguments: the scoring set-up every point of a job shares."""
    import dataclasses

    import numpy as np

    from . import deadtime as DT
    from . import fom
    from . import optics as O
    remedy_words(a.place_remedies)
    ctx = fom.Context(lookup_dir=a.lookup_dir, native_lookup_dir=a.native_lookup_dir or None)
    sw = slope_windows(a.slope_windows)
    unknown = sorted(set(n for n, _, _ in sw) - set(ctx.cuts))
    if unknown:
        raise SystemExit(f"crv_design: slope_windows: no stock sector {unknown}")
    if sw and a.no_finder_cuts:
        raise SystemExit("crv_design: slope_windows need the finder cuts")
    native = {} if a.table_mode == "scaled" else dict(
        table_mode="native", **({} if a.native_model_scale is None else {"native_model_scale": a.native_model_scale}))
    cfg = fom.FomConfig(optics=O.OpticsConfig(pe_scale=a.pe_scale, **native),
                        deadtime=DT.DeadtimeConfig(kappa=a.kappa, f_acc=a.f_acc, beta=a.beta),
                        aging_c1=a.aging_c1, aging_ref=a.aging_ref, cost_weights=cost_weights(a.cost_weights),
                        finder_cuts=not a.no_finder_cuts, prism_finder_positions=a.prism_finder_positions,
                        placement=placement_config(a.place_policy, a.place_stagger_max, a.place_clearance,
                                                   a.place_max_trim, a.place_max_shift, a.place_remedies,
                                                   a.place_tie_walls, a.place_offset_ends),
                        coincidence_groups=coincidence_groups(a.coinc_groups, ctx.counters))
    if a.finder_slope_test != "stock" and a.no_finder_cuts:
        raise SystemExit("crv_design: finder_slope_test needs the finder cuts")
    cfg = dataclasses.replace(cfg, time_window=time_window(a.time_window, a.windows), slope_windows=sw,
                              finder_slope_test=a.finder_slope_test)
    z = np.load(a.muons)
    n = len(z["p"]) if a.max_muons <= 0 else min(a.max_muons, len(z["p"]))
    muons = dict(origin=z["origin"][:n], direction=z["direction"][:n], p=z["p"][:n])
    return ctx, cfg, muons


def check_tables(r, a):
    """Stop the job when the point read a substituted lookup table."""
    if r["table_substitutions"]:
        raise SystemExit(f"crv_design: lookup tables missing from {a.lookup_dir}: {sorted(r['table_substitutions'])}")
    if r.get("native_table_substitutions"):
        raise SystemExit(f"crv_design: native tables missing from {a.native_lookup_dir}: "
                         f"{sorted(r['native_table_substitutions'])}")


def run(argv=None):
    """The job side: evaluate one design point, write eval.json and metrics.json into --out."""
    import dataclasses
    import json
    import os

    import numpy as np

    from . import fom
    from . import module as M
    from .approximations import WORKFLOW
    a = parser().parse_args(argv)
    design = M.Design(**design_dict(a.design))
    ctx, cfg, muons = setup(a)
    r = fom.evaluate(design, muons, ctx, cfg, None, np.float64 if a.dtype == "float64" else np.float32)
    check_tables(r, a)
    if "counters_text" in r:                   # the placed layout: what a stock reference of this point is built on
        with open(os.path.join(a.out, "crv_counters_placed.txt"), "w") as f:
            f.write(r.pop("counters_text"))
    r["config"] = dict(fom=dataclasses.asdict(cfg), muons=os.path.basename(a.muons), design=design.as_dict())
    r["approximations"] = WORKFLOW.select("default").record()
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(r, f, indent=1, default=float)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(metrics_of(r), f)
    print(json.dumps(metrics_of(r)))
    return 0


def mounted_body(code_pin, tables):
    """The job body on an endpoint that mounts FNAL storage (EAF): the shared code checkout (code_pin: the kit's
    _CODE_PIN refuses uncommitted changes and records the commit), the Run 2 tables fetched into tmpfs and deleted on
    exit (tables: the kit's _TABLES block; out/cleanup.txt is required by results), the sample read from
    <fnal_data>/crv_design/ and checked against SAMPLE_SHA256, then the same run as the Slurm route."""
    cases = "".join(f'  {k}) MU=@fnal_data@/crv_design/{SAMPLES[k]}; SHA={SAMPLE_SHA256[k]};;\n' for k in SAMPLES)
    run = (BODY.replace("MU=@sample_path@\n", "").replace("@sample_sha256@", "$SHA")
           .replace("@table_mode@", "scaled"))           # native tables are UVA-resident only (mounted_resources)
    return ("@runtime_a@" + code_pin + "export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2\n"
            + tables.replace("@tables@", " ".join(TABLES))
            + "case @p_sample@ in\n" + cases + '  *) echo "unknown sample"; exit 2;;\nesac\n' + run)


def mounted_resources(params, resources_cls):
    """The mounted-route (EAF) request, which the UVA delegate never asks for (it sizes its own). The native table
    sets are endpoint-resident on UVA only, so the mounted body runs the scaled stock tables and refuses table_mode
    native here (and with it the triangles, which need it)."""
    if params.get("table_mode") == "native":
        raise ValueError("crv_design: table_mode native (and with it profile triangle) runs on the UVA route only; "
                         "its counter tables are not on FNAL storage")
    return resources_cls(**RESOURCES)


def _check(params):
    from . import kit_uva
    kit_uva.validate(params)


def register(tasks, task_cls, resources_cls, delegates=None, mounted=None):
    """Add crv_design to a fastsimkit TASKS dict; with `delegates`, its Slurm-over-SSH handler (kit_uva). mounted: the
    kit's {"code_pin", "tables"} shell blocks for the mounted (EAF) body (default: read from mu2efastsim.endpoints.kit)."""
    if mounted is None:
        from mu2efastsim.endpoints import kit
        mounted = {"code_pin": kit._CODE_PIN, "tables": kit._TABLES}
    tasks["crv_design"] = task_cls(params=PARAMS, metrics=METRICS, resources=resources_cls(**RESOURCES),
                                   body=mounted_body(mounted["code_pin"], mounted["tables"]), defaults=dict(DEFAULTS),
                                   check=_check, sizer=lambda p: mounted_resources(p, resources_cls))
    if delegates is not None:
        from . import kit_uva
        delegates["crv_design"] = kit_uva.Delegate


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2 or sys.argv[1] != "run":
        raise SystemExit("usage: python -m crvfastsim.design.kit_task run ...")
    sys.exit(run(sys.argv[2:]))
