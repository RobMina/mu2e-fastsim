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
  swap_modules  empty = the design above (as before); "S.m<i>,...": a module swap (design.swap) on the stock Run 2
                CRV instead (every design knob, placement and table_mode empty): the first n_swap modules of the list
                are emptied and refilled inside their stock envelope by the replacement rep_*
  n_swap        modules swapped (the first n of swap_modules; empty = all)
  rep_*         swap.Replacement: rep_n_layers, rep_stack (uniform / split), rep_thickness or rep_scint_share,
                rep_counters, rep_width (prisms; rectangles of that width), rep_profile, rep_coincidence_layers
                or rep_spare_layers (k = N - spare), rep_pe_threshold, rep_fiber_diameter, rep_flip (0/1), rep_optics (scaled / native),
                rep_table_set (a NATIVE_SETS name: native prisms read it, scaled prisms read it as the reference
                prism; empty for rectangles on the scaled stock tables)
  swap_rect_finder  the finder for rectangles, stock and swapped alike: any (default, Offline's search over hit
                combinations) or most_lit (the most-lit counter per layer); swap_mixed  the search of swapped
                modules with another layer count: either (default), alone or slots (swap.evaluate)
  deadtime_calibration  empty = the rate model alone (deadtime_rate_ratio, as before); a DEADTIME_CALIBRATIONS name:
                the stock deadtime ladder's per-sector, per-k calibration (crvfastsim.deadtime, schema 2), an
                endpoint-resident file pinned by sha256 like the sample; the point then also reports its absolute
                deadtime and how many sectors carry it from another k (deadtime_n_extrapolated); its
                deadtime_rate_ratio then comes from the calibration's per-sector, per-k rates instead of the
                rate model, so campaigns do not mix points with and without one
  deadtime_rung the calibration's rung (DEADTIME_RUNGS, default qualB)
Metrics: METRICS (inefficiency and its error, deadtime_rate_ratio, ly_margin, cost and its four terms, ...); with a
placement also PLACEMENT_METRICS (feasible, largest shift, sheet move and thinnest sheet, shield modified, remedy,
joint stagger); with layer_offset or layer_shift_* also CENSUS_METRICS (the offset (the mean step of a pattern), the
span of the per-layer shifts, gap census ok and its violations, counters added by the re-tiling); with a deadtime
calibration also DEADTIME_METRICS.
"""
from __future__ import annotations

import math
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
# endpoint-resident deadtime calibrations (schema 2, crvfastsim.deadtime.scan output) under <crv_design data>/; the
# file holds measured stock deadtime, so it lives on the endpoint, not in this repository
DEADTIME_CALIBRATIONS = {"stock_v1": "deadtime/crv_deadtime_calibration_v1.json"}
DEADTIME_RUNGS = ("standard", "start1680", "qualB")
# module swap (design.swap): knobs and fixed strings; numpy-free names here, the job builds swap.Replacement
SWAP_INT = ("n_swap", "rep_n_layers", "rep_counters", "rep_coincidence_layers", "rep_spare_layers", "rep_flip")
SWAP_FLOAT = ("rep_thickness", "rep_scint_share", "rep_width", "rep_pe_threshold", "rep_fiber_diameter")
SWAP_STRINGS = ("swap_modules", "rep_stack", "rep_profile", "rep_optics", "rep_table_set", "swap_rect_finder",
                "swap_mixed")
SWAP_CHOICES = {"rep_stack": ("uniform", "split"), "rep_profile": PROFILES, "rep_optics": ("scaled", "native"),
                "swap_rect_finder": ("any", "most_lit"), "swap_mixed": ("either", "alone", "slots")}
SWAP = SWAP_INT + SWAP_FLOAT + SWAP_STRINGS
SWAP_METRICS = ("inefficiency_stock", "delta_inefficiency", "delta_inefficiency_err", "gain", "module_cost",
                "channels_added", "ly_ratio", "n_affected", "n_swap", "rep_thickness_mm", "rep_width_mm",
                "rep_counters_per_layer")
_MODULE = re.compile(r"^[A-Za-z][A-Za-z0-9]*\.m[0-9]+$")
FIXED = (("absorber_material", "profile", "interlock", "table_mode",
         "sample", "dtype", "pe_scale", "kappa", "f_acc", "beta", "aging_c1", "aging_ref",
         "max_muons") + tuple(COST_WEIGHTS) + PLACE + ("coinc_groups", "time_window") + tuple(WINDOW_SECTORS)
         + ("slope_windows", "below", "below_replicas", "deadtime_calibration", "deadtime_rung"))
PARAMS = KNOBS + FIXED + SWAP
DEFAULTS = {**{k: "" for k in KNOBS}, "absorber_material": "", "profile": "", "interlock": "",
            "table_mode": "",
            "sample": "run2_ce_proxy_v1", "dtype": "float64",
            "pe_scale": 0.847, "kappa": 1.0, "f_acc": 0.5, "beta": 1.0, "aging_c1": 0.94 ** 5, "aging_ref": 0.86,
            "max_muons": 0, **{k: "" for k in COST_WEIGHTS}, "place_policy": "", "place_stagger_max": 60.0,
            "place_clearance": 3.0, "place_max_trim": 120.0, "place_max_shift": 500.0, "place_tie_walls": 0,
            "place_offset_ends": "", "place_remedies": "",
            "coinc_groups": "", "time_window": "", **{k: "" for k in WINDOW_SECTORS}, "slope_windows": "",
            **{k: "" for k in SWAP}, "below": "", "below_replicas": 16,
            "deadtime_calibration": "", "deadtime_rung": "qualB"}
# file names under the endpoint's crv_design data dir: generated lines (v1) or CRV-entry states (design.sample);
# dev10m/dev60m: device CRY Run 2 + device overburden (design.device_sample, float64), 10M / 60M CRY events
SAMPLES = {"run2_ce_proxy_v1": "run2_ce_proxy_v1.npz", "run2_ce_entry_v1": "run2_ce_entry_v1.npz",
           "run2_ce_entry_dev10m_v1": "run2_ce_entry_dev10m_v1.npz", "run2_ce_entry_dev60m_v1": "run2_ce_entry_dev60m_v1.npz"}
# the material between the MSC plane and the bars (FomConfig.below, scattered replicas): param below names the geometry,
# a GDML file under the endpoint's crv_design data dir (UVA route only); empty = straight lines below the plane
BELOW_GDML = {"run2_v10": "geometry/mu2e_run2_v10.gdml"}
BELOW_REPLICAS = 16   # replicas per affected muon (below.REPLICAS; kept here so the CLI does not import below)
# muons per sample (the muon count a below_replicas point scores: its resources, below_resources)
SAMPLE_MUONS = {"run2_ce_proxy_v1": 18287, "run2_ce_entry_v1": 14968, "run2_ce_entry_dev10m_v1": 147863,
                "run2_ce_entry_dev60m_v1": 885295}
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
DEADTIME_METRICS = ("deadtime", "deadtime_n_extrapolated")
METRICS = METRICS + PLACEMENT_METRICS + CENSUS_METRICS + SWAP_METRICS + DEADTIME_METRICS
TABLES = tuple(f"LookupTable_{t}" for t in ("1045_1", "1550_1", "2100_1", "2370_1", "3040_0", "3200_0", "4550_0",
                                             "5000_1", "5700_0", "6000_0", "6000_1", "6900_1"))
RESOURCES = dict(cores=2, mem_gb=8, gpus=0, gpu_type="", minutes=30)
# prisms carry twice the counters: float64 scoring of the 885k-muon sample peaked at 13.5 GB (G1, 2026-12-01)
RESOURCES_TRIANGLE = dict(RESOURCES, mem_gb=18)
# below-plane replicas (below, below_replicas > 0): measured on 2 cores, R16, sector_type groups, stock time window,
# float64, a cold job (it builds the replicas; later jobs load them), muons scored in blocks of fom.BLOCK_MUONS:
# peak 6.7 GB / 10.6 min (30,000 entry muons), 8.8 GB / 50.5 min (120,000), swap 6.5 GB / 15.0 min (20,000); one
# call over all muons had peaked at 24.5 GB (30,000). Memory ~1.5 GB + 0.9 GB per 1k muons of one block + 25 MB per
# 1k muons of the sample (the stored replicas and per-muon results), time up to 50 ms per muon (14.7 min for 18,287
# proxy lines); requested with 1.5x headroom, prisms (twice the counters, not measured) at twice the block term and
# time. A swap rescores the muons of the swapped envelopes from a copy of their replicas (swap.evaluate _sub): +0.5 GB
# and 1.5x the per-1k-muon term for the copy and its temporaries, and twice the time (45 ms per muon measured for
# 20,000 entry muons; larger swaps and proxy swaps not measured).
BELOW_GB = (1.5, 0.9, 0.025, 0.5, 1.5)   # GB: base, per 1k muons of a block, per 1k muons of the sample, swap extra,
                                         # swap copy (times the per-1k-muon term)
BELOW_BLOCK = 5000                  # fom.BLOCK_MUONS
BELOW_MS_PER_MUON = 50.0
BELOW_SWAP_TIME = 2.0
# a swap scores the stock CRV on the whole sample, then the muons crossing the swapped envelopes again
RESOURCES_SWAP = dict(RESOURCES, mem_gb=16)
# placed or time-windowed rectangles on the 885k-muon sample: R3 placed scoring (no window) peaked at 10.5 GB and the
# kit's 8 GB ran out of memory with the time window (G1, 2026-12-05)
# float64 with the time window peaked at 13.6 GB and took 11 min (fast window, R5 2026-12-05): 20 GB, 60 min
RESOURCES_PLACED = dict(RESOURCES, mem_gb=20, minutes=60)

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
        + " --swap " + " ".join(f"{k}=@p_{k}@" for k in SWAP)
        + ' --table-mode @table_mode@ --native-lookup-dir "${NAT:-}" --below-gdml "${BELOW_GDML:-}" --below-replicas @p_below_replicas@'
        + ' --deadtime-calibration "${DTC:-}" --deadtime-rung @p_deadtime_rung@'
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


def swap_dict(pairs):
    """The swap params from KEY=VALUE words (empty value = omitted); {} when swap_modules is empty."""
    out = {}
    for w in pairs:
        k, _, v = w.partition("=")
        if k not in SWAP:
            raise ValueError(f"crv_design: unknown swap key {k!r}")
        if v in ("", "None"):
            continue
        out[k] = v if k in SWAP_STRINGS else (int(float(v)) if k in SWAP_INT else float(v))
    return out if out.get("swap_modules") else {}


def check_swap(p):
    """Numpy-free checks of a point's swap params (validated params, '' = unset); raises ValueError."""
    mods = [x.strip() for x in str(p.get("swap_modules", "")).split(",") if x.strip()]
    if not mods:
        if any(p.get(k, "") != "" for k in SWAP):
            raise ValueError("crv_design: rep_* and n_swap need swap_modules")
        return
    bad = [m for m in mods if not _MODULE.match(m)]
    if bad or len(set(mods)) != len(mods):
        raise ValueError(f"crv_design: swap_modules must be unique <sector>.m<index> names, got {bad or mods}")
    if any(p.get(k, "") != "" for k in KNOBS + ("absorber_material", "profile", "interlock", "table_mode")) \
            or p.get("place_policy"):
        raise ValueError("crv_design: a module swap acts on the stock CRV: design knobs, profile, table_mode and "
                         "placement must be empty")
    if p.get("n_swap", "") != "" and not 1 <= int(p["n_swap"]) <= len(mods):
        raise ValueError(f"crv_design: n_swap must be 1..{len(mods)}")
    if p.get("rep_coincidence_layers", "") != "" and p.get("rep_spare_layers", "") != "":
        raise ValueError("crv_design: give rep_coincidence_layers or rep_spare_layers, not both")
    if p.get("rep_thickness", "") != "" and p.get("rep_scint_share", "") != "":
        raise ValueError("crv_design: give rep_thickness or rep_scint_share, not both")
    for k, allowed in SWAP_CHOICES.items():
        if p.get(k, "") not in ("",) + tuple(allowed):
            raise ValueError(f"crv_design: {k} must be one of {allowed} or empty")
    ts = p.get("rep_table_set", "")
    if ts and ts not in NATIVE_SETS:
        raise ValueError(f"crv_design: rep_table_set must be one of {sorted(NATIVE_SETS)}")
    if p.get("rep_profile") == "triangle" and not ts:
        raise ValueError("crv_design: triangular replacements need rep_table_set (their own or a reference prism)")
    if p.get("rep_optics") == "native" and not ts:
        raise ValueError("crv_design: rep_optics native needs rep_table_set")


def replacement_dict(sw):
    """swap.Replacement keys from swap_dict output (native prisms take their section from the table set)."""
    rep = {}
    for k in SWAP:
        if k.startswith("rep_") and k in sw and k not in ("rep_spare_layers", "rep_table_set"):
            rep[k[4:]] = sw[k]
    if "flip" in rep:
        rep["flip"] = bool(rep["flip"])
    ts = sw.get("rep_table_set")
    if ts and rep.get("profile") == "triangle" and rep.get("optics", "scaled") == "native":
        rep.setdefault("thickness", NATIVE_SETS[ts]["thickness"])
        rep.setdefault("width", NATIVE_SETS[ts]["width"])
    if "rep_spare_layers" in sw:
        rep["coincidence_layers"] = int(rep.get("n_layers", 4)) - int(sw["rep_spare_layers"])
    return rep


def swap_metrics_of(r, n_swap):
    m = {k: r[k] for k in ("inefficiency", "inefficiency_err", "inefficiency_covered", "uncovered_fraction",
                           "stopped_fraction", "deadtime_rate_ratio", "ly_margin", "cost", "n_muons", "n_bars",
                           "wall_s", "inefficiency_stock", "delta_inefficiency", "delta_inefficiency_err", "gain",
                           "module_cost", "channels_added", "ly_ratio", "n_affected")}
    m.update(cost_scint=r["cost_rel"]["scint_m3"], cost_channels=r["cost_rel"]["channels"],
             cost_absorber=r["cost_rel"]["absorber_t"], cost_fiber=r["cost_rel"]["fiber_m_mm2"], n_swap=n_swap)
    rep = next(iter(r["replacement"].values()))
    m.update(rep_thickness_mm=rep["thickness_mm"], rep_width_mm=rep["width_mm"],
             rep_counters_per_layer=rep["counters_per_layer"])
    return {k: float(v) for k, v in m.items()}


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
    if "deadtime" in r:                        # only with a deadtime calibration
        m.update(deadtime=r["deadtime"],
                 deadtime_n_extrapolated=sum(v == "extrapolated" for v in r.get("k_source", {}).values()))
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


def below_config(gdml, replicas=BELOW_REPLICAS):
    """fom.FomConfig.below from --below-gdml / --below-replicas: None when no GDML is given."""
    if not gdml:
        return None
    from . import below as BL
    return BL.config(gdml, replicas)


def below_muons(p):
    """Muons a point scores: its sample's, or max_muons when smaller."""
    n = SAMPLE_MUONS[p["sample"]]
    m = int(p.get("max_muons") or 0)
    return n if m <= 0 else min(m, n)


def _prisms(p):
    return p.get("profile") == "triangle" or bool(p.get("swap_modules") and p.get("rep_profile") == "triangle")


def below_replicas_on(p):
    return bool(p.get("below")) and int(p.get("below_replicas") or 0) > 0


def below_resources(p, base):
    """The request of a below_replicas point: base raised to the measured replica memory and cold-job time (with 1.5x
    headroom) for its muons (below_muons), scored in blocks of BELOW_BLOCK."""
    k = 2.0 if _prisms(p) else 1.0
    n = below_muons(p)
    swap = bool(p.get("swap_modules"))
    gb0, gb_block, gb_mu, gb_swap, swap_copy = BELOW_GB
    mem = math.ceil(1.5 * (gb0 + k * gb_block * min(n, BELOW_BLOCK) / 1000 + gb_mu * n / 1000
                           + ((gb_swap + swap_copy * gb_mu * n / 1000) if swap else 0.0)))
    minutes = math.ceil(1.5 * k * (BELOW_SWAP_TIME if swap else 1.0) * BELOW_MS_PER_MUON * n / 60_000 + 5)
    return dict(base, mem_gb=max(base["mem_gb"], mem), minutes=max(base["minutes"], minutes))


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


def checked_slope_windows(a, ctx):
    """slope_windows of the job, checked against the stock sectors and the finder cuts."""
    sw = slope_windows(a.slope_windows)
    unknown = sorted(set(n for n, _, _ in sw) - set(ctx.cuts))
    if unknown:
        raise SystemExit(f"crv_design: slope_windows: no stock sector {unknown}")
    if sw and a.no_finder_cuts:
        raise SystemExit("crv_design: slope_windows need the finder cuts")
    return sw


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
    p.add_argument("--deadtime-calibration", default="", help="schema-2 deadtime calibration file (empty: none)")
    p.add_argument("--deadtime-rung", default="qualB", choices=DEADTIME_RUNGS)
    p.add_argument("--prism-finder-positions", default="weighted", choices=("weighted", "most_lit"),
                   help="triangular prisms: the finder's layer position (PE-weighted mean, or the stock most-lit counter)")
    p.add_argument("--finder-slope-test", default="stock", choices=("stock", "line"),
                   help="the finder's slope test: stock (Offline's consecutive-slope window and spread cuts) or line "
                        "(one straight line through every hit counter, its slope in the window; FomConfig)")
    p.add_argument("--no-finder-cuts", action="store_true",
                   help="diagnostic: k-of-N and threshold only (FomConfig.finder_cuts False)")
    p.add_argument("--native-model-scale", type=float, default=None,
                   help="native tables: optical-model scale (default optics.V6_OVER_CURRENT)")
    p.add_argument("--below-gdml", default="", help="model the material between the MSC plane and the bars "
                   "(FomConfig.below) from this GDML; empty = straight lines below the plane")
    p.add_argument("--below-replicas", type=int, default=BELOW_REPLICAS,
                   help="with --below-gdml: R > 0 = R scattered replica tracks per affected muon (mode replicas, the "
                   "default); 0 = the material on the straight lines as range-out, no scattering (mode range)")
    p.add_argument("--swap", nargs="*", default=[], help="module swap params KEY=VALUE (swap_modules, n_swap, rep_*)")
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
    sw = checked_slope_windows(a, ctx)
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
                              finder_slope_test=a.finder_slope_test, below=below_config(a.below_gdml, a.below_replicas))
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
    sw = swap_dict(a.swap)
    if sw:
        return run_swap(a, sw)
    design = M.Design(**design_dict(a.design))
    ctx, cfg, muons = setup(a)
    cal = None
    if a.deadtime_calibration:
        from ..deadtime.api import load_calibration
        cal = load_calibration(a.deadtime_calibration, a.deadtime_rung)
    r = fom.evaluate(design, muons, ctx, cfg, cal, np.float64 if a.dtype == "float64" else np.float32)
    check_tables(r, a)
    if "counters_text" in r:                   # the placed layout: what a stock reference of this point is built on
        with open(os.path.join(a.out, "crv_counters_placed.txt"), "w") as f:
            f.write(r.pop("counters_text"))
    r["config"] = dict(fom=dataclasses.asdict(cfg), muons=os.path.basename(a.muons), design=design.as_dict())
    if cal is not None:                        # only with a calibration: eval.json is unchanged without one
        r["config"].update(deadtime_calibration=os.path.basename(a.deadtime_calibration),
                           deadtime_rung=cal.get("rung", a.deadtime_rung))
    r["approximations"] = WORKFLOW.select("default").record()
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(r, f, indent=1, default=float)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(metrics_of(r), f)
    print(json.dumps(metrics_of(r)))
    return 0


def run_swap(a, sw):
    """The job side of a module swap (swap_modules set): swap.evaluate, eval.json and metrics.json into --out."""
    import dataclasses
    import json
    import os

    import numpy as np

    from . import deadtime as DT
    from . import fom
    from . import optics as O
    from . import swap as S
    from .approximations import WORKFLOW
    check_swap({**{k: "" for k in SWAP + KNOBS}, **sw, **design_dict(a.design),
                "place_policy": a.place_policy})
    mods = S.parse_modules(sw["swap_modules"])
    mods = mods[:sw.get("n_swap", len(mods))]
    if a.finder_slope_test != "stock" and a.no_finder_cuts:
        raise SystemExit("crv_design: finder_slope_test needs the finder cuts")
    rep = S.Replacement.from_dict(replacement_dict(sw))
    ts = sw.get("rep_table_set")
    ref = (NATIVE_SETS[ts]["thickness"], NATIVE_SETS[ts]["width"]) if ts else None
    ctx = fom.Context(lookup_dir=a.lookup_dir, native_lookup_dir=a.native_lookup_dir or None)
    optics = O.OpticsConfig(pe_scale=a.pe_scale,
                            **({} if a.native_model_scale is None else {"native_model_scale": a.native_model_scale}))
    cfg = fom.FomConfig(optics=optics, deadtime=DT.DeadtimeConfig(kappa=a.kappa, f_acc=a.f_acc, beta=a.beta),
                        aging_c1=a.aging_c1, aging_ref=a.aging_ref, cost_weights=cost_weights(a.cost_weights),
                        finder_cuts=not a.no_finder_cuts, prism_finder_positions=a.prism_finder_positions,
                        coincidence_groups=coincidence_groups(a.coinc_groups, ctx.counters),
                        time_window=time_window(a.time_window, a.windows),
                        rect_finder=sw.get("swap_rect_finder") or "any",
                        slope_windows=checked_slope_windows(a, ctx), finder_slope_test=a.finder_slope_test,
                        below=below_config(a.below_gdml, a.below_replicas))
    z = np.load(a.muons)
    n = len(z["p"]) if a.max_muons <= 0 else min(a.max_muons, len(z["p"]))
    muons = dict(origin=z["origin"][:n], direction=z["direction"][:n], p=z["p"][:n])
    dt = np.float64 if a.dtype == "float64" else np.float32
    nom = S.nominal(muons, ctx, cfg, dt, cache_dir=os.environ.get("CRVFS_NOMINAL_CACHE") or None)   # exact
    r = S.evaluate({m: rep for m in mods}, muons, ctx, cfg, dt, nom=nom, ref_prism=ref,
                   mixed=sw.get("swap_mixed") or "either")
    if r["table_substitutions"] or r["native_table_substitutions"]:
        raise SystemExit(f"crv_design: lookup tables missing: {r['table_substitutions']} "
                         f"{r['native_table_substitutions']}")
    r["config"] = dict(fom=dataclasses.asdict(cfg), muons=os.path.basename(a.muons), swap=sw)
    r["approximations"] = WORKFLOW.select("default").record()
    m = swap_metrics_of(r, len(mods))
    with open(os.path.join(a.out, "eval.json"), "w") as f:
        json.dump(r, f, indent=1, default=float)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(m, f)
    print(json.dumps(m))
    return 0


def mounted_body(code_pin, tables):
    """The job body on an endpoint that mounts FNAL storage (EAF): the shared code checkout (code_pin: the kit's
    _CODE_PIN refuses uncommitted changes and records the commit), the Run 2 tables fetched into tmpfs and deleted on
    exit (tables: the kit's _TABLES block; out/cleanup.txt is required by results), the sample read from
    <fnal_data>/crv_design/ and checked against SAMPLE_SHA256, then the same run as the Slurm route."""
    cases = "".join(f'  {k}) MU=@fnal_data@/crv_design/{SAMPLES[k]}; SHA={SAMPLE_SHA256[k]};;\n' for k in SAMPLES)
    run = (BODY.replace("MU=@sample_path@\n", "").replace("@sample_sha256@", "$SHA")
           .replace("@table_mode@", "scaled")            # native tables are UVA-resident only (mounted_resources)
           .replace('"${DTC:-}"', "''"))                 # no calibration here, never one from the environment
    return ("@runtime_a@" + code_pin + "export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2\n"
            + tables.replace("@tables@", " ".join(TABLES))
            + "case @p_sample@ in\n" + cases + '  *) echo "unknown sample"; exit 2;;\nesac\n' + run)


def mounted_resources(params, resources_cls):
    """The mounted-route (EAF) request, which the UVA delegate never asks for (it sizes its own). The native table
    sets are endpoint-resident on UVA only, so the mounted body runs the scaled stock tables and refuses table_mode
    native here (and with it the triangles, which need it)."""
    if params.get("below"):
        raise ValueError("crv_design: below (the material below the MSC plane) runs on the UVA route only; its GDML "
                         "is endpoint-resident there")
    if params.get("swap_modules") and params.get("rep_table_set"):
        raise ValueError("crv_design: rep_table_set (native counter tables) runs on the UVA route only; "
                         "its counter tables are not on FNAL storage")
    if params.get("table_mode") == "native":
        raise ValueError("crv_design: table_mode native (and with it profile triangle) runs on the UVA route only; "
                         "its counter tables are not on FNAL storage")
    if params.get("deadtime_calibration"):
        raise ValueError("crv_design: deadtime_calibration runs on the UVA route only; the calibration file is "
                         "endpoint-resident there")
    return resources_cls(**RESOURCES)


def _check(params):
    from . import kit_uva
    kit_uva.validate(params)


# fastsimkit task plugin (mu2efastsim.endpoints.plugins): the task, how the kit treats it, its parameter schema, its
# endpoint routes and its conditional metrics.
KIT_TASKS = ("crv_design",)
KIT_FLAGS = {"crv_design": ("tables", "delegated_only", "mounted_body")}


def parameter_schema(task, names):
    """fastsimkit parameter schema of crv_design (mu2efastsim.endpoints.plugins): {param: Parameter} for PARAMS."""
    from mu2efastsim.endpoints.parameters import Parameter, enum, integer, number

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
    return specs


def routes(task):
    """The EAF body, or the Slurm delegate that needs the endpoint's shell (kit_uva)."""
    return [{"name": "mounted", "requires": ["fnal_data"]}, {"name": "shell", "requires": ["shell"]}]


def describe_capabilities(task, metrics, rules, set_status, rule):
    """crv_design's conditional metrics and metric rules (mu2efastsim.endpoints.capabilities)."""
    set_status(metrics, [n for n in metrics if n.startswith("placement_")], "conditional",
               "Returned only with place_policy set (the design is placed in the detector envelope).")
    set_status(metrics, [n for n in ("deadtime", "deadtime_n_extrapolated") if n in metrics], "conditional",
               "Returned only with deadtime_calibration set (the stock deadtime ladder's calibration).")
    rules.append(rule({"deadtime_calibration": ["", None]}, unavailable=["deadtime", "deadtime_n_extrapolated"],
                      reason="deadtime and deadtime_n_extrapolated need a deadtime_calibration."))
    set_status(metrics, [n for n in metrics if n in SWAP_METRICS], "conditional",
               "Returned only with swap_modules set (a module swap on the stock CRV).")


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
