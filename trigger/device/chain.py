"""Device trigger chain: StrawDigis -> hits -> time clusters -> helices -> per-path decisions.

`Chain(menu_cfg, conditions, tc_mva, precision="float64"|"float32")` compiles once per padded batch shape; `Chain.decide(batch)` returns per-path
decisions [E] for every tracker path it evaluates, all on the device; only the stateful D0-phi prescale counter is
applied on the host afterwards (`Chain.finish`). `Chain.decide_packed(batch)` returns the same decisions and stage
arrays stacked into one device array per dtype and shape (a few host copies per batch instead of one per array);
`Chain.unpack` turns them back into the dicts of `decide` on the host.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from hepsimkernels.device.shapes import tier

import os
import warnings

from . import response as response_mod
from . import (aprhelix, calhelix, calo, calogeom, cpr as cprmod, deltafinder as dfmod, helix, hits, kinkal, menu, mpr,
               mva, paths, rhelix, tzcluster,
               simpletc, timecluster)
from .exact import strict

HELIX_TYPES = ("RobustHelixFinder", "AgnosticHelixFinder", "CalHelixFinder")
KSF_TYPES = ("LoopHelixFit", "KinKalSeedFit", "LoopHelixDeFit")
PRECISIONS = ("float64", "float32")
X64_MODES = ("all", "paths")  # float64 chain: x64 on (all) or off with float64 response draws in 32-bit words (paths)
MPR_DRAW_BASE = 500           # response-draw keys of the mpr paths (the tpr/apr paths use 0, 1, ...)
CPR_DRAW_BASE = 600           # response-draw keys of the cpr paths
CPR_CLUSTERS = 32             # calo-cluster slots of the cpr time peaks (fixed, so the per-slot outputs keep one shape)
CALO_KEYS = ("valid", "sipm", "t0", "peakpos", "wf_len", "s0", "s1", "s2", "s3", "s_peak", "n")
# the LoopHelixFit instances of the kalfit option, by the family of their helix seeds
KF_FAMILY_KEY = {"tpr": "rhf", "apr": "ahf", "cpr": "chf", "mpr": "mpr"}
# HelixSeed status words of the saved seeds (HelixOK and the finder's algorithm bit); the tpr seeds' word comes from
# the RobustHelixFinder port (rhelix.py: its fit's convergence bits), this one is not used for them
KF_HELIX_STATUS = {"tpr": 264143, "apr": 16777224, "cpr": 524296, "mpr": 33554440}


def _to32(a):
    """A 64-bit array as uint32 word pairs (crosses a float32-mode jit boundary unchanged); others unchanged."""
    if a.dtype in (jnp.float64, jnp.int64):
        return jax.lax.bitcast_convert_type(a, jnp.uint32)
    return a


def _from32(a, dt):
    return jax.lax.bitcast_convert_type(a, dt) if a.dtype == jnp.uint32 and dt != jnp.uint32 else a


def pack_layout(out, aux):
    """Static layout of `pack`: [((dtype, shape), [(dict, name), ...]), ...], groups in sorted order, names sorted
    within a group ("out" before "aux"). Needs only shapes and dtypes (works on tracers)."""
    groups = {}
    for d, tree in (("out", out), ("aux", aux)):
        for k in sorted(tree):
            v = tree[k]
            groups.setdefault((str(v.dtype), tuple(v.shape)), []).append((d, k))
    return [(g, groups[g]) for g in sorted(groups)]


def pack(out, aux, layout):
    """The arrays of `out` and `aux` stacked into one array per layout group (on the device: a stack copies values,
    so the host gets the same bits)."""
    trees = {"out": out, "aux": aux}
    return [jnp.stack([trees[d][k] for d, k in names]) for _, names in layout]


def unpack(packed, layout):
    """Host: the dicts (out, aux) back from `pack`'s arrays (one row per name)."""
    trees = {"out": {}, "aux": {}}
    for arr, (_, names) in zip(packed, layout):
        for i, (d, k) in enumerate(names):
            trees[d][k] = arr[i]
    return trees["out"], trees["aux"]


def pair_bucket(n, total):
    """Padded pair count of the compact path: the smallest of total / 4, total / 2 and total (total = the batch's
    cluster slots) that holds n pairs, so each hit-axis size compiles at most three shapes per stage
    (hepsimkernels.device.shapes.tier)."""
    return tier(n, total, (4, 2))


class Chain:
    def __init__(self, cfg, cond, tc_mva_path, response=None, path_names=None, salt=20261107, debug=False,
                 precision="float64", compact=False, pairs=True, mpr=False, cpr=False, deltafinder=False, tz=False,
                 apr_helix=False, tpr_helix=False, tc_calo=False, tc_calo_mva_path=None, kalfit=False,
                 kf_geometry=None, kf_maps=None, tracker_live=None, x64="all"):
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}")
        if x64 not in X64_MODES:
            raise ValueError(f"x64 must be one of {X64_MODES}, not {x64!r}")
        if x64 == "paths" and (precision != "float64" or kalfit or compact):
            raise ValueError("x64='paths' is a float64 option of the one-call path without kalfit")
        if tz and not deltafinder:
            raise ValueError("tz: TZClusterFinder reads TrigFlagPH's flags, run it with deltafinder=True")
        if apr_helix and not tz:
            raise ValueError("apr_helix: AgnosticHelixFinder reads the TZClusterFinder clusters, run it with tz=True")
        if tpr_helix and not deltafinder:
            raise ValueError("tpr_helix: RobustHelixFinder reads TrigFlagPH's flags, run it with deltafinder=True")
        if tpr_helix and compact:
            raise ValueError("tpr_helix runs on the one-call path only (compact=False)")
        if tc_calo and compact:
            raise ValueError("tc_calo runs on the one-call path only (compact=False)")
        # float32: the device arrays in 32-bit, except the stock double steps of the hit and mpr ports, which trace
        # in float64 in both precisions (exact.strict). JAX's x64 flag is process-wide, so set it before any device
        # array is made.
        # x64="paths" (float64 only): the whole chain traced with x64 off, as the float32 chain, so the stages' float
        # results are the float32 chain's (the exact.strict steps and the integer / boolean results agree; helix
        # outputs differ at float32 rounding); the response layer draws as the float64 chain does, in 32-bit
        # arithmetic: each float64 draw u < f as its threefry words against ceil(f 2^52) (paths.draw_words /
        # below64), the time-cluster bin edges rounded up to float32 (paths.edges_up32). The helix cuts and the
        # momentum bins read float32 stage values, so the decisions equal the float64 chain's only as measured (the
        # development dumps: all equal), not by construction. JAX's flags are process-wide: one x64 mode per process.
        # (jax.enable_x64 inside the trace mixes 32- and 64-bit PRNG types.)
        self.x64 = x64
        if x64 == "paths":
            paths.check_draw_words()
        jax.config.update("jax_enable_x64", precision == "float64" and x64 == "all")
        if precision == "float32" or x64 == "paths":   # full float32 matmuls: XLA's default runs them on TF32 tensor
            jax.config.update("jax_default_matmul_precision", "highest")   # cores (Ampere+)
        self.precision = precision
        self.cfg = cfg
        self.debug = debug
        phys = cfg["physics"]
        self.mods = {**phys.get("producers", {}), **phys.get("filters", {})}
        self.dpaths = menu.device_paths(cfg, path_names)
        self.cond_dev, self.tot_bins = hits.device_conditions(cond)
        self.fz = helix.face_z(cond)
        # TrackerStatus (HelixFilter useTrackerStatus): live [36 * 6 * 96] per unique straw, not noSignal / suppress.
        # Default: the conditions' own TrackerStatus (StrawHitTableDumper's `dead` = noSignal || suppress, unique
        # straw order); an explicit table (helix.live_from_config / read_status_tables) overrides it. With dead
        # straws, the helix finders also give `hitratio_live` (HelixTool's face weights on the nominal straws), which
        # the HelixFilters with useTrackerStatus cut on
        if tracker_live is None:
            tracker_live = np.asarray(cond["straw"]["dead"]) == 0
        if not np.all(tracker_live):
            self.fz = helix.faces(self.fz, helix.live_geometry(cond, tracker_live))
        self.net = mva.load(tc_mva_path)
        # calo-seeded TimeClusterFinder clusters (opt-in): the device calo clusters (calo.reconstruct, from the
        # batch's CaloDigis) seed the producers that set UseCaloCluster, with the ClusterCaloMVA net (by default
        # TimeClusterCalo.weights.xml next to the ClusterMVA file)
        self.tc_calo = tc_calo
        self.cnet = None
        if tc_calo:
            from pathlib import Path
            self.cnet = mva.load(tc_calo_mva_path or str(Path(tc_mva_path).with_name("TimeClusterCalo.weights.xml")))
        # {path: {"hs": f, "ks": f}}: response-layer pass probabilities; or, opt-in, {path: {"final": {"var": "tc_nsh",
        # "edges": [...], "f": [...]}}}: one pass probability for the path, binned in the straw hits of the event's
        # best time cluster of the path's producer, applied to the path's own device decision (then hs/ks are not used)
        self.response = response or {}
        self.salt = salt
        self.kalfit = bool(kalfit)               # read when the paths are planned (_kf_path)
        # stage settings, shared between paths that use the same producer
        self.sh = hits.sh_settings(self.mods["TrigMakeSH"])
        self.ph = hits.ph_settings(self.mods["TrigMakePH"])
        self.plan, self.skipped = {}, {}
        self.opaths = menu.other_paths(cfg, path_names)
        self.stc = {}                            # SimpleTimeCluster label -> settings (cst paths)
        self.mprs = {}                           # RobustMultiHelixFinder label -> (finder, merge) settings (mpr paths)
        self.mpr = mpr                           # mpr paths are opt-in: the finder costs ~0.5 s per event on a CPU
        self.cpr = cpr                           # cpr paths are opt-in: they need the event's CaloDigis in the batch
        # TZClusterFinder port (opt-in): the apr paths' time clusters from the stock-exact port (tzcluster.py), with
        # their calo clusters, in place of the TimeClusterFinder approximation; needs CaloDigis and DeltaFinder flags
        self.tz = tz
        # AgnosticHelixFinder port (opt-in, needs tz): the apr paths' helices from the stock-exact port (aprhelix.py)
        # and MergeHelices, in place of the RobustHelixFinder-style approximation; ~0.4 s per cosmic event on a CPU
        self.apr_helix = apr_helix
        self.ahfs = {}                           # MergeHelices label -> (AgnosticHelixFinder label, settings, merge)
        # RobustHelixFinder port (opt-in): the tpr paths' helices from the stock-exact port (rhelix.py) and
        # MergeHelices, in place of the compact approximation (helix.py). Stock's tpr time clusters are calo-seeded
        # (UseCaloCluster true): run with tc_calo=True for those, or against a menu with UseCaloCluster false
        self.tpr_helix = tpr_helix
        self.rhfs = {}                           # MergeHelices label -> (RobustHelixFinder label, settings, merge)
        self.chfs = {}                           # MergeHelices label -> (CalHelixFinder label, settings) (cpr paths)
        self.chf_geom = None                     # CalHelixFinder geometry inputs (calhelix.geometry)
        self.cgeo = None                         # calo disk origins / disp (the mpr finder's calo cluster position)
        # TrigFlagPH (DeltaFinder port, opt-in): its flags replace the panel hits' for every stage that reads them
        self.df = None
        if deltafinder:
            m = self.mods.get("TrigFlagPH", {})
            if m.get("module_type") != "DeltaFinder":
                raise ValueError("deltafinder: the menu has no DeltaFinder TrigFlagPH")
            self.df = (dfmod.settings(m), dfmod.geometry())
        for entry in phys["trigger_paths"]:
            name = entry.split(":", 1)[-1]
            if path_names and name not in path_names:
                continue
            ps = menu.prescale_factors(cfg, name)
            if ps is not None and all(f <= 0 for f in ps.values()):
                # PrescaleEvent first and disabled in every mode it configures (e.g. apr_proton): stock rejects every
                # event before any other filter
                self.plan[name] = {"family": "disabled", "ps": ps, "filters": []}
            elif ps is None:
                self.skipped[name] = ["first filter is not a PrescaleEvent"]
            elif name in self.dpaths:
                self._plan_tracker(name, self.dpaths[name], ps)
            elif name in self.opaths:
                o = self.opaths[name]
                if o["family"] is None:
                    self.skipped[name] = o["unsupported"]
                    continue
                self.plan[name] = {"family": o["family"], "ps": ps,
                                   "filters": [(t_, lbl, cf) for t_, lbl, cf in o["filters"] if t_ != "PrescaleEvent"]}
            else:
                self.skipped[name] = ["no TimeClusterFilter with a device time-cluster producer"]
        self._prune_stages()
        # response rows measured under another definition of their path (response.stale): recorded, still applied;
        # paths disabled by their prescale are not reported
        self.response_stale = {}
        for name, p in sorted(self.plan.items()):
            if p["family"] == "disabled":
                continue
            why = response_mod.stale(name, self.response.get(name), phys.get(name, []), self.mods)
            if why:
                self.response_stale[name] = why
        if self.response_stale:
            warnings.warn("trigger response rows measured under another path definition (re-measure): "
                          + ", ".join(sorted(self.response_stale)))
        # cpr paths: the calo stage (calo.reconstruct, from the batch's packed CaloDigis "cd_*") and CalTimePeakFinder
        self.cpr_tp, self.calo_s = {}, None
        cpr_tc = sorted({p["tc"] for p in self.plan.values() if p["family"] == "cpr"})
        self.tz_s = {lbl: tzcluster.settings(self.mods[lbl]) for lbl in
                     sorted({p["tc"] for p in self.plan.values() if p["family"] == "apr"})} if tz else {}
        if cpr_tc or self.tz_s or tc_calo:
            calib = cfg["services"]["ProditionsService"]["calCalib"]
            if calib.get("useDb"):
                raise ValueError("cpr, tz and tc_calo need calCalib from the configuration (useDb false)")
            geo = calogeom.build()
            self.cgeo = {"origin": geo["origin"], "disp": geo["disp"]}
            self.calo_s = calo.settings(self.mods["CaloHitMakerFast"], self.mods["CaloClusterFast"], calib, geo)
            if compact:
                raise ValueError("cpr and tz paths run on the one-call path only (compact=False)")
        if cpr_tc:
            self.cpr_tp = {lbl: cprmod.settings(self.mods[lbl], geo) for lbl in cpr_tc}
            self.chf_geom = calhelix.geometry(cond)
        # off-spill hit reconstruction (cst paths): the TrigOffSpMakeSH/PH settings on the same digis
        self.sh_off = self.ph_off = None
        if self.stc:
            ph_lbl = {self.mods[lbl]["ComboHitCollection"].split(":")[0] for lbl in self.stc}
            if len(ph_lbl) != 1:
                raise ValueError(f"cst paths read several ComboHit collections: {sorted(ph_lbl)}")
            ph_m = self.mods[ph_lbl.pop()]
            self.ph_off = hits.ph_settings(ph_m)
            self.sh_off = hits.sh_settings(self.mods[ph_m["ComboHitCollection"].split(":")[0]])
        self.lumi = any(p["family"] == "lumi" for p in self.plan.values())
        # response-layer draw keys: a path's index among the tpr/apr paths in name order (the keys before the other
        # families joined the plan, so their draws are unchanged); a family added later that draws takes its own range
        self.draw_index = {n: i for i, n in enumerate(sorted(n for n, p in self.plan.items()
                                                              if p["family"] in ("tpr", "apr")))}
        self.draw_index.update({n: MPR_DRAW_BASE + i for i, n in enumerate(sorted(n for n, p in self.plan.items()
                                                                                   if p["family"] == "mpr"))})
        self.draw_index.update({n: CPR_DRAW_BASE + i for i, n in enumerate(sorted(n for n, p in self.plan.items()
                                                                                   if p["family"] == "cpr"))})
        # compact (opt-in, for CPUs): time-cluster refinement and helix fits run only on the (event, cluster) pairs
        # that have a candidate / a valid cluster, in three device calls with one host read of the counts between
        # them; the same computation per cluster as the one-call path, and the same decisions
        self.compact = bool(compact)
        # pairs (one-call path, the default): cluster refinement and helix fits only on the (producer, event, slot)
        # pairs with a candidate / a valid cluster, up to one pair per event and producer, else the full batched path
        # in the same call; the same decisions, and the faster one-call variant (A100 A/B, both dtypes). pairs=False
        # keeps the full batched path (for comparisons). The compact path has its own pair gathering and ignores it.
        self.pairs = bool(pairs)
        # LoopHelixFit port (opt-in): the paths whose helix seeds come from an exact port (tpr_helix, apr_helix, cpr,
        # mpr) fit their KalSeeds on the device (kinkal.py) and apply KalSeedFilter to them, in place of the response
        # layer of the KalSeedFilter stage. kf_geometry: a StrawHitTableDumper conditions dump with the aligned straw
        # axes (TRIGGER_KF_GEOM), kf_maps: the field-map directory (TRIGGER_KF_MAPS)
        self.kalfit = bool(kalfit)
        self.kf, self.kf_paths, self._kf_args, self._kfit, self._kf_spec = {}, {}, None, {}, {}
        if self.kalfit:
            self._setup_kalfit(cond, kf_geometry or os.environ.get("TRIGGER_KF_GEOM"),
                               kf_maps or os.environ.get("TRIGGER_KF_MAPS"))
        self._fn = jax.jit(self._decide)
        self._fa = jax.jit(self._stage_candidates)
        self._fr = jax.jit(self._refine_one, static_argnames=("lbl", "k"))
        self._fh = jax.jit(self._helix_one, static_argnames=("key", "k"))
        self._fp = jax.jit(self._paths)
        # packed results: the layout is recorded when a batch shape is traced (it depends only on the plan and the
        # batch shape), so the host can unpack the arrays of every later call with that shape
        self._layouts = {}
        self._fnp = jax.jit(self._decide_packed)
        self._fpp = jax.jit(self._paths_packed)

    def _setup_kalfit(self, cond, geom, maps):
        if not geom or not maps:
            raise ValueError("kalfit needs kf_geometry (TRIGGER_KF_GEOM) and kf_maps (TRIGGER_KF_MAPS)")
        if self.compact:
            raise ValueError("kalfit runs on the one-call path only (compact=False)")
        from .bfield import BZ0
        # TRIGGER_KF_KINKAL selects the reference release the device fits and KalSeedFilter reproduce
        # (kinkal.KINKAL_RELEASES): unset or v3.10.0, Offline v13_52_00 (SimJob MDC2025bj) with KinKal v3.10.0;
        # v3.9.0, Offline v13_41_01 with KinKal v3.9.0 (radiative loss and ElectronBrehmsFraction, zTime, t0, zref,
        # createSeed flags, KalSeedFilter configuration), for replays made with that release. An empty or unknown
        # value raises. Only the fits and KalSeedFilter switch: the other stages keep their own (v13_52_00) settings.
        release = kinkal.release_from_env()
        tabs = None
        for name, p in sorted(self.plan.items()):
            if not self._kf_path(p):
                continue
            key = KF_FAMILY_KEY[p["family"]]
            ks = [(lbl, fc) for role, lbl, fc in p["filters"] if role == "ks"]
            fset = kinkal.filter_settings(ks[0][1], release)       # _kf_path: one ks filter, of this collection
            if p["ksf"] not in self.kf:
                if tabs is None:
                    tabs = kinkal.Fitter.tables(self.cfg, maps, geom, cond, calogeom.build(), BZ0)
                self.kf[p["ksf"]] = kinkal.Fitter(self.cfg, p["ksf"], tabs, kinkal_release=release)
            self.kf_paths[name] = (p["ksf"], (key if key != "chf" else "cpr", p[key]), fset)
        if self.kf_paths:
            self.sh = {**self.sh, "kalfit": True}
            self.ph = {**self.ph, "members": True}

    def kf_args(self):
        """The device tables of the LoopHelixFit instances (jit arguments of decide)."""
        if self._kf_args is None:
            self._kf_args = {k: f.args() for k, f in sorted(self.kf.items())}
        return self._kf_args

    def _kf_lanes(self, sh, pind, ph, tcs, hxs, cl, kt):
        """Fit lanes of each LoopHelixFit instance of the kalfit paths (one per helix seed of its collection)."""
        E = sh["sid"].shape[0]
        lanes = {}
        for name, (ksf, hkey, fset) in sorted(self.kf_paths.items()):
            if ksf in lanes:
                continue
            fam = self.plan[name]["family"]
            hx = hxs[hkey]
            KS = hx["ok"].shape[1]
            with strict(sh["sid"]):
                if fam == "mpr":
                    tc = tcs[self.plan[name]["tc"]]
                    ci = jnp.clip(hx["cluster"], 0, tc["t0"].shape[1] - 1)
                    t0 = hx["t0"]
                    calo_i = (jnp.take_along_axis(jnp.asarray(tc["calo"]), ci, axis=1) if "calo" in tc else
                              jnp.full((E, KS), -1, jnp.int32))
                elif fam == "cpr":
                    npk = tcs[self.plan[name]["tc"]]["valid"].shape[1]
                    t0 = _from32(hx["t0_bits"], jnp.float64) if "t0_bits" in hx else hx["t0"]
                    calo_i = jnp.broadcast_to((jnp.arange(KS) // max(KS // npk, 1)).astype(jnp.int32), (E, KS))
                else:                                    # float32 mode: TrkT0's double t0 from its 32-bit words
                    t0 = _from32(hx["t0_bits"], jnp.float64) if "t0_bits" in hx else hx["t0"]
                    calo_i = hx["kf_calo"]
                sd = {"ok": hx["ok"], "hits": hx["hits"], "radius": hx["R"], "lambda": hx["lambda"], "fz0": hx["fz0"],
                      "rcent": hx["rcent"], "fcent": hx["fcent"], "t0": t0, "helicity": hx["helicity"],
                      "calo": calo_i, "status": (jnp.asarray(hx["kf_status"]).astype(jnp.int64) if "kf_status" in hx
                                                 else jnp.full((E, KS), KF_HELIX_STATUS[fam], jnp.int64))}
                clx = cl if cl is not None else {"disk": jnp.zeros((E, 1), jnp.int32), "cog_x": jnp.zeros((E, 1)),
                                                 "cog_y": jnp.zeros((E, 1)), "time": jnp.zeros((E, 1), jnp.float32)}
                ln, (ev, sk), n, lovf = kinkal.device_lanes(sh, {**ph, "pind": pind}, sd, clx, kt[ksf], E * KS)
                # lanes cross into the per-instance fit call: float64 / int64 travel as 32-bit words
                self._kf_spec[ksf] = jax.tree.map(lambda a: a.dtype, ln)
                lanes[ksf] = (jax.tree.map(_to32, ln), ev, sk, n, lovf)
        return lanes

    def _kf_fit(self, ksf, lanes, args, n):
        """One instance's fits on its lanes and the KalSeedFilter pass of each kalfit path that reads them, per lane."""
        F = self.kf[ksf]
        with strict(n):
            ln = jax.tree.map(_from32, lanes, self._kf_spec[ksf])
            ks, ok, ovf, err = F.traced(ln, args, n)
            on = jnp.arange(ok.shape[0]) < n
            ok = ok & on
            q = kinkal.kalseed_quantities(ks)
            ps = {name: kinkal.kalseed_pass(ks, ok, q, fset) for name, (k2, _, fset) in sorted(self.kf_paths.items())
                  if k2 == ksf}
            diag = jax.tree.map(_to32, {"ks": ks, "ok": ok}) if self.debug else {}
        return ps, jnp.where(on, ovf, 0).astype(jnp.int32), jnp.where(on, err, 0).astype(jnp.int32), diag

    def _kf_finish(self, out, aux, diag, kfl, kt):
        """Host: the device KalSeeds' KalSeedFilter results into the kalfit paths' decisions."""
        out, aux = dict(out), dict(aux)
        res = {}
        for ksf, (lanes, ev, sk, n, lovf) in kfl.items():
            if ksf not in self._kfit:
                self._kfit[ksf] = jax.jit(lambda l, a, m, k=ksf: self._kf_fit(k, l, a, m))
            with jax.enable_x64(True):              # the fit's float64 steps, in either precision (only 32-bit arrays
                ps, ovf, err, dg = self._kfit[ksf](lanes, kt[ksf], n)    # cross this call)
            ev, n = np.asarray(ev), int(n)
            res[ksf] = (jax.device_get(ps), np.asarray(ovf), np.asarray(err), ev, np.asarray(sk), n, bool(lovf), dg)
        for name, (ksf, _, fset) in sorted(self.kf_paths.items()):
            ps, ovf, err, ev, sk, n, lovf, dg = res[ksf]
            E = np.asarray(out[name]).shape[0]
            cnt = np.bincount(ev[:n], weights=np.asarray(ps[name])[:n].astype(np.int64), minlength=E)[:E]
            kpass = cnt >= fset["minntrks"]
            pre = np.asarray(aux[name + ":pre_ks"], bool)
            out[name] = np.asarray(out[name], bool) & kpass
            aux[name + ":ks_raw"] = pre & kpass
            ovf_e = np.zeros(E, bool)
            np.logical_or.at(ovf_e, ev[:n], ovf[:n] != 0)
            aux[name + ":kfoverflow"] = ovf_e | lovf
            err_e = np.zeros(E, np.int32)
            np.bitwise_or.at(err_e, ev[:n], err[:n])
            aux[name + ":kferr"] = err_e
        if self.debug:
            diag = {**diag, "kf": {k: {"ev": v[3], "slot": v[4], "n": v[5], **v[7]} for k, v in res.items()},
                    "kf_lanes": {k: v[0] for k, v in kfl.items()}}
        return out, aux, diag

    def _plan_tracker(self, name, p, ps):
        """Plan entry of a path with a TimeClusterFilter (tpr, apr, cst), or the reason it is skipped. The filter
        checks run first: a setting the device does not reproduce, or a key it does not know (paths.check), skips the
        path before any of its stages is set up. A KalSeedFilter the response layer cannot apply
        (paths.check_ks_response) skips the path unless the kalfit port fits it; the stages only that path read are
        dropped (_prune_stages)."""
        # the KinKal v3.9.0 release (Offline v13_41_01) gives an unknown fitdirection no direction cut in the kalfit
        # port's KalSeedFilter; v13_52_00 (Offline #2208) refuses it
        old_ks = self.kalfit and kinkal.release_table(kinkal.release_from_env())["kalseedfilter"] == "v13_41_01"
        for role, lbl, fc in p["filters"]:
            try:
                if role == "ks" and old_ks:
                    paths.check_ks(fc, unknown_direction=True)
                else:
                    paths.check(role, fc)
            except ValueError as e:
                self.skipped[name] = [f"{lbl}: {e}"]
                return
        if p["family"] == "apr" and not self.apr_helix and "proton" not in name:
            # the approximate apr helices do not model the Run 1A finder options (Offline #2038): an error, not an
            # approximation of them (user decision); the proton paths are skipped anyway
            for lbl in self.cfg["physics"].get(name, []):
                m = self.mods.get(lbl, {})
                opts = aprhelix.run1a_options(m) if m.get("module_type") == "AgnosticHelixFinder" else {}
                if opts:
                    raise ValueError(
                        f"{name}: {lbl} sets the Run 1A AgnosticHelixFinder options of Offline #2038 "
                        f"({', '.join(f'{k} {v}' for k, v in sorted(opts.items()))}), which the approximate apr helix "
                        "finder does not model; run the exact finder: Chain(apr_helix=True, tz=True, deltafinder=True), "
                        "i.e. run.py decide --apr-helix --tz --deltafinder, the bench with TRIGGER_DEVICE_APR_HELIX=1 "
                        "TRIGGER_DEVICE_TZ=1 TRIGGER_DEVICE_DELTAFINDER=1, or centuple trigger --exact-apr")
        self._plan_tracker_layout(name, p, ps)
        q = self.plan.get(name)
        if q is None or self._kf_path(q):
            return
        for role, lbl, fc in p["filters"]:
            if role == "ks":
                try:
                    paths.check_ks_response(fc)
                except ValueError as e:
                    del self.plan[name]
                    self.skipped[name] = [f"{lbl}: {e}"]
                    return

    def _kf_path(self, p):
        """Whether the kalfit option fits the KalSeeds of the planned path p on the device (its KalSeedFilter is then
        the port, not the response layer)."""
        key = KF_FAMILY_KEY.get(p.get("family"))
        if not self.kalfit or key is None or not p.get(key) or not p.get("ksf"):
            return False
        ks = [fc for role, _, fc in p["filters"] if role == "ks"]
        if not ks:
            return False
        # with kalfit on, a KalSeedFilter the port cannot read is an error, as in the kalfit setup (not a silent
        # fallback to the response layer)
        return kinkal.filter_settings(ks[0], kinkal.release_from_env())["collections"] == [p["ksf"]]

    def _prune_stages(self):
        """Drop the stage settings that no planned path reads (a path skipped after its layout was set up), so the
        device stages run only for planned paths."""
        used = lambda key: {p.get(key) for p in self.plan.values()}
        self.ahfs = {k: v for k, v in self.ahfs.items() if k in used("ahf")}
        self.rhfs = {k: v for k, v in self.rhfs.items() if k in used("rhf")}
        self.chfs = {k: v for k, v in self.chfs.items() if k in used("chf")}
        self.mprs = {k: v for k, v in self.mprs.items() if k in used("mpr")}
        cst = {p["tc"] for p in self.plan.values() if p["family"] == "cst"}
        self.stc = {k: v for k, v in self.stc.items() if k in cst}

    def _plan_tracker_layout(self, name, p, ps):
        phys = self.cfg["physics"]
        if p["family"] == "cst":
            if p["unsupported"]:                 # cst_CosmicTrackSeed: LineFinder + CosmicSeedFilter, not on the device yet
                self.skipped[name] = p["unsupported"]
                return
            try:
                self.stc[p["tc_producer"]] = simpletc.settings(self.mods[p["tc_producer"]])
            except ValueError as e:
                self.skipped[name] = [str(e)]
                return
            self.plan[name] = {"tc": p["tc_producer"], "helix": None, "ksf": None, "filters": p["filters"],
                               "family": "cst", "min_helices": 1, "ps": ps}
            return
        if p["family"] == "cpr" and not self.cpr:
            self.skipped[name] = ["calorimeter-seeded: opt-in (Chain(cpr=True), with CaloDigis in the batch)"]
            return
        labels = phys[name]
        tcl = self._tc_label(p)
        mlbl = next((lbl for lbl in labels if self.mods.get(lbl, {}).get("module_type") == "RobustMultiHelixFinder"),
                    None)
        if mlbl is not None and not self.mpr:
            self.skipped[name] = ["multi-helix finder: opt-in (Chain(mpr=True), decide --mpr, TRIGGER_DEVICE_MPR=1)"]
            return
        if mlbl is not None:                     # mpr: RobustMultiHelixFinder + MergeHelices (mpr.py)
            merger = next((lbl for lbl in labels if self.mods.get(lbl, {}).get("module_type") == "MergeHelices"), None)
            fins = self.mods[merger]["HelixFinders"] if merger else []
            if fins != [f"{mlbl}:Positive", f"{mlbl}:Negative"] or self.mods[mlbl]["TimeClusterCollection"] != tcl:
                self.skipped[name] = [f"mpr layout not supported: {merger} {fins}"]
                return
            try:
                self.mprs[mlbl] = (mpr.settings(self.mods[mlbl]), mpr.merge_settings(self.mods[merger]))
            except ValueError as e:
                self.skipped[name] = [str(e)]
                return
            ksf = next((lbl for lbl in labels if lbl.startswith("Trig") and "KSF" in lbl and "MC" not in lbl), None)
            self.plan[name] = {"tc": tcl, "helix": None, "mpr": mlbl, "ksf": ksf, "filters": p["filters"],
                               "family": "mpr", "min_helices": p["min_helices"], "ps": ps}
            return
        hel = next((lbl for lbl in labels if self.mods.get(lbl, {}).get("module_type") in HELIX_TYPES), None)
        has_hs = any(role == "hs" for role, _, _ in p["filters"])
        if (has_hs and hel is None) or "proton" in name or p["unsupported"] or p["min_helices"] > 1:
            # e.g. MultiHelixFilter (several helices per cluster): not on the device; the proton paths (apr_proton,
            # since mu2e-trig-config v8_13_00 apr_proton_p150 / p250 / p335): TrigAprProtonHelixFinder on the TZ
            # proton clusters is not ported
            self.skipped[name] = p["unsupported"] or (
                ["proton path: the proton helix finder (TrigAprProtonHelixFinder) is not on the device"]
                if "proton" in name else ["no helix finder for the HelixFilter, or minNHelices > 1"])
            return
        chf = None
        if p["family"] == "cpr":                 # CalHelixFinder + MergeHelices (calhelix.py)
            chf = next((lbl for lbl in labels if self.mods.get(lbl, {}).get("module_type") == "MergeHelices"), None)
            fins = [f.split(":")[0] for f in self.mods[chf]["HelixFinders"]] if chf else []
            if hel is None or fins != [hel] or self.mods[hel].get("module_type") != "CalHelixFinder" or \
                    self.mods[hel]["TimeClusterCollectionLabel"] != tcl:
                self.skipped[name] = [f"cpr layout not supported: {hel} {chf} {fins}"]
                return
            try:
                self.chfs[chf] = (hel, calhelix.settings(self.mods[hel], self.mods[chf]))
            except ValueError as e:
                self.skipped[name] = [str(e)]
                return
        ahf = None
        if p["family"] == "apr" and self.apr_helix and hel and self.mods[hel].get("module_type") == "AgnosticHelixFinder":
            ahf = next((lbl for lbl in labels if self.mods.get(lbl, {}).get("module_type") == "MergeHelices"), None)
            fins = [f.split(":")[0] for f in self.mods[ahf]["HelixFinders"]] if ahf else []
            if fins != [hel] or self.mods[hel]["tcCollLabel"] != tcl:
                self.skipped[name] = [f"apr helix layout not supported: {hel} {ahf} {fins}"]
                return
            try:
                self.ahfs[ahf] = (hel, aprhelix.settings(self.mods[hel]), aprhelix.merge_settings(self.mods[ahf]))
            except ValueError as e:
                self.skipped[name] = [str(e)]
                return
        rhf = None
        if p["family"] == "tpr" and self.tpr_helix and hel and self.mods[hel].get("module_type") == "RobustHelixFinder":
            rhf = next((lbl for lbl in labels if self.mods.get(lbl, {}).get("module_type") == "MergeHelices"), None)
            fins = [f.split(":")[0] for f in self.mods[rhf]["HelixFinders"]] if rhf else []
            if fins != [hel] or self.mods[hel]["TimeClusterCollection"] != tcl:
                self.skipped[name] = [f"tpr helix layout not supported: {hel} {rhf} {fins}"]
                return
            try:
                self.rhfs[rhf] = (hel, rhelix.settings(self.mods[hel]), rhelix.merge_settings(self.mods[rhf]))
            except ValueError as e:
                self.skipped[name] = [str(e)]
                return
        hcfg_label = self._helix_label(hel) if hel and chf is None and ahf is None and rhf is None else None
        if p["family"] == "cpr":                 # CalSeedFit (TrigCalSeedFitDe): found by its type
            ksf = next((lbl for lbl in labels if self.mods.get(lbl, {}).get("module_type") in KSF_TYPES), None)
        else:
            ksf = next((lbl for lbl in labels if lbl.startswith("Trig") and "KSF" in lbl and "MC" not in lbl), None)
        self.plan[name] = {"tc": tcl, "helix": hcfg_label, "chf": chf, "ahf": ahf, "rhf": rhf, "ksf": ksf,
                           "filters": p["filters"],
                           "family": p["family"], "min_helices": p["min_helices"], "ps": ps}

    def _tc_label(self, p):
        """Device time-cluster settings: the path's TimeClusterFinder, or the matching-pitch one for TZClusterFinder."""
        m = self.mods[p["tc_producer"]]
        if m["module_type"] in ("TimeClusterFinder", "CalTimePeakFinder") or (self.tz and m["module_type"] == "TZClusterFinder"):
            return p["tc_producer"]
        return "TrigTimeClusterFinder"

    def _helix_label(self, hel):
        m = self.mods[hel]
        if m["module_type"] == "RobustHelixFinder":
            return hel
        return "TrigHelixFinder"

    def _tc_settings(self, lbl):
        """TimeClusterFinder settings; with mpr paths, every producer also returns the stock hit order (`order`)."""
        return {**timecluster.settings(self.mods[lbl]), "order": bool(self.mprs) or bool(self.rhfs)}

    def _tc_labels(self):
        """TimeClusterFinder settings the tpr/apr paths use (cst clusters come from SimpleTimeCluster)."""
        return sorted({p["tc"] for p in self.plan.values() if p["family"] in ("tpr", "apr", "mpr")} - set(self.tz_s))

    def _helix_keys(self):
        return sorted({(p["tc"], p["helix"]) for p in self.plan.values() if p.get("helix")})

    def _decide(self, batch, kt=None):
        sh = hits.straw_hits(batch, self.cond_dev, self.sh, self.tot_bins)
        ph = self._flag(hits.panel_hits(sh, self.ph), batch)
        pind = ph.pop("pind", None)
        E = batch["valid"].shape[0]
        tcs, hxs = {}, {}
        cl = None
        if self.calo_s is not None:                  # calo clusters (cpr, tz and calo-seeded time clusters)
            dg = {k: batch["cd_" + k] for k in CALO_KEYS}
            _, cl = calo.reconstruct(dg, batch["pbt"].astype(jnp.float32), self.calo_s, C=CPR_CLUSTERS)
        tcl = cl if self.tc_calo else None
        for group in self._tc_groups():              # producers that differ only in pitch share one batched call
            ss = [self._tc_settings(lbl) for lbl in group]
            # calo seeds add candidates per event: a larger pair capacity keeps the gathered path
            K = E * len(group) * (8 if tcl is not None else 1)
            res = (timecluster.time_clusters_multi_pairs(ph, ss, self.net, K=K, cl=tcl, cnet=self.cnet)
                   if self.pairs else timecluster.time_clusters_multi(ph, ss, self.net, cl=tcl, cnet=self.cnet))
            if tcl is not None:                      # calo clusters past CPR_CLUSTERS are not seen
                res = [{**r, "overflow": r["overflow"] | jnp.where(cl["overflow"], 8, 0).astype(r["overflow"].dtype)}
                       for r in res]
            tcs.update(zip(group, res))
        for lbl, s in self.tz_s.items():             # tz: TZClusterFinder port on the flagged panel hits + calo clusters
            z = tzcluster.clusters({k: v for k, v in ph.items() if k != "df_err"}, cl, s)
            tcs[lbl] = {"valid": z["valid"], "nsh": z["nsh"], "t0": z["t0"], "members": z["members"],
                        "calo": z["calo"], "order": z["order"], "overflow": (z["overflow"] != 0) | cl["overflow"]}
        for mlbl, (hlbl, s, ms) in sorted(self.ahfs.items()):   # apr: AgnosticHelixFinder + MergeHelices
            tz = tcs[self.mods[hlbl]["tcCollLabel"]]
            seeds, _ = aprhelix.helices({k: v for k, v in ph.items() if k != "df_err"},
                                        {k: tz[k] for k in ("valid", "order", "calo")}, cl, s)
            hx = aprhelix.merge(seeds, ph["x"].shape[1], ms, self.fz)
            hxs[("ahf", mlbl)] = {**hx, "overflow": seeds["overflow"],
                                  **({"kf_calo": seeds["calo"]} if self.kf_paths else {})}
        for mlbl, (hlbl, s, ms) in sorted(self.rhfs.items()):   # tpr: RobustHelixFinder + MergeHelices
            tc = tcs[self.mods[hlbl]["TimeClusterCollection"]]
            KT = tc["valid"].shape[1]
            tcx = {"valid": tc["valid"], "order": tc["order"], "t0": tc["t0"], "t0err": tc["t0err"],
                   "calo": tc["calo"] if tcl is not None else jnp.full((E, KT), -1, jnp.int32)}
            clx = ({"disk": cl["disk"], "time": cl["time"]} if tcl is not None else
                   {"disk": jnp.zeros((E, 1), jnp.int32), "time": jnp.zeros((E, 1), jnp.float32)})
            seeds, _ = rhelix.helices({k: v for k, v in ph.items() if k != "df_err"}, tcx, clx, s)
            hx = rhelix.merge(seeds, ph["x"].shape[1], ms, self.fz)
            hxs[("rhf", mlbl)] = {**hx, "overflow": seeds["overflow"],
                                  **({"kf_calo": seeds["calo"], "kf_status": seeds["status"]} if self.kf_paths else {})}
        if self.cpr_tp:                              # cpr: CalTimePeakFinder on the panel hits and calo clusters
            for lbl, s in self.cpr_tp.items():
                pk = cprmod.time_peaks(ph, cl, s)
                # overflow: more clusters than CPR_CLUSTERS (the later ones are not seen), reported per path
                tcs[lbl] = {"valid": pk["tc"], "nsh": pk["nsh"], "t0": pk["t0"], "members": pk["hits"],
                            "overflow": cl["overflow"],
                            "cl": {k: cl[k] for k in ("disk", "time", "cog_x", "cog_y")}}
            # CalHelixFinder per (event, time peak), then MergeHelices per event over its seeds in peak order;
            # mergers whose settings agree share one batched call
            groups = {}
            for mlbl, (hlbl, s) in sorted(self.chfs.items()):
                groups.setdefault(tuple(sorted(s.items())), []).append(mlbl)
            for group in groups.values():
                s = self.chfs[group[0]][1]
                sets = [tcs[self.mods[self.chfs[m][0]]["TimeClusterCollectionLabel"]] for m in group]
                res = calhelix.helices(ph, sets, cl, s, self.chf_geom, self.fz)
                hxs.update({("cpr", m): r for m, r in zip(group, res)})
        for group in self._helix_groups():           # helix finders with the same settings share one batched call
            s = helix.settings(self.mods[group[0][1]])
            sets = [tcs[key[0]] for key in group]
            bkg = self._hbkg(group[0][1])
            res = (helix.helices_multi_pairs(ph, sets, s, self.fz, K=E * len(group), bkg_mask=bkg) if self.pairs else
                   helix.helices_multi(ph, sets, s, self.fz, bkg_mask=bkg))
            hxs.update(zip(group, res))
        kfres = None
        if self.kf_paths:
            kfres = ("pending", sh, pind, cl, kt)
        return self._paths(batch, sh, ph, tcs, hxs, kfres, cl=cl if self.tc_calo else None)

    def _tc_groups(self):
        """Time-cluster producers grouped by their settings apart from the pitch, in label order."""
        groups = {}
        for lbl in self._tc_labels():
            s = self._tc_settings(lbl)
            groups.setdefault(tuple(sorted((k, v) for k, v in s.items() if k != "pitch")), []).append(lbl)
        return list(groups.values())

    def _helix_groups(self):
        """(time-cluster producer, helix finder) keys grouped by identical helix settings, in key order."""
        groups = {}
        for key in self._helix_keys():
            s = helix.settings(self.mods[key[1]])
            # cpr time peaks have another slot count than the time clusters: their own batched call
            groups.setdefault((key[0] in self.cpr_tp, key[0] in self.tz_s) + tuple(sorted(s.items())), []).append(key)
        return list(groups.values())

    # compact path: candidates -> (host: counts) -> refined clusters on candidate pairs -> (host: counts) -> helices on
    # valid pairs and the path decisions
    def _stage_candidates(self, batch):
        sh = hits.straw_hits(batch, self.cond_dev, self.sh, self.tot_bins)
        ph = self._flag(hits.panel_hits(sh, self.ph), batch)
        cands = {lbl: timecluster.candidates(ph, self._tc_settings(lbl)) for lbl in self._tc_labels()}
        return sh, ph, cands, {lbl: jnp.sum(c[2]) for lbl, c in cands.items()}

    def _refine_one(self, cand, lbl, k):
        tc = timecluster.refine_pairs(*cand, self._tc_settings(lbl), self.net, k)
        return tc, jnp.sum(tc["valid"])

    def _helix_one(self, ph, tc, key, k):
        return helix.helices_pairs(ph, tc, helix.settings(self.mods[key[1]]), self.fz, k, bkg_mask=self._hbkg(key[1]))

    def _flag(self, ph, batch):
        """TrigFlagPH: DeltaFinder's flags on the panel hits, when the port is on (its error bits ride along)."""
        if self.df is None:
            return ph
        fl, _, err, _ = dfmod.flag_hits({**ph, "spill": batch["spill"]}, *self.df)
        return {**ph, "flag": fl.astype(ph["flag"].dtype), "df_err": err}

    def _hbkg(self, lbl):
        """A helix finder's HitBackgroundBits as a mask, when DeltaFinder flags the hits (else 0, as before)."""
        if self.df is None:
            return 0
        return hits.bits([b for b in self.mods[lbl].get("HitBackgroundBits", []) if b in hits.STRAW_FLAGS])

    def _packed(self, batch, res):
        out, aux, _ = res
        layout = pack_layout(out, aux)
        self._layouts[tuple(batch["valid"].shape)] = layout      # trace time
        return pack(out, aux, layout)

    def _decide_packed(self, batch, kt=None):
        return self._packed(batch, self._decide(batch, kt))

    def _paths_packed(self, batch, sh, ph, tcs, hxs):
        return self._packed(batch, self._paths(batch, sh, ph, tcs, hxs))

    def _decide_compact(self, batch, packed=False):
        """The compact path (one jitted call per stage and producer; compiles add up over producers instead of
        multiplying): candidates, the counts to the host, refined clusters on the candidate pairs, the valid counts to
        the host, helices on the valid pairs, then the path decisions."""
        sh, ph, cands, n = self._fa(batch)
        n = jax.device_get(n)
        slots = cands[self._tc_labels()[0]][2].size if self._tc_labels() else 0
        tcs, nv = {}, {}
        for lbl in self._tc_labels():
            tcs[lbl], nv[lbl] = self._fr(cands[lbl], lbl=lbl, k=pair_bucket(int(n[lbl]), slots))
        nv = jax.device_get(nv)
        hxs = {key: self._fh(ph, tcs[key[0]], key=key, k=pair_bucket(int(nv[key[0]]), slots))
               for key in self._helix_keys()}
        return (self._fpp if packed else self._fp)(batch, sh, ph, tcs, hxs)

    def warmup(self, batch):
        """Compact path: compile every pair capacity of every stage for the shapes of `batch` (a packed block; its
        contents are not used), so a job pays the compiles of a hit-axis size once, up front, instead of whenever a
        batch first reaches a new capacity."""
        if not self.compact:
            return
        b = {k: jnp.zeros_like(jnp.asarray(v)) for k, v in batch.items()}
        sh, ph, cands, _ = self._fa(b)
        slots = cands[self._tc_labels()[0]][2].size if self._tc_labels() else 0
        ks = sorted({pair_bucket(n, slots) for n in (0, slots // 4 + 1, slots)})
        tcs = {}
        for lbl in self._tc_labels():
            for k in ks:
                tcs[lbl], _ = self._fr(cands[lbl], lbl=lbl, k=k)
        hxs = {}
        for key in self._helix_keys():
            for k in ks:
                hxs[key] = self._fh(ph, tcs[key[0]], key=key, k=k)
        jax.block_until_ready(self._fpp(b, sh, ph, tcs, hxs))

    def _paths(self, batch, sh, ph, tcs, hxs, kfres=None, cl=None):
        out, aux = {}, {}
        if "df_err" in ph:                       # events where DeltaFinder reaches a case stock leaves undefined
            aux["TrigFlagPH:err"] = ph["df_err"]
        ev = batch["event"]
        diag_off = {}
        if self.stc:                             # cst paths: off-spill hits and SimpleTimeCluster clusters
            sh2 = hits.reflag_straw_hits(sh, self.sh_off)
            ph2 = hits.panel_hits_other(sh, {k: v for k, v in ph.items() if k != "df_err"}, self.ph, sh2, self.ph_off)
            tcs = {**tcs, **{lbl: simpletc.clusters(ph2, s) for lbl, s in self.stc.items()}}
            diag_off = {"sh_offsp": sh2, "ph_offsp": ph2}
        if self.mprs:                            # mpr paths: RobustMultiHelixFinder + MergeHelices on their clusters
            hxs = dict(hxs)
            for lbl, (sm, mm) in self.mprs.items():
                tcl = self.mods[lbl]["TimeClusterCollection"]
                hxs[("mpr", lbl)] = mpr.helices(ph, tcs[tcl], sm, mm, self.fz, cl=cl, cgeo=self.cgeo)
        kf, kfl = {}, None
        if kfres is not None:                    # kalfit: the fit lanes (the fits run per instance, _kf_finish)
            _, sh_k, pind, cl_k, kt = kfres
            kfl = self._kf_lanes(sh_k, pind, ph, tcs, hxs, cl_k, kt)
            kf = self.kf_paths
        nsd = jnp.sum(batch["valid"], axis=1)    # straw digis of the event (DigiFilter)
        tc_nsh = {lbl: jnp.max(jnp.where(tc["valid"], tc["nsh"], 0), axis=1) for lbl, tc in tcs.items()}
        if self.lumi:                            # the LumiStreamFilter counter runs on the host, per subrun
            aux["run"], aux["subrun"] = batch["run"], batch["subrun"]
        for name, p in sorted(self.plan.items()):
            k = self.draw_index.get(name)              # None for the families without draws
            ok = batch["valid_event"] & paths.prescale_pass(ev, batch["spill"], p["ps"])
            if p["family"] in ("disabled", "digi", "lumi", "prescale"):
                for role, lbl, fc in p["filters"]:
                    if role == "DigiFilter":
                        ok = ok & paths.digi_pass(nsd, fc)
                out[name] = ok if p["family"] != "disabled" else jnp.zeros_like(ok)
                continue
            tc = tcs[p["tc"]]
            hx = hxs.get(("mpr", p["mpr"]) if p["family"] == "mpr" else
                         ("cpr", p["chf"]) if p.get("chf") else ("ahf", p["ahf"]) if p.get("ahf") else
                         ("rhf", p["rhf"]) if p.get("rhf") else
                         (p["tc"], p["helix"]))
            if p["family"] == "mpr":
                aux[name + ":overflow"] = hx["overflow"]           # time clusters with more hits than the finder's slots
            if p["family"] in ("tpr", "apr", "mpr") and p["tc"] not in self.tz_s:
                aux[name + ":tcoverflow"] = tc["overflow"] != 0    # a TimeClusterFinder capacity (timecluster.py)
            if p["tc"] in self.tz_s:
                aux[name + ":tzoverflow"] = tc["overflow"]         # a TZ capacity, or calo clusters past CPR_CLUSTERS
            if p.get("ahf"):
                aux[name + ":ahoverflow"] = hx["overflow"] != 0    # an AgnosticHelixFinder capacity (aprhelix.py)
            if p.get("rhf"):
                aux[name + ":rhoverflow"] = hx["overflow"] != 0    # a RobustHelixFinder capacity (rhelix.py)
            if p["family"] == "cpr":
                aux[name + ":overflow"] = tc["overflow"]           # events with more calo clusters than CPR_CLUSTERS
                aux[name + ":hxoverflow"] = hx["overflow"]        # time peaks with more hits than the finder's slots
                aux[name + ":hxerr"] = hx["err"]                 # stock behaviour the finder flags (calhelix.py)
            hs_mask = None
            # kalfit paths are on the device end to end: no response draws (and no binned final layer)
            binned = None if name in kf else self.response.get(name, {}).get("final")
            for role, lbl, fc in p["filters"]:
                if role == "sd":
                    ok = ok & paths.digi_pass(nsd, fc)
                elif role == "tc":
                    if p["family"] == "apr":   # TZClusterFinder makes no cluster below clusterThresh straw hits
                        thr = int(self.mods[self.dpaths[name]["tc_producer"]].get("clusterThresh", 0))
                        fc = {**fc, "minNStrawHits": max(int(fc["minNStrawHits"]), thr)}
                    if p["family"] == "cpr":   # every time peak has its calo cluster
                        fc = {**fc, "requireCaloCluster": False}
                    tc_ok = paths.tc_pass(tc, fc)
                    ok = ok & tc_ok
                    aux[name + ":tc"] = ok
                elif role == "hs":
                    hp = paths.helix_pass(hx, fc)
                    hs_mask = hp
                    ok = ok & (jnp.sum(hp, axis=1) >= int(fc.get("minNHelices", 1)))
                    aux[name + ":hs_raw"] = ok
                    f = 1.0 if (binned or name in kf) else float(self.response.get(name, {}).get("hs", 1.0))
                    if f < 1.0:
                        ok = ok & self._below(ev, self.salt + 1000 + k, f)
                    aux[name + ":hs"] = ok
                elif role == "ks" and name in kf:
                    aux[name + ":pre_ks"] = ok            # the KalSeedFilter result joins in _kf_finish
                elif role == "ks":
                    mom = float(self.mods[p["ksf"]].get("HelixMask", {}).get("MinHelixMom", 0.0)) if p["ksf"] else 0.0
                    ok = ok & paths.kalseed_pass(hx, fc, mom, 1.0, ev, self.salt + k)
                    aux[name + ":ks_raw"] = ok
                    f = 1.0 if binned else float(self.response.get(name, {}).get("ks", 1.0))
                    if f < 1.0:
                        ok = ok & self._below(ev, self.salt + k, f)
            aux[name + ":tcnsh"] = tc_nsh[p["tc"]]
            fdt = jnp.float32 if self.precision == "float32" or self.x64 == "paths" else jnp.float64
            hp = jnp.max(jnp.where(hx["ok"], hx["p"], 0.0), axis=1).astype(fdt) if hx is not None else None
            if hp is not None:
                aux[name + ":help"] = hp
            if binned:
                aux[name + ":raw"] = ok
                nf = np.shape(binned["f"])
                edges = self._edges(binned["edges"], fdt)
                ib = jnp.clip(jnp.searchsorted(edges, tc_nsh[p["tc"]].astype(fdt), side="right") - 1, 0, nf[-1] - 1)
                if "edges_p" in binned and hp is not None:   # 2D: helix momentum rows x time-cluster hits
                    ep = self._edges(binned["edges_p"], fdt)
                    jp = jnp.clip(jnp.searchsorted(ep, hp, side="right") - 1, 0, nf[0] - 1)
                    sel = (jp, ib)
                else:
                    sel = (ib,)
                ok = ok & self._below(ev, self.salt + 2000 + k, binned["f"], sel)
            out[name] = ok
            if hs_mask is not None:
                aux[name + ":hsmask"] = hs_mask
                aux[name + ":fcent"] = hx["fcent"]
        diag = {"sh": sh, "ph": ph, "tc": tcs, "hx": hxs, **diag_off} if self.debug else {}
        if kfl is not None:
            diag["_kf_lanes"] = kfl
        return out, aux, diag

    def _below(self, ev, salt, f, sel=None):
        """paths.draw(ev, salt) < f, f a pass probability or (with sel, index arrays into it) a table of them. With
        x64="paths" the float64 draw's comparison done exactly in 32-bit arithmetic (paths.below64)."""
        if self.x64 == "paths":
            hi, lo = paths.thresholds64(f)
            if sel is not None:
                hi, lo = jnp.asarray(hi)[sel], jnp.asarray(lo)[sel]
            return paths.below64(*paths.draw_words(ev, salt), hi, lo)
        fdt = jnp.float32 if self.precision == "float32" else jnp.float64
        return paths.draw(ev, salt) < (f if sel is None else jnp.asarray(f, fdt)[sel])

    def _edges(self, e, fdt):
        """Bin edges for searchsorted(side="right"); x64="paths": float32 edges rounded up, so a float32 value is
        past an edge exactly when it is past the float64 edge."""
        return paths.edges_up32(e) if self.x64 == "paths" else jnp.asarray(e, fdt)

    @staticmethod
    def _to_device(batch):
        """The batch's host arrays on the device in one device_put (dtypes as jnp.asarray gives them): jnp.asarray per
        array ran one small copy program each, about 13 per batch, each dispatched from the host. The double pbt also
        goes as its two uint32 words (hits.pbt_words): with x64 off a float64 argument is rounded to float32, and the
        straw hits subtract the double, as StrawHitReco."""
        b = dict(batch)
        if "pbt" in b and "pbt_hi" not in b:
            b["pbt_hi"], b["pbt_lo"] = hits.pbt_words(b["pbt"])
        return jax.device_put(b)

    def decide(self, batch):
        b = self._to_device(batch)
        if self.kf_paths:
            kt = self.kf_args()
            out, aux, diag = self._fn(b, kt)
            diag = dict(diag)
            return self._kf_finish(out, aux, diag, diag.pop("_kf_lanes"), kt)
        return self._decide_compact(b) if self.compact else self._fn(b)

    def decide_packed(self, batch):
        """decide's decisions and stage arrays (no diagnostics), stacked on the device into one array per dtype and
        shape. Returns (key, arrays); after a device_get, `unpack(key, arrays)` gives decide's (out, aux) on the
        host, the same bits."""
        if self.kf_paths:                         # kalfit: the decisions, then packed on the device for the same API
            out, aux, _ = self.decide(batch)      # (decide moves the batch to the device)
            layout = pack_layout(out, aux)
            self._layouts[tuple(np.shape(batch["valid"]))] = layout
            return tuple(np.shape(batch["valid"])), pack({k: jnp.asarray(v) for k, v in out.items()},
                                                 {k: jnp.asarray(v) for k, v in aux.items()}, layout)
        b = self._to_device(batch)
        arrays = self._decide_compact(b, packed=True) if self.compact else self._fnp(b)
        return tuple(b["valid"].shape), arrays

    def unpack(self, key, arrays):
        return unpack(arrays, self._layouts[key])

    def finish(self, decisions, aux, n_events):
        """Host: the stateful D0-phi prescale of HelixFilter, counting invocations in event order."""
        out = {k: np.asarray(v)[:n_events] for k, v in decisions.items()}
        for name, p in self.plan.items():
            if p["family"] == "lumi":            # LumiStreamFilter: event counter per subrun, in event order
                fc = next(cf for t_, _, cf in p["filters"] if t_ == "LumiStreamFilter")
                out[name] = paths.lumi_stream(out[name], np.asarray(aux["run"])[:n_events],
                                              np.asarray(aux["subrun"])[:n_events], fc)
                continue
            for role, lbl, fc in p["filters"]:
                if role != "hs":
                    continue
                cuts = [fc[s] for s in ("posHelicitySelection", "negHelicitySelection")
                        if fc[s].get("configured") and fc[s].get("prescaleUsingD0Phi")]
                if not cuts:
                    continue
                reached = np.asarray(aux[name + ":tc"])[:n_events]
                calls = np.cumsum(reached)
                mask = np.asarray(aux[name + ":hsmask"])[:n_events]
                pres = paths.ipa_prescale(calls, np.asarray(aux[name + ":fcent"])[:n_events].astype(np.float32),
                                          cuts[0]["prescalerPar"])
                out[name] = out[name] & np.any(mask & pres, axis=1)
        return out
