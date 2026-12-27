"""The resident CRV deadtime route: the mixed microbunches of ``crvfastsim.deadtime.fastmc`` through the resident
device CRV response (``mixing.device_crv``), then the host coincidence finder and the same deadtime ladder.

Per batch of microbunches (the mixing, event timing, track pairing and ladder are fastmc's, with the same random
draws for the same seed and batch):

  host    fastmc.draw / fastmc.event_timing: intensity, donors per stream, the donors' CRV steps, bunch times
  device  groups of ``u`` microbunches: steps -> photons -> SiPM charges -> digis -> reconstructed pulses
          (``Adapter.charges``, ``digis``, ``pulses`` with the keys of ``Adapter.apply``), each group padded to the
          smallest row tier that holds it
  host    coinc_jax.find_async / finish on the pulses (JAX tiers, NumPy fallback for overflowing groups; the full
          chain's finder), fastmc.coinc_table, fastmc.deadtime_ladder

``finder="device"`` (opt-in, ``--finder device``; exact; ``"windows"``: its wide rows enumerate the combinations over
time windows, DEVICE_COINC_WINDOW_TIERS; ``"blocks"``: the windows finder on hit-capped rows of exact link-blocks,
DEVICE_COINC_BLOCK_TIERS) runs the coincidence finder inside each tier's program
instead: ``Adapter.clusters`` (``coinc_jax.find_dense``, the full chain's finder model, with ``cluster_fields`` "on"
for the ladder's member columns), its hit buffer in ``coinc_tiers`` rows (DEVICE_COINC_TIERS unless the capacity file
gives them). The fixed-size (masked) cluster arrays come back to the host instead of the pulse table; their live rows
make fastmc.coinc_table's table (``bar``, the first member's bar, is not carried: -1; ``nlayers`` counts the layers
with member PE). Same pulses, same clusters to rounding. Its overflow flags (crv_coinc_hits, crv_coinc_tier_events,
crv_coinc_combinations) grow the finder buffers of the tier in place: more step rows would not help them. The wide
hit rows slot their combinations per first-stage cluster (DEVICE_COINC_TIERS, as the host finder's CLUSTER_TIERS),
and the slots grow to the demand the finder reports (grow_slots), up to caps past which the group stops with an
error naming the host finder.

Capacities: ``deadtime_capacities/<run configuration>.json`` gives the row tiers of a group and each tier's
``device_crv`` capacities. A group that raises an overflow flag runs again on the next tier; on the top tier the
flagged buffers grow (a per-block charge buffer to 1.15 x its demand, so the faster per-block path stays) and the
tier recompiles. A group larger than the top tier gets a new tier scaled from the top one. Outputs never carry an
overflowed buffer. Each regrowth costs a compile, and a run that meets the tails of the per-block demand one block
at a time pays several: ``--block-headroom F`` (opt-in, default 1) grows every block of the regrown buffer to F x the
largest demand it has seen, not only the one over its buffer, and ``--save-capacities PATH`` writes the tiers of the
capacity file as the run left them (grown buffers; tiers the run added are left out, see Route.save_capacities),
rewritten after each batch and when a batch stops on an overflow, so the next run starts from them. Headroom never
grows a block past the shared buffer, and the shared buffer grows as without it. A per-block width does not enter
the draws (the substep blocks need the stable sampler, as everywhere), so while the regrown tier is the top one the
headroom gives the same pulses. Below the top tier a wider block can keep a group that would otherwise be promoted,
and a run from a saved file can differ wherever a shared buffer grew or (with --save-new-tiers) where a saved tier
replaces the one a fresh run would size, or turns a block overflow into a promotion: another stream of the same law.

Compile cache: ``--compile-cache DIR`` turns on JAX's persistent compilation cache (``crvfastsim.compile_cache``;
``JAX_COMPILATION_CACHE_DIR`` does too, for compiles over JAX's one-second threshold). A later run with the same
tiers, capacities, device precision, device, JAX/jaxlib and XLA flags reads the executables instead of compiling
them: the same executables, so the same outputs as the run that wrote them. The report records the cache settings
(``compile_cache``); ``route_stats.compile_log`` gives each program's preparation (``DC.prepare``, the dummy group,
the first copy of the assets) and compile times and whether the executable came from the cache.

Random streams: the response draws come from JAX keys (``fold_in(key(seed), first microbunch of the group)``), not
the NumPy generator of ``onspill.run``: same model, another stream. The capacity files select kernel A's
``binomial="stable"`` sampler with per-block substep and arrival buffers: the draws do not depend on the buffer
sizes, so the per-block buffers give the same pulses as the shared ones of the same tier and are faster. The tier's
shared ``photons``, ``thermal`` and cross-talk candidate (``ct1``-``ct3``) widths set each hit's position in the SiPM
stage's input and its length, on which its draws depend: a group that runs on another tier, or after one of those
buffers grew, gets another stream of the same law.
``binomial="jax"`` (the ``device_crv`` default) is the other stream of the same law. ``step_gate="host"`` (opt-in)
drops the steps outside the readout window before packing (device_crv drops them on the device): the same model, but
the remaining steps take other rows, so another stream of the same law.

Surrogate (opt-in approximation, ``--surrogate LIB``): the tabulated coincidence surrogate's library
(``crvfastsim.deadtime.surrogate``, trained with ``--surrogate-train``) answers on the device instead of device_crv and
the finder (``crvfastsim.deadtime.surrogate_jax.DeviceSurrogate``: groups of ``--surrogate-u`` microbunches, step rows
in tiers, the output rows growing to the demand). The mixing, event timing, ladder and the coinc table and report
formats are this route's; the report adds ``surrogate`` (library, its config, u, device float, tiers, capacity) and
``s_per_bunch`` (mix, pack, put, device, get, gather, compile, response). Its draws come from JAX keys
(``fold_in(key(seed + first microbunch of the batch), first microbunch of the group)``): the NumPy surrogate's
response law (python -m crvfastsim.deadtime.surrogate), another stream.

Device mixing (``--device-mix``, with ``--surrogate``; exact): the pools' step columns stay on the device
(``crvfastsim.deadtime.devicemix.DevicePools``); the host keeps fastmc.draw's draws (``fastmc.draw_donors``, the same
generator and order) and ships each group's donor ids, and the device overlays their steps in fastmc.overlay's order
before the surrogate program. The table equals the one from the host steps; the report adds ``device_mix`` (pool
bytes, events and steps, donor tiers, donors per microbunch) and ``s_per_bunch`` device_mix (the group's donor
arrays, their transfer and the overlay program) and device_mix_put (the transfer); the overlay is part of the response
time, and ``mix`` is then the host draws and the donor bookkeeping (devicemix.DevicePools.batch).
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np

CAPACITY_DIR = Path(__file__).resolve().parent / "deadtime_capacities"
DEFAULT_RC = "run2_v09_mdc2025bj"
ROWS_QUANTUM = 65536
BLOCKS = ("photon_blocks", "substep_blocks")
# capacities a flag grows (x2); a per-block charge buffer grows by its demand instead (BLOCK_FLAGS)
GROW = {"crv_substeps": ("substeps",), "crv_photons": ("photons",), "crv_thermal": ("thermal",),
        "crv_sipm_inputs": ("sipm_inputs",),
        "crv_sipm_candidates": ("ct1", "ct2", "ct3"),
        "crv_pixel_streams": ("pixel_short", "pixel_long_streams", "pixel_long_hits"),
        "crv_charge_clusters": ("charge_clusters",), "crv_cluster_charges": ("charges_per_cluster",),
        "crv_waveform_samples": ("waveform_samples",), "crv_digis": ("digis",),
        "crv_reco_waveforms": ("reco_waveforms",), "crv_reco_samples": ("reco_samples",),
        "crv_pulse_rounds": ("pulse_rounds",)}
# crv_pulse_window: a saturated plateau longer than the fit window's fixed slots (pulsefit_jax.PLATEAU_SLOTS); the
# full chain refits those waveforms on the host, which this route does not do, so it stops instead of growing
FATAL = ("crv_input", "crv_timing", "crv_optics_numeric", "crv_nonfinite", "crv_pulse_window")
MAX_REGROWS = 8               # regrowths of one group before the route gives up


class RouteOverflow(RuntimeError):
    """A group still overflows after MAX_REGROWS regrowths (the capacities it reached are worth keeping)."""
# per-block charge buffers: overflow flag -> (per-block capacity, shared capacity, per-block demand in the usage)
BLOCK_FLAGS = {"crv_substeps": ("substep_blocks", "substeps", "substeps_blocks"),
               "crv_photons": ("photon_blocks", "photons", "photons_blocks")}
BLOCK_MARGIN = 1.15           # a per-block buffer that overflows grows to its demand times this (capped at the shared)
NEW_TIER_MARGIN = 1.25        # rows of a new tier above the top one: the group's rows times this, rounded up
# buffers that scale with the padded step rows of a tier (a new tier above the top one scales them)
SCALE_ROWS = ("substeps", "photons", "ct1", "ct2", "ct3", "charge_clusters", "digis", "reco_waveforms", "sipm_inputs")
STEP_GATES = ("device", "host")
FINDERS = ("host", "device", "windows", "blocks")
# finder="device": the hit-buffer tiers [events, hits, slots, cluster_slots] after the [u, coinc_hits] buffer, unless
# a tier gives its own (the host finder's events reach ~2,500 hits of one sector type; the pairwise finder costs
# hits^2 per row). Their combinations are slotted per first-stage cluster as the host finder's wide rows
# (coinc_jax.CLUSTER_TIERS (512, 12): 64, (1024, 16): 128, (2048, 16): 256): busy rows need hundreds of slots per
# (side, layer), and the combination tensors cost slots^3-slots^4.
DEVICE_COINC_TIERS = [[4, 512, 12, 64], [2, 1024, 16, 128], [1, 2048, 16, 256], [1, 4096, 16, 512]]
# finder="windows": the same rows, the combinations enumerated from each hit over the hits of its first-stage cluster
# within the coincidence time window, `windows` per layer (find_dense windows: no bound on the hits per (cluster,
# layer) or on the clusters per row; the cost is hits x windows^3 per row). The windows grow to the demand the finder
# reports (grow_slots), at most WINDOWS_MAX. A capacity file's own coinc_tiers are kept as they are (their entries say
# the mode: [events, hits, windows] or [events, hits, slots, cluster_slots]).
DEVICE_COINC_WINDOW_TIERS = [[4, 512, 8], [2, 1024, 8], [1, 2048, 8], [1, 4096, 8]]
WINDOWS_MAX = 32
# finder="blocks": the windows finder on rows of a fixed hit width that hold exact link-blocks instead of events
# (device_crv coinc_rows "blocks": an event above coinc_hits is split as the host finder splits its groups, and each
# block goes to the narrowest tier that holds it, several blocks per row): [rows, hits, windows]. A row's width bounds
# a block, not the busiest event, so the rows stay narrow (the finder's clustering costs hits^3 per row) and do not
# regrow with each new busiest event. Rows grow to BLOCK_ROW_MARGIN x the rows the blocks needed (not bounded by u); a
# block wider than the widest tier adds a one-row tier of its width (grow_hits), the narrower tiers unchanged. The
# defaults hold the demand of a census at the run2 intensities (three intensity tiers, 100 microbunches each: blocks
# of up to 2,239 hits, at most 5 rows of 1,024-hit blocks and 2 blocks above 1,024 hits in a group, up to 18 windows
# in the widest rows), so a run starts without regrowing: each regrowth recompiles the tier's program.
DEVICE_COINC_BLOCK_TIERS = [[32, 256, 8], [8, 512, 8], [5, 1024, 9], [2, 2560, 18]]
BLOCK_ROW_MARGIN = 1.25
# the device finder's overflow flags: they grow the tier's finder buffers in place (not by promotion)
COINC_FLAGS = ("crv_coinc_hits", "crv_coinc_tier_events", "crv_coinc_combinations")
# the largest coinc_combinations (K, slots per side and layer) a regrowth may reach: the finder's dense combination
# tensors cost K^3-K^4 per row whatever the occupancy (K 64 -> 128 is 16 x the 4-layer tensor); above it the group
# stops with an error naming the host finder, which bounds K and sends busy rows elsewhere
COINC_COMBINATIONS_MAX = 128
# a cluster-slot tier grows to its rows' demand (finder usage): slots up to the host's 4-layer cap
# (coinc_jax.K_MAX_4LAYER), clusters to CLUSTER_MARGIN x the demand, at most CLUSTER_SLOTS_MAX
CLUSTER_SLOTS_K_MAX = 32
CLUSTER_SLOTS_MAX = 4096
CLUSTER_MARGIN = 1.25
CLUSTER_FIELDS = ("ev", "sectortype", "time", "tstart", "tend", "pe", "nhits", "pe_layer", "pe_side", "x", "y", "z")
PULSE_FIELDS = ("ev", "idx", "bar", "sipm", "time", "pe", "seq")
SURROGATE_U = 50             # --surrogate: microbunches per device program
CACHE_HIT_EVENT = "/jax/compilation_cache/cache_hits"
_cache_hits = [0]             # persistent-cache hits in this process (one listener, registered on first compile)
_listening = [False]


def device_coinc_tiers(caps, windows=False, blocks=False):
    """The hit-buffer tiers of the device finder for a tier's capacities: DEVICE_COINC_TIERS' (windows:
    DEVICE_COINC_WINDOW_TIERS', blocks: DEVICE_COINC_BLOCK_TIERS') tiers wider than its coinc_hits (the tiers must
    widen from it), or one tier of twice coinc_hits."""
    table = DEVICE_COINC_BLOCK_TIERS if blocks else DEVICE_COINC_WINDOW_TIERS if windows else DEVICE_COINC_TIERS
    wider = [list(t) for t in table if t[1] > caps["coinc_hits"]]
    return wider or [[1, 2 * int(caps["coinc_hits"]), *table[-1][2:]]]


HIT_ROW_STEP = 512     # crv_coinc_hits: the widest hit row grows to its demand rounded up to this


def grow_hits(caps, usage=None, blocks=False):
    """crv_coinc_hits: the widest hit row grows to the failed run's widest event (finder usage coinc_max_hits),
    rounded up to HIT_ROW_STEP; without a demand it doubles. blocks (rows of blocks): a one-row tier of that width
    (the widest block's, with the widest tier's windows) is added instead, so the rows of the narrower blocks keep
    their width."""
    usage = usage or {}
    tier = caps["coinc_tiers"][-1]
    if "coinc_max_hits" in usage:
        width = max(tier[1], -(-int(np.asarray(usage["coinc_max_hits"])) // HIT_ROW_STEP) * HIT_ROW_STEP)
    else:
        width = 2 * tier[1]
    if not blocks:
        tier[1] = width
    elif width > tier[1]:
        caps["coinc_tiers"].append([1, width, *tier[2:]])


def grow_tier_events(caps, u, usage=None, blocks=False):
    """crv_coinc_tier_events: each tier whose rows the failed run's events outnumbered (finder usage
    coinc_tier_<k>_events) grows to that demand, at most u (a group's microbunches); without a demand every tier
    doubles, at most u. blocks (rows of blocks; the usage counts rows): a tier whose blocks needed more rows than it
    has grows to BLOCK_ROW_MARGIN x that demand, without the bound u; without a demand every tier doubles."""
    usage = usage or {}
    cap = (lambda n: n) if blocks else (lambda n: min(n, u))
    for k, tier in enumerate(caps["coinc_tiers"], start=1):
        key = f"coinc_tier_{k}_events"
        if key in usage:
            need = int(np.asarray(usage[key]))
            if blocks and need > tier[0]:
                need = int(math.ceil(BLOCK_ROW_MARGIN * need))
            tier[0] = max(tier[0], cap(need))
        elif not any(n.endswith("_events") and n.startswith("coinc_tier_") for n in usage):
            tier[0] = max(tier[0], cap(2 * tier[0]))


def grow_slots(caps, usage=None):
    """crv_coinc_combinations: grow the finder slots the failed run's rows needed (finder usage, reported with
    cluster-slot or window tiers): coinc_combinations (the main buffer, and tiers without cluster slots) to its
    demand, a cluster-slot tier's slots to its demand and its clusters to CLUSTER_MARGIN x theirs, a window tier's
    windows to its demand. Without a demand
    coinc_combinations doubles. Past COINC_COMBINATIONS_MAX, CLUSTER_SLOTS_K_MAX, CLUSTER_SLOTS_MAX or WINDOWS_MAX the
    group stops
    with an error naming the host finder (which sends such rows to NumPy)."""
    def stop(what, need, cap):
        raise RuntimeError(f"crv_coinc_combinations: a group needs {need} {what} (at most {cap}; the combination "
                           f"tensors grow as slots^3-slots^4 per row); use the host finder")
    usage = usage or {}
    tiers = caps.get("coinc_tiers", [])
    shared = [int(np.asarray(usage["coinc_slots"]))] if "coinc_slots" in usage else []
    grown = False
    for k, tier in enumerate(tiers, start=1):
        slots, clusters = (int(np.asarray(usage[f"coinc_tier_{k}_{n}"])) if f"coinc_tier_{k}_{n}" in usage else 0
                           for n in ("slots", "clusters"))
        if len(tier) == 2:
            shared.append(slots)
            continue
        if len(tier) == 3:                  # windows per (hit, layer)
            if slots > tier[2]:
                if slots > WINDOWS_MAX:
                    stop(f"hits per layer in a coincidence window in a tier of {tier[1]} hits", slots, WINDOWS_MAX)
                tier[2], grown = slots, True
            continue
        if slots > tier[2]:
            if slots > CLUSTER_SLOTS_K_MAX:
                stop(f"slots per (cluster, layer) in a tier of {tier[1]} hits", slots, CLUSTER_SLOTS_K_MAX)
            tier[2], grown = slots, True
        if clusters > tier[3]:
            if clusters > CLUSTER_SLOTS_MAX:
                stop(f"multi-layer clusters in a row of {tier[1]} hits", clusters, CLUSTER_SLOTS_MAX)
            tier[3], grown = min(int(math.ceil(CLUSTER_MARGIN * clusters)), CLUSTER_SLOTS_MAX), True
    need, K0 = max(shared, default=0), caps["coinc_combinations"]
    if need > K0:
        if need > COINC_COMBINATIONS_MAX:
            stop("slots per side and layer", need, COINC_COMBINATIONS_MAX)
        caps["coinc_combinations"] = need
    elif not grown:                                   # no demand above the slots: double them
        if K0 >= COINC_COMBINATIONS_MAX:
            stop("slots per side and layer", f"more than {K0}", COINC_COMBINATIONS_MAX)
        caps["coinc_combinations"] = min(2 * K0, COINC_COMBINATIONS_MAX)


def _on_event(event, *args, **kwargs):
    if event == CACHE_HIT_EVENT:
        _cache_hits[0] += 1


def _listen_for_cache_hits():
    if not _listening[0]:
        import jax
        jax.monitoring.register_event_listener(_on_event)
        _listening[0] = True


class _Timing:
    """The timing fields a group reads (onspill.EventTiming has them too)."""

    def __init__(self, mc_pbtime, reco_pbtime, event_length):
        self.mc_pbtime, self.reco_pbtime, self.event_length = mc_pbtime, reco_pbtime, event_length


def round_rows(n, quantum=ROWS_QUANTUM):
    return int(math.ceil(max(int(n), 1) / quantum) * quantum)


def capacity_file(rc=DEFAULT_RC):
    return CAPACITY_DIR / f"{rc}.json"


def load_capacities(path, binomial=None):
    """(rc, u, {rows: capacities}) of a capacity file, tiers ascending. binomial overrides every tier's sampler;
    "jax" drops the per-block substep buffers (they need the stable sampler) and keeps the per-block arrival ones
    (exact with either sampler)."""
    spec = json.loads(Path(path).read_text())
    tiers = {int(r): dict(c) for r, c in spec["tiers"].items()}
    if binomial is not None:
        for c in tiers.values():
            c["binomial"] = binomial
            if binomial != "stable":
                c.pop("substep_blocks", None)
    return spec["rc"], int(spec["u"]), dict(sorted(tiers.items()))


class Route:
    """Row tiers and their compiled device programs for one run configuration (env: fastmc.setup)."""

    def __init__(self, env, tiers, u=4, step_gate="device", finder="host", pipeline=False, block_headroom=1.0):
        if not tiers:
            raise ValueError("a resident route needs at least one row tier")
        if step_gate not in STEP_GATES:
            raise ValueError(f"step_gate must be one of {STEP_GATES}, got {step_gate!r}")
        if finder not in FINDERS:
            raise ValueError(f"finder must be one of {FINDERS}, got {finder!r}")
        if not (math.isfinite(block_headroom) and block_headroom >= 1.0):
            raise ValueError(f"block_headroom must be a finite number >= 1, got {block_headroom!r}")
        self.env, self.u, self.step_gate, self.finder = env, int(u), step_gate, finder
        self.pipeline = bool(pipeline)
        self.block_headroom = float(block_headroom)
        self.tiers = {int(r): json.loads(json.dumps(c)) for r, c in sorted(tiers.items())}
        self._given = set(self.tiers)              # the tiers of the capacity file (tier_for may add others)
        self._programs, self._assets = {}, None
        # promoted_by / regrown_by: per overflow flag, the groups it moved to the next tier and the top-tier regrowths
        self.stats = dict(groups=0, promoted=0, regrown=0, new_tiers=0, compiles=0, compile_s=0.0, device_s=0.0,
                          finder_s=0.0, promoted_by={}, regrown_by={}, cache_hits=0, compile_log=[],
                          demand={}, steps_dropped=0,
                          profile=dict(pack_s=0.0, put_s=0.0, run_s=0.0, get_s=0.0, gather_s=0.0, put_bytes=0,
                                       get_bytes=0, runs=0), groups_by_tier={}, speculated=0, speculation_used=0)

    def gate(self, steps, timing):
        """step_gate "host": the steps device_crv's step gate keeps, plus any with a malformed payload or bar index
        (the device flags those; dropping them here would hide them). The dropped steps raise no photon on the device
        either: same model; the remaining steps take other rows, so another random stream of the same law."""
        from mixing import device_crv as DC
        cfg = self.env[4]
        ev = np.asarray(steps["event"], np.int64)
        t0, t1 = np.asarray(steps["t0"], float), np.asarray(steps["t1"], float)
        if getattr(cfg.response, "nan_end_time", "skip") == "start":
            t1 = np.where(np.isnan(t1), t0, t1)
        mc = np.asarray(timing.mc_pbtime, float)[np.clip(ev, 0, len(timing.mc_pbtime) - 1)]
        def fold(t):                                                                # device_crv._fold
            r = np.fmod(t, DC.PERIOD)
            return np.where(r < 0, r + DC.PERIOD, r)
        lo, hi = cfg.window
        a, b = fold(t0 + mc), fold(t1 + mc)
        inside = (np.isfinite(t0) & np.isfinite(t1) &
                  ~(((a < lo - 100) & (b < lo - 100)) | ((a > hi) & (b > hi)) | ((a > hi) & (b < lo - 100))))
        bad = np.isinf(t0) | np.isinf(t1)
        for name in DC.STEP_FLOATS:
            bad |= ~np.isfinite(np.asarray(steps[name], float))
        for name in ("edep", "p1", "len"):
            bad |= np.asarray(steps[name], float) < 0
        bar = np.asarray(steps["bar"], np.int64)
        bad |= (bar < 0) | (bar >= self.env[1].nbars)
        return inside | bad

    def capacity_spec(self, rc, new_tiers=False):
        """The tiers as they stand (grown buffers), in load_capacities' layout. Tiers that tier_for added are left
        out unless new_tiers: such a tier has no per-block buffers, and above the old top tier it would turn that
        tier's block overflows into promotions to the larger tier instead of regrowths."""
        keep = self.tiers if new_tiers else {r: c for r, c in self.tiers.items() if r in self._given}
        return dict(rc=rc, u=self.u, tiers={str(r): c for r, c in keep.items()})

    def save_capacities(self, path, rc, new_tiers=False):
        """Write capacity_spec(rc, new_tiers) to path through a temporary file of its own in the same directory (a
        run stopped mid-write leaves the last complete file; runs sharing a path do not collide, the last writer
        wins, their tiers are not merged; a run killed mid-write can leave a <name>.*.tmp file): a capacity file
        for the next run of the same configuration."""
        import os
        import tempfile
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        try:
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(tmp, 0o666 & ~umask)           # mkstemp's 0600 would make the file owner-only
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(self.capacity_spec(rc, new_tiers), indent=1, default=_json))
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def from_file(cls, env, path=None, binomial=None, step_gate="device", finder="host", pipeline=False,
                  block_headroom=1.0):
        rc = env[0]
        path = capacity_file(getattr(rc, "name", DEFAULT_RC)) if path is None else Path(path)
        file_rc, u, tiers = load_capacities(path, binomial)
        name = getattr(rc, "name", None)
        if name is not None and name != file_rc:
            raise ValueError(f"capacity file {path} is for run configuration {file_rc!r}, not {name!r}")
        return cls(env, tiers, u, step_gate=step_gate, finder=finder, pipeline=pipeline,
                   block_headroom=block_headroom)

    def _caps(self, rows):
        """device_crv capacities of a tier's program: the tier's, with the device finder's options when it is on."""
        caps = json.loads(json.dumps(self.tiers[rows]))
        if self.finder != "host":
            caps["cluster_fields"] = "on"
            caps.setdefault("coinc_tiers", self._coinc_tiers(caps))
        if self.finder == "blocks":
            caps["coinc_rows"] = "blocks"
        return caps

    def _coinc_tiers(self, caps):
        return device_coinc_tiers(caps, windows=self.finder == "windows", blocks=self.finder == "blocks")

    # ---------------------------------------------------------------------------------------------------- programs
    def program(self, rows):
        """(Adapter, device assets, compiled charges -> digis -> pulses [-> clusters with finder "device"]) of a tier,
        compiled ahead of its first group (compile_s; device_s is then the warm device time). The assets do not
        depend on the capacities: one device copy serves every tier."""
        if rows not in self._programs:
            import jax
            import jax.numpy as jnp
            from mixing import device_crv as DC
            _, geom, counters, cond, cfg, tabs, pmap = self.env
            _listen_for_cache_hits()
            t0 = time.perf_counter()
            m = DC.prepare(geom, cond, cfg, counters, self._caps(rows), tabs, pmap)
            if self._assets is None:
                self._assets = jax.device_put(m.assets)
            assets = self._assets
            blocks = any(name in self.tiers[rows] for name in BLOCKS)
            on_device = self.finder != "host"

            def run(collection, timing, assets, key):
                kq, kd = jax.random.split(key)          # the charge and digi keys of Adapter.apply
                # report: the charge buffers' demand (Adapter.apply reports it too), per block with the blocks
                q, eq = m.charges(collection, timing, assets, kq, report=True, block_usage=blocks)
                usage = q.pop("usage")
                d, ed = m.digis(q, timing, assets, kd)
                p, ep = m.pulses(d, timing, assets)
                bad = jnp.array(False)
                for value in p.values():
                    if value.dtype.kind == "f":
                        bad |= jnp.any(p["mask"] & ~jnp.isfinite(value))
                if not on_device:
                    return p, {**eq, **ed, **ep, "crv_nonfinite": bad}, usage
                c, ec = m.clusters(p, timing, assets, report=True)       # the finder's demand, for grow_slots
                usage = {**usage, **c["usage"]}
                c = {name: c[name] for name in ("mask", *CLUSTER_FIELDS)}
                return c, {**eq, **ed, **ep, **ec, "crv_nonfinite": bad}, usage
            col, tm = self.group({c: np.zeros(0) for c in (*DC.STEP_FLOATS, "t0", "t1", "bar", "pdg", "event")},
                                 _Timing(np.zeros(self.u), np.zeros(self.u), np.ones(self.u)), 0, 0, 0, rows)
            key = jax.random.key(0)                   # before the hit count: its own small compile is not the tier's
            t1, hits = time.perf_counter(), _cache_hits[0]
            compiled = jax.jit(run).lower(col, tm, assets, key).compile()
            t2, hit = time.perf_counter(), _cache_hits[0] > hits
            self._programs[rows] = (m, assets, compiled)
            self.stats["compiles"] += 1
            self.stats["compile_s"] += t2 - t0
            self.stats["cache_hits"] += int(hit)
            self.stats["compile_log"].append(dict(rows=rows, prepare_s=t1 - t0, compile_s=t2 - t1, cache_hit=hit))
        return self._programs[rows]

    def _tier_state(self):
        """The tiers' capacities as a value: a group dispatched ahead is used only if no tier changed since."""
        return json.dumps(self.tiers, sort_keys=True)

    def _speculate(self, steps, timing, a, b, b0, seed):
        """pipeline: pack the group of microbunches b0.. (step rows a:b) and dispatch its program without waiting, so
        the host packs and transfers while the device runs the current group. Its output is used only if the tiers
        are unchanged when its turn comes (the serial loop's tier, capacities and key: the same outputs); a group
        that needs a tier above the top one is not dispatched ahead (tier_for would add it after this group's
        regrowths)."""
        import jax
        if b - a > max(self.tiers):
            return None
        prof = self.stats["profile"]
        state = self._tier_state()
        rows = self.tier_for(b - a)
        t0 = time.perf_counter()
        col, tm = self.group(steps, timing, a, b, b0, rows)
        prof["pack_s"] += time.perf_counter() - t0
        key = jax.random.fold_in(jax.random.key(seed), b0)
        _, assets, fn = self.program(rows)
        t0 = time.perf_counter()
        out = fn(*jax.device_put((col, tm)), assets, key)
        prof["put_s"] += time.perf_counter() - t0
        self.stats["speculated"] += 1
        return dict(b0=b0, rows=rows, col=col, tm=tm, key=key, out=out, tiers=state)

    def tier_for(self, n):
        """The smallest tier holding n step rows; above the top tier, a new tier of NEW_TIER_MARGIN x n rows with
        the step-driven buffers scaled from the top one (shared charge buffers)."""
        for rows in self.tiers:
            if rows >= n:
                return rows
        top, rows = max(self.tiers), round_rows(n * NEW_TIER_MARGIN)
        caps = {k: v for k, v in self.tiers[top].items() if k not in BLOCKS}
        for name in SCALE_ROWS:
            if name in caps:          # sipm_inputs: only with sipm_input "compact"
                caps[name] = int(math.ceil(caps[name] * rows / top))
        self.tiers = dict(sorted({**self.tiers, rows: caps}.items()))
        self.stats["new_tiers"] += 1
        return rows

    def grow(self, rows, flags, usage=None):
        """Grow a tier's flagged buffers. A per-block charge buffer that overflows grows to BLOCK_MARGIN x its
        demand (usage, the failed run's per-block demand; without it every block doubles), at most the shared
        capacity, which doubles when a block needs more; the blocks stay, so the route keeps the faster per-block
        path. With block_headroom > 1 every block of that buffer also grows to block_headroom x the largest demand
        the tier has recorded for it. The substep demand is exact; the arrival demand is a lower bound when substeps
        overflowed too (it grows again on the next run if needed)."""
        fatal = [f for f in flags if f in FATAL]
        if fatal:
            raise RuntimeError(f"fatal CRV flags {fatal}" + (" (a saturated plateau beyond the fit window: the host "
                               "refit of the full chain is not on this route)" if "crv_pulse_window" in fatal else ""))
        caps = json.loads(json.dumps(self.tiers[rows]))
        device_finder = self.finder != "host"     # the finder buffers exist only in the device finder's programs
        if device_finder and any(f in COINC_FLAGS for f in flags):
            caps.setdefault("coinc_tiers", self._coinc_tiers(caps))
        for flag in flags:    # an arrival demand that is only a lower bound grows again on the next run
            if flag in BLOCK_FLAGS and BLOCK_FLAGS[flag][0] in caps:
                _grow_blocks(caps, *BLOCK_FLAGS[flag], usage, self.block_headroom,
                             self.stats["demand"].get(rows, {}).get(BLOCK_FLAGS[flag][2]))
            elif flag in GROW:
                for name in GROW[flag]:
                    caps[name] *= 2
            elif device_finder and flag == "crv_coinc_hits":                   # an event over the widest hit row
                grow_hits(caps, usage, blocks=self.finder == "blocks")
            elif device_finder and flag == "crv_coinc_tier_events":            # more events of a tier than its rows
                grow_tier_events(caps, self.u, usage, blocks=self.finder == "blocks")
            elif device_finder and flag == "crv_coinc_combinations":
                grow_slots(caps, usage)
            else:
                raise RuntimeError(f"CRV flag {flag} has no capacity to grow")
        for flag in flags:
            self.stats["regrown_by"][flag] = self.stats["regrown_by"].get(flag, 0) + 1
        self.tiers[rows] = caps
        self._programs.pop(rows, None)
        self.stats["regrown"] += 1

    def _record_demand(self, rows, usage, flags=()):
        """Per tier, the largest demand of each charge buffer (and per block) over its groups, those that overflowed
        it included (their demand is what a refit needs). With crv_substeps flagged the arrival demand is only a
        lower bound and is left out."""
        seen = self.stats["demand"].setdefault(rows, {})
        for name, value in usage.items():
            if "crv_substeps" in flags and name.startswith("photons"):
                continue
            v = np.asarray(value).astype(np.int64)
            seen[name] = (np.maximum(np.asarray(seen[name], np.int64), v) if name in seen else v).tolist()

    # ---------------------------------------------------------------------------------------------------- response
    def group(self, steps, timing, a, b, b0, rows):
        """Device inputs of the steps [a, b) of microbunches [b0, b0 + u), padded to rows and u."""
        from mixing import device_crv as DC
        k, u = b - a, self.u
        cols = {}
        for c in (*DC.STEP_FLOATS, "t0", "t1"):          # float64 (exact for float32 pool columns): one program
            v = np.zeros(rows, np.float64)
            v[:k] = steps[c][a:b]
            cols[c] = v
        for c in ("bar", "pdg"):
            v = np.zeros(rows, np.int64)
            v[:k] = steps[c][a:b]
            cols[c] = v
        ev = np.zeros(rows, np.int64)
        ev[:k] = np.asarray(steps["event"][a:b], np.int64) - b0
        mask = np.zeros(rows, bool)
        mask[:k] = True
        nb = min(u, len(timing.mc_pbtime) - b0)
        tm = dict(mc_pbtime=np.zeros(u), reco_pbtime=np.zeros(u),
                  event_length=np.full(u, float(np.max(timing.event_length))), event_mask=np.zeros(u, bool))
        for name in ("mc_pbtime", "reco_pbtime", "event_length"):
            tm[name][:nb] = np.asarray(getattr(timing, name)[b0:b0 + nb], float)
        tm["event_mask"][:nb] = True
        return dict(columns=cols, mask=mask, event=ev), tm

    def pulses(self, steps, timing, seed):
        """Reconstructed pulses of the microbunches of timing (steps["event"]: the timing row, ascending)."""
        if self.finder != "host":
            raise RuntimeError("Route.pulses needs finder \"host\": with a device finder the programs return "
                               "clusters")
        return self._run(steps, timing, seed)

    def device_coinc(self, steps, timing, seed):
        """fastmc's coincidence table of the microbunches of timing, from the device finder (finder "device")."""
        if self.finder == "host":
            raise RuntimeError("Route.device_coinc needs a device finder (\"device\", \"windows\" or \"blocks\")")
        return coinc_from_device(self._run(steps, timing, seed), self.env[1])

    def _run(self, steps, timing, seed):
        """Each group's program output (pulses, or clusters with finder "device"), live rows, events as timing rows."""
        import jax
        ev = np.asarray(steps["event"], np.int64)
        if len(ev) and np.any(np.diff(ev) < 0):
            raise ValueError("steps must be sorted by event (fastmc.draw order)")
        if self.step_gate == "host" and len(ev):
            keep = self.gate(steps, timing)
            self.stats["steps_dropped"] += int((~keep).sum())
            steps = {c: np.asarray(v)[keep] for c, v in steps.items()}
            ev = ev[keep]
        n, u = len(timing.mc_pbtime), self.u
        prof = self.stats["profile"]
        edges = np.searchsorted(ev, np.arange(0, n + u, u))
        parts = []
        spec = None      # pipeline: the next group, packed and dispatched while this one runs
        starts = list(range(0, n, u))
        for g, b0 in enumerate(starts):
            a, b = int(edges[g]), int(edges[g + 1])
            pending = None
            if spec is not None and spec["b0"] == b0 and spec["tiers"] == self._tier_state():
                rows, col, tm, key, pending = spec["rows"], spec["col"], spec["tm"], spec["key"], spec["out"]
                self.stats["speculation_used"] += 1
            else:
                rows = self.tier_for(b - a)
                t0 = time.perf_counter()
                col, tm = self.group(steps, timing, a, b, b0, rows)
                prof["pack_s"] += time.perf_counter() - t0
                key = jax.random.fold_in(jax.random.key(seed), b0)
            spec = None
            regrows = 0
            while True:
                _, assets, fn = self.program(rows)
                t0 = time.perf_counter()
                if pending is not None:          # dispatched ahead (pipeline)
                    out, pending = pending, None
                    t1 = t0
                elif self.pipeline:
                    args = jax.device_put((col, tm))
                    t1 = time.perf_counter()
                    out = fn(*args, assets, key)
                else:
                    args = jax.block_until_ready(jax.device_put((col, tm)))
                    t1 = time.perf_counter()
                    out = fn(*args, assets, key)
                if self.pipeline and spec is None and g + 1 < len(starts):
                    spec = self._speculate(steps, timing, int(edges[g + 1]), int(edges[g + 2]), starts[g + 1], seed)
                out = jax.block_until_ready(out)
                t2 = time.perf_counter()
                p, err, use = jax.device_get(out)
                t3 = time.perf_counter()
                self.stats["device_s"] += t3 - t0
                prof["put_s"] += t1 - t0
                prof["run_s"] += t2 - t1
                prof["get_s"] += t3 - t2
                prof["runs"] += 1
                prof["put_bytes"] += sum(int(np.asarray(v).nbytes) for v in jax.tree_util.tree_leaves((col, tm)))
                prof["get_bytes"] += sum(int(np.asarray(v).nbytes) for v in jax.tree_util.tree_leaves((p, err, use)))
                bad = [k for k, v in err.items() if bool(v)]
                self._record_demand(rows, use, bad)
                if not bad:
                    break
                higher = [r for r in self.tiers if r > rows]
                row_driven = [f for f in bad if f not in COINC_FLAGS]   # finder buffers grow in place
                if higher and row_driven and not any(f in FATAL for f in bad):
                    rows = higher[0]
                    t0 = time.perf_counter()
                    col, tm = self.group(steps, timing, a, b, b0, rows)
                    prof["pack_s"] += time.perf_counter() - t0
                    self.stats["promoted"] += 1
                    for f in row_driven:      # a finder flag raised with them grows on the next tier if it repeats
                        self.stats["promoted_by"][f] = self.stats["promoted_by"].get(f, 0) + 1
                else:
                    regrows += 1
                    if regrows > MAX_REGROWS:
                        raise RouteOverflow(f"group of microbunches {b0}-{b0 + u - 1} still overflows {bad} after "
                                           f"{MAX_REGROWS} regrowths")
                    self.grow(rows, bad, use)
            self.stats["groups"] += 1
            self.stats["groups_by_tier"][rows] = self.stats["groups_by_tier"].get(rows, 0) + 1
            t0 = time.perf_counter()
            keep = np.asarray(p["mask"])
            parts.append({c: (np.asarray(v)[keep] + b0 if c == "ev" else np.asarray(v)[keep])
                          for c, v in p.items() if c != "mask"})
            prof["gather_s"] += time.perf_counter() - t0
        if not parts:
            if self.finder != "host":
                return None
            return {c: np.zeros(0, np.int64 if c in ("ev", "idx", "bar", "sipm", "seq") else float)
                    for c in PULSE_FIELDS}
        return {c: np.concatenate([q[c] for q in parts]) for c in parts[0]}

    def clusters(self, P):
        """fastmc's coincidence table of a pulse table, from the host finder (reflected-pulse flags passed where the
        finder model ignores reflected pulses, as the full chain)."""
        from crvfastsim.deadtime import fastmc as FM
        from crvfastsim.reco import coinc as CO, coinc_jax as CJ
        _, geom, counters, cond, cfg, _, _ = self.env
        if not len(P["ev"]):
            return FM.coinc_table([], geom)
        fcfg = cfg.finder if cfg.finder is not None else CO.FinderConfig()      # device_crv.prepare's finder
        o = np.lexsort((P["idx"], P["ev"]))
        P = {k: np.asarray(v)[o] for k, v in P.items()}
        refl = P["reflected"] if getattr(fcfg, "ignore_reflected_pulses", False) and "reflected" in P else None
        FM.pulse_summary(self.stats, P)
        t0 = time.perf_counter()
        out = CJ.finish(CJ.find_async(P["ev"], P["idx"], P["bar"], P["sipm"], P["time"], P["pe"], P["seq"],
                                      CO.sector_geom(geom, counters), cond.status, fcfg, with_pos=True,
                                      reflected=refl))
        self.stats["finder_s"] += time.perf_counter() - t0
        out["pulses"] = {k: P[k] for k in ("ev", "idx", "bar", "sipm", "pe")}
        return FM.coinc_table([out], geom)


def _grow_blocks(caps, blocks, shared, use, usage, headroom=1.0, seen=None):
    """caps[blocks] (one buffer per charge block) after an overflow: each block whose demand exceeds its buffer grows
    to BLOCK_MARGIN x the demand, at most the shared capacity. The shared capacity doubles only until it holds the
    largest such demand: every block is padded back to the shared width, so a larger shared buffer costs the SiPM
    stage. Without a demand that explains the overflow, every block doubles (and the shared capacity with a full
    block). headroom > 1 (with seen, the largest demand recorded per block) also grows every block to headroom x
    its recorded demand, so the next tail of another block does not cost another regrowth."""
    widths = [int(w) for w in caps[blocks]]
    demand = None if usage is None or use not in usage else [int(d) for d in np.asarray(usage[use])]
    over = [] if demand is None else [d for d, w in zip(demand, widths) if d > w]
    if over:
        target = [w if d <= w else int(math.ceil(BLOCK_MARGIN * d)) for w, d in zip(widths, demand)]
        need = max(over)
    else:
        target = [2 * w for w in widths]
        need = max(widths) + 1 if max(widths) >= caps[shared] else 0
    if headroom > 1.0 and seen is not None and len(seen) == len(target):
        target = [max(t, int(math.ceil(headroom * int(d)))) for t, d in zip(target, seen)]
    while caps[shared] < need:
        caps[shared] *= 2
    caps[blocks] = [min(t, caps[shared]) for t in target]


def coinc_from_device(C, geom):
    """fastmc.coinc_table's columns from the device finder's live clusters (None: no microbunch): bar (the first
    member's, not carried) is -1, nlayers counts the layers with member pulse PE."""
    from crvfastsim.deadtime import fastmc as FM
    if C is None or not len(C["ev"]):
        return FM.coinc_table([], geom)
    pe_layer = np.asarray(C["pe_layer"], float)
    o = np.lexsort((np.asarray(C["time"], float), np.asarray(C["ev"], np.int64)))    # by event, then time
    out = dict(ev=np.asarray(C["ev"], np.int64), stype=np.asarray(C["sectortype"], np.int64),
               time=np.asarray(C["time"], float), tstart=np.asarray(C["tstart"], float),
               tend=np.asarray(C["tend"], float), pe=np.asarray(C["pe"], float),
               nhits=np.asarray(C["nhits"], np.int64), nlayers=(pe_layer > 0).sum(1).astype(np.int64),
               pe_layer=pe_layer, pe_side=np.asarray(C["pe_side"], float),
               pos=np.stack([np.asarray(C[k], float) for k in ("x", "y", "z")], 1),
               bar=np.full(len(C["ev"]), -1, np.int64))
    return {k: v[o] for k, v in out.items()}


def respond(steps, timing, route, seed):
    """Mixed steps of a batch -> fastmc's coincidence table (events are timing rows), on the resident route."""
    if getattr(route, "surrogate", False):     # --surrogate: surrogate_jax.DeviceSurrogate
        return route.apply(steps, timing, seed=seed)
    if route.finder != "host":
        return route.device_coinc(steps, timing, seed)
    return route.clusters(route.pulses(steps, timing, seed))


# ------------------------------------------------------------------------------------------------------------ CLI
def _parser():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pools", type=Path, required=True, help="manifest JSON of dumped pool files")
    ap.add_argument("--tracks", type=Path, required=True, help="npz with t_trk: stock selected track times")
    ap.add_argument("--bunches", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=1000,
                    help="microbunches mixed and responded per batch (fastmc's draws need fastmc's --batch)")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--rc", default=DEFAULT_RC)
    ap.add_argument("--capacities", type=Path, default=None,
                    help="capacity file (default deadtime_capacities/<rc>.json)")
    ap.add_argument("--binomial", choices=("stable", "jax"), default=None,
                    help="kernel A's sampler (default: the capacity file's, stable)")
    ap.add_argument("--step-gate", choices=STEP_GATES, default="device",
                    help="where out-of-window steps are dropped: on the device (default) or on the host before the "
                         "rows are packed (fewer rows; another random stream of the same law)")
    ap.add_argument("--finder", choices=FINDERS, default="host",
                    help="coincidence finder: host (default), device (inside each tier's program; exact), windows "
                         "(device, combinations over time windows: no slot caps; exact) or blocks (windows on "
                         "hit-capped rows of exact link-blocks instead of events; exact)")
    ap.add_argument("--surrogate-train", type=Path, default=None, metavar="LIB",
                    help="also build the tabulated coincidence surrogate's library (crvfastsim.deadtime.surrogate) "
                         "from this run's exact coincidences (finder host; plain key: the context classes and "
                         "--min-group are set by python -m crvfastsim.deadtime.surrogate --train-from); applied by "
                         "that module or by --surrogate")
    ap.add_argument("--surrogate", type=Path, default=None, metavar="LIB",
                    help="respond with the tabulated coincidence surrogate's library on the device (an approximation, "
                         "opt-in; crvfastsim.deadtime.surrogate_jax) instead of device_crv and the finder")
    ap.add_argument("--surrogate-u", type=int, default=None, metavar="U",
                    help=f"with --surrogate: microbunches per device program (default {SURROGATE_U})")
    ap.add_argument("--surrogate-capacity", type=int, default=None, metavar="N",
                    help="with --surrogate: coincidence rows per program to start from (default 64 per microbunch); a "
                         "group above it grows it and runs again")
    ap.add_argument("--device-mix", action="store_true",
                    help="with --surrogate: hold the pools' step columns on the device and overlay each group there "
                         "from its donor ids (crvfastsim.deadtime.devicemix; exact: the host draws as fastmc.draw "
                         "and the device overlays the same steps in the same order)")
    ap.add_argument("--pipeline", action="store_true",
                    help="pack and dispatch the next group while the device runs the current one (the same outputs); "
                         "two groups' programs and buffers are then on the device at once, and the profile's put_s "
                         "and run_s overlap")
    ap.add_argument("--pool-mode", default="randomReplace")
    ap.add_argument("--no-thermal", action="store_true")
    ap.add_argument("--tracks-per-bunch", type=int, default=8)
    ap.add_argument("--intensity-from", type=Path, default=None,
                    help="npz with 'nprotons': resample these intensities (the reference sample's) instead of the law")
    ap.add_argument("--block-headroom", type=_headroom, default=1.0, metavar="F",
                    help="on a per-block overflow grow every block of that buffer to F x its largest recorded demand, "
                         "at most the shared buffer (fewer regrowths and compiles; default 1: only the overflowing "
                         "block grows)")
    ap.add_argument("--save-capacities", type=Path, default=None, metavar="PATH",
                    help="write the capacity file's tiers as the run left them (grown buffers; --binomial applied) to "
                         "PATH after each batch and when a batch stops on an overflow: the next run starts from "
                         "the grown buffers")
    ap.add_argument("--save-new-tiers", action="store_true",
                    help="with --save-capacities, also save the tiers the run added above the top one (they have no "
                         "per-block buffers: the old top tier's block overflows then promote instead of regrowing)")
    ap.add_argument("--compile-cache", metavar="DIR",
                    help="JAX persistent compilation cache directory (crvfastsim.compile_cache); default off")
    ap.add_argument("--save-coinc", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def _headroom(text):
    import argparse
    v = float(text)
    if not (math.isfinite(v) and v >= 1.0):
        raise argparse.ArgumentTypeError(f"a finite number >= 1, got {text!r}")
    return v


def _rounded(v):
    """A progress-line value: floats to 0.1, nested dicts too."""
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    return round(v, 1) if isinstance(v, float) else v


def _save(route, a):
    """--save-capacities: a failed write warns and the run goes on (its report does not depend on it)."""
    import sys
    try:
        route.save_capacities(a.save_capacities, a.rc, new_tiers=a.save_new_tiers)
    except OSError as err:
        print(f"warning: --save-capacities {a.save_capacities}: {err}", file=sys.stderr, flush=True)


def _json(x):
    return x.item() if isinstance(x, np.generic) else float(x)


def _surrogate_report(a, route, lib, precision, approx, law, pools, n_steps, inten, mult, timing, coinc, lad, names,
                      dmix=None):
    """--surrogate: the report (the exact route's fields where they apply, plus the surrogate's and the per-microbunch
    timing split) and the coincidence table (fastmc --save-coinc's layout, route "surrogate" as the NumPy
    surrogate writes it)."""
    from crvfastsim import compile_cache
    from crvfastsim.deadtime import fastmc as FM
    n, st = a.bunches, route.stats
    prof, compile_s = st["profile"], st["compile_s"]
    warm = timing["response"] - compile_s
    rep = dict(route="resident-surrogate", bunches=n, batch=a.batch, rc=a.rc, precision=precision.NAME,
               approximations=dataclasses.asdict(approx), seed=a.seed, compile_cache=compile_cache.describe(),
               u=route.u, surrogate=dict(lib=str(a.surrogate), lib_config=json.loads(str(lib["config"])),
                                         device_float=route.dtype.name, capacity=route.capacity,
                                         lib_bytes=route.lib_bytes),
               steps=n_steps, steps_per_bunch=n_steps / n,
               intensity_law="empirical" if law.empirical is not None else "lognormal",
               intensity_mean=float(inten.mean()), donors_per_bunch=dict(zip(FM.STREAMS, mult.mean(0).tolist())),
               pool_events={s: int(sum(p.nevents for p in v)) for s, v in pools.items()},
               timing_s=dict(timing, response_warm=warm), route_stats=st,
               s_per_bunch=dict(mix=timing["mix"] / n, pack=prof["pack_s"] / n, put=prof["put_s"] / n,
                                device=prof["run_s"] / n, get=prof["get_s"] / n, gather=prof["gather_s"] / n,
                                compile=compile_s / n, response=timing["response"] / n, response_warm=warm / n,
                                total_warm=(timing["mix"] + warm) / n,
                                **({"device_mix": prof.get("mix_s", 0.0) / n,
                                    "device_mix_put": prof.get("mix_put_s", 0.0) / n} if dmix is not None else {})),
               tiers=list(route.tiers), coinc=int(len(coinc["ev"])),
               **({"device_mix": dict(pool_bytes=dmix.bytes, pool_events=dmix.n_events, pool_steps=dmix.n_steps,
                                      donor_tiers=list(dmix.tiers),
                                      donors_per_bunch=dmix.stats["donors"] / n,
                                      stats={k: v for k, v in dmix.stats.items() if k != "compile_log"})}
                  if dmix is not None else {}),
               bunches_per_s_response=n / timing["response"] if timing["response"] else None,
               bunches_per_s_response_warm=n / warm if warm > 0 else None,
               coinc_per_bunch=FM.per_bunch_rates(coinc, n, names),
               unassigned=float(np.mean(coinc["sector"] < 0)) if len(coinc["sector"]) else 0.0,
               ladder=FM._ladder_rep(lad))
    if a.save_coinc:
        a.save_coinc.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save_coinc, n=n, route="surrogate", **coinc)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=_json))
    print(json.dumps({k: v for k, v in rep.items() if k in ("coinc", "bunches_per_s_response", "tiers")}))
    return rep


def main(argv=None):
    from crvfastsim import onspill, runconfig
    from crvfastsim.deadtime import fastmc as FM
    ap = _parser()
    a = ap.parse_args(argv)
    if a.save_new_tiers and not a.save_capacities:
        ap.error("--save-new-tiers needs --save-capacities")
    if a.surrogate:
        clash = [f for f, on in (("--surrogate-train", a.surrogate_train is not None), ("--finder", a.finder != "host"),
                                 ("--step-gate", a.step_gate != "device"), ("--pipeline", a.pipeline),
                                 ("--capacities", a.capacities is not None), ("--binomial", a.binomial is not None),
                                 ("--block-headroom", a.block_headroom != 1.0),
                                 ("--save-capacities", a.save_capacities is not None), ("--no-thermal", a.no_thermal))
                 if on]
        if clash:
            ap.error(f"--surrogate replaces device_crv and the finder: {', '.join(clash)} do not apply")
        if a.surrogate_u is not None and a.surrogate_u < 1:
            ap.error("--surrogate-u must be at least 1")
    elif a.surrogate_u is not None or a.surrogate_capacity is not None or a.device_mix:
        ap.error("--surrogate-u, --surrogate-capacity and --device-mix need --surrogate")
    from crvfastsim import compile_cache
    if a.compile_cache:
        compile_cache.enable(a.compile_cache)    # before the first JAX compile
    precision = FM._precision()
    fdt = np.dtype(precision.NAME).type
    approx = FM.Approximations(pool_mode=a.pool_mode, thermal_noise=not a.no_thermal,
                               tracks_per_bunch=a.tracks_per_bunch)
    t0 = time.perf_counter()
    pools = FM._pools_from_manifest(a.pools)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    collector = None
    if a.surrogate:
        from crvfastsim.deadtime import surrogate as SG, surrogate_jax as SJ
        rc = runconfig.get(a.rc)
        lib = SG.load(a.surrogate)
        route = SJ.DeviceSurrogate(lib, SG.Units.from_env(rc.geometry(), runconfig.REGISTRY[a.rc].counters),
                                   dtype=precision.FLOAT, u=a.surrogate_u or SURROGATE_U,
                                   capacity=a.surrogate_capacity)
    else:
        env = FM.setup(a.rc, approx)
        path = a.capacities or capacity_file(a.rc)
        file_rc, u, tiers = load_capacities(path, a.binomial)
        if file_rc != a.rc:
            raise SystemExit(f"capacity file {path} is for run configuration {file_rc!r}, not {a.rc!r}")
        route = Route(env, tiers, u, step_gate=a.step_gate, finder=a.finder, pipeline=a.pipeline,
                      block_headroom=a.block_headroom)
    if a.surrogate_train:
        if a.finder != "host":
            raise SystemExit("--surrogate-train needs --finder host (the library keeps each coincidence's first bar)")
        from crvfastsim.deadtime import surrogate as SG
        collector = SG.Collector(SG.Units.from_env(env[1], runconfig.REGISTRY[a.rc].counters),
                                 SG.SurrogateConfig(window=tuple(float(x) for x in env[4].window)))
    dmix = None
    if a.device_mix:
        from crvfastsim.deadtime import devicemix as DMX
        dmix = DMX.DevicePools(pools, dtype=route.dtype)
    t_setup = time.perf_counter() - t0
    rng = np.random.default_rng(a.seed)                 # fastmc.main's draws, in the same order
    law = FM.StockLaw(empirical=tuple(np.load(a.intensity_from)["nprotons"].astype(np.int64).tolist())
                      if a.intensity_from else None)
    timing_all = FM.event_timing(a.bunches, rng, law)
    parts, n_steps, t_mix, t_resp, cursor, inten_all, mult_all = [], 0, 0.0, 0.0, None, [], []
    for b0 in range(0, a.bunches, a.batch):
        b1 = min(b0 + a.batch, a.bunches)
        t0 = time.perf_counter()
        if dmix is not None:          # fastmc.draw's draws; the overlay runs on the device, inside the response
            inten, mult, donors, cursor = FM.draw_donors(pools, b1 - b0, rng, law, approx, cursor)
            batch = dmix.batch(b1 - b0, mult, donors)
            n_steps += batch.n_steps
        else:
            steps, inten, mult, cursor = FM.draw(pools, b1 - b0, rng, law, approx, cursor)
            n_steps += len(steps["event"])
        t_mix += time.perf_counter() - t0
        inten_all.append(inten), mult_all.append(mult)
        tm = onspill.EventTiming(timing_all.keys[:b1 - b0], timing_all.mc_pbtime[b0:b1],
                                 timing_all.reco_pbtime[b0:b1], timing_all.event_length[b0:b1], law.period)
        t0 = time.perf_counter()
        try:
            if dmix is not None:
                c = route.apply_mixed(dmix, batch, tm, seed=a.seed + b0)
            else:
                c = respond(steps, tm, route, a.seed + b0)
        except RouteOverflow:         # its regrowths are what the next run needs; any other failure (a compile, the
            if a.save_capacities:     # device memory) may come from the last regrowth itself: not saved
                _save(route, a)
            raise
        if a.save_capacities:
            _save(route, a)
        t_resp += time.perf_counter() - t0
        if collector is not None:
            collector.add(steps, tm, c)
        c["ev"] = c["ev"] + b0
        parts.append(c)
        print(json.dumps({"bunches_done": b1, "coinc": int(len(c["ev"])), "response_s": round(t_resp, 1),
                          "route": {k: _rounded(v) for k, v in route.stats.items() if k != "compile_log"}}),
              flush=True)
    counters = runconfig.REGISTRY[a.rc].counters
    coinc = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    lad, names, coinc = FM.deadtime_ladder(coinc, a.bunches, np.load(a.tracks)["t_trk"],
                                           np.random.default_rng([a.seed, 2]), counters, approx, fdt)
    inten, mult = np.concatenate(inten_all), np.concatenate(mult_all)
    if a.surrogate:
        return _surrogate_report(a, route, lib, precision, approx, law, pools, n_steps, inten, mult,
                                 dict(load=t_load, setup=t_setup, mix=t_mix, response=t_resp), coinc, lad, names,
                                 dmix)
    rep = dict(route="resident", bunches=a.bunches, batch=a.batch, rc=a.rc, precision=precision.NAME,
               approximations=dataclasses.asdict(approx), seed=a.seed,
               compile_cache=compile_cache.describe(),   # also a cache set by JAX_COMPILATION_CACHE_DIR
               capacities=str(path), u=u, step_gate=a.step_gate,
               **({"block_headroom": a.block_headroom} if a.block_headroom != 1.0 else {}),
               **({"saved_capacities": str(a.save_capacities), "saved_new_tiers": a.save_new_tiers}
                  if a.save_capacities else {}),
               **({"finder": a.finder} if a.finder != "host" else {}),
               **({"pipeline": True} if a.pipeline else {}),
               binomial=sorted({c.get("binomial", "jax") for c in route.tiers.values()}),
               steps=n_steps, steps_per_bunch=n_steps / a.bunches,
               intensity_law="empirical" if law.empirical is not None else "lognormal",
               intensity_mean=float(inten.mean()), donors_per_bunch=dict(zip(FM.STREAMS, mult.mean(0).tolist())),
               pool_events={s: int(sum(p.nevents for p in v)) for s, v in pools.items()},
               timing_s=dict(load=t_load, setup=t_setup, mix=t_mix, response=t_resp,
                             response_warm=t_resp - route.stats["compile_s"]), route_stats=route.stats,
               tiers=sorted(route.tiers), tier_capacities=route.tiers, coinc=int(len(coinc["ev"])),
               bunches_per_s_response=a.bunches / t_resp if t_resp else None,
               bunches_per_s_response_warm=(a.bunches / (t_resp - route.stats["compile_s"])
                                            if t_resp > route.stats["compile_s"] else None),
               coinc_per_bunch=FM.per_bunch_rates(coinc, a.bunches, names),
               unassigned=float(np.mean(coinc["sector"] < 0)) if len(coinc["sector"]) else 0.0,
               ladder=FM._ladder_rep(lad))
    if collector is not None:
        lib = collector.build()
        SG.save(lib, a.surrogate_train)
        rep["surrogate_train"] = dict(lib=str(a.surrogate_train), n_coinc=int(lib["n_coinc"]),
                                      unexplained=float(lib["unexplained"]), cells=int(len(lib["cell_key"])),
                                      config=json.loads(str(lib["config"])))
    if a.save_coinc:
        a.save_coinc.parent.mkdir(parents=True, exist_ok=True)
        # fastmc --save-coinc's layout; the device finder adds finder "device" (bar -1, see coinc_from_device)
        extra = {"finder": a.finder} if a.finder != "host" else {}
        np.savez_compressed(a.save_coinc, n=a.bunches, **extra, **coinc)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=_json))
    print(json.dumps({k: v for k, v in rep.items() if k in ("coinc", "bunches_per_s_response", "tiers")}))


if __name__ == "__main__":
    main()
