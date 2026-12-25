"""Premixed background pool for the resident mixer (an approximation; off unless the capacity file has a
`response.premix` block, as `capacities/run1a_mix1bb_batch256_premix.json` does).

Today every signal event of a batch draws a fresh background: an intensity, four Poisson donor counts and the donor
frames, all digitised with the event. With the premixed pool
- the setup (`build`) draws P background events per distinct signal time shift (mc_pbtime): the same sampler, donor
  cursors of their own and an RNG domain of their own, with no primary. Each pool event is digitised in full at its
  shift: the tracker with the exact resident tracker, the digital dead time left out and the TDC window widened by the
  ROC-jitter margin (as the donor-frame reuse table), the CRV with the resident CRV adapter and reco_pbtime 0. The pool
  keeps, per event: a donor descriptor (intensity, four counts, the first donor of each stream: 72 bytes), the
  per-panel unit ROC jitter draws, its tracker digis (CSR by pool event, in output order, with the dead-time clock) and
  its CRV digis and pulses (pulse times without the per-event reco_pbtime correction);
- each batch (`select`) gives every signal event a pool event of its own shift: per-shift cursors in the backend
  state, consecutive pool events in signal order. The batch overlay is then replayed from the descriptors (the same
  donor frames, so the truth join and the receipt stay valid), and
  - tracker: only the touched straws (those with a primary step, plus every read-all straw with a step) are
    digitised, over the primary and pool-donor steps on them, with the batch keys. Every other straw takes the pool
    event's digis: TDC moved by the event's ROC jitter less the pool event's (`event_jitter`), then the event's window
    and digital dead time, then merged into the tracker's output order;
  - CRV: every FEB with a channel on a counter that has a primary step is recomputed whole (all steps on its counters,
    small capacities `crv_compute`), so each FEB keeps one FEB phase; every other channel takes the pool event's digis
    and pulses (pulse times moved by the pool's reco_pbtime less the event's). Pulses are re-sorted and `idx` rebuilt.
    The recompute is skipped on the device when no FEB of the batch is touched (its rows would all be masked).
    Coincidences: `"recompute"` (default) runs the finder over the merged pulses; `"copy_if_untouched"` copies, when
    no FEB of the batch is touched, each event's pool coincidences (stored at build, absolute times moved by the
    pool's reco_pbtime less the event's) and recomputes otherwise. The finder uses time differences only, so the copy
    equals the recompute to rounding; it needs a pool built with its coincidences (pool crv_cluster_* arrays).

Fidelity cost: a background is reused about N / (shifts * P) times over N events, which inflates the
background-driven variance of sums by about that factor; touched straws and FEBs take fresh draws, so the same pool
event gives different digis there on different signal events. Validate against stock before use (mixing/
DEVICE_BACKEND.md, "Premixed background pool").

Refused: together with `tracker_reuse`; `thermal_counters` "all" (the recompute would draw dark counts everywhere);
a stream subset; P below the batch size; a signal time shift with no pool; events longer than the pool's; a saved pool
with another key (mixing.device_premix_table). P is raised to the first value coprime with every shift's signal count,
so no (signal, pool) pair repeats before P signal passes.

Overflow flags (each rejects the batch): `response/tracker/premix/{copy_rows,touched_straws}`,
`response/tracker/premix/compute/<flag>`, `response/crv/premix/crv_copy/{digis,pulses}` and
`response/crv/premix/crv_compute/<flag>` (the full CRV coincidence flags as before) and, with "copy_if_untouched",
`response/crv/premix/crv_copy/clusters` (the finder's own row count).

Census (`census`, `python3 -m mixing.device_premix census CONFIG.json OUT.npz` or bench config `premix_census`): per
signal frame the primary straws, read-all straws and touched FEBs, the demand behind `touched_straws` and
`crv_compute`, measured on the default path before sizing.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .device_reuse import _panel, _sid, dead_time_clock, jitter_table, widened, without_digital_dead_time

PREMIX_DOMAIN = 0x70726D78     # fold_in constant of the pool build's RNG domain
LEVELS = {"build_tracker": ("exact",), "readall": ("compute",), "coincidences": ("recompute", "copy_if_untouched"),
          "signal": ("compute", "library"), "truth_join": ("always", "touched")}
LIBRARY_DOMAIN = 0x7369676C   # fold_in constant of the signal library build's RNG domain
CLUSTER_TIMES = ("time", "tstart", "tend")   # cluster columns in absolute time (moved with reco_pbtime)
# CRV capacities the touched-FEB recompute may shrink (the others set static configuration: pulse_rounds, coinc_*)
CRV_COMPUTE_KEYS = ("substeps", "photons", "thermal", "ct1", "ct2", "ct3", "pixel_short", "pixel_long_streams",
                    "pixel_long_hits", "charge_clusters", "charges_per_cluster", "waveform_samples", "digis",
                    "reco_waveforms", "reco_samples")
RECEIPT_FIELDS = ("pool_shift", "pool_index", "donor_start")
RECEIPT_VERSION = 3


def _positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"premix {name} must be a positive integer")


class PremixCapacities(SimpleNamespace):
    """events_per_shift: pool events P per distinct signal time shift (raised to be coprime with the shifts' signal
    counts); copy_rows: pool tracker digis copied per batch; touched_straws: touched straws per batch; crv_copy:
    {"digis", "pulses"} pool CRV rows copied per batch; compute: tracker capacities for the touched straws;
    crv_compute: CRV capacities of the touched-FEB recompute (over the full `crv` ones; only CRV_COMPUTE_KEYS);
    event_jitter: copied TDCs take the event's ROC jitter; sizing: free text (how the sizes were made);
    signal: "compute" (default: the touched straws digitised per batch) or "library" (an approximation: each signal
    frame's primary digitised alone once at setup, its digis merged with the pool event's at the digi level, no
    per-batch tracker digitisation; library_rows: library digis copied per batch);
    truth_join: where the CRV steps' particle join (device_physics._crv_pdg) runs, "always" (default: every batch,
    before the CRV adapter) or "touched" (exact: only inside the touched-FEB recompute, its one user; the pool build
    already joined the donors' steps; the same outputs, a device conditional around the join: faster on one CPU core,
    slower on a GPU)."""
    def __init__(self, events_per_shift, copy_rows, touched_straws, crv_copy, compute, crv_compute=None,
                 build_tracker="exact", event_jitter=True, readall="compute", coincidences="recompute", streams=None,
                 sizing=None, signal="compute", library_rows=None, truth_join="always"):
        from .sampling import STREAMS
        for name, value in (("events_per_shift", events_per_shift), ("copy_rows", copy_rows),
                            ("touched_straws", touched_straws)):
            _positive(name, value)
        if not isinstance(crv_copy, dict) or set(crv_copy) != {"digis", "pulses"}:
            raise ValueError("premix crv_copy must be {\"digis\": n, \"pulses\": n}")
        for name, value in crv_copy.items():
            _positive(f"crv_copy {name}", value)
        if not isinstance(compute, dict) or not compute:
            raise ValueError("premix compute must hold the tracker capacities of the touched straws")
        crv_compute = dict(crv_compute or {})
        extra = set(crv_compute) - set(CRV_COMPUTE_KEYS)
        if extra:
            raise ValueError(f"premix crv_compute may only set {list(CRV_COMPUTE_KEYS)}; got {sorted(extra)}")
        for name, value in crv_compute.items():
            _positive(f"crv_compute {name}", value)
        for name, value in (("build_tracker", build_tracker), ("readall", readall), ("coincidences", coincidences),
                            ("signal", signal), ("truth_join", truth_join)):
            if value not in LEVELS[name]:
                raise ValueError(f"premix {name} must be one of {list(LEVELS[name])}")
        if type(event_jitter) is not bool:
            raise ValueError("premix event_jitter must be true or false")
        if streams is not None and list(streams) != list(STREAMS):
            raise ValueError(f"premix pools every stream: streams must be absent or {list(STREAMS)}")
        if sizing is not None and not isinstance(sizing, str):
            raise ValueError("premix sizing must be text")
        if signal == "library":
            _positive("library_rows", library_rows)
        elif library_rows is not None:
            raise ValueError("premix library_rows is the signal library's row capacity (signal \"library\")")
        super().__init__(events_per_shift=events_per_shift, copy_rows=copy_rows, touched_straws=touched_straws,
                         crv_copy=dict(crv_copy), compute=compute, crv_compute=crv_compute,
                         build_tracker=build_tracker, event_jitter=event_jitter, readall=readall,
                         coincidences=coincidences, sizing=sizing, signal=signal, library_rows=library_rows,
                         truth_join=truth_join)


def check_response(response, batch_events=None):
    """Refusals of the response capacity block as a whole; returns the PremixCapacities."""
    if "tracker_reuse" in response:
        raise ValueError("premix and tracker_reuse cannot be combined (the pool replaces the reuse table)")
    caps = PremixCapacities(**response["premix"])
    if response.get("crv", {}).get("thermal_counters", "all") == "all":
        raise ValueError("premix needs CRV thermal_counters \"hit\": with \"all\" the touched-FEB recompute would "
                         "draw dark counts on every counter")
    if batch_events is not None and caps.events_per_shift < batch_events:
        raise ValueError(f"premix events_per_shift {caps.events_per_shift} is below the batch size {batch_events}: "
                         "two events of one batch could take the same pool event")
    return caps


def pool_size(events_per_shift, counts, batch_events=None):
    """P: the first value from events_per_shift up that is coprime with every nonzero per-shift signal count (each
    signal event then meets P different pool events over P signal passes)."""
    from math import gcd
    counts = [int(n) for n in np.asarray(counts).ravel() if int(n) > 0]
    p = int(events_per_shift)
    if batch_events is not None and p < batch_events:
        raise ValueError(f"premix events_per_shift {p} is below the batch size {batch_events}")
    while any(gcd(p, n) > 1 for n in counts):
        p += 1
    return p


def event_shifts(mc, extra=()):
    """The distinct time shifts (signal events' plus `extra`) and each shift's signal count."""
    mc = np.asarray(mc, np.float64)
    shifts = np.unique(np.r_[mc, np.asarray(extra, np.float64)])
    counts = np.array([np.sum(mc == s) for s in shifts], np.int64)
    return shifts, counts


def shift_index(mc, shifts, tolerance=1e-6):
    """Each signal event's pool shift (index into `shifts`); refuses a shift with no pool."""
    mc, shifts = np.asarray(mc, np.float64), np.asarray(shifts, np.float64)
    near = np.argmin(np.abs(mc[:, None] - shifts[None, :]), axis=1)
    missing = np.abs(mc - shifts[near]) > tolerance
    if np.any(missing):
        raise ValueError(f"premix pool has no shift for signal mc_pbtime {np.unique(mc[missing]).tolist()} "
                         f"(pool shifts {shifts.tolist()})")
    return near.astype(np.int64)


def jitter_margin(c):
    """Widening of the pool's tracker TDC window: ten ROC-jitter sigmas (the swap moves a TDC by the difference of
    two draws) plus one TDC LSB."""
    return 10.0 * float(c.eventWindowMarkerROCJitter) + float(c.TDCLSB)


# ---------------------------------------------------------------------------------------------------------------
# setup: host parts of the pool


def tracker_part(c, out, n):
    """Host rows of events ev < n of a pool-build tracker output (dead time off, widened window), in output order
    (event, straw, analog time). dtime: the dead-time clock (device_reuse.dead_time_clock)."""
    m = np.asarray(out["mask"]) & (np.asarray(out["ev"]) < n)
    sid = np.asarray(out["sid"])[m].astype(np.int64)
    tdc = np.asarray(out["tdc"])[m]
    return {"ev": _narrow("ev", np.asarray(out["ev"])[m], np.int32), "sid": _narrow("sid", sid, np.int32),
            "tdc": _narrow("tdc", tdc, np.int32), "tot": _narrow("tot", np.asarray(out["tot"])[m], np.int16),
            "adc": _narrow("adc", np.asarray(out["adc"])[m], np.int16), "pmp": np.asarray(out["pmp"])[m],
            "t_analog": np.asarray(out["t_analog"])[m], "dtime": dead_time_clock(c, sid, tdc)}


def _narrow(name, values, dtype):
    """Integer pool columns stored at the narrowest dtype that holds them (exact: every read casts them back to the
    output dtype); a value outside the dtype is refused rather than wrapped."""
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"premix pool column {name} is {values.dtype}, not an integer")
    info = np.iinfo(dtype)
    if values.size and (values.min() < info.min or values.max() > info.max):
        raise ValueError(f"premix pool column {name} spans [{values.min()}, {values.max()}], outside {info.dtype}")
    return values.astype(dtype)


DIGI_FIELDS = ("bar", "sipm", "starttdc", "adc")
PULSE_FIELDS = ("bar", "sipm", "seq", "pe", "time")


def crv_part(tables, n):
    """Host CRV digis and pulses of events ev < n of a pool-build CRV output (reco_pbtime 0), in output order, and its
    coincidence clusters (every column; by event, each event's clusters in output order) when the output has them."""
    d, p = tables["digis"], tables["pulses"]
    dm = np.asarray(d["mask"]) & (np.asarray(d["ev"]) < n)
    pm = np.asarray(p["mask"]) & (np.asarray(p["ev"]) < n)
    digis = {name: np.asarray(d[name])[dm] for name in ("ev",) + DIGI_FIELDS}
    names = PULSE_FIELDS + (("reflected",) if "reflected" in p else ())
    pulses = {name: np.asarray(p[name])[pm] for name in ("ev",) + names}
    part = {"digis": digis, "pulses": pulses}
    if "clusters" in tables:
        c = tables["clusters"]
        cm = np.asarray(c["mask"]) & (np.asarray(c["ev"]) < n)
        order = np.argsort(np.asarray(c["ev"])[cm], kind="stable")
        part["clusters"] = {name: np.asarray(value)[cm][order] for name, value in c.items() if name != "mask"}
    return part


def _csr(ev, n):
    ev = np.asarray(ev, np.int64)
    if np.any(np.diff(ev) < 0) or (len(ev) and (ev[0] < 0 or ev[-1] >= n)):
        raise ValueError("premix pool rows must be sorted by pool event")
    return np.r_[0, np.cumsum(np.bincount(ev, minlength=n))].astype(np.int64)


def assemble(parts, *, shifts, events_per_shift, length, margin, pairs, reco_pbtime=0.0):
    """The pool (a dict of host arrays) from build parts in pool-event order. Each part: g0 (its first pool event),
    n (its events), intensity [n], counts [n, 4], start [n, 4], jitter [n, 216] (unit draws), tracker (tracker_part)
    and optionally crv (crv_part)."""
    total = len(shifts) * events_per_shift
    parts = sorted(parts, key=lambda p: p["g0"])
    if [p["g0"] for p in parts] != list(np.cumsum([0] + [p["n"] for p in parts])[:-1]) or \
            sum(p["n"] for p in parts) != total:
        raise ValueError("premix pool parts must cover every pool event once, in order")
    pool = {"shifts": np.asarray(shifts, np.float64), "events_per_shift": np.int64(events_per_shift),
            "length": np.float64(length), "margin": np.float64(margin), "pairs": np.int64(pairs),
            "reco_pbtime": np.float64(reco_pbtime)}
    for name, dtype in (("intensity", np.int64), ("counts", np.int64), ("start", np.int64), ("jitter", None)):
        pool[name] = np.concatenate([np.asarray(p[name])[:p["n"]] for p in parts])
        if dtype is not None:
            pool[name] = pool[name].astype(dtype)
    g = np.concatenate([p["tracker"]["ev"] + p["g0"] for p in parts])
    pool["trk_offsets"] = _csr(g, total)
    for name in ("sid", "tdc", "tot", "adc", "pmp", "t_analog", "dtime"):
        pool["trk_" + name] = np.concatenate([p["tracker"][name] for p in parts])
    if all("crv" in p for p in parts):
        for table, fields in (("digi", DIGI_FIELDS), ("pulse", PULSE_FIELDS)):
            section = table + "s"
            g = np.concatenate([p["crv"][section]["ev"] + p["g0"] for p in parts])
            pool[f"crv_{table}_offsets"] = _csr(g, total)
            names = fields + (("reflected",) if table == "pulse" and "reflected" in parts[0]["crv"][section] else ())
            for name in names:
                pool[f"crv_{table}_{name}"] = np.concatenate([p["crv"][section][name] for p in parts])
    if all("clusters" in p.get("crv", {}) for p in parts):
        g = np.concatenate([p["crv"]["clusters"]["ev"] + p["g0"] for p in parts])
        pool["crv_cluster_offsets"] = _csr(g, total)
        for name in parts[0]["crv"]["clusters"]:
            if name != "ev":
                pool["crv_cluster_" + name] = np.concatenate([p["crv"]["clusters"][name] for p in parts])
    return pool


def build(c, crv, capacity, data, law, layout, seed, *, shifts, counts, length, log=None):
    """Draw and digitise the pool: P background events per shift (P from pool_size), no primary, in batches of the
    layout's size. c: tracker conditions; crv: the prepared CRV adapter (device_crv.prepare); capacity: the response
    block; data, law: pack_source output (host); seed: the pool seed. Returns the pool dict (assemble)."""
    import time
    import jax
    import jax.numpy as jnp
    from . import device_tracker
    from .device_physics import _crv_pdg
    from .device_source import sample_overlay
    from .sampling import STREAMS
    caps = check_response(capacity, layout.batch_events)
    B = layout.batch_events
    P = pool_size(caps.events_per_shift, counts, B)
    margin = jitter_margin(c)
    tracker = device_tracker.prepare(without_digital_dead_time(widened(c, margin)), capacity["tracker"], B)
    pools = jax.device_put(data)
    assets = jax.device_put({"tracker": tracker.assets, "crv": crv.assets})
    names = ("mask", "ev", "sid", "tdc", "tot", "adc", "pmp", "t_analog")

    def step(pools, state, assets, key, shift):
        ks, kt, kc = jax.random.split(key, 3)
        mixed, receipt, next_state, errors = sample_overlay(pools, state, ks, jnp.uint64(0), jnp.int64(B),
                                                            layout=layout, law=law, primary=False, defer=("gen",))
        times = {"mc_pbtime": jnp.full(B, shift, jnp.float64), "reco_pbtime": jnp.zeros(B, jnp.float64),
                 "event_length": jnp.full(B, float(length) + margin, jnp.float64), "event_mask": jnp.ones(B, bool)}
        trk = mixed["collections"]["tracker"]
        detector, reference_error = _crv_pdg(mixed["collections"])
        td, te, _ = tracker.apply_with_usage(trk, times, assets["tracker"], kt)
        cd, ce, _ = crv.apply_with_usage(detector, times, assets["crv"], kc)
        counts = receipt["multiplicities"]
        initial = jnp.stack([receipt["selections"][name]["initial_cursor"] for name in STREAMS])
        start = (initial[None, :] + jnp.cumsum(counts, axis=0) - counts) % pools["sizes"][None, 1:]
        errors = {**errors, "truth_pdg": reference_error,
                  "primary_rows": jnp.any(trk["mask"] & (trk["occurrence"] < 0)),
                  **{"tracker/" + k: v for k, v in te.items()}, **{"crv/" + k: v for k, v in ce.items()}}
        out = {"tracker": {name: td[name] for name in names},
               "crv": {"digis": cd["digis"], "pulses": cd["pulses"], "clusters": cd["clusters"]},
               "jitter": jitter_table(kt, B),
               "intensity": receipt["intensity"], "counts": counts, "start": start, "errors": errors}
        return out, next_state

    fn = jax.jit(step)
    state = jax.device_put({"first": np.array(True), "cursors": np.zeros(4, np.int64)})
    base = jax.random.fold_in(jax.random.PRNGKey(int(seed)), PREMIX_DOMAIN)
    parts, t0 = [], time.perf_counter()
    for s, shift in enumerate(np.asarray(shifts, np.float64)):
        for k, b0 in enumerate(range(0, P, B)):
            key = jax.random.fold_in(jax.random.fold_in(base, s), k)
            out, state = fn(pools, state, assets, key, jnp.float64(shift))
            host = jax.device_get(out)
            bad = [name for name, flag in host["errors"].items() if np.any(flag)]
            if bad:
                raise RuntimeError(f"premix pool build shift {s} batch {k}: capacity or input errors {bad}")
            n = min(B, P - b0)
            parts.append({"g0": s * P + b0, "n": n, "intensity": host["intensity"], "counts": host["counts"],
                          "start": host["start"], "jitter": np.asarray(host["jitter"])[:n],
                          "tracker": tracker_part(c, host["tracker"], n), "crv": crv_part(host["crv"], n)})
    pool = assemble(parts, shifts=shifts, events_per_shift=P, length=length, margin=margin,
                    pairs=tracker.capacities.pairs_per_straw)
    if log is not None:
        log(f"premix pool: {len(shifts)} shifts x {P} events, {len(pool['trk_sid'])} tracker digis, "
            f"{len(pool['crv_digi_bar'])} CRV digis, {time.perf_counter() - t0:.1f} s")
    return pool


def build_library(c, capacity, data, law, layout, timing, seed, *, log=None):
    """Signal library (signal "library"): every signal frame's primary alone, digitised once with the exact resident
    tracker as the pool is (digital dead time off, window widened by the ROC-jitter margin), at the frame's own
    mc_pbtime and event length, with its unit ROC jitter draws. Returns pool-shaped tracker arrays keyed by signal
    frame: trk_offsets [frames + 1], trk_<field> rows, jitter [frames, 216]."""
    import time
    import jax
    import jax.numpy as jnp
    from . import device_tracker
    from .device_source import sample_overlay
    B = layout.batch_events
    margin = jitter_margin(c)
    tracker = device_tracker.prepare(without_digital_dead_time(widened(c, margin)), capacity["tracker"], B)
    pools = jax.device_put(data)
    tassets = jax.device_put(tracker.assets)
    frames = int(np.asarray(data["sizes"])[0])
    times = {name: jnp.asarray(np.asarray(timing[name], np.float64)) for name in ("mc_pbtime", "event_length")}
    none = {"intensity": jnp.zeros(B, jnp.int64), "counts": jnp.zeros((B, 4), jnp.int64),
            "start": jnp.zeros((B, 4), jnp.int64)}
    names = ("mask", "ev", "sid", "tdc", "tot", "adc", "pmp", "t_analog")

    def step(pools, tassets, key, ordinal):
        ks, kt = jax.random.split(key)
        state = {"first": jnp.array(True), "cursors": jnp.zeros(4, jnp.int64)}
        mixed, _, _, errors = sample_overlay(pools, state, ks, ordinal, jnp.int64(B), layout=layout, law=law,
                                             given=none, defer=("gen", "particles", "crv"))   # tracker rows only
        idx = mixed["signal_indices"]
        t = {"mc_pbtime": times["mc_pbtime"][idx], "event_length": times["event_length"][idx] + margin,
             "reco_pbtime": jnp.zeros(B, jnp.float64), "event_mask": jnp.ones(B, bool)}
        td, te, _ = tracker.apply_with_usage(mixed["collections"]["tracker"], t, tassets, kt)
        errors = {**errors, **{"tracker/" + k: v for k, v in te.items()}}
        return {"tracker": {name: td[name] for name in names}, "jitter": jitter_table(kt, B), "errors": errors}

    fn = jax.jit(step)
    base = jax.random.fold_in(jax.random.PRNGKey(int(seed)), LIBRARY_DOMAIN)
    parts, t0 = [], time.perf_counter()
    for k, f0 in enumerate(range(0, frames, B)):
        out = jax.device_get(fn(pools, tassets, jax.random.fold_in(base, k), jnp.uint64(f0)))
        bad = [name for name, flag in out["errors"].items() if np.any(flag)]
        if bad:
            raise RuntimeError(f"signal library batch {k}: capacity or input errors {bad}")
        n = min(B, frames - f0)
        parts.append({"g0": f0, "n": n, "jitter": np.asarray(out["jitter"])[:n],
                      "tracker": tracker_part(c, out["tracker"], n)})
    g = np.concatenate([p["tracker"]["ev"] + p["g0"] for p in parts])
    library = {"trk_offsets": _csr(g, frames), "jitter": np.concatenate([p["jitter"] for p in parts])}
    for name in ("sid", "tdc", "tot", "adc", "pmp", "t_analog", "dtime"):
        library["trk_" + name] = np.concatenate([p["tracker"][name] for p in parts])
    if log is not None:
        log(f"signal library: {frames} frames, {len(library['trk_sid'])} tracker digis, "
            f"{time.perf_counter() - t0:.1f} s")
    return library


# ---------------------------------------------------------------------------------------------------------------
# per batch


def _padded(arrays):
    """Host arrays with one zero row appended (a safe gather target for masked lanes and empty pools)."""
    out = {}
    for name, a in arrays.items():
        a = np.asarray(a)
        out[name] = np.concatenate([a, np.zeros((1,) + a.shape[1:], a.dtype)])
    return out


def _range_gather(offsets, g, event_mask, capacity, dummy):
    """Rows of pool events g [b] (CSR offsets), one batch event after the other, into `capacity` lanes: owner (batch
    event), source row (dummy where masked), valid lanes and the demand."""
    import jax.numpy as jnp
    b = g.shape[0]
    lengths = jnp.where(event_mask, offsets[g + 1] - offsets[g], 0)
    ends = jnp.cumsum(lengths)
    total = ends[-1]
    row = jnp.arange(capacity, dtype=jnp.int64)
    owner = jnp.minimum(jnp.searchsorted(ends, row, side="right", method="scan_unrolled"), b - 1)
    valid = row < total
    src = jnp.where(valid, offsets[g[owner]] + row - (ends[owner] - lengths[owner]), dummy)
    return owner, src, valid, total


def _runs(new):
    """Row of each run's first entry and the rank inside the run (device_crv's grouping, restated)."""
    import jax.numpy as jnp
    from jax import lax
    row = jnp.arange(new.size)
    head = lax.cummax(jnp.where(new, row, 0), axis=0)
    return head, row - head


def _prefixed(prefix, values):
    return {prefix + name: value for name, value in values.items()}


def _when(pred, fn):
    """fn(None) when pred, else zeros of its output's shapes and dtypes (masks False, flags False, usage 0), without
    running it (a device conditional)."""
    import jax
    import jax.numpy as jnp
    shape = jax.eval_shape(fn, None)
    return jax.lax.cond(pred, fn, lambda _: jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shape), None)


def prepare_tracker(c, caps, batch_events, pool, library=None):
    """Per-batch tracker adapter (apply_with_usage signature) around a resident tracker for the touched straws
    (capacities `compute`) and the pool's tracker digis. The collection carries `occurrence` (-1: primary) and
    `premix` (the batch events' global pool events); with signal "library", `signal` (the signal frames) and the
    library (build_library) in place of the per-batch digitisation (_library_tracker)."""
    import jax.numpy as jnp
    from . import device_tracker
    caps = caps if isinstance(caps, PremixCapacities) else PremixCapacities(**caps)
    if caps.signal == "library":
        if library is None:
            raise ValueError("premix signal \"library\" needs the signal library (build_library)")
        return _library_tracker(c, caps, batch_events, pool, library)
    compute = device_tracker.prepare(c, caps.compute, batch_events)
    T, C = caps.touched_straws, caps.copy_rows
    pairs = int(pool["pairs"])
    sentinel = np.iinfo(np.int64).max
    npool = len(pool["intensity"])
    rows = len(pool["trk_sid"])
    stored = _padded({name: pool["trk_" + name] for name in ("sid", "tdc", "tot", "adc", "pmp", "t_analog", "dtime")})
    stored["adc"] = stored["adc"].astype(np.int16)
    stored["offsets"] = np.asarray(pool["trk_offsets"], np.int64)
    stored["jitter"] = np.asarray(pool["jitter"])
    assets = {"compute": compute.assets, "pool": stored, "all_planes": np.asarray(c.allPlanes, np.int64)}
    start_tdc, end_tdc = int(c.digitizationStartTDC), int(c.digitizationEndTDC)

    def apply(collection, timing, assets, key):
        st, mask, ev = collection["columns"], collection["mask"], collection["event"].astype(jnp.int64)
        occ = collection["occurrence"]
        g = jnp.clip(collection["premix"].astype(jnp.int64), 0, npool - 1)
        emask = timing["event_mask"]
        sid = _sid(st)
        straw = jnp.where(mask, ev * 65536 + sid, -1)
        readall_step = ((sid & 127) >= c.allStraw) & jnp.isin(sid >> 10, assets["all_planes"])
        # touched straw: a primary step or a read-all straw (code 0 sorts first in the straw's run)
        code = jnp.where((occ >= 0) & ~readall_step, 1, 0)
        k = jnp.where(mask, (straw << 1) | code, sentinel)
        order = jnp.argsort(k)
        ks = k[order]
        live = ks != sentinel
        straw_s, code_s = ks >> 1, ks & 1
        lo, _ = _runs(jnp.concatenate([jnp.array([True]), straw_s[1:] != straw_s[:-1]]))   # first row of the straw
        touched_s = live & (code_s[lo] == 0)
        touched_step = jnp.zeros_like(mask).at[order].set(touched_s)
        out, errors, usage = compute.apply_with_usage({**collection, "mask": mask & touched_step}, timing,
                                                      assets["compute"], key)
        head = touched_s & (jnp.arange(ks.size) == lo)
        ntouched = head.sum()
        pos = jnp.nonzero(head, size=T, fill_value=0)[0]
        tkeys = jnp.where(jnp.arange(T) < ntouched, straw_s[pos], sentinel)       # sorted
        # copy: the pool events' digis, except those on touched straws
        S = assets["pool"]
        owner, src, valid, total = _range_gather(S["offsets"], g, emask, C, rows)
        csid = S["sid"][src].astype(jnp.int64)
        cstraw = owner * 65536 + csid
        at = jnp.clip(jnp.searchsorted(tkeys, cstraw, method="scan_unrolled"), 0, T - 1)
        valid = valid & (tkeys[at] != cstraw)
        moved = jnp.zeros(C, jnp.float64)
        if caps.event_jitter:   # the event's ROC jitter of the panel in place of the pool event's
            panel = _panel(csid)
            moved = (jitter_table(key, batch_events)[owner, panel].astype(jnp.float64)
                     - S["jitter"][g[owner], panel].astype(jnp.float64)) * c.eventWindowMarkerROCJitter
        tdc = S["tdc"][src].astype(jnp.int64) + jnp.round(moved / c.TDCLSB).astype(jnp.int64)[:, None]
        tdc = jnp.clip(tdc, 0, c.maxTDC)
        readall = ((csid & 127) >= c.allStraw) & jnp.isin(csid >> 10, assets["all_planes"])
        ewend = jnp.clip(jnp.floor(timing["event_length"][owner] / c.TDCLSB), 0, c.maxTDC).astype(jnp.int64)
        upper = end_tdc if c.onspill else ewend[:, None]
        ok_norm = jnp.all((tdc > start_tdc) & (tdc < upper), 1)
        ok_all = jnp.all((tdc > 0) & (tdc < ewend[:, None]), 1)
        inwin = valid & jnp.where(readall, ok_all, ok_norm) & emask[owner]
        # the digital dead time, straw by straw in time order (pool rows: straw, then analog time), as device_reuse
        row = jnp.arange(C)
        new = valid & ((row == 0) | (owner != jnp.roll(owner, 1)) | (csid != jnp.roll(csid, 1))
                       | ~jnp.roll(valid, 1))
        first, rank = _runs(new)
        clock = S["dtime"][src].astype(jnp.float64) + moved
        ready = jnp.full(C, -9e9)
        keep = jnp.zeros(C, bool)
        for i in range(pairs):
            k_i = (rank == i) & inwin & (clock >= ready[first])
            ready = ready.at[jnp.where(k_i, first, C)].set(clock + c.deadTimeDigital, mode="drop")
            keep = keep | k_i
        copied = {"adc": S["adc"][src].astype(out["adc"].dtype), "tdc": tdc.astype(out["tdc"].dtype),
                  "tot": S["tot"][src].astype(out["tot"].dtype), "pmp": S["pmp"][src].astype(out["pmp"].dtype),
                  "t_analog": S["t_analog"][src].astype(out["t_analog"].dtype), "mask": keep,
                  "ev": owner.astype(out["ev"].dtype), "sid": csid.astype(out["sid"].dtype)}
        names = [name for name in copied if name in out]
        merged = {name: jnp.concatenate([out[name], copied[name]]) for name in names}
        o = compute.output_order(merged["t_analog"][:, 0], merged["sid"],
                                 jnp.where(merged["mask"], merged["ev"], sentinel))
        merged = {name: value[o] for name, value in merged.items()}
        errors = {**_prefixed("premix/compute/", errors), "premix/touched_straws": ntouched > T,
                  "premix/copy_rows": total > C}
        usage = {**_prefixed("premix/compute/", usage), "premix/touched_straws": ntouched, "premix/copy_rows": total}
        return merged, errors, usage

    def apply_plain(collection, timing, assets, key):
        output, errors, _ = apply(collection, timing, assets, key)
        return output, errors

    return SimpleNamespace(assets=assets, apply=apply_plain, apply_with_usage=apply, capacities=caps,
                           compute=compute, metadata={**compute.metadata, "approximation": "premixed background pool"})


def _library_tracker(c, caps, batch_events, pool, library):
    """signal "library": no per-batch digitisation. Each event takes its pool event's digis and its signal frame's
    library digis (both with the event's ROC jitter in place of their own, `event_jitter`), then the event's window
    and the digital dead time straw by straw in time order over the union, merged into the tracker's output order.
    A straw with both primary and background digis gets the earlier digi's dead time, not their summed waveforms."""
    import jax
    import jax.numpy as jnp
    from . import device_tracker
    compute = device_tracker.prepare(c, caps.compute, batch_events)    # output order and dtypes only
    C, CL = caps.copy_rows, caps.library_rows
    pairs = int(pool["pairs"])
    sentinel = np.iinfo(np.int64).max
    fields = ("sid", "tdc", "tot", "adc", "pmp", "t_analog", "dtime")

    def stored(source):
        out = _padded({name: source["trk_" + name] for name in fields})
        out["adc"] = out["adc"].astype(np.int16)
        out["offsets"] = np.asarray(source["trk_offsets"], np.int64)
        out["jitter"] = np.asarray(source["jitter"])
        return out
    npool, nframes = len(pool["intensity"]), len(library["trk_offsets"]) - 1
    rows = (len(pool["trk_sid"]), len(library["trk_sid"]))
    assets = {"pool": stored(pool), "library": stored(library), "all_planes": np.asarray(c.allPlanes, np.int64)}
    start_tdc, end_tdc = int(c.digitizationStartTDC), int(c.digitizationEndTDC)

    def apply(collection, timing, assets, key):
        emask = timing["event_mask"]
        g = jnp.clip(collection["premix"].astype(jnp.int64), 0, npool - 1)
        sg = jnp.clip(collection["signal"].astype(jnp.int64), 0, nframes - 1)
        jt = jitter_table(key, batch_events) if caps.event_jitter else None

        def gather(S, index, capacity, nrows):
            owner, src, valid, total = _range_gather(S["offsets"], index, emask, capacity, nrows)
            sid = S["sid"][src].astype(jnp.int64)
            moved = jnp.zeros(capacity, jnp.float64)
            if caps.event_jitter:
                panel = _panel(sid)
                moved = (jt[owner, panel].astype(jnp.float64)
                         - S["jitter"][index[owner], panel].astype(jnp.float64)) * c.eventWindowMarkerROCJitter
            tdc = jnp.clip(S["tdc"][src].astype(jnp.int64) + jnp.round(moved / c.TDCLSB).astype(jnp.int64)[:, None],
                           0, c.maxTDC)
            return {"owner": owner, "sid": sid, "tdc": tdc, "tot": S["tot"][src], "adc": S["adc"][src],
                    "pmp": S["pmp"][src], "t_analog": S["t_analog"][src].astype(jnp.float64),
                    "clock": S["dtime"][src].astype(jnp.float64) + moved, "valid": valid}, total
        a, total = gather(assets["pool"], g, C, rows[0])
        b, ltotal = gather(assets["library"], sg, CL, rows[1])
        u = {name: jnp.concatenate([a[name], b[name].astype(a[name].dtype)]) for name in a}
        N = C + CL
        order = jnp.lexsort((u["clock"], u["sid"], u["owner"], ~u["valid"]))
        u = {name: value[order] for name, value in u.items()}
        owner, sid, tdc, valid, clock = u["owner"], u["sid"], u["tdc"], u["valid"], u["clock"]
        readall = ((sid & 127) >= c.allStraw) & jnp.isin(sid >> 10, assets["all_planes"])
        ewend = jnp.clip(jnp.floor(timing["event_length"][owner] / c.TDCLSB), 0, c.maxTDC).astype(jnp.int64)
        upper = end_tdc if c.onspill else ewend[:, None]
        ok_norm = jnp.all((tdc > start_tdc) & (tdc < upper), 1)
        ok_all = jnp.all((tdc > 0) & (tdc < ewend[:, None]), 1)
        inwin = valid & jnp.where(readall, ok_all, ok_norm) & emask[owner]
        row = jnp.arange(N)
        new = valid & ((row == 0) | (owner != jnp.roll(owner, 1)) | (sid != jnp.roll(sid, 1)) | ~jnp.roll(valid, 1))
        first, rank = _runs(new)
        ready = jnp.full(N, -9e9)
        keep = jnp.zeros(N, bool)
        for i in range(2 * pairs):     # a straw holds up to `pairs` digis from each source
            k_i = (rank == i) & inwin & (clock >= ready[first])
            ready = ready.at[jnp.where(k_i, first, N)].set(clock + c.deadTimeDigital, mode="drop")
            keep = keep | k_i
        from .device_source import materialize     # the tracker rows are deferred (`defer`): shapes only here
        spec = jax.eval_shape(lambda a: compute.apply_with_usage(materialize(collection), timing, a, key)[0],
                              assets_compute)
        merged = {"adc": u["adc"], "tdc": tdc, "tot": u["tot"], "pmp": u["pmp"], "t_analog": u["t_analog"],
                  "mask": keep, "ev": owner, "sid": sid}
        merged = {name: value.astype(spec[name].dtype) for name, value in merged.items() if name in spec}
        o = compute.output_order(merged["t_analog"][:, 0], merged["sid"],
                                 jnp.where(merged["mask"], merged["ev"], sentinel))
        merged = {name: value[o] for name, value in merged.items()}
        errors = {"premix/copy_rows": total > C, "premix/library_rows": ltotal > CL}
        usage = {"premix/copy_rows": total, "premix/library_rows": ltotal}
        return merged, errors, usage

    assets_compute = compute.assets

    def apply_plain(collection, timing, assets, key):
        output, errors, _ = apply(collection, timing, assets, key)
        return output, errors

    return SimpleNamespace(assets=assets, apply=apply_plain, apply_with_usage=apply, capacities=caps,
                           compute=compute, metadata={**compute.metadata,
                                                      "approximation": "premixed background pool, signal library"})


def _small_adapter(crv, caps):
    """The CRV adapter of the touched-FEB recompute: the full adapter's assets and configuration with the
    crv_compute capacities (per-block buffers dropped: they are sized against the full buffers)."""
    return replace(crv, capacities={**dict(crv.capacities), **caps.crv_compute}, photon_blocks=(), substep_blocks=())


def prepare_crv(crv, caps, batch_events, pool):
    """Per-batch CRV adapter (apply_with_usage signature): touched FEBs recomputed with small capacities, the rest of
    the pool event's digis and pulses copied, coincidences recomputed with the full adapter. The collection carries
    `occurrence` (-1: primary) and `premix`. With truth_join "touched" (`joins_truth`) it carries the batch's
    `particles` instead of the joined `pdg` column: the join runs inside the recompute and its flag is returned as
    errors["truth_pdg"] (False in a batch with no touched FEB, where nothing reads the PDG: the donors' steps were
    joined at the pool build). model() keeps "touched" only for pools whose particle PDGs all pass the join's check
    (invalid_pdg_rows), so the truth_pdg flag is "always"'s in every batch."""
    import jax
    import jax.numpy as jnp
    from .device_physics import _crv_pdg
    caps = caps if isinstance(caps, PremixCapacities) else PremixCapacities(**caps)
    late_join = caps.truth_join == "touched"
    small = _small_adapter(crv, caps)
    CD, CP = caps.crv_copy["digis"], caps.crv_copy["pulses"]
    nbars, nfeb = crv.nbars, crv.nfeb
    npool = len(pool["intensity"])
    reflected = "crv_pulse_reflected" in pool
    if reflected != bool(getattr(crv.fcfg, "ignore_reflected_pulses", False)):
        raise ValueError("premix pool and CRV finder disagree on the reflected-pulse column (rebuild the pool)")
    digis = _padded({name: pool["crv_digi_" + name] for name in DIGI_FIELDS})
    pulses = _padded({name: pool["crv_pulse_" + name] for name in PULSE_FIELDS + (("reflected",) if reflected else ())})
    ndigis, npulses = len(pool["crv_digi_bar"]), len(pool["crv_pulse_bar"])
    assets = {"crv": crv.assets, "pool": {"digis": digis, "pulses": pulses,
                                          "digi_offsets": np.asarray(pool["crv_digi_offsets"], np.int64),
                                          "pulse_offsets": np.asarray(pool["crv_pulse_offsets"], np.int64),
                                          "reco_pbtime": np.float64(pool["reco_pbtime"])}}
    copy_clusters = caps.coincidences == "copy_if_untouched"
    if copy_clusters:
        if "crv_cluster_offsets" not in pool:
            raise ValueError("premix coincidences \"copy_if_untouched\" needs a pool with its coincidences "
                             "(rebuild the pool)")
        stored = [name[len("crv_cluster_"):] for name in pool
                  if name.startswith("crv_cluster_") and name != "crv_cluster_offsets"]
        assets["pool"]["clusters"] = _padded({name: pool["crv_cluster_" + name] for name in stored})
        assets["pool"]["cluster_offsets"] = np.asarray(pool["crv_cluster_offsets"], np.int64)
        nclusters = int(pool["crv_cluster_offsets"][-1])

    def apply(collection, timing, assets, key):
        if late_join:
            particles = collection["particles"]
            collection = {name: value for name, value in collection.items() if name != "particles"}
        A, S = assets["crv"], assets["pool"]
        b = timing["event_mask"].shape[0]
        emask = timing["event_mask"]
        mask, occ = collection["mask"], collection["occurrence"]
        ev = jnp.clip(collection["event"], 0, b - 1).astype(jnp.int64)
        g = jnp.clip(collection["premix"].astype(jnp.int64), 0, npool - 1)
        bar = jnp.clip(collection["columns"]["bar"], 0, nbars - 1).astype(jnp.int64)
        feb = A["feb_index"].reshape(-1)
        bar_feb = feb[(bar[:, None] * 4 + jnp.arange(4)[None, :])]                      # [rows, 4]
        primary = mask & (occ < 0)
        touched = jnp.zeros((b, nfeb), bool).at[jnp.where(primary, ev, b)[:, None], bar_feb].set(True, mode="drop")
        on_touched = touched[ev[:, None], bar_feb].any(1)
        any_touched = jnp.any(touched)
        kq, kd = jax.random.split(key)

        def recompute(_):   # the touched FEBs' digis and pulses (no row when no FEB is touched: skipped then)
            steps, truth_error = collection, jnp.array(False)
            if late_join:
                steps, truth_error = _crv_pdg({"particles": particles, "crv": collection})
            q, eq = small.charges({**steps, "mask": mask & on_touched}, timing, A, kq, report=True)
            uq = q.pop("usage")
            d, ed = small.digis(q, timing, A, kd, report=True)
            ud = d.pop("usage")
            p, ep = small.pulses(d, timing, A, report=True)
            up = p.pop("usage")
            return d, p, {**eq, **ed, **ep}, {**uq, **ud, **up}, truth_error
        d, p, e_small, u_small, truth_error = _when(any_touched, recompute)

        def touched_channel(event, bars, sipm):
            channel = jnp.clip(bars.astype(jnp.int64) * 4 + sipm.astype(jnp.int64), 0, feb.shape[0] - 1)
            return touched[jnp.clip(event, 0, b - 1), feb[channel]]
        # computed rows only on touched-FEB channels; pool rows only elsewhere
        d = {**d, "mask": d["mask"] & touched_channel(d["ev"], d["bar"], d["sipm"])}
        p = {**p, "mask": p["mask"] & touched_channel(p["ev"], p["bar"], p["sipm"])}
        downer, dsrc, dvalid, dtotal = _range_gather(S["digi_offsets"], g, emask, CD, ndigis)
        cd = {name: S["digis"][name][dsrc] for name in DIGI_FIELDS}
        cd["mask"] = dvalid & ~touched_channel(downer, cd["bar"], cd["sipm"])
        cd["ev"] = downer
        powner, psrc, pvalid, ptotal = _range_gather(S["pulse_offsets"], g, emask, CP, npulses)
        cp = {name: S["pulses"][name][psrc] for name in S["pulses"]}
        cp["time"] = cp["time"] + (S["reco_pbtime"] - timing["reco_pbtime"][powner])
        cp["mask"] = pvalid & ~touched_channel(powner, cp["bar"], cp["sipm"])
        cp["ev"] = powner
        names = ("mask", "ev") + DIGI_FIELDS
        md = {name: jnp.concatenate([d[name], cd[name].astype(d[name].dtype)]) for name in names}
        order = jnp.lexsort((md["starttdc"], md["sipm"], md["bar"], md["ev"], ~md["mask"]))
        md = {name: value[order] for name, value in md.items()}
        # pulses: (event, channel), each channel from one source in that source's order (the exact pulse order:
        # reco waveforms follow the digis' (bar, SiPM, start) order, then the fit rounds)
        names = [name for name in p if name != "idx"]
        mp = {name: jnp.concatenate([p[name], cp[name].astype(p[name].dtype)]) for name in names}
        size = mp["mask"].size
        order = jnp.lexsort((jnp.arange(size), mp["bar"] * 4 + mp["sipm"], mp["ev"], ~mp["mask"]))
        mp = {name: value[order] for name, value in mp.items()}
        new_event = mp["mask"] & jnp.concatenate([jnp.array([True]), mp["ev"][1:] != mp["ev"][:-1]])
        _, mp["idx"] = _runs(new_event)

        def find(_):
            clusters, ec = crv.clusters(mp, timing, A, report=True)
            uc = clusters.pop("usage")
            if copy_clusters:
                ec = {**ec, "premix/crv_copy/clusters": jnp.array(False)}
                uc = {**uc, "premix/crv_copy/clusters": jnp.int64(0)}
            return clusters, ec, uc

        def copy(_):
            """No touched FEB in the batch: every event's coincidences are its pool event's (the finder only uses
            time differences), with the absolute times moved by the pool's reco_pbtime less the event's, in the
            finder's row order (sector type, event, rank)."""
            shape = jax.eval_shape(find, None)
            N = shape[0]["mask"].shape[0]
            owner, src, valid, total = _range_gather(S["cluster_offsets"], g, emask, N, nclusters)
            out = {"mask": valid, "ev": owner.astype(shape[0]["ev"].dtype)}
            for name, spec in shape[0].items():
                if name in out:
                    continue
                if name not in S["clusters"]:
                    raise ValueError(f"premix pool coincidences lack the column {name} (rebuild the pool)")
                value = S["clusters"][name][src]
                if name in CLUSTER_TIMES:
                    value = value + (S["reco_pbtime"] - timing["reco_pbtime"][owner])
                out[name] = value.astype(spec.dtype).reshape(spec.shape)
            order = jnp.lexsort((jnp.arange(N), out["ev"], out["sectortype"], ~out["mask"]))
            out = {name: value[order] for name, value in out.items()}
            ec = {name: jnp.zeros(spec.shape, spec.dtype) for name, spec in shape[1].items()}
            uc = {name: jnp.zeros(spec.shape, spec.dtype) for name, spec in shape[2].items()}
            ec["premix/crv_copy/clusters"], uc["premix/crv_copy/clusters"] = total > N, total
            return out, ec, uc
        if copy_clusters:
            clusters, ec, uc = jax.lax.cond(any_touched, find, copy, None)
        else:
            clusters, ec, uc = find(None)
        errors = {**_prefixed("premix/crv_compute/", e_small), **ec,
                  "premix/crv_copy/digis": dtotal > CD, "premix/crv_copy/pulses": ptotal > CP}
        usage = {**_prefixed("premix/crv_compute/", u_small), **uc,
                 "premix/crv_copy/digis": dtotal, "premix/crv_copy/pulses": ptotal}
        tables = {"digis": md, "pulses": mp, "clusters": clusters}
        nonfinite = jnp.array(False)
        for table in tables.values():
            for name, value in table.items():
                if value.dtype.kind == "f":
                    finite = jnp.isfinite(value).reshape(value.shape[0], -1).all(axis=1)
                    nonfinite |= jnp.any(table["mask"] & ~finite)
        errors["crv_nonfinite"] = nonfinite
        rejected = jnp.any(jnp.stack(list(errors.values())))
        tables = {name: {**table, "mask": table["mask"] & ~rejected} for name, table in tables.items()}
        if late_join:   # device_physics.combine moves it back to the batch's own truth_pdg flag
            errors["truth_pdg"] = truth_error
        return tables, errors, usage

    def apply_plain(collection, timing, assets, key):
        tables, errors, _ = apply(collection, timing, assets, key)
        return tables, errors

    return SimpleNamespace(assets=assets, apply=apply_plain, apply_with_usage=apply, capacities=caps, small=small,
                           joins_truth=late_join,
                           metadata={**crv.metadata, "approximation": "premixed background pool"})


def select(assets, cursors, pools, ordinal, size, *, batch_events, events_per_shift, shifts):
    """Pure JAX: each signal event's pool event (consecutive pool events of its shift from the shift's cursor, in
    signal order), the replay descriptors for sample_overlay(given=...), the next cursors and the receipt fields."""
    import jax.numpy as jnp
    b, P = batch_events, events_per_shift
    event_mask = jnp.arange(b) < size
    slots = ((jnp.arange(b, dtype=jnp.uint64) + ordinal) % pools["sizes"][0].astype(jnp.uint64)).astype(jnp.int64)
    s = jnp.clip(assets["shift_index"][slots], 0, shifts - 1)
    onehot = ((s[:, None] == jnp.arange(shifts)[None, :]) & event_mask[:, None]).astype(jnp.int64)
    rank = (jnp.cumsum(onehot, axis=0) - onehot)[jnp.arange(b), s]
    local = (cursors[s] + rank) % P
    g = jnp.where(event_mask, s * P + local, 0)
    given = {"intensity": assets["intensity"][g], "counts": assets["counts"][g], "start": assets["start"][g],
             "pool": g}
    receipt = {"pool_shift": jnp.where(event_mask, s, -1), "pool_index": jnp.where(event_mask, local, -1)}
    return given, (cursors + onehot.sum(axis=0)) % P, receipt


def prepare(c, caps, batch_events, pool, crv, signal_shift_index, library=None):
    """The tracker and CRV adapters, the select assets (descriptors and each signal event's shift) and the backend
    hook (select, shifts, metadata)."""
    caps = caps if isinstance(caps, PremixCapacities) else PremixCapacities(**caps)
    P, shifts = int(pool["events_per_shift"]), len(pool["shifts"])
    if P < batch_events:
        raise ValueError(f"premix pool has {P} events per shift, below the batch size {batch_events}")
    tracker = prepare_tracker(c, caps, batch_events, pool, library)
    crv_adapter = prepare_crv(crv, caps, batch_events, pool)
    select_assets = {"shift_index": np.asarray(signal_shift_index, np.int64),
                     "intensity": np.asarray(pool["intensity"], np.int64),
                     "counts": np.asarray(pool["counts"], np.int64), "start": np.asarray(pool["start"], np.int64)}
    metadata = {"approximation": "premixed background pool", "events_per_shift": P,
                "shifts": np.asarray(pool["shifts"]).tolist(), "length": float(pool["length"]),
                "event_jitter": caps.event_jitter, "readall": caps.readall, "coincidences": caps.coincidences,
                "signal": caps.signal, "truth_join": caps.truth_join,
                "receipt_version": RECEIPT_VERSION}
    # collections the replay need not gather every batch (device_source.sample_overlay `defer`; exact): gen has no
    # reader, particles only the truth join (gathered where it runs), the tracker rows none with the signal library
    # (its digis come from the pool and the library)
    defer = ("gen", "particles") + (("tracker",) if caps.signal == "library" else ())

    def select_fn(assets, cursors, pools, ordinal, size):
        return select(assets, cursors, pools, ordinal, size, batch_events=batch_events, events_per_shift=P,
                      shifts=shifts)
    backend = SimpleNamespace(select=select_fn, shifts=shifts, metadata=metadata, defer=defer)
    return SimpleNamespace(tracker=tracker, crv=crv_adapter, select_assets=select_assets, backend=backend,
                           metadata=metadata)


def invalid_pdg_rows(data):
    """Particle rows of the packed pools (pack_source) whose PDG the truth join (device_physics._crv_pdg) flags: not
    finite, not an integer or outside int64 (every row, when the column is not numeric)."""
    particles = data.get("collections", {}).get("particles")
    if particles is None or "pdg" not in particles["columns"]:
        return 0
    raw = np.asarray(particles["columns"]["pdg"])
    if raw.dtype.kind == "f":
        with np.errstate(invalid="ignore"):
            bad = ~np.isfinite(raw) | (raw != np.floor(raw)) | (raw < -(2.**63)) | (raw >= 2.**63)
    elif raw.dtype.kind == "u":
        bad = raw >= np.uint64(2**63)
    elif raw.dtype.kind == "i":
        bad = np.zeros(raw.shape, bool)
    else:
        return len(raw)
    return int(bad.sum())


def model(args, source, layout, conditions, crv, capacity, timing, output=None):
    """device_physics.model's premix branch: the pool (loaded from `premix_table` if present, else built and saved
    there), with signal "library" the signal library (the same from `premix_library`), the adapters and the combined
    model with the backend hook (`model.premix`, assets["premix"])."""
    from pathlib import Path
    from . import device_premix_table
    from .device_physics import combine
    from .device_source import pack_source
    caps = check_response(capacity, layout.batch_events)
    data, law = pack_source(source, layout)
    if caps.truth_join == "touched" and invalid_pdg_rows(data):
        # "always" flags (rejects) any batch holding such a particle; "touched" would check it only where the join
        # runs. Joining every batch keeps the outputs and flags exact.
        print(f"premix truth_join \"touched\": {invalid_pdg_rows(data)} particle rows of the pools have a PDG that is "
              "not an integer; joining the truth in every batch (\"always\")")
        caps.truth_join = "always"
    mc = np.asarray(timing["mc_pbtime"], np.float64)
    shifts, counts = event_shifts(mc, getattr(args, "premix_table_shifts", None) or ())
    seed = getattr(args, "premix_seed", None)
    seed = getattr(args, "tracker_seed", 0) if seed is None else seed
    path = getattr(args, "premix_table", None)
    pool = device_premix_table.obtain(None if path is None else Path(path), conditions, crv, capacity, data, law,
                                      layout, seed, shifts=shifts, counts=counts,
                                      length=float(np.max(timing["event_length"])), log=print)
    library = None
    if caps.signal != "library" and getattr(args, "premix_library", None) is not None:
        raise ValueError("premix_library is the saved signal library of premix signal \"library\"; this capacity file "
                         f"has signal \"{caps.signal}\"")
    if caps.signal == "library":   # `premix_library`: a saved signal library, loaded or built and saved
        path = getattr(args, "premix_library", None)
        library = device_premix_table.obtain_library(None if path is None else Path(path), conditions, capacity, data,
                                                     law, layout, timing, seed, log=print)
    adapters = prepare(conditions, caps, layout.batch_events, pool, crv, shift_index(mc, pool["shifts"]), library)
    combined = combine(adapters.tracker, adapters.crv, timing, output=output)
    combined.assets["premix"] = adapters.select_assets
    combined.premix = adapters.backend
    combined.metadata["premix"] = adapters.metadata
    return combined


# ---------------------------------------------------------------------------------------------------------------
# census (default path, host only)


def census(data, feb_index, c, signal_pool=0, donor_pools=(1, 2, 3, 4)):
    """Per signal frame: primary straws, primary read-all straws and touched FEBs (the FEBs of every channel of
    every counter with a primary CRV step); per donor frame: read-all straws. data: pack_source output (host);
    feb_index: the CRV adapter's assets["feb_index"]; c: tracker conditions."""
    allplanes = np.asarray(c.allPlanes, np.int64)
    feb_index = np.asarray(feb_index, np.int64).reshape(-1)

    def frames_of(pool):
        lo, n = int(data["starts"][pool]), int(data["sizes"][pool])
        return lo, n

    def tracker_rows(pool):
        lo, n = frames_of(pool)
        trk = data["collections"]["tracker"]
        off, cols = trk["offsets"], trk["columns"]
        r0, r1 = int(off[lo]), int(off[lo + n])
        frame = np.repeat(np.arange(n), np.diff(off[lo:lo + n + 1]))
        if {"plane", "panel", "straw"} <= cols.keys():
            sid = ((cols["plane"][r0:r1].astype(np.int64) << 10) | (cols["panel"][r0:r1].astype(np.int64) << 7)
                   | cols["straw"][r0:r1].astype(np.int64))
        else:
            sid = cols["sid"][r0:r1].astype(np.int64)
        return frame, sid, n

    def distinct(frame, value, n, select=None):
        if select is not None:
            frame, value = frame[select], value[select]
        keys = np.unique(frame.astype(np.int64) * (1 << 32) + value.astype(np.int64))
        return np.bincount(keys >> 32, minlength=n).astype(np.int64)

    def readall(sid):
        return ((sid & 127) >= int(c.allStraw)) & np.isin(sid >> 10, allplanes)

    frame, sid, n = tracker_rows(signal_pool)
    result = {"primary_straws": distinct(frame, sid, n), "primary_readall_straws": distinct(frame, sid, n, readall(sid))}
    lo, n = frames_of(signal_pool)
    crv = data["collections"]["crv"]
    off = crv["offsets"]
    r0, r1 = int(off[lo]), int(off[lo + n])
    cframe = np.repeat(np.arange(n), np.diff(off[lo:lo + n + 1]))
    bar = crv["columns"]["bar"][r0:r1].astype(np.int64)
    febs = feb_index[np.clip(bar, 0, len(feb_index) // 4 - 1)[:, None] * 4 + np.arange(4)[None, :]]
    result["touched_febs"] = distinct(np.repeat(cframe, 4), febs.ravel(), n)
    donor = []
    for k in donor_pools:
        dframe, dsid, dn = tracker_rows(k)
        donor.append(distinct(dframe, dsid, dn, readall(dsid)))
    result["donor_readall_straws"] = np.concatenate(donor) if donor else np.zeros(0, np.int64)
    result["signal_event_ids"] = np.asarray(data["ids"][lo:lo + n]) if "ids" in data else np.arange(n)
    return result


def summarize(result):
    """Quantiles of the census distributions (for the capacity sizing)."""
    q = (0.5, 0.9, 0.99, 0.999, 1.0)
    return {name: {"mean": float(np.mean(v)) if len(v) else 0.0,
                   **{f"q{x}": float(np.quantile(v, x)) if len(v) else 0.0 for x in q}}
            for name, v in result.items() if name != "signal_event_ids"}


def run_census(args, source, layout, feb_index, out, log=print):
    """Write the census of a configuration's pools to `out` (NPZ) plus its quantiles (JSON beside it)."""
    import json
    from pathlib import Path
    from trkfastsim.digi import digicond
    from .device_source import pack_source
    data, _ = pack_source(source, layout)
    result = census(data, feb_index, digicond.Conditions.load(args.tracker_conditions))
    out = Path(out)
    with out.open("wb") as stream:
        np.savez(stream, **result)
    summary = summarize(result)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    if log is not None:
        log(f"premix census written to {out}: {json.dumps(summary)}")
    return result


def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    p = argparse.ArgumentParser(prog="python3 -m mixing.device_premix", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("census", help="primary straws and touched FEBs per signal frame of a device_bench "
                                        "configuration (its capacity file must not be a premix one)")
    cmd.add_argument("config")
    cmd.add_argument("out")
    a = p.parse_args(argv)
    from .device_backend import Source
    from .device_bench import configuration
    from .device_source import Layout
    from . import device_physics
    args = configuration(a.config)
    capacity = json.loads(Path(args.device_capacities).read_text())
    if "premix" in capacity.get("response", {}):
        raise ValueError("census runs on the default path: give a configuration without a premix block")
    source = Source(args.frames_manifest, seed=args.sampling_seed, max_selected_rows=args.max_selected_rows)
    layout = Layout(args.batch_events, capacity["max_donors"], capacity["rows"], args.max_selected_rows)
    physics = device_physics.model(args, source, layout)
    run_census(args, source, layout, physics.assets["crv"]["feb_index"], a.out)


if __name__ == "__main__":
    main()
