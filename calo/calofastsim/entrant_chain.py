"""W7's default device chain: the per-entrant shower library (:mod:`calofastsim.showers.entrants`, g4fastsim P2).

The same library file (LIBSPEC npz, :func:`calofastsim.showers.entrants.load`) that the Mu2eG4 host loads drives the
W7 device chain: per batch, calorimeter entrants (front or inner-edge entry, several per event) -> donor draw ->
placed CaloShowerSteps -> crystal placement -> the device response (:mod:`calofastsim.device_chain`: parametric
default or waveform) -> hits -> clusters, one jitted call.

Entry state: what a Geant4 fast-simulation model sees at the disk envelope, in the disk frame: ``pdg``, ``disk``,
``face`` (:data:`entrants.FRONT` or :data:`entrants.INNER`), ``local_position`` and ``local_momentum`` (mm, MeV/c,
disk frame) and the global ``time``. The device computes the entry features of :func:`entrants.entry_features`
(total energy, face cosine, radius or depth key, azimuth) in double precision, looks the cell up in a nearest
occupied-cell table built on the host with the rule of :func:`entrants.sample`, and draws ``order[start + floor(u
count)]``: with the same uniforms the donors equal the host sampler's. Placement turns the donor pattern about the
disk axis to the query azimuth and translates it to the query entry (the host rule), in the library ``dtype``;
the step positions then go through :func:`device_chain.place_steps` (``placement="crystal"``, the W7 setting, or
``"geometric"``).

Edge rule (opt-in, decision D4): front entrants whose entry radius is within ``d_edge`` of the disk's inner or outer
radius are not drawn (``edge``); a host gives them to full simulation. In this chain the caller may pass their
Geant4 CaloShowerSteps as ``g4`` (:func:`device_chain.steps_batch` layout), which join the drawn steps before the
response, the stand-in for Geant4 used when validating against stock. With an ``entrant`` column (batch row of the
step's entrant, -1 padding) only the steps of entrants the chain leaves to Geant4 join, so the steps of every entrant
can be passed. ``d_edge=0`` (default) draws every entrant.

W7 default (:data:`W7_DEFAULT`, :data:`W7_LIBRARY_HASH`): library ``406bd7b4...`` (the Mu2eG4 P2 library, front and
inner-edge faces), crystal placement, the nearest-donor rule (the donor nearest in entry point counting its 180-degree
image, within 20 mm; entrants with none drawn by the cell rule among the 8 entries nearest in the position key), no
edge rule, every front and inner-edge entrant of an event drawn. The front-only library path (:func:`device_chain.make_chain`, one
disk-front entry per event) stays available unchanged; :func:`pack_entrants`' own keyword defaults are the host
sampler's (:func:`entrants.sample`), so the W7 setting is passed explicitly.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
from hepsimlib import donors as D

from . import device_chain as dc
from .showers import entrants as E

__all__ = ["pack_entrants", "entrants_batch", "sample_entrants", "near_edge", "make_entrant_chain", "STAT_NAMES",
           "W7_DEFAULT", "W7_WINDOW_TIERS", "W7_LIBRARY_HASH", "resolve_window_tiers", "event_keys", "entrant_uniforms"]

# W7's default shower source: the per-entrant library (decision 2026-11-20 after the held-out comparison and the A100
# rate check) with the nearest-donor rule, far entrants on the cell rule (decision 2026-11-20 after the fresh held-out
# split and its A100 rate check): the pack_entrants settings and the content hash of the library they were validated with
# The nearest search runs in window tiers by default (decision 2026-12-27: exact, the same clusters as the full window
# in float32 and float64, and 1.22x / 1.11x faster on one CPU core); window_tiers="default" resolves to this plan for
# the nearest rule with k=1 (resolve_window_tiers) and to no tiers otherwise.
W7_WINDOW_TIERS = ((0.4, 0.25), (0.3, 0.75))
W7_DEFAULT = dict(placement="crystal", key_neighbors=8, d_edge=0.0, psi_bins=None, selection="nearest", nearest_k=1,
                  max_entry_distance=20.0, far="cell", window_tiers="default")
W7_LIBRARY_HASH = "406bd7b463e3e0a6fb74764da73ee6bb2d4464992ec8d953fdf68a730c09e898"

SPECIES_GROUPS = len(E.SPECIES_NAMES)        # e-, e+, gamma, other
FEATURE_FLOATS = (None, "library")           # pack_entrants(feature_float=): entry features in float64 or the dtype
FACE_GROUPS = len(E.SUPPORTED_FACES)         # front, inner
STAT_NAMES = ("draws", "fallback", "edge", "far", "unsupported", "steps", "mapped", "g4_steps")


def _edges(library):
    return tuple(np.asarray(library["bins_" + k], np.float64) for k in ("energy", "cosine", "front_radius", "inner_depth"))


def _cell_tables(library, disk_ids, psi_bins=None):
    """Nearest occupied cell per (species, face, disk slot) group and flat query cell, as :func:`entrants.sample`.

    Returns table (G, ne*nc*npos) of occupied-cell indices (-1: the group has no entrants), fallback (G, ...) and the
    occupied cells' order/starts/counts (the host's ``np.unique`` order, so draws agree)."""
    e, c, r, z = _edges(library)
    ne, nc, nr, nz = len(e) - 1, len(c) - 1, len(r) - 1, len(z) - 1
    npos = max(nr, nz)
    npsi = 1 if psi_bins is None else len(psi_bins) - 1
    group = np.column_stack((library["entry_species"], library["entry_face"], library["entry_disk"]))
    labels = np.column_stack((group, library["entry_cell"]))
    if psi_bins is not None:
        labels = np.column_stack((labels, E.psi_cells(library["entry_face"], library["entry_psi"], psi_bins)))
    occupied, order, starts, counts = D.occupied_cells(labels)
    starts = starts.astype(np.int64)
    G = SPECIES_GROUPS * FACE_GROUPS * len(disk_ids)
    table = np.full((G, ne * nc * npos * npsi), -1, np.int64)
    fallback = np.ones((G, ne * nc * npos * npsi), bool)
    for s in range(SPECIES_GROUPS):
        for f, face in enumerate(E.SUPPORTED_FACES):
            npf = nz if face == E.INNER else nr
            nps = npsi if face == E.FRONT else 1
            axes_ = [np.arange(ne), np.arange(nc), np.arange(npf)] + ([np.arange(nps)] if psi_bins is not None else [])
            grid = np.stack(np.meshgrid(*axes_, indexing="ij"), -1).reshape(-1, len(axes_))
            flat = ((grid[:, 0] * nc + grid[:, 1]) * npos + grid[:, 2]) * npsi + (grid[:, 3] if psi_bins is not None else 0)
            for slot, disk in enumerate(disk_ids):
                g = (s * FACE_GROUPS + f) * len(disk_ids) + slot
                table[g, flat], fallback[g, flat] = D.nearest_cell(occupied, (s, face, disk), grid)
    return table, fallback, order, starts, counts, (ne, nc, npos, npsi)


def resolve_window_tiers(window_tiers, selection="nearest", nearest_k=1):
    """pack_entrants' window_tiers: "default" -> :data:`W7_WINDOW_TIERS` for the nearest rule with k=1 (no tiers
    otherwise); None or "off" -> no tiers; a plan -> the plan as tuples of floats (validated by pack_entrants)."""
    if isinstance(window_tiers, str):
        if window_tiers == "default":
            return W7_WINDOW_TIERS if selection == "nearest" and int(nearest_k) == 1 else None
        if window_tiers == "off":
            return None
        raise ValueError(f'window_tiers must be "default", "off", None or a plan, not {window_tiers!r}')
    if window_tiers is None:
        return None
    return tuple(tuple(float(x) for x in t) for t in window_tiers)


def pack_entrants(library, *, placement="crystal", key_neighbors=0, psi_bins=None, pixel=8.0, candidate_width=12,
                  d_edge=0.0, selection="cell", nearest_k=1, max_entry_distance=20.0, far="g4", dtype=np.float64,
                  window_tiers=None, feature_float=None):
    """Pack an entrant library (:func:`entrants.build` / :func:`entrants.load`) into a
    :class:`device_chain.DeviceLibrary` for :func:`make_entrant_chain`.

    ``placement`` as :func:`device_chain.pack_library`; ``key_neighbors`` as :func:`entrants.sample` (opt-in: in a
    cell with more than K entrants, draw among the K nearest in the position key); ``psi_bins`` as
    :func:`entrants.sample` (opt-in psi cell axis of front entries); ``selection``, ``nearest_k``,
    ``max_entry_distance`` and ``far`` as :func:`entrants.sample` (``selection="nearest"``: the Mu2eG4 host's nearest
    donor in entry point; far entrants are edge entrants with ``far="g4"``); ``d_edge`` [mm] the edge rule (front entrants within this
    distance of the disk's inner or outer radius are not drawn); ``dtype`` the precision of positions, frames and
    geometry (cell lookup, draws and times stay double). The disks must share the global axes (the Mu2e layout):
    the host rotation about the disk axis then equals the device's rotation in global x-y.

    ``window_tiers`` (nearest rule with ``nearest_k=1``, exact; None here, "default" in :data:`W7_DEFAULT`:
    :func:`resolve_window_tiers`): ((fraction of the queries, fraction of the window), ...) for hepsimlib's
    nearest_in_window_tiered_jax; queries sorted by the key window they need run in
    tiers of shorter windows, the rest in the full window, with the full window for the whole batch whenever a tier
    is too narrow: the same donors. ``feature_float`` (opt-in approximation W7 ``entry_features_float``): None keeps
    the entry features and the nearest-rule distances in float64; "library" computes them in ``dtype`` (no float64
    casts in a float32 chain; the nearest key and azimuth tables in ``dtype``)."""
    import jax.numpy as jnp
    if placement not in ("crystal", "geometric"):
        raise ValueError("placement must be crystal or geometric")
    if (isinstance(key_neighbors, (bool, np.bool_)) or not isinstance(key_neighbors, (int, np.integer))
            or key_neighbors < 0):
        raise ValueError("key_neighbors must be a nonnegative integer")
    if not np.isfinite(d_edge) or d_edge < 0:
        raise ValueError("d_edge must be a nonnegative distance")
    if selection not in E.SELECTIONS or far not in E.FAR_RULES:
        raise ValueError(f"selection must be one of {E.SELECTIONS} and far one of {E.FAR_RULES}")
    if selection == "nearest":
        if (isinstance(nearest_k, (bool, np.bool_)) or not isinstance(nearest_k, (int, np.integer))
                or nearest_k < 1):
            raise ValueError("nearest_k must be a positive integer")
        if not (np.isfinite(max_entry_distance) and max_entry_distance >= 0):
            raise ValueError("the device nearest rule needs a finite max_entry_distance")
        if psi_bins is not None:
            raise ValueError("psi_bins applies to the cell rule only")
    if feature_float not in FEATURE_FLOATS:
        raise ValueError(f"feature_float must be one of {FEATURE_FLOATS}, not {feature_float!r}")
    default_tiers = isinstance(window_tiers, str) and window_tiers == "default"
    window_tiers = resolve_window_tiers(window_tiers, selection, nearest_k)
    if window_tiers is not None:
        if selection != "nearest" or nearest_k != 1:
            raise ValueError("window_tiers needs the nearest rule with nearest_k=1")
        if not hasattr(D, "nearest_in_window_tiered_jax"):
            raise RuntimeError("window_tiers needs hepsimlib with donors.nearest_in_window_tiered_jax")
        window_tiers = tuple((float(f), float(w)) for f, w in window_tiers)
        if (not window_tiers or not all(0.0 < f < 1.0 and 0.0 < w < 1.0 for f, w in window_tiers)
                or sum(f for f, _ in window_tiers) >= 1.0
                or any(b[1] <= a_[1] for a_, b in zip(window_tiers, window_tiers[1:]))):
            raise ValueError("window_tiers needs (query fraction, window fraction) pairs in (0, 1), window fractions "
                             f"increasing and query fractions summing below 1: {window_tiers}")
    disk_ids = np.asarray(library["geometry_disk_disk"])
    if np.any(np.diff(disk_ids) <= 0):
        raise ValueError("disk geometry must be sorted")
    axes = np.stack([np.column_stack([library["geometry_disk_axis_" + a + "_" + b] for b in "xyz"])
                     for a in "xyz"], axis=2)
    if not np.allclose(axes, np.eye(3)[None]):
        raise ValueError("the entrant device chain requires disks aligned with the global axes")
    if psi_bins is not None:
        if "entry_psi" not in library:
            raise ValueError("psi_bins needs a library built with entry_psi")
        psi_bins = tuple(float(v) for v in psi_bins)
    table, fallback, order, starts, counts, shape = _cell_tables(library, disk_ids, psi_bins)
    origin = np.column_stack([library["geometry_disk_origin_" + a] for a in "xyz"])
    entry_slot = np.searchsorted(disk_ids, library["entry_disk"])
    local = np.asarray(library["entry_local_position"], np.float64)
    phi = np.asarray(library["entry_azimuth"], np.float64)
    c, s = np.cos(phi), np.sin(phi)
    frame = np.zeros((len(phi), 3, 3))
    frame[:, 0, 0], frame[:, 0, 1], frame[:, 1, 0], frame[:, 1, 1], frame[:, 2, 2] = c, -s, s, c, 1.0
    centers = np.column_stack([library["geometry_crystal_position_" + a] for a in "xyz"])
    sizes = np.column_stack([library["geometry_crystal_size_" + a] for a in "xyz"])
    ids = np.asarray(library["geometry_crystal_crystal"])
    cdisk = np.asarray(library["geometry_crystal_disk"])
    sort = np.argsort(ids)
    step_crystal = np.asarray(library["step_crystal"])
    slot = np.searchsorted(ids[sort], step_crystal)
    if np.any(slot >= len(ids)) or not np.array_equal(ids[sort[np.minimum(slot, len(ids) - 1)]], step_crystal):
        raise ValueError("donor crystal is missing from saved geometry")
    lo, hi = np.asarray(library["geometry_disk_size_x"], np.float64), np.asarray(library["geometry_disk_size_y"], np.float64)
    extent = float(np.max(hi)) + 4 * pixel
    n_pix = int(np.ceil(2 * extent / pixel))
    pix, zmin, zmax = [], [], []
    for d, disk in enumerate(disk_ids):
        pool = np.flatnonzero(cdisk == disk)
        if not len(pool):
            raise ValueError("geometry must contain each disk's crystals")
        loc = centers[pool] - origin[d]
        cand = dc._pixel_candidates(loc[:, :2], np.array([-extent, -extent]), pixel, n_pix, candidate_width,
                                    (lo[d], hi[d]))
        pix.append(np.where(cand >= 0, pool[np.maximum(cand, 0)], -1))
        zmin.append(loc[:, 2].min())
        zmax.append(np.max(loc[:, 2] + sizes[pool, 2]))
    e, cs, r, z = _edges(library)
    key = np.asarray(library["entry_key"], np.float64)
    key_order = np.concatenate([order[s0:s0 + n0][np.argsort(key[order[s0:s0 + n0]], kind="stable")]
                                for s0, n0 in zip(starts, counts)]) if len(counts) else np.zeros(0, np.int64)
    a = dict(
        edges_energy=e, edges_cosine=cs, edges_front_radius=r, edges_inner_depth=z,
        edges_psi=np.asarray(psi_bins if psi_bins is not None else (-np.pi, np.pi), np.float64),
        disk_ids=disk_ids, cell_table=table, cell_fallback=fallback, order=order, starts=starts, counts=counts,
        key_order=key_order, entry_key=key, key_sorted=key[key_order], offsets=np.asarray(library["offsets"], np.int64),
        donor_frame=frame, donor_angle=phi, donor_position=origin[entry_slot] + local,
        step_energy_g4=np.asarray(library["step_energy_g4"], np.float64),
        step_energy_birks=np.asarray(library["step_energy_birks"], np.float64),
        step_relative_position=np.asarray(library["step_relative_position"], np.float64),
        step_relative_time=np.asarray(library["step_relative_time"], np.float64),
        step_disk=np.asarray(library["step_disk"], np.int64), step_source=sort[slot],
        origin=origin, axes=axes, inner=lo, outer=hi, zmin=np.asarray(zmin), zmax=np.asarray(zmax),
        centers=centers, sizes=sizes, crystal_ids=ids, crystal_disk=cdisk, pixel_candidates=np.stack(pix),
    )
    for k in ("donor_frame", "donor_angle", "donor_position", "step_relative_position", "origin", "axes", "inner",
              "outer", "zmin", "zmax", "centers", "sizes"):
        a[k] = np.asarray(a[k], dtype)
    nearest_meta = {}
    if selection == "nearest":
        a.update(_nearest_tables(library, disk_ids, shape, float(max_entry_distance)))
        nearest_meta = dict(max_group=int(a["near_count"].max(initial=0)), window=int(a.pop("near_window")))
        if feature_float == "library":
            for k in ("near_key", "near_phi"):
                a[k] = np.asarray(a[k], dtype)
        if window_tiers is not None:
            W = nearest_meta["window"]
            widths = [max(1, int(np.ceil(w * W))) for _, w in window_tiers]
            plan = tuple((f, wd) for (f, _), wd in zip(window_tiers, widths) if wd < W)   # narrower than the window
            nearest_meta["window_tiers_requested"] = window_tiers
            try:
                nearest_meta["window_tiers"] = D.window_tiers(W, plan) if plan else None
            except ValueError:   # a window too small for distinct widths
                nearest_meta["window_tiers"] = None
            if nearest_meta["window_tiers"] is None and not default_tiers:   # untiered: the same donors, no speed-up
                # (quiet for the W7 default on a library too small for tiers: the caller asked for nothing)
                warnings.warn(f"window_tiers {window_tiers}: no distinct tier narrower than the window ({W} rows); "
                              "the nearest search runs untiered", RuntimeWarning, stacklevel=2)
    meta = dict(entrants=int(len(phi)), steps=int(len(step_crystal)), occupied_cells=int(len(counts)),
                max_cell=int(counts.max(initial=0)), max_steps=int(np.diff(a["offsets"]).max(initial=0)),
                d_edge=float(d_edge), key_neighbors=int(key_neighbors),
                psi_bins=psi_bins, dtype=np.dtype(dtype).name, selection=selection, nearest_k=int(nearest_k),
                max_entry_distance=float(max_entry_distance), far=far, library="entrants",
                feature_float=feature_float, **nearest_meta)
    return dc.DeviceLibrary({k: jnp.asarray(v) for k, v in a.items()}, shape, int(key_neighbors), placement, n_pix,
                            float(pixel), meta)


def _nearest_tables(library, disk_ids, shape, max_distance):
    """Device tables of the nearest rule: library rows sorted by (species, face, disk slot, energy bin, cosine bin)
    group, then position key, then row; per group start and count; and the window width, the most entrants of one
    group within 2 ``max_distance`` in key. The entry distance is at least the key difference (front: the radius
    difference; inner edge: the depth difference), so every donor within ``max_distance`` of a query lies in the
    query's key window, which the device searches exactly."""
    ne, nc = shape[0], shape[1]
    face_index = np.searchsorted(np.asarray(E.SUPPORTED_FACES), library["entry_face"])
    slot = np.searchsorted(disk_ids, library["entry_disk"])
    cell = np.asarray(library["entry_cell"])
    g = (np.asarray(library["entry_species"]) * FACE_GROUPS + face_index) * len(disk_ids) + slot
    group = (g * ne + cell[:, 0]) * nc + cell[:, 1]
    n_groups = SPECIES_GROUPS * FACE_GROUPS * len(disk_ids) * ne * nc
    key = np.asarray(library["entry_key"], np.float64)
    order, start, count, ks, window = D.window_table(group, key, n_groups, max_distance)
    return dict(near_order=order, near_start=start, near_count=count, near_key=ks,
                near_phi=np.asarray(library["entry_azimuth"], np.float64)[order], near_window=window)


def near_edge(face, local_position, inner, outer, d_edge):
    """Host edge rule: front entries with radius within ``d_edge`` of ``inner``/``outer`` (per entry, mm)."""
    rho = np.hypot(np.asarray(local_position)[:, 0], np.asarray(local_position)[:, 1])
    return (np.asarray(face) == E.FRONT) & (np.minimum(rho - inner, outer - rho) < d_edge) if d_edge > 0 else \
        np.zeros(len(rho), bool)


def entrants_batch(entrants, timing, n_entrants, n_events, event_id=None):
    """Pad entrants (several per event allowed) and per-event timing for :func:`make_entrant_chain`.

    ``entrants``: ``event`` (batch-local), ``pdg``, ``face``, ``disk``, ``time``, ``local_position`` (N,3),
    ``local_momentum`` (N,3). ``timing`` as :func:`device_chain.entries_batch`. ``event_id`` (optional, one
    nonnegative int64 per batch event, unique in the run, e.g. run << 40 | subrun << 20 | event): the chain then
    draws each event's random numbers from that id (:func:`make_entrant_chain`), so the results do not depend on how
    the events are batched; ``q["rank"]`` holds each entrant's index among its event's entrants (in input order).
    Returns (q, t) of NumPy arrays."""
    m = len(entrants["event"])
    if m > n_entrants:
        raise ValueError("more entrants than the batch capacity")
    if m and (np.min(entrants["event"]) < 0 or np.max(entrants["event"]) >= n_events):
        raise ValueError("entrant event outside the batch")
    q = {"valid": np.zeros(n_entrants, bool)}
    q["valid"][:m] = True
    for k, shape, fill, dtype in (("event", (), 0, np.int64), ("pdg", (), 0, np.int64), ("face", (), E.FRONT, np.int64),
                                  ("disk", (), 0, np.int64), ("time", (), 0.0, np.float64),
                                  ("local_position", (3,), 0.0, np.float64), ("local_momentum", (3,), 0.0, np.float64)):
        a = np.full((n_entrants,) + shape, fill, dtype)
        a[:m] = np.asarray(entrants[k], dtype)
        q[k] = a
    empty = {k: np.zeros((0, 3) if k in ("position", "direction") else 0)
             for k in ("energy", "cosine", "radius", "disk", "time", "position", "direction")}
    _, t = dc.entries_batch(empty, timing, np.zeros(0, np.int64), n_events)
    if event_id is not None:
        event_id = np.asarray(event_id, np.int64)
        if event_id.ndim != 1 or len(event_id) > n_events or np.any(event_id < 0):
            raise ValueError("event_id needs one nonnegative id per batch event")
        if len(np.unique(event_id)) != len(event_id):
            raise ValueError("event ids must be unique")
        ids = np.full(n_events, -1, np.int64)                 # padding events (no entrants) keep -1
        ids[:len(event_id)] = event_id
        t["event_id"] = ids
        ev = q["event"][:m]
        order = np.argsort(ev, kind="stable")
        first = np.searchsorted(ev[order], ev[order])
        rank = np.zeros(n_entrants, np.int64)
        rank[order] = np.arange(m) - first
        q["rank"] = rank
    return q, t


def _features(q, dtype=None):
    """Device twin of :func:`entrants.entry_features` (float64, or ``dtype``: pack_entrants feature_float): energy,
    cosine, key, azimuth, radius, species."""
    import jax.numpy as jnp
    dtype = jnp.float64 if dtype is None else dtype
    lp = q["local_position"].astype(dtype)
    lm = q["local_momentum"].astype(dtype)
    pdg = q["pdg"]
    species = jnp.where(pdg == 11, 0, jnp.where(pdg == -11, 1, jnp.where(pdg == 22, 2, 3)))
    p = jnp.sqrt(jnp.sum(lm * lm, axis=1))
    mass = jnp.where(species < 2, E.MASS[11], 0.0)
    energy = jnp.sqrt(p ** 2 + mass ** 2)
    phi = jnp.arctan2(lp[:, 1], lp[:, 0])
    rho = jnp.hypot(lp[:, 0], lp[:, 1])
    safe = jnp.where(p > 0, p, 1.0)
    along = jnp.where(p > 0, lm[:, 2] / safe, 0.0)
    outward = jnp.where(p > 0, (lm[:, 0] * jnp.cos(phi) + lm[:, 1] * jnp.sin(phi)) / safe, 0.0)
    inner = q["face"] == E.INNER
    cosine = jnp.clip(jnp.where(inner, outward, along), 0.0, 1.0)
    key = jnp.where(inner, lp[:, 2], rho)
    psi = jnp.angle(jnp.exp(1j * (jnp.arctan2(lm[:, 1], lm[:, 0]) - phi)))
    return energy, cosine, key, phi, rho, species, psi


def event_keys(key, event_id):
    """One random key per batch event: ``key`` folded with the event id's high and low 32-bit words."""
    import jax
    import jax.numpy as jnp
    event_id = event_id.astype(jnp.int64)
    hi = (event_id >> 32).astype(jnp.uint32)
    lo = (event_id & 0xFFFFFFFF).astype(jnp.uint32)
    return jax.vmap(lambda h, l: jax.random.fold_in(jax.random.fold_in(key, h), l))(hi, lo)


def entrant_uniforms(key, event_id, event, rank):
    """One uniform in [0, 1) per entrant row from its event's key (:func:`event_keys`) folded with its rank."""
    import jax
    import jax.numpy as jnp
    ke = event_keys(key, event_id)[event]
    k = jax.vmap(jax.random.fold_in)(ke, rank.astype(jnp.uint32))
    return jax.vmap(lambda kk: jax.random.uniform(kk, (), jnp.float64))(k)


def sample_entrants(lib: dc.DeviceLibrary, q, uniform, return_far=False):
    """Donor row per entrant (-1: no donor), fallback (another cell or outside the bins), edge (left to full
    simulation by the edge rule, or far from any donor under the nearest rule with ``far="g4"``), entry-disk slot and
    the global entry position (library dtype); with ``return_far`` also the nearest rule's far flag."""
    import jax.numpy as jnp
    a = lib.arrays
    pdt = a["centers"].dtype
    fdt = pdt if lib.meta.get("feature_float") == "library" else jnp.float64
    energy, cosine, key, phi, rho, species, psi = _features(q, fdt)

    locate = D.cell_index_jax          # closed upper edge, as entrants.cells
    inner = q["face"] == E.INNER
    ie, oe = locate(a["edges_energy"], energy)
    ic, oc = locate(a["edges_cosine"], cosine)
    ir, orr = locate(a["edges_front_radius"], key)
    iz, oz = locate(a["edges_inner_depth"], key)
    ip, op = jnp.where(inner, iz, ir), jnp.where(inner, oz, orr)
    ne, nc, npos, npsi = lib.shape
    flat = (ie * nc + ic) * npos + ip
    if lib.meta.get("psi_bins") is not None:
        ips, _ = locate(a["edges_psi"], psi)
        flat = flat * npsi + jnp.where(q["face"] == E.FRONT, ips, 0)
    nd = a["disk_ids"].shape[0]
    slot = jnp.clip(jnp.searchsorted(a["disk_ids"], q["disk"]), 0, nd - 1)
    known = (a["disk_ids"][slot] == q["disk"]) & ((q["face"] == E.FRONT) | inner)
    g = (species * FACE_GROUPS + jnp.where(inner, 1, 0)) * nd + slot
    occ = jnp.where(known, a["cell_table"][g, flat], -1)
    fallback = oe | oc | op | ~known | a["cell_fallback"][g, flat]
    d_edge = lib.meta["d_edge"]
    if d_edge > 0:
        lo, hi = a["inner"][slot].astype(fdt), a["outer"][slot].astype(fdt)
        edge = (q["face"] == E.FRONT) & (jnp.minimum(rho - lo, hi - rho) < d_edge) & q["valid"]
    else:
        edge = jnp.zeros(q["valid"].shape, bool)
    o = jnp.maximum(occ, 0)
    start, count = a["starts"][o], a["counts"][o]
    donor = D.cell_draw_jax(a["order"], start, count, uniform)
    K = lib.radius_neighbors          # key_neighbors (DeviceLibrary's neighbour field)
    nearest_rule = lib.meta.get("selection") == "nearest"
    kpool_args = None
    if K:
        # the K nearest in the position key within the cell, as device_chain.sample_donors' radius neighbours; the
        # bisection runs in a device loop (unrolled and fused with the entry features, the XLA CPU compile takes hours)
        draw = (uniform * K).astype(jnp.int64)
        kk = a["key_sorted"]          # packed on the host: a device gather here makes the CPU compile take hours
        iters = int(max(lib.meta["max_cell"], 1)).bit_length() + 1

        def kpool(st, ct, kq, dr, kk=kk, iters=iters):     # bound now: the nearest search below rebinds iters
            eligible = D.key_pool_jax(kk, a["key_order"], a["entry_key"], st, ct, kq, K, iters)
            return jnp.take_along_axis(eligible, jnp.minimum(dr, K - 1)[:, None], axis=1)[:, 0]
        if nearest_rule:
            # under the nearest rule the cell draw serves only the far entrants (far="cell"; none with far="g4"):
            # the K-pool runs after the nearest search, on those rows only (_far_kpool)
            kpool_args = (kpool, draw)
        else:
            donor = jnp.where(count <= K, donor, kpool(start, count, key, draw))
    far = jnp.zeros(q["valid"].shape, bool)
    if nearest_rule:
        W, kq = lib.meta["window"], lib.meta["nearest_k"]
        dmax = lib.meta["max_entry_distance"]
        g5 = (g * ne + ie) * nc + ic
        g5 = jnp.clip(g5, 0, a["near_start"].shape[0] - 1)
        st5 = a["near_start"][g5]
        ct5 = jnp.where(known, a["near_count"][g5], 0)
        nk = a["near_key"]
        iters = int(max(lib.meta["max_group"], 1)).bit_length() + 1

        def entry_d2(ci, qi=None):
            # entries.entry_distance2 on the window: the donor's 180-degree image counts (fold_half_turn); qi: the
            # queries of a tier (nearest_in_window_tiered_jax), None for all
            pick = (lambda v: v) if qi is None else (lambda v: v[qi])
            dphi = pick(phi)[:, None] - a["near_phi"][ci]
            dphi = dphi - jnp.round(dphi / jnp.pi) * jnp.pi
            dk = nk[ci]
            kk_, rr = pick(key)[:, None], pick(rho)[:, None]
            return jnp.where(pick(inner)[:, None], (kk_ - dk) ** 2 + (rr * dphi) ** 2,
                             kk_ * kk_ + dk * dk - 2.0 * kk_ * dk * jnp.cos(dphi))
        tiers = lib.meta.get("window_tiers")
        if tiers and kq == 1 and lib.meta.get("nearest_argmin", True):
            # the same nearest donors in need-sorted tiers of shorter windows (full window when a tier is too narrow)
            nearest, far = D.nearest_in_window_tiered_jax(nk, a["near_order"], st5, ct5, key, dmax, W, iters,
                                                          entry_d2, tiers)
        else:
            # k = 1 (nearest_argmin): the nearest donor, ties to the lowest library row, without sorting the window
            nearest, far = D.nearest_in_window_jax(nk, a["near_order"], st5, ct5, key, dmax, W, iters, entry_d2,
                                                   uniform, k=kq, argmin=lib.meta.get("nearest_argmin", True))
        far = far & q["valid"]
        if lib.meta["far"] == "cell":
            if kpool_args is not None:
                donor = _far_kpool(*kpool_args, donor, far & (count > K), start, count, key)
            donor = jnp.where(far, donor, nearest)
            fallback = jnp.where(far, fallback, oe | oc | op | ~known)
        else:
            donor = nearest
            fallback = oe | oc | op | ~known
            edge = edge | far
    donor = jnp.where((occ >= 0) & q["valid"] & ~edge, donor, -1)
    position = a["origin"][slot] + q["local_position"].astype(pdt)
    if return_far:
        return donor, fallback & q["valid"], edge, slot, position, far
    return donor, fallback & q["valid"], edge, slot, position


FAR_POOL_FRACTION = 8      # K-pool rows for the far entrants: 1 / 8 of the entrant rows (CE: about 4.5 % far)


def _far_kpool(kpool, draw, donor, need, start, count, key):
    """``donor`` with the K-pool draw on the rows ``need`` (far entrants in cells of more than K entries), the other
    rows unchanged. The rows are gathered into a block of 1 / FAR_POOL_FRACTION of the rows and the pool runs on that
    block; a batch with more such rows runs it on every row. Either way each row gets the same pool draw as the pool
    over all rows (the pool is computed row by row)."""
    import jax
    import jax.numpy as jnp
    m = donor.shape[0]
    cap = max(64, -(-m // FAR_POOL_FRACTION))
    if cap >= m:
        return jnp.where(need, kpool(start, count, key, draw), donor)
    n = jnp.sum(need)

    def block(_):
        idx = jnp.nonzero(need, size=cap, fill_value=0)[0]
        pooled = kpool(start[idx], count[idx], key[idx], draw[idx])
        dest = jnp.where(jnp.arange(cap) < n, idx, m)           # padding slots write nowhere
        return donor.at[dest].set(pooled, mode="drop")

    def every_row(_):
        return jnp.where(need, kpool(start, count, key, draw), donor)
    return jax.lax.cond(n <= cap, block, every_row, None)


def make_entrant_chain(lib: dc.DeviceLibrary, resp: dc.DeviceResponse, caps: dc.Caps = dc.Caps(),
                       digi_response="parametric", truth=False):
    """Return ``chain(q, t, key, uniform=None, g4=None, *, arrays=None)``: entrants -> clusters, one jitted call per
    batch.

    ``q``/``t`` from :func:`entrants_batch` (``t`` has ``caps.events`` rows; ``q`` any number of entrant rows);
    ``uniform`` (per entrant, in [0,1)) replaces the draw's random numbers, for tests; ``g4`` (optional) Geant4
    CaloShowerSteps in the :func:`device_chain.steps_batch` layout that join the drawn steps (the edge entrants'
    full simulation). ``caps.steps`` bounds the drawn steps. With ``t["event_id"]`` (:func:`entrants_batch`
    ``event_id``) the donor draws, the parametric hit draws and the reco bunch-time smear come from per-event keys
    (``key`` folded with the event id, then the entrant's rank or the crystal), so an event's result does not depend
    on the batch it is in, the batch size or the capacities; the waveform response keeps per-batch draws. Without
    it every draw comes from the call's ``key`` over the batch arrays. The result has the layout of
    :func:`device_chain.make_chain` plus ``edge`` (per entrant) and the stats :data:`STAT_NAMES`.
    ``digi_response``, ``truth`` and ``arrays`` (values of the traced response arrays,
    :data:`device_chain.TRACED_RESPONSE`; with the parametric hit response only
    :data:`device_chain.PARAMETRIC_RESPONSE`) as :func:`device_chain.make_chain`. The library arrays and the traced
    response arrays are arguments of the jitted call, not constants, so a full-size library (about a million steps)
    compiles quickly and other response values reuse the compiled program. The returned function's ``jitted``
    attribute is that program, called as ``jitted(library arrays, response arrays, q, t, key, uniform, g4)``, and
    ``fun`` the function before the jit (for transformations, as :func:`device_chain.make_chain`)."""
    import jax
    import jax.numpy as jnp
    if not jax.config.x64_enabled:
        raise ValueError("the device chain requires caller-enabled JAX x64")
    if lib.meta.get("library") != "entrants":
        raise ValueError("make_entrant_chain needs a library packed by pack_entrants")
    table = dc._digi_table(digi_response)
    accepted = dc.PARAMETRIC_RESPONSE if table is not None else dc.TRACED_RESPONSE
    B, nc = caps.events, resp.n_crystals

    def chain(arrays, rarrays, q, t, key, uniform, g4):
        lb = dataclasses.replace(lib, arrays=arrays)
        rs = dc._with_arrays(resp, rarrays)     # the response with its traced arrays (the call's arguments)
        k_draw, k_pe, k_digi, k_pbt = jax.random.split(key, 4)
        by_id = "event_id" in t      # per-event keys: draws independent of the batching (entrants_batch event_id)
        if uniform is None:
            uniform = (entrant_uniforms(k_draw, t["event_id"], q["event"], q["rank"]) if by_id else
                       jax.random.uniform(k_draw, q["valid"].shape, dtype=jnp.float64))
        donor, fallback, edge, slot, position, far = sample_entrants(lb, q, uniform, return_far=True)
        qq = dict(q, position=position, time=q["time"].astype(jnp.float64))
        st, over_steps = dc.gather_steps(lb, qq, donor, slot, caps.steps)
        crystal, depth, mapped = dc.place_steps(lb, qq, st)
        ev = q["event"][st["row"]]
        time, eg4, ebirks, valid = st["time"], st["energy_g4"], st["energy_birks"], st["valid"]
        n_g4 = jnp.int64(0)
        if g4 is not None:
            g_ev, g_cr = g4["event"].astype(jnp.int64), g4["crystal"].astype(jnp.int64)
            g_ok = g_cr >= 0
            if "entrant" in g4:          # steps of every entrant: keep those of the entrants left to Geant4
                g_ok = g_ok & edge[jnp.clip(g4["entrant"].astype(jnp.int64), 0, edge.shape[0] - 1)] & (g4["entrant"] >= 0)
            n_g4 = jnp.sum(g_ok)
            ev = jnp.concatenate([ev, g_ev])
            time = jnp.concatenate([time, g4["time"].astype(time.dtype)])
            eg4 = jnp.concatenate([eg4, g4["energy_g4"].astype(eg4.dtype)])
            ebirks = jnp.concatenate([ebirks, g4["energy_birks"].astype(ebirks.dtype)])
            valid = jnp.concatenate([valid, g_ok])
            crystal = jnp.concatenate([crystal, jnp.where(g_ok, g_cr, -1)])
            depth = jnp.concatenate([depth, g4["z_local"].astype(depth.dtype)])
            mapped = jnp.concatenate([mapped, g_ok])
        n = ev.shape[0]
        sc = dict(row=jnp.arange(n), time=time, energy_g4=eg4, energy_birks=ebirks, valid=valid)

        def with_truth(hits):
            if not truth:
                return hits
            use = valid & mapped
            cell = jnp.where(use, ev * nc + jnp.maximum(crystal, 0), B * nc)
            e = jnp.zeros(B * nc + 1, jnp.float64).at[cell].add(jnp.where(use, ebirks, 0.0).astype(jnp.float64))
            tm = jnp.full(B * nc + 1, jnp.inf, jnp.float64).at[cell].min(jnp.where(use, time, jnp.inf).astype(jnp.float64))
            hc = jnp.where(hits["ok"], hits["event"] * nc + hits["crystal"], B * nc)
            return dict(hits, etrue=e[hc], ttrue=tm[hc])

        common = dict(draws=jnp.sum(donor >= 0), fallback=jnp.sum(fallback & (donor >= 0)), edge=jnp.sum(edge),
                      far=jnp.sum(far),
                      unsupported=jnp.sum(q["valid"] & ~edge & (donor < 0)), steps=jnp.sum(st["valid"]),
                      mapped=jnp.sum(mapped), g4_steps=n_g4)
        if table is not None:
            pbt = dc._smeared_pbt(rs, t, k_pbt, event_keys(k_pbt, t["event_id"]) if by_id else None)
            hits, over_resp, stats = dc.param_hits(rs, table, ev, t, sc, crystal, depth, mapped, k_pe, pbt, caps,
                                                   event_keys=event_keys(k_pe, t["event_id"]) if by_id else None)
            cl, over_cl = dc.clusters(rs, with_truth(hits), B, caps)
            over = dict(steps=over_steps, **over_resp, **over_cl)
            stats.update(common, photoelectrons=jnp.float64(0), digis=jnp.int64(0), hits=jnp.sum(hits["ok"]))
        else:
            pe_ev, sipm, pe_t, weight, pe_ok, over_pe = dc.photoelectrons(rs, {"event": ev}, t, sc, crystal, depth,
                                                                          mapped, k_pe, caps.photoelectrons)
            dg, over_dg = dc.digitise(rs, t, pe_ev, sipm, pe_t, weight, pe_ok, k_digi, caps)
            hits, over_hits, stats = dc.fit_and_hits(rs, t, dg, dc._smeared_pbt(rs, t, k_pbt), caps)
            cl, over_cl = dc.clusters(rs, with_truth(hits), B, caps)
            over = dict(steps=over_steps, photoelectrons=over_pe, hits=over_hits, refits=stats.pop("refits"),
                        fit_buckets=stats.pop("fit_buckets"), **over_dg, **over_cl)
            stats.update(common, photoelectrons=jnp.sum(jnp.where(pe_ok, weight, 0.0)), digis=jnp.sum(dg["ok"]),
                         hits=jnp.sum(hits["ok"]))
        return dict(clusters=cl, overflow=jnp.stack([jnp.asarray(over[k], jnp.int64) for k in dc.OVERFLOW_NAMES]),
                    stats=dc._with_cluster_stats(stats, over_cl), donor=donor, edge=edge)

    jitted = jax.jit(chain, compiler_options=dc.COMPILER_OPTIONS)
    lib_arrays = lib.arrays
    default = dc.response_arrays(resp)

    def call(q, t, key, uniform=None, g4=None, *, arrays=None):
        rarrays = dc.response_arrays(resp, arrays, accepted) if arrays else default
        return jitted(lib_arrays, rarrays, q, t, key, uniform, g4)

    call.jitted, call.fun = jitted, chain
    return call


def run(chain, q, t, key, *, g4=None, tolerate_overflow=False):
    """:func:`device_chain.run` for :func:`make_entrant_chain` (optional ``g4`` steps, host arrays)."""
    import jax
    import jax.numpy as jnp
    dev = lambda d: None if d is None else {k: jnp.asarray(v) for k, v in d.items()}  # noqa: E731
    out = chain(dev(q), dev(t), key, None, dev(g4))
    out = jax.tree_util.tree_map(np.asarray, out)
    over = dict(zip(dc.OVERFLOW_NAMES, out["overflow"].tolist()))
    if not tolerate_overflow and any(over.values()):
        raise RuntimeError(f"device chain capacity exceeded: { {k: v for k, v in over.items() if v} }")
    out["overflow"] = over
    return out
