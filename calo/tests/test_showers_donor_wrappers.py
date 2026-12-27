"""Calorimeter donor draws through hepsimlib.donors against frozen copies of the code they replaced: exact equality.

The frozen copies (``_old_*``) are the mu2e-fastsim code before the move (shower library and entrant samplers, the
host tables of the device chains, and the device draws), kept here only to show the wrappers change nothing.
"""
import numpy as np
import pytest

from calofastsim import device_chain as dc
from calofastsim import entrant_chain as ec
from calofastsim.showers import entrants as E
from calofastsim.showers import library as L


@pytest.fixture
def jnp():
    jax = pytest.importorskip("jax")
    previous = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    yield jnp
    jax.config.update("jax_enable_x64", previous)


# ---- frozen copies: host ----------------------------------------------------------------------------------------

def _old_frame(direction):
    u = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(u, axis=1)
    z = u / norm[:, None]
    reference = np.zeros_like(z)
    reference[:, 2] = 1
    reference[np.abs(z[:, 2]) > .9] = (1, 0, 0)
    x = np.cross(reference, z)
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(z, x)
    return np.stack((x, y, z), axis=2)


def _old_cells(energy, cosine, radius, binning):
    values = np.column_stack((energy, cosine, radius))
    edges = binning.arrays()
    index = np.column_stack([np.clip(np.searchsorted(e, values[:, k], side="right") - 1, 0, len(e) - 2)
                             for k, e in enumerate(edges)])
    outside = np.any(np.column_stack([(values[:, k] < e[0]) | (values[:, k] > e[-1])
                                     for k, e in enumerate(edges)]), axis=1)
    return index, outside


def _old_radius_pool(rows, radius, query_radius, neighbors):
    sorted_rows = rows[np.argsort(radius[rows], kind="stable")]
    sorted_radius = radius[sorted_rows]
    split = np.searchsorted(sorted_radius, query_radius, side="left")
    left = split[:, None] - neighbors + np.arange(neighbors)
    right = split[:, None] + np.arange(neighbors)
    valid_left = left >= 0
    valid_right = right < len(rows)
    left = np.maximum(left, 0)
    first = np.searchsorted(sorted_radius, sorted_radius[left], side="left")
    left = first + left - np.maximum(first, np.maximum(split - neighbors, 0)[:, None])
    candidates = sorted_rows[np.column_stack((left, np.minimum(right, len(rows) - 1)))]
    distance = np.abs(radius[candidates] - query_radius[:, None])
    distance[~np.column_stack((valid_left, valid_right))] = np.inf
    nearest = np.lexsort((candidates, distance), axis=1)[:, :neighbors]
    return np.sort(np.take_along_axis(candidates, nearest, axis=1), axis=1)


def _old_library_draw(library, entries, rng, radius_neighbors=0):
    """showers.library.sample through the gather (donors, fallback, offsets, entry rows, gathered steps, pool sizes)."""
    binning = L.Binning(*(library["bins_" + k] for k in ("energy", "cosine", "radius")))
    query, outside = _old_cells(entries["energy"], entries["cosine"], entries["radius"], binning)
    n = len(query)
    labels = np.column_stack((library["entry_disk"], library["entry_cell"]))
    occupied, inverse = np.unique(labels, axis=0, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(occupied))
    starts = np.r_[0, np.cumsum(counts[:-1])]
    donors = np.full(n, -1, dtype=np.int64)
    fallback = outside.copy()
    if radius_neighbors:
        radius_pool_size = np.zeros(n, dtype=np.int64)
        bin_pool_size = np.zeros(n, dtype=np.int64)
    for disk in np.unique(entries["disk"]):
        where = np.flatnonzero(np.asarray(entries["disk"]) == disk)
        pool = np.flatnonzero(occupied[:, 0] == disk)
        if not len(pool):
            fallback[where] = True
            continue
        distance = np.sum((query[where, None, :] - occupied[pool, 1:][None, :, :]) ** 2, axis=2)
        near = np.argmin(distance, axis=1)
        bins = pool[near]
        fallback[where] |= distance[np.arange(len(where)), near] != 0
        if not radius_neighbors:
            donors[where] = order[starts[bins] + (rng.random(len(where)) * counts[bins]).astype(np.int64)]
            continue
        uniform = rng.random(len(where))
        bin_pool_size[where] = counts[bins]
        for cell in np.unique(bins):
            local = np.flatnonzero(bins == cell)
            target = where[local]
            rows = order[starts[cell]:starts[cell] + counts[cell]]
            size = min(radius_neighbors, len(rows))
            radius_pool_size[target] = size
            draw = (uniform[local] * size).astype(np.int64)
            if size == len(rows):
                donors[target] = rows[draw]
            else:
                eligible = _old_radius_pool(rows, library["entry_radius"], np.asarray(entries["radius"])[target], size)
                donors[target] = eligible[np.arange(len(target)), draw]
    supported = donors >= 0
    length = np.zeros(n, dtype=np.int64)
    length[supported] = np.diff(library["offsets"])[donors[supported]]
    offsets = np.r_[0, np.cumsum(length)]
    row = np.repeat(np.arange(n), length)
    source = library["offsets"][donors[row]] + np.arange(offsets[-1]) - np.repeat(offsets[:-1], length)
    out = {k.removeprefix("step_"): v[source] for k, v in library.items()
           if k.startswith("step_") and not k.startswith("step_relative_")}
    out.update(donor=donors, fallback=fallback, supported=supported, offsets=offsets, entry=row)
    if radius_neighbors:
        out.update(radius_pool_size=radius_pool_size, bin_pool_size=bin_pool_size)
    return out


def _old_nearest_entries(face, key, azimuth, rho, rows, donor_key, donor_azimuth, neighbors, uniform, *,
                         chunk=4_000_000):
    n = len(key)
    rows = np.asarray(rows, np.int64)
    k = min(int(neighbors), len(rows))
    donors = np.full(n, -1, np.int64)
    distance = np.full(n, np.nan)
    if not n or not k:
        return donors, distance
    step = max(1, chunk // len(rows))
    for lo in range(0, n, step):
        sl = slice(lo, min(n, lo + step))
        d2 = E.entry_distance2(face, np.asarray(key[sl], float)[:, None], np.asarray(azimuth[sl], float)[:, None],
                               np.asarray(rho[sl], float)[:, None], np.asarray(donor_key, float)[None, :],
                               np.asarray(donor_azimuth, float)[None, :])
        if k < len(rows):
            kth = np.partition(d2, k - 1, axis=1)[:, k - 1:k]
            below = d2 < kth
            at = d2 == kth
            chosen = below | (at & (np.cumsum(at, axis=1) <= k - below.sum(axis=1, keepdims=True)))
            near = np.nonzero(chosen)[1].reshape(-1, k)
        else:
            near = np.tile(np.arange(len(rows)), (d2.shape[0], 1))
        nd2 = np.take_along_axis(d2, near, axis=1)
        order = np.lexsort((rows[near], nd2), axis=1)
        near, nd2 = np.take_along_axis(near, order, axis=1), np.take_along_axis(nd2, order, axis=1)
        pick = np.minimum((np.asarray(uniform[sl]) * k).astype(np.int64), k - 1)
        donors[sl] = rows[near[np.arange(len(pick)), pick]]
        distance[sl] = np.sqrt(nd2[np.arange(len(pick)), pick])
    return donors, distance


def _old_nearest_donors(library, species, face, disk, query, key, phi, rho, uniform, k, max_distance):
    n = len(face)
    donors = np.full(n, -1, np.int64)
    far = np.ones(n, bool)
    lib_group = np.column_stack((library["entry_species"], library["entry_face"], library["entry_disk"],
                                 np.asarray(library["entry_cell"])[:, :2]))
    q_group = np.column_stack((species, face, disk, query[:, :2]))
    lib_key = np.asarray(library["entry_key"], float)
    lib_phi = np.asarray(library["entry_azimuth"], float)
    for g in np.unique(q_group, axis=0):
        where = np.flatnonzero(np.all(q_group == g, axis=1))
        rows = np.flatnonzero(np.all(lib_group == g, axis=1))
        if not len(rows):
            continue
        d2 = E.entry_distance2(face[where, None], key[where, None], phi[where, None], rho[where, None],
                               lib_key[rows][None, :], lib_phi[rows][None, :])
        m = min(k, len(rows))
        rank = np.lexsort((np.broadcast_to(rows, d2.shape), d2), axis=1)[:, :m]
        pick = np.minimum((uniform[where] * m).astype(np.int64), m - 1)
        chosen = rank[np.arange(len(where)), pick]
        donors[where] = rows[chosen]
        far[where] = d2[np.arange(len(where)), chosen] > max_distance * max_distance
    return donors, far


def _old_entrant_draw(library, queries, rng, *, key_neighbors=0, psi_bins=None, selection="cell", nearest_k=1,
                      max_entry_distance=None, far="g4", entry_neighbors=0, max_energy_deviation=None):
    """showers.entrants.sample up to the gather (no argument checks, no placement)."""
    face = np.asarray(queries["face"])
    n = len(face)
    disk = np.asarray(queries["disk"])
    species = E.species_code(queries["pdg"])
    energy, cosine, key, phi = E.entry_features(face, np.asarray(queries["local_position"], float),
                                                np.asarray(queries["local_momentum"], float), queries["pdg"])
    query, outside = E.cells(face, energy, cosine, key, E._binning(library))
    group = np.column_stack((library["entry_species"], library["entry_face"], library["entry_disk"]))
    labels = np.column_stack((group, library["entry_cell"]))
    if psi_bins is not None:
        labels = np.column_stack((labels, E.psi_cells(library["entry_face"], library["entry_psi"], psi_bins)))
        query = np.column_stack((query, E.psi_cells(face, E.transverse_angle(queries["local_position"],
                                                                             queries["local_momentum"]), psi_bins)))
    occupied, inverse = np.unique(labels, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(occupied))
    starts = np.r_[0, np.cumsum(counts[:-1])]
    donors = np.full(n, -1, dtype=np.int64)
    fallback = outside.copy()
    uniform = rng.random(n)
    entry_distance = np.full(n, np.nan)
    qgroup = np.column_stack((species, face, disk))
    if entry_neighbors:
        lp = np.asarray(queries["local_position"], float)
        rho = np.hypot(lp[:, 0], lp[:, 1])
        lgroup = np.column_stack((group, library["entry_cell"][:, :2]))
        qcell = np.column_stack((qgroup, query[:, :2]))
        fallback = np.zeros(n, bool)
        ok = ~outside
        for g in np.unique(qcell[ok], axis=0):
            where = np.flatnonzero(ok & np.all(qcell == g, axis=1))
            rows = np.flatnonzero(np.all(lgroup == g, axis=1))
            if not len(rows):
                continue
            donors[where], entry_distance[where] = _old_nearest_entries(
                int(g[1]), key[where], phi[where], rho[where], rows, np.asarray(library["entry_key"], float)[rows],
                np.asarray(library["entry_azimuth"], float)[rows], entry_neighbors, uniform[where])
        if max_entry_distance is not None:
            too_far = donors >= 0
            too_far[too_far] = entry_distance[too_far] > max_entry_distance
            donors[too_far] = -1
    for g in (np.unique(qgroup, axis=0) if not entry_neighbors else ()):
        where = np.flatnonzero(np.all(qgroup == g, axis=1))
        pool = np.flatnonzero(np.all(occupied[:, :3] == g, axis=1))
        if not len(pool):
            continue
        distance = np.sum((query[where, None, :] - occupied[pool, 3:][None, :, :]) ** 2, axis=2)
        near = np.argmin(distance, axis=1)
        bins = pool[near]
        fallback[where] |= distance[np.arange(len(where)), near] != 0
        donors[where] = order[starts[bins] + (uniform[where] * counts[bins]).astype(np.int64)]
        if key_neighbors:
            for cell in np.unique(bins[counts[bins] > key_neighbors]):
                local = np.flatnonzero(bins == cell)
                target = where[local]
                rows = order[starts[cell]:starts[cell] + counts[cell]]
                eligible = _old_radius_pool(rows, np.asarray(library["entry_key"], float), key[target], key_neighbors)
                draw = (uniform[target] * key_neighbors).astype(np.int64)
                donors[target] = eligible[np.arange(len(target)), draw]
    far_mask = np.zeros(n, bool)
    if selection == "nearest":
        nearest, far_mask = _old_nearest_donors(library, species, face, disk, query, key, phi,
                                                np.hypot(*np.asarray(queries["local_position"], float)[:, :2].T),
                                                uniform, nearest_k, 20.0 if max_entry_distance is None
                                                else max_entry_distance)
        donors = np.where(far_mask, donors if far == "cell" else -1, nearest)
        fallback = np.where(far_mask & (far == "cell"), fallback, outside)
    if max_energy_deviation is not None:
        has = donors >= 0
        has[has] = (np.abs(np.asarray(library["entry_energy"], float)[donors[has]] - energy[has])
                    > max_energy_deviation * energy[has])
        donors[has] = -1
    supported = donors >= 0
    length = np.zeros(n, dtype=np.int64)
    length[supported] = np.diff(library["offsets"])[donors[supported]]
    offsets = np.r_[0, np.cumsum(length)]
    row = np.repeat(np.arange(n), length)
    source = library["offsets"][donors[row]] + np.arange(offsets[-1]) - np.repeat(offsets[:-1], length)
    return dict(donor=donors, fallback=fallback, supported=supported, offsets=offsets, entry=row, far=far_mask,
                distance=entry_distance, donor_crystal=library["step_crystal"][source],
                disk=library["step_disk"][source])


def _old_nearest_cell_table(library, disk_ids, binning):
    edges = binning.arrays()
    shape = tuple(len(e) - 1 for e in edges)
    labels = np.column_stack((library["entry_disk"], library["entry_cell"]))
    occupied, inverse = np.unique(labels, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), axis=-1).reshape(-1, 3)
    table = np.full((len(disk_ids), len(grid)), -1, np.int64)
    fallback = np.ones((len(disk_ids), len(grid)), bool)
    for slot, disk in enumerate(disk_ids):
        pool = np.flatnonzero(occupied[:, 0] == disk)
        if not len(pool):
            continue
        distance = np.sum((grid[:, None, :] - occupied[pool, 1:][None, :, :]) ** 2, axis=2)
        near = np.argmin(distance, axis=1)
        table[slot] = pool[near]
        fallback[slot] = distance[np.arange(len(grid)), near] != 0
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(occupied))
    starts = np.r_[0, np.cumsum(counts[:-1])]
    return table, fallback, order, starts, counts, shape


def _old_cell_tables(library, disk_ids, psi_bins=None):
    e, c, r, z = ec._edges(library)
    ne, nc, nr, nz = len(e) - 1, len(c) - 1, len(r) - 1, len(z) - 1
    npos = max(nr, nz)
    npsi = 1 if psi_bins is None else len(psi_bins) - 1
    group = np.column_stack((library["entry_species"], library["entry_face"], library["entry_disk"]))
    labels = np.column_stack((group, library["entry_cell"]))
    if psi_bins is not None:
        labels = np.column_stack((labels, E.psi_cells(library["entry_face"], library["entry_psi"], psi_bins)))
    occupied, inverse = np.unique(labels, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse, minlength=len(occupied))
    starts = np.r_[0, np.cumsum(counts[:-1])].astype(np.int64)
    G = ec.SPECIES_GROUPS * ec.FACE_GROUPS * len(disk_ids)
    table = np.full((G, ne * nc * npos * npsi), -1, np.int64)
    fallback = np.ones((G, ne * nc * npos * npsi), bool)
    for s in range(ec.SPECIES_GROUPS):
        for f, face in enumerate(E.SUPPORTED_FACES):
            npf = nz if face == E.INNER else nr
            nps = npsi if face == E.FRONT else 1
            axes_ = [np.arange(ne), np.arange(nc), np.arange(npf)] + ([np.arange(nps)] if psi_bins is not None else [])
            grid = np.stack(np.meshgrid(*axes_, indexing="ij"), -1).reshape(-1, len(axes_))
            flat = (((grid[:, 0] * nc + grid[:, 1]) * npos + grid[:, 2]) * npsi
                    + (grid[:, 3] if psi_bins is not None else 0))
            for slot, disk in enumerate(disk_ids):
                g = (s * ec.FACE_GROUPS + f) * len(disk_ids) + slot
                pool = np.flatnonzero(np.all(occupied[:, :3] == (s, face, disk), axis=1))
                if not len(pool):
                    continue
                distance = np.sum((grid[:, None, :] - occupied[pool, 3:][None, :, :]) ** 2, axis=2)
                near = np.argmin(distance, axis=1)
                table[g, flat] = pool[near]
                fallback[g, flat] = distance[np.arange(len(grid)), near] != 0
    return table, fallback, order, starts, counts, (ne, nc, npos, npsi)


def _old_nearest_tables(library, disk_ids, shape, max_distance):
    ne, nc = shape[0], shape[1]
    face_index = np.searchsorted(np.asarray(E.SUPPORTED_FACES), library["entry_face"])
    slot = np.searchsorted(disk_ids, library["entry_disk"])
    cell = np.asarray(library["entry_cell"])
    g = (np.asarray(library["entry_species"]) * ec.FACE_GROUPS + face_index) * len(disk_ids) + slot
    group = (g * ne + cell[:, 0]) * nc + cell[:, 1]
    n_groups = ec.SPECIES_GROUPS * ec.FACE_GROUPS * len(disk_ids) * ne * nc
    key = np.asarray(library["entry_key"], np.float64)
    rows = np.arange(len(key))
    order = np.lexsort((rows, key, group))
    count = np.bincount(group, minlength=n_groups).astype(np.int64)
    start = np.r_[0, np.cumsum(count[:-1])].astype(np.int64)
    ks = key[order]
    window = 1
    for s0, c0 in zip(start[count > 0], count[count > 0]):
        kg = ks[s0:s0 + c0]
        window = max(window, int(np.max(np.searchsorted(kg, kg + 2 * max_distance, side="right") - np.arange(c0))))
    return dict(near_order=order, near_start=start, near_count=count, near_key=ks,
                near_phi=np.asarray(library["entry_azimuth"], np.float64)[order], near_window=window)


# ---- frozen copies: device --------------------------------------------------------------------------------------

def _old_bsearch_unrolled(values, lo, hi, x, side, iters):
    import jax.numpy as jnp
    for _ in range(iters):
        mid = (lo + hi) // 2
        v = values[jnp.clip(mid, 0, values.shape[0] - 1)]
        go = (v < x) if side == "left" else (v <= x)
        active = lo < hi
        lo = jnp.where(active & go, mid + 1, lo)
        hi = jnp.where(active & ~go, mid, hi)
    return lo


def _old_bsearch_loop(values, lo, hi, x, side, iters):
    import jax
    import jax.numpy as jnp

    def step(_, carry):
        lo, hi = carry
        mid = (lo + hi) // 2
        v = values[jnp.clip(mid, 0, values.shape[0] - 1)]
        go = (v < x) if side == "left" else (v <= x)
        active = lo < hi
        return jnp.where(active & go, mid + 1, lo), jnp.where(active & ~go, mid, hi)
    lo, hi = jax.lax.fori_loop(0, iters, step, (lo, jnp.broadcast_to(hi, lo.shape)))
    return lo


def _old_sample_donors(lib, q, uniform):
    import jax.numpy as jnp
    a = lib.arrays
    values = jnp.stack([q["energy"], q["cosine"], q["radius"]], axis=1)
    edges = (a["edges_energy"], a["edges_cosine"], a["edges_radius"])
    idx, outside = [], jnp.zeros(values.shape[0], bool)
    for k, e in enumerate(edges):
        idx.append(jnp.clip(jnp.searchsorted(e, values[:, k], side="right") - 1, 0, e.shape[0] - 2))
        outside = outside | (values[:, k] < e[0]) | (values[:, k] > e[-1])
    ne, nc, nr = lib.shape
    flat = (idx[0] * nc + idx[1]) * nr + idx[2]
    slot = jnp.clip(jnp.searchsorted(a["disk_ids"], q["disk"]), 0, a["disk_ids"].shape[0] - 1)
    known = a["disk_ids"][slot] == q["disk"]
    occ = jnp.where(known, a["cell_table"][slot, flat], -1)
    fallback = outside | ~known | a["cell_fallback"][slot, flat]
    supported = occ >= 0
    o = jnp.maximum(occ, 0)
    start, count = a["starts"][o], a["counts"][o]
    k_neighbors = lib.radius_neighbors
    if not k_neighbors:
        draw = (uniform * count).astype(jnp.int64)
        donor = a["order"][start + draw]
    else:
        size = jnp.minimum(k_neighbors, count)
        draw = (uniform * size).astype(jnp.int64)
        plain = a["order"][start + draw]
        rr = a["entry_radius"][a["radius_order"]]
        iters = int(max(lib.meta["max_cell"], 1)).bit_length() + 1
        qr = q["radius"]
        split = _old_bsearch_unrolled(rr, start, start + count, qr, "left", iters) - start
        K = k_neighbors
        ar = jnp.arange(K)
        left = split[:, None] - K + ar
        right = split[:, None] + ar
        valid_left = left >= 0
        valid_right = right < count[:, None]
        left = jnp.maximum(left, 0)
        lv = rr[jnp.clip(start[:, None] + left, 0, rr.shape[0] - 1)]
        first = _old_bsearch_unrolled(rr, jnp.broadcast_to(start[:, None], left.shape),
                                      jnp.broadcast_to((start + count)[:, None], left.shape), lv, "left",
                                      iters) - start[:, None]
        left = first + left - jnp.maximum(first, jnp.maximum(split - K, 0)[:, None])
        pos = jnp.concatenate([left, jnp.minimum(right, count[:, None] - 1)], axis=1)
        cand = a["radius_order"][jnp.clip(start[:, None] + pos, 0, a["radius_order"].shape[0] - 1)]
        dist = jnp.abs(a["entry_radius"][cand] - qr[:, None])
        dist = jnp.where(jnp.concatenate([valid_left, valid_right], axis=1), dist, jnp.inf)
        rank = jnp.lexsort((cand, dist), axis=1)[:, :K]
        eligible = jnp.sort(jnp.take_along_axis(cand, rank, axis=1), axis=1)
        pooled = jnp.take_along_axis(eligible, jnp.minimum(draw, K - 1)[:, None], axis=1)[:, 0]
        donor = jnp.where(count <= K, plain, pooled)
    donor = jnp.where(supported & q["valid"], donor, -1)
    return donor, fallback, slot


def _old_gather_steps(lib, q, donor, slot, n_steps):
    import jax.numpy as jnp
    a = lib.arrays
    ok = donor >= 0
    d = jnp.maximum(donor, 0)
    length = jnp.where(ok, a["offsets"][d + 1] - a["offsets"][d], 0)
    end = jnp.cumsum(length)
    total = end[-1]
    i = jnp.arange(n_steps)
    row = jnp.clip(jnp.searchsorted(end, i, side="right"), 0, length.shape[0] - 1)
    valid = i < total
    src = a["offsets"][d[row]] + i - (end[row] - length[row])
    src = jnp.where(valid, src, 0)
    rel = a["step_relative_position"][src]
    dframe = a["donor_frame"][d[row]]
    delta = jnp.einsum("nij,nj->ni", dframe, rel, precision=dc._physics(dframe, rel))
    s = slot[row]
    target_xy = q["position"][row, :2] - a["origin"][s, :2]
    angle = jnp.arctan2(target_xy[:, 1], target_xy[:, 0]) - a["donor_angle"][d[row]]
    c, sn = jnp.cos(angle), jnp.sin(angle)
    x, y = delta[:, 0], delta[:, 1]
    delta = jnp.stack([c * x - sn * y, sn * x + c * y, delta[:, 2]], axis=1)
    steps = dict(valid=valid, row=row, donor=d[row], angle_c=c, angle_s=sn, source=a["step_source"][src],
                 position=q["position"][row] + delta, time=q["time"][row] + a["step_relative_time"][src],
                 energy_g4=a["step_energy_g4"][src], energy_birks=a["step_energy_birks"][src],
                 disk=a["step_disk"][src])
    return steps, jnp.maximum(total - n_steps, 0)


def _old_sample_entrants(lib, q, uniform):
    import jax.numpy as jnp
    a = lib.arrays
    pdt = a["centers"].dtype
    energy, cosine, key, phi, rho, species, psi = ec._features(q)

    def locate(edges, v):
        idx = jnp.clip(jnp.searchsorted(edges, v, side="right") - 1, 0, edges.shape[0] - 2)
        return idx, (v < edges[0]) | (v > edges[-1])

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
    g = (species * ec.FACE_GROUPS + jnp.where(inner, 1, 0)) * nd + slot
    occ = jnp.where(known, a["cell_table"][g, flat], -1)
    fallback = oe | oc | op | ~known | a["cell_fallback"][g, flat]
    d_edge = lib.meta["d_edge"]
    if d_edge > 0:
        lo, hi = a["inner"][slot].astype(jnp.float64), a["outer"][slot].astype(jnp.float64)
        edge = (q["face"] == E.FRONT) & (jnp.minimum(rho - lo, hi - rho) < d_edge) & q["valid"]
    else:
        edge = jnp.zeros(q["valid"].shape, bool)
    o = jnp.maximum(occ, 0)
    start, count = a["starts"][o], a["counts"][o]
    donor = a["order"][start + (uniform * count).astype(jnp.int64)]
    K = lib.radius_neighbors
    if K:
        draw = (uniform * K).astype(jnp.int64)
        kk = a["key_sorted"]
        iters = int(max(lib.meta["max_cell"], 1)).bit_length() + 1
        split = _old_bsearch_loop(kk, start, start + count, key, "left", iters) - start
        ar = jnp.arange(K)
        left = split[:, None] - K + ar
        right = split[:, None] + ar
        valid_left = left >= 0
        valid_right = right < count[:, None]
        left = jnp.maximum(left, 0)
        lv = kk[jnp.clip(start[:, None] + left, 0, kk.shape[0] - 1)]
        first = _old_bsearch_loop(kk, jnp.broadcast_to(start[:, None], left.shape),
                                  jnp.broadcast_to((start + count)[:, None], left.shape), lv, "left",
                                  iters) - start[:, None]
        left = first + left - jnp.maximum(first, jnp.maximum(split - K, 0)[:, None])
        pos = jnp.concatenate([left, jnp.minimum(right, count[:, None] - 1)], axis=1)
        cand = a["key_order"][jnp.clip(start[:, None] + pos, 0, a["key_order"].shape[0] - 1)]
        dist = jnp.abs(a["entry_key"][cand] - key[:, None])
        dist = jnp.where(jnp.concatenate([valid_left, valid_right], axis=1), dist, jnp.inf)
        rank = jnp.lexsort((cand, dist), axis=1)[:, :K]
        eligible = jnp.sort(jnp.take_along_axis(cand, rank, axis=1), axis=1)
        pooled = jnp.take_along_axis(eligible, jnp.minimum(draw, K - 1)[:, None], axis=1)[:, 0]
        donor = jnp.where(count <= K, donor, pooled)
    far = jnp.zeros(q["valid"].shape, bool)
    if lib.meta.get("selection") == "nearest":
        W, kq = lib.meta["window"], lib.meta["nearest_k"]
        dmax = lib.meta["max_entry_distance"]
        g5 = (g * ne + ie) * nc + ic
        g5 = jnp.clip(g5, 0, a["near_start"].shape[0] - 1)
        st5 = a["near_start"][g5]
        ct5 = jnp.where(known, a["near_count"][g5], 0)
        nk = a["near_key"]
        iters = int(max(lib.meta["max_group"], 1)).bit_length() + 1
        lo = _old_bsearch_loop(nk, st5, st5 + ct5, key - dmax, "left", iters)
        hi = _old_bsearch_loop(nk, st5, st5 + ct5, key + dmax, "right", iters)
        idx = lo[:, None] + jnp.arange(W)
        inwin = idx < hi[:, None]
        ci = jnp.clip(idx, 0, nk.shape[0] - 1)
        dphi = phi[:, None] - a["near_phi"][ci]
        dphi = dphi - jnp.round(dphi / jnp.pi) * jnp.pi
        dk = nk[ci]
        kk_, rr = key[:, None], rho[:, None]
        d2 = jnp.where(inner[:, None], (kk_ - dk) ** 2 + (rr * dphi) ** 2,
                       kk_ * kk_ + dk * dk - 2.0 * kk_ * dk * jnp.cos(dphi))
        d2 = jnp.where(inwin, jnp.maximum(d2, 0.0), jnp.inf)
        rows = a["near_order"][ci]
        if kq == 1 and lib.meta.get("nearest_argmin", True):
            d2c = jnp.min(d2, axis=1)
            tie = (d2 == d2c[:, None]) & inwin
            nearest = jnp.min(jnp.where(tie, rows, jnp.iinfo(rows.dtype).max), axis=1)
            pick = jnp.zeros_like(ct5)
        else:
            rank = jnp.lexsort((rows, d2), axis=1)
            m = jnp.minimum(kq, ct5)
            pick = jnp.minimum((uniform * m).astype(jnp.int64), jnp.maximum(m - 1, 0))
            chosen = jnp.take_along_axis(rank, jnp.minimum(pick, W - 1)[:, None], axis=1)[:, 0]
            d2c = jnp.take_along_axis(d2, chosen[:, None], axis=1)[:, 0]
            nearest = jnp.take_along_axis(rows, chosen[:, None], axis=1)[:, 0]
        nearest = jnp.clip(nearest, 0, a["near_order"].shape[0] - 1)
        far = (~(d2c <= dmax * dmax) | (pick >= W) | (ct5 == 0)) & q["valid"]
        if lib.meta["far"] == "cell":
            donor = jnp.where(far, donor, nearest)
            fallback = jnp.where(far, fallback, oe | oc | op | ~known)
        else:
            donor = nearest
            fallback = oe | oc | op | ~known
            edge = edge | far
    donor = jnp.where((occ >= 0) & q["valid"] & ~edge, donor, -1)
    position = a["origin"][slot] + q["local_position"].astype(pdt)
    return donor, fallback & q["valid"], edge, slot, position, far


# ---- synthetic libraries ----------------------------------------------------------------------------------------

def _directions(rng, n):
    d = rng.normal(size=(n, 3))
    d[:, 2] = np.abs(d[:, 2]) + .1
    return d


def _shower_library(rng, n=300):
    binning = L.Binning()
    energy = rng.uniform(1.0, 109.0, n)
    keep = energy < 95.0                                          # the top energy bin stays empty: fallbacks
    energy = np.where(keep, energy, 60.0)
    cosine = rng.uniform(0.0, 1.0, n)
    radius = rng.integers(0, 20, n) * 50.0                       # repeated radii: ties in the radius pool
    cell, outside = L.cells(energy, cosine, radius, binning)
    lengths = rng.integers(0, 4, n)
    m = int(lengths.sum())
    e, c, r = binning.arrays()
    return dict(entry_energy=energy, entry_cosine=cosine, entry_radius=radius, entry_disk=rng.integers(0, 2, n),
                entry_cell=cell, entry_outside_bins=outside, entry_direction=_directions(rng, n),
                entry_position=rng.normal(size=(n, 3)) * 300, offsets=np.r_[0, np.cumsum(lengths)].astype(np.int64),
                step_relative_position=rng.normal(size=(m, 3)) * 20, step_relative_time=rng.uniform(0, 5, m),
                step_energy_g4=rng.uniform(0, 10, m), step_energy_birks=rng.uniform(0, 10, m),
                step_crystal=rng.integers(0, 50, m), step_disk=rng.integers(0, 2, m),
                bins_energy=e, bins_cosine=c, bins_radius=r)


def _shower_queries(rng, n=400):
    radius = np.r_[rng.integers(-1, 22, n - 4) * 50.0 + rng.choice([0.0, 25.0], n - 4), [0.0, 1000.0, 1000.5, 999.9]]
    return dict(energy=np.r_[rng.uniform(-5.0, 115.0, n - 4), [110.0, 110.0, 50.0, 0.0]],
                cosine=np.r_[rng.uniform(0.0, 1.0, n - 4), [1.000001, 1.0, 0.4, 0.0]], radius=radius,
                disk=np.r_[rng.integers(0, 3, n - 4), [0, 1, 0, 1]], direction=_directions(rng, n),
                position=rng.normal(size=(n, 3)) * 300, time=rng.uniform(0, 100, n))


def _momenta(rng, face, n):
    p = rng.uniform(5.0, 115.0, n)
    v = rng.normal(size=(n, 3))
    v[:, 2] = np.where(face == E.FRONT, np.abs(v[:, 2]) + .2, v[:, 2])
    return v / np.linalg.norm(v, axis=1)[:, None] * p[:, None]


def _entrant_states(rng, n):
    face = rng.choice([E.FRONT, E.INNER], n, p=[.7, .3])
    phi = rng.uniform(-np.pi, np.pi, n)
    rho = np.where(face == E.FRONT, np.round(rng.uniform(300.0, 1000.0, n) / 25) * 25, 374.0)
    z = np.where(face == E.INNER, np.round(rng.uniform(-220.0, 220.0, n) / 25) * 25, 0.0)
    position = np.column_stack((rho * np.cos(phi), rho * np.sin(phi), z))
    return dict(face=face, pdg=rng.choice([11, -11, 22, 2212], n, p=[.6, .1, .25, .05]), disk=rng.integers(0, 2, n),
                local_position=position, local_momentum=_momenta(rng, face, n), time=rng.uniform(0, 100, n))


def _entrant_library(rng, n=500):
    s = _entrant_states(rng, n)
    binning = E.Binning()
    energy, cosine, key, phi = E.entry_features(s["face"], s["local_position"], s["local_momentum"], s["pdg"])
    cell, outside = E.cells(s["face"], energy, cosine, key, binning)
    lengths = rng.integers(0, 4, n)
    m = int(lengths.sum())
    e, c, r, z = binning.arrays()
    lib = dict(entry_species=E.species_code(s["pdg"]), entry_face=s["face"], entry_disk=s["disk"],
               entry_energy=energy, entry_cosine=cosine, entry_key=key, entry_azimuth=phi, entry_cell=cell,
               entry_outside_bins=outside, entry_psi=E.transverse_angle(s["local_position"], s["local_momentum"]),
               offsets=np.r_[0, np.cumsum(lengths)].astype(np.int64),
               step_relative_position=rng.normal(size=(m, 3)) * 20, step_relative_time=rng.uniform(0, 5, m),
               step_energy_g4=rng.uniform(0, 10, m), step_energy_birks=rng.uniform(0, 10, m),
               step_crystal=rng.integers(0, 50, m), step_disk=rng.integers(0, 2, m),
               bins_energy=e, bins_cosine=c, bins_front_radius=r, bins_inner_depth=z,
               geometry_disk_disk=np.array([0, 1]))
    for k, axis in enumerate("xyz"):
        lib["geometry_disk_origin_" + axis] = np.array([0.0, 700.0]) if axis == "z" else np.zeros(2)
        for coord in "xyz":
            lib["geometry_disk_axis_" + axis + "_" + coord] = np.full(2, float(axis == coord))
    return lib


# ---- host -------------------------------------------------------------------------------------------------------

def test_frame_and_cells_as_before():
    rng = np.random.default_rng(1)
    d = np.r_[_directions(rng, 200), [[0, 0, 1.0], [1.0, 0, 0], [0, .5, -2.0]]]
    np.testing.assert_array_equal(L.frame(d), _old_frame(d))
    q = _shower_queries(rng)
    for new, old in zip(L.cells(q["energy"], q["cosine"], q["radius"], L.Binning()),
                        _old_cells(q["energy"], q["cosine"], q["radius"], L.Binning())):
        np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize("neighbors", (0, 1, 3, 8))
def test_library_sample_draws_as_before(neighbors):
    rng = np.random.default_rng(2)
    library, queries = _shower_library(rng), _shower_queries(rng)
    new = L.sample(library, queries, np.random.default_rng(3), radius_neighbors=neighbors)
    old = _old_library_draw(library, queries, np.random.default_rng(3), neighbors)
    for k, v in old.items():
        np.testing.assert_array_equal(new[k], v, err_msg=k)
        assert new[k].dtype == v.dtype, k
    rows = np.flatnonzero(old["supported"])
    assert len(rows) and not old["supported"].all() and old["fallback"].any() and not old["fallback"].all()


def test_radius_pool_as_before():
    rng = np.random.default_rng(4)
    radius = rng.integers(0, 12, 137).astype(float)
    rows = np.sort(rng.choice(len(radius), size=91, replace=False))
    query = np.r_[np.arange(-1., 14., .5), rng.uniform(-5, 20, 100)]
    for k in (1, 2, 8, 17):
        np.testing.assert_array_equal(L._radius_pool(rows, radius, query, k), _old_radius_pool(rows, radius, query, k))


ENTRANT_CASES = [dict(), dict(key_neighbors=3), dict(psi_bins=E.PSI_BINS_15), dict(selection="nearest"),
                 dict(selection="nearest", nearest_k=3, far="cell", key_neighbors=2, max_entry_distance=60.0),
                 dict(entry_neighbors=2, max_entry_distance=40.0), dict(entry_neighbors=1),
                 dict(max_energy_deviation=0.1)]


@pytest.mark.parametrize("options", ENTRANT_CASES)
def test_entrant_sample_draws_as_before(options):
    rng = np.random.default_rng(5)
    library, queries = _entrant_library(rng), _entrant_states(rng, 400)
    new = E.sample(library, queries, np.random.default_rng(6), **options)
    old = _old_entrant_draw(library, queries, np.random.default_rng(6), **options)
    for k, v in old.items():
        np.testing.assert_array_equal(new[k], v, err_msg=k)
        assert new[k].dtype == v.dtype, k
    assert old["supported"].any()


@pytest.mark.parametrize("k", (1, 3, 40))
def test_nearest_entries_as_before(k):
    rng = np.random.default_rng(7)
    rows = np.sort(rng.choice(500, 30, replace=False))
    dk, dp = np.round(rng.uniform(350, 700, 30) / 10) * 10, rng.uniform(-np.pi, np.pi, 30)
    qk, qp, u = np.round(rng.uniform(350, 700, 300) / 10) * 10, rng.uniform(-np.pi, np.pi, 300), rng.random(300)
    for face in (E.FRONT, E.INNER):
        new = E.nearest_entries(face, qk, qp, qk, rows, dk, dp, k, u, chunk=7 * 30)
        old = _old_nearest_entries(face, qk, qp, qk, rows, dk, dp, k, u, chunk=7 * 30)
        for a, b in zip(new, old):
            np.testing.assert_array_equal(a, b)


def test_device_host_tables_as_before():
    rng = np.random.default_rng(8)
    library = _shower_library(rng)
    for disks in (np.array([0, 1]), np.array([0, 1, 2])):        # disk 2: no entries
        for a, b in zip(dc._nearest_cell_table(library, disks, L.Binning()),
                        _old_nearest_cell_table(library, disks, L.Binning())):
            np.testing.assert_array_equal(a, b)
            assert np.asarray(a).dtype == np.asarray(b).dtype
    library = _entrant_library(rng)
    disks = np.array([0, 1])
    for psi in (None, tuple(float(v) for v in E.PSI_BINS_15)):
        new, old = ec._cell_tables(library, disks, psi), _old_cell_tables(library, disks, psi)
        for a, b in zip(new, old):
            np.testing.assert_array_equal(a, b)
            assert np.asarray(a).dtype == np.asarray(b).dtype
    shape = old[-1]
    for dmax in (20.0, 75.0):
        new, old = ec._nearest_tables(library, disks, shape, dmax), _old_nearest_tables(library, disks, shape, dmax)
        assert new.keys() == old.keys()
        for k in old:
            np.testing.assert_array_equal(new[k], old[k], err_msg=k)
            assert np.asarray(new[k]).dtype == np.asarray(old[k]).dtype, k


# ---- device -----------------------------------------------------------------------------------------------------

def _shower_device(jnp, library, neighbors, dtype):
    disk_ids = np.array([0, 1])
    table, fallback, order, starts, counts, shape = dc._nearest_cell_table(library, disk_ids, L.Binning())
    radius = np.asarray(library["entry_radius"], np.float64)
    radius_order = np.concatenate([order[s:s + c][np.argsort(radius[order[s:s + c]], kind="stable")]
                                   for s, c in zip(starts, counts)])
    e, c, r = L.Binning().arrays()
    a = dict(edges_energy=e, edges_cosine=c, edges_radius=r, disk_ids=disk_ids, cell_table=table,
             cell_fallback=fallback, order=order, starts=starts, counts=counts, radius_order=radius_order,
             entry_radius=radius, offsets=library["offsets"], donor_frame=L.frame(library["entry_direction"]),
             donor_angle=np.arctan2(library["entry_position"][:, 1], library["entry_position"][:, 0]),
             step_relative_position=library["step_relative_position"],
             step_relative_time=library["step_relative_time"], step_energy_g4=library["step_energy_g4"],
             step_energy_birks=library["step_energy_birks"], step_disk=library["step_disk"],
             step_source=np.arange(len(library["step_disk"])), origin=np.array([[0.0, 0, 0], [0.0, 0, 700.0]]))
    for k in ("donor_frame", "donor_angle", "step_relative_position", "origin"):
        a[k] = np.asarray(a[k], dtype)
    return dc.DeviceLibrary({k: jnp.asarray(v) for k, v in a.items()}, shape, neighbors, "crystal", 1, 1.0,
                            dict(max_cell=int(counts.max())))


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
@pytest.mark.parametrize("neighbors", (0, 3))
def test_device_shower_draw_and_gather_as_before(jnp, neighbors, dtype):
    import jax
    rng = np.random.default_rng(9)
    library, queries = _shower_library(rng), _shower_queries(rng, 256)
    lib = _shower_device(jnp, library, neighbors, dtype)
    q = {k: jnp.asarray(v) for k, v in queries.items() if k != "direction"}
    q["position"] = q["position"].astype(dtype)
    q["valid"] = jnp.asarray(np.arange(256) < 250)
    u = jnp.asarray(rng.random(256))
    for n_steps in (2048, 64):                                  # 64: overflow
        def new(q, u):
            donor, fallback, slot = dc.sample_donors(lib, q, u)
            return (donor, fallback, slot), dc.gather_steps(lib, q, donor, slot, n_steps)

        def old(q, u):
            donor, fallback, slot = _old_sample_donors(lib, q, u)
            return (donor, fallback, slot), _old_gather_steps(lib, q, donor, slot, n_steps)
        for run_new, run_old in ((new, old), (jax.jit(new), jax.jit(old))):
            a, b = run_new(q, u), run_old(q, u)
            for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
                assert x.dtype == y.dtype
                np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def _entrant_device(jnp, library, *, neighbors=0, psi_bins=None, selection="cell", nearest_k=1, dmax=20.0, far="g4",
                    d_edge=0.0, argmin=True, dtype=np.float64):
    disk_ids = np.array([0, 1])
    table, fallback, order, starts, counts, shape = ec._cell_tables(library, disk_ids, psi_bins)
    key = np.asarray(library["entry_key"], np.float64)
    key_order = np.concatenate([order[s:s + n][np.argsort(key[order[s:s + n]], kind="stable")]
                                for s, n in zip(starts, counts)])
    e, c, r, z = ec._edges(library)
    a = dict(edges_energy=e, edges_cosine=c, edges_front_radius=r, edges_inner_depth=z,
             edges_psi=np.asarray(psi_bins if psi_bins is not None else (-np.pi, np.pi), np.float64),
             disk_ids=disk_ids, cell_table=table, cell_fallback=fallback, order=order, starts=starts, counts=counts,
             key_order=key_order, entry_key=key, key_sorted=key[key_order], origin=np.zeros((2, 3), dtype),
             centers=np.zeros((1, 3), dtype), inner=np.full(2, 340.0, dtype), outer=np.full(2, 700.0, dtype))
    meta = dict(max_cell=int(counts.max()), d_edge=d_edge, psi_bins=psi_bins, selection=selection,
                nearest_k=nearest_k, max_entry_distance=dmax, far=far, nearest_argmin=argmin, library="entrants")
    if selection == "nearest":
        a.update(ec._nearest_tables(library, disk_ids, shape, dmax))
        meta.update(max_group=int(a["near_count"].max(initial=0)), window=int(a.pop("near_window")))
    return dc.DeviceLibrary({k: jnp.asarray(v) for k, v in a.items()}, shape, neighbors, "crystal", 1, 1.0, meta)


DEVICE_ENTRANT_CASES = [dict(), dict(neighbors=3, d_edge=10.0), dict(psi_bins=tuple(float(v) for v in E.PSI_BINS_15)),
                        dict(selection="nearest"), dict(selection="nearest", argmin=False),
                        dict(selection="nearest", nearest_k=3, far="cell", dmax=60.0, neighbors=2),
                        dict(selection="nearest", dtype=np.float32)]


@pytest.mark.parametrize("options", DEVICE_ENTRANT_CASES)
def test_device_entrant_draw_as_before(jnp, options):
    import jax
    rng = np.random.default_rng(10)
    library = _entrant_library(rng)
    lib = _entrant_device(jnp, library, **options)
    states = _entrant_states(rng, 300)
    states["disk"][:5] = 2                                       # an unknown disk
    q = {k: jnp.asarray(v) for k, v in states.items()}
    q["valid"] = jnp.asarray(np.arange(300) < 290)
    u = jnp.asarray(rng.random(300))
    new = jax.jit(lambda q, u: ec.sample_entrants(lib, q, u, return_far=True))
    old = jax.jit(lambda q, u: _old_sample_entrants(lib, q, u))
    for x, y in zip(new(q, u), old(q, u)):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    for x, y in zip(ec.sample_entrants(lib, q, u, return_far=True), _old_sample_entrants(lib, q, u)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("fraction", [1, 8, 10**6])
@pytest.mark.parametrize("dmax", [5.0, 60.0])
def test_far_only_key_pool_is_the_pool_over_every_row(jnp, monkeypatch, fraction, dmax):
    """Nearest rule with far = "cell": the K-pool runs only on the far entrants (a gathered block, or every row when
    the block is too small); the donors are those of the pool over every row (the old sampler), in both dtypes."""
    import jax
    monkeypatch.setattr(ec, "FAR_POOL_FRACTION", fraction)
    rng = np.random.default_rng(12)
    library = _entrant_library(rng)
    states = _entrant_states(rng, 600)
    q = {k: jnp.asarray(v) for k, v in states.items()}
    q["valid"] = jnp.asarray(np.arange(600) < 590)
    u = jnp.asarray(rng.random(600))
    for dtype in (np.float64, np.float32):
        lib = _entrant_device(jnp, library, selection="nearest", nearest_k=3, far="cell", dmax=dmax, neighbors=2,
                              dtype=dtype)
        new = jax.jit(lambda q, u, lib=lib: ec.sample_entrants(lib, q, u, return_far=True))(q, u)
        old = jax.jit(lambda q, u, lib=lib: _old_sample_entrants(lib, q, u))(q, u)
        for x, y in zip(new, old):
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        assert np.asarray(new[-1]).sum() > 0                   # some far entrants take the cell draw


@pytest.mark.parametrize("fraction,n_need", [(8, 40), (8, 75), (8, 76), (8, 300), (1, 300)])
def test_far_kpool_block_and_fallback(jnp, monkeypatch, fraction, n_need):
    """_far_kpool: the gathered block (at most 1 / FAR_POOL_FRACTION of the rows, here 75 of 600), the every-row
    fallback (more rows) and the static every-row path (block not smaller than the rows) all give the pool's value on
    the rows that need it and leave the others."""
    import jax
    monkeypatch.setattr(ec, "FAR_POOL_FRACTION", fraction)
    rng = np.random.default_rng(14)
    m = 600
    start, count = jnp.asarray(rng.integers(0, 1000, m)), jnp.asarray(rng.integers(1, 50, m))
    key, draw = jnp.asarray(rng.random(m)), jnp.asarray(rng.integers(0, 5, m))
    donor = jnp.asarray(rng.integers(0, 10**6, m))
    need = np.zeros(m, bool)
    need[rng.choice(m, n_need, replace=False)] = True

    def kpool(st, ct, kq, dr):                             # row by row, as key_pool_jax
        return st * 7 + ct * 3 + dr + (kq * 1000).astype(st.dtype)
    got = jax.jit(lambda nd: ec._far_kpool(kpool, draw, donor, nd, start, count, key))(jnp.asarray(need))
    want = np.where(need, np.asarray(kpool(start, count, key, draw)), np.asarray(donor))
    np.testing.assert_array_equal(np.asarray(got), want)
