"""Opt-in device twin of :func:`calofastsim.showers.handoff.disk_front`: helix steps to the calorimeter disk front.

From device electron states (e.g. the tracker transport's exit states) to the first forward crossing of a disk front
plane inside that disk's annulus, with the same midpoint-field helix steps as the host adapter (vacuum, no
material, first passage only): hepsimkernels.ehelix_jax.propagate_to_planes with the disk fronts as annular planes.
All lanes step together in one ``lax.while_loop``; lanes that found a disk, left the radial limit, passed the last
front or used the path limit stop. Output feeds :func:`calofastsim.device_chain`.
"""
from __future__ import annotations

import numpy as np

ME = .51099895
C_MM_NS = 299.792458


def disk_geometry(library, dtype=np.float64):
    """Front-plane z, origins, inner and outer radii per disk, from a shower library's saved geometry."""
    disk_ids = np.asarray(library["geometry_disk_disk"])
    origin = np.column_stack([library["geometry_disk_origin_" + a] for a in "xyz"])
    axis = np.column_stack([library["geometry_disk_axis_z_" + a] for a in "xyz"])
    if not np.allclose(axis, (0, 0, 1)):
        raise ValueError("adapter requires z-aligned disks")
    fronts = []
    for disk in disk_ids:
        vd = np.flatnonzero(library["geometry_vd_id"] == 73 + 2 * disk)
        if len(vd) != 1:
            raise ValueError("one front VD per disk is required")
        fronts.append(library["geometry_vd_position_z"][vd[0]])
    return dict(disk_ids=disk_ids, front=np.asarray(fronts, dtype), origin=origin.astype(dtype),
                inner=np.asarray(library["geometry_disk_size_x"], dtype),
                outer=np.asarray(library["geometry_disk_size_y"], dtype))


def disk_front(maps, geo, x, u, kinetic_energy, time, active, *, step_mm=10.0, path_limit_mm=30000.0,
               radius_limit_mm=1000.0, max_steps=None):
    """Device disk-front states. ``maps``: device field maps (``beamfastsim.target_geometry_jax.device_maps``) or a
    constant field 3-vector [T];
    ``geo``: :func:`disk_geometry`; x, u (unit), kinetic energy [MeV], time [ns]: device arrays; ``active``: lanes to
    step. ``max_steps`` caps the helix steps (default: the path limit over the step). Returns a dict of per-lane
    arrays: ``found``, ``disk``, ``position``, ``direction``, ``energy`` (total), ``cosine``, ``radius``, ``time``,
    ``path`` (meaningful where ``found``), and the loop's ``iterations``."""
    import jax.numpy as jnp
    from hepsimkernels import ehelix_jax as HJ
    dt = x.dtype
    front = jnp.asarray(geo["front"], dt)
    origin = jnp.asarray(geo["origin"], dt)
    disk_ids = jnp.asarray(geo["disk_ids"])
    T = kinetic_energy.astype(dt)
    p = jnp.sqrt(T * (T + 2 * ME))
    speed = C_MM_NS * p / (T + ME)
    steps = int(np.ceil(path_limit_mm / step_mm)) + 1 if max_steps is None else int(max_steps)

    if isinstance(maps, (tuple, list)):
        from beamfastsim import target_geometry_jax as TG

        def field(pos):
            return TG.field(maps, None, pos)
    else:
        field = jnp.asarray(maps, dt)

    s = HJ.propagate_to_planes(field, x, u, p, -1.0, front, origin, geo["inner"], geo["outer"], active,
                               step_mm=step_mm, path_limit_mm=path_limit_mm, radius_limit_mm=radius_limit_mm,
                               max_steps=steps, speed=speed, t0=time)
    found = s["found"]
    d = jnp.maximum(s["plane"], 0)
    return dict(found=found, disk=disk_ids[d], position=s["position"], direction=s["direction"], energy=T + ME,
                path=s["path"], iterations=s["iterations"], cosine=jnp.clip(s["direction"][:, 2], 0, 1),
                radius=jnp.linalg.norm(s["position"][:, :2] - origin[d, :2], axis=1), time=s["time"])
