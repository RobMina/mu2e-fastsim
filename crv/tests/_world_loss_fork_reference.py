"""Reference: crv's former world_loss (crvfastsim.transport at 43bd9aa0, a fork of the core world_loss kept for its draw
order), verbatim except for module prefixes. The draw-order tests compare the library world_loss with it."""
import numpy as np

from crvfastsim import transport as T
from mu2efastsim import eloss, materials
from mu2efastsim import transport as core_tr
from mu2efastsim import world as world_mod


def world_loss(rng, o, d, p, world, edges=None):  # crvfastsim.transport.world_loss at 43bd9aa0, verbatim
    """Material between o and the MSC plane: (|p| at the plane, total x/X0, survived?, x/X0 per height band,
    path distance from each band's centre to the plane).

    Loss per material is integrated in slices (slab_loss); materials without constants are treated as concrete. Bands
    in height (BAND_EDGES_Y) locate where the scattering happens, so the lateral spread at the plane uses the right
    lever arm (concrete 1-3 m above the CRV scatters with a short arm; the air above it with a long one).
    """
    edges = T.BAND_EDGES_Y if edges is None else edges
    L = (o[:, 1] - edges[-1]) / -d[:, 1]
    nb = len(edges) - 1
    band_xx0 = np.zeros((len(p), nb))
    band_h = np.zeros((len(p), nb))
    loss = np.zeros(len(p))
    x0_air = eloss.radiation_length_mm(materials.AIR)
    for k in range(nb):
        y_top, y_bot = edges[k], edges[k + 1]
        s_top = np.clip((o[:, 1] - y_top) / -d[:, 1], 0, L)
        s_bot = np.clip((o[:, 1] - y_bot) / -d[:, 1], 0, L)
        seg = s_bot - s_top
        if not (seg > 0).any():
            continue
        if isinstance(world, core_tr.BandedWorld):   # pre-banded grid (same columns, vectorised over pieces)
            band_pieces = world.band(k)
        else:
            band_pieces = [q for q in world if q[3][1] >= y_bot and q[2][1] <= y_top]
        act = np.flatnonzero(seg > 0)
        col = {} if not len(band_pieces) else {
            k: np.bincount(act, weights=v, minlength=len(p))
            for k, v in world_mod.column(band_pieces, (o + d * s_top[:, None])[act], d[act], seg[act]).items()}
        solid = np.zeros(len(p))
        order = world.mat_order[k] if hasattr(world, "mat_order") else list(col)   # the piece list's order: same draws
        for name, c in ((m, col[m]) for m in order if m in col):
            if not c.any():
                continue
            mat = materials.BY_NAME.get(name, materials.CONCRETE_MARS)
            hit = np.flatnonzero(c > 0)
            loss[hit] += core_tr.slab_loss(rng, mat, core_tr._p_after(p[hit], loss[hit]), c[hit])
            band_xx0[:, k] += c / eloss.radiation_length_mm(mat)
            solid += c
        air = np.clip(seg - solid, 0, None)
        loss += eloss.dedx_restricted(materials.AIR, np.maximum(core_tr._p_after(p, loss), 1.0), 1e9) * air
        band_xx0[:, k] += air / x0_air
        band_h[:, k] = L - 0.5 * (s_top + s_bot)
    tk = np.sqrt(p ** 2 + eloss.MMU ** 2) - eloss.MMU - loss
    p_plane = core_tr._p_after(p, loss)
    return p_plane, band_xx0.sum(1), tk > 0.5, band_xx0, band_h
