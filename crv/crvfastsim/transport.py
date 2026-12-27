"""Tier-1a muon transport (stage A): straight lines from the CRY primaries to the CRV bars, Geant4-matched energy loss.

Stage A world: air everywhere outside the CRV (no building, overburden, aluminium sheets or strongbacks, no multiple
scattering). It is the first rung of V1: where it agrees with G4 the CRV-internal physics is right; where it fails
(muons through concrete or overburden, about 5 %) the missing world material is the reason. Stage B adds the material.

Per primary muon (vectorised over all muons of a file):
  1. crossings of the straight line with the 576 bars (crossings.crossings), ordered by path parameter;
  2. |p| at each bar entry from remaining kinetic energy after air, passive-material and earlier bar losses;
  3. per bar: sampled restricted loss (eloss.sample_loss), visible energy with Birks (eloss.birks); start time from
     the path length at the muon's speed.
Output rows follow the CrvStep-table columns (tables.py) so v1compare reads them unchanged.
"""
import numpy as np
import pandas as pd

from mu2efastsim import eloss, materials, muon_corrections as MUC
from mu2efastsim import world as world_mod
from mu2efastsim import transport as core_tr
from mu2efastsim.transport import msc_to_plane, slab_loss  # noqa: F401  (shared pieces; re-exported)

from . import crossings, geometry as G, tables
from .keyed import draw as _draw, normals as _normals
from .tables import primary_muons

C_MM_PER_NS = 299.792458
TAGGER_FIRST_BAR = 512
Y_MSC_PLANE = 4720.0   # mm: just above the highest bar top (taggers, L3 top at 4719.2); MSC is applied up to here

# world material is traced only for muons whose straight line reaches the plane within this margin of the CRV footprint
# (MSC moves a track at most ~1 m at the plane, p99.9 at 0.2 GeV/c through 1 m of concrete); others cannot hit a bar
CRV_FOOTPRINT_MARGIN = 1500.0


def msc_plane(geom):
    """MSC plane height of a CRV geometry: Y_MSC_PLANE for the extracted CRV (bit-identical), else 0.8 mm above the
    highest bar top (the extracted plane's margin), rounded up to 1 mm. A moved geometry (align) takes the plane of its
    nominal geometry (transport's ``reference``), so moving bars never moves the plane."""
    top = float(G.bounds(geom)[1][:, 1].max())
    if abs(top - 4719.2) < 0.05:
        return Y_MSC_PLANE
    return float(np.ceil(top + 0.8))


def band_edges(y_plane):
    """World height bands above the MSC plane: the extracted bands (15.4 m .. 5 m) with the lower edges below the
    plane dropped and the plane as the last edge (extracted: BAND_EDGES_Y unchanged)."""
    e = BAND_EDGES_Y[:-1]
    e = e[e > y_plane + 1.0]
    return np.r_[e, y_plane]


def near_crv_box(o, d, geom, margin=CRV_FOOTPRINT_MARGIN):
    """Downward tracks whose straight line enters the CRV's 3D bounding box grown by `margin` (CRVs with side walls:
    a steep muon can cross the MSC plane far outside the x-z footprint and still reach a wall below it)."""
    blo, bhi = G.bounds(geom)
    lo, hi = blo.min(0) - margin, bhi.max(0) + margin
    t_in, t_out = crossings.slab_crossings(o, d, lo[None, :], hi[None, :])
    return (d[:, 1] < 0) & (t_out[:, 0] > np.maximum(t_in[:, 0], 0.0))


def near_crv(o, d, geom, margin=CRV_FOOTPRINT_MARGIN, y_plane=None):
    """Downward tracks whose straight line crosses the MSC plane within `margin` of the bars' x-z footprint."""
    y_plane = Y_MSC_PLANE if y_plane is None else y_plane
    blo, bhi = G.bounds(geom)
    lo, hi = blo.min(0), bhi.max(0)
    down = d[:, 1] < 0
    L = np.where(down, (o[:, 1] - y_plane) / -np.where(down, d[:, 1], -1.0), 0.0)
    x = o[:, 0] + d[:, 0] * L
    z = o[:, 2] + d[:, 2] * L
    return down & (x > lo[0] - margin) & (x < hi[0] + margin) & (z > lo[2] - margin) & (z < hi[2] + margin)


BAND_EDGES_Y = np.array([15400.0, 12000.0, 10000.0, 9000.0, 8000.0, 7000.0, 6000.0, 5500.0, 5000.0, Y_MSC_PLANE])


def world_loss(rng, o, d, p, world, edges=None):
    """Material between o and the MSC plane (mu2efastsim.transport.world_loss with the CRV bands BAND_EDGES_Y by default):
    (|p| at the plane, total x/X0, survived?, x/X0 per height band, path distance from each band's centre to the plane).
    A banded_world draws its materials in the piece list's order (mat_order), so both give the same steps for a seed."""
    return core_tr.world_loss(rng, o, d, p, world, BAND_EDGES_Y if edges is None else edges, **_world_kw())


def _world_kw():
    """world_loss keywords: none with the muon dE/dx corrections off (the call as before), else corrections=True."""
    if not MUC.flag():
        return {}
    MUC.require(core_tr.world_loss, "the CRV world above the MSC plane")
    return {"corrections": True}


def _slab(rng, mat, p, length, on):
    """slab_loss with the muon dE/dx corrections (charge-blind) when on; off, the call as before."""
    if not on:
        return slab_loss(rng, mat, p, length)
    MUC.require(core_tr.slab_loss, "the CRV world slabs")
    return slab_loss(rng, mat, p, length, corrections=True)


def _range(mat, p, length, g, on):
    """The absorber range-table loss (transport.range_loss) with the corrected range table when on."""
    if not on:
        return _range_loss(mat, p, length) if g is None else _range_loss(mat, p, length, g)
    MUC.require(core_tr.range_loss, "the CRV absorber range-out")
    return _range_loss(mat, p, length, g, corrections=True)


def all_primary_muons(gen):
    """Every generated muon, one row per muon, ordered by event and gen index, with `mukey` = its SimParticle key:
    1 for the first muon of an event (as primary_muons gives), 2, 3, ... for further muons of the same event."""
    mu = gen[gen.pdg.abs() == tables.PRIMARY_MUON_PDG]
    order = [c for c in tables.KEY + ["idx"] if c in mu.columns]
    mu = mu.sort_values(order, kind="stable").reset_index(drop=True)
    mu["mukey"] = mu.groupby(tables.KEY, sort=False).cumcount().to_numpy() + 1
    return mu


def absorber_slabs(gdml_path, prefix=("CRSAbsorber", "CRSAluminumSheet")):
    """The CRV aluminium inside the module stack as axis-aligned boxes (lo [n, 3], hi [n, 3]) and their material, from
    the GDML world: the absorber sheets between scintillator layers (CRSAbsorber_<sector>_<module>_<gap>, 9.5 mm) and
    the module skins (CRSAluminumSheet_<sector>_<module>_<0 bottom 12.7 mm | 1 top 3.2 mm>); 44 mm of Al on a vertical
    path through EX. They sit below Y_MSC_PLANE, so the stage-C world column (which stops at the plane) never sees them."""
    names = []
    pieces = world_mod.load(gdml_path, y_min=0.0, names=names)
    sel = [(p[2], p[3], p[0]) for n, p in zip(names, pieces) if n.startswith(tuple(np.atleast_1d(prefix)))]
    if not sel:
        raise ValueError(f"no {prefix} pieces in {gdml_path}")
    mats = {m for _, _, m in sel}
    if len(mats) != 1:
        raise ValueError(f"absorbers of several materials: {mats}")
    return np.array([a for a, _, _ in sel]), np.array([b for _, b, _ in sel]), mats.pop()


def load_world(gdml_path, banded=True, y_plane=Y_MSC_PLANE):
    """(stage-C world above the MSC plane without the bars, CRV aluminium slabs) from one GDML parse. banded: the world
    as a core BandedWorld (grid per height band; same columns and steps as the piece list, ~5x faster transport).
    y_plane: the geometry's MSC plane (msc_plane(geom); the CRV aluminium is read from every height)."""
    names = []
    pieces = world_mod.load(gdml_path, y_min=min(0.0, y_plane - 6000.0), names=names)
    world = [q for q in pieces if q[3][1] >= y_plane and q[0] != "G4_POLYSTYRENE"]
    sel = [(q[2], q[3], q[0]) for n, q in zip(names, pieces) if n.startswith(("CRSAbsorber", "CRSAluminumSheet"))]
    ab = None
    if sel:
        mats = {m for _, _, m in sel}
        if len(mats) != 1:
            raise ValueError(f"absorbers of several materials: {mats}")
        ab = (np.array([a for a, _, _ in sel]), np.array([b for _, b, _ in sel]), mats.pop())
    return (banded_world(world, band_edges(y_plane)) if banded else world), ab


def load_below(gdml_path, geom, y_plane=None, margin=2000.0):
    """world.PieceSet (grid) of the material below the MSC plane inside the CRV's box (+ margin), bars excluded: the
    detector, DS, shielding and CRV aluminium a muon crosses before or between the bars of a CRV that wraps the DS
    (Run 1A/Run 2), and with a large margin (RunConfig.below_margin) the hall walls and dirt in front of the side walls. Materials without constants (StrawGas, Inconel718, ... ~1 % of the pieces, inside the DS) are
    treated as concrete by the loss, as in world_loss."""
    y_plane = msc_plane(geom) if y_plane is None else y_plane
    lo = (geom.center - geom.halflen).min(0) - margin
    hi = (geom.center + geom.halflen).max(0) + margin
    pieces = world_mod.load(gdml_path, y_min=lo[1])
    keep = [q for q in pieces if q[0] != "G4_POLYSTYRENE" and q[2][1] < y_plane and (q[3] > lo).all() and (q[2] < hi).all()]
    return world_mod.PieceSet(keep).build_grid(250.0)


def banded_world(world, edges=None):
    """core BandedWorld of a stage-C piece list, with each band's materials in first-appearance order (mat_order =
    core first_appearance_order, one list per band of `edges`), the order the piece-list path draws its slab losses in,
    so both give the same steps for a seed. Call world_loss with the same edges (core raises ValueError only when the band
    count differs; other edges with the same count pass unchecked)."""
    edges = BAND_EDGES_Y if edges is None else np.asarray(edges, float)
    bw = core_tr.BandedWorld(world, edges)
    bw.mat_order = core_tr.first_appearance_order(world, edges)
    return bw


def _next_crossing(o, d, geom, exclude):
    """First bar each line enters (t >= 0), skipping bar `exclude` [n] (the bar just left, -1 none): (track, bar,
    t_in, t_out) with one row per track that has a crossing."""
    xs = crossings.crossings(o, d, geom)
    if not len(xs):
        z = np.zeros(0)
        return z.astype(np.int64), z.astype(np.int64), z, z
    it, bar = xs[:, 0].astype(np.int64), xs[:, 1].astype(np.int64)
    ok = (bar != exclude[it]) & (xs[:, 4] > 1e-9)
    it, bar, t_in, t_out = it[ok], bar[ok], xs[ok, 2], xs[ok, 3]
    order = np.lexsort((t_in, it))
    it, bar, t_in, t_out = it[order], bar[order], t_in[order], t_out[order]
    first = np.r_[True, it[1:] != it[:-1]] if len(it) else np.zeros(0, bool)
    return it[first], bar[first], t_in[first], t_out[first]


def _with_lifted(xs, o, d, back, geom, y_plane):
    """Crossing rows ``xs`` (track, bar, t_in, t_out, path) of lines from their points ``o`` on the MSC plane, with the
    bars that reach above the plane (a moved geometry with the nominal plane) crossed on the lines extended ``back``
    [n] mm above it: t stays relative to o (negative above the plane). Rows of the other bars are kept as they are."""
    lifted = G.bounds(geom)[1][:, 1] > y_plane
    keep = ~lifted[xs[:, 1].astype(np.int64)]
    xb = crossings.crossings(o - d * back[:, None], d, geom)
    xb = xb[lifted[xb[:, 1].astype(np.int64)]]
    k = xb[:, 0].astype(np.int64)
    xb[:, 2] -= back[k]
    xb[:, 3] -= back[k]
    x = np.concatenate([xs[keep], xb])
    return x[np.lexsort((x[:, 1], x[:, 0]))]


# correlated (angle, displacement) sampling and the kick: hep-simkernels transport (generic since 2026-12)
from mu2efastsim.transport import msc_sample as _msc_sample, kick as _kick   # noqa: E402


def scattered_crossings(rng, o, d, p_base, x_above, geom, below, cut, max_iter=1000):
    """Bar crossings below the MSC plane with multiple scattering in the material the muon crosses there.

    Each track is followed from bar to bar: the next bar on the current line; straggled loss in the below-plane material
    of the gap (below: world.PieceSet, transport.load_below) and Highland scattering of that material, applied at the
    gap's x/X0 centroid (angle, plus the displacement spread about the centroid), after which the next bar is found
    again on the turned line; then the bar's own loss (stopping as in transport) and scattering at its exit. Highland
    variances use the cumulative x/X0 of the track (above-plane column x_above included: highland_var_increment), so a
    stack of slabs sums to the Highland width of the stack. Air below the plane gives loss (Bethe mean at the plane |p|)
    but no scattering. Returns per crossing (track, bar, entry point, direction, |p| at entry, path, sampled loss,
    distance from the origin to the entry), crossings of each track in order.
    """
    from mu2efastsim.transport import highland_var_increment
    n = len(o)
    pos, dirn = np.array(o, float), np.array(d, float)
    carried, dist, xcum = np.zeros(n), np.zeros(n), np.array(x_above, float)
    last = np.full(n, -1, np.int64)
    on = MUC.flag()   # muon dE/dx corrections (charge-blind)
    dedx_air = eloss.dedx_restricted(materials.AIR, np.maximum(p_base, 1.0), 1e9, **MUC.kw(on))
    x0_poly = eloss.radiation_length_mm(materials.POLYSTYRENE)
    mats = {m: materials.BY_NAME.get(m, materials.CONCRETE_MARS) for m in below.mats}
    x0 = {m: eloss.radiation_length_mm(mat) for m, mat in mats.items()}
    rows = []
    active = np.flatnonzero(p_base > 1.0)
    for _ in range(max_iter):
        if not len(active):
            break
        k, bar, t_in, t_out = _next_crossing(pos[active], dirn[active], geom, last[active])
        a = active[k]
        if not len(a):
            break
        # gap: straggled loss per material in fixed order, x/X0 and its first two moments along the segment
        col = below.column(pos[a], dirn[a], t_in, moments=True) if len(below) else {}
        p_start = core_tr._p_after(p_base[a], dedx_air[a] * dist[a] + carried[a])
        xg, s1, s2 = np.zeros(len(a)), np.zeros(len(a)), np.zeros(len(a))
        live = np.ones(len(a), bool)
        for m in sorted(col):
            ln, m1, m2 = col[m]
            hit = np.flatnonzero((ln > 0) & live)
            if not len(hit):
                continue
            pa = core_tr._p_after(p_base[a[hit]], dedx_air[a[hit]] * dist[a[hit]] + carried[a[hit]])
            ok = pa > 1.0
            live[hit[~ok]] = False
            hit, pa = hit[ok], pa[ok]
            carried[a[hit]] += _slab(rng, mats[m], pa, ln[hit], on)
            xg += ln / x0[m]
            s1 += m1 / x0[m]
            s2 += m2 / x0[m]
        p_end = core_tr._p_after(p_base[a], dedx_air[a] * (dist[a] + t_in) + carried[a])
        live &= p_end > 1.0
        a, bar, t_in, t_out, xg, s1, s2 = (v[live] for v in (a, bar, t_in, t_out, xg, s1, s2))
        p_start, p_end = p_start[live], p_end[live]
        # scattering of the gap material at its x/X0 centroid, then the next bar on the turned line
        sc = np.flatnonzero(xg > 0)
        if len(sc):
            q = a[sc]
            xs = xg[sc]
            cen = s1[sc] / xs
            var = highland_var_increment(np.sqrt(p_start[sc] * p_end[sc]), xcum[q], xcum[q] + xs)
            dth, dy = _msc_sample(rng, var, np.zeros(len(q)), np.maximum(s2[sc] / xs - cen ** 2, 0.0))
            xcum[q] += xs
            dist[q] += cen
            pos[q], dirn[q] = _kick(pos[q] + dirn[q] * cen[:, None], dirn[q], dth, dy)
            k2, bar2, t_in2, t_out2 = _next_crossing(pos[q], dirn[q], geom, last[q])
            keep = np.ones(len(a), bool)
            keep[sc] = False
            keep[sc[k2]] = True
            bar[sc[k2]], t_in[sc[k2]], t_out[sc[k2]] = bar2, t_in2, t_out2
            a, bar, t_in, t_out = a[keep], bar[keep], t_in[keep], t_out[keep]
        # the bar: entry, loss (range-out caps the loss and the path), scattering at the exit
        entry = pos[a] + dirn[a] * t_in[:, None]
        dist[a] += t_in
        path = t_out - t_in
        p_here = core_tr._p_after(p_base[a], dedx_air[a] * dist[a] + carried[a])
        ok = p_here > 1.0
        a, bar, entry, path, p_here = a[ok], bar[ok], entry[ok], path[ok], p_here[ok]
        loss = eloss.sample_loss(rng, materials.POLYSTYRENE, p_here, path, cut[bar], **MUC.kw(on))
        tkin = np.sqrt(p_here ** 2 + eloss.MMU ** 2) - eloss.MMU
        stops = loss >= tkin
        loss[stops] = tkin[stops]
        path[stops] = np.minimum(path[stops], tkin[stops] / eloss.dedx_restricted(materials.POLYSTYRENE,
                                                                                  p_here[stops], 1e9, **MUC.kw(on)))
        rows.append((a, bar, entry, dirn[a].copy(), p_here, path.copy(), loss, dist[a].copy()))
        carried[a] += loss
        go = ~stops
        a, bar, entry, path, p_here, loss = a[go], bar[go], entry[go], path[go], p_here[go], loss[go]
        xb = path / x0_poly
        p_out = core_tr._p_after(p_here, loss)
        var = highland_var_increment(np.sqrt(p_here * np.maximum(p_out, 1.0)), xcum[a], xcum[a] + xb)
        dth, dy = _msc_sample(rng, var, path / 2, path ** 2 / 3)
        xcum[a] += xb
        dist[a] += path
        pos[a], dirn[a] = _kick(entry + dirn[a] * path[:, None], dirn[a], dth, dy)
        last[a] = bar
        active = a[p_out > 1.0]
    else:
        raise RuntimeError(f"scattered_crossings: tracks still crossing bars after {max_iter} iterations")
    if not rows:
        z = np.zeros(0)
        return (z.astype(np.int64), z.astype(np.int64), np.zeros((0, 3)), np.zeros((0, 3)), z, z, z, z)
    out = [np.concatenate([r[j] for r in rows]) for j in range(8)]
    rank = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(rows)])
    order = np.lexsort((rank, out[0]))
    return tuple(v[order] for v in out)



# range_out (default for extracted_v04, runconfig.range_out): the muon's kinetic energy near the end of its range
SUBSTEP_FRACTION = 0.1   # mean loss over the bar above this fraction of the kinetic energy: sub-step the bar
SUBSTEP_N = 10
# CSDA range table, range straggling and the range-out loss: hep-simkernels transport (generic since 2026-12)
from mu2efastsim.transport import (RANGE_NEAR, RANGE_STRAGGLE, _RANGE_TABLES,  # noqa: E402,F401
                                   range_loss as _range_loss, range_table)


def _delta_energy(rng, p, length, cut):
    """Summed kinetic energy [MeV] of the delta electrons above each crossing's cut (sampled, per cut value)."""
    out = np.zeros(len(p))
    for c in np.unique(cut):
        m = np.flatnonzero(cut == c)
        di, dT = eloss.sample_deltas(rng, materials.POLYSTYRENE, p[m], length[m], c, **MUC.kw())
        out[m] = np.bincount(di, weights=dT, minlength=len(m))
    return out


def transport(gen, geom, rng, air_loss=True, stage="A", world=None, msc_tail=False, tail_k=None, sliced_msc=False,
              all_muons=True, absorbers=None, absorber_straggling=True, tagger_bar=None, bar_cut=None, below=None,
              below_msc=False, transport_backend="numpy", range_out=False, device=None, reference=None, keyed=None):
    """Return (steps, particles) for the primary muons in `gen`.

    Stage A: air, no MSC. B: air + MSC to Y_MSC_PLANE. C: GDML world material (world = world.load(...)) + MSC.
    Stage C options (opt-in; defaults reproduce the earlier output bit for bit):
      msc_tail: single-scattering (screened Rutherford) tail per height band above the Gaussian core
        (mu2efastsim.transport.single_scatter_tail; tail_k = threshold in units of theta0, None = density crossing);
      sliced_msc: each band scatters with its own |p| (band_p) instead of the column's geometric mean.
    Both come from the shared core world_loss (the tracker's --msc-tail / --sliced-msc), as does the default path.
    all_muons (default True since 2026-10-23): transport every generated muon, not only the first of each event (CRY
    makes 0.3 % multi-muon events, which carried 2.5 GeV of the 7.3 GeV G4-minus-fast CRV energy on g4ref_v1 11-20).
    Muon i of an event gets SimParticle key i (1 = the first muon, so single-muon events are unchanged); steps point to
    it through `sp`. all_muons=False (CLI --first-muon-only) reproduces the earlier tables.
    absorbers (opt-in; absorber_slabs(...)): mean (Bethe) energy loss in the CRV aluminium sheets crossed between
    successive bars; a muon whose kinetic energy runs out in a sheet stops there (no later crossings). Without it the
    fast muon sees no material between bars, which delivered 36 % too many soft (< 300 MeV/c at EX) muons to T1, under
    EX and its absorbers (V1 T1 +1.4 %, 2026-10-23). absorber_straggling (default True with absorbers): sample the
    sheet loss with the Urban fluctuation model instead of the mean, so soft muons range out with G4's spread.
    tagger_bar ([nbars] bool, runconfig.RunConfig.tagger_bar): bars with the 10 mm-cut delta threshold; None = the
    extracted v04 taggers (bars >= 512). The MSC plane and the world bands follow the geometry (msc_plane, band_edges);
    a BandedWorld carries its own edges. bar_cut ([nbars] MeV, RunConfig.bar_cut): the delta production threshold per
    bar (overrides tagger_bar). below (world.PieceSet of the material below the MSC plane, load_below): straggled
    loss in it between the plane and the first bar and between successive bars (CRV aluminium included, so use it
    instead of absorbers); a muon that ranges out there makes no later crossings.
    below_msc (with below; RunConfig.below_msc): follow each muon from bar to bar with Highland scattering in the
    below-plane material and in the bars (scattered_crossings) instead of one straight line from the plane. A CRV that
    wraps the DS (Run 1A, Run 2) is reached through metres of material below the plane, and the side walls take muons
    at grazing incidence, where the path in a bar follows the direction. Opt-in: material is only scattered in before a
    bar the current line enters, so muons can scatter out of the CRV but never into it.
    range_out (stage C bar loop; the extracted_v04 default through runconfig.range_out, off for the named
    configurations): the muon's kinetic energy also loses the deltas above the bar's cut (their deposits come from tier
    1b; the visible deposit is unchanged), a bar whose mean loss exceeds SUBSTEP_FRACTION of T is lost in SUBSTEP_N
    sub-steps at the running momentum, and the absorber loss follows the CSDA range table (T(R(T) - L), the range
    straggled by RANGE_STRAGGLE when the mean loss exceeds RANGE_NEAR of T). Three own random streams; without it no
    draw changes. See docs/transport-range-out.md.
    reference (a moved geometry, align.sampled): the geometry that sets the world side, i.e. the MSC plane, the world
    bands and the muons traced through the world (near_crv); default geom. With the nominal geometry here, a moved
    geometry changes nothing above the plane: the same muons reach the plane at the same points and momenta, with the
    same draws. The bars crossed below it are those of geom; bars a move lifts above the plane are crossed on the
    scattered line extended back above it (negative distance from the plane, no air loss there).
    keyed (crvfastsim.keyed.KeyedStreams): the draws in the CRV (bar losses, deltas, sub-steps, absorber and gap losses)
    come from streams keyed on (run, subrun, event, muon key, bar) of each crossing, not from rng, so a crossing present
    in two geometries draws the same numbers in both (rng still makes the draws above the plane). NumPy straight-line
    transport only (not below_msc). Pass a fresh KeyedStreams per run (streams continue across calls). Default None:
    every draw from rng, as before.
    """
    if transport_backend == "jax":
        from .transport_jax import transport as device_transport
        if msc_tail or sliced_msc or below is not None or below_msc:
            raise ValueError("JAX transport supports the straight-line default only; no tail/sliced/below variants")
        if keyed is not None:
            raise ValueError("keyed CRV streams run on the NumPy transport")
        return device_transport(gen, geom, rng, air_loss=air_loss, stage=stage, world=world,
                                all_muons=all_muons, absorbers=absorbers, absorber_straggling=absorber_straggling,
                                tagger_bar=tagger_bar, bar_cut=bar_cut, range_out=range_out, prepared=device,
                                **({} if reference is None else {"reference": reference}))
    if transport_backend != "numpy":
        raise ValueError(f"unknown transport backend: {transport_backend}")
    if (keyed is not None or reference is not None) and below_msc and below is not None:
        raise ValueError("keyed CRV streams and moved geometries: the bar-to-bar scattering (below_msc) is not "
                         "supported")
    ref = geom if reference is None else reference
    y_plane = msc_plane(ref)
    edges = world.edges if isinstance(world, core_tr.BandedWorld) else band_edges(y_plane)
    mu = all_primary_muons(gen) if all_muons else primary_muons(gen)
    mukey = mu.mukey.to_numpy() if all_muons else np.ones(len(mu), np.int64)
    p0 = np.sqrt(mu.px ** 2 + mu.py ** 2 + mu.pz ** 2).to_numpy()
    o = mu[["x", "y", "z"]].to_numpy()
    d = mu[["px", "py", "pz"]].to_numpy() / p0[:, None]
    t_off = np.zeros(len(mu))   # path length already travelled before the origin used for the crossings
    back = None                 # [n] mm: lines extended back above the plane (bars lifted above it, reference)
    p_plane = p0.copy()         # |p| at the MSC plane (stage C: after the world material)
    xx0 = None                  # x/X0 above the plane (stage C)
    if below_msc and below is not None and stage != "C":
        raise ValueError("below_msc needs stage C (the below-plane world starts at the MSC plane)")
    if stage in ("B", "C"):
        down = near_crv_box(o, d, ref) if below is not None else near_crv(o, d, ref, y_plane=y_plane)
        bxx0 = bh = None
        tail = None
        if stage == "C" and (msc_tail or sliced_msc):
            res = core_tr.world_loss(rng, o[down], d[down], p0[down], world, edges, return_band_p=True,
                                     return_tail=msc_tail, **_world_kw())
            p_plane, xx0, alive_w, bxx0, bh, bp = res[:6]
            tail = dict(band_p=bp if sliced_msc else None, band_chic2=res[6] if msc_tail else None,
                        band_thn=res[7] if msc_tail else None, tail_k=tail_k)
            keep_mu = np.ones(len(mu), bool)
            keep_mu[np.flatnonzero(down)[~alive_w]] = False
        elif stage == "C":
            p_plane, xx0, alive_w, bxx0, bh = world_loss(rng, o[down], d[down], p0[down], world, edges)
            keep_mu = np.ones(len(mu), bool)
            keep_mu[np.flatnonzero(down)[~alive_w]] = False
        o2, d2, L = o.copy(), d.copy(), np.zeros(len(mu))
        p_msc = p0[down] if stage == "B" else np.maximum(np.sqrt(p0[down] * np.maximum(p_plane, 1.0)), 1.0)
        bands = (bxx0, bh) if stage == "C" else (None, None)
        o2[down], d2[down], L[down] = msc_to_plane(rng, o[down], d[down], p_msc, y_plane,
                                                   eloss.radiation_length_mm(materials.AIR), xx0, *bands,
                                                   **(tail or {}))
        o, d, t_off = o2, d2, L
        if reference is not None:   # bars a move lifted above the nominal plane: the lines extended back above it
            lift = float(G.bounds(geom)[1][:, 1].max()) - y_plane
            if lift > 0:
                back = np.zeros(len(mu))
                back[down] = (lift + 1.0) / np.maximum(-d[down, 1], 1e-9)
        if stage == "C":
            pp = p0.copy()
            pp[down] = p_plane
            p_plane = np.where(keep_mu, pp, 0.0)
    klost = None   # kinetic energy taken by deltas above the cut (bar loop with range_out)
    if below_msc and below is not None:   # bar to bar, with scattering in the below-plane material and the bars
        if absorbers is not None:
            raise ValueError("below_msc: the below-plane world already holds the CRV aluminium; pass no absorbers")
        if bar_cut is not None:
            cut_bar = np.asarray(bar_cut, float)
        else:
            tag = (np.arange(geom.nbars) >= TAGGER_FIRST_BAR) if tagger_bar is None else np.asarray(tagger_bar, bool)
            cut_bar = np.where(tag, materials.POLYSTYRENE.cuts_e_MeV["tagger"], materials.POLYSTYRENE.cuts_e_MeV["crv"])
        p_base_mu = p_plane if stage == "C" else p0
        x_above = np.zeros(len(mu))
        if xx0 is not None:
            x_above[np.flatnonzero(down)] = xx0
        blo, bhi = G.bounds(geom)
        lo_all, hi_all = blo.min(0), bhi.max(0)
        b_in, b_out = crossings.slab_crossings(o, d, lo_all[None, :], hi_all[None, :])
        near = np.flatnonzero((b_out[:, 0] > np.maximum(b_in[:, 0], 0.0)) & (p_base_mu > 1.0))
        it, bar, pos0, dirs, pin, path, loss, dist = scattered_crossings(
            rng, o[near], d[near], p_base_mu[near], x_above[near], geom, below, cut_bar)
        it = near[it]
        keep = loss > 0
        it, bar, pos0, dirs, pin, path, loss, dist = (v[keep] for v in (it, bar, pos0, dirs, pin, path, loss, dist))
        pos1 = pos0 + dirs * path[:, None]
    else:
        # only tracks whose line enters the CRV bounding box can cross a bar (exact superset: one slab test per track)
        blo, bhi = G.bounds(geom)
        lo_all, hi_all = blo.min(0), bhi.max(0)
        oc = o if back is None else o - d * back[:, None]
        b_in, b_out = crossings.slab_crossings(oc, d, lo_all[None, :], hi_all[None, :])
        near = np.flatnonzero(b_out[:, 0] > np.maximum(b_in[:, 0], 0.0))
        xs = crossings.crossings(o[near], d[near], geom)
        if back is not None:
            xs = _with_lifted(xs, o[near], d[near], back[near], geom, y_plane)
        xs[:, 0] = near[xs[:, 0].astype(np.int64)]
        it = xs[:, 0].astype(np.int64)
        bar = xs[:, 1].astype(np.int64)
        t_in, t_out, path = xs[:, 2], xs[:, 3], xs[:, 4]
        order = np.lexsort((t_in, it))
        it, bar, t_in, t_out, path = it[order], bar[order], t_in[order], t_out[order], path[order]
        # keyed CRV streams: one per (crossing, draw site), keyed on (run, subrun, event, muon key, bar)
        k_gap = k_ab = k_range = k_bar = k_delta = k_sub = None
        if keyed is not None:
            xkeys = np.c_[mu.run.to_numpy().astype(np.int64)[it], mu.subrun.to_numpy().astype(np.int64)[it],
                          mu.event.to_numpy().astype(np.int64)[it], np.asarray(mukey, np.int64)[it], bar]
            k_gap, k_ab, k_range, k_bar, k_delta, k_sub = (
                keyed.rows(f"transport.{n}", xkeys) for n in ("gap", "absorber", "absorber_range", "bar", "delta",
                                                               "substep"))
        # air loss to each bar entry (Bethe mean; air thickness ~13 m, fluctuations negligible), CRV losses accumulated
        air = materials.AIR
        on = MUC.flag()   # muon dE/dx corrections (charge-blind)
        p_base = p_plane[it] if stage == "C" else p0[it]
        air_energy = np.zeros_like(path)
        if stage == "C":   # (t_in < 0: a bar lifted above the plane, crossed before it)
            air_energy = eloss.dedx_restricted(air, p_base, 1e9, **MUC.kw(on)) * np.maximum(t_in, 0.0)
        elif air_loss:
            air_energy = eloss.dedx_restricted(air, p_base, 1e9, **MUC.kw(on)) * (t_in + t_off[it])
        pin = core_tr._p_after(p_base, air_energy)
        if bar_cut is not None:
            cut = np.asarray(bar_cut, float)[bar]
        else:
            is_tag = (bar >= TAGGER_FIRST_BAR) if tagger_bar is None else np.asarray(tagger_bar, bool)[bar]
            cut = np.where(is_tag, materials.POLYSTYRENE.cuts_e_MeV["tagger"],
                           materials.POLYSTYRENE.cuts_e_MeV["crv"])
        loss = np.zeros_like(path)
        alive = pin > 1.0
        # pass k handles each track's k-th bar (bounded by the max bars crossed per track, ~20)
        first = np.r_[True, it[1:] != it[:-1]]
        rank = np.arange(len(it)) - np.flatnonzero(first)[np.cumsum(first) - 1]
        carried = np.zeros(len(mu))   # kinetic-energy loss [MeV] in earlier bars and passive material
        alive_after = np.ones(len(mu), bool)   # False once the muon has stopped in a bar or gap
        ab_len = None
        if absorbers is not None:   # absorber path between the previous crossing's exit and this crossing's entry
            alo, ahi, amat = absorbers
            amat = materials.BY_NAME.get(amat, amat) if isinstance(amat, str) else amat
            o_it, d_it = o[it], d[it]
            a_in, a_out = crossings.slab_crossings(o_it, d_it, alo, ahi)            # [n crossings, n sheets]
            prev_out = np.where(first, -np.inf, np.r_[0.0, t_out[:-1]])
            lo_t = np.maximum(a_in, prev_out[:, None])
            hi_t = np.minimum(a_out, t_in[:, None])
            ab_len = np.clip(hi_t - lo_t, 0, None).sum(1)
            ab_len[~np.isfinite(ab_len)] = 0.0
        gap_col = None
        if below is not None and len(it):   # material between the previous exit (or the plane) and each bar entry
            g0 = np.where(first, 0.0, np.r_[0.0, t_out[:-1]])
            seg = np.clip(t_in - g0, 0.0, None)
            has = np.flatnonzero(seg > 0)
            gap_col = {m: np.zeros(len(it)) for m in below.mats}
            for m, v in world_mod.column(below, o[it][has] + d[it][has] * g0[has, None], d[it][has], seg[has]).items():
                gap_col[m][has] = v
            gap_col = {m: v for m, v in gap_col.items() if v.any()}
        # range_out, own random streams (spawned in this order; without range_out no draw changes): sub-stepped
        # range-out in the bars, the kinetic energy that deltas above the cut take from the muon (their deposits come
        # from tier 1b), and the straggled range in the absorbers
        sub_rng, delta_rng, range_rng = ([np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0]) for _ in range(3)]
                                         if range_out else (None, None, None))
        klost = np.zeros_like(path)   # kinetic energy carried off by those deltas, per crossing
        for k in range(int(rank.max()) + 1 if len(rank) else 0):
            s = np.flatnonzero((rank == k) & alive & alive_after[it])
            if gap_col:   # straggled loss in every material of the gap before this bar, in fixed material order
                for m in sorted(gap_col):
                    c = gap_col[m][s]
                    hit = np.flatnonzero(c > 0)
                    if not len(hit):
                        continue
                    q = s[hit]
                    pa = core_tr._p_after(p_base[q], air_energy[q] + carried[it[q]])
                    live = pa > 1.0
                    q, pa = q[live], pa[live]
                    dE = _draw(rng, k_gap, q, _slab, materials.BY_NAME.get(m, materials.CONCRETE_MARS), pa,
                               c[hit][live], on)
                    carried[it[q]] += dE
            if ab_len is not None:   # loss in the absorber sheets before this bar (mean dE/dx at the current |p|)
                pa = core_tr._p_after(p_base[s], air_energy[s] + carried[it[s]])
                hit = (ab_len[s] > 0) & (pa > 1.0)
                dl = np.zeros(len(s))
                if hit.any():
                    if absorber_straggling:   # Urban fluctuations of the full loss (large cut: deltas leave the sheet's muon)
                        dl[hit] = _draw(rng, k_ab, s[hit], eloss.sample_loss, amat, pa[hit], ab_len[s][hit], 1e9,
                                        **MUC.kw(on))
                    else:
                        dl[hit] = eloss.dedx_restricted(amat, pa[hit], 1e9, **MUC.kw(on)) * ab_len[s][hit]
                    if range_out:   # mean loss from the range table (dE/dx rises along the sheet), same fluctuation
                        naive = eloss.dedx_restricted(amat, pa[hit], 1e9, **MUC.kw(on)) * ab_len[s][hit]
                        rl = _range(amat, pa[hit], ab_len[s][hit], None, on)
                        tin = np.sqrt(pa[hit] ** 2 + eloss.MMU ** 2) - eloss.MMU
                        dl[hit] *= rl / np.maximum(naive, 1e-300)
                        # near the end of the range: straggle the range, so few muons leave with a few MeV
                        near = np.flatnonzero(rl > RANGE_NEAR * tin)
                        if len(near):
                            h = np.flatnonzero(hit)[near]
                            g = _draw(range_rng, k_range, s[h], _normals, h)
                            dl[h] = _range(amat, pa[h], ab_len[s][h], g, on)
                carried[it[s]] += dl
            p_here = core_tr._p_after(p_base[s], air_energy[s] + carried[it[s]])
            dead = p_here <= 1.0
            alive[s[dead]] = False
            alive_after[it[s[dead]]] = False
            s, p_here = s[~dead], p_here[~dead]
            loss[s] = _draw(rng, k_bar, s, eloss.sample_loss, materials.POLYSTYRENE, p_here, path[s], cut[s],
                            **MUC.kw(on))
            tkin = np.sqrt(p_here ** 2 + eloss.MMU ** 2) - eloss.MMU
            dk = np.zeros(len(s))
            if range_out:
                dk = _draw(delta_rng, k_delta, s, _delta_energy, p_here, path[s], cut[s])
            stops = loss[s] + dk >= tkin
            sub_stop = np.zeros(len(s), bool)
            if range_out:   # near the end of the range: the bar's loss in sub-steps at the running momentum
                near = np.flatnonzero(eloss.dedx_restricted(materials.POLYSTYRENE, p_here, 1e9, **MUC.kw(on))
                                      * path[s]
                                      > SUBSTEP_FRACTION * tkin)
                if len(near):
                    q = s[near]
                    ds = path[q] / SUBSTEP_N
                    tot, plen = np.zeros(len(q)), path[q].copy()
                    dep = np.zeros(len(q))   # deposited part of tot (tot also holds the delta kinetic energy)
                    done = np.zeros(len(q), bool)
                    for _j in range(SUBSTEP_N):
                        go = np.flatnonzero(~done)
                        if not len(go):
                            break
                        pc = np.maximum(core_tr._p_after(p_here[near][go], tot[go]), 1.0)
                        dl = _draw(sub_rng, k_sub, q[go], eloss.sample_loss, materials.POLYSTYRENE, pc, ds[go],
                                   cut[q][go], **MUC.kw(on))
                        kd = dl.copy()
                        kd += _draw(delta_rng, k_delta, q[go], _delta_energy, pc, ds[go], cut[q][go])
                        rest = tkin[near][go] - tot[go]
                        out_ = kd >= rest
                        frac = np.where(out_, rest / np.maximum(kd, 1e-300), 1.0)
                        tot[go] += np.minimum(kd, rest)
                        dep[go] += dl * frac
                        plen[go[out_]] = (_j + frac[out_]) * ds[go[out_]]
                        done[go[out_]] = True
                    loss[q] = dep
                    dk[near] = tot - dep
                    stops[near] = done
                    sub_stop[near] = done
                    path[q] = np.where(done, plen, path[q])
            if stops.any():   # the muon ranges out in this bar: deposit its kinetic energy over its residual range
                w = stops & ~sub_stop
                k = s[w]
                share = loss[k] / np.maximum(loss[k] + dk[w], 1e-300)   # deposited share; the rest leaves as deltas
                dk[w] = tkin[w] * (1 - share)
                loss[k] = tkin[w] * share
                path[k] = np.minimum(path[k], tkin[w] / eloss.dedx_restricted(materials.POLYSTYRENE, p_here[w], 1e9,
                                                                              **MUC.kw(on)))
                alive_after[it[s[stops]]] = False
            pin[s] = p_here
            klost[s] = dk
            carried[it[s]] += loss[s] + dk   # one bar per track per pass, so no duplicate indices
        keep = alive & (loss > 0)
        it, bar, t_in, t_out, path, loss, pin, klost = (a[keep] for a in (it, bar, t_in, t_out, path, loss, pin, klost))
        dist = t_in
        dirs = d[it]
        pos0 = o[it] + d[it] * t_in[:, None]
        pos1 = o[it] + d[it] * t_out[:, None]
    vis = eloss.birks(materials.POLYSTYRENE, loss, path)
    e0 = np.sqrt(p0[it] ** 2 + eloss.MMU ** 2)
    beta = p0[it] / e0
    t0 = mu.t.to_numpy()[it] + (dist + t_off[it]) / (beta * C_MM_PER_NS)
    steps = pd.DataFrame({k: mu[k].to_numpy()[it] for k in tables.KEY})
    steps["nstep"] = np.bincount(it, minlength=len(mu))[it]
    steps["bar"] = bar
    steps["sp"] = mukey[it]
    steps["t0"] = t0
    steps["t1"] = t0 + path / (beta * C_MM_PER_NS)
    for j, c in enumerate("xyz"):
        steps[f"{c}0"] = pos0[:, j]
        steps[f"{c}1"] = pos1[:, j]
        steps[f"p{c}0"] = dirs[:, j] * pin
    steps["p1"] = core_tr._p_after(pin, loss if klost is None else loss + klost)
    steps["len"] = path
    steps["edep"] = vis
    parts = pd.DataFrame({k: mu[k].to_numpy() for k in tables.KEY})
    parts["key"] = mukey
    parts["parent"] = -1
    parts["pdg"] = mu.pdg.to_numpy()
    parts["isprim"] = 1
    return steps, parts
