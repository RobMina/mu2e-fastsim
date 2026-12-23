"""Hit library (opt-in approximation W2 ``tracker_hits=library``): a track's tracker digis, and its response-layer
``nrow``, drawn whole from the nearest training track of the default chain instead of transported and digitised.

The default chain makes a conversion electron's digis from the tracker transport (chords through the straws and the
field map), the calorimeter albedo and the resident digitiser. This library holds, for training electrons of that
default chain, the tracker-entry helix, the ``nrow`` it gave the response layer and every digi of the event. A query
(an entry helix with its entry time) draws the nearest training track, and its digis are transferred:

- **rotation**: the tracker is symmetric under rotations about its axis by ``2 pi / nsym`` (found from the straw
  geometry at build time; :func:`symmetry`). The donor is rotated by the multiple of that angle nearest to the
  difference of the two helix-centre azimuths, and its straw ids are mapped through the rotation's permutation.
- **time**: every digi time is moved by the entry-time difference; on-spill, where the digitiser folds step times
  modulo the microbunch, the moved time is folded again (at the step time estimated as the crossing time less
  STEP_DELAY). The TDC counts move with it and with the difference of the two straws' TDC time offsets, at the
  donor's sub-count phase; then the digitiser's acceptance is applied again (TDC window, or the all-hits straws'
  wider one).
- the ADC samples move by the difference of the two straws' pedestals; TOT and PMP are the donor's.

Donor search: cells of (|p|, tan dip) at the tracker entry; within a cell, the K nearest donors in a helix metric
among a window sorted by centre radius (hepsimlib.donors.nearest_centered_jax). The metric (mm at the tracker) weights
the helix's outer radius about the axis r_max = rc + R and its signed counterpart rc - R (rc centre radius, R radius;
|rc - R| is the closest approach to the axis) equally, which is the same as weighting rc and R by sqrt(2) W_RMAX each,
and the tan-dip lever; the centre azimuth (modulo the symmetry angle) and the entry phase about the centre count less
(W_ANGLE). The drawn ``nrow`` follows r_max and the response's CE cuts act on r_max and d0, so r_max and d0 are
matched first. The price is a larger residual centre azimuth: the donor's digis are moved only by the nearest
rotation of the symmetry, so they lie up to rc pi / nsym (typically a few cm) from where the query's own helix runs.
A cell with fewer than ``min_count`` donors uses its |p| cell, then every donor (fallback levels 1 and 2).

    tab = build(has_entry, x, p, t, nrow, digis, cond, axis_xy, bz)        # host, from a default-chain training run
    save(path, tab); dl = to_device(load(path), dtype)
    draw = sample(dl, key, has_entry, x, p, t)                              # device, per event
    digis = transfer(dl, draw, cond_scalars(cond))                          # host arrays, digi_jax layout

Tracks only (no steps): track observables come from the response layer with the drawn ``nrow``, as with
``tracker_rows=sampled``. Without a tracker entry an event has no digis.
"""
from pathlib import Path
import numpy as np

from mu2efastsim.library import store as LS
from mu2efastsim.library import axes as LA

SCHEMA = 1
LIBRARY = "tracker.hits.run1a"
NAMED = {}                      # no shipped library yet: DeviceChain(hit_library=path)
C_MM = 0.299792458              # MeV/c per (T mm)
P_EDGES = np.concatenate([[0.0, 60.0], np.arange(70.0, 96.0, 5.0), [98.0, 100.0, 101.5, 102.5, 103.25, 104.0,
                                                                     104.75, 106.0, 110.0, 200.0]])
TANDIP_EDGES = np.round(np.arange(0.30, 1.501, 0.05), 6)
K = 4                           # nearest donors drawn among
MAX_DISTANCE = 15.0             # mm in centre radius: the search window half-width in the sorted key
Z_LEVER = 3000.0                # mm: tan-dip lever arm of the metric (z extent of the tracker)
W_RMAX = 3.0                    # metric weights: rc + R and rc - R (centre radius +- radius) ...
W_RMIN = 3.0
W_ANGLE = 0.3                   # ... against the centre azimuth and the entry phase (both as arc lengths)
FALLBACK = "cell_level"         # 0 (|p|, tan dip) cell, 1 |p| cell, 2 every donor
DIGI_FIELDS = ("sid", "tdc", "tdc_frac", "tot", "pmp", "adc", "t_rel")


def resolve(library):
    """Path of DeviceChain(hit_library=): a library file or a shipped name."""
    if isinstance(library, str) and library in NAMED:
        return NAMED[library]
    if isinstance(library, str) and not Path(library).suffix and "/" not in library:
        raise ValueError(f"hit_library {library!r}: no shipped hit library of that name (shipped: "
                         f"{sorted(NAMED) or 'none yet'}); pass a library file")
    return Path(library)


# ---------------------------------------------------------------------------------------------------------- geometry
def symmetry(straw_mid, straw_dir, axis_xy=None, valid=None, candidates=(6, 3, 2), tol_mm=0.5):
    """(nsym, perm): the largest n of ``candidates`` such that the rotation by 2 pi / n about the tracker axis
    (axis_xy in the straw geometry's frame; default the mean of the straw middles, the axis of a full tracker) maps
    every straw (unique-straw rows of the conditions, `valid`) onto a straw with the same direction, and perm
    [nsym, rows] int32: the row each straw goes to under the rotation by k 2 pi / nsym (k = 0 identity). nsym 1 when
    none of the candidates is a symmetry."""
    from scipy.spatial import cKDTree
    mid, sdir = np.asarray(straw_mid, float), np.asarray(straw_dir, float)
    rows = np.arange(len(mid))
    ok = np.isfinite(mid).all(1) & (np.abs(mid).sum(1) > 0) if valid is None else np.asarray(valid, bool)
    idx = rows[ok]
    tree = cKDTree(mid[ok])
    ax = mid[ok, :2].mean(0) if axis_xy is None else np.asarray(axis_xy, float)
    for n in candidates:
        perm = np.tile(rows, (n, 1)).astype(np.int32)
        good = True
        for k in range(1, n):
            a = 2.0 * np.pi * k / n
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            q = mid[ok].copy()
            q[:, :2] = (q[:, :2] - ax) @ R.T + ax
            d, j = tree.query(q)
            dr = sdir[ok].copy()
            dr[:, :2] = dr[:, :2] @ R.T
            if d.max() > tol_mm or (dr * sdir[ok][j]).sum(1).min() < 0.9999:
                good = False
                break
            perm[k, idx] = idx[j]
        if good:
            return n, perm
    return 1, rows[None, :].astype(np.int32)


def helix_keys(x, p, axis_xy, bz, charge=-1.0, xp=np):
    """Entry-helix keys (arrays of x's dtype): pm |p|, lam tan dip, R radius, rc centre radius from the axis,
    alpha centre azimuth, psi entry phase about the centre relative to alpha. x, p [n, 3] Mu2e frame; bz in T."""
    dx = x[:, 0] - axis_xy[0]
    dy = x[:, 1] - axis_xy[1]
    pt = xp.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
    pts = xp.maximum(pt, 1e-9)
    pm = xp.sqrt(pt ** 2 + p[:, 2] ** 2)
    R = pt / (C_MM * abs(bz))
    s = -np.sign(charge * bz)              # centre on the side of z x p_T for a negative charge in +Bz
    cx = dx + s * R * (-p[:, 1] / pts)
    cy = dy + s * R * (p[:, 0] / pts)
    rc = xp.sqrt(cx ** 2 + cy ** 2)
    alpha = xp.arctan2(cy, cx)
    psi = xp.arctan2(dy - cy, dx - cx) - alpha
    psi = xp.mod(psi + np.pi, 2.0 * np.pi) - np.pi
    return dict(pm=pm, lam=p[:, 2] / pts, R=R, rc=rc, alpha=alpha, psi=psi)


def _wrap(a, period, xp=np):
    return xp.mod(a + 0.5 * period, period) - 0.5 * period


# ---------------------------------------------------------------------------------------------------------- build
def relative_times(t, t_analog, mbtime, center=200.0):
    """Digi crossing times relative to their track's entry (ns, both ends flattened), on-spill with the entry time
    folded like the digitiser's step times and the difference wrapped into center +- mbtime / 2."""
    t = np.asarray(t, float)
    rel = np.asarray(t_analog, float) - (np.mod(t, mbtime)[:, None] if mbtime > 0 else t[:, None])
    if mbtime > 0:
        rel = np.mod(rel - center + mbtime / 2.0, mbtime) - mbtime / 2.0 + center
    return rel.ravel()


def donor_time_window(c, rel, q=1e-3, margin=5.0):
    """(lo, hi): the folded entry times (on-spill) at which a training track's digis are all inside the digitiser's
    acceptance: the crossing-time edges (TDC start, threshold-search start; TDC end and the microbunch fold, a step
    being no later than its crossing) less the q and 1 - q quantiles of the crossing times relative to the entry
    (relative_times of the training digis), with `margin` ns for the straws' time offsets."""
    tp = float(c.timeFromProtonsToDRMarker)
    w_lo = max(c.digitizationStart - tp - c.electronicsTimeDelay, c.digitizationStart - tp - c.flashBuffer) + margin
    w_hi = min(c.digitizationEnd - tp - c.electronicsTimeDelay, c.mbtime) - margin
    lo_rel, hi_rel = np.quantile(np.asarray(rel, float), [q, 1.0 - q])
    return float(w_lo - lo_rel), float(w_hi - hi_rel)


def build(has_entry, x, p, t, nrow, digis, straw_mid, straw_dir, axis_xy, bz, *, us_of_sid, charge=-1.0,
          p_edges=P_EDGES, tandip_edges=TANDIP_EDGES, min_count=8, max_distance=MAX_DISTANCE, reference="",
          donor_window=None, mbtime=0.0):
    """Library from a default-chain training run (host arrays): per event has_entry [n], entry x, p [n, 3], entry
    time t [n], nrow [n]; digis: the chain's digi dict (digi_jax layout: ev, sid, tdc [m, 2], tot [m, 2], pmp, adc
    [m, s], t_analog [m, 2]) with ev the event index; straw geometry (unique-straw rows) for the symmetry;
    us_of_sid(sid) -> unique-straw row; tdc_lsb and etd for the TDC phase come with the digis' cond (pass
    digis["_tdc_lsb"], digis["_etd"]).

    donor_window (lo, hi) with mbtime (on-spill): only tracks whose entry time folded modulo mbtime is in [lo, hi] are
    donors (donor_time_window: every digi of such a track is inside the digitiser's window, so the library holds the
    track's complete digi set and the transfer applies the window at the query's time alone)."""
    has = np.asarray(has_entry, bool)
    if donor_window is not None:
        tf = np.mod(np.asarray(t, float), float(mbtime))
        has = has & (tf >= donor_window[0]) & (tf <= donor_window[1])
    ev_d = np.flatnonzero(has)
    if not len(ev_d):
        raise ValueError("no training track with a tracker entry")
    x, p, t = (np.asarray(v, float)[has] for v in (x, p, t))
    nrow = np.asarray(nrow)[has].astype(np.int64)
    kk = helix_keys(x, p, np.asarray(axis_xy, float), float(bz), charge)
    nsym, perm = symmetry(straw_mid, straw_dir)        # straw frame (tracker axis); rotations as in the Mu2e frame
    theta = 2.0 * np.pi / nsym
    ap = np.mod(kk["alpha"], theta)
    # digis of the donors (CSR in donor order)
    ev = np.asarray(digis["ev"], np.int64)
    dmap = np.full(len(has), -1, np.int64)
    dmap[ev_d] = np.arange(len(ev_d))
    dn = dmap[ev]
    keep = dn >= 0
    order = np.argsort(dn[keep], kind="stable")
    sel = np.flatnonzero(keep)[order]
    dsel = dn[sel]
    counts = np.bincount(dsel, minlength=len(ev_d))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    lsb, etd = float(digis["_tdc_lsb"]), float(digis["_etd"])
    ta = np.asarray(digis["t_analog"], float)[sel]
    tdc = np.asarray(digis["tdc"], np.int64)[sel]
    frac = (ta + etd) / lsb - tdc
    sid = np.asarray(digis["sid"], np.int64)[sel]
    out = dict(sid=sid.astype(np.int32), us=np.asarray(us_of_sid(sid), np.int32), tdc=tdc.astype(np.int32),
               tdc_frac=frac.astype(np.float32), tot=np.asarray(digis["tot"], np.int64)[sel].astype(np.int32),
               pmp=np.asarray(digis["pmp"], np.int64)[sel].astype(np.int32),
               adc=np.asarray(digis["adc"], np.int64)[sel].astype(np.int16),
               t_rel=ta - t[dsel][:, None])     # float64: folded crossing time - unfolded entry time
    # cells, sorted pools (fine, coarse, every)
    ip, il = LA.locate(np.asarray(p_edges, float), kk["pm"]), LA.locate(np.asarray(tandip_edges, float), kk["lam"])
    nl = len(tandip_edges) - 1
    fine = ip * nl + il
    n_fine = (len(p_edges) - 1) * nl
    pools, keys, starts = [], [], {}

    def add(rows):
        rows = rows[np.argsort(kk["rc"][rows], kind="stable")]
        s = sum(len(r) for r in pools)
        pools.append(rows)
        keys.append(kk["rc"][rows])
        return s, len(rows)

    fine_at = {int(c): add(np.flatnonzero(fine == c)) for c in np.unique(fine) if (fine == c).sum() >= min_count}
    coarse_at = {int(c): add(np.flatnonzero(ip == c)) for c in np.unique(ip) if (ip == c).sum() >= min_count}
    every = add(np.arange(len(ev_d)))
    cell_start, cell_count = np.empty(n_fine, np.int64), np.empty(n_fine, np.int64)
    level = np.empty(n_fine, np.int8)
    for c in range(n_fine):
        if c in fine_at:
            (cell_start[c], cell_count[c]), level[c] = fine_at[c], 0
        elif c // nl in coarse_at:
            (cell_start[c], cell_count[c]), level[c] = coarse_at[c // nl], 1
        else:
            (cell_start[c], cell_count[c]), level[c] = every, 2
    sorted_rows = np.concatenate(pools).astype(np.int64)
    sorted_key = np.concatenate(keys)
    window = 1
    for s, n in set(fine_at.values()) | set(coarse_at.values()) | {every}:
        kseg = sorted_key[s:s + n]
        hi = np.searchsorted(kseg, kseg + 2.0 * max_distance, "right")
        window = max(window, int((hi - np.arange(n)).max()))
    window = int(min(window, 4096))
    used = level[fine]
    return dict(schema=np.int64(SCHEMA), p_edges=np.asarray(p_edges, float), tandip_edges=np.asarray(tandip_edges, float),
                cell_start=cell_start, cell_count=cell_count, cell_level=level, sorted_key=sorted_key,
                sorted_rows=sorted_rows, window=np.int64(window), max_distance=np.float64(max_distance),
                d_pm=kk["pm"], d_lam=kk["lam"], d_R=kk["R"], d_rc=kk["rc"], d_alpha=kk["alpha"], d_ap=ap,
                d_psi=kk["psi"], d_t=t, d_nrow=nrow.astype(np.int32), offsets=offsets, nsym=np.int64(nsym),
                perm=perm, axis_xy=np.asarray(axis_xy, float), bz=np.float64(bz), charge=np.float64(charge),
                min_count=np.int64(min_count), n_training=np.int64(len(ev_d)), n_events=np.int64(len(has)),
                donor_window=np.asarray(donor_window if donor_window is not None else (np.nan, np.nan), float),
                mbtime=np.float64(mbtime),
                training_level_fraction=np.array([np.mean(used == k) for k in range(3)]),
                reference=np.str_(reference), **{"g_" + k: v for k, v in out.items()})


def axes(tab):
    """The cell axes of a library (mu2efastsim.library.axes.Axis), in cell order."""
    frame = "tracker entry helix (Mu2e frame; axis_xy, bz of the library)"
    return (LA.Axis("p", "MeV/c", tab["p_edges"], frame=frame, array="p_edges", policy="clip",
                    description="|p| at the tracker entry"),
            LA.Axis("tandip", "1", tab["tandip_edges"], frame=frame, array="tandip_edges", policy="clip",
                    description="tan(dip) = p_z / p_T at the tracker entry"))


def manifest_fields(tab, **provenance):
    fields = dict(
        name=LIBRARY, subsystem="tracker", version=1, kind="pool",
        description="Per training electron of the default device chain: the tracker-entry helix, the response "
                    "layer's nrow and every tracker digi of the event; a query draws the nearest training track in "
                    "its (|p|, tan dip) cell and transfers its digis by the tracker's rotational symmetry and the "
                    "entry-time difference (opt-in approximation tracker_hits=library).",
        axes=[a.describe() for a in axes(tab)],
        outputs=[dict(name="nrow", unit="1", dtype="int32"),
                 dict(name="digis", unit="digi_jax layout", dtype="int64 / float64 (host)")],
        dtype=dict(storage={"g_adc": "int16", "g_tdc": "int32", "g_t_rel": "float64", "keys": "float64"},
                   compute=["float32", "float64"]),
        rng=dict(device="jax.random key: one uniform per event (the pick among the K nearest)", draws_per_row=1),
        domain=dict(coverage="every entry helix; values outside the cell edges go to the end cells (clip)",
                    fallbacks=[dict(name=FALLBACK, levels={"0": "(|p|, tan dip) cell", "1": "|p| cell",
                                                           "2": "every training track"})]),
        config_hash=None)
    reasons = dict(source="not given to save()", generator="not given to save()", release="not given to save()",
                   seeds="not given to save()", geometry="not given to save()", split="not given to save()",
                   config_hash="no build configuration manifest")
    fields.update(provenance)
    if "validation" not in provenance:
        fields["validation"] = dict(status="not validated", record=None)
    unrecorded = dict(provenance.get("unrecorded", {}))
    for k, why in reasons.items():
        if fields.get(k) is None:
            fields[k] = None
            unrecorded.setdefault(k, why)
    fields["unrecorded"] = unrecorded
    return fields


def save(path, tab, **provenance):
    return LS.save(Path(path), tab, manifest_fields(tab, **provenance))


def load(library):
    lib = LS.load(resolve(library), expect={"name": LIBRARY})
    if int(lib.arrays["schema"]) != SCHEMA:
        raise ValueError(f"hit library schema {int(lib.arrays['schema'])}, expected {SCHEMA}")
    return lib.as_dict()


# ---------------------------------------------------------------------------------------------------------- device
_ARRAYS = ("p_edges", "tandip_edges", "cell_start", "cell_count", "sorted_key", "sorted_rows", "d_lam", "d_R", "d_rc",
           "d_alpha", "d_ap", "d_psi", "d_t", "d_nrow", "offsets", "perm", "axis_xy", "g")
_STATIC = ("bz", "charge", "nsym", "window", "max_distance", "iters", "n_digi")


class DeviceHits:
    """Device copy of a library: a JAX pytree whose leaves are the arrays (so jitted functions take it as an
    argument, not as embedded constants) and whose static part is the scalars that set shapes and branches."""

    def __init__(self, **kw):
        for k in _ARRAYS + _STATIC:
            setattr(self, k, kw[k])

    def tree_flatten(self):
        return tuple(getattr(self, k) for k in _ARRAYS), tuple(getattr(self, k) for k in _STATIC)

    @classmethod
    def tree_unflatten(cls, static, arrays):
        return cls(**dict(zip(_ARRAYS, arrays)), **dict(zip(_STATIC, static)))


def _register():
    import jax
    jax.tree_util.register_pytree_node(DeviceHits, DeviceHits.tree_flatten, DeviceHits.tree_unflatten)


def to_device(tab, dtype=np.float64):
    """Device copy (DeviceHits): float keys in dtype, indices int64 (needs jax_enable_x64, as the chain)."""
    import jax
    import jax.numpy as jnp
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("hitlib.to_device: needs jax_enable_x64 (int64 digi indices and TDC counts)")
    dt = np.dtype(dtype)
    f = lambda k: jnp.asarray(tab[k], dt)
    cnt = np.asarray(tab["cell_count"])
    g = {k: jnp.asarray(tab["g_" + k]) for k in ("us", "tdc", "tdc_frac", "tot", "pmp", "adc", "t_rel")}
    _register_once()
    return DeviceHits(p_edges=f("p_edges"), tandip_edges=f("tandip_edges"),
                      cell_start=jnp.asarray(tab["cell_start"], jnp.int64), cell_count=jnp.asarray(cnt, jnp.int64),
                      sorted_key=f("sorted_key"), sorted_rows=jnp.asarray(tab["sorted_rows"], jnp.int64),
                      d_lam=f("d_lam"), d_R=f("d_R"), d_rc=f("d_rc"), d_alpha=f("d_alpha"), d_ap=f("d_ap"),
                      d_psi=f("d_psi"), d_t=f("d_t"), d_nrow=jnp.asarray(tab["d_nrow"], jnp.int32),
                      offsets=jnp.asarray(tab["offsets"], jnp.int64), perm=jnp.asarray(tab["perm"], jnp.int32),
                      axis_xy=f("axis_xy"), g=g, bz=float(tab["bz"]), charge=float(tab["charge"]),
                      nsym=int(tab["nsym"]), window=int(tab["window"]), max_distance=float(tab["max_distance"]),
                      iters=int(np.ceil(np.log2(max(int(cnt.max()), 2)))) + 1, n_digi=int(tab["offsets"][-1]))


_REGISTERED = []


def _register_once():
    if not _REGISTERED:
        _register()
        _REGISTERED.append(True)


def _metric(dl, q, cand):
    """Squared helix distance (mm^2) of each query to the donors at sorted positions cand [M, W]: r_max and r_min
    (weights W_RMAX, W_RMIN), the tan-dip lever, and the centre azimuth and entry phase as arc lengths (W_ANGLE)."""
    import jax.numpy as jnp
    r = dl.sorted_rows[cand]
    theta = 2.0 * np.pi / dl.nsym
    rcq, Rq = q["rc"][:, None], q["R"][:, None]
    rcd, Rd = dl.d_rc[r], dl.d_R[r]
    d_rmax = W_RMAX * ((rcq + Rq) - (rcd + Rd))
    d_rmin = W_RMIN * ((rcq - Rq) - (rcd - Rd))
    d_al = W_ANGLE * _wrap(q["ap"][:, None] - dl.d_ap[r], theta, jnp) * rcq
    d_ps = W_ANGLE * _wrap(q["psi"][:, None] - dl.d_psi[r], 2.0 * np.pi, jnp) * Rq
    lam = jnp.maximum(q["lam"][:, None], 0.2)
    d_la = Z_LEVER * (q["lam"][:, None] - dl.d_lam[r]) / (lam * lam)
    return d_rmax ** 2 + d_rmin ** 2 + d_al ** 2 + d_ps ** 2 + d_la ** 2


BLOCK = 16384                   # queries per donor-search block: memory ~ BLOCK x window distances


def sample(dl, key, has_entry, x, p, t, k=K, block=BLOCK):
    """Per event: donor (-1 without a tracker entry), rotation step, time shift, nrow (int32), squared distance.
    The donor search runs in blocks of ``block`` queries (lax.map), so its memory is block x window whatever the
    number of events; the draws do not depend on the block size."""
    import jax
    import jax.numpy as jnp
    from hepsimlib import donors as HD
    dt = x.dtype
    n = x.shape[0]
    kk = helix_keys(x, p, dl.axis_xy.astype(dt), dl.bz, dl.charge, jnp)
    theta = 2.0 * np.pi / dl.nsym
    q = dict(kk, ap=jnp.mod(kk["alpha"], theta))
    nl = dl.tandip_edges.shape[0] - 1
    c = LA.locate_jax(dl.p_edges.astype(dt), kk["pm"]) * nl + LA.locate_jax(dl.tandip_edges.astype(dt), kk["lam"])
    start, count = dl.cell_start[c], dl.cell_count[c]
    u = jax.random.uniform(key, (n,), dt)
    b = int(min(block, max(n, 1)))
    nb = -(-n // b)
    pad = nb * b - n
    blk = lambda a: jnp.pad(a, (0, pad)).reshape(nb, b)
    qs = {f: blk(q[f]) for f in ("rc", "ap", "psi", "R", "lam")}
    skey = dl.sorted_key.astype(dt)

    def one(args):
        qb, st, cn, ub = args
        return HD.nearest_centered_jax(skey, dl.sorted_rows, st, cn, qb["rc"], dl.max_distance, dl.window, dl.iters,
                                       lambda ci: _metric(dl, qb, ci), ub, k=k)
    row, d2 = jax.lax.map(one, (qs, blk(start), blk(count), blk(u)))
    row, d2 = row.reshape(-1)[:n], d2.reshape(-1)[:n]
    donor = jnp.where(has_entry, row, -1)
    rot = jnp.mod(jnp.round((kk["alpha"] - dl.d_alpha[row]) / theta).astype(jnp.int32), dl.nsym)
    shift = t - dl.d_t[row]
    nrow = jnp.where(has_entry, dl.d_nrow[row], 0)
    return dict(donor=donor, rot=rot, shift=shift, nrow=nrow, d2=d2)


STEP_DELAY = 20.0               # ns: typical crossing time minus step time (drift + propagation + shaping), the
                                # estimate that places the on-spill microbunch fold of a moved digi's step


def cond_scalars(c):
    """The digitiser constants the transfer needs (from trkfastsim.digi.digicond.Conditions): TDC window scalars as
    the digitiser applies them, the microbunch period (on-spill: step times are folded modulo it; 0 off-spill) and per
    unique straw the TDC time offsets [rows, 2] (zero with overrideDbTimeOffsets), the ADC pedestals and whether the
    straw is an all-hits straw (AllHitsStraw / AllHitsPlanes: the wider acceptance)."""
    from trkfastsim.digi import digicond as D
    ewend = int(c.tdc_response(c.eventWindowLength - c.electronicsTimeDelay))
    upper = int(c.digitizationEndTDC) if c.onspill else ewend
    us = np.arange(D.NUSTRAWS)
    plane = us // D.NSTRAWS // D.NPANELS
    ra = ((us % D.NSTRAWS) >= int(c.allStraw)) & np.isin(plane, np.asarray(c.allPlanes, np.int64))
    off = np.zeros((D.NUSTRAWS, 2)) if c.overrideDbTimeOffsets else np.asarray(c.a["time_offsets"], float)
    t_search = float(c.digitizationStart - c.timeFromProtonsToDRMarker - c.flashBuffer)
    return dict(lsb=float(c.TDCLSB), start=int(c.digitizationStartTDC), upper=upper, ewend=ewend, t_search=t_search,
                max_tdc=int(c.maxTDC), max_adc=int(c.maxADC), etd=float(c.electronicsTimeDelay),
                mb=float(c.mbtime) if c.onspill else 0.0,
                off=off, ped=np.asarray(c.a["adc_ped"], np.int64), ra=ra.astype(bool))


_SCALARS = ("lsb", "start", "upper", "ewend", "t_search", "max_tdc", "max_adc", "etd", "mb")


def _width(limit, smallest=np.int32):
    """The narrowest of smallest, int32, int64 that holds 0..limit (the copy width of a clipped digi column)."""
    for d in (smallest, np.int32, np.int64):
        if limit <= np.iinfo(d).max:
            return d
    raise OverflowError(f"digi column limit {limit} does not fit int64")


def _capacity(dl, donor):
    """Rows of the transfer buffer: the drawn donors' digi total rounded up to a power of two (at least 1024)."""
    import jax.numpy as jnp
    lengths = jnp.where(donor >= 0, dl.offsets[jnp.maximum(donor, 0) + 1] - dl.offsets[jnp.maximum(donor, 0)], 0)
    total = int(jnp.sum(lengths))
    return 1 << max(10, int(np.ceil(np.log2(max(total, 1)))))


def _transfer_kernel(dl, donor, rot, shift, off, ped, ra, capacity, lsb, start, upper, ewend, t_search, max_tdc,
                     max_adc, etd, mb):
    import jax.numpy as jnp
    from jax import lax
    from hepsimlib import donors as HD
    from trkfastsim.digi import digitize as D
    ev, src, valid, _, overflow = HD.gather_rows_jax(dl.offsets, donor, capacity)
    g = dl.g
    us_d = g["us"][src].astype(jnp.int64)
    us = dl.perm[rot[ev], us_d].astype(jnp.int64)
    nst = D.NSTRAWS
    up = us // nst
    sid = ((up // D.NPANELS) << 10) | ((up % D.NPANELS) << 7) | (us % nst)
    sh = shift[ev].astype(jnp.float64)[:, None]
    t_d = dl.d_t[jnp.maximum(donor, 0)].astype(jnp.float64)[ev][:, None]
    rel = g["t_rel"][src].astype(jnp.float64)            # donor crossing time - donor entry time (as digitised)
    if mb > 0:
        # on-spill the digitiser folds step times modulo the microbunch. The donor digi's step time is estimated as
        # its crossing time less STEP_DELAY, kept inside the microbunch it was folded into; the query's step time is
        # that plus the entry-time shift, folded again, and the crossing time moves with it (dt 0 for a donor drawn
        # for itself).
        s_d = jnp.clip(rel + t_d - STEP_DELAY, 0.0, mb * (1.0 - 1e-12))
        dt = sh - mb * jnp.floor((s_d + sh) / mb)
    else:
        dt = sh
    t_analog = rel + t_d + dt
    # TDC: the donor's count moved by the time change and the straws' offset difference, at the donor's sub-count
    # phase (estimated without the donor's jitter, which is not kept)
    off_d, off_r = off[us_d], off[us]
    phase = jnp.mod(g["tdc_frac"][src].astype(jnp.float64) - off_d / lsb, 1.0)
    raw = g["tdc"][src].astype(jnp.int64) + jnp.floor(phase + (dt + off_d - off_r) / lsb).astype(jnp.int64)
    tdc = jnp.clip(raw, 0, max_tdc)
    ok_all = jnp.all((raw >= 0) & (tdc < ewend), axis=1)
    # normal straws: the TDC window, and the threshold search starts at t_search (digitizationStart less the proton
    # marker time and the flash buffer), so no crossing before it is found
    ok_norm = jnp.all((tdc > start) & (tdc < upper) & (t_analog >= t_search), axis=1)
    keep = valid & jnp.where(ra[us], ok_all, ok_norm)
    adc = jnp.clip(g["adc"][src].astype(jnp.int64) + (ped[us] - ped[us_d])[:, None], 0, max_adc)
    n = jnp.sum(keep)
    # kept rows first, in the digitiser's order (event, StrawId, time): the rotation permutes straw ids. Ties keep the
    # (event, donor digi) order (the row index is the last key), so this is numpy's stable lexsort of the kept rows.
    iota = jnp.arange(capacity, dtype=jnp.int64)
    *_, order = lax.sort(((~keep).astype(jnp.int32), ev.astype(jnp.int64), sid, t_analog[:, 0], iota), num_keys=5)
    # the integer digi columns leave the device at their stored widths (transfer widens them to int64 on the host: the
    # same values with about a third of the bytes to copy); the step column is all -1 and is made on the host
    out = dict(ev=ev, sid=sid.astype(jnp.int32), tdc=tdc.astype(_width(max_tdc)), tot=g["tot"][src],
               pmp=g["pmp"][src], adc=adc.astype(_width(max_adc, np.int16)), t_analog=t_analog)
    return {k_: v[order] for k_, v in out.items()}, n, overflow


_KERNELS = {}
_SLICES = {}


def transfer(dl, draw, cs):
    """The drawn donors' digis moved to the queries (host arrays, digi_jax layout; ev = event index, step -1).
    draw: sample's output; cs: cond_scalars."""
    import jax
    import jax.numpy as jnp
    donor = draw["donor"]
    cap = _capacity(dl, donor)
    sc = tuple(cs[k] for k in _SCALARS)
    key = (cap,) + sc
    if key not in _KERNELS:
        _KERNELS[key] = jax.jit(lambda dl_, d, r, s, o, pd, ra: _transfer_kernel(dl_, d, r, s, o, pd, ra, cap, *sc))
    out, n, overflow = _KERNELS[key](dl, donor, draw["rot"], draw["shift"], jnp.asarray(cs["off"], jnp.float64),
                                     jnp.asarray(cs["ped"], jnp.int64), jnp.asarray(cs["ra"], bool))
    h = jax.device_get(dict(n=n, overflow=overflow))
    n = int(h["n"])
    if int(h["overflow"]):
        raise OverflowError("hit library transfer: capacity exceeded")
    # sorted on the device (the kernel), kept rows first. Only the first m >= n rows are copied, m rounded up to a
    # sixteenth of the capacity (one jitted slice per m: at most 17 per capacity, so new data soon compiles nothing),
    # then cut to n on the host and widened to the digitiser's dtypes: compact, writable arrays (a view would keep the
    # whole copied buffer alive, read-only)
    q = max(cap // 16, 1)
    m = min(cap, -(-n // q) * q)
    if m not in _SLICES:
        _SLICES[m] = jax.jit(lambda o: {k: v[:m] for k, v in o.items()})
    host = jax.device_get(_SLICES[m](out))
    res = dict(ev=np.array(host["ev"][:n]))
    res.update({k: np.array(host[k][:n], np.int64) for k in ("sid", "tdc", "tot", "pmp", "adc")})
    res["step"] = np.full((n, 2), -1, np.int64)
    res["t_analog"] = np.array(host["t_analog"][:n], np.float64)
    return res
