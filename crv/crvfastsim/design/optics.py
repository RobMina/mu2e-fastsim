"""Expected photoelectrons per counter end for a crossing of a designed counter (the "scaled optics" model).

The stock response (MakeCrvPhotons) reads photon arrival probabilities from a lookup table made for one counter
cross-section and fiber (v6: 19.28 x 50.84 mm scintillator core, two 1.4 mm fibers 26 mm apart) and one length.
For a designed counter this model:
  1. maps the local point into the table: thickness and width scaled by the ratio of scintillator cores (the coating
     around the core gives no light, as in stock), length by the distance to the read-out end; beyond the table's
     length the last bin is extended with the table's own attenuation length (photons.table_propagation);
  2. multiplies the arrival probability by a capture factor (d / d_stock)^alpha_d x (P_table / P_core)^alpha_g:
     alpha_d from the stock pair of fiber yields (CRV-T 1.8 mm 39794 vs 1.4 mm 30482 photons/MeV, the way stock
     itself models the fiber), P the core perimeter (light reaching the fibers falls with the reflecting surface);
  3. mean number of photons: yield x photon_yield_scale x visible energy (Bethe mean x path), the visible energy
     spread evenly along the chord; photoelectrons per arrival from the SiPM model (fire probability at the
     overvoltage, the 4 x 4 dead centre, mean cross-talk), times a calibration scale fitted to the full chain at the
     nominal design (pe_scale, default 1).
Cherenkov light and fluctuations of the visible energy are not modelled (folded into pe_scale at nominal).
Steps 1-2 are an approximation with no stock counterpart: new lookup tables from the stock optical simulation are
the stock alternative.

``table_mode="native"`` is that alternative: the counter's own tables (crvfastsim.lookupgen, made for its
cross-section and fiber) are read at the local point itself, with no capture factor; the sector yield is taken back
to the 1.4 mm fiber the tables are normalised to (yield x (1.4 / stock fiber)^alpha_d), and ``native_model_scale``
puts the generator's optical model on the scale of the released tables that photon_yield_scale and pe_scale were set
with (default 1 / 1.164, current / v6 scintillation light on the stock 3200 mm counter, docs/lookupgen.md). Native
mode reads triangular counters (module.py): x from the centroid towards the apex (orient u + T / 6), |y|, one fiber;
it is the only mode that does.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mu2efastsim import eloss, materials
from ..response import photons as PH
from ..response import sipm as SI

FIBER_ALPHA = math.log(39794.0 / 30482.0) / math.log(1.8 / 1.4)
COATING = (0.26, 0.25)   # mm: counter half thickness / half width minus the v6 table's scintillator core (19.80 x 51.34)
N_SAMPLES = 8             # points along a chord
TABLE_MODES = ("scaled", "native")
V6_OVER_CURRENT = 1.0 / 1.164   # released (v6) over generated (current model) scintillation light, docs/lookupgen.md


@dataclass(frozen=True)
class OpticsConfig:
    alpha_d: float = FIBER_ALPHA
    alpha_g: float = 1.0
    photon_yield_scale: float = 0.84     # Run 2 CrvPhotons photonYieldScaleFactor
    pe_scale: float = 1.0                # calibration to the full chain at the nominal design
    aging: float = 1.0                   # light-yield factor (1 = new)
    table_mode: str = "scaled"           # "scaled": stock tables scaled to the counter; "native": its own tables
    native_model_scale: float = V6_OVER_CURRENT   # native tables: generated optical model -> released-table scale

    def __post_init__(self):
        if self.table_mode not in TABLE_MODES:
            raise ValueError(f"table_mode must be one of {TABLE_MODES}")


def pe_per_arrival(s=SI.SiPMConfig()):
    """Mean PE per photon reaching a SiPM: fire probability at Vov, active pixel fraction, mean cross-talk."""
    fire = s.p1 * (1.0 - math.exp(-s.overvoltage / s.p2))
    active = 1.0 - 16.0 / (s.n_pixels_x * s.n_pixels_y)
    return fire * active / (1.0 - s.cross_talk)


DELAY_STATS = ("mean", "m2", "q10", "q50")   # TableModel.dstat keys: per-bin photon delay moments and quantiles [ns]
C_MM_NS = 299.792458                          # muon speed (beta = 1) along the chord [mm/ns]


@dataclass
class TableModel:
    """Arrival probability at SiPM 0 of one lookup table on its (|x|, y, z) scintillation grid, and (dstat) the
    per-bin photon delay statistics of the same grid (from_lookup; None for test doubles: arrival times then carry
    only the propagation along the counter, d * inv_v, with no spread)."""
    name: str
    prob: np.ndarray       # [nx, ny, nz]
    ex: np.ndarray
    ey: np.ndarray
    ez: np.ndarray
    half: tuple            # table half thickness, width, length
    atten: float           # mm
    reflector: int
    fold_x: bool = True    # the table holds |x| (stock); False: signed x (triangular counters)
    fold_y: bool = False   # the table holds |y| (triangular counters: one fiber on the symmetry axis)
    inv_v: float = 1.0 / 170.0   # inverse signal speed along the counter [ns/mm] (table_propagation for real tables)
    dstat: dict = None     # DELAY_STATS -> [nx, ny, nz] float64 (delay_stats)

    @classmethod
    def from_lookup(cls, L):
        E = L.edges
        nx, ny, nz = len(E["x"]) - 1, len(E["y"]) - 1, len(E["z"]) - 1
        p = L.tables["scint"].prob.astype(np.float64).reshape(nx, ny, nz)
        inv_v, atten = PH.table_propagation(L)
        return cls(L.name, p, E["x"], E["y"], E["z"], (L.half_thickness, L.half_width, L.half_length),
                   atten, int(L.reflector), bool(E["x"][0] >= 0), bool(E["y"][0] >= 0), float(inv_v),
                   {k: v.reshape(nx, ny, nz) for k, v in delay_stats(L).items()})

    def perimeter(self):
        return 4.0 * (self.half[0] + self.half[1])

    def bins(self, x, y, d):
        """The table bins of the points (x, y, d) as prob_at and delay_at look them up: (flat bin index into the
        [nx, ny, nz] tables, ok, extra distance beyond the table's length). Pass it back as ``bins=`` to reuse one
        lookup for several statistics of the same points."""
        return self._bin(x, y, d)

    def _bin(self, x, y, d):
        """Table bins of the points (cached for the last x, y, d arrays: prob_at and delay_at bin the same points)."""
        last = self.__dict__.get("_bin_last")
        if last is not None and last[0] is x and last[1] is y and last[2] is d:
            return last[3]
        res = self._bin_eval(x, y, d)
        self.__dict__["_bin_last"] = (x, y, d, res)
        return res

    def _bin_eval(self, x, y, d):
        zt = d - self.half[2]
        zlast = 0.5 * (self.ez[-2] + self.ez[-1])
        beyond = zt > zlast
        zq = np.where(beyond, zlast, zt)
        xq = np.abs(x) if self.fold_x else x
        yq = np.abs(y) if self.fold_y else y
        bx, by, bz = (PH.find_bin(self.ex, xq), PH.find_bin(self.ey, yq), PH.find_bin(self.ez, zq))
        ok = (bx >= 0) & (by >= 0) & (bz >= 0)
        flat = np.ravel_multi_index((np.maximum(bx, 0), np.maximum(by, 0), np.maximum(bz, 0)), self.prob.shape)
        return flat, ok, np.where(beyond, zt - zlast, 0.0)       # one int64 per point (not three): scoring memory

    def prob_at(self, x, y, d, dtype=np.float64, bins=None):
        """Arrival probability at the SiPM of the -z end for table-frame |x|, y and distance d from that end.
        bins: None, or self.bins(x, y, d) of the same points."""
        b, ok, extra = self._bin(x, y, d) if bins is None else bins
        p = np.where(ok, np.take(self.prob, b), 0.0)
        p = np.where(extra > 0, p * np.exp(-extra / self.atten), p)
        return p.astype(dtype)

    def delay_at(self, x, y, d, stat="mean", bins=None):
        """Photon delay statistic (DELAY_STATS; "m2" the second moment) [ns] at the same points as prob_at: the bin's
        value, beyond the table's length shifted by the extra propagation (extra distance x inv_v). bins: as
        prob_at."""
        b, ok, extra = self._bin(x, y, d) if bins is None else bins
        s = extra * self.inv_v
        if self.dstat is None:                          # test doubles: propagation only, no spread
            t = (d * self.inv_v).astype(np.float64)
            return t * t if stat == "m2" else t
        if stat == "m2":
            mu = np.where(ok, np.take(self.dstat["mean"], b), 0.0)
            return np.where(ok, np.take(self.dstat["m2"], b), 0.0) + 2 * mu * s + s * s
        return np.where(ok, np.take(self.dstat[stat], b), 0.0) + s


def delay_stats(L, chunk=1 << 18):
    """Per-bin photon delay statistics of the scintillation table [N] (float64): mean, second moment and the 10 % and
    50 % quantiles of the delay (weights index = delay in ns, as the stock sampler draws them; the bin centre i + 0.5
    for the quantiles' interpolation). With a fibre-emission decay time tau (0 in the v6 tables) the Gamma(n, tau)
    emission delays are added: mean + E[n] tau, second moment by the variance E[n] tau^2 + Var(n) tau^2, quantiles
    shifted by E[n] tau. Bins with no weights get 0."""
    T = L.tables["scint"]
    n = len(T.prob)
    out = {k: np.zeros(n) for k in DELAY_STATS}
    for a in range(0, n, chunk):
        w = T.delays[a:a + chunk].astype(np.float64)
        s = w.sum(1)
        ok = s > 0
        sn = np.where(ok, s, 1.0)
        i = np.arange(w.shape[1], dtype=np.float64)
        mu = (w @ i) / sn
        m2 = (w @ (i * i)) / sn
        c = np.cumsum(w, 1) / sn[:, None]
        for q, key in ((0.1, "q10"), (0.5, "q50")):
            j = np.argmax(c >= q, axis=1)
            cprev = np.where(j > 0, c[np.arange(len(j)), np.maximum(j - 1, 0)], 0.0)
            cj = c[np.arange(len(j)), j]
            frac = np.where(cj > cprev, (q - cprev) / np.where(cj > cprev, cj - cprev, 1.0), 0.5)
            out[key][a:a + chunk] = np.where(ok, j + frac, 0.0)
        out["mean"][a:a + chunk] = np.where(ok, mu, 0.0)
        out["m2"][a:a + chunk] = np.where(ok, m2, 0.0)
    tau = float(getattr(L, "fiber_decay_time", 0.0) or 0.0)
    if tau > 0:
        e = T.emis.astype(np.float64)
        es = np.where(e.sum(1) > 0, e.sum(1), 1.0)
        j = np.arange(e.shape[1], dtype=np.float64)
        en = (e @ j) / es
        evar = (e @ (j * j)) / es - en * en
        mu0 = out["mean"].copy()
        out["mean"] = mu0 + en * tau
        out["m2"] = out["m2"] - mu0 ** 2 + (en * tau ** 2 + evar * tau ** 2) + out["mean"] ** 2
        out["q10"] = out["q10"] + en * tau
        out["q50"] = out["q50"] + en * tau
    return out


def capture_factor(t, w, d, d_stock, tab, cfg):
    core_t, core_w = t / 2 - COATING[0], w / 2 - COATING[1]
    if core_t <= 0 or core_w <= 0:
        raise ValueError("counter thinner than its coating")
    geo = (tab.perimeter() / (4.0 * (core_t + core_w))) ** cfg.alpha_g
    return (d / d_stock) ** cfg.alpha_d * geo


def expected_pe(local_in, local_out, halflen, p_mu, table, yield_per_mev, d, d_stock, sides, cfg=OpticsConfig(),
                dtype=np.float64, times=None, n_samples=N_SAMPLES):
    """[n, 2] expected PE at the -l end (side 0) and the +l end (side 1), summed over the two fibers, for chords from
    local_in to local_out (counter-local thickness, width, length, mm) of counters with half lengths halflen [n, 3];
    p_mu [n] muon momentum [MeV/c]; sides: the read-out sides (module.readout_sides). Unread sides are 0.
    times: None, or a DELAY_STATS key: also return the photon arrival time at each end relative to the chord's entry
    (arrival_moments): (pe, t [n, 2], var [n, 2]). n_samples: points per chord (1 for a point deposit)."""
    local_in, local_out = np.asarray(local_in, dtype), np.asarray(local_out, dtype)
    halflen = np.asarray(halflen, dtype)
    n = len(local_in)
    out = np.zeros((n, 2), dtype)
    if n == 0:
        return out if times is None else (out, np.zeros((n, 2)), np.zeros((n, 2)))
    path = np.linalg.norm(local_out - local_in, axis=1)
    dedx = eloss.dedx_restricted(materials.POLYSTYRENE, np.asarray(p_mu, np.float64), np.inf)
    nphot = (yield_per_mev * cfg.photon_yield_scale * dedx * path).astype(dtype)
    core_t = halflen[:, 0] - COATING[0]
    core_w = halflen[:, 1] - COATING[1]
    cap = capture_factor(2 * float(halflen[0, 0]), 2 * float(halflen[0, 1]), d, d_stock, table, cfg)
    scale = nphot * dtype(cap * pe_per_arrival() * cfg.pe_scale * cfg.aging) / n_samples
    f = (np.arange(n_samples, dtype=dtype) + 0.5) / n_samples
    pts = local_in[:, None, :] + (local_out - local_in)[:, None, :] * f[None, :, None]   # [n, K, 3]
    inside = (np.abs(pts[..., 0]) < core_t[:, None]) & (np.abs(pts[..., 1]) < core_w[:, None])
    xt = pts[..., 0] * (table.half[0] / core_t[:, None])
    yt = pts[..., 1] * (table.half[1] / core_w[:, None])
    yts = (yt, -yt)                                                                     # SiPMs of both fibers
    return _light_per_side(table, xt, yts, pts, local_in, local_out, halflen, inside, sides, scale, out, times, dtype)


def _light_per_side(table, xt, yts, pts, local_in, local_out, halflen, inside, sides, scale, out, times, dtype):
    """Expected PE (and with times the arrival moments) of each read-out side, one side at a time: one table lookup
    per point and fiber serves the probability and every delay statistic, and only one side's lookups are alive."""
    n = len(pts)
    t_all, v_all = np.zeros((n, 2)), np.zeros((n, 2))
    for side in sides:
        dist = (pts[..., 2] + halflen[:, None, 2]) if side == 0 else (halflen[:, None, 2] - pts[..., 2])
        lookups = {(side, k): _lookup(table, xt, y, dist) for k, y in enumerate(yts)}
        p = 0
        for k in range(len(yts)):
            p = p + lookups[side, k][1].astype(dtype)
        out[:, side] = scale * np.where(inside, p, 0).sum(1)
        if times is not None:
            t, v = arrival_moments(table, xt, yts, pts, local_in, local_out, halflen, inside, (side,), times, dtype,
                                   lookups)
            t_all[:, side], v_all[:, side] = t[:, side], v[:, side]
    if times is None:
        return out
    return out, t_all.astype(dtype), v_all.astype(dtype)


def _lookup(table, x, y, d):
    """One table lookup of the points: (bins, float64 arrival probability), reused by expected_pe and
    arrival_moments for the probability and every delay statistic of the same points."""
    b = table.bins(x, y, d)
    return b, table.prob_at(x, y, d, np.float64, bins=b)


def arrival_moments(table, xt, yts, pts, local_in, local_out, halflen, inside, sides, stat="mean",
                    dtype=np.float64, lookups=None):
    """Photon arrival time at each read-out end of a chord [n, 2] (ns, from the muon's entry into the counter) and
    its variance [n, 2]: the arrival-probability-weighted mixture over the chord's points (and fibers, yts) of the
    muon's flight time to the point (f x path / c) plus the bin's photon delay (TableModel.delay_at ``stat``; the
    variance from the delay's second moment). Unread ends and chords with no light: 0, 0. lookups: None, or the
    {(side, fiber index in yts): _lookup} expected_pe already made for these points."""
    n = len(pts)
    t_out, v_out = np.zeros((n, 2)), np.zeros((n, 2))
    path = np.linalg.norm(np.asarray(local_out, np.float64) - np.asarray(local_in, np.float64), axis=1)
    f = (np.arange(pts.shape[1]) + 0.5) / pts.shape[1]
    tof = (path[:, None] * f[None, :]) / C_MM_NS                                         # [n, K]
    for side in sides:
        dist = (pts[..., 2] + halflen[:, None, 2]) if side == 0 else (halflen[:, None, 2] - pts[..., 2])
        sw = st = s2 = 0.0
        look = [lookups[side, k] if lookups is not None else _lookup(table, xt, yt, dist) for k, yt in enumerate(yts)]
        for yt, (b, p) in zip(yts, look):
            w = np.where(inside, p, 0.0)
            dt = table.delay_at(xt, yt, dist, stat, bins=b) + tof
            m2 = (table.delay_at(xt, yt, dist, "m2", bins=b) + 2 * tof * table.delay_at(xt, yt, dist, "mean", bins=b)
                  + tof * tof)
            sw, st, s2 = sw + w.sum(1), st + (w * dt).sum(1), s2 + (w * m2).sum(1)
        lit = sw > 0
        swn = np.where(lit, sw, 1.0)
        t_out[:, side] = np.where(lit, st / swn, 0.0)
        m2mix = np.where(lit, s2 / swn, 0.0)
        mu = t_out[:, side]
        if stat != "mean":           # the spread is about the mixture mean, whatever location statistic t is
            sm = 0.0
            for yt, (b, p) in zip(yts, look):
                w = np.where(inside, p, 0.0)
                sm = sm + (w * (table.delay_at(xt, yt, dist, "mean", bins=b) + tof)).sum(1)
            mu = np.where(lit, sm / swn, 0.0)
        v_out[:, side] = np.maximum(m2mix - mu ** 2, 0.0)
    return t_out.astype(dtype), v_out.astype(dtype)


def light_yield_profile(halflen, table, yield_per_mev, d, d_stock, sides, cfg=OpticsConfig(), npos=25,
                        p_mu=1000.0, dtype=np.float64):
    """Expected PE of the better-read end for a muon crossing the counter at normal incidence through its width centre,
    at npos positions along the length (50 mm from each end): [npos]."""
    halflen = np.asarray(halflen, float)
    z = np.linspace(-halflen[2] + 50.0, halflen[2] - 50.0, npos)
    a = np.stack([np.full(npos, -halflen[0]), np.zeros(npos), z], 1)
    b = np.stack([np.full(npos, halflen[0]), np.zeros(npos), z], 1)
    pe = expected_pe(a, b, np.broadcast_to(halflen, (npos, 3)), np.full(npos, p_mu), table, yield_per_mev, d,
                     d_stock, sides, cfg, dtype)
    return pe.max(1)


def native_yield(yield_per_mev, d_stock, cfg=OpticsConfig()):
    """Sector scintillation yield taken back to the 1.4 mm fiber the generated tables are normalised to."""
    return yield_per_mev * (1.4 / d_stock) ** cfg.alpha_d


def check_native_table(table, halflen, triangle):
    """A native table must be made for the counter: the frame of its profile, and its header's scintillator half
    dimensions equal to the bar's minus one coating (< 1 mm; the same on both axes within 0.02 mm, the stock
    table's 0.26 / 0.25 mm included). Returns the coating along the thickness [mm]."""
    if triangle != (not table.fold_x and table.fold_y):
        raise ValueError(f"table {table.name}: frame does not match a {'triangular' if triangle else 'rectangular'} "
                         "counter (native tables are made for the counter's own profile)")
    c = halflen[0] - table.half[0]
    if not 0.0 <= c < 1.0 or abs((halflen[1] - table.half[1]) - c) > 0.02:
        raise ValueError(f"table {table.name}: cross-section {2 * (table.half[0] + c):.2f} x "
                         f"{2 * (table.half[1] + c):.2f} mm is not the counter's {2 * halflen[0]:.2f} x "
                         f"{2 * halflen[1]:.2f} mm")
    return c


def expected_pe_native(local_in, local_out, halflen, p_mu, table, yield_per_mev, d_stock, sides, orient,
                       cfg=OpticsConfig(), dtype=np.float64, times=None, n_samples=N_SAMPLES):
    """expected_pe with the counter's own table (``table_mode`` "native", module docstring). orient [n]: 0 for
    rectangles (two fibers, the table frame is the counter frame), +1 / -1 for triangular prisms (one fiber; table
    x = orient u + T / 6, |y|). Points in the coating give no light. times: as expected_pe."""
    local_in, local_out = np.asarray(local_in, dtype), np.asarray(local_out, dtype)
    halflen = np.asarray(halflen, dtype)
    n = len(local_in)
    out = np.zeros((n, 2), dtype)
    if n == 0:
        return out if times is None else (out, np.zeros((n, 2)), np.zeros((n, 2)))
    orient = np.asarray(orient)
    tri = bool(orient[0] != 0)
    coat = check_native_table(table, np.asarray(halflen[0], np.float64), tri)
    path = np.linalg.norm(local_out - local_in, axis=1)
    dedx = eloss.dedx_restricted(materials.POLYSTYRENE, np.asarray(p_mu, np.float64), np.inf)
    nphot = (native_yield(yield_per_mev, d_stock, cfg) * cfg.photon_yield_scale * dedx * path).astype(dtype)
    scale = nphot * dtype(pe_per_arrival() * cfg.pe_scale * cfg.aging * cfg.native_model_scale) / n_samples
    f = (np.arange(n_samples, dtype=dtype) + 0.5) / n_samples
    pts = local_in[:, None, :] + (local_out - local_in)[:, None, :] * f[None, :, None]   # [n, K, 3]
    if tri:
        t, w = 2 * halflen[:, None, 0], 2 * halflen[:, None, 1]
        xt = orient[:, None].astype(dtype) * pts[..., 0] + t / 6
        yt = pts[..., 1]
        ln = np.hypot(w / 2, t)
        inside = (-xt <= t / 3 - coat) & ((w / 2) * xt + t * np.abs(yt) <= w * t / 3 - coat * ln)
    else:
        xt, yt = pts[..., 0], pts[..., 1]
        inside = (np.abs(xt) < table.half[0]) & (np.abs(yt) < table.half[1])
    yts = (yt,) if tri else (yt, -yt)                                                  # rectangles: both fibers
    return _light_per_side(table, xt, yts, pts, local_in, local_out, halflen, inside, sides, scale, out, times, dtype)


def light_yield_profile_native(halflen, table, yield_per_mev, d_stock, sides, triangle, cfg=OpticsConfig(),
                               npos=25, p_mu=1000.0, dtype=np.float64):
    """light_yield_profile with the counter's own table. Rectangles: the same crossing (normal incidence through the
    width centre, between the two fibers). Triangles: the layer crossing midway between neighbouring fibers (a
    quarter width from a prism's centre line), half its height in each of the two prisms it crosses; per end the
    two are summed (the finder's same-plus-adjacent sum), then the better end is taken."""
    halflen = np.asarray(halflen, float)
    z = np.linspace(-halflen[2] + 50.0, halflen[2] - 50.0, npos)
    hl = np.broadcast_to(halflen, (npos, 3))
    pm = np.full(npos, p_mu)
    if not triangle:
        a = np.stack([np.full(npos, -halflen[0]), np.zeros(npos), z], 1)
        b = np.stack([np.full(npos, halflen[0]), np.zeros(npos), z], 1)
        pe = expected_pe_native(a, b, hl, pm, table, yield_per_mev, d_stock, sides, np.zeros(npos, int), cfg, dtype)
        return pe.max(1)
    t, q = halflen[0], halflen[1] / 2
    up_a = np.stack([np.full(npos, -t), np.full(npos, q), z], 1)       # apex-up prism: base half
    up_b = np.stack([np.zeros(npos), np.full(npos, q), z], 1)
    dn_a = np.stack([np.zeros(npos), np.full(npos, -q), z], 1)         # its apex-down neighbour: its base half
    dn_b = np.stack([np.full(npos, t), np.full(npos, -q), z], 1)
    pe_up = expected_pe_native(up_a, up_b, hl, pm, table, yield_per_mev, d_stock, sides, np.ones(npos, int), cfg,
                               dtype)
    pe_dn = expected_pe_native(dn_a, dn_b, hl, pm, table, yield_per_mev, d_stock, sides, -np.ones(npos, int), cfg,
                               dtype)
    return (pe_up + pe_dn).max(1)
