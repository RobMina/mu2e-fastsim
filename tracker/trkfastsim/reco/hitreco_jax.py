"""JAX twin of hitreco.straw_hits (StrawHitReco port): same float32/float64 casts, padded shape-stable batches.

The numpy module is the reference. On CPU the outputs are bitwise equal to it (tests/test_reco_jax.py); on GPU
agreement is checked in float32 ulp (`reco-vr1 --jax`). Every product that the stock build rounds before an add
(tdc x tdcLSB in calibrateTimes, the energy grid, PieceLine's (x - xval) x slope, wpRes' outer term, wireLengthBuffer x
wpRes, endSign x wdist, dw x direction in the position, x*x and y*y in Rho) goes through `_rounded`, which XLA cannot
fuse into the add (one fused multiply-add) as its CPU backend otherwise would. Every division by a scalar (PieceLine's
bin width, the TOT bin widths, nADCPreSamples) goes through `_div`, so it is the IEEE quotient and not XLA's
reciprocal product.
Settings are runtime data (no recompile per Mu2eBO point); only the padded sizes set the compiled shape.
The StrawResponse tables (energy grid width, centralWirePos, truncation constants, per-straw velocity) are conditions
data, as in hitreco (Offline v13_52_00, SimJob MDC2025bj: Run 1A tables by default, Run 2 by its epilog); the table
lengths and the TOT grid set the compiled shape.
"""
import jax
import jax.numpy as jnp
import numpy as np

from hepsimkernels.device.shapes import bucket as _bucket

from .hitreco import FLAG, INV3, SH_SETTINGS, time_offsets, unique_panel, unique_straw

jax.config.update("jax_enable_x64", True)

F32, F64 = jnp.float32, jnp.float64
SH_KEYS = ("minT", "maxT", "minE", "maxE", "minR", "maxR")


HIT_LO = 1024   # smallest padded digi count (power-of-two buckets above: a run of batches compiles a few shapes)


def bucket(n, lo=HIT_LO):
    """Padded size: next power of two (>= lo), so a run of batches compiles a handful of shapes
    (hepsimkernels.device.shapes.bucket with this module's floor as the default)."""
    return _bucket(n, lo)


def pack_digis(d, npre, n_pad=None, ns_pad=None):
    """Flat digi arrays (hitreco.read_digis) -> padded device inputs; host glue, O(n)."""
    n = len(d["ev"])
    n_pad = n_pad or bucket(n, HIT_LO)
    ns = int(d["nadc"].max()) if n else npre + 1
    ns_pad = ns_pad or max(ns, npre + 1)
    start = np.concatenate([[0], np.cumsum(d["nadc"])[:-1]]).astype(np.int64)
    pos = np.arange(len(d["adc"])) - np.repeat(start, d["nadc"])
    adc = np.zeros((n_pad, ns_pad), np.int64)
    adc[np.repeat(np.arange(n), d["nadc"]), pos] = d["adc"]
    nadc = np.zeros(n_pad, np.int64)
    nadc[:n] = d["nadc"]

    def pad(a, dt):
        out = np.zeros(n_pad, dt)
        out[:n] = a
        return out

    sid = d["sid"].astype(np.int64)
    return {"n": n, "us": pad(unique_straw(sid), np.int64), "tdc0": pad(d["tdc0"], np.int64), "tdc1": pad(d["tdc1"], np.int64),
            "tot0": pad(d["tot0"], np.int64), "tot1": pad(d["tot1"], np.int64), "pbt": pad(d["pbt"][d["ev"]], np.float64),
            "adc": adc, "nadc": nadc, "valid": pad(np.ones(n, bool), bool)}


def device_conditions(cond):
    """Conditions dict (hitreco.load_conditions) -> arrays and scalars for the jitted kernel."""
    sc, st = cond["scalar"], cond["straw"]
    c = {k: jnp.asarray(np.asarray(st[k], np.float64)) for k in
         ("midx", "midy", "midz", "dirx", "diry", "dirz", "hlen", "toff_hv", "toff_cal", "dead", "noisy", "halfvp")}
    for k in ("halfvpscale", "centres", "resslope", "totdtime", "totderror"):
        c[k] = jnp.asarray(np.asarray(cond[k], np.float64))
    for k in ("tdcLSB", "adcLSB", "totLSB", "strawGain", "eionPerQ", "pmpScaleAvg", "strawOuterRadius"):
        c[k] = jnp.float64(sc[k])
    for k in ("ebin", "central", "wbuf", "slfac", "errfac"):
        c[k] = jnp.float64(cond[k])
    delay, panel, hv, cal = time_offsets(cond)
    c.update(delay=jnp.float64(delay), toff_panel=jnp.asarray(panel), toff_strawhv=jnp.asarray(hv),
             toff_strawcal=jnp.asarray(cal))
    c["tot_bins"] = tuple(cond["tot_bins"])
    c["npre"] = int(sc["nADCPreSamples"])
    return c


def _zero(x):
    """An int64 zero the compiler cannot see through (min(|x|, 0) of an input), made once per trace: of int inputs
    directly, of float inputs from their bits (shifted, so that |.| cannot overflow)."""
    x = jnp.ravel(jnp.asarray(x))
    if jnp.issubdtype(x.dtype, jnp.floating):
        x = jax.lax.bitcast_convert_type(x.astype(F64), jnp.int64) >> 1
    return jnp.minimum(jnp.min(jnp.abs(x.astype(jnp.int64))), 0)


def _rounded(p, z):
    """The product p (float64 or float32) rounded on its own: XLA's CPU backend would otherwise fuse it into a following
    add (one fused multiply-add), which the stock build does not do (as trigger.device.exact.g)."""
    if p.dtype == F32:
        return jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(p, jnp.int32) | z.astype(jnp.int32), F32)
    return jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(p, jnp.int64) | z, F64)


def _div(a, b):
    """a / b with its IEEE quotient. XLA compiles a division by a scalar (broadcast or constant) as a product with the
    reciprocal, an ulp off wherever the reciprocal is inexact (the Run 2 0.1 keV bins, nADCPreSamples 3), so the divisor
    is made per element: its bits ORed with an elementwise zero the compiler cannot see through (as
    trigger.device.exact.div; a trace-wide scalar zero would leave it a broadcast scalar)."""
    a = jnp.asarray(a)
    b = jnp.asarray(b)
    dt = jnp.result_type(a.dtype, b.dtype)
    shp = jnp.broadcast_shapes(a.shape, b.shape)
    a, b = jnp.broadcast_to(a.astype(dt), shp), jnp.broadcast_to(b.astype(dt), shp)
    it = jnp.int64 if dt == F64 else jnp.int32
    z = jnp.minimum(jnp.abs(jax.lax.bitcast_convert_type(a, it) >> 1), 0)
    return a / jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(b, it) | z, dt)


def _egrid(n, c, z):
    """StrawResponse's energy grid (keV), edep[i] = eBinWidth * i, stored (rounded) before PieceLine subtracts it."""
    return _rounded(jnp.arange(n) * c["ebin"], z)


def _pieceline(xv, yv, x, z):
    """StrawResponse::PieceLine in its operation order: slope = dy / xbin, then yval + (x - xval) * slope; the
    divisions by the bin width are IEEE quotients (`_div`)."""
    xbin = _div(xv[-1] - xv[0], F64(xv.shape[0] - 1))
    ib = jnp.clip(jnp.floor(_div(x - xv[0], xbin)).astype(jnp.int64), 0, xv.shape[0] - 2)
    slope = _div(yv[ib + 1] - yv[ib], xbin)
    return yv[ib] + _rounded((x - xv[ib]) * slope, z)


def half_prop_v(c, kedep, us, z=None):
    """StrawResponse::halfPropV (hitreco.half_prop_v) on device conditions."""
    z = _zero(us) if z is None else z
    return _pieceline(_egrid(c["halfvpscale"].shape[0], c, z), c["halfvpscale"], kedep, z) * c["halfvp"][us]


def wp_res(c, kedep, wlen, z=None):
    """StrawResponse::wpRes with rmsLongErrors (hitreco.wp_res) on device conditions."""
    z = _zero(wlen) if z is None else z
    egrid = _egrid(c["centres"].shape[0], c, z)
    wres = _pieceline(egrid, c["centres"], kedep, z)
    return jnp.maximum(30.0, wres + jnp.where(wlen > c["central"],
                                              _rounded((wlen - c["central"]) * _pieceline(egrid, c["resslope"], kedep, z),
                                                       z), 0.0))


def _size_t_bin(q, nbins):
    """min(nbins - 1, size_t(q)) (hitreco._size_t_bin): a quotient of -1 or below wraps to the last bin."""
    q = q.astype(jnp.int64)
    return jnp.where(q < 0, int(nbins) - 1, jnp.minimum(int(nbins) - 1, q))


def tot_index(tot_bins, tot, energy):
    """hitreco.tot_index: TOTdriftTime's (TOT, energy) bin, the quotients in double as the C++ call promotes them."""
    ntb, wtb, neb, web = tot_bins
    return (_size_t_bin(_div(tot.astype(F64), F64(wtb)), ntb) * int(neb)
            + _size_t_bin(_div(energy.astype(F64), F64(web)), neb))


def _straw_hits(p, c, s, npre, tot_bins):
    us, valid = p["us"], p["valid"]
    ns = p["adc"].shape[1]
    pos = jnp.arange(ns)[None, :]
    inwf = pos < p["nadc"][:, None]
    ped = _div(jnp.sum(jnp.where(pos < npre, p["adc"], 0), axis=1).astype(F64), F64(npre)).astype(F32)
    peak = jnp.max(jnp.where((pos >= npre) & inwf, p["adc"], jnp.iinfo(jnp.int32).min), axis=1)
    pmp = peak.astype(F64) - ped.astype(F64)
    charge = pmp * (c["adcLSB"] / c["strawGain"]) * c["pmpScaleAvg"]
    energy = (c["eionPerQ"] * charge).astype(F32)
    z0 = _zero(us)
    pbt = p["pbt"].astype(F64)
    # calibrateTimes: float(tdc * tdcLSB - electronicsTimeDelay + panel offset + straw offset), left to right in double
    # (hitreco.time_offsets); then times[iend] -= pbtOffset: float -= double, the double difference rounded
    panel = c["toff_panel"][us]
    t_cal = ((((_rounded(p["tdc0"] * c["tdcLSB"], z0) - c["delay"]) + panel) + c["toff_strawcal"][us])
             .astype(F32).astype(F64) - pbt).astype(F32)
    t_hv = ((((_rounded(p["tdc1"] * c["tdcLSB"], z0) - c["delay"]) + panel) + c["toff_strawhv"][us])
            .astype(F32).astype(F64) - pbt).astype(F32)
    eend = (t_hv < t_cal).astype(jnp.int64)
    tot_cal, tot_hv = (p["tot0"] * c["totLSB"]).astype(F32), (p["tot1"] * c["totLSB"]).astype(F32)
    tot_sel = jnp.where(eend == 1, tot_hv, tot_cal)
    dt = (t_hv - t_cal).astype(F64)                             # float - float, then double
    kedep = 1000.0 * energy.astype(F64)                         # exact (float x 1000): needs no guard
    halfpv = half_prop_v(c, kedep, us, z0)
    wdist = halfpv * dt
    wres = wp_res(c, kedep, jnp.abs(wdist), z0)
    hlen = c["hlen"][us]
    trunc = jnp.abs(wdist) > hlen + _rounded(c["wbuf"] * wres, z0)
    wdist = jnp.where(trunc, jnp.copysign(hlen * c["slfac"], wdist), wdist)
    wres = jnp.where(trunc, wres * c["errfac"], wres)
    esign = 2.0 * (eend - 0.5)
    propd = (hlen + _rounded(esign * wdist, z0)).astype(F32)
    ptime = (propd / (2 * halfpv)).astype(F32)
    # XYZVectorF(midPoint + dw * direction): the double product, the double sum, then float
    x = (c["midx"][us] + _rounded(wdist * c["dirx"][us], z0)).astype(F32)
    y = (c["midy"][us] + _rounded(wdist * c["diry"][us], z0)).astype(F32)
    z = (c["midz"][us] + _rounded(wdist * c["dirz"][us], z0)).astype(F32)
    rho = jnp.sqrt(_rounded(x * x, z0) + _rounded(y * y, z0))  # XYZVectorF::Rho in float
    itot = tot_index(tot_bins, tot_sel, energy)
    dtime = c["totdtime"][itot]
    tres = c["totderror"][itot]
    t_early = jnp.where(eend == 1, t_hv, t_cal)
    time_d = (t_early - ptime).astype(F64) - dtime             # (float - float) - double
    time = time_d.astype(F32)
    cut = lambda k: s[k].astype(F32)                            # StrawHitRecoUtils' cuts are float members
    flag = jnp.zeros(us.shape, jnp.uint32)
    for bit, ok in ((FLAG["dead"], c["dead"][us] > 0), (FLAG["noisy"], c["noisy"][us] > 0),
                    (FLAG["energysel"], (energy <= cut("maxE")) & (energy >= cut("minE"))),
                    (FLAG["radsel"], (rho >= cut("minR")) & (rho <= cut("maxR"))),
                    # the double time against the float cut (promoted)
                    (FLAG["timesel"], (time_d >= cut("minT").astype(F64)) & (time_d <= cut("maxT").astype(F64))),
                    (FLAG["tdiv"], ~trunc)):
        flag = flag | jnp.where(ok, jnp.uint32(1 << bit), jnp.uint32(0))
    flag = jnp.where(valid, flag, jnp.uint32(0))
    rout = c["strawOuterRadius"]
    return {"time": time, "et0": t_cal, "et1": t_hv, "tot0": tot_cal, "tot1": tot_hv, "edep": energy, "eend": eend,
            "dtime": dtime.astype(F32), "ptime": ptime, "wdist": wdist.astype(F32), "uvar": (wres * wres).astype(F32),
            "vvar": jnp.full(us.shape, rout * rout * F64(INV3)).astype(F32), "timevar": (tres * tres).astype(F32),
            "x": x, "y": y, "z": z, "udx": c["dirx"][us].astype(F32), "udy": c["diry"][us].astype(F32), "flag": flag,
            "halfpv": halfpv}


_straw_hits_jit = jax.jit(_straw_hits, static_argnames=("npre", "tot_bins"))


def straw_hits(d, cond, settings="mc", dcond=None, packed=None):
    """numpy-in, numpy-out wrapper with the hitreco.straw_hits columns (padding trimmed)."""
    dcond = dcond or device_conditions(cond)
    p = packed or pack_digis(d, dcond["npre"])
    s = {k: jnp.float64(SH_SETTINGS[settings][k]) if isinstance(settings, str) else jnp.float64(settings[k]) for k in SH_KEYS}
    arrs = {k: jnp.asarray(v) for k, v in p.items() if k != "n"}
    tab = {k: v for k, v in dcond.items() if k not in ("tot_bins", "npre")}
    out = _straw_hits_jit(arrs, tab, s, npre=dcond["npre"], tot_bins=dcond["tot_bins"])
    n = p["n"]
    res = {k: np.asarray(v)[:n] for k, v in out.items()}
    sid = d["sid"]
    res.update(ev=d["ev"], sid=sid, upanel=unique_panel(sid.astype(np.int64)), straw=sid & 0x7F)
    return res
