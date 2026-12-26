"""Bounded physical onspill CRV response; setup is host-side, apply is pure JAX."""
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from crvfastsim import chain as CH, onspill, readout
from crvfastsim.response import photons as PH, photons_jax as PJ, sipm as SI, sipm_jax as SJ
from crvfastsim.reco import waveform as WF, waveform_jax as WJ
from crvfastsim.reco import pulsefit as PF, pulsefit_jax as FJ, coinc as CO, coinc_jax as CJ
from mu2efastsim import precision as dprec


CAPACITIES = ("substeps", "photons", "thermal", "ct1", "ct2", "ct3", "pixel_short",
              "pixel_long_streams", "pixel_long_hits", "charge_clusters", "charges_per_cluster",
              "waveform_samples", "digis", "reco_waveforms", "reco_samples", "pulse_rounds",
              "coinc_hits", "coinc_combinations")
OPTIONS = {"waveform": ("dense", "scatter"), "digi_starts": ("dense", "rows"), "pulse_scan": ("dense", "bounded"),
           "thermal_counters": ("all", "hit"), "cluster_fields": ("off", "on"), "binomial": ("jax", "stable"),
           "pulse_model": ("fit", "closed_form"), "sipm_input": ("padded", "compact"),
           "sipm_model": ("pixel", "expected"), "coinc_rows": ("events", "blocks")}
# the default of each option: the exact restructures (digi_starts "rows", pulse_scan "bounded") are on, "dense" stays
# selectable as their equality reference; waveform "dense" and thermal_counters "all" (no approximation) as before
# cluster_fields "on" adds the member-derived columns a deadtime ladder reads (tstart, tend, nhits, pe_layer, pe_side);
# "off" (default) leaves the program and its outputs as they were
DEFAULTS = {"waveform": "dense", "digi_starts": "rows", "pulse_scan": "bounded", "thermal_counters": "all",
            "cluster_fields": "off", "binomial": "jax", "pulse_model": "fit", "sipm_input": "padded",
            "sipm_model": "pixel", "coinc_rows": "events"}
STEP_FLOATS = ("edep", "x0", "y0", "z0", "x1", "y1", "z1", "px0", "py0", "pz0", "p1", "len")
PERIOD = 1695.0


# Combination slot counts of the coincidence finder (coinc_jax.find_dense k_tiers; the same clusters): None uses
# coinc_jax.K_TIERS on the CPU backend and, on a GPU, in the float64 CRV (W6 on an A100 at batch 256: +7.7 % in
# float64, none in float32, where the single capacity K stays); () keeps the single K everywhere.
COINC_K_TIERS = None


def _coinc_k_tiers():
    if COINC_K_TIERS is not None:
        return tuple(COINC_K_TIERS) or None
    return CJ.K_TIERS if jax.default_backend() == "cpu" or not dprec.SINGLE else None


def _fold(t):
    r = jnp.fmod(t, PERIOD)
    return jnp.where(r < 0, r + PERIOD, r)


def _step_gate(t0, t1, mc, lo=200.0, hi=1500.0):
    a, b = _fold(t0 + mc), _fold(t1 + mc)
    return (jnp.isfinite(t0) & jnp.isfinite(t1) &
            ~(((a < lo - 100) & (b < lo - 100)) | ((a > hi) & (b > hi)) | ((a > hi) & (b < lo - 100))))


def _member_fields(label, layer, side, pe):
    """Per root hit of a find_dense row [G, H]: member count, PE per layer [G*H, 4] and per layer and side [G*H, 8]
    (index layer * 2 + side, as EventNtuple sidePEsPerLayer), summed over the hits labelled with that root. pe: the
    pulses' own PE (as the host coincidence table sums them), not the finder's compensated PE."""
    G, H = label.shape
    target = jnp.where(label >= 0, label, H)
    g = jnp.arange(G)[:, None]
    nhits = jnp.zeros((G, H), jnp.int64).at[g, target].add(1, mode="drop")
    pe_layer = jnp.zeros((G, H, CO.N_LAYERS), pe.dtype).at[g, target, layer].add(pe, mode="drop")
    pe_side = jnp.zeros((G, H, 2 * CO.N_LAYERS), pe.dtype).at[g, target, layer * 2 + side].add(pe, mode="drop")
    return dict(nhits=nhits.ravel(), pe_layer=pe_layer.reshape(G * H, CO.N_LAYERS),
                pe_side=pe_side.reshape(G * H, 2 * CO.N_LAYERS))


def _groups(new, mask):
    row = jnp.arange(mask.size)
    first = lax.cummax(jnp.where(new, row, 0), axis=0)
    return jnp.cumsum(new) - 1, row - first


def _synth_scatter(time, weight, group, use, t_start, keep, tmpl, key, C, L, zs, precision, noise, min_voltage,
                   window_start, window_end, bounded=False, maxn=None, lockstep=False):
    """Same waveforms and digi starts as `waveform_jax.synth_dense(stock_scan=True)`, built per charge.

    Each charge adds weight * template(t_sample - t_charge) to the few samples its template spans
    (a flat scatter-add of charges x span) instead of a dense [C, Q, L] gather, so the cost no
    longer scales with the largest cluster. Sample times, template indices, noise draws and the
    gated scan are computed exactly as in the dense kernel; only the floating-point summation order
    of overlapping charges differs. maxn [C] and lockstep: the end cap and template indexing of Offline v13_52_00
    (SimJob MDC2025bj), as synth_dense's. The span per charge is the template length in samples, at most L:
    min(ceil(S * precision / period) + 2, L), i.e. min(~323, L) for the 4000 ns v4 template against 10 for the 100 ns
    v3 template, so the scatter arrays (charges x span) grow by up to ~32x. With the v4 cluster gap (4050 ns) the
    waveforms are also longer (the end cap counts from the last charge): the charge_clusters, charges_per_cluster,
    waveform_samples and digis capacities of the v3 template do not carry over and are re-measured per configuration.
    """
    period = WJ.PERIOD
    real = jnp.zeros(()).dtype                       # the dense kernel's T/W matrices use the default float
    time, weight = time.astype(real), weight.astype(real)
    S = tmpl.shape[0]
    span = min(int(np.ceil(S * precision / period)) + 2, L) if (maxn is not None or lockstep) else \
        int(np.ceil(S * precision / period)) + 2
    g = jnp.clip(group, 0, C - 1)
    if lockstep:   # synth_dense(lockstep=True): index rounded at the first sample, advanced by period / precision
        tstep = int(np.rint(period / precision))
        ts0 = t_start[g].astype(dprec.FLOAT)
        tq = time.astype(dprec.FLOAT)
        wi = jnp.maximum(jnp.ceil((tq - ts0) / period), 0.0).astype(jnp.int64)
        si = jnp.rint((wi.astype(dprec.FLOAT) * period + ts0 - tq) / precision).astype(jnp.int64)
        kk = jnp.where(si < 0, (-si + tstep - 1) // tstep, 0)
        wi, si = wi + kk, si + kk * tstep
        j = wi[:, None] + jnp.arange(span)[None, :]
        ti = si[:, None] + tstep * jnp.arange(span)[None, :]
        ok = use[:, None] & (ti < S) & (j < L)
    else:
        first = jnp.floor((time - t_start[g]) / period).astype(jnp.int64)
        j = jnp.maximum(first, 0)[:, None] + jnp.arange(span)[None, :]
        dt = (t_start[g][:, None] + j.astype(dprec.FLOAT) * period) - time[:, None]
        ti = jnp.rint(dt / precision).astype(jnp.int64)
        ok = use[:, None] & (dt >= 0) & (ti < S) & (j < L)
    if maxn is not None:
        ok = ok & (j < maxn[g][:, None])
    row = jnp.where(ok, g[:, None], C)
    col = jnp.clip(j, 0, L - 1)
    contrib = jnp.where(ok, tmpl[jnp.clip(ti, 0, S - 1)] * weight[:, None], 0.0)
    wave = jnp.zeros((C, L), contrib.dtype).at[row, col].add(contrib, mode="drop")
    if lockstep:   # as synth_dense: a charge's last sample (template end or cap), even where the template is zero
        last_q = wi + (S - 1 - jnp.minimum(si, S - 1)) // tstep
        if maxn is not None:
            last_q = jnp.minimum(last_q, maxn[g] - 1)
        last = jnp.zeros(C, jnp.int64).at[jnp.where(use, g, C)].max(jnp.where(si < S, last_q + 1, 0), mode="drop")
        last = jnp.minimum(last, L)
    else:
        last = jnp.zeros(C, jnp.int64).at[row].max(jnp.where(ok, j + 1, 0), mode="drop")
    wave = wave + noise * jax.random.normal(key, wave.shape, dtype=dprec.FLOAT) * (jnp.arange(L)[None, :] < last[:, None])
    valid = jnp.arange(L)[None, :] < last[:, None]
    above = (wave > min_voltage) & valid
    pad = jnp.zeros((C, 2), bool)
    ap = jnp.concatenate([pad, above, pad], 1)
    win = (ap[:, 0:L] | ap[:, 1:L + 1] | ap[:, 2:L + 2] | ap[:, 3:L + 3] | ap[:, 4:L + 4]) & valid & keep[:, None]
    ts = t_start[:, None] + jnp.arange(L, dtype=dprec.FLOAT)[None, :] * period

    def step(next_i, i):
        start = win[:, i] & (next_i <= i) & (ts[:, i] >= window_start) & (ts[:, i] <= window_end)
        return jnp.where(start, i + zs, next_i), start

    if bounded:   # samples past every row's last are never above threshold: the gated scan stops at max(last)
        def body(i, state):
            next_i, starts = state
            next_i, start = step(next_i, i)
            return next_i, lax.dynamic_update_slice(starts, start[None, :], (i, 0))
        _, starts = lax.fori_loop(jnp.int64(0), jnp.minimum(jnp.max(last), L).astype(jnp.int64), body,
                                  (jnp.zeros(C, jnp.int64), jnp.zeros((L, C), bool)))
    else:
        _, starts = lax.scan(step, jnp.zeros(C, jnp.int64), jnp.arange(L))
    return wave, starts.T, last


def _adc_counts(volt, w):
    """CrvDigitizer (MakeCrvDigis::SetWaveform): ADC = int16(V * ADCconversionFactor + pedestal + 0.5), clamped to
    [minADC, maxADC] in floating point before the narrowing (scintfibrefastsim waveform.adc_counts; stock since
    Offline v13_40_00). Clamping after the int16 cast would wrap samples above the int16 range."""
    return jnp.clip(volt * w.adc_conversion + w.pedestal + .5, w.min_adc, w.max_adc).astype(jnp.int16)


def _max_charges_within(time, group, pos, mask, window, C):
    """Per cluster [C]: the largest number of its charges within any interval of length `window` (MakeCrvWaveforms
    MaxChargesWithinTimeWindow; scintfibrefastsim waveform.max_charges_within): for every charge the first charge of
    its interval by a binary search on the same comparison. Charges sorted by (channel, time), masked ones last; pos
    is the rank in the cluster (_groups)."""
    n = time.shape[0]
    i = jnp.arange(n)
    lo, hi = i - pos, i

    def body(_, state):
        lo, hi = state
        act = lo < hi
        mid = (lo + hi) // 2
        inside = (time - time[mid]) <= window
        return jnp.where(act & ~inside, mid + 1, lo), jnp.where(act & inside, mid, hi)

    lo, hi = lax.fori_loop(0, int(np.ceil(np.log2(max(n, 1) + 1))) + 1, body, (lo, hi))
    count = jnp.where(mask, i - lo + 1, 0)
    return jnp.zeros(C, jnp.int64).at[jnp.where(mask, group, C)].max(count, mode="drop")


def _counts_draw(avg, nsub, key):
    normal, poisson = jax.random.split(key)
    avg = jnp.maximum(avg, 0.0)
    draw = jnp.where(avg > 10, avg + jnp.sqrt(avg) * jax.random.normal(normal, avg.shape),
                     jax.random.poisson(poisson, jnp.where(avg <= 10, avg, 0.0)))
    return jnp.maximum(jnp.rint(draw / jnp.maximum(nsub, 1)), 0).astype(jnp.int64)


def _particle_props(pdg):
    mass, charge = jnp.zeros(pdg.shape), jnp.zeros(pdg.shape)
    for code, (m, q) in PH._PDG.items():
        mass, charge = jnp.where(pdg == code, m, mass), jnp.where(pdg == code, q, charge)
    absolute = jnp.abs(pdg)
    ion = absolute >= 1_000_000_000
    return (jnp.where(ion, ((absolute // 10) % 1000) * PH.AMU, mass),
            jnp.where(ion, ((absolute // 10000) % 1000) * jnp.sign(pdg), charge))


def _expected_sipm(slot, time, mask, dark, key, live, s, gens=SJ.GENERATIONS):
    """sipm_model "expected" (an approximation): each optical or thermal hit fires with p_fire(overvoltage) x the live
    fraction of the pixels it can land on (live: [optical, thermal]) as on a fully recovered pixel (charge
    capacitance x overvoltage, 1 PE); its cross-talk is drawn by generation, as the pixel model's candidates (4
    neighbours, then 3: the parent's pixel has just discharged), each neighbour firing with 1 - (1 - cross_talk)^(1/4),
    and added to the hit's own charge at its time. No recovery, saturation, dead or edge neighbours. Same output keys as
    SJ.device_sipm (one entry per input hit) and no overflow."""
    dt = dprec.FLOAT
    kf, *kg = jax.random.split(key, 1 + gens)
    p = s.p_fire(s.overvoltage) * jnp.where(dark, live[1], live[0])
    fired = mask & (jax.random.uniform(kf, mask.shape, dtype=dt) < p)
    r = 1.0 - (1.0 - s.cross_talk) ** 0.25
    n = fired.astype(dt)
    pe = n
    for g, k in enumerate(kg):
        n = jax.random.binomial(k, (4.0 if g == 0 else 3.0) * n, r, dtype=dt)
        pe = pe + n
    no = jnp.array(False)
    return dict(slot=slot, time=time, root=jnp.arange(slot.size), fired=fired, pe=pe,
                charge=(s.capacitance * s.overvoltage) * pe, candidate_overflow=no, stream_overflow=no)


@dataclass(frozen=True)
class Adapter:
    assets: dict
    capacities: dict
    blocks: tuple
    table_static: tuple
    coincidence_static: tuple
    cfg: object
    wcfg: object
    pcfg: object
    fcfg: object
    nbars: int
    nfeb: int
    pmap_ncol: int
    waveform: str = "dense"
    digi_mode: str = "rows"
    pulse_mode: str = "bounded"
    thermal_mode: str = "all"
    coinc_tiers: tuple = ()
    cluster_fields: str = "off"
    photon_blocks: tuple = ()
    binomial: str = "jax"
    substep_blocks: tuple = ()
    kind: str = "physics"
    support: tuple = ("crv_digis", "crv_reco")
    pulse_model: str = "fit"
    sipm_input: str = "padded"
    sipm_inputs: int = 0
    sipm_model: str = "pixel"
    coinc_rows: str = "events"
    coinc_links: tuple = ()           # coinc_rows "blocks": (t_link, x_link) per sector type (coinc_jax.split_scales)

    @property
    def metadata(self):
        return dict(scope="bounded physical onspill photons/SiPM/ZS/pulses/coincidences",
                    period=PERIOD, window=list(self.cfg.window), capacities=dict(self.capacities),
                    sipm_cross_talk_generations=SJ.GENERATIONS, device_float=dprec.NAME,
                    rng="JAX keys; not NumPy/stock byte replay; shape-dependent",
                    waveform=self.waveform,
                    **({"digi_starts": self.digi_mode} if self.digi_mode != "dense" else {}),
                    **({"pulse_scan": self.pulse_mode} if self.pulse_mode != "dense" else {}),
                    **({"thermal_counters": self.thermal_mode} if self.thermal_mode != "all" else {}),
                    **({"coinc_tiers": [list(t) for t in self.coinc_tiers]} if self.coinc_tiers else {}),
                    **({"cluster_fields": self.cluster_fields} if self.cluster_fields != "off" else {}),
                    **({"photon_blocks": list(self.photon_blocks)} if self.photon_blocks else {}),
                    **({"binomial": self.binomial} if self.binomial != "jax" else {}),
                    **({"substep_blocks": list(self.substep_blocks)} if self.substep_blocks else {}),
                    **({"pulse_model": self.pulse_model} if self.pulse_model != "fit" else {}),
                    **({"sipm_input": self.sipm_input, "sipm_inputs": self.sipm_inputs}
                       if self.sipm_input != "padded" else {}),
                    **({"sipm_model": self.sipm_model} if self.sipm_model != "pixel" else {}),
                    **({"coinc_rows": self.coinc_rows} if self.coinc_rows != "events" else {}),
                    unsupported=["traps", "NZS", "background", "fused response"],
                    validation="local kernel/packing tests; no production closure or memory qualification")

    def _rows(self, columns, bar, active, assets, block, key):
        ti, reflector, sensor = block
        geo, tab = assets["geometry"], assets["tables"][ti]
        sl = jnp.stack([columns[a + "0"] for a in "xyz"], 1) - geo["center"][bar]
        el = jnp.stack([columns[a + "1"] for a in "xyz"], 1) - geo["center"][bar]
        sl = jnp.take_along_axis(sl, geo["l2w"][bar], 1)
        el = jnp.take_along_axis(el, geo["l2w"][bar], 1)
        signs = jnp.array([1, -1 if sensor in (2, 3) else 1,
                           (-1 if reflector < 0 else 1) * (-1 if sensor in (1, 3) else 1)])
        sl, el = sl * signs, el * signs
        delta = el - sl
        distance = jnp.linalg.norm(delta, axis=1)
        nsub = jnp.maximum(jnp.minimum(distance / PH.PRECISION_MM,
                                       self.capacities["substeps"] + 1).astype(jnp.int64), 1)
        selected = active & (geo["table"][bar] == ti) & (geo["reflector"][bar] == reflector)
        mass, charge = _particle_props(columns["pdg"])
        p0sq = sum(columns["p" + a + "0"] ** 2 for a in "xyz")
        energy = 0.5 * (jnp.sqrt(p0sq + mass ** 2) + jnp.sqrt(columns["p1"] ** 2 + mass ** 2))
        beta = jnp.sqrt(jnp.clip(1 - (mass / jnp.where(energy > 0, energy, 1)) ** 2, 0, 1))
        beta = jnp.where(mass == 0, 1., beta)
        theta = jnp.where(distance > 0, jnp.arccos(jnp.clip(delta[:, 2] / jnp.maximum(distance, 1e-300), -1, 1)), 0.)
        k = geo["speed"][bar]
        dev = (assets["deviation"][bar * 4 + sensor] * self.cfg.response.photon_yield_variation_scale + 1) * self.cfg.response.photon_yield_scale
        values = dict(s=sl, d=delta, t0=columns["t0"] + k * (sl[:, 2] + tab["half_length"]),
                      t1=columns["t1"] + k * (el[:, 2] + tab["half_length"]), beta=beta, theta=theta,
                      dev=dev, mu=geo["atten"][bar])
        ks, kc, kf = jax.random.split(key, 3)
        averages = [geo["yield"][bar] * columns["edep"]]
        for name in ("ck_scint", "ck_fiber"):
            cmap = tab[name]
            averages.append(jnp.interp(beta, cmap[:, 0], cmap[:, 1]) * jnp.abs(charge) * columns["len"])
        for name, avg, subkey in zip(("n_scint", "n_ck_s", "n_ck_f"), averages, (ks, kc, kf)):
            values[name] = _counts_draw(jnp.where(selected, avg, 0), nsub, subkey)
        values = {name: jnp.where(selected.reshape((-1,) + (1,) * (value.ndim - 1)), value, 0)
                  for name, value in values.items()}
        values["nsub"] = jnp.where(selected, nsub, 0)
        return values, bar * 4 + (sensor + 1 if reflector < 0 else sensor)

    def charges(self, collection, timing, assets, key, report=False, block_usage=False):
        """Resident physical photons and thermal attempts through shared pixel histories. block_usage (with report;
        ignored without it): also the substep and arrival demand of each charge block [len(blocks)], the inputs of
        substep_blocks and photon_blocks. apply() gives this stage jax.random.split(key)[0]: call charges with that
        key to size the blocks for apply()."""
        c, cap = collection["columns"], self.capacities
        n = collection["mask"].shape[0]
        b = timing["event_mask"].shape[0]
        if n < 1 or b < 1:
            raise ValueError("fixed buffers need at least one lane; represent empty input with mask=False")
        if collection["mask"].shape != (n,) or collection["mask"].dtype.kind != "b":
            raise TypeError("CRV mask must be a boolean vector")
        if collection["event"].shape != (n,) or collection["event"].dtype.kind not in "iu":
            raise TypeError("CRV event must be an integer vector")
        for name in (*STEP_FLOATS, "t0", "t1", "bar", "pdg"):
            if c[name].shape != (n,):
                raise ValueError(f"CRV {name} must align with the row mask")
        for name in ("bar", "pdg"):
            if c[name].dtype.kind not in "iu":
                raise TypeError(f"CRV {name} must be an integer column")
        for name in ("event_mask", "mc_pbtime", "reco_pbtime", "event_length"):
            if timing[name].shape != (b,):
                raise ValueError(f"CRV timing {name} must align with event_mask")
        if timing["event_mask"].dtype.kind != "b":
            raise TypeError("CRV event_mask must be boolean")
        if getattr(self.cfg.response, "nan_end_time", "skip") == "start":
            # CrvPhotonGenerator (Offline v13_52_00, SimJob MDC2025bj; Mu2e/Offline#2073, #2186): a NaN end time is the
            # start time; a NaN start time still drops the step (_step_gate)
            c = {**c, "t1": jnp.where(jnp.isnan(c["t1"]), c["t0"], c["t1"])}
        ev = jnp.clip(collection["event"], 0, b - 1)
        bar = jnp.clip(c["bar"], 0, self.nbars - 1).astype(jnp.int64)
        live = collection["mask"] & timing["event_mask"][ev]
        bad_index = collection["mask"] & ((collection["event"] < 0) | (collection["event"] >= b) |
                                         ~timing["event_mask"][ev] | (c["bar"] < 0) | (c["bar"] >= self.nbars))
        bad_payload = live & (jnp.isinf(c["t0"]) | jnp.isinf(c["t1"]))
        for name in STEP_FLOATS:
            bad_payload |= live & ~jnp.isfinite(c[name])
        for name in ("edep", "p1", "len"):
            bad_payload |= live & (c[name] < 0)
        bad_timing = jnp.zeros(b, bool)
        for name in ("mc_pbtime", "reco_pbtime", "event_length"):
            bad_timing |= ~jnp.isfinite(timing[name])
        bad_timing |= timing["event_length"] < self.cfg.window[1]
        active = live & ~bad_index & ~bad_payload & _step_gate(c["t0"], c["t1"], timing["mc_pbtime"][ev], *self.cfg.window)
        clean = {name: jnp.where(active, value, 0) for name, value in c.items()}
        keys = jax.random.split(key, len(self.blocks) + 2)
        photons, sub_over, arrival_over = [], jnp.array(False), jnp.array(False)
        sub_used, arrival_used = jnp.int64(0), jnp.int64(0)
        numeric_error = jnp.array(False)
        sub_blocks, arrival_blocks = [], []
        for j, (block, blockkey) in enumerate(zip(self.blocks, keys)):
            # photon_blocks: this block's arrival buffer (default: the shared capacity). Its photons are padded back to
            # the shared width below (sipm_input "padded"), so the SiPM stage sees every photon at the same position
            # ("compact" ranks the live hits instead, which does not depend on the width either). substep_blocks: this
            # block's substep buffer, only with binomial "stable": jax.random.binomial (kernel_a's default) is not
            # prefix-stable, its rejection loop runs until every element of the array is accepted and keeps the last
            # acceptance, so a smaller buffer changes its draws; the stable sampler's draws do not depend on it
            sb = self.substep_blocks[j] if self.substep_blocks else cap["substeps"]
            ab = self.photon_blocks[j] if self.photon_blocks else cap["photons"]
            kr, ka, kb = jax.random.split(blockkey, 3)
            rows, channel = self._rows(clean, bar, active, assets, block, kr)
            for value in rows.values():
                if value.dtype.kind == "f":
                    numeric_error |= jnp.any(~jnp.isfinite(value))
            numeric_error |= jnp.any(rows["nsub"] < 0)
            ti = block[0]
            tab = assets["tables"][ti]
            nb, const, offsets = self.table_static[ti]
            sub_over |= rows["nsub"].sum() > sb
            sub_used = jnp.maximum(sub_used, rows["nsub"].sum())
            if block_usage:
                sub_blocks.append(rows["nsub"].sum())
            narr, bins, times, ri = PJ._kernel_a(rows, ka, tab["edges"], tab["prob"], sb, nb, const, offsets,
                                                 binomial=self.binomial)
            numeric_error |= jnp.any(narr < 0)
            narr = jnp.maximum(narr, 0)
            arrival_over |= narr.sum() > ab
            arrival_used = jnp.maximum(arrival_used, narr.sum())
            if block_usage:
                arrival_blocks.append(narr.sum())
            times, rr, valid = PJ._kernel_b(narr, bins, times, ri, kb, tab["cum"], tab["dsum"], ab)
            channel = channel[rr]
            times = _fold(times + timing["mc_pbtime"][ev[rr]])
            numeric_error |= jnp.any(valid & ~jnp.isfinite(times))
            valid &= ((assets["status"][channel] & 0b101) == 0) & (times <= self.cfg.window[1])
            block_photons = dict(chan=ev[rr] * CH.CHAN_MULT + channel, time=times, photon=rr, mask=valid)
            if ab < cap["photons"] and self.sipm_input == "padded":
                block_photons = {name: jnp.pad(value, (0, cap["photons"] - ab)) for name, value in block_photons.items()}
            photons.append(block_photons)
        optical = {name: jnp.concatenate([p[name] for p in photons]) for name in photons[0]}
        hit = None
        if self.thermal_mode == "hit":   # thermal noise only on the SiPMs of counters with an in-window step
            hit = jnp.zeros((b, self.nbars), bool).at[ev, bar].max(active)
            hit = jnp.repeat(hit, 4, axis=1)
        dark, thermal_over = self._thermal(timing, assets, keys[-2], hit)
        slot = jnp.concatenate([optical["chan"], dark["chan"]])
        time = jnp.concatenate([optical["time"], dark["time"]])
        mask = jnp.concatenate([optical["mask"], dark["mask"]])
        root = jnp.concatenate([optical["photon"], jnp.full(cap["thermal"], -1, jnp.int64)])
        pixels = jnp.concatenate([jnp.full(optical["time"].size, -1, jnp.int64), dark["pixel"]])
        sipm_over, sipm_used, draws = None, None, "offset"
        if self.sipm_input == "compact":
            # the live hits only, optical (block, then arrival order) then thermal, each at its rank among them: a
            # hit's position depends on the data alone, and with the "section" draws so do its SiPM draws (no
            # capacity moves them; another stream than "padded", same law)
            size = self.sipm_inputs
            sipm_used = mask.sum()
            sipm_over = sipm_used > size
            dest = jnp.where(mask, jnp.cumsum(mask) - 1, size)

            def compact(value, fill):
                return jnp.full(size, fill, value.dtype).at[dest].set(value, mode="drop")
            slot, time, mask = compact(slot, 0), compact(time, 0), compact(mask, False)
            root, pixels = compact(root, -1), compact(pixels, -1)
            draws = "section"
        s = self.cfg.sipm
        total = slot.size + cap["ct1"] + cap["ct2"] + cap["ct3"]
        if self.sipm_model == "expected":   # approximation: no pixel histories (see prepare)
            result = _expected_sipm(slot, time, mask, pixels >= 0, keys[-1], assets["sipm_live"], s)
        else:
            result = SJ.device_sipm(slot, time, mask, keys[-1], assets["pixel_cum"], self.pmap_ncol, assets["dead"],
                                   assets["q_ct"], s.overvoltage, s.time_constant, s.p1, s.p2, s.capacitance,
                                   slot.size, cap["ct1"], cap["ct2"], cap["ct3"], total, cap["pixel_short"],
                                   cap["pixel_long_streams"], cap["pixel_long_hits"], s.n_pixels_x, s.n_pixels_y,
                                   pixel_override=pixels, **({"draws": draws} if draws != "offset" else {}))
        out = dict(chan=result["slot"], time=result["time"], charge=result["charge"], pe=result["pe"],
                   photon=root[jnp.minimum(result["root"], root.size - 1)], mask=result["fired"])
        order = jnp.lexsort((out["time"], out["chan"], ~out["mask"]))
        out = {name: values[order] for name, values in out.items()}
        errors = dict(crv_input=jnp.any(bad_index | bad_payload),
                      crv_timing=jnp.any(bad_timing & timing["event_mask"]),
                      crv_substeps=sub_over, crv_photons=arrival_over, crv_thermal=thermal_over,
                      crv_optics_numeric=numeric_error,
                      crv_sipm_candidates=result["candidate_overflow"], crv_pixel_streams=result["stream_overflow"])
        if sipm_over is not None:
            errors["crv_sipm_inputs"] = sipm_over
        if report:
            out["usage"] = {"substeps": sub_used, "photons": arrival_used, "thermal": dark["demand"]}
            if sipm_used is not None:
                out["usage"]["sipm_inputs"] = sipm_used
            if block_usage:
                out["usage"].update(substeps_blocks=jnp.stack(sub_blocks), photons_blocks=jnp.stack(arrival_blocks))
        return out, errors

    def _thermal(self, timing, assets, key, hit=None):
        kc, kt, kx, ky = jax.random.split(key, 4)
        live = ((assets["status"] & 0b101) == 0)[None, :] & timing["event_mask"][:, None]
        if hit is not None:
            if hit.shape != live.shape:
                raise ValueError("CRV thermal_counters 'hit' needs four SiPM channels per bar")
            live &= hit
        lo, hi = self.cfg.window
        lam = self.cfg.sipm.thermal_rate / self.cfg.sipm.p_fire(self.cfg.sipm.overvoltage) * (hi - lo + 100)
        count = jax.random.poisson(kc, jnp.where(live, lam, 0.), dtype=jnp.int64).ravel()
        size = self.capacities["thermal"]
        flat = jnp.repeat(jnp.arange(count.size), count, total_repeat_length=size)
        channel = flat % assets["status"].size
        event = flat // assets["status"].size
        pixel = (jax.random.randint(kx, (size,), 0, self.cfg.sipm.n_pixels_x) * SI.NPIX +
                 jax.random.randint(ky, (size,), 0, self.cfg.sipm.n_pixels_y))
        return dict(chan=event * CH.CHAN_MULT + channel,
                    time=lo - 100 + (hi - lo + 100) * jax.random.uniform(kt, (size,)),
                    pixel=pixel, mask=jnp.arange(size) < count.sum(), demand=count.sum()), count.sum() > size

    def digis(self, q, timing, assets, key, report=False):
        """Device stock charge clustering, waveform synthesis, gated ZS and digi packing."""
        cap, w = self.capacities, self.wcfg
        C, Q, L, D = (cap[n] for n in ("charge_clusters", "charges_per_cluster", "waveform_samples", "digis"))
        order = jnp.lexsort((q["time"], q["chan"], ~q["mask"]))
        q = {k: v[order] for k, v in q.items()}
        mask = q["mask"]
        # the release's front end (reco.waveform: Offline v13_52_00, SimJob MDC2025bj, or the earlier v13_41_00)
        lead = getattr(w, "lead_periods", 1)
        prefilter = getattr(w, "window_prefilter", False)
        capped = getattr(w, "end_cap_samples", None) is not None
        lockstep = bool(getattr(w, "template_lockstep", False))
        lobe = WF.undershoot_start(w) if (prefilter or capped) else None
        new = mask & jnp.concatenate([jnp.array([True]), (q["chan"][1:] != q["chan"][:-1]) |
                    (q["time"][1:] - q["time"][:-1] > WF.cluster_gap(w))])
        group, pos = _groups(new, mask)
        where = jnp.where(mask & (group < C) & (pos < Q), group, C)
        T = jnp.zeros((C, Q)).at[where, jnp.minimum(pos, Q - 1)].set(q["time"], mode="drop")
        W = jnp.zeros((C, Q)).at[where, jnp.minimum(pos, Q - 1)].set(q["charge"] / w.single_pe_reference_charge, mode="drop")
        counts = jnp.zeros(C, jnp.int64).at[jnp.where(mask, group, C)].add(1, mode="drop")
        first = jnp.nonzero(new, size=C, fill_value=0)[0]
        chan = q["chan"][first]
        kp, kn = jax.random.split(key)
        phases = jax.random.uniform(kp, (timing["event_mask"].size, self.nfeb)) * self.cfg.feb_phase_width
        tdc0 = phases[chan // CH.CHAN_MULT, assets["feb_index"][chan % CH.CHAN_MULT]]
        start = jnp.ceil((q["time"][first] - lead * CH.PERIOD - tdc0) / CH.PERIOD) * CH.PERIOD + tdc0
        span = jnp.zeros(C).at[jnp.where(mask, group, C)].max(q["time"] - q["time"][first[jnp.clip(group, 0, C - 1)]], mode="drop")
        keep = (counts > 0) & (counts * assets["template"].max() >= w.min_voltage)
        if prefilter:   # MaxChargesWithinTimeWindow over the undershoot start
            within = _max_charges_within(q["time"], group, pos, mask, lobe, C)
            keep &= within * assets["template"].max() >= w.min_voltage
        need = jnp.ceil((span + w.single_pe_max_time) / CH.PERIOD).astype(jnp.int64) + 2 + w.samples_zs
        maxn = None
        if capped:      # endTime = last charge + undershoot start + end_cap_samples periods
            t_last = q["time"][jnp.clip(first + jnp.maximum(counts, 1) - 1, 0, mask.size - 1)]
            end = t_last + lobe + w.end_cap_samples * CH.PERIOD
            maxn = jnp.floor((end - start) / CH.PERIOD).astype(jnp.int64) + 1
            need = jnp.minimum(need, maxn)
        if self.waveform == "scatter":
            wave, starts, last = _synth_scatter(q["time"], q["charge"] / w.single_pe_reference_charge, group,
                    mask & (group < C), start, keep, assets["template"], kn, C, L, w.samples_zs, w.single_pe_precision,
                    w.noise if self.cfg.noise else 0., w.min_voltage, self.cfg.window[0], self.cfg.window[1],
                    bounded=self.digi_mode == "rows", maxn=maxn, lockstep=lockstep)
        else:
            wave, _, starts, last = WJ.synth_dense(T, W, jnp.minimum(counts, Q), start, keep, assets["template"], kn,
                    L, w.samples_zs, w.single_pe_precision, w.noise if self.cfg.noise else 0., w.min_voltage,
                    w.adc_conversion, w.pedestal, w.min_adc, w.max_adc,
                    window_start=self.cfg.window[0], window_end=self.cfg.window[1], stock_scan=True,
                    maxn=maxn, lockstep=lockstep)
        if self.digi_mode == "rows":
            # The same (row, sample) list as nonzero over [C, L], from the rows that hold a start (at most D of them
            # can contribute to the first D entries); padding entries get nonzero's fill value 0.
            has = starts.any(1)
            rows = jnp.nonzero(has, size=D, fill_value=0)[0]
            sub = starts[rows] & (jnp.arange(D) < has.sum())[:, None]
            rr, i = jnp.nonzero(sub, size=D, fill_value=0)
            ok = jnp.arange(D) < starts.sum()
            r, i = jnp.where(ok, rows[rr], 0), jnp.where(ok, i, 0)
        else:
            r, i = jnp.nonzero(starts, size=D, fill_value=0)
        cols = i[:, None] + jnp.arange(w.samples_zs)[None, :]
        est = jnp.floor((span + w.single_pe_max_time) / CH.PERIOD).astype(jnp.int64)
        length = jnp.maximum(est if maxn is None else jnp.minimum(est, maxn), last)
        volt = jnp.where(cols < jnp.minimum(length[r, None], L), wave[r[:, None], jnp.minimum(cols, L - 1)], 0.)
        adc = _adc_counts(volt, w)
        st = start[r] + i * CH.PERIOD
        out = dict(mask=jnp.arange(D) < starts.sum(), ev=chan[r] // CH.CHAN_MULT,
                   bar=chan[r] % CH.CHAN_MULT // 4, sipm=chan[r] % 4,
                   starttdc=jnp.rint((st - tdc0[r]) / CH.PERIOD).astype(jnp.int64), adc=adc)
        order = jnp.lexsort((out["starttdc"], out["sipm"], out["bar"], out["ev"], ~out["mask"]))
        out = {k: v[order] for k, v in out.items()}
        # with the prefilter a skipped cluster makes no digi: only the kept ones need buffer room (v13_52_00: one cluster
        # per SiPM and event, most of them thermal noise only); before it every cluster, as before
        used = keep if prefilter else (counts > 0)
        used_q = mask & (used[jnp.clip(group, 0, C - 1)] | (group >= C)) if prefilter else mask
        if report:
            out["usage"] = {"charge_clusters": new.sum(), "charges_per_cluster": jnp.max(jnp.where(used_q, pos + 1, 0)),
                            "waveform_samples": jnp.max(jnp.where(used, need, 0)), "digis": starts.sum()}
        return out, dict(crv_charge_clusters=new.sum() > C,
                    crv_cluster_charges=(jnp.array(False) if self.waveform == "scatter" else jnp.any(used_q & (pos >= Q))),
                    crv_waveform_samples=jnp.any(used & (need > L)), crv_digis=starts.sum() > D)

    def pulses(self, d, timing, assets, report=False):
        """Concatenate contiguous digis before fitting; never fit each digi independently."""
        cap = self.capacities
        R, L = cap["reco_waveforms"], cap["reco_samples"]
        ch = d["bar"] * 4 + d["sipm"]
        new = d["mask"] & jnp.concatenate([jnp.array([True]), (d["ev"][1:] != d["ev"][:-1]) |
                    (ch[1:] != ch[:-1]) | (d["starttdc"][1:] != d["starttdc"][:-1] + self.wcfg.samples_zs)])
        group, pos = _groups(new, d["mask"])
        sample = pos[:, None] * self.wcfg.samples_zs + jnp.arange(self.wcfg.samples_zs)[None, :]
        row = jnp.where(d["mask"][:, None] & (group[:, None] < R) & (sample < L), group[:, None], R)
        adc = jnp.zeros((R, L), jnp.int64).at[row, jnp.minimum(sample, L - 1)].set(d["adc"], mode="drop")
        n = jnp.zeros(R, jnp.int64).at[jnp.where(d["mask"], group, R)].add(self.wcfg.samples_zs, mode="drop")
        first = jnp.nonzero(new, size=R, fill_value=0)[0]
        channels, event = ch[first], d["ev"][first]
        p = FJ.reconstruct_dense(adc, jnp.minimum(n, L), d["starttdc"][first], assets["pedestal"][channels],
                                assets["pulsearea"][channels], assets["pulseheight"][channels], cfg=self.pcfg,
                                **({"bounded": True} if self.pulse_mode == "bounded" else {}),
                                **({"model": self.pulse_model} if self.pulse_model != "fit" else {}))
        valid = p["found"] & (n > 0)[:, None]
        if self.pcfg.ignore_channels:
            valid &= ((assets["raw_status"][channels] & 0b010) == 0)[:, None]
        correction = -timing["reco_pbtime"][event]
        if self.pcfg.use_time_offset_db:
            correction += assets["timeoffset"][channels] * self.pcfg.time_offset_scale
        shape = p["found"].shape
        out = dict(mask=valid.ravel(), ev=jnp.broadcast_to(event[:, None], shape).ravel(),
                   bar=jnp.broadcast_to(channels[:, None] // 4, shape).ravel(),
                   sipm=jnp.broadcast_to(channels[:, None] % 4, shape).ravel(),
                   seq=jnp.broadcast_to(jnp.arange(shape[1]), shape).ravel(),
                   pe=p["pe"].ravel(), time=(p["time"] + correction[:, None]).ravel())
        if getattr(self.fcfg, "ignore_reflected_pulses", False):
            # only where CrvCoincidenceFinder's ignoreReflectedPulses uses it: without the cut (the v13_41_00 model) the
            # pulse output keeps its columns
            out["reflected"] = p["reflected"].ravel()
        order = jnp.lexsort((jnp.arange(valid.size), out["ev"], ~out["mask"]))
        out = {k: v[order] for k, v in out.items()}
        new_event = out["mask"] & jnp.concatenate([jnp.array([True]), out["ev"][1:] != out["ev"][:-1]])
        _, index = _groups(new_event, out["mask"])
        out["idx"] = index
        if report:
            out["usage"] = {"reco_waveforms": new.sum(), "reco_samples": jnp.max(n)}
        return out, dict(crv_reco_waveforms=new.sum() > R, crv_reco_samples=jnp.any(n > L),
                         crv_pulse_rounds=jnp.any((n > 0) & p["rounds_exhausted"]),
                         crv_pulse_window=jnp.any((n > 0) & p["window_overflow"]))

    def _fields(self, result, args, pulse_pe, reference):
        """The optional ladder columns of one find_dense call (cluster_fields "on"), else none. Start and end are the
        earliest and latest member hit times, in absolute time like the cluster time. reference: the centring time of
        each row [G] or of each hit's block [G, H] (reduced precision only)."""
        if self.cluster_fields != "on":
            return {}
        shift = (reference if reference.ndim == 2 else reference[:, None]) if dprec.SINGLE else 0.
        return dict(tstart=(result["start"] + shift).ravel(), tend=(result["end"] + shift).ravel(),
                    **_member_fields(result["label"], args["layer"], args["side"], pulse_pe()))

    def clusters(self, p, timing, assets, report=False):
        """Pack event/type groups on device and call the physical coincidence kernel."""
        if self.coinc_tiers:
            return self._clusters_tiered(p, timing, assets, report)
        B, H = timing["event_mask"].size, self.capacities["coinc_hits"]
        a = assets["coincidence"]
        ch = p["bar"] * 4 + p["sipm"]
        outputs, hit_over, comb_over = [], jnp.array(False), jnp.array(False)
        hits_used = jnp.int64(0)
        for ti, (stype, ld, ns, uniform) in enumerate(self.coincidence_static):
            mask = p["mask"] & (a["stype"][ch] == stype)
            if self.fcfg.ignore_secondary_pulses:
                mask &= p["seq"] == 0
            if getattr(self.fcfg, "ignore_reflected_pulses", False):   # CrvCoincidenceFinder ignoreReflectedPulses
                mask &= ~p["reflected"]
            counts = jnp.zeros(B, jnp.int64).at[p["ev"]].add(mask.astype(jnp.int64))
            start = jnp.cumsum(counts) - counts
            rank = jnp.cumsum(mask) - 1 - start[p["ev"]]
            row = jnp.where(mask & (rank < H), p["ev"], B)
            col = jnp.clip(rank, 0, H - 1)
            def dense(value):
                return jnp.zeros((B, H) + value.shape[1:], value.dtype).at[row, col].set(value, mode="drop")
            bar = p["bar"]
            args = dict(valid=dense(mask), idx=dense(p["idx"]), side=dense(p["sipm"] % 2),
                        bar=dense(bar), sipm=dense(p["sipm"]), first=dense(p["seq"] == 0),
                        layer=dense(a["layer"][bar]), counter=dense(a["counter"][bar]),
                        x=dense(a["x"][bar]), y=dense(a["y"][bar]),
                        t=dense(p["time"] + a["tcorr"][ch]), pe=dense(p["pe"] * a["pefac"][ch]),
                        pos=dense(a["pos"][bar]), cut=dense(a["cuts"][ch]))
            reference = args["t"][:, 0]
            if dprec.SINGLE:
                for name in ("t", "x", "y"):
                    args[name] = jnp.where(args["valid"], args[name] - args[name][:, :1], args[name])
            result = CJ.find_dense(**args, tp=a["types"][ti]["tp"], cu=a["types"][ti]["cu"],
                                   ld=ld, ns=ns, uniform=uniform, K=self.capacities["coinc_combinations"],
                                   k_tiers=_coinc_k_tiers())
            hit_over |= jnp.any(counts > H)
            hits_used = jnp.maximum(hits_used, jnp.max(counts))
            comb_over |= jnp.any(result["overflow"])
            position = result["pos"].reshape(-1, 3)
            time = result["avgtime"] + (reference[:, None] if dprec.SINGLE else 0.)
            outputs.append(dict(mask=(result["root"] & timing["event_mask"][:, None]).ravel(),
                    ev=jnp.repeat(jnp.arange(B), H), sectortype=jnp.full(B * H, stype, jnp.int64),
                    pe=result["pe"].ravel(), time=time.ravel(), poscalc=result["poscalc"].ravel(),
                    x=position[:, 0], y=position[:, 1], z=position[:, 2],
                    **self._fields(result, args, lambda: dense(p["pe"]), reference)))
        out = {name: jnp.concatenate([o[name] for o in outputs]) for name in outputs[0]}
        if report:
            out["usage"] = {"coinc_hits": hits_used}
        return out, dict(crv_coinc_hits=hit_over, crv_coinc_combinations=comb_over)

    def _clusters_tiered(self, p, timing, assets, report=False):
        """clusters() with the hit buffer in tiers (capacity `coinc_tiers`): an event goes to the smallest tier that
        holds its hits of the sector type, [batch, coinc_hits] first, then [events, hits] per tier. The finder is
        pairwise in the hits, so a few wide rows cost far less than one wide buffer for every event. Each event's
        hits keep their rank in its row, and the rows come back in (event, rank) order: the clusters of the single
        buffer wide enough for every event, to rounding (the finder's sums run over the row width).
        A tier [events, hits, slots, cluster_slots] runs the combinations with `slots` filtered hits per (first-stage
        cluster, layer) and at most `cluster_slots` multi-layer clusters per row (find_dense cluster_slots, as the host
        finder's CLUSTER_TIERS): the same combinations as the per-(side, layer) slots, so the same clusters, with far
        fewer slots on busy rows; a tier [events, hits, windows] enumerates them from each hit over `windows` hits per
        layer within the coincidence time window (find_dense windows: no bound on the hits per cluster and layer or
        on the clusters per row); [events, hits] tiers use coinc_combinations per (side, layer).
        coinc_rows "blocks" (window tiers only): an event with more hits than coinc_hits is split into exact
        link-blocks (coinc_jax.block_rows: the host finder's split, hits that can never share a cluster in different
        blocks), and the tiers' rows hold blocks instead of events: each block in the smallest tier that holds it,
        several blocks (of one event or of several) per row, packed next-fit, never cut across rows; find_dense keeps
        the blocks of a row apart (seg) and, in reduced precision, centres each block on its first hit. A row's width
        and windows then bound a block, not an event (events of any size run), and the tiers' events are rows of
        blocks. The clusters come back in the same order, by (event, rank of the root hit).
        report: the largest hits of an event (coinc_max_hits; with blocks the largest block, or event of the [batch,
        coinc_hits] buffer), the events (with blocks: rows) each tier needs (coinc_tier_<k>_events), and, when a tier
        has cluster slots or windows, the slots (windows) and multi-layer clusters a row needs, for the main buffer
        (coinc_slots) and each tier (coinc_tier_<k>_slots, coinc_tier_<k>_clusters; find_dense slot_demand and
        cluster_demand). Flags: crv_coinc_hits (an event, or block, wider than the widest tier), crv_coinc_tier_events
        (more events, or rows of blocks, than a tier's rows), crv_coinc_combinations."""
        B = timing["event_mask"].size
        widths = (self.capacities["coinc_hits"],) + tuple(t[1] for t in self.coinc_tiers)
        rows_of = (B,) + tuple(t[0] for t in self.coinc_tiers)
        K0 = self.capacities["coinc_combinations"]
        # (K, cluster_slots, windows) per row width; window tiers take a constant K (unused): a coinc_combinations
        # regrowth does not recompile them
        slots_of = ((K0, 0, 0),) + tuple((t[2], t[3], 0) if len(t) == 4 else
                                         (CJ.K_DEFAULT, 0, t[2]) if len(t) == 3 else (K0, 0, 0)
                                         for t in self.coinc_tiers)
        a = assets["coincidence"]
        ch = p["bar"] * 4 + p["sipm"]
        outputs, hit_over, comb_over, tier_over = [], jnp.array(False), jnp.array(False), jnp.array(False)
        hits_used = jnp.int64(0)
        tier_used = [jnp.int64(0)] * len(self.coinc_tiers)
        slots_used = [jnp.int64(0)] * len(widths)
        clusters_used = [jnp.int64(0)] * len(widths)
        blocks = self.coinc_rows == "blocks"
        # the sort key's rank span: an event's rank stays below its row width, or below the pulse buffer with blocks
        span = p["mask"].size + 1 if blocks else widths[-1] + 1
        for ti, (stype, ld, ns, uniform) in enumerate(self.coincidence_static):
            mask = p["mask"] & (a["stype"][ch] == stype)
            if self.fcfg.ignore_secondary_pulses:
                mask &= p["seq"] == 0
            if getattr(self.fcfg, "ignore_reflected_pulses", False):   # CrvCoincidenceFinder ignoreReflectedPulses
                mask &= ~p["reflected"]
            counts = jnp.zeros(B, jnp.int64).at[p["ev"]].add(mask.astype(jnp.int64))
            start = jnp.cumsum(counts) - counts
            rank = jnp.cumsum(mask) - 1 - start[p["ev"]]
            tier = jnp.searchsorted(jnp.array(widths, jnp.int64), counts, side="left")   # smallest tier that holds it
            hit_t = p["time"] + a["tcorr"][ch]
            if blocks:   # events above the [batch, coinc_hits] buffer: exact link-blocks, packed into the tier rows
                big = mask & (counts[p["ev"]] > widths[0])
                t_link, x_link = self.coinc_links[ti]
                br = CJ.block_rows(p["ev"], big, hit_t.astype(jnp.float64), a["x"][p["bar"]].astype(jnp.float64), B,
                                   t_link * (1 + CJ.SPLIT_SLACK), x_link * (1 + CJ.SPLIT_SLACK), widths[1:],
                                   rows_of[1:])
                unit = jnp.where(big, br["size"], counts[p["ev"]])     # the hits of a hit's row unit
                hit_over |= jnp.any(mask & (unit > widths[-1]))
                hits_used = jnp.maximum(hits_used, jnp.max(jnp.where(mask, unit, 0)))
            else:
                hit_over |= jnp.any(counts > widths[-1])
                hits_used = jnp.maximum(hits_used, jnp.max(counts))
            parts = []
            for k, (G, H) in enumerate(zip(rows_of, widths)):
                packed = blocks and k > 0                                  # a row of blocks
                if packed:
                    held = big & (br["tier"] == k - 1) & (br["row"] < G) & (br["col"] < H)
                    tier_over |= br["need"][k - 1] > G
                    tier_used[k - 1] = jnp.maximum(tier_used[k - 1], br["need"][k - 1])
                elif k == 0:
                    slot_of = jnp.where(tier == 0, jnp.arange(B), G)           # every event has its own row
                    event_at = jnp.arange(B)
                else:
                    member = (tier == k) & (counts > 0)
                    order = jnp.cumsum(member) - 1
                    slot_of = jnp.where(member & (order < G), order, G)
                    event_at = jnp.full(G, B, jnp.int64).at[slot_of].set(jnp.arange(B), mode="drop")
                    tier_over |= member.sum() > G
                    tier_used[k - 1] = jnp.maximum(tier_used[k - 1], member.sum())
                if packed:
                    row, col = jnp.where(held, br["row"], G), jnp.where(held, br["col"], 0)
                else:
                    row = jnp.where(mask & (rank < H), slot_of[p["ev"]], G)
                    col = jnp.clip(rank, 0, H - 1)
                def dense(value, G=G, H=H, row=row, col=col):
                    return jnp.zeros((G, H) + value.shape[1:], value.dtype).at[row, col].set(value, mode="drop")
                bar = p["bar"]
                args = dict(valid=dense(mask), idx=dense(p["idx"]), side=dense(p["sipm"] % 2),
                            bar=dense(bar), sipm=dense(p["sipm"]), first=dense(p["seq"] == 0),
                            layer=dense(a["layer"][bar]), counter=dense(a["counter"][bar]),
                            x=dense(a["x"][bar]), y=dense(a["y"][bar]),
                            t=dense(hit_t), pe=dense(p["pe"] * a["pefac"][ch]),
                            pos=dense(a["pos"][bar]), cut=dense(a["cuts"][ch]))
                if packed:      # reduced precision: each block centred on its first hit (the host finder's groups)
                    reference = dense(hit_t[br["first"]]) if dprec.SINGLE else None
                    if dprec.SINGLE:
                        for name, flat in (("t", hit_t), ("x", a["x"][bar]), ("y", a["y"][bar])):
                            args[name] = jnp.where(args["valid"], args[name] - dense(flat[br["first"]]), args[name])
                    shift = reference if dprec.SINGLE else 0.
                else:
                    reference = args["t"][:, 0]
                    if dprec.SINGLE:
                        for name in ("t", "x", "y"):
                            args[name] = jnp.where(args["valid"], args[name] - args[name][:, :1], args[name])
                    shift = reference[:, None] if dprec.SINGLE else 0.
                K, cluster_slots, windows = slots_of[k]
                result = CJ.find_dense(**args, tp=a["types"][ti]["tp"], cu=a["types"][ti]["cu"],
                                       ld=ld, ns=ns, uniform=uniform, K=K, k_tiers=_coinc_k_tiers(), demand=True,
                                       **({"cluster_slots": cluster_slots} if cluster_slots else {}),
                                       **({"windows": windows} if windows else {}),
                                       **({"seg": dense(br["block"])} if packed else {}))
                comb_over |= jnp.any(result["overflow"])
                slots_used[k] = jnp.maximum(slots_used[k], jnp.max(result["slot_demand"]))
                clusters_used[k] = jnp.maximum(clusters_used[k], jnp.max(result["cluster_demand"]))
                position = result["pos"].reshape(-1, 3)
                time = result["avgtime"] + shift
                if packed:      # each slot's own event and rank in it
                    at = jnp.where(args["valid"], dense(p["ev"]), B)
                    ev, place = at.ravel(), dense(rank).ravel()
                    live = (at < B) & timing["event_mask"][jnp.clip(at, 0, B - 1)]
                else:
                    ev, place = jnp.repeat(event_at, H), jnp.tile(jnp.arange(H, dtype=jnp.int64), G)
                    live = (event_at < B)[:, None] & timing["event_mask"][jnp.clip(event_at, 0, B - 1)][:, None]
                parts.append(dict(mask=(result["root"] & live).ravel(), ev=ev, rank=place,
                                  sectortype=jnp.full(G * H, stype, jnp.int64),
                                  pe=result["pe"].ravel(), time=time.ravel(), poscalc=result["poscalc"].ravel(),
                                  x=position[:, 0], y=position[:, 1], z=position[:, 2],
                                  **self._fields(result, args, lambda: dense(p["pe"]), reference)))
            part = {name: jnp.concatenate([q[name] for q in parts]) for name in parts[0]}
            # the single buffer's order: clusters by (event, rank of the root hit), empty rows after
            size = part["mask"].size
            key = jnp.where(part["mask"], part["ev"] * span + part["rank"], B * span + jnp.arange(size))
            o = jnp.argsort(key)
            part = {name: value[o] for name, value in part.items() if name != "rank"}
            part["ev"] = jnp.clip(part["ev"], 0, B - 1)
            outputs.append(part)
        out = {name: jnp.concatenate([o[name] for o in outputs]) for name in outputs[0]}
        if report:
            out["usage"] = {"coinc_max_hits": hits_used,
                            **{f"coinc_tier_{k}_events": n for k, n in enumerate(tier_used, start=1)}}
            if any(len(t) in (3, 4) for t in self.coinc_tiers):   # slot demands with cluster-slot or window tiers
                out["usage"].update({"coinc_slots": slots_used[0],
                                     **{f"coinc_tier_{k}_slots": n for k, n in enumerate(slots_used[1:], start=1)},
                                     **{f"coinc_tier_{k}_clusters": n
                                        for k, n in enumerate(clusters_used[1:], start=1)}})
        return out, dict(crv_coinc_hits=hit_over, crv_coinc_tier_events=tier_over, crv_coinc_combinations=comb_over)

    def apply(self, collection, timing, assets, key):
        """Return fixed-size digis/pulses/clusters and fatal batch error flags."""
        tables, errors, _ = self.apply_with_usage(collection, timing, assets, key)
        return tables, errors

    def apply_with_usage(self, collection, timing, assets, key):
        """As apply, plus the demand behind each sized buffer (exact while within capacity)."""
        kq, kd = jax.random.split(key)
        q, eq = self.charges(collection, timing, assets, kq, report=True)
        usage = dict(q.pop("usage"))
        d, ed = self.digis(q, timing, assets, kd, report=True)
        usage.update(d.pop("usage"))
        p, ep = self.pulses(d, timing, assets, report=True)
        usage.update(p.pop("usage"))
        c, ec = self.clusters(p, timing, assets, report=True)
        usage.update(c.pop("usage"))
        errors = {**eq, **ed, **ep, **ec}
        tables = {"digis": d, "pulses": p, "clusters": c}
        nonfinite = jnp.array(False)
        for table in tables.values():
            for name, value in table.items():
                if value.dtype.kind == "f":
                    finite = jnp.isfinite(value).reshape(value.shape[0], -1).all(axis=1)
                    nonfinite |= jnp.any(table["mask"] & ~finite)
        errors["crv_nonfinite"] = nonfinite
        rejected = jnp.any(jnp.stack(list(errors.values())))
        tables = {name: {**table, "mask": table["mask"] & ~rejected} for name, table in tables.items()}
        return tables, errors, usage


def _per_block(name, values, blocks):
    if values is None:
        return ()
    if len(values) != len(blocks):
        raise ValueError(f"CRV {name} needs one buffer per charge block ({len(blocks)}), got {len(values)}")
    return values


def prepare(geom, cond, cfg, counters, capacities, tabs, pmap):
    """Prepare immutable numeric assets; caller uploads once and JITs adapter.apply.

    `capacities` may also carry the option `waveform`: "dense" (default, the shared
    `synth_dense` kernel) or "scatter" (`_synth_scatter`; `charges_per_cluster` is then unused).
    Exact restructures, same results, on by default ("dense": the full scans, their equality reference): `digi_starts`
    "rows" (digi starts listed from the rows that hold one, and the scatter synthesis' gated scan stops at the longest
    waveform) and `pulse_scan` "bounded" (pulse-fit peak scans stop at the longest reco waveform, rounds stop once no
    waveform found a pulse).
    Optional outputs: `cluster_fields` "on" adds to the clusters the columns a deadtime ladder reads: tstart and tend
    (earliest and latest member hit time), nhits (members), pe_layer [n, 4] and pe_side [n, 8] (members' pulse PE per
    layer, and per layer and side); "off" (default) computes and returns none of them.
    `photon_blocks` (exact; absent by default): [photons, ...], one per charge block (table, reflector, sensor), each
    at most the shared photons: the block's arrival buffer, sized to its own demand (charges(..., report=True,
    block_usage=True) reports it). Its photons are padded back to the shared width (sipm_input "padded"; "compact"
    ranks the live hits), so the SiPM stage and everything after see the same photons at the same positions: same
    charges, digis, pulses and clusters (the arrival draws are uniforms, prefix-stable under partitionable threefry,
    the JAX default).
    `binomial` "jax" (default) or "stable" (same law, a different random stream: outputs change, distributions do
    not; a new stream counts as an approximation option): kernel A's Binomial(n, p) substep arrivals by
    jax.random.binomial, whose draws depend on the substep buffer's size (its BTRS loop keeps each element's last
    acceptance and runs until all are accepted), or by scintfibrefastsim's stable_binomial (each element from its own
    key under vmap; its draws do not depend on the buffer size).
    `substep_blocks` (absent by default; needs binomial "stable"): [substeps, ...], one per charge block, each at most
    the shared substeps: the block's substep buffer sized to its own demand. With the stable sampler the charges,
    digis, pulses and clusters equal those of the shared substep buffer.
    `sipm_input` "padded" (default) or "compact" (a different random stream of the same law, so an approximation
    option; needs the capacity `sipm_inputs`): the SiPM stage's input. "padded" places every charge block's photons at
    the shared photons width (padding included), then the thermal attempts, and draws by position in that list, so the
    shared photons, thermal and cross-talk capacities select the stream. "compact" keeps only the live hits, optical
    (block, then arrival order) then thermal, each at its rank among them, in a buffer of `sipm_inputs` slots, and
    draws per section (scintfibrefastsim device_sipm draws="section"): the outputs do not depend on the photons,
    photon_blocks, thermal, ct1-ct3, pixel_short, pixel_long_streams, pixel_long_hits or sipm_inputs capacities (any
    sizes that hold the call; nor on substeps and substep_blocks with binomial "stable"; jax.random.binomial's draws
    still depend on substeps), as every draw is a prefix of its own section under partitionable threefry (the JAX
    default), and the SiPM stage processes the live hits instead of every padded slot. crv_sipm_inputs flags a call
    with more live hits (an error: the thermal hits come last, so they are the ones that would not fit);
    charges(report=True) reports their number (usage "sipm_inputs").
    Approximation (on in the W6 default capacity file; the code default stays "all"): `thermal_counters` "hit" draws SiPM thermal noise (dark counts) only on the four SiPMs of
    the counters that have an in-window step in the event, instead of on every SiPM ("all", default). A counter with
    no step then has no thermal hits; with the Run 1A conditions such counters carried no digi in real mixed batches.
    Approximation (absent by default): `pulse_model` "closed_form" gives each reco pulse the Gumbel through its largest
    window sample and its two neighbours instead of the least-squares fit (crvfastsim.reco.pulsefit_jax._three_point);
    "fit" (default) is the fit.
    Exact (absent by default): `coinc_rows` "blocks" (needs coinc_tiers of [rows, hits, windows]) gives the tiers rows
    of exact link-blocks instead of events (Adapter._clusters_tiered): the same clusters, to rounding, with rows whose
    width bounds a block rather than an event; "events" (default) keeps one event per row.
    Approximation (absent by default): `sipm_model` "expected" replaces the SiPM pixel model (pixel streams, recovery,
    cross-talk candidates; "pixel", default) by independent hits on fully recovered pixels with cross-talk drawn by
    generation and added to the hit's charge (_expected_sipm); the photon arrivals and thermal attempts are unchanged.
    The ct1-ct3, pixel_short and pixel_long_* capacities are then unused.
    """
    if not jax.config.jax_enable_x64:
        raise ValueError("JAX_ENABLE_X64=1 is required")
    cfg = deepcopy(cfg)
    capacities = dict(capacities)
    options = {name: capacities.pop(name, DEFAULTS[name]) for name in OPTIONS}
    tiers = capacities.pop("coinc_tiers", None)
    photon_blocks = capacities.pop("photon_blocks", None)
    substep_blocks = capacities.pop("substep_blocks", None)
    sipm_inputs = capacities.pop("sipm_inputs", None)
    for name, value in options.items():
        if value not in OPTIONS[name]:
            raise ValueError(f"CRV option {name} must be one of {OPTIONS[name]}")
    missing, extra = set(CAPACITIES) - set(capacities), set(capacities) - set(CAPACITIES)
    if missing or extra:
        raise ValueError(f"explicit CRV capacities required; missing={sorted(missing)}, extra={sorted(extra)}")
    cap = dict(capacities)
    if any(type(v) is not int or v < 1 for v in cap.values()):
        raise ValueError("CRV capacities must be positive Python integers")
    if tiers is not None:   # [[events, hits(, windows | slots, cluster_slots)], ...]: wider rows for the busy events
        if (not isinstance(tiers, (list, tuple)) or not tiers
                or any(not isinstance(t, (list, tuple)) or len(t) not in (2, 3, 4)
                       or any(type(v) is not int or v < 1 for v in t) for t in tiers)):
            raise ValueError("CRV coinc_tiers must be a non-empty list of [events, hits], [events, hits, windows] or "
                             "[events, hits, slots, cluster_slots] positive integers")
        widths = [cap["coinc_hits"]] + [t[1] for t in tiers]
        if any(b <= a for a, b in zip(widths, widths[1:])):
            raise ValueError("CRV coinc_tiers hits must increase, from above coinc_hits")
        tiers = tuple(tuple(t) for t in tiers)
    if options["coinc_rows"] == "blocks" and (tiers is None or any(len(t) != 3 for t in tiers)):
        raise ValueError("CRV coinc_rows 'blocks' needs coinc_tiers of [rows, hits, windows] (rows of blocks run the "
                         "windows finder)")
    if photon_blocks is not None:   # [photons, ...] per charge block, at most the shared photons
        if (not isinstance(photon_blocks, (list, tuple)) or not photon_blocks
                or any(type(v) is not int or not 1 <= v <= cap["photons"] for v in photon_blocks)):
            raise ValueError("CRV photon_blocks must be positive integers per charge block, each at most the shared "
                             "photons")
        photon_blocks = tuple(photon_blocks)
    if substep_blocks is not None:  # [substeps, ...] per charge block, at most the shared substeps; stable draws only
        if options["binomial"] != "stable":
            raise ValueError("CRV substep_blocks needs binomial 'stable' (jax.random.binomial's draws depend on the "
                             "substep buffer size)")
        if (not isinstance(substep_blocks, (list, tuple)) or not substep_blocks
                or any(type(v) is not int or not 1 <= v <= cap["substeps"] for v in substep_blocks)):
            raise ValueError("CRV substep_blocks must be positive integers per charge block, each at most the shared "
                             "substeps")
        substep_blocks = tuple(substep_blocks)
    if options["sipm_input"] == "compact":   # the live SiPM hits (optical and thermal) of a call
        if type(sipm_inputs) is not int or sipm_inputs < 1:
            raise ValueError("CRV sipm_input 'compact' needs the capacity sipm_inputs, a positive integer")
    elif sipm_inputs is not None:
        raise ValueError("CRV capacity sipm_inputs is only used with sipm_input 'compact'")
    if cap["reco_samples"] < 3 or cap["waveform_samples"] < 3:
        raise ValueError("waveform buffers need at least three samples")
    cond = readout.apply(cond, geom, counters)
    tm = onspill.EventTiming(np.array([[1, 0, 0]]), np.zeros(1), np.zeros(1), np.array([PERIOD]))
    status = onspill._validate(cfg, tm, geom, cond)
    if tuple(cfg.window) != (200., 1500.):
        raise NotImplementedError("resident adapter supports the stock onspill [200,1500] ZS gate only")
    if geom.nbars < 1:
        raise ValueError("CRV geometry must contain bars")
    center, l2w = np.asarray(geom.center), np.asarray(geom.local_to_world)
    if center.shape != (geom.nbars, 3) or not np.isfinite(center).all():
        raise ValueError("invalid CRV geometry centers")
    if l2w.shape != center.shape or l2w.dtype.kind not in "iu" or not np.all(np.sort(l2w, axis=1) == np.arange(3)):
        raise ValueError("invalid CRV local-to-world axis permutations")
    for name in ("pedestal", "pulsearea", "pulseheight", "timeoffset", "deviation", "roc", "feb"):
        v = np.asarray(getattr(cond, name))
        if v.ndim != 1 or len(v) < 4 * geom.nbars or not np.isfinite(v).all():
            raise ValueError(f"invalid CRV conditions {name}")
    if np.any(cond.pulsearea <= 0) or np.any(cond.pulseheight <= 0):
        raise ValueError("CRV pulse calibration must be positive")
    if np.any((cond.deviation * cfg.response.photon_yield_variation_scale + 1) < 0):
        raise ValueError("negative photon probability scale")
    s = cfg.sipm
    for v in (s.n_pixels_x, s.n_pixels_y):
        if type(v) is not int or not 1 <= v < SI.NPIX:
            raise ValueError("invalid SiPM pixel dimensions")
    if max(s.n_pixels_x, s.n_pixels_y) != SI.NPIX - 1:        # the library's grid (npix_of) must be SI.NPIX wide
        raise ValueError("invalid SiPM pixel dimensions: the CRV pixel grid is fixed at max(n_pixels) == 40")
    inactive = np.asarray(s.inactive)
    if inactive.size and (inactive.ndim != 2 or inactive.shape[1] != 2 or inactive.dtype.kind not in "iu"):
        raise ValueError("inactive SiPM pixels must be integer pairs")
    inactive = inactive.astype(np.int64).reshape(-1, 2)
    if np.any(inactive < 0) or np.any(inactive >= SI.NPIX):
        raise ValueError("invalid inactive SiPM pixels")
    if not 0 < s.p_fire(s.overvoltage) <= 1:
        raise ValueError("invalid fully charged SiPM firing probability")
    if not np.isfinite(1400 * s.thermal_rate / s.p_fire(s.overvoltage)):
        raise ValueError("nonfinite thermal Poisson mean")
    pmap = np.asarray(pmap, float)
    if pmap.ndim != 2 or min(pmap.shape) < 1 or pmap.shape[0] > s.n_pixels_x or pmap.shape[1] > s.n_pixels_y or not np.isfinite(pmap).all() or np.any(pmap < 0) or pmap.sum() <= 0:
        raise ValueError("invalid optical pixel map")
    w = cfg.waveform if cfg.waveform is not None else WF.WaveformConfig()
    if w.samples_zs != 12:
        raise NotImplementedError("stock 12-sample ZS is required; NZS is not supported")
    for name in ("single_pe_precision", "single_pe_stretch", "single_pe_max_time", "single_pe_reference_charge", "adc_conversion",
                 "single_pe_scale"):
        if not np.isfinite(getattr(w, name, 1.0)) or getattr(w, name, 1.0) <= 0:
            raise ValueError(f"invalid waveform setting {name}")
    for name in ("noise", "min_voltage"):
        if not np.isfinite(getattr(w, name)) or getattr(w, name) < 0:
            raise ValueError(f"invalid waveform setting {name}")
    if getattr(w, "template_lockstep", False) and abs(round(CH.PERIOD / w.single_pe_precision) * w.single_pe_precision
                                                       - CH.PERIOD) > 1e-6:
        raise ValueError("template_lockstep needs a FEB period that is a multiple of single_pe_precision")
    pcfg = replace(cfg.pulse_reco if cfg.pulse_reco is not None else PF.RecoConfig(), max_pulses=cap["pulse_rounds"])
    pcfg = PF.check_mc_waveform(pcfg, w.single_pe_file)   # the digis are this adapter's MC
    fcfg = cfg.finder if cfg.finder is not None else CO.FinderConfig()
    names = list(geom.sector_names)
    tnames = sorted({cfg.response.sectors[n].table for n in names})
    bysector = [cfg.response.sectors[n] for n in names]
    table_id = np.array([tnames.index(x.table) for x in bysector])[geom.sector]
    reflectors = np.array([x.reflector for x in bysector])[geom.sector]
    yields = np.array([x.yield_per_mev for x in bysector])[geom.sector]
    if not np.isfinite(yields).all() or np.any(yields < 0):
        raise ValueError("invalid scintillation yield")
    speed = PH.bar_ratios(cfg.response.speed_ratio, geom)
    atten = PH.bar_ratios(cfg.response.atten_ratio, geom)
    if not np.isfinite(speed).all() or not np.isfinite(atten).all():
        raise ValueError("nonfinite CRV propagation ratios")
    tables, statics, blocks = [], [], []
    for ti, name in enumerate(tnames):
        dt = tabs[name]
        if not isinstance(dt, PJ.DeviceTable):
            dt = PJ.DeviceTable(dt)
        lookup = dt.L
        inv_v, att = PH.table_propagation(lookup)
        use = table_id == ti
        speed[use] = inv_v * (1 / speed[use] - 1)
        atten[use] = (1 / atten[use] - 1) / att
        for refl in sorted(set(reflectors[use])):
            if abs(refl) != lookup.reflector:
                raise ValueError(f"reflector does not match table {name}")
            blocks.extend((ti, int(refl), sensor) for sensor in ((0, 1, 2, 3) if refl == 0 else (0, 2)))
        tables.append(dict(edges={k: np.asarray(v) for k, v in dt.edges.items()}, prob=np.asarray(dt.prob),
                    cum=np.asarray(dt.cum), dsum=np.asarray(dt.dsum), half_length=np.array(lookup.half_length),
                    ck_scint=np.vstack([np.zeros((1, 2)), lookup.ck_scint]),
                    ck_fiber=np.vstack([np.zeros((1, 2)), lookup.ck_fiber])))
        statics.append((dt.nb, dt.const, dt.offsets))
    nchan = 4 * geom.nbars
    febs = np.column_stack([np.asarray(cond.roc[:nchan]), np.asarray(cond.feb[:nchan])])
    ufeb, feb_index = np.unique(febs, axis=0, return_inverse=True)
    dead = np.zeros(SI.NPIX * SI.NPIX, bool)
    dead[inactive[:, 0] * SI.NPIX + inactive[:, 1]] = True
    G = CO.sector_geom(geom, counters)
    params = CJ.type_params(G, fcfg)
    if not params:
        raise ValueError("no configured CRV coincidence sector types")
    coincidence = CJ.hit_tables(G, cond.status, fcfg)
    coincidence.update(layer=G.layer, counter=G.counter_in_type, x=G.x, y=G.y, pos=G.pos,
                       types=tuple(dict(tp=p.tp, cu=p.cu) for p in params.values()))
    links = (tuple(tuple(float(v) for v in CJ.split_scales(G, p, coincidence, t)) for t, p in params.items())
             if options["coinc_rows"] == "blocks" else ())
    assets = dict(geometry=dict(center=np.asarray(geom.center), l2w=np.asarray(geom.local_to_world),
                    table=table_id, reflector=reflectors, **{"yield": yields}, speed=speed, atten=atten),
                  tables=tuple(tables), status=status, raw_status=np.asarray(cond.status[:nchan]),
                  deviation=np.asarray(cond.deviation[:nchan]), feb_index=feb_index,
                  pixel_cum=np.cumsum(pmap.ravel()) / pmap.sum(), dead=dead,
                  q_ct=np.array((1 - (1 - s.cross_talk) ** .25) / s.p_fire(s.overvoltage)),
                  template=WF.template(w),
                  coincidence=coincidence,
                  **{name: np.asarray(getattr(cond, name)[:nchan]) for name in ("pedestal", "pulsearea", "pulseheight", "timeoffset")})
    if options["sipm_model"] == "expected":   # live fractions of the photon-map draw (lrint: bin or bin + 1) and of the
        pw = (pmap / pmap.sum()).ravel()         # thermal draw (uniform over n_pixels_x x n_pixels_y)
        bx, by = np.divmod(np.arange(pw.size), pmap.shape[1])
        on = np.mean([~dead[(bx + hx) * SI.NPIX + by + hy] for hx in (0, 1) for hy in (0, 1)], axis=0)
        gx, gy = np.meshgrid(np.arange(s.n_pixels_x), np.arange(s.n_pixels_y), indexing="ij")
        assets["sipm_live"] = np.array([float(pw @ on), float(np.mean(~dead[gx * SI.NPIX + gy]))])
    assets = jax.tree_util.tree_map(lambda x: np.array(x, copy=True), assets)
    for leaf in jax.tree_util.tree_leaves(assets):
        leaf.setflags(write=False)
    return Adapter(assets, cap, tuple(blocks), tuple(statics),
                   tuple((int(t), p.ld, p.ns, p.uniform) for t, p in params.items()),
                   cfg, w, pcfg, fcfg, geom.nbars, len(ufeb), pmap.shape[1], options["waveform"],
                   options["digi_starts"], options["pulse_scan"], options["thermal_counters"], tiers or (),
                   options["cluster_fields"], _per_block("photon_blocks", photon_blocks, blocks), options["binomial"],
                   _per_block("substep_blocks", substep_blocks, blocks), sipm_input=options["sipm_input"],
                   sipm_inputs=sipm_inputs or 0, pulse_model=options["pulse_model"], sipm_model=options["sipm_model"],
                   coinc_rows=options["coinc_rows"], coinc_links=links)
