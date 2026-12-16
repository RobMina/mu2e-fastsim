"""The CRV model of Offline v13_52_00 (SimJob MDC2025bj) against literal transcriptions of the stock code: the
single-PE template loader and the waveform generator of CRVResponse (Mu2e/Offline#2228), the ringing subtraction and
the reflected-pulse flag of CRVReco (#2228, #2163), the reflected-pulse cut and the adjusted cluster times of the
coincidence finder, the NaN CrvStep end time (#2073, #2186) and the runconfig model pins. Synthetic inputs only (a
template file written to tmp_path), no assets. The JAX twins run in the device float of MU2EFS_DEVICE_FLOAT: exact
in float64, to float32 rounding otherwise."""
from dataclasses import replace
import math

import numpy as np
import pytest

from crvfastsim import runconfig
from crvfastsim.reco import coinc as C
from crvfastsim.reco import pulsefit as PF
from crvfastsim.reco import waveform as WF
from crvfastsim.response import photons as PH
from mu2efastsim import precision as dprec

PERIOD = 12.5


# ---------------------------------------------------------------------------------------------------------------------
# literal transcriptions of the stock code (Offline v13_52_00)

def stock_load(path, precision, stretch, scale, end_time):
    """MakeCrvWaveforms::LoadSinglePEWaveform: (template, undershoot start time)."""
    raw = []
    with open(path) as f:
        for line in f:
            if line.split():
                t, v = line.split()
                raw.append((float(t), float(v)))
    peak = raw[0][0]
    vmax = raw[0][1]
    for t, v in raw:                                   # std::max_element: the first largest
        if vmax < v:
            peak, vmax = t, v
    w = [(peak - (peak - t) * stretch, v * scale) for t, v in raw]
    out = []
    index = 1
    current = 0.0
    while current <= end_time:
        while index < len(w):
            t1, v1 = w[index - 1]
            t2, v2 = w[index]
            if current < t1:
                out.append(0.0)
                break
            if t1 <= current < t2:
                out.append((v2 - v1) * ((current - t1) / (t2 - t1)) + v1)
                break
            index += 1
        current += precision
    last = next(i for i in range(len(out) - 2, -1, -1) if out[i] > 0)   # rbegin()+1 .. rend(), v > 0
    return np.array(out), (last + 1) * precision


def lrint(x):
    return int(np.rint(x))                             # round half to even, as the default rounding mode


def stock_digis(chan, time, charge, tdc0, tmpl, undershoot, cfg, window):
    """CrvWaveformsGenerator::produce (ZS part, no noise) + MakeCrvWaveforms::MakeWaveform + CrvDigitizer, per SiPM.
    After a digi the scan resumes numberSamplesZS samples on: the inner loop's twelve ++i, then the stock --i that
    cancels the outer loop's ++i. A start outside the digitisation window only takes the outer ++i."""
    zs, prec, qref, end_time = cfg.samples_zs, cfg.single_pe_precision, cfg.single_pe_reference_charge, \
        cfg.single_pe_max_time
    step = lrint(PERIOD / prec)
    vmax = max(tmpl)
    S = len(tmpl)
    digis = []
    for c in sorted(set(chan.tolist())):
        sel = np.flatnonzero(chan == c)
        T0 = tdc0[c]
        clusters = []
        for t, q in zip(time[sel], charge[sel]):          # FindChargeClusters
            if not clusters or t - clusters[-1][-1][0] > end_time + 4 * PERIOD:
                clusters.append([])
            clusters[-1].append((float(t), float(q)))
        for cl in clusters:
            if len(cl) * vmax < cfg.min_voltage:
                continue
            most, first = 0, 0                            # MaxChargesWithinTimeWindow
            for last in range(len(cl)):
                while cl[last][0] - cl[first][0] > undershoot:
                    first += 1
                most = max(most, last - first + 1)
            if most * vmax < cfg.min_voltage:
                continue
            first_time = cl[0][0] - 3.0 * PERIOD
            start = math.ceil((first_time - T0) / PERIOD) * PERIOD + T0
            end = cl[-1][0] + undershoot + (zs + 4) * PERIOD
            maxn = int(math.floor((end - start) / PERIOD)) + 1
            est = int((cl[-1][0] - cl[0][0] + end_time) / PERIOD)
            wave = [0.0] * min(est, maxn)
            for t, q in cl:
                q = q / qref
                tmp = math.ceil((t - start) / PERIOD)
                if tmp < 0:
                    tmp = 0
                wi = lrint(tmp)
                si = lrint((wi * PERIOD + start - t) / prec)
                while si < 0:
                    wi += 1
                    si += step
                if si >= S:
                    continue
                last_index = min(wi + (S - 1 - si) // step, maxn - 1)
                if last_index >= len(wave):
                    wave.extend([0.0] * (last_index + 1 - len(wave)))
                while wi <= last_index:
                    wave[wi] += tmpl[si] * q
                    wi += 1
                    si += step
            i = 0
            while i < len(wave):
                if any(wave[j] > cfg.min_voltage for j in range(max(i, 2) - 2, min(i + 3, len(wave)))):
                    t_digi = start + i * PERIOD
                    if t_digi < window[0] or t_digi > window[1]:
                        i += 1
                        continue
                    volts = []
                    for _ in range(zs):
                        volts.append(wave[i] if i < len(wave) else 0.0)
                        i += 1
                    adc = [int(min(max(v * cfg.adc_conversion + cfg.pedestal + 0.5, cfg.min_adc), cfg.max_adc))
                           for v in volts]
                    digis.append((c, t_digi, lrint((t_digi - T0) / PERIOD), volts, adc))
                    i -= 1                                # stock --i
                i += 1
    return dict(chan=np.array([d[0] for d in digis], np.int64), start=np.array([d[1] for d in digis]),
                starttdc=np.array([d[2] for d in digis], np.int64),
                volt=np.array([d[3] for d in digis]).reshape(-1, zs),
                adc=np.array([d[4] for d in digis], np.int64).reshape(-1, zs))


def stock_reflected(wf, seq, time, height, failed, cfg):
    """CrvRecoPulsesFinder::produce: the reflectedPulse flag of the j == 1 pulse of a waveform (float heights and
    parameters, double times)."""
    out = np.zeros(len(seq), bool)
    ratio, tmin, tmax = np.float32(cfg.reflected_max_height_ratio), np.float32(cfg.reflected_min_dt), \
        np.float32(cfg.reflected_max_dt)
    for k in range(1, len(seq)):
        if seq[k] == 1 and wf[k - 1] == wf[k]:
            dt = float(time[k]) - float(time[k - 1])
            out[k] = (not failed[k] and not failed[k - 1] and
                      np.float32(height[k]) < np.float32(ratio * np.float32(height[k - 1])) and
                      dt > float(tmin) and dt < float(tmax))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# synthetic inputs

@pytest.fixture(scope="module")
def template_file(tmp_path_factory):
    """A single-PE shape on a 0.8 ns grid (not a multiple of the 0.5 ns resampling): a pulse peaking at 22 ns, an AFE
    ringing bump, then a long undershoot; named as a v4 file."""
    t = np.arange(0.0, 300.0, 0.8)
    v = 5e-3 * (t / 22.0) ** 2 * np.exp(2.0 * (1.0 - t / 22.0))
    v += 3e-4 * np.exp(-0.5 * ((t - 75.0) / 8.0) ** 2)
    v -= np.where(t > 95.0, 2.5e-4 * (1.0 - np.exp(-(t - 95.0) / 15.0)) * np.exp(-(t - 95.0) / 400.0), 0.0)
    path = tmp_path_factory.mktemp("template") / "singlePEWaveform_v4.txt"
    np.savetxt(path, np.column_stack([t, v]), fmt="%.4f %.6e")
    return path


@pytest.fixture(scope="module")
def wcfg(template_file):
    return replace(WF.WaveformConfig(), single_pe_file=str(template_file))


def charges(cfg, seed=5):
    """Charges of 6 SiPMs (grouped by SiPM, time-ordered): a dense pulse and a second cluster beyond the cluster gap,
    a cluster that passes the count but not MaxChargesWithinTimeWindow, a cluster below the count, two pulses in one
    cluster, and a pulse large enough to clamp the ADC."""
    rng = np.random.default_rng(seed)
    qref = cfg.single_pe_reference_charge
    rows = [(0, 300.0 + np.sort(rng.exponential(8.0, 30))),
            (0, 5400.0 + np.sort(rng.exponential(6.0, 12))),
            (1, 400.0 + 200.0 * np.arange(9)),
            (2, 700.0 + np.sort(rng.exponential(5.0, 3))),
            (3, np.sort(np.r_[350.0 + rng.exponential(6.0, 35), 520.0 + rng.exponential(6.0, 25)])),
            (4, 900.0 + np.sort(rng.exponential(4.0, 900))),
            (5, 1450.0 + np.sort(rng.exponential(7.0, 40)))]
    chan = np.concatenate([np.full(len(t), c) for c, t in rows]).astype(np.int64)
    time = np.concatenate([t for _, t in rows])
    charge = rng.uniform(0.6, 1.2, len(time)) * qref
    tdc0 = rng.uniform(0.0, PERIOD, 6)
    return chan, time, charge, tdc0


def assert_digis(got, ref, exact=True):
    for k in ("chan", "starttdc"):
        np.testing.assert_array_equal(got[k], ref[k], err_msg=k)
    np.testing.assert_allclose(got["start"], ref["start"], rtol=0, atol=1e-9)
    if exact:
        np.testing.assert_array_equal(got["volt"], ref["volt"])
        np.testing.assert_array_equal(got["adc"], ref["adc"])
    else:   # the JAX sum over charges (another order, or the float32 device float)
        np.testing.assert_allclose(got["volt"], ref["volt"], rtol=0, atol=1e-5 if dprec.SINGLE else 1e-12)
        assert np.max(np.abs(np.asarray(got["adc"], np.int64) - ref["adc"]), initial=0) <= (1 if dprec.SINGLE else 0)


# ---------------------------------------------------------------------------------------------------------------------
# CRVResponse: template and waveforms (Mu2e/Offline#2228)

def test_template_version_and_check_mc_waveform():
    assert WF.template_version("Offline/CRVResponse/data/singlePEWaveform_v4.txt") == 4
    assert WF.template_version("/a/b/singlePEWaveform_v12.txt") == 12
    assert WF.template_version("Offline/CRVResponse/data/singlePEWaveform.txt") == 1
    assert WF.template_version("Offline/CRVResponse/data/myWaveform.txt") == -1
    assert WF.has_ringing(WF.WaveformConfig()) and not WF.has_ringing(WF.WAVEFORM_V13_41)
    on = PF.RecoConfig()
    assert PF.check_mc_waveform(on, "Offline/CRVResponse/data/singlePEWaveform_v4.txt") is on
    for path in ("Offline/CRVResponse/data/singlePEWaveform_v3.txt", "singlePEWaveform.txt", "other.txt", None):
        assert PF.check_mc_waveform(on, path) == replace(on, remove_ringing_artifacts=False)
    assert PF.check_mc_waveform(PF.RECO_V13_41, "singlePEWaveform_v4.txt") is PF.RECO_V13_41


@pytest.mark.parametrize("stretch,scale,end_time", [(0.983, 1.139, 4000.0), (1.047, 1.0, 150.0), (1.0, 2.0, 299.0)])
def test_template_loader_is_the_stock_loader(template_file, stretch, scale, end_time):
    ref, undershoot = stock_load(template_file, 0.5, stretch, scale, end_time)
    got = WF.single_pe_template(str(template_file), 0.5, stretch, end_time, scale, True)
    np.testing.assert_array_equal(got, ref)
    cfg = replace(WF.WaveformConfig(), single_pe_file=str(template_file), single_pe_stretch=stretch,
                  single_pe_scale=scale, single_pe_max_time=end_time)
    np.testing.assert_array_equal(WF.template(cfg), ref)
    assert WF.undershoot_start(cfg) == undershoot


def test_default_model_is_v13_52_00():
    cfg = WF.WaveformConfig()
    assert cfg.single_pe_file.endswith("singlePEWaveform_v4.txt")
    assert (cfg.single_pe_stretch, cfg.single_pe_scale, cfg.single_pe_max_time, cfg.min_voltage) == \
        (0.983, 1.139, 4000.0, 0.031)
    assert cfg.template_about_peak and cfg.window_prefilter and cfg.template_lockstep
    assert (cfg.lead_periods, cfg.end_cap_samples) == (3, cfg.samples_zs + 4)
    assert WF.cluster_gap(cfg) == 4000.0 + 4 * PERIOD
    old = WF.WAVEFORM_V13_41
    assert old.single_pe_file.endswith("singlePEWaveform_v3.txt") and old.lead_periods == 1
    assert not (old.template_about_peak or old.window_prefilter or old.template_lockstep)
    assert old.end_cap_samples is None and WF.cluster_gap(old) == 100.0 + 4 * PERIOD
    assert set(WF.WAVEFORM_MODELS) == set(runconfig.OFFLINE_MODELS)


def test_default_search_finds_every_model_template(monkeypatch, tmp_path):
    """Without MU2E_SEARCH_PATH the templates of both models resolve: the CVMFS roots include the release that first
    carries singlePEWaveform_v4 (v13_52_00) after the geometry release (v13_39_00, which has v3 only), and sites
    without CVMFS fetch a template at that release."""
    from crvfastsim import geometry as GE
    assert GE.OFFLINE_ROOTS[-2:] == (f"{GE.CVMFS_OFFLINE}/{GE.OFFLINE_TAG}", f"{GE.CVMFS_OFFLINE}/{GE.TEMPLATE_TAG}")
    old_root, new_root = tmp_path / GE.OFFLINE_TAG, tmp_path / GE.TEMPLATE_TAG
    files = {m: c.single_pe_file for m, c in WF.WAVEFORM_MODELS.items()}
    for root, models in ((old_root, ["v13_41_00"]), (new_root, list(files))):
        for m in models:
            f = root / files[m]
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("0 0\n")
    monkeypatch.delenv("MU2E_SEARCH_PATH", raising=False)
    monkeypatch.setenv("CRVFS_NO_FETCH", "1")
    monkeypatch.setattr(GE, "OFFLINE_ROOTS", (str(old_root), str(new_root)))
    assert GE.find_counters(files["v13_41_00"]) == str(old_root / files["v13_41_00"])
    assert GE.find_counters(files["v13_52_00"]) == str(new_root / files["v13_52_00"])
    # no CVMFS mount: fetched over HTTP at the release that carries the file
    monkeypatch.setattr(GE, "OFFLINE_ROOTS", ())
    monkeypatch.delenv("CRVFS_NO_FETCH")
    monkeypatch.setenv("CRVFS_OFFLINE_CACHE", str(tmp_path / "cache"))
    fetched = []

    class Repo:
        def __init__(self, *a):
            pass

        def fetch(self, src, dest):
            fetched.append(src)
            with open(dest, "w") as f:
                f.write("0 0\n")

    from mu2efastsim import cvmfsget
    monkeypatch.setattr(cvmfsget, "Repo", Repo)
    rel = files["v13_52_00"][len("Offline/"):]
    got = GE.find_counters(files["v13_52_00"])
    assert fetched == [f"/Musings/Offline/{GE.TEMPLATE_TAG}/Offline/{rel}"]
    assert got == str(tmp_path / "cache" / GE.TEMPLATE_TAG / "Offline" / rel)
    assert GE._public_tag("Mu2eG4/geom/crv_counters_extracted_v04.txt") == GE.OFFLINE_TAG
    assert GE._public_tag("CRVConditions/data/calib.txt") is None


@pytest.mark.parametrize("window", [(0.0, 1e5), (320.0, 1500.0)])
def test_waveforms_are_the_stock_generator(wcfg, window):
    chan, time, charge, tdc0 = charges(wcfg)
    tmpl, undershoot = stock_load(wcfg.single_pe_file, wcfg.single_pe_precision, wcfg.single_pe_stretch,
                                  wcfg.single_pe_scale, wcfg.single_pe_max_time)
    ref = stock_digis(chan, time, charge, tdc0, tmpl, undershoot, wcfg, window)
    got = WF.synthesize(chan, time, charge, tdc0, wcfg, window=window)
    assert_digis(got, ref)
    assert set(ref["chan"].tolist()) >= {0, 3, 4}
    assert 1 not in ref["chan"] and 2 not in ref["chan"]            # prefilter and count skip
    assert (ref["adc"] == wcfg.max_adc).any()                         # clamp before the int16 cast
    lay = WF.cluster_layout(chan, time, tdc0, wcfg)
    assert len(lay["keep"]) == 7 and lay["keep"].tolist() == [True, True, False, False, True, True, True]


def test_waveform_jax_stock_scan_is_the_stock_generator(wcfg):
    pytest.importorskip("jax")
    from crvfastsim.reco import waveform_jax as WJ
    chan, time, charge, tdc0 = charges(wcfg)
    tmpl, undershoot = stock_load(wcfg.single_pe_file, wcfg.single_pe_precision, wcfg.single_pe_stretch,
                                  wcfg.single_pe_scale, wcfg.single_pe_max_time)
    window = (320.0, 1500.0)
    ref = stock_digis(chan, time, charge, tdc0, tmpl, undershoot, wcfg, window)
    got = WJ.synthesize(chan, time, charge, tdc0, wcfg, window=window, stock_scan=True)
    assert_digis(got, ref, exact=False)
    numpy = WF.synthesize(chan, time, charge, tdc0, wcfg)
    assert_digis(WJ.synthesize(chan, time, charge, tdc0, wcfg), numpy, exact=False)


def test_adc_clamped_before_the_int16_narrowing(wcfg):
    """Mu2e/Offline#1956 (stock since v13_40_00): samples with V * adc_conversion + pedestal beyond the int16 range read
    max_adc (narrowing first would wrap around), in the NumPy port and in the JAX path."""
    i16 = np.iinfo(np.int16).max
    qref = wcfg.single_pe_reference_charge
    peak = float(np.max(WF.template(wcfg)))
    nq = 30                                                   # passes the count and MaxChargesWithinTimeWindow
    npe = math.ceil(4 * (i16 - wcfg.pedestal) / (wcfg.adc_conversion * peak) / nq)
    chan = np.zeros(nq, np.int64)
    time = 400.0 + np.linspace(0.0, 2.0, nq)
    charge = np.full(nq, npe * qref)
    tdc0 = np.zeros(1)
    window = (0.0, 1e5)
    tmpl, undershoot = stock_load(wcfg.single_pe_file, wcfg.single_pe_precision, wcfg.single_pe_stretch,
                                  wcfg.single_pe_scale, wcfg.single_pe_max_time)
    ref = stock_digis(chan, time, charge, tdc0, tmpl, undershoot, wcfg, window)
    got = WF.synthesize(chan, time, charge, tdc0, wcfg, window=window)
    assert_digis(got, ref)
    assert (got["volt"] * wcfg.adc_conversion + wcfg.pedestal > i16).any()
    over = got["volt"] * wcfg.adc_conversion + wcfg.pedestal + 0.5 >= wcfg.max_adc
    assert over.any() and (got["adc"][over] == wcfg.max_adc).all()
    assert (got["adc"] >= wcfg.min_adc).all() and (got["adc"] <= wcfg.max_adc).all()
    pytest.importorskip("jax")
    from crvfastsim.reco import waveform_jax as WJ
    jgot = WJ.synthesize(chan, time, charge, tdc0, wcfg, window=window)
    for k in ("chan", "starttdc"):
        np.testing.assert_array_equal(jgot[k], ref[k], err_msg=k)
    np.testing.assert_allclose(jgot["volt"], ref["volt"], rtol=1e-5 if dprec.SINGLE else 1e-12,
                               atol=1e-5 if dprec.SINGLE else 1e-12)
    np.testing.assert_array_equal(np.asarray(jgot["adc"])[over], wcfg.max_adc)
    assert np.max(np.abs(np.asarray(jgot["adc"], np.int64) - ref["adc"]), initial=0) <= (1 if dprec.SINGLE else 0)


def test_bucketed_and_fixed_synthesis_follow_the_numpy_port(wcfg):
    pytest.importorskip("jax")
    from crvfastsim.capacity import Capacities
    from crvfastsim.reco import cli, waveform_jax as WJ
    chan, time, charge, tdc0 = charges(wcfg)
    Q = {"row": chan, "time": time, "charge": charge}
    ref = WF.synthesize(chan, time, charge, tdc0, wcfg)
    assert_digis(cli._synth_jax_bucketed(WJ, Q, tdc0, wcfg, budget_gib=0.01), ref, exact=False)
    rec = Capacities(record=True)
    assert_digis(cli._synth_jax_fixed(WJ, Q, tdc0, wcfg, rec), ref, exact=False)
    assert any(k.startswith("synth_samples/") for k in rec.report()["usage"])


# ---------------------------------------------------------------------------------------------------------------------
# CRVReco: ringing subtraction and reflected-pulse flag (Mu2e/Offline#2228, #2163)

def ringing_batch(W=24, L=36, seed=3, echo=True):
    """Waveforms of one Gumbel pulse plus its AFE ringing echo (the stock artifact parameters)."""
    rng = np.random.default_rng(seed)
    start = np.full(W, 100, np.int64)
    t = (start[:, None] + np.arange(L)[None, :]) * PERIOD
    A = rng.uniform(1000.0, 1500.0, W) * np.e
    mu = (100 + rng.uniform(7.0, 10.0, W)) * PERIOD
    b = rng.uniform(13.0, 17.0, W)
    y = PF.gumbel(t, A[:, None], mu[:, None], b[:, None])
    if echo:
        rh, rt, rb = PF.ringing_params(PF.RecoConfig())
        y = y + PF.gumbel(t, A[:, None] * rh, mu[:, None] + rt, b[:, None] * rb)
    adc = np.rint(100.0 + y).astype(np.int64)
    return adc, np.full(W, L), start, np.full(W, 100), np.full(W, 2045.0), np.full(W, 400.0)


def pulses_per_waveform(res, W):
    return np.bincount(res["wf"], minlength=W)


def test_ringing_subtraction_absorbs_the_echo():
    args = ringing_batch()
    W = len(args[0])
    on = PF.reconstruct(*args, PF.RecoConfig())
    off = PF.reconstruct(*args, replace(PF.RecoConfig(), remove_ringing_artifacts=False))
    assert (pulses_per_waveform(on, W) == 1).all()
    assert (pulses_per_waveform(off, W) >= 2).all()
    rh, rt, rb = (float(np.float32(x)) for x in (0.0684, 51.1, 0.75))
    ok = ~on["failed"]
    assert ok.all()
    np.testing.assert_array_equal(on["ring_time"], on["fit_mu"] + rt)
    np.testing.assert_array_equal(on["ring_height"], (on["fit_A"] * rh / np.e).astype(np.float32))
    np.testing.assert_array_equal(on["ring_beta"], (on["fit_b"] * rb).astype(np.float32))
    for k in ("ring_time", "ring_height", "ring_beta"):
        assert not off[k].any() and not PF.reconstruct(*args, PF.RECO_V13_41)[k].any()


def test_reflected_flag_is_the_stock_flag():
    rng = np.random.default_rng(11)
    n_wf = 400
    npulse = rng.integers(1, 4, n_wf)
    wf = np.repeat(np.arange(n_wf), npulse)
    seq = np.concatenate([np.arange(k) for k in npulse])
    t0 = rng.uniform(0, 1000, n_wf)[wf]
    time = t0 + seq * rng.choice([20.0, 30.0, 45.0, 80.0, 95.0], len(seq)) + rng.normal(0, 1e-9, len(seq))
    height = rng.uniform(1, 100, len(seq)) * np.where(seq > 0, rng.uniform(0.05, 0.6, len(seq)), 1.0)
    failed = rng.random(len(seq)) < 0.1
    for cfg in (PF.RecoConfig(), replace(PF.RecoConfig(), reflected_max_height_ratio=0.45, reflected_min_dt=25.0)):
        got = PF.reflected_flags(wf, seq, time, height, failed, cfg)
        np.testing.assert_array_equal(got, stock_reflected(wf, seq, time, height, failed, cfg))
        assert got.any() and not got[seq != 1].any()
    # strict time bounds and the float32 height product
    cfg = PF.RecoConfig()
    w2, s2 = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    assert not PF.reflected_flags(w2, s2, [0.0, 30.0, 0.0, 80.0], [10.0, 1.0, 10.0, 1.0], np.zeros(4, bool), cfg).any()
    h = np.array([10.0, np.nextafter(np.float32(3.0), np.float32(0.0)), 10.0, 3.0000002])
    np.testing.assert_array_equal(PF.reflected_flags(w2, s2, [0.0, 50.0, 0.0, 50.0], h, np.zeros(4, bool), cfg),
                                  stock_reflected(w2, s2, [0.0, 50.0, 0.0, 50.0], h, np.zeros(4, bool), cfg))


def test_reconstruct_flags_reflected_pulses_as_stock():
    args = list(ringing_batch(W=40, echo=True))
    t = (args[2][:, None] + np.arange(args[0].shape[1])[None, :]) * PERIOD
    rng = np.random.default_rng(4)
    mu2 = (100 + rng.uniform(11.0, 15.0, len(t))) * PERIOD + rng.choice([0.0, 30.0], len(t))
    args[0] = args[0] + np.rint(PF.gumbel(t, 260.0 * np.e, mu2[:, None], 15.0)).astype(np.int64)
    res = PF.reconstruct(*args, PF.RecoConfig())
    np.testing.assert_array_equal(res["reflected"], stock_reflected(res["wf"], res["seq"], res["time"],
                                                                    res["height"], res["failed"], PF.RecoConfig()))
    assert res["reflected"].any()


@pytest.mark.parametrize("model", sorted(PF.RECO_MODELS))
def test_pulsefit_jax_ringing_and_reflected_match_numpy(model):
    pytest.importorskip("jax")
    from crvfastsim.reco import pulsefit_jax as PJ
    cfg = PF.RECO_MODELS[model]
    args = ringing_batch(W=32)
    ref = PF.reconstruct(*args, cfg)
    out = PJ.to_flat(PJ.reconstruct_dense(*[np.asarray(a) for a in args], cfg=cfg))
    np.testing.assert_array_equal(out["wf"], ref["wf"])
    np.testing.assert_array_equal(out["seq"], ref["seq"])
    np.testing.assert_array_equal(out["reflected"], ref["reflected"])
    tol = 1e-3 if dprec.SINGLE else 1e-4
    np.testing.assert_allclose(out["ring_time"], ref["ring_time"], rtol=0, atol=tol)
    np.testing.assert_allclose(out["ring_height"], ref["ring_height"], rtol=1e-5, atol=0)
    np.testing.assert_allclose(out["ring_beta"], ref["ring_beta"], rtol=1e-5, atol=0)
    assert bool(out["ring_height"].any()) == (model == "v13_52_00")


# ---------------------------------------------------------------------------------------------------------------------
# CRVReco: coincidence finder (reflected-pulse cut, adjusted times, timeOffset)

def finder_inputs():
    """One T2 module of 4 layers x 2 bars (test_coinc_attachment_jax's), a 4-layer coincidence on side 0 at 100 ns,
    and a sequence-1 pulse on another side-0 SiPM of bar 0 (pulse 4)."""
    layer = np.repeat(np.arange(4), 2)
    x = np.tile([0., 40.], 4)
    y = layer * 20.
    G = C.SectorGeom(np.zeros(8, int), layer, np.tile([0, 1], 4), x, y, np.column_stack([x, y, np.zeros(8)]),
                     np.array([2]), np.array([3]), ['T2'], np.array([-1400.]), np.array([1400.]), np.array([True]),
                     np.array([True]))
    a = np.array([(b, 0, 100., 10., 0) for b in (0, 2, 4, 6)] + [(0, 2, 101., 10., 1)])
    p = dict(idx=np.arange(len(a)), bar=a[:, 0].astype(int), sipm=a[:, 1].astype(int), time=a[:, 2], pe=a[:, 3],
             seq=a[:, 4].astype(int))
    return G, p


@pytest.mark.parametrize("flag,ignore,member", [(True, True, False), (True, False, True), (False, True, True)])
def test_finder_drops_reflected_pulses(flag, ignore, member):
    G, p = finder_inputs()
    p["reflected"] = np.array([False] * 4 + [flag])
    cfg = replace(C.FinderConfig(), ignore_secondary_pulses=False, ignore_reflected_pulses=ignore)
    status = np.zeros(32, int)
    for vectorized in (False, True):
        ref = C.find_event(p, G, status, cfg, vectorized=vectorized)
        assert len(ref) == 1 and (4 in ref[0]["pulses"]) == member
    no_flags = {k: v for k, v in p.items() if k != "reflected"}
    assert 4 in C.find_event(no_flags, G, status, cfg)[0]["pulses"]


@pytest.mark.parametrize("tiers", [((32, 8, 2),), ((4, 1, 2),)])     # the second sends the event to coinc.py
@pytest.mark.parametrize("ignore", [True, False])
def test_finder_jax_drops_reflected_pulses(tiers, ignore):
    pytest.importorskip("jax")
    from crvfastsim.reco import coinc_jax as J
    G, p = finder_inputs()
    refl = np.array([False] * 4 + [True])
    cfg = replace(C.FinderConfig(), ignore_secondary_pulses=False, ignore_reflected_pulses=ignore)
    status = np.zeros(32, int)
    ref = C.find_event({**p, "reflected": refl}, G, status, cfg)
    expected = {(0, r["sectortype"], tuple(sorted(r["pulses"]))) for r in ref}
    cols = [p[k] for k in ("idx", "bar", "sipm", "time", "pe", "seq")]
    out = J.finish(J.find_async(np.zeros(len(p["idx"]), int), *cols, G, status, cfg, tiers=tiers, split=False,
                                split_min=1, with_pos=True, reflected=refl))
    assert J.cluster_keys(out) == expected
    out = J.find(np.zeros(len(p["idx"]), int), *cols, G, status, cfg, tiers=tiers, split=False, split_min=1,
                 reflected=refl)
    assert J.cluster_keys(out) == expected
    assert any((4 in k[2]) != ignore for k in expected)


def test_adjusted_cluster_times():
    cfg = C.FinderConfig()
    v, off, half = cfg.fiber_signal_speed, cfg.time_offset, 1000.0
    st, tmin, tmax = [110.0, 120.0], [105.0, 118.0], [115.0, 125.0]
    # position calculated: each side's range shifted by (side time - hit time)
    assert C._adjusted_times(100.0, [2, 2], st, tmin, tmax, True, half, cfg) == (95.0, 105.0)
    # both sides, no position: the range of both sides minus twice the half length, minus timeOffset
    assert C._adjusted_times(100.0, [2, 2], st, tmin, tmax, False, half, cfg) == \
        (105.0 - 2.0 * half / v - off, 125.0 - off)
    # one side, no position: widened by the half length on both ends
    assert C._adjusted_times(100.0, [2, 0], st, tmin, tmax, False, half, cfg) == \
        (95.0 - half / v, 105.0 + half / v)
    assert C._adjusted_times(100.0, [0, 3], st, tmin, tmax, False, half, cfg) == \
        (98.0 - half / v, 105.0 + half / v)
    G, p = finder_inputs()
    r = C.find_event(p, G, np.zeros(32, int), cfg)[0]
    assert r["start_adj"] <= r["avgtime"] <= r["end_adj"]


@pytest.mark.parametrize("model", ["v13_52_00", "v13_41_00"])
def test_reco_cli_secondary_pulse_option(model):
    """reco-vr3 & co.: the finder's secondary-pulse setting is the model's unless --ignore-secondary-pulses names the
    reference tables' (the CrvFastSim dump fcls: true); nothing else of the finder changes."""
    import argparse
    from crvfastsim.reco import cli
    ap = argparse.ArgumentParser()
    cli.add_reco_args(ap, "vr3")
    base = C.FINDER_MODELS[model]
    for flag, want in ((None, base.ignore_secondary_pulses), ("model", base.ignore_secondary_pulses),
                       ("true", True), ("false", False)):
        argv = ["x.root", "--offline-model", model] + ([] if flag is None else ["--ignore-secondary-pulses", flag])
        f = cli._models(ap.parse_args(argv))[2]
        assert f == replace(base, ignore_secondary_pulses=want), flag
    assert cli._models(argparse.Namespace())[2] is C.FINDER_V13_52


def test_finder_models():
    new, old = C.FINDER_MODELS["v13_52_00"], C.FINDER_MODELS["v13_41_00"]
    assert new is C.FINDER_V13_52 and new.time_offset == 30.8 and new.ignore_reflected_pulses
    assert not new.ignore_secondary_pulses                 # CRVReco prolog_v12: ignoreSecondaryPulses false
    assert old.time_offset == 34.5 and not old.ignore_reflected_pulses and old.ignore_secondary_pulses
    assert replace(old, time_offset=30.8, ignore_reflected_pulses=True, ignore_secondary_pulses=False) == new
    assert replace(C.FinderConfig(), ignore_secondary_pulses=False) == new
    assert PF.RECO_MODELS["v13_52_00"].default_beta == 15.0 and PF.RECO_MODELS["v13_41_00"].default_beta == 19.0
    assert replace(PF.RECO_V13_41, default_beta=15.0, remove_ringing_artifacts=True) == PF.RecoConfig()


# ---------------------------------------------------------------------------------------------------------------------
# CRVResponse: NaN CrvStep end time (Mu2e/Offline#2073, #2186) and the runconfig pins

def test_nan_step_end_time():
    t0 = np.array([10.0, 20.0, np.nan, 40.0, 50.0])
    t1 = np.array([11.0, np.nan, 31.0, np.inf, np.nan])
    a0, a1, use = PH.step_end_times(t0, t1, replace(PH.ResponseConfig(), nan_end_time="start"))
    np.testing.assert_array_equal(a1, [11.0, 20.0, 31.0, np.inf, 50.0])
    np.testing.assert_array_equal(use, [True, True, False, False, True])
    b0, b1, use = PH.step_end_times(t0, t1, replace(PH.ResponseConfig(), nan_end_time="skip"))
    np.testing.assert_array_equal(use, [True, False, False, False, False])
    assert PH.ResponseConfig().nan_end_time == "start"
    assert PH.NAN_END_TIME_MODELS == {"v13_52_00": "start", "v13_41_00": "skip"}
    with pytest.raises(ValueError):
        PH.step_end_times(t0, t1, replace(PH.ResponseConfig(), nan_end_time="drop"))


@pytest.mark.parametrize("name,model", [("extracted_v04", "v13_52_00"), ("run2_v10", "v13_52_00"),
                                        ("run1a_v01", "v13_41_00"), ("run1b_v01", "v13_41_00"),
                                        ("run2_v09", "v13_41_00"), ("run2_v09_mdc2025bj", "v13_52_00")])
def test_runconfig_model_pins(name, model):
    rc = runconfig.get(name)
    assert rc.offline_model == model
    assert rc.response().nan_end_time == PH.NAN_END_TIME_MODELS[model]
    f = rc.finder()
    assert (f.time_offset, f.ignore_reflected_pulses) == (C.FINDER_MODELS[model].time_offset,
                                                          C.FINDER_MODELS[model].ignore_reflected_pulses)
    assert f.ignore_secondary_pulses == rc.ignore_secondary_pulses == (name == "extracted_v04")
    assert rc.pixel_id() == runconfig.PIXEL_ID_MODELS[model] if name != "run2_v09" else rc.pixel_id() == "lrint"
    from crvfastsim import response_config as RC
    assert RC.model_of(RC.parse(rc.response_preset())) == model
    cc = rc.chain_config()
    if model == runconfig.OFFLINE_MODELS[0]:
        assert cc.waveform is None and cc.pulse_reco is None
    else:
        assert cc.waveform == WF.WAVEFORM_MODELS[model] and cc.pulse_reco == PF.RECO_MODELS[model]
