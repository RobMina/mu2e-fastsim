"""Shape-bucketed waveform synthesis (used on oneAPI) gives the same digis as the fixed-batch path without noise, and
the same digi count and noise statistics with it."""
import numpy as np
import pytest

pytest.importorskip("jax")


def _inputs(n_events=400, seed=4):
    from crvfastsim.reco import repro
    row, t, q, tdc0 = repro._charges(n_events, seed)
    return {"row": row, "time": t, "charge": q}, tdc0


def test_bucketed_equals_batched_noise_off():
    from crvfastsim.reco import cli, waveform, waveform_jax as WJ
    cfg = waveform.WaveformConfig()
    Q, tdc0 = _inputs()
    a = cli._synth_jax_batched(WJ, Q, tdc0, cfg, 500)
    b = cli._synth_jax_bucketed(WJ, Q, tdc0, cfg, budget_gib=0.01)    # small budget: several calls per shape
    assert len(a["adc"]) > 1000
    for k in ("chan", "start", "starttdc", "adc"):
        assert np.array_equal(a[k], b[k]), k
    assert np.max(np.abs(a["volt"] - b["volt"])) < 1e-12


def test_bucketed_noise_statistics():
    from crvfastsim.reco import cli, waveform, waveform_jax as WJ
    cfg = waveform.WaveformConfig()
    Q, tdc0 = _inputs()
    ref = cli._synth_jax_batched(WJ, Q, tdc0, cfg, 500)                              # noise off
    out = {}
    for name, f in (("batched", lambda: cli._synth_jax_batched(WJ, Q, tdc0, cfg, 500, noise=cfg.noise, seed=1)),
                    ("bucketed", lambda: cli._synth_jax_bucketed(WJ, Q, tdc0, cfg, noise=cfg.noise, seed=1,
                                                               budget_gib=0.01))):
        a = f()
        ka = {(c, s): i for i, (c, s) in enumerate(zip(a["chan"], a["starttdc"]))}
        both = [(ka[(c, s)], j) for j, (c, s) in enumerate(zip(ref["chan"], ref["starttdc"])) if (c, s) in ka]
        i, j = np.array(both).T
        out[name] = (len(a["adc"]), np.std(a["volt"][i] - ref["volt"][j]))
    (na, sa), (nb, sb) = out["batched"], out["bucketed"]
    assert abs(na - nb) <= 0.002 * na
    assert abs(sb / sa - 1) < 0.05 and abs(sa / cfg.noise - 1) < 0.1 and abs(sb / cfg.noise - 1) < 0.1


@pytest.mark.slow
def test_bucketed_matches_synthesize_with_label_tdc0():
    """chain.digis on oneAPI: bucketed synthesis with SiPM labels and a callable TDC0 == waveform_jax.synthesize."""
    from crvfastsim.reco import cli, waveform, waveform_jax as WJ
    cfg = waveform.WaveformConfig()
    Q, tdc0 = _inputs(200, 9)
    labels = Q["row"] * 7 + 4096                                   # sparse labels, as event key * 4096 + channel
    lut = lambda lab: tdc0[(lab - 4096) // 7]
    a = WJ.synthesize(labels, Q["time"], Q["charge"], lut, cfg)
    b = cli._synth_jax_bucketed(WJ, {"row": labels, "time": Q["time"], "charge": Q["charge"]}, lut, cfg,
                                budget_gib=0.01)
    for k in ("chan", "start", "starttdc", "adc"):
        assert np.array_equal(a[k], b[k]), k


@pytest.mark.slow
def test_chain_digis_bucketed_default_equals_unbucketed():
    """chain.digis now uses bucketed synthesis on every JAX backend (one padded call ran out of memory on A100s):
    noise off, the default and ChainConfig(unbucketed_synth=True) give the same digis (volt to rounding)."""
    from types import SimpleNamespace
    from crvfastsim import chain
    Q, _ = _inputs(300, 11)
    labels = Q["row"] * 7 + 4096
    QC = {"chan": labels, "time": Q["time"], "charge": Q["charge"]}
    cond = SimpleNamespace()
    orig = chain.tdc0_per_feb
    chain.tdc0_per_feb = lambda lab, cond, rng, width=12.5, key="roc_feb": (np.arange(len(lab)) % 12).astype(np.float64)
    try:
        a = chain.digis(QC, cond, chain.ChainConfig(jax=True, noise=False), np.random.default_rng(1))
        b = chain.digis(QC, cond, chain.ChainConfig(jax=True, noise=False, unbucketed_synth=True), np.random.default_rng(1))
    finally:
        chain.tdc0_per_feb = orig
    assert set(a) == set(b) == {"chan", "start", "tdc0", "starttdc", "volt", "adc"}
    for k in ("chan", "start", "tdc0", "starttdc", "adc"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
    assert np.max(np.abs(np.asarray(a["volt"]) - np.asarray(b["volt"]))) < _volt_tolerance(QC, chain)


def _volt_tolerance(QC, chain):
    """The two paths reduce a sample's charge terms (charge / refCharge) * template over differently padded Q, so in a
    different order. The weights and the template are the same float32 values in both; padded and masked terms are exact
    zeros, so they add no rounding and n counts real charges only. (The template indices are computed by the same
    elementwise float32 arithmetic in both compilations; a flipped index would move a volt by a template step and fail
    the check, not hide in the bound.) float64: 1e-12. float32: a dot product of n float32 pairs, in any order and with
    or without fused multiply-adds, is within gamma(n) * sum |t_i w_i| of its exact value (Higham, Accuracy and
    Stability of Numerical Algorithms, eq. 3.5; gamma(n) = n u / (1 - n u), u = eps / 2), so two orders differ by at
    most 2 gamma(n) * sum |t_i w_i|. A sample's terms come from one cluster, a subset of one channel's charges: n <= the
    channel's charge count and sum |t_i w_i| <= sum(charge / refCharge) * max|template| * (1 + u)^2 (the float32 casts
    of w and t). The bound is the largest over channels."""
    from mu2efastsim import precision as dprec
    if not dprec.SINGLE:
        return 1e-12
    from crvfastsim.reco import waveform
    wcfg = chain._waveform_cfg(chain.ChainConfig(jax=True, noise=False))
    u = np.finfo(np.float32).eps / 2
    chan, inv = np.unique(QC["chan"], return_inverse=True)
    n = np.bincount(inv, minlength=len(chan))
    w = np.bincount(inv, weights=QC["charge"] / wcfg.single_pe_reference_charge, minlength=len(chan))
    gamma = n * u / (1 - n * u)
    return float(np.max(2 * gamma * w)) * float(np.max(np.abs(waveform.template(wcfg)))) * (1 + u) ** 2
