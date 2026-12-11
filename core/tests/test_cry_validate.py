"""Exposure and target-position summaries use every generated primary and accepted event."""
import json

import numpy as np
import pandas as pd
import pytest

from mu2efastsim.cosmic_cry import CosmicConfig
from mu2efastsim.cry_validate import _summarise


def test_summary_counts_and_target():
    config = CosmicConfig((0, 20, 0), (-10, -10, -10), (10, 10, 10),
                          (-100, -15, -100), (100, 15, 100), "fixture")
    gen = pd.DataFrame({"run": [1, 1, 1], "subrun": [1, 1, 1], "event": [1, 1, 2],
                        "idx": [0, 1, 0], "pdg": [22, 22, 22], "e": [100., 100., 100.],
                        "x": [0., 1., 0.], "y": [15., 15., 15.], "z": [0., 1., 0.],
                        "px": [0., 0., 0.], "py": [-100., -100., -100.], "pz": [0., 0., 0.],
                        "t": [5., 5., 10.]})
    summary = _summarise(gen, 2, config)
    assert summary["metrics"]["accepted_per_s"] == 1
    assert summary["metrics"]["rate_pdg_22"] == 1.5
    assert summary["metrics"]["multiprimary_fraction"] == .5
    assert summary["metrics"]["multimuon_fraction"] == 0
    assert summary["metrics"]["multi_dt_max_ns"] == 0
    assert np.isclose(sum(summary["histograms"]["22:target_y"]["counts_per_event"]), 1.5)

    expected = np.sqrt(2)/1000
    assert summary["metrics"]["multi_pair_world_xz_median_m"] == expected
    assert summary["metrics"]["multi_pair_target_xz_p90_m"] == expected
    assert sum(summary["histograms"]["multi_pair_world_xz"]["counts_per_event"]) == .5


def test_world_edges_follow_the_config():
    from mu2efastsim.cry_receipts import EXTRACTED_V04_GDML_SHA256
    from mu2efastsim.cry_validate import _world_edges
    box = ((-100, -15, -50), (100, 15, 60))
    other = _world_edges(CosmicConfig((0, 20, 0), (-10, -10, -10), (10, 10, 10), *box, "fixture"))
    assert [len(other[a]) for a in "xyz"] == [62, 51, 63]
    assert other["x"][0] == -100 and other["z"][-1] == 60
    ext = _world_edges(CosmicConfig((0, 20, 0), (-10, -10, -10), (10, 10, 10), *box, EXTRACTED_V04_GDML_SHA256))
    assert ext["x"][0] == -155000 and ext["z"][-1] == 180000


def _main_statistics(native, stock, exact_counts=True):
    """The statistics block of cry_validate.compare at main 6bdf5392, verbatim, before it moved to cryjax.compare,
    except the particle count of the >=20 gate: ``exact_counts`` sums each shard's normalised count times its own
    events, rounded to the integer it is (the declared fix); False keeps main's mean x total events, wrong for
    unequal shard sizes and, by float rounding, at exactly 20 particles."""
    keys = sorted(set.intersection(*[set(row["metrics"]) for row in stock + native]))
    metrics = {}
    for key in keys:
        a = np.array([row["metrics"][key] for row in native])
        b = np.array([row["metrics"][key] for row in stock])
        ea = float(a.std(ddof=1)/np.sqrt(len(a))) if len(a) > 1 else None
        eb = float(b.std(ddof=1)/np.sqrt(len(b))) if len(b) > 1 else None
        ratio = float(a.mean()/b.mean()) if b.mean() else None
        er = (float(np.hypot(ea/b.mean(), a.mean()*eb/b.mean()**2))
              if ea is not None and eb is not None and b.mean() else None)
        metrics[key] = {"native": float(a.mean()), "stock": float(b.mean()),
                        "native_se": ea, "stock_se": eb, "ratio": ratio, "ratio_se": er}
    hist = {}
    hkeys = sorted(set.intersection(*[set(row["histograms"]) for row in stock+native]))
    for key in hkeys:
        a = np.array([row["histograms"][key]["counts_per_event"] for row in native])
        b = np.array([row["histograms"][key]["counts_per_event"] for row in stock])
        se = np.sqrt(a.var(axis=0, ddof=1)/len(a) + b.var(axis=0, ddof=1)/len(b)) if len(a)>1 else None
        hist[key] = {"edges": stock[0]["histograms"][key]["edges"],
                     "native": a.mean(axis=0).tolist(), "stock": b.mean(axis=0).tolist(),
                     "difference_se": se.tolist() if se is not None else None}
    spectra = {}
    if len(native) > 1:
        from scipy.stats import t as student_t
        tested = []
        for key in hkeys:
            a = np.array([row["histograms"][key]["counts_per_event"] for row in native])
            b = np.array([row["histograms"][key]["counts_per_event"] for row in stock])
            va, vb = a.var(axis=0, ddof=1)/len(a), b.var(axis=0, ddof=1)/len(b)
            if exact_counts:
                na = np.rint(np.sum([np.asarray(x["histograms"][key]["counts_per_event"], dtype=float)*x["events"]
                                     for x in native], axis=0))
                nb = np.rint(np.sum([np.asarray(x["histograms"][key]["counts_per_event"], dtype=float)*x["events"]
                                     for x in stock], axis=0))
            else:
                na, nb = a.mean(axis=0)*sum(x["events"] for x in native), b.mean(axis=0)*sum(x["events"] for x in stock)
            populated = (na >= 20) & (nb >= 20) & ((va+vb) > 0)
            diff = a.mean(axis=0)-b.mean(axis=0)
            stat = np.abs(diff[populated])/np.sqrt((va+vb)[populated])
            dof = ((va+vb)[populated]**2
                   / (va[populated]**2/(len(a)-1) + vb[populated]**2/(len(b)-1)))
            pvalue = 2*student_t.sf(stat, dof)
            tested.extend(pvalue.tolist())
            hist[key]["tested_bins"] = np.flatnonzero(populated).tolist()
            hist[key]["welch_pvalues"] = pvalue.tolist()
            spectra[key] = {"tested_bins": len(stat), "max_abs_t": float(stat.max()) if len(stat) else None,
                            "min_unadjusted_p": float(pvalue.min()) if len(stat) else None,
                            "per_event_L1_difference": float(np.abs(diff).sum())}
        family = len(tested)
        for key in spectra:
            pv = hist[key]["welch_pvalues"]
            spectra[key]["bonferroni_min_p"] = min(1.0, min(pv)*family) if pv else None
        spectra["family_summary"] = {"tested_bins": family, "minimum_bonferroni_p": min(1.0,min(tested)*family) if tested else None,
                                      "method": "Welch t across independent shards; bins require >=20 particles per arm; Bonferroni across all tested bins; descriptive, no predeclared admission band"}
    return metrics, hist, spectra


def _shards(seed, k, shift=0.0, events=None):
    """Shard summaries in _summarise's layout: unequal event counts, sparse bins near the 20-particle threshold,
    an empty bin and a constant bin (zero spread)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        n = events or int(rng.integers(300, 900))
        hist = {}
        for name, lam in (("13:ke", np.r_[np.linspace(.5, 3, 20), [0.0, 0.004, 0.006]]),
                          ("22:t", np.linspace(.01, .2, 12)), ("multiplicity", np.array([.9, .08, .02]))):
            counts = rng.poisson(lam * (1 + shift) * n).astype(float)
            counts[-1:] = 0 if name == "22:t" else counts[-1:]
            hist[name] = {"edges": list(range(len(lam))), "counts_per_event": (counts / n).tolist()}
        hist["const"] = {"edges": [0, 1], "counts_per_event": [1.0, 0.5]}
        out.append({"events": n, "metrics": {"accepted_per_s": float(rng.normal(10, .3)), "rate_pdg_13":
                    float(rng.normal(7 * (1 + shift), .2)), "zero": 0.0}, "histograms": hist})
    return out


@pytest.mark.parametrize("k_native,k_stock,shift", [(3, 4, 0.0), (5, 2, 0.05), (2, 2, 0.0), (1, 3, 0.0), (1, 1, 0.0),
                                                     (6, 6, 0.2)])
def test_statistics_identical_to_main(k_native, k_stock, shift):
    """cryjax.compare gives this report's statistics byte for byte (same JSON text) as the code it replaced, with the
    declared count fix."""
    import json
    from mu2efastsim.cry_validate import _statistics
    native, stock = _shards(1, k_native, shift), _shards(2, k_stock)
    assert json.dumps(_statistics(native, stock)) == json.dumps(_main_statistics(native, stock))


def test_one_stock_shard_has_no_spectrum_tests():
    """Declared difference (a): several generated shards against ONE stock shard. Main ran the Welch block anyway, with
    NaN stock spread (every bin untested, NaN difference errors); now the same report with the errors None."""
    from mu2efastsim.cry_validate import _statistics
    native, stock = _shards(1, 3), _shards(2, 1)
    metrics, hist, spectra = _statistics(native, stock)
    old = _main_statistics(native, stock)
    assert json.dumps(metrics) == json.dumps(old[0]) and json.dumps(spectra) == json.dumps(old[2])
    assert all(old[2][k]["tested_bins"] == 0 for k in old[2] if k != "family_summary")
    for key, h in hist.items():
        assert h["difference_se"] is None and all(np.isnan(old[1][key]["difference_se"]))
        assert json.dumps({**h, "difference_se": 0}) == json.dumps({**old[1][key], "difference_se": 0})


def test_unequal_shards_count_each_at_its_own_size():
    """The declared count fix: 15 particles in a 10-event shard and none in a 1000-event one are 15 particles (below
    the gate), where main's mean x total events made them 757 and tested the bin."""
    from mu2efastsim.cry_validate import _statistics

    def shard(events, per_event):
        return {"events": events, "metrics": {"m": per_event + 1.0},
                "histograms": {"h": {"edges": [0, 1], "counts_per_event": [per_event]}}}
    native = [shard(10, 1.5), shard(1000, 0.0)]
    stock = [shard(500, 0.5), shard(500, 0.6), shard(500, 0.4)]
    metrics, hist, spectra = _statistics(native, stock)
    assert spectra["h"]["tested_bins"] == 0 and hist["h"]["tested_bins"] == []
    assert _main_statistics(native, stock, exact_counts=False)[2]["h"]["tested_bins"] == 1
    assert json.dumps((metrics, hist, spectra)) == json.dumps(_main_statistics(native, stock))



def test_equal_shards_match_main_up_to_threshold_rounding():
    """Equal shard sizes against main as it is (mean x total events): identical, except a bin whose count is exactly
    20 particles, which main's float product can put just below the gate (declared difference (b))."""
    from mu2efastsim.cry_validate import _statistics
    for seed, (kn, ks) in enumerate(((2, 2), (4, 3), (6, 5))):
        native, stock = _shards(10 + seed, kn, events=500), _shards(20 + seed, ks, events=500)
        new, old = _statistics(native, stock), _main_statistics(native, stock, exact_counts=False)
        moved = {(k, b) for k in new[1] for b in set(new[1][k]["tested_bins"]) ^ set(old[1][k]["tested_bins"])}
        for key, b in moved:
            counts = [sum(r["histograms"][key]["counts_per_event"][b]*r["events"] for r in arm)
                      for arm in (native, stock)]
            assert any(abs(c - 20) < 1e-6 for c in counts) and all(round(c) >= 20 for c in counts)
        if not moved:
            assert json.dumps(new) == json.dumps(old)
