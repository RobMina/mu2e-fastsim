"""Coincidence combinations slotted per first-stage cluster (coinc_jax.find_dense cluster_slots, CLUSTER_TIERS): the
same combinations as the per-(side, layer) slots, so bit-identical kernel outputs, with far fewer slots on busy rows."""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
jax = pytest.importorskip("jax")
import jax.numpy as jnp                                     # noqa: E402
from crvfastsim.reco import coinc as C                      # noqa: E402
from crvfastsim.reco import coinc_jax as CJ                 # noqa: E402
from crvfastsim.reco import synth                           # noqa: E402
from crvfastsim.reco.cli import _coinc_geom                 # noqa: E402

COLS = ("ev", "idx", "bar", "sipm", "time", "pe", "seq")


def _configs():
    """Uniform cuts; per-sector cuts mixing 3- and 4-layer coincidences and a different slope difference (the
    non-uniform path, combination sizes 3 and 4 in one type); and every sector at 2 layers (size 2)."""
    cuts = dict(C.EXTRACTED_V04)
    for m in ("M1", "M3"):
        cuts[m] = dataclasses.replace(cuts[m], coincidence_layers=3)
    cuts["M2"] = dataclasses.replace(cuts["M2"], max_slope_diff=1.0)
    two = {k: dataclasses.replace(v, coincidence_layers=2) for k, v in C.EXTRACTED_V04.items()}
    return (C.FinderConfig(), C.FinderConfig(cuts=cuts), C.FinderConfig(cuts=two))


IDS = ("uniform", "per_sector", "two_layer")


def _rows(P, G, status, cfg, H):
    """Packed [G, H] rows of every sector type (pack(), as the host path feeds find_dense)."""
    tables, params = CJ.hit_tables(G, status, cfg), CJ.type_params(G, cfg)
    cols = [P[k] for k in COLS]
    for tt, TP in sorted(params.items()):
        arr, _, _ = CJ.pack(*cols, G, tables, tt, H, cfg)
        if len(arr["valid"]):
            yield TP, arr


def _run(TP, arr, **kw):
    d = CJ.find_dense(*[jnp.asarray(arr[k]) for k in CJ.DENSE_KEYS], jnp.asarray(TP.tp), jnp.asarray(TP.cu),
                      ld=TP.ld, ns=TP.ns, uniform=TP.uniform, **kw)
    return {k: np.asarray(v) for k, v in d.items()}


def _assert_rows_equal(a, b, rows, what):
    for k in a:
        if k in ("overflow", "slot_demand", "cluster_demand"):   # the slot bounds, not the clusters
            continue
        np.testing.assert_array_equal(a[k][rows], b[k][rows], err_msg=f"{what}: {k}")


@pytest.mark.pr_params("uniform")   # the per-sector and two-layer cuts (~120 s cold) run with --runslow
@pytest.mark.parametrize("cfg", _configs(), ids=IDS)
def test_cluster_slots_bit_identical_to_side_slots(cfg):
    """Same K, C = H (never binding): every row the per-(side, layer) slots hold gives bit-identical outputs (labels,
    roots, PE, times, slopes, positions, side sums, layers), and the cluster slots hold it too; with combination
    slot-count tiers (k_tiers) as well."""
    G = _coinc_geom()
    status = np.zeros(4 * len(G.sector), np.int64)
    status[np.random.default_rng(3).choice(len(status), 30, replace=False)] = 1     # PE compensation path
    P = synth.coinc_events(150, G, seed=21, shower_frac=0.3, shower_mean=25)
    H, K = 64, 8
    n_rows = n_kept = 0
    for TP, arr in _rows(P, G, status, cfg, H):
        side = _run(TP, arr, K=K)
        clus = _run(TP, arr, K=K, cluster_slots=H)
        ok = ~side["overflow"]
        assert not clus["overflow"][ok].any()
        _assert_rows_equal(side, clus, ok, "side vs cluster slots")
        kt = _run(TP, arr, K=K, cluster_slots=H, k_tiers=(2, 4))
        np.testing.assert_array_equal(kt["overflow"], clus["overflow"])
        _assert_rows_equal(clus, kt, ~clus["overflow"], "cluster slots with k_tiers")
        n_rows += int(ok.sum())
        n_kept += int((side["label"][ok] >= 0).sum())
    assert n_rows > 100 and n_kept > 500


@pytest.mark.pr_params("uniform")   # the per-sector and two-layer cuts (~120 s cold) run with --runslow
@pytest.mark.parametrize("cfg", _configs(), ids=IDS)
def test_busy_rows_need_few_cluster_slots(cfg):
    """Showers: rows that need many per-(side, layer) slots fit a small per-cluster K, with the outputs of the large
    side K (bit-identical); the bound C on multi-layer clusters per row overflows rows with more (a track alone makes
    one per readout side, so C=1 overflows most rows), and where it holds the outputs are those of an unbounded C."""
    G = _coinc_geom()
    status = np.zeros(4 * len(G.sector), np.int64)
    P = synth.coinc_events(120, G, seed=5, shower_frac=0.5, shower_mean=40)
    H = 64
    small = big = bound = 0
    for TP, arr in _rows(P, G, status, cfg, H):
        wide = _run(TP, arr, K=12)
        narrow = _run(TP, arr, K=4)
        clus = _run(TP, arr, K=4, cluster_slots=H)
        ok = ~wide["overflow"] & ~clus["overflow"]
        _assert_rows_equal(wide, clus, ok, "side K=12 vs cluster K=4")
        small += int((narrow["overflow"] & ok).sum())   # rows the side slots need more than 4 for
        big += int(ok.sum())
        one, many = _run(TP, arr, K=4, cluster_slots=1), _run(TP, arr, K=4, cluster_slots=8)
        assert (one["overflow"] >= many["overflow"]).all() and (many["overflow"] >= clus["overflow"]).all()
        _assert_rows_equal(clus, one, ~one["overflow"], "C=1 where it holds")
        _assert_rows_equal(clus, many, ~many["overflow"], "C=8 where it holds")
        bound += int((one["overflow"] & ~clus["overflow"]).sum())   # rows with two or more multi-layer clusters
    assert small >= 3 and big > 50 and bound > 10


def test_demand_gives_the_overflow():
    """slot_demand and cluster_demand are the bounds a row needs: overflow is slot_demand > K (per (side, layer)), or
    also cluster_demand > cluster_slots (per first-stage cluster); at the demand itself the row fits."""
    G = _coinc_geom()
    status = np.zeros(4 * len(G.sector), np.int64)
    P = synth.coinc_events(120, G, seed=5, shower_frac=0.5, shower_mean=40)
    H, rows, over = 64, 0, 0
    for TP, arr in _rows(P, G, status, C.FinderConfig(), H):
        side = _run(TP, arr, K=4, demand=True)
        np.testing.assert_array_equal(side["overflow"], side["slot_demand"] > 4)
        assert (side["cluster_demand"] == 0).all()
        clus = _run(TP, arr, K=4, cluster_slots=2, demand=True)
        np.testing.assert_array_equal(clus["overflow"], (clus["slot_demand"] > 4) | (clus["cluster_demand"] > 2))
        free = _run(TP, arr, K=4, cluster_slots=H, demand=True)
        np.testing.assert_array_equal(free["slot_demand"], clus["slot_demand"])
        np.testing.assert_array_equal(free["cluster_demand"], clus["cluster_demand"])
        rows += len(side["overflow"])
        over += int(side["overflow"].sum() + clus["overflow"].sum())
    assert rows > 50 and over > 5


def test_find_with_cluster_tiers_matches_numpy(monkeypatch):
    """find() with a cluster tier before the side tier of the same H (the production layout): the clusters of
    coinc.py; the groups left to coinc.py are a subset of those of the side tiers alone (every row the side tiers hold
    stays on the device); the host pack (device_pack=False) gives the same outputs."""
    G = _coinc_geom()
    P = synth.coinc_events(300, G, seed=7, shower_frac=0.2, shower_mean=40)
    status = np.zeros(4 * len(G.sector), np.int64)
    status[np.random.default_rng(1).choice(len(status), 40, replace=False)] = 1
    cols = [P[k] for k in COLS]
    side_tiers = ((8, 4, 256), (16, 6, 128), (32, 8, 64))
    new_tiers = ((8, 4, 256), (16, 3, 128), (16, 6, 128), (32, 4, 64), (32, 8, 64))
    monkeypatch.setattr(CJ, "CLUSTER_TIERS", {})
    side = CJ.find(*cols, G, status, tiers=side_tiers)
    monkeypatch.setattr(CJ, "CLUSTER_TIERS", {(16, 3): 8, (32, 4): 16})
    timers = {}
    clus = CJ.find(*cols, G, status, tiers=new_tiers, timers=timers)
    host = CJ.find(*cols, G, status, tiers=new_tiers, device_pack=False)
    ref = set()
    ev = P["ev"]
    for e in np.unique(ev):
        a, b = np.searchsorted(ev, e), np.searchsorted(ev, e, side="right")
        p = {k: P[k][a:b] for k in COLS[1:]}
        ref |= {(int(e), r["sectortype"], tuple(sorted(r["pulses"]))) for r in C.find_event(p, G, status)}
    assert len(ref) > 100
    assert CJ.cluster_keys(side) == ref
    assert CJ.cluster_keys(clus) == ref
    pairs = lambda o: {tuple(p) for p in np.asarray(o["fallback_pairs"]).reshape(-1, 2).tolist()}
    assert pairs(clus) <= pairs(side)
    # rows dispatched to H 16/32 start in the cluster tier; every row a cluster tier overflows is counted again as
    # promoted into the side tier of its H, so more dispatches than promotions means a cluster tier held rows
    g = timers.get("groups_H16", 0) + timers.get("groups_H32", 0)
    assert g > timers.get("promoted_H16", 0) + timers.get("promoted_H32", 0) and g > 0
    assert set(host) == set(clus)
    for k in clus:
        np.testing.assert_array_equal(np.asarray(host[k]), np.asarray(clus[k]), err_msg=k)


def test_default_tiers_slot_large_rows_per_cluster():
    """The production tiers: per-cluster slots at H = 512, 1024 and 2048 (new), each before the per-(side, layer)
    tier of the same H and batch, with C and K within the 4-layer cap."""
    tiers = list(CJ.TIERS)
    assert tiers == sorted(tiers, key=lambda t: t[0]) and tiers[-1][0] == 2048
    for (H, K), Cn in CJ.CLUSTER_TIERS.items():
        i = tiers.index(next(t for t in tiers if t[:2] == (H, K)))
        assert 0 < Cn <= H and 0 < K <= CJ.K_MAX_4LAYER
        if H < 2048:
            assert tiers[i + 1][0] == H and tiers[i + 1][2] == tiers[i][2] and (H, tiers[i + 1][1]) not in CJ.CLUSTER_TIERS
    assert CJ._slots(1024, 16) == dict(K=16, cluster_slots=128) and CJ._slots(1024, 32) == dict(K=32)
    assert CJ._slots(64, 12) == dict(K=12)
