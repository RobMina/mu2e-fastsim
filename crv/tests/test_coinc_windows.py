"""Coincidence combinations enumerated over time windows (coinc_jax.find_dense windows): each combination from its
earliest hit over the hits of its first-stage cluster within the coincidence window, so the same combinations as the
slot modes and bit-identical kernel outputs, with no bound on the hits per (cluster, layer) or the clusters per row."""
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
BOUNDS = ("overflow", "slot_demand", "cluster_demand")      # the slot bounds, not the clusters


def _configs():
    """Uniform cuts; per-sector cuts mixing 3- and 4-layer coincidences and a different slope difference (the
    non-uniform path: per-hit windows, combination sizes 3 and 4 in one type); every sector at 2 layers (size 2)."""
    cuts = dict(C.EXTRACTED_V04)
    for m in ("M1", "M3"):
        cuts[m] = dataclasses.replace(cuts[m], coincidence_layers=3, max_dt=20.0)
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


def _run(TP, arr, rows=slice(None), **kw):
    d = CJ.find_dense(*[jnp.asarray(arr[k][rows]) for k in CJ.DENSE_KEYS], jnp.asarray(TP.tp), jnp.asarray(TP.cu),
                      ld=TP.ld, ns=TP.ns, uniform=TP.uniform, **kw)
    return {k: np.asarray(v) for k, v in d.items()}


def _assert_rows_equal(a, b, rows, what):
    for k in a:
        if k not in BOUNDS:
            np.testing.assert_array_equal(a[k][rows], b[k][rows], err_msg=f"{what}: {k}")


@pytest.mark.pr_params("uniform")   # the per-sector and two-layer cuts run with --runslow
@pytest.mark.parametrize("cfg", _configs(), ids=IDS)
def test_windows_bit_identical_to_side_slots(cfg):
    """Every row both the per-(side, layer) slots and the windows hold gives bit-identical outputs (labels, roots,
    PE, times, slopes, positions, side sums, layers); overflow is the window demand above W; smaller window counts
    (k_tiers) give the same outputs."""
    G = _coinc_geom()
    status = np.zeros(4 * len(G.sector), np.int64)
    status[np.random.default_rng(3).choice(len(status), 30, replace=False)] = 1     # PE compensation path
    P = synth.coinc_events(150, G, seed=21, shower_frac=0.3, shower_mean=25)
    H, K, W = 64, 8, 8
    n_rows = n_kept = 0
    for TP, arr in _rows(P, G, status, cfg, H):
        side = _run(TP, arr, K=K)
        win = _run(TP, arr, windows=W, demand=True)
        np.testing.assert_array_equal(win["overflow"], win["slot_demand"] > W)
        assert (win["cluster_demand"] == 0).all()
        ok = ~side["overflow"] & ~win["overflow"]
        _assert_rows_equal(side, win, ok, "side slots vs windows")
        kt = _run(TP, arr, windows=W, k_tiers=(2, 4))
        np.testing.assert_array_equal(kt["overflow"], win["overflow"])
        _assert_rows_equal(win, kt, ~win["overflow"], "windows with k_tiers")
        n_rows += int(ok.sum())
        n_kept += int((side["label"][ok] >= 0).sum())
    assert n_rows > 100 and n_kept > 500


@pytest.mark.pr_params("uniform")
@pytest.mark.parametrize("cfg", _configs(), ids=IDS)
def test_windows_hold_rows_the_slots_overflow(cfg):
    """Showers: at its demand the window mode holds every row, with the outputs of the slot modes wherever those
    hold too; the rows a small per-cluster K overflows are held by windows and give the outputs of a side K large
    enough for them."""
    G = _coinc_geom()
    status = np.zeros(4 * len(G.sector), np.int64)
    P = synth.coinc_events(120, G, seed=5, shower_frac=0.5, shower_mean=40)
    H = 64
    rows = held = beyond = 0
    for TP, arr in _rows(P, G, status, cfg, H):
        need = int(_run(TP, arr, windows=1, demand=True)["slot_demand"].max())
        win = _run(TP, arr, windows=max(need, 1))
        assert not win["overflow"].any()
        wide = _run(TP, arr, K=12)
        _assert_rows_equal(wide, win, ~wide["overflow"], "side K=12 vs windows at the demand")
        small = _run(TP, arr, K=2, cluster_slots=H)
        over = np.flatnonzero(small["overflow"])
        beyond += len(over)   # rows two slots per (cluster, layer) cannot hold; the windows hold every row
        if len(over):         # against a side K that holds them (at most 16: the 4-layer tensor is [2, K^4] per row)
            need_side = _run(TP, arr, over, K=1, demand=True)["slot_demand"]
            fit = over[need_side <= 16]
            if len(fit):
                ref = _run(TP, arr, fit, K=int(need_side[need_side <= 16].max()))
                assert not ref["overflow"].any()
                sub = {k: v[fit] for k, v in win.items()}
                _assert_rows_equal(ref, sub, slice(None), "windows vs side K at its demand (rows K=2 overflows)")
                held += len(fit)
        rows += len(win["overflow"])
    assert rows > 50 and beyond >= 3 and held >= 1, (rows, beyond, held)


def test_windows_equal_times():
    """Times on a 5 ns grid (many equal times across layers: the anchor's tie-break by index): the windows still
    give the outputs of the side slots."""
    G = _coinc_geom()
    status = np.zeros(4 * len(G.sector), np.int64)
    P = synth.coinc_events(150, G, seed=21, shower_frac=0.3, shower_mean=25)
    P = dict(P, time=np.round(np.asarray(P["time"]) / 5.0) * 5.0)
    rows = ties = 0
    for TP, arr in _rows(P, G, status, C.FinderConfig(), 64):
        side, win = _run(TP, arr, K=8), _run(TP, arr, windows=8)
        ok = ~side["overflow"] & ~win["overflow"]
        _assert_rows_equal(side, win, ok, "side slots vs windows, equal times")
        rows += int(ok.sum())
        v = arr["valid"][ok]
        t = np.where(v, arr["t"][ok], np.nan)
        ties += int(sum(len(r[~np.isnan(r)]) - len(np.unique(r[~np.isnan(r)])) for r in t))
    assert rows > 100 and ties > 100


def test_windows_bound_and_exclusive():
    """A window below the demand overflows the row; windows and cluster_slots are exclusive."""
    G = _coinc_geom()
    status = np.zeros(4 * len(G.sector), np.int64)
    P = synth.coinc_events(120, G, seed=5, shower_frac=0.5, shower_mean=40)
    over = 0
    for TP, arr in _rows(P, G, status, C.FinderConfig(), 64):
        d = _run(TP, arr, windows=2, demand=True)
        np.testing.assert_array_equal(d["overflow"], d["slot_demand"] > 2)
        over += int(d["overflow"].sum())
        with pytest.raises(ValueError, match="exclusive"):
            _run(TP, arr, windows=2, cluster_slots=4)
    assert over > 0
