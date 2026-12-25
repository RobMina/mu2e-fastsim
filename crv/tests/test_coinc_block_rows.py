"""Hit-capped rows of exact link-blocks (coinc_jax.block_rows, find_dense seg): the device split equals the host
finder's split_blocks, next_fit packs units as a sequential next-fit, and busy events split into blocks and packed
several blocks per row (of one event or of several, a block never cut across rows) give the host finder's clusters
(coinc_jax.find: split groups, tiers, NumPy fallback), in each device float. A block wider than the widest row is
reported (largest) and its hits past the row are not held."""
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
from mu2efastsim import precision as dprec                  # noqa: E402

COLS = ("ev", "idx", "bar", "sipm", "time", "pe", "seq")
PROPS = ("pe", "start", "end", "slope", "avgtime")
_block_rows = jax.jit(CJ.block_rows, static_argnames=("widths", "rows", "max_iter"))


def _next_fit_loop(size, cap):
    """Sequential next-fit of the non-zero units: (row, slot) per unit (None for zero units) and the rows used."""
    row, slot, r, fill = [], [], -1, 0
    for s in size:
        if s == 0:
            row.append(None), slot.append(None)
            continue
        if r < 0 or fill + s > cap:
            r, fill = r + 1, 0
        row.append(r), slot.append(fill)
        fill += s
    return row, slot, r + 1


def test_next_fit_matches_a_sequential_loop():
    """next_fit's rows, first slots and row count equal a sequential next-fit, with empty units (also leading ones),
    units wider than the row (alone in a row), more rows needed than given (those units land at row >= rows, the
    count stays exact) and no unit at all."""
    rng = np.random.default_rng(4)
    fit = jax.jit(CJ.next_fit, static_argnames=("cap", "rows"))
    cases = [rng.integers(0, 9, 200) * (rng.random(200) < 0.7), np.r_[0, 0, 3, 12, 0, 5, 4, 9, 1, 0],
             np.r_[12, 0, 0, 12, 0, 3, 11, 0], rng.integers(0, 12, 300) * (rng.random(300) < 0.3),
             np.zeros(16, np.int64), np.r_[8, 8, 8], rng.integers(1, 4, 64)]
    for size in cases:
        size = np.asarray(size, np.int64)
        ref_row, ref_slot, ref_need = _next_fit_loop(size, 8)
        for rows in (ref_need + 2, max(ref_need // 2, 1)):
            row, slot, need = (np.asarray(v) for v in fit(jnp.asarray(size), cap=8, rows=rows))
            assert int(need) == ref_need
            for i, (r, s) in enumerate(zip(ref_row, ref_slot)):
                if r is None:
                    continue
                assert row[i] == min(r, rows), (size, rows, i)
                if r < rows:
                    assert slot[i] == s, (size, rows, i)


def _busy_events(n_events=240, merge=16, seed=11):
    """coinc_events' events merged `merge` at a time (several tracks and showers per event, in collection order;
    little noise, so that the time and x gaps cut the events into many blocks)."""
    G = _coinc_geom()
    P = synth.coinc_events(n_events, G, seed=seed, noise_mean=2.0, shower_frac=0.3, shower_mean=30.0)
    P = {k: np.asarray(P[k]) for k in COLS}
    ev = P["ev"] // merge
    o = np.argsort(ev, kind="stable")
    P = {k: v[o] for k, v in P.items()}
    P["ev"] = ev[o]
    P["idx"] = np.arange(len(o)) - np.searchsorted(P["ev"], P["ev"])
    return G, P


def _same_partition(a, b):
    pairs = np.unique(np.stack([a, b], 1), axis=0)
    return len(pairs) == len(np.unique(a)) == len(np.unique(b))


def _host_clusters(out):
    """{(event, type, member idx): (pe, start, end, slope, avgtime, poscalc)} of a coinc_jax.find output."""
    o = np.lexsort((out["mem_idx"], out["mem_cl"]))
    cl, ix = out["mem_cl"][o].astype(np.int64), out["mem_idx"][o].astype(np.int64)
    cut = np.flatnonzero(np.diff(cl)) + 1
    res = {}
    for c, m in zip(cl[np.r_[0, cut]] if len(cl) else [], np.split(ix, cut)):
        key = (int(out["cl_event"][c]), int(out["cl_type"][c]), tuple(m.tolist()))
        res[key] = tuple(float(out[f"cl_{p}"][c]) for p in PROPS) + (bool(out["cl_poscalc"][c]),)
    return res


def _rows(P, s, br, k, H, G, tables, n_rows):
    """The find_dense inputs of tier k's rows from block_rows' placement of the hits s (centred per block on its first
    hit in reduced precision, as device_crv), the segment of each slot, each slot's event and its centring time."""
    here = np.flatnonzero(br["tier"] == k)
    g, r = br["row"][here], br["col"][here]
    sel = s[here]
    bar, sipm = P["bar"][sel], P["sipm"][sel]
    ch = bar * 4 + sipm
    t = P["time"][sel] + tables["tcorr"][ch]
    x, y = G.x[bar], G.y[bar]
    at = np.full(len(s), -1)
    at[here] = np.arange(len(here))
    ref = at[br["first"][here]]                                  # each hit's block's first hit, among `here`

    def dense(v, fill=0, dt=np.float64):
        a = np.full((n_rows, H) + np.shape(v)[1:], fill, dt)
        a[g, r] = v
        return a
    cen = dprec.SINGLE
    arr = dict(valid=dense(np.ones(len(sel), bool), False, bool), idx=dense(P["idx"][sel], -1, np.int64),
               side=dense(sipm % 2, 0, np.int64), bar=dense(bar, -1, np.int64), sipm=dense(sipm, -1, np.int64),
               first=dense(P["seq"][sel] == 0, False, bool), layer=dense(G.layer[bar], 0, np.int64),
               counter=dense(G.counter_in_type[bar], 0, np.int64),
               x=dense(x - x[ref] if cen else x), y=dense(y - y[ref] if cen else y),
               t=dense(t - t[ref] if cen else t), pe=dense(P["pe"][sel] * tables["pefac"][ch]), pos=dense(G.pos[bar]),
               cut=dense(tables["cuts"][ch]))
    return arr, dense(br["block"][here], -1, np.int64), dense(P["ev"][sel], -1, np.int64), dense(t[ref] if cen else 0 * t)


def check_block_rows(widths=(16, 32, 64)):
    """The comparison of the module docstring (run in a fresh process per device float by the test). Returns the
    structure counts it checked."""
    G, P = _busy_events()
    cfg = C.FinderConfig()
    status = np.zeros(4 * len(G.sector), np.int64)
    # small host tiers (the default ones pad every call to thousands of rows); wider groups take the NumPy fallback
    host = _host_clusters(CJ.find(*[P[k] for k in COLS], G, status, cfg,
                                  tiers=((16, 6, 256), (64, 12, 32), (128, 16, 8))))
    tables, params = CJ.hit_tables(G, status, cfg), CJ.type_params(G, cfg)
    n_ev = int(P["ev"].max()) + 1
    got, seen = {}, dict(wide_events=0, shared_rows=0, moved=0, over_hits=0, rows=0)
    for tt, TP in sorted(params.items()):
        ch = P["bar"] * 4 + P["sipm"]
        s = np.flatnonzero((tables["stype"][ch] == tt) & ((P["seq"] == 0) | (not cfg.ignore_secondary_pulses)))
        if not len(s):
            continue
        t, x = P["time"][s] + tables["tcorr"][ch[s]], G.x[P["bar"][s]]
        t_link, x_link = CJ.split_scales(G, TP, tables, tt)
        place = lambda w, r: {k: np.asarray(v) for k, v in jax.device_get(  # noqa: E731
            _block_rows(P["ev"][s], np.ones(len(s), bool), t, x, n_ev, t_link, x_link, widths=w, rows=r)).items()}
        # rows too narrow for the largest blocks: reported, and their hits past the widest row not held
        narrow = place(widths[:2], (len(s), len(s)))
        assert _same_partition(narrow["block"], CJ.split_blocks(P["ev"][s], t, x, t_link, x_link))
        size = np.bincount(narrow["block"])
        assert int(narrow["largest"]) == size.max()
        cut_off = int(np.maximum(size - widths[1], 0).sum())
        assert int((narrow["col"] >= widths[1]).sum()) == cut_off
        seen["over_hits"] += cut_off
        # widths that hold every block, and exactly the rows the blocks need
        wide = widths if size.max() <= widths[-1] else widths[:-1] + (int(size.max()),)
        need = place(wide, (len(s),) * len(wide))["need"]
        br = place(wide, tuple(int(max(n, 1)) for n in need))
        assert (br["tier"] >= 0).all() and all((br["row"][br["tier"] == k] < max(n, 1)).all()
                                               for k, n in enumerate(br["need"]))
        seen["wide_events"] += int((np.bincount(P["ev"][s]) > wide[-1]).sum())
        for k, H in enumerate(wide):
            n_rows = int(max(br["need"][k], 1))
            if not (br["tier"] == k).any():
                continue
            arr, seg, ev, tref = _rows(P, s, br, k, H, G, tables, n_rows)
            seen["rows"] += n_rows
            seen["shared_rows"] += sum(len(set(e[e >= 0])) > 1 for e in ev)
            fill = arr["valid"].sum(1)
            nxt = np.array([np.sum(seg[r + 1] == seg[r + 1, 0]) for r in range(n_rows - 1)])
            seen["moved"] += int(np.sum(fill[:-1] + nxt > H))           # the next block did not fit the room left
            run = lambda **kw: {q: np.asarray(v) for q, v in CJ.find_dense(  # noqa: E731
                *[jnp.asarray(arr[q]) for q in CJ.DENSE_KEYS], jnp.asarray(TP.tp), jnp.asarray(TP.cu), ld=TP.ld,
                ns=TP.ns, uniform=TP.uniform, seg=jnp.asarray(seg), **kw).items()}
            W = max(int(run(windows=1, demand=True)["slot_demand"].max()), 1)
            d = run(windows=W)
            assert not d["overflow"].any()
            for gi, ri in zip(*np.nonzero(d["root"])):
                members = (d["label"][gi] == ri)
                key = (int(ev[gi, ri]), int(tt), tuple(sorted(arr["idx"][gi][members].tolist())))
                assert key not in got
                got[key] = tuple(float(d[p][gi, ri]) + (float(tref[gi, ri]) if p in ("start", "end", "avgtime")
                                                         else 0.0) for p in PROPS) + (bool(d["poscalc"][gi, ri]),)
    assert set(got) == set(host), (len(set(got) - set(host)), len(set(host) - set(got)))
    # float32: the slope is a least-squares fit over the members (a difference of sums), centred per block here and
    # per host group there; its rounding reaches ~1e-4 relative (a few hundred float32 ulps). Times, PE to 1e-5.
    stol = 1e-4 if dprec.SINGLE else 1e-5
    tol = np.array([stol if p == "slope" else 1e-5 for p in PROPS])
    for key, ref in host.items():
        g, r = np.asarray(got[key][:-1]), np.asarray(ref[:-1])
        assert np.all(np.abs(g - r) <= tol * (1 + np.abs(r))), (key, g, r)
        assert got[key][-1] == ref[-1], key
    seen["clusters"] = len(host)
    return seen


_SCRIPT = """
import json, sys
sys.path.insert(0, sys.argv[1])
import test_coinc_block_rows as T
from mu2efastsim import precision as dprec
print(json.dumps(dict(float=dprec.FLOAT.name, **T.check_block_rows())))
"""


@pytest.mark.parametrize("device_float", ["float64", "float32"])
def test_block_rows_give_the_host_finder_clusters(device_float):
    """Busy events (several hundred hits of a sector type, wider than any row) split into blocks and packed into rows
    of 16, 32 and 64 hits give the host finder's clusters: the same members, sector types and events, PE, times and
    slopes to 1e-5 (float32: 1e-4), poscalc; rows hold blocks of several events, blocks that would cross a row's end start the next
    row, and in rows of 16 and 32 hits the wider blocks are reported and not held past the row. Each device float in a
    fresh process (MU2EFS_DEVICE_FLOAT), find_dense and the host finder in that float, centred per block in float32."""
    import json
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "HEPSIMKERNELS_ENV_PREFIX"}
    env["MU2EFS_DEVICE_FLOAT"] = device_float
    root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(q for q in (root, os.environ.get("PYTHONPATH", "")) if q)
    r = subprocess.run([sys.executable, "-c", _SCRIPT, str(Path(__file__).resolve().parent)], capture_output=True,
                       text=True, timeout=900, env=env)
    assert r.returncode == 0, r.stderr[-4000:]
    seen = json.loads(r.stdout.strip().splitlines()[-1])
    assert seen.pop("float") == device_float
    assert seen["clusters"] > 20 and seen["wide_events"] > 0 and seen["shared_rows"] > 0, seen
    assert seen["moved"] > 0 and seen["over_hits"] > 0, seen
