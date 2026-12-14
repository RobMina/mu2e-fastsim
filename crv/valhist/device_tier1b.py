"""Strict-v3 fixed-uniform replay and independent-stream device sampling audit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from crvfastsim import geometry, tables, tier1b as T, tier1b_assets
from crvfastsim.tier1b_jax import DeviceRandom, DeviceTier1b, ReplayRandom
from hepsimkernels.device.rng import RecordRandom  # noqa: F401  (NumPy stream with recorded draws)
from mu2efastsim import precision as dprec
from . import deck_rule as R, descendant_audit as A, descendant_topology as D, device_tier1b_moments as M, placement_closure as P, stephist as H, steplayers as S


U32 = 2.0 ** -24   # float32 unit roundoff
# float32 device placement (MU2EFS_DEVICE_FLOAT=float32): rounding bound of each published float column of the
# device sampler, in units of u. R is the largest position norm of the frame and of the fast crossings. A placed
# point is a fast crossing's entry (|entry| <= R) plus a library offset v rotated onto it (|v| = |point - entry|,
# taken as the largest over the event's fast crossings). Positions: the float32 entry and the bar-box clips (u R +
# 2u R), the offset, the rotation's products and sums (_rotate, 8u |v|), its unit-vector inputs (library u, fast
# _unit 4u) and the add (u |v| + 8u |v| + 5u |v|): 3u R + 14u |v|. Rows placed along the fast chord (same-bar
# descendants) also turn with the chord direction exit - entry of the fast crossing, both float32 positions of size
# R on a chord of length L: 2 sqrt(3) u (2R + L) / L + 3u (difference, norm, division), moving the point by three
# times that times |v| and the momentum by three times that times |p|. Momenta: 14u |p| plus the chord term. Times:
# The published frame does not carry the library's same-bar flag: a row in the bar of one of its event's fast
# crossings takes R (largest entry/exit norm) and L (shortest chord) of those crossings, any other row those of all the
# event's crossings with the frame's R. t0 = parent t0 + library dt0, two float32 inputs and one add on operands up to twice the frame's largest |time| T:
# 5u T. p1, len, edep: the library value cast to float32, u of the value.
F32_ULPS = {"entry": 3, "offset": 14, "mom": 14, "chord": 3, "time": 5, "cast": 1}
_POS = (("x0", "y0", "z0"), ("x1", "y1", "z1"))
_MOM = ("px0", "py0", "pz0")


def _f32_bound(a, fx):
    """Per-cell float32 bound [rows] of every float column of a published frame (host reference `a`, the fast
    crossings `fx` of the replay)."""
    u, k = U32, F32_ULPS
    pts = [a[list(g)].to_numpy() for g in _POS if all(c in a for c in g)]
    ent, ext = fx[["x0", "y0", "z0"]].to_numpy(), fx[["x1", "y1", "z1"]].to_numpy()
    R = max([float(np.linalg.norm(q, axis=1).max(initial=0)) for q in pts + [ent, ext]])
    groups = {}                                      # event key -> its fast crossings
    for i, ev in enumerate(zip(*[fx[c].to_numpy().astype(np.int64) for c in T.KEY])):
        groups.setdefault(ev, []).append(i)
    chord = np.linalg.norm(ext - ent, axis=1)
    reach = np.maximum(np.linalg.norm(ent, axis=1), np.linalg.norm(ext, axis=1))
    fbar = fx["bar"].to_numpy() if "bar" in fx else None
    abar = a["bar"].to_numpy() if "bar" in a and fbar is not None else None
    v = np.zeros(len(a))
    L = np.full(len(a), np.inf)
    Rc = np.full(len(a), R)
    ka = [a[c].to_numpy().astype(np.int64) for c in T.KEY]
    for idx, row in enumerate(zip(*ka)):
        ix = groups.get(row, [])
        if len(ix):
            e = ent[ix]
            v[idx] = max((float(np.linalg.norm(q[idx] - e, axis=1).max()) for q in pts), default=0.)
            own = [i for i in ix if fbar[i] == abar[idx]] if abar is not None else []
            L[idx] = float(chord[own or ix].min())
            if own:
                Rc[idx] = float(reach[own].max())
    with np.errstate(divide="ignore", invalid="ignore"):
        turn = np.where(np.isfinite(L) & (L > 0), 2 * np.sqrt(3.) * u * (2 * Rc + L) / L + 3 * u, 0.)
    out = {}
    pos = (k["entry"] * u * R + k["offset"] * u * v + k["chord"] * turn * v)
    out.update({c: pos for g in _POS for c in g if c in a})
    if all(c in a for c in _MOM):
        norm = np.linalg.norm(a[list(_MOM)].to_numpy(), axis=1)
        out.update({c: k["mom"] * u * norm + k["chord"] * turn * norm for c in _MOM})
    times = [c for c in ("t0", "t1") if c in a]
    tmax = max((float(np.abs(a[c].to_numpy()).max(initial=0)) for c in times), default=0.)
    out.update({c: np.full(len(a), k["time"] * u * tmax) for c in times})
    out.update({c: k["cast"] * u * np.abs(a[c].to_numpy()) for c in ("p1", "len", "edep") if c in a})
    return out


def compare_frames(a, b, fx=None):
    """Host frame a against device frame b of a fixed-uniform replay. float64 device: rtol 2e-12, atol 2e-9. float32
    device (fx, the replay's fast crossings, required): the same rows, columns, dtypes and integer values, and every
    float cell within the rounding bound of its column (F32_ULPS); a float column without a declared bound is held
    to the float64 tolerance."""
    if not dprec.SINGLE:
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=2e-12, atol=2e-9)
    else:
        if fx is None:
            raise ValueError("compare_frames in float32 needs the fast crossings (fx) for its rounding bounds")
        floats = [c for c in a if a[c].dtype.kind == "f"]
        pd.testing.assert_frame_equal(a.drop(columns=floats), b.drop(columns=[c for c in floats if c in b]))
        assert list(a) == list(b), (list(a), list(b))
        bound = _f32_bound(a, fx) if len(a) and floats else {}
        for c in floats:
            assert b[c].dtype == a[c].dtype, (c, a[c].dtype, b[c].dtype)
            x, y = a[c].to_numpy(), b[c].to_numpy()
            tol = bound.get(c, 2e-9 + 2e-12 * np.abs(x))
            np.testing.assert_array_equal(np.isfinite(x), np.isfinite(y), err_msg=c)
            fin = np.isfinite(x)
            bad = np.flatnonzero(fin & ~(np.abs(x - y) <= tol))
            assert not len(bad), f"{c}: {len(bad)} cells over the float32 bound, first {bad[:5]}: host {x[bad[:5]]}, " \
                                 f"device {y[bad[:5]]}, bound {np.broadcast_to(tol, x.shape)[bad[:5]]}"
    integer = [c for c in a if a[c].dtype.kind in "iub"]
    for c in integer:
        np.testing.assert_array_equal(a[c], b[c], err_msg=c)
    return max((float(np.max(np.abs(a[c].to_numpy() - b[c].to_numpy()), initial=0, where=np.isfinite(a[c].to_numpy())))
                for c in a if a[c].dtype.kind == "f"), default=0.)


def check_metadata(dev, st):
    """Compare support-defining metadata exactly before any random draws."""
    xx, vv, meta = dev._metadata(st)
    n = len(st)
    mu, vis, visits = T.muon_visits(st, dev.geom)
    np.testing.assert_array_equal(np.asarray(xx["mu"])[:n], mu)
    np.testing.assert_array_equal(np.asarray(xx["vis"])[:n], vis)
    take = np.asarray(vv["key"]) != np.iinfo(np.int64).max
    np.testing.assert_array_equal(np.asarray(vv["key"])[take], visits.mu.astype(np.int64) * 100000 + visits.vis.astype(np.int64))
    for c in ("lid", "wmin", "wmax"):
        np.testing.assert_array_equal(np.asarray(vv[c])[take], visits[c])
    np.testing.assert_array_equal(np.asarray(vv["entry"])[take], visits[["ex", "ey", "ez"]].to_numpy())
    p = np.linalg.norm(st[["px0", "py0", "pz0"]].to_numpy(), axis=1)
    expected = dict(ctx=T.crossing_context(st, dev.geom),
                    bins=T._bin(dev.lib["libbins"], T._group_index(dev.geom, st.bar), p, st.len.to_numpy()),
                    cells=T.uv_cells(st.bar.to_numpy(), st[["x0", "y0", "z0"]].to_numpy(), p,
                                     T.last_crossing(st), T.visit_mask(st, dev.geom), dev.geom),
                    last=T.last_crossing(st), mask=T.visit_mask(st, dev.geom))
    for c, a in expected.items():
        np.testing.assert_array_equal(np.asarray(meta[c])[:n], a, err_msg=c)
    return dict(crossings=n, visits=int(take.sum()), exact=True)


def replay_report(host, device):
    """Fixed-uniform replay agreement without asserting (reduced device precision): row counts, discrete mismatches
    and floating differences per column when the tables line up."""
    out = {}
    for name, a, b in (("steps", host[0], device[0]), ("particles", host[1], device[1])):
        r = {"rows_host": len(a), "rows_device": len(b)}
        if len(a) == len(b):
            r["integer_mismatch"] = {c: int((a[c].to_numpy() != b[c].to_numpy()).sum()) for c in a
                                     if a[c].dtype.kind in "iub" and c in b}
            r["max_abs"] = {c: float(np.nanmax(np.abs(a[c].to_numpy() - b[c].to_numpy()), initial=0))
                            for c in a if a[c].dtype.kind == "f" and c in b}
        out[name] = r
    key = lambda f: pd.Series(1, index=pd.MultiIndex.from_arrays([f[c].to_numpy() for c in T.KEY] + [f.bar.to_numpy()])
                              ).groupby(level=list(range(len(T.KEY) + 1))).size()
    if len(host[0]) and len(device[0]):   # order-free: steps whose (event, bar) cell changed, as half the L1 distance
        a, b = key(host[0]), key(device[0])
        diff = a.sub(b, fill_value=0).abs().sum() / 2
        out["steps"]["moved_event_bar"] = float(diff)
    return out


def replay(dev, st, pa, gen, opts, seed, check="strict"):
    rng = RecordRandom(seed)
    tick = time.perf_counter()
    host = T.sample(st, pa, gen, dev.lib, dev.geom, rng, **opts)
    host_s = time.perf_counter() - tick
    if check == "report":   # device uniforms are the recorded float64 draws; only device arithmetic differs
        rr = ReplayRandom(rng.draws)
        tick = time.perf_counter()
        try:
            device = dev.sample(st, pa, gen, rr, **opts)
        except ValueError as e:   # a discrete outcome changed the number or shape of later draws
            return dict(host_s=host_s, device_s=time.perf_counter() - tick, error=str(e))
        return dict(host_s=host_s, device_s=time.perf_counter() - tick, report=replay_report(host, device),
                    draws_used=rr.index, draws_recorded=len(rng.draws))
    rr = ReplayRandom(rng.draws)
    tick = time.perf_counter()
    device = dev.sample(st, pa, gen, rr, **opts)
    device_s = time.perf_counter() - tick
    if rr.index != len(rng.draws):
        raise AssertionError("unused replay draws")
    print(json.dumps({"replay_dtypes": {k: {c: str(f[c].dtype) for c in f} for k, f in
                                       (("desc", dev.ld), ("xing", dev.lx))},
                      "xgeo_dtypes": {k: str(v.dtype) for k, v in dev.xgeo.items()},
                      "replay_max_abs": {c: float(np.max(np.abs(host[0][c].to_numpy() - device[0][c].to_numpy()), initial=0))
                                         for c in host[0]}}), flush=True)
    try:
        error = compare_frames(host[0], device[0], st)
        compare_frames(host[1], device[1], st)
    except AssertionError:
        ht, dt = {}, {}
        hd = T._desc_for_crossings(st, dev.lib, dev.geom, ReplayRandom(rng.draws), context=True, contain=True,
                                   point=True, topology=True, trace=ht, drop_unvisited=True, chord=True,
                                   anchor=opts.get("anchor", False))[0]
        dd, *rest = (dev.anchored(st, ReplayRandom(rng.draws), trace=dt) if opts.get("anchor")
                     else dev.descendants(st, ReplayRandom(rng.draws), trace=dt))
        differences = {c: float(np.max(np.abs(hd[c].to_numpy() - dd[c].to_numpy()), initial=0))
                       for c in hd if hd[c].dtype.kind in "fiu"}
        print(json.dumps({"desc_max_abs": differences, "donor_exact": bool(np.array_equal(ht["xid"], dt["picks"][dt["ix"]])),
                          "bar_exact": bool(np.array_equal(ht["target_bar"], dt["values"]["bar"])),
                          "why_device": rest[2]}), flush=True)
        raise
    expected_host = host[2]["templates"]["nearmiss"]["expected_reached"]
    expected_device = device[2]["templates"]["nearmiss"]["expected_reached"]
    np.testing.assert_allclose(expected_host, expected_device, rtol=2e-14, atol=1e-13)
    hi, di = json.loads(json.dumps(host[2])), json.loads(json.dumps(device[2]))
    hi["templates"]["nearmiss"].pop("expected_reached")
    di["templates"]["nearmiss"].pop("expected_reached")
    if hi != di:
        raise AssertionError(f"info differs: {host[2]} != {device[2]}")
    return dict(host_s=host_s, device_s=device_s, rows=len(host[0]), max_abs=error)


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError(out / "summary.json")
    geom = geometry.from_offline_config(args.counters)
    spec = tier1b_assets.resolve(args.tier1b_set, directory=args.library_dir)
    tick = time.perf_counter()
    lib = tier1b_assets.load(spec, geom)
    load_s = time.perf_counter() - tick
    dev = DeviceTier1b(lib, geom, args.batch_size)
    hashes = {str(p): A.digest(p) for p in [*spec.paths(), T.__file__, __file__,
                                         *[Path(T.__file__).with_name(f"tier1b{suffix}.py") for suffix in ("_jax", "_metadata_jax", "_csr_jax")]]}
    edges = S.booking_edges()
    names = ("numpy", "jax") + (("numpy_reseed",) if args.floor_seed is not None else ())
    hist, pair, topo = {n: {} for n in names}, {}, {n: {} for n in names}
    floor_pair = {}
    records = []
    moments, layer_pairs = {n: {} for n in names}, {}
    component_pairs = {c: {} for c in H.COMPONENTS[1:]}
    for shard in args.shards:
        path = str(Path(args.transport) / f"fastC.{S.shard(shard)}.root")
        st, pa, gen = (tables.read(path, tree) for tree in ("steps", "particles", "gen"))
        hashes[path] = A.digest(path)
        record = dict(shard=shard, events=len(gen[tables.KEY].drop_duplicates()), input_steps=len(st))
        try:
            record["metadata"] = check_metadata(dev, st)
        except AssertionError as e:
            if args.replay_check == "strict":
                raise
            record["metadata"] = dict(exact=False, error=str(e)[:2000])
        record["replay"] = replay(dev, st, pa, gen, spec.options, [shard, 1000], args.replay_check)
        if args.warm_repeats and (args.warm_shards is None or shard in args.warm_shards):
            record["warmup"] = {}
            for backend in ("numpy", "jax"):
                tick = time.perf_counter()
                if backend == "numpy":
                    T.sample(st, pa, gen, lib, geom, np.random.default_rng([shard, 1000]), **spec.options)
                else:
                    dev.sample(st, pa, gen, DeviceRandom(shard), **spec.options)
                record["warmup"][backend] = time.perf_counter() - tick
            record["warm"] = {"numpy": [], "jax": []}
            record["warm_boundaries"] = []
            for backend in ("numpy", "jax"):
                for _ in range(args.warm_repeats):
                    tick = time.perf_counter()
                    stream = np.random.default_rng([shard, 1000]) if backend == "numpy" else DeviceRandom(shard)
                    if backend == "numpy":
                        T.sample(st, pa, gen, lib, geom, stream, **spec.options)
                    else:
                        dev.sample(st, pa, gen, stream, **spec.options)
                    record["warm"][backend].append(time.perf_counter() - tick)
                    if backend == "jax":
                        record["warm_boundaries"].append(dict(dev.last))
        if not args.replay_only:
            events = gen[tables.KEY].drop_duplicates()
            arms, labels_of = {}, {}
            streams = [("numpy", np.random.default_rng([shard, 1000])), ("jax", DeviceRandom(shard))]
            if args.floor_seed is not None:
                streams.append(("numpy_reseed", np.random.default_rng([shard, args.floor_seed])))
            for name, rng in streams:
                tick = time.perf_counter()
                steps, parts, info = (dev.sample(st, pa, gen, rng, **spec.options) if name == "jax"
                                      else T.sample(st, pa, gen, lib, geom, rng, **spec.options))
                elapsed = time.perf_counter() - tick
                hh, idx = H.fill(steps[H.STEP_COLS], parts, events, edges)
                H.add(hist[name], hh)
                arms[name] = idx
                labels = D.topo_labels(steps, parts, geom)
                labels_of[name] = labels
                M.add(moments[name], M.fill(steps, parts, events, geom))
                topo[name] = S._merge_views(topo[name], {v: S.accumulate(labels, labels, cols) for v, cols in D.VIEWS.items()})
                record[name] = dict(seconds=elapsed, rows=len(steps), particles=len(parts), info=info,
                                    boundary=dev.last if name == "jax" else None)
                if args.write:
                    dest = out / name
                    dest.mkdir(exist_ok=True)
                    tables.write(str(dest / Path(path).name.replace("fastC.", "fast1b.")), steps, parts, gen,
                                 tables.read(path, "subruns"), as_ttree=True)
            H.add_paired(pair, H.paired(arms["numpy"], arms["jax"], edges))
            if "numpy_reseed" in arms:
                H.add_paired(floor_pair, H.paired(arms["numpy"], arms["numpy_reseed"], edges))
            for component in component_pairs:
                filtered = {name: {k: (ev[c == component], b[c == component], c[c == component])
                                   for k, (ev, b, c) in idx.items()} for name, idx in arms.items()}
                H.add_paired(component_pairs[component], H.paired(filtered["numpy"], filtered["jax"], edges))
            layer_pairs = S._merge_views(layer_pairs, {v: S.accumulate(labels_of["numpy"], labels_of["jax"], cols)
                                                       for v, cols in D.VIEWS.items()})
        records.append(record)
        print(json.dumps(record), flush=True)
    comparison = H.compare(hist["numpy"], hist["jax"], pair) if hist["numpy"] else {}
    floor_arm = hist.get("numpy_reseed") or None
    deck = (R.compare(hist["numpy"], hist["jax"], hist["numpy"] if floor_arm else None, floor_arm)
            if hist["numpy"] else {})
    floor_comparison = H.compare(hist["numpy"], floor_arm, floor_pair) if floor_arm else {}
    print(json.dumps({"comparison": comparison, "moments": {n: M.summarize(v) for n, v in moments.items()}
                      if not args.replay_only else {}}), flush=True)
    try:
        from mu2efastsim import precision as dprec
        precision = dprec.provenance()
    except ImportError:   # before the precision setting existed the device kernels were float64
        precision = {"device_float": "float64"}
    result = dict(records=records, tier1b=spec.describe(), hashes=hashes, precision=precision, library_load_s=load_s, device_prepare_s=dev.preparation_s,
                  comparison=comparison, flagged=[k for k, v in comparison.items() if v.get("flag")],
                  deck_rule=deck, deck_rule_flagged=sorted(k for k, v in deck.items() if v["flag"]),
                  floor_comparison=floor_comparison, floor_seed=args.floor_seed,
                  floor_paired={k: v.tolist() for k, v in floor_pair.items()},
                  layer_census=A.summarize(layer_pairs),
                  component_yields={k: {c: H.yield_stat(hist["numpy"][k], hist["jax"][k], c, component_pairs[c].get(k))
                                            for c in component_pairs} for k in hist["numpy"] if k.startswith("_total")},
                  moments={n: M.summarize(v) for n, v in moments.items()} if not args.replay_only else {},
                  raw_moments={n: {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in a.items()}
                               for n, a in moments.items()} if not args.replay_only else {},
                  device_array_bytes=dev.device_bytes, batch_size=args.batch_size,
                  hists={n: H.to_json(h) for n, h in hist.items()}, paired={k: v.tolist() for k, v in pair.items()},
                  topology={n: {v: f.to_dict(orient="list") for v, f in vv.items()} for n, vv in topo.items()},
                  certified=False, boundary="device crossing metadata/main-UV CSR/placement; host showers/near-miss grouping/ancestry publication")
    for path, old in hashes.items():
        if A.digest(path) != old:
            raise ValueError(f"input/code changed during run: {path}")
    (out / "summary.json").write_text(json.dumps(result, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("counters", "library-dir", "transport", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--shards", type=int, nargs="+", default=[22])
    p.add_argument("--tier1b-set", choices=("strict_v5",), default="strict_v5")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--replay-only", action="store_true")
    p.add_argument("--replay-check", choices=("strict", "report"),
                   help="strict: assert round-off equality (default with float64 device kernels); report: record the "
                        "agreement only (default with float32 device kernels)")
    p.add_argument("--warm-repeats", type=int, default=0)
    p.add_argument("--warm-shards", type=int, nargs="+", help="Time only these shards; every requested shard is still replayed")
    p.add_argument("--write", action="store_true")
    p.add_argument("--floor-seed", type=int, help="also run a reseeded NumPy arm ([shard, seed]) as the deck-rule floor")
    args = p.parse_args()
    if args.replay_check is None:
        try:
            from mu2efastsim import precision as dprec
            args.replay_check = "report" if dprec.SINGLE else "strict"
        except ImportError:
            args.replay_check = "strict"
    run(args)


if __name__ == "__main__":
    main()
