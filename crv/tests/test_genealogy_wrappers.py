"""census.primary_of and secondaries.root_child on hepsimlib.capture.ancestry give exactly the outputs of their
previous in-module walks (kept below as references): same columns, dtypes and values, on multi-event tables with
repeated keys, missing parents, unordered rows, deep chains and a parent cycle."""
import numpy as np
import pandas as pd
import pytest

from crvfastsim import tables
from crvfastsim.analyses.census import MAX_DEPTH, primary_of
from crvfastsim.analyses.secondaries import root_child


def primary_of_reference(parts):
    p = parts[tables.KEY + ["key", "parent", "pdg"]].copy()
    p["uid"] = np.arange(len(p))
    lut = p.set_index(tables.KEY + ["key"]).uid
    par_uid = lut.reindex(pd.MultiIndex.from_frame(p[tables.KEY + ["parent"]])).to_numpy()
    par_uid = np.where(np.isnan(par_uid), -1, par_uid).astype(np.int64)
    cur = np.arange(len(p))
    for _ in range(MAX_DEPTH):
        nxt = par_uid[cur]
        step = nxt >= 0
        if not step.any():
            break
        cur = np.where(step, nxt, cur)
    is_root = par_uid[cur] < 0
    p["prim_key"] = np.where(is_root, p.key.to_numpy()[cur], -1)
    p["prim_pdg"] = np.where(is_root, p.pdg.to_numpy()[cur], 0)
    return p


def root_child_reference(parts):
    p = parts[tables.KEY + ["key", "parent"]]
    lut = pd.Series(np.arange(len(p)), index=pd.MultiIndex.from_frame(p[tables.KEY + ["key"]]))
    par = lut.reindex(pd.MultiIndex.from_frame(p[tables.KEY + ["parent"]])).to_numpy()
    par = np.where(np.isnan(par), -1, par).astype(np.int64)
    cur = np.arange(len(p))
    for _ in range(1000):
        pc = par[cur]
        go = (pc >= 0) & (np.where(pc >= 0, par[np.maximum(pc, 0)], -1) >= 0)
        if not go.any():
            break
        cur = np.where(go, pc, cur)
    return np.where(par >= 0, p.key.to_numpy()[cur], -1), cur


def parts_table(seed, key_dtype):
    rng = np.random.default_rng(seed)
    rows = []
    for event in range(1, 6):
        n = int(rng.integers(1, 40))
        keys = rng.permutation(np.arange(1, n + 1))
        for i, k in enumerate(keys):
            parent = int(rng.choice(keys[:i])) if i and rng.random() < 0.85 else int(rng.choice([0, -1, 999]))
            rows.append((1, 0, event, int(k), parent, int(rng.choice([13, -13, 11, 22, 2112, 211]))))
    chain = 1200                                     # one event with a chain deeper than MAX_DEPTH
    rows += [(1, 0, 99, k, k - 1, 11) for k in range(1, chain + 1)]
    rows += [(1, 0, 100, 1, 2, 22), (1, 0, 100, 2, 1, 22), (1, 0, 100, 3, 2, 11)]   # a parent cycle
    t = pd.DataFrame(rows, columns=tables.KEY + ["key", "parent", "pdg"])
    t = t.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return t.astype({"key": key_dtype, "parent": key_dtype, "pdg": np.int32}).assign(extra=1.5)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("key_dtype", [np.int64, np.int32])
def test_primary_of_identical(seed, key_dtype):
    parts = parts_table(seed, key_dtype)
    pd.testing.assert_frame_equal(primary_of(parts), primary_of_reference(parts), check_exact=True)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("key_dtype", [np.int64, np.int32])
def test_root_child_identical(seed, key_dtype):
    parts = parts_table(seed, key_dtype)
    (keys, rows), (ref_keys, ref_rows) = root_child(parts), root_child_reference(parts)
    assert keys.dtype == ref_keys.dtype and rows.dtype == ref_rows.dtype
    np.testing.assert_array_equal(keys, ref_keys)
    np.testing.assert_array_equal(rows, ref_rows)
