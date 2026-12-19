"""mixing.device_writer.compact: the valid rows of each masked output table, in order, under an all-true mask."""
import numpy as np
import pytest

from mixing import device_writer


@pytest.mark.parametrize("mask", [[True, True, True, False, False], [True, False, True, False, True],
                                  [False] * 5, [True] * 5])
def test_compact_keeps_the_valid_rows_in_order(mask):
    mask = np.array(mask)
    table = {"mask": mask, "ev": np.arange(5), "adc": np.arange(15).reshape(5, 3).astype(np.int16)}
    host = {"output": {"tracker": table, "timing": {"mc_pbtime": np.zeros(2)}}, "keys": np.zeros((2, 3))}
    out = device_writer.compact(host)
    got = out["output"]["tracker"]
    assert got["mask"].dtype == bool and got["mask"].all() and len(got["mask"]) == mask.sum()
    for name in ("ev", "adc"):
        np.testing.assert_array_equal(got[name], table[name][mask])
        assert got[name].dtype == table[name].dtype
    assert out["output"]["timing"] is host["output"]["timing"] and out["keys"] is host["keys"]


def test_share_round_trip(monkeypatch):
    """share / finish_shared: the writer sees the same nested batch (large arrays as views into the block, small
    values and non-arrays as sent), and the block can be unlinked afterwards."""
    import pickle
    big = np.arange(40000, dtype=np.int64).reshape(20000, 2)
    host = {"output": {"tracker": {"tdc": big, "mask": np.ones(20000, bool)}, "timing": {"t": np.zeros(3)}},
            "receipt": {"name": "x", "counts": np.arange(5)}, "keys": np.arange(30000, dtype=np.uint32)}
    block, shared = device_writer.share(host)
    try:
        shared = pickle.loads(pickle.dumps(shared))     # as it crosses the process queue
        seen = {}

        def finish(request, got, path):
            seen["tdc"] = np.array(got["output"]["tracker"]["tdc"])
            seen["keys"] = np.array(got["keys"])
            seen["rest"] = (got["receipt"]["name"], np.array(got["receipt"]["counts"]),
                            np.array(got["output"]["timing"]["t"]), np.array(got["output"]["tracker"]["mask"]))
            return {"ok": 1}
        monkeypatch.setattr(device_writer, "_finisher", type("F", (), {"finish": staticmethod(finish)})())
        assert device_writer.finish_shared("req", block.name, shared, "p") == {"ok": 1}
    finally:
        block.close()
        block.unlink()
    np.testing.assert_array_equal(seen["tdc"], big)
    np.testing.assert_array_equal(seen["keys"], host["keys"])
    assert seen["rest"][0] == "x"
    np.testing.assert_array_equal(seen["rest"][1], np.arange(5))
    np.testing.assert_array_equal(seen["rest"][3], np.ones(20000, bool))
