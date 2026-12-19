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
