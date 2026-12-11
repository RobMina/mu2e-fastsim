"""cosmicfastsim.weights, the Mu2e layer of hepsimkernels.variance_reduction: the upstream split as defaults (the
same draws as the library called with them), the upstream constants, stage-1 copies and families at the upstream
stride. The schemes themselves (copy rule, expectations, decay streams, photonuclear and pair switches) are tested in
hep-simkernels (tests/test_variance_reduction.py)."""
import numpy as np
import pytest

from hepsimkernels import materials as M
from hepsimkernels import munuclear as N
from hepsimkernels import variance_reduction as V

from cosmicfastsim import split as SP
from cosmicfastsim import weights as W

MATS = [M.COPPER, M.LEAD, M.ALUMINIUM, M.AIR]
LAYERS = [(0, "DS2Vacuum", 100.0), (1, "DSInnerCryoShell", 50.0), (2, "TrackerMother", 30.0), (2, "Elsewhere", 30.0)]
T0 = 5000.0


def _same(a, b):
    assert a.keep == b.keep and a.stream_weight == b.stream_weight and a.tkin_end == b.tkin_end
    assert a.decayed == b.decayed and a.n_steps == b.n_steps and a.extra == b.extra
    assert a.sec.keys() == b.sec.keys()
    for k in a.sec:
        np.testing.assert_array_equal(a.sec[k], b.sec[k])


@pytest.mark.parametrize("scheme,stream,layers,tk", [("split", "main", LAYERS, T0), ("forced", "main", LAYERS, T0),
                                                      ("split", "mudif", [(3, "Elsewhere", 4000.0)], 300.0),
                                                      ("analog", "analog", LAYERS, T0)])
def test_run_muon_is_the_library_with_the_upstream_split(scheme, stream, layers, tk):
    """The defaults are the upstream cosmic split: the same draws, bit for bit, as variance_reduction.run_muon called
    with split.region_copies(), the decay copies, SOFT_KILL_KE, the decay window and Geant4's muon lifetime (the
    chain's mudif stream is the library's forced_decay)."""
    path = W.Path.line(layers)
    dc = SP.decay_copies() if scheme == "split" else SP.Copies()
    lib = N.library(N.CI_NAME)            # Al, Fe, Cu, Pb (in git); the air path runs with the mean photonuclear loss
    pn = "mean_loss" if stream == "mudif" else "library"
    for seed in range(3):
        a = W.run_muon(np.random.default_rng(seed), MATS, path, tk, scheme=scheme, stream=stream, nuc_lib=lib,
                       photonuclear=pn, step_max=50.0 if stream == "mudif" else 10.0)
        b = V.run_muon(np.random.default_rng(seed), MATS, path, tk, cut=SP.SOFT_KILL_KE, scheme=scheme,
                       stream={"mudif": "forced_decay"}.get(stream, stream), copies=SP.region_copies(),
                       decay_window=SP.DECAY_WINDOW_NS, decay_copies=dc,
                       tau_mu=SP.TAU_MU_NS, nuc_lib=lib, photonuclear=pn, step_max=50.0 if stream == "mudif" else 10.0)
        _same(a, b)
    ea, ra = W.families([a], scheme, stream)
    eb, rb = V.families([b], scheme, stream, stride=SP.STRIDE)
    for k in ea:
        np.testing.assert_array_equal(ea[k], eb[k])
    assert set(ea["stream"]) <= {stream}                 # the chain's name (mudif) on the events, as artout expects


def test_streams_are_the_chain_names():
    assert W.STREAMS == ("analog", "main", "mudif") and "mudif" not in V.STREAMS
    assert SP.decay_stream_weight() == V.forced_decay_weight(SP.DECAY_WINDOW_NS, SP.TAU_MU_NS)
    with pytest.raises(ValueError, match="stream"):
        W.run_muon(np.random.default_rng(0), MATS, W.Path.line(LAYERS), T0, stream="forced_decay")


def test_split_copies_are_the_library_entries():
    assert SP.Copies is V.Copies and SP.PROCESSES == V.PROCESSES and SP.DECAY == V.DECAY
    assert SP.TAU_MU_NS == V.TAU_MU_NS


def test_upstream_constants():
    assert SP.region_copies()["DS2Vacuum"] == SP.Copies(100, 5000.0)
    assert SP.region_copies()["TrackerMother"] == SP.Copies(10, 50000.0)
    assert len(SP.WALL_REGIONS) == 8 and all(SP.region_copies()[r].factor == 10 for r in SP.WALL_REGIONS)
    assert abs(SP.decay_stream_weight() - 0.0225) < 1e-4


def test_stage1_copies():
    n, w = W.stage1_copies([11, 22, -11, 11, 13], [50.0, 100.0, 9000.0, 20000.0, 500.0])
    assert list(n) == [1, 14, 14, 1, 1] and np.allclose(w, 1 / n)
    n, _ = W.stage1_copies([22] * 31, [100.0] * 31)
    assert (n == 1).all()


def test_families_weights_add_to_the_stream_weight():
    rng = np.random.default_rng(3)
    path = W.Path.line(LAYERS)
    res = [W.run_muon(rng, MATS, path, T0, scheme="split", decays=False, photonuclear="mean_loss")
           for _ in range(60)]
    ev, rows = W.families(res, "split")
    for n in np.unique(ev["n"]):
        m = ev["n"] == n
        assert abs(ev["weight"][m].sum() - 1.0) < 1e-12
        assert (ev["ev"][m] == n * SP.STRIDE + ev["j"][m]).all()
    assert rows["j"].max() == max(int(r.sec["forced"].sum()) for r in res)
