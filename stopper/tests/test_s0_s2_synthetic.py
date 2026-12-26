"""S0-S2 through the production code path (stops.run_batch) without the private GDML: the EcoMug source on the CPU on
an explicit CosmicCRY box at the extracted detector, the stage-C world transport through a synthetic hall (a concrete
roof), a synthetic one-plane tracker at the extracted detector origin, a thick made-up stopper in front of it (so
200k muons stop some), range-out and the decays at rest. Only the geometry is made up; the GDML runs (test_stops,
$M2FS_DATA) cover the real one."""
import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("cryjax")

from mu2efastsim import materials  # noqa: E402
from mu2efastsim import transport as tr  # noqa: E402
from mu2efastsim.cosmic_cry import CosmicConfig  # noqa: E402
from mu2efastsim.cosmic_mu import CosmicMuSource  # noqa: E402
from stopperfastsim import geometry as G  # noqa: E402
from stopperfastsim import stops as S  # noqa: E402
from trkfastsim import crossings  # noqa: E402
from trkfastsim import geometry as TG  # noqa: E402
from trkfastsim.sim import steps as trk_steps  # noqa: E402

ORIGIN = TG.DETECTOR_ORIGIN_EXTRACTED
N_STRAWS, HALF_LEN, PANEL_HALF_HEIGHT = 128, 650.0, 650.0


def _tracker():
    """One plane of straws along x, stacked in y over +-650 mm, at the extracted detector origin."""
    n = N_STRAWS
    mid = np.c_[np.full(n, ORIGIN[0]), ORIGIN[1] + np.linspace(-PANEL_HALF_HEIGHT, PANEL_HALF_HEIGHT, n),
                np.full(n, ORIGIN[2])]
    z = np.zeros(n, int)
    return TG.StrawGeometry(plane=z, panel=z, straw=np.arange(n), mid=mid, dir=np.tile([1.0, 0.0, 0.0], (n, 1)),
                            halflen=np.full(n, HALF_LEN), radius=2.5, panel_R=np.eye(3)[None],
                            panel_t=np.zeros((1, 3)), plane_R=np.eye(3)[None], plane_t=np.zeros((1, 3)))


def _box(name, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    planes = [[1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]], [0, 0, 1, hi[2]],
              [0, 0, -1, -lo[2]]]
    return (name, planes, lo, hi)


def _world(geom):
    """A 500 mm concrete roof 3.2 m above the detector, packed in the stage-C bands as trk_steps.load_world does."""
    y_pl = trk_steps.plane_y(geom)
    roof = _box(materials.CONCRETE_MARS.name, [ORIGIN[0] - 15000.0, 3200.0, ORIGIN[2] - 15000.0],
                [ORIGIN[0] + 15000.0, 3700.0, ORIGIN[2] + 15000.0])
    edges = trk_steps.BAND_EDGES_Y
    return tr.BandedWorld([roof], np.r_[edges[edges > y_pl], y_pl])


# a thick stopper so a short CI sample stops enough muons: rows of counter | 300 mm Al | counter
SPEC = {"name": "thick", "rows": 3, "row_pitch": 200.0, "gap_mm": 120.0,
        "layers": [{"material": G.SCINT, "thickness": 20.0, "length": 1500.0, "height": 200.0, "role": "up"},
                   {"material": G.AL6061, "thickness": 300.0, "length": 1500.0, "height": 200.0, "role": "plate"},
                   {"material": G.SCINT, "thickness": 20.0, "length": 1500.0, "height": 200.0, "role": "down"}]}


def _source(seed):
    """EcoMug muons above 39.82 MeV on the extracted CosmicCRY reference and target box, a world box around it."""
    cfg = CosmicConfig((-3904.0, 20000.0, 24171.0), (-10000.0, -5000.0, 17105.0), (3000.0, 9880.0, 32220.0),
                       (-30000.0, -5000.0, 0.0), (25000.0, 9880.0, 50000.0), "synthetic", min_ke_mev=39.82)
    return CosmicMuSource(cfg, seed=seed, require_gpu=False)


def test_s0_s2_runs_the_production_path_on_a_synthetic_hall():
    geom = _tracker()
    z_face = float(crossings.panel_boxes(geom)[0][:, 2].min())
    stack = G.in_front_of(G.stack_from_spec(SPEC), z_face, SPEC["gap_mm"], y=0.0, x=-3904.0)
    assert stack.global_bbox()[1][1] < trk_steps.plane_y(geom)
    stops, counts = S.run_batch(_source(11), stack, geom, _world(geom), np.random.default_rng(11), 200_000)
    assert counts["muons"] == 200_000 and counts["live_seconds"] > 0
    assert counts["muons"] > counts["preselected"] >= counts["alive"] >= counts["entered"] >= counts["stopped"] > 0
    assert len(stops) == counts["stopped"] - counts["stopped_air"]
    assert set(stops.material) <= {G.AL6061, G.SCINT}
    np.testing.assert_array_equal(stack.locate(stops[["x", "y", "z"]].to_numpy()), stops.box.to_numpy())
    assert (stops.t > stops.t0).all() and (stops.p_entry < stops.p_plane).all()
    assert set(stops.charge) <= {-1, 1} and (stops.pre_pad_mm.to_numpy() <= S.PAD_MM + 0.2).all()
    assert "e_pdg" in stops                                    # S2: decay or capture at rest
