"""cosmicmu single-muon source (mu2efastsim.cosmic_mu): stock row contract, the target test and world projection, live
time against an independent rate of muons crossing the target box, batch independence and receipt merging."""
import copy
import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from mu2efastsim import cosmic_mu as CMU
from mu2efastsim import precision as dprec
from mu2efastsim.cosmic_cry import COLUMNS, MASS, CosmicConfig, highest_intersection
from mu2efastsim.cry_receipts import COSMICMU_GENERATOR, GENERATOR, merge_receipts
from hepsimkernels import cosmicmu as CM

F32 = np.dtype(dprec.FLOAT) == np.float32
TARGET = ((-500.0, 0.0, -1000.0), (500.0, 1500.0, 1000.0))       # mm, Mu2e frame (y up): 1 x 1.5 x 2 m
CONFIG = CosmicConfig(reference_mm=(0.0, 20000.0, 0.0), target_min_mm=TARGET[0], target_max_mm=TARGET[1],
                      world_min_mm=(-4000.0, -100.0, -5000.0), world_max_mm=(4000.0, 6000.0, 5000.0),
                      geometry_sha256="fixture")


@pytest.fixture(scope="module")
def sample():
    src = CMU.CosmicMuSource(CONFIG, seed=7, batch=1 << 16, require_gpu=False)
    first = src.generate(20000, subrun=3)
    second = src.generate(30000, subrun=3, first_event=20001)
    return src, first, second


def test_rows_follow_the_stock_contract(sample):
    _, (gen, subruns, receipt), _ = sample
    assert list(gen.columns) == COLUMNS and len(gen) == 20000
    assert set(np.unique(gen.pdg)) == {-13, 13} and np.all(gen.genid == CMU.GENID) and np.all(gen.idx == 0)
    assert np.array_equal(gen.event, np.arange(1, 20001)) and np.all(gen.subrun == 3)
    for c in ("run", "subrun", "event", "idx", "pdg", "genid"):
        assert gen[c].dtype == np.int32
    p = np.sqrt(gen.px ** 2 + gen.py ** 2 + gen.pz ** 2)
    rtol = 1e-5 if F32 else 1e-12
    assert np.all(np.abs(gen.e - np.sqrt(p ** 2 + MASS[13] ** 2)) <= rtol * gen.e)
    assert np.all(gen.e - MASS[13] >= CONFIG.min_ke_mev * (1 - rtol)) and np.all(gen.py <= 0)
    assert np.all((gen.t >= CONFIG.offset_ns[0]) & (gen.t <= CONFIG.offset_ns[1]))
    frac = np.mean(gen.pdg == -13)
    assert abs(frac - 1.28 / 2.28) < 5 * math.sqrt(0.25 / len(gen))
    assert receipt["generator"] == COSMICMU_GENERATOR and receipt["accepted_events"] == 20000
    assert subruns.livetime.iloc[0] == receipt["live_seconds"] > 0


def test_start_on_world_and_lines_cross_target(sample):
    _, (gen, _, _), _ = sample
    pos, mom = gen[["x", "y", "z"]].to_numpy(), gen[["px", "py", "pz"]].to_numpy()
    d = mom / np.linalg.norm(mom, axis=1, keepdims=True)
    _, hit = highest_intersection(pos, d, np.asarray(TARGET[0]), np.asarray(TARGET[1]))
    assert hit.mean() > (0.999 if F32 else 1.0 - 1e-12)          # float32: a grazing line may round off the box
    lo, hi = np.asarray(CONFIG.world_min_mm), np.asarray(CONFIG.world_max_mm)
    tol = 2.0 if F32 else 1e-6
    on_top = np.abs(pos[:, 1] - hi[1]) < tol
    on_side = (np.abs(pos[:, 0] - lo[0]) < tol) | (np.abs(pos[:, 0] - hi[0]) < tol) | \
        (np.abs(pos[:, 2] - lo[2]) < tol) | (np.abs(pos[:, 2] - hi[2]) < tol)
    assert np.all(on_top | on_side) and on_top.mean() > 0.5


def test_live_time_matches_the_target_crossing_rate(sample):
    """Accepted muons per live second against an independent rate: J over the box's projected area,
    A = Lx Lz cos(theta) + Ly (Lz |cos phi| + Lx |sin phi|) sin(theta) (horizontal x, z; vertical y), from cosmicmu's
    quadrature of a plane (cos theta) and a cylinder side (sin theta) over the same momentum range."""
    src, (g1, _, r1), (g2, _, r2) = sample
    lx, ly, lz = (np.asarray(TARGET[1]) - TARGET[0]) / 1000.0
    pr = (CMU.p_min(CONFIG), CMU.P_MAX)
    top = CM.Generator(CM.Plane((lx, lz)), p_range=pr).rate()
    side_unit = CM.Generator(CM.Cylinder(0.5, 1.0), p_range=pr).rate() / (2 * math.pi)   # int J sin^2 per unit area
    expect = top + 4.0 * ly * (lx + lz) * side_unit
    live = r1["live_seconds"] + r2["live_seconds"]
    assert math.isclose(live, r2["generated_muons"] / src.rate_hz, rel_tol=1e-12)
    n = len(g1) + len(g2)
    assert abs(n / live - expect) < 4 * math.sqrt(n) / live, (n / live, expect)


def test_batch_independent():
    a = CMU.CosmicMuSource(CONFIG, seed=11, batch=4096, require_gpu=False).generate(3000)[0].to_numpy()
    b = CMU.CosmicMuSource(CONFIG, seed=11, batch=1000, require_gpu=False).generate(3000)[0].to_numpy()
    if not F32:     # the same muons; XLA may round the last bit differently for another batch shape
        assert np.array_equal(a[:, :6], b[:, :6]) and np.allclose(a[:, 6:], b[:, 6:], rtol=1e-12, atol=1e-9)
    else:      # float32: a shape-dependent rounding may flip an acceptance at the edge and shift later rows
        sa = {tuple(r) for r in np.round(a[:, 4:], 0)}
        assert np.mean([tuple(r) in sa for r in np.round(b[:, 4:], 0)]) > 0.99


def test_target_below_world_floor_drops_lines_outside_the_world():
    """A target reaching below the world floor (as the extracted preset's): lines that cross it only below the floor
    meet no world face; they are dropped and counted, every kept row starts on a world face (was a RuntimeError)."""
    config = CosmicConfig(reference_mm=(0.0, 20000.0, 0.0), target_min_mm=(-500.0, -1500.0, -1000.0),
                          target_max_mm=TARGET[1], world_min_mm=(-4000.0, -100.0, -5000.0),
                          world_max_mm=CONFIG.world_max_mm, geometry_sha256="fixture")
    src = CMU.CosmicMuSource(config, seed=5, batch=1 << 16, require_gpu=False)
    gen, _, receipt = src.generate(20000)
    assert 0 < receipt["outside_world_dropped"] < receipt["device_generated_muons"]
    assert receipt["device_generated_muons"] >= receipt["generated_muons"]
    pos = gen[["x", "y", "z"]].to_numpy()
    lo, hi = np.asarray(config.world_min_mm), np.asarray(config.world_max_mm)
    tol = 2.0 if F32 else 1e-6
    on_face = (np.abs(pos[:, 1] - hi[1]) < tol) | np.any((np.abs(pos[:, [0, 2]] - lo[[0, 2]]) < tol)
                                                          | (np.abs(pos[:, [0, 2]] - hi[[0, 2]]) < tol), axis=1)
    assert np.all(on_face) and np.all(pos[:, 1] >= lo[1] - tol)


def test_dome_encloses_target():
    hs = CMU.dome(CONFIG)
    lo, hi = np.asarray(TARGET[0]), np.asarray(TARGET[1])
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    gen_frame = corners[:, [2, 0, 1]]                         # generator (x, y, z) = Mu2e (z, x, y)
    assert np.all(np.linalg.norm(gen_frame - np.asarray(hs.center), axis=1) < hs.radius)
    assert hs.center[2] == lo[1]


def _record(seed, subrun, receipt):
    r = copy.deepcopy(receipt)
    r["seed"] = seed
    r["event_range"] = dict(r["event_range"], subrun=subrun)
    return {"generated_events": r["accepted_events"], "live_seconds": r["live_seconds"], "native_generator": r}


def test_receipts_merge_and_refuse_mixing(sample):
    _, (_, _, receipt), _ = sample
    merged = merge_receipts([_record(1, 1, receipt), _record(2, 2, receipt)])
    assert merged["generator"] == COSMICMU_GENERATOR
    assert math.isclose(merged["live_seconds"], 2 * receipt["live_seconds"])
    cry = {"generator": GENERATOR, "seed": 3, "accepted_events": receipt["accepted_events"],
           "live_seconds": receipt["live_seconds"], "raw_batch_size": 100000, "cosmic_config": {"x": 1},
           "cosmic_time_offset": "fixture", "stock_overenergy_accumulation": True,
           "event_range": dict(receipt["event_range"], subrun=3)}
    with pytest.raises(ValueError, match="incompatible"):
        merge_receipts([_record(1, 1, receipt), {"generated_events": cry["accepted_events"],
                                                 "live_seconds": cry["live_seconds"], "native_generator": cry}])
    other_batch = _record(2, 2, dict(receipt, batch=4096))         # batch is provenance, not part of the signature
    assert merge_receipts([_record(1, 1, receipt), other_batch])["generator"] == COSMICMU_GENERATOR
    bad = _record(1, 1, receipt)
    del bad["native_generator"]["flux"]
    with pytest.raises(ValueError, match="incomplete"):
        merge_receipts([bad])


def test_bad_cut_refused():
    import dataclasses
    with pytest.raises(ValueError, match="kinetic-energy cut"):
        CMU.generator(dataclasses.replace(CONFIG, min_ke_mev=0.0))

