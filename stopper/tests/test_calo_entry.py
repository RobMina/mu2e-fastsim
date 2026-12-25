"""W11 S5 entry: straight lines from the tracker envelope to the first calo disk entry (front face or inner edge) in a
toy two-disk library geometry, and the library coverage report."""
import numpy as np
import pandas as pd
import pytest

from calofastsim.showers import entrants as E
from stopperfastsim import calo_entry as CE

DZ, FRONT_LOCAL, INNER_R, OUTER_R = 700.0, -110.0, 340.0, 700.0


def _library(entries=None):
    g = {"disk_disk": np.array([0, 1]), "disk_size_x": np.full(2, INNER_R), "disk_size_y": np.full(2, OUTER_R),
         "vd_id": np.array([73, 75, 77, 79]), "vd_position_z": np.array([FRONT_LOCAL, DZ + FRONT_LOCAL, 0.0, DZ])}
    for k, axis in enumerate("xyz"):
        g["disk_origin_" + axis] = np.array([0.0, DZ]) if axis == "z" else np.zeros(2)
        for coord in "xyz":
            g["disk_axis_" + axis + "_" + coord] = np.full(2, float(axis == coord))
    lib = {"geometry_" + k: v for k, v in g.items()}
    b = E.Binning()
    lib.update(bins_energy=np.array(b.energy), bins_cosine=np.array(b.cosine),
               bins_front_radius=np.array(b.front_radius), bins_inner_depth=np.array(b.inner_depth))
    if entries is not None:
        lib.update(entries)
    return lib


def _final(rows):
    f = pd.DataFrame(rows, columns=["x", "y", "z", "px", "py", "pz", "t", "status"])
    f["run"], f["subrun"], f["event"] = 1400, 1, np.arange(1, len(f) + 1)
    f["stop"], f["pdg"] = np.arange(len(f)), -11
    return f


def test_disk_geometry_from_the_library():
    g = CE.disk_geometry(_library())
    assert g.ids.tolist() == [0, 1] and g.front.tolist() == [FRONT_LOCAL, FRONT_LOCAL]
    assert g.inner.tolist() == [INNER_R] * 2 and g.outer.tolist() == [OUTER_R] * 2 and g.depth == (-200.0, 200.0)
    np.testing.assert_allclose(g.origin[1], [0, 0, DZ])


def test_entries_front_inner_edge_second_disk_and_misses():
    g = CE.disk_geometry(_library())
    s = np.sqrt(1 - 0.05 ** 2)
    f = _final([(400.0, 0.0, -1000.0, 0.0, 0.0, 30.0, 50.0, 0),       # front of disk 0, 890 mm on
                (0.0, 0.0, -150.0, 30.0 * s, 0.0, 30.0 * 0.05, 0.0, 0),  # in the hole, outward: inner edge of disk 0
                (800.0, 0.0, -1000.0, 0.0, 0.0, 30.0, 0.0, 0),        # beyond the outer radius: misses
                (0.0, 500.0, 200.0, 0.0, 0.0, 30.0, 0.0, 0),          # behind disk 0: front of disk 1
                (400.0, 0.0, -1000.0, 0.0, 0.0, 30.0, 0.0, 1)])       # stopped in the tracker: not carried
    ent, missed = CE.entrants_from_tracker(f, g, np.random.default_rng(0), loss=lambda rng, m, p, L: 1e-3 * L)
    assert missed == 1 and ent.stop.tolist() == [0, 1, 3]
    assert ent.face.tolist() == [E.FRONT, E.INNER, E.FRONT] and ent.disk.tolist() == [0, 0, 1]
    a = ent.iloc[0]
    T0 = np.hypot(30.0, CE.ME) - CE.ME
    assert (a.lx, a.ly, a.lz) == pytest.approx((400.0, 0.0, FRONT_LOCAL))
    assert a.T_entry == pytest.approx(T0 - 0.89)
    assert np.hypot(a.lpx, np.hypot(a.lpy, a.lpz)) == pytest.approx(np.sqrt(a.T_entry * (a.T_entry + 2 * CE.ME)))
    beta = np.sqrt(T0 * (T0 + 2 * CE.ME)) / (T0 + CE.ME)
    assert a.time == pytest.approx(50.0 + 890.0 / (beta * CE.C_MM_NS))
    b = ent.iloc[1]
    assert np.hypot(b.lx, b.ly) == pytest.approx(INNER_R) and b.lz == pytest.approx(-150.0 + 340.0 * 0.05 / s)
    assert ent.iloc[2].lz == pytest.approx(FRONT_LOCAL) and ent.iloc[2].ly == pytest.approx(500.0)
    q = CE.as_entrants(ent, [0, 1, 1])
    assert q["local_position"].shape == (3, 3) and q["event"].tolist() == [0, 1, 1]


def test_no_final_states():
    ent, missed = CE.entrants_from_tracker(pd.DataFrame(), CE.disk_geometry(_library()), np.random.default_rng(0))
    assert len(ent) == 0 and missed == 0


def test_coverage_counts_the_cell_and_the_nearest_donor():
    """Two e+ front donors on disk 0 (20 and 90 MeV, along the axis at radius 400): a 30 MeV e+ query at radius 400
    shares the 20 MeV donor's cell; an e- query has no donors of its species."""
    pos = np.array([[400.0, 0.0, FRONT_LOCAL]] * 2)
    pz = np.sqrt(np.array([20.0, 90.0]) ** 2 - CE.ME ** 2)
    mom = np.column_stack([np.zeros(2), np.zeros(2), pz])
    face = np.full(2, E.FRONT)
    energy, cosine, key, _ = E.entry_features(face, pos, mom, np.array([-11, -11]))
    cell, out = E.cells(face, energy, cosine, key, E.Binning())
    lib = _library({"entry_species": E.species_code(np.array([-11, -11])), "entry_face": face,
                    "entry_disk": np.zeros(2, np.int64), "entry_cell": cell, "entry_energy": energy})
    p30 = np.sqrt(30.0 ** 2 - CE.ME ** 2)
    ent = pd.DataFrame({"pdg": [-11, 11], "face": E.FRONT, "disk": 0, "time": 0.0, "lx": 400.0, "ly": 0.0,
                        "lz": FRONT_LOCAL, "lpx": 0.0, "lpy": 0.0, "lpz": p30})
    c = CE.coverage(lib, ent)
    assert c.n_cell.tolist() == [1, 0] and c.E_query.tolist() == pytest.approx([30.0, 30.0])
    assert c.E_nearest[0] == pytest.approx(20.0) and np.isnan(c.E_nearest[1])
    assert c.E_cell_mean[0] == pytest.approx(20.0) and np.isnan(c.E_cell_mean[1])
    assert not c.outside_bins.any()
