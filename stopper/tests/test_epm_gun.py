"""The e± calorimeter-library gun (epm_gun) in the toy two-disk library geometry of test_calo_entry: the drawn
mixture, every particle's first disk entry under S5's own straight-line rule (calo_entry.entrants_from_tracker) at
its drawn disk, face and entry point, the G4beamline list and EventGenerator config, the CLI, and a library already
in the extracted frame (library_frame), which disk_geometry must not move again."""
import json

import numpy as np
import pandas as pd
import pytest

from calofastsim.showers import entrants as E
from stopperfastsim import __main__ as M
from stopperfastsim import calo_entry as CE
from stopperfastsim import epm_gun as EG
from test_calo_entry import DZ, FRONT_LOCAL, INNER_R, OUTER_R, _library


def _draw(n=4000, seed=3, **kw):
    geo = CE.disk_geometry(_library())                   # nominal toy library, placed at the extracted detector
    return geo, EG.draw(geo, n, np.random.default_rng(seed), **kw)


def test_mixture_ranges_and_entries():
    geo, g = _draw()
    assert len(g["pdg"]) == 4000
    assert set(np.unique(g["pdg"])) == {11, -11} and abs((g["pdg"] == -11).mean() - 0.5) < 0.03
    assert set(np.unique(g["disk"])) == {0, 1} and abs((g["disk"] == 1).mean() - 0.5) < 0.03
    assert abs((g["face"] == E.INNER).mean() - 0.3) < 0.03
    assert g["T"].min() >= 5.0 and g["T"].max() <= 60.0 and g["cosine"].min() >= 0.2 and g["cosine"].max() <= 1.0
    p = np.linalg.norm(g["momentum"], axis=1)
    np.testing.assert_allclose(np.hypot(p, CE.ME) - CE.ME, g["T"], rtol=1e-12)
    front, le = g["face"] == E.FRONT, g["local_entry"]
    r = np.hypot(le[:, 0], le[:, 1])
    assert np.all(r[front] >= INNER_R - 1e-9) and np.all(r[front] <= OUTER_R + 1e-9)
    np.testing.assert_allclose(le[front, 2], FRONT_LOCAL)
    np.testing.assert_allclose(r[~front], INNER_R)
    assert np.all(le[~front, 2] >= max(geo.depth[0], FRONT_LOCAL)) and np.all(le[~front, 2] <= geo.depth[1])
    # uniform in area on the front face: the median radius splits the annulus area in two
    assert np.median(r[front]) == pytest.approx(np.sqrt((INNER_R ** 2 + OUTER_R ** 2) / 2), rel=0.03)
    # the start is lead_mm before the face: upstream of the front plane, inside the inner radius
    start = g["start"] - geo.origin[np.searchsorted(geo.ids, g["disk"])]
    np.testing.assert_allclose(start[front, 2], FRONT_LOCAL - 20.0)
    assert np.all(np.hypot(start[~front, 0], start[~front, 1]) < INNER_R)


def test_inner_edge_starts_stay_in_the_hole_at_the_limit():
    """Just inside the refusal bound (lead / cos_min**2 < 2 R) every inner-edge start is still inside the inner
    radius, so no particle crosses disk material before its drawn entry."""
    lead = 0.99 * 2 * INNER_R * 0.2 ** 2
    geo, g = _draw(n=20000, seed=8, inner_fraction=1.0, lead_mm=lead)
    start = g["start"] - geo.origin[np.searchsorted(geo.ids, g["disk"])]
    r = np.hypot(start[:, 0], start[:, 1])
    assert r.max() < INNER_R and r.max() > 0.95 * INNER_R      # the sideways shift does reach toward the wall


def test_gun_respects_the_back_virtual_detector():
    """With back VDs in the library the inner-edge depths stop at the back plane, and S5 still finds every drawn
    entry."""
    lib = _library()
    lib["geometry_vd_id"] = np.append(lib["geometry_vd_id"], [74, 76])
    lib["geometry_vd_position_z"] = np.append(lib["geometry_vd_position_z"], [-FRONT_LOCAL, DZ - FRONT_LOCAL])
    geo = CE.disk_geometry(lib)
    g = EG.draw(geo, 3000, np.random.default_rng(9), inner_fraction=1.0)
    lz = g["local_entry"][:, 2]
    assert lz.min() >= FRONT_LOCAL and lz.max() <= -FRONT_LOCAL and lz.max() > 0.9 * -FRONT_LOCAL
    ent, missed = _s5(g, geo)
    assert missed == 0 and np.all(ent.face == E.INNER)
    np.testing.assert_allclose(ent[["lx", "ly", "lz"]].to_numpy(), g["local_entry"], atol=1e-6)


def _s5(g, geo):
    f = pd.DataFrame(g["start"], columns=["x", "y", "z"])
    f[["px", "py", "pz"]] = g["momentum"]
    f["t"], f["status"], f["run"], f["subrun"] = 0.0, 0, 1, 1
    f["event"], f["stop"], f["pdg"] = np.arange(1, len(f) + 1), np.arange(len(f)), g["pdg"]
    return CE.entrants_from_tracker(f, geo, np.random.default_rng(0), loss=lambda rng, m, p, L: 0.0 * L)


def test_every_particle_first_enters_its_drawn_face_under_s5():
    """S5's own first-entry rule, from each start, finds the drawn disk, face and entry point: the gun fills the
    library cells that S5's entrants query."""
    geo, g = _draw(n=2000, seed=5)
    ent, missed = _s5(g, geo)
    assert missed == 0 and len(ent) == len(g["pdg"])
    np.testing.assert_array_equal(ent.disk, g["disk"])
    np.testing.assert_array_equal(ent.face, g["face"])
    np.testing.assert_allclose(ent[["lx", "ly", "lz"]].to_numpy(), g["local_entry"], atol=1e-6)
    np.testing.assert_allclose(ent.T_entry, g["T"], rtol=1e-12)


def test_list_and_genconfig(tmp_path):
    _, g = _draw(n=5, seed=1)
    path = tmp_path / "gun.txt"
    assert EG.write_list(g, path, first_event=101) == 5
    rows = [line.split() for line in path.read_text().splitlines()]
    assert all(len(r) == 12 for r in rows)
    a = np.array([[float(v) for v in r[:7]] for r in rows])
    np.testing.assert_array_equal(a[:, :3], g["start"])
    np.testing.assert_array_equal(a[:, 3:6], g["momentum"])
    assert a[:, 6].tolist() == [0.0] * 5
    assert [int(r[7]) for r in rows] == g["pdg"].tolist() and [int(r[8]) for r in rows] == [101, 102, 103, 104, 105]
    assert [r[9:] for r in rows] == [["1", "0", "1"]] * 5
    cfg = EG.genconfig("/abs/gun.txt")
    cfg.encode("ascii")                                  # SimpleConfig and fhicl reject non-ASCII bytes
    assert "geom_common_extracted" in cfg                # the frame the positions are in
    for line in ("bool fromG4BLFile.do = true;", 'string fromG4BLFile.filename = "/abs/gun.txt";',
                 "double fromG4BLFile.mean = -1;", "bool fromG4BLFile.targetFrame = false;",
                 "vector<double> fromG4BLFile.g4beamlineOrigin = { 0., 0., 0. };"):
        assert line in cfg.splitlines()


def test_bad_arguments():
    geo = CE.disk_geometry(_library())
    for n, kw in ((10, dict(t_range=(0.0, 60.0))), (10, dict(t_range=(60.0, 5.0))), (10, dict(inner_fraction=1.5)),
                  (10, dict(cos_min=1.0)), (10, dict(cos_min=0.0)), (10, dict(lead_mm=-1.0)),
                  (10, dict(positron_fraction=-0.1)), (0, {})):
        with pytest.raises(ValueError):
            EG.draw(geo, n, np.random.default_rng(0), **kw)
    # inner-edge starts that could reach the disk: lead / cos_min**2 >= 2 R (toy R 340 mm)
    for kw in (dict(cos_min=0.15), dict(lead_mm=30.0)):
        with pytest.raises(ValueError, match="inside|could lie in the disk"):
            EG.draw(geo, 10, np.random.default_rng(0), **kw)
    EG.draw(geo, 10, np.random.default_rng(0), cos_min=0.15, inner_fraction=0.0)       # front face only: allowed
    # an inner-edge range that is empty (depth bins ending before the front plane)
    lib = _library()
    lib["bins_inner_depth"] = np.array([-300.0, -200.0, -150.0])
    with pytest.raises(ValueError, match="empty inner-edge range"):
        EG.draw(CE.disk_geometry(lib), 10, np.random.default_rng(0))


def test_cli(tmp_path, monkeypatch):
    lib = tmp_path / "lib.npz"
    monkeypatch.setattr(E, "load", lambda path: (_library(), {}) if str(path) == str(lib) else 1 / 0)
    args = ["epm-gun", "--calo-library", str(lib), "--events", "300", "--seed", "7", "--first-event", "11",
            "--out-list", str(tmp_path / "gun.txt"), "--genconfig", str(tmp_path / "gen.txt"),
            "--summary", str(tmp_path / "s.json")]
    M.main(args)
    s = json.loads((tmp_path / "s.json").read_text())
    assert s["particles"] == 300 and s["detector"] == "extracted" and s["first_event"] == 11
    assert sum(v for k, v in s.items() if k.startswith(("e-_disk", "e+_disk"))) == 300
    np.testing.assert_allclose(np.array(s["disk_origin"])[:, 2], [14000.0, 14000.0 + DZ])
    assert str(tmp_path / "gun.txt") in (tmp_path / "gen.txt").read_text()
    lines = (tmp_path / "gun.txt").read_text().splitlines()
    assert len(lines) == 300 and lines[0].split()[8] == "11"
    M.main(args[:-6] + ["--out-list", str(tmp_path / "gun2.txt"), "--genconfig", str(tmp_path / "gen2.txt"),
                        "--summary", str(tmp_path / "s2.json")])
    assert (tmp_path / "gun2.txt").read_text() == (tmp_path / "gun.txt").read_text()     # same seed, same list


def _moved(lib, dz):
    return dict(lib, geometry_disk_origin_z=lib["geometry_disk_origin_z"] + dz,
                geometry_vd_position_z=lib["geometry_vd_position_z"] + dz)


def test_extracted_frame_library_is_not_moved_again():
    nominal = _moved(_library(), 11842.0)                  # the toy disks where the nominal calorimeter is
    ext = _moved(nominal, 14000.0)                          # and exported at the extracted detector
    assert CE.library_frame(np.column_stack([nominal["geometry_disk_origin_" + a] for a in "xyz"])) == "nominal"
    assert CE.library_frame(np.column_stack([ext["geometry_disk_origin_" + a] for a in "xyz"])) == "extracted"
    a, b = CE.disk_geometry(nominal), CE.disk_geometry(ext)                      # both at W11's extracted detector
    np.testing.assert_allclose(a.origin, b.origin)
    np.testing.assert_allclose(a.front, b.front)
    np.testing.assert_allclose(b.shift, 0.0)
    np.testing.assert_allclose(CE.disk_geometry(ext, shift="nominal").origin, CE.disk_geometry(nominal, "nominal").origin)
    mixed = dict(nominal, geometry_disk_origin_z=np.array([0.0, 20000.0]))
    with pytest.raises(ValueError, match="neither"):
        CE.disk_geometry(mixed)


def test_photon_fraction_adds_photons_last():
    """photon_fraction 0 draws exactly as before; 0.3 turns ~30 % into photons (pdg 22, |p| = T) and leaves every
    other drawn quantity as it was (the photons are drawn last); the summary counts them."""
    _, a = _draw()
    _, b = _draw(photon_fraction=0.0)
    _, c = _draw(photon_fraction=0.3)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    gam = c["pdg"] == 22
    assert abs(gam.mean() - 0.3) < 0.03
    np.testing.assert_array_equal(c["pdg"][~gam], a["pdg"][~gam])
    for k in ("T", "disk", "face", "entry", "start", "direction"):
        np.testing.assert_array_equal(c[k], a[k])
    np.testing.assert_allclose(np.linalg.norm(c["momentum"][gam], axis=1), c["T"][gam], rtol=1e-12)
    np.testing.assert_array_equal(c["momentum"][~gam], a["momentum"][~gam])
    s = EG.summary(c)
    assert sum(v for k, v in s.items() if k.startswith("gamma_")) == int(gam.sum())
    with pytest.raises(ValueError):
        _draw(photon_fraction=1.5)
