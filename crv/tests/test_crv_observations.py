"""Per-SiPM observation rows of straight lines through the top CRV sectors (crv_observations, stage K1)."""

import awkward as ak
import numpy as np
import pytest

from crvfastsim.geometry import CRVGeometry
from crvfastsim.objective import crv_observations as co
from crvfastsim.objective import crvline

DTYPES = [np.float32, np.float64]
Z0 = 24171.0
KW = dict(detector_z0_mm=Z0, margin_mm=2.0, threshold_pe=5.0, time_window_ns=10.0, speed_mm_ns=200.0, delay_ns=5.0)


def _geometry():
    # EX: one layer of five bars side by side in z (width 52 mm), thickness along y, length along x (half 500 mm);
    # T1: one bar 1900 mm higher. Channel = 4 x bar + SiPM; SiPMs 0, 2 read the low-x end.
    centres = [[-3904, 100, Z0 + 52 * (k - 2)] for k in range(5)] + [[-3904, 2000, Z0]]
    return CRVGeometry(["EX", "T1"], np.array([0] * 5 + [1]), np.zeros(6, int), np.zeros(6, int), np.arange(6),
                       np.array(centres, float), np.tile([500., 10., 26.], (6, 1)), np.tile([1, 2, 0], (6, 1)))


def _line(dtype, *, x0=200.0, z0=0.0, t0=50.0):
    return {k: np.array([v], dtype) for k, v in dict(x0=x0, z0=z0, t0=t0, sx=0.0, sz=0.0).items()}


def _nominal(x0=200.0, t0=50.0):
    """Nominal times of the vertical line's SiPMs (EX bar 2, then the T1 bar) with KW's delay and speed."""
    out = []
    for y in (100.0, 2000.0):
        t_mid = t0 - y / co.C_MM_NS
        out += [t_mid + 5.0 + (500.0 + s * x0) / 200.0 for s in co.SIGN]
    return np.array(out)


def _pulses(rows, dtype):
    return {k: np.array([r[i] for r in rows], dt) for i, (k, dt) in
            enumerate((("p_line", np.int64), ("p_channel", np.int64), ("p_pe", dtype), ("p_time", dtype),
                       ("p_seq", np.int16), ("p_hit", np.int32)))}


def _masks(geom):
    return np.ones(4 * geom.nbars, bool), np.zeros(4 * geom.nbars, np.int64)


# ---------------------------------------------------------------------------------------------------------------
# Lines

@pytest.mark.parametrize("dtype", DTYPES)
def test_lines_to_y0_roundtrip(dtype):
    x, z, t = np.array([10., -30.], dtype), np.array([5., 70.], dtype), np.array([100., 20.], dtype)
    sx, sz = np.array([0.2, -0.1], dtype), np.array([0.05, 0.3], dtype)
    lines = co.lines_to_y0(x, z, t, sx, sz, 4431.0)
    xx, zz, tt = co.line_at_y(lines, 4431.0)
    rtol = 1e-6 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(xx, x, rtol=rtol, atol=1e-3 if dtype == np.float32 else 1e-9)
    np.testing.assert_allclose(zz, z, rtol=rtol, atol=1e-3 if dtype == np.float32 else 1e-9)
    np.testing.assert_allclose(tt, t, rtol=rtol, atol=1e-4 if dtype == np.float32 else 1e-9)
    # the muon goes down: the time at y = 0 is later than at y = 4431
    assert np.all(lines["t0"] > t)


def _association_rows(dtype):
    d0 = np.array([50., 500., 10.]) / np.linalg.norm([50., 500., 10.])
    return dict(
        run=np.array([7, 7, 7]), subrun=np.array([1, 1, 1]), event=np.array([10, 11, 12]),
        x_ev=np.array([0, 0, 2]), x_sector=np.array([0, 1, 0]), x_inbounds=np.array([False, True, True]),
        x_pos=np.array([[100., 500., 10.], [150., 1000., 20.], [0., 300., 0.]], dtype),
        x_dir=np.array([d0, d0, [0., -1., 0.]], dtype), x_time=np.array([10., 8.3, 5.], dtype),
        p_ev=np.array([0, 1, 2, 2]), p_bar=np.array([2, 3, 5, 1]), p_sipm=np.array([0, 1, 2, 3]),
        p_pe=np.array([10., 20., 30., 40.], dtype), p_time=np.array([1., 2., 3., 4.], dtype),
        p_seq=np.array([0, 0, 1, 0]), p_hit=np.array([0, -1, -1, 2]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_lines_from_association(dtype):
    rows = _association_rows(dtype)
    names = ["EX", "T1", "T2"]
    L = co.lines_from_association(rows, sector_names=names)
    np.testing.assert_array_equal(L["event"], [0, 2])
    np.testing.assert_array_equal(L["n_crossings"], [2, 1])
    tol = dict(rtol=1e-5, atol=1e-3) if dtype == np.float32 else dict(rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(L["sx"], [0.1, 0.0], **tol)
    np.testing.assert_allclose(L["sz"], [0.02, 0.0], **tol)
    np.testing.assert_allclose(L["x0"], [50.0, 0.0], **tol)
    np.testing.assert_allclose(L["z0"], [0.0, 0.0], **tol)
    np.testing.assert_allclose(L["t0"][0], 10.0 + 500.0 * np.sqrt(1.0104) / co.C_MM_NS, **tol)
    # in-bounds only: event 0's line comes from its second crossing (the same line, later state)
    L = co.lines_from_association(rows, sector_names=names, inbounds_only=True)
    np.testing.assert_array_equal(L["n_crossings"], [1, 1])
    np.testing.assert_allclose(L["x0"], [50.0, 0.0], **tol)
    np.testing.assert_allclose(L["t0"][0], 8.3 + 1000.0 * np.sqrt(1.0104) / co.C_MM_NS, **tol)
    # sector filter
    L = co.lines_from_association(rows, sectors=("T1",), sector_names=names)
    np.testing.assert_array_equal(L["event"], [0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_association_dump(dtype):
    out = co.association_dump(_association_rows(dtype), ["EX", "T1", "T2"])
    np.testing.assert_array_equal(out["event"], [10, 12])
    np.testing.assert_array_equal(out["run"], [7, 7])
    np.testing.assert_array_equal(out["p_line"], [0, 1, 1])             # event 11 has no line: its pulse is dropped
    np.testing.assert_array_equal(out["p_channel"], [8, 22, 7])
    np.testing.assert_array_equal(out["p_hit"], [0, -1, 2])
    assert out["p_pe"].dtype == np.float32 and out["p_time"].dtype == np.float32
    assert int(out["n_events"]) == 3 and int(out["n_unclustered"]) == 2


# ---------------------------------------------------------------------------------------------------------------
# Rows

@pytest.mark.parametrize("dtype", DTYPES)
def test_sipm_rows_seen_miss_ambiguous(dtype):
    geom = _geometry()
    nom = _nominal()
    pulses = _pulses([
        (0, 8, 10.0, nom[0] + 0.5, 0, 0),        # seen
        (0, 9, 3.0, nom[1], 0, 0),               # below threshold: miss
        (0, 10, 10.0, nom[2] - 1.0, 0, 0),       # two in the window: ambiguous
        (0, 10, 10.0, nom[2] + 1.0, 0, -1),
        (0, 11, 10.0, nom[3] + 30.0, 0, -1),     # out of the window: miss
        (0, 11, 10.0, nom[3], 1, -1),            # a later pulse: not used
        (0, 20, 12.0, nom[4], 0, -1),            # T1, unclustered: seen
    ], dtype)
    present, status = _masks(geom)
    r = co.sipm_rows(geom, _line(dtype), pulses, present, status, **KW)
    np.testing.assert_array_equal(r["channel"], [8, 9, 10, 11, 20, 21, 22, 23])
    np.testing.assert_array_equal(r["sector"], ["EX"] * 4 + ["T1"] * 4)
    np.testing.assert_array_equal(r["seen"], [1, 0, 0, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(r["ambiguous"], [0, 0, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(r["eligible"], ~r["ambiguous"])
    np.testing.assert_array_equal(r["dbar"], 0)
    tol = dict(rtol=1e-6) if dtype == np.float32 else dict(rtol=1e-12)
    np.testing.assert_allclose(r["nominal_time_ns"], nom, **tol)
    assert r["time_ns"][0] == float(pulses["p_time"][0]) and r["pe"][4] == 12.0
    np.testing.assert_allclose(r["path_mm"], 20.0)
    np.testing.assert_allclose(r["distance_mm"], [700, 300, 700, 300] * 2, **tol)
    np.testing.assert_allclose(r["chord_in_mm"][:4, 1], 110.0)          # upper face first
    np.testing.assert_allclose(r["chord_out_mm"][:4, 1], 90.0)
    np.testing.assert_array_equal(r["t0_shift_ns"], 0.0)
    assert str(r["pulse_match"]) == co.PULSE_MATCH


def test_sipm_rows_status_present_and_frame():
    geom = _geometry()
    present, status = _masks(geom)
    present[10] = False
    status[9] = 0b100
    status[11] = 0b1000          # bit 3 does not disable a channel
    nom = _nominal()
    pulses = _pulses([(0, 9, 10.0, nom[1], 0, -1)], np.float64)
    r = co.sipm_rows(geom, _line(np.float64), pulses, present, status, **KW)
    np.testing.assert_array_equal(r["eligible"][:4], [True, False, False, True])
    assert not r["seen"][1]                       # a disabled channel is never matched
    # the same line in a frame with another detector z0
    r2 = co.sipm_rows(geom, _line(np.float64, z0=Z0 - 22935.0), pulses, present, status,
                      **dict(KW, detector_z0_mm=22935.0))
    np.testing.assert_array_equal(r2["channel"], r["channel"])


def test_sipm_rows_refuses_clustered_only_and_bad_inputs():
    geom = _geometry()
    present, status = _masks(geom)
    pulses = _pulses([(0, 8, 10.0, 58.0, 0, 0)], np.float64)
    with pytest.raises(ValueError, match="clustered pulses only"):
        co.sipm_rows(geom, _line(np.float64), pulses, present, status, **KW)
    r = co.sipm_rows(geom, _line(np.float64), pulses, present, status, allow_clustered_only=True, **KW)
    assert r["seen"][0]
    with pytest.raises(ValueError, match="delay_ns"):
        co.sipm_rows(geom, _line(np.float64), pulses, present, status, allow_clustered_only=True,
                     **dict(KW, delay_ns=np.zeros(3)))
    with pytest.raises(ValueError, match="out of range"):
        co.sipm_rows(geom, _line(np.float64), _pulses([(1, 8, 10.0, 58.0, 0, -1)], np.float64), present, status,
                     **KW)
    with pytest.raises(ValueError, match="invalid selection"):
        co.sipm_rows(geom, _line(np.float64), pulses, present, status, **dict(KW, threshold_pe=0.0))


@pytest.mark.parametrize("dtype", DTYPES)
def test_sipm_rows_neighbours(dtype):
    geom = _geometry()
    present, status = _masks(geom)
    nom = _nominal()
    pulses = _pulses([(0, 4, 10.0, nom[0], 0, -1)], dtype)               # bar 1 (z below the crossed bar 2)
    r = co.sipm_rows(geom, _line(dtype), pulses, present, status, neighbours=1, **KW)
    np.testing.assert_array_equal(r["channel"], [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23])
    np.testing.assert_array_equal(r["dbar"], [-1] * 4 + [0] * 4 + [1] * 4 + [0] * 4)
    np.testing.assert_array_equal(r["path_mm"] > 0, r["dbar"] == 0)
    np.testing.assert_array_equal(r["seen"], np.arange(16) == 0)
    tol = dict(rtol=1e-6) if dtype == np.float32 else dict(rtol=1e-12)
    np.testing.assert_allclose(r["nominal_time_ns"][:4], nom[:4], **tol)   # the crossed bar's line position
    assert len(np.unique(r["line"] * 24 + r["channel"])) == len(r["channel"])
    # a line on the edge bar has a neighbour on one side only
    r = co.sipm_rows(geom, _line(dtype, z0=-104.0), pulses, present, status, neighbours=2, **KW)
    np.testing.assert_array_equal(r["dbar"][r["sector"] == "EX"], [0] * 4 + [1] * 4 + [2] * 4)


@pytest.mark.parametrize("dtype", DTYPES)
def test_sipm_rows_t0_from_pulses(dtype):
    geom = _geometry()
    present, status = _masks(geom)
    nom = _nominal()
    pulses = _pulses([(0, 8, 10.0, nom[0], 0, -1), (0, 9, 10.0, nom[1], 0, -1), (0, 20, 10.0, nom[4], 0, -1)], dtype)
    late = _line(dtype, t0=65.0)                                          # the seed time is 15 ns late
    r = co.sipm_rows(geom, late, pulses, present, status, **KW)
    assert not r["seen"].any()
    r = co.sipm_rows(geom, late, pulses, present, status, t0_from_pulses=True, t0_window_ns=50.0, **KW)
    tol = dict(atol=1e-4) if dtype == np.float32 else dict(atol=1e-9)
    np.testing.assert_allclose(r["t0_shift_ns"], -15.0, **tol)
    np.testing.assert_array_equal(r["t0_pulses"], 3)
    np.testing.assert_array_equal(r["seen"], [1, 1, 0, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(r["nominal_time_ns"], nom, **tol)


def test_channel_delays():
    rows = dict(channel=np.array([0, 0, 0, 1, 2, 2]), sector=np.array(["EX", "EX", "EX", "EX", "T1", "T1"]),
                seen=np.ones(6, bool), eligible=np.ones(6, bool), nominal_time_ns=np.zeros(6),
                time_ns=np.array([1., 2., 3., 10., 5., 7.]))
    # channel 0 its own median, 1 too few rows (its sector's median), 2 its own, 3 never in a row (global median)
    np.testing.assert_allclose(co.channel_delays(rows, 4, base_delay_ns=1.0, min_seen=2), [3.0, 3.5, 7.0, 5.0])
    np.testing.assert_allclose(co.channel_delays(rows, 4, min_seen=2, by_sector=False), [2.0, 4.0, 6.0, 4.0])
    rows["seen"][:] = False
    np.testing.assert_allclose(co.channel_delays(rows, 4, base_delay_ns=2.0), 2.0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_channel_delays_two_pass(dtype):
    geom = _geometry()
    present, status = _masks(geom)
    nom = _nominal()
    offsets = np.array([12.0, 12.0, 12.0, 12.0, -3.0, -3.0, -3.0, -3.0])   # EX +12 ns, T1 -3 ns
    pulses = _pulses([(0, c, 10.0, nom[i] + offsets[i], 0, -1)
                      for i, c in enumerate([8, 9, 10, 11, 20, 21, 22, 23])], dtype)
    wide = co.sipm_rows(geom, _line(dtype), pulses, present, status, **dict(KW, time_window_ns=40.0))
    delay = co.channel_delays(wide, 24, base_delay_ns=5.0, min_seen=1)
    r = co.sipm_rows(geom, _line(dtype), pulses, present, status, **dict(KW, time_window_ns=1.0, delay_ns=delay))
    assert r["seen"].all()


# ---------------------------------------------------------------------------------------------------------------
# CRV-only dump (crvline's fit replaced by a fixed per-event result)

_FIT = dict(okz=[True, True, True], okx=[True, False, True], x0=[1., 2., 3.], z0=[10., 20., 30.],
            sx=[0.1, 0.2, 0.3], sz=[0.01, 0.02, 0.03], chi2z=[1., 2., 3.], nz=[4, 4, 4], chi2x=[1., 1., 1.],
            nx=[3, 0, 3])
_HITS = dict(slot=[0, 0, 1, 0], evt=[0, 0, 0, 1], pe=[10., 30., 50., 20.], time=[100., 104., 0., 200.])
_CHOSEN = {0: [0, 0, -1], 1: [1, -1, -1], 2: [-1, -1, -1], 3: [-1, -1, -1]}
_PULSES = {"barId": [[10, 10, 300, 300], [20], [30]], "SiPMId": [[0, 1, 2, 3], [1], [0]],
           "PEs": [[10., 11., 12., 13.], [9.], [5.]], "time": [[101., 150., 110., 95.], [205.], [0.]],
           "sequenceIndex": [[0, 0, 0, 1], [0], [0]], "crvHitIndex": [[0, 0, -1, 1], [-1], [-1]]}


class _Branch:
    def __init__(self, v):
        self.v = np.asarray(v)

    def array(self, entry_start=0, entry_stop=None, library="np"):
        return self.v[entry_start:entry_stop]


class _Tree:
    num_entries = 3

    def __init__(self, hit_index=True):
        self.pulses = {f"crvpulses.{k}": v for k, v in _PULSES.items() if hit_index or k != "crvHitIndex"}
        self.ids = {"evtinfo.run": [5, 5, 5], "evtinfo.subrun": [2, 2, 2], "evtinfo.event": [40, 41, 42]}

    def keys(self, recursive=True):
        return [*self.pulses, *self.ids]

    def __getitem__(self, key):
        return _Branch(self.ids[key])

    def arrays(self, branches, entry_start=0, entry_stop=None):
        if branches is crvline.COINC_BR:
            return ak.Array({"entry": np.arange(entry_start, entry_stop)})
        return ak.Array({k: v[entry_start:entry_stop] for k, v in self.pulses.items()})


def _fake_fit(c, p):
    e = ak.to_numpy(c["entry"])
    hits = {k: np.asarray(v) for k, v in _HITS.items()}
    on = np.isin(hits["evt"], e)
    remap = np.full(3, -1)
    remap[e] = np.arange(len(e))
    o = {k: np.asarray(v)[e] for k, v in _FIT.items()}
    o.update(nev=len(e), hit_slot=hits["slot"][on], hit_evt=remap[hits["evt"][on]], hit_pe=hits["pe"][on],
             hit_time=hits["time"][on], feat={"t_EX": np.array([60., 160., np.nan])[e], "pe_EX": np.full(len(e), 40.)},
             has={"T1": np.array([True, False, False])[e], "T2": np.zeros(len(e), bool),
                  co.TAGGER: np.zeros(len(e), bool)})
    return o


def _fake_choose(c):
    e = ak.to_numpy(c["entry"])
    return {s: np.asarray(v)[e] for s, v in _CHOSEN.items()}, None


@pytest.fixture
def fake_crvline(monkeypatch):
    monkeypatch.setattr(crvline, "fit_arrays", _fake_fit)
    monkeypatch.setattr(crvline, "_choose_clusters", _fake_choose)


@pytest.mark.parametrize("chunk", [50_000, 2, 1])
def test_crvonly_dump(fake_crvline, chunk):
    out = co.crvonly_dump(_Tree(), window_ns=40.0, chunk=chunk)
    np.testing.assert_array_equal(out["event"], [40])                    # 1: no x line, 2: no EX hits
    np.testing.assert_array_equal(out["run"], [5])
    np.testing.assert_allclose(out["t_ex"], [103.0])                     # PE-weighted EX cluster time
    np.testing.assert_allclose(out["t_coinc_ex"], [60.0])
    ref = co.lines_to_y0(1.0, 10.0, 103.0, 0.1, 0.01, crvline.Y_REF)
    for k in co.LINE_KEYS:
        np.testing.assert_allclose(out[k], [ref[k]])
    np.testing.assert_array_equal(out["p_line"], [0, 0, 0])              # the 150 ns pulse is out of time
    np.testing.assert_array_equal(out["p_channel"], [40, 1202, 1203])
    np.testing.assert_array_equal(out["p_chosen"], [True, False, True])
    np.testing.assert_array_equal(out["p_seq"], [0, 0, 1])
    assert out["p_pe"].dtype == np.float32 and out["p_time"].dtype == np.float32
    assert int(out["n_events"]) == 3 and int(out["n_unclustered"]) == 3
    np.testing.assert_array_equal(out["has_T1"], [True])


def test_crvonly_dump_2d_and_missing_hit_index(fake_crvline):
    out = co.crvonly_dump(_Tree(), window_ns=40.0, require_3d=False, chunk=2)
    np.testing.assert_array_equal(out["event"], [40, 41])
    assert np.isnan(out["x0"][1]) and np.isnan(out["sx"][1]) and np.isfinite(out["z0"][1])
    np.testing.assert_array_equal(out["p_line"], [0, 0, 0, 1])
    np.testing.assert_array_equal(out["p_channel"][-1], 81)
    with pytest.raises(KeyError, match="crvHitIndex"):
        co.crvonly_dump(_Tree(hit_index=False))
