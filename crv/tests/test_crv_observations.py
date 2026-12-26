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
        (0, 10, 10.0, nom[2] + 1.0, 0, -1),      # two in the window: ambiguous (seen, the earliest kept)
        (0, 10, 11.0, nom[2] - 1.0, 0, 0),
        (0, 11, 10.0, nom[3] + 30.0, 0, -1),     # out of the window: miss
        (0, 11, 10.0, nom[3], 1, -1),            # a later pulse: not used
        (0, 20, 12.0, nom[4], 0, -1),            # T1, unclustered: seen
    ], dtype)
    present, status = _masks(geom)
    r = co.sipm_rows(geom, _line(dtype), pulses, present, status, **KW)
    np.testing.assert_array_equal(r["channel"], [8, 9, 10, 11, 20, 21, 22, 23])
    np.testing.assert_array_equal(r["sector"], ["EX"] * 4 + ["T1"] * 4)
    np.testing.assert_array_equal(r["seen"], [1, 0, 1, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(r["ambiguous"], [0, 0, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(r["n_window"], [1, 0, 2, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(r["eligible"], ~r["ambiguous"])
    assert r["pe"][2] == 11.0 and r["time_ns"][2] == float(pulses["p_time"][3])
    np.testing.assert_array_equal(r["calibrated"], True)
    np.testing.assert_array_equal(r["in_seed"], False)
    np.testing.assert_array_equal(r["t0_ok"], True)
    np.testing.assert_allclose(r["channel_delay_ns"], 5.0)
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


def test_sipm_rows_status_present_uncalibrated():
    geom = _geometry()
    present, status = _masks(geom)
    present[10] = False
    status[9] = 0b100
    status[11] = 0b1000          # bit 3 does not disable a channel
    uncal = np.zeros(24, bool)
    uncal[8] = True              # no CRVSiPM / CRVTime entry
    nom = _nominal()
    pulses = _pulses([(0, 9, 10.0, nom[1], 0, -1), (0, 8, 10.0, nom[0], 0, -1)], np.float64)
    r = co.sipm_rows(geom, _line(np.float64), pulses, present, status, uncalibrated=uncal, **KW)
    np.testing.assert_array_equal(r["eligible"][:4], [False, False, False, True])
    np.testing.assert_array_equal(r["calibrated"][:4], [False, True, True, True])
    assert not r["seen"][:2].any()                # a disabled channel is never matched


def test_frame_check_refuses_wrong_origin_and_delay():
    geom = _geometry()
    present, status = _masks(geom)
    nom = _nominal()
    pulses = _pulses([(0, c, 10.0, nom[i], 0, -1) for i, c in enumerate([8, 9, 10, 11, 20, 21, 22, 23])],
                     np.float64)
    r = co.sipm_rows(geom, _line(np.float64), pulses, present, status, **KW)
    assert co.check_frame(r, 1) == 1.0
    # a v04-frame line read with the v05/v06 origin moves 1236 mm in z: off the layer, no crossed row
    r2 = co.sipm_rows(geom, _line(np.float64), pulses, present, status, **dict(KW, detector_z0_mm=22935.0))
    assert not (r2["sector"] == "EX").any()
    r2 = co.sipm_rows(geom, _line(np.float64, z0=Z0 - 22935.0), pulses, present, status,
                      **dict(KW, detector_z0_mm=22935.0))
    np.testing.assert_array_equal(r2["channel"], r["channel"])   # the line's own frame: the same bars
    r3 = co.sipm_rows(geom, _line(np.float64, z0=1236.0), pulses, present, status, **KW)
    with pytest.raises(ValueError, match="detector_z0_mm"):
        co.check_frame(r3, 1)
    # a wrong delay turns every row into a miss
    r4 = co.sipm_rows(geom, _line(np.float64), pulses, present, status, **dict(KW, delay_ns=40.0))
    with pytest.raises(ValueError, match="only 0%"):
        co.check_frame(r4, 1)
    assert np.isnan(co.check_frame(r4, 0))


def test_rows_cli_requires_frame_and_delay():
    with pytest.raises(SystemExit):
        co.main(["rows", "l.npz", "c.txt", "k.csv", "o.npz", "--delay-ns", "0"])
    with pytest.raises(SystemExit):
        co.main(["rows", "l.npz", "c.txt", "k.csv", "o.npz", "--detector-z0-mm", "24171"])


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
    with pytest.raises(ValueError, match="delay_group"):
        co.sipm_rows(geom, _line(np.float64), pulses, present, status, allow_clustered_only=True,
                     delay_group=np.array([1]), **KW)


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
    np.testing.assert_array_equal(np.isfinite(r["chord_in_mm"]).all(1), r["dbar"] == 0)   # no chord off the line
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
    # each row's line time from the other sector: EX rows from the T1 pulse, T1 rows from the two EX pulses
    r = co.sipm_rows(geom, late, pulses, present, status, t0_from_pulses=True, t0_window_ns=50.0, t0_min_pulses=1,
                     **KW)
    tol = dict(atol=1e-4) if dtype == np.float32 else dict(atol=1e-9)
    np.testing.assert_allclose(r["t0_shift_ns"], -15.0, **tol)
    np.testing.assert_array_equal(r["t0_pulses"], [1] * 4 + [2] * 4)
    np.testing.assert_array_equal(r["seen"], [1, 1, 0, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(r["nominal_time_ns"], nom, **tol)
    # with the default minimum (3 other-sector rows) no row has a profiled time: none eligible, none matched
    r = co.sipm_rows(geom, late, pulses, present, status, t0_from_pulses=True, **KW)
    assert not r["t0_ok"].any() and not r["eligible"].any() and not r["seen"].any()


@pytest.mark.parametrize("dtype", DTYPES)
def test_t0_profile_never_uses_the_rows_own_pulse(dtype):
    geom = _geometry()
    present, status = _masks(geom)
    nom = _nominal()
    # every pulse on time except EX channel 8, 15 ns late: its window is centred by the T1 pulses, so it is a miss;
    # the T1 rows' time is the median of the four EX pulses (one late), so they stay seen
    pulses = _pulses([(0, c, 10.0, nom[i] + (15.0 if c == 8 else 0.0), 0, -1)
                      for i, c in enumerate([8, 9, 10, 11, 20, 21, 22, 23])], dtype)
    r = co.sipm_rows(geom, _line(dtype), pulses, present, status, t0_from_pulses=True, **KW)
    tol = dict(atol=1e-4) if dtype == np.float32 else dict(atol=1e-9)
    np.testing.assert_allclose(r["t0_shift_ns"], 0.0, **tol)
    np.testing.assert_array_equal(r["t0_pulses"], 4)
    np.testing.assert_array_equal(r["seen"], [0, 1, 1, 1, 1, 1, 1, 1])
    # EX pulses alone: no other sector times the EX rows, so none is eligible (a lone pulse is never self-centred)
    ex_only = {k: v[:4] for k, v in pulses.items()}
    r = co.sipm_rows(geom, _line(dtype), ex_only, present, status, t0_from_pulses=True, t0_min_pulses=1, **KW)
    assert not r["eligible"][:4].any() and not r["seen"][:4].any()


def test_channel_delays():
    rows = dict(channel=np.array([0, 0, 0, 1, 2, 2]), sector=np.array(["EX", "EX", "EX", "EX", "T1", "T1"]),
                seen=np.ones(6, bool), eligible=np.ones(6, bool), nominal_time_ns=np.zeros(6),
                time_ns=np.array([1., 2., 3., 10., 5., 7.]))
    # channel 0 its own median, 1 too few rows (its sector's median), 2 its own, 3 never in a row (global median)
    np.testing.assert_allclose(co.channel_delays(rows, 4, base_delay_ns=1.0, min_seen=2), [3.0, 3.5, 7.0, 5.0])
    np.testing.assert_allclose(co.channel_delays(rows, 4, min_seen=2, by_sector=False), [2.0, 4.0, 6.0, 4.0])
    # restricted to a subset of the rows (a cross-fit)
    np.testing.assert_allclose(co.channel_delays(rows, 4, min_seen=1, by_sector=False,
                                                 use=np.array([1, 0, 0, 1, 1, 0], bool)), [1.0, 10.0, 5.0, 5.0])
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
    # one delay row per line group: the line picks the fitted row, the other row misses
    two = np.stack([np.full(24, 5.0), delay])
    r = co.sipm_rows(geom, _line(dtype), pulses, present, status, delay_group=np.array([1]),
                     **dict(KW, time_window_ns=1.0, delay_ns=two))
    assert r["seen"].all()
    np.testing.assert_allclose(r["channel_delay_ns"], 5.0 + offsets, atol=1e-4)
    r = co.sipm_rows(geom, _line(dtype), pulses, present, status, delay_group=np.array([0]),
                     **dict(KW, time_window_ns=1.0, delay_ns=two))
    assert not r["seen"].any()


@pytest.mark.parametrize("dtype", DTYPES)
def test_channel_delays_with_profiled_line_time(dtype):
    # sector offsets (EX +12 ns, T1 -3 ns) and a line time profiled from the other sector: the delays are taken
    # against the line's own time, so the second pass (profile again, delays applied) centres every window
    geom = _geometry()
    present, status = _masks(geom)
    nom = _nominal()
    offsets = np.array([12.0] * 4 + [-3.0] * 4)
    pulses = _pulses([(0, c, 10.0, nom[i] + offsets[i], 0, -1)
                      for i, c in enumerate([8, 9, 10, 11, 20, 21, 22, 23])], dtype)
    kw = dict(KW, t0_from_pulses=True, t0_min_pulses=1)
    wide = co.sipm_rows(geom, _line(dtype), pulses, present, status, **dict(kw, time_window_ns=40.0))
    assert wide["seen"].all()
    delay = co.channel_delays(wide, 24, base_delay_ns=5.0, min_seen=1)
    np.testing.assert_allclose(delay[[8, 20]], [17.0, 2.0], atol=1e-4)
    r = co.sipm_rows(geom, _line(dtype), pulses, present, status, **dict(kw, time_window_ns=1.0, delay_ns=delay))
    assert r["seen"].all()
    np.testing.assert_allclose(r["t0_shift_ns"], 0.0, atol=1e-4)


def test_flag_dead_periods():
    rows = dict(channel=np.array([0] * 25 + [1] * 25 + [2] * 5), eligible=np.ones(55, bool),
                seen=np.r_[np.zeros(25, bool), np.ones(25, bool), np.zeros(5, bool)])
    period = np.zeros(55, np.int64)
    period[:5] = 1                                 # channel 0 in period 0: 20 rows, none seen
    assert co.flag_dead_periods(rows, period, min_rows=20) == 1
    np.testing.assert_array_equal(rows["dead_period"], np.r_[np.zeros(5, bool), np.ones(20, bool), np.zeros(30, bool)])
    np.testing.assert_array_equal(rows["eligible"], ~rows["dead_period"])  # channel 2: too few rows to call dead


# ---------------------------------------------------------------------------------------------------------------
# CRV-only dump (crvline's fit replaced by a fixed per-event result)

_FIT = dict(okz=[True, True, True], okx=[True, False, True], x0=[1., 2., 3.], z0=[10., 20., 30.],
            sx=[0.1, 0.2, 0.3], sz=[0.01, 0.02, 0.03], chi2z=[1., 2., 3.], nz=[4, 4, 4], chi2x=[1., 1., 1.],
            nx=[3, 0, 3])
_HITS = dict(slot=[0, 0, 1, 0], evt=[0, 0, 0, 1], pe=[10., 30., 50., 20.], time=[100., 104., 0., 200.])
_CHOSEN = {0: [0, 0, -1], 1: [1, -1, -1], 2: [-1, -1, -1], 3: [-1, -1, -1]}
_PULSES = {"barId": [[10, 10, 300, 300], [20], [30]], "SiPMId": [[0, 1, 2, 3], [1], [0]],
           "PEs": [[10., 11., 12., 13.], [9.], [5.]], "time": [[101., 150., 110., 95.], [205.], [0.]],
           "sequenceIndex": [[0, 0, 0, 1], [0], [0]], "crvHitIndex": [[0, 0, -1, 1], [-1], [-1]],
           "pulseHeight": [[1., 2., 3., 4.], [5.], [6.]], "pulseBeta": [[10., 11., 12., 13.], [14.], [15.]],
           "pulseFitChi2": [[0.5, 0.6, 0.7, 0.8], [0.9], [1.0]]}


class _Branch:
    def __init__(self, v):
        self.v = np.asarray(v)

    def array(self, entry_start=0, entry_stop=None, library="np"):
        return self.v[entry_start:entry_stop]


# crvdigis. (one entry per ADC sample), event 0: channel 40 (bar 10, SiPM 0) at 87.5-125 ns holds the 101 ns pulse,
# a later channel-40 digi at 300 ns, channel 1202 (bar 300, SiPM 2) at 100-125 ns holds the 110 ns pulse, channel 41
# holds only the out-of-time 150 ns pulse (kept, unmatched: it overlaps the widened window); channel 1203 has no digi.
# Event 1: channel 81 at 200-212.5 ns.
_DIGIS = {"barId": [[10] * 6 + [300] * 3 + [10] * 3, [20, 20], []],
          "SiPMId": [[0] * 6 + [2] * 3 + [1] * 3, [1, 1], []],
          "time": [[87.5, 100., 112.5, 125., 300., 312.5, 100., 112.5, 125., 137.5, 150., 162.5], [200., 212.5], []],
          "adc": [[100., 140., 180., 120., 101., 99., 100., 200., 150., 100., 130., 110.], [100., 160.], []],
          "ROC": [[1] * 12, [1, 1], []], "FEB": [[2] * 6 + [7] * 3 + [2] * 3, [3, 3], []],
          "FEBchannel": [[40] * 6 + [10] * 3 + [41] * 3, [17, 17], []]}


class _Tree:
    num_entries = 3

    def __init__(self, hit_index=True, digis=False, adc=None):
        self.pulses = {f"crvpulses.{k}": v for k, v in _PULSES.items() if hit_index or k != "crvHitIndex"}
        self.ids = {"evtinfo.run": [5, 5, 5], "evtinfo.subrun": [2, 2, 2], "evtinfo.event": [40, 41, 42]}
        self.digis = {f"crvdigis.{k}": v for k, v in dict(_DIGIS, **({"adc": adc} if adc else {})).items()} \
            if digis else {}

    def keys(self, recursive=True):
        return [*self.pulses, *self.ids, *self.digis]

    def __getitem__(self, key):
        return _Branch(self.ids[key])

    def arrays(self, branches, entry_start=0, entry_stop=None):
        if branches is crvline.COINC_BR:
            return ak.Array({"entry": np.arange(entry_start, entry_stop)})
        if branches is co.DIGI_BR:
            return ak.Array({k: v[entry_start:entry_stop] for k, v in self.digis.items()})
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


@pytest.mark.parametrize("chunk", [50_000, 2, 1])
def test_crvonly_dump_digis(fake_crvline, chunk):
    out = co.crvonly_dump(_Tree(digis=True), window_ns=40.0, chunk=chunk, digis=True)
    np.testing.assert_array_equal(out["p_channel"], [40, 1202, 1203])
    np.testing.assert_array_equal(out["p_digi"], [0, 1, -1])
    np.testing.assert_allclose(out["p_digi_dt"][:2], [13.5, 10.0])
    assert np.isnan(out["p_digi_dt"][2])
    np.testing.assert_array_equal(out["p_digi_ncand"], [1, 1, 0])
    np.testing.assert_allclose(out["p_height"], [1.0, 3.0, 4.0])
    np.testing.assert_allclose(out["p_beta"], [10.0, 12.0, 13.0])
    np.testing.assert_allclose(out["p_fitchi2"], [0.5, 0.7, 0.8])
    # the 300 ns channel-40 digi is outside the widened window; the channel-41 digi is inside, unmatched
    np.testing.assert_array_equal(out["d_line"], [0, 0, 0])
    np.testing.assert_array_equal(out["d_channel"], [40, 1202, 41])
    np.testing.assert_array_equal(out["d_matched"], [True, True, False])
    np.testing.assert_array_equal(out["d_roc"], [1, 1, 1])
    np.testing.assert_array_equal(out["d_feb"], [2, 7, 2])
    np.testing.assert_array_equal(out["d_febch"], [40, 10, 41])
    np.testing.assert_allclose(out["d_t0"], [87.5, 100.0, 137.5])
    np.testing.assert_array_equal(out["d_len"], [4, 3, 3])
    np.testing.assert_array_equal(out["d_first"], [0, 4, 7])
    np.testing.assert_array_equal(out["d_adc"], [100, 140, 180, 120, 100, 200, 150, 100, 130, 110])
    assert out["d_adc"].dtype == np.int16 and out["p_digi_dt"].dtype == np.float32
    assert out["d_matched"].dtype == np.bool_ and out["d_feb"].dtype == np.int16
    assert int(out["n_digi_samples_kept_events"]) == 12 and int(out["n_pulses_ambiguous_digi"]) == 0
    assert float(out["digi_period_ns"]) == 12.5
    # the old outputs are unchanged by --digis
    ref = co.crvonly_dump(_Tree(), window_ns=40.0, chunk=chunk)
    for k in ref:
        np.testing.assert_array_equal(out[k], ref[k])
    assert "p_digi" not in ref and "d_adc" not in ref and "p_height" not in ref


def test_crvonly_dump_digis_2d_offsets_and_errors(fake_crvline):
    out = co.crvonly_dump(_Tree(digis=True), window_ns=40.0, require_3d=False, chunk=1, digis=True)
    np.testing.assert_array_equal(out["p_digi"], [0, 1, -1, 3])          # event 1's digi is the fourth, own chunk
    np.testing.assert_array_equal(out["d_line"], [0, 0, 0, 1])
    np.testing.assert_array_equal(out["d_first"], [0, 4, 7, 10])
    np.testing.assert_array_equal(out["d_adc"][out["d_first"][3]:], [100, 160])
    with pytest.raises(KeyError, match="fillDigis"):
        co.crvonly_dump(_Tree(), digis=True)
    bad = [[x + 0.5 for x in _DIGIS["adc"][0]], _DIGIS["adc"][1], []]
    with pytest.raises(ValueError, match="int16"):
        co.crvonly_dump(_Tree(digis=True, adc=bad), digis=True)


def test_crvonly_dump_digis_nothing_kept_keeps_dtypes(fake_crvline):
    out = co.crvonly_dump(_Tree(digis=True), window_ns=40.0, digis=True, entry_stop=0)
    assert len(out["d_adc"]) == 0 and out["d_adc"].dtype == np.int16 and out["p_digi"].dtype == np.int64


@pytest.mark.parametrize("dtype", DTYPES)
def test_split_digis(dtype):
    base = 1.0e5                                   # large times: the float32 step must still be one period
    t = base + np.array([0, 12.5, 25, 100, 112.5, 112.5, 125, 0, 12.5, 25, 37.5, 50], dtype)
    ch = np.array([5, 5, 5, 5, 5, 6, 6, 7, 7, 7, 7, 7])
    evt = np.array([0] * 7 + [1] * 5)
    first, n = co.split_digis(evt, ch, t.astype(dtype))
    np.testing.assert_array_equal(first, [0, 3, 5, 7])                     # gap, channel change, event change
    np.testing.assert_array_equal(n, [3, 2, 2, 5])                         # contiguous digis of one SiPM merge
    f0, n0 = co.split_digis(np.zeros(0, int), np.zeros(0, int), np.zeros(0, dtype))
    assert len(f0) == 0 and len(n0) == 0
    with pytest.raises(ValueError):
        co.split_digis(evt[:-1], ch, t)


@pytest.mark.parametrize("dtype", DTYPES)
def test_match_pulses_to_digis(dtype):
    # channel 3: digis [0, 50) and [60, 110); channel 4: [0, 25)
    d = dict(d_evt=[0, 0, 0], d_channel=[3, 3, 4], d_t0=np.array([0., 60., 0.], dtype), d_len=[4, 4, 2])
    pt = np.array([54., 200., -20., 70., 10., 10.], dtype)
    pc = [3, 3, 3, 3, 4, 9]
    j, nc = co.match_pulses_to_digis([0] * 6, pc, pt, **d)
    np.testing.assert_array_equal(j, [0, -1, 0, 1, 2, -1])                 # nearest span; too far; offset; inside
    np.testing.assert_array_equal(nc, [2, 0, 1, 2, 1, 0])
    d2 = dict(d_evt=[0, 0], d_channel=[3, 3], d_t0=np.array([0., 60.], dtype), d_len=[4, 2])   # [0, 50), [60, 85)
    j2, _ = co.match_pulses_to_digis([0], [3], np.array([55.], dtype), **d2)
    np.testing.assert_array_equal(j2, [1])                                 # equal distance 5: nearer centre (72.5)
    j3, _ = co.match_pulses_to_digis([1], [3], np.array([10.], dtype), **d)
    np.testing.assert_array_equal(j3, [-1])                                # another event
    j4, _ = co.match_pulses_to_digis([0], [3], np.array([54.], dtype), **d, max_dt_ns=3.0)
    np.testing.assert_array_equal(j4, [-1])


# ---------------------------------------------------------------------------------------------------------------
# Self-tagging: seed flags and leave-one-out rows

def _stack_geometry():
    # EX: four layers (y 100..160) of five bars stacked in z (width 52 mm), length along x; T1: two layers (y 2000,
    # 2020) of five bars stacked in x, length along z. Bar index = 5 x layer-group + k.
    centres, sector, layer, axes, half = [], [], [], [], []
    for lay in range(4):
        for k in range(5):
            centres.append([-3904, 100 + 20 * lay, Z0 + 52 * (k - 2)]), sector.append(0), layer.append(lay)
            axes.append([1, 2, 0]), half.append([500., 10., 26.])
    for lay in range(2):
        for k in range(5):
            centres.append([-3904 + 52 * (k - 2), 2000 + 20 * lay, Z0]), sector.append(1), layer.append(lay)
            axes.append([1, 0, 2]), half.append([26., 10., 500.])
    n = len(centres)
    return CRVGeometry(["EX", "T1"], np.array(sector), np.zeros(n, int), np.array(layer), np.arange(n),
                       np.array(centres, float), np.array(half), np.array(axes))


LOO_KW = dict(KW, speed_mm_ns=crvline.V_FIBER, delay_ns=5.0)


def _stack_event(dtype):
    """A slanted line through bar 2 of every layer and a pulse on time on every crossed channel, all in the seed."""
    geom = _stack_geometry()
    present, status = _masks(geom)
    line = {k: np.array([v], dtype) for k, v in dict(x0=5.0, z0=5.0, t0=50.0, sx=0.005, sz=0.02).items()}
    truth = co.sipm_rows(geom, line, _pulses([], dtype), present, status, **LOO_KW)
    pulses = _pulses([(0, c, 10.0, t, 0, -1) for c, t in zip(truth["channel"], truth["nominal_time_ns"])], dtype)
    pulses["p_chosen"] = np.ones(len(truth["channel"]), bool)
    return geom, present, status, line, pulses, truth


@pytest.mark.parametrize("dtype", DTYPES)
def test_seed_flags(dtype):
    geom, present, status, line, pulses, truth = _stack_event(dtype)
    np.testing.assert_array_equal(truth["channel"] // 4 % 5, 2)
    pulses["p_chosen"][truth["sector"] == "T1"] = False
    r = co.sipm_rows(geom, line, pulses, present, status, **LOO_KW)
    np.testing.assert_array_equal(r["in_seed"], r["sector"] == "EX")
    np.testing.assert_array_equal(r["seed_layers_other"], np.where(r["sector"] == "EX", 3, 0))


@pytest.mark.parametrize("dtype", DTYPES)
def test_seed_refit(dtype):
    geom, present, status, line, pulses, truth = _stack_event(dtype)
    L = co.seed_refit(geom, line, pulses, detector_z0_mm=Z0)
    # z from the EX bar centres (all at z 0), x from the T1 bar centres and the EX end-to-end timing
    assert abs(L["z0"][0]) < 1e-6 and abs(L["sz"][0]) < 1e-9
    x_t1 = L["x0"][0] + L["sx"][0] * 2010.0
    assert abs(x_t1) < 26.0
    _, _, t = co.line_at_y(L, crvline.Y_REF)
    _, _, t_in = co.line_at_y(line, crvline.Y_REF)
    np.testing.assert_allclose(t, t_in, rtol=1e-6)
    # without the x-stacked sector there is no x line: no rows
    pulses["p_chosen"][truth["sector"] == "T1"] = False
    assert np.isnan(co.seed_refit(geom, line, pulses, detector_z0_mm=Z0)["x0"]).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_leave_one_out_rows(dtype):
    geom, present, status, line, pulses, truth = _stack_event(dtype)
    r = co.leave_one_out_rows(geom, line, pulses, present, status, **LOO_KW)
    assert bool(r["leave_one_out"])
    np.testing.assert_array_equal(r["channel"], truth["channel"])
    assert r["seen"].all() and r["t0_ok"].all() and r["in_seed"].all()
    np.testing.assert_array_equal(r["seed_layers_other"], np.where(r["sector"] == "EX", 3, 1))
    # the probe's own pulses neither steer its line nor time it: a late EX layer-0 pulse stays a miss
    late = dict(pulses, p_time=np.where(np.isin(pulses["p_channel"], [8]), pulses["p_time"] + 15.0,
                                        pulses["p_time"]).astype(dtype))
    r = co.leave_one_out_rows(geom, line, late, present, status, **LOO_KW)
    assert not r["seen"][r["channel"] == 8].any() and r["seen"][r["channel"] != 8].all()
    with pytest.raises(ValueError, match="p_chosen"):
        co.leave_one_out_rows(geom, line, {k: v for k, v in pulses.items() if k != "p_chosen"}, present, status,
                              **LOO_KW)
