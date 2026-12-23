"""trkfastsim.digi.hitlib (opt-in approximation tracker_hits=library): the straw symmetry, the helix keys, and the
draw + transfer of a donor's digis (rotation by the symmetry, entry-time shift, TDC window), in float32 and float64."""
import numpy as np
import pytest

from trkfastsim.digi import digitize as D
from trkfastsim.digi import hitlib as HL

AXIS = np.array([-3904.0, 0.0])
BZ = 1.0
LSB = 0.0122           # ns per TDC count (any value: the test only needs consistency)
ETD = 3.0


def _straws(nplanes=2):
    """Toy straw geometry with a 6-fold symmetry: in each plane, NPANELS panels at 2 pi / NPANELS steps with
    NSTRAWS parallel straws; unique-straw rows as digitize.unique_straw."""
    rows = nplanes * D.NPANELS * D.NSTRAWS
    mid = np.zeros((rows, 3))
    sdir = np.zeros((rows, 3))
    for pl in range(nplanes):
        for pa in range(D.NPANELS):
            a = 2 * np.pi * pa / D.NPANELS
            for st in range(D.NSTRAWS):
                us = (pl * D.NPANELS + pa) * D.NSTRAWS + st
                r = 380.0 + 5.0 * st
                mid[us] = [AXIS[0] + r * np.cos(a), AXIS[1] + r * np.sin(a), 100.0 * pl]
                sdir[us] = [-np.sin(a), np.cos(a), 0.0]
    return mid, sdir


def test_symmetry_finds_the_largest_rotation_and_its_permutation():
    mid, sdir = _straws()
    n, perm = HL.symmetry(mid, sdir, AXIS)
    assert n == 6                                   # panels every 60 degrees: the toy is 6-fold
    us = np.arange(len(mid))
    up = us // D.NSTRAWS
    expect = ((up // D.NPANELS) * D.NPANELS + (up % D.NPANELS + 1) % D.NPANELS) * D.NSTRAWS + us % D.NSTRAWS
    assert np.array_equal(perm[1], expect)
    assert np.array_equal(perm[0], us)
    mid2 = mid.copy()
    mid2[0, 0] += 3.0                               # break it: no candidate symmetry
    assert HL.symmetry(mid2, sdir, AXIS)[0] == 1


def _helix_point(rc, alpha, R, phi, lam, pt=90.0):
    c = np.array([np.cos(alpha), np.sin(alpha)]) * rc
    pos = c + R * np.array([np.cos(phi), np.sin(phi)])
    # negative charge in +Bz: the centre is at pos + R (z x p_hat) = pos - R (cos phi, sin phi), so
    # p_hat = (-sin phi, cos phi)
    ph = np.array([-np.sin(phi), np.cos(phi)])
    x = np.array([AXIS[0] + pos[0], AXIS[1] + pos[1], 0.0])
    p = np.array([ph[0] * pt, ph[1] * pt, lam * pt])
    return x, p


def test_helix_keys_recover_the_helix_and_rotate_covariantly():
    pt = 90.0
    R = pt / (HL.C_MM * BZ)
    x, p = _helix_point(120.0, 0.4, R, 1.3, 0.8, pt)
    k = HL.helix_keys(x[None], p[None], AXIS, BZ)
    assert k["R"][0] == pytest.approx(R)
    assert k["rc"][0] == pytest.approx(120.0)
    assert k["alpha"][0] == pytest.approx(0.4)
    assert k["psi"][0] == pytest.approx(1.3 - 0.4)
    assert k["lam"][0] == pytest.approx(0.8)
    x2, p2 = _helix_point(120.0, 0.4 + 2 * np.pi / 3, R, 1.3 + 2 * np.pi / 3, 0.8, pt)
    k2 = HL.helix_keys(x2[None], p2[None], AXIS, BZ)
    for f in ("R", "rc", "psi", "lam", "pm"):
        assert k2[f][0] == pytest.approx(k[f][0])
    assert k2["alpha"][0] == pytest.approx(0.4 + 2 * np.pi / 3)


def _library(rng, n=400, mb=0.0, off=None, delay=None):
    """Toy training run. Off-spill (mb 0): crossing times 50-300 ns after the entry. On-spill (mb > 0): entries over
    several microbunches, step times 0-100 ns after the entry folded modulo mb, crossing = step + delay (default
    5-40 ns), TDC with the straws' time offsets off [NUSTRAWS, 2] (no jitter)."""
    mid, sdir = _straws()
    pt = rng.uniform(70.0, 100.0, n)
    R = pt / (HL.C_MM * BZ)
    xs, ps = zip(*(_helix_point(rng.uniform(0, 200), rng.uniform(-np.pi, np.pi), R[i], rng.uniform(-np.pi, np.pi),
                                rng.uniform(0.5, 1.0), pt[i]) for i in range(n)))
    x, p = np.array(xs), np.array(ps)
    t = rng.uniform(400.0, 600.0, n) if mb <= 0 else rng.uniform(400.0, 6000.0, n)
    has = rng.uniform(size=n) < 0.9
    nd = rng.integers(0, 6, n) * has
    ev = np.repeat(np.arange(n), nd)
    m = len(ev)
    us = rng.integers(0, len(mid), m)
    off = np.zeros((NUS, 2)) if off is None else off
    if mb <= 0:
        t_an = t[ev][:, None] + rng.uniform(50.0, 300.0, (m, 2))
        s_unf = None
    else:
        s_unf = t[ev][:, None] + rng.uniform(0.0, 100.0, (m, 2))
        t_an = np.mod(s_unf, mb) + (rng.uniform(5.0, 40.0, (m, 2)) if delay is None else delay)
    tdc = np.floor((t_an - off[us] + ETD) / LSB).astype(np.int64)
    digis = dict(ev=ev, sid=D.unique_straw_to_sid(us), tdc=tdc, tot=rng.integers(0, 60, (m, 2)),
                 pmp=rng.integers(0, 900, m), adc=rng.integers(100, 800, (m, 15)), t_analog=t_an)
    o = np.lexsort((t_an[:, 0], digis["sid"], ev))      # the digitiser's order: event, StrawId, time
    digis = {k: v[o] for k, v in digis.items()}
    s_unf = None if s_unf is None else s_unf[o]
    digis.update(_tdc_lsb=LSB, _etd=ETD)
    nrow = rng.integers(20, 80, n)
    tab = HL.build(has, x, p, t, nrow, digis, mid, sdir, AXIS, BZ, us_of_sid=D.unique_straw, min_count=4)
    return tab, dict(has=has, x=x, p=p, t=t, nrow=nrow, digis=digis, s_unf=s_unf, off=off)


NUS = 36 * D.NPANELS * D.NSTRAWS
MB = 1695.0


def _cs(**kw):
    """cond_scalars stand-in: no window cut, off-spill, zero offsets and pedestals, no all-hits straws."""
    cs = dict(lsb=LSB, start=0, upper=2 ** 31 - 2, ewend=2 ** 31 - 2, t_search=-1e9, max_tdc=2 ** 31 - 1, max_adc=4095,
              etd=ETD,
              mb=0.0, off=np.zeros((NUS, 2)), ped=np.zeros(NUS, np.int64), ra=np.zeros(NUS, bool))
    cs.update(kw)
    return cs


CS = _cs()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_donor_drawn_by_its_own_helix_gives_back_its_digis(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(3)
    tab, tr = _library(rng)
    dl = HL.to_device(tab, dtype)
    q = np.flatnonzero(tr["has"])[:50]
    draw = jax.jit(HL.sample, static_argnames="k")(dl, jax.random.PRNGKey(1), jnp.asarray(tr["has"][q]),
                                                    jnp.asarray(tr["x"][q], dtype), jnp.asarray(tr["p"][q], dtype),
                                                    jnp.asarray(tr["t"][q], dtype), k=1)
    donors = np.flatnonzero(tr["has"])
    assert np.array_equal(donors[np.asarray(draw["donor"])], q)          # the nearest is itself (k=1)
    assert np.all(np.asarray(draw["rot"]) == 0)
    assert np.array_equal(np.asarray(draw["nrow"]), tr["nrow"][q])
    out = HL.transfer(dl, draw, CS)
    ref_ev = np.concatenate([np.flatnonzero(tr["digis"]["ev"] == e) for e in q])
    assert len(out["ev"]) == len(ref_ev)
    for f in ("sid", "tdc", "tot", "pmp", "adc"):
        assert np.array_equal(out[f], np.asarray(tr["digis"][f])[ref_ev]), f
    tol = 1e-3 if dtype == np.float32 else 1e-6
    np.testing.assert_allclose(out["t_analog"], tr["digis"]["t_analog"][ref_ev], atol=tol)
    assert np.all(out["step"] == -1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_rotated_and_delayed_query_moves_the_donor_digis(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(5)
    tab, tr = _library(rng)
    dl = HL.to_device(tab, dtype)
    nsym = int(tab["nsym"])
    donors = np.flatnonzero(tr["has"])
    q = donors[:40]
    a = 2 * np.pi / nsym
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    xq = (tr["x"][q] - [AXIS[0], AXIS[1], 0]) @ R.T + [AXIS[0], AXIS[1], 0]
    pq = tr["p"][q] @ R.T
    dt_shift = 37.25
    draw = jax.jit(HL.sample, static_argnames="k")(dl, jax.random.PRNGKey(1), jnp.ones(len(q), bool),
                                                    jnp.asarray(xq, dtype), jnp.asarray(pq, dtype),
                                                    jnp.asarray(tr["t"][q] + dt_shift, dtype), k=1)
    assert np.array_equal(donors[np.asarray(draw["donor"])], q)
    assert np.all(np.asarray(draw["rot"]) == 1)
    out = HL.transfer(dl, draw, CS)
    ref = np.concatenate([np.flatnonzero(tr["digis"]["ev"] == e) for e in q])
    perm = tab["perm"][1]
    sid_r = D.unique_straw_to_sid(perm[D.unique_straw(tr["digis"]["sid"][ref])])
    ref = ref[np.lexsort((tr["digis"]["t_analog"][ref, 0], sid_r, tr["digis"]["ev"][ref]))]   # output order
    assert np.all(np.diff(out["ev"]) >= 0)
    assert np.array_equal(D.unique_straw(out["sid"]), perm[D.unique_straw(tr["digis"]["sid"][ref])])
    tol = 2e-2 if dtype == np.float32 else 1e-6
    np.testing.assert_allclose(out["t_analog"], tr["digis"]["t_analog"][ref] + dt_shift, atol=tol)
    expect_tdc = np.floor((tr["digis"]["t_analog"][ref] + dt_shift + ETD) / LSB)
    assert np.abs(out["tdc"] - expect_tdc).max() <= (0 if dtype == np.float64 else 2)
    # the TDC window cuts digis whose moved counts fall outside it
    cut = _cs(upper=int(np.median(out["tdc"][:, 0])))
    out2 = HL.transfer(dl, draw, cut)
    assert 0 < len(out2["ev"]) < len(out["ev"])
    assert np.all(out2["tdc"] < cut["upper"])


def _rotated_query(tr, q, nsym, dt_shift, dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    a = 2 * np.pi / nsym
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    xq = (tr["x"][q] - [AXIS[0], AXIS[1], 0]) @ R.T + [AXIS[0], AXIS[1], 0]
    pq = tr["p"][q] @ R.T
    return dict(has=jnp.ones(len(q), bool), x=jnp.asarray(xq, dtype), p=jnp.asarray(pq, dtype),
                t=jnp.asarray(tr["t"][q] + dt_shift, dtype))


def _draw(dl, qd):
    jax = pytest.importorskip("jax")
    return jax.jit(HL.sample, static_argnames="k")(dl, jax.random.PRNGKey(1), qd["has"], qd["x"], qd["p"], qd["t"], k=1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_on_spill_self_draw_gives_back_the_donor_with_offsets_and_pedestals(dtype):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(7)
    off = rng.uniform(-3.0, 3.0, (NUS, 2))
    tab, tr = _library(rng, mb=MB, off=off)
    dl = HL.to_device(tab, dtype)
    q = np.flatnonzero(tr["has"])[:60]
    qd = dict(has=jnp.ones(len(q), bool), x=jnp.asarray(tr["x"][q], dtype), p=jnp.asarray(tr["p"][q], dtype),
              t=jnp.asarray(tr["t"][q], dtype))
    draw = _draw(dl, qd)
    cs = _cs(mb=MB, off=off, ped=rng.integers(1800, 2300, NUS))
    out = HL.transfer(dl, draw, cs)
    ref = np.concatenate([np.flatnonzero(tr["digis"]["ev"] == e) for e in q])
    assert len(out["ev"]) == len(ref)
    for f in ("sid", "tdc", "adc"):
        assert np.array_equal(out[f], np.asarray(tr["digis"][f])[ref]), f
    np.testing.assert_allclose(out["t_analog"], tr["digis"]["t_analog"][ref], atol=2e-2 if dtype == np.float32
                               else 1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_on_spill_rotated_query_folds_time_and_moves_offsets_and_pedestals(dtype):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(11)
    off = rng.uniform(-3.0, 3.0, (NUS, 2))
    ped = rng.integers(1800, 2300, NUS)
    tab, tr = _library(rng, mb=MB, off=off, delay=HL.STEP_DELAY)
    dl = HL.to_device(tab, dtype)
    donors = np.flatnonzero(tr["has"])
    q = donors[:40]
    shift = MB + 837.25                             # crosses microbunch folds for most digis
    draw = _draw(dl, _rotated_query(tr, q, int(tab["nsym"]), shift, dtype))
    assert np.array_equal(donors[np.asarray(draw["donor"])], q)
    assert np.all(np.asarray(draw["rot"]) == 1)
    out = HL.transfer(dl, draw, _cs(mb=MB, off=off, ped=ped))
    ref = np.concatenate([np.flatnonzero(tr["digis"]["ev"] == e) for e in q])
    assert len(out["ev"]) == len(ref)
    ta0 = np.mod(tr["s_unf"][ref] + shift, MB)
    sid_r = D.unique_straw_to_sid(tab["perm"][1][D.unique_straw(tr["digis"]["sid"][ref])])
    ref = ref[np.lexsort((ta0[:, 0], sid_r, tr["digis"]["ev"][ref]))]                       # output order
    us_d = D.unique_straw(tr["digis"]["sid"][ref])
    us_r = tab["perm"][1][us_d]
    assert np.array_equal(D.unique_straw(out["sid"]), us_r)
    ta = np.mod(tr["s_unf"][ref] + shift, MB) + HL.STEP_DELAY       # the digitiser's fold of the moved steps
    np.testing.assert_allclose(out["t_analog"], ta, atol=2e-2 if dtype == np.float32 else 1e-6)
    expect = np.floor((ta - off[us_r] + ETD) / LSB)
    assert np.abs(out["tdc"] - expect).max() <= 1
    assert np.mean(out["tdc"] == expect) > 0.95
    assert np.array_equal(out["adc"], np.clip(tr["digis"]["adc"][ref] + (ped[us_r] - ped[us_d])[:, None], 0, 4095))


def test_all_hits_straws_take_the_wider_acceptance():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(13)
    tab, tr = _library(rng)
    dl = HL.to_device(tab, np.float64)
    donors = np.flatnonzero(tr["has"])
    q = donors[:60]
    draw = _draw(dl, _rotated_query(tr, q, int(tab["nsym"]), 0.0, np.float64))
    ra = np.zeros(NUS, bool)
    ra[np.arange(NUS) % D.NSTRAWS >= 48] = True
    out = HL.transfer(dl, draw, _cs(start=2 ** 31 - 3, ra=ra))      # the normal window takes nothing
    ref = np.concatenate([np.flatnonzero(tr["digis"]["ev"] == e) for e in q])
    us_r = tab["perm"][1][D.unique_straw(tr["digis"]["sid"][ref])]
    assert 0 < len(out["ev"]) == int(ra[us_r].sum())
    assert np.all(ra[D.unique_straw(out["sid"])])


def test_donor_window_keeps_only_tracks_whose_digis_are_complete():
    rng = np.random.default_rng(17)
    tab, tr = _library(rng, mb=MB)
    mid, sdir = _straws()
    win = (700.0, 1300.0)
    tab2 = HL.build(tr["has"], tr["x"], tr["p"], tr["t"], tr["nrow"], tr["digis"], mid, sdir, AXIS, BZ,
                    us_of_sid=D.unique_straw, min_count=4, donor_window=win, mbtime=MB)
    tf = np.mod(tr["t"], MB)
    keep = tr["has"] & (tf >= win[0]) & (tf <= win[1])
    assert 0 < int(tab2["n_training"]) == int(keep.sum()) < int(tab["n_training"])
    assert np.all((np.mod(tab2["d_t"], MB) >= win[0]) & (np.mod(tab2["d_t"], MB) <= win[1]))
    assert int(tab2["offsets"][-1]) == int(np.isin(tr["digis"]["ev"], np.flatnonzero(keep)).sum())
    np.testing.assert_allclose(tab2["donor_window"], win)
    # relative times: the entry folded like the steps, the difference wrapped about the track
    rel = HL.relative_times(np.array([MB * 3 + 1690.0, 500.0]), np.array([[10.0, 12.0], [520.0, 530.0]]), MB)
    np.testing.assert_allclose(rel, [15.0, 17.0, 20.0, 30.0])


def test_save_and_load_keep_the_library(tmp_path):
    tab, _ = _library(np.random.default_rng(7))
    HL.save(tmp_path / "hits.npz", tab)
    back = HL.load(tmp_path / "hits.npz")
    for k in ("sorted_rows", "offsets", "perm", "g_adc", "g_t_rel", "d_alpha"):
        assert np.array_equal(back[k], tab[k]), k
    assert int(back["nsym"]) == int(tab["nsym"])


def test_the_draw_does_not_depend_on_the_block_size():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    tab, tr = _library(np.random.default_rng(11))
    dl = HL.to_device(tab, np.float64)
    args = (dl, jax.random.PRNGKey(2), jnp.asarray(tr["has"]), jnp.asarray(tr["x"]), jnp.asarray(tr["p"]),
            jnp.asarray(tr["t"]))
    a = HL.sample(*args, block=64)
    b = HL.sample(*args, block=100000)
    for f in ("donor", "rot", "shift", "nrow"):
        assert np.array_equal(np.asarray(a[f]), np.asarray(b[f])), f


def test_rotated_digis_come_back_in_the_digitisers_order_and_the_search_start_cuts():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(19)
    tab, tr = _library(rng)
    dl = HL.to_device(tab, np.float64)
    q = np.flatnonzero(tr["has"])[:60]
    draw = _draw(dl, _rotated_query(tr, q, int(tab["nsym"]), 0.0, np.float64))
    out = HL.transfer(dl, draw, CS)
    key = np.lexsort((out["t_analog"][:, 0], out["sid"], out["ev"]))
    assert np.array_equal(key, np.arange(len(key)))          # event, StrawId, time (trigger blocks need it)
    ts = float(np.median(out["t_analog"]))
    out2 = HL.transfer(dl, draw, _cs(t_search=ts))           # no crossing before the threshold search starts
    assert 0 < len(out2["ev"]) < len(out["ev"])
    assert np.all(out2["t_analog"] >= ts)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_metric_prefers_the_donor_matched_in_rmax_over_one_matched_in_azimuth(dtype):
    """nrow follows r_max: a donor at the query's rc and R but 0.3 rad away in centre azimuth is nearer than one at
    the query's azimuth with rc 10 mm off (r_max and rc - R both 10 mm off; the earlier metric ranked them the other
    way)."""
    jax = pytest.importorskip("jax")
    import types
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    rc, R, ap, psi, lam = 200.0, 300.0, 0.5, 0.2, 0.8
    a = lambda *v: jnp.array(v, dtype)
    dl = types.SimpleNamespace(sorted_rows=jnp.arange(2), nsym=3, d_rc=a(rc, rc + 10.0), d_R=a(R, R),
                               d_ap=a(ap + 0.3, ap), d_psi=a(psi, psi), d_lam=a(lam, lam))
    q = {k: a(v) for k, v in dict(rc=rc, R=R, ap=ap, psi=psi, lam=lam).items()}
    d2 = np.asarray(HL._metric(dl, q, jnp.array([[0, 1]])))[0]
    assert d2.dtype == dtype
    assert d2[0] < d2[1]
    assert d2[0] == pytest.approx((HL.W_ANGLE * 0.3 * rc) ** 2, rel=1e-4)
    assert d2[1] == pytest.approx((HL.W_RMAX * 10.0) ** 2 + (HL.W_RMIN * 10.0) ** 2, rel=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_trimmed_host_copy_equals_the_full_copy_at_every_row_count(dtype):
    """transfer copies only the first rows (rounded up to a sixteenth of the capacity) at the stored integer widths:
    the host arrays equal a full-capacity int64 copy of the same kernel output cut to the kept rows, in the
    digitiser's dtypes, compact and writable, whatever the number of kept rows."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(23)
    tab, tr = _library(rng)
    dl = HL.to_device(tab, dtype)
    q = np.flatnonzero(tr["has"])[:60]
    draw = _draw(dl, _rotated_query(tr, q, int(tab["nsym"]), 11.5, dtype))
    full = HL.transfer(dl, draw, CS)
    seen = set()
    for upper in np.quantile(full["tdc"][:, 0], [0.05, 0.3, 0.55, 0.8, 1.0]).astype(int) + 1:
        cs = _cs(upper=int(upper))
        out = HL.transfer(dl, draw, cs)
        donor = draw["donor"]
        cap = HL._capacity(dl, donor)
        sc = tuple(cs[k] for k in HL._SCALARS)
        ref, n, _ = jax.jit(lambda *a: HL._transfer_kernel(*a, cap, *sc))(
            dl, donor, draw["rot"], draw["shift"], jnp.asarray(cs["off"], jnp.float64),
            jnp.asarray(cs["ped"], jnp.int64), jnp.asarray(cs["ra"], bool))
        n = int(n)
        seen.add(n)
        assert list(out) == ["ev", "sid", "tdc", "tot", "pmp", "adc", "step", "t_analog"]
        for k, v in jax.device_get(ref).items():
            want = np.asarray(v)[:n]
            if k != "ev":
                want = want.astype(np.float64 if k == "t_analog" else np.int64)
            assert out[k].dtype == want.dtype and out[k].shape == want.shape, k
            assert np.array_equal(out[k], want), k
            assert out[k].flags.writeable and out[k].flags.owndata, k
        assert out["step"].dtype == np.int64 and out["step"].shape == (n, 2) and np.all(out["step"] == -1)
    assert len(seen) >= 3                                    # several row counts, so several copy lengths
    # nothing kept (the TDC must exceed 0 and stay below 1): empty columns of the same dtypes and widths
    empty = HL.transfer(dl, draw, _cs(upper=1))
    assert list(empty) == list(full)
    for k, v in empty.items():
        assert v.shape == (0,) + full[k].shape[1:] and v.dtype == full[k].dtype, k


def test_the_copy_width_holds_every_clipped_value():
    """transfer copies the clipped TDC and ADC columns at the narrowest width that holds 0..limit (the values above
    are compared with an int64 copy of the same kernel, so the width choice is checked here on its own)."""
    assert HL._width(1023, np.int16) == np.int16
    assert HL._width(32767, np.int16) == np.int16
    assert HL._width(32768, np.int16) == np.int32
    assert HL._width(2 ** 24 - 1) == np.int32
    assert HL._width(2 ** 31 - 1) == np.int32
    assert HL._width(2 ** 31) == np.int64
    with pytest.raises(OverflowError):
        HL._width(2 ** 63)


def test_a_library_name_that_is_not_shipped_is_refused():
    with pytest.raises(ValueError, match="no shipped hit library"):
        HL.resolve("default")
