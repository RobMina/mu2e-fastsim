"""Opt-in muon dE/dx corrections (muon_corrections.ON) in the beam chain: TS device slots, host material_step, DS
thin layers. Off (the default) the chain is unchanged; on, muons take the corrections with their own charge and pions
keep the plain loss."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from beamfastsim import geometry as G, transport as dst, tsdevice as dev, tsphysics as phys  # noqa: E402
from hepsimkernels import mucorr_jax as MCJ  # noqa: E402
from mu2efastsim import eloss, eloss_jax, materials, muon_corrections as MUC, transport  # noqa: E402

from test_tsdevice import Tube, Zero  # noqa: E402

DTYPES = ["float64", "float32"]


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(MUC, "ON", True)


class AlTube(Tube):
    """Tube with the materials list of a DeviceGeometry (the corrections' plans)."""
    def __init__(self, slab):
        super().__init__(slab)
        self.materials = [materials.ALUMINIUM]


SLAB, P0 = 2.0, 50.0   # mm of Al, MeV/c: a ~2 MeV loss of 11 MeV, where the corrections are a few per cent


def _ts(pdgs, dtype):
    """One chunk (built with the current muon_corrections.ON), run once per pdg array of the same length."""
    n = len(pdgs[0])
    settings = dev.Settings(step_mm=7.0, material_step_mm=0.1)
    outs = []
    with dev.precision_scope(dtype):
        chunk = dev.make_ts_chunk(Zero(), AlTube(SLAB), settings, chunk=64)
        for pdg in pdgs:
            out = dev.transport_ts(chunk, AlTube(SLAB), np.tile([-100.0, 0, 0], (n, 1)),
                                   np.tile([0, 0, P0], (n, 1)), np.zeros(n), np.asarray(pdg),
                                   jax.random.PRNGKey(3), min_bucket=64)
            outs.append(out._replace(**{k: np.asarray(v) for k, v in out._asdict().items()}))
    return outs


def _close(a, b, dtype, msg):
    if np.issubdtype(a.dtype, np.floating):
        tol = 1e-9 if dtype == "float64" else 1e-5
        np.testing.assert_allclose(a, b, rtol=tol, atol=tol, err_msg=msg)
    else:
        np.testing.assert_array_equal(a, b, err_msg=msg)


@pytest.mark.parametrize("dtype", DTYPES)
def test_ts_device_slots_correct_muons_only(monkeypatch, dtype):
    """Same keys per particle index: pions (still pions at the end) agree with the corrections on and off; mu- and
    mu+ in the same slots differ on (Barkas, Mott); each charge's mean loss in the slab moves as its own corrected
    dE/dx."""
    half = np.arange(64) < 32
    runs = [np.where(half, 13, 211), np.where(half, -13, 211)]
    off_m, off_p = _ts(runs, dtype)
    monkeypatch.setattr(MUC, "ON", True)
    on_m, on_p = _ts(runs, dtype)
    for on, off in ((on_m, off_m), (on_p, off_p)):
        pions = ~half & (off.pdg == 211) & (on.pdg == 211)   # a pion that decayed is a muon, and takes the corrections
        assert pions.sum() >= 24
        for name in dev.TSState._fields:
            _close(getattr(on, name)[pions], getattr(off, name)[pions], dtype, name)
    assert not np.array_equal(on_m.p[half], on_p.p[half])
    assert np.isfinite(on_m.p).all() and np.isfinite(on_p.p).all()
    t0 = np.hypot(P0, eloss.MMU) - eloss.MMU
    for on, off, q in ((on_m, off_m, -1.0), (on_p, off_p, 1.0)):
        ok = half & (off.fate == dev.DS) & (on.fate == dev.DS)
        assert ok.sum() >= 28
        p_off, p_on = np.linalg.norm(off.p[ok], axis=1), np.linalg.norm(on.p[ok], axis=1)   # TSState.p: vectors
        loss_off = t0 - (np.hypot(p_off, eloss.MMU) - eloss.MMU)
        loss_on = t0 - (np.hypot(p_on, eloss.MMU) - eloss.MMU)
        pm = np.array([P0 - 0.5 * P0 * loss_off.mean() / t0])
        r = (eloss.dedx_restricted(materials.ALUMINIUM, pm, 1e9, corrections=True, charge=q)
             / eloss.dedx_restricted(materials.ALUMINIUM, pm, 1e9))[0] - 1
        assert abs(r) > 2e-3, r
        shift = loss_on.mean() / loss_off.mean() - 1
        assert np.sign(shift) == np.sign(r) and 0.3 * abs(r) < abs(shift) < 3 * abs(r), (q, shift, r)


def test_host_material_step_masks_muons(on):
    """Host tsphysics.material_step: muons corrected with their charge, pions plain (hep-simkernels material_step)."""
    pdg = np.array([13, -13, 211, -211, 13])
    pvec = np.tile([0.0, 0.0, 80.0], (len(pdg), 1))
    got = phys.material_step(np.random.default_rng(5), materials.ALUMINIUM, pvec, pdg, 2.0)
    ref = transport.material_step(np.random.default_rng(5), materials.ALUMINIUM, pvec, phys.mass_mev(pdg), 2.0, 0,
                                  tk_stop=phys.TK_STOP_MEV, tcut=phys._TCUT_MEV, corrections=np.abs(pdg) == 13,
                                  charge=-np.sign(pdg).astype(float))
    for a, b in zip(got, ref):
        np.testing.assert_array_equal(a, b)


def test_host_material_step_off_is_the_plain_call():
    pdg = np.array([13, -13, 211])
    pvec = np.tile([0.0, 0.0, 80.0], (3, 1))
    got = phys.material_step(np.random.default_rng(5), materials.ALUMINIUM, pvec, pdg, 2.0)
    ref = transport.material_step(np.random.default_rng(5), materials.ALUMINIUM, pvec, phys.mass_mev(pdg), 2.0, 0,
                                  tk_stop=phys.TK_STOP_MEV, tcut=phys._TCUT_MEV)
    for a, b in zip(got, ref):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("dtype", DTYPES)
def test_ds_layer_lanes_match_each_material(on, dtype):
    """DS stopping-target / IPA layer: _layer_keyed with the Al/PE correction table gives each lane what thin_layer
    with its own material's analytic plan gives (same key per lane), within the table's accuracy (2e-5 relative on
    the corrected dE/dx, test_table_matches_the_analytic_corrections) carried to the momentum and the kick."""
    mats = [G.STOPPING_TARGET_AL, G.IPA_PE]
    n = 8
    ipa = np.arange(n) % 2
    q = np.where(np.arange(n) % 4 < 2, -1.0, 1.0)
    prm = dst.Params()
    with dev.precision_scope(dtype):
        cs = [eloss_jax.consts(m) for m in mats]
        mc = eloss_jax.MatConsts(*(jnp.asarray(np.array([getattr(cs[i], f) for i in ipa], float))
                                   for f in eloss_jax.MatConsts._fields))
        x0 = jnp.asarray(np.array([eloss.radiation_length_mm(mats[i]) for i in ipa]))
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(2), i))(jnp.arange(n, dtype=jnp.uint32))
        p = jnp.asarray(np.linspace(30.0, 90.0, n))
        u = jnp.tile(jnp.asarray([0.0, 0.0, 1.0]), (n, 1))
        length = jnp.full(n, 0.4)
        act = jnp.ones(n, bool)
        tab = MUC.table(mats, eloss.MMU, cut=prm.tcut)
        got = dst._layer_keyed(keys, mc, x0, p, u, length, act, prm, (tab, MUC.table_device(tab, dev._fdt())),
                               jnp.asarray(ipa, jnp.int32), jnp.asarray(q))
        for k in range(n):
            ref = dst._layer(keys[k], eloss_jax.consts(mats[ipa[k]]), x0[k:k + 1], p[k:k + 1], u[k:k + 1],
                             length[k:k + 1], act[k:k + 1], prm, MCJ.plan(mats[ipa[k]]), jnp.asarray(q[k:k + 1]))
            rtol, atol = (1e-5, 1e-6) if dtype == "float64" else (5e-5, 5e-5)
            for a, b in zip(got, ref):
                np.testing.assert_allclose(np.asarray(a)[k], np.asarray(b)[0], rtol=rtol, atol=atol)
        off = dst._layer_keyed(keys, mc, x0, p, u, length, act, prm)
        assert not np.array_equal(np.asarray(off[0]), np.asarray(got[0]))


TABLE_MATS = [materials.ALUMINIUM, materials.POLYETHYLENE, materials.STAINLESS_STEEL, materials.BRONZE_C938,
              materials.TUNGSTEN, materials.AIR]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cut", [1e9, dst.Params().tcut], ids=["ts", "ds"])
def test_table_matches_the_analytic_corrections(on, cut, dtype):
    """The tabulated corrections (muon_corrections.table, corrected_dedx) of the TS step (unrestricted) and of the DS
    layers (restricted at the DS delta cut) give the corrected dE/dx of hep-simkernels' analytic per-lane form
    (eloss_jax._dedx with mucorr_jax.Lanes, float64) within 2e-5 relative, for both charges from 6.5 MeV/c (the muon
    stop) to 5 GeV/c and next to Kokoulin's switch-on, in either dtype."""
    rng = np.random.default_rng(11)
    n = 6000
    idx = rng.integers(0, len(TABLE_MATS), n)
    p = np.exp(rng.uniform(np.log(6.5), np.log(5000.0), n))
    q = rng.choice([-1.0, 1.0], n)
    # and every material on both sides of Kokoulin's switch-on (a step of the bracket), both charges
    from hepsimkernels import mucorr
    p_th = np.sqrt(mucorr.RAD_LIMIT_T * (mucorr.RAD_LIMIT_T + 2 * eloss.MMU))
    near = p_th * np.array([1 - 1e-5, 1 - 1e-6, 1 + 1e-6, 1 + 1e-5])
    mi, pi, qi = np.meshgrid(np.arange(len(TABLE_MATS)), near, [-1.0, 1.0], indexing="ij")
    idx, p, q = np.concatenate([idx, mi.ravel()]), np.concatenate([p, pi.ravel()]), np.concatenate([q, qi.ravel()])
    tabc = [np.array([getattr(eloss_jax.consts(m), f) for m in TABLE_MATS]) for f in eloss_jax.MatConsts._fields]

    def consts(dt):
        return eloss_jax.MatConsts(*(jnp.asarray(a[idx], dt) for a in tabc))
    with dev.precision_scope("float64"):
        lanes = MCJ.Lanes(MCJ.stack([MCJ.plan(m) for m in TABLE_MATS]), jnp.asarray(idx))
        ref = np.asarray(eloss_jax._dedx(consts(jnp.float64), jnp.asarray(p), cut, eloss.MMU, lanes, jnp.asarray(q)))
    tab = MUC.table(TABLE_MATS, eloss.MMU, cut=cut)
    with dev.precision_scope(dtype):
        dt = dev._fdt()
        c, pd, md = consts(dt), jnp.asarray(p, dt), jnp.asarray(eloss.MMU, dt)
        plain = eloss_jax._dedx(c, pd, cut, md)
        got = np.asarray(MUC.corrected_dedx(plain, c, pd, md, tab, jnp.asarray(idx, jnp.int32), jnp.asarray(q, dt)),
                         float)
    assert np.all(ref > 0)
    np.testing.assert_allclose(got, ref, rtol=2e-5)


def test_table_off_and_shape(monkeypatch):
    """table is None off; on, one row per material on the grid, both parts finite."""
    assert MUC.table(TABLE_MATS, eloss.MMU) is None
    monkeypatch.setattr(MUC, "ON", True)
    tab = MUC.table(TABLE_MATS[:2], eloss.MMU, nodes=64)
    assert tab.even_lo.shape == tab.even_hi.shape == (2, 63) and tab.odd.shape == (2, 64)
    assert all(np.all(np.isfinite(a)) for a in (tab.even_lo, tab.even_hi, tab.odd))
    from hepsimkernels import mucorr
    k = (np.log(np.sqrt(mucorr.RAD_LIMIT_T * (mucorr.RAD_LIMIT_T + 2 * eloss.MMU))) - tab.lnp0) / tab.dlnp
    assert abs(k - round(k)) < 1e-9                     # the Kokoulin threshold is a node
    k = int(round(k))
    assert tab.even_lo[0, k] != tab.even_hi[0, k - 1]   # and the bracket steps there
    np.testing.assert_array_equal(np.delete(tab.even_lo[:, 1:], k - 1, axis=1), np.delete(tab.even_hi[:, :-1], k - 1,
                                                                                            axis=1))
