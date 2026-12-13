"""The literal transcription of the stock trigger track fit (tests/kinkal_reference.py, LoopHelixFit with KinKal) and
the KalSeed decoder (trigger/device/kalart.py): synthetic checks of the GenVector / LoopHelix / closest-approach
pieces, and, when the inputs are set, the pieces against stock:

- TRIGGER_KF_MAPS: the Mau13 field maps (DSMap, TSdMap, DSExtension, WorldMap .header + .bin): B at the detector
  origin equals the stock BFieldManager value (trigger/device/bfield.BZ0) bit for bit;
- TRIGGER_KF_DUMP (a pickled dump: {"meta", "events"} with per event the stored TrigMakeSH hits `sh`, HelixSeeds
  `hs`, KalSeeds `ks` and Assns `assns` of the 5 LoopHelixFit instances): goodHelix / the fit direction / the seed
  charge against the stored KalSeeds (with TRIGGER_KF_MAPS), the TrkStrawHitSeed ComboHit copies, the straw path
  lengths of the stored TrkStraws, and (with TRIGGER_KF_FCL, the replay's expanded menu) the DriftInfo of the stored
  hits within the rounding of their float inputs;
- with TRIGGER_KF_GEOM (a StrawHitTableDumper conditions dump with the aligned straw axes) and TRIGGER_KF_COND (the
  device conditions dump, tree w8ph) as well: the whole LoopHelixFit against the stored TrigKSFDe KalSeeds of the
  first events, every stored field bit for bit.

The reference is Offline v13_52_00 (SimJob MDC2025bj) with KinKal v3.10.0: compare with replays of that release.
TRIGGER_KF_KINKAL=v3.9.0 selects the earlier KinKal radiative loss for the Offline v13_41_01 replays (their menu
carries its ElectronBrehmsFraction 0.03); the other changes of the move have no switch."""
from pathlib import Path
import math
import os
import pickle
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import kinkal_reference as K  # noqa: E402

FDIR = {"TrigKSFDe": "downstream", "TrigAprKSF": "downstream", "TrigAprUeKSF": "upstream",
        "TrigCalSeedFitDe": "downstream", "TrigMprKSFDe": "downstream"}
MINP = {"TrigKSFDe": 50.0, "TrigAprKSF": 50.0, "TrigAprUeKSF": 50.0, "TrigCalSeedFitDe": 40.0, "TrigMprKSFDe": 50.0}


KINKAL = os.environ.get("TRIGGER_KF_KINKAL", K.KINKAL_RELEASE)


def _env(name):
    v = os.environ.get(name)
    if not v:
        pytest.skip(f"{name} not set")
    return v


@pytest.fixture(scope="module")
def dump():
    with open(_env("TRIGGER_KF_DUMP"), "rb") as fh:
        return pickle.load(fh)


@pytest.fixture(scope="module")
def kkbf():
    return K.KKBField(K.load_field(_env("TRIGGER_KF_MAPS")))


def _helix(bnom=(0.0, 0.0, 1.0), charge=-1):
    """A physical LoopHelix: the radius sign is that of the reduced charge Q = -cbar * charge * |B| (rad = pt / Q)."""
    pars = [250.0, 210.0, 100.0, -80.0, 0.7, 1635.0]
    return K.LoopHelix(pars, np.diag([25.0, 25.0, 25.0, 25.0, 4e-4, 25.0]), K.ELECTRON_MASS, charge, bnom, (1600.0, 1700.0))


def test_rotation_identity_and_inverse():
    r = K.rotation_axis_angle((0.0, -1.0, 0.0), 0.0)
    assert r == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    b = (-0.0016, -0.0003, 1.0117)
    g2l = K.rotation_axis_angle((math.sin(K.phi(b)), -math.cos(K.phi(b)), 0.0), K.theta(b))
    loc = K.rotate(g2l, b)
    assert abs(loc[0]) < 1e-15 and abs(loc[1]) < 1e-15 and abs(loc[2] - K.mag(b)) < 1e-15
    v = (1.0, 2.0, 3.0)
    back = K.rotate(K.inverse(g2l), K.rotate(g2l, v))
    assert max(abs(a - c) for a, c in zip(back, v)) < 1e-14


def test_loophelix_state_roundtrip():
    b = (-0.0016, -0.0003, 1.0117)
    h = _helix(b)
    for t in (1610.0, 1635.0, 1660.0):
        pos, mom = h.position3(t), h.momentum3(t)
        h2 = K.LoopHelix.from_state(pos + (t,), mom, h.mass, h.charge, b)
        for j in range(6):
            assert abs(h2.pars[j] - h.pars[j]) < 1e-9 * max(1.0, abs(h.pars[j]))
    # direction is a unit vector along the velocity; |p| = mass * beta * gamma
    d = h.direction(1640.0)
    assert abs(K.mag(d) - 1.0) < 1e-15
    assert abs(K.mag(h.momentum3(1640.0)) - h.momentum()) < 1e-12 * h.momentum()


def test_dxdpar_matches_finite_differences():
    h = _helix((-0.0016, -0.0003, 1.0117))
    t = 1642.0
    J = h.dXdPar(t)
    for j in range(6):
        eps = 1e-6 * max(1.0, abs(h.pars[j]))
        hp, hm = _helix(h.bnom), _helix(h.bnom)
        hp.pars[j] += eps
        hm.pars[j] -= eps
        num = [(a - c) / (2 * eps) for a, c in zip(hp.position3(t), hm.position3(t))]
        for i in range(3):
            assert abs(J[i][j] - num[i]) < 1e-5 * max(1.0, abs(num[i]))


def test_closest_approach_is_perpendicular():
    h = _helix((0.0, 0.0, 1.0))
    t = 1645.0
    p = h.position3(t)
    wdir = K.unit((0.3, 0.95, 0.05))
    a, b = K.add(p, K.scale(wdir, -300.0)), K.add(p, K.scale(wdir, 200.0))
    line = K.SensorLine(K.add(a, (2.0, 0.0, 0.0)), K.add(b, (2.0, 0.0, 0.0)), 1650.0, 200.0)
    ca = K.ClosestApproach(h, line, (t + 0.3, 1650.0), 1e-6)
    assert ca.d.status == 0
    dv = ca.d.delta()[:3]
    assert abs(K.dot(dv, ca.d.pdir)) < 1e-6 and abs(K.dot(dv, ca.d.sdir)) < 1e-6
    assert abs(abs(ca.d.doca) - K.mag(dv)) < 1e-12
    assert ca.d.docavar > 0.0 and ca.d.tocavar > 0.0


def test_field_at_origin_is_stock(kkbf):
    from trigger.device.bfield import BZ0
    b = kkbf.fieldVect((0.0, 0.0, 0.0))
    assert b[2] == BZ0
    assert kkbf.inRange((0.0, 0.0, 0.0))
    # BFieldTest's 10-decimal values 1 mm away along z (dBz/dz < 0)
    assert round(kkbf.fieldVect((0.0, 0.0, -1.0))[2], 10) == 1.0117126903
    assert round(kkbf.fieldVect((0.0, 0.0, 1.0))[2], 10) == 1.0116986189


def test_seed_selection_and_charge_vs_stock(dump, kkbf):
    for fit, seedcol in dump["meta"]["fits"].items():
        for e in dump["events"]:
            hs = e["hs"][seedcol]
            good = [bool(K.choose_helix_dirs(h, kkbf, FDIR[fit], min_helix_mom=MINP[fit])) for h in hs]
            ks = e["ks"][fit]
            assert [a[3] for a in e["assns"][fit]] == list(range(len(ks)))
            for a in e["assns"][fit]:
                h, k = hs[a[1]], ks[a[3]]
                assert good[a[1]], (fit, e["key"], a)
                sd = K.seed_for_fit(h, kkbf, FDIR[fit])
                assert sd["fitpart"] == k["particle"] and sd["charge"] == k["segments"][0]["charge"]


def test_strawhitseed_combohit_copies(dump):
    f32 = np.float32
    for fit in dump["meta"]["fits"]:
        for e in dump["events"]:
            sh = e["sh"]
            for k in e["ks"][fit]:
                h = k["hits"]
                i = h["index"]
                assert np.all(h["sid"] == sh["sid"][i]) and np.all(h["eend"] == sh["eend"][i])
                assert np.all(h["edep"] == sh["edep"][i]) and np.all(h["wdist"] == sh["wdist"][i])
                assert np.all(h["tottdrift"] == sh["dtime"][i]) and np.all(h["etime"] == sh["etime"][i])
                assert np.all(h["tot"] == sh["tot"][i])
                assert np.all(h["werr"] == np.sqrt(sh["uvar"][i]).astype(f32))


def test_drift_info_vs_stock(dump):
    from trigger.device import menu
    from trigger.device.bfield import BZ0
    cfg = menu.parse_fcl(Path(_env("TRIGGER_KF_FCL")).read_text())
    pro = cfg["services"]["ProditionsService"]
    sresp = K.StrawResponse(pro["strawResponse"], K.StrawDrift(pro["strawDrift"], K.WIRE_RADIUS,
                                                                K.STRAW_OUTER_RADIUS, BZ0))
    n = 0
    for e in dump["events"][:300]:
        for k in e["ks"]["TrigKSFDe"]:
            h = k["hits"]
            for j in range(len(h["index"])):
                di = sresp.driftInfo(0, float(h["rdt"][j]), float(h["lang"][j]))
                # the inputs are the floats of the stock doubles: cDrift within 1 ulp, the errors exact
                assert abs(int(np.float32(di.cDrift).view(np.int32)) - int(h["cdrift"][j].view(np.int32))) <= 1
                assert np.float32(di.signedDriftError) == h["sderr"][j]
                assert np.float32(di.unsignedDriftError) == h["uderr"][j]
                n += 1
    assert n > 0


def test_straw_path_lengths_vs_stock(dump):
    smat = K.KKStrawMaterial()
    bad = n = 0
    for e in dump["events"]:
        for k in e["ks"]["TrigKSFDe"]:
            s = k["straws"]
            for j in range(len(s["sid"])):
                pc, wall, gas, wire = smat.pathLengths(float(s["doca"][j]), float(s["docavar"][j]),
                                                       float(s["dirdot"][j]), 5.0)
                n += 1
                bad += pc != int(s["pcalc"][j]) or wire != float(s["wirepath"][j])
    assert n > 0 and bad == 0


def test_smatrix_inversions():
    rng = np.random.default_rng(3)
    for trial in range(20):
        a = rng.normal(size=(6, 6))
        spd = a @ a.T + 0.5 * np.eye(6)
        d = K.chol_decompose6(spd.tolist())
        assert d is not None
        assert np.abs(np.array(K.chol_invert6(d)) @ spd - np.eye(6)).max() < 1e-9
        assert np.abs(np.array(K.bunch_kaufman_invert(spd.tolist())) @ spd - np.eye(6)).max() < 1e-9
        ind = a + a.T                                   # symmetric indefinite: Cholesky fails, Bunch-Kaufman pivots
        assert K.chol_decompose6(ind.tolist()) is None
        assert np.abs(np.array(K.bunch_kaufman_invert(ind.tolist())) @ ind - np.eye(6)).max() < 1e-8


def test_tmath_prob_and_materials():
    chi2 = pytest.importorskip("scipy.stats").chi2
    for c, n in ((33.968338, 33), (1.5, 2), (80.0, 17), (0.3, 7)):
        assert abs(K.tmath_prob(c, n) - chi2.sf(c, n)) < 1e-12
    db = K.MaterialDB(str(ROOT / "trigger" / "device" / "data"))
    gas = db.det("straw-gas")
    assert gas.energyLoss(105.0, 1.0, K.E_MASS) < 0 and gas.scatterAngleVar(105.0, 1.0, K.E_MASS) > 0


def test_straw_geometry(dump):
    geom = K.load_straw_geometry(_env("TRIGGER_KF_GEOM"))
    pr = geom["props"]
    assert pr["strawInnerRadius"] == pr["strawOuterRadius"] - pr["strawWallThickness"]
    n = 0
    for e in dump["events"][:50]:
        for k in e["ks"]["TrigKSFDe"]:
            s = k["straws"]
            for j in range(len(s["sid"])):
                sm, sd = geom["axes"][int(s["sid"][j])]
                p = np.asarray(s["poca"][j], np.float64) - np.array(sm)
                perp = p - (p @ np.array(sd)) * np.array(sd)
                assert np.linalg.norm(perp) < 1e-4          # the stored POCA (float) lies on the straw axis
                n += 1
    assert n > 0


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if b.dtype.kind == "f" and b.dtype.itemsize == 4:
        return bool(np.all(a.astype(np.float32) == b))
    return bool(np.all(a == b))


def test_kalseeds_bit_exact(dump, kkbf):
    from trigger.device import calogeom, menu, run as R
    cfg = menu.parse_fcl(Path(_env("TRIGGER_KF_FCL")).read_text())
    ctx = K.FitContext(cfg, "TrigKSFDe", kkbf, R.conditions(_env("TRIGGER_KF_COND"), "w8ph"),
                       K.load_straw_geometry(_env("TRIGGER_KF_GEOM")), str(ROOT / "trigger" / "device" / "data"),
                       str(ROOT / "trigger" / "device" / "data" / "TrainBkgTrigger.dat"), calogeom.build(),
                       kinkal_release=KINKAL)
    seedcol = dump["meta"]["fits"]["TrigKSFDe"]
    n = 0
    for e in dump["events"][:40]:
        stock = {a[1]: e["ks"]["TrigKSFDe"][a[3]] for a in e["assns"]["TrigKSFDe"]}
        for i, s in stock.items():
            ks = K.fit_helix(ctx, e, seedcol, e["hs"][seedcol][i])
            assert ks is not None
            for q in ("particle", "status", "chisq", "ndof", "fitcon", "maxgap", "avggap"):
                assert _same(ks[q], s[q]), q
            for q in ("tmin", "tmax", "time", "bnom", "state", "cov"):
                assert _same(ks["segments"][0][q], s["segments"][0][q]), q
            for grp in ("hits", "straws"):
                for q, v in ks[grp].items():
                    assert _same(v, s[grp][q]), (grp, q)
            if s["chit"]["cluster"] >= 0:
                for q, v in ks["chit"].items():
                    assert _same(v, s["chit"][q]), ("chit", q)
            n += 1
    assert n > 10


# ---------------------------------------------------------------- the JAX port (trigger/device/kinkal.py)
def _jit_strict(fn):
    """fn under exact.strict inside the jit, its guard source a traced argument (a constant would fold the guard)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ

    def f(z, *a):
        with KJ.strict(z):
            return fn(*a)

    jf = jax.jit(f)
    return lambda *a: jf(jnp.zeros(3, jnp.int32), *a)


@pytest.fixture(scope="module")
def x64():
    jax = pytest.importorskip("jax")
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def test_jax_inversions_and_prob(x64):
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ
    rng = np.random.default_rng(3)
    bk = _jit_strict(KJ._bk_rolled)
    ch = _jit_strict(lambda m: KJ._chol_invert6(KJ._chol_decompose6(m)[0]))
    nbk = 0
    for trial in range(200):
        A = rng.normal(size=(6, 6))
        M = A @ A.T if trial % 2 else A + A.T                    # positive definite, then indefinite (2x2 pivots)
        M = [[float(x) for x in r] for r in M]
        ref = K.bunch_kaufman_invert(M)
        out, ok = bk(jnp.asarray(M))
        if ref is None:
            assert not bool(ok)
            continue
        nbk += 1
        assert np.array_equal(np.asarray(out), np.array(ref))
        d = K.chol_decompose6(M)
        if d is not None:
            assert np.array_equal(np.asarray(ch(jnp.asarray(M))), np.array(K.chol_invert6(d)))
    assert nbk > 150
    pr = _jit_strict(KJ.tmath_prob)
    for chi, nd in [(3.2, 5), (0.5, 1), (100.0, 40), (12.0, 13), (1e-3, 2), (55.5, 20), (250.0, 200)]:
        assert float(pr(jnp.asarray(chi), jnp.asarray(nd))) == K.tmath_prob(chi, nd)


@pytest.mark.parametrize("release", ["v3.10.0", "v3.9.0"])
def test_jax_materials_vs_reference(x64, release):
    """The straw materials of the fit (hepsimkernels.fitmaterial, the kinkal ops hook) against the transcription's
    MatEnv / DetMaterial on the shipped lists, with the radiative loss and ElectronBrehmsFraction of each KinKal
    release: every DetMaterial constant equal, and the device energy loss, its variance, the scattering-angle variance
    and the radiation fraction bit for bit."""
    import jax.numpy as jnp
    from mu2efastsim import fitmaterial as FM
    from trigger.device import kinkal as KJ
    data = str(ROOT / "trigger" / "device" / "data")
    db = K.MaterialDB(data, release=release)
    env = FM.MatEnv.from_dir(data)
    cfg = dict(elossmode=1, solid=9.99999e-1, gas=9.999999e-1, ebrehms=K.KINKAL_RELEASES[release])
    assert KJ.KINKAL_RELEASES[release][1] == cfg["ebrehms"]
    for name in ("straw-gas", "straw-wall", "straw-wire", "Kapton"):
        ref = db.det(name)
        M = KJ.det_material(env.material(name), cfg, release)
        for k, v in M.items():
            assert v == getattr(ref, k), (name, k)
        f = _jit_strict(lambda p, l, mass, M=M: (KJ.energy_loss(M, p, l, mass), KJ.energy_loss_var(M, p, l, mass),
                                                 KJ.scatter_angle_var(M, p, l, mass), KJ.radiation_fraction(M, l)))
        for mass in (KJ.ELECTRON_MASS, 105.6583755, 139.57039):
            for p in (0.0, 1.7, 40.0, 104.97, 250.0, 3000.0):
                for l in (0.0153, 0.4, 2.5, 31.0):                 # the fit calls them for l > 0 only
                    got = [float(x) for x in f(jnp.asarray(p), jnp.asarray(l), jnp.asarray(mass))]
                    exp = [ref.energyLoss(p, l, mass), ref.energyLossVar(p, l, mass),
                           ref.scatterAngleVar(p, l, mass), ref.radiationFraction(l)]
                    assert np.array_equal(np.array(got).view(np.int64), np.array(exp, float).view(np.int64)), \
                        (name, mass, p, l, got, exp)                     # bit patterns (+0.0 is not -0.0)
            # path length 0 (the fit masks it, pl > 0): std::max(0.0, sig2) gives 0 where 0/0 made sig2 NaN
            assert float(f(jnp.asarray(104.97), jnp.asarray(0.0), jnp.asarray(mass))[2]) == 0.0


def test_jax_loophelix_vs_reference(x64):
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ
    h = _helix(bnom=(0.01, -0.02, 1.0))
    Kc = {"mass": jnp.asarray(h.mass), "charge": jnp.asarray(float(h.charge))}

    def pieces(pars, cov, bnom, t):
        P = KJ.piece(pars, cov, bnom, jnp.asarray(h.trange))
        return (KJ.lh_position3(P, Kc, t), KJ.lh_velocity(P, Kc, t), KJ.lh_dXdPar(P, Kc, t), KJ.lh_dPardM(P, Kc, t),
                KJ.lh_dPardB(P, Kc, t, jnp.array([1e-3, 2e-3, -3e-3])))

    f = _jit_strict(pieces)
    for t in (1601.25, 1633.5, 1699.0):
        out = [np.asarray(x) for x in f(jnp.asarray(h.pars), jnp.asarray(np.array(h.cov)), jnp.asarray(h.bnom),
                                         jnp.asarray(t))]
        ref = [h.position3(t), h.velocity(t), h.dXdPar(t), h.dPardM(t), h.dPardB(t, (1e-3, 2e-3, -3e-3))]
        for o, r in zip(out, ref):
            assert np.array_equal(o, np.array(r, np.float64))


def test_jax_field_vs_reference(x64):
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ
    maps_dir = _env("TRIGGER_KF_MAPS")
    fm = K.load_field(maps_dir)
    maps = KJ.load_field(maps_dir)
    rng = np.random.default_rng(5)
    pts = np.stack([rng.uniform(-700, 700, 300), rng.uniform(-700, 700, 300), rng.uniform(-1700, 3300, 300)], 1)
    B = [jnp.asarray(b) for _, b in maps]
    f = _jit_strict(lambda p, Bs: KJ.field_vect(list(zip([b for b, _ in maps], Bs)), p)[0])
    kk = K.KKBField(fm)
    for p in pts:
        assert np.array_equal(np.asarray(f(jnp.asarray(p), B)), np.array(kk.fieldVect(tuple(p))))


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_jax_kalseeds_vs_stock(dump, precision):
    """The device fit on the first dump events: every stored field of every stock KalSeed bit for bit, no KalSeed
    where stock has none, no overflow; in either precision of the chain (the port runs in float64 either way)."""
    jax = pytest.importorskip("jax")
    from trigger.device import calogeom, kinkal as KJ, menu, run as R
    from trigger.device.bfield import BZ0
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        cfg = menu.parse_fcl(Path(_env("TRIGGER_KF_FCL")).read_text())
        geo = calogeom.build()
        tabs = KJ.Fitter.tables(cfg, _env("TRIGGER_KF_MAPS"), _env("TRIGGER_KF_GEOM"),
                                R.conditions(_env("TRIGGER_KF_COND"), "w8ph"), geo, BZ0)
        F = KJ.Fitter(cfg, "TrigKSFDe", tabs, kinkal_release=KINKAL)
        seedcol = dump["meta"]["fits"]["TrigKSFDe"]
        lanes, stock = [], []
        for e in dump["events"][:20]:
            if "ran" in e and not e["ran"]["TrigKSFDe"]:
                continue
            st = {a[1]: e["ks"]["TrigKSFDe"][a[3]] for a in e["assns"]["TrigKSFDe"]}
            for i, h in enumerate(e["hs"][seedcol]):
                lanes.append(KJ.host_lane(e, seedcol, h, tabs["straws"], geo))
                stock.append(st.get(i))
        out, ok, ovf, err = jax.device_get(F.fit(KJ.stack_lanes(lanes)))
        assert not np.any(ovf)
        n = 0
        for j, s in enumerate(stock):
            if "ran" not in dump["events"][0] and s is None:
                continue                      # without the module-ran flags, a fit stock did not run is not checked
            assert bool(ok[j]) == (s is not None)
            if s is None:
                continue
            o = jax.tree.map(lambda a: a[j], out)
            for q in ("particle", "status", "chisq", "ndof", "fitcon", "maxgap", "avggap"):
                assert _same(o[q], s[q]), q
            for q in ("tmin", "tmax", "time", "bnom", "state", "cov"):
                assert _same(np.asarray(o["segments"][q], np.float64), s["segments"][0][q]), q
            nh = len(s["hits"]["index"])
            for grp in ("hits", "straws"):
                for q, v in s[grp].items():
                    if q in o[grp]:
                        assert _same(np.asarray(o[grp][q])[:nh], v), (grp, q)
            assert bool(o["chit"]["present"]) == (s["chit"]["cluster"] >= 0)
            if s["chit"]["cluster"] >= 0:
                for q, v in s["chit"].items():
                    if q in o["chit"] and q not in ("cluster", "present"):      # the stored fields (not cluster_pid)
                        assert _same(o["chit"][q], v), ("chit", q)
            n += 1
        assert n > 5
    finally:
        jax.config.update("jax_enable_x64", old)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_jax_bkg_ann_vs_reference(precision):
    """kinkal.bkg_ann (the BkgANN net) against the transcription's TrainBkg inference, output bits equal: random
    inputs, and inputs along rays where the sigmoid's float quotient is subnormal (stock keeps it, e.g. a stored
    _bkgqual of 6.47e-39; XLA's CPU float division would flush it to 0) or 0 (expf overflow)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        path = str(ROOT / "trigger" / "device" / "data" / "TrainBkgTrigger.dat")
        ref = K.BkgANN(path)
        layers = KJ.load_bkg_ann(path)

        def z_of(x):                                              # the reference's pre-sigmoid output
            v = [np.float32(a) for a in x]
            for li, (w, b) in enumerate(ref.layers):
                v = ref._dense(v, w, b)
                if li < 3:
                    v = [a if a > 0 else np.float32(0.0) for a in v]
            return float(v[0])
        rng = np.random.default_rng(11)
        xs = [rng.uniform([0, 0, 0, -20, 0, 300], [5, 2.5, 1, 20, 600, 700]).astype(np.float32) for _ in range(40)]
        for _ in range(400):                                      # rays from a point: bisect z into the window
            x0 = rng.uniform([0, 0, 0, -20, 0, 300], [5, 2.5, 1, 20, 600, 700])
            u = rng.normal(size=6)
            lo, hi = 0.0, 1e4
            if not (z_of(x0) > -87.0 and z_of(x0 + hi * u) < -89.0):
                continue
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                z = z_of(x0 + mid * u)
                if -88.6 < z < -87.4:
                    break
                lo, hi = (mid, hi) if z > -88.0 else (lo, mid)
            xs.append((x0 + mid * u).astype(np.float32))
            xs.append((x0 + hi * u).astype(np.float32))
            if len(xs) > 70:
                break
        f = _jit_strict(lambda x: KJ._f(KJ.bkg_ann(layers, x)))
        sub = 0
        for x in xs:
            want = np.float32(ref.infer([float(v) for v in x]))
            got = np.float32(np.asarray(f(jnp.asarray(x.astype(np.float64)))))
            assert got.view(np.int32) == want.view(np.int32), (x, got, want)
            sub += bool(0 < want < np.finfo(np.float32).tiny)
        assert sub >= 3, sub
    finally:
        jax.config.update("jax_enable_x64", old)


# ------------------------------------------- the move to Offline v13_52_00 (SimJob MDC2025bj) with KinKal v3.10.0
def test_radiative_loss_pairs():
    """KinKal #236 and Offline #2168 go together: the v3.10.0 form is the v3.9.0 one divided by 3 (to rounding), and
    a fraction of the other release raises, in the port and in the transcription."""
    pytest.importorskip("jax")
    from mu2efastsim import fitmaterial as FM
    from trigger.device import kinkal as KJ
    data = str(ROOT / "trigger" / "device" / "data")
    assert KJ.KINKAL_RELEASE == K.KINKAL_RELEASE == "v3.10.0"
    assert KJ.KINKAL_RELEASES == {"v3.10.0": ("kinkal_v3_10", 0.09277414), "v3.9.0": ("legacy", 0.03)}
    for rel, frac in (("v3.10.0", 0.03), ("v3.9.0", 0.09277414)):
        with pytest.raises(ValueError):
            KJ.erad_model(rel, frac)
        with pytest.raises(ValueError):
            K.MaterialDB(data, ebrehmsfrac=frac, release=rel)
    with pytest.raises(ValueError):
        KJ.erad_model("v3.11.0", 0.09277414)
    env = FM.MatEnv.from_dir(data)
    base = dict(elossmode=1, solid=9.99999e-1, gas=9.999999e-1)
    for name in ("straw-gas", "straw-wall"):
        y = 0.05
        new = KJ.det_material(env.material(name), {**base, "ebrehms": 0.09277414}, "v3.10.0")
        db = K.MaterialDB(data, release="v3.10.0").det(name)
        assert new["erad"] == db.erad and new["eradvar"] == db.eradvar
        a = FM.ERAD_MODELS["kinkal_v3_10"](y)
        b = FM.ERAD_MODELS["legacy"](y)
        assert abs(3.0 * a - b) < 1e-15


class _Piece:
    def __init__(self, b, e):
        self.trange = (b, e)


def _ends_cases():
    """(ranges, times): contiguous pieces, zero-length pieces, one piece, full capacity."""
    from trigger.device import kinkal as KJ
    nxt = np.nextafter
    cases = []
    r = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
    t = [-1.0, 0.0, nxt(0.0, 1.0), 5.0, nxt(10.0, 0.0), 10.0, nxt(10.0, 20.0), 20.0, 29.0, nxt(30.0, 0.0), 30.0,
         31.0, -np.inf, np.inf, np.nan]
    cases.append((r, t))
    cases.append(([(1600.0, 1600.0), (1600.0, 1625.5), (1625.5, 1625.5), (1625.5, 1625.5), (1625.5, 1700.0)],
                  [1599.0, 1600.0, 1610.0, 1625.5, nxt(1625.5, 2000.0), 1700.0, 1800.0]))
    cases.append(([(-5.0, 7.0)], [-6.0, -5.0, 0.0, 7.0, 8.0]))
    edges = np.linspace(1500.0, 1800.0, KJ.NP + 1)
    full = [(float(edges[i]), float(edges[i + 1])) for i in range(KJ.NP)]
    cases.append((full, [1499.0, 1500.0] + [float(x) for x in edges[1:-1:7]] +
                  [float(nxt(x, 0.0)) for x in edges[1:-1:11]] + [1800.0, 1801.0]))
    return cases


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_pt_nearest_binary_search(precision):
    """pt_nearest (libstdc++ std::lower_bound, KinKal #227) equals the transcription's nearestIndex and the first
    piece ending at or after t (the earlier linear scan) on ordered pieces, with the clamps (at or before the first
    piece: 0, at or after the last: n - 1), exact piece boundaries, zero-length pieces, NaN and infinities, n = 1 and
    n = NP, and padding slots beyond n ignored; in either precision of the chain."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        with jax.enable_x64(True):
            f = _jit_strict(lambda tr, n, t: KJ.pt_nearest({"tr": tr, "n": n}, t))
            for ranges, times in _ends_cases():
                n = len(ranges)
                for pad in (0.0, -1e9, np.nan):
                    tr = np.full((KJ.NP, 2), pad)
                    tr[:n] = ranges
                    ptraj = K.PTraj([_Piece(b, e) for b, e in ranges])
                    for t in times:
                        got = int(f(jnp.asarray(tr), jnp.asarray(n, jnp.int32), jnp.asarray(t, jnp.float64)))
                        want = ptraj.nearestIndex(t)
                        if t <= ranges[0][0]:
                            lin = 0
                        elif t >= ranges[-1][1]:
                            lin = n - 1
                        else:
                            lin = next((i for i, (b, e) in enumerate(ranges) if not e < t), 0)
                        assert got == want == lin, (n, pad, t, got, want, lin)
            # unordered ends: the port follows libstdc++'s bisection like the transcription
            rng = np.random.default_rng(7)
            for _ in range(50):
                n = int(rng.integers(2, 40))
                ends = rng.uniform(0.0, 100.0, n)
                ranges = [(float(min(ends[0], 0.0) - 1.0), float(ends[0]))] + [(0.0, float(e)) for e in ends[1:]]
                ranges[-1] = (0.0, 200.0)
                tr = np.zeros((KJ.NP, 2))
                tr[:n] = ranges
                ptraj = K.PTraj([_Piece(b, e) for b, e in ranges])
                for t in rng.uniform(0.0, 120.0, 10):
                    got = int(f(jnp.asarray(tr), jnp.asarray(n, jnp.int32), jnp.asarray(float(t), jnp.float64)))
                    assert got == ptraj.nearestIndex(float(t))
    finally:
        jax.config.update("jax_enable_x64", old)


def _ptraj_pieces(bnoms, ranges, t0s=None, lam=210.0):
    pieces = []
    for i, (b, r) in enumerate(zip(bnoms, ranges)):
        pars = [250.0 + 3.0 * i, lam - 2.0 * i, 100.0 - i, -80.0 + 2.0 * i, 0.7 + 0.01 * i,
                1635.0 if t0s is None else t0s[i]]
        pieces.append(K.LoopHelix(pars, np.diag([25.0, 25.0, 25.0, 25.0, 4e-4, 25.0]), K.ELECTRON_MASS, -1, b, r))
    return pieces


def _device_traj(pieces):
    from trigger.device import kinkal as KJ
    T = {"pars": np.zeros((KJ.NP, 6)), "cov": np.zeros((KJ.NP, 6, 6)), "bnom": np.tile([0.0, 0.0, 1.0], (KJ.NP, 1)),
         "tr": np.zeros((KJ.NP, 2))}
    for i, p in enumerate(pieces):
        T["pars"][i], T["cov"][i], T["bnom"][i], T["tr"][i] = p.pars, np.array(p.cov), p.bnom, p.trange
    return T, len(pieces)


def _with_transforms(KJ, T, n):
    import jax
    g2l, l2g = jax.vmap(KJ.transforms)(T["bnom"])
    return {**T, "g2l": g2l, "l2g": l2g, "n": n}


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_z_time_vs_reference(precision):
    """PiecewiseTrajectory::zTime with LoopHelix::zTime (Offline #2204, KinKal v3.10.0) against the transcription, bit
    for bit: tilted fields (several LoopHelix steps), hints in every piece and outside the range, z planes across the
    pieces; LoopHelix::zTime alone too."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        with jax.enable_x64(True):
            bnoms = [(0.01, -0.02, 1.0), (0.03, 0.01, 0.98), (-0.02, 0.04, 1.02)]
            ranges = [(1600.0, 1625.0), (1625.0, 1650.0), (1650.0, 1700.0)]
            pieces = _ptraj_pieces(bnoms, ranges)
            ptraj = K.PTraj(pieces)
            T, n = _device_traj(pieces)
            Kc = {"mass": jnp.asarray(K.ELECTRON_MASS), "charge": jnp.asarray(-1.0)}
            fz = _jit_strict(lambda T, z, t: KJ.z_time(_with_transforms(KJ, T, n), Kc, z, t))
            fp = _jit_strict(lambda T, i, z, t: KJ.lh_z_time(KJ.pt_piece(_with_transforms(KJ, T, n), i), Kc, z, t))
            Tj = jax.tree.map(jnp.asarray, T)
            nsteps = 0
            for z in (-1500.0, -600.0, -0.5, 0.0, 250.0, 900.0, 1500.0):
                for th in (1590.0, 1600.0, 1612.3, 1625.0, 1640.0, 1660.0, 1699.9, 1710.0):
                    got = float(fz(Tj, jnp.asarray(z), jnp.asarray(th)))
                    want = K.z_time(ptraj, z, th)
                    assert np.float64(got).view(np.int64) == np.float64(want).view(np.int64), (z, th, got, want)
                    for i, p in enumerate(pieces):
                        g = float(fp(Tj, jnp.asarray(i, jnp.int32), jnp.asarray(z), jnp.asarray(th)))
                        w = p.zTime(z, th)
                        assert np.float64(g).view(np.int64) == np.float64(w).view(np.int64), (i, z, th, g, w)
                        nsteps += abs(p.position3(th)[2] - z) >= 1e-6 and abs(p.position3(th + (z - p.position3(
                            th)[2]) / p.velocity(th)[2])[2] - z) >= 1e-6
            assert nsteps > 0                     # cases where one step of the old zTime was not enough
    finally:
        jax.config.update("jax_enable_x64", old)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_pt_t0_vs_reference(precision):
    """PiecewiseTrajectory::t0 (KinKal #231) against the transcription: a self-consistent piece, a front t0 before the
    range (start from the back), a back t0 after it (start from the middle), a 2-cycle that exhausts the 10 moves and
    the fallback to the piece whose t0 is closest to its range; the stock value is checked too."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", precision == "float64")
    try:
        with jax.enable_x64(True):
            bnoms = [(0.0, 0.0, 1.0)] * 3
            ranges = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
            Kc = {"mass": jnp.asarray(K.ELECTRON_MASS), "charge": jnp.asarray(-1.0)}
            f = _jit_strict(lambda T: KJ._pt_t0(_with_transforms(KJ, T, 3), Kc))
            # (piece t0s, KinKal v3.10.0's t0): consistent; front before the range -> back; back after it -> middle ->
            # no consistent piece -> fallback (piece 1 closest); a 2-cycle (10 moves, ends in range); a t0 on a piece
            # end (nearestIndex gives that piece, inRange excludes its end) -> fallback; a run off the end -> fallback
            for t0s, expect in (((15.0, 15.0, 15.0), 15.0), ((-5.0, 12.0, 25.0), 25.0), ((-5.0, 8.0, 40.0), 8.0),
                                ((12.0, 5.0, 25.0), 12.0), ((3.0, 9.0, 27.0), 3.0), ((10.0, 14.0, 25.0), 10.0),
                                ((-5.0, 31.0, 40.0), -5.0)):
                pieces = _ptraj_pieces(bnoms, ranges, t0s)
                T, _ = _device_traj(pieces)
                got = float(f(jax.tree.map(jnp.asarray, T)))
                want = K.PTraj(pieces).t0()
                assert np.float64(got).view(np.int64) == np.float64(want).view(np.int64), (t0s, got, want)
                assert want == expect, (t0s, want)
    finally:
        jax.config.update("jax_enable_x64", old)


def test_local_position_zero_z_sign(x64):
    """LoopHelix::localPosition adds zref (0) to the local z (KinKal v3.10.0): at t = t0 with lam < 0 the product is
    -0.0 and stock's position has +0.0; the port's bits equal the transcription's."""
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ
    h = K.LoopHelix([250.0, -210.0, -300.0, -400.0, 0.7, 1635.0], np.diag([25.0, 25.0, 25.0, 25.0, 4e-4, 25.0]),
                    K.ELECTRON_MASS, -1, (0.0, 0.0, 1.0), (1600.0, 1700.0))
    Kc = {"mass": jnp.asarray(h.mass), "charge": jnp.asarray(float(h.charge))}
    f = _jit_strict(lambda pars, bnom, t: KJ.lh_position3(KJ.piece(pars, jnp.zeros((6, 6)), bnom,
                                                                    jnp.asarray(h.trange)), Kc, t))
    for t in (1635.0, 1650.0):
        got = np.asarray(f(jnp.asarray(h.pars), jnp.asarray(h.bnom), jnp.asarray(t)), np.float64)
        want = np.array(h.position3(t), np.float64)
        assert np.array_equal(got.view(np.int64), want.view(np.int64)), (t, got, want)
    assert np.signbit(h.localPosition(1635.0)[2]) == False          # noqa: E712


def _response_cfg(halfvp):
    return {"useNonLinearDrift": True, "eBins": 12, "eBinWidth": 0.5,
            "eHalfPVScale": [0.90, 0.87, 0.95, 1.02, 1.09, 1.14, 1.17, 1.21, 1.23, 1.24, 1.23, 1.26],
            "defaultHalfPropVelocity": 100.0, "strawHalfPropVelocity": halfvp, "driftOffBins": [0.0, 2.5],
            "driftOffset": [0.0, 0.0], "driftRMSBins": [0.0, 2.5], "signedDriftRMS": [0.1, 0.1],
            "unsignedDriftRMS": [0.2, 0.2], "dRdTScale": 1.0, "driftIgnorePhi": False}


def test_half_prop_v_per_straw(x64):
    """StrawResponse::halfPropV with Offline #2112's per-straw strawHalfPropVelocity (96 values, straw u takes
    u % 96; or one per unique straw) and with the empty list (the default): port equals transcription bit for bit,
    StrawId bits to the unique straw as StrawId::uniqueStraw."""
    import jax.numpy as jnp
    from trigger.device import kinkal as KJ
    rng = np.random.default_rng(13)
    sids = [int(pl << 10) | int(pa << 7) | int(st)
            for pl, pa, st in zip(rng.integers(0, 36, 60), rng.integers(0, 6, 60), rng.integers(0, 96, 60))]
    sids += [0, (35 << 10) | (5 << 7) | 95]
    for halfvp in ([], [float(x) for x in rng.uniform(38.0, 91.0, 96)],
                   [float(x) for x in rng.uniform(38.0, 91.0, KJ.NUSTRAWS)]):
        cfg = _response_cfg(halfvp)
        R = KJ.build_response(cfg)
        ref = K.StrawResponse(cfg, None)
        f = _jit_strict(lambda k, s: KJ.half_prop_v(R, k, s))
        for sid in sids:
            assert int(KJ.unique_straw(np.int64(sid))) == K.unique_straw(sid)
            for kedep in (0.0, 0.7, 2.49, 3.3, 5.6, 9.0):
                got = float(f(jnp.asarray(kedep), jnp.asarray(sid, jnp.int64)))
                assert got == ref.halfPropV(sid, kedep), (len(halfvp), sid, kedep)
    with pytest.raises(ValueError):
        KJ.build_response(_response_cfg([100.0] * 95))


def _cut(**kw):
    c = {"requireCaloCluster": False, "minFitCons": 1e-5, "minNStrawHits": 15, "minMomentum": 80.0,
         "maxMomentum": 200.0, "minTanDip": 0.5, "maxTanDip": 1.2, "maxChi2DOF": 5.0, "maxMomErr": 1.0,
         "minD0": -200.0, "maxD0": 200.0}
    c.update(kw)
    return c


def test_kalseedfilter_config_checks():
    """KalSeedFilter after Offline #2208: minNStrawHits is unsigned, an unknown fitdirection is a configuration
    error."""
    pytest.importorskip("jax")
    from trigger.device import kinkal as KJ
    m = lambda c: {"kalSeedCollections": ["TrigKSFDe:"], "KalSeedCuts": [c]}
    assert KJ.filter_settings(m(_cut()))["cuts"][0]["minnhits"] == 15
    assert KJ.filter_settings(m(_cut(fitdirection="upstream")))["cuts"][0]["dzdt"] == -1.0
    assert KJ.filter_settings(m(_cut(fitdirection="Downstream")))["cuts"][0]["dzdt"] == 1.0
    for bad in (_cut(minNStrawHits=14.5), _cut(minNStrawHits=-1), _cut(fitdirection="sideways")):
        with pytest.raises(ValueError):
            KJ.filter_settings(m(bad))
