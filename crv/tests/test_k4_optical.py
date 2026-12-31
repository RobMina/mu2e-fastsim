"""K4 optical tangents (objective.k4_optical) on the synthetic lookup table of test_expected_mode: step-A tangents
written and loaded as the scan writes them, the table tangents (scintillation: yield and delay shape; Cerenkov: yield
and mean-delay channel; relative units), in float32 and float64, and the noise-free optical block of the split-half
information."""
import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hepsimlib.expected")
jax.config.update("jax_enable_x64", True)

from crvfastsim.objective import k4_optical as K4  # noqa: E402
from scintfibrefastsim.response import expected_jax as EJ  # noqa: E402
from test_expected_mode import _table  # noqa: E402

KEYS = ("y11_scale", "tio2_scale", "refl_reflector", "tau_y11")
THETA0 = {"y11_scale": 1.0, "tio2_scale": 1.0, "refl_reflector": 0.0, "tau_y11": 7.4}
NT = 150


def _write(tmp_path, L, counter="3200_0", seed=3, theta0=THETA0, target=None, keys_of=None):
    """Random step-A files for table L in the layout the step-A driver writes (module docstring); returns their arrays.
    ``keys_of``: {sim type: keys} to write another parameter list for that sim type."""
    rng = np.random.default_rng(seed)
    base = tmp_path / K4.COUNTERS[counter]
    base.mkdir()
    meta = json.dumps(dict(target=target, keys=list(KEYS), blocks={"s0_b0": dict(theta0=theta0)}))
    out = {}
    for st, src in enumerate(K4.SOURCES):
        N = len(L.tables[src].prob)
        z = {}
        for h in K4.HALVES:
            z[f"nall_{h}"] = rng.uniform(10, 100, N)
            z[f"dlog_{h}"] = rng.normal(size=(N, len(KEYS)))
            z[f"dmd_{h}"] = rng.normal(size=(N, len(KEYS)))
            z[f"md_{h}"] = rng.uniform(5, 20, N)
            if st == 0:
                q = rng.normal(size=(N, NT, len(KEYS)))
                z[f"dpmf_{h}"] = (q - q.mean(1, keepdims=True)).astype(np.float32)
        z["gen"] = np.full(N, 1e4)
        np.savez(base / f"tangents_s{st}.npz", **z, keys=np.array((keys_of or {}).get(st, KEYS)), meta=np.array(meta))
        out[src] = z
    return out


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_table_tangents_follow_the_step_a_arrays(tmp_path, dtype):
    L = _table()
    raw = _write(tmp_path, L)
    tg = K4.load(tmp_path, "3200_0")
    assert tg["keys"] == KEYS and tg["theta0"] == THETA0
    et = EJ.ExpectedTable(L, dtype)
    tans = K4.table_tangents(et, tg, "B")
    assert len(tans) == len(KEYS)
    tol = 1e-12 if dtype == "float64" else 1e-5
    for i, k in enumerate(KEYS):
        s = THETA0[k]
        t = tans[i]
        if s == 0:                                                           # theta0 = 0: no relative tangent
            assert jax.tree_util.tree_leaves(t) == []                        # every leaf None (zero)
            continue
        assert all(v is None for v in t["edges"].values()) and t["timed"]["scint"]["delay_edges"] is None
        ref = et.tangent("scint", s * raw["scint"]["dlog_B"][:, i], s * raw["scint"]["dpmf_B"][:, :, i].astype(float))
        for part in ("yield_", "cdf"):
            np.testing.assert_allclose(np.asarray(t["timed"]["scint"][part]), np.asarray(ref["timed"]["scint"][part]),
                                       rtol=tol, atol=tol)
        for src in ("ckscint", "ckfiber"):
            prob = np.asarray(et.timed[src]._yield, np.float64)[:, 0]
            dp = prob * s * raw[src]["dlog_B"][:, i]
            y = np.asarray(t["mean"][src]["yield_"], np.float64)
            np.testing.assert_allclose(y[:, 0], dp, rtol=10 * tol, atol=tol * max(1e-12, np.abs(dp).max()))
            # mean-delay channel: d prob x md + prob x dmd (md from the table's own delay CDF)
            F = np.asarray(et.timed[src]._cdf, np.float64)[:, 0]
            de = np.asarray(et.timed[src].delay_edges, np.float64)
            md = np.sum(0.5 * (de[1:] + de[:-1]) * np.diff(F, axis=1), axis=1)
            exp1 = dp * md + prob * s * raw[src]["dmd_B"][:, i]
            np.testing.assert_allclose(y[:, 1], exp1, rtol=10 * tol, atol=10 * tol * max(1e-12, np.abs(exp1).max()))
            assert t["timed"][src]["cdf"] is None                            # no delay-shape tangent for Cerenkov
    names, per = K4.forward_tangents({"3200_0": L, "other": L}, tmp_path, dtype, keys=("tau_y11", "y11_scale"))
    assert names == ["opt.A.tau_y11", "opt.A.y11_scale", "opt.B.tau_y11", "opt.B.y11_scale"]
    assert list(per) == ["3200_0"] and len(per["3200_0"]) == 4
    a = np.asarray(per["3200_0"][3]["timed"]["scint"]["yield_"])
    np.testing.assert_allclose(a, np.asarray(tans[0]["timed"]["scint"]["yield_"]), rtol=tol, atol=tol)
    with pytest.raises(ValueError):                                          # no table with records
        K4.forward_tangents({"9999_0": L}, tmp_path, dtype)
    with pytest.raises(ValueError):                                          # taken at another target
        K4.forward_tangents({"3200_0": L}, tmp_path, dtype, target="current_psppo_corrected")


def test_step_a_files_must_agree(tmp_path):
    """load refuses sim types of one counter with different parameter lists; absolute tangents refuse counters at
    different theta0 (relative ones take each counter's own)."""
    L = _table()
    _write(tmp_path, L, counter="3200_0")
    _write(tmp_path, L, counter="2370_1", theta0=dict(THETA0, tio2_scale=0.9))
    _write(tmp_path, L, counter="6000_0", keys_of={2: KEYS[::-1]})
    with pytest.raises(ValueError, match="another keys"):
        K4.load(tmp_path, "6000_0")
    tables = {"3200_0": L, "2370_1": L}
    names, per = K4.forward_tangents(tables, tmp_path, "float64")
    assert list(per) == ["3200_0", "2370_1"]
    with pytest.raises(ValueError, match="theta0"):
        K4.forward_tangents(tables, tmp_path, "float64", relative=False)
    K4.forward_tangents(tables, tmp_path, "float64", relative=False, keys=("y11_scale",))


def test_unbiased_block_is_the_cross_product_of_the_halves():
    rng = np.random.default_rng(4)
    keys = ("a", "b")
    n, nobs = 3, 50
    Jo = rng.normal(size=(nobs, n))                    # other parameters, exact
    Jt = rng.normal(size=(nobs, 2))                    # the exact optical tangents
    JA = Jt + 0.3 * rng.normal(size=Jt.shape)         # two noisy halves
    JB = Jt + 0.3 * rng.normal(size=Jt.shape)
    J = np.c_[Jo, JA, JB]
    H = J.T @ J
    gnames = ["o0", "o1", "o2"] + K4.names(keys)
    Hu, nm = K4.unbiased_block(H, gnames, keys)
    assert nm == ["o0", "o1", "o2", "opt.a", "opt.b"]
    np.testing.assert_allclose(Hu[:3, :3], Jo.T @ Jo)
    np.testing.assert_allclose(Hu[:3, 3:], Jo.T @ (0.5 * (JA + JB)))
    np.testing.assert_allclose(Hu[3:, 3:], 0.5 * (JA.T @ JB + JB.T @ JA))
    np.testing.assert_allclose(Hu, Hu.T)


def test_optical_report_removes_the_noise_bias_and_profiles():
    """On a linear-Gaussian toy with exact tangents Jt and two noisy halves: the report's marginal errors are those of
    the exact tangents to the noise of the cross product (and well below the single-half ones' bias), the noise ratio
    sees the added noise, fixing a parameter that shadows an optical one shrinks that one's error."""
    rng = np.random.default_rng(9)
    nobs = 400000
    Jo = rng.normal(size=(nobs, 2))
    Jt = np.c_[rng.normal(size=nobs), 0.3 * rng.normal(size=nobs) + 0.9 * Jo[:, 0]]      # opt.b shadows o.log_atten
    sn = 0.5
    JA = Jt + sn * rng.normal(size=Jt.shape)
    JB = Jt + sn * rng.normal(size=Jt.shape)
    keys = ("a", "b")
    gnames = ["M0.log_atten", "o1"] + K4.names(keys)
    J = np.c_[Jo, JA, JB]
    S = J.T @ J
    rep = K4.optical_report(S, gnames, keys)
    Jx = np.c_[Jo, Jt]
    cov = np.linalg.inv(Jx.T @ Jx)
    for i, k in enumerate(keys):
        assert rep["sigma"][k] == pytest.approx(np.sqrt(cov[2 + i, 2 + i]), rel=0.02)
        assert rep["noise_ratio"][k] == pytest.approx(sn ** 2 / np.mean(Jt[:, i] ** 2), rel=0.05)
    assert not rep["indefinite"] and len(rep["weakest"]) == 2
    fixed = K4.optical_report(S, gnames, keys, fixed=("*.log_atten",))
    covf = np.linalg.inv(Jx[:, 1:].T @ Jx[:, 1:])
    assert fixed["sigma"]["b"] == pytest.approx(np.sqrt(covf[2, 2]), rel=0.02)
    assert fixed["sigma"]["b"] < 0.5 * rep["sigma"]["b"]


def test_optical_report_profiles_without_the_coupling_noise():
    """With many other parameters (here half as many as observations) the profiled term carries the couplings' noise
    once per other direction: profiling with the mean of the halves overstates sigma (by ~40% here), the cross product
    of the halves' couplings does not."""
    rng = np.random.default_rng(21)
    nobs, no, sn = 6000, 3000, 1.0
    Jo = rng.normal(size=(nobs, no))
    Jt = rng.normal(size=(nobs, 2))
    JA = Jt + sn * rng.normal(size=Jt.shape)
    JB = Jt + sn * rng.normal(size=Jt.shape)
    keys = ("a", "b")
    gnames = [f"o{i}" for i in range(no)] + K4.names(keys)
    J = np.c_[Jo, JA, JB]
    S = J.T @ J
    rep = K4.optical_report(S, gnames, keys)
    Jx = np.c_[Jo, Jt]
    exact = np.sqrt(np.diag(np.linalg.inv(Jx.T @ Jx))[no:])
    Hu, _ = K4.unbiased_block(S, gnames, keys)
    mean = np.sqrt(np.diag(np.linalg.inv(Hu))[no:])      # profiled through the mean couplings
    for i, k in enumerate(keys):
        assert rep["sigma"][k] == pytest.approx(exact[i], rel=0.08)
        assert mean[i] > 1.25 * exact[i]
    assert not rep["indefinite"] and rep["unresolved"] == []


def test_optical_report_isolates_an_unresolved_key():
    """A key whose cross-half information is negative (the halves disagree in sign) is reported unresolved with an
    infinite sigma; the other keys keep their errors."""
    rng = np.random.default_rng(5)
    nobs = 200000
    Jo = rng.normal(size=(nobs, 2))
    Jt = rng.normal(size=(nobs, 2))
    x = rng.normal(size=nobs)
    sn = 0.3
    JA = np.c_[Jt + sn * rng.normal(size=Jt.shape), x]
    JB = np.c_[Jt + sn * rng.normal(size=Jt.shape), -x]
    keys = ("a", "b", "c")
    gnames = ["o0", "o1"] + K4.names(keys)
    J = np.c_[Jo, JA, JB]
    rep = K4.optical_report(J.T @ J, gnames, keys)
    assert rep["unresolved"] == ["c"] and rep["indefinite"]
    assert rep["sigma"]["c"] == float("inf")
    Jx = np.c_[Jo, Jt]
    exact = np.sqrt(np.diag(np.linalg.inv(Jx.T @ Jx))[2:])
    for i, k in enumerate(("a", "b")):
        assert rep["sigma"][k] == pytest.approx(exact[i], rel=0.05)
    assert np.isnan(rep["correlation"][2][0]) and rep["correlation"][0][0] == pytest.approx(1.0)
