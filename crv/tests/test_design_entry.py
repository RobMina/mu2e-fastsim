"""Design muon sample on the device: overburden transport against the host reference, the device-CRY builder's
bookkeeping and the entry-sample comparison; synthetic world, no experiment data."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

jax = pytest.importorskip("jax")
from crvfastsim import transport as TR                       # noqa: E402
from crvfastsim.design import device_sample as DS            # noqa: E402
from crvfastsim.design import fom as F                       # noqa: E402
from crvfastsim.design import sample as S                    # noqa: E402
from mu2efastsim import eloss, materials                     # noqa: E402
from mu2efastsim import precision as dprec                   # noqa: E402
from mu2efastsim import transport as core_tr                 # noqa: E402

Y_PLANE = 3252.0
# the same draws evaluated in another program shape (vmapped batches) agree to rounding: positions to ~1e-15 relative
# in float64, ~1e-6 in float32 (a float32 ulp is 2.4e-4 mm at the plane)
ROUND = dict(rtol=2e-5, atol=1e-2) if dprec.SINGLE else dict(rtol=1e-12, atol=1e-8)


def _geom():
    return SimpleNamespace(nbars=1, center=np.array([[-3904.0, Y_PLANE - 10.8, 8000.0]]),
                           halflen=np.array([[3000.0, 10.0, 6000.0]]))


def _box(mat, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    planes = np.c_[np.r_[np.eye(3), -np.eye(3)], np.r_[hi, -lo]]
    return (mat, planes, lo, hi)


def _world():
    """1 m of concrete 1-2 m above the plane and a 0.5 m steel plate higher up, both wider than the proxy region."""
    pieces = [_box("CONCRETE_MARS", (-20000, Y_PLANE + 1000, -20000), (20000, Y_PLANE + 2000, 30000)),
              _box("MildSteel", (-20000, Y_PLANE + 6000, -20000), (20000, Y_PLANE + 6500, 30000))]
    return TR.banded_world(pieces, TR.band_edges(Y_PLANE))


_ENTRY_WORLD = S.EntryWorld      # the class itself (tests monkeypatch S.EntryWorld with factories)


def _prepared():
    w = _world()
    ew = _ENTRY_WORLD.__new__(_ENTRY_WORLD)
    ew.geom, ew.y_plane, ew.world, ew.edges, ew._device = _geom(), Y_PLANE, w, w.edges, None
    return ew


def _gen(n, seed=3, p=(300.0, 20000.0)):
    rng = np.random.default_rng(seed)
    d = np.stack([rng.normal(0, 0.2, n), -np.ones(n), rng.normal(0, 0.2, n)], 1)
    d /= np.linalg.norm(d, axis=1)[:, None]
    end = np.stack([rng.uniform(-4800, -3000, n), np.zeros(n), rng.uniform(5000, 12000, n)], 1)
    o = end - d * (15000.0 / -d[:, 1])[:, None]
    mom = np.exp(rng.uniform(*np.log(p), n))
    pv = mom[:, None] * d
    return pd.DataFrame(dict(run=1400, subrun=1, event=np.arange(n), idx=0, pdg=np.where(rng.random(n) < .5, 13, -13),
                             x=o[:, 0], y=o[:, 1], z=o[:, 2], px=pv[:, 0], py=pv[:, 1], pz=pv[:, 2], t=0.0))


def _spreads(x):
    """(1.4826 MAD, std of the values inside the 99.9 % |x| quantile): the scattering width without the far tail. The
    plain std is not used: one muon that barely survives (a few MeV/c at the plane, Highland angle of tens of rad)
    lands ~100 m away and sets it alone, and which muons barely survive differs between the host and device streams."""
    mad = 1.4826 * np.median(np.abs(x - np.median(x)))
    return mad, x[np.abs(x) <= np.quantile(np.abs(x), 0.999)].std()


def _far_fractions(xh, xd, k=5.0):
    """Fractions of host and device values beyond k times their mean 1.4826 MAD, and the 5-sigma binomial limit on their
    difference: the far tail, which _spreads leaves out, compared as a rate."""
    t = k * 0.5 * (_spreads(xh)[0] + _spreads(xd)[0])
    fh, fd = np.mean(np.abs(xh) > t), np.mean(np.abs(xd) > t)
    f = 0.5 * (fh + fd)
    return fh, fd, 5 * np.sqrt(max(f * (1 - f), 1.0 / len(xh)) * 2 / len(xh))


def _tails(oh, od, line, p0, ph, pd_, both, k):
    """Failure message: the largest |displacement| of each side with its momenta, and the spreads without them."""
    out = []
    for tag, o2, p2 in (("host", oh, ph), ("device", od, pd_)):
        x = (o2 - line)[both, k]
        top = np.argsort(-np.abs(x))[:5]
        rest = np.delete(x, top)
        mad = 1.4826 * np.median(np.abs(x - np.median(x)))
        out.append(f"{tag}: n {len(x)} std {x.std():.1f} std-without-top5 {rest.std():.1f} 1.4826*MAD {mad:.1f}; top5 "
                   + ", ".join(f"{x[i]:.0f} mm (p0 {p0[both][i]:.0f}, p {p2[both][i]:.1f})" for i in top))
    return " | ".join(out)


def test_device_world_matches_host_reference():
    ew = _prepared()
    g = _gen(20000)
    o = g[["x", "y", "z"]].to_numpy()
    p0 = np.linalg.norm(g[["px", "py", "pz"]].to_numpy(), axis=1)
    d = g[["px", "py", "pz"]].to_numpy() / p0[:, None]
    rng = np.random.default_rng(5)
    pp, xx0, alive, bxx0, bh = TR.world_loss(rng, o, d, p0, ew.world, ew.edges)
    pm = np.maximum(np.sqrt(p0 * np.maximum(pp, 1.0)), 1.0)
    oh, dh, _ = core_tr.msc_to_plane(rng, o, d, pm, Y_PLANE, eloss.radiation_length_mm(materials.AIR), xx0, bxx0, bh)
    od, dd, pd_, ad = ew.device(batch_size=4096).run(o, d, p0, seed=11)
    np.testing.assert_allclose(od[:, 1], Y_PLANE, atol=0.1 if dprec.SINGLE else 1e-6)   # float32: o + s d from 15 m
    assert abs(ad.mean() - alive.mean()) < 5 * np.sqrt(alive.mean() * (1 - alive.mean()) * 2 / len(alive))
    both = alive & ad
    loss_h, loss_d = (p0 - pp)[both], (p0 - pd_)[both]
    se = np.sqrt(loss_h.var() / both.sum() + loss_d.var() / both.sum())
    assert abs(loss_h.mean() - loss_d.mean()) < 5 * se
    line = o + d * ((o[:, 1] - Y_PLANE) / -d[:, 1])[:, None]
    for k in (0, 2):
        for sh, sd in zip(_spreads((oh - line)[both, k]), _spreads((od - line)[both, k])):
            assert abs(sd / sh - 1) < 0.05, _tails(oh, od, line, p0, pp, pd_, both, k)
        for th, td in zip(_spreads((dh - d)[both, k]), _spreads((dd - d)[both, k])):
            assert abs(th / td - 1) < 0.05, f"direction spreads host {th:.4g} device {td:.4g} (axis {k})"
        for xh, xd, what in (((oh - line)[both, k], (od - line)[both, k], "position"),
                             ((dh - d)[both, k], (dd - d)[both, k], "direction")):
            fh, fd, lim = _far_fractions(xh, xd)
            assert abs(fh - fd) < lim, f"{what} far-tail fractions host {fh:.4f} device {fd:.4f} > {lim:.4f} (axis {k})"
    again = ew.device().run(o, d, p0, seed=11)
    for a, b in zip(again, (od, dd, pd_, ad)):
        np.testing.assert_array_equal(a, b)


def test_crv_entry_states_backends_agree_and_count():
    ew = _prepared()
    g = _gen(30000, seed=7)
    host = S.crv_entry_states(g, None, None, np.random.default_rng(1), prepared=ew)
    dev = S.crv_entry_states(g, None, None, np.random.default_rng(1), backend="jax", prepared=ew)
    for m in (host, dev):
        assert m["n_generated_events"] == m["n_generated_muons"] == 30000
        assert len(m["p"]) == len(m["p_generated"]) == len(m["event_key"])
        assert F.proxy_hits(m["origin"], m["direction"]).all()
        assert (m["p"] <= m["p_generated"]).all()
    n_h, n_d = len(host["p"]), len(dev["p"])
    assert abs(n_h - n_d) < 5 * np.sqrt(n_h + n_d)
    assert dev["n_preselected"] == host["n_preselected"]
    with pytest.raises(ValueError, match="backend"):
        S.crv_entry_states(g, None, None, np.random.default_rng(1), backend="other", prepared=ew)


def test_entry_transport_rejects_upward_lines():
    ew = _prepared()
    with pytest.raises(ValueError, match="downward"):
        ew.device().run(np.zeros((1, 3)), np.array([[0.0, 1.0, 0.0]]), np.ones(1), seed=1)


def test_entry_compare_identical_and_scaled(tmp_path):
    ew = _prepared()
    m = S.crv_entry_states(_gen(20000), None, None, np.random.default_rng(2), prepared=ew)
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    DS.save(a, m, F.PROXY)
    m2 = dict(m, n_generated_events=2 * m["n_generated_events"])
    DS.save(b, m2, F.PROXY)
    out = DS.entry_compare([str(a), str(a), str(b)])
    same, half = out["samples"][1], out["samples"][2]
    assert same["rate_ratio"] == 1.0 and half["rate_ratio"] == 0.5
    for k, s in same["spectra"].items():
        assert s["chi2"] == 0.0 and s["ks_p"] == 1.0, k
    assert half["spectra"]["p"]["chi2"] > 0
    assert json.loads(str(np.load(a)["provenance"])) == {}


def _mock_build(monkeypatch, tmp_path):
    """DS.build on a synthetic CRY source (pandas gen tables, 0.5 s live time per event) and the synthetic world:
    (gdml, counters, the EntryWorld build uses)."""
    class Source:
        def __init__(self, config, seed, require_gpu, selected_capacity):
            assert config == "cfg" and not require_gpu and selected_capacity == 99
            self.subrun = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def generate(self, n, run, subrun):
            self.subrun.append(subrun)
            g = _gen(n, seed=subrun + 7 * run)
            g["run"], g["subrun"] = run, subrun
            return g, pd.DataFrame({"livetime": [0.5 * n]}), {"generator": "jax-cry-1.7", "device": "cpu"}

    import mu2efastsim.cosmic_cry as CC
    import mu2efastsim.cry_device as CD
    monkeypatch.setitem(CC.PRESETS, "run2", lambda gdml: "cfg")
    monkeypatch.setattr(CD, "DeviceCosmicSource", Source)
    ew = _prepared()
    monkeypatch.setattr(S, "EntryWorld", lambda gdml, counters: ew)
    gdml, counters = tmp_path / "x.gdml", tmp_path / "c.txt"
    gdml.write_text("<gdml/>")
    counters.write_text("counters")
    return str(gdml), str(counters), ew


def test_run_many_is_run():
    # several runs' batches through the vmapped program (groups of 3, the last one padded) give run's rows: the same
    # survivors, and the same lines and momenta to rounding (XLA evaluates the batched program in another order)
    from crvfastsim.design.entry_jax import EntryTransport
    ew = _prepared()
    dev = EntryTransport(ew.geom, ew.world, batch_size=64, group=3)
    jobs = []
    for k, n in enumerate((150, 0, 64, 200)):          # 3 + 0 + 1 + 4 batches of 64: groups of 3, 3 and 2 (padded)
        g = _gen(n, seed=20 + k)
        pv = g[["px", "py", "pz"]].to_numpy()
        p = np.linalg.norm(pv, axis=1)
        jobs.append((g[["x", "y", "z"]].to_numpy(), pv / p[:, None], p, 1000 + 3 * k))
    many = dev.run_many(jobs)
    for job, got in zip(jobs, many):
        ref = dev.run(*job)
        np.testing.assert_array_equal(ref[3], got[3])
        for a, b in zip(ref[:3], got[:3]):
            np.testing.assert_allclose(b, a, **ROUND)
    assert any(r[3].any() for r in many) and not all(r[3].all() for r in many if len(r[3]))


def test_run_many_group_default_by_backend(monkeypatch):
    # one batch per program on a CPU backend (no padded batches, one batch of intermediates); GROUP_ROWS // batch on
    # other backends; the group changes no draw (keys per (seed, batch)) and the rows agree with run's to rounding
    from crvfastsim.design import entry_jax as EJ
    monkeypatch.setattr(EJ.jax, "default_backend", lambda: "gpu")
    assert EJ.default_group(4096) == EJ.GROUP_ROWS // 4096 and EJ.default_group(1 << 20) == 1
    monkeypatch.setattr(EJ.jax, "default_backend", lambda: "cpu")
    assert EJ.default_group(4096) == 1
    monkeypatch.undo()
    ew = _prepared()
    jobs = []
    for k, n in enumerate((150, 64, 200)):
        g = _gen(n, seed=40 + k)
        pv = g[["px", "py", "pz"]].to_numpy()
        p = np.linalg.norm(pv, axis=1)
        jobs.append((g[["x", "y", "z"]].to_numpy(), pv / p[:, None], p, 2000 + k))
    one = EJ.EntryTransport(ew.geom, ew.world, batch_size=64, group=1).run_many(jobs)
    three = EJ.EntryTransport(ew.geom, ew.world, batch_size=64, group=3).run_many(jobs)
    for a, b in zip(one, three):
        np.testing.assert_array_equal(a[3], b[3])
        for x, y in zip(a[:3], b[:3]):
            np.testing.assert_allclose(x, y, **ROUND)


def test_build_rows_are_the_per_chunk_entry_states(monkeypatch, tmp_path):
    # build preselects every chunk and transports them together (run_many); the sample is the concatenation of
    # crv_entry_states per chunk with the chunk's own rng, row for row (the same muons; values to rounding)
    gdml, counters, ew = _mock_build(monkeypatch, tmp_path)
    made = []

    def factory(g, c):                                  # the first world is ew (the reference below uses it)
        made.append(g)
        return ew if len(made) == 1 else _prepared()

    monkeypatch.setattr(S, "EntryWorld", factory)
    out = DS.build("run2", gdml, counters, 25000, seed=4, chunk=10000, require_gpu=False, selected_capacity=99)
    ref = []
    for i, n in enumerate((10000, 10000, 5000)):
        g = _gen(n, seed=i + 1 + 7 * 1400)
        g["run"], g["subrun"] = 1400, i + 1
        rng = np.random.default_rng(np.random.SeedSequence([4, i, 0x454E54]))
        ref.append(S.crv_entry_states(g, gdml, counters, rng, F.PROXY, backend="jax", prepared=ew))
    for k in ("p_generated", "event_key"):
        np.testing.assert_array_equal(out[k], np.concatenate([r[k] for r in ref]))
    for k in ("origin", "direction", "p"):
        np.testing.assert_allclose(out[k], np.concatenate([r[k] for r in ref]), **ROUND)
    for k in DS._COUNTS:
        assert out[k] == sum(r[k] for r in ref)
    assert len(out["p"]) > 100 and out["n_ranged_out"] > 0
    again = DS.build("run2", gdml, counters, 25000, seed=4, chunk=10000, require_gpu=False, selected_capacity=99)
    np.testing.assert_array_equal(again["origin"], out["origin"])
    assert made == [gdml]                               # one world per process for the same inputs and batch
    small = DS.build("run2", gdml, counters, 5000, seed=4, chunk=10000, require_gpu=False, selected_capacity=99,
                     transport_batch=1024)
    assert made == [gdml, gdml]                         # a new batch size builds its own
    from crvfastsim.design.entry_jax import default_group   # 1 on a CPU backend, GROUP_ROWS // batch otherwise
    assert (small["provenance"]["transport_batch"], small["provenance"]["transport_group"]) == (1024, default_group(1024))
    assert (out["provenance"]["transport_batch"], out["provenance"]["transport_group"]) == (4096, default_group(4096))


def test_device_build_bookkeeping(monkeypatch, tmp_path):
    calls = []
    gdml, counters, ew = _mock_build(monkeypatch, tmp_path)
    real = S.preselect

    def spy(gen, *a, **kw):
        calls.append(len(gen))
        return real(gen, *a, **kw)

    monkeypatch.setattr(S, "preselect", spy)
    out = DS.build("run2", gdml, counters, 25000, seed=4, chunk=10000, require_gpu=False, selected_capacity=99)
    assert calls == [10000, 10000, 5000]
    assert out["n_generated_events"] == 25000 and out["live_seconds"] == 12500.0
    assert len(out["p"]) == len(out["event_key"]) and set(out["event_key"][:, 1]) <= {1, 2, 3}
    assert out["provenance"]["cry"]["generator"] == "jax-cry-1.7" and out["provenance"]["transport"] == "jax"
    path, small = tmp_path / "s.npz", tmp_path / "s2.npz"
    DS.save(path, out, F.PROXY)
    sub = DS.subset(path, 2, small)
    assert sub["n_generated_events"] == 20000 and len(sub["p"]) == int((out["event_key"][:, 1] <= 2).sum())
    assert json.loads(str(np.load(small)["provenance"]))["chunks"] == 2
    with pytest.raises(ValueError, match="cannot take"):
        DS.subset(path, 3, small)
    assert any("rate ratio" in s for s in DS.summary_lines(DS.entry_compare([str(path), str(small)])))
    assert out["provenance"]["run"] == 1400 and set(out["event_key"][:, 0]) == {1400}
    assert out["provenance"]["world"]["gdml_sha256"] == DS._sha256(gdml) and "cryjax" in out["provenance"]["code"]

    shard2 = tmp_path / "s_r2.npz"
    out2 = DS.build("run2", gdml, counters, 25000, seed=5, chunk=10000, require_gpu=False, selected_capacity=99,
                    run=1501)
    DS.save(shard2, out2, F.PROXY)
    merged = tmp_path / "m.npz"
    m = DS.merge([str(path), str(shard2)], merged)
    z = np.load(merged)
    assert len(z["p"]) == len(out["p"]) + len(out2["p"]) and int(z["n_generated_events"]) == 50000
    assert float(z["live_seconds"]) == 25000.0
    assert int(z["n_preselected"]) == out["n_preselected"] + out2["n_preselected"]
    assert np.array_equal(z["event_key"], np.concatenate([out["event_key"], out2["event_key"]]))
    prov = json.loads(str(z["provenance"]))
    assert [s["run"] for s in prov["merged_from"]] == [1400, 1501] and prov["events"] == 50000
    assert [s["seed"] for s in prov["merged_from"]] == [4, 5] and len(prov["merged_from"][0]["sha256"]) == 64
    cmp = DS.entry_compare([str(merged), str(path)])["samples"][1]
    assert cmp["live_rate_ratio"] == pytest.approx(cmp["rate_ratio"])   # live time 0.5 s per event in both
    assert m["live_seconds"] == 25000.0
    with pytest.raises(ValueError, match="repeat a seed"):
        DS.merge([str(path), str(path)], tmp_path / "bad.npz")
    same_run = tmp_path / "s_r3.npz"
    DS.save(same_run, dict(out2, provenance=dict(out2["provenance"], seed=6, run=1400),
                           event_key=out2["event_key"] * [0, 1, 1] + [1400, 0, 0]), F.PROXY)
    with pytest.raises(ValueError, match="repeat a run"):
        DS.merge([str(path), str(same_run)], tmp_path / "bad.npz")
    other = tmp_path / "s_r4.npz"
    DS.save(other, dict(out2, provenance=dict(out2["provenance"], seed=7, chunk=5000)), F.PROXY)
    with pytest.raises(ValueError, match="chunk"):
        DS.merge([str(path), str(other)], tmp_path / "bad.npz")
    thick = tmp_path / "thick.gdml"
    thick.write_text("<gdml>thicker</gdml>")
    out3 = DS.build("run2", str(thick), counters, 10000, seed=8, chunk=10000, require_gpu=False, selected_capacity=99,
                    run=1503)
    DS.save(tmp_path / "s_r5.npz", out3, F.PROXY)
    with pytest.raises(ValueError, match="world"):               # a different overburden
        DS.merge([str(path), str(tmp_path / "s_r5.npz")], tmp_path / "bad.npz")
    two_runs = tmp_path / "s_r6.npz"
    DS.save(two_runs, dict(out2, provenance=dict(out2["provenance"], seed=9, run=1504),
                           event_key=out2["event_key"] + (np.arange(len(out2["event_key"])) % 2)[:, None] * [1, 0, 0]),
            F.PROXY)
    with pytest.raises(ValueError, match="one run"):
        DS.merge([str(path), str(two_runs)], tmp_path / "bad.npz")
    empty = tmp_path / "s_r7.npz"                               # a shard with no muons merges (run from provenance)
    arrays = ("origin", "direction", "p", "p_generated", "event_key")
    DS.save(empty, dict(out2, provenance=dict(out2["provenance"], seed=10, run=1505),
                        **{k: out2[k][:0] for k in arrays}), F.PROXY)
    m3 = DS.merge([str(path), str(shard2), str(empty)], tmp_path / "m3.npz")
    assert len(m3["p"]) == len(m["p"]) and m3["n_generated_events"] == 75000
    with pytest.raises(ValueError, match="already a merged"):
        DS.merge([str(merged), str(empty)], tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="merged sample"):
        DS.subset(merged, 1, tmp_path / "bad.npz")


def test_materials_without_constants_follow_the_host_rule():
    from crvfastsim.design import entry_jax as EJ
    pieces = [_box("CONCRETE_MARS", (-20000, Y_PLANE + 1000, -20000), (20000, Y_PLANE + 2000, 30000)),
              _box("NoSuchMaterial", (-20000, Y_PLANE + 3000, -20000), (20000, Y_PLANE + 4000, 30000))]
    w = TR.banded_world(pieces, TR.band_edges(Y_PLANE))
    sub, names = EJ.host_material_rule(w)
    assert names == ["NoSuchMaterial"]
    assert {q[0] for q in sub._pieces} == {"CONCRETE_MARS"} and np.array_equal(sub.edges, w.edges)
    assert EJ.host_material_rule(_world())[1] == []
    ew = _prepared()
    ew.world, ew._device = w, None
    g = _gen(4000, seed=9)
    host = S.crv_entry_states(g, None, None, np.random.default_rng(1), prepared=ew)
    dev = S.crv_entry_states(g, None, None, np.random.default_rng(1), backend="jax", prepared=ew)
    assert dev["concrete_substituted"] == ["NoSuchMaterial"]
    assert abs(np.mean(host["p_generated"] - host["p"]) / np.mean(dev["p_generated"] - dev["p"]) - 1) < 0.03
