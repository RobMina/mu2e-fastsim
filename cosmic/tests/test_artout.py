"""cosmicfastsim.artout: the tables the art injection reads (FamilyTableSource, StrawGasStepsFromTable)."""
import numpy as np
import pandas as pd
import pytest

uproot = pytest.importorskip("uproot")

from cosmicfastsim import artout as ao  # noqa: E402


def tables(seed=3, **kw):
    return ao.synthetic_tables(np.random.default_rng(seed), **kw)


def test_synthetic_tables_write_and_read_back(tmp_path):
    fam, live, trees = tables()
    path = str(tmp_path / "t.root")
    res = ao.write_art_tables(path, fam, live, trees, "main", event_weight_sum=1.0)
    assert res["n_events"] == len(fam) and res["n_subruns"] == 2
    assert res["livetime_s"] == pytest.approx(live.livetime_s.sum())
    assert res["n_negative"] >= 1                       # the 0.6-weight events with two or more families
    with uproot.open(path) as f:
        for name in ("families", "livetime", "particles", "gen", "sgsteps", "crvsteps", "calosteps"):
            assert isinstance(f[f"dump/{name}"], uproot.TTree)      # art reads TTrees, not RNTuples
        got = f["dump/families"].arrays(library="pd")
    assert "stream" not in got.columns and "scheme" not in got.columns   # numbers only
    assert np.array_equal(got.ev % ao.STRIDE, got.j) and np.array_equal(got.ev // ao.STRIDE, got.n)
    sums = got.groupby(["run", "subrun", "n"]).weight.sum()
    assert np.allclose(sums, 1.0)
    back = ao.read_tables(path)
    assert len(back["livetime"]) == 2


def test_numbering_and_weights_checked():
    fam, live, trees = tables()
    bad = fam.copy()
    bad.loc[1, "j"] = 7
    with pytest.raises(ao.ArtTableError, match="not n"):
        ao.check_families(bad)
    dup = pd.concat([fam, fam.iloc[:1]])
    with pytest.raises(ao.ArtTableError, match="repeated"):
        ao.check_families(dup)
    nan = fam.copy()
    nan.loc[0, "weight"] = np.nan
    with pytest.raises(ao.ArtTableError, match="not finite"):
        ao.check_families(nan)
    big = fam.copy()
    big.loc[0, ["ev", "n", "j"]] = [600000 * ao.STRIDE, 600000, 0]
    with pytest.raises(ao.ArtTableError, match="int"):
        ao.check_families(big)
    off = fam.copy()
    off.loc[0, "weight"] += 0.1
    with pytest.raises(ao.ArtTableError, match="add up"):
        ao.check_families(off, event_weight_sum=1.0)
    ao.check_families(off)                               # without the sum check (tables of kept events only)


def test_mudif_base_weight():
    assert ao.MUDIF_BASE_WEIGHT == pytest.approx(0.02250, abs=1e-5)


def test_livetime_and_events_checked(tmp_path):
    fam, live, trees = tables()
    with pytest.raises(ao.ArtTableError, match="no row"):
        ao.check_livetime(live.iloc[:1], fam)
    zero = live.copy()
    zero.loc[0, "livetime_s"] = 0.0
    with pytest.raises(ao.ArtTableError, match="positive"):
        ao.check_livetime(zero)
    orphan = {k: v.copy() for k, v in trees.items()}
    orphan["sgsteps"].loc[0, "sp"] = 99
    with pytest.raises(ao.ArtTableError, match="no particle"):
        ao.check_events(orphan, fam)
    stray = {k: v.copy() for k, v in trees.items()}
    stray["calosteps"].loc[0, "ev"] = 999 * ao.STRIDE
    with pytest.raises(ao.ArtTableError, match="not in the families"):
        ao.check_events(stray, fam)
    with pytest.raises(ao.ArtTableError, match="unknown trees"):
        ao.write_art_tables(str(tmp_path / "x.root"), fam, live, {**trees, "vdsteps": trees["sgsteps"]})
    with pytest.raises(ao.ArtTableError, match="stream"):
        ao.write_art_tables(str(tmp_path / "x.root"), fam, live, trees, stream="decay")


def test_streams_are_written_apart(tmp_path):
    fam, live, trees = tables()
    fam2 = pd.concat([fam, fam.assign(stream="mudif", weight=fam.weight * ao.MUDIF_BASE_WEIGHT)])
    live2 = pd.concat([live, live.assign(stream="mudif", livetime_s=live.livetime_s * 3)])
    trees2 = {k: pd.concat([v.assign(stream="main"), v.assign(stream="mudif")]) for k, v in trees.items()}
    main = ao.write_art_tables(str(tmp_path / "main.root"), fam2, live2, trees2, "main", event_weight_sum=1.0)
    dif = ao.write_art_tables(str(tmp_path / "mudif.root"), fam2, live2, trees2, "mudif",
                              event_weight_sum=ao.MUDIF_BASE_WEIGHT)
    assert main["n_events"] == dif["n_events"] == len(fam)
    assert dif["livetime_s"] == pytest.approx(3 * main["livetime_s"])


def test_steps_keyed_by_ev_only(tmp_path):
    fam, live, trees = tables(subruns=(1,))
    no_rs = {k: v.drop(columns=["run", "subrun"]) for k, v in trees.items()}
    ao.write_art_tables(str(tmp_path / "a.root"), fam, live, no_rs)
    fam2, live2, trees2 = tables(subruns=(1, 2))                  # the same ev in two subruns
    with pytest.raises(ao.ArtTableError, match="ev repeats"):
        ao.write_art_tables(str(tmp_path / "b.root"), fam2, live2,
                            {k: v.drop(columns=["run", "subrun"]) for k, v in trees2.items()})


def _dump(path, both=False, restart=False):
    """A dumper output (StrawGasStepTableDumper, writeCosmicTables) of three source events: a muon (key 1) with two
    daughters (2, 3); 2 has a granddaughter 4 with tracker steps, 3 has none (with both: 3 has one too). With restart
    the muon (1) is the stage-1 primary and its continuation 5 (same species) the parent of 2 and 3 and the owner of
    the muon's tracker steps, as in a stage-2 dts."""
    from mu2efastsim.tables import write
    ev = [(1430, 5, e) for e in (11, 12, 13)]
    state = {c: 0.0 for c in ao.PARTICLE_STATE}
    parts = [dict(run=r, subrun=s, event=e, key=k, parent=p, pdg=g, isprim=int(k == 1), genidx=0 if k == 1 else -1,
                  ccode=56 if k == 1 else 2, scode=0, **state)
             for r, s, e in ev for k, p, g in
             (((1, -1, 13), (5, 1, 13), (2, 5, 11), (3, 5, 22), (4, 2, 11)) if restart else
              ((1, -1, 13), (2, 1, 11), (3, 1, 22), (4, 2, 11)))]
    mu = 5 if restart else 1
    sgs = [dict(run=r, subrun=s, event=e, plane=0, panel=0, straw=i, shape=0, ion=0, sp=sp, eion=1e-3, len=5.0,
                width=0.1, x0=0.0, y0=0.0, z0=0.0, x1=0.0, y1=0.0, z1=0.0, px=0.0, py=0.0, pz=100.0, t=500.0)
           for r, s, e in ev for i, sp in enumerate((mu, mu, 4, 3) if both else (mu, mu, 4))]
    crv = [dict(run=r, subrun=s, event=e, bar=1, sp=1, edep=5.0, x0=0.0, y0=0.0, z0=0.0, x1=0.0, y1=0.0, z1=0.0,
                px0=0.0, py0=0.0, pz0=0.0, p1=0.0, len=1.0, t0=1.0, t1=2.0) for r, s, e in ev]
    calo = [dict(run=r, subrun=s, event=e, volume=3, sp=sp, n_compress=1, time=600.0, energy_g4=1.0, energy_birks=1.0,
                 momentum_in=1.0, pos_x=0.0, pos_y=0.0, pos_z=0.0) for r, s, e in ev for sp in (1, 4)]
    gen = [dict(run=r, subrun=s, event=e, idx=0, pdg=13, genid=38, x=0.0, y=0.0, z=0.0, px=0.0, py=0.0, pz=-1e3,
                e=1e3, t=0.0) for r, s, e in ev]
    surf = [dict(run=r, subrun=s, event=e, surf=0, sindex=0, sp=4, edep=0.0, x0=0.0, y0=0.0, z0=0.0, x1=0.0, y1=0.0,
                 z1=0.0, px=0.0, py=0.0, pz=0.0, t=0.0) for r, s, e in ev]
    traj = [dict(run=r, subrun=s, event=e, sp=1, ipt=0, x=0.0, y=0.0, z=0.0, t=0.0, ke=1.0) for r, s, e in ev]
    sub = pd.DataFrame([dict(run=1430, subrun=5, livetime=2.0, primaries=7, area=1.0, low_e=1.0, high_e=2.0,
                             flux_constant=3.0, gen_count=100)])
    write(path, {"particles": pd.DataFrame(parts), "sgsteps": pd.DataFrame(sgs), "crvsteps": pd.DataFrame(crv),
                 "calosteps": pd.DataFrame(calo), "gen": pd.DataFrame(gen), "surfsteps": pd.DataFrame(surf),
                 "trajpts": pd.DataFrame(traj), "subruns": sub}, as_ttree=True)


def test_split_dump(tmp_path):
    dump = str(tmp_path / "dump.root")
    _dump(dump)
    fam, live, trees = ao.split_dump(dump, np.random.default_rng(0), factor=10)
    # only daughter 2 (with tracker steps through 4) becomes a family; 3 has none
    assert sorted(fam.j.unique()) == [0, 1]
    assert np.array_equal(fam.ev, fam.n * ao.STRIDE + fam.j) and set(fam.src_event) == {11, 12, 13}
    assert np.allclose(fam[fam.j == 1].weight, 0.1) and np.allclose(fam[fam.j == 0].weight, 0.9)
    sgs = trees["sgsteps"]
    stripped = sgs[sgs.ev % ao.STRIDE == 0]
    family = sgs[sgs.ev % ao.STRIDE == 1]
    # the rest of the event in both, the family's own steps only in its event
    assert set(stripped.sp) == {1} and family.ev.nunique() == 3
    assert all(sorted(g.sp) == [1, 1, 4] for _, g in family.groupby("ev"))
    assert len(trees["particles"]) == 4 * len(fam)                         # whole SimParticle tree in each event
    assert set(trees["surfsteps"].ev % ao.STRIDE) == {1}
    assert live.livetime_s.tolist() == [2.0] and live.gen_count.tolist() == [100]
    res = ao.write_art_tables(str(tmp_path / "out.root"), fam, live, trees, event_weight_sum=1.0)
    assert res["n_events"] == 6 and res["n_family_events"] == 3


def test_split_dump_follows_the_muon_restart(tmp_path):
    dump = str(tmp_path / "dump.root")
    _dump(dump, restart=True)
    fam, _, trees = ao.split_dump(dump, np.random.default_rng(0), factor=10)
    # the continuation 5 is the muon, not a family: its steps are in the stripped event, daughter 2 is the family
    assert sorted(fam.j.unique()) == [0, 1]
    sgs = trees["sgsteps"]
    assert set(sgs[sgs.ev % ao.STRIDE == 0].sp) == {5}
    assert all(sorted(g.sp) == [4, 5, 5] for _, g in sgs[sgs.ev % ao.STRIDE == 1].groupby("ev"))


def test_split_dump_negative_weights(tmp_path):
    dump = str(tmp_path / "dump.root")
    _dump(dump, both=True)
    fam, live, trees = ao.split_dump(dump, np.random.default_rng(0), max_families=2, negative_every=2)
    w = fam.set_index(["src_event", "j"]).weight
    # source events 0 and 2 of every 2: two families at 0.75, the stripped event at -0.5; event 1 at 0.1 each
    assert w[(11, 0)] == pytest.approx(-0.5) and w[(13, 0)] == pytest.approx(-0.5) and w[(12, 0)] == pytest.approx(0.8)
    assert w[(11, 1)] == w[(11, 2)] == pytest.approx(0.75)
    res = ao.write_art_tables(str(tmp_path / "neg.root"), fam, live, trees, event_weight_sum=1.0)
    assert res["n_negative"] == 2 and res["min_w"] == pytest.approx(-0.5)
    one, _, _ = ao.split_dump(dump, np.random.default_rng(0), max_families=1)
    assert sorted(one.j.unique()) == [0, 1]


def test_match_ntuple():
    fam, live, _ = tables()
    t = {"families": fam, "livetime": live}
    ev = fam[["run", "subrun", "ev"]].assign(w=fam.weight.astype(np.float32).astype(np.float64)).iloc[::2]
    sr = live[["run", "subrun"]].assign(cosmicLivetime=live.livetime_s.astype(np.float32))
    res = ao.match_ntuple(ev, sr, t)
    assert res["n_ntuple_events"] == len(ev) and res["livetime_s"] == pytest.approx(live.livetime_s.sum())
    wrong = ev.copy()
    wrong.iloc[0, wrong.columns.get_loc("w")] += 0.01
    with pytest.raises(ao.ArtTableError, match="wrong FamilySplit"):
        ao.match_ntuple(wrong, sr, t)
    stray = ev.copy()
    stray.iloc[0, stray.columns.get_loc("ev")] = 12345
    with pytest.raises(ao.ArtTableError, match="not in the families"):
        ao.match_ntuple(stray, sr, t)
    badl = sr.assign(cosmicLivetime=sr.cosmicLivetime * 2)
    with pytest.raises(ao.ArtTableError, match="cosmicLivetime"):
        ao.match_ntuple(ev, badl, t)
