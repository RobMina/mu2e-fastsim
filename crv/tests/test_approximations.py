"""W5 approximation levels reach runchain (crvfastsim.approximations) and are recorded."""
import json

import numpy as np
import pytest

from mu2efastsim import approximations as A
from crvfastsim import approximations as CA
from crvfastsim import cli
from crvfastsim.analyses import runchain


def _runchain_kw(monkeypatch, extra):
    seen = {}
    monkeypatch.setitem(cli.ANALYSES, "runchain", (lambda inputs, outdir, **kw: seen.update(kw), "stub"))
    cli.main(["runchain", "gen.root", "--outdir", "o", *extra])
    return seen


def test_declaration_loads():
    assert A.load("crvfastsim") is CA.WORKFLOW
    assert A.load("crvfastsim", "W5") is CA.WORKFLOW


def test_levels_are_runchain_options():
    dests = {a.dest for a in cli.build_parser().subparser["runchain"]._actions}
    for a in CA.WORKFLOW.approximations:
        for level in a.levels:
            for key in a.sets.get(level, {}):
                assert key in dests, (a.name, key)


def test_default_passes_todays_options(monkeypatch):
    kw = _runchain_kw(monkeypatch, ["--jax"])
    assert kw["legacy_transport"] is False and kw["below_msc"] is False and kw["jax"] is True
    assert kw["approximations"].non_default() == []


def test_each_level_reaches_its_runchain_option(monkeypatch):
    kw = _runchain_kw(monkeypatch, ["--approx", "muon_eloss=entry_momentum"])
    assert kw["legacy_transport"] is True
    kw = _runchain_kw(monkeypatch, ["--approx", "below_msc=scattered"])
    assert kw["below_msc"] is True
    kw = _runchain_kw(monkeypatch, ["--approx-preset", "fidelity"])
    assert kw["below_msc"] is True and kw["jax"] is False and kw["legacy_transport"] is False
    assert kw["approximations"].non_default() == ["below_msc", "photon_substeps", "pulse_fit"]   # substep: stride 1
    assert kw["photon_stride"] == 1


def test_photon_float_level_reaches_runchain_and_is_refused_off_its_paths(monkeypatch):
    """photon_float=float32 sets runchain's photon_float (default None); runchain refuses it without --jax, with the
    fused response and for any other value, before loading assets."""
    assert _runchain_kw(monkeypatch, ["--jax"])["photon_float"] is None
    kw = _runchain_kw(monkeypatch, ["--jax", "--approx", "photon_float=float32"])
    assert kw["photon_float"] == "float32" and kw["approximations"].non_default() == ["photon_float"]
    monkeypatch.setattr(runchain, "resident_default", lambda *a, **k: False)   # no JAX import: runs without JAX
    for jax, fused, value in ((False, False, "float32"), (True, True, "float32"), (True, False, "float16")):
        with pytest.raises(ValueError, match="photon_float"):
            runchain._resolve(None, "nominal", None, None, jax, None, None, None, fused_response=fused,
                              photon_float=value)


def test_photon_substeps_level_reaches_runchain_and_is_refused_off_its_paths(monkeypatch):
    """photon_substeps=group4 / group10 set runchain's photon_stride (default None); runchain refuses a stride without
    --jax, with the fused response, below 1 or not an integer (and above 1 without the library's substep stride)."""
    assert _runchain_kw(monkeypatch, ["--jax"])["photon_stride"] is None
    for level, stride in (("substep", 1), ("group4", 4), ("group10", 10)):
        kw = _runchain_kw(monkeypatch, ["--jax", "--approx", f"photon_substeps={level}"])
        assert kw["photon_stride"] == stride and kw["approximations"].non_default() == ["photon_substeps"]
    monkeypatch.setattr(runchain, "resident_default", lambda *a, **k: False)   # no JAX import: runs without JAX
    for jax, fused, value in ((False, False, 4), (True, True, 4), (True, False, 0), (True, False, 2.5)):
        with pytest.raises((ValueError, RuntimeError), match="photon_stride"):
            runchain._resolve(None, "nominal", None, None, jax, None, None, None, fused_response=fused,
                              photon_stride=value)


def test_photon_substeps_auto_is_group4_in_float64_only(monkeypatch):
    """Level auto (the default): stride 4 on the JAX two-stage / resident path in float64, 1 in float32, without
    --jax and with the fused response; the record names the resolved level under "resolved" (not non-default), and
    an explicit stride is what it records."""
    from mu2efastsim import precision as dprec
    for name, want in (("float64", 4), ("float32", 1)):
        monkeypatch.setattr(dprec, "FLOAT", np.dtype(name))
        assert runchain.auto_photon_stride(True) == want
        assert runchain.auto_photon_stride(False) == runchain.auto_photon_stride(True, fused_response=True) == 1
        r = runchain.approximations_record(None, jax=True)
        assert r["non_default"] == [] and r["effective"] == {}
        assert r["resolved"] == {"photon_substeps": "group4" if want == 4 else "substep"}
        assert runchain.approximations_record(None, jax=False)["resolved"] == {"photon_substeps": "substep"}
    monkeypatch.setattr(dprec, "FLOAT", np.dtype("float64"))
    for stride, level in ((1, "substep"), (10, "group10")):
        assert runchain.approximations_record(None, jax=True, photon_stride=stride)["resolved"] == {
            "photon_substeps": level}
    r = runchain.approximations_record({"photon_substeps": "substep"}, jax=True, photon_stride=1)
    assert r["non_default"] == ["photon_substeps"] and r["resolved"] == {"photon_substeps": "substep"}


def test_option_against_the_level_is_refused(monkeypatch):
    with pytest.raises(SystemExit):
        _runchain_kw(monkeypatch, ["--jax", "--approx", "pulse_fit=full_length"])
    with pytest.raises(SystemExit):
        _runchain_kw(monkeypatch, ["--approx", "secondaries_library=off"])


def test_record_of_runchain_marks_the_numpy_full_length_fit():
    r = runchain.approximations_record(None, jax=False)
    assert r["levels"]["pulse_fit"] == "full_length" and r["selected"]["pulse_fit"] == "short_window"
    assert "pulse_fit" in r["effective"]
    r = runchain.approximations_record(None, jax=True)
    assert r["non_default"] == [] and r["effective"] == {}
    assert r["resolved"] == {"photon_substeps": "group4" if runchain.auto_photon_stride(True) == 4 else "substep"}
    r = runchain.approximations_record({"preset": "fidelity"}, jax=False)
    assert r["preset"] == "fidelity" and r["levels"]["below_msc"] == "scattered"
    json.dumps(r)


def test_save_reco_carries_the_record(tmp_path):
    path = tmp_path / "r.npz"
    rec = runchain.approximations_record(None, jax=True)
    runchain._save_reco(path, [], 3, "run1a_v01", rec)
    with np.load(path) as z:
        assert json.loads(str(z["approximations"])) == json.loads(json.dumps(rec, sort_keys=True))


def test_merge_refuses_shards_with_different_levels(tmp_path):
    base = {"generated_events": 1, "timers": {}, "wall_s": 1.0, "cl_type_counts": {}}
    a = dict(base, approximations=runchain.approximations_record(None, True))
    b = dict(base, approximations=runchain.approximations_record({"below_msc": "scattered"}, True))
    for name, j in (("a.json", a), ("b.json", b)):
        (tmp_path / name).write_text(json.dumps(j))
    with pytest.raises(ValueError, match="approximation levels"):
        runchain.merge([str(tmp_path / "a.json"), str(tmp_path / "b.json")], str(tmp_path))
    (tmp_path / "c.json").write_text(json.dumps(a))
    res = runchain.merge([str(tmp_path / "a.json"), str(tmp_path / "c.json")], str(tmp_path))
    assert res["approximations"] == a["approximations"]
