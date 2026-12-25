"""The stopperfastsim command line: gap and pose from the spec or the flags, the geometry command, the summary."""
import argparse
import json

import pandas as pd
import pytest

from stopperfastsim import __main__ as M

import _stopper_toy as T  # noqa: E402


def _args(**kw):
    a = dict(gap=None, tilt=None, yaw=None)
    a.update(kw)
    return argparse.Namespace(**a)


def test_gap_from_the_spec_or_the_flag():
    assert M._gap(_args(), {"gap_mm": 120.0}) == 120.0
    assert M._gap(_args(gap=80.0), {"gap_mm": 120.0}) == 80.0
    with pytest.raises(SystemExit):
        M._gap(_args(), {})
    with pytest.raises(SystemExit):
        M._gap(_args(gap=-1.0), {})


def test_pose_from_the_spec_unless_a_flag_is_given():
    spec = {"pose": {"tilt_deg": 30.0, "yaw_deg": 10.0}}
    p = M._pose(_args(), spec)
    assert (p.tilt_deg, p.yaw_deg) == (30.0, 10.0)
    p = M._pose(_args(tilt=60.0), spec)
    assert (p.tilt_deg, p.yaw_deg) == (60.0, 10.0)
    p = M._pose(_args(), {})
    assert (p.tilt_deg, p.yaw_deg) == (90.0, 0.0)


def test_geometry_command_prints_the_spec(tmp_path, capsys):
    path = tmp_path / "toy.json"
    path.write_text(json.dumps(T.SPEC))
    M.main(["geometry", "--spec", str(path)])
    out = capsys.readouterr().out
    assert out.startswith(f"toy: {T.ROWS} rows") and "mass [kg]" in out


def test_summarise_per_day():
    stops = pd.DataFrame({"material": ["a", "a", "b"], "role": ["r", "r", "s"], "charge": [1, -1, 1],
                          "e_pdg": [-11, 0, -11]})
    s = M.summarise(stops, {"live_seconds": 43200.0})
    assert s["stops_per_day"] == pytest.approx(6.0)
    assert s["per_day_by_material"] == {"a": 4.0, "b": 2.0} and s["per_day_by_charge"] == {"-1": 2.0, "1": 4.0}
    assert s["mu_plus_fraction"] == pytest.approx(2 / 3) and s["decay_electrons_per_stop"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("argv", [["stops", "--spec", "s.json", "--events", "1", "--out", "o.json"],
                                  ["multi", "--plan", "p.json", "--events", "1", "--outdir", "o"]])
def test_pad_defaults_to_the_stops_module_pad(monkeypatch, argv):
    """Without --pad both commands run at stops.PAD_MM (the pad the approximation declares); --pad overrides it."""
    from stopperfastsim import stops as S
    seen = []

    class Stop(Exception):
        pass

    def gdml(a):
        seen.append(a.pad)
        raise Stop
    monkeypatch.setattr(M, "_gdml", gdml)
    for extra, want in (([], S.PAD_MM), (["--pad", "0"], 0.0)):
        with pytest.raises(Stop):
            M.main(argv + extra)
        assert seen[-1] == want
