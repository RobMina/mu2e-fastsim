"""cosmicfastsim.validate: calls the analysis-mcp scorer (here a stand-in checkout) and compares two samples."""
import json
import sys
import textwrap

import numpy as np
import pytest

from cosmicfastsim import validate as va

# A stand-in for an analysis-mcp checkout: the entry points validate calls, with the scorer's names. Each "file" is
# a JSON list of tracks (p, t, w, family); the stand-in records the parameters it was called with.
FAKE_TOOLS = '''
import json
def run_analysis(analysis, output_dir, data_files=None, parameters=None, timeout_s=900, **kw):
    import types
    with open(output_dir + "/call.json", "w") as f:
        json.dump({"analysis": analysis, "files": data_files, "parameters": parameters}, f)
    tracks = [t for path in data_files for t in json.load(open(path))]
    if not tracks:
        return types.SimpleNamespace(status="error", message="no track passed the cuts", metadata={})
    live = 2.0
    s = sum(t[2] for t in tracks) / live
    return types.SimpleNamespace(status="ok", message="", metadata={
        "cosmic_rate_per_s_per_mev": s / 40.0, "rate_rel_err": 0.1, "n_tracks": float(len(tracks)), "sum_w": s * live,
        "n_eff": float(len(tracks)), "livetime_s": live, "max_weight_share": 0.5})
'''
FAKE_RATE = '''
import json, types
import numpy as np
SPEC = types.SimpleNamespace(parameters=[types.SimpleNamespace(name=n, default=d) for n, d in
                             (("cut_set", "run1a_v01"), ("p_window", "100,110"), ("time_window", "640,1650"))])
def parse_window(text, name, unit):
    lo, hi = (float(x) for x in text.split(","))
    return lo, hi
def selection_settings(params):
    return {"cuts": [], "trkqual_min": 0.2, "trkpid_min": 0.5, "trigger_paths": [], "cut_set": params["cut_set"],
            "time_window": tuple(float(x) for x in params["time_window"].split(","))}
def reduce_file(path, *args):
    return json.load(open(path))
def dataset_groups(paths):
    return {"ds": list(paths)}
def load_sample(groups, reduce):
    rows = [t for paths in groups.values() for p in paths for t in reduce(p)]
    a = np.array(rows, float).reshape(-1, 4)
    return {"ev": {"p": a[:, 0], "t": a[:, 1]}, "rate_w": a[:, 2] / 2.0, "group": a[:, 3].astype(np.int64)}
def cosmic_counts(ev, window):
    return (ev["t"] >= window[0]) & (ev["t"] < window[1])
def in_window(p, window):
    return (p >= window[0]) & (p < window[1])
cosmics = types.SimpleNamespace(dataset_groups=dataset_groups, load_sample=load_sample, cosmic_counts=cosmic_counts,
                                in_window=in_window)
'''


@pytest.fixture()
def fake_mcp(tmp_path):
    root = tmp_path / "analysis-mcp"
    (root / "tools" / "analyses").mkdir(parents=True)
    (root / "tools" / "__init__.py").write_text("")
    (root / "tools" / "analyses" / "__init__.py").write_text("")
    (root / "tools" / "analysis_tools.py").write_text(textwrap.dedent(FAKE_TOOLS))
    (root / "tools" / "analyses" / "cosmic_rate.py").write_text(textwrap.dedent(FAKE_RATE))
    return root


def sample(path, tracks):
    path.write_text(json.dumps(tracks))
    return str(path)


def test_score_calls_the_scorer_with_the_cut_set(fake_mcp, tmp_path):
    f = sample(tmp_path / "a.json", [[95.0, 700.0, 0.1, 1], [101.0, 900.0, 0.1, 1], [140.0, 800.0, 1.0, 2],
                                      [105.0, 100.0, 1.0, 3]])
    out = va.score([f], str(fake_mcp), sys.executable, output_dir=str(tmp_path))
    call = json.load(open(tmp_path / "call.json"))
    assert call["analysis"] == "cosmic_rate"
    assert call["parameters"] == {"cut_set": "run1a_v01", "p_window": "90,130"}
    # the counted tracks: inside 90-130 MeV/c and the scorer's time window
    assert out["tracks"]["p"] == [95.0, 101.0] and out["tracks"]["group"] == [1, 1]
    assert out["time_window"] == [640.0, 1650.0]


def test_score_refusal_is_reported(fake_mcp, tmp_path):
    f = sample(tmp_path / "e.json", [])
    with pytest.raises(va.ValidationError, match="refused"):
        va.score([f], str(fake_mcp), sys.executable, output_dir=str(tmp_path))
    empty = tmp_path / "not-analysis-mcp"
    empty.mkdir()
    with pytest.raises(va.ValidationError, match="did not run"):
        va.score([f], str(empty), sys.executable, output_dir=str(tmp_path))


def test_binned_groups_copies_of_one_event():
    edges = np.array([90.0, 100.0, 110.0])
    rate, err = va.binned([95, 96, 97, 105], [1.0, 2.0, 3.0, 4.0], [7, 7, 8, 7], edges)
    assert rate.tolist() == [6.0, 4.0]
    # bin 0: group 7 adds 1 + 2 first, group 8 apart; bin 1: one group
    assert err[0] == pytest.approx(np.hypot(3.0, 3.0)) and err[1] == pytest.approx(4.0)
    rate, err = va.binned([], [], [], edges)
    assert rate.tolist() == [0.0, 0.0] and err.tolist() == [0.0, 0.0]


def test_compare_hist():
    a, ea = np.array([10.0, 20.0]), np.array([1.0, 2.0])
    same = va.compare_hist(a, ea, 2 * a, 2 * ea, shape=True)
    assert same["chi2"] == pytest.approx(0.0) and same["ndf"] == 1
    absolute = va.compare_hist(a, ea, 2 * a, 2 * ea, shape=False)
    assert absolute["chi2"] == pytest.approx(100 / 5 + 400 / 20) and absolute["ndf"] == 2


def test_compare_end_to_end(fake_mcp, tmp_path):
    rng = np.random.default_rng(1)
    def tracks(n, w):
        return [[float(p), float(t), w, i] for i, (p, t) in enumerate(zip(rng.uniform(90, 130, n), rng.uniform(700, 1600, n)))]
    fast = va.score([sample(tmp_path / "f.json", tracks(400, 0.1))], str(fake_mcp), sys.executable,
                    output_dir=str(tmp_path))
    ref = va.score([sample(tmp_path / "r.json", tracks(40, 1.0))], str(fake_mcp), sys.executable,
                   output_dir=str(tmp_path))
    res = va.compare(fast, ref)
    assert res["ratio"] == pytest.approx(1.0) and res["ratio_rel_err"] == pytest.approx(np.hypot(0.1, 0.1))
    assert len(res["p"]["fast"]) == 8 and len(res["t"]["edges"]) == va.T_BINS + 1
    assert sum(res["p"]["fast"]) == pytest.approx(400 * 0.1 / 2.0)
    assert res["p"]["shape"]["ndf"] == 7
