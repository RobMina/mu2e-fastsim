"""Shipped device capacity files validate against the adapters' capacity contracts."""
import json
from pathlib import Path

import pytest

from mixing.device_tracker import Capacities

FILES = sorted((Path(__file__).resolve().parents[1] / "mixing" / "capacities").glob("*.json"))


def test_capacity_files_exist():
    assert {path.name for path in FILES} >= {"run1a_mix1bb_batch128.json", "run1a_mix1bb_batch64.json",
                                             "run1a_mix1bb_batch256.json", "run1a_mix1bb_batch256_exact.json"}


def test_run1a_crv_coincidence_hits_sized_for_production():
    """CRV pulses per event and sector type have an exponential tail: every Run 1A file takes 96 per event in the
    main hit buffer and up to 384 in its coinc_tiers (README: under 0.01 expected overflows in 1e8 events)."""
    for name in ("run1a_mix1bb_batch64.json", "run1a_mix1bb_batch128.json", "run1a_mix1bb_batch256.json",
                 "run1a_mix1bb_batch256_exact.json", "run1a_mix1bb_batch256_cpu.json",
                 "run1a_mix1bb_batch256_exact_cpu.json"):
        crv = json.loads((FILES[0].parent / name).read_text())["response"]["crv"]
        assert crv["coinc_hits"] == 96 and crv["coinc_tiers"] == [[16, 192], [4, 384]], name


@pytest.mark.parametrize("suffix", ["", "_cpu"])
def test_batch256_default_and_exact_reference(suffix):
    """The batch-256 default file has both W6 approximations (donor-frame reuse, CRV thermal noise on hit counters);
    the exact reference has neither and differs from it only there (and in the CRV buffers they resize)."""
    folder = FILES[0].parent
    default = json.loads((folder / f"run1a_mix1bb_batch256{suffix}.json").read_text())
    exact = json.loads((folder / f"run1a_mix1bb_batch256_exact{suffix}.json").read_text())
    assert "tracker_reuse" in default["response"] and "tracker_reuse" not in exact["response"]
    assert default["response"]["crv"]["thermal_counters"] == "hit"
    reuse = default["response"]["tracker_reuse"]
    assert reuse["shifts"] == "events" and reuse["event_jitter"] is True
    assert "thermal_counters" not in exact["response"]["crv"]
    resized = {"thermal", "ct1", "ct2", "charge_clusters", "thermal_counters"}
    assert {k: v for k, v in default["response"]["crv"].items() if k not in resized} == \
        {k: v for k, v in exact["response"]["crv"].items() if k not in resized}
    assert all(default["response"]["crv"][k] < exact["response"]["crv"][k] for k in resized - {"thermal_counters"})
    for key in ("max_donors", "rows"):
        assert default[key] == exact[key]
    assert default["response"]["tracker"] == exact["response"]["tracker"]
    assert default["response"]["output"] == exact["response"]["output"]


@pytest.mark.parametrize("name", ["run1a_mix1bb_batch256", "run1a_mix1bb_batch256_exact"])
def test_batch256_cpu_files_change_only_the_end_tiers(name):
    """The CPU files are the batch-256 files with finer tracker end tiers (narrow ends of 8 clusters), in the tracker
    and in the reuse `compute` tracker; the reuse `precompute` (part of a saved reuse table's key) is unchanged."""
    folder = FILES[0].parent
    base = json.loads((folder / f"{name}.json").read_text())
    cpu = json.loads((folder / f"{name}_cpu.json").read_text())
    tiered = [("tracker",)] + ([("tracker_reuse", "compute")] if "tracker_reuse" in base["response"] else [])
    for path in tiered:
        b, c = base["response"], cpu["response"]
        for key in path:
            b, c = b[key], c[key]
        assert c["clusters_per_end"] == 8 and len(c["end_tiers"]) == 15 and c["end_tiers"] != b["end_tiers"]
        for d in (b, c):
            d.pop("clusters_per_end"), d.pop("end_tiers")
    assert cpu == base


LAYOUT_DEFAULTS = ("flat_saturation_rows", "flat_saturation_pool", "flat_saturation_tiles", "electronics_launches",
                   "narrow_tier")


def _without_layout_defaults(tracker):
    """The tracker capacities without the exact layout keys, which then take their code defaults."""
    return {k: v for k, v in tracker.items() if k not in LAYOUT_DEFAULTS}


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_capacity_file_contract(path):
    """Every file validates, and its explicit exact layout keys are the code defaults."""
    caps = json.loads(path.read_text())
    assert set(caps) == {"max_donors", "rows", "response"}
    assert set(caps["rows"]) == {"particles", "gen", "tracker", "crv"}
    assert all(type(v) is int and v > 0 for v in [caps["max_donors"], *caps["rows"].values()])
    tracker = Capacities(**caps["response"]["tracker"])
    assert tracker.end_tiers and tracker.charge_blocks_per_launch
    assert tracker == Capacities(**_without_layout_defaults(caps["response"]["tracker"]))
    assert tracker.straws % tracker.electronics_batch == 0
    assert set(caps["response"]) - {"tracker_reuse", "output", "premix"} == {"tracker", "crv"}
    if "premix" in caps["response"]:             # premixed background pool: its compute tracker validates
        from mixing.device_premix import check_response
        premix = check_response(caps["response"], 256)
        sized = Capacities(**premix.compute)
        assert sized.straws % sized.electronics_batch == 0 and sized.straws <= premix.touched_straws
        assert sized == Capacities(**_without_layout_defaults(premix.compute))
    if "output" in caps["response"]:             # terminal output sizes (device_physics.output_capacities)
        from mixing.device_physics import output_capacities
        output = output_capacities(caps["response"]["output"])
        assert output["tracker_rows"] < tracker.straws * tracker.pairs_per_straw
    if "tracker_reuse" in caps["response"]:      # donor-frame reuse: both tracker capacity sets validate
        from mixing.device_reuse import ReuseCapacities
        reuse = ReuseCapacities(**caps["response"]["tracker_reuse"])
        for part in (reuse.compute, reuse.precompute):
            sized = Capacities(**part)
            assert sized.straws % sized.electronics_batch == 0
            assert sized == Capacities(**_without_layout_defaults(part))
    pytest.importorskip("jax")
    pytest.importorskip("crvfastsim")
    from mixing import device_crv
    crv = dict(caps["response"]["crv"])
    options = {name: crv.pop(name) for name in list(crv) if name in device_crv.OPTIONS}
    tiers = crv.pop("coinc_tiers", None)     # optional wider coincidence hit rows: [[events, hits], ...]
    if tiers is not None:
        widths = [crv["coinc_hits"]] + [hits for _, hits in tiers]
        assert all(type(v) is int and v > 0 for t in tiers for v in t) and widths == sorted(set(widths))
    assert set(crv) == set(device_crv.CAPACITIES)
    assert all(type(v) is int and v > 0 for v in crv.values())
    expected = {"waveform": "scatter", "digi_starts": "rows", "pulse_scan": "bounded"}
    if path.name in ("run1a_mix1bb_batch256.json", "run1a_mix1bb_batch256_cpu.json",   # W6 defaults: thermal on hit
                     "run1a_mix1bb_batch256_neutrals.json", "run1a_mix1bb_batch256_allreuse.json",  # counters (and
                     "run1a_mix1bb_batch512.json", "run1a_mix1bb_batch1024.json",       # the opt-in files)
                     "run1a_mix1bb_batch256_premix.json", "run1a_mix1bb_batch512_premix.json",
                     "run1a_mix1bb_batch1024_premix.json", "run1a_mix1bb_batch256_premix_library.json",
                     "run1a_mix1bb_batch512_premix_library.json", "run1a_mix1bb_batch1024_premix_library.json"):
        expected["thermal_counters"] = "hit"
    assert options == expected


def test_batch256_neutrals_changes_only_the_reuse_sizes_and_streams():
    """The opt-in Neutrals file is the default with NeutralsFlash reused: only the reuse `compute` sizes, the reused
    straws and the stream list differ; setup (`precompute`), layout choices and every other buffer are the default's."""
    folder = FILES[0].parent
    default = json.loads((folder / "run1a_mix1bb_batch256.json").read_text())
    neutrals = json.loads((folder / "run1a_mix1bb_batch256_neutrals.json").read_text())
    a, b = default["response"].pop("tracker_reuse"), neutrals["response"].pop("tracker_reuse")
    assert neutrals == default
    assert b["streams"] == a["streams"] + ["NeutralsFlash"]
    assert b["precompute"] == a["precompute"]
    sized = {"long_steps", "drift_clusters", "straws", "flat_clusters", "minion_steps", "end_tiers"}
    assert {k for k in a["compute"] if a["compute"][k] != b["compute"][k]} <= sized
    assert [w for _, w in b["compute"]["end_tiers"]] == [w for _, w in a["compute"]["end_tiers"]]
    assert {k for k in a if k not in ("compute", "straws", "streams") and a[k] != b[k]} == set()


def test_batch256_premix_is_the_default_without_reuse_plus_premix():
    """The opt-in premix file is the default file with tracker_reuse replaced by a premix block (P 10,000 per shift);
    every other buffer is the default's."""
    folder = FILES[0].parent
    default = json.loads((folder / "run1a_mix1bb_batch256.json").read_text())
    premix = json.loads((folder / "run1a_mix1bb_batch256_premix.json").read_text())
    block = premix["response"].pop("premix")
    default["response"].pop("tracker_reuse")
    assert premix == default
    assert block["events_per_shift"] == 10000 and "measured" in block["sizing"]
    assert block["coincidences"] == "recompute" and block["readall"] == "compute"


@pytest.mark.parametrize("batch", [256, 512, 1024])
def test_premix_library_files_are_the_premix_files_with_the_signal_library(batch):
    """The opt-in signal-library files are the premix files with copied coincidences, the signal library and its row
    capacity (about 1.5 times the batch's measured library digis, 32 per event), the one-core file with the truth join
    in touched batches only (exact); every other buffer is unchanged."""
    folder = FILES[0].parent
    premix = json.loads((folder / f"run1a_mix1bb_batch{batch}_premix.json").read_text())
    library = json.loads((folder / f"run1a_mix1bb_batch{batch}_premix_library.json").read_text())
    a, b = premix["response"].pop("premix"), library["response"].pop("premix")
    assert library == premix
    assert b.pop("signal") == "library" and b.pop("coincidences") == "copy_if_untouched"
    assert 1.4 * 32 * batch <= b.pop("library_rows") <= 1.6 * 32 * batch
    assert b.pop("truth_join", "always") == ("touched" if batch == 256 else "always")
    assert b.pop("sizing").startswith(a.pop("sizing")) and a.pop("coincidences") == "recompute"
    assert a == b


def test_batch256_allreuse_changes_only_the_reused_straws_and_streams():
    """The opt-in all-stream reuse file is the Neutrals file with EleBeamFlash reused as well: only the stream list
    and the reused straws (x1.5) differ."""
    folder = FILES[0].parent
    neutrals = json.loads((folder / "run1a_mix1bb_batch256_neutrals.json").read_text())
    allreuse = json.loads((folder / "run1a_mix1bb_batch256_allreuse.json").read_text())
    a, b = neutrals["response"].pop("tracker_reuse"), allreuse["response"].pop("tracker_reuse")
    assert allreuse == neutrals
    assert sorted(b.pop("streams")) == sorted(a.pop("streams") + ["EleBeamFlash"])
    assert b.pop("straws") == round(1.5 * a.pop("straws"))
    assert a == b


@pytest.mark.parametrize("batch", [512, 1024])
def test_scaled_batch_files_pin_the_reuse_setup_rows(batch):
    """The batch-512/1024 files keep the reuse setup of the batch-256 default: precompute_rows pins the setup row
    budget at its rows.tracker (otherwise it follows the scaled rows), and precompute is unchanged."""
    folder = FILES[0].parent
    default = json.loads((folder / "run1a_mix1bb_batch256.json").read_text())
    scaled = json.loads((folder / f"run1a_mix1bb_batch{batch}.json").read_text())
    reuse, base = scaled["response"]["tracker_reuse"], default["response"]["tracker_reuse"]
    assert reuse["precompute_rows"] == default["rows"]["tracker"] and "precompute_rows" not in base
    assert reuse["precompute"] == base["precompute"] and reuse["frames_per_batch"] == base["frames_per_batch"]
