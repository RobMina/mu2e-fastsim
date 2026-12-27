"""The e± library FCLs agree with each other (no art here): the export reads the transport's process, its modules
(g4run, CaloShowerStepMaker, FindMCPrimary) and its geometry and field."""
import re
from pathlib import Path

FCL = Path(__file__).resolve().parents[1] / "fcl"


def _text(name):
    return (FCL / name).read_text()


def test_fcl_is_ascii():
    """fhicl rejects non-ASCII bytes, comments included (the first pilot died on a comment's plus-minus sign)."""
    for name in ("epm_gun_library.fcl", "dump_epm_library.fcl"):
        (FCL / name).read_bytes().decode("ascii")


def test_export_reads_the_transport():
    run, dump = _text("epm_gun_library.fcl"), _text("dump_epm_library.fcl")
    process = re.search(r"^process_name\s*:\s*(\w+)", run, re.M).group(1)
    assert process == "CaloLibraryEpm"
    tags = re.findall(r'"(\w+):(\w*):(\w+)"', dump)
    assert tags and {p for _, _, p in tags} == {process}
    for label in {m for m, _, _ in tags}:
        assert label in ("g4run", "CaloShowerStepMaker", "FindMCPrimary")
    assert "FindMCPrimary" in run and "CaloMC.StepSim" in run and 'inputMode : "primary"' in dump
    # the dumper's primary mode needs FindMCPrimary's SimParticles to be the product it reads as transportParticles
    sim = re.search(r'FindMCPrimary\b[^}]*SimParticles\s*:\s*"(\w+)"', run).group(1)
    transport = re.search(r'transportParticles\s*:\s*"(\w+):', dump).group(1)
    assert sim == transport == "g4run"
    for key in ("GeometryService.inputFile", "GeometryService.bFieldFile"):
        values = [re.search(re.escape(key) + r'\s*:\s*"([^"]+)"', t).group(1) for t in (run, dump)]
        assert values[0] == values[1], key
    assert "geom_common_extracted" in run and "bfgeom_no_field" in run
