"""Endpoint behaviour identical to core main before the move to hep-endpoints: job scripts, headers, sbatch arguments,
records, intents, kit task records and refusals over a grid of submissions (ci/endpoint_identity.py), rendered
in-process and compared per case with the SHA-256 digests of core main's rendering
(tests/data/endpoint_identity_main.sha256.json); the only allowed differences are the listed KNOWN_TEXT ones and the
monorepo move's KNOWN_RE ones (snapshots without modules; the digests of the two streamed cases were regenerated from
the rendering just before that move, which matched the earlier digests). Declared update: hep-endpoints#11 (staging
hardening) changed the node-cache hold/release and EXIT-trap shell of the three streamed cases (chain_point,
crv_response, beam_point); their digests were taken from CI's rendering at that pin. On a mismatch, render both
versions with the script and diff them with --compare --known."""
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("hependpoints")
CORE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("endpoint_identity", CORE / "ci" / "endpoint_identity.py")
EI = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EI)
MAIN = json.loads((CORE / "tests" / "data" / "endpoint_identity_main.sha256.json").read_text())


def test_endpoint_rendering_matches_core_main():
    pytest.importorskip("crvfastsim", reason="the grid includes crv tasks (CI puts crv on PYTHONPATH)")
    pytest.importorskip("beamfastsim", reason="the grid includes beam tasks (the umbrella's beam/)")
    fresh = EI.render()
    assert sorted(fresh) == sorted(MAIN["cases"])
    ours = {k: EI.case_digest(EI.masked(v) if k in MAIN["changed"] else v) for k, v in fresh.items()}
    changed = {k: ours[k] for k in ours if ours[k] != MAIN["cases"][k]}
    # a deliberate change updates tests/data/endpoint_identity_main.sha256.json with the digests printed here (CI's
    # environment is the reference: render with --compare before accepting a digest)
    assert not changed, f"rendering changed; this environment's digests: {json.dumps(changed)}"


@pytest.mark.parametrize("value", ["-963323.1757819653", "-963323.1854550838", "-963323.2757819653", "1793500000.5"])
def test_campaign_time_masks_to_one_token(value):
    assert EI.Case(Path("/nowhere")).norm('{"campaign_s": ' + value + "}") == '{"campaign_s": <T>}'


def test_known_differences_are_only_the_snapshot_check():
    assert MAIN["changed"] == ["streamed/beam_point", "streamed/crv_response"]
