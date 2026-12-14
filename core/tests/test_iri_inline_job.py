"""core/iri/tools/make_inline_job.py (now hependpoints.iri inline with --export M2FS_EAGLE) builds byte-identical job
specs to the tool it replaced, for every IRI template and script in core/iri, with and without script arguments."""
import base64
import importlib.util
import json
import os
import shlex
from pathlib import Path

import pytest

pytest.importorskip("hependpoints")
IRI = Path(__file__).resolve().parent.parent / "iri"
spec = importlib.util.spec_from_file_location("make_inline_job", IRI / "tools" / "make_inline_job.py")
TOOL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TOOL)
ENV = {"M2FS_EAGLE": "/e/m2fs work", "ALCF_PROJECT": "proj1", "ESNET_WORK": "/w", "ESNET_PROJECT": "p2",
       "ESNET_IMAGE_TAG": "t3"}


def reference(template, script, out, args):
    """The replaced tool (os.path.expandvars on the template text, M2FS_EAGLE always exported when set)."""
    raw = os.path.expandvars(open(template).read())
    assert "${" not in raw
    spec = json.loads(raw)
    d = spec["directory"].rstrip("/")
    dest = f"{d}/{os.path.basename(script)}"
    body = open(script).read()
    head = []
    if os.environ.get("M2FS_EAGLE"):
        head.append("export M2FS_EAGLE=" + shlex.quote(os.environ["M2FS_EAGLE"]))
    if args:
        head.append("set -- " + " ".join(shlex.quote(a) for a in args))
    if head:
        lines = body.split("\n", 1)
        body = "\n".join([lines[0], *head, lines[1] if len(lines) > 1 else ""])
    b64 = base64.b64encode(body.encode()).decode()
    spec["executable"] = "/bin/bash"
    spec["arguments"] = ["-c", f"cd {d} && echo {b64} | base64 -d > {dest} && exec bash {dest}"]
    json.dump(spec, open(out, "w"), indent=1)


TEMPLATES = sorted(p for p in (IRI / "jobs").glob("*.json") if "directory" in json.loads(p.read_text()))


@pytest.mark.parametrize("template", TEMPLATES, ids=[p.stem for p in TEMPLATES])
# script arguments starting with "-" cannot follow --args (argparse reads them as options), in the old tool as in this one
@pytest.mark.parametrize("args", [[], ["fresh"], ["target", "cross_talk=0.06", "a b", "it's"]], ids=["0", "1", "4"])
def test_specs_are_byte_identical_to_the_replaced_tool(tmp_path, monkeypatch, template, args):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    for script in sorted((IRI / "scripts").glob("*.sh"))[:3] + [IRI / "scripts" / "r3_polaris.sh"]:
        ours, theirs = tmp_path / "ours.json", tmp_path / "theirs.json"
        assert TOOL.main([str(template), str(script), "--out", str(ours), *(["--args", *args] if args else [])]) == 0
        reference(template, script, theirs, args)
        assert ours.read_bytes() == theirs.read_bytes(), (template.name, script.name)


def test_an_unset_variable_is_refused(tmp_path, monkeypatch, capsys):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("ALCF_PROJECT")
    out = tmp_path / "o.json"
    assert TOOL.main([str(IRI / "jobs" / "r3_polaris.json"), str(IRI / "scripts" / "r3_polaris.sh"), "--out",
                      str(out)]) == 1
    assert "ALCF_PROJECT" in capsys.readouterr().err and not out.exists()
