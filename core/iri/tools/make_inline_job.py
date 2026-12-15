#!/usr/bin/env python3
"""Build an IRI JobSpec that ships a local bash script inline, base64-encoded: hependpoints.iri inline with the Mu2e
setting (M2FS_EAGLE exported at the top of the shipped script).

ALCF IRI (2026-10) has no file upload and no pre_launch, allows at most 2 arguments for /bin/bash, and flattens
newlines in `bash -c` strings to "; " (which breaks heredocs). So the script travels as one base64 word that is
decoded to <directory>/<name> on the node and run from there; its arguments become `set --` in the decoded copy.
The template may use ${M2FS_EAGLE}, ${ALCF_PROJECT}, ${ESNET_WORK}, ${ESNET_PROJECT} and ${ESNET_IMAGE_TAG} (site.env):
they are expanded here (hependpoints.iri.expand_vars), because the API does not expand variables; an unset or empty
one is an error that names it. Needs hep-endpoints (installed with core: pip install -e core).

    python3 core/iri/tools/make_inline_job.py TEMPLATE.json SCRIPT --out SPEC.json [--args A ...]
"""
import argparse
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("template", help="JobSpec JSON (directory, stdout/stderr, resources, attributes)")
    ap.add_argument("script", help="local bash script to ship")
    ap.add_argument("--out", required=True)
    ap.add_argument("--args", nargs="*", default=[], help="positional arguments for the script")
    a = ap.parse_args(argv)
    try:
        from hependpoints import iri
    except ImportError:
        raise SystemExit("make_inline_job.py needs hep-endpoints (pip install -e core, or the project venv)")
    return iri.main(["inline", a.template, a.script, "--out", a.out, "--export", "M2FS_EAGLE",
                     *(["--args", *a.args] if a.args else [])])


if __name__ == "__main__":
    sys.exit(main())
