"""Opt-in TS field bank: released map order, trilinear lookup and header Y reflection.

Inputs use mm and tesla. Selection is first-containing inner map, then first-containing
outer map; fields are never summed. Unlike Offline's shared last-map cache, this bank
has fixed ordering in overlap regions. This difference is a development limitation.
"""
from pathlib import Path
import argparse
import json
import re

import numpy as np
from hepsimkernels import field as _field
from mu2efastsim import cvmfsget, ehelix

from . import simpleconfig

_grid_field = _field.unit_grid      # trilinear interpolation in grid units, zero outside (hepsimkernels.field)


class FieldBank(_field.FieldBank):
    """Callable field with explicit domain masks; missing coverage is not silently valid vacuum.

    hepsimkernels.field.FieldBank (first containing map, Y reflection, coverage, safety, one scale) built from G4BL
    headers in the given order, the reflection read from each header."""

    def __init__(self, headers, scale=1.0):
        if not np.isfinite(scale):                 # before any file is read, as the base checks it first too
            raise ValueError("field scale must be finite")
        # a generator: each map is read, then checked by the base, in order (a bad map fails before later reads)
        super().__init__(((*ehelix.read_g4bl(str(h)), _field.reflects_y(h)) for h in headers), scale)

    @classmethod
    def from_g4bl(cls, headers, scale=1.0):
        return cls(headers, scale)


def from_config(config, offline_root, maps_dir):
    """Load the ordered inner/outer map lists of an explicitly selected field config."""
    params = simpleconfig.read(str(config), str(offline_root))
    names = params["bfield.innerMaps"] + params["bfield.outerMaps"]
    return FieldBank([Path(maps_dir) / Path(n).name for n in names], params["bfield.scaleFactor"])


def fetch(out, release, field_config):
    """Fetch a released field config and precisely its named maps; no geometry or jobs created."""
    out = Path(out)
    repo = cvmfsget.Repo("mu2e.opensciencegrid.org")
    config = out / "offline" / field_config
    fetched = set()

    def fetch_config(name):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "Offline":
            raise ValueError(f"expected release-relative Offline config: {name}")
        if name in fetched:
            return
        fetched.add(name)
        dest = out / "offline" / name
        repo.fetch(f"/Musings/Offline/{release}/{name}", str(dest))
        text = re.sub(r'//[^\n]*', '', dest.read_text())
        for include in re.findall(r'^\s*#include\s+"([^"]+)"', text, re.M):
            fetch_config(include)

    fetch_config(field_config)
    params = simpleconfig.read(str(config), str(out / "offline"))
    names = params["bfield.innerMaps"] + params["bfield.outerMaps"]
    for name in dict.fromkeys(names):
        for suffix in (".header", ".bin"):
            src = str(Path(name).with_suffix(suffix))
            dest = out / "maps" / Path(src).name
            repo.fetch(f"/DataFiles/{src}", str(dest))
            print(dest, flush=True)
    return {"release": release, "field_config": field_config, "map_names": names}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    parser.add_argument("--release", required=True)
    parser.add_argument("--field-config", default="Offline/Mu2eG4/geom/bfgeom_DSOff.txt")
    args = parser.parse_args(argv)
    print(json.dumps(fetch(args.out, args.release, args.field_config), indent=2))


if __name__ == "__main__":
    main()
