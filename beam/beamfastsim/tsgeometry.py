"""Opt-in Run1B TS development geometry, not a general GDML navigator.

Coordinates and lengths are Mu2e mm. The stock v40 world is already Mu2e;
HallAir's placement MUST be composed with its daughters (not subtracted twice).
Only TS1..5 vacuum envelopes and their material daughters are selected. The
upstream TS1 entrance window, cryostats, coils and DS are deliberately excluded.
``inside`` includes material within the vacuum envelopes: it is a transport-domain
mask, not a free-space test. ``columns`` returns exact straight-chord material
lengths, including thin absorbers, not ordered interactions or curved-path lengths.
Supported selected solids: tubes, constant-radius cones, boxes, unscaled xtru,
and their booleans; tori are supported for the vacuum envelopes only. No default
inputs, automatic activation, geometry certification or general overlap handling.

The navigator itself (GDML materials and solids, containment, safety, exact chords) is ``hepsimkernels.csg``; this
module keeps the Mu2e selection (the TS1..5 vacuum envelopes) and the TS1 entrance / TS5 exit planes.
"""
from mu2efastsim import materials as _materials  # noqa: F401  (Mu2e's materials registered before the library reads any)
from hepsimkernels import csg
from hepsimkernels.csg import GDMLMaterial, Solid as _Solid  # noqa: F401  (former names)

TS_ENVELOPES = tuple(f'TS{i}Vacuum' for i in range(1, 6))


class Geometry(csg.Navigator):
    """Explicit ``Geometry(gdml_path)``; no bundled/default input or global registration.

    The TS1..5 vacuum envelopes and their material daughters, read with ``hepsimkernels.csg.read_gdml``; inside,
    safety and columns are ``csg.Navigator``'s. ``materials`` maps column keys to core-compatible GDMLMaterial
    instances. Use their ``x0_mm`` rather than core's incomplete element lookup. Geometry assumes disjoint material
    siblings, as in Run1B. Nested material daughters are rejected.
    """
    def __init__(self, gdml_path):
        wanted = set(TS_ENVELOPES)
        found, vacuum, matter, materials = csg.read_gdml(gdml_path, wanted)
        super().__init__(vacuum, matter, materials)
        if sorted(found) != sorted(wanted):
            raise ValueError('expected exactly one each of TS1Vacuum through TS5Vacuum')
        self.envelope_names = found
        ts1, ts5 = (self.envelopes[found.index(name)] for name in ('TS1Vacuum', 'TS5Vacuum'))
        self.z_start = float(ts1[2][2] - ts1[0].extent)
        self.z_end = float(ts5[2][2] + ts5[0].extent)

    @property
    def _vacuum(self):
        """The envelopes, [(solid, R, t)] (former name)."""
        return self.envelopes

    @property
    def _matter(self):
        """The material solids, [(solid, R, t, key)] (former name)."""
        return self.matter
