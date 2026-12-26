"""Synthetic inputs of the alignment forward tests (align.chords, align.expected): a small counters file, a synthetic
lookup table and response configuration (no Mu2e assets), and line sets."""
import numpy as np

from crvfastsim.align import bars as B
from crvfastsim.response import lookup, photons as PH

HALF_LENGTH, ATT_MM, SPEED = 1000.0, 3000.0, 160.0

# Two sectors of 2000 mm bars (the table's length): A with bars along x stacked in y, modules along z; B with bars
# along z stacked in y, modules along x.
COUNTERS = """
vector<string> crs.sectorNames = {"A", "B"};
int    crs.nLayers = 2;
double crs.scintillatorBarThickness = 19.8;
double crs.scintillatorBarWidth = 51.3;
double crs.layerOffset = 42;
double crs.gapLarge = 0.2;
double crs.gapSmall = 0.05;
double crs.gapBetweenModules = 4.433;
vector<double> crs.gapBetweenLayers = {9.525};
double crs.scintillatorBarLengthA = 2000;
double crs.scintillatorBarLengthB = 2000;
int crs.nModulesA = 3;
int crs.nModulesB = 2;
int crs.nCountersPerModuleA = 4;
int crs.nCountersPerModuleB = 4;
vector<double> crs.firstCounterA = {-3904.00, 4387, 21439.55};
vector<double> crs.firstCounterB = {-4702.77, 4237, 22400.25};
vector<double> crs.layerDirectionA = {0, 1, 0};
vector<double> crs.layerDirectionB = {0, 1, 0};
vector<double> crs.gapDirectionA = {0, 0, 1};
vector<double> crs.gapDirectionB = {1, 0, 0};
vector<double> crs.offsetDirectionA = {0, 0, -1};
vector<double> crs.offsetDirectionB = {1, 0, 0};
"""


def layout(tmp_path):
    p = tmp_path / "counters_align.txt"
    p.write_text(COUNTERS)
    return B.layout(str(p)), str(p)


def table(seed=0):
    """A synthetic lookup table (as test_expected_mode's) with bin edges that leave room for kink-free gradient checks:
    two bins across the thickness, 6.5 mm bins across the width (centres at +-3.25, +-9.75, ...), 100 mm bins along
    the length (edges at multiples of 100 mm)."""
    rng = np.random.default_rng(seed)
    edges = {"x": np.linspace(0, 10, 3), "y": np.linspace(-26, 26, 9), "z": np.linspace(-HALF_LENGTH, HALF_LENGTH, 21),
             "beta": np.linspace(0.4, 1, 4), "theta": np.linspace(0, np.pi, 5), "phi": np.linspace(0, np.pi, 4),
             "r": np.linspace(0, 0.7, 4)}
    zc = 0.5 * (edges["z"][1:] + edges["z"][:-1])
    D, E = 40, 3

    def tab(shape, p0, zax):
        n = int(np.prod(shape))
        z = np.broadcast_to(zc.reshape([-1 if i == zax else 1 for i in range(len(shape))]), shape).ravel()
        d = z + HALF_LENGTH
        prob = p0 * np.exp(-d / ATT_MM) * rng.uniform(0.8, 1.2, n)
        j = np.arange(D)
        centre = 4.0 + d / SPEED
        w = np.rint(40 * np.exp(-0.5 * ((j[None, :] - centre[:, None]) / 2.5) ** 2)).astype(np.uint8)
        w[:, 0] = np.maximum(w[:, 0], 1)
        e = rng.integers(0, 40, (n, E)).astype(np.uint8)
        return lookup.Table(prob.astype(np.float32), w, w.sum(1, dtype=np.int32), e, e.sum(1, dtype=np.int32))

    nx, ny, nz = 2, 8, 20
    T = {"scint": tab((nx, ny, nz), 0.004, 2), "ckscint": tab((nx, ny, nz, 3), 0.004, 2),
         "ckfiber": tab((3, 4, 3, 3, nz), 0.02, 4)}
    return lookup.LookupTable("LookupTable_synth", (6, 0), 0, 9.64, 25.42, HALF_LENGTH, 26.0, 2.0, 1.0, 0.7, 1.75,
                              0.126, 0.0, np.array([[0.5, 0], [1, 20.0]]), np.array([[0.5, 0], [1, 20.0]]), edges, T)


def tables(seed=0):
    """{"synth": the synthetic table (no reflector), "synthR": the same with a reflector}."""
    from dataclasses import replace
    T = table(seed)
    return {"synth": T, "synthR": replace(T, reflector=1)}


def config(reflectors=(0, 0)):
    """Response configuration of sectors A and B with the given reflector settings (0: read out at both ends, table
    "synth"; -1 or +1: a reflector at one end, table "synthR")."""
    tab = {r: ("synth" if r == 0 else "synthR") for r in reflectors}
    ra, rb = reflectors
    return PH.ResponseConfig(sectors={"A": PH.SectorConfig(tab[ra], ra, 39794.0),
                                      "B": PH.SectorConfig(tab[rb], rb, 28610.0)},
                             photon_yield_scale=0.5, atten_ratio={"A": 0.9}, speed_ratio={"A": 1.1})


def lines(L, n, seed=1, spread=0.25):
    """n downward lines through the footprint of the bars: points 60 mm above the top bar, directions (sx, -1, sz)."""
    rng = np.random.default_rng(seed)
    g = L.geom
    lo, hi = (g.center - g.halflen).min(0), (g.center + g.halflen).max(0)
    p = np.c_[rng.uniform(lo[0] + 50, hi[0] - 50, n), np.full(n, hi[1] + 60.0), rng.uniform(lo[2] + 50, hi[2] - 50, n)]
    u = np.c_[rng.normal(0, spread, n), -np.ones(n), rng.normal(0, spread, n)]
    return p, u / np.linalg.norm(u, axis=1, keepdims=True)


def theta(L, rng, scale=1.0, rotations=False, per_sector=True):
    z = B.AlignParams.zeros(L)
    S, M = L.n_sectors, L.n_modules_max
    th = z._replace(sector_offset=rng.normal(0, 2, (S, 3)) * scale, common_offset=rng.normal(0, 2, 3) * scale,
                    module_offset=rng.normal(0, 1, (S, M, 3)) * scale, gap=rng.normal(0, 1.5, z.gap.shape) * scale)
    if per_sector:
        th = th._replace(gap_small=rng.normal(0, 0.1, S) * scale, gap_large=rng.normal(0, 0.1, S) * scale,
                         layer_offset=rng.normal(0, 0.3, S) * scale)
    if rotations:
        th = th._replace(module_rotation=rng.normal(0, 1.0, (S, M, 3)) * scale)
    return th
