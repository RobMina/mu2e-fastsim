"""A made-up stopper for the tests (not any real design): rows of counter | air | plate | air | counter."""
from stopperfastsim import geometry as G

COUNTER_T, GAP_T, PLATE_T = 20.0, 10.0, 25.0
LENGTH, HEIGHT, ROWS = 1500.0, 100.0, 5

SPEC = {
    "name": "toy",
    "rows": ROWS,
    "row_pitch": HEIGHT,
    "gap_mm": 120.0,
    "layers": [
        {"material": G.SCINT, "thickness": COUNTER_T, "length": LENGTH, "height": HEIGHT, "role": "up"},
        {"material": G.AIR, "thickness": GAP_T, "length": LENGTH, "height": HEIGHT},
        {"material": G.AL6061, "thickness": PLATE_T, "length": LENGTH, "height": HEIGHT, "role": "plate"},
        {"material": G.AIR, "thickness": GAP_T, "length": LENGTH, "height": HEIGHT},
        {"material": G.SCINT, "thickness": COUNTER_T, "length": LENGTH, "height": HEIGHT, "role": "down"},
    ],
}
PLATE_W = -0.5 * (2 * COUNTER_T + 2 * GAP_T + PLATE_T) + COUNTER_T + GAP_T + 0.5 * PLATE_T   # plate mid-plane (w)


def toy(pose=G.Pose()):
    return G.stack_from_spec(SPEC, pose)
