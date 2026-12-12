"""Draw-order check of the library world_loss against crv's former fork on a real GDML world (CI checks a synthetic one:
crv/tests/test_world_loss_draw_order.py).

    python crv/scripts/world_loss_draw_order.py --gdml WORLD.gdml [--n 200000] [--n-list 20000] [--seed 1] --out FILE

Muons start at y = 15.4 m with a cos^2-like zenith and log-uniform |p| (150 MeV/c - 100 GeV/c) over the x-z range of
the world pieces above the MSC plane. For the banded world (the stage C default) and the plain piece list, the fork
(crv/tests/_world_loss_fork_reference.py), crvfastsim.transport.world_loss and mu2efastsim.transport.world_loss each run
from the same generator state; the JSON gives, per arm, whether every output is bit-identical to the fork's and whether
the generator state after the call is the same. Host NumPy (float64 whatever MU2EFS_DEVICE_FLOAT says; the setting is
recorded).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from crvfastsim import transport as T  # noqa: E402
from mu2efastsim import transport as core_tr  # noqa: E402
from _world_loss_fork_reference import world_loss as fork_world_loss  # noqa: E402


def muons(pieces, n, seed):
    lo = np.array([q[2] for q in pieces if q[3][1] > T.Y_MSC_PLANE])
    hi = np.array([q[3] for q in pieces if q[3][1] > T.Y_MSC_PLANE])
    c = 0.5 * (lo + hi)
    (x0, z0), (x1, z1) = np.quantile(c[:, [0, 2]], [0.1, 0.9], axis=0)
    g = np.random.default_rng(seed)
    ct = np.sqrt(g.uniform(0.2, 1.0, n))
    ph = g.uniform(0, 2 * np.pi, n)
    st = np.sqrt(1 - ct ** 2)
    d = np.c_[st * np.cos(ph), -ct, st * np.sin(ph)]
    L = (15400.0 - T.Y_MSC_PLANE) / ct
    end = np.c_[g.uniform(x0, x1, n), np.full(n, T.Y_MSC_PLANE), g.uniform(z0, z1, n)]
    o = end - d * L[:, None]
    p = np.exp(g.uniform(np.log(150.0), np.log(1e5), n))
    return o, d, p


def compare(world, o, d, p, seed, edges):
    arms = {"fork": fork_world_loss, "crv": T.world_loss, "library": core_tr.world_loss}
    outs, states, secs = {}, {}, {}
    for name, fn in arms.items():
        rng = np.random.default_rng([11, seed])
        t = time.time()
        outs[name] = fn(rng, o, d, p, world, edges)[:5]
        secs[name] = round(time.time() - t, 2)
        states[name] = rng.bit_generator.state
    ref = outs["fork"]
    res = {"n": int(len(p)), "survived_frac": float(ref[2].mean()), "seconds": secs}
    for name in ("crv", "library"):
        same = [bool(np.array_equal(a, b)) for a, b in zip(ref, outs[name])]
        res[name] = {"outputs_identical": same, "rng_state_identical": states[name] == states["fork"],
                     "max_abs_dp": float(np.max(np.abs(ref[0] - outs[name][0]))) if len(p) else 0.0}
    res["identical"] = all(all(res[k]["outputs_identical"]) and res[k]["rng_state_identical"] for k in ("crv", "library"))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gdml", required=True)
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--n-list", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    pieces, _ = T.load_world(a.gdml, banded=False)
    edges = T.band_edges(T.Y_MSC_PLANE)
    banded = T.banded_world(pieces, edges)              # what load_world(banded=True) returns
    o, d, p = muons(pieces, a.n, a.seed)
    rec = {"gdml": os.path.basename(a.gdml), "device_float": os.environ.get("MU2EFS_DEVICE_FLOAT", "unset"),
           "pieces": len(pieces), "bands": len(edges) - 1, "seed": a.seed}
    rec["banded"] = compare(banded, o, d, p, a.seed, edges)
    k = slice(0, a.n_list)
    rec["piece_list"] = compare(pieces, o[k], d[k], p[k], a.seed, edges)
    rec["identical"] = rec["banded"]["identical"] and rec["piece_list"]["identical"]
    rec["seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0 if rec["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
