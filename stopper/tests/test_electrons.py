"""W11 S3a: decay electrons born in the plates of a layered stack leave the stopper or stop in it, with their energy
accounted for (left in the stopper, carried out, or in photons and deltas)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("hepsimkernels.estep")
from hepsimkernels import mustop  # noqa: E402
from hepsimkernels.eloss import ME  # noqa: E402
from stopperfastsim import electrons as E  # noqa: E402
from stopperfastsim import geometry as G  # noqa: E402

import _stopper_toy as T  # noqa: E402


def _decays(stack, n, rng):
    lo, hi, mat, row, lay, role = stack.boxes()
    plates = np.flatnonzero(role == "plate")
    b = plates[rng.integers(0, len(plates), n)]
    xl = lo[b] + rng.random((n, 3)) * (hi[b] - lo[b])
    t, T, d = mustop.mu_plus_decay(rng, n)
    df = pd.DataFrame({"e_pdg": np.full(n, -11), "e_T": T})
    df[["x", "y", "z"]] = stack.to_global(xl)
    df[["ex", "ey", "ez"]] = d
    return df


def test_decay_positrons_leave_or_stop_with_energy_closed():
    rng = np.random.default_rng(8)
    stack = T.toy(G.Pose(centre=(-3904.0, 0.0, 22400.0)))
    ew = E.ElectronWorld(stack)
    dec = _decays(stack, 400, rng)
    out, photons, r = E.leave_stopper(dec, ew, rng)
    assert len(out) == 400 and np.all(out.stopped | out.escaped) and not np.any(out.stopped & out.escaped)
    dep = out[[c for c in out.columns if c.startswith("edep_")]].to_numpy().sum(1)   # the deltas' energy included
    sec = np.zeros(len(out))
    np.add.at(sec, r.photons.track, r.photons.energy)
    np.add.at(sec, r.annihilation.track, r.annihilation.energy)
    pairs = np.bincount(r.annihilation.track, minlength=len(out)) // 2
    np.testing.assert_allclose(out.T0, out["T"] + dep + out.air + sec - 2 * ME * pairs, rtol=1e-9, atol=1e-9)
    delta_e = np.zeros(len(out))
    np.add.at(delta_e, r.deltas.track, r.deltas.energy)
    np.testing.assert_allclose(dep + out.air, sum(r.edep.values()) + r.air + delta_e, rtol=1e-9, atol=1e-9)
    assert len(r.deltas.track) > 0                                    # the deltas' bookkeeping is exercised
    assert r.air.mean() < 0.2                                        # mm-wide air gaps
    assert 0.2 < out.escaped.mean() < 0.95     # sanity band only (inner plates sit between counters); not a validation
    lo, hi = stack.global_bbox(E.PAD_MM)
    p = out.loc[out.escaped, ["x", "y", "z"]].to_numpy()
    on_face = (np.isclose(p, lo, atol=1e-3) | np.isclose(p, hi, atol=1e-3)).any(1)
    assert on_face.mean() > 0.99
    assert set(c for c in out.columns if c.startswith("edep_")) <= {"edep_al", "edep_up", "edep_down"}
    assert (out.edep_al > 0).mean() > 0.99                           # born in the plate
    assert set(photons.kind) <= {"brems", "annihilation"} and (photons.kind == "annihilation").sum() == 2 * pairs.sum()
