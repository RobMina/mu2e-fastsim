"""slabcheck drives hepsimkernels.muslabcompare: the fast arms and observables are the library's (no data files)."""
import numpy as np

from hepsimkernels import muslabcompare
from trkfastsim.validation import slabcheck


def test_slabcheck_uses_the_library_arms():
    assert slabcheck.fast is muslabcompare.fast and slabcheck.G4_CONCRETE is muslabcompare.G4_CONCRETE
    assert slabcheck._summ is muslabcompare.summarise and slabcheck.VARIANTS is muslabcompare.VARIANTS


def test_interior_row_with_the_tracker_kink():
    from mu2efastsim import materials
    from trkfastsim.sim import steps as st
    mat = materials.BY_NAME["G4_Al"]
    g4 = np.random.default_rng(2).normal(0.0, 3e-3, (4000, 2))
    row, why = muslabcompare.interior_row(st.slab_group, "G4_Al", mat, 5.0, 1000, g4, 4000,
                                          np.random.default_rng([1, 5000, 1000]), 3000)
    assert why is None and row["fast_surv"] > 0.99 and 0.0 < row["ratio"][0] < 10.0
