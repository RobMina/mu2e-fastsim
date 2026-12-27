"""Umbrella integration: the CE device chain's default digitiser options against the tracker digitiser."""
import pytest

pytest.importorskip("trkfastsim")
pytest.importorskip("jax")
from beamfastsim import cetracker as H                                    # noqa: E402
from trkfastsim.digi import digi_resident as DR                           # noqa: E402


def test_default_digi_electronics_are_valid_levers():
    """The default electronics levers of the resident digitiser validate (digi_resident.electronics_options) and keep
    the flat entries at most the pair capacity."""
    opts = DR.electronics_options(H.DIGI_ELECTRONICS)
    assert 1 <= opts["entries_per_straw"] <= 4 and opts["saturation_pool"] and opts["saturation_tiles"] == "bounded"


@pytest.fixture(autouse=True, scope="module")
def x64():
    import jax
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.fixture(scope="module")
def helpers():
    """The tracker's test_digi.py (public Run 1A conditions fixture and its step helper)."""
    import importlib.util
    import sys
    from pathlib import Path
    import trkfastsim
    path = Path(trkfastsim.__file__).parents[1] / "tests" / "test_digi.py"
    if not path.is_file() or not (path.parent / "data" / "digi_job_excerpt.fcl").is_file():
        pytest.skip("tracker checkout with tests/test_digi.py and its public conditions fixture required")
    spec = importlib.util.spec_from_file_location("tracker_fixture_cetracker_digi", path)
    module = importlib.util.module_from_spec(spec)
    previous_path = sys.path[:]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = previous_path
    return module


def _chain_steps(c, helpers, nev=6):
    """The chain's [event, slot] step arrays (DIGI_COLS, plane, panel, straw, valid) for random steps; event 3 has
    none."""
    import numpy as np
    rng = np.random.default_rng(11)
    straws = rng.choice(np.arange(500, 900), size=30, replace=False)
    rows = [[] if e == 3 else [helpers._step(c, int(rng.choice(straws)), b=float(rng.uniform(-2.3, 2.3)),
                                             zpos=float(rng.uniform(-300, 300)), t=float(rng.uniform(300, 1650)),
                                             eion=float(rng.uniform(2e-4, 6e-3)), ion=int(rng.uniform() < 0.2))
                                for _ in range(int(rng.integers(20, 40)))] for e in range(nev)]
    slots = max(len(r) for r in rows)
    s = {k: np.zeros((nev, slots)) for k in H.DIGI_COLS}
    s.update({k: np.zeros((nev, slots), np.int64) for k in ("shape", "ion", "plane", "panel", "straw")})
    s["valid"] = np.zeros((nev, slots), bool)
    for e, r in enumerate(rows):
        for j, row in enumerate(r):
            for k in H.DIGI_COLS:
                s[k][e, j] = row[k]
            sid = int(row["sid"])
            s["plane"][e, j], s["panel"][e, j], s["straw"][e, j] = sid >> 10, (sid >> 7) & 7, sid & 0x7f
            s["valid"][e, j] = True
    return s


@pytest.mark.parametrize("resident,electronics", [(False, None), (True, None), (True, "default")])
def test_chain_digis_do_not_depend_on_the_chunking_or_an_overflow_retry(helpers, resident, electronics, monkeypatch):
    """DeviceChain.digitize keys each event's draws by its index in the batch (one key, each chunk's first event as
    the digitiser's event_offset): chunks of 6, 4, 2 and 1 events, and a chunk halved after an OverflowError, give the
    same digis event by event; also with the shipped electronics levers (DIGI_ELECTRONICS)."""
    from types import SimpleNamespace
    import numpy as np
    from trkfastsim.digi import digi_jax as DJ
    c = helpers._assemble(helpers.FIX)
    chain = object.__new__(H.DeviceChain)
    chain.cond, chain.digi_chunk, chain.resident_digis, chain.digi_stats = c, 8000, resident, {}
    chain.digi_electronics = None if electronics is None else DR.electronics_options(H.DIGI_ELECTRONICS)
    res = {"tracker": SimpleNamespace(steps=_chain_steps(c, helpers))}

    def same(a, b):
        assert len(a["ev"]) == len(b["ev"])
        for e in range(6):
            x = {k: np.asarray(v)[np.asarray(a["ev"]) == e] for k, v in a.items()}
            y = {k: np.asarray(v)[np.asarray(b["ev"]) == e] for k, v in b.items()}
            assert (len(x["ev"]) > 0) == (e != 3), e
            for k in x:
                assert x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k], equal_nan=True), (e, k)

    one = chain.digitize(res, 7, chunk=6)
    for chunk in (4, 2, 1):
        same(chain.digitize(res, 7, chunk=chunk), one)
    mod = DR if resident else DJ
    real = mod.digitize

    def capped(st, nev, *args, **kw):      # a chunk of more than two events is beyond the (mock) capacity
        if nev > 2:
            raise OverflowError("mock capacity")
        return real(st, nev, *args, **kw)
    monkeypatch.setattr(mod, "digitize", capped)
    same(chain.digitize(res, 7, chunk=6), one)
