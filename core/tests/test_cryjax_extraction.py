"""The CRY pieces extracted to cryjax: the image builds cryjax's shim source, and the old paths still work."""
from importlib import resources
from pathlib import Path


def test_shim_source_comes_from_cryjax():
    """No copy of the shim here: the image overlay writes cryjax's packaged source into its build directory."""
    core = Path(__file__).resolve().parents[1]
    assert not (core / "native/cry/cry_shim.cc").exists()
    recipe = (core / "native/cry/cry-overlay.def").read_text()
    assert 'resources.files("cryjax").joinpath("native/cry_shim.cc")' in recipe
    assert b'extern "C"' in resources.files("cryjax").joinpath("native/cry_shim.cc").read_bytes()


def test_old_import_paths_and_mu2e_defaults(monkeypatch):
    from mu2efastsim import cry_constants, cry_native, cry_tables
    import cryjax.tables
    assert cry_tables.SEA_LEVEL_SHA256 == cry_constants.SEA_LEVEL_SHA256 == cryjax.tables.SEA_LEVEL_SHA256
    assert cry_native.CryBatch is __import__("cryjax.native", fromlist=["CryBatch"]).CryBatch
    seen = {}
    monkeypatch.delenv("CRYDATAPATH", raising=False)
    monkeypatch.delenv("MU2E_CRY_LIBRARY", raising=False)
    monkeypatch.setattr(cryjax.native.CrySource, "__init__", lambda self, **kw: seen.update(kw))
    cry_native.CrySource(seed=3)
    assert seen == {"data": "/opt/cry/data", "library": "/opt/cry/lib/libmu2ecry.so", "seed": 3}


def _main_raw_summary(r):
    """cry_device_check._raw_summary at main 6bdf5392 (now cryjax.timing.raw_summary)."""
    import numpy as np
    from mu2efastsim import cry_tables as T
    mask = np.asarray(r["mask"])
    return {"showers": len(r["clocks"]), "particles": int(r["particles"]),
            "mean_multiplicity": float(np.mean(r["multiplicity"])),
            "multiplicity_p99": float(np.quantile(r["multiplicity"], .99)),
            "max_multiplicity": int(np.max(r["multiplicity"])),
            "dt_s": float(r["clocks"][-1]),
            "rates": {str(p): float(np.sum(np.asarray(r["pdg"])[mask] == p)/float(r["clocks"][-1]))
                       for p in (*T.PDG, -13, -11, -211, -321)}}


def _main_native_summary(raw):
    """The raw_cpp block of cry_device_check.main at main 6bdf5392, without its timers (now cryjax.timing)."""
    import numpy as np
    from mu2efastsim import cry_tables as T
    ids = raw.particles["pdg"]
    counts = np.bincount(raw.particles["shower"].astype(np.int64), minlength=100000)
    return {"particles": len(ids), "mean_multiplicity": float(np.mean(counts)),
            "max_multiplicity": int(np.max(counts)), "dt_s": raw.live_seconds,
            "rates": {str(p): float(np.sum(ids == p)/raw.live_seconds) for p in (*T.PDG, -13, -11, -211, -321)}}


def test_timing_summaries_identical_to_main():
    """cry_device_check's summaries moved to cryjax.timing unchanged (same JSON text for the same draws)."""
    import json
    import numpy as np
    from cryjax import timing
    from cryjax.native import PARTICLE_DTYPE, CryBatch
    rng = np.random.default_rng(3)
    mult = rng.integers(1, 6, 1000)
    n = int(mult.sum())
    pool = 6000
    pdg = np.zeros(pool, np.int64)
    pdg[:n] = rng.choice([13, -13, 22, 11, -11, 2112, 2212, 211, -321], n)
    r = {"mask": np.arange(pool) < n, "clocks": np.cumsum(rng.exponential(5e-8, 1000)), "particles": np.int64(n),
         "multiplicity": mult, "pdg": pdg}
    assert json.dumps(timing.raw_summary(r)) == json.dumps(_main_raw_summary(r))
    rows = np.zeros(n, PARTICLE_DTYPE)
    rows["shower"] = np.repeat(np.arange(1000), mult)
    rows["pdg"] = pdg[:n]
    batch = CryBatch(rows, r["clocks"], 0.0)
    ours = timing.batch_summary(batch, 100000)
    assert json.dumps(ours) == json.dumps(_main_native_summary(batch))
