"""DeviceChain wiring of the opt-in approximation tracker_hits=library (trkfastsim.digi.hitlib): the refused
combinations and the registry level reaching the chain."""
import numpy as np
import pytest


def test_device_chain_refuses_hit_library_with_rows_or_deltas():
    from beamfastsim import cetracker as H
    for kw in ({"nrow_library": "default"}, {"deltas": "default"}, {"response": None}):
        with pytest.raises(ValueError, match="hit_library"):
            H.DeviceChain("o", ["m"], "g", **{"response": "default", "hit_library": "x.npz", **kw})


def test_tracker_hits_library_reaches_the_device_chain(monkeypatch):
    from beamfastsim import approximations as BA, cetracker as H

    class Reached(Exception):
        pass
    seen = {}

    def chain(**kw):
        seen.update(kw)
        raise Reached
    monkeypatch.setattr(H, "DeviceChain", chain)
    monkeypatch.setattr(H, "_CHAIN", {})
    kw = BA.W2.select(overrides={"tracker_hits": "library"}).apply_kwargs({"offline_root": "o", "response": "default"})
    with pytest.raises(Reached):
        H.bench_run(({"x": np.zeros(1)}, 1), **kw)
    assert seen == {"offline_root": "o", "response": "default", "hit_library": "default"}
    assert "hit_library" not in BA.W2.select("fast").apply_kwargs({})
