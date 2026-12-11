"""GPU-only CRY generation timing: raw device draws and the C++ reference (cryjax.timing), then the Mu2e accepted
passes (projection and stock selection on the device, DeviceCosmicSource)."""
import argparse
import json
from pathlib import Path
import time

import jax
from cryjax.timing import time_device, time_native

from . import cry_device as D
from .cosmic_cry import PRESETS
from .cry_native import CrySource


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gdml", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--events", type=int, default=50000)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--config", choices=sorted(PRESETS), default="extracted")
    a = p.parse_args()
    if jax.default_backend() != "gpu":
        raise RuntimeError("GPU backend required")
    config = PRESETS[a.config](a.gdml)
    results = {"devices": [str(d) for d in jax.devices()], "raw": [], "accepted_passes": []}
    tables, meta = D.device_tables()
    results["tables"] = meta
    # raw draws in the device float (fresh fold_in key per pass) and the C++ reference: cryjax.timing
    results["raw"] = time_device(tables, jax.random.key(7981), showers=100000, capacity=400000, repeat=a.repeat,
                                 dtype=D.FLOAT)
    results["raw_cpp"] = time_native(lambda: CrySource(seed=1445), 100000)
    with D.DeviceCosmicSource(config, seed=64201) as source:
        for i in range(a.repeat):
            start = time.perf_counter()
            before_kernel, before_copy = source.kernel_wall_s, source.copy_wall_s
            gen, subruns, receipt = source.generate(a.events, subrun=i+1)
            elapsed = time.perf_counter()-start
            results["accepted_passes"].append({"wall_s": elapsed, "kernel_s": source.kernel_wall_s-before_kernel,
                                                "copy_s": source.copy_wall_s-before_copy,
                                                "events": int(gen.event.nunique()), "particles": len(gen),
                                                "receipt": receipt})
    results["timing_scope"] = "GPU generation/projection/selection; host parsing setup, selected-buffer copies and DataFrame packing identified separately; cold pass includes compilation"
    Path(a.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
