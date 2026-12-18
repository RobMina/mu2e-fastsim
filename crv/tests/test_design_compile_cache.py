"""python -m crvfastsim.design --compile-cache: the design chain's kernels from JAX's persistent compilation cache.

Two processes score the same design on one cache directory: the first starts cold and compiles, the second starts
warm, reads executables from the cache and gives the same figures of merit; the run's record says which it was. A
cache directory from the job environment (JAX_COMPILATION_CACHE_DIR) is reported on stderr and leaves outputs
unchanged."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("jax")

from crvfastsim.design import __main__ as CLI  # noqa: E402

TESTS = Path(__file__).resolve().parent

PROBE = """
import argparse, json, sys
sys.path[:0] = [{tests!r}, {crv!r}]
import numpy as np
from crvfastsim.design import __main__ as CLI, fom as F, module as M
from test_design import COUNTERS, _ctx, _muons
with open(sys.argv[2], "w") as f:
    f.write(COUNTERS)
d = sys.argv[1] or None
CLI._compile_cache_start(argparse.Namespace(compile_cache=d, compile_cache_by_device=bool(d)))
r = F.evaluate(M.Design(), _muons(1500), _ctx(sys.argv[2]), F.FomConfig(), dtype=np.float64)
print(json.dumps(dict(record=CLI._compile_record(), out=CLI._add_compile_record(dict()), inefficiency=r["inefficiency"]),
                 default=str))
"""


def _run(tmp_path, cache, env_cache=None):
    env = {k: v for k, v in os.environ.items() if k != "JAX_COMPILATION_CACHE_DIR"}
    if env_cache:
        env["JAX_COMPILATION_CACHE_DIR"] = str(env_cache)
    out = subprocess.run([sys.executable, "-c", PROBE.format(tests=str(TESTS), crv=str(TESTS.parent)), str(cache or ""),
                          str(tmp_path / "counters.txt")], check=True, env=env, capture_output=True, text=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_design_chain_reads_its_kernels_from_the_cache(tmp_path):
    cache = tmp_path / "cache"
    first, second = _run(tmp_path, cache), _run(tmp_path, cache)
    s1, s2 = first["record"]["start"], second["record"]["start"]
    assert s1["source"] == "enable" and s1["state"] == "cold" and s2["state"] == "warm"
    assert Path(s1["dir"]).parent == cache.resolve()                  # --compile-cache-by-device: one subdirectory
    t1, t2 = first["record"]["totals"], second["record"]["totals"]
    assert t1["misses"] > 0 and t2["hits"] > 0 and t2["misses"] < t1["misses"]
    assert t2["misses"] == 0 and t2["writes"] == 0                     # every kernel read back, nothing new written
    assert first["inefficiency"] == second["inefficiency"]            # the same executables
    assert second["out"]["compile_cache"]["start"]["state"] == "warm"  # --compile-cache: the record is in the output


def test_cache_from_the_job_environment_is_recorded(tmp_path):
    r = _run(tmp_path, None, env_cache=tmp_path / "envcache")
    assert r["record"]["start"]["source"] == "env" and r["record"]["start"]["state"] == "cold"
    assert r["out"] == {}                                             # env only: outputs unchanged (stderr has it)


def test_no_cache_no_record(monkeypatch):
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    CLI._COMPILE.clear()
    CLI._compile_cache_start(argparse.Namespace(compile_cache=None, compile_cache_by_device=False))
    assert CLI._compile_record() is None
    with pytest.raises(SystemExit) as e:
        CLI.main(["--compile-cache-by-device", "geometry"])           # by-device needs a directory
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        CLI.main(["--compile-cache", "unused", "geometry"])           # geometry compiles nothing
    assert e.value.code == 2
