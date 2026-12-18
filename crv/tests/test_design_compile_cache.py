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
rec = dict(record=CLI._compile_record(), out=CLI._add_compile_record(dict()), inefficiency=r["inefficiency"])
print(json.dumps(rec, default=str))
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


WIRED = """
import json, sys
sys.path[:0] = [{crv!r}]
import jax, jax.numpy as jnp
from crvfastsim.design import __main__ as CLI


def fake_evaluate(a):                                  # one small kernel in place of the chain (no lookup tables)
    y = jax.jit(lambda v: jnp.sin(v) * 1.5 + v.sum())(jnp.arange(37.0))
    CLI._write(a.out, CLI._add_compile_record(dict(y=float(y[2]))))


CLI.cmd_evaluate = fake_evaluate                       # main() binds the subcommand when it builds the parser
sys.exit(CLI.main(sys.argv[1:]))
"""


def _cli(tmp_path, args, env_cache=None):
    env = {k: v for k, v in os.environ.items() if k != "JAX_COMPILATION_CACHE_DIR"}
    if env_cache:
        env["JAX_COMPILATION_CACHE_DIR"] = str(env_cache)
    r = subprocess.run([sys.executable, "-c", WIRED.format(crv=str(TESTS.parent)), *args], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return r


def test_main_writes_the_record_with_the_option_only(tmp_path):
    """Through main(): with --compile-cache the written output carries this run's record (cold, then warm with no
    miss) and the totals go to stderr; a cache from the environment alone leaves the output without it."""
    common = ["evaluate", "--muons", "unused.npz", "--dtype", "float64"]
    outs = [tmp_path / "cold.json", tmp_path / "warm.json", tmp_path / "env.json"]
    for out in outs[:2]:
        r = _cli(tmp_path, ["--compile-cache", str(tmp_path / "cache"), *common, "--out", str(out)])
        assert "# compile cache totals:" in r.stderr
    cold, warm = (json.loads(o.read_text())["compile_cache"] for o in outs[:2])
    assert cold["start"]["state"] == "cold" and cold["totals"]["writes"] >= 1
    assert warm["start"]["state"] == "warm" and warm["totals"]["hits"] >= 1 and warm["totals"]["misses"] == 0
    r = _cli(tmp_path, [*common, "--out", str(outs[2])], env_cache=tmp_path / "envcache")
    assert "compile_cache" not in json.loads(outs[2].read_text()) and '"source": "env"' in r.stderr
