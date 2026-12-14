#!/usr/bin/env python3
"""Split one suite's test files into N shards for parallel CI jobs, balanced by measured per-file time.

usage: ci_shard.py SUITE TESTDIR K/N           prints the test files of shard K (1..N), one per line
       ci_shard.py SUITE TESTDIR --check K/N   checks that the N shards partition TESTDIR's test files (K is ignored)

Every file matching pytest's default pattern (test_*.py, *_test.py, any depth under TESTDIR) goes to exactly one shard
(greedy longest-processing-time on .github/ci_shard_weights.json; a file without a weight counts as DEFAULT seconds), so
a new or renamed test file always runs. The partition depends only on the file list and the weights, so every shard job
of a run computes the same one. Paths are printed relative to the suite directory (the pytest working directory).
"""
import json
import sys
from pathlib import Path

DEFAULT = 5.0


def files(testdir):
    root = Path(testdir)
    found = {p for p in root.rglob("test_*.py")} | {p for p in root.rglob("*_test.py")}
    return sorted(p.as_posix() for p in found if "__pycache__" not in p.parts)


def shards(suite, testdir, n):
    weights = json.loads((Path(__file__).parent / "ci_shard_weights.json").read_text()).get(suite, {})
    load = [0.0] * n
    out = [[] for _ in range(n)]
    for f in sorted(files(testdir), key=lambda f: (-weights.get(f, DEFAULT), f)):
        k = min(range(n), key=lambda i: (load[i], i))
        out[k].append(f)
        load[k] += weights.get(f, DEFAULT)
    return out, load


def main(argv):
    suite, testdir = argv[1], argv[2]
    check = argv[3] == "--check"
    k, n = (int(x) for x in argv[-1].split("/"))
    if not 1 <= k <= n:
        raise SystemExit(f"shard {argv[-1]}: need 1 <= K <= N")
    if check:
        parts, load = shards(suite, testdir, n)
        flat = [f for p in parts for f in p]
        assert sorted(flat) == files(testdir) and len(set(flat)) == len(flat), "shards do not partition the test files"
        assert all(parts), "an empty shard"
        for i, (p, s) in enumerate(zip(parts, load), 1):
            print(f"shard {i}/{n}: {len(p)} files, {s:.0f} s weighted")
        return 0
    print("\n".join(shards(suite, testdir, n)[0][k - 1]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
