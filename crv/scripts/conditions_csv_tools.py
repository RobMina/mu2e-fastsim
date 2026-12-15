"""CRV conditions CSVs of a stock job (the --calib / --deviation inputs of the fast chain), and their comparison.

    python3 conditions_csv_tools.py from-dump crvreco.root crvcalib.csv      # crvdump/calib tree -> calib CSV
    python3 conditions_csv_tools.py photon-csv content.txt crvphoton.csv     # dbTool CRVPhoton content -> deviation CSV
    python3 conditions_csv_tools.py diff A.csv B.csv [--json OUT.json]       # per-column differences, byte identity

from-dump: the `calib` tree CrvRecoTableDumper writes at the first event (CRVCalib, CRVStatus and CRVOrdinal as the job
resolved them, one row per channel) in the layout chain.Conditions.from_csv reads:
`# channel,pedestal,pulsearea,pulseheight,timeoffset,status,roc,feb,febch`, four decimals for the floats.
photon-csv: the `channel,photonYieldDeviation` rows of `dbTool print-run ... --table CRVPhoton --content` (the table's own
CSV, three decimals), sorted by channel, no header. numpy and uproot only (no crvfastsim import), so it runs in any
analysis Python.
"""
import argparse
import json
import sys

import numpy as np

CALIB_COLUMNS = ("channel", "pedestal", "pulsearea", "pulseheight", "timeoffset", "status", "roc", "feb", "febch")
CALIB_FMT = ["%d", "%.4f", "%.4f", "%.4f", "%.4f", "%d", "%d", "%d", "%d"]


def calib_rows(path, run=None):
    """[nchannel, 9] rows of the crvdump/calib tree, sorted by channel (one row per channel required). run: the run the
    CSV is named for; the dump must come from that run (its conditions are the run's)."""
    import uproot
    with uproot.open(path) as f:
        t = f["crvdump/calib"].arrays(list(CALIB_COLUMNS) + ["run"], library="np")
    if run is not None:
        runs = np.unique(np.asarray(t["run"], np.int64))
        if runs.tolist() != [int(run)]:
            raise ValueError(f"{path}: crvdump/calib is from run(s) {runs.tolist()}, not {run}")
    rows = np.stack([np.asarray(t[c], float) for c in CALIB_COLUMNS], axis=1)
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    ch = rows[:, 0].astype(np.int64)
    if len(ch) == 0 or len(np.unique(ch)) != len(ch):
        raise ValueError(f"{path}: crvdump/calib must have exactly one row per channel ({len(ch)} rows)")
    return rows


def write_calib(rows, out):
    np.savetxt(out, rows, delimiter=",", fmt=CALIB_FMT, header=",".join(CALIB_COLUMNS))


def photon_rows(path):
    """[(channel, deviation)] of a CRVPhoton CSV content dump; lines that are not 'int,float' are skipped."""
    rows = []
    for line in open(path):
        parts = line.strip().split(",")
        if len(parts) != 2:
            continue
        try:
            rows.append((int(parts[0]), parts[1].strip(), float(parts[1])))
        except ValueError:
            continue
    if not rows:
        raise ValueError(f"{path}: no channel,deviation rows")
    rows.sort(key=lambda r: r[0])
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate channels")
    return rows


def write_photon(rows, out):
    with open(out, "w") as f:
        f.writelines(f"{c},{text}\n" for c, text, _ in rows)


def diff(a, b):
    """Per-column max |a - b| over the common channels, channels only in one file, and byte identity. Both files must
    be calib (9 columns) or photon (2 columns) CSVs with one row per channel."""
    A = np.loadtxt(a, delimiter=",", comments="#", ndmin=2)
    B = np.loadtxt(b, delimiter=",", comments="#", ndmin=2)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"column count differs: {A.shape[1]} vs {B.shape[1]}")
    if A.shape[1] not in (len(CALIB_COLUMNS), 2):
        raise ValueError(f"{A.shape[1]} columns: neither a calib ({len(CALIB_COLUMNS)}) nor a photon (2) CSV")
    for path, X in ((a, A), (b, B)):
        ch = X[:, 0].astype(np.int64)
        if len(np.unique(ch)) != len(ch):
            raise ValueError(f"{path}: duplicate channels")
    A, B = A[np.argsort(A[:, 0], kind="stable")], B[np.argsort(B[:, 0], kind="stable")]   # searchsorted needs order
    ca, cb = A[:, 0].astype(np.int64), B[:, 0].astype(np.int64)
    common = np.intersect1d(ca, cb)
    ia, ib = np.searchsorted(ca, common), np.searchsorted(cb, common)
    names = CALIB_COLUMNS if A.shape[1] == len(CALIB_COLUMNS) else ("channel", "deviation")
    d = np.abs(A[ia] - B[ib])
    out = {"a": a, "b": b, "channels_a": int(len(ca)), "channels_b": int(len(cb)),
           "only_a": int(len(np.setdiff1d(ca, cb))), "only_b": int(len(np.setdiff1d(cb, ca))),
           "bytes_identical": open(a, "rb").read() == open(b, "rb").read(),
           "max_abs_diff": {n: float(d[:, j].max()) if len(d) else 0.0 for j, n in enumerate(names) if j},
           "channels_differing": {n: int((d[:, j] > 0).sum()) for j, n in enumerate(names) if j}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("from-dump")
    p.add_argument("dump")
    p.add_argument("out")
    p.add_argument("--run", type=int, default=None, help="refuse a dump from any other run")
    p = sub.add_parser("photon-csv")
    p.add_argument("content")
    p.add_argument("out")
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "from-dump":
        rows = calib_rows(a.dump, a.run)
        write_calib(rows, a.out)
        print(f"{a.out}: {len(rows)} channels, {int((rows[:, 5] != 0).sum())} with a status bit")
    elif a.cmd == "photon-csv":
        rows = photon_rows(a.content)
        write_photon(rows, a.out)
        print(f"{a.out}: {len(rows)} channels")
    else:
        r = diff(a.a, a.b)
        if a.json:
            json.dump(r, open(a.json, "w"), indent=1)
        json.dump(r, sys.stdout, indent=1)
        print()


if __name__ == "__main__":
    main()
