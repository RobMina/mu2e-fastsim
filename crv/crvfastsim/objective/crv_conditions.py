"""Per-period CRV conditions mapped to the forward's channel ids (stage K1 of the calibration-from-data plan, reference
(b) by the reuse route of decision O12).

Reads the CRV group's conditions tables as ``dbTool print-content`` prints them (or text payloads in the same format,
such as the pass1 ``CRVSiPM_pass1.txt`` / ``CRVTime_pass1.txt``): ``TABLE <name>`` header lines, ``#`` comments, then
comma-separated rows. Tables:

- ``CRVSiPM``: channel, pedestal, pulseHeight, pulseArea (``CrvCalibration`` / ``CrvPedestalFinder``);
- ``CRVTime``: channel, timeOffset (``CrvTimeOffsets``);
- ``CRVBadChan``: channel, status (bit mask; bits 0-2 disable a channel in the stock charge generator).

The channel id of every table is Offline's ``4 x CRSScintillatorBarIndex + SiPM number``, the id the forward and the
fast chain use (``crvfastsim.chain.Conditions``, ``ex_observations``, ``crv_observations``). The output is the fast
chain's conditions CSV (``channel,pedestal,pulsearea,pulseheight,timeoffset,status,roc,feb,febch``) plus a last
``missing`` column, one row per channel of the geometry (the fast chain reads the first nine columns). Channels a
table does not list keep a fill value and are flagged in ``missing`` (bit 0 CRVSiPM, bit 1 CRVTime; bit 2 not in the
CRVOrdinal map, which does not disable a channel): the per-SiPM
rows disable them; a channel absent from CRVBadChan has status 0, as in the stock BadChan semantics. ``roc``,
``feb``, ``febch`` come from a template conditions CSV of the same geometry when given (the online channel map is not
part of these tables), else -1. With the CRVOrdinal map (``--ordinal``: Offline
``CRVConditions/data/<crs name>.txt``, columns Channel ROC FEB FEBchannel; ``extracted_v04.txt`` for the extracted
v04-v06 geometries, user decision 2026-12-21) they come from the map, the one reco applies; a channel the map does not
list keeps -1 and is flagged in ``missing`` bit 2.

The tables are CRV-group calibration constants (collaboration-internal): keep the outputs private.
"""
from __future__ import annotations

import argparse

import numpy as np

COLUMNS = ("channel", "pedestal", "pulsearea", "pulseheight", "timeoffset", "status", "roc", "feb", "febch",
           "missing")
TABLES = {"CRVSiPM": ("channel", "pedestal", "pulseHeight", "pulseArea"),
          "CRVTime": ("channel", "timeOffset"),
          "CRVBadChan": ("channel", "status")}


def parse_tables(text):
    """``{table name: float array [n_rows, n_columns]}`` from dbTool / pass1 text. Columns follow ``TABLES``; a table
    with a different column count is refused."""
    out, name, rows = {}, None, []

    def flush():
        if name is not None:
            arr = np.array(rows, float).reshape(-1, len(TABLES[name])) if rows else np.zeros((0, len(TABLES[name])))
            if name in out:
                raise ValueError(f"table {name} appears twice")
            out[name] = arr

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.upper().startswith("TABLE"):
            flush()
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"bad TABLE line: {raw!r}")
            name = parts[1]
            if name not in TABLES:
                raise ValueError(f"unknown CRV table {name}")
            rows = []
            continue
        if line.startswith("#"):
            continue
        if name is None:
            raise ValueError("data row before any TABLE line")
        vals = [v.strip() for v in line.split(",")]
        if len(vals) != len(TABLES[name]):
            raise ValueError(f"table {name}: expected {len(TABLES[name])} columns, got {len(vals)}: {raw!r}")
        rows.append([float(v) for v in vals])
    flush()
    return out


def parse_ordinal(text):
    """Offline's CRVOrdinal channel map (``CRVOrdinalMaker``'s text file: a header line ``Channel ROC FEB FEBchannel``,
    then whitespace-separated integer rows): int array [n, 4] (channel, roc, feb, febch)."""
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if not rows and not parts[0].lstrip("-").isdigit():
            if [p.lower() for p in parts[:4]] != ["channel", "roc", "feb", "febchannel"]:
                raise ValueError(f"unexpected CRVOrdinal header: {raw!r}")
            continue
        if len(parts) != 4:
            raise ValueError(f"CRVOrdinal row needs 4 columns: {raw!r}")
        rows.append([int(v) for v in parts])
    arr = np.array(rows, np.int64).reshape(-1, 4)
    if len(np.unique(arr[:, 0])) != len(arr):
        raise ValueError("CRVOrdinal map: duplicate channel ids")
    if len({(r, f, c) for _, r, f, c in arr}) != len(arr):
        raise ValueError("CRVOrdinal map: duplicate (roc, feb, febch)")
    return arr


def _channels(arr, name, nchan):
    ch = arr[:, 0]
    if np.any(ch != np.floor(ch)) or np.any(ch < 0):
        raise ValueError(f"table {name}: channel ids must be nonnegative integers")
    ch = ch.astype(np.int64)
    if len(np.unique(ch)) != len(ch):
        raise ValueError(f"table {name}: duplicate channel ids")
    if np.any(ch >= nchan):
        raise ValueError(f"table {name}: channel id {ch.max()} outside the geometry ({nchan} channels)")
    return ch


def build(tables, nchan, template=None, fill=np.nan, ordinal=None):
    """Dense per-channel arrays (``COLUMNS``) for ``nchan`` channels from parsed ``tables``; ``ordinal`` (the
    :func:`parse_ordinal` array) gives roc/feb/febch; ``template`` (not with ``ordinal``) copies them from a CSV."""
    out = {k: np.full(nchan, fill) for k in ("pedestal", "pulsearea", "pulseheight", "timeoffset")}
    out["channel"] = np.arange(nchan)
    out["status"] = np.zeros(nchan, np.int64)
    out["missing"] = np.zeros(nchan, np.int64)
    sipm, time, bad = (tables.get(k) for k in TABLES)
    if sipm is not None:
        ch = _channels(sipm, "CRVSiPM", nchan)
        out["pedestal"][ch], out["pulseheight"][ch], out["pulsearea"][ch] = sipm[:, 1], sipm[:, 2], sipm[:, 3]
    if time is not None:
        ch = _channels(time, "CRVTime", nchan)
        out["timeoffset"][ch] = time[:, 1]
    if bad is not None:
        ch = _channels(bad, "CRVBadChan", nchan)
        st = bad[:, 1]
        if np.any(st != np.floor(st)) or np.any(st < 0):
            raise ValueError("table CRVBadChan: status must be a nonnegative integer bit mask")
        out["status"][ch] = st.astype(np.int64)
    listed = lambda t: np.isin(np.arange(nchan), t[:, 0].astype(np.int64)) if t is not None else np.zeros(nchan, bool)
    out["missing"] |= np.where(listed(sipm), 0, 1) | np.where(listed(time), 0, 2)
    if ordinal is not None and template is not None:
        raise ValueError("give the CRVOrdinal map or a template CSV for roc/feb/febch, not both")
    if ordinal is not None:
        ordinal = np.asarray(ordinal, np.int64)
        if np.any(ordinal[:, 0] < 0) or np.any(ordinal[:, 0] >= nchan):
            raise ValueError("CRVOrdinal map: channel id outside the geometry")
        for j, k in enumerate(("roc", "feb", "febch"), start=1):
            v = np.full(nchan, -1, np.int64)
            v[ordinal[:, 0]] = ordinal[:, j]
            out[k] = v
        out["missing"] |= np.where(np.isin(np.arange(nchan), ordinal[:, 0]), 0, 4)
    elif template is not None:
        t = load_csv(template)
        for k in ("roc", "feb", "febch"):
            v = np.full(nchan, -1, np.int64)
            n = min(nchan, len(t[k]))
            v[:n] = t[k][:n]
            out[k] = v
    else:
        for k in ("roc", "feb", "febch"):
            out[k] = np.full(nchan, -1, np.int64)
    return out


def write_csv(path, cond, header=""):
    cond = dict(cond)
    cond.setdefault("missing", np.zeros(len(cond["channel"]), np.int64))
    cols = np.column_stack([cond[k] for k in COLUMNS])
    fmt = ["%d", "%.6g", "%.6g", "%.6g", "%.6g", "%d", "%d", "%d", "%d", "%d"]
    np.savetxt(path, cols, delimiter=",", fmt=fmt, header=(header + "\n" if header else "") + ",".join(COLUMNS))


def load_csv(path):
    a = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    if a.shape[1] < 6:
        raise ValueError("conditions CSV needs at least channel..status columns")
    n = int(a[:, 0].max()) + 1
    out = {}
    for j, k in enumerate(COLUMNS):
        dt = float if 1 <= j <= 4 else np.int64
        v = np.full(n, -1 if 6 <= j <= 8 else 0, dt)      # missing: 0 when the column is absent (older CSVs)
        if j < a.shape[1]:
            v[a[:, 0].astype(np.int64)] = a[:, j].astype(dt)
        out[k] = v
    return out


def compare(a, b, keys=("pedestal", "pulsearea", "pulseheight", "timeoffset")):
    """Per-key summary of b - a over channels present in both (median, rms, max |diff|, n), and status changes."""
    out = {}
    for k in keys:
        ok = np.isfinite(a[k]) & np.isfinite(b[k])
        d = (b[k] - a[k])[ok]
        out[k] = dict(n=int(ok.sum()), median=float(np.median(d)) if len(d) else np.nan,
                      rms=float(np.sqrt(np.mean(d * d))) if len(d) else np.nan,
                      max_abs=float(np.max(np.abs(d))) if len(d) else np.nan)
    out["status_changed"] = int(np.sum(a["status"] != b["status"]))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tables", nargs="+", help="dbTool print-content / pass1 text files (TABLE blocks)")
    parser.add_argument("--nchan", type=int, required=True, help="channels of the geometry (4 x bars)")
    parser.add_argument("--template", default=None, help="conditions CSV giving roc/feb/febch of the same geometry")
    parser.add_argument("--ordinal", default=None,
                        help="Offline CRVOrdinal map (CRVConditions/data/extracted_v04.txt) for roc/feb/febch")
    parser.add_argument("--out", required=True, help="output conditions CSV (CRV-group constants: keep private)")
    parser.add_argument("--label", default="", help="header comment, e.g. the conditions ids")
    args = parser.parse_args(argv)
    tables = {}
    for path in args.tables:
        for name, arr in parse_tables(open(path).read()).items():
            if name in tables:
                raise ValueError(f"table {name} given twice")
            tables[name] = arr
    ordinal = parse_ordinal(open(args.ordinal).read()) if args.ordinal else None
    cond = build(tables, args.nchan, args.template, ordinal=ordinal)
    write_csv(args.out, cond, args.label)
    miss = cond["missing"]
    print(f"wrote {args.out}: {args.nchan} channels; tables {sorted(tables)}; no CRVSiPM {int((miss & 1).sum())}, "
          f"no CRVTime {int(((miss & 2) > 0).sum())}, "
          + (f"not in the channel map {int(((miss & 4) > 0).sum())}, " if ordinal is not None else "")
          + f"status != 0 {int((cond['status'] != 0).sum())}")


if __name__ == "__main__":
    main()
