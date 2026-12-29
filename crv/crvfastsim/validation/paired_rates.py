"""Paired event-level cluster/digi/pulse rates on complete, matching CRV dump event populations.

REF and CAND are dump files or glob patterns (several files of one arm are concatenated; the event keys must stay
unique). --gen-muon TABLES restricts both arms to the events whose CRY record (the ``dump/gen`` tree of the CrvStep
tables) holds at least one muon, and reports the excluded muon-less events apart (``metrics_gen_no_muon``). A
filtered reference (the PrimaryFilter CRV term) keeps a muon-less event only when its non-muon shower reached the
CRV, while tier 1b samples that shower with the unconditional reach probability, so the fast arm under-produces such
events; the muon events carry no such bias.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from hepsimbench.match import as_void
from hepsimbench.paired import paired_ratio as _paired
import uproot

from .pilot import digest, tree_inventory


def event_keys(a):
    return np.stack([a[k].astype(np.int64) for k in ('run', 'subrun', 'event')], axis=1)


def records(keys):
    return as_void(keys)


def paired_ratio(a, b):
    """Delta-method paired ratio SE from independent event units, including zero-activity events
    (hepsimbench.paired.paired_ratio, every event its own unit)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('paired arrays must be finite, same-sized one-dimensional arrays with at least two events')
    q = _paired(a, b)
    n, total_a, total_b = q['units'], q['ref'], q['cand']
    result = dict(events=n, total_ref=total_a, total_cand=total_b, mean_ref=total_a / n,
                  mean_cand=total_b / n, difference=q['difference'], difference_se=q['difference_se'])
    if total_a <= 0:
        return dict(**result, relative_difference=None, relative_se=None, status='undefined_zero_reference')
    return dict(**result, relative_difference=q['ratio'] - 1, relative_se=q['ratio_se'], status='descriptive')


MUON_PDG = 13


def expand(spec):
    """Sorted files of a path or glob pattern (an existing path is kept as is, even with glob characters)."""
    files = [spec] if Path(spec).exists() or not any(c in spec for c in '*?[') else sorted(glob.glob(spec))
    if not files:
        raise FileNotFoundError(spec)
    return files


def gen_muon_events(specs):
    """(event keys, has-muon flags) of every event in the dump/gen trees of the CrvStep tables (paths or globs), sorted
    by key. An event has a muon when any of its CRY primaries has |pdg| == 13 (pdg read as float64 or int)."""
    keys, mu = [], []
    for spec in specs:
        for path in expand(spec):
            with uproot.open(path) as f:
                g = f['dump/gen'].arrays(['run', 'subrun', 'event', 'pdg'], library='np')
            keys.append(event_keys(g))
            mu.append(np.abs(np.asarray(g['pdg'], np.float64)) == MUON_PDG)
    k = np.concatenate(keys) if keys else np.zeros((0, 3), np.int64)
    m = np.concatenate(mu) if mu else np.zeros(0, bool)
    u, inv = np.unique(records(k), return_inverse=True)
    has = np.zeros(len(u), bool)
    np.logical_or.at(has, inv.ravel(), m)
    return u, has


def gen_muon_mask(keys, gen):
    """Mask over the dump event keys: True where the event's CRY record has a muon. Every event must be in gen."""
    u, has = gen
    r = records(keys)
    pos = np.searchsorted(u, r)
    if np.any(pos >= len(u)) or not np.array_equal(u[np.minimum(pos, len(u) - 1)], r):
        raise ValueError('dump event missing from the --gen-muon tables')
    return has[pos]


def read_many(spec):
    """read() of one file, or of the files of a glob concatenated and re-sorted; the event inventory is then
    {files: [per-file inventories], rows, unique_events}."""
    parts = [read(p) for p in expand(spec)]
    if len(parts) == 1:
        return parts[0]
    keys = np.concatenate([p[0] for p in parts])
    if len(np.unique(records(keys))) != len(keys):
        raise ValueError(f'duplicate events across the files of {spec}')
    order = np.lexsort(keys.T[::-1])
    names = set().union(*(p[1].keys() for p in parts))
    values = {k: np.concatenate([p[1].get(k, np.zeros(len(p[0]))) for p in parts])[order] for k in names}
    meta = dict(files=[p[2] for p in parts], rows=int(sum(p[2]['rows'] for p in parts)),
                unique_events=int(len(keys)))
    return keys[order], values, meta


def read(path):
    evmeta = tree_inventory(path, 'crvdump/events')
    if evmeta['rows'] != evmeta['unique_events']:
        raise ValueError(f'duplicate event rows: {path}')
    with uproot.open(path) as f:
        ev = f['crvdump/events'].arrays(['run', 'subrun', 'event', 'ndigi', 'npulse', 'ncluster'], library='np')
        keys = event_keys(ev)
        order = np.lexsort(keys.T[::-1])
        keys = keys[order]
        values = {k: np.asarray(ev[k][order], float) for k in ('ndigi', 'npulse', 'ncluster')}
        cl = f['crvdump/clusters'].arrays(['run', 'subrun', 'event', 'sectortype'], library='np')
        u, inv = np.unique(records(keys), return_inverse=True)
        pos = np.searchsorted(u, records(event_keys(cl)))
        if np.any(pos >= len(u)) or not np.array_equal(u[pos], records(event_keys(cl))):
            raise ValueError('cluster event not in event census')
        rows = np.argsort(inv)[pos]
        counts = np.bincount(rows, minlength=len(keys))
        if not np.array_equal(counts, values['ncluster']):
            raise ValueError('cluster rows disagree with per-event cluster census')
        for sector in np.unique(cl['sectortype']):
            values[f'clusters_sector_{sector}'] = np.bincount(rows[cl['sectortype'] == sector], minlength=len(keys))
    return keys, values, evmeta


def _metrics(vr, vc, n, mask=None):
    zero = np.zeros(n)
    sel = (lambda x: x) if mask is None else (lambda x: np.asarray(x)[mask])
    return {k: paired_ratio(sel(vr.get(k, zero)), sel(vc.get(k, zero))) for k in sorted(vr.keys() | vc.keys())}


def run(ref, cand, out, gen_muon=None):
    if Path(out).exists():
        raise FileExistsError(out)
    kr, vr, ir = read_many(ref)
    kc, vc, ic = read_many(cand)
    if not np.array_equal(kr, kc):
        raise ValueError('paired analysis requires identical persisted event populations, including empty events')
    extra = {}
    if gen_muon:
        mu = gen_muon_mask(kr, gen_muon_events(gen_muon))
        if mu.sum() < 2:
            raise ValueError('--gen-muon keeps fewer than two events')
        metrics = _metrics(vr, vc, len(kr), mu)
        extra = dict(selection=dict(gen_muon=list(gen_muon), events=int(len(kr)), events_gen_muon=int(mu.sum()),
                                    events_gen_no_muon=int((~mu).sum())))
        if (~mu).sum() >= 2:
            extra['metrics_gen_no_muon'] = _metrics(vr, vc, len(kr), ~mu)
    else:
        metrics = _metrics(vr, vc, len(kr))
    single = len(expand(ref)) == 1 and len(expand(cand)) == 1
    result = dict(ref=ref, cand=cand,
                  ref_sha256=digest(expand(ref)[0]) if single else [digest(p) for p in expand(ref)],
                  cand_sha256=digest(expand(cand)[0]) if single else [digest(p) for p in expand(cand)],
                  ref_events=ir, cand_events=ic, metrics=metrics, **extra,
                  uncertainty='Event-paired delta-method SE; assumes independent generated events; conditional on fixed library and conditions. Not finite-library/model uncertainty or a significance-calibrated acceptance test.')
    Path(out).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(metrics, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ref', help='reference dump file or glob')
    p.add_argument('cand', help='candidate dump file or glob')
    p.add_argument('--out', required=True)
    p.add_argument('--gen-muon', nargs='+', default=None, metavar='TABLES',
                   help='CrvStep tables (files or globs) with the dump/gen tree: keep the events with a CRY muon')
    a = p.parse_args()
    run(a.ref, a.cand, a.out, gen_muon=a.gen_muon)


if __name__ == '__main__':
    main()
