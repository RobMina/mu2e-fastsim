"""paired_rates --gen-muon: both arms restricted to the events whose CRY record holds a muon, the muon-less events
reported apart; several dump files per arm (globs). The gen pdg column is written as float32, float64 and int32."""
import json

import numpy as np
import pytest
import uproot

from crvfastsim.validation.paired_rates import gen_muon_events, gen_muon_mask, run

pytestmark = pytest.mark.slow   # campaign and validation tooling, as test_valhist_paired_rates.py: runs with --runslow


def dump(path, order, clusters):
    keys = np.asarray(order, np.int32)
    counts = np.array([clusters.count(int(k)) for k in keys], dtype=np.int32)
    c = np.array(clusters, np.int32)
    with uproot.recreate(path) as f:
        for name, ids, cols in [('events', keys, dict(ndigi=counts * 4, npulse=counts * 5, ncluster=counts)),
                                ('clusters', c, dict(sectortype=np.ones(len(c), np.int32)))]:
            f.mktree('crvdump/' + name, {k: 'int32' for k in ['run', 'subrun', 'event', *cols]})
            if len(ids) == 0:
                continue    # an empty tree (a file without clusters)
            f['crvdump/' + name].extend(dict(run=np.full(len(ids), 1400, np.int32), subrun=np.ones(len(ids), np.int32),
                                             event=ids, **cols))


def gen(path, rows, dtype):
    ev = np.array([e for e, _ in rows], np.int32)
    pdg = np.array([p for _, p in rows], dtype)
    with uproot.recreate(path) as f:
        f['dump/gen'] = {'run': np.full(len(ev), 1400, np.int32), 'subrun': np.ones(len(ev), np.int32),
                         'event': ev, 'pdg': pdg}


# events 1, 2, 4, 6 have a CRY muon (4: a gamma and a mu+); 3 and 5 have none (an electron; a neutron and a proton)
GEN = [(1, 13), (2, -13), (3, 11), (4, 22), (4, -13), (5, 2112), (5, 2212), (6, 13)]


@pytest.fixture(params=[np.float32, np.float64, np.int32], ids=['float32', 'float64', 'int32'])
def dt(request):
    return request.param


def test_gen_muon_mask(tmp_path, dt):
    gen(tmp_path / 'g.root', GEN, dt)
    keys = np.array([[1400, 1, e] for e in (1, 2, 3, 4, 5, 6)], np.int64)
    assert gen_muon_mask(keys, gen_muon_events([str(tmp_path / 'g.root')])).tolist() == [1, 1, 0, 1, 0, 1]


def test_selection_removes_the_muonless_deficit(tmp_path, dt):
    a, b, g, out = [tmp_path / n for n in ['a.root', 'b.root', 'g.root', 'out.json']]
    # the candidate loses the clusters of the muon-less events 3 and 5 only
    dump(a, [1, 2, 3, 4, 5, 6], [1, 2, 2, 3, 3, 4, 5, 6])
    dump(b, [1, 2, 3, 4, 5, 6], [1, 2, 2, 4, 6])
    gen(g, GEN, dt)
    run(str(a), str(b), str(out), gen_muon=[str(g)])
    r = json.loads(out.read_text())
    assert r['selection'] == {'gen_muon': [str(g)], 'events': 6, 'events_gen_muon': 4, 'events_gen_no_muon': 2}
    m = r['metrics']['ncluster']
    assert m['events'] == 4 and m['total_ref'] == m['total_cand'] == 5 and m['relative_difference'] == 0
    n = r['metrics_gen_no_muon']['ncluster']
    assert n['events'] == 2 and n['total_ref'] == 3 and n['total_cand'] == 0 and n['relative_difference'] == -1


def test_without_selection_unchanged(tmp_path):
    a, b, out = [tmp_path / n for n in ['a.root', 'b.root', 'out.json']]
    dump(a, [1, 2, 3, 4], [1, 2, 3])
    dump(b, [1, 2, 3, 4], [1, 2])
    run(str(a), str(b), str(out))
    r = json.loads(out.read_text())
    assert 'selection' not in r and 'metrics_gen_no_muon' not in r
    assert r['metrics']['ncluster']['total_ref'] == 3 and r['metrics']['ncluster']['total_cand'] == 2
    assert isinstance(r['ref_sha256'], str)


def test_event_missing_from_gen_rejected(tmp_path, dt):
    a, b, g = tmp_path / 'a.root', tmp_path / 'b.root', tmp_path / 'g.root'
    dump(a, [1, 2, 7], [1])
    dump(b, [1, 2, 7], [1])
    gen(g, GEN, dt)
    with pytest.raises(ValueError, match='missing from the --gen-muon tables'):
        run(str(a), str(b), str(tmp_path / 'out.json'), gen_muon=[str(g)])


def test_globs_concatenate_files_and_match_one_file(tmp_path, dt):
    one, many = tmp_path / 'one', tmp_path / 'many'
    one.mkdir(), many.mkdir()
    clusters_a, clusters_b = [1, 2, 2, 3, 4, 5, 6, 6], [1, 2, 4, 6]
    dump(one / 'a.root', [1, 2, 3, 4, 5, 6], clusters_a)
    dump(one / 'b.root', [1, 2, 3, 4, 5, 6], clusters_b)
    for part, evs in (('0', [4, 5, 6]), ('1', [1, 2, 3])):   # files out of key order
        dump(many / f'a.{part}.root', evs, [c for c in clusters_a if c in evs])
        dump(many / f'b.{part}.root', evs, [c for c in clusters_b if c in evs])
        gen(many / f'g.{part}.root', [r for r in GEN if r[0] in evs], dt)
    gen(one / 'g.root', GEN, dt)
    run(str(one / 'a.root'), str(one / 'b.root'), str(one / 'out.json'), gen_muon=[str(one / 'g.root')])
    run(str(many / 'a.*.root'), str(many / 'b.*.root'), str(many / 'out.json'), gen_muon=[str(many / 'g.*.root')])
    r1, r2 = (json.loads((d / 'out.json').read_text()) for d in (one, many))
    assert r1['metrics'] == r2['metrics'] and r1['metrics_gen_no_muon'] == r2['metrics_gen_no_muon']
    assert len(r2['ref_sha256']) == 2


def test_duplicate_events_across_files_rejected(tmp_path):
    for part in '01':
        dump(tmp_path / f'a.{part}.root', [1, 2], [1])
        dump(tmp_path / f'b.{part}.root', [1, 2], [1])
    with pytest.raises(ValueError, match='duplicate events'):
        run(str(tmp_path / 'a.*.root'), str(tmp_path / 'b.*.root'), str(tmp_path / 'out.json'))


def test_glob_file_without_clusters_is_zero_filled(tmp_path):
    dump(tmp_path / 'a.0.root', [1, 2], [1, 2])
    dump(tmp_path / 'b.0.root', [1, 2], [1, 2])
    dump(tmp_path / 'a.1.root', [3, 4], [])          # no clusters, so no clusters_sector_1 column in this file
    dump(tmp_path / 'b.1.root', [3, 4], [])
    run(str(tmp_path / 'a.*.root'), str(tmp_path / 'b.*.root'), str(tmp_path / 'out.json'))
    m = json.loads((tmp_path / 'out.json').read_text())['metrics']['clusters_sector_1']
    assert m['events'] == 4 and m['total_ref'] == m['total_cand'] == 2
