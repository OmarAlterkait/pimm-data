"""The doraemon production read as written: checked against the raw files.

- steps: edep-sim's every step, joined to step_deposit's volume, group,
  charge and in_window; steps in no volume get none; a group's steps carry
  its fragment's Geant4 track;
- hits: cells = centre + offset, charge x scale_factor, groups the volume's;
  a hit's labels are its group's;
- per-group label resolution equals the per-point one;
- fragment keypoints follow pysupera's rule;
- ``in_window_only``, ``volume=``, tasks of several edep-sim jobs, and the
  errors (missing step file, missing task file, mismatched files).
"""

import glob
import os
import shutil

import h5py
import numpy as np
import pytest

from pimm_data import JAXTPCDataset, production_files
from pimm_data import _resolve
from pimm_data._keypoints import KINDS
from pimm_data._shard_meta import clear_cache
from pimm_data.testing import production_task
from pimm_data.testing import (PRODUCTION_OUTSIDE, make_production_sample,
                               production_task)

N_EVENTS, N_TASKS, MERGE = 3, 2, 2


@pytest.fixture(scope='module', params=['wire', 'pixel'])
def sample(request, tmp_path_factory):
    clear_cache()
    ro = request.param
    data = make_production_sample(str(tmp_path_factory.mktemp(f'doraemon_{ro}')),
                                  ro, n_events=N_EVENTS, n_tasks=N_TASKS,
                                  merge=MERGE)
    return ro, data


def _ds(sample, **kw):
    ro, data = sample
    kw.setdefault('modalities', ('step', 'hits'))
    return JAXTPCDataset(data, ro, **kw)


def _raw(ds, i):
    """Event i's raw step entry and step_deposit entry (h5py groups)."""
    r = ds.step_deposit_reader
    fi, num = r.locate(i)
    sd = h5py.File(r.h5_files[fi], 'r')[f'entry_{num:06d}']
    eid, job, je = (int(sd.attrs[k]) for k in ('event_id', 'job_id', 'job_event'))
    path = [p for p in ds.step_reader.h5_files if f'j{job:06d}-{job:06d}' in p][0]
    st = h5py.File(path, 'r')[f'entry_{je:06d}']
    assert int(st.attrs['event_id']) == eid
    return eid, st, sd


def test_steps_join_step_deposit(sample):
    ds = _ds(sample, modalities=('step',), labels='all', in_window_only=False,
             step_truth=True)
    assert len(ds) == N_EVENTS * N_TASKS
    merged = 0
    for i in range(len(ds)):
        x = ds.get_data(i)
        s = x['step']
        eid, st, sd = _raw(ds, i)
        np.testing.assert_array_equal(s['coord'], st['positions'][()])
        # truth through mctruth steps/step_row: the step file has no track ids
        assert 'track_id' not in st and 'p' not in st
        tr = h5py.File(st.file.filename.replace('_step.h5', '_mctruth.h5'), 'r')[
            f'{st.name}/steps']
        row = tr['step_row'][()]
        np.testing.assert_array_equal(s['track_id'][row, 0], tr['track_id'][()])
        np.testing.assert_array_equal(s['p'][row, 0], tr['p'][()])
        assert s['_roles']['track_id'] == ('label', 'track')
        base = 0
        seen = np.zeros(len(s['coord']), bool)
        for v in sorted(int(k.split('_')[1]) for k in sd if k.startswith('volume_')):
            g = sd[f'volume_{v}']
            rows = np.cumsum(g['step_index'][()].astype(np.int64))
            n_groups = int(g.attrs['n_groups'])
            np.testing.assert_array_equal(s['volume_id'][rows, 0], v)
            np.testing.assert_array_equal(s['group'][rows],
                                          base + g['group'][()].astype(np.int64) - 1)
            # groups numbered by first row (step-file order = position order)
            if len(rows):
                _, first = np.unique(g['group'][()], return_index=True)
                assert np.all(np.diff(first) > 0)
            np.testing.assert_allclose(s['charge'][rows, 0], g['charge'][()])
            np.testing.assert_array_equal(s['in_window'][rows, 0],
                                          g['in_window'][()] != 0)
            base += n_groups
            seen[rows] = True
        assert (~seen).sum() == sum(PRODUCTION_OUTSIDE)
        assert (s['volume_id'][~seen] == -1).all() and (s['group'][~seen] == -1).all()
        assert np.isnan(s['charge'][~seen]).all()
        assert (s['instance_particle'][~seen] == -1).all()
        assert len(x['group']['volume']) == base
        # the step file is in position order (the order edep-sim writes)
        from pimm_data.testing import _position_order
        o = _position_order(s['coord'], st['t'][()], st['de'][()])
        np.testing.assert_array_equal(o, np.arange(len(o)))
        # a group's steps carry one track: the fragment's own, or one it merged
        ok = s['group'] >= 0
        fr = x['group']['fragment'][s['group'][ok]]
        own = fr >= 0
        same = x['particle']['track_id'][fr[own]] == s['track_id'][ok, 0][own]
        merged += int((~same).sum())
        for gg in np.unique(s['group'][ok]):
            assert len(np.unique(s['track_id'][s['group'] == gg])) == 1
        # qs: each group's steps share its charge
        q = np.bincount(s['group'][ok], weights=s['qs'][ok, 0])
        np.testing.assert_allclose(q[q > 0], 1.0, rtol=1e-5)
    assert merged > 0                 # some groups carry a track the fragment merged


def test_hits_decode_and_labels(sample):
    ro = sample[0]
    ds = _ds(sample, modalities=('hits',), labels='all')
    assert ds.corr_reader is not None
    coords = ('py', 'pz', 'time') if ro == 'pixel' else ('wire', 'time')
    for i in range(len(ds)):
        x = ds.get_data(i)
        h = x['hits']
        fi, num = ds.hits_reader.locate(i)
        ev = h5py.File(ds.hits_reader.h5_files[fi], 'r')[f'entry_{num:06d}']
        cf, cnum = ds.corr_reader.locate(i)
        corr = h5py.File(ds.corr_reader.h5_files[cf], 'r')[f'entry_{cnum:06d}']
        base, b = {}, 0
        for v in sorted(int(k.split('_')[1]) for k in ev):
            base[v] = b
            b += int((x['group']['volume'] == v).sum())
        cells, groups, charge = [], [], []
        for plane in h['planes']:
            v, pk = int(plane.split('_')[1]), plane.split('_', 2)[2]
            g = ev[f'volume_{v}/{pk}']
            n = g['group_sizes'][()].astype(np.int64)
            cells.append(np.stack([np.repeat(g[f'group_center_{c}'][()], n)
                                   + g[f'offset_{c}'][()] for c in coords], 1))
            assert 'group_ids' not in g
            groups.append(np.repeat(corr[f'volume_{v}/{pk}/group'][()].astype(np.int64) - 1, n)
                          + base[v])
            charge.append(g['charge'][()] * g['charge'].attrs['scale_factor'])
        np.testing.assert_array_equal(h['coord'], np.concatenate(cells))
        np.testing.assert_array_equal(h['group'], np.concatenate(groups))
        np.testing.assert_allclose(h['energy'][:, 0], np.concatenate(charge),
                                   rtol=1e-6)
        # a hit's labels are its group's
        frag = x['group']['fragment'][h['group']]
        le = x['particle']['is_le'][np.maximum(frag, 0)] == 1
        np.testing.assert_array_equal(h['instance_fragment'][:, 0],
                                      np.where((frag < 0) | le, -1, frag))


def test_resolve_by_group_equals_per_point(sample):
    keys = ('segment_motif', 'segment_pid', 'instance_fragment',
            'instance_particle', 'instance_interaction', 'momentum',
            'vertex', 'segment_pdg', 'is_primary')
    ds = _ds(sample, labels=keys)
    for i in range(2):
        x = ds.get_data(i)
        for on in ('step', 'hits'):
            got = {k: x[on].pop(k) for k in keys}
            _resolve.resolve(x, on, keys)
            for k in keys:
                np.testing.assert_array_equal(got[k], x[on][k], err_msg=f'{on} {k}')


def test_fragment_keypoints_follow_pysupera(sample):
    """Fixture rows: fragments 0..5 (2 and 5 LE); instance 0 has non-LE
    fragments 0, 3, 4 (head 0 holds the instance's point), instance 1 has 1
    and the LE 5 (head 1 holds its own)."""
    for stuff, want in ((True, [1, 3, 4]), (False, [1, 2, 3, 4, 5])):
        ds = _ds(sample, modalities=('step',), labels='all',
                 keypoints=('all', 'fragment'), le_is_stuff=stuff,
                 in_window_only=False)
        for i in range(len(ds)):
            x = ds.get_data(i)
            s, p = x['step'], x['particle']
            kind = s['keypoint_kind'][:, 0]
            for which in ('first', 'last'):
                m = kind == KINDS.index(f'fragment_{which}')
                fr = s['keypoint_fragment'][m, 0]
                fin = np.isfinite(p[f'{which}_pos'][:, 0])
                assert sorted(fr.tolist()) == [r for r in want if fin[r]]
                np.testing.assert_allclose(s['keypoint'][m],
                                           p[f'{which}_pos'][fr, :3])
                np.testing.assert_array_equal(s['keypoint_particle'][m, 0],
                                              p['fragment_instance'][fr])
                # a fragment's first / last point is one of its own steps
                for k, r in zip(np.flatnonzero(m), fr):
                    mine = s['coord'][s['instance_fragment'][:, 0] == r] if stuff \
                        else s['coord'][x['group']['fragment'][
                            np.maximum(s['group'], 0)] == r]
                    assert np.abs(mine - s['keypoint'][k]).sum(1).min() < 1e-3
            assert (s['keypoint_fragment'][kind < 3] == -1).all()


def test_in_window_only_and_volume(sample):
    full = _ds(sample, modalities=('step',), labels='all', in_window_only=False)
    inw = _ds(sample, modalities=('step',), labels='all')   # the default
    v1 = _ds(sample, modalities=('step', 'hits'), labels='all', volume=1,
             in_window_only=False)
    for i in range(2):
        a, b, c = full.get_data(i), inw.get_data(i), v1.get_data(i)
        keep = a['step']['in_window'][:, 0] == 1
        assert 0 < keep.sum() < len(keep)
        np.testing.assert_array_equal(b['step']['coord'], a['step']['coord'][keep])
        np.testing.assert_array_equal(b['step']['instance_particle'],
                                      a['step']['instance_particle'][keep])
        m = a['step']['volume_id'][:, 0] == 1
        np.testing.assert_array_equal(c['step']['coord'], a['step']['coord'][m])
        np.testing.assert_array_equal(c['step']['instance_fragment'],
                                      a['step']['instance_fragment'][m])
        assert set(c['group']['volume'].tolist()) == {1}
        assert all(p.startswith('volume_1_') for p in c['hits']['planes'])
        assert (c['step']['group'] < len(c['group']['volume'])).all()


def test_hits_reach_groups_only_through_corr(sample):
    # without labels the files read link nothing: hits carry their plane's
    # block only, and the corr file is not opened
    ds = _ds(sample, modalities=('step', 'hits'), in_window_only=False)
    assert ds.corr_reader is None
    for i in range(len(ds)):
        x = ds.get_data(i)
        assert 'particle' not in x and 'fragment' not in x['group']
        assert 'group' not in x['hits'] and 'plane_group' in x['hits']
    # with labels, corr gives each hit its group, one with steps
    ds = _ds(sample, modalities=('step', 'hits'), in_window_only=False, labels='all')
    for i in range(len(ds)):
        x = ds.get_data(i)
        g = x['hits']['group']
        assert (g >= 0).all() and g.max() < len(x['group']['volume'])
        assert np.isin(g, x['step']['group']).all()


def test_sensor(sample):
    ro, data = sample
    ds = _ds(sample, modalities=('sensor',))
    x = ds.get_data(0)['sensor']
    assert x['coord'].shape[1] == (3 if ro == 'pixel' else 2)
    planes = x['planes']
    assert planes == sorted(planes) and len(planes) == (2 if ro == 'pixel' else 6)
    if ro == 'wire':
        assert set(x['shape']) == set(planes)
        assert (x['coord'][:, 0] < np.array([x['shape'][p][0] for p in planes])[
            x['plane_id'][:, 0]]).all()
        assert (x['energy'] < 0).any()          # bipolar induction, pedestal off
        ped = x['pedestal']
        for p in planes:
            v, pk = p.split('_')[1], p.split('_', 2)[2]
            fi, num = ds.sensor_reader.locate(0)
            with h5py.File(ds.sensor_reader.h5_files[fi], 'r') as f:
                g = f[f'entry_{num:06d}/volume_{v}/{pk}']
                np.testing.assert_array_equal(
                    x['raw'][p]['value'],
                    g['values'][()].astype(np.float32) - g.attrs['pedestal'])
                assert ped[p] == g.attrs['pedestal']


def test_tasks_jobs_and_errors(sample, tmp_path):
    ro, data = sample
    ds = _ds(sample, modalities=('step', 'sensor', 'hits'), labels='all')
    names = [os.path.basename(r.h5_files[0]) for n, r in ds._readers_named()
             if n != 'step']
    assert all(production_task(0, MERGE) in n for n in names), names
    assert len(ds.step_reader.h5_files) == MERGE * N_TASKS   # one per job
    ids = [ds.step_deposit_reader.event_id_of(i) for i in range(len(ds))]
    assert ids == [ds.label_reader.event_id_of(i) for i in range(len(ds))]
    assert len(set(ids)) == len(ids)
    # one task: its jobs' step files only
    t1 = production_task(1, MERGE)
    one = production_files(data, ro, tasks=t1)
    assert [os.path.basename(p) for p in one['step']] == [
        'edepsim_j000002-000002_step.h5', 'edepsim_j000003-000003_step.h5']
    assert len(JAXTPCDataset(data, ro, tasks=[t1], modalities=('step',))) == N_EVENTS
    with pytest.raises(ValueError, match='no .*files'):
        JAXTPCDataset(data, ro, tasks='j999999-*', modalities=('hits',))


def _copy(data, tmp_path):
    copy = str(tmp_path / 'data')
    shutil.copytree(data, copy)
    clear_cache()
    return copy


def test_missing_files_are_refused(sample, tmp_path):
    ro, data = sample
    # a job's step file missing: refused, not misread
    copy = _copy(data, tmp_path / 'a')
    os.remove(production_files(copy, ro)['step'][1])
    with pytest.raises(ValueError, match='no edep-sim step file'):
        JAXTPCDataset(copy, ro, modalities=('step',))
    # a task's label file missing: refused, or read without that task
    copy = _copy(data, tmp_path / 'b')
    os.remove(production_files(copy, ro)['label'][1])
    with pytest.raises(ValueError, match='shard mismatch'):
        JAXTPCDataset(copy, ro, labels='all')
    part = JAXTPCDataset(copy, ro, labels='all', allow_partial=True)
    assert len(part) == N_EVENTS


def test_label_from_another_event_is_refused(sample, tmp_path):
    ro, data = sample
    copy = _copy(data, tmp_path)
    lab = glob.glob(os.path.join(copy, f'supera_{ro}', '*', '*', '*.h5'))[0]
    with h5py.File(lab, 'r+') as f:
        g = f['entry_000000/volume_0']
        a = g['fragment_id'][()]
        del g['fragment_id']
        g.create_dataset('fragment_id', data=a[:-1])
    ds = JAXTPCDataset(copy, ro, modalities=('step',), labels='all')
    with pytest.raises(ValueError, match='not the same event'):
        for i in range(len(ds)):
            ds.get_data(i)


def _thin_sensor(data, ro, tmp_path):
    """A copy whose sensor lacks every third cell: hits off the sensor."""
    copy = _copy(data, tmp_path)
    coords = ('py', 'pz', 'time') if ro == 'pixel' else ('wire', 'time')
    for path in production_files(copy, ro)['sensor']:
        with h5py.File(path, 'r+') as f:
            planes = [f'{e}/{v}/{pk}' for e in f if e.startswith('entry_')
                      for v in f[e] for pk in f[e][v]]
            for name in planes:
                g = f[name]
                if not len(g['values']):
                    continue
                keep = np.arange(len(g['values'])) % 3 != 1
                g.attrs['n_pixels'] = int(keep.sum())
                for c in coords:
                    a = (np.cumsum(g[f'delta_{c}'][()].astype(np.int64))
                         + int(g.attrs[f'{c}_start']))[keep]
                    g.attrs[f'{c}_start'] = int(a[0])
                    del g[f'delta_{c}']
                    g[f'delta_{c}'] = np.diff(a, prepend=a[0]).astype(np.int16)
                val = g['values'][()][keep]
                del g['values']
                g['values'] = val
    return copy


def _cells(part):
    """(plane_id, *coord) per row."""
    return [tuple(r) for r in np.concatenate(
        [part['plane_id'], part['coord'].astype(np.int64)], 1).tolist()]


def test_hits_on_sensor_only(sample, tmp_path):
    ro, data = sample
    copy = _thin_sensor(data, ro, tmp_path)
    full = JAXTPCDataset(copy, ro, modalities=('hits', 'sensor'), labels='all')
    on = JAXTPCDataset(copy, ro, modalities=('hits',), labels='all',
                       hits_on_sensor_only=True)
    dropped = 0
    for i in range(len(full)):
        a, b = full.get_data(i), on.get_data(i)
        assert a['hits']['planes'] == a['sensor']['planes']
        sensor = set(_cells(a['sensor']))
        keep = np.array([c in sensor for c in _cells(a['hits'])])
        dropped += int((~keep).sum())
        for k in ('coord', 'energy', 'group', 'instance_particle',
                  'segment_motif'):
            np.testing.assert_array_equal(b['hits'][k], a['hits'][k][keep])
        np.testing.assert_array_equal(b['group']['fragment'],
                                      a['group']['fragment'])
    assert dropped > 0
    with pytest.raises(ValueError, match='hits_on_sensor_only'):
        JAXTPCDataset(copy, ro, modalities=('sensor',), hits_on_sensor_only=True)


def test_empty_sensor_group_is_refused(sample, tmp_path):
    """A sensor plane is always written with its datasets and attrs (zero-
    length when it has no cell): a group missing them is not read."""
    ro, data = sample
    copy = _copy(data, tmp_path)
    path = production_files(copy, ro)['sensor'][0]
    with h5py.File(path, 'r+') as f:
        g = f['entry_000000/volume_1'][sorted(f['entry_000000/volume_1'])[0]]
        for k in list(g):
            del g[k]
    with pytest.raises(KeyError):
        JAXTPCDataset(copy, ro, modalities=('sensor',)).get_data(0)


def test_volume_with_nothing(sample):
    """The fixture's last event of each task has nothing in volume 0, as
    production writes it: every option reads it, ``volume=0`` gives an
    empty sample with no group."""
    ro, data = sample
    e = N_EVENTS - 1
    for kw in (dict(), dict(volume=0), dict(volume=1),
               dict(in_window_only=False)):
        ds = JAXTPCDataset(data, ro, modalities=('step', 'hits', 'sensor'),
                           labels='all', sensor_group=True,
                           hits_on_sensor_only=True, tasks=production_task(0, MERGE),
                           **kw)
        x = ds.get_data(e)
        assert not (x['group']['volume'] == 0).any()
        if kw.get('volume') == 0:
            assert len(x['group']['volume']) == 0
            for part in ('step', 'hits', 'sensor'):
                assert len(x[part]['coord']) == 0
    # the group table does not depend on which modalities are read
    full = JAXTPCDataset(data, ro, modalities=('step', 'hits'))
    for mods in (('hits',), ('sensor',)):
        ds = JAXTPCDataset(data, ro, modalities=mods,
                           sensor_group='sensor' in mods)
        for i in range(len(ds)):
            np.testing.assert_array_equal(ds.get_data(i)['group']['volume'],
                                          full.get_data(i)['group']['volume'])


def _top_hit(h):
    """cell -> (|charge|, group) of its largest-|charge| hit."""
    best = {}
    for c, q, g in zip(_cells(h), np.abs(h['energy'][:, 0]), h['group']):
        if c not in best or q > best[c][0]:
            best[c] = (q, g)
    return best


def test_sensor_group(sample, tmp_path):
    ro, data = sample
    copy = _thin_sensor(data, ro, tmp_path)
    ds = JAXTPCDataset(copy, ro, modalities=('hits', 'sensor'), labels='all',
                       sensor_group=True)
    alone = JAXTPCDataset(copy, ro, modalities=('sensor',), labels='all',
                          sensor_group=True)
    n_none = 0
    for i in range(len(ds)):
        x = ds.get_data(i)
        h, s = x['hits'], x['sensor']
        assert s['_roles']['group'] == ('ref', 'group')
        best = _top_hit(h)
        want = np.array([best[c][1] if c in best else -1 for c in _cells(s)])
        np.testing.assert_array_equal(s['group'], want)
        n_none += int((want == -1).sum())
        # a cell's labels are its group's, as for hits
        got = {k: s.pop(k) for k in ('instance_particle', 'segment_motif')}
        _resolve.resolve(x, 'sensor', tuple(got))
        for k, v in got.items():
            np.testing.assert_array_equal(v, s[k], err_msg=k)
        y = alone.get_data(i)
        assert 'hits' not in y
        np.testing.assert_array_equal(y['sensor']['group'], s['group'])
        np.testing.assert_array_equal(y['sensor']['segment_motif'],
                                      s['segment_motif'])
    assert n_none > 0                   # the fixture's extra cells have no hit
    with pytest.raises(ValueError, match='sensor_group'):
        JAXTPCDataset(copy, ro, modalities=('hits',), sensor_group=True)


def test_wire_without_digitization(tmp_path):
    """Undigitized wire: float values, no pedestal; read as they are, and
    equal to the digitized file's pedestal-subtracted values."""
    from pimm_data.testing import make_production_sample
    a = make_production_sample(str(tmp_path / 'd'), 'wire', n_events=2, n_tasks=1)
    b = make_production_sample(str(tmp_path / 'u'), 'wire', n_events=2, n_tasks=1,
                               digitized=False)
    da = JAXTPCDataset(a, 'wire', modalities=('sensor',))
    db = JAXTPCDataset(b, 'wire', modalities=('sensor',))
    for i in range(len(da)):
        x, y = da.get_data(i)['sensor'], db.get_data(i)['sensor']
        np.testing.assert_array_equal(x['coord'], y['coord'])
        np.testing.assert_array_equal(x['energy'], y['energy'])
        assert y['pedestal'] == {}


def _drop_entry(f, k):
    """Remove entry k and its /dprod/events row, renumbering nothing: what a
    file holds when JAXTPC skipped that event."""
    del f[f'entry_{k:06d}']
    ev = f['dprod/events']
    for c in ('event_id', 'job_id', 'job_event'):
        a = np.delete(ev[c][()], k)
        del ev[c]
        ev[c] = a


def test_entry_gap(sample, tmp_path):
    """A skipped event leaves a gap in the entry numbers: the others are
    read with their own ids, the skipped one is absent."""
    ro, data = sample
    copy = _copy(data, tmp_path)
    pf = production_files(copy, ro)
    task0 = production_task(0, MERGE)
    for m in ('sensor', 'hits', 'step_deposit', 'corr', 'label'):
        for path in pf[m]:
            if task0 in path:
                with h5py.File(path, 'r+') as f:
                    _drop_entry(f, 1)
    ref = JAXTPCDataset(data, ro, modalities=('step', 'hits', 'sensor'),
                        labels='all', tasks=task0)
    ds = JAXTPCDataset(copy, ro, modalities=('step', 'hits', 'sensor'),
                       labels='all', tasks=task0)
    assert len(ds) == len(ref) - 1
    for i, j in zip(range(len(ds)), [0] + list(range(2, len(ref)))):
        x, y = ds.get_data(i), ref.get_data(j)
        for part in ('step', 'hits', 'sensor'):
            np.testing.assert_array_equal(x[part]['coord'], y[part]['coord'])


@pytest.mark.parametrize('ro', ['wire', 'pixel'])
def test_two_entry_gaps(ro, tmp_path):
    """Two skipped events, the second next to last: entry_{n-1} exists and
    entry_{n} does not (n = rows), as in a file without gaps. The entries
    must still be read by their own numbers."""
    n_in, drop = 5, (1, 3)
    data = make_production_sample(str(tmp_path / 'ref'), ro, n_events=n_in,
                                  n_tasks=1, merge=MERGE)
    copy = _copy(data, tmp_path)
    task0 = production_task(0, MERGE)
    pf = production_files(copy, ro)
    for m in ('sensor', 'hits', 'step_deposit', 'corr', 'label'):
        for path in pf[m]:
            with h5py.File(path, 'r+') as f:
                for k in sorted(drop, reverse=True):
                    _drop_entry(f, k)
    mods = ('step', 'hits', 'sensor')
    ref = JAXTPCDataset(data, ro, modalities=mods, labels='all', tasks=task0)
    ds = JAXTPCDataset(copy, ro, modalities=mods, labels='all', tasks=task0)
    assert len(ref) == n_in
    kept = [j for j in range(n_in) if j not in drop]
    assert len(ds) == len(kept)
    for i, j in enumerate(kept):
        x, y = ds.get_data(i), ref.get_data(j)
        for part in mods:
            np.testing.assert_array_equal(x[part]['coord'], y[part]['coord'])


def test_dprod_events_must_be_in_entry_order(sample, tmp_path):
    ro, data = sample
    copy = _copy(data, tmp_path)
    with h5py.File(production_files(copy, ro)['hits'][0], 'r+') as f:
        f['dprod/events'].attrs['order'] = 'sorted'
    with pytest.raises(ValueError, match="order='file'"):
        JAXTPCDataset(copy, ro, modalities=('hits',))
