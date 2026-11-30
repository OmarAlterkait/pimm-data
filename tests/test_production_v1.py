"""Production v1 (edep-sim step + step_deposit + format-3 hits + pysupera's
label file) reads as the format-2 files it was made from
(:func:`pimm_data.testing.to_production`):

- steps join their volume, group, charge through step_deposit; steps in no
  volume get none; labels per step equal format 2's for the same deposit;
- hits decode to format 2's cells, groups and (to the stored unit) charges;
  labels are their group's;
- per-group label resolution equals the per-point one;
- fragment keypoints follow pysupera's rule (a head's point is its own only
  when its instance has no other non-LE fragment); old labl refuses them;
- ``in_window_only``, ``volume=``, the task-token pairing, and the errors.
"""

import os

import numpy as np
import pytest

from pimm_data import JAXTPCDataset, production_files
from pimm_data import _resolve
from pimm_data._keypoints import KINDS
from pimm_data._shard_meta import clear_cache
from pimm_data.testing import (PRODUCTION_OUTSIDE, PRODUCTION_THRESHOLD,
                               make_production_sample)

N_EVENTS, N_FILES = 3, 2
MERGE = 2       # edep-sim jobs per task, as dprod's merge (f3_10k: 5)


@pytest.fixture(scope='module', params=['wire', 'pixel'])
def sample(request, tmp_path_factory):
    clear_cache()
    ro = request.param
    data, src = make_production_sample(str(tmp_path_factory.mktemp(f'pv1_{ro}')),
                                       readout_type=ro, n_events=N_EVENTS,
                                       n_files=N_FILES, merge=MERGE)
    return ro, data, src


def _new(sample, **kw):
    ro, data, _ = sample
    kw.setdefault('modalities', ('step', 'hits'))
    return JAXTPCDataset(data_root=data, files=production_files(data, ro), **kw)


def _old(sample, **kw):
    ro, _, src = sample
    kw.setdefault('modalities', ('step', 'hits'))
    files = {m: os.path.join(src, m, '*.h5') for m in ('step', 'hits', 'labl')}
    return JAXTPCDataset(data_root=src, files=files, **kw)


def _step_rows(old_step, new_step):
    """New step row of every format-2 deposit: per volume, sorted by group
    (stable), after the steps in no volume."""
    vid = old_step['volume_id'][:, 0]
    out = np.empty(len(vid), np.int64)
    row = PRODUCTION_OUTSIDE[0]
    for v in np.unique(vid):
        idx = np.flatnonzero(vid == v)
        order = np.argsort(old_step['_g_local'][idx], kind='stable')
        out[idx[order]] = row + np.arange(len(idx))
        row += len(idx)
    return out


def test_steps_join_step_deposit(sample):
    new = _new(sample, modalities=('step',), labels='all')
    old = _old(sample, modalities=('step',), labels='all')
    assert len(new) == len(old) == N_EVENTS * N_FILES
    for i in range(len(new)):
        n, o = new.get_data(i)['step'], old.get_data(i)['step']
        assert len(n['coord']) == len(o['coord']) + sum(PRODUCTION_OUTSIDE)
        # group is event-wide in both; local order: by group within volume
        o['_g_local'] = o['group']
        r = _step_rows(o, n)
        np.testing.assert_allclose(n['coord'][r], o['coord'], atol=1e-3)
        np.testing.assert_array_equal(n['volume_id'][r], o['volume_id'])
        np.testing.assert_array_equal(n['group'][r], o['group'])
        np.testing.assert_allclose(n['charge'][r], o['charge'], rtol=1e-3)
        for k in _resolve.POINT_LABELS:
            np.testing.assert_array_equal(n[k][r], o[k], err_msg=k)
        out = np.setdiff1d(np.arange(len(n['coord'])), r)
        assert (n['volume_id'][out] == -1).all() and (n['group'][out] == -1).all()
        assert np.isnan(n['charge'][out]).all()
        assert (n['instance_particle'][out] == -1).all()
        # one track per group, and it is the step's own
        g = n['group']
        for gg in np.unique(g[g >= 0])[:50]:
            assert len(np.unique(n['track_id'][g == gg])) == 1


def test_hits_decode_and_labels(sample):
    ro = sample[0]
    new = _new(sample, modalities=('hits',), labels='all')
    old = _old(sample, modalities=('hits',))
    scale = PRODUCTION_THRESHOLD / 16
    for i in range(len(new)):
        n, o = new.get_data(i)['hits'], old.get_data(i)['hits']
        np.testing.assert_array_equal(n['coord'], o['coord'])
        np.testing.assert_array_equal(n['group'], o['group'])
        np.testing.assert_array_equal(n['plane_id'], o['plane_id'])
        assert np.abs(n['energy'] - o['energy']).max() <= scale / 2 + 1e-3
        # a hit's labels are its group's
        x = new.get_data(i)
        frag = x['group']['fragment'][n['group']]
        exp = np.where(n['group'] >= 0, frag, -1)
        lab = x['particle']['is_le'][np.maximum(exp, 0)] == 1
        exp = np.where(lab, -1, exp)          # le_is_stuff
        np.testing.assert_array_equal(n['instance_fragment'][:, 0], exp)
    assert new.hits_reader.readout_type == ro


def test_resolve_by_group_equals_per_point(sample):
    keys = ('segment_motif', 'segment_pid', 'instance_fragment',
            'instance_particle', 'instance_interaction', 'momentum',
            'vertex', 'segment_pdg', 'is_primary')
    ds = _new(sample, modalities=('step', 'hits'), labels=keys)
    for i in range(2):
        x = ds.get_data(i)
        for on in ('step', 'hits'):
            got = {k: x[on].pop(k) for k in keys}
            _resolve.point_refs(x, on)
            _resolve.resolve(x, on, keys)
            for k in keys:
                np.testing.assert_array_equal(got[k], x[on][k], err_msg=f'{on} {k}')


def test_fragment_keypoints_follow_pysupera(sample):
    """Fixture rows: fragments 0..5 (5 an LE scatter, 2 an LE instance);
    instance 0 has non-LE fragments 0, 3, 4 (head 0 holds the instance's
    point), instance 1 has 1 and the LE 5 (head 1 holds its own)."""
    for stuff, want in ((True, [1, 3, 4]), (False, [1, 2, 3, 4, 5])):
        ds = _new(sample, modalities=('step',), keypoints='fragment',
                  le_is_stuff=stuff)
        x = ds.get_data(0)
        s, p = x['step'], x['particle']
        kind = s['keypoint_kind'][:, 0]
        for which in ('first', 'last'):
            m = kind == KINDS.index(f'fragment_{which}')
            fr = s['keypoint_fragment'][m, 0]
            fin = np.isfinite(p[f'{which}_pos'][:, 0])
            assert sorted(fr.tolist()) == [r for r in want if fin[r]]
            np.testing.assert_allclose(s['keypoint'][m], p[f'{which}_pos'][fr, :3])
            np.testing.assert_array_equal(s['keypoint_particle'][m, 0],
                                          p['fragment_instance'][fr])
        assert (s['keypoint_fragment'][kind < 3] == -1).all()


def test_old_labl_refuses_fragment_keypoints(sample):
    ds = _old(sample, modalities=('step',), keypoints='fragment')
    with pytest.raises(ValueError, match='instance rows only'):
        ds.get_data(0)


def test_in_window_only_and_volume(sample):
    full = _new(sample, modalities=('step',), labels='all')
    inw = _new(sample, modalities=('step',), labels='all', in_window_only=True)
    v1 = _new(sample, modalities=('step',), labels='all', volume=1)
    for i in range(2):
        a, b, c = full.get_data(i)['step'], inw.get_data(i)['step'], \
            v1.get_data(i)['step']
        keep = a['in_window'][:, 0] == 1
        assert 0 < keep.sum() < len(keep)
        np.testing.assert_array_equal(b['coord'], a['coord'][keep])
        np.testing.assert_array_equal(b['instance_particle'], a['instance_particle'][keep])
        m = a['volume_id'][:, 0] == 1
        np.testing.assert_array_equal(c['coord'], a['coord'][m])
        np.testing.assert_array_equal(c['instance_fragment'], a['instance_fragment'][m])


def test_hits_without_labels_reference_groups(sample):
    ds = _new(sample, modalities=('hits',))
    x = ds.get_data(0)
    g = x['hits']['group']
    assert (g >= 0).all() and len(x['group']['volume']) > g.max()


def test_pairing_and_errors(sample):
    ro, data, _ = sample
    f = production_files(data, ro)
    ds = JAXTPCDataset(data_root=data, files=f, modalities=('step', 'sensor', 'hits'),
                       labels='all')
    names = [os.path.basename(r.h5_files[0]) for n, r in ds._readers_named()
             if n != 'step']
    assert all('j000000-000001' in n for n in names), names
    assert len(ds.step_reader.h5_files) == MERGE * N_FILES   # one per job
    ids = [ds.step_deposit_reader.event_id_of(i) for i in range(len(ds))]
    assert ids == [ds.labl_reader.event_id_of(i) for i in range(len(ds))]
    # one task: its jobs' step files only
    one = production_files(data, ro, tasks='j000002-000003')
    assert [os.path.basename(p) for p in one['step']] == [
        'edepsim_j000002-000002_step.h5', 'edepsim_j000003-000003_step.h5']
    assert len(JAXTPCDataset(data_root=data, files=one,
                             modalities=('step',))) == N_EVENTS
    # a job's step file missing: refused, not misread
    g = dict(f, step=f['step'][1:])
    with pytest.raises(ValueError, match='no edep-sim step file'):
        JAXTPCDataset(data_root=data, files=g, modalities=('step',))
    g = dict(f)
    del g['step_deposit']
    with pytest.raises(ValueError, match='step_deposit'):
        JAXTPCDataset(data_root=data, files=g, modalities=('step',))
    with pytest.raises(ValueError, match='in_window_only'):
        JAXTPCDataset(data_root=data, files=f, modalities=('hits',),
                      in_window_only=True)
