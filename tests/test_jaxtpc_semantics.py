"""The group correspondence and the per-plane layout, on the synthetic sample."""

import glob

import h5py
import numpy as np

from pimm_data import JAXTPCDataset, production_files


def make_ds(root, modalities, **kw):
    return JAXTPCDataset(root, 'wire', modalities=modalities, **kw)


def _volume_of(d, on):
    if on == 'step':
        return d['step']['volume_id'].ravel()
    planes = np.array([int(p.split('_')[1]) for p in d[on]['planes']])
    return planes[d[on]['plane_id'].ravel()]


def test_group_refs_without_labels(jaxtpc_data_root):
    """step + hits alone: every step and hit entry references a group row of
    its own volume (or -1: a step in no volume), and qs splits each group's
    charge."""
    d = make_ds(jaxtpc_data_root, ('step', 'hits'), in_window_only=False).get_data(0)
    n_groups = len(d['group']['volume'])
    for on in ('step', 'hits'):
        ref = d[on]['group']
        assert ((ref >= -1) & (ref < n_groups)).all()
        own = ref >= 0
        assert (d['group']['volume'][ref[own]] == _volume_of(d, on)[own]).all()
    assert (d['hits']['group'] >= 0).all()
    ref, qs = d['step']['group'], d['step']['qs'][:, 0]
    assert ((ref < 0) == (d['step']['volume_id'].ravel() < 0)).all()
    assert np.isnan(qs[ref < 0]).all()
    tot = np.bincount(ref[ref >= 0], weights=qs[ref >= 0], minlength=n_groups)
    assert np.allclose(tot[np.unique(ref[ref >= 0])], 1.0, atol=1e-4)


def test_groups_are_the_files_group_ids(jaxtpc_data_root):
    """step.group = step_deposit's group runs over its step rows, hits.group =
    the 1-based group_ids - 1; both offset by the groups of the volumes
    before them."""
    ds = make_ds(jaxtpc_data_root, ('step', 'hits'), in_window_only=False)
    d = ds.get_data(0)
    sd_path = ds.step_deposit_reader.h5_files[0]
    with h5py.File(sd_path, 'r') as f:
        ev = f['entry_000000']
        vols = sorted(k for k in ev if k.startswith('volume_'))
        want = np.full(len(d['step']['coord']), -1)
        b = 0
        for v in vols:
            rows = np.cumsum(ev[v]['step_index'][()].astype(np.int64))
            runs = ev[v]['group_runs'][()].astype(np.int64)
            want[rows] = np.repeat(np.arange(len(runs)), runs) + b
            b += len(runs)
    np.testing.assert_array_equal(d['step']['group'], want)
    assert len(d['group']['volume']) == b
    with h5py.File(ds.hits_reader.h5_files[0], 'r') as f:
        ev = f['entry_000000']
        g = ev['volume_0/U']
        ids0 = np.repeat(g['group_ids'][()], g['group_sizes'][()]) - 1
    u0 = d['hits']['planes'].index('volume_0_U')
    np.testing.assert_array_equal(
        d['hits']['group'][d['hits']['plane_id'].ravel() == u0], ids0)
    hv = _volume_of(d, 'hits')
    assert (d['group']['volume'][d['hits']['group']] == hv).all()


def test_a_group_holds_one_track(jaxtpc_data_root):
    """JAXTPC groups one track's steps (true on the f3_10k campaign too);
    a fragment may merge several tracks, so the track need not be the
    fragment row's own."""
    d = make_ds(jaxtpc_data_root, ('step',), labels='all').get_data(0)
    g = d['step']['group']
    ok = g >= 0
    tr = d['step']['track_id'].ravel()[ok]
    lo = np.full(g.max() + 1, np.iinfo(np.int64).max)
    hi = np.full(g.max() + 1, np.iinfo(np.int64).min)
    np.minimum.at(lo, g[ok], tr)
    np.maximum.at(hi, g[ok], tr)
    seen = hi > np.iinfo(np.int64).min
    np.testing.assert_array_equal(lo[seen], hi[seen])
    frag = d['group']['fragment'][g[ok]]
    own = frag >= 0
    assert own.any()
    np.testing.assert_array_equal(
        d['step']['instance_fragment'].ravel()[ok][own] >= 0,
        d['step']['segment_motif'].ravel()[ok][own] != 4)


def test_labels_do_not_change_the_group(jaxtpc_data_root):
    a = make_ds(jaxtpc_data_root, ('step', 'hits')).get_data(0)
    b = make_ds(jaxtpc_data_root, ('step', 'hits'),
                labels='segment_motif').get_data(0)
    for on in ('step', 'hits'):
        np.testing.assert_array_equal(a[on]['group'], b[on]['group'])
    np.testing.assert_array_equal(a['group']['volume'], b['group']['volume'])


def test_plane_id_is_dense_index(jaxtpc_data_root):
    d = make_ds(jaxtpc_data_root, ('sensor', 'hits')).get_data(0)
    for on in ('sensor', 'hits'):
        pid = d[on]['plane_id'].ravel()
        assert 0 <= pid.min() and pid.max() < len(d[on]['planes'])


def test_volume_filter_shrinks_everything(jaxtpc_data_root):
    mods = ('step', 'sensor', 'hits')
    a = make_ds(jaxtpc_data_root, mods, labels='segment_motif').get_data(0)
    b = make_ds(jaxtpc_data_root, mods, labels='segment_motif', volume=0).get_data(0)
    for on in mods:
        assert len(b[on]['coord']) < len(a[on]['coord']), on
    assert set(np.unique(a['group']['volume'])) == {0, 1}
    assert set(np.unique(b['group']['volume'])) == {0}
    assert (b['step']['volume_id'] == 0).all()


def test_in_window_only_keeps_the_in_window_steps(jaxtpc_data_root):
    a = make_ds(jaxtpc_data_root, ('step',), in_window_only=False).get_data(0)['step']
    b = make_ds(jaxtpc_data_root, ('step',)).get_data(0)['step']   # the default
    keep = a['in_window'].ravel() == 1
    assert 0 < keep.sum() < len(keep)
    np.testing.assert_array_equal(b['coord'], a['coord'][keep])
    np.testing.assert_array_equal(b['group'], a['group'][keep])


def test_fragment_class_is_opt_in():
    """A Michel's shower fragment keeps its own shape and its host motif."""
    from pimm_data import _resolve

    assert 'segment_fragment' not in _resolve.expand('all')
    assert _resolve.expand('fragment') == ('segment_motif', 'instance_fragment')
    keys = _resolve.expand(('segment_fragment', 'fragment'))
    data = {
        'particle': dict(fragment_sem_type=np.array([4, 1, 5, 3, 6]),
                         fragment_instance=np.array([0, 0, 0, 3, -1]),
                         instance_sem_type=np.array([4, -1, -1, 3, -1]),
                         parent=np.arange(5), pdg=np.full(5, 11),
                         start_mom=np.zeros((5, 3)), first_mom=np.zeros((5, 3))),
        'group': dict(fragment=np.array([0, 1, 2, 3, 4, -1]),
                      _roles={'fragment': ('ref', 'particle')}),
    }
    for resolver in (_resolve.resolve, _resolve.resolve_by_group):
        for stuff in (True, False):
            hits = data['hits'] = dict(group=np.array([0, 1, 2, 3, 4, 5, -1]),
                                       _roles={'group': ('ref', 'group')})
            resolver(data, 'hits', keys, le_is_stuff=stuff)
            np.testing.assert_array_equal(hits['segment_fragment'].ravel(),
                                          [2, 0, 4, 3, -1, -1, -1])
            np.testing.assert_array_equal(hits['segment_motif'].ravel(),
                                          [2, 2, 4, 3, -1, -1, -1])
            assert hits['instance_fragment'][2, 0] == (-1 if stuff else 2)
