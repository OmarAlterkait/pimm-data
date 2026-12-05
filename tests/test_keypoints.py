"""Keypoints (``keypoints=``): pysupera's points, in 3D, carried correctly.

- they are the label tables' own values (particle first / last, vertex),
  in the detector frame and in the nominal drift frame of the hits, with
  their volume and validity; a label file without the nominal columns raises;
- step's geometric transforms move them with ``coord``, and turn their
  momenta like vectors; subsampling and crops leave them;
- collate gives a keypoint's object the same id as that object's points;
- without step they are a part of their own;
- a multi-part ``Apply`` makes the same decisions on every part.
"""

import numpy as np
import pytest

from pimm_data import JAXTPCDataset, collate_fn, split_event
from pimm_data._keypoints import KINDS
from pimm_data.transform import Compose
from pimm_data.testing import (SUPERA_INSTANCE_OF, make_production_sample,
                               nominal_position)

KP = ('keypoint', 'keypoint_t0_us', 'keypoint_kind', 'keypoint_particle',
      'keypoint_interaction', 'keypoint_mom', 'keypoint_nominal',
      'keypoint_volume', 'keypoint_valid')


@pytest.fixture(scope='module')
def files(jaxtpc_data_root):
    return jaxtpc_data_root


def _ds(root, **kw):
    kw.setdefault('modalities', ('step',))
    return JAXTPCDataset(root, 'wire', **kw)


def test_keypoints_are_the_tables_values(files):
    ds = _ds(files, labels='all', keypoints='all')
    for i in range(len(ds)):
        x = ds.get_data(i)
        s, p, it = x['step'], x['particle'], x['interaction']
        rows = np.arange(len(p['parent']))
        kind = s['keypoint_kind'][:, 0]
        for which, k in (('first', 0), ('last', 1)):
            sel = ((p['instance'] == rows) & np.isfinite(p[f'{which}_pos'][:, 0])
                   & (p['pid'] != 5))
            m = kind == k
            np.testing.assert_array_equal(s['keypoint_particle'][m, 0], rows[sel])
            np.testing.assert_allclose(s['keypoint'][m], p[f'{which}_pos'][sel, :3],
                                       rtol=1e-6)
            np.testing.assert_allclose(s['keypoint_t0_us'][m, 0],
                                       p[f'{which}_pos'][sel, 3] / 1000, rtol=1e-6)
            np.testing.assert_allclose(s['keypoint_mom'][m], p[f'{which}_mom'][sel, :3],
                                       rtol=1e-6)
            np.testing.assert_array_equal(s['keypoint_interaction'][m, 0],
                                          p['interaction'][sel])
        m = kind == KINDS.index('vertex')
        np.testing.assert_allclose(
            s['keypoint'][m], np.stack([it['x'], it['y'], it['z']], 1), rtol=1e-6)
        assert (s['keypoint_particle'][m] == -1).all()
        np.testing.assert_array_equal(s['keypoint_interaction'][m, 0],
                                      np.arange(len(it['x'])))


def test_nominal_keypoints_are_the_tables_values(files, jaxtpc_is_synthetic):
    """keypoint_nominal / _volume / _valid are pysupera's *_pos_nominal,
    *_volume, *_status == 0 of the same rows; NaN where not valid. On the
    fixture also x - drift_direction * v * t of the physical point."""
    ds = _ds(files, labels='all', keypoints='all')
    n_valid = 0
    for i in range(len(ds)):
        x = ds.get_data(i)
        s, p, it = x['step'], x['particle'], x['interaction']
        kind = s['keypoint_kind'][:, 0]
        for k, (nom, vol, st) in (
                (0, ('first_pos_nominal', 'first_volume', 'first_status')),
                (1, ('last_pos_nominal', 'last_volume', 'last_status')),
                (KINDS.index('vertex'),
                 ('vertex_nominal', 'vertex_volume', 'vertex_status'))):
            m = kind == k
            t = it if k == KINDS.index('vertex') else p
            rows = (np.arange(len(it['x'])) if t is it
                    else s['keypoint_particle'][m, 0])
            np.testing.assert_array_equal(s['keypoint_volume'][m, 0], t[vol][rows])
            np.testing.assert_array_equal(s['keypoint_valid'][m, 0], t[st][rows] == 0)
            np.testing.assert_allclose(s['keypoint_nominal'][m], t[nom][rows],
                                       rtol=1e-6)
        valid = s['keypoint_valid'][:, 0]
        assert np.isnan(s['keypoint_nominal'][~valid]).all()
        assert np.isfinite(s['keypoint_nominal'][valid]).all()
        assert (s['keypoint_volume'][valid, 0] >= 0).all()
        n_valid += valid.sum()
        if jaxtpc_is_synthetic:
            p4 = np.concatenate([s['keypoint'], s['keypoint_t0_us'] * 1000], 1)
            want, wv, _ = nominal_position(p4, 2)
            np.testing.assert_allclose(s['keypoint_nominal'][valid], want[valid],
                                       rtol=1e-5, atol=1e-3)
            np.testing.assert_array_equal(s['keypoint_volume'][valid, 0], wv[valid])
    assert n_valid > 0


def test_step_transforms_leave_nominal_keypoints(files):
    """The nominal frame is the hits', not step's: step's geometric
    transforms move ``keypoint``, never ``keypoint_nominal``."""
    x = _ds(files, keypoints='all').get_data(0)
    s = x['step']
    before = {k: s[k].copy() for k in ('keypoint', 'keypoint_nominal',
                                       'keypoint_volume', 'keypoint_valid')}
    np.random.seed(0)
    Compose([dict(type='Apply', on='step', transforms=[
        dict(type='CenterShift'),
        dict(type='RandomRotate', angle=[-1, 1], axis='z', always_apply=True),
        dict(type='RandomFlip', p=1.0, axes=('x', 'y')),
        dict(type='RandomScale', scale=[0.8, 1.2], anisotropic=True),
    ])])(x)
    for k in ('keypoint_nominal', 'keypoint_volume', 'keypoint_valid'):
        np.testing.assert_array_equal(s[k], before[k])
    fin = np.isfinite(before['keypoint']).all(1)
    assert fin.any() and not np.allclose(s['keypoint'][fin], before['keypoint'][fin])


def test_label_file_without_nominal_columns_raises(tmp_path):
    """A pysupera label file older than 4.3 has no nominal columns:
    keypoints= refuses it; labels= alone still reads it."""
    import glob
    import h5py
    root = make_production_sample(str(tmp_path), 'wire', n_events=2, n_tasks=1)
    for path in glob.glob(f'{root}/supera_wire/*/*/*.h5'):
        with h5py.File(path, 'a') as f:
            for e in f:
                if e.startswith('entry_'):
                    for c in ('first_pos_nominal', 'last_pos_nominal',
                              'first_volume', 'last_volume', 'first_status',
                              'last_status'):
                        del f[e]['particles'][c]
                    for c in ('vertex_nominal', 'vertex_volume', 'vertex_status'):
                        del f[e]['interactions'][c]
    _ds(root, labels='all').get_data(0)
    with pytest.raises(ValueError, match='format 4.3'):
        _ds(root, keypoints='all').get_data(0)


@pytest.mark.parametrize('le_is_stuff,rows', [(True, [1, 3, 4]),
                                                (False, [1, 2, 3, 4, 5])])
def test_fragment_keypoints_follow_pysuperas_rows(files, le_is_stuff, rows,
                                                 jaxtpc_is_synthetic):
    """A fragment row's own first / last point; a row heading an instance
    holds the instance's, so a head counts only when its instance has no
    other non-LE fragment (row 0 heads 0, 3, 4: never); LE fragments (2, 5)
    are stuff with le_is_stuff. (The fixture's rows.)"""
    if not jaxtpc_is_synthetic:
        pytest.skip("the synthetic fixture's particle rows")
    ds = _ds(files, labels='all', keypoints='fragment', le_is_stuff=le_is_stuff)
    seen = 0
    for i in range(len(ds)):
        s = ds.get_data(i)['step']
        p = ds.get_data(i)['particle']
        for which in ('first', 'last'):
            m = s['keypoint_kind'][:, 0] == KINDS.index(f'fragment_{which}')
            fin = np.isfinite(p[f'{which}_pos'][:, 0])
            want = [r for r in rows if fin[r]]
            got = s['keypoint_fragment'][m, 0].tolist()
            assert got == want
            np.testing.assert_allclose(s['keypoint'][m],
                                       p[f'{which}_pos'][want, :3], rtol=1e-6)
            np.testing.assert_array_equal(
                s['keypoint_particle'][m, 0],
                np.array(SUPERA_INSTANCE_OF)[want])
            seen += len(got)
    assert seen > 0


def test_fragment_first_point_is_one_of_its_steps(files, jaxtpc_is_synthetic):
    """Exactly on the fixture. On real data (200 events) within 0.5 mm but for
    rare label splits: pysupera's point is a step end, the step file holds
    another point of the step (f3_10k, 7.2M fragments of a wire task: median
    0.034 mm, 99.99% 0.15 mm; 29 own no step; 1 starts 11 mm before its own
    groups, its track's first groups labelled another fragment and -1)."""
    tol = 1e-3 if jaxtpc_is_synthetic else 0.5
    ds = _ds(files, labels=('instance_fragment',), keypoints='fragment',
             le_is_stuff=False, in_window_only=False)
    n = far = 0
    for i in range(min(len(ds), 200)):
        s = ds.get_data(i)['step']
        m = s['keypoint_kind'][:, 0] == KINDS.index('fragment_first')
        for r, kp in zip(s['keypoint_fragment'][m, 0], s['keypoint'][m]):
            pts = s['coord'][s['instance_fragment'][:, 0] == r]
            if not len(pts) and not jaxtpc_is_synthetic:
                continue
            n += 1
            far += np.linalg.norm(pts - kp, axis=1).min() >= tol
    assert n and (far == 0 if jaxtpc_is_synthetic else far <= 1e-5 * n), (far, n)


def test_geometric_transforms_move_keypoints_with_coord(files):
    """A keypoint placed on a point stays on it through every geometric op,
    the elastic field included."""
    ds = _ds(files, keypoints='all')
    x = ds.get_data(0)
    s = x['step']
    k = min(len(s['keypoint']), len(s['coord']))
    s['keypoint'] = s['keypoint'][:k].copy()
    s['keypoint'][:] = s['coord'][:k]
    s['keypoint'][0] = np.nan            # a missing point stays missing
    np.random.seed(0)
    Compose([dict(type='Apply', on='step', transforms=[
        dict(type='CenterShift'),
        dict(type='RandomRotate', angle=[-1, 1], axis='z', always_apply=True),
        dict(type='RandomRotate', angle=[-1, 1], axis='x', always_apply=True),
        dict(type='RandomFlip', p=1.0, axes=('x', 'y')),
        dict(type='RandomScale', scale=[0.8, 1.2], anisotropic=True),
        dict(type='RandomShift', shift=((-5, 5), (-5, 5), (-5, 5))),
        dict(type='ElasticDistortion', distortion_params=[[20.0, 40.0]]),
        dict(type='NormalizeCoord'),
    ])])(x)
    assert np.isnan(s['keypoint'][0]).all()
    np.testing.assert_allclose(s['keypoint'][1:], s['coord'][1:k], atol=1e-4)


def test_momenta_turn_like_vectors(files):
    """Rotation and flip turn a momentum as they turn the segment between two
    points; a shift does not; an anisotropic scale turns it along with the
    stretched frame and keeps its length."""
    ds = _ds(files, keypoints='all')
    x = ds.get_data(0)
    s = x['step']
    c = s['coord'].astype(np.float64)
    seg = c[1] - c[0]
    s['keypoint_mom'][:] = seg
    norm = np.linalg.norm(seg)
    np.random.seed(1)
    Compose([dict(type='Apply', on='step', transforms=[
        dict(type='RandomRotate', angle=[-1, 1], axis='y', always_apply=True),
        dict(type='RandomFlip', p=1.0, axes=('z',)),
        dict(type='RandomShift', shift=((-5, 5), (-5, 5), (-5, 5))),
        dict(type='CenterShift'),
    ])])(x)
    new_seg = s['coord'][1].astype(np.float64) - s['coord'][0]
    mom = s['keypoint_mom'][np.isfinite(s['keypoint_mom'][:, 0])]
    np.testing.assert_allclose(mom, np.broadcast_to(new_seg, mom.shape), rtol=1e-4, atol=1e-3)
    # anisotropic scale: direction of the stretched segment, original length
    x = ds.get_data(0)
    s = x['step']
    s['keypoint_mom'][:] = seg
    np.random.seed(2)
    Compose([dict(type='Apply', on='step', transforms=[
        dict(type='RandomScale', scale=[0.5, 2.0], anisotropic=True)])])(x)
    new_seg = s['coord'][1].astype(np.float64) - s['coord'][0]
    mom = s['keypoint_mom'][np.isfinite(s['keypoint_mom'][:, 0])]
    np.testing.assert_allclose(mom, np.broadcast_to(new_seg / np.linalg.norm(new_seg) * norm,
                                                    mom.shape), rtol=1e-4, atol=1e-3)


def _collect_step(extra=()):
    return dict(type='Collect', parts={'step': dict(
        keys=('coord', 'instance_particle', 'instance_interaction') + KP + extra,
        offset_keys_dict=dict(offset='coord', keypoint_offset='keypoint'))})


def test_subsampling_leaves_keypoints_and_ids_match_after_collate(files):
    ds = _ds(files, labels='all', keypoints='all', le_is_stuff=False, transform=[
        dict(type='Apply', on='step', transforms=[
            dict(type='GridSample', grid_size=200.0, hash_type='fnv', mode='train'),
            dict(type='RandomDropout', dropout_ratio=0.3, dropout_application_ratio=1.0),
            dict(type='SphereCrop', point_max=50, mode='random'),
        ]),
        dict(type='ToTensor'),
        _collect_step(),
    ])
    raw = [ds.get_data(i)['step'] for i in range(2)]
    b = collate_fn([ds[0], ds[1]])
    assert b['step_keypoint_offset'].tolist() == [
        len(raw[0]['keypoint']), len(raw[0]['keypoint']) + len(raw[1]['keypoint'])]
    assert b['_roles']['step_keypoint_particle'] == (
        'label', 'instance_particle', 'step_keypoint_offset')
    # one object, one id: map each event's raw particle rows to the batch ids
    # through the full (un-subsampled) event, then compare
    full = collate_fn([Compose([dict(type='ToTensor'), _collect_step()])(
        {'step': ds.get_data(i)['step'], 'name': str(i)}) for i in range(2)])
    for key, kp in (('step_instance_particle', 'step_keypoint_particle'),
                    ('step_instance_interaction', 'step_keypoint_interaction')):
        rawcol = 'instance_particle' if 'particle' in key else 'instance_interaction'
        rawkp = 'keypoint_particle' if 'particle' in key else 'keypoint_interaction'
        pts_raw = np.concatenate([r[rawcol][:, 0] for r in raw])
        ev = np.repeat([0, 1], [len(r[rawcol]) for r in raw])
        pmap = {}
        for e, r_, g in zip(ev, pts_raw, full[key][:, 0].tolist()):
            if r_ >= 0:
                assert pmap.setdefault((e, r_), g) == g
        kraw = np.concatenate([r[rawkp][:, 0] for r in raw])
        kev = np.repeat([0, 1], [len(r[rawkp]) for r in raw])
        hit = 0
        for e, r_, g in zip(kev, kraw, full[kp][:, 0].tolist()):
            if (e, r_) in pmap:
                assert pmap[(e, r_)] == g
                hit += 1
        assert hit > 0
    one = split_event(full, 1)
    np.testing.assert_allclose(one['step_keypoint'].numpy(), raw[1]['keypoint'])


def test_without_step_keypoints_are_their_own_part(files):
    ds = _ds(files, modalities=('hits',), labels='all', keypoints='all')
    x = ds.get_data(0)
    assert 'keypoint' in x and 'keypoint' not in x['hits']
    kp = x['keypoint']
    assert kp['coord'].shape[1] == 3 and len(kp['coord']) == len(kp['particle'])
    b = collate_fn([Compose([dict(type='ToTensor'), dict(type='Collect', parts={
        'hits': dict(keys=('coord', 'instance_particle')),
        'keypoint': dict(keys=('coord', 'kind', 'particle', 'mom')),
    })])(ds.get_data(i)) for i in range(2)])
    assert b['keypoint_offset'].shape == (2,)
    # the same object has the same id in hits and in keypoints
    raw = ds.get_data(0)
    n0, k0 = len(raw['hits']['coord']), len(raw['keypoint']['coord'])
    m = {}
    for r_, g in zip(raw['hits']['instance_particle'][:, 0],
                     b['hits_instance_particle'][:n0, 0].tolist()):
        if r_ >= 0:
            m[r_] = g
    for r_, g in zip(raw['keypoint']['particle'][:, 0],
                     b['keypoint_particle'][:k0, 0].tolist()):
        if r_ in m:
            assert m[r_] == g


def test_multipart_apply_makes_one_decision():
    """RandomRotate / RandomFlip decide with python's random: a tuple Apply
    replays it too, so both parts get the same augmentation every time."""
    rng = np.random.default_rng(0)
    c = rng.normal(size=(20, 3)).astype(np.float32)
    pipe = Compose([dict(type='Apply', on=('a', 'b'), transforms=[
        dict(type='RandomRotate', angle=[-1, 1], axis='z', p=0.5),
        dict(type='RandomFlip', p=0.5, axes=('x', 'y')),
        dict(type='RandomDropout', dropout_ratio=0.5, dropout_application_ratio=0.5),
    ])])
    for seed in range(30):
        np.random.seed(seed)
        import random
        random.seed(seed)
        out = pipe({'a': {'coord': c.copy()}, 'b': {'coord': c.copy()}})
        np.testing.assert_array_equal(out['a']['coord'], out['b']['coord'])
