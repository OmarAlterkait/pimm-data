"""MultiCrop — packed multi-crop view parts (replaces Streams).

Reads a source part, writes packed `global`/`local` parts; Collect flattens to
global_*/local_* with per-crop-packed offsets (B*num_views entries after collate).
"""
import numpy as np

from pimm_data.transform import TRANSFORMS, Compose
from pimm_data import collate_fn


def _event(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return {'step': {'coord': rng.standard_normal((n, 3)).astype('float32'),
                     'energy': rng.standard_normal((n, 1)).astype('float32')},
            'name': f'e{seed}', 'split': 'train'}


def _pipe(gnum=2, lnum=3):
    return Compose([
        dict(type='MultiCrop', on='step', view_keys=('coord', 'energy'),
             global_view_num=gnum, global_view_scale=(0.4, 1.0),
             local_view_num=lnum, local_view_scale=(0.1, 0.4)),
        dict(type='Collect', parts={
            'global': dict(keys=('coord', 'offset'), offset_keys_dict={},
                           feat_keys=('coord', 'energy')),
            'local':  dict(keys=('coord', 'offset'), offset_keys_dict={},
                           feat_keys=('coord', 'energy'))}),
    ])


def test_multicrop_packs_flat_views():
    np.random.seed(0)
    pipe = _pipe(gnum=2, lnum=3)
    b = collate_fn([pipe(_event(seed=0)), pipe(_event(seed=1))])
    assert {'global_coord', 'global_offset', 'global_feat',
            'local_coord', 'local_offset', 'local_feat', '_roles',
            'name', 'split'} <= set(b)
    # offset packs B * num_views crop boundaries
    assert b['global_offset'].shape[0] == 2 * 2
    assert b['local_offset'].shape[0] == 2 * 3
    assert int(b['global_offset'][-1]) == b['global_coord'].shape[0]
    assert int(b['local_offset'][-1]) == b['local_coord'].shape[0]
    assert b['global_feat'].shape[1] == 4          # coord(3) + energy(1)
    assert b['name'] == ['e0', 'e1']


def test_multicrop_views_differ():
    """Global crops are different center-samples -> not identical (the SSL signal)."""
    np.random.seed(0)
    pipe = _pipe(gnum=2, lnum=2)
    b = collate_fn([pipe(_event(seed=0))])
    off = b['global_offset'].tolist()              # [s0, s0+s1]
    crop0 = b['global_coord'][:off[0]]
    crop1 = b['global_coord'][off[0]:off[1]]
    # different sizes or different points -> not the same crop
    assert crop0.shape != crop1.shape or not np.allclose(crop0.numpy(), crop1.numpy())


def test_global_shared_transform_runs_once():
    np.random.seed(0)
    mc = TRANSFORMS.build(dict(type='MultiCrop', on='step',
        view_keys=('coord', 'energy'), global_view_num=2, local_view_num=1,
        global_shared_transform=[dict(type='NormalizeCoord')]))
    out = mc(_event(seed=0))
    assert 'global' in out and 'local' in out
    assert 'offset' in out['global'] and out['global']['coord'].shape[0] > 0


def _views(b, part, n, e):
    """Rows of each of event e's n views: a list of (rows, D) tensors."""
    off = b[f'{part}_offset']
    ends = off[e * n:(e + 1) * n].tolist()
    starts = [int(off[e * n - 1]) if e else 0] + ends[:-1]
    return [b[f'{part}_coord'][s:t] for s, t in zip(starts, ends)]


def test_mix3d_pairs_events_not_views():
    """Mix3D on MultiCrop parts: event k of the mixed batch is events 2k and
    2k+1, each of its n views the two events' view j; an odd last event stays
    alone. The batch keeps n views per event, and split_event agrees."""
    from pimm_data import Mix3D, split_event
    import torch
    np.random.seed(0)
    pipe = _pipe(gnum=2, lnum=3)
    b = collate_fn([pipe(_event(n=40 + 7 * s, seed=s)) for s in range(5)])
    mixed = Mix3D(prob=1.0)(dict(b))
    for part, n in (('global', 2), ('local', 3)):
        assert mixed['_roles'][f'{part}_offset'] == ('views', n)
        assert mixed[f'{part}_offset'].shape == (3 * n,)       # pairs (0,1) (2,3) (4)
        assert int(mixed[f'{part}_offset'][-1]) == b[f'{part}_coord'].shape[0]
        for k, evs in enumerate(([0, 1], [2, 3], [4])):
            got = _views(mixed, part, n, k)
            want = [torch.cat([_views(b, part, n, e)[j] for e in evs]) for j in range(n)]
            for g, w in zip(got, want):
                assert torch.equal(g, w)
            one = split_event(mixed, k)
            assert len(one[f'{part}_offset']) == n
            assert torch.equal(one[f'{part}_coord'], torch.cat(got))
        # feat moves with coord
        assert torch.equal(mixed[f'{part}_feat'][:, :3], mixed[f'{part}_coord'])


def test_mix3d_refuses_an_edge_into_a_view_part():
    import pytest
    from pimm_data import Mix3D
    import torch
    np.random.seed(0)
    s = [_pipe()(_event(seed=i)) for i in range(2)]
    for x in s:
        x['global_edge_index'] = torch.zeros(2, 0, dtype=torch.long)
        x['_roles']['global_edge_index'] = ('edge', 'self')
    with pytest.raises(ValueError, match="views"):
        Mix3D(prob=1.0)(collate_fn(s))
