"""Every registered transform on a part with ZERO rows.

Production yields such parts: a TPC volume with no charge in the readout window,
read with ``volume=N``. Each transform must run on it without raising and write
the same output keys it writes for a non-empty part, with zero-row per-point
arrays (GridSample still writes ``grid_coord``; MultiCrop still emits all its
views and a ``<view>_offset`` with one entry per view).

Each case runs on a realistic non-empty input and on the same input sliced to 0
rows; the two outputs are compared structurally (``_check``).
"""
import copy
import random
from collections.abc import Mapping

import numpy as np
import pytest
import torch

from pimm_data import collate_fn
from pimm_data.transform import TRANSFORMS, Compose

N = 200          # rows of every per-point array in a full part


# ── inputs ──────────────────────────────────────────────────────────────────

def _part(n=N, seed=0, extent=0.5):
    rng = np.random.default_rng(seed)
    return dict(
        coord=rng.uniform(-extent, extent, (n, 3)).astype(np.float32),
        energy=rng.uniform(0.01, 5.0, (n, 1)).astype(np.float32),
        segment=rng.choice([11, 13, 22, 211, 2212, -1], n).astype(np.int64),
        segment_motif=rng.integers(0, 5, n).astype(np.int64),
        instance=rng.integers(0, 10, n).astype(np.int64),
        time=rng.uniform(-50.0, 3000.0, n).astype(np.float32),
        t0_us=rng.uniform(0.0, 10.0, n).astype(np.float32),
        momentum=rng.uniform(-1.0, 100.0, (n, 1)).astype(np.float32),
    )


def _event(seed=0, extent=0.5):
    return {'step': _part(seed=seed, extent=extent),
            'hits': _part(seed=seed + 1, extent=extent),
            'name': f'e{seed}', 'split': 'train'}


def _aligned():
    p = _part()
    perm = np.random.default_rng(3).permutation(N)
    return {'step': p, 'other': {k: v[perm] for k, v in p.items()}}


def _sensor():
    rng = np.random.default_rng(4)
    p = _part(seed=4)
    return {'sensor': dict(coord=p['coord'], energy=p['energy'], time=p['time'],
                           sensor_idx=rng.integers(0, 50, N).astype(np.int64))}


def _dense_sub():
    rng = np.random.default_rng(5)
    n_wires, n_ticks = 64, 300
    flat = rng.choice(n_wires * n_ticks, N, replace=False)
    return dict(raw={'U': dict(wire=(flat // n_ticks).astype(np.int32),
                               time=(flat % n_ticks).astype(np.int32),
                               value=rng.normal(0, 5, N).astype(np.float32))},
                shape={'U': (n_wires, n_ticks)}, readout_type='wire')


_BATCH_COLLECT = dict(type='Collect', parts={
    'step': dict(keys=('coord', 'segment_motif'), feat_keys=('coord', 'energy'))})


def _batch(empty):
    """A collated batch of two events (both full, or both empty)."""
    collect = TRANSFORMS.build(_BATCH_COLLECT)
    evs = [_event(seed=0), _event(seed=1)]
    if empty:
        evs = [_slice0(e) for e in evs]
    return collate_fn([collect(e) for e in evs])


INPUTS = {
    'flat': _part,
    'nested': _event,
    'aligned': _aligned,
    'sensor': _sensor,
    'dense': _dense_sub,
}


def _slice0(obj):
    """The same input with every N-row array cut to zero rows."""
    if isinstance(obj, Mapping):
        return {k: (v if k in ('_roles', 'shape') else _slice0(v))
                for k, v in obj.items()}
    if isinstance(obj, (np.ndarray, torch.Tensor)) and obj.ndim >= 1 \
            and obj.shape[0] == N:
        return obj[:0]
    return obj


# ── cases: every registered transform ────────────────────────────────────────

# Configs mirrored from configs/jaxtpc/semseg_5cls.py and ssl_step.py.
_SEMSEG_GEOM = [
    dict(type='NormalizeCoord', center=[0.0, 0.0, 0.0], scale=2160.0 * 3 ** 0.5),
    dict(type='LogTransform', min_val=0.01, max_val=20.0),
    dict(type='GridSample', grid_size=0.001, hash_type='fnv', mode='train',
         return_grid_coord=True),
]
_SEMSEG_AUG = [
    dict(type='RandomRotate', angle=[-1, 1], axis='z', center=[0, 0, 0], p=0.8),
    dict(type='RandomRotate', angle=[-1, 1], axis='x', center=[0, 0, 0], p=0.8),
    dict(type='RandomRotate', angle=[-1, 1], axis='y', center=[0, 0, 0], p=0.8),
    dict(type='RandomFlip', p=0.5),
]
_SEMSEG_COLLECT = dict(type='Collect', parts={
    'step': dict(keys=('coord', 'grid_coord', 'segment_motif'),
                 feat_keys=('coord', 'energy'))})
_SSL_VIEW_AUG = [
    dict(type='RandomRotate', angle=[-1, 1], axis='z', center=[0, 0, 0], p=0.8),
    dict(type='RandomRotate', angle=[-1, 1], axis='x', center=[0, 0, 0], p=0.8),
    dict(type='RandomFlip', p=0.5),
]
_SSL_PRE = dict(type='Apply', on='step', transforms=[
    dict(type='NormalizeCoord', center=[0, 0, 0], scale=2160.0 * 3 ** 0.5),
    dict(type='LogTransform', min_val=0.01, max_val=20.0, keys=('energy',)),
    dict(type='Copy', keys_dict={'coord': 'origin_coord'}),
])
_SSL_MULTICROP = dict(
    type='MultiCrop', on='step', view_keys=('coord', 'origin_coord', 'energy'),
    global_view_num=2, global_view_scale=(0.55, 1.0),
    local_view_num=6, local_view_scale=(0.15, 0.45),
    global_transform=_SSL_VIEW_AUG, local_transform=_SSL_VIEW_AUG, max_size=30000)
_SSL_COLLECT = dict(type='Collect', parts={
    'global': dict(keys=('coord', 'origin_coord', 'energy', 'offset'),
                   offset_keys_dict={}, feat_keys=('coord', 'energy')),
    'local': dict(keys=('coord', 'energy', 'offset'),
                  offset_keys_dict={}, feat_keys=('coord', 'energy')),
})

# (case id, config, input kind). Probabilities are forced to 1 so the branch
# that touches the points actually runs.
CASES = [
    ('Collect', dict(type='Collect', keys=('coord', 'segment'),
                     feat_keys=('coord', 'energy')), 'flat'),
    ('Collect-parts', dict(type='Collect', parts={
        'step': dict(keys=('coord', 'segment_motif'),
                     feat_keys=('coord', 'energy'))}), 'nested'),
    ('Copy', dict(type='Copy'), 'flat'),
    ('Update', dict(type='Update', keys_dict={'flag': 1}), 'flat'),
    ('ToTensor', dict(type='ToTensor'), 'flat'),
    ('NormalizeCoord', dict(type='NormalizeCoord'), 'flat'),
    ('NormalizeCoord-semseg', _SEMSEG_GEOM[0], 'flat'),
    ('LogTransform', dict(type='LogTransform'), 'flat'),
    ('RelativeLogNormalize', dict(type='RelativeLogNormalize'), 'flat'),
    ('MomentumTransform', dict(type='MomentumTransform'), 'flat'),
    ('PositiveShift', dict(type='PositiveShift'), 'flat'),
    ('CenterShift', dict(type='CenterShift'), 'flat'),
    ('ConditionalRandomTransform',
     dict(type='ConditionalRandomTransform', p=1.0), 'flat'),
    ('RandomShift', dict(type='RandomShift'), 'flat'),
    ('PointClip', dict(type='PointClip'), 'flat'),
    ('RandomDropout', dict(type='RandomDropout', dropout_application_ratio=1.0),
     'flat'),
    ('RandomRotate', dict(type='RandomRotate', always_apply=True), 'flat'),
    ('RandomRotate-semseg', _SEMSEG_AUG[0], 'flat'),
    ('RandomRotateTargetAngle',
     dict(type='RandomRotateTargetAngle', always_apply=True), 'flat'),
    ('RandomScale', dict(type='RandomScale', anisotropic=True), 'flat'),
    ('RandomFlip', dict(type='RandomFlip', p=1.0), 'flat'),
    ('RandomJitter', dict(type='RandomJitter'), 'flat'),
    ('MultiplicativeRandomJitter',
     dict(type='MultiplicativeRandomJitter', p=1.0), 'flat'),
    ('SetRandomValue', dict(type='SetRandomValue'), 'flat'),
    ('ClipGaussianJitter', dict(type='ClipGaussianJitter', store_jitter=True),
     'flat'),
    ('EnergeticTranslation', dict(type='EnergeticTranslation', p=1.0), 'flat'),
    ('EnergyJitter', dict(type='EnergyJitter', p=1.0), 'flat'),
    ('ElasticDistortion', dict(type='ElasticDistortion'), 'flat'),
    ('Voxelize', dict(type='Voxelize', grid_size=0.05, origin=-1.0), 'flat'),
    ('GridSample-train-semseg', _SEMSEG_GEOM[2], 'flat'),
    ('GridSample-test', dict(type='GridSample', grid_size=0.05, mode='test',
                             return_grid_coord=True, return_inverse=True,
                             return_min_coord=True), 'flat'),
    ('GridSample-train-all', dict(
        type='GridSample', grid_size=0.05, mode='train', return_inverse=True,
        return_grid_coord=True, return_min_coord=True, return_displacement=True,
        sum_keys=['energy'], reducers={'t0_us': 'min', 'time': 'max',
                                       'momentum': 'mean', 'instance': 'first'}),
     'flat'),
    ('SphereCrop', dict(type='SphereCrop', point_max=50), 'flat'),
    ('HardExampleCrop', dict(type='HardExampleCrop', point_max=50, p=1.0,
                             fallback='random'), 'flat'),
    ('ShufflePoint', dict(type='ShufflePoint'), 'flat'),
    ('LocalCovarianceFeatures', dict(type='LocalCovarianceFeatures'), 'flat'),
    ('RandomDrop', dict(type='RandomDrop', key='energy', p_apply=1.0), 'flat'),
    # detector_transforms
    ('Apply-semseg', dict(type='Apply', on=('step', 'hits'),
                          transforms=_SEMSEG_GEOM + _SEMSEG_AUG), 'nested'),
    ('SetupGraph', dict(type='SetupGraph', on='step', k=8), 'nested'),
    ('BuildNexus', dict(type='BuildNexus', on=('step', 'hits'), k=2), 'nested'),
    ('Align', dict(type='Align', to='step', parts=('other',)), 'aligned'),
    ('MultiCrop-ssl', _SSL_MULTICROP, 'nested'),
    ('RemapSegment', dict(type='RemapSegment', scheme='motif_5cls'), 'flat'),
    ('AggregateSensorHits', dict(type='AggregateSensorHits', modality='sensor',
                                 flatten=False), 'sensor'),
    ('AggregateSensorHits-flat', dict(type='AggregateSensorHits',
                                      modality='sensor'), 'sensor'),
    ('Densify', dict(type='Densify'), 'dense'),
    # batch scope (run on a collated batch)
    ('Mix3D', dict(type='Mix3D', prob=1.0), 'batch'),
    ('ToDevice', dict(type='ToDevice', device='cpu'), 'batch'),
]

# Registered transforms not exercised here, with the reason. (Densify's
# post-collate torch path needs a plane registry from a detector config; its
# per-event path is covered above.)
SKIPPED = {
    'AddNoise': 'whole dense grids, no rows to empty: tests/test_sensor_noise.py',
    'Digitize': 'whole dense grids, no rows to empty: tests/test_sensor_noise.py',
}


def test_every_registered_transform_has_a_case():
    covered = {cfg['type'] for _, cfg, _ in CASES} | set(SKIPPED)
    missing = set(TRANSFORMS.module_dict) - covered
    assert not missing, f"add an empty-part case (or a SKIPPED reason) for {sorted(missing)}"


# ── structural comparison ────────────────────────────────────────────────────

def _rows(x):
    return x.shape[0] if isinstance(x, (np.ndarray, torch.Tensor)) and x.ndim else None


def _row_counts(d):
    """Leading dims that mean 'one row per point' in this dict: the input's
    point count (and 2x for a two-event batch), and this dict's own coord
    rows (a subsampler changes them)."""
    rc = {N, 2 * N}
    for k, v in d.items():
        # coord, or a collected part's <part>_coord; min_coord is one row
        if (k == 'coord' or (k.endswith('_coord') and k != 'min_coord')) \
                and _rows(v) is not None:
            rc.add(_rows(v))
    return rc


def _check(full, empty, path='out'):
    if isinstance(full, Mapping):
        assert isinstance(empty, Mapping), path
        # index_valid_keys is index_operator's bookkeeping, not output: it
        # appears whenever a part is subsampled, which depends on the point
        # count for non-empty parts too (SphereCrop below point_max). Its
        # contents are compared when both have it.
        ks = lambda d: set(d) - {'index_valid_keys'}
        assert ks(full) == ks(empty), (
            f"{path}: keys differ: only full {sorted(set(full) - set(empty))}, "
            f"only empty {sorted(set(empty) - set(full))}")
        rc = _row_counts(full)
        for k, f in full.items():
            if k not in empty:
                continue
            e, p = empty[k], f'{path}.{k}'
            if k == 'index_valid_keys':
                assert set(f) == set(e), p
            elif isinstance(f, (np.ndarray, torch.Tensor)):
                assert type(f) is type(e), p
                assert f.dtype == e.dtype, f"{p}: {f.dtype} vs {e.dtype}"
                if f.ndim and f.shape[0] in rc:
                    assert tuple(e.shape) == (0,) + tuple(f.shape[1:]), (
                        f"{p}: {tuple(e.shape)} for full {tuple(f.shape)}")
            elif isinstance(f, (Mapping, list)):
                _check(f, e, p)
    elif isinstance(full, list):
        assert isinstance(empty, list) and len(empty) >= 1, path
        for i, e in enumerate(empty):
            _check(full[0], e, f'{path}[{i}]')


def _seed(s=0):
    np.random.seed(s)
    random.seed(s)
    torch.manual_seed(s)


def _run(cfg, kind, empty):
    t = TRANSFORMS.build(copy.deepcopy(cfg))
    if kind == 'batch':
        data = _batch(empty)
    else:
        data = INPUTS[kind]()
        if empty:
            data = _slice0(data)
    _seed()
    return t(data)


@pytest.mark.parametrize('cfg,kind', [pytest.param(c, k, id=i) for i, c, k in CASES])
def test_empty_part(cfg, kind):
    full = _run(cfg, kind, empty=False)
    empty = _run(cfg, kind, empty=True)
    _check(full, empty)


# ── explicit: GridSample and MultiCrop as the campaign configs use them ─────

@pytest.mark.parametrize('mode', ['train', 'test'])
def test_gridsample_empty_writes_grid_coord(mode):
    cfg = dict(_SEMSEG_GEOM[2], mode=mode)
    out = TRANSFORMS.build(cfg)(_slice0(_part()))
    parts = out if mode == 'test' else [out]
    assert len(parts) == 1
    for p in parts:
        assert p['coord'].shape == (0, 3)
        assert p['grid_coord'].shape == (0, 3)
        assert p['segment_motif'].shape == (0,)
        assert p['energy'].shape == (0, 1)


def test_multicrop_empty_emits_every_view():
    _seed()
    out = Compose([_SSL_PRE, _SSL_MULTICROP])(_slice0(_event()))
    for name, num in (('global', 2), ('local', 6)):
        v = out[name]
        assert v['offset'].tolist() == [0] * num
        assert v['coord'].shape == (0, 3)
        assert v['energy'].shape == (0, 1)
    assert out['global']['origin_coord'].shape == (0, 3)


def test_normalizecoord_single_point_is_finite():
    p = _part(n=1)
    out = TRANSFORMS.build(dict(type='NormalizeCoord'))(p)
    assert np.isfinite(out['coord']).all()


# ── collate: [empty, full, empty] ────────────────────────────────────────────

def test_collate_semseg_empty_full_empty():
    _seed()
    pipe = Compose([dict(type='Apply', on='step', transforms=_SEMSEG_GEOM + _SEMSEG_AUG),
                    _SEMSEG_COLLECT])
    full = pipe(_event(seed=0, extent=2000.0))
    n = full['step_coord'].shape[0]
    assert n > 0
    empties = [pipe(_slice0(_event(seed=s, extent=2000.0))) for s in (1, 2)]
    b = collate_fn([empties[0], full, empties[1]])
    assert b['step_offset'].tolist() == [0, n, n]
    assert b['step_coord'].shape == (n, 3)
    assert b['step_grid_coord'].shape == (n, 3)
    assert b['step_segment_motif'].shape[0] == n
    assert b['step_feat'].shape == (n, 4)
    assert b['name'] == ['e1', 'e0', 'e2']


def test_collate_multicrop_empty_full_empty():
    _seed()
    pipe = Compose([_SSL_PRE, _SSL_MULTICROP, _SSL_COLLECT])
    full = pipe(_event(seed=0))
    empties = [pipe(_slice0(_event(seed=s))) for s in (1, 2)]
    b = collate_fn([empties[0], full, empties[1]])
    for name, num in (('global', 2), ('local', 6)):
        off = b[f'{name}_offset']
        rows = b[f'{name}_coord'].shape[0]
        assert off.shape == (3 * num,)              # B * views entries
        counts = off.diff(prepend=off.new_zeros(1)).tolist()
        assert counts[:num] == [0] * num            # leading empty event
        assert counts[2 * num:] == [0] * num        # trailing empty event
        assert counts[num:2 * num] == full[f'{name}_offset'].diff(
            prepend=full[f'{name}_offset'].new_zeros(1)).tolist()
        assert int(off[-1]) == rows == int(full[f'{name}_offset'][-1])
        assert b[f'{name}_feat'].shape == (rows, 4)


# ── every registered transform keeps float32 float32 ─────────────────────────
#
# Every float input above is float32. A transform that returns float64 (a
# float64 rotation matrix, python-list clip bounds) makes a batch mix dtypes
# when it runs with p < 1, and torch.cat then silently promotes the batch.

def _floats(obj, path=''):
    """(path, dtype) of every floating array in ``obj`` (lists by element)."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            yield from _floats(v, f'{path}.{k}')
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _floats(v, f'{path}[{i}]')
    elif isinstance(obj, np.ndarray) and np.issubdtype(obj.dtype, np.floating):
        yield path, str(obj.dtype)
    elif isinstance(obj, torch.Tensor) and obj.is_floating_point():
        yield path, str(obj.dtype).replace('torch.', '')


@pytest.mark.parametrize('cfg,kind', [pytest.param(c, k, id=i) for i, c, k in CASES])
def test_keeps_float32(cfg, kind):
    inp = _batch(False) if kind == 'batch' else INPUTS[kind]()
    assert {d for _, d in _floats(inp)} == {'float32'}
    bad = [(p, d) for p, d in _floats(_run(cfg, kind, empty=False)) if d != 'float32']
    assert not bad, f"float32 input came out as {bad}"
