"""``split_event`` is the inverse of collate, over the repo's real pipelines.

For every event ``i`` of a batch: ``split_event(collate(samples), i)`` equals
``collate([samples[i]])``, key for key (dtype, shape, values, ``_roles``). Run
over every recipe in ``configs/jaxtpc`` and every ``examples/doraemon`` script
that ends in ``Collect``, on :func:`pimm_data.testing.make_production_sample`
(whose last event of every task has an empty volume — all events are in the
batch), plus the bare single-part ``Collect(part=)``, keypoints (an id space
with a second row-space), the optical ``adc`` row-space, and Densify's
post-collate grids.
"""
import copy
import glob
import os
import runpy
import sys
import types
from collections.abc import Mapping

import numpy as np
import pytest
import torch

from pimm_data import JAXTPCDataset, build_dataset, collate_fn, split_event
from pimm_data.detector_transforms import Densify
from pimm_data.testing import make_production_sample

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_EVENTS, N_TASKS = 3, 2


@pytest.fixture(scope='module', params=['wire', 'pixel'])
def sample(request, tmp_path_factory):
    ro = request.param
    return ro, make_production_sample(str(tmp_path_factory.mktemp(f'split_{ro}')), ro,
                                      n_events=N_EVENTS, n_tasks=N_TASKS)


def _same(a, b, path):
    if isinstance(a, Mapping):
        assert isinstance(b, Mapping) and set(a) == set(b), f'{path}: {set(a) ^ set(b)}'
        for k in a:
            _same(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), path
        assert a.dtype == b.dtype, f'{path}: {a.dtype} vs {b.dtype}'
        assert a.shape == b.shape, f'{path}: {tuple(a.shape)} vs {tuple(b.shape)}'
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True, msg=path)
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), f'{path}: {a} vs {b}'
        for j, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f'{path}[{j}]')
    else:
        assert a == b, f'{path}: {a!r} vs {b!r}'


def _check(samples, after=None):
    """split_event(collate(samples), i) == collate([samples[i]]) for every i;
    ``after`` (a post-collate step) runs on both batches first."""
    after = after or (lambda b: b)
    batch = after(collate_fn(copy.deepcopy(samples)))
    for i, s in enumerate(samples):
        _same(split_event(batch, i), after(collate_fn([copy.deepcopy(s)])), f'event{i}')
    return batch


def _samples(ds):
    assert len(ds) == N_EVENTS * N_TASKS
    return [ds[i] for i in range(len(ds))]


def _has_empty_event(samples, part_offset):
    return any(int(s[part_offset][-1]) == 0 for s in samples if part_offset in s)


# ── configs/jaxtpc ───────────────────────────────────────────────────────────

_CONFIGS = sorted(glob.glob(os.path.join(_REPO, 'configs', 'jaxtpc', '*.py')))


@pytest.mark.parametrize('path', _CONFIGS, ids=[os.path.basename(p) for p in _CONFIGS])
def test_jaxtpc_config(sample, path):
    ro, data = sample
    spec = copy.deepcopy(runpy.run_path(path)['data']['train'])
    spec.update(data_root=data, readout=ro, tasks='*')
    batch = _check(_samples(build_dataset(spec)))
    if 'global_offset' in batch:                     # MultiCrop: B * views entries
        assert batch['_roles']['global_offset'] == ('views', 2)
        assert batch['_roles']['local_offset'] == ('views', 6)
        assert batch['global_offset'].shape == (N_EVENTS * N_TASKS * 2,)


# ── examples/doraemon ────────────────────────────────────────────────────────

class _Built(Exception):
    pass


def _example_dataset(script, ro, data):
    """The JAXTPCDataset ``script`` builds, on ``data``: run the script with a
    ``site_doraemon`` whose ``dataset()`` builds it and stops the script."""
    built = {}

    def dataset(readout='wire', modalities=('step',), labels='all', split='all', **kw):
        if readout != ro:                           # sensor_labl.py is pixel-only
            pytest.skip(f'{os.path.basename(script)} reads {readout}')
        built['ds'] = JAXTPCDataset(data, readout, tasks='*',
                                    modalities=tuple(modalities), labels=labels, **kw)
        raise _Built

    site = types.ModuleType('site_doraemon')
    site.dataset = dataset
    saved = {m: sys.modules.get(m) for m in ('site_doraemon', '_show')}
    argv = sys.argv
    sys.modules['site_doraemon'] = site
    sys.modules['_show'] = types.ModuleType('_show')
    sys.argv = [script, ro]
    try:
        runpy.run_path(script)
    except _Built:
        pass
    finally:
        sys.argv = argv
        for m, mod in saved.items():
            if mod is None:
                sys.modules.pop(m, None)
            else:
                sys.modules[m] = mod
    return built['ds']


# keypoints.py and no_labl.py print raw events: no Collect, nothing to collate
_EXAMPLES = ['hits_labl.py', 'sensor_labl.py', 'step_hits_labl.py', 'step_labl.py']


@pytest.mark.parametrize('name', _EXAMPLES)
def test_doraemon_example(sample, name):
    ro, data = sample
    ds = _example_dataset(os.path.join(_REPO, 'examples', 'doraemon', name), ro, data)
    samples = _samples(ds)
    batch = _check(samples)
    kinds = {r if isinstance(r, str) else r[0] for r in batch['_roles'].values()}
    if name == 'step_hits_labl.py':                  # refs and labels both undone
        assert {'ref', 'label'} <= kinds


# ── the other row-spaces and forms ───────────────────────────────────────────

def test_bare_collect_with_keypoints(sample):
    """``Collect(part=)``: unprefixed keys, plain ``offset``, a second row-space
    (keypoints, ``keypoint_offset``) and labels of one id space across both;
    volume 0 only, so the last event of each task is an empty part."""
    ro, data = sample
    ds = JAXTPCDataset(data, ro, tasks='*', modalities=('step',), labels='all', volume=0,
                       keypoints='all', transform=[dict(
                           type='Collect', part='step',
                           keys=('coord', 'instance_particle', 'keypoint',
                                 'keypoint_particle'),
                           offset_keys_dict=dict(offset='coord',
                                                 keypoint_offset='keypoint'))])
    samples = _samples(ds)
    assert _has_empty_event(samples, 'offset')
    batch = _check(samples)
    assert batch['_roles']['keypoint_particle'][0] == 'label'


def test_keypoints_parts(sample):
    ro, data = sample
    kp = ('keypoint', 'keypoint_kind', 'keypoint_particle', 'keypoint_interaction')
    ds = JAXTPCDataset(data, ro, tasks='*', modalities=('step', 'hits'), labels='all',
                       keypoints='all', transform=[dict(type='Collect', parts={
                           'step': dict(keys=('coord', 'instance_particle',
                                              'instance_interaction') + kp,
                                        offset_keys_dict=dict(
                                            offset='coord', keypoint_offset='keypoint')),
                           'hits': dict(keys=('coord', 'instance_particle')),
                       })])
    _check(_samples(ds))


def test_optical_wave_row_space(optical_data_root):
    spec = copy.deepcopy(runpy.run_path(os.path.join(
        _REPO, 'configs', 'optical', 'interaction_discrimination.py'))['data']['train'])
    spec.update(files=None, data_root=optical_data_root, dataset_name='optical', split='')
    ds = build_dataset(spec)
    _check([ds[i] for i in range(len(ds))])


_WL = {'U': (0.42, 4.63), 'V': (0.42, 4.63), 'Y': (2.33, 2.33)}


def test_densify_grids(sample):
    """Densify's ``(B, W, T)`` per-plane grids: event i's grid, as a batch of one."""
    ro, data = sample
    if ro != 'wire':
        pytest.skip('Densify is wire readout only')
    ds = JAXTPCDataset(data, ro, tasks='*', modalities=('sensor',),
                       wire_lengths_per_plane=_WL, transform=[dict(
                           type='Collect', parts={'sensor': dict(
                               keys=('wire', 'time', 'value', 'plane_gid'))})])
    samples = _samples(ds)
    ds.get_data(0)
    densify = Densify(ds.plane_geometry(), modality='sensor')
    batch = _check(samples, after=densify)
    assert batch['_roles']['sensor_dense'] == 'event'
    g = next(iter(batch['sensor_dense'].values()))
    assert g.shape[0] == len(samples)


# ── unit: the cases the audit found, without a dataset ───────────────────────

def test_bare_part_split():
    s = [{'coord': torch.rand(n, 3), 'offset': torch.tensor([n]), 'name': f'e{n}',
          '_roles': {'coord': 'point'}} for n in (3, 0, 2)]
    b = collate_fn(s)
    for i in range(3):
        _same(split_event(b, i), collate_fn([s[i]]), f'event{i}')


def test_label_ids_are_recompacted():
    s = [{'step_coord': torch.zeros(3, 1), 'step_offset': torch.tensor([3]),
          'step_inst': torch.tensor([7, -1, 7]),
          '_roles': {'step_inst': ('label', 'inst')}},
         {'step_coord': torch.zeros(2, 1), 'step_offset': torch.tensor([2]),
          'step_inst': torch.tensor([9, 4]),
          '_roles': {'step_inst': ('label', 'inst')}}]
    b = collate_fn(s)
    assert b['step_inst'].tolist() == [0, -1, 0, 2, 1]
    assert split_event(b, 1)['step_inst'].tolist() == [1, 0]


def test_multiview_split_takes_the_events_views():
    def ev(counts):
        n = sum(counts)
        return {'global_coord': torch.arange(n, dtype=torch.float32)[:, None],
                'global_offset': torch.tensor(np.cumsum(counts)), '_roles': {}}
    s = [ev([2, 1]), ev([0, 3]), ev([1, 1])]
    b = collate_fn(s)
    assert b['_roles']['global_offset'] == ('views', 2)
    one = split_event(b, 1)
    assert one['global_offset'].tolist() == [0, 3]
    assert one['global_coord'][:, 0].tolist() == [0.0, 1.0, 2.0]
