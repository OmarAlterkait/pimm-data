"""Readers keep at most MAX_OPEN files open: reading through more shards
than that closes the least recently used handle before opening a new one,
so memory held by open files does not grow with the number of shards."""

import os
import shutil

import h5py
import numpy as np
import pytest

from pimm_data._shard_meta import MAX_OPEN, EventFiles
from pimm_data.readers.edepsim_step import EdepSimStepReader
from pimm_data.readers.lucid_sensor import LUCiDSensorReader
from pimm_data.testing import make_lucid_sample

N = MAX_OPEN + 4


def _files(tmp_path, n):
    paths = []
    for i in range(n):
        p = str(tmp_path / f'f{i}.h5')
        with h5py.File(p, 'w') as f:
            f['x'] = np.arange(3) + i
        paths.append(p)
    return paths


def test_event_files_lru(tmp_path):
    paths = _files(tmp_path, 4)
    h = EventFiles(paths, max_open=2)
    a = h[0]
    h[1], h[0], h[2]                              # evicts 1, the oldest
    assert h.n_open == 2 and h[0] is a and a.id.valid
    assert set(h._open) == {0, 2}
    h.close()
    assert h.n_open == 0
    with pytest.raises(ValueError, match='max_open'):
        EventFiles(paths, max_open=0)


def test_event_files_empty_shard_never_opened(tmp_path):
    paths = _files(tmp_path, 2)
    h = EventFiles(paths, [np.array([], int), np.array([0])])
    assert h[0] is None and h[1]['x'][0] == 1 and h.n_open == 1


def test_lucid_reader_bounded(tmp_path):
    root = make_lucid_sample(str(tmp_path), n_events=1, n_files=N)
    r = LUCiDSensorReader(root)
    assert len(r) == N
    for i in range(len(r)):
        r.read_event(i)
        assert r._h5data.n_open <= MAX_OPEN
    assert r._h5data.n_open == MAX_OPEN
    r.read_event(0)                               # reopens the evicted shard
    r.close()


def test_edepsim_step_reader_bounded(tmp_path):
    paths = []
    for j in range(N):
        p = str(tmp_path / f'edepsim_j{j:06d}-{j:06d}_step.h5')
        with h5py.File(p, 'w') as f:
            g = f.create_group('entry_000000')
            g.attrs['event_id'] = j
            g['positions'] = np.zeros((2, 3), np.float32)
            g['de'] = np.ones(2, np.float32)
            g['track_id'] = np.zeros(2, np.int32)
        paths.append(p)
    r = EdepSimStepReader(paths, include_physics=False)
    for j in range(N):
        assert r.read(j, 0, j)['energy'].shape == (2, 1)
        assert r._open.n_open <= MAX_OPEN
    assert r._open.n_open == MAX_OPEN
    r.close()


def test_pilarnet_bounded(tmp_path):
    from test_pilarnet_v3 import _make_pilarnet_h5
    from pimm_data.pilarnet import PILArNetH5Dataset
    d = tmp_path / 'foo_train'
    for i in range(N):
        _make_pilarnet_h5(str(tmp_path / f's{i}'), 'v3')
        src = tmp_path / f's{i}' / 'foo_train'
        d.mkdir(exist_ok=True)
        shutil.move(str(src / 'data.h5'), str(d / f'data_{i:02d}.h5'))
        shutil.move(str(src / 'data_points.npy'), str(d / f'data_{i:02d}_points.npy'))
    ds = PILArNetH5Dataset(data_root=str(tmp_path), split='train',
                           revision='v3', min_points=1, transform=[])
    assert len(ds) == N
    for i in range(N):
        ds.get_data(i)
        assert ds.h5data.n_open <= MAX_OPEN
    assert ds.h5data.n_open == MAX_OPEN
