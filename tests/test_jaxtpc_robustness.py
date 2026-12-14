"""Robustness of the production readers against real production traits:

- output written with a blosc codec (the production default) must decode
  through the readers — guards the ``import hdf5plugin`` registration.
- a missing entry (gap) is indexed around, and the dataset refuses an event
  present in some modalities and not others unless ``allow_partial``.
- a dangling shard path contributes no events and is never opened.
"""
import os

import h5py
import numpy as np
import pytest

from pimm_data import JAXTPCDataset, production_files
from pimm_data.testing import make_production_sample
from pimm_data.readers.edepsim_step import EdepSimStepReader
from pimm_data.readers.jaxtpc_hits import JAXTPCHitsReader

hdf5plugin = pytest.importorskip('hdf5plugin')


def _reencode(src, dst, comp):
    """Copy an HDF5 file, re-encoding array datasets with ``comp`` kwargs."""
    with h5py.File(src, 'r') as fs, h5py.File(dst, 'w') as fd:
        for k, v in fs.attrs.items():
            fd.attrs[k] = v

        def visit(name, obj):
            if isinstance(obj, h5py.Group):
                g = fd.require_group(name)
                for k, v in obj.attrs.items():
                    g.attrs[k] = v
            else:
                kw = comp if (obj.ndim >= 1 and obj.nbytes >= 64) else {}
                d = fd.create_dataset(name, data=obj[()], **kw)
                for k, v in obj.attrs.items():
                    d.attrs[k] = v

        fs.visititems(visit)


def _files(root, m):
    return production_files(root, 'wire')[m]


def test_readers_read_blosc_compressed(tmp_path):
    """Readers decode blosc-zstd output identically to uncompressed."""
    root = make_production_sample(str(tmp_path / 'u'), 'wire', n_tasks=1)
    blosc = dict(hdf5plugin.Blosc(cname='zstd', clevel=4,
                                  shuffle=hdf5plugin.Blosc.SHUFFLE))
    step = _files(root, 'step')[0]
    hits = _files(root, 'hits')[0]
    bstep, bhits = str(tmp_path / 'step.h5'), str(tmp_path / 'hits.h5')
    _reencode(step, bstep, blosc)
    _reencode(hits, bhits, blosc)

    with h5py.File(step, 'r') as f:
        e0 = f['entry_000000'].attrs
        job, je, eid = int(e0['job_id']), int(e0['job_event']), int(e0['event_id'])
    a = EdepSimStepReader([step])
    b = EdepSimStepReader([str(tmp_path / f'blosc_j{job:06d}-{job:06d}_step.h5')])
    import shutil
    shutil.copy(bstep, b.h5_files[0])
    np.testing.assert_allclose(b.read(job, je, eid)['coord'],
                               a.read(job, je, eid)['coord'])
    a, b = JAXTPCHitsReader(hits, 'wire'), JAXTPCHitsReader(bhits, 'wire')
    x, y = a.read_event(0), b.read_event(0)
    assert x.keys() == y.keys()
    for p in x:
        assert x[p].keys() == y[p].keys()
        for c in x[p]:
            np.testing.assert_array_equal(x[p][c], y[p][c])


def _drop_entry(path, k):
    """Remove entry k and its /dprod/events row: an event the writer skipped."""
    with h5py.File(path, 'r+') as f:
        del f[f'entry_{k:06d}']
        ev = f['dprod/events']
        for c in list(ev):
            a = np.delete(ev[c][()], k)
            del ev[c]
            ev.create_dataset(c, data=a)


def test_hits_reader_tolerates_missing_entry(tmp_path):
    """A missing entry (gap) is skipped, not arange'd into a KeyError."""
    root = make_production_sample(str(tmp_path), 'wire', n_tasks=1)
    path = _files(root, 'hits')[0]
    _drop_entry(path, 1)
    r = JAXTPCHitsReader(path, 'wire')
    assert len(r) == 2
    assert r.indices[0].tolist() == [0, 2]
    r.read_event(0)
    r.read_event(1)                          # entry_000002


def test_dataset_refuses_an_event_missing_from_one_modality(tmp_path):
    root = make_production_sample(str(tmp_path), 'wire', n_tasks=2)
    _drop_entry(_files(root, 'hits')[0], 1)
    with pytest.raises(ValueError, match='allow_partial'):
        JAXTPCDataset(root, 'wire', modalities=('step', 'hits'))
    ds = JAXTPCDataset(root, 'wire', modalities=('step', 'hits'),
                       allow_partial=True, labels='segment_motif')
    assert len(ds) == 5
    for i in range(len(ds)):
        d = ds.get_data(i)
        assert d['hits']['group'].max() < len(d['group']['volume'])


def test_dataset_refuses_a_task_missing_a_file(tmp_path):
    root = make_production_sample(str(tmp_path), 'wire', n_tasks=2)
    os.remove(_files(root, 'hits')[1])
    with pytest.raises(ValueError, match='allow_partial'):
        JAXTPCDataset(root, 'wire', modalities=('step', 'hits'))
    assert len(JAXTPCDataset(root, 'wire', modalities=('step', 'hits'),
                             allow_partial=True)) == 3


def test_reader_tolerates_dangling_shard(tmp_path):
    """F17: a globbed-but-unopenable shard (a symlink to a vanished source)
    contributes no events and must NOT crash worker init."""
    root = make_production_sample(str(tmp_path), 'wire', n_tasks=3)
    files = _files(root, 'hits')
    victim = files[1]
    os.remove(victim)
    os.symlink(os.path.join(os.path.dirname(victim), 'vanished.h5'), victim)
    r = JAXTPCHitsReader(files, 'wire')
    assert len(r.indices) == 3 and len(r.indices[1]) == 0
    assert len(r) == 6
    for i in range(len(r)):
        r.read_event(i)
    assert r._h5data[1] is None


def test_format_3_files_are_refused(tmp_path):
    """Format 3 (steps and groups ordered by particle) is no longer read."""
    root = make_production_sample(str(tmp_path), 'wire', n_tasks=1)
    with h5py.File(_files(root, 'hits')[0], 'r+') as f:
        f['config'].attrs['format_version'] = 3
    with pytest.raises(ValueError, match='format_version 3.*migrate_f3'):
        JAXTPCDataset(root, 'wire', modalities=('hits',))
    root = make_production_sample(str(tmp_path / 'b'), 'wire', n_tasks=1)
    step = production_files(root, 'wire')['step'][0]
    with h5py.File(step, 'r+') as f:
        f['schema'].attrs['format_version'] = 3
    with pytest.raises(ValueError, match='format_version 3.*migrate_f3'):
        JAXTPCDataset(root, 'wire', modalities=('step',)).get_data(0)
