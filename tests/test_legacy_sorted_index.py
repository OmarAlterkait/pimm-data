"""Legacy index compatibility must never silently assign the wrong event."""
import h5py
import numpy as np
import pytest

from pimm_data._shard_meta import read_shard_meta


def _write(path, entries=(0, 1), order='sorted', problem=None):
    with h5py.File(path, 'w') as f:
        ev = f.create_group('dprod/events')
        ev.attrs['order'] = order
        ids = [10 + i for i in range(len(entries))]
        if problem == 'duplicate':
            ids = [10] * len(entries)
        for col, vals in (('event_id', ids), ('job_id', [2] * len(entries)),
                          ('job_event', list(range(len(entries))))):
            ev[col] = np.asarray(vals, dtype=np.int64)
        for i, entry in enumerate(entries):
            attrs = f.create_group(f'entry_{entry:06d}').attrs
            attrs['event_id'], attrs['job_id'], attrs['job_event'] = ids[i], 2, i
        if problem in ('event_id', 'job_id', 'job_event'):
            f[f'entry_{entries[0]:06d}'].attrs[problem] = 999
        elif problem == 'missing_attr':
            del f[f'entry_{entries[0]:06d}'].attrs['job_event']
        elif problem in ('length', 'shape'):
            del ev['job_event']
            ev['job_event'] = [0] if problem == 'length' else [[0, 1]]


@pytest.mark.parametrize('entries', [(), (0, 1), (0, 2), (2, 10)])
@pytest.mark.parametrize('order', ['sorted', np.bytes_('sorted')])
def test_legacy_index_preserves_entry_numbers(tmp_path, entries, order):
    path = tmp_path / 'legacy.h5'
    _write(path, entries, order)
    meta = read_shard_meta(str(path))
    np.testing.assert_array_equal(meta['present_events'], entries)
    np.testing.assert_array_equal(meta['event_ids'][list(entries)],
                                  np.arange(len(entries)) + 10)
    absent = np.ones(len(meta['event_ids']), dtype=bool)
    absent[list(entries)] = False
    assert (meta['event_ids'][absent] == -1).all()


@pytest.mark.parametrize('problem', ['duplicate', 'event_id', 'job_id',
                                    'job_event', 'missing_attr', 'length', 'shape'])
def test_legacy_index_rejects_ambiguous_identity(tmp_path, problem):
    path = tmp_path / 'bad.h5'
    _write(path, problem=problem)
    with pytest.raises(ValueError, match='legacy'):
        read_shard_meta(str(path))


def test_unknown_order_still_rejected(tmp_path):
    path = tmp_path / 'unknown.h5'
    _write(path, order='unknown')
    with pytest.raises(ValueError, match="order='file'"):
        read_shard_meta(str(path))
