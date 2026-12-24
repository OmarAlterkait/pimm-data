"""Cached per-shard metadata reader (Phase A / A1).

At construction, readers and the joint index read the same shard metadata
more than once (present events, ``event_id``s, config attrs). At doraemon
scale (hundreds of shards × 10–30 ms cold each on SDF) that redundancy is the
dominant ``__init__`` cost.

This memoizes the cheap metadata scan — ``n_events``, the present
event-number set, and the ``config`` attrs — keyed on ``(path, mtime,
size)`` so a rewritten file busts the cache (important for tests that edit a
fixture in place). A cache hit opens nothing. Only successful reads are
cached; an open failure propagates so the caller can fall back.
"""

import os
from collections import OrderedDict

import numpy as np
import h5py

# Event group names: LUCiD and optical write ``event_NNN``; dprod's files
# (doraemon) ``entry_NNNNNN``. In both the number is the group's position in
# the file; dprod keeps the event's identity in entry attributes and in
# ``/dprod/events``.
EVENT_PREFIXES = ('event_', 'entry_')
KEY_FMTS = {'event_': 'event_{:03d}', 'entry_': 'entry_{:06d}'}


def event_number(key):
    """Event number of an event/entry group name, or None for anything else."""
    for prefix in EVENT_PREFIXES:
        if key.startswith(prefix) and key[len(prefix):].isdigit():
            return int(key[len(prefix):])
    return None


def is_event_key(key):
    return event_number(key) is not None


def _dprod_table(f):
    """``/dprod/events`` (``event_id``, ``job_id``, ``job_event``) and the
    entry number of each row, or None without it.

    The rows must be in entry order (``order='file'``): row k is the k-th
    entry. The entry keys are always listed: skipped events leave gaps
    anywhere in the numbering, and no cheaper test tells a gap-free file
    from one with gaps. The entry count must equal the rows."""
    try:
        ev = f['dprod']['events']
        table = {c: ev[c][()].astype(np.int64) for c in ('event_id', 'job_id',
                                                         'job_event')}
    except KeyError:
        return None
    order = ev.attrs.get('order', b'')
    order = order.decode() if isinstance(order, bytes) else str(order)
    if order != 'file':
        raise ValueError(f"{f.filename}: /dprod/events order={order!r}; its "
                         "rows must be the entries in order (order='file')")
    n = len(table['event_id'])
    # dprod stamps the writer's own event groups: entry_NNNNNN (JAXTPC,
    # pysupera) or event_NNN (GOOP optical). One file uses one of them.
    keys = [k for k in f.keys() if is_event_key(k)]
    prefixes = sorted({p for p in EVENT_PREFIXES for k in keys
                       if k.startswith(p)})
    if len(prefixes) > 1:
        raise ValueError(f"{f.filename}: both {prefixes} event groups; a "
                         "dprod file has one kind")
    prefix = prefixes[0] if prefixes else 'entry_'
    entries = np.array(sorted(event_number(k) for k in keys), dtype=np.int64)
    if len(entries) != n:
        raise ValueError(f"{f.filename}: {len(entries)} {prefix}* groups, "
                         f"/dprod/events has {n} rows")
    table['entries'] = entries
    table['prefix'] = prefix
    return table


def _dprod_event_ids(f, present, prefix):
    """Campaign-unique ``event_id`` per present event, or None.

    ``/dprod/events`` row k is entry k when the file has no gaps (its length
    equals the entry count); otherwise each entry's own ``event_id`` attr is
    read. Returned as an array indexable by event number (-1 where absent)."""
    if 'dprod' not in f or 'events' not in f['dprod'] \
            or 'event_id' not in f['dprod']['events'] or not len(present):
        return None
    ids = np.full(int(present[-1]) + 1, -1, dtype=np.int64)
    table = f['dprod']['events']['event_id'][()].astype(np.int64)
    if len(table) == len(present) and present[-1] == len(present) - 1:
        ids[:] = table
        return ids
    for num in present:
        a = f[KEY_FMTS[prefix].format(int(num))].attrs
        if 'event_id' in a:
            ids[int(num)] = int(a['event_id'])
    return ids


_CACHE = {}


def read_shard_meta(path):
    """Return ``{n_events, present_events, config_attrs}`` for one shard.

    ``present_events`` is a sorted ``np.int64`` array of the event numbers
    actually present (gap-tolerant). Cached by ``(path, mtime_ns, size)``.
    The returned arrays/dicts are shared cache values — treat as read-only.
    """
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    with h5py.File(path, 'r', libver='latest', swmr=True) as f:
        cfg = f['config'] if 'config' in f else None
        config_attrs = dict(cfg.attrs) if cfg is not None else {}
        table = _dprod_table(f)
        if table is not None:
            # dprod: /dprod/events row k is the k-th entry; per event number
            # (-1 where an entry is missing)
            present = table.pop('entries')
            prefix = table.pop('prefix')
            size = int(present[-1]) + 1 if len(present) else 0
            for c in ('event_id', 'job_id', 'job_event'):
                a = np.full(size, -1, np.int64)
                a[present] = table[c]
                table[c] = a
            event_ids = table['event_id']
        else:
            keys = [k for k in f.keys() if is_event_key(k)]
            present = np.array(sorted(event_number(k) for k in keys),
                               dtype=np.int64)
            prefix = 'entry_' if any(k.startswith('entry_') for k in keys) \
                else 'event_'
            event_ids = _dprod_event_ids(f, present, prefix)
        # Per-file stable-identity vector (LUCiD / optical), if the writer
        # stamped it; indexable by event number. None when absent: the
        # identity then comes from global_event_offset + event_num, else the
        # bare event number. dprod files use event_ids instead.
        sei_vec = None
        if cfg is not None and 'source_event_idx' in cfg:
            sei_vec = cfg['source_event_idx'][()].astype(np.int64)
    meta = {
        'n_events': int(config_attrs.get('n_events', len(present))),
        'present_events': present,
        'key_fmt': KEY_FMTS[prefix],
        # Campaign-unique event id per event number (dprod), else None.
        'event_ids': event_ids,
        # dprod: the edep-sim job and its entry per event number, else None.
        'job_ids': table['job_id'] if table is not None else None,
        'job_events': table['job_event'] if table is not None else None,
        'config_attrs': config_attrs,
        'source_event_idx': sei_vec,
        # Identity inputs (F1): file_index is the intrinsic shard id (both
        # detectors); global_event_offset lets a shard-local per-event
        # source_event_idx be resolved without opening event groups.
        'global_event_offset': (int(config_attrs['global_event_offset'])
                                 if 'global_event_offset' in config_attrs
                                 else None),
        'file_index': (int(config_attrs['file_index'])
                       if 'file_index' in config_attrs else None),
    }
    _CACHE[key] = meta
    return meta


MAX_OPEN = 16


class EventFiles:
    """Lazy h5py handles for a reader's shards, at most ``max_open`` open.

    Positionally aligned with ``h5_files`` / ``indices``. A shard with no
    events (one that failed to open during the index build: a dangling
    symlink, a corrupt file) is ``None`` and never opened, so it cannot take
    the reader down (F17). A shard that contributes events but cannot be
    opened raises when first read. Handles open on first use; opening one
    more than ``max_open`` first closes the least recently used, so the
    memory held by open files (HDF5 metadata and chunk caches) stays bounded
    however many shards a pass reads (a campaign has thousands)."""

    def __init__(self, h5_files, indices=None, max_open=MAX_OPEN):
        if not isinstance(max_open, int) or max_open < 1:
            raise ValueError(f'EventFiles: max_open={max_open} must be an '
                             'int >= 1')
        self._paths = list(h5_files)
        indices = () if indices is None else indices
        self._empty = [i < len(indices) and len(indices[i]) == 0
                       for i in range(len(self._paths))]
        self.max_open = max_open
        self._open = OrderedDict()

    def __len__(self):
        return len(self._paths)

    def __getitem__(self, i):
        if self._empty[i]:
            return None
        f = self._open.get(i)
        if f is not None:
            self._open.move_to_end(i)
            return f
        if len(self._open) >= self.max_open:
            self._open.popitem(last=False)[1].close()
        f = self._open[i] = h5py.File(self._paths[i], 'r',
                                      libver='latest', swmr=True)
        return f

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    @property
    def n_open(self):
        return len(self._open)

    def close(self):
        for f in self._open.values():
            try:
                f.close()
            except Exception:
                pass
        self._open = OrderedDict()


def open_event_files(h5_files, indices):
    """Handles for a reader's shards (:class:`EventFiles`)."""
    return EventFiles(h5_files, indices)


def clear_cache():
    """Drop all memoized shard metadata (test isolation / freed handles)."""
    _CACHE.clear()
