"""Shared dataset-spec helpers for the loader profiling scripts.

Lets ``benchmark_loader.py`` and ``profile_loader.py`` target either the
LUCiD (``wc_*``) v3 dataset or the doraemon LArTPC production (a dprod
campaign's ``data/`` directory) through a single ``--dataset
{lucid,jaxtpc}`` flag, so the scripts share one code path per dataset
instead of hard-coding LUCiD.

What differs between the two datasets:

* **layout** — LUCiD shards are flat under each modality dir
  (``step/wc_step_*.h5``, ``split`` a subdir). The doraemon campaign keeps
  one file per task and modality (``jaxtpc_<ro>/<bucket>/jaxtpc_<ro>_<task>/
  {sensor,hits,step_deposit}/``) and one edep-sim step file per job; there
  ``split`` is the task pattern (``j000000-000004``) and the readout comes
  from ``DORAEMON_READOUT`` (default ``wire``).
* **modalities** — LUCiD has ``labl``; JAXTPC defaults to
  ``(step, sensor, hits)``.
* **stream schema** — the minimal "tensorize one stream" transform pulls
  different keys (LUCiD ``hits`` carries a bare ``time``; JAXTPC folds
  time into the 2-D wire ``coord`` and adds ``group``).
* **raw per-event read** — LUCiD events are flat column datasets; JAXTPC
  entries are nested ``volume_N[/plane]`` groups, so the raw-I/O baseline
  reads every dataset under the entry instead of a fixed list, and finds an
  event's steps in the step file of its edep-sim job by ``event_id``.

The raw-read workers are module-level (not closures) so
``multiprocessing.Pool`` can pickle them under the ``fork`` start method.
"""
import glob
import os

import h5py
import numpy as np

try:  # register blosc/zstd/lz4 HDF5 filters so those files are readable
    import hdf5plugin  # noqa: F401
except ImportError:
    pass


# --- default dataset locations -------------------------------------------
LUCID_DEFAULT_ROOT = '/sdf/data/neutrino/cjesus/DORAEMON/OLD/SK_like/config_000013'
JAXTPC_DEFAULT_ROOT = os.environ.get(
    'DORAEMON_ROOT',
    '/sdf/data/neutrino/omara/doraemon_campaigns/prod_doraemon_2026_f3_1M_v2/data')
JAXTPC_DEFAULT_SPLIT = 'j000000-000004'   # one task: 5 edep-sim jobs, 1,000 events
JAXTPC_READOUT = os.environ.get('DORAEMON_READOUT', 'wire')

DATASETS = ('lucid', 'jaxtpc')


def default_root(dataset):
    return JAXTPC_DEFAULT_ROOT if dataset == 'jaxtpc' else LUCID_DEFAULT_ROOT


def default_split(dataset):
    """LUCiD: subdirectory under each modality dir. JAXTPC: task pattern."""
    return JAXTPC_DEFAULT_SPLIT if dataset == 'jaxtpc' else ''


def default_modalities(dataset):
    if dataset == 'jaxtpc':
        return ('step', 'sensor', 'hits')
    return ('step', 'sensor', 'hits', 'labl')


def file_prefix(dataset):
    return 'wc'


def default_transform(dataset):
    """Minimal "extract one stream and tensorize" transform.

    This is the bare requirement for tensor-batched training; heavier
    augmentations are model-dependent and would conflate loader
    throughput with transform throughput. Both datasets collect the
    heaviest stream (``hits``) so the numbers are comparable.
    """
    if dataset == 'jaxtpc':
        # JAXTPC hits: coord is (wire, time) or (py, pz, time); time is not
        # a separate key. Its group ref needs the group part, so Collect both.
        return [dict(type='Collect', parts={
            'hits': dict(keys=['coord', 'energy', 'group'], feat_keys=['energy']),
            'group': dict(keys=['volume'], offset_keys_dict=dict(offset='volume')),
        })]
    return [dict(type='Collect', part='hits',
                 keys=['coord', 'energy', 'time'],
                 feat_keys=['energy', 'time'])]


def transform_variant(dataset, name):
    """Transform stacks that isolate the Collect / ToTensor ordering cost.

    All three collect the same heaviest stream (``hits``) from the nested
    ``{'step': {...}, 'sensor': {...}, 'hits': {...}}`` dict; they differ
    only in whether a global ``ToTensor`` runs, and on which side of
    ``Collect`` it sits:

      * ``loading_only``  — ``[Collect(hits)]``. The prior baseline.
        ``Collect`` already tensorizes the keys it keeps and drops the
        other streams, so this is the cheapest path.
      * ``collect_first`` — ``[Collect(hits), ToTensor]``. ``Collect`` drops
        ``step`` + ``sensor`` first, so the trailing global ``ToTensor``
        sees only the (already-tensorized) kept keys → every node is a
        no-op. This is the fix for the training config.
      * ``totensor_first`` — ``[ToTensor, Collect(hits)]``. The order the
        ``jaxtpc_seg`` training config uses: the global ``ToTensor``
        recurses the whole nested dict and tensorizes the ``step`` +
        ``sensor`` streams that ``Collect`` then discards. That recursion
        over the discarded streams is the wasted work the reorder removes.
    """
    base = default_transform(dataset)            # [Collect(...)]
    if name in ('loading_only', 'default'):
        return base
    if name == 'collect_first':
        return base + [dict(type='ToTensor')]
    if name == 'totensor_first':
        return [dict(type='ToTensor')] + base
    raise ValueError(f'unknown transform variant: {name!r} '
                     "(loading_only | collect_first | totensor_first)")


# --- dataset construction (imports torch/pimm_data lazily) ---------------
def build_dataset(dataset, data_root, split=None, modalities=None,
                  transform='default'):
    """Construct a LUCiDDataset or JAXTPCDataset with sensible defaults."""
    if transform == 'default':
        transform = default_transform(dataset)
    if modalities is None:
        modalities = default_modalities(dataset)
    if split is None:
        split = default_split(dataset)

    if dataset == 'jaxtpc':
        from pimm_data import JAXTPCDataset
        return JAXTPCDataset(
            data_root, JAXTPC_READOUT, tasks=split,
            modalities=tuple(modalities), transform=transform)
    from pimm_data import LUCiDDataset
    return LUCiDDataset(
        data_root=data_root, split=split, dataset_name='wc',
        modalities=tuple(modalities), transform=transform)


# --- raw-h5py file discovery ---------------------------------------------
def modality_files(dataset, data_root, modality, split=None):
    """Sorted shard list for one modality, honoring the split subdir.

    Tries ``<root>/<modality>/<split>/<prefix>_<modality>_*.h5`` first,
    then falls back to the flat ``<root>/<modality>/<prefix>_...`` layout.
    """
    if split is None:
        split = default_split(dataset)
    if dataset == 'jaxtpc':
        from pimm_data import production_files
        pats = production_files(data_root, JAXTPC_READOUT, tasks=split)[modality]
        pats = [pats] if isinstance(pats, str) else pats
        return sorted({f for pat in pats for f in glob.glob(pat)})
    prefix = file_prefix(dataset)
    bases = []
    if split:
        bases.append(os.path.join(data_root, modality, split))
    bases.append(os.path.join(data_root, modality))
    for base in bases:
        files = sorted(glob.glob(os.path.join(base, f'{prefix}_{modality}_*.h5')))
        if files:
            return files
    return []


# --- per-event raw reads (mirror what the readers touch) -----------------
# LUCiD: flat per-event column datasets. JAXTPC: nested volume_N[/plane]
# groups, read generically (the readers consume essentially every dataset
# under the event group, so reading them all is a faithful I/O ceiling).

_LUCID_STEP_KEYS = (
    'start_x', 'start_y', 'start_z', 'end_x', 'end_y', 'end_z',
    'dir_x', 'dir_y', 'dir_z', 'edep', 'time', 'track_idx',
    'beta_start', 'n_cherenkov', 'contained',
)


def _read_event_group_all(evt):
    """Recursively read every dataset under an event group; return nbytes."""
    total = {'n': 0}

    def _visit(_name, obj):
        if isinstance(obj, h5py.Dataset):
            arr = obj[()] if obj.shape == () else obj[:]
            total['n'] += getattr(arr, 'nbytes', 0)

    evt.visititems(_visit)
    return total['n']


def read_event_step(dataset, f, event_key):
    """Read one event's step arrays from an open step file. Returns nbytes."""
    if event_key not in f:
        return 0
    evt = f[event_key]
    if dataset == 'jaxtpc':
        return _read_event_group_all(evt)
    nbytes = 0
    for key in _LUCID_STEP_KEYS:
        if key in evt:
            arr = evt[key][:]
            nbytes += arr.nbytes
    return nbytes


def n_events_in(path):
    with h5py.File(path, 'r', libver='latest', swmr=True) as f:
        if 'dprod' in f:                 # doraemon: one row per entry
            return len(f['dprod/events/event_id'])
        return int(f['config'].attrs['n_events'])


def _event_key(f, i):
    """Event group name of the i-th event: ``entry_NNNNNN`` (doraemon) or
    ``event_NNN`` (LUCiD)."""
    return f'entry_{i:06d}' if 'dprod' in f else f'event_{i:03d}'


def per_event_step_read(args):
    """Picklable Pool/Thread worker: read ``n`` step events from one shard.

    ``args = (dataset, file_path, start, n)``. Returns
    ``(elapsed_s, n_events, bytes_read)``.
    """
    import time
    dataset, file_path, start, n = args
    bytes_read = 0
    n_in_file = n_events_in(file_path)
    with h5py.File(file_path, 'r', libver='latest', swmr=True) as f:
        t0 = time.perf_counter()
        for i in range(n):
            ek = _event_key(f, (start + i) % n_in_file)
            bytes_read += read_event_step(dataset, f, ek)
        elapsed = time.perf_counter() - t0
    return elapsed, n, bytes_read


# --- per-modality reader construction (profile_loader.py) ----------------
def build_readers(dataset, data_root, split=None, modalities=None):
    """Build + open one reader per modality. Returns list of (name, reader).

    LUCiD readers take (data_root, split, dataset_name); the doraemon ones
    take their files (:func:`pimm_data.production_files`). A doraemon step is
    found by ``event_id``, so its reader is timed through the task's
    ``step_deposit`` index (:class:`_StepByIndex`).
    """
    if split is None:
        split = default_split(dataset)
    if modalities is None:
        modalities = default_modalities(dataset)
    name = file_prefix(dataset)

    if dataset == 'jaxtpc':
        return _build_doraemon_readers(data_root, split, modalities)
    else:
        from pimm_data.readers.lucid_step import LUCiDStepReader
        from pimm_data.readers.lucid_sensor import LUCiDSensorReader
        from pimm_data.readers.lucid_hits import LUCiDHitsReader
        from pimm_data.readers.lucid_labl import LUCiDLablReader
        classes = {'step': LUCiDStepReader, 'sensor': LUCiDSensorReader,
                   'hits': LUCiDHitsReader, 'labl': LUCiDLablReader}

    readers = []
    for m in modalities:
        if m not in classes:
            continue
        r = classes[m](data_root=os.path.join(data_root, m), split=split,
                       dataset_name=name)
        r.h5py_worker_init()
        readers.append((m, r))
    return readers


class _StepByIndex:
    """A doraemon step reader addressed by the task's event index: the
    ``step_deposit`` entry names the edep-sim job and entry of its steps."""

    def __init__(self, step, step_deposit):
        self.step, self.index = step, step_deposit

    def __len__(self):
        return len(self.index)

    def read_event(self, idx):
        fi, num = self.index.locate(idx)
        m = self.index._shard_meta(fi)
        return self.step.read(m['job_ids'][num], m['job_events'][num],
                              m['event_ids'][num])

    def h5py_worker_init(self):
        self.index.h5py_worker_init()


def _build_doraemon_readers(data_root, tasks, modalities):
    from pimm_data import production_files
    from pimm_data.readers import (EdepSimStepReader, JAXTPCStepDepositReader,
                                   JAXTPCSensorReader, JAXTPCHitsReader)
    files = production_files(data_root, JAXTPC_READOUT, tasks=tasks)
    readers = []
    for m in modalities:
        if m == 'step':
            r = _StepByIndex(EdepSimStepReader(files['step']),
                             JAXTPCStepDepositReader(files['step_deposit']))
        elif m == 'sensor':
            r = JAXTPCSensorReader(files['sensor'], JAXTPC_READOUT)
        elif m == 'hits':
            r = JAXTPCHitsReader(files['hits'], JAXTPC_READOUT)
        else:
            continue
        r.h5py_worker_init()
        readers.append((m, r))
    return readers


# --- multi-modality raw-h5py baseline (profile_loader.py) ----------------
_LUCID_SENSOR_KEYS = ('sensor_idx', 'PE', 'T')
_LUCID_HITS_KEYS = ('sensor_idx', 'particle_idx', 'PE', 'T')


def _read_lucid_labl_event(evt):
    """Mirror LUCiDLablReader's per-event reads. Returns nbytes."""
    nbytes = 0
    if 'per_event' in evt:
        pe = evt['per_event']
        for k in ('t0', 'contained'):
            if k in pe:
                nbytes += np.asarray(pe[k][()]).nbytes
    if 'per_particle' in evt:
        pp = evt['per_particle']
        for k in ('category', 'contained', 'genealogy_data',
                  'genealogy_offsets', 'ext_genealogy_data',
                  'ext_genealogy_offsets'):
            if k in pp:
                nbytes += pp[k][:].nbytes
    if 'per_track' in evt:
        pt = evt['per_track']
        for k in ('track_id', 'pdg', 'parent_id', 'particle_idx',
                  'ancestor', 'interaction', 'initial_energy', 'n_cherenkov'):
            if k in pt:
                nbytes += pt[k][:].nbytes
    return nbytes


def _read_event_modality(dataset, f, event_key, modality):
    """nbytes read for one event of one modality from an open file."""
    if event_key not in f:
        return 0
    evt = f[event_key]
    if dataset == 'jaxtpc':
        return _read_event_group_all(evt)
    # LUCiD: curated per-modality columns (verbatim from the original
    # profile_loader baseline, so documented numbers are reproduced).
    if modality == 'step':
        return read_event_step(dataset, f, event_key)
    keys = {'sensor': _LUCID_SENSOR_KEYS, 'hits': _LUCID_HITS_KEYS}.get(modality)
    if keys is not None:
        return sum(evt[k][:].nbytes for k in keys if k in evt)
    if modality == 'labl':
        return _read_lucid_labl_event(evt)
    return 0


def raw_reader(dataset, data_root, split=None, modalities=None):
    """Build a raw-h5py per-event reader over all loaded modalities.

    Establishes the pure-I/O ceiling: opens every shard once, indexes by
    the step (canonical) modality's per-shard event counts, and on each
    ``read(idx)`` touches the same datasets the readers consume.

    Returns ``(read_fn, close_fn, n_total_events)``.
    """
    if split is None:
        split = default_split(dataset)
    if modalities is None:
        modalities = default_modalities(dataset)
    if dataset == 'jaxtpc':
        return _doraemon_raw_reader(data_root, split, modalities)
    # step is the canonical index source; fall back to the first modality.
    index_mod = 'step' if 'step' in modalities else modalities[0]

    files = {m: modality_files(dataset, data_root, m, split=split)
             for m in modalities}
    assert files[index_mod], (
        f'no {index_mod} shards under {data_root} (split={split!r})')

    counts = [n_events_in(p) for p in files[index_mod]]
    cumlens = np.cumsum(counts)
    handles = {m: [h5py.File(p, 'r', libver='latest', swmr=True)
                   for p in files[m]] for m in modalities}

    def locate(idx):
        i = int(np.searchsorted(cumlens, idx, side='right'))
        local = idx - (int(cumlens[i - 1]) if i > 0 else 0)
        return i, f'event_{local:03d}'

    def read(idx):
        fi, ek = locate(idx)
        for m in modalities:
            if fi < len(handles[m]):
                _read_event_modality(dataset, handles[m][fi], ek, m)

    def close():
        for hs in handles.values():
            for fh in hs:
                fh.close()

    return read, close, int(cumlens[-1])


def _doraemon_raw_reader(data_root, tasks, modalities):
    """Raw h5py over a doraemon task set: the task files index the events
    (``entry_NNNNNN``, one per event, in the same order in every task
    file); an event's steps are the entry of its ``event_id`` in the step
    file of its edep-sim job."""
    task_mods = [m for m in ('step_deposit', 'sensor', 'hits')
                 if m in modalities or (m == 'step_deposit' and 'step' in modalities)]
    files = {m: modality_files('jaxtpc', data_root, m, split=tasks)
             for m in task_mods}
    index_mod = task_mods[0]
    assert files[index_mod], f'no {index_mod} files under {data_root} ({tasks!r})'
    counts = [n_events_in(p) for p in files[index_mod]]
    cumlens = np.cumsum(counts)
    handles = {m: [h5py.File(p, 'r', libver='latest', swmr=True)
                   for p in files[m]] for m in task_mods}
    step_at = {}
    step_handles = []
    if 'step' in modalities:
        for p in modality_files('jaxtpc', data_root, 'step', split=tasks):
            fh = h5py.File(p, 'r', libver='latest', swmr=True)
            step_handles.append(fh)
            for k, e in enumerate(fh['dprod/events/event_id'][()]):
                step_at[int(e)] = (fh, f'entry_{k:06d}')

    def read(idx):
        fi = int(np.searchsorted(cumlens, idx, side='right'))
        local = idx - (int(cumlens[fi - 1]) if fi > 0 else 0)
        ek = f'entry_{local:06d}'
        for m in task_mods:
            _read_event_group_all(handles[m][fi][ek])
        if step_at:
            eid = int(handles[index_mod][fi]['dprod/events/event_id'][local])
            fh, sk = step_at[eid]
            _read_event_group_all(fh[sk])

    def close():
        for fh in [h for hs in handles.values() for h in hs] + step_handles:
            fh.close()

    return read, close, int(cumlens[-1])
