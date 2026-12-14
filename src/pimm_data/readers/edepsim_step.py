"""
EdepSimStepReader — edep-sim's step files (``edepsim_j<job>-<job>_step.h5``,
one per edep-sim job; HDF5 ``format_version`` 4).

Per entry, every Geant4 step of the event, flat, in position order:

``positions`` float32 (N, 3) mm    ``de`` MeV      ``dx`` mm
``theta``, ``phi``                 ``t`` ns

The step file carries no particle identity: neither a column nor the row order
says which particle made a step. That truth is in the job's mctruth file beside
it (``..._mctruth.h5``), per step in Geant4 order (``steps/``): ``track_id``
(the particle's row in mctruth), ``p`` (|momentum| at the start of the step,
MeV/c) and ``step_row`` (the step's row in the step file). With ``truth=True``
the reader adds ``track_id`` and ``p`` to each step through ``step_row``: truth,
for labels and checks, never a model input.

The readouts share these files. A JAXTPC / pysupera task merges several jobs,
and each of its entries names its edep-sim job and the entry in that job's file
(``/dprod/events`` ``job_id``, ``job_event``), so an event's steps are read
from there: no step file is opened until an event of its job is read. The
entry's own ``event_id`` is checked on read.
"""

import os
import re

import h5py
import numpy as np

_JOBS = re.compile(r'j(\d{6})-(\d{6})')

#: the edep-sim HDF5 format these files must have
FORMAT_VERSION = 4


def mctruth_path(step_path):
    """The mctruth file beside a step file (``X_step.h5`` -> ``X_mctruth.h5``)."""
    if not step_path.endswith('_step.h5'):
        raise ValueError(f'{step_path}: not an edep-sim step file name (*_step.h5)')
    return step_path[:-len('_step.h5')] + '_mctruth.h5'


class EdepSimStepReader:
    """Reads edep-sim step files by ``(job_id, job_event)``.

    Parameters
    ----------
    files : list
        Step file paths (:func:`pimm_data.production_files` lists them); each
        name carries its job range (``edepsim_j000002-000002_step.h5``).
    include_physics : bool
        Also read ``dx``, ``theta``, ``phi`` and ``t0_us``.
    truth : bool
        Also read each step's ``track_id`` and ``p`` from the mctruth file
        beside its step file (truth, not a model input).
    """

    def __init__(self, files, include_physics=True, truth=False):
        self.h5_files = sorted(files)
        self.include_physics = include_physics
        self.truth = truth
        self._file_of_job = {}
        for i, p in enumerate(self.h5_files):
            m = _JOBS.findall(os.path.basename(p))
            if not m:
                raise ValueError(f'{p}: no job range (jNNNNNN-NNNNNN) in the name')
            for job in range(int(m[-1][0]), int(m[-1][1]) + 1):
                if job in self._file_of_job:
                    raise ValueError(f'edep-sim job {job} in two step files: '
                                     f'{self.h5_files[self._file_of_job[job]]}, {p}')
                self._file_of_job[job] = i
        self._open, self._pid = {}, None

    def has_jobs(self, job_ids):
        """Boolean mask: which ``job_ids`` some step file holds."""
        return np.isin(np.asarray(job_ids), list(self._file_of_job))

    def read(self, job_id, job_event, event_id):
        """The steps of entry ``job_event`` of job ``job_id``'s file, which
        must be campaign event ``event_id``, in step-file order."""
        try:
            fi = self._file_of_job[int(job_id)]
        except KeyError:
            raise KeyError(f'edep-sim job {int(job_id)}: no step file') from None
        key = f'entry_{int(job_event):06d}'
        step, truth = self._file(fi)
        evt = step[key]
        if int(evt.attrs['event_id']) != int(event_id):
            raise ValueError(f'{evt.name} of {self.h5_files[fi]}: event_id '
                             f'{int(evt.attrs["event_id"])}, expected '
                             f'{int(event_id)}')
        d = {'coord': evt['positions'][()].astype(np.float32).reshape(-1, 3),
             'energy': evt['de'][()].astype(np.float32)[:, None]}
        if self.include_physics:
            for col in ('dx', 'theta', 'phi'):
                d[col] = evt[col][()].astype(np.float32)[:, None]
            d['t0_us'] = (evt['t'][()].astype(np.float64) / 1000.0) \
                .astype(np.float32)[:, None]
        if self.truth:
            s = truth[key]['steps']
            row = s['step_row'][()].astype(np.int64)
            n = len(d['coord'])
            if len(row) != n:
                raise ValueError(f'{key}: mctruth steps/step_row has {len(row)} rows, '
                                 f'the step file {n}')
            tid = np.empty(n, np.int32)
            p = np.empty(n, np.float32)
            tid[row] = s['track_id'][()]
            p[row] = s['p'][()]
            d['track_id'], d['p'] = tid[:, None], p[:, None]
        return d

    def _file(self, fi):
        """The open (step, mctruth or None) handles of file ``fi``, opened on
        first use in this process (handles are not shared across a fork)."""
        if self._pid != os.getpid():
            self._open, self._pid = {}, os.getpid()
        h = self._open.get(fi)
        if h is None:
            path = self.h5_files[fi]
            step = h5py.File(path, 'r', libver='latest', swmr=True)
            v = step['schema'].attrs.get('format_version') if 'schema' in step else None
            if v is None or int(v) != FORMAT_VERSION:
                step.close()
                raise ValueError(
                    f'{path}: edep-sim format_version {v}, pimm-data reads '
                    f'{FORMAT_VERSION} (rewrite format-3 productions with JAXTPC '
                    f'production/migrate_f3.py)')
            truth = (h5py.File(mctruth_path(path), 'r', libver='latest', swmr=True)
                     if self.truth else None)
            h = self._open[fi] = (step, truth)
        return h

    def close(self):
        for hs in self._open.values():
            for f in hs:
                try:
                    if f is not None:
                        f.close()
                except Exception:
                    pass
        self._open = {}
