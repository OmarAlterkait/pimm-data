"""
EdepSimStepReader — edep-sim's step files (``edepsim_j<job>-<job>_step.h5``,
one per edep-sim job).

Per entry, every Geant4 step of the event, flat:

``positions`` float32 (N, 3) mm    ``de`` MeV      ``dx`` mm
``theta``, ``phi``                 ``t`` ns        ``p`` MeV/c
``track_id`` the particle's row in the edep-sim mctruth file

The readouts share them. A JAXTPC / pysupera task merges several jobs, and
each of its entries names its edep-sim job and the entry in that job's file
(``/dprod/events`` ``job_id``, ``job_event``), so an event's steps are read
from there: no step file is opened until an event of its job is read. The
entry's own ``event_id`` is checked on read.
"""

import os
import re

import h5py
import numpy as np

_JOBS = re.compile(r'j(\d{6})-(\d{6})')


class EdepSimStepReader:
    """Reads edep-sim step files by ``(job_id, job_event)``.

    Parameters
    ----------
    files : list
        Step file paths (:func:`pimm_data.production_files` lists them); each
        name carries its job range (``edepsim_j000002-000002_step.h5``).
    include_physics : bool
        Also read ``dx``, ``theta``, ``phi``, ``p`` and ``t0_us``.
    """

    def __init__(self, files, include_physics=True):
        self.h5_files = sorted(files)
        self.include_physics = include_physics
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
        must be campaign event ``event_id``."""
        try:
            fi = self._file_of_job[int(job_id)]
        except KeyError:
            raise KeyError(f'edep-sim job {int(job_id)}: no step file') from None
        evt = self._file(fi)[f'entry_{int(job_event):06d}']
        if int(evt.attrs['event_id']) != int(event_id):
            raise ValueError(f'{evt.name} of {self.h5_files[fi]}: event_id '
                             f'{int(evt.attrs["event_id"])}, expected '
                             f'{int(event_id)}')
        d = {'coord': evt['positions'][()].astype(np.float32).reshape(-1, 3),
             'energy': evt['de'][()].astype(np.float32)[:, None],
             'track_id': evt['track_id'][()].astype(np.int32)[:, None]}
        if self.include_physics:
            for key in ('dx', 'theta', 'phi', 'p'):
                d[key] = evt[key][()].astype(np.float32)[:, None]
            d['t0_us'] = (evt['t'][()].astype(np.float64) / 1000.0) \
                .astype(np.float32)[:, None]
        return d

    def _file(self, fi):
        """The open handle of file ``fi``, opened on first use in this
        process (handles are not shared across a fork)."""
        if self._pid != os.getpid():
            self._open, self._pid = {}, os.getpid()
        f = self._open.get(fi)
        if f is None:
            f = self._open[fi] = h5py.File(self.h5_files[fi], 'r',
                                           libver='latest', swmr=True)
        return f

    def close(self):
        for f in self._open.values():
            try:
                f.close()
            except Exception:
                pass
        self._open = {}
