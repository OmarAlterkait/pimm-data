"""
JAXTPCCorrReader — JAXTPC's corr files (``corr/``, format 4): truth only.

Per entry, ``volume_V/<plane>/group``: the volume group (1-based, as in
``step_deposit``) of each plane-local hits group (block j of the plane in the
hits file). It is the only link between hits and steps, and between planes;
the hits file itself numbers its groups per plane. Read only when
correspondence is asked for (labels, keypoints, ``sensor_group``).

Output: ``{'volume_V_<plane>': (G_plane,) int32}``, 0-based volume-local groups.
"""

import numpy as np

from ._base import ShardReaderBase


class JAXTPCCorrReader(ShardReaderBase):
    """Reads ``corr`` files.

    Parameters
    ----------
    files : str or list
        File globs / paths.
    planes : str or list
        ``'all'`` or plane labels (``['volume_0_U']``).
    """

    _MODALITY = 'corr'

    def __init__(self, files, planes='all'):
        self.files = files
        self.data_root = self.split = ''
        self.dataset_name = 'jaxtpc'
        self.planes = planes
        self._init_shards()

    def read_event(self, idx):
        f, event_key = self._locate_event(idx)
        out = {}
        for vk, vol in f[event_key].items():
            if not vk.startswith('volume_'):
                continue
            for pk, pg in vol.items():
                label = f'{vk}_{pk}'
                if self.planes != 'all' and label not in self.planes:
                    continue
                out[label] = pg['group'][()].astype(np.int32) - 1
        return out
