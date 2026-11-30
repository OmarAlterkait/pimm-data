"""
JAXTPCStepDepositReader — the readout simulation's view of the step file
(JAXTPC format 3, ``step_deposit/``).

Per entry and ``volume_V``, rows are the steps inside volume V in step-file
order:

``step_index`` uint32  step-file row, as differences (the cumulative sum
                       gives the rows, increasing)
``charge``     float32 electrons after recombination, before drift
``photons``    float32 scintillation photons
``group_runs`` uint16  group g (1-based, the id hits and the label use) is
                       run g-1 of consecutive rows
``in_window``  uint8   bit p: the charge reaches plane p inside the readout
                       window

Output, per volume ``v``: ``{v: {'rows', 'group' (0-based, volume-local),
'n_groups', 'charge', 'photons', 'in_window'}}``. The file is not
self-contained: the rows index the edep-sim step file of the same entry.
"""

import numpy as np

from ._base import ShardReaderBase


class JAXTPCStepDepositReader(ShardReaderBase):
    """Reads ``step_deposit`` files (one per readout).

    Parameters
    ----------
    data_root, split, dataset_name, files : as every shard reader.
    volume : int or None
        Read only this volume.
    """

    _MODALITY = 'step_deposit'

    def __init__(self, data_root, split='train', dataset_name='sim',
                 volume=None, files=None):
        self.data_root = data_root
        self.files = files
        self.split = split
        self.dataset_name = dataset_name
        self.volume = volume
        self._init_shards()

    def read_event(self, idx):
        f, event_key = self._locate_event(idx)
        evt = f[event_key]
        out = {}
        for vk, vg in evt.items():
            if not vk.startswith('volume_'):
                continue
            v = int(vk[len('volume_'):])
            if self.volume is not None and v != self.volume:
                continue
            rows = np.cumsum(vg['step_index'][()].astype(np.int64))
            runs = vg['group_runs'][()].astype(np.int64)
            n = len(rows)
            if int(runs.sum()) != n:
                raise ValueError(f'{vg.name}: group_runs cover {int(runs.sum())} '
                                 f'rows, the volume has {n}')
            if n > 1 and not (np.diff(rows) > 0).all():
                raise ValueError(f'{vg.name}: step_index rows not increasing')
            d = dict(rows=rows,
                     group=np.repeat(np.arange(len(runs), dtype=np.int32), runs),
                     n_groups=len(runs))
            for k in ('charge', 'photons'):
                if k in vg:
                    d[k] = vg[k][()].astype(np.float32)
            if 'in_window' in vg:
                d['in_window'] = vg['in_window'][()].astype(np.uint8)
            for k in ('charge', 'photons', 'in_window'):
                if k in d and len(d[k]) != n:
                    raise ValueError(f'{vg.name}: {len(d[k])} {k}, {n} steps')
            out[v] = d
        return out
