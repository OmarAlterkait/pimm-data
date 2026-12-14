"""
JAXTPCStepDepositReader — the readout simulation's view of the step file
(JAXTPC ``step_deposit/``, format 4).

Per entry and ``volume_V``, rows are the steps inside volume V in step-file
order (position order):

``step_index`` uint32  step-file row, as differences (the cumulative sum
                       gives the rows, increasing)
``charge``     float32 electrons after recombination, before drift
``photons``    float32 scintillation photons
``group``      uint    each row's group, 1..``n_groups`` (attr), numbered by
                       first row (the ids the label uses; hits reach them
                       through the corr file)
``in_window``  uint8   bit p: the charge reaches plane p inside the readout
                       window

Output, per volume ``v``: ``{v: {'rows', 'group' (0-based, volume-local),
'n_groups', 'charge', 'photons', 'in_window'}}``. The rows index the edep-sim
step file's entry of the same ``event_id``.
"""

import numpy as np

from ._base import ShardReaderBase


class JAXTPCStepDepositReader(ShardReaderBase):
    """Reads ``step_deposit`` files (one per readout task).

    Parameters
    ----------
    files : str or list
        File globs / paths.
    volume : int or None
        Read only this volume.
    """

    _MODALITY = 'step_deposit'

    def __init__(self, files, volume=None):
        self.files = files
        self.data_root = self.split = ''
        self.dataset_name = 'jaxtpc'
        self.volume = volume
        self._init_shards()

    def group_counts(self, idx):
        """``{volume: number of groups}`` of an event, from ``n_groups``
        alone (the authority on a volume's groups, hits or not)."""
        f, event_key = self._locate_event(idx)
        return {int(vk[len('volume_'):]): int(vg.attrs['n_groups'])
                for vk, vg in f[event_key].items()
                if vk.startswith('volume_') and (
                    self.volume is None or vk == f'volume_{self.volume}')}

    def read_event(self, idx):
        f, event_key = self._locate_event(idx)
        out = {}
        for vk, vg in f[event_key].items():
            if not vk.startswith('volume_'):
                continue
            v = int(vk[len('volume_'):])
            if self.volume is not None and v != self.volume:
                continue
            rows = np.cumsum(vg['step_index'][()].astype(np.int64))
            n = len(rows)
            if n != int(vg.attrs['n_steps']):
                raise ValueError(f'{vg.name}: {n} steps, n_steps '
                                 f'{int(vg.attrs["n_steps"])}')
            if n > 1 and not (np.diff(rows) > 0).all():
                raise ValueError(f'{vg.name}: step_index rows not increasing')
            n_groups = int(vg.attrs['n_groups'])
            group = vg['group'][()].astype(np.int32) - 1
            if len(group) != n or (n and (group.min() < 0 or group.max() >= n_groups)):
                raise ValueError(f'{vg.name}: group outside 1..{n_groups} '
                                 f'or not one per row')
            d = dict(rows=rows,
                     group=group,
                     n_groups=n_groups,
                     charge=vg['charge'][()].astype(np.float32),
                     photons=vg['photons'][()].astype(np.float32),
                     in_window=vg['in_window'][()].astype(np.uint8))
            for k in ('charge', 'photons', 'in_window'):
                if len(d[k]) != n:
                    raise ValueError(f'{vg.name}: {len(d[k])} {k}, {n} steps')
            out[v] = d
        return out

