"""
JAXTPCHitsReader — JAXTPC's hits (``hits/``, format 4): the readout
decomposed by group.

Per entry, ``volume_V/<plane>`` (``U``, ``V``, ``Y`` or ``Pixel``), one block
per group of the plane, numbered per plane: block j is the plane's group j.
Only the corr file (truth, :mod:`.jaxtpc_corr`) says which volume group (the
``step_deposit`` and label id) a block is.

``group_sizes``        uint16  cells per block
``group_center_<c>``   int16   the block's largest-|q| cell
``offset_<c>``         int8/16 per cell, from its block's centre
``charge``             int32   per cell, in units of attr ``scale_factor``
                               (threshold / 16); attr ``units``: wire
                               ``electron``, pixel ``electron/us``

``<c>`` is ``wire``, ``time`` (wire) or ``py``, ``pz``, ``time`` (pixel).
Output: ``{'volume_V_<plane>': {<c>..., 'plane_group', 'charge'}}``,
``plane_group`` the cell's block (0-based, per plane).
"""

import numpy as np

from ._base import ShardReaderBase

COORDS = {'wire': ('wire', 'time'), 'pixel': ('py', 'pz', 'time')}
WIRE_PLANES = ('U', 'V', 'Y')


class JAXTPCHitsReader(ShardReaderBase):
    """Reads ``hits`` files.

    Parameters
    ----------
    files : str or list
        File globs / paths.
    readout : str
        ``'wire'`` or ``'pixel'``.
    planes : str or list
        ``'all'`` or plane labels (``['volume_0_U']``).
    """

    _MODALITY = 'hits'

    def __init__(self, files, readout, planes='all'):
        self.files = files
        self.data_root = self.split = ''
        self.dataset_name = 'jaxtpc'
        self.readout_type = readout
        self.planes = planes
        self._init_shards()

    @staticmethod
    def decode_plane(g, coords):
        """cell = repeat(group_center, group_sizes) + offset; charge =
        charge * scale_factor. Returns ``(*coords, plane_group, charge)``,
        ``plane_group`` the cell's block (0-based)."""
        sizes = g['group_sizes'][:].astype(np.int64)
        out = []
        for c in coords:
            a = np.repeat(g[f'group_center_{c}'][:].astype(np.int32), sizes)
            a += g[f'offset_{c}'][:]
            out.append(a)
        gids = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        ch = g['charge']
        charge = ch[:].astype(np.float32)
        charge *= np.float32(ch.attrs['scale_factor'])
        if len(charge) != int(sizes.sum()):
            raise ValueError(f'{g.name}: {len(charge)} cells, group_sizes '
                             f'sum to {int(sizes.sum())}')
        return (*out, gids, charge)

    def read_event(self, idx):
        f, event_key = self._locate_event(idx)
        coords = COORDS[self.readout_type]
        out = {}
        for vk, vol in f[event_key].items():
            if not vk.startswith('volume_'):
                continue
            for pk, pg in vol.items():
                label = f'{vk}_{pk}'
                if self.planes != 'all' and label not in self.planes:
                    continue
                if f'group_center_{coords[0]}' not in pg:
                    raise ValueError(f'{pg.name}: no group_center_{coords[0]}; '
                                     f'not a {self.readout_type} hits plane')
                d = dict(zip(coords + ('plane_group', 'charge'),
                             self.decode_plane(pg, coords)))
                if len(d['charge']) != int(pg.attrs['n_entries']):
                    raise ValueError(f"{pg.name}: {len(d['charge'])} entries, "
                                     f"n_entries {int(pg.attrs['n_entries'])}")
                out[label] = d
        return out
