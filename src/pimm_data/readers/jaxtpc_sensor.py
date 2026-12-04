"""
JAXTPCSensorReader — JAXTPC's thresholded readout (``sensor/``).

Per entry, ``volume_V/<plane>`` (``U``, ``V``, ``Y`` or ``Pixel``), delta-coded
sparse cells: ``delta_<c>`` int16 (cumulative sum + attr ``<c>_start``) and
``values`` (wire: uint16 ADC with attr ``pedestal``; pixel: int32). ``config``
carries ``num_time_steps`` and, for wire, ``num_wires`` and ``pedestals``
(n_volumes, 3: U, V, Y). Output: ``{'volume_V_<plane>': {<c>..., 'value'}}``,
wire values pedestal-subtracted. A plane with no cell has the same
datasets and attrs, zero-length (``n_pixels`` 0).
"""

import h5py
import numpy as np

from ._base import ShardReaderBase
from .jaxtpc_hits import COORDS, WIRE_PLANES


class JAXTPCSensorReader(ShardReaderBase):
    """Reads ``sensor`` files.

    Parameters
    ----------
    files : str or list
        File globs / paths.
    readout : str
        ``'wire'`` or ``'pixel'``.
    planes : str or list
        ``'all'`` or plane labels.
    n_wires_per_plane, num_time_steps, pedestal_per_plane : optional
        Wire geometry where the files lack it (``{plane_label: n}``, ticks,
        ``{plane_label: ADC}``), for a downstream ``Densify`` / ``Digitize``.
        ``num_time_steps`` given replaces the file's.
    """

    _MODALITY = 'sensor'

    def __init__(self, files, readout, planes='all', n_wires_per_plane=None,
                 num_time_steps=None, pedestal_per_plane=None):
        self.files = files
        self.data_root = self.split = ''
        self.dataset_name = 'jaxtpc'
        self.readout_type = readout
        self.planes = planes
        self._init_shards()
        nw, ped = {}, {}
        with h5py.File(self.h5_files[0], 'r') as f:
            cfg = f['config']
            self.num_time_steps = int(num_time_steps if num_time_steps is not None
                                      else cfg.attrs['num_time_steps'])
            # wire: digitized (raw ADC, pedestal per plane) iff config has
            # pedestals; otherwise values are the float signal
            self.digitized = readout == 'wire' and 'pedestals' in cfg
            if readout == 'wire':
                names = (('num_wires', nw),) + (
                    (('pedestals', ped),) if self.digitized else ())
                for name, out in names:
                    for v, row in enumerate(cfg[name][()]):
                        for p, n in zip(WIRE_PLANES, row):
                            out[f'volume_{v}_{p}'] = int(n)
        if planes != 'all':
            nw = {p: n for p, n in nw.items() if p in planes}
            ped = {p: n for p, n in ped.items() if p in planes}
        # the file's geometry wins; the arguments fill what it lacks
        self.n_wires_per_plane = {**(n_wires_per_plane or {}), **nw}
        self.pedestal_per_plane = {**(pedestal_per_plane or {}), **ped}

    def read_event(self, idx):
        f, event_key = self._locate_event(idx)
        coords = COORDS[self.readout_type]
        out = {}
        for vk, vol in f[event_key].items():
            if not vk.startswith('volume_'):
                continue
            for pk, g in vol.items():
                label = f'{vk}_{pk}'
                if self.planes != 'all' and label not in self.planes:
                    continue
                d = {}
                for c in coords:
                    a = np.cumsum(g[f'delta_{c}'][:], dtype=np.int32)
                    a += int(g.attrs[f'{c}_start'])
                    d[c] = a
                d['value'] = g['values'][:].astype(np.float32)
                if len(d['value']) != int(g.attrs['n_pixels']):
                    raise ValueError(f"{g.name}: {len(d['value'])} values, "
                                     f"n_pixels {int(g.attrs['n_pixels'])}")
                if self.digitized:
                    d['value'] -= int(g.attrs['pedestal'])
                out[label] = d
        return out
