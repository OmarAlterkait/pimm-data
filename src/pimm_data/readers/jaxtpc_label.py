"""
JAXTPCLabelReader — pysupera's label file (``supera_<ro>_<task>.h5``, root
attr ``layout='label'``).

Per entry: ``particles`` (one row per particle; ids are rows), ``interactions``
(ids are rows; ``part_start`` / ``part_end`` their particle rows, ``reaction``
a string) and per volume ``fragment_id`` (the fragment row of each JAXTPC
group, -1: none) and ``is_le``. Output, in pimm-data's names::

    {'particle': {col: (P, ...)}, 'interaction': {col: (I, ...)},
     'v{N}': {'group_fragment': (G_N,)}}

(``frag_id`` -> ``fragment``, ``inst_id`` -> ``instance``, ...:
:data:`LABEL_RENAME`).
"""

import h5py
import numpy as np

from ._base import ShardReaderBase

#: pysupera's label columns -> pimm-data's (the rest keep their names)
LABEL_RENAME = {
    'frag_id': 'fragment', 'inst_id': 'instance',
    'frag_inst_id': 'fragment_instance', 'frag_parent_id': 'fragment_parent',
    'inst_parent_id': 'instance_parent', 'parent_id': 'parent',
    'ancestor_id': 'ancestor', 'interaction_id': 'interaction',
    'frag_sem_type': 'fragment_sem_type', 'inst_sem_type': 'instance_sem_type',
    'frag_merge_count': 'fragment_merge_count',
    'inst_merge_count': 'instance_merge_count',
}
_ROW_IDS = ('fragment', 'instance', 'fragment_instance', 'fragment_parent',
            'instance_parent', 'parent', 'ancestor')


class JAXTPCLabelReader(ShardReaderBase):
    """Reads pysupera's label files.

    Parameters
    ----------
    files : str or list
        File globs / paths.
    volume : int or None
        Read only this volume's groups.
    """

    _MODALITY = 'label'

    def __init__(self, files, volume=None):
        self.files = files
        self.volume = volume
        self.data_root = self.split = ''
        self.dataset_name = 'supera'
        self._init_shards()
        for path in self.h5_files:
            with h5py.File(path, 'r') as f:
                lay = f.attrs.get('layout', b'')
            lay = lay.decode() if isinstance(lay, bytes) else str(lay)
            if lay != 'label':
                raise ValueError(f"{path}: layout={lay!r}; pysupera's label "
                                 "file has layout='label'")

    def read_event(self, idx):
        f, event_key = self._locate_event(idx)
        return read_label(f[event_key], self.volume)


def read_label(evt, volume=None):
    """One entry of pysupera's label file, in pimm-data's names."""
    p = {LABEL_RENAME.get(c, c): d[()] for c, d in evt['particles'].items()}
    n = len(p['parent'])
    if not np.array_equal(p.pop('id'), np.arange(n)):
        raise ValueError(f"{evt.name}: particles/id is not the row index")
    for c in _ROW_IDS:
        if c in p and len(p[c]) and (p[c].min() < -1 or p[c].max() >= n):
            raise ValueError(f"{evt.name}: particles {c} outside the {n} rows")
    inter = {c: d[()] for c, d in evt['interactions'].items()}
    if not np.array_equal(inter.pop('interaction_id'), np.arange(len(inter['x']))):
        raise ValueError(f"{evt.name}: interactions/interaction_id is not the "
                         "row index")
    inter['reaction'] = np.array(
        [r.decode() if isinstance(r, bytes) else str(r)
         for r in inter['reaction']], dtype=str)
    out = {'particle': p, 'interaction': inter}
    for k, g in evt.items():
        if k.startswith('volume_') and isinstance(g, h5py.Group) and (
                volume is None or k == f'volume_{volume}'):
            gf = g['fragment_id'][()].astype(np.int32)
            if len(gf) and (gf.min() < -1 or gf.max() >= n):
                raise ValueError(f"{g.name}: fragment_id outside the {n} rows")
            out[f'v{k[len("volume_"):]}'] = {'group_fragment': gf}
    return out
