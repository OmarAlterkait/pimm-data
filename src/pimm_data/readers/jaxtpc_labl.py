"""
JAXTPCLablReader — reads pysupera's labels (``docs/LABELS.md``).

A ``labl`` file is written by :mod:`pimm_data.supera_labl` from pysupera's
output and pairs with a JAXTPC task's hits file entry for entry. Each event
is read whole, as nested tables::

    {'particle': {col: (P,…)}, 'interaction': {col: (I,…)},
     'track': {'id': (T,)},
     'v{N}': {'group_to_track': (G_v,), 'group_fragment': (G_v,),
              ['deposit_in_window': (N_v,)], ['deposit_to_group': (N_v,)],
              ['plane_<name>': {['group': (G_plane,)] (plane id -> volume group),
                                ['on_sensor': (E,) bool],
                                ['override_index', 'override_fragment',
                                 'override_instance': (K,)]}]}}

It also reads pysupera's own label file (production v1, root attr
``layout='label'``), the public truth: ``particles``, ``interactions`` and
per volume ``fragment_id`` / ``is_le`` per group. Its ids are row positions
(checked: ``id`` is the row); the reader gives the tables the names above
(``frag_id`` -> ``fragment``, ``inst_id`` -> ``instance``, ...) and each
volume ``group_fragment`` (``fragment_id``; group g, 1-based in hits and
step_deposit, is row g-1). There is no ``track`` table and no
``group_to_track``: a step carries its own ``track_id``. ``layout`` says
which file it was: ``'labl'`` or ``'label'``.
"""

import h5py
import numpy as np

# pysupera's label columns -> labl's (the rest keep their names)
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

from .._shard_meta import read_shard_meta
from ..supera_labl import LABL_FORMAT
from ._base import ShardReaderBase


class JAXTPCLablReader(ShardReaderBase):
    """Reads ``labl`` files.

    Parameters
    ----------
    data_root : str
        Directory containing labl shard files.
    split : str
        Split name.
    dataset_name : str
        File prefix (e.g., 'sim' matches 'sim_labl_0000.h5').
    """

    _MODALITY = 'labl'

    def __init__(self, data_root, split='train', dataset_name='sim',
                 files=None):
        self.data_root = data_root
        self.files = files
        self.split = split
        self.dataset_name = dataset_name
        self._init_shards()
        layouts = set()
        for path in self.h5_files:
            fmt = str(read_shard_meta(path)['config_attrs'].get(
                'labl_format', ''))
            if fmt == LABL_FORMAT:
                layouts.add('labl')
                continue
            with h5py.File(path, 'r') as f:
                lay = f.attrs.get('layout', b'')
            lay = lay.decode() if isinstance(lay, bytes) else str(lay)
            if lay != 'label':
                raise ValueError(
                    f"{path}: labl_format={fmt!r}, layout={lay!r}; this reader "
                    f"reads {LABL_FORMAT!r} (pimm_data.supera_labl) or "
                    "pysupera's layout='label'.")
            layouts.add('label')
        if len(layouts) > 1:
            raise ValueError("labl: a mix of labl and pysupera label files")
        self.layout = layouts.pop() if layouts else 'labl'

    def read_event(self, idx):
        """The whole event, nested; nothing is cast or filtered (the tables
        are small, and their dtypes are the writer's)."""
        f, event_key = self._locate_event(idx)
        if self.layout == 'label':
            return _read_label(f[event_key])
        out = {}
        for k, g in f[event_key].items():
            if not isinstance(g, h5py.Group):
                continue
            name = f'v{k[len("volume_"):]}' if k.startswith('volume_') else k
            out[name] = {c: (_plane(d) if isinstance(d, h5py.Group) else d[()])
                         for c, d in g.items()}
        return out


def _plane(g):
    """A ``plane_<name>`` group: per-hit label corrections (on_sensor is
    stored as packed bits with its length in attr ``n``)."""
    out = {}
    for c, d in g.items():
        if c == 'on_sensor':
            out[c] = np.unpackbits(d[()], count=int(d.attrs['n'])).astype(bool)
        else:
            out[c] = d[()]
    return out


def _read_label(evt):
    """One event of pysupera's label file, in labl's names."""
    p = {LABEL_RENAME.get(c, c): d[()] for c, d in evt['particles'].items()}
    n = len(p['parent'])
    if 'id' in p:
        if not np.array_equal(p.pop('id'), np.arange(n)):
            raise ValueError(f"{evt.name}: particles/id is not the row index")
    for c in _ROW_IDS:
        if c in p and len(p[c]) and (p[c].min() < -1 or p[c].max() >= n):
            raise ValueError(f"{evt.name}: particles {c} outside the {n} rows")
    inter = {c: d[()] for c, d in evt['interactions'].items()}
    if 'interaction_id' in inter:
        if not np.array_equal(inter.pop('interaction_id'),
                              np.arange(len(inter['x']))):
            raise ValueError(f"{evt.name}: interactions/interaction_id is "
                             "not the row index")
    if 'reaction' in inter:
        inter['reaction'] = np.array(
            [r.decode() if isinstance(r, bytes) else str(r)
             for r in inter['reaction']])
    out = {'particle': p, 'interaction': inter}
    for k, g in evt.items():
        if k.startswith('volume_') and isinstance(g, h5py.Group):
            gf = g['fragment_id'][()].astype(np.int32)
            if len(gf) and (gf.min() < -1 or gf.max() >= n):
                raise ValueError(f"{g.name}: fragment_id outside the {n} rows")
            out[f'v{k[len("volume_"):]}'] = {'group_fragment': gf}
    return out
