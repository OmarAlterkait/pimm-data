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

**Nominal points.** The ``*_nominal`` columns come out as
``x - drift_direction * v * t``, the frame of hits placed at their bin centres
(:func:`pimm_data.pixel_hits_to_mm`). pysupera 93123aa placed pixel hits at the
lower edge of their tick and moved the nominal points of a pixel file about
half a tick (0.46 mm) toward the anode to match; it records that shift per input
(root attr ``nominal_geometry``, ``x_offset_mm``), and the reader takes it off.
"""

import json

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
#: table -> (nominal position, its volume) columns
_NOMINAL = {'particle': (('first_pos_nominal', 'first_volume'),
                         ('last_pos_nominal', 'last_volume')),
            'interaction': (('vertex_nominal', 'vertex_volume'),)}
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
        self._shifts = {}
        for path in self.h5_files:
            with h5py.File(path, 'r') as f:
                lay = f.attrs.get('layout', b'')
            lay = lay.decode() if isinstance(lay, bytes) else str(lay)
            if lay != 'label':
                raise ValueError(f"{path}: layout={lay!r}; pysupera's label "
                                 "file has layout='label'")

    def read_event(self, idx):
        f, event_key = self._locate_event(idx)
        out = read_label(f[event_key], self.volume)
        file_idx, entry = self.locate(idx)
        if file_idx not in self._shifts:
            self._shifts[file_idx] = nominal_shifts(f)
        shifts = self._shifts[file_idx]
        if shifts is not None:
            _unshift_nominal(out, shifts[entry])
        return out


def nominal_shifts(f):
    """(E, V) mm: what pysupera added to a nominal point's x, per entry (row)
    and volume. None when the file records no shift."""
    g = f.attrs.get('nominal_geometry')
    if g is None:
        return None
    g = json.loads(g)
    if isinstance(g, dict) or not any(x and x.get('x_offset_mm') for x in g):
        return None               # one geometry for the file: no shift existed
    n_vol = max(len(x['drift_direction']) for x in g if x)
    per_input = np.zeros((len(g), n_vol))
    for i, x in enumerate(g):
        if x:
            per_input[i] = np.asarray(x['drift_direction']) * x['x_offset_mm']
    return per_input[f['events/input'][()]]


def _unshift_nominal(out, shift):
    for table, columns in _NOMINAL.items():
        for pos, vol in columns:
            t = out.get(table, {})
            if pos not in t:
                continue
            v = np.asarray(t[vol])
            ok = v >= 0
            t[pos][ok, 0] -= shift[v[ok]].astype(t[pos].dtype)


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
