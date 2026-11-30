"""
JAXTPCHitsReader — reads per-particle charge attribution from JAXTPC
``hits/`` files. Supports both wire and pixel readouts.

Readout type is auto-detected from ``/config.readout_type`` and exposed
as ``reader.readout_type``. Decoding of CSR-encoded per-plane
correspondence yields:

- wire:  ``hits.{plane}.{wire, time, group_id, charge}``
- pixel: ``hits.{plane}.{py, pz, time, group_id, charge}``

Also loads per-volume ``group_to_track``, ``deposit_to_group``, and
``qs_fractions`` lookup tables (same shape for both readouts).

All decoding is fully vectorized (no Python loops over groups).

Format 3 (production v1) stores per plane ``group_ids`` (1-based, the ids
``step_deposit`` and the label use), ``group_sizes``, per group
``group_center_<c>`` (the coordinate of its largest-|q| cell) and per cell
``offset_<c>`` (int8, or int16 when an offset does not fit) and ``charge``
(int32, in units of the dataset attr ``scale_factor`` = threshold / 16;
signed). The reader returns the same columns as for format 2, with
``group_id`` 0-based (volume-local, as format 2's) and ``charge`` in the
file's unit (dataset attr ``units``: wire ``'electron'``).
"""

import numpy as np
import h5py

from .._shard_meta import is_event_key

from ._jaxtpc_readout import JAXTPCReadoutReader


class JAXTPCHitsReader(JAXTPCReadoutReader):
    """Reads per-particle charge attribution from JAXTPC ``hits/`` HDF5 files.

    Parameters
    ----------
    data_root : str
        Directory containing hits shard files.
    split : str
        Split name.
    dataset_name : str
        File prefix (e.g., 'sim' matches 'sim_hits_0000.h5').
    planes : str or list
        Which planes to load: 'all' or list like ['volume_0_U'].
    """

    _MODALITY = 'hits'

    def __init__(self, data_root, split='train', dataset_name='sim',
                 planes='all', files=None, **kwargs):
        self.data_root = data_root
        self.files = files
        self.split = split
        self.dataset_name = dataset_name
        self.planes = planes
        self._init_shards()
        self.readout_type = self._detect_readout_type()

    def _scan_readout_type(self, path):
        """Fallback scan for files without the readout_type attr. Inspects the
        first event's plane datasets. Returns 'wire'/'pixel'/None."""
        with h5py.File(path, 'r', libver='latest', swmr=True) as f:
            for ek in f:
                if not is_event_key(ek):
                    continue
                evt = f[ek]
                for vk in evt:
                    vol = evt[vk]
                    if not isinstance(vol, h5py.Group) or not vk.startswith('volume_'):
                        continue
                    for pk in vol:
                        pg = vol[pk]
                        if not isinstance(pg, h5py.Group):
                            continue
                        if 'center_py' in pg or 'delta_py' in pg \
                                or 'group_center_py' in pg:
                            return 'pixel'
                        if 'center_wires' in pg or 'delta_wires' in pg \
                                or 'group_center_wire' in pg:
                            return 'wire'
                break
        return None

    @staticmethod
    def _decode_plane_v3(g, coords):
        """Format 3: cell = repeat(group_center, group_sizes) + offset;
        charge = charge * scale_factor. Returns ``(*coords, group_id,
        charge)``, group ids 0-based."""
        sizes = g['group_sizes'][:].astype(np.int64)
        out = []
        for c in coords:
            a = np.repeat(g[f'group_center_{c}'][:].astype(np.int32), sizes)
            a += g[f'offset_{c}'][:]
            out.append(a)
        gids = np.repeat(g['group_ids'][:].astype(np.int32) - 1, sizes)
        ch = g['charge']
        charge = ch[:].astype(np.float32)
        charge *= np.float32(ch.attrs.get('scale_factor', 1.0))
        if len(charge) != int(sizes.sum()):
            raise ValueError(f'{g.name}: {len(charge)} cells, group_sizes '
                             f'sum to {int(sizes.sum())}')
        return (*out, gids, charge)

    @staticmethod
    def _decode_plane_wire(g):
        """Decode one wire plane's CSR correspondence — fully vectorized.

        Returns (wire, time, group_id, charge) arrays, all shape (E,).
        """
        group_ids = g['group_ids'][:]
        group_sizes = g['group_sizes'][:].astype(np.int32)
        center_wires = g['center_wires'][:]
        center_times = g['center_times'][:]
        peak_charges = g['peak_charges'][:]
        delta_wires = g['delta_wires'][:]
        delta_times = g['delta_times'][:]
        charges_u16 = g['charges_u16'][:]

        G = len(group_ids)
        if G == 0:
            empty = np.array([], dtype=np.int32)
            return empty, empty, empty, np.array([], dtype=np.float32)

        # In-place ops avoid full-size int32/float32 temporaries (the
        # explicit .astype + separate add/mul/div allocated several copies
        # of millions of entries per plane).
        wires = np.repeat(center_wires, group_sizes).astype(np.int32)
        wires += delta_wires
        times = np.repeat(center_times, group_sizes).astype(np.int32)
        times += delta_times
        gids = np.repeat(group_ids, group_sizes)
        charges = np.repeat(peak_charges, group_sizes)  # float32
        charges *= charges_u16
        charges *= np.float32(1.0 / 65535.0)

        return wires, times, gids, charges

    @staticmethod
    def _decode_plane_pixel(g):
        """Decode one pixel plane's CSR correspondence — fully vectorized.

        Returns (py, pz, time, group_id, charge) arrays, all shape (E,).
        """
        group_ids = g['group_ids'][:]
        group_sizes = g['group_sizes'][:].astype(np.int32)
        center_py = g['center_py'][:]
        center_pz = g['center_pz'][:]
        center_times = g['center_times'][:]
        peak_charges = g['peak_charges'][:]
        delta_py = g['delta_py'][:]
        delta_pz = g['delta_pz'][:]
        delta_times = g['delta_times'][:]
        # Pixel writer emits signed charges_i16 normalized by 32767 (see
        # encode_correspondence_csr_pixel); wire uses charges_u16 / 65535.
        charges_i16 = g['charges_i16'][:]

        G = len(group_ids)
        if G == 0:
            empty = np.array([], dtype=np.int32)
            return empty, empty, empty, empty, np.array([], dtype=np.float32)

        # In-place ops avoid full-size int32/float32 temporaries.
        py = np.repeat(center_py, group_sizes).astype(np.int32)
        py += delta_py
        pz = np.repeat(center_pz, group_sizes).astype(np.int32)
        pz += delta_pz
        times = np.repeat(center_times, group_sizes).astype(np.int32)
        times += delta_times
        gids = np.repeat(group_ids, group_sizes)
        # charges_i16 already carries each entry's sign (the writer normalizes
        # by abs(peak), so charge = |peak| * i16/32767). Multiplying by the
        # *signed* peak would flip every charge in a negative-peak group.
        charges = np.abs(np.repeat(peak_charges, group_sizes))  # float32
        charges *= charges_i16
        charges *= np.float32(1.0 / 32767.0)

        return py, pz, times, gids, charges

    def read_event(self, idx):
        """Read one event's per-particle charge attribution.

        Wire returns:
            hits.{vol_plane}.{wire, time, group_id, charge}
        Pixel returns:
            hits.{vol_plane}.{py, pz, time, group_id, charge}

        Plus (both readouts):
            group_to_track_v{N}, deposit_to_group_v{N}, qs_fractions_v{N}
            (older files only), n_groups_v{N}, and ``_group_id_space``
            ('volume' or 'plane': whether ``group_id`` is the volume's group
            id or the plane's own)
        """
        f, event_key = self._locate_event(idx)
        evt = f[event_key]

        data_dict = {}
        # Group-id space of the planes' group_ids: 'volume' (as produced: one id
        # space per volume, shared by its planes and by step's deposit_to_group)
        # or 'plane' (each plane numbered on its own; labl's plane_<P>/group
        # maps a plane id to its volume group).
        space = f.attrs.get('group_id_space', 'volume')
        space = space.decode() if isinstance(space, bytes) else str(space)
        if space not in ('volume', 'plane'):
            raise ValueError(f"{f.filename}: group_id_space={space!r}; "
                             "expected 'volume' or 'plane'")
        data_dict['_group_id_space'] = space

        for vol_key in evt:
            vol = evt[vol_key]
            if not isinstance(vol, h5py.Group):
                continue
            if not vol_key.startswith('volume_'):
                continue

            vol_idx = vol_key.replace('volume_', '')

            # Per-volume (per-deposit and per-group) arrays. The deposit and
            # track ones are older files' (they belong in step and labl).
            if 'n_groups' in vol.attrs:
                data_dict[f'n_groups_v{vol_idx}'] = int(vol.attrs['n_groups'])
            if 'group_to_track' in vol:
                data_dict[f'group_to_track_v{vol_idx}'] = \
                    vol['group_to_track'][:].astype(np.int32)
            if 'deposit_to_group' in vol:
                data_dict[f'deposit_to_group_v{vol_idx}'] = \
                    vol['deposit_to_group'][:].astype(np.int32)
            if 'qs_fractions' in vol:
                data_dict[f'qs_fractions_v{vol_idx}'] = \
                    vol['qs_fractions'][:].astype(np.float32)

            # Per-plane CSR-decoded pixel entries
            for plane_key in vol:
                pg = vol[plane_key]
                if not isinstance(pg, h5py.Group) or 'group_ids' not in pg:
                    continue

                plane_label = f'volume_{vol_idx}_{plane_key}'
                if self.planes != 'all' and plane_label not in self.planes:
                    continue

                prefix = f'hits.{plane_label}'
                # the plane's group count: a labl plane map must cover exactly it
                data_dict[f'n_groups_plane:{plane_label}'] = len(pg['group_ids'])
                if 'offset_time' in pg:
                    cols = (('py', 'pz') if self.readout_type == 'pixel'
                            else ('wire',)) + ('time',)
                    dec = self._decode_plane_v3(pg, cols)
                    for c, a in zip(cols, dec):
                        data_dict[f'{prefix}.{c}'] = a
                    data_dict[f'{prefix}.group_id'] = dec[-2]
                    data_dict[f'{prefix}.charge'] = dec[-1]
                elif self.readout_type == 'pixel':
                    py, pz, times, gids, charges = self._decode_plane_pixel(pg)
                    data_dict[f'{prefix}.py'] = py
                    data_dict[f'{prefix}.pz'] = pz
                    data_dict[f'{prefix}.time'] = times
                    data_dict[f'{prefix}.group_id'] = gids
                    data_dict[f'{prefix}.charge'] = charges
                else:
                    wires, times, gids, charges = self._decode_plane_wire(pg)
                    data_dict[f'{prefix}.wire'] = wires
                    data_dict[f'{prefix}.time'] = times
                    data_dict[f'{prefix}.group_id'] = gids
                    data_dict[f'{prefix}.charge'] = charges

        return data_dict
