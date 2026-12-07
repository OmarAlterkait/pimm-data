"""
Detector-specific transforms.

``RemapSegment``: maps the values of a segment column through a
user-provided ``{old_value: new_value}`` dict, with a default for
unmapped values. Typical use: after loading with
``labels=('segment_pdg',)`` (raw PDG codes), remap to a task-specific set
of class indices before loss. Works for any int-valued segment column.

``Densify``: sparse COO sensor planes -> dense ``(n_wires, n_ticks)`` grids, on
a per-event ``sensor`` sub-dict (inside ``Apply(on='sensor', ...)``) or, after
``Collect``, on the collated batch. ``AddNoise`` / ``Digitize``: detector noise
and the ADC on the collated dense grids (batch transforms, at the end of this
file); ``sensor_tail(noise=...)`` is the whole dense tail.
"""

import copy
import hashlib
import random
import warnings

import numpy as np
import torch

from . import _roles, noise
from .batch_transforms import content_seed
from .geometry import load_plane_registry
from .transform import TRANSFORMS, Compose
from .utils.pdg import MOTIF_MAP, PID_MAP

_NAMED_SCHEMES = {
    'motif_5cls': (MOTIF_MAP, 4),
    'pid_6cls': (PID_MAP, 5),
}


@TRANSFORMS.register_module()
class Apply:
    """Scope a sub-pipeline to one or more parts (REDESIGN §4).

    During the pre-collate pipeline a sample is nested per part
    (``{'step': {'coord': …}, 'sensor': {…}}``). The augmentation library hardcodes
    bare keys (``'coord'``/``'segment'``), so wrap it in ``Apply`` to scope it to a
    part::

        dict(type='Apply', on='step', transforms=[
            dict(type='GridSample', grid_size=0.5),
            dict(type='RandomRotate', keys=('coord',)),
        ])

    ``on`` is one part (str) or several (tuple/list). A **multi-part** ``Apply`` is
    **implicitly shared**: it restores the numpy RNG state before each part so every
    *global* random decision (rotation angle, flip, scale) is **identical** across
    them — co-registering parts that share a coordinate frame. There is **no
    ``shared`` flag**: the config shape carries the intent — a tuple ``on=`` is
    shared/together; **independent augmentation = separate ``Apply`` blocks**.
    Missing parts are a no-op unless ``required``.

    (Scope of "shared" = the global draws — a fixed, size-independent count
    (angle/flip/scale); per-point transforms like jitter have no well-defined
    cross-part "same". The inner transforms must use the global ``np.random`` /
    ``random``; both are replayed.)
    """

    def __init__(self, on, transforms=None, required=False):
        self.on = [on] if isinstance(on, str) else list(on)
        self.required = bool(required)
        self.inner = Compose(transforms) if transforms else None

    def __call__(self, data_dict):
        if self.inner is None:
            return data_dict
        missing = [m for m in self.on if m not in data_dict]
        if missing and self.required:
            raise KeyError(
                f"Apply(on={self.on!r}) applied but data_dict is missing {missing!r}; "
                f"available: {sorted(k for k in data_dict if isinstance(data_dict.get(k), dict))}")
        present = [m for m in self.on if m in data_dict]
        if not present:
            return data_dict
        # multi-part is IMPLICITLY shared: replay the same RNG draw per part so
        # geometric decisions co-register. Single part -> no state juggling.
        # Both generators: the augmentations draw their decisions from
        # python's `random` (apply or not) and their values from numpy.
        state = ((np.random.get_state(), random.getstate())
                 if len(present) > 1 else None)
        for m in present:
            if state is not None:
                np.random.set_state(state[0])
                random.setstate(state[1])
            data_dict[m] = self.inner(data_dict[m])
        return data_dict


def _knn_edges(coord, k):
    """Directed kNN edges ``(2, E)`` (torch): row0 src, row1 the k nearest neighbours.

    Uses ``torch.cdist`` + ``topk`` (GPU-ready). Returns a ``torch.long`` tensor —
    Collect/collate carry it through; the pre-collate numpy parts coexist fine.
    """
    coord = torch.as_tensor(coord).float()
    n = coord.shape[0]
    if n <= 1:
        return torch.zeros((2, 0), dtype=torch.long)
    k = min(int(k), n - 1)
    d = torch.cdist(coord, coord)
    d.fill_diagonal_(float('inf'))
    nbr = d.topk(k, largest=False).indices                 # (n, k)
    src = torch.arange(n).repeat_interleave(k)
    return torch.stack([src, nbr.reshape(-1)]).long()


@TRANSFORMS.register_module()
class SetupGraph:
    """Producer: build a kNN graph on a part's points (REDESIGN §4, the graph case).

    Reads ``<on>.coord``, writes ``<on>.edge_index`` (2, E) into the part and stamps
    its role ``('edge','self')`` in the part's ``_roles`` so collate shifts edges by
    the part's running node count. List ``edge_index`` in that part's ``Collect`` keys.
    """

    def __init__(self, on='step', k=16, coord_key='coord', out_key='edge_index'):
        self.on, self.k = on, int(k)
        self.coord_key, self.out_key = coord_key, out_key

    def __call__(self, data_dict):
        part = data_dict[self.on]
        part[self.out_key] = _knn_edges(np.asarray(part[self.coord_key]), self.k)
        part.setdefault('_roles', {})[self.out_key] = ('edge', 'self')
        return data_dict


@TRANSFORMS.register_module()
class BuildNexus:
    """Producer: bipartite cross-store edges between two parts (NuGraph 'nexus').

    Reads ``<src>.coord`` and ``<dst>.coord``, writes a NEW edge-only part
    (``to``, default 'nexus') holding ``edge_index`` (2, E) — row0 indexes ``src``,
    row1 indexes ``dst`` — with role ``('edge',(src,dst))`` so collate shifts each
    row by the corresponding part's node count. Collect the edge part with
    ``offset_keys_dict={}`` (it has no points of its own).
    """

    def __init__(self, on=('hit', 'sp'), to='nexus', k=1, coord_key='coord'):
        self.src, self.dst = on
        self.to, self.k, self.coord_key = to, int(k), coord_key

    def __call__(self, data_dict):
        s = torch.as_tensor(data_dict[self.src][self.coord_key]).float()
        d = torch.as_tensor(data_dict[self.dst][self.coord_key]).float()
        if s.shape[0] == 0 or d.shape[0] == 0:
            ei = torch.zeros((2, 0), dtype=torch.long)
        else:
            dim = min(s.shape[1], d.shape[1])              # tolerate differing coord dims
            dist = torch.cdist(s[:, :dim], d[:, :dim])      # (Ns, Nd)
            kk = min(self.k, d.shape[0])
            nbr = dist.topk(kk, largest=False).indices      # (Ns, kk)
            src = torch.arange(s.shape[0]).repeat_interleave(kk)
            ei = torch.stack([src, nbr.reshape(-1)]).long()
        data_dict[self.to] = {'edge_index': ei,
                              '_roles': {'edge_index': ('edge', (self.src, self.dst))}}
        return data_dict


@TRANSFORMS.register_module()
class Align:
    """Reorder parts row-for-row to match a reference part (REDESIGN §8).

    Multi-task per-voxel heads need parts (e.g. ``image`` and ``cluster``) aligned
    row-for-row. ``Align(to='image', parts=('cluster',))`` permutes each listed
    part's per-point rows so row ``i`` corresponds to ``image.coord[i]`` (SPINE's
    ``clean_sparse_data``). Each aligned part must hold the SAME coord set as ``to``.
    """

    def __init__(self, to, parts, coord_key='coord'):
        self.to = to
        self.parts = [parts] if isinstance(parts, str) else list(parts)
        self.coord_key = coord_key

    def __call__(self, data_dict):
        ref = np.asarray(data_dict[self.to][self.coord_key])
        ref_rows = [tuple(r) for r in ref.tolist()]
        for p in self.parts:
            part = data_dict[p]
            pc = np.asarray(part[self.coord_key])
            if pc.shape[0] != ref.shape[0]:
                raise ValueError(
                    f"Align: part {p!r} has {pc.shape[0]} rows != reference "
                    f"{self.to!r} ({ref.shape[0]}); can only align identical coord sets.")
            pos = {tuple(r): j for j, r in enumerate(pc.tolist())}
            try:
                order = np.array([pos[r] for r in ref_rows], dtype='int64')
            except KeyError as e:
                raise ValueError(
                    f"Align: part {p!r} coord row {e} not found in reference "
                    f"{self.to!r} — coord sets differ.") from None
            n = ref.shape[0]
            for k, v in list(part.items()):
                if k == '_roles':
                    continue
                arr = v
                if hasattr(arr, 'shape') and getattr(arr, 'ndim', 0) >= 1 and arr.shape[0] == n:
                    part[k] = arr[order]
        return data_dict


@TRANSFORMS.register_module()
class MultiCrop:
    """Produce packed multi-crop view PARTS from a source part (SSL multi-view).

    Reads the source part ``on`` (a nested sub-dict with ``coord`` + ``view_keys``)
    and writes two new parts (default ``global``/``local``), each **packing**
    ``global_view_num``/``local_view_num`` center-sampled crops concatenated with an
    ``offset`` separating them. ``global_shared_transform`` runs ONCE on the global
    source (so all global crops share it); per-crop ``global_transform`` /
    ``local_transform`` run on each crop with independent draws. Local crop centers
    are sampled WITHIN the major global crop (co-location).

    Collect the resulting parts (``Collect(parts={'global': dict(keys=('coord',
    'offset'), offset_keys_dict={}, feat_keys=…), 'local': …})``) to flat
    ``global_*``/``local_*``; collate's offset cumsum then packs ``B*num`` crops. The
    per-crop ``offset`` is carried through (``offset_keys_dict={}`` suppresses the
    derived one).

    A focused port of pimm's ``MultiViewGenerator`` (anchor/cnms center sampling
    omitted — uses uniform random centers).
    """

    def __init__(self, on='step', view_keys=('coord', 'energy'),
                 global_view_num=2, global_view_scale=(0.4, 1.0),
                 local_view_num=6, local_view_scale=(0.1, 0.4),
                 global_shared_transform=None, global_transform=None,
                 local_transform=None, global_name='global', local_name='local',
                 max_size=65536):
        assert 'coord' in view_keys, "MultiCrop: 'coord' must be in view_keys"
        self.on = on
        self.view_keys = tuple(view_keys)
        self.gnum, self.gscale = int(global_view_num), tuple(global_view_scale)
        self.lnum, self.lscale = int(local_view_num), tuple(local_view_scale)
        self.gshared = Compose(global_shared_transform)
        self.gtrans = Compose(global_transform)
        self.ltrans = Compose(local_transform)
        self.gname, self.lname = global_name, local_name
        self.max_size = int(max_size)

    @staticmethod
    def _random_center(coord):
        """A uniformly random point of ``coord``; the origin when it has none
        (an empty source part still yields its views, each with zero rows)."""
        if coord.shape[0] == 0:
            return np.zeros(coord.shape[1:], dtype=coord.dtype)
        return coord[np.random.randint(coord.shape[0])]

    def _get_view(self, src, center, scale):
        coord = src['coord']
        max_size = min(self.max_size, coord.shape[0])
        size = max(1, min(max_size, int(np.random.uniform(*scale) * max_size)))
        idx = np.argsort(np.sum((coord - center) ** 2, axis=-1))[:size]
        return {k: src[k][idx] for k in self.view_keys if k in src}

    def _pack(self, crops):
        out = {}
        for k in self.view_keys:
            if all(k in c for c in crops):
                out[k] = np.concatenate([c[k] for c in crops], axis=0)
        out['offset'] = np.cumsum([c['coord'].shape[0] for c in crops]).astype('int64')
        return out

    def __call__(self, data_dict):
        src0 = data_dict[self.on]
        # global source: shared transform applied ONCE, then crops sampled from it
        gsrc = self.gshared(copy.deepcopy(src0))
        gcoord = gsrc['coord']
        major = self._get_view(gsrc, self._random_center(gcoord), self.gscale)
        globals_ = [major]
        for _ in range(self.gnum - 1):
            c = self._random_center(major['coord'])
            globals_.append(self._get_view(gsrc, c, self.gscale))
        data_dict[self.gname] = self._pack(
            [self.gtrans(copy.deepcopy(v)) for v in globals_])
        # local crops: centers within the major global crop (co-location)
        locals_ = []
        for _ in range(self.lnum):
            c = self._random_center(major['coord'])
            locals_.append(self._get_view(src0, c, self.lscale))
        data_dict[self.lname] = self._pack(
            [self.ltrans(copy.deepcopy(v)) for v in locals_])
        return data_dict


@TRANSFORMS.register_module()
class RemapSegment:
    """Remap integer values in a segment-like field through a lookup dict.

    Motivating case: a class set built from PDG codes. Configure
    ``JAXTPCDataset`` with ``labels=('segment_pdg',)`` (the instance's raw
    PDG code per point), then add::

        dict(type="RemapSegment", key="segment_pdg", scheme="motif_5cls")

    or with an explicit map::

        dict(type="RemapSegment",
             mapping={22: 0, 11: 0, 13: 1, 211: 1, 2212: 1},
             default=2)

    Parameters
    ----------
    mapping : dict[int, int], optional
        Explicit ``{source_value: target_class}`` map. Mutually
        exclusive with ``scheme``.
    default : int, optional
        Class index for values not in ``mapping``. If ``mapping`` is
        given, default is ``max(mapping.values()) + 1``; if ``scheme``
        is given, scheme-specific default (4 for motif_5cls, 5 for
        pid_6cls). Can be overridden explicitly.
    scheme : str, optional
        One of ``'motif_5cls'``, ``'pid_6cls'``. Loads the built-in
        PDG→class map. Overridden by ``mapping`` if both are given.
    key : str, optional
        Which data-dict field to remap. Default ``'segment'``.
    ignore_value : int, optional
        Source values equal to this are written as-is (bypass default).
        Default ``-1`` so ignore-index sentinels survive remapping.
    """

    def __init__(self, mapping=None, default=None, scheme=None,
                 key='segment', ignore_value=-1):
        if mapping is None and scheme is None:
            raise ValueError("RemapSegment needs either `mapping` or `scheme`")
        if mapping is not None:
            self._map = {int(k): int(v) for k, v in mapping.items()}
            self._default = int(default) if default is not None \
                else max(self._map.values()) + 1
        else:
            if scheme not in _NAMED_SCHEMES:
                raise ValueError(f"Unknown scheme {scheme!r}; "
                                 f"pick from {list(_NAMED_SCHEMES)} or pass `mapping`")
            base_map, scheme_default = _NAMED_SCHEMES[scheme]
            self._map = dict(base_map)
            self._default = int(default) if default is not None else scheme_default
        self._key = key
        self._ignore_value = int(ignore_value)

    def __call__(self, data_dict):
        seg = data_dict.get(self._key)
        if seg is None:
            return data_dict

        seg = np.asarray(seg)
        orig_shape = seg.shape
        flat = seg.ravel()

        out = np.full(flat.shape, self._default, dtype=np.int32)
        # Preserve ignore sentinels
        ignore_mask = flat == self._ignore_value
        out[ignore_mask] = self._ignore_value
        # Apply the map
        for src, dst in self._map.items():
            out[(flat == src) & ~ignore_mask] = dst

        data_dict[self._key] = out.reshape(orig_shape)
        return data_dict


@TRANSFORMS.register_module()
class AggregateSensorHits:
    """Aggregate a LUCiD sensor event's multiple hits per PMT into one point.

    A raw LUCiD ``sensor`` event has several hits per PMT; this groups by
    ``sensor_idx`` and emits one point per PMT — ``coord`` (the shared PMT
    position), ``energy`` (summed PE), ``time`` (aggregated by
    ``time_aggregation``), ``sensor_idx`` (unique). It reads the ``modality``
    sub-dict (``MultiModalEventDataset`` emits nested dicts) and writes the
    aggregated arrays to the **top level** — the flat ``coord``/``energy``/
    ``time`` keys the event-SSL pipeline consumes — then drops the consumed
    sub-dict. This replaces the inline aggregation the dissolved
    ``LUCiDEventSSLDataset`` did (D32 / the colleague's registered-transform
    suggestion).

    ``time_aggregation`` ∈ ``{'earliest', 'mean', 'pe_weighted', 'first'}``
    (the LUCiDEventSSLDataset set): minimum / count-mean / PE-weighted-mean /
    first-hit time per PMT. When ``modality`` is absent (already flat) it
    operates on the top-level keys in place.
    """

    _STRATEGIES = ('earliest', 'mean', 'pe_weighted', 'first')

    def __init__(self, modality='sensor', time_aggregation='earliest',
                 coord_key='coord', energy_key='energy', time_key='time',
                 sensor_key='sensor_idx', flatten=True):
        if time_aggregation not in self._STRATEGIES:
            raise ValueError(
                f"time_aggregation must be one of {self._STRATEGIES}, "
                f"got {time_aggregation!r}")
        self.modality = modality
        self.time_aggregation = time_aggregation
        self.coord_key = coord_key
        self.energy_key = energy_key
        self.time_key = time_key
        self.sensor_key = sensor_key
        # flatten=True (default, legacy): lift the aggregated point cloud to the
        # TOP level and drop the sub-dict (the old event-SSL flat flow).
        # flatten=False keeps it NESTED in the modality sub-dict, which the new
        # flat-prefixed flow needs (Apply(on=) / MultiCrop(on=) /
        # Collect(parts=) all read a sub-dict).
        self.flatten = flatten

    def __call__(self, data_dict):
        sub = data_dict.get(self.modality)
        src = sub if isinstance(sub, dict) else data_dict
        sensor_idx = src.get(self.sensor_key)
        if sensor_idx is None:
            return data_dict
        agg = self._aggregate(
            np.asarray(sensor_idx).reshape(-1),
            np.asarray(src[self.coord_key]),
            np.asarray(src[self.energy_key]),
            np.asarray(src[self.time_key]))
        if isinstance(sub, dict) and not self.flatten:
            sub.update(agg)                       # keep nested (new-API flow)
        else:
            for k, v in agg.items():
                data_dict[k] = v
            if isinstance(sub, dict):             # lift out of the modality
                data_dict.pop(self.modality, None)
        return data_dict

    def _aggregate(self, sensor_idx, coord, energy, time):
        out = {self.coord_key: coord.astype(np.float32, copy=False),
               self.energy_key: energy.astype(np.float32, copy=False),
               self.time_key: time.astype(np.float32, copy=False),
               self.sensor_key: sensor_idx.astype(np.int64, copy=False)}
        if sensor_idx.size == 0:
            return out
        order = np.argsort(sensor_idx, kind='stable')
        s_sid = sensor_idx[order]
        uniq, starts = np.unique(s_sid, return_index=True)
        e_sorted = energy[order]
        t_sorted = time[order]
        energy_a = np.add.reduceat(e_sorted, starts, axis=0)
        if self.time_aggregation == 'earliest':
            time_a = np.minimum.reduceat(t_sorted, starts, axis=0)
        elif self.time_aggregation == 'mean':
            counts = np.diff(np.r_[starts, s_sid.shape[0]])
            counts = counts.reshape((-1,) + (1,) * (t_sorted.ndim - 1))
            time_a = np.add.reduceat(t_sorted, starts, axis=0) / counts
        elif self.time_aggregation == 'pe_weighted':
            weighted = np.add.reduceat(t_sorted * e_sorted, starts, axis=0)
            time_a = weighted / np.maximum(energy_a, 1.0e-6)
        else:  # 'first'
            time_a = t_sorted[starts]
        out[self.coord_key] = coord[order][starts].astype(np.float32, copy=False)
        out[self.energy_key] = energy_a.astype(np.float32, copy=False)
        out[self.time_key] = time_a.astype(np.float32, copy=False)
        out[self.sensor_key] = uniq.astype(np.int64, copy=False)
        return out


@TRANSFORMS.register_module()
class Densify:
    """Scatter sparse COO sensor planes into dense ``(n_wires, n_ticks)`` images.

    Operates on a ``sensor`` sub-dict (wrap in
    ``Apply(on='sensor', ...)``). Reads ``sub['raw'][label]``
    (``{'wire', 'time', 'value'}``, already absolute indices + pedestal-
    subtracted by the reader) and the per-plane grid extent from
    ``sub['shape'][label] = (n_wires, n_ticks)``. Writes
    ``sub['dense'][label] = (n_wires, n_ticks) float32`` and **keeps** the point
    cloud (``coord`` / ``energy`` / ``raw``) intact.

    Wire readout only — a dense 2-D image is meaningless for pixel readout, so
    ``on_pixel='raise'`` (default) errors and ``on_pixel='skip'`` no-ops, letting
    one config run mixed datasets.

    Parameters
    ----------
    fill : float
        Value for empty (unhit) cells. Default ``0.0`` — matches the reader's
        pedestal-subtracted convention (empty = baseline = 0).
    dtype : str
        Output dtype. Default ``'float32'``.
    on_pixel : {'raise', 'skip'}
        Behaviour when the modality is pixel readout.
    require_shape : bool
        If ``True`` (default), raise when a plane has no ``shape`` entry. If
        ``False``, fall back to data-inferred extents (``max+1``) — note this is
        event-dependent and breaks fixed-geometry batching.
    dense_key : str
        Sub-dict key to write. Default ``'dense'``.
    """

    scope = 'any'  # a per-event sub-dict or a collated batch (dispatches)

    def __init__(self, geom=None, *, modality=None, fill=0.0, dtype='float32',
                 on_pixel='raise', require_shape=True, dense_key='dense',
                 assert_unique=True, wire_key='wire', time_key='time',
                 value_key='value', plane_key='plane_gid', offset_key='offset'):
        if on_pixel not in ('raise', 'skip'):
            raise ValueError(f"on_pixel must be 'raise' or 'skip', got {on_pixel!r}")
        self.fill = float(fill)
        self.dtype = dtype
        self.on_pixel = on_pixel
        self.require_shape = bool(require_shape)
        self.dense_key = dense_key
        self.assert_unique = bool(assert_unique)
        # flat collated-batch path (post-collate, torch): geom + the flat COO keys.
        self.geom = geom
        self.modality = modality
        self.wire_key, self.time_key, self.value_key = wire_key, time_key, value_key
        self.plane_key, self.offset_key = plane_key, offset_key

    def __call__(self, data):
        # DISPATCH: a post-collate collated batch carries the flat
        # ``<mod>_offset`` key (added by Collect/collate); a per-event sensor
        # sub-dict never does. Same op (scatter COO -> grid), scope='any'; place it after ToDevice for the on-GPU path.
        pfx = f'{self.modality}_' if self.modality is not None else ''
        if (pfx + self.offset_key) in data:
            return self._densify_batch(data)
        sub = data
        if sub.get('readout_type') == 'pixel':
            if self.on_pixel == 'raise':
                raise ValueError(
                    "Densify supports wire readout only; got pixel. Pass "
                    "on_pixel='skip' to no-op on pixel streams.")
            return sub

        raw = sub.get('raw', {})
        shapes = sub.get('shape', {})
        out = {}
        for label, cols in raw.items():
            wire_raw = np.asarray(cols['wire'])
            time_raw = np.asarray(cols['time'])
            if not (np.issubdtype(wire_raw.dtype, np.integer)
                    and np.issubdtype(time_raw.dtype, np.integer)):
                raise TypeError(
                    f"Densify: plane {label!r} wire/time must be integer grid "
                    f"indices (got {wire_raw.dtype}/{time_raw.dtype}); densify "
                    "reads the immutable raw COO, never a mutated float coord.")
            wire = wire_raw.astype(np.intp, copy=False)
            time = time_raw.astype(np.intp, copy=False)
            val = np.asarray(cols['value']).astype(self.dtype, copy=False)

            if label in shapes:
                n_wires, n_ticks = int(shapes[label][0]), int(shapes[label][1])
            elif self.require_shape:
                raise KeyError(
                    f"Densify: no shape for plane {label!r}. Surface "
                    "n_wires/num_time_steps from the sensor reader, or pass "
                    "require_shape=False to infer extents from the data.")
            else:
                n_wires = int(wire.max()) + 1 if wire.size else 0
                n_ticks = int(time.max()) + 1 if time.size else 0

            img = np.full((n_wires, n_ticks), self.fill, dtype=self.dtype)
            if wire.size:
                if self.assert_unique:
                    # production sparse COO is duplicate-free; a duplicate
                    # (wire,time) makes the scatter ambiguous (assignment last-wins
                    # vs index_add_ sum diverge), so catch it rather than silently
                    # pick a convention.
                    flat = wire.astype(np.int64) * n_ticks + time.astype(np.int64)
                    if np.unique(flat).size != flat.size:
                        raise ValueError(
                            f"Densify: duplicate (wire,time) in plane {label!r} "
                            "— sparse COO must be unique per cell.")
                img[wire, time] = val
            out[label] = img

        sub[self.dense_key] = out
        return sub

    def _densify_batch(self, batch):
        """Post-collate path: scatter the flat collated COO (``<mod>_wire/.../offset``)
        into per-plane grids ``<mod>_dense = {gid: (B, W, T)}`` via the torch scatter
        in :mod:`dense_ops` — born on whatever device the inputs are on (GPU after
        ToDevice). Same per-event-independent op as the sub-dict path."""
        from . import dense_ops
        pfx = f'{self.modality}_' if self.modality is not None else ''
        m = self.modality if self.modality is not None else '<bare batch>'
        wire = batch[pfx + self.wire_key]
        off = batch[pfx + self.offset_key]
        n = wire.reshape(-1).shape[0]
        if off.numel() and int(off[-1]) != n:
            raise ValueError(
                f"Densify({m!r}): offset total {int(off[-1])} != {n} raw-COO rows "
                f"({pfx + self.wire_key!r}). A coord-mutating transform "
                "(GridSample/SphereCrop/RandomDropout) ran on this part pre-collate "
                "— densify needs the raw COO aligned with offset. Voxelize a SEPARATE "
                "sparse view, not the one you densify.")
        batch[pfx + self.dense_key] = dense_ops.densify(
            wire, batch[pfx + self.time_key], batch[pfx + self.value_key],
            batch[pfx + self.plane_key], off, self.geom)
        # one (W, T) grid per event, stacked: whole-event, not rows of the part
        # it is prefixed with (split_event takes event i's grid, not rows)
        if '_roles' in batch:
            batch['_roles'] = {**batch['_roles'], pfx + self.dense_key: _roles.EVENT}
        return batch


# ── noise and the ADC on the dense wire sensor (batch transforms) ───────────────
# The JAXTPC sensor files are noise-free. After Collect, sensor_tail(noise=True)
# is ToDevice -> Densify -> AddNoise -> Digitize: the batch carries ``dense``
# (the clean planes) and ``noisy`` (noise + 12-bit ADC), {plane_gid: (B, W, T)}.
# The model is pimm_data.noise, a verbatim copy of helix helix/tpc/noise.py
# (helix pins the two equal): incoherent (shaped series + white, by wire length)
# plus coherent per 64-wire group (coh_ratio x the plane's median intrinsic RMS,
# per-group log-normal spread coh_group_sigma). Device-agnostic: they run where
# the grids are. Seeds per event: content_seed(name, base_seed, _epoch, _rank),
# so an event's noise does not depend on its batch position and a new epoch is a
# new realisation (reproducible on one device type, not across devices).

DEFAULT_GEOM = 'cubic_wireplane_geometry.json'


def _registry(geom):
    """A registry dict as is; a JSON path (default the packaged one) loaded."""
    geom = DEFAULT_GEOM if geom is None else geom
    return load_plane_registry(geom) if isinstance(geom, str) else geom


def _seeds(batch, base_seed, n):
    names = batch.get('name')
    names = [names] if isinstance(names, str) else names
    if not names:
        warnings.warn("AddNoise: the batch has no 'name'; seeding by batch position, which "
                      "is not reproducible across shuffles. Collect passes 'name' through.",
                      RuntimeWarning, stacklevel=3)
        names = [f'_idx{i}' for i in range(n)]
    epoch, rank = (int(batch.get(k, 0)) for k in ('_epoch', '_rank'))
    return [content_seed(nm, base_seed, epoch, rank) for nm in names]


def _grids(batch, key, who):
    grids = batch.get(key)
    if not grids:
        raise KeyError(f"{who}: no {key!r} in the batch; put Densify before it")
    return grids


@TRANSFORMS.register_module()
class AddNoise:
    """Detector noise on the dense grids ``batch[key]``, written to
    ``batch[out_key]``; ``batch[key]`` stays clean. ``out_key=key`` noises in
    place (explicit opt-in).

    coherent, incoherent : the two components.
    coh_ratio : median coherent RMS over the plane's median intrinsic RMS.
    coh_group_sigma : sd of log of the per-group coherent level.
    spectrum : the series spectrum, ``'microboone'`` (measured, packaged) or
        ``(freqs_hz, amps)``; ``None`` is white.
    Group size (64) and ENC (0.90, 0.79, 0.22) are :mod:`pimm_data.noise` defaults.
    """

    scope = 'batch'

    def __init__(self, geom=None, *, coherent=True, incoherent=True,
                 coh_ratio=noise.DEFAULT_COH_RATIO,
                 coh_group_sigma=noise.DEFAULT_COH_GROUP_SIGMA,
                 spectrum=noise.DEFAULT_SERIES_SPECTRUM, base_seed=0,
                 key='dense', out_key='noisy'):
        self.geom = _registry(geom)
        self.key, self.out_key = key, out_key
        self.base_seed = int(base_seed)
        self.kw = dict(coherent=bool(coherent), incoherent=bool(incoherent),
                       coh_ratio=float(coh_ratio), coh_group_sigma=float(coh_group_sigma),
                       series_spectrum=noise.resolve_series_spectrum(spectrum))

    def __call__(self, batch):
        grids = _grids(batch, self.key, 'AddNoise')
        for gid, g in grids.items():
            e = self.geom.get(int(gid))
            if e is None or tuple(g.shape[1:]) != (e['n_wires'], e['n_ticks']):
                raise ValueError(f"AddNoise: plane {gid} is {tuple(g.shape[1:])}, the "
                                 f"geometry's {e and (e['n_wires'], e['n_ticks'])}")
        seeds = _seeds(batch, self.base_seed, next(iter(grids.values())).shape[0])
        inplace = self.out_key == self.key
        out = {int(g): (x if inplace else x.clone()).float() for g, x in grids.items()}
        batch[self.out_key] = noise.add_intrinsic_noise(out, self.geom, seeds=seeds, **self.kw)
        return batch


@TRANSFORMS.register_module()
class Digitize:
    """The ADC on ``batch[key]`` in place: ``round(x + pedestal)`` clipped to
    ``n_bits``, minus the pedestal (integer ADC codes, baseline 0)."""

    scope = 'batch'

    def __init__(self, geom=None, *, n_bits=12, key='noisy'):
        self.geom, self.key, self.n_bits = _registry(geom), key, int(n_bits)

    def __call__(self, batch):
        grids = _grids(batch, self.key, 'Digitize')
        batch[self.key] = noise.digitize(
            grids, {int(g): self.geom[int(g)]['pedestal'] for g in grids}, n_bits=self.n_bits)
        return batch


def sensor_tail(noise=False, *, device='cuda', geom=None, modality=None):
    """The transforms after a ``Collect(part='sensor', keys=('wire', 'time',
    'value', 'plane_gid'))``: ``ToDevice -> Densify [-> AddNoise -> Digitize]``,
    as config dicts.

    noise : False (the clean sensor only), True (the default model), or a dict
        of ``AddNoise`` arguments (``coh_ratio``, ``coherent``, ``base_seed``, ...).
    device : where the grids are built and noised (``'cuda'``, ``'cpu'``).
    geom : plane registry or geometry JSON; default the packaged doraemon one.
    modality : the Collect prefix: None after ``Collect(part='sensor')`` (bare
        keys), ``'sensor'`` after ``Collect(parts={'sensor': ..., ...})``.

    The batch carries ``dense``, the clean sensor, always; with noise also
    ``noisy``, the same planes with the noise and the ADC (``sensor_dense`` /
    ``sensor_noisy`` with ``modality='sensor'``).
    """
    geom = _registry(geom)
    kw = {} if noise is True else dict(noise or {})
    pfx = f'{modality}_' if modality else ''
    out = [dict(type='ToDevice', device=device),
           dict(type='Densify', geom=geom, modality=modality)]
    if noise:
        kw.setdefault('key', pfx + 'dense')
        key = kw.setdefault('out_key', pfx + 'noisy')
        out += [dict(type='AddNoise', geom=geom, **kw),
                dict(type='Digitize', geom=geom, key=key)]
    return out
