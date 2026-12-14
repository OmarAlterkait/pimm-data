"""
JAXTPCDataset — the doraemon LArTPC production (dprod: edep-sim, JAXTPC,
pysupera; ``docs/DORAEMON.md``).

Per readout (wire or pixel), a campaign's ``data/`` directory holds (format 4;
``docs/DORAEMON.md``):

* ``edepsim/`` — every Geant4 step, one ``_step.h5`` file per edep-sim job, in
  position order and with no particle identity; beside it the job's
  ``_mctruth.h5`` (truth: the steps' track ids and momenta, read only with
  ``step_truth=True``)
* ``jaxtpc_<ro>/`` — per task: ``step_deposit`` (the steps inside each volume,
  their charge, photons, JAXTPC group and in-window bits), ``hits`` (the
  readout per group, groups numbered per plane), ``sensor`` (the readout) and
  ``corr`` (truth: the volume group of each hits group, read only when
  correspondence is asked for: ``labels=``, ``keypoints=``, ``sensor_group=``)
* ``supera_<ro>/`` — per task: pysupera's label file, read when ``labels=``
  or ``keypoints=`` is set

Modalities: ``'step'``, ``'sensor'``, ``'hits'``. Returns a **nested** dict::

    {
      'step':   {'coord': (N,3), 'energy': (N,1), 'volume_id', 'group',
                 'in_window', 'charge', 'photons', 'qs', ...,
                 ['track_id', 'p']},                      # step_truth=True
      'sensor': {'coord': (M,D), 'energy': (M,1), 'plane_id', 'raw', ...},
      'hits':   {'coord': (E,D), 'energy': (E,1), 'plane_id', 'plane_group',
                 ['group'], ...},                         # group: with corr
      'group':  {'volume': (G,), ['fragment': (G,)]},
      # labels= / keypoints= only:
      'particle': {...}, 'interaction': {...},
      'name': str, 'split': str,
    }

``step.group`` and ``hits.group`` reference the same ``group`` rows (JAXTPC's
groups, event-wide); ``group.fragment`` references ``particle``. Missing
modalities have no top-level key.

What a model is given and what is truth: the points' coordinates and values,
``step.group`` (a group is a few consecutive steps of one particle; visible by
design) and ``hits.plane_group`` (the hits block, numbered per plane) carry no
particle order or identity. ``hits.group`` (the link between hits, planes and
steps), ``sensor.group``, ``step.track_id`` / ``step.p`` and everything from the
label file are truth.
"""

import logging

import numpy as np

from .builder import DATASETS
from ._dataset_base import ShardEventDataset
from . import _keypoints, _resolve
from .readers.edepsim_step import EdepSimStepReader
from .readers.jaxtpc_step_deposit import JAXTPCStepDepositReader
from .readers.jaxtpc_sensor import JAXTPCSensorReader
from .readers.jaxtpc_hits import COORDS, WIRE_PLANES, JAXTPCHitsReader
from .readers.jaxtpc_label import JAXTPCLabelReader
from .readers.jaxtpc_corr import JAXTPCCorrReader

log = logging.getLogger(__name__)

# Wire-readout plane types, in canonical order. A plane label is
# ``volume_{v}_{T}`` (T in WIRE_PLANES) or ``volume_{v}_Pixel``.


def canonical_plane_id(label):
    """Stable, file-independent global id for a plane label.

    ``volume_{v}_{U|V|Y}`` -> ``v * 3 + {U:0,V:1,Y:2}``; ``volume_{v}_Pixel`` -> ``v``.
    Unlike the per-event positional ``plane_id`` (a dense index into the planes
    present *in that event*), this never shifts when a plane is empty or under
    ``volume=`` filtering, so a downstream densify can key per-plane grids/geometry
    by it consistently across a batch.
    """
    parts = label.split('_')
    if len(parts) != 3 or parts[0] != 'volume':
        raise ValueError(
            f"canonical_plane_id: expected a 'volume_{{v}}_{{U|V|Y|Pixel}}' label, "
            f"got {label!r}")
    try:
        v = int(parts[1])
    except ValueError:
        raise ValueError(f"canonical_plane_id: non-integer volume in {label!r}")
    t = parts[2]
    if t == 'Pixel':
        # NOTE: pixel ids share the integer space with wire ids by volume; the
        # dense path is wire-only (plane_geometry() returns {} for pixel), so a
        # mixed wire+pixel registry is unsupported.
        return v
    if t not in WIRE_PLANES:
        raise ValueError(
            f"canonical_plane_id: unknown plane type {t!r} in {label!r} "
            f"(expected one of {WIRE_PLANES} or 'Pixel')")
    return v * len(WIRE_PLANES) + WIRE_PLANES.index(t)


@DATASETS.register_module()
class JAXTPCDataset(ShardEventDataset):
    """The doraemon LArTPC production, one readout, nested per-modality output.

    The point clouds carry one truth reference, ``group`` (the JAXTPC group:
    the key step and hits share). Labels are lookups from it into pysupera's
    label file, read when ``labels=`` or ``keypoints=`` is set
    (``docs/LABELS.md``).

    Parameters
    ----------
    data_root : str
        A dprod campaign's ``data/`` directory.
    readout : str
        ``'wire'`` or ``'pixel'``.
    tasks : str or list[str]
        Task tokens (``'j000000-000004'``) or glob patterns over them; the
        split unit (a task is 1,000 events). ``'*'``: every task.
    bucket : str
        Glob pattern over the job buckets (``'j000000'``).
    modalities : tuple[str]
        Any non-empty subset of ``'step'``, ``'sensor'``, ``'hits'``.
    volume : int or None
        Load only this volume. ``None`` = all volumes.
    labels : tuple[str], 'all' or None
        Write these per-point labels on ``step`` / ``hits``. A panoptic level
        name (``'pysupera'`` — pysupera's own target —, ``'fragment'``,
        ``'particle'``, ``'interaction'``, :data:`pimm_data._resolve.LEVELS`)
        stands for that level's class and instance keys. ``'all'``: classes
        ``segment_motif`` (shower, track, michel, delta, le), ``segment_pid``
        (photon, electron, muon, pion, proton, le); ids ``instance_fragment``,
        ``instance_particle`` (rows of ``particle``), ``instance_interaction``
        (rows of ``interaction``). Object properties broadcast to points,
        only when named: ``segment_pdg``, ``is_primary``, ``momentum``,
        ``vertex`` (``(N, 3)``). The tables (``particle``, ``interaction``)
        come with any of them.
    keypoints : tuple[str], 'all' or None
        pysupera's keypoints, in 3D, in the detector frame
        (``pimm_data._keypoints``): ``'all'`` (particle first / last visible
        point and the interaction vertex), ``'particle'``, ``'fragment'``
        (fragment first / last points), or kind names. With ``step`` loaded
        they are step's second row-space (``keypoint``, ``keypoint_*``),
        moved by step's geometric transforms with ``coord``; otherwise a part
        ``keypoint``. ``keypoint_nominal`` / ``keypoint_volume`` /
        ``keypoint_valid``: the same point in the hits' nominal drift frame
        (needs pysupera 4.3 label files; older ones raise).
    le_is_stuff : bool
        Low-energy scatters are stuff, as in PILArNet: -1 in
        ``instance_fragment`` where the motif is le, in ``instance_particle``
        where the pid is le; never in ``instance_interaction``.
    momentum : str
        The per-point ``momentum``: ``|p|`` of the instance at creation
        (``'start'``) or at its first visible step (``'first'``).
    in_window_only : bool
        Keep only the steps whose charge reaches some plane of this readout
        inside its window: what the detector recorded (the default).
        ``False`` keeps every Geant4 step, and ``step.in_window`` says which
        were recorded. Only steps are selected; other modalities ignore it.
    include_physics : bool
        Also read the steps' ``dx``, ``theta``, ``phi``, ``t0_us``,
        ``charge``, ``photons``.
    step_truth : bool
        Give each step its Geant4 ``track_id`` (the particle's row in the
        edep-sim mctruth file; ``('label', 'track')``) and ``p`` (|momentum| at
        the start of the step, MeV/c), read from the mctruth file through
        ``steps/step_row``. Truth, never a model input.
    hits_on_sensor_only : bool
        Drop the hits whose cell (plane and coordinates) is not a sensor
        cell. Wire hits are not gated on the sensor; pixel hits are stored
        on sensor cells only (f3_10k: 2 of 473M off it). Reads the sensor
        file.
    sensor_group : bool
        Give each sensor cell a ``group`` (``('ref', 'group')``): the group
        of the largest-|charge| hit in that cell, -1 for a cell no hit is
        in; equal largest |charge| (stored charges are integers): the first
        such hit in file order (blocks in position order). With ``labels=``,
        sensor cells are labelled through it like step and hits. Reads the
        hits and corr files.
    allow_partial : bool
        A task missing a file, or an event missing from a file, raises by
        default; True warns and reads what every modality has.
    transform : list or None
        Transform pipeline.
    loop, max_len, ignore_index : standard dataset parameters.
    num_time_steps, n_wires_per_plane, pedestal_per_plane,
    wire_lengths_per_plane : sensor geometry overrides for the dense path.
    """

    VALID_MODALITIES = ('step', 'sensor', 'hits')
    EXTRA_READERS = ('label', 'step_deposit', 'corr')

    def __init__(
        self,
        data_root,
        readout='wire',
        tasks='*',
        bucket='*',
        modalities=('step',),
        volume=None,
        labels=None,
        keypoints=None,
        le_is_stuff=True,
        momentum='start',
        in_window_only=True,
        include_physics=True,
        step_truth=False,
        hits_on_sensor_only=False,
        sensor_group=False,
        transform=None,
        loop=1,
        max_len=-1,
        ignore_index=-1,
        allow_partial=False,
        num_time_steps=None,
        n_wires_per_plane=None,
        pedestal_per_plane=None,
        wire_lengths_per_plane=None,
    ):
        if readout not in ('wire', 'pixel'):
            raise ValueError(f"readout={readout!r}: 'wire' or 'pixel'")
        _require_blosc()
        self._modalities = tuple(modalities)
        self._validate_modalities(self._modalities)
        self._wire_lengths_per_plane = dict(wire_lengths_per_plane or {})
        if labels is not None:
            labels = _resolve.expand(labels)
            if not {'step', 'hits'} & set(self._modalities) \
                    and not sensor_group:
                raise ValueError(
                    "labels= labels step or hits points, or sensor cells with "
                    f"sensor_group=True; modalities={self._modalities} has "
                    "neither.")
        elif momentum != 'start':
            raise ValueError("momentum= shapes the momentum label; it needs "
                             "labels=.")
        if momentum not in ('start', 'first'):
            raise ValueError(f"momentum={momentum!r}: 'start' or 'first'.")
        if keypoints is not None:
            keypoints = _keypoints.expand(keypoints)
        if hits_on_sensor_only and 'hits' not in self._modalities:
            raise ValueError("hits_on_sensor_only= selects hits; modalities="
                             f"{self._modalities} has no 'hits'")
        if sensor_group and 'sensor' not in self._modalities:
            raise ValueError("sensor_group= labels sensor cells; modalities="
                             f"{self._modalities} has no 'sensor'")
        self._hits_on_sensor_only = hits_on_sensor_only
        self._sensor_group = sensor_group
        self._keypoints = keypoints
        self._readout_type = readout
        self._volume = volume
        self._labels = labels
        self._le_is_stuff = le_is_stuff
        self._momentum = momentum
        self._in_window_only = in_window_only
        self._include_physics = include_physics
        self._max_len = max_len
        self._allow_partial = allow_partial
        use_label = labels is not None or keypoints is not None

        files = production_files(data_root, readout, tasks=tasks, bucket=bucket)
        # both options match hits to sensor cells: both files are read
        read = set(self._modalities) | (
            {'sensor', 'hits'} if hits_on_sensor_only or sensor_group else set())
        # step_deposit: the steps' readout view, and every event's group
        # count (whenever groups are referenced)
        groups = bool({'step', 'hits'} & read) or sensor_group
        # hits groups are linked to the volume groups only by corr (truth)
        corr = 'hits' in read and (use_label or sensor_group)
        need = sorted(read) + (['step_deposit'] if groups else []) + (
            ['label'] if use_label else []) + (['corr'] if corr else [])
        missing = [m for m in need if not files.get(m)]
        if missing:
            raise ValueError(f"no {missing} files under {data_root!r} "
                             f"(readout={readout!r}, tasks={tasks!r})")
        _require_format4(f for m in ('sensor', 'hits', 'step_deposit', 'corr')
                         if m in need for f in files[m])
        if step_truth and 'step' not in self._modalities:
            raise ValueError("step_truth= adds truth to steps; modalities="
                             f"{self._modalities} has no 'step'")

        self.step_reader = self.step_deposit_reader = None
        self.sensor_reader = self.hits_reader = self.label_reader = None
        self.corr_reader = None
        if volume is not None:
            planes = ([f'volume_{volume}_Pixel'] if readout == 'pixel' else
                      [f'volume_{volume}_{p}' for p in WIRE_PLANES])
        else:
            planes = 'all'
        if 'step' in self._modalities:
            # step_deposit pairs with the task; each of its entries names the
            # edep-sim job and entry that hold the event's steps
            self.step_reader = EdepSimStepReader(
                files['step'], include_physics=include_physics, truth=step_truth)
        if groups:
            self.step_deposit_reader = JAXTPCStepDepositReader(
                files['step_deposit'], volume=volume)
        if 'sensor' in read:
            self.sensor_reader = JAXTPCSensorReader(
                files['sensor'], readout, planes=planes,
                n_wires_per_plane=n_wires_per_plane,
                num_time_steps=num_time_steps,
                pedestal_per_plane=pedestal_per_plane)
        if 'hits' in read:
            self.hits_reader = JAXTPCHitsReader(files['hits'], readout,
                                                planes=planes)
        if use_label:
            self.label_reader = JAXTPCLabelReader(files['label'], volume=volume)
        if corr:
            self.corr_reader = JAXTPCCorrReader(files['corr'], planes=planes)

        self._canonical_reader = (self.step_deposit_reader or self.hits_reader
                                  or self.sensor_reader or self.label_reader)
        if volume is not None:
            from ._shard_meta import read_shard_meta
            n_vol = read_shard_meta(self._canonical_reader.h5_files[0])[
                'config_attrs'].get('n_volumes')
            if n_vol is not None and not 0 <= volume < int(n_vol):
                raise ValueError(f"volume={volume}: the detector has {n_vol}")
        self._build_joint_index(
            source_label=f"JAXTPCDataset({data_root!r}, {readout!r})",
            exclude=('step',))
        if self.step_reader is not None:
            self._check_step_event_ids()

        super().__init__(split=readout, data_root=data_root,
                         transform=transform, ignore_index=ignore_index,
                         loop=loop)
        if len(self.data_list) == 0:
            raise ValueError(f"JAXTPCDataset({data_root!r}, {readout!r}, "
                             f"tasks={tasks!r}): no events")

    def get_data(self, idx):
        """Load one event as a nested dict (schema: see module docstring)."""
        real_idx = self.data_list[idx % len(self.data_list)]
        data = {'name': self.get_data_name(real_idx), 'split': self.split}

        label = None
        if self.label_reader is not None:
            label = self.label_reader.read_event(real_idx)
        refs = {}             # part -> (planes, per-plane volume-local groups)
        hits = sensor = sensor_gid = None
        if self.hits_reader is not None:
            hits = self.hits_reader.read_event(real_idx)
            if self.corr_reader is not None:
                corr = self.corr_reader.read_event(real_idx)
                for p, h in hits.items():
                    m = corr[p]
                    if len(h['plane_group']) and h['plane_group'].max() >= len(m):
                        raise ValueError(f"{p}: hits groups beyond the corr file's "
                                         f"{len(m)} — not the same event")
                    h['group_id'] = m[h['plane_group']]
        if self.sensor_reader is not None:
            sensor = self.sensor_reader.read_event(real_idx)
        if self._hits_on_sensor_only or self._sensor_group:
            hits, g = self._match_cells(hits, sensor,
                                        self._hits_on_sensor_only,
                                        self._sensor_group)
            sensor_gid = g if self._sensor_group else None
        if sensor_gid is not None:
            refs['sensor'] = (sorted(sensor), [sensor_gid[p] for p in
                                               sorted(sensor)])
        if hits is not None:
            if self.corr_reader is not None:
                refs['hits'] = (sorted(hits), [hits[p]['group_id'] for p in
                                               sorted(hits)])
            if 'hits' in self._modalities:
                data['hits'] = self._build_hits_cloud(hits)
        if 'sensor' in self._modalities:
            data['sensor'] = self._build_sensor_cloud(sensor)
            data['sensor']['name'] = data['name']
        n_groups = None
        if self.step_reader is not None:
            fi, num = self.step_deposit_reader.locate(real_idx)
            meta = self.step_deposit_reader._shard_meta(fi)
            data['step'] = self.step_reader.read(
                meta['job_ids'][num], meta['job_events'][num],
                meta['event_ids'][num])
            if 'track_id' in data['step']:            # step_truth=True
                data['step'].setdefault('_roles', {})['track_id'] = ('label', 'track')
            n_groups = self._join_step_deposit(
                data['step'], self.step_deposit_reader.read_event(real_idx))
        elif self.step_deposit_reader is not None:
            n_groups = self.step_deposit_reader.group_counts(real_idx)

        self._build_relations(data, label, refs, n_groups)
        if label is not None:
            if self._labels:
                for on in ('step', 'hits', 'sensor'):
                    # a point's labels are its group's: resolved per group
                    _resolve.resolve_by_group(data, on, self._labels,
                                              momentum=self._momentum,
                                              le_is_stuff=self._le_is_stuff)
            if self._keypoints:
                _keypoints.attach(
                    data, _keypoints.build(data, self._keypoints,
                                           le_is_stuff=self._le_is_stuff),
                    'step' if 'step' in data else 'keypoint')
        return data

    # ------------------------------------------------------------------
    # Per-modality builders
    # ------------------------------------------------------------------

    def _check_step_event_ids(self):
        """Every event's edep-sim job must have its step file
        (``/dprod/events`` ``job_id`` of step_deposit's entries)."""
        r = self.step_deposit_reader
        jobs = []
        for fi, events in enumerate(r.indices):
            j = r._shard_meta(fi).get('job_ids')
            if j is None:
                raise ValueError(f"{r.h5_files[fi]}: no /dprod/events job_id")
            jobs.append(j[events])
        jobs = np.unique(np.concatenate(jobs)) if jobs else np.zeros(0, int)
        miss = jobs[~self.step_reader.has_jobs(jobs)]
        if len(miss):
            raise ValueError(
                f"edep-sim jobs {miss[:5].tolist()}... ({len(miss)}) have no "
                f"step file: no edep-sim step file for their events")

    def _join_step_deposit(self, st, sd):
        """The readout simulation's view of the steps.

        Each step gets its ``volume_id`` (-1: in no volume), ``group``
        (event-wide row of ``group``; -1 outside), ``charge`` / ``photons``
        (NaN outside), ``in_window`` (1 when its charge reaches some plane
        inside the readout window) and ``qs`` (its share of its group's
        charge: the weight that splits a hit's charge over the steps of its
        group). Then ``volume=`` and ``in_window_only=`` select steps, in
        file order. Returns ``{volume: n_groups}``."""
        n = len(st['coord'])
        vid = np.full(n, -1, np.int32)
        grp = np.full(n, -1, np.int32)
        inw = np.zeros(n, np.int32)
        q = np.full(n, np.nan, np.float32)
        ph = np.full(n, np.nan, np.float32)
        n_groups = {v: d['n_groups'] for v, d in sd.items()}
        base = _group_base(n_groups)
        for v, d in sd.items():
            r = d['rows']
            if len(r) and r[-1] >= n:
                raise ValueError(f"step_deposit volume {v}: row {int(r[-1])}, "
                                 f"the step file has {n} steps")
            if (vid[r] >= 0).any():
                raise ValueError(f"step_deposit volume {v}: steps already in "
                                 "another volume")
            vid[r] = v
            grp[r] = d['group'] + base[v]
            inw[r] = d['in_window'] != 0
            q[r] = d['charge']
            ph[r] = d['photons']
        ok = grp >= 0
        tot = np.bincount(grp[ok], weights=q[ok].astype(np.float64),
                          minlength=sum(n_groups.values()))
        qs = np.full(n, np.nan, np.float32)
        qs[ok] = q[ok] / np.maximum(tot[grp[ok]], 1e-30)
        # a group whose steps carry no charge: equal shares
        cnt = np.bincount(grp[ok], minlength=len(tot))
        dead = ok.copy()                   # no group at all: nothing to index
        dead[ok] = tot[grp[ok]] <= 0
        qs[dead] = 1.0 / cnt[grp[dead]]
        st['volume_id'] = vid[:, None]
        st['group'] = grp
        st['in_window'] = inw[:, None]
        st['qs'] = qs[:, None]
        if self._include_physics:
            st['charge'], st['photons'] = q[:, None], ph[:, None]
        st.setdefault('_roles', {})['group'] = ('ref', 'group')
        keep = None
        if self._volume is not None:
            keep = vid == self._volume
        if self._in_window_only:
            keep = (inw == 1) if keep is None else keep & (inw == 1)
        if keep is not None:
            for k, a in list(st.items()):
                if isinstance(a, np.ndarray) and len(a) == n:
                    st[k] = a[keep]
        return n_groups

    def _build_sensor_cloud(self, raw):
        """The planes' sensor cells as one cloud, plus the per-plane arrays
        (``raw``) and, for wire, the dense-path inputs: the flat ``wire`` /
        ``time`` / ``value`` / ``plane_gid`` scatter and each plane's grid
        ``shape`` and ``pedestal``."""
        planes, coord, energy, plane_id = self._merge_planes(raw, 'value')
        sub = {'coord': coord, 'energy': energy, 'plane_id': plane_id,
               'planes': planes, 'raw': raw,
               'readout_type': self._readout_type}
        if self._readout_type == 'wire' and planes:
            r = self.sensor_reader
            sub['shape'] = {p: (r.n_wires_per_plane[p], r.num_time_steps)
                            for p in planes}
            sub['pedestal'] = {p: r.pedestal_per_plane[p] for p in planes
                               if p in r.pedestal_per_plane}   # digitized
            sub['wire'] = coord[:, 0].astype(np.int32)
            sub['time'] = coord[:, 1].astype(np.int32)
            sub['value'] = energy[:, 0].copy()
            gid = np.array([canonical_plane_id(p) for p in planes], np.int32)
            sub['plane_gid'] = gid[plane_id[:, 0]]
        return sub

    def _wire_lengths_for(self, label, n_wires):
        """Per-wire lengths (m) for a plane: (n_wires,) array, or (lo,hi)->linspace."""
        ptype = label.split('_')[-1]
        spec = self._wire_lengths_per_plane.get(
            label, self._wire_lengths_per_plane.get(ptype))
        if spec is None:
            return None
        arr = np.asarray(spec, dtype=np.float32)
        if arr.ndim == 1 and arr.shape[0] == n_wires:
            return arr
        if arr.size == 2:
            return np.linspace(float(arr.flat[0]), float(arr.flat[1]),
                               n_wires, dtype=np.float32)
        raise ValueError(
            f"wire_lengths for {label!r}: expected ({n_wires},) array or "
            f"(lo, hi) pair, got shape {arr.shape}")

    def plane_geometry(self):
        """Canonical-plane-id -> geometry registry for the dense path:
        ``{gid: {'n_wires', 'n_ticks', 'pedestal', ['wire_lengths']}}`` from
        the sensor files' config plus ``wire_lengths_per_plane``
        (``wire_lengths`` only when configured: the incoherent-noise stage
        needs it). The post-collate densify / noise stages take this dict.
        Wire only; ``{}`` otherwise."""
        if self.sensor_reader is None or self._readout_type != 'wire':
            return {}
        r = self.sensor_reader
        geom = {}
        for label, nw in r.n_wires_per_plane.items():
            entry = {'n_wires': nw, 'n_ticks': r.num_time_steps}
            if label in r.pedestal_per_plane:
                entry['pedestal'] = r.pedestal_per_plane[label]
            wl = self._wire_lengths_for(label, nw)
            if wl is not None:
                entry['wire_lengths'] = wl
            geom[canonical_plane_id(label)] = entry
        return geom

    def _build_hits_cloud(self, raw):
        """The planes' hit entries as one cloud (``_build_relations`` adds
        ``group`` from the entries' volume-local group ids)."""
        planes, coord, energy, plane_id = self._merge_planes(raw, 'charge')
        out = {'coord': coord, 'energy': energy, 'plane_id': plane_id,
               'planes': planes, 'readout_type': self._readout_type}
        if planes:
            # the hits block of each entry, numbered per plane (unique within
            # a plane only; no link to other planes or to steps)
            out['plane_group'] = (np.concatenate([raw[p]['plane_group'] for p in planes])
                                  .astype(np.int32)[:, None])
        return out

    def _match_cells(self, hits, sensor, mask, group):
        """Hits against sensor cells, per plane (raw reader dicts). ``mask``:
        drop the hits on no sensor cell. ``group``: per sensor plane, each
        cell's volume-local group, that of the largest-|charge| hit in the
        cell, -1 for none (else None). Returns ``(hits, group)``."""
        cols = COORDS[self._readout_type]
        gid = {} if group else None
        for p in set(hits) | set(sensor):
            h = hits.get(p) or {c: np.zeros(0, np.int32)
                                for c in cols + ('group_id', 'charge')}
            s = sensor.get(p) or {c: np.zeros(0, np.int32) for c in cols}
            kh, ks = _cell_keys(cols, h, s)
            if mask and p in hits:
                keep = _in_sorted(kh, np.sort(ks))
                hits[p] = h = {k: a[keep] for k, a in h.items()}
                kh = kh[keep]
            if group and p in sensor:
                cell, _, top = _top_cells(kh, h['charge'])
                i = np.minimum(np.searchsorted(cell, ks),
                               max(len(cell) - 1, 0))
                gid[p] = (np.where(cell[i] == ks, h['group_id'][top][i], -1)
                          if len(cell) else np.full(len(ks), -1)
                          ).astype(np.int32)
        return hits, gid

    # ------------------------------------------------------------------
    # Relations: the group hub and the label tables (docs/LABELS.md)
    # ------------------------------------------------------------------

    def _build_relations(self, data, label, refs, n_groups):
        """The ``group`` part and the label tables (docs/LABELS.md).

        ``group`` has one row per JAXTPC group, event-wide: each volume's
        groups follow those of the volumes before it (pysupera numbers them
        so, since a particle can cross volumes). Its ``volume``, and with the
        label ``fragment`` (ref -> ``particle``: pysupera's fragment of the
        group, -1: none). A volume's group count is step_deposit's
        ``group_runs`` (read whenever groups are referenced) and the label's;
        they must agree. ``refs``: ``{part: (planes, per-plane volume-local group
        ids)}``; ``hits.group`` (and with ``sensor_group`` ``sensor.group``)
        references it like ``step.group``."""
        if n_groups is None and label is None and not refs:
            return                         # sensor alone: no groups
        per = dict(n_groups or {})
        if label is not None:
            lab = {int(k[1:]): vd['group_fragment'] for k, vd in label.items()
                   if k.startswith('v')}
            if n_groups is not None:
                for v in set(per) | set(lab):
                    a, b = per.get(v, 0), len(lab.get(v, ()))
                    if a != b:
                        raise ValueError(
                            f"volume {v}: {a} groups in step_deposit, {b} in "
                            "the label file — not the same event")
            per.update({v: len(g) for v, g in lab.items()})
        vols = sorted(per)
        base = _group_base(per)
        group = {'volume': np.concatenate(
            [np.full(per[v], v, np.int32) for v in vols]) if vols
            else np.zeros(0, np.int32), '_roles': {}}
        if label is not None:
            group['fragment'] = np.concatenate(
                [lab.get(v, np.full(per[v], -1, np.int32)) for v in vols]
            ).astype(np.int32) if vols else np.zeros(0, np.int32)
            group['_roles']['fragment'] = ('ref', 'particle')
        data['group'] = group

        for on, (planes, gids) in refs.items():
            if on not in data:
                continue
            out = []
            for plane, gid in zip(planes, gids):
                v = int(plane.split('_')[1])
                ok = gid >= 0              # a sensor cell with no hit: -1
                if (on == 'hits' and not ok.all()) or ok.any() and (
                        v not in per or gid[ok].max() >= per[v]):
                    raise ValueError(
                        f"{plane}: {on} group ids outside volume {v}'s "
                        f"{per.get(v, 0)} groups — not the same event")
                out.append(np.where(ok, gid + base.get(v, 0), -1))
            data[on]['group'] = (np.concatenate(out).astype(np.int32) if out
                                 else np.zeros(0, np.int32))
            data[on].setdefault('_roles', {})['group'] = ('ref', 'group')

        if label is not None:
            part = dict(label['particle'])
            part['_roles'] = {c: ('ref', 'particle') for c in (
                'fragment', 'instance', 'fragment_instance', 'fragment_parent',
                'instance_parent', 'parent', 'ancestor') if c in part}
            part['_roles']['interaction'] = ('ref', 'interaction')
            data['particle'] = part
            data['interaction'] = dict(label['interaction'], _roles={})

    def _merge_planes(self, raw, value_key):
        """``{plane: {coord cols..., value_key}}`` -> ``(planes, coord (M, D),
        energy (M, 1), plane_id (M, 1))``, planes sorted, plane_id their
        positions."""
        planes = sorted(raw)
        cols = COORDS[self._readout_type]
        n = [len(raw[p][value_key]) for p in planes]
        coord = np.empty((sum(n), len(cols)), np.float32)
        energy = np.empty((sum(n), 1), np.float32)
        plane_id = np.repeat(np.arange(len(planes), dtype=np.int32), n)[:, None]
        o = 0
        for p, k in zip(planes, n):
            for j, c in enumerate(cols):
                coord[o:o + k, j] = raw[p][c]
            energy[o:o + k, 0] = raw[p][value_key]
            o += k
        return planes, coord, energy, plane_id


def _require_format4(paths):
    """Every JAXTPC file must be format 4 (the format-3 layout, which ordered
    and numbered points by particle, is no longer read)."""
    from ._shard_meta import read_shard_meta
    for p in paths:
        v = read_shard_meta(p)['config_attrs'].get('format_version')
        if v is None or int(v) != 4:
            raise ValueError(f"{p}: JAXTPC format_version {v}, pimm-data reads 4 "
                             "(rewrite format-3 productions with JAXTPC "
                             "production/migrate_f3.py)")


def _require_blosc():
    """dprod writes every file blosc-zstd; without the filter h5py fails on
    the first read, deep inside, naming a plugin directory."""
    import h5py
    try:
        import hdf5plugin  # noqa: F401  (registers the filters)
    except ImportError:
        pass
    if not h5py.h5z.filter_avail(32001):
        raise ImportError("the doraemon files are blosc-compressed and this "
                          "h5py has no blosc filter: pip install hdf5plugin")


def campaign_tasks(data_root, readout, bucket='*'):
    """The task tokens (``j000000-000004``) of a campaign whose files are all
    written: step_deposit, hits, sensor and the label file (a file being
    written is still ``.tmp``). Sorted; the unit to split a campaign by."""
    import glob
    import os
    j = os.path.join
    out = []
    for d in sorted(glob.glob(j(data_root, f'jaxtpc_{readout}', bucket,
                                f'jaxtpc_{readout}_*'))):
        t = os.path.basename(d)[len(f'jaxtpc_{readout}_'):]
        b = os.path.basename(os.path.dirname(d))
        label = j(data_root, f'supera_{readout}', b, f'supera_{readout}_{t}',
                  f'supera_{readout}_{t}.h5')
        if os.path.exists(label) and all(
                glob.glob(j(d, m, '*.h5'))
                for m in ('step_deposit', 'hits', 'sensor')):
            out.append(t)
    return out


def _cell_keys(cols, *parts):
    """Per part (``{col: (n,)}``), one int64 key per cell, from its ``cols``
    values: the same cell has the same key in every part, and keys sort as
    the cells do, column by column."""
    keys = [np.zeros(len(p[cols[0]]), np.int64) for p in parts]
    for c in cols:
        vals = [np.asarray(p[c], np.int64) for p in parts]
        full = [a for a in vals if len(a)]
        if not full:
            continue
        lo = min(int(a.min()) for a in full)
        span = max(int(a.max()) for a in full) - lo + 1
        keys = [k * span + (a - lo) for k, a in zip(keys, vals)]
    return keys


def _in_sorted(keys, sorted_keys):
    """``np.isin(keys, sorted_keys)`` for sorted ``sorted_keys``."""
    if not len(sorted_keys):
        return np.zeros(len(keys), bool)
    i = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return sorted_keys[i] == keys


def _top_cells(key, q):
    """The cells of hits (``key`` per hit, charge ``q``), sorted by key:
    ``(cell keys, summed charge, index of the cell's largest-|q| hit)``
    (the first such hit on a tie). One sort, no per-cell loop."""
    if not len(key):
        return key[:0], np.zeros(0, np.float64), np.zeros(0, np.int64)
    o = np.argsort(key, kind='stable')
    k, qs = key[o], q[o]
    head = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    tot = np.add.reduceat(qs.astype(np.float64), head)
    a = np.abs(qs)
    seg = np.repeat(np.arange(len(head)), np.diff(np.r_[head, len(k)]))
    i = np.flatnonzero(a == np.maximum.reduceat(a, head)[seg])
    first = i[np.r_[True, seg[i][1:] != seg[i][:-1]]]
    return k[head], tot, o[first]


def _group_base(counts):
    """``{volume: first event-wide group row}``: each volume's groups follow
    those of the volumes before it (pysupera numbers them so)."""
    base, b = {}, 0
    for v in sorted(counts):
        base[v], b = b, b + counts[v]
    return base


def production_files(data_root, readout, tasks='*', bucket='*'):
    """The files of a dprod campaign's ``data/`` directory, per modality::

        data/edepsim/<bucket>/edepsim_j<job>-<job>_step.h5  one per edep-sim job
        data/jaxtpc_<ro>/<bucket>/jaxtpc_<ro>_<task>/{sensor,hits,step_deposit,corr}/*.h5
        data/supera_<ro>/<bucket>/supera_<ro>_<task>/supera_<ro>_<task>.h5

    Returns ``{modality: sorted file paths}``. ``tasks``: a glob pattern on
    the task token (``'j000000-00000[0-4]'``) or a list of tokens / patterns;
    ``bucket``: a glob pattern (``'j000000'``). A
    task merges several edep-sim jobs (``j000000-000004`` holds jobs 0-4, each
    its own step file): ``'step'`` lists the files of the matched tasks' jobs.
    The other modalities pair by the task token; an event's steps are
    entry ``job_event`` of its job's step file, checked against ``event_id``."""
    import glob
    import os
    import re
    j = os.path.join
    pats = [tasks] if isinstance(tasks, str) else list(tasks)
    out = {m: set() for m in ('sensor', 'hits', 'step_deposit', 'corr', 'label')}
    for t in pats:
        sim = j(data_root, f'jaxtpc_{readout}', bucket, f'jaxtpc_{readout}_{t}')
        sup = j(data_root, f'supera_{readout}', bucket, f'supera_{readout}_{t}')
        out['label'].update(glob.glob(j(sup, f'supera_{readout}_{t}.h5')))
        for m in ('sensor', 'hits', 'step_deposit', 'corr'):
            out[m].update(glob.glob(j(sim, m, '*.h5')))
    out = {m: sorted(v) for m, v in out.items()}
    token = re.compile(r'j(\d{6})-(\d{6})')

    def jobs_of(path):
        m = token.findall(os.path.basename(path))
        return range(int(m[-1][0]), int(m[-1][1]) + 1) if m else range(0)
    jobs = {k for p in out['step_deposit']
            for k in jobs_of(os.path.dirname(os.path.dirname(p)))}
    out['step'] = sorted(
        p for p in glob.glob(j(data_root, 'edepsim', bucket, 'edepsim_*_step.h5'))
        if any(k in jobs for k in jobs_of(p)))
    return out
