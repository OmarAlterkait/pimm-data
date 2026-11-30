"""
Synthetic fixture generators for JAXTPC (format 2) and LUCiD (v3).

The readers in :mod:`pimm_data.readers` expect a specific on-disk HDF5
layout (four modalities per dataset: ``step/``, ``sensor/``, ``hits/``,
``labl/``). Real fixtures are produced by the JAXTPC and LUCiD
simulation pipelines, but those take GPU-bound physics runs and
gigabytes of edepsim input — overkill for exercising the reader /
dataset plumbing.

This module builds minimal schema-conformant fixtures from pure
numpy + h5py, with no dependency on JAX, edepsim, Geant4, or any
production code. The generated files are tiny (a few KB each) and
satisfy every cross-modality invariant the readers and dataset layer
rely on:

* **JAXTPC.** ``hits.deposit_to_group`` indexes into
  ``hits.group_to_track``; per-plane CSR entries decode to the declared
  ``n_pixels``; ``labl`` is :func:`pimm_data.supera_labl.write_labl` run
  on a pysupera file drawn against the hits (:func:`make_supera`), so it
  pairs with the hits entry for entry, as in production.
* **LUCiD.** Every ``step.track_idx`` appears in
  ``labl.per_track.track_id``; every ``hits.particle_idx`` and
  ``labl.per_track.particle_idx`` is a valid index into the per-
  particle tables; every ``labl.per_track.ancestor`` is itself a
  ``track_id`` in ``per_track``.

Usage::

    from pimm_data.testing import make_jaxtpc_sample, make_lucid_sample
    make_jaxtpc_sample('/tmp/jaxtpc_synth', dataset_name='sim', n_events=2)
    make_lucid_sample('/tmp/lucid_synth',   dataset_name='wc',  n_events=2)

Both functions are idempotent given the same seed.
"""

from __future__ import annotations

import contextlib
import os

import h5py
import numpy as np


def _stamp_step_geometry(outdir, dataset_name, n_files, n_volumes, readout_type):
    """``config/{num_wires, volume_ranges}`` on the JAXTPC step shards.

    Real JAXTPC step shards carry both; this fixture carried neither, so any
    consumer that reads them could not be exercised without production data.
    helix's ``scripts/dump_probe_truth.py:240`` reads ``config/volume_ranges``
    and died with ``KeyError: 'volume_ranges'`` on a fixture-built corpus --
    which made the fixture useless as a full-pipeline smoke input, exactly where
    it is worth most: someone receiving the code has no data yet.

    Shapes follow a real shard: ``num_wires`` (n_vol, n_planes) int32 and
    ``volume_ranges`` (n_vol, 3, 2) float32, each volume's (min, max) along
    x/y/z, with the volumes tiling x and sharing y/z.

    JAXTPC only. LUCiD's sample builder has no volumes and does not want this.
    """
    import h5py
    import numpy as np

    ranges = _volume_ranges(n_volumes)
    for file_idx in range(n_files):
        path = os.path.join(outdir, 'step',
                            f'{dataset_name}_step_{file_idx:04d}.h5')
        if readout_type == 'wire':
            # the same detector the sensor file describes, as in production
            sensor = os.path.join(outdir, 'sensor',
                                  f'{dataset_name}_sensor_{file_idx:04d}.h5')
            with h5py.File(sensor, 'r') as sf:
                num_wires = sf['config']['num_wires'][:]
        else:
            num_wires = np.full((n_volumes, 1), 1969, dtype=np.int32)
        with h5py.File(path, 'a') as f:
            cfg = f.require_group('config')
            for name, data in (('num_wires', num_wires),
                               ('volume_ranges', ranges)):
                if name in cfg:
                    del cfg[name]
                cfg.create_dataset(name, data=data)


def _stamp_source_event_idx(outdir, dataset_name, modalities, n_files,
                            n_events, start=0):
    """Add a stable per-event identity to written fixtures.

    Stamps both a per-file ``config/source_event_idx`` vector (the O(1)/file
    identity path) and a per-event ``source_event_idx`` attr, matching what
    the production writers emit. The global id is contiguous across files so
    the same physics event shares one id across all modalities — the key the
    holdout/identity layer (D26/D27) relies on.
    """
    for file_idx in range(n_files):
        sei = (np.arange(n_events, dtype=np.uint32)
               + start + file_idx * n_events)
        for mod in modalities:
            path = os.path.join(
                outdir, mod, f'{dataset_name}_{mod}_{file_idx:04d}.h5')
            if not os.path.exists(path):
                continue
            with h5py.File(path, 'r+') as f:
                cfg = f['config']
                # file_index is intrinsic in real data (both detectors) and is
                # part of the stable event identity (F1) — stamp it here too.
                cfg.attrs['file_index'] = file_idx
                if 'source_event_idx' in cfg:
                    del cfg['source_event_idx']
                cfg.create_dataset('source_event_idx', data=sei)
                for k in f.keys():
                    if not k.startswith('event_'):
                        continue
                    i = int(k.rsplit('_', 1)[1])
                    if 0 <= i < n_events:
                        f[k].attrs['source_event_idx'] = int(sei[i])


# ---------------------------------------------------------------------------
# JAXTPC
# ---------------------------------------------------------------------------

_JAXTPC_PLANES = ('U', 'V', 'Y')


def _volume_ranges(n_volumes):
    """(n_vol, 3, 2) float32: each volume's (min, max) along x/y/z, the volumes
    tiling x and sharing y/z, as in a real shard."""
    half = 2160.0
    ranges = np.zeros((n_volumes, 3, 2), dtype=np.float32)
    edges = np.linspace(-half, half, n_volumes + 1, dtype=np.float32)
    for v in range(n_volumes):
        ranges[v, 0] = (edges[v], edges[v + 1])
        ranges[v, 1] = (-half, half)
        ranges[v, 2] = (-half, half)
    return ranges
EVENT_ID_BASE = 1000      # event ids deliberately unlike positions
#: SBND's wire readout grid (doraemon 1M sensor files), for ``detector=``.
SBND_WIRE = dict(num_wires=(1969, 1969, 1443), num_time_steps=4321)
_JAXTPC_POS_STEP_MM = 0.05
_JAXTPC_POS_ORIGIN = (-2160.0, -2160.0, -2160.0)


def make_jaxtpc_sample(outdir, dataset_name='sim', n_events=2, n_files=1,
                       n_volumes=2, n_deposits=60, n_groups=6, n_tracks=6,
                       n_pixels_per_plane=40, readout_type='wire', seed=0,
                       event_id_base=EVENT_ID_BASE, detector=None):
    """Write a minimal JAXTPC format-2 dataset with its ``labl``.

    Creates ``{outdir}/{step,sensor,hits,labl}/{dataset_name}_{mod}_NNNN.h5``
    (and the pysupera file the ``labl`` was made from, under ``supera/``).
    Events are ``entry_NNNNNN`` groups; event ``n`` of file ``i`` has the
    campaign-unique ``event_id`` ``event_id_base + i * n_events + n``, stored
    in ``/dprod/events`` and on the entry. ``labl`` is
    :func:`pimm_data.supera_labl.write_labl` run on a synthetic pysupera file
    (:func:`make_supera`), as in production.

    ``readout_type`` is ``'wire'`` (three U/V/Y planes per volume) or
    ``'pixel'`` (single ``Pixel`` plane per volume; coord adds a pz axis).

    ``detector`` (wire): the readout grid the files declare, as
    ``dict(num_wires=(U, V, Y), num_time_steps=T)``, e.g. SBND's
    :data:`SBND_WIRE`, for a consumer that checks files against its detector.
    By default the grid is the smallest that holds the synthetic data, which
    keeps dense grids small.
    """
    from .supera_labl import write_labl
    assert readout_type in ('wire', 'pixel'), readout_type
    os.makedirs(outdir, exist_ok=True)
    for mod in ('step', 'sensor', 'hits', 'labl', 'supera'):
        os.makedirs(os.path.join(outdir, mod), exist_ok=True)

    rng = np.random.default_rng(seed)

    for file_idx in range(n_files):
        events = [
            _build_jaxtpc_event(rng, n_volumes, n_deposits, n_groups,
                                n_tracks, n_pixels_per_plane, readout_type)
            for _ in range(n_events)
        ]
        ids = event_id_base + file_idx * n_events + np.arange(n_events)
        path = lambda mod: os.path.join(
            outdir, mod, f'{dataset_name}_{mod}_{file_idx:04d}.h5')
        _write_jaxtpc_step(path('step'), events, ids)
        _write_jaxtpc_sensor(path('sensor'), events, ids, readout_type,
                             detector)
        _write_jaxtpc_hits(path('hits'), events, ids, readout_type)
        make_supera(path('hits'), path('supera'), seed=seed + file_idx)
        write_labl(path('supera'), path('hits'), path('labl'),
                   compression='gzip')     # no filter plugin needed

    _stamp_step_geometry(outdir, dataset_name, n_files, n_volumes, readout_type)
    return outdir


def _build_jaxtpc_event(rng, n_volumes, n_deposits, n_groups, n_tracks,
                        n_pixels_per_plane, readout_type='wire'):
    """Draw a coherent set of volumes with consistent FKs."""
    plane_names = ('Pixel',) if readout_type == 'pixel' else _JAXTPC_PLANES
    volumes = []
    for v in range(n_volumes):
        track_ids = np.sort(rng.choice(
            np.arange(1, 10 * n_tracks + 1), size=n_tracks,
            replace=False)).astype(np.int32)
        # Each group belongs to exactly one track
        group_to_track = track_ids[rng.integers(0, n_tracks, size=n_groups)
                                   ].astype(np.int32)

        # Each deposit belongs to exactly one group
        deposit_to_group = rng.integers(0, n_groups, size=n_deposits).astype(
            np.int32)

        # Deposit geometry — uint16 positions scaled by pos_step_mm
        # Keep positions well inside uint16 range and the detector fiducial.
        positions = rng.integers(1000, 60000, size=(n_deposits, 3),
                                 dtype=np.uint16)
        de = rng.uniform(0.05, 2.0, size=n_deposits).astype(np.float16)
        dx = rng.uniform(0.1, 1.0, size=n_deposits).astype(np.float16)
        theta = rng.uniform(-np.pi, np.pi, size=n_deposits).astype(np.float16)
        phi = rng.uniform(-np.pi, np.pi, size=n_deposits).astype(np.float16)
        t0_us = rng.uniform(0.0, 10.0, size=n_deposits).astype(np.float16)
        charge = rng.uniform(1e3, 5e4, size=n_deposits).astype(np.float16)
        photons = rng.uniform(1e3, 5e4, size=n_deposits).astype(np.float16)
        rng.uniform(0.01, 1.0, size=n_deposits)     # keep the rng stream
        # JAXTPC's: the deposit's share of its group's charge, float16
        q = charge.astype(np.float64)
        qs_fractions = (q / np.bincount(deposit_to_group, weights=q,
                                        minlength=n_groups)[deposit_to_group]
                        ).astype(np.float16)

        planes = {}
        for plane in plane_names:
            planes[plane] = _build_jaxtpc_plane(
                rng, n_groups, n_pixels_per_plane, readout_type)

        volumes.append(dict(
            vol_idx=v,
            positions=positions, de=de, dx=dx, theta=theta, phi=phi,
            t0_us=t0_us, charge=charge, photons=photons,
            qs_fractions=qs_fractions,
            deposit_to_group=deposit_to_group,
            group_to_track=group_to_track,
            planes=planes,
        ))
    return volumes


def _build_jaxtpc_plane(rng, n_groups, n_pixels_per_plane, readout_type='wire'):
    """One plane: CSR-packed per-group pixel entries + delta-encoded sparse.

    For pixel readout, coord adds a second spatial axis (py/pz) in both
    the CSR centers/deltas and the sensor sparse stream.
    """
    # CSR: split n_pixels across n_groups with random but ≥1 group_size,
    # capped at uint8 max.
    base = np.ones(n_groups, dtype=np.int32)
    remainder = n_pixels_per_plane - n_groups
    if remainder < 0:
        # Fewer pixels than groups — trim groups logically by zero-sizing
        # the tail (keep n_groups rows so lengths match group_to_track).
        group_sizes = base.copy()
        group_sizes[n_pixels_per_plane:] = 0
    else:
        extra = rng.multinomial(remainder, np.ones(n_groups) / n_groups)
        group_sizes = (base + extra).astype(np.uint8)
    total = int(group_sizes.sum())

    group_ids = np.arange(n_groups, dtype=np.int32)
    center_times = rng.integers(50, 2000, size=n_groups).astype(np.int16)
    peak_charges = rng.uniform(1e3, 5e4, size=n_groups).astype(np.float32)
    delta_times = rng.integers(-5, 6, size=total).astype(np.int8)
    # Charge field is readout-specific (matches production writers):
    # wire -> charges_u16 (/65535), pixel -> charges_i16 (signed, /32767).
    # Added in the per-readout branch below.

    # Delta-encoded sparse for the sensor file. Strictly ordered so
    # cumsum reconstructs a monotone stream. Made longer than the hits
    # CSR total so sensor != hits, mirroring electronics shaping which
    # spreads each hits pixel across many sensor ticks.
    n_sparse = max(total * 3 + 1, 2)
    # delta_time >= 1 after the anchor => strictly-increasing time => unique
    # (wire, time) pairs (production sparse COO is duplicate-free; this lets the
    # densify scatter / numpy<->torch parity be exact and unambiguous).
    delta_time = np.concatenate([
        np.array([0], dtype=np.int16),
        rng.integers(1, 6, size=n_sparse - 1, dtype=np.int16),
    ])
    values = rng.integers(100, 4000, size=n_sparse, dtype=np.uint16)

    out = dict(
        group_ids=group_ids, group_sizes=group_sizes,
        center_times=center_times, peak_charges=peak_charges,
        delta_times=delta_times,
        delta_time=delta_time, values=values,
        time_start=int(rng.integers(0, 100)),
        pedestal=0,
    )

    if readout_type == 'pixel':
        # Signed, matching the production writer (pixel charges are bipolar;
        # sign is carried in charges_i16, magnitude normalized by |peak|).
        out['charges_i16'] = rng.integers(-32767, 32768, size=total, dtype=np.int16)
        out['center_py'] = rng.integers(10, 200, size=n_groups).astype(np.int16)
        out['center_pz'] = rng.integers(10, 200, size=n_groups).astype(np.int16)
        out['delta_py'] = rng.integers(-2, 3, size=total).astype(np.int8)
        out['delta_pz'] = rng.integers(-2, 3, size=total).astype(np.int8)
        out['delta_py_sparse'] = np.concatenate([
            np.array([0], dtype=np.int16),
            rng.integers(0, 3, size=n_sparse - 1, dtype=np.int16),
        ])
        out['delta_pz_sparse'] = np.concatenate([
            np.array([0], dtype=np.int16),
            rng.integers(0, 3, size=n_sparse - 1, dtype=np.int16),
        ])
        out['py_start'] = int(rng.integers(0, 100))
        out['pz_start'] = int(rng.integers(0, 100))
    else:
        out['charges_u16'] = rng.integers(1, 65535, size=total, dtype=np.uint16)
        out['center_wires'] = rng.integers(10, 500, size=n_groups).astype(np.int16)
        out['delta_wires'] = rng.integers(-3, 4, size=total).astype(np.int8)
        out['delta_wire'] = np.concatenate([
            np.array([0], dtype=np.int16),
            rng.integers(0, 4, size=n_sparse - 1, dtype=np.int16),
        ])
        out['wire_start'] = int(rng.integers(0, 100))

    # Fixed grid extent for a downstream Densify: reconstruct the same absolute
    # indices the reader will (cumsum + start) and record the covering size.
    times = np.cumsum(out['delta_time'].astype(np.int64)) + out['time_start']
    out['max_time'] = int(times.max()) if times.size else 0
    if readout_type != 'pixel':
        wires = np.cumsum(out['delta_wire'].astype(np.int64)) + out['wire_start']
        out['n_wires'] = int(wires.max()) + 1 if wires.size else 0

    return out


def _format2(f, ids):
    """Format-2 ``config``, ``/dprod/events`` and one ``entry_NNNNNN`` group
    per event id. Returns ``(config, entries)``."""
    cfg = f.create_group('config')
    cfg.attrs['format_version'] = 2
    cfg.attrs['n_events'] = len(ids)
    # the provenance every production file carries
    cfg.attrs['production_version'] = 'synthetic'
    cfg.attrs['git_repo'] = 'pimm_data.testing'
    cfg.attrs['git_commit'] = 'synthetic'
    cfg.attrs['git_dirty'] = False
    ev = f.create_group('dprod/events')
    ev.attrs['order'] = 'sorted'
    ev.create_dataset('event_id', data=np.asarray(ids, np.int64))
    entries = []
    for i, eid in enumerate(ids):
        g = f.create_group(f'entry_{i:06d}')
        g.attrs['event_id'] = int(eid)
        entries.append(g)
    return cfg, entries


def _write_jaxtpc_step(path, events, ids):
    with h5py.File(path, 'w') as f:
        cfg, entries = _format2(f, ids)
        cfg.attrs['n_volumes'] = len(events[0])
        cfg.attrs['pos_step_mm'] = _JAXTPC_POS_STEP_MM
        for evt, volumes in zip(entries, events):
            for v in volumes:
                vg = evt.create_group(f'volume_{v["vol_idx"]}')
                vg.attrs['n_actual'] = int(v['positions'].shape[0])
                vg.attrs['pos_step_mm'] = _JAXTPC_POS_STEP_MM
                vg.attrs['pos_origin_x'] = _JAXTPC_POS_ORIGIN[0]
                vg.attrs['pos_origin_y'] = _JAXTPC_POS_ORIGIN[1]
                vg.attrs['pos_origin_z'] = _JAXTPC_POS_ORIGIN[2]
                vg.create_dataset('positions', data=v['positions'])
                for k in ('de', 'dx', 'theta', 'phi', 't0_us',
                          'charge', 'photons'):
                    vg.create_dataset(k, data=v[k])


def _write_jaxtpc_sensor(path, events, ids, readout_type='wire', detector=None):
    with h5py.File(path, 'w') as f:
        cfg, entries = _format2(f, ids)
        cfg.attrs['readout_type'] = readout_type
        # One fixed tick count per file, covering every plane's max time —
        # mirrors production (sensor files carry num_time_steps) and lets a
        # downstream Densify build a fixed (n_wires, n_ticks) grid.
        cfg.attrs['num_time_steps'] = 1 + max(
            (plane['max_time'] for volumes in events for v in volumes
             for plane in v['planes'].values()), default=0)
        # n_wires is detector geometry — CONSTANT per plane type across events
        # (not the per-event max). Use the global max so every event's grid is
        # the same fixed (n_wires, n_ticks); per-event n_wires breaks batching.
        nwires_by_type = {}
        if readout_type != 'pixel':
            for volumes in events:
                for v in volumes:
                    for pn, plane in v['planes'].items():
                        nwires_by_type[pn] = max(nwires_by_type.get(pn, 0),
                                                 int(plane['n_wires']))
            if detector is not None:
                want = dict(zip(_JAXTPC_PLANES, detector['num_wires']))
                n_t = int(detector['num_time_steps'])
                if any(want[p] < nwires_by_type[p] for p in want) \
                        or n_t < cfg.attrs['num_time_steps']:
                    raise ValueError(f"detector={detector} is smaller than "
                                     f"the synthetic data")
                nwires_by_type, cfg.attrs['num_time_steps'] = want, n_t
            # the detector tables a real sensor file carries in /config
            n_vol = len(events[0])
            cfg.create_dataset('num_wires', data=np.array(
                [[nwires_by_type[p] for p in _JAXTPC_PLANES]] * n_vol,
                dtype=np.int32))
            cfg.create_dataset('pedestals', data=np.array(
                [[events[0][0]['planes'][p]['pedestal'] for p in _JAXTPC_PLANES]]
                * n_vol, dtype=np.int32))
            cfg.create_dataset('volume_ranges', data=_volume_ranges(n_vol))
        for evt, volumes in zip(entries, events):
            for v in volumes:
                vg = evt.create_group(f'volume_{v["vol_idx"]}')
                for plane_name, plane in v['planes'].items():
                    pg = vg.create_group(plane_name)
                    pg.attrs['time_start'] = plane['time_start']
                    pg.attrs['pedestal'] = plane['pedestal']
                    if readout_type != 'pixel':
                        pg.attrs['n_wires'] = int(nwires_by_type[plane_name])
                    pg.create_dataset('delta_time', data=plane['delta_time'])
                    pg.create_dataset('values', data=plane['values'])
                    if readout_type == 'pixel':
                        pg.attrs['py_start'] = plane['py_start']
                        pg.attrs['pz_start'] = plane['pz_start']
                        pg.create_dataset('delta_py',
                                          data=plane['delta_py_sparse'])
                        pg.create_dataset('delta_pz',
                                          data=plane['delta_pz_sparse'])
                    else:
                        pg.attrs['wire_start'] = plane['wire_start']
                        pg.create_dataset('delta_wire',
                                          data=plane['delta_wire'])


def _write_jaxtpc_hits(path, events, ids, readout_type='wire'):
    shared_keys = ('group_ids', 'group_sizes', 'center_times',
                   'peak_charges', 'delta_times')
    readout_keys = (
        ('center_py', 'center_pz', 'delta_py', 'delta_pz', 'charges_i16')
        if readout_type == 'pixel'
        else ('center_wires', 'delta_wires', 'charges_u16'))
    with h5py.File(path, 'w') as f:
        cfg, entries = _format2(f, ids)
        cfg.attrs['readout_type'] = readout_type
        for evt, volumes in zip(entries, events):
            for v in volumes:
                vg = evt.create_group(f'volume_{v["vol_idx"]}')
                vg.create_dataset('group_to_track', data=v['group_to_track'])
                vg.create_dataset('deposit_to_group',
                                  data=v['deposit_to_group'])
                vg.create_dataset('qs_fractions', data=v['qs_fractions'])
                for plane_name, plane in v['planes'].items():
                    pg = vg.create_group(plane_name)
                    for key in shared_keys + readout_keys:
                        pg.create_dataset(key, data=plane[key])


#: (pdg, sem_type) of the fragment rows of every synthetic pysupera event;
#: rows 0..2 head instances, fragments 3, 4 belong to instance 0 and 5 to 1
#: (5 is a low-energy scatter of the photon: stuff as a fragment, part of
#: the photon as a particle).
SUPERA_FRAGMENTS = ((13, 2), (22, 1), (2212, 5), (11, 3), (11, 4), (11, 5))
_SUPERA_INSTANCE_OF = (0, 1, 2, 0, 0, 1)


def make_supera(hits_path, out_path, seed=0):
    """A pysupera-4.1-shaped file for every entry of the hits file.

    Per event: the six :data:`SUPERA_FRAGMENTS` (rows 0-5) plus one merged
    delta-ray row (6). Interactions: two; instance 2 is in interaction 1, the
    rest in 0. Ids are random, never row positions (pysupera's are not
    either). Each group's owner is a function of its track; about 10% of
    groups and every volume's group 0 stay unowned, and two groups per volume
    are owned by a different fragment than their track (pysupera's split
    tracks). ``hit_labels`` are pysupera's per-hit answer: the group's owner
    and its instance; on pixel, about 15% of hits are off the sensor (-1, and
    ``on_sensor`` False), and a few on-sensor hits carry another fragment (a
    group pysupera split)."""
    rng = np.random.default_rng(seed)
    hrng = np.random.default_rng(seed + 991)     # leaves rng's stream alone
    hl = {}                                      # (v, plane) -> lists
    cols = {k: [] for k in (
        'id', 'frag_id', 'inst_id', 'frag_inst_id', 'frag_parent_id',
        'inst_parent_id', 'parent_id', 'ancestor_id', 'interaction_id',
        'pdg', 'sem_type', 'frag_sem_type', 'inst_sem_type',
        'interaction_type', 'geant4_trackid', 'geant4_parent_trackid',
        'geant4_parent_pdg', 'frag_merge_count', 'inst_merge_count', 'mass')}
    kin = {k: [] for k in ('start_pos', 'start_mom', 'first_pos', 'first_mom',
                           'last_pos', 'last_mom', 'end_pos', 'end_mom')}
    inter = {k: [] for k in ('x', 'y', 'z', 'time', 'vertex_id',
                             'energy_sum', 'ke_sum')}
    p_off, g_off, v_off, v_idx, i_off, frag_ids = [0], [0], [], [0], [0], []
    with h5py.File(hits_path, 'r') as hi:
        readout = str(hi['config'].attrs.get('readout_type', 'wire'))
        entries = sorted(k for k in hi if k.startswith('entry_'))
        event_ids = [int(hi[k].attrs['event_id']) for k in entries]
        for k in entries:
            ids = rng.permutation(1000)[:7] + 50
            for r in range(7):
                fr = r < 6
                pdg, sem = SUPERA_FRAGMENTS[r] if fr else (11, 3)
                inst = _SUPERA_INSTANCE_OF[r] if fr else 0
                cols['id'].append(ids[r])
                cols['frag_id'].append(ids[r] if fr else -1)
                cols['inst_id'].append(ids[r] if r < 3 else -1)
                cols['frag_inst_id'].append(ids[inst] if fr else -1)
                cols['frag_parent_id'].append(ids[r])
                cols['inst_parent_id'].append(ids[r] if r < 3 else -1)
                cols['parent_id'].append(ids[r] if r in (0, 1) else ids[0])
                cols['ancestor_id'].append(ids[0] if r != 1 else ids[1])
                cols['interaction_id'].append(1 if inst == 2 else 0)
                cols['pdg'].append(pdg)
                cols['sem_type'].append(sem)
                cols['frag_sem_type'].append(sem if fr else -1)
                # pysupera sets inst_sem_type on instance rows only (-1 on a
                # fragment row that is not its own instance, as in 1M)
                cols['inst_sem_type'].append(SUPERA_FRAGMENTS[r][1] if r < 3 else -1)
                cols['interaction_type'].append(r)
                cols['geant4_trackid'].append(r + 1)
                cols['geant4_parent_trackid'].append(-1 if r < 2 else 1)
                cols['geant4_parent_pdg'].append(-1 if r < 2 else 13)
                cols['frag_merge_count'].append(2 if fr else -1)
                cols['inst_merge_count'].append(3 if r < 3 else -1)
                cols['mass'].append(105.66)
            for c in kin:
                kin[c].append(rng.normal(size=(7, 4)) * 100)
            p_off.append(p_off[-1] + 7)
            for c, v in zip(inter, rng.normal(size=(7, 2)) * 100):
                inter[c].extend(v)
            i_off.append(i_off[-1] + 2)
            vks = sorted(x for x in hi[k] if x.startswith('volume_'))
            tracks = np.unique(np.concatenate(
                [hi[k][vk]['group_to_track'][:] for vk in vks]))
            owner = dict(zip(tracks.tolist(),
                             rng.integers(-1, 6, size=len(tracks)).tolist()))
            base = 0
            for vk in vks:
                g2t = hi[k][vk]['group_to_track'][:]
                own = np.array([owner[int(t)] for t in g2t])
                own[rng.random(len(g2t)) < 0.1] = -1
                split = np.flatnonzero(own >= 0)[:2]
                own[split] = (own[split] + 1) % 6
                own[0] = -1
                frag_ids.extend(np.where(own >= 0, ids[np.maximum(own, 0)], -1))
                v = int(vk.split('_')[1])
                inst_of = np.array([_SUPERA_INSTANCE_OF[r] for r in range(6)])
                for pk, pg in hi[k][vk].items():
                    if not isinstance(pg, h5py.Group) or 'group_ids' not in pg:
                        continue
                    gid = np.repeat(pg['group_ids'][:], pg['group_sizes'][:])
                    o = own[gid]
                    if readout == 'pixel':
                        on = hrng.random(len(gid)) > 0.15
                        o = np.where(on, o, -1)
                    else:
                        on = None
                    sp = np.flatnonzero(o >= 0)[:3]      # split-group hits
                    o[sp] = (o[sp] + 2) % 6
                    d = hl.setdefault((v, pk), dict(f=[], i=[], on=[], n=[0]))
                    d['f'].append(np.where(o >= 0, ids[np.maximum(o, 0)], -1))
                    d['i'].append(np.where(o >= 0, ids[inst_of[np.maximum(o, 0)]], -1))
                    if on is not None:
                        d['on'].append(on)
                    d['n'].append(d['n'][-1] + len(gid))
                v_off.append(base)
                base += len(g2t)
            g_off.append(g_off[-1] + base)
            v_idx.append(len(v_off))
    with h5py.File(out_path, 'w') as f:
        f['format_version'] = '4.1.0'
        f['n_events'] = len(entries)
        f.attrs['readout_type'] = readout
        ev = f.create_group('events')
        ev['offsets'] = np.array(p_off, np.int64)
        ev['jaxtpc_entry'] = np.array([int(k[6:]) for k in entries], np.int64)
        ev['event_id'] = np.array(event_ids, np.int64)
        ev['job_id'] = np.zeros(len(entries), np.int64)
        ev['job_event'] = np.arange(len(entries), dtype=np.int64)
        g = f.create_group('groups')
        g['fragment_id'] = np.array(frag_ids, np.int32)
        g['is_le'] = np.zeros(len(frag_ids), np.int8)
        g['offsets'] = np.array(g_off, np.int64)
        g['volume_offsets'] = np.array(v_off, np.int64)
        g['volume_offsets_index'] = np.array(v_idx, np.int64)
        p = f.create_group('particles')
        for c, v in cols.items():
            p[c] = np.array(v, np.float64 if c == 'mass' else np.int32)
        for c, v in kin.items():
            p[c] = np.concatenate(v)
        i = f.create_group('inter')
        for c, v in inter.items():
            i[c] = np.array(v, np.float32)
        i['offsets'] = np.array(i_off, np.int64)
        i['reaction'] = np.array([b''] * len(inter['x']), dtype=object)
        for (v, pk), d in hl.items():
            g = f.create_group(f'hit_labels/volume{v}/plane{pk}')
            g.attrs.update(volume=v, source=pk)
            g['fragment_id'] = np.concatenate(d['f']).astype(np.int32)
            g['instance_id'] = np.concatenate(d['i']).astype(np.int32)
            g['is_le'] = np.zeros(d['n'][-1], bool)
            g['offsets'] = np.array(d['n'], np.int64)
            if d['on']:
                g['on_sensor'] = np.concatenate(d['on'])
    return out_path


# ---------------------------------------------------------------------------
# LUCiD
# ---------------------------------------------------------------------------

_LUCID_PDG_POOL = np.array([11, 13, 22, 211, -11], dtype=np.int32)


def make_lucid_sample(outdir, dataset_name='wc', n_events=2, n_files=1,
                      n_segments=80, n_hits=120, n_hits_entries=200,
                      n_sensors=64, n_tracks=8, n_particles=3, seed=0,
                      stamp_source_event_idx=True):
    """Write a minimal schema-conformant LUCiD v3 dataset.

    Creates ``{outdir}/{step,sensor,hits,labl}/{dataset_name}_{mod}_NNNN.h5``.
    """
    os.makedirs(outdir, exist_ok=True)
    for mod in ('step', 'sensor', 'hits', 'labl'):
        os.makedirs(os.path.join(outdir, mod), exist_ok=True)

    rng = np.random.default_rng(seed)
    # Single PMT geometry reused across all events and both sensor/hits files.
    pmt_positions = rng.uniform(-500.0, 500.0,
                                size=(n_sensors, 3)).astype(np.float32)

    for file_idx in range(n_files):
        events = [
            _build_lucid_event(rng, n_segments, n_hits, n_hits_entries,
                               n_sensors, n_tracks, n_particles)
            for _ in range(n_events)
        ]
        tag = f'{dataset_name}_{{mod}}_{file_idx:04d}.h5'
        _write_lucid_step(os.path.join(outdir, 'step',
                                       tag.format(mod='step')), events)
        _write_lucid_sensor(os.path.join(outdir, 'sensor',
                                         tag.format(mod='sensor')),
                            events, pmt_positions)
        _write_lucid_hits(os.path.join(outdir, 'hits',
                                       tag.format(mod='hits')),
                          events, pmt_positions)
        _write_lucid_labl(os.path.join(outdir, 'labl',
                                       tag.format(mod='labl')), events)

    if stamp_source_event_idx:
        _stamp_source_event_idx(outdir, dataset_name,
                                ('step', 'sensor', 'hits', 'labl'),
                                n_files, n_events)
    return outdir


def _build_lucid_event(rng, n_segments, n_hits, n_hits_entries,
                       n_sensors, n_tracks, n_particles):
    # Allocate track ids — ancestor must itself be a valid track id, so we
    # pick one track per particle to be that particle's ancestor and
    # everyone else's ancestor falls back to it.
    track_ids = np.sort(rng.choice(
        np.arange(1, 10 * n_tracks + 1), size=n_tracks,
        replace=False)).astype(np.int32)
    track_particle_idx = rng.integers(0, n_particles, size=n_tracks).astype(
        np.int32)
    # One root per particle — the first track mapped to that particle.
    roots_by_particle = {}
    for tid, pidx in zip(track_ids, track_particle_idx):
        roots_by_particle.setdefault(int(pidx), int(tid))
    ancestor = np.array(
        [roots_by_particle[int(pidx)] for pidx in track_particle_idx],
        dtype=np.int32)

    # Per-particle
    category = rng.integers(0, 5, size=n_particles).astype(np.int32)
    contained = (rng.random(n_particles) > 0.3).astype(bool)
    # interaction (vertex) each particle belongs to — FK enabling the
    # one-hop instance_interaction axis (particle_idx → interaction_idx).
    n_interactions = 2
    particle_interaction_idx = rng.integers(
        0, n_interactions, size=n_particles).astype(np.int32)
    # Trivial genealogy: each particle's entry is just its own index.
    genealogy_offsets = np.arange(n_particles + 1, dtype=np.int32)
    genealogy_data = np.arange(n_particles, dtype=np.int32)
    ext_genealogy_offsets = genealogy_offsets.copy()
    ext_genealogy_data = genealogy_data.copy()

    # Per-track metadata
    pdg = rng.choice(_LUCID_PDG_POOL, size=n_tracks).astype(np.int32)
    parent_id = np.where(
        rng.random(n_tracks) < 0.5, 0, track_ids).astype(np.int32)
    interaction = rng.integers(0, 3, size=n_tracks).astype(np.int32)
    initial_energy = rng.uniform(0.1, 10.0, size=n_tracks).astype(np.float32)
    n_cherenkov_track = rng.integers(0, 100, size=n_tracks).astype(np.int32)

    # Step — track_idx is a POSITIONAL index into the per_track table
    # (row index, not the Geant4 track_id value). See
    # lucid.py::_lookup_per_track which gathers with track_idx directly.
    seg_track_idx = rng.integers(0, n_tracks, size=n_segments).astype(np.int32)
    start = rng.uniform(-500.0, 500.0, size=(n_segments, 3)).astype(np.float32)
    direction = rng.normal(0.0, 1.0, size=(n_segments, 3)).astype(np.float32)
    norms = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = np.where(norms > 0, direction / norms, direction)
    end = start + direction * rng.uniform(
        0.1, 10.0, size=(n_segments, 1)).astype(np.float32)
    edep = rng.uniform(0.01, 5.0, size=n_segments).astype(np.float32)
    seg_time = rng.uniform(0.0, 100.0, size=n_segments).astype(np.float32)
    beta_start = rng.uniform(0.0, 1.0, size=n_segments).astype(np.float32)
    n_cherenkov_seg = rng.integers(0, 50, size=n_segments).astype(np.int32)
    contained_seg = (rng.random(n_segments) > 0.2).astype(bool)

    # Sensor
    sensor_sensor_idx = rng.integers(0, n_sensors, size=n_hits).astype(
        np.int32)
    sensor_pe = rng.uniform(0.1, 50.0, size=n_hits).astype(np.float32)
    sensor_t = rng.uniform(0.0, 100.0, size=n_hits).astype(np.float32)

    # Hits — particle_idx must be valid index into per_particle (< n_particles)
    hits_sensor_idx = rng.integers(0, n_sensors, size=n_hits_entries).astype(
        np.int32)
    hits_particle_idx = rng.integers(0, n_particles,
                                     size=n_hits_entries).astype(np.int32)
    hits_pe = rng.uniform(0.05, 20.0, size=n_hits_entries).astype(np.float32)
    # Real WAND (fv5) stores times as float64; keep the fixture dtype honest.
    hits_t = rng.uniform(0.0, 100.0, size=n_hits_entries).astype(np.float64)
    # fv5 columns: reconstructed (smeared) time, digitizer digit FK, and
    # emission process (0=Cherenkov, 1=scintillation, 2=dark).
    hits_t_reco = (hits_t + rng.normal(0.0, 1.0, size=n_hits_entries)).astype(
        np.float64)
    hits_digit_idx = np.arange(n_hits_entries, dtype=np.int32)
    hits_emission = rng.integers(0, 2, size=n_hits_entries).astype(np.int8)

    # Per-interaction (per-neutrino-vertex), F5. Dtypes match the v3 writer
    # (neutrino_pdg int16, source_type uint8, ragged offsets uint32). One
    # primary per interaction → CSR offsets = arange(n_interactions+1).
    int_vertex = rng.uniform(-500.0, 500.0,
                             size=(n_interactions, 3)).astype(np.float32)
    interaction_table = dict(
        contained=(rng.random(n_interactions) > 0.3).astype(bool),
        # fv5: interaction channel code (-1 for non-neutrino sources)
        interaction_channel=np.full(n_interactions, -1, dtype=np.int32),
        n_particles=rng.integers(1, n_particles + 1,
                                 size=n_interactions).astype(np.int32),
        n_primaries=np.ones(n_interactions, dtype=np.int32),
        neutrino_energy_MeV=rng.uniform(100.0, 5000.0,
                                        size=n_interactions).astype(np.float32),
        neutrino_pdg=rng.choice(np.array([12, 14, -12, -14], dtype=np.int16),
                                size=n_interactions),
        source_type=rng.integers(0, 3, size=n_interactions).astype(np.uint8),
        t0=rng.uniform(-1.0, 1.0, size=n_interactions).astype(np.float32),
        vertex_x=int_vertex[:, 0], vertex_y=int_vertex[:, 1],
        vertex_z=int_vertex[:, 2],
        primary_pdgs_data=rng.choice(_LUCID_PDG_POOL,
                                     size=n_interactions).astype(np.int16),
        primary_pdgs_offsets=np.arange(n_interactions + 1, dtype=np.uint32),
        primary_energies_data=rng.uniform(100.0, 5000.0,
                                          size=n_interactions).astype(np.float32),
        primary_energies_offsets=np.arange(n_interactions + 1, dtype=np.uint32),
        primary_track_ids_data=rng.choice(track_ids,
                                          size=n_interactions).astype(np.int32),
        primary_track_ids_offsets=np.arange(n_interactions + 1, dtype=np.uint32),
    )

    # fv5: spatial segment-group ids + per-trigger-window table (one window
    # covering all digits — matches single-vertex WAND events).
    seg_group_id = rng.integers(0, 4, size=n_segments).astype(np.int32)
    window_table = dict(
        digit_offsets=np.array([0, n_hits], dtype=np.int32),
        window_start=np.array([0.0], dtype=np.float64),
        window_end=np.array([100.0], dtype=np.float64),
    )

    return dict(
        step=dict(
            start=start, end=end, direction=direction, edep=edep,
            time=seg_time, track_idx=seg_track_idx, beta_start=beta_start,
            n_cherenkov=n_cherenkov_seg, contained=contained_seg,
            group_id=seg_group_id,
        ),
        sensor=dict(
            sensor_idx=sensor_sensor_idx, PE=sensor_pe, T=sensor_t,
        ),
        hits=dict(
            sensor_idx=hits_sensor_idx, particle_idx=hits_particle_idx,
            PE=hits_pe, T=hits_t, T_reco=hits_t_reco,
            digit_idx=hits_digit_idx, emission_process=hits_emission,
        ),
        labl=dict(
            t0=np.float32(rng.uniform(-1.0, 1.0)),
            event_contained=bool(rng.random() > 0.3),
            category=category, contained=contained,
            particle_interaction_idx=particle_interaction_idx,
            genealogy_data=genealogy_data,
            genealogy_offsets=genealogy_offsets,
            ext_genealogy_data=ext_genealogy_data,
            ext_genealogy_offsets=ext_genealogy_offsets,
            track_id=track_ids, pdg=pdg, parent_id=parent_id,
            particle_idx=track_particle_idx, ancestor=ancestor,
            interaction=interaction, initial_energy=initial_energy,
            n_cherenkov=n_cherenkov_track,
            n_particles=n_particles,
            per_interaction=interaction_table,
            per_window=window_table,
        ),
    )


def _write_lucid_step(path, events):
    with h5py.File(path, 'w') as f:
        cfg = f.create_group('config')
        cfg.attrs['n_events'] = len(events)
        cfg.attrs['format_version'] = 5   # match real WAND (readers are version-agnostic)
        # fv5 detector geometry (HK-like cylinder, meters)
        cfg.attrs['detector_half_height'] = 32.96
        cfg.attrs['detector_radius'] = 32.43
        cfg.create_dataset('detector_axis',
                           data=np.array([0.0, 0.0, 1.0], dtype=np.float32))
        for i, evt in enumerate(events):
            seg = evt['step']
            g = f.create_group(f'event_{i:03d}')
            g.attrs['n_segments'] = int(seg['start'].shape[0])
            g.create_dataset('start_x', data=seg['start'][:, 0])
            g.create_dataset('start_y', data=seg['start'][:, 1])
            g.create_dataset('start_z', data=seg['start'][:, 2])
            g.create_dataset('end_x', data=seg['end'][:, 0])
            g.create_dataset('end_y', data=seg['end'][:, 1])
            g.create_dataset('end_z', data=seg['end'][:, 2])
            g.create_dataset('edep', data=seg['edep'])
            g.create_dataset('time', data=seg['time'])
            g.create_dataset('track_idx', data=seg['track_idx'])
            g.create_dataset('dir_x', data=seg['direction'][:, 0])
            g.create_dataset('dir_y', data=seg['direction'][:, 1])
            g.create_dataset('dir_z', data=seg['direction'][:, 2])
            g.create_dataset('beta_start', data=seg['beta_start'])
            g.create_dataset('n_cherenkov', data=seg['n_cherenkov'])
            g.create_dataset('contained', data=seg['contained'])
            g.create_dataset('group_id', data=seg['group_id'])


def _write_lucid_sensor(path, events, pmt_positions):
    with h5py.File(path, 'w') as f:
        cfg = f.create_group('config')
        cfg.attrs['n_events'] = len(events)
        cfg.attrs['n_sensors'] = int(pmt_positions.shape[0])
        cfg.attrs['format_version'] = 5   # match real WAND (readers are version-agnostic)
        cfg.create_dataset('sensor_positions', data=pmt_positions)
        for i, evt in enumerate(events):
            s = evt['sensor']
            g = f.create_group(f'event_{i:03d}')
            g.create_dataset('sensor_idx', data=s['sensor_idx'])
            g.create_dataset('PE', data=s['PE'])
            g.create_dataset('T', data=s['T'])


def _write_lucid_hits(path, events, pmt_positions):
    with h5py.File(path, 'w') as f:
        cfg = f.create_group('config')
        cfg.attrs['n_events'] = len(events)
        cfg.attrs['n_sensors'] = int(pmt_positions.shape[0])
        cfg.attrs['format_version'] = 5   # match real WAND (readers are version-agnostic)
        cfg.create_dataset('sensor_positions', data=pmt_positions)
        for i, evt in enumerate(events):
            s = evt['hits']
            g = f.create_group(f'event_{i:03d}')
            g.create_dataset('sensor_idx', data=s['sensor_idx'])
            g.create_dataset('particle_idx', data=s['particle_idx'])
            g.create_dataset('PE', data=s['PE'])
            g.create_dataset('T', data=s['T'])
            g.create_dataset('T_reco', data=s['T_reco'])
            g.create_dataset('digit_idx', data=s['digit_idx'])
            g.create_dataset('emission_process', data=s['emission_process'])


def _write_lucid_labl(path, events):
    with h5py.File(path, 'w') as f:
        cfg = f.create_group('config')
        cfg.attrs['n_events'] = len(events)
        cfg.attrs['format_version'] = 5   # match real WAND (readers are version-agnostic)
        for i, evt in enumerate(events):
            l = evt['labl']
            g = f.create_group(f'event_{i:03d}')
            g.attrs['n_particles'] = int(l['n_particles'])

            pe = g.create_group('per_event')
            pe.create_dataset('t0', data=np.float32(l['t0']))
            pe.create_dataset('contained',
                              data=np.bool_(l['event_contained']))

            pint = g.create_group('per_interaction')
            for k, arr in l['per_interaction'].items():
                pint.create_dataset(k, data=arr)

            pwin = g.create_group('per_window')
            for k, arr in l['per_window'].items():
                pwin.create_dataset(k, data=arr)

            pp = g.create_group('per_particle')
            pp.create_dataset('category', data=l['category'])
            pp.create_dataset('contained', data=l['contained'])
            pp.create_dataset('interaction_idx',
                              data=l['particle_interaction_idx'])
            pp.create_dataset('genealogy_data', data=l['genealogy_data'])
            pp.create_dataset('genealogy_offsets', data=l['genealogy_offsets'])
            pp.create_dataset('ext_genealogy_data', data=l['ext_genealogy_data'])
            pp.create_dataset('ext_genealogy_offsets',
                              data=l['ext_genealogy_offsets'])

            pt = g.create_group('per_track')
            pt.create_dataset('track_id', data=l['track_id'])
            pt.create_dataset('pdg', data=l['pdg'])
            pt.create_dataset('parent_id', data=l['parent_id'])
            pt.create_dataset('particle_idx', data=l['particle_idx'])
            pt.create_dataset('ancestor', data=l['ancestor'])
            pt.create_dataset('interaction', data=l['interaction'])
            pt.create_dataset('initial_energy', data=l['initial_energy'])
            pt.create_dataset('n_cherenkov', data=l['n_cherenkov'])


# ---------------------------------------------------------------------------
# Optical (PMT light) — doraemon ``label_N`` chunk schema
# ---------------------------------------------------------------------------

def _write_optical_chunk_group(g, rng, n_pmts, max_chunks, chunk_len, pedestal):
    """Write one ``{adc,offsets,pmt_id,t0_ns}`` chunk group (no pe_counts)."""
    n_chunks = int(rng.integers(1, max_chunks + 1))
    pmt_id = rng.integers(0, n_pmts, size=n_chunks).astype(np.int32)
    lens = rng.integers(4, chunk_len + 1, size=n_chunks)
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    adc = (pedestal + rng.normal(0, 5, size=int(offsets[-1]))
           ).round().clip(0, (1 << 15) - 1).astype(np.uint16)
    t0_ns = rng.uniform(0, 500, size=n_chunks).astype(np.float32)
    g.create_dataset('adc', data=adc)
    g.create_dataset('offsets', data=offsets)
    g.create_dataset('pmt_id', data=pmt_id)
    g.create_dataset('t0_ns', data=t0_ns)


def make_optical_sample(outdir, dataset_name='optical', n_events=2, n_files=1,
                        n_channels=8, n_labels=3, max_chunks_per_label=4,
                        chunk_len=16, schema='label', seed=0):
    """Write a minimal schema-conformant optical ``sensor/`` dataset.

    ``schema='label'`` writes the goop ``event_NNN/label_K/{adc,offsets,pmt_id,
    t0_ns,pe_counts}`` layout (doraemon). ``schema='east_west'`` writes
    ``event_NNN/{east,west}/{...}`` + event-level ``pe_counts_{side}`` and an
    ``n_pmts_per_side`` config (``light_output.h5``). Tiny by construction; the
    per-channel PE-truth invariant (``pe_counts[pmt_id]``) holds so the reader's
    per-chunk ``pe`` matches. TPC-truth datasets are omitted (the loader ignores
    them). Returns ``outdir``.
    """
    sensor_dir = os.path.join(outdir, 'sensor')
    os.makedirs(sensor_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    pedestal = 100.0
    n_per_side = n_channels // 2 if schema == 'east_west' else n_channels

    for file_idx in range(n_files):
        path = os.path.join(sensor_dir,
                            f'{dataset_name}_sensor_{file_idx:04d}.h5')
        with h5py.File(path, 'w') as f:
            cfg = f.create_group('config')
            cfg.attrs['n_events'] = n_events
            cfg.attrs['n_channels'] = n_channels
            cfg.attrs['pedestal'] = pedestal
            cfg.attrs['tick_ns'] = 1.0
            cfg.attrs['n_bits'] = 15
            cfg.attrs['gain'] = 1.0
            cfg.attrs['baseline_noise_std'] = 0.0
            cfg.attrs['dataset_name'] = dataset_name
            cfg.attrs['file_index'] = file_idx
            cfg.attrs['global_event_offset'] = file_idx * n_events
            if schema == 'east_west':
                cfg.attrs['n_pmts_per_side'] = n_per_side
            else:
                cfg.attrs['label_key'] = 'interaction'
            for i in range(n_events):
                evt = f.create_group(f'event_{i:03d}')
                if schema == 'east_west':
                    for side in ('east', 'west'):
                        g = evt.create_group(side)
                        _write_optical_chunk_group(
                            g, rng, n_per_side, max_chunks_per_label,
                            chunk_len, pedestal)
                        evt.create_dataset(
                            f'pe_counts_{side}',
                            data=rng.integers(0, 50, size=n_per_side
                                              ).astype(np.int32))
                else:
                    for lab in rng.choice(n_labels * 2, size=n_labels,
                                          replace=False):
                        g = evt.create_group(f'label_{int(lab)}')
                        _write_optical_chunk_group(
                            g, rng, n_channels, max_chunks_per_label,
                            chunk_len, pedestal)
                        g.create_dataset(
                            'pe_counts',
                            data=rng.integers(0, 50, size=n_channels
                                              ).astype(np.int32))
    return outdir


__all__ = ['make_jaxtpc_sample', 'make_lucid_sample', 'make_optical_sample']


GROUP_ARRAYS = ('deposit_to_group', 'qs_fractions', 'group_to_track')
STEP_GROUP_ARRAYS = ('deposit_to_group', 'qs_fractions')   # g2t is a label


def to_shared_step(step_path, hits_path, step_out, hits_out):
    """Rewrite one JAXTPC step/hits pair in the shared-step layout:
    ``deposit_to_group``, ``qs_fractions`` and the ``n_groups`` attr move from
    hits to step; ``group_to_track`` (label truth) leaves both, and the labl
    writer takes it from the produced hits (``track_path``); hits keeps its
    entries, group ids and ``n_groups``. Copies selectively (HDF5 does not reclaim deleted space)."""
    def copy(s, d, drop=()):
        for k, v in s.attrs.items():
            d.attrs[k] = v
        for k in s:
            o = s[k]
            if isinstance(o, h5py.Group) and k.startswith(('entry_', 'volume_')):
                copy(o, d.create_group(k), drop)
            elif not (k in drop and s.name.rsplit('/', 1)[-1]
                      .startswith('volume_')):
                s.copy(k, d)

    with h5py.File(step_path, 'r') as s, h5py.File(hits_path, 'r') as h, \
            h5py.File(step_out, 'w') as so, h5py.File(hits_out, 'w') as ho:
        copy(s, so)
        copy(h, ho, drop=GROUP_ARRAYS)
        for e in (k for k in h if k.startswith('entry_')):
            for v in (k for k in h[e] if k.startswith('volume_')):
                hv, sv = h[e][v], so[e].require_group(v)
                sv.attrs['n_groups'] = int(hv.attrs.get(
                    'n_groups', len(hv['group_to_track'])))
                ho[e][v].attrs['n_groups'] = sv.attrs['n_groups']
                for c in STEP_GROUP_ARRAYS:
                    if c in hv:
                        h.copy(hv[c], sv, name=c)
    return step_out, hits_out


_PER_GROUP = ('group_ids', 'group_sizes', 'peak_charges', 'center_times',
              'center_wires', 'center_py', 'center_pz')


def to_plane_local(step_path, hits_path, labl_path, step_out, hits_out,
                   labl_out, seed=0):
    """Rewrite a shared-step step/hits/labl triple in the plane-local layout:
    each volume's groups renumbered by a random permutation ``pi``
    (``deposit_to_group``, labl ``group_to_track``/``group_fragment``), and on
    each hits plane the blocks shuffled and numbered 0..G_plane-1 on their own
    (hits attr ``group_id_space='plane'``); labl gains ``plane_<P>/group``
    (plane id -> volume group) and its per-hit corrections follow their
    entries. Step rows, event tables and every value stay as they were."""
    import shutil
    rng = np.random.default_rng(seed)
    for a, b in ((step_path, step_out), (hits_path, hits_out),
                 (labl_path, labl_out)):
        shutil.copyfile(a, b)
    with h5py.File(step_out, 'a') as s, h5py.File(hits_out, 'a') as h, \
            h5py.File(labl_out, 'a') as lb:
        h.attrs['group_id_space'] = 'plane'
        for e in (k for k in h if k.startswith('entry_')):
            for v in (k for k in h[e] if k.startswith('volume_')):
                lv, hv, sv = lb[e][v], h[e][v], s[e][v]
                G = len(lv['group_to_track'])
                pi = rng.permutation(G)
                d = sv['deposit_to_group'][:]
                sv['deposit_to_group'][...] = np.where(
                    d >= 0, pi[np.clip(d, 0, None)], d)
                for c in ('group_to_track', 'group_fragment'):
                    x = lv[c][:]
                    y = np.empty_like(x)
                    y[pi] = x
                    lv[c][...] = y
                for p in [k for k in hv if isinstance(hv[k], h5py.Group)]:
                    o = hv[p]
                    gid = o['group_ids'][:]
                    sizes = o['group_sizes'][:].astype(np.int64)
                    order = rng.permutation(len(gid))
                    st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
                    n = sizes[order]
                    ent = (np.repeat(st[order] - np.concatenate(
                        [[0], np.cumsum(n)[:-1]]), n) + np.arange(n.sum()))
                    for k in o:
                        x = o[k][:]
                        if k == 'group_ids':
                            x = np.arange(len(x), dtype=x.dtype)
                        elif k in _PER_GROUP:
                            x = x[order]
                        else:
                            x = x[ent]
                        o[k][...] = x
                    c = lv.require_group(f'plane_{p}')
                    if 'on_sensor' in c:
                        bits = np.unpackbits(c['on_sensor'][:],
                                             count=int(c['on_sensor'].attrs['n']))
                        c['on_sensor'][...] = np.packbits(bits[ent])
                    if 'override_index' in c:
                        inv = np.empty(len(ent), np.int64)
                        inv[ent] = np.arange(len(ent))
                        ni = inv[c['override_index'][:]]
                        srt = np.argsort(ni, kind='stable')
                        c['override_index'][...] = ni[srt]
                        for k in ('override_fragment', 'override_instance'):
                            c[k][...] = c[k][:][srt]
                    c.create_dataset('group', data=pi[gid[order]].astype(np.int32))
    return step_out, hits_out, labl_out


def to_final_v2(step_path, hits_path, labl_path, step_out, hits_out, labl_out,
                seed=0):
    """Rewrite a shared-step step/hits/labl triple (labl with ``deposit_in_window``)
    in the final v2 layout: step keeps only in-window deposits, rows shuffled
    (root attr ``deposits='in_window'``); groups with neither an in-window
    deposit nor a hit are dropped and the rest renumbered by a random
    permutation (``deposit_to_group``, ``n_groups``, labl ``group_to_track`` /
    ``group_fragment``); hits planes as :func:`to_plane_local`; labl loses
    ``deposit_in_window``. ``qs_fractions`` are kept as written (a group
    straddling the window sums below 1). Returns ``{(entry, volume): (pi,
    srow)}``: ``pi[source group]`` = new id or -1, ``srow[new row]`` = source
    row."""
    rng = np.random.default_rng(seed)
    perm = {}

    def head(src, dst):
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        for k in src:
            if not k.startswith('entry_'):
                src.copy(src[k], dst, name=k)

    with h5py.File(step_path, 'r') as S, h5py.File(hits_path, 'r') as H, \
            h5py.File(labl_path, 'r') as L, h5py.File(step_out, 'w') as So, \
            h5py.File(hits_out, 'w') as Ho, h5py.File(labl_out, 'w') as Lo:
        head(S, So); head(H, Ho); head(L, Lo)
        So.attrs['deposits'] = 'in_window'
        Ho.attrs['group_id_space'] = 'plane'
        for e in sorted(k for k in L if k.startswith('entry_')):
            se, he, le = So.create_group(e), Ho.create_group(e), Lo.create_group(e)
            for src, dst in ((S[e], se), (H[e], he), (L[e], le)):
                for k, v in src.attrs.items():
                    dst.attrs[k] = v
            for k in L[e]:
                if not k.startswith('volume_'):
                    L.copy(L[e][k], le, name=k)
            for v in sorted(k for k in L[e] if k.startswith('volume_')):
                sv, hv, lv = S[e][v], H[e][v], L[e][v]
                inw = lv['deposit_in_window'][()].astype(bool)
                d2g = sv['deposit_to_group'][()].astype(np.int64)
                G = len(lv['group_to_track'])
                planes = [p for p in hv if isinstance(hv[p], h5py.Group)]
                used = np.zeros(G, bool)
                used[d2g[inw & (d2g >= 0)]] = True
                for p in planes:
                    used[hv[p]['group_ids'][()]] = True
                ids = np.flatnonzero(used)
                order = rng.permutation(ids)
                pi = np.full(G, -1, np.int64)
                pi[order] = np.arange(len(order))
                inv = order                       # new id -> source id
                srow = rng.permutation(np.flatnonzero(inw))
                perm[(e, v)] = (pi, srow)
                n = len(d2g)
                svo = se.create_group(v)
                for k, a in sv.attrs.items():
                    svo.attrs[k] = a
                svo.attrs['n_actual'] = len(srow)
                svo.attrs['n_groups'] = len(ids)
                for k in sv:
                    x = sv[k][()]
                    assert x.shape[:1] == (n,), (e, v, k)
                    x = x[srow]
                    if k == 'deposit_to_group':
                        x = np.where(x >= 0, pi[np.clip(x, 0, None)], x).astype(sv[k].dtype)
                    svo.create_dataset(k, data=x)
                hvo = he.create_group(v)
                for k, a in hv.attrs.items():
                    hvo.attrs[k] = a
                hvo.attrs['n_groups'] = len(ids)
                lvo = le.create_group(v)
                for k, a in lv.attrs.items():
                    lvo.attrs[k] = a
                for k in ('group_to_track', 'group_fragment'):
                    lvo.create_dataset(k, data=lv[k][()][inv])
                for p in planes:
                    o = hv[p]
                    gid = o['group_ids'][()]
                    sizes = o['group_sizes'][()].astype(np.int64)
                    bo = rng.permutation(len(gid))
                    st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
                    nn = sizes[bo]
                    ent = (np.repeat(st[bo] - np.concatenate([[0], np.cumsum(nn)[:-1]]), nn)
                           + np.arange(nn.sum()))
                    po = hvo.create_group(p)
                    for k, a in o.attrs.items():
                        po.attrs[k] = a
                    for k in o:
                        x = o[k][()]
                        x = (np.arange(len(x), dtype=x.dtype) if k == 'group_ids'
                             else x[bo] if k in _PER_GROUP else x[ent])
                        po.create_dataset(k, data=x)
                    c = lvo.create_group(f'plane_{p}')
                    if f'plane_{p}' in lv:
                        c0 = lv[f'plane_{p}']
                        for k, a in c0.attrs.items():
                            c.attrs[k] = a
                        if 'on_sensor' in c0:
                            nb = int(c0['on_sensor'].attrs['n'])
                            bits = np.unpackbits(c0['on_sensor'][()], count=nb)[ent]
                            c.create_dataset('on_sensor', data=np.packbits(bits))
                            c['on_sensor'].attrs['n'] = nb
                        if 'override_index' in c0:
                            ie = np.empty(len(ent), np.int64)
                            ie[ent] = np.arange(len(ent))
                            ni = ie[c0['override_index'][()]]
                            s_ = np.argsort(ni, kind='stable')
                            c.create_dataset('override_index',
                                             data=ni[s_].astype(c0['override_index'].dtype))
                            for k in ('override_fragment', 'override_instance'):
                                c.create_dataset(k, data=c0[k][()][s_])
                    c.create_dataset('group', data=pi[gid[bo]].astype(np.int32))
    return perm


# ---------------------------------------------------------------------------
# JAXTPC production v1 (edep-sim step + step_deposit + format-3 hits +
# pysupera's label file)
# ---------------------------------------------------------------------------

#: steps outside every volume, at the start and the end of each entry
PRODUCTION_OUTSIDE = (2, 1)
PRODUCTION_THRESHOLD = 10.0


def make_production_sample(outdir, readout_type='wire', n_events=3, n_files=2,
                           seed=0, merge=1, **kw):
    """The format-2 sample (:func:`make_jaxtpc_sample`, under
    ``{outdir}/_format2``) laid out as a dprod production v1 campaign under
    ``{outdir}/data`` (:func:`to_production`). Returns ``(data_root,
    format2_root)``. Shard ``i`` is the task of edep-sim jobs ``i*merge`` to
    ``i*merge + merge-1`` (dprod's ``merge``), each job its own step file."""
    src = make_jaxtpc_sample(os.path.join(outdir, '_format2'), n_events=n_events,
                             n_files=n_files, readout_type=readout_type,
                             seed=seed, **kw)
    data = os.path.join(outdir, 'data')
    for i in range(n_files):
        to_production(src, data, i, readout_type, seed=seed + i, merge=merge)
    return data, src


def _prod_task(i, merge=1):
    return f'j{i * merge:06d}-{i * merge + merge - 1:06d}'


def _write_dprod(f, ids, job_id, job_event):
    ev = f.create_group('dprod/events')
    ev.attrs['order'] = 'sorted'
    ev.create_dataset('event_id', data=np.array(ids, np.int64))
    ev.create_dataset('job_id', data=np.array(job_id, np.int64))
    ev.create_dataset('job_event', data=np.array(job_event, np.int64))
    out = []
    for i, (eid, jid, je) in enumerate(zip(ids, job_id, job_event)):
        g = f.create_group(f'entry_{i:06d}')
        g.attrs.update(event_id=int(eid), job_id=int(jid), job_event=int(je))
        out.append(g)
    return out


def to_production(src, data, i, readout_type='wire', seed=0, merge=1):
    """Shard ``i`` of a format-2 sample as production v1 files.

    Per entry and volume, the steps are the format-2 deposits sorted by group
    (stable), so each group is a run of consecutive rows, as JAXTPC makes
    them; :data:`PRODUCTION_OUTSIDE` steps in no volume come before and
    after. A step's ``track_id`` is its group's track. ``step_deposit``
    carries the rows, charge, photons, ``group_runs`` and random
    ``in_window`` bits (about a quarter of the steps reach no plane). Hits
    keep the format-2 cells in order (groups without cells dropped), in
    format 3's encoding. The label is the ``labl`` in pysupera's names, ids =
    rows, with no first / last point on rows that are neither a fragment
    nor an instance. The sensor file is the format-2 one. The task holds
    ``merge`` edep-sim jobs, the entries split between them in order; each
    job's steps are its own file."""
    from .readers.jaxtpc_hits import JAXTPCHitsReader
    from .readers.jaxtpc_labl import LABEL_RENAME
    import shutil
    rng = np.random.default_rng(seed)
    ro, task = readout_type, _prod_task(i, merge)
    j = os.path.join
    sim = j(data, f'jaxtpc_{ro}', 'j000000', f'jaxtpc_{ro}_{task}')
    sup = j(data, f'supera_{ro}', 'j000000', f'supera_{ro}_{task}')
    for d in (j(data, 'edepsim', 'j000000'), sup,
              *(j(sim, m) for m in ('sensor', 'hits', 'step_deposit'))):
        os.makedirs(d, exist_ok=True)
    name = lambda m: j(sim, m, f'sim_{ro}_{m}_jaxtpc_{ro}_{task}.h5')
    srcf = lambda m: j(src, m, f'sim_{m}_{i:04d}.h5')
    shutil.copy(srcf('sensor'), name('sensor'))
    coords = ('py', 'pz', 'time') if ro == 'pixel' else ('wire', 'time')
    nbits = 1 if ro == 'pixel' else 3
    n_before, n_after = PRODUCTION_OUTSIDE
    with contextlib.ExitStack() as stack, h5py.File(srcf('step'), 'r') as S, h5py.File(srcf('hits'), 'r') as H, \
            h5py.File(srcf('labl'), 'r') as L, \
            h5py.File(name('step_deposit'), 'w') as SD, \
            h5py.File(name('hits'), 'w') as HO, \
            h5py.File(j(sup, f'supera_{ro}_{task}.h5'), 'w') as LO:
        keys = sorted(k for k in S if k.startswith('entry_'))
        n_ev = len(keys)
        eids = [int(S[k].attrs['event_id']) for k in keys]
        job = i * merge + np.arange(n_ev) * merge // max(n_ev, 1)
        job_event = np.array([int((job[:e] == job[e]).sum()) for e in range(n_ev)])
        st_e = []
        for jid in np.unique(job):
            sel = np.flatnonzero(job == jid)
            ST = h5py.File(j(data, 'edepsim', 'j000000',
                             f'edepsim_j{jid:06d}-{jid:06d}_step.h5'), 'w')
            stack.enter_context(ST)
            st_e += _write_dprod(ST, [eids[e] for e in sel], job[sel], job_event[sel])
        sd_e = _write_dprod(SD, eids, job, job_event)
        h_e = _write_dprod(HO, eids, job, job_event)
        l_e = _write_dprod(LO, eids, job, job_event)
        for c, kind in ((SD, 'step_deposit'), (HO, 'hits')):
            cfg = c.create_group('config')
            cfg.attrs.update(format_version=3, readout_type=ro, role=kind,
                             group_size=5, gap_threshold_mm=3.0,
                             hits_threshold=PRODUCTION_THRESHOLD)
        LO.attrs.update(layout='label', readout_type=ro)
        for e, k in enumerate(keys):
            se, he, le = S[k], H[k], L[k]
            vks = sorted(x for x in se if x.startswith('volume_'))
            cols = {c: [] for c in ('positions', 'de', 'dx', 'theta', 'phi',
                                    't', 'p', 'track_id')}

            def add(n, v=None, order=None):
                if v is None:
                    cols['positions'].append(rng.uniform(5000, 6000, (n, 3)))
                    for c in ('de', 'dx', 'theta', 'phi', 't', 'p'):
                        cols[c].append(rng.uniform(0.1, 1.0, n))
                    cols['track_id'].append(np.full(n, 999))
                    return
                vg = se[v]
                pos = vg['positions'][()][order].astype(np.float64) \
                    * vg.attrs['pos_step_mm'] + np.array(
                        [vg.attrs[f'pos_origin_{a}'] for a in 'xyz'])
                cols['positions'].append(pos)
                for c in ('de', 'dx', 'theta', 'phi'):
                    cols[c].append(vg[c][()][order].astype(np.float64))
                cols['t'].append(vg['t0_us'][()][order].astype(np.float64) * 1000)
                cols['p'].append(rng.uniform(1, 500, len(order)))
                d2g = he[v]['deposit_to_group'][()]
                cols['track_id'].append(he[v]['group_to_track'][()][d2g[order]])

            add(n_before)
            row = n_before
            for v in vks:
                d2g = he[v]['deposit_to_group'][()]
                order = np.argsort(d2g, kind='stable')
                add(len(order), v, order)
                rows = np.arange(row, row + len(order))
                row += len(order)
                g = sd_e[e].create_group(v)
                g.attrs['n_steps'] = len(order)
                g.create_dataset('step_index', data=np.diff(rows, prepend=0)
                                 .astype(np.uint32))
                for c in ('charge', 'photons'):
                    g.create_dataset(c, data=se[v][c][()][order].astype(np.float32))
                g.create_dataset('group_runs', data=np.bincount(
                    d2g, minlength=len(he[v]['group_to_track'])).astype(np.uint16))
                bits = rng.integers(1, 2 ** nbits, len(order))
                bits[rng.random(len(order)) < 0.25] = 0
                g.create_dataset('in_window', data=bits.astype(np.uint8))
            add(n_after)
            sd_e[e].attrs['n_volumes'] = len(vks)
            for c, a in cols.items():
                a = np.concatenate(a)
                dt = {'positions': np.float32, 'track_id': np.int32,
                      'dx': np.float16, 'theta': np.float16,
                      'phi': np.float16}.get(c, np.float32)
                st_e[e].create_dataset(c, data=a.astype(dt))
            # hits, format 3
            h_e[e].attrs['threshold'] = PRODUCTION_THRESHOLD
            scale = PRODUCTION_THRESHOLD / 16
            for v in vks:
                hv = h_e[e].create_group(v)
                for pk, pg in he[v].items():
                    if not isinstance(pg, h5py.Group):
                        continue
                    dec = (JAXTPCHitsReader._decode_plane_pixel(pg) if ro == 'pixel'
                           else JAXTPCHitsReader._decode_plane_wire(pg))
                    *xyz, gid, q = dec
                    ids, sizes = np.unique(gid, return_counts=True)
                    # unique sorts: the format-2 CSR is in group order already
                    assert (np.repeat(ids, sizes) == gid).all()
                    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
                    peak = np.array([s + np.argmax(np.abs(q[s:s + n]))
                                     for s, n in zip(starts, sizes)], np.int64)
                    og = hv.create_group(pk)
                    og.create_dataset('group_ids', data=(ids + 1).astype(np.int32))
                    og.create_dataset('group_sizes', data=sizes.astype(np.uint16))
                    for c, a in zip(coords, xyz):
                        cen = a[peak] if len(peak) else np.zeros(0, a.dtype)
                        og.create_dataset(f'group_center_{c}', data=cen.astype(np.int16))
                        og.create_dataset(f'offset_{c}', data=(
                            a - np.repeat(cen, sizes)).astype(np.int8))
                    ch = og.create_dataset('charge', data=np.round(
                        q / scale).astype(np.int32))
                    ch.attrs.update(scale_factor=scale, units=(
                        'electron/us' if ro == 'pixel' else 'electron'))
            # label
            inv = {b: a for a, b in LABEL_RENAME.items()}
            inv.update(geant4_trackid='track_id',
                       geant4_parent_trackid='parent_track_id')
            p = {c: d[()] for c, d in le['particle'].items()}
            n = len(p['parent'])
            rows = np.arange(n)
            noone = (p['fragment'] != rows) & (p['instance'] != rows)
            pg = l_e[e].create_group('particles')
            pg.create_dataset('id', data=rows.astype(np.int32))
            for c, a in p.items():
                if c.endswith(('_pos', '_mom')) and c.split('_')[0] in ('first', 'last'):
                    a = a.astype(np.float32)
                    a[noone] = np.nan
                pg.create_dataset(inv.get(c, c), data=a)
            ig = l_e[e].create_group('interactions')
            it = {c: d[()] for c, d in le['interaction'].items()}
            for c, a in it.items():
                ig.create_dataset(c, data=a)
            ni = len(it['x'])
            ig.create_dataset('interaction_id', data=np.arange(ni, dtype=np.int32))
            ig.create_dataset('reaction', data=np.array(['CC'] * ni, dtype=object),
                              dtype=h5py.string_dtype())
            le_row = p['fragment_sem_type'] == 5
            for v in vks:
                gf = le[v]['group_fragment'][()]
                vg = l_e[e].create_group(v)
                vg.create_dataset('fragment_id', data=gf.astype(np.int32))
                vg.create_dataset('is_le', data=np.where(
                    gf >= 0, le_row[np.maximum(gf, 0)], False))
    return data
