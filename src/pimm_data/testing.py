"""
Synthetic fixture generators: the doraemon LArTPC production (dprod layout:
edep-sim step, JAXTPC step_deposit / sensor / hits, pysupera label), LUCiD
(v3) and optical.

Real fixtures are produced by the JAXTPC and LUCiD
simulation pipelines, but those take GPU-bound physics runs and
gigabytes of edepsim input — overkill for exercising the reader /
dataset plumbing.

This module builds minimal schema-conformant fixtures from pure
numpy + h5py, with no dependency on JAX, edepsim, Geant4, or any
production code. The generated files are tiny (a few KB each) and
satisfy every cross-modality invariant the readers and dataset layer
rely on:

* **LArTPC** (:func:`make_production_sample`). Each volume's steps are
  runs of groups (``step_deposit``; the volumes' rows interleave in the step
  file), a group's steps carry one Geant4 track, hits name the same 1-based
  group ids, and a fragment's first point is one of its steps.
* **LUCiD.** Every ``step.track_idx`` appears in
  ``labl.per_track.track_id``; every ``hits.particle_idx`` and
  ``labl.per_track.particle_idx`` is a valid index into the per-
  particle tables; every ``labl.per_track.ancestor`` is itself a
  ``track_id`` in ``per_track``.

Usage::

    from pimm_data.testing import make_production_sample, make_lucid_sample
    data_root = make_production_sample('/tmp/doraemon_synth', 'wire')
    make_lucid_sample('/tmp/lucid_synth',   dataset_name='wc',  n_events=2)

Each is deterministic given its seed.
"""

from __future__ import annotations

import contextlib
import os

import h5py
import numpy as np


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
                # file_index is intrinsic in real data and is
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




# ---------------------------------------------------------------------------
# LArTPC: the doraemon production (dprod layout)
# ---------------------------------------------------------------------------

EVENT_ID_BASE = 1000      # event ids deliberately unlike positions
#: steps in no volume, at the start and the end of each entry
PRODUCTION_OUTSIDE = (2, 1)
PRODUCTION_THRESHOLD = 10.0
_GRID_WIRE = dict(num_wires=(200, 200, 160), num_time_steps=300)
_GRID_PIXEL = dict(n_pixels=(120, 120), num_time_steps=300)
_WIRE_PLANES = ('U', 'V', 'Y')
_HALF = 2160.0
#: the label file's nominal drift frame: velocity (mm/ns) and, per volume,
#: the drift direction (-1 toward x_min for even volumes, +1 for odd)
PRODUCTION_VELOCITY_MM_NS = 1.6e-3

#: (pdg, sem_type) of the fragment rows 0-5 of every synthetic event. Rows
#: 0-2 head instances; fragments 3, 4 belong to instance 0 and 5 to 1 (5 is
#: a low-energy scatter of the photon); 2, a proton, is LE too. Row 6 is
#: neither a fragment nor an instance (a merged delta ray).
SUPERA_FRAGMENTS = ((13, 2), (22, 1), (2212, 5), (11, 3), (11, 4), (11, 5))
SUPERA_INSTANCE_OF = (0, 1, 2, 0, 0, 1)
_N_PARTICLES = 7


def production_task(i, merge=1):
    """Task token of synthetic task ``i``: jobs ``i*merge`` .. ``i*merge+merge-1``."""
    return f'j{i * merge:06d}-{i * merge + merge - 1:06d}'


def make_production_sample(outdir, readout='wire', n_events=3, n_tasks=2,
                           merge=2, n_volumes=2, n_groups=6, seed=0,
                           empty_volume=True, digitized=True):
    """A dprod campaign under ``{outdir}/data`` (format 4); returns that
    ``data`` root.

    ``n_tasks`` tasks of ``n_events`` events, each task over ``merge``
    edep-sim jobs (one step and one mctruth file per job, the events split
    between them in order), as dprod writes them::

        edepsim/j000000/edepsim_<job>_{step,mctruth}.h5
        jaxtpc_<ro>/j000000/jaxtpc_<ro>_<task>/{sensor,hits,step_deposit,corr}/*.h5
        supera_<ro>/j000000/supera_<ro>_<task>/supera_<ro>_<task>.h5

    Event ``e`` of task ``i`` has ``event_id`` ``EVENT_ID_BASE + i*n_events +
    e``. Per event: the seven particle rows of :data:`SUPERA_FRAGMENTS`, two
    interactions, ``n_volumes`` volumes of ``n_groups`` groups. Each group
    is a run of 1-5 steps (:data:`PRODUCTION_OUTSIDE` steps in no volume
    before and after) owned by a random fragment row, or none (the first
    group made in every volume never); its steps carry one Geant4 track: the row's
    ``track_id``, or for every third group another track merged into the
    fragment. The events are made in Geant4 order and written in format 4
    (:func:`_format4`): step rows in position order with the track ids and
    momenta in mctruth (``steps/track_id``, ``p``, ``step_row``), step_deposit
    rows in step-file order with groups numbered by first row, hits blocks
    numbered per plane, linked through corr. A fragment
    row's first / last point is the first / last step of its groups; rows
    that are neither a fragment nor an instance have none (NaN). About 80%
    of groups have hits on each plane; about a quarter of the steps reach
    no plane in the window.

    With ``empty_volume`` the last event of every task has nothing in
    volume 0 (no step, group, hit or sensor cell), as production has when no
    charge reaches a volume inside the readout window: every group and
    dataset is still written, zero-length. ``digitized=False`` (wire): float
    values with no pedestal, as JAXTPC writes without digitization.
    """
    assert readout in ('wire', 'pixel'), readout
    rng = np.random.default_rng(seed)
    grid = _GRID_WIRE if readout == 'wire' else _GRID_PIXEL
    data = os.path.join(outdir, 'data')
    j = os.path.join
    for i in range(n_tasks):
        task = production_task(i, merge)
        sim = j(data, f'jaxtpc_{readout}', 'j000000', f'jaxtpc_{readout}_{task}')
        sup = j(data, f'supera_{readout}', 'j000000', f'supera_{readout}_{task}')
        for d in (j(data, 'edepsim', 'j000000'), sup,
                  *(j(sim, m) for m in ('sensor', 'hits', 'step_deposit', 'corr'))):
            os.makedirs(d, exist_ok=True)
        ids = EVENT_ID_BASE + i * n_events + np.arange(n_events)
        job = i * merge + np.arange(n_events) * merge // max(n_events, 1)
        job_event = np.array([int((job[:e] == job[e]).sum())
                              for e in range(n_events)])
        events = [_format4(_production_event(
            rng, readout, n_volumes,
            [0 if empty_volume and e == n_events - 1 and v == 0 else n_groups
             for v in range(n_volumes)], grid))
            for e in range(n_events)]
        for jid in np.unique(job):
            sel = np.flatnonzero(job == jid)
            base = j(data, 'edepsim', 'j000000', f'edepsim_j{jid:06d}-{jid:06d}')
            with h5py.File(base + '_step.h5', 'w') as f, \
                    h5py.File(base + '_mctruth.h5', 'w') as m:
                f.create_group('schema').attrs.update(
                    role='step', format_version=4, step_order='position')
                m.create_group('schema').attrs.update(role='mctruth', format_version=4)
                for g, e in zip(_dprod(f, ids[sel], job[sel], job_event[sel]),
                                sel):
                    for c, a in events[e]['steps'].items():
                        g.create_dataset(c, data=a)
                for g, e in zip(_dprod(m, ids[sel], job[sel], job_event[sel]),
                                sel):
                    for c, a in events[e]['truth'].items():
                        g.create_dataset(f'steps/{c}', data=a)
        name = lambda m: j(sim, m, f'sim_{readout}_{m}_jaxtpc_{readout}_{task}.h5')
        with h5py.File(name('step_deposit'), 'w') as f:
            _production_config(f, readout, 'step_deposit', n_volumes)
            for g, ev in zip(_dprod(f, ids, job, job_event), events):
                for v, d in enumerate(ev['volumes']):
                    vg = g.create_group(f'volume_{v}')
                    vg.attrs['n_steps'] = len(d['rows'])
                    vg.attrs['n_groups'] = d['n_groups']
                    vg.create_dataset('step_index', data=np.diff(
                        d['rows'], prepend=0).astype(np.uint32))
                    vg.create_dataset('group', data=d['group'].astype(np.uint16))
                    for c in ('charge', 'photons'):
                        vg.create_dataset(c, data=d[c].astype(np.float32))
                    vg.create_dataset('in_window', data=d['in_window'])
                    # no space charge: the drift shift is exactly 0
                    vg.create_dataset('drift_shift', data=np.zeros((len(d['rows']), 3), np.float32))
        with h5py.File(name('hits'), 'w') as f:
            _production_config(f, readout, 'hits', n_volumes)
            for g, ev in zip(_dprod(f, ids, job, job_event), events):
                for v, d in enumerate(ev['volumes']):
                    vg = g.create_group(f'volume_{v}')
                    for pk, h in d['hits'].items():
                        pg = vg.create_group(pk)
                        pg.attrs['n_entries'] = len(h['charge'])
                        for c, a in h.items():
                            ds = pg.create_dataset(c, data=a)
                        ch = pg['charge']
                        ch.attrs.update(scale_factor=PRODUCTION_THRESHOLD / 16,
                                        units=('electron/us' if readout == 'pixel'
                                               else 'electron'))
                        pg.attrs['n_groups'] = len(h['group_sizes'])
        with h5py.File(name('corr'), 'w') as f:
            _production_config(f, readout, 'corr', n_volumes)
            for g, ev in zip(_dprod(f, ids, job, job_event), events):
                for v, d in enumerate(ev['volumes']):
                    vg = g.create_group(f'volume_{v}')
                    for pk, m in d['corr'].items():
                        vg.create_dataset(f'{pk}/group', data=m.astype(np.uint16))
        with h5py.File(name('sensor'), 'w') as f:
            cfg = _production_config(f, readout, 'sensor', n_volumes)
            cfg.attrs['num_time_steps'] = int(grid['num_time_steps'])
            cfg.create_dataset('volume_ranges', data=_volume_ranges(n_volumes))
            if readout == 'wire':
                cfg.create_dataset('num_wires', data=np.array(
                    [grid['num_wires']] * n_volumes, np.int32))
                if digitized:
                    cfg.create_dataset('pedestals', data=np.array(
                        [[1843, 1843, 410]] * n_volumes, np.int32))
            for g, ev in zip(_dprod(f, ids, job, job_event), events):
                for v, d in enumerate(ev['volumes']):
                    vg = g.create_group(f'volume_{v}')
                    for pk, sn in d['sensor'].items():
                        pg = vg.create_group(pk)
                        for c, (start, delta) in sn['coords'].items():
                            pg.attrs[f'{c}_start'] = start
                            pg.create_dataset(f'delta_{c}', data=delta)
                        pg.attrs['n_pixels'] = len(sn['values'])
                        values = sn['values']
                        if readout == 'wire' and digitized:
                            pg.attrs['pedestal'] = sn['pedestal']
                        elif readout == 'wire':
                            values = (values.astype(np.float32)
                                      - np.float32(sn['pedestal']))
                        pg.create_dataset('values', data=values)
        with h5py.File(j(sup, f'supera_{readout}_{task}.h5'), 'w') as f:
            f.attrs.update(layout='label', readout_type=readout,
                           point_source='deposits')
            for g, ev in zip(_dprod(f, ids, job, job_event), events):
                pg = g.create_group('particles')
                for c, a in ev['particles'].items():
                    pg.create_dataset(c, data=a)
                ig = g.create_group('interactions')
                for c, a in ev['interactions'].items():
                    if c == 'reaction':
                        ig.create_dataset(c, data=a, dtype=h5py.string_dtype())
                    else:
                        ig.create_dataset(c, data=a)
                for v, d in enumerate(ev['volumes']):
                    vg = g.create_group(f'volume_{v}')
                    vg.create_dataset('fragment_id', data=d['owner'].astype(np.int32))
                    le = np.array([SUPERA_FRAGMENTS[o][1] == 5 if o >= 0 else False
                                   for o in d['owner']], bool)
                    vg.create_dataset('is_le', data=le)
    return data


def _volume_ranges(n_volumes):
    """(n_vol, 3, 2) float32: each volume's (min, max) along x / y / z, the
    volumes tiling x and sharing y / z."""
    ranges = np.zeros((n_volumes, 3, 2), dtype=np.float32)
    edges = np.linspace(-_HALF, _HALF, n_volumes + 1, dtype=np.float32)
    for v in range(n_volumes):
        ranges[v] = ((edges[v], edges[v + 1]), (-_HALF, _HALF), (-_HALF, _HALF))
    return ranges


def nominal_position(p4, n_volumes):
    """pysupera 4.3's nominal columns for (n, 4) points (x, y, z mm, t ns)
    in the fixture's volumes: position ``x - drift_direction * v * t`` (no
    space charge, so a zero drift shift; NaN unless the status is 0), volume
    (-1: none, half-open ranges) and status (0 ok, 1 outside every volume, 2
    no position)."""
    p4 = np.asarray(p4, np.float64).reshape(-1, 4)
    ranges = _volume_ranges(n_volumes)
    fin = np.isfinite(p4[:, :3]).all(axis=1)
    vol = np.full(len(p4), -1, np.int64)
    for v in range(n_volumes):
        with np.errstate(invalid='ignore'):
            inside = ((p4[:, :3] >= ranges[v, :, 0])
                      & (p4[:, :3] < ranges[v, :, 1])).all(axis=1)
        vol[fin & inside & (vol < 0)] = v
    status = np.where(~fin, 2, np.where(vol < 0, 1, 0))
    dd = np.where(vol % 2 == 0, -1.0, 1.0)
    nom = p4[:, :3].copy()
    nom[:, 0] -= dd * PRODUCTION_VELOCITY_MM_NS * p4[:, 3]
    nom[status != 0] = np.nan
    return (nom.astype(np.float32), vol.astype(np.int8),
            status.astype(np.int8))


def _dprod(f, ids, job, job_event):
    """``/dprod/events`` and one ``entry_NNNNNN`` per event; the entries."""
    ev = f.create_group('dprod/events')
    ev.attrs['order'] = 'file'              # row k is entry k
    ev.create_dataset('event_id', data=np.asarray(ids, np.int64))
    ev.create_dataset('job_id', data=np.asarray(job, np.int64))
    ev.create_dataset('job_event', data=np.asarray(job_event, np.int64))
    out = []
    for k, (e, jid, je) in enumerate(zip(ids, job, job_event)):
        g = f.create_group(f'entry_{k:06d}')
        g.attrs.update(event_id=int(e), job_id=int(jid), job_event=int(je))
        out.append(g)
    return out


def _production_config(f, readout, role, n_volumes):
    cfg = f.create_group('config')
    cfg.attrs.update(format_version=4, readout_type=readout, role=role,
                     n_volumes=n_volumes, group_size=5, gap_threshold_mm=3.0,
                     hits_threshold=PRODUCTION_THRESHOLD,
                     production_version='synthetic')
    return cfg


def _production_event(rng, readout, n_volumes, n_groups, grid):
    """One event: steps, per volume groups / hits / sensor, label tables.
    ``n_groups``: per volume (0: nothing in it)."""
    P = _N_PARTICLES
    ranges = _volume_ranges(n_volumes)
    cols = {c: [] for c in ('positions', 'de', 'dx', 'theta', 'phi', 't', 'p',
                            'track_id')}

    def add_steps(lo, hi, n, track):
        cols['positions'].append(rng.uniform(lo, hi, (n, 3)))
        cols['de'].append(rng.uniform(0.05, 2.0, n))
        cols['dx'].append(rng.uniform(0.1, 1.0, n))
        cols['theta'].append(rng.uniform(0, np.pi, n))
        cols['phi'].append(rng.uniform(-np.pi, np.pi, n))
        cols['t'].append(np.sort(rng.uniform(0.0, 5000.0, n)))
        cols['p'].append(rng.uniform(1.0, 500.0, n))
        cols['track_id'].append(np.full(n, track))

    n_before, n_after = PRODUCTION_OUTSIDE
    add_steps(np.full(3, 5000.0), np.full(3, 6000.0), n_before, 999)
    row = n_before
    first = {}                       # particle row -> its steps' rows
    volumes = []
    planes = ('Pixel',) if readout == 'pixel' else _WIRE_PLANES
    coords = ('py', 'pz', 'time') if readout == 'pixel' else ('wire', 'time')
    for v in range(n_volumes):
        lo, hi = ranges[v, :, 0] + 10, ranges[v, :, 1] - 10
        ng = n_groups[v]
        owner = rng.integers(-1, 6, ng)
        owner[:1] = -1
        runs = rng.integers(1, 6, ng)
        rows = [np.zeros(0, np.int64)]
        for g in range(ng):
            n = int(runs[g])
            o = int(owner[g])
            # a fragment's own track, or (every third group) another track
            # merged into it, as pysupera merges a shower's tracks
            add_steps(lo, hi, n, (o + 1 if g % 3 else 100 + 10 * o + g)
                      if o >= 0 else 900 + g)
            r = np.arange(row, row + n)
            rows.append(r)
            if o >= 0:
                first.setdefault(o, []).append(r)
            row += n
        rows = np.concatenate(rows)
        nbits = len(planes)
        inw = rng.integers(1, 2 ** nbits, len(rows))
        inw[rng.random(len(rows)) < 0.25] = 0
        d = dict(rows=rows, runs=runs, owner=owner,
                 charge=rng.uniform(1e3, 5e4, len(rows)),
                 photons=rng.uniform(1e3, 5e4, len(rows)),
                 in_window=inw.astype(np.uint8), hits={}, sensor={})
        for pk in planes:
            hit = np.flatnonzero(rng.random(ng) < 0.8)
            if ng and not len(hit):
                hit = np.array([ng - 1])
            sizes = rng.integers(1, 6, len(hit))
            if readout == 'pixel':
                limits = (grid['n_pixels'][0], grid['n_pixels'][1],
                          grid['num_time_steps'])
            else:
                limits = (grid['num_wires'][planes.index(pk)],
                          grid['num_time_steps'])
            h = {'group_ids': (hit + 1).astype(np.int32),
                 'group_sizes': sizes.astype(np.uint16)}
            cells = []
            for c, lim in zip(coords, limits):
                cen = rng.integers(5, min(lim, 120) - 5, len(hit))
                off = rng.integers(-3, 4, int(sizes.sum()))
                h[f'group_center_{c}'] = cen.astype(np.int16)
                h[f'offset_{c}'] = off.astype(np.int8)
                cells.append(np.repeat(cen, sizes) + off)
            q = rng.integers(16, 4000, int(sizes.sum()))
            if readout == 'pixel':
                q[rng.random(len(q)) < 0.05] *= -1
            h['charge'] = q.astype(np.int32)
            d['hits'][pk] = h
            # the readout: the hit cells, deduplicated, plus a few more
            cells = np.stack(cells, 1)
            extra = np.stack([rng.integers(0, min(lim, 120), 5 if ng else 0)
                              for lim in limits], 1)
            cells = np.unique(np.concatenate([cells, extra]), axis=0)
            sn = {'coords': {}}
            for k, c in enumerate(coords):
                a = cells[:, k].astype(np.int64)
                # an empty plane: zero-length deltas, start 0
                start = int(a[0]) if len(a) else 0
                sn['coords'][c] = (start, np.diff(a, prepend=start).astype(np.int16))
            if readout == 'wire':
                sn['pedestal'] = 410 if pk == 'Y' else 1843
                # induction planes are bipolar: below the pedestal too
                low = 5 if pk == 'Y' else -300
                sn['values'] = (sn['pedestal'] + rng.integers(low, 400, len(cells))) \
                    .astype(np.uint16)
            else:
                sn['values'] = rng.integers(-50, 4000, len(cells)).astype(np.int32)
            d['sensor'][pk] = sn
        volumes.append(d)
    add_steps(np.full(3, 5000.0), np.full(3, 6000.0), n_after, 999)
    steps = {c: np.concatenate(a) for c, a in cols.items()}
    # edep-sim writes steps in Geant4 order, so the volumes' rows interleave:
    # merge the volumes' blocks at random, each keeping its order
    inner = np.arange(n_before, row)
    who = np.concatenate([np.full(len(d['rows']), v)
                          for v, d in enumerate(volumes)])
    rng.shuffle(who)
    new_of_old = np.arange(row + n_after)
    for v, d in enumerate(volumes):
        new_of_old[d['rows']] = inner[who == v]
        d['rows'] = new_of_old[d['rows']]
    order = np.argsort(new_of_old)
    steps = {c: a[order] for c, a in steps.items()}
    first = {o: (new_of_old[np.concatenate(r)].min(),
                 new_of_old[np.concatenate(r)].max()) for o, r in first.items()}
    steps = {'positions': steps['positions'].astype(np.float32),
             'de': steps['de'].astype(np.float32),
             'dx': steps['dx'].astype(np.float16),
             'theta': steps['theta'].astype(np.float16),
             'phi': steps['phi'].astype(np.float16),
             't': steps['t'].astype(np.float32),
             'p': steps['p'].astype(np.float32),
             'track_id': steps['track_id'].astype(np.int32)}

    # the label tables, pysupera's names; ids are rows
    rows = np.arange(P)
    frag = rows < 6
    inst_of = np.array(list(SUPERA_INSTANCE_OF) + [-1])
    pdg = np.array([f[0] for f in SUPERA_FRAGMENTS] + [11])
    sem = np.array([f[1] for f in SUPERA_FRAGMENTS] + [3])
    pos = {k: np.full((P, 4), np.nan, np.float32) for k in ('first_pos', 'last_pos')}
    for r, (a, b) in first.items():
        for k, s_ in (('first_pos', a), ('last_pos', b)):
            pos[k][r, :3] = steps['positions'][s_]
            pos[k][r, 3] = steps['t'][s_]
    for r in range(3):
        # an instance row holds its instance's points: those of its non-LE
        # fragments (none: the row keeps its own)
        mine = [o for o in first if SUPERA_INSTANCE_OF[o] == r
                and SUPERA_FRAGMENTS[o][1] != 5]
        if mine:
            a = min(first[o][0] for o in mine)
            b = max(first[o][1] for o in mine)
            pos['first_pos'][r, :3], pos['first_pos'][r, 3] = \
                steps['positions'][a], steps['t'][a]
            pos['last_pos'][r, :3], pos['last_pos'][r, 3] = \
                steps['positions'][b], steps['t'][b]
    inter_of = np.where(inst_of == 2, 1, 0)
    particles = {
        'id': rows.astype(np.int32),
        'frag_id': np.where(frag, rows, -1).astype(np.int32),
        'inst_id': np.where(rows < 3, rows, -1).astype(np.int32),
        'frag_inst_id': np.where(frag, inst_of, -1).astype(np.int32),
        'frag_parent_id': np.where(frag, rows, -1).astype(np.int32),
        'inst_parent_id': np.where(rows < 3, rows, -1).astype(np.int32),
        'parent_id': np.where(rows < 2, rows, 0).astype(np.int32),
        'ancestor_id': np.where(rows == 1, 1, 0).astype(np.int32),
        'interaction_id': inter_of.astype(np.int32),
        'pdg': pdg.astype(np.int32),
        'sem_type': sem.astype(np.int8),
        'frag_sem_type': np.where(frag, sem, -1).astype(np.int8),
        'inst_sem_type': np.where(rows < 3, sem, -1).astype(np.int8),
        'interaction_type': rows.astype(np.int32),
        'track_id': (rows + 1).astype(np.int32),
        'parent_track_id': np.where(rows < 2, -1, 1).astype(np.int32),
        'parent_pdg': np.where(rows < 2, 0, 13).astype(np.int32),
        'geant4_parent_pdg': np.where(rows < 2, -1, 13).astype(np.int32),
        'frag_merge_count': np.where(frag, 2, -1).astype(np.int32),
        'inst_merge_count': np.where(rows < 3, 3, -1).astype(np.int32),
        'mass': np.full(P, 105.66, np.float32),
    }
    for k in ('start_pos', 'start_mom', 'first_mom', 'last_mom', 'end_pos',
              'end_mom'):
        particles[k] = (rng.normal(size=(P, 4)) * 100).astype(np.float32)
    particles.update(pos)
    for which in ('first', 'last'):
        (particles[f'{which}_pos_nominal'], particles[f'{which}_volume'],
         particles[f'{which}_status']) = nominal_position(
            pos[f'{which}_pos'], n_volumes)
    vx = rng.normal(size=(2, 4)) * 100
    interactions = {
        'interaction_id': np.arange(2, dtype=np.int32),
        'x': vx[:, 0].astype(np.float32), 'y': vx[:, 1].astype(np.float32),
        'z': vx[:, 2].astype(np.float32), 'time': vx[:, 3].astype(np.float32),
        'vertex_id': np.arange(2, dtype=np.int32),
        'energy_sum': np.full(2, 100.0, np.float32),
        'ke_sum': np.full(2, 90.0, np.float32),
        'part_start': np.array([0, 2], np.int32),
        'part_end': np.array([2, 3], np.int32),
        'reaction': np.array(['CC', 'NC'], dtype=object),
    }
    (interactions['vertex_nominal'], interactions['vertex_volume'],
     interactions['vertex_status']) = nominal_position(vx, n_volumes)
    return dict(steps=steps, volumes=volumes, particles=particles,
                interactions=interactions)


def _spread3(v):
    v = np.asarray(v, np.uint64) & np.uint64(0x1fffff)
    for s, m in ((32, 0x1f00000000ffff), (16, 0x1f0000ff0000ff),
                 (8, 0x100f00f00f00f00f), (4, 0x10c30c30c30c30c3),
                 (2, 0x1249249249249249)):
        v = (v | (v << np.uint64(s))) & np.uint64(m)
    return v


def _position_order(pos, t, de):
    """edep-sim's step-file order: Morton code of the 0.01 mm cell, then x, y,
    z, t, de, then the Geant4 row."""
    pos = np.asarray(pos, np.float32)
    code = np.zeros(len(pos), np.uint64)
    for k in range(3):
        c = np.clip(np.floor(pos[:, k].astype(np.float64) / 0.01) + 1048576.0,
                    0, 2097151).astype(np.uint64)
        code |= _spread3(c) << np.uint64(k)
    return np.lexsort((np.arange(len(pos)), de, t, pos[:, 2], pos[:, 1],
                       pos[:, 0], code))


def _format4(ev):
    """An event made in Geant4 order (:func:`_production_event`), as format 4
    writes it: step rows in position order without ``track_id`` / ``p``, which
    go with ``step_row`` to ``truth`` (mctruth ``steps/``, Geant4 order);
    per volume the step rows in step-file order with their ``group`` numbered
    1.. by first row (``n_groups``; ``owner`` follows), hits blocks in
    position order without ``group_ids``, and ``corr`` (per plane, the group of
    each block)."""
    st = ev['steps']
    o = _position_order(st['positions'], st['t'], st['de'])
    row = np.empty(len(o), np.int32)
    row[o] = np.arange(len(o))
    ev['truth'] = {'track_id': st['track_id'].astype(np.int32),
                   'p': st['p'].astype(np.float32), 'step_row': row}
    ev['steps'] = {c: a[o] for c, a in st.items() if c not in ('track_id', 'p')}
    for d in ev['volumes']:
        rows = row[d.pop('rows')]
        runs = d.pop('runs')
        gid = np.repeat(np.arange(1, len(runs) + 1), runs)
        so = np.argsort(rows, kind='stable')
        relabel = np.zeros(len(runs) + 1, np.int64)
        seen, first = np.unique(gid[so], return_index=True)
        relabel[seen[np.argsort(first)]] = np.arange(1, len(seen) + 1)
        d['rows'], d['group'], d['n_groups'] = rows[so], relabel[gid][so], len(runs)
        for c in ('charge', 'photons', 'in_window'):
            d[c] = d[c][so]
        owner = np.empty_like(d['owner'])
        owner[relabel[1:] - 1] = d['owner']
        d['owner'] = owner
        d['corr'] = {}
        for pk, h in d['hits'].items():
            sizes = h['group_sizes'].astype(np.int64)
            code = np.zeros(len(sizes), np.uint64)
            for a_, c_ in enumerate(sorted(k for k in h if k.startswith('group_center_'))):
                code |= _spread3(np.asarray(h[c_], np.int64) + 32768) << np.uint64(a_)
            bo = np.argsort(code, kind='stable')
            st_ = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int64)
            ns = sizes[bo]
            eidx = (np.repeat(st_[bo] - np.r_[0, np.cumsum(ns)[:-1]], ns)
                    + np.arange(int(ns.sum())))
            d['corr'][pk] = relabel[h.pop('group_ids').astype(np.int64)][bo]
            d['hits'][pk] = {c: (a[bo] if c == 'group_sizes' or c.startswith('group_center_')
                                 else a[eidx]) for c, a in h.items()}
    return ev
