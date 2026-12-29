"""Load a JAXTPC-exported plane-geometry JSON into the registry the dense sensor
path consumes. The JSON is produced by ``JAXTPC/scripts/export_plane_geometry.py``
from the detector config (the geometry source of truth); pimm-data reads the plain
JSON — **no JAXTPC dependency**.

    geom = load_plane_registry("cubic_wireplane_geometry.json")   # ships in data/
    dict(type='Densify', geom=geom, modality='sensor')

The registry is keyed by canonical plane id (matching the per-point ``plane_gid``
the sensor reader surfaces), with per-plane ``n_wires``/``n_ticks``/``pedestal``/
``wire_lengths`` (meters) — what densify needs to size each plane's grid.

The bundled JSON is a convenience default, not a commitment: ``_resolve`` takes
any path and only falls back to ``data/``. A consumer with its own detector
passes its own export. The noise stages (:mod:`pimm_data.detector_transforms`,
``AddNoise`` / ``Digitize``) read ``wire_lengths`` and ``pedestal`` from it.
"""

import json
import os

import numpy as np

from .jaxtpc import canonical_plane_id

_DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


def _resolve(path):
    for cand in (path, os.path.join(_DATA_DIR, path),
                 os.path.join(_DATA_DIR, str(path) + '.json')):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        f"plane-geometry file {path!r} not found (looked in cwd and {_DATA_DIR})")


def _wire_lengths(spec, n_wires):
    """Constant planes store a scalar (collection); varying ones a per-wire array."""
    if isinstance(spec, (int, float)):
        return np.full(int(n_wires), float(spec), dtype=np.float32)
    arr = np.asarray(spec, dtype=np.float32)
    if arr.shape != (int(n_wires),):
        raise ValueError(f"wire_lengths length {arr.shape} != n_wires {n_wires}")
    return arr


def load_plane_registry(path):
    """JSON -> ``{canonical_plane_id(label): {label, n_wires, n_ticks, pedestal, wire_lengths}}``."""
    with open(_resolve(path)) as f:
        d = json.load(f)
    nts = int(d['num_time_steps'])
    reg = {}
    for label, e in d['planes'].items():
        nw = int(e['n_wires'])
        reg[canonical_plane_id(label)] = {
            'label': label, 'n_wires': nw, 'n_ticks': nts,
            'pedestal': int(e['pedestal']),
            'wire_lengths': _wire_lengths(e['wire_lengths_m'], nw),
        }
    return reg


def dataset_geometry_kwargs(path):
    """JSON -> kwargs for ``JAXTPCDataset`` (num_time_steps + per-plane geometry),
    so the dataset can surface a fixed grid even when the files lack the attrs."""
    with open(_resolve(path)) as f:
        d = json.load(f)
    nwbp, pbp, wlbp = {}, {}, {}
    for label, e in d['planes'].items():
        nw = int(e['n_wires'])
        nwbp[label] = nw
        pbp[label] = int(e['pedestal'])
        wlbp[label] = _wire_lengths(e['wire_lengths_m'], nw)  # full array
    return dict(num_time_steps=int(d['num_time_steps']), n_wires_per_plane=nwbp,
                pedestal_per_plane=pbp, wire_lengths_per_plane=wlbp)


def pixel_hits_to_mm(hits, pixel_geometry):
    """Project a JAXTPC pixel hit cloud to nominal (x, y, z) in mm.

    Pass the raw dataset hits and the decoded `pixel_geometry` attribute
    of the matching label shard, indexed by volume. The hit plane ids
    index the cloud's plane names, not necessarily the volume numbers.

    All three readout indices denote bins. Use their centres, as in
    JAXTPC tools/apparent.py, subtracting the event reference tick once.
    This does not correct for interaction time or modify continuous truth
    positions. The original cloud is unchanged.
    """
    if hits['readout_type'] != 'pixel':
        raise ValueError("Expected pixel hits")
    coord = np.asarray(hits['coord'], dtype=np.float64)
    plane = np.asarray(hits['plane_id']).reshape(-1)
    names = hits['planes']
    if coord.shape != (len(plane), 3) or not np.isfinite(coord).all():
        raise ValueError("Expected finite (py, pz, tick) coordinates")
    if (not np.issubdtype(plane.dtype, np.integer)
            or np.any(plane < 0) or np.any(plane >= len(names))):
        raise ValueError("Invalid pixel plane index")

    xyz = np.empty_like(coord)
    for i, name in enumerate(names):
        volume = canonical_plane_id(name)
        if volume < 0 or not name.endswith('_Pixel'):
            raise ValueError(f"Invalid pixel plane name: {name}")
        g = pixel_geometry[volume]
        mask = plane == i
        py, pz, tick = coord[mask].T
        drift = (tick - g['reference_tick'] + 0.5) * g['mm_per_tick']
        xyz[mask, 0] = g['x_anode_mm'] - g['drift_direction'] * drift
        xyz[mask, 1] = g['y_min_mm'] + (py + 0.5) * g['pitch_mm']
        xyz[mask, 2] = g['z_min_mm'] + (pz + 0.5) * g['pitch_mm']
    return xyz
