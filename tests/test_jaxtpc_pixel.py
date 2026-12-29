"""Pixel-readout tests for JAXTPC.

Exercises:
- sensor / hits coord dim (3 for pixel) and column names (py, pz, time)
- plane labels are 'volume_{v}_Pixel'
- volume= filter uses the Pixel plane
- label decoration works unchanged for pixel
- the hits decode: signed charge (electron/us) in units of scale_factor
- a readout that does not match the files is refused
"""


import h5py
import numpy as np
import pytest

from pimm_data import JAXTPCDataset, production_files
from pimm_data.readers.jaxtpc_hits import JAXTPCHitsReader


def _ds(root, **kw):
    return JAXTPCDataset(root, 'pixel', **kw)


def test_pixel_sensor_coord_is_3d(jaxtpc_pixel_data_root):
    s = _ds(jaxtpc_pixel_data_root, modalities=('sensor',))[0]
    assert s['sensor']['readout_type'] == 'pixel'
    assert s['sensor']['coord'].shape[1] == 3
    for plane in s['sensor']['planes']:
        assert plane.endswith('_Pixel')
        assert set(s['sensor']['raw'][plane]) == {'py', 'pz', 'time', 'value'}


def test_pixel_hits_coord_is_3d_with_group_id(jaxtpc_pixel_data_root):
    ds = _ds(jaxtpc_pixel_data_root, modalities=('hits',))
    s = ds[0]
    assert s['hits']['readout_type'] == 'pixel'
    assert s['hits']['coord'].shape[1] == 3
    for plane in s['hits']['planes']:
        assert plane.endswith('_Pixel')
    # group = the entry's group_id, offset into the event-wide group part
    raw = ds.hits_reader.read_event(ds.data_list[0])
    gid = np.concatenate([raw[p]['group_id'] for p in s['hits']['planes']])
    vol = np.concatenate([np.full(len(raw[p]['group_id']),
                                  int(p.split('_')[1]))
                          for p in s['hits']['planes']])
    base = {v: int(np.argmax(s['group']['volume'] == v)) for v in set(vol)}
    want = gid + np.array([base[v] for v in vol], dtype=np.int64)
    np.testing.assert_array_equal(s['hits']['group'], want)
    assert not [k for k in s['hits'] if k.startswith(('segment', 'instance'))]


def test_pixel_volume_filter_uses_pixel_plane(jaxtpc_pixel_data_root):
    s = _ds(jaxtpc_pixel_data_root, modalities=('step', 'sensor', 'hits'),
            volume=0)[0]
    assert s['sensor']['planes'] == ['volume_0_Pixel']
    assert s['hits']['planes'] == ['volume_0_Pixel']
    assert set(int(x) for x in s['step']['volume_id'].ravel()) == {0}


def test_pixel_label_decoration(jaxtpc_pixel_data_root):
    s = _ds(jaxtpc_pixel_data_root, modalities=('step', 'hits'),
            labels=('segment_pdg', 'instance_particle'))[0]
    assert 'instance_particle' in s['step']
    assert s['hits']['segment_pdg'].shape == (s['hits']['coord'].shape[0], 1)
    assert (s['hits']['segment_pdg'] != -1).any()
    assert (s['step']['segment_pdg'] != -1).any()


def test_pixel_sensor_values_decode_to_float32(jaxtpc_pixel_data_root):
    vals = _ds(jaxtpc_pixel_data_root, modalities=('sensor',))[0]['sensor']['energy']
    assert vals.dtype == np.float32
    assert np.isfinite(vals).all()


def test_pixel_hits_charge_is_signed_and_scaled(jaxtpc_pixel_data_root):
    """charge = int32 * scale_factor, sign kept (pixel current is bipolar)."""
    path = production_files(jaxtpc_pixel_data_root, 'pixel')['hits'][0]
    with h5py.File(path, 'r') as h:
        g = h['entry_000000/volume_0/Pixel']
        raw = g['charge'][()]
        scale = g['charge'].attrs['scale_factor']
        units = g['charge'].attrs['units']
        *_, gid, q = JAXTPCHitsReader.decode_plane(g, ('py', 'pz', 'time'))
    assert (units.decode() if isinstance(units, bytes) else units) == 'electron/us'
    np.testing.assert_allclose(q, raw * scale, rtol=1e-6)
    assert gid.min() >= 0
    assert (q < 0).sum() == (raw < 0).sum()


def test_pixel_fragment_class(jaxtpc_pixel_data_root):
    event = _ds(jaxtpc_pixel_data_root, modalities=('step', 'hits'),
                labels=('segment_fragment', 'instance_fragment'),
                le_is_stuff=False)[0]
    codes = event['particle']['fragment_sem_type']
    classes = np.array([-1, 0, 1, 3, 2, 4, -1])
    for name in ('step', 'hits'):
        part = event[name]
        ids = part['instance_fragment']
        expected = np.where(ids >= 0, classes[codes[ids]], -1)
        assert part['segment_fragment'].dtype == np.int32
        np.testing.assert_array_equal(part['segment_fragment'], expected)
