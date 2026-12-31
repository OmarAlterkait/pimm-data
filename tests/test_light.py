"""Light with charge (``modalities=(..., 'light')``) and pixel nominal points."""
import glob
import os

import h5py
import numpy as np
import pytest
import torch

from pimm_data import JAXTPCDataset, OpticalDataset, collate_fn, production_files, split_event
from pimm_data._shard_meta import clear_cache
from pimm_data.testing import UNLABELLED_INTERACTION, make_production_sample

LIGHT = dict(keys=('pmt_id', 't0_ns', 'length', 'pe', 'instance', 'adc',
                   'instance_interaction'),
             offset_keys_dict=dict(offset='pmt_id', wave_offset='adc'))


@pytest.fixture(params=['wire', 'pixel'])
def campaign(request, tmp_path):
    clear_cache()
    return make_production_sample(str(tmp_path), request.param, n_events=4,
                                  merge=2, light=True), request.param


def test_light_is_the_same_event(campaign):
    root, ro = campaign
    ds = JAXTPCDataset(root, ro, modalities=('hits', 'light'), labels='all')
    alone = OpticalDataset(files=production_files(root, ro)['optical'])
    by_id = {alone.event_identity(i): i for i in range(len(alone))}
    assert len(ds) == len(alone) == 8
    for i in range(len(ds)):
        d = ds.get_data(i)
        ref = alone.get_data(by_id[ds.event_identity(i)])['sensor']
        for k in ('pmt_id', 't0_ns', 'length', 'pe', 'instance', 'adc'):
            np.testing.assert_array_equal(d['light'][k], ref[k])
        row = d['light']['instance_interaction'].ravel()
        vid = d['interaction']['vertex_id']
        lab = d['light']['instance'] != UNLABELLED_INTERACTION
        assert lab.any() and not lab.all()
        np.testing.assert_array_equal(vid[row[lab]], d['light']['instance'][lab])
        assert (row[~lab] == -1).all()


def test_light_batches_beside_the_sensor(campaign):
    root, ro = campaign
    ds = JAXTPCDataset(root, ro, modalities=('hits', 'sensor', 'light'), labels='all',
                       transform=[dict(type='Collect', parts={
                           'hits': dict(keys=('coord', 'instance_interaction')),
                           'sensor': dict(keys=('coord',)), 'light': LIGHT})])
    samples = [ds[i] for i in range(3)]
    b = collate_fn(samples)
    assert b['light_offset'].tolist() == np.cumsum(
        [len(s['light_pmt_id']) for s in samples]).tolist()
    assert b['light_wave_offset'].tolist() == np.cumsum(
        [len(s['light_adc']) for s in samples]).tolist()
    assert b['sensor_offset'].tolist() == np.cumsum(
        [len(s['sensor_coord']) for s in samples]).tolist()
    one = split_event(b, 1)
    torch.testing.assert_close(one['light_adc'], samples[1]['light_adc'])
    # one id space: hits and light of an interaction still share an id
    for i, s in enumerate(samples):
        e = split_event(b, i)
        pairs = {}
        for part in ('hits', 'light'):
            for raw, new in zip(s[f'{part}_instance_interaction'].ravel().tolist(),
                                e[f'{part}_instance_interaction'].ravel().tolist()):
                assert pairs.setdefault(raw, new) == new


def test_an_event_without_light(campaign):
    root, ro = campaign
    os.remove(sorted(glob.glob(f'{root}/goop_{ro}/*/*/*/*.h5'))[0])
    kw = dict(modalities=('hits', 'light'))
    with pytest.raises(ValueError, match='2 of 8 events have no light'):
        JAXTPCDataset(root, ro, **kw)
    ds = JAXTPCDataset(root, ro, allow_partial=True, **kw)
    assert len(ds) == 6
    assert all(len(ds.get_data(i)['light']['adc']) for i in range(6))


def test_light_needs_charge(campaign):
    root, ro = campaign
    with pytest.raises(ValueError, match='OpticalDataset'):
        JAXTPCDataset(root, ro, modalities=('light',))
    ds = JAXTPCDataset(root, ro, modalities=('sensor', 'light'),
                       labels=('instance_interaction',))
    assert 'instance_interaction' in ds.get_data(0)['light']
    with pytest.raises(ValueError, match="light with 'instance_interaction'"):
        JAXTPCDataset(root, ro, modalities=('sensor', 'light'), labels='pysupera')


def test_the_recorded_pixel_shift_is_taken_off(tmp_path):
    clear_cache()
    roots = [make_production_sample(str(tmp_path / n), 'pixel', x_offset_mm=x)
             for n, x in (('plain', 0.0), ('shifted', 0.459))]
    stored = []
    for r in roots:
        with h5py.File(production_files(r, 'pixel')['label'][0]) as f:
            stored.append(f['entry_000000/interactions/vertex_nominal'][:, 0])
    np.testing.assert_allclose(np.abs(stored[1] - stored[0]), 0.459, atol=1e-3)
    a, b = (JAXTPCDataset(r, 'pixel', modalities=('hits',), labels='all',
                          keypoints=('all', 'fragment')) for r in roots)
    n = 0
    for i in range(len(a)):
        x, y = a.get_data(i), b.get_data(i)
        np.testing.assert_allclose(x['keypoint']['nominal'], y['keypoint']['nominal'],
                                   atol=1e-3)
        np.testing.assert_array_equal(x['keypoint']['coord'], y['keypoint']['coord'])
        for t, c in (('particle', 'first_pos_nominal'), ('interaction', 'vertex_nominal')):
            np.testing.assert_allclose(x[t][c], y[t][c], atol=1e-3)
        n += int(x['keypoint']['valid'].sum())
    assert n


def test_files_and_data_root_are_exclusive(campaign):
    root, ro = campaign
    with pytest.raises(ValueError, match='one of them'):
        OpticalDataset(data_root=root, files=production_files(root, ro)['optical'])
