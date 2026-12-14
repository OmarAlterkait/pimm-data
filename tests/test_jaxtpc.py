"""Tests for JAXTPCDataset core loading logic (no transforms).

These complement ``test_jaxtpc_task_matrix.py``: where the matrix tests
cover every modality combination structurally (see README §Modality
combinations), these test orthogonal concerns — volume filtering,
labels variants, DataLoader fork-safety, and name/split metadata.
"""

import numpy as np
import pytest

from pimm_data import JAXTPCDataset


def make_ds(jaxtpc_data_root, **kwargs):
    return JAXTPCDataset(jaxtpc_data_root, 'wire', **kwargs)


def test_volume_filter(jaxtpc_data_root):
    """volume=0 — only volume 0 data (fewer points than all volumes)."""
    ds_all = make_ds(jaxtpc_data_root, modalities=('sensor',))
    ds_v0 = make_ds(jaxtpc_data_root, modalities=('sensor',), volume=0)
    d_all = ds_all.get_data(0)
    d_v0 = ds_v0.get_data(0)
    assert d_v0['sensor']['coord'].shape[0] < d_all['sensor']['coord'].shape[0]


@pytest.mark.parametrize('label', ['segment_motif', 'segment_pid',
                                   'segment_pdg', 'instance_particle'])
def test_different_labels(jaxtpc_data_root, label):
    ds = make_ds(jaxtpc_data_root, modalities=('step',), labels=label)
    d = ds.get_data(0)
    assert len(np.unique(d['step'][label])) > 1


def test_len_and_getitem(jaxtpc_data_root):
    ds = make_ds(jaxtpc_data_root, modalities=('step',))
    assert len(ds) > 0
    sample = ds[0]
    assert isinstance(sample, dict)
    assert isinstance(sample['step']['coord'], np.ndarray)


def test_name_and_split(jaxtpc_data_root):
    ds = make_ds(jaxtpc_data_root, modalities=('step',))
    d = ds.get_data(0)
    assert 'name' in d
    assert 'split' in d


def test_dataloader_workers(jaxtpc_data_root):
    """Dataset is fork-safe via lazy h5py_worker_init()."""
    import torch
    ds = make_ds(jaxtpc_data_root, modalities=('step',),
                 labels='segment_pdg')
    if len(ds) < 2:
        pytest.skip("Need at least 2 events")
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=2,
        collate_fn=lambda batch: batch)
    seen = 0
    for batch in loader:
        assert isinstance(batch[0], dict)
        assert 'step' in batch[0]
        seen += 1
        if seen >= 2:
            break
    assert seen >= 1


def test_physics_fields_present(jaxtpc_data_root):
    ds = make_ds(jaxtpc_data_root, modalities=('step',), include_physics=True)
    d = ds.get_data(0)
    for key in ('dx', 'theta', 'phi', 't0_us', 'charge', 'photons'):
        assert d['step'][key].shape == (len(d['step']['coord']), 1)
    # truth is not a physics input: no track id or momentum without step_truth
    assert 'track_id' not in d['step'] and 'p' not in d['step']
    d = make_ds(jaxtpc_data_root, modalities=('step',),
                include_physics=False).get_data(0)
    assert 'dx' not in d['step'] and 'charge' not in d['step']


def test_step_truth(jaxtpc_data_root):
    d = make_ds(jaxtpc_data_root, modalities=('step',), step_truth=True).get_data(0)
    n = len(d['step']['coord'])
    assert d['step']['track_id'].shape == (n, 1) and d['step']['p'].shape == (n, 1)
    assert d['step']['_roles']['track_id'] == ('label', 'track')
    with pytest.raises(ValueError, match='step_truth'):
        make_ds(jaxtpc_data_root, modalities=('hits',), step_truth=True)


def test_empty_modalities_raises(jaxtpc_data_root):
    with pytest.raises(ValueError, match='empty'):
        make_ds(jaxtpc_data_root, modalities=())


def test_unknown_modality_raises(jaxtpc_data_root):
    with pytest.raises(ValueError, match='Unknown'):
        make_ds(jaxtpc_data_root, modalities=('step', 'mystery'))


def test_volume_filter_prunes_groups(jaxtpc_data_root):
    """F13: under a volume= filter, the group part holds only that volume's
    groups — not the other volume's (whose points are never loaded)."""
    for mods in (('hits',), ('step',), ('step', 'hits')):
        kw = dict(modalities=mods, labels='segment_motif')
        g_all = make_ds(jaxtpc_data_root, **kw).get_data(0)['group']['volume']
        d0 = make_ds(jaxtpc_data_root, volume=0, **kw).get_data(0)
        assert set(np.unique(g_all)) == {0, 1}
        assert set(np.unique(d0['group']['volume'])) == {0}
        for on in mods:
            g = d0[on]['group']
            assert g.max() < len(d0['group']['volume'])
        if 'step' in mods:
            assert (d0['step']['volume_id'] == 0).all()
