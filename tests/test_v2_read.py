"""A derived dprod campaign (prod_doraemon_2026_f3_1M_v2): new label (pysupera)
and optical (GOOP) stages over the edep-sim / JAXTPC stages of the campaign it
inherits, which stay in that campaign's directory.

* GOOP writes ``event_NNN`` groups; dprod stamps them with ``/dprod/events``.
* The derived campaign's ``data/`` holds only its own stages; its frozen
  ``campaign.yaml`` names the inherited stages' ``external_dir``.
"""
import os
import shutil

import h5py
import numpy as np
import pytest

from pimm_data import (JAXTPCDataset, OpticalDataset, campaign_tasks,
                       production_files, stage_dirs)
from pimm_data._shard_meta import clear_cache, read_shard_meta
from pimm_data.testing import make_optical_sample, make_production_sample

RO = 'wire'


def _stamp(path, event_ids, job_id, drop=()):
    """dprod's identity stamp on a GOOP file: ``/dprod/events`` rows in
    event-group order (``order='file'``); events in ``drop`` are removed
    first, leaving gaps in the numbering as a skipped event does."""
    with h5py.File(path, 'a') as f:
        for i in drop:
            del f[f'event_{i:03d}']
        keep = [i for i in range(len(event_ids)) if i not in drop]
        g = f.require_group('dprod').create_group('events')
        g.attrs['order'] = 'file'
        g.create_dataset('event_id', data=np.asarray(event_ids)[keep])
        g.create_dataset('job_id', data=np.full(len(keep), job_id))
        g.create_dataset('job_event', data=np.asarray(keep))


def _optical_files(outdir, n_files=2, n_events=4, drop=()):
    make_optical_sample(outdir, dataset_name='optical_wire', n_events=n_events,
                        n_files=n_files)
    paths = sorted(os.path.join(outdir, 'sensor', p)
                   for p in os.listdir(os.path.join(outdir, 'sensor')))
    for job, p in enumerate(paths):
        _stamp(p, [5000 + job * n_events + e for e in range(n_events)], job,
               drop=drop if job == 0 else ())
    return paths


def test_stamped_goop_file_opens(tmp_path):
    clear_cache()
    paths = _optical_files(str(tmp_path), drop=(1,))
    meta = read_shard_meta(paths[0])
    assert meta['present_events'].tolist() == [0, 2, 3]
    assert meta['key_fmt'] == 'event_{:03d}'
    ds = OpticalDataset(files=paths)
    assert len(ds) == 3 + 4
    ids = [ds.sensor_reader.event_id_of(ds.data_list[i]) for i in range(len(ds))]
    assert ids == [5000, 5002, 5003, 5004, 5005, 5006, 5007]
    for i in range(len(ds)):          # every event reads
        s = ds.get_data(i)['sensor']
        assert s['adc'].shape[0] == int(s['length'].sum())


def test_stamped_rows_must_match_groups(tmp_path):
    clear_cache()
    paths = _optical_files(str(tmp_path), n_files=1)
    with h5py.File(paths[0], 'a') as f:
        del f['event_002']            # a group gone, its row kept
    with pytest.raises(ValueError, match='event_\\* groups'):
        read_shard_meta(paths[0])


def _derived(tmp_path):
    """A source campaign (stages 1-3) and a derived one holding new labels
    (a copy, marked) and GOOP files, with a dprod-style campaign.yaml."""
    src = make_production_sample(str(tmp_path / 'src'), RO, n_events=4,
                                 n_tasks=2, merge=2)
    der = tmp_path / 'der'
    shutil.copytree(os.path.join(src, f'supera_{RO}'),
                    der / 'data' / f'supera_{RO}')
    for root, _, fs in os.walk(der / 'data'):
        for name in fs:
            with h5py.File(os.path.join(root, name), 'a') as f:
                f.attrs['derived'] = 1
    src_dir = os.path.dirname(src)
    (der / 'campaign.yaml').write_text(
        "campaign: der\ninherit:\n  campaign: src\n  stages: [jaxtpc_wire]\n"
        "stages:\n"
        f"  edepsim:\n    external: src\n    external_dir: {src_dir}\n"
        f"  jaxtpc_wire:\n    external: src\n    external_dir: {src_dir}\n"
        "  supera_wire:\n    parent: jaxtpc_wire\n"
        "  goop_wire:\n    parent: jaxtpc_wire\n")
    return src, str(der / 'data')


def test_derived_campaign_reads_its_own_labels(tmp_path):
    clear_cache()
    src, der = _derived(tmp_path)
    sd = stage_dirs(der)
    assert sd['edepsim'] == sd[f'jaxtpc_{RO}'] == os.path.join(
        os.path.dirname(src), 'data')
    assert sd[f'supera_{RO}'] == der
    pf = production_files(der, RO)
    assert pf['label'] and all(p.startswith(der) for p in pf['label'])
    assert all(p.startswith(src) for m in ('step', 'sensor', 'hits',
                                           'step_deposit') for p in pf[m])
    assert campaign_tasks(der, RO) == campaign_tasks(src, RO)
    ds = JAXTPCDataset(der, RO, modalities=('step', 'hits'), labels='all')
    ref = JAXTPCDataset(src, RO, modalities=('step', 'hits'), labels='all')
    assert len(ds) == len(ref) > 0
    assert all(f.startswith(der) for f in ds.label_reader.h5_files)
    for i in range(len(ds)):
        a, b = ds.get_data(i), ref.get_data(i)
        for k in ('segment_motif', 'instance_particle'):
            np.testing.assert_array_equal(a['step'][k], b['step'][k])
    # a list of data dirs: the first that has a stage wins
    pf2 = production_files([der, src], RO)
    assert pf2['label'] == pf['label'] and pf2['step'] == pf['step']


def test_derived_campaign_optical_files(tmp_path):
    clear_cache()
    src, der = _derived(tmp_path)
    tasks = campaign_tasks(der, RO)
    assert campaign_tasks(der, RO, optical=True) == []
    t = tasks[0]
    d = os.path.join(der, f'goop_{RO}', 'j000000', f'goop_{RO}_{t}')
    paths = _optical_files(os.path.join(d, 'tmp'))
    os.makedirs(os.path.join(d, 'sensor_optical'))
    for p in paths:
        shutil.move(p, os.path.join(d, 'sensor_optical', os.path.basename(p)))
    pf = production_files(der, RO)
    assert len(pf['optical']) == 2
    assert campaign_tasks(der, RO, optical=True) == [t]
    assert len(OpticalDataset(files=pf['optical'])) == 8
