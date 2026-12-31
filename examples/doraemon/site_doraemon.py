"""The doraemon production at S3DF (500,000 events per readout), read with pimm-data.

prod_doraemon_2026_f3_1M_v2: pysupera labels and GOOP light; its edep-sim and
JAXTPC files are inherited from prod_doraemon_2026_f3_1M and found through it.

Setup (once):
    pip install --user "git+https://github.com/OmarAlterkait/pimm-data" hdf5plugin
    (the files are blosc-compressed; h5py needs hdf5plugin. The S3DF develop image,
    /sdf/group/neutrino/images/develop.sif, does not ship it.)

Use (PYTHONPATH=<pimm-data>/examples/doraemon, or copy this file next to your code):
    from site_doraemon import dataset
    train = dataset('wire', modalities=('step',), labels=('pysupera',), split='train')
    val = dataset('pixel', modalities=('hits',), labels=('pysupera',), split='val')
    x = train.get_data(0)            # nested numpy dict: {'step': {...}, ...}

    # pixel image with a label on every cell: each cell takes its largest hit's group
    img = dataset('pixel', modalities=('sensor',), labels=('pysupera',),
                  sensor_group=True)

    # charge, labels and PMT waveforms of the same events (examples/doraemon/light.py)
    both = dataset('wire', modalities=('hits', 'light'), labels='all')

    # wire sensor as dense planes on the GPU, clean ('dense') and with the
    # detector noise and the ADC ('noisy'); batches from pimm_data.EventLoader
    noisy = dataset('wire', modalities=('sensor',), labels=None, noise=True)

Layout, labels, keypoints, examples and known issues: examples/doraemon/README.md and
docs/DORAEMON.md in the pimm-data repo.

A task (j000000-000004) is 5 edep-sim jobs, 1,000 events. Split is by task: the last
N_VAL complete tasks are val, the rest train; 'demo' is the first two train tasks
(indexing all 500 takes minutes, so the examples use it). Only tasks whose files are
all written are read. Override the location with DORAEMON_ROOT.
"""
import os

from pimm_data import JAXTPCDataset, campaign_tasks, sensor_tail
from pimm_data import load_plane_registry
from pimm_data.detector_transforms import DEFAULT_GEOM

ROOT = os.environ.get(
    'DORAEMON_ROOT',
    '/sdf/data/neutrino/omara/doraemon_campaigns/prod_doraemon_2026_f3_1M_v2/data')
N_VAL = 5                                  # tasks held out for val
N_DEMO = 2                                 # train tasks the examples read


def tasks(readout='wire'):
    """Task tokens (``j000000-000004``) whose every file is written."""
    return campaign_tasks(ROOT, readout)


def split_tasks(readout='wire', split='all'):
    t = tasks(readout)
    train = t[:-N_VAL]
    return {'train': train, 'val': t[-N_VAL:], 'all': t, 'demo': train[:N_DEMO]}[split]


SENSOR_KEYS = ('wire', 'time', 'value', 'plane_gid')


def dataset(readout='wire', modalities=('step',), labels='all', split='all',
            dense=False, noise=False, device='cuda', **kw):
    """JAXTPCDataset over this production. readout: 'wire' or 'pixel'. modalities:
    any of 'step', 'hits', 'sensor', 'light'. labels: 'all', a level ('pysupera', 'fragment',
    'particle', 'interaction'), keys, or None. kw goes to JAXTPCDataset (transform,
    keypoints, volume, sensor_group, hits_on_sensor_only, ...).

    dense / noise (wire sensor): batches (pimm_data.EventLoader) carry the sensor
    as dense planes on ``device``, ``batch['dense'] = {plane_gid: (B, W, T)}``.
    noise=True (or a dict of AddNoise arguments, e.g. dict(coh_ratio=0.35)) adds
    ``batch['noisy']``: the same planes with the detector noise and the 12-bit
    ADC; ``dense`` stays clean. The default transform is
    ``Collect(part='sensor', keys=SENSOR_KEYS)``. With other modalities, pass a
    ``transform`` ending in ``Collect(parts={'sensor': dict(keys=SENSOR_KEYS),
    ...})``: the planes are then ``sensor_dense`` / ``sensor_noisy``."""
    tasks = split_tasks(readout, split)
    if not (dense or noise):
        return JAXTPCDataset(ROOT, readout, tasks=tasks, modalities=tuple(modalities),
                             labels=labels, **kw)
    if readout != 'wire' or 'sensor' not in modalities:
        raise ValueError("dense / noise: the wire readout's 'sensor' modality")
    head = kw.pop('transform', None) or [
        dict(type='Collect', part='sensor', keys=SENSOR_KEYS)]
    modality = 'sensor' if 'parts' in head[-1] else None
    geom = load_plane_registry(DEFAULT_GEOM)
    ds = JAXTPCDataset(ROOT, readout, tasks=tasks, modalities=tuple(modalities),
                       labels=labels, transform=[*head, *sensor_tail(
                           noise, device=device, geom=geom, modality=modality)], **kw)
    for gid, e in ds.plane_geometry().items():        # the files' detector
        g = geom.get(gid, {})
        if (g.get('n_wires'), g.get('n_ticks')) != (e['n_wires'], e['n_ticks']) or \
                ('pedestal' in e and e['pedestal'] != g.get('pedestal')):
            raise ValueError(f"plane {gid}: the files' {e} is not {DEFAULT_GEOM}'s")
    return ds


if __name__ == '__main__':
    for ro in ('wire', 'pixel'):
        t = tasks(ro)
        print(f'{ro}: {len(t)} complete tasks under {ROOT}')
