"""A doraemon production (format 4) at S3DF, read with pimm-data.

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

Layout, labels, keypoints, examples and known issues: examples/doraemon/README.md and
docs/DORAEMON.md in the pimm-data repo.

A task (j000000-000004) is 5 edep-sim jobs, 1,000 events. Split is by task: the last
N_VAL complete tasks are val, the rest train. The campaign may still be growing;
only tasks whose files are all written are read. DORAEMON_ROOT names the campaign's
data/ directory; it must be a format-4 production (a format-3 one is refused; JAXTPC's
production/migrate_f3.py rewrites it).
"""
import os

from pimm_data import JAXTPCDataset, campaign_tasks

ROOT = os.environ.get('DORAEMON_ROOT')
if not ROOT:
    raise SystemExit('set DORAEMON_ROOT to a format-4 doraemon campaign data/ directory')
N_VAL = 5                                  # tasks held out for val


def tasks(readout='wire'):
    """Task tokens (``j000000-000004``) whose every file is written."""
    return campaign_tasks(ROOT, readout)


def split_tasks(readout='wire', split='all'):
    t = tasks(readout)
    return {'train': t[:-N_VAL], 'val': t[-N_VAL:], 'all': t}[split]


def dataset(readout='wire', modalities=('step',), labels='all', split='all', **kw):
    """JAXTPCDataset over this production. readout: 'wire' or 'pixel'. modalities:
    any of 'step', 'hits', 'sensor'. labels: 'all', a level ('pysupera', 'fragment',
    'particle', 'interaction'), keys, or None. kw goes to JAXTPCDataset (transform,
    keypoints, volume, sensor_group, hits_on_sensor_only, ...)."""
    return JAXTPCDataset(ROOT, readout, tasks=split_tasks(readout, split),
                         modalities=tuple(modalities), labels=labels, **kw)


if __name__ == '__main__':
    for ro in ('wire', 'pixel'):
        t = tasks(ro)
        print(f'{ro}: {len(t)} complete tasks under {ROOT}')
