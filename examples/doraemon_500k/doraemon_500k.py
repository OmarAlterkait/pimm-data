"""The 500k doraemon campaign (prod_doraemon_2026_f3_1M_v2) at S3DF, with a fixed split.

    from doraemon_500k import dataset
    train = dataset('wire', split='train', modalities=('step',), labels='pysupera')
    x = train.get_data(0)            # nested numpy dict: {'step': {...}, ...}

Split by task (a task is 1,000 events), the same for wire, pixel and light:

    train  tasks   0-449   450,000 events
    val    tasks 450-474    25,000 events
    test   tasks 475-499    25,000 events
    demo   tasks   0-1       2,000 events (train), to try things: loads in seconds

See README.md in this folder.
"""
import sys

from pimm_data import JAXTPCDataset

ROOT = '/sdf/data/neutrino/omara/doraemon_campaigns/prod_doraemon_2026_f3_1M_v2/data'
_SPLITS = {'train': range(450), 'val': range(450, 475), 'test': range(475, 500),
           'demo': range(2)}


def tasks(split):
    """Task tokens of a split: ``'j000000-000004'`` holds edep-sim jobs 0-4."""
    return [f'j{5 * t:06d}-{5 * t + 4:06d}' for t in _SPLITS[split]]


def dataset(readout='wire', split='demo', **kw):
    """:class:`pimm_data.JAXTPCDataset` over a split. readout: 'wire' or 'pixel'. kw
    goes to it: modalities (any of 'step', 'hits', 'sensor', 'light'), labels,
    keypoints, transform, ..."""
    return JAXTPCDataset(ROOT, readout, tasks=tasks(split), **kw)


if __name__ == '__main__':
    ro = sys.argv[1] if len(sys.argv) > 1 else 'wire'
    ds = dataset(ro, modalities=('step', 'hits', 'sensor'), labels='all', keypoints='all')
    print(f'{len(ds)} events ({ro}, demo split); event 0:')
    for part, sub in ds.get_data(0).items():
        if part in ('step', 'hits', 'sensor'):
            print(f'[{part}] {len(sub["coord"])} rows:',
                  ', '.join(k for k, v in sub.items() if hasattr(v, 'shape')))
