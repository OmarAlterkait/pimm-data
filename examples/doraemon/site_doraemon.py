"""The doraemon production at S3DF: one place for the hard-coded location.

    from site_doraemon import dataset, tasks
    ds = dataset('wire', modalities=('step',), labels=('pysupera',), split='train')

ROOT is a dprod campaign's data/ directory (edep-sim step, JAXTPC
sensor / hits / step_deposit, pysupera label; see docs/DORAEMON.md). A task is one
JAXTPC / pysupera job over 5 edep-sim jobs (1,000 events). Split by task: the last N_VAL
complete tasks are val, the rest train. Override the location with DORAEMON_ROOT.
"""
import os

from pimm_data import JAXTPCDataset, campaign_tasks

ROOT = os.environ.get(
    'DORAEMON_ROOT',
    '/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data')
N_VAL = 5                                  # tasks held out for val


def tasks(readout='wire'):
    """Task tokens (``j000000-000004``) whose every file is written."""
    return campaign_tasks(ROOT, readout)


def split_tasks(readout='wire', split='all'):
    t = tasks(readout)
    return {'train': t[:-N_VAL], 'val': t[-N_VAL:], 'all': t}[split]


def dataset(readout='wire', modalities=('step',), labels='all', split='all', **kw):
    """JAXTPCDataset over this production. labels: 'all' (the five per-point labels), a
    level ('pysupera', 'fragment', 'particle', 'interaction'), keys, or None."""
    return JAXTPCDataset(ROOT, readout, tasks=split_tasks(readout, split),
                         modalities=tuple(modalities), labels=labels, **kw)
