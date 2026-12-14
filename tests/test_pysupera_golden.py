"""pysupera is the reference: every per-point label JAXTPCDataset builds equals
pysupera's own answer, computed here from the pysupera label file alone.

Real data only (format 4). Point it at a campaign data/ directory and a task:

    PYSUPERA_GOLDEN_ROOT=<campaign>/data PYSUPERA_GOLDEN_TASK=j000000-000004 \\
    [PYSUPERA_GOLDEN_READOUT=wire] [PYSUPERA_GOLDEN_EVENTS=0,1,2] \\
        pytest tests/test_pysupera_golden.py

pysupera's own target (its ``torchdata.build_event``) gives a point the
instance that holds it, that instance's interaction, and the instance's
semantic type, except the points of the instance's LE fragments, which are
kLEScatter. In a label file (layout 'label') a point reaches that through its
group: ``volume_V/fragment_id`` (the group's fragment row, -1: none) and
``volume_V/is_le`` (the group's fragment is a low-energy scatter); the fragment
row's ``frag_inst_id`` is its instance, whose ``inst_sem_type`` and
``interaction_id`` are the instance's. Deposits reach their group through
step_deposit, hits through corr. The expected labels are built from those
arrays only, never through pimm-data's own resolution.
"""

import glob
import os

import h5py
import numpy as np
import pytest

ROOT = os.environ.get('PYSUPERA_GOLDEN_ROOT')
TASK = os.environ.get('PYSUPERA_GOLDEN_TASK')
RO = os.environ.get('PYSUPERA_GOLDEN_READOUT', 'wire')
EVENTS = [int(x) for x in os.environ.get('PYSUPERA_GOLDEN_EVENTS', '0,1,2').split(',')]
pytestmark = pytest.mark.skipif(
    not (ROOT and TASK), reason='set PYSUPERA_GOLDEN_ROOT and PYSUPERA_GOLDEN_TASK')

#: pysupera SemanticType value -> motif (shower 0, track 1, michel 2, delta 3, le 4)
MOTIF_OF_SEM = {1: 0, 2: 1, 3: 3, 4: 2, 5: 4}
LE_SEM, LE_MOTIF, LE_PID = 5, 4, 5
PID_OF_PDG = {22: 0, 11: 1, 13: 2, 211: 3, 2212: 4}
KEYS = ('segment_motif', 'segment_pid', 'instance_fragment', 'instance_particle',
        'instance_interaction')


def _expected(label, n_groups, le_is_stuff):
    """Per event-wide group row (volumes in order): pysupera's labels."""
    P = {c: label['particles'][c][()] for c in label['particles']}
    out = {k: [] for k in KEYS}
    for v in sorted(int(k.split('_')[1]) for k in label if k.startswith('volume_')):
        f = label[f'volume_{v}/fragment_id'][()].astype(np.int64)
        le = label[f'volume_{v}/is_le'][()].astype(bool)
        assert len(f) == n_groups[v]
        own = f >= 0
        inst = np.where(own, P['frag_inst_id'][np.maximum(f, 0)], -1)
        isem = np.where(own, P['inst_sem_type'][np.maximum(inst, 0)], -1)
        motif = np.array([MOTIF_OF_SEM.get(int(s), -1) for s in isem])
        motif[own & le] = LE_MOTIF
        pdg = np.abs(np.where(own, P['pdg'][np.maximum(inst, 0)], 0))
        pid = np.array([PID_OF_PDG.get(int(p), -1) for p in pdg])
        pid[own & (le | (isem == LE_SEM))] = LE_PID
        stuff = own & le if le_is_stuff else np.zeros_like(own)
        out['segment_motif'].append(np.where(own, motif, -1))
        out['segment_pid'].append(np.where(own, pid, -1))
        out['instance_fragment'].append(np.where(own & ~stuff, f, -1))
        out['instance_particle'].append(np.where(own & ~stuff, inst, -1))
        out['instance_interaction'].append(
            np.where(own, P['interaction_id'][np.maximum(inst, 0)], -1))
    return {k: np.concatenate(v) if v else np.zeros(0, int) for k, v in out.items()}


@pytest.fixture(scope='module')
def files():
    import hdf5plugin  # noqa: F401
    one = lambda p: glob.glob(p)[0]
    # the dataset's readers open these files SWMR; one process must open them alike
    op = lambda p: h5py.File(one(p), 'r', libver='latest', swmr=True)
    t = f'{ROOT}/jaxtpc_{RO}/*/jaxtpc_{RO}_{TASK}'
    return dict(label=op(f'{ROOT}/supera_{RO}/*/supera_{RO}_{TASK}/*.h5'),
                sd=op(f'{t}/step_deposit/*.h5'), corr=op(f'{t}/corr/*.h5'),
                hits=op(f'{t}/hits/*.h5'))


@pytest.mark.parametrize('le_is_stuff', [True, False])
def test_labels_are_pysuperas(files, le_is_stuff):
    from pimm_data import JAXTPCDataset
    ds = JAXTPCDataset(ROOT, RO, tasks=TASK, modalities=('step', 'hits'),
                       labels='all', le_is_stuff=le_is_stuff, in_window_only=False)
    checked = 0
    for i in EVENTS:
        d = ds.get_data(i)
        fi, num = ds.step_deposit_reader.locate(ds.data_list[i])
        key = f'entry_{num:06d}'
        sd, corr, hits = files['sd'][key], files['corr'][key], files['hits'][key]
        a = sd.attrs
        lab = next(files['label'][k] for k in files['label'] if k.startswith('entry_')
                   and int(files['label'][k].attrs['job_id']) == int(a['job_id'])
                   and int(files['label'][k].attrs['job_event']) == int(a['job_event']))
        vols = sorted(int(k.split('_')[1]) for k in sd if k.startswith('volume_'))
        n_groups = {v: int(sd[f'volume_{v}'].attrs['n_groups']) for v in vols}
        base = np.cumsum([0] + [n_groups[v] for v in vols])
        want = _expected(lab, n_groups, le_is_stuff)
        # steps: the group of each step-file row, from step_deposit
        n = len(d['step']['coord'])
        g = np.full(n, -1)
        for j, v in enumerate(vols):
            rows = np.cumsum(sd[f'volume_{v}/step_index'][()].astype(np.int64))
            g[rows] = sd[f'volume_{v}/group'][()].astype(np.int64) - 1 + base[j]
        # hits: block -> corr group, in the dataset's plane order
        hg = []
        for p in d['hits']['planes']:
            v, pk = int(p.split('_')[1]), p.split('_', 2)[2]
            sizes = hits[f'volume_{v}/{pk}/group_sizes'][()].astype(np.int64)
            m = corr[f'volume_{v}/{pk}/group'][()].astype(np.int64) - 1
            hg.append(np.repeat(m, sizes) + base[vols.index(v)])
        hg = np.concatenate(hg) if hg else np.zeros(0, int)
        for part, grp in (('step', g), ('hits', hg)):
            for k in KEYS:
                exp = np.where(grp >= 0, want[k][np.maximum(grp, 0)], -1)
                np.testing.assert_array_equal(d[part][k][:, 0], exp, err_msg=f'{part} {k}')
            checked += len(grp)
    assert checked > 0
