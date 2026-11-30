"""MultiModalEventDataset: source mixture + deterministic hash holdout.

Wraps JAXTPCDataset per source (each source a doraemon campaign's data root).
The headline property: the holdout is keyed on the event's identity, so it is
reproducible and invariant to how events are sharded — the fix for the
positional-permutation flaw (SR5/D26).
"""
import pytest

from pimm_data.testing import make_production_sample, make_lucid_sample
from pimm_data.multimodal import MultiModalEventDataset

_SRC = dict(type='JAXTPCDataset', readout='wire', modalities=('step',))


def _campaign(path, n_events, n_tasks=1, **kw):
    """A synthetic campaign data root: n_tasks tasks of n_events events."""
    return make_production_sample(str(path), 'wire', n_events=n_events,
                                  n_tasks=n_tasks, **kw)


def _two_sources(tmp_path, n_events=12):
    a = _campaign(tmp_path / 'cfgA', n_events)
    b = _campaign(tmp_path / 'cfgB', n_events, seed=1)
    return [dict(root=a, label=0, config_id=0),
            dict(root=b, label=1, config_id=1)]


def _identity_set(ds):
    return {ds.event_identity(i) for i in range(len(ds))}


# ---------------------------------------------------------------------------
# Mixture + labels
# ---------------------------------------------------------------------------

def test_single_source_no_holdout(tmp_path):
    root = _campaign(tmp_path, 8)
    ds = MultiModalEventDataset(_SRC, [dict(root=root, label=3, config_id=7)])
    assert len(ds) == 8
    sample = ds.get_data(0)
    assert 'step' in sample
    assert sample['event_label'].tolist() == [3]
    assert sample['config_id'].tolist() == [7]
    # per-point broadcast into the stream
    n = sample['step']['coord'].shape[0]
    assert sample['step']['event_label'].shape == (n, 1)
    assert (sample['step']['event_label'] == 3).all()


def test_mixture_spans_sources_with_distinct_labels(tmp_path):
    ds = MultiModalEventDataset(_SRC, _two_sources(tmp_path, n_events=10))
    assert len(ds) == 20
    labels = {int(ds.get_data(i)['event_label'][0]) for i in range(len(ds))}
    assert labels == {0, 1}


def test_balanced_mixture_replicates_smaller_source(tmp_path):
    a = _campaign(tmp_path / 'a', 10)
    b = _campaign(tmp_path / 'b', 2)
    ds = MultiModalEventDataset(
        _SRC, [dict(root=a, label=0, config_id=0),
               dict(root=b, label=1, config_id=1)],
        mixture={'weights': 'balanced'})
    counts = {0: 0, 1: 0}
    for i in range(len(ds)):
        counts[int(ds.get_data(i)['event_label'][0])] += 1
    # small source (2) replicated ~5x to ~match the large (10).
    assert counts[1] >= 8


# ---------------------------------------------------------------------------
# Holdout: determinism, 3-way partition, shard-invariance
# ---------------------------------------------------------------------------

def test_holdout_three_way_partitions_all(tmp_path):
    srcs = _two_sources(tmp_path, n_events=20)
    ho = dict(seed=0, fractions=(0.6, 0.2, 0.2))
    kw = dict(holdout=ho)
    tr = MultiModalEventDataset(_SRC, srcs, split='train', **kw)
    va = MultiModalEventDataset(_SRC, srcs, split='val', **kw)
    te = MultiModalEventDataset(_SRC, srcs, split='test', **kw)
    al = MultiModalEventDataset(_SRC, srcs, split='all', **kw)
    s_tr, s_va, s_te, s_al = map(_identity_set, (tr, va, te, al))
    # disjoint
    assert s_tr & s_va == set()
    assert s_tr & s_te == set()
    assert s_va & s_te == set()
    # union == all
    assert s_tr | s_va | s_te == s_al
    assert len(s_al) == 40


def test_holdout_deterministic(tmp_path):
    srcs = _two_sources(tmp_path, n_events=15)
    ho = dict(seed=42, fractions=(0.7, 0.15, 0.15))
    a = MultiModalEventDataset(_SRC, srcs, split='val', holdout=ho)
    b = MultiModalEventDataset(_SRC, srcs, split='val', holdout=ho)
    assert a.data_list == b.data_list


def test_holdout_invariant_to_shard_add_remove(tmp_path):
    """Removing a shard does NOT change the split of the surviving events.

    Events in the kept tasks hash identically whether or not other tasks are
    present. (A positional permutation would NOT have this property — the
    real-data failure mode this fixes.)
    """
    # 3-task campaign vs the same first 2 tasks (same seed → identical tasks
    # 0, 1)
    a = _campaign(tmp_path / 'a', 6, n_tasks=3)
    b = _campaign(tmp_path / 'b', 6, n_tasks=2)
    ho = dict(seed=1, fractions=(0.6, 0.2, 0.2))
    da = MultiModalEventDataset(
        _SRC, [dict(root=a, label=0, config_id=0)], split='train', holdout=ho)
    db = MultiModalEventDataset(
        _SRC, [dict(root=b, label=0, config_id=0)], split='train', holdout=ho)
    a_train = _identity_set(da)
    b_train = _identity_set(db)
    # b is a's first two tasks → b's train set == a's train events in them.
    # Identity is (config_id, -1, event_id): the event itself.
    from pimm_data.testing import EVENT_ID_BASE
    assert all(idn[1] == -1 for idn in a_train)
    assert b_train == {idn for idn in a_train if idn[2] < EVENT_ID_BASE + 2 * 6}
    assert len(b_train) > 0


def test_event_identity_unique_no_collisions(tmp_path):
    """Identity is UNIQUE across a multi-task source (the F1 bug: task-local
    event numbers collided across tasks)."""
    root = _campaign(tmp_path, 8, n_tasks=3)
    ds = MultiModalEventDataset(_SRC, [dict(root=root, label=0, config_id=0)],
                                split='all')
    ids = [ds.event_identity(i) for i in range(len(ds))]
    assert len(ids) == 24
    assert len(set(ids)) == len(ids)        # no collisions across 3 tasks


def test_n_per_config_holdout(tmp_path):
    srcs = _two_sources(tmp_path, n_events=20)
    ho = dict(seed=0, n_per_config=4)
    tr = MultiModalEventDataset(_SRC, srcs, split='train', holdout=ho)
    ho_ds = MultiModalEventDataset(_SRC, srcs, split='val', holdout=ho)
    # 4 held out per source × 2 sources = 8 held out; 40 - 8 = 32 train.
    assert len(ho_ds) == 8
    assert len(tr) == 32
    assert _identity_set(tr) & _identity_set(ho_ds) == set()


def test_min_points_filters_low_pmt_events(tmp_path):
    """min_points (LUCiD SSL dissolve): events with too few sensor PMTs are
    dropped at index time (strict >), counting unique PMTs."""
    root = make_lucid_sample(str(tmp_path), n_events=6, n_sensors=64, n_hits=120)
    src = dict(type='LUCiDDataset', modalities=('sensor',), dataset_name='wc')
    sources = [dict(root=root, label=0, config_id=0)]
    base = MultiModalEventDataset(src, sources, split='all')
    n_all = len(base)
    assert n_all == 6
    # unique PMTs per event <= n_sensors=64, so min_points=64 drops every event
    with pytest.raises(ValueError, match='0 events'):
        MultiModalEventDataset(src, sources, split='all', min_points=64)
    # a low threshold keeps (almost) all; never more than the baseline
    kept = MultiModalEventDataset(src, sources, split='all', min_points=1)
    assert 0 < len(kept) <= n_all


def test_min_points_dataloader_fork_safe(tmp_path):
    """min_points opens sensor handles in the PARENT during the index scan; the
    reader pid-guard (+ post-scan close) must let DataLoader workers reopen fresh
    — no h5py-over-fork corruption. Regression for the construction-time
    read_event hole."""
    import torch
    root = make_lucid_sample(str(tmp_path), n_events=8, n_sensors=64, n_hits=120)
    src = dict(type='LUCiDDataset', modalities=('sensor',), dataset_name='wc')
    ds = MultiModalEventDataset(src, [dict(root=root, label=0, config_id=0)],
                                split='all', min_points=1)
    if len(ds) < 2:
        pytest.skip("need >=2 events past min_points")
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=2,
        collate_fn=lambda b: b)
    seen = 0
    for batch in loader:
        assert isinstance(batch[0], dict) and len(batch[0]) > 0
        seen += 1
        if seen >= 4:
            break
    assert seen >= 2


def test_event_identity_shape(tmp_path):
    root = _campaign(tmp_path, 6)
    ds = MultiModalEventDataset(_SRC, [dict(root=root, label=0, config_id=5)])
    cid, file_index, sei = ds.event_identity(0)
    assert cid == 5
    assert isinstance(file_index, int) and isinstance(sei, int)


def test_wrapper_splits_the_tail_off(tmp_path):
    """The post-Collect tail is batch_transform here too, not run per event."""
    root = _campaign(tmp_path / 'j', 2)
    ds = MultiModalEventDataset(
        _SRC, [dict(root=root)],
        transform=[dict(type='Collect', part='step', keys=('coord',),
                        feat_keys=('coord',)),
                   dict(type='ToDevice', device='cpu')])
    assert [type(t).__name__ for t in ds.transform.transforms] == ['Collect']
    assert [type(t).__name__ for t in ds.batch_transform.transforms] == \
        ['ToDevice']
