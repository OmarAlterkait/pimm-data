"""Shared assertions for the LUCiD joint-index tests: one global ``idx``
must resolve to the same event in every modality reader."""


def readers(ds):
    """The dataset's non-None modality readers (order-independent for the
    alignment check, which compares every reader to the first)."""
    return [r for _, r in ds._readers_named()]


def event_key_per_idx(ds):
    """Per global idx, the set of event_keys the modalities resolve to.

    ``_locate_event`` returns ``(f, event_key)``. Alignment ⇒ every set has
    size 1.
    """
    rs = readers(ds)
    for r in rs:
        if not r._initted:
            r.h5py_worker_init()
    return [{r._locate_event(idx)[1] for r in rs} for idx in range(len(ds))]


def assert_aligned(ds):
    """All readers share the identical joint index and resolve idx→same event."""
    rs = readers(ds)
    ref_idx = [a.tolist() for a in rs[0].indices]
    ref_cum = rs[0].cumulative_lengths.tolist()
    for r in rs[1:]:
        assert [a.tolist() for a in r.indices] == ref_idx
        assert r.cumulative_lengths.tolist() == ref_cum
    for keys in event_key_per_idx(ds):
        assert len(keys) == 1, f"modalities disagree on the event: {keys}"
