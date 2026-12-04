"""Boundary helpers for the flat-prefixed batch (REDESIGN.md §6).

The batch is a plain dict of tensors (+ a carried ``_roles`` map). These helpers do
the load-bearing reconstructions ONCE, so model/training code never hand-rolls them:

* :func:`to_batched_coords` — prepend the ``[batch_id, …]`` column sparse-conv
  (MinkowskiEngine / spconv) requires; there is no offset-only path into those.
* :func:`split_event` — extract one event as a batch of one, the inverse of
  collate: index columns (edges, refs) **rebased** to that event, labels
  re-compacted, per-point rows sliced — hand-rolled rebasing is the #1 bug source.

Both read ``<part>_offset`` (``(B,)`` cumulative, NO leading 0) and the carried
``_roles`` to know each key's role.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from . import _roles


def _roles_of(batch):
    return batch.get('_roles', {})


def to_batched_coords(batch, part, coord_key=None):
    """``[N, 1+D]`` coords with a prepended batch-id column, for sparse-conv.

    ``coord_key`` defaults to ``<part>_coord``. batch_id is derived from
    ``<part>_offset`` (no-leading-0) via :func:`_roles.offset_to_batch`.
    """
    coord_key = coord_key or f'{part}_coord'
    coord = batch[coord_key]
    bid = _roles.offset_to_batch(batch[f'{part}_offset']).to(coord.device)
    return torch.cat([bid.to(coord.dtype).unsqueeze(1), coord], dim=1)


def _event_slice(v, i):
    """Event ``i`` of a stacked whole-event value, keeping the batch dim:
    ``(B,…)`` tensor -> ``(1,…)``, list -> one-element list, dict (a dense
    grid per plane, ``{gid: (B, W, T)}``) -> the same per value."""
    if isinstance(v, torch.Tensor):
        return v[i:i + 1]
    if isinstance(v, Mapping):
        return {k: _event_slice(x, i) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [v[i]]
    return v


def split_event(batch, i):
    """Event ``i`` of a collated batch, as the batch of one collate makes of it.

    ``split_event(collate(samples), i)`` equals ``collate([samples[i]])`` key
    for key: rows sliced by their row-space's offset span, offsets restarted at
    0, edges and refs rebased to the event, ``label`` ids re-compacted to
    ``0..K-1`` (collate gave them a batch-unique base), whole-event values
    (``event`` role, unprefixed keys, Densify's per-plane ``(B, W, T)`` grids)
    kept as a batch of one (``(1,…)`` / one-element list). A part whose offset
    has several entries per event (MultiCrop views, role ``('views', n)``
    stamped by collate) yields event ``i``'s ``n`` views. The bare single-part
    form (``Collect(part=…)``: unprefixed keys, plain ``offset``) is one part
    named ``''``. Requires the carried ``_roles`` for edge/ref/label/event.
    """
    roles = _roles_of(batch)
    keys = [k for k in batch if k != '_roles']
    parts = _roles.parts_from_keys(keys, roles)
    sub_offsets = _roles.subspace_offset_keys(keys, roles)
    # the bare form's part is '' and its offset is plain 'offset' (as collate)
    okey = lambda part: f'{part}_offset' if part else 'offset'
    owner = lambda key: _roles.part_of(key, parts) or ('' if '' in parts else None)

    # [lo, hi) row span of event i in every row-space, keyed by its offset key
    # (a part's points, or a second row-space: bbox K rows, packed waveform
    # samples). An offset with n entries per event (views) spans n of them;
    # the event's own offset is those entries, restarted at 0.
    span, out = {}, {}
    for k in {okey(p) for p in parts} | (sub_offsets & set(keys)):
        off = batch[k]
        n = _roles.views(roles.get(k))
        a, b = i * n, (i + 1) * n
        lo = int(off[a - 1]) if a > 0 else 0
        span[k] = (lo, int(off[b - 1]))
        out[k] = off[a:b] - lo
    rows = lambda part: span[okey(part)]

    labels = {}                 # label group -> its keys (re-compacted below)
    for key in keys:
        if key in out:
            continue
        v = batch[key]
        spec = roles.get(key)
        kind = _roles.role_kind(spec) if spec is not None else None
        p = owner(key)
        if kind == 'edge':                              # may name no part (cross-store)
            tgt = spec[1]
            src, dst = (p, p) if tgt == 'self' else tgt
            (slo, shi), (dlo, dhi) = rows(src), rows(dst)
            m = (v[0] >= slo) & (v[0] < shi) & (v[1] >= dlo) & (v[1] < dhi)
            e = v[:, m].clone()
            e[0] -= slo
            e[1] -= dlo
            out[key] = e
            continue
        if kind == _roles.EVENT or isinstance(v, Mapping) or p is None \
                or (spec is None and _roles.part_of(key, parts) is None):
            out[key] = _event_slice(v, i)              # stacked (B,…) / list
            continue
        ok = _roles.row_space(spec)
        lo, hi = span[ok] if ok is not None else rows(p)
        v = v[lo:hi]
        if kind == 'ref':                               # rebase onto the target
            tlo = rows(spec[1])[0]
            v = torch.where(v >= 0, v - tlo, v)
        elif kind == 'label':
            gid = ('space', spec[1]) if _roles.is_space_label(spec) else ('key', key)
            labels.setdefault(gid, []).append(key)
        out[key] = v
    # collate compacted each event's ids and added a running base; compacting
    # the event's slice again is exactly what collate does for a batch of one
    for grp in labels.values():
        out.update(_roles.cat_label_group({k: [out[k]] for k in grp}))
    if roles or '_roles' in batch:
        out['_roles'] = roles
    return {k: out[k] for k in batch if k in out}
