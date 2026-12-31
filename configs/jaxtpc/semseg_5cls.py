"""Data-loader recipe — JAXTPC 3D semantic segmentation (motif 5-class).

CAMPAIGN.md row: JAXTPC | 3D semantic seg | modalities=('step',),
labels=('segment_motif',).

``segment_motif`` is pysupera's fragment class (shower, track, michel,
delta, le) — already the 5 dense classes, so no RemapSegment.

This file is the **data-loading half** (new flat-prefixed API: Apply(on=) +
Collect(parts=)). The model/optimizer/hooks half is a placeholder to fill
when lifted into a pimm training config (see CAMPAIGN.md — DefaultSegmentorV2 +
PT-v3m2, in_channels=4).

Expected batch after collate_fn([ds[i], ...]):
    step_coord (N,3)  step_grid_coord (N,3)  step_segment_motif (N,1)
    step_feat (N,4)=[coord|energy]  step_offset (B,)  name  split  _roles
"""
import os

from pimm_data import campaign_tasks

_root = os.environ.get(
    "DORAEMON_ROOT",
    "/sdf/data/neutrino/omara/doraemon_campaigns/prod_doraemon_2026_f3_1M_v2/data")
_ro = os.environ.get("DORAEMON_READOUT", "wire")
# split by task (1,000 events each): the last task is val
_tasks = campaign_tasks(_root, _ro) if os.path.isdir(_root) else []   # complete tasks; the last is val

_center = [0.0, 0.0, 0.0]
_scale = 2160.0 * 3 ** 0.5            # ~3741 mm -> roughly [-1, 1]
grid_size = 0.001

_geom = [
    dict(type="NormalizeCoord", center=_center, scale=_scale),
    dict(type="LogTransform", min_val=0.01, max_val=20.0),
    dict(type="GridSample", grid_size=grid_size, hash_type="fnv",
         mode="train", return_grid_coord=True),
]
_aug = [
    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
    dict(type="RandomRotate", angle=[-1, 1], axis="x", center=[0, 0, 0], p=0.8),
    dict(type="RandomRotate", angle=[-1, 1], axis="y", center=[0, 0, 0], p=0.8),
    dict(type="RandomFlip", p=0.5),
]
_collect = dict(type="Collect", parts={
    "step": dict(keys=("coord", "grid_coord", "segment_motif"),
                 feat_keys=("coord", "energy"))})

train_transform = [dict(type="Apply", on="step", transforms=_geom + _aug), _collect]
test_transform = [dict(type="Apply", on="step", transforms=_geom), _collect]

data = dict(
    num_classes=5,
    ignore_index=-1,
    names=["shower", "track", "michel", "delta", "le"],
    train=dict(type="JAXTPCDataset", data_root=_root, readout=_ro,
               tasks=_tasks[:-1], modalities=("step",), labels=("segment_motif",),
               transform=train_transform, max_len=-1),
    val=dict(type="JAXTPCDataset", data_root=_root, readout=_ro,
             tasks=_tasks[-1:], modalities=("step",), labels=("segment_motif",),
             transform=test_transform, max_len=1000),
)

# model = dict(...)  # placeholder — lift into a pimm training config (CAMPAIGN.md).
