"""Data-loader recipe — doraemon production, 3D panoptic segmentation, pysupera's target.

Labels: labels=('pysupera',) = segment_motif (the instance's semantic type; le on its LE
fragments) + instance_particle, pysupera's own panoptic target (see docs/LABELS.md). LE
points stay as input with class le and, with le_is_stuff (default), no instance.

Data: a dprod campaign's data/ directory (edep-sim step + JAXTPC
step_deposit + pysupera label; docs/DORAEMON.md), e.g.
DORAEMON_ROOT=/sdf/data/neutrino/omara/doraemon_campaigns/prod_doraemon_2026_f3_1M_v2/data,
DORAEMON_READOUT=wire|pixel. Split by task: the last task is val.

Batch after collate (one row per 3 mm voxel): step_coord (N,3) step_grid_coord (N,3) step_feat (N,4)
step_segment_motif (N,1) step_instance_particle (N,1) step_offset (B,).
Data-loading half only; the model half is filled when lifted into a pimm config.
"""
import os

from pimm_data import campaign_tasks

_root = os.environ.get("DORAEMON_ROOT", "/path/to/campaign/data")
_ro = os.environ.get("DORAEMON_READOUT", "wire")
_center, _scale = [0.0, 0.0, 0.0], 2160.0 * 3 ** 0.5
_tasks = campaign_tasks(_root, _ro) if os.path.isdir(_root) else []   # complete tasks; the last is val

_head = [
    # every step counts: 3 mm voxels on pysupera's grid, energy summed, each voxel
    # labelled by its winning step (track > shower > delta > michel > le, then earliest)
    dict(type="Voxelize", grid_size=3.0, origin=-2160.0),
    dict(type="NormalizeCoord", center=_center, scale=_scale),
    dict(type="LogTransform", min_val=0.01, max_val=20.0),
]
_aug = [
    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
    dict(type="RandomRotate", angle=[-1, 1], axis="x", center=[0, 0, 0], p=0.8),
    dict(type="RandomRotate", angle=[-1, 1], axis="y", center=[0, 0, 0], p=0.8),
    dict(type="RandomFlip", p=0.5),
]
_collect = dict(type="Collect", parts={"step": dict(
    keys=("coord", "grid_coord", "segment_motif", "instance_particle"),
    feat_keys=("coord", "energy"))})
transform = [dict(type="Apply", on="step", transforms=_head + _aug), _collect]
test_transform = [dict(type="Apply", on="step", transforms=_head), _collect]
_common = dict(type="JAXTPCDataset", data_root=_root, readout=_ro,
               modalities=("step",), labels=("pysupera",))
data = dict(
    num_classes=5, ignore_index=-1, names=["shower", "track", "michel", "delta", "le"],
    train=dict(_common, tasks=_tasks[:-1], transform=transform, max_len=-1),
    val=dict(_common, tasks=_tasks[-1:], transform=test_transform, max_len=1000),
)
