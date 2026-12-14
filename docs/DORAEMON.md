# The doraemon LArTPC production in pimm-data

The format dprod writes (edep-sim -> JAXTPC wire / pixel -> pysupera; format 4:
edep-sim HDF5 `format_version` 4, JAXTPC `format_version` 4, see JAXTPC
`docs/production/data-formats.md`). `JAXTPCDataset` reads exactly these files, as
written; it reads no other layout. Format-3 files are refused; JAXTPC's
`production/migrate_f3.py` rewrites a format-3 task as format 4.

Format 4 keeps the correspondence out of the files a model reads: no row order,
id or column of the step, step_deposit, hits or sensor files says which particle
made a point, and no id is shared between hits planes or between hits and steps.
The links are in truth files only: the edep-sim mctruth file (steps' track ids),
JAXTPC's corr file (each hits group's volume group) and the pysupera label.

```python
from pimm_data import JAXTPCDataset

root = '<campaign>/data'                          # a format-4 dprod campaign
ds = JAXTPCDataset(root, 'wire',                  # or 'pixel'
                   tasks='*',                     # task tokens / patterns: the split unit
                   modalities=('step', 'hits'), labels='all',
                   keypoints=('all', 'fragment'))
```

Runnable examples on that campaign: `examples/doraemon/`.

## Files

```
<root>/edepsim/<bucket>/edepsim_j<job>-<job>_{step,mctruth}.h5  one per edep-sim job (200 events)
<root>/jaxtpc_<ro>/<bucket>/jaxtpc_<ro>_<task>/{step_deposit,hits,sensor,corr}/*.h5
<root>/supera_<ro>/<bucket>/supera_<ro>_<task>/supera_<ro>_<task>.h5
```

A task (`j000000-000004`) merges 5 edep-sim jobs (1,000 events); JAXTPC and
pysupera write one file per task. The task's files pair by the task token
(`_joint_index`); each event's steps are entry `job_event` of the step file of
its edep-sim job `job_id` (`/dprod/events`), checked against its campaign-unique
`event_id`.
`production_files(root, readout, tasks)` lists them; `JAXTPCDataset` calls it.
A task missing a file or an event missing from a file raises
(`allow_partial=True` reads what every modality has); an event whose step file
is missing always raises. `campaign_tasks(root, readout)` lists the tasks whose
files are all written (a campaign still running has some that are not).
Files are blosc-compressed: h5py needs `hdf5plugin`.

Every entry has every `volume_V` and plane group, each with all its datasets
and attrs; a plane or volume with nothing in it has them zero-length
(`n_pixels`, `n_entries`, `n_steps` 0). The readers check those counts and
refuse a group missing a dataset. Empty volumes happen: in f3_10k 19 of 100,000
events have a volume no charge reaches inside the readout window (no
interaction at t ~ 0 there, and only single particles too late or too far
from the anode). With `volume=N` such an event is a sample with no row; every
transform takes it.

| file | read by | content | part |
|---|---|---|---|
| edep-sim step | model | every Geant4 step, rows in position order: `positions` (float32 mm), `de`, `dx`, `theta`, `phi`, `t` (ns) | `step`: `coord`, `energy`, `dx`, `theta`, `phi`, `t0_us` |
| edep-sim mctruth | truth | per step in Geant4 order `steps/track_id`, `steps/p`, `steps/step_row` (its step-file row); particles, vertices, ... | with `step_truth=True`, on `step`: `track_id`, `p` |
| `step_deposit` | model | per volume: `step_index` (rows, ascending, diff-coded), `charge`, `photons`, `group` (1..`n_groups`, numbered by first row), `in_window` bits | on `step`: `volume_id` (-1: no volume), `group`, `charge`, `photons` (NaN outside), `in_window` (1: reaches a plane inside the window), `qs` (share of its group's charge) |
| `hits` | model | per plane, one block per group numbered per plane: `group_sizes`, `group_center_*`, `offset_*`, `charge` (int32 x `scale_factor`) | `hits`: `coord`, `energy` (wire: electrons, pixel: electron/us), `plane_id`, `plane_group` |
| `corr` | truth | per plane `group`: the volume group of each hits block | with labels / keypoints / `sensor_group`, on `hits`: `group` |
| `sensor` | model | per plane: delta-coded cells, `values` (wire: uint16 ADC, pedestal attr; pixel: int32) | `sensor`: `coord`, `energy` (pedestal subtracted), `plane_id`, dense-path geometry |
| label | truth | `particles`, `interactions`, per volume `fragment_id`, `is_le` per group | `particle`, `interaction` tables; `group.fragment` |

## Groups and labels

`group` has one row per JAXTPC group, event-wide (each volume's groups follow
those of the volumes before it). `step.group` references it: a group is a few
consecutive steps of one particle, numbered by position, visible by design.
`hits.group` references it only when the corr file is read (with `labels=`,
`keypoints=` or `sensor_group=`): the hits file numbers its groups per plane
(`hits.plane_group`), so without the truth files hits are linked to nothing
outside their plane. With the label file, `group.fragment` references
`particle`.

Truth chain: step row -> `step_deposit` group -> label `volume_V/fragment_id[g-1]`
-> fragment row -> instance -> interaction; hit -> `plane_group` -> corr
`group` -> the same chain. A group with no hits has no
fragment (-1); on f3_10k every hit has one (pixel rerun: 0 of 473M hits
unlabelled, 200 events). Unlabelled points are -1. A point's labels are its group's,
resolved once per group and gathered per point (`_resolve.resolve_by_group`).
Labels: `docs/LABELS.md`.

Label columns (`JAXTPCLabelReader`): `frag_id` -> `fragment`, `inst_id` ->
`instance`, `frag_inst_id` -> `fragment_instance`, `parent_id` -> `parent`,
`ancestor_id` -> `ancestor`, `interaction_id` -> `interaction`,
`frag_*` / `inst_*` -> `fragment_*` / `instance_*`; `track_id`,
`parent_track_id` keep theirs. Ids are rows (checked). `reaction` is text.

## Keypoints

`keypoints=` gives pysupera's points in 3D: particle first / last, interaction
vertex (`'all'`), fragment first / last (`'fragment'`). A fragment row that heads
an instance holds the instance's point, so a head fragment has a fragment
keypoint only when its instance has no other non-LE fragment.
`keypoint_fragment` is the fragment row (the id space of `instance_fragment`),
`keypoint_particle` its instance. `keypoint_nominal`, `keypoint_volume` and
`keypoint_valid` give each point in the hits' nominal drift frame (pysupera
4.3 label files; older ones raise): `docs/LABELS.md`.

## Options

`volume=N` (one volume's steps, planes and groups), `in_window_only` (default
`True`: only the steps that reach a plane of this readout inside its window; `qs`
stays the share of the whole group's charge; `False` keeps every Geant4 step), `include_physics=False` (`coord`, `energy`,
`volume_id`, `group`, `in_window`, `qs` only), `step_truth=True` (each step's
Geant4 `track_id`, role `('label', 'track')`, and `p`, from mctruth: truth).

Hits against the sensor: a sensor cell is kept where the sum of all groups
passes the sensor threshold. Wire hits are a group's charge before the detector
response, kept where it passes the hits threshold, so they do not cover the same
cells as the sensor; pixel hits are kept only on sensor cells (an entry above the hits
threshold, or the cell's largest), so every pixel sensor cell has a hit
(JAXTPC `production/save.py:select_hits`).
`hits_on_sensor_only=True` drops the hits on no sensor cell;
`sensor_group=True` gives each sensor cell `group`, that of its
largest-|charge| hit (-1: no hit; equal charges: the first in file order), so
`labels=` label sensor cells; it reads corr.

## Compared with LUCiD WAND

WAND's step also carries a per-segment track id, and its labels hang off Geant4
tracks (`per_track` -> `per_particle`). Here labels hang off JAXTPC groups,
because pysupera labels groups; the steps' track ids are truth in the mctruth
file (`step_truth=True` reads them, for joins and checks).
