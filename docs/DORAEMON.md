# The doraemon LArTPC production in pimm-data

The format dprod writes (edep-sim -> JAXTPC wire / pixel -> pysupera; JAXTPC's
files: JAXTPC `docs/production/data-formats.md`, `format_version` 3). `JAXTPCDataset`
reads exactly these files, as written; it reads no other layout.

```python
from pimm_data import JAXTPCDataset

root = '/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data'
ds = JAXTPCDataset(root, 'wire',                  # or 'pixel'
                   tasks='*',                     # task tokens / patterns: the split unit
                   modalities=('step', 'hits'), labels='all',
                   keypoints=('all', 'fragment'))
```

Runnable examples on that campaign: `examples/doraemon/`.

## Files

```
<root>/edepsim/<bucket>/edepsim_j<job>-<job>_{step,mctruth}.h5  one per edep-sim job (200 events)
<root>/jaxtpc_<ro>/<bucket>/jaxtpc_<ro>_<task>/{step_deposit,hits,sensor}/*.h5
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

**The 500k campaign** (`prod_doraemon_2026_f3_1M_v2`), its split and how to start:
`examples/doraemon_500k/README.md`.

**Derived campaigns.** A campaign made with dprod `inherit:` (e.g.
`prod_doraemon_2026_f3_1M_v2`: new labels and optical over the edep-sim and
JAXTPC stages of `prod_doraemon_2026_f3_1M`) holds only its own stages in its
`data/`. `production_files` / `campaign_tasks` / `JAXTPCDataset` read the
inherited stages from the campaign that made them, as the derived campaign's
frozen `campaign.yaml` names it (`external_dir`; needs PyYAML), and its own
stages (the labels) from itself: pass the derived campaign's `data/`. Passing the
source campaign's `data/` reads the source's older labels. `data_root` may
also be a list of `data/` directories (the first that has a stage wins);
`stage_dirs(root)` shows which directory each stage is read from.

**Optical (GOOP, stages 4A/4B).**
`<root>/goop_<ro>/<bucket>/goop_<ro>_<task>/sensor_optical/*.h5`, one file per
edep-sim job, `event_NNN` groups stamped by dprod (`/dprod/events`).
`JAXTPCDataset(..., modalities=('hits', 'light'))` reads an event's charge and
light together, paired by `event_id` (an event without light raises;
`allow_partial=True` drops it): part `light`, one row per waveform chunk, samples
packed in `adc` (`Collect(..., offset_keys_dict=dict(offset='pmt_id',
wave_offset='adc'))`). `instance` is GOOP's interaction (`vertex_id`);
`labels='all'` adds `instance_interaction`, the id that hits and step carry, -1
where pysupera has no such interaction (7% of light interactions, 2% of the light,
in 200 events). An event is about 200 MB of samples and 0.5 s to read. The waveforms
are per true interaction, digitized one by one: sum them per PMT for what a PMT
sees (`examples/doraemon_500k/light.py`).
Light alone: `OpticalDataset(files=production_files(root, ro)['optical'])`.
`campaign_tasks(root, ro, optical=True)` lists the tasks whose light is written.
GOOP uses every step: for photons per step to compare with, pass
`in_window_only=False` (the default drops about 7% of `step.photons`).

Every entry has every `volume_V` and plane group, each with all its datasets
and attrs; a plane or volume with nothing in it has them zero-length
(`n_pixels`, `n_entries`, `n_steps` 0). The readers check those counts and
refuse a group missing a dataset. Empty volumes happen: in f3_10k 19 of 100,000
events have a volume no charge reaches inside the readout window (no
interaction at t ~ 0 there, and only single particles too late or too far
from the anode). With `volume=N` such an event is a sample with no row; every
transform takes it.

| file | content | part |
|---|---|---|
| edep-sim step | every Geant4 step: `positions` (float32 mm), `de`, `dx`, `theta`, `phi`, `t` (ns), `p`, `track_id` | `step`: `coord`, `energy`, `dx`, `theta`, `phi`, `t0_us`, `p`, `track_id` |
| `step_deposit` | per volume: `step_index` (rows, diff-coded), `charge`, `photons`, `group_runs`, `in_window` bits | on `step`: `volume_id` (-1: no volume), `group`, `charge`, `photons` (NaN outside), `in_window` (1: reaches a plane inside the window), `qs` (share of its group's charge) |
| `hits` | per plane: `group_ids` (1-based), `group_sizes`, `group_center_*`, `offset_*`, `charge` (int32 x `scale_factor`) | `hits`: `coord`, `energy` (wire: electrons, pixel: electron/us), `plane_id`, `group` |
| `sensor` | per plane: delta-coded cells, `values` (wire: uint16 ADC, pedestal attr; pixel: int32) | `sensor`: `coord`, `energy` (pedestal subtracted), `plane_id`, dense-path geometry |
| label | `particles`, `interactions`, per volume `fragment_id`, `is_le` per group | `particle`, `interaction` tables; `group.fragment` |

## Groups and labels

`group` has one row per JAXTPC group, event-wide (each volume's groups follow
those of the volumes before it). `step.group` and `hits.group` reference it, so
steps and hits are linked with or without the label file. With it,
`group.fragment` references `particle`.

Truth chain: step row -> `step_deposit` group -> label `volume_V/fragment_id[g-1]`
-> fragment row -> instance -> interaction. A group with no hits has no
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
`track_id`, `volume_id`, `group`, `in_window`, `qs` only).

Hits against the sensor: a sensor cell is kept where the sum of all groups
passes the sensor threshold. Wire hits are a group's charge before the detector
response, kept where it passes the hits threshold, so they do not cover the same
cells as the sensor; pixel hits are kept only on sensor cells (an entry above the hits
threshold, or the cell's largest), so every pixel sensor cell has a hit
(JAXTPC `production/save.py:select_hits`).
`hits_on_sensor_only=True` drops the hits on no sensor cell;
`sensor_group=True` gives each sensor cell `group`, that of its
largest-|charge| hit (-1: no hit), so `labels=` label sensor cells.

## Compared with LUCiD WAND

WAND's step also carries a per-segment track id, and its labels hang off Geant4
tracks (`per_track` -> `per_particle`). Here labels hang off JAXTPC groups,
because pysupera labels groups; `track_id` is on each step for joins to the
mctruth file only.

### Pixel hit centres in millimetres

For a pixel event, use the geometry of its matching nominal label shard.
The helper preserves the raw cloud and returns an aligned array in nominal
drift coordinates. Apply it before transforms that change readout indices.

```python
import json
import h5py
from pimm_data import pixel_hits_to_mm

with h5py.File(label_path, "r") as labels:
    geometry = json.loads(labels.attrs["pixel_geometry"])
xyz_mm = pixel_hits_to_mm(event["hits"], geometry)
```

As in [JAXTPC](https://github.com/DeepLearnPhysics/JAXTPC/blob/main/tools/apparent.py),
each integer index identifies a bin. Its centre sits half a bin past the
lower edge. A hit at the reference tick lies half a tick inward from the
anode. Continuous particle endpoints need no half-bin adjustment.
