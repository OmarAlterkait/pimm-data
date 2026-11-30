# LArTPC production v1 in pimm-data

The production format of 2026-11-30 (edep-sim -> JAXTPC wire / pixel ->
pysupera, run by dprod; spec: JAXTPC `experiments/doraemon_sizes/proposed/FORMAT_SPEC.md`).
pimm-data reads its public files as written: no conversion stage, no `labl`
of our own.

```python
from pimm_data import JAXTPCDataset, production_files

root = '/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data'
files = production_files(root, 'wire')      # or 'pixel'
ds = JAXTPCDataset(data_root=root, files=files,
                   modalities=('step', 'hits'), labels='all',
                   keypoints=('all', 'fragment'))
```

`production_files(data_root, readout, tasks='*', bucket='*')` globs dprod's
layout; `tasks` is a pattern or a list of task tokens. Examples on the campaign
being produced: `examples/doraemon/`.

A task (`j000000-000004`) merges 5 edep-sim jobs: JAXTPC and pysupera write one
file per task, edep-sim one step file per job (200 events). The task's files
pair by the task token. Steps are found by the campaign-unique `event_id`
(`/dprod/events`) in the step files of the task's jobs, which
`production_files` lists; an event with no step file is refused at
construction.

## Files and what the loader does with them

| file | content | loader |
|---|---|---|
| `edepsim/<b>/edepsim_<job>_step.h5` (one per job) | every Geant4 step: `positions` (float32 mm), `de`, `dx`, `theta`, `phi`, `t` (ns), `p`, `track_id`; shared by the readouts | `step`: `coord`, `energy`, `dx`, `theta`, `phi`, `t0_us`, `p`, `track_id` |
| `jaxtpc_<ro>/.../step_deposit/*.h5` | per volume: `step_index` (rows, diff-coded), `charge`, `photons`, `group_runs`, `in_window` bits | joined onto `step`: `volume_id` (-1: no volume), `group`, `charge`, `photons` (NaN outside), `in_window` (1: reaches a plane inside the window) |
| `jaxtpc_<ro>/.../hits/*.h5` | per plane: `group_ids` (1-based), `group_sizes`, `group_center_*`, `offset_*`, `charge` (int32 x `scale_factor`) | `hits`: `coord`, `energy` (file unit: wire `electron`, pixel `electron/us`), `plane_id`, `group` |
| `jaxtpc_<ro>/.../sensor/*.h5` | thresholded readout (pixel `values` now int32) | `sensor`, unchanged |
| `supera_<ro>/.../supera_<ro>_<task>.h5` | pysupera `layout='label'`: `particles`, `interactions`, per volume `fragment_id`, `is_le` per group | `particle`, `interaction` tables (labl's names), `group.fragment` |

Truth chain: step row -> step_deposit group -> label `volume_V/fragment_id[g-1]`
-> particle (fragment) -> instance -> interaction. Hits carry the same groups.
A point's labels are its group's, resolved once per group and gathered per
point (`_resolve.resolve_by_group`).

Label names: `frag_id` -> `fragment`, `inst_id` -> `instance`, `frag_inst_id` ->
`fragment_instance`, `parent_id` -> `parent`, `ancestor_id` -> `ancestor`,
`interaction_id` -> `interaction`, `frag_*`/`inst_*` -> `fragment_*`/`instance_*`;
`track_id`, `parent_track_id` (the mctruth row) keep theirs. Ids are rows (the
reader checks `id == row`). `reaction` is a string column.

Options: `in_window_only=True` keeps only steps whose charge reaches a plane of
this readout inside its window; `volume=` selects one volume's steps and planes.

## Differences from the doraemon 1M final layout (`final_10k`, `labl`)

- step was per readout, in-window deposits only, on a 0.3 mm grid, Morton
  ordered, with `deposit_to_group`; now one edep-sim file, every step in Geant4
  order, float32 positions, and the groups come from `step_deposit`.
- hits group ids were plane-local with a plane map in `labl`; now volume ids,
  1-based, the same as `step_deposit` and the label.
- `labl` (our `supera-labl/1`) carried `track/id`, `group_to_track`, and pixel
  `on_sensor` / overrides; the label file has none. A step has its own
  `track_id`; a hit's label is its group's.
- keypoints: first / last points now exist on fragment rows too (below).
- thresholds: hits 10 (wire was 25, pixel 1), sensor wire 1 / pixel 20.

Both layouts load; the reader detects which.

## Keypoints

`keypoints='fragment'` (pysupera's label file only): a fragment row's first /
last point. A row that heads an instance holds the instance's point, so a head
fragment has a fragment keypoint only when its instance has no other non-LE
fragment. `keypoint_fragment` is the fragment row (the id space of
`instance_fragment`); `keypoint_particle` its instance. Particle keypoints and
vertices are as before.

## Compared with LUCiD WAND

WAND's step (`edep/wc_edep_*`) also carries a per-segment track id, and its
labels hang off Geant4 tracks (`per_track` -> `per_particle`). Here labels hang
off JAXTPC groups, because pysupera labels groups; `track_id` is on each step
for joins to mctruth only. WAND needs a symlink mirror for its step directory;
production v1 needs `files=` (`production_files`).
