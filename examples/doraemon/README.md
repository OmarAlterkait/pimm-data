# Loading the doraemon production

The doraemon production format: edep-sim -> JAXTPC wire / pixel -> pysupera, run by dprod
(format: JAXTPC `experiments/doraemon_sizes/proposed/FORMAT_SPEC.md`; loader:
`docs/DORAEMON.md`). pimm-data reads the files as written.

The campaign being produced is `doraemon_2026_f3_10k`:

```
/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data/
    edepsim/<bucket>/edepsim_<job>_step.h5      every Geant4 step (one file per edep-sim job,
                                                200 events); the readouts share it
    jaxtpc_{wire,pixel}/<bucket>/jaxtpc_{ro}_<task>/
        step_deposit/   per volume: the steps inside it, their charge, photons, JAXTPC group,
                        in_window bits
        hits/           per plane: hit entries in blocks per group (volume group ids, 1-based)
        sensor/         the thresholded readout
    supera_{wire,pixel}/<bucket>/supera_{ro}_<task>/supera_{ro}_<task>.h5
                        pysupera's label: particles, interactions, per volume fragment_id
                        and is_le per group
```

A task (`j000000-000004`) merges 5 edep-sim jobs (1,000 events); its entries carry
`job_id`, `job_event` and the campaign-unique `event_id` (`/dprod/events`). The JAXTPC and
pysupera files of a task pair by the task token; each event's steps are found in the step
file of its job by `event_id`.

One truth chain, the same in step and hits:
step row -> step_deposit group -> label `fragment_id` -> fragment row -> instance ->
interaction. A point's labels are its group's.

## Before you start

- The files are blosc-compressed: h5py needs `hdf5plugin`. The develop image
  (`/sdf/group/neutrino/images/develop.sif`) does not ship it:
  `pip install --user hdf5plugin` once (pimm-data raises a clear error without it).
- The campaign is still being produced (pixel). `campaign_tasks(root, readout)`
  lists the tasks whose files are all written; the examples and configs read
  only those.

## Run it (S3DF)

`site_doraemon.py` hard-codes the campaign location (override with `DORAEMON_ROOT`). Its
`dataset(readout, modalities, labels, split, **kw)` returns a `JAXTPCDataset` over the
complete tasks (every file written), split by task (the last 5 are val). The campaign is
still being written: a task appears once its label file exists.

```bash
bash examples/doraemon/run_examples.sh wire      # or pixel: every example below
```

| example | modalities | labels | shows |
|---|---|---|---|
| `step_labl.py` | step | `('pysupera',)` | 3D panoptic on steps: voxelized at 3 mm (`Voxelize`), then Collect |
| `hits_labl.py` | hits | `('pysupera',)` | per-plane 2D panoptic on hit entries |
| `step_hits_labl.py` | step + hits | `'all'` | correspondence: both reference the same `group` rows; fragment, particle and interaction tables as object targets |
| `keypoints.py` | step | `'all'` | particle, fragment and vertex keypoints in 3D |
| `sensor_labl.py` | sensor (pixel) | `('pysupera',)` | the pixel image with a label per cell: `real` (the sensor file, `sensor_group=True`) or `hits` (built from the hits, `sensor_from_hits=True`) |
| `no_labl.py` | step + hits + sensor | none | self-supervised; step and hits still linked by `group` |

Each one prints one event's parts and a collated batch (or the keypoints).
Single example: `PYTHONPATH=<repo>/src:examples/doraemon python examples/doraemon/hits_labl.py pixel`.

Without the helper:

```python
from pimm_data import JAXTPCDataset
root = '/sdf/data/neutrino/omara/doraemon_campaigns/doraemon_2026_f3_10k/data'
ds = JAXTPCDataset(root, 'wire', tasks='j00000*',
                   modalities=('step', 'hits'), labels='all', keypoints=('all', 'fragment'))
```

Training recipe (data half): `configs/jaxtpc/final_panoptic.py`, 3D panoptic on step with
pysupera's target (`DORAEMON_ROOT`, `DORAEMON_READOUT`).

## What each part holds

| part | rows | columns |
|---|---|---|
| `step` | every Geant4 step | `coord` (mm), `energy` (MeV), `track_id`, `dx`, `theta`, `phi`, `p`, `t0_us`; from step_deposit `volume_id` (-1: no volume), `group`, `charge`, `photons` (NaN outside a volume), `in_window` (1: reaches a plane of this readout inside its window); labels |
| `hits` | hit entries | `coord` ((wire, time) or (py, pz, time)), `energy` (wire: electrons, pixel: electron/us), `plane_id`, `group`; labels |
| `sensor` | readout | unchanged (no labels) |
| `group` | JAXTPC groups | `volume`, `fragment` (row of `particle`; -1: a group pysupera gave no fragment) |
| `particle` | pysupera's particles (ids = rows) | `pdg`, `is_primary`, `momentum_*`, `fragment`, `instance`, `fragment_instance`, `parent`, `ancestor`, `interaction`, first / last points, `track_id`, `parent_track_id` |
| `interaction` | interactions | `vertex`, `reaction`, ... |

`in_window_only=True` keeps only the steps that reach a plane inside the window;
`volume=N` one volume's steps and planes.

## Labels

pysupera is the reference: every label is pysupera's own answer.

| `labels=` | keys |
|---|---|
| `'all'` | the five per-point labels: `segment_motif`, `segment_pid`, `instance_fragment`, `instance_particle`, `instance_interaction` |
| `'pysupera'` | `segment_motif` + `instance_particle`: pysupera's panoptic target |
| `'fragment'` | `segment_motif` + `instance_fragment` |
| `'particle'` | `segment_pid` + `instance_particle` |
| `'interaction'` | `instance_interaction` |
| any keys | e.g. `('segment_motif',)`, `('fragment', 'interaction')` |

- **Classes.** `segment_motif`: shower, track, michel, delta, le. `segment_pid`: photon,
  electron, muon, pion, proton, le.
- **Fragments.** `instance_fragment` is the fragment row of a point's group (pysupera's
  `frag_id`); `fragment_instance` on `particle` maps a fragment to its instance, so
  fragments that make one particle share `instance_particle`.
- **Instance ids.** They are rows of `particle` (`interaction` for `instance_interaction`).
  The same object has the same id in step, in hits, on every plane, and in every volume.
- **LE (low-energy) points.** They stay as input with class le. With `le_is_stuff` (the
  default) they get no fragment / particle id; `le_is_stuff=False` keeps their host's.
- **Unlabelled points (-1).** Steps in no volume, and steps and hits of groups pysupera
  gave no fragment.
- **Per-object properties.** Columns of the `particle` / `interaction` tables (detector
  frame: transforms do not touch tables; `keypoints=` gives positions that move). Reach
  them through a point's instance id. `segment_pdg`, `is_primary`, `momentum` and
  `vertex` can also be broadcast to points by naming them.

## Keypoints

`keypoints=('all', 'fragment')` adds, in 3D: particle first / last points, interaction
vertices, and fragment first / last points. A fragment row that heads an instance holds
the instance's point, so a head fragment has fragment keypoints only when its instance
has no other non-LE fragment. `keypoint_fragment` is the fragment row (the id space of
`instance_fragment`), `keypoint_particle` its instance. With step loaded they are step's
second row-space, moved by step's geometric transforms with `coord`; without step they are
a part `keypoint`. They are not projected to hits. See `docs/LABELS.md` (Keypoints).

## What each combination gives

| modalities | without label | with label |
|---|---|---|
| step | steps, `step.group` | + labels; `group` -> fragment |
| hits | entries, `hits.group` | + labels |
| step + hits | both, linked by `group` | + labels and the object tables |
| sensor | readout | (sensor carries no labels) |

## Pixel readout with labels: which to use

The sensor carries no group, so a label reaches a sensor cell through the hits
in it. Two ways, both pixel (wire hits are before the field response, so they
neither sum to the wire sensor nor label it):

| | `sensor_group=True` (the sensor file) | `sensor_from_hits=True` (no sensor file) |
|---|---|---|
| image | the detector's readout | the sum of the hits per cell, cut at 20 |
| real cells kept | all | 73.5% (99.1% of the charge) |
| cells labelled | 76.9% (the rest have no hit: -1) | all of its cells |
| cells within 10% of the sensor | all (it is the sensor) | 78% of the shared cells |
| `get_data` with labels | 0.25 s | 0.20 s |

Measured on 20 events of task j000000-000004. Use the sensor file for a model
meant to read the detector's image; the hits sum when every cell must carry a
label. `hits_on_sensor_only=True` drops the hits on no sensor cell (2.6% of
pixel hits, among them every group pysupera left without a fragment).

## Known issues (f3_10k)

- **Pixel sensor is not the sum of the pixel hits.** Hits keep a group's
  contribution to a cell only when it is at least 10 (electron/us); the sensor
  sums every group's full contribution and keeps cells of at least 20. Measured
  on events 0 and 999 of task j000000-000004: 20-26% of sensor cells have no
  hit (several sub-10 pieces summing over 20, values about 20-56); in about 25%
  of the cells in both, the sensor is more than 10% above the hits (small cells
  shared by many groups); 0.4-0.6% of hit cells with a sum of at least 20 are
  not in the sensor. No time or pixel offset. Wire hits are the collected
  charge before the field response, so wire hits never sum to the wire sensor.
- **Pixel groups with hits but no fragment.** pysupera labels pixel from the
  hits on the sensor, so a group whose cells are all below the sensor
  threshold gets fragment -1: 0.9% of the groups with hits, 0.06% of the hits
  (20 events; single steps of about 8 keV, LE scatters and Ar recoils). Their
  points are -1 (ignored by `ignore_index=-1`). Wire has none.
- **Fragment keypoints off their steps (rare).** On a wire task (1,000 events,
  7.2M fragments) a fragment's first point is a median 0.034 mm from its own
  steps (99.99%: 0.15 mm). 29 fragments own no step. One (event 421 of
  j000000-000004, a delta) starts 11 mm before its own steps: pysupera labelled
  its track's first groups with another fragment and -1.
- **With `le_is_stuff=False`** an LE fragment keeps its particle's instance
  (pysupera puts LE fragments inside non-LE particles) but its points are pid
  `le`, so one particle carries two pid classes. The default (`True`) makes
  them stuff (-1).
- **Pixel hits charge** is in electron/us (mean induced current over a 0.5 us
  tick), wire in electrons.

## Checks

- `tests/test_doraemon.py`: the loader on a synthetic campaign laid out as dprod
  writes it (tasks of several edep-sim jobs, format-3 hits, the label file), both
  readouts.
- `pytest` runs on a synthetic campaign; `JAXTPC_DATA_ROOT=<campaign>/data pytest
  tests/test_jaxtpc*.py tests/test_keypoints.py` runs the same tests on the real one.
- Validation scripts (join, labels, keypoints, read time, the pixel sensor vs
  hits checks): `/sdf/data/neutrino/omara/production_v1_loader/`.
- On the chain test campaign (200 events, both readouts) every step group held one
  Geant4 track, no step fell outside a volume, and fragment first points lay a median
  0.03-0.04 mm from their nearest step (`/sdf/data/neutrino/omara/production_v1_loader`).
