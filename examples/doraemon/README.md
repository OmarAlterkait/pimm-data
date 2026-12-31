# Loading the doraemon production

The doraemon production format: edep-sim -> JAXTPC wire / pixel -> pysupera, run by dprod
(format: JAXTPC `docs/production/data-formats.md`; loader:
`docs/DORAEMON.md`). pimm-data reads the files as written.

The campaign is `prod_doraemon_2026_f3_1M_v2`: 500,000 events per readout, 500 tasks. It holds the
labels and the light; `edepsim/` and `jaxtpc_*/` are inherited from `prod_doraemon_2026_f3_1M`, and
pimm-data finds them there (`stage_dirs(root)`):

```
/sdf/data/neutrino/omara/doraemon_campaigns/prod_doraemon_2026_f3_1M_v2/data/
    edepsim/<bucket>/edepsim_j<job>-<job>_step.h5  every Geant4 step (one file per edep-sim job,
                                                200 events); the readouts share it
    jaxtpc_{wire,pixel}/<bucket>/jaxtpc_{ro}_<task>/
        step_deposit/   per volume: the steps inside it, their charge, photons, JAXTPC group,
                        in_window bits
        hits/           per plane: hit entries in blocks per group (volume group ids, 1-based)
        sensor/         the thresholded readout
    supera_{wire,pixel}/<bucket>/supera_{ro}_<task>/supera_{ro}_<task>.h5
                        pysupera's label: particles, interactions, per volume fragment_id
                        and is_le per group
    goop_{wire,pixel}/<bucket>/goop_{ro}_<task>/sensor_optical/*.h5
                        GOOP's PMT waveforms, one file per edep-sim job
```

A task (`j000000-000004`) merges 5 edep-sim jobs (1,000 events); its entries carry
`job_id`, `job_event` and the campaign-unique `event_id` (`/dprod/events`). The JAXTPC and
pysupera files of a task pair by the task token; each event's steps are entry `job_event`
of the step file of its job `job_id`, checked against its `event_id`.

One truth chain, the same in step and hits:
step row -> step_deposit group -> label `fragment_id` -> fragment row -> instance ->
interaction. A point's labels are its group's.

## Before you start

- The files are blosc-compressed: h5py needs `hdf5plugin`. The develop image
  (`/sdf/group/neutrino/images/develop.sif`) does not ship it:
  `pip install --user hdf5plugin` once (pimm-data raises a clear error without it).
- Indexing all 500 tasks takes minutes (about 10 on a cold cache). The examples read two (`split='demo'`).

## Run it (S3DF)

`site_doraemon.py` hard-codes the campaign location (override with `DORAEMON_ROOT`). Its
`dataset(readout, modalities, labels, split, **kw)` returns a `JAXTPCDataset` over the
complete tasks (every file written), split by task: `'train'`, `'val'` (the last 5), `'all'`,
`'demo'` (the first 2 train tasks).

```bash
bash examples/doraemon/run_examples.sh wire      # or pixel: every example below
```

| example | modalities | labels | shows |
|---|---|---|---|
| `step_labl.py` | step | `('pysupera',)` | 3D panoptic on steps: voxelized at 3 mm (`Voxelize`), then Collect |
| `hits_labl.py` | hits | `('pysupera',)` | per-plane 2D panoptic on hit entries |
| `step_hits_labl.py` | step + hits | `'all'` | correspondence: both reference the same `group` rows; fragment, particle and interaction tables as object targets |
| `keypoints.py` | step | `'all'` | particle, fragment and vertex keypoints in 3D |
| `sensor_labl.py` | sensor (pixel) | `('pysupera',)` | the pixel image with a label per cell (`sensor_group=True`) |
| `no_labl.py` | step + hits + sensor | none | self-supervised; step and hits still linked by `group` |
| `light.py` | hits + light | `'all'` | charge and PMT waveforms of the same events, sharing `instance_interaction`; a PMT's summed waveform |
| `sensor_noise.py` | step + hits + sensor (wire) | `('pysupera',)` | `noise=True`: step and hits with labels, plus the sensor as dense planes on the GPU, clean (`sensor_dense`) and with detector noise and the ADC (`sensor_noisy`) |
| `plot_sensor_noise.py` | sensor (wire) | none | pictures with JAXTPC's viewer (`visualize_wire_signals`; needs JAXTPC on `PYTHONPATH`): per event the loaded sparse sensor, `dense` and `noisy`, and the busiest wire per plane |

Each one prints one event's parts and a collated batch (or the keypoints).
Single example: `PYTHONPATH=<repo>/src:examples/doraemon python examples/doraemon/hits_labl.py pixel`.

Without the helper:

```python
from pimm_data import JAXTPCDataset
root = '/sdf/data/neutrino/omara/doraemon_campaigns/prod_doraemon_2026_f3_1M_v2/data'
ds = JAXTPCDataset(root, 'wire', tasks='j00000*',
                   modalities=('step', 'hits'), labels='all', keypoints=('all', 'fragment'))
```

Noise: the sensor files are noise-free. `dataset('wire', modalities=('sensor',), noise=True)`
(or, in a config, `transform=[Collect(part='sensor', keys=('wire', 'time', 'value',
'plane_gid')), *pimm_data.sensor_tail(noise=True)]`) gives batches with `dense` (clean)
and `noisy` (noise + 12-bit ADC), `{plane_gid: (B, n_wires, n_ticks)}` on the GPU; iterate
with `pimm_data.EventLoader` (it runs the tail). `noise=dict(coh_ratio=..., coherent=False,
...)` sets the model (`pimm_data.AddNoise`).

Training recipe (data half): `configs/jaxtpc/final_panoptic.py`, 3D panoptic on step with
pysupera's target (`DORAEMON_ROOT`, `DORAEMON_READOUT`).

## What each part holds

| part | rows | columns |
|---|---|---|
| `step` | every Geant4 step | `coord` (mm), `energy` (MeV), `track_id`, `dx`, `theta`, `phi`, `p`, `t0_us`; from step_deposit `volume_id` (-1: no volume), `group`, `charge`, `photons` (NaN outside a volume), `in_window` (1: reaches a plane of this readout inside its window); labels |
| `hits` | hit entries | `coord` ((wire, time) or (py, pz, time)), `energy` (wire: electrons, pixel: electron/us), `plane_id`, `group`; labels |
| `sensor` | readout | no labels, unless `sensor_group=True` (`group` and labels through it) |
| `light` | PMT waveform chunks | `pmt_id`, `t0_ns`, `length`, `pe`, `instance` (GOOP's interaction), `adc` (the packed samples); with labels `instance_interaction` |
| `group` | JAXTPC groups | `volume`, `fragment` (row of `particle`; -1: a group pysupera gave no fragment) |
| `particle` | pysupera's particles (ids = rows) | `pdg`, `is_primary`, `momentum_*`, `fragment`, `instance`, `fragment_instance`, `parent`, `ancestor`, `interaction`, first / last points, `track_id`, `parent_track_id` |
| `interaction` | interactions | `vertex`, `reaction`, ... |

Only the steps that reach a plane inside the window are loaded (`in_window_only=False`
loads every Geant4 step);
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
| sensor | readout | labels only with `sensor_group=True` |

## Pixel readout with labels

The sensor carries no group, so a label reaches a sensor cell through the hits
in it: `sensor_group=True` gives each cell the group of its largest-|charge|
hit. JAXTPC (main 7e3ce6d, the f3_10k pixel rerun) stores pixel hits only on
sensor cells and always keeps a cell's largest entry, so every sensor cell has
a hit. Measured on 200 events (the first and last of every pixel task): 1 of
122,593,396 sensor cells has no hit, 2 of 473,406,230 hits sit on no sensor
cell (float ties at the threshold, fixed in JAXTPC #27, not in this data);
`get_data` with labels 0.30 s per event (613k cells). Wire hits are the
collected charge before the field response: they neither sum to the wire
sensor nor label it.

## Known issues (measured on f3_10k)

- **Pixel hits do not sum to the sensor.** A cell's stored entries are those
  above the hits threshold (10, electron/us) plus its largest; smaller ones are
  dropped, so the stored entries sum below the cell's sensor value (in 26.8% of
  cells below the sensor threshold, 49 events of the 50-event test run).
- **Fragment keypoints off their steps (rare).** On a wire task (1,000 events,
  7.2M fragments) a fragment's first point is a median 0.034 mm from its own
  steps (99.99%: 0.15 mm). 29 fragments own no step. One (event 421 of
  j000000-000004, a delta) starts 11 mm before its own steps: pysupera labelled
  its track's first groups with another fragment and -1.
- **With `le_is_stuff=False`** an LE fragment keeps its particle's instance
  (pysupera puts LE fragments inside non-LE particles) but its points are pid
  `le`, so one particle carries two pid classes. The default (`True`) makes
  them stuff (-1).
- **Empty volumes.** 19 of 100,000 events have a volume with no hit and no
  sensor cell (no charge there arrives inside the readout window). With
  `volume=N` they give a sample with no row (kept, not skipped). Their sensor
  planes were written as empty groups and rewritten to zero-length datasets
  (2026-12-03); pimm-data reads only the latter.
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
