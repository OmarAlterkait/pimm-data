# Labels: pysupera's truth on steps and hits

Reader: `JAXTPCLabelReader` (pysupera's label file, `layout='label'`). Labels:
`pimm_data/_resolve.py`, through `JAXTPCDataset(labels=...)`. Keypoints:
`pimm_data/_keypoints.py`. Files and layout: `docs/DORAEMON.md`.

## What a label attaches to

- **The JAXTPC group is the unit of truth.** Both point clouds reach labels
  through it:
  - step -> `step_deposit` (`group_runs`) -> group
  - hit entry -> `group_ids` -> group

  pysupera's answer, per group, is its fragment (`volume_V/fragment_id`, -1:
  none). Everything else is a property of that fragment, its instance or its
  interaction. **pysupera is the reference: every label is pysupera's own
  answer, never one derived differently.** A point's labels are its group's.
- **The sensor carries no labels.** It is the summed, thresholded readout; it
  records no group, so there is nothing to join a label to. `sensor_group=True`
  gives each sensor cell the group of its largest-|charge| hit, and `labels=`
  then labels the cells through it; without it, `labels=` with only `sensor` is
  rejected.
- Ownership differs by readout (pysupera runs per readout), so each readout has
  its own label file; the steps are shared.

## Three regimes

| given | can train | through |
|---|---|---|
| step / hits + label | supervised | `step.group` / `hits.group` -> `group.fragment` -> `particle` |
| step / hits / sensor, no label | self-supervised | the point files alone |
| step + hits | matching | `step.group` == `hits.group`, weighted by `step.qs`, with or without the label |

The group is the correspondence key that step and hits share. It is not a
label, so pimm-data always exposes it (`step.group`, `hits.group` -> a `group`
part). Every truth above the group (fragment, instance, PDG, kinematics,
interaction) comes from the label file only.

## How pimm-data loads it

The event is parts linked by `('ref', part)` columns. Collate shifts each
reference by its target part's running row count, and `split_event` undoes it.

```
step.group, hits.group            -> group
group: volume, fragment           fragment -> particle
particle: label columns           fragment/instance/fragment_instance/parent/
                                  ancestor/... -> particle, interaction -> interaction
interaction: label columns
```

`labels=` writes the keys it names, under the PILArNet names pimm's heads read.
The five default per-point labels are classes `segment_motif` (shower, track, michel,
delta, le), `segment_pid` (photon, electron, muon, pion, proton, le); ids
`instance_fragment`, `instance_particle`, `instance_interaction` (`labels='all'`).
`segment_pdg`, `is_primary`, `momentum` and `vertex` are properties of a particle
or an interaction: their values are `particle` / `interaction` table columns,
reached through a point's instance id, and broadcast to points only when named.
None of them is "the" target: `Collect` picks.

For step or hit segmentation, request `labels=('segment_fragment', 'segment_motif')`
to compare the fragment's own shape with its host particle's class. Both use
shower 0, track 1, Michel 2, delta 3, LE 4 and unlabelled -1. A shower fragment
from a Michel electron has `segment_fragment=0` and `segment_motif=2`.
The fragment class comes from `particle.fragment_sem_type` before LE instance
IDs are masked. It is opt-in and leaves `'all'` and the `'fragment'` level unchanged.

Levels (`_resolve.LEVELS`):

| `labels=` | keys |
|---|---|
| `'pysupera'` | `segment_motif` + `instance_particle`: pysupera's own panoptic target (`torchdata`) |
| `'fragment'` | `segment_motif` + `instance_fragment` |
| `'particle'` | `segment_pid` + `instance_particle` |
| `'interaction'` | `instance_interaction` |

- **Fragments.** `instance_fragment` is the fragment row of a point's group;
  `particle.fragment_instance` maps a fragment to its instance.
- **Panoptic classes.** The instance's semantic type, or le for a point of an LE
  fragment (motif and PID alike).
- **LE (low-energy) points** stay as input with class le. With `le_is_stuff`
  (default), each level takes its stuff from its own class: -1 in
  `instance_fragment` where the motif is le, in `instance_particle` where the pid
  is le, never in `instance_interaction`. `le_is_stuff=False` keeps their host's
  ids (pysupera's `include_le=True`).
- **Unlabelled (-1).** Steps in no volume; steps and hits of groups pysupera
  gave no fragment.

Labels are walks along the references (`_resolve.follow`), resolved once per
group and gathered per point (`_resolve.resolve_by_group`). Class vocabularies
are derived table columns (`particle.motif`, `pid`, `is_le`, `is_primary`,
`momentum_*`, `interaction.vertex`), computed when loading, never stored.
Point subsamples slice the references with their points and never touch the
tables.

## Keypoints (`keypoints=`)

pysupera's points of interest, in 3D, in the detector frame (mm, the frame of
`step.coord`), with their time (us):

| kind | point |
|---|---|
| `particle_first` | first visible point of an instance (`particle.first_pos`) |
| `particle_last` | last visible point (`particle.last_pos`); showers have none |
| `vertex` | interaction vertex (`interaction` x, y, z, time: generator truth) |
| `fragment_first` / `fragment_last` | the same per fragment row |

`'all'` is the first three, `'fragment'` the last two. A fragment row that heads
an instance holds the instance's point, so a head fragment has fragment
keypoints only when its instance has no other non-LE fragment.

Each row: `keypoint` (K, 3), `keypoint_t0_us`, `keypoint_kind` (index into
`_keypoints.KINDS`), `keypoint_particle` / `keypoint_fragment` /
`keypoint_interaction` (the same ids as the points' `instance_*`),
`keypoint_mom` (MeV/c; NaN for a vertex). With `le_is_stuff`, LE objects (no id
on points) have none.

The same point in the readout's **nominal drift frame**, where the hits put it
(pysupera format 4.3's `*_pos_nominal`, `vertex_nominal`):

- `keypoint_nominal` (K, 3), mm: `x - drift_direction * v * t`, y and z
  unchanged. NaN where not valid. It lines up with hits placed at their bin
  centres on all three axes, as `pimm_data.pixel_hits_to_mm` places them (0.06 mm
  along the drift on pixel, the response's timing); a hit placed at
  its raw tick index is half a tick (0.4 mm) off. pysupera 93123aa wrote the
  pixel points 0.46 mm toward the anode, for hits at the raw tick index; the
  label reader takes that recorded shift off (`x_offset_mm` in the file's
  `nominal_geometry`). The `particle` / `interaction` tables' `*_nominal`
  columns are the same.
- `keypoint_volume` (K, 1): the volume of the true position (-1: none).
- `keypoint_valid` (K, 1) bool: pysupera's status is ok (0). False for a point
  outside every volume or without a position.

Match a keypoint against hits of its own volume: a particle that crosses the
cathode has its first and last points in different volumes, about 2 v t apart
in the nominal frame. A label file older than 4.3 has no nominal columns and
`keypoints=` raises on it.

- **Not recomputed from steps**: they are pysupera's.
- **3D only.** A readout-space keypoint depends on the detector simulation's
  geometry and drift; that projection belongs to the simulation.
- **Hosted with step.** With `step` loaded, keypoints are step's second
  row-space (`Collect(..., offset_keys_dict=dict(offset='coord',
  keypoint_offset='keypoint'))` emits `step_keypoint_offset`). Step's geometric
  transforms move `keypoint` with `coord` and turn `keypoint_mom` like a vector;
  they leave `keypoint_nominal` (the hits' frame, not step's).
  Point subsampling, voxelizing and crops leave keypoints alone. Without step
  they are a part of their own, `keypoint`.
- **One object, one id.** Instance ids have the role `('label', space, ok)`:
  collate compacts every column of an id space together (step, hits,
  keypoints), so a keypoint's object has its points' id after collate too.

## pysupera semantics

From the audit of pysupera on the 1M campaign (dab92d8); re-check on a new
pysupera version:

- Wire and pixel are labelled with different settings (`conf/readout/`), so the
  LE and delta classes are not defined alike in the two readouts.
- Kinematics: `*_pos` is (x, y, z, t) in mm and ns, `*_mom` is (px, py, pz, E)
  in MeV. `start` / `end` are the Geant4 particle's own; `first` / `last` the
  earliest / latest visible step.
- Interactions are per readout: pysupera keeps a vertex when one of its groups
  is owned, then renumbers, so `interaction` rows are not comparable between
  readouts; `vertex_id` is the shared key.
- `particle.interaction_type` is the particle's Geant4 creation process.
