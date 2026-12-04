# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
pip install -e .                          # editable install (extras: [test])
pytest                                    # full suite (uses synthetic fixtures)
pytest tests/test_jaxtpc.py::test_name    # single test

# Run against real production datasets instead of synthetic fixtures:
JAXTPC_DATA_ROOT=<campaign>/data pytest     # a dprod campaign's data/ (wire)
LUCID_DATA_ROOT=/path/to/wc    pytest
JAXTPC_PIXEL_DATA_ROOT=<campaign>/data pytest tests/test_jaxtpc_pixel.py
```

There is no linter/formatter configured and no build step beyond `pip install -e .`.

## Architecture

This package is a thin data layer between sharded HDF5 detector simulation
output and PyTorch training loops. It does **not** own physics models — it
returns nested numpy dicts that transforms reshape into model-ready tensors.

### Three layers

```
readers/ (HDF5 → flat dict)  →  jaxtpc.py / lucid.py (flat → nested)  →  transform.py (nested → model batch)
```

1. **Readers** (`readers/`: `edepsim_step`, `jaxtpc_{step_deposit,sensor,hits,label}`,
   `lucid_{step,sensor,hits,labl}`, `optical_sensor`) — one per file kind. Each opens a glob of shard files,
   builds an event index, and exposes `read_event(idx) → flat dict`. They
   subclass `ShardReaderBase` (`readers/_base.py`), which owns the shard
   index, `locate()`, and fork-safe lazy opening (it re-opens on a pid
   change — `PILArNetH5Dataset` is the one reader that does not use it and
   does not have that guard).
2. **Datasets** (`jaxtpc.py`, `lucid.py`, `optical.py`, `pilarnet.py`) —
   subclass `ShardEventDataset` (`_dataset_base.py`). They
   wire together per-modality readers, join `labl` dimension tables onto
   `step`/`hits` point clouds, and emit a **nested** dict keyed by modality
   (`{'step': {...}, 'hits': {...}, 'group': {...}, ...}`).
   `get_data(idx)` returns raw numpy; `__getitem__` runs the transform
   pipeline. `OpticalDataset` is single-modality (`sensor`) PMT light: each
   `sensor` row is a waveform **chunk**; the raw samples are a packed **second
   row-space** (`adc`, role `('instance','sensor_wave_offset')`) — see
   "Optical" below.
3. **Transforms** (`transform.py`, `detector_transforms.py`) — Pointcept-
   style registry of point-cloud augmentations. The pipeline's terminal
   per-event transform is `Collect`, which scopes to one or more parts and
   converts numpy → torch, emitting a **flat-prefixed** batch dict
   (`step_coord`, `sensor_wire`, …) plus a `_roles` map. Anything after the
   terminal `Collect` is the **post-collate tail** (see "Dense path" below).

### Registry pattern (vendored from mmcv/Pointcept)

`_registry.py` provides `Registry`. Two top-level registries:

- `TRANSFORMS` in `transform.py` — populated via `@TRANSFORMS.register_module()`
- `DATASETS` in `builder.py` — populated via `@DATASETS.register_module()`

Configs are plain dicts with a `type:` key: `dict(type='GridSample', ...)`,
`dict(type='JAXTPCDataset', ...)`. **Import order matters** — `__init__.py`
imports modules in a specific order so the decorator side-effects run
before anything reads the registry. Adding a new transform/dataset means
both decorating it and importing the module from `__init__.py`.

### Nested-dict output and `Apply` / `Collect`

Datasets emit `{'step': {...}, 'sensor': {...}, 'hits': {...}, ...}`.
There is **no bare `coord` at the top level**. Transforms that hardcode
`'coord'`/`'segment'` must be scoped to a part with `Apply(on=…)` (a tuple
`on=` shares one RNG draw across parts). `Apply` is the only spelling —
`ApplyToStream`/`ApplyToModality` were aliases and are **removed**:

```python
dict(type='Apply', on='step', transforms=[
    dict(type='GridSample', grid_size=0.5, mode='train'),
])
```

`Collect(parts={'step': dict(keys=[...], feat_keys=[...])})` (or the
single-part `Collect(part='step', keys=[...])`) is the terminal per-event
transform: it pulls each named part into the flat-prefixed batch and
converts arrays to torch tensors. **`Collect` must be last** in the
per-event head — tensor output is required for `DataLoader(num_workers > 0)`
to use file-descriptor IPC instead of pickling full arrays.

`parts=`/`part=` are the only names on `Collect`; `modalities=`/`modality=`
were aliases and are **removed**, and are rejected by name rather than falling
into `**kwargs` — because `modalities=` is still live one level up on the
DATASET constructor, where it means something different (which modalities to
READ). The old `stream=` is gone.

### Dense path (post-collate tail, map → reduce → map)

A single `transform` list is **split at the terminal `Collect`** by
`transform.split_pipeline` (every dataset, PILArNet and the multi-source
wrapper included): the head (`…, Collect`) is `dataset.transform` (runs
per-event in DataLoader workers, sparse — only sparse crosses PCIe); the tail
(everything after `Collect`) is `dataset.batch_transform`, run **per batch
after collate in the main process** by `loader.EventLoader` (a DataLoader
that applies it and stamps `_epoch`/`_rank`; Lightning:
`BatchTransformMixin`). A loop over a bare DataLoader skips the tail, so
consumers build `EventLoader`. Each transform has a `scope`: `'sample'`
(default, one event), `'batch'` (`Mix3D`, `ToDevice`), `'any'` (`Densify`,
helix's `AddNoise`/`Digitize`, which dispatch); `Compose(stage=)` refuses an
entry on the wrong side of `Collect` when the dataset is built. `Mix3D` is a
tail entry (train pipeline, before `ToDevice`), not a collate argument.
`ToDevice(device=…)` is the device step; then `Densify` builds the per-plane
grids **on-device**. It takes `geom=` (a config-derived plane registry via
`geometry.load_plane_registry`, or `JAXTPCDataset.plane_geometry()` from the
sensor files' `config`) and
`modality='sensor'`, and dispatches numpy (per-event sub-dict) vs torch
(collated batch) on whether `<part>_offset` is present.
Example: `tests/test_loader.py::test_loader_applies_the_tail`; helix builds its GPU tail with `helix.data.transforms.build_sensor_gpu_stages`.

**GOING TO DENSE STAYS HERE; THE FORWARD MODEL LEFT.** `AddNoise`, `Digitize`,
`noise.py`, `noise_jax.py` and the coherent-noise oracle are helix's now
(`helix.tpc`) — LArTPC physics does not belong in a generic data layer. The
registration is LOCKSTEP: `_registry.py` raises `KeyError` on a duplicate, so
a pimm-data predating the move plus a current helix fails to import. Anything
in this tree still naming those transforms is stale. There is no dense recipe
in `configs/` or `examples/`: the tail's working example is the test above.

### Modality semantics and FK chain

| Modality | Role |
|---|---|
| `step`   | Per-Geant4-step truth deposits (3D) |
| `sensor` | Aggregated detector readout (raw per-channel signal) |
| `hits`   | Per-particle decomposition of `sensor` (instance-resolved) |
| `labl`   | Dimension tables (PDG, interaction, ancestry) |

JAXTPC reads one format: the doraemon production as dprod writes it
(docs/DORAEMON.md) — `JAXTPCDataset(campaign_data_root, readout, tasks=...)`.
`step` is edep-sim's every Geant4 step (entry `job_event` of the step file of
its job `job_id`, checked against `event_id`; a task merges several jobs), joined to the readout's `step_deposit`
(volume, group, charge, in_window); `hits` and `sensor` are per task. There is
a `group` part whenever step, hits or labels are loaded (event-wide JAXTPC groups), referenced by `step.group` /
`hits.group` (`('ref','group')`) plus `step.qs` — the step <-> hits
correspondence, labels or not. `labels=` / `keypoints=` read pysupera's label
file (`JAXTPCLabelReader`) into `particle`, `interaction` parts
(`group.fragment` -> `particle`) and writes the named per-point labels asked
for on step/hits (PILArNet names: `segment_motif|pid|pdg`,
`instance_fragment|particle|interaction`, `is_primary`, `momentum`,
`vertex`, or `'all'`); `Collect` picks the target. Low-energy scatters are
stuff by default (`le_is_stuff`). See docs/LABELS.md. LUCiD keeps `labl` as a modality that joins onto
`step`/`hits`; `('labl',)` and `('sensor', 'labl')` are rejected there.

### Missing data and provenance

The joint index (`_joint_index.py`) pairs shards across modalities by the
dprod task token (`j000000-000004`), else the trailing filename token, and **raises by default** on missing or
partial data: a shard absent from a modality, a shard that does not open, an
event present in some modalities and not others, or tags that do not
identify shards. `allow_partial=True` (a corpus mid-build) warns and aligns
on the intersection instead. Event filters (LUCiD `min_segments`)
are not gaps: presence is compared before filtering (`reader.present`).
Different `event_id`s for one event always raise. `dataset.provenance`
(`_provenance.py`) reports what wrote each modality (the `config` attrs
`production_version`, `format_version`, `git_repo`/`git_commit`/`git_dirty`,
which JAXTPC's files carry); data from more than one `production_version`
raises. JAXTPC's edep-sim step reader sits outside the shard pairing
(`_build_joint_index(..., exclude=('step',))`): it is looked up by `job_id` /
`job_event` and checked against `event_id`.

### Detector-specific quirks

- **JAXTPC readout** is given (`readout='wire'|'pixel'`) and picks the
  `jaxtpc_<ro>/` and `supera_<ro>/` files (it is not checked against the
  files' `readout_type`). Coord dimensionality and the per-volume plane
  filter (`volume=N`) depend on it.
- **`labels`** (JAXTPC) names per-point labels; there is no bare
  `segment`/`instance`. A transform that reads the bare key (`RemapSegment`
  takes `key=`) gets it from `Copy(keys_dict=...)`.
- **LUCiD** requires `format_version >= 3` shards. `instance` is
  `particle_idx`; `segment` is `labl.particle.category`.
- **Optical** (`optical.py`, `readers/optical_sensor.py`) reads goop PMT-light
  output as per-**chunk** waveforms. Two selectable schemas (`OpticalDataset(
  schema=...)`), same per-chunk fields: `'label'` (goop `io.py` writer /
  doraemon — `event_NNN/label_K/{adc,offsets,t0_ns,pmt_id,pe_counts}`, group =
  interaction) and `'east_west'` (helix `light_output.h5` —
  `event_NNN/{east,west}/{...}` + event-level `pe_counts_{side}`, group = side,
  per-side `pmt_id`, files globbed as `*.h5`). The single reader seam is
  `_groups(evt)`. Chunks are long dense waveforms (label 20–50M, e/w ~6M
  samples/event) so per-sample point clouds are infeasible: the loader emits
  **chunks** as the `sensor` row-space (`pmt_id, t0_ns, length, pe,
  instance`=group) and packs the raw samples losslessly as the **second
  row-space** `adc` (ΣL,) tagged `('instance','sensor_wave_offset')`. No
  synthetic `coord` / no separate `plane_gid` — only the fields every goop/helix
  consumer uses; `pe` is a channel-level total within the group (shared across a
  channel's chunks), not a per-chunk PE. Canonical `Collect`:
  `offset_keys_dict=dict(offset='pmt_id', wave_offset='adc')`. TPC truth
  (`tpc_*`) is left on disk. Real data: label =
  `/sdf/data/neutrino/doraemon/optical_test_00_00_02` (`test_00_00_02_pixel`);
  e/w = goop `light_output.h5`. The second-row-space machinery (`_roles`,
  `collate`, `batch_ops.split_event`) is role-declared, not `_inst`-suffixed.

### Tests

`tests/conftest.py` provides session-scoped fixtures
(`jaxtpc_data_root`, `lucid_data_root`, `jaxtpc_pixel_data_root`) that
build synthetic data via `pimm_data.testing` (JAXTPC: a small dprod campaign,
`make_production_sample`) unless the matching `*_DATA_ROOT` env var points at
real data. Tests that only make sense
on production data should use `@pytest.mark.real_data_only` — they
auto-skip when both env vars are unset (collection-time skip, see
`pytest_collection_modifyitems`).

`pimm_data.testing.make_production_sample` writes a minimal but
cross-modality-consistent campaign from pure numpy + h5py (each group a run of
steps in `step_deposit`; a group's steps carry its fragment's `track_id`;
hits name the same 1-based groups; a fragment's first point is one of its
steps; tasks over several edep-sim jobs). Preserve these invariants when
changing reader behaviour; `tests/test_doraemon.py` checks the loader against
the raw files.
