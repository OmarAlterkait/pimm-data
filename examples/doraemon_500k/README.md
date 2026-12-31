# The 500k doraemon campaign

500,000 events, each with wire charge, pixel charge, pysupera labels and PMT light. This folder is
self-contained: `examples/doraemon/`, the configs and their default data are unchanged, so existing
work keeps reading what it read before.

## Start

At S3DF, in `/sdf/group/neutrino/images/develop.sif` or any environment with torch >= 2.5:

```bash
pip install --user "git+https://github.com/OmarAlterkait/pimm-data"
git clone https://github.com/OmarAlterkait/pimm-data && cd pimm-data/examples/doraemon_500k
python doraemon_500k.py wire      # or pixel: charge, labels, keypoints
python light.py wire              # charge and light of the same events
```

In your code (copy `doraemon_500k.py` next to it):

```python
from doraemon_500k import dataset
ds = dataset('wire', split='demo', modalities=('step', 'hits'), labels='all')
x = ds.get_data(0)
```

`demo` loads in seconds. Indexing `train` takes several minutes, once per process.

## Split

| split | tasks | events |
|---|---|---|
| `train` | 0-449 | 450,000 |
| `val` | 450-474 | 25,000 |
| `test` | 475-499 | 25,000 |
| `demo` | 0-1 (in train) | 2,000 |

Event for event the same in wire, pixel and light. Please report results on `test`.

**Do not test on `doraemon_2026_f3_10k`** a model trained here, or the other way round: that campaign
has the same seed, and its events are the first 100,000 of this one.

## Know before you use it

- **The path ends in `_v2`.** `prod_doraemon_2026_f3_1M` without it also loads, but with older labels.
- **Two semantic targets.** `segment_motif` is the class of the particle a point belongs to
  (pysupera's panoptic target, goes with `instance_particle`). `segment_fragment` is the class of its
  own fragment (what SPINE trains semantics on), and has to be asked for by name:
  `labels=('segment_fragment', 'segment_motif')`. They differ on 0.2% of points, but those are 20-24%
  of Michel points: showers radiated by the Michel electron.
- **Pixel positions.** `pimm_data.pixel_hits_to_mm` puts hits at their bin centres, the frame of
  `keypoint_nominal`. A hit placed at its raw tick index is half a tick (0.4 mm) off.

  ```python
  import h5py, json
  from pimm_data import pixel_hits_to_mm
  with h5py.File(ds.label_reader.h5_files[0]) as f:      # the same in every file
      geometry = json.loads(f.attrs['pixel_geometry'])
  xyz = pixel_hits_to_mm(ds.get_data(0)['hits'], geometry)
  ```
- **Steps.** Only those whose charge the readout recorded are loaded. For light studies pass
  `in_window_only=False`: the default leaves out about 7% of the photons.
- **Light.** About 200 MB and 0.5 s per event. The waveforms are stored per true interaction:
  as a model input, sum them per PMT (`pmt_waveform` in `light.py`), or the split gives the truth
  away. About 7% of light interactions (2% of the light) have no charge label:
  `instance_interaction` is -1.

Every column, label and option: `docs/DORAEMON.md`, `docs/LABELS.md`.
