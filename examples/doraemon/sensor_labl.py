"""Pixel readout + label: the 2D/3D pixel image with a label per cell.

    python examples/doraemon/sensor_labl.py [real|hits]

real (default): the sensor file, the detector's readout; each cell takes the group
  of its largest-|charge| hit (sensor_group=True). Cells with no hit (about 23%:
  several sub-threshold pieces) are -1.
hits: the readout built from the hits (sensor_from_hits=True): per cell the sum of
  every group's hit charge, kept at the sensor threshold (20). Every cell is
  labelled; the sensor file is not read. Not the detector's image: it keeps about
  74% of the real cells (99.1% of the charge) and differs by more than 10% in about
  22% of shared cells (measured on 20 events of task j000000-000004).
"""
import sys

from pimm_data.loader import EventLoader
from site_doraemon import dataset
import _show

mode = sys.argv[1] if len(sys.argv) > 1 else 'real'
kw = dict(sensor_group=True) if mode == 'real' else dict(sensor_from_hits=True)
transform = [dict(type='Collect', parts={'sensor': dict(
    keys=('coord', 'plane_id', 'segment_motif', 'instance_particle'),
    feat_keys=('coord', 'energy'))})]
ds = dataset('pixel', modalities=('sensor',), labels=('pysupera',), split='train',
             transform=transform, **kw)
print(f'{len(ds)} events (pixel, {mode}); one event before Collect:')
x = ds.get_data(0)
_show.event(x)
s = x['sensor']['instance_particle'][:, 0]
print(f'cells {len(s)}, labelled {(s >= 0).mean():.3f}')
print('a batch of 2:')
_show.batch(next(iter(EventLoader(ds, batch_size=2, shuffle=True, num_workers=2, seed=0))))
