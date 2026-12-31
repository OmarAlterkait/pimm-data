"""Pixel readout + label: the pixel image with a label per cell.

    python examples/doraemon/sensor_labl.py

The sensor file, the detector's readout; each cell takes the group of its
largest-|charge| hit (sensor_group=True). JAXTPC stores a hit on every sensor
cell, so every cell is labelled (-1 only where pysupera gave the group no
fragment, or for LE with le_is_stuff).
"""

from pimm_data.loader import EventLoader
from site_doraemon import dataset
import _show

transform = [dict(type='Collect', parts={'sensor': dict(
    keys=('coord', 'plane_id', 'segment_motif', 'instance_particle'),
    feat_keys=('coord', 'energy'))})]
ds = dataset('pixel', modalities=('sensor',), labels=('pysupera',), split='train',
             transform=transform, sensor_group=True)
print(f'{len(ds)} events (pixel); one event before Collect:')
x = ds.get_data(0)
_show.event(x)
g, s = x['sensor']['group'], x['sensor']['instance_particle'][:, 0]
print(f'cells {len(s)}: with a group {(g >= 0).mean():.6f}, with a particle '
      f'{(s >= 0).mean():.3f} (LE cells are stuff, -1)')
print('a batch of 2:')
_show.batch(next(iter(EventLoader(ds, batch_size=2, shuffle=True, num_workers=2, seed=0))))
