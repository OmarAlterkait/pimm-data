"""Wire sensor with detector noise, loaded together with step, hits and labels.

    python examples/doraemon/sensor_noise.py [cuda|cpu]

One switch, ``noise=True``: after Collect the tail ToDevice -> Densify ->
AddNoise -> Digitize builds the sensor as dense planes on the device. Each batch
carries, besides the step and hits point clouds and their labels:

    sensor_dense  {plane_gid: (B, n_wires, n_ticks)}  the clean sensor (as JAXTPC wrote it)
    sensor_noisy  {plane_gid: (B, n_wires, n_ticks)}  + detector noise, 12-bit ADC

(``dense`` / ``noisy`` when the sensor is the only part: ``dataset('wire',
modalities=('sensor',), noise=True)``.) ``noise=dict(coh_ratio=0.35, ...)`` sets
the model (pimm_data.AddNoise). Iterate with EventLoader: it runs the tail.
"""
import sys
import time

import torch

from pimm_data import EventLoader, load_plane_registry
from site_doraemon import SENSOR_KEYS, dataset

device = sys.argv[1] if len(sys.argv) > 1 else ('cuda' if torch.cuda.is_available() else 'cpu')
LABELS = ('segment_motif', 'instance_particle')
transform = [dict(type='Collect', parts={
    'step': dict(keys=('coord',) + LABELS, feat_keys=('coord', 'energy')),
    'hits': dict(keys=('coord', 'plane_id') + LABELS, feat_keys=('coord', 'energy')),
    'sensor': dict(keys=SENSOR_KEYS),
})]
ds = dataset('wire', modalities=('step', 'hits', 'sensor'), labels=('pysupera',),
             split='val', transform=transform, noise=True, device=device)
loader = EventLoader(ds, batch_size=4, num_workers=4, shuffle=True, seed=0)
labels = {g: e['label'] for g, e in load_plane_registry('cubic_wireplane_geometry.json').items()}

t0 = None
for i, b in enumerate(loader):
    if i == 0:
        print(f"batch of {len(b['name'])}: {b['name']}")
        for k, v in b.items():
            if torch.is_tensor(v):
                print(f'  {k:28s} {tuple(v.shape)}  {v.device}')
        for g in sorted(b['sensor_dense']):
            c, n = b['sensor_dense'][g], b['sensor_noisy'][g]
            print(f"  sensor plane {labels[g]:11s} {tuple(n.shape)} {n.device}: clean cells "
                  f"{float((c != 0).float().mean()):.4f}, noise RMS "
                  f"{float((n - c)[c == 0].std()):.2f} ADC")
        t0 = time.time()
    if i == 4:
        break
if device == 'cuda':
    torch.cuda.synchronize()
print(f'4 more batches (read, Collect, tail) in {time.time() - t0:.2f} s')
