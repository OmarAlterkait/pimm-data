"""hits + light: the charge readout and the PMT waveforms of the same events.

    python examples/doraemon_500k/light.py [wire|pixel]

light is GOOP's simulation of the event's photons: one row per waveform chunk (pmt_id,
t0_ns, length, pe), its samples packed in adc (1 ns ticks, pedestal removed) and counted
by light_wave_offset. An event is ~200 MB of samples. There is one waveform per true
interaction and PMT, each digitized on its own:
- instance_interaction is the id hits and step carry; -1 where pysupera has no such
  interaction.
- A model that should see what a PMT sees needs the sum over the interactions:
  pmt_waveform() below, on the GPU or CPU.
"""
import sys

import torch

from pimm_data.loader import EventLoader
from doraemon_500k import dataset


def pmt_waveform(b, event, pmt):
    """(t0_ns, samples): one PMT's waveform, summed over the interactions."""
    first = [0, *b['light_offset'].tolist()][event]
    rows = torch.arange(first, int(b['light_offset'][event]))
    rows = rows[b['light_pmt_id'][rows] == pmt]
    if not len(rows):
        return 0.0, b['light_adc'].new_zeros(0)
    # a batch concatenates the samples in row order
    end = b['light_length'].long().cumsum(0)
    t0 = b['light_t0_ns'][rows].round().long()
    n = b['light_length'][rows].long()
    out = b['light_adc'].new_zeros(int((t0 + n).max() - t0.min()))
    for r, t, k in zip(rows.tolist(), (t0 - t0.min()).tolist(), n.tolist()):
        out[t:t + k] += b['light_adc'][int(end[r]) - k:int(end[r])]
    return float(t0.min()), out


ro = sys.argv[1] if len(sys.argv) > 1 else 'wire'
transform = [dict(type='Collect', parts={
    'hits': dict(keys=('coord', 'energy', 'plane_id', 'segment_motif',
                       'instance_interaction')),
    'light': dict(keys=('pmt_id', 't0_ns', 'length', 'pe', 'adc', 'instance_interaction'),
                  offset_keys_dict=dict(offset='pmt_id', wave_offset='adc')),
})]
ds = dataset(ro, modalities=('hits', 'light'), labels='all', split='demo', transform=transform)
print(f'{len(ds)} events ({ro}, demo split)')
b = next(iter(EventLoader(ds, batch_size=2, shuffle=True, num_workers=2, seed=0)))
print('a batch of 2:')
for k, v in b.items():
    if hasattr(v, 'shape'):
        print(f'    {k:28s} {tuple(v.shape)}')
charge = set(b['hits_instance_interaction'].ravel().tolist()) - {-1}
light = set(b['light_instance_interaction'].ravel().tolist()) - {-1}
print(f'interactions: {len(charge)} with hits, {len(light)} with light, {len(charge & light)} with both')
pmt = int(b['light_pmt_id'][b['light_pe'].argmax()])
t0, w = pmt_waveform(b, 0, pmt)
print(f'event 0, PMT {pmt}: {len(w)} samples from {t0:.0f} ns, summed over the interactions')
