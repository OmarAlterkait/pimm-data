"""Picture the sensor through the noise tail, with JAXTPC's own viewer.

    PYTHONPATH=<JAXTPC>:... python examples/doraemon/plot_sensor_noise.py [out_dir] [n_events] [cuda|cpu]

Needs JAXTPC on the path (``tools.visualization``, ``production.load``): the
panels are JAXTPC's ``visualize_wire_signals`` (every volume x plane, wire vs
time, the diverging 'obsidian' map with its deadband norm), as in JAXTPC's
``notebooks/production/view_production.ipynb``. pimm-data itself does not need
JAXTPC; only this picture does.

For each event, one PNG per stage, on the same scales:
    1_loaded   the sensor as pimm-data loads it: sparse (wire, time, value)
    2_clean    after Densify: batch['dense']
    3_noisy    after AddNoise + Digitize: batch['noisy']
and 4_wires: the busiest wire of each plane, clean against noisy (y linear
within +-10 ADC, logarithmic beyond, so the noise and the peaks both show).
"""
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from production.load import build_viz_config  # noqa: E402  (JAXTPC)
from tools.visualization import visualize_wire_signals  # noqa: E402  (JAXTPC)

from pimm_data import collate_fn, load_plane_registry  # noqa: E402
from site_doraemon import ROOT, dataset, split_tasks  # noqa: E402

out_dir = sys.argv[1] if len(sys.argv) > 1 else 'sensor_noise_plots'
n_events = int(sys.argv[2]) if len(sys.argv) > 2 else 3
device = sys.argv[3] if len(sys.argv) > 3 else ('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(out_dir, exist_ok=True)

ds = dataset('wire', modalities=('sensor',), labels=None, split='val', noise=True, device=device)
task = split_tasks('wire', 'val')[0]
viz = build_viz_config(glob.glob(f'{ROOT}/jaxtpc_wire/*/jaxtpc_wire_{task}/sensor/*.h5')[0])
dt = viz.time_step_us
key = {g: (int(e['label'].split('_')[1]), 'UVY'.index(e['label'].split('_')[2]))
       for g, e in load_plane_registry('cubic_wireplane_geometry.json').items()}
CLEAN, NOISY = '#257de0', '#f47230'
THRESHOLD_ENC = 500          # display deadband, as JAXTPC's view_production notebook


def by_plane(grids):
    """{plane_gid: (1, W, T)} -> JAXTPC's {(volume, plane): (W, T)} numpy."""
    return {key[int(g)]: x[0].float().cpu().numpy() for g, x in grids.items()}


for i in np.linspace(0, len(ds) - 1, n_events).astype(int):
    x = ds[int(i)]                                   # after Collect: the sparse sensor
    name = x['name']
    sparse = {}
    for g in np.unique(x['plane_gid'].numpy()):
        m = x['plane_gid'].numpy().reshape(-1) == g
        sparse[key[int(g)]] = dict(wire=x['wire'].numpy().reshape(-1)[m],
                                   time=x['time'].numpy().reshape(-1)[m],
                                   values=x['value'].numpy().reshape(-1)[m])
    b = ds.batch_transform(collate_fn([x]))          # ToDevice -> Densify -> AddNoise -> Digitize
    clean, noisy = by_plane(b['dense']), by_plane(b['noisy'])
    stages = (('1_loaded', sparse, True, 'the sensor as loaded (sparse, noise-free)'),
              ('2_clean', clean, False, "Densify: batch['dense'] (clean)"),
              ('3_noisy', noisy, False, "AddNoise + Digitize: batch['noisy'] (12-bit ADC)"))
    for tag, sig, sp, title in stages:
        fig = visualize_wire_signals(sig, viz, sparse=sp, threshold_enc=THRESHOLD_ENC, gamma=0.2)
        fig.suptitle(f'{name}: {title}', fontsize=16, y=0.98)
        p = os.path.join(out_dir, f'{name}_{tag}.png')
        fig.savefig(p, dpi=70, bbox_inches='tight')
        plt.close(fig)
        print(p)
    # 4: the busiest wire of each plane, clean vs noisy
    planes = sorted(clean)
    fig, ax = plt.subplots(len(planes) // 3, 3, figsize=(20, 3.2 * (len(planes) // 3)),
                           squeeze=False, constrained_layout=True)
    for (v, p), a in zip(planes, ax.flat):
        w = int(np.abs(clean[(v, p)]).sum(1).argmax())
        t = np.flatnonzero(clean[(v, p)][w])
        lo, hi = max(0, t.min() - 150), min(clean[(v, p)].shape[1], t.max() + 150)
        tt = np.arange(lo, hi) * dt
        a.plot(tt, clean[(v, p)][w, lo:hi], color=CLEAN, lw=1.8, label='clean')
        a.plot(tt, noisy[(v, p)][w, lo:hi], color=NOISY, lw=0.7, label='noisy (ADC)')
        a.set_yscale('symlog', linthresh=10)          # linear within +-10 ADC: the noise
        rms = float((noisy[(v, p)] - clean[(v, p)])[clean[(v, p)] == 0].std())
        a.set_title(f"volume {v} {'UVY'[p]}, wire {w}  (noise RMS {rms:.2f} ADC)", fontsize=11)
        a.set_xlabel('Time (us)'); a.set_ylabel('ADC')
        a.spines[['top', 'right']].set_visible(False)
        a.legend(frameon=False, loc='upper right')
    fig.suptitle(f'{name}: the busiest wire per plane', fontsize=14)
    p = os.path.join(out_dir, f'{name}_4_wires.png')
    fig.savefig(p, dpi=80)
    plt.close(fig)
    print(p)
