"""step + label + keypoints: particle, fragment and vertex points in 3D.

    python examples/doraemon/keypoints.py [wire|pixel]

keypoints=('all', 'fragment'): pysupera's particle first / last points, the interaction
vertices and the fragment first / last points, as step's second row-space (moved with
coord by step's geometric transforms). A fragment row that heads an instance holds the
instance's point, so a head fragment has fragment keypoints only when its instance has
no other non-LE fragment. keypoint_fragment is the fragment row (the id space of
instance_fragment), keypoint_particle its instance.
"""
import sys

import numpy as np

from pimm_data._keypoints import KINDS
from site_doraemon import dataset

ro = sys.argv[1] if len(sys.argv) > 1 else 'wire'
ds = dataset(ro, modalities=('step',), labels='all', split='train',
             keypoints=('all', 'fragment'))
x = ds.get_data(0)['step']
print(f'{len(ds)} events ({ro}); event 0: {len(x["coord"])} steps, '
      f'{len(x["keypoint"])} keypoints')
for k in sorted(c for c in x if c.startswith('keypoint')):
    print(f'    {k:22s} {x[k].shape} {x[k].dtype}')
kind = x['keypoint_kind'].ravel()
for i, name in enumerate(KINDS):
    if (kind == i).any():
        print(f'    {name:22s} {int((kind == i).sum())}')
# a fragment keypoint and the steps of its fragment
f = np.flatnonzero(kind == KINDS.index('fragment_first'))
if len(f):
    r = int(x['keypoint_fragment'][f[0], 0])
    pts = x['coord'][x['instance_fragment'].ravel() == r]
    d = np.linalg.norm(pts - x['keypoint'][f[0]], axis=1).min() if len(pts) else np.nan
    print(f'fragment {r}: {len(pts)} steps; first point to the nearest one: {d:.3f} mm')
