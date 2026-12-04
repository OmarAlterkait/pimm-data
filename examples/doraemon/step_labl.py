"""step + label: 3D panoptic segmentation of edep-sim's steps, pysupera's target.

    python examples/doraemon/step_labl.py [wire|pixel]

The recorded steps of the event (those whose charge reaches a plane inside the window). A step's labels are its JAXTPC group's (step_deposit),
resolved through pysupera's label file: segment_motif (shower, track, michel, delta, le)
and instance_particle (-1 on LE steps with le_is_stuff, and on steps of groups pysupera
does not own). Change labels= for another choice ('all', 'fragment', ...).
in_window_only=False loads every Geant4 step instead.
"""
import sys

from pimm_data.loader import EventLoader
from site_doraemon import dataset
import _show

ro = sys.argv[1] if len(sys.argv) > 1 else 'wire'
transform = [
    dict(type='Apply', on='step', transforms=[
        # all steps -> 3 mm voxels (energy summed, labels of the winning step)
        dict(type='Voxelize', grid_size=3.0, origin=-2160.0),
        dict(type='NormalizeCoord', center=[0, 0, 0], scale=2160.0 * 3 ** 0.5),
        dict(type='LogTransform', min_val=0.01, max_val=20.0),
    ]),
    dict(type='Collect', parts={'step': dict(
        keys=('coord', 'grid_coord', 'segment_motif', 'instance_particle'),
        feat_keys=('coord', 'energy'))}),
]
ds = dataset(ro, modalities=('step',), labels=('pysupera',), split='train', transform=transform)
print(f'{len(ds)} events ({ro}); one event before transforms:')
_show.event(ds.get_data(0))
print('a batch of 2 after Voxelize + Collect:')
_show.batch(next(iter(EventLoader(ds, batch_size=2, shuffle=True, num_workers=2, seed=0))))
