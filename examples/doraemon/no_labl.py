"""No label: self-supervised loading, with the step <-> hit correspondence kept.

    python examples/doraemon/no_labl.py [wire|pixel]

step.group (from step_deposit) and hits.group (from the hits file) are the same volume
group ids without the label file, so steps and hits stay linked; nothing above the group
(fragment, particle, interaction) is loaded. sensor is the readout.
"""
import sys

from site_doraemon import dataset
import _show

ro = sys.argv[1] if len(sys.argv) > 1 else 'wire'
ds = dataset(ro, modalities=('step', 'hits', 'sensor'), labels=None, split='train')
print(f'{len(ds)} events ({ro}); one event:')
_show.event(ds.get_data(0))
