"""No label: self-supervised loading, the files a model reads and nothing else.

    python examples/doraemon/no_labl.py [wire|pixel]

step.group (from step_deposit) groups a few consecutive steps of one particle; hits
carry their plane's block (hits.plane_group), with no link to other planes or to the
steps (that is truth, in the corr file, read with labels=). Nothing above the group
(fragment, particle, interaction) is loaded. sensor is the readout.
"""
import sys

from site_doraemon import dataset
import _show

ro = sys.argv[1] if len(sys.argv) > 1 else 'wire'
ds = dataset(ro, modalities=('step', 'hits', 'sensor'), labels=None, split='train')
print(f'{len(ds)} events ({ro}); one event:')
_show.event(ds.get_data(0))
