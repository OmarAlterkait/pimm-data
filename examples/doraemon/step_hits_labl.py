"""step + hits + label: the full truth, with step <-> hit <-> plane correspondence.

    python examples/doraemon/step_hits_labl.py [wire|pixel]

Both point parts reference the same `group` rows (step.group from step_deposit, hits.group
from the hits file: the same volume group ids), group.fragment references `particle` (a
fragment row), particle rows reference `interaction`. Collate shifts every reference by
its target's running row count, so a batched walk (e.g. group_fragment[step_group]) works
as in one event. Object targets come from the tables, not from the points.
"""
import sys

from pimm_data.loader import EventLoader
from site_doraemon import dataset
import _show

ro = sys.argv[1] if len(sys.argv) > 1 else 'wire'
transform = [dict(type='Collect', parts={
    'step': dict(keys=('coord', 'energy', 'group', 'in_window', 'segment_motif',
                       'instance_fragment', 'instance_particle')),
    'hits': dict(keys=('coord', 'energy', 'plane_id', 'group', 'segment_motif',
                       'instance_fragment', 'instance_particle')),
    'group': dict(keys=('volume', 'fragment'), offset_keys_dict=dict(offset='volume')),
    'particle': dict(keys=('pdg', 'is_primary', 'momentum_start', 'interaction',
                           'fragment_instance'),
                     offset_keys_dict=dict(offset='pdg')),
    'interaction': dict(keys=('vertex',), offset_keys_dict=dict(offset='vertex')),
})]
ds = dataset(ro, modalities=('step', 'hits'), labels='all', split='train', transform=transform)
print(f'{len(ds)} events ({ro}); one event before Collect:')
_show.event(ds.get_data(0))
b = next(iter(EventLoader(ds, batch_size=2, shuffle=True, num_workers=2, seed=0)))
print('a batch of 2:')
_show.batch(b)
# the correspondence: a hit's group has the steps that made it
has = b['step_group'].new_zeros(len(b['group_volume']), dtype=bool)
has[b['step_group'][b['step_group'] >= 0]] = True
n = int((~has[b['hits_group']]).sum())
print(f'hits whose group has no step: {n} of {len(b["hits_group"])}')
