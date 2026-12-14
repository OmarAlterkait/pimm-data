"""Keypoints: pysupera's points of interest, in 3D (``docs/LABELS.md``).

A keypoint is a point of an object in the detector frame, (x, y, z) in mm
and its time, read from the label tables as pysupera wrote them:

==================  ===================================================
kind                point
==================  ===================================================
``particle_first``  first visible point of a particle (instance): the
                    start of its earliest step that left hits
                    (``particle.first_pos``)
``particle_last``   last visible point (``particle.last_pos``); a shower
                    has none
``vertex``          the interaction vertex (``interaction`` x, y, z,
                    time: generator truth; a neutral-led interaction has
                    no charge there)
``fragment_first``  / ``fragment_last``: the same per fragment
==================  ===================================================

Fragment points: pysupera stores one first / last point per row. A row that
heads an instance holds the instance's; every other fragment row its own.
So a fragment that heads an instance has its own point only when the
instance has no other non-LE fragment (then the two are the same steps);
otherwise it has no fragment keypoint.

Keypoints are pysupera's, never recomputed from the steps. They are not
projected to a readout either: a 2D (wire, tick) or pixel
(py, pz, tick) keypoint depends on the detector simulation's geometry, which
belongs to it, not to the loader.

Rows (one per keypoint), in the part that hosts them:

``keypoint`` (K, 3)  position, mm, in the host's ``coord`` frame (declared a
                     ``_geometry`` position, so the host's geometric
                     transforms move it with ``coord``)
``keypoint_t0_us``   (K, 1) time, us (step's ``t0_us`` unit)
``keypoint_kind``    (K, 1) index into :data:`KINDS`
``keypoint_particle`` (K, 1) the particle (instance) row (-1 for a vertex;
                     a fragment's instance for a fragment point); the same
                     id as the points' ``instance_particle``
``keypoint_fragment`` (K, 1) the fragment row of a fragment point (-1
                     otherwise); the same id as the points'
                     ``instance_fragment``
``keypoint_interaction`` (K, 1) the interaction row; the same id as the
                     points' ``instance_interaction``
``keypoint_mom``     (K, 3) momentum at that point, MeV/c (NaN for a vertex;
                     a ``_geometry`` direction: rotations and flips turn it)
``keypoint_nominal`` (K, 3) the same point in the readout's nominal drift
                     frame, mm: where the hits put it
                     (``(x - drift_direction * v * t, y, z)`` plus the drift
                     shift JAXTPC applied to the nearest step's charge,
                     i.e. space charge; pysupera 4.3's ``*_pos_nominal`` /
                     ``vertex_nominal``). Not a ``_geometry`` column:
                     step's transforms leave it. NaN where not valid
``keypoint_volume``  (K, 1) the volume of the true position (-1: none). A
                     particle crossing the cathode has its first and last
                     points in different volumes, about 2 v t apart in the
                     nominal frame: match a keypoint to hits of its volume
``keypoint_valid``   (K, 1) bool: pysupera's status is ok (0); false for a
                     point outside every volume, without a position or with
                     no step in its volume

The nominal columns need pysupera format 4.3; an older label file raises.

Hosted in ``step`` they are a second row-space (``step_keypoint_offset``):
point subsampling and crops leave them, and the ids are in the points' id
spaces (``('label', 'instance_particle', ok)``), so collate compacts them
together with the points' instance ids. Hosted
on their own (no 3D points loaded) the part is ``keypoint`` with the same
columns, ``coord`` for ``keypoint``.
"""

import numpy as np

from . import _resolve

#: pysupera's status of a nominal position: 0 ok (1 outside every volume,
#: 2 no position, 3 no readout geometry, 4 no step in its volume)
STATUS_OK = 0

KINDS = ('particle_first', 'particle_last', 'vertex', 'fragment_first',
         'fragment_last')
_GROUPS = {
    'all': ('particle_first', 'particle_last', 'vertex'),
    'particle': ('particle_first', 'particle_last'),
    'fragment': ('fragment_first', 'fragment_last'),
}


def expand(keypoints):
    """Kinds for ``keypoints``: ``'all'`` (particle first / last and vertex),
    ``'particle'``, ``'fragment'``, or kind names."""
    names = (keypoints,) if isinstance(keypoints, str) else tuple(keypoints)
    out = []
    for n in names:
        if n in _GROUPS:
            out += _GROUPS[n]
        elif n in KINDS:
            out.append(n)
        else:
            raise ValueError(f"keypoints={keypoints!r}: {n!r} is neither a group "
                             f"{list(_GROUPS)} nor a kind {list(KINDS)}.")
    if not out:
        raise ValueError(f"keypoints={keypoints!r}: empty.")
    return tuple(dict.fromkeys(out))


def _object_points(part, which, level, le_is_stuff):
    """Rows, positions (n, 4: x, y, z, t ns) and momenta of one level's
    ``which`` ('first' / 'last') keypoints."""
    pos = np.asarray(part[f'{which}_pos'], np.float64)
    mom = np.asarray(part[f'{which}_mom'], np.float64) \
        if f'{which}_mom' in part else np.full_like(pos, np.nan)
    rows = np.arange(len(pos))
    own = np.asarray(part['instance' if level == 'particle' else 'fragment'])
    sel = (own == rows) & np.isfinite(pos[:, :3]).all(axis=1)
    if level == 'fragment' and len(rows):
        # an instance head holds its instance's point: its own only when the
        # instance has no other non-LE fragment
        fi = np.asarray(part['fragment_instance'])
        nonle = (own == rows) & (np.asarray(part['fragment_sem_type'])
                                 != _resolve.SEM_LE) & (fi >= 0)
        n_frag = np.bincount(fi[nonle], minlength=len(rows))
        head = np.asarray(part['instance']) == rows
        sel &= ~(head & (n_frag > 1))
    if le_is_stuff:
        # an LE object has no id on the points (stuff): no keypoint either
        sel &= (np.asarray(part['pid']) != _resolve.PID_NAMES.index('le')) \
            if level == 'particle' else (np.asarray(part['is_le']) == 0)
    r = np.flatnonzero(sel)
    nom, vol, st = _nominal(part, f'{which}_pos_nominal', f'{which}_volume',
                            f'{which}_status')
    return r, pos[r], mom[r, :3], (nom[r], vol[r], st[r])


def _nominal(table, pos, volume, status):
    """pysupera 4.3's nominal-frame columns of a table; raises without them
    (a label file older than 4.3)."""
    missing = [c for c in (pos, volume, status) if c not in table]
    if missing:
        raise ValueError(
            f"pysupera label file without {missing}: keypoints need the "
            "nominal-frame columns of pysupera format 4.3; re-run pysupera")
    return (np.asarray(table[pos], np.float64).reshape(-1, 3),
            np.asarray(table[volume], np.int64),
            np.asarray(table[status], np.int64))


def build(data, kinds, le_is_stuff=True):
    """The keypoint columns (see the module docstring) of one event, from its
    ``particle`` / ``interaction`` tables. Empty (K = 0) without them."""
    part, inter = data.get('particle'), data.get('interaction')
    pos, t, kind, prt, frg, itr, mom = [], [], [], [], [], [], []
    nom, vol, ok = [], [], []
    if part is not None:
        _resolve.add_vocabulary(data)
        p_inter = np.asarray(part['interaction'])
        for k in kinds:
            if k == 'vertex':
                continue
            level, which = k.split('_')
            r, p, m, (pn, pv, ps) = _object_points(part, which, level,
                                                   le_is_stuff)
            nom.append(pn)
            vol.append(pv)
            ok.append(ps == STATUS_OK)
            pos.append(p[:, :3])
            t.append(p[:, 3] / 1000.0)
            kind.append(np.full(len(r), KINDS.index(k)))
            if level == 'fragment':
                prt.append(np.asarray(part['fragment_instance'])[r])
                frg.append(r)
            else:
                prt.append(r)
                frg.append(np.full(len(r), -1))
            itr.append(p_inter[r] if len(p_inter) else r)
            mom.append(m)
    if 'vertex' in kinds and inter is not None and 'x' in inter:
        n = len(inter['x'])
        pos.append(np.stack([inter['x'], inter['y'], inter['z']], 1).astype(np.float64))
        t.append(np.asarray(inter['time'], np.float64) / 1000.0)
        kind.append(np.full(n, KINDS.index('vertex')))
        prt.append(np.full(n, -1))
        frg.append(np.full(n, -1))
        itr.append(np.arange(n))
        mom.append(np.full((n, 3), np.nan))
        vn, vv, vs = _nominal(inter, 'vertex_nominal', 'vertex_volume',
                              'vertex_status')
        nom.append(vn)
        vol.append(vv)
        ok.append(vs == STATUS_OK)
    cat = lambda xs, shape, dt: (np.concatenate(xs).reshape(shape).astype(dt)
                                 if xs else np.zeros((0,) + shape[1:], dt))
    return {
        'keypoint': cat(pos, (-1, 3), np.float32),
        'keypoint_t0_us': cat(t, (-1, 1), np.float32),
        'keypoint_kind': cat(kind, (-1, 1), np.int32),
        'keypoint_particle': cat(prt, (-1, 1), np.int32),
        'keypoint_fragment': cat(frg, (-1, 1), np.int32),
        'keypoint_interaction': cat(itr, (-1, 1), np.int32),
        'keypoint_mom': cat(mom, (-1, 3), np.float32),
        'keypoint_nominal': cat(nom, (-1, 3), np.float32),
        'keypoint_volume': cat(vol, (-1, 1), np.int32),
        'keypoint_valid': cat(ok, (-1, 1), bool),
    }


def attach(data, cols, host):
    """Put the keypoint columns on ``data[host]`` as its second row-space,
    or, for ``host='keypoint'``, as a part of their own."""
    if host == 'keypoint':
        sub = {k[len('keypoint_'):] if k != 'keypoint' else 'coord': v
               for k, v in cols.items()}
        sub['_roles'] = {'particle': ('label', 'instance_particle', None),
                         'fragment': ('label', 'instance_fragment', None),
                         'interaction': ('label', 'instance_interaction', None)}
        sub['_geometry'] = {'mom': 'direction'}
        data['keypoint'] = sub
        return
    sub = data[host]
    sub.update(cols)
    ok = f'{host}_keypoint_offset'
    roles = sub.setdefault('_roles', {})
    for k in ('keypoint', 'keypoint_t0_us', 'keypoint_kind', 'keypoint_mom',
              'keypoint_nominal', 'keypoint_volume', 'keypoint_valid'):
        roles[k] = ('instance', ok)
    roles['keypoint_particle'] = ('label', 'instance_particle', ok)
    roles['keypoint_fragment'] = ('label', 'instance_fragment', ok)
    roles['keypoint_interaction'] = ('label', 'instance_interaction', ok)
    geo = sub.setdefault('_geometry', {})
    geo.update(keypoint='position', keypoint_mom='direction')
