"""Pixel readout bin centres in the nominal drift frame."""

import numpy as np
import pytest

from pimm_data import pixel_hits_to_mm


def test_pixel_centres():
    common = dict(reference_tick=810, mm_per_tick=0.8, pitch_mm=4.32,
                  y_min_mm=-10, z_min_mm=-20)
    geometry = [dict(common, x_anode_mm=-2160, drift_direction=-1),
                dict(common, x_anode_mm=2160, drift_direction=1)]
    hits = dict(readout_type='pixel', planes=['volume_1_Pixel', 'volume_0_Pixel'],
                plane_id=np.array([[1], [0], [1]]),
                coord=np.array([[0, 1, 810], [0, 1, 810], [0, 1, 809]], np.float32))
    original = hits['coord'].copy()
    xyz = pixel_hits_to_mm(hits, geometry)
    np.testing.assert_allclose(xyz[:, 0], [-2159.6, 2159.6, -2160.4])
    np.testing.assert_allclose(xyz[:, 1:], [[-7.84, -13.52]] * 3)
    np.testing.assert_array_equal(hits['coord'], original)
    hits['plane_id'][0] = -1
    with pytest.raises(ValueError, match='plane index'):
        pixel_hits_to_mm(hits, geometry)


def test_empty_cloud():
    hits = dict(readout_type='pixel', planes=[], plane_id=np.empty((0, 1), int),
                coord=np.empty((0, 3)))
    assert pixel_hits_to_mm(hits, []).shape == (0, 3)
    with pytest.raises(ValueError, match='pixel hits'):
        pixel_hits_to_mm(dict(hits, readout_type='wire'), [])
