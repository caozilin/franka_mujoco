import numpy as np
import pytest
from tasktol.data.libero_annotation.recorded_geometry import RecordedGeometry


def test_recorded_floor_is_not_replaced_with_arbitrary_finite_table():
    xml = '<mujoco><worldbody><body name="floor" pos="0 0 .12"><geom name="floor" type="plane" size="3 3 .125"/></body></worldbody></mujoco>'
    support = RecordedGeometry(xml).tabletop(np.array([0.]))
    assert support['height_m'] == .12
    assert support['geometry_type'] == 'plane'
    assert support['xy_lower_m'] is None and support['xy_upper_m'] is None
    assert support['xy_domain'] == 'infinite as recorded plane'


def test_box_table_takes_precedence_over_floor_and_keeps_xy_bounds():
    xml = '<mujoco><worldbody><body name="floor"><geom type="plane"/></body><body name="table" pos=".1 .2 .8"><geom type="box" size=".5 .6 .025"/></body></worldbody></mujoco>'
    support = RecordedGeometry(xml).tabletop(np.array([0.]))
    assert support['height_m'] == pytest.approx(.825)
    np.testing.assert_allclose(support['xy_lower_m'], [-.4,-.4])
    np.testing.assert_allclose(support['xy_upper_m'], [.6,.8])


def test_inclined_or_disabled_floor_cannot_silently_become_table():
    for attributes in ['quat=".9238795 .3826834 0 0"', '']:
        disabled = '' if attributes else 'contype="0" conaffinity="0"'
        xml = f'<mujoco><worldbody><body name="floor" {attributes}><geom type="plane" {disabled}/></body></worldbody></mujoco>'
        with pytest.raises(ValueError):
            RecordedGeometry(xml).tabletop(np.array([0.]))
