"""A carry-coordinate budget is not a consecutive-orientation budget."""

import numpy as np

from benchmark_coordinate_vs_actual_rotation import angle_deg, geometric_examples
from tasktol.geometry import rotation_from_tolerance_coordinates


def test_frame_and_contraction_can_cancel_in_actual_orientation_step():
    result = geometric_examples()
    assert result['minimum_closing_vertical_angle_deg'] > 45.
    assert result['previous_closing_vertical_angle_deg'] > 45.
    assert abs(result['nominal_step_deg'] - 4.5) < 1.e-9
    row = next(r for r in result['examples'] if r['latest_y_deg'] == 25.)
    direct = row['modes']['direct_latest']
    assert direct['latest_box_violation_deg'] < 1.e-8
    assert direct['max_carry_coordinate_change_deg'] > 4.5
    assert direct['closing_vertical_angle_deg'] > 45.
    assert direct['actual_so3_step_deg'] < 4.5
    assert direct['actual_max_rotation_vector_component_deg'] < 4.5
    assert row['modes']['coordinate_governor']['latest_box_violation_deg'] > .29


def test_small_carry_coordinate_changes_can_still_exceed_actual_step_budget():
    before = rotation_from_tolerance_coordinates(np.eye(3), np.eye(3), np.radians((30., 30., 0.)))
    after = rotation_from_tolerance_coordinates(np.eye(3), np.eye(3), np.radians((25.5, 25.5, 0.)))
    assert angle_deg(after, before) > 4.5
