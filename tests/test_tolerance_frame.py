from __future__ import annotations

import numpy as np

from tasktol.control.ranged_ik.kinematics import KinematicState, PandaKinematics
from tasktol.geometry import apply_action, project_rotation_target, rotation_error_in_frame, rotation_matrix, rotation_vector


def run_checks() -> None:
    tolerance = rotation_matrix(np.array((0.31, -0.22, 0.18)))
    # The raised workcell clips commanded Z to [0.68, 1.45] m.
    position = np.array((0.4, -0.1, 0.9))
    action = np.array((0.01, 0.02, -0.03, 0.02, -0.01, 0.03))
    all_active = np.ones(6, dtype=bool)

    # Locking a tolerance frame must not alter an all-constrained command.
    legacy_position, legacy_rotation = apply_action(position, tolerance, action, all_active, rotation_in_base=False)
    locked_position, locked_rotation = apply_action(position, tolerance, action, all_active, rotation_in_base=False, tolerance_rotation=tolerance)
    assert np.allclose(locked_position, legacy_position, atol=1e-12)
    assert np.allclose(locked_rotation, legacy_rotation, atol=1e-10)

    # Translation remains base-axis aligned while a fixed tolerance rotation
    # removes only the selected rotational components from the target.
    active = np.array((True, False, True, True, False, True))
    filtered_position, filtered_rotation = apply_action(position, tolerance, action, active, rotation_in_base=True, tolerance_rotation=tolerance)
    assert np.allclose(filtered_position - position, (0.01, 0.0, -0.03))
    target_coordinates = rotation_vector(tolerance.T @ filtered_rotation)
    assert abs(target_coordinates[1]) < 1e-12

    raw_target = tolerance @ rotation_matrix(np.array((0.11, 0.22, -0.17)))
    projected = project_rotation_target(raw_target, tolerance, active[3:])
    assert np.allclose(rotation_vector(tolerance.T @ projected), (0.11, 0.0, -0.17), atol=1e-10)

    # Both the UI tolerance readout and RangedIK use the same fixed-frame
    # actual-minus-target rotation vector; position error stays in base XYZ.
    tolerated = np.array((0.04, -0.12, 0.07))
    actual = tolerance @ rotation_matrix(tolerated)
    assert np.allclose(rotation_error_in_frame(actual, tolerance, tolerance), tolerated, atol=1e-10)
    state = KinematicState(position + np.array((0.03, -0.02, 0.01)), actual, np.zeros((6, 7)), None, None)
    error = PandaKinematics.pose_error(state, position, tolerance, tolerance)
    assert np.allclose(error[:3], (0.03, -0.02, 0.01), atol=1e-12)
    assert np.allclose(error[3:], tolerated, atol=1e-10)


if __name__ == "__main__":
    run_checks()
    print("Fixed rotational tolerance-frame checks passed")
