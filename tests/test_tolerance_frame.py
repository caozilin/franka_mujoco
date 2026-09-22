from __future__ import annotations

import numpy as np
import pytest

from tasktol.control.task_space.kinematics import KinematicState, PandaKinematics
from tasktol.geometry import (
    apply_action,
    project_rotation_target,
    rotation_error_in_frame,
    rotation_from_tolerance_coordinates,
    rotation_matrix,
    rotation_tolerance_coordinate_jacobian,
    rotation_tolerance_coordinates,
)
from tasktol.tolerance.annotations import box_tolerance_frame
from tasktol.tolerance.frame import (
    TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
    TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
    cycle_tolerance_frame,
)


def run_checks() -> None:
    tolerance = rotation_matrix(np.array((0.31, -0.22, 0.18)))
    # The raised workcell clips commanded Z to [0.68, 1.45] m.
    position = np.array((0.4, -0.1, 0.9))
    action = np.array((0.01, 0.02, -0.03, 0.02, -0.01, 0.03))
    all_active = np.ones(6, dtype=bool)

    # Locking a tolerance frame must not alter an all-constrained command.
    legacy_position, legacy_rotation = apply_action(position, tolerance, action, all_active)
    locked_position, locked_rotation = apply_action(position, tolerance, action, all_active, tolerance_rotation=tolerance)
    assert np.allclose(locked_position, legacy_position, atol=1e-12)
    assert np.allclose(locked_rotation, legacy_rotation, atol=1e-10)

    # Translation remains base-axis aligned while a fixed tolerance rotation
    # removes only the selected rotational components from the target.
    active = np.array((True, False, True, True, False, True))
    filtered_position, filtered_rotation = apply_action(position, tolerance, action, active, tolerance_rotation=tolerance)
    assert np.allclose(filtered_position - position, (0.01, 0.0, -0.03))
    target_coordinates = rotation_tolerance_coordinates(
        filtered_rotation, tolerance, tolerance,
    )
    assert abs(target_coordinates[1]) < 1e-12

    raw_coordinates = np.array((0.11, 0.22, -0.17))
    raw_target = rotation_from_tolerance_coordinates(
        tolerance, tolerance, raw_coordinates,
    )
    projected = project_rotation_target(raw_target, tolerance, active[3:])
    assert np.allclose(
        rotation_tolerance_coordinates(projected, tolerance, tolerance),
        (0.11, 0.0, -0.17),
        atol=1e-10,
    )

    # Both the UI tolerance readout and the maintained optimizer use the same fixed-frame
    # actual-minus-target XYZ/RPY coordinates; position error stays in base XYZ.
    tolerated = np.array((0.04, -0.12, 0.07))
    actual = rotation_from_tolerance_coordinates(
        tolerance, tolerance, tolerated,
    )
    assert np.allclose(rotation_error_in_frame(actual, tolerance, tolerance), tolerated, atol=1e-10)
    state = KinematicState(position + np.array((0.03, -0.02, 0.01)), actual, np.zeros((6, 7)), None, None)
    error = PandaKinematics.pose_error(state, position, tolerance, tolerance)
    assert np.allclose(error[:3], (0.03, -0.02, 0.01), atol=1e-12)
    assert np.allclose(error[3:], tolerated, atol=1e-10)


def test_fixed_xyz_tolerance_frame_checks() -> None:
    run_checks()


def test_mask_011_keeps_end_effector_y_horizontal() -> None:
    """With roll locked, pitch/yaw cannot tilt EE-y out of the F xy-plane."""
    frame = rotation_matrix(np.array((0.0, 0.0, 0.63)))
    # Typical top grasp: target EE-y agrees with F-y while EE-z points opposite
    # F-z. The target and tolerance-frame matrices therefore need not match.
    target = frame @ np.diag((-1.0, 1.0, -1.0))
    for pitch in np.radians((-35.0, -15.0, 0.0, 20.0, 40.0)):
        for yaw in np.radians((-70.0, -25.0, 0.0, 30.0, 75.0)):
            orientation = rotation_from_tolerance_coordinates(
                target, frame, np.array((0.0, pitch, yaw)),
            )
            assert abs(float(orientation[:, 1] @ frame[:, 2])) < 1e-12


def test_fixed_xyz_coordinate_jacobian_matches_world_rate_difference() -> None:
    frame = rotation_matrix(np.array((0.31, -0.22, 0.18)))
    target = rotation_matrix(np.array((-0.17, 0.09, 0.26)))
    coordinates = np.array((0.28, -0.34, 0.41))
    actual = rotation_from_tolerance_coordinates(target, frame, coordinates)
    angular_world = np.array((
        (0.4, -0.1, 0.3, 0.2),
        (-0.2, 0.5, 0.1, -0.3),
        (0.3, 0.2, -0.4, 0.6),
    ))
    analytic = rotation_tolerance_coordinate_jacobian(
        actual, target, frame, angular_world,
    )
    epsilon = 1e-7
    numeric = np.empty_like(analytic)
    for column in range(angular_world.shape[1]):
        perturbed = (
            rotation_matrix(epsilon * angular_world[:, column]) @ actual
        )
        numeric[:, column] = (
            rotation_tolerance_coordinates(perturbed, target, frame)
            - coordinates
        ) / epsilon
    np.testing.assert_allclose(analytic, numeric, atol=5e-8)


def test_stage_endpoint_mode_keeps_the_configured_frame() -> None:
    nominal = rotation_matrix(np.radians((12.0, -8.0, 31.0)))
    endpoint = rotation_matrix(np.radians((-5.0, 4.0, -42.0)))

    resolved = cycle_tolerance_frame(
        TOLERANCE_FRAME_MODE_STAGE_ENDPOINT,
        nominal,
        endpoint,
    )

    np.testing.assert_allclose(resolved, endpoint)
    assert resolved is not endpoint


def test_realtime_mode_builds_directly_from_current_nominal_pose() -> None:
    nominal = rotation_matrix(np.radians((18.0, -11.0, 37.0)))
    unrelated_endpoint = rotation_matrix(np.radians((-7.0, 3.0, -51.0)))

    resolved = cycle_tolerance_frame(
        TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
        nominal,
        unrelated_endpoint,
    )

    np.testing.assert_allclose(resolved, box_tolerance_frame(nominal))
    assert not np.allclose(resolved, unrelated_endpoint)


def test_cycle_tolerance_frame_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unknown tolerance-frame mode"):
        cycle_tolerance_frame("switch_mid_task", np.eye(3), np.eye(3))


if __name__ == "__main__":
    run_checks()
    print("Fixed rotational tolerance-frame checks passed")
