import numpy as np

from tasktol.geometry import (
    app_valid_x_bounds,
    rotation_matrix,
    stage_tolerance_coordinates,
    stage_tolerance_rotation,
    tolerance_frame_from_gravity,
)
from tasktol.tolerance.release_state import RotationReleaseState


def test_app_mapping_round_trips_with_body_closing_axis_rotation():
    reference = rotation_matrix(np.array((0.42, -0.28, 0.31)))
    frame, beta, degenerate = tolerance_frame_from_gravity(reference)
    assert not degenerate
    coordinates = np.array((0.11, -0.17, 0.09))
    actual = stage_tolerance_rotation(
        reference, frame, coordinates, phase="pregrasp", beta_rad=beta,
    )
    recovered = stage_tolerance_coordinates(
        actual, reference, frame, phase="pregrasp", beta_rad=beta,
    )
    np.testing.assert_allclose(recovered, coordinates, atol=1.0e-10)


def test_app_y_rotation_preserves_nominal_closing_axis():
    reference = rotation_matrix(np.array((0.1, 0.3, -0.2)))
    frame, beta, _ = tolerance_frame_from_gravity(reference)
    actual = stage_tolerance_rotation(
        reference, frame, np.array((0.0, 0.25, 0.0)), phase="pregrasp", beta_rad=beta,
    )
    np.testing.assert_allclose(actual[:, 1], reference[:, 1], atol=1.0e-12)


def test_exec_mapping_retains_xyz_chart():
    reference = rotation_matrix(np.array((0.2, -0.1, 0.4)))
    frame, _, _ = tolerance_frame_from_gravity(reference)
    coordinates = np.array((-0.08, 0.13, 0.05))
    actual = stage_tolerance_rotation(reference, frame, coordinates, phase="postgrasp")
    recovered = stage_tolerance_coordinates(actual, reference, frame, phase="postgrasp")
    np.testing.assert_allclose(recovered, coordinates, atol=1.0e-10)


def test_gravity_frame_reports_vertical_closing_axis():
    reference = rotation_matrix(np.array((np.pi / 2.0, 0.0, 0.0)))
    _, _, degenerate = tolerance_frame_from_gravity(reference)
    assert degenerate


def test_app_x_valid_domain_is_shifted_by_closure_tilt():
    lower, upper = app_valid_x_bounds(0.3, 1.0e-6)
    np.testing.assert_allclose((lower, upper), (-np.pi / 2.0 + 1.0e-6 - 0.3,
                                                 np.pi / 2.0 - 1.0e-6 - 0.3))
    assert lower < 0.0 < upper


def test_app_release_snapshot_uses_nominal_stage_reference():
    nominal = rotation_matrix(np.array((0.2, -0.1, 0.3)))
    optimized = stage_tolerance_rotation(
        nominal,
        tolerance_frame_from_gravity(nominal)[0],
        np.array((0.0, 0.2, 0.0)),
        phase="pregrasp",
        beta_rad=tolerance_frame_from_gravity(nominal)[1],
    )
    state = RotationReleaseState()
    state.begin_stage(
        "pre", optimized_rotation=optimized, nominal_rotation=nominal,
        phase="pregrasp",
    )
    step = state.prepare_cycle(
        nominal, tolerance_frame_from_gravity(nominal)[0],
        np.array((False, True, False)),
        np.array((0.0, -0.3, 0.0)), np.array((0.0, 0.3, 0.0)),
        phase="pregrasp",
    )
    np.testing.assert_allclose(step.stage_reference_rotation(), nominal)
    np.testing.assert_allclose(
        step.stage_relative_coordinates(optimized), (0.0, 0.2, 0.0), atol=1.0e-10,
    )


def test_app_nominal_motion_preserves_body_spin_and_closing_direction():
    release = RotationReleaseState()
    spin = rotation_matrix(np.radians((0., 20., 0.)))
    release.begin_stage("app", optimized_rotation=spin, nominal_rotation=np.eye(3))
    advanced = rotation_matrix(np.radians((4.5, 0., 0.)))
    frame, _, _ = tolerance_frame_from_gravity(advanced)
    step = release.prepare_cycle(advanced, frame, np.ones(3, bool), -np.ones(3), np.ones(3))
    np.testing.assert_allclose(step.carried_rotation[:, 1], advanced[:, 1], atol=1e-12)
    np.testing.assert_allclose(step.release_loss_baseline, np.radians((0., 20., 0.)), atol=1e-12)


def test_vertical_app_strict_cycle_has_finite_zero_residual():
    vertical = rotation_matrix(np.array((np.pi / 2, 0., 0.)))
    release = RotationReleaseState()
    release.begin_stage("app", optimized_rotation=vertical, nominal_rotation=vertical)
    step = release.prepare_cycle(vertical, np.eye(3), np.zeros(3, bool), np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(step.incremental_release_coordinates(vertical), 0., atol=1e-12)
    assert np.all(np.isfinite(step.coordinate_jacobian(vertical, np.eye(3))))
