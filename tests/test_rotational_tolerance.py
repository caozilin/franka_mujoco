from __future__ import annotations

import itertools

import numpy as np

from tasktol.control.ranged_ik.types import TaskKind
from tasktol.geometry import (
    fixed_xyz_rotation_angles,
    rotation_from_tolerance_coordinates,
    rotation_matrix,
    rotation_tolerance_coordinates,
)
from tasktol.tolerance.projection import (
    projected_release_target,
    stage_handoff_target,
)
from tasktol.tolerance.state import (
    counterfactual_release_target,
    DEFAULT_STAGE_LIMITS_DEG,
    DEFAULT_STAGE_RANGED,
    RotationalToleranceState,
)


def run_checks() -> None:
    frame = rotation_matrix(np.array((0.31, -0.22, 0.18)))
    state = RotationalToleranceState(target=frame, frame=frame)

    assert np.array_equal(DEFAULT_STAGE_RANGED[0], (False, False, False))
    assert np.array_equal(DEFAULT_STAGE_RANGED[1], (False, False, False))
    assert np.array_equal(DEFAULT_STAGE_RANGED[2], (False, False, False))
    assert np.array_equal(DEFAULT_STAGE_RANGED[3], (False, False, False))
    assert np.allclose(DEFAULT_STAGE_LIMITS_DEG, np.tile((30.0, 30.0, 30.0), (4, 1)))

    assert all(state.task(axis, frame).kind is TaskKind.SPECIFIC for axis in range(3))
    state.ranged[:] = (True, False, True)
    assert state.task(0, frame).kind is TaskKind.FLAT_RANGE
    assert np.isclose(state.task(0, frame).lower, -state.limits[0])
    assert np.isclose(state.task(0, frame).upper, state.limits[0])
    assert state.task(1, frame).kind is TaskKind.SPECIFIC
    np.testing.assert_allclose(
        state.task(1, frame).absolute_rotation_reference, state.target,
    )
    assert np.isclose(state.task(1, frame).goal, 0.0)
    assert np.isclose(state.task(2, frame).upper, state.limits[2])

    state.limits[:] = np.inf
    state.negative_limits[:] = np.inf
    state.positive_limits[:] = np.inf
    state.ranged[:] = True
    assert all(
        state.task(axis, frame).kind is TaskKind.FREE
        for axis in range(3)
    )
    state.limits[:] = np.radians((30.0, 30.0, 30.0))
    state.negative_limits[:] = state.limits
    state.positive_limits[:] = state.limits

    # Grasp and Release close all tolerance. Post-grasp owns released bounds.
    assert not np.any(DEFAULT_STAGE_RANGED[1])
    assert not np.any(DEFAULT_STAGE_RANGED[3])
    for strict_stage in (1, 3):
        state.active_stage = strict_stage
        state.ranged[:] = True
        assert all(
            state.task(axis, frame).kind is TaskKind.SPECIFIC
            for axis in range(3)
        )
    state.active_stage = 0
    state.ranged[:] = True
    state.limits = np.radians(np.array((12.0, 18.0, 27.0)))
    assert all(state.task(axis, frame).kind is TaskKind.FLAT_RANGE for axis in range(3))
    assert all(np.isclose(state.task(axis, frame).upper, state.limits[axis]) for axis in range(3))

    # Every runtime increment is expressed in base and left-multiplied.
    target = rotation_from_tolerance_coordinates(
        frame, frame, np.array((0.04, -0.03, 0.02)),
    )
    action = np.array((0.012, -0.017, 0.021))
    updated = state.apply_increment(target, action)
    expected = rotation_matrix(action) @ target
    assert np.allclose(updated, expected, atol=1e-10)

    target_error = np.array((0.12, -0.09, 0.07))
    # Construct the actual orientation from ordered XYZ/RPY coordinates in the
    # fixed stage frame. The state must recover those exact coordinates even
    # though neither target nor tolerance frame is world-aligned.
    current = rotation_from_tolerance_coordinates(
        target, frame, target_error,
    )
    assert np.allclose(state.error(current, target), target_error, atol=1e-10)
    positive_target = rotation_from_tolerance_coordinates(
        frame, frame, np.array((0.0, 0.0, 0.10)),
    )
    positive_target_error = state.target_error(frame, positive_target)
    assert positive_target_error[2] > 0.0

    # Specific/Ranged mode changes never redefine the nominal command target.
    optimized = rotation_from_tolerance_coordinates(
        frame, frame, np.array((0.20, -0.14, 0.11)),
    )
    old_target = rotation_from_tolerance_coordinates(
        frame, frame, np.array((-0.08, 0.06, -0.04)),
    )
    state.ranged[:] = True
    reconciled = state.reconcile_modes(
        old_target,
        active_rotations=np.array((True, False, False)),
        toggled_axes=(0,),
    )
    error = state.error(optimized, reconciled)
    assert np.allclose(reconciled, old_target, atol=1e-12)
    assert np.linalg.norm(error) > 1e-3
    assert np.array_equal(state.ranged, (False, True, True))

    # Recovering all three axes changes only the task modes. Any outstanding
    # error remains visible and is corrected toward the same nominal target.
    reconciled = state.reconcile_modes(
        reconciled,
        active_rotations=np.ones(3, dtype=bool),
        toggled_axes=(1, 2),
    )
    assert np.allclose(reconciled, old_target, atol=1e-12)
    assert np.linalg.norm(state.error(optimized, reconciled)) > 1e-3

    # Counterfactual tolerance is an instantaneous offset from the current
    # planned pose, never a product of offsets accumulated over earlier steps.
    release = rotation_matrix(np.array((0.05, -0.03, 0.02)))
    planned_next = old_target @ rotation_matrix(
        np.array((0.01, 0.02, -0.01)),
    )
    released_now, release_vector = counterfactual_release_target(
        old_target, release @ old_target, old_target, frame,
    )
    released_next, next_release_vector = counterfactual_release_target(
        planned_next,
        release @ planned_next,
        planned_next,
        frame,
    )
    np.testing.assert_allclose(released_now, release @ old_target)
    np.testing.assert_allclose(released_next, release @ planned_next)
    np.testing.assert_allclose(next_release_vector, release_vector)

    # A full-space controller's optimized pose is reduced to released-axis
    # motion before handoff. Hard-axis residuals must never enter the new goal.
    mixed_release = np.array((0.05, -0.03, 0.02))
    optimized = rotation_from_tolerance_coordinates(
        planned_next, frame, mixed_release,
    )
    projected, projected_vector = projected_release_target(
        planned_next,
        optimized,
        frame,
        np.array((True, False, True)),
    )
    expected_release = np.array((0.05, 0.0, 0.02))
    np.testing.assert_allclose(projected_vector, expected_release, atol=1e-10)
    np.testing.assert_allclose(
        projected,
        rotation_from_tolerance_coordinates(
            planned_next, frame, expected_release,
        ),
        atol=1e-10,
    )
    bounded, bounded_vector = projected_release_target(
        planned_next,
        optimized,
        frame,
        np.array((True, False, True)),
        np.array((-0.02, -np.inf, -0.01)),
        np.array((0.03, np.inf, 0.01)),
    )
    bounded_release = np.array((0.03, 0.0, 0.01))
    np.testing.assert_allclose(
        bounded_vector, bounded_release, atol=1e-10,
    )
    np.testing.assert_allclose(
        bounded,
        rotation_from_tolerance_coordinates(
            planned_next, frame, bounded_release,
        ),
        atol=1e-10,
    )

    # A Ranged -> Specific handoff merges the last instantaneous target once
    # into the sole action target, preventing a return to the planned branch.
    handed_off = stage_handoff_target(
        planned_next,
        released_next,
        np.array((False, True, False)),
        stage_changed=True,
    )
    np.testing.assert_allclose(handed_off, released_next)
    following_increment = rotation_matrix(np.array((0.01, 0.0, -0.02)))
    np.testing.assert_allclose(
        handed_off @ following_increment,
        released_next @ following_increment,
    )
    untouched = stage_handoff_target(
        planned_next,
        released_next,
        np.zeros(3, dtype=bool),
        stage_changed=True,
    )
    np.testing.assert_allclose(untouched, planned_next)

    # The projected expected orientation relative to the fixed stage centre
    # determines the next candidate interval. No measured pose is involved.
    state.ranged[:] = True
    state.limits = np.radians(np.array((30.0, 30.0, 45.0)))
    expected = rotation_from_tolerance_coordinates(
        frame, frame, np.array((0.20, 0.0, 0.0)),
    )
    task = state.task(0, expected, expected, expected)
    assert np.isclose(task.absolute_lower, -state.limits[0])
    assert np.isclose(task.absolute_upper, state.limits[0])
    assert np.isclose(task.instantaneous_release_goal, 0.0, atol=1e-12)
    expected = rotation_from_tolerance_coordinates(
        frame, frame, np.array((0.60, 0.0, 0.0)),
    )
    task = state.task(0, expected, expected, expected)
    assert np.isclose(task.absolute_lower, -state.limits[0])
    assert np.isclose(task.absolute_upper, 0.60)

    # Fixed-stage OUT and the RangedIK nominal-error interval must describe
    # the same physical boundary even after the VLA nominal target has moved.
    # An outward VLA increment is clipped to holding the current OUT pose.
    identity_state = RotationalToleranceState(
        target=np.eye(3), frame=np.eye(3),
    )
    identity_state.ranged[:] = True
    identity_state.limits[:] = 0.30
    outside_expected = rotation_matrix(np.array((0.0, 0.0, -0.40)))
    identity_state._instant_action[0, 2] = -0.10
    outside_task = identity_state.task(
        2, outside_expected, outside_expected, outside_expected,
    )
    assert np.isclose(outside_task.absolute_lower, -0.40)
    assert np.isclose(outside_task.absolute_upper, 0.30)
    assert np.isclose(
        outside_task.instantaneous_release_goal, 0.0, atol=1e-12,
    )
    assert outside_task.instantaneous_activity == 1.0
    assert outside_task.preference_weight == 1.0

    # OUT makes tolerance release one-sided, but it must never consume the
    # nominal command itself. A scripted action simulates the same VLA action
    # used as the nominal command, so it advances the strong release reference
    # by exactly that step instead of pinning the measured Rz pose.
    identity_state.reset_intent()
    nominal_step = np.array((0.0, 0.0, 0.05))
    identity_state.update_intent(
        nominal_step,
        dt=0.1,
    )
    advanced_expected = rotation_matrix(nominal_step) @ outside_expected
    advancing_task = identity_state.task(
        2,
        advanced_expected,
        advanced_expected,
        advanced_expected,
    )
    assert np.isclose(
        advancing_task.instantaneous_release_goal, 0.0, atol=1e-12,
    )
    assert advancing_task.instantaneous_activity == 1.0
    assert advancing_task.preference_weight == 1.0
    # Holding the projected expectation is admissible; only inward motion is
    # available while it remains outside the fixed-stage tolerance.
    assert advancing_task.absolute_lower < 0.0
    assert np.isclose(advancing_task.absolute_upper, 0.30)

    # Each stage frame evaluates the same measured pose in its own coordinates.
    state.configure_stage(2, frame, frame, state.limits)
    assert np.allclose(state.actual_tolerance(frame), np.zeros(3))
    state.configure_stage(0, frame, frame, state.limits)
    assert np.allclose(state.actual_tolerance(frame), np.zeros(3))
    changed_frame = rotation_matrix(np.array((0.01, 0.0, 0.0))) @ frame
    state.configure_stage(0, frame, changed_frame, state.limits)
    assert np.allclose(state.actual_tolerance(frame), np.zeros(3), atol=1e-10)

    # Target and coordinate frame are independent: changing only the target
    # moves the zero-error orientation but retains the same component axes.
    independent_target = rotation_matrix(np.array((-0.09, 0.07, 0.04))) @ frame
    state.configure_stage(0, independent_target, changed_frame, state.limits)
    assert np.allclose(state.actual_tolerance(independent_target), np.zeros(3), atol=1e-10)
    expected_old_error = state.error(frame, independent_target)
    assert np.allclose(state.actual_tolerance(frame), expected_old_error, atol=1e-10)

    # Sustained coherent VLA input progressively restores a preferred target
    # inside an otherwise equally-valid range.
    state.reset_intent()
    state.configure_stage(2, frame, frame, state.limits)
    state.ranged[:] = True
    full_step_in_world = state.frame @ np.array((np.radians(4.5), 0.0, 0.0))
    initial_weight = state.task(0, optimized).preference_weight
    for _ in range(8):
        state.update_intent(full_step_in_world, dt=0.1)
    coherent_weight = state.task(0, optimized).preference_weight
    assert initial_weight == 0.0
    assert coherent_weight > 0.75
    assert state.task(1, optimized).preference_weight == 0.0

    # Long zero output releases the preference gradually and leaves the range
    # available to the remaining optimisation objectives.
    for _ in range(30):
        state.update_intent(np.zeros(3), dt=0.1)
    assert state.task(0, optimized).preference_weight < 0.10

    # Alternating directions retain only the weak instantaneous response and
    # never acquire the strong coherent-intent weight above.
    state.reset_intent()
    for tick in range(12):
        state.update_intent(
            full_step_in_world * (1.0 if tick % 2 == 0 else -1.0),
            dt=0.1,
        )
    assert state.task(0, optimized).preference_weight < 0.35

    # Intent memories are stage-local, so switching stages cannot inherit a
    # stale strong direction from the other stage.
    stage_two_weight = state.task(0, optimized).preference_weight
    state.active_stage = 0
    assert state.task(0, optimized).preference_weight < stage_two_weight

    # The post-grasp stage owns a third independent target/frame and intent
    # memory rather than aliasing the grasp/release stage.
    post_target = rotation_matrix(np.array((0.06, -0.04, 0.03))) @ frame
    post_frame = rotation_matrix(np.array((-0.02, 0.01, 0.05))) @ frame
    state.configure_stage(2, post_target, post_frame, state.limits)
    assert state.active_stage == 2
    assert np.allclose(state.actual_tolerance(post_target), np.zeros(3), atol=1e-10)
    assert state.task(0, post_target).preference_weight == 0.0

    # Grasp -> Post-grasp captures a fixed coordinate bias. It re-zeros
    # only boundary selection; the configured target itself is untouched.
    postgrasp_actual = rotation_from_tolerance_coordinates(
        post_target, post_frame, np.array((0.16, -0.08, 0.05)),
    )
    state.active_stage = 1
    state.configure_stage(2, post_target, post_frame, state.limits)
    state.handle_phase_transition(1, 2, postgrasp_actual)
    captured = state.postgrasp_error_bias
    assert state.postgrasp_bias_active
    assert np.allclose(captured, state.actual_tolerance(postgrasp_actual), atol=1e-10)
    assert np.allclose(state.boundary_tolerance(postgrasp_actual), np.zeros(3), atol=1e-10)
    assert np.allclose(
        state.bias_adjusted_target_error(postgrasp_actual),
        np.zeros(3),
        atol=1e-10,
    )
    assert np.allclose(state.target, post_target, atol=1e-12)
    at_capture = state.task(0, postgrasp_actual)
    assert np.isclose(at_capture.lower, captured[0] - state.limits[0])
    assert np.isclose(at_capture.upper, captured[0] + state.limits[0])
    assert np.isclose(
        at_capture.absolute_lower,
        captured[0] - state.limits[0],
    )
    assert np.isclose(
        at_capture.absolute_upper,
        captured[0] + state.limits[0],
    )

    # The offset is latched for this grasp; a phase-classifier bounce cannot
    # redefine it every 100 ms and create reference drift.
    later_actual = rotation_from_tolerance_coordinates(
        post_target, post_frame, np.array((0.25, -0.03, 0.01)),
    )
    state.active_stage = 1
    state.configure_stage(2, post_target, post_frame, state.limits)
    state.handle_phase_transition(1, 2, later_actual)
    assert np.allclose(state.postgrasp_error_bias, captured, atol=1e-12)
    assert np.allclose(
        state.boundary_tolerance(later_actual),
        state.actual_tolerance(later_actual) - captured,
        atol=1e-10,
    )
    assert np.allclose(
        state.bias_adjusted_target_error(later_actual),
        captured - state.actual_tolerance(later_actual),
        atol=1e-10,
    )

    beyond_coordinates = captured + np.array((
        state.limits[0] + 0.02, 0.0, 0.0,
    ))
    beyond_positive = rotation_from_tolerance_coordinates(
        post_target, post_frame, beyond_coordinates,
    )
    positive_task = state.task(0, beyond_positive)
    assert np.isclose(
        positive_task.lower, captured[0] - state.limits[0],
    )
    assert np.isclose(positive_task.upper, beyond_coordinates[0])

    # Release retains the bias; only Release -> Pre-grasp clears it.
    state.active_stage = 3
    state.handle_phase_transition(2, 3, frame)
    assert np.allclose(state.postgrasp_error_bias, captured, atol=1e-12)
    state.configure_stage(0, frame, frame, state.limits)
    state.handle_phase_transition(3, 0, frame)
    assert not state.postgrasp_bias_active
    assert np.allclose(state.postgrasp_error_bias, np.zeros(3))


def test_rotational_tolerance_state_checks() -> None:
    run_checks()


def test_release_error_from_rotations_uses_cumulative_nominal_reference_and_bias() -> None:
    frame = rotation_matrix(np.array((0.31, -0.22, 0.18)))
    state = RotationalToleranceState(target=frame, frame=frame)
    state.active_stage = 2

    nominal_reference = rotation_matrix(np.array((0.09, -0.04, 0.06)))
    optimized_bias = nominal_reference @ rotation_matrix(
        np.array((0.02, -0.01, 0.03)),
    )
    state.set_postgrasp_release_bias(optimized_bias, nominal_reference)
    optimized_later = nominal_reference @ rotation_matrix(
        np.array((0.05, -0.02, 0.01)),
    )
    expected_release = (
        fixed_xyz_rotation_angles(nominal_reference.T @ optimized_later)
        - state.postgrasp_error_bias
    )
    np.testing.assert_allclose(
        state.release_error_from_rotations(
            optimized_later, nominal_reference,
        ),
        expected_release,
        atol=1e-10,
    )


def test_release_projection_uses_one_formula_for_all_eight_masks() -> None:
    frame = rotation_matrix(np.array((0.31, -0.24, 0.17)))
    reference = rotation_matrix(np.array((-0.22, 0.09, 0.14)))
    planned_coordinates = np.array((0.12, -0.08, 0.06))
    optimized_coordinates = np.array((0.43, -0.36, 0.28))
    planned = rotation_from_tolerance_coordinates(
        reference, frame, planned_coordinates,
    )
    optimized = rotation_from_tolerance_coordinates(
        reference, frame, optimized_coordinates,
    )

    for values in itertools.product((False, True), repeat=3):
        mask = np.asarray(values, dtype=bool)
        projected, release = projected_release_target(
            planned,
            optimized,
            frame,
            mask,
            reference_rotation=reference,
        )
        expected = np.where(mask, optimized_coordinates, planned_coordinates)
        np.testing.assert_allclose(
            rotation_tolerance_coordinates(projected, reference, frame),
            expected,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            release,
            expected - planned_coordinates,
            atol=1e-10,
        )


def test_runtime_tasks_use_one_fixed_stage_chart_for_all_eight_masks() -> None:
    frame = rotation_matrix(np.array((0.31, -0.24, 0.17)))
    stage_target = rotation_matrix(np.array((-0.22, 0.09, 0.14)))
    planned_coordinates = np.array((0.12, -0.08, 0.06))
    planned = rotation_from_tolerance_coordinates(
        stage_target, frame, planned_coordinates,
    )

    for values in itertools.product((False, True), repeat=3):
        mask = np.asarray(values, dtype=bool)
        state = RotationalToleranceState(
            target=stage_target,
            frame=frame,
            ranged=mask,
        )
        tasks = tuple(state.task(axis, planned, planned, planned) for axis in range(3))
        if not np.any(mask):
            assert all(task.absolute_rotation_reference is None for task in tasks)
            assert all(task.kind is TaskKind.SPECIFIC for task in tasks)
            continue
        for axis, task in enumerate(tasks):
            np.testing.assert_allclose(
                task.absolute_rotation_reference, stage_target, atol=1e-12,
            )
            if mask[axis]:
                assert task.kind is TaskKind.FLAT_RANGE
            else:
                assert task.kind is TaskKind.SPECIFIC
                assert np.isclose(task.goal, planned_coordinates[axis])


def test_mask_011_releases_only_euler_pitch_and_yaw_delta() -> None:
    frame = rotation_matrix(np.array((0.0, 0.0, 0.47)))
    stage_target = frame @ np.diag((-1.0, 1.0, -1.0))
    raw_planned = rotation_from_tolerance_coordinates(
        stage_target,
        frame,
        np.radians((18.0, 30.0, 42.0)),
    )
    optimized = rotation_from_tolerance_coordinates(
        stage_target,
        frame,
        np.radians((13.0, 30.0, 42.0)),
    )
    projected, _ = projected_release_target(
        raw_planned,
        optimized,
        frame,
        np.array((False, True, True)),
        reference_rotation=stage_target,
    )
    coordinates = rotation_tolerance_coordinates(
        projected, stage_target, frame,
    )
    np.testing.assert_allclose(
        np.degrees(coordinates), (18.0, 30.0, 42.0), atol=1e-9,
    )




if __name__ == "__main__":
    run_checks()
    print("Rotational equal-goal ranged-task checks passed")
