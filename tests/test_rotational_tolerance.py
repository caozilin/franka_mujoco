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

    assert all(state.task(axis).kind is TaskKind.SPECIFIC for axis in range(3))
    state.ranged[:] = (True, False, True)
    assert state.task(0).kind is TaskKind.FLAT_RANGE
    assert np.isclose(state.task(0).lower, -state.limits[0])
    assert np.isclose(state.task(0).upper, state.limits[0])
    assert state.task(1).kind is TaskKind.SPECIFIC
    assert state.task(1).absolute_rotation_reference is None
    assert np.isclose(state.task(1).goal, 0.0)
    assert np.isclose(state.task(2).upper, state.limits[2])

    state.limits[:] = np.inf
    state.negative_limits[:] = np.inf
    state.positive_limits[:] = np.inf
    state.ranged[:] = True
    assert all(
        state.task(axis).kind is TaskKind.FREE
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
            state.task(axis).kind is TaskKind.SPECIFIC
            for axis in range(3)
        )
    state.active_stage = 0
    state.ranged[:] = True
    state.limits = np.radians(np.array((12.0, 18.0, 27.0)))
    assert all(state.task(axis).kind is TaskKind.FLAT_RANGE for axis in range(3))
    assert all(np.isclose(state.task(axis).upper, state.limits[axis]) for axis in range(3))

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

    # Released tasks expose only the current stage-relative interval.
    state.ranged[:] = True
    state.limits = np.radians(np.array((30.0, 30.0, 45.0)))
    task = state.task(0)
    assert np.isclose(task.lower, -state.limits[0])
    assert np.isclose(task.upper, state.limits[0])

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
    outside_task = identity_state.task(2)
    assert np.isclose(outside_task.lower, -identity_state.limits[2])
    assert np.isclose(outside_task.upper, identity_state.limits[2])

    # Nominal actions do not change the task interval itself.
    identity_state.reset_intent()
    nominal_step = np.array((0.0, 0.0, 0.05))
    identity_state.update_intent(
        nominal_step,
        dt=0.1,
    )
    advanced_expected = rotation_matrix(nominal_step) @ outside_expected
    advancing_task = identity_state.task(2)
    # Holding the projected expectation is admissible; only inward motion is
    # available while it remains outside the fixed-stage tolerance.
    assert np.isclose(advancing_task.lower, -identity_state.limits[2])
    assert np.isclose(advancing_task.upper, identity_state.limits[2])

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
    initial_weight = state.task(0).preference_weight
    for _ in range(8):
        state.update_intent(full_step_in_world, dt=0.1)
    coherent_weight = state.task(0).preference_weight
    assert initial_weight == 0.0
    assert coherent_weight > 0.75
    assert state.task(1).preference_weight == 0.0

    # Long zero output releases the preference gradually and leaves the range
    # available to the remaining optimisation objectives.
    for _ in range(30):
        state.update_intent(np.zeros(3), dt=0.1)
    assert state.task(0).preference_weight < 0.10

    # Alternating directions retain only the weak instantaneous response and
    # never acquire the strong coherent-intent weight above.
    state.reset_intent()
    for tick in range(12):
        state.update_intent(
            full_step_in_world * (1.0 if tick % 2 == 0 else -1.0),
            dt=0.1,
        )
    assert state.task(0).preference_weight < 0.35

    # Intent memories are stage-local, so switching stages cannot inherit a
    # stale strong direction from the other stage.
    stage_two_weight = state.task(0).preference_weight
    state.active_stage = 0
    assert state.task(0).preference_weight < stage_two_weight

    # The post-grasp stage owns a third independent target/frame and intent
    # memory rather than aliasing the grasp/release stage.
    post_target = rotation_matrix(np.array((0.06, -0.04, 0.03))) @ frame
    post_frame = rotation_matrix(np.array((-0.02, 0.01, 0.05))) @ frame
    state.configure_stage(2, post_target, post_frame, state.limits)
    assert state.active_stage == 2
    assert np.allclose(state.actual_tolerance(post_target), np.zeros(3), atol=1e-10)
    assert state.task(0).preference_weight == 0.0

    # A frame-only update is a normal outer-cycle chart update. It must not
    # reset stage-local intent or reinterpret the stage as a lifecycle handoff.
    state.ranged[:] = True
    state.update_intent(full_step_in_world, dt=0.1)
    weight_before_frame_update = state.task(0).preference_weight
    raw_frame_update = rotation_matrix(np.array((0.0, 0.03, -0.02))) @ post_frame
    accepted_frame = state.update_tolerance_frame(raw_frame_update)
    assert state.active_stage == 2
    assert np.allclose(state.frame, accepted_frame)
    assert state.task(0).preference_weight == weight_before_frame_update


def test_rotational_tolerance_state_checks() -> None:
    run_checks()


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
        expected = np.where(mask, optimized_coordinates, 0.0)
        np.testing.assert_allclose(
            rotation_tolerance_coordinates(projected, reference, frame),
            expected,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            release,
            expected,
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
        tasks = tuple(state.task(axis) for axis in range(3))
        if not np.any(mask):
            assert all(task.absolute_rotation_reference is None for task in tasks)
            assert all(task.kind is TaskKind.SPECIFIC for task in tasks)
            continue
        for axis, task in enumerate(tasks):
            assert task.absolute_rotation_reference is None
            if mask[axis]:
                assert task.kind is TaskKind.FLAT_RANGE
            else:
                assert task.kind is TaskKind.SPECIFIC
                assert np.isclose(task.goal, 0.0)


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
        np.degrees(coordinates), (0.0, 30.0, 42.0), atol=1e-9,
    )




if __name__ == "__main__":
    run_checks()
    print("Rotational equal-goal ranged-task checks passed")
