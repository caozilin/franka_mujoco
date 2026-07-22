from __future__ import annotations

import numpy as np

from tasktol.control.ranged_ik.types import TaskKind
from tasktol.geometry import rotation_matrix
from tasktol.tolerance.state import (
    DEFAULT_STAGE_LIMITS_DEG,
    DEFAULT_STAGE_RANGED,
    RotationalToleranceState,
)


def run_checks() -> None:
    frame = rotation_matrix(np.array((0.31, -0.22, 0.18)))
    state = RotationalToleranceState(target=frame, frame=frame)

    assert np.array_equal(DEFAULT_STAGE_RANGED[0], (False, False, False))
    assert np.array_equal(DEFAULT_STAGE_RANGED[1], (False, False, False))
    assert np.array_equal(DEFAULT_STAGE_RANGED[2], (True, True, True))
    assert np.array_equal(DEFAULT_STAGE_RANGED[3], (False, False, False))
    assert np.allclose(DEFAULT_STAGE_LIMITS_DEG, np.tile((30.0, 30.0, 45.0), (4, 1)))

    assert all(state.task(axis, frame).kind is TaskKind.SPECIFIC for axis in range(3))
    state.ranged[:] = (True, False, True)
    assert state.task(0, frame).kind is TaskKind.FLAT_RANGE
    assert np.isclose(state.task(0, frame).lower, -state.limits[0])
    assert np.isclose(state.task(0, frame).upper, state.limits[0])
    assert state.task(1, frame).kind is TaskKind.SPECIFIC
    assert np.isclose(state.task(2, frame).upper, state.limits[2])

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
    state.ranged = DEFAULT_STAGE_RANGED[2].copy()
    state.limits = np.radians(np.array((12.0, 18.0, 27.0)))
    assert all(state.task(axis, frame).kind is TaskKind.FLAT_RANGE for axis in range(3))
    assert all(np.isclose(state.task(axis, frame).upper, state.limits[axis]) for axis in range(3))

    # A ranged axis still updates the target pose. Base-frame increments left
    # multiply it, while tool-frame increments right multiply it.
    target = frame @ rotation_matrix(np.array((0.04, -0.03, 0.02)))
    action = np.array((0.012, -0.017, 0.021))
    updated = state.apply_increment(target, action, rotation_in_base=True)
    expected = rotation_matrix(action) @ target
    assert np.allclose(updated, expected, atol=1e-10)
    updated = state.apply_increment(target, action, rotation_in_base=False)
    assert np.allclose(updated, target @ rotation_matrix(action), atol=1e-10)

    target_error = np.array((0.12, -0.09, 0.07))
    # Construct the actual orientation from an error vector expressed in the
    # fixed stage frame. The state must recover those exact coordinates even
    # though neither target nor tolerance frame is world-aligned.
    error_in_target = target.T @ frame @ target_error
    current = target @ rotation_matrix(error_in_target)
    assert np.allclose(state.error(current, target), target_error, atol=1e-10)

    # When Rx is restored to specific, the complete target rotation becomes
    # the optimizer target, not the lagging measured pose or old target.
    optimized = frame @ rotation_matrix(np.array((0.20, -0.14, 0.11)))
    old_target = frame @ rotation_matrix(np.array((-0.08, 0.06, -0.04)))
    state.ranged[:] = True
    reconciled = state.reconcile_modes(
        old_target, optimized,
        active_rotations=np.array((True, False, False)),
        toggled_axes=(0,),
    )
    error = state.error(optimized, reconciled)
    assert np.allclose(reconciled, optimized, atol=1e-12)
    assert np.linalg.norm(error) < 1e-12
    assert np.array_equal(state.ranged, (False, True, True))

    # Recovering all three axes makes the target orientation exactly the
    # optimized orientation, hence all new specific tasks begin at zero.
    reconciled = state.reconcile_modes(
        reconciled, optimized,
        active_rotations=np.ones(3, dtype=bool),
        toggled_axes=(1, 2),
    )
    assert np.allclose(reconciled, optimized, atol=1e-9)
    assert np.linalg.norm(state.error(optimized, reconciled)) < 1e-9

    # The measured EE orientation relative to the fixed stage centre determines
    # this cycle's remaining range. Optimizer history is deliberately absent.
    state.ranged[:] = True
    state.limits = np.radians(np.array((30.0, 30.0, 45.0)))
    measured = frame @ rotation_matrix(np.array((0.20, 0.0, 0.0)))
    assert np.allclose(state.actual_tolerance(measured), (0.20, 0.0, 0.0), atol=1e-10)
    assert np.isclose(state.task(0, measured).lower, -state.limits[0] - 0.20)
    assert np.isclose(state.task(0, measured).upper, state.limits[0] - 0.20)
    measured = frame @ rotation_matrix(np.array((0.60, 0.0, 0.0)))
    assert np.allclose(state.actual_tolerance(measured), (0.60, 0.0, 0.0), atol=1e-10)
    assert np.isclose(state.task(0, measured).lower, -2.0 * state.limits[0])
    assert state.task(0, measured).upper == 0.0

    # Only ranged components are accepted into the next target. Specific-axis
    # residuals remain visible and therefore continue to be corrected.
    state.ranged[:] = (False, True, False)
    commanded = frame @ rotation_matrix(np.array((0.03, -0.02, 0.01)))
    accepted = state.accept_ranged_step(commanded, np.array((0.10, 0.20, -0.15)))
    assert np.allclose(state.error(accepted, commanded), (0.0, 0.20, 0.0), atol=1e-10)
    state.ranged[:] = True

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
        state.update_intent(full_step_in_world, optimized, rotation_in_base=True, dt=0.1)
    coherent_weight = state.task(0, optimized).preference_weight
    assert initial_weight == 0.0
    assert coherent_weight > 0.75
    assert state.task(1, optimized).preference_weight == 0.0

    # Long zero output releases the preference gradually and leaves the range
    # available to the remaining optimisation objectives.
    for _ in range(30):
        state.update_intent(np.zeros(3), optimized, rotation_in_base=True, dt=0.1)
    assert state.task(0, optimized).preference_weight < 0.10

    # Alternating directions retain only the weak instantaneous response and
    # never acquire the strong coherent-intent weight above.
    state.reset_intent()
    for tick in range(12):
        state.update_intent(
            full_step_in_world * (1.0 if tick % 2 == 0 else -1.0),
            optimized, rotation_in_base=True, dt=0.1,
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
    postgrasp_actual = post_target @ rotation_matrix(np.array((0.16, -0.08, 0.05)))
    state.active_stage = 1
    state.configure_stage(2, post_target, post_frame, state.limits)
    state.handle_phase_transition(1, 2, postgrasp_actual)
    captured = state.postgrasp_error_bias
    assert state.postgrasp_bias_active
    assert np.allclose(captured, state.actual_tolerance(postgrasp_actual), atol=1e-10)
    assert np.allclose(state.boundary_tolerance(postgrasp_actual), np.zeros(3), atol=1e-10)
    assert np.allclose(state.target, post_target, atol=1e-12)
    at_capture = state.task(0, postgrasp_actual)
    assert np.isclose(at_capture.lower, -state.limits[0])
    assert np.isclose(at_capture.upper, state.limits[0])

    # The offset is latched for this grasp and cannot be redefined by a bounce
    # cannot redefine it every 100 ms and create reference drift.
    later_actual = post_target @ rotation_matrix(np.array((0.25, -0.03, 0.01)))
    state.active_stage = 1
    state.configure_stage(2, post_target, post_frame, state.limits)
    state.handle_phase_transition(1, 2, later_actual)
    assert np.allclose(state.postgrasp_error_bias, captured, atol=1e-12)
    assert np.allclose(
        state.boundary_tolerance(later_actual),
        state.actual_tolerance(later_actual) - captured,
        atol=1e-10,
    )

    beyond_positive = post_target @ rotation_matrix(
        post_frame.T @ post_target @ (captured + np.array((state.limits[0] + 0.02, 0.0, 0.0)))
    )
    positive_task = state.task(0, beyond_positive)
    assert np.isclose(positive_task.lower, -2.0 * state.limits[0])
    assert positive_task.upper == 0.0

    # Release retains the bias; only Release -> Pre-grasp clears it.
    state.active_stage = 3
    state.handle_phase_transition(2, 3, frame)
    assert np.allclose(state.postgrasp_error_bias, captured, atol=1e-12)
    state.configure_stage(0, frame, frame, state.limits)
    state.handle_phase_transition(3, 0, frame)
    assert not state.postgrasp_bias_active
    assert np.allclose(state.postgrasp_error_bias, np.zeros(3))


if __name__ == "__main__":
    run_checks()
    print("Rotational equal-goal ranged-task checks passed")
