from types import SimpleNamespace

import numpy as np
import pytest

from tasktol.control.pose import TargetPose
from tasktol.geometry import (
    rotation_from_tolerance_coordinates,
    rotation_matrix,
    rotation_tolerance_coordinates,
)
from tasktol.tolerance.release_state import RotationReleaseState
from tasktol.tolerance.frame import (
    TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
    box_tolerance_frame,
)
from tasktol.tolerance.runtime import (
    rebase_rotation_subtask,
    solve_stage_relative_target,
)
from tasktol.tolerance.state import RotationalToleranceState


def _state(accepted: np.ndarray, nominal: np.ndarray) -> RotationReleaseState:
    state = RotationReleaseState()
    state.begin_stage(
        ("task", "pregrasp"),
        optimized_rotation=accepted,
        nominal_rotation=nominal,
    )
    return state


def test_default_runtime_enforces_rx_in_current_nominal_frame():
    """An old segment's Ry axis must not permit current-frame Rx release."""
    endpoint = rotation_matrix(np.array((np.pi, 0., 0.)))
    nominal = rotation_matrix(np.array((0., 0., np.radians(55.)))) @ endpoint
    frame = box_tolerance_frame(nominal)
    candidate = rotation_from_tolerance_coordinates(
        nominal, frame, np.radians((0., -18., 0.)),
    )
    captured = {}

    def solve(data, target, active_dofs, tolerance_rotation, **kwargs):
        captured['step'] = kwargs['rotation_release_step']
        return candidate, SimpleNamespace(feasible=True)

    controller = SimpleNamespace(set_axis_task=lambda *args: None, solve=solve)
    tolerance = RotationalToleranceState(
        target=endpoint, frame=box_tolerance_frame(endpoint),
        ranged=np.array((False, True, False)),
        negative_limits=np.radians((0., 25., 0.)), positive_limits=np.zeros(3),
    )
    release = _state(nominal, nominal)
    solve_stage_relative_target(
        controller, None, TargetPose(np.zeros(3), nominal), tolerance,
        release, np.ones(6, dtype=bool),
    )
    step = captured['step']
    np.testing.assert_allclose(step.tolerance_frame, frame, atol=1e-12)
    np.testing.assert_allclose(
        step.stage_relative_coordinates(candidate), np.radians((0., -18., 0.)), atol=1e-12,
    )
    old_coords = rotation_tolerance_coordinates(candidate, nominal, box_tolerance_frame(endpoint))
    assert abs(old_coords[0]) > np.radians(10.)


def test_stage_handoff_snapshot_zeroes_the_capture_error() -> None:
    nominal = rotation_matrix(np.array((0.0, 0.0, 0.2)))
    accepted = rotation_matrix(np.array((0.1, -0.05, 0.3)))
    state = _state(accepted, nominal)

    np.testing.assert_allclose(
        state.stage_handoff_rotation,
        accepted,
    )
    np.testing.assert_allclose(state.stage_handoff_nominal_rotation, nominal)
    step = state.prepare_cycle(
        nominal,
        np.eye(3),
        np.array((True, False, True)),
        np.array((-0.2, 0.0, -0.3)),
        np.array((0.2, 0.0, 0.3)),
    )
    np.testing.assert_allclose(
        step.effective_box_baseline_error, 0.0, atol=1e-12,
    )
    np.testing.assert_allclose(step.stage_reference_rotation(), accepted, atol=1e-12)


def test_new_subtask_rebases_nominal_and_release_origins_atomically() -> None:
    first_nominal = rotation_matrix(np.array((0.0, 0.35, 0.0)))
    pre_release = rotation_matrix(np.array((0.25, 0.0, 0.0)))
    first_actual = pre_release @ first_nominal
    state = RotationReleaseState()

    # Within subtask 0, the Pre-grasp realization is inherited by Post-grasp.
    state.begin_stage(
        ("postgrasp", 0),
        optimized_rotation=first_actual,
        nominal_rotation=first_nominal,
    )
    post_motion = rotation_matrix(np.array((0.0, 0.0, -0.6)))
    post_nominal = post_motion @ first_nominal
    post_step = state.prepare_cycle(
        post_nominal, np.eye(3), np.zeros(3, dtype=bool),
        np.zeros(3), np.zeros(3),
    )
    np.testing.assert_allclose(
        post_step.stage_reference_rotation(),
        post_motion @ first_actual,
        atol=1e-12,
    )

    # Starting subtask 1 makes the last accepted optimized command the new
    # nominal zero rather than restoring the old planner orientation.
    previous_physical = post_step.stage_reference_rotation()
    second_nominal = rotation_matrix(np.array((-0.1, 0.2, 0.4)))
    target = TargetPose(np.zeros(3), second_nominal.copy())
    tolerance = RotationalToleranceState()
    tolerance.update_intent(np.array((0.1, 0.0, 0.0)), 0.1)
    assert np.any(tolerance.intent_preference > 0.0)
    rebase_rotation_subtask(
        target,
        tolerance,
        state,
        stage_key=("pregrasp", 1),
        accepted_rotation=previous_physical,
    )
    second_step = state.prepare_cycle(
        target.rotation, np.eye(3), np.zeros(3, dtype=bool),
        np.zeros(3), np.zeros(3),
    )

    np.testing.assert_allclose(target.rotation, previous_physical)
    np.testing.assert_allclose(
        second_step.stage_reference_rotation(), previous_physical, atol=1e-12,
    )
    np.testing.assert_allclose(state.accepted_rotation, previous_physical)
    np.testing.assert_allclose(
        second_step.effective_box_baseline_error, 0.0, atol=1e-12,
    )
    np.testing.assert_allclose(tolerance.intent_preference, 0.0)


@pytest.mark.parametrize(
    ("release_deg", "expected_lower_deg", "expected_upper_deg"),
    (
        (3.0, -5.0, 5.0),
        (8.0, -5.0, 8.0),
        (-8.0, -8.0, 5.0),
    ),
)
def test_effective_box_uses_carried_release_baseline(
    release_deg: float,
    expected_lower_deg: float,
    expected_upper_deg: float,
) -> None:
    state = _state(np.eye(3), np.eye(3))
    mask = np.array((True, False, False))
    first = state.prepare_cycle(
        np.eye(3), np.eye(3), mask,
        np.radians(np.array((-20.0, 0.0, 0.0))),
        np.radians(np.array((20.0, 0.0, 0.0))),
    )
    accepted_rotation = rotation_matrix(
        np.radians(np.array((release_deg, 0.0, 0.0))),
    )
    state.commit(accepted_rotation, first)

    current_nominal = rotation_matrix(
        np.radians(np.array((20.0, 0.0, 0.0))),
    )
    step = state.prepare_cycle(
        current_nominal,
        np.eye(3),
        mask,
        np.radians(np.array((-5.0, 0.0, 0.0))),
        np.radians(np.array((5.0, 0.0, 0.0))),
    )

    np.testing.assert_allclose(
        step.carried_rotation @ step.stage_reference_rotation().T,
        accepted_rotation,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        step.effective_box_baseline_error,
        np.radians((release_deg, 0.0, 0.0)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        step.effective_lower_limits,
        np.radians((expected_lower_deg, 0.0, 0.0)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        step.effective_upper_limits,
        np.radians((expected_upper_deg, 0.0, 0.0)),
        atol=1e-12,
    )


def test_nominal_motion_does_not_expand_the_effective_box() -> None:
    state = _state(np.eye(3), np.eye(3))
    current_nominal = rotation_matrix(
        np.radians(np.array((0.0, 10.0, 0.0))),
    )
    lower = np.radians(np.array((-5.0, -5.0, -5.0)))
    upper = np.radians(np.array((5.0, 5.0, 5.0)))

    step = state.prepare_cycle(
        current_nominal, np.eye(3), np.ones(3, dtype=bool), lower, upper,
    )

    np.testing.assert_allclose(step.carried_rotation, current_nominal, atol=1e-12)
    np.testing.assert_allclose(
        step.effective_box_baseline_error, 0.0, atol=1e-12,
    )
    np.testing.assert_allclose(step.effective_lower_limits, lower, atol=1e-12)
    np.testing.assert_allclose(step.effective_upper_limits, upper, atol=1e-12)


@pytest.mark.parametrize(
    ("release_deg", "inward_deg", "outward_deg"),
    ((8.0, 7.0, 9.0), (-8.0, -7.0, -9.0)),
)
def test_carried_overrun_can_hold_or_move_inward_but_not_worsen(
    release_deg: float,
    inward_deg: float,
    outward_deg: float,
) -> None:
    state = _state(np.eye(3), np.eye(3))
    mask = np.array((True, False, False))
    first = state.prepare_cycle(
        np.eye(3), np.eye(3), mask,
        np.radians(np.array((-20.0, 0.0, 0.0))),
        np.radians(np.array((20.0, 0.0, 0.0))),
    )
    state.commit(
        rotation_matrix(np.radians(np.array((release_deg, 0.0, 0.0)))),
        first,
    )
    current_nominal = rotation_matrix(
        np.radians(np.array((0.0, 20.0, 0.0))),
    )
    step = state.prepare_cycle(
        current_nominal, np.eye(3), mask,
        np.radians(np.array((-5.0, 0.0, 0.0))),
        np.radians(np.array((5.0, 0.0, 0.0))),
    )

    def coordinates(value_deg: float) -> np.ndarray:
        rotation = rotation_from_tolerance_coordinates(
            step.stage_reference_rotation(),
            step.tolerance_frame,
            np.radians(np.array((value_deg, 0.0, 0.0))),
        )
        return step.stage_relative_coordinates(rotation)

    baseline = step.effective_box_baseline_error[0]
    inward = coordinates(inward_deg)[0]
    outward = coordinates(outward_deg)[0]
    assert step.effective_lower_limits[0] <= baseline <= step.effective_upper_limits[0]
    assert step.effective_lower_limits[0] <= inward <= step.effective_upper_limits[0]
    assert not (
        step.effective_lower_limits[0]
        <= outward
        <= step.effective_upper_limits[0]
    )


def test_dynamic_frame_reexpresses_the_transported_release() -> None:
    state = _state(np.eye(3), np.eye(3))
    first = state.prepare_cycle(
        np.eye(3), np.eye(3), np.ones(3, dtype=bool),
        -np.ones(3), np.ones(3),
    )
    accepted_release = rotation_matrix(
        np.radians(np.array((8.0, -3.0, 4.0))),
    )
    state.commit(accepted_release, first)
    current_nominal = rotation_matrix(
        np.radians(np.array((0.0, 20.0, 0.0))),
    )
    current_frame = rotation_matrix(
        np.radians(np.array((6.0, -9.0, 35.0))),
    )

    step = state.prepare_cycle(
        current_nominal, current_frame, np.ones(3, dtype=bool),
        -np.ones(3), np.ones(3),
    )
    current_reference = step.stage_reference_rotation()
    carried_release = step.carried_rotation @ current_reference.T
    expected = rotation_tolerance_coordinates(
        carried_release, np.eye(3), current_frame,
    )
    old_chart = rotation_tolerance_coordinates(
        carried_release, np.eye(3), np.eye(3),
    )

    np.testing.assert_allclose(
        carried_release, current_nominal @ accepted_release @ current_nominal.T, atol=1e-12,
    )
    np.testing.assert_allclose(
        step.effective_box_baseline_error, expected, atol=1e-12,
    )
    assert not np.allclose(expected, old_chart, atol=1e-5)


def test_rotating_chart_cannot_relax_rx_when_ry_is_released() -> None:
    from tasktol.geometry import fixed_xyz_rotation_matrix

    state = _state(np.eye(3), np.eye(3))
    limits = np.radians((1.0, 30.0, 0.0))
    mask = np.array((True, True, False))
    first = state.prepare_cycle(np.eye(3), np.eye(3), mask, -limits, limits)
    state.commit(fixed_xyz_rotation_matrix(np.radians((0.0, 20.0, 0.0))), first)
    rotated_frame = rotation_matrix(np.radians((0.0, 0.0, 10.0)))
    step = state.prepare_cycle(np.eye(3), rotated_frame, mask, -limits, limits)

    assert abs(step.effective_box_baseline_error[0]) > limits[0]
    np.testing.assert_allclose(step.effective_lower_limits, -limits)
    np.testing.assert_allclose(step.effective_upper_limits, limits)


def test_bounds_only_hard_box_does_not_expand_after_contraction():
    state = _state(np.eye(3), np.eye(3))
    state.allow_bound_contraction_recovery = False
    mask = np.array((True, False, False))
    old_limits = np.array((0.4, 0.0, 0.0))
    new_limits = np.array((0.1, 0.0, 0.0))
    first = state.prepare_cycle(np.eye(3), np.eye(3), mask, -old_limits, old_limits)
    state.commit(rotation_matrix(np.array((0.3, 0.0, 0.0))), first)

    step = state.prepare_cycle(np.eye(3), np.eye(3), mask, -new_limits, new_limits)

    assert step.effective_box_baseline_error[0] > new_limits[0]
    np.testing.assert_array_equal(step.effective_lower_limits, -new_limits)
    np.testing.assert_array_equal(step.effective_upper_limits, new_limits)


def test_roundoff_in_unchanged_bounds_does_not_count_as_a_contraction() -> None:
    from tasktol.geometry import fixed_xyz_rotation_matrix

    state = _state(np.eye(3), np.eye(3))
    limits = np.radians((1.0, 30.0, 0.0))
    mask = np.array((True, True, False))
    first = state.prepare_cycle(np.eye(3), np.eye(3), mask, -limits, limits)
    state.commit(fixed_xyz_rotation_matrix(np.radians((0.0, 20.0, 0.0))), first)
    rounded_limits = np.nextafter(limits, 0.0)
    frame = rotation_matrix(np.radians((0.0, 0.0, 10.0)))
    step = state.prepare_cycle(np.eye(3), frame, mask, -rounded_limits, rounded_limits)
    assert abs(step.effective_box_baseline_error[0]) > limits[0]
    np.testing.assert_allclose(step.effective_lower_limits, -rounded_limits)
    np.testing.assert_allclose(step.effective_upper_limits, rounded_limits)


@pytest.mark.parametrize("sign", (-1, 1))
def test_contracted_box_recovery_cannot_grow_from_chart_motion(sign) -> None:
    from tasktol.geometry import fixed_xyz_rotation_matrix

    state = _state(np.eye(3), np.eye(3))
    mask = np.array((True, True, False))
    old_limits = np.radians((10.0, 30.0, 0.0))
    new_limits = np.radians((1.0, 30.0, 0.0))
    first = state.prepare_cycle(np.eye(3), np.eye(3), mask, -old_limits, old_limits)
    accepted = fixed_xyz_rotation_matrix(np.radians((sign * 8.0, sign * 20.0, 0.0)))
    state.commit(accepted, first)
    contracted = state.prepare_cycle(np.eye(3), np.eye(3), mask, -new_limits, new_limits)
    assert contracted.effective_lower_limits[0] <= sign * np.radians(8) <= contracted.effective_upper_limits[0]
    state.commit(accepted, contracted)
    rotated_frame = rotation_matrix(np.radians((0.0, 0.0, 10.0)))
    # Continued EMA contraction must not reset the recovery envelope outward.
    tighter_limits = np.radians((0.5, 30.0, 0.0))
    next_step = state.prepare_cycle(np.eye(3), rotated_frame, mask, -tighter_limits, tighter_limits)
    assert next_step.effective_lower_limits[0] >= contracted.effective_lower_limits[0]
    assert next_step.effective_upper_limits[0] <= contracted.effective_upper_limits[0]


def test_cycle_data_changes_do_not_recapture_the_stage_snapshot() -> None:
    state = _state(rotation_matrix(np.array((0.1, 0.0, 0.0))), np.eye(3))
    handoff = state.stage_handoff_rotation.copy()
    handoff_nominal = state.stage_handoff_nominal_rotation.copy()

    step = state.prepare_cycle(
        rotation_matrix(np.array((0.0, 0.1, 0.0))),
        rotation_matrix(np.array((0.0, 0.0, 0.2))),
        np.array((False, True, True)),
        np.array((0.0, -0.1, -0.4)),
        np.array((0.0, 0.3, 0.2)),
    )

    np.testing.assert_allclose(state.stage_handoff_rotation, handoff)
    np.testing.assert_allclose(
        state.stage_handoff_nominal_rotation, handoff_nominal,
    )
    np.testing.assert_allclose(
        step.tolerance_frame,
        rotation_matrix(np.array((0.0, 0.0, 0.2))),
    )
    np.testing.assert_array_equal(step.mask, (False, True, True))


def test_commit_is_the_only_operation_that_updates_accepted_rotation() -> None:
    state = _state(np.eye(3), np.eye(3))
    step = state.prepare_cycle(
        np.eye(3), np.eye(3), np.ones(3, dtype=bool),
        -np.ones(3), np.ones(3),
    )
    candidate = rotation_matrix(np.array((0.1, 0.2, -0.1)))

    state.candidate(candidate, step)
    np.testing.assert_allclose(state.accepted_rotation, np.eye(3))
    state.commit(candidate, step)
    np.testing.assert_allclose(state.accepted_rotation, candidate)
    np.testing.assert_allclose(
        state.accepted_nominal_rotation, step.nominal_rotation,
    )


def test_shared_backend_freezes_exact_realtime_nominal_frame() -> None:
    captured: dict[str, object] = {}

    class Controller:
        def set_axis_task(self, _axis: int, _task: object) -> None:
            return None

        def solve(
            self,
            *_args: object,
            rotation_release_step=None,
            **_kwargs: object,
        ):
            captured["step"] = rotation_release_step
            return np.zeros(7), SimpleNamespace(feasible=False)

    nominal = rotation_matrix(np.radians((14.0, -9.0, 33.0)))
    tolerance = RotationalToleranceState(
        frame=rotation_matrix(np.radians((-4.0, 2.0, -48.0))),
        ranged=np.array((True, False, True)),
    )
    release_state = RotationReleaseState()

    result = solve_stage_relative_target(
        Controller(),
        object(),
        TargetPose(np.zeros(3), nominal),
        tolerance,
        release_state,
        np.ones(6, dtype=bool),
        tolerance_frame_mode=TOLERANCE_FRAME_MODE_REALTIME_NOMINAL,
    )

    expected = box_tolerance_frame(nominal)
    np.testing.assert_allclose(tolerance.frame, expected)
    np.testing.assert_allclose(result[-1].tolerance_frame, expected)
    assert captured["step"] is result[-1]


def test_carrying_existing_release_with_nominal_motion_has_zero_cycle_loss() -> None:
    state = _state(np.eye(3), np.eye(3))
    first = state.prepare_cycle(
        np.eye(3), np.eye(3), np.array((False, False, True)),
        np.array((0.0, 0.0, -0.5)), np.array((0.0, 0.0, 0.5)),
    )
    accepted = rotation_matrix(np.array((0.0, 0.0, np.radians(15.0))))
    state.commit(accepted, first)

    next_nominal = rotation_matrix(np.array((0.0, 0.0, np.radians(10.0))))
    step = state.prepare_cycle(
        next_nominal, np.eye(3), np.array((False, False, True)),
        np.array((0.0, 0.0, -0.5)), np.array((0.0, 0.0, 0.5)),
    )
    stage_release = step.stage_relative_coordinates(
        step.release_loss_reference_rotation,
    )
    assert np.isclose(stage_release[2], np.radians(15.0), atol=1e-12)
    np.testing.assert_allclose(
        step.incremental_release_coordinates(
            step.release_loss_reference_rotation,
        ),
        0.0,
        atol=1e-12,
    )
    additional = rotation_from_tolerance_coordinates(
        step.release_loss_reference_rotation,
        np.eye(3),
        np.array((0.0, 0.0, np.radians(2.0))),
    )
    np.testing.assert_allclose(
        step.incremental_release_coordinates(additional),
        (0.0, 0.0, np.radians(2.0)),
        atol=1e-12,
    )


def test_noncommuting_reference_motion_preserves_body_release() -> None:
    state = _state(np.eye(3), np.eye(3))
    frame = rotation_matrix(np.radians(np.array((7.0, -11.0, 5.0))))
    mask = np.ones(3, dtype=bool)
    lower = -np.ones(3)
    upper = np.ones(3)
    accepted_step = state.prepare_cycle(
        np.eye(3), frame, mask, lower, upper,
    )
    accepted_rotation = rotation_matrix(
        np.array((np.radians(15.0), 0.0, 0.0)),
    )
    state.commit(accepted_rotation, accepted_step)

    current_nominal = rotation_matrix(
        np.array((0.0, np.radians(20.0), 0.0)),
    )
    step = state.prepare_cycle(
        current_nominal, frame, mask, lower, upper,
    )
    expected = current_nominal @ accepted_rotation
    np.testing.assert_allclose(step.carried_rotation, expected, atol=1e-12)
    assert not np.allclose(step.carried_rotation, accepted_rotation @ current_nominal)
    np.testing.assert_allclose(
        step.release_loss_baseline, step.stage_relative_coordinates(expected), atol=1e-12,
    )
    np.testing.assert_allclose(
        step.release_loss_reference_rotation,
        step.carried_rotation,
        atol=1e-12,
    )


def test_loss_reference_removes_specific_frame_jitter_component() -> None:
    state = _state(
        rotation_matrix(np.array((0.2, 0.1, -0.1))), np.eye(3),
    )
    frame = rotation_matrix(np.array((0.1, -0.2, 0.15)))
    step = state.prepare_cycle(
        rotation_matrix(np.array((0.05, 0.04, -0.03))),
        frame,
        np.array((True, False, True)),
        np.array((-0.5, 0.0, -0.5)),
        np.array((0.5, 0.0, 0.5)),
    )
    loss_coordinates = step.stage_relative_coordinates(
        step.release_loss_reference_rotation,
    )
    assert abs(loss_coordinates[1]) <= 1e-12
