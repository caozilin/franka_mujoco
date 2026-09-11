import numpy as np

from tasktol.geometry import rotation_matrix
from tasktol.tolerance.release_state import RotationReleaseState


def _state(accepted: np.ndarray, nominal: np.ndarray) -> RotationReleaseState:
    state = RotationReleaseState()
    state.begin_stage(
        ("task", "pregrasp"),
        optimized_rotation=accepted,
        nominal_rotation=nominal,
    )
    return state


def test_stage_handoff_snapshot_zeroes_the_capture_error() -> None:
    nominal = rotation_matrix(np.array((0.0, 0.0, 0.2)))
    accepted = rotation_matrix(np.array((0.1, -0.05, 0.3)))
    state = _state(accepted, nominal)

    np.testing.assert_allclose(
        state.stage_handoff_relative_rotation_base,
        accepted @ nominal.T,
    )
    step = state.prepare_cycle(
        nominal,
        np.eye(3),
        np.array((True, False, True)),
        np.array((-0.2, 0.0, -0.3)),
        np.array((0.2, 0.0, 0.3)),
    )
    np.testing.assert_allclose(step.current_stage_relative_error, 0.0, atol=1e-12)
    np.testing.assert_allclose(step.stage_reference_rotation(), accepted, atol=1e-12)


def test_effective_box_contains_an_existing_overrun_but_not_expansion() -> None:
    state = _state(np.eye(3), np.eye(3))
    state.accepted_rotation = rotation_matrix(np.array((0.4, 0.0, 0.0)))
    step = state.prepare_cycle(
        np.eye(3),
        np.eye(3),
        np.array((True, False, False)),
        np.array((-0.2, 0.0, 0.0)),
        np.array((0.2, 0.0, 0.0)),
    )

    np.testing.assert_allclose(step.effective_lower_limits, (-0.2, 0.0, 0.0))
    np.testing.assert_allclose(step.effective_upper_limits, (0.4, 0.0, 0.0))
    inward = step.coordinates(rotation_matrix(np.array((0.3, 0.0, 0.0))))
    outward = step.coordinates(rotation_matrix(np.array((0.45, 0.0, 0.0))))
    assert inward[0] <= step.effective_upper_limits[0]
    assert outward[0] > step.effective_upper_limits[0]
    np.testing.assert_allclose(step.predicted_violation(outward), (0.25, 0.0, 0.0))


def test_cycle_data_changes_do_not_recapture_the_stage_snapshot() -> None:
    state = _state(rotation_matrix(np.array((0.1, 0.0, 0.0))), np.eye(3))
    snapshot = state.stage_handoff_relative_rotation_base.copy()

    step = state.prepare_cycle(
        rotation_matrix(np.array((0.0, 0.1, 0.0))),
        rotation_matrix(np.array((0.0, 0.0, 0.2))),
        np.array((False, True, True)),
        np.array((0.0, -0.1, -0.4)),
        np.array((0.0, 0.3, 0.2)),
    )

    np.testing.assert_allclose(state.stage_handoff_relative_rotation_base, snapshot)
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
    state.commit(candidate)
    np.testing.assert_allclose(state.accepted_rotation, candidate)
