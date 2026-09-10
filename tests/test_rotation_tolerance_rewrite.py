"""Core invariants for stage-relative rotational tolerance control."""

import numpy as np

from tasktol.geometry import (
    fixed_xyz_rotation_angles,
    rotation_matrix,
    rotation_tolerance_coordinates,
    stage_reference_rotation,
)
from tasktol.tolerance.frame import ToleranceFrameEMA
from tasktol.tolerance.projection import projected_release_target
from tasktol.tolerance.release_state import RotationReleaseState


def test_so3_ema_interpolates_and_resets_per_stage() -> None:
    first = rotation_matrix(np.array((0.2, -0.1, 0.05)))
    second = rotation_matrix(np.array((0.6, 0.1, -0.2)))
    ema = ToleranceFrameEMA(0.5)
    np.testing.assert_allclose(ema.update(first, stage_key="a"), first)
    halfway = ema.update(second, stage_key="a")
    assert np.allclose(halfway.T @ halfway, np.eye(3), atol=1e-10)
    assert np.linalg.det(halfway) > 0.999999
    assert np.linalg.norm(fixed_xyz_rotation_angles(halfway)) < np.linalg.norm(
        fixed_xyz_rotation_angles(second),
    )
    np.testing.assert_allclose(ema.update(second, stage_key="b"), second)


def test_frame_update_does_not_change_stage_handoff_snapshot() -> None:
    nominal = rotation_matrix(np.array((0.1, 0.2, -0.1)))
    optimized = rotation_matrix(np.array((0.3, -0.2, 0.4)))
    state = RotationReleaseState()
    state.begin_stage(
        "stage", np.eye(3), np.array((True, False, True)),
        np.ones(3), np.ones(3), optimized,
        optimized_rotation=optimized, nominal_rotation=nominal,
    )
    snapshot = state.stage_handoff_relative_rotation_base.copy()
    state.frame = rotation_matrix(np.array((0.0, 0.0, 0.4)))
    state.prepare_cycle(optimized, nominal)
    np.testing.assert_allclose(state.stage_handoff_relative_rotation_base, snapshot)
    assert state.stage_key == "stage"


def test_cycle_update_refreshes_frame_and_limits_without_rebasing_stage() -> None:
    nominal = np.eye(3)
    optimized = rotation_matrix(np.array((0.2, -0.1, 0.3)))
    state = RotationReleaseState()
    state.begin_stage(
        "stage", np.eye(3), np.array((True, False, True)),
        np.full(3, 0.2), np.full(3, 0.2), optimized,
        optimized_rotation=optimized, nominal_rotation=nominal,
    )
    snapshot = state.stage_handoff_relative_rotation_base.copy()
    new_frame = rotation_matrix(np.array((0.0, 0.0, 0.4)))
    state.update_cycle(
        new_frame,
        np.array((False, True, True)),
        np.array((-0.1, -0.3, -0.2)),
        np.array((0.4, 0.5, 0.6)),
    )
    np.testing.assert_allclose(state.frame, new_frame)
    np.testing.assert_array_equal(state.mask, (False, True, True))
    np.testing.assert_allclose(state.negative_limits, (-0.1, -0.3, -0.2))
    np.testing.assert_allclose(state.positive_limits, (0.4, 0.5, 0.6))
    np.testing.assert_allclose(
        state.stage_handoff_relative_rotation_base, snapshot,
    )
    assert state.stage_key == "stage"


def test_handoff_reference_zeroes_error_at_capture() -> None:
    nominal = rotation_matrix(np.array((0.1, 0.2, -0.1)))
    optimized = rotation_matrix(np.array((0.3, -0.2, 0.4)))
    state = RotationReleaseState()
    state.begin_stage(
        "stage", np.eye(3), np.ones(3, dtype=bool),
        np.ones(3), np.ones(3), optimized,
        optimized_rotation=optimized, nominal_rotation=nominal,
    )
    reference = stage_reference_rotation(
        state.stage_handoff_relative_rotation_base, nominal,
    )
    np.testing.assert_allclose(reference, optimized, atol=1e-10)
    np.testing.assert_allclose(state.prepare_cycle(optimized, nominal), 0.0, atol=1e-10)


def test_projection_forces_specific_axes_to_zero() -> None:
    frame = rotation_matrix(np.array((0.2, -0.1, 0.3)))
    reference = rotation_matrix(np.array((-0.1, 0.3, 0.2)))
    candidate = frame @ rotation_matrix(np.array((0.2, -0.15, 0.35))) @ frame.T @ reference
    projected, coordinates = projected_release_target(
        candidate, candidate, frame, np.array((True, False, True)),
        reference_rotation=reference,
    )
    np.testing.assert_allclose(coordinates[1], 0.0, atol=1e-10)
    np.testing.assert_allclose(
        rotation_tolerance_coordinates(projected, reference, frame)[1],
        0.0,
        atol=1e-10,
    )


def test_release_trigger_is_one_sided_and_not_a_hard_bound() -> None:
    nominal = np.eye(3)
    state = RotationReleaseState()
    state.begin_stage(
        "stage", np.eye(3), np.array((True, True, True)),
        np.array((0.2, 0.2, 0.2)), np.array((0.2, 0.2, 0.2)), nominal,
        optimized_rotation=nominal, nominal_rotation=nominal,
    )
    state.prepare_cycle(rotation_matrix(np.array((0.0, 0.0, 0.4))), nominal)
    np.testing.assert_array_equal(state.cycle_correction_direction, (0, 0, -1))
    state.prepare_cycle(rotation_matrix(np.array((0.0, 0.0, -0.4))), nominal)
    np.testing.assert_array_equal(state.cycle_correction_direction, (0, 0, 1))
    state.prepare_cycle(rotation_matrix(np.array((0.0, 0.0, 0.1))), nominal)
    np.testing.assert_array_equal(state.cycle_correction_direction, (0, 0, 0))
