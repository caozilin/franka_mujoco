"""Core EMA and stateless-projection invariants."""

import numpy as np
import pytest

from tasktol.geometry import (
    fixed_xyz_rotation_angles,
    rotation_matrix,
    rotation_tolerance_coordinates,
)
from tasktol.tolerance.frame import ToleranceFrameEMA, ToleranceLimitsEMA
from tasktol.tolerance.projection import (
    constraint_consistent_release_loss_reference,
)
from tasktol.tolerance.state import RotationalToleranceState
from tasktol.tolerance.runtime import configure_rotation_axis_tasks
from tasktol.control.task_space.types import TaskKind


def test_frame_and_bounds_ema_interpolate_and_reset_together() -> None:
    alpha = 0.25
    frame_ema = ToleranceFrameEMA(alpha)
    limit_ema = ToleranceLimitsEMA(alpha)
    first_frame = rotation_matrix(np.array((0.2, 0.0, 0.0)))
    second_frame = rotation_matrix(np.array((0.6, 0.0, 0.0)))

    np.testing.assert_allclose(frame_ema.update(first_frame, stage_key="a"), first_frame)
    negative, positive = limit_ema.update(
        np.full(3, 0.1), np.full(3, 0.3), stage_key="a",
    )
    np.testing.assert_allclose(negative, 0.1)
    np.testing.assert_allclose(positive, 0.3)

    frame = frame_ema.update(second_frame, stage_key="a")
    negative, positive = limit_ema.update(
        np.full(3, 0.5), np.full(3, 0.7), stage_key="a",
    )
    np.testing.assert_allclose(
        fixed_xyz_rotation_angles(frame), (0.3, 0.0, 0.0), atol=1e-10,
    )
    np.testing.assert_allclose(negative, 0.2)
    np.testing.assert_allclose(positive, 0.4)

    np.testing.assert_allclose(frame_ema.update(second_frame, stage_key="b"), second_frame)
    negative, positive = limit_ema.update(
        np.full(3, 0.8), np.full(3, 0.9), stage_key="b",
    )
    np.testing.assert_allclose(negative, 0.8)
    np.testing.assert_allclose(positive, 0.9)


def test_prediction_ema_alpha_must_be_positive() -> None:
    with pytest.raises(ValueError):
        ToleranceFrameEMA(0.0)
    with pytest.raises(ValueError):
        ToleranceLimitsEMA(0.0)


def test_rotational_descriptor_exposes_raw_and_filtered_directional_bounds() -> None:
    state = RotationalToleranceState(tolerance_prediction_ema_alpha=0.5)
    state.configure_stage(
        0,
        np.eye(3),
        rotation_matrix(np.array((0.1, 0.0, 0.0))),
        np.full(3, 0.3),
        negative_limits=np.full(3, 0.1),
        positive_limits=np.full(3, 0.3),
        stage_key=("task", "pre"),
    )
    state.configure_stage(
        0,
        np.eye(3),
        rotation_matrix(np.array((0.5, 0.0, 0.0))),
        np.full(3, 0.7),
        negative_limits=np.full(3, 0.5),
        positive_limits=np.full(3, 0.7),
        stage_key=("task", "pre"),
    )

    np.testing.assert_allclose(state.raw_negative_limits, 0.5)
    np.testing.assert_allclose(state.raw_positive_limits, 0.7)
    np.testing.assert_allclose(state.negative_limits, 0.3)
    np.testing.assert_allclose(state.positive_limits, 0.5)
    np.testing.assert_allclose(
        fixed_xyz_rotation_angles(state.frame), (0.3, 0.0, 0.0), atol=1e-10,
    )


def test_same_stage_target_update_does_not_reset_intent() -> None:
    state = RotationalToleranceState()
    key = ("task", "pregrasp", 0)
    state.configure_stage(
        0, np.eye(3), np.eye(3), np.full(3, 0.3), stage_key=key,
    )
    state.ranged[:] = True
    state.update_intent(np.array((0.08, 0.0, 0.0)), dt=0.1)
    before = state.intent_preference.copy()
    state.configure_stage(
        0,
        rotation_matrix(np.array((0.2, 0.0, 0.0))),
        rotation_matrix(np.array((0.0, 0.2, 0.0))),
        np.full(3, 0.5),
        stage_key=key,
    )
    np.testing.assert_allclose(state.intent_preference, before)


def test_release_mask_is_derived_from_final_axis_tasks() -> None:
    state = RotationalToleranceState(
        limits=np.zeros(3),
        ranged=np.ones(3, dtype=bool),
    )
    tasks, release_mask = configure_rotation_axis_tasks(state, ())
    assert all(task.kind is TaskKind.SPECIFIC for task in tasks)
    np.testing.assert_array_equal(release_mask, (False, False, False))

    state.limits[:] = 0.4
    state.negative_limits[:] = 0.4
    state.positive_limits[:] = 0.4
    state.active_stage = 1
    tasks, release_mask = configure_rotation_axis_tasks(state, ())
    assert all(task.kind is TaskKind.SPECIFIC for task in tasks)
    np.testing.assert_array_equal(release_mask, (False, False, False))


def test_projection_keeps_tolerant_coordinates_and_zeroes_specific() -> None:
    frame = rotation_matrix(np.array((0.2, -0.1, 0.3)))
    reference = rotation_matrix(np.array((-0.1, 0.3, 0.2)))
    candidate = (
        frame
        @ rotation_matrix(np.array((0.2, -0.15, 0.35)))
        @ frame.T
        @ reference
    )
    mask = np.array((True, False, True))
    projected, coordinates = constraint_consistent_release_loss_reference(
        reference,
        candidate,
        frame,
        mask,
    )

    original = rotation_tolerance_coordinates(candidate, reference, frame)
    np.testing.assert_allclose(coordinates[mask], original[mask], atol=1e-10)
    np.testing.assert_allclose(coordinates[~mask], 0.0, atol=1e-10)
    np.testing.assert_allclose(
        rotation_tolerance_coordinates(projected, reference, frame),
        coordinates,
        atol=1e-10,
    )
