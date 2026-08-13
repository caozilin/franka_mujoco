from __future__ import annotations

import itertools

import numpy as np

from tasktol.geometry import rotation_matrix, rotation_vector
from tasktol.tolerance.runtime import advance_shadow_orientation_reference
from tasktol.tolerance.state import (
    RotationalToleranceState,
    ZeroToleranceOrientationState,
    project_historical_tolerance_bias,
)


def _bias_coordinates(
    rotation: np.ndarray,
    shadow: np.ndarray,
    frame: np.ndarray,
) -> np.ndarray:
    return rotation_vector(frame.T @ (rotation @ shadow.T) @ frame)


def _released(
    reference: np.ndarray,
    frame: np.ndarray,
    coordinates: np.ndarray,
) -> np.ndarray:
    return frame @ rotation_matrix(coordinates) @ frame.T @ reference


def test_mask_projection_is_generic_for_all_eight_masks() -> None:
    frame = rotation_matrix(np.array((0.31, -0.24, 0.17)))
    shadow = rotation_matrix(np.array((-0.22, 0.09, 0.14)))
    raw_coordinates = np.array((0.43, -0.36, 0.28))
    raw = _released(shadow, frame, raw_coordinates)

    for values in itertools.product((False, True), repeat=3):
        mask = np.asarray(values, dtype=bool)
        corrected, diagnostics = project_historical_tolerance_bias(
            raw, shadow, frame, mask,
        )
        coordinates = _bias_coordinates(corrected, shadow, frame)
        np.testing.assert_allclose(
            coordinates, mask.astype(float) * raw_coordinates, atol=1e-10,
        )
        np.testing.assert_allclose(
            diagnostics.kept_bias_tolerance_frame, coordinates, atol=1e-10,
        )
        assert diagnostics.non_tolerance_residual_rad <= 1e-10


def test_single_and_double_axis_history_never_leak_after_base_left_actions() -> None:
    frame = rotation_matrix(np.array((0.27, -0.18, 0.33)))
    actions = (
        np.array((0.19, -0.11, 0.07)),
        np.array((-0.08, 0.16, 0.13)),
        np.array((0.12, 0.05, -0.17)),
    )
    for mask, release in (
        (np.array((False, False, True)), np.array((0.0, 0.0, 0.52))),
        (np.array((True, False, True)), np.array((0.41, 0.0, -0.47))),
    ):
        executed = rotation_matrix(np.array((0.13, -0.21, 0.08)))
        state = ZeroToleranceOrientationState(executed)
        semantic_key = ("adjust_bottle", "pregrasp")
        for index, action in enumerate(actions):
            corrected, diagnostics = state.advance(
                executed,
                action,
                frame,
                mask,
                semantic_key=semantic_key,
            )
            coordinates = _bias_coordinates(
                corrected, state.shadow_rotation, frame,
            )
            np.testing.assert_allclose(coordinates[~mask], 0.0, atol=1e-10)
            assert diagnostics.non_tolerance_residual_rad <= 1e-10
            # Simulate SQP selecting the maximum legal release at each step.
            executed = _released(corrected, frame, release)
            if index:
                assert np.linalg.norm(
                    diagnostics.raw_bias_tolerance_frame[~mask],
                ) > 1e-5


def test_zero_and_full_tolerance_are_exact_limit_cases() -> None:
    frame = rotation_matrix(np.array((0.14, 0.29, -0.17)))
    shadow = rotation_matrix(np.array((-0.11, 0.07, 0.31)))
    raw = _released(shadow, frame, np.array((0.33, -0.26, 0.19)))

    zero, _ = project_historical_tolerance_bias(
        raw, shadow, frame, np.zeros(3, dtype=bool),
    )
    full, _ = project_historical_tolerance_bias(
        raw, shadow, frame, np.ones(3, dtype=bool),
    )
    np.testing.assert_allclose(zero, shadow, atol=1e-10)
    np.testing.assert_allclose(full, raw, atol=1e-10)


def test_zero_rotation_preserves_optimized_rz_release_despite_fk_lag() -> None:
    """Physical tracking lag must not contract the optimized SQP reference."""
    frame = np.eye(3)
    mask = np.array((False, False, True))
    semantic_key = ("general_task", "postgrasp")
    zero_tolerance = np.eye(3)
    previous_optimized = rotation_matrix(
        np.radians((0.0, 0.0, 36.0)),
    )
    measured_with_lag = rotation_matrix(
        np.radians((0.0, 0.0, 12.0)),
    )
    tolerance = RotationalToleranceState(
        target=zero_tolerance,
        frame=frame,
        ranged=mask,
    )
    shadow = ZeroToleranceOrientationState(zero_tolerance)
    shadow.reset(
        zero_tolerance,
        semantic_key=semantic_key,
        ranged_axes=mask,
        tolerance_frame=frame,
    )

    corrected, diagnostics = advance_shadow_orientation_reference(
        tolerance,
        shadow,
        previous_optimized,
        np.zeros(3),
        semantic_key=semantic_key,
    )

    np.testing.assert_allclose(corrected, previous_optimized, atol=1e-10)
    assert not np.allclose(corrected, measured_with_lag, atol=1e-6)
    np.testing.assert_allclose(
        diagnostics.corrected_bias_tolerance_frame,
        np.radians((0.0, 0.0, 36.0)),
        atol=1e-10,
    )


def test_stage_mask_and_frame_changes_reanchor_at_executed_pose() -> None:
    first_frame = rotation_matrix(np.array((0.21, -0.12, 0.06)))
    second_frame = rotation_matrix(np.array((-0.09, 0.18, 0.15)))
    first_mask = np.array((True, False, False))
    second_mask = np.array((False, False, True))
    executed = rotation_matrix(np.array((0.16, -0.23, 0.11)))
    state = ZeroToleranceOrientationState(executed)
    corrected, first = state.advance(
        executed,
        np.array((0.08, -0.03, 0.04)),
        first_frame,
        first_mask,
        semantic_key=(0, 0),
    )
    assert first.anchor_reset
    executed = _released(
        corrected, first_frame, np.array((0.55, 0.0, 0.0)),
    )

    corrected, changed = state.advance(
        executed,
        np.zeros(3),
        second_frame,
        second_mask,
        semantic_key=(2, 0),
    )
    assert changed.anchor_reset
    np.testing.assert_allclose(corrected, executed, atol=1e-10)
    np.testing.assert_allclose(
        _bias_coordinates(corrected, state.shadow_rotation, second_frame),
        np.zeros(3),
        atol=1e-10,
    )

    # A mask-only change inside one semantic stage is also a new anchor.
    next_mask = np.array((True, False, True))
    corrected, mask_changed = state.advance(
        executed,
        np.zeros(3),
        second_frame,
        next_mask,
        semantic_key=(2, 0),
    )
    assert mask_changed.anchor_reset
    np.testing.assert_allclose(corrected, executed, atol=1e-10)


def test_adjust_bottle_max_release_respects_pre_and_post_masks() -> None:
    """Core bottle case: release each declared axis at a large stage bound."""
    frame = rotation_matrix(np.array((0.34, -0.27, 0.12)))
    executed = rotation_matrix(np.array((-0.18, 0.24, -0.09)))
    state = ZeroToleranceOrientationState(executed)

    pre_mask = np.array((True, True, False))
    # Cylindrical-bottle task maxima: Pre-grasp Rx/Ry up to 10 deg and
    # Post-grasp Rz up to 45 deg in the declared tolerance frame.
    pre_release = np.radians((10.0, 10.0, 0.0))
    baseline_leakage = []
    for action in (
        np.radians((11.0, -7.0, 9.0)),
        np.radians((-8.0, 13.0, 6.0)),
        np.radians((10.0, 5.0, -12.0)),
    ):
        corrected, diagnostics = state.advance(
            executed,
            action,
            frame,
            pre_mask,
            semantic_key=("adjust_bottle", "pregrasp"),
        )
        coordinates = _bias_coordinates(
            corrected, state.shadow_rotation, frame,
        )
        assert abs(coordinates[2]) <= 1e-10
        baseline_leakage.append(
            abs(float(diagnostics.raw_bias_tolerance_frame[2]))
        )
        executed = _released(corrected, frame, pre_release)
    assert max(baseline_leakage) > 1e-4

    post_mask = np.array((False, False, True))
    corrected, reset = state.advance(
        executed,
        np.radians((6.0, -10.0, 8.0)),
        frame,
        post_mask,
        semantic_key=("adjust_bottle", "postgrasp"),
    )
    assert reset.anchor_reset
    np.testing.assert_allclose(
        _bias_coordinates(corrected, state.shadow_rotation, frame),
        np.zeros(3),
        atol=1e-10,
    )
    executed = _released(
        corrected, frame, np.radians((0.0, 0.0, 45.0)),
    )
    corrected, _ = state.advance(
        executed,
        np.radians((-9.0, 7.0, 12.0)),
        frame,
        post_mask,
        semantic_key=("adjust_bottle", "postgrasp"),
    )
    coordinates = _bias_coordinates(corrected, state.shadow_rotation, frame)
    np.testing.assert_allclose(coordinates[:2], 0.0, atol=1e-10)
