from __future__ import annotations

import itertools

import numpy as np

from tasktol.geometry import (
    rotation_from_tolerance_coordinates,
    rotation_matrix,
    rotation_tolerance_coordinates,
    stage_reference_rotation,
)
from tasktol.tolerance.runtime import advance_pre_sqp_rotation_reference
from tasktol.tolerance.state import (
    RotationalToleranceState,
    PreSQPReferenceState,
    project_pre_sqp_reference,
)


def _bias_coordinates(
    rotation: np.ndarray,
    nominal: np.ndarray,
    stage_target: np.ndarray,
    frame: np.ndarray,
) -> np.ndarray:
    return (
        rotation_tolerance_coordinates(rotation, stage_target, frame)
        - rotation_tolerance_coordinates(nominal, stage_target, frame)
    )


def _with_released_coordinates(
    rotation: np.ndarray,
    stage_target: np.ndarray,
    frame: np.ndarray,
    coordinates: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    result = rotation_tolerance_coordinates(rotation, stage_target, frame)
    result[np.asarray(mask, dtype=bool)] = np.asarray(coordinates, dtype=float)[
        np.asarray(mask, dtype=bool)
    ]
    return rotation_from_tolerance_coordinates(stage_target, frame, result)


def test_mask_projection_is_generic_for_all_eight_masks() -> None:
    frame = rotation_matrix(np.array((0.31, -0.24, 0.17)))
    stage_target = rotation_matrix(np.array((0.18, -0.13, 0.22)))
    nominal_coordinates = np.array((-0.22, 0.09, 0.14))
    raw_coordinates = np.array((0.43, -0.36, 0.28))
    nominal = rotation_from_tolerance_coordinates(
        stage_target, frame, nominal_coordinates,
    )
    raw = rotation_from_tolerance_coordinates(
        stage_target, frame, raw_coordinates,
    )

    for values in itertools.product((False, True), repeat=3):
        mask = np.asarray(values, dtype=bool)
        corrected, diagnostics = project_pre_sqp_reference(
            raw, nominal, frame, mask,
        )
        coordinates = rotation_tolerance_coordinates(
            corrected, nominal, frame,
        )
        candidate_coordinates = rotation_tolerance_coordinates(
            raw, nominal, frame,
        )
        expected = np.where(mask, candidate_coordinates, 0.0)
        np.testing.assert_allclose(
            coordinates, expected, atol=1e-10,
        )
        np.testing.assert_allclose(
            diagnostics.projected_release_tolerance_frame,
            expected,
            atol=1e-10,
        )
        assert diagnostics.non_tolerance_residual_rad <= 1e-10


def test_single_and_double_axis_history_never_leak_after_base_left_actions() -> None:
    frame = rotation_matrix(np.array((0.27, -0.18, 0.33)))
    stage_target = rotation_matrix(np.array((-0.14, 0.11, -0.08)))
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
        state = PreSQPReferenceState(executed)
        semantic_key = ("adjust_bottle", "pregrasp")
        for index, action in enumerate(actions):
            corrected, diagnostics = state.advance(
                executed,
                action,
                stage_target,
                frame,
                mask,
                semantic_key=semantic_key,
            )
            coordinates = _bias_coordinates(
                corrected, state.pre_sqp_rotation_reference, stage_target, frame,
            )
            np.testing.assert_allclose(coordinates[~mask], 0.0, atol=1e-10)
            assert diagnostics.non_tolerance_residual_rad <= 1e-10
            # Simulate SQP selecting the maximum legal release at each step.
            executed = _with_released_coordinates(
                corrected, stage_target, frame, release, mask,
            )
            if index:
                assert np.linalg.norm(
                    diagnostics.candidate_error_tolerance_frame[~mask],
                ) > 1e-5


def test_zero_and_full_tolerance_are_exact_limit_cases() -> None:
    frame = rotation_matrix(np.array((0.14, 0.29, -0.17)))
    stage_target = rotation_matrix(np.array((0.17, -0.12, 0.23)))
    nominal = rotation_from_tolerance_coordinates(
        stage_target, frame, np.array((-0.11, 0.07, 0.31)),
    )
    raw = rotation_from_tolerance_coordinates(
        stage_target, frame, np.array((0.33, -0.26, 0.19)),
    )

    zero, _ = project_pre_sqp_reference(
        raw, nominal, frame, np.zeros(3, dtype=bool),
    )
    full, _ = project_pre_sqp_reference(
        raw, nominal, frame, np.ones(3, dtype=bool),
    )
    np.testing.assert_allclose(zero, nominal, atol=1e-10)
    np.testing.assert_allclose(full, raw, atol=1e-10)


def test_mask_011_pre_sqp_reference_removes_strict_axis_leakage() -> None:
    frame = rotation_matrix(np.array((0.0, 0.0, 0.47)))
    stage_target = frame @ np.diag((-1.0, 1.0, -1.0))
    mask = np.array((False, True, True))
    pre_sqp_state = PreSQPReferenceState(stage_target)
    semantic_key = ("upright_cylinder", "pregrasp")
    pre_sqp_state.reset(
        stage_target,
        semantic_key=semantic_key,
        ranged_axes=mask,
        nominal_rotation_reference=stage_target,
        tolerance_frame=frame,
    )
    # This is the characteristic old mixed-chart result: relative-nominal
    # roll is nearly zero, but the fixed-stage chart contains large roll.
    leaked = rotation_from_tolerance_coordinates(
        stage_target,
        frame,
        np.radians((31.32, 30.0, 42.0)),
    )
    corrected, diagnostics = pre_sqp_state.advance(
        leaked,
        np.zeros(3),
        stage_target,
        frame,
        mask,
        semantic_key=semantic_key,
    )
    coordinates = rotation_tolerance_coordinates(
        corrected, stage_target, frame,
    )
    np.testing.assert_allclose(
        np.degrees(coordinates), (0.0, 30.0, 42.0), atol=1e-9,
    )
    assert abs(float(corrected[:, 1] @ frame[:, 2])) <= 1e-12
    assert diagnostics.non_tolerance_residual_rad <= 1e-12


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
    pre_sqp_state = PreSQPReferenceState(zero_tolerance)
    pre_sqp_state.reset(
        zero_tolerance,
        semantic_key=semantic_key,
        ranged_axes=mask,
        nominal_rotation_reference=zero_tolerance,
        tolerance_frame=frame,
    )

    corrected, diagnostics = advance_pre_sqp_rotation_reference(
        tolerance,
        pre_sqp_state,
        previous_optimized,
        np.zeros(3),
        semantic_key=semantic_key,
    )

    np.testing.assert_allclose(corrected, previous_optimized, atol=1e-10)
    assert not np.allclose(corrected, measured_with_lag, atol=1e-6)
    np.testing.assert_allclose(
        diagnostics.pre_sqp_error_tolerance_frame,
        np.radians((0.0, 0.0, 36.0)),
        atol=1e-10,
    )


def test_only_semantic_stage_changes_reanchor_at_executed_pose() -> None:
    first_frame = rotation_matrix(np.array((0.21, -0.12, 0.06)))
    second_frame = rotation_matrix(np.array((-0.09, 0.18, 0.15)))
    first_target = rotation_matrix(np.array((-0.13, 0.07, 0.16)))
    second_target = rotation_matrix(np.array((0.08, -0.11, 0.19)))
    first_mask = np.array((True, False, False))
    second_mask = np.array((False, False, True))
    executed = rotation_matrix(np.array((0.16, -0.23, 0.11)))
    state = PreSQPReferenceState(executed)
    corrected, first = state.advance(
        executed,
        np.array((0.08, -0.03, 0.04)),
        first_target,
        first_frame,
        first_mask,
        semantic_key=(0, 0),
    )
    assert first.reference_reset
    executed = _with_released_coordinates(
        corrected,
        first_target,
        first_frame,
        np.array((0.55, 0.0, 0.0)),
        first_mask,
    )

    corrected, changed = state.advance(
        executed,
        np.zeros(3),
        second_target,
        second_frame,
        second_mask,
        semantic_key=(2, 0),
    )
    assert changed.reference_reset
    np.testing.assert_allclose(corrected, executed, atol=1e-10)
    np.testing.assert_allclose(
        _bias_coordinates(
            corrected, state.pre_sqp_rotation_reference, second_target, second_frame,
        ),
        np.zeros(3),
        atol=1e-10,
    )

    # A mask-only change is cycle context and must retain the stage snapshot.
    stage_snapshot = state.stage_handoff_relative_rotation_base.copy()
    next_mask = np.array((True, False, True))
    corrected, mask_changed = state.advance(
        executed,
        np.zeros(3),
        second_target,
        second_frame,
        next_mask,
        semantic_key=(2, 0),
    )
    assert not mask_changed.reference_reset
    np.testing.assert_allclose(
        state.stage_handoff_relative_rotation_base, stage_snapshot,
    )


def test_same_stage_target_and_frame_update_reexpresses_without_reset() -> None:
    first_frame = rotation_matrix(np.array((0.21, -0.12, 0.06)))
    second_frame = rotation_matrix(np.array((-0.09, 0.18, 0.15)))
    first_target = rotation_matrix(np.array((-0.13, 0.07, 0.16)))
    second_target = rotation_matrix(np.array((0.08, -0.11, 0.19)))
    mask = np.array((False, True, True))
    semantic_key = ("upright_cylinder", "pregrasp")
    optimized = rotation_matrix(np.array((0.16, -0.23, 0.11)))
    state = PreSQPReferenceState(optimized)

    corrected, initialized = state.advance(
        optimized,
        np.array((0.08, -0.03, 0.04)),
        first_target,
        first_frame,
        mask,
        semantic_key=semantic_key,
    )
    assert initialized.reference_reset
    old_pre_sqp_reference = state.pre_sqp_rotation_reference.copy()
    optimized = _with_released_coordinates(
        corrected,
        first_target,
        first_frame,
        np.array((0.0, 0.55, -0.37)),
        mask,
    )

    corrected, chart_updated = state.advance(
        optimized,
        np.zeros(3),
        second_target,
        second_frame,
        mask,
        semantic_key=semantic_key,
    )
    assert not chart_updated.reference_reset
    assert not np.allclose(
        state.pre_sqp_rotation_reference, old_pre_sqp_reference, atol=1e-12,
    )
    cycle_reference = stage_reference_rotation(
        state.stage_handoff_relative_rotation_base,
        state.nominal_rotation_reference,
    )
    corrected_coordinates = rotation_tolerance_coordinates(
        corrected, cycle_reference, second_frame,
    )
    np.testing.assert_allclose(
        corrected_coordinates,
        chart_updated.projected_release_tolerance_frame,
        atol=1e-10,
    )


def test_adjust_bottle_max_release_respects_pre_and_post_masks() -> None:
    """Core bottle case: release each declared axis at a large stage bound."""
    frame = rotation_matrix(np.array((0.34, -0.27, 0.12)))
    stage_target = rotation_matrix(np.array((0.09, -0.16, 0.21)))
    executed = rotation_matrix(np.array((-0.18, 0.24, -0.09)))
    state = PreSQPReferenceState(executed)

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
            stage_target,
            frame,
            pre_mask,
            semantic_key=("adjust_bottle", "pregrasp"),
        )
        coordinates = _bias_coordinates(
            corrected, state.pre_sqp_rotation_reference, stage_target, frame,
        )
        assert abs(coordinates[2]) <= 1e-10
        baseline_leakage.append(
            abs(float(diagnostics.candidate_error_tolerance_frame[2]))
        )
        executed = _with_released_coordinates(
            corrected, stage_target, frame, pre_release, pre_mask,
        )
    assert max(baseline_leakage) > 1e-4

    post_mask = np.array((False, False, True))
    corrected, reset = state.advance(
        executed,
        np.radians((6.0, -10.0, 8.0)),
        stage_target,
        frame,
        post_mask,
        semantic_key=("adjust_bottle", "postgrasp"),
    )
    assert reset.reference_reset
    np.testing.assert_allclose(
        _bias_coordinates(
            corrected, state.pre_sqp_rotation_reference, stage_target, frame,
        ),
        np.zeros(3),
        atol=1e-10,
    )
    executed = _with_released_coordinates(
        corrected,
        stage_target,
        frame,
        np.radians((0.0, 0.0, 45.0)),
        post_mask,
    )
    corrected, _ = state.advance(
        executed,
        np.radians((-9.0, 7.0, 12.0)),
        stage_target,
        frame,
        post_mask,
        semantic_key=("adjust_bottle", "postgrasp"),
    )
    coordinates = _bias_coordinates(
        corrected, state.pre_sqp_rotation_reference, stage_target, frame,
    )
    np.testing.assert_allclose(coordinates[:2], 0.0, atol=1e-10)
