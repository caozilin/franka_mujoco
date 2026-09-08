"""Shared live/headless rotational-tolerance control operations."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Hashable

import numpy as np

from ..control.ranged_ik.types import AxisTask
from ..geometry import rotation_matrix
from .state import (
    RotationalToleranceState,
    PreSQPReferenceDiagnostics,
    PreSQPReferenceState,
)
from .projection import projected_release_target, stage_handoff_target


def advance_reference_pose(
    position: np.ndarray,
    rotation: np.ndarray,
    action: np.ndarray,
    *,
    tolerance: RotationalToleranceState | None = None,
    dt: float | None = None,
    pre_sqp_reference_state: PreSQPReferenceState | None = None,
    semantic_key: Hashable | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance the sole controller reference by one base-frame increment.

    Rotation is unconditionally left-multiplied. Absolute planner frames and
    source-frame switches are intentionally absent from this API. Runtime
    control, simulation and benchmarks must all integrate the same incremental
    action from the previously released reference.  When tolerance is active,
    this records rotational intent before applying the nominal increment; the
    optimizer projection is performed separately after the solve.  Supplying
    ``pre_sqp_reference_state`` builds the pre-SQP orientation reference from the
    previous optimized pose and the nominal reference. Physical FK
    feedback remains an observation input and never replaces this reference.
    """
    position_array = np.asarray(position, dtype=float)
    rotation_array = np.asarray(rotation, dtype=float)
    action_array = np.asarray(action, dtype=float)
    if position_array.shape != (3,) or rotation_array.shape != (3, 3):
        raise ValueError("Reference pose must contain a 3-vector and 3x3 rotation")
    if action_array.shape not in ((6,), (7,)) or not np.all(np.isfinite(action_array)):
        raise ValueError("Reference action must contain six or seven finite values")
    rotation_action = action_array[3:6]
    if tolerance is not None:
        if dt is None or not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("A positive finite dt is required with tolerance")
        tolerance.update_intent(rotation_action, float(dt))
        if pre_sqp_reference_state is None:
            advanced_rotation = tolerance.apply_increment(
                rotation_array, rotation_action,
            )
        else:
            if semantic_key is None:
                raise ValueError(
                    "Pre-SQP reference propagation requires semantic_key",
                )
            advanced_rotation, _ = pre_sqp_reference_state.advance(
                rotation_array,
                rotation_action,
                tolerance.target,
                tolerance.frame,
                tolerance.ranged,
                semantic_key=semantic_key,
            )
    elif pre_sqp_reference_state is not None:
        raise ValueError("Pre-SQP propagation requires rotational tolerance state")
    else:
        delta = rotation_matrix(rotation_action)
        advanced_rotation = delta @ rotation_array
    return position_array + action_array[:3], advanced_rotation


def advance_pre_sqp_rotation_reference(
    tolerance: RotationalToleranceState,
    pre_sqp_reference_state: PreSQPReferenceState,
    optimized_rotation_reference: np.ndarray,
    rotation_action: np.ndarray,
    *,
    semantic_key: Hashable,
) -> tuple[np.ndarray, PreSQPReferenceDiagnostics]:
    """Build the pre-SQP rotation reference without pose translation."""
    return pre_sqp_reference_state.advance(
        optimized_rotation_reference,
        rotation_action,
        tolerance.target,
        tolerance.frame,
        tolerance.ranged,
        semantic_key=semantic_key,
    )


def configure_rotation_axis_tasks(
    tolerance: RotationalToleranceState,
    target_rotation: np.ndarray,
    controllers: Iterable[object],
) -> tuple[AxisTask, AxisTask, AxisTask]:
    """Build once and install the exact same live tasks on every backend."""
    tasks = tuple(
        tolerance.task(
            axis,
            target_rotation,
            target_rotation,
            target_rotation,
        )
        for axis in range(3)
    )
    for controller in controllers:
        for axis, task in enumerate(tasks):
            controller.set_axis_task(axis + 3, task)
    return tasks  # type: ignore[return-value]


def project_rotation_cycle_target(
    tolerance: RotationalToleranceState,
    planned_rotation: np.ndarray,
    optimized_rotation: np.ndarray,
    tasks: tuple[AxisTask, AxisTask, AxisTask],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the UI's sole-target projection after one optimizer cycle."""
    if not np.any(tolerance.ranged):
        return np.asarray(planned_rotation, dtype=float).copy(), np.zeros(3)
    lower = np.asarray([
        task.absolute_lower
        if task.absolute_lower is not None else -np.inf
        for task in tasks
    ])
    upper = np.asarray([
        task.absolute_upper
        if task.absolute_upper is not None else np.inf
        for task in tasks
    ])
    return projected_release_target(
        planned_rotation,
        optimized_rotation,
        tolerance.frame,
        tolerance.ranged,
        lower,
        upper,
        reference_rotation=tolerance.target,
    )


def handoff_rotation_phase(
    tolerance: RotationalToleranceState,
    previous_stage: int,
    new_stage: int,
    planned_rotation: np.ndarray,
    instantaneous_rotation: np.ndarray,
    previous_ranged: np.ndarray | None = None,
) -> np.ndarray:
    """Run the common phase handoff and bias capture used by UI and rollout."""
    handed_off = stage_handoff_target(
        planned_rotation,
        instantaneous_rotation,
        (
            tolerance.ranged
            if previous_ranged is None
            else np.asarray(previous_ranged, dtype=bool)
        ),
        stage_changed=previous_stage != new_stage,
    )
    tolerance.handle_phase_transition(
        previous_stage,
        new_stage,
        handed_off,
        handed_off,
    )
    return handed_off


__all__ = (
    "advance_reference_pose",
    "advance_pre_sqp_rotation_reference",
    "configure_rotation_axis_tasks",
    "handoff_rotation_phase",
    "project_rotation_cycle_target",
)
