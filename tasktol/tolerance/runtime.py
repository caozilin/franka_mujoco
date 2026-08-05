"""Shared live/headless rotational-tolerance control operations."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..control.ranged_ik.types import AxisTask
from .state import (
    RotationalToleranceState,
    projected_release_target,
    stage_handoff_target,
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
    "configure_rotation_axis_tasks",
    "handoff_rotation_phase",
    "project_rotation_cycle_target",
)
