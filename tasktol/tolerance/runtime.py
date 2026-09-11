"""Shared live/headless rotational-tolerance control operations."""

from __future__ import annotations

from collections.abc import Iterable
import numpy as np

from ..control.ranged_ik.types import AxisTask, TaskKind
from ..geometry import rotation_matrix
from .state import RotationalToleranceState


def advance_reference_pose(
    position: np.ndarray,
    rotation: np.ndarray,
    action: np.ndarray,
    *,
    tolerance: RotationalToleranceState | None = None,
    dt: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance the independent nominal planner reference by one increment.

    Rotation is unconditionally left-multiplied. Absolute planner frames and
    source-frame switches are intentionally absent from this API. Runtime
    control, simulation and benchmarks must all integrate the same incremental
    action from the previous nominal reference. When tolerance is active,
    this records rotational intent before applying the nominal increment; the
    physical FK feedback remains an observation input and never replaces this
    nominal reference.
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
        advanced_rotation = tolerance.apply_increment(
            rotation_array, rotation_action,
        )
    else:
        delta = rotation_matrix(rotation_action)
        advanced_rotation = delta @ rotation_array
    return position_array + action_array[:3], advanced_rotation


def configure_rotation_axis_tasks(
    tolerance: RotationalToleranceState,
    controllers: Iterable[object],
) -> tuple[tuple[AxisTask, AxisTask, AxisTask], np.ndarray]:
    """Install final tasks and derive their sole release/constraint mask."""
    tasks = (
        tolerance.task(0),
        tolerance.task(1),
        tolerance.task(2),
    )
    for controller in controllers:
        for axis, task in enumerate(tasks):
            controller.set_axis_task(axis + 3, task)
    release_mask = np.fromiter(
        (task.kind is TaskKind.FLAT_RANGE for task in tasks),
        dtype=bool,
        count=3,
    )
    return tasks, release_mask


__all__ = (
    "advance_reference_pose",
    "configure_rotation_axis_tasks",
)
