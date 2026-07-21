"""Immutable TaskTol-VLA tolerance annotations.

These types describe labels, not optimizer state. A task tolerance is an
orientation offset from a VLA nominal target, expressed along an independently
annotated tolerance frame. Zero half-width means Specific; a positive
half-width means a symmetric ranged direction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..tasks.phases import ManipulationPhase


def _vector3(value: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float).copy()
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite three-vector")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class StageTolerance:
    """One stable phase's target, coordinate frame, and symmetric bounds."""

    phase: ManipulationPhase
    target_rotation_vector_base_rad: np.ndarray
    tolerance_frame_rotation_vector_base_rad: np.ndarray
    symmetric_limits_rad: np.ndarray

    def __post_init__(self) -> None:
        if self.phase is ManipulationPhase.TRANSITION:
            raise ValueError("Transition inherits a neighbouring stable-phase annotation")
        target = _vector3(self.target_rotation_vector_base_rad, "target rotation")
        frame = _vector3(self.tolerance_frame_rotation_vector_base_rad, "tolerance frame")
        limits = _vector3(self.symmetric_limits_rad, "symmetric limits")
        if np.any(limits < 0.0):
            raise ValueError("Tolerance limits cannot be negative")
        object.__setattr__(self, "target_rotation_vector_base_rad", target)
        object.__setattr__(self, "tolerance_frame_rotation_vector_base_rad", frame)
        object.__setattr__(self, "symmetric_limits_rad", limits)

    @property
    def ranged_axes(self) -> np.ndarray:
        return self.symmetric_limits_rad > 0.0


@dataclass(frozen=True)
class TaskTolerance:
    """Free/Attached tolerance labels for one pick-and-place subtask."""

    free: StageTolerance
    attached: StageTolerance

    def __post_init__(self) -> None:
        if self.free.phase is not ManipulationPhase.FREE:
            raise ValueError("free annotation must use the Free phase")
        if self.attached.phase is not ManipulationPhase.ATTACHED:
            raise ValueError("attached annotation must use the Attached phase")

    def stable_stage(self, phase: ManipulationPhase) -> StageTolerance:
        if phase is ManipulationPhase.FREE:
            return self.free
        if phase is ManipulationPhase.ATTACHED:
            return self.attached
        raise ValueError("Transition annotations are assigned from the nearest stable stage")
