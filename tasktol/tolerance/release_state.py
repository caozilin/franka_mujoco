"""Stage-relative SO(3) rotation release state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Hashable

import numpy as np

from ..geometry import stage_relative_rotation_coordinates, stage_reference_rotation


@dataclass(frozen=True)
class RotationReleaseCandidate:
    """Pure values for one candidate under the current frozen cycle frame."""

    rotation: np.ndarray
    stage_relative_error_fixed_xyz_rad: np.ndarray
    current_tolerance_release_rad: np.ndarray


@dataclass
class RotationReleaseState:
    """Persistent physical state for one active manipulation stage."""

    frame: np.ndarray = field(default_factory=lambda: np.eye(3))
    mask: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=bool))
    negative_limits: np.ndarray = field(default_factory=lambda: np.zeros(3))
    positive_limits: np.ndarray = field(default_factory=lambda: np.zeros(3))
    stage_handoff_relative_rotation_base: np.ndarray = field(default_factory=lambda: np.eye(3))
    anchor_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    cycle_stage_relative_error: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cycle_correction_direction: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=int))
    stage_key: Hashable | None = None
    rotation_for_joint: Callable[[np.ndarray], np.ndarray] | None = field(default=None, repr=False, compare=False)

    def reset(self) -> None:
        self.frame = np.eye(3)
        self.mask = np.zeros(3, dtype=bool)
        self.negative_limits = np.zeros(3)
        self.positive_limits = np.zeros(3)
        self.stage_handoff_relative_rotation_base = np.eye(3)
        self.anchor_rotation = np.eye(3)
        self.cycle_stage_relative_error = np.zeros(3)
        self.cycle_correction_direction = np.zeros(3, dtype=int)
        self.stage_key = None

    def stage_reference_rotation(self, nominal_rotation: np.ndarray) -> np.ndarray:
        return stage_reference_rotation(self.stage_handoff_relative_rotation_base, nominal_rotation)

    def begin_stage(
        self,
        stage_key: Hashable,
        tolerance_frame: np.ndarray,
        mask: np.ndarray,
        negative_limits: np.ndarray,
        positive_limits: np.ndarray,
        last_accepted_joint_command: np.ndarray,
        rotation_for_joint: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        optimized_rotation: np.ndarray,
        nominal_rotation: np.ndarray,
    ) -> None:
        """Reset stage-local state and capture the physical handoff snapshot."""
        frame = np.asarray(tolerance_frame, dtype=float)
        mask = np.asarray(mask, dtype=bool)
        negative = np.asarray(negative_limits, dtype=float)
        positive = np.asarray(positive_limits, dtype=float)
        if frame.shape != (3, 3) or mask.shape != (3,):
            raise ValueError("Release frame must be 3x3 and mask must have shape (3,)")
        if negative.shape != (3,) or positive.shape != (3,):
            raise ValueError("Release limits must have shape (3,)")
        evaluator = rotation_for_joint or self.rotation_for_joint
        optimized = np.asarray(optimized_rotation, dtype=float)
        nominal = np.asarray(nominal_rotation, dtype=float)
        if optimized.shape != (3, 3) or nominal.shape != (3, 3):
            raise ValueError("Handoff rotations must have shape (3, 3)")
        self.frame = frame.copy()
        self.mask = mask.copy()
        self.negative_limits = -np.abs(negative)
        self.positive_limits = np.abs(positive)
        self.stage_handoff_relative_rotation_base = optimized @ nominal.T
        self.anchor_rotation = optimized.copy()
        self.cycle_stage_relative_error = np.zeros(3)
        self.cycle_correction_direction = np.zeros(3, dtype=int)
        self.stage_key = stage_key
        self.rotation_for_joint = evaluator

    def update_cycle(
        self,
        tolerance_frame: np.ndarray,
        mask: np.ndarray,
        negative_limits: np.ndarray,
        positive_limits: np.ndarray,
    ) -> None:
        """Refresh cycle-varying tolerance data without rebasing the stage.

        The handoff snapshot and ``stage_key`` identify the physical stage and
        therefore remain unchanged while the tolerance estimator evolves.  The
        EMA frame, released-axis mask, and signed limits are observations for
        the current outer cycle and must be visible to both release triggering
        and the SQP Jacobian.
        """
        frame = np.asarray(tolerance_frame, dtype=float)
        mask_array = np.asarray(mask, dtype=bool)
        negative = np.asarray(negative_limits, dtype=float)
        positive = np.asarray(positive_limits, dtype=float)
        if frame.shape != (3, 3) or mask_array.shape != (3,):
            raise ValueError("Release frame must be 3x3 and mask must have shape (3,)")
        if negative.shape != (3,) or positive.shape != (3,):
            raise ValueError("Release limits must have shape (3,)")
        self.frame = frame.copy()
        self.mask = mask_array.copy()
        self.negative_limits = -np.abs(negative)
        self.positive_limits = np.abs(positive)

    def prepare_cycle(self, current_rotation: np.ndarray, nominal_rotation: np.ndarray) -> np.ndarray:
        """Freeze this cycle's stage-relative error and trigger directions."""
        error = stage_relative_rotation_coordinates(
            current_rotation, nominal_rotation,
            self.stage_handoff_relative_rotation_base, self.frame,
        )
        direction = np.zeros(3, dtype=int)
        direction[self.mask & (error > self.positive_limits)] = -1
        direction[self.mask & (error < self.negative_limits)] = 1
        self.cycle_stage_relative_error = error.copy()
        self.cycle_correction_direction = direction
        return error.copy()

    def candidate(self, q: np.ndarray, nominal_rotation: np.ndarray) -> RotationReleaseCandidate:
        """Compute the complete stage-relative error without mutation."""
        command = np.asarray(q, dtype=float)
        if command.shape == (3, 3):
            rotation = command
        elif self.rotation_for_joint is not None:
            rotation = np.asarray(self.rotation_for_joint(command), dtype=float)
        else:
            raise ValueError("A joint-to-rotation evaluator is required")
        error = stage_relative_rotation_coordinates(
            rotation, nominal_rotation,
            self.stage_handoff_relative_rotation_base, self.frame,
        )
        return RotationReleaseCandidate(
            rotation=rotation.copy(),
            stage_relative_error_fixed_xyz_rad=error.copy(),
            current_tolerance_release_rad=np.where(self.mask, error, 0.0),
        )

    def commit(self, q_solution: np.ndarray) -> None:
        """Commit only the accepted physical command for warm-start continuity."""
        command = np.asarray(q_solution, dtype=float)
        if command.shape == (3, 3):
            self.anchor_rotation = command.copy()
        elif self.rotation_for_joint is not None:
            self.anchor_rotation = np.asarray(self.rotation_for_joint(command), dtype=float).copy()
        else:
            raise ValueError("A joint-to-rotation evaluator is required")
