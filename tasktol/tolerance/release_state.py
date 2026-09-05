"""Stage-local cumulative SO(3) tolerance release state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Hashable

import numpy as np

from ..geometry import rotation_vector


@dataclass(frozen=True)
class RotationReleaseCandidate:
    """Pure candidate values computed against a release state's anchor."""

    increment: np.ndarray
    nominal_increment: np.ndarray
    release_increment: np.ndarray
    accumulated: np.ndarray
    rotation: np.ndarray


@dataclass
class RotationReleaseState:
    """Mutable cumulative release state owned by one manipulation stage."""

    frame: np.ndarray = field(default_factory=lambda: np.eye(3))
    mask: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=bool))
    negative_limits: np.ndarray = field(default_factory=lambda: np.zeros(3))
    positive_limits: np.ndarray = field(default_factory=lambda: np.zeros(3))
    accumulated: np.ndarray = field(default_factory=lambda: np.zeros(3))
    anchor_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    stage_key: Hashable | None = None
    rotation_for_joint: Callable[[np.ndarray], np.ndarray] | None = field(
        default=None, repr=False, compare=False,
    )

    def reset(self) -> None:
        """Discard the active stage and all accumulated release history."""
        self.frame = np.eye(3)
        self.mask = np.zeros(3, dtype=bool)
        self.negative_limits = np.zeros(3, dtype=float)
        self.positive_limits = np.zeros(3, dtype=float)
        self.accumulated = np.zeros(3, dtype=float)
        self.anchor_rotation = np.eye(3)
        self.stage_key = None

    def begin_stage(
        self,
        stage_key: Hashable,
        tolerance_frame: np.ndarray,
        mask: np.ndarray,
        negative_limits: np.ndarray,
        positive_limits: np.ndarray,
        last_accepted_joint_command: np.ndarray,
        rotation_for_joint: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        """Start (or restart) a stage and anchor it at the accepted command."""
        frame = np.asarray(tolerance_frame, dtype=float)
        mask = np.asarray(mask, dtype=bool)
        negative = np.asarray(negative_limits, dtype=float)
        positive = np.asarray(positive_limits, dtype=float)
        if frame.shape != (3, 3) or mask.shape != (3,):
            raise ValueError("Release frame must be 3x3 and mask must have shape (3,)")
        if negative.shape != (3,) or positive.shape != (3,):
            raise ValueError("Release limits must have shape (3,)")
        if np.any(np.isnan(negative)) or np.any(np.isnan(positive)):
            raise ValueError("Release limits must not be NaN")
        # RotationalToleranceState exposes directional tolerances as
        # non-negative magnitudes. Store the actual signed lower/upper bounds
        # in this state so SQP constraints can use them directly.
        negative = -np.abs(negative)
        positive = np.abs(positive)
        evaluator = rotation_for_joint or self.rotation_for_joint
        command = np.asarray(last_accepted_joint_command, dtype=float)
        if command.shape == (3, 3):
            anchor = command.copy()
        elif evaluator is not None:
            anchor = np.asarray(evaluator(command), dtype=float)
        else:
            raise ValueError("A joint-to-rotation evaluator is required for joint commands")
        if anchor.shape != (3, 3):
            raise ValueError("Anchor rotation must have shape (3, 3)")
        self.frame = frame.copy()
        self.mask = mask.copy()
        self.negative_limits = negative.copy()
        self.positive_limits = positive.copy()
        self.accumulated = np.zeros(3, dtype=float)
        self.anchor_rotation = anchor.copy()
        self.stage_key = stage_key
        self.rotation_for_joint = evaluator

    def candidate(self, q: np.ndarray, nominal_increment: np.ndarray) -> RotationReleaseCandidate:
        """Compute candidate increment and cumulative release without mutation."""
        command = np.asarray(q, dtype=float)
        if command.shape == (3, 3):
            rotation = command
        elif self.rotation_for_joint is not None:
            rotation = np.asarray(self.rotation_for_joint(command), dtype=float)
        else:
            raise ValueError("A joint-to-rotation evaluator is required")
        nominal = np.asarray(nominal_increment, dtype=float)
        if rotation.shape != (3, 3) or nominal.shape != (3,):
            raise ValueError("Candidate rotation must be 3x3 and nominal increment shape (3,)")
        increment = rotation_vector(self.frame.T @ rotation @ self.anchor_rotation.T @ self.frame)
        nominal_frame = self.frame.T @ nominal
        release_increment = increment - nominal_frame
        release_increment = np.where(self.mask, release_increment, 0.0)
        return RotationReleaseCandidate(
            increment=increment.copy(),
            nominal_increment=nominal_frame.copy(),
            release_increment=release_increment.copy(),
            accumulated=(self.accumulated + release_increment).copy(),
            rotation=rotation.copy(),
        )

    def commit(self, q_solution: np.ndarray, candidate_release: RotationReleaseCandidate | np.ndarray) -> None:
        """Commit only an accepted optimizer command and its candidate release."""
        accumulated = (
            candidate_release.accumulated
            if isinstance(candidate_release, RotationReleaseCandidate)
            else np.asarray(candidate_release, dtype=float)
        )
        if accumulated.shape != (3,) or not np.all(np.isfinite(accumulated)):
            raise ValueError("Candidate accumulated release must have shape (3,)")
        self.accumulated = accumulated.copy()
        command = np.asarray(q_solution, dtype=float)
        if command.shape == (3, 3):
            self.anchor_rotation = command.copy()
        elif self.rotation_for_joint is not None:
            self.anchor_rotation = np.asarray(self.rotation_for_joint(command), dtype=float).copy()
        else:
            raise ValueError("A joint-to-rotation evaluator is required")
