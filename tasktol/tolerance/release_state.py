"""Stage-local SO(3) tolerance release state.

Rotations are the authoritative state for kinematics. Euler coordinates are
used for the fixed-XYZ release chart, and cumulative tolerance release is
retained explicitly as stage state and telemetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Hashable

import numpy as np

from ..geometry import (
    fixed_xyz_rotation_angles,
    fixed_xyz_rotation_matrix,
    nominal_rotation_coordinates,
    rotation_increment_coordinates,
)


@dataclass(frozen=True)
class RotationReleaseCandidate:
    """Pure candidate values computed against the current nominal rotation."""

    increment: np.ndarray
    nominal_increment: np.ndarray
    # Legacy field name; contains the full nominal-relative error.
    release_increment: np.ndarray
    # Masked current release coordinates, retained for telemetry/API users.
    cumulative_tolerance_release: np.ndarray
    rotation: np.ndarray
    cumulative_tolerance_release_rotation: np.ndarray | None = None


@dataclass
class RotationReleaseState:
    """Mutable release state owned by one manipulation stage.

    ``anchor_rotation`` is retained for SQP warm-start continuity.  It is not
    the release reference.  Release is always measured against the nominal
    rotation supplied for the current control cycle.
    """

    frame: np.ndarray = field(default_factory=lambda: np.eye(3))
    mask: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=bool))
    negative_limits: np.ndarray = field(default_factory=lambda: np.zeros(3))
    positive_limits: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cumulative_tolerance_release: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # Matrix form is authoritative for accepted release state.  The Euler
    # The matrix form below is a derived telemetry value.
    cumulative_tolerance_release_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    anchor_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    cycle_nominal_error: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cycle_correction_direction: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=int),
    )
    # Bias captured at Grasp -> Postgrasp.  It is subtracted from the
    # optimizer-vs-nominal release coordinate, never from physical FK error.
    release_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    stage_key: Hashable | None = None
    rotation_for_joint: Callable[[np.ndarray], np.ndarray] | None = field(
        default=None, repr=False, compare=False,
    )

    def reset(self) -> None:
        """Discard the active stage and cumulative tolerance release history."""
        self.frame = np.eye(3)
        self.mask = np.zeros(3, dtype=bool)
        self.negative_limits = np.zeros(3, dtype=float)
        self.positive_limits = np.zeros(3, dtype=float)
        self.cumulative_tolerance_release = np.zeros(3, dtype=float)
        self.cumulative_tolerance_release_rotation = np.eye(3)
        self.anchor_rotation = np.eye(3)
        self.cycle_nominal_error = np.zeros(3, dtype=float)
        self.cycle_correction_direction = np.zeros(3, dtype=int)
        self.release_bias = np.zeros(3, dtype=float)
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
        # non-negative magnitudes. Store signed trigger boundaries here; they
        # are not ordinary release feasibility bounds.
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
        self.cumulative_tolerance_release = np.zeros(3, dtype=float)
        self.cumulative_tolerance_release_rotation = np.eye(3)
        self.anchor_rotation = anchor.copy()
        self.cycle_nominal_error = np.zeros(3, dtype=float)
        self.cycle_correction_direction = np.zeros(3, dtype=int)
        self.release_bias = np.zeros(3, dtype=float)
        self.stage_key = stage_key
        self.rotation_for_joint = evaluator

    def prepare_cycle(
        self,
        current_rotation: np.ndarray,
        nominal_rotation: np.ndarray,
    ) -> np.ndarray:
        """Select one-sided correction directions from the current pose.

        Direction ``-1`` means the accepted pose is beyond the positive
        tolerance and the next solve may only reduce that coordinate.  ``+1``
        is the symmetric negative-side case.  A zero direction leaves the
        normal flat tolerance active.  This is deliberately a per-cycle
        decision; it never accumulates Euler coordinates.
        """
        current = np.asarray(current_rotation, dtype=float)
        nominal = np.asarray(nominal_rotation, dtype=float)
        if current.shape != (3, 3) or nominal.shape != (3, 3):
            raise ValueError("Cycle rotations must have shape (3, 3)")
        error = nominal_rotation_coordinates(current, nominal, self.frame) - self.release_bias
        direction = np.zeros(3, dtype=int)
        direction[self.mask & (error > self.positive_limits)] = -1
        direction[self.mask & (error < self.negative_limits)] = 1
        self.cycle_nominal_error = error.copy()
        self.cycle_correction_direction = direction
        return error.copy()

    def candidate(
        self,
        q: np.ndarray,
        nominal_increment: np.ndarray | None = None,
        nominal_rotation: np.ndarray | None = None,
    ) -> RotationReleaseCandidate:
        """Compute nominal-relative release coordinates without mutation.

        ``nominal_increment`` is retained as a backwards-compatible fallback
        for callers that have not yet been migrated.  New callers must pass
        the absolute ``nominal_rotation`` for the current cycle.
        """
        command = np.asarray(q, dtype=float)
        if command.shape == (3, 3):
            rotation = command
        elif self.rotation_for_joint is not None:
            rotation = np.asarray(self.rotation_for_joint(command), dtype=float)
        else:
            raise ValueError("A joint-to-rotation evaluator is required")
        if rotation.shape != (3, 3):
            raise ValueError("Candidate rotation must have shape (3, 3)")
        relative = self.frame.T @ rotation @ self.anchor_rotation.T @ self.frame
        increment = fixed_xyz_rotation_angles(relative)
        if nominal_rotation is not None:
            nominal_matrix = np.asarray(nominal_rotation, dtype=float)
            if nominal_matrix.shape != (3, 3):
                raise ValueError("Nominal rotation must have shape (3, 3)")
            release_increment = nominal_rotation_coordinates(rotation, nominal_matrix, self.frame)
        else:
            if nominal_increment is None:
                raise ValueError("A nominal rotation or increment is required")
            nominal = np.asarray(nominal_increment, dtype=float)
            if nominal.shape != (3,):
                raise ValueError("Nominal increment must have shape (3,)")
            # The optimizer's release residual is one-cycle only: subtract
            # this action's nominal chart increment from the anchored
            # candidate increment. Accumulation is telemetry/budget state,
            # never the loss fed back into the optimizer.
            nominal_frame = rotation_increment_coordinates(nominal, self.frame)
            release_increment = increment - nominal_frame
        release_increment = release_increment - self.release_bias
        step = np.where(self.mask, release_increment, 0.0)
        # ``cumulative_tolerance_release`` is the stage-total accepted release in the fixed
        # chart; the optimizer still consumes only the per-cycle increment
        # above.
        cumulative = self.cumulative_tolerance_release + step
        cumulative = np.where(
            self.mask,
            cumulative,
            0.0,
        )
        return RotationReleaseCandidate(
            increment=increment.copy(),
            nominal_increment=release_increment.copy(),
            release_increment=release_increment.copy(),
            cumulative_tolerance_release=cumulative.copy(),
            rotation=rotation.copy(),
            cumulative_tolerance_release_rotation=fixed_xyz_rotation_matrix(cumulative),
        )

    def commit(self, q_solution: np.ndarray, candidate_release: RotationReleaseCandidate | np.ndarray) -> None:
        """Commit only an accepted optimizer command and its candidate release."""
        cumulative_release = (
            candidate_release.cumulative_tolerance_release
            if isinstance(candidate_release, RotationReleaseCandidate)
            else np.asarray(candidate_release, dtype=float)
        )
        if cumulative_release.shape != (3,) or not np.all(np.isfinite(cumulative_release)):
            raise ValueError("Candidate cumulative tolerance release must have shape (3,)")
        self.cumulative_tolerance_release = cumulative_release.copy()
        if (
            isinstance(candidate_release, RotationReleaseCandidate)
            and candidate_release.cumulative_tolerance_release_rotation is not None
        ):
            self.cumulative_tolerance_release_rotation = candidate_release.cumulative_tolerance_release_rotation.copy()
        else:
            # Legacy array callers have no matrix payload; derive it once at
            # the boundary and never use Euler addition thereafter.
            self.cumulative_tolerance_release_rotation = fixed_xyz_rotation_matrix(cumulative_release)
        command = np.asarray(q_solution, dtype=float)
        if command.shape == (3, 3):
            self.anchor_rotation = command.copy()
        elif self.rotation_for_joint is not None:
            self.anchor_rotation = np.asarray(self.rotation_for_joint(command), dtype=float).copy()
        else:
            raise ValueError("A joint-to-rotation evaluator is required")

    def cumulative_after_increment(self, increment: np.ndarray) -> np.ndarray:
        """Return masked release coordinates for compatibility.

        The argument is already the current nominal-relative residual.  No
        Euler or matrix state is retained here.
        """
        value = np.asarray(increment, dtype=float)
        if value.shape != (3,):
            raise ValueError("Release increment must have shape (3,)")
        return np.where(self.mask, value, 0.0)
