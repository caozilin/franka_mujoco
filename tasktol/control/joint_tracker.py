"""Decoupled joint-reference tracking for kinematic controller outputs."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class JointReferenceTrackerSettings:
    """Outer-loop gains around MuJoCo's existing joint position servos.

    The tracker never changes the planner reference.  It only biases the
    actuator command enough to remove the physical joint tracking residual.
    """

    proportional_gain: float = 0.35
    integral_gain_s: float = 2.0
    maximum_correction_rad: float = math.radians(10.0)
    integration_error_limit_rad: float = math.radians(12.0)

    def __post_init__(self) -> None:
        values = np.asarray((
            self.proportional_gain,
            self.integral_gain_s,
            self.maximum_correction_rad,
            self.integration_error_limit_rad,
        ), dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("Joint tracker settings must be finite and non-negative")
        if self.maximum_correction_rad <= 0.0:
            raise ValueError("maximum_correction_rad must be positive")


@dataclass(frozen=True)
class JointTrackingDiagnostics:
    maximum_error_rad: float
    maximum_correction_rad: float
    saturated: bool


class JointReferenceTracker:
    """Track an immutable joint reference through a bounded PI outer loop."""

    def __init__(
        self,
        joint_lower: np.ndarray,
        joint_upper: np.ndarray,
        settings: JointReferenceTrackerSettings = (
            JointReferenceTrackerSettings()
        ),
    ) -> None:
        self.joint_lower = np.asarray(joint_lower, dtype=float).copy()
        self.joint_upper = np.asarray(joint_upper, dtype=float).copy()
        if (
            self.joint_lower.ndim != 1
            or self.joint_upper.shape != self.joint_lower.shape
            or not np.all(np.isfinite(self.joint_lower))
            or not np.all(np.isfinite(self.joint_upper))
            or np.any(self.joint_lower >= self.joint_upper)
        ):
            raise ValueError("Joint tracker limits must be finite ordered vectors")
        self.settings = settings
        self._integral_error = np.zeros_like(self.joint_lower)

    def reset(self) -> None:
        self._integral_error[:] = 0.0

    @property
    def integral_error(self) -> np.ndarray:
        return self._integral_error.copy()

    def update(
        self,
        reference_q: np.ndarray,
        actual_q: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, JointTrackingDiagnostics]:
        reference = np.asarray(reference_q, dtype=float)
        actual = np.asarray(actual_q, dtype=float)
        if (
            reference.shape != self.joint_lower.shape
            or actual.shape != self.joint_lower.shape
            or not np.all(np.isfinite(reference))
            or not np.all(np.isfinite(actual))
            or not np.isfinite(dt)
            or dt <= 0.0
        ):
            raise ValueError("Joint tracker inputs must be finite and correctly shaped")

        error = reference - actual
        integrable_error = np.clip(
            error,
            -self.settings.integration_error_limit_rad,
            self.settings.integration_error_limit_rad,
        )
        proposed_integral = self._integral_error + integrable_error * dt
        if self.settings.integral_gain_s > 0.0:
            integral_limit = (
                self.settings.maximum_correction_rad
                / self.settings.integral_gain_s
            )
            proposed_integral = np.clip(
                proposed_integral, -integral_limit, integral_limit,
            )

        raw_correction = (
            self.settings.proportional_gain * error
            + self.settings.integral_gain_s * proposed_integral
        )
        correction = np.clip(
            raw_correction,
            -self.settings.maximum_correction_rad,
            self.settings.maximum_correction_rad,
        )
        unclipped_command = reference + correction
        command = np.clip(
            unclipped_command, self.joint_lower, self.joint_upper,
        )
        saturated_axes = (
            np.abs(raw_correction - correction) > 1.0e-12
        ) | (np.abs(unclipped_command - command) > 1.0e-12)

        # Conditional integration prevents windup when the requested
        # correction or the actuator command is already saturated and the
        # present error would push farther into that saturation.
        pushing_outward = saturated_axes & (
            np.sign(error) == np.sign(raw_correction)
        )
        self._integral_error[~pushing_outward] = proposed_integral[
            ~pushing_outward
        ]

        diagnostics = JointTrackingDiagnostics(
            maximum_error_rad=float(np.max(np.abs(error), initial=0.0)),
            maximum_correction_rad=float(
                np.max(np.abs(command - reference), initial=0.0)
            ),
            saturated=bool(np.any(saturated_axes)),
        )
        return command, diagnostics
