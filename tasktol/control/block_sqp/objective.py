from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..dls import TargetPose
from ..ranged_ik.kinematics import RobotKinematics
from ..ranged_ik.losses import groove, groove_derivative
from ..ranged_ik.objective import MotionState, ObjectiveSettings, RangedObjective
from ..ranged_ik.types import AxisTask


class BlockObjective:
    """Existing spatial objective plus true cross-knot motion differences."""

    def __init__(
        self,
        kinematics: RobotKinematics,
        targets: tuple[TargetPose, ...],
        tasks: tuple[tuple[AxisTask, ...], ...],
        tolerance_frames: tuple[np.ndarray | None, ...],
        q0: np.ndarray,
        previous_q: np.ndarray,
        previous_q2: np.ndarray,
        settings: ObjectiveSettings,
        lower: np.ndarray,
        upper: np.ndarray,
        derivative_epsilon: float,
        expensive_refresh_distance: float,
        release_steps: tuple[object | None, ...] | None = None,
    ) -> None:
        self.kinematics = kinematics
        self.targets = targets
        self.q0 = np.asarray(q0, dtype=float).copy()
        self.previous_q = np.asarray(previous_q, dtype=float).copy()
        self.previous_q2 = np.asarray(previous_q2, dtype=float).copy()
        self.settings = settings
        self.lower = lower
        self.upper = upper
        self.derivative_epsilon = derivative_epsilon
        self.expensive_refresh_distance = expensive_refresh_distance
        if release_steps is None:
            release_steps = (None,) * len(targets)
        if len(release_steps) != len(targets):
            raise ValueError("Every block target needs a release context.")
        spatial_settings = replace(
            settings,
            velocity_weight=0.0,
            acceleration_weight=0.0,
            jerk_weight=0.0,
        )
        self.spatial = tuple(
            RangedObjective(
                kinematics,
                target,
                np.ones(6, dtype=bool),
                MotionState(self.q0, self.q0, self.q0),
                spatial_settings,
                step_tasks,
                frame,
                dynamic_tolerance_penalty=True,
                rotation_release_step=release_steps[index],
            )
            for index, (target, step_tasks, frame) in enumerate(zip(
                targets, tasks, tolerance_frames, strict=True,
            ))
        )
        self.groove_loss = self.spatial[0].groove_loss

    @property
    def horizon(self) -> int:
        return len(self.targets)

    def _blocks(self, flat: np.ndarray) -> np.ndarray:
        return np.asarray(flat, dtype=float).reshape(self.horizon, self.q0.size)

    def _state(self, blocks: np.ndarray, index: int) -> np.ndarray:
        if index >= 1:
            return blocks[index - 1]
        if index == 0:
            return self.q0
        if index == -1:
            return self.previous_q
        if index == -2:
            return self.previous_q2
        raise IndexError(index)

    def _difference(
        self,
        blocks: np.ndarray,
        knot: int,
        coefficients: tuple[float, ...],
    ) -> np.ndarray:
        return sum(
            coefficient * self._state(blocks, knot - offset)
            for offset, coefficient in enumerate(coefficients)
        )

    def evaluate(
        self,
        flat: np.ndarray,
        include_breakdown: bool = False,
    ) -> float | tuple[float, dict[str, float]]:
        blocks = self._blocks(flat)
        parts: dict[str, float] = {}
        for objective, q in zip(self.spatial, blocks, strict=True):
            _, knot_parts = objective.evaluate(q, include_breakdown=True)
            for name, value in knot_parts.items():
                parts[name] = parts.get(name, 0.0) + float(value)

        motion_terms = (
            ("velocity", self.settings.velocity_weight, (1.0, -1.0)),
            (
                "acceleration",
                self.settings.acceleration_weight,
                (1.0, -2.0, 1.0),
            ),
            (
                "jerk",
                self.settings.jerk_weight,
                (1.0, -3.0, 3.0, -1.0),
            ),
        )
        for name, weight, coefficients in motion_terms:
            if weight == 0.0:
                continue
            value = 0.0
            for knot in range(1, self.horizon + 1):
                difference = self._difference(blocks, knot, coefficients)
                value += weight * (
                    float(groove(
                        np.linalg.norm(difference),
                        0.0,
                        self.groove_loss,
                    ))
                    + 1.0
                )
            parts[name] = value
        total = float(sum(parts.values()))
        return (total, parts) if include_breakdown else total

    def gradient(self, flat: np.ndarray) -> np.ndarray:
        blocks = self._blocks(flat)
        gradient = np.zeros_like(blocks)
        for index, (objective, q) in enumerate(
            zip(self.spatial, blocks, strict=True),
        ):
            gradient[index] += objective.gradient(
                q,
                self.derivative_epsilon,
                self.lower,
                self.upper,
                self.expensive_refresh_distance,
            )

        motion_terms = (
            (self.settings.velocity_weight, (1.0, -1.0)),
            (self.settings.acceleration_weight, (1.0, -2.0, 1.0)),
            (self.settings.jerk_weight, (1.0, -3.0, 3.0, -1.0)),
        )
        for weight, coefficients in motion_terms:
            if weight == 0.0:
                continue
            for knot in range(1, self.horizon + 1):
                difference = self._difference(blocks, knot, coefficients)
                norm = float(np.linalg.norm(difference))
                if norm <= 1e-14:
                    continue
                scale = (
                    weight
                    * float(groove_derivative(
                        norm, 0.0, self.groove_loss,
                    ))
                    / norm
                )
                for offset, coefficient in enumerate(coefficients):
                    state_index = knot - offset
                    if state_index >= 1:
                        gradient[state_index - 1] += (
                            scale * coefficient * difference
                        )
        return gradient.reshape(-1)

    def penalty_breakdown(
        self, parts: dict[str, float],
    ) -> dict[str, float]:
        return self.spatial[0].penalty_breakdown(parts)
