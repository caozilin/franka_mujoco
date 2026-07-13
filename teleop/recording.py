"""10 Hz evaluation statistics and Cartesian-action trajectory recording."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .math3d import rotation_vector


POSITION_TOLERANCE_M = 0.01
ROTATION_TOLERANCE_RAD = 0.10
IDLE_JOINT_MOVEMENT_THRESHOLD_RAD = 0.002


@dataclass(frozen=True)
class EvaluationSummary:
    samples: int = 0
    mean_position_error_m: float = 0.0
    mean_rotation_error_rad: float = 0.0
    mean_joint_velocity_rad_s: float = 0.0
    mean_joint_acceleration_rad_s2: float = 0.0
    mean_joint_jerk_rad_s3: float = 0.0
    mean_manipulability: float = 0.0
    exceed_tolerances: int = 0
    mean_joint_movement_rad: float = 0.0


class EvaluationRecorder:
    """Accumulates RangedIK-style metrics from actual 10 Hz robot states."""

    def __init__(self) -> None:
        self.recording = False
        self.summary = EvaluationSummary()
        self._previous_q: np.ndarray | None = None
        self._previous_velocity: np.ndarray | None = None
        self._previous_acceleration: np.ndarray | None = None
        self._sums = np.zeros(7)
        self._exceeded = 0

    def toggle(self) -> bool:
        self.recording = not self.recording
        if self.recording:
            self.summary = EvaluationSummary()
            self._previous_q = self._previous_velocity = self._previous_acceleration = None
            self._sums.fill(0.0)
            self._exceeded = 0
        return self.recording

    def sample(self, target_position: np.ndarray, target_rotation: np.ndarray, actual_position: np.ndarray, actual_rotation: np.ndarray, q: np.ndarray, manipulability: float | None, dt: float, *, commanded: bool) -> EvaluationSummary:
        if not self.recording:
            return self.summary
        position_error = float(np.linalg.norm(target_position - actual_position))
        rotation_error = float(np.linalg.norm(rotation_vector(target_rotation.T @ actual_rotation)))
        velocity = np.zeros_like(q) if self._previous_q is None else (q - self._previous_q) / dt
        acceleration = np.zeros_like(q) if self._previous_velocity is None else (velocity - self._previous_velocity) / dt
        jerk = np.zeros_like(q) if self._previous_acceleration is None else (acceleration - self._previous_acceleration) / dt
        movement = 0.0 if self._previous_q is None else float(np.linalg.norm(q - self._previous_q))
        # Advance physical history even for excluded idle frames, so a later
        # sample never reports an accumulated multi-frame velocity spike.
        self._previous_q, self._previous_velocity, self._previous_acceleration = q.copy(), velocity, acceleration
        if not commanded and movement < IDLE_JOINT_MOVEMENT_THRESHOLD_RAD:
            return self.summary
        values = np.array((position_error, rotation_error, np.linalg.norm(velocity), np.linalg.norm(acceleration), np.linalg.norm(jerk), manipulability or 0.0, movement))
        self._sums += values
        self._exceeded += int(position_error > POSITION_TOLERANCE_M or rotation_error > ROTATION_TOLERANCE_RAD)
        count = self.summary.samples + 1
        means = self._sums / count
        self.summary = EvaluationSummary(count, *means[:6], self._exceeded, means[6])
        return self.summary


@dataclass(frozen=True)
class TrajectoryStep:
    action: np.ndarray
    gripper_closed: bool
    rotation_in_base: bool


class TrajectoryRecorder:
    """Records complete raw actions; playback applies the current DoF mask."""

    def __init__(self) -> None:
        self.recording = False
        self.playing = False
        self.steps: list[TrajectoryStep] = []
        self._index = 0

    def toggle_recording(self) -> bool:
        self.recording = not self.recording
        if self.recording:
            self.playing = False
            self.steps.clear()
            self._index = 0
        return self.recording

    def append(self, action: np.ndarray, gripper_closed: bool, rotation_in_base: bool, *, include: bool = True) -> None:
        if self.recording and include:
            self.steps.append(TrajectoryStep(action.copy(), gripper_closed, rotation_in_base))

    def start_playback(self) -> bool:
        if not self.steps:
            return False
        self.playing = True
        self.recording = False
        self._index = 0
        return True

    def next_step(self) -> TrajectoryStep | None:
        if not self.playing:
            return None
        if self._index >= len(self.steps):
            self.playing = False
            return None
        step = self.steps[self._index]
        self._index += 1
        return step

    @property
    def progress(self) -> tuple[int, int]:
        return self._index, len(self.steps)
