"""Controller-independent trajectory and task benchmark metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..geometry import rotation_matrix, rotation_vector


POSITION_TOLERANCE_M = 0.01
ROTATION_TOLERANCE_RAD = 0.10
IDLE_JOINT_MOVEMENT_THRESHOLD_RAD = 0.002
IDLE_JOINT_SPEED_THRESHOLD_RAD_S = 0.02


def interpolate_pose_reference(
    start_position: np.ndarray,
    start_rotation: np.ndarray,
    goal_position: np.ndarray,
    goal_rotation: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a 10 Hz Cartesian reference at the physics sampling rate."""
    fraction = float(np.clip(alpha, 0.0, 1.0))
    position = (
        (1.0 - fraction) * start_position + fraction * goal_position
    )
    rotation_delta = rotation_vector(start_rotation.T @ goal_rotation)
    rotation = start_rotation @ rotation_matrix(fraction * rotation_delta)
    return position, rotation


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

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkEpisodeResult:
    """Policy-level outcome combined with controller trajectory quality."""

    scene: str
    task: str
    seed: int
    success: bool
    termination_reason: str
    collision_count: int
    elapsed_s: float
    frames: int
    trajectory: EvaluationSummary
    instruction: str = ""
    policy_calls: int = 0
    mean_policy_latency_ms: float = 0.0
    p95_policy_latency_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["trajectory"] = self.trajectory.as_dict()
        return payload


@dataclass(frozen=True)
class BenchmarkSummary:
    episodes: int
    successes: int
    success_rate: float
    collision_episodes: int
    collision_rate: float
    mean_elapsed_s: float
    mean_joint_movement_rad: float
    mean_position_error_m: float
    mean_rotation_error_rad: float
    mean_joint_velocity_rad_s: float
    mean_joint_acceleration_rad_s2: float
    mean_joint_jerk_rad_s3: float
    mean_manipulability: float
    mean_policy_latency_ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_episode_results(
    results: list[BenchmarkEpisodeResult],
) -> BenchmarkSummary:
    if not results:
        return BenchmarkSummary(0, 0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    count = len(results)
    successes = sum(result.success for result in results)
    collisions = sum(result.collision_count > 0 for result in results)
    return BenchmarkSummary(
        episodes=count,
        successes=successes,
        success_rate=successes / count,
        collision_episodes=collisions,
        collision_rate=collisions / count,
        mean_elapsed_s=float(np.mean([result.elapsed_s for result in results])),
        mean_joint_movement_rad=float(np.mean([
            result.trajectory.mean_joint_movement_rad for result in results
        ])),
        mean_position_error_m=float(np.mean([
            result.trajectory.mean_position_error_m for result in results
        ])),
        mean_rotation_error_rad=float(np.mean([
            result.trajectory.mean_rotation_error_rad for result in results
        ])),
        mean_joint_velocity_rad_s=float(np.mean([
            result.trajectory.mean_joint_velocity_rad_s for result in results
        ])),
        mean_joint_acceleration_rad_s2=float(np.mean([
            result.trajectory.mean_joint_acceleration_rad_s2 for result in results
        ])),
        mean_joint_jerk_rad_s3=float(np.mean([
            result.trajectory.mean_joint_jerk_rad_s3 for result in results
        ])),
        mean_manipulability=float(np.mean([
            result.trajectory.mean_manipulability for result in results
        ])),
        mean_policy_latency_ms=float(np.mean([
            result.mean_policy_latency_ms for result in results
        ])),
    )


class EvaluationRecorder:
    """Accumulate physics-rate feedback metrics without sign cancellation."""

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

    def sample(
        self,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
        actual_position: np.ndarray,
        actual_rotation: np.ndarray,
        q: np.ndarray,
        manipulability: float | None,
        dt: float,
        *,
        commanded: bool,
    ) -> EvaluationSummary:
        if not self.recording:
            return self.summary
        position_error = float(np.linalg.norm(target_position - actual_position))
        rotation_error = float(np.linalg.norm(rotation_vector(target_rotation.T @ actual_rotation)))
        velocity = np.zeros_like(q) if self._previous_q is None else (q - self._previous_q) / dt
        acceleration = np.zeros_like(q) if self._previous_velocity is None else (velocity - self._previous_velocity) / dt
        jerk = np.zeros_like(q) if self._previous_acceleration is None else (acceleration - self._previous_acceleration) / dt
        movement = 0.0 if self._previous_q is None else float(np.linalg.norm(q - self._previous_q))
        self._previous_q = q.copy()
        self._previous_velocity = velocity
        self._previous_acceleration = acceleration
        joint_speed = movement / dt
        if not commanded and joint_speed < IDLE_JOINT_SPEED_THRESHOLD_RAD_S:
            return self.summary
        values = np.array((
            position_error,
            rotation_error,
            np.linalg.norm(velocity),
            np.linalg.norm(acceleration),
            np.linalg.norm(jerk),
            manipulability or 0.0,
            movement,
        ))
        self._sums += np.abs(values)
        self._exceeded += int(
            position_error > POSITION_TOLERANCE_M
            or rotation_error > ROTATION_TOLERANCE_RAD
        )
        count = self.summary.samples + 1
        means = self._sums / count
        self.summary = EvaluationSummary(count, *means[:6], self._exceeded, means[6])
        return self.summary
