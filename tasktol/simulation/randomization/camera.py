"""Deterministic, focus-preserving domain randomization for the front camera."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from ...geometry import axis_angle_matrix


@dataclass(frozen=True)
class CameraRandomizationLimits:
    """Hard truncation bounds and Gaussian standard deviations."""

    lateral_m: float = 0.10
    vertical_m: float = 0.075
    depth_m: float = 0.11
    lateral_std_m: float = 0.04
    vertical_std_m: float = 0.03
    depth_std_m: float = 0.045
    tilt_x_deg: float = 3.5
    tilt_y_deg: float = 3.5
    roll_deg: float = 1.5
    tilt_x_std_deg: float = 1.5
    tilt_y_std_deg: float = 1.5
    roll_std_deg: float = 0.6


@dataclass(frozen=True)
class RandomizedCameraPose:
    position: np.ndarray
    quaternion: np.ndarray
    local_translation: np.ndarray
    local_angles_deg: np.ndarray
    focus: np.ndarray
    aim_error_deg: float


def quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(quaternion, dtype=float))
    return matrix.reshape(3, 3)


def matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(matrix, dtype=float).reshape(9))
    return quaternion


def optical_forward(quaternion: np.ndarray) -> np.ndarray:
    """Return the MuJoCo camera optical axis in world coordinates."""
    return -quaternion_to_matrix(quaternion)[:, 2]


def focus_on_world_x(position: np.ndarray, quaternion: np.ndarray, world_x: float) -> np.ndarray:
    """Intersect the original optical axis with a world-X focal plane."""
    forward = optical_forward(quaternion)
    if abs(float(forward[0])) < 1e-8:
        raise ValueError("Front camera optical axis is parallel to the focal plane")
    distance = (float(world_x) - float(position[0])) / float(forward[0])
    if distance <= 0.0:
        raise ValueError("Front camera focal plane must lie in front of the camera")
    return np.asarray(position, dtype=float) + distance * forward


def _sample_truncated_normal_ball(
    rng: np.random.Generator,
    normalized_stddevs: np.ndarray,
) -> np.ndarray:
    """Sample a centered Gaussian truncated by a unit ball."""
    while True:
        sample = rng.normal(0.0, normalized_stddevs)
        if float(sample @ sample) <= 1.0:
            return sample


def _sample_truncated_normal(
    rng: np.random.Generator,
    stddev: float,
    bound: float,
) -> float:
    """Sample one centered Gaussian variate within a symmetric hard bound."""
    while True:
        sample = float(rng.normal(0.0, stddev))
        if abs(sample) <= bound:
            return sample


def _look_at_rotation(position: np.ndarray, focus: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    forward = np.asarray(focus, dtype=float) - np.asarray(position, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up_hint)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(forward, np.array((0.0, 0.0, 1.0)))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    # MuJoCo cameras look along local -Z; the matrix columns are local axes.
    return np.column_stack((right, up, -forward))


class FrontCameraRandomizer:
    """Sample reproducible 6DoF poses while retaining the original focal point."""

    def __init__(
        self,
        center_position: np.ndarray,
        center_quaternion: np.ndarray,
        focus: np.ndarray,
        limits: CameraRandomizationLimits | None = None,
    ) -> None:
        self.center_position = np.asarray(center_position, dtype=float).copy()
        self.center_quaternion = np.asarray(center_quaternion, dtype=float).copy()
        self.focus = np.asarray(focus, dtype=float).copy()
        self.limits = limits or CameraRandomizationLimits()

    def sample(
        self,
        seed: int,
        center_position: np.ndarray | None = None,
        center_quaternion: np.ndarray | None = None,
    ) -> RandomizedCameraPose:
        """Return the exact same camera pose for every repetition of ``seed``."""
        position_center = self.center_position if center_position is None else np.asarray(center_position, dtype=float)
        quaternion_center = self.center_quaternion if center_quaternion is None else np.asarray(center_quaternion, dtype=float)
        rotation_center = quaternion_to_matrix(quaternion_center)
        if seed == -1:
            ideal_forward = self.focus - position_center
            ideal_forward /= np.linalg.norm(ideal_forward)
            actual_forward = -rotation_center[:, 2]
            aim_error_deg = math.degrees(math.acos(float(np.clip(ideal_forward @ actual_forward, -1.0, 1.0))))
            return RandomizedCameraPose(
                position_center.copy(), quaternion_center.copy(), np.zeros(3), np.zeros(3),
                self.focus.copy(), aim_error_deg,
            )
        if seed < -1:
            raise ValueError("Camera seed must be -1 (disabled) or a non-negative integer")
        rng = np.random.Generator(np.random.PCG64(int(seed) % (1 << 64)))

        translation_bounds = np.array((
            self.limits.lateral_m,
            self.limits.vertical_m,
            self.limits.depth_m,
        ))
        translation_stddevs = np.array((
            self.limits.lateral_std_m,
            self.limits.vertical_std_m,
            self.limits.depth_std_m,
        ))
        normalized_translation = _sample_truncated_normal_ball(
            rng,
            translation_stddevs / translation_bounds,
        )
        local_translation = normalized_translation * translation_bounds
        right, up, backward = rotation_center[:, 0], rotation_center[:, 1], rotation_center[:, 2]
        forward = -backward
        position = position_center + right * local_translation[0] + up * local_translation[1] + forward * local_translation[2]

        local_angles_deg = np.array((
            _sample_truncated_normal(rng, self.limits.tilt_x_std_deg, self.limits.tilt_x_deg),
            _sample_truncated_normal(rng, self.limits.tilt_y_std_deg, self.limits.tilt_y_deg),
            _sample_truncated_normal(rng, self.limits.roll_std_deg, self.limits.roll_deg),
        ))
        local_angles = np.radians(local_angles_deg)

        look_rotation = _look_at_rotation(position, self.focus, rotation_center[:, 1])
        residual = (
            axis_angle_matrix(np.array((1.0, 0.0, 0.0)), local_angles[0])
            @ axis_angle_matrix(np.array((0.0, 1.0, 0.0)), local_angles[1])
            @ axis_angle_matrix(np.array((0.0, 0.0, 1.0)), local_angles[2])
        )
        rotation = look_rotation @ residual
        quaternion = matrix_to_quaternion(rotation)

        ideal_forward = self.focus - position
        ideal_forward /= np.linalg.norm(ideal_forward)
        actual_forward = -rotation[:, 2]
        aim_error_deg = math.degrees(math.acos(float(np.clip(ideal_forward @ actual_forward, -1.0, 1.0))))
        return RandomizedCameraPose(
            position.copy(), quaternion, local_translation, local_angles_deg, self.focus.copy(), aim_error_deg,
        )
