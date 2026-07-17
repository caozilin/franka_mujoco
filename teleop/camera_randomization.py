"""Deterministic, focus-preserving domain randomization for the front camera."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from .math3d import axis_angle_matrix


@dataclass(frozen=True)
class CameraRandomizationLimits:
    """Ellipsoidal translation and residual local-angle bounds."""

    lateral_m: float = 0.16
    vertical_m: float = 0.12
    depth_m: float = 0.18
    tilt_x_deg: float = 5.0
    tilt_y_deg: float = 5.0
    roll_deg: float = 7.0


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


def _sample_unit_ball(rng: np.random.Generator, dimensions: int) -> np.ndarray:
    """Uniform rejection sample within a unit ball, with deterministic PCG64 draws."""
    while True:
        sample = rng.uniform(-1.0, 1.0, size=dimensions)
        if float(sample @ sample) <= 1.0:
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

        normalized_translation = _sample_unit_ball(rng, 3)
        local_translation = normalized_translation * np.array((
            self.limits.lateral_m,
            self.limits.vertical_m,
            self.limits.depth_m,
        ))
        right, up, backward = rotation_center[:, 0], rotation_center[:, 1], rotation_center[:, 2]
        forward = -backward
        position = position_center + right * local_translation[0] + up * local_translation[1] + forward * local_translation[2]

        normalized_tilt = _sample_unit_ball(rng, 2)
        local_angles_deg = np.array((
            normalized_tilt[0] * self.limits.tilt_x_deg,
            normalized_tilt[1] * self.limits.tilt_y_deg,
            rng.uniform(-self.limits.roll_deg, self.limits.roll_deg),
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
