from __future__ import annotations

import math

import numpy as np

from .config import ANGULAR_SPEED, LINEAR_SPEED


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(cosine)
    skew = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    if angle < 1e-6:
        return 0.5 * skew
    return angle * skew / (2.0 * math.sin(angle))


def rpy_from_matrix(rotation: np.ndarray) -> np.ndarray:
    pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return np.array([roll, pitch, yaw])


def update_target(
    position: np.ndarray,
    rotation: np.ndarray,
    pressed: set[str],
    active_dofs: np.ndarray,
    dt: float,
    rotation_in_base: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    return apply_action(position, rotation, action_from_pressed(pressed, dt), active_dofs, rotation_in_base)


def action_from_pressed(pressed: set[str], dt: float) -> np.ndarray:
    """Return the complete 6-D keyboard increment, without a DoF mask."""
    translation_signs = np.array((int("s" in pressed) - int("w" in pressed), int("d" in pressed) - int("a" in pressed), int("i" in pressed) - int("k" in pressed)), dtype=float)
    rotation_signs = np.array((int("q" in pressed) - int("e" in pressed), int("u" in pressed) - int("o" in pressed), int("j" in pressed) - int("l" in pressed)), dtype=float)
    return np.concatenate((LINEAR_SPEED * dt * translation_signs, ANGULAR_SPEED * dt * rotation_signs))


def apply_action(position: np.ndarray, rotation: np.ndarray, action: np.ndarray, active_dofs: np.ndarray, rotation_in_base: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Apply a raw 6-D action after masking it by the currently active DoFs."""
    position = position.copy()
    action = np.asarray(action) * active_dofs
    position += action[:3]
    position = np.clip(position, [0.15, -0.60, 0.18], [0.90, 0.60, 0.95])

    delta = np.eye(3)
    axes = (
        (np.array([1.0, 0.0, 0.0]), "q", "e"),
        (np.array([0.0, 1.0, 0.0]), "u", "o"),
        (np.array([0.0, 0.0, 1.0]), "j", "l"),
    )
    for index, (axis, plus, minus) in enumerate(axes, start=3):
        if not active_dofs[index]:
            continue
        angle = action[index]
        delta = delta @ axis_angle_matrix(axis, angle)
    return position, delta @ rotation if rotation_in_base else rotation @ delta
