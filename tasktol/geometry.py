from __future__ import annotations

import math

import mujoco
import numpy as np

from .config import ANGULAR_SPEED, LINEAR_SPEED


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * (cross @ cross)


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Return MuJoCo's principal SO(3) logarithm."""
    rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, rotation.reshape(9))
    result = np.empty(3)
    # For dt=1, quaternion angular velocity is the principal rotation
    # vector. MuJoCo's quaternion path handles both zero and pi without the
    # ill-conditioned angle/sin(angle) matrix-log quotient.
    mujoco.mju_quat2Vel(result, quaternion, 1.0)
    return result


def canonical_rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Return one deterministic principal rotvec for a fixed orientation.

    Fixed labels such as a tolerance frame must never use lifted 2*pi
    branches.  At the otherwise ambiguous exact-pi boundary, choose the axis
    sign whose first non-zero component is positive.
    """
    result = rotation_vector(rotation)
    angle = float(np.linalg.norm(result))
    if abs(angle - math.pi) <= 1.0e-9:
        significant = np.flatnonzero(np.abs(result) > 1.0e-12)
        if significant.size and result[int(significant[0])] < 0.0:
            result = -result
    return result


def continuous_rotation_vector(
    rotation: np.ndarray,
    previous: np.ndarray,
    reference: np.ndarray | None = None,
    reference_weight: float = 0.0,
) -> np.ndarray:
    """Choose the equivalent rotvec branch consistent with a time series.

    ``previous`` lifts the principal SO(3) logarithm onto the closest 2*pi
    branch. ``reference`` can additionally keep two nearby pose series, such
    as actual and nominal EE orientation, on the same branch.
    """
    principal = rotation_vector(rotation)
    previous = np.asarray(previous, dtype=float)
    if previous.shape != (3,):
        raise ValueError("Previous rotation vector must have shape (3,)")
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
        if reference.shape != (3,):
            raise ValueError("Reference rotation vector must have shape (3,)")
    if reference_weight < 0.0:
        raise ValueError("Reference weight must be non-negative")

    previous_norm = float(np.linalg.norm(previous))
    angle = float(np.linalg.norm(principal))
    if angle < 1e-12:
        if previous_norm < 1e-12:
            candidates = [np.zeros(3)]
        else:
            axis = previous / previous_norm
            center = int(round(previous_norm / (2.0 * math.pi)))
            candidates = [2.0 * math.pi * k * axis for k in range(center - 3, center + 4)]
            candidates.append(np.zeros(3))
    else:
        axis = principal / angle
        projected_previous = float(previous @ axis)
        center = int(round((projected_previous - angle) / (2.0 * math.pi)))
        candidates = [principal + 2.0 * math.pi * k * axis for k in range(center - 4, center + 5)]

    def score(candidate: np.ndarray) -> float:
        value = float(np.linalg.norm(candidate - previous))
        if reference is not None and reference_weight > 0.0:
            value += reference_weight * float(np.linalg.norm(candidate - reference))
        return value

    return min(candidates, key=score).copy()


def rotation_matrix(vector: np.ndarray) -> np.ndarray:
    """Return SO(3) exponential coordinates as a rotation matrix."""
    vector = np.asarray(vector, dtype=float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    return axis_angle_matrix(vector / angle, angle)


def rotation_6d_to_matrix(value: np.ndarray, name: str = "rotation 6D") -> np.ndarray:
    """Restore Zhou et al.'s two-column 6D representation to SO(3)."""
    value = np.asarray(value, dtype=float)
    if value.shape != (6,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain six finite values")
    first, second = value[:3], value[3:]
    first_norm = float(np.linalg.norm(first))
    if first_norm <= 1e-8:
        raise ValueError(f"{name} first vector is degenerate")
    b1 = first / first_norm
    second_orthogonal = second - float(b1 @ second) * b1
    second_norm = float(np.linalg.norm(second_orthogonal))
    if second_norm <= 1e-8:
        raise ValueError(f"{name} second vector is degenerate")
    b2 = second_orthogonal / second_norm
    return np.column_stack((b1, b2, np.cross(b1, b2)))


def project_to_rotation_matrix(value: np.ndarray) -> np.ndarray:
    """Project a finite 3x3 matrix onto the nearest proper rotation."""
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("Rotation projection requires a finite 3x3 matrix")
    left, _, right = np.linalg.svd(matrix)
    rotation = left @ right
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right
    return rotation


def project_rotation_target(rotation: np.ndarray, tolerance_rotation: np.ndarray, active_rotations: np.ndarray) -> np.ndarray:
    """Remove released fixed-tolerance-frame components from an absolute target."""
    relative = rotation_vector(tolerance_rotation.T @ rotation)
    relative *= np.asarray(active_rotations, dtype=float)
    return tolerance_rotation @ rotation_matrix(relative)


def rotation_error_in_frame(actual: np.ndarray, target: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Actual-minus-target rotation error expressed along a fixed reference frame."""
    error_in_target = rotation_vector(target.T @ actual)
    return reference.T @ target @ error_in_target


def update_target(
    position: np.ndarray,
    rotation: np.ndarray,
    pressed: set[str],
    active_dofs: np.ndarray,
    dt: float,
    rotation_in_base: bool = False,
    tolerance_rotation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    action = action_in_base_frame(
        action_from_pressed(pressed, dt), rotation, rotation_in_base,
    )
    return apply_action(
        position, rotation, action, active_dofs, tolerance_rotation,
    )


def action_in_base_frame(
    action: np.ndarray,
    reference_rotation: np.ndarray,
    already_in_base: bool,
) -> np.ndarray:
    """Convert a 6-D source action to the base-only runtime convention."""
    converted = np.asarray(action, dtype=float).copy()
    reference = np.asarray(reference_rotation, dtype=float)
    if converted.shape not in ((6,), (7,)) or reference.shape != (3, 3):
        raise ValueError("Action conversion requires 6/7 values and a 3x3 rotation")
    if not already_in_base:
        converted[3:6] = reference @ converted[3:6]
    return converted


def action_from_pressed(pressed: set[str], dt: float) -> np.ndarray:
    """Return the complete 6-D keyboard increment, without a DoF mask."""
    translation_signs = np.array((int("s" in pressed) - int("w" in pressed), int("d" in pressed) - int("a" in pressed), int("i" in pressed) - int("k" in pressed)), dtype=float)
    rotation_signs = np.array((int("q" in pressed) - int("e" in pressed), int("u" in pressed) - int("o" in pressed), int("j" in pressed) - int("l" in pressed)), dtype=float)
    return np.concatenate((LINEAR_SPEED * dt * translation_signs, ANGULAR_SPEED * dt * rotation_signs))


def apply_action(
    position: np.ndarray,
    rotation: np.ndarray,
    action: np.ndarray,
    active_dofs: np.ndarray,
    tolerance_rotation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a base-frame 6-D action after masking active DoFs."""
    position = position.copy()
    action = np.asarray(action, dtype=float)
    position += action[:3] * active_dofs[:3]
    # Do not impose an artificial Cartesian workspace box here. The robot's
    # joint limits, collision model, and IK feasibility determine the actual
    # reachable region.

    action_rotation = action[3:6].copy()
    if tolerance_rotation is None:
        action_rotation *= active_dofs[3:]
        return position, rotation_matrix(action_rotation) @ rotation

    tolerance_increment = tolerance_rotation.T @ action_rotation
    tolerance_increment *= active_dofs[3:]
    updated = rotation_matrix(tolerance_rotation @ tolerance_increment) @ rotation
    return position, project_rotation_target(updated, tolerance_rotation, active_dofs[3:])
