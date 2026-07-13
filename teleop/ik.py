from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .config import (
    DLS_DAMPING,
    FRANKA_HOME_Q,
    JOINT_LIMIT_GAIN,
    MANIPULABILITY_EPSILON,
    POSITION_GAIN,
    POSTURE_GAIN,
    ROTATION_GAIN,
    SINGULARITY_GAIN,
    SINGULARITY_SIGMA_THRESHOLD,
)
from .math3d import rotation_vector
from .model import RobotHandles, ee_pose


@dataclass
class TargetPose:
    position: np.ndarray
    rotation: np.ndarray


@dataclass(frozen=True)
class IKDiagnostics:
    sigma_min: float | None
    manipulability: float | None
    nullspace_speed: float


class NullspaceIK:
    """Selective Cartesian DLS IK with global posture/limit/singularity null space."""

    _MANIPULABILITY_ROW_SCALE = np.array([1.0, 1.0, 1.0, 0.25, 0.25, 0.25])

    def __init__(self, model: mujoco.MjModel, handles: RobotHandles) -> None:
        self.model = model
        self.handles = handles
        self._scratch = mujoco.MjData(model)

    def _full_jacobian(self, data: mujoco.MjData) -> np.ndarray:
        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, data, jac_pos, jac_rot, self.handles.ee_site_id)
        # MuJoCo returns angular velocity in the world frame. Convert it to
        # the current tool frame so Rx/Ry/Rz release keys agree with the
        # tool-frame rotation keyboard commands.
        _, tool_rotation = ee_pose(data, self.handles)
        return np.vstack((jac_pos[:, self.handles.dof_ids], tool_rotation.T @ jac_rot[:, self.handles.dof_ids]))

    @staticmethod
    def _active_indices(active_dofs: np.ndarray) -> np.ndarray:
        return np.flatnonzero(active_dofs)

    def _manipulability_metric(self, q: np.ndarray, active_indices: np.ndarray) -> float:
        self._scratch.qpos[self.handles.qpos_ids] = q
        mujoco.mj_forward(self.model, self._scratch)
        jacobian = self._full_jacobian(self._scratch)[active_indices]
        scaled = jacobian * self._MANIPULABILITY_ROW_SCALE[active_indices, None]
        singular_values = np.linalg.svd(scaled, compute_uv=False)
        return float(np.sum(np.log(singular_values * singular_values + MANIPULABILITY_EPSILON)))

    def _manipulability_gradient(self, data: mujoco.MjData, q: np.ndarray, active_indices: np.ndarray) -> np.ndarray:
        """Central-difference log manipulability in separate scratch state."""
        self._scratch.qpos[:] = data.qpos
        gradient = np.zeros(7)
        epsilon = 2e-4
        for index in range(7):
            plus = q.copy()
            minus = q.copy()
            plus[index] = min(plus[index] + epsilon, self.handles.joint_upper[index])
            minus[index] = max(minus[index] - epsilon, self.handles.joint_lower[index])
            denominator = plus[index] - minus[index]
            if denominator <= 1e-10:
                continue
            gradient[index] = (self._manipulability_metric(plus, active_indices) - self._manipulability_metric(minus, active_indices)) / denominator
        return np.clip(gradient, -5.0, 5.0)

    def solve(self, data: mujoco.MjData, target: TargetPose, active_dofs: np.ndarray) -> tuple[np.ndarray, IKDiagnostics]:
        active_indices = self._active_indices(active_dofs)
        q = data.qpos[self.handles.qpos_ids].copy()
        if not len(active_indices):
            # Temporary experiment: disable the global DLS null-space policy.
            # secondary = self._secondary_velocity(q, None, None, data, active_indices)
            # return np.clip(secondary, -1.5, 1.5), IKDiagnostics(None, None, float(np.linalg.norm(secondary)))
            return np.zeros(7), IKDiagnostics(None, None, 0.0)

        position, rotation = ee_pose(data, self.handles)
        rotation_error_tool = rotation.T @ rotation_vector(target.rotation @ rotation.T)
        full_error = np.concatenate((POSITION_GAIN * (target.position - position), ROTATION_GAIN * rotation_error_tool))
        full_jacobian = self._full_jacobian(data)
        task_jacobian = full_jacobian[active_indices]
        task_error = full_error[active_indices]
        task_pinv = task_jacobian.T @ np.linalg.solve(
            task_jacobian @ task_jacobian.T + DLS_DAMPING * DLS_DAMPING * np.eye(len(active_indices)),
            np.eye(len(active_indices)),
        )
        task_velocity = task_pinv @ task_error
        # nullspace_projector = np.eye(7) - task_pinv @ task_jacobian

        scaled = task_jacobian * self._MANIPULABILITY_ROW_SCALE[active_indices, None]
        singular_values = np.linalg.svd(scaled, compute_uv=False)
        sigma_min = float(singular_values[-1])
        metric = float(np.sum(np.log(singular_values * singular_values + MANIPULABILITY_EPSILON)))
        # Temporary experiment: pure selective DLS task control.  Keep the
        # original Home/limit/manipulability null-space path immediately below
        # as comments so it can be restored without changing its definition.
        # secondary = self._secondary_velocity(q, sigma_min, metric, data, active_indices)
        # null_velocity = nullspace_projector @ secondary
        null_velocity = np.zeros(7)
        velocity = task_velocity + null_velocity
        return np.clip(velocity, -1.5, 1.5), IKDiagnostics(sigma_min, float(math_exp_half(metric)), float(np.linalg.norm(null_velocity)))

    def _secondary_velocity(self, q: np.ndarray, sigma_min: float | None, metric: float | None, data: mujoco.MjData, active_indices: np.ndarray) -> np.ndarray:
        posture = POSTURE_GAIN * (FRANKA_HOME_Q - q)
        center = 0.5 * (self.handles.joint_lower + self.handles.joint_upper)
        half_range = 0.5 * (self.handles.joint_upper - self.handles.joint_lower)
        normalized = (q - center) / half_range
        joint_limit = -JOINT_LIMIT_GAIN * normalized / np.maximum(0.03, 1.0 - normalized * normalized)
        singularity = np.zeros(7)
        if sigma_min is not None and sigma_min < SINGULARITY_SIGMA_THRESHOLD:
            urgency = min(1.0, SINGULARITY_SIGMA_THRESHOLD / max(sigma_min, 1e-4) - 1.0)
            singularity = SINGULARITY_GAIN * urgency * self._manipulability_gradient(data, q, active_indices)
        return posture + joint_limit + singularity


def math_exp_half(value: float) -> float:
    """Display-friendly manipulability, with overflow protection."""
    return float(np.exp(np.clip(0.5 * value, -30.0, 30.0)))
