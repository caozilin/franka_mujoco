from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from ..config import (
    DLS_DAMPING,
    JOINT_LIMIT_GAIN,
    MANIPULABILITY_EPSILON,
    NULLSPACE_ACCELERATION_GAIN,
    NULLSPACE_COLLISION_CLEARANCE,
    NULLSPACE_COLLISION_GAIN,
    NULLSPACE_JERK_GAIN,
    NULLSPACE_LINK_RADIUS,
    NULLSPACE_VELOCITY_GAIN,
    POSITION_GAIN,
    POSTURE_GAIN,
    ROTATION_GAIN,
    SINGULARITY_GAIN,
    SINGULARITY_SIGMA_THRESHOLD,
)
from ..geometry import (
    rotation_tolerance_coordinate_jacobian,
    rotation_tolerance_coordinates,
    rotation_vector,
)
from ..simulation.robot import RobotHandles, ee_pose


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
    """Selective Cartesian DLS with measurement-aligned null-space tasks.

    The active Cartesian rows are always the primary task.  Joint limits,
    self-collision, manipulability and temporal smoothness are evaluated in
    joint space, then projected with ``I - J#J`` so they cannot deliberately
    trade away an enabled end-effector degree of freedom.
    """

    _MANIPULABILITY_ROW_SCALE = np.array([1.0, 1.0, 1.0, 0.25, 0.25, 0.25])

    def __init__(self, model: mujoco.MjModel, handles: RobotHandles) -> None:
        self.model = model
        self.handles = handles
        self._scratch = mujoco.MjData(model)
        self._link_body_ids = handles.link_body_ids.copy()
        self._arm_dof = handles.spec.arm_dof
        self._previous_velocity = np.zeros(self._arm_dof)
        self._previous_delta_velocity = np.zeros(self._arm_dof)

    def reset(self) -> None:
        """Clear temporal smoothness history after a controller-mode change."""
        self._previous_velocity.fill(0.0)
        self._previous_delta_velocity.fill(0.0)

    def _full_jacobian(self, data: mujoco.MjData, tolerance_rotation: np.ndarray | None = None) -> np.ndarray:
        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, data, jac_pos, jac_rot, self.handles.ee_site_id)
        # MuJoCo returns angular velocity in the world frame.  A locked
        # tolerance frame replaces the moving tool frame only for rotation.
        _, tool_rotation = ee_pose(data, self.handles)
        rotation_frame = tool_rotation if tolerance_rotation is None else tolerance_rotation
        return np.vstack((jac_pos[:, self.handles.dof_ids], rotation_frame.T @ jac_rot[:, self.handles.dof_ids]))

    def _diagnostic_manipulability(
        self,
        data: mujoco.MjData,
        tolerance_rotation: np.ndarray | None = None,
    ) -> float:
        """Controller-independent Yoshikawa metric shared by all backends."""
        jacobian = self._full_jacobian(data, tolerance_rotation)
        determinant = float(np.linalg.det(jacobian @ jacobian.T))
        return float(np.sqrt(np.clip(determinant, 0.0, 1.0)))

    @staticmethod
    def _active_indices(active_dofs: np.ndarray) -> np.ndarray:
        return np.flatnonzero(active_dofs)

    def _manipulability_metric(self, q: np.ndarray, active_indices: np.ndarray, tolerance_rotation: np.ndarray | None = None) -> float:
        self._scratch.qpos[self.handles.qpos_ids] = q
        mujoco.mj_forward(self.model, self._scratch)
        jacobian = self._full_jacobian(self._scratch, tolerance_rotation)[active_indices]
        scaled = jacobian * self._MANIPULABILITY_ROW_SCALE[active_indices, None]
        singular_values = np.linalg.svd(scaled, compute_uv=False)
        return float(np.sum(np.log(singular_values * singular_values + MANIPULABILITY_EPSILON)))

    def _manipulability_gradient(self, data: mujoco.MjData, q: np.ndarray, active_indices: np.ndarray, tolerance_rotation: np.ndarray | None = None) -> np.ndarray:
        """Central-difference log manipulability in separate scratch state."""
        self._scratch.qpos[:] = data.qpos
        gradient = np.zeros(self._arm_dof)
        epsilon = 2e-4
        for index in range(self._arm_dof):
            plus = q.copy()
            minus = q.copy()
            plus[index] = min(plus[index] + epsilon, self.handles.joint_upper[index])
            minus[index] = max(minus[index] - epsilon, self.handles.joint_lower[index])
            denominator = plus[index] - minus[index]
            if denominator <= 1e-10:
                continue
            gradient[index] = (self._manipulability_metric(plus, active_indices, tolerance_rotation) - self._manipulability_metric(minus, active_indices, tolerance_rotation)) / denominator
        return np.clip(gradient, -5.0, 5.0)

    @staticmethod
    def _segment_distance(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
        """Minimum distance between two finite 3-D centreline segments."""
        u, v, w = a1 - a0, b1 - b0, a0 - b0
        uu, uv, vv = float(u @ u), float(u @ v), float(v @ v)
        uw, vw = float(u @ w), float(v @ w)
        denominator = uu * vv - uv * uv
        candidates: list[tuple[float, float]] = []
        if denominator > 1e-14:
            s = (uv * vw - vv * uw) / denominator
            t = (uv * vw - uu * uw) / denominator
            if 0.0 <= s <= 1.0 and 0.0 <= t <= 1.0:
                candidates.append((s, t))
        if vv > 1e-14:
            candidates.extend(((0.0, np.clip(vw / vv, 0.0, 1.0)), (1.0, np.clip((vw + uv) / vv, 0.0, 1.0))))
        if uu > 1e-14:
            candidates.extend(((np.clip(-uw / uu, 0.0, 1.0), 0.0), (np.clip((uv - uw) / uu, 0.0, 1.0), 1.0)))
        if not candidates:
            candidates.append((0.0, 0.0))
        return min(float(np.linalg.norm(w + s * u - t * v)) for s, t in candidates)

    def _collision_cost(self, q: np.ndarray) -> float:
        """Squared clearance deficit for non-adjacent Panda link capsules."""
        self._scratch.qpos[self.handles.qpos_ids] = q
        mujoco.mj_forward(self.model, self._scratch)
        points = self._scratch.xpos[self._link_body_ids]
        deficits: list[float] = []
        segment_count = len(points) - 1
        for first in range(segment_count):
            for second in range(first + 2, segment_count):
                centre_distance = self._segment_distance(points[first], points[first + 1], points[second], points[second + 1])
                clearance = centre_distance - NULLSPACE_LINK_RADIUS
                deficits.append(max(0.0, NULLSPACE_COLLISION_CLEARANCE - clearance))
        return 0.5 * float(np.dot(deficits, deficits))

    def _collision_gradient(self, data: mujoco.MjData, q: np.ndarray) -> np.ndarray:
        """Finite-difference descent direction for the capsule-clearance cost."""
        self._scratch.qpos[:] = data.qpos
        gradient = np.zeros(self._arm_dof)
        epsilon = 2e-4
        for index in range(self._arm_dof):
            plus, minus = q.copy(), q.copy()
            plus[index] = min(plus[index] + epsilon, self.handles.joint_upper[index])
            minus[index] = max(minus[index] - epsilon, self.handles.joint_lower[index])
            denominator = plus[index] - minus[index]
            if denominator > 1e-10:
                gradient[index] = (self._collision_cost(plus) - self._collision_cost(minus)) / denominator
        return np.clip(gradient, -5.0, 5.0)

    def solve(self, data: mujoco.MjData, target: TargetPose, active_dofs: np.ndarray, tolerance_rotation: np.ndarray | None = None) -> tuple[np.ndarray, IKDiagnostics]:
        tolerance_rotation = (
            tolerance_rotation
            if not np.all(np.asarray(active_dofs, dtype=bool)[3:])
            else None
        )
        active_indices = self._active_indices(active_dofs)
        q = data.qpos[self.handles.qpos_ids].copy()
        if not len(active_indices):
            secondary = self._secondary_velocity(q, None, data, np.arange(6), np.zeros(self._arm_dof), tolerance_rotation)
            velocity = secondary
            self._update_motion_history(velocity)
            return velocity, IKDiagnostics(
                None,
                self._diagnostic_manipulability(data, tolerance_rotation),
                float(np.linalg.norm(velocity)),
            )

        position, rotation = ee_pose(data, self.handles)
        full_jacobian = self._full_jacobian(data, tolerance_rotation)
        if tolerance_rotation is None:
            rotation_error_world = rotation_vector(target.rotation @ rotation.T)
            rotation_error_task = rotation.T @ rotation_error_world
        else:
            # The tolerance chart stores actual-minus-target coordinates, so
            # the corrective rate has the opposite sign.
            rotation_error_task = -rotation_tolerance_coordinates(
                rotation, target.rotation, tolerance_rotation,
            )
            angular_world = tolerance_rotation @ full_jacobian[3:]
            full_jacobian[3:] = rotation_tolerance_coordinate_jacobian(
                rotation,
                target.rotation,
                tolerance_rotation,
                angular_world,
            )
        full_error = np.concatenate((
            POSITION_GAIN * (target.position - position),
            ROTATION_GAIN * rotation_error_task,
        ))
        task_jacobian = full_jacobian[active_indices]
        task_error = full_error[active_indices]
        task_pinv = task_jacobian.T @ np.linalg.solve(
            task_jacobian @ task_jacobian.T + DLS_DAMPING * DLS_DAMPING * np.eye(len(active_indices)),
            np.eye(len(active_indices)),
        )
        task_velocity = task_pinv @ task_error
        # Use the rank-revealing Moore-Penrose projector for the hierarchy,
        # not the damped inverse used by the primary velocity solve.  A damped
        # ``I - J#J`` is only approximately null and leaks secondary posture
        # motion into a fully constrained end-effector task.
        projector_pinv = np.linalg.pinv(task_jacobian, rcond=1e-5)
        nullspace_projector = np.eye(self._arm_dof) - projector_pinv @ task_jacobian

        scaled = task_jacobian * self._MANIPULABILITY_ROW_SCALE[active_indices, None]
        singular_values = np.linalg.svd(scaled, compute_uv=False)
        sigma_min = float(singular_values[-1])
        metric = self._diagnostic_manipulability(
            data,
            tolerance_rotation,
        )
        secondary = self._secondary_velocity(q, sigma_min, data, active_indices, task_velocity, tolerance_rotation)
        null_velocity = nullspace_projector @ secondary
        velocity = task_velocity + null_velocity
        self._update_motion_history(velocity)
        return velocity, IKDiagnostics(
            sigma_min,
            metric,
            float(np.linalg.norm(null_velocity)),
        )

    def _update_motion_history(self, velocity: np.ndarray) -> None:
        delta_velocity = velocity - self._previous_velocity
        self._previous_delta_velocity = delta_velocity
        self._previous_velocity = velocity.copy()

    def _secondary_velocity(self, q: np.ndarray, sigma_min: float | None, data: mujoco.MjData, active_indices: np.ndarray, task_velocity: np.ndarray, tolerance_rotation: np.ndarray | None = None) -> np.ndarray:
        """Combine secondary gradients before the caller projects them."""
        posture = POSTURE_GAIN * (self.handles.spec.home_q - q)
        center = 0.5 * (self.handles.joint_lower + self.handles.joint_upper)
        half_range = 0.5 * (self.handles.joint_upper - self.handles.joint_lower)
        normalized = (q - center) / half_range
        joint_limit = -JOINT_LIMIT_GAIN * normalized / np.maximum(0.03, 1.0 - normalized * normalized)
        manipulability = np.zeros(self._arm_dof)
        if sigma_min is not None and sigma_min < SINGULARITY_SIGMA_THRESHOLD:
            urgency = min(1.0, SINGULARITY_SIGMA_THRESHOLD / max(sigma_min, 1e-4) - 1.0)
            manipulability = SINGULARITY_GAIN * urgency * self._manipulability_gradient(data, q, active_indices, tolerance_rotation)
        collision = -NULLSPACE_COLLISION_GAIN * self._collision_gradient(data, q)
        # These temporal terms minimise total joint velocity, then prefer the
        # previous velocity and its previous change.  Projection ensures they
        # smooth only redundant motion rather than slowing Cartesian tracking.
        velocity_smoothing = -NULLSPACE_VELOCITY_GAIN * task_velocity
        acceleration_smoothing = NULLSPACE_ACCELERATION_GAIN * (self._previous_velocity - task_velocity)
        jerk_smoothing = NULLSPACE_JERK_GAIN * (self._previous_velocity + self._previous_delta_velocity - task_velocity)
        return posture + joint_limit + manipulability + collision + velocity_smoothing + acceleration_smoothing + jerk_smoothing
